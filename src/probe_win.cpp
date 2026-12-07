// Windows probe: VirtualQueryEx + GetMappedFileNameW for file views,
// QueryWorkingSetEx for per-page residency (valid, large page, locked, shared,
// NUMA node), GetProcessMemoryInfo for counters, PDH "GPU Engine" and
// "GPU Process Memory" counters plus DXGI adapter descriptions for the GPU.
// Needs only PROCESS_QUERY_INFORMATION | PROCESS_VM_READ: no admin for
// processes the user owns.
#if defined(_WIN32)

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <dxgi.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <psapi.h>
#include <tlhelp32.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <limits>
#include <map>
#include <new>

#include "probe.hpp"
#include "winutil.hpp"

namespace xray {
namespace {

std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool get_token_user_sid(HANDLE tok, std::vector<unsigned char>& buf, PSID& sid) {
    DWORD needed = 0;
    GetTokenInformation(tok, TokenUser, nullptr, 0, &needed);
    if (needed == 0) return false;
    buf.resize(needed);
    if (!GetTokenInformation(tok, TokenUser, buf.data(), needed, &needed)) return false;
    sid = reinterpret_cast<TOKEN_USER*>(buf.data())->User.Sid;
    return sid != nullptr;
}

bool current_user_sid(std::vector<unsigned char>& buf, PSID& sid) {
    HANDLE tok = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &tok)) return false;
    const bool ok = get_token_user_sid(tok, buf, sid);
    CloseHandle(tok);
    return ok;
}

bool current_process_elevated() {
    HANDLE tok = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &tok)) return false;
    TOKEN_ELEVATION el{};
    DWORD len = 0;
    const bool elevated =
        GetTokenInformation(tok, TokenElevation, &el, sizeof el, &len) && el.TokenIsElevated != 0;
    CloseHandle(tok);
    return elevated;
}

// \Device\HarddiskVolume3\x -> C:\x
std::wstring device_to_dos(const std::wstring& dev) {
    wchar_t drives[512];
    const DWORD n = GetLogicalDriveStringsW(511, drives);
    if (n == 0 || n > 511) return dev;
    for (const wchar_t* d = drives; *d; d += wcslen(d) + 1) {
        wchar_t letter[3] = {d[0], L':', 0};
        wchar_t target[MAX_PATH];
        if (!QueryDosDeviceW(letter, target, MAX_PATH)) continue;
        const std::size_t tl = wcslen(target);
        if (dev.size() > tl && _wcsnicmp(dev.c_str(), target, tl) == 0 && dev[tl] == L'\\')
            return std::wstring(letter) + dev.substr(tl);
    }
    return dev;
}

std::string luid_string(DWORD high, DWORD low) {
    char b[32];
    std::snprintf(b, sizeof b, "0x%08lX_0x%08lX", static_cast<unsigned long>(high), static_cast<unsigned long>(low));
    return b;
}

// Instance "pid_1234_luid_0x00000000_0x0000C3F2_phys_0_eng_3_engtype_Compute"
bool parse_instance(const std::wstring& inst, std::string& luid, std::string& engtype) {
    const std::string s = narrow(inst);
    const auto l = s.find("luid_");
    if (l == std::string::npos || s.size() < l + 5 + 21) return false;
    luid = s.substr(l + 5, 21);
    const auto e = s.find("engtype_");
    engtype = e == std::string::npos ? "" : s.substr(e + 8);
    return true;
}

class GpuCounters {
public:
    explicit GpuCounters(std::uint32_t pid) {
        if (PdhOpenQueryW(nullptr, 0, &q_) != ERROR_SUCCESS) return;
        const std::wstring p = L"pid_" + std::to_wstring(pid) + L"_*";
        ok_ = add(L"\\GPU Engine(" + p + L")\\Utilization Percentage", util_) &&
              add(L"\\GPU Process Memory(" + p + L")\\Dedicated Usage", ded_) &&
              add(L"\\GPU Process Memory(" + p + L")\\Shared Usage", shr_);
        if (ok_) PdhCollectQueryData(q_);  // utilization is a rate: needs a first sample
        load_adapters();
    }
    ~GpuCounters() {
        if (q_) PdhCloseQuery(q_);
    }

    GpuSample sample() {
        GpuSample s;
        if (!ok_ || PdhCollectQueryData(q_) != ERROR_SUCCESS) return s;
        s.available = true;
        std::map<std::pair<std::string, std::string>, double> eng;
        for (const auto& [inst, v] : read(util_)) {
            std::string luid, type;
            if (parse_instance(inst, luid, type)) eng[{luid, type}] += v;
        }
        for (const auto& [k, v] : eng) s.engines.push_back({k.first, k.second, v});
        std::map<std::string, GpuAdapter> ad = adapters_;
        for (const auto& [inst, v] : read(ded_)) {
            std::string luid, type;
            if (parse_instance(inst, luid, type)) {
                ad[luid].luid = luid;
                ad[luid].process_dedicated += static_cast<std::uint64_t>(v);
            }
        }
        for (const auto& [inst, v] : read(shr_)) {
            std::string luid, type;
            if (parse_instance(inst, luid, type)) {
                ad[luid].luid = luid;
                ad[luid].process_shared += static_cast<std::uint64_t>(v);
            }
        }
        for (auto& [k, a] : ad) s.adapters.push_back(a);
        return s;
    }

private:
    bool add(const std::wstring& path, PDH_HCOUNTER& c) {
        return PdhAddEnglishCounterW(q_, path.c_str(), 0, &c) == ERROR_SUCCESS;
    }

    std::vector<std::pair<std::wstring, double>> read(PDH_HCOUNTER c) {
        std::vector<std::pair<std::wstring, double>> out;
        DWORD bytes = 0, count = 0;
        PDH_STATUS st = PdhGetFormattedCounterArrayW(c, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, &bytes, &count, nullptr);
        if (st != static_cast<PDH_STATUS>(PDH_MORE_DATA) || bytes == 0) return out;
        std::vector<unsigned char> buf(bytes);
        auto* items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(buf.data());
        if (PdhGetFormattedCounterArrayW(c, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, &bytes, &count, items) != ERROR_SUCCESS)
            return out;
        for (DWORD i = 0; i < count; ++i)
            if (items[i].FmtValue.CStatus == PDH_CSTATUS_VALID_DATA || items[i].FmtValue.CStatus == PDH_CSTATUS_NEW_DATA)
                out.emplace_back(items[i].szName, items[i].FmtValue.doubleValue);
        return out;
    }

    void load_adapters() {
        IDXGIFactory1* f = nullptr;
        if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&f)))) return;
        IDXGIAdapter1* a = nullptr;
        for (UINT i = 0; f->EnumAdapters1(i, &a) != DXGI_ERROR_NOT_FOUND; ++i) {
            DXGI_ADAPTER_DESC1 d{};
            if (SUCCEEDED(a->GetDesc1(&d)) && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
                GpuAdapter g;
                g.luid = luid_string(static_cast<DWORD>(d.AdapterLuid.HighPart), d.AdapterLuid.LowPart);
                g.name = narrow(d.Description);
                g.dedicated_total = d.DedicatedVideoMemory;
                adapters_[g.luid] = g;
            }
            a->Release();
        }
        f->Release();
    }

    PDH_HQUERY q_ = nullptr;
    PDH_HCOUNTER util_ = nullptr, ded_ = nullptr, shr_ = nullptr;
    bool ok_ = false;
    std::map<std::string, GpuAdapter> adapters_;
};

class WinProbe final : public Probe {
public:
    WinProbe(std::uint32_t pid, HANDLE h) : h_(h), gpu_(pid) {
        info_.pid = pid;
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        info_.page_size = si.dwPageSize;
        info_.large_page_minimum = GetLargePageMinimum();
        wchar_t buf[MAX_PATH * 2];
        DWORD n = MAX_PATH * 2;
        if (QueryFullProcessImageNameW(h, 0, buf, &n)) {
            std::wstring p(buf, n);
            const auto slash = p.find_last_of(L"\\/");
            info_.name = narrow(slash == std::wstring::npos ? p : p.substr(slash + 1));
        }
    }
    ~WinProbe() override { CloseHandle(h_); }

    const ProcessInfo& info() const override { return info_; }

    bool alive() override { return WaitForSingleObject(h_, 0) == WAIT_TIMEOUT; }

    std::vector<MappedFile> mapped_files() override {
        std::vector<MappedFile> out;
        std::uint64_t addr = 0;
        MEMORY_BASIC_INFORMATION mbi;
        std::uint64_t cur_base = 0;
        while (VirtualQueryEx(h_, reinterpret_cast<LPCVOID>(addr), &mbi, sizeof mbi) == sizeof mbi) {
            const auto region = reinterpret_cast<std::uint64_t>(mbi.BaseAddress);
            const auto alloc = reinterpret_cast<std::uint64_t>(mbi.AllocationBase);
            if (mbi.Type == MEM_MAPPED && mbi.State != MEM_FREE) {
                if (!out.empty() && alloc == cur_base) {
                    out.back().bytes = region + mbi.RegionSize - out.back().base;
                } else {
                    wchar_t name[MAX_PATH * 2];
                    const DWORD n = GetMappedFileNameW(h_, mbi.AllocationBase, name, MAX_PATH * 2);
                    if (n > 0) {
                        MappedFile mf;
                        mf.path = narrow(device_to_dos(std::wstring(name, n)));
                        mf.base = alloc;
                        mf.bytes = region + mbi.RegionSize - alloc;
                        mf.file_offset = 0;  // views of model files map from offset 0 (llama.cpp maps whole files)
                        out.push_back(mf);
                        cur_base = alloc;
                    }
                }
            }
            const std::uint64_t next = region + mbi.RegionSize;
            if (next <= addr) break;
            addr = next;
        }
        return out;
    }

    bool query_pages(std::uint64_t base, std::uint64_t bytes, PageMap& pm, std::string& err) override {
        const std::uint64_t ps = info_.page_size;
        if (bytes == 0 || ps == 0) {
            err = "invalid page query range";
            return false;
        }
        if (bytes > std::numeric_limits<std::uint64_t>::max() - base) {
            err = "page query range overflow";
            return false;
        }
        const std::uint64_t end_addr = base + bytes;
        if (end_addr > std::numeric_limits<std::uint64_t>::max() - (ps - 1)) {
            err = "page query range overflow";
            return false;
        }
        const std::uint64_t first = base / ps;
        const std::uint64_t last = (end_addr + ps - 1) / ps;
        const std::uint64_t count = last - first;
        if (count == 0 || count > kMaxQueryPages) {
            err = "page query span exceeds limit";
            return false;
        }
        pm.base = first * ps;
        pm.page_size = ps;
        try {
            pm.flags.assign(static_cast<std::size_t>(count), 0);
            pm.node.assign(pm.flags.size(), 0);
        } catch (const std::bad_alloc&) {
            pm.flags.clear();
            pm.node.clear();
            err = "out of memory allocating page map";
            return false;
        }
        constexpr std::size_t kBatch = 16384;
        std::vector<PSAPI_WORKING_SET_EX_INFORMATION> ws(kBatch);
        for (std::uint64_t p = first; p < last;) {
            const std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(kBatch, last - p));
            for (std::size_t i = 0; i < n; ++i) {
                ws[i].VirtualAddress = reinterpret_cast<PVOID>((p + i) * ps);
                ws[i].VirtualAttributes.Flags = 0;
            }
            if (!QueryWorkingSetEx(h_, ws.data(), static_cast<DWORD>(n * sizeof(ws[0])))) {
                err = "QueryWorkingSetEx failed: " + last_error_text();
                return false;
            }
            for (std::size_t i = 0; i < n; ++i) {
                // Decode the bit layout directly (documented PSAPI_WORKING_SET_EX_BLOCK),
                // so SDK and MinGW header differences do not matter.
                const auto f = static_cast<std::uint64_t>(ws[i].VirtualAttributes.Flags);
                std::uint8_t fl = 0;
                std::uint8_t node = 0;
                if (f & 1) {
                    fl |= kResident;
                    if (f >> 15 & 1) fl |= kShared;
                    node = static_cast<std::uint8_t>(f >> 16 & 0x3F);
                    if (f >> 22 & 1) fl |= kLocked;
                    if (f >> 23 & 1) fl |= kLargePage;
                }
                pm.flags[static_cast<std::size_t>(p - first + i)] = fl;
                pm.node[static_cast<std::size_t>(p - first + i)] = node;
            }
            p += n;
        }
        return true;
    }

    std::optional<GgufModel> read_mapped_gguf(const std::string& path, GgufError& err) override {
        if (!current_process_elevated()) return ::xray::read_gguf_mapped(path, err);
        HANDLE ptok = nullptr;
        if (!OpenProcessToken(h_, TOKEN_DUPLICATE | TOKEN_QUERY, &ptok)) {
            err.message = "cannot open target process token to read mapped file";
            return std::nullopt;
        }
        HANDLE imp = nullptr;
        const BOOL dup_ok = DuplicateToken(ptok, SecurityImpersonation, &imp);
        CloseHandle(ptok);
        if (!dup_ok || !imp) {
            err.message = "cannot duplicate target process token to read mapped file";
            return std::nullopt;
        }
        const BOOL imp_ok = ImpersonateLoggedOnUser(imp);
        CloseHandle(imp);
        if (!imp_ok) {
            err.message = "cannot impersonate target process to read mapped file";
            return std::nullopt;
        }
        struct RevertGuard {
            ~RevertGuard() { RevertToSelf(); }
        } revert;
        return ::xray::read_gguf_mapped(path, err);
    }

    bool counters(ProcessCounters& c) override {
        PROCESS_MEMORY_COUNTERS_EX m{};
        m.cb = sizeof m;
        if (!GetProcessMemoryInfo(h_, reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&m), sizeof m)) return false;
        c.page_faults = m.PageFaultCount;
        c.working_set = m.WorkingSetSize;
        c.peak_working_set = m.PeakWorkingSetSize;
        c.private_bytes = m.PrivateUsage;
        c.pagefile_bytes = m.PagefileUsage;
        return true;
    }

    GpuSample gpu() override { return gpu_.sample(); }

private:
    ProcessInfo info_;
    HANDLE h_;
    GpuCounters gpu_;
};

}  // namespace

std::unique_ptr<Probe> open_probe(std::uint32_t pid, std::string& err) {
    HANDLE h = OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ | SYNCHRONIZE, FALSE, pid);
    if (!h) {
        err = "OpenProcess(" + std::to_string(pid) + ") failed: " + last_error_text() +
              " (a process running elevated needs X-ray elevated too)";
        return nullptr;
    }
    return std::make_unique<WinProbe>(pid, h);
}

std::vector<std::uint32_t> find_processes(const std::string& name) {
    std::vector<std::uint32_t> out;
    std::string want = lower(name);
    if (want.size() < 4 || want.substr(want.size() - 4) != ".exe") want += ".exe";
    std::vector<unsigned char> self_buf;
    PSID self_sid = nullptr;
    const bool have_self = current_user_sid(self_buf, self_sid);
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) return out;
    PROCESSENTRY32W pe{};
    pe.dwSize = sizeof pe;
    for (BOOL ok = Process32FirstW(snap, &pe); ok; ok = Process32NextW(snap, &pe)) {
        if (lower(narrow(pe.szExeFile)) != want) continue;
        if (!have_self) continue;
        HANDLE hp = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pe.th32ProcessID);
        if (!hp) continue;
        HANDLE ptok = nullptr;
        bool same_owner = false;
        if (OpenProcessToken(hp, TOKEN_QUERY, &ptok)) {
            std::vector<unsigned char> tbuf;
            PSID tsid = nullptr;
            same_owner = get_token_user_sid(ptok, tbuf, tsid) && EqualSid(tsid, self_sid);
            CloseHandle(ptok);
        }
        CloseHandle(hp);
        if (same_owner) out.push_back(pe.th32ProcessID);
    }
    CloseHandle(snap);
    std::sort(out.begin(), out.end());
    return out;
}

std::string platform_name() { return "windows"; }

}  // namespace xray

#endif
