#include "faults.hpp"

#include <limits>

namespace xray {

namespace {
constexpr std::wstring_view kSessionPrefix = L"SonderXrayHardFaults-";

wchar_t ascii_lower(wchar_t c) { return c >= L'A' && c <= L'Z' ? static_cast<wchar_t>(c - L'A' + L'a') : c; }

bool ascii_iequal(std::wstring_view a, std::wstring_view b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (ascii_lower(a[i]) != ascii_lower(b[i])) return false;
    return true;
}

std::wstring_view file_name_of(std::wstring_view path) {
    const auto slash = path.find_last_of(L"\\/");
    return slash == std::wstring_view::npos ? path : path.substr(slash + 1);
}
}  // namespace

std::wstring etw_session_name(std::uint32_t self_pid) {
    return std::wstring(kSessionPrefix) + std::to_wstring(self_pid);
}

std::uint32_t etw_session_owner_pid(std::wstring_view name) {
    if (name.size() <= kSessionPrefix.size() || name.substr(0, kSessionPrefix.size()) != kSessionPrefix) return 0;
    const std::wstring_view digits = name.substr(kSessionPrefix.size());
    if (digits.size() > 10 || digits[0] == L'0') return 0;
    std::uint64_t v = 0;
    for (const wchar_t c : digits) {
        if (c < L'0' || c > L'9') return 0;
        v = v * 10 + static_cast<std::uint64_t>(c - L'0');  // at most 10 digits: cannot overflow 64 bits
    }
    if (v > std::numeric_limits<std::uint32_t>::max()) return 0;
    return static_cast<std::uint32_t>(v);
}

bool etw_session_is_stale(std::wstring_view name, std::uint32_t self_pid, EtwOwnerState (*owner_state)(std::uint32_t)) {
    if (name == kLegacyEtwSessionName) return true;
    const std::uint32_t owner = etw_session_owner_pid(name);
    if (owner == 0 || owner == self_pid || owner_state == nullptr) return false;
    const EtwOwnerState st = owner_state(owner);
    return st == EtwOwnerState::dead || st == EtwOwnerState::live_other;
}

bool is_xray_image(std::wstring_view image_path, std::wstring_view own_image_path) {
    const std::wstring_view file = file_name_of(image_path);
    if (file.empty()) return false;
    if (ascii_iequal(file, L"sonder-xray.exe")) return true;
    const std::wstring_view own = file_name_of(own_image_path);
    return !own.empty() && ascii_iequal(file, own);
}

bool etw_fault_matches_target(std::uint32_t event_pid, std::uint32_t target_pid, bool tid_in_target) {
    // A HardFault event's header names the faulting process, or carries -1 when the kernel
    // logged it outside that context. Microsoft's TraceEvent parser
    // (KernelTraceEventParser.cs, MemoryHardFaultTraceData.FixupData) replaces the header
    // ThreadId/ProcessId only when they are -1, and its Dispatch asserts the payload
    // TThreadId equals the header ThreadId. So fall back to the thread id only when the
    // header carries no specific user process (unknown 0xFFFFFFFF, or Idle 0 / System 4);
    // a different valid PID must not match a recycled TID (finding M10-08).
    if (event_pid == target_pid) return true;
    if (event_pid != 0 && event_pid != 4 && event_pid != 0xFFFFFFFFu) return false;
    return tid_in_target;
}

void merge_thread_snapshot(std::unordered_set<std::uint32_t>& snapshot, const std::vector<ThreadEvent>& during) {
    for (const ThreadEvent& e : during) {
        if (e.started)
            snapshot.insert(e.tid);
        else
            snapshot.erase(e.tid);
    }
}

}  // namespace xray

#if defined(_WIN32)

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <evntcons.h>
#include <evntrace.h>
#include <tlhelp32.h>

#include <atomic>
#include <cstddef>
#include <chrono>
#include <cstring>
#include <iterator>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <vector>

#include "winutil.hpp"

namespace xray {
namespace {

// Kernel "PageFault_V2" MOF class; opcode 32 is PageFault_HardFault.
constexpr GUID kPageFaultGuid = {0x3d6fa8d3, 0xfe05, 0x11d0, {0x9d, 0xda, 0x00, 0xc0, 0x4f, 0xd7, 0xba, 0x7c}};
// Kernel "Thread_V2" MOF class; opcodes 1/3 are Start/DCStart, 2/4 are End/DCEnd.
constexpr GUID kThreadGuid = {0x3d6fa8d1, 0xfe05, 0x11d0, {0x9d, 0xda, 0x00, 0xc0, 0x4f, 0xd7, 0xba, 0x7c}};
constexpr UCHAR kOpHardFault = 32;
constexpr UCHAR kOpThreadStart = 1;
constexpr UCHAR kOpThreadEnd = 2;
constexpr UCHAR kOpThreadDcStart = 3;
constexpr UCHAR kOpThreadDcEnd = 4;
constexpr std::size_t kMaxPending = 1u << 20;

#ifndef EVENT_TRACE_SYSTEM_LOGGER_MODE
#define EVENT_TRACE_SYSTEM_LOGGER_MODE 0x02000000
#endif

// QueryPerformanceCounter ticks to nanoseconds without overflow: whole seconds and the
// remainder are converted separately (the remainder is below freq, so remainder * 1e9
// fits in 64 bits for any frequency under 18.4 GHz).
std::uint64_t qpc_to_ns(LONGLONG ticks, std::uint64_t freq) {
    if (ticks <= 0 || freq == 0) return 0;
    const auto t = static_cast<std::uint64_t>(ticks);
    return (t / freq) * 1000000000ull + (t % freq) * 1000000000ull / freq;
}

std::uint64_t qpc_frequency() {
    LARGE_INTEGER f{};
    QueryPerformanceFrequency(&f);  // cannot fail on Windows XP and later
    return f.QuadPart > 0 ? static_cast<std::uint64_t>(f.QuadPart) : 0;
}

struct Props {
    EVENT_TRACE_PROPERTIES p;
    wchar_t name[64];
};

void init_props(Props& pr) {
    std::memset(&pr, 0, sizeof pr);
    pr.p.Wnode.BufferSize = sizeof pr;
    pr.p.Wnode.Flags = WNODE_FLAG_TRACED_GUID;
    pr.p.Wnode.ClientContext = 1;  // QPC timestamps (kept raw by PROCESS_TRACE_MODE_RAW_TIMESTAMP below)
    pr.p.LogFileMode = EVENT_TRACE_REAL_TIME_MODE | EVENT_TRACE_SYSTEM_LOGGER_MODE;
    pr.p.EnableFlags = EVENT_TRACE_FLAG_MEMORY_HARD_FAULTS | EVENT_TRACE_FLAG_THREAD;
    pr.p.BufferSize = 256;  // KiB
    pr.p.MinimumBuffers = 16;
    pr.p.MaximumBuffers = 64;
    pr.p.FlushTimer = 1;
    pr.p.LoggerNameOffset = offsetof(Props, name);
}

std::wstring own_image_path() {
    std::wstring buf(MAX_PATH, L'\0');
    for (int i = 0; i < 6; ++i) {
        const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
        if (n == 0) return {};
        if (n < buf.size()) {
            buf.resize(n);
            return buf;
        }
        buf.resize(buf.size() * 2);
    }
    return {};
}

// Liveness and image of the process that owns a per-PID session name. The image check
// catches PID reuse: a live process under that PID that is not an X-ray cannot own it.
EtwOwnerState xray_owner_state(std::uint32_t pid) {
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!h) return GetLastError() == ERROR_INVALID_PARAMETER ? EtwOwnerState::dead : EtwOwnerState::unknown;
    EtwOwnerState st = EtwOwnerState::unknown;
    DWORD code = 0;
    if (GetExitCodeProcess(h, &code) && code != STILL_ACTIVE) {
        st = EtwOwnerState::dead;
    } else {
        std::wstring img(32768, L'\0');
        DWORD n = static_cast<DWORD>(img.size());
        if (QueryFullProcessImageNameW(h, 0, img.data(), &n)) {
            img.resize(n);
            static const std::wstring own = own_image_path();
            st = is_xray_image(img, own) ? EtwOwnerState::live_xray : EtwOwnerState::live_other;
        }
    }
    CloseHandle(h);
    return st;
}

// Stops X-ray hard-fault sessions left behind by an X-ray that crashed or was killed:
// kernel system-logger sessions outlive their process and only a few can exist at once.
// Best effort: enumeration or stop failures are ignored (only the first kMaxSessions
// sessions are looked at), and the following StartTrace reports the real error if no
// session can be had. Runs once per tracer start; allocates about 270 KiB, freed on return.
void stop_stale_sessions(std::uint32_t self_pid) {
    struct Slot {
        EVENT_TRACE_PROPERTIES p;
        wchar_t logger[1024];  // ETW session names are at most 1024 characters
        wchar_t file[1024];
    };
    constexpr ULONG kMaxSessions = 64;  // the default ETW session limit
    std::vector<Slot> slots(kMaxSessions);
    std::vector<PEVENT_TRACE_PROPERTIES> ptrs(kMaxSessions);
    for (ULONG i = 0; i < kMaxSessions; ++i) {
        std::memset(&slots[i], 0, sizeof(Slot));
        slots[i].p.Wnode.BufferSize = sizeof(Slot);
        slots[i].p.LoggerNameOffset = offsetof(Slot, logger);
        slots[i].p.LogFileNameOffset = offsetof(Slot, file);
        ptrs[i] = &slots[i].p;
    }
    ULONG count = 0;
    const ULONG st = QueryAllTracesW(ptrs.data(), kMaxSessions, &count);
    if (st != ERROR_SUCCESS && st != ERROR_MORE_DATA) return;
    if (count > kMaxSessions) count = kMaxSessions;
    for (ULONG i = 0; i < count; ++i) {
        Slot& s = slots[i];
        s.logger[std::size(s.logger) - 1] = L'\0';
        const std::wstring name(s.logger);
        if (!etw_session_is_stale(name, self_pid, &xray_owner_state)) continue;
        Props pr;
        init_props(pr);
        ControlTraceW(0, name.c_str(), &pr.p, EVENT_TRACE_CONTROL_STOP);
    }
}

class EtwTracer final : public FaultTracer {
public:
    explicit EtwTracer(std::uint32_t pid)
        : pid_(pid), qpc_freq_(qpc_frequency()), session_name_(etw_session_name(GetCurrentProcessId())) {}

    ~EtwTracer() override {
        stopping_ = true;
        if (session_ != 0) {
            Props pr;
            init_props(pr);
            ControlTraceW(session_, nullptr, &pr.p, EVENT_TRACE_CONTROL_STOP);
            session_ = 0;
        }
        if (trace_ != INVALID_PROCESSTRACE_HANDLE) {
            CloseTrace(trace_);
            trace_ = INVALID_PROCESSTRACE_HANDLE;
        }
        if (consumer_.joinable()) consumer_.join();
        if (refresher_.joinable()) refresher_.join();
    }

    bool start(std::string& err) {
        // Sessions of X-rays that died without stopping theirs (the legacy fixed name, or a
        // per-PID name whose process is gone or was reused), then one left under our own
        // PID by an earlier process that had it. A live X-ray's session is never touched.
        stop_stale_sessions(GetCurrentProcessId());
        Props pr;
        init_props(pr);
        ControlTraceW(0, session_name_.c_str(), &pr.p, EVENT_TRACE_CONTROL_STOP);
        init_props(pr);
        const ULONG st = StartTraceW(&session_, session_name_.c_str(), &pr.p);
        if (st != ERROR_SUCCESS) {
            err = st == ERROR_ACCESS_DENIED ? "hard-fault tracing needs an elevated (Administrator) X-ray"
                                            : "StartTrace failed: " + last_error_text(st);
            return false;
        }
        refresh_threads();
        EVENT_TRACE_LOGFILEW lf{};
        lf.LoggerName = const_cast<wchar_t*>(session_name_.c_str());
        // RAW_TIMESTAMP: without it ETW converts EVENT_HEADER::TimeStamp to system time
        // (FILETIME, 100 ns since 1601); with it the value stays in the clock the session
        // was started with, which is QPC (ClientContext = 1), so it compares with now_ns().
        lf.ProcessTraceMode =
            PROCESS_TRACE_MODE_REAL_TIME | PROCESS_TRACE_MODE_EVENT_RECORD | PROCESS_TRACE_MODE_RAW_TIMESTAMP;
        lf.EventRecordCallback = &EtwTracer::on_event;
        lf.Context = this;
        trace_ = OpenTraceW(&lf);
        if (trace_ == INVALID_PROCESSTRACE_HANDLE) {
            err = "OpenTrace failed: " + last_error_text();
            Props stop_pr;
            init_props(stop_pr);
            ControlTraceW(session_, nullptr, &stop_pr.p, EVENT_TRACE_CONTROL_STOP);
            session_ = 0;
            return false;
        }
        consumer_ = std::thread([this] {
            const ULONG rc = ProcessTrace(&trace_, 1, nullptr, nullptr);
            if (!stopping_.load()) {
                {
                    std::lock_guard<std::mutex> l(fail_mu_);
                    failure_reason_ = rc == ERROR_SUCCESS ? "ETW session stopped externally"
                                                          : "ProcessTrace failed: " + last_error_text(rc);
                }
                alive_.store(false);
            }
        });
        refresher_ = std::thread([this] {
            while (!stopping_) {
                for (int i = 0; i < 20 && !stopping_; ++i)
                    std::this_thread::sleep_for(std::chrono::milliseconds(25));
                if (!stopping_) refresh_threads();
            }
        });
        return true;
    }

    std::vector<HardFault> drain() override {
        std::lock_guard<std::mutex> l(mu_);
        std::vector<HardFault> out;
        out.swap(pending_);
        return out;
    }

    std::uint64_t dropped() const override { return dropped_.load(); }

    std::uint64_t now_ns() const override {
        LARGE_INTEGER c{};
        QueryPerformanceCounter(&c);
        return qpc_to_ns(c.QuadPart, qpc_freq_);
    }

    bool alive() const override { return alive_.load(); }

    std::string failure_reason() const override {
        std::lock_guard<std::mutex> l(fail_mu_);
        return failure_reason_;
    }

private:
    static void WINAPI on_event(PEVENT_RECORD r) {
        auto* self = static_cast<EtwTracer*>(r->UserContext);
        if (!self) return;
        const auto op = r->EventHeader.EventDescriptor.Opcode;
        if (IsEqualGUID(r->EventHeader.ProviderId, kPageFaultGuid) && op == kOpHardFault) {
            self->hard_fault(r);
        } else if (IsEqualGUID(r->EventHeader.ProviderId, kThreadGuid) &&
                   (op == kOpThreadStart || op == kOpThreadEnd || op == kOpThreadDcStart || op == kOpThreadDcEnd)) {
            self->thread_event(r, op == kOpThreadStart || op == kOpThreadDcStart);
        }
    }

    void thread_event(PEVENT_RECORD r, bool started) {
        if (r->UserDataLength < 8) return;
        const auto* d = static_cast<const unsigned char*>(r->UserData);
        std::uint32_t proc_id = 0, tid = 0;
        std::memcpy(&proc_id, d, 4);
        std::memcpy(&tid, d + 4, 4);
        std::lock_guard<std::mutex> l(tmu_);
        if (started) {
            if (proc_id == pid_) threads_.insert(tid);
        } else {
            threads_.erase(tid);
        }
        if (snapshot_open_ && proc_id == pid_) during_snapshot_.push_back({tid, started});
    }

    void hard_fault(PEVENT_RECORD r) {
        const bool p64 = (r->EventHeader.Flags & EVENT_HEADER_FLAG_64_BIT_HEADER) != 0;
        const std::size_t ptr = p64 ? 8 : 4;
        const std::size_t need = 8 + 8 + ptr + ptr + 4 + 4;
        if (r->UserDataLength < need) return;
        const auto* d = static_cast<const unsigned char*>(r->UserData);
        std::uint64_t va = 0;
        std::memcpy(&va, d + 16, ptr);
        std::uint32_t tid = 0, bytes = 0;
        std::memcpy(&tid, d + 16 + 2 * ptr, 4);
        std::memcpy(&bytes, d + 16 + 2 * ptr + 4, 4);
        const bool mine = etw_fault_matches_target(r->EventHeader.ProcessId, pid_, owns_thread(tid));
        if (!mine) return;
        std::lock_guard<std::mutex> l(mu_);
        if (pending_.size() >= kMaxPending) {
            ++dropped_;
            return;
        }
        pending_.push_back({va, bytes, qpc_to_ns(r->EventHeader.TimeStamp.QuadPart, qpc_freq_)});
    }

    bool owns_thread(std::uint32_t tid) {
        std::lock_guard<std::mutex> l(tmu_);
        return threads_.count(tid) != 0;
    }

    // Replaces the thread set with a fresh snapshot. ETW Thread Start/End events of the
    // target that arrive while the snapshot is being taken are recorded and folded in
    // afterwards (merge_thread_snapshot), so a thread that started after the snapshot was
    // captured is not dropped and one that ended after it is not resurrected. Called from
    // start() before the consumer and refresher exist, then only by the refresher thread,
    // so two refreshes never overlap.
    void refresh_threads() {
        {
            std::lock_guard<std::mutex> l(tmu_);
            during_snapshot_.clear();
            snapshot_open_ = true;
        }
        std::unordered_set<std::uint32_t> t;
        HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if (snap != INVALID_HANDLE_VALUE) {
            THREADENTRY32 te{};
            te.dwSize = sizeof te;
            for (BOOL ok = Thread32First(snap, &te); ok; ok = Thread32Next(snap, &te))
                if (te.th32OwnerProcessID == pid_) t.insert(te.th32ThreadID);
            CloseHandle(snap);
        }
        std::lock_guard<std::mutex> l(tmu_);
        snapshot_open_ = false;
        if (snap != INVALID_HANDLE_VALUE) {
            merge_thread_snapshot(t, during_snapshot_);
            threads_.swap(t);
        }
        during_snapshot_.clear();
    }

    std::uint32_t pid_;
    const std::uint64_t qpc_freq_;  // set once before the consumer thread starts; read-only after
    const std::wstring session_name_;
    TRACEHANDLE session_ = 0;
    TRACEHANDLE trace_ = INVALID_PROCESSTRACE_HANDLE;
    std::thread consumer_, refresher_;
    std::atomic<bool> stopping_{false};
    std::atomic<bool> alive_{true};
    mutable std::mutex fail_mu_;
    std::string failure_reason_;
    std::mutex mu_, tmu_;
    std::vector<HardFault> pending_;
    std::unordered_set<std::uint32_t> threads_;          // guarded by tmu_
    bool snapshot_open_ = false;                         // guarded by tmu_
    std::vector<ThreadEvent> during_snapshot_;           // guarded by tmu_; only while snapshot_open_
    std::atomic<std::uint64_t> dropped_{0};
};

}  // namespace

std::unique_ptr<FaultTracer> start_fault_tracer(std::uint32_t pid, std::string& err) {
    auto t = std::make_unique<EtwTracer>(pid);
    if (!t->start(err)) return nullptr;
    return t;
}

}  // namespace xray

#else

namespace xray {
std::unique_ptr<FaultTracer> start_fault_tracer(std::uint32_t, std::string& err) {
    err = "hard-fault tracing is implemented for Windows (ETW) only";
    return nullptr;
}
}  // namespace xray

#endif
