#include "gguf.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include "winutil.hpp"
#else
#include <cstdlib>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace xray {
namespace {

// Hard limits so a damaged or hostile header cannot make us allocate without bound.
constexpr std::uint64_t kMaxString = 1ull << 20;      // 1 MiB per string
constexpr std::uint64_t kMaxTensors = 1ull << 20;
constexpr std::uint64_t kMaxKv = 1ull << 20;
constexpr std::uint32_t kMaxDims = 8;
// The GGUF spec says 64; X-ray accepts up to 256 so that a name always fits the
// Observatory's string limit in the events that carry it.
constexpr std::uint64_t kMaxTensorName = 256;
constexpr std::uint64_t kMaxMetaString = 256;
constexpr std::uint64_t kMaxErrorKey = 128;
constexpr std::uint64_t kMinTensorInfoBytes = 32;  // 8 name_len + 4 nd + 8 dim0 + 4 type + 8 offset
constexpr std::uint64_t kMaxInitialTensorReserve = 4096;

class Source {
public:
    virtual ~Source() = default;
    virtual bool read(void* out, std::size_t n) = 0;
    virtual bool skip(std::uint64_t n) = 0;
    virtual std::uint64_t pos() const = 0;
    virtual std::uint64_t remaining() const = 0;
};

class MemSource final : public Source {
public:
    MemSource(const unsigned char* d, std::size_t n) : d_(d), n_(n) {}
    bool read(void* out, std::size_t n) override {
        if (n > n_ - p_) return false;
        std::memcpy(out, d_ + p_, n);
        p_ += n;
        return true;
    }
    bool skip(std::uint64_t n) override {
        if (n > n_ - p_) return false;
        p_ += static_cast<std::size_t>(n);
        return true;
    }
    std::uint64_t pos() const override { return p_; }
    std::uint64_t remaining() const override { return n_ - p_; }

private:
    const unsigned char* d_;
    std::size_t n_;
    std::size_t p_ = 0;
};

template <typename T>
bool rd(Source& s, T& v) {
    return s.read(&v, sizeof(T));  // GGUF is little-endian; so are x86-64 and arm64 hosts
}

// Reads n bytes of string body; the caller has checked n against its limit.
bool rd_string_body(Source& s, std::uint64_t n, std::string& out) {
    out.resize(static_cast<std::size_t>(n));
    return n == 0 || s.read(out.data(), static_cast<std::size_t>(n));
}

// Reads a GGUF string whose declared length is at most kMaxString, keeping at most `cap`
// bytes in `out` and skipping any remaining bytes without allocating them.
bool rd_string_capped(Source& s, std::uint64_t cap, std::string& out, bool* truncated = nullptr) {
    std::uint64_t n = 0;
    if (!rd(s, n) || n > kMaxString) return false;
    const std::uint64_t take = std::min(n, cap);
    if (!rd_string_body(s, take, out)) return false;
    if (n > take) {
        if (!s.skip(n - take)) return false;
        // Avoid splitting a trailing multi-byte UTF-8 sequence when truncated.
        std::size_t back = 0;
        while (back < 3 && back < out.size() &&
               (static_cast<unsigned char>(out[out.size() - 1 - back]) & 0xC0) == 0x80) {
            ++back;
        }
        if (back < out.size()) {
            const unsigned char lead = static_cast<unsigned char>(out[out.size() - 1 - back]);
            std::size_t want = 0;
            if ((lead & 0xE0) == 0xC0) want = 2;
            else if ((lead & 0xF0) == 0xE0) want = 3;
            else if ((lead & 0xF8) == 0xF0) want = 4;
            if (want > back + 1) out.resize(out.size() - 1 - back);
        }
        if (truncated) *truncated = true;
    } else if (truncated) {
        *truncated = false;
    }
    return true;
}

std::uint64_t scalar_size(std::uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

bool skip_value(Source& s, std::uint32_t type, int depth = 0) {
    if (depth > 4) return false;
    if (const std::uint64_t sz = scalar_size(type)) return s.skip(sz);
    if (type == 8) {
        std::uint64_t n = 0;
        return rd(s, n) && s.skip(n);
    }
    if (type == 9) {
        std::uint32_t et = 0;
        std::uint64_t count = 0;
        if (!rd(s, et) || !rd(s, count)) return false;
        if (const std::uint64_t esz = scalar_size(et)) {
            if (count > std::numeric_limits<std::uint64_t>::max() / esz) return false;
            return s.skip(count * esz);
        }
        for (std::uint64_t i = 0; i < count; ++i)
            if (!skip_value(s, et, depth + 1)) return false;
        return true;
    }
    return false;
}

bool fail(GgufError& err, const std::string& m) {
    err.message = m;
    return false;
}

void classify(GgufTensor& t) {
    t.layer = -1;
    t.kind = t.name;
    if (t.name.rfind("blk.", 0) == 0) {
        const std::size_t dot = t.name.find('.', 4);
        if (dot != std::string::npos && dot > 4) {
            int n = 0;
            bool ok = true;
            for (std::size_t i = 4; i < dot; ++i) {
                const char c = t.name[i];
                if (c < '0' || c > '9' || n > 100000) { ok = false; break; }
                n = n * 10 + (c - '0');
            }
            if (ok) {
                t.layer = n;
                t.kind = t.name.substr(dot + 1);
            }
        }
    }
    t.group = tensor_group(t.kind);
}

bool parse(Source& s, std::uint64_t file_bytes, GgufModel& m, GgufError& err) {
    char magic[4];
    if (!s.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) return fail(err, "not a GGUF file (bad magic)");
    if (!rd(s, m.version)) return fail(err, "truncated header");
    if (m.version < 2 || m.version > 3) return fail(err, "unsupported GGUF version " + std::to_string(m.version));
    std::uint64_t n_tensors = 0, n_kv = 0;
    if (!rd(s, n_tensors) || !rd(s, n_kv)) return fail(err, "truncated header");
    if (n_tensors > kMaxTensors || n_kv > kMaxKv) return fail(err, "implausible tensor or key count");

    for (std::uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        bool key_truncated = false;
        std::uint32_t type = 0;
        if (!rd_string_capped(s, kMaxMetaString, key, &key_truncated) || !rd(s, type))
            return fail(err, "truncated metadata");
        if (!key_truncated && key == "general.alignment" && type == 4) {
            if (!rd(s, m.alignment)) return fail(err, "truncated metadata");
            if (m.alignment == 0 || (m.alignment & (m.alignment - 1)) != 0)
                return fail(err, "general.alignment is not a power of two");
        } else if (!key_truncated && (key == "general.architecture" || key == "general.name") && type == 8) {
            std::string v;
            if (!rd_string_capped(s, kMaxMetaString, v)) return fail(err, "truncated metadata");
            (key == "general.name" ? m.name : m.architecture) = std::move(v);
        } else if (!skip_value(s, type)) {
            std::string key_shown = key;
            if (key_truncated || key_shown.size() > kMaxErrorKey) {
                key_shown.resize(std::min<std::size_t>(key_shown.size(), static_cast<std::size_t>(kMaxErrorKey)));
                key_shown += "...";
            }
            return fail(err, "bad metadata value for key " + key_shown);
        }
    }

    const std::uint64_t avail_bytes = std::min(s.remaining(), file_bytes > s.pos() ? file_bytes - s.pos() : 0);
    const std::uint64_t max_fitting = avail_bytes / kMinTensorInfoBytes;
    const std::uint64_t initial_reserve = std::min({n_tensors, max_fitting, kMaxInitialTensorReserve});
    m.tensors.reserve(static_cast<std::size_t>(initial_reserve));
    for (std::uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor t;
        std::uint32_t nd = 0;
        std::uint64_t name_len = 0;
        if (!rd(s, name_len)) return fail(err, "bad tensor info");
        // Checked against the declared length before anything is allocated or read.
        if (name_len > kMaxTensorName)
            return fail(err, "tensor name is " + std::to_string(name_len) + " bytes; the limit is " +
                                 std::to_string(kMaxTensorName) + " bytes");
        if (!rd_string_body(s, name_len, t.name)) return fail(err, "bad tensor info");
        if (!rd(s, nd) || nd == 0 || nd > kMaxDims) return fail(err, "bad tensor info");
        t.dims.resize(nd);
        for (auto& d : t.dims)
            if (!rd(s, d)) return fail(err, "bad tensor info");
        std::uint64_t rel = 0;
        if (!rd(s, t.ggml_type) || !rd(s, rel)) return fail(err, "bad tensor info");
        t.file_offset = rel;  // made absolute below
        m.tensors.push_back(std::move(t));
    }

    const std::uint64_t a = m.alignment;
    m.data_offset = (s.pos() + a - 1) / a * a;
    if (m.data_offset > file_bytes) return fail(err, "tensor data starts past the end of the file");

    for (auto& t : m.tensors) {
        if (t.file_offset > file_bytes - m.data_offset) return fail(err, "tensor " + t.name + " lies past the end of the file");
        t.file_offset += m.data_offset;
        classify(t);
        std::uint64_t block = 0, tb = 0;
        if (ggml_type_layout(t.ggml_type, block, tb)) {
            std::uint64_t n = 1;
            bool overflow = false;
            for (auto d : t.dims) {
                if (d != 0 && n > std::numeric_limits<std::uint64_t>::max() / d) overflow = true;
                n *= d;
            }
            const std::uint64_t blocks = n / block;
            if (overflow || n % block != 0 || blocks > std::numeric_limits<std::uint64_t>::max() / tb)
                return fail(err, "tensor " + t.name + " has a bad shape for its type");
            t.bytes = blocks * tb;
        } else {
            t.size_from_gap = true;
        }
        if (t.layer >= 0) m.layer_count = std::max(m.layer_count, t.layer + 1);
    }
    std::sort(m.tensors.begin(), m.tensors.end(),
              [](const GgufTensor& x, const GgufTensor& y) { return x.file_offset < y.file_offset; });
    for (std::size_t i = 0; i < m.tensors.size(); ++i) {
        auto& t = m.tensors[i];
        const std::uint64_t next = i + 1 < m.tensors.size() ? m.tensors[i + 1].file_offset : file_bytes;
        if (t.size_from_gap) t.bytes = next - t.file_offset;
        if (t.bytes > file_bytes - t.file_offset) return fail(err, "tensor " + t.name + " runs past the end of the file");
    }
    m.file_bytes = file_bytes;
    return true;
}

}  // namespace

bool ggml_type_layout(std::uint32_t type, std::uint64_t& block, std::uint64_t& type_bytes) {
    struct L { std::uint32_t id; std::uint64_t block, bytes; };
    static constexpr L table[] = {
        {0, 1, 4},     {1, 1, 2},     {2, 32, 18},   {3, 32, 20},   {6, 32, 22},   {7, 32, 24},
        {8, 32, 34},   {9, 32, 36},   {10, 256, 84}, {11, 256, 110}, {12, 256, 144}, {13, 256, 176},
        {14, 256, 210}, {15, 256, 292}, {16, 256, 66}, {17, 256, 74}, {18, 256, 98}, {19, 256, 50},
        {20, 32, 18},  {21, 256, 110}, {22, 256, 82}, {23, 256, 136}, {24, 1, 1},   {25, 1, 2},
        {26, 1, 4},    {27, 1, 8},    {28, 1, 8},    {29, 256, 56}, {30, 1, 2},    {34, 256, 54},
        {35, 256, 66}, {39, 32, 17},
    };
    for (const auto& l : table)
        if (l.id == type) {
            block = l.block;
            type_bytes = l.bytes;
            return true;
        }
    return false;
}

const char* ggml_type_name(std::uint32_t type) {
    switch (type) {
        case 0: return "F32"; case 1: return "F16"; case 2: return "Q4_0"; case 3: return "Q4_1";
        case 6: return "Q5_0"; case 7: return "Q5_1"; case 8: return "Q8_0"; case 9: return "Q8_1";
        case 10: return "Q2_K"; case 11: return "Q3_K"; case 12: return "Q4_K"; case 13: return "Q5_K";
        case 14: return "Q6_K"; case 15: return "Q8_K"; case 16: return "IQ2_XXS"; case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS"; case 19: return "IQ1_S"; case 20: return "IQ4_NL"; case 21: return "IQ3_S";
        case 22: return "IQ2_S"; case 23: return "IQ4_XS"; case 24: return "I8"; case 25: return "I16";
        case 26: return "I32"; case 27: return "I64"; case 28: return "F64"; case 29: return "IQ1_M";
        case 30: return "BF16"; case 34: return "TQ1_0"; case 35: return "TQ2_0"; case 39: return "MXFP4";
        default: return "unknown";
    }
}

std::string tensor_group(const std::string& kind) {
    auto has = [&](const char* p) { return kind.find(p) != std::string::npos; };
    if (kind.rfind("token_embd", 0) == 0 || kind.rfind("pos_embd", 0) == 0) return "embd";
    if (kind.rfind("output.", 0) == 0) return "output";
    if (has("norm")) return "norm";
    if (kind.rfind("attn", 0) == 0) return "attn";
    if (kind.rfind("ffn", 0) == 0) return "ffn";
    if (kind.rfind("ssm", 0) == 0) return "ssm";
    return "other";
}

std::optional<GgufModel> parse_gguf(const unsigned char* data, std::size_t size, std::uint64_t file_bytes,
                                    GgufError& err) {
    MemSource s(data, size);
    GgufModel m;
    if (!parse(s, file_bytes, m, err)) return std::nullopt;
    return m;
}

#if defined(_WIN32)
class WinHandleSource final : public Source {
public:
    WinHandleSource(HANDLE h, std::uint64_t size) : h_(h), size_(size) {}
    bool read(void* out, std::size_t n) override {
        if (n > size_ - p_) return false;
        auto* dst = static_cast<unsigned char*>(out);
        std::size_t rem = n;
        while (rem > 0) {
            const DWORD chunk = static_cast<DWORD>(std::min<std::size_t>(rem, 1u << 20));
            DWORD got = 0;
            if (!ReadFile(h_, dst, chunk, &got, nullptr) || got == 0) return false;
            dst += got;
            rem -= got;
            p_ += got;
        }
        return true;
    }
    bool skip(std::uint64_t n) override {
        if (n > size_ - p_) return false;
        p_ += n;
        LARGE_INTEGER li{};
        li.QuadPart = static_cast<LONGLONG>(p_);
        return SetFilePointerEx(h_, li, nullptr, FILE_BEGIN) != 0;
    }
    std::uint64_t pos() const override { return p_; }
    std::uint64_t remaining() const override { return size_ - p_; }

private:
    HANDLE h_;
    std::uint64_t size_;
    std::uint64_t p_ = 0;
};

std::wstring normalize_dos_path(std::wstring p) {
    if (p.rfind(L"\\\\?\\UNC\\", 0) == 0) p = L"\\\\" + p.substr(8);
    else if (p.rfind(L"\\\\?\\", 0) == 0) p.erase(0, 4);
    for (auto& ch : p)
        if (ch == L'/') ch = L'\\';
    return p;
}

bool get_full_path_w(const std::wstring& in, std::wstring& out) {
    DWORD need = GetFullPathNameW(in.c_str(), 0, nullptr, nullptr);
    if (need == 0) return false;
    out.resize(need);
    DWORD got = GetFullPathNameW(in.c_str(), need, out.data(), nullptr);
    if (got == 0 || got >= need) return false;
    out.resize(got);
    return true;
}

bool get_final_path_w(HANDLE h, std::wstring& out) {
    constexpr DWORD kFlags = FILE_NAME_NORMALIZED | VOLUME_NAME_DOS;
    DWORD need = GetFinalPathNameByHandleW(h, nullptr, 0, kFlags);
    if (need == 0) return false;
    out.resize(need);
    DWORD got = GetFinalPathNameByHandleW(h, out.data(), need, kFlags);
    if (got == 0 || got >= need) return false;
    out.resize(got);
    return true;
}
#else
class FdSource final : public Source {
public:
    FdSource(int fd, std::uint64_t size) : fd_(fd), size_(size) {}
    bool read(void* out, std::size_t n) override {
        if (n > size_ - p_) return false;
        auto* dst = static_cast<unsigned char*>(out);
        std::size_t rem = n;
        while (rem > 0) {
            const ssize_t got = ::read(fd_, dst, rem);
            if (got <= 0) return false;
            dst += static_cast<std::size_t>(got);
            rem -= static_cast<std::size_t>(got);
            p_ += static_cast<std::uint64_t>(got);
        }
        return true;
    }
    bool skip(std::uint64_t n) override {
        if (n > size_ - p_) return false;
        p_ += n;
        return ::lseek(fd_, static_cast<off_t>(p_), SEEK_SET) == static_cast<off_t>(p_);
    }
    std::uint64_t pos() const override { return p_; }
    std::uint64_t remaining() const override { return size_ - p_; }

private:
    int fd_;
    std::uint64_t size_;
    std::uint64_t p_ = 0;
};
#endif

std::optional<GgufModel> read_gguf_impl(const std::string& path, bool reject_reparse, GgufError& err) {
#if defined(_WIN32)
    const std::wstring wpath = widen(path);
    if (wpath.empty()) {
        err.message = "cannot open file";
        return std::nullopt;
    }
    const DWORD flags = FILE_ATTRIBUTE_NORMAL | (reject_reparse ? FILE_FLAG_OPEN_REPARSE_POINT : 0);
    const HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                                 flags, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err.message = "cannot open file";
        return std::nullopt;
    }
    struct HandleGuard {
        HANDLE h;
        ~HandleGuard() { CloseHandle(h); }
    } guard{h};
    if (GetFileType(h) != FILE_TYPE_DISK) {
        err.message = "not a regular disk file";
        return std::nullopt;
    }
    BY_HANDLE_FILE_INFORMATION bhfi{};
    if (!GetFileInformationByHandle(h, &bhfi)) {
        err.message = "cannot stat file";
        return std::nullopt;
    }
    if ((bhfi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
        err.message = "not a regular disk file";
        return std::nullopt;
    }
    if (reject_reparse) {
        if ((bhfi.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
            err.message = "refusing to open reparse point";
            return std::nullopt;
        }
        std::wstring full_p, final_p;
        if (!get_full_path_w(wpath, full_p) || !get_final_path_w(h, final_p) ||
            _wcsicmp(normalize_dos_path(full_p).c_str(), normalize_dos_path(final_p).c_str()) != 0) {
            err.message = "refusing to follow symlink or junction";
            return std::nullopt;
        }
    }
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(h, &sz) || sz.QuadPart < 0) {
        err.message = "cannot size file";
        return std::nullopt;
    }
    const std::uint64_t size = static_cast<std::uint64_t>(sz.QuadPart);
    WinHandleSource s(h, size);
    GgufModel m;
    m.path = path;
    if (!parse(s, size, m, err)) return std::nullopt;
    return m;
#else
    const int flags = O_RDONLY | O_CLOEXEC | (reject_reparse ? O_NOFOLLOW : 0);
    const int fd = ::open(path.c_str(), flags);
    if (fd < 0) {
        err.message = "cannot open file";
        return std::nullopt;
    }
    struct FdGuard {
        int fd;
        ~FdGuard() { ::close(fd); }
    } guard{fd};
    struct stat st {};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        err.message = "not a regular disk file";
        return std::nullopt;
    }
    if (reject_reparse) {
        // O_NOFOLLOW only refuses a symlink as the last component. The kernel's name for
        // the file actually opened (/proc/self/fd/N, read from this fd, so no second
        // lookup of `path` that could race a rename) must equal the absolute, normalised
        // path asked for; a symlinked directory on the way makes them differ. Without
        // /proc, or for a name that does not fit, the check fails closed.
        std::error_code ec;
        const std::string want = std::filesystem::absolute(path, ec).lexically_normal().string();
        const std::string link = "/proc/self/fd/" + std::to_string(fd);
        std::string got(4096, '\0');
        const ssize_t n = ::readlink(link.c_str(), got.data(), got.size());
        const bool match = !ec && n > 0 && static_cast<std::size_t>(n) < got.size() &&
                           want == std::string_view(got.data(), static_cast<std::size_t>(n));
        if (!match) {
            err.message = "refusing to follow symlink or junction";
            return std::nullopt;
        }
    }
    const std::uint64_t size = static_cast<std::uint64_t>(st.st_size);
    FdSource s(fd, size);
    GgufModel m;
    m.path = path;
    if (!parse(s, size, m, err)) return std::nullopt;
    return m;
#endif
}

std::optional<GgufModel> read_gguf(const std::string& path, GgufError& err) {
    return read_gguf_impl(path, /*reject_reparse=*/false, err);
}

std::optional<GgufModel> read_gguf_mapped(const std::string& path, GgufError& err) {
    return read_gguf_impl(path, /*reject_reparse=*/true, err);
}

}  // namespace xray
