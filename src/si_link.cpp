#include "si_link.hpp"

#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <aclapi.h>
#include "winutil.hpp"
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>
#endif

namespace xray {

namespace {
#if defined(_WIN32)
using sock_t = SOCKET;
const sock_t kBad = INVALID_SOCKET;
void close_sock(sock_t s) { closesocket(s); }
struct WsaInit {
    WsaInit() {
        WSADATA w;
        WSAStartup(MAKEWORD(2, 2), &w);
    }
    ~WsaInit() { WSACleanup(); }
};

bool get_token_user_sid(HANDLE tok, std::vector<unsigned char>& buf, PSID& sid) {
    DWORD needed = 0;
    GetTokenInformation(tok, TokenUser, nullptr, 0, &needed);
    if (needed == 0) return false;
    buf.resize(needed);
    if (!GetTokenInformation(tok, TokenUser, buf.data(), needed, &needed)) return false;
    sid = reinterpret_cast<TOKEN_USER*>(buf.data())->User.Sid;
    return sid != nullptr;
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

bool current_user_sid(std::vector<unsigned char>& buf, PSID& sid) {
    HANDLE tok = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &tok)) return false;
    const bool ok = get_token_user_sid(tok, buf, sid);
    CloseHandle(tok);
    return ok;
}

bool is_trusted_ready_owner(PSID owner, PSID self_sid) {
    if (!owner) return false;
    if (self_sid && EqualSid(owner, self_sid)) return true;
    if (IsWellKnownSid(owner, WinBuiltinAdministratorsSid)) return true;
    if (IsWellKnownSid(owner, WinLocalSystemSid)) return true;
    return false;
}
#else
using sock_t = int;
const sock_t kBad = -1;
void close_sock(sock_t s) { ::close(s); }
#endif

constexpr std::size_t kMaxReadyFileBytes = 65536;

bool has_ctl_or_space(const std::string& s) {
    for (unsigned char c : s) {
        if (c <= 0x20 || c >= 0x7f) return true;
    }
    return false;
}

std::string lower_ascii(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool is_loopback_ipv4(const in_addr& addr) { return (ntohl(addr.s_addr) >> 24) == 127; }

bool is_loopback_sockaddr(const sockaddr* sa) {
    if (!sa) return false;
    if (sa->sa_family == AF_INET) {
        const auto* in4 = reinterpret_cast<const sockaddr_in*>(sa);
        return is_loopback_ipv4(in4->sin_addr);
    }
    if (sa->sa_family == AF_INET6) {
        const auto* in6 = reinterpret_cast<const sockaddr_in6*>(sa);
        return IN6_IS_ADDR_LOOPBACK(&in6->sin6_addr) != 0;
    }
    return false;
}

bool valid_port_str(const std::string& port) {
    if (port.empty() || port.size() > 5) return false;
    unsigned long v = 0;
    for (char ch : port) {
        if (ch < '0' || ch > '9') return false;
        v = v * 10 + static_cast<unsigned long>(ch - '0');
    }
    return v >= 1 && v <= 65535;
}

struct ParsedLoopbackUrl {
    std::string host;
    std::string port;
    std::string host_header;
    std::string origin;
    std::string path;
    bool is_localhost = false;
};

bool parse_loopback_url(const std::string& url, ParsedLoopbackUrl& out, std::string& err, bool allow_path) {
    if (url.empty() || has_ctl_or_space(url)) {
        err = "invalid --si URL (contains whitespace or control characters)";
        return false;
    }
    if (url.rfind("http://", 0) != 0) {
        err = "only http:// loopback URLs are supported for --si";
        return false;
    }
    const std::string rest = url.substr(7);
    if (rest.find('#') != std::string::npos) {
        err = "invalid --si URL (fragment not allowed)";
        return false;
    }
    const auto slash = rest.find('/');
    const std::string hostport = rest.substr(0, slash);
    const std::string path = slash == std::string::npos ? "/" : rest.substr(slash);
    if (hostport.empty() || hostport.find_first_of("@?#\\") != std::string::npos) {
        err = "invalid host in --si URL";
        return false;
    }
    if (!allow_path && path != "/") {
        err = "ready file url must not include a path or query";
        return false;
    }

    std::string host;
    std::string port = "80";
    bool explicit_port = false;
    bool is_ipv6 = false;
    bool is_localhost = false;

    if (hostport[0] == '[') {
        const auto rb = hostport.find(']');
        if (rb == std::string::npos) {
            err = "malformed IPv6 host in --si URL";
            return false;
        }
        host = hostport.substr(1, rb - 1);
        if (rb + 1 < hostport.size()) {
            if (hostport[rb + 1] != ':') {
                err = "malformed IPv6 host in --si URL";
                return false;
            }
            port = hostport.substr(rb + 2);
            explicit_port = true;
        }
        in6_addr v6{};
        if (inet_pton(AF_INET6, host.c_str(), &v6) != 1 || IN6_IS_ADDR_LOOPBACK(&v6) == 0) {
            err = "--si must point at a loopback address (plain HTTP)";
            return false;
        }
        is_ipv6 = true;
    } else {
        if (hostport.find('[') != std::string::npos || hostport.find(']') != std::string::npos) {
            err = "invalid host in --si URL";
            return false;
        }
        const auto c = hostport.rfind(':');
        if (c != std::string::npos) {
            host = hostport.substr(0, c);
            port = hostport.substr(c + 1);
            explicit_port = true;
        } else {
            host = hostport;
        }
        if (lower_ascii(host) == "localhost") {
            host = "localhost";
            is_localhost = true;
        } else {
            in_addr v4{};
            if (inet_pton(AF_INET, host.c_str(), &v4) != 1 || !is_loopback_ipv4(v4)) {
                err = "--si must point at a loopback address (plain HTTP)";
                return false;
            }
        }
    }

    if (!valid_port_str(port)) {
        err = "invalid port in --si URL";
        return false;
    }

    out.host = host;
    out.port = port;
    out.host_header = (is_ipv6 ? "[" + host + "]" : host) + (explicit_port ? ":" + port : "");
    out.origin = "http://" + out.host_header;
    out.path = path;
    out.is_localhost = is_localhost;
    return true;
}

}  // namespace

std::optional<Json> http_get_json(const std::string& url, const std::string& token, std::string& err, int* status) {
#if defined(_WIN32)
    WsaInit wsa;
#endif
    if (has_ctl_or_space(token)) {
        err = "invalid --si bearer token (contains whitespace or control characters)";
        return std::nullopt;
    }
    ParsedLoopbackUrl parsed;
    if (!parse_loopback_url(url, parsed, err, /*allow_path=*/true)) return std::nullopt;

    addrinfo hints{};
    hints.ai_socktype = SOCK_STREAM;
    if (!parsed.is_localhost) hints.ai_flags = AI_NUMERICHOST;
    addrinfo* res = nullptr;
    if (getaddrinfo(parsed.host.c_str(), parsed.port.c_str(), &hints, &res) != 0 || !res) {
        err = "cannot resolve " + parsed.host;
        return std::nullopt;
    }
    for (addrinfo* rp = res; rp; rp = rp->ai_next) {
        if (!is_loopback_sockaddr(rp->ai_addr)) {
            freeaddrinfo(res);
            err = "--si must point at a loopback address (plain HTTP)";
            return std::nullopt;
        }
    }
    sock_t s = kBad;
    for (addrinfo* rp = res; rp; rp = rp->ai_next) {
        sock_t cand = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (cand == kBad) continue;
        if (::connect(cand, rp->ai_addr, static_cast<int>(rp->ai_addrlen)) == 0) {
            s = cand;
            break;
        }
        close_sock(cand);
    }
    freeaddrinfo(res);
    if (s == kBad) {
        err = "cannot connect to " + parsed.host_header;
        return std::nullopt;
    }
#if defined(_WIN32)
    DWORD tv = 5000;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof tv);
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof tv);
#else
    timeval tv{5, 0};
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
#endif
    std::string req = "GET " + parsed.path + " HTTP/1.1\r\nHost: " + parsed.host_header +
                      "\r\nAccept: application/json\r\nConnection: close\r\n";
    if (!token.empty()) req += "Authorization: Bearer " + token + "\r\n";
    req += "\r\n";
    if (::send(s, req.data(), static_cast<int>(req.size()), 0) != static_cast<int>(req.size())) {
        close_sock(s);
        err = "send failed";
        return std::nullopt;
    }
    std::string resp;
    char buf[8192];
    while (resp.size() < (16u << 20)) {
        const int n = ::recv(s, buf, sizeof buf, 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<std::size_t>(n));
    }
    close_sock(s);
    const auto hdr_end = resp.find("\r\n\r\n");
    if (hdr_end == std::string::npos || resp.size() < 12) {
        err = "malformed HTTP response";
        return std::nullopt;
    }
    if (status) {
        // "HTTP/x.y NNN" then a space or the line end; anything else leaves status 0.
        *status = 0;
        if (resp.compare(0, 5, "HTTP/") == 0 && resp[8] == ' ' && std::isdigit(static_cast<unsigned char>(resp[9])) &&
            std::isdigit(static_cast<unsigned char>(resp[10])) && std::isdigit(static_cast<unsigned char>(resp[11])) &&
            (resp[12] == ' ' || resp[12] == '\r'))
            *status = (resp[9] - '0') * 100 + (resp[10] - '0') * 10 + (resp[11] - '0');
    }
    std::string body = resp.substr(hdr_end + 4);
    std::string headers = resp.substr(0, hdr_end);
    for (auto& c : headers) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (headers.find("transfer-encoding: chunked") != std::string::npos) {
        std::string out;
        if (!decode_chunked_body(body, out, err)) return std::nullopt;
        body.swap(out);
    }
    auto j = Json::parse(body, &err);
    if (!j) err = "health is not JSON: " + err;
    return j;
}

bool decode_chunked_body(const std::string& body, std::string& out, std::string& err, std::size_t max_bytes) {
    out.clear();
    std::size_t p = 0;
    while (p < body.size()) {
        const auto eol = body.find("\r\n", p);
        if (eol == std::string::npos) {
            err = "malformed chunked response: missing chunk size CRLF";
            return false;
        }
        // The size ends at a chunk extension (';') or the line's CRLF. Searching only the
        // size line keeps the decode linear: a search to the end of the body would rescan
        // the rest of it for every chunk (quadratic on many small chunks).
        std::size_t size_end = eol;
        for (std::size_t i = p; i < eol; ++i)
            if (body[i] == ';') {
                size_end = i;
                break;
            }
        while (size_end > p && (body[size_end - 1] == ' ' || body[size_end - 1] == '\t')) --size_end;
        if (size_end == p) {
            err = "malformed chunked response: empty chunk size";
            return false;
        }
        std::uint64_t n = 0;
        for (std::size_t i = p; i < size_end; ++i) {
            const char c = body[i];
            unsigned digit = 0;
            if (c >= '0' && c <= '9') digit = static_cast<unsigned>(c - '0');
            else if (c >= 'a' && c <= 'f') digit = static_cast<unsigned>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') digit = static_cast<unsigned>(c - 'A' + 10);
            else {
                err = "malformed chunked response: non-hex chunk size";
                return false;
            }
            if (n > (std::numeric_limits<std::uint64_t>::max() - digit) / 16) {
                err = "malformed chunked response: chunk size overflow";
                return false;
            }
            n = n * 16 + digit;
            if (n > max_bytes) {
                err = "chunked response exceeds size limit";
                return false;
            }
        }
        const std::size_t data_start = eol + 2;
        if (n == 0) {
            // Final 0-length chunk must end with CRLF (empty trailer) or trailer lines ending with CRLFCRLF.
            if (body.size() - data_start >= 2 && body[data_start] == '\r' && body[data_start + 1] == '\n') return true;
            if (body.find("\r\n\r\n", data_start) != std::string::npos) return true;
            err = "malformed chunked response: missing final CRLF";
            return false;
        }
        if (n > body.size() - data_start) {
            err = "truncated chunked response";
            return false;
        }
        const std::size_t chunk_len = static_cast<std::size_t>(n);
        if (chunk_len > max_bytes - out.size()) {
            err = "chunked response exceeds size limit";
            return false;
        }
        if (body.size() - (data_start + chunk_len) < 2 || body[data_start + chunk_len] != '\r' ||
            body[data_start + chunk_len + 1] != '\n') {
            err = "malformed chunked response: missing chunk terminator CRLF";
            return false;
        }
        out.append(body, data_start, chunk_len);
        p = data_start + chunk_len + 2;
    }
    err = "truncated chunked response: missing terminating chunk";
    return false;
}

void apply_health(const Json& h, SiInfo& info) {
    if (const Json* id = h.get("instance_id"); id && id->is_string()) info.instance_id = id->str();
    if (const Json* p = h.get("process"); p && p->is_object())
        if (const Json* pid = p->get("pid"); pid && pid->is_number()) {
            const long long v = pid->as_int();
            if (v > 0 && v <= static_cast<long long>(std::numeric_limits<std::uint32_t>::max()))
                info.pid = static_cast<std::uint32_t>(v);
        }
    info.models.clear();
    if (const Json* ms = h.get("models"); ms && ms->is_array()) {
        for (const auto& m : ms->items()) {
            SiModelLink l;
            if (const Json* f = m.get("file"); f && f->is_string()) l.file = f->str();
            if (const Json* id = m.get("id"); id && id->is_string()) l.model = id->str();
            // Older servers have no models[].file: a llamacpp model id that is a
            // .gguf file name (or path) still names the file.
            if (l.file.empty() && l.model.size() > 5) {
                std::string tail = l.model.substr(l.model.size() - 5);
                for (auto& c : tail) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                if (tail == ".gguf") l.file = path_basename(l.model);
            }
            if (const Json* mi = m.get("model_instance_id"); mi && mi->is_string()) l.model_instance_id = mi->str();
            if (!l.file.empty()) info.models.push_back(l);
        }
    }
}

bool fetch_si_health(const std::string& si_url, const std::string& token, SiInfo& info, std::string& err,
                     int* status_out) {
    if (si_url.empty()) return false;
    std::string base = si_url;
    while (!base.empty() && base.back() == '/') base.pop_back();
    int status = 0;
    auto h = http_get_json(base + "/v1/sonder/health", token, err, &status);
    if (status_out) *status_out = status;
    if (!h && status == 0) return false;  // no HTTP response at all: http_get_json set err
    // Only a parsed 2xx status is success; 0 (an unparseable status line) is not.
    if (status < 200 || status >= 300) {
        std::string detail;
        if (h && h->is_object()) {
            if (const Json* eo = h->get("error"); eo && eo->is_object()) {
                if (const Json* msg = eo->get("message"); msg && msg->is_string() && !msg->str().empty()) {
                    detail = ": " + msg->str().substr(0, 200);
                }
            }
        }
        err = status == 0 ? std::string("malformed HTTP status line") : "HTTP " + std::to_string(status) + detail;
        return false;
    }
    if (!h) return false;
    if (!h->is_object()) {
        err = "health response is not a JSON object";
        return false;
    }
    apply_health(*h, info);
    return true;
}

std::optional<SiInfo> read_ready_file(const std::string& path, std::string& err) {
    // SI writes it by atomic rename; on Windows a reader can briefly hit a
    // sharing violation, so retry the open (docs/SERVER.md, --ready-file).
    std::string raw;
    bool opened = false;
    for (int attempt = 0; attempt < 20; ++attempt) {
#if defined(_WIN32)
        const HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_READ,
                                     FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                                     FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            opened = true;
            if (GetFileType(h) != FILE_TYPE_DISK) {
                CloseHandle(h);
                err = "ready file must be a regular disk file";
                return std::nullopt;
            }
            if (current_process_elevated()) {
                PSID owner_sid = nullptr;
                PSECURITY_DESCRIPTOR sd = nullptr;
                std::vector<unsigned char> self_buf;
                PSID self_sid = nullptr;
                const bool have_self = current_user_sid(self_buf, self_sid);
                const DWORD sr = GetSecurityInfo(h, SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION, &owner_sid, nullptr,
                                                 nullptr, nullptr, &sd);
                const bool trusted = sr == ERROR_SUCCESS && have_self && is_trusted_ready_owner(owner_sid, self_sid);
                if (sd) LocalFree(sd);
                if (!trusted) {
                    CloseHandle(h);
                    err = "ready file is not owned by the current user or Administrators";
                    return std::nullopt;
                }
            }
            LARGE_INTEGER sz{};
            if (!GetFileSizeEx(h, &sz) || sz.QuadPart < 0 ||
                static_cast<std::uint64_t>(sz.QuadPart) > kMaxReadyFileBytes) {
                CloseHandle(h);
                err = "ready file is too large or unreadable";
                return std::nullopt;
            }
            raw.resize(static_cast<std::size_t>(sz.QuadPart));
            std::size_t off = 0;
            while (off < raw.size()) {
                DWORD got = 0;
                if (!ReadFile(h, raw.data() + off, static_cast<DWORD>(raw.size() - off), &got, nullptr) || got == 0) {
                    CloseHandle(h);
                    err = "cannot read ready file";
                    return std::nullopt;
                }
                off += got;
            }
            CloseHandle(h);
            break;
        }
#else
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd >= 0) {
            opened = true;
            struct stat st {};
            if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
                static_cast<std::uint64_t>(st.st_size) > kMaxReadyFileBytes) {
                ::close(fd);
                err = "ready file must be a small regular file";
                return std::nullopt;
            }
            if (geteuid() == 0) {
                const bool owner_ok = (st.st_uid == getuid() || st.st_uid == 0);
                const bool perms_ok = (st.st_mode & (S_IWGRP | S_IWOTH)) == 0;
                if (!owner_ok || !perms_ok) {
                    ::close(fd);
                    err = "ready file has untrusted ownership or permissions";
                    return std::nullopt;
                }
            }
            raw.resize(static_cast<std::size_t>(st.st_size));
            std::size_t off = 0;
            while (off < raw.size()) {
                const ssize_t got = ::read(fd, raw.data() + off, raw.size() - off);
                if (got <= 0) {
                    ::close(fd);
                    err = "cannot read ready file";
                    return std::nullopt;
                }
                off += static_cast<std::size_t>(got);
            }
            ::close(fd);
            break;
        }
#endif
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (!opened) {
        err = "cannot open ready file " + path;
        return std::nullopt;
    }

    auto j = Json::parse(raw, &err);
    if (!j) return std::nullopt;
    err.clear();  // drop messages from earlier open retries; on success err only carries a warning
    SiInfo info;
    if (const Json* u = j->get("url"); u && u->is_string()) {
        if (!u->str().empty()) {
            ParsedLoopbackUrl parsed;
            std::string url_err;
            if (parse_loopback_url(u->str(), parsed, url_err, /*allow_path=*/false)) {
                info.url = parsed.origin;
            } else {
                // Not fatal: SI may be bound to a LAN address. Drop the URL (never contact a
                // non-loopback host) and keep the pid; the caller prints err as a warning.
                err = "ignoring ready file url (" + url_err + "); attaching by pid only";
            }
        }
    }
    if (const Json* p = j->get("pid"); p && p->is_number()) {
        const long long v = p->as_int();
        if (v <= 0 || v > static_cast<long long>(std::numeric_limits<std::uint32_t>::max())) {
            err = "ready file has invalid pid";
            return std::nullopt;
        }
        info.pid = static_cast<std::uint32_t>(v);
    }
    if (const Json* i = j->get("instance_id"); i && i->is_string()) info.instance_id = i->str();
    if (!info.pid) {
        err = "ready file has no pid";
        return std::nullopt;
    }
    return info;
}

bool verify_si_target_pid(std::uint32_t pid, std::string& err) {
#if defined(_WIN32)
    if (!current_process_elevated()) return true;
    std::vector<unsigned char> self_buf;
    PSID self_sid = nullptr;
    if (!current_user_sid(self_buf, self_sid)) {
        err = "cannot verify current user SID for elevated attach";
        return false;
    }
    const HANDLE hp = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!hp) {
        err = "cannot query owner of pid " + std::to_string(pid) + " from --si/--si-ready-file: " + last_error_text();
        return false;
    }
    HANDLE ptok = nullptr;
    if (!OpenProcessToken(hp, TOKEN_QUERY, &ptok)) {
        CloseHandle(hp);
        err = "cannot verify owner of pid " + std::to_string(pid) +
              " from --si/--si-ready-file (pass --pid explicitly to override)";
        return false;
    }
    std::vector<unsigned char> target_buf;
    PSID target_sid = nullptr;
    const bool ok = get_token_user_sid(ptok, target_buf, target_sid) && EqualSid(target_sid, self_sid);
    CloseHandle(ptok);
    CloseHandle(hp);
    if (!ok) {
        err = "refusing to attach elevated X-ray to pid " + std::to_string(pid) +
              " from --si/--si-ready-file: process does not belong to the current user (pass --pid explicitly to "
              "override)";
        return false;
    }
    return true;
#else
    if (geteuid() != 0) return true;
    struct stat st {};
    const std::string proc_path = "/proc/" + std::to_string(pid);
    if (::stat(proc_path.c_str(), &st) != 0) {
        err = "cannot verify owner of pid " + std::to_string(pid) + " from --si/--si-ready-file";
        return false;
    }
    if (st.st_uid != getuid() && st.st_uid != geteuid()) {
        err = "refusing to attach root X-ray to pid " + std::to_string(pid) +
              " from --si/--si-ready-file: process belongs to another user (pass --pid explicitly to override)";
        return false;
    }
    return true;
#endif
}

}  // namespace xray
