#include "si_link.hpp"

#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <netdb.h>
#include <sys/socket.h>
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
#else
using sock_t = int;
const sock_t kBad = -1;
void close_sock(sock_t s) { ::close(s); }
#endif

bool is_loopback(const std::string& host) {
    return host == "127.0.0.1" || host == "localhost" || host == "::1" || host.rfind("127.", 0) == 0;
}
}  // namespace

std::optional<Json> http_get_json(const std::string& url, const std::string& token, std::string& err, int* status) {
#if defined(_WIN32)
    WsaInit wsa;
#endif
    if (url.rfind("http://", 0) != 0) {
        err = "only http:// loopback URLs are supported for --si";
        return std::nullopt;
    }
    std::string rest = url.substr(7);
    const auto slash = rest.find('/');
    std::string hostport = rest.substr(0, slash);
    const std::string path = slash == std::string::npos ? "/" : rest.substr(slash);
    std::string host = hostport, port = "80";
    if (!hostport.empty() && hostport[0] == '[') {
        const auto rb = hostport.find(']');
        host = hostport.substr(1, rb - 1);
        if (rb + 1 < hostport.size() && hostport[rb + 1] == ':') port = hostport.substr(rb + 2);
    } else if (const auto c = hostport.rfind(':'); c != std::string::npos) {
        host = hostport.substr(0, c);
        port = hostport.substr(c + 1);
    }
    if (!is_loopback(host)) {
        err = "--si must point at a loopback address (plain HTTP)";
        return std::nullopt;
    }
    addrinfo hints{};
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0 || !res) {
        err = "cannot resolve " + host;
        return std::nullopt;
    }
    sock_t s = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (s == kBad || ::connect(s, res->ai_addr, static_cast<int>(res->ai_addrlen)) != 0) {
        freeaddrinfo(res);
        if (s != kBad) close_sock(s);
        err = "cannot connect to " + hostport;
        return std::nullopt;
    }
    freeaddrinfo(res);
#if defined(_WIN32)
    DWORD tv = 5000;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof tv);
#else
    timeval tv{5, 0};
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
#endif
    std::string req = "GET " + path + " HTTP/1.1\r\nHost: " + hostport +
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
    if (status) *status = std::atoi(resp.c_str() + 9);
    std::string body = resp.substr(hdr_end + 4);
    std::string headers = resp.substr(0, hdr_end);
    for (auto& c : headers) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (headers.find("transfer-encoding: chunked") != std::string::npos) {
        std::string out;
        std::size_t p = 0;
        while (p < body.size()) {
            const auto eol = body.find("\r\n", p);
            if (eol == std::string::npos) break;
            const std::size_t n = std::strtoul(body.substr(p, eol - p).c_str(), nullptr, 16);
            if (n == 0) break;
            out += body.substr(eol + 2, n);
            p = eol + 2 + n + 2;
        }
        body.swap(out);
    }
    auto j = Json::parse(body, &err);
    if (!j) err = "health is not JSON: " + err;
    return j;
}

void apply_health(const Json& h, SiInfo& info) {
    if (const Json* id = h.get("instance_id"); id && id->is_string()) info.instance_id = id->str();
    if (const Json* p = h.get("process"); p && p->is_object())
        if (const Json* pid = p->get("pid"); pid && pid->is_number()) info.pid = static_cast<std::uint32_t>(pid->as_int());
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

std::optional<SiInfo> read_ready_file(const std::string& path, std::string& err) {
    // SI writes it by atomic rename; on Windows a reader can briefly hit a
    // sharing violation, so retry the open (docs/SERVER.md, --ready-file).
    for (int attempt = 0; attempt < 20; ++attempt) {
        std::ifstream f(path, std::ios::binary);
        if (f) {
            std::stringstream ss;
            ss << f.rdbuf();
            auto j = Json::parse(ss.str(), &err);
            if (!j) return std::nullopt;
            SiInfo info;
            if (const Json* u = j->get("url"); u && u->is_string()) info.url = u->str();
            if (const Json* p = j->get("pid"); p && p->is_number()) info.pid = static_cast<std::uint32_t>(p->as_int());
            if (const Json* i = j->get("instance_id"); i && i->is_string()) info.instance_id = i->str();
            if (!info.pid) {
                err = "ready file has no pid";
                return std::nullopt;
            }
            return info;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    err = "cannot open ready file " + path;
    return std::nullopt;
}

}  // namespace xray
