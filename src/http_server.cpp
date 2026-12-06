#include "http_server.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>
#include <map>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
using sock_t = SOCKET;
#define XRAY_BAD_SOCK INVALID_SOCKET
static void close_sock(sock_t s) { closesocket(s); }
static constexpr int kSendFlags = 0;
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
using sock_t = int;
#define XRAY_BAD_SOCK (-1)
static void close_sock(sock_t s) { ::close(s); }
static constexpr int kSendFlags = MSG_NOSIGNAL;
#endif

namespace xray {
namespace {

std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool send_all(sock_t s, const std::string& data) {
    std::size_t off = 0;
    while (off < data.size()) {
        const int n = ::send(s, data.data() + off, static_cast<int>(std::min<std::size_t>(data.size() - off, 1 << 20)),
                             kSendFlags);
        if (n <= 0) return false;
        off += static_cast<std::size_t>(n);
    }
    return true;
}

struct Request {
    std::string method, path, query;
    std::map<std::string, std::string> headers;  // lower-case names
    std::string header(const std::string& k) const {
        auto it = headers.find(k);
        return it == headers.end() ? std::string() : it->second;
    }
    std::string param(const std::string& k) const {
        std::size_t p = 0;
        while (p <= query.size()) {
            auto amp = query.find('&', p);
            if (amp == std::string::npos) amp = query.size();
            const std::string kv = query.substr(p, amp - p);
            const auto eq = kv.find('=');
            if (kv.substr(0, eq) == k) return eq == std::string::npos ? std::string() : kv.substr(eq + 1);
            p = amp + 1;
        }
        return {};
    }
    bool has_param(const std::string& k) const {
        return ("&" + query + "&").find("&" + k + "=") != std::string::npos ||
               ("&" + query + "&").find("&" + k + "&") != std::string::npos;
    }
};

std::string url_decode(const std::string& s) {
    std::string o;
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size() && std::isxdigit(static_cast<unsigned char>(s[i + 1])) &&
            std::isxdigit(static_cast<unsigned char>(s[i + 2]))) {
            o += static_cast<char>(std::stoi(s.substr(i + 1, 2), nullptr, 16));
            i += 2;
        } else {
            o += s[i] == '+' ? ' ' : s[i];
        }
    }
    return o;
}

bool read_request(sock_t s, Request& r) {
    std::string buf;
    char tmp[2048];
    while (buf.find("\r\n\r\n") == std::string::npos) {
        if (buf.size() > 16384) return false;
        const int n = ::recv(s, tmp, sizeof tmp, 0);
        if (n <= 0) return false;
        buf.append(tmp, static_cast<std::size_t>(n));
    }
    const auto end = buf.find("\r\n\r\n");
    std::size_t p = buf.find("\r\n");
    const std::string line = buf.substr(0, p);
    const auto sp1 = line.find(' '), sp2 = line.rfind(' ');
    if (sp1 == std::string::npos || sp2 == sp1) return false;
    r.method = line.substr(0, sp1);
    std::string target = line.substr(sp1 + 1, sp2 - sp1 - 1);
    const auto q = target.find('?');
    r.path = target.substr(0, q);
    r.query = q == std::string::npos ? "" : target.substr(q + 1);
    while (p < end) {
        const auto next = buf.find("\r\n", p + 2);
        const std::string h = buf.substr(p + 2, next - p - 2);
        const auto colon = h.find(':');
        if (colon != std::string::npos) {
            std::string v = h.substr(colon + 1);
            while (!v.empty() && v.front() == ' ') v.erase(0, 1);
            while (!v.empty() && (v.back() == ' ' || v.back() == '\t')) v.pop_back();
            r.headers[lower(h.substr(0, colon))] = v;
        }
        p = next;
    }
    return true;
}

const char* reason(int code) {
    switch (code) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 429: return "Too Many Requests";
        default: return "Error";
    }
}

bool constant_time_equal(const std::string& a, const std::string& b) {
    unsigned char d = a.size() == b.size() ? 0 : 1;
    const std::size_t n = std::max(a.size(), b.size());
    for (std::size_t i = 0; i < n; ++i)
        d |= static_cast<unsigned char>((i < a.size() ? a[i] : 0) ^ (i < b.size() ? b[i] : 0));
    return d == 0;
}

}  // namespace

std::vector<std::string> default_cors_origins() {
    return {"http://127.0.0.1:5173", "http://localhost:5173", "http://127.0.0.1:4173",
            "http://localhost:4173", "tauri://localhost",     "http://tauri.localhost",
            "https://tauri.localhost"};
}

HttpServer::HttpServer(TelemetryHub& hub, ServerOptions opts) : hub_(hub), opts_(std::move(opts)) {}

HttpServer::~HttpServer() { stop(); }

void HttpServer::route(const std::string& path, JsonRoute fn) { routes_.emplace_back(path, std::move(fn)); }

std::string HttpServer::base_url() const {
    const std::string h = opts_.host.find(':') != std::string::npos ? "[" + opts_.host + "]" : opts_.host;
    return "http://" + h + ":" + std::to_string(bound_port_);
}

bool HttpServer::start(std::string& err) {
#if defined(_WIN32)
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        err = "WSAStartup failed";
        return false;
    }
#endif
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_NUMERICHOST | AI_PASSIVE;
    addrinfo* res = nullptr;
    const std::string port = std::to_string(opts_.port);
    if (getaddrinfo(opts_.host.c_str(), port.c_str(), &hints, &res) != 0 || !res) {
        err = "bad listen address " + opts_.host + " (give a numeric IP, for example 127.0.0.1)";
        return false;
    }
    sock_t s = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (s == XRAY_BAD_SOCK) {
        freeaddrinfo(res);
        err = "socket() failed";
        return false;
    }
#if !defined(_WIN32)
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
#else
    BOOL excl = TRUE;
    setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&excl), sizeof excl);
#endif
    if (::bind(s, res->ai_addr, static_cast<int>(res->ai_addrlen)) != 0 || ::listen(s, 16) != 0) {
        freeaddrinfo(res);
        close_sock(s);
        err = "cannot listen on " + opts_.host + ":" + port + " (port in use?)";
        return false;
    }
    freeaddrinfo(res);
    sockaddr_storage ss{};
    socklen_t sl = sizeof ss;
    getsockname(s, reinterpret_cast<sockaddr*>(&ss), &sl);
    bound_port_ = ntohs(ss.ss_family == AF_INET6 ? reinterpret_cast<sockaddr_in6*>(&ss)->sin6_port
                                                 : reinterpret_cast<sockaddr_in*>(&ss)->sin_port);
    listen_fd_ = static_cast<std::intptr_t>(s);
    running_ = true;
    acceptor_ = std::thread([this] { accept_loop(); });
    return true;
}

void HttpServer::stop() {
    if (!running_.exchange(false)) return;
    hub_.shutdown();
    const sock_t s = static_cast<sock_t>(listen_fd_);
#if defined(_WIN32)
    closesocket(s);
#else
    ::shutdown(s, SHUT_RDWR);
    ::close(s);
#endif
    if (acceptor_.joinable()) acceptor_.join();
    for (int i = 0; i < 400 && active_.load() > 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
#if defined(_WIN32)
    WSACleanup();
#endif
}

void HttpServer::accept_loop() {
    while (running_) {
        const sock_t c = ::accept(static_cast<sock_t>(listen_fd_), nullptr, nullptr);
        if (c == XRAY_BAD_SOCK) {
            if (!running_) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            continue;
        }
        int one = 1;
        setsockopt(c, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof one);
        ++active_;
        std::thread([this, c] {
            handle(static_cast<std::intptr_t>(c));
            close_sock(c);
            --active_;
        }).detach();
    }
}

Json HttpServer::discovery() const {
    const auto& id = hub_.identity();
    Json d = Json::object();
    d.set("schema", "sonder.telemetry.producer/1");
    Json p = Json::object();
    p.set("name", id.name);
    p.set("version", id.version);
    p.set("node_id", id.node_id);
    p.set("instance_id", id.instance_id);
    p.set("role", "system");
    p.set("synthetic", false);
    d.set("producer", p);
    d.set("event_schema", "sonder.observatory.event/1");
    Json streams = Json::array();
    Json sse = Json::object();
    sse.set("transport", "sse");
    sse.set("url", "/v1/telemetry/sse");
    streams.push(sse);
    Json nd = Json::object();
    nd.set("transport", "ndjson");
    nd.set("url", "/v1/telemetry/ndjson");
    streams.push(nd);
    d.set("streams", streams);
    auto win = [](const TelemetryHub::Window& w) {
        Json j = Json::object();
        j.set("retained_events", static_cast<unsigned long long>(w.retained));
        j.set("oldest_sequence", w.oldest ? Json(static_cast<unsigned long long>(*w.oldest)) : Json());
        j.set("next_sequence", static_cast<unsigned long long>(w.next));
        return j;
    };
    Json resume = win(hub_.window(Stream::main));
    Json r = Json::object();
    r.set("header", "Last-Event-ID");
    r.set("query", "last_event_id");
    for (const auto& kv : resume.members()) r.set(kv.first, kv.second);
    Json named = Json::object();
    named.set("samples", win(hub_.window(Stream::samples)));
    r.set("streams", named);
    d.set("resume", r);
    Json auth = Json::object();
    auth.set("required", !opts_.token.empty());
    Json schemes = Json::array();
    schemes.push("bearer");
    auth.set("schemes", schemes);
    d.set("auth", auth);
    Json clock = Json::object();
    clock.set("mono_ns", "host-monotonic");
    d.set("clock", clock);
    d.set("sampling_level", "standard");
    d.set("text_capture", "off");
    Json links = Json::object();
    links.set("health", "/v1/xray/health");
    links.set("models", "/v1/xray/models");
    d.set("links", links);
    Json vocab = Json::object();
    vocab.set("sonder.xray.events", 1);
    d.set("vocabularies", vocab);
    return d;
}

void HttpServer::handle(std::intptr_t fd) {
    const sock_t s = static_cast<sock_t>(fd);
    Request req;
    if (!read_request(s, req)) return;

    const std::string origin = req.header("origin");
    bool origin_ok = true;
    if (!origin.empty())
        origin_ok = std::find(opts_.cors_origins.begin(), opts_.cors_origins.end(), origin) != opts_.cors_origins.end();
    std::string cors;
    if (!origin.empty() && origin_ok) cors = "Access-Control-Allow-Origin: " + origin + "\r\nVary: Origin\r\n";

    auto respond = [&](int code, const std::string& type, const std::string& body, const std::string& extra = "") {
        std::string h = "HTTP/1.1 " + std::to_string(code) + " " + reason(code) + "\r\n";
        if (!type.empty()) h += "Content-Type: " + type + "\r\n";
        h += "Content-Length: " + std::to_string(body.size()) + "\r\nCache-Control: no-store\r\nConnection: close\r\n";
        h += "X-Content-Type-Options: nosniff\r\n" + cors + extra + "\r\n";
        send_all(s, h + body);
    };
    auto error = [&](int code, const std::string& kind, const std::string& msg, const std::string& extra = "") {
        Json e = Json::object();
        Json inner = Json::object();
        // OpenAI-style error object, as Sonder-Inference and the fake producer answer.
        inner.set("message", msg);
        inner.set("type", code == 401 ? "authentication_error" : "invalid_request_error");
        inner.set("code", kind);
        inner.set("param", nullptr);
        e.set("error", inner);
        respond(code, "application/json", e.dump(), extra);
    };

    if (!origin_ok) return error(403, "forbidden_origin", "origin not in the allowlist (--cors-origin)");
    if (req.method == "OPTIONS") {
        return respond(204, "", "",
                       "Access-Control-Allow-Methods: GET, OPTIONS\r\nAccess-Control-Allow-Headers: Accept, "
                       "Authorization, Cache-Control, Content-Type, Last-Event-ID\r\nAccess-Control-Max-Age: 600\r\n");
    }
    if (!opts_.token.empty()) {
        const std::string auth = req.header("authorization");
        if (auth.size() < 7 || lower(auth.substr(0, 7)) != "bearer " || !constant_time_equal(auth.substr(7), opts_.token))
            return error(401, "unauthorized", "a bearer token is required", "WWW-Authenticate: Bearer\r\n");
    }
    if (req.method != "GET") return error(405, "method_not_allowed", "only GET is served", "Allow: GET, OPTIONS\r\n");

    if (req.path == "/.well-known/sonder-telemetry") return respond(200, "application/json", discovery().dump());
    for (const auto& [path, fn] : routes_)
        if (req.path == path) return respond(200, "application/json", fn().dump());

    const bool stream_path = req.path == "/v1/telemetry/sse" || req.path == "/v1/telemetry/ndjson" ||
                             req.path == "/v1/telemetry";
    if (!stream_path) return error(404, "not_found", "no such route");

    bool sse;
    if (req.path == "/v1/telemetry/sse") sse = true;
    else if (req.path == "/v1/telemetry/ndjson") sse = false;
    else if (req.param("format") == "ndjson") sse = false;
    else if (req.param("format") == "sse") sse = true;
    else sse = req.header("accept").find("application/x-ndjson") == std::string::npos;

    if (subscribers_.fetch_add(1) >= opts_.max_subscribers) {
        --subscribers_;
        return error(429, "too_many_subscribers", "subscriber limit reached", "Retry-After: 2\r\n");
    }
    struct Release {
        std::atomic<int>& n;
        ~Release() { --n; }
    } release{subscribers_};

    std::string last = req.header("last-event-id");
    if (last.empty()) last = url_decode(req.param("last_event_id"));
    if (!valid_resume_cursor(last))
        return error(400, "invalid_last_event_id",
                     "last_event_id must be event ids like <instance>-<seq> or <instance>-s<seq>, comma-separated");
    Cursor cur = hub_.subscribe(last, req.param("since") == "now");

    std::string h = "HTTP/1.1 200 OK\r\nContent-Type: ";
    h += sse ? "text/event-stream; charset=utf-8" : "application/x-ndjson";
    h += "\r\nCache-Control: no-store\r\nConnection: close\r\nX-Accel-Buffering: no\r\n" + cors + "\r\n";
    if (sse) h += "retry: 2000\n\n";
    if (!send_all(s, h)) return;

    while (running_) {
        auto batch = hub_.next(cur, opts_.keepalive_ms);
        std::string out;
        if (sse)
            for (const auto& c : batch.comments) out += ": " + c + "\n\n";
        for (const auto& e : batch.events) {
            if (sse) out += "id: " + e.id + "\ndata: " + e.line + "\n\n";
            else out += e.line + "\n";
        }
        if (out.empty()) out = sse ? ": keepalive\n\n" : "\n";
        if (!send_all(s, out)) return;
    }
}

}  // namespace xray
