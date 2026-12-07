// Real-socket tests of the producer endpoints.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>

#include "check.hpp"
#include "http_server.hpp"
#include "json.hpp"
#include "si_link.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
using sock_t = SOCKET;
static void close_s(sock_t s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
using sock_t = int;
static void close_s(sock_t s) { ::close(s); }
#endif

using namespace xray;

namespace {

sock_t connect_to(int port) {
    sock_t s = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<unsigned short>(port));
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    if (::connect(s, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0) return s;
#if defined(_WIN32)
    DWORD tv = 3000;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof tv);
#else
    timeval tv{3, 0};
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
#endif
    return s;
}

// Sends a request and reads until `until` appears in the response, or the peer closes.
std::string request(int port, const std::string& req, const std::string& until = "") {
    sock_t s = connect_to(port);
    ::send(s, req.data(), static_cast<int>(req.size()), 0);
    std::string out;
    char buf[4096];
    while (true) {
        const int n = ::recv(s, buf, sizeof buf, 0);
        if (n <= 0) break;
        out.append(buf, static_cast<std::size_t>(n));
        if (!until.empty() && out.find(until) != std::string::npos) break;
    }
    close_s(s);
    return out;
}

std::string body_of(const std::string& resp) {
    const auto p = resp.find("\r\n\r\n");
    return p == std::string::npos ? "" : resp.substr(p + 4);
}

Identity ident() {
    Identity id;
    id.version = "test";
    id.node_id = "host";
    id.instance_id = "xr-0123456789ab";
    id.session_id = "xrs-0123456789ab";
    return id;
}

struct Fixture {
    TelemetryHub hub{ident(), 64};
    std::unique_ptr<HttpServer> server;
    explicit Fixture(const std::string& token = "") {
        ServerOptions o;
        o.port = 0;
        o.cors_origins = default_cors_origins();
        o.token = token;
        o.keepalive_ms = 200;
        server = std::make_unique<HttpServer>(hub, o);
        server->route("/v1/xray/health", [] {
            Json h = Json::object();
            h.set("status", "ready");
            return h;
        });
        std::string err;
        if (!server->start(err)) throw std::runtime_error(err);
    }
};

}  // namespace

TEST("http: discovery document") {
    Fixture f;
    const auto resp = request(f.server->port(), "GET /.well-known/sonder-telemetry HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    CHECK(resp.rfind("HTTP/1.1 200", 0) == 0);
    auto d = Json::parse(body_of(resp));
    REQUIRE(d.has_value());
    CHECK_EQ(d->get("schema")->str(), std::string("sonder.telemetry.producer/1"));
    CHECK_EQ(d->get("event_schema")->str(), std::string("sonder.observatory.event/1"));
    CHECK_EQ(d->get("producer")->get("role")->str(), std::string("system"));
    CHECK_EQ(d->get("producer")->get("instance_id")->str(), std::string("xr-0123456789ab"));
    CHECK_EQ(d->get("streams")->items().size(), 2u);
    CHECK_EQ(d->get("resume")->get("header")->str(), std::string("Last-Event-ID"));
    CHECK(d->get("resume")->get("streams")->get("samples") != nullptr);
    CHECK_EQ(d->get("links")->get("health")->str(), std::string("/v1/xray/health"));
}

TEST("http: SSE stream with retry, ids and resume") {
    Fixture f;
    Json a = Json::object();
    a.set("x", 1);
    f.hub.emit("xray.attached", a);
    f.hub.emit("xray.residency.sample", a, Stream::samples);
    f.hub.emit("xray.model.mapped", a);
    const auto resp = request(f.server->port(), "GET /v1/telemetry/sse HTTP/1.1\r\nHost: 127.0.0.1\r\nLast-Event-ID: xr-0123456789ab-0\r\n\r\n",
                              "id: xr-0123456789ab-1\n");
    CHECK(resp.find("text/event-stream") != std::string::npos);
    CHECK(body_of(resp).rfind("retry: 2000\n\n", 0) == 0);
    CHECK(resp.find("id: xr-0123456789ab-0\n") == std::string::npos);
    CHECK(resp.find("id: xr-0123456789ab-s0\n") != std::string::npos);
    CHECK(resp.find("id: xr-0123456789ab-1\n") != std::string::npos);
}

TEST("http: malformed resume cursor replays from retained window") {
    Fixture f;
    Json a = Json::object();
    f.hub.emit("xray.attached", a);
    for (const char* path : {"/v1/telemetry/ndjson", "/v1/telemetry/sse"}) {
        const auto q = request(f.server->port(), std::string("GET ") + path + "?last_event_id=27 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", "xray.attached");
        CHECK(q.rfind("HTTP/1.1 200", 0) == 0);
        CHECK(q.find("xray.attached") != std::string::npos);
        const auto h = request(f.server->port(), std::string("GET ") + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nLast-Event-ID: 27\r\n\r\n", "xray.attached");
        CHECK(h.rfind("HTTP/1.1 200", 0) == 0);
        CHECK(h.find("xray.attached") != std::string::npos);
    }
    // A well-formed id from another instance still replays from the start.
    const auto ok = request(f.server->port(), "GET /v1/telemetry/ndjson?last_event_id=xr-other-9 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", "}\n");
    CHECK(ok.rfind("HTTP/1.1 200", 0) == 0);
    CHECK(ok.find("xray.attached") != std::string::npos);
}

TEST("http: NDJSON stream and keepalive") {
    Fixture f;
    Json a = Json::object();
    f.hub.emit("xray.attached", a);
    const auto resp = request(f.server->port(), "GET /v1/telemetry?format=ndjson HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", "}\n\n");
    CHECK(resp.find("application/x-ndjson") != std::string::npos);
    const auto body = body_of(resp);
    auto line = Json::parse(body.substr(0, body.find('\n')));
    REQUIRE(line.has_value());
    CHECK_EQ(line->get("event_type")->str(), std::string("xray.attached"));
}

TEST("http: CORS allowlist and preflight") {
    Fixture f;
    auto ok = request(f.server->port(),
                      "OPTIONS /v1/telemetry/sse HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://127.0.0.1:5173\r\n\r\n");
    CHECK(ok.rfind("HTTP/1.1 204", 0) == 0);
    CHECK(ok.find("Access-Control-Allow-Origin: http://127.0.0.1:5173") != std::string::npos);
    CHECK(ok.find("Last-Event-ID") != std::string::npos);
    auto bad = request(f.server->port(),
                       "GET /.well-known/sonder-telemetry HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://evil.example\r\n\r\n");
    CHECK(bad.rfind("HTTP/1.1 403", 0) == 0);
    CHECK(bad.find("forbidden_origin") != std::string::npos);
    CHECK(bad.find("Access-Control-Allow-Origin") == std::string::npos);
}

TEST("http: bearer token") {
    Fixture f("s3cret");
    auto no = request(f.server->port(), "GET /v1/xray/health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    CHECK(no.rfind("HTTP/1.1 401", 0) == 0);
    auto wrong = request(f.server->port(), "GET /v1/xray/health HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer nope\r\n\r\n");
    CHECK(wrong.rfind("HTTP/1.1 401", 0) == 0);
    auto yes = request(f.server->port(), "GET /v1/xray/health HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer s3cret\r\n\r\n");
    CHECK(yes.rfind("HTTP/1.1 200", 0) == 0);
    CHECK(body_of(yes).find("ready") != std::string::npos);
    auto pre = request(f.server->port(),
                       "OPTIONS /v1/xray/health HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://localhost:5173\r\n\r\n");
    CHECK(pre.rfind("HTTP/1.1 204", 0) == 0);  // preflight needs no token
}

TEST("http: unknown route and method") {
    Fixture f;
    CHECK(request(f.server->port(), "GET /nope HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").rfind("HTTP/1.1 404", 0) == 0);
    CHECK(request(f.server->port(), "POST /v1/xray/health HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n")
              .rfind("HTTP/1.1 405", 0) == 0);
}

TEST("http: stop() closes stalled clients and joins workers promptly") {
#if defined(_WIN32)
    // Keep Winsock initialized across server->stop() so WSACleanup() in stop() does not tear down test sockets.
    WSADATA wd;
    const bool wsa_ok = (WSAStartup(MAKEWORD(2, 2), &wd) == 0);
#endif
    Fixture f;
    std::vector<sock_t> stalled;
    for (int i = 0; i < 4; ++i) {
        sock_t s = connect_to(f.server->port());
        const char* partial = "GET /v1/xray/health HTTP/1.1\r\n";
        ::send(s, partial, static_cast<int>(std::strlen(partial)), 0);
        stalled.push_back(s);
    }
    // Also hold an open SSE subscriber stream.
    sock_t sse = connect_to(f.server->port());
    const char* sse_req = "GET /v1/telemetry/sse HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
    ::send(sse, sse_req, static_cast<int>(std::strlen(sse_req)), 0);
    char hdr[512];
    const int got = ::recv(sse, hdr, sizeof hdr, 0);
    CHECK(got > 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    const auto t0 = std::chrono::steady_clock::now();
    f.server->stop();
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    CHECK(elapsed_ms < 1500);

    // Every stalled socket must already have been closed by its worker before stop() returned.
    for (sock_t s : stalled) {
#if defined(_WIN32)
        DWORD tv = 200;
        setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof tv);
#else
        timeval tv{0, 200000};
        setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
#endif
        char b[16];
        const int n = ::recv(s, b, sizeof b, 0);
        CHECK_EQ(n, 0);
    }

    // Close client sockets before Fixture destructs so unfixed detached threads can unwind cleanly during RED.
    for (sock_t s : stalled) close_s(s);
    close_s(sse);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
#if defined(_WIN32)
    if (wsa_ok) WSACleanup();
#endif
}

TEST("http: enforces concurrent connection cap and recovers after clients close") {
    Fixture f;
    std::vector<sock_t> held;
    for (int i = 0; i < 32; ++i) held.push_back(connect_to(f.server->port()));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    // Connections above the 32-connection cap must be rejected immediately without hanging.
    int rejected = 0;
    for (int i = 0; i < 6; ++i) {
        sock_t extra = connect_to(f.server->port());
#if defined(_WIN32)
        DWORD tv = 300;
        setsockopt(extra, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof tv);
#else
        timeval tv{0, 300000};
        setsockopt(extra, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
#endif
        char buf[512];
        const int n = ::recv(extra, buf, sizeof buf, 0);
        if (n == 0 || (n > 0 && std::string(buf, static_cast<std::size_t>(n)).rfind("HTTP/1.1 503", 0) == 0))
            ++rejected;
        close_s(extra);
    }
    CHECK_EQ(rejected, 6);

    for (sock_t s : held) close_s(s);
    // Allow workers to observe EOF and be reaped; subsequent healthy requests must succeed.
    bool recovered = false;
    for (int tries = 0; tries < 20; ++tries) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const auto resp = request(f.server->port(), "GET /v1/xray/health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        if (resp.rfind("HTTP/1.1 200", 0) == 0) {
            recovered = true;
            break;
        }
    }
    CHECK(recovered);
}

TEST("http: idle pre-auth Slowloris client is closed on receive timeout") {
    Fixture f;
    sock_t idle = connect_to(f.server->port());
#if defined(_WIN32)
    DWORD tv = 6500;
    setsockopt(idle, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof tv);
#else
    timeval tv{6, 500000};
    setsockopt(idle, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
#endif
    const char* partial = "GET /v1/xray/health HTTP/1.1\r\n";
    ::send(idle, partial, static_cast<int>(std::strlen(partial)), 0);
    char b[16];
    const int n = ::recv(idle, b, sizeof b, 0);
    CHECK_EQ(n, 0);  // server closed the stalled client on timeout (not client-side ETIMEDOUT/-1)
    close_s(idle);
}

namespace {

struct TinyLoopbackServer {
    sock_t listen_fd =
#if defined(_WIN32)
        INVALID_SOCKET;
#else
        -1;
#endif
    int port = 0;
    std::atomic<bool> stop_flag{false};
    std::atomic<int> accepts{0};
    std::mutex mu;
    std::string last_request;
    std::thread worker;
#if defined(_WIN32)
    bool wsa = false;
#endif

    TinyLoopbackServer() {
#if defined(_WIN32)
        WSADATA wd;
        wsa = (WSAStartup(MAKEWORD(2, 2), &wd) == 0);
#endif
        listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = 0;
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0 || ::listen(listen_fd, 8) != 0)
            throw std::runtime_error("TinyLoopbackServer bind/listen failed");
        socklen_t sl = sizeof addr;
        getsockname(listen_fd, reinterpret_cast<sockaddr*>(&addr), &sl);
        port = ntohs(addr.sin_port);
        worker = std::thread([this] {
            while (!stop_flag.load()) {
                sock_t c = ::accept(listen_fd, nullptr, nullptr);
#if defined(_WIN32)
                if (c == INVALID_SOCKET) break;
                DWORD tv = 1000;
                setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof tv);
#else
                if (c < 0) break;
                timeval tv{1, 0};
                setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
#endif
                ++accepts;
                char buf[4096];
                std::string req;
                while (req.find("\r\n\r\n") == std::string::npos && req.size() < 8192) {
                    const int n = ::recv(c, buf, sizeof buf, 0);
                    if (n <= 0) break;
                    req.append(buf, static_cast<std::size_t>(n));
                }
                {
                    std::lock_guard<std::mutex> l(mu);
                    last_request = req;
                }
                const std::string body = R"({"ok":123})";
                const std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                         std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                ::send(c, resp.data(), static_cast<int>(resp.size()), 0);
                close_s(c);
            }
        });
    }

    ~TinyLoopbackServer() {
        stop_flag = true;
#if defined(_WIN32)
        if (listen_fd != INVALID_SOCKET) closesocket(listen_fd);
#else
        if (listen_fd >= 0) {
            ::shutdown(listen_fd, SHUT_RDWR);
            ::close(listen_fd);
        }
#endif
        if (worker.joinable()) worker.join();
#if defined(_WIN32)
        if (wsa) WSACleanup();
#endif
    }
};

struct TempFileGuard {
    std::string path;
    TempFileGuard(std::string p, const std::string& content) : path(std::move(p)) {
        std::ofstream f(path, std::ios::binary);
        f.write(content.data(), static_cast<std::streamsize>(content.size()));
    }
    ~TempFileGuard() { std::remove(path.c_str()); }
};

}  // namespace

TEST("si link: rejects non-loopback 127.* hostnames and malformed IPv6 before lookup") {
    std::string err;
    for (const char* url : {
             "http://127.attacker.invalid:80/v1/sonder/health",
             "http://127.0.0.1.evil.invalid:11437/v1/sonder/health",
             "http://127.1/v1/sonder/health",
             "http://[::ffff:127.0.0.1]:11437/v1/sonder/health",
         }) {
        err.clear();
        auto r = http_get_json(url, "synth-token", err);
        CHECK(!r.has_value());
        CHECK(err.find("loopback") != std::string::npos);
    }

    // Unclosed bracketed IPv6 and trailing junk after ']' must be rejected before connect.
    err.clear();
    CHECK(!http_get_json("http://[::1/v1/sonder/health", "synth-token", err).has_value());
    CHECK(err.find("cannot connect") == std::string::npos);

    err.clear();
    CHECK(!http_get_json("http://[::1]junk/v1/sonder/health", "synth-token", err).has_value());
    CHECK(err.find("cannot connect") == std::string::npos);
}

TEST("si link: rejects CRLF/whitespace smuggling in URL, hostport, and token before connecting") {
    TinyLoopbackServer srv;
    const std::string base = "http://127.0.0.1:" + std::to_string(srv.port);

    // Positive control: valid loopback URL + valid token succeeds once.
    std::string err;
    int status = 0;
    auto ok = http_get_json(base + "/v1/sonder/health", "synth-tok-1", err, &status);
    REQUIRE(ok.has_value());
    CHECK_EQ(status, 200);
    CHECK_EQ(ok->get("ok")->as_int(), 123LL);
    CHECK_EQ(srv.accepts.load(), 1);
    {
        std::lock_guard<std::mutex> l(srv.mu);
        CHECK(srv.last_request.find("Authorization: Bearer synth-tok-1\r\n") != std::string::npos);
    }

    // CRLF/space smuggling in path must be rejected before connecting.
    err.clear();
    CHECK(!http_get_json(base + "/a HTTP/1.1\r\nHost: internal\r\n\r\nGET /admin", "synth-tok-1", err).has_value());
    CHECK_EQ(srv.accepts.load(), 1);

    // CRLF and whitespace in bearer token must be rejected before connecting.
    err.clear();
    CHECK(!http_get_json(base + "/v1/sonder/health", "synth\r\nX-Injected: 1", err).has_value());
    CHECK_EQ(srv.accepts.load(), 1);
    err.clear();
    CHECK(!http_get_json(base + "/v1/sonder/health", "synth token", err).has_value());
    CHECK_EQ(srv.accepts.load(), 1);

    // CRLF after IPv6 bracket must be rejected before connecting.
    err.clear();
    CHECK(!http_get_json("http://[::1]\r\nX-Injected: 1/v1/sonder/health", "synth-tok-1", err).has_value());

    // Invalid ports and userinfo must be rejected before connecting.
    err.clear();
    CHECK(!http_get_json("http://127.0.0.1:0/v1/sonder/health", "", err).has_value());
    err.clear();
    CHECK(!http_get_json("http://127.0.0.1:99999/v1/sonder/health", "", err).has_value());
    err.clear();
    CHECK(!http_get_json("http://127.0.0.1:abc/v1/sonder/health", "", err).has_value());
    err.clear();
    CHECK(!http_get_json("http://127.0.0.1@127.0.0.1:" + std::to_string(srv.port) + "/v1/sonder/health", "", err)
               .has_value());
    CHECK_EQ(srv.accepts.load(), 1);
}

TEST("si link: read_ready_file validates loopback URL and pid bounds") {
    std::string err;
    {
        TempFileGuard f("xray_ready_ok.json", R"({"pid":1234,"url":"http://127.0.0.1:11437","instance_id":"si-1"})");
        auto r = read_ready_file(f.path, err);
        REQUIRE(r.has_value());
        CHECK_EQ(r->pid, 1234u);
        CHECK_EQ(r->url, std::string("http://127.0.0.1:11437"));
        CHECK_EQ(r->instance_id, std::string("si-1"));
    }
    {
        TempFileGuard f("xray_ready_v6.json", R"({"pid":1234,"url":"http://[::1]:11437/"})");
        auto r = read_ready_file(f.path, err);
        REQUIRE(r.has_value());
        CHECK_EQ(r->url, std::string("http://[::1]:11437"));
    }
    {
        TempFileGuard f("xray_ready_ssrf.json", R"({"pid":1234,"url":"http://127.attacker.invalid:80"})");
        err.clear();
        auto r = read_ready_file(f.path, err);
        REQUIRE(r.has_value());
        CHECK(r->url.empty());
        CHECK_EQ(r->pid, 1234u);
        CHECK(!err.empty());
    }
    {
        TempFileGuard f("xray_ready_crlf.json", "{\"pid\":1234,\"url\":\"http://127.0.0.1:11437/a\\r\\nX-Evil: 1\"}");
        err.clear();
        auto r = read_ready_file(f.path, err);
        REQUIRE(r.has_value());
        CHECK(r->url.empty());
        CHECK_EQ(r->pid, 1234u);
        CHECK(!err.empty());
    }
    {
        TempFileGuard f("xray_ready_path.json", R"({"pid":1234,"url":"http://127.0.0.1:11437/admin"})");
        err.clear();
        auto r = read_ready_file(f.path, err);
        REQUIRE(r.has_value());
        CHECK(r->url.empty());
        CHECK_EQ(r->pid, 1234u);
        CHECK(!err.empty());
    }
    {
        TempFileGuard f("xray_ready_negpid.json", R"({"pid":-5,"url":"http://127.0.0.1:11437"})");
        err.clear();
        CHECK(!read_ready_file(f.path, err).has_value());
    }
    {
        TempFileGuard f("xray_ready_bigpid.json", R"({"pid":5000000000,"url":"http://127.0.0.1:11437"})");
        err.clear();
        CHECK(!read_ready_file(f.path, err).has_value());
    }
}

namespace {

struct ScriptedLoopbackServer {
    sock_t listen_fd =
#if defined(_WIN32)
        INVALID_SOCKET;
#else
        -1;
#endif
    int port = 0;
    std::atomic<bool> stop_flag{false};
    std::mutex mu;
    std::vector<std::string> responses;
    std::size_t next_idx = 0;
    std::thread worker;
#if defined(_WIN32)
    bool wsa = false;
#endif

    explicit ScriptedLoopbackServer(std::vector<std::string> resps) : responses(std::move(resps)) {
#if defined(_WIN32)
        WSADATA wd;
        wsa = (WSAStartup(MAKEWORD(2, 2), &wd) == 0);
#endif
        listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = 0;
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0 || ::listen(listen_fd, 8) != 0)
            throw std::runtime_error("ScriptedLoopbackServer bind/listen failed");
        socklen_t sl = sizeof addr;
        getsockname(listen_fd, reinterpret_cast<sockaddr*>(&addr), &sl);
        port = ntohs(addr.sin_port);
        worker = std::thread([this] {
            while (!stop_flag.load()) {
                sock_t c = ::accept(listen_fd, nullptr, nullptr);
#if defined(_WIN32)
                if (c == INVALID_SOCKET) break;
                DWORD tv = 1000;
                setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof tv);
#else
                if (c < 0) break;
                timeval tv{1, 0};
                setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
#endif
                char buf[4096];
                std::string req;
                while (req.find("\r\n\r\n") == std::string::npos && req.size() < 8192) {
                    const int n = ::recv(c, buf, sizeof buf, 0);
                    if (n <= 0) break;
                    req.append(buf, static_cast<std::size_t>(n));
                }
                std::string resp;
                {
                    std::lock_guard<std::mutex> l(mu);
                    if (next_idx < responses.size()) resp = responses[next_idx++];
                }
                if (!resp.empty()) ::send(c, resp.data(), static_cast<int>(resp.size()), 0);
                close_s(c);
            }
        });
    }

    ~ScriptedLoopbackServer() {
        stop_flag = true;
#if defined(_WIN32)
        if (listen_fd != INVALID_SOCKET) closesocket(listen_fd);
#else
        if (listen_fd >= 0) {
            ::shutdown(listen_fd, SHUT_RDWR);
            ::close(listen_fd);
        }
#endif
        if (worker.joinable()) worker.join();
#if defined(_WIN32)
        if (wsa) WSACleanup();
#endif
    }
};

}  // namespace

TEST("http: M10-06 M12-03 enforces loopback Host header to block DNS rebinding") {
    Fixture f;
    const std::string pstr = std::to_string(f.server->port());

    // Rebinding / non-loopback / missing / duplicate Host headers must be rejected with 403 forbidden_host.
    for (const std::string& raw : {
             std::string("GET /.well-known/sonder-telemetry HTTP/1.1\r\nHost: x\r\n\r\n"),
             std::string("GET /v1/xray/health HTTP/1.1\r\nHost: rebind.attacker.example:" + pstr + "\r\n\r\n"),
             std::string("GET /v1/telemetry/sse HTTP/1.1\r\nHost: 127.0.0.1.evil.example:" + pstr + "\r\n\r\n"),
             std::string("GET /v1/xray/health HTTP/1.1\r\nHost: 127.1:" + pstr + "\r\n\r\n"),
             std::string("OPTIONS /v1/telemetry/sse HTTP/1.1\r\nHost: rebind.attacker.example:" + pstr +
                         "\r\nOrigin: http://127.0.0.1:5173\r\n\r\n"),
             std::string("GET /v1/xray/health HTTP/1.1\r\n\r\n"),
             std::string("GET /v1/xray/health HTTP/1.1\r\nHost: 127.0.0.1:" + pstr + "\r\nHost: evil.example\r\n\r\n"),
         }) {
        const auto resp = request(f.server->port(), raw, "\r\n\r\n");
        CHECK(resp.rfind("HTTP/1.1 403", 0) == 0);
        CHECK(resp.find("forbidden_host") != std::string::npos);
        CHECK(resp.find("Access-Control-Allow-Origin") == std::string::npos);
    }

    // Valid loopback Host headers must succeed.
    for (const std::string& host : {
             std::string("127.0.0.1:" + pstr),
             std::string("127.0.0.1"),
             std::string("127.0.0.2:" + pstr),
             std::string("localhost:" + pstr),
             std::string("LOCALHOST"),
             std::string("[::1]:" + pstr),
             std::string("[::1]"),
         }) {
        const auto resp = request(f.server->port(), "GET /v1/xray/health HTTP/1.1\r\nHost: " + host + "\r\n\r\n");
        CHECK(resp.rfind("HTTP/1.1 200", 0) == 0);
    }
}

TEST("si link: M10-10 rejects overflowing, truncated, and malformed chunked responses") {
    const std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
    ScriptedLoopbackServer srv({
        // 0: LP64 wraparound payload (2^64 - 20)
        hdr + "ffffffffffffffec\r\n{\"ok\":1}",
        // 1: Truncated chunk claiming 0x100 bytes
        hdr + "100\r\n{\"ok\":1}",
        // 2: Missing CRLF after chunk payload
        hdr + "8\r\n{\"ok\":1}XX0\r\n\r\n",
        // 3: Missing terminating 0\r\n\r\n chunk
        hdr + "8\r\n{\"ok\":1}\r\n",
        // 4: Non-hex garbage chunk length
        hdr + "zz\r\n{\"ok\":1}\r\n0\r\n\r\n",
        // 5: Valid RFC 9112 chunked response with chunk extension and multiple chunks
        hdr + "4;ext=val\r\n{\"a\"\r\n6\r\n:1234}\r\n0\r\n\r\n",
    });
    const std::string url = "http://127.0.0.1:" + std::to_string(srv.port) + "/v1/sonder/health";
    std::string err;
    for (int i = 0; i < 5; ++i) {
        err.clear();
        auto r = http_get_json(url, "", err);
        CHECK(!r.has_value());
    }
    err.clear();
    auto ok = http_get_json(url, "", err);
    REQUIRE(ok.has_value());
    CHECK_EQ(ok->get("a")->as_int(), 1234LL);
}

TEST("si link: chunked decoding of many 1-byte chunks is linear") {
    // 1M one-byte chunks (6 MB of body). Searching the whole remaining body for a chunk
    // extension per chunk made this quadratic (about 3 TB of scanning: 400k chunks still
    // finished in about 6 s with a vectorised find, too close to any safe bound).
    constexpr std::size_t kChunks = 1000000;
    std::string body;
    body.reserve(kChunks * 6 + 5);
    std::string want;
    want.reserve(kChunks);
    for (std::size_t i = 0; i < kChunks; ++i) {
        const char c = static_cast<char>('a' + i % 26);
        body += "1\r\n";
        body += c;
        body += "\r\n";
        want += c;
    }
    body += "0\r\n\r\n";
    std::string out, err;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = decode_chunked_body(body, out, err);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    CHECK(ok);
    CHECK(out == want);
    // Linear takes milliseconds; the bound only has to catch the quadratic scan.
    CHECK(secs < 10.0);
    // A chunk extension is still honoured, and a ';' in a later chunk's data is not
    // taken for an extension of an earlier size line.
    CHECK(decode_chunked_body("2;name=v\r\nab\r\n3\r\n;;;\r\n0\r\n\r\n", out, err));
    CHECK_EQ(out, std::string("ab;;;"));
    CHECK(!decode_chunked_body("2\r\na;b\r\n0\r\n\r\n", out, err));  // 2 bytes then no CRLF
}

TEST("si link: fetch_si_health accepts only a parsed 2xx status") {
    const std::string ok_body = R"({"instance_id":"si-1","process":{"pid":777},"models":[{"id":"qwen","file":"qwen.gguf"}]})";
    const std::string other_body = R"({"instance_id":"si-2","process":{"pid":888},"models":[]})";
    auto mk = [](const std::string& status_line, const std::string& body) {
        return status_line + "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
               "\r\nConnection: close\r\n\r\n" + body;
    };
    ScriptedLoopbackServer srv({
        mk("HTTP/1.1 200 OK", ok_body),
        mk("HTTP/1.1 abc Weird", other_body),  // unparseable status: was 0 and passed
        mk("HTTP/1.1 2000 OK", other_body),     // four digits
        mk("XTTP/1.1 200 OK", other_body),      // not HTTP
        mk("HTTP/1.1 204", other_body),         // 2xx with no reason phrase
    });
    const std::string base = "http://127.0.0.1:" + std::to_string(srv.port);
    SiInfo info;
    std::string err;
    int status = -1;
    REQUIRE(fetch_si_health(base, "", info, err, &status));
    CHECK_EQ(status, 200);
    REQUIRE(info.models.size() == 1);
    for (int i = 0; i < 3; ++i) {
        err.clear();
        status = -1;
        CHECK(!fetch_si_health(base, "", info, err, &status));
        CHECK_EQ(status, 0);
        CHECK(err.find("status") != std::string::npos);
        // The failed poll leaves the previous health untouched.
        CHECK_EQ(info.instance_id, std::string("si-1"));
        REQUIRE(info.models.size() == 1);
    }
    err.clear();
    CHECK(fetch_si_health(base, "", info, err, &status));
    CHECK_EQ(status, 204);
    CHECK_EQ(info.instance_id, std::string("si-2"));
    CHECK(info.models.empty());
}

TEST("si link: M10-11 fetch_si_health preserves linked models on non-2xx JSON errors") {
    const std::string ok_body =
        R"({"instance_id":"si-1","process":{"pid":777},"models":[{"id":"qwen","file":"qwen.gguf","model_instance_id":"mi-1"}]})";
    const std::string err_401 = R"({"error":{"message":"unauthorized","type":"authentication_error","code":"unauthorized"}})";
    const std::string err_503 = R"({"error":{"message":"overloaded","type":"server_error","code":"overloaded"}})";
    const std::string err_429 = R"({"error":{"message":"rate limited","type":"rate_limit_error","code":"rate_limit"}})";
    auto mk = [](const std::string& status_line, const std::string& body) {
        return "HTTP/1.1 " + status_line + "\r\nContent-Type: application/json\r\nContent-Length: " +
               std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
    };
    ScriptedLoopbackServer srv({
        mk("200 OK", ok_body),
        mk("401 Unauthorized", err_401),
        mk("503 Service Unavailable", err_503),
        mk("429 Too Many Requests", err_429),
    });
    const std::string base = "http://127.0.0.1:" + std::to_string(srv.port);
    SiInfo info;
    std::string err;
    int status = 0;
    REQUIRE(fetch_si_health(base, "tok", info, err, &status));
    CHECK_EQ(status, 200);
    REQUIRE(info.models.size() == 1);
    CHECK_EQ(info.models[0].file, std::string("qwen.gguf"));

    // Non-2xx JSON error responses must return false, report HTTP status, and preserve info.models.
    for (int want_status : {401, 503, 429}) {
        err.clear();
        status = 0;
        CHECK(!fetch_si_health(base, "tok", info, err, &status));
        CHECK_EQ(status, want_status);
        CHECK(err.find(std::to_string(want_status)) != std::string::npos);
        REQUIRE(info.models.size() == 1);
        CHECK_EQ(info.models[0].file, std::string("qwen.gguf"));
        CHECK_EQ(info.models[0].model_instance_id, std::string("mi-1"));
    }
}

TEST("http: M12-06 malformed Last-Event-ID falls back to retained window per Protocol v1") {
    Fixture f;
    Json a = Json::object();
    a.set("x", 1);
    f.hub.emit("xray.attached", a);
    f.hub.emit("xray.residency.sample", a, Stream::samples);
    f.hub.emit("xray.model.mapped", a);

    // Malformed query param and header on both NDJSON and SSE must answer 200 and replay retained window.
    const auto q_nd = request(f.server->port(),
                              "GET /v1/telemetry/ndjson?last_event_id=27 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
                              "xray.model.mapped");
    CHECK(q_nd.rfind("HTTP/1.1 200", 0) == 0);
    CHECK(q_nd.find("xray.attached") != std::string::npos);

    const auto h_sse = request(f.server->port(),
                               "GET /v1/telemetry/sse HTTP/1.1\r\nHost: 127.0.0.1\r\nLast-Event-ID: 27\r\n\r\n",
                               "id: xr-0123456789ab-1\n");
    CHECK(h_sse.rfind("HTTP/1.1 200", 0) == 0);
    CHECK(h_sse.find("text/event-stream") != std::string::npos);
    CHECK(h_sse.find("id: xr-0123456789ab-0\n") != std::string::npos);

    // Mixed valid main cursor + malformed member: resumes main stream and replays samples stream.
    const auto mixed = request(f.server->port(),
                               "GET /v1/telemetry/sse HTTP/1.1\r\nHost: 127.0.0.1\r\nLast-Event-ID: xr-0123456789ab-0,junk\r\n\r\n",
                               "id: xr-0123456789ab-1\n");
    CHECK(mixed.rfind("HTTP/1.1 200", 0) == 0);
    CHECK(mixed.find("id: xr-0123456789ab-0\n") == std::string::npos);
    CHECK(mixed.find("id: xr-0123456789ab-s0\n") != std::string::npos);
    CHECK(mixed.find("id: xr-0123456789ab-1\n") != std::string::npos);
}
