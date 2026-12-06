// Real-socket tests of the producer endpoints.
#include <chrono>
#include <cstring>
#include <string>
#include <thread>

#include "check.hpp"
#include "http_server.hpp"
#include "json.hpp"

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
    const auto resp = request(f.server->port(), "GET /.well-known/sonder-telemetry HTTP/1.1\r\nHost: x\r\n\r\n");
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
    const auto resp = request(f.server->port(), "GET /v1/telemetry/sse HTTP/1.1\r\nHost: x\r\nLast-Event-ID: xr-0123456789ab-0\r\n\r\n",
                              "id: xr-0123456789ab-1\n");
    CHECK(resp.find("text/event-stream") != std::string::npos);
    CHECK(body_of(resp).rfind("retry: 2000\n\n", 0) == 0);
    CHECK(resp.find("id: xr-0123456789ab-0\n") == std::string::npos);
    CHECK(resp.find("id: xr-0123456789ab-s0\n") != std::string::npos);
    CHECK(resp.find("id: xr-0123456789ab-1\n") != std::string::npos);
}

TEST("http: malformed resume cursor is rejected with 400") {
    Fixture f;
    for (const char* path : {"/v1/telemetry/ndjson", "/v1/telemetry/sse"}) {
        const auto q = request(f.server->port(), std::string("GET ") + path + "?last_event_id=27 HTTP/1.1\r\nHost: x\r\n\r\n", "\r\n\r\n");
        CHECK(q.rfind("HTTP/1.1 400", 0) == 0);
        CHECK(q.find("invalid_last_event_id") != std::string::npos);
        CHECK(q.find("invalid_request_error") != std::string::npos);
        const auto h = request(f.server->port(), std::string("GET ") + path + " HTTP/1.1\r\nHost: x\r\nLast-Event-ID: 27\r\n\r\n", "\r\n\r\n");
        CHECK(h.rfind("HTTP/1.1 400", 0) == 0);
        CHECK(h.find("text/event-stream") == std::string::npos);
    }
    // A well-formed id from another instance still replays from the start.
    Json a = Json::object();
    f.hub.emit("xray.attached", a);
    const auto ok = request(f.server->port(), "GET /v1/telemetry/ndjson?last_event_id=xr-other-9 HTTP/1.1\r\nHost: x\r\n\r\n", "}\n");
    CHECK(ok.rfind("HTTP/1.1 200", 0) == 0);
    CHECK(ok.find("xray.attached") != std::string::npos);
}

TEST("http: NDJSON stream and keepalive") {
    Fixture f;
    Json a = Json::object();
    f.hub.emit("xray.attached", a);
    const auto resp = request(f.server->port(), "GET /v1/telemetry?format=ndjson HTTP/1.1\r\nHost: x\r\n\r\n", "}\n\n");
    CHECK(resp.find("application/x-ndjson") != std::string::npos);
    const auto body = body_of(resp);
    auto line = Json::parse(body.substr(0, body.find('\n')));
    REQUIRE(line.has_value());
    CHECK_EQ(line->get("event_type")->str(), std::string("xray.attached"));
}

TEST("http: CORS allowlist and preflight") {
    Fixture f;
    auto ok = request(f.server->port(),
                      "OPTIONS /v1/telemetry/sse HTTP/1.1\r\nHost: x\r\nOrigin: http://127.0.0.1:5173\r\n\r\n");
    CHECK(ok.rfind("HTTP/1.1 204", 0) == 0);
    CHECK(ok.find("Access-Control-Allow-Origin: http://127.0.0.1:5173") != std::string::npos);
    CHECK(ok.find("Last-Event-ID") != std::string::npos);
    auto bad = request(f.server->port(),
                       "GET /.well-known/sonder-telemetry HTTP/1.1\r\nHost: x\r\nOrigin: http://evil.example\r\n\r\n");
    CHECK(bad.rfind("HTTP/1.1 403", 0) == 0);
    CHECK(bad.find("forbidden_origin") != std::string::npos);
    CHECK(bad.find("Access-Control-Allow-Origin") == std::string::npos);
}

TEST("http: bearer token") {
    Fixture f("s3cret");
    auto no = request(f.server->port(), "GET /v1/xray/health HTTP/1.1\r\nHost: x\r\n\r\n");
    CHECK(no.rfind("HTTP/1.1 401", 0) == 0);
    auto wrong = request(f.server->port(), "GET /v1/xray/health HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer nope\r\n\r\n");
    CHECK(wrong.rfind("HTTP/1.1 401", 0) == 0);
    auto yes = request(f.server->port(), "GET /v1/xray/health HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer s3cret\r\n\r\n");
    CHECK(yes.rfind("HTTP/1.1 200", 0) == 0);
    CHECK(body_of(yes).find("ready") != std::string::npos);
    auto pre = request(f.server->port(),
                       "OPTIONS /v1/xray/health HTTP/1.1\r\nHost: x\r\nOrigin: http://localhost:5173\r\n\r\n");
    CHECK(pre.rfind("HTTP/1.1 204", 0) == 0);  // preflight needs no token
}

TEST("http: unknown route and method") {
    Fixture f;
    CHECK(request(f.server->port(), "GET /nope HTTP/1.1\r\nHost: x\r\n\r\n").rfind("HTTP/1.1 404", 0) == 0);
    CHECK(request(f.server->port(), "POST /v1/xray/health HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n")
              .rfind("HTTP/1.1 405", 0) == 0);
}
