// Loopback HTTP/1.1 server for the Live producer protocol v1: discovery,
// SSE and NDJSON streams, exact-match CORS allowlist, optional bearer token,
// at most 8 stream subscribers. Winsock on Windows, BSD sockets elsewhere.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "json.hpp"
#include "telemetry.hpp"

namespace xray {

struct ServerOptions {
    std::string host = "127.0.0.1";
    int port = 11439;
    std::vector<std::string> cors_origins;  // exact match
    std::string token;                      // empty: no auth
    int keepalive_ms = 15000;
    int max_subscribers = 8;
};

std::vector<std::string> default_cors_origins();

class HttpServer {
public:
    using JsonRoute = std::function<Json()>;

    HttpServer(TelemetryHub& hub, ServerOptions opts);
    ~HttpServer();

    // Extra GET routes answering JSON (for example /v1/xray/health).
    void route(const std::string& path, JsonRoute fn);

    bool start(std::string& err);
    void stop();
    int port() const { return bound_port_; }
    std::string base_url() const;
    Json discovery() const;

private:
    void accept_loop();
    void handle(std::intptr_t fd);

    TelemetryHub& hub_;
    ServerOptions opts_;
    std::vector<std::pair<std::string, JsonRoute>> routes_;
    std::intptr_t listen_fd_ = -1;
    int bound_port_ = 0;
    std::atomic<bool> running_{false};
    std::atomic<int> subscribers_{0};
    std::atomic<int> active_{0};
    std::thread acceptor_;
};

}  // namespace xray
