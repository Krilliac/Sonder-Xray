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
    int max_connections = 32;
    int io_timeout_ms = 5000;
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
    struct ClientSlot {
        std::intptr_t fd = -1;
        bool done = false;
        std::thread thread;
    };

    void accept_loop();
    void handle(std::intptr_t fd);
    void reap_finished();

    TelemetryHub& hub_;
    ServerOptions opts_;
    std::vector<std::pair<std::string, JsonRoute>> routes_;
    std::intptr_t listen_fd_ = -1;
    int bound_port_ = 0;
    bool is_loopback_bind_ = false;
#if defined(_WIN32)
    bool wsa_started_ = false;
#endif
    std::atomic<bool> running_{false};
    std::atomic<int> subscribers_{0};
    std::atomic<int> active_{0};
    std::thread acceptor_;
    std::mutex conn_mu_;
    std::vector<std::unique_ptr<ClientSlot>> workers_;
};

}  // namespace xray
