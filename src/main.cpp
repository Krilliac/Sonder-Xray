// sonder-xray: see README.md.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "collector.hpp"
#include "console.hpp"
#include "faults.hpp"
#include "gguf.hpp"
#include "http_server.hpp"
#include "probe.hpp"
#include "si_link.hpp"
#include "telemetry.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#ifndef XRAY_VERSION
#define XRAY_VERSION "0.2.0"
#endif

using namespace xray;

namespace {

std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop = true; }

#if defined(_WIN32)
std::atomic<bool> g_attach_done{true};

BOOL WINAPI on_console_ctrl(DWORD ctrl) {
    switch (ctrl) {
        case CTRL_C_EVENT:
        case CTRL_BREAK_EVENT:
        case CTRL_CLOSE_EVENT:
        case CTRL_LOGOFF_EVENT:
        case CTRL_SHUTDOWN_EVENT:
            g_stop = true;
            if (ctrl == CTRL_CLOSE_EVENT || ctrl == CTRL_LOGOFF_EVENT || ctrl == CTRL_SHUTDOWN_EVENT) {
                for (int i = 0; i < 200 && !g_attach_done.load(); ++i) Sleep(20);
            }
            return TRUE;
        default:
            return FALSE;
    }
}

struct AttachCtrlGuard {
    AttachCtrlGuard() {
        g_attach_done = false;
        SetConsoleCtrlHandler(on_console_ctrl, TRUE);
    }
    ~AttachCtrlGuard() {
        g_attach_done = true;
        SetConsoleCtrlHandler(on_console_ctrl, FALSE);
    }
};
#else
struct AttachCtrlGuard {};
#endif

const char* kUsage =
    "sonder-xray " XRAY_VERSION " - live GGUF tensor residency for a running inference process\n"
    "\n"
    "Usage:\n"
    "  sonder-xray attach [target] [options]   watch a process and serve it to Observatory\n"
    "  sonder-xray gguf <file.gguf> [--json]    print a model's tensor map (no process needed)\n"
    "  sonder-xray --version\n"
    "\n"
    "Target (one of; default --name sonder-infer):\n"
    "  --pid N                 process id\n"
    "  --name EXE              process name, e.g. sonder-infer or llama-server\n"
    "  --si URL                a Sonder-Inference server (http://127.0.0.1:11437); also links\n"
    "                          X-ray models to SI model ids and model_instance_id\n"
    "  --si-ready-file PATH    the file `sonder-infer serve --ready-file` wrote\n"
    "\n"
    "Options:\n"
    "  --interval MS           sample period (default 1000, minimum 100)\n"
    "  --table-interval S      resend the per-tensor table (xray.model.tensors) every S seconds\n"
    "                          (default 60; 0 = no timed resend; a value between 0 and 1 counts\n"
    "                          as 1; a plain decimal number such as 60, 0.5 or 1e2). A model's\n"
    "                          table is also resent once half of the main event ring (4096\n"
    "                          events, of any kind) has been emitted since its last table\n"
    "                          began, with any S\n"
    "  --listen HOST:PORT      producer address (default 127.0.0.1:11439)\n"
    "  --no-serve              do not serve telemetry\n"
    "  --token-file PATH       require this bearer token on every request\n"
    "  --si-token-file PATH    bearer token for --si\n"
    "  --cors-origin ORIGIN    add an allowed browser origin (repeatable)\n"
    "  --hard-faults           trace hard page faults with ETW (Windows, run elevated)\n"
    "  --once                  measure once, print /v1/xray/models JSON and exit\n"
    "  --duration S            stop after S seconds\n"
    "  --quiet                 no live console view\n"
    "  --ascii                 ASCII-only console view\n";

std::string read_token(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "cannot read token file %s\n", path.c_str());
        std::exit(2);
    }
    std::stringstream ss;
    ss << f.rdbuf();
    std::string t = ss.str();
    while (!t.empty() && (t.back() == '\n' || t.back() == '\r' || t.back() == ' ')) t.pop_back();
    if (t.empty() || t.size() > 4096) {
        std::fprintf(stderr, "token file %s is empty or too long\n", path.c_str());
        std::exit(2);
    }
    for (unsigned char c : t) {
        if (c <= 0x20 || c >= 0x7f) {
            std::fprintf(stderr, "token file %s contains invalid whitespace or control characters\n", path.c_str());
            std::exit(2);
        }
    }
    return t;
}

int cmd_gguf(int argc, char** argv) {
    if (argc < 3) {
        std::fputs(kUsage, stderr);
        return 2;
    }
    const bool json = argc > 3 && std::string(argv[3]) == "--json";
    GgufError err;
    auto m = read_gguf(argv[2], err);
    if (!m) {
        std::fprintf(stderr, "%s: %s\n", sanitize_terminal(argv[2]).c_str(), sanitize_terminal(err.message).c_str());
        return 1;
    }
    if (json) {
        Json o = Json::object();
        o.set("architecture", m->architecture);
        o.set("name", m->name);
        o.set("version", m->version);
        o.set("file_bytes", static_cast<unsigned long long>(m->file_bytes));
        o.set("data_offset", static_cast<unsigned long long>(m->data_offset));
        o.set("alignment", m->alignment);
        o.set("layer_count", m->layer_count);
        Json ts = Json::array();
        for (const auto& t : m->tensors) {
            Json j = Json::object();
            j.set("name", t.name);
            j.set("layer", t.layer);
            j.set("group", t.group);
            j.set("type", ggml_type_name(t.ggml_type));
            j.set("offset", static_cast<unsigned long long>(t.file_offset));
            j.set("bytes", static_cast<unsigned long long>(t.bytes));
            ts.push(std::move(j));
        }
        o.set("tensors", std::move(ts));
        std::cout << o.dump() << "\n";
        return 0;
    }
    std::printf("%s  arch=%s  GGUF v%u  %s  %zu tensors  %d layers  data at %llu\n", sanitize_terminal(argv[2]).c_str(),
                sanitize_terminal(m->architecture).c_str(), m->version, human_bytes(m->file_bytes).c_str(),
                m->tensors.size(), m->layer_count, static_cast<unsigned long long>(m->data_offset));
    std::map<std::string, std::uint64_t> groups;
    for (const auto& t : m->tensors) groups[t.group] += t.bytes;
    for (const auto& [g, b] : groups) std::printf("  %-7s %s\n", g.c_str(), human_bytes(b).c_str());
    return 0;
}

struct AttachArgs {
    std::uint32_t pid = 0;
    std::string name, si_url, si_ready, si_token, token;
    int interval_ms = 1000;
    std::string listen = "127.0.0.1:11439";
    bool serve = true, hard_faults = false, once = false, quiet = false, ascii = false;
    double duration_s = 0;
    double table_interval_s = 60.0;
    std::vector<std::string> origins;
};

// The whole argument must be a plain decimal number: digits, an optional fraction
// (".digits") and an optional exponent ("e" or "E", an optional sign, digits). No
// sign, spaces, hex, nan or inf. A value that overflows, or that underflows to 0
// from non-zero digits (1e-400), is refused. 0 stays 0 (no timed re-send); anything
// between 0 and 1 is raised to 1 second.
bool parse_table_interval(const std::string& s, double& out) {
    const std::size_t n = s.size();
    std::size_t i = 0;
    auto digits = [&]() {
        const std::size_t start = i;
        while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
        return i > start;
    };
    if (!digits()) return false;
    if (i < n && s[i] == '.') {
        ++i;
        if (!digits()) return false;
    }
    const std::size_t mantissa_end = i;
    if (i < n && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < n && (s[i] == '+' || s[i] == '-')) ++i;
        if (!digits()) return false;
    }
    if (i != n) return false;
    bool nonzero = false;
    for (std::size_t k = 0; k < mantissa_end; ++k)
        if (s[k] >= '1' && s[k] <= '9') nonzero = true;
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (end != s.c_str() + n || !std::isfinite(v)) return false;  // overflow gives HUGE_VAL
    if (v == 0.0 && nonzero) return false;                        // underflowed to 0
    out = v == 0.0 ? 0.0 : std::max(1.0, v);
    return true;
}

bool parse_attach(int argc, char** argv, AttachArgs& a) {
    for (int i = 2; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", k.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (k == "--pid") a.pid = static_cast<std::uint32_t>(std::strtoul(val().c_str(), nullptr, 10));
        else if (k == "--name") a.name = val();
        else if (k == "--si") a.si_url = val();
        else if (k == "--si-ready-file") a.si_ready = val();
        else if (k == "--si-token-file") a.si_token = read_token(val());
        else if (k == "--token-file") a.token = read_token(val());
        else if (k == "--interval") a.interval_ms = std::max(100, std::atoi(val().c_str()));
        else if (k == "--table-interval") {
            const std::string v = val();
            if (!parse_table_interval(v, a.table_interval_s)) {
                std::fprintf(stderr, "--table-interval wants a number of seconds, 0 or more (got \"%s\")\n", v.c_str());
                return false;
            }
        }
        else if (k == "--listen") a.listen = val();
        else if (k == "--no-serve") a.serve = false;
        else if (k == "--cors-origin") a.origins.push_back(val());
        else if (k == "--hard-faults") a.hard_faults = true;
        else if (k == "--once") a.once = true;
        else if (k == "--duration") a.duration_s = std::atof(val().c_str());
        else if (k == "--quiet") a.quiet = true;
        else if (k == "--ascii") a.ascii = true;
        else {
            std::fprintf(stderr, "unknown option %s\n\n%s", k.c_str(), kUsage);
            return false;
        }
    }
    return true;
}

int cmd_attach(int argc, char** argv) {
    AttachArgs a;
    if (!parse_attach(argc, argv, a)) return 2;

    SiInfo si;
    std::string err;
    if (!a.si_ready.empty()) {
        auto r = read_ready_file(a.si_ready, err);
        // The ready file is untrusted input and its error text can quote it.
        if (!r) {
            std::fprintf(stderr, "%s\n", sanitize_terminal(err).c_str());
            return 1;
        }
        if (!err.empty()) std::fprintf(stderr, "warning: %s\n", sanitize_terminal(err).c_str());
        err.clear();
        si = *r;
        if (a.si_url.empty()) a.si_url = si.url;
    }
    auto refresh_si = [&](bool report) {
        if (a.si_url.empty()) return false;
        std::string e;
        if (!fetch_si_health(a.si_url, a.si_token, si, e)) {
            if (report) std::fprintf(stderr, "Sonder-Inference health: %s\n", sanitize_terminal(e).c_str());
            return false;
        }
        return true;
    };
    refresh_si(true);

    const bool pid_from_si = !a.pid && si.pid != 0;
    std::uint32_t pid = a.pid ? a.pid : si.pid;
    if (pid_from_si && !verify_si_target_pid(pid, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    if (!pid) {
        const std::string name = a.name.empty() ? "sonder-infer" : a.name;
        const auto pids = find_processes(name);
        if (pids.empty()) {
            std::fprintf(stderr,
                         "no target: no process named %s (give --pid, --name, or --si with a Sonder-Inference "
                         "that reports process.pid)\n",
                         name.c_str());
            return 1;
        }
        if (pids.size() > 1) std::fprintf(stderr, "%zu processes named %s; using pid %u\n", pids.size(), name.c_str(), pids.front());
        pid = pids.front();
    }
    auto probe = open_probe(pid, err);
    if (!probe) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }

    [[maybe_unused]] AttachCtrlGuard ctrl_guard;  // an empty stub off Windows
    TelemetryHub hub(make_identity(XRAY_VERSION), 8192);
    CollectorOptions copts;
    copts.table_interval_s = a.table_interval_s;
    Collector collector(std::move(probe), &hub, copts);
    if (!si.models.empty() || !si.instance_id.empty()) collector.set_si_links(si.models, si.instance_id);
    if (a.hard_faults) {
        auto tracer = start_fault_tracer(pid, err);
        if (tracer) collector.set_fault_tracer(std::move(tracer), "on");
        else {
            std::fprintf(stderr, "hard-fault tracing off: %s\n", err.c_str());
            collector.set_fault_tracer(nullptr, "unavailable: " + err);
        }
    }

    if (a.once) {
        collector.tick();
        std::cout << collector.models_json().dump() << "\n";
        return 0;
    }

    ServerOptions so;
    so.cors_origins = default_cors_origins();
    for (const auto& o : a.origins) so.cors_origins.push_back(o);
    so.token = a.token;
    const auto colon = a.listen.rfind(':');
    if (colon == std::string::npos) {
        std::fprintf(stderr, "--listen wants HOST:PORT\n");
        return 2;
    }
    so.host = a.listen.substr(0, colon);
    if (!so.host.empty() && so.host.front() == '[') so.host = so.host.substr(1, so.host.size() - 2);
    so.port = std::atoi(a.listen.c_str() + colon + 1);
    const bool loopback = so.host == "127.0.0.1" || so.host == "::1" || so.host == "localhost";
    if (a.serve && !loopback && so.token.empty()) {
        std::fprintf(stderr, "refusing to serve on %s without --token-file\n", so.host.c_str());
        return 2;
    }
    HttpServer server(hub, so);
    server.route("/v1/xray/health", [&] { return collector.health(); });
    server.route("/v1/xray/models", [&] { return collector.models_json(); });
    if (a.serve && !server.start(err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    ConsoleOptions co;
    co.unicode = !a.ascii;
    if (a.serve) co.serve_url = server.base_url();
    if (!a.quiet) console_init(co);
    else if (a.serve) std::fprintf(stderr, "serving %s (Observatory: add it as a producer)\n", server.base_url().c_str());

    const auto started = std::chrono::steady_clock::now();
    std::uint64_t last_faults = 0;
    bool have_last = false;
    int tick_no = 0;
    while (!g_stop) {
        const auto t0 = std::chrono::steady_clock::now();
        if (tick_no > 0 && tick_no % 5 == 0 && !a.si_url.empty() && refresh_si(false))
            collector.set_si_links(si.models, si.instance_id);
        if (!collector.tick()) {
            std::fprintf(stderr, "target process %u exited\n", pid);
            break;
        }
        ++tick_no;
        const auto ctr = collector.counters();
        const double pf = have_last && ctr.page_faults >= last_faults
                              ? (ctr.page_faults - last_faults) * 1000.0 / a.interval_ms
                              : 0.0;
        last_faults = ctr.page_faults;
        have_last = true;
        if (!a.quiet) {
            std::fputs(render_frame(collector, co, pf).c_str(), stdout);
            std::fflush(stdout);
        }
        if (a.duration_s > 0 &&
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count() >= a.duration_s)
            break;
        const auto next = t0 + std::chrono::milliseconds(a.interval_ms);
        while (!g_stop && std::chrono::steady_clock::now() < next) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    server.stop();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h") {
        std::fputs(kUsage, argc < 2 ? stderr : stdout);
        return argc < 2 ? 2 : 0;
    }
    const std::string cmd = argv[1];
    if (cmd == "--version") {
        std::puts("sonder-xray " XRAY_VERSION);
        return 0;
    }
    if (cmd == "gguf") return cmd_gguf(argc, argv);
    if (cmd == "attach") return cmd_attach(argc, argv);
    std::fprintf(stderr, "unknown command %s\n\n%s", cmd.c_str(), kUsage);
    return 2;
}
