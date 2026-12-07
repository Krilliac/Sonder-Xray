#include "telemetry.hpp"

#include <chrono>
#include <cstdio>
#include <ctime>
#include <random>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#else
#include <unistd.h>
#endif

namespace xray {

namespace {
std::string hostname() {
    char b[256] = {};
#if defined(_WIN32)
    DWORD n = sizeof b;
    if (GetComputerNameA(b, &n)) return std::string(b, n);
    return "host";
#else
    if (gethostname(b, sizeof b - 1) == 0 && b[0]) return b;
    return "host";
#endif
}

std::string trim(std::string s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(0, 1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.pop_back();
    return s;
}
}  // namespace

Identity make_identity(const std::string& version) {
    std::random_device rd;
    std::mt19937_64 g((static_cast<std::uint64_t>(rd()) << 32) ^ rd() ^
                      static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
    char hex[16];
    std::snprintf(hex, sizeof hex, "%012llx", static_cast<unsigned long long>(g() & 0xFFFFFFFFFFFFull));
    Identity id;
    id.version = version;
    id.node_id = hostname();
    id.instance_id = std::string("xr-") + hex;
    id.session_id = std::string("xrs-") + hex;
    return id;
}

std::uint64_t mono_ns() {
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    // The envelope caps mono_ns at 2^53 - 1 (docs/telemetry-schema.md in Observatory).
    return static_cast<std::uint64_t>(ns) & ((1ull << 53) - 1);
}

std::string wall_time_now() {
    const auto now = std::chrono::system_clock::now();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    const std::time_t secs = static_cast<std::time_t>(ms / 1000);
    std::tm tm{};
#if defined(_WIN32)
    gmtime_s(&tm, &secs);
#else
    gmtime_r(&secs, &tm);
#endif
    char b[64];
    std::snprintf(b, sizeof b, "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                  tm.tm_hour, tm.tm_min, tm.tm_sec, static_cast<int>(ms % 1000));
    return b;
}

bool parse_event_id(const std::string& raw, std::string& instance, Stream& stream, std::uint64_t& seq) {
    const std::string id = trim(raw);
    const auto dash = id.rfind('-');
    if (dash == std::string::npos || dash == 0 || dash + 1 >= id.size()) return false;
    instance = id.substr(0, dash);
    std::string tail = id.substr(dash + 1);
    stream = Stream::main;
    if (tail[0] == 's') {
        stream = Stream::samples;
        tail.erase(0, 1);
    }
    if (tail.empty() || tail.size() > 18) return false;
    for (char c : tail)
        if (c < '0' || c > '9') return false;
    if (tail.size() > 1 && tail[0] == '0') return false;
    seq = std::stoull(tail);
    return true;
}

bool valid_resume_cursor(const std::string& value) {
    if (value.empty()) return true;
    std::size_t start = 0;
    while (true) {
        auto comma = value.find(',', start);
        if (comma == std::string::npos) comma = value.size();
        std::string inst;
        Stream st;
        std::uint64_t seq = 0;
        if (!parse_event_id(value.substr(start, comma - start), inst, st, seq)) return false;
        if (comma == value.size()) return true;
        start = comma + 1;
    }
}

TelemetryHub::TelemetryHub(Identity id, std::size_t cap) : id_(std::move(id)), cap_(cap ? cap : 1) {}

void TelemetryHub::emit(const std::string& type, Json attributes, Stream stream, const std::string& model_instance_id,
                        const std::string& device_id) {
    std::lock_guard<std::mutex> l(mu_);
    const int s = static_cast<int>(stream);
    Envelope e;
    e.stream = stream;
    e.sequence = next_seq_[s]++;
    e.order = order_++;
    e.id = id_.instance_id + (stream == Stream::samples ? "-s" : "-") + std::to_string(e.sequence);

    Json producer = Json::object();
    producer.set("name", id_.name);
    producer.set("version", id_.version);
    producer.set("node_id", id_.node_id);
    producer.set("instance_id", id_.instance_id);
    producer.set("role", "system");
    producer.set("synthetic", false);
    if (stream == Stream::samples) producer.set("stream", "samples");

    Json sampling = Json::object();
    sampling.set("level", "standard");
    sampling.set("sampled", true);

    Json env = Json::object();
    env.set("schema", "sonder.observatory.event/1");
    env.set("event_id", e.id);
    env.set("sequence", e.sequence);
    env.set("event_type", type);
    env.set("wall_time", wall_time_now());
    env.set("mono_ns", mono_ns());
    env.set("session_id", id_.session_id);
    env.set("run_id", nullptr);
    env.set("request_id", nullptr);
    env.set("model_instance_id", model_instance_id.empty() ? Json() : Json(model_instance_id));
    env.set("device_id", device_id.empty() ? Json() : Json(device_id));
    env.set("producer", std::move(producer));
    env.set("sampling", std::move(sampling));
    env.set("attributes", std::move(attributes));
    e.line = env.dump();

    auto& r = ring_[s];
    r.push_back(std::move(e));
    while (r.size() > cap_) r.pop_front();
    cv_.notify_all();
}

TelemetryHub::Window TelemetryHub::window(Stream s) const {
    std::lock_guard<std::mutex> l(mu_);
    const auto& r = ring_[static_cast<int>(s)];
    Window w;
    w.retained = r.size();
    if (!r.empty()) w.oldest = r.front().sequence;
    w.next = next_seq_[static_cast<int>(s)];
    return w;
}

std::uint64_t TelemetryHub::total_emitted() const {
    std::lock_guard<std::mutex> l(mu_);
    return next_seq_[0] + next_seq_[1];
}

Cursor TelemetryHub::subscribe(const std::string& last_event_id, bool since_now) {
    std::lock_guard<std::mutex> l(mu_);
    Cursor c;
    for (int s = 0; s < 2; ++s) {
        const auto& r = ring_[s];
        c.next_seq[s] = since_now ? next_seq_[s] : (r.empty() ? next_seq_[s] : r.front().sequence);
    }
    if (since_now || last_event_id.empty()) return c;
    std::size_t start = 0;
    bool seen[2] = {false, false};
    constexpr std::size_t kMaxCursorMembers = 64;
    std::size_t members = 0;
    while (start <= last_event_id.size() && members < kMaxCursorMembers) {
        ++members;
        auto comma = last_event_id.find(',', start);
        if (comma == std::string::npos) comma = last_event_id.size();
        std::string inst;
        Stream st;
        std::uint64_t seq = 0;
        if (parse_event_id(last_event_id.substr(start, comma - start), inst, st, seq) && inst == id_.instance_id) {
            const int s = static_cast<int>(st);
            if (!seen[s]) {
                seen[s] = true;
                const auto& r = ring_[s];
                const std::uint64_t oldest = r.empty() ? next_seq_[s] : r.front().sequence;
                if (seq + 1 >= oldest && seq + 1 <= next_seq_[s]) {
                    c.next_seq[s] = seq + 1;
                } else if (seq + 1 < oldest) {
                    // Older than the retained window: announce the gap, replay the window.
                    const std::string pre = s == 1 ? "s" : "";
                    c.pending_comments.push_back("resume-gap " + pre + std::to_string(seq + 1) + "-" + pre +
                                                 std::to_string(oldest - 1));
                    c.next_seq[s] = oldest;
                }
                // A cursor ahead of next_seq is malformed for this instance: whole window (default).
            }
        }
        start = comma + 1;
    }
    return c;
}

TelemetryHub::Batch TelemetryHub::next(Cursor& c, int timeout_ms) {
    std::unique_lock<std::mutex> l(mu_);
    Batch b;
    b.comments.swap(c.pending_comments);
    auto have = [&] {
        return closed_ || c.next_seq[0] < next_seq_[0] || c.next_seq[1] < next_seq_[1];
    };
    if (!have()) cv_.wait_for(l, std::chrono::milliseconds(timeout_ms), have);
    std::uint64_t dropped = 0;
    std::size_t idx[2] = {0, 0};
    for (int s = 0; s < 2; ++s) {
        const auto& r = ring_[s];
        const std::uint64_t oldest = r.empty() ? next_seq_[s] : r.front().sequence;
        if (c.next_seq[s] < oldest) {
            dropped += oldest - c.next_seq[s];
            c.next_seq[s] = oldest;
        }
        idx[s] = static_cast<std::size_t>(c.next_seq[s] - oldest);
    }
    if (dropped) b.comments.push_back("dropped " + std::to_string(dropped));
    // Interleave both streams in emission order.
    while (b.events.size() < 2048) {
        const Envelope* pick = nullptr;
        int ps = -1;
        for (int s = 0; s < 2; ++s)
            if (idx[s] < ring_[s].size() && (!pick || ring_[s][idx[s]].order < pick->order)) {
                pick = &ring_[s][idx[s]];
                ps = s;
            }
        if (!pick) break;
        b.events.push_back(*pick);
        ++idx[ps];
        c.next_seq[ps] = pick->sequence + 1;
    }
    return b;
}

void TelemetryHub::shutdown() {
    std::lock_guard<std::mutex> l(mu_);
    closed_ = true;
    cv_.notify_all();
}

}  // namespace xray
