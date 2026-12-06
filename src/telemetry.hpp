// Observatory event envelopes (sonder.observatory.event/1) with two sequence
// streams: the default stream for state changes and the "samples" stream for
// periodic *.sample events, each a bounded ring, plus per-subscriber cursors
// with the Live producer protocol v1 resume rules.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "json.hpp"

namespace xray {

enum class Stream { main = 0, samples = 1 };

struct Envelope {
    Stream stream = Stream::main;
    std::uint64_t sequence = 0;
    std::uint64_t order = 0;  // global emission order across streams
    std::string id;           // <instance>-<seq> or <instance>-s<seq>
    std::string line;         // serialized envelope, one line
};

struct Identity {
    std::string name = "sonder-xray";
    std::string version;
    std::string node_id;
    std::string instance_id;  // xr-<12 hex>
    std::string session_id;   // xrs-<same hex>
};

Identity make_identity(const std::string& version);
std::uint64_t mono_ns();
std::string wall_time_now();

class Cursor;

class TelemetryHub {
public:
    TelemetryHub(Identity id, std::size_t capacity_per_stream);

    // Builds and retains one envelope. Never blocks on subscribers.
    void emit(const std::string& event_type, Json attributes, Stream stream = Stream::main,
              const std::string& model_instance_id = {}, const std::string& device_id = {});

    const Identity& identity() const { return id_; }

    // Events retained per stream (the ring size a late subscriber is replayed from).
    std::size_t capacity() const { return cap_; }

    struct Window {
        std::size_t retained = 0;
        std::optional<std::uint64_t> oldest;
        std::uint64_t next = 0;
    };
    Window window(Stream s) const;

    // A subscriber cursor positioned by a Last-Event-ID value (may be empty) or since=now.
    Cursor subscribe(const std::string& last_event_id, bool since_now);

    // Blocks up to timeout_ms for new events; returns the batch and SSE comments
    // (resume-gap, dropped) that must precede it.
    struct Batch {
        std::vector<std::string> comments;
        std::vector<Envelope> events;
    };
    Batch next(Cursor& c, int timeout_ms);
    void shutdown();

    std::uint64_t total_emitted() const;

private:
    friend class Cursor;
    Identity id_;
    std::size_t cap_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Envelope> ring_[2];
    std::uint64_t next_seq_[2] = {0, 0};
    std::uint64_t order_ = 0;
    bool closed_ = false;
};

class Cursor {
public:
    std::uint64_t next_seq[2] = {0, 0};
    std::vector<std::string> pending_comments;
};

// Parses one Last-Event-ID member; false when malformed.
bool parse_event_id(const std::string& id, std::string& instance, Stream& stream, std::uint64_t& seq);

// True when every comma-separated member of a Last-Event-ID / last_event_id value parses as an event id.
// An empty value is valid (no cursor). Ids of another instance are valid (they replay from the start).
bool valid_resume_cursor(const std::string& value);

}  // namespace xray
