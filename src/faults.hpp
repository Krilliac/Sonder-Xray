// Hard page-fault tracing: every page read from disk into the target process,
// with the faulting virtual address, so it can be charged to a tensor.
// Windows: a private ETW system-logger session with the kernel
// MEMORY_HARD_FAULTS flag (needs an elevated X-ray). Elsewhere: unsupported.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace xray {

struct HardFault {
    std::uint64_t address = 0;  // faulting virtual address in the target
    std::uint32_t bytes = 0;    // bytes read from disk for this fault
    std::uint64_t time_ns = 0;  // when the fault happened, on the tracer's own clock (see now_ns())
};

class FaultTracer {
public:
    virtual ~FaultTracer() = default;
    // Faults recorded since the previous call (bounded; overflow counted in dropped()).
    // Delivery can lag the fault itself (Windows: the ETW session flushes about once a
    // second), so a fault may arrive one call later than the interval it happened in;
    // its time_ns says when it happened.
    virtual std::vector<HardFault> drain() = 0;
    virtual std::uint64_t dropped() const = 0;
    // The current time on the clock that stamps HardFault::time_ns (monotonic, ns).
    virtual std::uint64_t now_ns() const = 0;
    // True while the tracer is actively receiving events; false once stopped or failed.
    virtual bool alive() const { return true; }
    // Non-empty reason when alive() becomes false.
    virtual std::string failure_reason() const { return {}; }
};

// Returns null with err set when tracing is unavailable (not elevated, not Windows).
std::unique_ptr<FaultTracer> start_fault_tracer(std::uint32_t pid, std::string& err);

// Helpers exposed for unit tests (ETW session naming and PID/TID event filtering).
std::wstring etw_session_name(std::uint32_t self_pid);
bool etw_fault_matches_target(std::uint32_t event_pid, std::uint32_t target_pid, bool tid_in_target);

}  // namespace xray
