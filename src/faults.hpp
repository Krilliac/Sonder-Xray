// Hard page-fault tracing: every page read from disk into the target process,
// with the faulting virtual address, so it can be charged to a tensor.
// Windows: a private ETW system-logger session with the kernel
// MEMORY_HARD_FAULTS flag (needs an elevated X-ray). Elsewhere: unsupported.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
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

// Helpers exposed for unit tests (ETW session naming, stale-session cleanup, PID/TID
// event filtering and thread-set maintenance). All are pure and thread-safe.

// "SonderXrayHardFaults-<self_pid>": one kernel session per X-ray process.
std::wstring etw_session_name(std::uint32_t self_pid);
// The single fixed session name used before per-PID names; always stale now.
inline constexpr wchar_t kLegacyEtwSessionName[] = L"SonderXrayHardFaults";
// The owning X-ray PID of a per-PID session name, or 0 when `name` is not exactly
// "SonderXrayHardFaults-" followed by 1-10 decimal digits (no sign, no leading zero)
// whose value is a non-zero 32-bit PID.
std::uint32_t etw_session_owner_pid(std::wstring_view name);

// What is known about the process that owns a per-PID session name.
enum class EtwOwnerState {
    dead,        // no such process (or it has exited)
    live_xray,   // a running process whose image is an X-ray
    live_other,  // a running process with another image: the PID was reused
    unknown,     // could not tell (for example access denied): treated as live
};
// Whether a running ETW session named `name` should be stopped before this X-ray
// (`self_pid`) starts its own: the legacy fixed name always; a per-PID name whose owner
// is dead or is a non-X-ray process (PID reuse); never our own session, never a live or
// unknown X-ray's, never a name that is not ours. `owner_state` is consulted only for a
// well-formed per-PID name other than self_pid.
bool etw_session_is_stale(std::wstring_view name, std::uint32_t self_pid,
                          EtwOwnerState (*owner_state)(std::uint32_t pid));
// Whether `image_path` (a full path or bare file name) names an X-ray executable:
// its file name equals the file name of `own_image_path` or "sonder-xray.exe",
// compared ASCII-case-insensitively.
bool is_xray_image(std::wstring_view image_path, std::wstring_view own_image_path);

// A hard-fault event belongs to the target when its header names the target PID or
// its payload thread id is one of the target's known threads.
bool etw_fault_matches_target(std::uint32_t event_pid, std::uint32_t target_pid, bool tid_in_target);

// One ETW thread start/end of the target, in delivery order.
struct ThreadEvent {
    std::uint32_t tid = 0;
    bool started = false;
};
// Folds the thread events delivered while a thread snapshot was being taken into that
// snapshot, in order: a start inserts its TID (a thread the snapshot missed), an end
// erases it (a thread that ended after the snapshot saw it).
void merge_thread_snapshot(std::unordered_set<std::uint32_t>& snapshot, const std::vector<ThreadEvent>& during);

}  // namespace xray
