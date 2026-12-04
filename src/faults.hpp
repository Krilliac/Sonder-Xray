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
};

class FaultTracer {
public:
    virtual ~FaultTracer() = default;
    // Faults recorded since the previous call (bounded; overflow counted in dropped()).
    virtual std::vector<HardFault> drain() = 0;
    virtual std::uint64_t dropped() const = 0;
};

// Returns null with err set when tracing is unavailable (not elevated, not Windows).
std::unique_ptr<FaultTracer> start_fault_tracer(std::uint32_t pid, std::string& err);

}  // namespace xray
