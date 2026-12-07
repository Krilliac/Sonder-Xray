// Operating-system view of another process: which files it maps, which pages
// of a mapping are resident, process memory counters and GPU usage.
// Windows (probe_win.cpp) is the primary platform; Linux (probe_linux.cpp)
// exists so the collector and its tests run in CI containers too.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "gguf.hpp"

namespace xray {

// Hard cap on pages allocated by a single query_pages() call (16M pages = 64 GiB at 4 KiB = 32 MiB PageMap).
inline constexpr std::uint64_t kMaxQueryPages = 16ull << 20;

struct MappedFile {
    std::string path;            // as the OS reports it, converted to a DOS path on Windows when possible
    std::uint64_t base = 0;      // address of the view in the target process
    std::uint64_t bytes = 0;     // view length
    std::uint64_t file_offset = 0;  // file offset the view starts at
};

// Per-page state flags, one byte per page.
enum PageFlag : std::uint8_t {
    kResident = 1 << 0,   // in the process working set (Windows) / present (Linux)
    kLargePage = 1 << 1,  // backed by a large page
    kLocked = 1 << 2,     // locked in memory (VirtualLock / mlock)
    kShared = 1 << 3,     // shared with another process
    kSwapped = 1 << 4,    // Linux: in swap
};

struct PageMap {
    std::uint64_t base = 0;
    std::uint64_t page_size = 4096;
    std::vector<std::uint8_t> flags;  // one entry per page
    std::vector<std::uint8_t> node;   // NUMA node per resident page (0 when unknown)
};

struct ProcessCounters {
    std::uint64_t page_faults = 0;       // cumulative, soft + hard
    std::uint64_t working_set = 0;
    std::uint64_t peak_working_set = 0;
    std::uint64_t private_bytes = 0;
    std::uint64_t pagefile_bytes = 0;
};

struct GpuEngine {
    std::string adapter;  // luid on Windows
    std::string engine;   // engtype (3D, Compute, Copy, VideoDecode, ...)
    double utilization = 0;  // percent, summed over the process's engines of this type
};

struct GpuAdapter {
    std::string luid;
    std::string name;
    std::uint64_t dedicated_total = 0;
    std::uint64_t process_dedicated = 0;  // this process's dedicated (VRAM) usage
    std::uint64_t process_shared = 0;     // this process's shared (system RAM) usage
};

struct GpuSample {
    bool available = false;
    std::vector<GpuEngine> engines;
    std::vector<GpuAdapter> adapters;
};

struct ProcessInfo {
    std::uint32_t pid = 0;
    std::string name;
    std::uint64_t page_size = 4096;
    std::uint64_t large_page_minimum = 0;
};

class Probe {
public:
    virtual ~Probe() = default;
    virtual const ProcessInfo& info() const = 0;
    virtual bool alive() = 0;
    virtual std::vector<MappedFile> mapped_files() = 0;
    // Fills pm for [base, base + bytes). Returns false with err on failure.
    virtual bool query_pages(std::uint64_t base, std::uint64_t bytes, PageMap& pm, std::string& err) = 0;
    // Opens and parses a mapped GGUF header safely (rejecting reparse points/non-disk files,
    // and impersonating the target token on Windows when running elevated).
    virtual std::optional<GgufModel> read_mapped_gguf(const std::string& path, GgufError& err) {
        return ::xray::read_gguf_mapped(path, err);
    }
    virtual bool counters(ProcessCounters& c) = 0;
    virtual GpuSample gpu() = 0;
};

// Opens a probe on pid. Returns null with err when the process cannot be opened.
std::unique_ptr<Probe> open_probe(std::uint32_t pid, std::string& err);
// Finds processes whose executable name matches (case-insensitive, with or without .exe).
std::vector<std::uint32_t> find_processes(const std::string& name);
std::string platform_name();

}  // namespace xray
