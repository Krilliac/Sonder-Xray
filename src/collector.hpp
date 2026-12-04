// Ties the probe, the GGUF tensor map and the hard-fault tracer together:
// once per tick it finds the model files the target maps, measures page
// residency per tensor and per layer, charges hard faults to tensors and
// emits sonder.xray.events/1 into the telemetry hub.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "faults.hpp"
#include "gguf.hpp"
#include "json.hpp"
#include "probe.hpp"
#include "telemetry.hpp"

namespace xray {

struct SiModelLink {
    std::string file;               // GGUF basename as Sonder-Inference reports it
    std::string model;              // SI model id
    std::string model_instance_id;  // SI's model_instance_id while resident
};

struct TensorState {
    std::uint64_t pages = 0;
    std::uint64_t resident = 0;
    std::uint64_t large = 0;
    std::uint64_t locked = 0;
    std::uint64_t shared = 0;
    std::uint64_t faults = 0;        // hard faults charged since attach
    std::uint64_t fault_bytes = 0;
    double ratio() const { return pages ? static_cast<double>(resident) / static_cast<double>(pages) : 0.0; }
};

struct ModelState {
    MappedFile view;
    GgufModel gguf;
    std::string label;   // file stem
    std::string file;    // basename
    SiModelLink si;      // empty unless linked to Sonder-Inference
    std::vector<TensorState> tensors;      // parallel to gguf.tensors
    std::vector<double> last_ratio;        // for change events
    std::size_t change_cursor = 0;         // next tensor the change scan examines
    std::vector<std::uint64_t> fault_reported;  // per tensor: faults total at its last xray.faults.tensors report
    std::size_t fault_cursor = 0;          // next tensor the fault-report scan examines
    // Count of non-table main-stream events (main next sequence minus table parts emitted)
    // when this model's last keyframe began; the ring rule measures from here.
    std::uint64_t table_mark = 0;
    bool measured = false;                 // a residency measurement has succeeded
    std::uint64_t table_seq = 0;           // xray.model.tensors keyframes sent for this mapping
    std::uint64_t table_sent_ns = 0;       // clock value when the last keyframe was sent
    std::map<int, std::uint64_t> numa_pages;
    std::uint64_t resident_pages = 0, total_pages = 0, large_pages = 0, locked_pages = 0, shared_pages = 0;
    std::uint64_t faults_tick = 0, fault_bytes_tick = 0, faults_total = 0, fault_bytes_total = 0;
};

struct CollectorOptions {
    std::uint64_t min_model_bytes = 1 << 20;  // ignore tiny .gguf views (vocab-only files)
    double change_threshold = 0.05;           // xray.tensors.changed when a tensor moves this much
    std::size_t max_changed_per_event = 32;
    std::size_t max_changed_events_per_tick = 16;  // xray.tensors.changed events per model per tick
    // xray.model.tensors chunk size: 24 rows x 9 nodes + 8 = 224 attribute nodes with the
    // fault fields, under the consumer's 256.
    std::size_t max_table_tensors_per_event = 24;
    std::size_t max_fault_tensors_per_event = 32;  // xray.faults.tensors entries per event
    std::size_t max_fault_events_per_tick = 16;    // xray.faults.tensors events per model per tick
    // Keyframe period for xray.model.tensors; 0 = no timed re-send (the first send and the
    // hub-ring rule still apply).
    double table_interval_s = 60.0;
    // Monotonic nanosecond clock for the keyframe interval; empty means mono_ns(). Tests inject one.
    std::function<std::uint64_t()> clock_ns;
};

class Collector {
public:
    Collector(std::unique_ptr<Probe> probe, TelemetryHub* hub, CollectorOptions opts = {});

    void set_fault_tracer(std::unique_ptr<FaultTracer> t, const std::string& status);
    void set_si_links(std::vector<SiModelLink> links, const std::string& si_instance_id);

    // One measurement. Returns false once the target process has exited.
    bool tick();

    // Thread-safe snapshots for HTTP routes and the console view.
    Json health() const;
    Json models_json() const;
    std::vector<ModelState> models() const;
    ProcessCounters counters() const;
    GpuSample gpu() const;
    const ProcessInfo& process() const { return probe_->info(); }
    std::string fault_status() const;

private:
    void attach_new_models(const std::vector<MappedFile>& views);
    void measure(ModelState& m);
    void charge_faults(const std::vector<HardFault>& faults);
    void emit_model(const ModelState& m, const char* type);
    void emit_samples(std::uint64_t fault_delta);
    bool emit_table(ModelState& m);  // true when a keyframe was sent
    void emit_tensor_changes(ModelState& m);
    void emit_tensor_faults(ModelState& m);
    std::uint64_t now_ns() const;

    std::unique_ptr<Probe> probe_;
    std::unique_ptr<FaultTracer> tracer_;
    std::string fault_status_ = "off";
    TelemetryHub* hub_;
    CollectorOptions opts_;
    mutable std::mutex mu_;
    std::map<std::uint64_t, ModelState> models_;  // by view base
    std::vector<SiModelLink> si_links_;
    std::string si_instance_id_;
    ProcessCounters counters_{};
    bool have_counters_ = false;
    GpuSample gpu_;
    bool exited_ = false;
    std::uint64_t ticks_ = 0;
    std::uint64_t table_parts_ = 0;  // xray.model.tensors parts emitted (all models); the ring rule excludes them
    std::map<std::string, std::string> rejected_;  // path -> reason, reported once
};

std::string path_basename(const std::string& p);
std::string path_stem(const std::string& p);

}  // namespace xray
