#include "collector.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>

namespace xray {

namespace {

constexpr std::size_t kMaxLayersPerEvent = 128;  // Observatory attribute array cap

double r4(double v) { return std::round(v * 10000.0) / 10000.0; }

bool ends_with_gguf(const std::string& p) {
    if (p.size() < 5) return false;
    std::string tail = p.substr(p.size() - 5);
    for (auto& c : tail) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return tail == ".gguf";
}

// The key fields of every event about one mapping: `model` and `model_file` name the file,
// `mapping` tells two mappings of the same name apart (consumers key on it).
void set_model_key(Json& a, const ModelState& m) {
    a.set("model", m.label);
    a.set("model_file", m.file);
    a.set("mapping", static_cast<unsigned long long>(m.mapping));
}

std::size_t layer_bucket(int layer_count) {
    if (layer_count <= static_cast<int>(kMaxLayersPerEvent)) return 1;
    return (static_cast<std::size_t>(layer_count) + kMaxLayersPerEvent - 1) / kMaxLayersPerEvent;
}

std::string sanitize_unreadable_reason(std::string reason, const std::string& full_path) {
    if (full_path.empty()) return reason;
    const std::string base = path_basename(full_path);
    std::size_t pos = 0;
    while ((pos = reason.find(full_path, pos)) != std::string::npos) {
        reason.replace(pos, full_path.size(), base);
        pos += base.size();
    }
    const auto slash = full_path.find_last_of("/\\");
    if (slash != std::string::npos && slash > 0) {
        const std::string dir = full_path.substr(0, slash + 1);
        pos = 0;
        while ((pos = reason.find(dir, pos)) != std::string::npos) {
            reason.erase(pos, dir.size());
        }
    }
    return reason;
}

}  // namespace

std::string path_basename(const std::string& p) {
    const auto s = p.find_last_of("/\\");
    return s == std::string::npos ? p : p.substr(s + 1);
}

std::string path_stem(const std::string& p) {
    std::string b = path_basename(p);
    const auto dot = b.rfind('.');
    return dot == std::string::npos || dot == 0 ? b : b.substr(0, dot);
}

Collector::Collector(std::unique_ptr<Probe> probe, TelemetryHub* hub, CollectorOptions opts)
    : probe_(std::move(probe)), hub_(hub), opts_(opts) {
    if (hub_) {
        state_start_ = hub_->window(Stream::main).next;
        hub_->emit("xray.attached", attached_attributes());
    }
}

// The first send and every re-send of xray.attached / xray.fault_tracing are built here,
// so a repeat always carries the same attributes as the original.
Json Collector::attached_attributes() const {
    const auto& pi = probe_->info();
    Json a = Json::object();
    a.set("pid", pi.pid);
    a.set("process_name", pi.name);
    a.set("platform", platform_name());
    a.set("page_size", static_cast<unsigned long long>(pi.page_size));
    a.set("large_page_minimum", static_cast<unsigned long long>(pi.large_page_minimum));
    return a;
}

Json Collector::fault_tracing_attributes() const {
    Json a = Json::object();
    a.set("pid", probe_->info().pid);
    a.set("hard_fault_tracing", fault_status_);
    return a;
}

// Process state rides only in xray.attached and xray.fault_tracing, so they are repeated
// under the tables' ring rule (see emit_table) as if they were a two-part table: once
// half the main ring has gone by since they were last sent, both go out again at the
// start of the tick. xray.model.mapped is never repeated: consumers reset on it, and
// the model facts ride in every table part instead.
void Collector::resend_state_if_due() {
    if (!hub_) return;
    const std::uint64_t next = hub_->window(Stream::main).next;
    const std::uint64_t half = std::max<std::uint64_t>(1, static_cast<std::uint64_t>(hub_->capacity() / 2));
    if (next - state_start_ < half) return;
    state_start_ = next;
    hub_->emit("xray.attached", attached_attributes());
    if (tracing_announced_) hub_->emit("xray.fault_tracing", fault_tracing_attributes());
}

void Collector::set_fault_tracer(std::unique_ptr<FaultTracer> t, const std::string& status) {
    std::lock_guard<std::mutex> l(mu_);
    tracer_ = std::move(t);
    fault_status_ = status;
    // Mappings seen before the tracer existed count faults from now on, on its clock.
    if (tracer_) {
        const std::uint64_t now = tracer_->now_ns();
        for (auto& [base, m] : models_) m.seen_ns = now;
    }
    tracing_announced_ = true;
    if (hub_) hub_->emit("xray.fault_tracing", fault_tracing_attributes());
}

void Collector::set_si_links(std::vector<SiModelLink> links, const std::string& si_instance_id) {
    std::lock_guard<std::mutex> l(mu_);
    si_links_ = std::move(links);
    si_instance_id_ = si_instance_id;
    for (auto& [base, m] : models_) {
        SiModelLink found;
        for (const auto& s : si_links_)
            if (!s.file.empty() && s.file == m.file) found = s;
        const bool changed = found.model != m.si.model || found.model_instance_id != m.si.model_instance_id;
        m.si = found;
        if (changed && !found.model.empty()) emit_model(m, "xray.model.linked");
    }
}

std::string Collector::fault_status() const {
    std::lock_guard<std::mutex> l(mu_);
    return fault_status_;
}

void Collector::emit_model(const ModelState& m, const char* type) {
    if (!hub_) return;
    Json a = Json::object();
    set_model_key(a, m);
    a.set("pid", probe_->info().pid);
    a.set("file_bytes", static_cast<unsigned long long>(m.gguf.file_bytes));
    a.set("view_bytes", static_cast<unsigned long long>(m.view.bytes));
    a.set("view_offset", static_cast<unsigned long long>(m.view.file_offset));
    a.set("architecture", m.gguf.architecture);
    a.set("gguf_name", m.gguf.name);
    a.set("gguf_version", m.gguf.version);
    a.set("tensor_count", static_cast<unsigned long long>(m.gguf.tensors.size()));
    a.set("layer_count", m.gguf.layer_count);
    a.set("data_offset", static_cast<unsigned long long>(m.gguf.data_offset));
    a.set("page_size", static_cast<unsigned long long>(probe_->info().page_size));
    if (!m.si.model.empty()) {
        a.set("si_model", m.si.model);
        a.set("si_instance_id", si_instance_id_);
    }
    hub_->emit(type, std::move(a), Stream::main, m.si.model_instance_id);
}

void Collector::attach_new_models(const std::vector<MappedFile>& views) {
    // Read after `views` was taken, so a view that replaced another at the same base was
    // already in place when this clock value was read: a fault stamped earlier cannot be
    // one of the new view's.
    const std::uint64_t seen_ns = tracer_ ? tracer_->now_ns() : 0;
    std::map<std::uint64_t, bool> seen;
    for (const auto& v : views) {
        if (!ends_with_gguf(v.path) || v.bytes < opts_.min_model_bytes) continue;
        seen[v.base] = true;
        const auto known = models_.find(v.base);
        if (known != models_.end()) {
            if (known->second.view.path == v.path && known->second.view.file_offset == v.file_offset) {
                known->second.view.bytes = v.bytes;
                continue;
            }
            // A different file (or another part of one) at the same address is a new mapping.
            emit_model(known->second, "xray.model.unmapped");
            models_.erase(known);
        }
        GgufError err;
        auto g = probe_->read_mapped_gguf(v.path, err);
        if (!g) {
            if (!rejected_.count(v.path)) {
                const std::string safe_reason = sanitize_unreadable_reason(err.message, v.path);
                rejected_[v.path] = safe_reason;
                if (hub_) {
                    Json a = Json::object();
                    a.set("model_file", path_basename(v.path));
                    a.set("reason", safe_reason);
                    hub_->emit("xray.model.unreadable", std::move(a));
                }
            }
            continue;
        }
        ModelState m;
        m.view = v;
        m.gguf = std::move(*g);
        m.label = path_stem(v.path);
        m.file = path_basename(v.path);
        m.mapping = next_mapping_++;
        m.seen_ns = seen_ns;
        m.tensors.resize(m.gguf.tensors.size());
        m.last_ratio.assign(m.gguf.tensors.size(), 0.0);  // overwritten by the first table before any change scan
        m.fault_reported.assign(m.gguf.tensors.size(), 0);
        for (const auto& s : si_links_)
            if (!s.file.empty() && s.file == m.file) m.si = s;
        emit_model(m, "xray.model.mapped");
        models_.emplace(v.base, std::move(m));
    }
    for (auto it = models_.begin(); it != models_.end();) {
        if (!seen.count(it->first)) {
            emit_model(it->second, "xray.model.unmapped");
            it = models_.erase(it);
        } else {
            ++it;
        }
    }
}

void Collector::measure(ModelState& m) {
    std::uint64_t logical_end = m.gguf.file_bytes;
    if (!m.gguf.tensors.empty()) {
        std::uint64_t tensor_end = 0;
        for (const auto& t : m.gguf.tensors) {
            if (t.file_offset <= m.gguf.file_bytes && t.bytes <= m.gguf.file_bytes - t.file_offset)
                tensor_end = std::max(tensor_end, t.file_offset + t.bytes);
        }
        logical_end = std::min(m.gguf.file_bytes, tensor_end);
    }
    const std::uint64_t file_end = logical_end > m.view.file_offset ? logical_end - m.view.file_offset : 0;
    const std::uint64_t span = std::min(m.view.bytes, file_end);
    if (span == 0 || (opts_.max_measure_bytes > 0 && span > opts_.max_measure_bytes)) return;
    PageMap pm;
    std::string err;
    if (!probe_->query_pages(m.view.base, span, pm, err) || pm.flags.empty()) return;
    const std::uint64_t ps = pm.page_size;
    m.measured = true;
    m.numa_pages.clear();
    m.resident_pages = m.large_pages = m.locked_pages = m.shared_pages = 0;
    m.total_pages = pm.flags.size();
    for (std::size_t i = 0; i < pm.flags.size(); ++i) {
        const auto f = pm.flags[i];
        if (!(f & kResident)) continue;
        ++m.resident_pages;
        ++m.numa_pages[pm.node[i]];
        if (f & kLargePage) ++m.large_pages;
        if (f & kLocked) ++m.locked_pages;
        if (f & kShared) ++m.shared_pages;
    }
    for (std::size_t ti = 0; ti < m.gguf.tensors.size(); ++ti) {
        const auto& t = m.gguf.tensors[ti];
        auto& st = m.tensors[ti];
        st.pages = st.resident = st.large = st.locked = st.shared = 0;
        if (t.bytes == 0 || t.file_offset < m.view.file_offset) continue;
        const std::uint64_t addr = m.view.base + (t.file_offset - m.view.file_offset);
        if (addr < pm.base) continue;
        const std::uint64_t rel_off = addr - pm.base;
        const std::uint64_t first = rel_off / ps;
        if (first >= pm.flags.size()) continue;
        const std::uint64_t max_off = std::numeric_limits<std::uint64_t>::max() - rel_off;
        const std::uint64_t last =
            (t.bytes - 1 > max_off) ? pm.flags.size() - 1
                                    : std::min<std::uint64_t>((rel_off + (t.bytes - 1)) / ps, pm.flags.size() - 1);
        for (std::uint64_t p = first; p <= last && p < pm.flags.size(); ++p) {
            const auto f = pm.flags[static_cast<std::size_t>(p)];
            ++st.pages;
            if (f & kResident) ++st.resident;
            if (f & kLargePage) ++st.large;
            if (f & kLocked) ++st.locked;
            if (f & kShared) ++st.shared;
        }
    }
}

void Collector::charge_faults(const std::vector<HardFault>& faults) {
    for (auto& [base, m] : models_) m.faults_tick = m.fault_bytes_tick = 0;
    for (const auto& f : faults) {
        auto it = models_.upper_bound(f.address);
        if (it == models_.begin()) continue;
        --it;
        auto& m = it->second;
        if (f.address >= m.view.base + m.view.bytes) continue;
        // Delivery can lag: a fault from before this mapping was first seen belongs to an
        // earlier mapping at this address (or to a time X-ray did not watch), not to this one.
        if (f.time_ns < m.seen_ns) {
            ++dropped_unseen_;
            continue;
        }
        ++m.faults_tick;
        m.fault_bytes_tick += f.bytes;
        ++m.faults_total;
        m.fault_bytes_total += f.bytes;
        const std::uint64_t off = f.address - m.view.base + m.view.file_offset;
        const auto& ts = m.gguf.tensors;
        auto ti = std::upper_bound(ts.begin(), ts.end(), off,
                                   [](std::uint64_t o, const GgufTensor& t) { return o < t.file_offset; });
        if (ti == ts.begin()) continue;
        --ti;
        if (off - ti->file_offset >= ti->bytes) continue;
        auto& st = m.tensors[static_cast<std::size_t>(ti - ts.begin())];
        ++st.faults;
        st.fault_bytes += f.bytes;
    }
}

std::uint64_t Collector::now_ns() const { return opts_.clock_ns ? opts_.clock_ns() : mono_ns(); }

// xray.model.tensors: the tensor table with current residency (and, while a fault
// tracer is attached, each tensor's cumulative fault totals) plus the model facts a
// late subscriber would otherwise only find in xray.model.mapped, in chunks. Sent
// after the first measurement of a mapping, again every table_interval_s (0 = no
// timed re-send; a clock that went backwards counts as elapsed), and by the ring rule.
// A keyframe also resets the change baseline. Must run after charge_faults in the
// tick so the rows carry this tick's totals. Returns true when it sent one.
//
// Ring rule: due when next - table_start >= C/2 (C = per-stream ring capacity),
// counting every main event of any kind and any model. Why the ring then always holds
// a complete table of this model: the rule is checked once per tick per model. If a
// check fails, at most C/2 - 1 events have gone by since the table's first part; by
// the next check at most C/2 - 1 + E have, where E is every main event emitted between
// two consecutive checks of this model (one tick's worth: all tables, fault and change
// events, lifecycle and state events). The new table completes P_m (its part count)
// events later, while the old first part is still retained as long as
// C/2 - 1 + E + P_m <= C. So the invariant holds while E + P_m <= C/2 + 1. Other
// models' tables bring a re-key forward at most once per C/2 events, so there is no
// per-tick cascade unless one tick alone exceeds the bound. Outside the bound a replay
// may hold only an incomplete table: the consumer gets "unknown", never a wrong value.
bool Collector::emit_table(ModelState& m) {
    const std::size_t n = m.gguf.tensors.size();
    if (!hub_ || !m.measured || n == 0) return false;
    const std::uint64_t now = now_ns();
    const std::uint64_t main_next = hub_->window(Stream::main).next;
    if (m.table_seq > 0) {
        bool due = false;
        if (opts_.table_interval_s > 0) {
            // Kept explicitly: unsigned wrap of now - table_sent_ns is about 1.8e19 ns, which
            // is not "due" for an interval above that (the option has no upper bound).
            if (now < m.table_sent_ns) due = true;
            else if (static_cast<double>(now - m.table_sent_ns) >= opts_.table_interval_s * 1e9) due = true;
        }
        const std::uint64_t half = std::max<std::uint64_t>(1, static_cast<std::uint64_t>(hub_->capacity() / 2));
        if (!due && main_next - m.table_start >= half) due = true;
        if (!due) return false;
    }
    ++m.table_seq;
    m.table_sent_ns = now;
    m.table_start = main_next;  // nothing is emitted between this read and the first part
    const bool traced = tracer_ != nullptr;  // absent fields mean "not traced", not 0
    const std::size_t per = std::max<std::size_t>(1, opts_.max_table_tensors_per_event);
    const std::size_t parts = (n + per - 1) / per;
    for (std::size_t part = 0; part < parts; ++part) {
        const std::size_t first = part * per;
        const std::size_t last = std::min(n, first + per);
        Json arr = Json::array();
        for (std::size_t i = first; i < last; ++i) {
            const auto& t = m.gguf.tensors[i];
            const auto& st = m.tensors[i];
            Json tj = Json::object();
            tj.set("tensor", t.name);
            tj.set("layer", t.layer);
            tj.set("group", t.group);
            tj.set("type", ggml_type_name(t.ggml_type));
            tj.set("bytes", static_cast<unsigned long long>(t.bytes));
            const double reported = r4(st.ratio());
            tj.set("resident_ratio", reported);
            m.last_ratio[i] = reported;  // the consumer now holds this value: later changes are relative to it
            if (traced) {  // live counters, not fault_reported: the row is the consumer's base
                tj.set("hard_faults_total", static_cast<unsigned long long>(st.faults));
                tj.set("hard_fault_bytes_total", static_cast<unsigned long long>(st.fault_bytes));
            }
            arr.push(std::move(tj));
        }
        Json a = Json::object();
        set_model_key(a, m);
        a.set("table_seq", static_cast<unsigned long long>(m.table_seq));
        a.set("part", static_cast<unsigned long long>(part));
        a.set("parts", static_cast<unsigned long long>(parts));
        a.set("tensor_count", static_cast<unsigned long long>(n));
        a.set("architecture", m.gguf.architecture);
        a.set("layer_count", m.gguf.layer_count);
        a.set("file_bytes", static_cast<unsigned long long>(m.gguf.file_bytes));
        if (!m.si.model.empty()) a.set("si_model", m.si.model);
        a.set("tensors", std::move(arr));
        hub_->emit("xray.model.tensors", std::move(a), Stream::main, m.si.model_instance_id);
    }
    return true;
}

// xray.tensors.changed: tensors whose residency moved since their last report.
// The scan resumes after the last tensor reported, so late tensors are not starved.
void Collector::emit_tensor_changes(ModelState& m) {
    const std::size_t n = m.tensors.size();
    // Before the first successful measurement no table has been sent, so there is no
    // value the consumer holds to report changes against; once measured, the first
    // table (same tick, before this) has set every last_ratio.
    if (!hub_ || n == 0 || !m.measured) return;
    const std::size_t cap = std::max<std::size_t>(1, opts_.max_changed_per_event);
    const std::size_t max_events = std::max<std::size_t>(1, opts_.max_changed_events_per_tick);
    std::vector<Json> batches;
    Json cur = Json::array();
    std::size_t next_start = m.change_cursor % n;
    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t i = (m.change_cursor + k) % n;
        const double now = m.tensors[i].ratio();
        if (std::fabs(now - m.last_ratio[i]) < opts_.change_threshold) continue;
        if (cur.items().size() >= cap) {
            batches.push_back(std::move(cur));
            cur = Json::array();
        }
        if (batches.size() >= max_events) {  // the rest report next tick
            next_start = i;
            break;
        }
        Json c = Json::object();
        c.set("tensor", m.gguf.tensors[i].name);
        c.set("from", r4(m.last_ratio[i]));
        c.set("to", r4(now));
        cur.push(std::move(c));
        m.last_ratio[i] = now;  // only advanced when actually reported
        next_start = (i + 1) % n;
    }
    m.change_cursor = next_start;
    if (!cur.items().empty()) batches.push_back(std::move(cur));
    for (auto& changes : batches) {
        Json c = Json::object();
        set_model_key(c, m);
        c.set("changes", std::move(changes));
        hub_->emit("xray.tensors.changed", std::move(c), Stream::main, m.si.model_instance_id);
    }
}

// xray.faults.tensors (main stream): per-tensor cumulative fault totals, only for
// tensors whose total rose since their last report, so hard_faults (faults since
// that report) is always >= 1. Nothing is ever re-sent: a late subscriber takes
// totals from the table rows. At most max_fault_tensors_per_event entries per event
// and max_fault_events_per_tick events per tick; the scan resumes after the last
// tensor reported. Runs after charge_faults and before emit_table in a tick.
void Collector::emit_tensor_faults(ModelState& m) {
    const std::size_t n = m.tensors.size();
    if (!hub_ || n == 0) return;
    const std::size_t cap = std::max<std::size_t>(1, opts_.max_fault_tensors_per_event);
    const std::size_t max_events = std::max<std::size_t>(1, opts_.max_fault_events_per_tick);
    std::vector<Json> batches;
    Json cur = Json::array();
    std::size_t next_start = m.fault_cursor % n;
    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t i = (m.fault_cursor + k) % n;
        const auto& st = m.tensors[i];
        if (st.faults <= m.fault_reported[i]) continue;
        if (cur.items().size() >= cap) {
            batches.push_back(std::move(cur));
            cur = Json::array();
        }
        if (batches.size() >= max_events) {  // the rest report next tick
            next_start = i;
            break;
        }
        Json tj = Json::object();
        tj.set("tensor", m.gguf.tensors[i].name);
        tj.set("hard_faults", static_cast<unsigned long long>(st.faults - m.fault_reported[i]));
        tj.set("hard_faults_total", static_cast<unsigned long long>(st.faults));
        tj.set("hard_fault_bytes_total", static_cast<unsigned long long>(st.fault_bytes));
        cur.push(std::move(tj));
        m.fault_reported[i] = st.faults;
        next_start = (i + 1) % n;
    }
    m.fault_cursor = next_start;
    if (!cur.items().empty()) batches.push_back(std::move(cur));
    for (auto& entries : batches) {
        Json a = Json::object();
        set_model_key(a, m);
        a.set("tensors", std::move(entries));
        hub_->emit("xray.faults.tensors", std::move(a), Stream::main, m.si.model_instance_id);
    }
}

void Collector::emit_samples(std::uint64_t fault_delta) {
    if (!hub_) return;
    const std::uint64_t ps = probe_->info().page_size;
    for (auto& [base, m] : models_) {
        const std::size_t bucket = layer_bucket(m.gguf.layer_count);
        const std::size_t nslots = m.gguf.layer_count > 0 ? (static_cast<std::size_t>(m.gguf.layer_count) + bucket - 1) / bucket : 0;
        std::vector<std::uint64_t> lp(nslots, 0), lr(nslots, 0), lf(nslots, 0);
        std::map<std::string, std::pair<std::uint64_t, std::uint64_t>> groups;  // pages, resident
        std::map<std::string, std::uint64_t> gfaults;
        for (std::size_t i = 0; i < m.tensors.size(); ++i) {
            const auto& t = m.gguf.tensors[i];
            const auto& st = m.tensors[i];
            auto& g = groups[t.group];
            g.first += st.pages;
            g.second += st.resident;
            gfaults[t.group] += st.faults;
            if (t.layer >= 0) {
                const std::size_t slot = static_cast<std::size_t>(t.layer) / bucket;
                if (slot < nslots) {
                    lp[slot] += st.pages;
                    lr[slot] += st.resident;
                    lf[slot] += st.faults;
                }
            }
        }
        Json a = Json::object();
        set_model_key(a, m);
        a.set("total_bytes", static_cast<unsigned long long>(m.total_pages * ps));
        a.set("resident_bytes", static_cast<unsigned long long>(m.resident_pages * ps));
        a.set("resident_ratio", r4(m.total_pages ? static_cast<double>(m.resident_pages) / m.total_pages : 0));
        a.set("large_page_bytes", static_cast<unsigned long long>(m.large_pages * ps));
        a.set("locked_bytes", static_cast<unsigned long long>(m.locked_pages * ps));
        a.set("shared_bytes", static_cast<unsigned long long>(m.shared_pages * ps));
        Json numa = Json::array();
        for (const auto& [node, pages] : m.numa_pages) {
            if (numa.items().size() >= 16) break;
            Json n = Json::object();
            n.set("node", node);
            n.set("bytes", static_cast<unsigned long long>(pages * ps));
            numa.push(std::move(n));
        }
        a.set("numa", std::move(numa));
        Json g = Json::object();
        for (const auto& [name, pr] : groups)
            g.set(name, r4(pr.first ? static_cast<double>(pr.second) / pr.first : 0));
        a.set("groups", std::move(g));
        a.set("layer_count", m.gguf.layer_count);
        a.set("layer_bucket", static_cast<unsigned long long>(bucket));
        Json layers = Json::array();
        for (std::size_t i = 0; i < nslots; ++i) layers.push(r4(lp[i] ? static_cast<double>(lr[i]) / lp[i] : 0));
        a.set("layers", std::move(layers));
        hub_->emit("xray.residency.sample", std::move(a), Stream::samples, m.si.model_instance_id);

        if (tracer_) {
            Json f = Json::object();
            set_model_key(f, m);
            f.set("hard_faults", static_cast<unsigned long long>(m.faults_tick));
            f.set("hard_fault_bytes", static_cast<unsigned long long>(m.fault_bytes_tick));
            f.set("hard_faults_total", static_cast<unsigned long long>(m.faults_total));
            f.set("hard_fault_bytes_total", static_cast<unsigned long long>(m.fault_bytes_total));
            f.set("layer_bucket", static_cast<unsigned long long>(bucket));
            Json lfj = Json::array();
            for (auto v : lf) lfj.push(static_cast<unsigned long long>(v));
            f.set("layers_total", std::move(lfj));
            Json gf = Json::object();
            for (const auto& [name, v] : gfaults) gf.set(name, static_cast<unsigned long long>(v));
            f.set("groups_total", std::move(gf));
            f.set("tracer_dropped", static_cast<unsigned long long>(tracer_->dropped()));
            f.set("dropped_before_seen", static_cast<unsigned long long>(dropped_unseen_));
            hub_->emit("xray.faults.sample", std::move(f), Stream::samples, m.si.model_instance_id);

            // Main-stream fault deltas first, in keyframe ticks too: a table that follows
            // carries the same totals, so the consumer's max() agrees either way.
            emit_tensor_faults(m);
        }

        // Order per model: fault deltas, then the table if due, then (only without a
        // table) changes. A keyframe carries every current ratio and resets the change
        // baseline, so that model sends no changes this tick.
        if (!emit_table(m)) emit_tensor_changes(m);
    }

    if (have_counters_) {
        Json p = Json::object();
        p.set("pid", probe_->info().pid);
        p.set("page_faults", static_cast<unsigned long long>(fault_delta));
        p.set("page_faults_total", static_cast<unsigned long long>(counters_.page_faults));
        p.set("working_set_bytes", static_cast<unsigned long long>(counters_.working_set));
        p.set("peak_working_set_bytes", static_cast<unsigned long long>(counters_.peak_working_set));
        p.set("private_bytes", static_cast<unsigned long long>(counters_.private_bytes));
        p.set("pagefile_bytes", static_cast<unsigned long long>(counters_.pagefile_bytes));
        hub_->emit("xray.process.sample", std::move(p), Stream::samples);
    }
    if (gpu_.available) {
        Json gj = Json::object();
        gj.set("pid", probe_->info().pid);
        Json ad = Json::array();
        for (const auto& a : gpu_.adapters) {
            if (ad.items().size() >= 16) break;
            Json j = Json::object();
            j.set("luid", a.luid);
            j.set("name", a.name);
            j.set("dedicated_total_bytes", static_cast<unsigned long long>(a.dedicated_total));
            j.set("process_dedicated_bytes", static_cast<unsigned long long>(a.process_dedicated));
            j.set("process_shared_bytes", static_cast<unsigned long long>(a.process_shared));
            ad.push(std::move(j));
        }
        gj.set("adapters", std::move(ad));
        Json en = Json::array();
        for (const auto& e : gpu_.engines) {
            if (en.items().size() >= 32) break;
            Json j = Json::object();
            j.set("luid", e.adapter);
            j.set("engine", e.engine);
            j.set("utilization", r4(e.utilization));
            en.push(std::move(j));
        }
        gj.set("engines", std::move(en));
        hub_->emit("xray.gpu.sample", std::move(gj), Stream::samples);
    }
}

bool Collector::tick() {
    std::lock_guard<std::mutex> l(mu_);
    if (exited_) return false;
    if (!probe_->alive()) {
        exited_ = true;
        if (hub_) {
            Json a = Json::object();
            a.set("pid", probe_->info().pid);
            hub_->emit("xray.process.exited", std::move(a));
        }
        return false;
    }
    ++ticks_;
    resend_state_if_due();  // before any model's events of this tick
    // Faults drained now were delivered since the previous tick; most happened in that
    // interval, but delivery can lag (ETW flushes about once a second). Charge them against
    // the models known before this tick re-reads the views, so a view that went away (or
    // was replaced at the same address) still takes its own faults delivered in time. A
    // fault counts for a mapping only if it is stamped at or after the mapping's seen_ns, so
    // a late fault of a replaced view is dropped rather than charged to its successor, and a
    // model first seen in this tick gets nothing from before it was seen. charge_faults also
    // resets every model's per-tick counts, so a newly attached model's xray.faults.sample
    // shows 0 for this tick.
    if (tracer_) {
        charge_faults(tracer_->drain());
        if (!tracer_->alive()) {
            const std::string r = tracer_->failure_reason();
            fault_status_ = "unavailable: " + (r.empty() ? std::string("tracer stopped") : r);
            tracer_.reset();
            tracing_announced_ = true;
            if (hub_) hub_->emit("xray.fault_tracing", fault_tracing_attributes());
        }
    }
    attach_new_models(probe_->mapped_files());
    for (auto& [base, m] : models_) measure(m);
    ProcessCounters c;
    std::uint64_t delta = 0;
    if (probe_->counters(c)) {
        delta = have_counters_ && c.page_faults >= counters_.page_faults ? c.page_faults - counters_.page_faults : 0;
        counters_ = c;
        have_counters_ = true;
    }
    gpu_ = probe_->gpu();
    emit_samples(delta);
    return true;
}

std::vector<ModelState> Collector::models() const {
    std::lock_guard<std::mutex> l(mu_);
    std::vector<ModelState> out;
    for (const auto& [b, m] : models_) out.push_back(m);
    return out;
}

ProcessCounters Collector::counters() const {
    std::lock_guard<std::mutex> l(mu_);
    return counters_;
}

GpuSample Collector::gpu() const {
    std::lock_guard<std::mutex> l(mu_);
    return gpu_;
}

Json Collector::health() const {
    std::lock_guard<std::mutex> l(mu_);
    Json h = Json::object();
    h.set("status", exited_ ? "target_exited" : "ready");
    h.set("schema", "sonder.xray.health/1");
    h.set("platform", platform_name());
    Json t = Json::object();
    t.set("pid", probe_->info().pid);
    t.set("name", probe_->info().name);
    h.set("target", t);
    h.set("hard_fault_tracing", fault_status_);
    h.set("si_linked", !si_instance_id_.empty());
    Json ms = Json::array();
    for (const auto& [b, m] : models_) {
        Json j = Json::object();
        j.set("model", m.label);
        j.set("model_file", m.file);
        j.set("si_model", m.si.model.empty() ? Json() : Json(m.si.model));
        j.set("resident_ratio", r4(m.total_pages ? static_cast<double>(m.resident_pages) / m.total_pages : 0));
        ms.push(std::move(j));
    }
    h.set("models", ms);
    h.set("ticks", static_cast<unsigned long long>(ticks_));
    return h;
}

Json Collector::models_json() const {
    std::lock_guard<std::mutex> l(mu_);
    Json out = Json::object();
    out.set("schema", "sonder.xray.models/1");
    out.set("page_size", static_cast<unsigned long long>(probe_->info().page_size));
    Json arr = Json::array();
    for (const auto& [b, m] : models_) {
        Json j = Json::object();
        j.set("model", m.label);
        j.set("model_file", m.file);
        j.set("architecture", m.gguf.architecture);
        j.set("layer_count", m.gguf.layer_count);
        j.set("file_bytes", static_cast<unsigned long long>(m.gguf.file_bytes));
        Json ts = Json::array();
        for (std::size_t i = 0; i < m.tensors.size(); ++i) {
            const auto& t = m.gguf.tensors[i];
            const auto& st = m.tensors[i];
            Json tj = Json::object();
            tj.set("name", t.name);
            tj.set("layer", t.layer);
            tj.set("group", t.group);
            tj.set("type", ggml_type_name(t.ggml_type));
            tj.set("offset", static_cast<unsigned long long>(t.file_offset));
            tj.set("bytes", static_cast<unsigned long long>(t.bytes));
            tj.set("resident_ratio", r4(st.ratio()));
            tj.set("large_page_ratio", r4(st.pages ? static_cast<double>(st.large) / st.pages : 0));
            tj.set("locked_ratio", r4(st.pages ? static_cast<double>(st.locked) / st.pages : 0));
            tj.set("hard_faults", static_cast<unsigned long long>(st.faults));
            tj.set("hard_fault_bytes", static_cast<unsigned long long>(st.fault_bytes));
            ts.push(std::move(tj));
        }
        j.set("tensors", std::move(ts));
        arr.push(std::move(j));
    }
    out.set("models", std::move(arr));
    return out;
}

}  // namespace xray
