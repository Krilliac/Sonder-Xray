#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <new>
#include <optional>
#include <set>

#include "check.hpp"
#include "collector.hpp"
#include "console.hpp"
#include "gguf_writer.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winioctl.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

using namespace xray;

namespace {

constexpr std::uint64_t kMiB = 1 << 20;

std::vector<testgguf::T> three_layers() {
    // 1 MiB per tensor (F32 256x1024), 64 KiB aligned, so fault-around on one
    // tensor does not reach the far ones.
    return {
        {"blk.0.attn_q.weight", {256, 1024}, 0, kMiB},
        {"blk.1.ffn_up.weight", {256, 1024}, 0, kMiB},
        {"blk.2.ffn_down.weight", {256, 1024}, 0, kMiB},
    };
}

std::uint32_t self_pid() {
#if defined(_WIN32)
    return GetCurrentProcessId();
#else
    return static_cast<std::uint32_t>(getpid());
#endif
}

// Maps a file read-only like llama.cpp does.
struct Mapping {
    const unsigned char* p = nullptr;
    std::size_t n = 0;
#if defined(_WIN32)
    HANDLE file = INVALID_HANDLE_VALUE, map = nullptr;
#endif
    bool open(const std::string& path) {
#if defined(_WIN32)
        file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER sz;
        GetFileSizeEx(file, &sz);
        n = static_cast<std::size_t>(sz.QuadPart);
        map = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!map) return false;
        p = static_cast<const unsigned char*>(MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0));
        return p != nullptr;
#else
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        n = static_cast<std::size_t>(lseek(fd, 0, SEEK_END));
        void* m = mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) return false;
        p = static_cast<const unsigned char*>(m);
        return true;
#endif
    }
    ~Mapping() {
#if defined(_WIN32)
        if (p) UnmapViewOfFile(p);
        if (map) CloseHandle(map);
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
#else
        if (p) munmap(const_cast<unsigned char*>(p), n);
#endif
    }
};

// A probe with a fixed mapping and scripted residency, for logic tests.
class FakeProbe final : public Probe {
public:
    ProcessInfo pi;
    std::vector<MappedFile> views;
    std::vector<std::uint8_t> flags;  // per page of views[0] (and of any view without view_flags)
    std::map<std::uint64_t, std::vector<std::uint8_t>> view_flags;  // per page, by view base
    bool live = true;
    std::uint64_t faults = 0;
    bool fail_query = false;  // make query_pages fail
    std::uint64_t last_query_bytes = 0;
    std::uint64_t fail_query_above = 0;
    FakeProbe() {
        pi.pid = 4242;
        pi.name = "fake.exe";
        pi.page_size = 4096;
    }
    const ProcessInfo& info() const override { return pi; }
    bool alive() override { return live; }
    std::vector<MappedFile> mapped_files() override { return views; }
    bool query_pages(std::uint64_t base, std::uint64_t bytes, PageMap& pm, std::string& err) override {
        last_query_bytes = bytes;
        if (fail_query || (fail_query_above && bytes > fail_query_above)) {
            err = "scripted page query failure";
            return false;
        }
        pm.base = base;
        pm.page_size = 4096;
        pm.flags.assign((bytes + 4095) / 4096, 0);
        pm.node.assign(pm.flags.size(), 0);
        const auto own = view_flags.find(base);
        const std::vector<std::uint8_t>& src = own != view_flags.end() ? own->second : flags;
        for (std::size_t i = 0; i < pm.flags.size() && i < src.size(); ++i) pm.flags[i] = src[i];
        return true;
    }
    bool counters(ProcessCounters& c) override {
        c.page_faults = faults;
        c.working_set = 123 * kMiB;
        return true;
    }
    GpuSample gpu() override { return {}; }
};

// A tracer with a settable clock. queue() stamps a fault and can hold it back so that a
// later drain() returns it (late delivery, as when the ETW session has not flushed yet).
class FakeTracer final : public FaultTracer {
public:
    std::uint64_t clock = 1000000000ull;  // now_ns(); Rig::tick() moves it 1 ms forward per tick
    std::vector<HardFault> next;          // returned by the next drain()
    struct Held {
        std::size_t drains;  // further drain() calls that do not return it yet
        HardFault fault;
    };
    std::vector<Held> held;
    // A fault stamped time_ns, returned by the next drain() (later = 0) or by the drain() after
    // `later` further ones.
    void queue(std::uint64_t address, std::uint32_t bytes, std::uint64_t time_ns, std::size_t later = 0) {
        if (later == 0) next.push_back({address, bytes, time_ns});
        else held.push_back({later, {address, bytes, time_ns}});
    }
    std::vector<HardFault> drain() override {
        std::vector<HardFault> o;
        std::vector<Held> keep;
        for (auto& h : held) {  // held-back faults are older, so they come first
            if (h.drains == 0) {
                o.push_back(h.fault);
            } else {
                --h.drains;
                keep.push_back(h);
            }
        }
        held.swap(keep);
        o.insert(o.end(), next.begin(), next.end());
        next.clear();
        return o;
    }
    std::uint64_t dropped() const override { return 0; }
    std::uint64_t now_ns() const override { return clock; }
    bool live = true;
    std::string reason;
    bool alive() const override { return live; }
    std::string failure_reason() const override { return reason; }
};

std::vector<Json> drain_events(TelemetryHub& hub, Cursor& c) {
    std::vector<Json> out;
    for (const auto& e : hub.next(c, 0).events) out.push_back(*Json::parse(e.line));
    return out;
}

const Json* find(const std::vector<Json>& evs, const std::string& type) {
    for (const auto& e : evs)
        if (e.get("event_type")->str() == type) return &e;
    return nullptr;
}

}  // namespace

TEST("collector: live residency of a real file mapping in this process") {
    const std::string path = "xray_collector_live.gguf";
    const auto data = testgguf::build(three_layers(), 65536);
    REQUIRE(testgguf::write(path, data));
    {
        Mapping map;
        REQUIRE(map.open(path));
        std::string err;
        auto probe = open_probe(self_pid(), err);
        REQUIRE(probe != nullptr);

        // The mapping is visible as a .gguf view.
        bool found = false;
        for (const auto& v : probe->mapped_files())
            if (v.base == reinterpret_cast<std::uint64_t>(map.p) && v.path.find("xray_collector_live.gguf") != std::string::npos)
                found = true;
        CHECK(found);

        GgufError gerr;
        auto g = parse_gguf(data.data(), data.size(), data.size(), gerr);
        REQUIRE(g.has_value());
        // Touch every page of layer 0 only.
        volatile unsigned sum = 0;
        const auto& t0 = g->tensors[0];
        for (std::uint64_t o = t0.file_offset; o < t0.file_offset + t0.bytes; o += 4096) sum += map.p[o];
        (void)sum;

        TelemetryHub hub(make_identity("test"), 256);
        Cursor cur = hub.subscribe("", false);
        CollectorOptions opts;
        opts.min_model_bytes = 0;
        Collector c(std::move(probe), &hub, opts);
        REQUIRE(c.tick());
        const auto models = c.models();
        REQUIRE(models.size() == 1);
        const auto& m = models[0];
        CHECK_EQ(m.gguf.layer_count, 3);
        CHECK(m.tensors[0].ratio() > 0.99);
        CHECK(m.tensors[2].ratio() < 0.2);
        auto evs = drain_events(hub, cur);
        CHECK(find(evs, "xray.attached") != nullptr);
        const Json* mapped = find(evs, "xray.model.mapped");
        REQUIRE(mapped);
        CHECK_EQ(mapped->get("attributes")->get("model_file")->str(), std::string("xray_collector_live.gguf"));
        const Json* res = find(evs, "xray.residency.sample");
        REQUIRE(res);
        const Json* layers = res->get("attributes")->get("layers");
        REQUIRE(layers && layers->items().size() == 3);
        CHECK(layers->items()[0].as_double() > 0.99);
        CHECK(layers->items()[2].as_double() < 0.2);
        CHECK(find(evs, "xray.process.sample") != nullptr);
    }
    std::remove(path.c_str());
}

TEST("collector: change events, fault charging, unmap and exit") {
    const std::string path = "xray_collector_fake.gguf";
    const auto data = testgguf::build(three_layers(), 65536);
    REQUIRE(testgguf::write(path, data));
    GgufError gerr;
    auto g = parse_gguf(data.data(), data.size(), data.size(), gerr);
    REQUIRE(g.has_value());

    auto fake = std::make_unique<FakeProbe>();
    FakeProbe* fp = fake.get();
    const std::uint64_t base = 0x7f0000000000ull;
    fp->views.push_back({path, base, data.size(), 0});
    fp->flags.assign((data.size() + 4095) / 4096, 0);

    TelemetryHub hub(make_identity("test"), 1024);
    Cursor cur = hub.subscribe("", false);
    CollectorOptions opts;
    opts.min_model_bytes = 0;
    Collector c(std::move(fake), &hub, opts);
    auto tracer = std::make_unique<FakeTracer>();
    FakeTracer* ft = tracer.get();
    c.set_fault_tracer(std::move(tracer), "on");
    c.set_si_links({{path, "qwen-coder", "mi-77"}}, "tel-1");
    REQUIRE(c.tick());
    auto evs = drain_events(hub, cur);
    const Json* mapped = find(evs, "xray.model.mapped");
    REQUIRE(mapped);
    CHECK_EQ(mapped->get("model_instance_id")->str(), std::string("mi-77"));
    CHECK_EQ(mapped->get("attributes")->get("si_model")->str(), std::string("qwen-coder"));
    CHECK(find(evs, "xray.tensors.changed") == nullptr);  // first tick is the baseline

    // Layer 1 becomes resident; two hard faults land in it, one outside any model.
    const auto& t1 = g->tensors[1];
    for (std::uint64_t o = t1.file_offset; o < t1.file_offset + t1.bytes; o += 4096) fp->flags[o / 4096] = kResident;
    ft->queue(base + t1.file_offset + 10, 32768, ft->clock);
    ft->queue(base + t1.file_offset + 70000, 4096, ft->clock);
    ft->queue(0x1000, 4096, ft->clock);
    fp->faults = 500;
    REQUIRE(c.tick());
    evs = drain_events(hub, cur);
    const Json* changed = find(evs, "xray.tensors.changed");
    REQUIRE(changed);
    const auto& ch = changed->get("attributes")->get("changes")->items();
    REQUIRE(ch.size() == 1);
    CHECK_EQ(ch[0].get("tensor")->str(), std::string("blk.1.ffn_up.weight"));
    CHECK(ch[0].get("to")->as_double() > 0.99);
    const Json* faults = find(evs, "xray.faults.sample");
    REQUIRE(faults);
    CHECK_EQ(faults->get("attributes")->get("hard_faults")->as_int(), 2);
    CHECK_EQ(faults->get("attributes")->get("hard_fault_bytes")->as_int(), 36864);
    CHECK_EQ(faults->get("attributes")->get("layers_total")->items()[1].as_int(), 2);
    CHECK_EQ(faults->get("attributes")->get("groups_total")->get("ffn")->as_int(), 2);
    const Json* proc = find(evs, "xray.process.sample");
    REQUIRE(proc);
    CHECK_EQ(proc->get("attributes")->get("page_faults")->as_int(), 500);

    auto models_json = c.models_json();
    const auto& ts = models_json.get("models")->items()[0].get("tensors")->items();
    CHECK_EQ(ts[1].get("hard_faults")->as_int(), 2);

    fp->views.clear();
    REQUIRE(c.tick());
    evs = drain_events(hub, cur);
    CHECK(find(evs, "xray.model.unmapped") != nullptr);

    fp->live = false;
    CHECK(!c.tick());
    evs = drain_events(hub, cur);
    CHECK(find(evs, "xray.process.exited") != nullptr);
    std::remove(path.c_str());
}

TEST("collector: unreadable .gguf views are reported once") {
    const std::string path = "xray_not_a_model.gguf";
    REQUIRE(testgguf::write(path, std::vector<unsigned char>(8192, 0x11)));
    auto fake = std::make_unique<FakeProbe>();
    fake->views.push_back({path, 0x10000, 8192, 0});
    TelemetryHub hub(make_identity("test"), 64);
    Cursor cur = hub.subscribe("", false);
    CollectorOptions opts;
    opts.min_model_bytes = 0;
    Collector c(std::move(fake), &hub, opts);
    c.tick();
    c.tick();
    int n = 0;
    for (const auto& e : drain_events(hub, cur))
        if (e.get("event_type")->str() == "xray.model.unreadable") ++n;
    CHECK_EQ(n, 1);
    std::remove(path.c_str());
}

#include "si_link.hpp"

TEST("si link: health process.pid, models[].file and the id fallback") {
    auto h = Json::parse(R"({"instance_id":"tel-1","process":{"pid":321},"models":[
        {"id":"qwen-coder","file":"Qwen.gguf","model_instance_id":"mi-9"},
        {"id":"D:/m/llama-3.gguf","model_instance_id":null},
        {"id":"mock:tiny","file":null}]})");
    REQUIRE(h.has_value());
    SiInfo info;
    apply_health(*h, info);
    CHECK_EQ(info.pid, 321u);
    CHECK_EQ(info.instance_id, std::string("tel-1"));
    REQUIRE(info.models.size() == 2);
    CHECK_EQ(info.models[0].file, std::string("Qwen.gguf"));
    CHECK_EQ(info.models[0].model_instance_id, std::string("mi-9"));
    CHECK_EQ(info.models[1].file, std::string("llama-3.gguf"));
    CHECK_EQ(info.models[1].model, std::string("D:/m/llama-3.gguf"));
}

// ---- Per-tensor X-ray events (0.2.0) -------------------------------------

namespace {

constexpr std::uint64_t kViewBase = 0x7f0000000000ull;
constexpr std::uint64_t kViewBaseB = 0x7f0100000000ull;  // the second model's view (h1)

// One page (4096 bytes, F32 x 1024) per tensor, so residency is 0 or 1 per tensor.
// `tag` goes into every name so that two files can have different tensor names.
std::vector<testgguf::T> page_tensors(std::size_t n, const std::string& tag = "") {
    std::vector<testgguf::T> ts;
    for (std::size_t i = 0; i < n; ++i)
        ts.push_back({"blk." + std::to_string(i / 2) + (i % 2 ? ".ffn_up" : ".attn_q") + tag + ".weight", {1024}, 0, 4096});
    return ts;
}

// A page_tensors GGUF file on disk, removed again on destruction.
struct TestFile {
    std::string path;
    std::vector<unsigned char> data;
    GgufModel model;
    TestFile(const std::string& p, std::size_t n, const std::string& tag) : path(p) {
        data = testgguf::build(page_tensors(n, tag), 4096);
        if (!testgguf::write(path, data)) throw check::Abort("cannot write test gguf");
        GgufError err;
        auto g = parse_gguf(data.data(), data.size(), data.size(), err);
        if (!g) throw check::Abort("cannot parse test gguf");
        model = std::move(*g);
    }
    TestFile(const TestFile&) = delete;
    TestFile& operator=(const TestFile&) = delete;
    ~TestFile() { std::remove(path.c_str()); }
};

// A collector over a fake probe with a scripted clock. Not movable: the clock
// lambda captures `this`.
struct Rig {
    std::string path;
    std::vector<unsigned char> data;
    GgufModel model;
    FakeProbe* fp = nullptr;
    FakeTracer* ft = nullptr;
    std::uint64_t now = 1000000000ull;  // injected monotonic clock, ns
    TelemetryHub hub;
    Cursor cur;
    std::unique_ptr<Collector> c;
    std::unique_ptr<TestFile> b;  // optional second model at kViewBaseB (add_second)

    Rig(const std::string& p, std::size_t n, CollectorOptions opts, bool tracer, std::size_t hub_capacity = 8192)
        : path(p), hub(make_identity("test"), hub_capacity), cur(hub.subscribe("", false)) {
        data = testgguf::build(page_tensors(n), 4096);
        if (!testgguf::write(path, data)) throw check::Abort("cannot write test gguf");
        GgufError err;
        auto g = parse_gguf(data.data(), data.size(), data.size(), err);
        if (!g) throw check::Abort("cannot parse test gguf");
        model = std::move(*g);
        auto fake = std::make_unique<FakeProbe>();
        fp = fake.get();
        fp->views.push_back({path, kViewBase, data.size(), 0});
        fp->flags.assign((data.size() + 4095) / 4096, 0);
        opts.min_model_bytes = 0;
        opts.clock_ns = [this]() { return now; };
        c = std::make_unique<Collector>(std::move(fake), &hub, opts);
        if (tracer) {
            auto t = std::make_unique<FakeTracer>();
            ft = t.get();
            c->set_fault_tracer(std::move(t), "on");
        }
    }
    Rig(const Rig&) = delete;
    Rig& operator=(const Rig&) = delete;
    ~Rig() { std::remove(path.c_str()); }

    void set_resident(std::size_t i, bool on) {
        const std::size_t page = static_cast<std::size_t>(model.tensors[i].file_offset / 4096);
        if (on) fp->flags[page] = kResident;
        else fp->flags[page] = 0;
    }
    // A fault on tensor i of the first model, stamped now on the tracer clock, delivered by
    // the drain() after `later` further ones (0 = the next tick).
    void fault(std::size_t i, std::uint32_t bytes, std::size_t later = 0) {
        ft->queue(kViewBase + model.tensors[i].file_offset + 10, bytes, ft->clock, later);
    }

    // h1: a second model (its own file, view and page flags) mapped from the next tick on.
    // `tag` goes into its tensor names ("" gives the same names as the first model).
    void add_second(const std::string& p, std::size_t n, const std::string& tag = "_b") {
        b = std::make_unique<TestFile>(p, n, tag);
        fp->view_flags[kViewBaseB].assign((b->data.size() + 4095) / 4096, 0);
        map_second();
    }
    void map_second() { fp->views.push_back({b->path, kViewBaseB, b->data.size(), 0}); }
    void unmap_second() {
        for (auto it = fp->views.begin(); it != fp->views.end(); ++it)
            if (it->base == kViewBaseB) {
                fp->views.erase(it);
                return;
            }
    }
    void set_resident_b(std::size_t i, bool on) {
        const std::size_t page = static_cast<std::size_t>(b->model.tensors[i].file_offset / 4096);
        fp->view_flags[kViewBaseB][page] = static_cast<std::uint8_t>(on ? kResident : 0);
    }
    void fault_b(std::size_t i, std::uint32_t bytes, std::size_t later = 0) {
        ft->queue(kViewBaseB + b->model.tensors[i].file_offset + 10, bytes, ft->clock, later);
    }
    void advance_s(std::uint64_t s) { now += s * 1000000000ull; }
    std::vector<Json> tick() {
        if (ft) ft->clock += 1000000;  // real time passes between ticks; faults queued since are stamped earlier
        if (!c->tick()) throw check::Abort("collector tick failed");
        return drain_events(hub, cur);
    }
    std::size_t index_of(const std::string& name) const {
        for (std::size_t i = 0; i < model.tensors.size(); ++i)
            if (model.tensors[i].name == name) return i;
        throw check::Abort("unknown tensor " + name);
    }
};

// Attribute nodes as the Observatory counts them: one per object, array and scalar.
std::size_t node_count(const Json& j) {
    std::size_t n = 1;
    if (j.is_array()) {
        for (const auto& e : j.items()) n += node_count(e);
    } else if (j.is_object()) {
        for (const auto& kv : j.members()) n += node_count(kv.second);
    }
    return n;
}

std::vector<const Json*> collect(const std::vector<Json>& evs, const std::string& type) {
    std::vector<const Json*> out;
    for (const auto& e : evs)
        if (e.get("event_type")->str() == type) out.push_back(&e);
    return out;
}

// collect() returns pointers into evs, so it must not be given a temporary:
// `ft = collect(r.tick(), ...)` would leave ft dangling. Use none() for that.
std::vector<const Json*> collect(std::vector<Json>&&, const std::string&) = delete;

bool none(const std::vector<Json>& evs, const std::string& type) { return collect(evs, type).empty(); }

// Observatory limits below the node budget: arrays of at most 128, strings of at most 16384 chars.
void check_limits(const Json& j, const std::string& type) {
    if (j.is_array()) {
        if (j.items().size() > 128) check::fail(__FILE__, __LINE__, type + " has an array of " + std::to_string(j.items().size()));
        for (const auto& e : j.items()) check_limits(e, type);
    } else if (j.is_object()) {
        for (const auto& kv : j.members()) check_limits(kv.second, type);
    } else if (j.is_string() && j.str().size() > 16384) {
        check::fail(__FILE__, __LINE__, type + " has a string of " + std::to_string(j.str().size()));
    }
}

// Asserts every new event type in evs fits 256 attribute nodes, arrays of 128 and strings of
// 16384 chars; returns how many events it checked.
std::size_t check_budget(const std::vector<Json>& evs) {
    std::size_t checked = 0;
    for (const char* type : {"xray.model.tensors", "xray.tensors.changed", "xray.faults.tensors"}) {
        for (const Json* e : collect(evs, type)) {
            const std::size_t nodes = node_count(*e->get("attributes"));
            if (nodes > 256) check::fail(__FILE__, __LINE__, std::string(type) + " has " + std::to_string(nodes) + " attribute nodes");
            check_limits(*e->get("attributes"), type);
            ++checked;
        }
    }
    return checked;
}

std::vector<long long> table_seqs(const std::vector<Json>& evs) {
    std::vector<long long> out;
    for (const Json* e : collect(evs, "xray.model.tensors")) out.push_back(e->get("attributes")->get("table_seq")->as_int());
    return out;
}

// Tensor names in an event's array attribute ("changes" or "tensors"), in order.
std::vector<std::size_t> indices_in(const Rig& r, const Json& ev, const char* array) {
    std::vector<std::size_t> out;
    for (const auto& e : ev.get("attributes")->get(array)->items()) out.push_back(r.index_of(e.get("tensor")->str()));
    return out;
}

std::vector<std::size_t> iota_range(std::size_t a, std::size_t b) {
    std::vector<std::size_t> v;
    for (std::size_t i = a; i < b; ++i) v.push_back(i);
    return v;
}

std::vector<std::size_t> changed_indices(const Rig& r, const std::vector<Json>& evs) {
    std::vector<std::size_t> out;
    for (const Json* e : collect(evs, "xray.tensors.changed")) {
        const auto part = indices_in(r, *e, "changes");
        out.insert(out.end(), part.begin(), part.end());
    }
    return out;
}

}  // namespace

TEST("collector: xray.model.tensors chunks the table in file order") {
    Rig r("xray_table_chunk.gguf", 70, CollectorOptions{}, false);
    r.set_resident(3, true);
    const auto evs = r.tick();
    const auto tabs = collect(evs, "xray.model.tensors");
    REQUIRE(tabs.size() == 3);  // ceil(70 / 24)
    std::size_t idx = 0;
    for (std::size_t p = 0; p < tabs.size(); ++p) {
        const Json* a = tabs[p]->get("attributes");
        CHECK_EQ(a->get("part")->as_int(), static_cast<long long>(p));
        CHECK_EQ(a->get("parts")->as_int(), 3LL);
        CHECK_EQ(a->get("tensor_count")->as_int(), 70LL);
        CHECK_EQ(a->get("table_seq")->as_int(), 1LL);
        CHECK_EQ(a->get("model_file")->str(), std::string("xray_table_chunk.gguf"));
        CHECK_EQ(a->get("model")->str(), std::string("xray_table_chunk"));
        const auto& ts = a->get("tensors")->items();
        CHECK_EQ(ts.size(), static_cast<std::size_t>(p < 2 ? 24 : 22));
        for (const auto& t : ts) {
            REQUIRE(idx < r.model.tensors.size());
            const auto& g = r.model.tensors[idx];
            CHECK_EQ(t.get("tensor")->str(), g.name);
            CHECK_EQ(t.get("layer")->as_int(), static_cast<long long>(g.layer));
            CHECK_EQ(t.get("group")->str(), g.group);
            CHECK_EQ(t.get("type")->str(), std::string("F32"));
            CHECK_EQ(t.get("bytes")->as_int(), 4096LL);
            const double ratio = t.get("resident_ratio")->as_double();
            if (idx == 3) CHECK(ratio > 0.99);
            else CHECK(ratio < 0.01);
            ++idx;
        }
    }
    CHECK_EQ(idx, r.model.tensors.size());  // every tensor exactly once
    CHECK_EQ(check_budget(evs), 3u);
    CHECK(find(evs, "xray.faults.tensors") == nullptr);  // no tracer, no fault event
}

TEST("collector: a full 24-tensor part is 180 nodes, 228 with fault fields, +1 with si_model") {
    // 1 (attributes) + 10 scalars (model, model_file, mapping, table_seq, part, parts,
    // tensor_count, architecture, layer_count, file_bytes) [+ si_model] + 1 (tensors)
    // + 24 rows x (7 | 9).
    struct Case {
        const char* file;
        bool tracer, si;
        std::size_t nodes;
    };
    for (const Case& k : {Case{"xray_nodes_plain.gguf", false, false, 180}, Case{"xray_nodes_f.gguf", true, false, 228},
                          Case{"xray_nodes_si.gguf", false, true, 181}, Case{"xray_nodes_f_si.gguf", true, true, 229}}) {
        Rig r(k.file, 24, CollectorOptions{}, k.tracer);
        if (k.si) r.c->set_si_links({{k.file, "qwen-coder", "mi-5"}}, "tel-1");
        const auto evs = r.tick();
        const auto tabs = collect(evs, "xray.model.tensors");
        REQUIRE(tabs.size() == 1);
        const Json* a = tabs[0]->get("attributes");
        CHECK_EQ(a->get("tensors")->items().size(), static_cast<std::size_t>(24));
        CHECK_EQ(node_count(*a), k.nodes);
        CHECK_EQ(a->get("architecture")->str(), std::string("llama"));
        CHECK_EQ(a->get("layer_count")->as_int(), 12LL);  // blk.0 .. blk.11
        CHECK_EQ(a->get("file_bytes")->as_int(), static_cast<long long>(r.data.size()));
        if (k.si) {
            REQUIRE(a->get("si_model") != nullptr);
            CHECK_EQ(a->get("si_model")->str(), std::string("qwen-coder"));
            CHECK_EQ(tabs[0]->get("model_instance_id")->str(), std::string("mi-5"));
        } else {
            CHECK(a->get("si_model") == nullptr);
        }
        CHECK_EQ(check_budget(evs), 1u);
    }
}

TEST("collector: table keyframe is re-sent after the interval, not before") {
    CollectorOptions opts;
    opts.table_interval_s = 60.0;
    Rig r("xray_table_key.gguf", 40, opts, false);
    auto evs = r.tick();
    CHECK((table_seqs(evs) == std::vector<long long>{1, 1}));
    CHECK_EQ(check_budget(evs), 2u);

    r.advance_s(59);
    evs = r.tick();
    CHECK(table_seqs(evs).empty());

    r.advance_s(1);  // 60 s after the first send
    evs = r.tick();
    CHECK((table_seqs(evs) == std::vector<long long>{2, 2}));
    const auto tabs = collect(evs, "xray.model.tensors");
    REQUIRE(tabs.size() == 2);
    CHECK_EQ(tabs[0]->get("attributes")->get("part")->as_int(), 0LL);
    CHECK_EQ(tabs[1]->get("attributes")->get("part")->as_int(), 1LL);
    CHECK_EQ(tabs[1]->get("attributes")->get("parts")->as_int(), 2LL);

    r.advance_s(59);
    CHECK(table_seqs(r.tick()).empty());
    r.advance_s(1);
    CHECK((table_seqs(r.tick()) == std::vector<long long>{3, 3}));
}

TEST("collector: a keyframe carries the current residency") {
    Rig r("xray_table_key_ratio.gguf", 8, CollectorOptions{}, false);
    r.tick();
    r.set_resident(5, true);
    r.advance_s(60);
    const auto evs = r.tick();
    const auto tabs = collect(evs, "xray.model.tensors");
    REQUIRE(tabs.size() == 1);
    const auto& ts = tabs[0]->get("attributes")->get("tensors")->items();
    REQUIRE(ts.size() == 8);
    CHECK(ts[5].get("resident_ratio")->as_double() > 0.99);
    CHECK(ts[4].get("resident_ratio")->as_double() < 0.01);
}

TEST("collector: table interval 0 sends the table once per mapping") {
    CollectorOptions opts;
    opts.table_interval_s = 0;
    Rig r("xray_table_once.gguf", 10, opts, false);
    CHECK((table_seqs(r.tick()) == std::vector<long long>{1}));
    r.advance_s(100000);
    CHECK(table_seqs(r.tick()).empty());
}

TEST("collector: re-mapping a model restarts the table") {
    Rig r("xray_table_remap.gguf", 40, CollectorOptions{}, false);
    CHECK((table_seqs(r.tick()) == std::vector<long long>{1, 1}));
    r.advance_s(60);
    CHECK((table_seqs(r.tick()) == std::vector<long long>{2, 2}));

    r.fp->views.clear();
    auto evs = r.tick();
    CHECK(find(evs, "xray.model.unmapped") != nullptr);
    CHECK(table_seqs(evs).empty());

    r.fp->views.push_back({r.path, kViewBase, r.data.size(), 0});
    evs = r.tick();  // no time has passed: the new mapping sends its table at once
    CHECK(find(evs, "xray.model.mapped") != nullptr);
    CHECK((table_seqs(evs) == std::vector<long long>{1, 1}));
}

TEST("collector: change scan resumes after the last reported tensor") {
    CollectorOptions opts;
    opts.max_changed_events_per_tick = 1;  // 32 tensors per tick
    Rig r("xray_scan_rotate.gguf", 100, opts, false);
    CHECK(none(r.tick(), "xray.tensors.changed"));  // baseline only

    for (std::size_t i = 0; i < 100; ++i) r.set_resident(i, true);
    auto evs = r.tick();
    CHECK(changed_indices(r, evs) == iota_range(0, 32));
    CHECK_EQ(check_budget(evs), 1u);

    for (std::size_t i = 0; i < 32; ++i) r.set_resident(i, false);  // the head changes again
    evs = r.tick();
    CHECK(changed_indices(r, evs) == iota_range(32, 64));  // continues, does not restart at 0
    evs = r.tick();
    CHECK(changed_indices(r, evs) == iota_range(64, 96));

    evs = r.tick();  // wraps: 96..99 then the head tensors that changed again
    auto want = iota_range(96, 100);
    const auto head = iota_range(0, 28);
    want.insert(want.end(), head.begin(), head.end());
    CHECK(changed_indices(r, evs) == want);

    evs = r.tick();
    CHECK(changed_indices(r, evs) == iota_range(28, 32));  // nothing lost, nothing twice
    CHECK(none(r.tick(), "xray.tensors.changed"));
}

TEST("collector: at most 16 changed events per tick, the rest next tick") {
    Rig r("xray_scan_cap.gguf", 600, CollectorOptions{}, false);
    r.tick();  // baseline
    for (std::size_t i = 0; i < 600; ++i) r.set_resident(i, true);

    auto evs = r.tick();
    auto ch = collect(evs, "xray.tensors.changed");
    CHECK_EQ(ch.size(), static_cast<std::size_t>(16));
    for (const Json* e : ch) CHECK(e->get("attributes")->get("changes")->items().size() <= 32);
    CHECK(changed_indices(r, evs) == iota_range(0, 512));
    CHECK_EQ(check_budget(evs), 16u);

    evs = r.tick();
    ch = collect(evs, "xray.tensors.changed");
    CHECK_EQ(ch.size(), static_cast<std::size_t>(3));  // 32 + 32 + 24
    CHECK(changed_indices(r, evs) == iota_range(512, 600));
    CHECK(none(r.tick(), "xray.tensors.changed"));
}

TEST("collector: xray.faults.tensors reports cumulative totals of changed tensors") {
    Rig r("xray_faults_tensors.gguf", 70, CollectorOptions{}, true);
    auto evs = r.tick();
    CHECK(collect(evs, "xray.faults.tensors").empty());  // nothing faulted yet

    std::map<std::size_t, long long> seen;  // last reported total per tensor
    auto note = [&](const Json& ev) {
        for (const auto& e : ev.get("attributes")->get("tensors")->items()) {
            const std::size_t i = r.index_of(e.get("tensor")->str());
            const long long total = e.get("hard_faults_total")->as_int();
            if (seen.count(i)) CHECK(total >= seen[i]);  // totals never go down
            seen[i] = total;
        }
    };

    r.fault(1, 4096);
    r.fault(1, 4096);
    r.fault(2, 8192);
    evs = r.tick();
    auto ft = collect(evs, "xray.faults.tensors");
    REQUIRE(ft.size() == 1);
    CHECK(ft[0]->get("producer")->get("stream") == nullptr);  // main stream
    CHECK_EQ(ft[0]->get("attributes")->get("model_file")->str(), std::string("xray_faults_tensors.gguf"));
    const auto& e0 = ft[0]->get("attributes")->get("tensors")->items();
    REQUIRE(e0.size() == 2);
    CHECK_EQ(e0[0].get("tensor")->str(), r.model.tensors[1].name);
    CHECK_EQ(e0[0].get("hard_faults")->as_int(), 2LL);
    CHECK_EQ(e0[0].get("hard_faults_total")->as_int(), 2LL);
    CHECK_EQ(e0[0].get("hard_fault_bytes_total")->as_int(), 8192LL);
    CHECK_EQ(e0[1].get("tensor")->str(), r.model.tensors[2].name);
    CHECK_EQ(e0[1].get("hard_faults")->as_int(), 1LL);
    CHECK_EQ(e0[1].get("hard_faults_total")->as_int(), 1LL);
    CHECK_EQ(check_budget(evs), 1u);
    note(*ft[0]);

    evs = r.tick();  // no new faults: no event
    CHECK(collect(evs, "xray.faults.tensors").empty());

    r.fault(2, 4096);  // only tensor 2 changed; tensor 1 is not repeated
    evs = r.tick();
    ft = collect(evs, "xray.faults.tensors");
    REQUIRE(ft.size() == 1);
    CHECK((indices_in(r, *ft[0], "tensors") == std::vector<std::size_t>{2}));
    const auto& e1 = ft[0]->get("attributes")->get("tensors")->items();
    CHECK_EQ(e1[0].get("hard_faults")->as_int(), 1LL);  // since the previous report, not cumulative
    CHECK_EQ(e1[0].get("hard_faults_total")->as_int(), 2LL);
    CHECK_EQ(e1[0].get("hard_fault_bytes_total")->as_int(), 12288LL);
    note(*ft[0]);

    // 40 tensors fault at once: two events in the same tick, 32 then 8.
    for (std::size_t i = 10; i < 50; ++i) r.fault(i, 4096);
    evs = r.tick();
    ft = collect(evs, "xray.faults.tensors");
    REQUIRE(ft.size() == 2);
    CHECK(indices_in(r, *ft[0], "tensors") == iota_range(10, 42));
    CHECK(indices_in(r, *ft[1], "tensors") == iota_range(42, 50));
    CHECK_EQ(check_budget(evs), 2u);
    note(*ft[0]);
    note(*ft[1]);

    CHECK(none(r.tick(), "xray.faults.tensors"));

    // A tensor that faults again after a full rotation is reported with the larger total.
    r.fault(10, 4096);
    evs = r.tick();
    ft = collect(evs, "xray.faults.tensors");
    REQUIRE(ft.size() == 1);
    CHECK((indices_in(r, *ft[0], "tensors") == std::vector<std::size_t>{10}));
    CHECK_EQ(ft[0]->get("attributes")->get("tensors")->items()[0].get("hard_faults_total")->as_int(), 2LL);
    CHECK_EQ(ft[0]->get("attributes")->get("tensors")->items()[0].get("hard_faults")->as_int(), 1LL);
}

// ---- Keyframe, fault re-send, ring rule and baseline tests -----------------

namespace {

struct FaultEntry {
    std::size_t idx;
    long long hard_faults, total, bytes;
};

std::vector<FaultEntry> fault_entries(const Rig& r, const std::vector<Json>& evs) {
    std::vector<FaultEntry> out;
    for (const Json* e : collect(evs, "xray.faults.tensors"))
        for (const auto& t : e->get("attributes")->get("tensors")->items())
            out.push_back({r.index_of(t.get("tensor")->str()), t.get("hard_faults")->as_int(),
                           t.get("hard_faults_total")->as_int(), t.get("hard_fault_bytes_total")->as_int()});
    return out;
}

std::vector<std::size_t> fault_indices(const Rig& r, const std::vector<Json>& evs) {
    std::vector<std::size_t> out;
    for (const auto& f : fault_entries(r, evs)) out.push_back(f.idx);
    return out;
}

std::vector<std::size_t> concat(std::vector<std::size_t> a, const std::vector<std::size_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

bool is_main_stream(const Json& e) { return e.get("producer")->get("stream") == nullptr; }

bool is_table(const Json& e) { return e.get("event_type")->str() == "xray.model.tensors"; }

bool of_model(const Json& e, const std::string& model) {
    const Json* a = e.get("attributes");
    const Json* m = a ? a->get("model") : nullptr;
    return m && m->str() == model;
}

// True when the last `cap` events of `main_events` hold a complete table (of `model`, when one
// is given) by the documented rule: every part of one table_seq of one mapping is present and
// the rows add up to tensor_count.
bool has_complete_table(const std::vector<Json>& main_events, std::size_t cap, const std::string& model = "") {
    const std::size_t start = main_events.size() > cap ? main_events.size() - cap : 0;
    struct Seen {
        std::set<long long> parts;
        long long expected = -1, rows = 0, tensor_count = -1;
    };
    std::map<std::pair<long long, long long>, Seen> seen;  // (mapping, table_seq) -> parts
    for (std::size_t i = start; i < main_events.size(); ++i) {
        const Json& e = main_events[i];
        if (!is_table(e) || (!model.empty() && !of_model(e, model))) continue;
        const Json* a = e.get("attributes");
        const Json* mapping = a->get("mapping");
        auto& s = seen[{mapping ? mapping->as_int() : -1, a->get("table_seq")->as_int()}];
        if (!s.parts.insert(a->get("part")->as_int()).second) continue;  // a duplicate part adds no rows
        s.expected = a->get("parts")->as_int();
        s.tensor_count = a->get("tensor_count")->as_int();
        s.rows += static_cast<long long>(a->get("tensors")->items().size());
    }
    for (const auto& kv : seen)
        if (static_cast<long long>(kv.second.parts.size()) == kv.second.expected && kv.second.rows == kv.second.tensor_count)
            return true;
    return false;
}

// What a subscriber that connects now is replayed from the main stream, in order.
std::vector<Json> replay_main(TelemetryHub& hub) {
    Cursor c = hub.subscribe("", false);
    std::vector<Json> out;
    for (;;) {
        const auto batch = hub.next(c, 0);
        if (batch.events.empty()) break;
        for (const auto& e : batch.events)
            if (e.stream == Stream::main) out.push_back(*Json::parse(e.line));
    }
    return out;
}

// Per-tensor state a consumer holds for one model, in table row (file) order.
struct Rebuilt {
    std::vector<std::string> names;
    std::vector<double> ratio;
    std::vector<std::optional<long long>> total, bytes;  // nullopt: the rows carried no fault fields
};

bool of_mapping(const Json& e, long long mapping) {
    const Json* a = e.get("attributes");
    const Json* m = a ? a->get("mapping") : nullptr;
    return m && m->as_int() == mapping;
}

// h2: the consumer rule applied to a contiguous run of main-stream events, keyed on `mapping`
// (the producer instance is the same throughout). Resets on xray.model.mapped / unmapped of
// the mapping and on a gap in the main sequence. A table is complete when every part of one
// table_seq is present and the rows add up to tensor_count; it then becomes the base and
// everything before it is dropped. After the base: ratio = `to` of later changes, totals =
// max(row, later xray.faults.tensors entries). No complete table: no result.
std::optional<Rebuilt> rebuild(const std::vector<Json>& main_events, long long mapping) {
    std::optional<Rebuilt> base;
    std::map<std::string, std::size_t> index;
    std::map<long long, std::map<long long, const Json*>> parts_by_seq;  // only used inside this call
    std::optional<long long> prev_seq;
    auto reset = [&] {
        base.reset();
        index.clear();
        parts_by_seq.clear();
    };
    for (const auto& e : main_events) {
        const long long seq = e.get("sequence")->as_int();
        if (prev_seq && seq != *prev_seq + 1) reset();  // a gap in the main stream
        prev_seq = seq;
        if (!of_mapping(e, mapping)) continue;
        const std::string type = e.get("event_type")->str();
        const Json* a = e.get("attributes");
        if (type == "xray.model.mapped" || type == "xray.model.unmapped") {
            reset();
        } else if (type == "xray.model.tensors") {
            const long long ts = a->get("table_seq")->as_int();
            auto& parts = parts_by_seq[ts];
            parts[a->get("part")->as_int()] = &e;
            if (static_cast<long long>(parts.size()) != a->get("parts")->as_int()) continue;
            long long rows = 0;
            for (const auto& kv : parts) rows += static_cast<long long>(kv.second->get("attributes")->get("tensors")->items().size());
            if (rows != a->get("tensor_count")->as_int()) continue;
            Rebuilt r;
            for (const auto& kv : parts)
                for (const auto& row : kv.second->get("attributes")->get("tensors")->items()) {
                    r.names.push_back(row.get("tensor")->str());
                    r.ratio.push_back(row.get("resident_ratio")->as_double());
                    const Json* t = row.get("hard_faults_total");
                    const Json* b = row.get("hard_fault_bytes_total");
                    r.total.push_back(t ? std::optional<long long>(t->as_int()) : std::nullopt);
                    r.bytes.push_back(b ? std::optional<long long>(b->as_int()) : std::nullopt);
                }
            index.clear();
            for (std::size_t i = 0; i < r.names.size(); ++i) index[r.names[i]] = i;
            base = std::move(r);
            parts_by_seq.erase(ts);
        } else if (base && type == "xray.tensors.changed") {
            for (const auto& c : a->get("changes")->items()) {
                const auto it = index.find(c.get("tensor")->str());
                if (it != index.end()) base->ratio[it->second] = c.get("to")->as_double();
            }
        } else if (base && type == "xray.faults.tensors") {
            for (const auto& f : a->get("tensors")->items()) {
                const auto it = index.find(f.get("tensor")->str());
                if (it == index.end()) continue;
                auto& t = base->total[it->second];
                auto& b = base->bytes[it->second];
                if (t) t = std::max(*t, f.get("hard_faults_total")->as_int());
                if (b) b = std::max(*b, f.get("hard_fault_bytes_total")->as_int());
            }
        }
    }
    return base;
}

// The newest `mapping` among the events of `model` (by name), or -1 when there are none. Every
// event that names a model must carry a mapping.
long long newest_mapping(const std::vector<Json>& main_events, const std::string& model) {
    long long id = -1;
    for (const auto& e : main_events) {
        if (!of_model(e, model)) continue;
        const Json* m = e.get("attributes")->get("mapping");
        if (!m) {
            check::fail(__FILE__, __LINE__, e.get("event_type")->str() + " of " + model + " has no mapping");
            continue;
        }
        id = std::max(id, m->as_int());
    }
    return id;
}

// The consumer rule for the newest mapping of `model` in the run (a consumer that lists the
// model once and drops an unmapped mapping when a newer one of the same name arrives).
std::optional<Rebuilt> rebuild(const std::vector<Json>& main_events, const std::string& model) {
    const long long id = newest_mapping(main_events, model);
    if (id < 0) return std::nullopt;
    return rebuild(main_events, id);
}

// Main events of one tick's batch, in order.
std::vector<Json> main_only(const std::vector<Json>& evs) {
    std::vector<Json> out;
    for (const auto& e : evs)
        if (is_main_stream(e)) out.push_back(e);
    return out;
}

// Main-stream sequence numbers of each keyframe's first part (of `model`, or of any model when
// it is empty), over a run of main events.
std::vector<std::size_t> keyframe_seqs(const std::vector<Json>& main_events, const std::string& model = "") {
    std::vector<std::size_t> out;
    for (const auto& e : main_events)
        if (is_table(e) && (model.empty() || of_model(e, model)) && e.get("attributes")->get("part")->as_int() == 0)
            out.push_back(static_cast<std::size_t>(e.get("sequence")->as_int()));
    return out;
}

// The ring rule re-keys a model once at least `half` main events of any kind have gone by
// since its keyframe began, at the first check after that: so consecutive keyframe starts are
// at least `half` and at most half - 1 + E apart, E being the main events between two
// consecutive checks. E is bounded here by the largest sum of two adjacent ticks' main events.
void check_spacing(const std::vector<std::size_t>& starts, std::size_t half, const std::vector<std::size_t>& per_tick) {
    std::size_t e = per_tick.empty() ? 0 : per_tick[0];
    for (std::size_t i = 0; i + 1 < per_tick.size(); ++i) e = std::max(e, per_tick[i] + per_tick[i + 1]);
    for (std::size_t k = 1; k < starts.size(); ++k) {
        const std::size_t gap = starts[k] - starts[k - 1];
        CHECK(gap >= half);
        CHECK(gap <= half - 1 + e);
    }
}

// Drives a 40-tensor model (2 table parts) on a 256-event hub with flapping residency until three
// keyframes have been sent, with no clock movement. Mutations killed: no ring rule, ring rule off
// when the interval is 0, a threshold other than capacity / 2, a table that falls out of the ring.
void run_ring_rule(const char* file, double interval) {
    constexpr std::size_t kCap = 256;
    CollectorOptions opts;
    opts.table_interval_s = interval;
    Rig r(file, 40, opts, false, kCap);
    std::vector<Json> main_events;
    std::vector<std::size_t> per_tick;
    std::vector<long long> seqs;
    bool resident = false;
    for (int t = 0; t < 600 && seqs.size() < 3; ++t) {
        if (t > 0) {
            resident = !resident;
            for (std::size_t i = 0; i < 40; ++i) r.set_resident(i, resident);
        }
        const auto evs = r.tick();
        check_budget(evs);  // node, array and string limits of every new event
        const auto mains = main_only(evs);
        per_tick.push_back(mains.size());
        for (const auto& e : mains) {
            if (is_table(e) && e.get("attributes")->get("part")->as_int() == 0)
                seqs.push_back(e.get("attributes")->get("table_seq")->as_int());
            main_events.push_back(e);
        }
        if (!seqs.empty()) CHECK(has_complete_table(main_events, kCap));
    }
    REQUIRE(seqs.size() == 3);
    CHECK((seqs == std::vector<long long>{1, 2, 3}));
    check_spacing(keyframe_seqs(main_events), kCap / 2, per_tick);
}

}  // namespace

TEST("collector: fault totals are never re-sent, not after a keyframe either (C6)") {
    Rig r("xray_fault_noresend.gguf", 8, CollectorOptions{}, true);
    r.tick();
    r.fault(3, 4096);
    r.fault(3, 4096);
    auto evs = r.tick();
    auto fe = fault_entries(r, evs);
    REQUIRE(fe.size() == 1);
    CHECK_EQ(fe[0].idx, static_cast<std::size_t>(3));
    CHECK_EQ(fe[0].hard_faults, 2LL);
    CHECK_EQ(fe[0].total, 2LL);
    CHECK_EQ(fe[0].bytes, 8192LL);

    r.advance_s(60);  // keyframe: its rows carry the totals, so nothing is re-sent
    evs = r.tick();
    CHECK((table_seqs(evs) == std::vector<long long>{2}));
    CHECK(none(evs, "xray.faults.tensors"));
    CHECK(none(r.tick(), "xray.faults.tensors"));
    CHECK(none(r.tick(), "xray.faults.tensors"));
}

TEST("collector: hard_faults is the delta since the tensor's previous report") {
    Rig r("xray_fault_delta.gguf", 8, CollectorOptions{}, true);
    r.tick();
    r.fault(2, 4096);
    r.fault(2, 4096);
    auto fe = fault_entries(r, r.tick());
    REQUIRE(fe.size() == 1);
    CHECK_EQ(fe[0].hard_faults, 2LL);
    CHECK_EQ(fe[0].total, 2LL);
    r.fault(2, 4096);
    fe = fault_entries(r, r.tick());
    REQUIRE(fe.size() == 1);
    CHECK_EQ(fe[0].hard_faults, 1LL);
    CHECK_EQ(fe[0].total, 3LL);
    CHECK_EQ(fe[0].bytes, 12288LL);
}

TEST("collector: fault rotation resumes after the last tensor reported, re-faulted heads wait") {
    CollectorOptions opts;
    opts.max_fault_events_per_tick = 1;  // 32 entries per tick, so the rotation shows
    Rig r("xray_fault_rotation.gguf", 70, opts, true);
    r.tick();
    for (std::size_t i = 10; i < 50; ++i) r.fault(i, 4096);
    auto evs = r.tick();
    CHECK(fault_indices(r, evs) == iota_range(10, 42));
    CHECK_EQ(check_budget(evs), 1u);
    const auto ft = collect(evs, "xray.faults.tensors");
    REQUIRE(ft.size() == 1);
    CHECK_EQ(node_count(*ft[0]->get("attributes")), static_cast<std::size_t>(165));  // 1 + 3 + 1 + 32 * 5

    for (std::size_t i = 10; i < 42; ++i) r.fault(i, 4096);  // the reported ones fault again
    evs = r.tick();
    CHECK(fault_indices(r, evs) == concat(iota_range(42, 50), iota_range(10, 34)));  // not 10..41 again
    for (const auto& f : fault_entries(r, evs)) {
        CHECK_EQ(f.hard_faults, 1LL);
        CHECK_EQ(f.total, f.idx >= 42 ? 1LL : 2LL);
    }
    CHECK_EQ(check_budget(evs), 1u);

    evs = r.tick();
    CHECK(fault_indices(r, evs) == iota_range(34, 42));
    CHECK(fault_entries(r, r.tick()).empty());
}

TEST("collector: fault totals restart at 0 when a model is mapped again (C14)") {
    Rig r("xray_fault_remap.gguf", 8, CollectorOptions{}, true);
    r.tick();
    r.fault(1, 4096);
    r.fault(1, 4096);
    auto fe = fault_entries(r, r.tick());
    REQUIRE(fe.size() == 1);
    CHECK_EQ(fe[0].total, 2LL);

    r.fp->views.clear();
    auto evs = r.tick();
    CHECK(find(evs, "xray.model.unmapped") != nullptr);
    r.fp->views.push_back({r.path, kViewBase, r.data.size(), 0});
    evs = r.tick();
    CHECK((table_seqs(evs) == std::vector<long long>{1}));
    CHECK(fault_entries(r, evs).empty());  // nothing from the old mapping is re-sent
    std::size_t mapped_at = evs.size(), table_at = evs.size();
    for (std::size_t k = 0; k < evs.size(); ++k) {
        const std::string type = evs[k].get("event_type")->str();
        if (type == "xray.model.mapped" && mapped_at == evs.size()) mapped_at = k;
        if (type == "xray.model.tensors" && table_at == evs.size()) table_at = k;
    }
    REQUIRE(mapped_at < evs.size());
    REQUIRE(table_at < evs.size());
    CHECK(mapped_at < table_at);
    const auto tabs = collect(evs, "xray.model.tensors");
    REQUIRE(tabs.size() == 1);
    for (const auto& row : tabs[0]->get("attributes")->get("tensors")->items()) {
        REQUIRE(row.get("hard_faults_total") != nullptr);
        CHECK_EQ(row.get("hard_faults_total")->as_int(), 0LL);
        CHECK_EQ(row.get("hard_fault_bytes_total")->as_int(), 0LL);
    }

    r.fault(1, 4096);
    fe = fault_entries(r, r.tick());
    REQUIRE(fe.size() == 1);
    CHECK_EQ(fe[0].hard_faults, 1LL);
    CHECK_EQ(fe[0].total, 1LL);  // not 3
    CHECK_EQ(fe[0].bytes, 4096LL);
}

TEST("collector: keyframes continue when the clock goes backwards") {
    Rig r("xray_clock_back.gguf", 8, CollectorOptions{}, false);
    CHECK((table_seqs(r.tick()) == std::vector<long long>{1}));
    r.advance_s(60);
    CHECK((table_seqs(r.tick()) == std::vector<long long>{2}));
    r.now = 5000000000ull;  // far below the clock at the last keyframe
    CHECK((table_seqs(r.tick()) == std::vector<long long>{3}));
    r.advance_s(59);
    CHECK(table_seqs(r.tick()).empty());  // the normal interval counts from the new clock value
    r.advance_s(1);
    CHECK((table_seqs(r.tick()) == std::vector<long long>{4}));
}

TEST("collector: ring rule sends a new table after capacity/2 main events, with a long interval") {
    run_ring_rule("xray_ring_long.gguf", 1e12);
}

TEST("collector: ring rule also applies when the table interval is 0") {
    run_ring_rule("xray_ring_zero.gguf", 0);
}

TEST("collector: a keyframe tick sends the table first, no changed event, and resets the baseline") {
    Rig r("xray_keyframe_tick.gguf", 40, CollectorOptions{}, false);
    CHECK((table_seqs(r.tick()) == std::vector<long long>{1, 1}));
    r.set_resident(5, true);
    r.set_resident(35, true);
    r.advance_s(60);
    auto evs = r.tick();
    CHECK((table_seqs(evs) == std::vector<long long>{2, 2}));
    CHECK(none(evs, "xray.tensors.changed"));  // the table already carries the new ratios
    const auto tabs = collect(evs, "xray.model.tensors");
    REQUIRE(tabs.size() == 2);
    CHECK_EQ(tabs[0]->get("attributes")->get("part")->as_int(), 0LL);
    CHECK_EQ(tabs[1]->get("attributes")->get("part")->as_int(), 1LL);
    CHECK(tabs[0]->get("attributes")->get("tensors")->items()[5].get("resident_ratio")->as_double() > 0.99);
    CHECK(tabs[1]->get("attributes")->get("tensors")->items()[11].get("resident_ratio")->as_double() > 0.99);  // tensor 35 = 24 + 11
    CHECK_EQ(check_budget(evs), 2u);

    // Next tick: only tensor 5 moved since the keyframe, and `from` is the keyframe's value.
    // Tensor 35 was already in the table and must not be reported.
    r.set_resident(5, false);
    r.set_resident(7, true);
    evs = r.tick();
    CHECK(none(evs, "xray.model.tensors"));
    const auto ch = collect(evs, "xray.tensors.changed");
    REQUIRE(ch.size() == 1);
    CHECK(changed_indices(r, evs) == (std::vector<std::size_t>{5, 7}));
    const auto& items = ch[0]->get("attributes")->get("changes")->items();
    CHECK(items[0].get("from")->as_double() > 0.99);
    CHECK(items[0].get("to")->as_double() < 0.01);
    CHECK(items[1].get("from")->as_double() < 0.01);
    CHECK(items[1].get("to")->as_double() > 0.99);
    CHECK_EQ(check_budget(evs), 1u);
}

TEST("collector: a failed first measurement sends no table and no changes; the next success sends only the table") {
    Rig r("xray_first_fail.gguf", 8, CollectorOptions{}, false);
    r.fp->fail_query = true;
    r.set_resident(2, true);
    r.set_resident(3, true);
    auto evs = r.tick();
    CHECK(none(evs, "xray.model.tensors"));
    CHECK(none(evs, "xray.tensors.changed"));

    r.fp->fail_query = false;
    evs = r.tick();
    CHECK((table_seqs(evs) == std::vector<long long>{1}));
    CHECK(none(evs, "xray.tensors.changed"));  // resident tensors are the baseline, not a change
    const auto tabs = collect(evs, "xray.model.tensors");
    REQUIRE(tabs.size() == 1);
    const auto& ts = tabs[0]->get("attributes")->get("tensors")->items();
    REQUIRE(ts.size() == 8);
    CHECK(ts[2].get("resident_ratio")->as_double() > 0.99);
    CHECK(ts[3].get("resident_ratio")->as_double() > 0.99);
    CHECK(ts[4].get("resident_ratio")->as_double() < 0.01);

    CHECK(none(r.tick(), "xray.tensors.changed"));  // nothing moved since the table
}

TEST("collector: a model with zero tensors sends no table and does not advance table_seq") {
    Rig r("xray_zero_tensors.gguf", 0, CollectorOptions{}, true);
    auto evs = r.tick();
    CHECK(find(evs, "xray.model.mapped") != nullptr);  // the collector does attach such a model
    CHECK(none(evs, "xray.model.tensors"));
    CHECK(none(evs, "xray.tensors.changed"));
    CHECK(none(evs, "xray.faults.tensors"));
    r.advance_s(120);
    evs = r.tick();
    CHECK(none(evs, "xray.model.tensors"));
    const auto models = r.c->models();
    REQUIRE(models.size() == 1);
    CHECK_EQ(models[0].table_seq, static_cast<std::uint64_t>(0));
}

// ---- Fault totals in table rows, main-stream fault deltas, ring rule per model ----

namespace {

// Index in evs of the first event of `type`, or evs.size().
std::size_t first_index(const std::vector<Json>& evs, const std::string& type) {
    for (std::size_t k = 0; k < evs.size(); ++k)
        if (evs[k].get("event_type")->str() == type) return k;
    return evs.size();
}

const ModelState* model_by_label(const std::vector<ModelState>& ms, const std::string& label) {
    for (const auto& m : ms)
        if (m.label == label) return &m;
    return nullptr;
}

}  // namespace

TEST("collector: table rows carry fault totals while tracing, explicit zeros included (C1)") {
    Rig r("xray_rows_faults.gguf", 8, CollectorOptions{}, true);
    r.tick();
    r.fault(3, 4096);
    r.fault(3, 4096);
    r.tick();
    r.advance_s(60);
    const auto evs = r.tick();
    const auto tabs = collect(evs, "xray.model.tensors");
    REQUIRE(tabs.size() == 1);
    const auto& rows = tabs[0]->get("attributes")->get("tensors")->items();
    REQUIRE(rows.size() == 8);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const Json* total = rows[i].get("hard_faults_total");
        const Json* bytes = rows[i].get("hard_fault_bytes_total");
        REQUIRE(total != nullptr);
        REQUIRE(bytes != nullptr);
        CHECK_EQ(total->as_int(), i == 3 ? 2LL : 0LL);
        CHECK_EQ(bytes->as_int(), i == 3 ? 8192LL : 0LL);
    }
    CHECK_EQ(check_budget(evs), 1u);
}

TEST("collector: table rows read the live totals, not what was reported (C2)") {
    CollectorOptions opts;
    opts.max_fault_events_per_tick = 1;
    Rig r("xray_rows_live.gguf", 70, opts, true);
    r.tick();
    for (std::size_t i = 0; i < 70; ++i) r.fault(i, 4096);
    r.advance_s(60);
    auto evs = r.tick();  // keyframe tick: only 32 of the 70 are reported as deltas
    CHECK(fault_indices(r, evs) == iota_range(0, 32));
    const auto tabs = collect(evs, "xray.model.tensors");
    REQUIRE(tabs.size() == 3);
    std::size_t rows_seen = 0;
    for (const Json* t : tabs)
        for (const auto& row : t->get("attributes")->get("tensors")->items()) {
            REQUIRE(row.get("hard_faults_total") != nullptr);
            CHECK_EQ(row.get("hard_faults_total")->as_int(), 1LL);
            CHECK_EQ(row.get("hard_fault_bytes_total")->as_int(), 4096LL);
            ++rows_seen;
        }
    CHECK_EQ(rows_seen, static_cast<std::size_t>(70));
    evs = r.tick();
    CHECK(fault_indices(r, evs) == iota_range(32, 64));
    evs = r.tick();
    CHECK(fault_indices(r, evs) == iota_range(64, 70));
}

TEST("collector: without a tracer table rows have only the six base fields (C3)") {
    auto check_rows = [](const std::vector<Json>& evs) {
        const auto tabs = collect(evs, "xray.model.tensors");
        REQUIRE(tabs.size() == 1);
        for (const auto& row : tabs[0]->get("attributes")->get("tensors")->items()) {
            CHECK_EQ(row.members().size(), static_cast<std::size_t>(6));
            CHECK(row.get("hard_faults_total") == nullptr);
            CHECK(row.get("hard_fault_bytes_total") == nullptr);
        }
        CHECK(none(evs, "xray.faults.tensors"));
    };
    {
        Rig r("xray_rows_off.gguf", 8, CollectorOptions{}, false);
        check_rows(r.tick());
    }
    Rig r("xray_rows_unavail.gguf", 8, CollectorOptions{}, false);
    r.c->set_fault_tracer(nullptr, "unavailable: test");
    const auto evs = r.tick();
    const Json* status = find(evs, "xray.fault_tracing");
    REQUIRE(status != nullptr);
    CHECK_EQ(status->get("attributes")->get("hard_fault_tracing")->str(), std::string("unavailable: test"));
    check_rows(evs);
}

TEST("collector: 49 tensors chunk as 24, 24, 1; a full part is 228 nodes traced, 180 not (C4)") {
    {
        Rig r("xray_chunk49_f.gguf", 49, CollectorOptions{}, true);
        const auto evs = r.tick();
        const auto tabs = collect(evs, "xray.model.tensors");
        REQUIRE(tabs.size() == 3);
        CHECK_EQ(tabs[0]->get("attributes")->get("tensors")->items().size(), static_cast<std::size_t>(24));
        CHECK_EQ(tabs[1]->get("attributes")->get("tensors")->items().size(), static_cast<std::size_t>(24));
        CHECK_EQ(tabs[2]->get("attributes")->get("tensors")->items().size(), static_cast<std::size_t>(1));
        CHECK_EQ(node_count(*tabs[0]->get("attributes")), static_cast<std::size_t>(228));
        CHECK_EQ(node_count(*tabs[1]->get("attributes")), static_cast<std::size_t>(228));
        CHECK_EQ(check_budget(evs), 3u);
    }
    Rig r("xray_chunk49.gguf", 49, CollectorOptions{}, false);
    const auto evs = r.tick();
    const auto tabs = collect(evs, "xray.model.tensors");
    REQUIRE(tabs.size() == 3);
    CHECK_EQ(node_count(*tabs[0]->get("attributes")), static_cast<std::size_t>(180));
    CHECK_EQ(node_count(*tabs[1]->get("attributes")), static_cast<std::size_t>(180));
}

TEST("collector: xray.faults.tensors is on the main stream (C5)") {
    Rig r("xray_faults_main.gguf", 8, CollectorOptions{}, true);
    r.tick();
    r.fault(2, 4096);
    const auto evs = r.tick();
    const auto ft = collect(evs, "xray.faults.tensors");
    REQUIRE(ft.size() == 1);
    CHECK(ft[0]->get("producer")->get("stream") == nullptr);
    std::string inst;
    Stream st = Stream::samples;
    std::uint64_t seq = 0;
    REQUIRE(parse_event_id(ft[0]->get("event_id")->str(), inst, st, seq));
    CHECK(st == Stream::main);
    // The same check tells a samples event apart.
    const Json* sample = find(evs, "xray.faults.sample");
    REQUIRE(sample != nullptr);
    REQUIRE(parse_event_id(sample->get("event_id")->str(), inst, st, seq));
    CHECK(st == Stream::samples);
}

TEST("collector: a new fault after a keyframe is reported first, nothing queued ahead (C7)") {
    Rig r("xray_fault_first.gguf", 600, CollectorOptions{}, true);
    r.tick();
    for (std::size_t i = 0; i < 600; ++i) r.fault(i, 4096);
    CHECK(fault_indices(r, r.tick()) == iota_range(0, 512));
    CHECK(fault_indices(r, r.tick()) == iota_range(512, 600));
    r.advance_s(60);
    auto evs = r.tick();
    CHECK(!table_seqs(evs).empty());
    CHECK(none(evs, "xray.faults.tensors"));
    r.fault(599, 4096);
    evs = r.tick();
    const auto ft = collect(evs, "xray.faults.tensors");
    REQUIRE(!ft.empty());
    CHECK((indices_in(r, *ft[0], "tensors") == std::vector<std::size_t>{599}));
    CHECK_EQ(ft.size(), static_cast<std::size_t>(1));
}

TEST("collector: up to 16 fault events per tick in index order, the rest next tick (C8)") {
    Rig r("xray_fault_batches.gguf", 600, CollectorOptions{}, true);
    r.tick();
    for (std::size_t i = 0; i < 600; ++i) r.fault(i, 4096);
    auto evs = r.tick();
    auto ft = collect(evs, "xray.faults.tensors");
    CHECK_EQ(ft.size(), static_cast<std::size_t>(16));
    for (const Json* e : ft) {
        CHECK(e->get("attributes")->get("tensors")->items().size() <= 32);
        CHECK(node_count(*e->get("attributes")) <= 165);
    }
    CHECK(fault_indices(r, evs) == iota_range(0, 512));
    CHECK_EQ(check_budget(evs), 16u);

    evs = r.tick();
    ft = collect(evs, "xray.faults.tensors");
    CHECK_EQ(ft.size(), static_cast<std::size_t>(3));  // 32 + 32 + 24
    CHECK(fault_indices(r, evs) == iota_range(512, 600));
    for (const auto& f : fault_entries(r, evs)) {
        CHECK_EQ(f.hard_faults, 1LL);
        CHECK_EQ(f.total, 1LL);
    }
    CHECK(none(r.tick(), "xray.faults.tensors"));
}

TEST("collector: a late subscriber rebuilds fault totals from the main ring alone (C9)") {
    CollectorOptions opts;
    opts.table_interval_s = 0;
    Rig r("xray_late_totals.gguf", 8, opts, true, 64);
    r.tick();
    r.fault(5, 4096);
    r.tick();
    for (int t = 0; t < 5000; ++t) REQUIRE(r.c->tick());
    const auto rb = rebuild(replay_main(r.hub), "xray_late_totals");
    REQUIRE(rb.has_value());
    REQUIRE(rb->total.size() == 8);
    for (std::size_t i = 0; i < 8; ++i) {
        REQUIRE(rb->total[i].has_value());
        CHECK_EQ(*rb->total[i], i == 5 ? 1LL : 0LL);
        CHECK_EQ(*rb->bytes[i], i == 5 ? 4096LL : 0LL);
    }
}

TEST("collector: fault events count toward the ring rule; a replay always rebuilds the totals (C10)") {
    constexpr std::size_t kCap = 256;
    CollectorOptions opts;
    opts.table_interval_s = 0;
    Rig r("xray_ring_faults.gguf", 40, opts, true, kCap);
    std::vector<Json> main_events;
    std::vector<std::size_t> per_tick;
    for (int t = 0; t < 400; ++t) {
        if (t > 0) r.fault(7, 4096);
        const auto evs = r.tick();
        check_budget(evs);
        const auto mains = main_only(evs);
        per_tick.push_back(mains.size());
        main_events.insert(main_events.end(), mains.begin(), mains.end());
        CHECK(has_complete_table(main_events, kCap));
        const auto rb = rebuild(replay_main(r.hub), "xray_ring_faults");
        REQUIRE(rb.has_value());
        const auto models = r.c->models();
        REQUIRE(models.size() == 1);
        const auto& m = models[0];
        REQUIRE(rb->total.size() == m.tensors.size());
        for (std::size_t i = 0; i < m.tensors.size(); ++i) {
            REQUIRE(m.fault_reported[i] == m.tensors[i].faults);  // one tensor a tick: never pending
            REQUIRE(rb->total[i].has_value());
            CHECK_EQ(*rb->total[i], static_cast<long long>(m.tensors[i].faults));
            CHECK_EQ(*rb->bytes[i], static_cast<long long>(m.tensors[i].fault_bytes));
        }
    }
    const auto starts = keyframe_seqs(main_events, "xray_ring_faults");
    REQUIRE(starts.size() >= 3);
    check_spacing(starts, kCap / 2, per_tick);
}

TEST("collector: two static models whose tables fit in half the ring keep table_seq 1 (C11)") {
    CollectorOptions opts;
    opts.table_interval_s = 0;
    // 10 parts each: 3 lifecycle events + 20 parts = 23 main events in all, under 64 / 2.
    Rig r("xray_two_static_a.gguf", 240, opts, false, 64);
    r.add_second("xray_two_static_b.gguf", 240);
    for (int t = 0; t < 50; ++t) r.tick();
    const auto models = r.c->models();
    REQUIRE(models.size() == 2);
    CHECK_EQ(models[0].table_seq, static_cast<std::uint64_t>(1));
    CHECK_EQ(models[1].table_seq, static_cast<std::uint64_t>(1));
}

TEST("collector: each model keeps its own ring start (C12)") {
    constexpr std::size_t kCap = 64;
    CollectorOptions opts;
    opts.table_interval_s = 0;
    Rig r("xray_two_flap_a.gguf", 240, opts, false, kCap);
    r.add_second("xray_two_flap_b.gguf", 240);
    std::vector<Json> main_events;
    std::vector<std::size_t> per_tick;
    bool on = false;
    for (int t = 0; t < 80; ++t) {
        if (t > 0) {
            on = !on;
            r.set_resident(0, on);
            r.set_resident_b(0, on);
        }
        const auto evs = r.tick();
        check_budget(evs);
        const auto mains = main_only(evs);
        per_tick.push_back(mains.size());
        main_events.insert(main_events.end(), mains.begin(), mains.end());
        CHECK(has_complete_table(main_events, kCap, "xray_two_flap_a"));
        CHECK(has_complete_table(main_events, kCap, "xray_two_flap_b"));
    }
    for (const char* model : {"xray_two_flap_a", "xray_two_flap_b"}) {
        const auto starts = keyframe_seqs(main_events, model);
        CHECK(starts.size() >= 3);
        check_spacing(starts, kCap / 2, per_tick);
    }
}

TEST("collector: a static model whose table fits in half the ring sends one keyframe (C13)") {
    CollectorOptions opts;
    opts.table_interval_s = 0;
    // 20 parts: with attached and mapped, 22 main events, under 64 / 2 but over 64 / 4, so a
    // quarter-ring threshold that counts table parts would re-key every tick.
    Rig r("xray_own_parts.gguf", 480, opts, false, 64);
    std::size_t keyframes = 0;
    for (int t = 0; t < 50; ++t) {
        const auto evs = r.tick();
        for (const Json* e : collect(evs, "xray.model.tensors"))
            if (e->get("attributes")->get("part")->as_int() == 0) ++keyframes;
    }
    CHECK_EQ(keyframes, static_cast<std::size_t>(1));
}

TEST("collector: a different file mapped at the same address is unmapped then mapped (C15)") {
    Rig r("xray_same_base_a.gguf", 8, CollectorOptions{}, false);
    TestFile other("xray_same_base_b.gguf", 6, "_x");
    r.tick();
    r.fp->views[0] = {other.path, kViewBase, other.data.size(), 0};
    auto evs = r.tick();
    const std::size_t un = first_index(evs, "xray.model.unmapped");
    const std::size_t mp = first_index(evs, "xray.model.mapped");
    const std::size_t tb = first_index(evs, "xray.model.tensors");
    REQUIRE(un < evs.size());
    REQUIRE(mp < evs.size());
    REQUIRE(tb < evs.size());
    CHECK(un < mp);
    CHECK(mp < tb);
    CHECK_EQ(evs[un].get("attributes")->get("model_file")->str(), std::string("xray_same_base_a.gguf"));
    CHECK_EQ(evs[mp].get("attributes")->get("model_file")->str(), std::string("xray_same_base_b.gguf"));
    const auto tabs = collect(evs, "xray.model.tensors");
    REQUIRE(tabs.size() == 1);
    CHECK_EQ(tabs[0]->get("attributes")->get("table_seq")->as_int(), 1LL);
    const auto& rows = tabs[0]->get("attributes")->get("tensors")->items();
    REQUIRE(rows.size() == other.model.tensors.size());
    for (std::size_t i = 0; i < rows.size(); ++i) CHECK_EQ(rows[i].get("tensor")->str(), other.model.tensors[i].name);

    // The same file at another file offset is a new mapping too.
    r.fp->views[0] = {other.path, kViewBase, other.data.size() - 4096, 4096};
    evs = r.tick();
    const std::size_t un2 = first_index(evs, "xray.model.unmapped");
    const std::size_t mp2 = first_index(evs, "xray.model.mapped");
    CHECK(mp2 < evs.size());
    CHECK(un2 < mp2);
    CHECK((table_seqs(evs) == std::vector<long long>{1}));
}

TEST("collector: in a keyframe tick fault deltas precede the table and agree with its rows (C16)") {
    Rig r("xray_key_faults.gguf", 40, CollectorOptions{}, true);
    r.tick();
    r.fault(3, 4096);
    r.fault(30, 4096);
    r.fault(30, 8192);
    r.advance_s(60);
    const auto evs = r.tick();
    std::size_t last_fault = 0, first_table = evs.size();
    bool any_fault = false;
    for (std::size_t k = 0; k < evs.size(); ++k) {
        const std::string type = evs[k].get("event_type")->str();
        if (type == "xray.faults.tensors") {
            last_fault = k;
            any_fault = true;
        }
        if (type == "xray.model.tensors" && first_table == evs.size()) first_table = k;
    }
    REQUIRE(any_fault);
    REQUIRE(first_table < evs.size());
    CHECK(last_fault < first_table);
    const auto fe = fault_entries(r, evs);
    REQUIRE(fe.size() == 2);
    std::map<std::size_t, std::pair<long long, long long>> rows;  // index -> (total, bytes)
    for (const Json* t : collect(evs, "xray.model.tensors"))
        for (const auto& row : t->get("attributes")->get("tensors")->items())
            rows[r.index_of(row.get("tensor")->str())] = {row.get("hard_faults_total")->as_int(),
                                                           row.get("hard_fault_bytes_total")->as_int()};
    for (const auto& f : fe) {
        REQUIRE(rows.count(f.idx) == 1);
        CHECK_EQ(rows[f.idx].first, f.total);
        CHECK_EQ(rows[f.idx].second, f.bytes);
    }
    CHECK_EQ(rows[30].first, 2LL);
    CHECK_EQ(rows[30].second, 12288LL);
}

TEST("collector: a seeded script never lets a fresh main replay disagree with the truth (C17)") {
    constexpr std::size_t kCap = 128;
    constexpr std::size_t kNa = 40, kNb = 30;
    Rig r("xray_prop_a.gguf", kNa, CollectorOptions{}, true, kCap);
    r.add_second("xray_prop_b.gguf", kNb);
    std::uint64_t state = 0x2545F4914F6CDD1Dull;
    auto rnd = [&state](std::uint64_t n) {  // 64-bit LCG (Knuth MMIX constants), high bits
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return (state >> 33) % n;
    };
    std::vector<bool> res_a(kNa, false), res_b(kNb, false);
    std::vector<long long> faults_a(kNa, 0), faults_b(kNb, 0);
    bool b_mapped = true;
    std::size_t remaps = 0, rebuilt = 0;

    auto verify = [&](const std::vector<Json>& main_events, const std::vector<ModelState>& models,
                      const std::string& label, const GgufModel& g, const std::vector<bool>& res,
                      const std::vector<long long>& truth, bool mapped) {
        if (!mapped) {
            CHECK(!rebuild(main_events, label).has_value());  // the newest mapping of the name was unmapped
            return;
        }
        const ModelState* m = model_by_label(models, label);
        REQUIRE(m != nullptr);
        CHECK_EQ(newest_mapping(main_events, label), static_cast<long long>(m->mapping));
        const auto rb = rebuild(main_events, static_cast<long long>(m->mapping));
        REQUIRE(rb.has_value());  // the ring rule keeps a complete table in the replay
        ++rebuilt;
        bool pending = false;
        for (std::size_t i = 0; i < m->tensors.size(); ++i)
            if (m->fault_reported[i] != m->tensors[i].faults) pending = true;
        REQUIRE(rb->names.size() == g.tensors.size());
        for (std::size_t i = 0; i < g.tensors.size(); ++i) {
            CHECK_EQ(rb->names[i], g.tensors[i].name);
            CHECK(std::fabs(rb->ratio[i] - (res[i] ? 1.0 : 0.0)) < 0.05);
            REQUIRE(rb->total[i].has_value());
            REQUIRE(rb->bytes[i].has_value());
            if (!pending) {
                CHECK_EQ(*rb->total[i], truth[i]);
                CHECK_EQ(*rb->bytes[i], truth[i] * 4096);
            }
        }
    };

    for (int t = 0; t < 300; ++t) {
        const bool b_was_mapped = b_mapped;
        if (t > 0 && rnd(20) == 0) {  // unmap or map the second model again
            if (b_mapped) {
                r.unmap_second();
            } else {
                r.map_second();
                std::fill(faults_b.begin(), faults_b.end(), 0LL);
            }
            b_mapped = !b_mapped;
            ++remaps;
        }
        for (std::uint64_t k = rnd(4); k > 0; --k) {
            const std::size_t i = static_cast<std::size_t>(rnd(kNa));
            res_a[i] = !res_a[i];
            r.set_resident(i, res_a[i]);
        }
        for (std::uint64_t k = rnd(4); k > 0; --k) {
            const std::size_t i = static_cast<std::size_t>(rnd(kNb));
            res_b[i] = !res_b[i];
            r.set_resident_b(i, res_b[i]);
        }
        // Faults are stamped now on the tracer clock (before this iteration's tick) and
        // delivered by its drain, which is charged before the views are re-read. A fault
        // counts for a mapping only if stamped at or after the tick that first saw it: so A's
        // count from t = 1, and B's count only when B was already seen by the previous tick.
        // In a tick that maps B again its faults are stamped before the new mapping was seen
        // and are dropped (not added to the truth).
        if (t > 0)
            for (std::uint64_t k = rnd(4); k > 0; --k) {
                const std::size_t i = static_cast<std::size_t>(rnd(kNa));
                r.fault(i, 4096);
                ++faults_a[i];
            }
        if (t > 0 && b_mapped)
            for (std::uint64_t k = rnd(4); k > 0; --k) {
                const std::size_t i = static_cast<std::size_t>(rnd(kNb));
                r.fault_b(i, 4096);
                if (b_was_mapped) ++faults_b[i];
            }
        const std::uint64_t step = rnd(12);
        if (step == 0) r.advance_s(61);                                         // timed keyframe
        else if (step == 1 && r.now > 40000000000ull) r.now -= 20000000000ull;  // clock goes backwards
        else r.advance_s(step % 3);
        const auto evs = r.tick();
        check_budget(evs);
        const auto main_events = replay_main(r.hub);
        const auto models = r.c->models();
        verify(main_events, models, "xray_prop_a", r.model, res_a, faults_a, true);
        verify(main_events, models, "xray_prop_b", r.b->model, res_b, faults_b, b_mapped);
    }
    CHECK(remaps >= 4);   // the script did exercise re-mapping
    CHECK(rebuilt > 300);  // the second model was rebuilt too, not only the first
}

// ---- Fault charging order, the half-ring rule, and repeated state events ----------

TEST("collector: faults of a view replaced at the same address are not charged to the new view") {
    Rig r("xray_swap_x.gguf", 8, CollectorOptions{}, true);
    TestFile y("xray_swap_y.gguf", 6, "_y");
    r.tick();
    // Faults on X during the interval in which X is replaced by Y at the same base.
    r.fault(2, 4096);
    r.fault(5, 4096);
    r.fp->views[0] = {y.path, kViewBase, y.data.size(), 0};
    auto evs = r.tick();
    const std::size_t un = first_index(evs, "xray.model.unmapped");
    const std::size_t mp = first_index(evs, "xray.model.mapped");
    const std::size_t tb = first_index(evs, "xray.model.tensors");
    REQUIRE(un < evs.size());
    REQUIRE(mp < evs.size());
    REQUIRE(tb < evs.size());
    CHECK(un < mp);
    CHECK(mp < tb);
    CHECK_EQ(evs[un].get("attributes")->get("model_file")->str(), std::string("xray_swap_x.gguf"));
    CHECK_EQ(evs[mp].get("attributes")->get("model_file")->str(), std::string("xray_swap_y.gguf"));
    const auto tabs = collect(evs, "xray.model.tensors");
    REQUIRE(tabs.size() == 1);
    for (const auto& row : tabs[0]->get("attributes")->get("tensors")->items()) {
        REQUIRE(row.get("hard_faults_total") != nullptr);
        CHECK_EQ(row.get("hard_faults_total")->as_int(), 0LL);
        CHECK_EQ(row.get("hard_fault_bytes_total")->as_int(), 0LL);
    }
    for (const Json* e : collect(evs, "xray.faults.tensors"))
        for (const auto& f : e->get("attributes")->get("tensors")->items())
            for (const auto& t : y.model.tensors) CHECK(f.get("tensor")->str() != t.name);
    CHECK(none(evs, "xray.faults.tensors"));  // X's faults (charged to X before it went) left with X

    r.ft->queue(kViewBase + y.model.tensors[1].file_offset + 10, 4096, r.ft->clock);
    evs = r.tick();
    const auto ft = collect(evs, "xray.faults.tensors");
    REQUIRE(ft.size() == 1);
    const auto& entries = ft[0]->get("attributes")->get("tensors")->items();
    REQUIRE(entries.size() == 1);
    CHECK_EQ(entries[0].get("tensor")->str(), y.model.tensors[1].name);
    CHECK_EQ(entries[0].get("hard_faults")->as_int(), 1LL);
    CHECK_EQ(entries[0].get("hard_faults_total")->as_int(), 1LL);
}

TEST("collector: an idle model keeps a complete table while another is re-mapped every tick (R1)") {
    constexpr std::size_t kCap = 64;
    CollectorOptions opts;
    opts.table_interval_s = 0;
    Rig r("xray_r1_a.gguf", 8, opts, true, kCap);  // A: 1 part, idle
    r.add_second("xray_r1_b.gguf", 240);           // B: 10 parts, re-mapped every other tick
    r.set_resident(3, true);
    std::vector<Json> main_events;
    std::vector<std::size_t> per_tick;
    auto run = [&](const std::vector<Json>& evs) {
        check_budget(evs);
        const auto mains = main_only(evs);
        per_tick.push_back(mains.size());
        main_events.insert(main_events.end(), mains.begin(), mains.end());
    };
    run(r.tick());
    r.fault(4, 4096);
    run(r.tick());
    bool b_mapped = true;
    constexpr int kTicks = 600;  // B's tables alone fill the 64-event ring dozens of times
    for (int t = 0; t < kTicks; ++t) {
        if (b_mapped) r.unmap_second();
        else r.map_second();
        b_mapped = !b_mapped;
        run(r.tick());
        const auto rb = rebuild(replay_main(r.hub), "xray_r1_a");
        REQUIRE(rb.has_value());
        REQUIRE(rb->ratio.size() == 8);
        for (std::size_t i = 0; i < 8; ++i) {
            CHECK(std::fabs(rb->ratio[i] - (i == 3 ? 1.0 : 0.0)) < 0.05);
            REQUIRE(rb->total[i].has_value());
            CHECK_EQ(*rb->total[i], i == 4 ? 1LL : 0LL);
        }
    }
    const auto starts = keyframe_seqs(main_events, "xray_r1_a");
    CHECK(starts.size() >= 3);                                     // A is being re-keyed
    CHECK(starts.size() < static_cast<std::size_t>(kTicks) / 3);  // but far from every tick
    check_spacing(starts, kCap / 2, per_tick);
}

TEST("collector: a quiet system emits nothing on main and never re-keys (R2)") {
    CollectorOptions opts;
    opts.table_interval_s = 0;
    Rig r("xray_quiet.gguf", 8, opts, true, 64);
    CHECK((table_seqs(r.tick()) == std::vector<long long>{1}));
    for (int t = 0; t < 200; ++t) CHECK(main_only(r.tick()).empty());
    const auto models = r.c->models();
    REQUIRE(models.size() == 1);
    CHECK_EQ(models[0].table_seq, static_cast<std::uint64_t>(1));
}

TEST("collector: a fault total survives many wraps of the main ring (R3)") {
    constexpr std::size_t kCap = 64;
    CollectorOptions opts;
    opts.table_interval_s = 0;
    Rig r("xray_wrap_totals.gguf", 8, opts, true, kCap);
    r.tick();
    r.fault(5, 4096);
    r.tick();
    bool on = false;
    const std::uint64_t first_next = r.hub.window(Stream::main).next;
    for (int t = 0; t < 1000; ++t) {
        on = !on;
        r.set_resident(0, on);  // one changed event per tick
        r.tick();
        const auto rb = rebuild(replay_main(r.hub), "xray_wrap_totals");
        REQUIRE(rb.has_value());
        for (std::size_t i = 0; i < 8; ++i) {
            REQUIRE(rb->total[i].has_value());
            CHECK_EQ(*rb->total[i], i == 5 ? 1LL : 0LL);
            CHECK_EQ(*rb->bytes[i], i == 5 ? 4096LL : 0LL);
        }
        CHECK(std::fabs(rb->ratio[0] - (on ? 1.0 : 0.0)) < 0.05);
    }
    CHECK(r.hub.window(Stream::main).next - first_next >= 10 * kCap);  // the ring really wrapped
}

TEST("collector: table rows ahead of a fault backlog give exact totals through the consumer rule (R4)") {
    CollectorOptions opts;
    opts.max_fault_events_per_tick = 1;  // 32 deltas per tick
    Rig r("xray_rows_ahead.gguf", 70, opts, true);
    r.tick();
    for (std::size_t i = 0; i < 70; ++i) r.fault(i, 4096);
    r.advance_s(60);
    bool backlog = true;
    for (int t = 0; t < 4; ++t) {
        const auto evs = r.tick();
        if (t == 0) CHECK((table_seqs(evs) == std::vector<long long>{2, 2, 2}));  // keyframe tick
        const auto rb = rebuild(replay_main(r.hub), "xray_rows_ahead");
        REQUIRE(rb.has_value());
        REQUIRE(rb->total.size() == 70);
        for (std::size_t i = 0; i < 70; ++i) {
            REQUIRE(rb->total[i].has_value());
            CHECK_EQ(*rb->total[i], 1LL);  // not 2: later deltas carry totals, not increments
            CHECK_EQ(*rb->bytes[i], 4096LL);
        }
        const auto models = r.c->models();
        REQUIRE(models.size() == 1);
        bool pending = false;
        for (std::size_t i = 0; i < 70; ++i)
            if (models[0].fault_reported[i] != models[0].tensors[i].faults) pending = true;
        if (t == 0) CHECK(pending);  // the rows really were ahead of the deltas
        backlog = pending;
    }
    CHECK(!backlog);  // 32 + 32 + 6: drained by the third tick
}

TEST("collector: xray.attached and xray.fault_tracing are repeated, unchanged, once per half ring") {
    constexpr std::size_t kCap = 64;
    CollectorOptions opts;
    opts.table_interval_s = 0;
    Rig r("xray_state_resend.gguf", 8, opts, true, kCap);
    std::vector<Json> main_events;
    bool on = false;
    for (int t = 0; t < 300; ++t) {
        if (t > 0) {
            on = !on;
            r.set_resident(0, on);  // steady change traffic
        }
        const auto mains = main_only(r.tick());
        main_events.insert(main_events.end(), mains.begin(), mains.end());
        const auto replay = replay_main(r.hub);
        CHECK(first_index(replay, "xray.attached") < replay.size());
        CHECK(first_index(replay, "xray.fault_tracing") < replay.size());
    }
    for (const char* type : {"xray.attached", "xray.fault_tracing"}) {
        const auto sends = collect(main_events, type);
        REQUIRE(sends.size() >= 3);
        const std::string first = sends[0]->get("attributes")->dump();
        for (std::size_t k = 1; k < sends.size(); ++k) {
            CHECK_EQ(sends[k]->get("attributes")->dump(), first);
            const long long gap = sends[k]->get("sequence")->as_int() - sends[k - 1]->get("sequence")->as_int();
            CHECK(gap >= static_cast<long long>(kCap / 2));
        }
    }
}

// ---- Mapping ids and fault timestamps --------------------------------------------

namespace {

// A directory for one test, removed with its contents on destruction.
struct TestDir {
    std::string path;
    explicit TestDir(std::string p) : path(std::move(p)) {
        std::error_code ec;
        std::filesystem::create_directories(path, ec);
        if (ec) throw check::Abort("cannot create directory " + path);
    }
    TestDir(const TestDir&) = delete;
    TestDir& operator=(const TestDir&) = delete;
    ~TestDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

// The mapping attribute of a model event; -1 (and a recorded failure) when it is missing.
long long mapping_of(const Json& e) {
    const Json* m = e.get("attributes")->get("mapping");
    if (!m) {
        check::fail(__FILE__, __LINE__, e.get("event_type")->str() + " names a model but has no mapping");
        return -1;
    }
    return m->as_int();
}

bool names_model(const Json& e) {
    const Json* a = e.get("attributes");
    return a && a->get("model") != nullptr;
}

long long sample_attr(const std::vector<Json>& evs, const char* type, const char* attr) {
    const Json* e = find(evs, type);
    if (!e) throw check::Abort(std::string("no ") + type);
    const Json* v = e->get("attributes")->get(attr);
    if (!v) throw check::Abort(std::string(type) + " has no " + attr);
    return v->as_int();
}

}  // namespace

TEST("collector: two models with the same basename are told apart by mapping (T1)") {
    TestDir d1("xray_t1_d1"), d2("xray_t1_d2");
    Rig r("xray_t1_d1/xray_twin.gguf", 30, CollectorOptions{}, true);  // A: 30 tensors, 15 layers
    r.add_second("xray_t1_d2/xray_twin.gguf", 20, "");                  // B: the first 20 of the same names
    REQUIRE(r.b->model.tensors.size() == 20);
    for (std::size_t i = 0; i < 20; ++i) REQUIRE(r.b->model.tensors[i].name == r.model.tensors[i].name);
    for (std::size_t i = 0; i < 10; ++i) r.set_resident(i, true);     // A: 0..9 resident
    for (std::size_t i = 10; i < 20; ++i) r.set_resident_b(i, true);  // B: 10..19 resident
    std::vector<Json> all;
    auto run = [&] {
        const auto evs = r.tick();
        check_budget(evs);
        all.insert(all.end(), evs.begin(), evs.end());
    };
    run();
    r.fault(3, 4096);
    r.fault(3, 4096);
    r.fault(25, 4096);  // a tensor only A has
    r.fault_b(3, 8192);
    run();
    r.set_resident(0, false);
    r.set_resident_b(0, true);
    run();

    const auto models = r.c->models();
    REQUIRE(models.size() == 2);
    const ModelState& ma = models[0].view.base == kViewBase ? models[0] : models[1];
    const ModelState& mb = models[0].view.base == kViewBase ? models[1] : models[0];
    REQUIRE(ma.view.base == kViewBase);
    REQUIRE(mb.view.base == kViewBaseB);
    CHECK_EQ(ma.label, mb.label);  // the names really are the same
    const long long ida = static_cast<long long>(ma.mapping), idb = static_cast<long long>(mb.mapping);
    CHECK(ida > 0);
    CHECK(idb > 0);
    CHECK(ida != idb);

    std::map<long long, std::set<std::string>> types;  // mapping -> event types carrying it
    for (const auto& e : all) {
        if (!names_model(e)) continue;
        const Json* a = e.get("attributes");
        const std::string type = e.get("event_type")->str();
        const long long id = mapping_of(e);
        CHECK(id == ida || id == idb);
        types[id].insert(type);
        CHECK_EQ(a->get("model_file")->str(), std::string("xray_twin.gguf"));
        if (type == "xray.model.mapped" || type == "xray.model.tensors")
            CHECK_EQ(a->get("tensor_count")->as_int(), id == ida ? 30LL : 20LL);
        if (type == "xray.residency.sample") CHECK_EQ(a->get("layer_count")->as_int(), id == ida ? 15LL : 10LL);
        if (type == "xray.faults.tensors")
            for (const auto& f : a->get("tensors")->items()) {
                const std::string name = f.get("tensor")->str();
                if (name == r.model.tensors[25].name) CHECK_EQ(id, ida);  // A's fault is never B's
                if (name == r.model.tensors[3].name) {
                    CHECK_EQ(f.get("hard_faults_total")->as_int(), id == ida ? 2LL : 1LL);
                    CHECK_EQ(f.get("hard_fault_bytes_total")->as_int(), 8192LL);  // 2 x 4096 on A, 1 x 8192 on B
                }
            }
    }
    for (const long long id : {ida, idb})
        for (const char* type : {"xray.model.mapped", "xray.model.tensors", "xray.tensors.changed", "xray.faults.tensors",
                                 "xray.residency.sample", "xray.faults.sample"})
            CHECK(types[id].count(type) == 1);

    const auto main_events = replay_main(r.hub);
    const auto ra = rebuild(main_events, ida);
    const auto rb = rebuild(main_events, idb);
    REQUIRE(ra.has_value());
    REQUIRE(rb.has_value());
    REQUIRE(ra->names.size() == 30);
    REQUIRE(rb->names.size() == 20);
    for (std::size_t i = 0; i < 30; ++i) {
        CHECK(std::fabs(ra->ratio[i] - (i >= 1 && i < 10 ? 1.0 : 0.0)) < 0.05);
        REQUIRE(ra->total[i].has_value());
        CHECK_EQ(*ra->total[i], i == 3 ? 2LL : i == 25 ? 1LL : 0LL);
        CHECK_EQ(*ra->bytes[i], i == 3 ? 8192LL : i == 25 ? 4096LL : 0LL);
    }
    for (std::size_t i = 0; i < 20; ++i) {
        CHECK(std::fabs(rb->ratio[i] - (i == 0 || i >= 10 ? 1.0 : 0.0)) < 0.05);
        REQUIRE(rb->total[i].has_value());
        CHECK_EQ(*rb->total[i], i == 3 ? 1LL : 0LL);
        CHECK_EQ(*rb->bytes[i], i == 3 ? 8192LL : 0LL);
    }
}

TEST("collector: every re-map gets a new mapping id, never reused (T2)") {
    Rig r("xray_t2_remap.gguf", 8, CollectorOptions{}, true);
    TestFile other("xray_t2_other.gguf", 6, "_o");
    std::vector<long long> mapped_ids;
    long long current = -1;  // the mapping the main stream says is at kViewBase
    auto step = [&](const std::vector<Json>& evs) {
        for (const auto& e : evs) {
            if (!names_model(e) || !is_main_stream(e)) continue;
            const std::string type = e.get("event_type")->str();
            const long long id = mapping_of(e);
            if (type == "xray.model.unmapped") {
                CHECK_EQ(id, current);
                current = -1;
            } else if (type == "xray.model.mapped") {
                CHECK_EQ(current, -1LL);
                current = id;
                mapped_ids.push_back(id);
            } else {
                CHECK_EQ(id, current);
            }
        }
        const auto models = r.c->models();
        for (const auto& e : evs)  // samples carry the mapping the collector holds now
            if (names_model(e) && !is_main_stream(e)) {
                REQUIRE(models.size() == 1);
                CHECK_EQ(mapping_of(e), static_cast<long long>(models[0].mapping));
            }
    };
    step(r.tick());
    for (int k = 0; k < 40; ++k) {
        switch (k % 4) {
        case 0: r.fp->views.clear(); break;                                                  // unmapped
        case 1: r.fp->views.push_back({r.path, kViewBase, r.data.size(), 0}); break;         // the same path again
        case 2: r.fp->views[0] = {r.path, kViewBase, r.data.size() - 4096, 4096}; break;     // same base, other offset
        default: r.fp->views[0] = {other.path, kViewBase, other.data.size(), 0}; break;      // same base, other file
        }
        step(r.tick());
    }
    CHECK_EQ(mapped_ids.size(), static_cast<std::size_t>(31));  // the first map + 3 per round of 4
    const std::set<long long> distinct(mapped_ids.begin(), mapped_ids.end());
    CHECK_EQ(distinct.size(), mapped_ids.size());
    for (std::size_t k = 1; k < mapped_ids.size(); ++k) CHECK(mapped_ids[k] > mapped_ids[k - 1]);
}

TEST("collector: a late fault of a replaced view is dropped, a late fault of the current view counts (T3)") {
    Rig r("xray_t3_x.gguf", 8, CollectorOptions{}, true);
    TestFile y("xray_t3_y.gguf", 6, "_y");
    r.tick();  // X seen
    // Where X's fault lands in Y at the same base: charging by address alone would hit Y.
    const std::uint64_t off = r.model.tensors[2].file_offset + 10;
    std::size_t yi = y.model.tensors.size();
    for (std::size_t i = 0; i < y.model.tensors.size(); ++i)
        if (off >= y.model.tensors[i].file_offset && off < y.model.tensors[i].file_offset + y.model.tensors[i].bytes) yi = i;
    REQUIRE(yi < y.model.tensors.size());

    r.fault(2, 4096, 1);  // happens while X is mapped (t1), delivered one tick late
    r.fp->views[0] = {y.path, kViewBase, y.data.size(), 0};
    auto evs = r.tick();  // X unmapped, Y seen (t2 > t1); X's fault still in flight
    CHECK(find(evs, "xray.model.mapped") != nullptr);
    CHECK(none(evs, "xray.faults.tensors"));
    auto models = r.c->models();
    REQUIRE(models.size() == 1);
    const long long idy = static_cast<long long>(models[0].mapping);

    r.ft->clock += 1000;  // Y takes a fault after it was seen; delivered one tick late too
    r.ft->queue(kViewBase + y.model.tensors[1].file_offset + 10, 8192, r.ft->clock, 1);
    evs = r.tick();  // X's fault arrives: stamped before Y was seen, so dropped
    CHECK(none(evs, "xray.faults.tensors"));
    CHECK_EQ(sample_attr(evs, "xray.faults.sample", "hard_faults"), 0LL);
    CHECK_EQ(sample_attr(evs, "xray.faults.sample", "dropped_before_seen"), 1LL);
    models = r.c->models();
    REQUIRE(models.size() == 1);
    CHECK_EQ(models[0].tensors[yi].faults, static_cast<std::uint64_t>(0));

    evs = r.tick();  // Y's own late fault arrives: counted
    const auto ft = collect(evs, "xray.faults.tensors");
    REQUIRE(ft.size() == 1);
    CHECK_EQ(mapping_of(*ft[0]), idy);
    const auto& entries = ft[0]->get("attributes")->get("tensors")->items();
    REQUIRE(entries.size() == 1);
    CHECK_EQ(entries[0].get("tensor")->str(), y.model.tensors[1].name);
    CHECK_EQ(entries[0].get("hard_faults_total")->as_int(), 1LL);
    CHECK_EQ(entries[0].get("hard_fault_bytes_total")->as_int(), 8192LL);
    CHECK_EQ(sample_attr(evs, "xray.faults.sample", "dropped_before_seen"), 1LL);

    r.advance_s(60);  // a keyframe of Y: its rows hold Y's own fault and nothing of X's
    evs = r.tick();
    const auto tabs = collect(evs, "xray.model.tensors");
    REQUIRE(tabs.size() == 1);
    const auto& rows = tabs[0]->get("attributes")->get("tensors")->items();
    REQUIRE(rows.size() == y.model.tensors.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        REQUIRE(rows[i].get("hard_faults_total") != nullptr);
        CHECK_EQ(rows[i].get("hard_faults_total")->as_int(), i == 1 ? 1LL : 0LL);
    }
}

TEST("collector: a fault stamped before X-ray first saw the mapping is not counted (T3)") {
    Rig r("xray_t3_before.gguf", 8, CollectorOptions{}, true);
    r.fault(4, 4096, 1);  // stamped before the first tick sees the model, delivered by the second drain
    r.tick();             // the model is seen 1 ms later
    r.fault(6, 4096);     // stamped after: counts; delivered by the same drain as the one above
    const auto evs = r.tick();
    CHECK((fault_indices(r, evs) == std::vector<std::size_t>{6}));
    CHECK_EQ(sample_attr(evs, "xray.faults.sample", "hard_faults"), 1LL);
    CHECK_EQ(sample_attr(evs, "xray.faults.sample", "dropped_before_seen"), 1LL);
}

TEST("collector: a tracer attached after a mapping was seen counts faults from the attach on") {
    Rig r("xray_t3_attach.gguf", 8, CollectorOptions{}, false);
    r.tick();  // seen without a tracer
    auto t = std::make_unique<FakeTracer>();
    FakeTracer* ft = t.get();
    ft->clock = 5000000000ull;
    const std::uint64_t early = ft->clock - 1;
    r.c->set_fault_tracer(std::move(t), "on");
    ft->queue(kViewBase + r.model.tensors[2].file_offset + 10, 4096, early);      // before the attach
    ft->queue(kViewBase + r.model.tensors[3].file_offset + 10, 4096, ft->clock);  // at the attach
    const auto evs = r.tick();
    CHECK((fault_indices(r, evs) == std::vector<std::size_t>{3}));
    CHECK_EQ(sample_attr(evs, "xray.faults.sample", "dropped_before_seen"), 1LL);
}

TEST("collector test helper: has_complete_table requires the rows to add up to tensor_count (T4)") {
    auto part = [](long long mapping, long long seq, long long p, long long parts, long long count, std::size_t rows) {
        Json a = Json::object();
        a.set("model", "m");
        a.set("model_file", "m.gguf");
        a.set("mapping", mapping);
        a.set("table_seq", seq);
        a.set("part", p);
        a.set("parts", parts);
        a.set("tensor_count", count);
        Json ts = Json::array();
        for (std::size_t k = 0; k < rows; ++k) {
            Json t = Json::object();
            t.set("tensor", "t" + std::to_string(k));
            ts.push(std::move(t));
        }
        a.set("tensors", std::move(ts));
        Json e = Json::object();
        e.set("event_type", "xray.model.tensors");
        e.set("attributes", std::move(a));
        return e;
    };
    CHECK(has_complete_table({part(1, 1, 0, 2, 30, 24), part(1, 1, 1, 2, 30, 6)}, 64));
    CHECK(!has_complete_table({part(1, 1, 0, 2, 30, 24), part(1, 1, 1, 2, 30, 5)}, 64));   // a row short
    CHECK(!has_complete_table({part(1, 1, 0, 2, 30, 24), part(1, 1, 0, 2, 30, 24)}, 64));  // part 0 twice
    CHECK(!has_complete_table({part(1, 1, 0, 2, 30, 24), part(2, 1, 1, 2, 30, 6)}, 64));   // two mappings
    CHECK(!has_complete_table({part(1, 1, 0, 2, 30, 24), part(1, 1, 1, 2, 30, 6)}, 1));    // only the last fits
}

TEST("collector: late delivery across re-maps never lets a fresh replay disagree with the truth (C17b)") {
    constexpr std::size_t kCap = 128;
    constexpr std::size_t kNa = 16, kNb = 12;
    Rig r("xray_late_a.gguf", kNa, CollectorOptions{}, true, kCap);
    r.add_second("xray_late_b.gguf", kNb);
    TestFile cf("xray_late_c.gguf", kNb, "_c");  // swapped in at B's base; same layout as B
    std::uint64_t state = 0x9E3779B97F4A7C15ull;
    auto rnd = [&state](std::uint64_t n) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return (state >> 33) % n;
    };
    struct InFlight {
        int at;       // iteration that queued it (stamped before that iteration's tick)
        int deliver;  // tick whose drain returns it
        bool on_b;
        std::size_t idx;
        std::uint64_t gen;  // the B mapping current when it happened
        bool eligible;      // stamped at or after that mapping was first seen
    };
    std::vector<InFlight> flight;
    std::vector<long long> truth_a(kNa, 0), truth_b(kNb, 0);
    bool b_mapped = true, b_is_c = false;
    std::uint64_t gen = 1;
    long long dropped = 0;
    std::size_t remaps = 0, late_counted = 0, stale_dropped = 0;
    auto set_b_view = [&](bool on, bool is_c) {
        for (auto it = r.fp->views.begin(); it != r.fp->views.end(); ++it)
            if (it->base == kViewBaseB) {
                r.fp->views.erase(it);
                break;
            }
        if (on) r.fp->views.push_back({is_c ? cf.path : r.b->path, kViewBaseB, is_c ? cf.data.size() : r.b->data.size(), 0});
    };

    for (int t = 0; t < 200; ++t) {
        // This tick's drain is charged against the mappings the previous tick left.
        const bool charge_b = b_mapped;
        const std::uint64_t charge_gen = gen;
        bool created = false;
        if (t > 0 && rnd(5) == 0) {
            if (!b_mapped) {
                b_mapped = true;
                created = true;
            } else if (rnd(2) == 0) {
                b_mapped = false;
            } else {
                b_is_c = !b_is_c;  // same base, other file
                created = true;
            }
            if (created) {
                ++gen;
                std::fill(truth_b.begin(), truth_b.end(), 0LL);
            }
            set_b_view(b_mapped, b_is_c);
            ++remaps;
        }
        if (t > 0)
            for (std::uint64_t k = rnd(3); k > 0; --k) {
                const std::size_t i = static_cast<std::size_t>(rnd(kNa));
                const std::size_t later = static_cast<std::size_t>(rnd(3));
                r.fault(i, 4096, later);
                flight.push_back({t, t + static_cast<int>(later), false, i, 0, true});
            }
        if (t > 0 && b_mapped)  // also in the tick that maps or swaps B: those are stamped before it is seen
            for (std::uint64_t k = rnd(3); k > 0; --k) {
                const std::size_t i = static_cast<std::size_t>(rnd(kNb));
                const std::size_t later = static_cast<std::size_t>(rnd(3));
                r.fault_b(i, 4096, later);
                flight.push_back({t, t + static_cast<int>(later), true, i, gen, !created});
            }
        // Settle what this tick's drain returns, after this iteration's faults are queued (a fault
        // with later == 0 is drained by this very tick), against the mappings captured above.
        for (auto it = flight.begin(); it != flight.end();) {
            if (it->deliver != t) {
                ++it;
                continue;
            }
            const bool late = it->deliver > it->at;
            if (!it->on_b) {
                ++truth_a[it->idx];
                if (late) ++late_counted;
            } else if (charge_b) {
                if (it->gen > charge_gen) {
                    // Happened on a view that replaced B in this iteration, before this tick saw it:
                    // by its stamp it belongs to the outgoing mapping, which goes away in this tick.
                } else if (it->eligible && it->gen == charge_gen) {
                    // Charged to the mapping held before this tick. If this iteration replaced it,
                    // that mapping goes away in this tick and the new one starts from zero.
                    if (gen == charge_gen) {
                        ++truth_b[it->idx];
                        if (late) ++late_counted;
                    }
                } else {
                    ++dropped;  // inside the B view the collector holds, stamped before it was seen
                    ++stale_dropped;
                }
            }  // no B view held: the address is in no mapping and is ignored
            it = flight.erase(it);
        }
        const auto evs = r.tick();
        check_budget(evs);
        CHECK_EQ(sample_attr(evs, "xray.faults.sample", "dropped_before_seen"), dropped);

        const auto main_events = replay_main(r.hub);
        const auto models = r.c->models();
        const ModelState* ma = model_by_label(models, "xray_late_a");
        REQUIRE(ma != nullptr);
        const ModelState* mb = nullptr;
        for (const auto& m : models)
            if (m.view.base == kViewBaseB) mb = &m;
        REQUIRE((mb != nullptr) == b_mapped);
        struct Side {
            const ModelState* m;
            const GgufModel* g;
            const std::vector<long long>* truth;
        };
        std::vector<Side> sides;
        sides.push_back({ma, &r.model, &truth_a});
        if (mb) sides.push_back({mb, b_is_c ? &cf.model : &r.b->model, &truth_b});
        for (const auto& s : sides) {
            for (std::size_t i = 0; i < s.g->tensors.size(); ++i)
                CHECK_EQ(static_cast<long long>(s.m->tensors[i].faults), (*s.truth)[i]);  // charging is exact
            const auto rb = rebuild(main_events, static_cast<long long>(s.m->mapping));
            REQUIRE(rb.has_value());
            REQUIRE(rb->names.size() == s.g->tensors.size());
            bool pending = false;
            for (std::size_t i = 0; i < s.m->tensors.size(); ++i)
                if (s.m->fault_reported[i] != s.m->tensors[i].faults) pending = true;
            for (std::size_t i = 0; i < s.g->tensors.size(); ++i) {
                CHECK_EQ(rb->names[i], s.g->tensors[i].name);
                REQUIRE(rb->total[i].has_value());
                if (!pending) CHECK_EQ(*rb->total[i], (*s.truth)[i]);
            }
        }
    }
    CHECK(remaps >= 10);
    CHECK(late_counted >= 5);  // late faults of a live mapping were counted
    CHECK(stale_dropped >= 3);  // and faults from before a mapping was seen were dropped
}

TEST("collector: M10-05 bounds PageMap query span to tensor end and rejects oversized query_pages") {
    // Part 1: A sparse .gguf file with small tensors and a 1 GiB logical tail must only query up to tensor end.
    const std::string path = "xray_m1005_sparse.gguf";
    const auto data = testgguf::build(page_tensors(2), 4096);
    REQUIRE(testgguf::write(path, data));
    const std::uint64_t sparse_size = 1ull << 30;  // 1 GiB logical size, ~12 KiB on disk
#if defined(_WIN32)
    {
        HANDLE h = CreateFileA(path.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        REQUIRE(h != INVALID_HANDLE_VALUE);
        DWORD br = 0;
        DeviceIoControl(h, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &br, nullptr);
        LARGE_INTEGER li{};
        li.QuadPart = static_cast<LONGLONG>(sparse_size);
        REQUIRE(SetFilePointerEx(h, li, nullptr, FILE_BEGIN) != 0);
        REQUIRE(SetEndOfFile(h) != 0);
        CloseHandle(h);
    }
#else
    REQUIRE(truncate(path.c_str(), static_cast<off_t>(sparse_size)) == 0);
#endif
    {
        auto fake = std::make_unique<FakeProbe>();
        FakeProbe* fp = fake.get();
        fp->fail_query_above = 1ull << 20;  // refuse huge unguarded queries without OOMing the test
        fp->views.push_back({path, kViewBase, sparse_size, 0});
        fp->flags.assign(16, kResident);
        TelemetryHub hub(make_identity("test"), 64);
        CollectorOptions opts;
        opts.min_model_bytes = 0;
        Collector c(std::move(fake), &hub, opts);
        REQUIRE(c.tick());
        CHECK(fp->last_query_bytes > 0);
        CHECK(fp->last_query_bytes <= data.size());
        const auto ms = c.models();
        REQUIRE(ms.size() == 1);
        CHECK(ms[0].measured);
    }
    std::remove(path.c_str());

    // Part 2: Direct Probe::query_pages must reject huge spans and overflow without large allocations or std::bad_alloc.
    std::string err;
    auto probe = open_probe(self_pid(), err);
    REQUIRE(probe != nullptr);
    {
        PageMap pm;
        bool ok = true;
        bool threw = false;
        std::size_t max_alloc = 0;
        {
            check::AllocTracker tr;
            try {
                ok = probe->query_pages(0x10000, 128ull << 30, pm, err);  // 128 GiB exceeds cap
            } catch (const std::bad_alloc&) {
                threw = true;
            }
            max_alloc = tr.max_single();
        }
        CHECK(!threw);
        CHECK(!ok);
        CHECK(max_alloc < 4096u);
    }
    {
        PageMap pm;
        bool ok = true;
        bool threw = false;
        try {
            ok = probe->query_pages(std::numeric_limits<std::uint64_t>::max() - 1024, 4096, pm, err);
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        CHECK(!threw);
        CHECK(!ok);
    }
}

TEST("collector: M10-07 rejects reparse/junction and non-disk mapped gguf files and filters find_processes by owner") {
    const std::string real_dir = "xray_m1007_real";
    const std::string link_dir = "xray_m1007_link";
    const std::string real_file = real_dir + "/secret.gguf";
    const std::string link_file = link_dir + "/secret.gguf";

    struct Cleanup {
        std::string rf, rd, ld;
        ~Cleanup() {
            std::remove(rf.c_str());
#if defined(_WIN32)
            RemoveDirectoryA(ld.c_str());
            RemoveDirectoryA(rd.c_str());
#else
            unlink(ld.c_str());
            rmdir(rd.c_str());
#endif
        }
    } cleanup{real_file, real_dir, link_dir};

    std::error_code ec;
    std::filesystem::create_directory(real_dir, ec);
    const auto data = testgguf::build(page_tensors(1), 4096);
    REQUIRE(testgguf::write(real_file, data));

    bool made_link = false;
#if defined(_WIN32)
    RemoveDirectoryA(link_dir.c_str());
    const std::string cmd = "cmd /c mklink /J " + link_dir + " " + real_dir + " >nul 2>&1";
    made_link = (std::system(cmd.c_str()) == 0);
#else
    unlink(link_dir.c_str());
    made_link = (symlink(real_dir.c_str(), link_dir.c_str()) == 0);
#endif
    REQUIRE(made_link);

    // Collector must reject a mapped .gguf path traversing a junction/symlink.
    {
        auto fake = std::make_unique<FakeProbe>();
        fake->views.push_back({link_file, kViewBase, data.size(), 0});
        TelemetryHub hub(make_identity("test"), 64);
        Cursor cur = hub.subscribe("", false);
        CollectorOptions opts;
        opts.min_model_bytes = 0;
        Collector c(std::move(fake), &hub, opts);
        REQUIRE(c.tick());
        CHECK(c.models().empty());
        const auto evs = drain_events(hub, cur);
        CHECK(find(evs, "xray.model.unreadable") != nullptr);
    }

    // Positive control: the real non-junction path still attaches normally.
    {
        auto fake = std::make_unique<FakeProbe>();
        fake->views.push_back({real_file, kViewBase, data.size(), 0});
        fake->flags.assign(4, 0);
        TelemetryHub hub(make_identity("test"), 64);
        CollectorOptions opts;
        opts.min_model_bytes = 0;
        Collector c(std::move(fake), &hub, opts);
        REQUIRE(c.tick());
        CHECK_EQ(c.models().size(), static_cast<std::size_t>(1));
    }

#if defined(_WIN32)
    // Non-disk device path must be rejected cleanly.
    {
        GgufError err;
        CHECK(!read_gguf("\\\\.\\NUL", err).has_value());
        CHECK(err.message.find("regular disk file") != std::string::npos);
    }
    // find_processes must match own process and exclude other-user/SYSTEM processes (services.exe).
    {
        const auto mine = find_processes("xray_tests");
        CHECK(std::find(mine.begin(), mine.end(), self_pid()) != mine.end());
        const auto sys = find_processes("services");
        CHECK(sys.empty());
    }
#endif
}

TEST("collector: M10-08 isolates ETW session names, filters foreign PIDs, and surfaces dead tracer") {
    // Part 1: Per-PID ETW session names prevent cross-instance session kill.
    const std::wstring s1 = etw_session_name(1234);
    const std::wstring s2 = etw_session_name(5678);
    CHECK(s1 != s2);
    CHECK(s1.find(L"1234") != std::wstring::npos);
    CHECK(s2.find(L"5678") != std::wstring::npos);

    // Part 2: A foreign valid PID must NOT match through a recycled TID; a header carrying no
    // specific user process (unknown 0xFFFFFFFF, Idle 0, System 4) falls back to the TID.
    CHECK(etw_fault_matches_target(1000, 1000, false));
    CHECK(etw_fault_matches_target(0xFFFFFFFFu, 1000, true));
    CHECK(etw_fault_matches_target(4, 1000, true));
    CHECK(etw_fault_matches_target(0, 1000, true));
    CHECK(!etw_fault_matches_target(2000, 1000, true));  // valid foreign PID + recycled TID -> reject
    CHECK(!etw_fault_matches_target(2000, 1000, false));
    CHECK(!etw_fault_matches_target(0xFFFFFFFFu, 1000, false));

    // Part 3: Collector detects a stopped/failed tracer instead of emitting silent zeros.
    Rig r("xray_m1008_dead.gguf", 4, CollectorOptions{}, true);
    auto evs = r.tick();
    CHECK_EQ(r.c->fault_status(), std::string("on"));
    CHECK(find(evs, "xray.faults.sample") != nullptr);
    const auto tabs1 = collect(evs, "xray.model.tensors");
    REQUIRE(tabs1.size() == 1);
    CHECK(tabs1[0]->get("attributes")->get("tensors")->items()[0].get("hard_faults_total") != nullptr);

    // Simulate external ETW session stop.
    r.ft->live = false;
    r.ft->reason = "ETW session stopped externally";
    evs = r.tick();
    r.ft = nullptr;  // Collector destroyed the dead tracer during tick()
    CHECK(r.c->fault_status().find("unavailable:") == 0);
    CHECK(r.c->fault_status().find("ETW session stopped externally") != std::string::npos);
    const Json* ft_ev = find(evs, "xray.fault_tracing");
    REQUIRE(ft_ev != nullptr);
    CHECK(ft_ev->get("attributes")->get("hard_fault_tracing")->str().find("unavailable:") == 0);
    CHECK(find(evs, "xray.faults.sample") == nullptr);

    // Subsequent keyframe must omit hard_faults_total (unknown, not silent 0).
    r.advance_s(60);
    evs = r.tick();
    const auto tabs2 = collect(evs, "xray.model.tensors");
    REQUIRE(tabs2.size() == 1);
    CHECK(tabs2[0]->get("attributes")->get("tensors")->items()[0].get("hard_faults_total") == nullptr);
}

TEST("faults: ETW session owner PID parses only X-ray's own per-PID names") {
    CHECK_EQ(etw_session_owner_pid(etw_session_name(1234)), 1234u);
    CHECK_EQ(etw_session_owner_pid(L"SonderXrayHardFaults-1"), 1u);
    CHECK_EQ(etw_session_owner_pid(L"SonderXrayHardFaults-4294967295"), 4294967295u);
    CHECK_EQ(etw_session_owner_pid(etw_session_name(4294967295u)), 4294967295u);
    // Not ours, or malformed: 0.
    CHECK_EQ(etw_session_owner_pid(L"SonderXrayHardFaults"), 0u);           // legacy name: no PID
    CHECK_EQ(etw_session_owner_pid(L"SonderXrayHardFaults-"), 0u);          // empty suffix
    CHECK_EQ(etw_session_owner_pid(L"SonderXrayHardFaults-0"), 0u);         // PID 0
    CHECK_EQ(etw_session_owner_pid(L"SonderXrayHardFaults-0123"), 0u);      // leading zero
    CHECK_EQ(etw_session_owner_pid(L"SonderXrayHardFaults-+12"), 0u);       // sign
    CHECK_EQ(etw_session_owner_pid(L"SonderXrayHardFaults--12"), 0u);
    CHECK_EQ(etw_session_owner_pid(L"SonderXrayHardFaults-12a"), 0u);       // trailing junk
    CHECK_EQ(etw_session_owner_pid(L"SonderXrayHardFaults-12 "), 0u);
    CHECK_EQ(etw_session_owner_pid(L"SonderXrayHardFaults-4294967296"), 0u);   // > UINT32_MAX
    CHECK_EQ(etw_session_owner_pid(L"SonderXrayHardFaults-99999999999"), 0u);  // 11 digits
    CHECK_EQ(etw_session_owner_pid(L"sonderxrayhardfaults-12"), 0u);        // case matters
    CHECK_EQ(etw_session_owner_pid(L"XSonderXrayHardFaults-12"), 0u);
    CHECK_EQ(etw_session_owner_pid(L"NT Kernel Logger"), 0u);
    CHECK_EQ(etw_session_owner_pid(L""), 0u);
}

namespace {
EtwOwnerState fake_owner_state(std::uint32_t pid) {
    switch (pid) {
        case 100: return EtwOwnerState::live_xray;
        case 200: return EtwOwnerState::live_other;
        case 300: return EtwOwnerState::dead;
        case 400: return EtwOwnerState::unknown;
        default: return EtwOwnerState::dead;
    }
}
EtwOwnerState must_not_be_asked(std::uint32_t) {
    check::fail(__FILE__, __LINE__, "owner_state consulted for a name that needs no lookup");
    return EtwOwnerState::dead;
}
}  // namespace

TEST("faults: stale ETW sessions are the legacy name and dead or reused per-PID owners only") {
    const std::uint32_t self = 500;
    // Legacy fixed name from before per-PID sessions: always stale, no lookup.
    CHECK(etw_session_is_stale(L"SonderXrayHardFaults", self, &must_not_be_asked));
    // Our own session is never stale, no lookup.
    CHECK(!etw_session_is_stale(etw_session_name(self), self, &must_not_be_asked));
    // A live X-ray's session is kept.
    CHECK(!etw_session_is_stale(etw_session_name(100), self, &fake_owner_state));
    // The PID is alive but is not an X-ray (PID reuse): stale.
    CHECK(etw_session_is_stale(etw_session_name(200), self, &fake_owner_state));
    // The owner is gone: stale.
    CHECK(etw_session_is_stale(etw_session_name(300), self, &fake_owner_state));
    // Could not tell (access denied): kept.
    CHECK(!etw_session_is_stale(etw_session_name(400), self, &fake_owner_state));
    // Names that are not X-ray's are never touched, no lookup.
    CHECK(!etw_session_is_stale(L"NT Kernel Logger", self, &must_not_be_asked));
    CHECK(!etw_session_is_stale(L"SonderXrayHardFaults-0300", self, &must_not_be_asked));
    CHECK(!etw_session_is_stale(L"SonderXrayHardFaults-300x", self, &must_not_be_asked));
    CHECK(!etw_session_is_stale(L"Eventlog-Security", self, &must_not_be_asked));
    // Without a way to look owners up nothing per-PID is stopped.
    CHECK(!etw_session_is_stale(etw_session_name(300), self, nullptr));
}

TEST("faults: X-ray image check compares file names case-insensitively") {
    const std::wstring own = L"C:\\tools\\xray\\sonder-xray.exe";
    CHECK(is_xray_image(L"D:\\other\\place\\SONDER-XRAY.EXE", own));
    CHECK(is_xray_image(L"sonder-xray.exe", L""));
    CHECK(is_xray_image(L"\\\\?\\C:\\a\\renamed-xray.exe", L"C:\\b\\Renamed-Xray.exe"));  // a renamed X-ray
    CHECK(!is_xray_image(L"C:\\Windows\\System32\\svchost.exe", own));
    CHECK(!is_xray_image(L"C:\\x\\sonder-xray.exe.bak", own));
    CHECK(!is_xray_image(L"C:\\sonder-xray.exe\\", own));  // a directory, no file name
    CHECK(!is_xray_image(L"", own));
}

TEST("faults: thread snapshot keeps threads started during it and drops those that ended") {
    // Snapshot saw 1, 2, 3. While it was taken: 4 started, 2 ended, 5 started then
    // ended, 3 ended and its TID was reused by a new thread of the target.
    std::unordered_set<std::uint32_t> snap{1, 2, 3};
    merge_thread_snapshot(snap, {{4, true}, {2, false}, {5, true}, {5, false}, {3, false}, {3, true}});
    CHECK_EQ(snap, (std::unordered_set<std::uint32_t>{1, 3, 4}));
    // No events: the snapshot stands as taken.
    std::unordered_set<std::uint32_t> same{7, 8};
    merge_thread_snapshot(same, {});
    CHECK_EQ(same, (std::unordered_set<std::uint32_t>{7, 8}));
    // An end for a TID the snapshot lacks is harmless.
    std::unordered_set<std::uint32_t> lack{1};
    merge_thread_snapshot(lack, {{9, false}});
    CHECK_EQ(lack, (std::unordered_set<std::uint32_t>{1}));
}

TEST("collector: M10-09 omits full host path from xray.model.unreadable reason") {
    const std::string nested_path = "xray_m1009_private_folder/sub_secret/missing_model.gguf";
    GgufError gerr;
    CHECK(!read_gguf(nested_path, gerr).has_value());
    CHECK(gerr.message.find("xray_m1009_private_folder") == std::string::npos);
    CHECK(gerr.message.find("sub_secret") == std::string::npos);

    auto fake = std::make_unique<FakeProbe>();
    fake->views.push_back({nested_path, kViewBase, 2 * kMiB, 0});
    TelemetryHub hub(make_identity("test"), 64);
    Cursor cur = hub.subscribe("", false);
    CollectorOptions opts;
    opts.min_model_bytes = 0;
    Collector c(std::move(fake), &hub, opts);
    REQUIRE(c.tick());
    const auto evs = drain_events(hub, cur);
    const Json* un = find(evs, "xray.model.unreadable");
    REQUIRE(un != nullptr);
    CHECK_EQ(un->get("attributes")->get("model_file")->str(), std::string("missing_model.gguf"));
    const std::string reason = un->get("attributes")->get("reason")->str();
    CHECK(reason.find("xray_m1009_private_folder") == std::string::npos);
    CHECK(reason.find("sub_secret") == std::string::npos);
    CHECK(reason.find(nested_path) == std::string::npos);
}

TEST("console: M10-12 sanitizes ANSI/OSC/C1 escape sequences in rendered frame") {
    const std::string path = "xray_m1012_ansi.gguf";
    const std::string hostile_arch = std::string("\x1b]52;c;YWJj\x07llama-caf\xC3\xA9\xC2\x9B" "31m\x9B" "2J");
    const auto data = testgguf::build(page_tensors(2), 4096, hostile_arch);
    REQUIRE(testgguf::write(path, data));
    {
        auto fake = std::make_unique<FakeProbe>();
        fake->pi.name = std::string("infer\x1b]0;pwn\x07.exe");
        fake->views.push_back({path, kViewBase, data.size(), 0});
        fake->flags.assign(4, 0);
        TelemetryHub hub(make_identity("test"), 64);
        CollectorOptions opts;
        opts.min_model_bytes = 0;
        Collector c(std::move(fake), &hub, opts);
        c.set_si_links({{path, std::string("mod\x1b[31m\xC2\x9D" "0;x\x07"), "mi-1"}}, "si-1");
        REQUIRE(c.tick());
        REQUIRE(c.models().size() == 1);

        ConsoleOptions co;
        co.unicode = false;
        co.color = false;
        const std::string frame = render_frame(c, co, 0.0);
        CHECK(frame.find('\x1b') == std::string::npos);
        CHECK(frame.find('\x07') == std::string::npos);
        CHECK(frame.find("\xC2\x9B") == std::string::npos);
        CHECK(frame.find("\xC2\x9D") == std::string::npos);
        CHECK(frame.find('\x9B') == std::string::npos);
        CHECK(frame.find("xray_m1012_ansi.gguf") != std::string::npos);
        CHECK(frame.find("llama-caf\xC3\xA9") != std::string::npos);  // valid UTF-8 preserved
        CHECK(frame.find("SI model mod?") != std::string::npos);
    }
    std::remove(path.c_str());
}
