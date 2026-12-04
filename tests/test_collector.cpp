#include <cstdio>
#include <cstring>

#include "check.hpp"
#include "collector.hpp"
#include "gguf_writer.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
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
    std::vector<std::uint8_t> flags;  // per page of views[0]
    bool live = true;
    std::uint64_t faults = 0;
    bool fail_query = false;  // make query_pages fail
    FakeProbe() {
        pi.pid = 4242;
        pi.name = "fake.exe";
        pi.page_size = 4096;
    }
    const ProcessInfo& info() const override { return pi; }
    bool alive() override { return live; }
    std::vector<MappedFile> mapped_files() override { return views; }
    bool query_pages(std::uint64_t base, std::uint64_t bytes, PageMap& pm, std::string& err) override {
        if (fail_query) {
            err = "scripted page query failure";
            return false;
        }
        pm.base = base;
        pm.page_size = 4096;
        pm.flags.assign((bytes + 4095) / 4096, 0);
        pm.node.assign(pm.flags.size(), 0);
        for (std::size_t i = 0; i < pm.flags.size() && i < flags.size(); ++i) pm.flags[i] = flags[i];
        return true;
    }
    bool counters(ProcessCounters& c) override {
        c.page_faults = faults;
        c.working_set = 123 * kMiB;
        return true;
    }
    GpuSample gpu() override { return {}; }
};

class FakeTracer final : public FaultTracer {
public:
    std::vector<HardFault> next;
    std::vector<HardFault> drain() override {
        std::vector<HardFault> o;
        o.swap(next);
        return o;
    }
    std::uint64_t dropped() const override { return 0; }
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
    ft->next = {{base + t1.file_offset + 10, 32768}, {base + t1.file_offset + 70000, 4096}, {0x1000, 4096}};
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

// One page (4096 bytes, F32 x 1024) per tensor, so residency is 0 or 1 per tensor.
std::vector<testgguf::T> page_tensors(std::size_t n) {
    std::vector<testgguf::T> ts;
    for (std::size_t i = 0; i < n; ++i)
        ts.push_back({"blk." + std::to_string(i / 2) + (i % 2 ? ".ffn_up.weight" : ".attn_q.weight"), {1024}, 0, 4096});
    return ts;
}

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
    void fault(std::size_t i, std::uint32_t bytes) {
        ft->next.push_back({kViewBase + model.tensors[i].file_offset + 10, bytes});
    }
    void advance_s(std::uint64_t s) { now += s * 1000000000ull; }
    std::vector<Json> tick() {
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
    REQUIRE(tabs.size() == 3);  // ceil(70 / 32)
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
        CHECK(ts.size() <= 32);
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

TEST("collector: a full 32-tensor chunk stays within 256 attribute nodes") {
    Rig r("xray_table_nodes.gguf", 32, CollectorOptions{}, false);
    const auto evs = r.tick();
    const auto tabs = collect(evs, "xray.model.tensors");
    REQUIRE(tabs.size() == 1);
    CHECK_EQ(tabs[0]->get("attributes")->get("tensors")->items().size(), static_cast<std::size_t>(32));
    CHECK(node_count(*tabs[0]->get("attributes")) <= 256);
    CHECK(node_count(*tabs[0]->get("attributes")) > 200);  // the counter is really counting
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
    CHECK_EQ(ft[0]->get("producer")->get("stream")->str(), std::string("samples"));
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

    // 40 tensors fault at once: 32 now, the other 8 next tick, one event each tick.
    for (std::size_t i = 10; i < 50; ++i) r.fault(i, 4096);
    evs = r.tick();
    ft = collect(evs, "xray.faults.tensors");
    REQUIRE(ft.size() == 1);
    CHECK(indices_in(r, *ft[0], "tensors") == iota_range(10, 42));
    CHECK_EQ(check_budget(evs), 1u);
    note(*ft[0]);

    evs = r.tick();
    ft = collect(evs, "xray.faults.tensors");
    REQUIRE(ft.size() == 1);
    CHECK(indices_in(r, *ft[0], "tensors") == iota_range(42, 50));
    note(*ft[0]);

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

// True when the last `cap` events of `main_events` hold every part of some table_seq.
bool has_complete_table(const std::vector<Json>& main_events, std::size_t cap) {
    const std::size_t start = main_events.size() > cap ? main_events.size() - cap : 0;
    std::map<long long, std::pair<long long, long long>> seen;  // table_seq -> (parts seen, parts expected)
    for (std::size_t i = start; i < main_events.size(); ++i) {
        const Json& e = main_events[i];
        if (e.get("event_type")->str() != "xray.model.tensors") continue;
        auto& s = seen[e.get("attributes")->get("table_seq")->as_int()];
        ++s.first;
        s.second = e.get("attributes")->get("parts")->as_int();
    }
    for (const auto& kv : seen)
        if (kv.second.first == kv.second.second) return true;
    return false;
}

// Drives a 40-tensor model (2 table parts) on a 256-event hub with flapping residency until three
// keyframes have been sent, with no clock movement. Mutations killed: no ring rule, ring rule off
// when the interval is 0, a threshold other than capacity / 4, a table that falls out of the ring.
void run_ring_rule(const char* file, double interval) {
    constexpr std::size_t kCap = 256;
    CollectorOptions opts;
    opts.table_interval_s = interval;
    Rig r(file, 40, opts, false, kCap);
    std::vector<Json> main_events;
    std::vector<std::size_t> starts;  // index in main_events of each keyframe's first part
    std::vector<long long> seqs;
    bool resident = false;
    for (int t = 0; t < 400 && starts.size() < 3; ++t) {
        if (t > 0) {
            resident = !resident;
            for (std::size_t i = 0; i < 40; ++i) r.set_resident(i, resident);
        }
        const auto evs = r.tick();
        check_budget(evs);  // node, array and string limits of every new event
        for (const auto& e : evs) {
            if (!is_main_stream(e)) continue;
            if (e.get("event_type")->str() == "xray.model.tensors" && e.get("attributes")->get("part")->as_int() == 0) {
                starts.push_back(main_events.size());
                seqs.push_back(e.get("attributes")->get("table_seq")->as_int());
            }
            main_events.push_back(e);
        }
        if (!starts.empty()) CHECK(has_complete_table(main_events, kCap));
    }
    REQUIRE(starts.size() == 3);
    CHECK((seqs == std::vector<long long>{1, 2, 3}));
    for (std::size_t k = 1; k < starts.size(); ++k) {
        const std::size_t gap = starts[k] - starts[k - 1];  // main events from one keyframe's start to the next's
        CHECK(gap >= kCap / 4);
        CHECK(gap <= kCap / 4 + 2);  // a tick adds at most 2 changed events
    }
}

}  // namespace

TEST("collector: faulted tensors are re-sent after a table keyframe, never ones with total 0") {
    Rig r("xray_fault_resend.gguf", 8, CollectorOptions{}, true);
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

    // The keyframe tick scans faults before the table, so the re-send lands on the tick after it.
    r.advance_s(60);
    evs = r.tick();
    CHECK((table_seqs(evs) == std::vector<long long>{2}));
    CHECK(fault_entries(r, evs).empty());
    evs = r.tick();
    fe = fault_entries(r, evs);
    REQUIRE(fe.size() == 1);  // tensors with total 0 are not sent
    CHECK_EQ(fe[0].idx, static_cast<std::size_t>(3));
    CHECK_EQ(fe[0].hard_faults, 0LL);
    CHECK_EQ(fe[0].total, 2LL);
    CHECK_EQ(fe[0].bytes, 8192LL);
    CHECK_EQ(check_budget(evs), 1u);

    CHECK(fault_entries(r, r.tick()).empty());  // the mark is cleared once sent

    r.advance_s(60);  // the next keyframe marks it again
    r.tick();
    fe = fault_entries(r, r.tick());
    REQUIRE(fe.size() == 1);
    CHECK_EQ(fe[0].hard_faults, 0LL);
    CHECK_EQ(fe[0].total, 2LL);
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
    Rig r("xray_fault_rotation.gguf", 70, CollectorOptions{}, true);
    r.tick();
    for (std::size_t i = 10; i < 50; ++i) r.fault(i, 4096);
    auto evs = r.tick();
    CHECK(fault_indices(r, evs) == iota_range(10, 42));
    CHECK_EQ(check_budget(evs), 1u);
    const auto ft = collect(evs, "xray.faults.tensors");
    REQUIRE(ft.size() == 1);
    CHECK_EQ(node_count(*ft[0]->get("attributes")), static_cast<std::size_t>(164));  // 1 + 2 + 1 + 32 * 5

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

TEST("collector: fault totals restart at 0 when a model is mapped again") {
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
    CHECK(find(evs, "xray.model.mapped") != nullptr);
    CHECK((table_seqs(evs) == std::vector<long long>{1}));
    CHECK(fault_entries(r, evs).empty());  // nothing from the old mapping is re-sent

    r.fault(1, 4096);
    fe = fault_entries(r, r.tick());
    REQUIRE(fe.size() == 1);
    CHECK_EQ(fe[0].hard_faults, 1LL);
    CHECK_EQ(fe[0].total, 1LL);  // not 3
    CHECK_EQ(fe[0].bytes, 4096LL);

    r.advance_s(60);  // the re-send after the new mapping's keyframe carries the new total
    r.tick();
    fe = fault_entries(r, r.tick());
    REQUIRE(fe.size() == 1);
    CHECK_EQ(fe[0].hard_faults, 0LL);
    CHECK_EQ(fe[0].total, 1LL);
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

TEST("collector: ring rule sends a new table after capacity/4 main events, with a long interval") {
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
    CHECK(tabs[1]->get("attributes")->get("tensors")->items()[3].get("resident_ratio")->as_double() > 0.99);  // tensor 35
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
