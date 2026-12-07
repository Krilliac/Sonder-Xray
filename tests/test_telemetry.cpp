#include "check.hpp"
#include "json.hpp"
#include "telemetry.hpp"

using namespace xray;

namespace {
Identity ident() {
    Identity id;
    id.version = "test";
    id.node_id = "host";
    id.instance_id = "xr-abc";
    id.session_id = "xrs-abc";
    return id;
}
Json attrs(int i) {
    Json a = Json::object();
    a.set("i", i);
    return a;
}
}  // namespace

TEST("telemetry: envelope fields and stream ids") {
    TelemetryHub hub(ident(), 16);
    hub.emit("xray.attached", attrs(1));
    hub.emit("xray.residency.sample", attrs(2), Stream::samples, "mi-1");
    Cursor c = hub.subscribe("", false);
    auto b = hub.next(c, 10);
    REQUIRE(b.events.size() == 2);
    CHECK_EQ(b.events[0].id, std::string("xr-abc-0"));
    CHECK_EQ(b.events[1].id, std::string("xr-abc-s0"));
    auto e = Json::parse(b.events[1].line);
    REQUIRE(e.has_value());
    CHECK_EQ(e->get("schema")->str(), std::string("sonder.observatory.event/1"));
    CHECK_EQ(e->get("event_id")->str(), std::string("xr-abc-s0"));
    CHECK_EQ(e->get("sequence")->as_int(), 0);
    CHECK_EQ(e->get("model_instance_id")->str(), std::string("mi-1"));
    CHECK_EQ(e->get("session_id")->str(), std::string("xrs-abc"));
    const Json* p = e->get("producer");
    REQUIRE(p);
    CHECK_EQ(p->get("role")->str(), std::string("system"));
    CHECK_EQ(p->get("stream")->str(), std::string("samples"));
    CHECK_EQ(p->get("instance_id")->str(), std::string("xr-abc"));
    CHECK(e->get("mono_ns")->as_int() >= 0);
    CHECK(e->get("wall_time")->str().back() == 'Z');
    auto e0 = Json::parse(b.events[0].line);
    CHECK(e0->get("producer")->get("stream") == nullptr);
}

TEST("telemetry: resume cursor validation") {
    CHECK(valid_resume_cursor(""));
    CHECK(valid_resume_cursor("xr-abc-7"));
    CHECK(valid_resume_cursor("xr-abc-7,xr-abc-s3"));
    CHECK(valid_resume_cursor("xr-other-9"));
    CHECK(!valid_resume_cursor("27"));
    CHECK(!valid_resume_cursor("xr-abc-x"));
    CHECK(!valid_resume_cursor("xr-abc-7,"));
    CHECK(!valid_resume_cursor("xr-abc-7,junk"));
}

TEST("telemetry: resume from a retained id, from an old id, and from another instance") {
    TelemetryHub hub(ident(), 4);
    for (int i = 0; i < 10; ++i) hub.emit("t", attrs(i));  // retains 6..9
    {
        Cursor c = hub.subscribe("xr-abc-7", false);
        auto b = hub.next(c, 10);
        REQUIRE(b.events.size() == 2);
        CHECK_EQ(b.events[0].sequence, 8u);
        CHECK(b.comments.empty());
    }
    {
        Cursor c = hub.subscribe("xr-abc-2", false);
        auto b = hub.next(c, 10);
        REQUIRE(b.comments.size() == 1);
        CHECK_EQ(b.comments[0], std::string("resume-gap 3-5"));
        CHECK_EQ(b.events.size(), 4u);
    }
    {
        Cursor c = hub.subscribe("xr-other-9", false);
        auto b = hub.next(c, 10);
        CHECK(b.comments.empty());
        CHECK_EQ(b.events.size(), 4u);
    }
    {
        Cursor c = hub.subscribe("", true);
        auto b = hub.next(c, 10);
        CHECK(b.events.empty());
        hub.emit("t", attrs(10));
        b = hub.next(c, 10);
        REQUIRE(b.events.size() == 1);
        CHECK_EQ(b.events[0].sequence, 10u);
    }
}

TEST("telemetry: multi-member cursor resumes each stream and interleaves by emission order") {
    TelemetryHub hub(ident(), 64);
    hub.emit("a", attrs(0));                  // xr-abc-0
    hub.emit("s", attrs(1), Stream::samples); // xr-abc-s0
    hub.emit("a", attrs(2));                  // xr-abc-1
    hub.emit("s", attrs(3), Stream::samples); // xr-abc-s1
    Cursor c = hub.subscribe("xr-abc-s0, xr-abc-0", false);
    auto b = hub.next(c, 10);
    REQUIRE(b.events.size() == 2);
    CHECK_EQ(b.events[0].id, std::string("xr-abc-1"));
    CHECK_EQ(b.events[1].id, std::string("xr-abc-s1"));
}

TEST("telemetry: a slow subscriber is told how many events it lost") {
    TelemetryHub hub(ident(), 3);
    Cursor c = hub.subscribe("", false);
    for (int i = 0; i < 8; ++i) hub.emit("t", attrs(i));
    auto b = hub.next(c, 10);
    REQUIRE(!b.comments.empty());
    CHECK_EQ(b.comments.back(), std::string("dropped 5"));
    CHECK_EQ(b.events.size(), 3u);
}

TEST("telemetry: event id parsing") {
    std::string inst;
    Stream s;
    std::uint64_t q = 0;
    CHECK(parse_event_id("xr-abc-12", inst, s, q));
    CHECK_EQ(inst, std::string("xr-abc"));
    CHECK(s == Stream::main);
    CHECK_EQ(q, 12u);
    CHECK(parse_event_id(" xr-abc-s3 ", inst, s, q));
    CHECK(s == Stream::samples);
    CHECK(!parse_event_id("xr-abc-", inst, s, q));
    CHECK(!parse_event_id("xr-abc-012", inst, s, q));
    CHECK(!parse_event_id("12", inst, s, q));
}

TEST("json: round trip and escaping") {
    Json o = Json::object();
    o.set("s", "a\"b\\c\n\x01");
    o.set("n", 1.5);
    o.set("i", -3);
    o.set("z", nullptr);
    Json arr = Json::array();
    arr.push(true);
    arr.push("é");
    o.set("a", arr);
    const std::string text = o.dump();
    auto back = Json::parse(text);
    REQUIRE(back.has_value());
    CHECK_EQ(back->dump(), text);
    CHECK_EQ(back->get("s")->str(), std::string("a\"b\\c\n\x01"));
    CHECK(!Json::parse("{\"a\":1,}").has_value());
    CHECK(!Json::parse("[1] x").has_value());
    auto u = Json::parse("\"\\u00e9\\ud83d\\ude00\"");
    REQUIRE(u.has_value());
    CHECK_EQ(u->str(), std::string("\xc3\xa9\xf0\x9f\x98\x80"));
}

TEST("json: integers beyond 64 bits parse as doubles instead of failing the document") {
    // Exact up to UINT64_MAX.
    auto top = Json::parse("{\"u\":18446744073709551615,\"i\":-9223372036854775808}");
    REQUIRE(top.has_value());
    CHECK(top->get("u")->type() == Json::Type::uinteger);
    CHECK_EQ(top->get("u")->as_uint(), 18446744073709551615ull);
    CHECK(top->get("i")->type() == Json::Type::integer);
    CHECK_EQ(top->get("i")->as_int(), std::numeric_limits<long long>::min());
    // One past UINT64_MAX, a huge value, and one below INT64_MIN: doubles, and the rest
    // of the document still parses.
    auto big = Json::parse(
        "{\"a\":18446744073709551616,\"b\":123456789012345678901234567890,\"c\":-9223372036854775809,\"d\":7}");
    REQUIRE(big.has_value());
    CHECK(big->get("a")->type() == Json::Type::number);
    CHECK(big->get("a")->as_double() == 18446744073709551616.0);
    CHECK(big->get("b")->type() == Json::Type::number);
    CHECK(big->get("b")->as_double() > 1.2e29 && big->get("b")->as_double() < 1.3e29);
    CHECK(big->get("c")->type() == Json::Type::number);
    CHECK(big->get("c")->as_double() < -9.2e18);
    CHECK_EQ(big->get("d")->as_int(), 7LL);
    // Reading such a double as an integer saturates instead of overflowing.
    CHECK_EQ(big->get("b")->as_int(), std::numeric_limits<long long>::max());
    CHECK_EQ(big->get("b")->as_uint(), std::numeric_limits<unsigned long long>::max());
    CHECK_EQ(big->get("c")->as_int(), std::numeric_limits<long long>::min());
    CHECK_EQ(big->get("c")->as_uint(), 0ull);
    // A health document with an absurd pid still parses (the pid is then out of range).
    auto h = Json::parse("{\"instance_id\":\"x\",\"process\":{\"pid\":99999999999999999999999}}");
    REQUIRE(h.has_value());
    CHECK_EQ(h->get("instance_id")->str(), std::string("x"));
    // Malformed numbers still fail.
    CHECK(!Json::parse("{\"a\":1-2}").has_value());
    CHECK(!Json::parse("{\"a\":-}").has_value());
}
