#include <algorithm>

#include "check.hpp"
#include "gguf.hpp"
#include "gguf_writer.hpp"

using namespace xray;

TEST("gguf: tensor map, layers, groups and sizes") {
    const auto data = testgguf::build({
        {"token_embd.weight", {64, 8}, 1, 64 * 8 * 2},          // F16
        {"blk.0.attn_q.weight", {64, 4}, 0, 64 * 4 * 4},        // F32
        {"blk.0.attn_norm.weight", {64}, 0, 64 * 4},            // F32
        {"blk.1.ffn_up.weight", {64, 2}, 8, 2 * 2 * 34},        // Q8_0: 2 rows x 2 blocks
        {"blk.12.ffn_down.weight", {256, 1}, 12, 144},          // Q4_K: 1 block
        {"output.weight", {10, 10}, 99, 300},                   // unknown type: size from the gap
    });
    GgufError err;
    auto m = parse_gguf(data.data(), data.size(), data.size(), err);
    REQUIRE(m.has_value());
    CHECK_EQ(m->version, 3u);
    CHECK_EQ(m->architecture, std::string("llama"));
    CHECK_EQ(m->name, std::string("test model"));
    CHECK_EQ(m->alignment, 32u);
    CHECK_EQ(m->layer_count, 13);
    CHECK_EQ(m->data_offset % 32, 0u);
    REQUIRE(m->tensors.size() == 6);
    const auto& q = m->tensors[1];
    CHECK_EQ(q.name, std::string("blk.0.attn_q.weight"));
    CHECK_EQ(q.layer, 0);
    CHECK_EQ(q.kind, std::string("attn_q.weight"));
    CHECK_EQ(q.group, std::string("attn"));
    CHECK_EQ(q.bytes, 1024u);
    CHECK_EQ(m->tensors[2].group, std::string("norm"));
    CHECK_EQ(m->tensors[3].bytes, 136u);
    CHECK_EQ(m->tensors[3].group, std::string("ffn"));
    CHECK_EQ(m->tensors[4].layer, 12);
    CHECK_EQ(m->tensors[4].bytes, 144u);
    CHECK_EQ(m->tensors[0].group, std::string("embd"));
    CHECK_EQ(m->tensors[0].layer, -1);
    const auto& out = m->tensors[5];
    CHECK(out.size_from_gap);
    CHECK_EQ(out.group, std::string("output"));
    CHECK_EQ(out.file_offset + out.bytes, static_cast<std::uint64_t>(data.size()));
    for (std::size_t i = 1; i < m->tensors.size(); ++i) CHECK(m->tensors[i].file_offset > m->tensors[i - 1].file_offset);
    CHECK_EQ(m->tensors[0].file_offset, m->data_offset);
}

TEST("gguf: rejects bad magic, truncation and out-of-file tensors") {
    auto data = testgguf::build({{"blk.0.attn_q.weight", {64, 4}, 0, 1024}});
    GgufError err;
    auto bad = data;
    bad[0] = 'X';
    CHECK(!parse_gguf(bad.data(), bad.size(), bad.size(), err).has_value());
    CHECK(err.message.find("magic") != std::string::npos);
    CHECK(!parse_gguf(data.data(), 40, 40, err).has_value());
    // Claim the file is shorter than the tensor data.
    CHECK(!parse_gguf(data.data(), data.size(), data.size() - 512, err).has_value());
}

TEST("gguf: non power-of-two alignment is refused") {
    auto data = testgguf::build({{"blk.0.attn_q.weight", {8}, 0, 32}}, 24);
    GgufError err;
    CHECK(!parse_gguf(data.data(), data.size(), data.size(), err).has_value());
}

TEST("gguf: tensor names up to 256 bytes parse, longer ones are refused") {
    const std::string ok_name(256, 'a');
    auto ok = testgguf::build({{ok_name, {8}, 0, 32}});
    GgufError err;
    auto m = parse_gguf(ok.data(), ok.size(), ok.size(), err);
    REQUIRE(m.has_value());
    REQUIRE(m->tensors.size() == 1);
    CHECK_EQ(m->tensors[0].name, ok_name);

    const std::string long_name(257, 'a');
    auto bad = testgguf::build({{long_name, {8}, 0, 32}});
    GgufError err2;
    CHECK(!parse_gguf(bad.data(), bad.size(), bad.size(), err2).has_value());
    CHECK(err2.message.find("tensor name") != std::string::npos);
    CHECK(err2.message.find("257") != std::string::npos);
    CHECK(err2.message.find("256") != std::string::npos);
}

TEST("gguf: the tensor-name cap is checked on the declared length, before the name is read") {
    const std::string long_name(257, 'a');
    auto data = testgguf::build({{long_name, {8}, 0, 32}});
    const auto at = std::search(data.begin(), data.end(), long_name.begin(), long_name.end());
    REQUIRE(at != data.end());
    REQUIRE(at - data.begin() >= 8);
    // Cut the file right after the name's length field: reading the name first would
    // fail as truncated; checking the declared length first reports the cap.
    const std::size_t cut = static_cast<std::size_t>(at - data.begin());
    GgufError err;
    CHECK(!parse_gguf(data.data(), cut, cut, err).has_value());
    CHECK(err.message.find("tensor name is 257 bytes") != std::string::npos);
}

TEST("gguf: read_gguf reads a file on disk") {
    const auto data = testgguf::build({{"blk.0.ffn_gate.weight", {64, 64}, 0, 64 * 64 * 4}}, 64);
    const std::string path = "xray_test_read.gguf";
    REQUIRE(testgguf::write(path, data));
    GgufError err;
    auto m = read_gguf(path, err);
    REQUIRE(m.has_value());
    CHECK_EQ(m->file_bytes, static_cast<std::uint64_t>(data.size()));
    CHECK_EQ(m->tensors[0].bytes, 64u * 64u * 4u);
    std::remove(path.c_str());
}

TEST("gguf: type table") {
    std::uint64_t b = 0, t = 0;
    CHECK(ggml_type_layout(12, b, t));
    CHECK_EQ(b, 256u);
    CHECK_EQ(t, 144u);
    CHECK(!ggml_type_layout(5, b, t));  // removed Q4_2
    CHECK_EQ(std::string(ggml_type_name(30)), std::string("BF16"));
}
