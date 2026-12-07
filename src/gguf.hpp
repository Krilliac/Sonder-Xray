// GGUF header reader: turns a model file into a tensor map (name, layer, kind,
// file offset, byte size) without reading any weights.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace xray {

struct GgufTensor {
    std::string name;
    int layer = -1;          // blk.N.* -> N, otherwise -1
    std::string kind;        // "attn_q.weight", "token_embd.weight", ...
    std::string group;       // attn | ffn | norm | embd | output | other
    std::uint32_t ggml_type = 0;
    std::vector<std::uint64_t> dims;
    std::uint64_t file_offset = 0;  // absolute offset in the file
    std::uint64_t bytes = 0;        // data bytes (computed, or the gap to the next tensor)
    bool size_from_gap = false;     // true when the type was unknown to this reader
};

struct GgufModel {
    std::string path;
    std::uint32_t version = 0;
    std::uint64_t file_bytes = 0;
    std::uint64_t data_offset = 0;
    std::uint32_t alignment = 32;
    std::string architecture;  // general.architecture
    std::string name;          // general.name
    int layer_count = 0;       // highest blk index + 1
    std::vector<GgufTensor> tensors;  // sorted by file_offset
};

struct GgufError {
    std::string message;
};

// Reads only the header. Returns std::nullopt and fills err on failure.
std::optional<GgufModel> read_gguf(const std::string& path, GgufError& err);

// Reads a mapped GGUF header safely: requires a regular disk file and rejects symlinks /
// NTFS reparse points and directory junctions along the path.
std::optional<GgufModel> read_gguf_mapped(const std::string& path, GgufError& err);

// Parses a header from a memory buffer (tests). file_bytes is the full file size.
std::optional<GgufModel> parse_gguf(const unsigned char* data, std::size_t size, std::uint64_t file_bytes,
                                    GgufError& err);

// Block size and bytes per block for a ggml type id; false when unknown.
bool ggml_type_layout(std::uint32_t type, std::uint64_t& block, std::uint64_t& type_bytes);
const char* ggml_type_name(std::uint32_t type);

std::string tensor_group(const std::string& kind);

}  // namespace xray
