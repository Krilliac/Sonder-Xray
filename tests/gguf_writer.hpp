// Writes small, valid GGUF v3 files for tests.
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace testgguf {

struct T {
    std::string name;
    std::vector<std::uint64_t> dims;
    std::uint32_t type;
    std::uint64_t data_bytes;  // bytes to reserve for this tensor in the data section
};

inline void put(std::vector<unsigned char>& b, const void* p, std::size_t n) {
    const auto* c = static_cast<const unsigned char*>(p);
    b.insert(b.end(), c, c + n);
}
template <typename V>
void put(std::vector<unsigned char>& b, V v) {
    put(b, &v, sizeof v);
}
inline void put_str(std::vector<unsigned char>& b, const std::string& s) {
    put<std::uint64_t>(b, s.size());
    put(b, s.data(), s.size());
}

// Builds the whole file in memory. Tensors are laid out in order, each
// aligned to `alignment`, with data_bytes reserved and filled with 0x5A.
inline std::vector<unsigned char> build(const std::vector<T>& ts, std::uint32_t alignment = 32,
                                        const std::string& arch = "llama") {
    std::vector<unsigned char> b;
    put(b, "GGUF", 4);
    put<std::uint32_t>(b, 3);
    put<std::uint64_t>(b, ts.size());
    put<std::uint64_t>(b, 4);  // kv count
    put_str(b, "general.architecture");
    put<std::uint32_t>(b, 8);
    put_str(b, arch);
    put_str(b, "general.name");
    put<std::uint32_t>(b, 8);
    put_str(b, "test model");
    put_str(b, "general.alignment");
    put<std::uint32_t>(b, 4);
    put<std::uint32_t>(b, alignment);
    put_str(b, "tokenizer.ggml.tokens");  // an array of strings the reader must skip
    put<std::uint32_t>(b, 9);
    put<std::uint32_t>(b, 8);
    put<std::uint64_t>(b, 3);
    put_str(b, "a");
    put_str(b, "bb");
    put_str(b, "ccc");
    std::uint64_t off = 0;
    std::vector<std::uint64_t> offs;
    for (const auto& t : ts) {
        offs.push_back(off);
        off += (t.data_bytes + alignment - 1) / alignment * alignment;
    }
    for (std::size_t i = 0; i < ts.size(); ++i) {
        put_str(b, ts[i].name);
        put<std::uint32_t>(b, static_cast<std::uint32_t>(ts[i].dims.size()));
        for (auto d : ts[i].dims) put<std::uint64_t>(b, d);
        put<std::uint32_t>(b, ts[i].type);
        put<std::uint64_t>(b, offs[i]);
    }
    while (b.size() % alignment) b.push_back(0);
    b.resize(b.size() + off, 0x5A);
    return b;
}

inline bool write(const std::string& path, const std::vector<unsigned char>& data) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    return static_cast<bool>(f);
}

}  // namespace testgguf
