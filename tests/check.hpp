// Minimal test harness: TEST registers a case, CHECK records a failure and
// keeps going, REQUIRE stops the case.
#pragma once
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace check {
struct Case {
    const char* name;
    std::function<void()> fn;
};
inline std::vector<Case>& cases() {
    static std::vector<Case> c;
    return c;
}
inline int& failures() {
    static int f = 0;
    return f;
}
struct Reg {
    Reg(const char* n, std::function<void()> f) { cases().push_back({n, std::move(f)}); }
};
struct Abort : std::runtime_error {
    using std::runtime_error::runtime_error;
};
inline void fail(const char* file, int line, const std::string& what) {
    std::fprintf(stderr, "  %s:%d: %s\n", file, line, what.c_str());
    ++failures();
}
struct AllocTracker {
    AllocTracker();
    ~AllocTracker();
    std::size_t max_single() const;
};
}  // namespace check

#define XR_CAT2(a, b) a##b
#define XR_CAT(a, b) XR_CAT2(a, b)
#define TEST(name)                                                                     \
    static void XR_CAT(test_fn_, __LINE__)();                                          \
    static check::Reg XR_CAT(test_reg_, __LINE__)(name, &XR_CAT(test_fn_, __LINE__)); \
    static void XR_CAT(test_fn_, __LINE__)()
#define CHECK(c) \
    do { if (!(c)) check::fail(__FILE__, __LINE__, "CHECK(" #c ")"); } while (0)
#define REQUIRE(c)                                                    \
    do {                                                              \
        if (!(c)) {                                                   \
            check::fail(__FILE__, __LINE__, "REQUIRE(" #c ")");       \
            throw check::Abort(#c);                                   \
        }                                                             \
    } while (0)
#define CHECK_EQ(a, b)                                                                                  \
    do {                                                                                                \
        auto va_ = (a);                                                                                 \
        auto vb_ = (b);                                                                                 \
        if (!(va_ == vb_)) check::fail(__FILE__, __LINE__, "CHECK_EQ(" #a ", " #b ")");                 \
    } while (0)
