#include <cstdlib>
#include <cstring>
#include <new>

#include "check.hpp"

namespace {
thread_local bool g_track_alloc = false;
thread_local std::size_t g_max_single_alloc = 0;
}  // namespace

void* operator new(std::size_t n) {
    if (g_track_alloc && n > g_max_single_alloc) g_max_single_alloc = n;
    if (n == 0) n = 1;
    if (void* p = std::malloc(n)) return p;
    throw std::bad_alloc();
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace check {
AllocTracker::AllocTracker() {
    g_max_single_alloc = 0;
    g_track_alloc = true;
}
AllocTracker::~AllocTracker() { g_track_alloc = false; }
std::size_t AllocTracker::max_single() const { return g_max_single_alloc; }
}  // namespace check

int main(int argc, char** argv) {
    const char* filter = argc > 1 ? argv[1] : nullptr;
    int run = 0;
    for (const auto& c : check::cases()) {
        if (filter && !std::strstr(c.name, filter)) continue;
        const int before = check::failures();
        std::fprintf(stderr, "[ RUN  ] %s\n", c.name);
        try {
            c.fn();
        } catch (const check::Abort&) {
        } catch (const std::exception& e) {
            check::fail(__FILE__, __LINE__, std::string("exception: ") + e.what());
        }
        std::fprintf(stderr, "[ %s ] %s\n", check::failures() == before ? " OK " : "FAIL", c.name);
        ++run;
    }
    std::fprintf(stderr, "%d cases, %d failed checks\n", run, check::failures());
    return check::failures() == 0 && run > 0 ? 0 : 1;
}
