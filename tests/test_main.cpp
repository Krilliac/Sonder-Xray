#include <cstring>

#include "check.hpp"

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
