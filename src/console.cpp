#include "console.hpp"

#include <algorithm>
#include <cstdio>
#include <map>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace xray {

void console_init(ConsoleOptions& o) {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
    HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD mode = 0;
    if (h != INVALID_HANDLE_VALUE && GetConsoleMode(h, &mode)) {
        if (!SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING)) o.color = false;
    } else {
        o.color = false;  // redirected output
    }
#else
    if (!isatty(STDOUT_FILENO)) o.color = false;  // redirected output: plain frames
#endif
}

std::string human_bytes(std::uint64_t b) {
    const char* u[] = {"B", "KiB", "MiB", "GiB", "TiB"};
    double v = static_cast<double>(b);
    int i = 0;
    while (v >= 1024 && i < 4) {
        v /= 1024;
        ++i;
    }
    char buf[32];
    std::snprintf(buf, sizeof buf, i ? "%.1f %s" : "%.0f %s", v, u[i]);
    return buf;
}

std::string layer_strip(const std::vector<double>& ratios, bool unicode, bool color) {
    static const char* shades_u[] = {"·", "░", "▒", "▓", "█"};
    static const char* shades_a[] = {".", ":", "+", "#", "@"};
    std::string out;
    for (double r : ratios) {
        const int idx = r <= 0.001 ? 0 : r < 0.25 ? 1 : r < 0.5 ? 2 : r < 0.9 ? 3 : 4;
        if (color) {
            // red (cold) -> yellow -> green (resident)
            const char* col = idx == 0 ? "\x1b[90m" : idx <= 2 ? "\x1b[31m" : idx == 3 ? "\x1b[33m" : "\x1b[32m";
            out += col;
        }
        out += unicode ? shades_u[idx] : shades_a[idx];
    }
    if (color && !ratios.empty()) out += "\x1b[0m";
    return out;
}

std::string render_frame(const Collector& c, const ConsoleOptions& o, double pf_per_s) {
    std::string s;
    if (o.color) s += "\x1b[H\x1b[2J";
    const auto& pi = c.process();
    const auto ctr = c.counters();
    char line[512];
    std::snprintf(line, sizeof line, "Sonder X-ray  pid %u %s   working set %s (peak %s)   private %s   faults %.0f/s\n",
                  pi.pid, pi.name.c_str(), human_bytes(ctr.working_set).c_str(),
                  human_bytes(ctr.peak_working_set).c_str(), human_bytes(ctr.private_bytes).c_str(), pf_per_s);
    s += line;
    s += "hard-fault tracing: " + c.fault_status();
    if (!o.serve_url.empty()) s += "   Observatory producer: " + o.serve_url;
    s += "\n";
    const auto gpu = c.gpu();
    if (gpu.available) {
        for (const auto& a : gpu.adapters) {
            if (!a.process_dedicated && !a.process_shared) continue;
            std::snprintf(line, sizeof line, "GPU %s: VRAM %s / %s, shared %s", a.name.empty() ? a.luid.c_str() : a.name.c_str(),
                          human_bytes(a.process_dedicated).c_str(), human_bytes(a.dedicated_total).c_str(),
                          human_bytes(a.process_shared).c_str());
            s += line;
            for (const auto& e : gpu.engines)
                if (e.adapter == a.luid && e.utilization >= 0.5) {
                    std::snprintf(line, sizeof line, "  %s %.0f%%", e.engine.c_str(), e.utilization);
                    s += line;
                }
            s += "\n";
        }
    }
    const auto models = c.models();
    if (models.empty()) s += "\nNo GGUF model views mapped yet (a model loaded with --no-mmap has no file view to read).\n";
    for (const auto& m : models) {
        const std::uint64_t ps = pi.page_size;
        const double ratio = m.total_pages ? static_cast<double>(m.resident_pages) / m.total_pages : 0;
        std::snprintf(line, sizeof line, "\n%s  [%s, %d layers%s%s]\n  resident %s of %s (%.1f%%)  large pages %s  locked %s",
                      m.file.c_str(), m.gguf.architecture.c_str(), m.gguf.layer_count,
                      m.si.model.empty() ? "" : ", SI model ", m.si.model.c_str(),
                      human_bytes(m.resident_pages * ps).c_str(), human_bytes(m.total_pages * ps).c_str(), ratio * 100,
                      human_bytes(m.large_pages * ps).c_str(), human_bytes(m.locked_pages * ps).c_str());
        s += line;
        if (m.faults_total) {
            std::snprintf(line, sizeof line, "  hard faults %llu (%s)", static_cast<unsigned long long>(m.faults_total),
                          human_bytes(m.fault_bytes_total).c_str());
            s += line;
        }
        s += "\n";
        std::vector<std::uint64_t> lp(static_cast<std::size_t>(std::max(0, m.gguf.layer_count))), lr(lp.size());
        std::map<std::string, std::pair<std::uint64_t, std::uint64_t>> groups;
        for (std::size_t i = 0; i < m.tensors.size(); ++i) {
            const auto& t = m.gguf.tensors[i];
            auto& g = groups[t.group];
            g.first += m.tensors[i].pages;
            g.second += m.tensors[i].resident;
            if (t.layer >= 0 && static_cast<std::size_t>(t.layer) < lp.size()) {
                lp[static_cast<std::size_t>(t.layer)] += m.tensors[i].pages;
                lr[static_cast<std::size_t>(t.layer)] += m.tensors[i].resident;
            }
        }
        s += "  groups:";
        for (const auto& [name, pr] : groups) {
            std::snprintf(line, sizeof line, " %s %.0f%%", name.c_str(), pr.first ? 100.0 * pr.second / pr.first : 0.0);
            s += line;
        }
        s += "\n";
        std::vector<double> ratios;
        for (std::size_t i = 0; i < lp.size(); ++i) ratios.push_back(lp[i] ? static_cast<double>(lr[i]) / lp[i] : 0);
        for (std::size_t i = 0; i < ratios.size(); i += 64) {
            std::snprintf(line, sizeof line, "  L%-4zu ", i);
            s += line;
            s += layer_strip(std::vector<double>(ratios.begin() + static_cast<long>(i),
                                                 ratios.begin() + static_cast<long>(std::min(ratios.size(), i + 64))),
                             o.unicode, o.color);
            s += "\n";
        }
    }
    s += o.unicode ? "\nlegend: · cold  ░ <25%  ▒ <50%  ▓ <90%  █ resident    Ctrl+C to stop\n"
                   : "\nlegend: . cold  : <25%  + <50%  # <90%  @ resident    Ctrl+C to stop\n";
    return s;
}

}  // namespace xray
