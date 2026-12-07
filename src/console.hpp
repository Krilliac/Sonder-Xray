#pragma once

#include <string>

#include "collector.hpp"

namespace xray {

struct ConsoleOptions {
    bool unicode = true;
    bool color = true;
    std::string serve_url;  // shown in the header when serving
};

// Prepares the terminal (UTF-8 and virtual-terminal sequences on Windows).
void console_init(ConsoleOptions& opts);
// Renders one frame of the live view.
std::string render_frame(const Collector& c, const ConsoleOptions& opts, double page_faults_per_s);
// One-line residency strip for a layer list: shade per layer.
std::string layer_strip(const std::vector<double>& ratios, bool unicode, bool color);
std::string human_bytes(std::uint64_t b);
// Replaces ASCII control bytes (0x00..0x1F, 0x7F), UTF-8 C1 controls (U+0080..U+009F),
// and invalid/lone high bytes with '?' so untrusted strings cannot inject terminal escapes.
std::string sanitize_terminal(const std::string& s);

}  // namespace xray
