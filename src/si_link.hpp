// Link to a running Sonder-Inference: its process id (to attach without
// --pid) and which GGUF file backs each served model (so X-ray events carry
// SI's model id and model_instance_id). Reads either the serve --ready-file
// or GET /v1/sonder/health (process.pid and models[].file).
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "collector.hpp"
#include "json.hpp"

namespace xray {

struct SiInfo {
    std::uint32_t pid = 0;
    std::string instance_id;
    std::string url;
    std::vector<SiModelLink> models;
};

// Plain-HTTP GET of a loopback URL; returns the parsed JSON body (any status).
std::optional<Json> http_get_json(const std::string& url, const std::string& token, std::string& err,
                                  int* status = nullptr);

// Decodes an RFC 9112 chunked HTTP body with strict bounds and size limits.
bool decode_chunked_body(const std::string& body, std::string& out, std::string& err,
                         std::size_t max_bytes = 16u << 20);

// Reads `serve --ready-file` ({"url","pid","instance_id","api_version"}).
std::optional<SiInfo> read_ready_file(const std::string& path, std::string& err);

// When elevated, verifies that a PID obtained from --si / --si-ready-file belongs to the current user.
bool verify_si_target_pid(std::uint32_t pid, std::string& err);

// Fills pid, instance_id and models from a health document.
void apply_health(const Json& health, SiInfo& info);

// Polls <si_url>/v1/sonder/health and updates `info` only on HTTP 2xx JSON object responses.
bool fetch_si_health(const std::string& si_url, const std::string& token, SiInfo& info, std::string& err,
                     int* status_out = nullptr);

}  // namespace xray
