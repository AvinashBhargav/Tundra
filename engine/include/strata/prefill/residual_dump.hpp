// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

namespace strata::prefill {

// Diagnostic only. One raw FP32 [hc, n_embd] row per logical layer, after the
// FFN residual write and any steering. Each chunk replaces the previous row.
// Use an empty directory per cold prompt and read only after a successful prefill.
inline bool write_layer_last(const char* dir, int64_t layer, const float* row, size_t width, std::string& err) {
    const std::string path = std::string(dir) + "/L" + std::to_string(layer) + ".f32";
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f) {
        const size_t written = std::fwrite(row, sizeof(float), width, f);
        if (std::fclose(f) == 0 && written == width) return true;
    }
    err = "prefill: failed to write residual " + path;
    return false;
}

}  // namespace strata::prefill
