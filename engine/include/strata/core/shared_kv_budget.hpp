#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::core {

// Main hands its pages to the selected slot. Round each sequence separately.
// Keep a one-context floor even when that requires reducing expert residency.
struct SharedKvBudget {
    uint64_t pending = 0;
    uint64_t page = 0;
    int64_t granularity = 4;

    int64_t cells(int64_t ctx, int slots, uint64_t available, int64_t override_cells) const {
        if (override_cells > 0) return std::max(ctx, override_cells);
        const int64_t one = 1 + (ctx - 1) / granularity;
        const int64_t fit = page && available > pending ? (available - pending) / page : 0;
        return std::max(one, std::min(one * slots, fit)) * granularity;
    }
};

// Consult only at ingress. An admitted writer can consume the last block.
// At least one writer must make progress even with a full idle cache.
inline bool defer_kv_admission(int64_t total, int64_t used, int64_t active,
                               int64_t committed, int64_t incoming) {
    return active > 0 && (100 * used >= 92 * total || incoming > total - committed);
}

}  // namespace strata::core
