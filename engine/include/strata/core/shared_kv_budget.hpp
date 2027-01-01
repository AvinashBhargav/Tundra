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

}  // namespace strata::core
