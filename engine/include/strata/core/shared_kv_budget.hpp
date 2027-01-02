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

// Only reserve growth beyond resident pages. A partial shared page may
// need a private copy on the next write. Full output reservation is opt-in.
struct SharedKvPressure {
    int64_t context, page_size;
    bool strict;

    int64_t pages(int64_t tokens) const {
        return tokens > 0 ? 1 + (tokens - 1) / page_size : 0;
    }
    int64_t growth(int64_t pos, int64_t remaining) const {
        const int64_t horizon = strict ? context : 16;
        const auto extra = std::clamp<int64_t>(remaining, 0, horizon);
        return std::max<int64_t>(0, pages(std::min(context, pos + extra)) - pages(pos));
    }
    int64_t incoming(int64_t prompt, int64_t max_new, int64_t resident, bool clone) const {
        const int64_t prefix = pages(prompt);
        const int64_t decode = growth(prompt, max_new - 1);
        return prefix - resident + std::max(decode, clone ? prefix : 0);
    }

    // Reclaim idle pages before applying the 92% watermark. Never gate
    // an existing writer or block the only request capable of progress.
    template<class Reclaim>
    static bool defer_kv_admission(int64_t total, int64_t free, int64_t active,
                                   int64_t need, Reclaim reclaim) {
        if (!active) return false;
        const auto target = std::max(need, total * 8 / 100 + 1);
        return free < target && !reclaim(target);
    }
};

}  // namespace strata::core
