#pragma once

#include "strata/core/family_cache.hpp"
#include "strata/core/shared_kv_plan.hpp"

#include <array>
#include <memory>
#include <utility>

namespace strata::core {

// A ring belongs to a single loaded model and quantization. Never serialize
// instance IDs or compare them across processes.
struct PrefixProfile {
    const void* model = nullptr;
    uint64_t adapter = 0, steering = 0;
    int64_t chunk = 0;
    int layout = 1;
    bool deterministic = false;
    // A turn can start just beyond the last complete page. In that case
    // matching token IDs alone cannot establish identical reduction cuts.
    int64_t turn_boundary = 0;
    bool operator==(const PrefixProfile&) const = default;
};

inline int64_t prefix_cut(const std::vector<int64_t>& lead, const std::vector<int64_t>& other,
                          int64_t page, int64_t limit) {
    const int64_t cap = std::min<int64_t>(limit, (int64_t) std::min(lead.size(), other.size()) - 1);
    int64_t i = 0;
    while (i < cap && lead[i] == other[i]) ++i;
    return i >= 256 && page > 0 ? i / page * page : 0;
}

// Both page versions must split a greedy prompt at the same positions.
inline int64_t greedy_turn_boundary(const std::vector<int64_t>& ids, int64_t turn_token) {
    if (turn_token < 0 || ids.size() <= 256) return 0;
    const auto next = std::find(ids.begin() + 256, ids.end() - 1, turn_token);
    return next == ids.end() - 1 ? 0 : (next - ids.begin()) / 16 * 16;
}

inline std::vector<int64_t> greedy_junctions(const std::vector<int64_t>& ids, int64_t page,
                                             int64_t turn_token) {
    std::vector<int64_t> cuts;
    const int64_t limit = (int64_t) ids.size() - 1;
    if (page <= 0 || limit < 256) return cuts;
    for (int64_t pos = 256; pos <= limit; pos *= 2) {
        if (pos % page == 0) cuts.push_back(pos);
        if (pos > limit / 2) break;
    }
    const auto end = greedy_turn_boundary(ids, turn_token);
    if (end && end % page == 0 && std::find(cuts.begin(), cuts.end(), end) == cuts.end()) cuts.push_back(end);
    return cuts;
}

struct PrefixEpoch {
    uint64_t generation = 0;
    bool ready = false;
    uint64_t invalidate() { ready = false; return ++generation; }
    bool publish(uint64_t ticket, bool complete) {
        if (!complete || generation != ticket) return false;
        ready = true;
        return true;
    }
};

// Own one reference per immutable KV page. Lookups pin this entire path
// through a shared_ptr. Dropping a candidate, including during cancellation,
// never changes the active references. Only adopt() can create a new writer.
struct PrefixPath {
    SharedKvPageCore& core;
    std::vector<int32_t> pages;
    int64_t count = 0;
    explicit PrefixPath(SharedKvPageCore& c) : core(c) {}
    PrefixPath(const PrefixPath&) = delete;
    ~PrefixPath() { core.release_from(pages.data(), count, 0); }

    bool retain(const int32_t* src, int64_t mapped, int64_t cells, std::string& error) {
        if (cells <= 0 || cells % core.page_size || count || !src || cells / core.page_size > mapped)
            return false;
        pages.resize(cells / core.page_size);
        int64_t n = 0;
        return core.share_prefix(src, mapped, pages.data(), pages.size(), count, cells, n, error);
    }
    bool adopt(int32_t* dst, int64_t capacity, int64_t& active, int64_t cells, std::string& error) const {
        int64_t n = 0;
        return dst && cells > 0 && cells % core.page_size == 0 &&
               core.share_prefix(pages.data(), count, dst, capacity, active, cells, n, error);
    }
};

struct PrefixNode {
    PrefixProfile profile;
    PrefixEpoch epoch;
    std::vector<int64_t> tokens;
    std::shared_ptr<PrefixPath> path;
    std::array<int32_t, 2> previous{};
    bool matches(const PrefixProfile& key, const std::vector<int64_t>& prompt, int64_t limit) const {
        return epoch.ready && key == profile && !tokens.empty() && tokens.size() < prompt.size() &&
               (int64_t) tokens.size() <= limit && std::equal(tokens.begin(), tokens.end(), prompt.begin());
    }
};

struct ModelGeometry;
struct SessionState;

// All calls run on the serving thread between GPU windows. The family owns
// page mappings, the recurrent layout, and publication after the device fence.
template<class Sequence>
class FamilyCacheAdapter {
public:
    virtual ~FamilyCacheAdapter() = default;
    virtual FamilyCacheLayout layout() const = 0;
    int64_t page_size() const { return layout().page_cells; }
    virtual bool freeze(Sequence&, const PrefixProfile&, const std::vector<int64_t>&,
                        int64_t end, std::string&) = 0;
    virtual int64_t attach(Sequence&, const PrefixProfile&, const std::vector<int64_t>&,
                           int64_t after, int64_t limit, std::string&) = 0;
    virtual void evict(int64_t required_free) = 0;
};

using QsaCacheAdapter = FamilyCacheAdapter<SessionState>;
std::unique_ptr<QsaCacheAdapter> make_qsa_prefix_cache(SessionState&, const ModelGeometry&,
                                                           uint64_t reserve_bytes);

}  // namespace strata::core
