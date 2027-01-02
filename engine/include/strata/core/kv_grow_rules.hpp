// include/strata/core/kv_grow_rules.hpp - the elastic K/V (--kv-grow) once the expert cache is known.
//
// When --kv-grow is accepted at session init, every QSA pool lives in its own VMM range with physical memory for its
// first cells only (16,384 by default; layer.cpp). From then on a request may only run once its cells are mapped, so the
// K/V must be able to grow for the whole run. It grows in two ways: the expert cache gives it the chunks of slots just
// below the prompt path's loan (the experts there are given up), and when the cache has nothing to give, new VRAM.
// The cache can give slots only with a VMM range of its own, a residency table, an expert source to compute the given-up
// experts from, and a top above its floor; without one of those the K/V still grows, from new VRAM alone. (Before, the
// whole elastic K/V was switched off in that case while its pools stayed at their first cells, and a longer prompt wrote
// past them: an illegal memory access.)
#pragma once

#include "strata/core/layer_alias.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace strata::core {

struct KvGrowStart {
    bool on = false;          ///< the K/V grows before a request that needs more cells (the pools are elastic)
    bool from_cache = false;  ///< ... and the expert cache gives it slots; false: new VRAM only, the cache stays whole
};

/// `pools_elastic`: the session's pools were made elastic at init (qsa_kv_elastic()). `cache_vmm`: the expert cache
/// is one VMM range; `residency`: a residency table on the device and the host; `source`: an expert source; `top`: the
/// slot the K/V may take room below (the prompt path's loan starts there); `floor`: the slots the cache always keeps.
inline KvGrowStart kv_grow_start(bool pools_elastic, bool cache_vmm, bool residency, bool source, int64_t top,
                                 int64_t floor) {
    KvGrowStart s;
    s.on = pools_elastic;
    s.from_cache = pools_elastic && cache_vmm && residency && source && top > floor;
    return s;
}

/// The cells one grow maps for a request that needs `cells`: whole steps of `step` cells, at most the context.
inline int64_t kv_grow_target(int64_t cells, int64_t step, int64_t max_context) {
    return std::min<int64_t>(max_context, (cells + step - 1) / step * step);
}

struct KvColdCandidate {
    float heat = 0.0f;
    int32_t expert = -1;
    int32_t slot = -1;
    uint64_t slot_room = 0;
};

/// Pick the coldest candidate in `cold` (sorted hottest-first, so `cold[n - 1]` is coldest) that is strictly colder
/// than `moving_heat` and has `slot_room >= need_bytes`. Scanning past smaller-layer tail slots avoids head-of-line
/// blocking on mixed-quant / heterogeneous models where a single small `cold.back()` slot would otherwise force every
/// subsequent hotter large-layer expert in `[kvg.lo, kvg.top)` to evict directly to RAM. Breaks exact-heat ties in
/// favor of the tightest fitting slot. Returns `-1` if no candidate fits.
inline int64_t kv_ensure_pick_cold_victim(const KvColdCandidate* cold, size_t n, float moving_heat,
                                          uint64_t need_bytes) {
    if (cold == nullptr || n == 0 || need_bytes == 0) return -1;
    int64_t best = -1;
    for (size_t k = n; k-- > 0;) {
        if (!(cold[k].heat < moving_heat)) break;   // sorted hottest-first: earlier entries are >= moving_heat
        if (best >= 0 && cold[k].heat > cold[(size_t) best].heat) break;   // strictly hotter than coldest fit
        if (cold[k].slot_room >= need_bytes) {
            if (best < 0 || cold[k].slot_room < cold[(size_t) best].slot_room) best = (int64_t) k;
        }
    }
    return best;
}

/// Minimum starting slot index `lend()` may borrow from `xcache` (`first = slots - need_p >= min_first`).
/// While elastic K/V (`--kv-grow`) holds unmapped VMM chunks in `[kvg_lo, kvg_top)` (`kvg_from_cache && kvg_lo < kvg_top`),
/// `#2090`'s earlier-loan fallback must stay at or above `kvg_top` so prompt buffers never relayout into unmapped VMM pages.
inline int64_t kv_lend_min_first(int64_t lend_keep, bool kvg_from_cache, int64_t kvg_lo, int64_t kvg_top) {
    return (kvg_from_cache && kvg_lo < kvg_top) ? std::max<int64_t>(lend_keep, kvg_top) : lend_keep;
}

/// Update `host_res` synchronously for every logical layer sharing the physical weight slot of `(layer, ex)`.
inline void set_alias_residency(std::vector<int32_t>& host_res, const LayerAlias& alias, int64_t n_expert,
                                int64_t layer, int64_t ex, int32_t slot) {
    if (n_expert <= 0 || layer < 0 || ex < 0 || ex >= n_expert) return;
    if (alias.has_aliasing()) {
        for (int32_t k : alias.group(layer)) {
            const size_t idx = static_cast<size_t>(k) * static_cast<size_t>(n_expert) + static_cast<size_t>(ex);
            if (idx < host_res.size()) host_res[idx] = slot;
        }
    } else {
        const size_t idx = static_cast<size_t>(layer) * static_cast<size_t>(n_expert) + static_cast<size_t>(ex);
        if (idx < host_res.size()) host_res[idx] = slot;
    }
}

/// Convenience overload taking a flattened residency index `idx = layer * n_expert + ex`.
inline void set_alias_residency_idx(std::vector<int32_t>& host_res, const LayerAlias& alias, int64_t n_expert,
                                    int32_t idx, int32_t slot) {
    if (idx < 0 || n_expert <= 0) return;
    set_alias_residency(host_res, alias, n_expert, static_cast<int64_t>(idx) / n_expert,
                        static_cast<int64_t>(idx) % n_expert, slot);
}

/// Combined heat score for a physical expert slot owned by `canonical_idx`: sums adaptive routing `usage` across all
/// logical layers in the alias group and takes the hottest (minimum) profile `rank`. Identical to the single-layer
/// formula when `!alias.has_aliasing()`.
inline float kv_borrow_heat(const LayerAlias& alias, int64_t n_expert, int32_t canonical_idx,
                            const std::vector<int32_t>& rank, const std::vector<float>& usage) {
    if (canonical_idx < 0 || n_expert <= 0) return -std::numeric_limits<float>::infinity();
    if (!alias.has_aliasing()) {
        const size_t idx = static_cast<size_t>(canonical_idx);
        const float u = idx < usage.size() ? usage[idx] : 0.0f;
        const int32_t r = idx < rank.size() ? rank[idx] : std::numeric_limits<int32_t>::max();
        return u * 1048576.0f - static_cast<float>(r);
    }
    const int64_t layer = static_cast<int64_t>(canonical_idx) / n_expert;
    const int64_t ex = static_cast<int64_t>(canonical_idx) % n_expert;
    float u = 0.0f;
    int32_t best_rank = std::numeric_limits<int32_t>::max();
    for (int32_t k : alias.group(layer)) {
        const size_t idx = static_cast<size_t>(k) * static_cast<size_t>(n_expert) + static_cast<size_t>(ex);
        if (idx < usage.size()) u += usage[idx];
        if (idx < rank.size() && rank[idx] < best_rank) best_rank = rank[idx];
    }
    return u * 1048576.0f - static_cast<float>(best_rank);
}

/// Build physical-slot ownership (`owner[slot] -> canonical residency index`) and deduplicated cold victim candidates
/// in `[kvg_top, slots)` sorted hottest-first. For aliased models (e.g. 48 logical / 40 unique layers), each physical
/// slot is owned strictly by its canonical layer and appears at most once in `cold`.
template <class SlotRoomFn>
inline void kv_build_borrow_tables(const std::vector<int32_t>& host_res, const LayerAlias& alias, int64_t n_expert,
                                   int64_t slots, int64_t kvg_top, const std::vector<int32_t>& rank,
                                   const std::vector<float>& usage, SlotRoomFn&& slot_room,
                                   std::vector<int32_t>& owner, std::vector<KvColdCandidate>& cold) {
    owner.assign(slots > 0 ? static_cast<size_t>(slots) : size_t{0}, -1);
    cold.clear();
    if (slots <= 0 || n_expert <= 0) return;
    for (size_t i = 0; i < host_res.size(); ++i) {
        const int32_t s = host_res[i];
        if (s < 0 || s >= slots) continue;
        const int64_t layer = static_cast<int64_t>(i) / n_expert;
        if (alias.has_aliasing() && !alias.is_canonical(layer)) continue;
        owner[static_cast<size_t>(s)] = static_cast<int32_t>(i);
    }
    const int64_t start_s = std::max<int64_t>(0, kvg_top);
    if (start_s < slots) {
        cold.reserve(static_cast<size_t>(slots - start_s));
        for (int64_t s = start_s; s < slots; ++s) {
            const int32_t oi = owner[static_cast<size_t>(s)];
            if (oi >= 0) {
                cold.push_back({kv_borrow_heat(alias, n_expert, oi, rank, usage), oi, static_cast<int32_t>(s),
                                static_cast<uint64_t>(slot_room(static_cast<int32_t>(s)))});
            }
        }
        std::sort(cold.begin(), cold.end(),
                  [](const KvColdCandidate& a, const KvColdCandidate& b) { return a.heat > b.heat; });
    }
}

/// Commit a borrow migration: move `oi`'s alias group from `lo_slot` into `vs`, evict `vi`'s alias group to
/// `not_resident`, and update `owner[vs]` and `owner[lo_slot]`.
inline void kv_commit_borrow_move(std::vector<int32_t>& host_res, std::vector<int32_t>& owner,
                                  const LayerAlias& alias, int64_t n_expert, int32_t lo_slot, int32_t oi, int32_t vi,
                                  int32_t vs, int32_t not_resident = -1) {
    set_alias_residency_idx(host_res, alias, n_expert, oi, vs);
    set_alias_residency_idx(host_res, alias, n_expert, vi, not_resident);
    if (vs >= 0 && static_cast<size_t>(vs) < owner.size()) owner[static_cast<size_t>(vs)] = oi;
    if (lo_slot >= 0 && static_cast<size_t>(lo_slot) < owner.size()) owner[static_cast<size_t>(lo_slot)] = -1;
}

/// Commit a borrow eviction: evict `oi`'s entire alias group from `lo_slot` to `not_resident` and clear `owner[lo_slot]`.
inline void kv_commit_borrow_evict(std::vector<int32_t>& host_res, std::vector<int32_t>& owner,
                                   const LayerAlias& alias, int64_t n_expert, int32_t lo_slot, int32_t oi,
                                   int32_t not_resident = -1) {
    set_alias_residency_idx(host_res, alias, n_expert, oi, not_resident);
    if (lo_slot >= 0 && static_cast<size_t>(lo_slot) < owner.size()) owner[static_cast<size_t>(lo_slot)] = -1;
}

/// Select the next non-resident, non-queued canonical expert from `profile` that fits in `room` bytes.
/// Caller resets `if (too_large < pi) pi = too_large; too_large = SIZE_MAX;` once per returned slot before looping.
template <class ProfileEntry, class BlobBytesFn>
inline bool kv_refill_next_canonical(const std::vector<ProfileEntry>& profile, size_t& pi, size_t& too_large,
                                     const std::vector<int32_t>& host_res, const LayerAlias& alias, int64_t n_expert,
                                     const std::vector<uint8_t>& queued_canon, uint64_t room, BlobBytesFn&& blob_bytes,
                                     size_t& out_ci, int32_t& out_cl, int32_t& out_ce, uint64_t& out_bytes) {
    if (n_expert <= 0) return false;
    while (pi < profile.size()) {
        const auto [l, e] = profile[pi];
        const int32_t cl = alias.has_aliasing() ? alias.canonical(l) : static_cast<int32_t>(l);
        const int32_t ce = static_cast<int32_t>(e);
        if (cl < 0 || ce < 0 || ce >= n_expert) {
            ++pi;
            continue;
        }
        const size_t ci = static_cast<size_t>(cl) * static_cast<size_t>(n_expert) + static_cast<size_t>(ce);
        if (ci >= host_res.size() || host_res[ci] >= 0 || (ci < queued_canon.size() && queued_canon[ci] != 0)) {
            ++pi;
            continue;
        }
        const uint64_t eb = static_cast<uint64_t>(blob_bytes(cl, ce));
        if (eb > room) {
            if (pi < too_large) too_large = pi;
            ++pi;
            continue;
        }
        out_ci = ci;
        out_cl = cl;
        out_ce = ce;
        out_bytes = eb;
        ++pi;
        return true;
    }
    return false;
}

/// Publish refilled `(canonical residency index, slot)` pairs to every logical layer in each alias group.
inline void kv_commit_refill(std::vector<int32_t>& host_res, const LayerAlias& alias, int64_t n_expert,
                             const std::vector<std::pair<size_t, int32_t>>& filled) {
    for (const auto& [ci, s] : filled) {
        set_alias_residency_idx(host_res, alias, n_expert, static_cast<int32_t>(ci), s);
    }
}

}  // namespace strata::core
