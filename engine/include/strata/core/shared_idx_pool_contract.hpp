// Shared FP32 QSA index. Each physical KV page holds one (v1) or four
// (v2) complete quartet rows. The private dead row never follows the last
// completed row into a sibling page. Forks copy whole physical pages.
#pragma once

#include "strata/core/shared_kv_plan.hpp"
#include "strata/memory/paged_kv.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::core::shared_idx_pool {

inline constexpr int64_t kExpectedIdxBlock = 4;
inline constexpr int64_t kExpectedIdxDim = 128;
inline constexpr int64_t kExpectedIdxHeads = 4;
inline constexpr uint64_t kIdxRowBytes = static_cast<uint64_t>(kExpectedIdxDim) * sizeof(float);  // 512 B

inline bool parse_bool_env(const char* v) {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline bool shared_idx_pool_enabled() {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL) || defined(SYCL_LANGUAGE_VERSION)
    return false;
#else
    static const bool on = [] {
        const auto* setting = std::getenv("STRATA_SHARED_IDX_POOL");
        return !setting || parse_bool_env(setting);
    }();
    return on;
#endif
}

inline constexpr bool shared_idx_pool_eligible(int64_t idx_block, int64_t page_size, int64_t idx_dim,
                                               int64_t total_pages) {
    return idx_block == kExpectedIdxBlock &&
           (page_size == 4 || page_size == 16) &&
           idx_dim == kExpectedIdxDim &&
           total_pages > 0 && total_pages <= INT32_MAX / (page_size / kExpectedIdxBlock);
}

struct SharedIdxVramBudget {
    uint64_t private_bytes = 0;   // n_sessions * n_qsa_layers * (max_ctx / 4 + 2) * 512 B
    uint64_t pooled_bytes = 0;    // n_qsa_layers * ceil(total_pooled_cells / 4) * 512 B
    int64_t saved_bytes = 0;      // private_bytes - pooled_bytes
};

inline constexpr SharedIdxVramBudget compute_vram_budget(int64_t n_qsa_layers, int64_t n_sessions, int64_t max_ctx,
                                                         int64_t total_pooled_cells,
                                                         int64_t idx_block = kExpectedIdxBlock,
                                                         int64_t idx_dim = kExpectedIdxDim) {
    SharedIdxVramBudget b{};
    if (n_qsa_layers <= 0 || n_sessions <= 0 || max_ctx <= 0 || total_pooled_cells <= 0 ||
        idx_block <= 0 || idx_dim <= 0) {
        return b;
    }
    const uint64_t row_b = static_cast<uint64_t>(idx_dim) * sizeof(float);
    const uint64_t priv_rows = static_cast<uint64_t>(max_ctx / idx_block + 2);
    const uint64_t pool_rows = static_cast<uint64_t>((total_pooled_cells + idx_block - 1) / idx_block);
    b.private_bytes = static_cast<uint64_t>(n_sessions) * static_cast<uint64_t>(n_qsa_layers) * priv_rows * row_b;
    b.pooled_bytes = static_cast<uint64_t>(n_qsa_layers) * pool_rows * row_b;
    b.saved_bytes = static_cast<int64_t>(b.private_bytes) - static_cast<int64_t>(b.pooled_bytes);
    return b;
}

// ---- Exact FP32 scorer matching qsa_select.cu block_scores_multi_body / block_scores_rows_body ----

inline float score_key_fp32(const float* key, const float* q_idx) {
    float score = 0.0f;
    for (int h = 0; h < kExpectedIdxHeads; ++h) {
        const float* qh = q_idx + h * kExpectedIdxDim;
        float lane_sum[32];
        for (int lane = 0; lane < 32; ++lane) {
            const int o = lane * 4;
            lane_sum[lane] = key[o + 0] * qh[o + 0] + key[o + 1] * qh[o + 1] +
                             key[o + 2] * qh[o + 2] + key[o + 3] * qh[o + 3];
        }
        for (int off = 16; off > 0; off >>= 1) {
            float next[32];
            for (int lane = 0; lane < 32; ++lane) next[lane] = lane_sum[lane] + lane_sum[lane ^ off];
            for (int lane = 0; lane < 32; ++lane) lane_sum[lane] = next[lane];
        }
        const float d = lane_sum[0];
        score += d > 0.0f ? d : 0.0f;
    }
    return score;
}

// ---- Pure-CPU Reference Model (CoW SharedKvPageCore + Paged idx_pooled vs Private Linear Oracle) ----

struct PagedIdxSession {
    std::vector<int32_t> page_table;       // [max_pages] logical block -> phys page (-1 unmapped)
    int64_t max_pages = 0;
    int64_t active_pages = 0;
    int64_t n_cells = 0;
    std::vector<std::vector<float>> tail;  // [n_layers][3 * 128]
    std::vector<std::vector<float>> dead;  // [n_layers][128]
};

struct SharedIdxPoolModel {
    int64_t n_layers = 0;
    int64_t total_pages = 0;
    int64_t page_size = kExpectedIdxBlock;
    memory::PagedKvLayout layout{};
    SharedKvPageCore core;
    std::vector<std::vector<float>> arena_pooled;  // [n_layers][total_pages * quartets * 128]
    std::vector<PagedIdxSession> sessions;

    void init(int64_t layers, int64_t t_pages, int64_t n_sessions, int64_t max_pages, int64_t cells = 4) {
        n_layers = layers;
        total_pages = t_pages;
        layout = memory::PagedKvLayout::for_cells(cells);
        page_size = layout.cells();
        core.init(t_pages, page_size);
        arena_pooled.assign(static_cast<size_t>(layers),
                            std::vector<float>(static_cast<size_t>(t_pages * layout.quartets() * kExpectedIdxDim), 0.0f));
        sessions.resize(static_cast<size_t>(n_sessions));
        for (int64_t s = 0; s < n_sessions; ++s) {
            PagedIdxSession& ss = sessions[static_cast<size_t>(s)];
            ss.max_pages = max_pages;
            ss.active_pages = 0;
            ss.n_cells = 0;
            ss.page_table.assign(static_cast<size_t>(max_pages), -1);
            ss.tail.assign(static_cast<size_t>(layers), std::vector<float>(static_cast<size_t>(3 * kExpectedIdxDim), 0.0f));
            ss.dead.assign(static_cast<size_t>(layers), std::vector<float>(static_cast<size_t>(kExpectedIdxDim), 0.0f));
        }
    }

    bool prepare_write(int64_t sid, int64_t pos0, int64_t n_tokens, std::string& err) {
        PagedIdxSession& ss = sessions[static_cast<size_t>(sid)];
        const SharedKvPrepareResult res =
            core.prepare_write(ss.page_table.data(), ss.max_pages, ss.active_pages, pos0, n_tokens, err);
        if (!res.ok) return false;
        for (const SharedKvCowCopy& cc : res.cow_copies) {
            for (int64_t l = 0; l < n_layers; ++l) {
                std::memcpy(arena_pooled[static_cast<size_t>(l)].data() + static_cast<size_t>(cc.dst * layout.quartets() * kExpectedIdxDim),
                            arena_pooled[static_cast<size_t>(l)].data() + static_cast<size_t>(cc.src * layout.quartets() * kExpectedIdxDim),
                            kIdxRowBytes * layout.quartets());
            }
        }
        return true;
    }

    bool share_prefix(int64_t from_sid, int64_t to_sid, int64_t upto_cells, std::string& err) {
        PagedIdxSession& f = sessions[static_cast<size_t>(from_sid)];
        PagedIdxSession& t = sessions[static_cast<size_t>(to_sid)];
        int64_t n_pages = 0;
        if (!core.share_prefix(f.page_table.data(), f.max_pages, t.page_table.data(), t.max_pages,
                               t.active_pages, upto_cells, n_pages, err)) {
            return false;
        }
        t.n_cells = upto_cells;
        t.tail = f.tail;
        t.dead = f.dead;
        return true;
    }

    bool clone_prefix(int64_t from_sid, int64_t to_sid, int64_t upto_cells, std::string& err) {
        PagedIdxSession& f = sessions[static_cast<size_t>(from_sid)];
        PagedIdxSession& t = sessions[static_cast<size_t>(to_sid)];
        std::vector<int32_t> src_p, dst_p;
        if (!core.clone_prefix(f.page_table.data(), f.max_pages, t.page_table.data(), t.max_pages,
                               t.active_pages, upto_cells, src_p, dst_p, err)) {
            return false;
        }
        for (size_t i = 0; i < src_p.size(); ++i) {
            for (int64_t l = 0; l < n_layers; ++l) {
                std::memcpy(arena_pooled[static_cast<size_t>(l)].data() + static_cast<size_t>(dst_p[i] * layout.quartets() * kExpectedIdxDim),
                            arena_pooled[static_cast<size_t>(l)].data() + static_cast<size_t>(src_p[i] * layout.quartets() * kExpectedIdxDim),
                            kIdxRowBytes * layout.quartets());
            }
        }
        t.n_cells = upto_cells;
        t.tail = f.tail;
        t.dead = f.dead;
        return true;
    }

    void release_from(int64_t sid, int64_t first_logical_page) {
        PagedIdxSession& ss = sessions[static_cast<size_t>(sid)];
        core.release_from(ss.page_table.data(), ss.active_pages, first_logical_page);
        const int64_t keep_cells = first_logical_page * page_size;
        if (ss.n_cells > keep_cells) ss.n_cells = keep_cells;
    }

    // Simulates native_qsa_indexer_append (paged): writes the mapped quartet row only (never b + 1).
    bool append_cell(int64_t sid, int64_t layer, int64_t pos, const float* raw128, bool skip_cow_check = false) {
        PagedIdxSession& ss = sessions[static_cast<size_t>(sid)];
        const int64_t b = pos / page_size;
        const int64_t slot = pos % kExpectedIdxBlock;
        if (b < 0 || b >= ss.max_pages) return false;
        const int32_t pb = ss.page_table[static_cast<size_t>(b)];
        if (pb < 0 || pb >= total_pages) return false;
        if (!skip_cow_check && core.refcount[static_cast<size_t>(pb)] != 1u) return false;

        auto& tl = ss.tail[static_cast<size_t>(layer)];
        auto& dl = ss.dead[static_cast<size_t>(layer)];
        auto& pl = arena_pooled[static_cast<size_t>(layer)];
        if (slot < 3) {
            std::memcpy(tl.data() + static_cast<size_t>(slot * kExpectedIdxDim), raw128, kIdxRowBytes);
        }
        if (pos == 0 || slot == 3) {
            float mean[kExpectedIdxDim];
            for (int d = 0; d < kExpectedIdxDim; ++d) {
                float sum = (pos == 0) ? raw128[d] : tl[static_cast<size_t>(d)];
                for (int j = 1; j < 4; ++j) {
                    sum += (pos == 0 || j == 3) ? raw128[d] : tl[static_cast<size_t>(j * kExpectedIdxDim + d)];
                }
                mean[d] = 0.25f * sum;
            }
            const auto row = memory::quartet_row(ss.page_table.data(), pos / kExpectedIdxBlock, layout.shift());
            std::memcpy(pl.data() + static_cast<size_t>(row * kExpectedIdxDim), mean, kIdxRowBytes);
            if (pos == 0) std::memcpy(dl.data(), mean, kIdxRowBytes);
        }
        if (pos + 1 > ss.n_cells) ss.n_cells = pos + 1;
        return true;
    }

    // Simulates qsa_idx_gather_paged for prefill: materializes [0..n_bid-1] + dead at [n_bid].
    bool gather_linear(int64_t sid, int64_t layer, int64_t n_bid, std::vector<float>& dst) const {
        const PagedIdxSession& ss = sessions[static_cast<size_t>(sid)];
        if (n_bid < 0 || n_bid > ss.max_pages * layout.quartets()) return false;
        dst.assign(static_cast<size_t>((n_bid + 1) * kExpectedIdxDim), 0.0f);
        const auto& pl = arena_pooled[static_cast<size_t>(layer)];
        for (int64_t b = 0; b < n_bid; ++b) {
            const int32_t pb = memory::quartet_row(ss.page_table.data(), b, layout.shift());
            if (pb < 0 || pb >= total_pages * layout.quartets()) return false;
            std::memcpy(dst.data() + static_cast<size_t>(b * kExpectedIdxDim),
                        pl.data() + static_cast<size_t>(pb * kExpectedIdxDim), kIdxRowBytes);
        }
        std::memcpy(dst.data() + static_cast<size_t>(n_bid * kExpectedIdxDim),
                    ss.dead[static_cast<size_t>(layer)].data(), kIdxRowBytes);
        return true;
    }

    // Simulates qsa_block_scores_paged: reads the mapped quartet row for b < n_bid, dead for b == n_bid.
    bool score_blocks_paged(int64_t sid, int64_t layer, int64_t n_kv, const float* q_idx,
                            std::vector<float>& scores_out) const {
        const PagedIdxSession& ss = sessions[static_cast<size_t>(sid)];
        const int64_t n_bid = n_kv / kExpectedIdxBlock;
        if (n_bid < 0 || n_bid > ss.max_pages * layout.quartets()) return false;
        scores_out.assign(static_cast<size_t>(n_bid + 1), 0.0f);
        const auto& pl = arena_pooled[static_cast<size_t>(layer)];
        for (int64_t b = 0; b < n_bid; ++b) {
            const int32_t pb = memory::quartet_row(ss.page_table.data(), b, layout.shift());
            if (pb < 0 || pb >= total_pages * layout.quartets()) return false;
            scores_out[static_cast<size_t>(b)] = score_key_fp32(pl.data() + static_cast<size_t>(pb * kExpectedIdxDim), q_idx);
        }
        float tail_sc = score_key_fp32(ss.dead[static_cast<size_t>(layer)].data(), q_idx);
        if (n_kv % kExpectedIdxBlock != 0) tail_sc += 1e9f;
        scores_out[static_cast<size_t>(n_bid)] = tail_sc;
        return true;
    }

    // Simulates conversation_kv_save / restore for idx_pooled (byte-identical to linear image!).
    bool save_snapshot_idx(int64_t sid, int64_t layer, int64_t upto, std::vector<float>& img) const {
        const int64_t n_completed = upto / kExpectedIdxBlock;
        return gather_linear(sid, layer, n_completed, img);
    }

    bool restore_snapshot_idx(int64_t sid, int64_t layer, int64_t upto, const std::vector<float>& img,
                              std::string& err) {
        const PagedIdxSession& ss = sessions[static_cast<size_t>(sid)];
        const int64_t n_completed = upto / kExpectedIdxBlock;
        if (upto < 0 || n_completed > ss.max_pages * layout.quartets() ||
            img.size() < static_cast<size_t>((n_completed + 1) * kExpectedIdxDim)) {
            err = "snapshot idx image too small";
            return false;
        }
        auto& pl = arena_pooled[static_cast<size_t>(layer)];
        for (int64_t b = 0; b < n_completed; ++b) {
            const int32_t pb = memory::quartet_row(ss.page_table.data(), b, layout.shift());
            if (pb < 0 || pb >= total_pages * layout.quartets()) { err = "unmapped page on restore"; return false; }
            std::memcpy(pl.data() + static_cast<size_t>(pb * kExpectedIdxDim),
                        img.data() + static_cast<size_t>(b * kExpectedIdxDim), kIdxRowBytes);
        }
        std::memcpy(sessions[static_cast<size_t>(sid)].dead[static_cast<size_t>(layer)].data(),
                    img.data() + static_cast<size_t>(n_completed * kExpectedIdxDim), kIdxRowBytes);
        return true;
    }
};

}  // namespace strata::core::shared_idx_pool
