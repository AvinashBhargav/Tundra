// SPDX-License-Identifier: MIT
// Wide fixed-VA device-array GDN conv, recurrence, multi-layer commit, and
// graph-safe self-commit snapshot/rollback kernels (T <= 32 runs).
#pragma once

#include "strata/kernels/batch_step_desc.hpp"

#include <cstdint>

namespace strata::kernels {

/// Floats required in `snapshot_buf` for `gdn_snapshot_self_commit_wide` and
/// `gdn_rollback_self_commit_wide` across `snapshot_slots` runs and `n_layers` layers.
/// Returns 0 on invalid inputs or byte-extent overflow.
inline uint64_t gdn_self_commit_snapshot_floats(const GdnPoolDesc& pool,
                                                int snapshot_slots, int n_layers) noexcept {
    if (!pool.valid(128) || snapshot_slots <= 0 || snapshot_slots > kBatchStepMaxRuns ||
        n_layers <= 0 || n_layers > pool.n_gdn_layers) {
        return 0ull;
    }
    const uint64_t max_floats = kBatchMaxByteExtent / sizeof(float);
    if (!batch_mul_add_le(static_cast<uint64_t>(snapshot_slots), static_cast<uint64_t>(n_layers),
                          0ull, max_floats)) {
        return 0ull;
    }
    const uint64_t total_layers =
        static_cast<uint64_t>(snapshot_slots) * static_cast<uint64_t>(n_layers);
    if (!batch_mul_add_le(total_layers, pool.layer_stride_floats, 0ull, max_floats)) {
        return 0ull;
    }
    return total_layers * pool.layer_stride_floats;
}

/// Graph-capturable pre-image snapshot for `kRunFlagValid | kRunFlagSelfCommit` runs across
/// `n_layers` layers starting at `layer_offset`.
/// Must run before Pass 1 when mixed steps use device-produced `keep_dev` counts discovered at Pass 2.
/// Clears `*snapshot_armed_dev` to 0, validates `d_runs` (rejecting known-invalid inline keep counts,
/// missing `keep_dev` pointers, duplicate slots, and overlapping row spans), and copies only
/// self-committing anchor runs into `snapshot_buf`, setting their bit in `*snapshot_armed_dev`.
/// Drafting runs perform zero snapshot traffic. Requires non-null `dev_err`.
bool gdn_snapshot_self_commit_wide(const GdnPoolDesc& pool, const GdnRunDesc* d_runs,
                                   int max_runs, int max_rows, int n_layers,
                                   float* snapshot_buf, int snapshot_slots,
                                   uint32_t* snapshot_armed_dev, void* stream,
                                   uint32_t* dev_err, int layer_offset = 0,
                                   const uint32_t* slot_epochs_dev = nullptr,
                                   uint32_t* host_err = nullptr);

/// Graph-capturable conditional rollback paired with `gdn_snapshot_self_commit_wide`.
/// On healthy steps (`*dev_err == kBatchErrOk`), exits immediately with zero memory traffic.
/// On failed steps (`*dev_err != kBatchErrOk`), restores the exact pre-image of every run whose
/// bit is set in `*snapshot_armed_dev` across all `n_layers` layers so the pool can be safely
/// retried after resetting `dev_err` and fixing the late `keep_dev` fault.
/// Requires non-null `dev_err`.
bool gdn_rollback_self_commit_wide(const GdnPoolDesc& pool, const GdnRunDesc* d_runs,
                                   int max_runs, int n_layers,
                                   const float* snapshot_buf, int snapshot_slots,
                                   const uint32_t* snapshot_armed_dev, void* stream,
                                   uint32_t* dev_err, int layer_offset = 0);

/// Wide fixed-VA device-array GDN conv + SiLU + L2 norm over `d_runs[0..max_runs-1]` (`max_runs <= 32`)
/// indexed into `pool` for GDN layer `gdn_layer`.
/// Runs with `kRunFlagValid == 0` are skipped with zero mutation. Runs with `kRunFlagSelfCommit`
/// are irrevocable one-row anchors (`row_count == 1`, inline `keep == 1`) that commit conv history
/// in-place during Pass 1; drafting runs leave history untouched.
/// Validates known-invalid inline keep counts, required `keep_dev` pointers, packed FP32 pool bounds,
/// and disjoint run spans before any mutation. Requires non-null `dev_err` (fails closed on null).
bool gdn_conv_l2_wide(const GdnPoolDesc& pool, int gdn_layer,
                      const GdnRunDesc* d_runs, int max_runs, int max_rows,
                      const float* qkv, const float* conv_w, float* h,
                      int qk_heads, float eps, void* stream,
                      uint32_t* dev_err,
                      const uint32_t* slot_epochs_dev = nullptr,
                      uint32_t* host_err = nullptr);

/// Wide fixed-VA device-array GDN recurrence + output norm over `d_runs[0..max_runs-1]` (`max_runs <= 32`)
/// indexed into `pool` for GDN layer `gdn_layer`.
/// Per-run hybrid self-commit: irrevocable `kRunFlagSelfCommit` runs (`row_count == 1`, inline `keep == 1`)
/// commit recurrent state S in-place in 1 pass, while drafting runs compute all `row_count` outputs
/// without mutating state S. Requires non-null `dev_err` (fails closed on null).
bool gdn_step_norm_wide(const GdnPoolDesc& pool, int gdn_layer,
                        const GdnRunDesc* d_runs, int max_runs, int max_rows,
                        const float* h, const float* gate, const float* beta,
                        const float* z, const float* gamma, float eps, float* y,
                        void* stream, uint32_t* dev_err,
                        const uint32_t* slot_epochs_dev = nullptr,
                        uint32_t* host_err = nullptr,
                        void* xq_out = nullptr);

/// Wide fixed-VA device-array multi-layer GDN commit over `d_runs[0..max_runs-1]` (`max_runs <= 32`)
/// and `n_layers` layers starting at `layer_offset`.
/// Runs with `kRunFlagValid == 0`, `kRunFlagSelfCommit`, `kRunFlagSkipReplay`, or `keep == 0` are skipped
/// with zero state/conv reads or mutations. Active replay runs commit `keep` accepted tokens (`1 + r`, inline
/// or via `keep_dev`) bit-identically to `gdn_commit_slots`.
/// Enforces disjoint row spans, unique slots, and `0 <= keep <= row_count` (and `keep == 1` for self-commit
/// runs using `keep_dev`) before any commit write. Requires non-null `dev_err` (fails closed on null).
bool gdn_commit_slots_wide(const GdnPoolDesc& pool, const GdnRunDesc* d_runs, int max_runs,
                           const float* qkv, const float* hidden,
                           const float* gate, const float* beta,
                           int max_rows, int n_layers, void* stream,
                           uint32_t* dev_err,
                           int layer_offset = 0,
                           const uint32_t* slot_epochs_dev = nullptr,
                           uint32_t* host_err = nullptr);

}  // namespace strata::kernels
