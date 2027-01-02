// SPDX-License-Identifier: MIT
// Wide fixed-VA device-array GDN conv, recurrence, and multi-layer commit kernels
// with per-run hybrid self-commit (T <= 32 runs).
#include "strata/kernels/gdn_wide.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/core/geometry.hpp"
#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int S = 128;
static_assert(S == strata::core::kCompiledGeometry.ssm_state_size,
              "gdn_wide is compiled for core/geometry.hpp");
constexpr int RG = 4;
constexpr int RPG = S / RG;
constexpr unsigned kSnapshotBlocksPerLayer = 64u;

#if !defined(__HIPCC__)

struct GdnQ81 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(GdnQ81) == 36, "GdnQ81 must be 36 bytes");

__device__ __forceinline__ void gdn_q8_1_store(GdnQ81* __restrict__ xq, size_t idx, float xi) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = q8_1_finite(q81_div(amax, 127.0f));
    const int8_t q = q8_1_quant(xi, d, amax);
    xq[idx / 32].qs[idx % 32] = q;
    if (idx % 32 == 0) xq[idx / 32].ds = q8_1_ds(d, sum);
}

__device__ __forceinline__ void gdn_step_commit_body(float* __restrict__ state,
                                                     const float* __restrict__ hbuf, int C,
                                                     const float* __restrict__ gate,
                                                     const float* __restrict__ beta,
                                                     int h_k, int h_v, int n) {
    __shared__ float sk[S];
    __shared__ float red[RG][32];
    const int head = (int) blockIdx.x;
    const int col_local = (int) threadIdx.x;
    const int col = (int) blockIdx.y * 32 + col_local;
    const int rg = (int) threadIdx.y;
    const int tid = rg * 32 + col_local;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    float s[RPG];
    float* base = state + (static_cast<size_t>(rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = static_cast<size_t>(h_v) * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + static_cast<size_t>(t) * C;
        __syncthreads();
        sk[tid] = ht[qk + qh * S + tid];
        __syncthreads();
        const float g = __expf(gate[static_cast<size_t>(t) * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][col_local] = kv;
        __syncthreads();
        const float kv_col = red[0][col_local] + red[1][col_local] + red[2][col_local] + red[3][col_local];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) *
                            beta[static_cast<size_t>(t) * h_v + head];
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
    }
#if defined(__CUDA_ARCH__)
    asm volatile("" : "+l"(base));
#endif
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
}

__global__ void gdn_wide_publish_err_kernel(uint32_t* dev_err, uint32_t* host_err, uint32_t code) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        batch_publish_err(dev_err, host_err, code);
    }
}

__global__ void __launch_bounds__(32) gdn_validate_runs_kernel(
    GdnPoolDesc pool, int layer_offset, int n_layers,
    const GdnRunDesc* __restrict__ d_runs, int max_runs, int max_rows,
    const uint32_t* __restrict__ slot_epochs_dev,
    bool read_keep_dev,
    uint32_t* dev_err, uint32_t* host_err) {
    if (batch_err_sticky(dev_err)) return;
    const int lane = (int) threadIdx.x;
    uint32_t err = kBatchErrOk;
    if (lane == 0) {
        if (!pool.valid(S) || d_runs == nullptr) {
            err = (d_runs == nullptr || pool.base == nullptr) ? kBatchErrNullPtr : kBatchErrInvalidArg;
        } else if (layer_offset < 0 || n_layers <= 0 || layer_offset > pool.n_gdn_layers - n_layers ||
                   max_runs < 1 || max_runs > kBatchStepMaxRuns || max_rows < 1) {
            err = kBatchErrBounds;
        }
    }
    if (__ballot_sync(0xffffffffu, err != kBatchErrOk) == 0u) {
        int32_t my_slot = -1;
        int32_t my_first = 0;
        int32_t my_end = 0;
        if (lane < max_runs) {
            const GdnRunDesc r = d_runs[lane];
            constexpr uint32_t kKnownRunFlags =
                kRunFlagValid | kRunFlagSelfCommit | kRunFlagSkipReplay | kRunFlagUseKeepPtr;
            if ((r.self_commit_flag & ~kKnownRunFlags) != 0u) {
                err = kBatchErrInvalidArg;
            } else if ((r.self_commit_flag & kRunFlagValid) != 0u) {
                const bool is_self_commit = (r.self_commit_flag & kRunFlagSelfCommit) != 0u;
                const bool skip_replay = (r.self_commit_flag & kRunFlagSkipReplay) != 0u;
                const bool use_keep_ptr = (r.self_commit_flag & kRunFlagUseKeepPtr) != 0u;
                if (r.slot_id < 0 || r.slot_id >= pool.max_slots ||
                    r.row_count < 1 || r.first_row < 0 || r.first_row > max_rows - r.row_count) {
                    err = kBatchErrBounds;
                } else if (is_self_commit && r.row_count != 1) {
                    err = kBatchErrInvalidArg;
                } else if (slot_epochs_dev != nullptr && __ldg(slot_epochs_dev + r.slot_id) != r.epoch) {
                    err = kBatchErrEpoch;
                } else {
                    if (is_self_commit) {
                        // Self-commit denotes an irrevocable one-row anchor (keep == 1).
                        if (use_keep_ptr) {
                            if (r.keep_dev == nullptr) {
                                err = kBatchErrNullPtr;
                            } else if (read_keep_dev) {
                                const int32_t kv = __ldg(r.keep_dev);
                                if (kv < 0 || kv > r.row_count) err = kBatchErrBounds;
                                else if (kv != 1) err = kBatchErrInvalidArg;
                            }
                        } else if (r.keep < 0 || r.keep > r.row_count) {
                            err = kBatchErrBounds;
                        } else if (r.keep != 1) {
                            err = kBatchErrInvalidArg;
                        }
                    } else if (!skip_replay) {
                        // Validate known-invalid inline keep and required keep_dev pointer
                        // BEFORE Pass 1 so invalid counts never mutate self-committing anchors.
                        if (use_keep_ptr) {
                            if (r.keep_dev == nullptr) {
                                err = kBatchErrNullPtr;
                            } else if (read_keep_dev) {
                                const int32_t kv = __ldg(r.keep_dev);
                                if (kv < 0 || kv > r.row_count) err = kBatchErrBounds;
                            }
                        } else if (r.keep < 0 || r.keep > r.row_count) {
                            err = kBatchErrBounds;
                        }
                    }
                    if (err == kBatchErrOk) {
                        my_slot = r.slot_id;
                        my_first = r.first_row;
                        my_end = r.first_row + r.row_count;
                    }
                }
            }
        }
        // Consistently enforce unique slots AND disjoint row spans across forward,
        // snapshot, and standalone commit/replay.
        for (int k = 0; k < max_runs; ++k) {
            const int32_t other_slot = __shfl_sync(0xffffffffu, my_slot, k);
            const int32_t other_first = __shfl_sync(0xffffffffu, my_first, k);
            const int32_t other_end = __shfl_sync(0xffffffffu, my_end, k);
            if (err == kBatchErrOk && lane < max_runs && k < lane && my_slot >= 0 && other_slot >= 0) {
                if (my_slot == other_slot || (my_first < other_end && other_first < my_end)) {
                    err = kBatchErrInvalidArg;
                }
            }
        }
    }
    const unsigned bad = __ballot_sync(0xffffffffu, err != kBatchErrOk);
    if (bad != 0u) {
        const uint32_t first_err = __shfl_sync(0xffffffffu, err, __ffs(bad) - 1);
        if (lane == 0) batch_publish_err(dev_err, host_err, first_err);
    }
}

__global__ void __launch_bounds__(32) gdn_snapshot_arm_kernel(
    const GdnRunDesc* __restrict__ d_runs, int max_runs,
    uint32_t* __restrict__ snapshot_armed_dev,
    const uint32_t* __restrict__ dev_err) {
    const int lane = (int) threadIdx.x;
    if (batch_err_sticky(dev_err)) {
        if (lane == 0 && snapshot_armed_dev != nullptr) *snapshot_armed_dev = 0u;
        return;
    }
    bool is_sc = false;
    if (lane < max_runs) {
        const GdnRunDesc r = d_runs[lane];
        is_sc = ((r.self_commit_flag & (kRunFlagValid | kRunFlagSelfCommit)) ==
                 (kRunFlagValid | kRunFlagSelfCommit));
    }
    const uint32_t mask = __ballot_sync(0xffffffffu, is_sc);
    if (lane == 0 && snapshot_armed_dev != nullptr) *snapshot_armed_dev = mask;
}

__device__ __forceinline__ void gdn_copy_layer_floats(float* __restrict__ dst,
                                                      const float* __restrict__ src,
                                                      uint64_t n_floats) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                         static_cast<uint64_t>(threadIdx.x);
    if ((n_floats & 3ull) == 0ull &&
        ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u) {
        const uint64_t n_vec = n_floats >> 2;
        float4* const d4 = reinterpret_cast<float4*>(dst);
        const float4* const s4 = reinterpret_cast<const float4*>(src);
        for (uint64_t i = tid; i < n_vec; i += stride) d4[i] = s4[i];
    } else {
        for (uint64_t i = tid; i < n_floats; i += stride) dst[i] = src[i];
    }
}

__global__ void __launch_bounds__(256) gdn_snapshot_copy_kernel(
    GdnPoolDesc pool, const GdnRunDesc* __restrict__ d_runs, int max_runs,
    int n_layers, int layer_offset, float* __restrict__ snapshot_buf,
    const uint32_t* __restrict__ snapshot_armed_dev,
    const uint32_t* __restrict__ dev_err) {
    if (batch_err_sticky(dev_err) || snapshot_armed_dev == nullptr) return;
    const int run_idx = (int) blockIdx.y / n_layers;
    const int rel_layer = (int) blockIdx.y % n_layers;
    if (run_idx >= max_runs) return;
    if (((*snapshot_armed_dev >> static_cast<uint32_t>(run_idx)) & 1u) == 0u) return;

    const GdnRunDesc r = d_runs[run_idx];
    const float* const src = pool.layer_state(r.slot_id, layer_offset + rel_layer);
    if (src == nullptr) return;
    float* const dst = snapshot_buf +
        (static_cast<uint64_t>(run_idx) * static_cast<uint64_t>(n_layers) +
         static_cast<uint64_t>(rel_layer)) * pool.layer_stride_floats;
    gdn_copy_layer_floats(dst, src, pool.layer_stride_floats);
}

__global__ void __launch_bounds__(256) gdn_rollback_copy_kernel(
    GdnPoolDesc pool, const GdnRunDesc* __restrict__ d_runs, int max_runs,
    int n_layers, int layer_offset, const float* __restrict__ snapshot_buf,
    const uint32_t* __restrict__ snapshot_armed_dev,
    const uint32_t* __restrict__ dev_err) {
    // Healthy step (dev_err == 0) or null status word: do nothing.
    if (dev_err == nullptr || *dev_err == kBatchErrOk || snapshot_armed_dev == nullptr) return;
    const int run_idx = (int) blockIdx.y / n_layers;
    const int rel_layer = (int) blockIdx.y % n_layers;
    if (run_idx >= max_runs) return;
    if (((*snapshot_armed_dev >> static_cast<uint32_t>(run_idx)) & 1u) == 0u) return;

    const GdnRunDesc r = d_runs[run_idx];
    float* const dst = pool.layer_state(r.slot_id, layer_offset + rel_layer);
    if (dst == nullptr) return;
    const float* const src = snapshot_buf +
        (static_cast<uint64_t>(run_idx) * static_cast<uint64_t>(n_layers) +
         static_cast<uint64_t>(rel_layer)) * pool.layer_stride_floats;
    gdn_copy_layer_floats(dst, src, pool.layer_stride_floats);
}

__global__ void __launch_bounds__(S) gdn_conv_l2_wide_kernel(
    GdnPoolDesc pool, int gdn_layer,
    const GdnRunDesc* __restrict__ d_runs, int max_runs, int max_rows,
    const float* __restrict__ qkv, const float* __restrict__ w, float* __restrict__ h,
    int qk_heads, float eps,
    const uint32_t* __restrict__ slot_epochs_dev,
    uint32_t* dev_err) {
    if (batch_err_sticky(dev_err)) return;
    const int gi = (int) blockIdx.y;
    if (gi >= max_runs) return;
    const GdnRunDesc r = d_runs[gi];
    if ((r.self_commit_flag & kRunFlagValid) == 0u) return;
    const bool self_commit = (r.self_commit_flag & kRunFlagSelfCommit) != 0u;
    if (r.slot_id < 0 || r.slot_id >= pool.max_slots ||
        r.row_count < 1 || r.first_row < 0 || r.first_row > max_rows - r.row_count ||
        (self_commit && r.row_count != 1)) {
        return;
    }
    if (slot_epochs_dev != nullptr && __ldg(slot_epochs_dev + r.slot_id) != r.epoch) return;

    float* const hist = pool.layer_conv(r.slot_id, gdn_layer);
    if (hist == nullptr) return;
    const int64_t C = static_cast<int64_t>(pool.conv_channels);
    const int bx = (int) blockIdx.x;
    const size_t c = static_cast<size_t>(bx) * static_cast<size_t>(S) + static_cast<size_t>(threadIdx.x);
    const float* const qkv_run = qkv + static_cast<size_t>(r.first_row) * static_cast<size_t>(C);
    float* const h_run = h + static_cast<size_t>(r.first_row) * static_cast<size_t>(C);

    const float h0 = hist[c * 3u + 0u];
    const float h1 = hist[c * 3u + 1u];
    const float h2 = hist[c * 3u + 2u];
    const float w0 = w[c * 4u + 0u];
    const float w1 = w[c * 4u + 1u];
    const float w2 = w[c * 4u + 2u];
    const float w3 = w[c * 4u + 3u];

    __shared__ float part[S / 32];
    for (int t = 0; t < r.row_count; ++t) {
        const float v0 = (t == 0) ? h0 : ((t == 1) ? h1 : ((t == 2) ? h2 : qkv_run[static_cast<size_t>(t - 3) * static_cast<size_t>(C) + c]));
        const float v1 = (t == 0) ? h1 : ((t == 1) ? h2 : qkv_run[static_cast<size_t>(t - 2) * static_cast<size_t>(C) + c]);
        const float v2 = (t == 0) ? h2 : qkv_run[static_cast<size_t>(t - 1) * static_cast<size_t>(C) + c];
        const float x = qkv_run[static_cast<size_t>(t) * static_cast<size_t>(C) + c];
        if (self_commit) {
            hist[c * 3u + 0u] = v1;
            hist[c * 3u + 1u] = v2;
            hist[c * 3u + 2u] = x;
        }
        const float sum = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        float y = sum / (1.0f + __expf(-sum));
        if (bx < qk_heads) {
            if (t > 0) __syncthreads();
            float sq = y * y;
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
            __syncthreads();
            const float ss = part[0] + part[1] + part[2] + part[3];
            y *= rsqrtf(ss + eps);
        }
        h_run[static_cast<size_t>(t) * static_cast<size_t>(C) + c] = y;
    }
}

template <bool Q>
__global__ void __launch_bounds__(S * RG, 2) gdn_step_norm_wide_kernel(
    GdnPoolDesc pool, int gdn_layer,
    const GdnRunDesc* __restrict__ d_runs, int max_runs, int max_rows,
    const float* __restrict__ hbuf, const float* __restrict__ gate,
    const float* __restrict__ beta, const float* __restrict__ z,
    const float* __restrict__ gamma, float eps, float* __restrict__ y,
    GdnQ81* __restrict__ xq,
    const uint32_t* __restrict__ slot_epochs_dev,
    uint32_t* dev_err) {
    if (batch_err_sticky(dev_err)) return;
    const int gi = (int) blockIdx.y;
    if (gi >= max_runs) return;
    const GdnRunDesc r = d_runs[gi];
    if ((r.self_commit_flag & kRunFlagValid) == 0u) return;
    const bool self_commit = (r.self_commit_flag & kRunFlagSelfCommit) != 0u;
    if (r.slot_id < 0 || r.slot_id >= pool.max_slots ||
        r.row_count < 1 || r.first_row < 0 || r.first_row > max_rows - r.row_count ||
        (self_commit && r.row_count != 1)) {
        return;
    }
    if (slot_epochs_dev != nullptr && __ldg(slot_epochs_dev + r.slot_id) != r.epoch) return;

    float* const state = pool.layer_state(r.slot_id, gdn_layer);
    if (state == nullptr) return;

    const int C = pool.conv_channels;
    const int h_k = pool.h_k;
    const int h_v = pool.h_v;
    const int value_dim = S * h_v;
    const int f = r.first_row;
    const int T = r.row_count;
    hbuf += static_cast<size_t>(f) * C;
    gate += static_cast<size_t>(f) * h_v;
    beta += static_cast<size_t>(f) * h_v;
    z += static_cast<size_t>(f) * value_dim;
    y += static_cast<size_t>(f) * value_dim;
    if constexpr (Q) {
        if (xq != nullptr) xq += static_cast<size_t>(f) * static_cast<size_t>(value_dim / 32);
    }

    __shared__ float sk[2][S], sq[2][S];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S / 32];
    const int head = (int) blockIdx.x;
    const int col = (int) threadIdx.x;
    const int rg = (int) threadIdx.y;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;

    if (rg == 0) sk[0][col] = hbuf[qk + qh * S + col];
    else if (rg == 1) sq[0][col] = hbuf[qh * S + col];
    const float gam = (rg == 0) ? gamma[col] : 0.0f;

    float s[RPG];
    float* base = state + (static_cast<size_t>(rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = static_cast<size_t>(h_v) * S;
#pragma unroll
    for (int ri = 0; ri < RPG; ++ri) s[ri] = base[ri * row_stride];

    for (int t = 0; t < T; ++t) {
        const int cur = t & 1, nxt = (t + 1) & 1;
        const float* ht = hbuf + static_cast<size_t>(t) * C;
        __syncthreads();
        if (t + 1 < T) {
            const float* ht_next = ht + C;
            if (rg == 0) sk[nxt][col] = ht_next[qk + qh * S + col];
            else if (rg == 1) sq[nxt][col] = ht_next[qh * S + col];
        }
        const float g = __expf(gate[static_cast<size_t>(t) * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int ri = 0; ri < RPG; ++ri) kv = fmaf(s[ri], sk[cur][rg * RPG + ri], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[static_cast<size_t>(t) * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int ri = 0; ri < RPG; ++ri) {
            s[ri] = fmaf(g, s[ri], sk[cur][rg * RPG + ri] * delta);
            o = fmaf(s[ri], sq[cur][rg * RPG + ri], o);
        }
        red_o[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = sq_part;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[static_cast<size_t>(t) * value_dim + head * S + col];
            const float yv = oc * scale * gam * (1.0f / (1.0f + __expf(-zz)));
            y[static_cast<size_t>(t) * value_dim + head * S + col] = yv;
            if constexpr (Q) gdn_q8_1_store(xq, static_cast<size_t>(t) * value_dim + head * S + col, yv);
        }
    }
    if (self_commit) {
#if defined(__CUDA_ARCH__)
        asm volatile("" : "+l"(base));
#endif
#pragma unroll
        for (int ri = 0; ri < RPG; ++ri) base[ri * row_stride] = s[ri];
    }
}

__global__ void __launch_bounds__(32 * RG, 8) gdn_commit_slots_wide_kernel(
    GdnPoolDesc pool, const GdnRunDesc* __restrict__ d_runs, int max_runs,
    const float* __restrict__ qkv, const float* __restrict__ hidden,
    const float* __restrict__ gate, const float* __restrict__ beta,
    int max_rows, int n_layers, int layer_offset,
    const uint32_t* __restrict__ slot_epochs_dev,
    uint32_t* dev_err) {
    if (batch_err_sticky(dev_err)) return;
    const int run_idx = (int) blockIdx.z / n_layers;
    const int rel_layer = (int) blockIdx.z % n_layers;
    if (run_idx >= max_runs) return;

    const GdnRunDesc r = d_runs[run_idx];
    if ((r.self_commit_flag & kRunFlagValid) == 0u) return;
    if ((r.self_commit_flag & (kRunFlagSelfCommit | kRunFlagSkipReplay)) != 0u) return;

    int32_t count = r.keep;
    if ((r.self_commit_flag & kRunFlagUseKeepPtr) != 0u) {
        if (r.keep_dev == nullptr) return;
        count = __ldg(r.keep_dev);
    }
    if (count <= 0 || count > r.row_count) return;
    if (r.slot_id < 0 || r.slot_id >= pool.max_slots ||
        r.row_count < 1 || r.first_row < 0 || r.first_row > max_rows - r.row_count) {
        return;
    }
    if (slot_epochs_dev != nullptr && __ldg(slot_epochs_dev + r.slot_id) != r.epoch) return;

    float* const state = pool.layer_state(r.slot_id, layer_offset + rel_layer);
    if (state == nullptr) return;

    const int channels = pool.conv_channels;
    const int keys = pool.h_k;
    const int heads = pool.h_v;
    const size_t row = static_cast<size_t>(rel_layer) * static_cast<size_t>(max_rows) +
                       static_cast<size_t>(r.first_row);
    if (blockIdx.y < 4) {
        gdn_step_commit_body(state, hidden + row * static_cast<size_t>(channels), channels,
                             gate + row * static_cast<size_t>(heads),
                             beta + row * static_cast<size_t>(heads), keys, heads, count);
        return;
    }
    float* const conv_base = state + pool.conv_offset_floats;
    const int64_t ch_limit = static_cast<int64_t>(channels);
    const int64_t ch_stride = static_cast<int64_t>(heads) * 32LL * static_cast<int64_t>(RG);
    for (int64_t ch = static_cast<int64_t>(blockIdx.x) * 32LL * static_cast<int64_t>(RG) +
                      static_cast<int64_t>(threadIdx.y) * 32LL +
                      static_cast<int64_t>(threadIdx.x);
         ch < ch_limit;
         ch += ch_stride) {
        float* const history = conv_base + static_cast<size_t>(ch) * 3u;
        float values[3];
#pragma unroll
        for (int step = 0; step < 3; ++step) {
            const int source = count + step;
            values[step] = source < 3
                ? history[source]
                : qkv[(row + static_cast<size_t>(source - 3)) * static_cast<size_t>(channels) +
                      static_cast<size_t>(ch)];
        }
#pragma unroll
        for (int step = 0; step < 3; ++step) history[step] = values[step];
    }
}

#endif  // !__HIPCC__

}  // namespace

bool gdn_snapshot_self_commit_wide(const GdnPoolDesc& pool, const GdnRunDesc* d_runs,
                                   int max_runs, int max_rows, int n_layers,
                                   float* snapshot_buf, int snapshot_slots,
                                   uint32_t* snapshot_armed_dev, void* stream,
                                   uint32_t* dev_err, int layer_offset,
                                   const uint32_t* slot_epochs_dev,
                                   uint32_t* host_err) {
#if !defined(__HIPCC__)
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (dev_err == nullptr) {
        if (host_err != nullptr) {
            gdn_wide_publish_err_kernel<<<1, 1, 0, st>>>(nullptr, host_err, kBatchErrNullPtr);
            (void) cudaGetLastError();
        }
        return false;
    }
    if (max_runs == 0 || n_layers == 0) return true;
    uint32_t arg_err = kBatchErrOk;
    if (d_runs == nullptr || snapshot_buf == nullptr || snapshot_armed_dev == nullptr ||
        pool.base == nullptr) {
        arg_err = kBatchErrNullPtr;
    } else if (!pool.valid(S)) {
        arg_err = kBatchErrInvalidArg;
    } else if (layer_offset < 0 || n_layers < 0 || layer_offset > pool.n_gdn_layers - n_layers ||
               max_runs < 1 || max_runs > kBatchStepMaxRuns || max_rows < 1 ||
               snapshot_slots < max_runs || snapshot_slots > kBatchStepMaxRuns ||
               !batch_mul_add_le(static_cast<uint64_t>(n_layers), static_cast<uint64_t>(max_runs),
                                 0ull, 65535ull) ||
               gdn_self_commit_snapshot_floats(pool, snapshot_slots, n_layers) == 0ull) {
        arg_err = kBatchErrBounds;
    }
    if (arg_err != kBatchErrOk) {
        gdn_wide_publish_err_kernel<<<1, 1, 0, st>>>(dev_err, host_err, arg_err);
        (void) cudaGetLastError();
        return false;
    }
    gdn_validate_runs_kernel<<<1, 32, 0, st>>>(
        pool, layer_offset, n_layers, d_runs, max_runs, max_rows, slot_epochs_dev,
        false, dev_err, host_err);
    if (cudaGetLastError() != cudaSuccess) return false;
    gdn_snapshot_arm_kernel<<<1, 32, 0, st>>>(d_runs, max_runs, snapshot_armed_dev, dev_err);
    if (cudaGetLastError() != cudaSuccess) return false;
    gdn_snapshot_copy_kernel<<<dim3(kSnapshotBlocksPerLayer, static_cast<unsigned>(n_layers * max_runs)),
                               256, 0, st>>>(
        pool, d_runs, max_runs, n_layers, layer_offset, snapshot_buf, snapshot_armed_dev, dev_err);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) pool; (void) d_runs; (void) max_runs; (void) max_rows; (void) n_layers;
    (void) snapshot_buf; (void) snapshot_slots; (void) snapshot_armed_dev; (void) stream;
    (void) dev_err; (void) layer_offset; (void) slot_epochs_dev; (void) host_err;
    return false;
#endif
}

bool gdn_rollback_self_commit_wide(const GdnPoolDesc& pool, const GdnRunDesc* d_runs,
                                   int max_runs, int n_layers,
                                   const float* snapshot_buf, int snapshot_slots,
                                   const uint32_t* snapshot_armed_dev, void* stream,
                                   uint32_t* dev_err, int layer_offset) {
#if !defined(__HIPCC__)
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (dev_err == nullptr) return false;
    if (max_runs == 0 || n_layers == 0) return true;
    if (d_runs == nullptr || snapshot_buf == nullptr || snapshot_armed_dev == nullptr ||
        pool.base == nullptr || !pool.valid(S) ||
        layer_offset < 0 || n_layers < 0 || layer_offset > pool.n_gdn_layers - n_layers ||
        max_runs < 1 || max_runs > kBatchStepMaxRuns ||
        snapshot_slots < max_runs || snapshot_slots > kBatchStepMaxRuns ||
        !batch_mul_add_le(static_cast<uint64_t>(n_layers), static_cast<uint64_t>(max_runs),
                          0ull, 65535ull) ||
        gdn_self_commit_snapshot_floats(pool, snapshot_slots, n_layers) == 0ull) {
        return false;
    }
    gdn_rollback_copy_kernel<<<dim3(kSnapshotBlocksPerLayer, static_cast<unsigned>(n_layers * max_runs)),
                               256, 0, st>>>(
        pool, d_runs, max_runs, n_layers, layer_offset, snapshot_buf, snapshot_armed_dev, dev_err);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) pool; (void) d_runs; (void) max_runs; (void) n_layers;
    (void) snapshot_buf; (void) snapshot_slots; (void) snapshot_armed_dev; (void) stream;
    (void) dev_err; (void) layer_offset;
    return false;
#endif
}

bool gdn_conv_l2_wide(const GdnPoolDesc& pool, int gdn_layer,
                      const GdnRunDesc* d_runs, int max_runs, int max_rows,
                      const float* qkv, const float* conv_w, float* h,
                      int qk_heads, float eps, void* stream,
                      uint32_t* dev_err,
                      const uint32_t* slot_epochs_dev,
                      uint32_t* host_err) {
#if !defined(__HIPCC__)
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (dev_err == nullptr) {
        if (host_err != nullptr) {
            gdn_wide_publish_err_kernel<<<1, 1, 0, st>>>(nullptr, host_err, kBatchErrNullPtr);
            (void) cudaGetLastError();
        }
        return false;
    }
    if (max_runs == 0) return true;
    uint32_t arg_err = kBatchErrOk;
    if (d_runs == nullptr || qkv == nullptr || conv_w == nullptr || h == nullptr || pool.base == nullptr) {
        arg_err = kBatchErrNullPtr;
    } else if (!pool.valid(S) || qk_heads < 0 || qk_heads > 2 * pool.h_k ||
               qk_heads > pool.conv_channels / S) {
        arg_err = kBatchErrInvalidArg;
    } else if (gdn_layer < 0 || gdn_layer >= pool.n_gdn_layers ||
               max_runs < 1 || max_runs > kBatchStepMaxRuns || max_rows < 1 ||
               !batch_mul_add_le(static_cast<uint64_t>(max_rows),
                                 static_cast<uint64_t>(pool.conv_channels),
                                 0ull, kBatchMaxByteExtent / sizeof(float)) ||
               !batch_mul_add_le(static_cast<uint64_t>(pool.conv_channels), 4ull,
                                 0ull, kBatchMaxByteExtent / sizeof(float))) {
        arg_err = kBatchErrBounds;
    }
    if (arg_err != kBatchErrOk) {
        gdn_wide_publish_err_kernel<<<1, 1, 0, st>>>(dev_err, host_err, arg_err);
        (void) cudaGetLastError();
        return false;
    }
    gdn_validate_runs_kernel<<<1, 32, 0, st>>>(
        pool, gdn_layer, 1, d_runs, max_runs, max_rows, slot_epochs_dev,
        false, dev_err, host_err);
    if (cudaGetLastError() != cudaSuccess) return false;
    gdn_conv_l2_wide_kernel<<<dim3(static_cast<unsigned>(pool.conv_channels / S), static_cast<unsigned>(max_runs)),
                              S, 0, st>>>(
        pool, gdn_layer, d_runs, max_runs, max_rows, qkv, conv_w, h, qk_heads, eps, slot_epochs_dev, dev_err);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) pool; (void) gdn_layer; (void) d_runs; (void) max_runs; (void) max_rows;
    (void) qkv; (void) conv_w; (void) h; (void) qk_heads; (void) eps; (void) stream;
    (void) dev_err; (void) slot_epochs_dev; (void) host_err;
    return false;
#endif
}

bool gdn_step_norm_wide(const GdnPoolDesc& pool, int gdn_layer,
                        const GdnRunDesc* d_runs, int max_runs, int max_rows,
                        const float* h, const float* gate, const float* beta,
                        const float* z, const float* gamma, float eps, float* y,
                        void* stream, uint32_t* dev_err,
                        const uint32_t* slot_epochs_dev,
                        uint32_t* host_err,
                        void* xq_out) {
#if !defined(__HIPCC__)
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (dev_err == nullptr) {
        if (host_err != nullptr) {
            gdn_wide_publish_err_kernel<<<1, 1, 0, st>>>(nullptr, host_err, kBatchErrNullPtr);
            (void) cudaGetLastError();
        }
        return false;
    }
    if (max_runs == 0) return true;
    uint32_t arg_err = kBatchErrOk;
    if (d_runs == nullptr || h == nullptr || gate == nullptr || beta == nullptr ||
        z == nullptr || gamma == nullptr || y == nullptr || pool.base == nullptr) {
        arg_err = kBatchErrNullPtr;
    } else if (!pool.valid(S)) {
        arg_err = kBatchErrInvalidArg;
    } else if (gdn_layer < 0 || gdn_layer >= pool.n_gdn_layers ||
               max_runs < 1 || max_runs > kBatchStepMaxRuns || max_rows < 1 ||
               !batch_mul_add_le(static_cast<uint64_t>(max_rows),
                                 static_cast<uint64_t>(pool.conv_channels),
                                 0ull, kBatchMaxByteExtent / sizeof(float)) ||
               !batch_mul_add_le(static_cast<uint64_t>(max_rows),
                                 static_cast<uint64_t>(pool.h_v) * static_cast<uint64_t>(S),
                                 0ull, kBatchMaxByteExtent / sizeof(float)) ||
               (xq_out != nullptr &&
                !batch_mul_add_le(static_cast<uint64_t>(max_rows),
                                  static_cast<uint64_t>(pool.h_v) * static_cast<uint64_t>(S / 32),
                                  0ull, kBatchMaxByteExtent / sizeof(GdnQ81)))) {
        arg_err = kBatchErrBounds;
    }
    if (arg_err != kBatchErrOk) {
        gdn_wide_publish_err_kernel<<<1, 1, 0, st>>>(dev_err, host_err, arg_err);
        (void) cudaGetLastError();
        return false;
    }
    gdn_validate_runs_kernel<<<1, 32, 0, st>>>(
        pool, gdn_layer, 1, d_runs, max_runs, max_rows, slot_epochs_dev,
        false, dev_err, host_err);
    if (cudaGetLastError() != cudaSuccess) return false;
    const dim3 grid(static_cast<unsigned>(pool.h_v), static_cast<unsigned>(max_runs));
    const dim3 block(S, RG);
    if (xq_out != nullptr) {
        gdn_step_norm_wide_kernel<true><<<grid, block, 0, st>>>(
            pool, gdn_layer, d_runs, max_runs, max_rows, h, gate, beta, z, gamma, eps, y,
            static_cast<GdnQ81*>(xq_out), slot_epochs_dev, dev_err);
    } else {
        gdn_step_norm_wide_kernel<false><<<grid, block, 0, st>>>(
            pool, gdn_layer, d_runs, max_runs, max_rows, h, gate, beta, z, gamma, eps, y,
            nullptr, slot_epochs_dev, dev_err);
    }
    return cudaGetLastError() == cudaSuccess;
#else
    (void) pool; (void) gdn_layer; (void) d_runs; (void) max_runs; (void) max_rows;
    (void) h; (void) gate; (void) beta; (void) z; (void) gamma; (void) eps; (void) y;
    (void) stream; (void) dev_err; (void) slot_epochs_dev; (void) host_err; (void) xq_out;
    return false;
#endif
}

bool gdn_commit_slots_wide(const GdnPoolDesc& pool, const GdnRunDesc* d_runs, int max_runs,
                           const float* qkv, const float* hidden,
                           const float* gate, const float* beta,
                           int max_rows, int n_layers, void* stream,
                           uint32_t* dev_err,
                           int layer_offset,
                           const uint32_t* slot_epochs_dev,
                           uint32_t* host_err) {
#if !defined(__HIPCC__)
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (dev_err == nullptr) {
        if (host_err != nullptr) {
            gdn_wide_publish_err_kernel<<<1, 1, 0, st>>>(nullptr, host_err, kBatchErrNullPtr);
            (void) cudaGetLastError();
        }
        return false;
    }
    if (max_runs == 0 || n_layers == 0) return true;
    uint32_t arg_err = kBatchErrOk;
    if (d_runs == nullptr || qkv == nullptr || hidden == nullptr ||
        gate == nullptr || beta == nullptr || pool.base == nullptr) {
        arg_err = kBatchErrNullPtr;
    } else if (!pool.valid(S)) {
        arg_err = kBatchErrInvalidArg;
    } else if (layer_offset < 0 || n_layers < 0 || layer_offset > pool.n_gdn_layers - n_layers ||
               max_runs < 1 || max_runs > kBatchStepMaxRuns || max_rows < 1 ||
               !batch_mul_add_le(static_cast<uint64_t>(n_layers), static_cast<uint64_t>(max_runs),
                                 0ull, 65535ull) ||
               !batch_mul_add_le(static_cast<uint64_t>(n_layers), static_cast<uint64_t>(max_rows),
                                 0ull, (kBatchMaxByteExtent / sizeof(float)) /
                                       static_cast<uint64_t>(pool.conv_channels)) ||
               !batch_mul_add_le(static_cast<uint64_t>(n_layers), static_cast<uint64_t>(max_rows),
                                 0ull, (kBatchMaxByteExtent / sizeof(float)) /
                                       static_cast<uint64_t>(pool.h_v))) {
        arg_err = kBatchErrBounds;
    }
    if (arg_err != kBatchErrOk) {
        gdn_wide_publish_err_kernel<<<1, 1, 0, st>>>(dev_err, host_err, arg_err);
        (void) cudaGetLastError();
        return false;
    }
    gdn_validate_runs_kernel<<<1, 32, 0, st>>>(
        pool, layer_offset, n_layers, d_runs, max_runs, max_rows, slot_epochs_dev,
        true, dev_err, host_err);
    if (cudaGetLastError() != cudaSuccess) return false;
    gdn_commit_slots_wide_kernel<<<dim3(static_cast<unsigned>(pool.h_v), 5u,
                                        static_cast<unsigned>(n_layers * max_runs)),
                                   dim3(32, RG), 0, st>>>(
        pool, d_runs, max_runs, qkv, hidden, gate, beta, max_rows, n_layers, layer_offset,
        slot_epochs_dev, dev_err);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) pool; (void) d_runs; (void) max_runs; (void) qkv; (void) hidden;
    (void) gate; (void) beta; (void) max_rows; (void) n_layers; (void) stream;
    (void) dev_err; (void) layer_offset; (void) slot_epochs_dev; (void) host_err;
    return false;
#endif
}

}  // namespace strata::kernels
