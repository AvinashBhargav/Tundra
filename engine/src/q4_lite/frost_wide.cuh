// SPDX-License-Identifier: MIT
// Wide SM86 FROST MoE kernels: Split=1 flat FrostTileDesc worklist (S1/J1/J2/J4),
// tiled SwiGLU (frost_swiglu_tiled), unified typed activation producer (72 B / 80 B),
// and deterministic FP32 MoE combine with graph-safe *err guards.
#pragma once

#include "frost_kernel.cuh"
#include "strata/kernels/frost_moe_wide.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/route_plan_wide.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace tundra::frost {

namespace sk = strata::kernels;

inline std::atomic<int> g_exact_batch_parity{-1};

inline bool exact_batch_parity() noexcept {
  int cur = g_exact_batch_parity.load(std::memory_order_acquire);
  if (cur < 0) {
    const char *v = std::getenv("STRATA_EXACT_BATCH_PARITY");
    int init = (v != nullptr && v[0] == '1' && v[1] == '\0') ? 1 : 0;
    if (g_exact_batch_parity.compare_exchange_strong(
            cur, init, std::memory_order_acq_rel, std::memory_order_acquire)) {
      cur = init;
    }
  }
  return cur != 0;
}

inline void set_exact_batch_parity(bool on) noexcept {
  g_exact_batch_parity.store(on ? 1 : 0, std::memory_order_release);
}

inline bool frost_layout_canonical(const sk::NativeExpertLayout &l,
                                   uint64_t &required_bytes) noexcept {
  if (!pair(l.gu_type, l.d_type, l.n_embd, l.n_ff))
    return false;
  const size_t gu_row = static_cast<size_t>(l.n_embd / 128) * bytes(l.gu_type);
  const size_t d_row = static_cast<size_t>(l.n_ff / 128) * bytes(l.d_type);
  const size_t up_off = static_cast<size_t>(l.n_ff) * gu_row;
  const size_t down_off = 2u * up_off;
  const size_t total = down_off + static_cast<size_t>(l.n_embd) * d_row;
  if (l.gu_row != gu_row || l.d_row != d_row ||
      l.up_off != up_off || l.down_off != down_off || l.bytes != total)
    return false;
  required_bytes = static_cast<uint64_t>(total);
  return true;
}

inline sk::FrostWidePolicy resolve_wide_policy(sk::FrostWidePolicy requested) noexcept {
  sk::FrostWidePolicy p =
      (requested == sk::FrostWidePolicy::kAuto) ? sk::frost_wide_policy() : requested;
  if (p == sk::FrostWidePolicy::kAuto) {
    return sk::FrostWidePolicy::kUnifiedJ124;
  }
  return p;
}

// FTZ fast-math helpers matching strata::prefill::fused::quant_act_nat_kernel
// (compiled under -use_fast_math) without changing narrow-kernel arithmetic.
__device__ __forceinline__ float qnat_abs_ftz(float v) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
  float r;
  asm("abs.ftz.f32 %0, %1;" : "=f"(r) : "f"(v));
  return r;
#else
  return fabsf(v);
#endif
}

__device__ __forceinline__ float qnat_max_ftz(float a, float b) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
  float r;
  asm("max.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
#else
  return fmaxf(a, b);
#endif
}

__device__ __forceinline__ float qnat_mul_ftz(float a, float b) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
  float r;
  asm("mul.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
#else
  return a * b;
#endif
}

__device__ __forceinline__ float qnat_div_approx_ftz(float a, float b) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
  float r;
  asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
#else
  return a / b;
#endif
}

__device__ __forceinline__ bool qnat_gt_zero_ftz(float a) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
  int r;
  asm("{ .reg .pred p; setp.gt.ftz.f32 p, %1, 0f00000000; selp.s32 %0, 1, 0, p; }"
      : "=r"(r)
      : "f"(a));
  return r != 0;
#else
  return a > 0.0f;
#endif
}

// ---- Unified typed activation quantizer (72 B Q8_1 or 80 B PromptNat) ----
template <sk::FrostActFormat ActFmt>
__global__ __launch_bounds__(256, 4) void quantize_act_wide_kernel(
    const float *__restrict__ x,
    int64_t n_rows,
    int64_t n_cols,
    Byte *__restrict__ out,
    const uint32_t *__restrict__ dev_err) {
  if (dev_err != nullptr && *dev_err != 0u)
    return;
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int warps_per_cta = static_cast<int>(blockDim.x >> 5);
  const int64_t warp_stride = static_cast<int64_t>(gridDim.x) * warps_per_cta;
  const int64_t warp_id0 = static_cast<int64_t>(blockIdx.x) * warps_per_cta + (threadIdx.x >> 5);

  if constexpr (ActFmt == sk::FrostActFormat::kQ8_1_72B) {
    // 1 warp per 32-element block_q8_1 (36 bytes: half2 ds + int8_t qs[32]).
    const int64_t n_blk32 = n_rows * (n_cols >> 5);
    for (int64_t b = warp_id0; b < n_blk32; b += warp_stride) {
      const float xi = x[(b << 5) + lane];
      float amax = fabsf(xi);
      float sum = xi;
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
        sum += __shfl_xor_sync(0xffffffffu, sum, mask);
      }
      const float d = sk::q8_1_finite(amax / 127.0f);
      const int8_t q = sk::q8_1_quant(xi, d, amax);
      Byte *dst = out + b * 36;
      dst[4 + lane] = static_cast<Byte>(q);
      if (lane == 0) {
        const half2 ds = sk::q8_1_ds(d, sum);
        *reinterpret_cast<half2 *>(dst) = ds;
      }
    }
  } else {
    // 1 warp per 64-element prompt block (80 bytes: qs0[32], qs1[32], float4{d0, d1, s0, s1}).
    // Uses exact FTZ fast-math arithmetic matching quant_act_nat_kernel in moe_fused_iq.cu.
    const int64_t n_blk64 = n_rows * (n_cols >> 6);
    for (int64_t b = warp_id0; b < n_blk64; b += warp_stride) {
      const float r0 = x[(b << 6) + lane];
      const float r1 = x[(b << 6) + 32 + lane];
      const float v0 = isfinite(r0) ? r0 : 0.0f;
      const float v1 = isfinite(r1) ? r1 : 0.0f;
      float a0 = qnat_abs_ftz(v0);
      float a1 = qnat_abs_ftz(v1);
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        a0 = qnat_max_ftz(a0, __shfl_xor_sync(0xffffffffu, a0, mask));
        a1 = qnat_max_ftz(a1, __shfl_xor_sync(0xffffffffu, a1, mask));
      }
      const int c0 = (qnat_gt_zero_ftz(a0) && isfinite(a0))
                         ? max(-127, min(127, __float2int_rn(
                               qnat_mul_ftz(v0, qnat_div_approx_ftz(127.0f, a0)))))
                         : 0;
      const int c1 = (qnat_gt_zero_ftz(a1) && isfinite(a1))
                         ? max(-127, min(127, __float2int_rn(
                               qnat_mul_ftz(v1, qnat_div_approx_ftz(127.0f, a1)))))
                         : 0;
      Byte *dst = out + b * 80;
      dst[lane] = static_cast<Byte>(static_cast<int8_t>(c0));
      dst[32 + lane] = static_cast<Byte>(static_cast<int8_t>(c1));
      int s0 = c0;
      int s1 = c1;
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, mask);
        s1 += __shfl_xor_sync(0xffffffffu, s1, mask);
      }
      if (lane == 0) {
        *reinterpret_cast<float4 *>(dst + 64) = make_float4(
            isfinite(a0) ? qnat_mul_ftz(a0, 1.0f / 127.0f) : 0.0f,
            isfinite(a1) ? qnat_mul_ftz(a1, 1.0f / 127.0f) : 0.0f,
            static_cast<float>(s0),
            static_cast<float>(s1));
      }
    }
  }
}

// ---- Device-side pre-dispatch validator for frost_moe_wide ----
// Verifies header capacity, validated expert blob extent, policy flags,
// optional activation format binding, entry bounds, and hdr->n_tok <= act_rows
// before any product bin executes. Fails closed into hdr->err, dev_err, and
// optional host_plan_err.
__global__ __launch_bounds__(32, 1) void frost_wide_validate_plan_kernel(
    sk::FrostWorklistHeader *hdr,
    uint32_t *dev_err,
    volatile uint32_t *host_plan_err,
    int32_t expect_cap_tok,
    int32_t expect_cap_entries,
    uint32_t expect_policy_flags,
    uint32_t act_fmt_bit,
    int64_t act_rows,
    const void *act_data,
    uint64_t required_blob_bytes) {
  auto zero_hdr = [&](uint32_t code) {
    if (hdr != nullptr) {
      hdr->ng = 0;
      hdr->nr = 0;
      hdr->n_tok = 0;
      hdr->err = code;
      hdr->n_tiles_s1 = 0;
      hdr->n_tiles_j1 = 0;
      hdr->n_tiles_j2 = 0;
      hdr->n_tiles_j4 = 0;
      hdr->blob_bytes = 0ull;
    }
  };
  auto fail = [&](uint32_t code) {
    zero_hdr(code);
    if (dev_err != nullptr) {
      if (atomicCAS(dev_err, 0u, code) == 0u && host_plan_err != nullptr) {
        *host_plan_err = code;
        __threadfence_system();
      }
    } else if (host_plan_err != nullptr) {
      *host_plan_err = code;
      __threadfence_system();
    }
  };

  if (dev_err != nullptr && *dev_err != 0u) {
    zero_hdr(*dev_err);
    return;
  }
  if (hdr == nullptr) {
    fail(sk::kRouteErrNullPtr);
    return;
  }
  if (hdr->err != 0u) {
    fail(hdr->err);
    return;
  }
  if (hdr->cap_tok != expect_cap_tok || hdr->cap_entries != expect_cap_entries) {
    fail(sk::kRouteErrBounds);
    return;
  }
  const uint32_t plan_pol = hdr->flags & sk::kWorklistPolicyMask;
  if (plan_pol != expect_policy_flags) {
    fail(sk::kRouteErrBounds);
    return;
  }
  const uint32_t plan_fmt = hdr->flags & sk::kWorklistActFormatMask;
  if (plan_fmt != 0u && plan_fmt != act_fmt_bit) {
    fail(sk::kRouteErrBounds);
    return;
  }
  if (hdr->n_tok < 0 || hdr->n_tok > expect_cap_tok ||
      hdr->nr < 0 || hdr->ent_base < 0 ||
      hdr->nr > expect_cap_entries ||
      hdr->ent_base > expect_cap_entries - hdr->nr) {
    fail(sk::kRouteErrBounds);
    return;
  }
  if (act_rows < 0 || static_cast<int64_t>(hdr->n_tok) > act_rows) {
    fail(sk::kRouteErrBounds);
    return;
  }
  if (hdr->nr > 0 && act_data == nullptr) {
    fail(sk::kRouteErrNullPtr);
    return;
  }
  if (hdr->nr > 0 && (required_blob_bytes == 0ull || hdr->blob_bytes < required_blob_bytes)) {
    fail(sk::kRouteErrBounds);
    return;
  }
}

// ---- Wide Split=1 FROST Product over Flat FrostTileDesc Worklist ----
// Compiles at <= 64 regs/thread, 0 STACK, 0 LOCAL on SM86 (128 threads, 8 CTA/SM).
// Never uses Split=4 SMEM partials or reduction barriers.
template <int Bits, bool Down, sk::FrostActFormat ActFmt, int J, bool Single>
__global__ __launch_bounds__(128, 8) void product_wide(
    const sk::FrostWorklistHeader *__restrict__ hdr,
    const int32_t *__restrict__ n_tiles_ptr,
    const sk::FrostTileDesc *__restrict__ tiles,
    const int32_t *__restrict__ tok_map,
    const int32_t *__restrict__ dst_map,
    const uint32_t *__restrict__ dev_err,
    const Byte *__restrict__ input,
    float *__restrict__ result,
    int offset,
    int row_base) {
  static_assert(J == 1 || J == 2 || J == 4);
  static_assert(!Single || J == 1);
  if ((dev_err != nullptr && *dev_err != 0u) || hdr->err != 0u)
    return;
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= *n_tiles_ptr)
    return;
  const sk::FrostTileDesc td = tiles[tile_idx];
  const int first = td.ent_lo;
  const int hi = td.ent_hi;
  if (first >= hi)
    return;

  constexpr int k = Down ? 512 : 2048;
  constexpr int table = Bits == 3 ? 64 : 32;
  __shared__ uint2 lut[table];
  if (threadIdx.x < table)
    lut[threadIdx.x] = bank[(Bits == 3 ? 0 : 64) + threadIdx.x];
  __syncthreads();

  const int lane = static_cast<int>(threadIdx.x & 31);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int row = row_base + (static_cast<int>(blockIdx.x) * 4 + warp) * 16;
  const auto *base =
      reinterpret_cast<const Tile<Bits> *>(
          reinterpret_cast<const Byte *>(td.weight_ptr) + offset) +
      (row / 16) * (k / 128);

  float4 acc[J] = {};
  const Byte *x[J];
#pragma unroll
  for (int j = 0; j < J; ++j) {
    int token = Single ? first : min(first + 8 * j + lane / 4, hi - 1);
    if constexpr (!Down)
      token = tok_map[token];
    constexpr size_t k64_bytes =
        Down ? sizeof(Q8Blk)
             : (ActFmt == sk::FrostActFormat::kPromptNat80B ? 80u : 72u);
    x[j] = input + size_t(token) * (k / 64) * k64_bytes;
  }

  // Keep K rolled (unroll 1) so every J=1/2/4 variant stays strictly <= 64 regs with 0 spills.
#pragma unroll 1
  for (int step = 0; step < k / 64; ++step) {
    const auto &tile = base[step / 2];
    const U scales = tile.s[lane / 4];
    uint4 a, b;
    unpack<Bits, false>(tile, step & 1, lane, scales, lut, a, b);
#pragma unroll
    for (int j = 0; j < J; ++j) {
      const int l = lane & 3;
      if constexpr (Down) {
        const Q8Blk &v = reinterpret_cast<const Q8Blk *>(x[j])[step];
        int4 sum = mma(a, v.q[l], {});
        sum = mma(b, v.q[l + 4], sum);
        add<Single, false>(acc[j], sum, v.d, scales);
      } else if constexpr (ActFmt == sk::FrostActFormat::kPromptNat80B) {
        const Byte *block = x[j] + step * 80;
        const auto *q = reinterpret_cast<const uint2 *>(block);
        const auto d = *reinterpret_cast<const float2 *>(block + 64);
        add<Single, J == 4>(acc[j], mma(a, q[l], {}), d.x, scales);
        add<Single, J == 4>(acc[j], mma(b, q[l + 4], {}), d.y, scales);
      } else {
        const Byte *block = x[j] + step * 72;
        const auto *u = reinterpret_cast<const U *>(block) + 1 + 2 * l;
        const auto *v = u + 9;
        const U da = *reinterpret_cast<const U *>(block);
        const U db = *reinterpret_cast<const U *>(block + 36);
        if constexpr (Single) {
          add<true>(acc[j], mma(a, {u[0], u[1]}, {}), fp(da), scales);
          add<true>(acc[j], mma(b, {v[0], v[1]}, {}), fp(db), scales);
        } else {
          if constexpr (J == 4)
            __syncwarp();
          const U pair = perm({da, db}, 0x5410);
          const U even = __shfl_sync(~0u, pair, 8 * l);
          const U odd = __shfl_sync(~0u, pair, 8 * l + 4);
          accumulate<false>(acc[j], mma(a, {u[0], u[1]}, {}), fp(even),
                            fp(odd), scales);
          accumulate<false>(acc[j], mma(b, {v[0], v[1]}, {}), fp(even >> 16),
                            fp(odd >> 16), scales);
        }
      }
    }
  }

#pragma unroll
  for (int j = 0; j < J; ++j) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int entry = first + 8 * j + 2 * (lane & 3) + i;
      if (Single ? (i == 0 && (lane & 3) == 0) : entry < hi) {
        const int dest = (Down && dst_map != nullptr) ? dst_map[entry] : entry;
        float *y = result + size_t(dest) * (Down ? 2048 : 1024) + row + lane / 4;
        y[0] = i ? acc[j].y : acc[j].x;
        y[8] = i ? acc[j].w : acc[j].z;
      }
    }
  }
}

// ---- Tiled SwiGLU over Flat Worklist Entries (<= 32 regs, 0 spills) ----
// Assigns 1 warp per 64-feature Q8Blk (8 warps = 1 entry per 256-thread CTA),
// eliminating hot-expert serialization regardless of routing skew.
__global__ __launch_bounds__(256, 4) void frost_swiglu_tiled_kernel(
    const sk::FrostWorklistHeader *__restrict__ hdr,
    const uint32_t *__restrict__ dev_err,
    const float *__restrict__ gu,
    Q8Blk *__restrict__ h,
    int stride) {
  if ((dev_err != nullptr && *dev_err != 0u) || hdr->err != 0u)
    return;
  const int nr = hdr->nr;
  if (nr <= 0)
    return;
  const int ent_base = hdr->ent_base;
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int warp_in_cta = static_cast<int>(threadIdx.x >> 5);
  const int warps_per_cta = static_cast<int>(blockDim.x >> 5);
  const int total_warps = nr * 8;
  const int grid_warps = static_cast<int>(gridDim.x) * warps_per_cta;

  for (int w = static_cast<int>(blockIdx.x) * warps_per_cta + warp_in_cta;
       w < total_warps; w += grid_warps) {
    const int entry = ent_base + (w >> 3);
    const int blk = w & 7;
    const float *x = gu + size_t(entry) * stride + blk * 64 + lane;
    const float g0 = x[0];
    const float u0 = x[512];
    const float g1 = x[32];
    const float u1 = x[544];
    const float a = g0 / (1.f + expf(-g0)) * u0;
    const float b = g1 / (1.f + expf(-g1)) * u1;
    float peak = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
    for (int j = 16; j > 0; j >>= 1)
      peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, j));
    const float d = peak / 127.f;
    const float inv = d > 0.f ? 1.f / d : 0.f;
    const int qa = max(-127, min(127, __float2int_rn(a * inv)));
    const int qb = max(-127, min(127, __float2int_rn(b * inv)));
    Q8Blk &v = h[size_t(entry) * 8 + blk];
    auto *codes = reinterpret_cast<signed char *>(v.q);
    codes[lane] = static_cast<signed char>(qa);
    codes[lane + 32] = static_cast<signed char>(qb);
    if (lane == 0) {
      v.d = d;
      v.sum = 0.f;
    }
  }
}

// ---- Deterministic FP32 MoE Combine ([row, topk=8, hidden]) with *err Guard ----
template <bool Gated>
__global__ __launch_bounds__(128, 8) void frost_moe_combine_wide_kernel(
    const float4 *__restrict__ parts4,
    const float *__restrict__ weights,
    const float4 *__restrict__ shared4,
    const float *__restrict__ shared_gate,
    float4 *__restrict__ output4,
    int64_t n4,
    int n_tok_cap,
    const sk::FrostWorklistHeader *__restrict__ hdr,
    const uint32_t *__restrict__ dev_err) {
  if ((dev_err != nullptr && *dev_err != 0u) || (hdr != nullptr && hdr->err != 0u))
    return;
  const int n_tok = (hdr != nullptr) ? hdr->n_tok : n_tok_cap;
  if (n_tok <= 0 || n_tok > n_tok_cap)
    return;
  const int tk = static_cast<int>(blockIdx.y);
  if (tk >= n_tok)
    return;
  const int64_t c4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c4 >= n4)
    return;

  const float4 *row_parts = parts4 + static_cast<int64_t>(tk) * 8 * n4;
  const float *row_w = weights + static_cast<int64_t>(tk) * 8;

  const float w0 = row_w[0];
  const float4 p0 = row_parts[c4];
  float4 sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
#pragma unroll
  for (int expert = 1; expert < 8; ++expert) {
    const float w = row_w[expert];
    const float4 p = row_parts[static_cast<int64_t>(expert) * n4 + c4];
    sum.x = fmaf(p.x, w, sum.x);
    sum.y = fmaf(p.y, w, sum.y);
    sum.z = fmaf(p.z, w, sum.z);
    sum.w = fmaf(p.w, w, sum.w);
  }
  if constexpr (Gated) {
    const float g = __fdividef(1.0f, 1.0f + __expf(-shared_gate[tk]));
    const float4 sh = shared4[static_cast<int64_t>(tk) * n4 + c4];
    sum.x += __fmul_rn(sh.x, g);
    sum.y += __fmul_rn(sh.y, g);
    sum.z += __fmul_rn(sh.z, g);
    sum.w += __fmul_rn(sh.w, g);
  } else if (shared4 != nullptr) {
    const float4 sh = shared4[static_cast<int64_t>(tk) * n4 + c4];
    sum.x += sh.x;
    sum.y += sh.y;
    sum.z += sh.z;
    sum.w += sh.w;
  }
  output4[static_cast<int64_t>(tk) * n4 + c4] = sum;
}

template <bool Down, sk::FrostActFormat ActFmt, int J, bool Single>
inline void dispatch_wide_bin(int type,
                              const sk::FrostWorklistHeader *hdr,
                              const int32_t *n_tiles_ptr,
                              const sk::FrostTileDesc *tiles,
                              int32_t cap_tiles,
                              const int32_t *tok_map,
                              const int32_t *dst_map,
                              const uint32_t *dev_err,
                              const void *x,
                              float *y,
                              int off,
                              cudaStream_t stream) {
  if (cap_tiles <= 0)
    return;
  constexpr int width = Down ? 2048 : 1024;
  const dim3 grid(static_cast<unsigned>(width / 64), static_cast<unsigned>(cap_tiles), 1u);
  if (type == 160) {
    product_wide<3, Down, ActFmt, J, Single><<<grid, 128, 0, stream>>>(
        hdr, n_tiles_ptr, tiles, tok_map, dst_map, dev_err,
        static_cast<const Byte *>(x), y, off, 0);
  } else {
    product_wide<4, Down, ActFmt, J, Single><<<grid, 128, 0, stream>>>(
        hdr, n_tiles_ptr, tiles, tok_map, dst_map, dev_err,
        static_cast<const Byte *>(x), y, off, 0);
  }
  check(cudaGetLastError());
}

// Per-device thread-local helper streams and events for concurrent bin dispatch
// (J4/J2/J1/S1 write strictly disjoint entry slices of gu and parts_out).
// In CUDA Graph capture this produces parallel sibling branches with zero
// tail serialization between hot (J4/J2) and cold (J1/S1) expert bins.
struct BinForkEntry {
  static constexpr int kAux = 3;
  int dev = -1;
  cudaStream_t aux[kAux]{};
  cudaEvent_t fork_ev{};
  cudaEvent_t done_ev[kAux]{};

  void destroy_handles() noexcept {
    for (int i = 0; i < kAux; ++i) {
      if (done_ev[i] != nullptr)
        (void)cudaEventDestroy(done_ev[i]);
      if (aux[i] != nullptr)
        (void)cudaStreamDestroy(aux[i]);
      done_ev[i] = nullptr;
      aux[i] = nullptr;
    }
    if (fork_ev != nullptr) {
      (void)cudaEventDestroy(fork_ev);
      fork_ev = nullptr;
    }
    dev = -1;
  }

  void ensure(int device) {
    if (dev == device && fork_ev != nullptr)
      return;
    if (dev >= 0)
      destroy_handles();
    RelaxCapture relaxed;
    try {
      check(cudaEventCreateWithFlags(&fork_ev, cudaEventDisableTiming));
      for (int i = 0; i < kAux; ++i) {
        check(cudaStreamCreateWithFlags(&aux[i], cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&done_ev[i], cudaEventDisableTiming));
      }
      dev = device;
    } catch (...) {
      destroy_handles();
      throw;
    }
  }
};

struct BinForkTable {
  static constexpr int kMaxDevs = 64;
  BinForkEntry entries[kMaxDevs]{};

  BinForkEntry &get(int device) {
    if (device < 0 || device >= kMaxDevs)
      throw std::runtime_error("FROST: invalid CUDA device for BinFork");
    entries[device].ensure(device);
    return entries[device];
  }

  ~BinForkTable() {
    int prev_dev = -1;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    for (int d = 0; d < kMaxDevs; ++d) {
      if (entries[d].dev == d) {
        if (cudaSetDevice(d) == cudaSuccess) {
          entries[d].destroy_handles();
        }
      }
    }
    if (have_prev && prev_dev >= 0) {
      (void)cudaSetDevice(prev_dev);
    }
  }
};

inline bool wide_serial_bins() noexcept {
  static const bool cached = [] {
    const char *v = std::getenv("STRATA_FROST_WIDE_SERIAL_BINS");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
  }();
  return cached;
}

inline BinForkEntry &bin_fork_for_current_device() {
  static thread_local BinForkTable table;
  int d = 0;
  check(cudaGetDevice(&d));
  return table.get(d);
}

template <sk::FrostActFormat ActFmt>
inline void dispatch_wide_bins_typed(const sk::NativeExpertLayout &l,
                                     uint64_t required_blob_bytes,
                                     const sk::FrostWorklistView &wl,
                                     const int32_t *tok_map,
                                     const int32_t *dst_map,
                                     const void *x,
                                     int64_t act_rows,
                                     void *scratch,
                                     float *parts_out,
                                     int64_t cap_entries,
                                     uint32_t *dev_err,
                                     uint32_t *host_plan_err,
                                     sk::FrostWidePolicy policy,
                                     cudaStream_t stream) {
  auto *gu = static_cast<float *>(scratch);
  auto *h = reinterpret_cast<Q8Blk *>(gu + 1024 * cap_entries);
  const sk::FrostWidePolicy resolved = resolve_wide_policy(policy);
  const uint32_t expected_pol_flags = sk::frost_worklist_flags_for_policy(resolved);
  const uint32_t act_fmt_bit = sk::frost_act_format_flag(ActFmt);

  // Validate header capacity, validated blob extent, policy flags, bound format,
  // entry ranges, and hdr->n_tok <= act_rows on device before launching any bin.
  frost_wide_validate_plan_kernel<<<1, 1, 0, stream>>>(
      wl.hdr, dev_err, static_cast<volatile uint32_t *>(host_plan_err),
      wl.caps.cap_tok, static_cast<int32_t>(cap_entries),
      expected_pol_flags, act_fmt_bit, act_rows, x, required_blob_bytes);
  check(cudaGetLastError());

  const bool run_s1 = (resolved == sk::FrostWidePolicy::kSingletonS1J124);
  const bool run_j24 = (resolved != sk::FrostWidePolicy::kFlatJ1Only);
  const int32_t cap_j1_launch =
      run_j24 ? std::min<int32_t>(wl.caps.cap_j1, sk::kRoutePlanWideExperts) : wl.caps.cap_j1;

  const bool has_j4 = run_j24 && wl.caps.cap_j4 > 0;
  const bool has_j2 = run_j24 && wl.caps.cap_j2 > 0;
  const bool has_j1 = cap_j1_launch > 0;
  const bool has_s1 = run_s1 && wl.caps.cap_s1 > 0;
  const int n_active = int(has_j4) + int(has_j2) + int(has_j1) + int(has_s1);
  const bool use_fork = (!wide_serial_bins() && n_active > 1);

  auto launch_stage = [&]<bool Down, sk::FrostActFormat StageFmt>(
      int type, const int32_t *tok, const int32_t *dst,
      const void *in_ptr, float *out_ptr, int off) {
    if (!use_fork) {
      if (has_j4) {
        dispatch_wide_bin<Down, StageFmt, 4, false>(
            type, wl.hdr, &wl.hdr->n_tiles_j4, wl.tiles_j4, wl.caps.cap_j4,
            tok, dst, dev_err, in_ptr, out_ptr, off, stream);
      }
      if (has_j2) {
        dispatch_wide_bin<Down, StageFmt, 2, false>(
            type, wl.hdr, &wl.hdr->n_tiles_j2, wl.tiles_j2, wl.caps.cap_j2,
            tok, dst, dev_err, in_ptr, out_ptr, off, stream);
      }
      if (has_j1) {
        dispatch_wide_bin<Down, StageFmt, 1, false>(
            type, wl.hdr, &wl.hdr->n_tiles_j1, wl.tiles_j1, cap_j1_launch,
            tok, dst, dev_err, in_ptr, out_ptr, off, stream);
      }
      if (has_s1) {
        dispatch_wide_bin<Down, StageFmt, 1, true>(
            type, wl.hdr, &wl.hdr->n_tiles_s1, wl.tiles_s1, wl.caps.cap_s1,
            tok, dst, dev_err, in_ptr, out_ptr, off, stream);
      }
      return;
    }

    BinForkEntry &bf = bin_fork_for_current_device();
    check(cudaEventRecord(bf.fork_ev, stream));
    int aux_used = 0;
    bool main_used = false;
    struct JoinOnUnwind {
      BinForkEntry &bf;
      cudaStream_t main_s;
      int &aux_used;
      bool joined = false;
      ~JoinOnUnwind() {
        if (!joined && aux_used > 0) {
          for (int i = 0; i < aux_used; ++i) {
            if (cudaEventRecord(bf.done_ev[i], bf.aux[i]) == cudaSuccess) {
              (void)cudaStreamWaitEvent(main_s, bf.done_ev[i], 0);
            }
          }
        }
      }
    } join_guard{bf, stream, aux_used, false};

    auto pick_stream = [&]() -> cudaStream_t {
      if (!main_used) {
        main_used = true;
        return stream;
      }
      const int idx = aux_used++;
      check(cudaStreamWaitEvent(bf.aux[idx], bf.fork_ev, 0));
      return bf.aux[idx];
    };
    if (has_j4) {
      dispatch_wide_bin<Down, StageFmt, 4, false>(
          type, wl.hdr, &wl.hdr->n_tiles_j4, wl.tiles_j4, wl.caps.cap_j4,
          tok, dst, dev_err, in_ptr, out_ptr, off, pick_stream());
    }
    if (has_j2) {
      dispatch_wide_bin<Down, StageFmt, 2, false>(
          type, wl.hdr, &wl.hdr->n_tiles_j2, wl.tiles_j2, wl.caps.cap_j2,
          tok, dst, dev_err, in_ptr, out_ptr, off, pick_stream());
    }
    if (has_j1) {
      dispatch_wide_bin<Down, StageFmt, 1, false>(
          type, wl.hdr, &wl.hdr->n_tiles_j1, wl.tiles_j1, cap_j1_launch,
          tok, dst, dev_err, in_ptr, out_ptr, off, pick_stream());
    }
    if (has_s1) {
      dispatch_wide_bin<Down, StageFmt, 1, true>(
          type, wl.hdr, &wl.hdr->n_tiles_s1, wl.tiles_s1, wl.caps.cap_s1,
          tok, dst, dev_err, in_ptr, out_ptr, off, pick_stream());
    }
    for (int i = 0; i < aux_used; ++i) {
      check(cudaEventRecord(bf.done_ev[i], bf.aux[i]));
      check(cudaStreamWaitEvent(stream, bf.done_ev[i], 0));
    }
    join_guard.joined = true;
  };

  // 1. Gate/Up (Split=1 over flat FrostTileDesc bins)
  launch_stage.template operator()<false, ActFmt>(l.gu_type, tok_map, nullptr, x, gu, 0);

  // 2. Tiled SwiGLU (1 entry per 256-thread CTA, bounded grid-stride for large batches)
  const unsigned sw_blocks =
      static_cast<unsigned>(std::max<int64_t>(1, std::min<int64_t>(cap_entries, 1024)));
  frost_swiglu_tiled_kernel<<<sw_blocks, 256, 0, stream>>>(wl.hdr, dev_err, gu, h, 1024);
  check(cudaGetLastError());

  // 3. Down (Split=1 over flat FrostTileDesc bins; Down always reads Q8Blk 72 B)
  launch_stage.template operator()<true, sk::FrostActFormat::kQ8_1_72B>(
      l.d_type, nullptr, dst_map, h, parts_out, static_cast<int>(l.down_off));
}

}  // namespace tundra::frost
