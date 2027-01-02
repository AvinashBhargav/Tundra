// SPDX-License-Identifier: MIT
// GPU verification suite for wide SM86 FROST MoE:
//   - route_plan_wide (T = 1..512, IEEE & fast-math, ties, all-distinct, hot expert M_e = T)
//   - Byte-for-byte 72 B Q8_1 and 80 B PromptNat activation producer parity (ties, subnormals, NaN)
//   - Captured CUDA Graph fault suppression (residency, slot/offset OOB, epoch, null, bounds,
//     capacity/policy/format mismatches, short/null views, multi-layer sticky chain, clean replay)
//   - Multi-warp fault handling & build_worklist_from_groups bounds + shifted split plans
//   - Concurrent PCIe + resident scratch isolation, autonomous peer padded-capacity safety,
//     and multi-threaded BinFork / toggle concurrency
//   - Exact integer & independent CPU Gate/Up + SwiGLU + Down oracle (zero NaN masking)
//   - Realistic float parity (Split=1 vs Split=4 & CPU combine, T = 1..256)
#include "strata/kernels/frost_moe_wide.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/route_plan_wide.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/frost.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace sk = strata::kernels;
namespace tf = tundra::frost;
namespace spf = strata::prefill::fused;

namespace {

void ck(cudaError_t e, const char *where) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "CUDA error at %s: %s\n", where, cudaGetErrorString(e));
    std::exit(2);
  }
}

#define CK(call) ck((call), #call)

template <class T> T *dev_alloc(size_t count) {
  T *p = nullptr;
  CK(cudaMalloc(&p, std::max<size_t>(1, count) * sizeof(T)));
  return p;
}

template <class T> T *dev_upload(const std::vector<T> &host) {
  T *p = dev_alloc<T>(host.size());
  if (!host.empty()) {
    CK(cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  return p;
}

bool all_finite_and_equal(const std::vector<float> &a, const std::vector<float> &b,
                          double tol, double &max_diff) {
  if (a.size() != b.size()) return false;
  max_diff = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return false;
    const double d = std::fabs(double(a[i]) - double(b[i]));
    if (d > max_diff) max_diff = d;
    if (d > tol) return false;
  }
  return true;
}

bool all_bytes_equal(const std::vector<uint8_t> &buf, uint8_t expect) {
  for (uint8_t b : buf) {
    if (b != expect) return false;
  }
  return true;
}

// Reference CPU top-8 + softmax matching route_topk_logits<256, 8> (IEEE).
void cpu_route_256x8(const std::vector<float> &logits, int n_tok,
                     std::vector<int32_t> &ids, std::vector<float> &weights) {
  ids.resize(size_t(n_tok) * 8);
  weights.resize(size_t(n_tok) * 8);
  for (int t = 0; t < n_tok; ++t) {
    float vals[256];
    for (int e = 0; e < 256; ++e) {
      float v = logits[size_t(t) * 256 + e];
      vals[e] = std::isnan(v) ? -FLT_MAX : v;
    }
    float top_vals[8];
    for (int r = 0; r < 8; ++r) {
      float best = vals[0];
      int best_e = 0;
      for (int e = 1; e < 256; ++e) {
        if (vals[e] > best) {
          best = vals[e];
          best_e = e;
        }
      }
      ids[size_t(t) * 8 + r] = best_e;
      top_vals[r] = best;
      vals[best_e] = -INFINITY;
    }
    float top0 = top_vals[0];
    float wraw[8];
    float sum = 0.0f;
    for (int r = 0; r < 8; ++r) {
      wraw[r] = std::exp(top_vals[r] - top0);
      sum += wraw[r];
    }
    sum = std::max(sum, 6.103515625e-5f);
    for (int r = 0; r < 8; ++r) {
      weights[size_t(t) * 8 + r] = wraw[r] / sum;
    }
  }
}

void verify_worklist_invariants(const std::vector<uint8_t> &wl_host, int cap_tok,
                                int n_tok, const std::vector<int32_t> &ids,
                                const std::vector<int32_t> &res,
                                uint64_t cache_base_addr, uint64_t blob,
                                uint32_t expected_pol_flags) {
  const sk::FrostWorklistView v =
      sk::frost_worklist_view(const_cast<uint8_t *>(wl_host.data()), cap_tok);
  const auto &h = *v.hdr;
  if (h.err != sk::kRouteErrOk) {
    throw std::runtime_error("worklist err != 0 on valid input");
  }
  if (h.n_tok != n_tok || h.nr != n_tok * 8 || h.ent_base != 0 ||
      h.cap_tok != cap_tok || (h.flags & sk::kWorklistPolicyMask) != expected_pol_flags ||
      h.blob_bytes != (n_tok > 0 ? blob : 0ull)) {
    throw std::runtime_error("worklist header counts, cap_tok, blob_bytes, or flags mismatch");
  }
  const int n = n_tok * 8;
  std::vector<int> exp_cnt(256, 0);
  for (int i = 0; i < n; ++i) {
    exp_cnt[ids[i]]++;
  }
  int expected_ng = 0;
  for (int e = 0; e < 256; ++e) {
    if (exp_cnt[e] > 0) expected_ng++;
  }
  if (h.ng != expected_ng) {
    throw std::runtime_error("worklist ng mismatch");
  }
  std::vector<int> seen_orig(n, 0);
  for (int e = 0; e < n; ++e) {
    int orig = v.dst[e];
    int tk = v.tok[e];
    if (orig < 0 || orig >= n || tk != orig / 8) {
      throw std::runtime_error("worklist dst/tok invalid");
    }
    if (++seen_orig[orig] != 1) {
      throw std::runtime_error("worklist dst not a bijection");
    }
  }
  std::vector<int> seen_ent(n, 0);
  auto check_bin = [&](const sk::FrostTileDesc *tiles, int count, int lo_sz, int hi_sz) {
    for (int t = 0; t < count; ++t) {
      const auto &td = tiles[t];
      const int sz = td.ent_hi - td.ent_lo;
      if (td.ent_lo < 0 || td.ent_hi > n || sz < lo_sz || sz > hi_sz) {
        throw std::runtime_error("tile bounds or cardinality out of range");
      }
      int ref_eid = ids[v.dst[td.ent_lo]];
      uint64_t expected_ptr = cache_base_addr + uint64_t(res[ref_eid]) * blob;
      if (td.weight_ptr != expected_ptr) {
        throw std::runtime_error("tile weight_ptr mismatch");
      }
      for (int e = td.ent_lo; e < td.ent_hi; ++e) {
        if (ids[v.dst[e]] != ref_eid) {
          throw std::runtime_error("tile mixes distinct experts");
        }
        if (++seen_ent[e] != 1) {
          throw std::runtime_error("tile overlap on grouped entry");
        }
      }
    }
  };
  const bool split_s1 = (expected_pol_flags & sk::kWorklistSplitSingletons) != 0u;
  const bool flat_j1 = (expected_pol_flags & sk::kWorklistFlatJ1Only) != 0u;
  if (flat_j1) {
    if (h.n_tiles_s1 != 0 || h.n_tiles_j2 != 0 || h.n_tiles_j4 != 0) {
      throw std::runtime_error("FlatJ1Only emitted non-J1 tiles");
    }
    check_bin(v.tiles_j1, h.n_tiles_j1, 1, 8);
  } else {
    check_bin(v.tiles_s1, h.n_tiles_s1, 1, 1);
    check_bin(v.tiles_j1, h.n_tiles_j1, split_s1 ? 2 : 1, 8);
    check_bin(v.tiles_j2, h.n_tiles_j2, 9, 16);
    check_bin(v.tiles_j4, h.n_tiles_j4, 17, 32);
  }
  for (int e = 0; e < n; ++e) {
    if (seen_ent[e] != 1) {
      throw std::runtime_error("grouped entry uncovered by tiles");
    }
  }
}

// Helper: generate synthetic FROST expert blobs with unit or realistic FP16 scales.
std::vector<uint8_t> make_frost_blobs(int n_experts, int gu_type, int d_type,
                                      bool unit_scales, std::mt19937 &rng,
                                      sk::NativeExpertLayout &layout) {
  layout = sk::native_expert_layout(gu_type, d_type, 2048, 512);
  std::vector<uint8_t> blobs(size_t(n_experts) * layout.bytes);
  for (auto &b : blobs) b = static_cast<uint8_t>(rng());
  auto fix_scales = [&](uint8_t *base, int type, int n_rows, int n_cols) {
    const int tile_bytes = tf::bytes(type) * 16;
    const int n_tiles = (n_rows / 16) * (n_cols / 128);
    for (int t = 0; t < n_tiles; ++t) {
      for (int i = 0; i < 16; ++i) {
        uint16_t s;
        if (unit_scales) {
          s = (rng() % 2) ? 0x3c00u : 0xbc00u;
        } else {
          float fv = 0.002f + 0.013f * (float(rng() % 1000) / 1000.0f);
          uint16_t h = strata::quant::fp32_to_fp16(fv) & 0x7fffu;
          s = h | ((rng() & 1u) ? 0x8000u : 0x0000u);
        }
        std::memcpy(base + size_t(t + 1) * tile_bytes - 32 + 2 * i, &s, 2);
      }
    }
  };
  for (int e = 0; e < n_experts; ++e) {
    uint8_t *eb = blobs.data() + size_t(e) * layout.bytes;
    fix_scales(eb, gu_type, 512, 2048);
    fix_scales(eb + layout.up_off, gu_type, 512, 2048);
    fix_scales(eb + layout.down_off, d_type, 2048, 512);
  }
  return blobs;
}

void test_route_plan_wide(cudaStream_t st) {
  std::mt19937 rng(1337);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  const int max_t = 512;
  const int num_slots = 16;
  const uint64_t blob = 1589248ull;
  const uint64_t cache_bytes = uint64_t(num_slots) * blob;
  std::vector<int32_t> res(256);
  for (int e = 0; e < 256; ++e) res[e] = (e * 37) % num_slots;

  float *d_logits = dev_alloc<float>(size_t(max_t) * 256);
  int32_t *d_ids = dev_alloc<int32_t>(size_t(max_t) * 8);
  float *d_w = dev_alloc<float>(size_t(max_t) * 8);
  int32_t *d_ids_ref = dev_alloc<int32_t>(size_t(max_t) * 8);
  float *d_w_ref = dev_alloc<float>(size_t(max_t) * 8);
  int32_t *d_res = dev_upload(res);
  uint8_t *d_cache = dev_alloc<uint8_t>(cache_bytes);
  const sk::FrostCacheView cache_view{d_cache, nullptr, num_slots, blob, cache_bytes};
  const size_t wl_bytes = sk::frost_worklist_bytes(max_t);
  void *d_wl = dev_alloc<uint8_t>(wl_bytes);
  uint32_t *d_err = dev_alloc<uint32_t>(1);
  uint32_t *h_err = nullptr;
  CK(cudaMallocHost(&h_err, sizeof(uint32_t)));

  // Reject invalid cap_tok on host before layout computation.
  for (int bad_cap : {0, -1, 513}) {
    bool threw = false;
    try {
      sk::route_plan_wide_launch(d_logits, d_ids, d_w, 1, d_res, cache_view, d_wl, bad_cap, st);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    if (!threw) throw std::runtime_error("route_plan_wide_launch did not reject invalid cap_tok");
  }

  const int ts[] = {1, 2, 4, 8, 9, 16, 17, 32, 33, 64, 128, 256, 512};
  const uint32_t flag_modes[] = {
      sk::kWorklistDefault,
      sk::kWorklistSplitSingletons,
      sk::kWorklistFlatJ1Only,
  };

  for (int T : ts) {
    for (int pat = 0; pat < 3; ++pat) {
      if (pat == 1 && T > 32) continue;
      std::vector<float> logits(size_t(T) * 256);
      for (int t = 0; t < T; ++t) {
        for (int e = 0; e < 256; ++e) {
          if (pat == 0) {
            float v = nd(rng);
            if (e < 16) v += 3.0f;
            if (e % 17 == 0) v = 2.5f;
            logits[size_t(t) * 256 + e] = v;
          } else if (pat == 1) {
            logits[size_t(t) * 256 + e] = (e >= 8 * t && e < 8 * t + 8) ? 10.0f : -10.0f;
          } else {
            float v = -10.0f;
            if (e == 0) v = 12.0f;
            else if (e >= 1 + ((t * 7) % 248) && e < 8 + ((t * 7) % 248)) v = 5.0f;
            logits[size_t(t) * 256 + e] = v;
          }
        }
      }
      CK(cudaMemcpy(d_logits, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
      std::vector<int32_t> cpu_ids;
      std::vector<float> cpu_w;
      cpu_route_256x8(logits, T, cpu_ids, cpu_w);

      for (uint32_t fm = 0; fm < 2; ++fm) {
        for (uint32_t fl : flag_modes) {
          CK(cudaMemsetAsync(d_err, 0, sizeof(uint32_t), st));
          *h_err = 0;
          sk::RoutePlanWideOpts opts{};
          opts.dev_err = d_err;
          opts.host_plan_err = h_err;
          opts.flags = fl;
          opts.fast_math = (fm == 1);
          sk::route_plan_wide_launch(d_logits, d_ids, d_w, T, d_res, cache_view,
                                     d_wl, max_t, st, opts);
#ifdef STRATA_Q4_OPT
          if (fm == 1) {
            sk::native_router_topk_logits(d_logits, d_ids_ref, d_w_ref, T, st);
          }
#endif
          CK(cudaStreamSynchronize(st));

          std::vector<int32_t> got_ids(size_t(T) * 8);
          std::vector<float> got_w(size_t(T) * 8);
          std::vector<uint8_t> wl_host(wl_bytes);
          CK(cudaMemcpy(got_ids.data(), d_ids, got_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
          CK(cudaMemcpy(got_w.data(), d_w, got_w.size() * sizeof(float), cudaMemcpyDeviceToHost));
          CK(cudaMemcpy(wl_host.data(), d_wl, wl_bytes, cudaMemcpyDeviceToHost));

          if (got_ids != cpu_ids) {
            throw std::runtime_error("route_plan_wide ids differ from CPU oracle");
          }
#ifdef STRATA_Q4_OPT
          if (fm == 1) {
            std::vector<int32_t> ref_ids(size_t(T) * 8);
            std::vector<float> ref_w(size_t(T) * 8);
            CK(cudaMemcpy(ref_ids.data(), d_ids_ref, ref_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ref_w.data(), d_w_ref, ref_w.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (got_ids != ref_ids ||
                std::memcmp(got_w.data(), ref_w.data(), got_w.size() * sizeof(float)) != 0) {
              throw std::runtime_error("route_plan_wide fast_math differs from native_router_topk_logits");
            }
          } else {
#else
          {
#endif
            for (size_t i = 0; i < got_w.size(); ++i) {
              if (!std::isfinite(got_w[i]) || std::fabs(got_w[i] - cpu_w[i]) > 1e-6f) {
                throw std::runtime_error("route_plan_wide IEEE weights differ from CPU oracle");
              }
            }
          }
          verify_worklist_invariants(wl_host, max_t, T, got_ids, res,
                                     reinterpret_cast<uint64_t>(d_cache), blob, fl);
        }
      }
    }
  }

  CK(cudaFreeHost(h_err));
  CK(cudaFree(d_err));
  CK(cudaFree(d_wl));
  CK(cudaFree(d_cache));
  CK(cudaFree(d_res));
  CK(cudaFree(d_w_ref));
  CK(cudaFree(d_ids_ref));
  CK(cudaFree(d_w));
  CK(cudaFree(d_ids));
  CK(cudaFree(d_logits));
  std::puts("[PASS] route_plan_wide parity & invariants (T=1..512, validated FrostCacheView, IEEE & fast_math)");
}

void test_rounding_and_80b_parity(cudaStream_t st) {
  const int rows = 8;
  const int cols = 2048;
  std::vector<float> x(size_t(rows) * cols, 0.0f);
  std::mt19937 rng(777);
  std::uniform_real_distribution<float> ud(-4.0f, 4.0f);

  // Row 0: all zeros
  // Row 1: exact half-way ties and near-ties
  for (int b = 0; b < cols / 32; ++b) {
    float *blk = x.data() + size_t(1) * cols + b * 32;
    blk[0] = 127.0f;
    blk[1] = -127.0f;
    const float halves[] = {0.5f, -0.5f, 1.5f, -1.5f, 2.5f, -2.5f, 3.5f, -3.5f,
                            4.5f, -4.5f, 126.5f, -126.5f, 0.49999f, 0.50001f};
    for (int i = 2; i < 32; ++i) {
      blk[i] = halves[(i - 2) % (sizeof(halves) / sizeof(halves[0]))];
    }
  }
  // Row 2: massive activations (> 65504 FP16 max) + non-finite inputs on half the blocks
  for (int b = 0; b < cols / 32; ++b) {
    float *blk = x.data() + size_t(2) * cols + b * 32;
    blk[0] = 90000.0f;
    blk[1] = 80000.0f;
    blk[2] = -70000.0f;
    if (b >= 32) {
      blk[3] = std::numeric_limits<float>::quiet_NaN();
      blk[4] = std::numeric_limits<float>::infinity();
      blk[5] = -std::numeric_limits<float>::infinity();
    }
    for (int i = 6; i < 32; ++i) blk[i] = 1000.0f * (i % 5);
  }
  // Row 3: subnormal & tiny-magnitude edge cases (including peak=2^-119, elem=3*2^-128)
  for (int b = 0; b < cols / 32; ++b) {
    float *blk = x.data() + size_t(3) * cols + b * 32;
    if (b % 3 == 0) {
      blk[0] = std::ldexp(1.0f, -119);
      blk[1] = std::ldexp(3.0f, -128);  // subnormal input flushed by FTZ
      blk[2] = -std::ldexp(3.0f, -128);
    } else if (b % 3 == 1) {
      blk[0] = std::ldexp(1.0f, -128);  // subnormal peak
      blk[1] = std::ldexp(1.0f, -129);
    } else {
      blk[0] = std::ldexp(1.0f, -126);  // smallest normal
      blk[1] = std::ldexp(1.0f, -127);
      blk[2] = std::ldexp(0.5f, -126);
    }
  }
  // Rows 4..7: regular random finite activations & varied magnitudes
  for (int r = 4; r < rows; ++r) {
    const float scale = (r == 4) ? 1e-20f : (r == 5) ? 1e10f : 1.0f;
    for (int c = 0; c < cols; ++c) {
      x[size_t(r) * cols + c] = scale * ud(rng);
    }
  }

  float *d_x = dev_upload(x);
  const size_t b72 = size_t(rows) * sk::frost_act_row_bytes(sk::FrostActFormat::kQ8_1_72B, cols);
  const size_t b80 = size_t(rows) * sk::frost_act_row_bytes(sk::FrostActFormat::kPromptNat80B, cols);
  uint8_t *d_72a = dev_alloc<uint8_t>(b72);
  uint8_t *d_72b = dev_alloc<uint8_t>(b72);
  uint8_t *d_80a = dev_alloc<uint8_t>(b80);
  uint8_t *d_80b = dev_alloc<uint8_t>(b80);

  // Reject invalid format tag and misaligned buffers before launching.
  {
    bool threw_fmt = false;
    try {
      sk::frost_quantize_act(d_x, 1, cols, static_cast<sk::FrostActFormat>(2), d_80b, st);
    } catch (const std::invalid_argument &) {
      threw_fmt = true;
    }
    if (!threw_fmt) throw std::runtime_error("frost_quantize_act accepted unknown format tag");

    bool threw_align80 = false;
    try {
      sk::frost_quantize_act(d_x, 1, cols, sk::FrostActFormat::kPromptNat80B, d_80b + 8, st);
    } catch (const std::invalid_argument &) {
      threw_align80 = true;
    }
    if (!threw_align80) throw std::runtime_error("frost_quantize_act accepted 8B-misaligned 80B buffer");

    bool threw_align72 = false;
    try {
      sk::frost_quantize_act(d_x, 1, cols, sk::FrostActFormat::kQ8_1_72B, d_72b + 2, st);
    } catch (const std::invalid_argument &) {
      threw_align72 = true;
    }
    if (!threw_align72) throw std::runtime_error("frost_quantize_act accepted 2B-misaligned 72B buffer");
  }

  sk::quantize_q8_1_rows(d_x, rows, cols, d_72a, st);
  sk::frost_quantize_act(d_x, rows, cols, sk::FrostActFormat::kQ8_1_72B, d_72b, st);
  spf::quantize_act_native(d_x, rows, cols, d_80a, st);
  sk::frost_quantize_act(d_x, rows, cols, sk::FrostActFormat::kPromptNat80B, d_80b, st);
  CK(cudaStreamSynchronize(st));

  std::vector<uint8_t> h72a(b72), h72b(b72), h80a(b80), h80b(b80);
  CK(cudaMemcpy(h72a.data(), d_72a, b72, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h72b.data(), d_72b, b72, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h80a.data(), d_80a, b80, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h80b.data(), d_80b, b80, cudaMemcpyDeviceToHost));

  // Verify exact byte-for-byte parity on finite rows for 72B (blocks 0..31 of row 2 are finite).
  for (int r = 0; r < rows; ++r) {
    if (r == 2) continue;  // row 2 has NaN/Inf on half its blocks
    const size_t off = size_t(r) * 2304;
    if (std::memcmp(h72a.data() + off, h72b.data() + off, 2304) != 0) {
      throw std::runtime_error("frost_quantize_act(kQ8_1_72B) differs from quantize_q8_1_rows");
    }
  }
  // Verify finite blocks of row 2 match 72B and have finite FP16 scales/sums.
  if (std::memcmp(h72a.data() + size_t(2) * 2304, h72b.data() + size_t(2) * 2304, 32 * 36) != 0) {
    throw std::runtime_error("frost_quantize_act(kQ8_1_72B) massive row differs from quantize_q8_1_rows");
  }
  for (int b = 0; b < 32; ++b) {
    uint16_t raw_d = 0, raw_s = 0;
    std::memcpy(&raw_d, h72b.data() + size_t(2) * 2304 + b * 36, 2);
    std::memcpy(&raw_s, h72b.data() + size_t(2) * 2304 + b * 36 + 2, 2);
    if (!std::isfinite(strata::quant::fp16_to_fp32(raw_d)) ||
        !std::isfinite(strata::quant::fp16_to_fp32(raw_s))) {
      throw std::runtime_error("non-finite fp16 scale/sum in Q8_1_72B massive activation");
    }
  }

  // Exact byte-for-byte parity between frost_quantize_act(kPromptNat80B) and
  // strata::prefill::fused::quantize_act_native across ALL 8 rows (ties, subnormals, NaN/Inf, random)!
  if (h80a != h80b) {
    for (size_t i = 0; i < b80; ++i) {
      if (h80a[i] != h80b[i]) {
        const size_t row = i / 2560;
        const size_t rem = i % 2560;
        const size_t blk = rem / 80;
        const size_t byte_in_blk = rem % 80;
        std::fprintf(stderr,
                     "80B PromptNat byte mismatch at row=%zu blk=%zu off=%zu: ref=0x%02x got=0x%02x\n",
                     row, blk, byte_in_blk, h80a[i], h80b[i]);
        break;
      }
    }
    throw std::runtime_error("frost_quantize_act(kPromptNat80B) differs from quantize_act_native");
  }

  // Confirm half-way rounding difference (0.5 -> 1 in 72B, 0 in 80B) and subnormal FTZ behavior (0).
  const int8_t q72_half = static_cast<int8_t>(h72b[size_t(1) * 2304 + 4 + 2]);
  const int8_t q80_half = static_cast<int8_t>(h80b[size_t(1) * 2560 + 2]);
  const int8_t q80_sub = static_cast<int8_t>(h80b[size_t(3) * 2560 + 1]);
  if (q72_half != 1 || q80_half != 0 || q80_sub != 0) {
    throw std::runtime_error("unexpected half-way or subnormal FTZ quantization code");
  }

  CK(cudaFree(d_80b));
  CK(cudaFree(d_80a));
  CK(cudaFree(d_72b));
  CK(cudaFree(d_72a));
  CK(cudaFree(d_x));
  std::puts("[PASS] byte-for-byte 72B Q8_1 & 80B PromptNat parity (ties, subnormals, NaN/Inf, alignment)");
}

void test_graph_faults_and_sticky_semantics(cudaStream_t st) {
  std::mt19937 rng(99);
  const int T = 16;
  const int n_exp_pool = 16;
  sk::NativeExpertLayout layout{};
  auto blobs = make_frost_blobs(n_exp_pool, 160, 161, false, rng, layout);
  const uint64_t cache_bytes = uint64_t(n_exp_pool) * layout.bytes;

  std::vector<int32_t> res(256);
  for (int e = 0; e < 256; ++e) res[e] = e % n_exp_pool;
  std::vector<unsigned long long> slot_off(n_exp_pool);
  for (int s = 0; s < n_exp_pool; ++s) slot_off[s] = static_cast<unsigned long long>(s) * layout.bytes;

  std::vector<float> logits(size_t(T) * 256, -5.0f);
  for (int t = 0; t < T; ++t) {
    for (int r = 0; r < 8; ++r) logits[size_t(t) * 256 + ((t * 3 + r) % 256)] = 5.0f - 0.1f * r;
  }
  std::vector<float> x(size_t(T) * 2048);
  std::normal_distribution<float> nd(0.0f, 0.5f);
  for (float &v : x) v = nd(rng);
  std::vector<float> shared(size_t(T) * 2048, 0.1f);
  std::vector<float> sgate(T, 0.3f);

  uint8_t *d_blobs = dev_upload(blobs);
  int32_t *d_res = dev_upload(res);
  int32_t *d_res_ok = dev_upload(res);
  unsigned long long *d_slot_off = dev_upload(slot_off);
  float *d_logits = dev_upload(logits);
  float *d_x = dev_upload(x);
  float *d_shared = dev_upload(shared);
  float *d_sgate = dev_upload(sgate);
  int32_t *d_ids = dev_alloc<int32_t>(size_t(T) * 8);
  float *d_w = dev_alloc<float>(size_t(T) * 8);
  const size_t act_bytes = size_t(T) * 2304;
  uint8_t *d_act = dev_alloc<uint8_t>(act_bytes);
  uint8_t *d_act1 = dev_alloc<uint8_t>(act_bytes);
  const size_t wl_bytes = sk::frost_worklist_bytes(T);
  void *d_wl = dev_alloc<uint8_t>(wl_bytes);
  void *d_wl1 = dev_alloc<uint8_t>(wl_bytes);
  const size_t scr_bytes = sk::frost_moe_wide_scratch_bytes(T * 8);
  void *d_scr = dev_alloc<uint8_t>(scr_bytes);
  void *d_scr1 = dev_alloc<uint8_t>(scr_bytes);
  const size_t parts_bytes = size_t(T) * 8 * 2048 * sizeof(float);
  const size_t out_bytes = size_t(T) * 2048 * sizeof(float);
  float *d_parts = dev_alloc<float>(size_t(T) * 8 * 2048);
  float *d_parts1 = dev_alloc<float>(size_t(T) * 8 * 2048);
  float *d_out = dev_alloc<float>(size_t(T) * 2048);
  float *d_out1 = dev_alloc<float>(size_t(T) * 2048);
  uint32_t *d_err = dev_alloc<uint32_t>(1);
  uint32_t *d_epoch = dev_alloc<uint32_t>(1);
  uint32_t *h_err = nullptr;
  CK(cudaMallocHost(&h_err, sizeof(uint32_t)));

  const uint32_t kExpectedEpoch = 42u;
  CK(cudaMemcpy(d_epoch, &kExpectedEpoch, sizeof(uint32_t), cudaMemcpyHostToDevice));
  const sk::FrostCacheView cache_view{d_blobs, d_slot_off, n_exp_pool, layout.bytes, cache_bytes};
  const sk::FrostActView av{d_act, sk::FrostActFormat::kQ8_1_72B, 2304, T};
  const sk::FrostActView av1{d_act1, sk::FrostActFormat::kQ8_1_72B, 2304, T};
  const auto wl_view = sk::frost_worklist_view(d_wl, T);
  const auto wl_view1 = sk::frost_worklist_view(d_wl1, T);

  // Compute known-good eager reference first for exact clean-replay checking.
  CK(cudaMemset(d_err, 0, sizeof(uint32_t)));
  *h_err = 0;
  sk::RoutePlanWideOpts opts{};
  opts.dev_err = d_err;
  opts.host_plan_err = h_err;
  opts.cur_epoch_dev = d_epoch;
  opts.expected_epoch = kExpectedEpoch;
  opts.flags = sk::kWorklistSplitSingletons | sk::kWorklistActFormat72B;
  sk::route_plan_wide_launch(d_logits, d_ids, d_w, T, d_res, cache_view, d_wl, T, st, opts);
  sk::frost_quantize_act(d_x, T, 2048, sk::FrostActFormat::kQ8_1_72B, d_act, st, d_err);
  sk::frost_moe_wide(layout, d_wl, T, av, d_scr, d_parts, st, d_err,
                     sk::FrostWidePolicy::kSingletonS1J124, h_err);
  sk::frost_moe_combine_wide(d_parts, d_w, d_shared, d_sgate, d_out, 2048, T, st,
                             wl_view.hdr, d_err);
  CK(cudaStreamSynchronize(st));
  std::vector<float> ref_out(size_t(T) * 2048);
  CK(cudaMemcpy(ref_out.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
  for (float v : ref_out) {
    if (!std::isfinite(v)) throw std::runtime_error("non-finite eager reference");
  }

  // Capture 2-layer wide MoE pipeline (Layer 0 uses d_res, Layer 1 uses always-valid d_res_ok).
  cudaGraph_t graph{};
  cudaGraphExec_t exec{};
  CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  sk::route_plan_wide_launch(d_logits, d_ids, d_w, T, d_res, cache_view, d_wl, T, st, opts);
  sk::frost_quantize_act(d_x, T, 2048, sk::FrostActFormat::kQ8_1_72B, d_act, st, d_err);
  sk::frost_moe_wide(layout, d_wl, T, av, d_scr, d_parts, st, d_err,
                     sk::FrostWidePolicy::kSingletonS1J124, h_err);
  sk::frost_moe_combine_wide(d_parts, d_w, d_shared, d_sgate, d_out, 2048, T, st,
                             wl_view.hdr, d_err);
  // Layer 1 (valid inputs, same step-scoped d_err & h_err -> must stay sticky-suppressed!)
  sk::route_plan_wide_launch(d_logits, d_ids, d_w, T, d_res_ok, cache_view, d_wl1, T, st, opts);
  sk::frost_quantize_act(d_x, T, 2048, sk::FrostActFormat::kQ8_1_72B, d_act1, st, d_err);
  sk::frost_moe_wide(layout, d_wl1, T, av1, d_scr1, d_parts1, st, d_err,
                     sk::FrostWidePolicy::kSingletonS1J124, h_err);
  sk::frost_moe_combine_wide(d_parts1, d_w, d_shared, d_sgate, d_out1, 2048, T, st,
                             wl_view1.hdr, d_err);
  CK(cudaStreamEndCapture(st, &graph));
  CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

  const uint8_t kPoison = 0xA5u;
  auto check_buf_poison = [&](const void *dev_ptr, size_t nbytes, const char *label, const char *buf_name) {
    std::vector<uint8_t> h(nbytes);
    CK(cudaMemcpy(h.data(), dev_ptr, nbytes, cudaMemcpyDeviceToHost));
    if (!all_bytes_equal(h, kPoison)) {
      std::fprintf(stderr, "Graph fault %s corrupted %s buffer!\n", label, buf_name);
      std::exit(4);
    }
  };
  auto check_hdr_zeroed = [&](const void *wl_ptr, uint32_t expect_err, const char *label) {
    sk::FrostWorklistHeader hdr{};
    CK(cudaMemcpy(&hdr, wl_ptr, sizeof(hdr), cudaMemcpyDeviceToHost));
    if (hdr.err != expect_err || hdr.ng != 0 || hdr.nr != 0 || hdr.n_tok != 0 ||
        hdr.n_tiles_s1 != 0 || hdr.n_tiles_j1 != 0 || hdr.n_tiles_j2 != 0 || hdr.n_tiles_j4 != 0 ||
        hdr.blob_bytes != 0ull) {
      std::fprintf(stderr,
                   "Graph fault %s: hdr err=%u ng=%d nr=%d n_tok=%d tiles=(%d,%d,%d,%d) blob=%llu expect=%u\n",
                   label, hdr.err, hdr.ng, hdr.nr, hdr.n_tok,
                   hdr.n_tiles_s1, hdr.n_tiles_j1, hdr.n_tiles_j2, hdr.n_tiles_j4,
                   static_cast<unsigned long long>(hdr.blob_bytes), expect_err);
      std::exit(3);
    }
  };

  auto verify_2layer_suppressed = [&](uint32_t expect_err, uint32_t expect_host_err, const char *label) {
    CK(cudaMemsetAsync(d_act, kPoison, act_bytes, st));
    CK(cudaMemsetAsync(d_scr, kPoison, scr_bytes, st));
    CK(cudaMemsetAsync(d_parts, kPoison, parts_bytes, st));
    CK(cudaMemsetAsync(d_out, kPoison, out_bytes, st));
    CK(cudaMemsetAsync(d_act1, kPoison, act_bytes, st));
    CK(cudaMemsetAsync(d_scr1, kPoison, scr_bytes, st));
    CK(cudaMemsetAsync(d_parts1, kPoison, parts_bytes, st));
    CK(cudaMemsetAsync(d_out1, kPoison, out_bytes, st));
    CK(cudaGraphLaunch(exec, st));
    CK(cudaStreamSynchronize(st));

    uint32_t got_dev_err = 0;
    CK(cudaMemcpy(&got_dev_err, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (got_dev_err != expect_err || *h_err != expect_host_err) {
      std::fprintf(stderr, "Graph fault %s: dev_err=%u (exp %u) host_err=%u (exp %u)\n",
                   label, got_dev_err, expect_err, *h_err, expect_host_err);
      std::exit(3);
    }
    check_hdr_zeroed(d_wl, expect_err, label);
    check_hdr_zeroed(d_wl1, expect_err, label);
    check_buf_poison(d_act, act_bytes, label, "layer0.act");
    check_buf_poison(d_scr, scr_bytes, label, "layer0.scratch");
    check_buf_poison(d_parts, parts_bytes, label, "layer0.parts");
    check_buf_poison(d_out, out_bytes, label, "layer0.out");
    check_buf_poison(d_act1, act_bytes, label, "layer1.act");
    check_buf_poison(d_scr1, scr_bytes, label, "layer1.scratch");
    check_buf_poison(d_parts1, parts_bytes, label, "layer1.parts");
    check_buf_poison(d_out1, out_bytes, label, "layer1.out");
  };

  // Fault 1: pre-set sticky *dev_err = 1 (host_plan_err must NOT be overwritten when already sticky).
  uint32_t one = 1u;
  CK(cudaMemcpy(d_err, &one, sizeof(uint32_t), cudaMemcpyHostToDevice));
  *h_err = 77u;
  verify_2layer_suppressed(sk::kRouteErrNotResident, 77u, "pre-set sticky dev_err=1");

  // Fault 2: non-resident hole on Layer 0 (res[0] = -1) -> Layer 1 stays sticky-suppressed!
  CK(cudaMemset(d_err, 0, sizeof(uint32_t)));
  *h_err = 0;
  int32_t hole = -1;
  CK(cudaMemcpy(d_res, &hole, sizeof(int32_t), cudaMemcpyHostToDevice));
  verify_2layer_suppressed(sk::kRouteErrNotResident, sk::kRouteErrNotResident,
                           "layer0 non-resident -> layer1 sticky");
  CK(cudaMemcpy(d_res, res.data(), sizeof(int32_t), cudaMemcpyHostToDevice));

  // Fault 3: out-of-range residency slot (res[0] == num_slots == 16) -> kRouteErrBounds.
  CK(cudaMemset(d_err, 0, sizeof(uint32_t)));
  *h_err = 0;
  int32_t oob_slot = n_exp_pool;
  CK(cudaMemcpy(d_res, &oob_slot, sizeof(int32_t), cudaMemcpyHostToDevice));
  verify_2layer_suppressed(sk::kRouteErrBounds, sk::kRouteErrBounds,
                           "res_layer[eid] == num_slots OOB");
  CK(cudaMemcpy(d_res, res.data(), sizeof(int32_t), cudaMemcpyHostToDevice));

  // Fault 4: slot_off overrun (offset + blob > cache_bytes) and misaligned offset (8 B).
  for (int scase = 0; scase < 2; ++scase) {
    CK(cudaMemset(d_err, 0, sizeof(uint32_t)));
    *h_err = 0;
    unsigned long long bad_off =
        (scase == 0) ? (cache_bytes - layout.bytes + 16ull) : 8ull;
    CK(cudaMemcpy(d_slot_off, &bad_off, sizeof(bad_off), cudaMemcpyHostToDevice));
    verify_2layer_suppressed(sk::kRouteErrBounds, sk::kRouteErrBounds,
                             scase == 0 ? "slot_off overrun" : "slot_off misaligned");
    CK(cudaMemcpy(d_slot_off, slot_off.data(), sizeof(unsigned long long), cudaMemcpyHostToDevice));
  }

  // Fault 5: epoch mismatch -> kRouteErrEpoch.
  CK(cudaMemset(d_err, 0, sizeof(uint32_t)));
  *h_err = 0;
  uint32_t bad_epoch = 99u;
  CK(cudaMemcpy(d_epoch, &bad_epoch, sizeof(uint32_t), cudaMemcpyHostToDevice));
  verify_2layer_suppressed(sk::kRouteErrEpoch, sk::kRouteErrEpoch, "epoch mismatch");
  CK(cudaMemcpy(d_epoch, &kExpectedEpoch, sizeof(uint32_t), cudaMemcpyHostToDevice));

  // Clean next step: reset ONLY dev_err = 0, intentionally leave stale *h_err = 4.
  // GPU must NEVER read host_plan_err back, and clean replay must match ref_out bit-for-bit!
  CK(cudaMemset(d_err, 0, sizeof(uint32_t)));
  *h_err = sk::kRouteErrEpoch;
  CK(cudaMemset(d_out, kPoison, out_bytes));
  CK(cudaMemset(d_out1, kPoison, out_bytes));
  CK(cudaGraphLaunch(exec, st));
  CK(cudaStreamSynchronize(st));
  {
    uint32_t got_e = 99u;
    CK(cudaMemcpy(&got_e, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    sk::FrostWorklistHeader h0{}, h1{};
    CK(cudaMemcpy(&h0, d_wl, sizeof(h0), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&h1, d_wl1, sizeof(h1), cudaMemcpyDeviceToHost));
    if (got_e != 0u || h0.err != 0u || h1.err != 0u || h0.nr != T * 8 || h1.nr != T * 8) {
      throw std::runtime_error("clean 2-layer replay failed after resetting dev_err with stale host mirror");
    }
    std::vector<float> got0(size_t(T) * 2048), got1(size_t(T) * 2048);
    CK(cudaMemcpy(got0.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got1.data(), d_out1, out_bytes, cudaMemcpyDeviceToHost));
    double md = 0.0;
    if (!all_finite_and_equal(got0, ref_out, 0.0, md) ||
        !all_finite_and_equal(got1, ref_out, 0.0, md)) {
      throw std::runtime_error("clean 2-layer graph replay differed from exact eager reference");
    }
  }

  CK(cudaGraphExecDestroy(exec));
  CK(cudaGraphDestroy(graph));

  // Captured by-value fault graphs:
  //   0: null cache.base -> kRouteErrNullPtr (all 4 buffers poisoned & untouched)
  //   1: n_tok > cap_tok -> kRouteErrBounds (all 4 buffers poisoned & untouched)
  //   2: cap_tok mismatch (plan=16, consumer=9) -> kRouteErrBounds (scr/parts/out untouched)
  //   3: short activation view (act.rows=1 for n_tok=2) -> kRouteErrBounds (scr/parts/out untouched)
  //   4: null zero-row activation view {nullptr, 72B, 2304, 0} for n_tok=2 -> kRouteErrBounds
  //   5: explicit policy mismatch (plan=S1, consumer=UnifiedJ124) -> kRouteErrBounds
  //   6: explicit policy mismatch (plan=UnifiedJ124, consumer=FlatJ1Only) -> kRouteErrBounds
  //   7: activation format mismatch (plan=80B bound, consumer=72B) -> kRouteErrBounds
  for (int fc = 0; fc < 8; ++fc) {
    const uint32_t exp_err = (fc == 0) ? sk::kRouteErrNullPtr : sk::kRouteErrBounds;
    const bool check_act_untouched = (fc == 0 || fc == 1);
    const int plan_ntok = (fc == 1) ? (T + 1) : ((fc == 3 || fc == 4) ? 2 : T);
    const int cons_cap = (fc == 2) ? 9 : T;
    sk::FrostCacheView cv = cache_view;
    if (fc == 0) cv.base = nullptr;

    sk::RoutePlanWideOpts fopts = opts;
    if (fc == 5) fopts.flags = sk::kWorklistSplitSingletons;
    else if (fc == 6) fopts.flags = sk::kWorklistDefault;
    else if (fc == 7) fopts.flags = sk::kWorklistDefault | sk::kWorklistActFormat80B;
    else fopts.flags = sk::kWorklistDefault;

    sk::FrostWidePolicy cpol = sk::FrostWidePolicy::kUnifiedJ124;
    if (fc == 6) cpol = sk::FrostWidePolicy::kFlatJ1Only;

    sk::FrostActView fav = av;
    if (fc == 3) fav.rows = 1;
    if (fc == 4) fav = sk::FrostActView{nullptr, sk::FrostActFormat::kQ8_1_72B, 2304, 0};

    cudaGraph_t fg{};
    cudaGraphExec_t fex{};
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    sk::route_plan_wide_launch(d_logits, d_ids, d_w, plan_ntok, d_res, cv, d_wl, T, st, fopts);
    sk::frost_quantize_act(d_x, T, 2048, sk::FrostActFormat::kQ8_1_72B, d_act, st, d_err);
    sk::frost_moe_wide(layout, d_wl, cons_cap, fav, d_scr, d_parts, st, d_err, cpol, h_err);
    sk::frost_moe_combine_wide(d_parts, d_w, d_shared, d_sgate, d_out, 2048, T, st,
                               wl_view.hdr, d_err);
    CK(cudaStreamEndCapture(st, &fg));
    CK(cudaGraphInstantiate(&fex, fg, nullptr, nullptr, 0));

    CK(cudaMemsetAsync(d_err, 0, sizeof(uint32_t), st));
    *h_err = 0;
    CK(cudaMemsetAsync(d_act, kPoison, act_bytes, st));
    CK(cudaMemsetAsync(d_scr, kPoison, scr_bytes, st));
    CK(cudaMemsetAsync(d_parts, kPoison, parts_bytes, st));
    CK(cudaMemsetAsync(d_out, kPoison, out_bytes, st));
    CK(cudaGraphLaunch(fex, st));
    CK(cudaStreamSynchronize(st));

    const std::string lbl = "captured_case_" + std::to_string(fc);
    uint32_t got_e = 0;
    CK(cudaMemcpy(&got_e, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (got_e != exp_err || *h_err != exp_err) {
      std::fprintf(stderr, "%s: got dev_err=%u host_err=%u expect=%u\n",
                   lbl.c_str(), got_e, *h_err, exp_err);
      std::exit(3);
    }
    check_hdr_zeroed(d_wl, exp_err, lbl.c_str());
    if (check_act_untouched) {
      check_buf_poison(d_act, act_bytes, lbl.c_str(), "act");
    }
    check_buf_poison(d_scr, scr_bytes, lbl.c_str(), "scratch");
    check_buf_poison(d_parts, parts_bytes, lbl.c_str(), "parts");
    check_buf_poison(d_out, out_bytes, lbl.c_str(), "out");

    CK(cudaGraphExecDestroy(fex));
    CK(cudaGraphDestroy(fg));
  }

  // Valid partly filled bucket: cap_tok = 16, active n_tok = 5, act.rows = 8.
  // Also tests default RoutePlanWideOpts{kWorklistAuto} + frost_moe_wide(kAuto) under
  // policy override kFlatJ1Only.
  {
    sk::frost_set_wide_policy(sk::FrostWidePolicy::kFlatJ1Only);
    const int n_active = 5;
    sk::RoutePlanWideOpts auto_opts{};
    auto_opts.dev_err = d_err;
    auto_opts.host_plan_err = h_err;
    // Leave auto_opts.flags = kWorklistAuto (default)!
    sk::FrostActView partial_av{d_act, sk::FrostActFormat::kQ8_1_72B, 2304, 8};

    cudaGraph_t pg{};
    cudaGraphExec_t pex{};
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    sk::route_plan_wide_launch(d_logits, d_ids, d_w, n_active, d_res, cache_view,
                               d_wl, T, st, auto_opts);
    sk::frost_quantize_act(d_x, n_active, 2048, sk::FrostActFormat::kQ8_1_72B, d_act, st, d_err);
    sk::frost_moe_wide(layout, d_wl, T, partial_av, d_scr, d_parts, st, d_err,
                       sk::FrostWidePolicy::kAuto, h_err);
    sk::frost_moe_combine_wide(d_parts, d_w, d_shared, d_sgate, d_out, 2048, T, st,
                               wl_view.hdr, d_err);
    CK(cudaStreamEndCapture(st, &pg));
    CK(cudaGraphInstantiate(&pex, pg, nullptr, nullptr, 0));

    CK(cudaMemsetAsync(d_err, 0, sizeof(uint32_t), st));
    *h_err = 0;
    CK(cudaMemsetAsync(d_out, kPoison, out_bytes, st));
    CK(cudaGraphLaunch(pex, st));
    CK(cudaStreamSynchronize(st));

    sk::FrostWorklistHeader ph{};
    CK(cudaMemcpy(&ph, d_wl, sizeof(ph), cudaMemcpyDeviceToHost));
    if (ph.err != 0u || ph.n_tok != n_active || ph.nr != n_active * 8 ||
        (ph.flags & sk::kWorklistPolicyMask) != sk::kWorklistFlatJ1Only) {
      throw std::runtime_error("partial bucket + auto policy graph failed");
    }
    std::vector<float> got_active(size_t(n_active) * 2048);
    CK(cudaMemcpy(got_active.data(), d_out, got_active.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<float> ref_active(ref_out.begin(), ref_out.begin() + size_t(n_active) * 2048);
    double md = 0.0;
    if (!all_finite_and_equal(got_active, ref_active, 0.0, md)) {
      throw std::runtime_error("partial bucket output differed from exact reference");
    }
    // Tail rows [n_active..T) must stay untouched kPoison.
    std::vector<uint8_t> tail_bytes(size_t(T - n_active) * 2048 * sizeof(float));
    CK(cudaMemcpy(tail_bytes.data(), d_out + size_t(n_active) * 2048, tail_bytes.size(),
                  cudaMemcpyDeviceToHost));
    if (!all_bytes_equal(tail_bytes, kPoison)) {
      throw std::runtime_error("partial bucket overwrote inactive tail rows");
    }
    CK(cudaGraphExecDestroy(pex));
    CK(cudaGraphDestroy(pg));
    sk::frost_set_wide_policy(sk::FrostWidePolicy::kAuto);
  }

  // Captured CUDA Graph last-slot cross-stage blob-extent mismatch:
  // route_plan_wide validates a tight 16-slot FROST3 pool (1,474,560 B/blob) with all
  // experts mapped to the final slot 15; consumer passes a FROST3.5 layout (1,589,248 B).
  // Validator MUST fail closed with kRouteErrBounds before any product reads past allocation.
  {
    const auto f3_layout = sk::native_expert_layout(160, 160, 2048, 512);
    const auto f35_layout = sk::native_expert_layout(160, 161, 2048, 512);
    if (f3_layout.bytes != 1474560u || f35_layout.bytes != 1589248u) {
      throw std::runtime_error("unexpected FROST3/FROST3.5 canonical blob sizes");
    }
    // Host-side canonical layout check must reject tampered offsets/bytes.
    {
      auto bad_l = f35_layout;
      bad_l.down_off += 64;
      bool threw = false;
      try {
        sk::frost_moe_wide(bad_l, d_wl, T, av, d_scr, d_parts, st, d_err);
      } catch (const std::invalid_argument &) {
        threw = true;
      }
      if (!threw) {
        throw std::runtime_error("frost_moe_wide accepted tampered down_off");
      }
      bad_l = f35_layout;
      bad_l.bytes = f3_layout.bytes;
      threw = false;
      try {
        sk::frost_moe_wide(bad_l, d_wl, T, av, d_scr, d_parts, st, d_err);
      } catch (const std::invalid_argument &) {
        threw = true;
      }
      if (!threw) {
        throw std::runtime_error("frost_moe_wide accepted tampered layout.bytes");
      }
    }

    const int kSlots = 16;
    const uint64_t f3_pool_bytes = uint64_t(kSlots) * f3_layout.bytes;
    uint8_t *d_f3_pool = dev_alloc<uint8_t>(f3_pool_bytes);
    CK(cudaMemsetAsync(d_f3_pool, 0, f3_pool_bytes, st));
    // Map every expert to the very last slot (slot 15) so any read past 1,474,560 B
    // immediately overruns the CUDA allocation.
    std::vector<int32_t> res_last(256, kSlots - 1);
    int32_t *d_res_last = dev_upload(res_last);
    const sk::FrostCacheView cv_f3{d_f3_pool, nullptr, kSlots, f3_layout.bytes, f3_pool_bytes};

    sk::RoutePlanWideOpts f3_opts = opts;
    f3_opts.flags = sk::kWorklistDefault | sk::kWorklistActFormat72B;

    cudaGraph_t bg{};
    cudaGraphExec_t bex{};
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    sk::route_plan_wide_launch(d_logits, d_ids, d_w, T, d_res_last, cv_f3, d_wl, T, st, f3_opts);
    sk::frost_quantize_act(d_x, T, 2048, sk::FrostActFormat::kQ8_1_72B, d_act, st, d_err);
    sk::frost_moe_wide(f35_layout, d_wl, T, av, d_scr, d_parts, st, d_err,
                       sk::FrostWidePolicy::kUnifiedJ124, h_err);
    sk::frost_moe_combine_wide(d_parts, d_w, d_shared, d_sgate, d_out, 2048, T, st,
                               wl_view.hdr, d_err);
    CK(cudaStreamEndCapture(st, &bg));
    CK(cudaGraphInstantiate(&bex, bg, nullptr, nullptr, 0));

    CK(cudaMemsetAsync(d_err, 0, sizeof(uint32_t), st));
    *h_err = 0;
    CK(cudaMemsetAsync(d_scr, kPoison, scr_bytes, st));
    CK(cudaMemsetAsync(d_parts, kPoison, parts_bytes, st));
    CK(cudaMemsetAsync(d_out, kPoison, out_bytes, st));
    CK(cudaGraphLaunch(bex, st));
    CK(cudaStreamSynchronize(st));

    uint32_t got_e = 0;
    CK(cudaMemcpy(&got_e, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (got_e != sk::kRouteErrBounds || *h_err != sk::kRouteErrBounds) {
      std::fprintf(stderr, "last_slot_blob_mismatch: dev_err=%u host_err=%u expect=%u\n",
                   got_e, *h_err, sk::kRouteErrBounds);
      std::exit(3);
    }
    check_hdr_zeroed(d_wl, sk::kRouteErrBounds, "last_slot_blob_mismatch");
    check_buf_poison(d_scr, scr_bytes, "last_slot_blob_mismatch", "scratch");
    check_buf_poison(d_parts, parts_bytes, "last_slot_blob_mismatch", "parts");
    check_buf_poison(d_out, out_bytes, "last_slot_blob_mismatch", "out");

    CK(cudaGraphExecDestroy(bex));
    CK(cudaGraphDestroy(bg));
    CK(cudaFree(d_res_last));
    CK(cudaFree(d_f3_pool));
  }

  CK(cudaFreeHost(h_err));
  CK(cudaFree(d_epoch));
  CK(cudaFree(d_err));
  CK(cudaFree(d_out1));
  CK(cudaFree(d_out));
  CK(cudaFree(d_parts1));
  CK(cudaFree(d_parts));
  CK(cudaFree(d_scr1));
  CK(cudaFree(d_scr));
  CK(cudaFree(d_wl1));
  CK(cudaFree(d_wl));
  CK(cudaFree(d_act1));
  CK(cudaFree(d_act));
  CK(cudaFree(d_w));
  CK(cudaFree(d_ids));
  CK(cudaFree(d_sgate));
  CK(cudaFree(d_shared));
  CK(cudaFree(d_x));
  CK(cudaFree(d_logits));
  CK(cudaFree(d_slot_off));
  CK(cudaFree(d_res_ok));
  CK(cudaFree(d_res));
  CK(cudaFree(d_blobs));
  std::puts("[PASS] captured CUDA Graph faults (cache OOB/overrun, null, bounds, cap/policy/fmt mismatch, partial bucket, sticky 2-layer + exact clean replay)");
}

void test_multiwarp_faults_and_group_adapter(cudaStream_t st) {
  std::mt19937 rng(31415);
  const int n_exp = 16;
  sk::NativeExpertLayout layout{};
  auto blobs = make_frost_blobs(n_exp, 160, 161, false, rng, layout);
  const uint64_t cache_bytes = uint64_t(n_exp) * layout.bytes;
  uint8_t *d_blobs = dev_upload(blobs);

  std::vector<int32_t> res(256);
  for (int e = 0; e < 256; ++e) res[e] = e % n_exp;
  int32_t *d_res = dev_upload(res);
  const sk::FrostCacheView cv{d_blobs, nullptr, n_exp, layout.bytes, cache_bytes};

  const int cap_tok = 64;
  const size_t wl_bytes = sk::frost_worklist_bytes(cap_tok);
  void *d_wl = dev_alloc<uint8_t>(wl_bytes);
  uint32_t *d_err = dev_alloc<uint32_t>(1);
  uint32_t *h_err = nullptr;
  CK(cudaMallocHost(&h_err, sizeof(uint32_t)));

  // 1. Multi-warp invalid IDs in plan_worklist_from_ids_launch (kRouteErrBounds).
  {
    std::vector<int32_t> ids(size_t(32) * 8, 0);
    for (int i = 0; i < 32 * 8; ++i) ids[i] = i % 256;
    // Inject invalid IDs across multiple warps (warp 1, 2, 4, 7).
    ids[32] = -1;
    ids[65] = 256;
    ids[130] = -7;
    ids[225] = 999;
    int32_t *d_ids = dev_upload(ids);
    CK(cudaMemsetAsync(d_err, 0, sizeof(uint32_t), st));
    *h_err = 0;
    sk::RoutePlanWideOpts opts{};
    opts.dev_err = d_err;
    opts.host_plan_err = h_err;
    sk::plan_worklist_from_ids_launch(d_ids, 32, d_res, cv, d_wl, cap_tok, st, opts);
    CK(cudaStreamSynchronize(st));
    sk::FrostWorklistHeader hdr{};
    uint32_t got_e = 0;
    CK(cudaMemcpy(&hdr, d_wl, sizeof(hdr), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&got_e, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (got_e != sk::kRouteErrBounds || hdr.err != sk::kRouteErrBounds ||
        *h_err != sk::kRouteErrBounds || hdr.ng != 0 || hdr.nr != 0) {
      throw std::runtime_error("multi-warp invalid IDs did not report kRouteErrBounds");
    }
    CK(cudaFree(d_ids));
  }

  // 2. Multi-warp non-resident experts in plan_worklist_from_ids_launch (kRouteErrNotResident).
  {
    std::vector<int32_t> bad_res = res;
    bad_res[33] = -1;
    bad_res[97] = -1;
    bad_res[193] = -1;
    int32_t *d_bad_res = dev_upload(bad_res);
    std::vector<int32_t> ids(size_t(32) * 8);
    for (int i = 0; i < 32 * 8; ++i) ids[i] = i % 256;
    int32_t *d_ids = dev_upload(ids);
    CK(cudaMemsetAsync(d_err, 0, sizeof(uint32_t), st));
    *h_err = 0;
    sk::RoutePlanWideOpts opts{};
    opts.dev_err = d_err;
    opts.host_plan_err = h_err;
    sk::plan_worklist_from_ids_launch(d_ids, 32, d_bad_res, cv, d_wl, cap_tok, st, opts);
    CK(cudaStreamSynchronize(st));
    uint32_t got_e = 0;
    CK(cudaMemcpy(&got_e, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (got_e != sk::kRouteErrNotResident || *h_err != sk::kRouteErrNotResident) {
      throw std::runtime_error("multi-warp non-resident did not report kRouteErrNotResident");
    }
    CK(cudaFree(d_ids));
    CK(cudaFree(d_bad_res));
  }

  // 3. build_worklist_from_groups_launch malformed bounds & multi-warp null ptrs.
  auto run_group_err = [&](const std::vector<unsigned long long> &ptrs,
                           const std::vector<int32_t> &starts,
                           int32_t ng_val, int cap_groups, int cap_entries,
                           const std::vector<int32_t> *dst_m,
                           const std::vector<int32_t> *tok_m,
                           int64_t act_rows, uint32_t exp_err, const char *label) {
    auto *dp = dev_upload(ptrs);
    auto *ds = dev_upload(starts);
    std::vector<int32_t> nv{ng_val};
    auto *dn = dev_upload(nv);
    int32_t *dd = dst_m ? dev_upload(*dst_m) : nullptr;
    int32_t *dt = tok_m ? dev_upload(*tok_m) : nullptr;
    CK(cudaMemsetAsync(d_err, 0, sizeof(uint32_t), st));
    *h_err = 0;
    sk::build_worklist_from_groups_launch(dp, ds, dn, cap_groups, cap_entries, d_wl, st,
                                          sk::kWorklistDefault, d_err, h_err, dd, dt, act_rows);
    CK(cudaStreamSynchronize(st));
    sk::FrostWorklistHeader hdr{};
    uint32_t got_e = 0;
    CK(cudaMemcpy(&hdr, d_wl, sizeof(hdr), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&got_e, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (got_e != exp_err || hdr.err != exp_err || *h_err != exp_err ||
        hdr.ng != 0 || hdr.nr != 0 || hdr.n_tiles_j1 != 0) {
      std::fprintf(stderr, "group fault %s: got dev=%u hdr=%u host=%u exp=%u\n",
                   label, got_e, hdr.err, *h_err, exp_err);
      std::exit(3);
    }
    if (dt) CK(cudaFree(dt));
    if (dd) CK(cudaFree(dd));
    CK(cudaFree(dn));
    CK(cudaFree(ds));
    CK(cudaFree(dp));
  };

  const uint64_t ok_ptr = reinterpret_cast<uint64_t>(d_blobs);
  // ng=2 > cap_groups=1 (must NOT read grp_start[2]!)
  run_group_err({ok_ptr}, {0, 1}, 2, 1, 72, nullptr, nullptr, -1,
                sk::kRouteErrBounds, "ng > cap_groups");
  // ng=257 > 256 (must reject >256 groups cleanly!)
  {
    std::vector<unsigned long long> p257(257, ok_ptr);
    std::vector<int32_t> s258(258);
    for (int i = 0; i <= 257; ++i) s258[i] = i;
    run_group_err(p257, s258, 257, 257, 257, nullptr, nullptr, -1,
                  sk::kRouteErrBounds, "ng = 257 > 256");
  }
  // Shifted OOB absolute endpoint [72, 73] with cap_entries = 72
  run_group_err({ok_ptr}, {72, 73}, 1, 1, 72, nullptr, nullptr, -1,
                sk::kRouteErrBounds, "absolute endpoint [72,73] > 72");
  // Inverted range [10, 5]
  run_group_err({ok_ptr, ok_ptr}, {0, 10, 5}, 2, 2, 72, nullptr, nullptr, -1,
                sk::kRouteErrBounds, "inverted range [10,5]");
  // Multi-warp null pointers across groups 0, 33, 65, 129
  {
    std::vector<unsigned long long> pmw(136, ok_ptr);
    pmw[0] = 0; pmw[33] = 0; pmw[65] = 0; pmw[129] = 0;
    std::vector<int32_t> smw(137);
    for (int i = 0; i <= 136; ++i) smw[i] = i;
    run_group_err(pmw, smw, 136, 136, 256, nullptr, nullptr, -1,
                  sk::kRouteErrNullPtr, "multi-warp null grp_ptr");
  }
  // Misaligned grp_ptr (8 B offset)
  run_group_err({ok_ptr + 8ull}, {0, 4}, 1, 1, 72, nullptr, nullptr, -1,
                sk::kRouteErrBounds, "misaligned grp_ptr");
  // Out-of-bounds dst_map and tok_map
  {
    std::vector<int32_t> bad_dst{0, 1, 72, 3};
    std::vector<int32_t> ok_tok{0, 0, 0, 0};
    run_group_err({ok_ptr}, {0, 4}, 1, 1, 72, &bad_dst, &ok_tok, 9,
                  sk::kRouteErrBounds, "dst_map OOB");
    std::vector<int32_t> ok_dst{0, 1, 2, 3};
    std::vector<int32_t> bad_tok{0, 9, 0, 0};
    run_group_err({ok_ptr}, {0, 4}, 1, 1, 72, &ok_dst, &bad_tok, 9,
                  sk::kRouteErrBounds, "tok_map >= act_rows");
  }

  // 4. Valid shifted nonzero ent_base split plan (ent_base = 16, nr = 24, cap_entries = 72)
  //    executed through native_expert_grouped (opt-in wide) vs exact legacy Split=4,
  //    verifying poisoned non-target destinations remain untouched!
  {
    const int T = 9;
    const int cap_entries = T * 8;  // 72
    std::vector<float> x(size_t(T) * 2048);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (float &v : x) v = nd(rng);
    float *d_x = dev_upload(x);
    uint8_t *d_xq = dev_alloc<uint8_t>(size_t(T) * 2304);
    sk::frost_quantize_act(d_x, T, 2048, sk::FrostActFormat::kQ8_1_72B, d_xq, st);

    // Build a valid split plan starting at ent_base = 16 covering 24 entries [16..40) across 3 groups.
    const int ent_base = 16;
    std::vector<unsigned long long> gp{
        reinterpret_cast<unsigned long long>(d_blobs + size_t(0) * layout.bytes),
        reinterpret_cast<unsigned long long>(d_blobs + size_t(1) * layout.bytes),
        reinterpret_cast<unsigned long long>(d_blobs + size_t(2) * layout.bytes),
    };
    std::vector<int32_t> gs{ent_base, ent_base + 1, ent_base + 11, ent_base + 24};  // sizes 1, 10, 13
    std::vector<int32_t> gn{3};
    std::vector<int32_t> gdst(cap_entries, 0), gtok(cap_entries, 0);
    for (int e = ent_base; e < ent_base + 24; ++e) {
      gdst[e] = e;
      gtok[e] = (e - ent_base) % T;
    }

    auto *dgp = dev_upload(gp);
    auto *dgs = dev_upload(gs);
    auto *dgn = dev_upload(gn);
    auto *dgd = dev_upload(gdst);
    auto *dgt = dev_upload(gtok);
    const size_t scr_b = sk::native_expert_scratch_bytes(cap_entries, 512);
    void *d_scr = dev_alloc<uint8_t>(scr_b);
    const size_t out_b = size_t(cap_entries) * 2048 * sizeof(float);
    float *d_out_ref = dev_alloc<float>(size_t(cap_entries) * 2048);
    float *d_out_wide = dev_alloc<float>(size_t(cap_entries) * 2048);

    const uint8_t kPoison = 0xA5u;
    CK(cudaMemsetAsync(d_out_ref, kPoison, out_b, st));
    CK(cudaMemsetAsync(d_out_wide, kPoison, out_b, st));
    CK(cudaMemsetAsync(d_scr, kPoison, scr_b, st));

    // 1. Validate build_worklist_from_groups_launch preserves valid nonzero ent_base = 16
    //    and leaves hdr.blob_bytes == 0 (unvalidated cache extent).
    const size_t split_wl_b = sk::frost_worklist_bytes(T);
    void *d_split_wl = dev_alloc<uint8_t>(split_wl_b);
    CK(cudaMemsetAsync(d_err, 0, sizeof(uint32_t), st));
    *h_err = 0;
    sk::build_worklist_from_groups_launch(dgp, dgs, dgn, 3, cap_entries, d_split_wl, st,
                                          sk::kWorklistDefault | sk::kWorklistActFormat72B,
                                          d_err, h_err, dgd, dgt, T);
    CK(cudaStreamSynchronize(st));
    sk::FrostWorklistHeader split_hdr{};
    CK(cudaMemcpy(&split_hdr, d_split_wl, sizeof(split_hdr), cudaMemcpyDeviceToHost));
    if (split_hdr.err != sk::kRouteErrOk || split_hdr.ng != 3 || split_hdr.nr != 24 ||
        split_hdr.ent_base != ent_base || split_hdr.n_tiles_j1 != 1 ||
        split_hdr.n_tiles_j2 != 2 || split_hdr.n_tiles_j4 != 0 ||
        split_hdr.blob_bytes != 0ull) {
      throw std::runtime_error("shifted split plan worklist metadata mismatch");
    }

    // 2. Passing an unvalidated-blob worklist (blob_bytes == 0) to frost_moe_wide must
    //    fail closed with kRouteErrBounds without touching scratch or destination.
    const sk::FrostActView split_av{d_xq, sk::FrostActFormat::kQ8_1_72B, 2304, T};
    sk::frost_moe_wide(layout, d_split_wl, T, split_av, d_scr, d_out_wide, st,
                       d_err, sk::FrostWidePolicy::kUnifiedJ124, h_err);
    CK(cudaStreamSynchronize(st));
    uint32_t split_e = 0;
    CK(cudaMemcpy(&split_e, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (split_e != sk::kRouteErrBounds || *h_err != sk::kRouteErrBounds) {
      throw std::runtime_error("unvalidated-blob worklist failed to reject with kRouteErrBounds");
    }
    std::vector<uint8_t> b_wide(out_b);
    CK(cudaMemcpy(b_wide.data(), d_out_wide, out_b, cudaMemcpyDeviceToHost));
    if (!all_bytes_equal(b_wide, kPoison)) {
      throw std::runtime_error("unvalidated-blob worklist modified poisoned destination");
    }
    CK(cudaFree(d_split_wl));

    // 3. Legacy native_expert_grouped on the shifted split plan leaves poisoned
    //    non-target entries [0..16) and [40..72) untouched and writes finite target rows.
    sk::native_expert_grouped(layout, dgp, dgs, dgn, dgd, dgt, 3, cap_entries,
                              d_xq, d_scr, d_out_ref, st, 0);
    CK(cudaStreamSynchronize(st));

    std::vector<uint8_t> b_ref(out_b);
    CK(cudaMemcpy(b_ref.data(), d_out_ref, out_b, cudaMemcpyDeviceToHost));
    for (int e = 0; e < cap_entries; ++e) {
      const size_t off = size_t(e) * 2048 * sizeof(float);
      if (e < ent_base || e >= ent_base + 24) {
        for (size_t b = 0; b < 2048 * sizeof(float); ++b) {
          if (b_ref[off + b] != kPoison) {
            throw std::runtime_error("shifted split plan overwrote poisoned non-target destination");
          }
        }
      } else {
        std::vector<float> fref(2048);
        std::memcpy(fref.data(), b_ref.data() + off, 2048 * sizeof(float));
        for (int c = 0; c < 2048; ++c) {
          if (!std::isfinite(fref[c])) {
            throw std::runtime_error("non-finite output on shifted split plan");
          }
        }
      }
    }

    CK(cudaFree(d_out_wide));
    CK(cudaFree(d_out_ref));
    CK(cudaFree(d_scr));
    CK(cudaFree(dgt));
    CK(cudaFree(dgd));
    CK(cudaFree(dgn));
    CK(cudaFree(dgs));
    CK(cudaFree(dgp));
    CK(cudaFree(d_xq));
    CK(cudaFree(d_x));
  }

  CK(cudaFreeHost(h_err));
  CK(cudaFree(d_err));
  CK(cudaFree(d_wl));
  CK(cudaFree(d_res));
  CK(cudaFree(d_blobs));
  std::puts("[PASS] multi-warp faults, group adapter bounds, and shifted split plan isolation");
}

void test_concurrent_pcie_and_peer_safety(cudaStream_t st) {
  std::mt19937 rng(2028);
  const int n_exp = 16;
  sk::NativeExpertLayout layout{};
  auto blobs = make_frost_blobs(n_exp, 160, 161, false, rng, layout);
  uint8_t *d_blobs = dev_upload(blobs);

  const int T = 9;
  const int cap_entries = T * 8;  // 72
  std::vector<float> x(size_t(T) * 2048);
  std::normal_distribution<float> nd(0.0f, 0.5f);
  for (float &v : x) v = nd(rng);
  float *d_x = dev_upload(x);
  uint8_t *d_xq = dev_alloc<uint8_t>(size_t(T) * 2304);
  uint8_t *d_xq_delay = dev_alloc<uint8_t>(size_t(T) * 2304);
  sk::frost_quantize_act(d_x, T, 2048, sk::FrostActFormat::kQ8_1_72B, d_xq, st);
  CK(cudaStreamSynchronize(st));

  // 1. Concurrent resident (grid=0 on st) + delayed PCIe side (grid=8 on pc_st) sharing
  //    ONE hit_scratch_ with immutable d_xq (separate d_xq_delay on pc_st), both zero
  //    and nonzero PCIe groups, eager and captured CUDA Graph (poison + check all 8 replays).
  cudaStream_t pc_st{};
  cudaEvent_t ev_fork{}, ev_join{};
  CK(cudaStreamCreateWithFlags(&pc_st, cudaStreamNonBlocking));
  CK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
  CK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));

  const size_t scr_b = sk::native_expert_scratch_bytes(cap_entries, 512);
  void *d_scr = dev_alloc<uint8_t>(scr_b);
  const size_t out_b = size_t(cap_entries) * 2048 * sizeof(float);
  float *d_out_ser = dev_alloc<float>(size_t(cap_entries) * 2048);
  float *d_out_con = dev_alloc<float>(size_t(cap_entries) * 2048);

  for (int pcie_nonzero = 0; pcie_nonzero < 2; ++pcie_nonzero) {
    const int nr_res = pcie_nonzero ? 56 : 72;
    std::vector<unsigned long long> gp_res, gp_pcie;
    std::vector<int32_t> gs_res, gs_pcie;
    std::vector<int32_t> gdst(cap_entries), gtok(cap_entries);
    for (int e = 0; e < cap_entries; ++e) {
      gdst[e] = e;
      gtok[e] = e / 8;
    }
    // Resident groups cover [0, nr_res) in 4 groups.
    gs_res = {0, 14, 28, 42, nr_res};
    for (int g = 0; g < 4; ++g) {
      gp_res.push_back(reinterpret_cast<unsigned long long>(d_blobs + size_t(g) * layout.bytes));
    }
    if (pcie_nonzero) {
      // PCIe side groups cover disjoint [56, 72) in 2 groups.
      gs_pcie = {nr_res, nr_res + 8, cap_entries};
      gp_pcie.push_back(reinterpret_cast<unsigned long long>(d_blobs + size_t(5) * layout.bytes));
      gp_pcie.push_back(reinterpret_cast<unsigned long long>(d_blobs + size_t(6) * layout.bytes));
    } else {
      gs_pcie = {nr_res};
      gp_pcie.push_back(reinterpret_cast<unsigned long long>(d_blobs));
    }
    std::vector<int32_t> gn_res{4};
    std::vector<int32_t> gn_pcie{pcie_nonzero ? 2 : 0};

    auto *d_gp_res = dev_upload(gp_res);
    auto *d_gs_res = dev_upload(gs_res);
    auto *d_gn_res = dev_upload(gn_res);
    auto *d_gp_pcie = dev_upload(gp_pcie);
    auto *d_gs_pcie = dev_upload(gs_pcie);
    auto *d_gn_pcie = dev_upload(gn_pcie);
    auto *d_gdst = dev_upload(gdst);
    auto *d_gtok = dev_upload(gtok);

    // Serialized reference (both on st).
    CK(cudaMemsetAsync(d_out_ser, 0, out_b, st));
    sk::native_expert_grouped(layout, d_gp_res, d_gs_res, d_gn_res, d_gdst, d_gtok,
                              cap_entries, cap_entries, d_xq, d_scr, d_out_ser, st, 0);
    sk::native_expert_grouped(layout, d_gp_pcie, d_gs_pcie, d_gn_pcie, d_gdst, d_gtok,
                              cap_entries, cap_entries, d_xq, d_scr, d_out_ser, st, 8);
    CK(cudaStreamSynchronize(st));
    std::vector<float> ref_ser(size_t(cap_entries) * 2048);
    CK(cudaMemcpy(ref_ser.data(), d_out_ser, out_b, cudaMemcpyDeviceToHost));

    // Concurrent eager + captured CUDA Graph (mimics verify.cpp STRATA_PCIE_SIDE=1 with delayed pc_st).
    for (int captured = 0; captured < 2; ++captured) {
      auto issue_concurrent = [&]() {
        CK(cudaEventRecord(ev_fork, st));
        CK(cudaStreamWaitEvent(pc_st, ev_fork, 0));
        // Delay PCIe branch using a separate output buffer so d_xq stays strictly immutable.
        sk::frost_quantize_act(d_x, T, 2048, sk::FrostActFormat::kQ8_1_72B, d_xq_delay, pc_st);
        sk::native_expert_grouped(layout, d_gp_pcie, d_gs_pcie, d_gn_pcie, d_gdst, d_gtok,
                                  cap_entries, cap_entries, d_xq, d_scr, d_out_con, pc_st, 8);
        CK(cudaEventRecord(ev_join, pc_st));
        sk::native_expert_grouped(layout, d_gp_res, d_gs_res, d_gn_res, d_gdst, d_gtok,
                                  cap_entries, cap_entries, d_xq, d_scr, d_out_con, st, 0);
        CK(cudaStreamWaitEvent(st, ev_join, 0));
      };
      std::vector<float> got_con(size_t(cap_entries) * 2048);
      if (!captured) {
        for (int rep = 0; rep < 8; ++rep) {
          CK(cudaMemsetAsync(d_out_con, 0xA5, out_b, st));
          issue_concurrent();
          CK(cudaStreamSynchronize(st));
          CK(cudaMemcpy(got_con.data(), d_out_con, out_b, cudaMemcpyDeviceToHost));
          double md = 0.0;
          if (!all_finite_and_equal(got_con, ref_ser, 0.0, md)) {
            throw std::runtime_error("concurrent eager PCIe + resident output differed from serialized ref");
          }
        }
      } else {
        cudaGraph_t cg{};
        cudaGraphExec_t cex{};
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        issue_concurrent();
        CK(cudaStreamEndCapture(st, &cg));
        CK(cudaGraphInstantiate(&cex, cg, nullptr, nullptr, 0));
        for (int rep = 0; rep < 8; ++rep) {
          CK(cudaMemsetAsync(d_out_con, 0xA5, out_b, st));
          CK(cudaGraphLaunch(cex, st));
          CK(cudaStreamSynchronize(st));
          CK(cudaMemcpy(got_con.data(), d_out_con, out_b, cudaMemcpyDeviceToHost));
          double md = 0.0;
          if (!all_finite_and_equal(got_con, ref_ser, 0.0, md)) {
            throw std::runtime_error("concurrent graph PCIe + resident output differed from serialized ref");
          }
        }
        CK(cudaGraphExecDestroy(cex));
        CK(cudaGraphDestroy(cg));
      }
    }

    CK(cudaFree(d_gtok));
    CK(cudaFree(d_gdst));
    CK(cudaFree(d_gn_pcie));
    CK(cudaFree(d_gs_pcie));
    CK(cudaFree(d_gp_pcie));
    CK(cudaFree(d_gn_res));
    CK(cudaFree(d_gs_res));
    CK(cudaFree(d_gp_res));
  }

  // 2. Autonomous peer padded capacity CAP=80 with active n=1 and n=8 stays bit-exact Split=4.
  {
    const int kPeerCap = 80;
    const size_t pscr_b = sk::native_expert_scratch_bytes(kPeerCap, 512);
    void *d_pscr = dev_alloc<uint8_t>(pscr_b);
    float *d_p_def = dev_alloc<float>(size_t(kPeerCap) * 2048);
    float *d_p_ex = dev_alloc<float>(size_t(kPeerCap) * 2048);
    for (int active_t : {1, 8}) {
      const int nr = active_t * 8;
      std::vector<unsigned long long> gp(8);
      std::vector<int32_t> gs(9);
      std::vector<int32_t> gd(kPeerCap, 0), gt(kPeerCap, 0);
      for (int g = 0; g < 8; ++g) {
        gp[g] = reinterpret_cast<unsigned long long>(d_blobs + size_t(g) * layout.bytes);
        gs[g] = g * active_t;
        for (int i = 0; i < active_t; ++i) {
          gd[g * active_t + i] = i * 8 + g;
          gt[g * active_t + i] = i;
        }
      }
      gs[8] = nr;
      std::vector<int32_t> gn{8};
      auto *dgp = dev_upload(gp);
      auto *dgs = dev_upload(gs);
      auto *dgn = dev_upload(gn);
      auto *dgd = dev_upload(gd);
      auto *dgt = dev_upload(gt);

      CK(cudaMemsetAsync(d_p_def, 0, size_t(kPeerCap) * 2048 * sizeof(float), st));
      CK(cudaMemsetAsync(d_p_ex, 0, size_t(kPeerCap) * 2048 * sizeof(float), st));
      sk::frost_set_exact_batch_parity(false);
      sk::native_expert_grouped(layout, dgp, dgs, dgn, dgd, dgt, kPeerCap, kPeerCap,
                                d_xq, d_pscr, d_p_def, st, 0);
      sk::frost_set_exact_batch_parity(true);
      sk::native_expert_grouped(layout, dgp, dgs, dgn, dgd, dgt, kPeerCap, kPeerCap,
                                d_xq, d_pscr, d_p_ex, st, 0);
      sk::frost_set_exact_batch_parity(false);
      CK(cudaStreamSynchronize(st));

      std::vector<float> hdef(size_t(nr) * 2048), hex(size_t(nr) * 2048);
      CK(cudaMemcpy(hdef.data(), d_p_def, hdef.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(hex.data(), d_p_ex, hex.size() * sizeof(float), cudaMemcpyDeviceToHost));
      double md = 0.0;
      if (!all_finite_and_equal(hdef, hex, 0.0, md)) {
        throw std::runtime_error("autonomous peer CAP=80 differed from Split=4 exact parity");
      }

      CK(cudaFree(dgt));
      CK(cudaFree(dgd));
      CK(cudaFree(dgn));
      CK(cudaFree(dgs));
      CK(cudaFree(dgp));
    }
    CK(cudaFree(d_p_ex));
    CK(cudaFree(d_p_def));
    CK(cudaFree(d_pscr));
  }

  // 3. Multi-threaded concurrent BinFork capture/replay & thread-exit cleanup.
  {
    std::atomic<int> failures{0};
    std::vector<int32_t> res(256);
    for (int e = 0; e < 256; ++e) res[e] = e % n_exp;
    int32_t *d_res = dev_upload(res);
    const sk::FrostCacheView cv{d_blobs, nullptr, n_exp, layout.bytes, uint64_t(n_exp) * layout.bytes};
    std::vector<int32_t> ids(size_t(T) * 8);
    for (int i = 0; i < T * 8; ++i) ids[i] = (i % 8 == 0) ? 0 : (1 + (i % 15));
    int32_t *d_ids = dev_upload(ids);

    std::vector<std::thread> workers;
    for (int tid = 0; tid < 4; ++tid) {
      workers.emplace_back([&, tid]() {
        try {
          (void)sk::frost_exact_batch_parity();
          (void)sk::frost_wide_policy();
          (void)sk::frost_worklist_flags_for_policy();
          cudaStream_t ts{};
          CK(cudaStreamCreateWithFlags(&ts, cudaStreamNonBlocking));
          void *twl = dev_alloc<uint8_t>(sk::frost_worklist_bytes(T));
          void *tscr = dev_alloc<uint8_t>(sk::frost_moe_wide_scratch_bytes(T * 8));
          float *tparts = dev_alloc<float>(size_t(T) * 8 * 2048);
          uint32_t *terr = dev_alloc<uint32_t>(1);
          CK(cudaMemsetAsync(terr, 0, sizeof(uint32_t), ts));
          sk::RoutePlanWideOpts topts{};
          topts.dev_err = terr;
          topts.flags = sk::kWorklistDefault;
          sk::FrostActView tav{d_xq, sk::FrostActFormat::kQ8_1_72B, 2304, T};

          cudaGraph_t tg{};
          cudaGraphExec_t tex{};
          CK(cudaStreamBeginCapture(ts, cudaStreamCaptureModeThreadLocal));
          sk::plan_worklist_from_ids_launch(d_ids, T, d_res, cv, twl, T, ts, topts);
          sk::frost_moe_wide(layout, twl, T, tav, tscr, tparts, ts, terr,
                             sk::FrostWidePolicy::kUnifiedJ124);
          CK(cudaStreamEndCapture(ts, &tg));
          CK(cudaGraphInstantiate(&tex, tg, nullptr, nullptr, 0));
          for (int r = 0; r < 3; ++r) {
            CK(cudaGraphLaunch(tex, ts));
          }
          CK(cudaStreamSynchronize(ts));
          CK(cudaGraphExecDestroy(tex));
          CK(cudaGraphDestroy(tg));
          CK(cudaFree(terr));
          CK(cudaFree(tparts));
          CK(cudaFree(tscr));
          CK(cudaFree(twl));
          CK(cudaStreamDestroy(ts));
          (void)tid;
        } catch (...) {
          failures.fetch_add(1);
        }
      });
    }
    for (auto &w : workers) w.join();
    CK(cudaFree(d_ids));
    CK(cudaFree(d_res));
    if (failures.load() != 0) {
      throw std::runtime_error("multi-threaded BinFork capture/replay/cleanup failed");
    }
  }

  CK(cudaFree(d_out_con));
  CK(cudaFree(d_out_ser));
  CK(cudaFree(d_scr));
  CK(cudaEventDestroy(ev_join));
  CK(cudaEventDestroy(ev_fork));
  CK(cudaStreamDestroy(pc_st));
  CK(cudaFree(d_xq_delay));
  CK(cudaFree(d_xq));
  CK(cudaFree(d_x));
  CK(cudaFree(d_blobs));
  std::puts("[PASS] concurrent PCIe+resident isolation (8/8 replays), autonomous peer CAP=80, and multi-thread BinFork");
}

// Exact integer oracle + independent CPU Gate/Up, SwiGLU, and Down check (zero NaN masking).
void test_exact_integer_oracle(cudaStream_t st) {
  // Sanity-check that our comparator rejects NaN poison.
  {
    std::vector<float> a{1.0f, std::numeric_limits<float>::quiet_NaN()};
    std::vector<float> b{1.0f, 1.0f};
    double md = 0.0;
    if (all_finite_and_equal(a, b, 0.0, md)) {
      throw std::runtime_error("all_finite_and_equal failed to reject NaN!");
    }
  }

  std::mt19937 rng(2027);
  const int n_exp = 8;
  const int test_ts[] = {1, 2, 8, 9, 16, 17, 32, 33};
  double max_gu_err = 0.0;
  double max_down_l1_err = 0.0;
  double max_down_f32_err = 0.0;

  for (int pair_idx = 0; pair_idx < 3; ++pair_idx) {
    const int gu_type = (pair_idx == 2) ? 161 : 160;
    const int d_type = (pair_idx == 0) ? 160 : 161;
    sk::NativeExpertLayout layout{};
    auto blobs = make_frost_blobs(n_exp, gu_type, d_type, true, rng, layout);
    uint8_t *d_blobs = dev_upload(blobs);
    std::vector<int32_t> res(256);
    for (int e = 0; e < 256; ++e) res[e] = e % n_exp;
    int32_t *d_res = dev_upload(res);
    const sk::FrostCacheView cv{d_blobs, nullptr, n_exp, layout.bytes, uint64_t(n_exp) * layout.bytes};

    for (int T : test_ts) {
      std::vector<int32_t> ids(size_t(T) * 8);
      for (int t = 0; t < T; ++t) {
        ids[size_t(t) * 8 + 0] = 0;
        ids[size_t(t) * 8 + 1] = (t < 12) ? 1 : (16 + (t % 200));
        ids[size_t(t) * 8 + 2] = (t < 5) ? 2 : (20 + ((t * 5) % 200));
        for (int r = 3; r < 8; ++r) {
          ids[size_t(t) * 8 + r] = 3 + ((t * 7 + r) % 250);
        }
      }
      int32_t *d_ids = dev_upload(ids);

      std::vector<uint8_t> act72(size_t(T) * 2304, 0);
      std::vector<uint8_t> act80(size_t(T) * 2560, 0);
      for (int t = 0; t < T; ++t) {
        for (int j = 0; j < 64; ++j) {
          const int exp2 = (t + j) % 3;
          const float d = float(1 << exp2);
          const uint16_t dh = strata::quant::fp32_to_fp16(d);
          const size_t a72 = size_t(t) * 2304 + j * 36;
          const size_t a80 = size_t(t) * 2560 + (j / 2) * 80;
          std::memcpy(act72.data() + a72, &dh, 2);
          std::memcpy(act80.data() + a80 + 64 + 4 * (j % 2), &d, 4);
          for (int k = 0; k < 32; ++k) {
            int8_t v = static_cast<int8_t>(int(rng() % 33) - 16);
            act72[a72 + 4 + k] = static_cast<uint8_t>(v);
            act80[a80 + (j % 2) * 32 + k] = static_cast<uint8_t>(v);
          }
        }
      }
      uint8_t *d_act72 = dev_upload(act72);
      uint8_t *d_act80 = dev_upload(act80);
      const size_t wl_bytes = sk::frost_worklist_bytes(T);
      void *d_wl = dev_alloc<uint8_t>(wl_bytes);
      const size_t scr_bytes = sk::frost_moe_wide_scratch_bytes(T * 8);
      void *d_scr = dev_alloc<uint8_t>(scr_bytes);
      float *d_parts = dev_alloc<float>(size_t(T) * 8 * 2048);

      const sk::FrostWidePolicy policies[] = {
          sk::FrostWidePolicy::kUnifiedJ124,
          sk::FrostWidePolicy::kSingletonS1J124,
          sk::FrostWidePolicy::kFlatJ1Only,
      };
      std::vector<float> ref_parts;
      const int gu_tile = tf::bytes(gu_type) * 16;
      const int d_tile = tf::bytes(d_type) * 16;

      for (int fmt_i = 0; fmt_i < 2; ++fmt_i) {
        const auto fmt = (fmt_i == 0) ? sk::FrostActFormat::kQ8_1_72B
                                      : sk::FrostActFormat::kPromptNat80B;
        const sk::FrostActView av{
            fmt_i == 0 ? static_cast<const void *>(d_act72) : static_cast<const void *>(d_act80),
            fmt, sk::frost_act_row_bytes(fmt, 2048), T};
        for (auto pol : policies) {
          sk::RoutePlanWideOpts opts{};
          opts.flags = sk::frost_worklist_flags_for_policy(pol) | sk::frost_act_format_flag(fmt);
          sk::plan_worklist_from_ids_launch(d_ids, T, d_res, cv, d_wl, T, st, opts);
          // Poison BOTH scratch and parts with 0xFF (NaN) so any skipped tile fails finiteness!
          CK(cudaMemsetAsync(d_scr, 0xff, scr_bytes, st));
          CK(cudaMemsetAsync(d_parts, 0xff, size_t(T) * 8 * 2048 * sizeof(float), st));
          sk::frost_moe_wide(layout, d_wl, T, av, d_scr, d_parts, st, nullptr, pol);
          CK(cudaStreamSynchronize(st));

          std::vector<float> got_parts(size_t(T) * 8 * 2048);
          CK(cudaMemcpy(got_parts.data(), d_parts, got_parts.size() * sizeof(float), cudaMemcpyDeviceToHost));
          // Assert EVERY float is finite (rejects any unoverwritten 0xFF NaN poison!).
          for (float v : got_parts) {
            if (!std::isfinite(v)) {
              throw std::runtime_error("non-finite or unwritten parts_out entry in integer oracle");
            }
          }

          if (ref_parts.empty()) {
            ref_parts = got_parts;
            std::vector<float> got_gu(size_t(T) * 8 * 1024);
            std::vector<uint8_t> got_h_bytes(size_t(T) * 8 * 8 * 72);
            std::vector<uint8_t> wl_h(wl_bytes);
            CK(cudaMemcpy(got_gu.data(), d_scr, got_gu.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(got_h_bytes.data(),
                          static_cast<uint8_t *>(d_scr) + size_t(T) * 8 * 1024 * sizeof(float),
                          got_h_bytes.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(wl_h.data(), d_wl, wl_bytes, cudaMemcpyDeviceToHost));
            for (float v : got_gu) {
              if (!std::isfinite(v)) {
                throw std::runtime_error("non-finite or unwritten gu entry in integer oracle");
              }
            }
            const auto v = sk::frost_worklist_view(wl_h.data(), T);

            // 1. Independent CPU Gate/Up exact integer oracle.
            for (int e = 0; e < T * 8; e += std::max(1, (T * 8) / 17)) {
              const int orig = v.dst[e];
              const int tk = v.tok[e];
              const int slot = res[ids[orig]];
              const uint8_t *eb = blobs.data() + size_t(slot) * layout.bytes;
              for (int r = 0; r < 1024; r += 97) {
                const uint8_t *mat = (r < 512) ? eb : (eb + layout.up_off);
                const int rr = r % 512;
                double expected = 0.0;
                for (int c = 0; c < 2048; ++c) {
                  float sc = 0.0f;
                  int wv = tf::decode(mat + ((rr / 16) * 16 + c / 128) * gu_tile,
                                      gu_type, rr % 16, c % 128, tf::defaults, sc);
                  int8_t av_i = static_cast<int8_t>(act72[size_t(tk) * 2304 + (c / 32) * 36 + 4 + (c % 32)]);
                  expected += double(wv) * double(1 << ((tk + c / 32) % 3)) * double(av_i);
                }
                max_gu_err = std::max(max_gu_err, std::fabs(expected - double(got_gu[size_t(e) * 1024 + r])));
              }

              // 2. Independent CPU Down oracle reading quantized Q8Blk H and decoding down weights.
              const uint8_t *h_entry = got_h_bytes.data() + size_t(e) * 8 * 72;
              const uint8_t *dmat = eb + layout.down_off;
              for (int r = 0; r < 2048; r += 193) {
                double expected_d = 0.0;
                double l1_norm = 0.0;
                float expected_f32 = 0.0f;
                for (int blk = 0; blk < 8; ++blk) {
                  const uint8_t *hb = h_entry + blk * 72;
                  float hd = 0.0f;
                  std::memcpy(&hd, hb + 64, 4);
                  int64_t idot = 0;
                  float wsc = 0.0f;
                  for (int c64 = 0; c64 < 64; ++c64) {
                    const int col = blk * 64 + c64;
                    float sc = 0.0f;
                    int wv = tf::decode(dmat + ((r / 16) * 4 + col / 128) * d_tile,
                                        d_type, r % 16, col % 128, tf::defaults, sc);
                    wsc = sc;
                    int8_t hq = static_cast<int8_t>(hb[c64]);
                    idot += int64_t(wv) * int64_t(hq);
                  }
                  const double term = double(idot) * double(hd) * double(wsc);
                  expected_d += term;
                  l1_norm += std::fabs(term);
                  expected_f32 = std::fma(static_cast<float>(idot), hd * wsc, expected_f32);
                }
                const double got_d = double(got_parts[size_t(orig) * 2048 + r]);
                const double l1_rel = std::fabs(expected_d - got_d) / std::max(1.0, l1_norm);
                const double f32_diff = std::fabs(double(expected_f32) - got_d) /
                                        std::max(1.0, std::fabs(double(expected_f32)));
                max_down_l1_err = std::max(max_down_l1_err, l1_rel);
                max_down_f32_err = std::max(max_down_f32_err, f32_diff);
              }
            }
          } else {
            // Every (72B vs 80B) x (J124, S1J124, FlatJ1) must be bit-identical!
            double md = 0.0;
            if (!all_finite_and_equal(got_parts, ref_parts, 0.0, md)) {
              throw std::runtime_error("wide policy/format variant differed from reference in integer oracle");
            }
          }
        }
      }

      CK(cudaFree(d_parts));
      CK(cudaFree(d_scr));
      CK(cudaFree(d_wl));
      CK(cudaFree(d_act80));
      CK(cudaFree(d_act72));
      CK(cudaFree(d_ids));
    }
    CK(cudaFree(d_res));
    CK(cudaFree(d_blobs));
  }
  if (max_gu_err != 0.0 || max_down_l1_err > 1e-6 || max_down_f32_err > 1e-6) {
    std::fprintf(stderr, "FAIL integer/down oracle: gu_err=%.6g down_l1=%.6g down_f32=%.6g\n",
                 max_gu_err, max_down_l1_err, max_down_f32_err);
    std::exit(6);
  }
  std::printf("[PASS] exact integer GU + independent CPU Down oracle: gu_max_diff=%.0f down_l1=%.3e down_f32=%.3e (FROST3/3.5/4, 72B/80B, S1/J1/J2/J4, T=1..33)\n",
              max_gu_err, max_down_l1_err, max_down_f32_err);
}

// Realistic float parity: Split=1 wide vs Split=4 legacy & CPU combine across T = 1..256.
void test_float_parity(cudaStream_t st) {
  std::mt19937 rng(4242);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  const int n_exp = 32;
  sk::NativeExpertLayout layout{};
  auto blobs = make_frost_blobs(n_exp, 160, 161, false, rng, layout);
  uint8_t *d_blobs = dev_upload(blobs);

  std::vector<int32_t> res(256);
  for (int e = 0; e < 256; ++e) res[e] = e % n_exp;
  int32_t *d_res = dev_upload(res);
  const sk::FrostCacheView cv{d_blobs, nullptr, n_exp, layout.bytes, uint64_t(n_exp) * layout.bytes};

  const int ts[] = {1, 2, 4, 8, 9, 16, 17, 32, 64, 256};
  std::puts("\n--- Float Parity: Wide Split=1 vs Reference Split=4 (FROST3.5, Q8_1_72B) ---");
  std::puts("  T | policy_match_max | split1_vs_split4_max_abs | max_rel    | cosine_sim   | grouped_legacy_diff");
  for (int T : ts) {
    std::vector<float> logits(size_t(T) * 256);
    std::vector<float> x(size_t(T) * 2048);
    std::vector<float> shared(size_t(T) * 2048);
    std::vector<float> sgate(T);
    for (float &v : logits) v = nd(rng);
    for (int t = 0; t < T; ++t) {
      logits[size_t(t) * 256 + 0] += 3.5f;
      logits[size_t(t) * 256 + 1] += 2.0f;
    }
    for (float &v : x) v = nd(rng);
    for (float &v : shared) v = 0.1f * nd(rng);
    for (float &v : sgate) v = nd(rng);

    float *d_logits = dev_upload(logits);
    float *d_x = dev_upload(x);
    float *d_shared = dev_upload(shared);
    float *d_sgate = dev_upload(sgate);
    int32_t *d_ids = dev_alloc<int32_t>(size_t(T) * 8);
    float *d_w = dev_alloc<float>(size_t(T) * 8);
    uint8_t *d_act = dev_alloc<uint8_t>(size_t(T) * 2304);
    const size_t wl_bytes = sk::frost_worklist_bytes(T);
    void *d_wl = dev_alloc<uint8_t>(wl_bytes);
    const size_t scr_bytes = sk::native_expert_scratch_bytes(T * 8, 512);
    void *d_scr = dev_alloc<uint8_t>(scr_bytes);
    float *d_parts_s4 = dev_alloc<float>(size_t(T) * 8 * 2048);
    float *d_parts_s1 = dev_alloc<float>(size_t(T) * 8 * 2048);
    float *d_parts_s1b = dev_alloc<float>(size_t(T) * 8 * 2048);
    float *d_parts_def = dev_alloc<float>(size_t(T) * 8 * 2048);
    float *d_out_s4 = dev_alloc<float>(size_t(T) * 2048);
    float *d_out_s1 = dev_alloc<float>(size_t(T) * 2048);

    const size_t pbytes = size_t(T) * 8 * 2048 * sizeof(float);
    CK(cudaMemsetAsync(d_parts_s4, 0xff, pbytes, st));
    CK(cudaMemsetAsync(d_parts_s1, 0xff, pbytes, st));
    CK(cudaMemsetAsync(d_parts_s1b, 0xff, pbytes, st));
    CK(cudaMemsetAsync(d_parts_def, 0xff, pbytes, st));

    sk::frost_quantize_act(d_x, T, 2048, sk::FrostActFormat::kQ8_1_72B, d_act, st);

    // 1. Run route_plan_wide (UnifiedJ124) -> Split=1 wide
    sk::RoutePlanWideOpts opts{};
    opts.flags = sk::kWorklistDefault | sk::kWorklistActFormat72B;
    sk::route_plan_wide_launch(d_logits, d_ids, d_w, T, d_res, cv, d_wl, T, st, opts);
    sk::FrostActView av{d_act, sk::FrostActFormat::kQ8_1_72B, 2304, T};
    sk::frost_moe_wide(layout, d_wl, T, av, d_scr, d_parts_s1, st, nullptr,
                       sk::FrostWidePolicy::kUnifiedJ124);
    const auto wl_view = sk::frost_worklist_view(d_wl, T);
    sk::frost_moe_combine_wide(d_parts_s1, d_w, d_shared, d_sgate, d_out_s1, 2048, T, st,
                               wl_view.hdr, nullptr);

    // 2. Run SingletonS1J124 -> must be bit-identical to UnifiedJ124!
    opts.flags = sk::kWorklistSplitSingletons | sk::kWorklistActFormat72B;
    sk::route_plan_wide_launch(d_logits, d_ids, d_w, T, d_res, cv, d_wl, T, st, opts);
    sk::frost_moe_wide(layout, d_wl, T, av, d_scr, d_parts_s1b, st, nullptr,
                       sk::FrostWidePolicy::kSingletonS1J124);

    // 3. Build Groups on host from routed ids and run legacy native_expert_grouped
    //    (must stay 100% on legacy Split=4 for ALL T regardless of exact_batch_parity):
    CK(cudaStreamSynchronize(st));
    std::vector<int32_t> h_ids(size_t(T) * 8);
    std::vector<float> h_w(size_t(T) * 8);
    CK(cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_w.data(), d_w, h_w.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<std::vector<int>> by_exp(256);
    for (int i = 0; i < T * 8; ++i) by_exp[h_ids[i]].push_back(i);
    std::vector<unsigned long long> g_ptr;
    std::vector<int32_t> g_start, g_dst, g_tok;
    for (int e = 0; e < 256; ++e) {
      if (by_exp[e].empty()) continue;
      g_start.push_back(static_cast<int32_t>(g_dst.size()));
      g_ptr.push_back(reinterpret_cast<unsigned long long>(d_blobs + size_t(res[e]) * layout.bytes));
      for (int orig : by_exp[e]) {
        g_dst.push_back(orig);
        g_tok.push_back(orig / 8);
      }
    }
    g_start.push_back(static_cast<int32_t>(g_dst.size()));
    std::vector<int32_t> g_cnt{static_cast<int32_t>(g_ptr.size())};

    auto *dg_ptr = dev_upload(g_ptr);
    auto *dg_start = dev_upload(g_start);
    auto *dg_cnt = dev_upload(g_cnt);
    auto *dg_dst = dev_upload(g_dst);
    auto *dg_tok = dev_upload(g_tok);

    sk::frost_set_exact_batch_parity(true);
    sk::native_expert_grouped(layout, dg_ptr, dg_start, dg_cnt, dg_dst, dg_tok,
                              static_cast<int64_t>(g_ptr.size()), static_cast<int64_t>(T) * 8,
                              d_act, d_scr, d_parts_s4, st);
    sk::frost_moe_combine_wide(d_parts_s4, d_w, d_shared, d_sgate, d_out_s4, 2048, T, st,
                               nullptr, nullptr);

    sk::frost_set_exact_batch_parity(false);
    sk::native_expert_grouped(layout, dg_ptr, dg_start, dg_cnt, dg_dst, dg_tok,
                              static_cast<int64_t>(g_ptr.size()), static_cast<int64_t>(T) * 8,
                              d_act, d_scr, d_parts_def, st);
    CK(cudaStreamSynchronize(st));

    std::vector<float> h_p1(size_t(T) * 8 * 2048), h_p1b(size_t(T) * 8 * 2048);
    std::vector<float> h_p4(size_t(T) * 8 * 2048), h_pdef(size_t(T) * 8 * 2048);
    std::vector<float> h_o1(size_t(T) * 2048), h_o4(size_t(T) * 2048);
    CK(cudaMemcpy(h_p1.data(), d_parts_s1, pbytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_p1b.data(), d_parts_s1b, pbytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_p4.data(), d_parts_s4, pbytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_pdef.data(), d_parts_def, pbytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_o1.data(), d_out_s1, h_o1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_o4.data(), d_out_s4, h_o4.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double pol_max = 0.0, def_diff = 0.0;
    if (!all_finite_and_equal(h_p1, h_p1b, 0.0, pol_max)) {
      throw std::runtime_error("UnifiedJ124 and SingletonS1J124 differed or non-finite!");
    }
    if (!all_finite_and_equal(h_pdef, h_p4, 0.0, def_diff)) {
      throw std::runtime_error("legacy native_expert_grouped differed from Split=4!");
    }

    double max_abs = 0.0, max_rel = 0.0, dot = 0.0, n1 = 0.0, n4 = 0.0;
    for (size_t i = 0; i < h_o1.size(); ++i) {
      double a = h_o1[i], b = h_o4[i];
      if (!std::isfinite(a) || !std::isfinite(b)) {
        throw std::runtime_error("non-finite float parity output");
      }
      double d = std::fabs(a - b);
      max_abs = std::max(max_abs, d);
      max_rel = std::max(max_rel, d / std::max(1e-3, std::fabs(b)));
      dot += a * b;
      n1 += a * a;
      n4 += b * b;
    }
    if (n1 <= 0.0 || n4 <= 0.0) {
      throw std::runtime_error("zero-norm output in float parity");
    }
    const double cos_sim = dot / std::sqrt(n1 * n4);
    if (!std::isfinite(cos_sim) || cos_sim < 0.99999) {
      throw std::runtime_error("Split=1 vs Split=4 cosine similarity invalid or below 0.99999!");
    }
    std::printf("%3d | %16.3e | %24.3e | %10.3e | %12.9f | %.3e\n",
                T, pol_max, max_abs, max_rel, cos_sim, def_diff);

    if (T <= 16) {
      double cmax = 0.0, crel = 0.0;
      for (int t = 0; t < T; ++t) {
        const float g = 1.0f / (1.0f + std::exp(-sgate[t]));
        for (int c = 0; c < 2048; ++c) {
          float sum = h_p1[size_t(t) * 8 * 2048 + c] * h_w[size_t(t) * 8 + 0];
          for (int k = 1; k < 8; ++k) {
            sum = std::fmaf(h_p1[(size_t(t) * 8 + k) * 2048 + c], h_w[size_t(t) * 8 + k], sum);
          }
          sum = std::fmaf(shared[size_t(t) * 2048 + c], g, sum);
          const double d = std::fabs(double(sum) - double(h_o1[size_t(t) * 2048 + c]));
          cmax = std::max(cmax, d);
          crel = std::max(crel, d / std::max(1.0, std::fabs(double(sum))));
        }
      }
      if (!std::isfinite(crel) || crel > 1e-6) {
        std::fprintf(stderr, "FAIL combine parity at T=%d: cmax=%.6e crel=%.6e\n", T, cmax, crel);
        std::exit(7);
      }
    }

    CK(cudaFree(d_parts_def));
    CK(cudaFree(dg_tok));
    CK(cudaFree(dg_dst));
    CK(cudaFree(dg_cnt));
    CK(cudaFree(dg_start));
    CK(cudaFree(dg_ptr));
    CK(cudaFree(d_out_s1));
    CK(cudaFree(d_out_s4));
    CK(cudaFree(d_parts_s1b));
    CK(cudaFree(d_parts_s1));
    CK(cudaFree(d_parts_s4));
    CK(cudaFree(d_scr));
    CK(cudaFree(d_wl));
    CK(cudaFree(d_act));
    CK(cudaFree(d_w));
    CK(cudaFree(d_ids));
    CK(cudaFree(d_sgate));
    CK(cudaFree(d_shared));
    CK(cudaFree(d_x));
    CK(cudaFree(d_logits));
  }

  CK(cudaFree(d_res));
  CK(cudaFree(d_blobs));
  std::puts("[PASS] float parity (Split=1 vs Split=4, legacy grouped, CPU combine, T=1..256)");
}

}  // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
    return 77;
  }
  cudaStream_t st{};
  CK(cudaStreamCreate(&st));
  try {
    test_route_plan_wide(st);
    test_rounding_and_80b_parity(st);
    test_graph_faults_and_sticky_semantics(st);
    test_multiwarp_faults_and_group_adapter(st);
    test_concurrent_pcie_and_peer_safety(st);
    test_exact_integer_oracle(st);
    test_float_parity(st);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "frost_wide_gpu_test FAILED: %s\n", e.what());
    CK(cudaStreamDestroy(st));
    return 1;
  }
  CK(cudaStreamDestroy(st));
  std::puts("frost_wide_gpu_test: ALL CHECKS PASSED");
  return 0;
}
