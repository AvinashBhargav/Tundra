// SPDX-License-Identifier: MIT
#include "strata/kernels/frost_moe_wide.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "frost_wide.cuh"
namespace tundra::frost {
const void* decode_codebook() {
  prepare();
  void* p = nullptr;
  check(cudaGetSymbolAddress(&p, bank));
  return p;
}
} // namespace tundra::frost
namespace strata::kernels {
namespace frost = tundra::frost;
decltype(native_expert_supported) stock_native_expert_supported;
decltype(native_expert_layout) stock_native_expert_layout;
decltype(native_expert_grouped) stock_native_expert_grouped;
decltype(iq_row_bytes) stock_iq_row_bytes;

bool native_expert_supported(int g, int d, int64_t n, int64_t k) noexcept {
  if (!frost::known(g) && !frost::known(d))
    return stock_native_expert_supported(g, d, n, k);
  return frost::local_pair(g, d, n, k);
}
size_t iq_row_bytes(int t, int64_t n) noexcept {
  if (!frost::known(t))
    return stock_iq_row_bytes(t, n);
  return n > 0 && n % 128 == 0 ? size_t(n / 128) * frost::bytes(t) : 0;
}
NativeExpertLayout native_expert_layout(int g, int d, int64_t n, int64_t k) {
  if (!frost::known(g) && !frost::known(d))
    return stock_native_expert_layout(g, d, n, k);
  if (!frost::local_pair(g, d, n, k))
    throw std::invalid_argument("Invalid FROST expert pair");
  // The layout API has no stream to query. Staging is safe even if the
  // first layout request is inside capture on a nonblocking stream.
  frost::prepare();
  NativeExpertLayout l{};
  l.gu_type = g;
  l.d_type = d;
  l.n_embd = n;
  l.n_ff = k;
  l.gu_row = iq_row_bytes(g, n);
  l.d_row = iq_row_bytes(d, k);
  l.up_off = k * l.gu_row;
  l.down_off = 2 * l.up_off;
  l.bytes = l.down_off + n * l.d_row;
  return l;
}
void native_expert_grouped(const NativeExpertLayout &l,
                           const unsigned long long *ptr, const int *start,
                           const int *count, const int *dst, const int *tok,
                           int64_t groups, int64_t entries, const void *x,
                           void *scratch, float *out, void *stream,
                           int64_t grid) {
  if (!frost::known(l.gu_type)) {
    stock_native_expert_grouped(l, ptr, start, count, dst, tok, groups, entries,
                                x, scratch, out, stream, grid);
    return;
  }
  if (groups <= 0 || entries <= 0)
    return;
  frost::prepare();
  frost::Groups route{ptr, start, count, dst, tok};
  auto s = static_cast<cudaStream_t>(stream);
  auto *gu = static_cast<float *>(scratch);
  auto *h = reinterpret_cast<frost::Q8Blk *>(gu + (2 * l.n_ff) * entries);
  // Keep the K reduction order identical for one-token decode and every
  // speculative verification window. A different partial-sum order here
  // changes the next activation codes near a rounding boundary.
  frost::with_width(l.n_ff, [&]<int F>() {
  auto launch = [&]<bool Single>() {
    frost::dispatch<false, false, 4, 1, Single, F>(l.gu_type, route, groups, 1, x, gu,
                                            0, s);
    // Every compacted row can be quantized independently. Spread the
    // four warps across SMs and avoid serial loops over repeated experts.
    if constexpr (F == 256)
      frost::swiglu<F, true><<<dim3(F / 64, entries), 32, 0, s>>>(route, gu, h, 2 * F);
    else
      frost::swiglu<F><<<dim3(1, groups), F / 2, 0, s>>>(route, gu, h, 2 * F);
    frost::check(cudaGetLastError());
    frost::dispatch<true, false, 1, 1, Single, F>(l.d_type, route, groups, 1, h, out,
                                           l.down_off, s);
  };
  // One token routes to eight experts. A group with repeated entries
  // remains valid, since the single-column kernel loops over its rows.
  if (entries <= 8)
    launch.template operator()<true>();
  else
    launch.template operator()<false>();
  });
}

void frost_set_exact_batch_parity(bool on) noexcept {
  frost::set_exact_batch_parity(on);
}

bool frost_exact_batch_parity() noexcept {
  return frost::exact_batch_parity();
}

size_t frost_moe_wide_scratch_bytes(int64_t cap_entries) noexcept {
  if (cap_entries <= 0)
    return 0;
  const size_t gu_bytes = static_cast<size_t>(cap_entries) * 1024u * sizeof(float);
  const size_t h_bytes = static_cast<size_t>(cap_entries) * 8u * sizeof(frost::Q8Blk);
  return frost_align16(gu_bytes) + frost_align16(h_bytes);
}

void frost_quantize_act(const float *x, int64_t n_rows, int64_t n_cols,
                        FrostActFormat fmt, void *out, void *stream,
                        const uint32_t *dev_err) {
  if (!frost_act_format_valid(fmt))
    throw std::invalid_argument("frost_quantize_act: unsupported FrostActFormat");
  if (n_rows < 0 || n_cols <= 0 || (n_cols % 64) != 0)
    throw std::invalid_argument("frost_quantize_act: valid n_rows >= 0 and n_cols % 64 == 0 required");
  if (n_rows == 0)
    return;
  if (x == nullptr || out == nullptr)
    throw std::invalid_argument("frost_quantize_act: non-null x and out required");
  const uintptr_t out_addr = reinterpret_cast<uintptr_t>(out);
  const uintptr_t x_addr = reinterpret_cast<uintptr_t>(x);
  if ((x_addr & 3u) != 0u)
    throw std::invalid_argument("frost_quantize_act: 4-byte aligned input x required");
  const uintptr_t out_align_mask =
      (fmt == FrostActFormat::kPromptNat80B) ? uintptr_t(15u) : uintptr_t(3u);
  if ((out_addr & out_align_mask) != 0u)
    throw std::invalid_argument("frost_quantize_act: misaligned output buffer for format");
  auto s = static_cast<cudaStream_t>(stream);
  auto *dst = static_cast<frost::Byte *>(out);
  if (fmt == FrostActFormat::kQ8_1_72B) {
    const int64_t n_blk32 = n_rows * (n_cols / 32);
    const unsigned blocks = static_cast<unsigned>(
        std::max<int64_t>(1, std::min<int64_t>((n_blk32 + 7) / 8, 1024)));
    frost::quantize_act_wide_kernel<FrostActFormat::kQ8_1_72B><<<blocks, 256, 0, s>>>(
        x, n_rows, n_cols, dst, dev_err);
  } else {
    const int64_t n_blk64 = n_rows * (n_cols / 64);
    const unsigned blocks = static_cast<unsigned>(
        std::max<int64_t>(1, std::min<int64_t>((n_blk64 + 7) / 8, 1024)));
    frost::quantize_act_wide_kernel<FrostActFormat::kPromptNat80B><<<blocks, 256, 0, s>>>(
        x, n_rows, n_cols, dst, dev_err);
  }
  frost::check(cudaGetLastError());
}

void frost_moe_wide(const NativeExpertLayout &layout,
                    void *worklist_buf, int cap_tok,
                    const FrostActView &act,
                    void *scratch, float *parts_out,
                    void *stream,
                    uint32_t *dev_err,
                    FrostWidePolicy policy,
                    uint32_t *host_plan_err) {
  if (cap_tok <= 0 || cap_tok > kRoutePlanWideMaxTok)
    throw std::invalid_argument("frost_moe_wide: cap_tok must be in [1, 512]");
  uint64_t required_blob_bytes = 0ull;
  if (!frost::frost_layout_canonical(layout, required_blob_bytes))
    throw std::invalid_argument("frost_moe_wide: non-canonical or unsupported FROST layout");
  if (worklist_buf == nullptr || scratch == nullptr || parts_out == nullptr)
    throw std::invalid_argument("frost_moe_wide: null buffer");
  if (((reinterpret_cast<uintptr_t>(worklist_buf) |
        reinterpret_cast<uintptr_t>(scratch) |
        reinterpret_cast<uintptr_t>(parts_out)) & 15u) != 0u)
    throw std::invalid_argument("frost_moe_wide: 16-byte alignment required for worklist, scratch, and parts_out");
  if (!frost_act_view_valid(act, layout.n_embd))
    throw std::invalid_argument("frost_moe_wide: invalid activation view, format, alignment, or stride");
  frost::prepare();
  auto s = static_cast<cudaStream_t>(stream);
  const int64_t cap_entries = static_cast<int64_t>(cap_tok) * kRoutePlanWideTopK;
  const FrostWorklistView wl = frost_worklist_view(worklist_buf, cap_tok);
  if (act.format == FrostActFormat::kPromptNat80B) {
    frost::dispatch_wide_bins_typed<FrostActFormat::kPromptNat80B>(
        layout, required_blob_bytes, wl, wl.tok, wl.dst, act.data, act.rows, scratch, parts_out,
        cap_entries, dev_err, host_plan_err, policy, s);
  } else if (act.format == FrostActFormat::kQ8_1_72B) {
    frost::dispatch_wide_bins_typed<FrostActFormat::kQ8_1_72B>(
        layout, required_blob_bytes, wl, wl.tok, wl.dst, act.data, act.rows, scratch, parts_out,
        cap_entries, dev_err, host_plan_err, policy, s);
  } else {
    throw std::invalid_argument("frost_moe_wide: unsupported FrostActFormat");
  }
}

void frost_moe_combine_wide(const float *parts, const float *weights,
                            const float *shared, const float *shared_gate,
                            float *output, int64_t n_embd, int n_tok_cap,
                            void *stream,
                            const FrostWorklistHeader *hdr,
                            const uint32_t *dev_err) {
  if (n_tok_cap <= 0)
    return;
  if (parts == nullptr || weights == nullptr || output == nullptr ||
      n_embd <= 0 || (n_embd & 3) != 0)
    throw std::invalid_argument("frost_moe_combine_wide: invalid buffers or n_embd");
  if (shared_gate != nullptr && shared == nullptr)
    throw std::invalid_argument("frost_moe_combine_wide: gated combine requires shared");
  if (((reinterpret_cast<uintptr_t>(parts) |
        reinterpret_cast<uintptr_t>(shared) |
        reinterpret_cast<uintptr_t>(output)) & 15u) != 0u)
    throw std::invalid_argument("frost_moe_combine_wide: 16-byte alignment required");
  auto s = static_cast<cudaStream_t>(stream);
  const int64_t n4 = n_embd >> 2;
  const dim3 grid(static_cast<unsigned>((n4 + 127) / 128),
                  static_cast<unsigned>(n_tok_cap), 1u);
  if (shared_gate != nullptr) {
    frost::frost_moe_combine_wide_kernel<true><<<grid, 128, 0, s>>>(
        reinterpret_cast<const float4 *>(parts), weights,
        reinterpret_cast<const float4 *>(shared), shared_gate,
        reinterpret_cast<float4 *>(output), n4, n_tok_cap, hdr, dev_err);
  } else {
    frost::frost_moe_combine_wide_kernel<false><<<grid, 128, 0, s>>>(
        reinterpret_cast<const float4 *>(parts), weights,
        reinterpret_cast<const float4 *>(shared), nullptr,
        reinterpret_cast<float4 *>(output), n4, n_tok_cap, hdr, dev_err);
  }
  frost::check(cudaGetLastError());
}
} // namespace strata::kernels
