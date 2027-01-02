// include/strata/kernels/kv_q8.hpp - plan v0.3 P7: 8-bit KV storage for the QSA layers.
//
// The FP16 KV pools cost 2 x 12,288 bytes per token over the 12 QSA layers; with the FP32 pooled indexer keys the
// engine allocates 29 KB per token, 7.65 GB at 262K (bench/results/2026-09-23-p7-int-audit), which cannot fit
// 12 GB. This stores K and V as int8 codes with one FP16 scale per 64 values (per cell, per KV head):
//     scale = fp16(max|x| / 127),  code = clamp(rint(x / scale), -127, 127),  x' = fp16(code * scale)
// Per layer and token: 2 KV heads x 256 values x (K, V) = 1,024 values -> 1,024 B of codes + 32 B of scales,
// instead of 2,048 B in FP16. Over the 12 QSA layers: 12,672 B/token instead of 24,576 (3.3 GB at 262K, not 6.4).
//
// Only STORAGE changes: `kv_gather_q8_step` dequantizes the selected cells into the same FP16 scratch the
// attention kernels already read, so `qsa_attend` and the native attention adapter are untouched. Layout mirrors
// the FP16 pools: codes `[page][kv_head][page_size][head_dim]`, scales `[page][kv_head][page_size][head_dim/64]`.
#pragma once

#include "strata/kernels/batch_step_desc.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"

#include <cstdint>
#include <type_traits>

namespace strata::kernels {

// Each group owns a distinct slot; rows are contiguous in the shared input.
inline constexpr int kKvAppendMaxGroups = 16;
struct KvAppendQ8Groups {
    struct Group {
        int8_t* k_q;
        int8_t* v_q;
        uint16_t* k_scale;
        uint16_t* v_scale;
        const int32_t* page_table;
        KvHostPools host;
        int first;
        int ntok;
    } group[kKvAppendMaxGroups]{};
    int ng = 0;
};
// Leave room for every other kernel argument under the 4 KiB CUDA parameter limit.
static_assert(sizeof(KvAppendQ8Groups) + 128 < 4096);
void kv_append_q8_groups(const KvAppendQ8Groups& groups, const int32_t* step, int step_stride,
                         const float* kcur, const float* vcur, int cur_stride, int n_tok,
                         const QsaShapes& shapes, void* stream);

inline constexpr int KV_Q8_GROUP = 64;

/// Bytes per cell (one token, one layer): K and V codes plus their scales.
inline uint64_t kv_q8_bytes_per_cell(const QsaShapes& s) {
    return (uint64_t) s.n_head_kv * s.head_dim * 2 + (uint64_t) s.n_head_kv * (s.head_dim / KV_Q8_GROUP) * 2 * 2;
}

/// Append the cell at step[kStepPos] (graph-capturable: position and page come from device memory). With a host
/// copy (KV streaming, `kv_stream.hpp`) the cell is written there too, and to VRAM only if its block is resident.
/// S26 STRATA_LFUSE: n_tok kv_append_q8_step calls (token j: step + j * step_stride, kcur / vcur + j * cur_stride)
/// in one launch, bitwise the same stores (the tokens' cells are distinct).
void kv_append_q8_steps(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table,
                        const int32_t* step, int step_stride, const float* kcur, const float* vcur, int cur_stride,
                        int n_tok, const QsaShapes& s, void* stream, const KvHostPools* host);
void kv_append_q8_step(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table,
                       const int32_t* step, const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                       const KvHostPools* host = nullptr);

/// Gather step[kStepWidth] cells named by `ids` into FP16 scratch `[id][kv_head][head_dim]`; the grid is sized by
/// `max_ids` (capacity), the kernel reads the real count from `step`.
void kv_gather_q8_step(const int8_t* k_q, const int8_t* v_q, const uint16_t* k_scale, const uint16_t* v_scale,
                       const int32_t* page_table, const int32_t* ids, const int32_t* step, int64_t max_ids,
                       const QsaShapes& s, uint16_t* k_scratch, uint16_t* v_scratch, void* stream);

struct QsaAttnPools;  // qsa_decode_attn.hpp

/// Single-launch indirect INT8/FP8 KV append across `n_tokens` slots (token `t` reads `pools_d[t]`).
/// Bit-identical to `n_tokens` calls to `kv_append_q8_step` (VRAM-only, no host spill).
void kv_append_q8_indirect(const QsaAttnPools* pools_d, const int32_t* steps, int step_stride,
                           const float* kcur, const float* vcur, int cur_stride, int n_tokens,
                           const QsaShapes& s, void* stream);

// Wide device-array KV append descriptor supporting M <= 512 mixed rows,
// both P=4 and P=16 page sizes, optional host-backed streaming, and
// CUDA-Graph-safe bounds + sticky dev_err validation.
inline constexpr int kKvAppendWideMaxDescs = kBatchWideMaxRows;

// Finite representable FP16-scale contract for checked wide KV append:
// every active K/V input must be finite and have scale = |x| / qmax below FP16 overflow
// (max finite FP16 scale is 65504.0f -> 8,319,008.0f for INT8, 29,345,792.0f for FP8).
inline constexpr float kKvQ8MaxFiniteScaleF16 = 65504.0f;
inline constexpr float kKvQ8MaxFiniteInputI8  = 65504.0f * 127.0f;

enum KvAppendDescFlags : uint32_t {
    kKvAppendFlagNone          = 0u,
    kKvAppendFlagValid         = 1u << 0,  // Active row (0 = padded bucket row, skip cleanly)
    kKvAppendFlagUseStepPtr    = 1u << 1,  // Read logical pos from step_dev[kStepPos]
    kKvAppendFlagRequireDevice = 1u << 2,  // Require resident VRAM device page (reject host-only/loading/unmapped)
    kKvAppendFlagWriteHost     = 1u << 3,  // Mirror to host backing when has_backing(page, lp)
    kKvAppendFlagAllowSkip     = 1u << 4,  // Explicit opt-in: allow skipping unmapped/non-resident cells with no backing
};

struct alignas(16) KvAppendDesc {
    int8_t* k_q = nullptr;
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;
    uint16_t* v_scale = nullptr;
    const int32_t* page_table = nullptr;
    const int32_t* step_dev = nullptr;
    int8_t* host_k_q = nullptr;
    int8_t* host_v_q = nullptr;
    uint16_t* host_k_scale = nullptr;
    uint16_t* host_v_scale = nullptr;
    int32_t pos = 0;
    int32_t cur_row = 0;
    int32_t page_table_len = 0;
    int32_t num_phys_pages = 0;
    int32_t host_num_pages = 0;
    uint32_t flags = kKvAppendFlagValid;
    uint64_t reserved = 0ull;
};
static_assert(sizeof(KvAppendDesc) == 112);
static_assert(alignof(KvAppendDesc) == 16);
static_assert(std::is_trivially_copyable_v<KvAppendDesc>);
static_assert(std::is_standard_layout_v<KvAppendDesc>);

/// Checked wide device-array INT8/FP8 KV append over `d_descs[0..num_descs-1]` (1 <= num_descs <= 512).
/// Bit-identical quantization and stores to `kv_append_q8_step` / `kv_append_q8_groups` on finite representable
/// inputs across P=4 and P=16.
/// Requires a non-null device status word `dev_err` (fails closed without launching writers if null).
/// A stream-ordered single-CTA preflight validator enforces write eligibility, exclusive single-writer physical
/// destination ownership (including enabled host mirrors), and finite FP16-representable inputs before any
/// consumer CTA writes. Returns false on invalid host arguments or CUDA launch failure.
bool kv_append_q8_wide(const KvAppendDesc* d_descs, int num_descs,
                       const float* kcur, const float* vcur, int cur_stride, int max_cur_rows,
                       const QsaShapes& s, void* stream,
                       uint32_t* dev_err, uint32_t* host_err = nullptr);

/// Fixed-VA 6-domain indirect INT8/FP8 KV append driven by `PagedKvLayerDesc` and `BatchStepDesc`.
/// Supports bucketed decode/verify graphs (t_bucket in {1, 2, 4, 8, 16, 32}) with zero recapture on slot changes.
/// Requires non-null `d_step->dev_err` (fails closed on null). Preflight enforces disjoint run-span ownership,
/// strictly ordered logical positions per run, resident VRAM write eligibility, exclusive physical cell ownership,
/// and finite FP16-representable inputs before any store. Returns false on invalid host arguments or launch error.
bool kv_append_q8_step_desc(const PagedKvLayerDesc& layer, const BatchStepDesc* d_step, int t_bucket,
                            const float* kcur, const float* vcur, int cur_stride, int max_cur_rows,
                            void* stream);

}  // namespace strata::kernels
