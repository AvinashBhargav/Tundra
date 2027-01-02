// SPDX-License-Identifier: MIT
// Fixed-VA 6-domain indirect step descriptor ABI for bucketed CUDA Graphs
// and wide device-array batched kernels (T <= 32 decode/verify, M <= 512 mixed).
#pragma once

#include "strata/memory/paged_kv.hpp"

#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_BSD_HD __host__ __device__
#else
#define STRATA_BSD_HD
#endif

namespace strata::kernels {

// Descriptor ABI version and capacity constants.
inline constexpr uint32_t kBatchStepDescAbiVersion = 1u;
inline constexpr int kBatchStepMaxRuns             = 32;
inline constexpr int kBatchStepMaxRows             = 32;
inline constexpr int kBatchWideMaxRows             = 512;
inline constexpr size_t kBatchStepMaxH2dBytes      = 16384u;
inline constexpr uint64_t kBatchMaxByteExtent      = 0x7fffffffffffffffULL;

// Default Qwen4-35B-A3B interleaved GDN state geometry (floats).
// Layout per GDN layer: recurrent state S [128, 32, 128] = 524,288 floats,
// followed by conv history [3, 8192] = 24,576 floats at offset 524,288.
inline constexpr uint64_t kGdnQ4LiteConvOffFloats  = 524288ull;
inline constexpr uint64_t kGdnQ4LiteLayerFloats    = 548864ull;
inline constexpr int32_t  kGdnQ4LiteLayers         = 30;
inline constexpr uint64_t kGdnQ4LiteSlotFloats     =
    static_cast<uint64_t>(kGdnQ4LiteLayers) * kGdnQ4LiteLayerFloats;

// Step-scoped sticky device error codes.
// Codes 0..4 intentionally match RoutePlanErr so a single VRAM dev_err word
// can be shared across routing, MoE, KV append, attention, and GDN commit.
enum BatchStepErr : uint32_t {
    kBatchErrOk          = 0u,
    kBatchErrNotResident = 1u,
    kBatchErrNullPtr     = 2u,
    kBatchErrBounds      = 3u,
    kBatchErrEpoch       = 4u,
    kBatchErrUnmapped    = 5u,
    kBatchErrInvalidArg  = 6u,
};

// Graph-bucketing helpers for decode/verify steps (T_bucket in {1, 2, 4, 8, 16, 32}).
STRATA_BSD_HD inline constexpr bool batch_is_valid_bucket(int t_bucket) noexcept {
    return t_bucket == 1 || t_bucket == 2 || t_bucket == 4 ||
           t_bucket == 8 || t_bucket == 16 || t_bucket == 32;
}

STRATA_BSD_HD inline constexpr int batch_bucket_for_rows(int n_rows) noexcept {
    if (n_rows <= 0 || n_rows > kBatchStepMaxRows) return 0;
    if (n_rows <= 1) return 1;
    if (n_rows <= 2) return 2;
    if (n_rows <= 4) return 4;
    if (n_rows <= 8) return 8;
    if (n_rows <= 16) return 16;
    return 32;
}

// Overflow-safe multiply-add check: returns true iff a * b + c <= limit.
STRATA_BSD_HD inline constexpr bool batch_mul_add_le(uint64_t a, uint64_t b, uint64_t c,
                                                     uint64_t limit) noexcept {
    if (c > limit) return false;
    const uint64_t rem = limit - c;
    if (a == 0ull || b == 0ull) return true;
    return a <= rem / b;
}

// ============================================================================
// Domain 1: Fixed-VA interleaved GdnStatePool descriptor
// ============================================================================
enum GdnPoolFlags : uint32_t {
    kGdnPoolFlagFp32 = 0u,
    kGdnPoolFlagBf16 = 1u << 0,
};

struct alignas(16) GdnPoolDesc {
    float* base                  = nullptr;  // Fixed-VA base of contiguous GdnStatePool
    uint64_t slot_stride_floats  = 0ull;     // Floats per slot (>= n_gdn_layers * layer_stride_floats)
    uint64_t layer_stride_floats = 0ull;     // Floats per GDN layer (548,864 for Qwen4-35B-A3B)
    uint64_t conv_offset_floats  = 0ull;     // Offset of conv history inside layer (524,288)
    int32_t max_slots            = 0;        // Allocated slot count (> 0)
    int32_t n_gdn_layers         = 0;        // GDN layers per slot (> 0)
    int32_t conv_channels        = 0;        // Conv channels per layer (8,192 for Qwen4-35B-A3B)
    int32_t h_k                  = 0;        // Key heads (16)
    int32_t h_v                  = 0;        // Value heads (32 or 48)
    uint32_t flags               = kGdnPoolFlagFp32;
    uint64_t total_floats        = 0ull;     // Total allocated floats at base (>= max_slots * slot_stride_floats)

    STRATA_BSD_HD inline bool valid(int32_t state_size = 128) const noexcept {
        if (flags != kGdnPoolFlagFp32) return false;
        if (base == nullptr || max_slots <= 0 || n_gdn_layers <= 0 ||
            conv_channels <= 0 || h_k <= 0 || h_v <= 0 || (h_v % h_k) != 0 ||
            state_size <= 0 || (conv_channels % state_size) != 0) {
            return false;
        }
        const uint64_t hk_u = static_cast<uint64_t>(h_k);
        const uint64_t hv_u = static_cast<uint64_t>(h_v);
        const uint64_t ss_u = static_cast<uint64_t>(state_size);
        const uint64_t cc_u = static_cast<uint64_t>(conv_channels);
        const uint64_t max_floats = kBatchMaxByteExtent / sizeof(float);

        // Required packed Q/K/V row width: (2 * h_k + h_v) * state_size <= conv_channels.
        // Padded row strides >= required_C (aligned to state_size) are permitted.
        if (hk_u > (0x7fffffffULL - hv_u) / 2ull) return false;
        const uint64_t qkv_heads = 2ull * hk_u + hv_u;
        if (!batch_mul_add_le(qkv_heads, ss_u, 0ull, cc_u)) return false;
        if (!batch_mul_add_le(hv_u, ss_u, 0ull, 0x7fffffffULL)) return false;

        // Recurrent state S: [state_size, h_v, state_size] floats <= conv_offset_floats.
        if (!batch_mul_add_le(ss_u, ss_u, 0ull, max_floats)) return false;
        const uint64_t ss2 = ss_u * ss_u;
        if (!batch_mul_add_le(ss2, hv_u, 0ull, conv_offset_floats)) return false;

        // Conv history: [conv_channels, 3] floats packed after conv_offset_floats.
        if (!batch_mul_add_le(cc_u, 3ull, conv_offset_floats, layer_stride_floats)) {
            return false;
        }
        if (total_floats == 0ull || total_floats > max_floats) return false;
        if (!batch_mul_add_le(static_cast<uint64_t>(n_gdn_layers), layer_stride_floats, 0ull,
                              slot_stride_floats)) {
            return false;
        }
        if (!batch_mul_add_le(static_cast<uint64_t>(max_slots), slot_stride_floats, 0ull,
                              total_floats)) {
            return false;
        }
        return true;
    }

    STRATA_BSD_HD inline bool valid_slot(int32_t slot_id) const noexcept {
        return slot_id >= 0 && slot_id < max_slots;
    }

    STRATA_BSD_HD inline bool valid_layer(int32_t gdn_layer) const noexcept {
        return gdn_layer >= 0 && gdn_layer < n_gdn_layers;
    }

    STRATA_BSD_HD inline bool layer_state_offset(int32_t slot_id, int32_t gdn_layer,
                                                 uint64_t& out_off) const noexcept {
        out_off = 0ull;
        if (!valid_slot(slot_id) || !valid_layer(gdn_layer) || total_floats == 0ull) return false;
        if (total_floats > kBatchMaxByteExtent / sizeof(float)) return false;
        if (!batch_mul_add_le(static_cast<uint64_t>(slot_id), slot_stride_floats, 0ull, total_floats)) {
            return false;
        }
        const uint64_t slot_off = static_cast<uint64_t>(slot_id) * slot_stride_floats;
        if (!batch_mul_add_le(static_cast<uint64_t>(gdn_layer), layer_stride_floats, slot_off,
                              total_floats)) {
            return false;
        }
        const uint64_t off = slot_off + static_cast<uint64_t>(gdn_layer) * layer_stride_floats;
        if ((total_floats - off) < layer_stride_floats) return false;
        out_off = off;
        return true;
    }

    STRATA_BSD_HD inline bool layer_conv_offset(int32_t slot_id, int32_t gdn_layer,
                                                uint64_t& out_off) const noexcept {
        uint64_t st_off = 0ull;
        if (!layer_state_offset(slot_id, gdn_layer, st_off)) return false;
        if (conv_offset_floats > layer_stride_floats || (total_floats - st_off) < conv_offset_floats) {
            return false;
        }
        out_off = st_off + conv_offset_floats;
        return true;
    }

    STRATA_BSD_HD inline float* layer_state(int32_t slot_id, int32_t gdn_layer) const noexcept {
        uint64_t off = 0ull;
        if (base == nullptr || !layer_state_offset(slot_id, gdn_layer, off)) return nullptr;
        return base + off;
    }

    STRATA_BSD_HD inline float* layer_conv(int32_t slot_id, int32_t gdn_layer) const noexcept {
        uint64_t off = 0ull;
        if (base == nullptr || !layer_conv_offset(slot_id, gdn_layer, off)) return nullptr;
        return base + off;
    }
};
static_assert(sizeof(GdnPoolDesc) == 64);
static_assert(alignof(GdnPoolDesc) == 16);
static_assert(std::is_trivially_copyable_v<GdnPoolDesc>);
static_assert(std::is_standard_layout_v<GdnPoolDesc>);

// ============================================================================
// Domain 2: Fixed-VA SlotSidecarPool descriptor (PLE + QSA indexer sidecars)
// ============================================================================
struct alignas(16) SlotSidecarPoolDesc {
    float* ple_hist_base               = nullptr;  // [max_slots][n_ple_layers][ple_layer_stride_floats]
    float* idx_tail_base               = nullptr;  // [max_slots][n_qsa_layers][3 * idx_dim]
    float* idx_dead_base               = nullptr;  // [max_slots][n_qsa_layers][idx_dim]
    int32_t* idx_block_pos_base        = nullptr;  // [max_slots][n_qsa_layers]
    uint64_t ple_slot_stride_floats    = 0ull;
    uint64_t idx_tail_slot_stride      = 0ull;     // floats per slot
    uint64_t idx_dead_slot_stride      = 0ull;     // floats per slot
    uint64_t idx_block_pos_slot_stride = 0ull;     // int32 entries per slot
    uint32_t ple_layer_stride_floats   = 0u;
    uint32_t idx_tail_layer_stride     = 0u;       // floats per QSA layer (e.g. 3 * 128 = 384)
    uint32_t idx_dead_layer_stride     = 0u;       // floats per QSA layer (e.g. 128)
    uint32_t idx_block_pos_layer_stride = 0u;      // int32 entries per QSA layer (e.g. 1)
    int32_t max_slots                  = 0;
    int32_t n_ple_layers               = 0;
    int32_t n_qsa_layers               = 0;
    uint32_t flags                     = 0u;

    STRATA_BSD_HD inline bool valid() const noexcept {
        if (flags != 0u || max_slots <= 0 || n_ple_layers < 0 || n_qsa_layers < 0) return false;
        const uint64_t max_f32 = kBatchMaxByteExtent / sizeof(float);
        const uint64_t max_i32 = kBatchMaxByteExtent / sizeof(int32_t);
        const uint64_t slots_u = static_cast<uint64_t>(max_slots);
        if (n_ple_layers > 0) {
            if (ple_hist_base == nullptr || ple_layer_stride_floats == 0u ||
                !batch_mul_add_le(static_cast<uint64_t>(n_ple_layers), ple_layer_stride_floats,
                                  0ull, ple_slot_stride_floats) ||
                !batch_mul_add_le(slots_u, ple_slot_stride_floats, 0ull, max_f32)) {
                return false;
            }
        }
        if (n_qsa_layers > 0) {
            if (idx_tail_base == nullptr || idx_dead_base == nullptr || idx_block_pos_base == nullptr) {
                return false;
            }
            if (idx_tail_layer_stride == 0u || idx_dead_layer_stride == 0u ||
                idx_block_pos_layer_stride == 0u) {
                return false;
            }
            if (!batch_mul_add_le(static_cast<uint64_t>(n_qsa_layers), idx_tail_layer_stride,
                                  0ull, idx_tail_slot_stride) ||
                !batch_mul_add_le(static_cast<uint64_t>(n_qsa_layers), idx_dead_layer_stride,
                                  0ull, idx_dead_slot_stride) ||
                !batch_mul_add_le(static_cast<uint64_t>(n_qsa_layers), idx_block_pos_layer_stride,
                                  0ull, idx_block_pos_slot_stride) ||
                !batch_mul_add_le(slots_u, idx_tail_slot_stride, 0ull, max_f32) ||
                !batch_mul_add_le(slots_u, idx_dead_slot_stride, 0ull, max_f32) ||
                !batch_mul_add_le(slots_u, idx_block_pos_slot_stride, 0ull, max_i32)) {
                return false;
            }
        }
        return true;
    }

    STRATA_BSD_HD inline bool ple_hist_offset(int32_t slot_id, int32_t ple_layer,
                                              uint64_t& out_off) const noexcept {
        out_off = 0ull;
        if (slot_id < 0 || slot_id >= max_slots || ple_layer < 0 || ple_layer >= n_ple_layers) {
            return false;
        }
        const uint64_t max_f32 = kBatchMaxByteExtent / sizeof(float);
        if (!batch_mul_add_le(static_cast<uint64_t>(max_slots), ple_slot_stride_floats, 0ull, max_f32)) {
            return false;
        }
        if (!batch_mul_add_le(static_cast<uint64_t>(ple_layer), ple_layer_stride_floats, 0ull,
                              ple_slot_stride_floats)) {
            return false;
        }
        const uint64_t l_off = static_cast<uint64_t>(ple_layer) * ple_layer_stride_floats;
        if ((ple_slot_stride_floats - l_off) < ple_layer_stride_floats) return false;
        out_off = static_cast<uint64_t>(slot_id) * ple_slot_stride_floats + l_off;
        return true;
    }

    STRATA_BSD_HD inline bool idx_tail_offset(int32_t slot_id, int32_t qsa_layer,
                                              uint64_t& out_off) const noexcept {
        out_off = 0ull;
        if (slot_id < 0 || slot_id >= max_slots || qsa_layer < 0 || qsa_layer >= n_qsa_layers) {
            return false;
        }
        const uint64_t max_f32 = kBatchMaxByteExtent / sizeof(float);
        if (!batch_mul_add_le(static_cast<uint64_t>(max_slots), idx_tail_slot_stride, 0ull, max_f32)) {
            return false;
        }
        if (!batch_mul_add_le(static_cast<uint64_t>(qsa_layer), idx_tail_layer_stride, 0ull,
                              idx_tail_slot_stride)) {
            return false;
        }
        const uint64_t l_off = static_cast<uint64_t>(qsa_layer) * idx_tail_layer_stride;
        if ((idx_tail_slot_stride - l_off) < idx_tail_layer_stride) return false;
        out_off = static_cast<uint64_t>(slot_id) * idx_tail_slot_stride + l_off;
        return true;
    }

    STRATA_BSD_HD inline bool idx_dead_offset(int32_t slot_id, int32_t qsa_layer,
                                              uint64_t& out_off) const noexcept {
        out_off = 0ull;
        if (slot_id < 0 || slot_id >= max_slots || qsa_layer < 0 || qsa_layer >= n_qsa_layers) {
            return false;
        }
        const uint64_t max_f32 = kBatchMaxByteExtent / sizeof(float);
        if (!batch_mul_add_le(static_cast<uint64_t>(max_slots), idx_dead_slot_stride, 0ull, max_f32)) {
            return false;
        }
        if (!batch_mul_add_le(static_cast<uint64_t>(qsa_layer), idx_dead_layer_stride, 0ull,
                              idx_dead_slot_stride)) {
            return false;
        }
        const uint64_t l_off = static_cast<uint64_t>(qsa_layer) * idx_dead_layer_stride;
        if ((idx_dead_slot_stride - l_off) < idx_dead_layer_stride) return false;
        out_off = static_cast<uint64_t>(slot_id) * idx_dead_slot_stride + l_off;
        return true;
    }

    STRATA_BSD_HD inline bool idx_block_pos_offset(int32_t slot_id, int32_t qsa_layer,
                                                   uint64_t& out_off) const noexcept {
        out_off = 0ull;
        if (slot_id < 0 || slot_id >= max_slots || qsa_layer < 0 || qsa_layer >= n_qsa_layers) {
            return false;
        }
        const uint64_t max_i32 = kBatchMaxByteExtent / sizeof(int32_t);
        if (!batch_mul_add_le(static_cast<uint64_t>(max_slots), idx_block_pos_slot_stride, 0ull, max_i32)) {
            return false;
        }
        if (!batch_mul_add_le(static_cast<uint64_t>(qsa_layer), idx_block_pos_layer_stride, 0ull,
                              idx_block_pos_slot_stride)) {
            return false;
        }
        const uint64_t l_off = static_cast<uint64_t>(qsa_layer) * idx_block_pos_layer_stride;
        if ((idx_block_pos_slot_stride - l_off) < idx_block_pos_layer_stride) return false;
        out_off = static_cast<uint64_t>(slot_id) * idx_block_pos_slot_stride + l_off;
        return true;
    }

    STRATA_BSD_HD inline float* ple_hist(int32_t slot_id, int32_t ple_layer) const noexcept {
        uint64_t off = 0ull;
        if (ple_hist_base == nullptr || !ple_hist_offset(slot_id, ple_layer, off)) return nullptr;
        return ple_hist_base + off;
    }

    STRATA_BSD_HD inline float* idx_tail(int32_t slot_id, int32_t qsa_layer) const noexcept {
        uint64_t off = 0ull;
        if (idx_tail_base == nullptr || !idx_tail_offset(slot_id, qsa_layer, off)) return nullptr;
        return idx_tail_base + off;
    }

    STRATA_BSD_HD inline float* idx_dead(int32_t slot_id, int32_t qsa_layer) const noexcept {
        uint64_t off = 0ull;
        if (idx_dead_base == nullptr || !idx_dead_offset(slot_id, qsa_layer, off)) return nullptr;
        return idx_dead_base + off;
    }

    STRATA_BSD_HD inline int32_t* idx_block_pos(int32_t slot_id, int32_t qsa_layer) const noexcept {
        uint64_t off = 0ull;
        if (idx_block_pos_base == nullptr || !idx_block_pos_offset(slot_id, qsa_layer, off)) return nullptr;
        return idx_block_pos_base + off;
    }
};
static_assert(sizeof(SlotSidecarPoolDesc) == 96);
static_assert(alignof(SlotSidecarPoolDesc) == 16);
static_assert(std::is_trivially_copyable_v<SlotSidecarPoolDesc>);
static_assert(std::is_standard_layout_v<SlotSidecarPoolDesc>);

// ============================================================================
// Domain 3: Fixed-VA PagedKvLayerDesc (P=4 V1 and P=16 V2 + LocationTag)
// ============================================================================
enum BatchKvFormat : uint32_t {
    kBatchKvFp16 = 0u,
    kBatchKvInt8 = 1u,
    kBatchKvBf16 = 2u,
    kBatchKvFp8  = 3u,
};

enum PagedKvLayerFlags : uint32_t {
    kPagedKvFlagNone = 0u,
    kPagedKvFlagV2   = 1u << 0,  // Versioned P=16 layout (shift = 2)
};

struct alignas(16) PagedKvLayerDesc {
    void* k_pool              = nullptr;  // uint16_t* (FP16/BF16) or int8_t* (INT8/FP8)
    void* v_pool              = nullptr;  // uint16_t* (FP16/BF16) or int8_t* (INT8/FP8)
    uint16_t* k_scale         = nullptr;  // FP16 scales [page][kvh][page_size][head_dim/64] (INT8/FP8)
    uint16_t* v_scale         = nullptr;  // FP16 scales (INT8/FP8)
    const int32_t* page_tables = nullptr; // Stable device [max_slots][page_table_stride]
    int32_t max_slots         = 0;        // Valid slot count (> 0)
    int32_t page_table_stride = 0;        // Logical pages per slot (> 0)
    int32_t num_phys_pages    = 0;        // Physical VRAM pages in k_pool/v_pool (> 0)
    int32_t page_size         = 4;        // 4 (V1 default) or 16 (V2 versioned)
    int32_t n_head_kv         = 2;        // KV heads per layer (> 0)
    int32_t head_dim          = 256;      // Head width (multiple of 64)
    uint32_t kv_format        = kBatchKvInt8;
    uint32_t flags            = kPagedKvFlagNone;
    uint64_t reserved         = 0ull;

    STRATA_BSD_HD inline strata::memory::PagedKvLayout layout() const noexcept {
        return strata::memory::PagedKvLayout::for_cells(page_size);
    }

    STRATA_BSD_HD inline bool valid() const noexcept {
        if (k_pool == nullptr || v_pool == nullptr || page_tables == nullptr) return false;
        if (max_slots <= 0 || page_table_stride <= 0 || num_phys_pages <= 0) return false;
        if (n_head_kv <= 0 || head_dim <= 0 || (head_dim % 64) != 0) return false;
        if (page_size != 4 && page_size != 16) return false;
        if (kv_format > kBatchKvFp8 || (flags & ~kPagedKvFlagV2) != 0u) return false;
        if ((kv_format == kBatchKvInt8 || kv_format == kBatchKvFp8) &&
            (k_scale == nullptr || v_scale == nullptr)) {
            return false;
        }
        // Check page table byte extent without multiplication overflow.
        if (!batch_mul_add_le(static_cast<uint64_t>(max_slots),
                              static_cast<uint64_t>(page_table_stride),
                              0ull, kBatchMaxByteExtent / sizeof(int32_t))) {
            return false;
        }
        // Check per-row width fits in signed 32-bit strides.
        if (!batch_mul_add_le(static_cast<uint64_t>(n_head_kv),
                              static_cast<uint64_t>(head_dim), 0ull, 0x7fffffffULL)) {
            return false;
        }
        // Keep physical row indices safely representable in signed 32-bit device tiles
        // using division before multiplication to prevent u64 wraparound.
        const uint64_t max_rows_limit = 0x7fffffffULL;
        if (!batch_mul_add_le(static_cast<uint64_t>(num_phys_pages),
                              static_cast<uint64_t>(n_head_kv),
                              0ull, max_rows_limit / static_cast<uint64_t>(page_size))) {
            return false;
        }
        const uint64_t max_rows_u64 = static_cast<uint64_t>(num_phys_pages) *
                                      static_cast<uint64_t>(n_head_kv) *
                                      static_cast<uint64_t>(page_size);
        const uint64_t elem_bytes =
            (kv_format == kBatchKvFp16 || kv_format == kBatchKvBf16) ? 2ull : 1ull;
        if (!batch_mul_add_le(max_rows_u64, static_cast<uint64_t>(head_dim),
                              0ull, kBatchMaxByteExtent / elem_bytes)) {
            return false;
        }
        if ((kv_format == kBatchKvInt8 || kv_format == kBatchKvFp8) &&
            !batch_mul_add_le(max_rows_u64, static_cast<uint64_t>(head_dim / 64),
                              0ull, kBatchMaxByteExtent / sizeof(uint16_t))) {
            return false;
        }
        return true;
    }

    STRATA_BSD_HD inline const int32_t* slot_page_table(int32_t slot_id) const noexcept {
        if (page_tables == nullptr || slot_id < 0 || slot_id >= max_slots || page_table_stride <= 0) {
            return nullptr;
        }
        return page_tables + static_cast<uint64_t>(slot_id) * static_cast<uint64_t>(page_table_stride);
    }

    // Resolve a logical cell to a physical pool row for masked READS.
    // Returns true on valid device page (out_row >= 0) or non-device masked page
    // (kPageUnmapped / PinnedHost / kPageLoading -> out_row = -1, out_err = kBatchErrOk).
    // Returns false with out_err = kBatchErrBounds on OOB slot, logical cell, or phys page.
    STRATA_BSD_HD inline bool resolve_cell_row(int32_t slot_id, int32_t kvh, int32_t cell,
                                               int32_t& out_row, uint32_t& out_err) const noexcept {
        out_row = -1;
        out_err = kBatchErrOk;
        if (slot_id < 0 || slot_id >= max_slots || kvh < 0 || kvh >= n_head_kv ||
            cell < 0 || page_size <= 0 || page_tables == nullptr) {
            out_err = kBatchErrBounds;
            return false;
        }
        const int32_t lp = cell / page_size;
        if (lp >= page_table_stride) {
            out_err = kBatchErrBounds;
            return false;
        }
        const int32_t raw_id =
            page_tables[static_cast<uint64_t>(slot_id) * static_cast<uint64_t>(page_table_stride) +
                        static_cast<uint64_t>(lp)];
        if (static_cast<uint32_t>(raw_id) == strata::memory::kPageUnmapped ||
            !strata::memory::device_page(raw_id)) {
            out_row = -1;
            return true;
        }
        if (raw_id >= num_phys_pages) {
            out_err = kBatchErrBounds;
            return false;
        }
        out_row = static_cast<int32_t>(
            (static_cast<int64_t>(raw_id) * n_head_kv + kvh) * page_size + (cell % page_size));
        return true;
    }

    // Resolve a logical cell to a mandatory resident VRAM physical pool row for WRITES.
    // Separates read masking from write eligibility: rejects kPageUnmapped (kBatchErrUnmapped),
    // non-resident loading/host-only pages (kBatchErrNotResident), and OOB entries (kBatchErrBounds).
    STRATA_BSD_HD inline bool resolve_write_row(int32_t slot_id, int32_t kvh, int32_t cell,
                                                int32_t& out_row, uint32_t& out_err) const noexcept {
        out_row = -1;
        out_err = kBatchErrOk;
        if (slot_id < 0 || slot_id >= max_slots || kvh < 0 || kvh >= n_head_kv ||
            cell < 0 || page_size <= 0 || page_tables == nullptr) {
            out_err = kBatchErrBounds;
            return false;
        }
        const int32_t lp = cell / page_size;
        if (lp >= page_table_stride) {
            out_err = kBatchErrBounds;
            return false;
        }
        const int32_t raw_id =
            page_tables[static_cast<uint64_t>(slot_id) * static_cast<uint64_t>(page_table_stride) +
                        static_cast<uint64_t>(lp)];
        if (static_cast<uint32_t>(raw_id) == strata::memory::kPageUnmapped) {
            out_err = kBatchErrUnmapped;
            return false;
        }
        if (!strata::memory::device_page(raw_id)) {
            out_err = kBatchErrNotResident;
            return false;
        }
        if (raw_id >= num_phys_pages) {
            out_err = kBatchErrBounds;
            return false;
        }
        out_row = static_cast<int32_t>(
            (static_cast<int64_t>(raw_id) * n_head_kv + kvh) * page_size + (cell % page_size));
        return true;
    }

    // Map logical 4-token QSA indexer quartet q to physical pooled index row
    // using P=4 (shift 0) or P=16 (shift 2: (pt[q >> 2] << 2) | (q & 3)).
    STRATA_BSD_HD inline int32_t resolve_quartet_row(int32_t slot_id, int64_t q) const noexcept {
        if (q < 0) return strata::memory::kUnmappedId;
        const int shift = layout().shift();
        const int64_t lp = q >> shift;
        if (slot_id < 0 || slot_id >= max_slots || lp >= page_table_stride || page_tables == nullptr) {
            return strata::memory::kUnmappedId;
        }
        const int32_t* pt = slot_page_table(slot_id);
        const int32_t raw_id = pt[lp];
        if (!strata::memory::device_page(raw_id) || raw_id >= num_phys_pages) {
            return strata::memory::kUnmappedId;
        }
        return strata::memory::quartet_row(pt, q, shift);
    }
};
static_assert(sizeof(PagedKvLayerDesc) == 80);
static_assert(alignof(PagedKvLayerDesc) == 16);
static_assert(std::is_trivially_copyable_v<PagedKvLayerDesc>);
static_assert(std::is_standard_layout_v<PagedKvLayerDesc>);

// ============================================================================
// Domain 4: Fixed-VA SamplerSlotDesc (per-slot sampling parameters & RNG)
// ============================================================================
enum SamplerSlotFlags : uint32_t {
    kSamplerSlotNone   = 0u,
    kSamplerSlotValid  = 1u << 0,
    kSamplerSlotGreedy = 1u << 1,
    kSamplerSlotGumbel = 1u << 2,
};

struct alignas(16) SamplerSlotDesc {
    const float* logit_bias      = nullptr;  // Optional device [n_vocab]
    const int32_t* penalty_hist  = nullptr;  // Optional device [history_len]
    uint64_t rng_seed            = 0ull;
    uint64_t rng_counter         = 0ull;
    float temperature            = 1.0f;
    float top_p                  = 0.95f;
    float min_p                  = 0.0f;
    float penalty_repeat         = 1.0f;
    float penalty_freq           = 0.0f;
    float penalty_present        = 0.0f;
    int32_t top_k                = 20;
    int32_t min_keep             = 1;
    int32_t penalty_last_n       = 0;
    int32_t history_len          = 0;
    uint32_t flags               = kSamplerSlotNone;
    uint32_t reserved            = 0u;
};
static_assert(sizeof(SamplerSlotDesc) == 80);
static_assert(alignof(SamplerSlotDesc) == 16);
static_assert(std::is_trivially_copyable_v<SamplerSlotDesc>);
static_assert(std::is_standard_layout_v<SamplerSlotDesc>);

// ============================================================================
// Domain 5: Fixed-VA CommitDesc (per-slot commit & DFlash-2 tap landing buffers)
// ============================================================================
enum CommitDescFlags : uint32_t {
    kCommitFlagNone          = 0u,
    kCommitFlagValid         = 1u << 0,
    kCommitFlagHasDflashTap  = 1u << 1,
    kCommitFlagSelfCommit    = 1u << 2,
};

struct alignas(16) CommitDesc {
    int32_t* accepted_keep_dev  = nullptr;  // Per-slot accepted count (1 + r) landing word
    int32_t* sampled_tokens_dev = nullptr;  // Per-slot sampled token landing buffer
    float* dflash_tap_dev       = nullptr;  // Optional DFlash-2 target feature tap buffer
    uint32_t* slot_epoch_dev    = nullptr;  // Optional device epoch word
    int32_t max_verify_rows     = 0;        // Capacity of sampled_tokens_dev
    int32_t tap_stride_floats   = 0;        // Stride of dflash_tap_dev
    int32_t slot_id             = 0;
    uint32_t flags              = kCommitFlagNone;
};
static_assert(sizeof(CommitDesc) == 48);
static_assert(alignof(CommitDesc) == 16);
static_assert(std::is_trivially_copyable_v<CommitDesc>);
static_assert(std::is_standard_layout_v<CommitDesc>);

// ============================================================================
// Domain 6: Per-step RunDesc (GdnRunDesc) and RowDesc
// ============================================================================
enum RunDescFlags : uint32_t {
    kRunFlagNone       = 0u,
    kRunFlagValid      = 1u << 0,  // Active run (0 = padded/inactive, skip cleanly)
    kRunFlagSelfCommit = 1u << 1,  // Commit conv + GDN state in-place on forward pass (requires row_count == 1)
    kRunFlagSkipReplay = 1u << 2,  // Skip replay in gdn_commit_slots_wide (already committed)
    kRunFlagUseKeepPtr = 1u << 3,  // Read accepted keep count from keep_dev instead of inline keep
};

struct alignas(16) RunDesc {
    int32_t first_row         = 0;
    int32_t row_count         = 0;
    int32_t slot_id           = 0;
    uint32_t epoch            = 0u;
    int32_t keep              = 0;
    uint32_t self_commit_flag = kRunFlagNone;  // RunDescFlags bitmask
    const int32_t* keep_dev   = nullptr;       // Optional device keep pointer (when kRunFlagUseKeepPtr set)
};
using GdnRunDesc = RunDesc;
static_assert(sizeof(RunDesc) == 32);
static_assert(alignof(RunDesc) == 16);
static_assert(std::is_trivially_copyable_v<RunDesc>);
static_assert(std::is_standard_layout_v<RunDesc>);

struct alignas(16) RowDesc {
    int32_t run_idx      = -1;  // Owning RunDesc index in [0, num_runs)
    int32_t logical_pos  = 0;   // Logical sequence position (>= 0)
    int32_t causal_len   = 0;   // Selected / causal KV width (0 <= causal_len <= cap)
    uint32_t valid_mask  = 0u;  // 0 = padded bucket row (skip cleanly), non-zero = active
};
static_assert(sizeof(RowDesc) == 16);
static_assert(alignof(RowDesc) == 16);
static_assert(std::is_trivially_copyable_v<RowDesc>);
static_assert(std::is_standard_layout_v<RowDesc>);

// ============================================================================
// Unified 6-Domain Indirect Step Descriptor (<= 16 KiB/step H2D)
// ============================================================================
enum BatchStepFlags : uint32_t {
    kBatchStepFlagNone        = 0u,
    kBatchStepFlagExactParity = 1u << 0,
    kBatchStepFlagMixedPrefill = 1u << 1,
};

struct alignas(16) BatchStepDesc {
    uint32_t abi_version              = kBatchStepDescAbiVersion;
    uint32_t step_flags               = kBatchStepFlagNone;
    uint32_t step_epoch               = 0u;
    int32_t t_bucket                  = 0;       // Bucket capacity in {1, 2, 4, 8, 16, 32}
    int32_t num_runs                  = 0;       // Active runs in [0, kBatchStepMaxRuns]
    int32_t num_rows                  = 0;       // Active rows in [0, t_bucket]
    int32_t n_qsa_layers              = 0;       // Number of PagedKvLayerDesc entries in kv_layers
    int32_t reserved0                 = 0;
    uint32_t* dev_err                 = nullptr; // Step-scoped sticky VRAM error word
    uint32_t* host_err                = nullptr; // Optional write-only host-mapped first-fault mirror
    const uint32_t* slot_epochs_dev   = nullptr; // Optional device [max_slots] live epoch table
    const PagedKvLayerDesc* kv_layers = nullptr; // Domain 3 device array [n_qsa_layers]
    const SamplerSlotDesc* samplers   = nullptr; // Domain 4 device array [max_slots]
    const CommitDesc* commits         = nullptr; // Domain 5 device array [max_slots]
    GdnPoolDesc gdn_pool{};                      // Domain 1 immutable fixed-VA GDN pool
    SlotSidecarPoolDesc sidecar_pool{};          // Domain 2 immutable fixed-VA sidecar pool
    RunDesc runs[kBatchStepMaxRuns]{};           // Domain 6a active runs (T <= 32)
    RowDesc rows[kBatchStepMaxRows]{};           // Domain 6b active + padded rows (T_cap <= 32)
};
static_assert(sizeof(BatchStepDesc) == 1776);
static_assert(sizeof(BatchStepDesc) <= kBatchStepMaxH2dBytes);
static_assert(alignof(BatchStepDesc) == 16);
static_assert(std::is_trivially_copyable_v<BatchStepDesc>);
static_assert(std::is_standard_layout_v<BatchStepDesc>);

// Combined H2D envelope sanity check: BatchStepDesc + 10 QSA layers + 32 samplers + 32 commits.
static_assert(sizeof(BatchStepDesc) + 10u * sizeof(PagedKvLayerDesc) +
                  32u * sizeof(SamplerSlotDesc) + 32u * sizeof(CommitDesc) <=
              kBatchStepMaxH2dBytes);

// Host/device validation of structural invariants in a BatchStepDesc.
// Returns kBatchErrOk when valid, otherwise the first failing BatchStepErr code.
// Enforces mandatory dev_err, disjoint run-span ownership mask matching active rows,
// unique strictly increasing logical_pos per run, causal_len <= logical_pos + 1,
// and irrevocable self-commit anchor invariants.
STRATA_BSD_HD inline uint32_t batch_step_desc_validate_structure(const BatchStepDesc& step,
                                                                 int32_t max_slots,
                                                                 int32_t max_cap = 0) noexcept {
    if (step.dev_err == nullptr) return kBatchErrNullPtr;
    if (step.abi_version != kBatchStepDescAbiVersion) return kBatchErrInvalidArg;
    if (step.t_bucket < 1 || step.t_bucket > kBatchStepMaxRows) return kBatchErrBounds;
    if (step.num_runs < 0 || step.num_runs > kBatchStepMaxRuns) return kBatchErrBounds;
    if (step.num_rows < 0 || step.num_rows > step.t_bucket) return kBatchErrBounds;
    if (max_slots <= 0) return kBatchErrInvalidArg;

    uint32_t covered_mask = 0u;
    for (int32_t i = 0; i < step.num_runs; ++i) {
        const RunDesc& r = step.runs[i];
        if ((r.self_commit_flag & kRunFlagValid) == 0u) continue;
        if (r.slot_id < 0 || r.slot_id >= max_slots) return kBatchErrBounds;
        if (r.row_count < 1 || r.first_row < 0 || r.first_row > step.t_bucket - r.row_count) {
            return kBatchErrBounds;
        }
        const bool is_self_commit = (r.self_commit_flag & kRunFlagSelfCommit) != 0u;
        if (is_self_commit && r.row_count != 1) {
            return kBatchErrInvalidArg;
        }
        if ((r.self_commit_flag & kRunFlagUseKeepPtr) != 0u) {
            if (r.keep_dev == nullptr) return kBatchErrNullPtr;
        } else if (r.keep < 0 || r.keep > r.row_count) {
            return kBatchErrBounds;
        } else if (is_self_commit && r.keep != 1) {
            return kBatchErrInvalidArg;
        }

        const uint32_t span_mask = (r.row_count == kBatchStepMaxRows)
            ? 0xffffffffu
            : (((1u << static_cast<uint32_t>(r.row_count)) - 1u) << static_cast<uint32_t>(r.first_row));
        if ((covered_mask & span_mask) != 0u) return kBatchErrInvalidArg;
        covered_mask |= span_mask;

        for (int32_t j = 0; j < i; ++j) {
            const RunDesc& prev = step.runs[j];
            if ((prev.self_commit_flag & kRunFlagValid) != 0u && prev.slot_id == r.slot_id) {
                return kBatchErrInvalidArg;
            }
        }
    }

    for (int32_t i = 0; i < step.num_runs; ++i) {
        const RunDesc& r = step.runs[i];
        if ((r.self_commit_flag & kRunFlagValid) == 0u) continue;
        for (int32_t k = 0; k < r.row_count; ++k) {
            const int32_t m = r.first_row + k;
            const RowDesc& row = step.rows[m];
            if (row.valid_mask == 0u || row.run_idx != i) return kBatchErrBounds;
            if (row.logical_pos < 0 || row.causal_len < 0) return kBatchErrBounds;
            if (k > 0 && row.logical_pos <= step.rows[m - 1].logical_pos) {
                return kBatchErrInvalidArg;
            }
        }
    }

    int32_t covered_rows = 0;
    for (int32_t m = 0; m < step.t_bucket; ++m) {
        const bool in_span = ((covered_mask >> static_cast<uint32_t>(m)) & 1u) != 0u;
        const RowDesc& row = step.rows[m];
        if (!in_span) {
            if (row.valid_mask != 0u) return kBatchErrBounds;
            continue;
        }
        ++covered_rows;
        if (row.valid_mask == 0u) return kBatchErrBounds;
        if (row.run_idx < 0 || row.run_idx >= step.num_runs) return kBatchErrBounds;
        const RunDesc& owner = step.runs[row.run_idx];
        if ((owner.self_commit_flag & kRunFlagValid) == 0u) return kBatchErrBounds;
        if (m < owner.first_row || m >= owner.first_row + owner.row_count) return kBatchErrBounds;
        if (row.logical_pos < 0 || row.causal_len < 0) return kBatchErrBounds;
        if (static_cast<int64_t>(row.causal_len) > static_cast<int64_t>(row.logical_pos) + 1LL) {
            return kBatchErrBounds;
        }
        if (max_cap > 0 && row.causal_len > max_cap) return kBatchErrBounds;
    }
    if (covered_rows != step.num_rows) return kBatchErrBounds;
    return kBatchErrOk;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
// Graph-safe sticky error check for stream-ordered consumers: fails closed when dev_err is null
// or non-zero. Must not race concurrent writers in the same grid.
__device__ __forceinline__ bool batch_err_sticky(const uint32_t* dev_err) {
    return dev_err == nullptr || *dev_err != kBatchErrOk;
}

// Device-scope atomic sticky check for parallel preflight grids where peer CTAs/warps may
// concurrently publish faults via atomicCAS(dev_err, 0u, code). Fails closed on null.
__device__ __forceinline__ bool batch_err_sticky_atomic(uint32_t* dev_err) {
    return dev_err == nullptr || atomicOr(dev_err, 0u) != kBatchErrOk;
}

// First-fault CAS publication into dev_err and optional write-only host_err mirror.
__device__ __forceinline__ void batch_publish_err(uint32_t* dev_err,
                                                  uint32_t* host_err,
                                                  uint32_t code) {
    if (code == kBatchErrOk) return;
    if (dev_err != nullptr) {
        if (atomicCAS(dev_err, 0u, code) == 0u && host_err != nullptr) {
            *reinterpret_cast<volatile uint32_t*>(host_err) = code;
            __threadfence_system();
        }
    } else if (host_err != nullptr) {
        *reinterpret_cast<volatile uint32_t*>(host_err) = code;
        __threadfence_system();
    }
}
#endif

}  // namespace strata::kernels

#undef STRATA_BSD_HD
