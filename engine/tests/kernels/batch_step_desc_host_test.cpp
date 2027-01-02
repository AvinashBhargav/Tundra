// SPDX-License-Identifier: MIT
// Host unit tests for the fixed-VA 6-domain BatchStepDesc ABI, overflow-safe
// descriptor bounds, split/scratch sizing, and wide kernel descriptor layouts.
#include "strata/kernels/batch_step_desc.hpp"
#include "strata/kernels/gdn_wide.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/route_plan_wide.hpp"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace sk = strata::kernels;
namespace sm = strata::memory;

namespace {

int g_failures = 0;

void expect_true(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define EXPECT(expr) expect_true((expr), #expr, __LINE__)

void test_abi_layout_and_constants() {
    EXPECT(sk::kBatchStepDescAbiVersion == 1u);
    EXPECT(sk::kBatchStepMaxRuns == 32);
    EXPECT(sk::kBatchStepMaxRows == 32);
    EXPECT(sk::kBatchWideMaxRows == 512);
    EXPECT(sizeof(sk::BatchStepDesc) <= sk::kBatchStepMaxH2dBytes);

    // Error code numeric alignment with RoutePlanErr for shared sticky dev_err words.
    EXPECT(static_cast<uint32_t>(sk::kBatchErrOk) == static_cast<uint32_t>(sk::kRouteErrOk));
    EXPECT(static_cast<uint32_t>(sk::kBatchErrNotResident) == static_cast<uint32_t>(sk::kRouteErrNotResident));
    EXPECT(static_cast<uint32_t>(sk::kBatchErrNullPtr) == static_cast<uint32_t>(sk::kRouteErrNullPtr));
    EXPECT(static_cast<uint32_t>(sk::kBatchErrBounds) == static_cast<uint32_t>(sk::kRouteErrBounds));
    EXPECT(static_cast<uint32_t>(sk::kBatchErrEpoch) == static_cast<uint32_t>(sk::kRouteErrEpoch));
    EXPECT(static_cast<uint32_t>(sk::kBatchErrUnmapped) == 5u);
    EXPECT(static_cast<uint32_t>(sk::kBatchErrInvalidArg) == 6u);

    // Graph bucket predicates.
    for (int b : {1, 2, 4, 8, 16, 32}) EXPECT(sk::batch_is_valid_bucket(b));
    for (int b : {-1, 0, 3, 5, 7, 9, 15, 17, 31, 33, 64}) EXPECT(!sk::batch_is_valid_bucket(b));
    EXPECT(sk::batch_bucket_for_rows(0) == 0);
    EXPECT(sk::batch_bucket_for_rows(1) == 1);
    EXPECT(sk::batch_bucket_for_rows(2) == 2);
    EXPECT(sk::batch_bucket_for_rows(3) == 4);
    EXPECT(sk::batch_bucket_for_rows(5) == 8);
    EXPECT(sk::batch_bucket_for_rows(9) == 16);
    EXPECT(sk::batch_bucket_for_rows(17) == 32);
    EXPECT(sk::batch_bucket_for_rows(32) == 32);
    EXPECT(sk::batch_bucket_for_rows(33) == 0);

    // Overflow-safe multiply-add checks.
    EXPECT(sk::batch_mul_add_le(0ull, UINT64_MAX, 10ull, 10ull));
    EXPECT(!sk::batch_mul_add_le(1ull, 1ull, 11ull, 10ull));
    EXPECT(!sk::batch_mul_add_le(1ull << 40, 1ull << 40, 0ull, UINT64_MAX));
    EXPECT(sk::batch_mul_add_le(32ull, sk::kGdnQ4LiteSlotFloats, 0ull, 32ull * sk::kGdnQ4LiteSlotFloats));
}

void test_gdn_pool_desc() {
    // 1. Genuinely allocated small geometry for pointer-returning helpers (zero OOB pointer formation).
    constexpr int32_t kSmallS = 4;
    constexpr int32_t kSmallHK = 2;
    constexpr int32_t kSmallHV = 4;
    constexpr int32_t kSmallC = (2 * kSmallHK + kSmallHV) * kSmallS;  // 32
    constexpr uint64_t kSmallConvOff = static_cast<uint64_t>(kSmallS) * kSmallHV * kSmallS;  // 64
    constexpr uint64_t kSmallLayerFloats = kSmallConvOff + static_cast<uint64_t>(kSmallC) * 3ull;  // 160
    constexpr int32_t kSmallLayers = 2;
    constexpr int32_t kSmallSlots = 3;
    constexpr uint64_t kSmallSlotFloats = static_cast<uint64_t>(kSmallLayers) * kSmallLayerFloats;
    constexpr uint64_t kSmallTotal = static_cast<uint64_t>(kSmallSlots) * kSmallSlotFloats;

    std::vector<float> backing(kSmallTotal, 0.0f);
    sk::GdnPoolDesc small_pool{};
    small_pool.base = backing.data();
    small_pool.conv_offset_floats = kSmallConvOff;
    small_pool.layer_stride_floats = kSmallLayerFloats;
    small_pool.n_gdn_layers = kSmallLayers;
    small_pool.slot_stride_floats = kSmallSlotFloats;
    small_pool.max_slots = kSmallSlots;
    small_pool.conv_channels = kSmallC;
    small_pool.h_k = kSmallHK;
    small_pool.h_v = kSmallHV;
    small_pool.flags = sk::kGdnPoolFlagFp32;
    small_pool.total_floats = kSmallTotal;

    EXPECT(small_pool.valid(kSmallS));
    EXPECT(small_pool.valid_slot(0) && small_pool.valid_slot(kSmallSlots - 1));
    EXPECT(!small_pool.valid_slot(-1) && !small_pool.valid_slot(kSmallSlots));
    EXPECT(small_pool.valid_layer(0) && small_pool.valid_layer(kSmallLayers - 1));
    EXPECT(!small_pool.valid_layer(-1) && !small_pool.valid_layer(kSmallLayers));

    // Final valid slot & layer pointer inside backing, plus first invalid indices.
    const float* last_st = small_pool.layer_state(kSmallSlots - 1, kSmallLayers - 1);
    const float* last_cv = small_pool.layer_conv(kSmallSlots - 1, kSmallLayers - 1);
    EXPECT(last_st == backing.data() + (kSmallSlots - 1) * kSmallSlotFloats + (kSmallLayers - 1) * kSmallLayerFloats);
    EXPECT(last_cv == last_st + kSmallConvOff);
    EXPECT(small_pool.layer_state(-1, 0) == nullptr);
    EXPECT(small_pool.layer_state(kSmallSlots, 0) == nullptr);
    EXPECT(small_pool.layer_state(0, -1) == nullptr);
    EXPECT(small_pool.layer_state(0, kSmallLayers) == nullptr);
    EXPECT(small_pool.layer_conv(kSmallSlots, 0) == nullptr);
    EXPECT(small_pool.layer_conv(0, kSmallLayers) == nullptr);

    // 2. Production Qwen4-35B-A3B geometry tested purely via integer offsets (no OOB pointer arithmetic).
    float sentinel = 0.0f;
    sk::GdnPoolDesc prod{};
    prod.base = &sentinel;
    prod.layer_stride_floats = sk::kGdnQ4LiteLayerFloats;
    prod.conv_offset_floats = sk::kGdnQ4LiteConvOffFloats;
    prod.n_gdn_layers = sk::kGdnQ4LiteLayers;
    prod.slot_stride_floats = sk::kGdnQ4LiteSlotFloats;
    prod.max_slots = 32;
    prod.conv_channels = 8192;
    prod.h_k = 16;
    prod.h_v = 32;
    prod.flags = sk::kGdnPoolFlagFp32;
    prod.total_floats = 32ull * sk::kGdnQ4LiteSlotFloats;

    EXPECT(prod.valid(128));
    uint64_t off = 0ull;
    EXPECT(prod.layer_state_offset(5, 7, off));
    EXPECT(off == 5ull * sk::kGdnQ4LiteSlotFloats + 7ull * sk::kGdnQ4LiteLayerFloats);
    EXPECT(prod.layer_conv_offset(5, 7, off));
    EXPECT(off == 5ull * sk::kGdnQ4LiteSlotFloats + 7ull * sk::kGdnQ4LiteLayerFloats + sk::kGdnQ4LiteConvOffFloats);
    EXPECT(prod.layer_state_offset(31, 29, off));
    EXPECT(!prod.layer_state_offset(32, 0, off));
    EXPECT(!prod.layer_state_offset(0, 30, off));

    // Valid padded row stride control (conv_channels = 8320 > required 8192, aligned to 128).
    auto padded = prod;
    padded.conv_channels = 8320;
    padded.layer_stride_floats = sk::kGdnQ4LiteConvOffFloats + 8320ull * 3ull;
    padded.slot_stride_floats = static_cast<uint64_t>(padded.n_gdn_layers) * padded.layer_stride_floats;
    padded.total_floats = static_cast<uint64_t>(padded.max_slots) * padded.slot_stride_floats;
    EXPECT(padded.valid(128));

    // Short packed row width rejected: h_k=16, h_v=32, state_size=128 requires >= 8192, not 128.
    auto short_row = prod;
    short_row.max_slots = 1;
    short_row.n_gdn_layers = 1;
    short_row.conv_channels = 128;
    short_row.conv_offset_floats = 524288ull;
    short_row.layer_stride_floats = 548864ull;
    short_row.slot_stride_floats = 548864ull;
    short_row.total_floats = 548864ull;
    EXPECT(!short_row.valid(128));

    // Unimplemented BF16 state format flag rejected.
    auto bf16_pool = prod;
    bf16_pool.flags = sk::kGdnPoolFlagBf16;
    EXPECT(!bf16_pool.valid(128));

    auto unknown_flag = prod;
    unknown_flag.flags = 1u << 7;
    EXPECT(!unknown_flag.valid(128));

    // Overflow counterexample: 2 slots, stride 2^62 floats, total 2^63 floats (byte extent 2^65).
    auto ov_pool = prod;
    ov_pool.max_slots = 2;
    ov_pool.slot_stride_floats = 1ull << 62;
    ov_pool.total_floats = 1ull << 63;
    EXPECT(!ov_pool.valid(128));
    EXPECT(!ov_pool.layer_state_offset(1, 0, off));

    // Negative structural checks.
    auto bad = prod;
    bad.base = nullptr;
    EXPECT(!bad.valid(128));

    bad = prod;
    bad.conv_offset_floats = 524287ull;
    EXPECT(!bad.valid(128));

    bad = prod;
    bad.layer_stride_floats = bad.conv_offset_floats + 8192ull * 3ull - 1ull;
    EXPECT(!bad.valid(128));

    bad = prod;
    bad.slot_stride_floats = sk::kGdnQ4LiteSlotFloats - 1ull;
    EXPECT(!bad.valid(128));

    bad = prod;
    bad.total_floats = 32ull * sk::kGdnQ4LiteSlotFloats - 1ull;
    EXPECT(!bad.valid(128));

    bad = prod;
    bad.h_v = 30;  // not divisible by h_k = 16
    EXPECT(!bad.valid(128));

    bad = prod;
    bad.slot_stride_floats = UINT64_MAX / 4ull;
    bad.total_floats = UINT64_MAX;
    EXPECT(!bad.valid(128));
}

void test_slot_sidecar_pool_desc() {
    // 1. Genuinely allocated small backing arrays for pointer-returning helpers.
    constexpr int32_t kSlots = 3;
    constexpr int32_t kPleLayers = 4;
    constexpr int32_t kQsaLayers = 2;
    constexpr uint32_t kPleStride = 8u;
    constexpr uint32_t kTailStride = 12u;
    constexpr uint32_t kDeadStride = 4u;
    constexpr uint32_t kBposStride = 1u;

    std::vector<float> ple(static_cast<size_t>(kSlots) * kPleLayers * kPleStride, 0.0f);
    std::vector<float> tail(static_cast<size_t>(kSlots) * kQsaLayers * kTailStride, 0.0f);
    std::vector<float> dead(static_cast<size_t>(kSlots) * kQsaLayers * kDeadStride, 0.0f);
    std::vector<int32_t> bpos(static_cast<size_t>(kSlots) * kQsaLayers * kBposStride, 0);

    sk::SlotSidecarPoolDesc sc{};
    sc.ple_hist_base = ple.data();
    sc.idx_tail_base = tail.data();
    sc.idx_dead_base = dead.data();
    sc.idx_block_pos_base = bpos.data();
    sc.ple_layer_stride_floats = kPleStride;
    sc.ple_slot_stride_floats = static_cast<uint64_t>(kPleLayers) * kPleStride;
    sc.idx_tail_layer_stride = kTailStride;
    sc.idx_tail_slot_stride = static_cast<uint64_t>(kQsaLayers) * kTailStride;
    sc.idx_dead_layer_stride = kDeadStride;
    sc.idx_dead_slot_stride = static_cast<uint64_t>(kQsaLayers) * kDeadStride;
    sc.idx_block_pos_layer_stride = kBposStride;
    sc.idx_block_pos_slot_stride = static_cast<uint64_t>(kQsaLayers) * kBposStride;
    sc.max_slots = kSlots;
    sc.n_ple_layers = kPleLayers;
    sc.n_qsa_layers = kQsaLayers;

    EXPECT(sc.valid());
    EXPECT(sc.ple_hist(kSlots - 1, kPleLayers - 1) ==
           ple.data() + (kSlots - 1) * sc.ple_slot_stride_floats + (kPleLayers - 1) * kPleStride);
    EXPECT(sc.idx_tail(kSlots - 1, kQsaLayers - 1) ==
           tail.data() + (kSlots - 1) * sc.idx_tail_slot_stride + (kQsaLayers - 1) * kTailStride);
    EXPECT(sc.idx_dead(kSlots - 1, kQsaLayers - 1) ==
           dead.data() + (kSlots - 1) * sc.idx_dead_slot_stride + (kQsaLayers - 1) * kDeadStride);
    EXPECT(sc.idx_block_pos(kSlots - 1, kQsaLayers - 1) ==
           bpos.data() + (kSlots - 1) * sc.idx_block_pos_slot_stride + (kQsaLayers - 1) * kBposStride);
    EXPECT(sc.ple_hist(kSlots, 0) == nullptr);
    EXPECT(sc.ple_hist(0, kPleLayers) == nullptr);
    EXPECT(sc.idx_tail(kSlots, 0) == nullptr);
    EXPECT(sc.idx_tail(0, kQsaLayers) == nullptr);
    EXPECT(sc.idx_dead(0, kQsaLayers) == nullptr);
    EXPECT(sc.idx_block_pos(0, kQsaLayers) == nullptr);

    // 2. Production geometry and overflow checks purely via integer offset helpers.
    float f_dummy = 0.0f;
    int32_t i_dummy = 0;
    sk::SlotSidecarPoolDesc prod{};
    prod.ple_hist_base = &f_dummy;
    prod.idx_tail_base = &f_dummy;
    prod.idx_dead_base = &f_dummy;
    prod.idx_block_pos_base = &i_dummy;
    prod.ple_layer_stride_floats = 256u;
    prod.ple_slot_stride_floats = 40ull * 256ull;
    prod.idx_tail_layer_stride = 384u;
    prod.idx_tail_slot_stride = 10ull * 384ull;
    prod.idx_dead_layer_stride = 128u;
    prod.idx_dead_slot_stride = 10ull * 128ull;
    prod.idx_block_pos_layer_stride = 1u;
    prod.idx_block_pos_slot_stride = 10ull;
    prod.max_slots = 32;
    prod.n_ple_layers = 40;
    prod.n_qsa_layers = 10;

    EXPECT(prod.valid());
    uint64_t off = 0ull;
    EXPECT(prod.ple_hist_offset(31, 39, off) && off == 31ull * 40ull * 256ull + 39ull * 256ull);
    EXPECT(prod.idx_tail_offset(31, 9, off) && off == 31ull * 3840ull + 9ull * 384ull);
    EXPECT(prod.idx_dead_offset(31, 9, off) && off == 31ull * 1280ull + 9ull * 128ull);
    EXPECT(prod.idx_block_pos_offset(31, 9, off) && off == 31ull * 10ull + 9ull);
    EXPECT(!prod.ple_hist_offset(32, 0, off));
    EXPECT(!prod.idx_tail_offset(0, 10, off));

    // Overflow counterexample: 3 PLE slots with stride 2^63 floats wraps element offset to 0.
    auto ov_ple = prod;
    ov_ple.max_slots = 3;
    ov_ple.ple_slot_stride_floats = 1ull << 63;
    EXPECT(!ov_ple.valid());
    EXPECT(!ov_ple.ple_hist_offset(2, 0, off));

    auto ov_bpos = prod;
    ov_bpos.max_slots = 3;
    ov_bpos.idx_block_pos_slot_stride = 1ull << 62;
    EXPECT(!ov_bpos.valid());
    EXPECT(!ov_bpos.idx_block_pos_offset(2, 0, off));

    auto bad = prod;
    bad.idx_tail_slot_stride = 9ull * 384ull;
    EXPECT(!bad.valid());

    bad = prod;
    bad.idx_block_pos_base = nullptr;
    EXPECT(!bad.valid());
}

void test_paged_kv_layer_desc() {
    std::vector<int8_t> k_buf(64, 0), v_buf(64, 0);
    std::vector<uint16_t> ks_buf(16, 0), vs_buf(16, 0);

    // Test both P=4 (V1) and P=16 (V2).
    for (int page_size : {4, 16}) {
        constexpr int kMaxSlots = 4;
        constexpr int kPtStride = 8;
        constexpr int kPhysPages = 32;
        std::vector<int32_t> pt(kMaxSlots * kPtStride, static_cast<int32_t>(sm::kPageUnmapped));

        // Slot 1: lp 0 -> phys 7, lp 1 -> kPageUnmapped, lp 2 -> PinnedHost page 0,
        //         lp 3 -> kPageLoading, lp 4 -> OOB phys 32, lp 5 -> phys 11.
        pt[1 * kPtStride + 0] = 7;
        pt[1 * kPtStride + 1] = static_cast<int32_t>(sm::kPageUnmapped);
        pt[1 * kPtStride + 2] = sm::page_id(sm::LocationTag::PinnedHost, 0u);
        pt[1 * kPtStride + 3] = sm::kPageLoading;
        pt[1 * kPtStride + 4] = kPhysPages;  // OOB
        pt[1 * kPtStride + 5] = 11;

        sk::PagedKvLayerDesc layer{};
        layer.k_pool = k_buf.data();
        layer.v_pool = v_buf.data();
        layer.k_scale = ks_buf.data();
        layer.v_scale = vs_buf.data();
        layer.page_tables = pt.data();
        layer.max_slots = kMaxSlots;
        layer.page_table_stride = kPtStride;
        layer.num_phys_pages = kPhysPages;
        layer.page_size = page_size;
        layer.n_head_kv = 2;
        layer.head_dim = 256;
        layer.kv_format = sk::kBatchKvInt8;
        layer.flags = (page_size == 16) ? sk::kPagedKvFlagV2 : sk::kPagedKvFlagNone;

        EXPECT(layer.valid());
        EXPECT(layer.layout().cells() == page_size);
        EXPECT(layer.layout().shift() == (page_size == 16 ? 2 : 0));

        // Masked read resolution vs mandatory VRAM write resolution.
        int32_t row = -99;
        uint32_t err = 99u;
        const int cell0 = 3;
        EXPECT(layer.resolve_cell_row(1, 1, cell0, row, err));
        EXPECT(err == sk::kBatchErrOk);
        EXPECT(row == (7 * 2 + 1) * page_size + (cell0 % page_size));

        EXPECT(layer.resolve_write_row(1, 1, cell0, row, err));
        EXPECT(err == sk::kBatchErrOk);
        EXPECT(row == (7 * 2 + 1) * page_size + (cell0 % page_size));

        // Explicit kPageUnmapped: masked for reads, rejected (kBatchErrUnmapped) for writes.
        EXPECT(layer.resolve_cell_row(1, 0, page_size * 1 + 1, row, err));
        EXPECT(err == sk::kBatchErrOk && row == -1);
        EXPECT(!layer.resolve_write_row(1, 0, page_size * 1 + 1, row, err));
        EXPECT(err == sk::kBatchErrUnmapped && row == -1);

        // PinnedHost page 0 (0x80000000): masked for reads, rejected (kBatchErrNotResident) for writes.
        EXPECT(static_cast<uint32_t>(pt[1 * kPtStride + 2]) == 0x80000000u);
        EXPECT(!sm::device_page(pt[1 * kPtStride + 2]));
        EXPECT(layer.resolve_cell_row(1, 0, page_size * 2 + 0, row, err));
        EXPECT(err == sk::kBatchErrOk && row == -1);
        EXPECT(!layer.resolve_write_row(1, 0, page_size * 2 + 0, row, err));
        EXPECT(err == sk::kBatchErrNotResident && row == -1);

        // Loading sentinel (-2): masked for reads, rejected (kBatchErrNotResident) for writes.
        EXPECT(layer.resolve_cell_row(1, 0, page_size * 3 + 0, row, err));
        EXPECT(err == sk::kBatchErrOk && row == -1);
        EXPECT(!layer.resolve_write_row(1, 0, page_size * 3 + 0, row, err));
        EXPECT(err == sk::kBatchErrNotResident && row == -1);

        // Out-of-bounds physical page -> kBatchErrBounds for both read and write.
        EXPECT(!layer.resolve_cell_row(1, 0, page_size * 4 + 0, row, err));
        EXPECT(err == sk::kBatchErrBounds && row == -1);
        EXPECT(!layer.resolve_write_row(1, 0, page_size * 4 + 0, row, err));
        EXPECT(err == sk::kBatchErrBounds && row == -1);

        // OOB logical page / slot / kvh / negative cell -> kBatchErrBounds.
        EXPECT(!layer.resolve_cell_row(1, 0, page_size * kPtStride, row, err));
        EXPECT(err == sk::kBatchErrBounds);
        EXPECT(!layer.resolve_cell_row(4, 0, 0, row, err));
        EXPECT(err == sk::kBatchErrBounds);
        EXPECT(!layer.resolve_cell_row(1, 2, 0, row, err));
        EXPECT(err == sk::kBatchErrBounds);
        EXPECT(!layer.resolve_cell_row(1, 0, -1, row, err));
        EXPECT(err == sk::kBatchErrBounds);

        // Indexer quartet resolution for both P=4 (shift=0) and P=16 (shift=2).
        if (page_size == 4) {
            EXPECT(layer.resolve_quartet_row(1, 0) == 7);
            EXPECT(layer.resolve_quartet_row(1, 1) == sm::kUnmappedId);
            EXPECT(layer.resolve_quartet_row(1, 2) == sm::kUnmappedId);
            EXPECT(layer.resolve_quartet_row(1, 4) == sm::kUnmappedId);
            EXPECT(layer.resolve_quartet_row(1, 5) == 11);
        } else {
            EXPECT(layer.resolve_quartet_row(1, 0) == (7 << 2) + 0);
            EXPECT(layer.resolve_quartet_row(1, 3) == (7 << 2) + 3);
            EXPECT(layer.resolve_quartet_row(1, 4) == sm::kUnmappedId);
            EXPECT(layer.resolve_quartet_row(1, 8) == sm::kUnmappedId);
            EXPECT(layer.resolve_quartet_row(1, 16) == sm::kUnmappedId);
            EXPECT(layer.resolve_quartet_row(1, 20) == (11 << 2) + 0);
            EXPECT(layer.resolve_quartet_row(1, 23) == (11 << 2) + 3);
        }

        // Overflow counterexamples:
        // (a) page_size=16, num_phys_pages=2^30, n_head_kv=2^30 wraps u64 product to 0.
        auto ov_pages = layer;
        ov_pages.page_size = 16;
        ov_pages.num_phys_pages = 1 << 30;
        ov_pages.n_head_kv = 1 << 30;
        EXPECT(!ov_pages.valid());

        // (b) n_head_kv=2, head_dim=2^30 overflows signed 32-bit row width.
        auto ov_hd = layer;
        ov_hd.n_head_kv = 2;
        ov_hd.head_dim = 1 << 30;
        EXPECT(!ov_hd.valid());

        // Format / scale checks.
        auto fp16_layer = layer;
        fp16_layer.kv_format = sk::kBatchKvFp16;
        fp16_layer.k_scale = nullptr;
        fp16_layer.v_scale = nullptr;
        EXPECT(fp16_layer.valid());

        auto bad_i8 = layer;
        bad_i8.k_scale = nullptr;
        EXPECT(!bad_i8.valid());

        auto bad_ps = layer;
        bad_ps.page_size = 8;
        EXPECT(!bad_ps.valid());
    }
}

void test_batch_step_desc_validation() {
    uint32_t err_word = 0u;
    sk::BatchStepDesc step{};
    step.abi_version = sk::kBatchStepDescAbiVersion;
    step.t_bucket = 32;
    step.num_runs = 3;
    step.num_rows = 5;
    step.dev_err = &err_word;

    // Run 0: w=1 AR self-commit on slot 2, row 0.
    step.runs[0].first_row = 0;
    step.runs[0].row_count = 1;
    step.runs[0].slot_id = 2;
    step.runs[0].epoch = 10u;
    step.runs[0].keep = 1;
    step.runs[0].self_commit_flag = sk::kRunFlagValid | sk::kRunFlagSelfCommit;

    // Run 1: w=4 speculative verify on slot 5, rows 1..4.
    step.runs[1].first_row = 1;
    step.runs[1].row_count = 4;
    step.runs[1].slot_id = 5;
    step.runs[1].epoch = 11u;
    step.runs[1].keep = 3;
    step.runs[1].self_commit_flag = sk::kRunFlagValid;

    // Run 2: inactive padded run.
    step.runs[2].self_commit_flag = sk::kRunFlagNone;

    step.rows[0] = {0, 100, 101, 1u};
    for (int j = 0; j < 4; ++j) {
        step.rows[1 + j] = {1, 200 + j, 201 + j, 1u};
    }
    // Padded rows 5..31 keep valid_mask = 0 even with sentinel negative fields.
    step.rows[5] = {-1, -99, -99, 0u};

    EXPECT(sk::batch_step_desc_validate_structure(step, 32, 2051) == sk::kBatchErrOk);

    // Legal gap between active runs (row 1 padded, run 1 starts at row 2).
    {
        sk::BatchStepDesc gapped{};
        gapped.abi_version = sk::kBatchStepDescAbiVersion;
        gapped.t_bucket = 8;
        gapped.num_runs = 2;
        gapped.num_rows = 3;
        gapped.dev_err = &err_word;
        gapped.runs[0] = {0, 1, 2, 1u, 1, sk::kRunFlagValid | sk::kRunFlagSelfCommit, nullptr};
        gapped.runs[1] = {2, 2, 5, 1u, 2, sk::kRunFlagValid, nullptr};
        gapped.rows[0] = {0, 10, 11, 1u};
        gapped.rows[1] = {-1, -1, -1, 0u};  // legal gap
        gapped.rows[2] = {1, 20, 21, 1u};
        gapped.rows[3] = {1, 21, 22, 1u};
        EXPECT(sk::batch_step_desc_validate_structure(gapped, 32, 2051) == sk::kBatchErrOk);
    }

    // Null dev_err rejected (mandatory device status word).
    {
        auto bad = step;
        bad.dev_err = nullptr;
        EXPECT(sk::batch_step_desc_validate_structure(bad, 32, 2051) == sk::kBatchErrNullPtr);
    }

    // Hole inside active run rejected: bucket 2, run [0,2), row 0 active, row 1 padded, num_rows=1.
    {
        sk::BatchStepDesc hole{};
        hole.abi_version = sk::kBatchStepDescAbiVersion;
        hole.t_bucket = 2;
        hole.num_runs = 1;
        hole.num_rows = 1;
        hole.dev_err = &err_word;
        hole.runs[0] = {0, 2, 0, 0u, 2, sk::kRunFlagValid, nullptr};
        hole.rows[0] = {0, 0, 1, 1u};
        hole.rows[1] = {-1, 0, 0, 0u};
        EXPECT(sk::batch_step_desc_validate_structure(hole, 32, 2051) == sk::kBatchErrBounds);
    }

    // Overlapping active runs rejected: [0,2) and [1,2) on distinct slots.
    {
        sk::BatchStepDesc ov{};
        ov.abi_version = sk::kBatchStepDescAbiVersion;
        ov.t_bucket = 3;
        ov.num_runs = 2;
        ov.num_rows = 2;
        ov.dev_err = &err_word;
        ov.runs[0] = {0, 2, 0, 0u, 1, sk::kRunFlagValid, nullptr};
        ov.runs[1] = {1, 2, 1, 0u, 1, sk::kRunFlagValid, nullptr};
        ov.rows[0] = {0, 0, 1, 1u};
        ov.rows[1] = {1, 0, 1, 1u};
        EXPECT(sk::batch_step_desc_validate_structure(ov, 32, 2051) == sk::kBatchErrInvalidArg);
    }

    // Duplicate logical_pos within a contiguous run rejected.
    {
        auto bad = step;
        bad.rows[2].logical_pos = bad.rows[1].logical_pos;
        EXPECT(sk::batch_step_desc_validate_structure(bad, 32, 2051) == sk::kBatchErrInvalidArg);
    }

    // Causal frontier exceeded (pos = 0, causal_len = 2) rejected.
    {
        auto bad = step;
        bad.rows[0].logical_pos = 0;
        bad.rows[0].causal_len = 2;
        EXPECT(sk::batch_step_desc_validate_structure(bad, 32, 2051) == sk::kBatchErrBounds);
    }

    // Self-commit anchor with inline keep == 0 rejected.
    {
        auto bad = step;
        bad.runs[0].keep = 0;
        EXPECT(sk::batch_step_desc_validate_structure(bad, 32, 2051) == sk::kBatchErrInvalidArg);
    }

    // Eager non-power-of-two t_bucket in 1..32 is valid.
    auto eager9 = step;
    eager9.t_bucket = 9;
    EXPECT(sk::batch_step_desc_validate_structure(eager9, 32, 2051) == sk::kBatchErrOk);

    // Bad ABI version.
    auto bad = step;
    bad.abi_version = 99u;
    EXPECT(sk::batch_step_desc_validate_structure(bad, 32, 2051) == sk::kBatchErrInvalidArg);

    // OOB t_bucket.
    bad = step;
    bad.t_bucket = 33;
    EXPECT(sk::batch_step_desc_validate_structure(bad, 32, 2051) == sk::kBatchErrBounds);

    // Self-commit with row_count > 1 rejected.
    bad = step;
    bad.runs[1].self_commit_flag |= sk::kRunFlagSelfCommit;
    EXPECT(sk::batch_step_desc_validate_structure(bad, 32, 2051) == sk::kBatchErrInvalidArg);

    // kRunFlagUseKeepPtr with null keep_dev rejected.
    bad = step;
    bad.runs[1].self_commit_flag |= sk::kRunFlagUseKeepPtr;
    bad.runs[1].keep_dev = nullptr;
    EXPECT(sk::batch_step_desc_validate_structure(bad, 32, 2051) == sk::kBatchErrNullPtr);

    // keep > row_count rejected.
    bad = step;
    bad.runs[1].keep = 5;
    EXPECT(sk::batch_step_desc_validate_structure(bad, 32, 2051) == sk::kBatchErrBounds);

    // Duplicate active slot_id rejected.
    bad = step;
    bad.runs[2].first_row = 5;
    bad.runs[2].row_count = 1;
    bad.runs[2].slot_id = 2;  // duplicates run 0
    bad.runs[2].keep = 1;
    bad.runs[2].self_commit_flag = sk::kRunFlagValid;
    bad.rows[5] = {2, 300, 301, 1u};
    bad.num_rows = 6;
    EXPECT(sk::batch_step_desc_validate_structure(bad, 32, 2051) == sk::kBatchErrInvalidArg);

    // Row outside owner's [first_row, first_row + row_count).
    bad = step;
    bad.rows[0].run_idx = 1;
    EXPECT(sk::batch_step_desc_validate_structure(bad, 32, 2051) == sk::kBatchErrBounds);

    // causal_len > max_cap rejected.
    bad = step;
    bad.rows[1].logical_pos = 3000;
    bad.rows[1].causal_len = 2052;
    bad.rows[2].logical_pos = 3001;
    bad.rows[3].logical_pos = 3002;
    bad.rows[4].logical_pos = 3003;
    EXPECT(sk::batch_step_desc_validate_structure(bad, 32, 2051) == sk::kBatchErrBounds);

    // Active row count mismatch.
    bad = step;
    bad.num_rows = 4;
    EXPECT(sk::batch_step_desc_validate_structure(bad, 32, 2051) == sk::kBatchErrBounds);

    // OOB slot_id.
    bad = step;
    bad.runs[0].slot_id = 32;
    EXPECT(sk::batch_step_desc_validate_structure(bad, 32, 2051) == sk::kBatchErrBounds);
}

void test_kv_append_desc_layout() {
    sk::KvAppendDesc d{};
    EXPECT(sizeof(d) == 112);
    EXPECT(alignof(sk::KvAppendDesc) == 16);
    EXPECT(sk::kKvAppendWideMaxDescs == 512);
    EXPECT(d.flags == sk::kKvAppendFlagValid);
    EXPECT((d.flags & sk::kKvAppendFlagAllowSkip) == 0u);
}

void test_attn_wide_sizing_ubsan() {
    sk::QsaShapes qs{};
    qs.n_head = 16;
    qs.n_head_kv = 2;
    qs.head_dim = 256;
    qs.page_size = 4;
    qs.idx_top_k = 2048;
    qs.idx_block = 4;

    // Extreme arguments must return 0 cleanly with zero signed overflow under UBSan.
    EXPECT(sk::qsa_decode_attn_wide_splits_checked(INT64_MAX, 1) == 0);
    EXPECT(sk::qsa_decode_attn_wide_splits_checked(1, INT_MAX) == 0);
    EXPECT(sk::qsa_decode_attn_wide_splits_checked(INT64_MIN, 1) == 0);
    EXPECT(sk::qsa_decode_attn_wide_splits_checked(1, INT_MIN) == 0);
    EXPECT(sk::qsa_decode_attn_wide_splits_checked(0, 1) == 0);
    EXPECT(sk::qsa_decode_attn_wide_splits_checked(64, 0) == 0);
    EXPECT(sk::qsa_decode_attn_wide_splits_checked(64, 33) == 0);
    EXPECT(sk::qsa_decode_attn_wide_splits_checked(64, 1, -1) == 0);
    EXPECT(sk::qsa_decode_attn_wide_splits_checked(sk::kQsaWideMaxCap + 1, 1) == 0);

    // Largest supported capacity.
    EXPECT(sk::qsa_decode_attn_wide_splits_checked(sk::kQsaWideMaxCap, 1) == 82);
    EXPECT(sk::qsa_decode_attn_wide_splits_checked(sk::kQsaWideMaxCap, 32) == 3);
    EXPECT(sk::qsa_decode_attn_wide_scratch_floats_checked(sk::kQsaWideMaxCap, qs, 32) ==
           3ull * 16ull * 258ull * 32ull);

    // Exact production bucket values and eager maximum.
    EXPECT(sk::qsa_decode_attn_wide_splits_checked(2051, 32) == 3);
    EXPECT(sk::qsa_decode_attn_wide_scratch_floats_checked(2051, qs, 32) * sizeof(float) == 1585152ull);
    EXPECT(sk::qsa_decode_attn_wide_splits_checked(2051, 27) == 4);
    EXPECT(sk::qsa_decode_attn_wide_scratch_floats_checked(2051, qs, 27) * sizeof(float) == 1783296ull);
    EXPECT(sk::qsa_decode_attn_wide_splits_checked(64, 32) == 1);
    EXPECT(sk::qsa_decode_attn_wide_scratch_floats_checked(64, qs, 32) == 0ull);
    EXPECT(sk::qsa_decode_attn_wide_splits_checked(2051, 32, 1) == 1);
    EXPECT(sk::qsa_decode_attn_wide_scratch_floats_checked(2051, qs, 32, 1) == 0ull);

    // Extreme scratch shape overflow returns 0 safely.
    sk::QsaShapes huge = qs;
    huge.n_head = INT32_MAX;
    huge.head_dim = INT32_MAX;
    EXPECT(sk::qsa_decode_attn_wide_scratch_floats_checked(2051, huge, 32) == 0ull);
    EXPECT(sk::qsa_decode_attn_wide_scratch_floats_checked(INT64_MAX, qs, 1) == 0ull);
    EXPECT(sk::qsa_decode_attn_wide_scratch_floats_checked(1, qs, INT_MAX) == 0ull);
}

void test_gdn_snapshot_sizing() {
    float dummy = 0.0f;
    sk::GdnPoolDesc pool{};
    pool.base = &dummy;
    pool.conv_offset_floats = sk::kGdnQ4LiteConvOffFloats;
    pool.layer_stride_floats = sk::kGdnQ4LiteLayerFloats;
    pool.n_gdn_layers = sk::kGdnQ4LiteLayers;
    pool.slot_stride_floats = sk::kGdnQ4LiteSlotFloats;
    pool.max_slots = 32;
    pool.conv_channels = 8192;
    pool.h_k = 16;
    pool.h_v = 32;
    pool.flags = sk::kGdnPoolFlagFp32;
    pool.total_floats = 32ull * sk::kGdnQ4LiteSlotFloats;

    EXPECT(sk::gdn_self_commit_snapshot_floats(pool, 4, 2) == 8ull * sk::kGdnQ4LiteLayerFloats);
    EXPECT(sk::gdn_self_commit_snapshot_floats(pool, 0, 2) == 0ull);
    EXPECT(sk::gdn_self_commit_snapshot_floats(pool, 33, 2) == 0ull);
    EXPECT(sk::gdn_self_commit_snapshot_floats(pool, 4, 31) == 0ull);

    auto bad = pool;
    bad.flags = sk::kGdnPoolFlagBf16;
    EXPECT(sk::gdn_self_commit_snapshot_floats(bad, 4, 2) == 0ull);
}

}  // namespace

int main() {
    test_abi_layout_and_constants();
    test_gdn_pool_desc();
    test_slot_sidecar_pool_desc();
    test_paged_kv_layer_desc();
    test_batch_step_desc_validation();
    test_kv_append_desc_layout();
    test_attn_wide_sizing_ubsan();
    test_gdn_snapshot_sizing();

    if (g_failures != 0) {
        std::fprintf(stderr, "batch_step_desc_host_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("batch_step_desc_host_test: ALL CHECKS PASSED");
    return 0;
}
