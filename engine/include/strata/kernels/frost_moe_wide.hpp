// SPDX-License-Identifier: MIT
#pragma once

#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/route_plan_wide.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

// Explicit activation layout tag reconciling verify (72 B / K64: two 36 B
// Q8_1 blocks with FP16 scales) vs prompt (80 B / K64: 64 codes + FP32
// {d0, d1, s0, s1}) so mixed and wide batches never misaddress.
enum class FrostActFormat : int {
    kQ8_1_72B     = 0,  // 2 * 36 B per K64 -> 2304 B per row at K = 2048
    kPromptNat80B = 1,  // 80 B per K64     -> 2560 B per row at K = 2048
};

struct FrostActView {
    const void* data         = nullptr;
    FrostActFormat format    = FrostActFormat::kQ8_1_72B;
    int64_t row_stride_bytes = 0;
    int64_t rows             = 0;
};

inline constexpr bool frost_act_format_valid(FrostActFormat fmt) noexcept {
    return fmt == FrostActFormat::kQ8_1_72B || fmt == FrostActFormat::kPromptNat80B;
}

inline constexpr int64_t frost_act_k64_bytes(FrostActFormat fmt) noexcept {
    if (fmt == FrostActFormat::kQ8_1_72B) return 72;
    if (fmt == FrostActFormat::kPromptNat80B) return 80;
    return 0;
}

inline constexpr uint32_t frost_act_format_flag(FrostActFormat fmt) noexcept {
    if (fmt == FrostActFormat::kQ8_1_72B) return kWorklistActFormat72B;
    if (fmt == FrostActFormat::kPromptNat80B) return kWorklistActFormat80B;
    return 0u;
}

inline constexpr int64_t frost_act_row_bytes(FrostActFormat fmt, int64_t n_embd = 2048) noexcept {
    const int64_t k64 = frost_act_k64_bytes(fmt);
    return (k64 > 0 && n_embd > 0 && (n_embd % 64) == 0) ? (n_embd / 64) * k64 : 0;
}

inline bool frost_act_view_valid(const FrostActView& v, int64_t n_embd = 2048) noexcept {
    if (!frost_act_format_valid(v.format)) return false;
    const int64_t expect = frost_act_row_bytes(v.format, n_embd);
    if (expect <= 0 || v.rows < 0 || v.row_stride_bytes != expect) return false;
    if (v.rows > 0 && v.data == nullptr) return false;
    if (v.data != nullptr) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(v.data);
        const uintptr_t align_mask =
            (v.format == FrostActFormat::kPromptNat80B) ? uintptr_t(15u) : uintptr_t(3u);
        if ((addr & align_mask) != 0u) return false;
    }
    return true;
}

// Preference flag for callers choosing between legacy Split=4 (native_expert_grouped)
// and direct wide Split=1 execution (route_plan_wide + frost_moe_wide):
//   - frost_set_exact_batch_parity / STRATA_EXACT_BATCH_PARITY=1 requests Split=4
//     K-order parity across batch sizes.
//   - Legacy native_expert_grouped always runs the unmodified Split=4 path.
//   - Direct frost_moe_wide always dispatches Split=1 and has no Split=4 fallback.
void frost_set_exact_batch_parity(bool on) noexcept;
bool frost_exact_batch_parity() noexcept;

// Scratch bytes needed by frost_moe_wide for up to cap_entries routed entries:
//   gu [cap_entries, 1024] float + h [cap_entries, 8] Q8Blk (72 B).
size_t frost_moe_wide_scratch_bytes(int64_t cap_entries) noexcept;

// Unified typed activation producer (supports kQ8_1_72B and kPromptNat80B).
// kQ8_1_72B matches quantize_q8_1_rows byte-for-byte; kPromptNat80B matches
// strata::prefill::fused::quantize_act_native fast-math FTZ packing byte-for-byte.
// Rejects unknown format tags and misaligned buffers (16 B for 80 B, 4 B for 72 B).
// Guards on dev_err != nullptr && *dev_err != 0 before touching any memory.
void frost_quantize_act(const float* x, int64_t n_rows, int64_t n_cols,
                        FrostActFormat fmt, void* out, void* stream,
                        const uint32_t* dev_err = nullptr);

// Execute wide Split=1 FROST MoE (Gate/Up + frost_swiglu_tiled + Down) over a
// FrostWorklist produced by route_plan_wide_launch or plan_worklist_from_ids_launch.
// Validates canonical layout offsets on host and validates header capacity,
// validated blob extent (hdr->blob_bytes >= layout.bytes), policy flags, bound
// activation format, and hdr->n_tok <= act.rows on device before any product bin
// executes; fails closed into hdr->err, dev_err, and optional host_plan_err.
void frost_moe_wide(const NativeExpertLayout& layout,
                    void* worklist_buf, int cap_tok,
                    const FrostActView& act,
                    void* scratch, float* parts_out,
                    void* stream,
                    uint32_t* dev_err = nullptr,
                    FrostWidePolicy policy = FrostWidePolicy::kAuto,
                    uint32_t* host_plan_err = nullptr);

// Deterministic FP32 weighted MoE combine over [n_tok, topk=8, hidden=2048]
// with graph-safe *err guard. When hdr != nullptr, reads active token count
// from hdr->n_tok (clamped against [0, n_tok_cap]) and checks hdr->err != 0.
void frost_moe_combine_wide(const float* parts, const float* weights,
                            const float* shared, const float* shared_gate,
                            float* output, int64_t n_embd, int n_tok_cap,
                            void* stream,
                            const FrostWorklistHeader* hdr = nullptr,
                            const uint32_t* dev_err = nullptr);

}  // namespace strata::kernels
