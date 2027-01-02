// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
namespace strata::operations { struct SelectorOp; }

namespace strata::core { struct SessionState; class WeightTable; }
namespace tundra::frost {
struct Prompt {
    int layer, rows, position;
    float *residual, *block, *mixed, *inject;
    uint16_t *bf, *half;
    int* steps;
    const float* ple;
    void *gemm, *scratch;
    uint64_t bytes;
    float *tap{}, *land{};
    int tap_first{}, tap_rows{}, tap_width{}, land_first{}, land_rows{}, land_stride{};
    bool tap_inputs{};
    const strata::operations::SelectorOp* selector{};
};
// One arena is recycled in layer order. In the sharded mixer the scan
// occupies under 46 KiB/row. QSA additionally needs room for score tiles.
// Small tails and the replicated mixer keep the full HC fallback layout.
constexpr uint64_t prompt_scratch(uint64_t rows,bool sharded) {
    if(!sharded || rows<=2048) return rows*3*8192*4;
    const auto scan=rows*46080;
    const auto select=rows*37504+(40ull<<20);
    return scan>select?scan:select;
}
struct Window {
    int rows, max_rows;
    float *residual, *out, *inject, *snapshots, *keys, *tails;
    const int *steps, *mapped_steps, *mapped_tokens;
    const float* mapped_ple;
    const uint32_t* ready;
    bool fuse_head;
    bool self_commit{};
    const float* incoming{};
    float* outgoing{};
    float* taps[40]{};
    int tap_stride{};
    bool tap_inputs{};
};
// A prefix restoration may replace the state between windows. The canonical
// session image is the source for the first window following a discontinuity.
struct Recurrent {
    int64_t next=-1;
    virtual void bind(const strata::core::WeightTable&,strata::core::SessionState&,int)=0;
    virtual void checkpoint(const strata::core::SessionState&)=0;
    virtual void prompt(const Prompt&,void*)=0;
    virtual void window(const Window&,void*)=0;
    // Mirror the root verifier's independent solo graph variants.
    static constexpr int variants=8;
    static int key(bool ar_off,bool long_selection,bool full_logits) {
        return int(ar_off)*4+int(long_selection)*2+int(full_logits);
    }
    virtual void abort_capture() noexcept=0;
    virtual void invalidate() noexcept=0;
    virtual void instantiate(int,int)=0;
    virtual void launch(int,int,void*)=0;
    virtual bool full_head(const void*,const void*,int,int,const void*,float*,int,void*)=0;
    virtual void end_head(void*)=0;
    virtual void rollback(void*)=0;
    virtual void restore(const float* state,int stride,void* stream)=0;
    virtual void keep(const int* keep,const int* mapped,void* stream)=0;
};
inline Recurrent* recurrent=nullptr;
inline Recurrent* first_recurrent=nullptr;
// The split prefill worker runs concurrently with the first stage.
// Use the session range instead of a mutable current group.
inline Recurrent* stage_for(int64_t begin) {
    return begin == 0 && first_recurrent ? first_recurrent : recurrent;
}
} // namespace tundra::frost
