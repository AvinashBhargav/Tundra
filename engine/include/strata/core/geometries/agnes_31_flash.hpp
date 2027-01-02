// SPDX-License-Identifier: MIT
// include/strata/core/geometries/agnes_31_flash.hpp - Agnes-3.1-Flash (42B MoE + 20.5B PLE):
// hidden 2048, 48 layers (36 GDN + 12 QSA), 16:2 attn heads, 32 GDN value heads,
// 256 experts top-8, ff 512, hc=4, hc low rank 256, 1 in-file MTP layer (blk.48).
#pragma once

namespace strata::core {

inline constexpr const char* kGeometryName = "agnes_31_flash";
inline constexpr ModelGeometry kCompiledGeometry = [] {
    ModelGeometry g;
    g.n_embd = 2048;
    g.n_layers = 48;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.ssm_v_heads = 32;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_state_size * g.ssm_v_heads;
    g.ssm_value_dim = g.ssm_state_size * g.ssm_v_heads;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_ff = 512;
    g.n_ff_shexp = 512;
    // Agnes-3.1-Flash ships its single MTP layer inside the model file as blk.48 (nextn_predict_layers=1).
    // The trunk is 48 layers; the MTP block is loaded separately or extracted to an rt/ pack.
    g.n_mtp_layers = 1;
    return g;
}();

}  // namespace strata::core
