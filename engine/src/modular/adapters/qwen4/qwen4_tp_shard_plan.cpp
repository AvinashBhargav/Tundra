// SPDX-License-Identifier: MIT
#include "qwen4_adapter.hpp"

#include <algorithm>
#include <stdexcept>

namespace tundra::adapters {

bool Qwen4ShardPlan::full_attention(int layer) const {
    if (layer < 0 || layer >= layers) throw std::out_of_range("Qwen4 layer");
    return layer % 4 == 3;
}

int Qwen4ShardPlan::state_ordinal(int layer) const {
    return full_attention(layer) ? layer / 4 : layer - layer / 4;
}

int Qwen4ShardPlan::expert_owner(int expert) const {
    if (expert < 0 || expert >= experts) throw std::out_of_range("Qwen4 expert");
    return expert / expert_range.count;
}

Qwen4ShardPlan qwen4_tp_shard_plan(Qwen4Shape shape, int tp, int ep, int t, int e, GdnOrder order) {
    const auto degree = [](int n) { return n == 1 || n == 2 || n == 4; };
    if (!degree(tp) || !degree(ep) || t < 0 || t >= tp || e < 0 || e >= ep)
        throw std::invalid_argument("Qwen4: invalid TP/EP rank or degree");
    const bool lite_width = shape == Qwen4Shape::Lite || shape == Qwen4Shape::AgnesFlash;
    const int val = lite_width ? 32 : 48;
    constexpr int keys = 16, dim = 128, history = 4 - 1;
    Qwen4ShardPlan p{};
    p.layers = shape == Qwen4Shape::Lite ? 40 : 48;
    p.experts = lite_width ? 256 : 512;
    p.top_k = lite_width ? 8 : 10;
    p.hidden = lite_width ? 2048 : 2560;
    p.tp = tp;
    p.ep = ep;
    auto split = [=](int n) { return Qwen4Range{t * (n / tp), n / tp}; };
    p.query = split(lite_width ? 16 : 24);
    p.index_query = split(4);
    // Two GQA KV heads: TP4 shares KV0 between ranks 0/1 and KV1 between 2/3.
    p.kv_replicas = std::max(1, tp / 2);
    p.kv = {t / p.kv_replicas, std::max(1, 2 / tp)};
    p.expert_range = {e * (p.experts / ep), p.experts / ep};
    p.ffn = split(lite_width ? 512 : 640);
    p.keys = split(keys);
    p.state_stride = val * dim;
    p.q_history = {p.keys.first * dim * history, p.keys.count * dim * history};
    p.k_history = {keys * dim * history + p.q_history.first, p.q_history.count};
    // GGUF converters tile V by K. Native Q4 files repeat-interleave V.
    // Never split a value head away from the Q/K pair its recurrence reads.
    auto append = [&](Qwen4Range v) {
        Qwen4Range rows{v.first * dim, v.count * dim};
        p.gdn.push_back({v, rows, rows, {(2 * keys * dim + rows.first) * history, rows.count * history}});
    };
    if (order == GdnOrder::Grouped || tp == 1) append(split(val));
    else for (int tile = 0; tile < val / keys; ++tile)
        append({tile * keys + p.keys.first, p.keys.count});
    return p;
}

} // namespace tundra::adapters
