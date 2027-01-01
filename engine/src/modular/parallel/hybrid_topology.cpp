// SPDX-License-Identifier: MIT
#include "tundra/core/execution_config.hpp"
#include "tundra/parallel/parallel_engine.hpp"
#include "tundra/parallel/ep_dispatch.cuh"
#include "strata/mgpu/placement.hpp"
#include "../../comm/uniep.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace tundra::parallel {
Topology::Topology(const core::ExecutionConfig& c) : tp_(c.tp_degree), ep_(c.ep_degree) {
    auto degree = [](int n) { return n == 1 || n == 2 || n == 4; };
    if (!degree(tp_) || !degree(ep_)) throw std::invalid_argument("invalid TP/EP degree");
    using Mode = core::ParallelMode;
    if ((c.parallel_mode == Mode::TP && ep_ != 1) ||
        (c.parallel_mode == Mode::EP && tp_ != 1) ||
        (c.parallel_mode == Mode::Single && (tp_ != 1 || ep_ != 1)))
        throw std::invalid_argument("parallel mode disagrees with TP/EP degrees");
    const int grid = tp_ * ep_, shared = std::max(tp_,ep_);
    world_ = grid <= 4 ? grid : shared;
    if (!c.device_ids.empty()) {
        if (c.device_ids.size() == size_t(shared)) world_ = shared;
        if (c.device_ids.size() != size_t(world_)) throw std::invalid_argument("wrong GPU count");
    }
    for (int i = 0; i < world_; ++i) {
        const int id = c.device_ids.empty() ? i : c.device_ids[i];
        if (id < 0 || std::find(devices_.begin(),devices_.begin()+i,id) != devices_.begin()+i)
            throw std::invalid_argument("invalid or duplicate CUDA device");
        devices_[i] = id;
    }
}

int Topology::device(int r) const {
    if (r < 0 || r >= world_) throw std::out_of_range("parallel rank");
    return devices_[r];
}

RankGroup Topology::tp_group(int r) const {
    device(r);
    RankGroup group{tp_,{}};
    for (int i=0; i<tp_; ++i) group.rank[i] = r - r%tp_ + i;
    return group;
}

RankGroup Topology::ep_group(int r) const {
    device(r);
    RankGroup group{ep_,{}};
    const int stride = world_/ep_;
    for (int i=0; i<ep_; ++i) group.rank[i] = r%stride + i*stride;
    return group;
}

ExpertMap expert_map(const int* owners, const int* slots, int experts) {
    if (experts<1 || !owners) throw std::invalid_argument("empty split ownership");
    ExpertMap result;
    int next[5]{};
    for (int i=0; i<experts; ++i) {
        const int r=owners[i];
        if (r < -1 || r >= 4 || (slots && slots[i]<0)) throw std::invalid_argument("invalid split owner");
        result.push_back({r,slots ? slots[i] : next[r+1]++});
    }
    return result;
}

ExpertMap expert_map(const strata::mgpu::Placement& p, int layer, int experts) {
    return expert_map(p,layer,experts,{4,{0,1,2,3}});
}

ExpertMap expert_map(const strata::mgpu::Placement& p, int layer, int experts, RankGroup group) {
    using Tier = strata::mgpu::Tier;
    if (!p.ok || layer<0 || experts<=0 || size_t(layer)>=p.tier_of.size()/experts ||
        (group.size!=1 && group.size!=2 && group.size!=4))
        throw std::invalid_argument("invalid placement layer");
    std::vector<int> ranks(experts);
    for (int i=0; i<experts; ++i) {
        const auto& t=p.tiers.at(p.tier_of[size_t(layer)*experts+i]);
        const bool gpu=t.kind==Tier::Primary || t.kind==Tier::Peer;
        if (!gpu) { ranks[i]=-1; continue; }
        auto end=group.rank.begin()+group.size;
        auto it=std::find(group.rank.begin(),end,t.device);
        if (t.device<0 || it==end) throw std::invalid_argument("placement outside EP group");
        ranks[i]=int(it-group.rank.begin());
    }
    return expert_map(ranks.data(),nullptr,experts);
}

ExpertMap expert_map(const strata::comm::uniep::Placement& p) {
    if (p.n_expert<=0 || p.n_rank<1 || p.n_rank>4 || p.rank_of.size()!=size_t(p.n_expert) ||
        p.rank_of.size()!=p.local_of.size()) throw std::invalid_argument("invalid expert placement");
    ExpertMap result;
    for (int i=0; i<p.n_expert; ++i) {
        if (p.rank_of[i]<0 || p.rank_of[i]>=p.n_rank || p.local_of[i]<0)
            throw std::invalid_argument("invalid expert slot");
        result.push_back({p.rank_of[i],p.local_of[i]});
    }
    return result;
}
} // namespace tundra::parallel
