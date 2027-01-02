// SPDX-License-Identifier: MIT
#include "qwen4_adapter.hpp"
#include "../../src/q4_lite/frost_parallel.hpp"
#include "../../src/q4_lite/frost_recurrent.hpp"
#include "tundra/parallel/shard_plan.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace tundra::parallel;
using namespace tundra::adapters;

static void require(bool value) {
    if (!value) throw std::runtime_error("incorrect Qwen4 shard");
}
int main() {
    using tundra::frost::prompt_rows;
    using tundra::frost::select_pairs;
    require(select_pairs(true,true,false));
    require(select_pairs(true,false,true));
    require(!select_pairs(true,false,false));
    require(!select_pairs(false,true,true));
    require(prompt_rows(24000,false,false)==8192);
    require(prompt_rows(18000,false,false)==4096);
    require(prompt_rows(16384,false,false)==2048);
    require(prompt_rows(24000,true,false)==2048);
    require(prompt_rows(14000,false,true)==4096);
    require(prompt_rows(24000,true,true)==2048);
    require(prompt_rows(24000,false,true)==8192);
    using tundra::frost::prompt_scratch;
    require(prompt_scratch(2048,true)==(192ull<<20));
    require(prompt_scratch(4096,true)<=(192ull<<20));
    for (int rows : {2049,4096,8191,8192}) {
        const auto bytes=prompt_scratch(rows,true);
        require(bytes>=uint64_t(rows)*46080);
        require(bytes>=uint64_t(rows)*37504+(40ull<<20));
        require(bytes<prompt_scratch(rows,false));
    }
    for (int degree : {1,2,4}) {
        for (int rank=0;rank<degree;++rank) {
            size_t total=0;
            for (bool down : {false,true}) {
                const int type=down?161:160;
                const int tile=down?1184:960;
                const int rows=down?2048:512, cols=down?512:2048;
                const Axis axis=down?Axis::RowParallel:Axis::ColumnParallel;
                auto plan=ShardPlan::make(type,rows,cols,axis,rank,degree);
                require(plan.slice.first==size_t(512*rank/degree));
                require(plan.slice.count==size_t(512/degree));
                std::vector<uint8_t> src(512*tile), dst(512*tile/degree);
                for (size_t i=0;i<src.size();++i) src[i]=(i/tile+13*(i%tile))%251;
                require(copy_shard(dst.data(),dst.size(),src.data(),type,rows,cols,axis,plan.slice)==dst.size());
                require(plan.bytes==dst.size());
                total+=dst.size()*(down?1:2);
                for (int i=0;i<512/degree;++i) {
                    int q=4/degree;
                    int j=down?(i/q)*4+rank*q+i%q:rank*(512/degree)+i;
                    require(std::equal(dst.begin()+i*tile,dst.begin()+(i+1)*tile,src.begin()+j*tile));
                }
                try {
                    copy_shard(dst.data(),dst.size(),src.data(),type,rows,cols,axis,{1,1});
                    require(false);
                } catch(const std::invalid_argument&) {}
            }
            require(total*degree==1589248);
        }
        for (auto order : {GdnOrder::Tiled,GdnOrder::Grouped}) {
            for (int impulse=0;impulse<32;++impulse) {
                int value=0, query=0;
                for (int rank=0;rank<degree;++rank) {
                    const auto p=qwen4_tp_shard_plan(Qwen4Shape::Lite,degree,1,rank,0,order);
                    for (auto& g:p.gdn) if (g.values.contains(impulse)) {
                        ++value;
                        require(p.keys.contains(order==GdnOrder::Tiled ? impulse%16 : impulse/2));
                        require(g.state_row.contains(impulse*128));
                        require(g.conv_history.contains((4096+impulse*128)*3));
                    }
                    if (p.query.contains(impulse)) {
                        ++query;
                        require(p.kv.contains(impulse/8));
                    }
                }
                require(value==1 && query==(impulse<16));
            }
        }
        std::printf("tp=%d gate/up/down bytes and GDN/QSA head ownership ok\n",degree);
    }
}
