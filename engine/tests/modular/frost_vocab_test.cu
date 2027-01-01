// SPDX-License-Identifier: MIT
#include "../../src/q4_lite/frost_candidates.cuh"
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

int main() {
    using namespace tundra::frost;
    using strata::tp::check;
    constexpr int rows=8, vocab=248320, width=vocab/2;
    constexpr int workspace=rows*limit*((width+tile-1)/tile);
    std::vector<float> scores(rows*vocab), actual(rows*vocab), expected(rows*vocab,-FLT_MAX);
    std::vector<int> ids(vocab);
    std::mt19937 random(42);
    for(int row=0;row<rows;++row) {
        std::iota(ids.begin(),ids.end(),0);
        auto score=[&](int id)->float& { return scores[(id/width*rows+row)*width+id%width]; };
        for(int i:ids) score(i)=row==0?0.0f:float(random()%(row*127))-512.f;
        if(row==2) for(int i=width-45;i<width+45;++i) score(i)=1.e6f;
        if(row==3) score(vocab-1)=std::numeric_limits<float>::infinity();
        std::partial_sort(ids.begin(),ids.begin()+limit,ids.end(),[&](int a,int b) {
            return score(a)==score(b)?a<b:score(a)>score(b);
        });
        for(int i=0;i<limit;++i) expected[row*vocab+ids[i]]=score(ids[i]);
    }
    float *in{}, *out{};
    Candidate *tmp{}, *best[2]{};
    check(cudaMalloc(&in,scores.size()*sizeof(float)),"vocab scores");
    check(cudaMalloc(&out,actual.size()*sizeof(float)),"vocab output");
    check(cudaMalloc(&tmp,4*workspace*sizeof(Candidate)),"vocab workspace");
    check(cudaMemcpy(in,scores.data(),scores.size()*sizeof(float),cudaMemcpyHostToDevice),"vocab input");
    for(int i=0;i<2;++i) {
        auto* a=tmp+2*i*workspace;
        best[i]=select64(in+i*rows*width,a,a+workspace,width,i*width,rows,nullptr);
    }
    fill_logits<<<rows*vocab/256,256>>>(out,rows*vocab);
    merge_logits<<<rows,2*limit>>>(best[0],best[1],out,vocab);
    check(cudaMemcpy(actual.data(),out,actual.size()*sizeof(float),cudaMemcpyDeviceToHost),"vocab result");
    check(cudaFree(in),"free scores");
    check(cudaFree(out),"free logits");
    check(cudaFree(tmp),"free workspace");
    if (actual!=expected) return 1;
    std::puts("vocab=248320 T=8 top-64, ID ties, shard boundaries and nonfinite promotion ok");
    return 0;
}
