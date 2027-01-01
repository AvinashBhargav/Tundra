// SPDX-License-Identifier: MIT
#pragma once
#include <cub/block/block_radix_sort.cuh>
#include <cfloat>
#include <math_constants.h>
#include "strata/tp/comm.hpp"

namespace tundra::frost {
struct Candidate { float score; int id; };
constexpr int limit=64, tile=1024;

// Input tiles and all subsequent merge tiles are contiguous, so the stable
// descending sort resolves equal keys in ascending global vocabulary order.
// Promote nonfinite entries to ensure they reach the existing logits guard.
template<bool First>
__global__ void shortlist(const float* scores,const Candidate* in,int width,
                          int offset,Candidate* out) {
    using Sort=cub::BlockRadixSort<float,256,4,int>;
    __shared__ typename Sort::TempStorage tmp;
    float key[4];
    int id[4];
    const int row=blockIdx.y;
#pragma unroll
    for(int j=0;j<4;++j) {
        const int i=blockIdx.x*tile+threadIdx.x*4+j;
        Candidate x{-CUDART_INF_F,-1};
        if(i<width) {
            if constexpr (First) {
                float v=scores[row*width+i];
                x={isfinite(v)?v:CUDART_INF_F,offset+i};
            } else x=in[row*width+i];
        }
        key[j]=x.score;
        id[j]=x.id;
    }
    Sort(tmp).SortDescending(key,id);
    if(threadIdx.x<limit/4) {
        const int pos=(row*gridDim.x+blockIdx.x)*limit+threadIdx.x*4;
#pragma unroll
        for(int j=0;j<4;++j) out[pos+j]={key[j],id[j]};
    }
}

inline Candidate* select64(const float* scores,Candidate* a,Candidate* b,int width,
                           int offset,int rows,cudaStream_t stream) {
    int blocks=(width+tile-1)/tile;
    shortlist<true><<<dim3(blocks,rows),256,0,stream>>>(scores,nullptr,width,offset,a);
    strata::tp::check(cudaGetLastError(),"TP shortlist");
    while(blocks>1) {
        width=blocks*limit;
        blocks=(width+tile-1)/tile;
        shortlist<false><<<dim3(blocks,rows),256,0,stream>>>(nullptr,a,width,0,b);
        strata::tp::check(cudaGetLastError(),"TP merge");
        std::swap(a,b);
    }
    return a;
}
__global__ void fill_logits(float* out,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) out[i]=-FLT_MAX;
}
__global__ void merge_logits(const Candidate* a,const Candidate* b,float* out,int vocab) {
    const int t=blockIdx.x, i=threadIdx.x;
    a+=t*limit;
    b+=t*limit;
    Candidate v=i<limit?a[i]:b[i-limit];
    const Candidate* other=i<limit?b:a;
    int lo=0, hi=limit;
    while (lo<hi) {
        int m=(lo+hi)/2;
        if(other[m].score>v.score || (other[m].score==v.score && other[m].id<v.id)) lo=m+1;
        else hi=m;
    }
    if(lo+i%limit<limit && v.id>=0) out[t*vocab+v.id]=v.score;
}
} // namespace tundra::frost
