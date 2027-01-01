// SPDX-License-Identifier: MIT
#include "frost_parallel.hpp"
#include "frost_candidates.cuh"
#include "frost_recurrent.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/core/layer.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/tp/comm.hpp"
#include "tundra/parallel/shard_plan.hpp"
#include "tundra/parallel/transport.hpp"
#include <cuda_bf16.h>
#include <cstdio>
#include <cstring>
#include <vector>

namespace tundra::frost {
const void* decode_codebook();
const void* prompt_codebook();
namespace {
using namespace strata::kernels;
using strata::tp::Restore;
using strata::tp::check;
using strata::core::ExpertCache;
using parallel::Axis;
namespace pf = strata::prefill::fused;
constexpr int H=2048, F=256, E=256, K=8, Layers=40, Chunk=256;

template<class T> struct Buffer {
    T* ptr{};
    Buffer() = default;
    Buffer(const Buffer&)=delete;
    ~Buffer() { if(ptr) cudaFree(ptr); }
    void alloc(size_t count) { check(cudaMalloc(&ptr,count*sizeof(T)),"allocate TP buffer"); }
    void load(const void* data,size_t count) {
        alloc(count);
        check(cudaMemcpy(ptr,data,count*sizeof(T),cudaMemcpyHostToDevice),"load TP tensor");
    }
};
void local(const void* ptr,int device) {
    cudaPointerAttributes attr{};
    check(cudaPointerGetAttributes(&attr,ptr),"TP ownership");
    if (attr.type!=cudaMemoryTypeDevice || attr.device!=device || attr.devicePointer!=ptr)
        throw std::runtime_error("FROST weight is not local to its rank");
}

struct Layer {
    pf::Batch batch{};
    NativeExpertLayout geom{};
    Buffer<unsigned long long> ptr;
    Buffer<uint8_t> gate,up,down;
    Buffer<uint8_t> mixer,projection;
    Buffer<float> norm,conv;
};
struct Routes {
    unsigned long long ptr[64];
    int count,start[65],dst[64],tok[64];
};
// Windows up to eight tokens. Compact identical experts in first-use order.
__global__ void route(const int* ids,const unsigned long long* weights,Routes* p,int n) {
    int i=threadIdx.x;
    if(i>=n) return;
    __shared__ int keys[64];
    keys[i]=ids[i];
    __syncthreads();
    int dst=0;
    for(int j=0;j<n;++j) dst+=keys[j]<keys[i] || (keys[j]==keys[i] && j<i);
    p->dst[dst]=i;
    p->tok[dst]=i/K;
    __syncthreads();
    const int id=keys[p->dst[i]];
    int group=0;
    for(int j=1;j<=i;++j) group+=keys[p->dst[j-1]]!=keys[p->dst[j]];
    if(i==0 || keys[p->dst[i-1]]!=id) {
        p->ptr[group]=weights[id];
        p->start[group]=i;
    }
    if(i==n-1) {
        p->count=group+1;
        p->start[group+1]=n;
    }
}

__global__ void input(float* packet,const float* x,const int* ids,const float* w,
                      const __nv_bfloat16* gate,int n) {
    int t=blockIdx.x,i=threadIdx.x;
    float* g=packet+n*(H+2*K);
    float sum=0;
    for(int j=i;j<H;j+=256) {
        float v=x[t*H+j];
        packet[t*H+j]=v;
        sum=fmaf(float(gate[j]),v,sum);
    }
    for(int d=16;d;d/=2) sum+=__shfl_xor_sync(0xffffffff,sum,d);
    __shared__ float part[8];
    if(i%32==0) part[i/32]=sum;
    __syncthreads();
    if(i<K) {
        reinterpret_cast<int*>(packet+n*H)[t*K+i]=ids[t*K+i];
        packet[n*(H+K)+t*K+i]=w[t*K+i];
    }
    if(!i) {
        sum=part[0];
        for(int j=1;j<8;++j) sum+=part[j];
        g[t]=sum;
    }
}

// GDN orders V as two tiles of 16 heads (head % 16 selects Q/K).
// QSA keeps each set of eight query heads with its KV head.
__host__ __device__ int source_col(int l,int r,int j) {
#ifdef STRATA_GDN_PAIR_GROUPED
    return r*H+j;
#else
    return l%4==3 ? r*H+j : (j/1024)*2048+r*1024+j%1024;
#endif
}
// The session owns the canonical convolution history and the shared
// top-k index. Reassemble projected activations, never weight pointers.
__global__ void gather_inputs(int layer,const float* data,float* a,float* b,float* c) {
    int t=blockIdx.y,j=blockIdx.x*256+threadIdx.x,r=blockIdx.z;
    const bool gdn=layer%4!=3;
    const int width=gdn?6144:4608;
    float value=data[(r*gridDim.y+t)*width+j];
    if (gdn) {
        if (j<2048) a[t*8192+(j/1024)*2048+r*1024+j%1024]=value;
        else if (j<4096) a[t*8192+4096+source_col(layer,r,j-2048)]=value;
        else b[t*4096+source_col(layer,r,j-4096)]=value;
    } else if (j<4096) a[t*8192+r*4096+j]=value;
    else if (j<4352) b[t*512+r*256+j-4096]=value;
    else c[t*512+r*256+j-4352]=value;
}

__global__ void slice_in(int layer,int rank,const uint16_t* x,int stride,
                         bool bf16,float* dst,bool split) {
    int t=blockIdx.y, j=blockIdx.x*256+threadIdx.x;
    uint16_t word=x[t*stride+(split?source_col(layer,rank,j):j)];
    dst[t*(split?H:2*H)+j]=bf16?float(__ushort_as_bfloat16(word)):__half2float(__ushort_as_half(word));
}
__global__ void slice_q8(int layer,int rank,const uint32_t* src,uint32_t* dest) {
    int j=threadIdx.x+blockIdx.x*blockDim.x;
    if(j>=H/32*9) return;
    int offset=source_col(layer,rank,j/9*32)/32*9+j%9;
    dest[blockIdx.y*(H/32*9)+j]=src[blockIdx.y*(H/32*18)+offset];
}
__global__ void reference_sum(const float* a,const float* b,float* dst,bool fp32) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    auto round=[&](float x) { return fp32?x:float(__float2bfloat16_rn(x)); };
    dst[j]=round(__fadd_rn(round(a[j]),round(b[j])));
}

constexpr int kvdim=256;
// Replicate the selected indices verbatim. All indexer tie decisions are
// shared between the query groups, including partially filled tail pages.
__global__ void pack_query(float* dest,int rank,const float* q,const float* qg,
                           const int* ids,const int* step,int cap,bool split) {
    int n=gridDim.x,t=blockIdx.x;
    if (!split) {
        for (int j=threadIdx.x;j<2*H;j+=256) {
            dest[t*2*H+j]=q[t*2*H+j];
            dest[n*2*H+t*4*H+j]=qg[t*4*H+j];
            dest[n*2*H+t*4*H+2*H+j]=qg[t*4*H+2*H+j];
        }
        int* meta=reinterpret_cast<int*>(dest+6*n*H);
        for(int j=threadIdx.x;j<cap;j+=256) meta[t*cap+j]=ids[t*cap+j];
        if(threadIdx.x<kStepCount) meta[n*cap+t*kStepCount+threadIdx.x]=step[t*kStepCount+threadIdx.x];
        return;
    }
    for (int j=threadIdx.x;j<H;j+=256) {
        dest[t*H+j]=q[(2*t+rank)*H+j];
        dest[n*H+t*2*H+j]=qg[(2*t+rank)*2*H+j];
        dest[n*H+t*2*H+H+j]=qg[(2*t+rank)*2*H+H+j];
    }
    int* meta=reinterpret_cast<int*>(dest+3*n*H);
    for(int j=threadIdx.x;j<cap;j+=256) meta[t*cap+j]=ids[t*cap+j];
    if(threadIdx.x<kStepCount) meta[n*cap+t*kStepCount+threadIdx.x]=step[t*kStepCount+threadIdx.x];
}
__global__ void pack_kv(float* dest,const float* k,const float* v,int stride,const int* step,bool split) {
    int t=blockIdx.x,j=threadIdx.x;
    if (!split) {
        dest[t*1024+j]=k[t*stride+j];
        dest[t*1024+512+j]=v[t*stride+j];
        if (j<kStepCount)
            reinterpret_cast<int*>(dest+gridDim.x*1024)[t*kStepCount+j]=step[t*kStepCount+j];
        return;
    }
    dest[t*512+j]=k[t*stride+256+j];
    dest[t*512+256+j]=v[t*stride+256+j];
    if (j<kStepCount)
        reinterpret_cast<int*>(dest+gridDim.x*512)[t*kStepCount+j]=step[t*kStepCount+j];
}

constexpr int state_size=128*16*128;
constexpr int gdn_record=8*(4096+16+16+2048);
__global__ void extract_state(float* result,const float* state,int rank) {
    int j=blockIdx.x*256+threadIdx.x;
    result[j]=state[(j/H)*2*H+source_col(0,rank,j%H)];
}
__global__ void extract_gdn(float* out,int rank,const float* h,const float* z,
                            const float* gate,const float* beta) {
    int t=blockIdx.y,j=blockIdx.x*256+threadIdx.x;
    int v=source_col(0,rank,j);
    out[t*4096+j]=h[t*8192+(j/1024)*2048+rank*1024+j%1024];
    out[t*4096+2048+j]=h[t*8192+4096+v];
    out[gridDim.y*(4096+32)+t*2048+j]=z[t*4096+v];
    if (j<16) {
        int head=t*32+source_col(0,rank,j*128)/128;
        out[gridDim.y*4096+t*16+j]=gate[head];
        out[gridDim.y*(4096+16)+t*16+j]=beta[head];
    }
}

// Peer convolutions consume the local QKV projection. Their history is
// reconstructed from the canonical checkpoint only on prefix discontinuity.
__host__ __device__ int conv_channel(int j,bool split) {
    if (!split) return j;
    return j<2048?(j/1024)*2048+1024+j%1024:4096+source_col(0,1,j-2048);
}
__global__ void extract_conv(float* out,const float* in,bool split) {
    int j=blockIdx.x*256+threadIdx.x;
    out[j]=in[3*conv_channel(j/3,split)+j%3];
}
__global__ void gates(float* out,const float* gate,const float* beta,int heads,int rows) {
    int j=threadIdx.x;
    if (j<8*heads) {
        int pos=(j/heads)*32+(heads==32?j%32:source_col(0,1,(j%16)*128)/128);
        out[j]=j<heads*rows?gate[pos]:0;
        out[j+8*heads]=j<heads*rows?beta[pos]:0;
    }
}
__global__ void unpack_gdn(const float* data,float* qkv,float* z,int width,int rows) {
    int i=blockIdx.x*256+threadIdx.x,t=blockIdx.y;
    qkv[t*width+i]=t<rows?data[t*(width*3/2)+i]:0;
    if (i<width/2) z[t*(width/2)+i]=t<rows?data[t*(width*3/2)+width+i]:0;
}

// Both replicas use identical head order and the same selected indices.
// The root maintains the checkpoint and router. Only a divergence is
// reported to the host, after synchronization outside the graph.
__global__ void validate_replica(const float* a,const float* b,float* out,int* fault,int layer) {
    int j=blockIdx.x*256+threadIdx.x;
    if (__float_as_uint(a[j])!=__float_as_uint(b[j]) && atomicCAS(fault,0,layer+1)==0) {
        fault[1]=j;
        fault[2]=__float_as_int(a[j]);
        fault[3]=__float_as_int(b[j]);
    }
    out[j]=a[j];
}
__global__ void full_inputs(const float* in,float* a,float* b,float* c) {
    int t=blockIdx.y,j=blockIdx.x*256+threadIdx.x;
    const int width=c?9216:12288;
    float v=in[t*width+j];
    if (j<8192) a[t*8192+j]=v;
    else if (!c) b[t*4096+j-8192]=v;
    else if (j<8704) b[t*512+j-8192]=v;
    else c[t*512+j-8704]=v;
}
struct Rank {
    int id{};
    Layer layer[Layers];
    Buffer<float> packet,result,parts,shared,gu;
    Buffer<int> slot,src;
    Buffer<uint8_t> group,xa,ha,xq,hq;
    Buffer<Routes> routes;
    void prepare(int device) {
        id=device;
        packet.alloc(Chunk*(H+2*K+1));
        result.alloc(Chunk*H);
        parts.alloc(Chunk*K*H);
        shared.alloc(Chunk*H);
        gu.alloc(Chunk*2*F);
        slot.alloc(Chunk*K);
        src.alloc(Chunk*K);
        group.alloc(pf::group_bytes(Chunk*K,E));
        xa.alloc(pf::act_bytes(Chunk,H));
        ha.alloc(pf::act_bytes(Chunk*K,F));
        xq.alloc(Chunk*H/32*36);
        hq.alloc(Chunk*F/32*36);
        routes.alloc(1);
    }
    void run(int l,int n,bool prompt,cudaStream_t s) {
        const auto& w=layer[l];
        float* x=packet.ptr;
        const int* ids=reinterpret_cast<int*>(x+n*H);
        const float* prob=x+n*(H+K);
        const float* scalar=prob+n*K;
        // Flatten adjacent activation rows to quantize one contiguous
        // sequence of K32 blocks. No change to the group boundaries.
        native_quantize_q8_1(x,xq.ptr,H*n,1,s);
        native_mmvq(8,w.gate.ptr,xq.ptr,gu.ptr,H,F,n,s);
        native_mmvq(8,w.up.ptr,xq.ptr,gu.ptr+n*F,H,F,n,s);
        native_swiglu_quantize_q8_1(gu.ptr,gu.ptr+n*F,hq.ptr,F*n,1,s);
        native_mmvq(8,w.down.ptr,hq.ptr,shared.ptr,F,H,n,s);

        const auto& a=w.geom;
        if(prompt || n>8) {
            pf::group(ids,n*K,K,E,group.ptr,slot.ptr,src.ptr,s);
            pf::quantize_act_native(x,n,H,xa.ptr,s);
            pf::NativeGeom shape{a.gu_type,a.d_type,a.gu_row,a.d_row,a.up_off,a.down_off};
            pf::experts_native(w.batch,shape,E,n*K,group.ptr,xa.ptr,src.ptr,ha.ptr,parts.ptr,s);
            strata::prefill::moe_combine(parts.ptr,slot.ptr,prob,shared.ptr,scalar,result.ptr,n,s);
        } else {
            Routes* m=routes.ptr;
            route<<<1,n*K,0,s>>>(ids,w.ptr.ptr,m,n*K);
            check(cudaGetLastError(),"TP route");
            native_expert_grouped(a,m->ptr,m->start,&m->count,m->dst,m->tok,n*K,n*K,
                                  xq.ptr,gu.ptr,parts.ptr,s);
            native_moe_combine_multi_hits_gated(parts.ptr,prob,shared.ptr,scalar,result.ptr,H,K,n,s);
        }
    }
};

void load_rank(int id,int device,const strata::GgufModel& model,Rank& rank,ExpertCache& cache,bool mixer) {
    check(cudaSetDevice(device),"select FROST rank");
    local(decode_codebook(),device);
    local(prompt_codebook(),device);
    rank.prepare(device);
    std::string error;
    for(int l=0;l<Layers;++l) {
        auto& w=rank.layer[l];
        auto tensor=[&](const char* key,int rows,int cols,bool experts) {
            size_t index=0;
            const auto name="blk."+std::to_string(l)+"."+key+".weight";
            auto* t=model.find(name,&index);
            std::vector<uint64_t> shape{uint64_t(cols),uint64_t(rows)};
            if(experts) shape.push_back(E);
            if(!t || !model.in_bounds(*t,index) || t->shape!=shape ||
               !(experts?known(t->type):t->type==8))
                throw std::runtime_error("invalid FROST TP tensor "+name);
            return std::pair{int(t->type),model.shard(index).tensor_data(*t)};
        };
        auto gate=tensor("ffn_gate_exps",512,H,true);
        auto up=tensor("ffn_up_exps",512,H,true);
        auto down=tensor("ffn_down_exps",H,512,true);
        if(gate.first!=up.first) throw std::runtime_error("asymmetric TP gate");
        auto& a=w.geom;
        a=native_expert_layout(gate.first,down.first,H,F);
        auto slice=[&](auto t,int e,bool output,uint8_t* dest,size_t size) {
            int rows=output?512:H,cols=output?H:512;
            const auto axis=output?Axis::ColumnParallel:Axis::RowParallel;
            const auto part=parallel::ShardPlan::make(t.first,rows,cols,axis,id,2);
            if(part.bytes!=size) throw std::runtime_error("invalid local expert size");
            parallel::copy_shard(dest,size,t.second+2*size*e,t.first,rows,cols,axis,part.slice);
        };
        w.batch.e1=E;
        std::vector<uint8_t> blob(a.bytes);
        std::vector<unsigned long long> pointers;
        for(int e=0;e<E;++e) {
            slice(gate,e,true,blob.data(),a.up_off);
            slice(up,e,true,blob.data()+a.up_off,a.up_off);
            slice(down,e,false,blob.data()+a.down_off,a.bytes-a.down_off);
            int slot=cache.admit(l,e);
            if(slot<0 || cache.slot_capacity(slot)<a.bytes ||
               !cache.fill_slot_blocking(slot,blob.data(),error,a.bytes) ||
               (e==0 && !cache.verify_slot(slot,blob.data(),error,a.bytes)))
                throw std::runtime_error("FROST cache fill "+error);
            auto* ptr=cache.device_slot(slot);
            local(ptr,device);
            local(ptr+a.up_off,device);
            local(ptr+a.down_off,device);
            w.batch.blob[e]=ptr;
            pointers.push_back(reinterpret_cast<unsigned long long>(ptr));
        }
        w.ptr.load(pointers.data(),E);
        local(w.ptr.ptr,device);
        auto shared=[&](Buffer<uint8_t>& buf,const char* name,bool output) {
            auto t=tensor(name,output?512:H,output?H:512,false);
            blob.resize(F*H/32*34);
            slice(t,0,output,blob.data(),blob.size());
            buf.load(blob.data(),blob.size());
            local(buf.ptr,device);
        };
        shared(w.gate,"ffn_gate_shexp",true);
        shared(w.up,"ffn_up_shexp",true);
        shared(w.down,"ffn_down_shexp",false);
        {
            if (l%4!=3) {
                size_t idx=0;
                auto* norm=model.find("blk."+std::to_string(l)+".ssm_norm.weight",&idx);
                if (!norm || !model.in_bounds(*norm,idx) || norm->type!=0 ||
                    norm->shape!=std::vector<uint64_t>{128})
                    throw std::runtime_error("TP GDN norm");
                w.norm.load(model.shard(idx).tensor_data(*norm),128);
                local(w.norm.ptr,device);
                if (id) {
                    const auto* c=model.find("blk."+std::to_string(l)+".ssm_conv1d.weight",&idx);
                    if (!c || !model.in_bounds(*c,idx) || c->type!=0 ||
                        c->shape!=std::vector<uint64_t>{4,8192})
                        throw std::runtime_error("TP GDN convolution");
                    const auto* src=reinterpret_cast<const float*>(model.shard(idx).tensor_data(*c));
                    const int width=mixer?4096:8192;
                    std::vector<float> data(width*4);
                    for (int j=0;j<width;++j)
                        std::memcpy(data.data()+4*j,src+4*conv_channel(j,mixer),4*sizeof(float));
                    w.conv.load(data.data(),data.size());
                    local(w.conv.ptr,device);
                }
            }
            // Pack whole Q8_0 rows in the exact order consumed by
            // gather_inputs. Q and K are always contiguous groups, even
            // with a tiled V layout.
            constexpr size_t pitch=H/32*34;
            blob.clear();
            auto rows=[&](const uint8_t* src,int start,int n) {
                blob.insert(blob.end(),src+start*pitch,src+(start+n)*pitch);
            };
            if (!mixer && l%4==3) {
                rows(tensor("attn_q",8192,H,false).second,0,8192);
                rows(tensor("attn_k",512,H,false).second,0,512);
                rows(tensor("attn_v",512,H,false).second,0,512);
            } else if (!mixer) {
                rows(tensor("attn_qkv",8192,H,false).second,0,8192);
                rows(tensor("attn_gate",4096,H,false).second,0,4096);
            } else if (l%4==3) {
                rows(tensor("attn_q",8192,H,false).second,id*4096,4096);
                rows(tensor("attn_k",512,H,false).second,id*256,256);
                rows(tensor("attn_v",512,H,false).second,id*256,256);
            } else {
                const auto qkv=tensor("attn_qkv",8192,H,false).second;
                const auto z=tensor("attn_gate",4096,H,false).second;
                rows(qkv,id*1024,1024);
                rows(qkv,2048+id*1024,1024);
                for (int j=0;j<H;j+=1024) rows(qkv,4096+source_col(l,id,j),1024);
                for (int j=0;j<H;j+=1024) rows(z,source_col(l,id,j),1024);
            }
            w.projection.load(blob.data(),blob.size());
            local(w.projection.ptr,device);
            auto o=tensor(l%4==3?"attn_output":"ssm_out",H,2*H,false);
            const size_t bytes=H/32*34;
            if (!mixer) {
                w.mixer.load(o.second,H*2*bytes);
                local(w.mixer.ptr,device);
                continue;
            }
            blob.resize(H*bytes);
            for (int i=0;i<H;++i) for (int j=0;j<H;j+=1024)
                std::memcpy(blob.data()+i*bytes+j/32*34,
                    o.second+i*2*bytes+source_col(l,id,j)/32*34,bytes/2);
            w.mixer.load(blob.data(),blob.size());
            local(w.mixer.ptr,device);
        }
    }
    std::fprintf(stderr,"FROST TP rank=%d slots=%lld cache_mib=%.2f local_expert_ptrs=%d remote=0\n",
                 id,(long long)cache.resident(),cache.gib()*1024,Layers*E*3);
}

struct Native final : Parallel, Recurrent {
    int devices[2]={0,1};
    bool oracle=option("TUNDRA_TP_VIRTUAL");
    std::unique_ptr<mgpu::Transport> bus;
    strata::tp::Worker peer;
    std::unique_ptr<ExpertCache> second;
    std::unique_ptr<Rank> ranks[2];
    Buffer<float> state,history,conv_state,conv_input;
    Buffer<int> accepted,diverged;
    Buffer<int8_t> kv;
    Buffer<uint16_t> scale;
    Buffer<int> pages;
    size_t cells=0;
    QsaShapes shape{};
    Native(const std::string& path,ExpertCache& first,int64_t context) {
        Restore restore;
        auto model=strata::GgufModel::open(path);
        if(first.slots()!=Layers*E) throw std::runtime_error("TP2 requires all experts resident");
        if (oracle) devices[1]=0;
        else bus=std::make_unique<mgpu::Transport>(2,devices,Chunk*(H+2*K+1));
        peer.open(devices[1]);
        second=std::make_unique<ExpertCache>();
        std::vector<int64_t> sizes;
        for(int i=0;i<Layers*E;++i) sizes.push_back(first.slot_capacity(i));
        std::string err;
        if(!second->open_sized(sizes,Layers,E,err)) throw std::runtime_error(err);
        for(int i=0;i<2;++i) {
            ranks[i]=std::make_unique<Rank>();
            load_rank(i,devices[i],model,*ranks[i],i?*second:first,mixer);
        }
        {
            const int copies=mixer?1:2;
            if (!mixer) {
                check(cudaSetDevice(0),"replica guard");
                const int zero[4]{};
                diverged.load(zero,4);
            }
            shape=qsa_real_shapes();
            shape.n_head=8*copies;
            shape.n_head_kv=copies;
            shape.page_size=4;
            cells=(size_t(context)+3)/4*4;
            check(cudaSetDevice(devices[1]),"KV rank");
            kv.alloc(20*copies*cells*kvdim);
            scale.alloc(20*copies*cells*(kvdim/64));
            std::vector<int> identity(cells/4);
            for (size_t i=0;i<identity.size();++i) identity[i]=int(i);
            pages.load(identity.data(),identity.size());
            state.alloc(30*copies*state_size);
            check(cudaMemset(state.ptr,0,30*copies*state_size*sizeof(float)),"init GDN");
            check(cudaMemset(kv.ptr,0,20*copies*cells*kvdim),"init KV");
            check(cudaMemset(scale.ptr,0,20*copies*cells*(kvdim/64)*sizeof(uint16_t)),"init scales");
            history.alloc(30*copies*gdn_record);
            conv_state.alloc(30*copies*3*4096);
            conv_input.alloc(30*copies*8*4096);
            accepted.alloc(1);
            recurrent=this;
        }
        auto x=bus?bus->links():mgpu::Probe{};
        std::fprintf(stderr,"FROST TP virtual=%d mixer_output_sharded=%d reductions_per_layer=%d fp32=%d\n",
                     oracle,mixer,1+int(mixer),option("TUNDRA_MGPU_FP32"));
        std::fprintf(stderr,"FROST TP peer=%d verified=%d peer_calls=%d spin=%d\n",x.peer,x.verified,x.peer_calls,x.spin);
    }
    bool peer_enabled() const override { return bus && bus->links().peer; }
    void check_faults() override {
        if (bus) bus->check_faults();
        if (diverged.ptr) {
            int fault[4]{};
            check(cudaMemcpy(fault,diverged.ptr,sizeof(fault),cudaMemcpyDeviceToHost),"replica guard");
            if (fault[0]) {
                std::fprintf(stderr,"FROST mixer mismatch layer=%d index=%d root=%08x peer=%08x\n",
                             fault[0]-1,fault[1],unsigned(fault[2]),unsigned(fault[3]));
                throw std::runtime_error("FROST mixer replicas diverged");
            }
        }
    }
    ~Native() {
        Restore restore;
        cudaSetDevice(devices[1]);
        ranks[1].reset();
        second.reset();
        cudaSetDevice(0);
        ranks[0].reset();
        recurrent=nullptr;
        active=nullptr;
    }
    void stage(const void* src,void* dest,size_t bytes,cudaStream_t* s) {
        if (bus) bus->transfer(0,src,1,dest,bytes,s);
        else check(cudaMemcpyAsync(dest,src,bytes,cudaMemcpyDeviceToDevice,s[0]),"virtual input");
    }
    void finish(float* y,int n,cudaStream_t* s,bool prompt) {
        float* partial[]={ranks[0]->result.ptr,ranks[1]->result.ptr};
        if (oracle) {
            reference_sum<<<n*H/256,256,0,s[0]>>>(partial[0],partial[1],y,option("TUNDRA_MGPU_FP32"));
            check(cudaGetLastError(),"virtual reduction");
            return;
        }
        bus->all_reduce(partial,n*H,s,prompt?mgpu::SizeClass::LargePrefill:mgpu::SizeClass::SmallDecode);
        check(cudaSetDevice(1),"TP join");
        check(cudaEventRecord(peer.done,s[1]),"TP event");
        check(cudaSetDevice(0),"TP root");
        check(cudaStreamWaitEvent(s[0],peer.done,0),"TP complete");
        check(cudaMemcpyAsync(y,partial[0],n*H*sizeof(float),cudaMemcpyDeviceToDevice,s[0]),"TP result");
    }
    void collect_mixer(int l,float* y,int n,cudaStream_t* s,bool prompt) {
        if (mixer) return finish(y,n,s,prompt);
        // Both ranks generate a complete block output. Check their bits at
        // the shared hyper-connection boundary without reducing or rounding.
        auto* copy=ranks[0]->parts.ptr;
        if (bus) bus->transfer(1,ranks[1]->result.ptr,0,copy,n*H*sizeof(float),s);
        else check(cudaMemcpyAsync(copy,ranks[1]->result.ptr,n*H*sizeof(float),
                                   cudaMemcpyDeviceToDevice,s[0]),"virtual replica");
        validate_replica<<<n*H/256,256,0,s[0]>>>(ranks[0]->result.ptr,copy,y,diverged.ptr,l);
        check(cudaGetLastError(),"replica check");
    }
    void inputs(int layer,int rows,const void* x,bool packed,
                float* a,float* b,float* c,void* stream) override {
        Restore restore;
        cudaStream_t s[]={static_cast<cudaStream_t>(stream),peer.stream};
        if (oracle) s[1]=s[0];
        const int width=(layer%4==3?4608:6144)*(mixer?1:2);
        const int stride=H/32*36;
        for (int t=0;t<rows;t+=64) {
            int n=std::min(64,rows-t);
            auto& root=*ranks[0];
            if (!packed)
                native_quantize_q8_1(static_cast<const float*>(x)+t*H,root.xq.ptr,n*H,1,s[0]);
            const void* q=packed?static_cast<const uint8_t*>(x)+t*stride:root.xq.ptr;
            stage(q,ranks[1]->xq.ptr,n*stride,s);
            for (int i=1;i>=0;--i) {
                auto& r=*ranks[i];
                check(cudaSetDevice(devices[i]),"input projection rank");
                native_mmvq(8,r.layer[layer].projection.ptr,i?r.xq.ptr:q,r.parts.ptr,H,width,n,s[i]);
            }
            auto* data=root.parts.ptr;
            if (!mixer) {
                full_inputs<<<dim3(width/256,n),256,0,s[0]>>>(data,a+t*8192,
                                                             b+t*(c?512:4096),c?c+t*512:nullptr);
                check(cudaGetLastError(),"replica projection");
                continue;
            }
            if (bus) bus->transfer(1,ranks[1]->parts.ptr,0,data+n*width,n*width*sizeof(float),s);
            else check(cudaMemcpyAsync(data+n*width,ranks[1]->parts.ptr,n*width*sizeof(float),
                                       cudaMemcpyDeviceToDevice,s[0]),"virtual projection");
            gather_inputs<<<dim3(width/256,n,2),256,0,s[0]>>>(layer,data,a+t*8192,
                                                        b+t*(c?512:4096),c?c+t*512:nullptr);
            check(cudaGetLastError(),"TP input gather");
        }
    }
    void restore(const float* checkpoint,int stride,void* stream) override {
        Restore restore;
        cudaStream_t s[]={static_cast<cudaStream_t>(stream),peer.stream};
        if (oracle) s[1]=s[0];
        for (int i=0;i<30;++i) {
            const int size=3*(mixer?4096:8192);
            auto* tmp=ranks[0]->packet.ptr;
            extract_conv<<<size/256,256,0,s[0]>>>(tmp,checkpoint+i*stride+2*state_size,mixer);
            check(cudaGetLastError(),"restore convolution");
            stage(tmp,conv_state.ptr+i*size,size*sizeof(float),s);
            if (!mixer) {
                stage(checkpoint+i*stride,state.ptr+i*2*state_size,2*state_size*sizeof(float),s);
                continue;
            }
            auto* data=ranks[0]->parts.ptr;
            extract_state<<<state_size/256,256,0,s[0]>>>(data,checkpoint+i*stride,1);
            check(cudaGetLastError(),"TP restore GDN");
            stage(data,state.ptr+i*state_size,state_size*sizeof(float),s);
        }
    }
    void step(int l,int first,int end,const float* checkpoint,const float* h,
              const float* gate,const float* beta,const float* z,float eps,
              float* y,void* stream) override {
        if (end>8 || first>=end) throw std::invalid_argument("TP recurrent window");
        Restore restore;
        cudaStream_t s[]={static_cast<cudaStream_t>(stream),peer.stream};
        if (oracle) s[1]=s[0];
        const int gi=l-l/4;
        const int n=end-first;
        const int channels=mixer?4096:8192;
        const int heads=channels/256;
        const int width=channels/2;
        const int count=mixer?state_size:2*state_size;
        auto* remote=history.ptr+gi*(mixer?gdn_record:2*gdn_record);
        auto* aux=remote+8*channels;
        auto* data=ranks[0]->packet.ptr;
        gates<<<1,256,0,s[0]>>>(data,gate,beta,heads,end);
        check(cudaGetLastError(),"GDN gating");
        stage(data,aux,16*heads*sizeof(float),s);
        auto& peer_rank=*ranks[1];
        check(cudaSetDevice(devices[1]),"GDN peer");
        auto* raw=conv_input.ptr+gi*8*channels;
        unpack_gdn<<<dim3(channels/256,8),256,0,s[1]>>>(peer_rank.parts.ptr,raw,aux+16*heads,channels,end);
        check(cudaGetLastError(),"GDN projection rows");
        gdn_conv_l2_multi(conv_state.ptr+gi*3*channels,raw,peer_rank.layer[l].conv.ptr,
                          remote,channels,heads,eps,end,s[1]);
        gdn_step_norm_multi(state.ptr+gi*count,remote,channels,aux,aux+8*heads,aux+16*heads,
                            peer_rank.layer[l].norm.ptr,eps,peer_rank.shared.ptr,
                            heads/2,heads,end,nullptr,s[1],first);
        check(cudaSetDevice(0),"GDN root");
        auto& root=*ranks[0];
        if (mixer) {
            extract_state<<<state_size/256,256,0,s[0]>>>(root.parts.ptr,checkpoint,0);
            extract_gdn<<<dim3(8,end),256,0,s[0]>>>(data,0,h,z,gate,beta);
            check(cudaGetLastError(),"GDN local slice");
            auto* g=data+end*4096;
            gdn_step_norm_multi(root.parts.ptr,data,4096,g,g+16*end,g+32*end,root.layer[l].norm.ptr,
                                eps,root.shared.ptr,8,16,end,nullptr,s[0],first);
        } else {
            gdn_step_norm_multi(const_cast<float*>(checkpoint),h,8192,gate,beta,z,root.layer[l].norm.ptr,
                                eps,root.shared.ptr,16,32,end,nullptr,s[0],first);
        }
        for (int i=1;i>=0;--i) {
            auto& r=*ranks[i];
            check(cudaSetDevice(devices[i]),"GDN output");
            native_quantize_q8_1(r.shared.ptr+first*width,r.xq.ptr,n*width,1,s[i]);
            native_mmvq(8,r.layer[l].mixer.ptr,r.xq.ptr,r.result.ptr,width,H,n,s[i]);
        }
        collect_mixer(l,y,n,s,false);
    }
    void keep(const int* count,void* stream) override {
        Restore restore;
        cudaStream_t s[]={static_cast<cudaStream_t>(stream),peer.stream};
        if (oracle) s[1]=s[0];
        stage(count,accepted.ptr,sizeof(int),s);
        check(cudaSetDevice(devices[1]),"GDN accepted prefix");
        for (int l=0;l<Layers;++l) if (l%4!=3) {
            const int gi=l-l/4;
            const int c=mixer?4096:8192;
            gdn_conv_commit(conv_state.ptr+gi*3*c,conv_input.ptr+gi*8*c,c,accepted.ptr,s[1]);
            if (!mixer) {
                auto* data=history.ptr+gi*2*gdn_record;
                auto* g=data+8*8192;
                gdn_step_norm_multi(state.ptr+gi*2*state_size,data,8192,g,g+256,g+512,
                    ranks[1]->layer[l].norm.ptr,1.e-6f,ranks[1]->shared.ptr,16,32,8,accepted.ptr,s[1],8);
                continue;
            }
            auto* data=history.ptr+gi*gdn_record;
            auto* g=data+8*4096;
            gdn_step_norm_multi(state.ptr+gi*state_size,data,4096,g,g+128,g+256,
                ranks[1]->layer[l].norm.ptr,1.e-6f,ranks[1]->shared.ptr,8,16,8,accepted.ptr,s[1],8);
        }
        if (!oracle) {
            check(cudaEventRecord(peer.done,s[1]),"GDN commit");
            check(cudaSetDevice(0),"GDN root");
            check(cudaStreamWaitEvent(s[0],peer.done,0),"GDN commit complete");
        }
    }
    QsaAttnPools pools(int l,int r,const strata::core::QsaState& st) {
        if (!r) return strata::core::qsa_attn_pools(st);
        QsaAttnPools p{};
        p.storage=strata::memory::KvFormat::Int8;
        p.page_table=pages.ptr;
        const size_t span=cells*kvdim*shape.n_head_kv;
        const size_t start=(l/4)*2*span;
        p.k_q=kv.ptr+start;
        p.v_q=p.k_q+span;
        p.k_scale=scale.ptr+start/64;
        p.v_scale=p.k_scale+span/64;
        return p;
    }
    void append(int l,int rows,const strata::core::QsaState& st,const float* k,
                const float* v,int stride,const int* step,void* stream) override {
        if (size_t(st.max_cells)>cells || l%4!=3) throw std::invalid_argument("TP KV extent");
        Restore restore;
        cudaStream_t s[]={static_cast<cudaStream_t>(stream),peer.stream};
        if(oracle) s[1]=s[0];
        for(int t=0;t<rows;t+=Chunk) {
            int n=std::min(Chunk,rows-t);
            auto* packet=ranks[0]->packet.ptr;
            const int width=shape.n_head_kv*kvdim;
            pack_kv<<<n,width,0,s[0]>>>(packet,k+t*stride,v+t*stride,stride,step+t*kStepCount,mixer);
            check(cudaGetLastError(),"KV pack");
            stage(packet,ranks[1]->packet.ptr,n*(2*width+kStepCount)*sizeof(float),s);
            for(int i=1;i>=0;--i) {
                check(cudaSetDevice(devices[i]),"KV append");
                auto p=pools(l,i,st);
                const float* data=ranks[i]->packet.ptr;
                kv_append_q8_steps(const_cast<int8_t*>(p.k_q),const_cast<int8_t*>(p.v_q),
                    const_cast<uint16_t*>(p.k_scale),const_cast<uint16_t*>(p.v_scale),p.page_table,
                    i?reinterpret_cast<const int*>(data+n*2*width):step+t*kStepCount,kStepCount,
                    i?data:k+t*stride,i?data+width:v+t*stride,i?2*width:stride,n,shape,s[i],nullptr);
            }
        }
    }
    void attend(int l,int rows,const strata::core::QsaState& st,const float* q,const float* qg,
                const int* ids,const int* step,int cap,float* y,void* stream,bool prompt) override {
        Restore restore;
        cudaStream_t s[]={static_cast<cudaStream_t>(stream),peer.stream};
        if(oracle) s[1]=s[0];
        if (cap<=0 || cap>4096) throw std::invalid_argument("TP attention selection capacity");
        const int width=shape.n_head*kvdim;
        const int block=std::min(64,Chunk*(H+2*K+1)/(3*width+cap+kStepCount));
        for (int t=0;t<rows;t+=block) {
            int n=std::min(block,rows-t);
            for (int i=1;i>=0;--i) {
                auto& r=*ranks[i];
                pack_query<<<n,256,0,s[0]>>>(ranks[0]->packet.ptr,i,q+t*2*H,qg+t*4*H,
                                            ids+t*cap,step+t*kStepCount,cap,mixer);
                check(cudaGetLastError(),"TP QSA pack");
                if (i) stage(ranks[0]->packet.ptr,r.packet.ptr,n*(3*width+cap+kStepCount)*4,s);
                check(cudaSetDevice(devices[i]),"QSA rank");
                const auto p=pools(l,i,st);
                const float* x=r.packet.ptr;
                const int* selected=reinterpret_cast<const int*>(x+n*3*width);
                const int* steps=selected+n*cap;
                auto* attn=r.shared.ptr;
                if (!prompt || !qsa_prompt_attn_batch(x,p,selected,steps,cap,shape,attn,n,s[i])) {
                    int batch=int(Chunk*K*H/qsa_decode_attn_scratch_floats(cap,shape));
                    if (batch<1) throw std::runtime_error("TP attention scratch");
                    for(int j=0;j<n;j+=batch)
                        qsa_decode_attn_batch(x+j*width,p,selected+j*cap,steps+j*kStepCount,cap,shape,
                                              r.parts.ptr,attn+j*width,std::min(n-j,batch),s[i]);
                }
                native_qsa_gate_apply(attn,x+n*width,attn,n*shape.n_head,kvdim,s[i]);
                native_quantize_q8_1(attn,r.xq.ptr,n*width,1,s[i]);
                native_mmvq(8,r.layer[l].mixer.ptr,r.xq.ptr,r.result.ptr,width,H,n,s[i]);
                check(cudaSetDevice(0),"QSA root");
            }
            collect_mixer(l,y+t*H,n,s,prompt);
        }
    }
    void candidates(const void* a,const void* b,int type,int vocab,
                    const void* input,float* y,int n,void* stream) override {
        if (oracle || n<1 || n>8 || vocab!=248320)
            throw std::invalid_argument("unsupported TP shortlist geometry");
        Restore restore;
        cudaStream_t s[]={static_cast<cudaStream_t>(stream),peer.stream};
        stage(input,ranks[1]->xq.ptr,n*H/32*36,s);
        // FFN scratch is dead until the next window. Each rank needs
        // 8*124160 scores, at most 8*122*64 candidates and a merge buffer.
        Candidate* best[2];
        for (int i=1;i>=0;--i) {
            check(cudaSetDevice(devices[i]),"head rank");
            auto& r=*ranks[i];
            native_mmvq(type,i?b:a,i?r.xq.ptr:input,r.parts.ptr,H,vocab/2,n,s[i]);
            best[i]=select64(r.parts.ptr,reinterpret_cast<Candidate*>(r.gu.ptr),
                             reinterpret_cast<Candidate*>(r.shared.ptr),vocab/2,i*vocab/2,n,s[i]);
        }
        fill_logits<<<(n*vocab+255)/256,256,0,s[0]>>>(y,n*vocab);
        check(cudaGetLastError(),"TP candidate fill");
        auto* inbox=reinterpret_cast<Candidate*>(ranks[0]->packet.ptr);
        bus->transfer(1,best[1],0,inbox,n*limit*sizeof(Candidate),s);
        merge_logits<<<n,2*limit,0,s[0]>>>(best[0],inbox,y,vocab);
        check(cudaGetLastError(),"TP vocab merge");
        check(cudaSetDevice(1),"vocab join");
        check(cudaEventRecord(peer.done,s[1]),"vocab event");
        check(cudaSetDevice(0),"vocab root");
        check(cudaStreamWaitEvent(s[0],peer.done,0),"vocab complete");
    }
    void project(int l,int rows,const void* x,int stride,bool bf16,float* y,void* stream,bool prompt) override {
        Restore restore;
        cudaStream_t s[]={static_cast<cudaStream_t>(stream),peer.stream};
        if (oracle) s[1]=s[0];
        if (prompt) next=-1;
        if (!stride) stride=2*H;
        const int width=mixer?H:2*H;
        const int block=mixer?Chunk:Chunk/2;
        for(int t=0;t<rows;t+=block) {
            const int n=std::min(rows-t,block);
            auto& root=*ranks[0];
            for(int i=1;i>=0;--i) {
                if (prompt) {
                    slice_in<<<dim3(width/256,n),256,0,s[0]>>>(l,i,
                        static_cast<const uint16_t*>(x)+size_t(t)*stride,stride,bf16,root.packet.ptr,mixer);
                    check(cudaGetLastError(),"TP projection input");
                    native_quantize_q8_1(root.packet.ptr,root.xq.ptr,width*n,1,s[0]);
                } else {
                    slice_q8<<<dim3(3,n),256,0,s[0]>>>(l,i,
                        static_cast<const uint32_t*>(x)+t*H/32*18,reinterpret_cast<uint32_t*>(root.xq.ptr));
                    check(cudaGetLastError(),"TP Q8 slice");
                }
                if(i) stage(root.xq.ptr,ranks[i]->xq.ptr,n*width/32*36,s);
                check(cudaSetDevice(devices[i]),"mixer rank");
                auto& r=*ranks[i];
                native_mmvq(8,r.layer[l].mixer.ptr,r.xq.ptr,r.result.ptr,width,H,n,s[i]);
                check(cudaSetDevice(0),"mixer root");
            }
            collect_mixer(l,y+t*H,n,s,prompt);
        }
    }
    void ffn(int l,int rows,const float* x,const int* ids,const float* weights,
             const uint16_t* gate,float* y,void* stream,bool prompt) override {
        Restore restore;
        cudaStream_t s[]={static_cast<cudaStream_t>(stream),peer.stream};
        if (oracle) s[1]=s[0];
        for(int t=0;t<rows;t+=Chunk) {
            const int n=std::min(rows-t,Chunk);
            auto* data=ranks[0]->packet.ptr;
            input<<<n,256,0,s[0]>>>(data,x+t*H,ids+t*K,weights+t*K,
                                    reinterpret_cast<const __nv_bfloat16*>(gate),n);
            check(cudaGetLastError(),"TP input");
            stage(data,ranks[1]->packet.ptr,n*(H+2*K+1)*sizeof(float),s);
            for(int i=1;i>=0;--i) {
                check(cudaSetDevice(devices[i]),"FFN rank");
                ranks[i]->run(l,n,prompt,s[i]);
            }
            finish(y+t*H,n,s,prompt);
        }
    }
};
} // namespace

std::unique_ptr<Parallel> load_parallel(const std::string& gguf,ExpertCache& cache,int64_t context) {
    return std::make_unique<Native>(gguf,cache,context);
}
} // namespace tundra::frost
