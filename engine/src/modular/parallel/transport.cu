// SPDX-License-Identifier: MIT
#include "tundra/parallel/transport.hpp"
#include "strata/tp/comm.hpp"
#include <cuda_bf16.h>
#include <cstring>
#include <cstdlib>
#include <climits>

namespace tundra::mgpu {
namespace {
using strata::tp::Word;
using strata::tp::check;
using strata::tp::Restore;
using B = __nv_bfloat16;
constexpr int blocks = 4, slot_bytes = 32768;

struct alignas(128) Flag { Word value; };
struct Mail {
    Flag ready[2][4][blocks];
    alignas(128) unsigned char data[2][4][slot_bytes];
};
struct State { Word seq[blocks]; int fault; };
struct Mesh { Mail* box[4]; State* state[4]; int size; };

template<class T> __device__ __forceinline__ T wire(float x) {
    if constexpr (sizeof(T)==2) return __float2bfloat16_rn(x);
    else return x;
}
template<class T> __device__ __forceinline__ T add(T a,T b) {
    return wire<T>(__fadd_rn(float(a),float(b)));
}
__device__ __forceinline__ void publish(Flag& f,Word e) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&f.value),"l"(e) : "memory");
}
__device__ __forceinline__ bool wait(Flag& f,Word e) {
    const Word start = clock64();
    do {
        Word seen;
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(seen) : "l"(&f.value) : "memory");
        if (seen==e) return true;
    } while (clock64()-start < 20000000000ULL);
    return false;
}

template<class T> __device__ __forceinline__ uint4 encode(const float* x) {
    if constexpr (sizeof(T)==4) return *reinterpret_cast<const uint4*>(x);
    auto two=[&](int i) {
        return unsigned(__bfloat16_as_ushort(wire<B>(x[i]))) |
              (unsigned(__bfloat16_as_ushort(wire<B>(x[i+1])))<<16);
    };
    return {two(0),two(2),two(4),two(6)};
}
template<class T> __device__ __forceinline__ T extract(uint4 v,int i) {
    int j=sizeof(T)==4?i:i/2;
    unsigned bits=j==0?v.x:j==1?v.y:j==2?v.z:v.w;
    if constexpr (sizeof(T)==4) return __uint_as_float(bits);
    else return __ushort_as_bfloat16(static_cast<unsigned short>(bits>>(16*(i&1))));
}

// Fixed CTA lanes and fixed slot strides even when adjacent graphs differ in
// width. A sender cannot start e+2 before all ranks published e+1, which
// requires completion of all reads of e. No single-buffer ABA on replay.
template<class T,bool Host,int R>
__global__ void exchange(const __grid_constant__ Mesh mesh,int r,float* x,int n) {
    constexpr int width = 16/sizeof(T);
    const int b=blockIdx.x, t=threadIdx.x;
    const int first=b*blockDim.x+t, step=blocks*blockDim.x;
    auto& state=*mesh.state[r];
    __shared__ Word epoch;
    // A timed-out replay invalidates the group until it is recreated.
    // Do not publish another epoch or spend a timeout on every layer.
    if (!t) epoch=atomicAdd(&state.fault,0) ? 0 : ++state.seq[b];
    __syncthreads();
    if (!epoch) return;
    const int bank=epoch&1;
    for (int hop=1;hop<(Host?2:R);++hop) {
        auto* dst=reinterpret_cast<uint4*>(mesh.box[Host?r:(r+hop)%R]->data[bank][r]);
        for (int i=first;i<n/width;i+=step) {
            dst[i]=encode<T>(x+i*width);
        }
    }
    __threadfence_system();
    __syncthreads();
    if (!t) {
        if (Host) publish(mesh.box[r]->ready[bank][r][b],epoch);
        else for(int j=0;j<R;++j) if(j!=r) publish(mesh.box[j]->ready[bank][r][b],epoch);
        for(int j=0;j<R;++j) if(j!=r && !wait(mesh.box[Host?j:r]->ready[bank][j][b],epoch)) {
            atomicExch(&state.fault,1);
            epoch=0;
            break;
        }
    }
    __syncthreads();
    if (!epoch) return;
    for(int i=first;i<n/width;i+=step) {
        uint4 packet[R];
#pragma unroll
        for (int j=0;j<R;++j) {
            if (r==j) {
                packet[j]=encode<T>(x+i*width);
            } else {
                auto* p=reinterpret_cast<const uint4*>(mesh.box[Host?j:r]->data[bank][j])+i;
                auto& v=packet[j];
                asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p) : "memory");
            }
        }
#pragma unroll
        for (int a=0;a<width;++a) {
            auto v=[&](int j){return extract<T>(packet[j],a);};
            T sum=add(v(0),v(1));
            if constexpr (R==4) sum=add(sum,add(v(2),v(3)));
            x[i*width+a]=float(sum);
        }
    }
}

template<class T> __global__ void pack(const float* x,T* out,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) out[i]=wire<T>(x[i]);
}
template<class T> __global__ void combine(const T* a,const T* b,T* partial,float* out,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) {
        T v=add(a[i],b[i]);
        if (partial) partial[i]=v;
        else out[i]=float(v);
    }
}
} // namespace

struct Transport::Impl {
    struct Rank {
        int dev{};
        void* buf[3]{};
        void* bounce{};
        cudaEvent_t ready{}, consumed{};
    } q[4];
    Mesh mesh{};
    Probe link{};
    TransportConfig cfg{};
    int cap{};
    TransportCounts counts{};

    void device(int i) const { check(cudaSetDevice(q[i].dev),"select transport rank"); }
    ~Impl() {
        int saved=0;
        cudaGetDevice(&saved);
        for(int i=0;i<mesh.size;++i) {
            auto& a=q[i];
            cudaSetDevice(a.dev);
            for (auto b:a.buf) if (b) cudaFree(b);
            if (a.bounce) cudaFreeHost(a.bounce);
            if (a.ready) cudaEventDestroy(a.ready);
            if (a.consumed) cudaEventDestroy(a.consumed);
            if (mesh.state[i]) cudaFree(mesh.state[i]);
            if (mesh.box[i]) {
                if(link.peer) cudaFree(mesh.box[i]);
                else cudaFreeHost(mesh.box[i]);
            }
        }
        cudaSetDevice(saved);
    }
    void edge(int from,int to,cudaEvent_t event,const cudaStream_t* s) {
        device(from);
        check(cudaEventRecord(event,s[from]),"publish transfer");
        device(to);
        check(cudaStreamWaitEvent(s[to],event,0),"wait transfer");
    }
    template<class T,int R> void run(float* const* x,int n,const cudaStream_t* s,Algorithm algo) {
        if (algo==Algorithm::Posted || algo==Algorithm::Mapped) {
            for (int r=0;r<R;++r) {
                device(r);
                if (algo==Algorithm::Posted) exchange<T,false,R><<<blocks,256,0,s[r]>>>(mesh,r,x[r],n);
                else exchange<T,true,R><<<blocks,256,0,s[r]>>>(mesh,r,x[r],n);
                check(cudaGetLastError(),"small reduction");
            }
            return;
        }
        const bool dma=algo==Algorithm::PinnedDma;
        const int grid=(n+255)/256;
        for (int r=0;r<R;++r) {
            device(r);
            pack<<<grid,256,0,s[r]>>>(x[r],static_cast<T*>(q[r].buf[0]),n);
            check(cudaGetLastError(),"wire pack");
        }
        // One staging bank per rank, explicitly returned to its producer
        // before reuse. XOR exchanges share the same ordered pair tree.
        for (int hop=1;hop<R;hop*=2) {
            const int k=hop-1;
            for(int r=0;r<R;++r) {
                device(r);
                if (dma) check(cudaMemcpyAsync(q[r].bounce,q[r].buf[k],n*sizeof(T),
                                             cudaMemcpyDeviceToHost,s[r]),"D2H");
                check(cudaEventRecord(q[r].ready,s[r]),"wire ready");
            }
            for(int r=0;r<R;++r) {
                device(r);
                auto& src=q[r^hop];
                check(cudaStreamWaitEvent(s[r],src.ready,0),"wait producer");
                check(cudaMemcpyAsync(q[r].buf[2],dma?src.bounce:src.buf[k],n*sizeof(T),
                      dma?cudaMemcpyHostToDevice:cudaMemcpyDeviceToDevice,s[r]),"wire receive");
                check(cudaEventRecord(q[r].consumed,s[r]),"release bank");
            }
            for(int r=0;r<R;++r) {
                device(r);
                auto& a=q[r];
                auto* local=static_cast<T*>(a.buf[k]);
                auto* remote=static_cast<T*>(a.buf[2]);
                T* partial=2*hop<R?static_cast<T*>(a.buf[1]):nullptr;
                combine<<<grid,256,0,s[r]>>>((r&hop)?remote:local,(r&hop)?local:remote,partial,x[r],n);
                check(cudaGetLastError(),"wire reduction");
                check(cudaStreamWaitEvent(s[r],q[r^hop].consumed,0),"return bank");
            }
        }
    }
};

Transport::Transport(int ranks,const int* devices,int cap,TransportConfig cfg) : p(new Impl) {
    if ((ranks!=2 && ranks!=4) || cap<=0 || cap>INT_MAX-256)
        throw std::invalid_argument("transport geometry");
    Restore restore;
    if (auto v=std::getenv("TUNDRA_MGPU_FP32"); v && std::atoi(v)) cfg.wire=WireFormat::FP32_Strict;
    p->cfg=cfg;
    p->cap=cap;
    p->link=probe(ranks,devices,cfg);
    for(int i=0;i<ranks;++i) {
        auto& a=p->q[i];
        a.dev=devices[i];
        p->device(i);
        ++p->mesh.size;
        check(cudaEventCreateWithFlags(&a.ready,cudaEventDisableTiming),"ready event");
        check(cudaEventCreateWithFlags(&a.consumed,cudaEventDisableTiming),"consumed event");
        for(int j=0;j<3;++j) if(j!=1 || ranks==4)
            check(cudaMalloc(&a.buf[j],size_t(cap)*(cfg.wire==WireFormat::FP32_Strict?4:2)),"wire buffer");
        if (!p->link.peer)
            check(cudaHostAlloc(&a.bounce,size_t(cap)*4,cudaHostAllocPortable),"DMA bank");
        if (p->link.spin) {
            auto& m=p->mesh;
            check(cudaMalloc(&m.state[i],sizeof(State)),"epoch state");
            check(cudaMemset(m.state[i],0,sizeof(State)),"reset epoch");
            if(p->link.peer) {
                check(cudaMalloc(&m.box[i],sizeof(Mail)),"peer inbox");
                check(cudaMemset(m.box[i],0,sizeof(Mail)),"reset inbox");
            } else {
                check(cudaHostAlloc(&m.box[i],sizeof(Mail),cudaHostAllocPortable|cudaHostAllocMapped),"host inbox");
                std::memset(m.box[i],0,sizeof(Mail));
            }
            check(cudaDeviceSynchronize(),"prepare inbox");
        }
    }
}
Transport::~Transport()=default;
Probe Transport::links() const { return p->link; }
TransportCounts Transport::counts() const { return p->counts; }
Algorithm Transport::select(int n, SizeClass kind) const {
    if(n<=0 || n>p->cap) throw std::out_of_range("transport capacity");
    size_t bytes=size_t(n)*(p->cfg.wire==WireFormat::FP32_Strict?4:2);
    if (kind==SizeClass::SmallDecode && p->link.spin && bytes<=slot_bytes && bytes%16==0) {
        if (p->link.peer) return Algorithm::Posted;
        if (p->mesh.size==2 || n<=2048) return Algorithm::Mapped;
    }
    return !p->link.peer ? Algorithm::PinnedDma :
           p->mesh.size==4 ? Algorithm::Xor4 : Algorithm::UvaD2D;
}
void Transport::all_reduce(float* const* x,int n,const cudaStream_t* s,SizeClass kind) {
    Restore restore;
    Algorithm algo=select(n,kind);
    ++p->counts.reductions;
    auto dispatch=[&]<int R>() {
        if(p->cfg.wire==WireFormat::FP32_Strict) p->run<float,R>(x,n,s,algo);
        else p->run<B,R>(x,n,s,algo);
    };
    if(p->mesh.size==2) dispatch.template operator()<2>();
    else dispatch.template operator()<4>();
}
void Transport::transfer(int from,const void* src,int to,void* dst,size_t bytes,const cudaStream_t* s) {
    if (from<0 || to<0 || from>=p->mesh.size || to>=p->mesh.size || from==to ||
        !bytes || bytes>size_t(p->cap)*4) throw std::invalid_argument("transfer geometry");
    Restore restore;
    ++p->counts.transfers;
    auto& a=p->q[from];
    p->device(from);
    if(!p->link.peer) check(cudaMemcpyAsync(a.bounce,src,bytes,cudaMemcpyDeviceToHost,s[from]),"stage D2H");
    p->edge(from,to,a.ready,s);
    check(cudaMemcpyAsync(dst,p->link.peer?src:a.bounce,bytes,
          p->link.peer?cudaMemcpyDeviceToDevice:cudaMemcpyHostToDevice,s[to]),"stage receive");
    p->edge(to,from,p->q[to].consumed,s);
}
void Transport::check_faults() const {
    Restore restore;
    if(p->link.spin) for(int r=0;r<p->mesh.size;++r) {
        p->device(r);
        State state{};
        check(cudaMemcpy(&state,p->mesh.state[r],sizeof(state),cudaMemcpyDeviceToHost),"fault read");
        if(state.fault) throw std::runtime_error("transport watchdog expired");
    }
}
} // namespace tundra::mgpu
