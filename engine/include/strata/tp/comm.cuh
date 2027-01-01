// SPDX-License-Identifier: MIT
#pragma once
#include "strata/tp/comm.hpp"
namespace strata::tp {
// Issue one vectorized transfer per destination, on the source stream.
// CUDA 12.8 rejects peer DMA during capture. Interleaving multiple BAR
// targets in one warp also loses most of the outbound PCIe bandwidth.
// The caller orders the consumer with a graph edge or a step word.
static __global__ void post_vectors(uint4* dst, const uint4* src, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}
inline void post_copy(void* dst, const void* src, size_t bytes, cudaStream_t source) {
    if (!dst || !src || !bytes || bytes/16 > 0x7fffffff ||
        ((uintptr_t(dst) | uintptr_t(src) | bytes) & 15))
        throw std::invalid_argument("TP post_copy requires aligned vectors");
    const auto n = unsigned(bytes/16);
    post_vectors<<<(n+255)/256,256,0,source>>>(static_cast<uint4*>(dst),
                                              static_cast<const uint4*>(src),n);
    check(cudaPeekAtLastError(),"TP posted copy");
}

// Optional stream handshakes inside one resident verifier graph. Only
// CUDA events at the entrance and exit cross devices. Each participant
// polls its own memory and stores a single aligned word on its peer.
// There is one outstanding step. No peer can publish the next result
// until the primary has consumed the current one and released its input.
struct alignas(128) StepWord { Word value; };
template<int R> struct Steps {
    StepWord* local[R];  // [0] sequence, [1..R-1] ready or complete
};

static __device__ __forceinline__ void wait_step(StepWord* local, Word step, unsigned* error) {
    if (*reinterpret_cast<volatile unsigned*>(error)) return;
    const auto start = clock64();
    while (*reinterpret_cast<volatile Word*>(&local->value) != step) {
        if (clock64()-start > 500000000ULL) { atomicOr(error,8u); return; }
    }
    __threadfence_system();
}

template<int R, bool Start>
static __global__ void step_primary(const __grid_constant__ Steps<R> steps, unsigned* error) {
    __shared__ Word tag;
    if (!threadIdx.x) {
        if constexpr (Start) ++steps.local[0][0].value;
        tag = steps.local[0][0].value;
    }
    __syncthreads();
    const int g = threadIdx.x+1;
    if (g >= R) return;
    if constexpr (Start) {
        __threadfence_system();
        *reinterpret_cast<volatile Word*>(&steps.local[g][1].value) = tag;
    } else wait_step(&steps.local[0][g],tag,error);
}

template<int R, bool Start>
static __global__ void step_peer(const __grid_constant__ Steps<R> steps, int g, unsigned* error) {
    if (threadIdx.x) return;
    auto& tag = steps.local[g][0].value;
    if constexpr (Start) {
        ++tag;
        wait_step(&steps.local[g][1],tag,error);
    } else {
        __threadfence_system();
        *reinterpret_cast<volatile Word*>(&steps.local[0][g].value) = tag;
    }
}

constexpr int threads = 256;
// Fast path capacity in packed pairs. The four-way split uses a
// quarter of this grid. Larger tensors can be submitted in chunks.
constexpr int max_pairs = 16 * 8192 / 2;
constexpr int max_blocks = (max_pairs + threads - 1) / threads;

template<int R> struct Mailbox {
    static_assert(R == 2 || R == 4);
    Word* inbox[R];                 // each: 2 * R * max_pairs words, zeroed
    unsigned* epoch;                // local: max_blocks counters, zeroed
    unsigned* error;                // sticky: 1 timeout, 2 nonfinite or overflow
};

// The trunk consumes only rank zero's latent. Send one exact float plus a
// replay epoch per store. Each sender advances on the same stream as its
// previous publication. The next input is published after rank zero reads
// the entire result, including in a captured, variable-width verification.
template<int R>
static __global__ void posted_root(const __grid_constant__ Mailbox<R> box, int rank, float* x) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ unsigned tag;
    if (!threadIdx.x) tag = ++box.epoch[blockIdx.x];
    __syncthreads();
    const int offset = (tag & 1u) * R * max_pairs + i;
    auto* inbox = reinterpret_cast<volatile Word*>(box.inbox[0]) + offset;
    float sum = x[i];
    if (rank) {
        inbox[rank * max_pairs] = (Word(tag) << 32) | __float_as_uint(sum);
        __threadfence_system();
        return;
    }
    #pragma unroll
    for (int src = 1; src < R; ++src) {
        const auto start = clock64();
        Word p;
        while (unsigned((p = inbox[src * max_pairs]) >> 32) != tag) {
            if (clock64() - start > 1000000000ULL) { atomicOr(box.error, 1u); return; }
        }
        sum += __uint_as_float(unsigned(p));
    }
    if (!isfinite(sum)) atomicOr(box.error, 2u);
    x[i] = sum;
}

template<int R>
static __global__ void gathered_root(const float* x, const float* peers, float* dst,
                                     int stride, int n, unsigned* error,
                                     float* second=nullptr, int first_count=0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float sum = x[i];
    #pragma unroll
    for (int src = 1; src < R; ++src) sum += peers[(src - 1) * stride + i];
    if (!isfinite(sum)) atomicOr(error, 2u);
    if (second && i>=first_count) second[i-first_count]=sum;
    else dst[i] = sum;
}

// One 8-byte PCIe write carries its own readiness tag. No remote polling.
// Per-block counters advance on replay, including variable-size windows. A
// sender cannot reuse a bank until that receiver has published the next bank.
// Each CTA polls for the matching CTA on each peer. Use a bounded
// sub-window below when the full grid could exhaust the SMs.
template<int R>
static __global__ void exchange(const __grid_constant__ Mailbox<R> box, int rank, float2* x, int pairs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ unsigned tag;
    if (!threadIdx.x) tag = ++box.epoch[blockIdx.x];
    __syncthreads();
    if (i >= pairs || *reinterpret_cast<volatile unsigned*>(box.error)) return;
    const auto v = x[i];
    if (!(fabsf(v.x) <= 65504.f && fabsf(v.y) <= 65504.f)) atomicOr(box.error, 2u);
    const auto h = __floats2half2_rn(v.x, v.y);
    const Word packet = (Word(tag) << 32) | __half_as_ushort(h.x) | (Word(__half_as_ushort(h.y)) << 16);
    const int base = (tag & 1u) * R * max_pairs + i;
    #pragma unroll
    for (int dst = 0; dst < R; ++dst) if (dst != rank)
        reinterpret_cast<volatile Word*>(box.inbox[dst])[base + rank * max_pairs] = packet;
    float2 sum = {};
    #pragma unroll
    for (int src = 0; src < R; ++src) {
        Word p = packet;
        if (src != rank) {
            auto addr = reinterpret_cast<volatile Word*>(box.inbox[rank]) + base + src * max_pairs;
            const auto t = clock64();
            while (unsigned((p = *addr) >> 32) != tag) {
                if (clock64() - t > 1000000000ULL) { atomicOr(box.error, 1u); return; }
            }
        }
        sum.x += __half2float(__ushort_as_half(static_cast<unsigned short>(p)));
        sum.y += __half2float(__ushort_as_half(static_cast<unsigned short>(p >> 16)));
    }
    x[i] = sum;
}

static __device__ __forceinline__ Word tagged(unsigned tag, float2 v, unsigned* error) {
    if (!(fabsf(v.x) <= 65504.f && fabsf(v.y) <= 65504.f)) atomicOr(error, 2u);
    const auto h = __floats2half2_rn(v.x, v.y);
    return (Word(tag) << 32) | __half_as_ushort(h.x) | (Word(__half_as_ushort(h.y)) << 16);
}

static __device__ __forceinline__ float2 receive(volatile Word* addr, unsigned tag, unsigned* error) {
    const auto start = clock64();
    Word p;
    while (unsigned((p = *addr) >> 32) != tag) {
        if (clock64() - start > 1000000000ULL) { atomicOr(error, 1u); return {}; }
    }
    return {__half2float(__ushort_as_half(static_cast<unsigned short>(p))),
            __half2float(__ushort_as_half(static_cast<unsigned short>(p >> 16)))};
}

// All-to-all writes congest a four-card PCIe root. Each lane instead
// reduces one quarter and returns its sum. Like the DMA path both sends
// round to FP16. The two halves of each source mailbox are independent.
static __global__ void split_four(const __grid_constant__ Mailbox<4> box, int rank, float2* x, int shard) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ unsigned tag;
    if (!threadIdx.x) tag = ++box.epoch[blockIdx.x];
    __syncthreads();
    if (i >= shard || *reinterpret_cast<volatile unsigned*>(box.error)) return;
    const int base = (tag & 1u) * 4 * max_pairs + i;
    volatile Word* local = box.inbox[rank] + base;
    constexpr int result = max_pairs / 2;
    #pragma unroll
    for (int k = 1; k < 4; ++k) {
        const int dst = (rank + k) & 3;
        reinterpret_cast<volatile Word*>(box.inbox[dst])[base + rank*max_pairs] =
            tagged(tag, x[dst*shard+i], box.error);
    }
    float2 sum{};
    const float2 self = x[rank*shard+i];
    #pragma unroll
    for (int src = 0; src < 4; ++src) {
        const auto v = src == rank ? __half22float2(__floats2half2_rn(self.x,self.y)) :
            receive(local + src*max_pairs, tag, box.error);
        sum.x += v.x;
        sum.y += v.y;
    }
    const Word packet = tagged(tag, sum, box.error);
    #pragma unroll
    for (int k = 1; k < 4; ++k) {
        const int dst = (rank + k) & 3;
        reinterpret_cast<volatile Word*>(box.inbox[dst])[base + rank*max_pairs + result] = packet;
    }
    #pragma unroll
    for (int src = 0; src < 4; ++src)
        x[src*shard+i] = src == rank ? __half22float2(__floats2half2_rn(sum.x,sum.y)) :
            receive(local + src*max_pairs + result, tag, box.error);
}

template<int R>
inline void decode(Mailbox<R> box, int rank, float* x, int count, cudaStream_t stream, bool split = true) {
    if (rank < 0 || rank >= R || count <= 0 || count % 2 || count > 2 * max_pairs)
        throw std::invalid_argument("invalid peer decode extent");
    // Bound the polling grid to 32 blocks, including on smaller meshes.
    constexpr int chunk = 32*threads*2;
    while (count > chunk && (R == 2 || !split)) {
        exchange<R><<<32,threads,0,stream>>>(box,rank,reinterpret_cast<float2*>(x),chunk/2);
        x += chunk;
        count -= chunk;
    }
    if constexpr (R == 4) {
        if (!split) {
            exchange<R><<<(count / 2 + threads - 1) / threads, threads, 0, stream>>>(
                box, rank, reinterpret_cast<float2*>(x), count / 2);
            check(cudaPeekAtLastError(), "peer exchange");
            return;
        }
        if (count % 8) throw std::invalid_argument("invalid 4-rank shard");
        split_four<<<(count / 8 + threads - 1) / threads, threads, 0, stream>>>(
            box, rank, reinterpret_cast<float2*>(x), count / 8);
    } else {
        exchange<R><<<(count / 2 + threads - 1) / threads, threads, 0, stream>>>(
            box, rank, reinterpret_cast<float2*>(x), count / 2);
    }
    check(cudaPeekAtLastError(), "peer decode");
}

// Large chunks: local pack, reduce-scatter by copy engine, local FP32 sum in
// rank order, all-gather the rounded result. Only one shard per peer per hop.
struct Dma {
    __half2 *send, *recv, *out;     // count/2 pairs each
    cudaEvent_t sent, gathered;     // disable timing
    cudaStream_t stream;
    float* x;
    unsigned* error;
};

// The trunk owns one copy of the prompt. Split its packet between the
// remote ranks, then let each fan out its own stripe on the peer mesh.
// Disjoint writes need only the ready events before expert computation.
template<int R> struct Stripes {
    uint4* packet[R];
    void* partial[R];
};

inline int allocation_device(const void* p) {
    cudaPointerAttributes a{};
    check(cudaPointerGetAttributes(&a,p),"TP allocation device");
    return a.device;
}

// The root injects its packet once, divided among the other ranks.
// Relay each stripe to one destination per DMA rather than alternating
// writes to several BARs. The caller joins all source streams before use.
template<int R>
inline void broadcast_stripe(Stripes<R> dst, int rank, int vectors, cudaStream_t stream) {
    static_assert(R==2 || R==4);
    if (rank<=0 || rank>=R || vectors<=0) throw std::invalid_argument("TP packet geometry");
    const size_t first=size_t(vectors)*(rank-1)/(R-1);
    const size_t end=size_t(vectors)*rank/(R-1);
    if (end==first) return;
    const size_t bytes=(end-first)*sizeof(uint4);
    check(cudaMemcpyAsync(dst.packet[rank]+first,dst.packet[0]+first,
                          bytes,cudaMemcpyDeviceToDevice,stream),
          "TP packet stripe");
    for (int hop=1;hop<R-1;++hop) {
        const int to=1+(rank-1+hop)%(R-1);
        check(cudaMemcpyAsync(dst.packet[to]+first,dst.packet[rank]+first,
                              bytes,cudaMemcpyDeviceToDevice,stream),
              "TP packet relay");
    }
}

// Consecutive XOR phases give each rank a distinct destination. Keep all
// 32 bits until sum_shard reduces the aligned packets in rank order.
template<int R>
inline void scatter_float_stripes(Stripes<R> dst, int rank, const float2* values, int shard,
                                  cudaStream_t stream) {
    static_assert(R==2 || R==4);
    if (rank<0 || rank>=R || !values || shard<=0) throw std::invalid_argument("TP shard geometry");
    const size_t bytes=size_t(shard)*sizeof(float2);
    for (int hop=1;hop<R;++hop) {
        const int to=rank^hop;
        auto* out=static_cast<float2*>(dst.partial[to])+size_t(rank)*shard;
        check(cudaMemcpyAsync(out,values+size_t(to)*shard,bytes,cudaMemcpyDeviceToDevice,stream),
              "TP reduce stripe");
    }
    const auto offset=size_t(rank)*shard;
    check(cudaMemcpyAsync(static_cast<float2*>(dst.partial[rank])+offset,values+offset,bytes,
                          cudaMemcpyDeviceToDevice,stream),"TP local stripe");
}

// Optional packed prompt transport. Each warp sends 64 consecutive values
// and one FP32 scale. Store all scales after the codes to keep the bulk
// writes contiguous. Each independently exchanged stripe must contain a
// whole number of warps, including the last block.
template<bool Packed>
static __device__ __forceinline__ void send_pair(__half2* dst, int index, int pairs,
                                                 float2 v, unsigned* error, bool whole_blocks) {
    if (!(fabsf(v.x)<=65504.f && fabsf(v.y)<=65504.f)) atomicOr(error,2u);
    if constexpr (Packed) {
        float peak=fmaxf(fabsf(v.x),fabsf(v.y));
        #pragma unroll
        for (int mask=16;mask;mask>>=1)
            peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,mask));
        const float scale=peak*(1.f/127.f);
        const float inv=scale>0.f ? 1.f/scale : 0.f;
        auto* codes=reinterpret_cast<char2*>(dst);
        codes[index]=make_char2(__float2int_rn(v.x*inv),__float2int_rn(v.y*inv));
        auto* scales=reinterpret_cast<float*>(codes+pairs);
        // Avoid a separate four-byte PCIe transaction for every warp.
        // Only use a CTA barrier if every sender has a full last block.
        if (whole_blocks && blockDim.x==256) {
            __shared__ float grouped[8];
            if (!(threadIdx.x&31)) grouped[threadIdx.x/32]=scale;
            __syncthreads();
            if (threadIdx.x<8) scales[(index-threadIdx.x)/32+threadIdx.x]=grouped[threadIdx.x];
        } else if (!(index&31)) scales[index/32]=scale;
    } else dst[index]=__floats2half2_rn(v.x,v.y);
}

template<bool Packed>
static __device__ __forceinline__ float2 read_pair(const __half2* src,int index,int pairs) {
    if constexpr (Packed) {
        const auto* codes=reinterpret_cast<const char2*>(src);
        const auto v=codes[index];
        const float scale=reinterpret_cast<const float*>(codes+pairs)[index/32];
        return make_float2(float(v.x)*scale,float(v.y)*scale);
    } else return __half22float2(src[index]);
}

// Pair (0,1) and (2,3), then (0,2) and (1,3). Each sender writes the
// half its partner retains. The second stage sends half of the retained
// region. Rank-local inputs stay FP32 through the final addition.
template<int R,int Stage,bool Packed=false>
static __global__ void butterfly_step(const __grid_constant__ Stripes<R> boxes, int rank, const float2* x,
                                      int shard, float2* result, unsigned* error, __half2* compact=nullptr) {
    static_assert((R==4 || R==2) && Stage>=0 && (1<<Stage)<=R);
    constexpr int scale=R>>Stage;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=shard*(scale>1 ? scale/2 : 1)) return;
    const int half=R/2*shard;
    const int first=(rank&1)*half;
    const int split=(rank>>1)*shard;
    const auto* src=static_cast<const __half2*>(boxes.partial[rank]);
    if constexpr (Stage==0) {
        const auto v=x[half-first+i];
        send_pair<Packed>(static_cast<__half2*>(boxes.partial[rank^1]),i,half,v,error,shard%256==0);
    } else {
        const int j=(scale>1 ? shard-split : split)+i;
        const auto a=x[first+j], b=read_pair<Packed>(src,j,half);
        float2 v=make_float2(a.x+b.x,a.y+b.y);
        if constexpr (scale>1) {
            send_pair<Packed>(static_cast<__half2*>(boxes.partial[rank^2])+half,i,shard,v,error,shard%256==0);
        } else {
            if constexpr (R==4) {
                const auto c=read_pair<Packed>(src+half,i,shard);
                v.x+=c.x; v.y+=c.y;
            }
            if (compact) {
                send_pair<Packed>(compact,first+j,R*shard,v,error,shard%256==0);
            } else {
                if (!(isfinite(v.x) && isfinite(v.y))) atomicOr(error,2u);
                result[first+j]=v;
            }
        }
    }
}

template<int R>
inline void butterfly_begin(Stripes<R> boxes, int rank, const float2* src, int shard,
                             unsigned* error, cudaStream_t stream, bool packed) {
    const int blocks=(shard*(R/2)+255)/256;
    if (packed) {
        if (shard%32) throw std::invalid_argument("Packed exchange needs whole warps");
        butterfly_step<R,0,true><<<blocks,256,0,stream>>>(boxes,rank,src,shard,nullptr,error);
    } else butterfly_step<R,0><<<blocks,256,0,stream>>>(boxes,rank,src,shard,nullptr,error);
    check(cudaPeekAtLastError(),"TP butterfly initial post");
}

// All producers must submit stage zero and record 'ready' on their
// compute streams before this call. The caller joins the final stores.
template<int R,bool Packed=false>
inline void butterfly_finish(Stripes<R> boxes, const float2* const* src, int shard, float2* out,
                              cudaStream_t* streams, cudaEvent_t* ready, cudaEvent_t* paired,
                              unsigned* const* errors, __half2* compact=nullptr) {
    const int blocks=(shard+255)/256;
    for (int g=0;g<R;++g) {
        check(cudaSetDevice(stream_device(streams[g])),"TP butterfly rank");
        check(cudaStreamWaitEvent(streams[g],ready[g^1],0),"TP butterfly half");
        butterfly_step<R,1,Packed><<<blocks,256,0,streams[g]>>>(boxes,g,src[g],shard,out,errors[g],compact);
        check(cudaPeekAtLastError(),"TP butterfly pair");
        if constexpr (R==4) check(cudaEventRecord(paired[g],streams[g]),"TP pair ready");
    }
    if constexpr (R==4) for (int g=0;g<R;++g) {
        check(cudaSetDevice(stream_device(streams[g])),"TP butterfly gather");
        check(cudaStreamWaitEvent(streams[g],paired[g^2],0),"TP butterfly quarter");
        butterfly_step<R,2,Packed><<<blocks,256,0,streams[g]>>>(boxes,g,src[g],shard,out,errors[g],compact);
        check(cudaPeekAtLastError(),"TP butterfly finish");
    }
    check(cudaSetDevice(stream_device(streams[0])),"TP butterfly primary");
}

// Use an independent inbox for the last gather. Expand after the producer
// streams have joined so the primary can keep its residual stream in FP32.
template<bool Packed=false>
static __global__ void expand_pairs(const __half2* inbox, float2* output, int pairs) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<pairs) output[i]=read_pair<Packed>(inbox,i,pairs);
}

// Each source posts one contiguous shard to every destination's private
// inbox. No producer writes over another rank's input or expert scratch.
template<int R, bool Half>
static __global__ void scatter_parts(const __grid_constant__ Stripes<R> dst, int rank, const float2* x, int shard, unsigned* error) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= R*shard) return;
    const auto v = x[i];
    const int to = i/shard, at = rank*shard + i%shard;
    if constexpr (Half) {
        if (!(fabsf(v.x) <= 65504.f && fabsf(v.y) <= 65504.f)) atomicOr(error,2u);
        static_cast<__half2*>(dst.partial[to])[at] = __floats2half2_rn(v.x,v.y);
    } else {
        static_cast<float2*>(dst.partial[to])[at] = v;
    }
}

template<int R, bool Half>
static __global__ void sum_shard(const void* parts, float2* dst, int shard, unsigned* error) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= shard) return;
    float2 sum{};
    #pragma unroll
    for (int g=0; g<R; ++g) {
        float2 v;
        if constexpr (Half) v = __half22float2(static_cast<const __half2*>(parts)[g*shard+i]);
        else v = static_cast<const float2*>(parts)[g*shard+i];
        if (g == 0) sum = v;
        else { sum.x += v.x; sum.y += v.y; }
    }
    if (!(isfinite(sum.x) && isfinite(sum.y))) atomicOr(error,2u);
    dst[i] = sum;
}

static __global__ void pack(Dma d, int pairs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    auto v = reinterpret_cast<float2*>(d.x)[i];
    if (!(fabsf(v.x) <= 65504.f && fabsf(v.y) <= 65504.f)) atomicOr(d.error, 2u);
    d.send[i] = __floats2half2_rn(v.x, v.y);
}

// Rank zero already wrote its slice locally. The other ranks returned
// one compact contiguous packet apiece, with an optional inter-rank pad.
template<int R>
static __global__ void unpack_columns(const __half2* packets, float2* out,
                                       int stride, int width, int pairs) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int src=blockIdx.y;
    if (i<pairs)
        out[(i/width*R+src+1)*width+i%width]=__half22float2(packets[src*stride+i]);
}

template<int R>
static __global__ void reduce(Dma d, int rank, int shard) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= shard) return;
    float2 s = {};
    #pragma unroll
    for (int j = 0; j < R; ++j) {
        const auto h = (j == rank ? d.send : d.recv)[j * shard + i];
        const auto v = __half22float2(h);
        s.x += v.x;
        s.y += v.y;
    }
    if (!(fabsf(s.x) <= 65504.f && fabsf(s.y) <= 65504.f)) atomicOr(d.error, 2u);
    d.out[rank * shard + i] = __floats2half2_rn(s.x, s.y);
}

static __global__ void unpack(Dma d, int pairs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pairs) reinterpret_cast<float2*>(d.x)[i] = __half22float2(d.out[i]);
}

template<int R>
inline void prefill(Dma* p, int count) {
    static_assert(R == 2 || R == 4);
    if (count <= 0 || count % (2 * R)) throw std::invalid_argument("invalid peer DMA extent");
    Restore restore;
    const int pairs = count / 2, shard = pairs / R, grid = (pairs + threads - 1) / threads;
    const size_t bytes = shard * sizeof(__half2);
    int devices[R];
    for (int g=0; g<R; ++g) devices[g]=stream_device(p[g].stream);
    for (int g = 0; g < R; ++g) {
        check(cudaSetDevice(devices[g]), "pack rank");
        pack<<<grid, threads, 0, p[g].stream>>>(p[g], pairs);
        for (int k = 1; k < R; ++k) {
            int dst = (g + k) % R;
            check(cudaMemcpyAsync(p[dst].recv + g * shard, p[g].send + dst * shard,
                                      bytes, cudaMemcpyDeviceToDevice, p[g].stream), "scatter");
        }
        check(cudaEventRecord(p[g].sent, p[g].stream), "sent");
    }
    for (int g = 0; g < R; ++g) {
        check(cudaSetDevice(devices[g]), "reduce rank");
        for (int j = 0; j < R; ++j) if (j != g)
            check(cudaStreamWaitEvent(p[g].stream, p[j].sent, 0), "wait scatter");
        reduce<R><<<(shard + threads - 1) / threads, threads, 0, p[g].stream>>>(p[g], g, shard);
        for (int k = 1; k < R; ++k) {
            int dst = (g + k) % R;
            check(cudaMemcpyAsync(p[dst].out + g * shard, p[g].out + g * shard,
                                      bytes, cudaMemcpyDeviceToDevice, p[g].stream), "gather");
        }
        check(cudaEventRecord(p[g].gathered, p[g].stream), "gathered");
    }
    for (int g = 0; g < R; ++g) {
        check(cudaSetDevice(devices[g]), "unpack rank");
        for (int j = 0; j < R; ++j) if (j != g)
            check(cudaStreamWaitEvent(p[g].stream, p[j].gathered, 0), "wait gather");
        unpack<<<grid, threads, 0, p[g].stream>>>(p[g], pairs);
        check(cudaPeekAtLastError(), "unpack");
    }
}

}  // namespace strata::tp
