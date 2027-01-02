// SPDX-License-Identifier: MIT
#include "tundra/parallel/transport.hpp"
#include "strata/tp/comm.hpp"
#include <cuda_bf16.h>
#include <vector>
#include <cstdio>
#include <cstring>
#include <cstdlib>
using namespace tundra::mgpu;
using strata::tp::check;

#ifdef TUNDRA_TEST_WRAP_PEER
// Exercise the driver's negative capability answer, not the force-host shortcut.
static bool no_peer = false;
extern "C" cudaError_t __real_cudaDeviceCanAccessPeer(int*, int, int);
extern "C" cudaError_t __wrap_cudaDeviceCanAccessPeer(int* can, int a, int b) {
    if (!no_peer) return __real_cudaDeviceCanAccessPeer(can, a, b);
    *can = 0;
    return cudaSuccess;
}
#endif

__host__ __device__ static float sample(int i,int r,int epoch) {
    if(i%7==0) return r==0?1.f:r==2?1.f/256:0.f;
    return float(((i*117+r*17+epoch*19)%1871)-900)/8192;
}
__global__ void seed(float* x,int n,int r,int* seq) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) x[i]=sample(i,r,*seq);
}
__global__ void advance(int* p) { ++*p; }

static void test(int ranks,bool off,bool strict,bool no_spin,int loops) {
    int ids[]={0,1,2,3};
    TransportConfig c{};
    c.wire=strict?WireFormat::FP32_Strict:WireFormat::BF16_FP32Acc;
    c.force_p2p_off=off;
    c.allow_spin_kernels=!no_spin;
    constexpr int max_n=2048*128;
    Transport tr(ranks,ids,max_n,c);
    auto links=tr.links();
    std::printf("ranks=%d strict=%d off=%d spin=%d peer=%d verified=%d peer_calls=%d\n",
                ranks,strict,off,links.spin,links.peer,links.verified,links.peer_calls);
    if(off && (links.peer_calls || links.peer)) throw std::runtime_error("forced host probed peer");
#ifdef TUNDRA_TEST_WRAP_PEER
    if (no_peer && (links.peer || links.peer_calls != 1 || !links.spin ||
                    tr.select(2048, SizeClass::SmallDecode) != Algorithm::Mapped))
        throw std::runtime_error("no-peer decode requires mapped spin");
#endif
    if(!off && std::getenv("TUNDRA_TEST_REQUIRE_PEER") && !links.peer)
        throw std::runtime_error("incomplete peer mesh");
    if(no_spin && links.spin) throw std::runtime_error("watchdog");
    strata::tp::Worker worker[4];
    cudaStream_t s[4]{};
    float* x[4]{};
    int* seq[4]{};
    for(int i=0;i<ranks;++i) {
        worker[i].open(i);
        s[i]=worker[i].stream;
        check(cudaMalloc(&x[i],max_n*4),"values");
        check(cudaMalloc(&seq[i],4),"seed");
        check(cudaMemset(seq[i],0,4),"counter");
        check(cudaDeviceSynchronize(),"init");
    }
    // CUDA 12.8 racecheck cannot always track a multi-device graph. The
    // eager mode runs the same kernels with the same event dependencies.
    const bool eager=std::getenv("TUNDRA_TEST_EAGER")!=nullptr;
    int total=0;
    for(int n:{2048,16384,16387,max_n,8192}) {
        SizeClass kind=n==max_n?SizeClass::LargePrefill:SizeClass::SmallDecode;
        auto algo=tr.select(n,kind);
        if(kind==SizeClass::LargePrefill && (algo==Algorithm::Posted || algo==Algorithm::Mapped))
            throw std::runtime_error("prefill policy");
        bool split=algo==Algorithm::Posted || algo==Algorithm::Mapped;
        if(ranks==2 && !strict && n==16384 && links.spin && !split)
            throw std::runtime_error("BF16 verify must use independent graphs");
        check(cudaSetDevice(0),"root");
        auto enqueue=[&] {
            check(cudaSetDevice(0),"root");
            if(!split) check(cudaEventRecord(worker[0].ready,s[0]),"fork");
            for(int i=0;i<ranks;++i) {
                check(cudaSetDevice(i),"rank");
                if(i && !split) check(cudaStreamWaitEvent(s[i],worker[0].ready,0),"join capture");
                advance<<<1,1,0,s[i]>>>(seq[i]);
                seed<<<(n+255)/256,256,0,s[i]>>>(x[i],n,i,seq[i]);
            }
            auto before=tr.counts();
            tr.all_reduce(x,n,s,kind);
            auto after=tr.counts();
            if(after.reductions!=before.reductions+1 || after.transfers!=before.transfers)
                throw std::runtime_error("unexpected transport counts");
            if(split) return;
            for(int i=1;i<ranks;++i) {
                check(cudaSetDevice(i),"record device");
                check(cudaEventRecord(worker[i].done,s[i]),"record done");
                check(cudaSetDevice(0),"join device");
                check(cudaStreamWaitEvent(s[0],worker[i].done,0),"join");
            }
        };
        strata::tp::Graph exec[4];
        int graphs=split?ranks:1;
        if (!eager) {
            cudaGraph_t g[4]{};
            for(int i=0;i<graphs;++i) {
                check(cudaSetDevice(i),"begin device");
                check(cudaStreamBeginCapture(s[i],cudaStreamCaptureModeThreadLocal),"capture");
            }
            enqueue();
            for(int i=graphs-1;i>=0;--i) {
                check(cudaSetDevice(i),"end device");
                check(cudaStreamEndCapture(s[i],g+i),"end");
            }
            for(int i=0;i<graphs;++i) {
                check(cudaSetDevice(i),"instantiate device");
                exec[i].instantiate(g[i]);
                check(cudaGraphDestroy(g[i]),"destroy graph");
            }
        }
        int reps=(n==2048?loops:7);
        for(int j=1;j<=reps;++j) {
            if (eager) enqueue();
            else for(int i=0;i<graphs;++i) {
                check(cudaSetDevice(i),"launch device");
                exec[i].replay(s[i]);
            }
            ++total;
            if(j!=reps && j%101) continue;
            for(int i=0;i<graphs;++i) {
                check(cudaSetDevice(i),"sync device");
                check(cudaStreamSynchronize(s[i]),"replay");
            }
            tr.check_faults();
            std::vector<float> y(n);
            for(int i=0;i<ranks;++i) {
                check(cudaSetDevice(i),"rank");
                check(cudaMemcpy(y.data(),x[i],n*4,cudaMemcpyDeviceToHost),"result");
                for(int k=0;k<n;++k) {
                    auto round=[&](float a){return strict?a:float(__float2bfloat16_rn(a));};
                    auto pair=[&](int j){return round(round(sample(k,j,total))+round(sample(k,j+1,total)));};
                    float ref=ranks==2?pair(0):round(pair(0)+pair(2));
                    if(std::memcmp(&ref,&y[k],4)) throw std::runtime_error("noncanonical reduction");
                }
            }
        }
        std::printf("n=%d algo=%d replays=%d mismatches=0\n",n,int(algo),reps);
    }
    for(int i=0;i<ranks;++i) {
        check(cudaSetDevice(i),"close rank");
        check(cudaFree(x[i]),"free values");
        check(cudaFree(seq[i]),"free seed");
        // Each case owns a fresh process-local mapping. Do not carry it
        // into forced-host cases or provoke duplicate-enable diagnostics.
        if (links.peer) for (int j=0;j<ranks;++j)
            if (i!=j) check(cudaDeviceDisablePeerAccess(j),"unmap peer");
    }
}
int main(int argc,char** argv) {
    int have=0,ranks=argc>1?std::atoi(argv[1]):2;
    if(cudaGetDeviceCount(&have)!=cudaSuccess || have<ranks) return 77;
    try {
#ifdef TUNDRA_TEST_WRAP_PEER
        if (argc == 4 && !std::strcmp(argv[3], "--no-peer")) {
            if (auto* v = std::getenv("TUNDRA_MGPU_NO_SPIN"); v && std::atoi(v)) return 77;
            for (int i = 0; i < 2; ++i) {
                cudaDeviceProp prop{};
                check(cudaGetDeviceProperties(&prop, i), "mapped host capability");
                if (prop.kernelExecTimeoutEnabled || !prop.unifiedAddressing || !prop.canMapHostMemory) return 77;
            }
            unsetenv("TUNDRA_MGPU_FORCE_HOST");
            unsetenv("TUNDRA_TEST_REQUIRE_PEER");
            no_peer = true;
            test(2, false, false, false, 5);
            return 0;
        }
#endif
        for(bool off:{true,false}) for(bool strict:{false,true}) {
            test(ranks,off,strict,false,argc>2?std::atoi(argv[2]):1003);
            test(ranks,off,strict,true,3);
        }
    } catch(const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}
