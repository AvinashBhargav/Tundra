// Host-only model for the transfer fence test. Copies stay pending until
// synchronization so premature page reuse or missing waits affect the result.
#pragma once
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

using cudaStream_t = void*;
using cudaGraphExec_t = void*;
using cudaEvent_t = int*;
enum { cudaSuccess, cudaErrorMemoryAllocation, cudaHostAllocDefault, cudaMemcpyDeviceToHost,
       cudaMemcpyHostToDevice, cudaEventDisableTiming };
inline std::vector<std::function<void()>> pending;
inline int fences = 0;
inline int cudaHostAlloc(void** p, size_t n, int) {
    *p = std::malloc(n);
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
inline void cudaFreeHost(void* p) { std::free(p); }
inline int cudaMemcpyAsync(void* dst, const void* src, size_t n, int, cudaStream_t) {
    pending.emplace_back([=] { std::memcpy(dst, src, n); });
    return 0;
}
inline int cudaStreamSynchronize(cudaStream_t) {
    for (auto& transfer : pending) transfer();
    pending.clear();
    return 0;
}
inline int cudaEventCreateWithFlags(cudaEvent_t* e, int) { *e = &fences; return 0; }
inline int cudaEventRecord(cudaEvent_t, cudaStream_t) { return 0; }
inline int cudaEventSynchronize(cudaEvent_t e) { ++*e; return cudaStreamSynchronize(nullptr); }
inline void cudaEventDestroy(cudaEvent_t) {}
inline const char* cudaGetErrorString(int) { return "transfer error"; }
inline int cudaGetLastError() { return 0; }
