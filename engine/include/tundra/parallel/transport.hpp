// SPDX-License-Identifier: MIT
#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>
#include <memory>

namespace tundra::mgpu {
enum class BackendPolicy { Auto, P2PPosted, MappedHostSpin, HostStagedDma };
enum class WireFormat { BF16_FP32Acc, FP32_Strict };
enum class SizeClass { SmallDecode, MediumWindow, LargePrefill, StageBoundary };
enum class Algorithm { Posted, Mapped, UvaD2D, Xor4, PinnedDma };

struct TransportConfig {
    BackendPolicy policy = BackendPolicy::Auto;
    WireFormat wire = WireFormat::BF16_FP32Acc;
    bool allow_spin_kernels = true;
    bool force_p2p_off = false;
};

struct Probe {
    bool peer = false, spin = false;
    int verified = 0, peer_calls = 0;
};
Probe probe(int ranks, const int* devices, TransportConfig config);

// One ordered sequence per transport. During capture fork the participating
// streams from a single root and join them before ending capture. Buffers and
// this object must outlive every execution of that graph.
class Transport {
    struct Impl;
    std::unique_ptr<Impl> p;
public:
    Transport(int ranks, const int* devices, int max_elements, TransportConfig config = {});
    ~Transport();
    Probe links() const;
    Algorithm select(int elements, SizeClass kind) const;
    void all_reduce(float* const* values, int elements, const cudaStream_t* streams,
                    SizeClass kind = SizeClass::SmallDecode);
    // Point-to-point activation transfer with a reverse completion edge.
    void transfer(int from, const void* src, int to, void* dst, size_t bytes,
                  const cudaStream_t* streams);
    void check_faults() const; // after synchronizing all work
};
} // namespace tundra::mgpu
