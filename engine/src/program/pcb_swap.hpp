#pragma once
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/shared_kv_pool.hpp"
#include "strata/core/session.hpp"

namespace strata::program::pcb {

// The scheduler owns this image and keeps its logical slot until restoration.
// Only physical pages are transferable. No graph or device pointer is saved.
class SwapImage {
    uint8_t* host_ = nullptr;
    int32_t prev_[2]{};
    size_t bytes_ = 0;
    int64_t length_ = 0;
    uint64_t generation_ = 0;
    core::ConversationStateSizes sizes_{};

    bool move(core::SessionState& ss, cudaStream_t stream, bool save, std::string& error) {
        auto& binding = *ss.shared_kv;
        auto& arena = *binding.arena;
        const auto pages = core::SharedKvAdmission::prefix_pages(length_, arena.page_size);
        const auto& z = sizes_;
        if (save) ss.flush_gdn_deferred(stream);
        else if (!ss.reset_gdn_deferred(stream) ||
                 !core::shared_kv_prepare_write(ss, 0, length_, stream, error)) return false;

        // The previous window is settled. Never return control of either
        // source to the scheduler until this stream's copy fence completes.
        size_t offset = 0;
        auto copy = [&](size_t rel, const void* ptr, size_t n) {
            if (!n) return true;
            if (!ptr || offset + rel + n > bytes_) return false;
            auto* p = host_ + offset + rel;
            return (save ? cudaMemcpyAsync(p, ptr, n, cudaMemcpyDeviceToHost, stream)
                         : cudaMemcpyAsync(const_cast<void*>(ptr), p, n, cudaMemcpyHostToDevice, stream)) == cudaSuccess;
        };
        auto state = [&](void* ptr, size_t size) {
            if (!copy(0, ptr, size)) return false;
            offset += size;
            return true;
        };
        bool ok = state(ss.gdn_state, z.gdn) && (!ss.ple_hist || state(ss.ple_hist, z.ple));
        for (int64_t j = 0; ok && j < ss.qsa_alloc; ++j) {
            auto& l = ss.qsa_states[ss.qsa_ord0+j];
            ok = state(l.idx_tail, z.tail) && state(l.idx_dead, z.dead) && state(l.idx_block_pos, z.block_pos);
            for (int i = 0; ok && i < arena.n_arrays; ++i) {
                ok = save ? core::shared_kv_save_layer_array(binding, j, i, pages, copy, error)
                          : core::shared_kv_restore_layer_array(binding, j, i, pages, copy, error);
                offset += pages * arena.array_page_bytes[i];
            }
            if (ok) {
                ok = save ? core::shared_kv_save_idx_pooled(binding, j, length_/4, copy, error)
                          : core::shared_kv_restore_idx_pooled(binding, j, length_/4, copy, error);
                offset += pages * arena.idx_page_bytes;
            }
        }
        cudaEvent_t done = nullptr;
        if (ok) ok = offset == bytes_ && cudaEventCreateWithFlags(&done, cudaEventDisableTiming) == cudaSuccess &&
                     cudaEventRecord(done, stream) == cudaSuccess && cudaEventSynchronize(done) == cudaSuccess;
        if (!ok) {
            (void)cudaStreamSynchronize(stream);
            if (error.empty()) error = "paged slot transfer failed";
        }
        if (done) cudaEventDestroy(done);
        return ok;
    }

public:
    SwapImage() = default;
    SwapImage(const SwapImage&) = delete;
    ~SwapImage() { if (host_) cudaFreeHost(host_); }
    size_t bytes() const { return bytes_; }

    // A clean decline means replay. A CUDA execution failure is fatal.
    bool save(core::SessionState& ss, const core::ModelGeometry& g, cudaStream_t stream,
              int64_t length, uint64_t gen, size_t limit, std::string& error) {
        if (length < 256 || !ss.shared_kv || !ss.shared_kv->arena || host_) return false;
        auto& a = *ss.shared_kv->arena;
        if (!a.idx_pooled_enabled || a.n_qsa_layers != ss.qsa_alloc || g.idx_block != 4) return false;
        if (!core::conversation_session_sizes(g, ss, sizes_, error)) return false;
        size_t page = a.idx_page_bytes;
        for (int i = 0; i < a.n_arrays; ++i) page += a.array_page_bytes[i];
        const auto count = core::SharedKvAdmission::prefix_pages(length, a.page_size);
        const auto& z = sizes_;
        bytes_ = z.gdn + (ss.ple_hist ? z.ple : 0) + ss.qsa_alloc * (z.tail + z.dead + z.block_pos + count * page);
        if (bytes_ > limit) return false;
        const auto status = cudaHostAlloc(reinterpret_cast<void**>(&host_), bytes_, cudaHostAllocDefault);
        if (status != cudaSuccess) {
            if (status != cudaErrorMemoryAllocation) error = cudaGetErrorString(status);
            (void)cudaGetLastError();
            return false;
        }
        length_ = length;
        generation_ = gen;
        prev_[0] = ss.ple_prev[0];
        prev_[1] = ss.ple_prev[1];
        return move(ss, stream, true, error);
    }
    bool restore(core::SessionState& ss, cudaStream_t stream, uint64_t gen, std::string& error) {
        if (!host_ || gen != generation_ || !move(ss, stream, false, error)) return false;
        ss.ple_prev[0] = prev_[0];
        ss.ple_prev[1] = prev_[1];
        return true;
    }
};
} // namespace strata::program::pcb
