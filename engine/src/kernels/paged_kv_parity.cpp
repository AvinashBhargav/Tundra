// Device parity for the shared arena, index append/replay and selection.
#include "strata/core/shared_kv_pool.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/tree_verify_kernels.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace k = strata::kernels;
namespace c = strata::core;
namespace {
void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "paged KV parity: %s\n", what);
        std::exit(1);
    }
}
void check(cudaError_t e) { require(e == cudaSuccess, cudaGetErrorString(e)); }

template<class T> struct Device {
    T* ptr = nullptr;
    explicit Device(size_t n) {
        check(cudaMalloc(&ptr, sizeof(T) * n));
        check(cudaMemset(ptr, 0, sizeof(T) * n));
    }
    Device(const Device&) = delete;
    ~Device() { check(cudaFree(ptr)); }
    std::vector<T> read(size_t n) const {
        std::vector<T> h(n);
        check(cudaMemcpy(h.data(), ptr, sizeof(T) * n, cudaMemcpyDeviceToHost));
        return h;
    }
    void upload(const std::vector<T>& v) {
        check(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
};

void run(int page, cudaStream_t stream) {
    constexpr int dim = 128, cap = 2051, N = 2064, rows = N / 4 + 1;
    k::qsa_page_layout = strata::memory::PagedKvLayout::for_cells(page);
    const auto s = k::qsa_real_shapes();
    std::string error;
    auto arena = c::shared_kv_create_arena(c::kCompiledGeometry, 1, 0, 3 * N, k::kKvInt8, false, 0, error);
    require(arena && arena->idx_pooled_enabled, error.empty() ? "no paged index" : error.c_str());
    Device<int32_t> pt(N / page), child_pt(N / page), step(4), pos(N), ids(cap), ref_ids(cap);
    auto binding = c::shared_kv_create_binding(arena, pt.ptr, N / page, error);
    auto child = c::shared_kv_create_binding(arena, child_pt.ptr, N / page, error);
    require(binding && child, "binding");
    // Offset every logical-to-physical mapping and force a noncontiguous run.
    require(c::shared_kv_prepare_write(*child, 0, 32, stream, error), "offset");
    require(c::shared_kv_prepare_write(*binding, 0, 128, stream, error), "first segment");
    check(cudaStreamSynchronize(stream));
    c::shared_kv_release_from(*child, 0);
    require(c::shared_kv_prepare_write(*binding, 128, N - 128, stream, error), "second segment");
    check(cudaStreamSynchronize(stream));
    Device<float> raw(N * dim), gamma(dim), q(4 * dim), linear(rows * dim), gathered(rows * dim),
        tail(3 * dim), ref_tail(3 * dim), dead(dim), ref_dead(dim), scores(rows), reference(rows);
    Device<int32_t> block(1), ref_block(1);
    k::QsaIndexerBuffers b{tail.ptr, dead.ptr, arena->layer_idx_pooled_ptr(0), block.ptr, pt.ptr, arena->total_pages};
    k::QsaIndexerBuffers ref{ref_tail.ptr, ref_dead.ptr, linear.ptr, ref_block.ptr};
    std::vector<float> input(N * dim);
    for (int i = 0; i < N * dim; ++i) input[i] = float((i * 37) % 179 - 89) / 64;
    raw.upload(input);
    gamma.upload(std::vector<float>(dim, 1));
    q.upload(std::vector<float>(4 * dim, 0.125f));
    std::vector<int32_t> positions(N);
    std::iota(positions.begin(), positions.end(), 0);
    pos.upload(positions);
    const auto& rope = k::rope_scaling();
    for (auto state : {b, ref})
        k::native_qsa_indexer_append_batch(raw.ptr, 2048, 0, 0, gamma.ptr, 1e-6f, state, s, N, rope, stream);
    for (int n = 2048; n < N; ++n) {
        if (n > 2048) {
            const int t = n - 1;
            auto append = [&](const k::QsaIndexerBuffers& state) {
                k::native_qsa_indexer_append(raw.ptr + dim * t, pos.ptr + t, 0, gamma.ptr, 1e-6f, state, s, N, rope, stream);
            };
            append(ref);
            if (n <= 2052) {
                append(b);
            } else if (n <= 2056) {
                k::QsaIndexerAppendGroups groups{};
                groups.ng = 1;
                groups.group[0] = {b, N, 0, 1};
                k::native_qsa_indexer_append_groups(raw.ptr + dim * t, pos.ptr + t, 1, gamma.ptr, 1e-6f, groups, s, rope, stream);
            } else {
                k::QsaIndexerLayers layers{};
                layers.gamma[0] = gamma.ptr;
                layers.tail[0] = b.tail;
                layers.dead[0] = b.dead;
                layers.pooled[0] = b.pooled;
                layers.block_pos[0] = b.block_pos;
                layers.page_table[0] = b.page_table;
                layers.pooled_pages[0] = b.pooled_pages;
                k::native_qsa_indexer_append_steps_layers(raw.ptr + dim * t, dim, pos.ptr + t, 1, 1, 0, 1e-6f,
                                                        layers, 1, s, N, rope, stream);
            }
        }
        std::vector<int32_t> st(k::kStepCount);
        k::qsa_step_fill(st.data(), n - 1, s);
        const int width = std::min(n, cap), blocks = n / 4;
        require(st[k::kStepNBid] == blocks && st[k::kStepWidth] == width, "step geometry");
        require(width < cap || (width + 63) / 64 == 33, "canonical tile count");
        step.upload(st);
        k::qsa_idx_gather_paged(gathered.ptr, b.pooled, pt.ptr, blocks, b.dead, stream, page);
        k::qsa_block_scores_paged(b.pooled, b.dead, pt.ptr, q.ptr, step.ptr, 1, rows, s, scores.ptr, stream);
        k::qsa_block_scores(ref.pooled, ref.dead, q.ptr, step.ptr, 1, rows, s, reference.ptr, stream);
        check(cudaStreamSynchronize(stream));
        const auto image = linear.read((blocks + 1) * dim);
        require(!std::memcmp(image.data(), gathered.read(image.size()).data(), image.size() * sizeof(float)), "gather");
        require(!std::memcmp(scores.read(blocks + 1).data(), reference.read(blocks + 1).data(),
                             (blocks + 1) * sizeof(float)), "score");
        // Equal block scores must choose the lowest cell IDs, even at 2052.
        check(cudaMemsetAsync(scores.ptr, 0, rows * sizeof(float), stream));
        k::qsa_block_topk(scores.ptr, step.ptr, 1, rows, cap, s, ids.ptr, stream);
        k::qsa_block_topk_ref(scores.ptr, step.ptr, 1, rows, cap, s, ref_ids.ptr, stream);
        check(cudaStreamSynchronize(stream));
        const auto chosen = ids.read(width);
        require(chosen == ref_ids.read(width) && std::equal(chosen.begin(), chosen.end(), positions.begin()), "ascending ties");

        std::vector<uint8_t> saved(blocks * dim * sizeof(float));
        auto save = [&](const c::SharedKvBinding& source) {
            size_t done = 0;
            require(c::shared_kv_save_idx_pooled(source, 0, blocks,
                [&](size_t off, const void* dev, size_t bytes) {
                    if (off != done || off + bytes > saved.size()) return false;
                    check(cudaMemcpy(saved.data() + off, dev, bytes, cudaMemcpyDeviceToHost));
                    done += bytes;
                    return true;
                }, error), "snapshot");
            require(done == saved.size() && !std::memcmp(saved.data(), image.data(), done), "snapshot extent");
        };
        save(*binding);
        require(c::shared_kv_share_prefix(*binding, *child, n, stream, error), "fork");
        check(cudaStreamSynchronize(stream));
        require(c::shared_kv_prepare_write(*child, n, 1, stream, error), "split");
        check(cudaStreamSynchronize(stream));
        save(*child);
        c::shared_kv_release_from(*child, 0);
        require(c::shared_kv_prepare_write(*child, 0, n, stream, error), "map restore");
        check(cudaStreamSynchronize(stream));
        require(c::shared_kv_restore_idx_pooled(*child, 0, blocks,
            [&](size_t off, void* dev, size_t bytes) {
                if (off + bytes > saved.size()) return false;
                check(cudaMemcpy(dev, saved.data() + off, bytes, cudaMemcpyHostToDevice));
                return true;
            }, error), "restore");
        save(*child);
        c::shared_kv_release_from(*child, 0);
    }
    // A two-token tree commit copies token 2 over token 1. Zero queries
    // give uniform attention, so both readers must see the same mean V.
    const auto& layer = arena->layers[0];
    const int width = int(s.n_head_kv * s.head_dim), hd = int(s.n_head * s.head_dim);
    Device<float> samples(32 * width), query(hd), prompt(hd), decode(hd),
        scratch(k::qsa_decode_attn_scratch_floats(cap, s));
    Device<int32_t> commit(4);
    std::vector<float> v(32 * width, 1.f);
    std::fill_n(v.begin() + width, width, -31.f);
    samples.upload(v);
    commit.upload({2, 0, 0, 2});
    k::kv_append_q8_steps(layer.k_q, layer.v_q, layer.k_scale, layer.v_scale, pt.ptr, pos.ptr, 1,
                          samples.ptr, samples.ptr, width, 32, s, stream, nullptr);
    k::QsaTreeKvLayers tree{};
    tree.mode[0] = 1;
    tree.k_q[0] = layer.k_q;
    tree.v_q[0] = layer.v_q;
    tree.k_scale[0] = layer.k_scale;
    tree.v_scale[0] = layer.v_scale;
    tree.page_table[0] = pt.ptr;
    k::qsa_tree_compact_kv_layers(tree, 1, s, commit.ptr, stream);
    k::QsaAttnPools pools{};
    pools.k_q = layer.k_q;
    pools.v_q = layer.v_q;
    pools.k_scale = layer.k_scale;
    pools.v_scale = layer.v_scale;
    pools.page_table = pt.ptr;
    step.upload({31, 32, 8, 32});
    k::qsa_decode_attn_step(query.ptr, pools, pos.ptr, step.ptr, cap, s, scratch.ptr, decode.ptr, stream);
    require(k::qsa_prompt_attn_batch(query.ptr, pools, pos.ptr, step.ptr, cap, s, prompt.ptr, 1, stream), "prompt dispatch");
    check(cudaStreamSynchronize(stream));
    for (const auto* out : {&decode, &prompt})
        for (float x : out->read(hd)) require(std::abs(x - 1.f) < 0.002f, "compacted KV attention");
    c::shared_kv_release_from(*binding, 0);
    const auto stats = arena->stats();
    require(!stats.used_pages && stats.cow_page_copies == 16u - 16u / page, "fork lifetime");
    size_t stride = arena->idx_page_bytes;
    for (int a = 0; a < arena->n_arrays; ++a) stride += arena->array_page_bytes[a];
    std::printf("page=%d n=2048..2063 cap=2051 tiles=33 cow_bytes=%zu used=0 PASS\n",
                page, size_t(stats.cow_page_copies) * stride);
}
}  // namespace

int main() {
    k::native_qsa_indexer_set_enabled(true);
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    for (int p : {4, 16}) run(p, stream);
    check(cudaStreamDestroy(stream));
}
