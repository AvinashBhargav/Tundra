// SPDX-License-Identifier: MIT
// CUDA verification and microbenchmark suite for:
//   1. Wide device-array kv_append_q8_wide and kv_append_q8_step_desc (M <= 512, P=4 & P=16)
//   2. Wide online (m, l, O) Paged FlashDecoding qsa_decode_attn_wide (T <= 32, INT8 & FP16)
//   3. Wide fixed-VA GDN conv/step/commit + self-commit snapshot/rollback (T <= 32)
#include "strata/core/geometry.hpp"
#include "strata/kernels/batch_step_desc.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/gdn_wide.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/memory/paged_kv.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace sk = strata::kernels;
namespace sm = strata::memory;

namespace {

constexpr int kHeadDim = strata::core::kCompiledGeometry.head_dim;
constexpr int kNHead = strata::core::kCompiledGeometry.n_head;
constexpr int kNHeadKv = strata::core::kCompiledGeometry.n_head_kv;
constexpr int kGdnState = strata::core::kCompiledGeometry.ssm_state_size;
constexpr int kGdnHK = strata::core::kCompiledGeometry.ssm_k_heads;
constexpr int kGdnHV = strata::core::kCompiledGeometry.ssm_v_heads;
constexpr int kGdnConvC = strata::core::kCompiledGeometry.ssm_conv_channels;
constexpr int kGdnQKHeads = 2 * kGdnHK;
constexpr int kNGdnLayers = static_cast<int>(strata::core::kCompiledGeometry.n_gdn_layers());
constexpr int kNQsaLayers = static_cast<int>(strata::core::kCompiledGeometry.n_qsa_layers());

sk::QsaShapes make_qsa_shapes(int page_size) {
    sk::QsaShapes s = sk::qsa_real_shapes();
    s.n_head = kNHead;
    s.n_head_kv = kNHeadKv;
    s.head_dim = kHeadDim;
    s.page_size = page_size;
    return s;
}

void ck(cudaError_t e, const char* where) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", where, cudaGetErrorString(e));
        std::exit(2);
    }
}

#define CK(call) ck((call), #call)

void require_true(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "TEST FAILURE at line %d: %s\n", line, msg);
        std::exit(1);
    }
}

#define REQ(cond) require_true((cond), #cond, __LINE__)

template <class T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;

    DevBuf() = default;
    explicit DevBuf(size_t n) { alloc(n); }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), count(o.count) { o.ptr = nullptr; o.count = 0; }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }

    void reset() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            count = 0;
        }
    }
    void alloc(size_t n) {
        reset();
        count = n;
        CK(cudaMalloc(&ptr, std::max<size_t>(1, n) * sizeof(T)));
    }
    void fill_byte(int val) {
        CK(cudaMemset(ptr, val, std::max<size_t>(1, count) * sizeof(T)));
    }
    void upload(const std::vector<T>& h) {
        if (h.size() > count) alloc(h.size());
        if (!h.empty()) CK(cudaMemcpy(ptr, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    void upload_one(const T& v) {
        if (count < 1) alloc(1);
        CK(cudaMemcpy(ptr, &v, sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> download(size_t n = 0) const {
        const size_t sz = (n == 0) ? count : n;
        std::vector<T> out(sz);
        if (sz > 0) CK(cudaMemcpy(out.data(), ptr, sz * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
    bool all_bytes_equal(uint8_t expected) const {
        const size_t nbytes = std::max<size_t>(1, count) * sizeof(T);
        std::vector<uint8_t> raw(nbytes);
        CK(cudaMemcpy(raw.data(), ptr, nbytes, cudaMemcpyDeviceToHost));
        for (uint8_t b : raw) {
            if (b != expected) return false;
        }
        return true;
    }
};

struct MappedU32 {
    uint32_t* host = nullptr;
    uint32_t* dev = nullptr;
    MappedU32() {
        CK(cudaHostAlloc(&host, sizeof(uint32_t), cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer(&dev, host, 0));
        *host = 0u;
    }
    ~MappedU32() {
        if (host) cudaFreeHost(host);
    }
    void reset() { *host = 0u; }
    uint32_t load() const { return *reinterpret_cast<const volatile uint32_t*>(host); }
};

float half_bits_to_f32(uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

uint16_t f32_to_half_bits(float v) {
    const __half h = __float2half_rn(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

void fill_random_f32(std::vector<float>& v, uint32_t seed, float lo = -1.0f, float hi = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (float& x : v) x = dist(rng);
}

bool compare_f32(const std::vector<float>& a, const std::vector<float>& b,
                 float abs_tol, double& out_max_abs, double& out_max_rel) {
    if (a.size() != b.size()) return false;
    out_max_abs = 0.0;
    out_max_rel = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return false;
        const double diff = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        const double denom = std::max(1e-5, std::fabs(static_cast<double>(b[i])));
        const double rel = diff / denom;
        if (diff > out_max_abs) out_max_abs = diff;
        if (rel > out_max_rel) out_max_rel = rel;
    }
    return out_max_abs <= static_cast<double>(abs_tol);
}

// ============================================================================
// Suite 1: Wide device-array kv_append_q8_wide & kv_append_q8_step_desc
// ============================================================================
void test_kv_q8_wide_parity_for(int M, int page_size, bool test_host_mirror) {
    const sk::QsaShapes s = make_qsa_shapes(page_size);
    const int groups = kHeadDim / sk::KV_Q8_GROUP;
    const int cur_stride = kNHeadKv * kHeadDim;

    const int n_slots = std::min(M, 32);
    const int max_pos = 128 + M * 3;
    const int pt_stride = (max_pos + page_size) / page_size + 4;
    const int total_phys_pages = n_slots * pt_stride + 8;

    std::vector<int32_t> h_pt(static_cast<size_t>(n_slots) * pt_stride, sm::kUnmappedId);
    std::vector<int32_t> perm(total_phys_pages);
    for (int i = 0; i < total_phys_pages; ++i) perm[i] = i;
    std::mt19937 rng(static_cast<uint32_t>(1000 + M * 17 + page_size));
    std::shuffle(perm.begin(), perm.end(), rng);
    int next_phys = 0;
    for (int sl = 0; sl < n_slots; ++sl) {
        for (int lp = 0; lp < pt_stride; ++lp) {
            h_pt[static_cast<size_t>(sl) * pt_stride + lp] = perm[next_phys++];
        }
    }

    const size_t total_rows = static_cast<size_t>(total_phys_pages) * kNHeadKv * page_size;
    const size_t q_elems = total_rows * kHeadDim;
    const size_t sc_elems = total_rows * groups;

    DevBuf<int8_t> ref_kq(q_elems), ref_vq(q_elems), wide_kq(q_elems), wide_vq(q_elems);
    DevBuf<uint16_t> ref_ks(sc_elems), ref_vs(sc_elems), wide_ks(sc_elems), wide_vs(sc_elems);
    ref_kq.fill_byte(0x11); ref_vq.fill_byte(0x22);
    wide_kq.fill_byte(0x11); wide_vq.fill_byte(0x22);
    ref_ks.fill_byte(0x33); ref_vs.fill_byte(0x44);
    wide_ks.fill_byte(0x33); wide_vs.fill_byte(0x44);

    const size_t host_rows = static_cast<size_t>(pt_stride) * kNHeadKv * page_size;
    DevBuf<int8_t> ref_hkq(test_host_mirror ? host_rows * kHeadDim : 1);
    DevBuf<int8_t> ref_hvq(test_host_mirror ? host_rows * kHeadDim : 1);
    DevBuf<uint16_t> ref_hks(test_host_mirror ? host_rows * groups : 1);
    DevBuf<uint16_t> ref_hvs(test_host_mirror ? host_rows * groups : 1);
    DevBuf<int8_t> wide_hkq(test_host_mirror ? host_rows * kHeadDim : 1);
    DevBuf<int8_t> wide_hvq(test_host_mirror ? host_rows * kHeadDim : 1);
    DevBuf<uint16_t> wide_hks(test_host_mirror ? host_rows * groups : 1);
    DevBuf<uint16_t> wide_hvs(test_host_mirror ? host_rows * groups : 1);
    if (test_host_mirror) {
        ref_hkq.fill_byte(0x66); ref_hvq.fill_byte(0x77);
        wide_hkq.fill_byte(0x66); wide_hvq.fill_byte(0x77);
        ref_hks.fill_byte(0x88); ref_hvs.fill_byte(0x99);
        wide_hks.fill_byte(0x88); wide_hvs.fill_byte(0x99);
    }

    std::vector<float> h_kcur(static_cast<size_t>(M) * cur_stride);
    std::vector<float> h_vcur(static_cast<size_t>(M) * cur_stride);
    fill_random_f32(h_kcur, 200u + static_cast<uint32_t>(M), -3.5f, 3.5f);
    fill_random_f32(h_vcur, 300u + static_cast<uint32_t>(M), -3.5f, 3.5f);
    for (int d = 0; d < 64; ++d) h_kcur[d] = 0.0f;
    h_vcur[0] = 120.0f;
    h_vcur[1] = -120.0f;

    DevBuf<float> d_kcur, d_vcur;
    d_kcur.upload(h_kcur);
    d_vcur.upload(h_vcur);
    DevBuf<int32_t> d_pt;
    d_pt.upload(h_pt);

    std::vector<int32_t> h_steps(static_cast<size_t>(M) * sk::kStepCount, 0);
    std::vector<sk::KvAppendDesc> h_descs(M);
    std::vector<int> slot_pos_counter(n_slots, 0);

    for (int m = 0; m < M; ++m) {
        const int sl = m % n_slots;
        const int pos = slot_pos_counter[sl] * 2 + (sl & 3);
        slot_pos_counter[sl] += 1;
        h_steps[static_cast<size_t>(m) * sk::kStepCount + sk::kStepPos] = pos;

        sk::KvAppendDesc d{};
        d.k_q = wide_kq.ptr;
        d.v_q = wide_vq.ptr;
        d.k_scale = wide_ks.ptr;
        d.v_scale = wide_vs.ptr;
        d.page_table = d_pt.ptr + static_cast<size_t>(sl) * pt_stride;
        d.pos = pos;
        d.cur_row = m;
        d.page_table_len = pt_stride;
        d.num_phys_pages = total_phys_pages;
        d.flags = sk::kKvAppendFlagValid | sk::kKvAppendFlagRequireDevice;
        if ((m & 1) == 1) {
            d.flags |= sk::kKvAppendFlagUseStepPtr;
        }
        if (test_host_mirror && sl == 0) {
            d.flags |= sk::kKvAppendFlagWriteHost;
            d.host_k_q = wide_hkq.ptr;
            d.host_v_q = wide_hvq.ptr;
            d.host_k_scale = wide_hks.ptr;
            d.host_v_scale = wide_hvs.ptr;
            d.host_num_pages = pt_stride;
        }
        h_descs[m] = d;
    }

    DevBuf<int32_t> d_steps;
    d_steps.upload(h_steps);
    for (int m = 0; m < M; ++m) {
        if ((h_descs[m].flags & sk::kKvAppendFlagUseStepPtr) != 0u) {
            h_descs[m].step_dev = d_steps.ptr + static_cast<size_t>(m) * sk::kStepCount;
        }
    }
    DevBuf<sk::KvAppendDesc> d_descs;
    d_descs.upload(h_descs);
    DevBuf<uint32_t> d_err(1);
    d_err.fill_byte(0);
    MappedU32 h_err;

    for (int base = 0; base < M; base += sk::kKvAppendMaxGroups) {
        const int chunk = std::min(sk::kKvAppendMaxGroups, M - base);
        sk::KvAppendQ8Groups grp{};
        grp.ng = chunk;
        for (int i = 0; i < chunk; ++i) {
            const int m = base + i;
            const int sl = m % n_slots;
            auto& g = grp.group[i];
            g.k_q = ref_kq.ptr;
            g.v_q = ref_vq.ptr;
            g.k_scale = ref_ks.ptr;
            g.v_scale = ref_vs.ptr;
            g.page_table = d_pt.ptr + static_cast<size_t>(sl) * pt_stride;
            g.first = i;
            g.ntok = 1;
            if (test_host_mirror && sl == 0) {
                g.host.k_q = ref_hkq.ptr;
                g.host.v_q = ref_hvq.ptr;
                g.host.k_scale = ref_hks.ptr;
                g.host.v_scale = ref_hvs.ptr;
            }
        }
        sk::kv_append_q8_groups(grp, d_steps.ptr + static_cast<size_t>(base) * sk::kStepCount,
                                sk::kStepCount, d_kcur.ptr + static_cast<size_t>(base) * cur_stride,
                                d_vcur.ptr + static_cast<size_t>(base) * cur_stride,
                                cur_stride, chunk, s, nullptr);
    }

    const bool launched = sk::kv_append_q8_wide(
        d_descs.ptr, M, d_kcur.ptr, d_vcur.ptr, cur_stride, M, s, nullptr, d_err.ptr, h_err.dev);
    REQ(launched);
    CK(cudaDeviceSynchronize());

    REQ(d_err.download(1)[0] == sk::kBatchErrOk);
    REQ(h_err.load() == sk::kBatchErrOk);
    REQ(ref_kq.download() == wide_kq.download());
    REQ(ref_vq.download() == wide_vq.download());
    REQ(ref_ks.download() == wide_ks.download());
    REQ(ref_vs.download() == wide_vs.download());
    if (test_host_mirror) {
        REQ(ref_hkq.download() == wide_hkq.download());
        REQ(ref_hvq.download() == wide_hvq.download());
        REQ(ref_hks.download() == wide_hks.download());
        REQ(ref_hvs.download() == wide_hvs.download());
    }
}

void test_kv_q8_write_eligibility_exclusivity_and_quant_contract() {
    for (int page_size : {4, 16}) {
        const sk::QsaShapes s = make_qsa_shapes(page_size);
        const int groups = kHeadDim / sk::KV_Q8_GROUP;
        const int cur_stride = kNHeadKv * kHeadDim;
        constexpr int kPhysPages = 16;
        constexpr int kPtLen = 16;
        const size_t total_rows = static_cast<size_t>(kPhysPages) * kNHeadKv * page_size;
        const size_t host_rows = static_cast<size_t>(kPtLen) * kNHeadKv * page_size;

        // lp 0 -> phys 3 (resident VRAM)
        // lp 1 -> kPageUnmapped
        // lp 2 -> kPageLoading (-2)
        // lp 3 -> PinnedHost page 0 (0x80000000, mismatched for lp 3!)
        // lp 4 -> PinnedHost page 4 (matching identity backing for lp 4)
        // lp 5 -> phys 7 (shared page across two slots!)
        // lp 6 -> PinnedHost page 0 at lp 0 in a separate page table
        std::vector<int32_t> h_pt0(kPtLen, sm::kUnmappedId);
        h_pt0[0] = 3;
        h_pt0[1] = sm::kUnmappedId;
        h_pt0[2] = sm::kPageLoading;
        h_pt0[3] = sm::page_id(sm::LocationTag::PinnedHost, 0u);  // mismatched backing (host_idx 0 != lp 3)
        h_pt0[4] = sm::page_id(sm::LocationTag::PinnedHost, 4u);  // matching host backing
        h_pt0[5] = 7;

        std::vector<int32_t> h_pt1(kPtLen, sm::kUnmappedId);
        h_pt1[0] = sm::page_id(sm::LocationTag::PinnedHost, 0u);  // host page 0 at lp 0 (0x80000000)
        h_pt1[2] = 7;  // aliases physical page 7 with slot 0 lp 5

        DevBuf<int32_t> d_pt0, d_pt1;
        d_pt0.upload(h_pt0);
        d_pt1.upload(h_pt1);

        DevBuf<int8_t> kq(total_rows * kHeadDim), vq(total_rows * kHeadDim);
        DevBuf<uint16_t> ks(total_rows * groups), vs(total_rows * groups);
        DevBuf<int8_t> hkq(host_rows * kHeadDim), hvq(host_rows * kHeadDim);
        DevBuf<uint16_t> hks(host_rows * groups), hvs(host_rows * groups);

        std::vector<float> h_kcur(4 * cur_stride), h_vcur(4 * cur_stride);
        fill_random_f32(h_kcur, 1501u + page_size, -2.0f, 2.0f);
        fill_random_f32(h_vcur, 1502u + page_size, -2.0f, 2.0f);
        DevBuf<float> d_kcur, d_vcur;
        d_kcur.upload(h_kcur);
        d_vcur.upload(h_vcur);
        DevBuf<uint32_t> d_err(1);
        MappedU32 h_err;

        auto make_base_desc = [&](const int32_t* pt, int pos, int row, uint32_t flags) {
            sk::KvAppendDesc d{};
            d.k_q = kq.ptr;
            d.v_q = vq.ptr;
            d.k_scale = ks.ptr;
            d.v_scale = vs.ptr;
            d.page_table = pt;
            d.host_k_q = hkq.ptr;
            d.host_v_q = hvq.ptr;
            d.host_k_scale = hks.ptr;
            d.host_v_scale = hvs.ptr;
            d.pos = pos;
            d.cur_row = row;
            d.page_table_len = kPtLen;
            d.num_phys_pages = kPhysPages;
            d.host_num_pages = kPtLen;
            d.flags = flags;
            return d;
        };

        auto expect_reject = [&](const std::vector<sk::KvAppendDesc>& ds, uint32_t expect_err) {
            kq.fill_byte(0x5A); vq.fill_byte(0x5A); ks.fill_byte(0x5A); vs.fill_byte(0x5A);
            hkq.fill_byte(0x6B); hvq.fill_byte(0x6B); hks.fill_byte(0x6B); hvs.fill_byte(0x6B);
            d_err.fill_byte(0);
            h_err.reset();
            DevBuf<sk::KvAppendDesc> d_ds;
            d_ds.upload(ds);
            REQ(sk::kv_append_q8_wide(d_ds.ptr, static_cast<int>(ds.size()), d_kcur.ptr, d_vcur.ptr,
                                      cur_stride, 4, s, nullptr, d_err.ptr, h_err.dev));
            CK(cudaDeviceSynchronize());
            REQ(d_err.download(1)[0] == expect_err);
            REQ(h_err.load() == expect_err);
            REQ(kq.all_bytes_equal(0x5A));
            REQ(vq.all_bytes_equal(0x5A));
            REQ(ks.all_bytes_equal(0x5A));
            REQ(vs.all_bytes_equal(0x5A));
            REQ(hkq.all_bytes_equal(0x6B));
            REQ(hvq.all_bytes_equal(0x6B));
            REQ(hks.all_bytes_equal(0x6B));
            REQ(hvs.all_bytes_equal(0x6B));
        };

        // Write eligibility checks (default flags: kKvAppendFlagValid only, no silent skip!).
        expect_reject({make_base_desc(d_pt0.ptr, 0, 0, sk::kKvAppendFlagValid),
                       make_base_desc(d_pt0.ptr, 1 * page_size, 1, sk::kKvAppendFlagValid)},
                      sk::kBatchErrUnmapped);
        expect_reject({make_base_desc(d_pt0.ptr, 0, 0, sk::kKvAppendFlagValid),
                       make_base_desc(d_pt0.ptr, 2 * page_size, 1, sk::kKvAppendFlagValid)},
                      sk::kBatchErrNotResident);
        // Host page 0 (0x80000000) without WriteHost -> rejected as not resident.
        expect_reject({make_base_desc(d_pt1.ptr, 0, 0, sk::kKvAppendFlagValid)},
                      sk::kBatchErrNotResident);
        // Mismatched host backing (lp=3 has PinnedHost(0)) with WriteHost -> rejected as bounds.
        expect_reject({make_base_desc(d_pt0.ptr, 3 * page_size, 0,
                                      sk::kKvAppendFlagValid | sk::kKvAppendFlagWriteHost)},
                      sk::kBatchErrBounds);

        // Valid host-only write on PinnedHost(0) at lp=0 with WriteHost (device untouched, host written!).
        {
            kq.fill_byte(0x5A); vq.fill_byte(0x5A);
            hkq.fill_byte(0x6B); hvq.fill_byte(0x6B); hks.fill_byte(0x6B); hvs.fill_byte(0x6B);
            d_err.fill_byte(0);
            h_err.reset();
            auto d = make_base_desc(d_pt1.ptr, 0, 0, sk::kKvAppendFlagValid | sk::kKvAppendFlagWriteHost);
            d.k_q = nullptr; d.v_q = nullptr; d.k_scale = nullptr; d.v_scale = nullptr;
            DevBuf<sk::KvAppendDesc> d_ds;
            d_ds.upload({d});
            REQ(sk::kv_append_q8_wide(d_ds.ptr, 1, d_kcur.ptr, d_vcur.ptr, cur_stride, 4, s,
                                      nullptr, d_err.ptr, h_err.dev));
            CK(cudaDeviceSynchronize());
            REQ(d_err.download(1)[0] == sk::kBatchErrOk);
            REQ(kq.all_bytes_equal(0x5A));
            REQ(!hkq.all_bytes_equal(0x6B));
            REQ(!hvq.all_bytes_equal(0x6B));
        }

        // Valid mirrored write (resident VRAM + WriteHost) writes both device and host identically.
        {
            kq.fill_byte(0x5A); vq.fill_byte(0x5A); ks.fill_byte(0x5A); vs.fill_byte(0x5A);
            hkq.fill_byte(0x6B); hvq.fill_byte(0x6B); hks.fill_byte(0x6B); hvs.fill_byte(0x6B);
            d_err.fill_byte(0);
            auto d = make_base_desc(d_pt0.ptr, 0, 0,
                                    sk::kKvAppendFlagValid | sk::kKvAppendFlagRequireDevice |
                                    sk::kKvAppendFlagWriteHost);
            DevBuf<sk::KvAppendDesc> d_ds;
            d_ds.upload({d});
            REQ(sk::kv_append_q8_wide(d_ds.ptr, 1, d_kcur.ptr, d_vcur.ptr, cur_stride, 4, s,
                                      nullptr, d_err.ptr, h_err.dev));
            CK(cudaDeviceSynchronize());
            REQ(d_err.download(1)[0] == sk::kBatchErrOk);
            const auto dev_k = kq.download();
            const auto host_k = hkq.download();
            const size_t dev_row = (static_cast<size_t>(3) * kNHeadKv + 0) * page_size + 0;
            const size_t host_row = (static_cast<size_t>(0) * kNHeadKv + 0) * page_size + 0;
            REQ(std::memcmp(dev_k.data() + dev_row * kHeadDim,
                            host_k.data() + host_row * kHeadDim, kHeadDim) == 0);
        }

        // Explicit opt-in AllowSkip allows unmapped page without error and without mutation.
        {
            kq.fill_byte(0x5A);
            d_err.fill_byte(0);
            auto d = make_base_desc(d_pt0.ptr, 1 * page_size, 0,
                                    sk::kKvAppendFlagValid | sk::kKvAppendFlagAllowSkip);
            DevBuf<sk::KvAppendDesc> d_ds;
            d_ds.upload({d});
            REQ(sk::kv_append_q8_wide(d_ds.ptr, 1, d_kcur.ptr, d_vcur.ptr, cur_stride, 4, s,
                                      nullptr, d_err.ptr, h_err.dev));
            CK(cudaDeviceSynchronize());
            REQ(d_err.download(1)[0] == sk::kBatchErrOk);
            REQ(kq.all_bytes_equal(0x5A));
        }

        // Single-writer physical exclusivity:
        // (a) Duplicate destination via two descriptors on same slot/pos with different cur_row.
        expect_reject({make_base_desc(d_pt0.ptr, 0, 0, sk::kKvAppendFlagValid),
                       make_base_desc(d_pt0.ptr, 0, 1, sk::kKvAppendFlagValid)},
                      sk::kBatchErrInvalidArg);
        // (b) Two distinct slots aliasing the same physical write cell (page 7, offset 2).
        expect_reject({make_base_desc(d_pt0.ptr, 5 * page_size + 2, 0, sk::kKvAppendFlagValid),
                       make_base_desc(d_pt1.ptr, 2 * page_size + 2, 1, sk::kKvAppendFlagValid)},
                      sk::kBatchErrInvalidArg);
        // (c) Host mirror collision on distinct VRAM pages writing same host logical cell.
        expect_reject({make_base_desc(d_pt0.ptr, 4 * page_size + 1, 0,
                                      sk::kKvAppendFlagValid | sk::kKvAppendFlagWriteHost),
                       make_base_desc(d_pt0.ptr, 4 * page_size + 1, 1,
                                      sk::kKvAppendFlagValid | sk::kKvAppendFlagWriteHost)},
                      sk::kBatchErrInvalidArg);
        // (d) Cross-role alias: desc B's v_q aliases desc A's k_q, and intra-descriptor v_q == k_q.
        {
            DevBuf<int8_t> alt_k(total_rows * kHeadDim);
            alt_k.fill_byte(0x5A);
            auto d_a = make_base_desc(d_pt0.ptr, 0, 0, sk::kKvAppendFlagValid);
            auto d_b = make_base_desc(d_pt0.ptr, 0, 1, sk::kKvAppendFlagValid);
            d_b.k_q = alt_k.ptr;
            d_b.v_q = kq.ptr;  // cross-role alias against d_a.k_q
            expect_reject({d_a, d_b}, sk::kBatchErrInvalidArg);
            REQ(alt_k.all_bytes_equal(0x5A));

            auto d_intra = make_base_desc(d_pt0.ptr, 0, 0, sk::kKvAppendFlagValid);
            d_intra.v_q = d_intra.k_q;
            expect_reject({d_intra}, sk::kBatchErrInvalidArg);

            // Cross-role Q-vs-scale byte-range overlap (written k_scale bytes land inside written k_q slice).
            {
                const size_t dev_row_p3 = static_cast<size_t>(3) * kNHeadKv * page_size;
                const size_t q_off = dev_row_p3 * kHeadDim;
                const size_t s_off = dev_row_p3 * groups * sizeof(uint16_t);
                auto d_qs = make_base_desc(d_pt0.ptr, 0, 0, sk::kKvAppendFlagValid);
                d_qs.k_scale = reinterpret_cast<uint16_t*>(kq.ptr + (q_off - s_off) + 16);
                expect_reject({d_qs}, sk::kBatchErrInvalidArg);
            }

            // Cross-role device-vs-host alias: desc A writes VRAM page 7 to kq + 7*page_bytes;
            // desc B writes valid host-only page 4 to (kq + 3*page_bytes) + 4*page_bytes == kq + 7*page_bytes.
            {
                const size_t page_q_bytes = static_cast<size_t>(kNHeadKv) * page_size * kHeadDim;
                auto d_hd_a = make_base_desc(d_pt0.ptr, 5 * page_size, 0, sk::kKvAppendFlagValid);
                auto d_hd_b = make_base_desc(d_pt0.ptr, 4 * page_size, 1,
                                             sk::kKvAppendFlagValid | sk::kKvAppendFlagWriteHost);
                d_hd_b.k_q = nullptr; d_hd_b.v_q = nullptr;
                d_hd_b.k_scale = nullptr; d_hd_b.v_scale = nullptr;
                d_hd_b.host_v_q = kq.ptr + 3u * page_q_bytes;
                d_hd_b.host_num_pages = kPtLen - 3;
                expect_reject({d_hd_a, d_hd_b}, sk::kBatchErrInvalidArg);
            }
        }
        // (e) POSITIVE: Two distinct slots sharing physical page 7 at DIFFERENT offsets (1 vs 2)!
        {
            kq.fill_byte(0x5A); vq.fill_byte(0x5A);
            d_err.fill_byte(0);
            DevBuf<sk::KvAppendDesc> d_ds;
            d_ds.upload({make_base_desc(d_pt0.ptr, 5 * page_size + 1, 0, sk::kKvAppendFlagValid),
                         make_base_desc(d_pt1.ptr, 2 * page_size + 2, 1, sk::kKvAppendFlagValid)});
            REQ(sk::kv_append_q8_wide(d_ds.ptr, 2, d_kcur.ptr, d_vcur.ptr, cur_stride, 4, s,
                                      nullptr, d_err.ptr, h_err.dev));
            CK(cudaDeviceSynchronize());
            REQ(d_err.download(1)[0] == sk::kBatchErrOk);
            REQ(!kq.all_bytes_equal(0x5A));
        }
    }

    // Shifted multi-head K-pool alias: P=4, H=2, HD=256, 3072-byte K allocation,
    // both descriptors at page 0 offset 0 with K bases B and B+1024 (A head 1 == B head 0).
    {
        sk::QsaShapes s_shift = make_qsa_shapes(4);
        s_shift.n_head_kv = 2;
        s_shift.head_dim = 256;
        const int shift_stride = 2 * 256;
        std::vector<int32_t> h_pt_shift = {0};
        DevBuf<int32_t> d_pt_shift;
        d_pt_shift.upload(h_pt_shift);
        DevBuf<int8_t> shift_k(3072);
        DevBuf<int8_t> shift_v_a(2048), shift_v_b(2048);
        DevBuf<uint16_t> shift_ks_a(32), shift_ks_b(32), shift_vs_a(32), shift_vs_b(32);
        shift_k.fill_byte(0x5A);
        shift_v_a.fill_byte(0x5A); shift_v_b.fill_byte(0x5A);
        shift_ks_a.fill_byte(0x5A); shift_ks_b.fill_byte(0x5A);
        shift_vs_a.fill_byte(0x5A); shift_vs_b.fill_byte(0x5A);

        std::vector<float> hk(2 * shift_stride, 1.0f), hv(2 * shift_stride, -1.0f);
        DevBuf<float> dk, dv;
        dk.upload(hk); dv.upload(hv);
        DevBuf<uint32_t> d_err(1);
        d_err.fill_byte(0);
        MappedU32 h_err;

        sk::KvAppendDesc da{}, db{};
        da.k_q = shift_k.ptr;
        da.v_q = shift_v_a.ptr;
        da.k_scale = shift_ks_a.ptr;
        da.v_scale = shift_vs_a.ptr;
        da.page_table = d_pt_shift.ptr;
        da.pos = 0; da.cur_row = 0; da.page_table_len = 1; da.num_phys_pages = 1;
        da.flags = sk::kKvAppendFlagValid | sk::kKvAppendFlagRequireDevice;

        db = da;
        db.k_q = shift_k.ptr + 1024;
        db.v_q = shift_v_b.ptr;
        db.k_scale = shift_ks_b.ptr;
        db.v_scale = shift_vs_b.ptr;
        db.cur_row = 1;

        DevBuf<sk::KvAppendDesc> d_ds;
        d_ds.upload({da, db});
        REQ(sk::kv_append_q8_wide(d_ds.ptr, 2, dk.ptr, dv.ptr, shift_stride, 2, s_shift,
                                  nullptr, d_err.ptr, h_err.dev));
        CK(cudaDeviceSynchronize());
        REQ(d_err.download(1)[0] == sk::kBatchErrInvalidArg);
        REQ(h_err.load() == sk::kBatchErrInvalidArg);
        REQ(shift_k.all_bytes_equal(0x5A));
        REQ(shift_v_a.all_bytes_equal(0x5A) && shift_v_b.all_bytes_equal(0x5A));
        REQ(shift_ks_a.all_bytes_equal(0x5A) && shift_ks_b.all_bytes_equal(0x5A));
        REQ(shift_vs_a.all_bytes_equal(0x5A) && shift_vs_b.all_bytes_equal(0x5A));
    }

    // Finite / representable quantization input contract:
    // valid: zero, underflow (1e-12), max finite scale (65504 * 127);
    // invalid: scale overflow (1e7f), +Inf, -Inf, NaN.
    {
        const sk::QsaShapes s = make_qsa_shapes(4);
        const int groups = kHeadDim / sk::KV_Q8_GROUP;
        const int cur_stride = kNHeadKv * kHeadDim;
        const size_t total_rows = static_cast<size_t>(4) * kNHeadKv * 4;
        std::vector<int32_t> h_pt = {0, 1, 2, 3};
        DevBuf<int32_t> d_pt;
        d_pt.upload(h_pt);
        DevBuf<int8_t> kq(total_rows * kHeadDim), vq(total_rows * kHeadDim);
        DevBuf<uint16_t> ks(total_rows * groups), vs(total_rows * groups);
        DevBuf<uint32_t> d_err(1);
        MappedU32 h_err;

        // Positive edge cases: group 0 = zeros, group 1 = underflow (1e-12f), group 2 = max finite scale (65504*127).
        std::vector<float> hk(cur_stride, 0.0f), hv(cur_stride, 0.0f);
        hk[64] = 1e-12f;
        hk[128] = sk::kKvQ8MaxFiniteInputI8;
        hk[129] = -sk::kKvQ8MaxFiniteInputI8;
        hv[0] = 0.0f;
        hv[64] = -1e-12f;
        hv[128] = sk::kKvQ8MaxFiniteInputI8;
        DevBuf<float> dk, dv;
        dk.upload(hk); dv.upload(hv);
        sk::KvAppendDesc d{};
        d.k_q = kq.ptr; d.v_q = vq.ptr; d.k_scale = ks.ptr; d.v_scale = vs.ptr;
        d.page_table = d_pt.ptr; d.pos = 0; d.cur_row = 0;
        d.page_table_len = 4; d.num_phys_pages = 4;
        d.flags = sk::kKvAppendFlagValid | sk::kKvAppendFlagRequireDevice;
        DevBuf<sk::KvAppendDesc> d_ds;
        d_ds.upload({d});
        d_err.fill_byte(0);
        REQ(sk::kv_append_q8_wide(d_ds.ptr, 1, dk.ptr, dv.ptr, cur_stride, 1, s, nullptr, d_err.ptr, h_err.dev));
        CK(cudaDeviceSynchronize());
        REQ(d_err.download(1)[0] == sk::kBatchErrOk);
        const auto got_ks = ks.download();
        const auto got_kq = kq.download();
        REQ(got_ks[0] == 0x0000u && got_kq[0] == 0);        // exact zero
        REQ(got_ks[1] == 0x0000u && got_kq[64] == 0);       // subnormal underflow to zero
        REQ(got_ks[2] == 0x7bffu && got_kq[128] == 127 && got_kq[129] == -127);  // largest finite FP16 scale

        // Negative edge cases: overflow (1e7f), +Inf, -Inf, NaN -> all rejected with 0 writes.
        const float bad_vals[] = {
            1e7f,
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN(),
        };
        for (float bv : bad_vals) {
            std::fill(hk.begin(), hk.end(), 0.0f);
            std::fill(hv.begin(), hv.end(), 0.0f);
            hk[17] = bv;
            dk.upload(hk); dv.upload(hv);
            kq.fill_byte(0x5A); vq.fill_byte(0x5A); ks.fill_byte(0x5A); vs.fill_byte(0x5A);
            d_err.fill_byte(0);
            h_err.reset();
            REQ(sk::kv_append_q8_wide(d_ds.ptr, 1, dk.ptr, dv.ptr, cur_stride, 1, s, nullptr,
                                      d_err.ptr, h_err.dev));
            CK(cudaDeviceSynchronize());
            REQ(d_err.download(1)[0] == sk::kBatchErrInvalidArg);
            REQ(h_err.load() == sk::kBatchErrInvalidArg);
            REQ(kq.all_bytes_equal(0x5A));
            REQ(vq.all_bytes_equal(0x5A));
            REQ(ks.all_bytes_equal(0x5A));
            REQ(vs.all_bytes_equal(0x5A));
        }

        // Overflowing host shape (n_head_kv=2, head_dim=2^30) and grid.y > 65535 rejected safely.
        sk::QsaShapes ov_s = s;
        ov_s.n_head_kv = 2;
        ov_s.head_dim = 1 << 30;
        kq.fill_byte(0x5A);
        d_err.fill_byte(0);
        REQ(!sk::kv_append_q8_wide(d_ds.ptr, 1, dk.ptr, dv.ptr, cur_stride, 1, ov_s, nullptr,
                                   d_err.ptr, h_err.dev));
        CK(cudaDeviceSynchronize());
        REQ(d_err.download(1)[0] == sk::kBatchErrInvalidArg);
        REQ(kq.all_bytes_equal(0x5A));

        sk::QsaShapes gy_s = s;
        gy_s.n_head_kv = 1;
        gy_s.head_dim = 65536 * sk::KV_Q8_GROUP;
        kq.fill_byte(0x5A);
        d_err.fill_byte(0);
        REQ(!sk::kv_append_q8_wide(d_ds.ptr, 1, dk.ptr, dv.ptr, gy_s.head_dim, 1, gy_s, nullptr,
                                   d_err.ptr, h_err.dev));
        CK(cudaDeviceSynchronize());
        REQ(d_err.download(1)[0] == sk::kBatchErrInvalidArg);
        REQ(kq.all_bytes_equal(0x5A));
    }
}

void test_kv_q8_step_desc_and_graph_and_faults() {
    for (int page_size : {4, 16}) {
        constexpr int kSlots = 32;
        constexpr int kPtStride = 16;
        constexpr int kPhysPages = kSlots * kPtStride;
        const int groups = kHeadDim / sk::KV_Q8_GROUP;
        const int cur_stride = kNHeadKv * kHeadDim;
        const size_t total_rows = static_cast<size_t>(kPhysPages) * kNHeadKv * page_size;

        std::vector<int32_t> h_pt(kSlots * kPtStride);
        for (int i = 0; i < kSlots * kPtStride; ++i) {
            h_pt[i] = (i * 17 + 5) % kPhysPages;
        }
        // Reserve special pages on slot 30 for write-eligibility rejection tests.
        h_pt[30 * kPtStride + 10] = sm::kUnmappedId;
        h_pt[30 * kPtStride + 11] = sm::kPageLoading;
        h_pt[30 * kPtStride + 12] = sm::page_id(sm::LocationTag::PinnedHost, 0u);

        DevBuf<int32_t> d_pt;
        d_pt.upload(h_pt);
        DevBuf<int8_t> kq(total_rows * kHeadDim), vq(total_rows * kHeadDim);
        DevBuf<int8_t> ref_kq(total_rows * kHeadDim), ref_vq(total_rows * kHeadDim);
        DevBuf<uint16_t> ks(total_rows * groups), vs(total_rows * groups);
        DevBuf<uint16_t> ref_ks(total_rows * groups), ref_vs(total_rows * groups);
        kq.fill_byte(0x5A); vq.fill_byte(0x5A);
        ref_kq.fill_byte(0x5A); ref_vq.fill_byte(0x5A);
        ks.fill_byte(0x5A); vs.fill_byte(0x5A);
        ref_ks.fill_byte(0x5A); ref_vs.fill_byte(0x5A);

        std::vector<float> h_kcur(32 * cur_stride), h_vcur(32 * cur_stride);
        fill_random_f32(h_kcur, 501u + page_size, -2.0f, 2.0f);
        fill_random_f32(h_vcur, 502u + page_size, -2.0f, 2.0f);
        DevBuf<float> d_kcur, d_vcur;
        d_kcur.upload(h_kcur);
        d_vcur.upload(h_vcur);

        std::vector<uint32_t> h_epochs(kSlots, 7u);
        DevBuf<uint32_t> d_epochs;
        d_epochs.upload(h_epochs);
        DevBuf<uint32_t> d_err(1);
        d_err.fill_byte(0);
        MappedU32 h_err;

        sk::PagedKvLayerDesc layer{};
        layer.k_pool = kq.ptr;
        layer.v_pool = vq.ptr;
        layer.k_scale = ks.ptr;
        layer.v_scale = vs.ptr;
        layer.page_tables = d_pt.ptr;
        layer.max_slots = kSlots;
        layer.page_table_stride = kPtStride;
        layer.num_phys_pages = kPhysPages;
        layer.page_size = page_size;
        layer.n_head_kv = kNHeadKv;
        layer.head_dim = kHeadDim;
        layer.kv_format = sk::kBatchKvInt8;
        layer.flags = (page_size == 16) ? sk::kPagedKvFlagV2 : sk::kPagedKvFlagNone;

        sk::BatchStepDesc step{};
        step.t_bucket = 32;
        step.num_runs = 17;
        step.num_rows = 17;
        step.dev_err = d_err.ptr;
        step.host_err = h_err.dev;
        step.slot_epochs_dev = d_epochs.ptr;

        const sk::QsaShapes qs = make_qsa_shapes(page_size);

        std::vector<int32_t> h_steps(32 * sk::kStepCount, 0);
        for (int i = 0; i < 17; ++i) {
            const int sl = (i * 3 + 1) % 29;  // distinct slots in 0..28 (all resident pages)
            const int pos = (i % 7) * page_size + (i % page_size);
            step.runs[i].first_row = i;
            step.runs[i].row_count = 1;
            step.runs[i].slot_id = sl;
            step.runs[i].epoch = 7u;
            step.runs[i].keep = 1;
            step.runs[i].self_commit_flag = sk::kRunFlagValid | sk::kRunFlagSelfCommit;
            step.rows[i] = {i, pos, pos + 1, 1u};
            h_steps[i * sk::kStepCount + sk::kStepPos] = pos;
        }
        for (int i = 17; i < 32; ++i) {
            step.rows[i] = {-1, -999, -999, 0u};
        }

        DevBuf<sk::BatchStepDesc> d_step(1);
        d_step.upload_one(step);
        DevBuf<int32_t> d_steps;
        d_steps.upload(h_steps);

        cudaStream_t stream = nullptr;
        CK(cudaStreamCreate(&stream));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        REQ(sk::kv_append_q8_step_desc(layer, d_step.ptr, 32, d_kcur.ptr, d_vcur.ptr, cur_stride, 32, stream));
        CK(cudaStreamEndCapture(stream, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        // Replay 1.
        CK(cudaGraphLaunch(exec, stream));
        CK(cudaStreamSynchronize(stream));
        REQ(d_err.download(1)[0] == sk::kBatchErrOk);

        for (int i = 0; i < 17; ++i) {
            const int sl = step.runs[i].slot_id;
            sk::kv_append_q8_step(ref_kq.ptr, ref_vq.ptr, ref_ks.ptr, ref_vs.ptr,
                                  d_pt.ptr + static_cast<size_t>(sl) * kPtStride,
                                  d_steps.ptr + static_cast<size_t>(i) * sk::kStepCount,
                                  d_kcur.ptr + static_cast<size_t>(i) * cur_stride,
                                  d_vcur.ptr + static_cast<size_t>(i) * cur_stride,
                                  qs, nullptr, nullptr);
        }
        CK(cudaDeviceSynchronize());
        REQ(ref_kq.download() == kq.download());
        REQ(ref_vq.download() == vq.download());
        REQ(ref_ks.download() == ks.download());
        REQ(ref_vs.download() == vs.download());

        // Replay 2 inside SAME graph with permuted slots and legal gap between active runs!
        {
            sk::BatchStepDesc gapped{};
            gapped.t_bucket = 32;
            gapped.num_runs = 2;
            gapped.num_rows = 3;
            gapped.dev_err = d_err.ptr;
            gapped.host_err = h_err.dev;
            gapped.slot_epochs_dev = d_epochs.ptr;
            gapped.runs[0] = {0, 1, 5, 7u, 1, sk::kRunFlagValid | sk::kRunFlagSelfCommit, nullptr};
            gapped.runs[1] = {2, 2, 8, 7u, 2, sk::kRunFlagValid, nullptr};
            gapped.rows[0] = {0, page_size + 1, page_size + 2, 1u};
            gapped.rows[1] = {-1, -1, -1, 0u};  // legal gap
            gapped.rows[2] = {1, 2 * page_size + 0, 2 * page_size + 1, 1u};
            gapped.rows[3] = {1, 2 * page_size + 1, 2 * page_size + 2, 1u};
            for (int i = 4; i < 32; ++i) gapped.rows[i] = {-1, -1, -1, 0u};

            d_step.upload_one(gapped);
            CK(cudaGraphLaunch(exec, stream));
            CK(cudaStreamSynchronize(stream));
            REQ(d_err.download(1)[0] == sk::kBatchErrOk);

            const int active_rows[3] = {0, 2, 3};
            for (int m : active_rows) {
                h_steps[m * sk::kStepCount + sk::kStepPos] = gapped.rows[m].logical_pos;
            }
            d_steps.upload(h_steps);
            for (int m : active_rows) {
                const int sl = gapped.runs[gapped.rows[m].run_idx].slot_id;
                sk::kv_append_q8_step(ref_kq.ptr, ref_vq.ptr, ref_ks.ptr, ref_vs.ptr,
                                      d_pt.ptr + static_cast<size_t>(sl) * kPtStride,
                                      d_steps.ptr + static_cast<size_t>(m) * sk::kStepCount,
                                      d_kcur.ptr + static_cast<size_t>(m) * cur_stride,
                                      d_vcur.ptr + static_cast<size_t>(m) * cur_stride,
                                      qs, nullptr, nullptr);
            }
            CK(cudaDeviceSynchronize());
            REQ(ref_kq.download() == kq.download());
            REQ(ref_vq.download() == vq.download());
            REQ(ref_ks.download() == ks.download());
            REQ(ref_vs.download() == vs.download());
        }

        // Helper for graph fault verification across repeated replays.
        auto run_step_graph_fault = [&](const sk::BatchStepDesc& bad_s, uint32_t expect_err,
                                        bool expect_dev_err_present = true, int repeats = 1) {
            for (int rep = 0; rep < repeats; ++rep) {
                kq.fill_byte(0x5A); vq.fill_byte(0x5A); ks.fill_byte(0x5A); vs.fill_byte(0x5A);
                d_err.fill_byte(0);
                h_err.reset();
                d_step.upload_one(bad_s);
                CK(cudaGraphLaunch(exec, stream));
                CK(cudaStreamSynchronize(stream));
                if (expect_dev_err_present) {
                    REQ(d_err.download(1)[0] == expect_err);
                }
                if (bad_s.host_err != nullptr) {
                    REQ(h_err.load() == expect_err);
                }
                REQ(kq.all_bytes_equal(0x5A));
                REQ(vq.all_bytes_equal(0x5A));
                REQ(ks.all_bytes_equal(0x5A));
                REQ(vs.all_bytes_equal(0x5A));
            }
        };

        // 1. Last-run epoch fault under 5 consecutive graph replays (tests race-free preflight!).
        {
            auto bad = step;
            bad.runs[16].epoch = 999u;
            run_step_graph_fault(bad, sk::kBatchErrEpoch, true, 5);
        }
        // 2. Null dev_err (both host_err=nullptr and host_err=valid) -> fails closed, zero writes!
        {
            auto bad = step;
            bad.dev_err = nullptr;
            bad.host_err = nullptr;
            run_step_graph_fault(bad, sk::kBatchErrNullPtr, false, 1);
            bad.host_err = h_err.dev;
            run_step_graph_fault(bad, sk::kBatchErrNullPtr, false, 1);
        }
        // 3. Disjoint ownership mask: hole inside active run & overlapping runs.
        {
            auto hole = step;
            hole.num_runs = 1;
            hole.num_rows = 1;
            hole.runs[0] = {0, 2, 1, 7u, 2, sk::kRunFlagValid, nullptr};
            hole.rows[0] = {0, 0, 1, 1u};
            hole.rows[1] = {-1, 0, 0, 0u};
            for (int i = 2; i < 32; ++i) hole.rows[i] = {-1, 0, 0, 0u};
            run_step_graph_fault(hole, sk::kBatchErrBounds);

            auto ov = hole;
            ov.num_runs = 2;
            ov.num_rows = 2;
            ov.runs[1] = {1, 2, 2, 7u, 1, sk::kRunFlagValid, nullptr};
            ov.rows[1] = {1, 0, 1, 1u};
            run_step_graph_fault(ov, sk::kBatchErrInvalidArg);
        }
        // 4. Duplicate logical_pos inside one contiguous run -> rejected!
        {
            auto dup = step;
            dup.num_runs = 1;
            dup.num_rows = 2;
            dup.runs[0] = {0, 2, 1, 7u, 2, sk::kRunFlagValid, nullptr};
            dup.rows[0] = {0, 0, 1, 1u};
            dup.rows[1] = {0, 0, 1, 1u};
            for (int i = 2; i < 32; ++i) dup.rows[i] = {-1, 0, 0, 0u};
            run_step_graph_fault(dup, sk::kBatchErrInvalidArg);
        }
        // 5. Write eligibility in step path: unmapped, loading, PinnedHost(0) all rejected!
        {
            auto bad = step;
            bad.runs[16].slot_id = 30;
            bad.rows[16].logical_pos = 10 * page_size;
            run_step_graph_fault(bad, sk::kBatchErrUnmapped);
            bad.rows[16].logical_pos = 11 * page_size;
            run_step_graph_fault(bad, sk::kBatchErrNotResident);
            bad.rows[16].logical_pos = 12 * page_size;
            run_step_graph_fault(bad, sk::kBatchErrNotResident);
        }
        // 6. Cross-role alias in step descriptor (v_pool == k_pool) rejected cleanly!
        {
            kq.fill_byte(0x5A); vq.fill_byte(0x5A); ks.fill_byte(0x5A); vs.fill_byte(0x5A);
            d_err.fill_byte(0);
            h_err.reset();
            d_step.upload_one(step);
            auto bad_layer = layer;
            bad_layer.v_pool = bad_layer.k_pool;
            REQ(sk::kv_append_q8_step_desc(bad_layer, d_step.ptr, 32, d_kcur.ptr, d_vcur.ptr,
                                           cur_stride, 32, stream));
            CK(cudaStreamSynchronize(stream));
            REQ(d_err.download(1)[0] == sk::kBatchErrInvalidArg);
            REQ(h_err.load() == sk::kBatchErrInvalidArg);
            REQ(kq.all_bytes_equal(0x5A) && vq.all_bytes_equal(0x5A) &&
                ks.all_bytes_equal(0x5A) && vs.all_bytes_equal(0x5A));
        }
        // 7. Sticky check: valid step remains a no-op while dev_err != 0.
        {
            kq.fill_byte(0x5A); vq.fill_byte(0x5A);
            const uint32_t preset = sk::kBatchErrEpoch;
            d_err.upload_one(preset);
            d_step.upload_one(step);
            CK(cudaGraphLaunch(exec, stream));
            CK(cudaStreamSynchronize(stream));
            REQ(d_err.download(1)[0] == preset);
            REQ(kq.all_bytes_equal(0x5A));
            REQ(vq.all_bytes_equal(0x5A));
        }

        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));
        CK(cudaStreamDestroy(stream));
    }

    // Fault injection on kv_append_q8_wide at M = 64, 65, 256, 512:
    // - null/null & null/host-only dev_err with bad last entries (fail-closed!)
    // - bad entry at index 33/64 (second warp) under repeated CUDA Graph replay
    // - bad last entry at 64, 65, 512 -> ALL destination bytes untouched!
    for (int M : {64, 65, 256, 512}) {
        const sk::QsaShapes s = make_qsa_shapes(4);
        const int groups = kHeadDim / sk::KV_Q8_GROUP;
        const int cur_stride = kNHeadKv * kHeadDim;
        const int pt_len = (M / 4) + 16;
        const int phys_pages = pt_len + 8;
        const size_t total_rows = static_cast<size_t>(phys_pages) * kNHeadKv * 4;

        std::vector<int32_t> h_pt(pt_len, 0);
        for (int i = 0; i < pt_len; ++i) h_pt[i] = i;
        h_pt[pt_len - 2] = phys_pages + 5;   // OOB physical page
        h_pt[pt_len - 1] = sm::kUnmappedId;  // kPageUnmapped

        DevBuf<int32_t> d_pt;
        d_pt.upload(h_pt);
        DevBuf<int8_t> kq(total_rows * kHeadDim), vq(total_rows * kHeadDim);
        DevBuf<uint16_t> ks(total_rows * groups), vs(total_rows * groups);
        DevBuf<float> d_kcur(static_cast<size_t>(M) * cur_stride);
        DevBuf<float> d_vcur(static_cast<size_t>(M) * cur_stride);
        d_kcur.fill_byte(0); d_vcur.fill_byte(0);
        DevBuf<uint32_t> d_err(1);
        MappedU32 h_err;

        auto make_valid = [&]() {
            std::vector<sk::KvAppendDesc> ds(M);
            for (int m = 0; m < M; ++m) {
                ds[m].k_q = kq.ptr;
                ds[m].v_q = vq.ptr;
                ds[m].k_scale = ks.ptr;
                ds[m].v_scale = vs.ptr;
                ds[m].page_table = d_pt.ptr;
                ds[m].pos = m;  // strictly unique physical cell per descriptor
                ds[m].cur_row = m;
                ds[m].page_table_len = pt_len;
                ds[m].num_phys_pages = phys_pages;
                ds[m].flags = sk::kKvAppendFlagValid | sk::kKvAppendFlagRequireDevice;
            }
            return ds;
        };

        auto run_fault = [&](const std::vector<sk::KvAppendDesc>& ds, uint32_t expect_err) {
            kq.fill_byte(0x5A); vq.fill_byte(0x5A); ks.fill_byte(0x5A); vs.fill_byte(0x5A);
            d_err.fill_byte(0);
            h_err.reset();
            DevBuf<sk::KvAppendDesc> d_descs;
            d_descs.upload(ds);
            REQ(sk::kv_append_q8_wide(d_descs.ptr, M, d_kcur.ptr, d_vcur.ptr, cur_stride, M, s,
                                      nullptr, d_err.ptr, h_err.dev));
            CK(cudaDeviceSynchronize());
            REQ(d_err.download(1)[0] == expect_err);
            REQ(h_err.load() == expect_err);
            REQ(kq.all_bytes_equal(0x5A));
            REQ(vq.all_bytes_equal(0x5A));
            REQ(ks.all_bytes_equal(0x5A));
            REQ(vs.all_bytes_equal(0x5A));
        };

        // Null dev_err (null/null AND null/host-only) with bad last entry -> returns false, zero writes!
        {
            auto ds = make_valid();
            ds[M - 1].pos = pt_len * 4;
            DevBuf<sk::KvAppendDesc> d_descs;
            d_descs.upload(ds);

            kq.fill_byte(0x5A); vq.fill_byte(0x5A); ks.fill_byte(0x5A); vs.fill_byte(0x5A);
            REQ(!sk::kv_append_q8_wide(d_descs.ptr, M, d_kcur.ptr, d_vcur.ptr, cur_stride, M, s,
                                       nullptr, nullptr, nullptr));
            CK(cudaDeviceSynchronize());
            REQ(kq.all_bytes_equal(0x5A) && vq.all_bytes_equal(0x5A) &&
                ks.all_bytes_equal(0x5A) && vs.all_bytes_equal(0x5A));

            h_err.reset();
            REQ(!sk::kv_append_q8_wide(d_descs.ptr, M, d_kcur.ptr, d_vcur.ptr, cur_stride, M, s,
                                       nullptr, nullptr, h_err.dev));
            CK(cudaDeviceSynchronize());
            REQ(h_err.load() == sk::kBatchErrNullPtr);
            REQ(kq.all_bytes_equal(0x5A) && vq.all_bytes_equal(0x5A) &&
                ks.all_bytes_equal(0x5A) && vs.all_bytes_equal(0x5A));
        }

        // Bad last descriptor faults.
        { auto ds = make_valid(); ds[M - 1].pos = pt_len * 4; run_fault(ds, sk::kBatchErrBounds); }
        { auto ds = make_valid(); ds[M - 1].pos = (pt_len - 2) * 4; run_fault(ds, sk::kBatchErrBounds); }
        { auto ds = make_valid(); ds[M - 1].pos = (pt_len - 1) * 4; run_fault(ds, sk::kBatchErrUnmapped); }
        { auto ds = make_valid(); ds[M - 1].cur_row = M; run_fault(ds, sk::kBatchErrBounds); }

        // Bad entry in second warp (index 33/64) under repeated CUDA Graph replay!
        if (M == 64) {
            auto ds = make_valid();
            ds[33].pos = pt_len * 4;
            DevBuf<sk::KvAppendDesc> d_descs;
            d_descs.upload(ds);
            cudaStream_t st = nullptr;
            CK(cudaStreamCreate(&st));
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t ex = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            REQ(sk::kv_append_q8_wide(d_descs.ptr, M, d_kcur.ptr, d_vcur.ptr, cur_stride, M, s,
                                      st, d_err.ptr, h_err.dev));
            CK(cudaStreamEndCapture(st, &gr));
            CK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
            for (int rep = 0; rep < 5; ++rep) {
                kq.fill_byte(0x5A); vq.fill_byte(0x5A); ks.fill_byte(0x5A); vs.fill_byte(0x5A);
                d_err.fill_byte(0);
                h_err.reset();
                CK(cudaGraphLaunch(ex, st));
                CK(cudaStreamSynchronize(st));
                REQ(d_err.download(1)[0] == sk::kBatchErrBounds);
                REQ(h_err.load() == sk::kBatchErrBounds);
                REQ(kq.all_bytes_equal(0x5A) && vq.all_bytes_equal(0x5A) &&
                    ks.all_bytes_equal(0x5A) && vs.all_bytes_equal(0x5A));
            }
            CK(cudaGraphExecDestroy(ex));
            CK(cudaGraphDestroy(gr));
            CK(cudaStreamDestroy(st));
        }

        // Sticky error pre-set prevents mutation even on completely valid descriptors.
        {
            auto ds = make_valid();
            kq.fill_byte(0x5A); vq.fill_byte(0x5A);
            const uint32_t preset = sk::kBatchErrEpoch;
            d_err.upload_one(preset);
            DevBuf<sk::KvAppendDesc> d_descs;
            d_descs.upload(ds);
            REQ(sk::kv_append_q8_wide(d_descs.ptr, M, d_kcur.ptr, d_vcur.ptr, cur_stride, M, s,
                                      nullptr, d_err.ptr, h_err.dev));
            CK(cudaDeviceSynchronize());
            REQ(d_err.download(1)[0] == preset);
            REQ(kq.all_bytes_equal(0x5A) && vq.all_bytes_equal(0x5A));
        }
    }
}

void run_kv_q8_suite() {
    const int ms[] = {1, 2, 4, 8, 9, 16, 17, 32, 64, 256, 512};
    for (int page_size : {4, 16}) {
        for (int M : ms) {
            test_kv_q8_wide_parity_for(M, page_size, M <= 32);
        }
    }
    test_kv_q8_write_eligibility_exclusivity_and_quant_contract();
    test_kv_q8_step_desc_and_graph_and_faults();
    std::puts("[PASS] kv_append_q8_wide & kv_append_q8_step_desc (M=1..512, P=4/16, exclusivity, eligibility, quant contract, graph, faults)");
}

// ============================================================================
// Suite 2: Wide online (m, l, O) Paged FlashDecoding
// ============================================================================
struct KvFixture {
    int n_slots = 0;
    int page_size = 4;
    int pt_stride = 0;
    int phys_pages = 0;
    bool is_int8 = true;
    std::vector<int32_t> h_pt;
    std::vector<int8_t> h_kq, h_vq;
    std::vector<uint16_t> h_ks, h_vs;
    std::vector<uint16_t> h_kf16, h_vf16;

    DevBuf<int32_t> d_pt;
    DevBuf<int8_t> d_kq, d_vq;
    DevBuf<uint16_t> d_ks, d_vs;
    DevBuf<uint16_t> d_kf16, d_vf16;

    void init(int slots, int max_ctx, int ps, bool int8_kv, uint32_t seed) {
        n_slots = slots;
        page_size = ps;
        is_int8 = int8_kv;
        pt_stride = (max_ctx + ps - 1) / ps + 2;
        const int unique_pages = std::max(pt_stride, std::min(slots * pt_stride, 2048));
        phys_pages = unique_pages;
        h_pt.assign(static_cast<size_t>(slots) * pt_stride, sm::kUnmappedId);
        std::mt19937 rng(seed);
        for (int sl = 0; sl < slots; ++sl) {
            for (int lp = 0; lp < pt_stride; ++lp) {
                h_pt[static_cast<size_t>(sl) * pt_stride + lp] =
                    static_cast<int32_t>((static_cast<uint64_t>(sl) * 131 + static_cast<uint64_t>(lp) * 37 + 7) %
                                         static_cast<uint64_t>(phys_pages));
            }
        }
        d_pt.upload(h_pt);

        const size_t total_rows = static_cast<size_t>(phys_pages) * kNHeadKv * ps;
        if (int8_kv) {
            const int groups = kHeadDim / sk::KV_Q8_GROUP;
            h_kq.resize(total_rows * kHeadDim);
            h_vq.resize(total_rows * kHeadDim);
            h_ks.resize(total_rows * groups);
            h_vs.resize(total_rows * groups);
            std::uniform_int_distribution<int> cdist(-127, 127);
            std::uniform_real_distribution<float> sdist(0.004f, 0.03f);
            for (auto& c : h_kq) c = static_cast<int8_t>(cdist(rng));
            for (auto& c : h_vq) c = static_cast<int8_t>(cdist(rng));
            for (auto& sc : h_ks) sc = f32_to_half_bits(sdist(rng));
            for (auto& sc : h_vs) sc = f32_to_half_bits(sdist(rng));
            d_kq.upload(h_kq);
            d_vq.upload(h_vq);
            d_ks.upload(h_ks);
            d_vs.upload(h_vs);
        } else {
            h_kf16.resize(total_rows * kHeadDim);
            h_vf16.resize(total_rows * kHeadDim);
            std::uniform_real_distribution<float> fdist(-1.2f, 1.2f);
            for (auto& x : h_kf16) x = f32_to_half_bits(fdist(rng));
            for (auto& x : h_vf16) x = f32_to_half_bits(fdist(rng));
            d_kf16.upload(h_kf16);
            d_vf16.upload(h_vf16);
        }
    }

    sk::PagedKvLayerDesc layer_desc() const {
        sk::PagedKvLayerDesc d{};
        d.k_pool = is_int8 ? static_cast<void*>(d_kq.ptr) : static_cast<void*>(d_kf16.ptr);
        d.v_pool = is_int8 ? static_cast<void*>(d_vq.ptr) : static_cast<void*>(d_vf16.ptr);
        d.k_scale = is_int8 ? d_ks.ptr : nullptr;
        d.v_scale = is_int8 ? d_vs.ptr : nullptr;
        d.page_tables = d_pt.ptr;
        d.max_slots = n_slots;
        d.page_table_stride = pt_stride;
        d.num_phys_pages = phys_pages;
        d.page_size = page_size;
        d.n_head_kv = kNHeadKv;
        d.head_dim = kHeadDim;
        d.kv_format = is_int8 ? sk::kBatchKvInt8 : sk::kBatchKvFp16;
        d.flags = (page_size == 16) ? sk::kPagedKvFlagV2 : sk::kPagedKvFlagNone;
        return d;
    }

    sk::QsaAttnPools legacy_pool_for_slot(int sl) const {
        sk::QsaAttnPools p{};
        if (is_int8) {
            p.k_q = d_kq.ptr;
            p.v_q = d_vq.ptr;
            p.k_scale = d_ks.ptr;
            p.v_scale = d_vs.ptr;
            p.storage = sm::KvFormat::Int8;
        } else {
            p.k_pool = d_kf16.ptr;
            p.v_pool = d_vf16.ptr;
            p.storage = sm::KvFormat::Fp16;
        }
        p.page_table = d_pt.ptr + static_cast<size_t>(sl) * pt_stride;
        return p;
    }

    void cpu_attn_row(const float* q_row, int slot_id, const int32_t* row_ids, int n_ids,
                      float* out_row) const {
        const int G = kNHead / kNHeadKv;
        const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
        const int groups = kHeadDim / sk::KV_Q8_GROUP;
        std::vector<double> scores(n_ids);
        for (int kvh = 0; kvh < kNHeadKv; ++kvh) {
            for (int gh = 0; gh < G; ++gh) {
                const int head = kvh * G + gh;
                const float* qh = q_row + static_cast<size_t>(head) * kHeadDim;
                double mx = -1e300;
                int valid_cnt = 0;
                for (int ci = 0; ci < n_ids; ++ci) {
                    const int cell = row_ids ? row_ids[ci] : ci;
                    const int lp = cell / page_size;
                    const int32_t raw_p = h_pt[static_cast<size_t>(slot_id) * pt_stride + lp];
                    if (!sm::device_page(raw_p)) {
                        scores[ci] = -1e300;
                        continue;
                    }
                    const size_t prow = (static_cast<size_t>(raw_p) * kNHeadKv + kvh) * page_size + (cell % page_size);
                    double dot = 0.0;
                    if (is_int8) {
                        for (int g = 0; g < groups; ++g) {
                            const double sc = static_cast<double>(half_bits_to_f32(h_ks[prow * groups + g]));
                            for (int d = 0; d < sk::KV_Q8_GROUP; ++d) {
                                const int idx = g * sk::KV_Q8_GROUP + d;
                                dot += static_cast<double>(qh[idx]) *
                                       (static_cast<double>(h_kq[prow * kHeadDim + idx]) * sc);
                            }
                        }
                    } else {
                        for (int d = 0; d < kHeadDim; ++d) {
                            dot += static_cast<double>(qh[d]) *
                                   static_cast<double>(half_bits_to_f32(h_kf16[prow * kHeadDim + d]));
                        }
                    }
                    scores[ci] = dot * scale;
                    if (scores[ci] > mx) mx = scores[ci];
                    ++valid_cnt;
                }
                float* dst = out_row + static_cast<size_t>(head) * kHeadDim;
                if (valid_cnt == 0) {
                    std::fill(dst, dst + kHeadDim, 0.0f);
                    continue;
                }
                std::vector<double> acc(kHeadDim, 0.0);
                double l_sum = 0.0;
                for (int ci = 0; ci < n_ids; ++ci) {
                    if (scores[ci] < -1e200) continue;
                    const double w = std::exp(scores[ci] - mx);
                    l_sum += w;
                    const int cell = row_ids ? row_ids[ci] : ci;
                    const int lp = cell / page_size;
                    const int32_t raw_p = h_pt[static_cast<size_t>(slot_id) * pt_stride + lp];
                    const size_t prow = (static_cast<size_t>(raw_p) * kNHeadKv + kvh) * page_size + (cell % page_size);
                    if (is_int8) {
                        for (int g = 0; g < groups; ++g) {
                            const double sc = static_cast<double>(half_bits_to_f32(h_vs[prow * groups + g]));
                            for (int d = 0; d < sk::KV_Q8_GROUP; ++d) {
                                const int idx = g * sk::KV_Q8_GROUP + d;
                                acc[idx] += w * (static_cast<double>(h_vq[prow * kHeadDim + idx]) * sc);
                            }
                        }
                    } else {
                        for (int d = 0; d < kHeadDim; ++d) {
                            acc[d] += w * static_cast<double>(half_bits_to_f32(h_vf16[prow * kHeadDim + d]));
                        }
                    }
                }
                for (int d = 0; d < kHeadDim; ++d) {
                    dst[d] = (l_sum > 0.0) ? static_cast<float>(acc[d] / l_sum) : 0.0f;
                }
            }
        }
    }
};

void build_ascending_ids(int L, int cap, std::vector<int32_t>& row_ids, int& out_n_ids) {
    out_n_ids = std::min(L, cap);
    row_ids.assign(cap, 0);
    if (out_n_ids == L) {
        for (int i = 0; i < out_n_ids; ++i) row_ids[i] = i;
    } else {
        for (int i = 0; i < out_n_ids; ++i) {
            row_ids[i] = static_cast<int32_t>((static_cast<int64_t>(i) * (L - 1)) / (out_n_ids - 1));
        }
        for (int i = 1; i < out_n_ids; ++i) {
            if (row_ids[i] <= row_ids[i - 1]) row_ids[i] = row_ids[i - 1] + 1;
        }
        if (row_ids[out_n_ids - 1] >= L) {
            for (int i = 0; i < out_n_ids; ++i) row_ids[i] = (L - out_n_ids) + i;
        }
    }
}

void verify_attn_case(const KvFixture& fix, int T, int L, int cap,
                      int force_splits, bool use_ids, bool use_steps,
                      bool check_cpu_all_rows,
                      sk::QsaAttnWideMode mode = sk::QsaAttnWideMode::kQsaSparse,
                      bool force_simt = false) {
    const sk::QsaShapes qs = make_qsa_shapes(fix.page_size);

    const int n_splits = sk::qsa_decode_attn_wide_splits(cap, T, force_splits);
    const uint64_t wide_scr_floats = sk::qsa_decode_attn_wide_scratch_floats(cap, qs, T, force_splits);
    if (n_splits == 1) REQ(wide_scr_floats == 0ull);

    std::vector<float> h_q(static_cast<size_t>(T) * kNHead * kHeadDim);
    fill_random_f32(h_q, static_cast<uint32_t>(700 + T * 31 + L + (fix.is_int8 ? 0 : 10000)), -0.8f, 0.8f);
    DevBuf<float> d_q;
    d_q.upload(h_q);

    std::vector<int32_t> h_ids(static_cast<size_t>(T) * cap, 0);
    std::vector<int32_t> h_steps(static_cast<size_t>(T) * sk::kStepCount, 0);
    std::vector<sk::QsaAttnPools> h_legacy_pools(T);
    sk::BatchStepDesc step{};
    step.t_bucket = T;
    step.num_runs = T;
    step.num_rows = T;

    DevBuf<uint32_t> d_err(1);
    d_err.fill_byte(0);
    MappedU32 h_err;
    step.dev_err = d_err.ptr;
    step.host_err = h_err.dev;

    std::vector<int> row_n_ids(T, 0);
    for (int m = 0; m < T; ++m) {
        const int sl = (m * 3 + 1) % fix.n_slots;
        const int Lm = (L >= 64 && (m & 1) == 1) ? std::max(16, L - (m % 5) * 7) : L;
        std::vector<int32_t> rids;
        int n_ids = 0;
        build_ascending_ids(Lm, cap, rids, n_ids);
        row_n_ids[m] = n_ids;
        std::memcpy(h_ids.data() + static_cast<size_t>(m) * cap, rids.data(), static_cast<size_t>(cap) * sizeof(int32_t));
        h_steps[static_cast<size_t>(m) * sk::kStepCount + sk::kStepPos] = Lm - 1;
        h_steps[static_cast<size_t>(m) * sk::kStepCount + sk::kStepWidth] = n_ids;
        h_legacy_pools[m] = fix.legacy_pool_for_slot(sl);

        step.runs[m].first_row = m;
        step.runs[m].row_count = 1;
        step.runs[m].slot_id = sl;
        step.runs[m].keep = 1;
        step.runs[m].self_commit_flag = sk::kRunFlagValid | sk::kRunFlagSelfCommit;
        step.rows[m] = {m, Lm - 1, n_ids, 1u};
    }

    DevBuf<int32_t> d_ids, d_steps;
    d_ids.upload(h_ids);
    d_steps.upload(h_steps);
    DevBuf<sk::QsaAttnPools> d_legacy_pools;
    d_legacy_pools.upload(h_legacy_pools);
    DevBuf<sk::BatchStepDesc> d_step(1);
    d_step.upload_one(step);

    DevBuf<float> d_wide_out(static_cast<size_t>(T) * kNHead * kHeadDim);
    d_wide_out.fill_byte(0xCD);
    DevBuf<float> d_wide_scr;
    float* wide_scr_ptr = nullptr;
    if (wide_scr_floats > 0ull) {
        d_wide_scr.alloc(wide_scr_floats);
        wide_scr_ptr = d_wide_scr.ptr;
    }

    const bool ok_wide = sk::qsa_decode_attn_wide(
        d_q.ptr, fix.layer_desc(), d_step.ptr, T,
        use_ids ? d_ids.ptr : nullptr, use_ids ? cap : 0,
        use_steps ? d_steps.ptr : nullptr, cap, qs, wide_scr_ptr, d_wide_out.ptr, nullptr,
        force_splits, mode, force_simt);
    REQ(ok_wide);
    CK(cudaDeviceSynchronize());
    REQ(d_err.download(1)[0] == sk::kBatchErrOk);
    REQ(h_err.load() == sk::kBatchErrOk);
    const auto h_wide = d_wide_out.download();

    const uint64_t leg_stride = sk::qsa_decode_attn_scratch_floats(cap, qs);
    DevBuf<float> d_leg_scr(leg_stride * static_cast<uint64_t>(T));
    DevBuf<float> d_leg_out(static_cast<size_t>(T) * kNHead * kHeadDim);
    const bool ok_leg = sk::qsa_decode_attn_slots_indirect(
        d_q.ptr, d_legacy_pools.ptr, fix.is_int8 ? 1 : 0, false,
        d_ids.ptr, d_steps.ptr, cap, qs, d_leg_scr.ptr, d_leg_out.ptr, T, nullptr);
    REQ(ok_leg);
    CK(cudaDeviceSynchronize());
    const auto h_leg = d_leg_out.download();

    double max_abs = 0.0, max_rel = 0.0;
    const bool match_leg = compare_f32(h_wide, h_leg, 5e-4f, max_abs, max_rel);
    if (!match_leg) {
        std::fprintf(stderr,
                     "ATTN LEGACY MISMATCH (T=%d L=%d cap=%d ps=%d i8=%d P=%d simt=%d): max_abs=%.6g max_rel=%.6g\n",
                     T, L, cap, fix.page_size, fix.is_int8 ? 1 : 0, n_splits, force_simt ? 1 : 0, max_abs, max_rel);
    }
    REQ(match_leg);

    std::vector<int> rows_to_check;
    if (check_cpu_all_rows || T <= 4) {
        for (int m = 0; m < T; ++m) rows_to_check.push_back(m);
    } else {
        rows_to_check = {0, 1, T / 2, T - 1};
    }
    std::vector<float> cpu_row(static_cast<size_t>(kNHead) * kHeadDim);
    for (int m : rows_to_check) {
        const int sl = step.runs[m].slot_id;
        fix.cpu_attn_row(h_q.data() + static_cast<size_t>(m) * kNHead * kHeadDim,
                         sl,
                         use_ids ? (h_ids.data() + static_cast<size_t>(m) * cap) : nullptr,
                         row_n_ids[m], cpu_row.data());
        std::vector<float> got_row(
            h_wide.begin() + static_cast<ptrdiff_t>(m) * kNHead * kHeadDim,
            h_wide.begin() + static_cast<ptrdiff_t>(m + 1) * kNHead * kHeadDim);
        double ca = 0.0, cr = 0.0;
        const bool match_cpu = compare_f32(got_row, cpu_row, 5e-4f, ca, cr);
        if (!match_cpu) {
            std::fprintf(stderr,
                         "ATTN CPU MISMATCH (m=%d T=%d L=%d cap=%d ps=%d i8=%d P=%d simt=%d): max_abs=%.6g max_rel=%.6g\n",
                         m, T, L, cap, fix.page_size, fix.is_int8 ? 1 : 0, n_splits, force_simt ? 1 : 0, ca, cr);
        }
        REQ(match_cpu);
    }
}

void test_attn_preflight_causal_mode_and_simt() {
    // 1. Preflight before ANY CTA write: invalid last cell ID (-1) and bad phys page (num_phys_pages)
    //    tested for BOTH TC and forced SIMT, BOTH single-split (P=1) and multi-split (P>1),
    //    with BOTH attn AND scratch poisoned!
    for (bool is_int8 : {true, false}) {
        KvFixture fix;
        fix.init(8, 256, 4, is_int8, is_int8 ? 6101u : 6102u);
        // Inject an OOB physical page on slot 1 lp 0.
        fix.h_pt[1 * fix.pt_stride + 0] = fix.phys_pages;
        fix.d_pt.upload(fix.h_pt);

        const sk::QsaShapes qs = make_qsa_shapes(4);
        constexpr int kCap = 256;
        constexpr int kT = 2;
        std::vector<float> h_q(kT * kNHead * kHeadDim, 0.25f);
        DevBuf<float> d_q;
        d_q.upload(h_q);
        DevBuf<float> d_out(kT * kNHead * kHeadDim);
        DevBuf<uint32_t> d_err(1);
        MappedU32 h_err;

        for (bool force_simt : {false, true}) {
            for (int force_splits : {1, 2}) {
                const uint64_t scr_f = sk::qsa_decode_attn_wide_scratch_floats(kCap, qs, kT, force_splits);
                DevBuf<float> d_scr(std::max<uint64_t>(1ull, scr_f));

                auto check_no_write = [&](const sk::BatchStepDesc& st_desc,
                                          const std::vector<int32_t>& ids_vec,
                                          uint32_t expect_err, bool check_dev_err = true) {
                    DevBuf<int32_t> d_ids;
                    d_ids.upload(ids_vec);
                    DevBuf<sk::BatchStepDesc> d_step(1);
                    d_step.upload_one(st_desc);
                    d_out.fill_byte(0xA5);
                    d_scr.fill_byte(0x5A);
                    d_err.fill_byte(0);
                    h_err.reset();

                    const bool ok = sk::qsa_decode_attn_wide(
                        d_q.ptr, fix.layer_desc(), d_step.ptr, kT,
                        d_ids.ptr, kCap, nullptr, kCap, qs,
                        scr_f ? d_scr.ptr : nullptr, d_out.ptr, nullptr,
                        force_splits, sk::QsaAttnWideMode::kQsaSparse, force_simt);
                    REQ(ok);
                    CK(cudaDeviceSynchronize());
                    if (check_dev_err) REQ(d_err.download(1)[0] == expect_err);
                    if (st_desc.host_err != nullptr) REQ(h_err.load() == expect_err);
                    REQ(d_out.all_bytes_equal(0xA5));
                    REQ(d_scr.all_bytes_equal(0x5A));
                };

                // Case A: row 0 valid (slot 0, ID 0), row 1 invalid ID (-1).
                {
                    sk::BatchStepDesc s{};
                    s.t_bucket = kT; s.num_runs = 2; s.num_rows = 2;
                    s.dev_err = d_err.ptr; s.host_err = h_err.dev;
                    s.runs[0] = {0, 1, 0, 0u, 1, sk::kRunFlagValid | sk::kRunFlagSelfCommit, nullptr};
                    s.runs[1] = {1, 1, 2, 0u, 1, sk::kRunFlagValid | sk::kRunFlagSelfCommit, nullptr};
                    s.rows[0] = {0, 0, 1, 1u};
                    s.rows[1] = {1, 0, 1, 1u};
                    std::vector<int32_t> ids(kT * kCap, 0);
                    ids[0] = 0;
                    ids[kCap + 0] = -1;
                    check_no_write(s, ids, sk::kBatchErrBounds);
                }

                // Case B: row 0 valid (slot 0), row 1 mapped to OOB physical page (slot 1 lp 0 == num_phys_pages).
                {
                    sk::BatchStepDesc s{};
                    s.t_bucket = kT; s.num_runs = 2; s.num_rows = 2;
                    s.dev_err = d_err.ptr; s.host_err = h_err.dev;
                    s.runs[0] = {0, 1, 0, 0u, 1, sk::kRunFlagValid | sk::kRunFlagSelfCommit, nullptr};
                    s.runs[1] = {1, 1, 1, 0u, 1, sk::kRunFlagValid | sk::kRunFlagSelfCommit, nullptr};
                    s.rows[0] = {0, 0, 1, 1u};
                    s.rows[1] = {1, 0, 1, 1u};
                    std::vector<int32_t> ids(kT * kCap, 0);
                    check_no_write(s, ids, sk::kBatchErrBounds);
                }

                // Case C: null dev_err (null/null & null/host-only) with bad owner run_idx=32 -> fail-closed!
                {
                    sk::BatchStepDesc s{};
                    s.t_bucket = kT; s.num_runs = 1; s.num_rows = 1;
                    s.dev_err = nullptr; s.host_err = nullptr;
                    s.runs[0] = {0, 1, 0, 0u, 1, sk::kRunFlagValid | sk::kRunFlagSelfCommit, nullptr};
                    s.rows[0] = {32, 0, 1, 1u};
                    std::vector<int32_t> ids(kT * kCap, 0);
                    check_no_write(s, ids, sk::kBatchErrNullPtr, false);
                    s.host_err = h_err.dev;
                    check_no_write(s, ids, sk::kBatchErrNullPtr, false);
                }
            }
        }
    }

    // 2. Causal frontier & QSA sparse vs dense mode (2051/2052 boundary & future cell inside last mapped page).
    {
        KvFixture fix;
        fix.init(4, 3072, 4, false, 6201u);
        // Set slot 0 page 0 cells: cell 0 V = 0.0, cell 1 V = 2.0, K = 0.0.
        const int32_t phys0 = fix.h_pt[0];
        for (int kvh = 0; kvh < kNHeadKv; ++kvh) {
            const size_t r0 = (static_cast<size_t>(phys0) * kNHeadKv + kvh) * 4 + 0;
            const size_t r1 = (static_cast<size_t>(phys0) * kNHeadKv + kvh) * 4 + 1;
            for (int d = 0; d < kHeadDim; ++d) {
                fix.h_kf16[r0 * kHeadDim + d] = f32_to_half_bits(0.0f);
                fix.h_kf16[r1 * kHeadDim + d] = f32_to_half_bits(0.0f);
                fix.h_vf16[r0 * kHeadDim + d] = f32_to_half_bits(0.0f);
                fix.h_vf16[r1 * kHeadDim + d] = f32_to_half_bits(2.0f);
            }
        }
        fix.d_kf16.upload(fix.h_kf16);
        fix.d_vf16.upload(fix.h_vf16);

        const sk::QsaShapes qs = make_qsa_shapes(4);
        DevBuf<float> d_q(kNHead * kHeadDim);
        d_q.fill_byte(0);
        DevBuf<float> d_out(kNHead * kHeadDim);
        DevBuf<uint32_t> d_err(1);
        MappedU32 h_err;

        // Valid causal step at pos=0, width=1 -> exact 0.0f.
        {
            sk::BatchStepDesc s{};
            s.t_bucket = 1; s.num_runs = 1; s.num_rows = 1;
            s.dev_err = d_err.ptr; s.host_err = h_err.dev;
            s.runs[0] = {0, 1, 0, 0u, 1, sk::kRunFlagValid | sk::kRunFlagSelfCommit, nullptr};
            s.rows[0] = {0, 0, 1, 1u};
            DevBuf<sk::BatchStepDesc> d_step(1);
            d_step.upload_one(s);
            d_err.fill_byte(0);
            d_out.fill_byte(0xA5);
            REQ(sk::qsa_decode_attn_wide(d_q.ptr, fix.layer_desc(), d_step.ptr, 1, nullptr, 0,
                                         nullptr, 64, qs, nullptr, d_out.ptr, nullptr, 1));
            CK(cudaDeviceSynchronize());
            REQ(d_err.download(1)[0] == sk::kBatchErrOk);
            for (float v : d_out.download()) REQ(v == 0.0f);
        }

        // Future cell in dense width=2 at pos=0 rejected for BOTH causal_len and steps width sources!
        for (bool use_steps : {false, true}) {
            sk::BatchStepDesc s{};
            s.t_bucket = 1; s.num_runs = 1; s.num_rows = 1;
            s.dev_err = d_err.ptr; s.host_err = h_err.dev;
            s.runs[0] = {0, 1, 0, 0u, 1, sk::kRunFlagValid | sk::kRunFlagSelfCommit, nullptr};
            s.rows[0] = {0, 0, use_steps ? 1 : 2, 1u};
            std::vector<int32_t> h_steps = {0, 1, 0, 2};
            DevBuf<int32_t> d_steps;
            d_steps.upload(h_steps);
            DevBuf<sk::BatchStepDesc> d_step(1);
            d_step.upload_one(s);
            d_err.fill_byte(0);
            d_out.fill_byte(0xA5);
            REQ(sk::qsa_decode_attn_wide(d_q.ptr, fix.layer_desc(), d_step.ptr, 1, nullptr, 0,
                                         use_steps ? d_steps.ptr : nullptr, 64, qs, nullptr,
                                         d_out.ptr, nullptr, 1));
            CK(cudaDeviceSynchronize());
            REQ(d_err.download(1)[0] == sk::kBatchErrBounds);
            REQ(d_out.all_bytes_equal(0xA5));
        }

        // Explicit sparse ID [1] (future cell inside mapped page 0) at pos=0 rejected!
        {
            sk::BatchStepDesc s{};
            s.t_bucket = 1; s.num_runs = 1; s.num_rows = 1;
            s.dev_err = d_err.ptr; s.host_err = h_err.dev;
            s.runs[0] = {0, 1, 0, 0u, 1, sk::kRunFlagValid | sk::kRunFlagSelfCommit, nullptr};
            s.rows[0] = {0, 0, 1, 1u};
            std::vector<int32_t> ids(64, 0);
            ids[0] = 1;  // > logical_pos (0)
            DevBuf<int32_t> d_ids;
            d_ids.upload(ids);
            DevBuf<sk::BatchStepDesc> d_step(1);
            d_step.upload_one(s);
            d_err.fill_byte(0);
            d_out.fill_byte(0xA5);
            REQ(sk::qsa_decode_attn_wide(d_q.ptr, fix.layer_desc(), d_step.ptr, 1, d_ids.ptr, 64,
                                         nullptr, 64, qs, nullptr, d_out.ptr, nullptr, 1));
            CK(cudaDeviceSynchronize());
            REQ(d_err.download(1)[0] == sk::kBatchErrBounds);
            REQ(d_out.all_bytes_equal(0xA5));
        }

        // 2051 / 2052 boundary in kQsaSparse vs kDense modes!
        {
            constexpr int kCap = 2052;
            const uint64_t scr_f = sk::qsa_decode_attn_wide_scratch_floats(kCap, qs, 1);
            DevBuf<float> d_scr(std::max<uint64_t>(1ull, scr_f));
            std::vector<int32_t> ids(kCap);
            for (int i = 0; i < kCap; ++i) ids[i] = i;
            DevBuf<int32_t> d_ids;
            d_ids.upload(ids);

            sk::BatchStepDesc s{};
            s.t_bucket = 1; s.num_runs = 1; s.num_rows = 1;
            s.dev_err = d_err.ptr; s.host_err = h_err.dev;
            s.runs[0] = {0, 1, 0, 0u, 1, sk::kRunFlagValid | sk::kRunFlagSelfCommit, nullptr};
            s.rows[0] = {0, 3000, 2051, 1u};
            DevBuf<sk::BatchStepDesc> d_step(1);
            d_step.upload_one(s);

            // kQsaSparse width 2051 -> OK.
            d_err.fill_byte(0);
            REQ(sk::qsa_decode_attn_wide(d_q.ptr, fix.layer_desc(), d_step.ptr, 1, d_ids.ptr, kCap,
                                         nullptr, kCap, qs, d_scr.ptr, d_out.ptr, nullptr, 0,
                                         sk::QsaAttnWideMode::kQsaSparse));
            CK(cudaDeviceSynchronize());
            REQ(d_err.download(1)[0] == sk::kBatchErrOk);

            // kQsaSparse width 2052 -> REJECTED!
            s.rows[0].causal_len = 2052;
            d_step.upload_one(s);
            d_err.fill_byte(0);
            d_out.fill_byte(0xA5);
            d_scr.fill_byte(0x5A);
            REQ(sk::qsa_decode_attn_wide(d_q.ptr, fix.layer_desc(), d_step.ptr, 1, d_ids.ptr, kCap,
                                         nullptr, kCap, qs, d_scr.ptr, d_out.ptr, nullptr, 0,
                                         sk::QsaAttnWideMode::kQsaSparse));
            CK(cudaDeviceSynchronize());
            REQ(d_err.download(1)[0] == sk::kBatchErrBounds);
            REQ(d_out.all_bytes_equal(0xA5));
            REQ(d_scr.all_bytes_equal(0x5A));

            // kDense width 2052 -> OK!
            d_err.fill_byte(0);
            REQ(sk::qsa_decode_attn_wide(d_q.ptr, fix.layer_desc(), d_step.ptr, 1, d_ids.ptr, kCap,
                                         nullptr, kCap, qs, d_scr.ptr, d_out.ptr, nullptr, 0,
                                         sk::QsaAttnWideMode::kDense));
            CK(cudaDeviceSynchronize());
            REQ(d_err.download(1)[0] == sk::kBatchErrOk);

            // Overflowing ids_stride = 2^62 and grid.y > 65535 (n_head_kv = 65536) rejected on host!
            d_err.fill_byte(0);
            d_out.fill_byte(0xA5);
            REQ(!sk::qsa_decode_attn_wide(d_q.ptr, fix.layer_desc(), d_step.ptr, 1, d_ids.ptr,
                                          int64_t{1} << 62, nullptr, kCap, qs, d_scr.ptr, d_out.ptr,
                                          nullptr, 0, sk::QsaAttnWideMode::kDense));
            CK(cudaDeviceSynchronize());
            REQ(d_err.download(1)[0] == sk::kBatchErrBounds);
            REQ(d_out.all_bytes_equal(0xA5));

            sk::PagedKvLayerDesc gy_layer = fix.layer_desc();
            gy_layer.n_head_kv = 65536;
            sk::QsaShapes gy_qs = qs;
            gy_qs.n_head_kv = 65536;
            gy_qs.n_head = 65536 * (kNHead / kNHeadKv);
            d_err.fill_byte(0);
            d_out.fill_byte(0xA5);
            REQ(!sk::qsa_decode_attn_wide(d_q.ptr, gy_layer, d_step.ptr, 1, d_ids.ptr, kCap,
                                          nullptr, kCap, gy_qs, d_scr.ptr, d_out.ptr,
                                          nullptr, 0, sk::QsaAttnWideMode::kDense));
            CK(cudaDeviceSynchronize());
            REQ(d_err.download(1)[0] == sk::kBatchErrInvalidArg);
            REQ(d_out.all_bytes_equal(0xA5));
        }
    }

    // 3. Padded single-pass (P == 1, scratch == nullptr) output zeroing for BOTH TC and forced SIMT!
    for (bool force_simt : {false, true}) {
        KvFixture fix;
        fix.init(32, 256, 4, true, 6301u + (force_simt ? 1u : 0u));
        const sk::QsaShapes qs = make_qsa_shapes(4);
        constexpr int kBucket = 32;
        constexpr int kActive = 9;
        constexpr int kCap = 256;

        std::vector<float> h_q(kBucket * kNHead * kHeadDim);
        fill_random_f32(h_q, 6310u, -0.7f, 0.7f);
        DevBuf<float> d_q;
        d_q.upload(h_q);
        DevBuf<float> d_out(kBucket * kNHead * kHeadDim);
        d_out.fill_byte(0xFF);  // NaN poison
        DevBuf<uint32_t> d_err(1);
        d_err.fill_byte(0);

        sk::BatchStepDesc s{};
        s.t_bucket = kBucket; s.num_runs = kActive; s.num_rows = kActive;
        s.dev_err = d_err.ptr;
        for (int m = 0; m < kActive; ++m) {
            s.runs[m] = {m, 1, m, 0u, 1, sk::kRunFlagValid | sk::kRunFlagSelfCommit, nullptr};
            s.rows[m] = {m, 63 + m * 8, 64 + m * 8, 1u};
        }
        for (int m = kActive; m < kBucket; ++m) s.rows[m] = {-1, -1, -1, 0u};
        DevBuf<sk::BatchStepDesc> d_step(1);
        d_step.upload_one(s);

        REQ(sk::qsa_decode_attn_wide(d_q.ptr, fix.layer_desc(), d_step.ptr, kBucket, nullptr, 0,
                                     nullptr, kCap, qs, nullptr, d_out.ptr, nullptr, 1,
                                     sk::QsaAttnWideMode::kQsaSparse, force_simt));
        CK(cudaDeviceSynchronize());
        REQ(d_err.download(1)[0] == sk::kBatchErrOk);
        const auto h_out = d_out.download();
        for (int m = kActive; m < kBucket; ++m) {
            for (int i = 0; i < kNHead * kHeadDim; ++i) {
                const float v = h_out[static_cast<size_t>(m) * kNHead * kHeadDim + i];
                REQ(std::isfinite(v) && v == 0.0f);
            }
        }
        std::vector<float> cpu_row(kNHead * kHeadDim);
        for (int m : {0, kActive - 1}) {
            fix.cpu_attn_row(h_q.data() + static_cast<size_t>(m) * kNHead * kHeadDim,
                             m, nullptr, s.rows[m].causal_len, cpu_row.data());
            std::vector<float> got(h_out.begin() + static_cast<ptrdiff_t>(m) * kNHead * kHeadDim,
                                   h_out.begin() + static_cast<ptrdiff_t>(m + 1) * kNHead * kHeadDim);
            double ca = 0.0, cr = 0.0;
            REQ(compare_f32(got, cpu_row, 5e-4f, ca, cr));
        }
    }
}

// Standalone cold-cache multi-thread first-use test for thread-safe TC capability cache.
// Called FIRST in main() before any prior automatic TC dispatch can warm the per-device cache.
void test_attn_concurrent_cold_tc_init() {
    KvFixture fix;
    fix.init(8, 128, 4, true, 6401u);
    const sk::QsaShapes qs = make_qsa_shapes(4);
    std::vector<float> h_q(kNHead * kHeadDim);
    fill_random_f32(h_q, 6410u, -0.5f, 0.5f);
    std::vector<float> cpu_ref(kNHead * kHeadDim);
    fix.cpu_attn_row(h_q.data(), 0, nullptr, 64, cpu_ref.data());

    constexpr int kThreads = 8;
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::atomic<int> ok_count{0};
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int ti = 0; ti < kThreads; ++ti) {
        threads.emplace_back([&, ti]() {
            CK(cudaSetDevice(0));
            cudaStream_t st = nullptr;
            CK(cudaStreamCreate(&st));
            DevBuf<float> dq, dout(kNHead * kHeadDim);
            dq.upload(h_q);
            DevBuf<uint32_t> derr(1);
            derr.fill_byte(0);
            sk::BatchStepDesc s{};
            s.t_bucket = 1; s.num_runs = 1; s.num_rows = 1;
            s.dev_err = derr.ptr;
            s.runs[0] = {0, 1, 0, 0u, 1, sk::kRunFlagValid | sk::kRunFlagSelfCommit, nullptr};
            s.rows[0] = {0, 63, 64, 1u};
            DevBuf<sk::BatchStepDesc> dstep(1);
            dstep.upload_one(s);

            ready.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) {}

            const bool ok = sk::qsa_decode_attn_wide(
                dq.ptr, fix.layer_desc(), dstep.ptr, 1, nullptr, 0, nullptr, 64, qs,
                nullptr, dout.ptr, st, 1);
            CK(cudaStreamSynchronize(st));
            double ca = 0.0, cr = 0.0;
            if (ok && derr.download(1)[0] == sk::kBatchErrOk &&
                compare_f32(dout.download(), cpu_ref, 5e-4f, ca, cr)) {
                ok_count.fetch_add(1, std::memory_order_relaxed);
            }
            CK(cudaStreamDestroy(st));
            (void) ti;
        });
    }
    while (ready.load(std::memory_order_acquire) < kThreads) {}
    go.store(true, std::memory_order_release);
    for (auto& th : threads) th.join();
    REQ(ok_count.load() == kThreads);
    std::puts("[PASS] qsa_decode_attn_wide cold-cache concurrent 8-thread TC init");
}

void test_attn_padded_holes_graph_and_faults(bool is_int8, int page_size) {
    KvFixture fix;
    fix.init(32, 2052, page_size, is_int8, is_int8 ? 9001u : 9002u);

    fix.h_pt[2 * fix.pt_stride + 1] = sm::kUnmappedId;
    fix.h_pt[2 * fix.pt_stride + 2] = sm::page_id(sm::LocationTag::PinnedHost, 0u);
    fix.h_pt[2 * fix.pt_stride + 3] = sm::kPageLoading;
    for (int lp = 0; lp < fix.pt_stride; ++lp) {
        fix.h_pt[5 * fix.pt_stride + lp] = sm::kUnmappedId;
    }
    fix.d_pt.upload(fix.h_pt);

    const sk::QsaShapes qs = make_qsa_shapes(page_size);
    constexpr int kCap = 2051;
    constexpr int kBucket = 32;

    std::vector<float> h_q(kBucket * kNHead * kHeadDim);
    fill_random_f32(h_q, 9100u + (is_int8 ? 1u : 2u), -0.8f, 0.8f);
    DevBuf<float> d_q;
    d_q.upload(h_q);

    std::vector<uint32_t> h_epochs(32, 42u);
    DevBuf<uint32_t> d_epochs;
    d_epochs.upload(h_epochs);
    DevBuf<uint32_t> d_err(1);
    d_err.fill_byte(0);
    MappedU32 h_err;

    const uint64_t scr_floats = sk::qsa_decode_attn_wide_scratch_floats(kCap, qs, kBucket);
    DevBuf<float> d_scr(scr_floats);
    DevBuf<float> d_out(kBucket * kNHead * kHeadDim);
    DevBuf<int32_t> d_ids(kBucket * kCap);
    DevBuf<sk::BatchStepDesc> d_step(1);

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const bool cap_ok = sk::qsa_decode_attn_wide(
        d_q.ptr, fix.layer_desc(), d_step.ptr, kBucket,
        d_ids.ptr, kCap, nullptr, kCap, qs, d_scr.ptr, d_out.ptr, stream, 0);
    REQ(cap_ok);
    CK(cudaStreamEndCapture(stream, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    // Replay 3 times with changing active counts (32 -> 9 -> 17) and legal gaps (ZERO recapture!).
    const int active_counts[3] = {32, 9, 17};
    for (int rep = 0; rep < 3; ++rep) {
        const int n_act = active_counts[rep];
        sk::BatchStepDesc step{};
        step.t_bucket = kBucket;
        step.num_runs = n_act;
        step.num_rows = n_act;
        step.dev_err = d_err.ptr;
        step.host_err = h_err.dev;
        step.slot_epochs_dev = d_epochs.ptr;

        std::vector<int32_t> h_ids(kBucket * kCap, 0);
        for (int m = 0; m < kBucket; ++m) step.rows[m] = {-1, -777, -777, 0u};
        for (int i = 0; i < n_act; ++i) {
            // In rep == 1 (9 active), place active rows at even indices (legal gaps between runs!).
            const int row_m = (rep == 1) ? (i * 2) : i;
            int sl = (i + rep * 7) % 32;
            if (rep == 1 && i == 0) sl = 2;  // unmapped/host/loading holes
            if (rep == 1 && i == 1) sl = 5;  // all-unmapped slot
            const int n_ids = (rep == 1 && i == 2) ? 0 : (64 + ((i * 173 + rep * 97) % (kCap - 64)));
            for (int c = 0; c < n_ids; ++c) h_ids[static_cast<size_t>(row_m) * kCap + c] = c;
            step.runs[i].first_row = row_m;
            step.runs[i].row_count = 1;
            step.runs[i].slot_id = sl;
            step.runs[i].epoch = 42u;
            step.runs[i].keep = 1;
            step.runs[i].self_commit_flag = sk::kRunFlagValid | sk::kRunFlagSelfCommit;
            step.rows[row_m] = {i, std::max(0, n_ids - 1), n_ids, 1u};
        }

        d_ids.upload(h_ids);
        d_step.upload_one(step);
        d_err.fill_byte(0);
        h_err.reset();
        d_out.fill_byte(0xFF);

        CK(cudaGraphLaunch(exec, stream));
        CK(cudaStreamSynchronize(stream));
        REQ(d_err.download(1)[0] == sk::kBatchErrOk);
        REQ(h_err.load() == sk::kBatchErrOk);

        const auto h_out = d_out.download();
        for (int m = 0; m < kBucket; ++m) {
            if (step.rows[m].valid_mask != 0u) continue;
            for (int i = 0; i < kNHead * kHeadDim; ++i) {
                const float v = h_out[static_cast<size_t>(m) * kNHead * kHeadDim + i];
                REQ(std::isfinite(v) && v == 0.0f);
            }
        }
        std::vector<float> cpu_row(kNHead * kHeadDim);
        for (int idx : {0, 1, 2, n_act - 1}) {
            if (idx >= n_act) continue;
            const int row_m = step.runs[idx].first_row;
            const int sl = step.runs[idx].slot_id;
            const int n_ids = step.rows[row_m].causal_len;
            fix.cpu_attn_row(h_q.data() + static_cast<size_t>(row_m) * kNHead * kHeadDim,
                             sl, h_ids.data() + static_cast<size_t>(row_m) * kCap, n_ids, cpu_row.data());
            std::vector<float> got_row(
                h_out.begin() + static_cast<ptrdiff_t>(row_m) * kNHead * kHeadDim,
                h_out.begin() + static_cast<ptrdiff_t>(row_m + 1) * kNHead * kHeadDim);
            double ca = 0.0, cr = 0.0;
            REQ(compare_f32(got_row, cpu_row, 5e-4f, ca, cr));
        }
    }

    // Graph fault injection: BOTH attn AND scratch MUST remain 100% untouched!
    sk::BatchStepDesc base_step{};
    base_step.t_bucket = kBucket;
    base_step.num_runs = 4;
    base_step.num_rows = 4;
    base_step.dev_err = d_err.ptr;
    base_step.host_err = h_err.dev;
    base_step.slot_epochs_dev = d_epochs.ptr;
    for (int m = 0; m < 4; ++m) {
        base_step.runs[m] = {m, 1, m, 42u, 1, sk::kRunFlagValid | sk::kRunFlagSelfCommit, nullptr};
        base_step.rows[m] = {m, 63, 64, 1u};
    }

    auto run_graph_fault = [&](const sk::BatchStepDesc& bad_s, uint32_t expect_err) {
        d_out.fill_byte(0xA5);
        d_scr.fill_byte(0x5A);
        d_err.fill_byte(0);
        h_err.reset();
        d_step.upload_one(bad_s);
        CK(cudaGraphLaunch(exec, stream));
        CK(cudaStreamSynchronize(stream));
        REQ(d_err.download(1)[0] == expect_err);
        REQ(h_err.load() == expect_err);
        REQ(d_out.all_bytes_equal(0xA5));
        REQ(d_scr.all_bytes_equal(0x5A));
    };

    { auto s = base_step; s.runs[3].slot_id = 32; run_graph_fault(s, sk::kBatchErrBounds); }
    { auto s = base_step; s.rows[2].run_idx = 4; run_graph_fault(s, sk::kBatchErrBounds); }
    { auto s = base_step; s.rows[1].causal_len = kCap + 1; run_graph_fault(s, sk::kBatchErrBounds); }
    { auto s = base_step; s.runs[0].epoch = 99u; run_graph_fault(s, sk::kBatchErrEpoch); }
    { auto s = base_step; s.runs[3].slot_id = 0; run_graph_fault(s, sk::kBatchErrInvalidArg); }
    // Disjoint ownership mask: hole in run and overlapping runs!
    {
        auto hole = base_step;
        hole.num_runs = 1; hole.num_rows = 1;
        hole.runs[0] = {0, 2, 0, 42u, 2, sk::kRunFlagValid, nullptr};
        hole.rows[0] = {0, 63, 64, 1u};
        hole.rows[1] = {-1, 0, 0, 0u};
        hole.rows[2] = {-1, 0, 0, 0u};
        hole.rows[3] = {-1, 0, 0, 0u};
        run_graph_fault(hole, sk::kBatchErrBounds);

        auto ov = hole;
        ov.num_runs = 2; ov.num_rows = 2;
        ov.runs[1] = {1, 2, 1, 42u, 2, sk::kRunFlagValid, nullptr};
        ov.rows[1] = {1, 63, 64, 1u};
        run_graph_fault(ov, sk::kBatchErrInvalidArg);
    }
    // Sticky dev_err blocks valid replay completely.
    {
        d_out.fill_byte(0xA5);
        d_scr.fill_byte(0x5A);
        const uint32_t preset = sk::kBatchErrNotResident;
        d_err.upload_one(preset);
        d_step.upload_one(base_step);
        CK(cudaGraphLaunch(exec, stream));
        CK(cudaStreamSynchronize(stream));
        REQ(d_err.download(1)[0] == preset);
        REQ(d_out.all_bytes_equal(0xA5));
        REQ(d_scr.all_bytes_equal(0x5A));
    }

    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    CK(cudaStreamDestroy(stream));
}

void run_attn_suite() {
    const sk::QsaShapes qs_geo = make_qsa_shapes(4);
    REQ(sk::qsa_decode_attn_wide_splits(2051, 32) == 3);
    const uint64_t bytes_t32 = sk::qsa_decode_attn_wide_scratch_floats(2051, qs_geo, 32) * sizeof(float);
    const uint64_t expected_t32_bytes =
        32ull * 3ull * static_cast<uint64_t>(qs_geo.n_head) *
        static_cast<uint64_t>(qs_geo.head_dim + 2) * sizeof(float);
    REQ(bytes_t32 == expected_t32_bytes);
    if (qs_geo.n_head == 16 && qs_geo.head_dim == 256) {
        REQ(bytes_t32 == 1585152ull);
        REQ(bytes_t32 <= static_cast<uint64_t>(1.52 * 1024.0 * 1024.0));
    }
    REQ(sk::qsa_decode_attn_wide_splits(64, 32) == 1);
    REQ(sk::qsa_decode_attn_wide_scratch_floats(64, qs_geo, 32) == 0ull);
    REQ(sk::qsa_decode_attn_wide_splits(INT64_MAX, 1) == 0);
    REQ(sk::qsa_decode_attn_wide_splits(1, INT_MAX) == 0);

    test_attn_preflight_causal_mode_and_simt();

    for (bool is_int8 : {true, false}) {
        for (int page_size : {4, 16}) {
            KvFixture fix;
            fix.init(32, 8192, page_size, is_int8, static_cast<uint32_t>(3000 + page_size * 10 + (is_int8 ? 1 : 0)));

            const int ts[] = {1, 2, 4, 8, 9, 16, 17, 32};
            for (int T : ts) {
                verify_attn_case(fix, T, 256, 256, 0, true, true, T <= 8);
                verify_attn_case(fix, T, 2051, 2051, 0, true, false, T <= 4);
                if (T == 1 || T == 9 || T == 32) {
                    verify_attn_case(fix, T, 2051, 2051, 1, true, false, T == 1);
                }
                if (T == 4 || T == 17) {
                    // Explicit forced SIMT path on SM86 TC builds (both multi-split and single-pass).
                    verify_attn_case(fix, T, 256, 256, 0, true, false, true, sk::QsaAttnWideMode::kQsaSparse, true);
                    verify_attn_case(fix, T, 256, 256, 1, true, false, true, sk::QsaAttnWideMode::kQsaSparse, true);
                }
            }

            const int ls[] = {16, 64, 256, 2051, 2052, 8192};
            for (int L : ls) {
                const int cap_qsa = std::min(L, 2051);
                verify_attn_case(fix, 4, L, cap_qsa, 0, true, true, L <= 2052, sk::QsaAttnWideMode::kQsaSparse);
                verify_attn_case(fix, 32, L, cap_qsa, 0, true, false, false, sk::QsaAttnWideMode::kQsaSparse);
                if (L == 16 || L == 64 || L == 8192) {
                    verify_attn_case(fix, 8, L, L, 0, false, false, false, sk::QsaAttnWideMode::kDense);
                }
            }

            test_attn_padded_holes_graph_and_faults(is_int8, page_size);
        }
    }
    std::puts("[PASS] qsa_decode_attn_wide (T=1..32, L=16..8192, INT8/FP16, P=4/16, TC+SIMT, QSA+Dense, preflight, graph, faults)");
}

// ============================================================================
// Suite 3: Wide fixed-VA GDN conv/step/commit + snapshot/rollback
// ============================================================================
sk::GdnPoolDesc make_gdn_pool(float* base, int max_slots, int n_layers,
                              int conv_channels = kGdnConvC) {
    const uint64_t s_floats = static_cast<uint64_t>(kGdnState) * kGdnHV * kGdnState;
    const uint64_t c_floats = static_cast<uint64_t>(conv_channels) * 3ull;
    sk::GdnPoolDesc p{};
    p.base = base;
    p.conv_offset_floats = s_floats;
    p.layer_stride_floats = s_floats + c_floats;
    p.n_gdn_layers = n_layers;
    p.slot_stride_floats = static_cast<uint64_t>(n_layers) * p.layer_stride_floats;
    p.max_slots = max_slots;
    p.conv_channels = conv_channels;
    p.h_k = kGdnHK;
    p.h_v = kGdnHV;
    p.flags = sk::kGdnPoolFlagFp32;
    p.total_floats = static_cast<uint64_t>(max_slots) * p.slot_stride_floats;
    return p;
}

void run_legacy_gdn_step(DevBuf<float>& d_ref_pool, uint64_t slot_floats, uint64_t layer_floats,
                         uint64_t s_floats, const std::vector<sk::GdnRunDesc>& h_runs,
                         const std::vector<int32_t>& h_keep_vals,
                         const DevBuf<float>& d_qkv, const DevBuf<float>& d_conv_w,
                         const DevBuf<float>& d_gate, const DevBuf<float>& d_beta,
                         const DevBuf<float>& d_z, const DevBuf<float>& d_gamma,
                         DevBuf<float>& d_ref_h, DevBuf<float>& d_ref_y,
                         DevBuf<uint8_t>* d_ref_xq,
                         int max_rows, int n_layers, int layer_offset, int conv_c = kGdnConvC) {
    const int n_runs = static_cast<int>(h_runs.size());
    const int value_dim = kGdnHV * kGdnState;
    const size_t q8_row_bytes = static_cast<size_t>(value_dim / 32) * 36u;
    DevBuf<int32_t> d_one(1);
    d_one.upload_one(1);
    DevBuf<int32_t> d_leg_keep;
    d_leg_keep.upload(h_keep_vals);

    for (int L = 0; L < n_layers; ++L) {
        const size_t qkv_off = static_cast<size_t>(L) * max_rows * conv_c;
        const size_t gb_off = static_cast<size_t>(L) * max_rows * kGdnHV;
        const size_t zy_off = static_cast<size_t>(L) * max_rows * value_dim;
        const size_t xq_off = static_cast<size_t>(L) * max_rows * q8_row_bytes;
        for (int i = 0; i < n_runs; ++i) {
            const auto& r = h_runs[i];
            if ((r.self_commit_flag & sk::kRunFlagValid) == 0u) continue;
            const bool sc = (r.self_commit_flag & sk::kRunFlagSelfCommit) != 0u;
            float* st_ptr = d_ref_pool.ptr + static_cast<size_t>(r.slot_id) * slot_floats +
                            static_cast<size_t>(layer_offset + L) * layer_floats;
            float* cv_ptr = st_ptr + s_floats;
            sk::gdn_conv_l2_multi(cv_ptr, d_qkv.ptr + qkv_off + static_cast<size_t>(r.first_row) * conv_c,
                                  d_conv_w.ptr, d_ref_h.ptr + qkv_off + static_cast<size_t>(r.first_row) * conv_c,
                                  conv_c, kGdnQKHeads, 1e-6f, r.row_count, nullptr, 0, sc);
            void* xq_run = d_ref_xq ? static_cast<void*>(d_ref_xq->ptr + xq_off +
                                                         static_cast<size_t>(r.first_row) * q8_row_bytes)
                                    : nullptr;
            sk::gdn_step_norm_multi(st_ptr, d_ref_h.ptr + qkv_off + static_cast<size_t>(r.first_row) * conv_c,
                                    conv_c, d_gate.ptr + gb_off + static_cast<size_t>(r.first_row) * kGdnHV,
                                    d_beta.ptr + gb_off + static_cast<size_t>(r.first_row) * kGdnHV,
                                    d_z.ptr + zy_off + static_cast<size_t>(r.first_row) * value_dim,
                                    d_gamma.ptr, 1e-6f,
                                    d_ref_y.ptr + zy_off + static_cast<size_t>(r.first_row) * value_dim,
                                    kGdnHK, kGdnHV, r.row_count, sc ? d_one.ptr : nullptr, nullptr, 0, xq_run);
        }
    }

    std::vector<int> replay_runs;
    for (int i = 0; i < n_runs; ++i) {
        const auto& r = h_runs[i];
        if ((r.self_commit_flag & sk::kRunFlagValid) != 0u &&
            (r.self_commit_flag & (sk::kRunFlagSelfCommit | sk::kRunFlagSkipReplay)) == 0u &&
            h_keep_vals[i] > 0) {
            replay_runs.push_back(i);
        }
    }
    for (size_t base = 0; base < replay_runs.size(); base += 8) {
        const size_t chunk = std::min<size_t>(8, replay_runs.size() - base);
        sk::GdnGroups gg{};
        gg.n = static_cast<int>(chunk);
        for (size_t k = 0; k < chunk; ++k) {
            const int ri = replay_runs[base + k];
            const auto& r = h_runs[ri];
            gg.state[k] = d_ref_pool.ptr + static_cast<size_t>(r.slot_id) * slot_floats +
                          static_cast<size_t>(layer_offset) * layer_floats;
            gg.keep[k] = d_leg_keep.ptr + ri;
            gg.first[k] = r.first_row;
            gg.ntok[k] = r.row_count;
        }
        sk::gdn_commit_slots(gg, static_cast<int64_t>(layer_floats), static_cast<int64_t>(s_floats),
                             d_qkv.ptr, d_ref_h.ptr, d_gate.ptr, d_beta.ptr,
                             conv_c, kGdnHK, kGdnHV, max_rows, n_layers, nullptr);
    }
    CK(cudaDeviceSynchronize());
}

void test_gdn_wide_mixed_parity(int n_runs, int n_layers, int total_layers,
                                int layer_offset, bool test_q8_out,
                                int conv_c = kGdnConvC,
                                bool leave_inactive_tail = true) {
    constexpr int kMaxSlots = 32;
    const uint64_t s_floats = static_cast<uint64_t>(kGdnState) * kGdnHV * kGdnState;
    const uint64_t c_floats = static_cast<uint64_t>(conv_c) * 3ull;
    const uint64_t layer_floats = s_floats + c_floats;
    const uint64_t slot_floats = static_cast<uint64_t>(total_layers) * layer_floats;
    const uint64_t total_pool_floats = static_cast<uint64_t>(kMaxSlots) * slot_floats;

    std::vector<sk::GdnRunDesc> h_runs(n_runs);
    std::vector<int32_t> h_keep_dev(n_runs, 0);
    std::vector<int32_t> h_keep_effective(n_runs, 0);
    int cur_row = 0;
    int active_count = 0;
    for (int i = 0; i < n_runs; ++i) {
        if (leave_inactive_tail && n_runs >= 8 && i == n_runs - 1) {
            h_runs[i] = {};
            h_runs[i].self_commit_flag = sk::kRunFlagNone;
            continue;
        }
        ++active_count;
        const int sl = (i * 5 + 3) % kMaxSlots;
        sk::GdnRunDesc r{};
        r.first_row = cur_row;
        r.slot_id = sl;
        r.epoch = 100u + static_cast<uint32_t>(sl);
        if ((i % 3) == 0) {
            r.row_count = 1;
            r.keep = 1;
            r.self_commit_flag = sk::kRunFlagValid | sk::kRunFlagSelfCommit;
            h_keep_effective[i] = 0;
        } else if ((i % 5) == 4) {
            r.row_count = 2;
            r.keep = 0;
            r.self_commit_flag = sk::kRunFlagValid | ((i & 1) ? sk::kRunFlagSkipReplay : 0u);
            h_keep_effective[i] = 0;
        } else {
            const int w = 2 + (i % 3);
            const int kp = 1 + (i % w);
            r.row_count = w;
            r.keep = kp;
            h_keep_dev[i] = kp;
            h_keep_effective[i] = kp;
            r.self_commit_flag = sk::kRunFlagValid | ((i & 1) ? sk::kRunFlagUseKeepPtr : 0u);
        }
        // Leave a 1-row legal gap between run 0 and run 1 when n_runs >= 4.
        cur_row += r.row_count + ((n_runs >= 4 && i == 0) ? 1 : 0);
        h_runs[i] = r;
    }
    const int expected_active = (leave_inactive_tail && n_runs >= 8) ? (n_runs - 1) : n_runs;
    REQ(active_count == expected_active);
    const int max_rows = std::max(1, cur_row);

    DevBuf<int32_t> d_keep_dev;
    d_keep_dev.upload(h_keep_dev);
    for (int i = 0; i < n_runs; ++i) {
        if ((h_runs[i].self_commit_flag & sk::kRunFlagUseKeepPtr) != 0u) {
            h_runs[i].keep_dev = d_keep_dev.ptr + i;
            h_runs[i].keep = 0;
        }
    }

    std::vector<float> h_init_pool(total_pool_floats);
    fill_random_f32(h_init_pool, static_cast<uint32_t>(4000 + n_runs * 13 + layer_offset * 7 + conv_c), -0.3f, 0.3f);
    DevBuf<float> d_wide_pool, d_ref_pool;
    d_wide_pool.upload(h_init_pool);
    d_ref_pool.upload(h_init_pool);
    const sk::GdnPoolDesc wide_pool = make_gdn_pool(d_wide_pool.ptr, kMaxSlots, total_layers, conv_c);

    std::vector<float> h_qkv(static_cast<size_t>(n_layers) * max_rows * conv_c);
    std::vector<float> h_gate(static_cast<size_t>(n_layers) * max_rows * kGdnHV);
    std::vector<float> h_beta(static_cast<size_t>(n_layers) * max_rows * kGdnHV);
    std::vector<float> h_z(static_cast<size_t>(n_layers) * max_rows * kGdnHV * kGdnState);
    std::vector<float> h_conv_w(static_cast<size_t>(conv_c) * 4);
    std::vector<float> h_gamma(kGdnState);
    fill_random_f32(h_qkv, 4100u + n_runs, -0.5f, 0.5f);
    fill_random_f32(h_gate, 4200u + n_runs, -1.5f, -0.05f);
    fill_random_f32(h_beta, 4300u + n_runs, 0.05f, 0.95f);
    fill_random_f32(h_z, 4400u + n_runs, -1.0f, 1.0f);
    fill_random_f32(h_conv_w, 4500u + n_runs, -0.4f, 0.4f);
    fill_random_f32(h_gamma, 4600u + n_runs, 0.5f, 1.5f);

    DevBuf<float> d_qkv, d_gate, d_beta, d_z, d_conv_w, d_gamma;
    d_qkv.upload(h_qkv); d_gate.upload(h_gate); d_beta.upload(h_beta);
    d_z.upload(h_z); d_conv_w.upload(h_conv_w); d_gamma.upload(h_gamma);

    const size_t value_dim = static_cast<size_t>(kGdnHV) * kGdnState;
    const size_t q8_row_bytes = (value_dim / 32u) * 36u;
    DevBuf<float> d_wide_h(static_cast<size_t>(n_layers) * max_rows * conv_c);
    DevBuf<float> d_ref_h(static_cast<size_t>(n_layers) * max_rows * conv_c);
    DevBuf<float> d_wide_y(static_cast<size_t>(n_layers) * max_rows * value_dim);
    DevBuf<float> d_ref_y(static_cast<size_t>(n_layers) * max_rows * value_dim);
    DevBuf<uint8_t> d_wide_xq(test_q8_out ? static_cast<size_t>(n_layers) * max_rows * q8_row_bytes : 1u);
    DevBuf<uint8_t> d_ref_xq(test_q8_out ? static_cast<size_t>(n_layers) * max_rows * q8_row_bytes : 1u);
    d_wide_h.fill_byte(0); d_ref_h.fill_byte(0);
    d_wide_y.fill_byte(0); d_ref_y.fill_byte(0);
    d_wide_xq.fill_byte(0); d_ref_xq.fill_byte(0);

    std::vector<uint32_t> h_epochs(kMaxSlots);
    for (int sl = 0; sl < kMaxSlots; ++sl) h_epochs[sl] = 100u + static_cast<uint32_t>(sl);
    DevBuf<uint32_t> d_epochs;
    d_epochs.upload(h_epochs);
    DevBuf<sk::GdnRunDesc> d_runs;
    d_runs.upload(h_runs);
    DevBuf<uint32_t> d_err(1);
    d_err.fill_byte(0);
    MappedU32 h_err;

    for (int L = 0; L < n_layers; ++L) {
        const size_t qkv_off = static_cast<size_t>(L) * max_rows * conv_c;
        const size_t gb_off = static_cast<size_t>(L) * max_rows * kGdnHV;
        const size_t zy_off = static_cast<size_t>(L) * max_rows * value_dim;
        const size_t xq_off = static_cast<size_t>(L) * max_rows * q8_row_bytes;
        REQ(sk::gdn_conv_l2_wide(wide_pool, layer_offset + L, d_runs.ptr, n_runs, max_rows,
                                 d_qkv.ptr + qkv_off, d_conv_w.ptr, d_wide_h.ptr + qkv_off,
                                 kGdnQKHeads, 1e-6f, nullptr, d_err.ptr, d_epochs.ptr, h_err.dev));
        REQ(sk::gdn_step_norm_wide(wide_pool, layer_offset + L, d_runs.ptr, n_runs, max_rows,
                                   d_wide_h.ptr + qkv_off, d_gate.ptr + gb_off, d_beta.ptr + gb_off,
                                   d_z.ptr + zy_off, d_gamma.ptr, 1e-6f, d_wide_y.ptr + zy_off,
                                   nullptr, d_err.ptr, d_epochs.ptr, h_err.dev,
                                   test_q8_out ? static_cast<void*>(d_wide_xq.ptr + xq_off) : nullptr));
    }

    REQ(sk::gdn_commit_slots_wide(wide_pool, d_runs.ptr, n_runs,
                                  d_qkv.ptr, d_wide_h.ptr, d_gate.ptr, d_beta.ptr,
                                  max_rows, n_layers, nullptr, d_err.ptr, layer_offset,
                                  d_epochs.ptr, h_err.dev));
    CK(cudaDeviceSynchronize());
    REQ(d_err.download(1)[0] == sk::kBatchErrOk);
    REQ(h_err.load() == sk::kBatchErrOk);

    run_legacy_gdn_step(d_ref_pool, slot_floats, layer_floats, s_floats, h_runs, h_keep_effective,
                        d_qkv, d_conv_w, d_gate, d_beta, d_z, d_gamma, d_ref_h, d_ref_y,
                        test_q8_out ? &d_ref_xq : nullptr, max_rows, n_layers, layer_offset, conv_c);

    const auto wh = d_wide_h.download(), rh = d_ref_h.download();
    const auto wy = d_wide_y.download(), ry = d_ref_y.download();
    const auto wp = d_wide_pool.download(), rp = d_ref_pool.download();
    REQ(std::memcmp(wh.data(), rh.data(), wh.size() * sizeof(float)) == 0);
    REQ(std::memcmp(wy.data(), ry.data(), wy.size() * sizeof(float)) == 0);
    REQ(std::memcmp(wp.data(), rp.data(), wp.size() * sizeof(float)) == 0);
    if (test_q8_out) {
        const auto wxq = d_wide_xq.download(), rxq = d_ref_xq.download();
        REQ(wxq == rxq);
    }
}

void test_gdn_wide_graph_rollback_and_faults() {
    constexpr int kMaxSlots = 32;
    constexpr int kMaxRuns = 32;
    constexpr int kLayers = 2;
    constexpr int kMaxRows = 64;
    const uint64_t s_floats = static_cast<uint64_t>(kGdnState) * kGdnHV * kGdnState;
    const uint64_t c_floats = static_cast<uint64_t>(kGdnConvC) * 3ull;
    const uint64_t layer_floats = s_floats + c_floats;
    const uint64_t slot_floats = static_cast<uint64_t>(kLayers) * layer_floats;
    const uint64_t total_floats = static_cast<uint64_t>(kMaxSlots) * slot_floats;

    std::vector<float> h_init_pool(total_floats);
    fill_random_f32(h_init_pool, 5050u, -0.25f, 0.25f);

    DevBuf<float> d_pool(total_floats);
    DevBuf<float> d_ref_pool(total_floats);
    const sk::GdnPoolDesc pool = make_gdn_pool(d_pool.ptr, kMaxSlots, kLayers);

    std::vector<float> h_qkv(static_cast<size_t>(kLayers) * kMaxRows * kGdnConvC);
    std::vector<float> h_gate(static_cast<size_t>(kLayers) * kMaxRows * kGdnHV);
    std::vector<float> h_beta(static_cast<size_t>(kLayers) * kMaxRows * kGdnHV);
    std::vector<float> h_z(static_cast<size_t>(kLayers) * kMaxRows * kGdnHV * kGdnState);
    std::vector<float> h_conv_w(kGdnConvC * 4);
    std::vector<float> h_gamma(kGdnState);
    fill_random_f32(h_qkv, 5100u, -0.4f, 0.4f);
    fill_random_f32(h_gate, 5200u, -1.0f, -0.1f);
    fill_random_f32(h_beta, 5300u, 0.1f, 0.9f);
    fill_random_f32(h_z, 5400u, -0.8f, 0.8f);
    fill_random_f32(h_conv_w, 5500u, -0.3f, 0.3f);
    fill_random_f32(h_gamma, 5600u, 0.8f, 1.2f);

    DevBuf<float> d_qkv, d_gate, d_beta, d_z, d_conv_w, d_gamma;
    d_qkv.upload(h_qkv); d_gate.upload(h_gate); d_beta.upload(h_beta);
    d_z.upload(h_z); d_conv_w.upload(h_conv_w); d_gamma.upload(h_gamma);
    DevBuf<float> d_h(static_cast<size_t>(kLayers) * kMaxRows * kGdnConvC);
    DevBuf<float> d_ref_h(static_cast<size_t>(kLayers) * kMaxRows * kGdnConvC);
    DevBuf<float> d_y(static_cast<size_t>(kLayers) * kMaxRows * kGdnHV * kGdnState);
    DevBuf<float> d_ref_y(static_cast<size_t>(kLayers) * kMaxRows * kGdnHV * kGdnState);
    DevBuf<sk::GdnRunDesc> d_runs(kMaxRuns);
    DevBuf<int32_t> d_keep_dev(kMaxRuns);
    std::vector<uint32_t> h_epochs(kMaxSlots, 11u);
    DevBuf<uint32_t> d_epochs;
    d_epochs.upload(h_epochs);
    DevBuf<uint32_t> d_err(1);
    MappedU32 h_err;

    // Snapshot scratch for graph-capturable rollback of Pass-1 self-commits on late Pass-2 faults.
    const uint64_t snap_floats = sk::gdn_self_commit_snapshot_floats(pool, kMaxRuns, kLayers);
    REQ(snap_floats == static_cast<uint64_t>(kMaxRuns) * kLayers * layer_floats);
    DevBuf<float> d_snap(snap_floats);
    DevBuf<uint32_t> d_snap_armed(1);

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    REQ(sk::gdn_snapshot_self_commit_wide(pool, d_runs.ptr, kMaxRuns, kMaxRows, kLayers,
                                          d_snap.ptr, kMaxRuns, d_snap_armed.ptr, stream,
                                          d_err.ptr, 0, d_epochs.ptr, h_err.dev));
    for (int L = 0; L < kLayers; ++L) {
        const size_t qkv_off = static_cast<size_t>(L) * kMaxRows * kGdnConvC;
        const size_t gb_off = static_cast<size_t>(L) * kMaxRows * kGdnHV;
        const size_t zy_off = static_cast<size_t>(L) * kMaxRows * kGdnHV * kGdnState;
        REQ(sk::gdn_conv_l2_wide(pool, L, d_runs.ptr, kMaxRuns, kMaxRows,
                                 d_qkv.ptr + qkv_off, d_conv_w.ptr, d_h.ptr + qkv_off,
                                 kGdnQKHeads, 1e-6f, stream, d_err.ptr, d_epochs.ptr, h_err.dev));
        REQ(sk::gdn_step_norm_wide(pool, L, d_runs.ptr, kMaxRuns, kMaxRows,
                                   d_h.ptr + qkv_off, d_gate.ptr + gb_off, d_beta.ptr + gb_off,
                                   d_z.ptr + zy_off, d_gamma.ptr, 1e-6f, d_y.ptr + zy_off,
                                   stream, d_err.ptr, d_epochs.ptr, h_err.dev, nullptr));
    }
    REQ(sk::gdn_commit_slots_wide(pool, d_runs.ptr, kMaxRuns, d_qkv.ptr, d_h.ptr,
                                  d_gate.ptr, d_beta.ptr, kMaxRows, kLayers, stream, d_err.ptr, 0,
                                  d_epochs.ptr, h_err.dev));
    REQ(sk::gdn_rollback_self_commit_wide(pool, d_runs.ptr, kMaxRuns, kLayers,
                                          d_snap.ptr, kMaxRuns, d_snap_armed.ptr, stream,
                                          d_err.ptr, 0));
    CK(cudaStreamEndCapture(stream, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    // 1. Consecutive Graph Slot-Swap Oracle:
    //    Advance an independent legacy reference across Replay 1 AND Replay 2,
    //    comparing ALL slots (changed slots 4 & 9 AND untouched slot 7), S, history, h, and y bytewise!
    std::vector<sk::GdnRunDesc> runs1(kMaxRuns), runs2(kMaxRuns);
    runs1[0] = {0, 1, 4, 11u, 1, sk::kRunFlagValid | sk::kRunFlagSelfCommit, nullptr};
    runs1[1] = {1, 3, 9, 11u, 2, sk::kRunFlagValid, nullptr};
    runs2[0] = {0, 1, 9, 11u, 1, sk::kRunFlagValid | sk::kRunFlagSelfCommit, nullptr};
    runs2[1] = {1, 3, 4, 11u, 2, sk::kRunFlagValid, nullptr};

    d_pool.upload(h_init_pool);
    d_ref_pool.upload(h_init_pool);
    d_h.fill_byte(0); d_ref_h.fill_byte(0);
    d_y.fill_byte(0); d_ref_y.fill_byte(0);
    d_err.fill_byte(0);
    h_err.reset();

    // Replay 1.
    d_runs.upload(runs1);
    CK(cudaGraphLaunch(exec, stream));
    CK(cudaStreamSynchronize(stream));
    REQ(d_err.download(1)[0] == sk::kBatchErrOk);
    {
        std::vector<int32_t> k1(kMaxRuns, 0);
        k1[1] = 2;
        run_legacy_gdn_step(d_ref_pool, slot_floats, layer_floats, s_floats, runs1, k1,
                            d_qkv, d_conv_w, d_gate, d_beta, d_z, d_gamma, d_ref_h, d_ref_y,
                            nullptr, kMaxRows, kLayers, 0);
        const auto wp = d_pool.download(), rp = d_ref_pool.download();
        const auto wh = d_h.download(), rh = d_ref_h.download();
        const auto wy = d_y.download(), ry = d_ref_y.download();
        REQ(std::memcmp(wp.data(), rp.data(), wp.size() * sizeof(float)) == 0);
        REQ(std::memcmp(wh.data(), rh.data(), wh.size() * sizeof(float)) == 0);
        REQ(std::memcmp(wy.data(), ry.data(), wy.size() * sizeof(float)) == 0);
        // Confirm slots 4 & 9 actually changed while untouched slot 7 stayed bit-identical to initial state!
        REQ(std::memcmp(wp.data() + 4ull * slot_floats, h_init_pool.data() + 4ull * slot_floats,
                        slot_floats * sizeof(float)) != 0);
        REQ(std::memcmp(wp.data() + 9ull * slot_floats, h_init_pool.data() + 9ull * slot_floats,
                        slot_floats * sizeof(float)) != 0);
        REQ(std::memcmp(wp.data() + 7ull * slot_floats, h_init_pool.data() + 7ull * slot_floats,
                        slot_floats * sizeof(float)) == 0);
    }

    // Replay 2 (swapped slot 4 <-> slot 9 roles inside the SAME captured graph!).
    d_runs.upload(runs2);
    CK(cudaGraphLaunch(exec, stream));
    CK(cudaStreamSynchronize(stream));
    REQ(d_err.download(1)[0] == sk::kBatchErrOk);
    {
        std::vector<int32_t> k2(kMaxRuns, 0);
        k2[1] = 2;
        run_legacy_gdn_step(d_ref_pool, slot_floats, layer_floats, s_floats, runs2, k2,
                            d_qkv, d_conv_w, d_gate, d_beta, d_z, d_gamma, d_ref_h, d_ref_y,
                            nullptr, kMaxRows, kLayers, 0);
        const auto wp = d_pool.download(), rp = d_ref_pool.download();
        const auto wh = d_h.download(), rh = d_ref_h.download();
        const auto wy = d_y.download(), ry = d_ref_y.download();
        REQ(std::memcmp(wp.data(), rp.data(), wp.size() * sizeof(float)) == 0);
        REQ(std::memcmp(wh.data(), rh.data(), wh.size() * sizeof(float)) == 0);
        REQ(std::memcmp(wy.data(), ry.data(), wy.size() * sizeof(float)) == 0);
        REQ(std::memcmp(wp.data() + 7ull * slot_floats, h_init_pool.data() + 7ull * slot_floats,
                        slot_floats * sizeof(float)) == 0);
    }

    // 2. Captured full-graph LATE keep_dev fault -> conditional rollback -> reset & retry
    //    compared bytewise against a single clean reference step across ALL slots & layers!
    {
        d_pool.upload(h_init_pool);
        d_ref_pool.upload(h_init_pool);
        d_h.fill_byte(0); d_ref_h.fill_byte(0);
        d_y.fill_byte(0); d_ref_y.fill_byte(0);

        auto runs_late = runs1;
        runs_late[1].self_commit_flag = sk::kRunFlagValid | sk::kRunFlagUseKeepPtr;
        runs_late[1].keep = 0;
        runs_late[1].keep_dev = d_keep_dev.ptr + 1;
        d_runs.upload(runs_late);

        // First launch: inject late invalid keep_dev = 5 (> row_count = 3).
        // Pass 1 mutates slot 4, Pass 2 detects keep_dev=5 and sets kBatchErrBounds,
        // conditional rollback restores slot 4 across all layers to exact initial image!
        int32_t bad_k = 5;
        CK(cudaMemcpy(d_keep_dev.ptr + 1, &bad_k, sizeof(int32_t), cudaMemcpyHostToDevice));
        d_err.fill_byte(0);
        h_err.reset();
        CK(cudaGraphLaunch(exec, stream));
        CK(cudaStreamSynchronize(stream));
        REQ(d_err.download(1)[0] == sk::kBatchErrBounds);
        REQ(h_err.load() == sk::kBatchErrBounds);
        {
            const auto after_rollback = d_pool.download();
            REQ(std::memcmp(after_rollback.data(), h_init_pool.data(),
                            total_floats * sizeof(float)) == 0);
        }

        // Second launch (retry): reset dev_err = 0, fix keep_dev = 2, replay SAME graph!
        int32_t good_k = 2;
        CK(cudaMemcpy(d_keep_dev.ptr + 1, &good_k, sizeof(int32_t), cudaMemcpyHostToDevice));
        d_err.fill_byte(0);
        h_err.reset();
        d_h.fill_byte(0);
        d_y.fill_byte(0);
        CK(cudaGraphLaunch(exec, stream));
        CK(cudaStreamSynchronize(stream));
        REQ(d_err.download(1)[0] == sk::kBatchErrOk);
        REQ(h_err.load() == sk::kBatchErrOk);

        // Single clean reference step from h_init_pool.
        std::vector<int32_t> kref(kMaxRuns, 0);
        kref[1] = 2;
        run_legacy_gdn_step(d_ref_pool, slot_floats, layer_floats, s_floats, runs_late, kref,
                            d_qkv, d_conv_w, d_gate, d_beta, d_z, d_gamma, d_ref_h, d_ref_y,
                            nullptr, kMaxRows, kLayers, 0);
        const auto wp = d_pool.download(), rp = d_ref_pool.download();
        const auto wh = d_h.download(), rh = d_ref_h.download();
        const auto wy = d_y.download(), ry = d_ref_y.download();
        REQ(std::memcmp(wp.data(), rp.data(), wp.size() * sizeof(float)) == 0);
        REQ(std::memcmp(wh.data(), rh.data(), wh.size() * sizeof(float)) == 0);
        REQ(std::memcmp(wy.data(), ry.data(), wy.size() * sizeof(float)) == 0);
    }

    // 3. Standalone commit skip test (self-commit, skip_replay, keep=0, inactive -> zero mutations).
    {
        d_pool.fill_byte(0x5A);
        d_err.fill_byte(0);
        h_err.reset();
        std::vector<sk::GdnRunDesc> skip_runs(kMaxRuns);
        skip_runs[0] = {0, 1, 0, 11u, 1, sk::kRunFlagValid | sk::kRunFlagSelfCommit, nullptr};
        skip_runs[1] = {1, 3, 1, 11u, 3, sk::kRunFlagValid | sk::kRunFlagSkipReplay, nullptr};
        skip_runs[2] = {4, 3, 2, 11u, 0, sk::kRunFlagValid, nullptr};
        skip_runs[3] = {7, 2, 3, 11u, 2, sk::kRunFlagNone, nullptr};
        d_runs.upload(skip_runs);
        REQ(sk::gdn_commit_slots_wide(pool, d_runs.ptr, kMaxRuns, d_qkv.ptr, d_h.ptr,
                                      d_gate.ptr, d_beta.ptr, kMaxRows, kLayers, stream, d_err.ptr,
                                      0, d_epochs.ptr, h_err.dev));
        CK(cudaStreamSynchronize(stream));
        REQ(d_err.download(1)[0] == sk::kBatchErrOk);
        REQ(d_pool.all_bytes_equal(0x5A));
    }

    // 4. Graph fault injection: check pool, h (hidden buffer!), AND y all stay 100% untouched!
    auto run_gdn_fault = [&](const std::vector<sk::GdnRunDesc>& bad_runs, uint32_t expect_err) {
        d_pool.fill_byte(0x5A);
        d_h.fill_byte(0x3C);
        d_y.fill_byte(0xA5);
        d_err.fill_byte(0);
        h_err.reset();
        d_runs.upload(bad_runs);
        CK(cudaGraphLaunch(exec, stream));
        CK(cudaStreamSynchronize(stream));
        REQ(d_err.download(1)[0] == expect_err);
        REQ(h_err.load() == expect_err);
        REQ(d_pool.all_bytes_equal(0x5A));
        REQ(d_h.all_bytes_equal(0x3C));
        REQ(d_y.all_bytes_equal(0xA5));
    };

    // Known-invalid inline keep=4 on drafting slot 9 rejected BEFORE Pass 1 (anchor slot 4 untouched!).
    { auto r = runs1; r[1].keep = 4; run_gdn_fault(r, sk::kBatchErrBounds); }
    // Self-commit anchor with inline keep=0 rejected BEFORE Pass 1!
    { auto r = runs1; r[0].keep = 0; run_gdn_fault(r, sk::kBatchErrInvalidArg); }
    // Missing keep_dev pointer rejected BEFORE Pass 1!
    { auto r = runs1; r[1].self_commit_flag |= sk::kRunFlagUseKeepPtr; r[1].keep_dev = nullptr; run_gdn_fault(r, sk::kBatchErrNullPtr); }
    // Overlapping runs ([0,2) and [1,2) on distinct slots) rejected in forward AND standalone replay!
    {
        auto ov = runs1;
        ov[0] = {0, 2, 4, 11u, 1, sk::kRunFlagValid, nullptr};
        ov[1] = {1, 2, 9, 11u, 1, sk::kRunFlagValid, nullptr};
        run_gdn_fault(ov, sk::kBatchErrInvalidArg);

        // Standalone commit also rejects overlapping runs consistently.
        d_pool.fill_byte(0x5A);
        d_err.fill_byte(0);
        h_err.reset();
        d_runs.upload(ov);
        REQ(sk::gdn_commit_slots_wide(pool, d_runs.ptr, kMaxRuns, d_qkv.ptr, d_h.ptr,
                                      d_gate.ptr, d_beta.ptr, kMaxRows, kLayers, stream, d_err.ptr,
                                      0, d_epochs.ptr, h_err.dev));
        CK(cudaStreamSynchronize(stream));
        REQ(d_err.download(1)[0] == sk::kBatchErrInvalidArg);
        REQ(d_pool.all_bytes_equal(0x5A));
    }
    // Standard bounds / epoch / duplicate-slot faults.
    { auto r = runs1; r[1].slot_id = kMaxSlots; run_gdn_fault(r, sk::kBatchErrBounds); }
    { auto r = runs1; r[1].first_row = kMaxRows - 1; r[1].row_count = 3; run_gdn_fault(r, sk::kBatchErrBounds); }
    { auto r = runs1; r[1].self_commit_flag |= sk::kRunFlagSelfCommit; run_gdn_fault(r, sk::kBatchErrInvalidArg); }
    { auto r = runs1; r[1].slot_id = 4; run_gdn_fault(r, sk::kBatchErrInvalidArg); }
    { auto r = runs1; r[1].epoch = 777u; run_gdn_fault(r, sk::kBatchErrEpoch); }

    // 5. Mandatory dev_err fail-closed tests (null/null AND null/host-only with duplicate GDN slots!).
    {
        auto dup = runs1;
        dup[1].slot_id = 4;
        d_runs.upload(dup);
        for (uint32_t* herr : {static_cast<uint32_t*>(nullptr), h_err.dev}) {
            d_pool.fill_byte(0x5A);
            d_h.fill_byte(0x3C);
            d_y.fill_byte(0xA5);
            h_err.reset();
            REQ(!sk::gdn_conv_l2_wide(pool, 0, d_runs.ptr, kMaxRuns, kMaxRows,
                                      d_qkv.ptr, d_conv_w.ptr, d_h.ptr, kGdnQKHeads, 1e-6f,
                                      stream, nullptr, d_epochs.ptr, herr));
            REQ(!sk::gdn_step_norm_wide(pool, 0, d_runs.ptr, kMaxRuns, kMaxRows,
                                        d_h.ptr, d_gate.ptr, d_beta.ptr, d_z.ptr, d_gamma.ptr,
                                        1e-6f, d_y.ptr, stream, nullptr, d_epochs.ptr, herr, nullptr));
            REQ(!sk::gdn_commit_slots_wide(pool, d_runs.ptr, kMaxRuns, d_qkv.ptr, d_h.ptr,
                                           d_gate.ptr, d_beta.ptr, kMaxRows, kLayers, stream,
                                           nullptr, 0, d_epochs.ptr, herr));
            CK(cudaStreamSynchronize(stream));
            if (herr != nullptr) REQ(h_err.load() == sk::kBatchErrNullPtr);
            REQ(d_pool.all_bytes_equal(0x5A));
            REQ(d_h.all_bytes_equal(0x3C));
            REQ(d_y.all_bytes_equal(0xA5));
        }
    }

    // 6. Short 1-row allocation (conv_channels=128) & kGdnPoolFlagBf16 rejected for forward + commit!
    {
        DevBuf<float> d_short_h(128), d_short_qkv(128), d_short_w(128 * 4);
        d_short_h.fill_byte(0x3C);
        d_short_qkv.fill_byte(0);
        d_short_w.fill_byte(0);
        auto short_pool = pool;
        short_pool.conv_channels = 128;

        auto bf16_pool = pool;
        bf16_pool.flags = sk::kGdnPoolFlagBf16;

        d_runs.upload(runs1);
        for (const auto& bad_p : {short_pool, bf16_pool}) {
            d_pool.fill_byte(0x5A);
            d_short_h.fill_byte(0x3C);
            d_y.fill_byte(0xA5);

            d_err.fill_byte(0);
            REQ(!sk::gdn_conv_l2_wide(bad_p, 0, d_runs.ptr, kMaxRuns, 1,
                                      d_short_qkv.ptr, d_short_w.ptr, d_short_h.ptr,
                                      1, 1e-6f, stream, d_err.ptr, d_epochs.ptr, h_err.dev));
            CK(cudaStreamSynchronize(stream));
            REQ(d_err.download(1)[0] == sk::kBatchErrInvalidArg);
            REQ(d_pool.all_bytes_equal(0x5A) && d_short_h.all_bytes_equal(0x3C));

            d_err.fill_byte(0);
            REQ(!sk::gdn_step_norm_wide(bad_p, 0, d_runs.ptr, kMaxRuns, 1,
                                        d_short_h.ptr, d_gate.ptr, d_beta.ptr, d_z.ptr, d_gamma.ptr,
                                        1e-6f, d_y.ptr, stream, d_err.ptr, d_epochs.ptr, h_err.dev, nullptr));
            CK(cudaStreamSynchronize(stream));
            REQ(d_err.download(1)[0] == sk::kBatchErrInvalidArg);
            REQ(d_pool.all_bytes_equal(0x5A) && d_y.all_bytes_equal(0xA5));

            d_err.fill_byte(0);
            REQ(!sk::gdn_commit_slots_wide(bad_p, d_runs.ptr, kMaxRuns, d_short_qkv.ptr, d_short_h.ptr,
                                           d_gate.ptr, d_beta.ptr, 1, kLayers, stream, d_err.ptr,
                                           0, d_epochs.ptr, h_err.dev));
            CK(cudaStreamSynchronize(stream));
            REQ(d_err.download(1)[0] == sk::kBatchErrInvalidArg);
            REQ(d_pool.all_bytes_equal(0x5A));
        }
    }

    // 7. Pre-set sticky dev_err blocks valid graph replay without mutating pool, h, or y.
    {
        d_pool.fill_byte(0x5A);
        d_h.fill_byte(0x3C);
        d_y.fill_byte(0xA5);
        const uint32_t preset = sk::kBatchErrUnmapped;
        d_err.upload_one(preset);
        d_runs.upload(runs1);
        CK(cudaGraphLaunch(exec, stream));
        CK(cudaStreamSynchronize(stream));
        REQ(d_err.download(1)[0] == preset);
        REQ(d_pool.all_bytes_equal(0x5A));
        REQ(d_h.all_bytes_equal(0x3C));
        REQ(d_y.all_bytes_equal(0xA5));
    }

    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    CK(cudaStreamDestroy(stream));
}

void run_gdn_suite() {
    // Full run sweep (with inactive tail) plus explicit all-active 17-run and 32-run parity!
    const int runs_list[] = {1, 2, 4, 8, 9, 16, 17, 32};
    for (int n_runs : runs_list) {
        const int nl = (n_runs <= 8) ? 3 : 2;
        test_gdn_wide_mixed_parity(n_runs, nl, nl, 0, n_runs == 4 || n_runs == 17, kGdnConvC, true);
    }
    test_gdn_wide_mixed_parity(17, 2, 2, 0, true, kGdnConvC, false);
    test_gdn_wide_mixed_parity(32, 2, 2, 0, false, kGdnConvC, false);
    // Nonzero layer_offset (layers 2..3 inside a 5-layer pool, verifying layers 0, 1, 4 untouched!).
    test_gdn_wide_mixed_parity(6, 2, 5, 2, true);
    // Valid padded row stride control (conv_channels = kGdnConvC + 128 = 8320 for forward + commit!).
    test_gdn_wide_mixed_parity(4, 2, 2, 0, true, kGdnConvC + kGdnState);

    test_gdn_wide_graph_rollback_and_faults();
    std::puts("[PASS] gdn_wide (T=1..32 incl all-active 17/32, Q8_1, layer_offset, padded stride, rollback/retry, graph oracle, faults)");
}

// ============================================================================
// Suite 4 (--bench): RTX 3090 Kernel Microbenchmarks (Verified, Non-No-Op)
// ============================================================================
template <class Fn>
double measure_ms(Fn&& fn, int warmup, int iters, cudaStream_t stream) {
    for (int i = 0; i < warmup; ++i) fn();
    CK(cudaStreamSynchronize(stream));
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    CK(cudaEventRecord(ev0, stream));
    for (int i = 0; i < iters; ++i) fn();
    CK(cudaEventRecord(ev1, stream));
    CK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, ev0, ev1));
    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    return static_cast<double>(ms) / static_cast<double>(iters);
}

void run_benchmarks() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (SM %d.%d, %d SMs, L2 %.2f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));
    std::printf("Geometry: n_head=%d n_head_kv=%d HD=%d GDN_layers=%d QSA_layers=%d\n\n",
                kNHead, kNHeadKv, kHeadDim, kNGdnLayers, kNQsaLayers);

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    // 1. Wide Online Paged FlashDecoding vs Legacy 33-chunk (single-layer timed x kNQsaLayers estimate).
    std::printf("=== BENCH 1: qsa_decode_attn_wide vs legacy 33-chunk (1-layer timed x %d estimate) ===\n", kNQsaLayers);
    std::printf("fmt  | mode         |    L |  T | P | wide_ws_MiB | leg_ws_MiB | wide_est%dL_ms | leg_est%dL_ms | speedup | max_abs_err | max_rel_err\n",
                kNQsaLayers, kNQsaLayers);
    for (bool is_int8 : {true, false}) {
        KvFixture fix;
        fix.init(32, 8192, 4, is_int8, is_int8 ? 7001u : 7002u);
        const sk::QsaShapes qs = make_qsa_shapes(4);

        for (int L : {2051, 8192}) {
            const int cap = L;
            const sk::QsaAttnWideMode mode = (L <= 2051) ? sk::QsaAttnWideMode::kQsaSparse
                                                         : sk::QsaAttnWideMode::kDense;
            const char* mode_lbl = (L <= 2051) ? "QSA-selected" : "full-dense";
            for (int T : {1, 2, 4, 8, 16, 32}) {
                std::vector<float> h_q(static_cast<size_t>(T) * kNHead * kHeadDim);
                fill_random_f32(h_q, static_cast<uint32_t>(8000 + L + T), -0.8f, 0.8f);
                DevBuf<float> d_q;
                d_q.upload(h_q);

                std::vector<int32_t> h_ids(static_cast<size_t>(T) * cap);
                std::vector<int32_t> h_steps(static_cast<size_t>(T) * sk::kStepCount, 0);
                std::vector<sk::QsaAttnPools> h_leg_pools(T);
                sk::BatchStepDesc step{};
                step.t_bucket = T;
                step.num_runs = T;
                step.num_rows = T;
                DevBuf<uint32_t> d_err(1);
                d_err.fill_byte(0);
                step.dev_err = d_err.ptr;

                for (int m = 0; m < T; ++m) {
                    for (int c = 0; c < cap; ++c) h_ids[static_cast<size_t>(m) * cap + c] = c;
                    h_steps[static_cast<size_t>(m) * sk::kStepCount + sk::kStepPos] = L - 1;
                    h_steps[static_cast<size_t>(m) * sk::kStepCount + sk::kStepWidth] = cap;
                    h_leg_pools[m] = fix.legacy_pool_for_slot(m);
                    step.runs[m] = {m, 1, m, 0u, 1, sk::kRunFlagValid | sk::kRunFlagSelfCommit, nullptr};
                    step.rows[m] = {m, L - 1, cap, 1u};
                }

                DevBuf<int32_t> d_ids, d_steps;
                d_ids.upload(h_ids);
                d_steps.upload(h_steps);
                DevBuf<sk::QsaAttnPools> d_leg_pools;
                d_leg_pools.upload(h_leg_pools);
                DevBuf<sk::BatchStepDesc> d_step(1);
                d_step.upload_one(step);

                const int P = sk::qsa_decode_attn_wide_splits(cap, T);
                const uint64_t wide_scr_f = sk::qsa_decode_attn_wide_scratch_floats(cap, qs, T);
                const uint64_t leg_scr_f = sk::qsa_decode_attn_scratch_floats(cap, qs) * static_cast<uint64_t>(T);
                DevBuf<float> d_wide_scr(std::max<uint64_t>(1ull, wide_scr_f));
                DevBuf<float> d_leg_scr(leg_scr_f);
                DevBuf<float> d_wide_out(static_cast<size_t>(T) * kNHead * kHeadDim);
                DevBuf<float> d_leg_out(static_cast<size_t>(T) * kNHead * kHeadDim);
                d_wide_out.fill_byte(0xCD);
                d_leg_out.fill_byte(0xCD);

                const auto layer = fix.layer_desc();
                // Pre-check outside timed loop: launch ok, dev_err == 0, non-sentinel output.
                d_err.fill_byte(0);
                REQ(sk::qsa_decode_attn_wide(d_q.ptr, layer, d_step.ptr, T, d_ids.ptr, cap,
                                             d_steps.ptr, cap, qs, wide_scr_f ? d_wide_scr.ptr : nullptr,
                                             d_wide_out.ptr, stream, 0, mode));
                REQ(sk::qsa_decode_attn_slots_indirect(d_q.ptr, d_leg_pools.ptr, is_int8 ? 1 : 0, false,
                                                       d_ids.ptr, d_steps.ptr, cap, qs, d_leg_scr.ptr,
                                                       d_leg_out.ptr, T, stream));
                CK(cudaStreamSynchronize(stream));
                REQ(d_err.download(1)[0] == sk::kBatchErrOk);
                REQ(!d_wide_out.all_bytes_equal(0xCD));

                const int iters = (L == 2051) ? 40 : 20;
                const double wide_1l = measure_ms([&]() {
                    REQ(sk::qsa_decode_attn_wide(d_q.ptr, layer, d_step.ptr, T, d_ids.ptr, cap,
                                                 d_steps.ptr, cap, qs, wide_scr_f ? d_wide_scr.ptr : nullptr,
                                                 d_wide_out.ptr, stream, 0, mode));
                }, 8, iters, stream);
                REQ(d_err.download(1)[0] == sk::kBatchErrOk);

                const double leg_1l = measure_ms([&]() {
                    REQ(sk::qsa_decode_attn_slots_indirect(d_q.ptr, d_leg_pools.ptr, is_int8 ? 1 : 0, false,
                                                           d_ids.ptr, d_steps.ptr, cap, qs, d_leg_scr.ptr,
                                                           d_leg_out.ptr, T, stream));
                }, 8, iters, stream);

                double max_abs = 0.0, max_rel = 0.0;
                REQ(compare_f32(d_wide_out.download(), d_leg_out.download(), 5e-4f, max_abs, max_rel));
                const double wide_10l = wide_1l * kNQsaLayers;
                const double leg_10l = leg_1l * kNQsaLayers;
                std::printf("%-4s | %-12s | %4d | %2d | %2d | %11.4f | %10.4f | %14.4f | %13.4f | %6.2fx | %11.3e | %11.3e\n",
                            is_int8 ? "INT8" : "FP16", mode_lbl, L, T, P,
                            static_cast<double>(wide_scr_f * 4ull) / (1024.0 * 1024.0),
                            static_cast<double>(leg_scr_f * 4ull) / (1024.0 * 1024.0),
                            wide_10l, leg_10l, leg_10l / wide_10l, max_abs, max_rel);
            }
        }
    }

    // 2. Wide kv_append_q8_wide vs legacy 16-group loop (single-layer timed x kNQsaLayers estimate).
    std::printf("\n=== BENCH 2: kv_append_q8_wide vs legacy 16-group loop (1-layer timed x %d estimate) ===\n", kNQsaLayers);
    std::printf("  M | wide_est%dL_ms | leg_est%dL_ms | speedup\n", kNQsaLayers, kNQsaLayers);
    for (int M : {8, 16, 32, 256}) {
        const sk::QsaShapes qs = make_qsa_shapes(4);
        const int cur_stride = kNHeadKv * kHeadDim;
        const int groups = kHeadDim / sk::KV_Q8_GROUP;
        const int n_slots = std::min(M, 32);
        const int pt_stride = 256;
        const int phys_pages = n_slots * pt_stride;
        const size_t total_rows = static_cast<size_t>(phys_pages) * kNHeadKv * 4;

        std::vector<int32_t> h_pt(n_slots * pt_stride);
        for (int i = 0; i < n_slots * pt_stride; ++i) h_pt[i] = i;
        DevBuf<int32_t> d_pt;
        d_pt.upload(h_pt);
        DevBuf<int8_t> d_kq(total_rows * kHeadDim), d_vq(total_rows * kHeadDim);
        DevBuf<int8_t> ref_kq(total_rows * kHeadDim), ref_vq(total_rows * kHeadDim);
        DevBuf<uint16_t> d_ks(total_rows * groups), d_vs(total_rows * groups);
        DevBuf<uint16_t> ref_ks(total_rows * groups), ref_vs(total_rows * groups);
        std::vector<float> hk(static_cast<size_t>(M) * cur_stride), hv(static_cast<size_t>(M) * cur_stride);
        fill_random_f32(hk, 8500u + M, -2.0f, 2.0f);
        fill_random_f32(hv, 8600u + M, -2.0f, 2.0f);
        DevBuf<float> d_kcur, d_vcur;
        d_kcur.upload(hk); d_vcur.upload(hv);

        std::vector<int32_t> h_steps(static_cast<size_t>(M) * sk::kStepCount, 0);
        std::vector<sk::KvAppendDesc> h_descs(M);
        for (int m = 0; m < M; ++m) {
            const int sl = m % n_slots;
            const int pos = (m / n_slots) * 4 + (m & 3);
            h_steps[static_cast<size_t>(m) * sk::kStepCount + sk::kStepPos] = pos;
            h_descs[m].k_q = d_kq.ptr;
            h_descs[m].v_q = d_vq.ptr;
            h_descs[m].k_scale = d_ks.ptr;
            h_descs[m].v_scale = d_vs.ptr;
            h_descs[m].page_table = d_pt.ptr + static_cast<size_t>(sl) * pt_stride;
            h_descs[m].pos = pos;
            h_descs[m].cur_row = m;
            h_descs[m].page_table_len = pt_stride;
            h_descs[m].num_phys_pages = phys_pages;
            h_descs[m].flags = sk::kKvAppendFlagValid | sk::kKvAppendFlagRequireDevice;
        }
        DevBuf<int32_t> d_steps;
        d_steps.upload(h_steps);
        DevBuf<sk::KvAppendDesc> d_descs;
        d_descs.upload(h_descs);
        DevBuf<uint32_t> d_err(1);

        // Pre-validate non-no-op and bit-exact parity before timing.
        d_kq.fill_byte(0x5A); ref_kq.fill_byte(0x5A);
        d_vq.fill_byte(0x5A); ref_vq.fill_byte(0x5A);
        d_ks.fill_byte(0x5A); ref_ks.fill_byte(0x5A);
        d_vs.fill_byte(0x5A); ref_vs.fill_byte(0x5A);
        d_err.fill_byte(0);
        REQ(sk::kv_append_q8_wide(d_descs.ptr, M, d_kcur.ptr, d_vcur.ptr, cur_stride, M, qs, stream,
                                  d_err.ptr, nullptr));
        for (int base = 0; base < M; base += sk::kKvAppendMaxGroups) {
            const int chunk = std::min(sk::kKvAppendMaxGroups, M - base);
            sk::KvAppendQ8Groups grp{};
            grp.ng = chunk;
            for (int i = 0; i < chunk; ++i) {
                const int m = base + i;
                const int sl = m % n_slots;
                auto& g = grp.group[i];
                g.k_q = ref_kq.ptr; g.v_q = ref_vq.ptr;
                g.k_scale = ref_ks.ptr; g.v_scale = ref_vs.ptr;
                g.page_table = d_pt.ptr + static_cast<size_t>(sl) * pt_stride;
                g.first = i; g.ntok = 1;
            }
            sk::kv_append_q8_groups(grp, d_steps.ptr + static_cast<size_t>(base) * sk::kStepCount,
                                    sk::kStepCount, d_kcur.ptr + static_cast<size_t>(base) * cur_stride,
                                    d_vcur.ptr + static_cast<size_t>(base) * cur_stride,
                                    cur_stride, chunk, qs, stream);
        }
        CK(cudaStreamSynchronize(stream));
        REQ(d_err.download(1)[0] == sk::kBatchErrOk);
        REQ(!d_kq.all_bytes_equal(0x5A));
        REQ(d_kq.download() == ref_kq.download());
        REQ(d_vq.download() == ref_vq.download());

        const double wide_1l = measure_ms([&]() {
            REQ(sk::kv_append_q8_wide(d_descs.ptr, M, d_kcur.ptr, d_vcur.ptr, cur_stride, M, qs, stream,
                                      d_err.ptr, nullptr));
        }, 10, 100, stream);
        REQ(d_err.download(1)[0] == sk::kBatchErrOk);

        const double leg_1l = measure_ms([&]() {
            for (int base = 0; base < M; base += sk::kKvAppendMaxGroups) {
                const int chunk = std::min(sk::kKvAppendMaxGroups, M - base);
                sk::KvAppendQ8Groups grp{};
                grp.ng = chunk;
                for (int i = 0; i < chunk; ++i) {
                    const int m = base + i;
                    const int sl = m % n_slots;
                    auto& g = grp.group[i];
                    g.k_q = d_kq.ptr; g.v_q = d_vq.ptr;
                    g.k_scale = d_ks.ptr; g.v_scale = d_vs.ptr;
                    g.page_table = d_pt.ptr + static_cast<size_t>(sl) * pt_stride;
                    g.first = i; g.ntok = 1;
                }
                sk::kv_append_q8_groups(grp, d_steps.ptr + static_cast<size_t>(base) * sk::kStepCount,
                                        sk::kStepCount, d_kcur.ptr + static_cast<size_t>(base) * cur_stride,
                                        d_vcur.ptr + static_cast<size_t>(base) * cur_stride,
                                        cur_stride, chunk, qs, stream);
            }
        }, 10, 100, stream);
        std::printf("%3d | %14.4f | %13.4f | %6.2fx\n",
                    M, wide_1l * kNQsaLayers, leg_1l * kNQsaLayers, leg_1l / wide_1l);
    }

    // 3. Wide gdn_commit_slots_wide replay-only Pass 2 (all kNGdnLayers GDN layers measured directly).
    std::printf("\n=== BENCH 3: gdn_commit_slots_wide replay-only Pass 2 (all %d GDN layers, excl. Pass 1 forward) ===\n",
                kNGdnLayers);
    std::puts(" T | mix           | mixed_replay_ms | full_replay_ms | speedup");
    {
        constexpr int kMaxSlots = 32;
        const uint64_t s_floats = static_cast<uint64_t>(kGdnState) * kGdnHV * kGdnState;
        const uint64_t c_floats = static_cast<uint64_t>(kGdnConvC) * 3ull;
        const uint64_t layer_floats = s_floats + c_floats;
        const uint64_t slot_floats = static_cast<uint64_t>(kNGdnLayers) * layer_floats;
        const uint64_t total_floats = static_cast<uint64_t>(kMaxSlots) * slot_floats;
        DevBuf<float> d_pool(total_floats);
        const sk::GdnPoolDesc pool = make_gdn_pool(d_pool.ptr, kMaxSlots, kNGdnLayers);

        // Deterministic non-zero initial slot state + 2-slot reference buffer for bit-exact validation.
        std::vector<float> h_slot_init(slot_floats);
        fill_random_f32(h_slot_init, 8800u, -0.3f, 0.3f);
        DevBuf<float> d_slot_init;
        d_slot_init.upload(h_slot_init);
        DevBuf<float> d_ref_slots(2ull * slot_floats);
        auto reset_pool_slots = [&]() {
            for (int sl = 0; sl < kMaxSlots; ++sl) {
                CK(cudaMemcpyAsync(d_pool.ptr + static_cast<size_t>(sl) * slot_floats,
                                   d_slot_init.ptr, slot_floats * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
            }
            CK(cudaStreamSynchronize(stream));
        };

        constexpr int kMaxRows = 128;
        std::vector<float> h_qkv(static_cast<size_t>(kNGdnLayers) * kMaxRows * kGdnConvC);
        std::vector<float> h_h(static_cast<size_t>(kNGdnLayers) * kMaxRows * kGdnConvC);
        std::vector<float> h_gate(static_cast<size_t>(kNGdnLayers) * kMaxRows * kGdnHV);
        std::vector<float> h_beta(static_cast<size_t>(kNGdnLayers) * kMaxRows * kGdnHV);
        fill_random_f32(h_qkv, 8801u, -0.5f, 0.5f);
        fill_random_f32(h_h, 8802u, -0.4f, 0.4f);
        fill_random_f32(h_gate, 8803u, -1.2f, -0.05f);
        fill_random_f32(h_beta, 8804u, 0.05f, 0.95f);
        DevBuf<float> d_qkv, d_h, d_gate, d_beta;
        d_qkv.upload(h_qkv); d_h.upload(h_h); d_gate.upload(h_gate); d_beta.upload(h_beta);
        DevBuf<uint32_t> d_err(1);
        DevBuf<int32_t> d_ref_keep(2);

        auto verify_layer_matches = [&](const float* dev_slot_base, const float* ref_slot_base,
                                        int L, bool expect_changed_from_init) {
            std::vector<float> got(layer_floats), ref(layer_floats);
            CK(cudaMemcpy(got.data(), dev_slot_base + static_cast<size_t>(L) * layer_floats,
                          layer_floats * sizeof(float), cudaMemcpyDeviceToHost));
            if (ref_slot_base != nullptr) {
                CK(cudaMemcpy(ref.data(), ref_slot_base + static_cast<size_t>(L) * layer_floats,
                              layer_floats * sizeof(float), cudaMemcpyDeviceToHost));
            } else {
                std::memcpy(ref.data(), h_slot_init.data() + static_cast<size_t>(L) * layer_floats,
                            layer_floats * sizeof(float));
            }
            REQ(std::memcmp(got.data(), ref.data(), layer_floats * sizeof(float)) == 0);
            if (expect_changed_from_init) {
                const float* init_l = h_slot_init.data() + static_cast<size_t>(L) * layer_floats;
                REQ(std::memcmp(got.data(), init_l, s_floats * sizeof(float)) != 0);
                REQ(std::memcmp(got.data() + s_floats, init_l + s_floats, c_floats * sizeof(float)) != 0);
            }
        };

        for (int T : {8, 16, 32}) {
            for (int ar_pct : {50, 75}) {
                const int n_ar = (T * ar_pct) / 100;
                std::vector<sk::GdnRunDesc> mixed_runs(T), full_runs(T);
                int row = 0;
                for (int i = 0; i < T; ++i) {
                    const bool is_ar = (i < n_ar);
                    const int w = is_ar ? 1 : 4;
                    const int kp = is_ar ? 1 : 3;
                    mixed_runs[i] = {row, w, i, 0u, kp,
                                     sk::kRunFlagValid | (is_ar ? sk::kRunFlagSelfCommit : 0u), nullptr};
                    full_runs[i] = {row, w, i, 0u, kp, sk::kRunFlagValid, nullptr};
                    row += w;
                }
                DevBuf<sk::GdnRunDesc> d_mixed, d_full;
                d_mixed.upload(mixed_runs);
                d_full.upload(full_runs);

                // Compute independent legacy reference for representative AR slot (0) and w=4 slot (n_ar).
                CK(cudaMemcpy(d_ref_slots.ptr, d_slot_init.ptr, slot_floats * sizeof(float),
                              cudaMemcpyDeviceToDevice));
                CK(cudaMemcpy(d_ref_slots.ptr + slot_floats, d_slot_init.ptr, slot_floats * sizeof(float),
                              cudaMemcpyDeviceToDevice));
                const std::vector<int32_t> h_rk = {full_runs[0].keep, full_runs[n_ar].keep};
                d_ref_keep.upload(h_rk);
                sk::GdnGroups gg{};
                gg.n = 2;
                gg.state[0] = d_ref_slots.ptr;
                gg.keep[0] = d_ref_keep.ptr + 0;
                gg.first[0] = full_runs[0].first_row;
                gg.ntok[0] = full_runs[0].row_count;
                gg.state[1] = d_ref_slots.ptr + slot_floats;
                gg.keep[1] = d_ref_keep.ptr + 1;
                gg.first[1] = full_runs[n_ar].first_row;
                gg.ntok[1] = full_runs[n_ar].row_count;
                sk::gdn_commit_slots(gg, static_cast<int64_t>(layer_floats), static_cast<int64_t>(s_floats),
                                     d_qkv.ptr, d_h.ptr, d_gate.ptr, d_beta.ptr,
                                     kGdnConvC, kGdnHK, kGdnHV, row, kNGdnLayers, stream);
                CK(cudaStreamSynchronize(stream));

                // Validate mixed_runs: skipped AR slot 0 untouched, replayed slot n_ar matches legacy S + conv!
                reset_pool_slots();
                d_err.fill_byte(0);
                REQ(sk::gdn_commit_slots_wide(pool, d_mixed.ptr, T, d_qkv.ptr, d_h.ptr,
                                              d_gate.ptr, d_beta.ptr, row, kNGdnLayers, stream,
                                              d_err.ptr, 0, nullptr, nullptr));
                CK(cudaStreamSynchronize(stream));
                REQ(d_err.download(1)[0] == sk::kBatchErrOk);
                for (int L : {0, kNGdnLayers - 1}) {
                    verify_layer_matches(d_pool.ptr + 0ull * slot_floats, nullptr, L, false);
                    verify_layer_matches(d_pool.ptr + static_cast<size_t>(n_ar) * slot_floats,
                                         d_ref_slots.ptr + slot_floats, L, true);
                }

                const double ms_mixed = measure_ms([&]() {
                    REQ(sk::gdn_commit_slots_wide(pool, d_mixed.ptr, T, d_qkv.ptr, d_h.ptr,
                                                  d_gate.ptr, d_beta.ptr, row, kNGdnLayers, stream,
                                                  d_err.ptr, 0, nullptr, nullptr));
                }, 5, 25, stream);
                REQ(d_err.download(1)[0] == sk::kBatchErrOk);

                // Validate full_runs: BOTH replayed slot 0 (w=1) and slot n_ar (w=4) match legacy S + conv!
                reset_pool_slots();
                d_err.fill_byte(0);
                REQ(sk::gdn_commit_slots_wide(pool, d_full.ptr, T, d_qkv.ptr, d_h.ptr,
                                              d_gate.ptr, d_beta.ptr, row, kNGdnLayers, stream,
                                              d_err.ptr, 0, nullptr, nullptr));
                CK(cudaStreamSynchronize(stream));
                REQ(d_err.download(1)[0] == sk::kBatchErrOk);
                for (int L : {0, kNGdnLayers - 1}) {
                    verify_layer_matches(d_pool.ptr + 0ull * slot_floats,
                                         d_ref_slots.ptr, L, true);
                    verify_layer_matches(d_pool.ptr + static_cast<size_t>(n_ar) * slot_floats,
                                         d_ref_slots.ptr + slot_floats, L, true);
                }

                const double ms_full = measure_ms([&]() {
                    REQ(sk::gdn_commit_slots_wide(pool, d_full.ptr, T, d_qkv.ptr, d_h.ptr,
                                                  d_gate.ptr, d_beta.ptr, row, kNGdnLayers, stream,
                                                  d_err.ptr, 0, nullptr, nullptr));
                }, 5, 25, stream);
                REQ(d_err.download(1)[0] == sk::kBatchErrOk);

                char label[32];
                std::snprintf(label, sizeof(label), "%d%%_AR+%d%%_w4", ar_pct, 100 - ar_pct);
                std::printf("%2d | %-13s | %15.4f | %14.4f | %6.2fx\n",
                            T, label, ms_mixed, ms_full, ms_full / ms_mixed);
            }
        }
    }

    CK(cudaStreamDestroy(stream));
}

}  // namespace

int main(int argc, char** argv) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::puts("pcb_wide_kernels_test: no CUDA device, skipped");
        return 77;
    }
    bool bench_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench_mode = true;
    }
    if (bench_mode) {
        run_benchmarks();
        return 0;
    }

    test_attn_concurrent_cold_tc_init();
    run_kv_q8_suite();
    run_attn_suite();
    run_gdn_suite();
    std::puts("pcb_wide_kernels_test: ALL CHECKS PASSED");
    return 0;
}
