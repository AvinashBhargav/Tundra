// SPDX-License-Identifier: MIT
// Clean-room host unit and synthetic parity test for Agnes-3.1-Flash (agnes_moe).
//
// Modes:
//   1. No arguments (ctest): validates kAgnes31Flash geometry, Qwen4Adapter AgnesFlash
//      detection/TP sharding/MTP/Vision wiring, FROST3/FROST4 decode, and PLE n-gram
//      hash + dilated causal conv prefill vs step-by-step decode parity.
//   2. --parity-fixture <dir>: loads a converted mini Agnes GGUF + split PLE GGUF +
//      mmproj GGUF + optional FROST GGUF and verifies C++ forward math directly on the
//      GGUF tensors against Python reference outputs across HC, PLE (prefill & decode),
//      GDN with sigmoid output gate (prefill & decode), QSA + indexer (prefill & decode),
//      MoE, full logits, 1-layer MTP, and FROST3/FROST4 tiles.

#ifndef STRATA_GGUF_MAIN_DISABLED
#define STRATA_GGUF_MAIN_DISABLED
#endif

#include "qwen4_adapter.hpp"
#include "strata/artifact/dequant.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/kv_grow_rules.hpp"
#include "strata/core/layer_alias.hpp"
#include "strata/prefill/residual_dump.hpp"
#include "strata/quant/frost.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;

static int g_failures = 0;

void fail(const std::string& msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    ++g_failures;
}

void check(bool cond, const std::string& msg) {
    if (!cond) fail(msg);
}

// ---------------------------------------------------------------------------
// Low-level math helpers matching Tundra's runtime semantics on GGUF tensors
// ---------------------------------------------------------------------------
inline float silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float sigmoid_f(float x) {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline float softplus_f(float x) {
    if (x > 20.0f) return x;
    return std::log1p(std::exp(x));
}

// Dequantize any supported GGUF tensor into float32 [n_elements] in C row-major order.
std::vector<float> read_gguf_f32(const strata::GgufFile& f, const std::string& name) {
    const strata::TensorInfo* t = f.find(name);
    if (!t) throw std::runtime_error("missing GGUF tensor: " + name);
    const uint64_t total = t->elements();
    const uint8_t* raw = f.tensor_data(*t);
    std::vector<float> out(static_cast<size_t>(total), 0.0f);
    if (t->type == 0) {  // F32
        std::memcpy(out.data(), raw, static_cast<size_t>(total) * sizeof(float));
        return out;
    }
    if (t->type == 1) {  // F16
        for (size_t i = 0; i < static_cast<size_t>(total); ++i) {
            out[i] = strata::fp16_to_fp32(strata::read_u16(raw + 2 * i));
        }
        return out;
    }
    if (t->type == 30) {  // BF16
        for (size_t i = 0; i < static_cast<size_t>(total); ++i) {
            out[i] = strata::bf16_to_fp32(strata::read_u16(raw + 2 * i));
        }
        return out;
    }
    if (t->type == 8) {  // Q8_0
        const size_t nblk = static_cast<size_t>(total) / 32;
        for (size_t b = 0; b < nblk; ++b) {
            strata::dequantize_q8_0(raw + b * 34, out.data() + b * 32);
        }
        return out;
    }
    if (t->type == 2) {  // Q4_0
        const size_t nblk = static_cast<size_t>(total) / 32;
        for (size_t b = 0; b < nblk; ++b) {
            strata::dequantize_q4_0(raw + b * 18, out.data() + b * 32);
        }
        return out;
    }
    if (t->type == 20) {  // IQ4_NL
        const size_t nblk = static_cast<size_t>(total) / 32;
        for (size_t b = 0; b < nblk; ++b) {
            strata::dequantize_iq4_nl(raw + b * 18, out.data() + b * 32);
        }
        return out;
    }
    throw std::runtime_error("unsupported GGUF tensor type " + std::to_string(t->type) + " for " + name);
}

// Read a single row from a 2D [head_dim, n_rows] (GGUF ne0=head_dim, ne1=n_rows) PLE tensor.
void read_ple_row(const strata::GgufFile& ple_file, const strata::TensorInfo& t, uint64_t row, float* out) {
    const uint64_t hd = t.shape[0];
    const uint64_t n_rows = t.shape[1];
    if (row >= n_rows) {
        std::fill(out, out + hd, 0.0f);
        return;
    }
    const uint8_t* base = ple_file.tensor_data(t);
    if (t.type == 0) {
        std::memcpy(out, base + row * hd * 4, static_cast<size_t>(hd) * 4);
    } else if (t.type == 30) {
        const uint8_t* p = base + row * hd * 2;
        for (uint64_t i = 0; i < hd; ++i) out[i] = strata::bf16_to_fp32(strata::read_u16(p + 2 * i));
    } else if (t.type == 8) {
        const uint64_t nb = hd / 32;
        const uint8_t* p = base + row * nb * 34;
        for (uint64_t b = 0; b < nb; ++b) strata::dequantize_q8_0(p + b * 34, out + b * 32);
    } else if (t.type == 20) {
        const uint64_t nb = hd / 32;
        const uint8_t* p = base + row * nb * 18;
        for (uint64_t b = 0; b < nb; ++b) strata::dequantize_iq4_nl(p + b * 18, out + b * 32);
    } else {
        throw std::runtime_error("unsupported PLE table type: " + std::to_string(t.type));
    }
}

// Matrix-vector multiply: y[out_dim] = W[out_dim, in_dim] @ x[in_dim].
void matvec(const float* w, const float* x, float* y, int out_dim, int in_dim) {
    for (int r = 0; r < out_dim; ++r) {
        const float* wr = w + static_cast<size_t>(r) * in_dim;
        double acc = 0.0;
        for (int c = 0; c < in_dim; ++c) acc += static_cast<double>(wr[c]) * static_cast<double>(x[c]);
        y[r] = static_cast<float>(acc);
    }
}

// Grouped RMSNorm with pre-shifted GGUF weights (no +1.0 offset).
void rms_norm_grouped(const float* x, const float* w, float* y, int dim, int group_size, float eps) {
    const int n_groups = dim / group_size;
    for (int g = 0; g < n_groups; ++g) {
        const int off = g * group_size;
        double ss = 0.0;
        for (int i = 0; i < group_size; ++i) {
            const double v = x[off + i];
            ss += v * v;
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / group_size) + eps);
        for (int i = 0; i < group_size; ++i) {
            y[off + i] = x[off + i] * inv * w[off + i];
        }
    }
}

// Exact PLE 3-gram hash matching AgnesMoeTextNGramEmbedding & strata::kernels::ngram_rows.
void compute_ngram_rows(
    const std::vector<int32_t>& tokens,
    int ngram_size,
    int heads_per_ngram,
    int32_t eos_token_id,
    const std::vector<uint64_t>& mult,
    const std::vector<uint64_t>& vocab,
    const std::vector<uint64_t>& offset,
    std::vector<uint64_t>& out_rows) {
    const int n_heads = (ngram_size - 1) * heads_per_ngram;
    const size_t T = tokens.size();
    out_rows.assign(T * static_cast<size_t>(n_heads), 0);

    for (size_t t = 0; t < T; ++t) {
        std::vector<int64_t> win(static_cast<size_t>(ngram_size), static_cast<int64_t>(eos_token_id));
        win[0] = tokens[t];
        bool cut = false;
        for (int d = 1; d < ngram_size; ++d) {
            if (cut || t < static_cast<size_t>(d)) {
                win[static_cast<size_t>(d)] = eos_token_id;
            } else {
                const int32_t prev_tok = tokens[t - static_cast<size_t>(d)];
                if (prev_tok == eos_token_id) {
                    cut = true;
                    win[static_cast<size_t>(d)] = eos_token_id;
                } else {
                    win[static_cast<size_t>(d)] = prev_tok;
                }
            }
        }
        int head_idx = 0;
        for (int n = 2; n <= ngram_size; ++n) {
            uint64_t mixed = 0;
            for (int j = 0; j < n; ++j) {
                mixed ^= static_cast<uint64_t>(win[static_cast<size_t>(j)]) * mult[static_cast<size_t>(j)];
            }
            for (int h = 0; h < heads_per_ngram; ++h) {
                const size_t g_h = static_cast<size_t>(head_idx++);
                out_rows[t * static_cast<size_t>(n_heads) + g_h] = offset[g_h] + (mixed % vocab[g_h]);
            }
        }
    }
}

// Dilated causal depthwise conv1d + SiLU (prefill & cached step-by-step decode).
struct DilatedConvState {
    int channels = 0;
    int kernel = 4;
    int dilation = 3;
    int state_len = 9;
    std::vector<float> buf;  // [channels, state_len] oldest..newest

    void init(int c, int k, int d) {
        channels = c;
        kernel = k;
        dilation = d;
        state_len = (k - 1) * d;
        buf.assign(static_cast<size_t>(c) * static_cast<size_t>(state_len), 0.0f);
    }

    // Single-token decode step: x_t [channels], w [channels, kernel] -> y_t [channels].
    void step(const float* x_t, const float* w, float* y_t, bool apply_silu = true) {
        for (int ch = 0; ch < channels; ++ch) {
            float* s = buf.data() + static_cast<size_t>(ch) * state_len;
            const float* wc = w + static_cast<size_t>(ch) * kernel;
            double acc = 0.0;
            // Tap j=0..(kernel-2) reads from history at state_len - (kernel-1-j)*dilation
            for (int j = 0; j < kernel - 1; ++j) {
                const int idx = state_len - (kernel - 1 - j) * dilation;
                acc += static_cast<double>(wc[j]) * static_cast<double>(s[idx]);
            }
            acc += static_cast<double>(wc[kernel - 1]) * static_cast<double>(x_t[ch]);
            const float v = static_cast<float>(acc);
            y_t[ch] = apply_silu ? silu_f(v) : v;
            if (state_len > 0) {
                for (int i = 0; i < state_len - 1; ++i) s[i] = s[i + 1];
                s[state_len - 1] = x_t[ch];
            }
        }
    }
};

// Full-sequence dilated causal conv1d + SiLU (prefill).
void dilated_conv1d_prefill(
    const float* x,  // [T, C]
    const float* w,  // [C, K]
    float* y,        // [T, C]
    int T,
    int C,
    int K,
    int dilation,
    bool apply_silu = true) {
    for (int t = 0; t < T; ++t) {
        for (int ch = 0; ch < C; ++ch) {
            const float* wc = w + static_cast<size_t>(ch) * K;
            double acc = 0.0;
            for (int j = 0; j < K; ++j) {
                const int src_t = t - (K - 1 - j) * dilation;
                if (src_t >= 0) {
                    acc += static_cast<double>(wc[j]) * static_cast<double>(x[static_cast<size_t>(src_t) * C + ch]);
                }
            }
            const float v = static_cast<float>(acc);
            y[static_cast<size_t>(t) * C + ch] = apply_silu ? silu_f(v) : v;
        }
    }
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::numeric_limits<float>::infinity();
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (std::isnan(d)) return std::numeric_limits<float>::infinity();
        if (d > m) m = d;
    }
    return m;
}

std::vector<float> read_f32_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + p.string());
    const auto sz = f.tellg();
    f.seekg(0);
    std::vector<float> out(static_cast<size_t>(sz) / sizeof(float));
    f.read(reinterpret_cast<char*>(out.data()), sz);
    return out;
}

std::vector<int32_t> read_i32_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + p.string());
    const auto sz = f.tellg();
    f.seekg(0);
    std::vector<int32_t> out(static_cast<size_t>(sz) / sizeof(int32_t));
    f.read(reinterpret_cast<char*>(out.data()), sz);
    return out;
}

std::vector<uint64_t> read_u64_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + p.string());
    const auto sz = f.tellg();
    f.seekg(0);
    std::vector<uint64_t> out(static_cast<size_t>(sz) / sizeof(uint64_t));
    f.read(reinterpret_cast<char*>(out.data()), sz);
    return out;
}

// ---------------------------------------------------------------------------
// Built-in unit self-tests (zero external files needed)
// ---------------------------------------------------------------------------
void test_geometry_and_adapter() {
    using namespace strata::core;
    if (std::strcmp(kGeometryName, "agnes_31_flash") == 0) {
        constexpr const auto& g = kCompiledGeometry;
        check(g.n_embd == 2048, "agnes_31_flash n_embd == 2048");
        check(g.n_layers == 48, "agnes_31_flash n_layers == 48");
        check(g.n_head == 16 && g.n_head_kv == 2 && g.head_dim == 256, "agnes_31_flash attention dims");
        check(g.ssm_k_heads == 16 && g.ssm_v_heads == 32 && g.ssm_state_size == 128, "agnes_31_flash GDN dims");
        check(g.hc == 4 && g.hc_lr == 256 && g.hc_dim() == 8192, "agnes_31_flash HC dims");
        check(g.n_expert == 256 && g.n_expert_used == 8 && g.n_ff == 512 && g.n_ff_shexp == 512, "agnes_31_flash MoE dims");
        check(g.n_mtp_layers == 1 && g.n_vocab == 248320, "agnes_31_flash MTP/vocab");
        check(g.idx_block == 4 && g.idx_top_k == 2048 && g.idx_q_heads == 4 && g.idx_key_dim == 128, "agnes_31_flash QSA");
        check(g.n_gdn_layers() == 36 && g.n_qsa_layers() == 12, "agnes_31_flash 3:1 hybrid layout (36 GDN + 12 QSA)");
        check(tundra::frost::pair(tundra::frost::FROST3, tundra::frost::FROST4, g.n_embd, g.n_ff),
              "FROST3/FROST4 pair compatibility for Agnes 2048x512 experts");
    }

    // TP/EP shard plan for 48-layer Agnes (always verified regardless of compiled geometry)
    const auto plan0 = tundra::adapters::qwen4_tp_shard_plan(tundra::adapters::Qwen4Shape::AgnesFlash, 1, 2, 0, 0);
    const auto plan1 = tundra::adapters::qwen4_tp_shard_plan(tundra::adapters::Qwen4Shape::AgnesFlash, 1, 2, 0, 1);
    check(plan0.layers == 48 && plan0.experts == 256 && plan0.top_k == 8 && plan0.hidden == 2048,
          "AgnesFlash shard plan dims");
    check(plan0.expert_range.first == 0 && plan0.expert_range.count == 128 &&
          plan1.expert_range.first == 128 && plan1.expert_range.count == 128,
          "AgnesFlash 2-GPU EP expert split 128/128");
    int plan_qsa = 0;
    for (int l = 0; l < plan0.layers; ++l) {
        if (plan0.full_attention(l)) ++plan_qsa;
    }
    check(plan_qsa == 12, "AgnesFlash shard plan has 12 QSA layers");
    check(tundra::frost::pair(tundra::frost::FROST3, tundra::frost::FROST4, 2048, 512),
          "FROST3/FROST4 pair check for 2048x512");
}

void test_ple_hash_and_dilated_conv_self() {
    // 1. Verify EOS forward propagation, TOKEN_NULL/start padding, and XOR cancellation sensitivity.
    const int32_t EOS = 248044;
    const std::vector<uint64_t> mult = {23703573157769ull, 20109073645365ull, 8052911324071ull};
    const std::vector<uint64_t> vocab = {
        101, 103, 107, 109, 113, 127, 131, 137,
        139, 149, 151, 157, 163, 167, 173, 179
    };
    std::vector<uint64_t> offset(16, 0);
    for (size_t i = 1; i < 16; ++i) offset[i] = offset[i - 1] + vocab[i - 1];

    const std::vector<int32_t> toks = {0, 42, EOS, 7, 9, 11};
    std::vector<uint64_t> rows;
    compute_ngram_rows(toks, 3, 8, EOS, mult, vocab, offset, rows);

    // Position 3 (tok=7) has predecessor EOS -> both prev1 and prev2 must be EOS!
    const uint64_t m2_pos3 = (7ull * mult[0]) ^ (static_cast<uint64_t>(EOS) * mult[1]);
    const uint64_t m3_pos3 = m2_pos3 ^ (static_cast<uint64_t>(EOS) * mult[2]);
    check(rows[3 * 16 + 0] == offset[0] + (m2_pos3 % vocab[0]), "PLE bigram EOS cut at pos 3");
    check(rows[3 * 16 + 8] == offset[8] + (m3_pos3 % vocab[8]), "PLE trigram EOS cut at pos 3");

    // Position 4 (tok=9) has prev1=7, prev2=EOS -> EOS cuts prev2 cleanly!
    const uint64_t m3_pos4 = (9ull * mult[0]) ^ (7ull * mult[1]) ^ (static_cast<uint64_t>(EOS) * mult[2]);
    check(rows[4 * 16 + 15] == offset[15] + (m3_pos4 % vocab[15]), "PLE trigram EOS cut at pos 4");

    // Position 0 (tok=0): 0 is a real token, predecessors are EOS.
    const uint64_t m2_pos0 = (0ull * mult[0]) ^ (static_cast<uint64_t>(EOS) * mult[1]);
    check(rows[0] == offset[0] + (m2_pos0 % vocab[0]), "PLE token 0 treated as real token");

    // 2. Dilated causal conv (k=4, d=3, state_len=9): prefill vs step-by-step decode exact match.
    const int T = 15, C = 32, K = 4, D = 3;
    std::vector<float> x(static_cast<size_t>(T * C)), w(static_cast<size_t>(C * K));
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(static_cast<float>(i) * 0.17f);
    for (size_t i = 0; i < w.size(); ++i) w[i] = std::cos(static_cast<float>(i) * 0.23f) * 0.25f;

    std::vector<float> y_prefill(static_cast<size_t>(T * C)), y_decode(static_cast<size_t>(T * C));
    dilated_conv1d_prefill(x.data(), w.data(), y_prefill.data(), T, C, K, D, true);

    DilatedConvState st;
    st.init(C, K, D);
    for (int t = 0; t < T; ++t) {
        st.step(x.data() + t * C, w.data(), y_decode.data() + t * C, true);
    }
    const float diff = max_abs_diff(y_prefill, y_decode);
    check(diff < 1e-6f, "PLE dilated conv prefill vs decode diff=" + std::to_string(diff));
}

void test_layer_alias() {
    using strata::core::LayerAlias;

    // 1. Identity map (no shared layers)
    const LayerAlias id = LayerAlias::identity(48);
    check(!id.has_aliasing(), "identity LayerAlias has no aliasing");
    check(id.n_layers() == 48 && id.unique_layers() == 48, "identity LayerAlias dims");
    for (int64_t s = 0; s <= 48; ++s) {
        check(!id.split_cuts_shared({s}), "identity split_cuts_shared false");
    }

    // 2. Agnes-3.1-Flash 48-logical / 40-unique map: 20..23 and 24..27 alias 16..19
    std::vector<int32_t> agnes_map(48);
    for (int32_t i = 0; i < 48; ++i) {
        if (i >= 20 && i <= 27) agnes_map[i] = 16 + ((i - 16) % 4);
        else agnes_map[i] = i;
    }
    LayerAlias a;
    std::string err;
    check(LayerAlias::from_map(agnes_map, 48, a, err), "LayerAlias::from_map agnes: " + err);
    check(a.has_aliasing(), "agnes LayerAlias has aliasing");
    check(a.n_layers() == 48 && a.unique_layers() == 40, "agnes 48 logical / 40 unique");
    check(a.canonical(16) == 16 && a.canonical(20) == 16 && a.canonical(24) == 16, "canonical(16/20/24) == 16");
    check(a.canonical(27) == 19 && a.is_canonical(19) && !a.is_canonical(27), "canonical(27) == 19");
    check(a.phys_index(19) == 19 && a.phys_index(27) == 19 && a.phys_index(28) == 20 && a.phys_index(47) == 39,
          "dense physical layer indices 0..39");
    check(a.group(16) == std::vector<int32_t>({16, 20, 24}), "group(16) == {16, 20, 24}");
    check(a.group(25) == std::vector<int32_t>({17, 21, 25}), "group(25) == {17, 21, 25}");
    for (int64_t l = 0; l < 48; ++l) {
        check(id.can_admit_during_visit(l), "identity allows inline admission");
        check(a.can_admit_during_visit(l) == (l < 16 || l >= 28),
              "defer every shared slot replacement, including the canonical visit");
    }
    check(!a.can_admit_during_visit(-1) && !a.can_admit_during_visit(48), "invalid visits cannot admit");
    check(a.group_intersects(16, 24, 28) && a.group_intersects(24, 0, 20) && !a.group_intersects(16, 28, 48),
          "group_intersects ranges");

    // PP split boundaries: cutting anywhere inside 17..27 splits the shared 16..27 block
    for (int64_t s = 0; s <= 48; ++s) {
        const bool want_cut = (s >= 17 && s <= 27);
        check(a.split_cuts_shared({s}) == want_cut, "split_cuts_shared(" + std::to_string(s) + ")");
    }
    const int64_t snapped = a.snap_split_boundary(24, 1, 47);
    check(snapped == 28 || snapped == 16, "snap_split_boundary moves cut outside 17..27");
    check(!a.split_cuts_shared({snapped}), "snapped split does not cut shared group");
    check(a.snap_split_boundary(28, 1, 47) == 28, "valid split 28 stays unchanged");

    // 3. Round-trip pack file loader (layer_alias.txt)
    const fs::path tmp_pack = fs::temp_directory_path() / "strata_agnes_alias_unit_test";
    fs::create_directories(tmp_pack);
    {
        std::ofstream f(tmp_pack / "layer_alias.txt");
        f << "# strata layer alias v1\nmap";
        for (int32_t i = 0; i < 48; ++i) f << " " << agnes_map[i];
        f << "\n";
    }
    LayerAlias loaded;
    check(LayerAlias::load_from_pack(tmp_pack.string(), 48, loaded, err), "LayerAlias::load_from_pack: " + err);
    check(loaded.unique_layers() == 40 && loaded.canonical(26) == 18 && loaded.phys_index(47) == 39,
          "loaded pack alias matches agnes map");
    for (const char* bad : {"map 0 4294967297", "map 0 1junk", "map 0 1\nmap 0 0", "map 0+1"}) {
        std::ofstream(tmp_pack / "layer_alias.txt") << bad << '\n';
        check(!LayerAlias::load_from_pack(tmp_pack.string(), 2, loaded, err), "reject malformed layer map");
    }
    std::vector<float> row(4 * 2048);
    for (int chunk = 0; chunk < 2; ++chunk) {
        for (int l = 0; l < 48; ++l) {
            std::iota(row.begin(), row.end(), float((48 * chunk + l) * row.size()));
            check(strata::prefill::write_layer_last(tmp_pack.string().c_str(), l, row.data(), row.size(), err), err);
        }
    }
    for (int l = 0; l < 48; ++l) {
        const auto path = tmp_pack / ("L" + std::to_string(l) + ".f32");
        check(fs::file_size(path) == row.size() * sizeof(float), "exactly one residual row per visit");
        std::ifstream in(path, std::ios::binary);
        in.read(reinterpret_cast<char*>(row.data()), row.size() * sizeof(float));
        for (size_t i = 0; i < row.size(); ++i)
            check(row[i] == float((48 + l) * row.size() + i), "logical visit and stream order");
    }
    check(!strata::prefill::write_layer_last((tmp_pack / "missing").string().c_str(), 0, row.data(), row.size(), err),
          "capture must report file errors");
    fs::remove_all(tmp_pack);
}

void test_kv_grow_alias_borrow_move_evict_refill() {
    using namespace strata::core;

    // 48-logical / 40-unique Agnes layer map: 20..23 and 24..27 alias 16..19.
    std::vector<int32_t> agnes_map(48);
    for (int32_t i = 0; i < 48; ++i) {
        agnes_map[static_cast<size_t>(i)] = (i >= 20 && i <= 27) ? (16 + ((i - 16) % 4)) : i;
    }
    LayerAlias alias;
    std::string err;
    check(LayerAlias::from_map(agnes_map, 48, alias, err), "kv_grow alias map: " + err);

    const int64_t n_expert = 4;
    const int64_t n_slots = 8;
    const int64_t kvg_top = 4;
    std::vector<int32_t> host_res(static_cast<size_t>(48 * n_expert), -1);

    // Populate three shared alias groups into distinct physical slots:
    //   slot 3 (< kvg_top): alias group (16/20/24, e=1) -- hot, should MOVE into cold victim slot 5
    //   slot 2 (< kvg_top): alias group (18/22/26, e=0) -- cold, should EVICT cleanly across all 3 rows
    //   slot 5 (>= kvg_top): alias group (17/21/25, e=2) -- cold victim in loan region
    //   slot 6 (>= kvg_top): non-aliased (0, e=3) -- hotter than (16/20/24, e=1), must stay put
    set_alias_residency(host_res, alias, n_expert, 16, 1, 3);
    set_alias_residency(host_res, alias, n_expert, 18, 0, 2);
    set_alias_residency(host_res, alias, n_expert, 17, 2, 5);
    set_alias_residency(host_res, alias, n_expert, 0, 3, 6);

    for (int32_t k : {16, 20, 24}) check(host_res[static_cast<size_t>(k * n_expert + 1)] == 3, "init 16/20/24 slot 3");
    for (int32_t k : {18, 22, 26}) check(host_res[static_cast<size_t>(k * n_expert + 0)] == 2, "init 18/22/26 slot 2");
    for (int32_t k : {17, 21, 25}) check(host_res[static_cast<size_t>(k * n_expert + 2)] == 5, "init 17/21/25 slot 5");

    // Heat inputs: give (20, 1) usage so combined alias heat of 16/20/24 beats (17/21/25, 2) even if canonical 16 has 0.
    std::vector<int32_t> rank(host_res.size(), 1000);
    std::vector<float> usage(host_res.size(), 0.0f);
    usage[static_cast<size_t>(0 * n_expert + 3)] = 10.0f;
    usage[static_cast<size_t>(20 * n_expert + 1)] = 5.0f;
    usage[static_cast<size_t>(17 * n_expert + 2)] = 1.0f;
    usage[static_cast<size_t>(18 * n_expert + 0)] = 0.25f;
    rank[static_cast<size_t>(16 * n_expert + 1)] = 50;
    rank[static_cast<size_t>(17 * n_expert + 2)] = 60;
    rank[static_cast<size_t>(18 * n_expert + 0)] = 70;

    std::vector<int32_t> owner;
    std::vector<KvColdCandidate> cold;
    const std::vector<uint64_t> slot_bytes = {1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024};
    kv_build_borrow_tables(
        host_res, alias, n_expert, n_slots, kvg_top, rank, usage,
        [&](int32_t s) -> uint64_t { return slot_bytes[static_cast<size_t>(s)]; }, owner, cold);

    // 1. owner stores canonical layer (16/17/18), NEVER last alias row (24/25/26).
    check(owner[3] == 16 * n_expert + 1, "owner[3] canonical 16*N+1");
    check(owner[2] == 18 * n_expert + 0, "owner[2] canonical 18*N+0");
    check(owner[5] == 17 * n_expert + 2, "owner[5] canonical 17*N+2");
    check(owner[6] == 0 * n_expert + 3, "owner[6] non-aliased 0*N+3");

    // 2. cold is deduplicated per physical slot (exact 2 entries: slot 6 and slot 5, never 3 copies of slot 5).
    check(cold.size() == 2u, "cold deduplicated to 2 physical slots");
    check(cold[0].slot == 6 && cold[1].slot == 5 && cold[1].expert == 17 * n_expert + 2,
          "cold sorted hottest-first with canonical victim");

    // 3. Borrow move: slot 3 (16/20/24, 1) displaces colder victim slot 5 (17/21/25, 2).
    const int32_t oi_move = owner[3];
    const float oi_move_heat = kv_borrow_heat(alias, n_expert, oi_move, rank, usage);
    const int64_t pick = kv_ensure_pick_cold_victim(cold.data(), cold.size(), oi_move_heat, 1024);
    check(pick == 1, "hotter alias group 16/20/24 picks colder victim slot 5");
    const int32_t vi = cold[static_cast<size_t>(pick)].expert;
    const int32_t vs = cold[static_cast<size_t>(pick)].slot;
    cold.erase(cold.begin() + static_cast<std::ptrdiff_t>(pick));
    kv_commit_borrow_move(host_res, owner, alias, n_expert, 3, oi_move, vi, vs, -1);

    for (int32_t k : {16, 20, 24}) {
        check(host_res[static_cast<size_t>(k * n_expert + 1)] == 5,
              "moved alias row " + std::to_string(k) + " points to slot 5");
    }
    for (int32_t k : {17, 21, 25}) {
        check(host_res[static_cast<size_t>(k * n_expert + 2)] == -1,
              "displaced victim alias row " + std::to_string(k) + " unmapped");
    }
    check(owner[3] == -1 && owner[5] == 16 * n_expert + 1, "owner updated on borrow move");

    // 4. Borrow evict/unmap: slot 2 (18/22/26, 0) is colder than remaining slot 6, so it evicts without moving.
    const int32_t oi_evict = owner[2];
    const float oi_evict_heat = kv_borrow_heat(alias, n_expert, oi_evict, rank, usage);
    check(kv_ensure_pick_cold_victim(cold.data(), cold.size(), oi_evict_heat, 1024) == -1,
          "colder alias group 18/22/26 cannot displace hotter slot 6");
    kv_commit_borrow_evict(host_res, owner, alias, n_expert, 2, oi_evict, -1);

    for (int32_t k : {18, 22, 26}) {
        check(host_res[static_cast<size_t>(k * n_expert + 0)] == -1,
              "evicted alias row " + std::to_string(k) + " has no dangling slot");
    }
    check(owner[2] == -1, "owner[2] cleared after evict");

    // 5. Refill on returned slots 2 (small: 512B) and 3 (large: 1024B):
    //    Profile lists non-canonical aliases (21,2) and (25,2) before/after (17,2), plus (22,0)/(26,0).
    //    (17,2) needs 1024B (too large for slot 2, fits slot 3), (18,0) needs 512B (fits slot 2).
    const std::vector<std::pair<int32_t, int32_t>> profile = {
        {21, 2}, {17, 2}, {25, 2}, {22, 0}, {18, 0}, {26, 0}, {20, 1}
    };
    auto blob_sz = [](int32_t cl, int32_t) -> uint64_t {
        return cl == 17 ? 1024ULL : 512ULL;
    };
    const std::vector<std::pair<int32_t, uint64_t>> returned_slots = {{2, 512ULL}, {3, 1024ULL}};
    std::vector<std::pair<size_t, int32_t>> filled;
    std::vector<uint8_t> queued(host_res.size(), 0);
    size_t pi = 0, too_large = std::numeric_limits<size_t>::max();
    for (const auto& [s, room] : returned_slots) {
        if (too_large < pi) pi = too_large;
        too_large = std::numeric_limits<size_t>::max();
        size_t ci = 0;
        int32_t cl = 0, ce = 0;
        uint64_t eb = 0;
        if (kv_refill_next_canonical(profile, pi, too_large, host_res, alias, n_expert, queued, room, blob_sz, ci, cl,
                                     ce, eb)) {
            queued[ci] = 1;
            filled.emplace_back(ci, s);
        }
    }
    check(filled.size() == 2u, "refill filled both returned slots without duplicates");
    check(filled[0].first == static_cast<size_t>(18 * n_expert + 0) && filled[0].second == 2,
          "small slot 2 refilled with canonical (18, 0)");
    check(filled[1].first == static_cast<size_t>(17 * n_expert + 2) && filled[1].second == 3,
          "large slot 3 rewound to canonical (17, 2) via too_large");

    kv_commit_refill(host_res, alias, n_expert, filled);
    for (int32_t k : {18, 22, 26}) {
        check(host_res[static_cast<size_t>(k * n_expert + 0)] == 2,
              "refilled alias row " + std::to_string(k) + " points to slot 2");
    }
    for (int32_t k : {17, 21, 25}) {
        check(host_res[static_cast<size_t>(k * n_expert + 2)] == 3,
              "refilled alias row " + std::to_string(k) + " points to slot 3");
    }
    // Resident (16/20/24, 1) remained untouched at slot 5.
    for (int32_t k : {16, 20, 24}) {
        check(host_res[static_cast<size_t>(k * n_expert + 1)] == 5,
              "resident alias row " + std::to_string(k) + " stayed in slot 5");
    }
}

// ---------------------------------------------------------------------------
// Full mini-Agnes GGUF forward parity against Python reference
// ---------------------------------------------------------------------------
struct MiniConfig {
    int n_layers = 4;
    int n_embd = 64;
    int hc = 4;
    int hc_lr = 16;
    int hc_dim = 256;
    int n_head = 4;
    int n_head_kv = 2;
    int head_dim = 32;
    int rope_dim = 8;
    float rope_theta = 10000000.0f;
    float eps = 1e-6f;
    int idx_n_heads = 2;
    int idx_kv_heads = 1;
    int idx_head_dim = 16;
    int idx_budget = 8;
    int idx_ratio = 4;
    int ssm_k_heads = 2;
    int ssm_v_heads = 4;
    int ssm_k_dim = 16;
    int ssm_v_dim = 16;
    int ssm_conv_k = 4;
    int n_expert = 8;
    int n_used = 2;
    int n_ff = 32;
    int n_ff_sh = 32;
    int vocab_size = 128;
    int ple_layer = 1;
    int ple_conv_k = 4;
    int ngram_size = 3;
    int heads_per_ngram = 8;
    int32_t eos_id = 120;
    int n_mtp = 1;
    std::vector<bool> recurrent_layers;
    std::vector<uint64_t> ple_mult;
    std::vector<uint64_t> ple_vocab;
    std::vector<uint64_t> ple_offset;
    strata::core::LayerAlias layer_alias;
};

MiniConfig load_mini_config(const strata::GgufFile& f) {
    MiniConfig c;
    auto u32 = [&](const char* k) -> int {
        const auto* v = f.get(k);
        if (!v) throw std::runtime_error(std::string("missing metadata ") + k);
        return static_cast<int>(v->u);
    };
    c.n_mtp = f.get("qwen4exp.nextn_predict_layers") ? u32("qwen4exp.nextn_predict_layers") : 0;
    c.n_layers = u32("qwen4exp.block_count") - c.n_mtp;
    c.n_embd = u32("qwen4exp.embedding_length");
    c.hc = u32("qwen4exp.hyper_connection.count");
    c.hc_lr = u32("qwen4exp.hyper_connection.low_rank");
    c.hc_dim = c.hc * c.n_embd;
    c.n_head = u32("qwen4exp.attention.head_count");
    c.n_head_kv = u32("qwen4exp.attention.head_count_kv");
    c.head_dim = u32("qwen4exp.attention.key_length");
    c.rope_dim = u32("qwen4exp.rope.dimension_count");
    c.rope_theta = static_cast<float>(f.get("qwen4exp.rope.freq_base")->f);
    c.eps = static_cast<float>(f.get("qwen4exp.attention.layer_norm_rms_epsilon")->f);
    c.idx_n_heads = u32("qwen4exp.attention.indexer.head_count");
    c.idx_kv_heads = 1;
    c.idx_head_dim = u32("qwen4exp.attention.indexer.key_length");
    c.idx_budget = u32("qwen4exp.attention.indexer.top_k");
    c.idx_ratio = 4;
    if (const auto* cr = f.get("qwen4exp.attention.compress_ratios")) {
        for (const auto& item : cr->items) {
            const int64_t x = static_cast<int64_t>(item.u);
            if (x > 0) { c.idx_ratio = static_cast<int>(x); break; }
        }
    }
    c.ssm_k_heads = u32("qwen4exp.ssm.group_count");
    c.ssm_v_heads = u32("qwen4exp.ssm.time_step_rank");
    c.ssm_k_dim = u32("qwen4exp.ssm.state_size");
    c.ssm_v_dim = u32("qwen4exp.ssm.inner_size") / c.ssm_v_heads;
    c.ssm_conv_k = u32("qwen4exp.ssm.conv_kernel");
    c.n_expert = u32("qwen4exp.expert_count");
    c.n_used = u32("qwen4exp.expert_used_count");
    c.n_ff = u32("qwen4exp.expert_feed_forward_length");
    c.n_ff_sh = u32("qwen4exp.expert_shared_feed_forward_length");
    c.vocab_size = static_cast<int>(f.find("token_embd.weight")->shape[1]);
    c.ple_conv_k = u32("qwen4exp.ple.conv_kernel");
    c.ngram_size = u32("qwen4exp.ple.ngram_size");
    c.heads_per_ngram = u32("qwen4exp.ple.heads_per_ngram");
    c.eos_id = static_cast<int32_t>(u32("qwen4exp.ple.eos_token_id"));
    if (const auto* pl = f.get("qwen4exp.ple.layers"); pl && !pl->items.empty()) {
        c.ple_layer = static_cast<int>(static_cast<int64_t>(pl->items[0].u));
    }
    if (const auto* rl = f.get("qwen4exp.attention.recurrent_layers")) {
        c.recurrent_layers.resize(rl->items.size());
        for (size_t i = 0; i < rl->items.size(); ++i) c.recurrent_layers[i] = rl->items[i].u != 0;
    }
    if (const auto* mv = f.get("qwen4exp.ple.layer_multipliers")) {
        for (const auto& it : mv->items) c.ple_mult.push_back(it.u);
    }
    if (const auto* mv = f.get("qwen4exp.ple.head_vocab_sizes")) {
        for (const auto& it : mv->items) c.ple_vocab.push_back(it.u);
    }
    if (const auto* mv = f.get("qwen4exp.ple.head_offsets")) {
        for (const auto& it : mv->items) c.ple_offset.push_back(it.u);
    }
    c.layer_alias = strata::core::LayerAlias::identity(c.n_layers);
    if (const auto* wm = f.get("qwen4exp.layer_weight_map"); wm && wm->type == strata::MetaType::ARRAY) {
        std::vector<int32_t> wmap;
        wmap.reserve(wm->items.size());
        for (const auto& it : wm->items) wmap.push_back(static_cast<int32_t>(it.u));
        std::string aerr;
        if (!strata::core::LayerAlias::from_map(wmap, c.n_layers, c.layer_alias, aerr)) {
            throw std::runtime_error("invalid qwen4exp.layer_weight_map: " + aerr);
        }
    }
    return c;
}

// Apply partial rotary embedding (half-split NeoX form: [0..rope_dim/2), [rope_dim/2..rope_dim)).
void apply_partial_rope(float* vec, int head_dim, int rope_dim, int pos, float theta) {
    const int half = rope_dim / 2;
    for (int i = 0; i < half; ++i) {
        const double inv_freq = 1.0 / std::pow(static_cast<double>(theta), static_cast<double>(2 * i) / rope_dim);
        const double ang = static_cast<double>(pos) * inv_freq;
        const float cs = static_cast<float>(std::cos(ang));
        const float sn = static_cast<float>(std::sin(ang));
        const float x0 = vec[i];
        const float x1 = vec[i + half];
        vec[i] = x0 * cs - x1 * sn;
        vec[i + half] = x1 * cs + x0 * sn;
    }
    (void)head_dim;
}

// Run HC gated residual pre-block: returns mixed [H] and inject [HC].
void run_hc_read(
    const float* x_hc,
    const std::vector<float>& w_norm,
    const std::vector<float>& w_down,
    const std::vector<float>& w_up,
    const std::vector<float>* w_inj,  // nullptr for output_hc_mixer
    const MiniConfig& c,
    std::vector<float>& mixed,
    std::vector<float>& inject) {
    std::vector<float> normed(c.hc_dim);
    rms_norm_grouped(x_hc, w_norm.data(), normed.data(), c.hc_dim, c.n_embd, c.eps);

    std::vector<float> down(c.hc_lr);
    matvec(w_down.data(), normed.data(), down.data(), c.hc_lr, c.hc_dim);
    for (int i = 0; i < c.hc_lr; ++i) down[i] = silu_f(down[i] / static_cast<float>(c.hc));

    std::vector<float> up(c.hc_dim);
    matvec(w_up.data(), down.data(), up.data(), c.hc_dim, c.hc_lr);

    mixed.assign(c.n_embd, 0.0f);
    for (int s = 0; s < c.hc; ++s) {
        for (int j = 0; j < c.n_embd; ++j) {
            const float g = sigmoid_f(up[s * c.n_embd + j]);
            mixed[j] += g * normed[s * c.n_embd + j];
        }
    }
    for (int j = 0; j < c.n_embd; ++j) mixed[j] /= static_cast<float>(c.hc);

    if (w_inj) {
        inject.assign(c.hc, 0.0f);
        matvec(w_inj->data(), normed.data(), inject.data(), c.hc, c.hc_dim);
        for (int s = 0; s < c.hc; ++s) inject[s] = 2.0f * sigmoid_f(inject[s] / static_cast<float>(c.hc));
    }
}

void apply_hc_inject(std::vector<float>& x_hc, const std::vector<float>& block_out, const std::vector<float>& inject, const MiniConfig& c) {
    for (int s = 0; s < c.hc; ++s) {
        for (int j = 0; j < c.n_embd; ++j) {
            x_hc[s * c.n_embd + j] += block_out[j] * inject[s];
        }
    }
}

// Run MoE block for 1 token [H] -> [H].
void run_moe_token(
    const strata::GgufFile& f,
    const std::string& b,
    const MiniConfig& c,
    const std::vector<float>& x,
    std::vector<float>& out) {
    const auto w_gate_inp = read_gguf_f32(f, b + "ffn_gate_inp.weight");
    const auto w_sh_gate = read_gguf_f32(f, b + "ffn_gate_inp_shexp.weight");
    const auto w_sh_g = read_gguf_f32(f, b + "ffn_gate_shexp.weight");
    const auto w_sh_u = read_gguf_f32(f, b + "ffn_up_shexp.weight");
    const auto w_sh_d = read_gguf_f32(f, b + "ffn_down_shexp.weight");
    const auto w_eg = read_gguf_f32(f, b + "ffn_gate_exps.weight");
    const auto w_eu = read_gguf_f32(f, b + "ffn_up_exps.weight");
    const auto w_ed = read_gguf_f32(f, b + "ffn_down_exps.weight");

    // Router softmax -> top_k -> normalize
    std::vector<float> logits(c.n_expert);
    matvec(w_gate_inp.data(), x.data(), logits.data(), c.n_expert, c.n_embd);
    const float max_l = *std::max_element(logits.begin(), logits.end());
    std::vector<float> probs(c.n_expert);
    float sum_p = 0.0f;
    for (int e = 0; e < c.n_expert; ++e) {
        probs[e] = std::exp(logits[e] - max_l);
        sum_p += probs[e];
    }
    for (int e = 0; e < c.n_expert; ++e) probs[e] /= sum_p;

    std::vector<int> idx(c.n_expert);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b_) { return probs[a] > probs[b_]; });
    float top_sum = 0.0f;
    for (int k = 0; k < c.n_used; ++k) top_sum += probs[idx[k]];

    out.assign(c.n_embd, 0.0f);
    std::vector<float> g(c.n_ff), u(c.n_ff), h(c.n_ff), y(c.n_embd);
    const size_t gu_stride = static_cast<size_t>(c.n_ff) * c.n_embd;
    const size_t dn_stride = static_cast<size_t>(c.n_embd) * c.n_ff;
    for (int k = 0; k < c.n_used; ++k) {
        const int e = idx[k];
        const float wt = probs[e] / top_sum;
        matvec(w_eg.data() + e * gu_stride, x.data(), g.data(), c.n_ff, c.n_embd);
        matvec(w_eu.data() + e * gu_stride, x.data(), u.data(), c.n_ff, c.n_embd);
        for (int i = 0; i < c.n_ff; ++i) h[i] = silu_f(g[i]) * u[i];
        matvec(w_ed.data() + e * dn_stride, h.data(), y.data(), c.n_embd, c.n_ff);
        for (int j = 0; j < c.n_embd; ++j) out[j] += wt * y[j];
    }

    // Shared expert with sigmoid scalar gate
    std::vector<float> sg(c.n_ff_sh), su(c.n_ff_sh), sh(c.n_ff_sh), sy(c.n_embd);
    matvec(w_sh_g.data(), x.data(), sg.data(), c.n_ff_sh, c.n_embd);
    matvec(w_sh_u.data(), x.data(), su.data(), c.n_ff_sh, c.n_embd);
    for (int i = 0; i < c.n_ff_sh; ++i) sh[i] = silu_f(sg[i]) * su[i];
    matvec(w_sh_d.data(), sh.data(), sy.data(), c.n_embd, c.n_ff_sh);
    double gate_dot = 0.0;
    for (int j = 0; j < c.n_embd; ++j) gate_dot += static_cast<double>(w_sh_gate[j]) * x[j];
    const float sh_scale = sigmoid_f(static_cast<float>(gate_dot));
    for (int j = 0; j < c.n_embd; ++j) out[j] += sh_scale * sy[j];
}

// Run GDN layer on T tokens using GGUF tiled V-heads (k_head = v_head % KH) and sigmoid output gate.
struct GdnLayerState {
    DilatedConvState conv;
    std::vector<float> S;  // [ssm_v_heads, ssm_k_dim, ssm_v_dim]
    void init(const MiniConfig& c) {
        const int conv_dim = 2 * c.ssm_k_heads * c.ssm_k_dim + c.ssm_v_heads * c.ssm_v_dim;
        conv.init(conv_dim, c.ssm_conv_k, 1);
        S.assign(static_cast<size_t>(c.ssm_v_heads * c.ssm_k_dim * c.ssm_v_dim), 0.0f);
    }
};

void run_gdn_token(
    const strata::GgufFile& f,
    const std::string& b,
    const MiniConfig& c,
    const std::vector<float>& x,
    GdnLayerState& st,
    std::vector<float>& out) {
    const int k_dim = c.ssm_k_heads * c.ssm_k_dim;
    const int v_dim = c.ssm_v_heads * c.ssm_v_dim;
    const int conv_dim = 2 * k_dim + v_dim;

    const auto w_qkv = read_gguf_f32(f, b + "attn_qkv.weight");
    const auto w_z = read_gguf_f32(f, b + "attn_gate.weight");
    const auto w_out = read_gguf_f32(f, b + "ssm_out.weight");
    const auto w_a = read_gguf_f32(f, b + "ssm_alpha.weight");
    const auto w_b = read_gguf_f32(f, b + "ssm_beta.weight");
    const auto ssm_a = read_gguf_f32(f, b + "ssm_a");
    const auto dt_bias = read_gguf_f32(f, b + "ssm_dt.bias");
    const auto w_conv = read_gguf_f32(f, b + "ssm_conv1d.weight");
    const auto w_norm = read_gguf_f32(f, b + "ssm_norm.weight");

    std::vector<float> raw_qkv(conv_dim), qkv(conv_dim), z(v_dim), alpha(c.ssm_v_heads), beta_raw(c.ssm_v_heads);
    matvec(w_qkv.data(), x.data(), raw_qkv.data(), conv_dim, c.n_embd);
    matvec(w_z.data(), x.data(), z.data(), v_dim, c.n_embd);
    matvec(w_a.data(), x.data(), alpha.data(), c.ssm_v_heads, c.n_embd);
    matvec(w_b.data(), x.data(), beta_raw.data(), c.ssm_v_heads, c.n_embd);

    st.conv.step(raw_qkv.data(), w_conv.data(), qkv.data(), true);

    const float q_scale = 1.0f / std::sqrt(static_cast<float>(c.ssm_k_dim));
    std::vector<float> q_norm(k_dim), k_norm(k_dim);
    for (int kh = 0; kh < c.ssm_k_heads; ++kh) {
        double nq = 0.0, nk = 0.0;
        for (int i = 0; i < c.ssm_k_dim; ++i) {
            const double qv = qkv[kh * c.ssm_k_dim + i];
            const double kv = qkv[k_dim + kh * c.ssm_k_dim + i];
            nq += qv * qv;
            nk += kv * kv;
        }
        const float rq = 1.0f / std::sqrt(static_cast<float>(nq) + 1e-6f);
        const float rk = 1.0f / std::sqrt(static_cast<float>(nk) + 1e-6f);
        for (int i = 0; i < c.ssm_k_dim; ++i) {
            q_norm[kh * c.ssm_k_dim + i] = qkv[kh * c.ssm_k_dim + i] * rq * q_scale;
            k_norm[kh * c.ssm_k_dim + i] = qkv[k_dim + kh * c.ssm_k_dim + i] * rk;
        }
    }

    std::vector<float> y_gated(v_dim, 0.0f);
    for (int vh = 0; vh < c.ssm_v_heads; ++vh) {
        // GGUF tiled V-head mapping: k_head = vh % KH!
        const int kh = vh % c.ssm_k_heads;
        const float* qh = q_norm.data() + kh * c.ssm_k_dim;
        const float* kh_ptr = k_norm.data() + kh * c.ssm_k_dim;
        const float* vh_ptr = qkv.data() + 2 * k_dim + vh * c.ssm_v_dim;
        const float g_val = std::exp(ssm_a[vh] * softplus_f(alpha[vh] + dt_bias[vh]));
        const float b_val = sigmoid_f(beta_raw[vh]);
        float* Sh = st.S.data() + static_cast<size_t>(vh) * c.ssm_k_dim * c.ssm_v_dim;

        for (int i = 0; i < c.ssm_k_dim * c.ssm_v_dim; ++i) Sh[i] *= g_val;

        std::vector<float> kv_mem(c.ssm_v_dim, 0.0f);
        for (int d = 0; d < c.ssm_k_dim; ++d) {
            for (int v = 0; v < c.ssm_v_dim; ++v) kv_mem[v] += Sh[d * c.ssm_v_dim + v] * kh_ptr[d];
        }
        std::vector<float> delta(c.ssm_v_dim);
        for (int v = 0; v < c.ssm_v_dim; ++v) delta[v] = (vh_ptr[v] - kv_mem[v]) * b_val;
        for (int d = 0; d < c.ssm_k_dim; ++d) {
            for (int v = 0; v < c.ssm_v_dim; ++v) Sh[d * c.ssm_v_dim + v] += kh_ptr[d] * delta[v];
        }
        std::vector<float> o_head(c.ssm_v_dim, 0.0f);
        for (int d = 0; d < c.ssm_k_dim; ++d) {
            for (int v = 0; v < c.ssm_v_dim; ++v) o_head[v] += Sh[d * c.ssm_v_dim + v] * qh[d];
        }

        // AgnesMoeTextRMSNormGated with output_gate_type="sigmoid" (unshifted ssm_norm!)
        double ss = 0.0;
        for (int v = 0; v < c.ssm_v_dim; ++v) ss += static_cast<double>(o_head[v]) * o_head[v];
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / c.ssm_v_dim) + c.eps);
        for (int v = 0; v < c.ssm_v_dim; ++v) {
            const float zv = z[vh * c.ssm_v_dim + v];
            y_gated[vh * c.ssm_v_dim + v] = o_head[v] * inv * w_norm[v] * sigmoid_f(zv);
        }
    }

    out.assign(c.n_embd, 0.0f);
    matvec(w_out.data(), y_gated.data(), out.data(), c.n_embd, v_dim);
}

// Run QSA global attention + indexer over a sequence (using cached KV + compressed index keys).
struct QsaLayerState {
    std::vector<std::vector<float>> K;  // [pos][n_head_kv * head_dim]
    std::vector<std::vector<float>> V;  // [pos][n_head_kv * head_dim]
    std::vector<std::vector<float>> idx_raw_k;  // [pos][idx_head_dim]
    std::vector<int> idx_raw_pos;
};

void run_qsa_token(
    const strata::GgufFile& f,
    const std::string& b,
    const MiniConfig& c,
    const std::vector<float>& x,
    int pos,
    QsaLayerState& st,
    std::vector<float>& out) {
    const auto w_q = read_gguf_f32(f, b + "attn_q.weight");
    const auto w_k = read_gguf_f32(f, b + "attn_k.weight");
    const auto w_v = read_gguf_f32(f, b + "attn_v.weight");
    const auto w_o = read_gguf_f32(f, b + "attn_output.weight");
    const auto w_qn = read_gguf_f32(f, b + "attn_q_norm.weight");
    const auto w_kn = read_gguf_f32(f, b + "attn_k_norm.weight");
    const bool has_idx = f.find(b + "indexer.q_proj.weight") != nullptr;

    std::vector<float> qg(c.n_head * 2 * c.head_dim);
    std::vector<float> k_cur(c.n_head_kv * c.head_dim);
    std::vector<float> v_cur(c.n_head_kv * c.head_dim);
    matvec(w_q.data(), x.data(), qg.data(), c.n_head * 2 * c.head_dim, c.n_embd);
    matvec(w_k.data(), x.data(), k_cur.data(), c.n_head_kv * c.head_dim, c.n_embd);
    matvec(w_v.data(), x.data(), v_cur.data(), c.n_head_kv * c.head_dim, c.n_embd);

    std::vector<float> q(c.n_head * c.head_dim), gate(c.n_head * c.head_dim);
    for (int h = 0; h < c.n_head; ++h) {
        const float* src = qg.data() + h * 2 * c.head_dim;
        rms_norm_grouped(src, w_qn.data(), q.data() + h * c.head_dim, c.head_dim, c.head_dim, c.eps);
        apply_partial_rope(q.data() + h * c.head_dim, c.head_dim, c.rope_dim, pos, c.rope_theta);
        std::memcpy(gate.data() + h * c.head_dim, src + c.head_dim, static_cast<size_t>(c.head_dim) * sizeof(float));
    }
    for (int h = 0; h < c.n_head_kv; ++h) {
        std::vector<float> tmp(c.head_dim);
        rms_norm_grouped(k_cur.data() + h * c.head_dim, w_kn.data(), tmp.data(), c.head_dim, c.head_dim, c.eps);
        apply_partial_rope(tmp.data(), c.head_dim, c.rope_dim, pos, c.rope_theta);
        std::memcpy(k_cur.data() + h * c.head_dim, tmp.data(), static_cast<size_t>(c.head_dim) * sizeof(float));
    }
    st.K.push_back(k_cur);
    st.V.push_back(v_cur);

    const int kv_len = static_cast<int>(st.K.size());
    std::vector<bool> allowed(static_cast<size_t>(kv_len), true);

    if (has_idx) {
        const auto w_iq = read_gguf_f32(f, b + "indexer.q_proj.weight");
        const auto w_ik = read_gguf_f32(f, b + "indexer.k_proj.weight");
        const auto w_iqn = read_gguf_f32(f, b + "indexer.q_norm.weight");
        const auto w_ikn = read_gguf_f32(f, b + "indexer.k_norm.weight");

        std::vector<float> iq(c.idx_n_heads * c.idx_head_dim), ik(c.idx_head_dim);
        matvec(w_iq.data(), x.data(), iq.data(), c.idx_n_heads * c.idx_head_dim, c.n_embd);
        matvec(w_ik.data(), x.data(), ik.data(), c.idx_head_dim, c.n_embd);
        for (int h = 0; h < c.idx_n_heads; ++h) {
            std::vector<float> tmp(c.idx_head_dim);
            rms_norm_grouped(iq.data() + h * c.idx_head_dim, w_iqn.data(), tmp.data(), c.idx_head_dim, c.idx_head_dim, c.eps);
            apply_partial_rope(tmp.data(), c.idx_head_dim, c.rope_dim, pos, c.rope_theta);
            std::memcpy(iq.data() + h * c.idx_head_dim, tmp.data(), static_cast<size_t>(c.idx_head_dim) * sizeof(float));
        }
        st.idx_raw_k.push_back(ik);
        st.idx_raw_pos.push_back(pos);

        // Compress into groups of idx_ratio (mean -> k_layernorm -> group-start RoPE)
        const int n_groups = (kv_len + c.idx_ratio - 1) / c.idx_ratio;
        const int group_budget = c.idx_budget / c.idx_ratio;
        if (n_groups > group_budget) {
            std::vector<float> scores(static_cast<size_t>(n_groups), 0.0f);
            const float inv_s = 1.0f / std::sqrt(static_cast<float>(c.idx_head_dim));
            for (int grp = 0; grp < n_groups; ++grp) {
                const int p0 = grp * c.idx_ratio;
                const int p1 = std::min(kv_len, p0 + c.idx_ratio);
                std::vector<float> mean_k(c.idx_head_dim, 0.0f);
                for (int p = p0; p < p1; ++p) {
                    for (int d = 0; d < c.idx_head_dim; ++d) mean_k[d] += st.idx_raw_k[p][d];
                }
                const float inv_n = 1.0f / static_cast<float>(p1 - p0);
                for (int d = 0; d < c.idx_head_dim; ++d) mean_k[d] *= inv_n;
                std::vector<float> ck(c.idx_head_dim);
                rms_norm_grouped(mean_k.data(), w_ikn.data(), ck.data(), c.idx_head_dim, c.idx_head_dim, c.eps);
                apply_partial_rope(ck.data(), c.idx_head_dim, c.rope_dim, st.idx_raw_pos[p0], c.rope_theta);

                float sc = 0.0f;
                for (int h = 0; h < c.idx_n_heads; ++h) {
                    double dot = 0.0;
                    for (int d = 0; d < c.idx_head_dim; ++d) dot += static_cast<double>(iq[h * c.idx_head_dim + d]) * ck[d];
                    if (dot > 0.0) sc += static_cast<float>(dot);
                }
                scores[grp] = sc * inv_s;
            }
            // Select top group_budget groups (always keep current group if causal)
            std::vector<int> order(n_groups);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b_) { return scores[a] > scores[b_]; });
            allowed.assign(static_cast<size_t>(kv_len), false);
            for (int k = 0; k < group_budget; ++k) {
                const int p0 = order[k] * c.idx_ratio;
                const int p1 = std::min(kv_len, p0 + c.idx_ratio);
                for (int p = p0; p < p1; ++p) allowed[p] = true;
            }
        }
    }

    const int n_rep = c.n_head / c.n_head_kv;
    const float scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
    std::vector<float> attn_out(c.n_head * c.head_dim, 0.0f);
    for (int h = 0; h < c.n_head; ++h) {
        const int kvh = h / n_rep;
        std::vector<float> scores(kv_len, -std::numeric_limits<float>::infinity());
        float max_s = -std::numeric_limits<float>::infinity();
        for (int p = 0; p < kv_len; ++p) {
            if (!allowed[p]) continue;
            double dot = 0.0;
            for (int d = 0; d < c.head_dim; ++d) {
                dot += static_cast<double>(q[h * c.head_dim + d]) * st.K[p][kvh * c.head_dim + d];
            }
            scores[p] = static_cast<float>(dot) * scale;
            if (scores[p] > max_s) max_s = scores[p];
        }
        float sum_w = 0.0f;
        std::vector<float> wts(kv_len, 0.0f);
        for (int p = 0; p < kv_len; ++p) {
            if (!allowed[p]) continue;
            wts[p] = std::exp(scores[p] - max_s);
            sum_w += wts[p];
        }
        for (int p = 0; p < kv_len; ++p) {
            if (wts[p] == 0.0f) continue;
            const float wp = wts[p] / sum_w;
            for (int d = 0; d < c.head_dim; ++d) {
                attn_out[h * c.head_dim + d] += wp * st.V[p][kvh * c.head_dim + d];
            }
        }
    }
    for (int i = 0; i < c.n_head * c.head_dim; ++i) attn_out[i] *= sigmoid_f(gate[i]);
    out.assign(c.n_embd, 0.0f);
    matvec(w_o.data(), attn_out.data(), out.data(), c.n_embd, c.n_head * c.head_dim);
}

void run_parity_fixture(const fs::path& dir) {
    const strata::GgufFile model((dir / "model.gguf").string());
    const strata::GgufFile ple_file((dir / "ple.gguf").string());
    const MiniConfig c = load_mini_config(model);

    const auto tokens = read_i32_file(dir / "input_ids.bin");
    const int T = static_cast<int>(tokens.size());
    std::printf("[agnes-parity] loaded mini GGUF: layers=%d (+%d MTP) embd=%d hc=%d T=%d\n",
                c.n_layers, c.n_mtp, c.n_embd, c.hc, T);

    // 1. Verify PLE n-gram row indices bit-for-bit against Python reference.
    std::vector<uint64_t> cpp_rows;
    compute_ngram_rows(tokens, c.ngram_size, c.heads_per_ngram, c.eos_id, c.ple_mult, c.ple_vocab, c.ple_offset, cpp_rows);
    if (fs::exists(dir / "ref_ple_rows.bin")) {
        const auto py_rows = read_u64_file(dir / "ref_ple_rows.bin");
        check(cpp_rows == py_rows, "PLE n-gram row indices exact match vs Python");
    }

    // Load global embeddings & output HC mixer
    const auto tok_embd = read_gguf_f32(model, "token_embd.weight");
    const auto lm_head = read_gguf_f32(model, "output.weight");
    const auto out_hc_n = read_gguf_f32(model, "output_hc_norm.weight");
    const auto out_hc_d = read_gguf_f32(model, "output_hc_down.weight");
    const auto out_hc_u = read_gguf_f32(model, "output_hc_up.weight");

    // Pre-read PLE tensors
    const std::string pb = "blk." + std::to_string(c.layer_alias.canonical(c.ple_layer)) + ".";
    const auto ple_k = read_gguf_f32(model, pb + "ple_key.weight");
    const auto ple_v = read_gguf_f32(model, pb + "ple_value.weight");
    const auto ple_conv_w = read_gguf_f32(model, pb + "ple_conv1d.weight");
    const auto ple_nk = read_gguf_f32(model, pb + "ple_norm_key.weight");
    const auto ple_nq = read_gguf_f32(model, pb + "ple_norm_query.weight");
    const auto ple_nc = read_gguf_f32(model, pb + "ple_norm_conv.weight");
    const strata::TensorInfo* ple_tbl = ple_file.find("per_layer_token_embd.weight");
    check(ple_tbl != nullptr, "ple.gguf contains per_layer_token_embd.weight");
    const int n_ple_heads = (c.ngram_size - 1) * c.heads_per_ngram;
    const int ple_hd = static_cast<int>(ple_tbl->shape[0]);
    const int ple_dim = n_ple_heads * ple_hd;

    // Initialize states for step-by-step forward
    DilatedConvState ple_conv_st;
    ple_conv_st.init(c.hc_dim, c.ple_conv_k, c.ngram_size);
    std::vector<GdnLayerState> gdn_st(static_cast<size_t>(c.n_layers));
    std::vector<QsaLayerState> qsa_st(static_cast<size_t>(c.n_layers));
    for (int l = 0; l < c.n_layers; ++l) {
        if (c.recurrent_layers[l]) gdn_st[l].init(c);
    }

    // Also capture layer-wise traces for node-by-node verification against Python!
    std::vector<float> trace_ple(static_cast<size_t>(T * c.hc_dim), 0.0f);
    std::vector<float> trace_ple_gv_norm(static_cast<size_t>(T * c.hc_dim), 0.0f);
    std::vector<float> trace_ple_gv(static_cast<size_t>(T * c.hc_dim), 0.0f);
    std::vector<float> trace_hc0(static_cast<size_t>(T * c.n_embd), 0.0f);
    std::vector<float> trace_gdn0(static_cast<size_t>(T * c.n_embd), 0.0f);
    std::vector<float> trace_qsa(static_cast<size_t>(T * c.n_embd), 0.0f);
    std::vector<float> trace_final_hc(static_cast<size_t>(T * c.hc_dim), 0.0f);
    std::vector<float> trace_final_hidden(static_cast<size_t>(T * c.n_embd), 0.0f);
    std::vector<float> trace_logits(static_cast<size_t>(T * c.vocab_size), 0.0f);

    for (int t = 0; t < T; ++t) {
        // Initial HC state = repeat(embed(tok_t), hc)
        std::vector<float> x_hc(c.hc_dim);
        const float* emb = tok_embd.data() + static_cast<size_t>(tokens[t]) * c.n_embd;
        for (int s = 0; s < c.hc; ++s) {
            std::memcpy(x_hc.data() + s * c.n_embd, emb, static_cast<size_t>(c.n_embd) * sizeof(float));
        }

        for (int l = 0; l < c.n_layers; ++l) {
            const std::string b = "blk." + std::to_string(c.layer_alias.canonical(l)) + ".";

            // PLE injection at ple_layer
            if (l == c.ple_layer) {
                std::vector<float> ple_emb(ple_dim);
                for (int h = 0; h < n_ple_heads; ++h) {
                    const uint64_t row = cpp_rows[static_cast<size_t>(t) * n_ple_heads + h];
                    read_ple_row(ple_file, *ple_tbl, row, ple_emb.data() + h * ple_hd);
                }
                std::vector<float> k_raw(c.hc_dim), k_norm(c.hc_dim), q_norm(c.hc_dim), v_val(c.n_embd);
                matvec(ple_k.data(), ple_emb.data(), k_raw.data(), c.hc_dim, ple_dim);
                matvec(ple_v.data(), ple_emb.data(), v_val.data(), c.n_embd, ple_dim);
                rms_norm_grouped(k_raw.data(), ple_nk.data(), k_norm.data(), c.hc_dim, c.n_embd, c.eps);
                rms_norm_grouped(x_hc.data(), ple_nq.data(), q_norm.data(), c.hc_dim, c.n_embd, c.eps);

                std::vector<float> gv(c.hc_dim), gv_norm(c.hc_dim), conv_out(c.hc_dim);
                const float inv_sq = 1.0f / std::sqrt(static_cast<float>(c.n_embd));
                for (int s = 0; s < c.hc; ++s) {
                    double dot = 0.0;
                    for (int j = 0; j < c.n_embd; ++j) {
                        dot += static_cast<double>(k_norm[s * c.n_embd + j]) * q_norm[s * c.n_embd + j];
                    }
                    float g = static_cast<float>(dot) * inv_sq;
                    const float sg = g >= 0.0f ? 1.0f : -1.0f;
                    g = std::sqrt(std::max(std::fabs(g), 1e-6f)) * sg;
                    const float gate_s = sigmoid_f(g);
                    for (int j = 0; j < c.n_embd; ++j) gv[s * c.n_embd + j] = gate_s * v_val[j];
                }
                rms_norm_grouped(gv.data(), ple_nc.data(), gv_norm.data(), c.hc_dim, c.n_embd, c.eps);
                std::memcpy(trace_ple_gv.data() + static_cast<size_t>(t) * c.hc_dim, gv.data(), static_cast<size_t>(c.hc_dim) * 4);
                std::memcpy(trace_ple_gv_norm.data() + static_cast<size_t>(t) * c.hc_dim, gv_norm.data(), static_cast<size_t>(c.hc_dim) * 4);

                ple_conv_st.step(gv_norm.data(), ple_conv_w.data(), conv_out.data(), true);
                for (int i = 0; i < c.hc_dim; ++i) {
                    const float ple_out_i = gv[i] + conv_out[i];
                    trace_ple[static_cast<size_t>(t) * c.hc_dim + i] = ple_out_i;
                    x_hc[i] += ple_out_i;
                }
            }

            // Attention HC read
            const auto ha_n = read_gguf_f32(model, b + "hc_attn_norm.weight");
            const auto ha_d = read_gguf_f32(model, b + "hc_attn_down.weight");
            const auto ha_u = read_gguf_f32(model, b + "hc_attn_up.weight");
            const auto ha_i = read_gguf_f32(model, b + "hc_attn_inject.weight");
            std::vector<float> attn_in, attn_inj, attn_out;
            run_hc_read(x_hc.data(), ha_n, ha_d, ha_u, &ha_i, c, attn_in, attn_inj);
            if (l == 0) {
                std::memcpy(trace_hc0.data() + static_cast<size_t>(t) * c.n_embd, attn_in.data(), static_cast<size_t>(c.n_embd) * 4);
            }

            if (c.recurrent_layers[l]) {
                run_gdn_token(model, b, c, attn_in, gdn_st[l], attn_out);
                if (l == 0) {
                    std::memcpy(trace_gdn0.data() + static_cast<size_t>(t) * c.n_embd, attn_out.data(), static_cast<size_t>(c.n_embd) * 4);
                }
            } else {
                run_qsa_token(model, b, c, attn_in, t, qsa_st[l], attn_out);
                std::memcpy(trace_qsa.data() + static_cast<size_t>(t) * c.n_embd, attn_out.data(), static_cast<size_t>(c.n_embd) * 4);
            }
            apply_hc_inject(x_hc, attn_out, attn_inj, c);

            // MLP HC read + MoE + inject
            const auto hm_n = read_gguf_f32(model, b + "hc_ffn_norm.weight");
            const auto hm_d = read_gguf_f32(model, b + "hc_ffn_down.weight");
            const auto hm_u = read_gguf_f32(model, b + "hc_ffn_up.weight");
            const auto hm_i = read_gguf_f32(model, b + "hc_ffn_inject.weight");
            std::vector<float> mlp_in, mlp_inj, mlp_out;
            run_hc_read(x_hc.data(), hm_n, hm_d, hm_u, &hm_i, c, mlp_in, mlp_inj);
            run_moe_token(model, b, c, mlp_in, mlp_out);
            apply_hc_inject(x_hc, mlp_out, mlp_inj, c);
        }

        std::memcpy(trace_final_hc.data() + static_cast<size_t>(t) * c.hc_dim, x_hc.data(), static_cast<size_t>(c.hc_dim) * 4);
        std::vector<float> final_h, dummy_inj;
        run_hc_read(x_hc.data(), out_hc_n, out_hc_d, out_hc_u, nullptr, c, final_h, dummy_inj);
        std::memcpy(trace_final_hidden.data() + static_cast<size_t>(t) * c.n_embd, final_h.data(), static_cast<size_t>(c.n_embd) * 4);
        matvec(lm_head.data(), final_h.data(), trace_logits.data() + static_cast<size_t>(t) * c.vocab_size, c.vocab_size, c.n_embd);
    }

    // Verify PLE prefill vs decode parity directly on the converted GGUF trace
    {
        std::vector<float> conv_prefill(static_cast<size_t>(T * c.hc_dim));
        dilated_conv1d_prefill(trace_ple_gv_norm.data(), ple_conv_w.data(), conv_prefill.data(),
                               T, c.hc_dim, c.ple_conv_k, c.ngram_size, true);
        std::vector<float> ple_prefill(static_cast<size_t>(T * c.hc_dim));
        for (size_t i = 0; i < ple_prefill.size(); ++i) ple_prefill[i] = trace_ple_gv[i] + conv_prefill[i];
        const float pd = max_abs_diff(ple_prefill, trace_ple);
        std::printf("[agnes-parity] PLE prefill vs decode max_abs=%.3e\n", pd);
        check(pd < 1e-6f, "PLE prefill vs decode parity");
    }

    // Compare each node against Python reference
    auto compare_node = [&](const char* label, const std::vector<float>& got, const char* file, float tol) {
        const fs::path p = dir / file;
        if (!fs::exists(p)) return;
        const auto ref = read_f32_file(p);
        const float d = max_abs_diff(got, ref);
        std::printf("[agnes-parity] %-18s max_abs=%.3e (tol=%.1e)\n", label, d, tol);
        check(d < tol, std::string(label) + " max_abs=" + std::to_string(d) + " >= " + std::to_string(tol));
    };

    compare_node("HC layer0", trace_hc0, "ref_hc0.bin", 1e-4f);
    compare_node("GDN layer0", trace_gdn0, "ref_gdn0.bin", 2e-4f);
    compare_node("PLE layer1", trace_ple, "ref_ple.bin", 2e-4f);
    compare_node("QSA layer3", trace_qsa, "ref_qsa.bin", 2e-4f);
    compare_node("final_hidden", trace_final_hidden, "ref_final_hidden.bin", 5e-4f);
    compare_node("logits", trace_logits, "ref_logits.bin", 1e-3f);

    // Greedy argmax token match at every position
    if (fs::exists(dir / "ref_logits.bin")) {
        const auto ref_logits = read_f32_file(dir / "ref_logits.bin");
        int matches = 0;
        for (int t = 0; t < T; ++t) {
            const float* g = trace_logits.data() + static_cast<size_t>(t) * c.vocab_size;
            const float* r = ref_logits.data() + static_cast<size_t>(t) * c.vocab_size;
            const int ga = static_cast<int>(std::max_element(g, g + c.vocab_size) - g);
            const int ra = static_cast<int>(std::max_element(r, r + c.vocab_size) - r);
            if (ga == ra) ++matches;
        }
        std::printf("[agnes-parity] greedy argmax match: %d/%d\n", matches, T);
        check(matches == T, "greedy argmax exact match on all positions");
    }

    // 2. Verify 1-layer MTP parity (blk.<n_layers>.*)
    if (c.n_mtp > 0 && fs::exists(dir / "ref_mtp_logits.bin")) {
        const std::string mb = "blk." + std::to_string(c.n_layers) + ".";
        const auto mtp_enorm = read_gguf_f32(model, mb + "nextn.enorm.weight");
        const auto mtp_hnorm = read_gguf_f32(model, mb + "nextn.hnorm.weight");
        const auto mtp_eh = read_gguf_f32(model, mb + "nextn.eh_proj.weight");  // [n_embd, 2*n_embd]
        const auto mtp_hn = read_gguf_f32(model, mb + "nextn.hc_head_norm.weight");
        const auto mtp_hd = read_gguf_f32(model, mb + "nextn.hc_head_down.weight");
        const auto mtp_hu = read_gguf_f32(model, mb + "nextn.hc_head_up.weight");
        const auto mtp_ha_n = read_gguf_f32(model, mb + "hc_attn_norm.weight");
        const auto mtp_ha_d = read_gguf_f32(model, mb + "hc_attn_down.weight");
        const auto mtp_ha_u = read_gguf_f32(model, mb + "hc_attn_up.weight");
        const auto mtp_ha_i = read_gguf_f32(model, mb + "hc_attn_inject.weight");
        const auto mtp_hm_n = read_gguf_f32(model, mb + "hc_ffn_norm.weight");
        const auto mtp_hm_d = read_gguf_f32(model, mb + "hc_ffn_down.weight");
        const auto mtp_hm_u = read_gguf_f32(model, mb + "hc_ffn_up.weight");
        const auto mtp_hm_i = read_gguf_f32(model, mb + "hc_ffn_inject.weight");

        // Split eh_proj [n_embd, 2*n_embd] into fc_emb [n_embd, n_embd] and fc_hid [n_embd, n_embd]
        std::vector<float> fc_emb(c.n_embd * c.n_embd), fc_hid(c.n_embd * c.n_embd);
        for (int r = 0; r < c.n_embd; ++r) {
            std::memcpy(fc_emb.data() + r * c.n_embd, mtp_eh.data() + r * 2 * c.n_embd, c.n_embd * 4);
            std::memcpy(fc_hid.data() + r * c.n_embd, mtp_eh.data() + r * 2 * c.n_embd + c.n_embd, c.n_embd * 4);
        }

        QsaLayerState mtp_qsa;
        const auto mtp_tokens = read_i32_file(dir / "mtp_tokens.bin");
        std::vector<float> mtp_logits(static_cast<size_t>(T * c.vocab_size), 0.0f);
        for (int t = 0; t < T; ++t) {
            const float* emb = tok_embd.data() + static_cast<size_t>(mtp_tokens[t]) * c.n_embd;
            std::vector<float> en(c.n_embd), hn(c.hc_dim);
            rms_norm_grouped(emb, mtp_enorm.data(), en.data(), c.n_embd, c.n_embd, c.eps);
            // MTP pre_fc_norm_hidden uses a single RMS over the full hc_dim (8192), matching mtp.cpp without hnorm_stream.
            rms_norm_grouped(trace_final_hc.data() + static_cast<size_t>(t) * c.hc_dim, mtp_hnorm.data(), hn.data(), c.hc_dim, c.hc_dim, c.eps);

            std::vector<float> fe(c.n_embd);
            matvec(fc_emb.data(), en.data(), fe.data(), c.n_embd, c.n_embd);
            std::vector<float> x_hc(c.hc_dim);
            for (int s = 0; s < c.hc; ++s) {
                std::vector<float> fh(c.n_embd);
                matvec(fc_hid.data(), hn.data() + s * c.n_embd, fh.data(), c.n_embd, c.n_embd);
                for (int j = 0; j < c.n_embd; ++j) x_hc[s * c.n_embd + j] = fe[j] + fh[j];
            }

            std::vector<float> a_in, a_inj, a_out;
            run_hc_read(x_hc.data(), mtp_ha_n, mtp_ha_d, mtp_ha_u, &mtp_ha_i, c, a_in, a_inj);
            run_qsa_token(model, mb, c, a_in, t, mtp_qsa, a_out);
            apply_hc_inject(x_hc, a_out, a_inj, c);

            std::vector<float> m_in, m_inj, m_out;
            run_hc_read(x_hc.data(), mtp_hm_n, mtp_hm_d, mtp_hm_u, &mtp_hm_i, c, m_in, m_inj);
            run_moe_token(model, mb, c, m_in, m_out);
            apply_hc_inject(x_hc, m_out, m_inj, c);

            std::vector<float> mh, dummy;
            run_hc_read(x_hc.data(), mtp_hn, mtp_hd, mtp_hu, nullptr, c, mh, dummy);
            matvec(lm_head.data(), mh.data(), mtp_logits.data() + static_cast<size_t>(t) * c.vocab_size, c.vocab_size, c.n_embd);
        }
        compare_node("MTP logits", mtp_logits, "ref_mtp_logits.bin", 1e-3f);
        const auto ref_mtp = read_f32_file(dir / "ref_mtp_logits.bin");
        int matches = 0;
        for (int t = 0; t < T; ++t) {
            const float* g = mtp_logits.data() + static_cast<size_t>(t) * c.vocab_size;
            const float* r = ref_mtp.data() + static_cast<size_t>(t) * c.vocab_size;
            if ((std::max_element(g, g + c.vocab_size) - g) == (std::max_element(r, r + c.vocab_size) - r)) ++matches;
        }
        std::printf("[agnes-parity] MTP greedy argmax match: %d/%d\n", matches, T);
        check(matches == T, "MTP greedy argmax exact match on all positions");
    }

    // 3. Verify FROST3 (type 160) & FROST4 (type 161) cross-language bit-exact parity!
    if (fs::exists(dir / "frost.gguf")) {
        const strata::GgufFile fg((dir / "frost.gguf").string());
        const auto* books_opt = fg.frost_books();
        check(books_opt != nullptr, "frost.gguf has valid frost_books()");
        if (books_opt) {
            const auto& books = *books_opt;
            for (const auto& item : std::vector<std::pair<std::string, std::string>>{
                     {"blk.0.ffn_gate_exps.weight", "ref_frost3.bin"},
                     {"blk.0.ffn_down_exps.weight", "ref_frost4.bin"}}) {
                const auto* t = fg.find(item.first);
                check(t != nullptr, "frost.gguf contains " + item.first);
                if (!t) continue;
                const int k_dim = static_cast<int>(t->shape[0]);
                const int n_dim = static_cast<int>(t->shape[1]);
                const int tile_bytes = 16 * tundra::frost::bytes(t->type);
                const uint8_t* raw = fg.tensor_data(*t);
                std::vector<float> dec(static_cast<size_t>(n_dim) * k_dim, 0.0f);
                const int k_tiles = k_dim / 128;
                const int n_tiles = n_dim / 16;
                for (int nt = 0; nt < n_tiles; ++nt) {
                    for (int kt = 0; kt < k_tiles; ++kt) {
                        const uint8_t* tile = raw + (static_cast<size_t>(nt) * k_tiles + kt) * tile_bytes;
                        for (int r = 0; r < 16; ++r) {
                            for (int col = 0; col < 128; ++col) {
                                float sc = 0.0f;
                                const int v = tundra::frost::decode(tile, t->type, r, col, books, sc);
                                dec[static_cast<size_t>(nt * 16 + r) * k_dim + kt * 128 + col] = static_cast<float>(v) * sc;
                            }
                        }
                    }
                }
                const auto ref = read_f32_file(dir / item.second);
                const float d = max_abs_diff(dec, ref);
                std::printf("[agnes-parity] FROST %-26s max_abs=%.3e (bit-exact target 0)\n", item.first.c_str(), d);
                check(d == 0.0f, item.first + " C++ frost::decode != Python frost_dequantize_matrix_cpu");
            }
        }
    }

    // 4. Verify Vision mmproj.gguf layout & metadata
    if (fs::exists(dir / "mmproj.gguf")) {
        const strata::GgufFile mm((dir / "mmproj.gguf").string());
        check(mm.get("general.architecture") && mm.get("general.architecture")->s == "clip", "mmproj arch == clip");
        check(mm.get("clip.projector_type") && mm.get("clip.projector_type")->s == "qwen3vl_merger", "mmproj projector == qwen3vl_merger");
        check(mm.find("v.patch_embd.weight") && mm.find("v.patch_embd.weight.1"), "mmproj temporal patch weights present");
        check(mm.find("mm.0.weight") && mm.find("mm.2.weight"), "mmproj merger weights present");
        std::printf("[agnes-parity] mmproj.gguf verified (%zu tensors)\n", mm.tensors().size());
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        test_geometry_and_adapter();
        test_ple_hash_and_dilated_conv_self();
        test_layer_alias();
        test_kv_grow_alias_borrow_move_evict_refill();
        for (int i = 1; i + 1 < argc; ++i) {
            if (std::strcmp(argv[i], "--parity-fixture") == 0) {
                run_parity_fixture(fs::path(argv[++i]));
            }
        }
    } catch (const std::exception& e) {
        fail(std::string("unhandled exception: ") + e.what());
    }
    if (g_failures > 0) {
        std::fprintf(stderr, "agnes_parity_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("agnes_parity_test: ALL CHECKS PASSED");
    return 0;
}
