// SPDX-License-Identifier: MIT
// Host launch only. The native process retains its CUDA graph, sampling,
// image protocol, checkpoint journal and prompt-cache ownership.
#include "qwen4_adapter.hpp"
#ifdef TUNDRA_FROST_RUNNER
#include "strata/artifact/gguf_reader.hpp"
#include <optional>
#endif
#include "tundra/core/adapter_registry.hpp"
#include "tundra/core/cli_parser.hpp"

#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

int tundra_qwen4_native_main(int, char**);

#ifdef TUNDRA_FROST_RUNNER
static void bind_frost_books(const std::vector<std::string>& args) {
    const std::string* model = nullptr;
    for (size_t i = 0; i < args.size() && args[i] != "--"; ++i) {
        if (args[i] == "--hy41-direct") return;
        if (args[i] == "--native" && i + 1 < args.size()) model = &args[i + 1];
    }
    if (!model) return;

    std::string path;
    std::optional<strata::GgufFile> head;
    try {
        path = strata::gguf_split_paths(*model).front();
        head.emplace(path);
    } catch (const std::runtime_error&) {
        // Native dispatch handles Maya-S with a shared Engram sidecar and
        // diagnoses missing shards for models that need the complete set.
        if (path.empty()) return;
        const auto arch = tundra::core::read_gguf_architecture(path);
        if (!arch || !tundra::adapters::Qwen4Adapter{}.probe_gguf(*arch, path)) return;
        throw;
    }
    if (const auto* books = head->frost_books()) tundra::frost::books(books);
}
#endif

#ifndef TUNDRA_FROST_BIND_ONLY
#ifdef TUNDRA_FROST_RUNNER
#include "../q4_lite/frost_parallel.hpp"
#include "tundra/parallel/transport.hpp"
#include <algorithm>

static bool native_frost(const std::string& path) {
    try {
        const auto model = strata::GgufModel::open(path);
        strata::core::ModelGeometry g;
        if (!strata::read_geometry(model.meta(), g).empty() || g.n_layers != 40 ||
            g.n_expert != 256 || g.n_embd != 2048 || g.n_ff != 512) return false;
        for (int l = 0; l < g.n_layers; ++l) {
            const auto prefix = "blk." + std::to_string(l) + ".ffn_";
            for (const char* name : {"gate_exps.weight", "up_exps.weight", "down_exps.weight"}) {
                const auto* t = model.find(prefix + name);
                if (!t || !tundra::frost::known(t->type)) return false;
            }
        }
        return true;
    } catch (const std::runtime_error&) {
        return false;
    }
}

void tundra_qwen4_pin_gpus(const char* list);

static void place_frost(std::vector<std::string_view>& raw) {
    using namespace tundra;
    // Normalize a private copy. A rejected model must not rewrite native arguments.
    std::vector<std::string_view> args;
    bool options = true;
    for (auto w : raw) {
        if (w == "--") options = false;
        const auto eq = w.find('=');
        const auto key = w.substr(0, eq);
        if (options && eq != w.npos && (key == "--mgpu" || key == "--native" || key == "--tp" ||
            key == "--layer-split" || key == "--gpu" || key == "--split-device" ||
            key == "--peer-device" || key == "--ep" || key == "--prefill")) {
            args.push_back(key);
            w.remove_prefix(eq + 1);
        }
        args.push_back(w);
    }
    const auto end = std::find(args.begin(), args.end(), "--");
    auto flag = [&](std::string_view key) { return std::find(args.begin(), end, key); };
    auto value = [&](std::string_view key) {
        const auto p = flag(key);
        return p == end || p + 1 == end ? std::string_view{} : p[1];
    };
    auto mode = flag("--mgpu");
    const bool explicit_pair = value("--tp") == "2" && value("--layer-split") == "20";
    if (mode == end && !explicit_pair) {
        raw.swap(args);
        return;
    }
    const bool automatic = value("--mgpu") == "auto";
    if (mode != end && (!automatic && value("--mgpu") != "tp2pp2"))
        throw std::invalid_argument("--mgpu expects auto or tp2pp2");
    if ((mode != end && (flag("--tp") != end || flag("--layer-split") != end)) ||
        flag("--ep") != end || flag("--split-device") != end || flag("--peer-device") != end ||
        flag("--serve") == end || flag("--hy41-direct") != end ||
        std::count(args.begin(), end, "--mgpu") > 1 || std::count(args.begin(), end, "--native") > 1)
        throw std::invalid_argument("use --mgpu alone with --serve and a native FROST model");
    const auto path = value("--native");
    if (path.empty() || !native_frost(std::string(path)))
        throw std::invalid_argument("--mgpu requires a native Qwen4 FROST model");
    if (auto gpu = value("--gpu"); !gpu.empty()) tundra_qwen4_pin_gpus(gpu.data());
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || (count != 2 && count != 4) ||
        (!automatic && count != 4) || frost::option("TUNDRA_TP_VIRTUAL"))
        throw std::invalid_argument("auto needs two or four GPUs, tp2pp2 needs four");
    mgpu::TransportConfig cfg;
    cfg.allow_spin_kernels = !frost::option("TUNDRA_MGPU_NO_SPIN");
    bool use_tp = true, last_peer = false;
    for (int root = 0; root < count; root += 2) {
        const int pair[] = {root, root+1};
        const auto link = mgpu::probe(2, pair, cfg);
        last_peer = link.peer;
        int mapped = 1;
        for (int dev : pair) {
            int can = 0;
            if (cudaDeviceGetAttribute(&can,cudaDevAttrCanMapHostMemory,dev) != cudaSuccess || !can) mapped = 0;
        }
        use_tp &= frost::select_pairs(link.spin,link.peer,mapped != 0);
    }
    if (mode != end) {
        args.erase(mode,mode+2);
        auto at = std::find(args.begin(),args.end(),"--");
        if (automatic && !use_tp) {
            args.insert(at,{"--layer-split",count == 2 ? "20" : "10,20,30"});
            raw.swap(args);
            std::fprintf(stderr,"FROST placement split%d (spin unavailable)\n",count);
            return;
        }
        args.insert(at,{"--tp","2"});
        if (count == 4) args.insert(std::find(args.begin(),args.end(),"--"),{"--layer-split","20"});
    }
    frost::hybrid = count == 4;
    if (frost::hybrid) {
        // The last stage fans the incoming residual out to its second rank.
        const int leaders[] = {0,2};
        frost::stage_peer = last_peer && mgpu::probe(2,leaders,cfg).peer;
        args.insert(std::find(args.begin(),args.end(),"--"),{"--split-device","2"});
    }
    raw.swap(args);
    std::fprintf(stderr,"FROST placement %s stage_link=%s\n",frost::hybrid?"tp2pp2":"tp2",
                 frost::hybrid?(frost::stage_peer?"uva":"pinned"):"none");
}
#endif
int main(int argc, char** argv) {
    using namespace tundra;
    std::vector<std::string_view> raw;
    if (argc > 1) {
        raw.reserve(static_cast<std::size_t>(argc - 1));
        for (int i = 1; i < argc; ++i) raw.emplace_back(argv[i]);
    }
#ifdef TUNDRA_FROST_RUNNER
    try {
        place_frost(raw);
        frost::force_host = frost::option("TUNDRA_MGPU_FORCE_HOST");
    }
    catch (const std::exception& e) {
        std::fprintf(stderr,"qwen4: %s\n",e.what());
        return 2;
    }
#endif
    std::vector<std::string> args;
    std::vector<std::string> errors;
    if (!adapters::qwen4_translate_entry_args(raw, core::process_environment(), args, errors)) {
        for (const auto& err : errors) std::fprintf(stderr, "qwen4: %s\n", err.c_str());
        return 2;
    }
#ifdef TUNDRA_FROST_RUNNER
    // Only the selected native model may bind the process-wide codebooks.
    // Metadata probes and argument translation may inspect other models.
    try {
        bind_frost_books(args);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "qwen4: %s\n", e.what());
        return 2;
    }
#endif
    std::vector<char*> translated{argv[0]};
    translated.reserve(args.size() + 2u);
    for (auto& arg : args) translated.push_back(arg.data());
    translated.push_back(nullptr);
    return tundra_qwen4_native_main(static_cast<int>(args.size() + 1), translated.data());
}
#endif
