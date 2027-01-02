# Ampere build and release checks

Use Linux, Ninja, CMake 3.24+, GCC, binutils, Python 3.10+, NumPy, jsonschema, pytest and the Terminal requirements. The CUDA presets need nvcc and cuobjdump in the same toolkit. Run the commands from this checkout.

```sh
cd engine
export CUDAToolkit_ROOT=/usr/local/cuda-12.8
cmake --preset ampere-first
cmake --build --preset ampere-first -j 8
cmake --build build/ampere-first --target SpillGate -j 8
cmake --preset ampere-cpu-only
cmake --build --preset ampere-cpu-only -j 8
cd ..
python3 configs/ampere-profiles/validate_profiles.py
python3 -m pytest -q tools/ampere_gate
```

The CUDA presets are ampere-first (86), ampere-pair (86 and 80) and ampere-80 (80). Each emits real SASS only. The default geometry is q4_lite. Keep separate build directories for other geometries. The CPU preset builds CPU kernels, quantization and the standalone CPU Vision reader. It does not serve an entire chat model on CPU. The original backend presets remain available.

The build preset produces strata, strata-hy4, strata-nemochonk, strata-glimmer, strata-inkling, strata-dsv41 and bin/strata-vision. For a quick local diagnostic build, configure with -DAMPERE_FAST_DRIVER=ON to apply -Og to the large C++ driver only. Keep it off for performance tests. These presets inject downstream/cmake/overlay.cmake through CMAKE_PROJECT_strata_INCLUDE. With a plain upstream preset, passing the same include explicitly installs only the brand adapter.

## Register spills

The frozen baseline in downstream/gates/upstream-0243-sm86.json describes the 0.2.43 CUDA sources at 5a390ff9c9b4091b4dfa290328e0588fcdf18537 with CUDA 12.8.93, Release, q4_lite, real sm_86 and line info. SpillGate allows an inactive upstream entry only when its full demangled signature, architecture, TU and transitive project source hashes match. The list cannot grow. For unchanged signatures the report displays changes to either byte counter. The additional SpillGateBytes target treats every increase as a failure, even for unchanged upstream code. Changed headers invalidate all affected TUs. Unseen instantiations and other architectures start at zero. A toolkit change can fail this check. Review the actual diagnostics before changing the frozen data. There is no automatic baseline update.

Windows ampere-first uses downstream/gates/upstream-0243-windows-sm86.json.
The control uses the same upstream revision, CUDA 12.8.93 and x64 MSVC
19.44.35230. Rebuild the listed sources in a clean upstream checkout with
the ampere-first flags and q4_lite geometry. Read the nvcc dependency files,
hash the project inputs with LF endings, and compare the full ptxas entries.
Windows keeps Itanium signatures encoded and normalizes only the checkout
hash in anonymous namespaces. MSVC names use undname when available.
One native_mmvq specialization varied across builds. Its recorded alias
also requires matching source hashes and spill counts in the original
SM86 reference. All other allowances come from the Windows control.

To demand zero for every object including upstream, build the SpillGateStrict target. All three targets write the same report paths, so archive the first pair before running the second. The separate SpillGate target must succeed before shipping. Require the SpillGate job for main and merge queues in repository settings. Each CUDA object carries its nvcc log and hash receipt. The gate reads the Ninja product closure, checks every architecture, compares symbols and resources with cuobjdump, then checks the final images. Files with zero entries must have global resource records. Static archive entries count even when discarded at link time. STACK and LOCAL are not register spill counters. See spills.json and spills.md in the binary directory. Missing, malformed and stale receipts fail. Rebuild cleanly to regenerate missing logs.

### Active profiles

A plain SpillGate build checks upstream changes and any traces in configs/ampere-profiles/active/*.json. You can also configure with -DACTIVE_KERNEL_TRACES=/absolute/trace.json or a semicolon-separated list. Without traces it checks build regressions only. The release command requires a trace for the candidate. Supply the complete inventory of observed launches of the shipped kernels from a trusted profiling run on the exact binaries. Use raw mangled SASS symbols. One record per distinct binary/SM/symbol is sufficient. Include all paths used by the profile, including prefill, decode, speculative verification and vision. Example structure with placeholders follows.

```json
{
  "profile": "qwen4-35b-a3b",
  "mode": "strict",
  "cards": 1,
  "binary_sha256": {"strata": "<sha256>"},
  "entries": [{"binary": "strata", "sm": "sm_86", "entry_function": "<mangled name>"}]
}
```

Empty traces, unknown symbols, a binary mismatch or any spill in this set fail. The harness checks trace identity and membership. It cannot prove that an externally collected trace included every launch.

For an SM86 Nano trace that includes cuBLASLt calls, pass both
`--active TRACE.json` and `--external-lib /path/to/libcublasLt.so.12.8.4.1`
to `check_ptxas_spills.py` in the original build directory. Supply the
library loaded during capture. The gate checks its SHA-256, ELF SONAME
and exact NUL-delimited names at the offsets pinned in
`downstream/gates/cublaslt-12.8.4.1-sm86.json`. The reviewed names came
from CUPTI module-load callbacks with the caller identified by dladdr.
A new library build or entry needs a new review. A linked kernel always
takes precedence. No name prefix is exempt.

Each `trace_checks` record in `spills.json` separates owned entries and
launch counts from `external_vendor`. Vendor spills are unknown. For
aggregated traces set `launches` to the positive count on each record.
Without that field a record represents one launch.

## Live qualification

This step runs models. Use only on reserved hardware. Copy release.example.json to a private run directory and replace all placeholders. Use trusted local configs and binaries. Run from the repository root.

```sh
tools/ampere-gate /absolute/release.json --output /absolute/results.json
```

* The first check builds SpillGate and checks active_trace against the selected model, card count, mode and linked image. A blocked spill fails the result even when model checks succeed. Checks continue for diagnosis. The command must name the instrumented generate executable, common model flags and greedy sampling. Leave drafter switches for draft_args. Never force output IDs. Use strict with --adapt-swaps 0 or fast-adaptive with a positive --adapt-swaps. Leave room for limit plus width minus one generated tokens and specify the model-specific expert cache, profile and context arguments. Oracle tests pin the verify width with STRATA_SPEC_T_CYCLE. All standalone comparisons turn off suffix lookup and chaining. Both require identical IDs. Strict compares every FP32 bit, including signed zero. Set width to the verify width including the anchor, limit to at least 2 * width + 1 and choose a prompt that generates distinct tokens. Depth 0 through width minus one is exercised by oracle proposals and deliberate corruption. The ordinary drafter also has to offer tokens. The EOS fixture chooses an emitted ID and checks truncation at its first occurrence.
* Supply the full tokenizer vocabulary size, teacher_ids and the reference producer's identical reference_ids. The independent oracle file is raw little-endian FP32 with shape [len(teacher_ids)-1, vocab]. Row i predicts teacher_ids[i+1] given teacher_ids[:i+1]. Supply its SHA-256. The adapter starts a clean process per prefix, intentionally slow for exact comparisons. The diagnostic STRATA_GATE_ROWS file holds only rows for emitted tokens and is removed with the run scratch. Mean KL must be below 0.01 nat/token. Delta NLL is candidate minus reference. Top-k input cannot satisfy the full-width file check.
* Set the four server config paths to isolated upstream Terminal run configs. Use absolute paths inside them. A fresh loopback server starts for each phase and exits before the next. Alternatively replace any *_config with *_url pointing to a dedicated running server root without /v1. For authenticated endpoints set GATE_API_KEY in the environment. The solo profile must support session files and prefix reuse without batching. Managed servers use a temporary slot directory. For an existing server remove the reported session file after the check. The batch profile needs at least two slots, prefix reuse, and an active vector (upstream --control-vector-scaled, or a compatible --cvec / --ablate launcher). Use a sufficiently long projection_probe with reproducibly different greedy replies. Lack of observed overlap or an insensitive probe fails.
* Use cold, separate picture caches and real solid red and blue PNGs. The CPU fixture must actually fall back from the GPU reader and expose vision_note. The GPU reader must be elastic with an idle timeout shorter than unload_timeout_s. The checks use /metrics and the standalone reader's residency fields. An embedded reader without telemetry fails.
* Record a separate measured passport per cold or warm run, including actual device topology, model and quant hashes, context, power limit, memory peaks, acceptance fraction and speeds. These inputs come from the benchmark operator. The suite validates the fields and Git revision. Diagnostic logits capture is unsuitable for timing. Use a clean checkout. Every template mandates Vision, prompt cache, tools and thinking. The suite tests default thinking without an override before explicit on/off and budget requests. The 48 policy templates in configs/ampere-profiles are unqualified planning inputs. They make no claim that weights fit a card count or that every family implements the generate protocol.

## Product names

Edit brand/brand.json once and reconfigure. The internal binaries keep all their original names. The external source launcher is cli/<cli_prog> in the build directory. BRAND_LEGACY_ALIAS controls the cli/strata symlink in a fresh build. The Terminal launcher is a source checkout launcher. tools/packaging/package_terminal.py stages a manifest beside brand_names.py and keeps a compatibility launcher. The standalone package uses the same CLI name, tagline and palette. The repository slug is configured for tundra. Keep update_feed_url empty until independent releases and signing keys are ready. Set <PREFIX>UPDATE_TRUSTED_KEYS or STRATA_UPDATE_TRUSTED_KEYS to the JSON file of trusted public keys. Upstream verification remains in place and the additional key extends trust. Keep signing secrets outside the checkout. No upstream feed is used implicitly. The new environment spelling wins, even for zero. The engine receives both spellings. Internal protocols, namespaces, model filenames, legacy family executables and stable diagnostic prefixes stay compatible. Public build options are mirrored in the CMake cache. AMPERE_PROFILE itself stays independent of the brand.

### Flash-Next on sm_86

The CMake target passes the configured model shape to the audit. For
flash_next, downstream/gates/upstream-0243-flash-next-sm86.json replaces
13 complete translation unit records in the sm_86 reference. Other files
still require their original dependency hashes and signatures. The q4_lite
and sm_80 references are unchanged. Active kernels always require zero spills.

The 13 controls were compiled separately from Strata 5a390ff9c using
CUDA 12.8.93, Release, 86-real, line info and stock flash_next without the
adapter. Use the Ampere build overlay and capture launcher, leaving the
upstream CUDA sources and their headers untouched. For each named object,
verify the compiler receipt and SASS resources, hash its Ninja dependencies
and retain the demangled spill signatures with both byte counts. Never
derive new exceptions from a candidate build.

### Agnes-3.1-Flash on sm_86

For agnes_31_flash, downstream/gates/upstream-0243-agnes-31-flash-sm86.json
replaces the 5 upstream translation unit records whose transitive Ninja
dependencies switch from q4_lite.hpp to agnes_31_flash.hpp (fused_gr.cu,
iq_kernels.cu, verify_kernels.cu, prefill/moe_fused_iq.cu and
prefill/moe_fused_iq_q36.cu). Because agnes_31_flash shares q4_lite's
hidden, head and MoE dimensions, sm86_reference enforces that every
replaced TU matches the frozen upstream-0243-sm86.json spill signatures
and byte counts verbatim. All new Agnes, FROST, wide-router and cvec
kernels require zero spills.
