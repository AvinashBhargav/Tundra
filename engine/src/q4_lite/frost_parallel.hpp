// SPDX-License-Identifier: MIT
#pragma once
#include "strata/quant/frost.hpp"
namespace tundra::frost {
// GGUF validation still requires the complete FF=512 in pair().
constexpr bool local_pair(int g, int d, int64_t n, int64_t f) {
  return pair(g,d,n,512) && (f==512 || f==256 || f==128);
}
inline bool tp2 = false;
inline bool hybrid = false;
inline bool stage_peer = false;
inline bool force_host = false;
// A watchdog or a device without a usable spin mapping needs a pipeline.
constexpr bool select_pairs(bool allow_spin, bool peer, bool mapped) {
  return allow_spin && (peer || mapped);
}
// Allow for the resident FP32 journal, vocabulary, draft graph and KV.
// All ranks use the smallest eligible tile. Manual reserves stay conservative.
constexpr int prompt_rows(int64_t free_mib, bool reserve, bool hybrid) {
  if (reserve || free_mib < (hybrid ? 12288 : 17408)) return 2048;
  return free_mib >= (hybrid ? 14336 : 19456) ? 8192 : 4096;
}
}

#include <cstdlib>
#include <memory>
#include <string>

namespace strata::kernels { struct BitplaneHeadHandle; }
namespace strata::core { class ExpertCache; struct QsaState; }
namespace tundra::frost {
// Installed only for the full-resident native runner. Non-CUDA builds do
// not depend on the CUDA implementation.
inline bool option(const char* name) {
  const char* p = std::getenv(name);
  return p && std::atoi(p) != 0;
}
// Splitting the KV cache keeps the default 256K plan within the memory
// budget. Full mixer replicas are an explicit throughput experiment.
inline bool local_attention() {
  if (!tp2) return false;
  const char* p = std::getenv("TUNDRA_TP_SHARD_MIXER");
  return !(p && p[0]=='0' && !p[1]);
}
struct Parallel {
  bool mixer = local_attention();
  virtual ~Parallel() = default;
  virtual void candidates(const void* a, const void* b, int type, int vocab,
                          const void* x, float* y, int rows, void* stream,
                          strata::kernels::BitplaneHeadHandle* const* greedy) = 0;
  virtual bool peer_enabled() const = 0;
  virtual void check_faults() = 0;
};
inline Parallel* active = nullptr;
inline Parallel* first_stage = nullptr;
inline Parallel* group_for(int64_t begin) {
  return begin == 0 && first_stage ? first_stage : active;
}
std::unique_ptr<Parallel> load_parallel(const std::string& gguf,
                                       strata::core::ExpertCache& cache, int64_t context, int rows, int begin, int end, int device);
}
