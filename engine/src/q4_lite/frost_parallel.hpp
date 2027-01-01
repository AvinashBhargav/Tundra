// SPDX-License-Identifier: MIT
#pragma once
#include "strata/quant/frost.hpp"
namespace tundra::frost {
// GGUF validation still requires the complete FF=512 in pair().
constexpr bool local_pair(int g, int d, int64_t n, int64_t f) {
  return pair(g,d,n,512) && (f==512 || f==256 || f==128);
}
inline bool tp2 = false;
}

#include <cstdlib>
#include <memory>
#include <string>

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
  virtual void append(int layer, int rows, const strata::core::QsaState& state,
                      const float* k, const float* v, int stride, const int* step, void* stream) = 0;
  virtual void attend(int layer, int rows, const strata::core::QsaState& state,
                      const float* q, const float* qg, const int* ids, const int* step, int cap,
                      float* y, void* stream, bool prompt) = 0;
  bool mixer = local_attention();
  virtual void project(int l, int rows, const void* x, int stride, bool bf16,
                       float* y, void* stream, bool prompt) = 0;
  virtual ~Parallel() = default;
  virtual void ffn(int layer, int n, const float* x, const int* ids, const float* weights,
                   const uint16_t* gate, float* y, void* stream, bool prompt) = 0;
  virtual void candidates(const void* a, const void* b, int type, int vocab,
                          const void* x, float* y, int rows, void* stream) = 0;
  virtual bool peer_enabled() const = 0;
  virtual void check_faults() = 0;
};
inline Parallel* active = nullptr;
std::unique_ptr<Parallel> load_parallel(const std::string& gguf,
                                       strata::core::ExpertCache& cache, int64_t context);
}
