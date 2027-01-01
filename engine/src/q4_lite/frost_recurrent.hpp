// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>

namespace tundra::frost {
// A prefix restoration may replace the state between windows. The canonical
// session image is the source for the first window following a discontinuity.
struct Recurrent {
    int64_t next=-1;
    // Packed Q8_1 verifier input or FP32 prompt input. GDN has QKV
    // and Z outputs, QSA has separate Q (with gates), K and V outputs.
    virtual void inputs(int layer,int rows,const void* x,bool packed,
                        float* a,float* b,float* c,void* stream)=0;
    virtual void restore(const float* state,int stride,void* stream)=0;
    virtual void step(int layer,int start,int end,const float* state,const float* h,
                      const float* gate,const float* beta,const float* z,float eps,
                      float* y,void* stream)=0;
    virtual void keep(const int* keep,void* stream)=0;
};
inline Recurrent* recurrent=nullptr;
} // namespace tundra::frost
