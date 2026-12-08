// GSQ-RCO: the one entry the engine needs from gsq_iq_dense.hip.cpp.
#pragma once

#include <hip/hip_runtime.h>

// Dense IQ4_XS projection of 1-8 caller-quantized rows: out = W . X.
extern "C" int qwen4exp_mmq_iq4_xs_dense_vec_preq(const void* W,
                                                  const void* X_q8, float* out,
                                                  int M, int N, int K,
                                                  hipStream_t stream);
