#pragma once

#include <cstdlib>

namespace gufo::models::qwen4exp::rocm {

/// GSQ-RCO: GUFO_STAGE_TIMES splits a wide pass's MoE region into its route
/// prologue and its two routed GEMMs, and a full-attention layer into its four
/// launches, so a region's time can be attributed to one launch. Serializing
/// like the region clock does.
inline bool OperatorTimesEnabled() {
  static const bool on = [] {
    const char* value = std::getenv("GUFO_STAGE_TIMES");
    return value != nullptr && std::atoi(value) != 0;
  }();
  return on;
}

}  // namespace gufo::models::qwen4exp::rocm
