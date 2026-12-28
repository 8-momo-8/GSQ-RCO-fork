#pragma once

#include <cstdint>

#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"

// Helpers shared by the NPU two-bank prefill path and ForwardBody's prepared
// whole-projection decode (executor_passes.cpp, executor_two_bank.cpp).

namespace gufo::models::qwen4exp::rocm {

/// NPU two-bank tuning switches (GUFO_NPU_TB_HILO / GUFO_NPU_TB_ATTN).
bool TbHiLoEnabled();
bool TbAttnEnabled();

/// Device table of staged C-buffer pointers for a prepared whole projection.
const std::uint8_t* const* MakeNpuWholeStreamTable(
    NpuGemm* npu, const int* c_ids, std::uint32_t groups, std::uint32_t slices,
    std::uint32_t table_slices, hipStream_t stream);

}  // namespace gufo::models::qwen4exp::rocm
