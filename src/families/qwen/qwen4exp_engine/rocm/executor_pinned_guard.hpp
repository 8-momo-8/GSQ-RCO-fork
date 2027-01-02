#pragma once

#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"

namespace gufo::models::qwen4exp::rocm {

// Both the target and the predictor stage their uploads in the same pinned
// buffers. A cancelled or throwing pass can still be reading those inputs or
// writing the mapped frontier. Successful passes already drain the stream.
struct Executor::PinnedInputGuard {
  const Executor* executor;
  hipStream_t stream;
  bool completed{false};
  ~PinnedInputGuard() {
    if (!completed) {
      if (executor->ple_pending_)
        (void)executor->WaitPle(nullptr);
      (void)executor->Synchronize(stream);
      // The next forward must not reuse this pass's deferred scratch.
      executor->defer_residual_ = false;
      executor->res_deferred_ = false;
      executor->moe_pending_ = false;
      executor->moe_pending_f32_ = false;
      executor->moe_vec_pending_ = false;
      executor->DropReadyQ8();
    }
  }
};

}  // namespace gufo::models::qwen4exp::rocm
