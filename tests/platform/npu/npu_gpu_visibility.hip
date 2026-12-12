// Can a HIP kernel read and write an NPU buffer object? The qwen4 hybrid
// plan (GPU projections, NPU GDN scan) needs both engines to see the same
// rows without a host bounce, so this checks a mapped xrt::bo from a kernel
// in both Memory groups. Exits 77 (skipped) without a usable NPU.
//
//   npu_gpu_visibility_test <design dir with q8gemm.xclbin>
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "src/platform/npu/npu.hpp"

namespace {

__global__ void ReadSum(const float* p, int n, float* out) {
  float s = 0.0f;
  for (int i = 0; i < n; ++i) s += p[i];
  *out = s;
}

__global__ void WritePattern(float* p, int n, float v) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = v;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2)
    return 2;
  namespace npu = gufo::npu;
  if (npu::ProbeDevices().empty()) {
    std::puts("SKIP: no XDNA NPU");
    return 77;
  }
  npu::Device device;
  try {
    device = npu::Device::Open();
  } catch (const npu::Error& e) {
    std::printf("SKIP: %s\n", e.what());
    return 77;
  }
  auto program = std::make_shared<npu::Program>(
      npu::Program::Load(device, std::filesystem::path(argv[1]) / "q8gemm.xclbin"));

  constexpr int n = 1024;
  float* d_out = nullptr;
  if (hipMalloc(&d_out, sizeof(float)) != hipSuccess) {
    std::puts("SKIP: no hipMalloc");
    return 77;
  }
  const float want = float(n * (n - 1) / 2);
  int failures = 0;
  const std::vector<std::pair<const char*, npu::Memory>> kinds{
      {"host_only", npu::Memory::kHostOnly},
      {"cacheable", npu::Memory::kCacheable},
  };
  const char* filter = argc >= 3 ? argv[2] : nullptr;
  const char* mode = argc >= 4 ? argv[3] : "plain";
  for (const auto& [name, mem] : kinds) {
    if (filter && std::string(filter) != name)
      continue;
    std::setbuf(stdout, nullptr);
    std::printf("trying %s/%s ... ", name, mode);
    auto buf = program->Allocate(std::size_t(n) * sizeof(float), 4, mem);
    float* p = reinterpret_cast<float*>(buf.data());
    for (int i = 0; i < n; ++i)
      p[i] = float(i);
    buf.ToDevice();
    if (std::string(mode) == "prefetch") {
      const hipError_t e = hipMemPrefetchAsync(p, std::size_t(n) * 4, 0, 0);
      std::printf("prefetch:%s ", hipSuccess == e ? "ok" : hipGetErrorString(e));
    } else if (std::string(mode) == "readmostly") {
      const hipError_t e =
          hipMemAdvise(p, std::size_t(n) * 4, hipMemAdviseSetReadMostly, 0);
      std::printf("advise:%s ", hipSuccess == e ? "ok" : hipGetErrorString(e));
    } else if (std::string(mode) == "accessedby") {
      const hipError_t e =
          hipMemAdvise(p, std::size_t(n) * 4, hipMemAdviseSetAccessedBy, 0);
      std::printf("advise:%s ", hipSuccess == e ? "ok" : hipGetErrorString(e));
    }
    if (std::string(mode) == "memcpy") {
      // Copy-engine visibility + steady-state rate: NPU BO <-> hipMalloc in
      // queued bursts (no per-transfer sync), the way a row bounce would run.
      constexpr std::size_t kBytes = 16u << 20;
      constexpr int kCount = 16;
      auto big = program->Allocate(kBytes, 4, mem);
      float* pb = reinterpret_cast<float*>(big.data());
      for (std::size_t i = 0; i < kBytes / 4; ++i)
        pb[i] = float(i & 1023);
      big.ToDevice();
      float* g = nullptr;
      if (hipMalloc(&g, kBytes) != hipSuccess) {
        std::printf("hipMalloc FAIL\n");
        ++failures;
        continue;
      }
      const std::size_t total = kBytes * kCount;
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < kCount; ++i)
        hipMemcpyAsync(g, pb, kBytes, hipMemcpyDefault);
      hipDeviceSynchronize();
      const double d2h = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - t0).count();
      const bool fwd_ok = g[0] == 0.0f && g[1] == 1.0f;
      const auto t1 = std::chrono::steady_clock::now();
      for (int i = 0; i < kCount; ++i)
        hipMemcpyAsync(pb, g, kBytes, hipMemcpyDefault);
      hipDeviceSynchronize();
      const double h2d = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - t1).count();
      big.FromDevice();
      const bool bwd_ok = pb[1023] == 1023.0f;
      std::printf("burst bo->gpu %.1f GB/s (%s), gpu->bo %.1f GB/s (%s)\n",
                  total / d2h / 1e9, fwd_ok ? "ok" : "FAIL",
                  total / h2d / 1e9, bwd_ok ? "ok" : "FAIL");
      failures += !fwd_ok + !bwd_ok;
      continue;
    }
    ReadSum<<<1, 1>>>(p, n, d_out);
    if (hipDeviceSynchronize() != hipSuccess) {
      std::printf("%s: gpu-reads ERROR (%s)\n", name,
                  hipGetErrorString(hipGetLastError()));
      ++failures;
      continue;
    }
    float got = -1.0f;
    hipMemcpy(&got, d_out, sizeof(float), hipMemcpyDeviceToHost);
    const bool read_ok = got == want;
    WritePattern<<<4, 256>>>(p, n, 7.0f);
    hipDeviceSynchronize();
    buf.FromDevice();
    const bool write_ok = p[0] == 7.0f && p[n - 1] == 7.0f;
    std::printf("gpu-reads %s (%.1f vs %.1f), gpu-writes %s\n",
                read_ok ? "ok" : "FAIL", got, want, write_ok ? "ok" : "FAIL");
    failures += !read_ok + !write_ok;
  }
  return failures ? 1 : 0;
}