// On-device check of the NPU runtime: Q8_0 products through gufo::npu::Q8Gemm
// (the q8gemm design compiled at build time) against a double reference, one
// call and one batch of shapes. Exits 77 (skipped) without a usable NPU.
//
//   npu_device_test <design dir>                 correctness (default shapes)
//   npu_device_test <design dir> bench n k rows  one product: ms, TFLOPS,
//                                                Q8_0 weight-stream GB/s
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <random>
#include <string>
#include <vector>

#include "src/platform/npu/npu.hpp"
#include "src/platform/npu/q8_gemm.hpp"

namespace {

struct Matrix {
  int n, k;
  std::vector<std::int8_t> codes;
  std::vector<float> scales;
};

Matrix Random(int n, int k, std::mt19937& rng) {
  std::normal_distribution<float> nd;
  Matrix m{n, k, std::vector<std::int8_t>(std::size_t(n) * k),
           std::vector<float>(std::size_t(n) * k / 32)};
  for (auto& c : m.codes)
    c = std::int8_t(
        std::lround(std::fmax(-127.0f, std::fmin(127.0f, nd(rng) * 40.0f))));
  for (auto& d : m.scales)
    d = float(_Float16(0.001f * (1.0f + std::fabs(nd(rng)))));
  return m;
}

// Largest error relative to the largest reference value.
double Check(const Matrix& m, const std::vector<float>& x, int rows,
             const std::vector<float>& y) {
  double worst = 0, top = 0;
  for (int r = 0; r < rows; ++r)
    for (int j = 0; j < m.n; ++j) {
      double ref = 0;
      for (int c = 0; c < m.k; ++c)
        ref += double(x[std::size_t(r) * m.k + c]) *
               m.codes[std::size_t(j) * m.k + c] *
               m.scales[std::size_t(j) * (m.k / 32) + c / 32];
      worst = std::fmax(worst, std::fabs(ref - y[std::size_t(r) * m.n + j]));
      top = std::fmax(top, std::fabs(ref));
    }
  return worst / top;
}

}  // namespace

int Run(int argc, char** argv) {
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
  if (argc >= 6 && std::string(argv[2]) == "bench") {
    // bench n k rows [calls]: the time of one product (or `calls` products in
    // one batched Run, the way a block dispatch groups jobs), nothing else.
    // The GB/s column is the Q8_0 weight stream the design must sustain.
    const int n = std::atoi(argv[3]), k = std::atoi(argv[4]),
              rows = std::atoi(argv[5]);
    const int calls = argc >= 7 ? std::atoi(argv[6]) : 1;
    std::mt19937 rng(7);
    Matrix m = Random(n, k, rng);
    std::vector<float> x(std::size_t(rows) * k * calls, 1.0f),
        y(std::size_t(rows) * n * calls);
    const std::size_t arena = std::max<std::size_t>(
        160u << 20, std::size_t(n) * k * 34 / 32 + (1u << 24));
    auto bench = npu::Q8Gemm::Open(device, argv[1], arena);
    const int id = bench.Upload(m.n, m.k, m.codes, m.scales);
    std::vector<npu::Q8Gemm::Call> cs;
    for (int i = 0; i < calls; ++i)
      cs.push_back({id, x.data() + std::size_t(rows) * k * i, rows,
                    y.data() + std::size_t(rows) * n * i});
    auto run = [&] {
      if (calls == 1)
        bench.Run(id, x.data(), rows, y.data());
      else
        bench.Run(cs);
    };
    for (int i = 0; i < 3; ++i)
      run();
    const int reps = 20;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i)
      run();
    const double s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count() /
        reps;
    const double bytes = std::size_t(n) * k * 34.0 / 32.0 * calls;
    std::printf(
        "bench n %d k %d rows %d calls %d: %.3f ms, %.2f TFLOPS, %.1f GB/s\n",
        n, k, rows, calls, s * 1e3, 2.0 * n * k * rows * calls / s / 1e12,
        bytes / s / 1e9);
    return 0;
  }
  auto gemm = npu::Q8Gemm::Open(device, argv[1], std::size_t(160) << 20);
  std::mt19937 rng(7);
  std::normal_distribution<float> nd;
  struct Shape {
    int n, k, rows;
  };
  // Also K split over the streams (7680, 6144), several output parts in one
  // job (15360), K over several groups (40960), one row, and 9 to 16 rows.
  const Shape shapes[] = {{1024, 1024, 12}, {300, 2816, 5},   {5000, 512, 40},
                          {2048, 7680, 1},  {1000, 6144, 13}, {15360, 2048, 1},
                          {72, 40960, 2}};
  std::vector<Matrix> ms;
  std::vector<int> ids;
  std::vector<std::vector<float>> xs, ys;
  for (const auto& s : shapes) {
    ms.push_back(Random(s.n, s.k, rng));
    ids.push_back(gemm.Upload(s.n, s.k, ms.back().codes, ms.back().scales));
    xs.emplace_back(std::size_t(s.rows) * s.k);
    for (auto& v : xs.back())
      v = nd(rng);
    ys.emplace_back(std::size_t(s.rows) * s.n);
  }
  int failures = 0;
  // one product per call, then all three in one batch
  for (int batch = 0; batch < 2; ++batch) {
    if (batch) {
      std::vector<npu::Q8Gemm::Call> calls;
      for (std::size_t i = 0; i < ms.size(); ++i)
        calls.push_back({ids[i], xs[i].data(), shapes[i].rows, ys[i].data()});
      gemm.Run(calls);
    } else {
      for (std::size_t i = 0; i < ms.size(); ++i)
        gemm.Run(ids[i], xs[i].data(), shapes[i].rows, ys[i].data());
    }
    for (std::size_t i = 0; i < ms.size(); ++i) {
      const double err = Check(ms[i], xs[i], shapes[i].rows, ys[i]);
      std::printf("%s n %d k %d rows %d: relative error %.2e\n",
                  batch ? "batch" : "call", shapes[i].n, shapes[i].k,
                  shapes[i].rows, err);
      failures += err > 2e-4;
    }
  }
  return failures ? 1 : 0;
}

int main(int argc, char** argv) {
  try {
    return Run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "npu_device_test: %s\n", e.what());
    return 1;
  }
}
