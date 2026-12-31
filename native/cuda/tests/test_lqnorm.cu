// Standalone correctness test for the LQ channel RMS norm + SiLU kernel.
//
//   build\test_lqnorm.exe [channels] [positions]
//
// The kernel normalises every position over its channel axis and applies a
// SiLU, mirroring recavsr_infer/models/lq_proj.py::ChannelRMSNorm3d.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "rcsr/common.hpp"
#include "rcsr/model.hpp"

using namespace rcsr;

int main(int argc, char** argv) {
  const int channels = argc > 1 ? atoi(argv[1]) : 2048;
  const int positions = argc > 2 ? atoi(argv[2]) : 4;
  const float eps = 1e-6f;

  std::mt19937 rng(7u);
  std::uniform_real_distribution<float> dist(-4.0f, 4.0f);

  std::vector<float> x((size_t)positions * channels);
  for (auto& v : x) v = dist(rng);
  std::vector<float> w(channels, 1.0f);
  // A non-trivial weight catches a mis-addressed weight tensor.
  for (int c = 0; c < channels; ++c) w[c] = 0.5f + 0.5f * std::sin(0.01f * c);

  void *dx, *dw;
  RCSR_CUDA_CHECK(cudaMalloc(&dx, x.size() * 2));
  RCSR_CUDA_CHECK(cudaMalloc(&dw, w.size() * 2));
  {
    std::vector<uint16_t> hx(x.size()), hw(w.size());
    for (size_t i = 0; i < x.size(); ++i) hx[i] = float_to_bf16_rn(x[i]);
    for (size_t i = 0; i < w.size(); ++i) hw[i] = float_to_bf16_rn(w[i]);
    RCSR_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    RCSR_CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
  }

  cudaStream_t stream;
  RCSR_CUDA_CHECK(cudaStreamCreate(&stream));
  lq_channel_norm_silu(dx, positions, channels, dw, eps, stream);
  RCSR_CUDA_CHECK(cudaStreamSynchronize(stream));
  RCSR_CUDA_CHECK(cudaGetLastError());

  std::vector<uint16_t> out(x.size());
  RCSR_CUDA_CHECK(cudaMemcpy(out.data(), dx, out.size() * 2, cudaMemcpyDeviceToHost));

  double max_abs = 0.0, sum_sq = 0.0, ref_sq = 0.0;
  for (int p = 0; p < positions; ++p) {
    double sumsq = 0.0;
    for (int c = 0; c < channels; ++c) {
      float v = bf16_to_float(float_to_bf16_rn(x[(size_t)p * channels + c]));
      sumsq += (double)v * v;
    }
    const float inv = 1.0f / std::sqrt((float)(sumsq / channels) + eps);
    for (int c = 0; c < channels; ++c) {
      float v = bf16_to_float(float_to_bf16_rn(x[(size_t)p * channels + c]));
      float n = bf16_to_float(float_to_bf16_rn(v * inv * bf16_to_float(float_to_bf16_rn(w[c]))));
      const float want = n / (1.0f + std::exp(-n));
      const float got = bf16_to_float(out[(size_t)p * channels + c]);
      const double d = std::fabs((double)got - (double)want);
      max_abs = std::max(max_abs, d);
      sum_sq += d * d;
      ref_sq += (double)want * want;
    }
  }
  const double rmse = std::sqrt(sum_sq / (double)out.size());
  const double rel = rmse / (std::sqrt(ref_sq / (double)out.size()) + 1e-12);
  printf("channels=%d positions=%d max_abs=%.6e rel_rmse=%.6e\n", channels, positions, max_abs, rel);
  printf("first 8 got: ");
  for (int c = 0; c < 8; ++c) printf("%.5f ", bf16_to_float(out[c]));
  printf("\n");
  const bool ok = rel < 0.02;
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
