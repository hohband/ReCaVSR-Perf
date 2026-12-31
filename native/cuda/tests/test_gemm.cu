// Standalone correctness test for the hand written BF16 tensor-core GEMM.
//
//   build\\test_gemm.exe <M> <N> <K> [seed]
//
// Compares the kernel against a double precision CPU reference and prints the
// maximum absolute / relative error.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "rcsr/common.hpp"
#include "rcsr/gemm.hpp"

using namespace rcsr;

static float bf16_round(float v) {
  __nv_bfloat16 h = __float2bfloat16(v);
  return __bfloat162float(h);
}

int main(int argc, char** argv) {
  int M = argc > 1 ? atoi(argv[1]) : 256;
  int N = argc > 2 ? atoi(argv[2]) : 256;
  int K = argc > 3 ? atoi(argv[3]) : 128;
  unsigned seed = argc > 4 ? (unsigned)atoi(argv[4]) : 1234u;

  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> a(M * K), b(N * K), bias(N);
  std::vector<uint16_t> ha(M * K), hb(N * K), hbias(N);
  for (size_t i = 0; i < a.size(); ++i) {
    a[i] = dist(rng);
    ha[i] = float_to_bf16_rn(a[i]);
  }
  for (size_t i = 0; i < b.size(); ++i) {
    b[i] = dist(rng);
    hb[i] = float_to_bf16_rn(b[i]);
  }
  for (size_t i = 0; i < bias.size(); ++i) {
    bias[i] = dist(rng);
    hbias[i] = float_to_bf16_rn(bias[i]);
  }

  // Reference in double precision using the *rounded* bf16 inputs.
  std::vector<float> ref(M * N);
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      double acc = 0.0;
      for (int k = 0; k < K; ++k) {
        acc += (double)bf16_to_float(ha[(size_t)m * K + k]) *
               (double)bf16_to_float(hb[(size_t)n * K + k]);
      }
      ref[(size_t)m * N + n] = (float)acc + bf16_to_float(hbias[n]);
    }
  }

  void *da, *db, *dbias, *dc;
  RCSR_CUDA_CHECK(cudaMalloc(&da, (size_t)M * K * 2));
  RCSR_CUDA_CHECK(cudaMalloc(&db, (size_t)N * K * 2));
  RCSR_CUDA_CHECK(cudaMalloc(&dbias, (size_t)N * 2));
  RCSR_CUDA_CHECK(cudaMalloc(&dc, (size_t)M * N * 2));
  RCSR_CUDA_CHECK(cudaMemcpy(da, ha.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice));
  RCSR_CUDA_CHECK(cudaMemcpy(db, hb.data(), (size_t)N * K * 2, cudaMemcpyHostToDevice));
  RCSR_CUDA_CHECK(cudaMemcpy(dbias, hbias.data(), (size_t)N * 2, cudaMemcpyHostToDevice));

  cudaStream_t stream;
  RCSR_CUDA_CHECK(cudaStreamCreate(&stream));
  gemm_nt(da, db, dbias, dc, M, N, K, GemmOut::BF16, GemmAct::NONE, stream);
  RCSR_CUDA_CHECK(cudaStreamSynchronize(stream));
  RCSR_CUDA_CHECK(cudaGetLastError());

  std::vector<uint16_t> out((size_t)M * N);
  RCSR_CUDA_CHECK(cudaMemcpy(out.data(), dc, (size_t)M * N * 2, cudaMemcpyDeviceToHost));

  double max_abs = 0.0, max_rel = 0.0, sum_sq = 0.0, ref_sq = 0.0;
  size_t worst = 0;
  for (size_t i = 0; i < out.size(); ++i) {
    float got = bf16_to_float(out[i]);
    float want = ref[i];
    double d = std::fabs((double)got - (double)want);
    if (d > max_abs) {
      max_abs = d;
      worst = i;
    }
    double denom = std::fabs((double)want) + 1e-6;
    max_rel = std::max(max_rel, d / denom);
    sum_sq += d * d;
    ref_sq += (double)want * (double)want;
  }
  double rmse = std::sqrt(sum_sq / (double)out.size());
  double rel_rmse = rmse / (std::sqrt(ref_sq / (double)out.size()) + 1e-12);

  printf("M=%d N=%d K=%d\n", M, N, K);
  printf("max_abs=%.6f  max_rel=%.6f  rmse=%.6f  rel_rmse=%.6f\n", max_abs, max_rel,
         rmse, rel_rmse);
  printf("worst index %zu (row %zu col %zu) got=%.6f want=%.6f\n", worst, worst / N,
         worst % N, bf16_to_float(out[worst]), ref[worst]);
  bool ok = rel_rmse < 0.02;

  // Throughput probe.
  cudaEvent_t ev0, ev1;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  for (int i = 0; i < 3; ++i) {
    gemm_nt(da, db, dbias, dc, M, N, K, GemmOut::BF16, GemmAct::NONE, stream);
  }
  cudaStreamSynchronize(stream);
  cudaEventRecord(ev0, stream);
  const int iters = 20;
  for (int i = 0; i < iters; ++i) {
    gemm_nt(da, db, dbias, dc, M, N, K, GemmOut::BF16, GemmAct::NONE, stream);
  }
  cudaEventRecord(ev1, stream);
  cudaStreamSynchronize(stream);
  float ms = 0.f;
  cudaEventElapsedTime(&ms, ev0, ev1);
  double per_iter_ms = ms / iters;
  double tflops = 2.0 * M * N * K / (per_iter_ms * 1e-3) / 1e12;
  printf("perf: %.4f ms/iter  %.2f TFLOP/s\n", per_iter_ms, tflops);

  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
