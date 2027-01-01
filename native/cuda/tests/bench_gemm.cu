// Standalone throughput benchmark for the hand written BF16 tensor-core GEMM.
//
//   build\bench_gemm.exe
//
// It runs the exact shapes of the DiT and the FlashDecoder and prints the
// achieved TFLOP/s, so the kernel can be tuned without running the whole
// 17 s pipeline.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "rcsr/common.hpp"
#include "rcsr/gemm.hpp"

using namespace rcsr;

namespace {

struct Shape {
  const char* name;
  int M, N, K;
};

// The shapes that dominate the B1 run, taken from the stage profiler.
const Shape kShapes[] = {
    {"dit_ffn_in  ", 7200, 14336, 3072},  {"dit_ffn_out ", 7200, 3072, 14336},
    {"dit_qkv     ", 7200, 9216, 3072},   {"dit_attn_out", 7200, 3072, 3072},
    {"dit_cross_q ", 7200, 3072, 3072},   {"dit_cross_o ", 7200, 3072, 3072},
    {"fd_q        ", 4800, 512, 512},     {"fd_ffn_gate ", 4800, 2048, 512},
    {"fd_ffn_up   ", 4800, 2048, 512},    {"fd_ffn_down ", 4800, 512, 2048},
    {"fd_refine_q ", 19200, 512, 512},    {"fd_refine_g ", 19200, 2048, 512},
};

void run(const Shape& s, cudaStream_t stream) {
  std::vector<uint16_t> ha((size_t)s.M * s.K, 0x3c00);
  std::vector<uint16_t> hb((size_t)s.N * s.K, 0x3c00);
  std::vector<uint16_t> hbias(s.N, 0);
  void *da, *db, *dbias, *dc;
  RCSR_CUDA_CHECK(cudaMalloc(&da, (size_t)s.M * s.K * 2));
  RCSR_CUDA_CHECK(cudaMalloc(&db, (size_t)s.N * s.K * 2));
  RCSR_CUDA_CHECK(cudaMalloc(&dbias, (size_t)s.N * 2));
  RCSR_CUDA_CHECK(cudaMalloc(&dc, (size_t)s.M * s.N * 2));
  RCSR_CUDA_CHECK(cudaMemcpy(da, ha.data(), (size_t)s.M * s.K * 2, cudaMemcpyHostToDevice));
  RCSR_CUDA_CHECK(cudaMemcpy(db, hb.data(), (size_t)s.N * s.K * 2, cudaMemcpyHostToDevice));
  RCSR_CUDA_CHECK(cudaMemcpy(dbias, hbias.data(), (size_t)s.N * 2, cudaMemcpyHostToDevice));

  for (int i = 0; i < 5; ++i) {
    gemm_nt(da, db, dbias, dc, s.M, s.N, s.K, GemmOut::BF16, GemmAct::NONE, stream);
  }
  RCSR_CUDA_CHECK(cudaStreamSynchronize(stream));
  RCSR_CUDA_CHECK(cudaGetLastError());

  cudaEvent_t ev0, ev1;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  const int iters = 50;
  cudaEventRecord(ev0, stream);
  for (int i = 0; i < iters; ++i) {
    gemm_nt(da, db, dbias, dc, s.M, s.N, s.K, GemmOut::BF16, GemmAct::NONE, stream);
  }
  cudaEventRecord(ev1, stream);
  RCSR_CUDA_CHECK(cudaStreamSynchronize(stream));
  float ms = 0.f;
  cudaEventElapsedTime(&ms, ev0, ev1);
  const double per_iter_ms = ms / iters;
  const double tflops = 2.0 * s.M * s.N * s.K / (per_iter_ms * 1e-3) / 1e12;
  printf("%s M=%6d N=%6d K=%6d  %8.3f ms  %7.2f TFLOP/s\n", s.name, s.M, s.N, s.K, per_iter_ms,
         tflops);

  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  cudaFree(da);
  cudaFree(db);
  cudaFree(dbias);
  cudaFree(dc);
}

}  // namespace

int main() {
  cudaStream_t stream;
  RCSR_CUDA_CHECK(cudaStreamCreate(&stream));
  for (const Shape& s : kShapes) run(s, stream);
  return 0;
}
