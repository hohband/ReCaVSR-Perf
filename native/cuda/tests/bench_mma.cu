// Measures the peak issue rate of the mma instruction on this device.
//
//   build\bench_mma.exe
//
// The kernel keeps two accumulators and a register resident fragment in a loop
// of independent mma instructions, so the measurement is the rate at which the
// tensor cores accept the instruction, not the rate of a memory bound loop.
//
// The number is the ceiling for the GEMM: a kernel that reaches it is limited
// by the tensor cores and not by anything else.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdio>

namespace {

constexpr int kAcc = 8;  // independent accumulators

__global__ __launch_bounds__(128) void mma_peak(float* out, int iters) {
  uint32_t af[4] = {0x3f803f80u, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u};
  uint32_t bf[2] = {0x3f803f80u, 0x3f803f80u};
  float acc[kAcc][4];
#pragma unroll
  for (int i = 0; i < kAcc; ++i) {
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[i][e] = 0.f;
  }

  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int i = 0; i < kAcc; ++i) {
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
          : "+f"(acc[i][0]), "+f"(acc[i][1]), "+f"(acc[i][2]), "+f"(acc[i][3])
          : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bf[0]), "r"(bf[1]));
    }
  }
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < kAcc; ++i) {
#pragma unroll
    for (int e = 0; e < 4; ++e) sum += acc[i][e];
  }
  if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = sum;
}

}  // namespace

int main() {
  float* d = nullptr;
  cudaMalloc(&d, sizeof(float));
  const int blocks = 170 * 4;  // fill the device
  const int iters = 2000;

  mma_peak<<<blocks, 128>>>(d, 10);
  cudaDeviceSynchronize();

  cudaEvent_t ev0, ev1;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  cudaEventRecord(ev0);
  mma_peak<<<blocks, 128>>>(d, iters);
  cudaEventRecord(ev1);
  cudaDeviceSynchronize();
  float ms = 0.f;
  cudaEventElapsedTime(&ms, ev0, ev1);

  // One mma.m16n8k16 does 16 * 8 * 16 * 2 flops.
  const double flops = 2.0 * 16.0 * 8.0 * 16.0;
  const double total = flops * blocks * 128.0 / 32.0 * iters * kAcc;
  printf("mma peak: %.3f ms  %.2f TFLOP/s\n", ms, total / (ms * 1e-3) / 1e12);
  return 0;
}
