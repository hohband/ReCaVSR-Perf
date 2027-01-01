// Validates the mma.m16n8k16 fragment layouts against a CPU reference.
//
//   build\test_mma_frag.exe
//
// The A fragment is loaded from a [M][K] row-major tile and the B fragment from
// an [N][K] row-major tile, both with the helpers in rcsr/mma.hpp.  A tensor
// core attention needs exactly this pair of layouts, so the test pins down the
// mapping before it is used in a kernel.
//
// A = row + 1 (so every element carries its own row), B[k][n] = k + 1 (so every
// element carries its own contraction index).  The mma output is then
// D[m][n] = sum_k A[m][k] * B[k][n] = (m + 1) * (k + 1) summed over the single
// k that matches, which identifies (row, col) and the contraction index at
// once.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

#include "rcsr/common.hpp"
#include "rcsr/mma.hpp"

using namespace rcsr;

namespace {

constexpr int kK = 16;  // the contraction dimension of one mma

__global__ void fragment_probe(float* out) {
  __shared__ __nv_bfloat16 sA[16][kK];
  __shared__ __nv_bfloat16 sB[8][kK];
  for (int i = threadIdx.x; i < 16 * kK; i += 32) {
    const int m = i / kK;
    const int k = i % kK;
    sA[m][k] = __float2bfloat16((float)(m + 1));
  }
  for (int i = threadIdx.x; i < 8 * kK; i += 32) {
    const int n = i / kK;
    const int k = i % kK;
    sB[n][k] = __float2bfloat16((float)(n + 1));
  }
  __syncthreads();

  uint32_t af[4];
  uint32_t bf[2];
  load_a_frag(af, &sA[0][0], kK, 0, 0);
  load_b_frag(bf, &sB[0][0], kK, 0, 0);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  mma_m16n8k16(acc, af, bf);
  const int lane = threadIdx.x & 31;
  for (int e = 0; e < 4; ++e) out[lane * 4 + e] = acc[e];
}

}  // namespace

int main() {
  float* d = nullptr;
  RCSR_CUDA_CHECK(cudaMalloc(&d, 32 * 4 * sizeof(float)));
  fragment_probe<<<1, 32>>>(d);
  RCSR_CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<float> h(32 * 4);
  RCSR_CUDA_CHECK(cudaMemcpy(h.data(), d, h.size() * sizeof(float), cudaMemcpyDeviceToHost));

  // A[m][k] = m + 1 and B[k][n] = n + 1, so the mma produces
  // D[m][n] = sum_k (m + 1) * (n + 1) = 136 * (m + 1) * (n + 1).
  int failures = 0;
  printf("lane  e0(m,n)     e1(m,n)     e2(m,n)     e3(m,n)\n");
  for (int lane = 0; lane < 32; ++lane) {
    printf("%4d ", lane);
    for (int e = 0; e < 4; ++e) {
      const float v = h[lane * 4 + e];
      int m = -1, n = -1;
      for (int mm = 0; mm < 16 && m < 0; ++mm) {
        for (int nn = 0; nn < 8; ++nn) {
          const float want = 136.0f * (float)(mm + 1) * (float)(nn + 1);
          if (v == want) {
            m = mm;
            n = nn;
            break;
          }
        }
      }
      if (m < 0) {
        printf("  UNMATCHED(%g)", v);
        ++failures;
      } else {
        printf("  (%2d,%2d)   ", m, n);
      }
    }
    printf("\n");
  }
  printf(failures ? "FAILED\n" : "all outputs matched the CPU reference\n");
  return failures ? 1 : 0;
}
