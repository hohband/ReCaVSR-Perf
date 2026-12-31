// Determines the exact register -> (row, col) mapping of mma.m16n8k16 for the
// fragment layouts used by the GEMM.  A = I16 (identity), B[k][n] = (k+1)*(n+1)
// so every output element encodes its own (row, col).

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

namespace {

constexpr int kLda = 32 + 8;
constexpr int kLdb = 32 + 8;

__device__ __forceinline__ void mma_m16n8k16(float* d, const uint32_t* a,
                                             const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void load_a_frag(uint32_t* frag, const __nv_bfloat16* base,
                                             int ldm, int row, int col) {
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tig = lane & 3;
  const int r0 = row + group;
  const int c0 = col + tig * 2;
  frag[0] = *reinterpret_cast<const uint32_t*>(base + r0 * ldm + c0);
  frag[1] = *reinterpret_cast<const uint32_t*>(base + (r0 + 8) * ldm + c0);
  frag[2] = *reinterpret_cast<const uint32_t*>(base + r0 * ldm + c0 + 8);
  frag[3] = *reinterpret_cast<const uint32_t*>(base + (r0 + 8) * ldm + c0 + 8);
}

__device__ __forceinline__ void load_b_frag(uint32_t* frag, const __nv_bfloat16* base,
                                             int ldm, int row, int col) {
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tig = lane & 3;
  frag[0] = *reinterpret_cast<const uint32_t*>(base + (col + group) * ldm + row + tig * 2);
  frag[1] = *reinterpret_cast<const uint32_t*>(base + (col + group) * ldm + row + tig * 2 + 8);
}

__global__ void calibrate(float* out) {
  __shared__ __nv_bfloat16 sA[16 * kLda];
  __shared__ __nv_bfloat16 sB[16 * kLdb];
  for (int i = threadIdx.x; i < 16 * 16; i += 32) {
    const int m = i / 16, k = i % 16;
    sA[m * kLda + k] = __float2bfloat16(m == k ? 1.0f : 0.0f);
  }
  for (int i = threadIdx.x; i < 16 * 8; i += 32) {
    const int k = i / 8, n = i % 8;
    sB[n * kLdb + k] = __float2bfloat16(k * 8 + n + 1);
  }
  __syncthreads();

  uint32_t af[4], bf[2];
  load_a_frag(af, sA, kLda, 0, 0);
  load_b_frag(bf, sB, kLdb, 0, 0);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  mma_m16n8k16(acc, af, bf);
  const int lane = threadIdx.x & 31;
  for (int e = 0; e < 4; ++e) {
    out[lane * 4 + e] = acc[e];
  }
}

}  // namespace

int main() {
  float* d = nullptr;
  cudaMalloc(&d, 32 * 4 * sizeof(float));
  calibrate<<<1, 32>>>(d);
  cudaDeviceSynchronize();
  std::vector<float> h(32 * 4);
  cudaMemcpy(h.data(), d, h.size() * sizeof(float), cudaMemcpyDeviceToHost);
  printf("lane  e0(row,col)  e1(row,col)  e2(row,col)  e3(row,col)\n");
  for (int lane = 0; lane < 32; ++lane) {
    printf("%4d ", lane);
    for (int e = 0; e < 4; ++e) {
      float v = h[lane * 4 + e];
      int code = (int)(v + 0.5f) - 1;
      int row = code / 8;
      int col = code % 8;
      printf("  (%2d,%2d)      ", row, col);
    }
    printf("\n");
  }
  return 0;
}
