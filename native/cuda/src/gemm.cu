#include "rcsr/gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "rcsr/common.hpp"

namespace rcsr {
namespace {

// ---------------------------------------------------------------------------
// PTX helpers for mma.m16n8k16 (bf16 inputs, fp32 accumulate).
// ---------------------------------------------------------------------------

__device__ __forceinline__ void mma_m16n8k16(float* d, const uint32_t* a,
                                             const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Loads one 16x16 row-major bf16 A fragment (8 values per thread).
__device__ __forceinline__ void load_a_frag(uint32_t* frag, const __nv_bfloat16* base,
                                             int ldm, int row, int col) {
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tig = lane & 3;
  const int r0 = row + group;
  const int c0 = col + tig * 2;
  const __nv_bfloat16* p0 = base + r0 * ldm + c0;
  const __nv_bfloat16* p1 = base + (r0 + 8) * ldm + c0;
  const __nv_bfloat16* p2 = base + r0 * ldm + c0 + 8;
  const __nv_bfloat16* p3 = base + (r0 + 8) * ldm + c0 + 8;
  frag[0] = *reinterpret_cast<const uint32_t*>(p0);
  frag[1] = *reinterpret_cast<const uint32_t*>(p1);
  frag[2] = *reinterpret_cast<const uint32_t*>(p2);
  frag[3] = *reinterpret_cast<const uint32_t*>(p3);
}

// Loads one 16x8 KxN col-major bf16 B fragment (4 values per thread).  The
// fragment element (k, n) lives at n * ldm + k inside the shared tile, which is
// exactly the [N][K] row-major layout used by PyTorch linear weights.
__device__ __forceinline__ void load_b_frag(uint32_t* frag, const __nv_bfloat16* base,
                                             int ldm, int row, int col) {
  const int lane = threadIdx.x & 31;
  const int group = lane >> 2;
  const int tig = lane & 3;
  const __nv_bfloat16* p0 = base + (col + group) * ldm + row + tig * 2;
  const __nv_bfloat16* p1 = base + (col + group) * ldm + row + tig * 2 + 8;
  frag[0] = *reinterpret_cast<const uint32_t*>(p0);
  frag[1] = *reinterpret_cast<const uint32_t*>(p1);
}

// ---------------------------------------------------------------------------
// Main kernel: 128x128x32 CTA tile, 8 warps, warp tile 64x32.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src));
}

// Zero-filling variant used for out-of-range rows (src-size 0 -> all zeros).
__device__ __forceinline__ void cp_async16_zero(void* dst, const void* src) {
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(s), "l"(src));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int kKeep>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kKeep));
}

constexpr int kBM = 128;
constexpr int kBN = 128;
constexpr int kBK = 32;
constexpr int kLda = kBK + 8;  // padding avoids shared memory bank conflicts
constexpr int kLdb = kBK + 8;
constexpr int kWarpsM = 2;
constexpr int kWarpsN = 4;
constexpr int kWarps = kWarpsM * kWarpsN;
constexpr int kThreads = kWarps * 32;
constexpr int kWarpM = kBM / kWarpsM;  // 64
constexpr int kWarpN = kBN / kWarpsN;  // 32
constexpr int kMFrag = kWarpM / 16;    // 4
constexpr int kNFrag = kWarpN / 8;     // 4
constexpr int kKFrag = kBK / 16;       // 2

// The reference stores the projection in BF16 before the activation runs, so
// the pre-activation is rounded to BF16 precision first.  Without the rounding
// the FFN drift grows to a percent per block.
template <GemmOut kOut>
__device__ __forceinline__ float act_input(float v) {
  if (kOut == GemmOut::BF16) return bf16_round_to_float(v);
  return v;
}

template <GemmOut kOut, GemmAct kAct>
__global__ __launch_bounds__(kThreads) void gemm_nt_kernel(
    const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ bias, void* __restrict__ C, int M, int N,
    int K) {
  extern __shared__ __nv_bfloat16 smem[];
  __nv_bfloat16* sA = smem;                   // [2][kBM][kLda]
  __nv_bfloat16* sB = smem + 2 * kBM * kLda;  // [2][kBN][kLdb]

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp / kWarpsN;
  const int warp_n = warp % kWarpsN;

  const int block_m = blockIdx.y * kBM;
  const int block_n = blockIdx.x * kBN;

  float acc[kMFrag][kNFrag][4];
#pragma unroll
  for (int i = 0; i < kMFrag; ++i)
#pragma unroll
    for (int j = 0; j < kNFrag; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

  uint32_t afrag[kMFrag][kKFrag][4];
  uint32_t bfrag[kNFrag][kKFrag][2];

  const int tiles = (K + kBK - 1) / kBK;

  auto issue_load = [&](int tile, int stage) {
    const int k0 = tile * kBK;
    __nv_bfloat16* dA = sA + stage * kBM * kLda;
    __nv_bfloat16* dB = sB + stage * kBN * kLdb;
    // 16-byte cp.async: 4 threads cover one 32-element row of the tile.
    for (int pass = 0; pass < 2; ++pass) {
      const int row = pass * 64 + (tid >> 2);
      const int col = (tid & 3) * 8;
      const int gm = block_m + row;
      const int gk = k0 + col;
      if (gm < M && gk + 8 <= K) {
        cp_async16(dA + row * kLda + col, A + (size_t)gm * K + gk);
      } else {
        cp_async16_zero(dA + row * kLda + col, A);
      }
      const int gn = block_n + row;
      if (gn < N && gk + 8 <= K) {
        cp_async16(dB + row * kLdb + col, B + (size_t)gn * K + gk);
      } else {
        cp_async16_zero(dB + row * kLdb + col, B);
      }
    }
    cp_async_commit();
  };

  issue_load(0, 0);

  for (int tile = 0; tile < tiles; ++tile) {
    const int stage = tile & 1;
    const int next_stage = stage ^ 1;
    if (tile + 1 < tiles) {
      issue_load(tile + 1, next_stage);
    }
    if (tile + 1 < tiles) {
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    const __nv_bfloat16* aStage = sA + stage * kBM * kLda;
    const __nv_bfloat16* bStage = sB + stage * kBN * kLdb;

#pragma unroll
    for (int kf = 0; kf < kKFrag; ++kf) {
#pragma unroll
      for (int i = 0; i < kMFrag; ++i) {
        load_a_frag(afrag[i][kf], aStage, kLda, warp_m * kWarpM + i * 16, kf * 16);
      }
#pragma unroll
      for (int j = 0; j < kNFrag; ++j) {
        load_b_frag(bfrag[j][kf], bStage, kLdb, kf * 16, warp_n * kWarpN + j * 8);
      }
#pragma unroll
      for (int i = 0; i < kMFrag; ++i) {
#pragma unroll
        for (int j = 0; j < kNFrag; ++j) {
          mma_m16n8k16(acc[i][j], afrag[i][kf], bfrag[j][kf]);
        }
      }
    }
    __syncthreads();
  }

  // --- epilogue ----------------------------------------------------------
  const int group = lane >> 2;
  const int tig = lane & 3;
  const int m_base = block_m + warp_m * kWarpM;
  const int n_base = block_n + warp_n * kWarpN;

#pragma unroll
  for (int i = 0; i < kMFrag; ++i) {
#pragma unroll
    for (int j = 0; j < kNFrag; ++j) {
      // mma.m16n8k16 accumulator layout (calibrated by
      // native/cuda/tests/calibrate_mma.cu):
      //   e0 -> (row = group,     col = tig*2)
      //   e1 -> (row = group,     col = tig*2 + 1)
      //   e2 -> (row = group + 8, col = tig*2)
      //   e3 -> (row = group + 8, col = tig*2 + 1)
      const int r_a = group;
      const int r_b = group + 8;
      const int c_a = tig * 2;
      const int c_b = tig * 2 + 1;

      float bias_a = 0.f;
      float bias_b = 0.f;
      if (bias != nullptr) {
        bias_a = bf16_to_float(
            *reinterpret_cast<const uint16_t*>(bias + n_base + j * 8 + c_a));
        bias_b = bf16_to_float(
            *reinterpret_cast<const uint16_t*>(bias + n_base + j * 8 + c_b));
      }

      float v0 = acc[i][j][0] + bias_a;
      float v1 = acc[i][j][1] + bias_b;
      float v2 = acc[i][j][2] + bias_a;
      float v3 = acc[i][j][3] + bias_b;

      if (kAct == GemmAct::GELU_TANH) {
        // The reference materialises the projection in BF16 before the
        // activation, so the pre-activation has to be rounded first.
        v0 = gelu_tanh(act_input<kOut>(v0));
        v1 = gelu_tanh(act_input<kOut>(v1));
        v2 = gelu_tanh(act_input<kOut>(v2));
        v3 = gelu_tanh(act_input<kOut>(v3));
      } else if (kAct == GemmAct::SILU) {
        v0 = silu(act_input<kOut>(v0));
        v1 = silu(act_input<kOut>(v1));
        v2 = silu(act_input<kOut>(v2));
        v3 = silu(act_input<kOut>(v3));
      }

      const int m_a = m_base + i * 16 + r_a;
      const int m_b = m_base + i * 16 + r_b;
      const int n_a = n_base + j * 8 + c_a;
      const int n_b = n_base + j * 8 + c_b;

      if (kOut == GemmOut::BF16) {
        __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(C);
        if (m_a < M && n_a + 1 < N) {
          __nv_bfloat162 packed = __floats2bfloat162_rn(v0, v1);
          *reinterpret_cast<__nv_bfloat162*>(out + (size_t)m_a * N + n_a) = packed;
        }
        if (m_b < M && n_a + 1 < N) {
          __nv_bfloat162 packed = __floats2bfloat162_rn(v2, v3);
          *reinterpret_cast<__nv_bfloat162*>(out + (size_t)m_b * N + n_a) = packed;
        }
      } else {
        float* out = reinterpret_cast<float*>(C);
        if (m_a < M && n_a + 1 < N) {
          out[(size_t)m_a * N + n_a] = v0;
          out[(size_t)m_a * N + n_a + 1] = v1;
        }
        if (m_b < M && n_a + 1 < N) {
          out[(size_t)m_b * N + n_a] = v2;
          out[(size_t)m_b * N + n_a + 1] = v3;
        }
      }
    }
  }
}

}  // namespace

void gemm_nt(const void* a, const void* b, const void* bias, void* c, int M, int N,
             int K, GemmOut out, GemmAct act, cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  dim3 grid((N + kBN - 1) / kBN, (M + kBM - 1) / kBM);
  size_t smem = (size_t)(2 * kBM * kLda + 2 * kBN * kLdb) * sizeof(__nv_bfloat16);
  const __nv_bfloat16* A = reinterpret_cast<const __nv_bfloat16*>(a);
  const __nv_bfloat16* B = reinterpret_cast<const __nv_bfloat16*>(b);
  const __nv_bfloat16* biasp = reinterpret_cast<const __nv_bfloat16*>(bias);
#define RCSR_LAUNCH(OUT, ACT)                                          \
  gemm_nt_kernel<OUT, ACT>                                            \
      <<<grid, kThreads, smem, stream>>>(A, B, biasp, c, M, N, K)
  if (out == GemmOut::BF16) {
    switch (act) {
      case GemmAct::NONE:
        RCSR_LAUNCH(GemmOut::BF16, GemmAct::NONE);
        break;
      case GemmAct::GELU_TANH:
        RCSR_LAUNCH(GemmOut::BF16, GemmAct::GELU_TANH);
        break;
      case GemmAct::SILU:
        RCSR_LAUNCH(GemmOut::BF16, GemmAct::SILU);
        break;
    }
  } else {
    switch (act) {
      case GemmAct::NONE:
        RCSR_LAUNCH(GemmOut::FP32, GemmAct::NONE);
        break;
      case GemmAct::GELU_TANH:
        RCSR_LAUNCH(GemmOut::FP32, GemmAct::GELU_TANH);
        break;
      case GemmAct::SILU:
        RCSR_LAUNCH(GemmOut::FP32, GemmAct::SILU);
        break;
    }
  }
#undef RCSR_LAUNCH
}

}  // namespace rcsr
