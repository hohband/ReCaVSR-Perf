// PTX helpers for mma.m16n8k16 (bf16 inputs, fp32 accumulate).
//
// The fragment layouts follow the PTX ISA for the m16n8k16 shape:
//   A (16x16, row major): thread t holds the pairs
//     a0,a1 -> row group,     col tig*2 + {0,1}
//     a2,a3 -> row group + 8, col tig*2 + {0,1}
//     a4,a5 -> row group,     col tig*2 + 8 + {0,1}
//     a6,a7 -> row group + 8, col tig*2 + 8 + {0,1}
//   B (16x8, col major): thread t holds the pairs
//     b0,b1 -> col group,     row tig*2 + {0,1}
//     b2,b3 -> col group + 8, row tig*2 + {0,1}
//   C/D (16x8): thread t holds
//     c0,c1 -> row group,     col tig*2 + {0,1}
//     c2,c3 -> row group + 8, col tig*2 + {0,1}
// with group = lane / 4 and tig = lane % 4.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace rcsr {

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
// exactly the [N][K] row-major layout.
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

}  // namespace rcsr
