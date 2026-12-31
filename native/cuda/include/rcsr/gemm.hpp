// BF16 tensor-core GEMM used by every linear stage of the native executor.
//
//   C[M,N] = A[M,K] * B[N,K]^T (+ bias[N])
//
// A and B are row-major BF16 (the layout PyTorch uses for nn.Linear weights), so
// the multiplication is the tensor-core friendly "NT" form: both operands are
// contiguous along K.  Accumulation is FP32 inside the MMA.
//
// No cuBLAS / cuBLASLt / cuDNN is used; the kernels below are hand written PTX
// mma.m16n8k16 with double buffered shared memory.
#pragma once

#include <cuda_runtime.h>

namespace rcsr {

enum class GemmOut { BF16, FP32 };
enum class GemmAct { NONE, GELU_TANH, SILU };

// bias may be nullptr; when present it is BF16 with N elements.
void gemm_nt(const void* a, const void* b, const void* bias, void* c, int M, int N,
             int K, GemmOut out, GemmAct act, cudaStream_t stream);

}  // namespace rcsr
