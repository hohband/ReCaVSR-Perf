#include "kernels.cuh"

extern "C" void gemm_api(
    const BF16* A, const BF16* B, const BF16* bias, BF16* C,
    int M, int N, int K, int activation, cudaStream_t stream) {
    gemm(A, B, bias, C, M, N, K, activation, stream);
}
