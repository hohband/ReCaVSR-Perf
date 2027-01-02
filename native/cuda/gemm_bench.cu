#include "kernels.cuh"

#include <chrono>
#include <cstdio>
#include <vector>

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
    const int shapes[][3] = {
        {7200, 3072, 3072}, {2400, 3072, 3072},
        {7200, 9216, 3072}, {2400, 9216, 3072},
        {7200, 14336, 3072}, {2400, 14336, 3072},
        {7200, 3072, 14336}, {2400, 3072, 14336},
        {52800, 2048, 27648}, {7200, 3072, 73728},
    };
    for (const auto& shape : shapes) {
        const int M = shape[0], N = shape[1], K = shape[2];
        BF16 *a, *b, *c;
        CUDA_CHECK(cudaMalloc(&a, (size_t)M * K * 2));
        CUDA_CHECK(cudaMalloc(&b, (size_t)K * N * 2));
        CUDA_CHECK(cudaMalloc(&c, (size_t)M * N * 2));
        CUDA_CHECK(cudaMemset(a, 0x3c, (size_t)M * K * 2));
        CUDA_CHECK(cudaMemset(b, 0x3c, (size_t)K * N * 2));
        for (int i = 0; i < 2; ++i) gemm(a, b, nullptr, c, M, N, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        const double start = now();
        constexpr int runs = 5;
        for (int i = 0; i < runs; ++i) gemm(a, b, nullptr, c, M, N, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        const double elapsed = now() - start;
        const double tflops = 2.0 * M * N * K * runs / elapsed / 1e12;
        printf("M=%d N=%d K=%d ms=%.3f TFLOPS=%.3f\n", M, N, K, elapsed * 1000 / runs, tflops);
        cudaFree(a); cudaFree(b); cudaFree(c);
    }
    return 0;
}
