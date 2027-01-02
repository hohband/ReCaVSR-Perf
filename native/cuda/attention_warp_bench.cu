#include "attention_warp.cuh"
#include "attention_mma.cuh"
#include <chrono>
#include <iostream>
#include <vector>

static BF16* allocate(int64_t count) {
    BF16* pointer = nullptr;
    CUDA_CHECK(cudaMalloc(&pointer, count * 2));
    CUDA_CHECK(cudaMemset(pointer, 0, count * 2));
    return pointer;
}

template <typename F>
static float measure(F function, int iterations = 10) {
    cudaEvent_t begin, end;
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));
    function();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(begin));
    for (int i = 0; i < iterations; ++i) function();
    CUDA_CHECK(cudaEventRecord(end));
    CUDA_CHECK(cudaEventSynchronize(end));
    float milliseconds = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, begin, end));
    CUDA_CHECK(cudaEventDestroy(begin));
    CUDA_CHECK(cudaEventDestroy(end));
    return milliseconds / iterations;
}

int main() {
    try {
        const int64_t prefix = 6LL * 30 * 40 * 24 * 128;
        const int64_t past = 6LL * 30 * 40 * 24 * 128;
        BF16 *q = allocate(prefix), *k = allocate(prefix), *v = allocate(prefix), *pk = allocate(past), *pv = allocate(past);
        BF16 *out = allocate(prefix);
        int* slots = nullptr;
        CUDA_CHECK(cudaMalloc(&slots, 6 * sizeof(int)));
        CUDA_CHECK(cudaMemset(slots, 0, 6 * sizeof(int)));
        if (getenv("RECAVSR_DIT_MMA64")) {
            std::cout << "dit_mma64_prefix_ms=" << measure([&] { attention_dit_mma64(q, k, v, pk, pv, slots, out, 6, 30, 40, 0); }) << "\n";
            std::cout << "dit_mma64_body_cap6_ms=" << measure([&] { attention_dit_mma64(q, k, v, pk, pv, slots, out, 2, 30, 40, 6); }) << "\n";
        } else if (getenv("RECAVSR_MMA_ATTENTION")) {
            std::cout << "dit_mma_prefix_ms=" << measure([&] { attention_dit_mma(q, k, v, pk, pv, slots, out, 6, 30, 40, 0); }) << "\n";
            std::cout << "dit_mma_body_cap6_ms=" << measure([&] { attention_dit_mma(q, k, v, pk, pv, slots, out, 2, 30, 40, 6); }) << "\n";
        } else {
            std::cout << "dit_prefix_ms=" << measure([&] { attention_dit_warp(q, k, v, pk, pv, slots, out, 6, 30, 40, 0); }) << "\n";
            std::cout << "dit_body_cap6_ms=" << measure([&] { attention_dit_warp(q, k, v, pk, pv, slots, out, 2, 30, 40, 6); }) << "\n";
        }
        std::cout << "cross_prefix_ms=" << measure([&] { attention_cross_warp(q, k, v, out, 6 * 30 * 40); }) << "\n";
        const int64_t fq = 4LL * 60 * 80 * 8 * 64;
        const int64_t fk = 8LL * 60 * 80 * 2 * 64;
        BF16 *fqptr = allocate(fq), *fkptr = allocate(fk), *fvptr = allocate(fk), *fo = allocate(fq);
        if (getenv("RECAVSR_MMA_ATTENTION")) {
            std::cout << "flash_mma_refinement_ms=" << measure([&] { attention_flash_mma(fqptr, fkptr, fvptr, fo, 4, 8, 60, 80); }) << "\n";
            std::cout << "flash_mma_backbone_ms=" << measure([&] { attention_flash_mma(fqptr, fkptr, fvptr, fo, 1, 2, 60, 80); }) << "\n";
        } else if (getenv("RECAVSR_FLASH_PAIR")) {
            std::cout << "flash_pair_refinement_ms=" << measure([&] { attention_flash_pair(fqptr, fkptr, fvptr, fo, 4, 8, 60, 80); }) << "\n";
            std::cout << "flash_pair_backbone_ms=" << measure([&] { attention_flash_pair(fqptr, fkptr, fvptr, fo, 1, 2, 60, 80); }) << "\n";
        } else {
            std::cout << "flash_refinement_ms=" << measure([&] { attention_flash_warp(fqptr, fkptr, fvptr, fo, 4, 8, 60, 80); }) << "\n";
            std::cout << "flash_backbone_ms=" << measure([&] { attention_flash_warp(fqptr, fkptr, fvptr, fo, 1, 2, 60, 80); }) << "\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
