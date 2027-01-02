#include "attention_scalar.cuh"
#include "attention_warp.cuh"
#include "attention_mma.cuh"
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

static std::vector<BF16> random_values(int count, std::mt19937& rng) {
    std::normal_distribution<float> distribution(0.0f, 0.5f);
    std::vector<BF16> values(count);
    for (auto& value : values) value = __float2bfloat16_rn(distribution(rng));
    return values;
}

static BF16* upload(const std::vector<BF16>& values) {
    BF16* pointer = nullptr;
    CUDA_CHECK(cudaMalloc(&pointer, values.size() * sizeof(BF16)));
    CUDA_CHECK(cudaMemcpy(pointer, values.data(), values.size() * sizeof(BF16), cudaMemcpyHostToDevice));
    return pointer;
}

static std::vector<BF16> download(const BF16* pointer, int count) {
    std::vector<BF16> values(count);
    CUDA_CHECK(cudaMemcpy(values.data(), pointer, values.size() * sizeof(BF16), cudaMemcpyDeviceToHost));
    return values;
}

static bool compare(const char* name, const BF16* reference, const BF16* candidate, int count) {
    auto a = download(reference, count);
    auto b = download(candidate, count);
    double sum = 0.0;
    float maximum = 0.0f;
    for (int i = 0; i < count; ++i) {
        const float delta = std::abs(__bfloat162float(a[i]) - __bfloat162float(b[i]));
        sum += delta;
        maximum = std::max(maximum, delta);
    }
    const double mean = sum / count;
    std::cout << name << " mean=" << mean << " max=" << maximum << "\n";
    return mean < 0.0005 && maximum < 0.02f;
}

int main() {
    try {
        std::mt19937 rng(42);
        bool pass = true;
        {
            constexpr int frames = 2, cap = 2, height = 4, width = 5, heads = 24, dim = 128;
            const int tokens = frames * height * width;
            const int count = tokens * heads * dim;
            auto q = random_values(count, rng), k = random_values(count, rng), v = random_values(count, rng);
            auto pk = random_values(cap * height * width * heads * dim, rng);
            auto pv = random_values(cap * height * width * heads * dim, rng);
            BF16 *dq = upload(q), *dk = upload(k), *dv = upload(v), *dpk = upload(pk), *dpv = upload(pv);
            BF16 *reference = nullptr, *candidate = nullptr, *repeat = nullptr, *mma = nullptr, *mma64 = nullptr;
            CUDA_CHECK(cudaMalloc(&reference, count * 2));
            CUDA_CHECK(cudaMalloc(&candidate, count * 2));
            CUDA_CHECK(cudaMalloc(&repeat, count * 2));
            CUDA_CHECK(cudaMalloc(&mma, count * 2));
            CUDA_CHECK(cudaMalloc(&mma64, count * 2));
            int slots[cap] = {1, 0};
            int* device_slots = nullptr;
            CUDA_CHECK(cudaMalloc(&device_slots, sizeof(slots)));
            CUDA_CHECK(cudaMemcpy(device_slots, slots, sizeof(slots), cudaMemcpyHostToDevice));
            attention_dit_scalar(dq, dk, dv, dpk, dpv, device_slots, reference, frames, height, width, cap);
            attention_dit_warp(dq, dk, dv, dpk, dpv, device_slots, candidate, frames, height, width, cap);
            attention_dit_warp(dq, dk, dv, dpk, dpv, device_slots, repeat, frames, height, width, cap);
            attention_dit_mma(dq, dk, dv, dpk, dpv, device_slots, mma, frames, height, width, cap);
            attention_dit_mma64(dq, dk, dv, dpk, dpv, device_slots, mma64, frames, height, width, cap);
            pass &= compare("dit", reference, candidate, count);
            pass &= compare("dit_mma", reference, mma, count);
            pass &= compare("dit_mma64", reference, mma64, count);
            pass &= download(candidate, count) == download(repeat, count);
            cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dpk); cudaFree(dpv);
            cudaFree(reference); cudaFree(candidate); cudaFree(repeat); cudaFree(mma); cudaFree(mma64); cudaFree(device_slots);
        }
        {
            constexpr int query_frames = 4, total_frames = 8, height = 5, width = 7, heads = 8, kv_heads = 2, dim = 64;
            const int count = query_frames * height * width * heads * dim;
            auto q = random_values(count, rng);
            auto k = random_values(total_frames * height * width * kv_heads * dim, rng);
            auto v = random_values(total_frames * height * width * kv_heads * dim, rng);
            BF16 *dq = upload(q), *dk = upload(k), *dv = upload(v);
            BF16 *reference = nullptr, *candidate = nullptr, *pair = nullptr, *mma = nullptr;
            CUDA_CHECK(cudaMalloc(&reference, count * 2));
            CUDA_CHECK(cudaMalloc(&candidate, count * 2));
            CUDA_CHECK(cudaMalloc(&pair, count * 2));
            CUDA_CHECK(cudaMalloc(&mma, count * 2));
            attention_flash_scalar(dq, dk, dv, reference, query_frames, total_frames, height, width);
            attention_flash_warp(dq, dk, dv, candidate, query_frames, total_frames, height, width);
            attention_flash_pair(dq, dk, dv, pair, query_frames, total_frames, height, width);
            attention_flash_mma(dq, dk, dv, mma, query_frames, total_frames, height, width);
            pass &= compare("flash", reference, candidate, count);
            pass &= compare("flash_pair", reference, pair, count);
            pass &= compare("flash_mma", reference, mma, count);
            cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(reference); cudaFree(candidate); cudaFree(pair); cudaFree(mma);
        }
        {
            constexpr int tokens = 19, heads = 24, dim = 128;
            const int count = tokens * heads * dim;
            auto q = random_values(count, rng);
            auto k = random_values(512 * heads * dim, rng);
            auto v = random_values(512 * heads * dim, rng);
            BF16 *dq = upload(q), *dk = upload(k), *dv = upload(v);
            BF16 *reference = nullptr, *candidate = nullptr;
            CUDA_CHECK(cudaMalloc(&reference, count * 2));
            CUDA_CHECK(cudaMalloc(&candidate, count * 2));
            attention_cross_scalar(dq, dk, dv, reference, tokens);
            attention_cross_warp(dq, dk, dv, candidate, tokens);
            pass &= compare("cross", reference, candidate, count);
            cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(reference); cudaFree(candidate);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::cout << (pass ? "PASS\n" : "FAIL\n");
        return pass ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
