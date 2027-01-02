#pragma once

#include "kernels.cuh"

__global__ void attention_dit_scalar_kernel(
    const BF16* __restrict__ Q, const BF16* __restrict__ currentK,
    const BF16* __restrict__ currentV, const BF16* __restrict__ pastK,
    const BF16* __restrict__ pastV, const int* __restrict__ slots,
    BF16* __restrict__ output, int frames, int height, int width, int cap) {
    constexpr int D = 128, HEADS = 24;
    const int token = blockIdx.x * blockDim.x + threadIdx.x;
    const int span = height * width;
    const int total = frames * span * HEADS;
    if (token >= total) return;
    const int head = token % HEADS;
    const int query = token / HEADS;
    const int qy = (query % span) / width, qx = query % width;
    float maximum = -CUDART_INF_F, denominator = 0.0f;
    float accum[D];
    for (int d = 0; d < D; ++d) accum[d] = 0.0f;
    for (int plane = 0; plane < cap + frames; ++plane) {
        const BF16* sourceK = currentK;
        const BF16* sourceV = currentV;
        int source_plane = plane;
        if (plane < cap) {
            const int slot = slots[plane];
            if (slot < 0) continue;
            sourceK = pastK;
            sourceV = pastV;
            source_plane = slot;
        } else {
            source_plane = plane - cap;
        }
        for (int ky = 0; ky < height; ++ky) for (int kx = 0; kx < width; ++kx) {
            const int top = min(max(qy - 11, 0), height - min(height, 22));
            const int left = min(max(qx - 20, 0), width - min(width, 40));
            if (ky < top || ky >= top + min(height, 22) || kx < left || kx >= left + min(width, 40))
                continue;
            const int key = source_plane * span + ky * width + kx;
            float score = 0.0f;
            for (int d = 0; d < D; ++d)
                score += bf2f(Q[(query * HEADS + head) * D + d]) *
                         bf2f(sourceK[(key * HEADS + head) * D + d]);
            score *= rsqrtf((float)D);
            const float new_max = fmaxf(maximum, score);
            const float correction = maximum == -CUDART_INF_F ? 0.0f : expf(maximum - new_max);
            const float probability = expf(score - new_max);
            for (int d = 0; d < D; ++d)
                accum[d] = accum[d] * correction + probability *
                    bf2f(sourceV[(key * HEADS + head) * D + d]);
            denominator = denominator * correction + probability;
            maximum = new_max;
        }
    }
    for (int d = 0; d < D; ++d)
        output[(query * HEADS + head) * D + d] = f2bf(accum[d] / fmaxf(denominator, 1e-20f));
}

static void attention_dit_scalar(
    const BF16* Q, const BF16* currentK, const BF16* currentV,
    const BF16* pastK, const BF16* pastV, const int* slots, BF16* output,
    int frames, int height, int width, int cap) {
    const int count = frames * height * width * 24;
    attention_dit_scalar_kernel<<<(count + 127) / 128, 128>>>(
        Q, currentK, currentV, pastK, pastV, slots, output, frames, height, width, cap);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void attention_cross_scalar_kernel(
    const BF16* __restrict__ Q, const BF16* __restrict__ K,
    const BF16* __restrict__ V, BF16* __restrict__ output, int tokens) {
    constexpr int D = 128, HEADS = 24, KEYS = 512;
    const int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= tokens * HEADS) return;
    const int head = token % HEADS, query = token / HEADS;
    float maximum = -CUDART_INF_F, denominator = 0.0f, accum[D];
    for (int d = 0; d < D; ++d) accum[d] = 0.0f;
    for (int key = 0; key < KEYS; ++key) {
        float score = 0.0f;
        for (int d = 0; d < D; ++d)
            score += bf2f(Q[(query * HEADS + head) * D + d]) *
                     bf2f(K[(key * HEADS + head) * D + d]);
        score *= rsqrtf((float)D);
        const float new_max = fmaxf(maximum, score);
        const float correction = maximum == -CUDART_INF_F ? 0.0f : expf(maximum - new_max);
        const float probability = expf(score - new_max);
        for (int d = 0; d < D; ++d)
            accum[d] = accum[d] * correction + probability *
                bf2f(V[(key * HEADS + head) * D + d]);
        denominator = denominator * correction + probability;
        maximum = new_max;
    }
    for (int d = 0; d < D; ++d)
        output[(query * HEADS + head) * D + d] = f2bf(accum[d] / fmaxf(denominator, 1e-20f));
}

static void attention_cross_scalar(const BF16* Q, const BF16* K, const BF16* V,
                                   BF16* output, int tokens) {
    const int count = tokens * 24;
    attention_cross_scalar_kernel<<<(count + 127) / 128, 128>>>(Q, K, V, output, tokens);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void attention_flash_scalar_kernel(
    const BF16* __restrict__ Q, const BF16* __restrict__ K,
    const BF16* __restrict__ V, BF16* __restrict__ output,
    int query_frames, int total_frames, int height, int width) {
    constexpr int D = 64, HQ = 8, HK = 2;
    const int span = height * width;
    const int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= query_frames * span * HQ) return;
    const int head = token % HQ;
    const int query = token / HQ;
    const int qt = query / span;
    const int qy = (query % span) / width, qx = query % width;
    const int kv_head = head / (HQ / HK);
    float maximum = -CUDART_INF_F, denominator = 0.0f, accum[D];
    for (int d = 0; d < D; ++d) accum[d] = 0.0f;
    const int qgroup = (qt + total_frames - query_frames) / query_frames;
    for (int plane = 0; plane < total_frames; ++plane) {
        const int kgroup = plane / query_frames;
        if (kgroup > qgroup || kgroup <= qgroup - total_frames / query_frames) continue;
        for (int ky = 0; ky < height; ++ky) for (int kx = 0; kx < width; ++kx) {
            if (ky < qy - 12 || ky >= qy + 12 || kx < qx - 12 || kx >= qx + 12) continue;
            const int key = plane * span + ky * width + kx;
            float score = 0.0f;
            for (int d = 0; d < D; ++d)
                score += bf2f(Q[(query * HQ + head) * D + d]) *
                         bf2f(K[(key * HK + kv_head) * D + d]);
            score *= rsqrtf((float)D);
            const float new_max = fmaxf(maximum, score);
            const float correction = maximum == -CUDART_INF_F ? 0.0f : expf(maximum - new_max);
            const float probability = expf(score - new_max);
            for (int d = 0; d < D; ++d)
                accum[d] = accum[d] * correction + probability *
                    bf2f(V[(key * HK + kv_head) * D + d]);
            denominator = denominator * correction + probability;
            maximum = new_max;
        }
    }
    for (int d = 0; d < D; ++d)
        output[(query * HQ + head) * D + d] = f2bf(accum[d] / fmaxf(denominator, 1e-20f));
}

static void attention_flash_scalar(
    const BF16* Q, const BF16* K, const BF16* V, BF16* output,
    int query_frames, int total_frames, int height, int width) {
    const int count = query_frames * height * width * 8;
    attention_flash_scalar_kernel<<<(count + 127) / 128, 128>>>(
        Q, K, V, output, query_frames, total_frames, height, width);
    CUDA_CHECK(cudaGetLastError());
}
