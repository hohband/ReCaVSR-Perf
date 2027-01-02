#pragma once

#include "kernels.cuh"

template <int D, bool FLASH>
__global__ void attention_local_warp_kernel(
    const BF16* __restrict__ Q, const BF16* __restrict__ currentK,
    const BF16* __restrict__ currentV, const BF16* __restrict__ pastK,
    const BF16* __restrict__ pastV, const int* __restrict__ slots,
    BF16* __restrict__ output, int query_frames, int total_frames,
    int height, int width, int cap) {
    constexpr int HEADS = FLASH ? 8 : 24;
    constexpr int KV_HEADS = FLASH ? 2 : 24;
    constexpr int VEC = D / 32;
    constexpr int TILE = 16;
    constexpr int KEYS = 64;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row_tiles = (width + TILE - 1) / TILE;
    const int tile = blockIdx.x;
    const int qt = tile / (height * row_tiles);
    const int qy = (tile / row_tiles) % height;
    const int qx0 = (tile % row_tiles) * TILE;
    const int qcount = min(TILE, width - qx0);
    const int qx = qx0 + warp;
    const int query = qt * height * width + qy * width + qx;
    const bool valid = warp < qcount;
    const int head = blockIdx.y;
    const int kv_head = FLASH ? head / 4 : head;
    const int span = height * width;
    float q[VEC], accum[VEC];
    for (int i = 0; i < VEC; ++i) {
        q[i] = valid ? bf2f(Q[(query * HEADS + head) * D + lane * VEC + i]) : 0.0f;
        accum[i] = 0.0f;
    }
    float maximum = -CUDART_INF_F, denominator = 0.0f;
    extern __shared__ BF16 shared[];
    BF16* keys = shared;
    BF16* values = shared + KEYS * D;
    const int qx_last = qx0 + qcount - 1;
    int top = 0, bottom = height, left = 0, right = width;
    if (FLASH) {
        top = max(qy - 12, 0);
        bottom = min(qy + 12, height);
        left = max(qx0 - 12, 0);
        right = min(qx_last + 12, width);
    } else {
        top = min(max(qy - 11, 0), height - min(height, 22));
        bottom = top + min(height, 22);
        left = min(max(qx0 - 20, 0), width - min(width, 40));
        const int last_left = min(max(qx_last - 20, 0), width - min(width, 40));
        right = last_left + min(width, 40);
    }
    const int region_width = right - left;
    const int region_size = (bottom - top) * region_width;
    const int planes = FLASH ? total_frames : cap + query_frames;
    for (int plane = 0; plane < planes; ++plane) {
        const BF16* sourceK = currentK;
        const BF16* sourceV = currentV;
        int source_plane = plane;
        if (!FLASH && plane < cap) {
            const int slot = slots[plane];
            if (slot < 0) continue;
            sourceK = pastK;
            sourceV = pastV;
            source_plane = slot;
        } else if (!FLASH) {
            source_plane = plane - cap;
        }
        for (int key0 = 0; key0 < region_size; key0 += KEYS) {
            const int key_count = min(KEYS, region_size - key0);
            for (int i = threadIdx.x; i < key_count * D; i += blockDim.x) {
                const int local = i / D, d = i % D;
                const int position = key0 + local;
                const int ky = !FLASH && region_width == 40 ? top + position / 40 : top + position / region_width;
                const int kx = left + (!FLASH && region_width == 40 ? position % 40 : position % region_width);
                const int key = source_plane * span + ky * width + kx;
                keys[i] = sourceK[(key * KV_HEADS + kv_head) * D + d];
                values[i] = sourceV[(key * KV_HEADS + kv_head) * D + d];
            }
            __syncthreads();
            for (int local = 0; local < key_count; ++local) {
                const int position = key0 + local;
                const int ky = !FLASH && region_width == 40 ? top + position / 40 : top + position / region_width;
                const int kx = left + (!FLASH && region_width == 40 ? position % 40 : position % region_width);
                float partial = 0.0f;
                for (int i = 0; i < VEC; ++i)
                    partial += q[i] * bf2f(keys[local * D + lane * VEC + i]);
                for (int offset = 16; offset; offset >>= 1)
                    partial += __shfl_xor_sync(0xffffffffu, partial, offset);
                bool allowed = valid;
                if (FLASH) {
                    const int qgroup = (qt + total_frames - query_frames) / query_frames;
                    const int kgroup = plane / query_frames;
                    allowed = allowed && kgroup <= qgroup && kgroup > qgroup - total_frames / query_frames &&
                              ky >= qy - 12 && ky < qy + 12 && kx >= qx - 12 && kx < qx + 12;
                } else {
                    const int query_left = min(max(qx - 20, 0), width - min(width, 40));
                    allowed = allowed && kx >= query_left && kx < query_left + min(width, 40);
                }
                const float score = allowed ? partial * rsqrtf(float(D)) : -CUDART_INF_F;
                const float next_max = fmaxf(maximum, score);
                const float correction = maximum == -CUDART_INF_F ? 0.0f : fast_exp(maximum - next_max);
                const float probability = next_max == -CUDART_INF_F ? 0.0f : fast_exp(score - next_max);
                for (int i = 0; i < VEC; ++i)
                    accum[i] = accum[i] * correction + probability * bf2f(values[local * D + lane * VEC + i]);
                denominator = denominator * correction + probability;
                maximum = next_max;
            }
            __syncthreads();
        }
    }
    if (valid) {
        for (int i = 0; i < VEC; ++i)
            output[(query * HEADS + head) * D + lane * VEC + i] =
                f2bf(accum[i] / fmaxf(denominator, 1e-20f));
    }
}

static void attention_dit_warp(
    const BF16* Q, const BF16* currentK, const BF16* currentV,
    const BF16* pastK, const BF16* pastV, const int* slots, BF16* output,
    int frames, int height, int width, int cap, cudaStream_t stream = nullptr) {
    dim3 grid(frames * height * ((width + 15) / 16), 24);
    attention_local_warp_kernel<128, false><<<grid, 512, 64 * 128 * 4, stream>>>(
        Q, currentK, currentV, pastK, pastV, slots, output, frames, frames, height, width, cap);
    CUDA_CHECK(cudaGetLastError());
}

static void attention_flash_warp(
    const BF16* Q, const BF16* K, const BF16* V, BF16* output,
    int query_frames, int total_frames, int height, int width, cudaStream_t stream = nullptr) {
    dim3 grid(query_frames * height * ((width + 15) / 16), 8);
    attention_local_warp_kernel<64, true><<<grid, 512, 64 * 64 * 4, stream>>>(
        Q, K, V, nullptr, nullptr, nullptr, output, query_frames, total_frames, height, width, 0);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void attention_cross_warp_kernel(
    const BF16* __restrict__ Q, const BF16* __restrict__ K,
    const BF16* __restrict__ V, BF16* __restrict__ output, int tokens) {
    constexpr int D = 128, HEADS = 24, VEC = D / 32, TILE = 16, KEYS = 64, TOTAL_KEYS = 512;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int query = blockIdx.x * TILE + warp;
    const int head = blockIdx.y;
    const bool valid = query < tokens;
    float q[VEC], accum[VEC];
    for (int i = 0; i < VEC; ++i) {
        q[i] = valid ? bf2f(Q[(query * HEADS + head) * D + lane * VEC + i]) : 0.0f;
        accum[i] = 0.0f;
    }
    float maximum = -CUDART_INF_F, denominator = 0.0f;
    extern __shared__ BF16 shared[];
    BF16* keys = shared;
    BF16* values = shared + KEYS * D;
    for (int key0 = 0; key0 < TOTAL_KEYS; key0 += KEYS) {
        for (int i = threadIdx.x; i < KEYS * D; i += blockDim.x) {
            const int key = key0 + i / D, d = i % D;
            keys[i] = K[(key * HEADS + head) * D + d];
            values[i] = V[(key * HEADS + head) * D + d];
        }
        __syncthreads();
        for (int local = 0; local < KEYS; ++local) {
            float partial = 0.0f;
            for (int i = 0; i < VEC; ++i)
                partial += q[i] * bf2f(keys[local * D + lane * VEC + i]);
            for (int offset = 16; offset; offset >>= 1)
                partial += __shfl_xor_sync(0xffffffffu, partial, offset);
            const float score = valid ? partial * rsqrtf(float(D)) : -CUDART_INF_F;
            const float next_max = fmaxf(maximum, score);
            const float correction = maximum == -CUDART_INF_F ? 0.0f : fast_exp(maximum - next_max);
            const float probability = next_max == -CUDART_INF_F ? 0.0f : fast_exp(score - next_max);
            for (int i = 0; i < VEC; ++i)
                accum[i] = accum[i] * correction + probability * bf2f(values[local * D + lane * VEC + i]);
            denominator = denominator * correction + probability;
            maximum = next_max;
        }
        __syncthreads();
    }
    if (valid) {
        for (int i = 0; i < VEC; ++i)
            output[(query * HEADS + head) * D + lane * VEC + i] =
                f2bf(accum[i] / fmaxf(denominator, 1e-20f));
    }
}

static void attention_cross_warp(
    const BF16* Q, const BF16* K, const BF16* V, BF16* output, int tokens,
    cudaStream_t stream = nullptr) {
    dim3 grid((tokens + 15) / 16, 24);
    attention_cross_warp_kernel<<<grid, 512, 64 * 128 * 4, stream>>>(Q, K, V, output, tokens);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void attention_flash_pair_kernel(
    const BF16* __restrict__ Q, const BF16* __restrict__ K,
    const BF16* __restrict__ V, BF16* __restrict__ output,
    int query_frames, int total_frames, int height, int width) {
    constexpr bool FLASH = true;
    constexpr int D = 64, HEADS = 8, KV_HEADS = 2, VEC = 2, TILE = 32, KEYS = 64;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row_tiles = (width + TILE - 1) / TILE;
    const int tile = blockIdx.x;
    const int qt = tile / (height * row_tiles);
    const int qy = (tile / row_tiles) % height;
    const int qx0 = (tile % row_tiles) * TILE;
    const int qcount = min(TILE, width - qx0);
    const int qx_first = qx0 + warp * 2;
    const int qx_second = qx_first + 1;
    const bool valid0 = warp * 2 < qcount, valid1 = warp * 2 + 1 < qcount;
    const int query0 = qt * height * width + qy * width + qx_first;
    const int query1 = query0 + 1;
    const int head = blockIdx.y, kv_head = head / 4;
    float q0[VEC], q1[VEC], accum0[VEC], accum1[VEC];
    for (int i = 0; i < VEC; ++i) {
        q0[i] = valid0 ? bf2f(Q[(query0 * HEADS + head) * D + lane * VEC + i]) : 0.0f;
        q1[i] = valid1 ? bf2f(Q[(query1 * HEADS + head) * D + lane * VEC + i]) : 0.0f;
        accum0[i] = accum1[i] = 0.0f;
    }
    float maximum0 = -CUDART_INF_F, maximum1 = -CUDART_INF_F;
    float denominator0 = 0.0f, denominator1 = 0.0f;
    extern __shared__ BF16 shared[];
    BF16* keys = shared;
    BF16* values = shared + KEYS * D;
    const int qx_last = qx0 + qcount - 1;
    const int top = max(qy - 12, 0), bottom = min(qy + 12, height);
    const int left = max(qx0 - 12, 0), right = min(qx_last + 12, width);
    const int region_width = right - left;
    const int region_size = (bottom - top) * region_width;
    const int span = height * width;
    for (int plane = 0; plane < total_frames; ++plane) {
        for (int key0 = 0; key0 < region_size; key0 += KEYS) {
            const int key_count = min(KEYS, region_size - key0);
            for (int i = threadIdx.x; i < key_count * D; i += blockDim.x) {
                const int local = i / D, d = i % D;
                const int position = key0 + local;
                const int ky = !FLASH && region_width == 40 ? top + position / 40 : top + position / region_width;
                const int kx = left + (!FLASH && region_width == 40 ? position % 40 : position % region_width);
                const int key = plane * span + ky * width + kx;
                keys[i] = K[(key * KV_HEADS + kv_head) * D + d];
                values[i] = V[(key * KV_HEADS + kv_head) * D + d];
            }
            __syncthreads();
            for (int local = 0; local < key_count; ++local) {
                const int position = key0 + local;
                const int ky = !FLASH && region_width == 40 ? top + position / 40 : top + position / region_width;
                const int kx = left + (!FLASH && region_width == 40 ? position % 40 : position % region_width);
                float partial0 = 0.0f, partial1 = 0.0f;
                for (int i = 0; i < VEC; ++i) {
                    const float key = bf2f(keys[local * D + lane * VEC + i]);
                    partial0 += q0[i] * key;
                    partial1 += q1[i] * key;
                }
                for (int offset = 16; offset; offset >>= 1) {
                    partial0 += __shfl_xor_sync(0xffffffffu, partial0, offset);
                    partial1 += __shfl_xor_sync(0xffffffffu, partial1, offset);
                }
                const int qgroup = (qt + total_frames - query_frames) / query_frames;
                const int kgroup = plane / query_frames;
                const bool temporal = kgroup <= qgroup && kgroup > qgroup - total_frames / query_frames;
                const bool spatial = ky >= qy - 12 && ky < qy + 12;
                const bool allowed0 = valid0 && temporal && spatial && kx >= qx_first - 12 && kx < qx_first + 12;
                const bool allowed1 = valid1 && temporal && spatial && kx >= qx_second - 12 && kx < qx_second + 12;
                const float score0 = allowed0 ? partial0 * rsqrtf(float(D)) : -CUDART_INF_F;
                const float score1 = allowed1 ? partial1 * rsqrtf(float(D)) : -CUDART_INF_F;
                const float next0 = fmaxf(maximum0, score0), next1 = fmaxf(maximum1, score1);
                const float correction0 = maximum0 == -CUDART_INF_F ? 0.0f : fast_exp(maximum0 - next0);
                const float correction1 = maximum1 == -CUDART_INF_F ? 0.0f : fast_exp(maximum1 - next1);
                const float probability0 = next0 == -CUDART_INF_F ? 0.0f : fast_exp(score0 - next0);
                const float probability1 = next1 == -CUDART_INF_F ? 0.0f : fast_exp(score1 - next1);
                for (int i = 0; i < VEC; ++i) {
                    const float value = bf2f(values[local * D + lane * VEC + i]);
                    accum0[i] = accum0[i] * correction0 + probability0 * value;
                    accum1[i] = accum1[i] * correction1 + probability1 * value;
                }
                denominator0 = denominator0 * correction0 + probability0;
                denominator1 = denominator1 * correction1 + probability1;
                maximum0 = next0;
                maximum1 = next1;
            }
            __syncthreads();
        }
    }
    for (int i = 0; i < VEC; ++i) {
        if (valid0) output[(query0 * HEADS + head) * D + lane * VEC + i] = f2bf(accum0[i] / fmaxf(denominator0, 1e-20f));
        if (valid1) output[(query1 * HEADS + head) * D + lane * VEC + i] = f2bf(accum1[i] / fmaxf(denominator1, 1e-20f));
    }
}

static void attention_flash_pair(
    const BF16* Q, const BF16* K, const BF16* V, BF16* output,
    int query_frames, int total_frames, int height, int width, cudaStream_t stream = nullptr) {
    dim3 grid(query_frames * height * ((width + 31) / 32), 8);
    attention_flash_pair_kernel<<<grid, 512, 64 * 64 * 4, stream>>>(
        Q, K, V, output, query_frames, total_frames, height, width);
    CUDA_CHECK(cudaGetLastError());
}
