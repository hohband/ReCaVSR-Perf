#pragma once

#include "kernels.cuh"

template <int D, bool FLASH, int FRAME_GROUP, int KEYS = 32>
__global__ void attention_local_mma_kernel(
    const BF16* __restrict__ Q, const BF16* __restrict__ currentK,
    const BF16* __restrict__ currentV, const BF16* __restrict__ pastK,
    const BF16* __restrict__ pastV, const int* __restrict__ slots,
    BF16* __restrict__ output, int query_frames, int total_frames,
    int height, int width, int cap) {
    constexpr int HEADS = FLASH ? 8 : 24;
    constexpr int KV_HEADS = FLASH ? 2 : 24;
    constexpr int ROWS = 16;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row_tiles = (width + ROWS - 1) / ROWS;
    const int tile = blockIdx.x;
    const int frame_group = tile / (height * row_tiles);
    const int qy = (tile / row_tiles) % height;
    const int qx0 = (tile % row_tiles) * ROWS;
    const int qcount = min(ROWS, width - qx0);
    const int qt = frame_group * FRAME_GROUP + warp;
    const int head = blockIdx.y, kv_head = FLASH ? head / 4 : head;
    const int span = height * width;
    extern __shared__ unsigned char raw[];
    BF16* keys = reinterpret_cast<BF16*>(raw);
    BF16* values = keys + D * KEYS;
    BF16* q_storage = values + KEYS * D;
    const int warp_bf16 = 16 * D + 16 * KEYS;
    BF16* q = q_storage + warp * warp_bf16;
    BF16* probabilities = q + 16 * D;
    float* accum = reinterpret_cast<float*>(q_storage + FRAME_GROUP * warp_bf16);
    float* scores = accum + FRAME_GROUP * 16 * D;
    float* corrections = scores + FRAME_GROUP * 16 * D;
    float* denominators = corrections + FRAME_GROUP * 16;
    float* warp_accum = accum + warp * 16 * D;
    float* warp_scores = scores + warp * 16 * D;
    float* warp_corrections = corrections + warp * 16;
    float* warp_denominators = denominators + warp * 16;
    for (int i = threadIdx.x; i < FRAME_GROUP * ROWS * D; i += blockDim.x) {
        const int frame = i / (ROWS * D), row = (i / D) % ROWS, d = i % D;
        BF16 value = f2bf(0.0f);
        if (row < qcount && frame_group * FRAME_GROUP + frame < query_frames) {
            const int query = (frame_group * FRAME_GROUP + frame) * span + qy * width + qx0 + row;
            value = Q[(query * HEADS + head) * D + d];
        }
        q_storage[frame * warp_bf16 + row * D + d] = value;
    }
    for (int i = lane; i < ROWS * D; i += 32) warp_accum[i] = 0.0f;
    float maximum = -CUDART_INF_F, denominator = 0.0f;
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, BF16, wmma::row_major> qfrag[D / 16];
    for (int d = 0; d < D; d += 16)
        wmma::load_matrix_sync(qfrag[d / 16], q + d, D);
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
        const int first_left = min(max(qx0 - 20, 0), width - min(width, 40));
        const int last_left = min(max(qx_last - 20, 0), width - min(width, 40));
        left = min(first_left, last_left);
        right = max(first_left, last_left) + min(width, 40);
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
            for (int i = threadIdx.x; i < KEYS * D; i += blockDim.x) {
                const int local = i / D, d = i % D;
                BF16 key = f2bf(0.0f), value = f2bf(0.0f);
                if (local < key_count) {
                    const int ky = top + (key0 + local) / region_width;
                    const int kx = left + (key0 + local) % region_width;
                    const int source = source_plane * span + ky * width + kx;
                    key = sourceK[(source * KV_HEADS + kv_head) * D + d];
                    value = sourceV[(source * KV_HEADS + kv_head) * D + d];
                }
                keys[d * KEYS + local] = key;
                values[local * D + d] = value;
            }
            __syncthreads();
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> score_frag[KEYS / 16];
            for (int n = 0; n < KEYS / 16; ++n) wmma::fill_fragment(score_frag[n], 0.0f);
            for (int d = 0; d < D; d += 16) {
                for (int n = 0; n < KEYS / 16; ++n) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, BF16, wmma::row_major> kfrag;
                    wmma::load_matrix_sync(kfrag, keys + d * KEYS + n * 16, KEYS);
                    wmma::mma_sync(score_frag[n], qfrag[d / 16], kfrag, score_frag[n]);
                }
            }
            for (int n = 0; n < KEYS / 16; ++n)
                wmma::store_matrix_sync(warp_scores + n * 16, score_frag[n], KEYS, wmma::mem_row_major);
            __syncwarp();
            if (lane < ROWS) {
                float local_max = -CUDART_INF_F;
                for (int key = 0; key < key_count; ++key)
                    local_max = fmaxf(local_max, warp_scores[lane * KEYS + key] * rsqrtf(float(D)));
                const float next_max = fmaxf(maximum, local_max);
                const float correction = maximum == -CUDART_INF_F ? 0.0f : fast_exp(maximum - next_max);
                float sum = 0.0f;
                for (int key = 0; key < KEYS; ++key) {
                    const int ky = top + (key0 + key) / region_width;
                    const int kx = left + (key0 + key) % region_width;
                    bool allowed = key < key_count;
                    if (FLASH) {
                        const int qgroup = (qt + total_frames - query_frames) / query_frames;
                        const int kgroup = plane / query_frames;
                        allowed = allowed && kgroup <= qgroup && kgroup > qgroup - total_frames / query_frames &&
                                  ky >= qy - 12 && ky < qy + 12 && kx >= qx0 + lane - 12 && kx < qx0 + lane + 12;
                    } else {
                        const int query_left = min(max(qx0 + lane - 20, 0), width - min(width, 40));
                        allowed = allowed && kx >= query_left && kx < query_left + min(width, 40);
                    }
                    const float probability = allowed ? fast_exp(warp_scores[lane * KEYS + key] * rsqrtf(float(D)) - next_max) : 0.0f;
                    probabilities[lane * KEYS + key] = f2bf(probability);
                    sum += probability;
                }
                warp_corrections[lane] = correction;
                denominator = denominator * correction + sum;
                warp_denominators[lane] = denominator;
                maximum = next_max;
            }
            __syncwarp();
            for (int i = lane; i < ROWS * D; i += 32) warp_accum[i] *= warp_corrections[i / D];
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> out_frag[D / 16];
            for (int d = 0; d < D / 16; ++d) wmma::fill_fragment(out_frag[d], 0.0f);
            for (int key = 0; key < KEYS; key += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, BF16, wmma::row_major> pfrag;
                wmma::load_matrix_sync(pfrag, probabilities + key, KEYS);
                for (int d = 0; d < D; d += 16) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, BF16, wmma::row_major> vfrag;
                    wmma::load_matrix_sync(vfrag, values + key * D + d, D);
                    wmma::mma_sync(out_frag[d / 16], pfrag, vfrag, out_frag[d / 16]);
                }
            }
            for (int d = 0; d < D / 16; ++d)
                wmma::store_matrix_sync(warp_scores + d * 16, out_frag[d], D, wmma::mem_row_major);
            __syncwarp();
            for (int i = lane; i < ROWS * D; i += 32) warp_accum[i] += warp_scores[i];
            __syncthreads();
        }
    }
    if (qt < query_frames) {
        for (int i = lane; i < qcount * D; i += 32) {
            const int row = i / D, d = i % D;
            const int query = qt * span + qy * width + qx0 + row;
            output[(query * HEADS + head) * D + d] = f2bf(warp_accum[i] / fmaxf(warp_denominators[row], 1e-20f));
        }
    }
}

static void attention_dit_mma(
    const BF16* Q, const BF16* currentK, const BF16* currentV,
    const BF16* pastK, const BF16* pastV, const int* slots, BF16* output,
    int frames, int height, int width, int cap, cudaStream_t stream = nullptr) {
    constexpr int D = 128, GROUP = 2, ROWS = 16, KEYS = 32;
    const int shared_bf16 = 2 * D * KEYS + GROUP * (16 * D + 16 * KEYS);
    const int shared_float = GROUP * (32 * D + 32);
    const int bytes = shared_bf16 * 2 + shared_float * 4;
    static bool configured = false;
    if (!configured) {
        CUDA_CHECK(cudaFuncSetAttribute(attention_local_mma_kernel<D, false, GROUP>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 101376));
        configured = true;
    }
    dim3 grid(((frames + GROUP - 1) / GROUP) * height * ((width + ROWS - 1) / ROWS), 24);
    attention_local_mma_kernel<D, false, GROUP><<<grid, GROUP * 32, bytes, stream>>>(
        Q, currentK, currentV, pastK, pastV, slots, output, frames, frames, height, width, cap);
    CUDA_CHECK(cudaGetLastError());
}

static void attention_dit_mma64(
    const BF16* Q, const BF16* currentK, const BF16* currentV,
    const BF16* pastK, const BF16* pastV, const int* slots, BF16* output,
    int frames, int height, int width, int cap, cudaStream_t stream = nullptr) {
    constexpr int D = 128, GROUP = 2, ROWS = 16, KEYS = 64;
    const int shared_bf16 = 2 * D * KEYS + GROUP * (16 * D + 16 * KEYS);
    const int shared_float = GROUP * (32 * D + 32);
    const int bytes = shared_bf16 * 2 + shared_float * 4;
    static bool configured = false;
    if (!configured) {
        CUDA_CHECK(cudaFuncSetAttribute(attention_local_mma_kernel<D, false, GROUP, KEYS>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 101376));
        configured = true;
    }
    dim3 grid(((frames + GROUP - 1) / GROUP) * height * ((width + ROWS - 1) / ROWS), 24);
    attention_local_mma_kernel<D, false, GROUP, KEYS><<<grid, GROUP * 32, bytes, stream>>>(
        Q, currentK, currentV, pastK, pastV, slots, output, frames, frames, height, width, cap);
    CUDA_CHECK(cudaGetLastError());
}

static void attention_flash_mma(
    const BF16* Q, const BF16* K, const BF16* V, BF16* output,
    int query_frames, int total_frames, int height, int width, cudaStream_t stream = nullptr) {
    constexpr int D = 64, GROUP = 4, ROWS = 16, KEYS = 32;
    const int shared_bf16 = 2 * D * KEYS + GROUP * (16 * D + 16 * KEYS);
    const int shared_float = GROUP * (32 * D + 32);
    const int bytes = shared_bf16 * 2 + shared_float * 4;
    static bool configured = false;
    if (!configured) {
        CUDA_CHECK(cudaFuncSetAttribute(attention_local_mma_kernel<D, true, GROUP>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 101376));
        configured = true;
    }
    dim3 grid(height * ((width + ROWS - 1) / ROWS), 8);
    attention_local_mma_kernel<D, true, GROUP><<<grid, GROUP * 32, bytes, stream>>>(
        Q, K, V, nullptr, nullptr, nullptr, output, query_frames, total_frames, height, width, 0);
    CUDA_CHECK(cudaGetLastError());
}
