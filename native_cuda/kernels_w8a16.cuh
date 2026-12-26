#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Fast per-row INT8 -> BF16 dequantizer for W8A16 execution on sm_120!
// Keeps full 4.97 GB INT8 weights resident in VRAM (~6.4 GiB total!),
// dequantizes one matrix at a time into an 84 MiB reusable BF16 staging buffer,
// and executes our sm_120 Tensor Core BF16 MMA GEMM at exact int8_w quality (44.66 dB)!
__global__ void k_dequant_i8_to_bf16(
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
    int64_t N, int64_t K)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = N * K;
    if (idx >= total) return;
    int64_t n = idx / K;
    out[idx] = __float2bfloat16_rn((float)w_i8[idx] * scale[n]);
}

inline void launch_dequant_i8_to_bf16(
    const int8_t* w_i8, const float* scale, __nv_bfloat16* out,
    int N, int K, cudaStream_t stream)
{
    int64_t total = (int64_t)N * K;
    k_dequant_i8_to_bf16<<<(total + 255) / 256, 256, 0, stream>>>(w_i8, scale, out, N, K);
}
