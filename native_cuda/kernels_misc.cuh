#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Fast BF16 <-> FP32 helpers
__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) {
    return __bfloat162float(x);
}
__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
    return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
    // PyTorch F.gelu(..., approximate="tanh")
    const float kBeta = 0.7978845608028654f;  // sqrt(2 / pi)
    const float kKappa = 0.044715f;
    float x3 = x * x * x;
    return 0.5f * x * (1.0f + tanhf(kBeta * (x + kKappa * x3)));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// Warp reduce sum
__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

// -----------------------------------------------------------------------------
// Affine-free LayerNorm (FP32 stats) + modulation: (norm * (1 + scale) + shift) -> BF16
// x: [M, D] bf16, scale: [D] f32, shift: [D] f32, out: [M, D] bf16
// -----------------------------------------------------------------------------
__global__ void k_layernorm_mod_bf16(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ shift,
    const float* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
    int D, float eps)
{
    int row = blockIdx.x;
    const __nv_bfloat16* xr = x + (int64_t)row * D;
    __nv_bfloat16* orow = out + (int64_t)row * D;

    __shared__ float s_sum[32];
    __shared__ float s_sq[32];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = blockDim.x >> 5;

    float sum = 0.0f;
    float sq = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = bf16_to_f32(xr[i]);
        sum += v;
        sq += v * v;
    }
    sum = warp_reduce_sum(sum);
    sq = warp_reduce_sum(sq);
    if (lane == 0) { s_sum[wid] = sum; s_sq[wid] = sq; }
    __syncthreads();

    if (wid == 0) {
        float bs = (lane < nwarps) ? s_sum[lane] : 0.0f;
        float bq = (lane < nwarps) ? s_sq[lane] : 0.0f;
        bs = warp_reduce_sum(bs);
        bq = warp_reduce_sum(bq);
        if (lane == 0) {
            float mean = bs / (float)D;
            float var = fmaxf(bq / (float)D - mean * mean, 0.0f);
            s_sum[0] = mean;
            s_sq[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    float mean = s_sum[0];
    float inv_std = s_sq[0];

    for (int i = tid; i < D; i += blockDim.x) {
        float v = (bf16_to_f32(xr[i]) - mean) * inv_std;
        if (scale && shift) {
            v = v * (1.0f + scale[i]) + shift[i];
        }
        orow[i] = f32_to_bf16(v);
    }
}

// Affine LayerNorm (norm2): gamma/beta in FP32
__global__ void k_layernorm_affine_bf16(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    __nv_bfloat16* __restrict__ out,
    int D, float eps)
{
    int row = blockIdx.x;
    const __nv_bfloat16* xr = x + (int64_t)row * D;
    __nv_bfloat16* orow = out + (int64_t)row * D;

    __shared__ float s_sum[32];
    __shared__ float s_sq[32];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = blockDim.x >> 5;

    float sum = 0.0f, sq = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = bf16_to_f32(xr[i]);
        sum += v;
        sq += v * v;
    }
    sum = warp_reduce_sum(sum);
    sq = warp_reduce_sum(sq);
    if (lane == 0) { s_sum[wid] = sum; s_sq[wid] = sq; }
    __syncthreads();

    if (wid == 0) {
        float bs = (lane < nwarps) ? s_sum[lane] : 0.0f;
        float bq = (lane < nwarps) ? s_sq[lane] : 0.0f;
        bs = warp_reduce_sum(bs);
        bq = warp_reduce_sum(bq);
        if (lane == 0) {
            float mean = bs / (float)D;
            float var = fmaxf(bq / (float)D - mean * mean, 0.0f);
            s_sum[0] = mean;
            s_sq[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    float mean = s_sum[0];
    float inv_std = s_sq[0];

    for (int i = tid; i < D; i += blockDim.x) {
        float v = (bf16_to_f32(xr[i]) - mean) * inv_std;
        v = v * gamma[i] + beta[i];
        orow[i] = f32_to_bf16(v);
    }
}

// Residual + gate: h = (h.float() + out.float() * gate).to(bf16)
__global__ void k_residual_gate_bf16(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ out,
    const float* __restrict__ gate,
    int64_t M, int D)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = M * D;
    if (idx >= total) return;
    int c = (int)(idx % D);
    float v = bf16_to_f32(h[idx]) + bf16_to_f32(out[idx]) * (gate ? gate[c] : 1.0f);
    h[idx] = f32_to_bf16(v);
}

// RMSNorm across full vector D (e.g. D=3072 for DiT Q/K norm, or D=512 / D=64 for FlashDecoder)
// Also optionally applies spatial RoPE right after norm (for DiT self-attn Q and K)!
__global__ void k_rmsnorm_spatial_rope_bf16(
    const __nv_bfloat16* __restrict__ qkv,  // [M, stride_row] bf16
    int stride_row,
    int col_offset,
    const float* __restrict__ weight,       // [D] f32
    const float* __restrict__ sp_cos,       // [span, head_dim] f32 (or nullptr to skip RoPE)
    const float* __restrict__ sp_sin,       // [span, head_dim] f32
    __nv_bfloat16* __restrict__ out,        // [M, D] bf16
    int D, int head_dim, int span, float eps)
{
    int row = blockIdx.x;
    const __nv_bfloat16* xr = qkv + (int64_t)row * stride_row + col_offset;
    __nv_bfloat16* orow = out + (int64_t)row * D;

    __shared__ float s_sq[32];
    __shared__ float s_buf[3072];  // D <= 3072
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = blockDim.x >> 5;

    float sq = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = bf16_to_f32(xr[i]);
        sq += v * v;
        if (sp_cos) s_buf[i] = v;
    }
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_sq[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float bq = (lane < nwarps) ? s_sq[lane] : 0.0f;
        bq = warp_reduce_sum(bq);
        if (lane == 0) s_sq[0] = rsqrtf(bq / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = s_sq[0];

    if (!sp_cos) {
        for (int i = tid; i < D; i += blockDim.x) {
            float v = bf16_to_f32(xr[i]) * inv_rms * weight[i];
            orow[i] = f32_to_bf16(v);
        }
    } else {
        int sp = row % span;
        const float* c_ptr = sp_cos + sp * head_dim;
        const float* s_ptr = sp_sin + sp * head_dim;
        for (int p = tid; p < D / 2; p += blockDim.x) {
            int i0 = p * 2;
            int i1 = i0 + 1;
            int hd = i0 % head_dim;
            float x0 = s_buf[i0] * inv_rms * weight[i0];
            float x1 = s_buf[i1] * inv_rms * weight[i1];
            // Wait: in PyTorch spatial RoPE takes the BF16 result of rms_norm
            x0 = bf16_to_f32(f32_to_bf16(x0));
            x1 = bf16_to_f32(f32_to_bf16(x1));
            float c = c_ptr[hd];
            float s = s_ptr[hd];
            orow[i0] = f32_to_bf16(x0 * c - x1 * s);
            orow[i1] = f32_to_bf16(x0 * s + x1 * c);
        }
    }
}

// Copy slice of strided BF16 matrix [M, stride_row] -> [M, D] (for V from fused QKV)
__global__ void k_copy_strided_bf16(
    const __nv_bfloat16* __restrict__ src, int stride_row, int col_offset,
    __nv_bfloat16* __restrict__ dst, int M, int D)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)M * D;
    if (idx >= total) return;
    int r = (int)(idx / D);
    int c = (int)(idx - (int64_t)r * D);
    dst[idx] = src[(int64_t)r * stride_row + col_offset + c];
}

// Per-row RMSNorm for FlashDecoder (handles D=512 or D=64 per head)
__global__ void k_rmsnorm_rows_bf16(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int rows, int D, float eps)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16* xr = x + (int64_t)row * D;
    __nv_bfloat16* orow = out + (int64_t)row * D;

    __shared__ float s_sq[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = blockDim.x >> 5;

    float sq = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = bf16_to_f32(xr[i]);
        sq += v * v;
    }
    sq = warp_reduce_sum(sq);
    if (nwarps == 1) {
        float inv_rms = rsqrtf(sq / (float)D + eps);
        for (int i = tid; i < D; i += blockDim.x) {
            orow[i] = f32_to_bf16(bf16_to_f32(xr[i]) * inv_rms * weight[i]);
        }
        return;
    }
    if (lane == 0) s_sq[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float bq = (lane < nwarps) ? s_sq[lane] : 0.0f;
        bq = warp_reduce_sum(bq);
        if (lane == 0) s_sq[0] = rsqrtf(bq / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = s_sq[0];
    for (int i = tid; i < D; i += blockDim.x) {
        orow[i] = f32_to_bf16(bf16_to_f32(xr[i]) * inv_rms * weight[i]);
    }
}
