// Normalisation and elementwise kernels for the ReCaVSR native executor.
//
// The rounding boundaries follow the PyTorch reference exactly:
//   * LayerNorm / RMSNorm accumulate in FP32; the reference casts the FP32
//     master weights up before the affine (diffusers FP32LayerNorm).
//   * The block modulation (scale/shift) is applied in FP32 and the result is
//     rounded once to BF16.
//   * The final output modulation uses BF16 scale/shift values that are
//     up-cast to FP32 before the multiply, matching the reference path.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "rcsr/common.hpp"

namespace rcsr {

namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float bf16_at(const __nv_bfloat16* p) {
  return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(p));
}

template <int kBlock>
__device__ __forceinline__ float block_reduce_sum(float value, float* scratch) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    value += __shfl_down_sync(0xffffffff, value, off);
  }
  if (lane == 0) scratch[warp] = value;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < kBlock / 32; ++w) total += scratch[w];
    scratch[0] = total;
  }
  __syncthreads();
  return scratch[0];
}

// LayerNorm over the last dimension; FP32 output, optional FP32 affine.
template <int kBlock>
__global__ void layernorm_kernel(const __nv_bfloat16* __restrict__ x,
                                 const __nv_bfloat16* __restrict__ weight,
                                 const __nv_bfloat16* __restrict__ bias,
                                 float* __restrict__ y, int N, float eps) {
  __shared__ float s_scratch[2 * (kBlock / 32)];
  const int row = blockIdx.x;
  const __nv_bfloat16* src = x + (size_t)row * N;
  float* dst = y + (size_t)row * N;

  float sum = 0.f;
  float sumsq = 0.f;
  for (int i = threadIdx.x; i < N; i += kBlock) {
    const float v = bf16_at(src + i);
    sum += v;
    sumsq += v * v;
  }
  const float total = block_reduce_sum<kBlock>(sum, s_scratch);
  const float total2 = block_reduce_sum<kBlock>(sumsq, s_scratch + kBlock / 32);
  const float mean = total / (float)N;
  const float var = total2 / (float)N - mean * mean;
  const float inv = rsqrtf(var + eps);
  for (int i = threadIdx.x; i < N; i += kBlock) {
    const float v = bf16_at(src + i);
    float o = (v - mean) * inv;
    if (weight != nullptr) o *= bf16_at(weight + i);
    if (bias != nullptr) o += bf16_at(bias + i);
    dst[i] = o;
  }
}

// RMSNorm over the last dimension; BF16 output (matches torch.rms_norm).
template <int kBlock>
__global__ void rmsnorm_kernel(const __nv_bfloat16* __restrict__ x,
                                const __nv_bfloat16* __restrict__ weight,
                                __nv_bfloat16* __restrict__ y, int N, float eps) {
  __shared__ float s_scratch[kBlock / 32];
  const int row = blockIdx.x;
  const __nv_bfloat16* src = x + (size_t)row * N;
  __nv_bfloat16* dst = y + (size_t)row * N;

  float sumsq = 0.f;
  for (int i = threadIdx.x; i < N; i += kBlock) {
    const float v = bf16_at(src + i);
    sumsq += v * v;
  }
  const float total = block_reduce_sum<kBlock>(sumsq, s_scratch);
  const float inv = rsqrtf(total / (float)N + eps);
  for (int i = threadIdx.x; i < N; i += kBlock) {
    const float v = bf16_at(src + i);
    const float w = weight ? bf16_at(weight + i) : 1.0f;
    dst[i] = __float2bfloat16(v * inv * w);
  }
}

// y = x * (1 + scale) + shift   (scale/shift FP32, x FP32, y BF16)
__global__ void scale_shift_kernel(const float* __restrict__ x,
                                   const float* __restrict__ scale,
                                   const float* __restrict__ shift,
                                   __nv_bfloat16* __restrict__ y, int M, int N) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= M * N) return;
  const int col = idx % N;
  y[idx] = __float2bfloat16(x[idx] * (1.0f + scale[col]) + shift[col]);
}

// Same, but the scale/shift values are BF16 (final output normalisation).
__global__ void scale_shift_bf16_kernel(const float* __restrict__ x,
                                        const __nv_bfloat16* __restrict__ scale,
                                        const __nv_bfloat16* __restrict__ shift,
                                        __nv_bfloat16* __restrict__ y, int M, int N) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= M * N) return;
  const int col = idx % N;
  const float sc = bf16_at(scale + col);
  const float sh = bf16_at(shift + col);
  y[idx] = __float2bfloat16(x[idx] * (1.0f + sc) + sh);
}

// residual = (hidden.float() + x * gate).to(BF16)
__global__ void residual_gate_kernel(const __nv_bfloat16* __restrict__ hidden,
                                     const __nv_bfloat16* __restrict__ x,
                                     const float* __restrict__ gate,
                                     __nv_bfloat16* __restrict__ out, int M, int N) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= M * N) return;
  const int col = idx % N;
  const float h = bf16_at(hidden + idx);
  out[idx] = __float2bfloat16(h + bf16_at(x + idx) * gate[col]);
}

// residual = hidden + x  (BF16 addition, used by the cross attention branch)
__global__ void residual_add_kernel(const __nv_bfloat16* __restrict__ a,
                                    const __nv_bfloat16* __restrict__ b,
                                    __nv_bfloat16* __restrict__ out, int count) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  out[idx] = __float2bfloat16(bf16_at(a + idx) + bf16_at(b + idx));
}

__global__ void silu_kernel(const __nv_bfloat16* __restrict__ x,
                            __nv_bfloat16* __restrict__ y, int count) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  y[idx] = __float2bfloat16(silu(bf16_at(x + idx)));
}

// Splits the fused QKV projection into q / k / v, applies the QK RMSNorm over
// the full (heads*dim) vector and the spatial rotary embedding.
//
//   qkv    : [M, 3*heads*dim] BF16
//   q/k/v  : [M, heads*dim] BF16 (q and k are rotated)
//   spatial: [tokens_per_latent, head_dim] FP32 cos/sin
__global__ void split_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ norm_q,
    const __nv_bfloat16* __restrict__ norm_k,
    const float* __restrict__ spatial_cos, const float* __restrict__ spatial_sin,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out, int M, int heads, int dim,
    int tokens_per_latent, float eps) {
  __shared__ float s_scratch[2 * (kThreads / 32)];
  const int token = blockIdx.x;
  const int total = heads * dim;
  const __nv_bfloat16* q_src = qkv + (size_t)token * 3 * total;
  const __nv_bfloat16* k_src = q_src + total;
  const __nv_bfloat16* v_src = k_src + total;

  float ssq_q = 0.f;
  float ssq_k = 0.f;
  for (int i = threadIdx.x; i < total; i += kThreads) {
    const float qv = bf16_at(q_src + i);
    const float kv = bf16_at(k_src + i);
    ssq_q += qv * qv;
    ssq_k += kv * kv;
  }
  const float sum_q = block_reduce_sum<kThreads>(ssq_q, s_scratch);
  const float sum_k = block_reduce_sum<kThreads>(ssq_k, s_scratch + kThreads / 32);
  const float inv_q = rsqrtf(sum_q / (float)total + eps);
  const float inv_k = rsqrtf(sum_k / (float)total + eps);

  const int spatial_row = token % tokens_per_latent;
  const float* cos_row = spatial_cos + (size_t)spatial_row * dim;
  const float* sin_row = spatial_sin + (size_t)spatial_row * dim;

  const int pairs = total >> 1;
  for (int p = threadIdx.x; p < pairs; p += kThreads) {
    const int i0 = p * 2;
    const int i1 = i0 + 1;

    // The reference rounds the RMS-norm output to BF16 before the rotary.
    const float qe = bf16_round_to_float(bf16_at(q_src + i0) * inv_q * bf16_at(norm_q + i0));
    const float qo = bf16_round_to_float(bf16_at(q_src + i1) * inv_q * bf16_at(norm_q + i1));
    const float ke = bf16_round_to_float(bf16_at(k_src + i0) * inv_k * bf16_at(norm_k + i0));
    const float ko = bf16_round_to_float(bf16_at(k_src + i1) * inv_k * bf16_at(norm_k + i1));

    // The rotary table holds one entry per head dimension, so the index has to
    // be taken inside the head.
    const float c = cos_row[i0 % dim];
    const float s = sin_row[i0 % dim];
    q_out[(size_t)token * total + i0] = __float2bfloat16(qe * c - qo * s);
    q_out[(size_t)token * total + i1] = __float2bfloat16(qe * s + qo * c);
    k_out[(size_t)token * total + i0] = __float2bfloat16(ke * c - ko * s);
    k_out[(size_t)token * total + i1] = __float2bfloat16(ke * s + ko * c);
  }
  for (int i = threadIdx.x; i < total; i += kThreads) {
    v_out[(size_t)token * total + i] = v_src[i];
  }
}

}  // namespace

void layernorm_fp32(const void* x, const void* weight, const void* bias, void* y,
                    int M, int N, float eps, cudaStream_t stream) {
  if (M <= 0) return;
  const __nv_bfloat16* in = reinterpret_cast<const __nv_bfloat16*>(x);
  const __nv_bfloat16* w = reinterpret_cast<const __nv_bfloat16*>(weight);
  const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(bias);
  float* out = reinterpret_cast<float*>(y);
  layernorm_kernel<kThreads><<<M, kThreads, 0, stream>>>(in, w, b, out, N, eps);
}

void rmsnorm_bf16(const void* x, const void* weight, void* y, int M, int N,
                  float eps, cudaStream_t stream) {
  if (M <= 0) return;
  const __nv_bfloat16* in = reinterpret_cast<const __nv_bfloat16*>(x);
  const __nv_bfloat16* w = reinterpret_cast<const __nv_bfloat16*>(weight);
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(y);
  rmsnorm_kernel<kThreads><<<M, kThreads, 0, stream>>>(in, w, out, N, eps);
}

void scale_shift_bf16(const void* x, const void* scale, const void* shift, void* y,
                      int M, int N, cudaStream_t stream) {
  const int total = M * N;
  const int threads = 256;
  const int blocks = (total + threads - 1) / threads;
  scale_shift_kernel<<<blocks, threads, 0, stream>>>(
      reinterpret_cast<const float*>(x), reinterpret_cast<const float*>(scale),
      reinterpret_cast<const float*>(shift), reinterpret_cast<__nv_bfloat16*>(y), M, N);
}

void scale_shift_out_bf16(const void* x, const void* scale, const void* shift, void* y,
                          int M, int N, cudaStream_t stream) {
  const int total = M * N;
  const int threads = 256;
  const int blocks = (total + threads - 1) / threads;
  scale_shift_bf16_kernel<<<blocks, threads, 0, stream>>>(
      reinterpret_cast<const float*>(x), reinterpret_cast<const __nv_bfloat16*>(scale),
      reinterpret_cast<const __nv_bfloat16*>(shift),
      reinterpret_cast<__nv_bfloat16*>(y), M, N);
}

void residual_gate_bf16(const void* hidden, const void* x, const void* gate, void* out,
                        int M, int N, cudaStream_t stream) {
  const int total = M * N;
  const int threads = 256;
  const int blocks = (total + threads - 1) / threads;
  residual_gate_kernel<<<blocks, threads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(hidden), reinterpret_cast<const __nv_bfloat16*>(x),
      reinterpret_cast<const float*>(gate), reinterpret_cast<__nv_bfloat16*>(out), M, N);
}

void residual_add_bf16(const void* a, const void* b, void* out, int count,
                       cudaStream_t stream) {
  const int threads = 256;
  const int blocks = (count + threads - 1) / threads;
  residual_add_kernel<<<blocks, threads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(a), reinterpret_cast<const __nv_bfloat16*>(b),
      reinterpret_cast<__nv_bfloat16*>(out), count);
}

void silu_bf16(const void* x, void* y, int count, cudaStream_t stream) {
  const int threads = 256;
  const int blocks = (count + threads - 1) / threads;
  silu_kernel<<<blocks, threads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<__nv_bfloat16*>(y),
      count);
}

void split_rope_qkv(const void* qkv, const void* norm_q, const void* norm_k,
                    const void* spatial_cos, const void* spatial_sin, void* q_out,
                    void* k_out, void* v_out, int M, int heads, int dim,
                    int tokens_per_latent, float eps, cudaStream_t stream) {
  split_rope_kernel<<<M, kThreads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(qkv),
      reinterpret_cast<const __nv_bfloat16*>(norm_q),
      reinterpret_cast<const __nv_bfloat16*>(norm_k),
      reinterpret_cast<const float*>(spatial_cos), reinterpret_cast<const float*>(spatial_sin),
      reinterpret_cast<__nv_bfloat16*>(q_out), reinterpret_cast<__nv_bfloat16*>(k_out),
      reinterpret_cast<__nv_bfloat16*>(v_out), M, heads, dim, tokens_per_latent, eps);
}

}  // namespace rcsr
