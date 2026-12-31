// LQ conditioning projection for the ReCaVSR DiT.
//
// Mirrors recavsr_infer/models/lq_proj.py::LQ4xProj.forward_streaming:
//   1. 16x16 pixel unshuffle (RGB -> 768 channels on the 1/16 grid);
//   2. two causal 3D convolutions (4x3x3 kernels, temporal stride 2);
//   3. channel RMS norm + SiLU after each convolution;
//   4. a linear projection to the transformer width.
//
// The convolutions are evaluated as an implicit GEMM: the im2col matrix is
// materialised in chunks and handed to the tensor-core GEMM, which keeps the
// kernel shape identical to the reference (kernel 4x3x3, padding 0x1x1).

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "rcsr/common.hpp"
#include "rcsr/gemm.hpp"

namespace rcsr {

namespace {

constexpr int kBlock = 256;

__device__ __forceinline__ float bf16_at(const __nv_bfloat16* p) {
  return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(p));
}

// RGB [T][3][H][W] -> unshuffled [T][H/16][W/16][768] (channel last).
__global__ void unshuffle_kernel(const __nv_bfloat16* __restrict__ rgb,
                                 __nv_bfloat16* __restrict__ out, int T, int H, int W) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = T * (H / 16) * (W / 16) * 3;
  if (idx >= total) return;
  const int c = idx % 3;
  const int rest = idx / 3;
  const int x = (rest % (W / 16));
  const int rest2 = rest / (W / 16);
  const int y = (rest2 % (H / 16));
  const int t = rest2 / (H / 16);
  const int ox = x * 16;
  const int oy = y * 16;
  const __nv_bfloat16* src = rgb + ((size_t)t * 3 + c) * H * W;
  __nv_bfloat16* dst = out + ((size_t)t * (H / 16) * (W / 16) * 768) + (size_t)(y * (W / 16) + x) * 768;
  const int base = c * 256;
#pragma unroll
  for (int ph = 0; ph < 16; ++ph) {
    const __nv_bfloat16* row = src + (size_t)(oy + ph) * W + ox;
#pragma unroll
    for (int pw = 0; pw < 16; ++pw) {
      dst[base + ph * 16 + pw] = row[pw];
    }
  }
}

// im2col for convolution 1 (RGB source, 16x16 blocks).
// A[row][k] with k = (tap, kh, kw, c, ph, pw).
//   row   -> (frame, y, x) of the output grid
//   st    -> out_base + stride_t*frame - (taps-1) + tap, clamped at 0
//   index -> st - buffer_base (the buffer starts at global frame buffer_base)
// row_base lets the caller materialise a chunk of the matrix without
// recomputing the first rows of every chunk.
__global__ void im2col_rgb_kernel(const __nv_bfloat16* __restrict__ unsh,
                                  __nv_bfloat16* __restrict__ A, int rows, int K, int gx,
                                  int gy, int cdim, int taps, int out_base, int buffer_base,
                                  int stride_t, int stride_y, int stride_x, int row_base) {
  const int local = blockIdx.x;   // the row inside the chunk (the GEMM reads A[0..rows))
  const int row = row_base + local;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  __nv_bfloat16* dst = A + (size_t)local * K;
  const int frame = row / (gx * gy);
  const int rem = row - frame * gx * gy;
  const int y = rem / gx;
  const int x = rem % gx;
  for (int k = warp * 32 + lane; k < K; k += nwarps * 32) {
    int rest = k;
    const int pw = rest % 16; rest /= 16;
    const int ph = rest % 16; rest /= 16;
    const int c = rest % 3; rest /= 3;
    const int kw = rest % 3; rest /= 3;
    const int kh = rest % 3; rest /= 3;
    const int tap = rest;
    int st = out_base + stride_t * frame + tap;
    if (st < 0) st = 0;
    const int sy = y * stride_y + kh - 1;
    const int sx = x * stride_x + kw - 1;
    float v = 0.f;
    if (sy >= 0 && sy < gy && sx >= 0 && sx < gx) {
      v = bf16_at(unsh + ((size_t)(st - buffer_base) * gy + sy) * gx * cdim +
                  (size_t)sx * cdim + (c * 256 + ph * 16 + pw));
    }
    dst[k] = __float2bfloat16(v);
  }
}

// im2col for convolution 2 (token source, channel last).
// A[row][k] with k = (tap, kh, kw, c).
// The output grid (out_w x out_h) and the source grid (src_w x src_h) differ
// whenever the convolution has a spatial stride.
__global__ void im2col_tokens_kernel(const __nv_bfloat16* __restrict__ src,
                                     __nv_bfloat16* __restrict__ A, int rows, int K,
                                     int out_w, int out_h, int src_w, int src_h, int cdim,
                                     int taps, int out_base, int buffer_base, int stride_t,
                                     int stride_y, int stride_x, int row_base) {
  const int local = blockIdx.x;   // the row inside the chunk (the GEMM reads A[0..rows))
  const int row = row_base + local;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  __nv_bfloat16* dst = A + (size_t)local * K;
  const int frame = row / (out_w * out_h);
  const int rem = row - frame * out_w * out_h;
  const int y = rem / out_w;
  const int x = rem % out_w;
  for (int k = warp * 32 + lane; k < K; k += nwarps * 32) {
    int rest = k;
    const int c = rest % cdim; rest /= cdim;
    const int kw = rest % 3; rest /= 3;
    const int kh = rest % 3; rest /= 3;
    const int tap = rest;
    int st = out_base + stride_t * frame + tap;
    if (st < 0) st = 0;
    const int sy = y * stride_y + kh - 1;
    const int sx = x * stride_x + kw - 1;
    float v = 0.f;
    if (sy >= 0 && sy < src_h && sx >= 0 && sx < src_w) {
      v = bf16_at(src + ((size_t)(st - buffer_base) * src_h + sy) * src_w * cdim +
                  (size_t)sx * cdim + c);
    }
    dst[k] = __float2bfloat16(v);
  }
}

// Channel RMS norm (over the innermost channel axis) + SiLU, in place.
__global__ void channel_norm_silu_kernel(__nv_bfloat16* __restrict__ x, int positions,
                                         int channels, const __nv_bfloat16* __restrict__ weight,
                                         float eps) {
  const int pos = blockIdx.x;
  __nv_bfloat16* p = x + (size_t)pos * channels;
  float sumsq = 0.f;
  for (int c = threadIdx.x; c < channels; c += blockDim.x) {
    const float v = bf16_at(p + c);
    sumsq += v * v;
  }
  __shared__ float s_part[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sumsq += __shfl_down_sync(0xffffffff, sumsq, off);
  if (lane == 0) s_part[warp] = sumsq;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.f;
#pragma unroll
    for (int w = 0; w < blockDim.x / 32; ++w) t += s_part[w];
    s_part[0] = t;
  }
  __syncthreads();
  const float inv = rsqrtf(s_part[0] / (float)channels + eps);
  for (int c = threadIdx.x; c < channels; c += blockDim.x) {
    const float v = bf16_at(p + c);
    // The reference rounds the normalised value to BF16 before the SiLU.
    // Note: bf16_round_to_float keeps the bit pattern; routing through
    // bf16_to_float(uint16_t) would convert the value, not the bits.
    const float n = bf16_round_to_float(v * inv * bf16_at(weight + c));
    p[c] = __float2bfloat16(silu(n));
  }
}

}  // namespace

// Materialises the pixel unshuffled LQ input.
// rgb: [T][3][H][W] BF16 ; out: [T][H/16][W/16][768] BF16
void lq_unshuffle(const void* rgb, void* out, int T, int H, int W, cudaStream_t stream) {
  const int total = T * (H / 16) * (W / 16) * 3;
  unshuffle_kernel<<<(total + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(rgb),
      reinterpret_cast<__nv_bfloat16*>(out), T, H, W);
}

void lq_im2col_rgb(const void* unsh, void* A, int rows, int K, int gx, int gy, int cdim,
                   int taps, int out_base, int buffer_base, int stride_t, int stride_y,
                   int stride_x, int row_base, cudaStream_t stream) {
  im2col_rgb_kernel<<<rows, 128, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(unsh), reinterpret_cast<__nv_bfloat16*>(A), rows,
      K, gx, gy, cdim, taps, out_base, buffer_base, stride_t, stride_y, stride_x, row_base);
}

void lq_im2col_tokens(const void* src, void* A, int rows, int K, int out_w, int out_h,
                      int src_w, int src_h, int cdim, int taps, int out_base, int buffer_base,
                      int stride_t, int stride_y, int stride_x, int row_base,
                      cudaStream_t stream) {
  im2col_tokens_kernel<<<rows, 128, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(src), reinterpret_cast<__nv_bfloat16*>(A), rows, K,
      out_w, out_h, src_w, src_h, cdim, taps, out_base, buffer_base, stride_t, stride_y,
      stride_x, row_base);
}

void lq_channel_norm_silu(void* x, int positions, int channels, const void* weight,
                          float eps, cudaStream_t stream) {
  channel_norm_silu_kernel<<<positions, 256, 0, stream>>>(
      reinterpret_cast<__nv_bfloat16*>(x), positions, channels,
      reinterpret_cast<const __nv_bfloat16*>(weight), eps);
}

}  // namespace rcsr
