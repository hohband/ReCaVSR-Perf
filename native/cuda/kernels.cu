#include "kernels.cuh"
#include <mma.h>
#include <cmath>
#include <cstdio>

using namespace nvcuda;
namespace recavsr {
void gemm128(const bf16*,const bf16*,const bf16*,bf16*,int,int,int,GemmEpilogue,cudaStream_t);
void gemm_wide(const bf16*,const bf16*,const bf16*,bf16*,int,int,int,GemmEpilogue,cudaStream_t);
void gemm_ultra(const bf16*,const bf16*,const bf16*,bf16*,int,int,int,GemmEpilogue,cudaStream_t);

__device__ __forceinline float to_float(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline bf16 to_bf16(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline float gelu_tanh(float x) {
  return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}
__device__ __forceinline float silu(float x) { return x / (1.0f + expf(-x)); }

// 64x64 CTA, four warps, K=32. Weights stay [N,K], consumed as col-major B.
__global__ void __launch_bounds__(128) gemm_kernel(
    const bf16* __restrict__ A, const bf16* __restrict__ B,
    const bf16* __restrict__ bias, bf16* __restrict__ C,
    int M, int N, int K, int epilogue) {
  constexpr int BM = 64, BN = 64, BK = 32, PAD = 8, LD = BK + PAD;
  __shared__ union Storage {
    struct { bf16 a[BM * LD]; bf16 b[BN * LD]; } ab;
    float c[BM * BN];
  } s;
  const int tid = threadIdx.x, warp = tid >> 5;
  const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);
  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int idx = tid * 8; idx < BM * BK; idx += 128 * 8) {
      int r = idx / BK, k = idx % BK;
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        int gm = m0 + r, gk = k0 + k + z;
        s.ab.a[r * LD + k + z] = (gm < M && gk < K) ? A[(int64_t)gm * K + gk] : to_bf16(0.0f);
      }
    }
    for (int idx = tid * 8; idx < BN * BK; idx += 128 * 8) {
      int r = idx / BK, k = idx % BK;
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        int gn = n0 + r, gk = k0 + k + z;
        s.ab.b[r * LD + k + z] = (gn < N && gk < K) ? B[(int64_t)gn * K + gk] : to_bf16(0.0f);
      }
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> a[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> b[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        wmma::load_matrix_sync(a[i], s.ab.a + (wm + i * 16) * LD + kk, LD);
        wmma::load_matrix_sync(b[i], s.ab.b + (wn + i * 16) * LD + kk, LD);
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j)
        wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j)
    wmma::store_matrix_sync(s.c + (wm + i * 16) * BN + wn + j * 16,
                            acc[i][j], BN, wmma::mem_row_major);
  __syncthreads();
  for (int idx = tid; idx < BM * BN; idx += 128) {
    int r = idx / BN, n = idx % BN, gm = m0 + r, gn = n0 + n;
    if (gm < M && gn < N) {
      float x = s.c[idx];
      if (bias) x += to_float(bias[gn]);
      if (epilogue == 1) x = gelu_tanh(x);
      else if (epilogue == 2) x = silu(x);
      C[(int64_t)gm * N + gn] = to_bf16(x);
    }
  }
}

void gemm(const bf16* a, const bf16* b, const bf16* bias, bf16* c,
          int m, int n, int k, GemmEpilogue epilogue, cudaStream_t stream) {
  if(m>=1024&&n>=512){gemm_wide(a,b,bias,c,m,n,k,epilogue,stream);return;}
  dim3 grid((n + 63) / 64, (m + 63) / 64);
  gemm_kernel<<<grid, 128, 0, stream>>>(a, b, bias, c, m, n, k, (int)epilogue);
}

__global__ void residual_gate_kernel(bf16* h, const bf16* v, const float* gate,
                                     int rows, int channels) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < (int64_t)rows * channels) {
    int c = (int)(i % channels);
    h[i] = to_bf16(to_float(h[i]) + to_float(v[i]) * gate[c]);
  }
}
void add_residual_gate(bf16* h, const bf16* v, const float* g, int r, int c, cudaStream_t s) {
  int64_t n = (int64_t)r * c; residual_gate_kernel<<<(n + 255) / 256, 256, 0, s>>>(h, v, g, r, c);
}
__global__ void residual_kernel(bf16* h, const bf16* v, int64_t n) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) h[i] = to_bf16(to_float(h[i]) + to_float(v[i]));
}
void add_residual(bf16* h, const bf16* v, int64_t n, cudaStream_t s) {
  residual_kernel<<<(n + 255) / 256, 256, 0, s>>>(h, v, n);
}
__global__ void add3_kernel(bf16* h, const bf16* a, const bf16* b, int64_t n) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) h[i] = to_bf16(to_float(h[i]) + to_float(a[i]) + to_float(b[i]));
}
void add_tensors(bf16* h, const bf16* a, const bf16* b, int64_t n, cudaStream_t s) {
  add3_kernel<<<(n + 255) / 256, 256, 0, s>>>(h, a, b, n);
}

__global__ void rms_kernel(const bf16* x, const float* w, bf16* y, int C, float eps) {
  int row = blockIdx.x, tid = threadIdx.x;
  __shared__ float red[256];
  float sum = 0;
  for (int c = tid; c < C; c += 256) { float v = to_float(x[(int64_t)row * C + c]); sum += v * v; }
  red[tid] = sum; __syncthreads();
  for (int d = 128; d; d >>= 1) { if (tid < d) red[tid] += red[tid + d]; __syncthreads(); }
  float scale = rsqrtf(red[0] / C + eps);
  for (int c = tid; c < C; c += 256) {
    int64_t i = (int64_t)row * C + c;
    y[i] = to_bf16(to_float(x[i]) * scale * w[c]);
  }
}
void rms_norm(const bf16* x, const float* w, bf16* y, int r, int c, float e, cudaStream_t s) {
  rms_kernel<<<r, 256, 0, s>>>(x, w, y, c, e);
}

__global__ void layer_norm_kernel(const bf16* x, const float* w, const float* b,
                                  const float* scale, const float* shift,
                                  bf16* y, int C, float eps) {
  int row = blockIdx.x, tid = threadIdx.x;
  __shared__ float red[256];
  float sum = 0;
  for (int c = tid; c < C; c += 256) sum += to_float(x[(int64_t)row * C + c]);
  red[tid] = sum; __syncthreads();
  for (int d = 128; d; d >>= 1) { if (tid < d) red[tid] += red[tid + d]; __syncthreads(); }
  float mean = red[0] / C;
  __syncthreads();
  float var = 0;
  for (int c = tid; c < C; c += 256) { float d = to_float(x[(int64_t)row * C + c]) - mean; var += d * d; }
  red[tid] = var; __syncthreads();
  for (int d = 128; d; d >>= 1) { if (tid < d) red[tid] += red[tid + d]; __syncthreads(); }
  float inv = rsqrtf(red[0] / C + eps);
  for (int c = tid; c < C; c += 256) {
    int64_t i = (int64_t)row * C + c;
    float v = (to_float(x[i]) - mean) * inv;
    if (w) v = v * w[c] + b[c];
    if (scale) v = v * (1.0f + scale[c]) + shift[c];
    y[i] = to_bf16(v);
  }
}
void layer_norm(const bf16* x, const float* w, const float* b, const float* sc,
                const float* sh, bf16* y, int r, int c, float e, cudaStream_t s) {
  layer_norm_kernel<<<r, 256, 0, s>>>(x, w, b, sc, sh, y, c, e);
}

__global__ void swiglu_kernel(const bf16* gu, const bf16* bias, bf16* out, int H) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y;
  if (row < gridDim.y && i < H) {
    int64_t base = (int64_t)row * (2 * H) + i;
    float g = to_float(gu[base]) + (bias ? to_float(bias[i]) : 0.0f);
    float u = to_float(gu[base + H]) + (bias ? to_float(bias[H + i]) : 0.0f);
    out[(int64_t)row * H + i] = to_bf16(silu(g) * u);
  }
}
void swiglu(const bf16* gu, const bf16* bias, bf16* out, int rows, int h, cudaStream_t s) {
  dim3 grid((h + 255) / 256, rows); swiglu_kernel<<<grid, 256, 0, s>>>(gu, bias, out, h);
}
__global__ void gelu_kernel(const bf16* x, bf16* y, int64_t n) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = to_bf16(gelu_tanh(to_float(x[i])));
}
void gelu(const bf16* x, bf16* y, int64_t n, cudaStream_t s) { gelu_kernel<<<(n + 255) / 256, 256, 0, s>>>(x, y, n); }

__global__ void dit_qkv_kernel(const bf16* qkv, const bf16* bias, const float* qw,
                               const float* kw, const float* cs, const float* sn,
                               bf16* q, bf16* k, bf16* v, int span) {
  int token = blockIdx.x, tid = threadIdx.x;
  constexpr int C = 3072, H = 24, D = 128;
  __shared__ float red[256];
  const bf16* src = qkv + (int64_t)token * (3 * C);
  float sq = 0, sk = 0;
  for (int c = tid; c < C; c += 256) {
    float a = to_float(src[c]) + (bias ? to_float(bias[c]) : 0.0f);
    float b = to_float(src[C + c]) + (bias ? to_float(bias[C + c]) : 0.0f);
    sq += a * a; sk += b * b;
  }
  red[tid] = sq; __syncthreads();
  for (int d = 128; d; d >>= 1) { if (tid < d) red[tid] += red[tid + d]; __syncthreads(); }
  float qs = rsqrtf(red[0] / C + 1e-6f); __syncthreads();
  red[tid] = sk; __syncthreads();
  for (int d = 128; d; d >>= 1) { if (tid < d) red[tid] += red[tid + d]; __syncthreads(); }
  float ks = rsqrtf(red[0] / C + 1e-6f);
  int si = token % span;
  for (int c = tid; c < C; c += 256) {
    int d = c % D;
    float a = (to_float(src[c]) + (bias ? to_float(bias[c]) : 0.0f)) * qs * qw[c];
    float b = (to_float(src[C + c]) + (bias ? to_float(bias[C + c]) : 0.0f)) * ks * kw[c];
    int partner = d ^ 1;
    int cp = c - d + partner;
    float ap = (to_float(src[cp]) + (bias ? to_float(bias[cp]) : 0.0f)) * qs * qw[cp];
    float bp = (to_float(src[C + cp]) + (bias ? to_float(bias[C + cp]) : 0.0f)) * ks * kw[cp];
    float sign = (d & 1) ? 1.0f : -1.0f;
    a = a * cs[si * D + d] + ap * sn[si * D + d] * sign;
    b = b * cs[si * D + d] + bp * sn[si * D + d] * sign;
    int64_t o = (int64_t)token * C + c;
    q[o] = to_bf16(a); k[o] = to_bf16(b);
    v[o] = to_bf16(to_float(src[2 * C + c]) + (bias ? to_float(bias[2 * C + c]) : 0.0f));
  }
}
void prepare_dit_qkv(const bf16* x, const bf16* b, const float* qw, const float* kw,
                     const float* cs, const float* sn, bf16* q, bf16* k, bf16* v,
                     int tokens, int span, cudaStream_t s) {
  dit_qkv_kernel<<<tokens, 256, 0, s>>>(x, b, qw, kw, cs, sn, q, k, v, span);
}

} // namespace recavsr
