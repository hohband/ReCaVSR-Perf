#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

using BF16 = __nv_bfloat16;
using namespace nvcuda;

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    char buf_[256]; snprintf(buf_, sizeof(buf_), "CUDA error %s at %s:%d", \
    cudaGetErrorString(e_), __FILE__, __LINE__); throw std::runtime_error(buf_); } } while (0)

__device__ __forceinline__ float bf2f(BF16 x) { return __bfloat162float(x); }
__device__ __forceinline__ BF16 f2bf(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float fast_exp(float x) { return exp2f(x * 1.4426950408889634f); }

static __global__ void gemm_bf16_kernel(
    const BF16* __restrict__ A, const BF16* __restrict__ B,
    const BF16* __restrict__ bias, BF16* __restrict__ C,
    int M, int N, int K, int activation, bool vectorized) {
    __shared__ BF16 As[64 * 32];
    __shared__ BF16 Bs[32 * 64];
    const int m0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 64;
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int wm = (warp / 2) * 32;
    const int wn = (warp % 2) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            wmma::fill_fragment(acc[i][j], 0.0f);
    for (int k0 = 0; k0 < K; k0 += 32) {
        if (vectorized && K % 8 == 0 && N % 8 == 0) {
            for (int i = tid * 8; i < 64 * 32; i += blockDim.x * 8) {
                const int m = i / 32, k = i % 32;
                const int gm = m0 + m, gk = k0 + k;
                int4 value = {};
                if (gm < M && gk < K)
                    value = *reinterpret_cast<const int4*>(A + (int64_t)gm * K + gk);
                *reinterpret_cast<int4*>(As + i) = value;
            }
            for (int i = tid * 8; i < 32 * 64; i += blockDim.x * 8) {
                const int k = i / 64, n = i % 64;
                const int gk = k0 + k, gn = n0 + n;
                int4 value = {};
                if (gk < K && gn < N)
                    value = *reinterpret_cast<const int4*>(B + (int64_t)gk * N + gn);
                *reinterpret_cast<int4*>(Bs + i) = value;
            }
        } else {
            for (int i = tid; i < 64 * 32; i += blockDim.x) {
                const int m = i / 32, k = i % 32;
                const int gm = m0 + m, gk = k0 + k;
                As[i] = (gm < M && gk < K) ? A[(int64_t)gm * K + gk] : f2bf(0.0f);
            }
            for (int i = tid; i < 32 * 64; i += blockDim.x) {
                const int k = i / 64, n = i % 64;
                const int gk = k0 + k, gn = n0 + n;
                Bs[i] = (gk < K && gn < N) ? B[(int64_t)gk * N + gn] : f2bf(0.0f);
            }
        }
        __syncthreads();
        for (int k = 0; k < 32; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, BF16, wmma::row_major> af[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, BF16, wmma::row_major> bf[2];
            for (int i = 0; i < 2; ++i) {
                wmma::load_matrix_sync(af[i], As + (wm + i * 16) * 32 + k, 32);
                wmma::load_matrix_sync(bf[i], Bs + k * 64 + wn + i * 16, 64);
            }
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j)
                    wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        __syncthreads();
    }
    __shared__ float Cs[64 * 64];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(Cs + (wm + i * 16) * 64 + wn + j * 16,
                                    acc[i][j], 64, wmma::mem_row_major);
    __syncthreads();
    for (int i = tid; i < 64 * 64; i += blockDim.x) {
        const int m = i / 64, n = i % 64;
        const int gm = m0 + m, gn = n0 + n;
        if (gm < M && gn < N) {
            float v = Cs[i] + (bias ? bf2f(bias[gn]) : 0.0f);
            if (activation == 1) {
                v = 0.5f * v * (1.0f + tanhf(0.7978845608028654f *
                    (v + 0.044715f * v * v * v)));
            } else if (activation == 2) {
                v = v / (1.0f + expf(-v));
            }
            C[(int64_t)gm * N + gn] = f2bf(v);
        }
    }
}

static __global__ void gemm_bf16_64x128_kernel(
    const BF16* __restrict__ A, const BF16* __restrict__ B,
    const BF16* __restrict__ bias, BF16* __restrict__ C,
    int M, int N, int K, int activation, bool vectorized) {
    __shared__ BF16 As[64 * 32];
    __shared__ BF16 Bs[32 * 128];
    __shared__ float Cs[64 * 128];
    const int m0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 128;
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int wm = (warp / 4) * 32;
    const int wn = (warp % 4) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            wmma::fill_fragment(acc[i][j], 0.0f);
    for (int k0 = 0; k0 < K; k0 += 32) {
        if (vectorized && K % 8 == 0 && N % 8 == 0) {
            for (int i = tid * 8; i < 64 * 32; i += blockDim.x * 8) {
                const int m = i / 32, k = i % 32;
                const int gm = m0 + m, gk = k0 + k;
                int4 value = {};
                if (gm < M && gk < K) value = *reinterpret_cast<const int4*>(A + (int64_t)gm * K + gk);
                *reinterpret_cast<int4*>(As + i) = value;
            }
            for (int i = tid * 8; i < 32 * 128; i += blockDim.x * 8) {
                const int k = i / 128, n = i % 128;
                const int gk = k0 + k, gn = n0 + n;
                int4 value = {};
                if (gk < K && gn < N) value = *reinterpret_cast<const int4*>(B + (int64_t)gk * N + gn);
                *reinterpret_cast<int4*>(Bs + i) = value;
            }
        } else {
            for (int i = tid; i < 64 * 32; i += blockDim.x) {
                const int m = i / 32, k = i % 32;
                const int gm = m0 + m, gk = k0 + k;
                As[i] = (gm < M && gk < K) ? A[(int64_t)gm * K + gk] : f2bf(0.0f);
            }
            for (int i = tid; i < 32 * 128; i += blockDim.x) {
                const int k = i / 128, n = i % 128;
                const int gk = k0 + k, gn = n0 + n;
                Bs[i] = (gk < K && gn < N) ? B[(int64_t)gk * N + gn] : f2bf(0.0f);
            }
        }
        __syncthreads();
        for (int k = 0; k < 32; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, BF16, wmma::row_major> af[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, BF16, wmma::row_major> bf[2];
            for (int i = 0; i < 2; ++i) {
                wmma::load_matrix_sync(af[i], As + (wm + i * 16) * 32 + k, 32);
                wmma::load_matrix_sync(bf[i], Bs + k * 128 + wn + i * 16, 128);
            }
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j)
                    wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(Cs + (wm + i * 16) * 128 + wn + j * 16,
                                    acc[i][j], 128, wmma::mem_row_major);
    __syncthreads();
    for (int i = tid; i < 64 * 128; i += blockDim.x) {
        const int m = i / 128, n = i % 128;
        const int gm = m0 + m, gn = n0 + n;
        if (gm < M && gn < N) {
            float v = Cs[i] + (bias ? bf2f(bias[gn]) : 0.0f);
            if (activation == 1) {
                v = 0.5f * v * (1.0f + tanhf(0.7978845608028654f *
                    (v + 0.044715f * v * v * v)));
            } else if (activation == 2) {
                v = v / (1.0f + expf(-v));
            }
            C[(int64_t)gm * N + gn] = f2bf(v);
        }
    }
}

static __global__ void gemm_bf16_128_kernel(
    const BF16* __restrict__ A, const BF16* __restrict__ B,
    const BF16* __restrict__ bias, BF16* __restrict__ C,
    int M, int N, int K, int activation) {
    extern __shared__ unsigned char gemm_shared[];
    BF16* As = reinterpret_cast<BF16*>(gemm_shared);
    BF16* Bs = As + 128 * 32;
    float* Cs = reinterpret_cast<float*>(gemm_shared);
    const int m0 = blockIdx.y * 128;
    const int n0 = blockIdx.x * 128;
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int wm = (warp / 2) * 32;
    const int wn = (warp % 2) * 64;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][4];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
            wmma::fill_fragment(acc[i][j], 0.0f);
    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int i = tid; i < 128 * 32; i += blockDim.x) {
            const int m = i / 32, k = i % 32;
            const int gm = m0 + m, gk = k0 + k;
            As[i] = (gm < M && gk < K) ? A[(int64_t)gm * K + gk] : f2bf(0.0f);
        }
        for (int i = tid; i < 32 * 128; i += blockDim.x) {
            const int k = i / 128, n = i % 128;
            const int gk = k0 + k, gn = n0 + n;
            Bs[i] = (gk < K && gn < N) ? B[(int64_t)gk * N + gn] : f2bf(0.0f);
        }
        __syncthreads();
        for (int k = 0; k < 32; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, BF16, wmma::row_major> af[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, BF16, wmma::row_major> bf[4];
            for (int i = 0; i < 2; ++i)
                wmma::load_matrix_sync(af[i], As + (wm + i * 16) * 32 + k, 32);
            for (int j = 0; j < 4; ++j)
                wmma::load_matrix_sync(bf[j], Bs + k * 128 + wn + j * 16, 128);
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 4; ++j)
                    wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
            wmma::store_matrix_sync(Cs + (wm + i * 16) * 128 + wn + j * 16,
                                    acc[i][j], 128, wmma::mem_row_major);
    __syncthreads();
    for (int i = tid; i < 128 * 128; i += blockDim.x) {
        const int m = i / 128, n = i % 128;
        const int gm = m0 + m, gn = n0 + n;
        if (gm < M && gn < N) {
            float v = Cs[i] + (bias ? bf2f(bias[gn]) : 0.0f);
            if (activation == 1) {
                v = 0.5f * v * (1.0f + tanhf(0.7978845608028654f *
                    (v + 0.044715f * v * v * v)));
            } else if (activation == 2) {
                v = v / (1.0f + expf(-v));
            }
            C[(int64_t)gm * N + gn] = f2bf(v);
        }
    }
}

static __global__ void gemm_bf16_scalar_kernel(
    const BF16* __restrict__ A, const BF16* __restrict__ B,
    const BF16* __restrict__ bias, BF16* __restrict__ C,
    int M, int N, int K, int activation) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (m >= M || n >= N) return;
    float sum = bias ? bf2f(bias[n]) : 0.0f;
    for (int k = 0; k < K; ++k)
        sum += bf2f(A[(int64_t)m * K + k]) * bf2f(B[(int64_t)k * N + n]);
    if (activation == 1)
        sum = 0.5f * sum * (1.0f + tanhf(0.7978845608028654f *
            (sum + 0.044715f * sum * sum * sum)));
    else if (activation == 2)
        sum = sum / (1.0f + expf(-sum));
    C[(int64_t)m * N + n] = f2bf(sum);
}

static void gemm(const BF16* A, const BF16* B, const BF16* bias, BF16* C,
          int M, int N, int K, int activation = 0, cudaStream_t stream = nullptr) {
    if (N < 64 || M < 16) {
        dim3 block(128), grid((N + 127) / 128, M);
        gemm_bf16_scalar_kernel<<<grid, block, 0, stream>>>(A, B, bias, C, M, N, K, activation);
    } else if (N >= 128 && getenv("RECAVSR_GEMM64X128")) {
        dim3 block(256), grid((N + 127) / 128, (M + 63) / 64);
        gemm_bf16_64x128_kernel<<<grid, block, 0, stream>>>(A, B, bias, C, M, N, K, activation,
                                                             getenv("RECAVSR_GEMM_VEC") != nullptr);
    } else if (N >= 128 && getenv("RECAVSR_GEMM128")) {
        static bool configured = false;
        if (!configured) {
            CUDA_CHECK(cudaFuncSetAttribute(gemm_bf16_128_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize, 128 * 128 * 4));
            configured = true;
        }
        dim3 block(256), grid((N + 127) / 128, (M + 127) / 128);
        gemm_bf16_128_kernel<<<grid, block, 128 * 128 * 4, stream>>>(A, B, bias, C, M, N, K, activation);
    } else {
        dim3 block(128), grid((N + 63) / 64, (M + 63) / 64);
        gemm_bf16_kernel<<<grid, block, 0, stream>>>(A, B, bias, C, M, N, K, activation,
                                                     getenv("RECAVSR_GEMM_VEC") != nullptr);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool RMS>
static __global__ void norm_rows_kernel(
    const BF16* __restrict__ x, int x_stride, const void* __restrict__ weight,
    const BF16* __restrict__ bias, const float* __restrict__ mod,
    BF16* __restrict__ y, int rows, int dim, float eps, bool weight_fp32) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    float sum = 0.0f, sum2 = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float v = bf2f(x[(int64_t)row * x_stride + i]);
        sum += v;
        sum2 += v * v;
    }
    __shared__ float reduce[256];
    reduce[tid] = sum;
    __shared__ float reduce2[256];
    reduce2[tid] = sum2;
    __syncthreads();
    for (int s = blockDim.x / 2; s; s >>= 1) {
        if (tid < s) {
            reduce[tid] += reduce[tid + s];
            reduce2[tid] += reduce2[tid + s];
        }
        __syncthreads();
    }
    const float mean = reduce[0] / dim;
    const float denom = RMS ? rsqrtf(reduce2[0] / dim + eps)
                            : rsqrtf(fmaxf(reduce2[0] / dim - mean * mean + eps, 0.0f));
    for (int i = tid; i < dim; i += blockDim.x) {
        const float xv = bf2f(x[(int64_t)row * x_stride + i]);
        float v = (RMS ? xv : (xv - mean)) * denom;
        if (weight) {
            const float w = weight_fp32 ? static_cast<const float*>(weight)[i]
                                        : bf2f(static_cast<const BF16*>(weight)[i]);
            v *= w;
        }
        if (!RMS && bias) v += bf2f(bias[i]);
        if (mod) v = v * (1.0f + mod[dim + i]) + mod[i];
        y[(int64_t)row * dim + i] = f2bf(v);
    }
}

static void layer_norm(const BF16* x, const void* weight, const BF16* bias,
                const float* mod, BF16* y, int rows, int dim, float eps,
                bool weight_fp32 = false, cudaStream_t stream = nullptr) {
    norm_rows_kernel<false><<<rows, 256, 0, stream>>>(
        x, dim, weight, bias, mod, y, rows, dim, eps, weight_fp32);
    CUDA_CHECK(cudaGetLastError());
}

static void rms_norm(const BF16* x, int x_stride, const void* weight, BF16* y,
              int rows, int dim, float eps, bool weight_fp32 = false,
              cudaStream_t stream = nullptr) {
    norm_rows_kernel<true><<<rows, 256, 0, stream>>>(
        x, x_stride, weight, nullptr, nullptr, y, rows, dim, eps, weight_fp32);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void residual_kernel(BF16* hidden, const BF16* value,
                                const float* gate, int count, int dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float g = gate ? gate[i % dim] : 1.0f;
    hidden[i] = f2bf(bf2f(hidden[i]) + bf2f(value[i]) * g);
}

static void residual(BF16* hidden, const BF16* value, const float* gate,
              int count, int dim, cudaStream_t stream = nullptr) {
    residual_kernel<<<(count + 255) / 256, 256, 0, stream>>>(hidden, value, gate, count, dim);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void mul_silu_kernel(const BF16* gate, const BF16* up, BF16* out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float g = bf2f(gate[i]);
        const BF16 s = f2bf(g / (1.0f + expf(-g)));
        out[i] = f2bf(bf2f(s) * bf2f(up[i]));
    }
}

static void mul_silu(const BF16* gate, const BF16* up, BF16* out, int count,
              cudaStream_t stream = nullptr) {
    mul_silu_kernel<<<(count + 255) / 256, 256, 0, stream>>>(gate, up, out, count);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void add_kernel(BF16* a, const BF16* b, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) a[i] = f2bf(bf2f(a[i]) + bf2f(b[i]));
}

static void add(BF16* a, const BF16* b, int count, cudaStream_t stream = nullptr) {
    add_kernel<<<(count + 255) / 256, 256, 0, stream>>>(a, b, count);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void resize_bilinear_kernel(
    const uint8_t* __restrict__ source, BF16* __restrict__ dest,
    int source_offset, int valid, int block_frames,
    int in_h, int in_w, int out_h, int out_w) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = 3 * block_frames * out_h * out_w;
    if (index >= count) return;
    const int x = index % out_w;
    const int y = (index / out_w) % out_h;
    const int t = (index / ((int64_t)out_w * out_h)) % block_frames;
    const int c = index / ((int64_t)out_w * out_h * block_frames);
    const float fx = (x + 0.5f) * in_w / out_w - 0.5f;
    const float fy = (y + 0.5f) * in_h / out_h - 0.5f;
    const int x0 = floorf(fx), y0 = floorf(fy);
    const int x1 = x0 + 1, y1 = y0 + 1;
    const float ax = fx - x0, ay = fy - y0;
    const int cx0 = min(max(x0, 0), in_w - 1), cx1 = min(max(x1, 0), in_w - 1);
    const int cy0 = min(max(y0, 0), in_h - 1), cy1 = min(max(y1, 0), in_h - 1);
    const int st = source_offset + min(t, valid - 1);
    const uint8_t* frame = source + (int64_t)st * in_h * in_w * 3;
    const float v00 = frame[(cy0 * in_w + cx0) * 3 + c];
    const float v01 = frame[(cy0 * in_w + cx1) * 3 + c];
    const float v10 = frame[(cy1 * in_w + cx0) * 3 + c];
    const float v11 = frame[(cy1 * in_w + cx1) * 3 + c];
    const float v = (v00 * (1 - ax) + v01 * ax) * (1 - ay) +
                    (v10 * (1 - ax) + v11 * ax) * ay;
    dest[index] = f2bf(v / 127.5f - 1.0f);
}

static void resize_bilinear(const uint8_t* source, BF16* dest, int source_offset,
                     int valid, int block_frames, int in_h, int in_w,
                     int out_h, int out_w, cudaStream_t stream = nullptr) {
    const int count = 3 * block_frames * out_h * out_w;
    resize_bilinear_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
        source, dest, source_offset, valid, block_frames, in_h, in_w, out_h, out_w);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void im2col_lq_kernel(
    const BF16* __restrict__ current, const BF16* __restrict__ previous,
    BF16* __restrict__ output, int out_t, int out_h, int out_w,
    int channels, int kernel_t, int temporal_stride, int spatial_stride,
    int current_frames, bool prefix, bool pixel_unshuffle) {
    const int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int K = channels * kernel_t * 9;
    const int64_t total = (int64_t)out_t * out_h * out_w * K;
    if (index >= total) return;
    const int k = index % K;
    const int64_t m = index / K;
    const int ox = m % out_w;
    const int oy = (m / out_w) % out_h;
    const int ot = m / ((int64_t)out_w * out_h);
    const int kw = k % 3;
    const int kh = (k / 3) % 3;
    const int kt = (k / 9) % kernel_t;
    const int c = k / (9 * kernel_t);
    const int iy = oy * spatial_stride + kh - 1;
    const int ix = ox * spatial_stride + kw - 1;
    float value = 0.0f;
    if (iy >= 0 && ix >= 0) {
        int source_t = ot * temporal_stride + kt;
        const BF16* source = current;
        int available = current_frames;
        if (prefix) {
            const int repeats = pixel_unshuffle ? 3 : 3;
            if (source_t < repeats) source_t = 0;
            else source_t -= repeats;
        } else {
            const int history = 2;
            if (source_t < history) {
                source = previous;
                available = history;
            } else {
                source_t -= history;
            }
        }
        if (pixel_unshuffle) {
            const int ph = (c / 16) % 16;
            const int pw = c % 16;
            const int rgb = c / 256;
            const int py = iy * 16 + ph;
            const int px = ix * 16 + pw;
            if (py < out_h * 16 && px < out_w * 16) {
                const int H = out_h * 16, W = out_w * 16;
                value = bf2f(source[(((int64_t)rgb * available + source_t) * H + py) * W + px]);
            }
        } else {
            const int H = out_h * spatial_stride, W = out_w * spatial_stride;
            if (iy < H && ix < W)
                value = bf2f(source[(((int64_t)source_t * H + iy) * W + ix) * channels + c]);
        }
    }
    output[index] = f2bf(value);
}

static void im2col_lq(const BF16* current, const BF16* previous, BF16* output,
               int out_t, int out_h, int out_w, int channels, int kernel_t,
               int temporal_stride, int spatial_stride, int current_frames,
               bool prefix, bool pixel_unshuffle, cudaStream_t stream = nullptr) {
    const int K = channels * kernel_t * 9;
    const int64_t total = (int64_t)out_t * out_h * out_w * K;
    im2col_lq_kernel<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        current, previous, output, out_t, out_h, out_w, channels, kernel_t,
        temporal_stride, spatial_stride, current_frames, prefix, pixel_unshuffle);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void patchify_kernel(
    const void* __restrict__ input, BF16* __restrict__ output,
    int t, int latent_h, int latent_w, bool input_fp32) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int tokens = t * (latent_h / 2) * (latent_w / 2);
    if (index >= tokens * 192) return;
    const int k = index % 192;
    const int token = index / 192;
    const int ph = (k / 2) % 2, pw = k % 2, c = k / 4;
    const int x = token % (latent_w / 2);
    const int y = (token / (latent_w / 2)) % (latent_h / 2);
    const int f = token / ((latent_h / 2) * (latent_w / 2));
    const int iy = y * 2 + ph, ix = x * 2 + pw;
    const int64_t offset = (((int64_t)c * t + f) * latent_h + iy) * latent_w + ix;
    const float v = input_fp32 ? static_cast<const float*>(input)[offset]
                               : bf2f(static_cast<const BF16*>(input)[offset]);
    output[index] = f2bf(v);
}

static void patchify(const void* input, BF16* output, int t, int latent_h,
              int latent_w, bool input_fp32, cudaStream_t stream = nullptr) {
    const int count = t * (latent_h / 2) * (latent_w / 2) * 192;
    patchify_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
        input, output, t, latent_h, latent_w, input_fp32);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void unpatchify_kernel(
    const BF16* __restrict__ prediction, const float* __restrict__ noise,
    float* __restrict__ result, int t, int latent_h, int latent_w) {
    const int64_t output_elements = (int64_t)t * 48 * latent_h * latent_w;
    const int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= output_elements) return;
    const int x = index % latent_w;
    const int y = (index / latent_w) % latent_h;
    const int f = (index / ((int64_t)latent_h * latent_w)) % t;
    const int c = index / ((int64_t)t * latent_h * latent_w);
    const int token = (y / 2) * (latent_w / 2) + x / 2 + f * (latent_h / 2) * (latent_w / 2);
    const int k = (y % 2) * 96 + (x % 2) * 48 + c;
    result[index] = noise[index] - bf2f(prediction[(int64_t)token * 192 + k]);
}

static void unpatchify(const BF16* prediction, const float* noise, float* result,
                int t, int latent_h, int latent_w, cudaStream_t stream = nullptr) {
    const int count = t * (latent_h / 2) * (latent_w / 2) * 192;
    unpatchify_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
        prediction, noise, result, t, latent_h, latent_w);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void rope_apply_kernel(
    const BF16* __restrict__ input, const float* __restrict__ cos_table,
    const float* __restrict__ sin_table, BF16* __restrict__ output,
    BF16* __restrict__ spatial_output, int tokens, int heads, int dim) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int pairs = dim / 2;
    const int count = tokens * heads * pairs;
    if (index >= count) return;
    const int pair = index % pairs;
    const int token = index / (heads * pairs);
    const int head = (index / pairs) % heads;
    const int64_t base = ((int64_t)token * heads + head) * dim + pair * 2;
    const float even = bf2f(input[base]);
    const float odd = bf2f(input[base + 1]);
    const float c = cos_table[token * pairs + pair];
    const float s = sin_table[token * pairs + pair];
    const float re = even * c - odd * s;
    const float ro = even * s + odd * c;
    output[base] = f2bf(re);
    output[base + 1] = f2bf(ro);
    if (spatial_output) {
        spatial_output[base] = input[base];
        spatial_output[base + 1] = input[base + 1];
    }
}

static void rope_apply(const BF16* input, const float* cos_table,
                const float* sin_table, BF16* output, BF16* spatial_output,
                int tokens, int heads, int dim, cudaStream_t stream = nullptr) {
    const int count = tokens * heads * (dim / 2);
    rope_apply_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
        input, cos_table, sin_table, output, spatial_output, tokens, heads, dim);
    CUDA_CHECK(cudaGetLastError());
}

template <int D>
static __global__ void attention_local_kernel(
    const BF16* __restrict__ Q, const BF16* __restrict__ currentK,
    const BF16* __restrict__ currentV, const BF16* __restrict__ pastK,
    const BF16* __restrict__ pastV, const int* __restrict__ slots,
    BF16* __restrict__ output, int query_tokens, int query_frames, int total_frames,
    int height, int width, int cap, int heads, int kv_heads,
    int mode, int window_h, int window_w, int current_v_stride) {
    extern __shared__ unsigned char raw_shared[];
    BF16* k_shared = reinterpret_cast<BF16*>(raw_shared);
    BF16* v_shared = k_shared + 64 * D;
    BF16* probabilities = v_shared + 64 * D;
    float* scores = reinterpret_cast<float*>(probabilities + 64 * 64);
    float* accum = scores + 64 * 64;
    float* partial = reinterpret_cast<float*>(k_shared);
    float* row_max = accum + 64 * D;
    float* row_den = row_max + 64;
    float* row_corr = row_den + 64;
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int span = height * width;
    const int head = blockIdx.z;
    const int kv_head = mode == 2 ? head / (heads / kv_heads) : head;
    const int tiles_y = (height + 3) / 4;
    const int tiles_x = (width + (mode == 2 ? 15 : 7)) / (mode == 2 ? 16 : 8);
    int tile_x = blockIdx.x;
    int query_tile_t = 0;
    if (mode == 1) {
        query_tile_t = tile_x / (tiles_x * tiles_y);
        tile_x %= tiles_x * tiles_y;
    } else if (mode == 2) {
        query_tile_t = tile_x / (tiles_x * tiles_y);
        tile_x %= tiles_x * tiles_y;
    }
    const int tile_y = tile_x / tiles_x;
    tile_x %= tiles_x;
    for (int i = tid; i < 64; i += blockDim.x) {
        row_max[i] = -CUDART_INF_F;
        row_den[i] = 0.0f;
    }
    for (int i = tid; i < 64 * D; i += blockDim.x) {
        accum[i] = 0.0f;
        int token = -1;
        if (mode == 0) {
            token = blockIdx.x * 64 + i / D;
        } else {
            const int r = i / D;
            const int bh = 4, bw = mode == 2 ? 16 : 8;
            const int bt = mode == 1 ? 2 : 1;
            const int qt = query_tile_t * bt + r / (bh * bw);
            const int qy = tile_y * bh + (r / bw) % bh;
            const int qx = tile_x * bw + r % bw;
            if (qt < query_frames && qy < height && qx < width)
                token = qt * span + qy * width + qx;
        }
        if (token >= 0 && token < query_tokens)
            k_shared[i] = Q[((int64_t)token * heads + head) * D + i % D];
        else
            k_shared[i] = f2bf(0.0f);
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, BF16, wmma::row_major> query_fragments[D / 16];
    for (int k = 0; k < D; k += 16)
        wmma::load_matrix_sync(query_fragments[k / 16], k_shared + warp * 16 * D + k, D);
    __syncthreads();

    const int planes = mode == 0 ? 1 : (mode == 1 ? cap + query_frames : total_frames);
    for (int pass = 0; pass < 2; ++pass)
    for (int plane = 0; plane < planes; ++plane) {
        const BF16* sourceK = currentK;
        const BF16* sourceV = currentV;
        int source_plane = plane;
        if (mode == 1 && plane < cap) {
            const int slot = slots[plane];
            if (slot < 0) continue;
            sourceK = pastK;
            sourceV = pastV;
            source_plane = slot;
        } else if (mode == 1) {
            source_plane = plane - cap;
        }
        const int value_stride = (mode == 1 && plane >= cap) ? current_v_stride : kv_heads * D;
        int base_y = 0, base_x = 0, rows = 1, cols = span;
        if (mode == 1) {
            base_y = min(max(tile_y * 4 - window_h / 2, 0), height - min(height, window_h));
            base_x = min(max(tile_x * 8 - window_w / 2, 0), width - min(width, window_w));
            rows = min(height, window_h + 3);
            cols = min(width, window_w + 7);
        } else if (mode == 2) {
            base_y = max(tile_y * 4 - window_h / 2, 0);
            base_x = max(tile_x * 16 - window_w / 2, 0);
            rows = min(height - base_y, window_h + 3);
            cols = min(width - base_x, 64);
        }
        const int keys = mode == 0 ? span : rows * cols;
        for (int key0 = 0; key0 < keys; key0 += 64) {
            for (int i = tid; i < 64 * D; i += blockDim.x) {
                const int r = i / D, d = i % D;
                const int p = key0 + r;
                int ky = 0, kx = p;
                if (mode != 0) {
                    ky = base_y + p / cols;
                    kx = base_x + p % cols;
                }
                const bool valid = p < keys && ky < height && kx < width;
                const int token = source_plane * span + ky * width + kx;
                k_shared[i] = valid ? sourceK[((int64_t)token * kv_heads + kv_head) * D + d]
                                    : f2bf(0.0f);
                v_shared[i] = valid ? sourceV[(int64_t)token * value_stride + kv_head * D + d]
                                    : f2bf(0.0f);
            }
            __syncthreads();
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> qk[4];
            for (int j = 0; j < 4; ++j) wmma::fill_fragment(qk[j], 0.0f);
            for (int k = 0; k < D; k += 16) {
                for (int j = 0; j < 4; ++j) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, BF16, wmma::col_major> kb;
                    wmma::load_matrix_sync(kb, k_shared + (j * 16) * D + k, D);
                    wmma::mma_sync(qk[j], query_fragments[k / 16], kb, qk[j]);
                }
            }
            for (int j = 0; j < 4; ++j)
                wmma::store_matrix_sync(scores + warp * 16 * 64 + j * 16,
                                        qk[j], 64, wmma::mem_row_major);
            __syncthreads();
            if (lane < 16) {
                const int row = warp * 16 + lane;
                float maximum = row_max[row];
                for (int j = 0; j < 64; ++j) {
                    const int p = key0 + j;
                    int qy = 0, qx = 0, qt = 0;
                    if (mode == 0) {
                        qx = blockIdx.x * 64 + row;
                        qt = 0;
                    } else {
                        const int bh = 4, bw = mode == 2 ? 16 : 8;
                        const int bt = mode == 1 ? 2 : 1;
                        qt = query_tile_t * bt + row / (bh * bw);
                        qy = tile_y * bh + (row / bw) % bh;
                        qx = tile_x * bw + row % bw;
                    }
                    int ky = 0, kx = p;
                    if (mode != 0) {
                        ky = base_y + p / cols;
                        kx = base_x + p % cols;
                    }
                    bool allowed = p < keys && qx < width && qy < height && qt < query_frames;
                    if (mode == 1) {
                        const int top = min(max(qy - window_h / 2, 0), height - min(height, window_h));
                        const int left = min(max(qx - window_w / 2, 0), width - min(width, window_w));
                        allowed = allowed && ky >= top && ky < top + min(height, window_h) &&
                                  kx >= left && kx < left + min(width, window_w);
                    } else if (mode == 2) {
                        const int group = query_frames;
                        const int qgroup = (qt + total_frames - query_frames) / group;
                        const int kgroup = plane / group;
                        allowed = allowed && kgroup <= qgroup && kgroup > qgroup - (total_frames / group) &&
                                  ky >= qy - window_h / 2 && ky < qy + window_h / 2 &&
                                  kx >= qx - window_w / 2 && kx < qx + window_w / 2;
                    }
                    float score = allowed ? scores[row * 64 + j] * rsqrtf((float)D) : -CUDART_INF_F;
                    scores[row * 64 + j] = score;
                    maximum = fmaxf(maximum, score);
                }
                const float safe_max = pass == 0 ? (maximum == -CUDART_INF_F ? 0.0f : maximum) : row_max[row];
                const float correction = pass == 0 ? (row_max[row] == -CUDART_INF_F ? 0.0f : exp2f((row_max[row] - safe_max) * 1.4426950408889634f)) : 1.0f;
                float denominator = row_den[row] * correction;
                for (int j = 0; j < 64; ++j) {
                    const float score = scores[row * 64 + j];
                    const float p = score == -CUDART_INF_F ? 0.0f : exp2f((score - safe_max) * 1.4426950408889634f);
                    probabilities[row * 64 + j] = f2bf(p);
                    if (pass == 0) denominator += p;
                }
                if (pass == 0) {
                    row_max[row] = safe_max;
                    row_den[row] = denominator;
                }
                row_corr[row] = correction;
            }
            __syncthreads();
            if (pass == 0) continue;
            for (int i = tid; i < 64 * D; i += blockDim.x) {
                const int row = i / D, d = i % D;
                float value = 0.0f;
                for (int k = 0; k < 64; ++k)
                    value += bf2f(probabilities[row * 64 + k]) * bf2f(v_shared[k * D + d]);
                partial[i] = value;
            }
            __syncthreads();
            for (int i = tid; i < 64 * D; i += blockDim.x) {
                const int row = i / D;
                accum[i] = accum[i] * row_corr[row] + partial[i];
            }
            __syncthreads();
        }
    }
    if (mode == 1 && blockIdx.x == 50 && blockIdx.z == 0 && tid == 0)
        printf("ATTN_BLOCK50 den=%f max=%f accum=%f prob=%f\n", row_den[16], row_max[16], accum[16 * D], bf2f(probabilities[16 * 64]));
    for (int i = tid; i < 64 * D; i += blockDim.x) {
        const int row = i / D, d = i % D;
        int token = -1;
        if (mode == 0) {
            token = blockIdx.x * 64 + row;
        } else {
            const int bh = 4, bw = mode == 2 ? 16 : 8;
            const int bt = mode == 1 ? 2 : 1;
            const int qt = query_tile_t * bt + row / (bh * bw);
            const int qy = tile_y * bh + (row / bw) % bh;
            const int qx = tile_x * bw + row % bw;
            if (qt < query_frames && qy < height && qx < width)
                token = qt * span + qy * width + qx;
        }
        if (token >= 0 && token < query_tokens) {
            const float value = accum[i] / fmaxf(row_den[row], 1e-20f);
            output[((int64_t)token * heads + head) * D + d] = f2bf(value);
        }
    }
}

static void attention_cross(const BF16* Q, const BF16* K, const BF16* V, BF16* out,
                     int tokens, int heads, cudaStream_t stream = nullptr) {
    constexpr int D = 128;
    const int shared = (2 * 64 * D + 64 * 64) * 2 + (64 * 64 + 64 * D) * 4 + 3 * 64 * 4;
    CUDA_CHECK(cudaFuncSetAttribute(attention_local_kernel<D>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    dim3 grid((tokens + 63) / 64, 1, heads);
    attention_local_kernel<D><<<grid, 128, shared, stream>>>(
        Q, K, V, nullptr, nullptr, nullptr, out, tokens, 1, 1, 1, 512,
        0, heads, heads, 0, 0, 0, heads * 128);
    CUDA_CHECK(cudaGetLastError());
}

static void attention_dit(const BF16* Q, const BF16* currentK, const BF16* currentV,
                   const BF16* pastK, const BF16* pastV, const int* slots,
                   BF16* out, int frames, int height, int width, int cap,
                   int current_v_stride = 3072, cudaStream_t stream = nullptr) {
    constexpr int D = 128;
    const int shared = (2 * 64 * D + 64 * 64) * 2 + (64 * 64 + 64 * D) * 4 + 3 * 64 * 4;
    CUDA_CHECK(cudaFuncSetAttribute(attention_local_kernel<D>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    const int spatial = ((height + 3) / 4) * ((width + 7) / 8);
    dim3 grid(spatial * ((frames + 1) / 2), 1, 24);
    attention_local_kernel<D><<<grid, 128, shared, stream>>>(
        Q, currentK, currentV, pastK, pastV, slots, out, frames * height * width,
        frames, frames, height, width, cap, 24, 24, 1, 22, 40, current_v_stride);
    CUDA_CHECK(cudaGetLastError());
}

static void attention_flash(const BF16* Q, const BF16* K, const BF16* V, BF16* out,
                     int query_frames, int total_frames, int height, int width,
                     cudaStream_t stream = nullptr) {
    constexpr int D = 64;
    const int shared = (2 * 64 * D + 64 * 64) * 2 + (64 * 64 + 64 * D) * 4 + 3 * 64 * 4;
    CUDA_CHECK(cudaFuncSetAttribute(attention_local_kernel<D>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    const int span = height * width;
    const int spatial = ((height + 3) / 4) * ((width + 15) / 16);
    dim3 grid(spatial * query_frames, 1, 8);
    const int tokens = query_frames * span;
    attention_local_kernel<D><<<grid, 128, shared, stream>>>(
        Q, K, V, nullptr, nullptr, nullptr, out, tokens, query_frames, total_frames,
        height, width, 0, 8, 2, 2, 24, 24, 128);
    CUDA_CHECK(cudaGetLastError());
}
