// ReCaVSR native CUDA kernels (sm_80+ mma.sync / cp.async, sm_120 target).
// All arithmetic boundaries mirror the PyTorch eager path of the baseline:
// BF16 tensor-core GEMMs with FP32 accumulate, FP32 norms, BF16 rounding at the
// same points as the reference implementation.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>
#include <stdio.h>

#define CK_CUDA(x)                                                                     \
    do {                                                                               \
        cudaError_t e_ = (x);                                                          \
        if (e_ != cudaSuccess) {                                                       \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_),         \
                    __FILE__, __LINE__);                                               \
            exit(2);                                                                   \
        }                                                                              \
    } while (0)

typedef __nv_bfloat16 bf16;
typedef __nv_bfloat162 bf162;

__device__ __forceinline__ float ldf(const bf16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ uint32_t pack_bf16(float a, float b) {
    bf162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ float lo_f(uint32_t v) {
    bf162 x = *reinterpret_cast<bf162*>(&v);
    return __bfloat162float(x.x);
}
__device__ __forceinline__ float hi_f(uint32_t v) {
    bf162 x = *reinterpret_cast<bf162*>(&v);
    return __bfloat162float(x.y);
}
__device__ __forceinline__ bf16 to_bf(float a) { return __float2bfloat16_rn(a); }

__device__ __forceinline__ void mma16816(float& d0, float& d1, float& d2, float& d3, uint32_t a0,
                                         uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            const void* smem_addr) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_addr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2,
                                                  uint32_t& r3, const void* smem_addr) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_addr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src, bool pred) {
    uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(gmem_src),
                 "r"(sz));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ float gelu_tanh(float x) {
    const float kBeta = 0.7978845608028654f, kKappa = 0.044715f;
    float x3 = x * x * x;
    float inner = kBeta * (x + kKappa * x3);
    return 0.5f * x * (1.0f + tanhf(inner));
}
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

// ---------------------------------------------------------------------------
// GEMM: C[M,N] = A[M,K] * B[N,K]^T (+bias) with epilogue. A,B BF16 row-major.
// ldc defaults to N when 0.
// ---------------------------------------------------------------------------
struct GemmParams {
    bf16* out;
    int M, N, K, lda, ldb, ldc;
    const bf16* bias_bf16;   // [N] or null
    const float* bias_f32;   // [N] or null
    const bf16* res;         // [M,N] residual input (row-major ldc) or null
    const float* gate;       // [N] or null
};
enum class Epilogue { Bias, Gelu, GateResidual, Residual };

template <Epilogue EPI>
__device__ __forceinline__ float gemm_epilogue_value(float acc, int rr, int cc, const GemmParams& p) {
    float v = acc;
    if (p.bias_bf16) v += ldf(p.bias_bf16 + cc);
    if (p.bias_f32) v += p.bias_f32[cc];
    float hb = __bfloat162float(to_bf(v));  // the BF16 GEMM output as materialised by PyTorch
    if constexpr (EPI == Epilogue::Gelu) return gelu_tanh(hb);
    if constexpr (EPI == Epilogue::GateResidual)
        return ldf(p.res + (long)rr * p.ldc + cc) + hb * p.gate[cc];
    if constexpr (EPI == Epilogue::Residual) return ldf(p.res + (long)rr * p.ldc + cc) + hb;
    return hb;
}

template <Epilogue EPI>
__device__ __forceinline__ void gemm_epilogue_store(const GemmParams& p, int row0, int col0,
                                                    const float* c, int lane) {
    int r = row0 + (lane >> 2);
    int cbase = col0 + 2 * (lane & 3);
#pragma unroll
    for (int half = 0; half < 2; half++) {
        int rr = r + 8 * half;
        if (rr >= p.M) continue;
        int cc = cbase;
        float v0 = gemm_epilogue_value<EPI>(c[2 * half], rr, cc, p);
        if (cc + 1 < p.N) {
            float v1 = gemm_epilogue_value<EPI>(c[2 * half + 1], rr, cc + 1, p);
            *reinterpret_cast<uint32_t*>(p.out + (long)rr * p.ldc + cc) = pack_bf16(v0, v1);
        } else if (cc < p.N) {
            p.out[(long)rr * p.ldc + cc] = to_bf(v0);
        }
    }
}

template <int BM, int BN, int BK, int WM, int WN, int STAGES, Epilogue EPI>
__global__ void __launch_bounds__(WM * WN * 32)
    gemm_bf16_kernel(const bf16* __restrict__ A, const bf16* __restrict__ B, GemmParams p) {
    constexpr int WP_M = BM / WM;
    constexpr int WP_N = BN / WN;
    constexpr int MT = WP_M / 16;
    constexpr int NT = WP_N / 8;
    constexpr int KT = BK / 16;
    constexpr int PAD = 8;
    extern __shared__ bf16 smem[];
    bf16* As = smem;                            // [STAGES][BM][BK+PAD]
    bf16* Bs = smem + STAGES * BM * (BK + PAD); // [STAGES][BN][BK+PAD]
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp / WN, wn = warp % WN;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int nthreads = WM * WN * 32;
    constexpr int CHUNKS_PER_STAGE = (BM + BN) * BK / 8;
    constexpr int CA = BM * BK / 8;

    auto load_stage = [&](int s, int k0) {
#pragma unroll
        for (int i = tid; i < CHUNKS_PER_STAGE; i += nthreads) {
            int ci = i;
            bf16* dst;
            const bf16* src;
            bool pred;
            if (ci < CA) {
                int r = ci / (BK / 8), cc = ci % (BK / 8);
                int gr = m0 + r, gc = k0 + cc * 8;
                pred = (gr < p.M) && (gc < p.K);
                src = A + (long)gr * p.lda + gc;
                dst = As + s * BM * (BK + PAD) + r * (BK + PAD) + cc * 8;
            } else {
                ci -= CA;
                int r = ci / (BK / 8), cc = ci % (BK / 8);
                int gr = n0 + r, gc = k0 + cc * 8;
                pred = (gr < p.N) && (gc < p.K);
                src = B + (long)gr * p.ldb + gc;
                dst = Bs + s * BN * (BK + PAD) + r * (BK + PAD) + cc * 8;
            }
            cp_async16(dst, src, pred);
        }
        cp_async_commit();
    };

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; i++)
        for (int j = 0; j < NT; j++)
            for (int q = 0; q < 4; q++) acc[i][j][q] = 0.f;

    const int num_k = (p.K + BK - 1) / BK;
#pragma unroll
    for (int s = 0; s < STAGES - 1; s++) {
        if (s < num_k) load_stage(s, s * BK);
        else cp_async_commit();
    }
    auto smem_a = [&](int s, int r, int c8) {
        return As + s * BM * (BK + PAD) + r * (BK + PAD) + c8 * 8;
    };
    auto smem_b = [&](int s, int r, int c8) {
        return Bs + s * BN * (BK + PAD) + r * (BK + PAD) + c8 * 8;
    };

    for (int kb = 0; kb < num_k; kb++) {
        int s = kb % STAGES;
        cp_async_wait<STAGES - 2>();  // oldest (STAGES-2 newer groups may stay pending)
        __syncthreads();
        if (kb + STAGES - 1 < num_k) load_stage((s + STAGES - 1) % STAGES, (kb + STAGES - 1) * BK);
        else cp_async_commit();
#pragma unroll
        for (int kt = 0; kt < KT; kt++) {
            uint32_t a[MT][4], b[NT / 2][4];
#pragma unroll
            for (int i = 0; i < MT; i++) {
                int mat = lane >> 3;
                int r = wm * WP_M + i * 16 + ((mat & 1) ? 8 : 0) + (lane & 7);
                int c8 = kt * 2 + ((mat & 2) ? 1 : 0);
                ldmatrix_x4(a[i][0], a[i][1], a[i][2], a[i][3], smem_a(s, r, c8));
            }
#pragma unroll
            for (int j = 0; j < NT / 2; j++) {
                int mat = lane >> 3;
                int n = wn * WP_N + j * 16 + ((mat & 1) ? 8 : 0) + (lane & 7);
                int c8 = kt * 2 + ((mat & 2) ? 1 : 0);
                uint32_t r0, r1, r2, r3;
                ldmatrix_x4(r0, r1, r2, r3, smem_b(s, n, c8));
                b[j][0] = r0;  // tile 2j   . b0 (k0-7)
                b[j][1] = r2;  // tile 2j   . b1 (k8-15)
                b[j][2] = r1;  // tile 2j+1 . b0
                b[j][3] = r3;  // tile 2j+1 . b1
            }
#pragma unroll
            for (int i = 0; i < MT; i++)
#pragma unroll
                for (int j = 0; j < NT / 2; j++) {
                    mma16816(acc[i][2 * j][0], acc[i][2 * j][1], acc[i][2 * j][2], acc[i][2 * j][3],
                             a[i][0], a[i][1], a[i][2], a[i][3], b[j][0], b[j][1]);
                    mma16816(acc[i][2 * j + 1][0], acc[i][2 * j + 1][1], acc[i][2 * j + 1][2],
                             acc[i][2 * j + 1][3], a[i][0], a[i][1], a[i][2], a[i][3], b[j][2],
                             b[j][3]);
                }
        }
        __syncthreads();
    }
    const int row_base = m0 + wm * WP_M, col_base = n0 + wn * WP_N;
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
        for (int j = 0; j < NT; j++)
            gemm_epilogue_store<EPI>(p, row_base + i * 16, col_base + j * 8, acc[i][j], lane);
}

template <int BM, int BN, int BK, int WM, int WN, int STAGES, Epilogue EPI>
void gemm_launch(const bf16* A, const bf16* B, const GemmParams& p, cudaStream_t stream) {
    dim3 grid((p.N + BN - 1) / BN, (p.M + BM - 1) / BM);
    size_t smem = STAGES * (BM + BN) * (BK + 8) * 2;
    auto k = gemm_bf16_kernel<BM, BN, BK, WM, WN, STAGES, EPI>;
    static int configured = 0;
    if (!configured) {
        int dev = 0, optin = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        cudaFuncAttributes attr{};
        cudaFuncGetAttributes(&attr, k);
        CK_CUDA(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)attr.sharedSizeBytes));
        configured = 1;
    }
    k<<<grid, WM * WN * 32, smem, stream>>>(A, B, p);
}

// Public GEMM entry. Tile 128x128x32, 4x2 warps, 3 stages.
template <Epilogue EPI>
void gemm(const bf16* A, const bf16* B, GemmParams p, cudaStream_t stream) {
#ifdef NATIVE_DEBUG_LAUNCH
    if (getenv("NATIVE_TRACE_GEMM")) fprintf(stderr, "[gemm] epi=%d A=%p B=%p out=%p M=%d N=%d K=%d ldc=%d bias=%p res=%p gate=%p\n", (int)EPI, (const void*)A, (const void*)B, (void*)p.out, p.M, p.N, p.K, p.ldc, (const void*)p.bias_bf16, (const void*)p.res, (const void*)p.gate);
#endif
    if (!p.lda) p.lda = p.K;
    if (!p.ldb) p.ldb = p.K;
    if (!p.ldc) p.ldc = p.N;
    gemm_launch<128, 128, 32, 4, 2, 3, EPI>(A, B, p, stream);
}

// ---------------------------------------------------------------------------
// Norms
// ---------------------------------------------------------------------------
template <int NT>
__device__ __forceinline__ void block_mean_var(const float* sh_sum, const float* sh_sq, int nwarps,
                                               float& mean, float& rstd, int D) {
    __shared__ float s_mean, s_rstd;
    if (threadIdx.x == 0) {
        float s = 0.f, q = 0.f;
        for (int i = 0; i < nwarps; i++) { s += sh_sum[i]; q += sh_sq[i]; }
        float m = s / D;
        s_mean = m;
        s_rstd = rsqrtf(q / D - m * m + 1e-6f);
    }
    __syncthreads();
    mean = s_mean;
    rstd = s_rstd;
}

template <bool AFFINE>
__device__ __forceinline__ void layernorm_body(const bf16* x, const float* ops, const float* shift,
                                               const bf16* w, const bf16* b, bf16* out, int D) {
    constexpr int NT = 256, PER = 12;
    int t = blockIdx.x;
    const bf16* xr = x + (long)t * D;
    float v[PER];
    float sum = 0.f, sumsq = 0.f;
#pragma unroll
    for (int i = 0; i < PER; i++) {
        v[i] = ldf(xr + threadIdx.x + i * NT);
        sum += v[i];
        sumsq += v[i] * v[i];
    }
    __shared__ float red[2][NT / 32];
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, off);
        sumsq += __shfl_down_sync(0xffffffff, sumsq, off);
    }
    if ((threadIdx.x & 31) == 0) {
        red[0][threadIdx.x >> 5] = sum;
        red[1][threadIdx.x >> 5] = sumsq;
    }
    __syncthreads();
    float mean, rstd;
    block_mean_var<NT>(red[0], red[1], NT / 32, mean, rstd, D);
    bf16* orow = out + (long)t * D;
#pragma unroll
    for (int i = 0; i < PER; i++) {
        int c = threadIdx.x + i * NT;
        float n = (v[i] - mean) * rstd;
        if constexpr (AFFINE) orow[c] = to_bf(n * ldf(w + c) + ldf(b + c));
        else orow[c] = to_bf(n * ops[c] + shift[c]);
    }
}

// FP32 LayerNorm (no affine) over D=3072 modulated: bf16(ln(x)*one_plus_scale[c] + shift[c])
__global__ void layernorm_mod_kernel(const bf16* __restrict__ x, const float* __restrict__ ops,
                                     const float* __restrict__ shift, bf16* __restrict__ out,
                                     int D) {
    layernorm_body<false>(x, ops, shift, nullptr, nullptr, out, D);
}
// LayerNorm with affine (norm2): bf16((x-mean)*rstd*w[c] + b[c])
__global__ void layernorm_affine_kernel(const bf16* __restrict__ x, const bf16* __restrict__ w,
                                        const bf16* __restrict__ b, bf16* __restrict__ out, int D) {
    layernorm_body<true>(x, nullptr, nullptr, w, b, out, D);
}

// RMSNorm over D (D % 128 == 0) with FP32 weight, eps param, in/out BF16 [rows,D]. 128 threads/row.
// SILU: y = bf16(x*rstd*w) first (ChannelRMSNorm casts to BF16), then bf16(silu(y)).
template <bool SILU>
__global__ void rmsnorm_f32w_kernel(const bf16* __restrict__ x, const float* __restrict__ w,
                                    bf16* __restrict__ out, int D, float eps) {
    int t = blockIdx.x;
    const bf16* xr = x + (long)t * D;
    int per = D / 128;
    float v[24];
    float sumsq = 0.f;
    for (int i = 0; i < per; i++) {
        v[i] = ldf(xr + threadIdx.x + i * 128);
        sumsq += v[i] * v[i];
    }
    for (int off = 16; off > 0; off >>= 1) sumsq += __shfl_down_sync(0xffffffff, sumsq, off);
    __shared__ float red[4];
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sumsq;
    __syncthreads();
    float rstd = rsqrtf((red[0] + red[1] + red[2] + red[3]) / D + eps);
    bf16* orow = out + (long)t * D;
    for (int i = 0; i < per; i++) {
        int c = threadIdx.x + i * 128;
        float y = __bfloat162float(to_bf(v[i] * rstd * w[c]));
        if constexpr (SILU) y = silu(y);
        orow[c] = to_bf(y);
    }
}

// Strided-row variant (D = 64, 64 threads per row): out[t][c] = bf16(in[t][off+c] * rstd * w[c])
__global__ void rmsnorm64_strided_kernel(const bf16* __restrict__ x, long in_stride, int in_off,
                                         const float* __restrict__ w, bf16* __restrict__ out,
                                         float eps) {
    long t = blockIdx.x;  // (token, kv head) row: exactly one 64-wide head per block
    const bf16* xr = x + (t >> 1) * in_stride + in_off + (t & 1) * 64;
    float v = ldf(xr + threadIdx.x);
    float sumsq = v * v;
    for (int off = 16; off > 0; off >>= 1) sumsq += __shfl_down_sync(0xffffffff, sumsq, off);
    __shared__ float red[2];
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sumsq;
    __syncthreads();
    float rstd = rsqrtf((red[0] + red[1]) / 64 + eps);
    out[t * 64 + threadIdx.x] = to_bf(v * rstd * w[threadIdx.x]);
}

// Row copy of 16-byte chunks: dst[r][c] = src[r*src_stride + off + c], rows x cols8 chunks
__global__ void copy_rows_kernel(const bf16* __restrict__ src, long src_stride, int off,
                                 bf16* __restrict__ dst, int cols8) {
    long g = (long)(blockIdx.x * blockDim.x + threadIdx.x);
    long r = g / cols8, c = g % cols8;
    *reinterpret_cast<uint4*>(dst + r * cols8 * 8 + c * 8) =
        *reinterpret_cast<const uint4*>(src + r * src_stride + off + c * 8);
}

// DiT Q/K preparation: RMSNorm over D (BF16 weight, eps 1e-6) -> BF16 -> rotary.
// SPATIAL: use spatial pair tables [tokens][D/2] (cos/sin). TEMPORAL: first TD pairs use
// the temporal table at tpos[token]. in/out [T][D].
template <bool SPATIAL, bool TEMPORAL>
__global__ void rmsnorm_rope_kernel(const bf16* __restrict__ x, long x_stride, const bf16* __restrict__ w,
                                    const float* __restrict__ sp_cos, const float* __restrict__ sp_sin,
                                    const float* __restrict__ t_cos, const float* __restrict__ t_sin,
                                    const int* __restrict__ tpos, bf16* __restrict__ out, int D,
                                    int TD, int tpp) {
    int t = blockIdx.x;
    const bf16* xr = x + (long)t * x_stride;
    constexpr int PER = 24;
    float v[PER];
    float sumsq = 0.f;
#pragma unroll
    for (int i = 0; i < PER; i++) {
        v[i] = ldf(xr + threadIdx.x + i * 128);
        sumsq += v[i] * v[i];
    }
    for (int off = 16; off > 0; off >>= 1) sumsq += __shfl_down_sync(0xffffffff, sumsq, off);
    __shared__ float red[4];
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sumsq;
    __syncthreads();
    float rstd = rsqrtf((red[0] + red[1] + red[2] + red[3]) / D + 1e-6f);
    const float* tc = nullptr;
    const float* ts = nullptr;
    if constexpr (TEMPORAL) {  // tpos is per latent plane: token t belongs to plane t / tpp
        tc = t_cos + (long)tpos[t / tpp] * 22;
        ts = t_sin + (long)tpos[t / tpp] * 22;
    }
    bf16* orow = out + (long)t * D;
#pragma unroll
    for (int i = 0; i < PER / 2; i++) {
        int pair = threadIdx.x + i * 128;
        int d = 2 * pair;
        // pairs handled by this thread: elements v[2i], v[2i+1]? No: element index = tid + i*128;
        // pair p maps to elements 2p, 2p+1 -> re-read from registers is impossible; reload pair.
        float e = ldf(xr + d) * rstd * ldf(w + d);
        float o = ldf(xr + d + 1) * rstd * ldf(w + d + 1);
        uint32_t eb = pack_bf16(e, o);
        e = lo_f(eb);
        o = hi_f(eb);
        float r0 = e, r1 = o;
        if constexpr (SPATIAL) {
            int dp = pair & 63;
            float c, s;
            int spos = t % 1200;  // spatial table is indexed by (y, x) position within a latent frame
            if constexpr (TEMPORAL) {
                if (dp < TD) { c = tc[dp]; s = ts[dp]; }
                else { c = sp_cos[spos * 64 + dp]; s = sp_sin[spos * 64 + dp]; }
            } else {
                c = sp_cos[spos * 64 + dp];
                s = sp_sin[spos * 64 + dp];
            }
            r0 = e * c - o * s;
            r1 = e * s + o * c;
        }
        *reinterpret_cast<uint32_t*>(orow + d) = pack_bf16(r0, r1);
    }
}

// out = bf16(float(a) + float(b)), n elements (2 per thread)
__global__ void add_bf16_kernel(const bf16* __restrict__ a, const bf16* __restrict__ b,
                                bf16* __restrict__ out, long n) {
    long i = (long)(blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i + 1 < n) {
        uint32_t x = *reinterpret_cast<const uint32_t*>(a + i);
        uint32_t y = *reinterpret_cast<const uint32_t*>(b + i);
        *reinterpret_cast<uint32_t*>(out + i) =
            pack_bf16(lo_f(x) + lo_f(y), hi_f(x) + hi_f(y));
    } else if (i < n) {
        out[i] = to_bf(ldf(a + i) + ldf(b + i));
    }
}

// out = bf16(silu(a)) over n elements
__global__ void silu_kernel(const bf16* __restrict__ x, bf16* __restrict__ out, long n) {
    long i = (long)(blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i + 1 < n) {
        uint32_t v = *reinterpret_cast<const uint32_t*>(x + i);
        *reinterpret_cast<uint32_t*>(out + i) = pack_bf16(silu(lo_f(v)), silu(hi_f(v)));
    } else if (i < n) {
        out[i] = to_bf(silu(ldf(x + i)));
    }
}

// SwiGLU: gate_up [T, 2H] -> out [T, H] = bf16(silu(gate) [rounded bf16] * up)
__global__ void swiglu_kernel(const bf16* __restrict__ gate_up, bf16* __restrict__ out, int H) {
    long t = blockIdx.x;
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        float g = __bfloat162float(to_bf(silu(ldf(gate_up + t * 2 * H + c))));
        float u = ldf(gate_up + t * 2 * H + H + c);
        out[t * H + c] = to_bf(g * u);
    }
}

// SiLU over [rows][H] (spatial projection activation)
__global__ void silu_rows_kernel(const bf16* __restrict__ x, bf16* __restrict__ out, int H) {
    long t = blockIdx.x;
    for (int c = threadIdx.x; c < H; c += blockDim.x)
        out[t * H + c] = to_bf(silu(ldf(x + t * H + c)));
}

// FlashDecoder 3D RoPE on [tokens][heads][64]; token -> (f, y, x); f = tok/TPF + frame0.
// cos = [cos_t[f](16) | cos_h[y](24) | cos_w[x](24)] (repeat_interleaved tables).
__global__ void __launch_bounds__(256)
rope3d_kernel(bf16* __restrict__ x, const float* __restrict__ cos_t, const float* __restrict__ sin_t,
              const float* __restrict__ cos_h, const float* __restrict__ sin_h,
              const float* __restrict__ cos_w, const float* __restrict__ sin_w, int heads, int W,
              int tokens_per_frame, int frame0) {
    long tok = blockIdx.x;
    int f = (int)(tok / tokens_per_frame) + frame0, rem = (int)(tok % tokens_per_frame);
    int y = rem / W, xcol = rem % W;
    int h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (h >= heads) return;
    int d = 2 * lane;
    int seg = d < 16 ? 0 : (d < 40 ? 1 : 2);
    float c, s;
    if (seg == 0) { c = cos_t[f * 16 + d]; s = sin_t[f * 16 + d]; }
    else if (seg == 1) { c = cos_h[y * 24 + (d - 16)]; s = sin_h[y * 24 + (d - 16)]; }
    else { c = cos_w[xcol * 24 + (d - 40)]; s = sin_w[xcol * 24 + (d - 40)]; }
    bf16* p = x + tok * heads * 64 + h * 64;
    float e = ldf(p + d), o = ldf(p + d + 1);
    *reinterpret_cast<uint32_t*>(p + d) = pack_bf16(e * c - o * s, e * s + o * c);
}

// ---------------------------------------------------------------------------
// Local windowed attention: DiT paired local attention / cross attention / FlashDecoder GQA.
// Q [tokens][HQ][D] (token stride q_tok_stride, head stride q_head_stride).
// Planes: explicit K/V pointers (DiT) or grouped (FlashDecoder: planes of R frames, visible
// groups (g-1, g) for query group g). Key (ky,kx) of plane pl at k[pl] + ((ky*KW + kx)*key_stride)
// + kv_head*kv_head_stride.
// ---------------------------------------------------------------------------
constexpr int MAX_PLANES = 8;
template <int D>
struct AttParams {
    const bf16* q;
    bf16* out;
    long q_tok_stride, q_head_stride;
    int HQ, HK;                  // query heads, kv heads
    const bf16* k[MAX_PLANES];   // explicit planes (DiT)
    const bf16* v[MAX_PLANES];
    int tpos[MAX_PLANES];
    int n_planes;                // -1 -> grouped mode
    const bf16* k_base, *v_base; // grouped mode
    long plane_stride;
    int nf, R;                   // grouped: total planes, planes per group
    long key_stride, kv_head_stride;
    int QH, QW, KH, KW, WH, WW;
    int T;                       // total query tokens (raster mode)
    float scale_log2e;
    int TD;                      // temporal RoPE pairs (ROTATE_K)
    const float *t_cos, *t_sin;
};

template <int D, bool RECT, bool FULL_WIDTH, bool SHIFT, bool ROTATE_K, int TC>
__global__ void __launch_bounds__(256)
local_attention_kernel(AttParams<D> p) {
    constexpr int BM = 128, BN = 64, WARPS = 8;
    constexpr int KD = D / 16;
    constexpr int NT = BN / 8;   // 8
    constexpr int ND = D / 8;    // 16 or 8
    constexpr int QCH = D / 8;
    constexpr int TROWS = BM / (TC ? TC : 1);
    extern __shared__ bf16 smem[];
    bf16* Qs = smem;                 // [BM][D]
    bf16* Ks = Qs + BM * D;          // [BN][D]
    bf16* Vs = Ks + BN * D;          // [BN][D]
    __shared__ int16_t top_s[BM], left_s[BM];
    __shared__ int ky_s[2][BN], kx_s[2][BN];
    __shared__ int box[4];  // ktop, kleft, kbot, kright
    __shared__ int n_tiles_s, box_w_s;
    __shared__ int plane_list[MAX_PLANES];
    __shared__ int n_pl_s;
    __shared__ float tcs[MAX_PLANES][24], tsn[MAX_PLANES][24];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int head = blockIdx.z % p.HQ;
    const int plane_q = blockIdx.z / p.HQ;   // query plane (RECT) or 0
    const int kv_head = head / (p.HQ / p.HK);

    if (p.n_planes < 0) {
        if (tid == 0) {
            int g = plane_q / p.R;  // absolute group index of this block's query plane
            int lo = max(g - 1, 0) * p.R, hi = min(g + 2, p.nf / p.R) * p.R;
            int n = 0;
            for (int i = lo; i < hi; i++) plane_list[n++] = i;
            n_pl_s = n;
        }
    }
    // --- token geometry -------------------------------------------------------
    auto row_to_tok = [&](int row) -> int {
        if constexpr (RECT) {
            int r = blockIdx.y * TROWS + row / TC, c = blockIdx.x * TC + row % TC;
            return (r < p.QH && c < p.QW) ? (plane_q * p.QH + r) * p.QW + c : -1;
        } else {
            int t = blockIdx.x * BM + row;
            return t < p.T ? t : -1;
        }
    };
    auto row_top_left = [&](int row, int& top, int& left) {
        int toki = row_to_tok(row);
        if (toki < 0) { top = 1 << 20; left = 1 << 20; return; }
        int qy, qx;
        if constexpr (RECT) {
            qy = blockIdx.y * TROWS + row / TC;
            qx = blockIdx.x * TC + row % TC;
        } else {
            int local = toki % (p.QH * p.QW);
            qy = local / p.QW;
            qx = local % p.QW;
        }
        if constexpr (SHIFT) {
            // clamp upper bound must never go negative (cross attention: WH = QH, WW = KW > QW)
            top = min(max(qy - p.WH / 2, 0), max(p.QH - p.WH, 0));
            left = min(max(qx - p.WW / 2, 0), max(p.QW - p.WW, 0));
        } else {
            top = qy - p.WH / 2;
            left = qx - p.WW / 2;
        }
    };
    if (tid < BM) {
        int top, left;
        row_top_left(tid, top, left);
        top_s[tid] = (int16_t)top;
        left_s[tid] = (int16_t)left;
    }
    __syncthreads();
    if (tid == 0) {
        int tmin = 1 << 20, tmax = -(1 << 20), lmin = 1 << 20, lmax = -(1 << 20);
        for (int i = 0; i < BM; i++) {
            int t = top_s[i], l = left_s[i];
            if (t == (1 << 20)) continue;
            tmin = min(tmin, t);
            tmax = max(tmax, t);
            lmin = min(lmin, l);
            lmax = max(lmax, l);
        }
        if (tmin > tmax) { tmin = tmax = 0; lmin = lmax = 0; }
        box[0] = max(tmin, 0);
        box[1] = max(lmin, 0);
        box[2] = min(tmax + p.WH, p.KH);
        box[3] = min(lmax + p.WW, p.KW);
        int bw = box[3] - box[1];
        box_w_s = bw;
        n_tiles_s = (max(box[2] - box[0], 0) * bw + BN - 1) / BN;
    }
    const int n_planes = p.n_planes < 0 ? n_pl_s : p.n_planes;
    if (ROTATE_K && p.n_planes > 0) {
        for (int i = tid; i < n_planes * p.TD; i += 256) {
            int pl = i / p.TD, d = i % p.TD;
            tcs[pl][d] = p.t_cos[p.tpos[pl] * 22 + d];
            tsn[pl][d] = p.t_sin[p.tpos[pl] * 22 + d];
        }
    }
    __syncthreads();
    const int ktop = box[0], kleft = box[1], box_w = box_w_s, n_tiles = n_tiles_s;
    const int box_n = (box[2] - ktop) * box_w;
    if (n_tiles == 0) return;

    // --- Q tile to smem -------------------------------------------------------
    const bf16* qbase = p.q + head * p.q_head_stride;
    for (int i = tid; i < BM * QCH; i += 256) {
        int t = i / QCH, d8 = i % QCH;
        int toki = row_to_tok(t);
        bool valid = toki >= 0;
        const bf16* src = valid ? qbase + (long)toki * p.q_tok_stride + d8 * 8 : qbase;
        cp_async16(Qs + t * D + ((d8 ^ (t & 7)) * 8), src, valid);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    // Q fragments (persistent): one m16 tile per warp
    uint32_t a[KD][4];
    {
        int mat = lane >> 3;
        int r = warp * 16 + ((mat & 1) ? 8 : 0) + (lane & 7);
#pragma unroll
        for (int kk = 0; kk < KD; kk++) {
            int d8 = kk * 2 + ((mat & 2) ? 1 : 0);
            ldmatrix_x4(a[kk][0], a[kk][1], a[kk][2], a[kk][3], Qs + r * D + ((d8 ^ (r & 7)) * 8));
        }
    }
    const int r0 = warp * 16 + (lane >> 2);
    const int trow0 = top_s[r0], lrow0 = left_s[r0];
    const int trow1 = top_s[r0 + 8], lrow1 = left_s[r0 + 8];
    const int tok0 = row_to_tok(r0), tok1 = row_to_tok(r0 + 8);
    float m[2] = {-CUDART_INF_F, -CUDART_INF_F}, sum[2] = {0.f, 0.f};
    float o[ND][4];
#pragma unroll
    for (int j = 0; j < ND; j++)
        for (int q = 0; q < 4; q++) o[j][q] = 0.f;

    auto key_geom = [&](int idx, int& ky, int& kx) {
        if (idx < box_n) {
            ky = ktop + idx / box_w;
            kx = kleft + idx % box_w;
        } else {
            ky = -1;
            kx = -1;
        }
    };
    auto load_tile = [&](int tile, int s, const bf16* kp, const bf16* vp) {
        if (tid < BN) key_geom(tile * BN + tid, ky_s[s][tid], kx_s[s][tid]);
        for (int i = tid; i < BN * QCH; i += 256) {
            int k = i / QCH, d8 = i % QCH;
            int ky, kx;
            key_geom(tile * BN + k, ky, kx);
            bool valid = ky >= 0;
            long off = valid ? ((long)(ky * p.KW + kx) * p.key_stride + d8 * 8) : 0;
            cp_async16(Ks + s * BN * D + k * D + ((d8 ^ (k & 7)) * 8), kp + off, valid);
            cp_async16(Vs + s * BN * D + k * D + ((d8 ^ (k & 7)) * 8), vp + off, valid);
        }
        cp_async_commit();
    };

    int tile_global = 0;
    for (int pl = 0; pl < n_planes; pl++) {
        const bf16* kp;
        const bf16* vp;
        if (p.n_planes < 0) {
            kp = p.k_base + (long)plane_list[pl] * p.plane_stride + kv_head * p.kv_head_stride;
            vp = p.v_base + (long)plane_list[pl] * p.plane_stride + kv_head * p.kv_head_stride;
        } else {
            kp = p.k[pl] + kv_head * p.kv_head_stride;
            vp = p.v[pl] + kv_head * p.kv_head_stride;
        }
        float pc0[3], ps0[3], pc1[3], ps1[3];
        if (ROTATE_K) {
            for (int kk = 0; kk < 3; kk++) {
                int pp0 = kk * 8 + (lane & 3), pp1 = pp0 + 4;
                pc0[kk] = pp0 < p.TD ? tcs[pl][pp0] : 1.f;
                ps0[kk] = pp0 < p.TD ? tsn[pl][pp0] : 0.f;
                pc1[kk] = pp1 < p.TD ? tcs[pl][pp1] : 1.f;
                ps1[kk] = pp1 < p.TD ? tsn[pl][pp1] : 0.f;
            }
        }
        for (int t = 0; t < n_tiles; t++, tile_global++) {
            int s = 0;
            load_tile(t, 0, kp, vp);  // per-plane tile index (key_geom must restart per plane)
            cp_async_wait<0>();
            __syncthreads();

            float sc[NT][4];
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
                for (int q = 0; q < 4; q++) sc[nt][q] = 0.f;
            const int* kys = ky_s[s];
            const int* kxs = kx_s[s];
#pragma unroll
            for (int kk = 0; kk < KD; kk++) {
                uint32_t b[NT / 2][4];
                int mat = lane >> 3;
                int krow = ((mat & 1) ? 8 : 0) + (lane & 7);
                int d8 = kk * 2 + ((mat & 2) ? 1 : 0);
#pragma unroll
                for (int j = 0; j < NT / 2; j++) {
                    int k = j * 16 + krow;
                    ldmatrix_x4(b[j][0], b[j][1], b[j][2], b[j][3],
                                Ks + s * BN * D + k * D + ((d8 ^ (k & 7)) * 8));
                    // b[j] = {tile2j.b0, tile2j+1.b0, tile2j.b1, tile2j+1.b1}
                }
                if (ROTATE_K && kk < 3) {
#pragma unroll
                    for (int j = 0; j < NT / 2; j++) {
                        float e0 = lo_f(b[j][0]), o0 = hi_f(b[j][0]);
                        b[j][0] = pack_bf16(e0 * pc0[kk] - o0 * ps0[kk], e0 * ps0[kk] + o0 * pc0[kk]);
                        float e1 = lo_f(b[j][1]), o1 = hi_f(b[j][1]);
                        b[j][1] = pack_bf16(e1 * pc0[kk] - o1 * ps0[kk], e1 * ps0[kk] + o1 * pc0[kk]);
                        float e2 = lo_f(b[j][2]), o2 = hi_f(b[j][2]);
                        b[j][2] = pack_bf16(e2 * pc1[kk] - o2 * ps1[kk], e2 * ps1[kk] + o2 * pc1[kk]);
                        float e3 = lo_f(b[j][3]), o3 = hi_f(b[j][3]);
                        b[j][3] = pack_bf16(e3 * pc1[kk] - o3 * ps1[kk], e3 * ps1[kk] + o3 * pc1[kk]);
                    }
                }
#pragma unroll
                for (int j = 0; j < NT / 2; j++) {
                    mma16816(sc[2 * j][0], sc[2 * j][1], sc[2 * j][2], sc[2 * j][3], a[kk][0],
                             a[kk][1], a[kk][2], a[kk][3], b[j][0], b[j][2]);
                    mma16816(sc[2 * j + 1][0], sc[2 * j + 1][1], sc[2 * j + 1][2], sc[2 * j + 1][3],
                             a[kk][0], a[kk][1], a[kk][2], a[kk][3], b[j][1], b[j][3]);
                }
            }
            // scale + mask
            float rmax[2] = {-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                int k0 = nt * 8 + 2 * (lane & 3), k1 = k0 + 1;
                int ky0 = kys[k0], kx0 = kxs[k0], ky1 = kys[k1], kx1 = kxs[k1];
                float s00 = sc[nt][0] * p.scale_log2e, s01 = sc[nt][1] * p.scale_log2e;
                float s10 = sc[nt][2] * p.scale_log2e, s11 = sc[nt][3] * p.scale_log2e;
                bool ok00 = ky0 >= 0 && (unsigned)(ky0 - trow0) < (unsigned)p.WH &&
                            (FULL_WIDTH || (unsigned)(kx0 - lrow0) < (unsigned)p.WW);
                bool ok01 = ky1 >= 0 && (unsigned)(ky1 - trow0) < (unsigned)p.WH &&
                            (FULL_WIDTH || (unsigned)(kx1 - lrow0) < (unsigned)p.WW);
                bool ok10 = ky0 >= 0 && (unsigned)(ky0 - trow1) < (unsigned)p.WH &&
                            (FULL_WIDTH || (unsigned)(kx0 - lrow1) < (unsigned)p.WW);
                bool ok11 = ky1 >= 0 && (unsigned)(ky1 - trow1) < (unsigned)p.WH &&
                            (FULL_WIDTH || (unsigned)(kx1 - lrow1) < (unsigned)p.WW);
                sc[nt][0] = ok00 ? s00 : -CUDART_INF_F;
                sc[nt][1] = ok01 ? s01 : -CUDART_INF_F;
                sc[nt][2] = ok10 ? s10 : -CUDART_INF_F;
                sc[nt][3] = ok11 ? s11 : -CUDART_INF_F;
                rmax[0] = fmaxf(rmax[0], fmaxf(sc[nt][0], sc[nt][1]));
                rmax[1] = fmaxf(rmax[1], fmaxf(sc[nt][2], sc[nt][3]));
            }
#pragma unroll
            for (int off = 1; off <= 2; off <<= 1) {
                rmax[0] = fmaxf(rmax[0], __shfl_xor_sync(0xffffffff, rmax[0], off));
                rmax[1] = fmaxf(rmax[1], __shfl_xor_sync(0xffffffff, rmax[1], off));
            }
            float mn0 = fmaxf(m[0], rmax[0]), mn1 = fmaxf(m[1], rmax[1]);
            float safe0 = mn0 == -CUDART_INF_F ? 0.f : mn0;
            float safe1 = mn1 == -CUDART_INF_F ? 0.f : mn1;
            float alpha0 = exp2f(m[0] - safe0), alpha1 = exp2f(m[1] - safe1);
            float lsum0 = 0.f, lsum1 = 0.f;
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                float p00 = exp2f(sc[nt][0] - safe0), p01 = exp2f(sc[nt][1] - safe0);
                float p10 = exp2f(sc[nt][2] - safe1), p11 = exp2f(sc[nt][3] - safe1);
                lsum0 += p00 + p01;
                lsum1 += p10 + p11;
                sc[nt][0] = p00;
                sc[nt][1] = p01;
                sc[nt][2] = p10;
                sc[nt][3] = p11;
            }
#pragma unroll
            for (int off = 1; off <= 2; off <<= 1) {
                lsum0 += __shfl_xor_sync(0xffffffff, lsum0, off);
                lsum1 += __shfl_xor_sync(0xffffffff, lsum1, off);
            }
            m[0] = mn0;
            m[1] = mn1;
            sum[0] = sum[0] * alpha0 + lsum0;
            sum[1] = sum[1] * alpha1 + lsum1;
#pragma unroll
            for (int j = 0; j < ND; j++) {
                o[j][0] *= alpha0;
                o[j][1] *= alpha0;
                o[j][2] *= alpha1;
                o[j][3] *= alpha1;
            }
            constexpr int KN = BN / 16;
            uint32_t a_pv[KN][4];
#pragma unroll
            for (int kj = 0; kj < KN; kj++) {
                a_pv[kj][0] = pack_bf16(sc[2 * kj][0], sc[2 * kj][1]);
                a_pv[kj][1] = pack_bf16(sc[2 * kj][2], sc[2 * kj][3]);
                a_pv[kj][2] = pack_bf16(sc[2 * kj + 1][0], sc[2 * kj + 1][1]);
                a_pv[kj][3] = pack_bf16(sc[2 * kj + 1][2], sc[2 * kj + 1][3]);
            }
#pragma unroll
            for (int kj = 0; kj < KN; kj++) {
                uint32_t bv[ND][2];
                int mat = lane >> 3;
                int krow = kj * 16 + ((mat & 1) ? 8 : 0) + (lane & 7);
#pragma unroll
                for (int j = 0; j < ND / 2; j++) {
                    int d8 = j + ((mat & 2) ? (ND / 2) : 0);
                    uint32_t r0v, r1v, r2v, r3v;
                    ldmatrix_x4_trans(r0v, r1v, r2v, r3v,
                                      Vs + s * BN * D + krow * D + ((d8 ^ (krow & 7)) * 8));
                    bv[j][0] = r0v;  // keys 0-7,  dims 8j
                    bv[j][1] = r1v;  // keys 8-15, dims 8j
                    bv[j + ND / 2][0] = r2v;
                    bv[j + ND / 2][1] = r3v;
                }
#pragma unroll
                for (int j = 0; j < ND; j++)
                    mma16816(o[j][0], o[j][1], o[j][2], o[j][3], a_pv[kj][0], a_pv[kj][1],
                             a_pv[kj][2], a_pv[kj][3], bv[j][0], bv[j][1]);
            }
            __syncthreads();
        }
    }
    // epilogue: rows r0 / r0+8 of this warp
    float inv0 = 1.f / fmaxf(sum[0], 1e-20f), inv1 = 1.f / fmaxf(sum[1], 1e-20f);
    bf16* obase = p.out + head * p.q_head_stride;
#pragma unroll
    for (int j = 0; j < ND; j++) {
        int d = j * 8 + 2 * (lane & 3);
        if (tok0 >= 0)
            *reinterpret_cast<uint32_t*>(obase + (long)tok0 * p.q_tok_stride + d) =
                pack_bf16(o[j][0] * inv0, o[j][1] * inv0);
        if (tok1 >= 0)
            *reinterpret_cast<uint32_t*>(obase + (long)tok1 * p.q_tok_stride + d) =
                pack_bf16(o[j][2] * inv1, o[j][3] * inv1);
    }
}
