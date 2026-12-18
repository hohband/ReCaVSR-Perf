// Group-wise INT8 (W8A8, per-row per-K-group symmetric) weight quantization and tensor-core GEMM.
// Weights: [N][K] int8 row-major, scale [N][K/128] FP32, bias BF16.
// Activations: [M][K] int8 row-major, scale [M][K/128] FP32 (quantized on the fly).
// Accumulation: int32 per K-group (128), rescaled into FP32 accumulators.
#pragma once
#include "native_common.cuh"
#include "kernels.cuh"
#include <thread>
#include <atomic>

// ---------------------------------------------------------------------------
// Host-side weight quantization (BF16 / F32 safetensors memory -> int8 + scales)
// ---------------------------------------------------------------------------
__host__ inline float host_bf16_bits_to_float(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

template <typename SrcT, bool IS_F32>
inline void quantize_matrix_rows_host_impl(const SrcT* src, int8_t* dst, float* scales,
                                           int N, int K) {
    if (K % 128 != 0) throw std::runtime_error("quantize_matrix_rows_host: K must be multiple of 128");
    const int ng = K / 128;
    unsigned nth = std::thread::hardware_concurrency();
    if (nth == 0) nth = 8;
    if (nth > (unsigned)N) nth = (unsigned)N;
    if (nth > 32) nth = 32;
    auto worker = [&](int tid) {
        int r0 = (int)((long long)N * tid / (long long)nth);
        int r1 = (int)((long long)N * (tid + 1) / (long long)nth);
        for (int row = r0; row < r1; ++row) {
            const SrcT* srow = src + (size_t)row * K;
            int8_t* drow = dst + (size_t)row * K;
            float* scrow = scales + (size_t)row * ng;
            for (int g = 0; g < ng; ++g) {
                const SrcT* sg = srow + (size_t)g * 128;
                uint16_t m = 0;
                if (IS_F32) {
                    const float* fg = (const float*)sg;
                    float mf = 0.f;
                    for (int i = 0; i < 128; ++i) {
                        float a = fabsf(fg[i]);
                        if (a > mf) mf = a;
                    }
                    float scale = mf / 127.0f;
                    float inv = mf > 0.f ? 127.0f / mf : 0.f;
                    scrow[g] = scale;
                    int8_t* dg = drow + (size_t)g * 128;
                    for (int i = 0; i < 128; ++i) {
                        float f = fg[i] * inv;
                        int v = (int)(f >= 0.f ? f + 0.5f : f - 0.5f);
                        v = v < -127 ? -127 : (v > 127 ? 127 : v);
                        dg[i] = (int8_t)v;
                    }
                } else {
                    for (int i = 0; i < 128; ++i) {
                        uint16_t a = ((const uint16_t*)sg)[i] & 0x7fff;
                        if (a > m) m = a;
                    }
                    float mf = host_bf16_bits_to_float(m);
                    float scale = mf / 127.0f;
                    float inv = mf > 0.f ? 127.0f / mf : 0.f;
                    scrow[g] = scale;
                    int8_t* dg = drow + (size_t)g * 128;
                    const uint16_t* hg = (const uint16_t*)sg;
                    for (int i = 0; i < 128; ++i) {
                        float f = host_bf16_bits_to_float(hg[i]) * inv;
                        int v = (int)(f >= 0.f ? f + 0.5f : f - 0.5f);
                        v = v < -127 ? -127 : (v > 127 ? 127 : v);
                        dg[i] = (int8_t)v;
                    }
                }
            }
        }
    };
    if (nth <= 1) {
        worker(0);
        return;
    }
    std::vector<std::thread> ths;
    ths.reserve(nth - 1);
    for (unsigned t = 1; t < nth; ++t) ths.emplace_back(worker, (int)t);
    worker(0);
    for (auto& th : ths) th.join();
}

inline void quantize_bf16_rows_host(const void* src_bf16, int8_t* dst, float* scales, int N, int K) {
    quantize_matrix_rows_host_impl<uint16_t, false>((const uint16_t*)src_bf16, dst, scales, N, K);
}
inline void quantize_f32_rows_host(const void* src_f32, int8_t* dst, float* scales, int N, int K) {
    quantize_matrix_rows_host_impl<float, true>((const float*)src_f32, dst, scales, N, K);
}

// ---------------------------------------------------------------------------
// GPU activation quantization: per row, per 128-element K-group
// ---------------------------------------------------------------------------
__device__ __forceinline__ float bf16_bits_f(uint32_t b) {
    return __uint_as_float(b << 16);
}
__device__ __forceinline__ uint8_t clamp_i8_pack(int v) {
    v = v < -127 ? -127 : (v > 127 ? 127 : v);
    return (uint8_t)(int8_t)v;
}

__global__ void quantize_act_g128_kernel(const bf16* __restrict__ A, int8_t* __restrict__ Aq,
                                         float* __restrict__ scales, int M, int K) {
    int row = blockIdx.x;
    if (row >= M) return;
    const int ng = K >> 7;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    for (int g = warp; g < ng; g += nwarps) {
        const uint16_t* hb = reinterpret_cast<const uint16_t*>(
            A + (size_t)row * K + (size_t)g * 128 + lane * 4);
        uint2 raw = *reinterpret_cast<const uint2*>(hb);
        const uint16_t* h = reinterpret_cast<const uint16_t*>(&raw);
        float f[4];
        uint32_t m = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t a = h[i] & 0x7fff;
            if (a > m) m = a;
            f[i] = bf16_bits_f(h[i]);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            uint32_t o = __shfl_xor_sync(0xffffffffu, m, off);
            if (o > m) m = o;
        }
        float maxf = __uint_as_float(m << 16);
        float scale = maxf * (1.0f / 127.0f);
        float inv = maxf > 0.f ? 127.0f / maxf : 0.f;
        if (lane == 0) scales[(size_t)row * ng + g] = scale;
        uint32_t pack = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int v = __float2int_rn(f[i] * inv);
            pack |= ((uint32_t)clamp_i8_pack(v)) << (8 * i);
        }
        *reinterpret_cast<uint32_t*>(Aq + (size_t)row * K + (size_t)g * 128 + lane * 4) = pack;
    }
}

// Fused GELU(tanh, BF16-rounded boundary) + per-row per-group INT8 quantization.
__global__ void gelu_quant_g128_kernel(const bf16* __restrict__ A, int8_t* __restrict__ Aq,
                                       float* __restrict__ scales, int M, int K) {
    int row = blockIdx.x;
    if (row >= M) return;
    const int ng = K >> 7;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    for (int g = warp; g < ng; g += nwarps) {
        const bf16* src = A + (size_t)row * K + (size_t)g * 128 + lane * 4;
        uint2 raw = *reinterpret_cast<const uint2*>(src);
        const uint16_t* h = reinterpret_cast<const uint16_t*>(&raw);
        float f[4];
        uint32_t m = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = bf16_bits_f(h[i]);
            float gt = 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
            // Match BF16 rounding boundary of gelu_tanh_inplace_kernel output.
            bf16 gb = f2bf(gt);
            uint32_t bits = *reinterpret_cast<uint16_t*>(&gb);
            uint32_t a = bits & 0x7fffu;
            if (a > m) m = a;
            f[i] = bf2f(gb);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            uint32_t o = __shfl_xor_sync(0xffffffffu, m, off);
            if (o > m) m = o;
        }
        float maxf = __uint_as_float(m << 16);
        float scale = maxf * (1.0f / 127.0f);
        float inv = maxf > 0.f ? 127.0f / maxf : 0.f;
        if (lane == 0) scales[(size_t)row * ng + g] = scale;
        uint32_t pack = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int v = __float2int_rn(f[i] * inv);
            pack |= ((uint32_t)clamp_i8_pack(v)) << (8 * i);
        }
        *reinterpret_cast<uint32_t*>(Aq + (size_t)row * K + (size_t)g * 128 + lane * 4) = pack;
    }
}

// ---------------------------------------------------------------------------
// INT8 tensor-core GEMM (group 128 scales)
// C[M,N] = A_q[M,K] * W_q[N,K]^T * (a_scale[m,g]*w_scale[n,g]) + bias[n]
// Optional fused residual epilogue: C = residual + (gate ? gate * C : C)
// Tiling: CTA 128x64x64, 8 warps (4x2), warp tile 32x32, 2-stage cp.async.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void mma_s8_m16n8k32(int32_t d[4], uint32_t a0, uint32_t a1,
                                                uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2,
                                            uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void cp_async_16_pred(uint32_t saddr, const void* gptr, bool pred) {
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gptr), "r"(src_size));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n");
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

struct Int8GemmParams {
    const int8_t* A;
    const float* a_scale;
    const int8_t* W;
    const float* w_scale;
    const bf16* bias;
    bf16* C;
    int M, N, K, KGroups;
    const bf16* residual;
    const float* gate;
    const bf16* swiglu; // EPI_SWIGLU: BF16 gate input (may alias C)
};

enum Int8EpiMode : int { EPI_BIAS = 0, EPI_RESIDUAL = 1, EPI_SWIGLU = 2, EPI_SILU = 3 };

__device__ __forceinline__ uint32_t bf16_pair_bits(bf16 a, bf16 b) {
    uint32_t ua = (uint32_t)(*reinterpret_cast<uint16_t*>(&a));
    uint32_t ub = (uint32_t)(*reinterpret_cast<uint16_t*>(&b));
    return ua | (ub << 16);
}
__device__ __forceinline__ uint32_t make_bf16_pair(float a, float b) {
    return bf16_pair_bits(f2bf(a), f2bf(b));
}
__device__ __forceinline__ void unfold_bf16_pair(uint32_t raw, float& a, float& b) {
    uint16_t lo = (uint16_t)(raw & 0xffffu);
    uint16_t hi = (uint16_t)(raw >> 16);
    bf16 x = *reinterpret_cast<bf16*>(&lo);
    bf16 y = *reinterpret_cast<bf16*>(&hi);
    a = bf2f(x);
    b = bf2f(y);
}

// Fused per-output-pair epilogue (c0 even, c1 = c0+1) matching standalone BF16 kernels.
template <int EPI>
__device__ __forceinline__ void i8_epi_pair(float acc0, float acc1, float wb0, float wb1,
                                            int row, int c0, int N,
                                            const bf16* residual, const bf16* swiglu,
                                            const float* gate, bf16* C) {
    size_t idx = (size_t)row * (size_t)N + (size_t)c0;
    uint32_t* dst = reinterpret_cast<uint32_t*>(C + idx);
    bf16 o0 = f2bf(acc0 + wb0);
    bf16 o1 = f2bf(acc1 + wb1);
    if (EPI == EPI_BIAS) {
        *dst = bf16_pair_bits(o0, o1);
    } else if (EPI == EPI_SWIGLU) {
        uint32_t graw = *reinterpret_cast<const uint32_t*>(swiglu + idx);
        float g0, g1;
        unfold_bf16_pair(graw, g0, g1);
        bf16 s0 = f2bf(g0 / (1.f + __expf(-g0)));
        bf16 s1 = f2bf(g1 / (1.f + __expf(-g1)));
        *dst = bf16_pair_bits(f2bf(bf2f(s0) * bf2f(o0)), f2bf(bf2f(s1) * bf2f(o1)));
    } else if (EPI == EPI_SILU) {
        float v0 = bf2f(o0), v1 = bf2f(o1);
        *dst = bf16_pair_bits(f2bf(v0 / (1.f + __expf(-v0))),
                              f2bf(v1 / (1.f + __expf(-v1))));
    } else {
        uint32_t rraw = *reinterpret_cast<const uint32_t*>(residual + idx);
        float r0, r1;
        unfold_bf16_pair(rraw, r0, r1);
        float ov0 = bf2f(o0), ov1 = bf2f(o1);
        if (gate) { ov0 *= gate[c0]; ov1 *= gate[c0 + 1]; }
        *dst = bf16_pair_bits(f2bf(r0 + ov0), f2bf(r1 + ov1));
    }
}

template <int EPI>
__device__ __forceinline__ void i8_epi_cell(float acc, float wb, int row, int col, int N,
                                            const bf16* residual, const bf16* swiglu,
                                            const float* gate, bf16* C) {
    size_t idx = (size_t)row * (size_t)N + (size_t)col;
    bf16 o = f2bf(acc + wb);
    float ov = bf2f(o);
    if (EPI == EPI_BIAS) {
        C[idx] = o;
    } else if (EPI == EPI_SWIGLU) {
        float g = bf2f(swiglu[idx]);
        bf16 sb = f2bf(g / (1.f + __expf(-g)));
        C[idx] = f2bf(bf2f(sb) * bf2f(o));
    } else if (EPI == EPI_SILU) {
        C[idx] = f2bf(ov / (1.f + __expf(-ov)));
    } else {
        if (gate) ov *= gate[col];
        C[idx] = f2bf(bf2f(residual[idx]) + ov);
    }
}

// ---------------------------------------------------------------------------
// INT8 GEMM: CTA tile 128x128, 8 warps (2x4), warp tile 64x32 (MT=4 x NT=4),
// 2-stage cp.async. Group-128 scale rescaling keeps int32 group accumulators and
// FP32 cross-group accumulators; fused residual/gate epilogue matches residual_gate_kernel.
// ---------------------------------------------------------------------------
constexpr int G2_BM = 128;
constexpr int G2_BN = 128;
constexpr int G2_BK = 64;
constexpr int G2_STRIDE = 80;

__device__ __forceinline__ void g2_load_tile(uint32_t sA, uint32_t sB, const int8_t* A,
                                             const int8_t* W, int m0, int n0, int kb,
                                             int M, int N, int K, int tid) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        int idx = tid + c * 256;
        if (idx < G2_BM * 4) {
            int row = idx >> 2, seg = idx & 3;
            int gm = m0 + row;
            bool p = gm < M;
            const void* src = p ? (const void*)(A + (size_t)gm * K + kb + seg * 16) : (const void*)A;
            cp_async_16_pred(sA + (uint32_t)(row * G2_STRIDE + seg * 16), src, p);
        } else {
            int idx2 = idx - G2_BM * 4;
            int row = idx2 >> 2, seg = idx2 & 3;
            int gn = n0 + row;
            bool p = gn < N;
            const void* src = p ? (const void*)(W + (size_t)gn * K + kb + seg * 16) : (const void*)W;
            cp_async_16_pred(sB + (uint32_t)(row * G2_STRIDE + seg * 16), src, p);
        }
    }
    cp_async_commit();
}

template <int EPI>
__global__ __launch_bounds__(256, 1) void int8_gemm_v2_kernel(Int8GemmParams p) {
    __shared__ __align__(128) int8_t smem[2][(G2_BM + G2_BN) * G2_STRIDE];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 2) * 64;
    const int wn = (warp & 3) * 32;
    const int group = lane >> 2;
    const int tl = lane & 3;
    const int M = p.M, N = p.N, K = p.K;
    const int m_tiles = (M + G2_BM - 1) / G2_BM;
    const int n_tiles = (N + G2_BN - 1) / G2_BN;
    int m_tile, n_tile;
    {
        const int pid = blockIdx.x;
        const int group_m = 8;
        const int per_group = group_m * n_tiles;
        const int group_id = pid / per_group;
        const int first_m = group_id * group_m;
        int gm = m_tiles - first_m;
        if (gm > group_m) gm = group_m;
        const int pid_in = pid - group_id * per_group;
        m_tile = first_m + (pid_in % gm);
        n_tile = pid_in / gm;
    }
    const int m0 = m_tile * G2_BM;
    const int n0 = n_tile * G2_BN;
    uint32_t sA_base[2], sB_base[2];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        sA_base[s] = (uint32_t)__cvta_generic_to_shared(&smem[s][0]);
        sB_base[s] = (uint32_t)__cvta_generic_to_shared(&smem[s][G2_BM * G2_STRIDE]);
    }
    const int a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int a_boff = ((lane >> 4) & 1) * 16;
    const int b_row = lane & 7;
    const int b_boff = ((lane >> 3) & 1) * 16;
    int32_t acci[4][4][4];
    float accf[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) { acci[i][j][k] = 0; accf[i][j][k] = 0.f; }
    const int num_kt = K / G2_BK;
    g2_load_tile(sA_base[0], sB_base[0], p.A, p.W, m0, n0, 0, M, N, K, tid);
    if (num_kt > 1) g2_load_tile(sA_base[1], sB_base[1], p.A, p.W, m0, n0, G2_BK, M, N, K, tid);
    const int ng = p.KGroups;
    int row_i0[4], row_i1[4], col_j0[4], col_j1[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r0 = m0 + wm + i * 16 + group;
        int r1 = r0 + 8;
        row_i0[i] = r0 < M ? r0 : M - 1;
        row_i1[i] = r1 < M ? r1 : M - 1;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c0 = n0 + wn + j * 8 + tl * 2;
        int c1 = c0 + 1;
        col_j0[j] = c0 < N ? c0 : N - 1;
        col_j1[j] = c1 < N ? c1 : N - 1;
    }
    for (int kt = 0; kt < num_kt; ++kt) {
        if (kt + 1 < num_kt) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();
        const int s = kt & 1;
        const uint32_t sA = sA_base[s], sB = sB_base[s];
#pragma unroll
        for (int c32 = 0; c32 < 2; ++c32) {
            const int kbyte = c32 * 32;
            uint32_t b0[4], b1[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t addr = sB + (uint32_t)(((wn + j * 8 + b_row) * G2_STRIDE) + kbyte + b_boff);
                ldmatrix_x2(b0[j], b1[j], addr);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t a0, a1, a2, a3;
                uint32_t addr = sA + (uint32_t)(((wm + i * 16 + a_row) * G2_STRIDE) + kbyte + a_boff);
                ldmatrix_x4(a0, a1, a2, a3, addr);
#pragma unroll
                for (int j = 0; j < 4; ++j) mma_s8_m16n8k32(acci[i][j], a0, a1, a2, a3, b0[j], b1[j]);
            }
        }
        __syncthreads();
        if (kt + 2 < num_kt) g2_load_tile(sA_base[s], sB_base[s], p.A, p.W, m0, n0, (kt + 2) * G2_BK, M, N, K, tid);
        if ((kt & 1) == 1) {
            const int g = kt >> 1;
            float as0[4], as1[4], ws0[4], ws1[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                as0[i] = p.a_scale[(size_t)row_i0[i] * ng + g];
                as1[i] = p.a_scale[(size_t)row_i1[i] * ng + g];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                ws0[j] = p.w_scale[(size_t)col_j0[j] * ng + g];
                ws1[j] = p.w_scale[(size_t)col_j1[j] * ng + g];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float s00 = as0[i] * ws0[j], s01 = as0[i] * ws1[j];
                    float s10 = as1[i] * ws0[j], s11 = as1[i] * ws1[j];
                    accf[i][j][0] += (float)acci[i][j][0] * s00;
                    accf[i][j][1] += (float)acci[i][j][1] * s01;
                    accf[i][j][2] += (float)acci[i][j][2] * s10;
                    accf[i][j][3] += (float)acci[i][j][3] * s11;
                    acci[i][j][0] = 0; acci[i][j][1] = 0; acci[i][j][2] = 0; acci[i][j][3] = 0;
                }
            }
        }
    }
    float wb0[4], wb1[4];
    int oc0[4], oc1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c0 = n0 + wn + j * 8 + tl * 2;
        int c1 = c0 + 1;
        oc0[j] = c0; oc1[j] = c1;
        wb0[j] = (p.bias && c0 < N) ? bf2f(p.bias[c0]) : 0.f;
        wb1[j] = (p.bias && c1 < N) ? bf2f(p.bias[c1]) : 0.f;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r0 = m0 + wm + i * 16 + group;
        int r1 = r0 + 8;
        bool v0 = r0 < M, v1 = r1 < M;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c0 = oc0[j], c1 = oc1[j];
            if (v0) {
                if (c0 < N && c1 < N)
                    i8_epi_pair<EPI>(accf[i][j][0], accf[i][j][1], wb0[j], wb1[j], r0, c0, N,
                                     p.residual, p.swiglu, p.gate, p.C);
                else if (c0 < N)
                    i8_epi_cell<EPI>(accf[i][j][0], wb0[j], r0, c0, N, p.residual, p.swiglu, p.gate, p.C);
            }
            if (v1) {
                if (c0 < N && c1 < N)
                    i8_epi_pair<EPI>(accf[i][j][2], accf[i][j][3], wb0[j], wb1[j], r1, c0, N,
                                     p.residual, p.swiglu, p.gate, p.C);
                else if (c0 < N)
                    i8_epi_cell<EPI>(accf[i][j][2], wb0[j], r1, c0, N, p.residual, p.swiglu, p.gate, p.C);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fused temporal gather + per-128-channel-group INT8 quantization (conv3d input staging).
// Source layout: [frames][H*W][C]; destination: [H*W][4*C] int8 + scales [H*W][4*C/128].
// ---------------------------------------------------------------------------
__global__ void gather_quant_g128_kernel(const bf16* __restrict__ src, int H, int W, int C,
                                         int f0, int f1, int f2, int f3,
                                         int8_t* __restrict__ dst, float* __restrict__ scales) {
    const int pixel = blockIdx.x;
    const int HP = H * W;
    if (pixel >= HP) return;
    const int fids[4] = {f0, f1, f2, f3};
    const int ngc = C >> 7;
    const int total_groups = 4 * ngc;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    for (int gg = warp; gg < total_groups; gg += nwarps) {
        int kt = gg / ngc;
        int g = gg - kt * ngc;
        const uint16_t* hb = reinterpret_cast<const uint16_t*>(
            src + ((size_t)fids[kt] * HP + pixel) * (size_t)C + (size_t)g * 128 + lane * 4);
        uint2 raw = *reinterpret_cast<const uint2*>(hb);
        const uint16_t* h = reinterpret_cast<const uint16_t*>(&raw);
        float f[4];
        uint32_t m = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t a = h[i] & 0x7fff;
            if (a > m) m = a;
            f[i] = bf16_bits_f(h[i]);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            uint32_t o = __shfl_xor_sync(0xffffffffu, m, off);
            if (o > m) m = o;
        }
        float maxf = __uint_as_float(m << 16);
        float scale = maxf * (1.0f / 127.0f);
        float inv = maxf > 0.f ? 127.0f / maxf : 0.f;
        if (lane == 0) scales[(size_t)pixel * total_groups + gg] = scale;
        uint32_t pack = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int v = __float2int_rn(f[i] * inv);
            pack |= ((uint32_t)clamp_i8_pack(v)) << (8 * i);
        }
        *reinterpret_cast<uint32_t*>(dst + (size_t)pixel * (size_t)(4 * C) +
                                     (size_t)gg * 128 + lane * 4) = pack;
    }
}

inline void launch_gather_quant_g128(cudaStream_t stream, const bf16* src, int H, int W, int C,
                                     int f0, int f1, int f2, int f3,
                                     int8_t* dst, float* scales) {
    std::string prof_tag;
    if (g_prof) prof_tag = "i8gather_C" + std::to_string(C);
    ProfScope pscope(g_prof ? prof_tag.c_str() : "", stream);
    gather_quant_g128_kernel<<<H * W, 256, 0, stream>>>(src, H, W, C, f0, f1, f2, f3, dst, scales);
}

// ---------------------------------------------------------------------------
// INT8 implicit-GEMM conv3x3 (pad=1), NHWC BF16 output with bias.
// Xq [Hin*Win][Cin] int8 + per-pixel per-128-group scales; Wq [O][9*Cin] int8 with
// per-output-channel per-128-K-group scales (KRSC order kh,kw,c). CTA 128x128x64.
// ---------------------------------------------------------------------------
struct Int8ConvParams {
    const int8_t* X;
    const float* Xs;
    const int8_t* W;
    const float* Ws;
    const bf16* bias;
    bf16* Y;
    int Hin, Win, Hout, Wout, stride, Cin, O;
};

__device__ __forceinline__ void conv_load_tile(uint32_t sA, uint32_t sB, const Int8ConvParams& p,
                                               int n0, int kt, int tid,
                                               int oy0, int ox0, bool vr0,
                                               int oy1, int ox1, bool vr1) {
    const int CK = p.Cin >> 6;
    const int khkw = kt / CK;
    const int rem = kt - khkw * CK;
    const int c64 = rem << 6;
    const int kh = khkw / 3;
    const int kw = khkw - kh * 3;
    const int dy = kh - 1, dx = kw - 1;
    const int seg = tid & 3;
    const int rowA0 = tid >> 2;
    auto loadA = [&](int oy, int ox, bool vr, int row) {
        int iy = oy * p.stride + dy;
        int ix = ox * p.stride + dx;
        bool q = vr && iy >= 0 && iy < p.Hin && ix >= 0 && ix < p.Win;
        const void* src = q ? (const void*)(p.X + (size_t)((iy * p.Win + ix) * p.Cin + c64 + seg * 16))
                            : (const void*)p.X;
        cp_async_16_pred(sA + (uint32_t)(row * G2_STRIDE + seg * 16), src, q);
    };
    loadA(oy0, ox0, vr0, rowA0);
    loadA(oy1, ox1, vr1, rowA0 + 64);
    const int K = 9 * p.Cin;
    const int nrow0 = n0 + rowA0;
    bool pb0 = nrow0 < p.O;
    const void* sb0 = pb0 ? (const void*)(p.W + (size_t)nrow0 * K + (size_t)kt * 64 + seg * 16) : (const void*)p.W;
    cp_async_16_pred(sB + (uint32_t)(rowA0 * G2_STRIDE + seg * 16), sb0, pb0);
    const int nrow1 = n0 + rowA0 + 64;
    bool pb1 = nrow1 < p.O;
    const void* sb1 = pb1 ? (const void*)(p.W + (size_t)nrow1 * K + (size_t)kt * 64 + seg * 16) : (const void*)p.W;
    cp_async_16_pred(sB + (uint32_t)((rowA0 + 64) * G2_STRIDE + seg * 16), sb1, pb1);
    cp_async_commit();
}

__global__ __launch_bounds__(256, 1) void int8_conv3x3_kernel(Int8ConvParams p) {
    __shared__ __align__(128) int8_t smem[2][(G2_BM + G2_BN) * G2_STRIDE];
    __shared__ uint32_t sRowInfo[128];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 2) * 64;
    const int wn = (warp & 3) * 32;
    const int group = lane >> 2;
    const int tl = lane & 3;
    const int M = p.Hout * p.Wout;
    const int O = p.O;
    const int K = 9 * p.Cin;
    const int m_tiles = (M + G2_BM - 1) / G2_BM;
    const int n_tiles = (O + G2_BN - 1) / G2_BN;
    int m_tile, n_tile;
    {
        const int pid = blockIdx.x;
        const int group_m = 8;
        const int per_group = group_m * n_tiles;
        const int group_id = pid / per_group;
        const int first_m = group_id * group_m;
        int gm = m_tiles - first_m;
        if (gm > group_m) gm = group_m;
        const int pid_in = pid - group_id * per_group;
        m_tile = first_m + (pid_in % gm);
        n_tile = pid_in / gm;
    }
    const int m0 = m_tile * G2_BM;
    const int n0 = n_tile * G2_BN;
    if (tid < 128) {
        int r = m0 + tid;
        uint32_t info = 0;
        if (r < M) {
            int oy = r / p.Wout;
            int ox = r - oy * p.Wout;
            info = 0x80000000u | ((uint32_t)oy << 16) | (uint32_t)ox;
        }
        sRowInfo[tid] = info;
    }
    uint32_t sA_base[2], sB_base[2];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        sA_base[s] = (uint32_t)__cvta_generic_to_shared(&smem[s][0]);
        sB_base[s] = (uint32_t)__cvta_generic_to_shared(&smem[s][G2_BM * G2_STRIDE]);
    }
    __syncthreads();
    const int ar0 = tid >> 2;
    uint32_t inf0 = sRowInfo[ar0];
    uint32_t inf1 = sRowInfo[ar0 + 64];
    int oy0 = (inf0 >> 16) & 0x7fff, ox0 = inf0 & 0xffff;
    int oy1 = (inf1 >> 16) & 0x7fff, ox1 = inf1 & 0xffff;
    bool vr0 = (inf0 >> 31) != 0, vr1 = (inf1 >> 31) != 0;
    const int a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int a_boff = ((lane >> 4) & 1) * 16;
    const int b_row = lane & 7;
    const int b_boff = ((lane >> 3) & 1) * 16;
    int32_t acci[4][4][4];
    float accf[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) { acci[i][j][k] = 0; accf[i][j][k] = 0.f; }
    const int num_kt = K / G2_BK;
    conv_load_tile(sA_base[0], sB_base[0], p, n0, 0, tid, oy0, ox0, vr0, oy1, ox1, vr1);
    if (num_kt > 1)
        conv_load_tile(sA_base[1], sB_base[1], p, n0, 1, tid, oy0, ox0, vr0, oy1, ox1, vr1);
    const int ngK = K / 128;
    const int ngC = p.Cin / 128;
    int col_j0[4], col_j1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c0 = n0 + wn + j * 8 + tl * 2;
        int c1 = c0 + 1;
        col_j0[j] = c0 < O ? c0 : O - 1;
        col_j1[j] = c1 < O ? c1 : O - 1;
    }
    for (int kt = 0; kt < num_kt; ++kt) {
        if (kt + 1 < num_kt) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();
        const int s = kt & 1;
        const uint32_t sA = sA_base[s], sB = sB_base[s];
#pragma unroll
        for (int c32 = 0; c32 < 2; ++c32) {
            const int kbyte = c32 * 32;
            uint32_t b0[4], b1[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t addr = sB + (uint32_t)(((wn + j * 8 + b_row) * G2_STRIDE) + kbyte + b_boff);
                ldmatrix_x2(b0[j], b1[j], addr);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t a0, a1, a2, a3;
                uint32_t addr = sA + (uint32_t)(((wm + i * 16 + a_row) * G2_STRIDE) + kbyte + a_boff);
                ldmatrix_x4(a0, a1, a2, a3, addr);
#pragma unroll
                for (int j = 0; j < 4; ++j) mma_s8_m16n8k32(acci[i][j], a0, a1, a2, a3, b0[j], b1[j]);
            }
        }
        __syncthreads();
        if (kt + 2 < num_kt)
            conv_load_tile(sA_base[s], sB_base[s], p, n0, kt + 2, tid, oy0, ox0, vr0, oy1, ox1, vr1);
        if ((kt & 1) == 1) {
            const int g = kt >> 1;
            const int khkwg = g / ngC;
            const int cg = g - khkwg * ngC;
            const int khg = khkwg / 3;
            const int kwg = khkwg - khg * 3;
            const int dyg = khg - 1, dxg = kwg - 1;
            float as0[4], as1[4], ws0[4], ws1[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int lr0 = wm + i * 16 + group;
                int lr1 = lr0 + 8;
                uint32_t i0 = sRowInfo[lr0];
                uint32_t i1 = sRowInfo[lr1];
                int r0y = (i0 >> 16) & 0x7fff, r0x = i0 & 0xffff;
                int r1y = (i1 >> 16) & 0x7fff, r1x = i1 & 0xffff;
                int iy0 = r0y * p.stride + dyg, ix0 = r0x * p.stride + dxg;
                bool q0 = ((i0 >> 31) != 0) && iy0 >= 0 && iy0 < p.Hin && ix0 >= 0 && ix0 < p.Win;
                as0[i] = q0 ? p.Xs[(size_t)((iy0 * p.Win + ix0) * ngC + cg)] : 0.f;
                int iy1 = r1y * p.stride + dyg, ix1 = r1x * p.stride + dxg;
                bool q1 = ((i1 >> 31) != 0) && iy1 >= 0 && iy1 < p.Hin && ix1 >= 0 && ix1 < p.Win;
                as1[i] = q1 ? p.Xs[(size_t)((iy1 * p.Win + ix1) * ngC + cg)] : 0.f;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                ws0[j] = p.Ws[(size_t)col_j0[j] * ngK + g];
                ws1[j] = p.Ws[(size_t)col_j1[j] * ngK + g];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float s00 = as0[i] * ws0[j], s01 = as0[i] * ws1[j];
                    float s10 = as1[i] * ws0[j], s11 = as1[i] * ws1[j];
                    accf[i][j][0] += (float)acci[i][j][0] * s00;
                    accf[i][j][1] += (float)acci[i][j][1] * s01;
                    accf[i][j][2] += (float)acci[i][j][2] * s10;
                    accf[i][j][3] += (float)acci[i][j][3] * s11;
                    acci[i][j][0] = 0; acci[i][j][1] = 0; acci[i][j][2] = 0; acci[i][j][3] = 0;
                }
            }
        }
    }
    float wb0[4], wb1[4];
    int oc0[4], oc1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c0 = n0 + wn + j * 8 + tl * 2;
        int c1 = c0 + 1;
        oc0[j] = c0; oc1[j] = c1;
        wb0[j] = (p.bias && c0 < O) ? bf2f(p.bias[c0]) : 0.f;
        wb1[j] = (p.bias && c1 < O) ? bf2f(p.bias[c1]) : 0.f;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r0 = m0 + wm + i * 16 + group;
        int r1 = r0 + 8;
        bool v0 = r0 < M, v1 = r1 < M;
        bf16* crow0 = p.Y + (size_t)(v0 ? r0 : 0) * O;
        bf16* crow1 = p.Y + (size_t)(v1 ? r1 : 0) * O;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c0 = oc0[j], c1 = oc1[j];
            if (c0 < O) {
                if (v0) crow0[c0] = f2bf(accf[i][j][0] + wb0[j]);
                if (v1) crow1[c0] = f2bf(accf[i][j][2] + wb0[j]);
            }
            if (c1 < O) {
                if (v0) crow0[c1] = f2bf(accf[i][j][1] + wb1[j]);
                if (v1) crow1[c1] = f2bf(accf[i][j][3] + wb1[j]);
            }
        }
    }
}

inline void launch_int8_conv3x3(cudaStream_t stream, const int8_t* Xq, const float* Xs,
                                int Hin, int Win, int Cin, const int8_t* Wq, const float* Ws,
                                const bf16* bias, bf16* Y, int O, int stride) {
    Int8ConvParams p;
    p.X = Xq; p.Xs = Xs; p.W = Wq; p.Ws = Ws; p.bias = bias; p.Y = Y;
    p.Hin = Hin; p.Win = Win; p.stride = stride; p.Cin = Cin; p.O = O;
    p.Hout = (Hin + 2 - 3) / stride + 1;
    p.Wout = (Win + 2 - 3) / stride + 1;
    int M = p.Hout * p.Wout;
    int mt = (M + G2_BM - 1) / G2_BM;
    int nt = (O + G2_BN - 1) / G2_BN;
    std::string prof_tag;
    if (g_prof) prof_tag = "i8conv_s" + std::to_string(stride) + "_O" + std::to_string(O);
    ProfScope pscope(g_prof ? prof_tag.c_str() : "", stream);
    int8_conv3x3_kernel<<<mt * nt, 256, 0, stream>>>(p);
}

inline void launch_quantize_act_g128(cudaStream_t stream, const bf16* A, int8_t* Aq,
                                     float* scales, int M, int K) {
    if (K % 128 != 0) throw std::runtime_error("quantize_act_g128: K must be multiple of 128");
    std::string prof_tag;
    if (g_prof) prof_tag = "i8quant_M" + std::to_string(M) + "_K" + std::to_string(K);
    ProfScope pscope(g_prof ? prof_tag.c_str() : "", stream);
    quantize_act_g128_kernel<<<M, 256, 0, stream>>>(A, Aq, scales, M, K);
}

inline void launch_gelu_quant_g128(cudaStream_t stream, const bf16* A, int8_t* Aq,
                                   float* scales, int M, int K) {
    if (K % 128 != 0) throw std::runtime_error("gelu_quant_g128: K must be multiple of 128");
    std::string prof_tag;
    if (g_prof) prof_tag = "i8gelu_M" + std::to_string(M) + "_K" + std::to_string(K);
    ProfScope pscope(g_prof ? prof_tag.c_str() : "", stream);
    gelu_quant_g128_kernel<<<M, 256, 0, stream>>>(A, Aq, scales, M, K);
}

inline void launch_int8_gemm_g128(cudaStream_t stream,
                                  const int8_t* Aq, const float* a_scale, int M, int K,
                                  const int8_t* Wq, const float* w_scale, const bf16* bias,
                                  bf16* C, int N,
                                  const bf16* residual = nullptr, const float* gate = nullptr) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (K % 128 != 0) throw std::runtime_error("int8_gemm_g128: K must be multiple of 128");
    std::string prof_tag;
    if (g_prof) prof_tag = std::string("i8gemm_M") + std::to_string(M) + "_N" + std::to_string(N) + "_K" + std::to_string(K) + (residual ? "_res" : "");
    ProfScope pscope(g_prof ? prof_tag.c_str() : "", stream);
    Int8GemmParams p;
    p.A = Aq; p.a_scale = a_scale;
    p.W = Wq; p.w_scale = w_scale;
    p.bias = bias; p.C = C;
    p.M = M; p.N = N; p.K = K; p.KGroups = K / 128;
    p.residual = residual;
    p.gate = gate;
    int m_tiles = (M + G2_BM - 1) / G2_BM;
    int n_tiles = (N + G2_BN - 1) / G2_BN;
    dim3 grid(m_tiles * n_tiles, 1, 1);
    if (residual) {
        int8_gemm_v2_kernel<EPI_RESIDUAL><<<grid, 256, 0, stream>>>(p);
    } else {
        int8_gemm_v2_kernel<EPI_BIAS><<<grid, 256, 0, stream>>>(p);
    }
}

inline void launch_int8_gemm_swiglu(cudaStream_t stream,
                                    const int8_t* Aq, const float* a_scale, int M, int K,
                                    const int8_t* Wq, const float* w_scale, const bf16* bias,
                                    bf16* C, int N, const bf16* swiglu_in) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (K % 128 != 0) throw std::runtime_error("int8_gemm_swiglu: K must be multiple of 128");
    std::string prof_tag;
    if (g_prof) prof_tag = std::string("i8gemm_M") + std::to_string(M) + "_N" + std::to_string(N) + "_K" + std::to_string(K) + "_swiglu";
    ProfScope pscope(g_prof ? prof_tag.c_str() : "", stream);
    Int8GemmParams p{};
    p.A = Aq; p.a_scale = a_scale; p.W = Wq; p.w_scale = w_scale;
    p.bias = bias; p.C = C; p.M = M; p.N = N; p.K = K; p.KGroups = K / 128;
    p.swiglu = swiglu_in;
    int m_tiles = (M + G2_BM - 1) / G2_BM;
    int n_tiles = (N + G2_BN - 1) / G2_BN;
    dim3 grid(m_tiles * n_tiles, 1, 1);
    int8_gemm_v2_kernel<EPI_SWIGLU><<<grid, 256, 0, stream>>>(p);
}

inline void launch_int8_gemm_silu(cudaStream_t stream,
                                  const int8_t* Aq, const float* a_scale, int M, int K,
                                  const int8_t* Wq, const float* w_scale, const bf16* bias,
                                  bf16* C, int N) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (K % 128 != 0) throw std::runtime_error("int8_gemm_silu: K must be multiple of 128");
    std::string prof_tag;
    if (g_prof) prof_tag = std::string("i8gemm_M") + std::to_string(M) + "_N" + std::to_string(N) + "_K" + std::to_string(K) + "_silu";
    ProfScope pscope(g_prof ? prof_tag.c_str() : "", stream);
    Int8GemmParams p{};
    p.A = Aq; p.a_scale = a_scale; p.W = Wq; p.w_scale = w_scale;
    p.bias = bias; p.C = C; p.M = M; p.N = N; p.K = K; p.KGroups = K / 128;
    int m_tiles = (M + G2_BM - 1) / G2_BM;
    int n_tiles = (N + G2_BN - 1) / G2_BN;
    dim3 grid(m_tiles * n_tiles, 1, 1);
    int8_gemm_v2_kernel<EPI_SILU><<<grid, 256, 0, stream>>>(p);
}
