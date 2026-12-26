#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

// =============================================================================
// High-Performance Native sm_120 Tensor Core GEMM (ZERO external libraries)
// Computes: C[M, N] = epilogue(A[M, K] @ B[N, K]^T + bias[N])
//   A: row-major [M, K]
//   B: row-major [N, K] (standard PyTorch Linear weight layout!)
//   C: row-major [M, N]
//
// Uses PTX: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
//           cp.async.cg.shared.global (16-byte async copies)
//           double-buffered shared memory with XOR swizzle (bank-conflict-free)
// =============================================================================

enum GemmEpilogue {
    EPI_NONE = 0,
    EPI_BIAS = 1,
    EPI_BIAS_GELU = 2,
    EPI_BIAS_ADD = 3,       // C += A@B^T + bias
    EPI_BIAS_GATE_ADD = 4,  // C = C + (A@B^T + bias) * gate[N]
    EPI_BIAS_SILU = 5,
};

__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t dst_smem, const void* src_gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(dst_smem), "l"(src_gmem));
}

__device__ __forceinline__ void cp_async_cg_16_pred(uint32_t dst_smem, const void* src_gmem, bool valid) {
    int src_size = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst_smem), "l"(src_gmem), "r"(src_size));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4])
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4])
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4])
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3])
    );
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t r[2], uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(smem_addr));
}

// -----------------------------------------------------------------------------
// BF16 GEMM Kernel: BM=128, BN=128, BK=32, 8 warps (256 threads)
//   Warp grid: 4 warps along M (32 rows/warp) x 2 warps along N (64 cols/warp)
//   Wait: actually 2x4 or 4x2 — each warp computes 2x8 = 16 mma(16x8) tiles!
//   SMEM per stage: (128*32 + 128*32) * 2 B = 16 KB -> 3 stages = 48 KB (fits 2 CTAs/SM!)
//   Wait: using 2 stages = 32 KB fits 3 CTAs/SM easily if regs allow, or 3 stages = 48 KB.
//   Here stride_k = 32 bf16 = 64 bytes = 4 x 16B chunks.
//   Swizzle: chunk_idx ^= (row & 3) for bank-conflict-free 128-bit ldmatrix/cp.async!
// -----------------------------------------------------------------------------
template <int EPI, bool CHECK_MNK>
__global__ void __launch_bounds__(256, 2) k_gemm_bf16_128x128x32(
    const __nv_bfloat16* __restrict__ A,   // [M, K]
    const __nv_bfloat16* __restrict__ B,   // [N, K]
    const float* __restrict__ bias,        // [N] or nullptr
    const float* __restrict__ gate,        // [N] or nullptr
    __nv_bfloat16* __restrict__ C,         // [M, N]
    int M, int N, int K)
{
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int STAGES = 3;

    // 256 threads = 8 warps: WM=4, WN=2 -> warp tile 32x64 -> 2x8 mma tiles (16x8 each)
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wy = wid >> 1;   // 0..3 (32 rows each)
    const int wx = wid & 1;    // 0..1 (64 cols each)

    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;
    if (block_m >= M || block_n >= N) return;

    __shared__ __align__(128) __nv_bfloat16 smem_A[STAGES][BM][BK];
    __shared__ __align__(128) __nv_bfloat16 smem_B[STAGES][BN][BK];

    // Accumulators: 2 (M) x 8 (N) x 4 floats = 64 regs
    float acc[2][8][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    const int num_k = (K + BK - 1) / BK;

    // Async load helper: each thread loads 2 x 16B = 16 bf16 from A and 2 x 16B from B per stage
    // Tile A is 128 x 32 bf16 = 512 x 16B chunks = 2 chunks/thread
    // Tile B is 128 x 32 bf16 = 512 x 16B chunks = 2 chunks/thread
    auto load_stage = [&](int stage, int k_tile) {
        int k0 = k_tile * BK;
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            int idx = tid + c * 256;       // 0..511
            int r = idx >> 2;              // 0..127
            int kc = idx & 3;              // 0..3 (each is 8 bf16 = 16B)
            int sc = kc ^ (r & 3);         // swizzled col chunk
            int gm = block_m + r;
            int gk = k0 + kc * 8;
            uint32_t sptr_a = smem_u32addr(&smem_A[stage][r][sc * 8]);
            if constexpr (CHECK_MNK) {
                bool valid = (gm < M) && (gk + 7 < K);
                cp_async_cg_16_pred(sptr_a, A + (int64_t)gm * K + gk, valid);
            } else {
                cp_async_cg_16(sptr_a, A + (int64_t)gm * K + gk);
            }

            int gn = block_n + r;
            uint32_t sptr_b = smem_u32addr(&smem_B[stage][r][sc * 8]);
            if constexpr (CHECK_MNK) {
                bool valid = (gn < N) && (gk + 7 < K);
                cp_async_cg_16_pred(sptr_b, B + (int64_t)gn * K + gk, valid);
            } else {
                cp_async_cg_16(sptr_b, B + (int64_t)gn * K + gk);
            }
        }
        cp_async_commit();
    };

    // Prime pipeline
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < num_k) load_stage(s, s);
        else cp_async_commit();
    }

    int lane_m16 = lane & 15;       // 0..15 for ldmatrix.x4
    int lane_hi = (lane >> 4) & 1;  // 0..1 (selects k half 0..7 or 8..15)
    int lane_n8 = lane & 7;         // 0..7 for ldmatrix.x2
    int lane_nhi = (lane >> 3) & 1; // 0..1 (selects k half for B)

    for (int kt = 0; kt < num_k; ++kt) {
        int next_kt = kt + STAGES - 1;
        int next_stage = next_kt % STAGES;
        if (next_kt < num_k) {
            load_stage(next_stage, next_kt);
        } else {
            cp_async_commit();
        }
        cp_async_wait<STAGES - 1>();
        __syncthreads();

        int cur_stage = kt % STAGES;

        // BK = 32 -> 2 k-steps of k=16
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a_frag[2][4];
            uint32_t b_frag[8][2];

            // Load A fragments (2 tiles of 16x16)
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = wy * 32 + mi * 16 + lane_m16;
                int ac = (ks * 2 + lane_hi) ^ (ar & 3);
                ldmatrix_x4(a_frag[mi], smem_u32addr(&smem_A[cur_stage][ar][ac * 8]));
            }
            // Load B fragments (8 tiles of 8x16)
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                int br = wx * 64 + ni * 8 + lane_n8;
                int bc = (ks * 2 + lane_nhi) ^ (br & 3);
                ldmatrix_x2(b_frag[ni], smem_u32addr(&smem_B[cur_stage][br][bc * 8]));
            }
            // MMA 2x8
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    mma_m16n8k16_bf16(acc[mi][ni], a_frag[mi], b_frag[ni], acc[mi][ni]);
                }
            }
        }
        __syncthreads();
    }
    cp_async_wait<0>();

    // Epilogue writeback: each mma tile (16x8) maps:
    //   d[0], d[1] -> row = (lane / 4),     col = (lane % 4)*2 + {0,1}
    //   d[2], d[3] -> row = (lane / 4) + 8, col = (lane % 4)*2 + {0,1}
    int t_row = lane >> 2;
    int t_col = (lane & 3) << 1;

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = block_m + wy * 32 + mi * 16 + t_row;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int c0 = block_n + wx * 64 + ni * 8 + t_col;
            float b0 = (EPI != EPI_NONE && bias && (!CHECK_MNK || c0 < N)) ? bias[c0] : 0.0f;
            float b1 = (EPI != EPI_NONE && bias && (!CHECK_MNK || c0 + 1 < N)) ? bias[c0 + 1] : 0.0f;
            float g0 = (EPI == EPI_BIAS_GATE_ADD && gate && (!CHECK_MNK || c0 < N)) ? gate[c0] : 1.0f;
            float g1 = (EPI == EPI_BIAS_GATE_ADD && gate && (!CHECK_MNK || c0 + 1 < N)) ? gate[c0 + 1] : 1.0f;

            auto write_pair = [&](int r, float v0, float v1) {
                if (CHECK_MNK && (r >= M || c0 >= N)) return;
                v0 += b0;
                v1 += b1;
                if constexpr (EPI == EPI_BIAS_GELU) {
                    v0 = gelu_tanh_f32(v0);
                    v1 = gelu_tanh_f32(v1);
                } else if constexpr (EPI == EPI_BIAS_SILU) {
                    v0 = silu_f32(v0);
                    v1 = silu_f32(v1);
                }
                __nv_bfloat16* dst = C + (int64_t)r * N + c0;
                if constexpr (EPI == EPI_BIAS_ADD) {
                    v0 += __bfloat162float(dst[0]);
                    if (!CHECK_MNK || c0 + 1 < N) v1 += __bfloat162float(dst[1]);
                } else if constexpr (EPI == EPI_BIAS_GATE_ADD) {
                    v0 = __bfloat162float(dst[0]) + v0 * g0;
                    if (!CHECK_MNK || c0 + 1 < N) v1 = __bfloat162float(dst[1]) + v1 * g1;
                }
                if (!CHECK_MNK || (c0 + 1 < N)) {
                    __nv_bfloat162 packed = __floats2bfloat162_rn(v0, v1);
                    *reinterpret_cast<__nv_bfloat162*>(dst) = packed;
                } else {
                    dst[0] = __float2bfloat16_rn(v0);
                }
            };
            write_pair(r0, acc[mi][ni][0], acc[mi][ni][1]);
            write_pair(r1, acc[mi][ni][2], acc[mi][ni][3]);
        }
    }
}

// Convenience launcher
template <int EPI>
inline void launch_gemm_bf16(
    const __nv_bfloat16* A, const __nv_bfloat16* B,
    const float* bias, const float* gate,
    __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream)
{
    dim3 block(256);
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    if ((M % 128 == 0) && (N % 128 == 0) && (K % 32 == 0)) {
        k_gemm_bf16_128x128x32<EPI, false><<<grid, block, 0, stream>>>(A, B, bias, gate, C, M, N, K);
    } else {
        k_gemm_bf16_128x128x32<EPI, true><<<grid, block, 0, stream>>>(A, B, bias, gate, C, M, N, K);
    }
}

// =============================================================================
// FP8 (E4M3FN) W8A8 Tensor Core GEMM for sm_120 (Blackwell)!
//   2x Tensor Core throughput vs BF16, 50% VRAM for weights!
//   A: [M, K] e4m3fn + a_scale[M] f32 (per-token dynamic quant)
//   B: [N, K] e4m3fn + b_scale[N] f32 (per-output-row static quant)
//   C: [M, N] bf16 = epilogue((A@B^T) * a_scale[m] * b_scale[n] + bias[n])
// =============================================================================
__global__ void k_quant_bf16_to_e4m3_row(
    const __nv_bfloat16* __restrict__ src,  // [M, K]
    uint8_t* __restrict__ dst,              // [M, K] e4m3fn raw bytes
    float* __restrict__ scale,              // [M] f32
    int K)
{
    int row = blockIdx.x;
    const __nv_bfloat16* sr = src + (int64_t)row * K;
    uint8_t* dr = dst + (int64_t)row * K;
    __shared__ float s_max[32];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = blockDim.x >> 5;

    float amax = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        amax = fmaxf(amax, fabsf(__bfloat162float(sr[i])));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    }
    if (lane == 0) s_max[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float bm = (lane < nwarps) ? s_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, off));
        }
        if (lane == 0) {
            float sc = fmaxf(bm / 448.0f, 1e-12f);
            s_max[0] = sc;
            scale[row] = sc;
        }
    }
    __syncthreads();
    float inv_sc = 1.0f / s_max[0];
    for (int i = tid; i < K; i += blockDim.x) {
        float v = __bfloat162float(sr[i]) * inv_sc;
        __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
        dr[i] = static_cast<uint8_t>(q);
    }
}

template <int EPI, bool CHECK_MNK>
__global__ void __launch_bounds__(256, 2) k_gemm_e4m3_128x128x64(
    const uint8_t* __restrict__ A,         // [M, K] e4m3fn
    const uint8_t* __restrict__ B,         // [N, K] e4m3fn
    const float* __restrict__ a_scale,     // [M]
    const float* __restrict__ b_scale,     // [N]
    const float* __restrict__ bias,        // [N] or nullptr
    const float* __restrict__ gate,        // [N] or nullptr
    __nv_bfloat16* __restrict__ C,         // [M, N]
    int M, int N, int K)
{
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 64;   // 64 bytes per row = 4 x 16B chunks!
    constexpr int STAGES = 3;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wy = wid >> 1;  // 0..3
    const int wx = wid & 1;   // 0..1

    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;
    if (block_m >= M || block_n >= N) return;

    __shared__ __align__(128) uint8_t smem_A[STAGES][BM][BK];
    __shared__ __align__(128) uint8_t smem_B[STAGES][BN][BK];

    float acc[2][8][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    const int num_k = (K + BK - 1) / BK;

    auto load_stage = [&](int stage, int k_tile) {
        int k0 = k_tile * BK;
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            int idx = tid + c * 256;
            int r = idx >> 2;
            int kc = idx & 3;          // 0..3 (each is 16 bytes = 16 e4m3)
            int sc = kc ^ (r & 3);
            int gm = block_m + r;
            int gk = k0 + kc * 16;
            uint32_t sptr_a = smem_u32addr(&smem_A[stage][r][sc * 16]);
            if constexpr (CHECK_MNK) {
                cp_async_cg_16_pred(sptr_a, A + (int64_t)gm * K + gk, (gm < M) && (gk + 15 < K));
            } else {
                cp_async_cg_16(sptr_a, A + (int64_t)gm * K + gk);
            }
            int gn = block_n + r;
            uint32_t sptr_b = smem_u32addr(&smem_B[stage][r][sc * 16]);
            if constexpr (CHECK_MNK) {
                cp_async_cg_16_pred(sptr_b, B + (int64_t)gn * K + gk, (gn < N) && (gk + 15 < K));
            } else {
                cp_async_cg_16(sptr_b, B + (int64_t)gn * K + gk);
            }
        }
        cp_async_commit();
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < num_k) load_stage(s, s);
        else cp_async_commit();
    }

    int t_row = lane >> 2;      // 0..7
    int t_col4 = (lane & 3) * 4; // 0,4,8,12 bytes

    for (int kt = 0; kt < num_k; ++kt) {
        int next_kt = kt + STAGES - 1;
        if (next_kt < num_k) load_stage(next_kt % STAGES, next_kt);
        else cp_async_commit();
        cp_async_wait<STAGES - 1>();
        __syncthreads();

        int cur_stage = kt % STAGES;

        // BK = 64 -> 2 k-steps of k=32
        // For m16n8k32 e4m3:
        //   A regs (4 uint32 = 16 bytes): row={t_row, t_row+8} x col={t_col4, t_col4+16}
        //   B regs (2 uint32 =  8 bytes): row={t_row}          x col={t_col4, t_col4+16}
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int kc0 = ks * 2;
            int kc1 = ks * 2 + 1;
            uint32_t a_frag[2][4];
            uint32_t b_frag[8][2];

            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r0 = wy * 32 + mi * 16 + t_row;
                int r1 = r0 + 8;
                int c00 = (kc0 ^ (r0 & 3)) * 16 + t_col4;
                int c01 = (kc1 ^ (r0 & 3)) * 16 + t_col4;
                int c10 = (kc0 ^ (r1 & 3)) * 16 + t_col4;
                int c11 = (kc1 ^ (r1 & 3)) * 16 + t_col4;
                a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(&smem_A[cur_stage][r0][c00]);
                a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(&smem_A[cur_stage][r1][c10]);
                a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(&smem_A[cur_stage][r0][c01]);
                a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(&smem_A[cur_stage][r1][c11]);
            }
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                int r0 = wx * 64 + ni * 8 + t_row;
                int c00 = (kc0 ^ (r0 & 3)) * 16 + t_col4;
                int c01 = (kc1 ^ (r0 & 3)) * 16 + t_col4;
                b_frag[ni][0] = *reinterpret_cast<const uint32_t*>(&smem_B[cur_stage][r0][c00]);
                b_frag[ni][1] = *reinterpret_cast<const uint32_t*>(&smem_B[cur_stage][r0][c01]);
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    mma_m16n8k32_e4m3(acc[mi][ni], a_frag[mi], b_frag[ni], acc[mi][ni]);
                }
            }
        }
        __syncthreads();
    }
    cp_async_wait<0>();

    int t_col = (lane & 3) << 1;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = block_m + wy * 32 + mi * 16 + t_row;
        int r1 = r0 + 8;
        float sa0 = (!CHECK_MNK || r0 < M) ? a_scale[r0] : 0.0f;
        float sa1 = (!CHECK_MNK || r1 < M) ? a_scale[r1] : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int c0 = block_n + wx * 64 + ni * 8 + t_col;
            float sb0 = (!CHECK_MNK || c0 < N) ? b_scale[c0] : 0.0f;
            float sb1 = (!CHECK_MNK || c0 + 1 < N) ? b_scale[c0 + 1] : 0.0f;
            float b0 = (EPI != EPI_NONE && bias && (!CHECK_MNK || c0 < N)) ? bias[c0] : 0.0f;
            float b1 = (EPI != EPI_NONE && bias && (!CHECK_MNK || c0 + 1 < N)) ? bias[c0 + 1] : 0.0f;
            float g0 = (EPI == EPI_BIAS_GATE_ADD && gate && (!CHECK_MNK || c0 < N)) ? gate[c0] : 1.0f;
            float g1 = (EPI == EPI_BIAS_GATE_ADD && gate && (!CHECK_MNK || c0 + 1 < N)) ? gate[c0 + 1] : 1.0f;

            auto write_pair = [&](int r, float sa, float v0, float v1) {
                if (CHECK_MNK && (r >= M || c0 >= N)) return;
                v0 = v0 * (sa * sb0) + b0;
                v1 = v1 * (sa * sb1) + b1;
                if constexpr (EPI == EPI_BIAS_GELU) {
                    v0 = gelu_tanh_f32(v0);
                    v1 = gelu_tanh_f32(v1);
                } else if constexpr (EPI == EPI_BIAS_SILU) {
                    v0 = silu_f32(v0);
                    v1 = silu_f32(v1);
                }
                __nv_bfloat16* dst = C + (int64_t)r * N + c0;
                if constexpr (EPI == EPI_BIAS_ADD) {
                    v0 += __bfloat162float(dst[0]);
                    if (!CHECK_MNK || c0 + 1 < N) v1 += __bfloat162float(dst[1]);
                } else if constexpr (EPI == EPI_BIAS_GATE_ADD) {
                    v0 = __bfloat162float(dst[0]) + v0 * g0;
                    if (!CHECK_MNK || c0 + 1 < N) v1 = __bfloat162float(dst[1]) + v1 * g1;
                }
                if (!CHECK_MNK || (c0 + 1 < N)) {
                    *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
                } else {
                    dst[0] = __float2bfloat16_rn(v0);
                }
            };
            write_pair(r0, sa0, acc[mi][ni][0], acc[mi][ni][1]);
            write_pair(r1, sa1, acc[mi][ni][2], acc[mi][ni][3]);
        }
    }
}

template <int EPI>
inline void launch_gemm_e4m3(
    const uint8_t* A, const uint8_t* B,
    const float* a_scale, const float* b_scale,
    const float* bias, const float* gate,
    __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream)
{
    dim3 block(256);
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    if ((M % 128 == 0) && (N % 128 == 0) && (K % 64 == 0)) {
        k_gemm_e4m3_128x128x64<EPI, false><<<grid, block, 0, stream>>>(A, B, a_scale, b_scale, bias, gate, C, M, N, K);
    } else {
        k_gemm_e4m3_128x128x64<EPI, true><<<grid, block, 0, stream>>>(A, B, a_scale, b_scale, bias, gate, C, M, N, K);
    }
}

// =============================================================================
// Native INT8 W8A8 Tensor Core GEMM for sm_120 (Blackwell)!
//   2x Tensor Core throughput vs BF16 + 7-bit mantissa precision (vs 3-bit FP8!)
// =============================================================================
__global__ void k_quant_bf16_to_i8_row(
    const __nv_bfloat16* __restrict__ src,
    int8_t* __restrict__ dst,
    float* __restrict__ scale,
    int K)
{
    int row = blockIdx.x;
    const __nv_bfloat16* sr = src + (int64_t)row * K;
    int8_t* dr = dst + (int64_t)row * K;
    __shared__ float s_max[32];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = blockDim.x >> 5;

    float amax = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        amax = fmaxf(amax, fabsf(__bfloat162float(sr[i])));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    if (lane == 0) s_max[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float bm = (lane < nwarps) ? s_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, off));
        if (lane == 0) {
            float sc = fmaxf(bm / 127.0f, 1e-12f);
            s_max[0] = sc;
            scale[row] = sc;
        }
    }
    __syncthreads();
    float inv_sc = 1.0f / s_max[0];
    for (int i = tid; i < K; i += blockDim.x) {
        int q = __float2int_rn(__bfloat162float(sr[i]) * inv_sc);
        q = max(-127, min(127, q));
        dr[i] = static_cast<int8_t>(q);
    }
}

template <int EPI, bool CHECK_MNK>
__global__ void __launch_bounds__(256, 2) k_gemm_i8_128x128x64(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    const float* __restrict__ a_scale,
    const float* __restrict__ b_scale,
    const float* __restrict__ bias,
    const float* __restrict__ gate,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K)
{
    constexpr int BM = 128, BN = 128, BK = 64, STAGES = 3;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wy = wid >> 1;
    const int wx = wid & 1;
    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;
    if (block_m >= M || block_n >= N) return;

    __shared__ __align__(128) int8_t smem_A[STAGES][BM][BK];
    __shared__ __align__(128) int8_t smem_B[STAGES][BN][BK];

    int acc[2][8][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0;

    const int num_k = (K + BK - 1) / BK;
    auto load_stage = [&](int stage, int k_tile) {
        int k0 = k_tile * BK;
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            int idx = tid + c * 256;
            int r = idx >> 2;
            int kc = idx & 3;
            int sc = kc ^ (r & 3);
            int gm = block_m + r;
            int gk = k0 + kc * 16;
            uint32_t sptr_a = smem_u32addr(&smem_A[stage][r][sc * 16]);
            if constexpr (CHECK_MNK) cp_async_cg_16_pred(sptr_a, A + (int64_t)gm * K + gk, (gm < M) && (gk + 15 < K));
            else                     cp_async_cg_16(sptr_a, A + (int64_t)gm * K + gk);
            int gn = block_n + r;
            uint32_t sptr_b = smem_u32addr(&smem_B[stage][r][sc * 16]);
            if constexpr (CHECK_MNK) cp_async_cg_16_pred(sptr_b, B + (int64_t)gn * K + gk, (gn < N) && (gk + 15 < K));
            else                     cp_async_cg_16(sptr_b, B + (int64_t)gn * K + gk);
        }
        cp_async_commit();
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < num_k) load_stage(s, s);
        else cp_async_commit();
    }

    int t_row = lane >> 2;
    int t_col4 = (lane & 3) * 4;
    for (int kt = 0; kt < num_k; ++kt) {
        int next_kt = kt + STAGES - 1;
        if (next_kt < num_k) load_stage(next_kt % STAGES, next_kt);
        else cp_async_commit();
        cp_async_wait<STAGES - 1>();
        __syncthreads();

        int cur_stage = kt % STAGES;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int kc0 = ks * 2, kc1 = ks * 2 + 1;
            uint32_t a_frag[2][4], b_frag[8][2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r0 = wy * 32 + mi * 16 + t_row, r1 = r0 + 8;
                a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(&smem_A[cur_stage][r0][(kc0 ^ (r0 & 3)) * 16 + t_col4]);
                a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(&smem_A[cur_stage][r1][(kc0 ^ (r1 & 3)) * 16 + t_col4]);
                a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(&smem_A[cur_stage][r0][(kc1 ^ (r0 & 3)) * 16 + t_col4]);
                a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(&smem_A[cur_stage][r1][(kc1 ^ (r1 & 3)) * 16 + t_col4]);
            }
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                int r0 = wx * 64 + ni * 8 + t_row;
                b_frag[ni][0] = *reinterpret_cast<const uint32_t*>(&smem_B[cur_stage][r0][(kc0 ^ (r0 & 3)) * 16 + t_col4]);
                b_frag[ni][1] = *reinterpret_cast<const uint32_t*>(&smem_B[cur_stage][r0][(kc1 ^ (r0 & 3)) * 16 + t_col4]);
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni)
                    mma_m16n8k32_s8(acc[mi][ni], a_frag[mi], b_frag[ni], acc[mi][ni]);
        }
        __syncthreads();
    }
    cp_async_wait<0>();

    int t_col = (lane & 3) << 1;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = block_m + wy * 32 + mi * 16 + t_row, r1 = r0 + 8;
        float sa0 = (!CHECK_MNK || r0 < M) ? a_scale[r0] : 0.0f;
        float sa1 = (!CHECK_MNK || r1 < M) ? a_scale[r1] : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int c0 = block_n + wx * 64 + ni * 8 + t_col;
            float sb0 = (!CHECK_MNK || c0 < N) ? b_scale[c0] : 0.0f;
            float sb1 = (!CHECK_MNK || c0 + 1 < N) ? b_scale[c0 + 1] : 0.0f;
            float b0 = (EPI != EPI_NONE && bias && (!CHECK_MNK || c0 < N)) ? bias[c0] : 0.0f;
            float b1 = (EPI != EPI_NONE && bias && (!CHECK_MNK || c0 + 1 < N)) ? bias[c0 + 1] : 0.0f;
            float g0 = (EPI == EPI_BIAS_GATE_ADD && gate && (!CHECK_MNK || c0 < N)) ? gate[c0] : 1.0f;
            float g1 = (EPI == EPI_BIAS_GATE_ADD && gate && (!CHECK_MNK || c0 + 1 < N)) ? gate[c0 + 1] : 1.0f;

            auto write_pair = [&](int r, float sa, int iv0, int iv1) {
                if (CHECK_MNK && (r >= M || c0 >= N)) return;
                float v0 = (float)iv0 * (sa * sb0) + b0;
                float v1 = (float)iv1 * (sa * sb1) + b1;
                if constexpr (EPI == EPI_BIAS_GELU) { v0 = gelu_tanh_f32(v0); v1 = gelu_tanh_f32(v1); }
                else if constexpr (EPI == EPI_BIAS_SILU) { v0 = silu_f32(v0); v1 = silu_f32(v1); }
                __nv_bfloat16* dst = C + (int64_t)r * N + c0;
                if constexpr (EPI == EPI_BIAS_ADD) {
                    v0 += __bfloat162float(dst[0]);
                    if (!CHECK_MNK || c0 + 1 < N) v1 += __bfloat162float(dst[1]);
                } else if constexpr (EPI == EPI_BIAS_GATE_ADD) {
                    v0 = __bfloat162float(dst[0]) + v0 * g0;
                    if (!CHECK_MNK || c0 + 1 < N) v1 = __bfloat162float(dst[1]) + v1 * g1;
                }
                if (!CHECK_MNK || (c0 + 1 < N)) *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
                else dst[0] = __float2bfloat16_rn(v0);
            };
            write_pair(r0, sa0, acc[mi][ni][0], acc[mi][ni][1]);
            write_pair(r1, sa1, acc[mi][ni][2], acc[mi][ni][3]);
        }
    }
}

template <int EPI>
inline void launch_gemm_i8(
    const int8_t* A, const int8_t* B,
    const float* a_scale, const float* b_scale,
    const float* bias, const float* gate,
    __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream)
{
    dim3 block(256);
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    if ((M % 128 == 0) && (N % 128 == 0) && (K % 64 == 0)) {
        k_gemm_i8_128x128x64<EPI, false><<<grid, block, 0, stream>>>(A, B, a_scale, b_scale, bias, gate, C, M, N, K);
    } else {
        k_gemm_i8_128x128x64<EPI, true><<<grid, block, 0, stream>>>(A, B, a_scale, b_scale, bias, gate, C, M, N, K);
    }
}
