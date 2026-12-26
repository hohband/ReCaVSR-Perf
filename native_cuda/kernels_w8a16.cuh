#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "kernels_gemm.cuh"

// =============================================================================
// Fused Native sm_120 Tensor Core W8A16 GEMM (ZERO external libraries!)
//   - Keeps 4.97 GB INT8 weights resident in VRAM; ELIMINATES 84 MiB d_w_stage!
//   - Eliminates separate dequant_i8_to_bf16 kernel launch & VRAM roundtrip (5x less B BW!)
//   - Double-buffered SMEM (32 KB): cp.async for A + register-prefetched int4 for B
//   - Exact same swizzled ldmatrix + mma.sync.aligned.m16n8k16.row.col as BF16 GEMM
// =============================================================================

__device__ __forceinline__ uint32_t dq_4_i8_to_bf16x2(int w_packed, float sc) {
    int8_t b0 = (int8_t)(w_packed & 0xff);
    int8_t b1 = (int8_t)((w_packed >> 8) & 0xff);
    __nv_bfloat162 v = __floats2bfloat162_rn((float)b0 * sc, (float)b1 * sc);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void dequant_16_i8_to_smem_swizzled(
    const int4& w16, float sc, __nv_bfloat16* dst0, __nv_bfloat16* dst1)
{
    uint4 o0, o1;
    o0.x = dq_4_i8_to_bf16x2(w16.x, sc);
    o0.y = dq_4_i8_to_bf16x2(w16.x >> 16, sc);
    o0.z = dq_4_i8_to_bf16x2(w16.y, sc);
    o0.w = dq_4_i8_to_bf16x2(w16.y >> 16, sc);
    o1.x = dq_4_i8_to_bf16x2(w16.z, sc);
    o1.y = dq_4_i8_to_bf16x2(w16.z >> 16, sc);
    o1.z = dq_4_i8_to_bf16x2(w16.w, sc);
    o1.w = dq_4_i8_to_bf16x2(w16.w >> 16, sc);
    *reinterpret_cast<uint4*>(dst0) = o0;
    *reinterpret_cast<uint4*>(dst1) = o1;
}

template <int EPI, bool CHECK_MNK>
__global__ void __launch_bounds__(256, 2) k_gemm_w8a16_128x128x32(
    const __nv_bfloat16* __restrict__ A,   // [M, K] bf16
    const int8_t* __restrict__ B_i8,       // [N, K] int8
    const float* __restrict__ b_scale,     // [N] f32
    const float* __restrict__ bias,        // [N] or nullptr
    const float* __restrict__ gate,        // [N] or nullptr
    __nv_bfloat16* __restrict__ C,         // [M, N] bf16
    int M, int N, int K)
{
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int STAGES = 2;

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

    float acc[2][8][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    const int num_k = (K + BK - 1) / BK;
    const int K16 = K >> 4; // int4 stride for INT8 B (16 int8 per int4)

    // Per-thread B coordinates: 128 rows x 2 int4/row = 256 int4 (1 per thread!)
    const int b_r = tid >> 1;
    const int b_c = tid & 1;
    const int gn_b = block_n + b_r;
    const bool ok_b = (!CHECK_MNK) || (gn_b < N);
    const float sc_b = ok_b ? b_scale[gn_b] : 0.0f;
    const int b_sc0 = (b_c * 2 + 0) ^ (b_r & 3);
    const int b_sc1 = (b_c * 2 + 1) ^ (b_r & 3);
    const int4* B16 = reinterpret_cast<const int4*>(B_i8);

    auto load_A_stage = [&](int stage, int k_tile) {
        int k0 = k_tile * BK;
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            int idx = tid + c * 256;
            int r = idx >> 2;
            int kc = idx & 3;
            int sc = kc ^ (r & 3);
            int gm = block_m + r;
            int gk = k0 + kc * 8;
            uint32_t sptr_a = smem_u32addr(&smem_A[stage][r][sc * 8]);
            if constexpr (CHECK_MNK) {
                cp_async_cg_16_pred(sptr_a, A + (int64_t)gm * K + gk, (gm < M) && (gk + 7 < K));
            } else {
                cp_async_cg_16(sptr_a, A + (int64_t)gm * K + gk);
            }
        }
        cp_async_commit();
    };

    auto load_B_reg = [&](int k_tile) -> int4 {
        int gk16 = k_tile * 2 + b_c;
        if (!CHECK_MNK || (ok_b && gk16 < K16)) {
            return B16[(int64_t)gn_b * K16 + gk16];
        }
        return make_int4(0, 0, 0, 0);
    };

    // Prologue: load tile 0
    if (num_k > 0) {
        load_A_stage(0, 0);
        int4 w0 = load_B_reg(0);
        dequant_16_i8_to_smem_swizzled(w0, sc_b, &smem_B[0][b_r][b_sc0 * 8], &smem_B[0][b_r][b_sc1 * 8]);
    }
    cp_async_wait<0>();
    __syncthreads();

    int lane_m16 = lane & 15;
    int lane_hi = (lane >> 4) & 1;
    int lane_n8 = lane & 7;
    int lane_nhi = (lane >> 3) & 1;

    for (int kt = 0; kt < num_k; ++kt) {
        int cur = kt & 1;
        int nxt = cur ^ 1;
        int4 next_w;
        if (kt + 1 < num_k) {
            load_A_stage(nxt, kt + 1);
            next_w = load_B_reg(kt + 1);
        }

        // Compute MMA on cur stage while A[kt+1] cp.async and B[kt+1] are in flight!
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a_frag[2][4];
            uint32_t b_frag[8][2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = wy * 32 + mi * 16 + lane_m16;
                int ac = (ks * 2 + lane_hi) ^ (ar & 3);
                ldmatrix_x4(a_frag[mi], smem_u32addr(&smem_A[cur][ar][ac * 8]));
            }
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                int br = wx * 64 + ni * 8 + lane_n8;
                int bc = (ks * 2 + lane_nhi) ^ (br & 3);
                ldmatrix_x2(b_frag[ni], smem_u32addr(&smem_B[cur][br][bc * 8]));
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni)
                    mma_m16n8k16_bf16(acc[mi][ni], a_frag[mi], b_frag[ni], acc[mi][ni]);
        }

        if (kt + 1 < num_k) {
            dequant_16_i8_to_smem_swizzled(next_w, sc_b, &smem_B[nxt][b_r][b_sc0 * 8], &smem_B[nxt][b_r][b_sc1 * 8]);
            cp_async_wait<0>();
            __syncthreads();
        }
    }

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
                v0 += b0; v1 += b1;
                if constexpr (EPI == EPI_BIAS_GELU) {
                    v0 = gelu_tanh_f32(v0); v1 = gelu_tanh_f32(v1);
                } else if constexpr (EPI == EPI_BIAS_SILU) {
                    v0 = silu_f32(v0); v1 = silu_f32(v1);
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
            write_pair(r0, acc[mi][ni][0], acc[mi][ni][1]);
            write_pair(r1, acc[mi][ni][2], acc[mi][ni][3]);
        }
    }
}

template <int EPI>
inline void launch_gemm_w8a16(
    const __nv_bfloat16* A, const int8_t* B_i8, const float* b_scale,
    const float* bias, const float* gate,
    __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream)
{
    dim3 block(256);
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    if ((M % 128 == 0) && (N % 128 == 0) && (K % 32 == 0)) {
        k_gemm_w8a16_128x128x32<EPI, false><<<grid, block, 0, stream>>>(A, B_i8, b_scale, bias, gate, C, M, N, K);
    } else {
        k_gemm_w8a16_128x128x32<EPI, true><<<grid, block, 0, stream>>>(A, B_i8, b_scale, bias, gate, C, M, N, K);
    }
}
