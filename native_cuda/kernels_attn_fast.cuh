#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// =============================================================================
// Fast Native Tensor Core Attention Kernels (sm_120) — ZERO external libraries
// 1. DiT Self-Attention (paired_local): FlashAttention-style warp-cooperative
//    mma.sync.m16n8k16 for Q@K^T and P@V with online FP32 softmax!
// 2. DiT Cross-Attention: mma.sync.m16n8k16 over KLEN=512 with online FP32 softmax!
// 3. FlashDecoder Local Attention: precomputed 3D RoPE tables (zero trig in loop)
//    + shared-memory tiled K/V reuse across 4 query tokens!
// =============================================================================

__device__ __forceinline__ void attn_mma_m16n8k16_bf16(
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

__device__ __forceinline__ uint32_t attn_smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void attn_ldmatrix_x4(uint32_t r[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void attn_ldmatrix_x2(uint32_t r[2], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}

__device__ __forceinline__ void attn_ldmatrix_x2_trans(uint32_t r[2], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&p);
}

// -----------------------------------------------------------------------------
// DiT Self-Attention (paired_local) — Tensor Core FlashAttention!
//   Tile: BM_Q = 16 queries (in same (qt, qy) row, so IDENTICAL window!),
//         TILE_K = 64 keys per iteration, HEAD_DIM = 128
//   Threads: 128 (4 warps).
//     WAIT: To maximize occupancy & simplicity with ZERO inter-warp softmax sync:
//     **1 warp = 32 threads handles 16 queries x 128 head_dim!**
//     With 4 warps/CTA, each CTA handles 4 independent 16-query tiles? No, for W=40
//     there are only 3 tiles of 16 along W. So 1 warp/CTA OR 1 warp handles 16
//     queries and 4 warps split the 64 keys? Actually 1 warp/CTA = 3 * 30 * 6 * 24 = 12,960 CTAs!
//     Wait: with 36 SMs on RTX 5060 Ti, 4 warps/CTA handling 4 different (head or row)
//     OR 1 CTA (4 warps) handling 16 queries by splitting O[16, 128] or sharing K/V in SMEM:
//       - 4 warps cooperatively load K[32, 128] and V[32, 128] into SMEM
//       - **1 warp computes S[16, 32] in 32 cycles**
//       - Better yet: **4 warps split TILE_K = 64**? No, splitting head_dim or Q is even simpler!
//       - With `BQ = 16` per warp and **2 warps along Q** (BH=2? No, 2 rows of W=40) -> 32 queries?
//       - Actually **SINGLE WARP per (16 queries, head)** has 12,960 CTAs (360 CTAs/SM!) on RTX 5060 Ti!
//         Wait: on 36 SMs, 32 threads/CTA is only 16-32 warps/SM (max 32 CTAs/SM = 32 warps/SM = 50% occupancy),
//         which is STILL plenty, OR launch **4 warps per CTA (128 threads)**:
//         all 4 warps cooperatively load K[32, 128], V[32, 128] into SMEM (16 KB total -> 4+ CTAs/SM!),
//         and **each warp computes 16 queries** (using a 4-row or 2-row Q tile = 16x4=64 tokens per CTA,
//         wait: for `BT=2, BH=1, BW=32`, all 32 tokens in same `qy` row share the exact same key window!).
//         Wait: for `WW == W == 40`, a **single row `W=40` = 3 warps of 16 queries**!
//         So **3 warps (96 threads) or 4 warps (128 threads, 4th warp idle on Q=40 or handles 2 rows)**:
//         ALL 3 warps share **100% IDENTICAL** `top`, `left`, `K[32,128]`, `V[32,128]` in shared memory!
//         **THAT CUTS K/V GLOBAL BANDWIDTH AND TEMPORAL ROPE WORK BY 3x AND USES TENSOR CORE MMA!**
// -----------------------------------------------------------------------------
template <int HEAD_DIM, int TDIM>
__global__ void __launch_bounds__(128, 4) k_dit_self_attn_mma_bf16(
    const __nv_bfloat16* __restrict__ Q,    // [QT*H*W, HEADS, 128]
    const __nv_bfloat16* __restrict__ CK,   // [QT*H*W, HEADS, 128]
    const __nv_bfloat16* __restrict__ CV,   // [QT*H*W, HEADS, 128]
    const __nv_bfloat16* __restrict__ PK,   // [CAP*H*W, HEADS, 128]
    const __nv_bfloat16* __restrict__ PV,   // [CAP*H*W, HEADS, 128]
    const int32_t* __restrict__ slots,      // [CAP]
    const int32_t* __restrict__ ppos,       // [CAP]
    const int32_t* __restrict__ qpos,       // [QT]
    const float* __restrict__ tcos,         // [22, TDIM/2]
    const float* __restrict__ tsin,         // [22, TDIM/2]
    __nv_bfloat16* __restrict__ out,        // [QT*H*W, HEADS, 128]
    int H, int W, int QT, int CAP, int HEADS, int WH, int WW)
{
    constexpr int TILE_K = 32;
    const int row_id = blockIdx.y;
    const int head = blockIdx.z;
    const int qt = row_id / H;
    const int qy = row_id - qt * H;
    const int span = H * W;
    const int stride_tok = HEADS * HEAD_DIM;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..3 (for W=40, warps 0,1,2 handle qx 0..15, 16..31, 32..39)
    const int lane = tid & 31;
    const int t_row = lane >> 2;        // 0..7
    const int t_col = (lane & 3) << 1;  // 0, 2, 4, 6

    const int qx_warp_base = wid * 16;
    const bool warp_active = (qx_warp_base < W);
    const int top = min(max(qy - WH / 2, 0), H - WH);
    const int num_k = WH * WW;
    const float scale = rsqrtf((float)HEAD_DIM) * 1.4426950408889634f; // log2(e)/sqrt(128)

    __shared__ __align__(128) __nv_bfloat16 s_K[TILE_K][HEAD_DIM];
    __shared__ __align__(128) __nv_bfloat16 s_V[TILE_K][HEAD_DIM];
    __shared__ __align__(128) __nv_bfloat16 s_Q[4][16][HEAD_DIM]; // 16 KB (reused after preload!)
    __shared__ float s_c[TDIM / 2];
    __shared__ float s_s[TDIM / 2];

    // Preload temporal cos/sin for query qt
    if (tid < TDIM / 2) {
        int qp = qpos[qt];
        s_c[tid] = tcos[qp * (TDIM / 2) + tid];
        s_s[tid] = tsin[qp * (TDIM / 2) + tid];
    }
    __syncthreads();

    // Load Q[qt, qy, qx_warp_base + 0..15, head, 0..127] into s_Q with temporal RoPE
    if (warp_active) {
        for (int r = 0; r < 16; ++r) {
            int qx = qx_warp_base + r;
            if (qx < W) {
                int qi = qt * span + qy * W + qx;
                const __nv_bfloat16* qp = Q + (int64_t)qi * stride_tok + head * HEAD_DIM;
                // 32 lanes * 4 dims = 128
                int d4 = lane * 4;
                float v0 = __bfloat162float(qp[d4 + 0]);
                float v1 = __bfloat162float(qp[d4 + 1]);
                float v2 = __bfloat162float(qp[d4 + 2]);
                float v3 = __bfloat162float(qp[d4 + 3]);
                int p0 = d4 >> 1;
                if (p0 < TDIM / 2) {
                    float c = s_c[p0], s = s_s[p0];
                    float a0 = v0 * c - v1 * s, a1 = v0 * s + v1 * c;
                    v0 = a0; v1 = a1;
                }
                int p1 = p0 + 1;
                if (p1 < TDIM / 2) {
                    float c = s_c[p1], s = s_s[p1];
                    float a2 = v2 * c - v3 * s, a3 = v2 * s + v3 * c;
                    v2 = a2; v3 = a3;
                }
                s_Q[wid][r][d4 + 0] = __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(v0)) * scale);
                s_Q[wid][r][d4 + 1] = __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(v1)) * scale);
                s_Q[wid][r][d4 + 2] = __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(v2)) * scale);
                s_Q[wid][r][d4 + 3] = __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(v3)) * scale);
            } else {
                int d4 = lane * 4;
                *reinterpret_cast<uint2*>(&s_Q[wid][r][d4]) = make_uint2(0, 0);
            }
        }
    }
    __syncthreads();

    // Load Q fragments into registers once! (8 chunks of k=16 along HEAD_DIM=128)
    uint32_t q_frag[8][4];
    int lane_m16 = lane & 15;
    int lane_hi = (lane >> 4) & 1;
    if (warp_active) {
        #pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            attn_ldmatrix_x4(q_frag[kc], attn_smem_u32(&s_Q[wid][lane_m16][kc * 16 + lane_hi * 8]));
        }
    }

    // Output accumulators: 16 rows x 128 cols = 16 tiles of (16x8) -> 64 floats per thread!
    float acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    float m0 = -1e30f, m1 = -1e30f; // max for rows t_row and t_row + 8
    float l0 = 0.0f, l1 = 0.0f;

    int lane_n8 = lane & 7;
    int lane_nhi = (lane >> 3) & 1;

    for (int plane = 0; plane < CAP + QT; ++plane) {
        int slot, tpos;
        const __nv_bfloat16 *Kp, *Vp;
        if (plane < CAP) {
            slot = slots[plane];
            tpos = ppos[plane];
            Kp = PK; Vp = PV;
        } else {
            slot = plane - CAP;
            tpos = qpos[slot];
            Kp = CK; Vp = CV;
        }
        if (slot < 0) continue;

        if (tid < TDIM / 2) {
            s_c[tid] = tcos[tpos * (TDIM / 2) + tid];
            s_s[tid] = tsin[tpos * (TDIM / 2) + tid];
        }
        __syncthreads();

        int64_t plane_base = (int64_t)slot * span;
        for (int kbase = 0; kbase < num_k; kbase += TILE_K) {
            int kcount = min(TILE_K, num_k - kbase);
            // Cooperative load of K[TILE_K, 128] (with temporal RoPE) and V[TILE_K, 128]
            for (int e = tid; e < TILE_K * (HEAD_DIM / 4); e += 128) {
                int kk = e >> 5;           // 0..31
                int d4 = (e & 31) << 2;    // 0, 4, ..., 124
                if (kk < kcount) {
                    int kp = kbase + kk;
                    int ky = top + kp / WW;
                    int kx = kp % WW;
                    int64_t ki = (plane_base + ky * W + kx) * stride_tok + head * HEAD_DIM + d4;
                    float kr0 = __bfloat162float(Kp[ki + 0]);
                    float kr1 = __bfloat162float(Kp[ki + 1]);
                    float kr2 = __bfloat162float(Kp[ki + 2]);
                    float kr3 = __bfloat162float(Kp[ki + 3]);
                    int p0 = d4 >> 1;
                    if (p0 < TDIM / 2) {
                        float c = s_c[p0], s = s_s[p0];
                        float a0 = kr0 * c - kr1 * s, a1 = kr0 * s + kr1 * c;
                        kr0 = a0; kr1 = a1;
                    }
                    int p1 = p0 + 1;
                    if (p1 < TDIM / 2) {
                        float c = s_c[p1], s = s_s[p1];
                        float a2 = kr2 * c - kr3 * s, a3 = kr2 * s + kr3 * c;
                        kr2 = a2; kr3 = a3;
                    }
                    s_K[kk][d4 + 0] = __float2bfloat16_rn(kr0);
                    s_K[kk][d4 + 1] = __float2bfloat16_rn(kr1);
                    s_K[kk][d4 + 2] = __float2bfloat16_rn(kr2);
                    s_K[kk][d4 + 3] = __float2bfloat16_rn(kr3);
                    *reinterpret_cast<uint2*>(&s_V[kk][d4]) = *reinterpret_cast<const uint2*>(&Vp[ki]);
                } else {
                    *reinterpret_cast<uint2*>(&s_K[kk][d4]) = make_uint2(0, 0);
                    *reinterpret_cast<uint2*>(&s_V[kk][d4]) = make_uint2(0, 0);
                }
            }
            __syncthreads();

            if (warp_active) {
                // 1) Compute S[16, 32] = Q[16, 128] @ K[32, 128]^T using Tensor Cores!
                float s_acc[4][4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.0f;

                #pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        uint32_t k_frag[2];
                        attn_ldmatrix_x2(k_frag, attn_smem_u32(&s_K[nt * 8 + lane_n8][kc * 16 + lane_nhi * 8]));
                        attn_mma_m16n8k16_bf16(s_acc[nt], q_frag[kc], k_frag, s_acc[nt]);
                    }
                }

                // 2) Mask out-of-bounds keys (>= kcount) and find row max for r0=t_row, r1=t_row+8
                float rm0 = -1e30f, rm1 = -1e30f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int c0 = nt * 8 + t_col;
                    if (c0 >= kcount)     { s_acc[nt][0] = -1e30f; s_acc[nt][2] = -1e30f; }
                    if (c0 + 1 >= kcount) { s_acc[nt][1] = -1e30f; s_acc[nt][3] = -1e30f; }
                    rm0 = fmaxf(rm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                    rm1 = fmaxf(rm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
                }
                // Reduce max across 4 threads sharing the same row (lane_id % 4)
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));

                float mn0 = fmaxf(m0, rm0);
                float mn1 = fmaxf(m1, rm1);
                float a0 = exp2f(m0 - mn0);
                float a1 = exp2f(m1 - mn1);
                m0 = mn0; m1 = mn1;
                l0 *= a0; l1 *= a1;

                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    acc[j][0] *= a0; acc[j][1] *= a0;
                    acc[j][2] *= a1; acc[j][3] *= a1;
                }

                // 3) Compute P = exp2(S - m) and pack P[16, 32] into MMA A-operand regs directly!
                //    p_frag[0] = (r0, k=0..15), p_frag[1] = (r0, k=16..31)
                float rs0 = 0.0f, rs1 = 0.0f;
                uint32_t p_frag[2][4];
                #pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    int n0 = kt * 2;
                    int n1 = kt * 2 + 1;
                    float e00 = exp2f(s_acc[n0][0] - mn0);
                    float e01 = exp2f(s_acc[n0][1] - mn0);
                    float e02 = exp2f(s_acc[n0][2] - mn1);
                    float e03 = exp2f(s_acc[n0][3] - mn1);
                    float e10 = exp2f(s_acc[n1][0] - mn0);
                    float e11 = exp2f(s_acc[n1][1] - mn0);
                    float e12 = exp2f(s_acc[n1][2] - mn1);
                    float e13 = exp2f(s_acc[n1][3] - mn1);
                    rs0 += e00 + e01 + e10 + e11;
                    rs1 += e02 + e03 + e12 + e13;
                    // Exact m16n8k16 A operand layout matches m16n8k16 D operand layout!
                    p_frag[kt][0] = pack_bf16x2(e00, e01);
                    p_frag[kt][1] = pack_bf16x2(e02, e03);
                    p_frag[kt][2] = pack_bf16x2(e10, e11);
                    p_frag[kt][3] = pack_bf16x2(e12, e13);
                }
                rs0 += __shfl_xor_sync(0xffffffff, rs0, 1);
                rs0 += __shfl_xor_sync(0xffffffff, rs0, 2);
                rs1 += __shfl_xor_sync(0xffffffff, rs1, 1);
                rs1 += __shfl_xor_sync(0xffffffff, rs1, 2);
                l0 += rs0; l1 += rs1;

                // 4) O[16, 128] += P[16, 32] @ V[32, 128] using Tensor Cores!
                //    B operand needs V^T [8x16] per tile -> ldmatrix.x2.trans!
                #pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    int v_row = kt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        uint32_t v_frag[2];
                        attn_ldmatrix_x2_trans(v_frag, attn_smem_u32(&s_V[v_row][dt * 8]));
                        attn_mma_m16n8k16_bf16(acc[dt], p_frag[kt], v_frag, acc[dt]);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (warp_active) {
        float inv_l0 = 1.0f / fmaxf(l0, 1e-20f);
        float inv_l1 = 1.0f / fmaxf(l1, 1e-20f);
        int qx0 = qx_warp_base + t_row;
        int qx1 = qx0 + 8;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d0 = dt * 8 + t_col;
            if (qx0 < W) {
                int qi = qt * span + qy * W + qx0;
                *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)qi * stride_tok + head * HEAD_DIM + d0) =
                    __floats2bfloat162_rn(acc[dt][0] * inv_l0, acc[dt][1] * inv_l0);
            }
            if (qx1 < W) {
                int qi = qt * span + qy * W + qx1;
                *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)qi * stride_tok + head * HEAD_DIM + d0) =
                    __floats2bfloat162_rn(acc[dt][2] * inv_l1, acc[dt][3] * inv_l1);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// DiT Cross-Attention — Tensor Core FlashAttention!
//   4 warps/CTA = 64 query tokens sharing K[32,128], V[32,128] in SMEM!
//   Grid: (cdiv(M, 64), HEADS)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4) k_dit_cross_attn_mma_bf16(
    const __nv_bfloat16* __restrict__ Q,    // [M, HEADS, 128]
    const __nv_bfloat16* __restrict__ CK,   // [512, HEADS, 128]
    const __nv_bfloat16* __restrict__ CV,   // [512, HEADS, 128]
    __nv_bfloat16* __restrict__ out,        // [M, HEADS, 128]
    int M, int KLEN, int HEADS)
{
    constexpr int HEAD_DIM = 128;
    constexpr int TILE_K = 32;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int t_row = lane >> 2;
    const int t_col = (lane & 3) << 1;
    const int lane_m16 = lane & 15;
    const int lane_hi = (lane >> 4) & 1;
    const int lane_n8 = lane & 7;
    const int lane_nhi = (lane >> 3) & 1;

    const int q_base = blockIdx.x * 64 + wid * 16;
    const int head = blockIdx.y;
    const int stride_tok = HEADS * HEAD_DIM;
    const float scale = rsqrtf((float)HEAD_DIM) * 1.4426950408889634f;

    __shared__ __align__(128) __nv_bfloat16 s_K[TILE_K][HEAD_DIM];
    __shared__ __align__(128) __nv_bfloat16 s_V[TILE_K][HEAD_DIM];
    __shared__ __align__(128) __nv_bfloat16 s_Q[4][16][HEAD_DIM];

    for (int r = 0; r < 16; ++r) {
        int qi = q_base + r;
        int d4 = lane * 4;
        if (qi < M) {
            const __nv_bfloat16* qp = Q + (int64_t)qi * stride_tok + head * HEAD_DIM + d4;
            s_Q[wid][r][d4 + 0] = __float2bfloat16_rn(__bfloat162float(qp[0]) * scale);
            s_Q[wid][r][d4 + 1] = __float2bfloat16_rn(__bfloat162float(qp[1]) * scale);
            s_Q[wid][r][d4 + 2] = __float2bfloat16_rn(__bfloat162float(qp[2]) * scale);
            s_Q[wid][r][d4 + 3] = __float2bfloat16_rn(__bfloat162float(qp[3]) * scale);
        } else {
            *reinterpret_cast<uint2*>(&s_Q[wid][r][d4]) = make_uint2(0, 0);
        }
    }
    __syncthreads();

    uint32_t q_frag[8][4];
    #pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
        attn_ldmatrix_x4(q_frag[kc], attn_smem_u32(&s_Q[wid][lane_m16][kc * 16 + lane_hi * 8]));
    }

    float acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    for (int kbase = 0; kbase < KLEN; kbase += TILE_K) {
        int kcount = min(TILE_K, KLEN - kbase);
        for (int e = tid; e < TILE_K * (HEAD_DIM / 4); e += 128) {
            int kk = e >> 5, d4 = (e & 31) << 2;
            if (kk < kcount) {
                int64_t ki = (int64_t)(kbase + kk) * stride_tok + head * HEAD_DIM + d4;
                *reinterpret_cast<uint2*>(&s_K[kk][d4]) = *reinterpret_cast<const uint2*>(&CK[ki]);
                *reinterpret_cast<uint2*>(&s_V[kk][d4]) = *reinterpret_cast<const uint2*>(&CV[ki]);
            } else {
                *reinterpret_cast<uint2*>(&s_K[kk][d4]) = make_uint2(0, 0);
                *reinterpret_cast<uint2*>(&s_V[kk][d4]) = make_uint2(0, 0);
            }
        }
        __syncthreads();

        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.0f;
        #pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t k_frag[2];
                attn_ldmatrix_x2(k_frag, attn_smem_u32(&s_K[nt * 8 + lane_n8][kc * 16 + lane_nhi * 8]));
                attn_mma_m16n8k16_bf16(s_acc[nt], q_frag[kc], k_frag, s_acc[nt]);
            }
        }
        float rm0 = -1e30f, rm1 = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0 = nt * 8 + t_col;
            if (c0 >= kcount)     { s_acc[nt][0] = -1e30f; s_acc[nt][2] = -1e30f; }
            if (c0 + 1 >= kcount) { s_acc[nt][1] = -1e30f; s_acc[nt][3] = -1e30f; }
            rm0 = fmaxf(rm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            rm1 = fmaxf(rm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));
        float mn0 = fmaxf(m0, rm0), mn1 = fmaxf(m1, rm1);
        float a0 = exp2f(m0 - mn0), a1 = exp2f(m1 - mn1);
        m0 = mn0; m1 = mn1;
        l0 *= a0; l1 *= a1;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            acc[j][0] *= a0; acc[j][1] *= a0;
            acc[j][2] *= a1; acc[j][3] *= a1;
        }
        float rs0 = 0.0f, rs1 = 0.0f;
        uint32_t p_frag[2][4];
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            int n0 = kt * 2, n1 = kt * 2 + 1;
            float e00 = exp2f(s_acc[n0][0] - mn0), e01 = exp2f(s_acc[n0][1] - mn0);
            float e02 = exp2f(s_acc[n0][2] - mn1), e03 = exp2f(s_acc[n0][3] - mn1);
            float e10 = exp2f(s_acc[n1][0] - mn0), e11 = exp2f(s_acc[n1][1] - mn0);
            float e12 = exp2f(s_acc[n1][2] - mn1), e13 = exp2f(s_acc[n1][3] - mn1);
            rs0 += e00 + e01 + e10 + e11;
            rs1 += e02 + e03 + e12 + e13;
            p_frag[kt][0] = pack_bf16x2(e00, e01);
            p_frag[kt][1] = pack_bf16x2(e02, e03);
            p_frag[kt][2] = pack_bf16x2(e10, e11);
            p_frag[kt][3] = pack_bf16x2(e12, e13);
        }
        rs0 += __shfl_xor_sync(0xffffffff, rs0, 1);
        rs0 += __shfl_xor_sync(0xffffffff, rs0, 2);
        rs1 += __shfl_xor_sync(0xffffffff, rs1, 1);
        rs1 += __shfl_xor_sync(0xffffffff, rs1, 2);
        l0 += rs0; l1 += rs1;
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            int v_row = kt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t v_frag[2];
                attn_ldmatrix_x2_trans(v_frag, attn_smem_u32(&s_V[v_row][dt * 8]));
                attn_mma_m16n8k16_bf16(acc[dt], p_frag[kt], v_frag, acc[dt]);
            }
        }
        __syncthreads();
    }

    float inv_l0 = 1.0f / fmaxf(l0, 1e-20f);
    float inv_l1 = 1.0f / fmaxf(l1, 1e-20f);
    int qi0 = q_base + t_row;
    int qi1 = qi0 + 8;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        int d0 = dt * 8 + t_col;
        if (qi0 < M) {
            *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)qi0 * stride_tok + head * HEAD_DIM + d0) =
                __floats2bfloat162_rn(acc[dt][0] * inv_l0, acc[dt][1] * inv_l0);
        }
        if (qi1 < M) {
            *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)qi1 * stride_tok + head * HEAD_DIM + d0) =
                __floats2bfloat162_rn(acc[dt][2] * inv_l1, acc[dt][3] * inv_l1);
        }
    }
}

// -----------------------------------------------------------------------------
// Fast FlashDecoder Local Attention: precomputed 3D RoPE in SMEM (ZERO powf/cosf/sinf in loop!)
// -----------------------------------------------------------------------------
__global__ void k_flash_local_attn_fast_bf16(
    const __nv_bfloat16* __restrict__ Q,    // [QF*H*W, 8, 64]
    const __nv_bfloat16* __restrict__ K,    // [NF*H*W, 2, 64]
    const __nv_bfloat16* __restrict__ V,    // [NF*H*W, 2, 64]
    __nv_bfloat16* __restrict__ out,        // [QF*H*W, 8, 64]
    int H, int W, int QF, int NF, int WH, int WW)
{
    constexpr int HEAD_DIM = 64;
    constexpr int NUM_Q_HEADS = 8;
    constexpr int NUM_KV_HEADS = 2;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;  // 1 pair per lane!
    const int qx = blockIdx.x * 4 + wid;
    const int row_id = blockIdx.y;
    const int qh = blockIdx.z;
    const int kvh = qh / (NUM_Q_HEADS / NUM_KV_HEADS);
    const int qt_local = row_id / H;
    const int qy = row_id - qt_local * H;

    // Precompute 1D inv_freq ONCE per lane (only 1 thread does 1 powf total!)
    float invf = (lane < 8)  ? powf(10000.0f, -(float)(2 * lane) / 16.0f) :
                 (lane < 20) ? powf(10000.0f, -(float)(2 * (lane - 8)) / 24.0f) :
                               powf(10000.0f, -(float)(2 * (lane - 20)) / 24.0f);

    // Precompute cos/sin for all possible coords this lane will ever touch
    // t in [0..7], h in [y_lo..y_hi), w in [x_lo..x_hi)
    __shared__ float s_tc[8][8], s_ts[8][8];
    __shared__ float s_hc[60][12], s_hs[60][12];
    __shared__ float s_wc[80][12], s_ws[80][12];
    if (wid == 0) {
        if (lane < 8) {
            for (int t = 0; t < NF; ++t) { float a = t * invf; s_tc[t][lane] = cosf(a); s_ts[t][lane] = sinf(a); }
        } else if (lane < 20) {
            int p = lane - 8;
            for (int h = 0; h < H; ++h) { float a = h * invf; s_hc[h][p] = cosf(a); s_hs[h][p] = sinf(a); }
        } else {
            int p = lane - 20;
            for (int w = 0; w < W; ++w) { float a = w * invf; s_wc[w][p] = cosf(a); s_ws[w][p] = sinf(a); }
        }
    }
    __syncthreads();
    if (qx >= W) return;

    const int span = H * W;
    const int qt_abs = (NF - QF) + qt_local;
    const float scale = rsqrtf((float)HEAD_DIM) * 1.4426950408889634f;
    const int qi = qt_local * span + qy * W + qx;
    const __nv_bfloat16* qp = Q + (int64_t)qi * (NUM_Q_HEADS * HEAD_DIM) + qh * HEAD_DIM + lane * 2;
    float q0 = __bfloat162float(qp[0]);
    float q1 = __bfloat162float(qp[1]);
    {
        float qc = (lane < 8) ? s_tc[qt_abs][lane] : (lane < 20) ? s_hc[qy][lane - 8] : s_wc[qx][lane - 20];
        float qs = (lane < 8) ? s_ts[qt_abs][lane] : (lane < 20) ? s_hs[qy][lane - 8] : s_ws[qx][lane - 20];
        float r0 = q0 * qc - q1 * qs, r1 = q0 * qs + q1 * qc;
        q0 = __bfloat162float(__float2bfloat16_rn(r0)) * scale;
        q1 = __bfloat162float(__float2bfloat16_rn(r1)) * scale;
    }

    int y_lo = max(0, qy - WH / 2), y_hi = min(H, qy + WH / 2);
    int x_lo = max(0, qx - WW / 2), x_hi = min(W, qx + WW / 2);

    float m_i = -1e30f, l_i = 0.0f, o0 = 0.0f, o1 = 0.0f;
    for (int kt = 0; kt < NF; ++kt) {
        int64_t kt_base = (int64_t)kt * span;
        float kc_t = (lane < 8) ? s_tc[kt][lane] : 0.0f;
        float ks_t = (lane < 8) ? s_ts[kt][lane] : 0.0f;
        for (int ky = y_lo; ky < y_hi; ++ky) {
            float kc_h = (lane >= 8 && lane < 20) ? s_hc[ky][lane - 8] : 0.0f;
            float ks_h = (lane >= 8 && lane < 20) ? s_hs[ky][lane - 8] : 0.0f;
            for (int kx = x_lo; kx < x_hi; ++kx) {
                int64_t ki = (kt_base + ky * W + kx) * (NUM_KV_HEADS * HEAD_DIM) + kvh * HEAD_DIM + lane * 2;
                float k0 = __bfloat162float(K[ki + 0]);
                float k1 = __bfloat162float(K[ki + 1]);
                float kc = (lane < 8) ? kc_t : (lane < 20) ? kc_h : s_wc[kx][lane - 20];
                float ks = (lane < 8) ? ks_t : (lane < 20) ? ks_h : s_ws[kx][lane - 20];
                float rk0 = k0 * kc - k1 * ks;
                float rk1 = k0 * ks + k1 * kc;
                float dot = q0 * __bfloat162float(__float2bfloat16_rn(rk0))
                          + q1 * __bfloat162float(__float2bfloat16_rn(rk1));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
                float m_new = fmaxf(m_i, dot);
                float alpha = exp2f(m_i - m_new);
                float p = exp2f(dot - m_new);
                l_i = l_i * alpha + p;
                o0 = o0 * alpha + p * __bfloat162float(V[ki + 0]);
                o1 = o1 * alpha + p * __bfloat162float(V[ki + 1]);
                m_i = m_new;
            }
        }
    }
    float inv_l = 1.0f / fmaxf(l_i, 1e-20f);
    __nv_bfloat16* op = out + (int64_t)qi * (NUM_Q_HEADS * HEAD_DIM) + qh * HEAD_DIM + lane * 2;
    op[0] = __float2bfloat16_rn(o0 * inv_l);
    op[1] = __float2bfloat16_rn(o1 * inv_l);
}

// -----------------------------------------------------------------------------
// ULTRA-FAST FlashDecoder GQA 8/2 Tensor Core FlashAttention (sm_120)
//   4 warps/CTA = 4 Q heads sharing 1 KV head (EXACT GQA 8/2 mapping!)
//   16 spatial queries per warp: qy fixed, qx = x0 + 0..15
//   4x less KV bandwidth + 4x less 3D RoPE + 100% mma.sync.m16n8k16!
//   Grid: (cdiv(W, 16), H * QF, 2)  [2 = NUM_KV_HEADS]
//   Block: 128 threads (4 warps)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4) k_flash_local_attn_mma_bf16(
    const __nv_bfloat16* __restrict__ Q,    // [QF*H*W, 8, 64]
    const __nv_bfloat16* __restrict__ K,    // [NF*H*W, 2, 64]
    const __nv_bfloat16* __restrict__ V,    // [NF*H*W, 2, 64]
    __nv_bfloat16* __restrict__ out,        // [QF*H*W, 8, 64]
    int H, int W, int QF, int NF, int WH, int WW)
{
    constexpr int HEAD_DIM = 64;
    constexpr int TILE_K = 32;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..3 -> Q head offset within KV group!
    const int lane = tid & 31;
    const int t_row = lane >> 2;        // 0..7
    const int t_col = (lane & 3) << 1;  // 0, 2, 4, 6
    const int lane_m16 = lane & 15;
    const int lane_hi = (lane >> 4) & 1;
    const int lane_n8 = lane & 7;
    const int lane_nhi = (lane >> 3) & 1;

    const int x0 = blockIdx.x * 16;
    const int row_id = blockIdx.y;
    const int kvh = blockIdx.z;       // 0 or 1
    const int qh = kvh * 4 + wid;     // 0..7
    const int qt_local = row_id / H;
    const int qy = row_id - qt_local * H;
    const int qt_abs = (NF - QF) + qt_local;
    const int span = H * W;
    const float scale = rsqrtf((float)HEAD_DIM) * 1.4426950408889634f;

    // Shared memory: 8 KB Q + 4 KB K + 4 KB V = 16 KB
    __shared__ __align__(128) __nv_bfloat16 s_Q[4][16][HEAD_DIM];
    __shared__ __align__(128) __nv_bfloat16 s_K[TILE_K][HEAD_DIM];
    __shared__ __align__(128) __nv_bfloat16 s_V[TILE_K][HEAD_DIM];
    __shared__ int s_kx[TILE_K];

    // Precompute inv_freq for lane's pair (lane 0..31 = pair 0..31)
    float invf = (lane < 8)  ? powf(10000.0f, -(float)(2 * lane) / 16.0f) :
                 (lane < 20) ? powf(10000.0f, -(float)(2 * (lane - 8)) / 24.0f) :
                               powf(10000.0f, -(float)(2 * (lane - 20)) / 24.0f);

    // Load Q[16, 64] for this warp's Q head and apply 3D RoPE
    for (int r = 0; r < 16; ++r) {
        int qx = x0 + r;
        if (qx < W) {
            int qi = qt_local * span + qy * W + qx;
            const __nv_bfloat16* qp = Q + (int64_t)qi * (8 * HEAD_DIM) + qh * HEAD_DIM + lane * 2;
            float v0 = __bfloat162float(qp[0]);
            float v1 = __bfloat162float(qp[1]);
            int coord = (lane < 8) ? qt_abs : (lane < 20) ? qy : qx;
            float ang = (float)coord * invf;
            float c, s; __sincosf(ang, &s, &c);
            float r0 = v0 * c - v1 * s, r1 = v0 * s + v1 * c;
            s_Q[wid][r][lane * 2 + 0] = __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(r0)) * scale);
            s_Q[wid][r][lane * 2 + 1] = __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(r1)) * scale);
        } else {
            s_Q[wid][r][lane * 2 + 0] = __float2bfloat16_rn(0.0f);
            s_Q[wid][r][lane * 2 + 1] = __float2bfloat16_rn(0.0f);
        }
    }
    __syncthreads();

    uint32_t q_frag[4][4];
    #pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
        attn_ldmatrix_x4(q_frag[kc], attn_smem_u32(&s_Q[wid][lane_m16][kc * 16 + lane_hi * 8]));
    }

    // Output accumulators: 16 x 64 = 8 tiles of (16x8)
    float acc[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    const int y_lo = max(0, qy - WH / 2);
    const int y_hi = min(H, qy + WH / 2);
    const int x_lo = max(0, x0 - WW / 2);
    const int x_hi = min(W, x0 + 15 + WW / 2);
    const int x_span = x_hi - x_lo;  // <= 39

    const int qx_r0 = x0 + t_row;
    const int qx_r1 = qx_r0 + 8;

    // Loop over (kt, ky) and stream x_lo..x_hi in TILE_K=32 chunks (max 2 chunks per row!)
    for (int kt = 0; kt < NF; ++kt) {
        int64_t kt_base = (int64_t)kt * span;
        float ct_t, st_t;
        __sincosf((float)kt * invf, &st_t, &ct_t);
        for (int ky = y_lo; ky < y_hi; ++ky) {
            float ch_h, sh_h;
            __sincosf((float)ky * invf, &sh_h, &ch_h);
            float kc_th = (lane < 8) ? ct_t : ch_h;
            float ks_th = (lane < 8) ? st_t : sh_h;

            for (int xb = 0; xb < x_span; xb += TILE_K) {
                int kcount = min(TILE_K, x_span - xb);
                // Cooperative load: 4 warps x 32 lanes. Each warp loads 8 keys (1 pair per lane -> 32 pairs = 64 dims!)
                for (int kk = wid; kk < TILE_K; kk += 4) {
                    if (kk < kcount) {
                        int kx = x_lo + xb + kk;
                        if (lane == 0) s_kx[kk] = kx;
                        int64_t ki = (kt_base + ky * W + kx) * (2 * HEAD_DIM) + kvh * HEAD_DIM + lane * 2;
                        float k0 = __bfloat162float(K[ki + 0]);
                        float k1 = __bfloat162float(K[ki + 1]);
                        float kc, ks;
                        if (lane < 20) { kc = kc_th; ks = ks_th; }
                        else { __sincosf((float)kx * invf, &ks, &kc); }
                        s_K[kk][lane * 2 + 0] = __float2bfloat16_rn(k0 * kc - k1 * ks);
                        s_K[kk][lane * 2 + 1] = __float2bfloat16_rn(k0 * ks + k1 * kc);
                        s_V[kk][lane * 2 + 0] = V[ki + 0];
                        s_V[kk][lane * 2 + 1] = V[ki + 1];
                    } else {
                        if (lane == 0) s_kx[kk] = -10000;
                        s_K[kk][lane * 2 + 0] = __float2bfloat16_rn(0.0f);
                        s_K[kk][lane * 2 + 1] = __float2bfloat16_rn(0.0f);
                        s_V[kk][lane * 2 + 0] = __float2bfloat16_rn(0.0f);
                        s_V[kk][lane * 2 + 1] = __float2bfloat16_rn(0.0f);
                    }
                }
                __syncthreads();

                // S[16, 32] = Q[16, 64] @ K[32, 64]^T (16 MMA ops!)
                float s_acc[4][4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.0f;
                #pragma unroll
                for (int kc = 0; kc < 4; ++kc) {
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        uint32_t k_frag[2];
                        attn_ldmatrix_x2(k_frag, attn_smem_u32(&s_K[nt * 8 + lane_n8][kc * 16 + lane_nhi * 8]));
                        attn_mma_m16n8k16_bf16(s_acc[nt], q_frag[kc], k_frag, s_acc[nt]);
                    }
                }

                // Exact unclamped horizontal window mask: dx in [-WW/2, WW/2)
                float rm0 = -1e30f, rm1 = -1e30f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int c0 = nt * 8 + t_col;
                    int kx0 = (c0 < kcount) ? s_kx[c0] : -10000;
                    int kx1 = (c0 + 1 < kcount) ? s_kx[c0 + 1] : -10000;
                    int d00 = kx0 - qx_r0, d01 = kx1 - qx_r0;
                    int d10 = kx0 - qx_r1, d11 = kx1 - qx_r1;
                    if (!(c0 < kcount     && d00 >= -WW / 2 && d00 < WW / 2)) s_acc[nt][0] = -1e30f;
                    if (!(c0 + 1 < kcount && d01 >= -WW / 2 && d01 < WW / 2)) s_acc[nt][1] = -1e30f;
                    if (!(c0 < kcount     && d10 >= -WW / 2 && d10 < WW / 2)) s_acc[nt][2] = -1e30f;
                    if (!(c0 + 1 < kcount && d11 >= -WW / 2 && d11 < WW / 2)) s_acc[nt][3] = -1e30f;
                    rm0 = fmaxf(rm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                    rm1 = fmaxf(rm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
                }
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));

                float mn0 = fmaxf(m0, rm0), mn1 = fmaxf(m1, rm1);
                float a0 = exp2f(m0 - mn0), a1 = exp2f(m1 - mn1);
                m0 = mn0; m1 = mn1;
                l0 *= a0; l1 *= a1;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[j][0] *= a0; acc[j][1] *= a0;
                    acc[j][2] *= a1; acc[j][3] *= a1;
                }
                float rs0 = 0.0f, rs1 = 0.0f;
                uint32_t p_frag[2][4];
                #pragma unroll
                for (int kt_p = 0; kt_p < 2; ++kt_p) {
                    int n0 = kt_p * 2, n1 = kt_p * 2 + 1;
                    float e00 = exp2f(s_acc[n0][0] - mn0), e01 = exp2f(s_acc[n0][1] - mn0);
                    float e02 = exp2f(s_acc[n0][2] - mn1), e03 = exp2f(s_acc[n0][3] - mn1);
                    float e10 = exp2f(s_acc[n1][0] - mn0), e11 = exp2f(s_acc[n1][1] - mn0);
                    float e12 = exp2f(s_acc[n1][2] - mn1), e13 = exp2f(s_acc[n1][3] - mn1);
                    rs0 += e00 + e01 + e10 + e11;
                    rs1 += e02 + e03 + e12 + e13;
                    p_frag[kt_p][0] = pack_bf16x2(e00, e01);
                    p_frag[kt_p][1] = pack_bf16x2(e02, e03);
                    p_frag[kt_p][2] = pack_bf16x2(e10, e11);
                    p_frag[kt_p][3] = pack_bf16x2(e12, e13);
                }
                rs0 += __shfl_xor_sync(0xffffffff, rs0, 1);
                rs0 += __shfl_xor_sync(0xffffffff, rs0, 2);
                rs1 += __shfl_xor_sync(0xffffffff, rs1, 1);
                rs1 += __shfl_xor_sync(0xffffffff, rs1, 2);
                l0 += rs0; l1 += rs1;

                // O[16, 64] += P[16, 32] @ V[32, 64] (16 MMA ops!)
                #pragma unroll
                for (int kt_p = 0; kt_p < 2; ++kt_p) {
                    int v_row = kt_p * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                    #pragma unroll
                    for (int dt = 0; dt < 8; ++dt) {
                        uint32_t v_frag[2];
                        attn_ldmatrix_x2_trans(v_frag, attn_smem_u32(&s_V[v_row][dt * 8]));
                        attn_mma_m16n8k16_bf16(acc[dt], p_frag[kt_p], v_frag, acc[dt]);
                    }
                }
                __syncthreads();
            }
        }
    }

    float inv_l0 = 1.0f / fmaxf(l0, 1e-20f);
    float inv_l1 = 1.0f / fmaxf(l1, 1e-20f);
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        int d0 = dt * 8 + t_col;
        if (qx_r0 < W) {
            int qi = qt_local * span + qy * W + qx_r0;
            *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)qi * (8 * HEAD_DIM) + qh * HEAD_DIM + d0) =
                __floats2bfloat162_rn(acc[dt][0] * inv_l0, acc[dt][1] * inv_l0);
        }
        if (qx_r1 < W) {
            int qi = qt_local * span + qy * W + qx_r1;
            *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)qi * (8 * HEAD_DIM) + qh * HEAD_DIM + d0) =
                __floats2bfloat162_rn(acc[dt][2] * inv_l1, acc[dt][3] * inv_l1);
        }
    }
}

// -----------------------------------------------------------------------------
// 2-ROW K/V-SHARING DiT Self-Attention Tensor Core FlashAttention (sm_120)
//   6 warps (192 threads): warps 0..2 -> qy0, warps 3..5 -> qy0+1 (0 dead warps!)
//   21/22 (95%) of K/V rows shared -> ~2x less K/V BW & temporal RoPE!
//   Reuses s_K/s_V for Q staging -> ONLY 16 KB SMEM (down from 32 KB!)
//   Grid: (1, (H+1)/2 * QT, HEADS)
// -----------------------------------------------------------------------------
template <int HEAD_DIM, int TDIM>
__global__ void __launch_bounds__(192, 4) k_dit_self_attn_2row_mma_bf16(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ CK,
    const __nv_bfloat16* __restrict__ CV,
    const __nv_bfloat16* __restrict__ PK,
    const __nv_bfloat16* __restrict__ PV,
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ ppos,
    const int32_t* __restrict__ qpos,
    const float* __restrict__ tcos,
    const float* __restrict__ tsin,
    __nv_bfloat16* __restrict__ out,
    int H, int W, int QT, int CAP, int HEADS, int WH, int WW)
{
    constexpr int TILE_K = 32;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;           // 0..5
    const int lane = tid & 31;
    const int r_grp = (wid >= 3) ? 1 : 0;
    const int wx = wid - r_grp * 3;     // 0..2
    const int pair_id = blockIdx.y;
    const int head = blockIdx.z;
    const int half_H = (H + 1) >> 1;
    const int qt = pair_id / half_H;
    const int qy0 = (pair_id - qt * half_H) * 2;
    const int qy = qy0 + r_grp;
    const int span = H * W;
    const int stride_tok = HEADS * HEAD_DIM;
    const int qx_warp_base = wx * 16;

    const int top0 = min(max(qy0 - WH / 2, 0), H - WH);
    const int top1 = min(max(qy0 + 1 - WH / 2, 0), H - WH);
    const int my_top = r_grp ? top1 : top0;
    const int ky_start = top0;
    const int ky_end = top1 + WH;
    const int num_k = (ky_end - ky_start) * WW;
    const float scale = rsqrtf((float)HEAD_DIM) * 1.4426950408889634f;

    const int t_row = lane >> 2;
    const int t_col = (lane & 3) << 1;
    const int lane_m16 = lane & 15;
    const int lane_hi = (lane >> 4) & 1;
    const int lane_n8 = lane & 7;
    const int lane_nhi = (lane >> 3) & 1;

    __shared__ __align__(128) __nv_bfloat16 s_K[TILE_K][HEAD_DIM]; // 8 KB
    __shared__ __align__(128) __nv_bfloat16 s_V[TILE_K][HEAD_DIM]; // 8 KB
    __shared__ float s_c[TDIM / 2];
    __shared__ float s_s[TDIM / 2];

    if (tid < TDIM / 2) {
        int qp = qpos[qt];
        s_c[tid] = tcos[qp * (TDIM / 2) + tid];
        s_s[tid] = tsin[qp * (TDIM / 2) + tid];
    }
    __syncthreads();

    uint32_t q_frag[8][4];
    for (int phase = 0; phase < 2; ++phase) {
        if (r_grp == phase) {
            __nv_bfloat16* s_dst = (wx < 2) ? &s_K[wx * 16][0] : &s_V[0][0];
            for (int r = 0; r < 16; ++r) {
                int qx = qx_warp_base + r;
                int d4 = lane * 4;
                if (qx < W && qy < H) {
                    int qi = qt * span + qy * W + qx;
                    const __nv_bfloat16* qp = Q + (int64_t)qi * stride_tok + head * HEAD_DIM + d4;
                    float v0 = __bfloat162float(qp[0]), v1 = __bfloat162float(qp[1]);
                    float v2 = __bfloat162float(qp[2]), v3 = __bfloat162float(qp[3]);
                    int p0 = d4 >> 1;
                    if (p0 < TDIM / 2) { float c = s_c[p0], s = s_s[p0]; float a = v0*c - v1*s; v1 = v0*s + v1*c; v0 = a; }
                    if (p0 + 1 < TDIM / 2) { float c = s_c[p0+1], s = s_s[p0+1]; float a = v2*c - v3*s; v3 = v2*s + v3*c; v2 = a; }
                    s_dst[r * HEAD_DIM + d4 + 0] = __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(v0)) * scale);
                    s_dst[r * HEAD_DIM + d4 + 1] = __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(v1)) * scale);
                    s_dst[r * HEAD_DIM + d4 + 2] = __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(v2)) * scale);
                    s_dst[r * HEAD_DIM + d4 + 3] = __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(v3)) * scale);
                } else {
                    *reinterpret_cast<uint2*>(&s_dst[r * HEAD_DIM + d4]) = make_uint2(0, 0);
                }
            }
            __syncwarp();
            #pragma unroll
            for (int kc = 0; kc < 8; ++kc) {
                attn_ldmatrix_x4(q_frag[kc], attn_smem_u32(&s_dst[lane_m16 * HEAD_DIM + kc * 16 + lane_hi * 8]));
            }
        }
        __syncthreads();
    }

    float acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    for (int plane = 0; plane < CAP + QT; ++plane) {
        int slot, tpos;
        const __nv_bfloat16 *Kp, *Vp;
        if (plane < CAP) { slot = slots[plane]; tpos = ppos[plane]; Kp = PK; Vp = PV; }
        else { slot = plane - CAP; tpos = qpos[slot]; Kp = CK; Vp = CV; }
        if (slot < 0) continue;

        if (tid < TDIM / 2) { s_c[tid] = tcos[tpos * (TDIM / 2) + tid]; s_s[tid] = tsin[tpos * (TDIM / 2) + tid]; }
        __syncthreads();

        int64_t plane_base = (int64_t)slot * span;
        for (int kbase = 0; kbase < num_k; kbase += TILE_K) {
            int kcount = min(TILE_K, num_k - kbase);
            for (int e = tid; e < TILE_K * (HEAD_DIM / 4); e += 192) {
                int kk = e >> 5;
                int d4 = (e & 31) << 2;
                if (kk < kcount) {
                    int kp = kbase + kk;
                    int ky_rel = kp / WW;
                    int kx = kp - ky_rel * WW;
                    int ky = ky_start + ky_rel;
                    int64_t ki = (plane_base + ky * W + kx) * stride_tok + head * HEAD_DIM + d4;
                    float kr0 = __bfloat162float(Kp[ki + 0]), kr1 = __bfloat162float(Kp[ki + 1]);
                    float kr2 = __bfloat162float(Kp[ki + 2]), kr3 = __bfloat162float(Kp[ki + 3]);
                    int p0 = d4 >> 1;
                    if (p0 < TDIM / 2) { float c = s_c[p0], s = s_s[p0]; float a = kr0*c - kr1*s; kr1 = kr0*s + kr1*c; kr0 = a; }
                    if (p0 + 1 < TDIM / 2) { float c = s_c[p0+1], s = s_s[p0+1]; float a = kr2*c - kr3*s; kr3 = kr2*s + kr3*c; kr2 = a; }
                    s_K[kk][d4 + 0] = __float2bfloat16_rn(kr0);
                    s_K[kk][d4 + 1] = __float2bfloat16_rn(kr1);
                    s_K[kk][d4 + 2] = __float2bfloat16_rn(kr2);
                    s_K[kk][d4 + 3] = __float2bfloat16_rn(kr3);
                    *reinterpret_cast<uint2*>(&s_V[kk][d4]) = *reinterpret_cast<const uint2*>(&Vp[ki]);
                } else {
                    *reinterpret_cast<uint2*>(&s_K[kk][d4]) = make_uint2(0, 0);
                    *reinterpret_cast<uint2*>(&s_V[kk][d4]) = make_uint2(0, 0);
                }
            }
            __syncthreads();

            int ky_lo = ky_start + kbase / WW;
            int ky_hi = ky_start + (kbase + kcount - 1) / WW;
            if (ky_hi >= my_top && ky_lo < my_top + WH) {
                float s_acc[4][4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.0f;
                #pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        uint32_t k_frag[2];
                        attn_ldmatrix_x2(k_frag, attn_smem_u32(&s_K[nt * 8 + lane_n8][kc * 16 + lane_nhi * 8]));
                        attn_mma_m16n8k16_bf16(s_acc[nt], q_frag[kc], k_frag, s_acc[nt]);
                    }
                }

                float rm0 = -1e30f, rm1 = -1e30f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int c0 = nt * 8 + t_col;
                    int lky0 = ky_start + (kbase + c0) / WW;
                    int lky1 = ky_start + (kbase + c0 + 1) / WW;
                    bool ok0 = (c0 < kcount) && (lky0 >= my_top) && (lky0 < my_top + WH);
                    bool ok1 = (c0 + 1 < kcount) && (lky1 >= my_top) && (lky1 < my_top + WH);
                    if (!ok0) { s_acc[nt][0] = -1e30f; s_acc[nt][2] = -1e30f; }
                    if (!ok1) { s_acc[nt][1] = -1e30f; s_acc[nt][3] = -1e30f; }
                    rm0 = fmaxf(rm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                    rm1 = fmaxf(rm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
                }
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
                rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
                rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));

                float mn0 = fmaxf(m0, rm0), mn1 = fmaxf(m1, rm1);
                float a0 = exp2f(m0 - mn0), a1 = exp2f(m1 - mn1);
                m0 = mn0; m1 = mn1;
                l0 *= a0; l1 *= a1;
                if (a0 != 1.0f || a1 != 1.0f) {
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        acc[j][0] *= a0; acc[j][1] *= a0;
                        acc[j][2] *= a1; acc[j][3] *= a1;
                    }
                }
                float rs0 = 0.0f, rs1 = 0.0f;
                uint32_t p_frag[2][4];
                #pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    int n0 = kt * 2, n1 = kt * 2 + 1;
                    float e00 = exp2f(s_acc[n0][0] - mn0), e01 = exp2f(s_acc[n0][1] - mn0);
                    float e02 = exp2f(s_acc[n0][2] - mn1), e03 = exp2f(s_acc[n0][3] - mn1);
                    float e10 = exp2f(s_acc[n1][0] - mn0), e11 = exp2f(s_acc[n1][1] - mn0);
                    float e12 = exp2f(s_acc[n1][2] - mn1), e13 = exp2f(s_acc[n1][3] - mn1);
                    rs0 += e00 + e01 + e10 + e11;
                    rs1 += e02 + e03 + e12 + e13;
                    p_frag[kt][0] = pack_bf16x2(e00, e01);
                    p_frag[kt][1] = pack_bf16x2(e02, e03);
                    p_frag[kt][2] = pack_bf16x2(e10, e11);
                    p_frag[kt][3] = pack_bf16x2(e12, e13);
                }
                rs0 += __shfl_xor_sync(0xffffffff, rs0, 1);
                rs0 += __shfl_xor_sync(0xffffffff, rs0, 2);
                rs1 += __shfl_xor_sync(0xffffffff, rs1, 1);
                rs1 += __shfl_xor_sync(0xffffffff, rs1, 2);
                l0 += rs0; l1 += rs1;

                #pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    int v_row = kt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        uint32_t v_frag[2];
                        attn_ldmatrix_x2_trans(v_frag, attn_smem_u32(&s_V[v_row][dt * 8]));
                        attn_mma_m16n8k16_bf16(acc[dt], p_frag[kt], v_frag, acc[dt]);
                    }
                }
            }
            __syncthreads();
        }
    }

    float inv_l0 = 1.0f / fmaxf(l0, 1e-20f);
    float inv_l1 = 1.0f / fmaxf(l1, 1e-20f);
    int qx0 = qx_warp_base + t_row;
    int qx1 = qx0 + 8;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        int d0 = dt * 8 + t_col;
        if (qx0 < W && qy < H) {
            int qi = qt * span + qy * W + qx0;
            *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)qi * stride_tok + head * HEAD_DIM + d0) =
                __floats2bfloat162_rn(acc[dt][0] * inv_l0, acc[dt][1] * inv_l0);
        }
        if (qx1 < W && qy < H) {
            int qi = qt * span + qy * W + qx1;
            *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)qi * stride_tok + head * HEAD_DIM + d0) =
                __floats2bfloat162_rn(acc[dt][2] * inv_l1, acc[dt][3] * inv_l1);
        }
    }
}

// -----------------------------------------------------------------------------
// 2-ROW K/V-SHARING FlashDecoder GQA 8/2 Tensor Core FlashAttention (sm_120)
//   8 warps (256 threads): warps 0..3 -> qy0, warps 4..7 -> qy0+1
//   23/24 (95.8%) of K/V rows shared! ONLY 8 KB SMEM total!
//   Grid: (cdiv(W, 16), (H+1)/2 * QF, 2)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) k_flash_local_attn_2row_mma_bf16(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ out,
    int H, int W, int QF, int NF, int WH, int WW)
{
    constexpr int HEAD_DIM = 64;
    constexpr int TILE_K = 32;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;           // 0..7
    const int lane = tid & 31;
    const int r_grp = wid >> 2;         // 0 or 1
    const int qw = wid & 3;             // 0..3
    const int t_row = lane >> 2;
    const int t_col = (lane & 3) << 1;
    const int lane_m16 = lane & 15;
    const int lane_hi = (lane >> 4) & 1;
    const int lane_n8 = lane & 7;
    const int lane_nhi = (lane >> 3) & 1;

    const int x0 = blockIdx.x * 16;
    const int pair_id = blockIdx.y;
    const int kvh = blockIdx.z;
    const int qh = kvh * 4 + qw;
    const int half_H = (H + 1) >> 1;
    const int qt_local = pair_id / half_H;
    const int qy0 = (pair_id - qt_local * half_H) * 2;
    const int qy = qy0 + r_grp;
    const int qt_abs = (NF - QF) + qt_local;
    const int span = H * W;
    const float scale = rsqrtf((float)HEAD_DIM) * 1.4426950408889634f;

    __shared__ __align__(128) __nv_bfloat16 s_K[TILE_K][HEAD_DIM]; // 4 KB
    __shared__ __align__(128) __nv_bfloat16 s_V[TILE_K][HEAD_DIM]; // 4 KB
    __shared__ int s_kx[TILE_K];

    float invf = (lane < 8)  ? powf(10000.0f, -(float)(2 * lane) / 16.0f) :
                 (lane < 20) ? powf(10000.0f, -(float)(2 * (lane - 8)) / 24.0f) :
                               powf(10000.0f, -(float)(2 * (lane - 20)) / 24.0f);

    uint32_t q_frag[4][4];
    for (int phase = 0; phase < 2; ++phase) {
        if (r_grp == phase) {
            __nv_bfloat16* s_dst = (qw < 2) ? &s_K[qw * 16][0] : &s_V[(qw - 2) * 16][0];
            for (int r = 0; r < 16; ++r) {
                int qx = x0 + r;
                if (qx < W && qy < H) {
                    int qi = qt_local * span + qy * W + qx;
                    const __nv_bfloat16* qp = Q + (int64_t)qi * (8 * HEAD_DIM) + qh * HEAD_DIM + lane * 2;
                    float v0 = __bfloat162float(qp[0]), v1 = __bfloat162float(qp[1]);
                    int coord = (lane < 8) ? qt_abs : (lane < 20) ? qy : qx;
                    float ang = (float)coord * invf;
                    float c, s; __sincosf(ang, &s, &c);
                    float r0 = v0 * c - v1 * s, r1 = v0 * s + v1 * c;
                    s_dst[r * HEAD_DIM + lane * 2 + 0] = __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(r0)) * scale);
                    s_dst[r * HEAD_DIM + lane * 2 + 1] = __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(r1)) * scale);
                } else {
                    s_dst[r * HEAD_DIM + lane * 2 + 0] = __float2bfloat16_rn(0.0f);
                    s_dst[r * HEAD_DIM + lane * 2 + 1] = __float2bfloat16_rn(0.0f);
                }
            }
            __syncwarp();
            #pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
                attn_ldmatrix_x4(q_frag[kc], attn_smem_u32(&s_dst[lane_m16 * HEAD_DIM + kc * 16 + lane_hi * 8]));
            }
        }
        __syncthreads();
    }

    float acc[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    const int y0_lo = max(0, qy0 - WH / 2), y0_hi = min(H, qy0 + WH / 2);
    const int y1_lo = max(0, qy0 + 1 - WH / 2), y1_hi = min(H, qy0 + 1 + WH / 2);
    const int y_lo = min(y0_lo, y1_lo), y_hi = max(y0_hi, y1_hi);
    const int my_ylo = r_grp ? y1_lo : y0_lo;
    const int my_yhi = r_grp ? y1_hi : y0_hi;
    const int x_lo = max(0, x0 - WW / 2), x_hi = min(W, x0 + 15 + WW / 2);
    const int x_span = x_hi - x_lo;
    const int qx_r0 = x0 + t_row, qx_r1 = qx_r0 + 8;

    for (int kt = 0; kt < NF; ++kt) {
        int64_t kt_base = (int64_t)kt * span;
        float ct_t, st_t; __sincosf((float)kt * invf, &st_t, &ct_t);
        for (int ky = y_lo; ky < y_hi; ++ky) {
            bool my_y_ok = (ky >= my_ylo) && (ky < my_yhi);
            float ch_h, sh_h; __sincosf((float)ky * invf, &sh_h, &ch_h);
            float kc_th = (lane < 8) ? ct_t : ch_h;
            float ks_th = (lane < 8) ? st_t : sh_h;
            for (int xb = 0; xb < x_span; xb += TILE_K) {
                int kcount = min(TILE_K, x_span - xb);
                for (int kk = wid; kk < TILE_K; kk += 8) {
                    if (kk < kcount) {
                        int kx = x_lo + xb + kk;
                        if (lane == 0) s_kx[kk] = kx;
                        int64_t ki = (kt_base + ky * W + kx) * (2 * HEAD_DIM) + kvh * HEAD_DIM + lane * 2;
                        float k0 = __bfloat162float(K[ki + 0]), k1 = __bfloat162float(K[ki + 1]);
                        float kc, ks;
                        if (lane < 20) { kc = kc_th; ks = ks_th; }
                        else { __sincosf((float)kx * invf, &ks, &kc); }
                        s_K[kk][lane * 2 + 0] = __float2bfloat16_rn(k0 * kc - k1 * ks);
                        s_K[kk][lane * 2 + 1] = __float2bfloat16_rn(k0 * ks + k1 * kc);
                        s_V[kk][lane * 2 + 0] = V[ki + 0];
                        s_V[kk][lane * 2 + 1] = V[ki + 1];
                    } else {
                        if (lane == 0) s_kx[kk] = -10000;
                        s_K[kk][lane * 2 + 0] = __float2bfloat16_rn(0.0f);
                        s_K[kk][lane * 2 + 1] = __float2bfloat16_rn(0.0f);
                        s_V[kk][lane * 2 + 0] = __float2bfloat16_rn(0.0f);
                        s_V[kk][lane * 2 + 1] = __float2bfloat16_rn(0.0f);
                    }
                }
                __syncthreads();

                if (my_y_ok) {
                    float s_acc[4][4];
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.0f;
                    #pragma unroll
                    for (int kc = 0; kc < 4; ++kc) {
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            uint32_t k_frag[2];
                            attn_ldmatrix_x2(k_frag, attn_smem_u32(&s_K[nt * 8 + lane_n8][kc * 16 + lane_nhi * 8]));
                            attn_mma_m16n8k16_bf16(s_acc[nt], q_frag[kc], k_frag, s_acc[nt]);
                        }
                    }

                    float rm0 = -1e30f, rm1 = -1e30f;
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        int c0 = nt * 8 + t_col;
                        int kx0 = (c0 < kcount) ? s_kx[c0] : -10000;
                        int kx1 = (c0 + 1 < kcount) ? s_kx[c0 + 1] : -10000;
                        int d00 = kx0 - qx_r0, d01 = kx1 - qx_r0;
                        int d10 = kx0 - qx_r1, d11 = kx1 - qx_r1;
                        if (!(c0 < kcount     && d00 >= -WW / 2 && d00 < WW / 2)) s_acc[nt][0] = -1e30f;
                        if (!(c0 + 1 < kcount && d01 >= -WW / 2 && d01 < WW / 2)) s_acc[nt][1] = -1e30f;
                        if (!(c0 < kcount     && d10 >= -WW / 2 && d10 < WW / 2)) s_acc[nt][2] = -1e30f;
                        if (!(c0 + 1 < kcount && d11 >= -WW / 2 && d11 < WW / 2)) s_acc[nt][3] = -1e30f;
                        rm0 = fmaxf(rm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                        rm1 = fmaxf(rm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
                    }
                    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
                    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
                    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
                    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));

                    float mn0 = fmaxf(m0, rm0), mn1 = fmaxf(m1, rm1);
                    float a0 = exp2f(m0 - mn0), a1 = exp2f(m1 - mn1);
                    m0 = mn0; m1 = mn1;
                    l0 *= a0; l1 *= a1;
                    if (a0 != 1.0f || a1 != 1.0f) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            acc[j][0] *= a0; acc[j][1] *= a0;
                            acc[j][2] *= a1; acc[j][3] *= a1;
                        }
                    }
                    float rs0 = 0.0f, rs1 = 0.0f;
                    uint32_t p_frag[2][4];
                    #pragma unroll
                    for (int kt_p = 0; kt_p < 2; ++kt_p) {
                        int n0 = kt_p * 2, n1 = kt_p * 2 + 1;
                        float e00 = exp2f(s_acc[n0][0] - mn0), e01 = exp2f(s_acc[n0][1] - mn0);
                        float e02 = exp2f(s_acc[n0][2] - mn1), e03 = exp2f(s_acc[n0][3] - mn1);
                        float e10 = exp2f(s_acc[n1][0] - mn0), e11 = exp2f(s_acc[n1][1] - mn0);
                        float e12 = exp2f(s_acc[n1][2] - mn1), e13 = exp2f(s_acc[n1][3] - mn1);
                        rs0 += e00 + e01 + e10 + e11;
                        rs1 += e02 + e03 + e12 + e13;
                        p_frag[kt_p][0] = pack_bf16x2(e00, e01);
                        p_frag[kt_p][1] = pack_bf16x2(e02, e03);
                        p_frag[kt_p][2] = pack_bf16x2(e10, e11);
                        p_frag[kt_p][3] = pack_bf16x2(e12, e13);
                    }
                    rs0 += __shfl_xor_sync(0xffffffff, rs0, 1);
                    rs0 += __shfl_xor_sync(0xffffffff, rs0, 2);
                    rs1 += __shfl_xor_sync(0xffffffff, rs1, 1);
                    rs1 += __shfl_xor_sync(0xffffffff, rs1, 2);
                    l0 += rs0; l1 += rs1;

                    #pragma unroll
                    for (int kt_p = 0; kt_p < 2; ++kt_p) {
                        int v_row = kt_p * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                        #pragma unroll
                        for (int dt = 0; dt < 8; ++dt) {
                            uint32_t v_frag[2];
                            attn_ldmatrix_x2_trans(v_frag, attn_smem_u32(&s_V[v_row][dt * 8]));
                            attn_mma_m16n8k16_bf16(acc[dt], p_frag[kt_p], v_frag, acc[dt]);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    float inv_l0 = 1.0f / fmaxf(l0, 1e-20f);
    float inv_l1 = 1.0f / fmaxf(l1, 1e-20f);
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        int d0 = dt * 8 + t_col;
        if (qx_r0 < W && qy < H) {
            int qi = qt_local * span + qy * W + qx_r0;
            *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)qi * (8 * HEAD_DIM) + qh * HEAD_DIM + d0) =
                __floats2bfloat162_rn(acc[dt][0] * inv_l0, acc[dt][1] * inv_l0);
        }
        if (qx_r1 < W && qy < H) {
            int qi = qt_local * span + qy * W + qx_r1;
            *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)qi * (8 * HEAD_DIM) + qh * HEAD_DIM + d0) =
                __floats2bfloat162_rn(acc[dt][2] * inv_l1, acc[dt][3] * inv_l1);
        }
    }
}
