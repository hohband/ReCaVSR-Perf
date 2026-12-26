#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// =============================================================================
// Fast Native Attention Kernels for ReCaVSR (ZERO external libraries)
// 1. DiT Self-Attention (paired_local):
//    - Q/CK/CV: [T * H * W, 24, 128] bf16 (spatially RoPE'd, temporal RoPE applied here!)
//    - PK/PV:   [cap * H * W, 24, 128] bf16 (spatially RoPE'd, unrotated in time!)
//    - Rolling temporal RoPE applied in FP32 and rounded to BF16 inside kernel
//    - Clamped spatial window (WH=22, WW=40) — exact match to local_attention.py
//    - Online FP32 softmax
// 2. DiT Cross-Attention:
//    - Q: [M, 24, 128] bf16, CK/CV: [512, 24, 128] bf16
//    - Online FP32 softmax
// 3. FlashDecoder Local Attention:
//    - GQA 8 query heads / 2 KV groups, head_dim = 64
//    - Unclamped spatial window (WH=24, WW=24): dy in [-12,12), dx in [-12,12)
//    - Temporal window = 2 blocks (group_size=1 for backbone, 4 for refinement)
//    - 3D RoPE applied in FP32 inside kernel (unrotated KV cache!)
// =============================================================================

// One block per (head, query_row_tile) using 1 warp per query token?
// Even faster: 128 threads = 4 warps, each warp handles 1 query token (head_dim=128 -> 4 floats/lane!).
// For B1 DiT self-attn:
//   - Query tokens: 7200 (prefix) or 2400 (body), 24 heads
//   - Each query sees at most (cap + QT) * 880 keys (e.g. 6 * 880 = 5280 keys).
//   - Shared memory holds 1 tile of K & V (or global L2 cache — note per head KV plane
//     is 880 * 128 * 2 B = 225 KB, fits in L2 cache of RTX 5060 Ti!).
//   - Even better: 1 CTA of 4 warps = 4 query tokens (sharing the exact same K/V row band y in [top, top+WH)!),
//     or a full row of W=40 queries sharing the EXACT same 22*40=880 key rows!
//   - Wait: on B1 (30x40, WH=22, WW=40), ALL 40 query tokens on the same (t, qy)
//     have the EXACT SAME top=clamp(qy-11, 0, 8) and left=0, so they attend to
//     the EXACT SAME 880 key indices per latent frame!
//   - With 4 warps/CTA cooperatively loading K/V tiles of 32 keys into shared memory,
//     we cut global memory bandwidth for K/V by 4x-8x right out of the gate!

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    }
    return v;
}

// -----------------------------------------------------------------------------
// DiT Self-Attention: each CTA handles a tile of BTQ=8 query tokens in the SAME (qt, qy) row
// (all share the exact same key window [top, top+WH) x [left, left+WW)!)
// Grid: (cdiv(W, 8), H * QT, HEADS)
// Block: 256 threads (8 warps, 1 warp per query token)
// -----------------------------------------------------------------------------
template <int HEAD_DIM, int TDIM>
__global__ void k_dit_self_attn_bf16(
    const __nv_bfloat16* __restrict__ Q,    // [QT*H*W, HEADS, D]
    const __nv_bfloat16* __restrict__ CK,   // [QT*H*W, HEADS, D]
    const __nv_bfloat16* __restrict__ CV,   // [QT*H*W, HEADS, D]
    const __nv_bfloat16* __restrict__ PK,   // [CAP*H*W, HEADS, D]
    const __nv_bfloat16* __restrict__ PV,   // [CAP*H*W, HEADS, D]
    const int32_t* __restrict__ slots,      // [CAP] (-1 means empty)
    const int32_t* __restrict__ ppos,       // [CAP]
    const int32_t* __restrict__ qpos,       // [QT]
    const float* __restrict__ tcos,         // [22, TDIM/2]
    const float* __restrict__ tsin,         // [22, TDIM/2]
    __nv_bfloat16* __restrict__ out,        // [QT*H*W, HEADS, D]
    int H, int W, int QT, int CAP, int HEADS, int WH, int WW)
{
    static_assert(HEAD_DIM == 128, "HEAD_DIM must be 128");
    constexpr int BLOCK_Q = 8;
    constexpr int TILE_K = 32;
    const int qx_base = blockIdx.x * BLOCK_Q;
    const int row_id = blockIdx.y;
    const int head = blockIdx.z;
    const int qt = row_id / H;
    const int qy = row_id - qt * H;
    const int span = H * W;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..7 -> query index within tile
    const int lane = tid & 31;  // 0..31 -> 4 dims per lane (128 = 32 * 4)

    const int qx = qx_base + wid;
    const bool valid_q = (qx < W);

    // For B1 (WW==W), all queries in this CTA share left=0, top=clamp(qy - WH/2, 0, H - WH)
    const int top = min(max(qy - WH / 2, 0), H - WH);
    const int left = 0;  // WW == W fast path
    const int num_k_per_plane = WH * WW;

    const float scale = rsqrtf((float)HEAD_DIM) * 1.4426950408889634f; // log2(e) / sqrt(128)
    const int stride_tok = HEADS * HEAD_DIM;

    // Load Q[qt, qy, qx, head, d] and apply temporal RoPE in registers (exact FP32 -> BF16!)
    // Lane l handles dims {l*4 + 0, l*4 + 1, l*4 + 2, l*4 + 3} (2 consecutive pairs!)
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (valid_q) {
        int qi = qt * span + qy * W + qx;
        const __nv_bfloat16* qp = Q + (int64_t)qi * stride_tok + head * HEAD_DIM + lane * 4;
        float r0 = __bfloat162float(qp[0]);
        float r1 = __bfloat162float(qp[1]);
        float r2 = __bfloat162float(qp[2]);
        float r3 = __bfloat162float(qp[3]);
        int pos = qpos[qt];
        const float* cp = tcos + pos * (TDIM / 2);
        const float* sp = tsin + pos * (TDIM / 2);
        int p0 = lane * 2;
        int p1 = lane * 2 + 1;
        if (p0 < TDIM / 2) {
            float c = cp[p0], s = sp[p0];
            float t0 = r0 * c - r1 * s;
            float t1 = r0 * s + r1 * c;
            r0 = t0; r1 = t1;
        }
        if (p1 < TDIM / 2) {
            float c = cp[p1], s = sp[p1];
            float t2 = r2 * c - r3 * s;
            float t3 = r2 * s + r3 * c;
            r2 = t2; r3 = t3;
        }
        q0 = __bfloat162float(__float2bfloat16_rn(r0)) * scale;
        q1 = __bfloat162float(__float2bfloat16_rn(r1)) * scale;
        q2 = __bfloat162float(__float2bfloat16_rn(r2)) * scale;
        q3 = __bfloat162float(__float2bfloat16_rn(r3)) * scale;
    }

    __shared__ __nv_bfloat16 s_K[TILE_K][HEAD_DIM];
    __shared__ __nv_bfloat16 s_V[TILE_K][HEAD_DIM];
    __shared__ float s_c[TDIM / 2];
    __shared__ float s_s[TDIM / 2];

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int plane = 0; plane < CAP + QT; ++plane) {
        int slot;
        int tpos;
        const __nv_bfloat16* Kp;
        const __nv_bfloat16* Vp;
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

        // Preload temporal cos/sin for this plane
        if (tid < TDIM / 2) {
            s_c[tid] = tcos[tpos * (TDIM / 2) + tid];
            s_s[tid] = tsin[tpos * (TDIM / 2) + tid];
        }
        __syncthreads();

        int64_t plane_base = (int64_t)slot * span;
        for (int kbase = 0; kbase < num_k_per_plane; kbase += TILE_K) {
            int kcount = min(TILE_K, num_k_per_plane - kbase);
            // Cooperative load of TILE_K x 128 K and V (256 threads, each loads 16 bf16 = 2x8? -> 4096/256 = 16 bf16)
            for (int e = tid; e < kcount * (HEAD_DIM / 4); e += 256) {
                int kk = e / (HEAD_DIM / 4);
                int d4 = (e % (HEAD_DIM / 4)) * 4;
                int kp = kbase + kk;
                int ky = top + kp / WW;
                int kx = left + kp % WW;
                int64_t ki = (plane_base + ky * W + kx) * stride_tok + head * HEAD_DIM + d4;
                // Load K & apply temporal RoPE -> store BF16 in SMEM
                float kr0 = __bfloat162float(Kp[ki + 0]);
                float kr1 = __bfloat162float(Kp[ki + 1]);
                float kr2 = __bfloat162float(Kp[ki + 2]);
                float kr3 = __bfloat162float(Kp[ki + 3]);
                int p0 = d4 >> 1;
                if (p0 < TDIM / 2) {
                    float c = s_c[p0], s = s_s[p0];
                    float t0 = kr0 * c - kr1 * s;
                    float t1 = kr0 * s + kr1 * c;
                    kr0 = t0; kr1 = t1;
                }
                int p1 = p0 + 1;
                if (p1 < TDIM / 2) {
                    float c = s_c[p1], s = s_s[p1];
                    float t2 = kr2 * c - kr3 * s;
                    float t3 = kr2 * s + kr3 * c;
                    kr2 = t2; kr3 = t3;
                }
                s_K[kk][d4 + 0] = __float2bfloat16_rn(kr0);
                s_K[kk][d4 + 1] = __float2bfloat16_rn(kr1);
                s_K[kk][d4 + 2] = __float2bfloat16_rn(kr2);
                s_K[kk][d4 + 3] = __float2bfloat16_rn(kr3);

                *reinterpret_cast<uint2*>(&s_V[kk][d4]) = *reinterpret_cast<const uint2*>(&Vp[ki]);
            }
            __syncthreads();

            if (valid_q) {
                // Compute scores for all kcount keys in this tile
                float scores[TILE_K];
                float m_tile = -1e30f;
                for (int kk = 0; kk < kcount; ++kk) {
                    const __nv_bfloat16* sk = &s_K[kk][lane * 4];
                    float dot = q0 * __bfloat162float(sk[0])
                              + q1 * __bfloat162float(sk[1])
                              + q2 * __bfloat162float(sk[2])
                              + q3 * __bfloat162float(sk[3]);
                    dot = warp_sum(dot);
                    scores[kk] = dot;
                    m_tile = fmaxf(m_tile, dot);
                }
                float m_new = fmaxf(m_i, m_tile);
                float alpha = exp2f(m_i - m_new);
                float l_new = l_i * alpha;
                o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
                for (int kk = 0; kk < kcount; ++kk) {
                    float p = exp2f(scores[kk] - m_new);
                    l_new += p;
                    const __nv_bfloat16* sv = &s_V[kk][lane * 4];
                    o0 += p * __bfloat162float(sv[0]);
                    o1 += p * __bfloat162float(sv[1]);
                    o2 += p * __bfloat162float(sv[2]);
                    o3 += p * __bfloat162float(sv[3]);
                }
                m_i = m_new;
                l_i = l_new;
            }
            __syncthreads();
        }
    }

    if (valid_q) {
        float inv_l = 1.0f / fmaxf(l_i, 1e-20f);
        int qi = qt * span + qy * W + qx;
        __nv_bfloat16* op = out + (int64_t)qi * stride_tok + head * HEAD_DIM + lane * 4;
        op[0] = __float2bfloat16_rn(o0 * inv_l);
        op[1] = __float2bfloat16_rn(o1 * inv_l);
        op[2] = __float2bfloat16_rn(o2 * inv_l);
        op[3] = __float2bfloat16_rn(o3 * inv_l);
    }
}

// -----------------------------------------------------------------------------
// DiT Cross-Attention: Q[M, 24, 128] x CK[512, 24, 128]^T -> softmax -> CV[512, 24, 128]
// Grid: (cdiv(M, 8), HEADS)
// Block: 256 threads (8 warps, 1 warp per query)
// -----------------------------------------------------------------------------
__global__ void k_dit_cross_attn_bf16(
    const __nv_bfloat16* __restrict__ Q,    // [M, HEADS, 128]
    const __nv_bfloat16* __restrict__ CK,   // [512, HEADS, 128]
    const __nv_bfloat16* __restrict__ CV,   // [512, HEADS, 128]
    __nv_bfloat16* __restrict__ out,        // [M, HEADS, 128]
    int M, int KLEN, int HEADS)
{
    constexpr int HEAD_DIM = 128;
    constexpr int BLOCK_Q = 8;
    constexpr int TILE_K = 32;
    const int q_base = blockIdx.x * BLOCK_Q;
    const int head = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int qi = q_base + wid;
    const bool valid_q = (qi < M);
    const int stride_tok = HEADS * HEAD_DIM;
    const float scale = rsqrtf((float)HEAD_DIM) * 1.4426950408889634f;

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (valid_q) {
        const __nv_bfloat16* qp = Q + (int64_t)qi * stride_tok + head * HEAD_DIM + lane * 4;
        q0 = __bfloat162float(qp[0]) * scale;
        q1 = __bfloat162float(qp[1]) * scale;
        q2 = __bfloat162float(qp[2]) * scale;
        q3 = __bfloat162float(qp[3]) * scale;
    }

    __shared__ __nv_bfloat16 s_K[TILE_K][HEAD_DIM];
    __shared__ __nv_bfloat16 s_V[TILE_K][HEAD_DIM];

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int kbase = 0; kbase < KLEN; kbase += TILE_K) {
        int kcount = min(TILE_K, KLEN - kbase);
        for (int e = tid; e < kcount * (HEAD_DIM / 4); e += 256) {
            int kk = e / (HEAD_DIM / 4);
            int d4 = (e % (HEAD_DIM / 4)) * 4;
            int64_t ki = (int64_t)(kbase + kk) * stride_tok + head * HEAD_DIM + d4;
            *reinterpret_cast<uint2*>(&s_K[kk][d4]) = *reinterpret_cast<const uint2*>(&CK[ki]);
            *reinterpret_cast<uint2*>(&s_V[kk][d4]) = *reinterpret_cast<const uint2*>(&CV[ki]);
        }
        __syncthreads();

        if (valid_q) {
            float scores[TILE_K];
            float m_tile = -1e30f;
            for (int kk = 0; kk < kcount; ++kk) {
                const __nv_bfloat16* sk = &s_K[kk][lane * 4];
                float dot = q0 * __bfloat162float(sk[0])
                          + q1 * __bfloat162float(sk[1])
                          + q2 * __bfloat162float(sk[2])
                          + q3 * __bfloat162float(sk[3]);
                dot = warp_sum(dot);
                scores[kk] = dot;
                m_tile = fmaxf(m_tile, dot);
            }
            float m_new = fmaxf(m_i, m_tile);
            float alpha = exp2f(m_i - m_new);
            float l_new = l_i * alpha;
            o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
            for (int kk = 0; kk < kcount; ++kk) {
                float p = exp2f(scores[kk] - m_new);
                l_new += p;
                const __nv_bfloat16* sv = &s_V[kk][lane * 4];
                o0 += p * __bfloat162float(sv[0]);
                o1 += p * __bfloat162float(sv[1]);
                o2 += p * __bfloat162float(sv[2]);
                o3 += p * __bfloat162float(sv[3]);
            }
            m_i = m_new;
            l_i = l_new;
        }
        __syncthreads();
    }

    if (valid_q) {
        float inv_l = 1.0f / fmaxf(l_i, 1e-20f);
        __nv_bfloat16* op = out + (int64_t)qi * stride_tok + head * HEAD_DIM + lane * 4;
        op[0] = __float2bfloat16_rn(o0 * inv_l);
        op[1] = __float2bfloat16_rn(o1 * inv_l);
        op[2] = __float2bfloat16_rn(o2 * inv_l);
        op[3] = __float2bfloat16_rn(o3 * inv_l);
    }
}

// -----------------------------------------------------------------------------
// FlashDecoder Local Attention (GQA 8/2, head_dim=64, unclamped 24x24 window)
//   Q:  [QF * H * W, 8, 64] bf16
//   K:  [NF * H * W, 2, 64] bf16 (unrotated!)
//   V:  [NF * H * W, 2, 64] bf16
//   3D RoPE: temporal_dim=16 (8 pairs), height_dim=24 (12 pairs), width_dim=24 (12 pairs)
//   Grid: (cdiv(W, 4), H * QF, 8)
//   Block: 128 threads (4 warps, 1 warp per query token; each lane handles 2 dims)
// -----------------------------------------------------------------------------
__device__ __forceinline__ float fd_rope_inv_freq(int pair_idx, int dim) {
    return powf(10000.0f, -(float)(2 * pair_idx) / (float)dim);
}

__device__ __forceinline__ void fd_apply_rope_pair(
    float& x0, float& x1, int t, int h, int w, int pair_idx)
{
    float angle;
    if (pair_idx < 8) {
        angle = (float)t * fd_rope_inv_freq(pair_idx, 16);
    } else if (pair_idx < 20) {
        angle = (float)h * fd_rope_inv_freq(pair_idx - 8, 24);
    } else {
        angle = (float)w * fd_rope_inv_freq(pair_idx - 20, 24);
    }
    float c = cosf(angle);
    float s = sinf(angle);
    float r0 = x0 * c - x1 * s;
    float r1 = x0 * s + x1 * c;
    x0 = r0;
    x1 = r1;
}

__global__ void k_flash_local_attn_bf16(
    const __nv_bfloat16* __restrict__ Q,    // [QF*H*W, 8, 64]
    const __nv_bfloat16* __restrict__ K,    // [NF*H*W, 2, 64]
    const __nv_bfloat16* __restrict__ V,    // [NF*H*W, 2, 64]
    __nv_bfloat16* __restrict__ out,        // [QF*H*W, 8, 64]
    int H, int W, int QF, int NF, int WH, int WW)
{
    constexpr int HEAD_DIM = 64;
    constexpr int NUM_Q_HEADS = 8;
    constexpr int NUM_KV_HEADS = 2;
    const int qx = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int row_id = blockIdx.y;
    const int qh = blockIdx.z;
    const int kvh = qh / (NUM_Q_HEADS / NUM_KV_HEADS);
    const int qt_local = row_id / H;
    const int qy = row_id - qt_local * H;
    const int lane = threadIdx.x & 31;  // 1 pair per lane!

    if (qx >= W) return;

    const int span = H * W;
    const int qt_abs = (NF - QF) + qt_local;
    const float scale = rsqrtf((float)HEAD_DIM) * 1.4426950408889634f;

    int qi = qt_local * span + qy * W + qx;
    const __nv_bfloat16* qp = Q + (int64_t)qi * (NUM_Q_HEADS * HEAD_DIM) + qh * HEAD_DIM + lane * 2;
    float q0 = __bfloat162float(qp[0]);
    float q1 = __bfloat162float(qp[1]);
    fd_apply_rope_pair(q0, q1, qt_abs, qy, qx, lane);
    q0 = __bfloat162float(__float2bfloat16_rn(q0)) * scale;
    q1 = __bfloat162float(__float2bfloat16_rn(q1)) * scale;

    // Unclamped spatial window: dy in [-WH/2, WH/2), dx in [-WW/2, WW/2)
    int y_lo = max(0, qy - WH / 2);
    int y_hi = min(H, qy + WH / 2);
    int x_lo = max(0, qx - WW / 2);
    int x_hi = min(W, qx + WW / 2);

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;

    // All NF frames are in the temporal window (since cache is pre-trimmed to max_frames!)
    for (int kt = 0; kt < NF; ++kt) {
        int64_t kt_base = (int64_t)kt * span;
        for (int ky = y_lo; ky < y_hi; ++ky) {
            for (int kx = x_lo; kx < x_hi; ++kx) {
                int64_t ki = (kt_base + ky * W + kx) * (NUM_KV_HEADS * HEAD_DIM) + kvh * HEAD_DIM + lane * 2;
                float k0 = __bfloat162float(K[ki + 0]);
                float k1 = __bfloat162float(K[ki + 1]);
                fd_apply_rope_pair(k0, k1, kt, ky, kx, lane);
                k0 = __bfloat162float(__float2bfloat16_rn(k0));
                k1 = __bfloat162float(__float2bfloat16_rn(k1));
                float dot = warp_sum(q0 * k0 + q1 * k1);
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
