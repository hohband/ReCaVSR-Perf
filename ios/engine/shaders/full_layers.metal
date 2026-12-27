#include <metal_stdlib>
using namespace metal;

// Causal Conv3d (kernel = 4x3x3, pad_h = 1, pad_w = 1) with explicit temporal stride & spatial stride.
// Input  x: [Cin, Tin, Hin, Win] half (caller supplies causal left-history or replicated frame 0)
// Weight w: [Cout, Cin, 4, 3, 3] half
// Bias   b: [Cout] half
// Output y: [Cout, Tout, Hout, Wout] half
kernel void conv3d_causal_k4x3x3_f16(
    device const half* x        [[buffer(0)]],
    device const half* w        [[buffer(1)]],
    device const half* b        [[buffer(2)]],
    device half*       y        [[buffer(3)]],
    constant uint32_t& Cin      [[buffer(4)]],
    constant uint32_t& Tin      [[buffer(5)]],
    constant uint32_t& Hin      [[buffer(6)]],
    constant uint32_t& Win      [[buffer(7)]],
    constant uint32_t& Cout     [[buffer(8)]],
    constant uint32_t& Tout     [[buffer(9)]],
    constant uint32_t& Hout     [[buffer(10)]],
    constant uint32_t& Wout     [[buffer(11)]],
    constant uint32_t& t_stride [[buffer(12)]],
    constant uint32_t& s_stride [[buffer(13)]],
    uint3 gid [[thread_position_in_grid]] // (w_out, h_out, cout * Tout + t_out)
) {
    uint32_t ow = gid.x;
    uint32_t oh = gid.y;
    uint32_t z = gid.z;
    uint32_t ot = z % Tout;
    uint32_t oc = z / Tout;
    if (ow >= Wout || oh >= Hout || oc >= Cout) return;

    float acc = float(b[oc]);
    uint32_t in_spatial = Hin * Win;
    uint32_t in_t_plane = Tin * in_spatial;
    uint32_t t_base = ot * t_stride;

    for (uint32_t ic = 0; ic < Cin; ++ic) {
        uint32_t x_c_base = ic * in_t_plane;
        uint32_t w_c_base = (oc * Cin + ic) * 36; // 4 * 3 * 3
        for (uint32_t kt = 0; kt < 4; ++kt) {
            int it = int(t_base) + int(kt) - 3;
            if (it < 0) it = 0; // Wan causal replicate frame 0
            if (it >= int(Tin)) continue;
            uint32_t x_t_base = x_c_base + uint32_t(it) * in_spatial;
            for (uint32_t kh = 0; kh < 3; ++kh) {
                int ih = int(oh * s_stride + kh) - 1;
                if (ih < 0 || ih >= int(Hin)) continue;
                for (uint32_t kw = 0; kw < 3; ++kw) {
                    int iw = int(ow * s_stride + kw) - 1;
                    if (iw < 0 || iw >= int(Win)) continue;
                    float xv = float(x[x_t_base + uint32_t(ih) * Win + uint32_t(iw)]);
                    float wv = float(w[w_c_base + kt * 9 + kh * 3 + kw]);
                    acc += xv * wv;
                }
            }
        }
    }
    uint32_t out_idx = ((oc * Tout + ot) * Hout + oh) * Wout + ow;
    y[out_idx] = half(acc);
}

// Wan2.2 patch embedding: Conv3d(in_ch=48, out_ch=3072, kernel=[1,2,2], stride=[1,2,2])
// Input  x: [48, T, Hlat, Wlat] half
// Weight w: [3072, 48, 2, 2] half
// Bias   b: [3072] half
// Output y: [T * (Hlat/2) * (Wlat/2), 3072] half (token-major)
kernel void patch_embed_1x2x2_f16(
    device const half* x    [[buffer(0)]],
    device const half* w    [[buffer(1)]],
    device const half* b    [[buffer(2)]],
    device half*       y    [[buffer(3)]],
    constant uint32_t& T    [[buffer(4)]],
    constant uint32_t& Hlat [[buffer(5)]],
    constant uint32_t& Wlat [[buffer(6)]],
    constant uint32_t& Cout [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]] // (oc, token_idx)
) {
    uint32_t oc = gid.x;
    uint32_t tok = gid.y;
    uint32_t Hp = Hlat >> 1;
    uint32_t Wp = Wlat >> 1;
    uint32_t tokens = T * Hp * Wp;
    if (oc >= Cout || tok >= tokens) return;

    uint32_t pw = tok % Wp;
    uint32_t ph = (tok / Wp) % Hp;
    uint32_t t = tok / (Hp * Wp);

    uint32_t in_spatial = Hlat * Wlat;
    uint32_t in_t_plane = T * in_spatial;
    float acc = float(b[oc]);

    for (uint32_t ic = 0; ic < 48; ++ic) {
        uint32_t xb = ic * in_t_plane + t * in_spatial;
        uint32_t wb = (oc * 48 + ic) * 4;
        for (uint32_t kh = 0; kh < 2; ++kh) {
            for (uint32_t kw = 0; kw < 2; ++kw) {
                float xv = float(x[xb + (ph * 2 + kh) * Wlat + (pw * 2 + kw)]);
                float wv = float(w[wb + kh * 2 + kw]);
                acc += xv * wv;
            }
        }
    }
    y[tok * Cout + oc] = half(acc);
}

// ReCaVSR output unpatchify + one-step latent prediction:
//   result = noise - unpatchify(proj_out)
// pred_tokens: [T*Hp*Wp, 4*C] half (C=48, 2x2 spatial patch => 192)
// noise:       [C, T, Hlat, Wlat] float
// out_latent:  [C, T, Hlat, Wlat] float
kernel void unpatchify_noise_sub_f32(
    device const half*  pred_tokens [[buffer(0)]],
    device const float* noise       [[buffer(1)]],
    device float*       out_latent  [[buffer(2)]],
    constant uint32_t&  T           [[buffer(3)]],
    constant uint32_t&  Hp          [[buffer(4)]],
    constant uint32_t&  Wp          [[buffer(5)]],
    constant uint32_t&  C           [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]] // (w_lat, h_lat, c * T + t)
) {
    uint32_t Hlat = Hp * 2;
    uint32_t Wlat = Wp * 2;
    uint32_t w = gid.x;
    uint32_t h = gid.y;
    uint32_t z = gid.z;
    uint32_t t = z % T;
    uint32_t c = z / T;
    if (w >= Wlat || h >= Hlat || c >= C) return;

    uint32_t pw = w >> 1;
    uint32_t ph = h >> 1;
    uint32_t kw = w & 1;
    uint32_t kh = h & 1;

    uint32_t tok = (t * Hp + ph) * Wp + pw;
    uint32_t feat_dim = C * 4;
    // permute(0, 7, 1, 4, 2, 5, 3, 6) with pt=1, ph=2, pw=2 -> index ((kh*2 + kw)*C + c)
    uint32_t feat = (kh * 2 + kw) * C + c;
    uint32_t lat_idx = ((c * T + t) * Hlat + h) * Wlat + w;
    out_latent[lat_idx] = noise[lat_idx] - float(pred_tokens[tok * feat_dim + feat]);
}

// Chunked im2col for Causal Conv3d (kernel = 4x3x3, pad_h = 1, pad_w = 1):
// Input  x:   [Cin, Tin, Hin, Win] half
// Output col: [m_count, Cin * 36] half (for output spatial-temporal tokens [m_offset, m_offset + m_count))
kernel void im2col_causal_k4x3x3_f16(
    device const half* x        [[buffer(0)]],
    device half*       col      [[buffer(1)]],
    constant uint32_t& Cin      [[buffer(2)]],
    constant uint32_t& Tin      [[buffer(3)]],
    constant uint32_t& Hin      [[buffer(4)]],
    constant uint32_t& Win      [[buffer(5)]],
    constant uint32_t& Tout     [[buffer(6)]],
    constant uint32_t& Hout     [[buffer(7)]],
    constant uint32_t& Wout     [[buffer(8)]],
    constant uint32_t& t_stride [[buffer(9)]],
    constant uint32_t& s_stride [[buffer(10)]],
    constant uint32_t& m_offset [[buffer(11)]],
    constant uint32_t& m_count  [[buffer(12)]],
    uint2 gid [[thread_position_in_grid]] // (k_idx, m_local)
) {
    uint32_t K = Cin * 36;
    uint32_t k_idx = gid.x;
    uint32_t m_local = gid.y;
    if (k_idx >= K || m_local >= m_count) return;

    uint32_t m = m_offset + m_local;
    uint32_t HWout = Hout * Wout;
    uint32_t ow = m % Wout;
    uint32_t oh = (m / Wout) % Hout;
    uint32_t ot = m / HWout;
    if (ot >= Tout) {
        col[m_local * K + k_idx] = half(0.0h);
        return;
    }

    uint32_t ic = k_idx / 36;
    uint32_t rem = k_idx % 36;
    uint32_t kt = rem / 9;
    uint32_t rem2 = rem % 9;
    uint32_t kh = rem2 / 3;
    uint32_t kw = rem2 % 3;

    int it = int(ot * t_stride) + int(kt) - 3;
    if (it < 0) it = 0; // Wan causal replicate frame 0
    int ih = int(oh * s_stride + kh) - 1;
    int iw = int(ow * s_stride + kw) - 1;

    half val = half(0.0h);
    if (it < int(Tin) && ih >= 0 && ih < int(Hin) && iw >= 0 && iw < int(Win)) {
        uint32_t idx = ((ic * Tin + uint32_t(it)) * Hin + uint32_t(ih)) * Win + uint32_t(iw);
        val = x[idx];
    }
    col[m_local * K + k_idx] = val;
}

// Scatter chunked [m_count, C] half -> [C, M_total] half at columns [m_offset, m_offset + m_count)
kernel void scatter_mc_to_cm_f16(
    device const half* in       [[buffer(0)]],
    device half*       out      [[buffer(1)]],
    constant uint32_t& C        [[buffer(2)]],
    constant uint32_t& M_total  [[buffer(3)]],
    constant uint32_t& m_offset [[buffer(4)]],
    constant uint32_t& m_count  [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]] // (c, m_local)
) {
    if (gid.x >= C || gid.y >= m_count) return;
    out[gid.x * M_total + (m_offset + gid.y)] = in[gid.y * C + gid.x];
}

// ReCaVSR paired local spatial self-attention (supports 22x40 window + current bidirectional planes).
// Optimized with Q register preload, simd_sum reduction, and rmax + 32 lazy online softmax.
// Q, K, V, O: [T * H * W, num_heads, head_dim] half (contiguous token-major)
// One threadgroup per (token, head). Recommended threadsPerThreadgroup = 32 (1 simdgroup).
kernel void paired_local_attn_f16(
    device const half* Q         [[buffer(0)]],
    device const half* K         [[buffer(1)]],
    device const half* V         [[buffer(2)]],
    device half*       O         [[buffer(3)]],
    constant uint32_t& T         [[buffer(4)]],
    constant uint32_t& H         [[buffer(5)]],
    constant uint32_t& W         [[buffer(6)]],
    constant uint32_t& num_heads [[buffer(7)]],
    constant uint32_t& head_dim  [[buffer(8)]],
    constant uint32_t& win_h     [[buffer(9)]],
    constant uint32_t& win_w     [[buffer(10)]],
    constant float&    scale     [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint tcnt [[threads_per_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint32_t HW = H * W;
    uint32_t tokens = T * HW;
    uint32_t q_tok = tgid % tokens;
    uint32_t h = tgid / tokens;
    if (h >= num_heads) return;

    uint32_t qy = (q_tok % HW) / W;
    uint32_t qx = (q_tok % HW) % W;

    uint32_t wh = min(win_h, H);
    uint32_t ww = min(win_w, W);
    uint32_t top = min(max(int(qy) - int(wh / 2), 0), int(H - wh));
    uint32_t left = min(max(int(qx) - int(ww / 2), 0), int(W - ww));

    device const half* q_ptr = Q + (q_tok * num_heads + h) * head_dim;
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t n_slots = 0;
    for (uint32_t d = tid; d < head_dim; d += tcnt) {
        q_reg[n_slots++] = float(q_ptr[d]);
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float rmax = -INFINITY;
    float l_run = 0.0f;
    const float scale_log2 = scale * 1.4426950408889634f;
    threadgroup float sg_part[4];

    for (uint32_t kt = 0; kt < T; ++kt) {
        for (uint32_t ky = top; ky < top + wh; ++ky) {
            for (uint32_t kx = left; kx < left + ww; ++kx) {
                uint32_t k_tok = kt * HW + ky * W + kx;
                device const half* k_ptr = K + (k_tok * num_heads + h) * head_dim;
                float partial = 0.0f;
                for (uint32_t s = 0, d = tid; d < head_dim; d += tcnt, ++s) {
                    partial += q_reg[s] * float(k_ptr[d]);
                }

                float dot = simd_sum(partial);
                if (tcnt > 32) {
                    if (lane == 0) sg_part[sgid] = dot;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint n_sg = tcnt >> 5;
                    float total = 0.0f;
                    for (uint g = 0; g < n_sg; ++g) total += sg_part[g];
                    dot = total;
                }

                float s_log2 = dot * scale_log2;
                if (s_log2 > rmax) {
                    float new_rmax = s_log2 + 32.0f;
                    float alpha = (rmax == -INFINITY) ? 0.0f : exp2(rmax - new_rmax);
                    l_run *= alpha;
                    for (uint32_t s = 0; s < n_slots; ++s) acc[s] *= alpha;
                    rmax = new_rmax;
                }
                float p = exp2(s_log2 - rmax);
                l_run += p;

                device const half* v_ptr = V + (k_tok * num_heads + h) * head_dim;
                for (uint32_t s = 0, d = tid; d < head_dim; d += tcnt, ++s) {
                    acc[s] += p * float(v_ptr[d]);
                }
            }
        }
    }

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    device half* o_ptr = O + (q_tok * num_heads + h) * head_dim;
    for (uint32_t s = 0, d = tid; d < head_dim; d += tcnt, ++s) {
        o_ptr[d] = half(acc[s] * inv_l);
    }
}

// Affine LayerNorm (used by DiT norm2 before cross-attention)
kernel void layernorm_affine_f16(
    device const half* x      [[buffer(0)]],
    device const half* weight [[buffer(1)]],
    device const half* bias   [[buffer(2)]],
    device half*       out    [[buffer(3)]],
    constant uint32_t& D      [[buffer(4)]],
    constant float&    eps    [[buffer(5)]],
    uint row                  [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint tcount               [[threads_per_threadgroup]]
) {
    threadgroup float p_sum[256];
    threadgroup float p_sq[256];
    uint32_t base = row * D;
    float sum = 0.0f, sum_sq = 0.0f;
    for (uint32_t i = tid; i < D; i += tcount) {
        float v = float(x[base + i]);
        sum += v;
        sum_sq += v * v;
    }
    p_sum[tid] = sum;
    p_sq[tid] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tcount >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            p_sum[tid] += p_sum[tid + stride];
            p_sq[tid] += p_sq[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = p_sum[0] / float(D);
    float var = max(0.0f, p_sq[0] / float(D) - mean * mean);
    float inv_std = rsqrt(var + eps);
    for (uint32_t i = tid; i < D; i += tcount) {
        float n = (float(x[base + i]) - mean) * inv_std;
        out[base + i] = half(n * float(weight[i]) + float(bias[i]));
    }
}

// Wan2.2 DiT 3D RoPE (head_dim=128: temporal=44 [22 pairs], height=42 [21 pairs], width=42 [21 pairs])
// Matches recavsr_infer/runtime/rope.py with theta=10000.0
// x: [T * H * W, num_heads, 128] half (in-place)
kernel void dit_apply_rope_3d_f16(
    device half*       x       [[buffer(0)]],
    constant uint32_t& t_start [[buffer(1)]],
    constant uint32_t& T       [[buffer(2)]],
    constant uint32_t& H       [[buffer(3)]],
    constant uint32_t& W       [[buffer(4)]],
    constant uint32_t& heads   [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]] // (head, tok)
) {
    uint32_t h_idx = gid.x;
    uint32_t tok = gid.y;
    uint32_t tokens = T * H * W;
    if (h_idx >= heads || tok >= tokens) return;

    uint32_t x_pos = tok % W;
    uint32_t y_pos = (tok / W) % H;
    uint32_t t_pos = t_start + (tok / (H * W));

    device half* v = x + (tok * heads + h_idx) * 128;

    // Temporal: 22 pairs -> dims [0..43]
    for (uint32_t i = 0; i < 22; ++i) {
        float freq = 1.0f / pow(10000.0f, float(2 * i) / 44.0f);
        float ang = float(t_pos) * freq;
        float c = cos(ang), s = sin(ang);
        float a = float(v[i * 2]), b = float(v[i * 2 + 1]);
        v[i * 2]     = half(a * c - b * s);
        v[i * 2 + 1] = half(a * s + b * c);
    }
    // Height: 21 pairs -> dims [44..85]
    for (uint32_t i = 0; i < 21; ++i) {
        float freq = 1.0f / pow(10000.0f, float(2 * i) / 42.0f);
        float ang = float(y_pos) * freq;
        float c = cos(ang), s = sin(ang);
        uint32_t off = 44 + i * 2;
        float a = float(v[off]), b = float(v[off + 1]);
        v[off]     = half(a * c - b * s);
        v[off + 1] = half(a * s + b * c);
    }
    // Width: 21 pairs -> dims [86..127]
    for (uint32_t i = 0; i < 21; ++i) {
        float freq = 1.0f / pow(10000.0f, float(2 * i) / 42.0f);
        float ang = float(x_pos) * freq;
        float c = cos(ang), s = sin(ang);
        uint32_t off = 86 + i * 2;
        float a = float(v[off]), b = float(v[off + 1]);
        v[off]     = half(a * c - b * s);
        v[off + 1] = half(a * s + b * c);
    }
}

// Transpose [C, T*H*W] half -> [T*H*W, C] half (for LQ4xProj output projection)
kernel void ct_to_tc_f16(
    device const half* in  [[buffer(0)]],
    device half*       out [[buffer(1)]],
    constant uint32_t& C   [[buffer(2)]],
    constant uint32_t& S   [[buffer(3)]], // T * H * W
    uint2 gid [[thread_position_in_grid]] // (c, s)
) {
    if (gid.x >= C || gid.y >= S) return;
    out[gid.y * C + gid.x] = in[gid.x * S + gid.y];
}
