#include <metal_stdlib>
using namespace metal;

// Unshuffle one RGB uint8 frame [H*16, W*16, 3] into [H*W, 768] half in [-1, 1]
// Matches FlashDecoder lr_stem input layout: (c * 16 + ph) * 16 + pw.
kernel void fdec_lr_patch_unshuffle_u8_f16(
    device const uchar* rgb_in [[buffer(0)]],
    device half*        out    [[buffer(1)]],
    constant uint32_t&  H      [[buffer(2)]],
    constant uint32_t&  W      [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]] // (w_lat, h_lat)
) {
    uint32_t x = gid.x;
    uint32_t y = gid.y;
    if (x >= W || y >= H) return;

    uint32_t full_w = W * 16;
    uint32_t tok = y * W + x;
    device half* dst = out + tok * 768;

    for (uint32_t c = 0; c < 3; ++c) {
        for (uint32_t ph = 0; ph < 16; ++ph) {
            uint32_t py = y * 16 + ph;
            for (uint32_t pw = 0; pw < 16; ++pw) {
                uint32_t px = x * 16 + pw;
                uchar u = rgb_in[(py * full_w + px) * 3 + c];
                dst[(c * 16 + ph) * 16 + pw] = half(float(u) / 127.5f - 1.0f);
            }
        }
    }
}

// PixelShuffle(16) from FlashDecoder spatial_projection output [H*W, 768] half
// into RGB uint8 [H*16, W*16, 3] clamped to [-1, 1].
kernel void fdec_pixel_shuffle_to_u8(
    device const half*  in_feat [[buffer(0)]],
    device uchar*       rgb_out [[buffer(1)]],
    constant uint32_t&  H       [[buffer(2)]],
    constant uint32_t&  W       [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]] // (px, py)
) {
    uint32_t full_w = W * 16;
    uint32_t full_h = H * 16;
    uint32_t px = gid.x;
    uint32_t py = gid.y;
    if (px >= full_w || py >= full_h) return;

    uint32_t lx = px >> 4;
    uint32_t ly = py >> 4;
    uint32_t pw = px & 15;
    uint32_t ph = py & 15;
    uint32_t tok = ly * W + lx;
    device const half* src = in_feat + tok * 768;

    uint32_t out_idx = (py * full_w + px) * 3;
    for (uint32_t c = 0; c < 3; ++c) {
        float v = float(src[(c * 16 + ph) * 16 + pw]);
        v = clamp(v, -1.0f, 1.0f);
        rgb_out[out_idx + c] = uchar(clamp(round((v + 1.0f) * 127.5f), 0.0f, 255.0f));
    }
}

// Per-head RMSNorm over head_dim (e.g. FlashDecoder key_norm / value_norm with head_dim=64)
// x: [tokens * num_heads, head_dim] half, weight: [head_dim] half
kernel void rmsnorm_per_head_f16(
    device half*       x        [[buffer(0)]],
    device const half* weight   [[buffer(1)]],
    constant uint32_t& rows     [[buffer(2)]],
    constant uint32_t& head_dim [[buffer(3)]],
    constant float&    eps      [[buffer(4)]],
    uint row [[thread_position_in_grid]]
) {
    if (row >= rows) return;
    device half* ptr = x + row * head_dim;
    float sum_sq = 0.0f;
    for (uint32_t d = 0; d < head_dim; ++d) {
        float v = float(ptr[d]);
        sum_sq += v * v;
    }
    float inv_rms = rsqrt(sum_sq / float(head_dim) + eps);
    for (uint32_t d = 0; d < head_dim; ++d) {
        ptr[d] = half(float(ptr[d]) * inv_rms * float(weight[d]));
    }
}

// Apply FlashDecoder 3D RoPE using precomputed inv_freq buffers:
//   temporal_inv_freq: [8]  -> 16 dims (pairs 0..7)
//   height_inv_freq:   [12] -> 24 dims (pairs 8..19)
//   width_inv_freq:    [12] -> 24 dims (pairs 20..31)
// Total head_dim = 64.
// x: [T * H * W, num_heads, 64] half (in-place)
kernel void fdec_apply_rope_3d_f16(
    device half*       x       [[buffer(0)]],
    device const half* t_freq  [[buffer(1)]],
    device const half* h_freq  [[buffer(2)]],
    device const half* w_freq  [[buffer(3)]],
    constant uint32_t& t_start [[buffer(4)]],
    constant uint32_t& T       [[buffer(5)]],
    constant uint32_t& H       [[buffer(6)]],
    constant uint32_t& W       [[buffer(7)]],
    constant uint32_t& heads   [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]] // (head, token_idx)
) {
    uint32_t h_idx = gid.x;
    uint32_t tok = gid.y;
    uint32_t tokens = T * H * W;
    if (h_idx >= heads || tok >= tokens) return;

    uint32_t x_pos = tok % W;
    uint32_t y_pos = (tok / W) % H;
    uint32_t t_pos = t_start + (tok / (H * W));

    device half* v = x + (tok * heads + h_idx) * 64;

    // Temporal: 8 pairs -> dims [0..15]
    for (uint32_t i = 0; i < 8; ++i) {
        float ang = float(t_pos) * float(t_freq[i]);
        float c = cos(ang), s = sin(ang);
        float a = float(v[i * 2]), b = float(v[i * 2 + 1]);
        v[i * 2]     = half(a * c - b * s);
        v[i * 2 + 1] = half(a * s + b * c);
    }
    // Height: 12 pairs -> dims [16..39]
    for (uint32_t i = 0; i < 12; ++i) {
        float ang = float(y_pos) * float(h_freq[i]);
        float c = cos(ang), s = sin(ang);
        uint32_t off = 16 + i * 2;
        float a = float(v[off]), b = float(v[off + 1]);
        v[off]     = half(a * c - b * s);
        v[off + 1] = half(a * s + b * c);
    }
    // Width: 12 pairs -> dims [40..63]
    for (uint32_t i = 0; i < 12; ++i) {
        float ang = float(x_pos) * float(w_freq[i]);
        float c = cos(ang), s = sin(ang);
        uint32_t off = 40 + i * 2;
        float a = float(v[off]), b = float(v[off + 1]);
        v[off]     = half(a * c - b * s);
        v[off + 1] = half(a * s + b * c);
    }
}

// Denormalize Wan2.2 latent from DiT space to FlashDecoder space:
//   out = latent * std + mean
// latent: [48, T, H, W] float -> out: [T*H*W, 48] half (token-major for latent_projection)
kernel void wan_denorm_latent_to_fdec_f16(
    device const float* latent [[buffer(0)]],
    device const float* mean   [[buffer(1)]],
    device const float* std_v  [[buffer(2)]],
    device half*        out    [[buffer(3)]],
    constant uint32_t&  T      [[buffer(4)]],
    constant uint32_t&  H      [[buffer(5)]],
    constant uint32_t&  W      [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]] // (c, tok)
) {
    uint32_t c = gid.x;
    uint32_t tok = gid.y;
    uint32_t tokens = T * H * W;
    if (c >= 48 || tok >= tokens) return;

    uint32_t x = tok % W;
    uint32_t y = (tok / W) % H;
    uint32_t t = tok / (H * W);
    uint32_t src_idx = ((c * T + t) * H + y) * W + x;
    float v = latent[src_idx] * std_v[c] + mean[c];
    out[tok * 48 + c] = half(v);
}

static inline uint32_t philox_hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Deterministic Box-Muller Gaussian noise buffer filler on GPU for reproducible seed.
kernel void fill_randn_f32(
    device float*      out   [[buffer(0)]],
    constant uint32_t& count [[buffer(1)]],
    constant uint32_t& seed  [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint32_t i0 = gid * 2;
    if (i0 >= count) return;

    float u1 = max(1e-7f, float(philox_hash_u32(i0 ^ (seed * 0x9e3779b9u))) / 4294967296.0f);
    float u2 = float(philox_hash_u32((i0 + 1) ^ (seed * 0x85ebca6bu))) / 4294967296.0f;
    float r = sqrt(-2.0f * log(u1));
    float theta = 6.28318530718f * u2;
    out[i0] = r * cos(theta);
    if (i0 + 1 < count) out[i0 + 1] = r * sin(theta);
}

// Convert FP32 buffer to FP16 on GPU (avoids CPU roundtrip for noise buffer)
kernel void f32_to_f16(
    device const float* src   [[buffer(0)]],
    device half*        dst   [[buffer(1)]],
    constant uint32_t&  count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = half(src[gid]);
}

// Repeat [M, 48] half 4x along channel -> [M, 192] half for FlashDecoder lr_early_projection
kernel void fdec_repeat_lr48_to_192(
    device const half* src [[buffer(0)]],
    device half*       dst [[buffer(1)]],
    constant uint32_t& M   [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]] // (c192, m)
) {
    if (gid.x >= 192 || gid.y >= M) return;
    dst[gid.y * 192 + gid.x] = src[gid.y * 48 + (gid.x % 48)];
}

// Combine temporal_projection [M, 4*FD] + lr_late [M, FD] -> rh [4*M, FD]
kernel void fdec_temporal_add_lr_late(
    device const half* tp [[buffer(0)]],
    device const half* ll [[buffer(1)]],
    device half*       rh [[buffer(2)]],
    constant uint32_t& M  [[buffer(3)]],
    constant uint32_t& FD [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]] // (d, m, tf)
) {
    if (gid.x >= FD || gid.y >= M || gid.z >= 4) return;
    uint32_t d = gid.x, m = gid.y, tf = gid.z;
    float v = float(tp[m * (4 * FD) + tf * FD + d]) + float(ll[m * FD + d]);
    rh[(tf * M + m) * FD + d] = half(v);
}

// FlashDecoder-S local 24x24 windowed GQA attention (head_dim=64, 4 Q-heads per KV-head, T<=4).
// Matches PyTorch flashdecoder_wan22.py _local_attention:
//   dy in [-win_h/2, win_h/2), dx in [-win_w/2, win_w/2), clamped to [0, H) x [0, W).
// 1 threadgroup = 128 threads (4 simdgroups = 4 Q-heads sharing 1 KV-head) x all T frames,
// cooperatively caching 8 K/V keys in threadgroup memory (up to 16x K/V DRAM bandwidth reduction).
kernel void fdec_local_gqa_attn_f16(
    device const half* Q            [[buffer(0)]],
    device const half* K            [[buffer(1)]],
    device const half* V            [[buffer(2)]],
    device half*       O            [[buffer(3)]],
    constant uint32_t& T            [[buffer(4)]],
    constant uint32_t& H            [[buffer(5)]],
    constant uint32_t& W            [[buffer(6)]],
    constant uint32_t& num_heads    [[buffer(7)]],
    constant uint32_t& num_kv_heads [[buffer(8)]],
    constant uint32_t& win_h        [[buffer(9)]],
    constant uint32_t& win_w        [[buffer(10)]],
    constant float&    scale        [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint32_t HW = H * W;
    uint32_t q_sp = tgid % HW;
    uint32_t kvh = tgid / HW;
    if (kvh >= num_kv_heads) return;

    uint32_t gqa_ratio = num_heads / num_kv_heads; // 4 for FlashDecoder-S
    uint32_t h = kvh * gqa_ratio + sgid;
    bool active_head = (sgid < gqa_ratio && h < num_heads);

    uint32_t qy = q_sp / W;
    uint32_t qx = q_sp % W;

    int y0 = max(0, int(qy) - int(win_h >> 1));
    int y1 = min(int(H), int(qy) + int(win_h >> 1));
    int x0 = max(0, int(qx) - int(win_w >> 1));
    int x1 = min(int(W), int(qx) + int(win_w >> 1));
    uint32_t wy = uint32_t(max(0, y1 - y0));
    uint32_t wx = uint32_t(max(0, x1 - x0));
    uint32_t sp_keys = wy * wx;
    uint32_t total_keys = T * sp_keys;

    float q0[4], q1[4], acc0[4], acc1[4], rmax[4], l_run[4];
    for (uint32_t qt = 0; qt < T; ++qt) {
        if (active_head) {
            device const half* qp = Q + ((qt * HW + q_sp) * num_heads + h) * 64;
            q0[qt] = float(qp[lane]);
            q1[qt] = float(qp[lane + 32]);
        } else {
            q0[qt] = 0.0f;
            q1[qt] = 0.0f;
        }
        acc0[qt] = 0.0f;
        acc1[qt] = 0.0f;
        rmax[qt] = -INFINITY;
        l_run[qt] = 0.0f;
    }

    threadgroup half sh_k[8 * 64];
    threadgroup half sh_v[8 * 64];
    const float scale_log2 = scale * 1.4426950408889634f;

    const uint32_t j_load = tid >> 4;         // 0..7
    const uint32_t d4_load = (tid & 15u) << 2; // 0, 4, ..., 60

    for (uint32_t base = 0; base < total_keys; base += 8) {
        uint32_t n_k = min(8u, total_keys - base);
        if (j_load < n_k) {
            uint32_t idx = base + j_load;
            uint32_t kt = idx / sp_keys;
            uint32_t rem = idx % sp_keys;
            uint32_t ky = uint32_t(y0) + rem / wx;
            uint32_t kx = uint32_t(x0) + rem % wx;
            uint32_t k_tok = kt * HW + ky * W + kx;
            uint32_t kv_off = (k_tok * num_kv_heads + kvh) * 64 + d4_load;
            *reinterpret_cast<threadgroup half4*>(sh_k + j_load * 64 + d4_load) =
                *reinterpret_cast<device const half4*>(K + kv_off);
            *reinterpret_cast<threadgroup half4*>(sh_v + j_load * 64 + d4_load) =
                *reinterpret_cast<device const half4*>(V + kv_off);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_head) {
            for (uint32_t j = 0; j < n_k; ++j) {
                float k0 = float(sh_k[j * 64 + lane]);
                float k1 = float(sh_k[j * 64 + lane + 32]);
                float v0 = float(sh_v[j * 64 + lane]);
                float v1 = float(sh_v[j * 64 + lane + 32]);
                for (uint32_t qt = 0; qt < T; ++qt) {
                    float dot = simd_sum(q0[qt] * k0 + q1[qt] * k1);
                    float s_log2 = dot * scale_log2;
                    if (s_log2 > rmax[qt]) {
                        float new_rmax = s_log2 + 32.0f;
                        float alpha = (rmax[qt] == -INFINITY) ? 0.0f : exp2(rmax[qt] - new_rmax);
                        l_run[qt] *= alpha;
                        acc0[qt] *= alpha;
                        acc1[qt] *= alpha;
                        rmax[qt] = new_rmax;
                    }
                    float p = exp2(s_log2 - rmax[qt]);
                    l_run[qt] += p;
                    acc0[qt] += p * v0;
                    acc1[qt] += p * v1;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_head) {
        for (uint32_t qt = 0; qt < T; ++qt) {
            float inv_l = (l_run[qt] > 0.0f) ? (1.0f / l_run[qt]) : 0.0f;
            device half* op = O + ((qt * HW + q_sp) * num_heads + h) * 64;
            op[lane]      = half(acc0[qt] * inv_l);
            op[lane + 32] = half(acc1[qt] * inv_l);
        }
    }
}
