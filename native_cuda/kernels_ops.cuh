#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// =============================================================================
// LQ4xProj, Patch Embedding, Unpatch, KV Cache Commit, and FlashDecoder Ops
// =============================================================================

// Convert uint8 RGB [T, H, W, 3] -> normalized float/bf16 [T, 3, H, W] in [-1, 1]
// Also produce pixel-unshuffled [T, 768, H/16, W/16] directly for LQ conv1!
__global__ void k_rgb_u8_to_unshuffle16_bf16(
    const uint8_t* __restrict__ rgb,  // [T, H, W, 3]
    __nv_bfloat16* __restrict__ out,  // [T, H16, W16, 768] (channels last for direct im2col!)
    int T, int H, int W)
{
    int H16 = H / 16;
    int W16 = W / 16;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * H16 * W16 * 768;
    if (idx >= total) return;
    int c_pack = (int)(idx % 768);
    int64_t tmp = idx / 768;
    int x16 = (int)(tmp % W16);
    tmp /= W16;
    int y16 = (int)(tmp % H16);
    int t = (int)(tmp / H16);

    // PyTorch pixel_unshuffle ordering: c * (16*16) + ph * 16 + pw
    int c = c_pack / 256;
    int rem = c_pack - c * 256;
    int ph = rem >> 4;
    int pw = rem & 15;
    int y = y16 * 16 + ph;
    int x = x16 * 16 + pw;
    uint8_t px = rgb[(((int64_t)t * H + y) * W + x) * 3 + c];
    float norm = (float)px / 127.5f - 1.0f;
    out[idx] = __float2bfloat16_rn(norm);
}

// Build im2col matrix for CausalConv3d with kernel (4, 3, 3), spatial padding (1, 1)
// Input layout: [T_in, H, W, C_in] (channels last!)
// History layout: [3, H, W, C_in] (or nullptr on first step -> replicate frame 0!)
// Output im2col layout: [T_out * OH * OW, C_in * 4 * 3 * 3]
// Matches PyTorch Conv3d weight reshaped as [C_out, C_in, 4, 3, 3] -> [C_out, C_in*36]
// Weight index: ((ci * 4 + kt) * 3 + kh) * 3 + kw
//
// Actually, to avoid transposing weight or reading strided C_in, we lay out im2col row as:
//   col = ((ci * 4 + kt) * 3 + kh) * 3 + kw
// Wait: C_in*36 can be large (768*36=27648, 2048*36=73728), so each thread handles one output element
// of the im2col matrix (or loops over ci with coalesced reads!).
__global__ void k_causal_conv3d_im2col_bf16(
    const __nv_bfloat16* __restrict__ x,      // [T_cur, H, W, C_in]
    const __nv_bfloat16* __restrict__ hist,   // [hist_len, H, W, C_in] or nullptr
    int hist_len,
    int seen_frames,
    __nv_bfloat16* __restrict__ col_out,      // [row_count, 36 * C_in]
    int row_offset,
    int T_cur, int H, int W, int C_in,
    int t_stride, int s_stride,
    int T_out, int OH, int OW)
{
    int64_t next_endpoint = ((seen_frames + t_stride - 1) / t_stride) * t_stride;
    int64_t out_idx = (int64_t)row_offset + (int64_t)blockIdx.x;
    int ox = (int)(out_idx % OW);
    int64_t tmp = out_idx / OW;
    int oy = (int)(tmp % OH);
    int ot = (int)(tmp / OH);

    int64_t t_end = next_endpoint + (int64_t)ot * t_stride;
    int64_t comb_start = seen_frames - hist_len;
    int64_t K_full = (int64_t)C_in * 36;
    __nv_bfloat16* dst = col_out + (int64_t)blockIdx.x * K_full;

    // Weight is packed as [C_out, 4, 3, 3, C_in], so dst[tap * C_in + ci] is 100% coalesced!
    for (int tap = 0; tap < 36; ++tap) {
        int kt = tap / 9;
        int rem = tap - kt * 9;
        int kh = rem / 3;
        int kw = rem - kh * 3;
        int iy = oy * s_stride + kh - 1;
        int ix = ox * s_stride + kw - 1;
        bool sp_ok = (iy >= 0 && iy < H && ix >= 0 && ix < W);

        __nv_bfloat16* dst_tap = dst + (int64_t)tap * C_in;
        if (sp_ok) {
            int64_t t_abs = t_end - 3 + kt;
            if (t_abs < 0) t_abs = 0;  // replicate frame 0!
            int64_t local_t = t_abs - comb_start;
            const __nv_bfloat16* src_base;
            if (local_t < hist_len && hist != nullptr) {
                src_base = hist + ((local_t * H + iy) * W + ix) * C_in;
            } else {
                int64_t xt = local_t - hist_len;
                src_base = x + ((xt * H + iy) * W + ix) * C_in;
            }
            for (int ci = threadIdx.x; ci < C_in; ci += blockDim.x) {
                dst_tap[ci] = src_base[ci];
            }
        } else {
            for (int ci = threadIdx.x; ci < C_in; ci += blockDim.x) {
                dst_tap[ci] = __float2bfloat16_rn(0.0f);
            }
        }
    }
}

// In-place SiLU activation for FlashDecoder spatial_projection
__global__ void k_silu_inplace_bf16(__nv_bfloat16* __restrict__ x, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = __bfloat162float(x[i]);
    x[i] = __float2bfloat16_rn(v / (1.0f + expf(-v)));
}

// In-place add BF16: dst += src
__global__ void k_add_inplace_bf16(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}

// Exact FP32 Linear for small proj_out [M, 192] = [M, 3072] @ [192, 3072]^T + bias[192]
__global__ void k_proj_out_unpatch_residual_f32(
    const __nv_bfloat16* __restrict__ norm_h,  // [M, 3072] bf16
    const float* __restrict__ weight,          // [192, 3072] f32
    const float* __restrict__ bias,            // [192] f32
    const float* __restrict__ noise,           // [48, T, LH, LW] f32
    float* __restrict__ result,                // [48, T, LH, LW] f32
    __nv_bfloat16* __restrict__ recycle,       // [48, 2, LH, LW] bf16
    int M, int T, int LH, int LW)
{
    int row = blockIdx.x;
    int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= M || col >= 192) return;
    const __nv_bfloat16* hr = norm_h + (int64_t)row * 3072;
    const float* wr = weight + (int64_t)col * 3072;
    float acc = bias[col];
    for (int k = 0; k < 3072; ++k) {
        acc += __bfloat162float(hr[k]) * wr[k];
    }
    int TH = LH / 2, TW = LW / 2;
    int x = row % TW;
    int tmp = row / TW;
    int y = tmp % TH;
    int t = tmp / TH;
    int c = col % 48;
    int pw = (col / 48) & 1;
    int ph = (col / 96) & 1;
    int64_t out_idx = (((int64_t)c * T + t) * LH + (y * 2 + ph)) * LW + (x * 2 + pw);
    float val = noise[out_idx] - acc;
    result[out_idx] = val;
    if (t >= T - 2) {
        int rt = t - (T - 2);
        int64_t rec_idx = (((int64_t)c * 2 + rt) * LH + (y * 2 + ph)) * LW + (x * 2 + pw);
        recycle[rec_idx] = __float2bfloat16_rn(val);
    }
}

// Fast ChannelRMSNorm3d + SiLU on [N_tok, C] (channels last!)
__global__ void k_rmsnorm_silu_bf16(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int C, float eps)
{
    int row = blockIdx.x;
    const __nv_bfloat16* xr = x + (int64_t)row * C;
    __nv_bfloat16* orow = out + (int64_t)row * C;
    __shared__ float s_sq[32];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = blockDim.x >> 5;

    float sq = 0.0f;
    for (int i = tid; i < C; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, off);
    if (lane == 0) s_sq[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float bq = (lane < nwarps) ? s_sq[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) bq += __shfl_xor_sync(0xffffffff, bq, off);
        if (lane == 0) s_sq[0] = rsqrtf(bq / (float)C + eps);
    }
    __syncthreads();
    float inv_rms = s_sq[0];
    for (int i = tid; i < C; i += blockDim.x) {
        float v = __bfloat162float(xr[i]) * inv_rms * weight[i];
        v = __bfloat162float(__float2bfloat16_rn(v));
        v = v / (1.0f + expf(-v));  // SiLU
        orow[i] = __float2bfloat16_rn(v);
    }
}

// Extract patch [1, 48, T, 60, 80] -> [T*30*40, 192] (order: c * 4 + ph * 2 + pw)
__global__ void k_patchify_latent_bf16(
    const float* __restrict__ lat,       // [48, T, 60, 80] f32 (or bf16)
    __nv_bfloat16* __restrict__ out,     // [T * 30 * 40, 192] bf16
    int T, int LH, int LW)
{
    int TH = LH / 2;
    int TW = LW / 2;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * TH * TW * 192;
    if (idx >= total) return;
    int k = (int)(idx % 192);
    int64_t tmp = idx / 192;
    int x = (int)(tmp % TW);
    tmp /= TW;
    int y = (int)(tmp % TH);
    int t = (int)(tmp / TH);

    int c = k >> 2;
    int ph = (k >> 1) & 1;
    int pw = k & 1;
    float v = lat[(((int64_t)c * T + t) * LH + (y * 2 + ph)) * LW + (x * 2 + pw)];
    out[idx] = __float2bfloat16_rn(v);
}

__global__ void k_patchify_latent_from_bf16(
    const __nv_bfloat16* __restrict__ lat, // [48, T, 60, 80] bf16
    __nv_bfloat16* __restrict__ out,       // [T * 30 * 40, 192] bf16
    int T, int LH, int LW)
{
    int TH = LH / 2;
    int TW = LW / 2;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * TH * TW * 192;
    if (idx >= total) return;
    int k = (int)(idx % 192);
    int64_t tmp = idx / 192;
    int x = (int)(tmp % TW);
    tmp /= TW;
    int y = (int)(tmp % TH);
    int t = (int)(tmp / TH);

    int c = k >> 2;
    int ph = (k >> 1) & 1;
    int pw = k & 1;
    out[idx] = lat[(((int64_t)c * T + t) * LH + (y * 2 + ph)) * LW + (x * 2 + pw)];
}

// Add three BF16 arrays: h = a + b + c
__global__ void k_add3_bf16(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ c,
    __nv_bfloat16* __restrict__ out,
    int64_t n)
{
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __float2bfloat16_rn(__bfloat162float(a[i]) + __bfloat162float(b[i]) + __bfloat162float(c[i]));
}

// Unpatch projection [T * 30 * 40, 192] bf16 (or f32) -> result[48, T, 60, 80] = noise - pred
// Also save last 2 latent frames to recycle[48, 2, 60, 80] bf16
__global__ void k_unpatch_residual_f32(
    const __nv_bfloat16* __restrict__ pred,  // [T * 30 * 40, 192]
    const float* __restrict__ noise,         // [48, T, 60, 80]
    float* __restrict__ result,              // [48, T, 60, 80]
    __nv_bfloat16* __restrict__ recycle,     // [48, 2, 60, 80]
    int T, int LH, int LW)
{
    int TH = LH / 2;
    int TW = LW / 2;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * TH * TW * 192;
    if (idx >= total) return;
    int k = (int)(idx % 192);
    int64_t tmp = idx / 192;
    int x = (int)(tmp % TW);
    tmp /= TW;
    int y = (int)(tmp % TH);
    int t = (int)(tmp / TH);

    int c = k >> 2;
    int ph = (k >> 1) & 1;
    int pw = k & 1;
    int64_t out_idx = (((int64_t)c * T + t) * LH + (y * 2 + ph)) * LW + (x * 2 + pw);
    float val = noise[out_idx] - __bfloat162float(pred[idx]);
    result[out_idx] = val;
    if (t >= T - 2) {
        int rt = t - (T - 2);
        int64_t rec_idx = (((int64_t)c * 2 + rt) * LH + (y * 2 + ph)) * LW + (x * 2 + pw);
        recycle[rec_idx] = __float2bfloat16_rn(val);
    }
}

// Denormalize 1 latent frame from [48, T_blk, 60, 80] f32 -> [60*80, 48] bf16
__global__ void k_denorm_latent_frame_bf16(
    const float* __restrict__ lat_blk,   // [48, T_blk, H, W]
    int T_blk, int t_idx,
    const float* __restrict__ mean,      // [48]
    const float* __restrict__ std_v,     // [48]
    __nv_bfloat16* __restrict__ out,     // [H*W, 48]
    int H, int W)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)H * W * 48;
    if (idx >= total) return;
    int c = (int)(idx % 48);
    int64_t hw = idx / 48;
    int y = (int)(hw / W);
    int x = (int)(hw - (int64_t)y * W);
    float v = lat_blk[(((int64_t)c * T_blk + t_idx) * H + y) * W + x];
    // PyTorch: raw = latents.to(bf16) * std_bf16 + mean_bf16
    v = __bfloat162float(__float2bfloat16_rn(v));
    float s = __bfloat162float(__float2bfloat16_rn(std_v[c]));
    float m = __bfloat162float(__float2bfloat16_rn(mean[c]));
    out[idx] = __float2bfloat16_rn(v * s + m);
}

// SwiGLU: out = silu(gate) * up
__global__ void k_swiglu_bf16(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int64_t n)
{
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = __bfloat162float(gate[i]);
    float u = __bfloat162float(up[i]);
    float sg = g / (1.0f + expf(-g));
    out[i] = __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(sg)) * u);
}

// FlashDecoder LR grouping:
// feat: [frames_eff, H*W, 48] -> grouped_early [H*W, 192] (order: t*48 + c)
__global__ void k_fd_group_lr_early_bf16(
    const __nv_bfloat16* __restrict__ feat,  // [4, H*W, 48]
    __nv_bfloat16* __restrict__ out,         // [H*W, 192]
    int HW)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)HW * 192;
    if (idx >= total) return;
    int k = (int)(idx % 192);
    int hw = (int)(idx / 192);
    int t = k / 48;
    int c = k - t * 48;
    out[idx] = feat[((int64_t)t * HW + hw) * 48 + c];
}

// FlashDecoder temporal_projection permute:
// [H*W, 4*512] -> [4*H*W, 512]
__global__ void k_fd_temporal_permute_bf16(
    const __nv_bfloat16* __restrict__ in,   // [HW, 4, 512]
    __nv_bfloat16* __restrict__ out,        // [4, HW, 512]
    int HW, int D)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)4 * HW * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    int64_t tmp = idx / D;
    int hw = (int)(tmp % HW);
    int t = (int)(tmp / HW);
    out[idx] = in[((int64_t)hw * 4 + t) * D + d];
}

// FlashDecoder final pixel_shuffle (factor=16) + clamp(-1,1) + uint8 RGB
// in: [4, LH, LW, 3*256] -> out_rgb: [T_emit, LH*16, LW*16, 3]
// first=true: emit only t=3 (1 frame); first=false: emit t=0..3 (4 frames)
__global__ void k_fd_pixel_shuffle_u8(
    const __nv_bfloat16* __restrict__ in,
    uint8_t* __restrict__ out_rgb,
    int LH, int LW, bool first)
{
    int OH = LH * 16;
    int OW = LW * 16;
    int T_emit = first ? 1 : 4;
    int t_offset = first ? 3 : 0;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T_emit * OH * OW * 3;
    if (idx >= total) return;
    int c = (int)(idx % 3);
    int64_t tmp = idx / 3;
    int x = (int)(tmp % OW);
    tmp /= OW;
    int y = (int)(tmp % OH);
    int te = (int)(tmp / OH);

    int t = te + t_offset;
    int ly = y >> 4, ph = y & 15;
    int lx = x >> 4, pw = x & 15;
    int ch = c * 256 + ph * 16 + pw;
    float v = __bfloat162float(in[(((int64_t)t * LH + ly) * LW + lx) * 768 + ch]);
    v = fminf(fmaxf(v, -1.0f), 1.0f);
    int u = __float2int_rn((v + 1.0f) * 127.5f);
    u = min(max(u, 0), 255);
    out_rgb[idx] = (uint8_t)u;
}
