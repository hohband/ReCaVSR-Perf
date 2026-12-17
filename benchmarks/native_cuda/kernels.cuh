// Elementwise / reduction / layout kernels for the native ReCaVSR executor.
#pragma once
#include "native_common.cuh"

// ---------------------------------------------------------------------------
// B1 geometry constants
// ---------------------------------------------------------------------------
constexpr int IN_H = 240, IN_W = 320, IN_C = 3;
constexpr int OUT_H = 960, OUT_W = 1280;
constexpr int LAT_H = 60, LAT_W = 80, LAT_SPAN = LAT_H * LAT_W; // 4800
constexpr int TOK_H = 30, TOK_W = 40, TOK_SPAN = TOK_H * TOK_W; // 1200
constexpr int PREFIX_LATENT = 6, BODY_LATENT = 2;
constexpr int PREFIX_RGB = 21, BODY_RGB = 8, TOTAL_RGB = 61;
constexpr int DIT_HEADS = 24, DIT_DIM = 3072, DIT_HDIM = 128, DIT_FFN = 14336;
constexpr int DIT_LAYERS = 30;
constexpr int DIT_WINDOW_H = 22, DIT_WINDOW_W = 40;
constexpr int FLASH_DIM = 512, FLASH_HEADS = 8, FLASH_KV_HEADS = 2, FLASH_HDIM = 64;
constexpr int FLASH_FFN = 2048, FLASH_DEPTH = 12, FLASH_REFINE = 2;
constexpr int FLASH_LATENT_CH = 48;
constexpr int FLASH_WINDOW = 24;

// ---------------------------------------------------------------------------
// Resize (4x linear, cv2-compatible rounding) + normalize + 16x pixel unshuffle
// Output layout: [frame][60][80][768] BF16 with channel index c*256 + ph*16 + pw.
// ---------------------------------------------------------------------------
__global__ void resize_unshuffle_kernel(const uint8_t* __restrict__ raw,
                                        int raw_start, int valid_count,
                                        int dst_frame_offset, int n_frames,
                                        float inv_scale_y, float inv_scale_x,
                                        int in_h, int in_w,
                                        bf16* __restrict__ out) {
    int token = blockIdx.x;
    int frame = token / (LAT_H * LAT_W);
    if (frame >= n_frames) return;
    int rem = token - frame * (LAT_H * LAT_W);
    int h = rem / LAT_W;
    int w = rem - h * LAT_W;
    int src_frame = raw_start + min(frame, max(valid_count - 1, 0));
    const uint8_t* src = raw + (size_t)src_frame * in_h * in_w * 3;
    bf16* dst = out + (size_t)(dst_frame_offset + frame) * LAT_SPAN * 768 + (size_t)(h * LAT_W + w) * 768;
    for (int ch = threadIdx.x; ch < 768; ch += blockDim.x) {
        int c = ch >> 8;
        int r = ch & 255;
        int ph = r >> 4;
        int pw = r & 15;
        int Y = h * 16 + ph;
        int X = w * 16 + pw;
        float fy = (Y + 0.5f) * inv_scale_y - 0.5f;
        float fx = (X + 0.5f) * inv_scale_x - 0.5f;
        fy = fminf(fmaxf(fy, 0.f), (float)(in_h - 1));
        fx = fminf(fmaxf(fx, 0.f), (float)(in_w - 1));
        int y0 = (int)floorf(fy), x0 = (int)floorf(fx);
        float ay = fy - y0, ax = fx - x0;
        int y1 = min(y0 + 1, in_h - 1);
        int x1 = min(x0 + 1, in_w - 1);
        const uint8_t* p00 = src + ((size_t)y0 * in_w + x0) * 3 + c;
        const uint8_t* p01 = src + ((size_t)y0 * in_w + x1) * 3 + c;
        const uint8_t* p10 = src + ((size_t)y1 * in_w + x0) * 3 + c;
        const uint8_t* p11 = src + ((size_t)y1 * in_w + x1) * 3 + c;
        float top = (1.f - ax) * (float)*p00 + ax * (float)*p01;
        float bot = (1.f - ax) * (float)*p10 + ax * (float)*p11;
        float val = (1.f - ay) * top + ay * bot;
        int vi = (int)floorf(val + 0.5f);
        vi = min(max(vi, 0), 255);
        float norm = (float)vi / 127.5f - 1.0f;
        dst[ch] = f2bf(norm);
    }
}

// Gather 4 temporal frames into channel-stacked NHWC activation [H][W][4*C].
__global__ void gather_temporal_kernel(const bf16* __restrict__ src_frames,
                                       int H, int W, int C, int spatial_stride_frames,
                                       int f0, int f1, int f2, int f3,
                                       bf16* __restrict__ out) {
    size_t total = (size_t)H * W * 4 * C;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    int fids[4] = {f0, f1, f2, f3};
    for (; idx < total; idx += stride) {
        int c = (int)(idx % (size_t)C);
        size_t tmp = idx / (size_t)C;
        int kt = (int)(tmp & 3);
        int spatial = (int)(tmp >> 2);
        int fid = fids[kt];
        out[idx] = src_frames[((size_t)fid * H * W + spatial) * C + c];
    }
}

// Channel RMSNorm + SiLU on NHWC tokens [tokens][C] BF16, weight BF16.
template <int C>
__global__ void channel_rmsnorm_silu_kernel(const bf16* __restrict__ in,
                                            const bf16* __restrict__ weight,
                                            float eps, bf16* __restrict__ out,
                                            int n_tokens) {
    int tok = blockIdx.x;
    if (tok >= n_tokens) return;
    constexpr int TPB = 256;
    const int ITEMS = (C + TPB - 1) / TPB;
    float vals[ITEMS];
    float sum = 0.f;
    const bf16* row = in + (size_t)tok * C;
    bf16* orow = out + (size_t)tok * C;
    for (int j = 0; j < ITEMS; ++j) {
        int c = threadIdx.x + j * TPB;
        if (c < C) {
            float v = bf2f(row[c]);
            vals[j] = v;
            sum += v * v;
        }
    }
    __shared__ float red[TPB];
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int s = TPB / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    float inv = rsqrtf(red[0] / (float)C + eps);
    for (int j = 0; j < ITEMS; ++j) {
        int c = threadIdx.x + j * TPB;
        if (c < C) {
            float n = vals[j] * inv * bf2f(weight[c]);
            bf16 nb = f2bf(n);
            float nv = bf2f(nb);
            float silu = nv / (1.f + expf(-nv));
            orow[c] = f2bf(silu);
        }
    }
}

// ---------------------------------------------------------------------------
// DiT LayerNorm variants over DIM=3072 (one block per token row).
// mode 0: no affine + FP32 modulation (shift, scale): out = LN*(1+scale)+shift
// mode 1: affine BF16 weight/bias (norm2)
// mode 2: no affine + BF16 modulation vectors (output norm)
// ---------------------------------------------------------------------------
__global__ void layernorm_dit_kernel(const bf16* __restrict__ x, int rows,
                                     const bf16* __restrict__ w_bf,
                                     const bf16* __restrict__ b_bf,
                                     const float* __restrict__ mod_shift_f32,
                                     const float* __restrict__ mod_scale_f32,
                                     const bf16* __restrict__ mod_shift_bf,
                                     const bf16* __restrict__ mod_scale_bf,
                                     float eps, int mode, bf16* __restrict__ out) {
    constexpr int DIM = DIT_DIM, TPB = 256, ITEMS = DIM / TPB;
    int row = blockIdx.x;
    if (row >= rows) return;
    const bf16* xr = x + (size_t)row * DIM;
    float vals[ITEMS];
    float sum = 0.f;
    for (int j = 0; j < ITEMS; ++j) {
        int c = threadIdx.x + j * TPB;
        vals[j] = bf2f(xr[c]);
        sum += vals[j];
    }
    __shared__ float red[TPB];
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int s = TPB / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    float mean = red[0] / (float)DIM;
    __syncthreads();
    float vs = 0.f;
    for (int j = 0; j < ITEMS; ++j) {
        float d = vals[j] - mean;
        vs += d * d;
    }
    red[threadIdx.x] = vs;
    __syncthreads();
    for (int s = TPB / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    float inv = rsqrtf(red[0] / (float)DIM + eps);
    bf16* orow = out + (size_t)row * DIM;
    for (int j = 0; j < ITEMS; ++j) {
        int c = threadIdx.x + j * TPB;
        float n = (vals[j] - mean) * inv;
        float v;
        if (mode == 0) v = n * (1.f + mod_scale_f32[c]) + mod_shift_f32[c];
        else if (mode == 1) v = n * bf2f(w_bf[c]) + bf2f(b_bf[c]);
        else v = n * (1.f + bf2f(mod_scale_bf[c])) + bf2f(mod_shift_bf[c]);
        orow[c] = f2bf(v);
    }
}

// ---------------------------------------------------------------------------
// RMSNorm variants
// ---------------------------------------------------------------------------
template <int DIM, int TPB, bool W_F32>
__global__ void rmsnorm_plain_kernel(const bf16* __restrict__ x, int rows,
                                     const void* __restrict__ weight,
                                     float eps, bf16* __restrict__ out) {
    int row = blockIdx.x;
    if (row >= rows) return;
    constexpr int ITEMS = DIM / TPB;
    const bf16* xr = x + (size_t)row * DIM;
    float vals[ITEMS];
    float sum = 0.f;
    for (int j = 0; j < ITEMS; ++j) {
        int c = threadIdx.x + j * TPB;
        vals[j] = bf2f(xr[c]);
        sum += vals[j] * vals[j];
    }
    __shared__ float red[TPB];
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int s = TPB / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    float inv = rsqrtf(red[0] / (float)DIM + eps);
    bf16* orow = out + (size_t)row * DIM;
    for (int j = 0; j < ITEMS; ++j) {
        int c = threadIdx.x + j * TPB;
        float w = W_F32 ? ((const float*)weight)[c] : bf2f(((const bf16*)weight)[c]);
        orow[c] = f2bf(vals[j] * inv * w);
    }
}

// RMSNorm across 3072 + spatial RoPE (rows = T*1200; spatial index = row % 1200).
// Precisely reproduces: BF16 rmsnorm output -> FP32 apply_rotary -> BF16.
__global__ void rmsnorm_spatial_rope_kernel(const bf16* __restrict__ x, int rows,
                                            const bf16* __restrict__ weight,
                                            const float* __restrict__ spatial_cos_pair,
                                            const float* __restrict__ spatial_sin_pair,
                                            float eps, bf16* __restrict__ out) {
    constexpr int DIM = DIT_DIM, TPB = 256;
    constexpr int NPAIRS = DIM / 2; // 1536
    constexpr int PAIRS_PER_THREAD = NPAIRS / TPB; // 6
    int row = blockIdx.x;
    if (row >= rows) return;
    int sp = row % TOK_SPAN;
    const bf16* xr = x + (size_t)row * DIM;
    float sum = 0.f;
    for (int j = 0; j < DIM / TPB; ++j) {
        int c = threadIdx.x + j * TPB;
        float v = bf2f(xr[c]);
        sum += v * v;
    }
    __shared__ float red[TPB];
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int s = TPB / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    float inv = rsqrtf(red[0] / (float)DIM + eps);
    bf16* orow = out + (size_t)row * DIM;
    for (int j = 0; j < PAIRS_PER_THREAD; ++j) {
        int q = threadIdx.x + j * TPB; // pair index across full DIM: 0..1535
        int pair_in_head = q & 63;
        int dim0 = 2 * q;
        float v0 = bf2f(f2bf(bf2f(xr[dim0]) * inv * bf2f(weight[dim0])));
        float v1 = bf2f(f2bf(bf2f(xr[dim0 + 1]) * inv * bf2f(weight[dim0 + 1])));
        float c = spatial_cos_pair[(size_t)sp * 64 + pair_in_head];
        float s = spatial_sin_pair[(size_t)sp * 64 + pair_in_head];
        orow[dim0] = f2bf(v0 * c - v1 * s);
        orow[dim0 + 1] = f2bf(v0 * s + v1 * c);
    }
}

// ---------------------------------------------------------------------------
// Residual / modulation / activation kernels
// ---------------------------------------------------------------------------
__global__ void residual_gate_kernel(bf16* __restrict__ hidden,
                                     const bf16* __restrict__ out,
                                     const float* __restrict__ gate,
                                     int rows, int dim, bool has_gate) {
    size_t total = (size_t)rows * dim;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int c = (int)(idx % (size_t)dim);
        float h = bf2f(hidden[idx]);
        float o = bf2f(out[idx]);
        if (has_gate) o *= gate[c];
        hidden[idx] = f2bf(h + o);
    }
}

__global__ void gelu_tanh_inplace_kernel(bf16* __restrict__ x, size_t total) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        float v = bf2f(x[idx]);
        float g = 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
        x[idx] = f2bf(g);
    }
}

__global__ void swiglu_kernel(const bf16* __restrict__ gate, const bf16* __restrict__ up,
                              bf16* __restrict__ out, size_t total) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        float g = bf2f(gate[idx]);
        bf16 sb = f2bf(g / (1.f + expf(-g)));
        out[idx] = f2bf(bf2f(sb) * bf2f(up[idx]));
    }
}

__global__ void silu_inplace_kernel(bf16* __restrict__ x, size_t total) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        float v = bf2f(x[idx]);
        x[idx] = f2bf(v / (1.f + expf(-v)));
    }
}

// out[m,n] = bf16(float(out[m,n]) + float(bias[n]))  (post-GEMM bias rounding)
__global__ void add_bias_bf16_kernel(bf16* __restrict__ out, const bf16* __restrict__ bias,
                                     int rows, int cols) {
    size_t total = (size_t)rows * cols;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int c = (int)(idx % (size_t)cols);
        out[idx] = f2bf(bf2f(out[idx]) + bf2f(bias[c]));
    }
}

__global__ void add_bf16_kernel(const bf16* __restrict__ a, const bf16* __restrict__ b,
                                bf16* __restrict__ out, size_t total) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) out[idx] = f2bf(bf2f(a[idx]) + bf2f(b[idx]));
}

// hidden = bf16(bf16(float(a) + float(b)) + float(c))
__global__ void hidden_init_kernel(const bf16* __restrict__ a, const bf16* __restrict__ b,
                                   const bf16* __restrict__ c, bf16* __restrict__ out, size_t total) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        bf16 t = f2bf(bf2f(a[idx]) + bf2f(b[idx]));
        out[idx] = f2bf(bf2f(t) + bf2f(c[idx]));
    }
}

// Patch embedding im2col: latent [T][48][60][80] (FP32 or BF16) -> [T*1200][192] BF16.
template <bool SRC_F32>
__global__ void im2col_patch_kernel(const void* __restrict__ latent, int T,
                                    bf16* __restrict__ out) {
    size_t total = (size_t)T * TOK_SPAN * 192;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int k = (int)(idx % 192);
        size_t tok = idx / 192;
        int s = (int)(tok % TOK_SPAN);
        int t = (int)(tok / TOK_SPAN);
        int ty = s / TOK_W, tx = s % TOK_W;
        int c = k >> 2;
        int r = k & 3;
        int kh = r >> 1, kw = r & 1;
        size_t src_idx = (((size_t)t * 48 + c) * LAT_H + (2 * ty + kh)) * LAT_W + (2 * tx + kw);
        if (SRC_F32) {
            float v = ((const float*)latent)[src_idx];
            out[idx] = f2bf(v);
        } else {
            out[idx] = ((const bf16*)latent)[src_idx];
        }
    }
}

// Output projection -> latent result [T][48][60][80] FP32 + recycle [2][48][60][80] BF16.
__global__ void proj_out_result_kernel(const bf16* __restrict__ pred, const float* __restrict__ noise,
                                       int T, float* __restrict__ result, bf16* __restrict__ recycle) {
    size_t total = (size_t)T * 48 * LAT_SPAN;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int spatial = (int)(idx % LAT_SPAN);
        size_t tmp = idx / LAT_SPAN;
        int c = (int)(tmp % 48);
        int t = (int)(tmp / 48);
        int y = spatial / LAT_W, x = spatial % LAT_W;
        int token = t * TOK_SPAN + (y >> 1) * TOK_W + (x >> 1);
        int ph = y & 1, pw = x & 1;
        int lin = ((ph * 2 + pw) * 48) + c;
        float predv = bf2f(pred[(size_t)token * 192 + lin]);
        float val = noise[idx] - predv;
        result[idx] = val;
        if (t >= T - 2) {
            recycle[((size_t)(t - (T - 2)) * 48 + c) * LAT_SPAN + spatial] = f2bf(val);
        }
    }
}

// Pack PyTorch conv3d weight [O, C, 4, 3, 3] -> CUTLASS KRSC [O,3,3,4*C] BF16.
__global__ void pack_conv_weight_kernel(const bf16* __restrict__ src, int O, int C,
                                        bf16* __restrict__ dst) {
    size_t total = (size_t)O * C * 4 * 9;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int kw = (int)(idx % 3);
        size_t q = idx / 3;
        int kh = (int)(q % 3);
        q /= 3;
        int kt = (int)(q & 3);
        q >>= 2;
        int c = (int)(q % (size_t)C);
        int o = (int)(q / (size_t)C);
        size_t dst_idx = (((size_t)o * 3 + kh) * 3 + kw) * (size_t)(4 * C) + (size_t)kt * C + c;
        dst[dst_idx] = src[idx];
    }
}

// ---------------------------------------------------------------------------
// FlashDecoder kernels
// ---------------------------------------------------------------------------
// latent frame [48][4800] FP32 -> token-major raw BF16 [4800][48].
__global__ void flash_raw_norm_kernel(const float* __restrict__ latent,
                                      const bf16* __restrict__ mean_bf,
                                      const bf16* __restrict__ std_bf,
                                      bf16* __restrict__ out) {
    size_t total = (size_t)LAT_SPAN * 48;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int c = (int)(idx % 48);
        int s = (int)(idx / 48);
        bf16 l = f2bf(latent[(size_t)c * LAT_SPAN + s]);
        bf16 m = f2bf(bf2f(l) * bf2f(std_bf[c]));
        out[idx] = f2bf(bf2f(m) + bf2f(mean_bf[c]));
    }
}

// Group LR features: features [n_frames][4800][48] -> [4800][192], frame-major into 192.
__global__ void lr_grouped_kernel(const bf16* __restrict__ feat, int n_frames,
                                  bf16* __restrict__ out) {
    size_t total = (size_t)LAT_SPAN * 192;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int k = (int)(idx % 192);
        int s = (int)(idx / 192);
        int f = k / 48;
        int c = k % 48;
        int src_f = (n_frames == 1) ? 0 : f;
        out[idx] = feat[((size_t)src_f * LAT_SPAN + s) * 48 + c];
    }
}

// temporal_projection [4800][2048] + late[1 or 4][4800][512] -> [4*4800][512] BF16.
__global__ void permute_tp_add_late_kernel(const bf16* __restrict__ tmp,
                                           const bf16* __restrict__ late, int n_late_frames,
                                           bf16* __restrict__ out) {
    size_t total = (size_t)4 * LAT_SPAN * 512;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int d = (int)(idx % 512);
        size_t q = idx / 512;
        int s = (int)(q % LAT_SPAN);
        int tf = (int)(q / LAT_SPAN);
        float a = bf2f(tmp[(size_t)s * 2048 + tf * 512 + d]);
        int lf = (n_late_frames == 1) ? 0 : tf;
        float b = bf2f(late[((size_t)lf * LAT_SPAN + s) * 512 + d]);
        out[idx] = f2bf(a + b);
    }
}

// RMSNorm over head_dim on linear output [tokens][groups*64] and scatter into cache
// layout [groups][frames_max][4800][64] at frame position prev_count + frame_of_token.
__global__ void flash_norm_scatter_kernel(const bf16* __restrict__ src, int tokens, int prev_count,
                                          int frames_max, const float* __restrict__ weight,
                                          float eps, bf16* __restrict__ cache) {
    int total = tokens * 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int g = idx & 1;
    int tok = idx >> 1;
    int frame = tok / LAT_SPAN;
    int spatial = tok - frame * LAT_SPAN;
    const bf16* row = src + (size_t)tok * 128 + g * 64;
    float vals[64];
    float sum = 0.f;
    for (int d = 0; d < 64; ++d) {
        vals[d] = bf2f(row[d]);
        sum += vals[d] * vals[d];
    }
    float inv = rsqrtf(sum / 64.f + eps);
    int pos = prev_count + frame;
    bf16* dst = cache + (((size_t)g * frames_max + pos) * LAT_SPAN + spatial) * 64;
    for (int d = 0; d < 64; ++d) {
        dst[d] = f2bf(vals[d] * inv * weight[d]);
    }
}

// Flash 3D RoPE tables: layout [cos_t(8x8), sin_t(8x8), cos_h(60x12), sin_h(60x12),
// cos_w(80x12), sin_w(80x12)].
__global__ void init_flash_rope_kernel(const float* __restrict__ inv_t,
                                       const float* __restrict__ inv_h,
                                       const float* __restrict__ inv_w,
                                       float* __restrict__ table) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_t = 64, n_h = 720, n_w = 960;
    float* ct = table;
    float* st = table + n_t;
    float* ch = table + 2 * n_t;
    float* sh = ch + n_h;
    float* cw = sh + n_h;
    float* sw = cw + n_w;
    if (idx < n_t) {
        int t = idx / 8, j = idx % 8;
        float a = (float)t * inv_t[j];
        ct[idx] = cosf(a);
    } else if (idx < 2 * n_t) {
        int q = idx - n_t;
        int t = q / 8, j = q % 8;
        float a = (float)t * inv_t[j];
        st[q] = sinf(a);
    } else if (idx < 2 * n_t + n_h) {
        int q = idx - 2 * n_t;
        int y = q / 12, j = q % 12;
        float a = (float)y * inv_h[j];
        ch[q] = cosf(a);
    } else if (idx < 2 * n_t + 2 * n_h) {
        int q = idx - 2 * n_t - n_h;
        int y = q / 12, j = q % 12;
        float a = (float)y * inv_h[j];
        sh[q] = sinf(a);
    } else if (idx < 2 * n_t + 2 * n_h + n_w) {
        int q = idx - 2 * n_t - 2 * n_h;
        int x = q / 12, j = q % 12;
        float a = (float)x * inv_w[j];
        cw[q] = cosf(a);
    } else if (idx < 2 * n_t + 2 * n_h + 2 * n_w) {
        int q = idx - 2 * n_t - 2 * n_h - n_w;
        int x = q / 12, j = q % 12;
        float a = (float)x * inv_w[j];
        sw[q] = sinf(a);
    }
}

// Pixel shuffle + clamp + uint8 conversion for FlashDecoder output.
// pixels: [4*4800][768] BF16 (token order tf,y,x). Output frames: uint8 [n_out][3][960][1280] RGB.
__global__ void pixel_shuffle_u8_kernel(const bf16* __restrict__ pixels, int first_step,
                                        uint8_t* __restrict__ out, int out_frame_offset,
                                        int out_frames) {
    size_t total = (size_t)out_frames * 3 * OUT_H * OUT_W;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int X = (int)(idx % OUT_W);
        size_t q = idx / OUT_W;
        int Y = (int)(q % OUT_H);
        q /= OUT_H;
        int c = (int)(q % 3);
        int fo = (int)(q / 3);
        int tf = first_step ? 3 : fo;
        int yl = Y >> 4, ph = Y & 15;
        int xl = X >> 4, pw = X & 15;
        int token = tf * LAT_SPAN + yl * LAT_W + xl;
        int ch = ((c << 8) | (ph << 4) | pw);
        float v = bf2f(pixels[(size_t)token * 768 + ch]);
        v = fminf(fmaxf(v, -1.f), 1.f);
        float u = rintf((v + 1.f) * 127.5f);
        u = fminf(fmaxf(u, 0.f), 255.f);
        out[idx] = (uint8_t)(int)u;
    }
}
