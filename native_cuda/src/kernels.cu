#include "kernels.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <algorithm>

#define CUDA_CHECK_KERNEL() do { static bool dbg_sync_ = (getenv("NATIVE_SYNC_DEBUG") != nullptr); cudaError_t e_ = dbg_sync_ ? cudaStreamSynchronize(0) : cudaGetLastError(); if (e_ != cudaSuccess) { throw std::runtime_error(std::string("Kernel error at line ") + std::to_string(__LINE__) + ": " + cudaGetErrorString(e_)); } } while (0)

using bf16 = __nv_bfloat16;
namespace wmma = nvcuda::wmma;

__device__ __forceinline__ float bf2f(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bf16 f2bf(float v) { return __float2bfloat16_rn(v); }
__device__ __forceinline__ float siluf(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float gelu_tanh_f(float x) {
    const float k0 = 0.79788456080286535588f;
    const float k1 = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(k0 * (x + k1 * x * x * x)));
}

template <int THREADS>
__device__ __forceinline__ void block_sums(float& a, float& b, float* red_a, float* red_b) {
    int t = threadIdx.x;
    red_a[t] = a; red_b[t] = b;
    __syncthreads();
    for (int s = THREADS / 2; s > 0; s >>= 1) {
        if (t < s) { red_a[t] += red_a[t + s]; red_b[t] += red_b[t + s]; }
        __syncthreads();
    }
    a = red_a[0]; b = red_b[0];
}

template <int THREADS>
__device__ __forceinline__ float block_sum(float a, float* red) {
    int t = threadIdx.x;
    red[t] = a;
    __syncthreads();
    for (int s = THREADS / 2; s > 0; s >>= 1) {
        if (t < s) red[t] += red[t + s];
        __syncthreads();
    }
    float r = red[0];
    __syncthreads();
    return r;
}

// ------------------------------ patch / elementwise ------------------------------

template <typename T>
__global__ void k_patchify(const T* in, bf16* out, int t_frames, int time_offset, int Ctime, int H, int W, bool zero) {
    const int span = (H / 2) * (W / 2);
    const int plane_stride = H * W;
    const int cstride = Ctime * plane_stride;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)t_frames * span * 192;
    if (idx >= total) return;
    int k = (int)(idx % 192);
    int r = (int)(idx / 192);
    int s = r % span;
    int t = r / span;
    int px2 = (k / 48) % 2;
    int py2 = k / 96;
    int c = k % 48;
    int y0 = (s / (W / 2)) * 2;
    int x0 = (s % (W / 2)) * 2;
    float v = 0.0f;
    if (!zero) {
        int yy = y0 + py2, xx = x0 + px2;
        v = bf2f(in[(long long)c * cstride + (long long)(time_offset + t) * plane_stride + yy * W + xx]);
    }
    out[idx] = f2bf(v);
}

void launch_patchify_f32(const void* in_ncthw, void* out_mk, int T, int H, int W) {
    long long total = (long long)T * (H / 2) * (W / 2) * 192;
    k_patchify<float><<<(int)((total + 255) / 256), 256>>>((const float*)in_ncthw, (bf16*)out_mk, T, 0, T, H, W, false);
    CUDA_CHECK_KERNEL();
}

void launch_patchify_bf16(const void* in_ncthw, void* out_mk, int T, int time_offset, int Ctime, int H, int W, bool zero) {
    long long total = (long long)T * (H / 2) * (W / 2) * 192;
    k_patchify<bf16><<<(int)((total + 255) / 256), 256>>>((const bf16*)in_ncthw, (bf16*)out_mk, T, time_offset, Ctime, H, W, zero);
    CUDA_CHECK_KERNEL();
}

__global__ void k_add(const bf16* a, const bf16* b, bf16* out, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f2bf(bf2f(a[i]) + bf2f(b[i]));
}
void launch_add_bf16(const void* a, const void* b, void* out, long long n) {
    k_add<<<(int)((n + 255) / 256), 256>>>((const bf16*)a, (const bf16*)b, (bf16*)out, n);
    CUDA_CHECK_KERNEL();
}

__global__ void k_bias(const float* c, const float* bias, bf16* out, long long n, int N) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f2bf(c[i] + (bias ? bias[i % N] : 0.0f));
}
void launch_bias_bf16(const void* cfloat, const void* bias_f32, void* out_bf16, long long n, int N) {
    k_bias<<<(int)((n + 255) / 256), 256>>>((const float*)cfloat, (const float*)bias_f32, (bf16*)out_bf16, n, N);
    CUDA_CHECK_KERNEL();
}

__global__ void k_ln_mod(const bf16* x, const float* w, const float* b, const float* shift, const float* scale,
                         bf16* out, int N, float eps) {
    __shared__ float red[256];
    int row = blockIdx.x, tid = threadIdx.x;
    const bf16* xr = x + (long long)row * N;
    bf16* yr = out + (long long)row * N;
    float sum = 0.0f;
    for (int j = tid; j < N; j += 256) sum += bf2f(xr[j]);
    sum = block_sum<256>(sum, red);
    float mean = sum / N;
    float var = 0.0f;
    for (int j = tid; j < N; j += 256) { float d = bf2f(xr[j]) - mean; var += d * d; }
    var = block_sum<256>(var, red);
    float inv = rsqrtf(var / N + eps);
    for (int j = tid; j < N; j += 256) {
        float v = (bf2f(xr[j]) - mean) * inv;
        if (w) v *= w[j];
        if (b) v += b[j];
        if (scale) v = v * (1.0f + scale[j]) + shift[j];
        yr[j] = f2bf(v);
    }
}
void launch_ln_mod(const void* x, const void* w, const void* b, const void* shift, const void* scale,
                   void* out, int rows, int N, float eps) {
    k_ln_mod<<<rows, 256>>>((const bf16*)x, (const float*)w, (const float*)b, (const float*)shift, (const float*)scale, (bf16*)out, N, eps);
    CUDA_CHECK_KERNEL();
}

__global__ void k_rms(const bf16* x, bf16* out, const float* w, int N, int in_stride, int out_stride, float eps) {
    __shared__ float red[256];
    int row = blockIdx.x, tid = threadIdx.x;
    const bf16* xr = x + (long long)row * in_stride;
    bf16* yr = out + (long long)row * out_stride;
    float sq = 0.0f;
    for (int j = tid; j < N; j += 256) { float v = bf2f(xr[j]); sq += v * v; }
    sq = block_sum<256>(sq, red);
    float inv = rsqrtf(sq / N + eps);
    for (int j = tid; j < N; j += 256) yr[j] = f2bf(bf2f(xr[j]) * inv * w[j]);
}
void launch_rms_rows(const void* x, void* out, const void* weight, int rows, int N, int in_stride, int out_stride, float eps) {
    k_rms<<<rows, 256>>>((const bf16*)x, (bf16*)out, (const float*)weight, N, in_stride, out_stride, eps);
    CUDA_CHECK_KERNEL();
}

__global__ void k_gated_res(bf16* h, const bf16* p, const float* g, long long n, int N) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = f2bf(bf2f(h[i]) + bf2f(p[i]) * g[i % N]);
}
void launch_gated_residual(void* hidden, const void* proj, const void* gate, int rows, int N) {
    long long n = (long long)rows * N;
    k_gated_res<<<(int)((n + 255) / 256), 256>>>((bf16*)hidden, (const bf16*)proj, (const float*)gate, n, N);
    CUDA_CHECK_KERNEL();
}
__global__ void k_ffn_res(const float* c, const float* b, bf16* h, const float* g, long long n, int N) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        bf16 fb = f2bf(c[i] + (b ? b[i % N] : 0.0f));
        h[i] = f2bf(bf2f(h[i]) + bf2f(fb) * g[i % N]);
    }
}
void launch_ffn_residual(const void* cfloat, const void* bias, void* hidden, const void* gate, int rows, int N) {
    long long n = (long long)rows * N;
    k_ffn_res<<<(int)((n + 255) / 256), 256>>>((const float*)cfloat, (const float*)bias, (bf16*)hidden, (const float*)gate, n, N);
    CUDA_CHECK_KERNEL();
}
__global__ void k_bias_silu(const float* c, const float* b, bf16* out, long long n, int N) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f2bf(siluf(bf2f(f2bf(c[i] + (b ? b[i % N] : 0.0f)))));
}
void launch_bias_silu(const void* cfloat, const void* bias, void* out, long long n, int N) {
    k_bias_silu<<<(int)((n + 255) / 256), 256>>>((const float*)cfloat, (const float*)bias, (bf16*)out, n, N);
    CUDA_CHECK_KERNEL();
}

__global__ void k_gelu_bias(const float* c, const float* b, bf16* out, long long n, int N) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f2bf(gelu_tanh_f(bf2f(f2bf(c[i] + (b ? b[i % N] : 0.0f)))));
}
__global__ void k_sim_int8_quant(bf16* w, int K, int G) {
    int n = blockIdx.y, g0 = blockIdx.x * G;
    float v = (threadIdx.x < G) ? fabsf(__bfloat162float(w[n * (long long)K + g0 + threadIdx.x])) : 0.0f;
    __shared__ float red[1024];
    red[threadIdx.x] = v; __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) { if (threadIdx.x < st) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + st]); __syncthreads(); }
    float mx = red[0];
    if (mx > 0.0f) {
        float scale = mx / 127.0f;
        if (threadIdx.x < G) {
            float x = __bfloat162float(w[n * (long long)K + g0 + threadIdx.x]) / scale;
            float q = fminf(127.0f, fmaxf(-127.0f, roundf(x)));
            w[n * (long long)K + g0 + threadIdx.x] = __float2bfloat16(q * scale);
        }
    }
}
void launch_sim_int8_quant(void* w_bf, int N, int K, int G) {
    dim3 grid(K / G, N);
    k_sim_int8_quant<<<grid, G>>>((bf16*)w_bf, K, G);
}

void launch_gelu_bias(const void* cfloat, const void* bias, void* out, long long n, int N) {
    k_gelu_bias<<<(int)((n + 255) / 256), 256>>>((const float*)cfloat, (const float*)bias, (bf16*)out, n, N);
    CUDA_CHECK_KERNEL();
}

__global__ void k_swiglu_exact(const float* c, const float* b, bf16* out, long long total, int N) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int col = (int)(i % N);
    const float* cr = c + (i / N) * (2 * N);
    float g = cr[col] + (b ? b[col] : 0.0f);
    float u = cr[N + col] + (b ? b[N + col] : 0.0f);
    bf16 gb = f2bf(g), ub = f2bf(u);
    out[i] = f2bf(siluf(bf2f(gb)) * bf2f(ub));
}
void launch_swiglu_bias(const void* cfloat, const void* bias, void* out, int rows, int hiddenN) {
    long long total = (long long)rows * hiddenN;
    k_swiglu_exact<<<(int)((total + 255) / 256), 256>>>((const float*)cfloat, (const float*)bias, (bf16*)out, total, hiddenN);
    CUDA_CHECK_KERNEL();
}

// ------------------------------ DiT norm + spatial/temporal RoPE ------------------------------

__global__ void k_dit_q_prep(const bf16* qkv, const float* nq, const float* nk,
                             const float* sp_cos, const float* sp_sin, const float* tm_cos, const float* tm_sin,
                             const int* qpos, int span, float eps,
                             bf16* q_rot, bf16* k_sp) {
    __shared__ float qv[3072], kv[3072];
    __shared__ float rq[256], rk[256];
    int row = blockIdx.x, tid = threadIdx.x;
    const bf16* qr = qkv + (long long)row * 9216;
    const bf16* kr = qr + 3072;
    float sq = 0.0f, sk = 0.0f;
    for (int j = tid; j < 3072; j += 256) {
        float a = bf2f(qr[j]), b = bf2f(kr[j]);
        qv[j] = a; kv[j] = b; sq += a * a; sk += b * b;
    }
    block_sums<256>(sq, sk, rq, rk);
    float iq = rsqrtf(sq / 3072.0f + eps), ik = rsqrtf(sk / 3072.0f + eps);
    for (int j = tid; j < 3072; j += 256) {
        qv[j] = bf2f(f2bf(qv[j] * iq * nq[j]));
        kv[j] = bf2f(f2bf(kv[j] * ik * nk[j]));
    }
    __syncthreads();
    int sp = row % span;
    int tpos = qpos[row / span];
    bf16* qo = q_rot + (long long)row * 3072;
    bf16* ko = k_sp + (long long)row * 3072;
    for (int p = tid; p < 1536; p += 256) {
        int h = p >> 6;
        int pair = p & 63;
        int d0 = h * 128 + pair * 2, d1 = d0 + 1;
        float c = sp_cos[sp * 64 + pair], s = sp_sin[sp * 64 + pair];
        float q0 = qv[d0] * c - qv[d1] * s;
        float q1 = qv[d0] * s + qv[d1] * c;
        float k0 = kv[d0] * c - kv[d1] * s;
        float k1 = kv[d0] * s + kv[d1] * c;
        // Spatial rotation rounds to BF16 before temporal rotation.
        q0 = bf2f(f2bf(q0)); q1 = bf2f(f2bf(q1));
        k0 = bf2f(f2bf(k0));
        k1 = bf2f(f2bf(k1));
        if (pair < 22) {
            float tc = tm_cos[tpos * 22 + pair], ts = tm_sin[tpos * 22 + pair];
            float tq0 = q0 * tc - q1 * ts, tq1 = q0 * ts + q1 * tc;
            qo[d0] = f2bf(tq0); qo[d1] = f2bf(tq1);
            // Context builder applies temporal rotation to cached/current K; k_sp stores spatial-only K.
        } else {
            qo[d0] = f2bf(q0); qo[d1] = f2bf(q1);
        }
        ko[d0] = f2bf(k0); ko[d1] = f2bf(k1);
    }
}

void launch_dit_q_prep(const void* qkv, const void* nq, const void* nk,
                       const void* sp_cos, const void* sp_sin, const void* tm_cos, const void* tm_sin,
                       const void* query_tpos, int rows, int span, int H, int W,
                       void* q_rot, void* k_spatial) {
    (void)H; (void)W;
    k_dit_q_prep<<<rows, 256>>>((const bf16*)qkv, (const float*)nq, (const float*)nk,
        (const float*)sp_cos, (const float*)sp_sin, (const float*)tm_cos, (const float*)tm_sin,
        (const int*)query_tpos, span, 1e-6f, (bf16*)q_rot, (bf16*)k_spatial);
    CUDA_CHECK_KERNEL();
}

__global__ void k_dit_context_exact(const bf16* pastK, const bf16* pastV, const bf16* curK, const bf16* qkv_v,
                                    const int* ptpos, const float* tm_cos, const float* tm_sin,
                                    bf16* ctxK, bf16* ctxV, int ppast, int H, int W, int PW, int span) {
    int tid = threadIdx.x;
    int b = blockIdx.x;
    int x = b % PW;
    int t = b / PW;
    int y = t % H;
    int p = t / H;
    long long out_row = ((long long)p * H * PW + (long long)y * PW + x) * 3072;
    bool valid_x = x < W;
    const bf16 *kp = pastK, *vp = pastV;
    long long vstride = 3072, voff = 0, src_local = 0;
    if (p < ppast) {
        src_local = (long long)p * span + (long long)y * W + x;
    } else {
        int cp = p - ppast;
        src_local = (long long)cp * span + (long long)y * W + x;
        kp = curK; vp = qkv_v; vstride = 9216; voff = 6144;
    }
    long long src_row = src_local * 3072;
    long long vsrc = src_local * vstride + voff;
    int pos = ptpos[p];
    for (int pair_id = threadIdx.x; pair_id < 1536; pair_id += 128) {
        int h = pair_id >> 6, pair = pair_id & 63;
        int d0 = h * 128 + pair * 2, d1 = d0 + 1;
        bf16 k0o = bf16(0), k1o = bf16(0), v0o = bf16(0), v1o = bf16(0);
        if (valid_x) {
            float k0 = bf2f(kp[src_row + d0]), k1 = bf2f(kp[src_row + d1]);
            if (pair < 22) {
                float tc = tm_cos[pos * 22 + pair], ts = tm_sin[pos * 22 + pair];
                k0o = f2bf(k0 * tc - k1 * ts); k1o = f2bf(k0 * ts + k1 * tc);
            } else { k0o = f2bf(k0); k1o = f2bf(k1); }
            v0o = vp[vsrc + d0]; v1o = vp[vsrc + d1];
        }
        ctxK[out_row + d0] = k0o; ctxK[out_row + d1] = k1o;
        ctxV[out_row + d0] = v0o; ctxV[out_row + d1] = v1o;
    }
}

void launch_dit_context(const void* pastK, const void* pastV, const void* curK_spatial, const void* qkv_v,
                        const void* plane_tpos, const void* tm_cos, const void* tm_sin, void* ctxK, void* ctxV,
                        int ppast, int pcur, int H, int W, int PW, int span) {
    k_dit_context_exact<<<(H * PW * (ppast + pcur)), 128>>>((const bf16*)pastK, (const bf16*)pastV,
        (const bf16*)curK_spatial, (const bf16*)qkv_v, (const int*)plane_tpos,
        (const float*)tm_cos, (const float*)tm_sin, (bf16*)ctxK, (bf16*)ctxV, ppast, H, W, PW, span);
    CUDA_CHECK_KERNEL();
}

// ------------------------------ causal LQ im2col / norm ------------------------------

__global__ void k_conv1_im2col(const bf16* lq, bf16* out, int m0, int mrows, int total_lq_t, int Hv, int Wv, int base_e1) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int Cin = 768, Kt = 4 * 3 * 3 * Cin;
    if (idx >= (long long)mrows * Kt) return;
    int row = (int)(idx / Kt), k = (int)(idx % Kt);
    int mr = m0 + row;
    const int Hu = 60, Wu = 80, plane = Hu * Wu;
    int ot = mr / plane, s = mr % plane, y = s / Wu, x = s % Wu;
    int ci = k % Cin, rem = k / Cin;
    int kw = rem % 3; rem /= 3; int kh = rem % 3; int kt = rem / 3;
    int e1 = base_e1 + 2 * ot;
    int gt = e1 - 3 + kt;
    if (gt < 0) gt = 0;
    if (gt >= total_lq_t) gt = total_lq_t - 1;
    int yu = y + kh - 1, xu = x + kw - 1;
    float v = 0.0f;
    if (yu >= 0 && yu < Hu && xu >= 0 && xu < Wu) {
        int oc = ci / 256, rc = ci % 256, ph = rc / 16, pw = rc % 16;
        long long src = (long long)oc * ((long long)total_lq_t * Hv * Wv)
                      + (long long)gt * Hv * Wv + (long long)(yu * 16 + ph) * Wv + (xu * 16 + pw);
        v = bf2f(lq[src]);
    }
    out[(long long)row * Kt + k] = f2bf(v);
}
void launch_conv1_im2col(const void* lq_ncthw, void* im2col, int m0, int mrows, int total_lq_t,
                         int Hv, int Wv, int base_e1) {
    long long n = (long long)mrows * (4 * 3 * 3 * 768);
    k_conv1_im2col<<<(int)((n + 255) / 256), 256>>>((const bf16*)lq_ncthw, (bf16*)im2col, m0, mrows, total_lq_t, Hv, Wv, base_e1);
    CUDA_CHECK_KERNEL();
}

__global__ void k_conv2_im2col(const bf16* feat, bf16* out, int m0, int mrows, int base_e2, int ring_slots) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int Cin = 2048, Kt = 4 * 3 * 3 * Cin;
    if (idx >= (long long)mrows * Kt) return;
    int row = (int)(idx / Kt), k = (int)(idx % Kt);
    int mr = m0 + row;
    const int Wo = 40, span = 30 * Wo;
    int ot = mr / span, s = mr % span, y = s / Wo, x = s % Wo;
    int ci = k % Cin, rem = k / Cin;
    int kw = rem % 3; rem /= 3; int kh = rem % 3; int kt = rem / 3;
    int e2 = base_e2 + 2 * ot;
    int f1 = e2 - 3 + kt; if (f1 < 0) f1 = 0;
    int yin = y * 2 + kh - 1, xin = x * 2 + kw - 1;
    float v = 0.0f;
    if (yin >= 0 && yin < 60 && xin >= 0 && xin < 80) {
        int slot_f1 = ring_slots > 0 ? (f1 % ring_slots) : f1;
        v = bf2f(feat[((long long)slot_f1 * (60 * 80) + yin * 80 + xin) * Cin + ci]);
    }
    out[(long long)row * Kt + k] = f2bf(v);
}
void launch_conv2_im2col(const void* conv1_feat, void* im2col, int m0, int mrows, int base_e2, int ring_slots) {
    long long n = (long long)mrows * (4 * 3 * 3 * 2048);
    k_conv2_im2col<<<(int)((n + 255) / 256), 256>>>((const bf16*)conv1_feat, (bf16*)im2col, m0, mrows, base_e2, ring_slots);
    CUDA_CHECK_KERNEL();
}

__global__ void k_conv_norm_silu(const float* c, const float* b, const float* w, bf16* out,
                                 int C, long long dst_row0, int ring_slots) {
    __shared__ float red[256];
    long long row = (long long)blockIdx.x;
    long long grow = dst_row0 + row;
    long long drow = grow;
    if (ring_slots > 0) { long long pl = 60 * 80; drow = (grow / pl % ring_slots) * pl + (grow % pl); }
    int tid = threadIdx.x;
    const float* cr = c + row * C;
    float sq = 0.0f;
    for (int j = tid; j < C; j += 256) { float v = bf2f(f2bf(cr[j] + (b ? b[j] : 0.0f))); sq += v * v; }
    sq = block_sum<256>(sq, red);
    float inv = rsqrtf(sq / C + 1e-6f);
    long long dst = drow * C;
    for (int j = tid; j < C; j += 256) {
        float x = bf2f(f2bf(cr[j] + (b ? b[j] : 0.0f)));
        bf16 nb = f2bf(x * inv * w[j]);
        out[dst + j] = f2bf(siluf(bf2f(nb)));
    }
}
void launch_conv_norm_silu(const void* cfloat, const void* bias, const void* weight, void* out,
                           int mrows, int C, long long dst_row0, int ring_slots) {
    k_conv_norm_silu<<<mrows, 256>>>((const float*)cfloat, (const float*)bias, (const float*)weight, (bf16*)out, C, dst_row0, ring_slots);
    CUDA_CHECK_KERNEL();
}

// ------------------------------ WMMA local / cross attention ------------------------------

template <int D>
struct WmmaConfig {
    static const int BM = D == 128 ? 128 : 64;
    static const int BH = D == 128 ? 8 : 8;
    static const int BW = D == 128 ? 16 : 8;
    static const int BN = 64;
};

template <int D, bool FLASH_MODE>
__global__ void k_attention_tile(const bf16* Q, const bf16* K, const bf16* V, bf16* O,
                                int q_tokens, int H, int W, int PW, int num_planes, int nctx,
                                int ldq, int ldkv, int ldo, int wh, int ww) {
    using namespace nvcuda;
    constexpr int BM = WmmaConfig<D>::BM;
    constexpr int BH = WmmaConfig<D>::BH;
    constexpr int BW = WmmaConfig<D>::BW;
    constexpr int BN = WmmaConfig<D>::BN;
    constexpr int NW = BM / 16;
    constexpr int LDQ = D + 8;
    constexpr int LDK = D + 8;
    constexpr int LDS = BN + 8;
    constexpr int Q_BYTES = BM * LDQ * sizeof(bf16);
    constexpr int SC_BYTES = NW * 16 * LDS * sizeof(float);
    constexpr int PR_BYTES = NW * 16 * LDS * sizeof(bf16);
    constexpr int WORK_BYTES = ((Q_BYTES > (SC_BYTES + PR_BYTES) ? Q_BYTES : (SC_BYTES + PR_BYTES)) + 255) & ~255;
    constexpr int KV_BYTES = BN * LDK * sizeof(bf16);
    constexpr int CONTROL_OFF = WORK_BYTES + 2 * KV_BYTES;

    extern __shared__ __align__(16) unsigned char smem[];
    bf16* sQ = reinterpret_cast<bf16*>(smem);
    float* sScore = reinterpret_cast<float*>(smem);
    bf16* sP = reinterpret_cast<bf16*>(smem + SC_BYTES);
    bf16* sK = reinterpret_cast<bf16*>(smem + WORK_BYTES);
    bf16* sV = reinterpret_cast<bf16*>(sK + BN * LDK);
    int* ctrl = reinterpret_cast<int*>(smem + CONTROL_OFF);
    int* sQy = ctrl;                 // BM
    int* sQx = ctrl + BM;            // BM
    int* sQsrc = ctrl + 2 * BM;      // BM
    int* sKy = ctrl + 3 * BM;        // BN
    int* sKx = ctrl + 3 * BM + BN;   // BN
    int* sValid = ctrl + 3 * BM + 2 * BN; // BN
    int* sBounds = sValid + BN;           // 8
    long long* sRowOff = reinterpret_cast<long long*>((reinterpret_cast<uintptr_t>(sBounds + 8) + 15) & ~uintptr_t(15));
    float* sM = reinterpret_cast<float*>(sRowOff + BN);
    float* sD = sM + NW * 16;
    float* sCorr = sD + NW * 16;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int head = blockIdx.y;
    const int kv_head = head / (FLASH_MODE ? 4 : 1);
    const int tilesY = (H + BH - 1) / BH;
    const int tilesX = (W + BW - 1) / BW;
    const int tilesPerFrame = tilesY * tilesX;
    const int tile_id = blockIdx.x;
    const int t_frame = tile_id / tilesPerFrame;
    const int tr = tile_id % tilesPerFrame;
    const int ty = (tr / tilesX) * BH;
    const int tx = (tr % tilesX) * BW;

    for (int r = tid; r < BM; r += blockDim.x) {
        int dy = r / BW, dx = r % BW;
        int qy = ty + dy, qx = tx + dx;
        bool good = (t_frame * H * W + qy * W + qx < q_tokens) && qy < H && qx < W;
        sQy[r] = good ? qy : -1;
        sQx[r] = qx;
        sQsrc[r] = good ? (t_frame * H * W + qy * W + qx) : 0;
    }
    __syncthreads();
    for (int e = tid; e < BM * D; e += blockDim.x) {
        int r = e / D, d = e % D;
        int src = sQsrc[r];
        sQ[r * LDQ + d] = (sQy[r] >= 0) ? Q[(long long)src * ldq + head * D + d] : bf16(0);
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> qa[D / 16];
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) {
        wmma::load_matrix_sync(qa[kk], sQ + (wid * 16) * LDQ + kk * 16, LDQ);
    }
    // Now sQ may alias sScore.
    if (tid == 0) {
        int miny = H, maxy = 0, minx = W, maxx = 0;
        for (int r = 0; r < BM; ++r) if (sQy[r] >= 0) {
            miny = min(miny, sQy[r]); maxy = max(maxy, sQy[r]);
            minx = min(minx, sQx[r]); maxx = max(maxx, sQx[r]);
        }
        int uy0, uy1, ux0, ux1;
        if (ww < 0) {
            uy0 = 0; uy1 = 1; ux0 = 0; ux1 = 1;
        } else if (FLASH_MODE) {
            uy0 = max(0, miny - wh / 2); uy1 = min(H, maxy + (wh + 1) / 2);
            ux0 = max(0, minx - ww / 2); ux1 = min(W, maxx + (ww + 1) / 2);
        } else {
            uy0 = min(max(miny - wh / 2, 0), H - wh);
            uy1 = min(H, min(max(maxy - wh / 2, 0), H - wh) + wh);
            ux0 = min(max(minx - ww / 2, 0), W - ww);
            ux1 = min(W, min(max(maxx - ww / 2, 0), W - ww) + ww);
        }
        sBounds[0] = uy0; sBounds[1] = uy1; sBounds[2] = ux0; sBounds[3] = ux1;
        sBounds[4] = max(1, ux1 - ux0); sBounds[5] = max(0, uy1 - uy0) * max(0, ux1 - ux0);
    }
    if (lane < 16) { sM[wid * 16 + lane] = -INFINITY; sD[wid * 16 + lane] = 0.0f; }
    __syncwarp();
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[D / 16];
#pragma unroll
    for (int i = 0; i < D / 16; ++i) wmma::fill_fragment(acc[i], 0.0f);

    float my_top = 0, my_left = 0;
    int srow_local = wid * 16 + (lane >> 1);
    if (!FLASH_MODE && ww >= 0) {
        int qy = sQy[srow_local], qx = sQx[srow_local];
        my_top = float(min(max(qy - wh / 2, 0), H - wh));
        my_left = float(min(max(qx - ww / 2, 0), W - ww));
    }

    const float scale_log2e = (D == 128 ? 0.08838834764831845f : 0.125f) * 1.4426950408889634f;
    const int col0 = (lane & 1) * 32;
    const float* myScoreBase = nullptr;

    auto do_tile = [&](int p0, int plane, int Nrect, int cols_rect, int uy0, int ux0) {
        // Compute per-key offsets/validity once, then coalesced 16-byte vector loads into LDS.
        for (int kj = tid; kj < BN; kj += blockDim.x) {
            int idx = p0 + kj, ky = 0, kx = 0;
            bool vk = (idx < Nrect);
            long long ctx_row = 0;
            if (ww < 0) {
                vk = (idx < nctx); ctx_row = idx;
            } else {
                int rr = idx / cols_rect, cc = idx % cols_rect;
                ky = uy0 + rr; kx = ux0 + cc;
                vk = (idx < Nrect) && ky >= 0 && ky < H && kx >= 0 && kx < W;
                ctx_row = (long long)plane * H * PW + (long long)ky * PW + kx;
            }
            sKy[kj] = ky; sKx[kj] = kx; sValid[kj] = vk ? 1 : 0;
            sRowOff[kj] = (vk ? ctx_row : 0) * (long long)ldkv + (vk ? (long long)kv_head * D : 0);
        }
        __syncthreads();
        constexpr int VPR = D / 8; // uint4 = 8 bf16
        for (int v = tid; v < BN * VPR; v += blockDim.x) {
            int kj = v / VPR, d = (v % VPR) * 8;
            bool ok = sValid[kj] != 0;
            uint4 kv4 = make_uint4(0, 0, 0, 0), vv4 = make_uint4(0, 0, 0, 0);
            if (ok) {
                kv4 = *reinterpret_cast<const uint4*>(K + sRowOff[kj] + d);
                vv4 = *reinterpret_cast<const uint4*>(V + sRowOff[kj] + d);
            }
            *reinterpret_cast<uint4*>(sK + kj * LDK + d) = kv4;
            *reinterpret_cast<uint4*>(sV + kj * LDK + d) = vv4;
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> kb[1];
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> sc[BN / 16];
#pragma unroll
        for (int nt = 0; nt < BN / 16; ++nt) {
            wmma::fill_fragment(sc[nt], 0.0f);
#pragma unroll
            for (int kk = 0; kk < D / 16; ++kk) {
                wmma::load_matrix_sync(kb[0], sK + (nt * 16) * LDK + kk * 16, LDK);
                wmma::mma_sync(sc[nt], qa[kk], kb[0], sc[nt]);
            }
            for (int z = 0; z < sc[nt].num_elements; ++z) sc[nt].x[z] *= scale_log2e;
            wmma::store_matrix_sync(sScore + (wid * 16) * LDS + nt * 16, sc[nt], LDS, wmma::mem_row_major);
        }
        __syncwarp();

        int rsoft = lane >> 1;
        int global_r = wid * 16 + rsoft;
        int qy = sQy[global_r], qx = sQx[global_r];
        float vals[32];
        float bmax = -INFINITY;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            int c = col0 + j;
            int idx = p0 + c;
            bool allowed = false;
            if (qy >= 0) {
                if (ww < 0) allowed = (idx < nctx);
                else {
                    int ky = sKy[c], kx = sKx[c];
                    if (idx < Nrect && ky >= 0 && ky < H && kx >= 0 && kx < W) {
                        if (FLASH_MODE) allowed = (ky >= qy - wh / 2 && ky < qy + wh / 2 && kx >= qx - ww / 2 && kx < qx + ww / 2);
                        else allowed = (ky >= my_top && ky < my_top + wh && kx >= my_left && kx < my_left + ww);
                    }
                }
            }
            float v = allowed ? sScore[(wid * 16 + rsoft) * LDS + c] : -INFINITY;
            vals[j] = v;
            bmax = max(bmax, v);
        }
        float omax = bmax;
        bmax = max(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
        float old_max = sM[wid * 16 + rsoft];
        __syncwarp(); // all lanes have consumed previous sM before half-0 updates it
        float next_max = max(old_max, bmax);
        float safe_max = (next_max == -INFINITY) ? 0.0f : next_max;
        float corr = (old_max == -INFINITY) ? 0.0f : exp2f(old_max - safe_max);
        float psum = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            float p = exp2f(vals[j] - safe_max);
            vals[j] = p; // reuse in registers, write below after sync consideration
            psum += p;
        }
        // sP region does not overlap sScore (separate tail of work area), safe to write directly.
        bf16* myP = sP + (wid * 16) * LDS + rsoft * LDS + col0;
#pragma unroll
        for (int j = 0; j < 32; ++j) myP[j] = f2bf(vals[j]);
        psum += __shfl_xor_sync(0xffffffffu, psum, 1);
        if ((lane & 1) == 0) {
            sM[wid * 16 + rsoft] = next_max;
            sD[wid * 16 + rsoft] = sD[wid * 16 + rsoft] * corr + psum;
            sCorr[wid * 16 + rsoft] = corr;
        }
        __syncwarp();

#pragma unroll
        for (int nt = 0; nt < D / 16; ++nt) {
#pragma unroll
            for (int z = 0; z < acc[nt].num_elements; ++z) {
                int rloc = ((z >> 1) & 1) ? (lane >> 2) + 8 : (lane >> 2);
                acc[nt].x[z] *= sCorr[wid * 16 + rloc];
            }
#pragma unroll
            for (int kt = 0; kt < BN / 16; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> pf;
                wmma::load_matrix_sync(pf, sP + (wid * 16) * LDS + kt * 16, LDS);
                wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> vb;
                wmma::load_matrix_sync(vb, sV + (kt * 16) * LDK + nt * 16, LDK);
                wmma::mma_sync(acc[nt], pf, vb, acc[nt]);
            }
        }
        (void)myScoreBase;
        __syncthreads();
    };

    if (ww < 0) {
        for (int p0 = 0; p0 < nctx; p0 += BN) do_tile(p0, 0, nctx, nctx, 0, 0);
    } else {
        int cols_rect = sBounds[4], Nrect = sBounds[5], uy0 = sBounds[0], ux0 = sBounds[2];
        for (int p = 0; p < num_planes; ++p) {
            for (int p0 = 0; p0 < Nrect; p0 += BN) do_tile(p0, p, Nrect, cols_rect, uy0, ux0);
        }
    }

#pragma unroll
    for (int nt = 0; nt < D / 16; ++nt) {
#pragma unroll
        for (int z = 0; z < acc[nt].num_elements; z += 2) {
            int rloc = ((z >> 1) & 1) ? (lane >> 2) + 8 : (lane >> 2);
            int cbase = nt * 16 + (lane & 3) * 2 + ((z >= 4) ? 8 : 0);
            int grow = wid * 16 + rloc;
            if (sQy[grow] >= 0) {
                float den = max(sD[wid * 16 + rloc], 1e-20f);
                long long orow = sQsrc[grow];
                O[orow * ldo + head * D + cbase] = f2bf(acc[nt].x[z] / den);
                O[orow * ldo + head * D + cbase + 1] = f2bf(acc[nt].x[z + 1] / den);
            }
        }
    }
}

template <int D, bool FLASH_MODE>
static size_t attention_smem_bytes() {
    constexpr int BM = WmmaConfig<D>::BM;
    constexpr int BN = WmmaConfig<D>::BN;
    constexpr int NW = BM / 16;
    constexpr int LDQ = D + 8, LDK = D + 8, LDS = BN + 8;
    constexpr int Q_BYTES = BM * LDQ * sizeof(bf16);
    constexpr int SC_BYTES = NW * 16 * LDS * sizeof(float);
    constexpr int PR_BYTES = NW * 16 * LDS * sizeof(bf16);
    constexpr int WORK_BYTES = ((Q_BYTES > (SC_BYTES + PR_BYTES) ? Q_BYTES : (SC_BYTES + PR_BYTES)) + 255) & ~255;
    constexpr int KV_BYTES = BN * LDK * sizeof(bf16);
    int ctrl_bytes = (5 * BM + 4 * BN + 32) * sizeof(int) + (3 * NW * 16) * sizeof(float) + 512;
    return WORK_BYTES + 2 * KV_BYTES + ctrl_bytes;
}

template <int D, bool FLASH_MODE>
static void launch_attn_common(const void* Q, const void* K, const void* V, void* O,
                               int QT, int H, int W, int PW, int num_planes, int heads, int wh, int ww, int nctx) {
    constexpr int BH = WmmaConfig<D>::BH, BW = WmmaConfig<D>::BW;
    int tiles = ((H + BH - 1) / BH) * ((W + BW - 1) / BW) * QT;
    dim3 grid(tiles, heads);
    size_t smem = attention_smem_bytes<D, FLASH_MODE>();
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(k_attention_tile<D, FLASH_MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        configured = true;
    }
    // Cross mode signal: pass ww=-1 and encode local ww separately not needed. ld strides below.
    int ldq = D * heads, ldo = D * heads;
    int ldkv = (ww < 0) ? (D * heads) : ldo; // for DiT both 3072; FD passes override below if needed
    if (FLASH_MODE) ldkv = 128; else if (ww < 0) ldkv = 3072;
    k_attention_tile<D, FLASH_MODE><<<grid, (D == 128 ? 256 : 128), smem>>>(
        (const bf16*)Q, (const bf16*)K, (const bf16*)V, (bf16*)O,
        QT * H * W, H, W, PW, num_planes, nctx, ldq, ldkv, ldo, wh, ww);
    CUDA_CHECK_KERNEL();
}

// Register-softmax WMMA attention: score -> P fragments in registers, no shared score/prob state.
static bool g_fast_attention = true;
void set_fast_attention(int enabled) { g_fast_attention = (enabled != 0); }

template <int D, bool FLASH_MODE>
__global__ __launch_bounds__(WmmaConfig<D>::BM * 2, 2) void k_attention_reg(const bf16* __restrict__ Q, const bf16* __restrict__ K, const bf16* __restrict__ V,
                               bf16* __restrict__ O, int q_tokens, int H, int W, int PW, int num_planes, int nctx,
                               int ldq, int ldkv, int ldo, int wh, int ww, int sg_per_wg) {
    using namespace nvcuda;
    constexpr int BM = WmmaConfig<D>::BM, BH = WmmaConfig<D>::BH, BW = WmmaConfig<D>::BW, BN = WmmaConfig<D>::BN;
    constexpr int NW = BM / 16, NT = BN / 16, LDQ = D + 8, LDK = D + 8;
    constexpr int Q_BYTES = BM * LDQ * sizeof(bf16);
    constexpr int KV_BYTES = 2 * BN * LDK * sizeof(bf16);
    constexpr int WORK_BYTES = ((Q_BYTES > KV_BYTES ? Q_BYTES : KV_BYTES) + 255) & ~255;

    extern __shared__ __align__(16) unsigned char smem[];
    bf16* sQ = reinterpret_cast<bf16*>(smem); // reused as sK below
    bf16* sK = reinterpret_cast<bf16*>(smem);
    bf16* sV = sK + BN * LDK;
    int* ctrl = reinterpret_cast<int*>(smem + WORK_BYTES);
    int* sQy = ctrl, *sQx = ctrl + BM, *sQsrc = ctrl + 2 * BM;
    int* sBounds = ctrl + 3 * BM;       // 8 ints
    int* sKy = sBounds + 8;             // BN ints
    int* sKx = sKy + BN;                // BN ints

    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, head = blockIdx.y;
    const int kv_head = head / (FLASH_MODE ? 4 : 1);
    const int tilesY = (H + BH - 1) / BH, tilesX = (W + BW - 1) / BW, tilesPerFrame = tilesY * tilesX;
    const int tile_id = blockIdx.x, t_frame = tile_id / tilesPerFrame, tr = tile_id % tilesPerFrame;
    const int ty = (tr / tilesX) * BH, tx = (tr % tilesX) * BW;

    for (int r = tid; r < BM; r += blockDim.x) {
        int dy = r / BW, dx = r % BW, qy = ty + dy, qx = tx + dx;
        bool good = (t_frame * H * W + qy * W + qx < q_tokens) && qy < H && qx < W;
        sQy[r] = good ? qy : -1; sQx[r] = qx; sQsrc[r] = good ? (t_frame * H * W + qy * W + qx) : 0;
    }
    __syncthreads();
    for (int e = tid; e < BM * D; e += blockDim.x) {
        int r = e / D, d = e % D;
        sQ[r * LDQ + d] = (sQy[r] >= 0) ? Q[(long long)sQsrc[r] * ldq + head * D + d] : bf16(0);
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> qa[D / 16];
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) wmma::load_matrix_sync(qa[kk], sQ + (wid * 16) * LDQ + kk * 16, LDQ);
    // sQ/sK now alias; last CTA barrier after bounds ensures all warps finished reading sQ.
    if (tid == 0) {
        int miny = H, maxy = 0, minx = W, maxx = 0;
        for (int r = 0; r < BM; ++r) if (sQy[r] >= 0) {
            miny = min(miny, sQy[r]); maxy = max(maxy, sQy[r]); minx = min(minx, sQx[r]); maxx = max(maxx, sQx[r]);
        }
        int uy0, uy1, ux0, ux1;
        if (ww < 0) { uy0 = 0; uy1 = 1; ux0 = 0; ux1 = 1; }
        else if (FLASH_MODE) {
            uy0 = max(0, miny - wh / 2); uy1 = min(H, maxy + (wh + 1) / 2);
            ux0 = max(0, minx - ww / 2); ux1 = min(W, maxx + (ww + 1) / 2);
        } else {
            uy0 = min(max(miny - wh / 2, 0), H - wh); uy1 = min(H, min(max(maxy - wh / 2, 0), H - wh) + wh);
            ux0 = min(max(minx - ww / 2, 0), W - ww); ux1 = min(W, min(max(maxx - ww / 2, 0), W - ww) + ww);
        }
        sBounds[0] = uy0; sBounds[1] = uy1; sBounds[2] = ux0; sBounds[3] = ux1;
        sBounds[4] = max(1, ux1 - ux0); sBounds[5] = max(0, uy1 - uy0) * max(0, ux1 - ux0);
    }
    __syncthreads();

    const int g = lane >> 2, rla = wid * 16 + g, rlb = rla + 8;
    const int qya = sQy[rla], qyb = sQy[rlb];
    const bool vqa = qya >= 0, vqb = qyb >= 0;
    const float qxa = vqa ? (float)sQx[rla] : 0.0f, qxb = vqb ? (float)sQx[rlb] : 0.0f;
    const long long qsrc_a = sQsrc[rla], qsrc_b = sQsrc[rlb];
    float top_a = 0, left_a = 0, top_b = 0, left_b = 0;
    if (!FLASH_MODE && ww >= 0) {
        top_a = (float)min(max(qya - wh / 2, 0), H - wh); left_a = (float)min(max(qya - ww / 2, 0), W - ww);
        top_b = (float)min(max(qyb - wh / 2, 0), H - wh); left_b = (float)min(max(qyb - ww / 2, 0), W - ww);
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[D / 16];
#pragma unroll
    for (int i = 0; i < D / 16; ++i) wmma::fill_fragment(acc[i], 0.0f);
    float M_a = -INFINITY, M_b = -INFINITY, D_a = 0.0f, D_b = 0.0f;
    const float scale_log2e = (D == 128 ? 0.08838834764831845f : 0.125f) * 1.4426950408889634f;
    const int uy0 = sBounds[0], ux0 = sBounds[2], Nrect = sBounds[5], cols_rect = sBounds[4];
    (void)uy0;

    auto do_tile = [&](int p0, int plane, int nrect_local) {
        constexpr int VPR = D / 8;
        for (int v = tid; v < BN * VPR; v += blockDim.x) {
            int kj = v / VPR, d = (v % VPR) * 8;
            int idx = p0 + kj, ky = 0, kx = 0;
            bool vk; long long crow = 0;
            if (ww < 0) { vk = (idx < nctx); crow = idx; }
            else {
                int rr = idx / cols_rect, cc = idx % cols_rect;
                ky = uy0 + rr; kx = ux0 + cc;
                vk = (idx < nrect_local) && ky >= 0 && ky < H && kx >= 0 && kx < W;
                crow = (long long)plane * H * PW + (long long)ky * PW + kx;
            }
            if ((v % VPR) == 0) { sKy[kj] = ky; sKx[kj] = kx; }
            uint4 ka = make_uint4(0,0,0,0), va = make_uint4(0,0,0,0);
            if (vk) {
                ka = *reinterpret_cast<const uint4*>(K + crow * ldkv + kv_head * D + d);
                va = *reinterpret_cast<const uint4*>(V + crow * ldkv + kv_head * D + d);
            }
            *reinterpret_cast<uint4*>(sK + kj * LDK + d) = ka;
            *reinterpret_cast<uint4*>(sV + kj * LDK + d) = va;
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> sc[NT];
        float ma = -INFINITY, mb = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> kb;
            wmma::fill_fragment(sc[nt], 0.0f);
#pragma unroll
            for (int kk = 0; kk < D / 16; ++kk) {
                wmma::load_matrix_sync(kb, sK + (nt * 16) * LDK + kk * 16, LDK);
                wmma::mma_sync(sc[nt], qa[kk], kb, sc[nt]);
            }
#pragma unroll
            for (int z = 0; z < 8; ++z) {
                int col = nt * 16 + (lane & 3) * 2 + (z & 1) + ((z & 4) ? 8 : 0);
                int idx = p0 + col, ky = sKy[col], kx = sKx[col];
                bool isb = (z & 2) != 0;
                float qy = isb ? (float)qyb : (float)qya, qx = isb ? qxb : qxa;
                bool vq = isb ? vqb : vqa;
                float t = isb ? top_b : top_a, l = isb ? left_b : left_a;
                bool allowed = vq && (ww < 0 ? (idx < nctx) : (idx < nrect_local && ky >= 0 && ky < H && kx >= 0 && kx < W && (FLASH_MODE ? (ky >= qy - wh / 2 && ky < qy + wh / 2 && kx >= qx - ww / 2 && kx < qx + ww / 2) : (ky >= t && ky < t + wh && kx >= l && kx < l + ww))));
                float v = allowed ? (sc[nt].x[z] * scale_log2e) : -INFINITY;
                sc[nt].x[z] = v;
                if (!isb) ma = max(ma, v); else mb = max(mb, v);
            }
        }
        // Reduce row maxima inside each 4-lane row group (lanes 4g..4g+3).
        ma = max(ma, __shfl_xor_sync(0xffffffffu, ma, 1)); ma = max(ma, __shfl_xor_sync(0xffffffffu, ma, 2));
        mb = max(mb, __shfl_xor_sync(0xffffffffu, mb, 1)); mb = max(mb, __shfl_xor_sync(0xffffffffu, mb, 2));
        float nma = max(M_a, ma), nmb = max(M_b, mb);
        float sa_max = (nma == -INFINITY) ? 0.0f : nma, sb_max = (nmb == -INFINITY) ? 0.0f : nmb;
        float ca = (M_a == -INFINITY) ? 0.0f : exp2f(M_a - sa_max);
        float cb = (M_b == -INFINITY) ? 0.0f : exp2f(M_b - sb_max);
        M_a = nma; M_b = nmb;

        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> pf[NT];
        float psa = 0.0f, psb = 0.0f;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int z = 0; z < 8; ++z) {
                bool isb = (z & 2) != 0;
                float p = exp2f(sc[nt].x[z] - (isb ? sb_max : sa_max));
                pf[nt].x[z] = f2bf(p);
                if (!isb) psa += p; else psb += p;
            }
        }
        psa += __shfl_xor_sync(0xffffffffu, psa, 1); psa += __shfl_xor_sync(0xffffffffu, psa, 2);
        psb += __shfl_xor_sync(0xffffffffu, psb, 1); psb += __shfl_xor_sync(0xffffffffu, psb, 2);
        D_a = D_a * ca + psa; D_b = D_b * cb + psb;

#pragma unroll
        for (int ntd = 0; ntd < D / 16; ++ntd) {
#pragma unroll
            for (int z = 0; z < 8; ++z) acc[ntd].x[z] *= (z & 2) ? cb : ca;
#pragma unroll
            for (int kt = 0; kt < NT; ++kt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> vb;
                wmma::load_matrix_sync(vb, sV + (kt * 16) * LDK + ntd * 16, LDK);
                wmma::mma_sync(acc[ntd], pf[kt], vb, acc[ntd]);
            }
        }
        __syncthreads();
    };

    if (ww < 0) {
        for (int p0 = 0; p0 < nctx; p0 += BN) do_tile(p0, 0, nctx);
    } else {
        for (int p = 0; p < num_planes; ++p) for (int p0 = 0; p0 < Nrect; p0 += BN) do_tile(p0, p, Nrect);
    }

#pragma unroll
    for (int nt = 0; nt < D / 16; ++nt) {
#pragma unroll
        for (int z = 0; z < 8; z += 2) {
            bool isb = (z & 2) != 0;
            long long orow = isb ? qsrc_b : qsrc_a;
            float den = max(isb ? D_b : D_a, 1e-20f);
            bool ok = isb ? vqb : vqa;
            int cbase = nt * 16 + (lane & 3) * 2 + ((z & 4) ? 8 : 0);
            if (ok) {
                O[orow * ldo + head * D + cbase] = f2bf(acc[nt].x[z] / den);
                O[orow * ldo + head * D + cbase + 1] = f2bf(acc[nt].x[z + 1] / den);
            }
        }
    }
}

template <int D, bool FLASH_MODE>
static void launch_reg_attn(const void* Q, const void* K, const void* V, void* O,
                            int QT, int H, int W, int PW, int num_planes, int heads, int wh, int ww, int nctx) {
    constexpr int BH = WmmaConfig<D>::BH, BW = WmmaConfig<D>::BW;
    int tiles = ((H + BH - 1) / BH) * ((W + BW - 1) / BW) * QT;
    size_t q_bytes = WmmaConfig<D>::BM * (D + 8) * sizeof(bf16);
    size_t kv_bytes = 2ULL * WmmaConfig<D>::BN * (D + 8) * sizeof(bf16);
    size_t work = ((q_bytes > kv_bytes ? q_bytes : kv_bytes) + 255) & ~size_t(255);
    size_t smem = work + ((3 * WmmaConfig<D>::BM + 2 * WmmaConfig<D>::BN + 8) * 4) + 64;
    static bool init = false;
    if (!init) {
        cudaFuncSetAttribute(k_attention_reg<D, FLASH_MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        cudaFuncAttributes attr{}; cudaFuncGetAttributes(&attr, k_attention_reg<D, FLASH_MODE>);
        (void)attr;
        init = true;
    }
    int ldq = D * heads, ldo = D * heads, ldkv = (ww < 0 ? 3072 : (FLASH_MODE ? 128 : 3072));
    dim3 grid(tiles, heads);
    k_attention_reg<D, FLASH_MODE><<<grid, WmmaConfig<D>::BM * 2, smem>>>((const bf16*)Q, (const bf16*)K, (const bf16*)V, (bf16*)O,
        QT * H * W, H, W, PW, num_planes, nctx, ldq, ldkv, ldo, wh, ww, 0);
    CUDA_CHECK_KERNEL();
}


void launch_self_attention_dit(const void* Q, const void* ctxK, const void* ctxV, void* O,
                               int QT, int H, int W, int PW, int num_planes, int heads, int wh, int ww) {
    if (g_fast_attention) launch_reg_attn<128, false>(Q, ctxK, ctxV, O, QT, H, W, PW, num_planes, heads, wh, ww, 0);
    else launch_attn_common<128, false>(Q, ctxK, ctxV, O, QT, H, W, PW, num_planes, heads, wh, ww, 0);
}
void launch_cross_attention_dit(const void* Q, const void* crossK, const void* crossV, void* O,
                                int QT, int H, int W, int heads, int nctx) {
    if (g_fast_attention) launch_reg_attn<128, false>(Q, crossK, crossV, O, QT, H, W, W, 1, heads, 22, -1, nctx);
    else launch_attn_common<128, false>(Q, crossK, crossV, O, QT, H, W, W, 1, heads, 22, -1, nctx);
}
void launch_self_attention_fd(const void* Q, const void* ctxK, const void* ctxV, void* O,
                              int QT, int H, int W, int PW, int num_planes) {
    if (g_fast_attention) launch_reg_attn<64, true>(Q, ctxK, ctxV, O, QT, H, W, PW, num_planes, 8, 24, 24, 0);
    else launch_attn_common<64, true>(Q, ctxK, ctxV, O, QT, H, W, PW, num_planes, 8, 24, 24, 0);
}


// ------------------------------ FlashDecoder helpers ------------------------------

__global__ void k_fd_latent_prep(const bf16* lat, const float* mean, const float* std_, bf16* out, int lt, int span) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)span * 48) return;
    int s = (int)(i / 48), c = (int)(i % 48);
    long long idx = (long long)c * (16 * span) + (long long)lt * span + s;
    bf16 prod_b = f2bf(bf2f(lat[idx]) * std_[c]);
    bf16 res = f2bf(bf2f(prod_b) + mean[c]);
    out[(long long)s * 48 + c] = res;
}
void launch_fd_latent_prep(const void* latents_full, const void* mean, const void* std_, void* out,
                           int latent_time, int H, int W) {
    int span = H * W;
    long long n = (long long)span * 48;
    k_fd_latent_prep<<<(int)((n + 255) / 256), 256>>>((const bf16*)latents_full, (const float*)mean, (const float*)std_, (bf16*)out, latent_time, span);
    CUDA_CHECK_KERNEL();
}

__global__ void k_fd_stem_input(const bf16* lq, bf16* out, int step, int H, int W, int Hv, int Wv) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int span = H * W;
    if (i >= (long long)4 * span * 768) return;
    int ci = (int)(i % 768);
    int row = (int)(i / 768);
    int f = row / span, s = row % span, y = s / W, x = s % W;
    int gt = (step == 0) ? 0 : (4 * step - 3 + f);
    int oc = ci / 256, rc = ci % 256, ph = rc / 16, pw = rc % 16;
    long long src = (long long)oc * (61LL * Hv * Wv) + (long long)gt * Hv * Wv + (long long)(y * 16 + ph) * Wv + (x * 16 + pw);
    out[i] = lq[src];
}
void launch_fd_stem_input(const void* lq_ncthw, void* out, int step, int H, int W, int total_lq_t) {
    (void)total_lq_t;
    long long n = (long long)4 * H * W * 768;
    k_fd_stem_input<<<(int)((n + 255) / 256), 256>>>((const bf16*)lq_ncthw, (bf16*)out, step, H, W, H * 16, W * 16);
    CUDA_CHECK_KERNEL();
}

__global__ void k_fd_early_pack(const bf16* feat, bf16* out, int span) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)span * 192) return;
    int s = (int)(i / 192), k = (int)(i % 192), f = k / 48, c = k % 48;
    out[i] = feat[((long long)f * span + s) * 48 + c];
}
void launch_fd_early_pack(const void* stem_feat, void* out_early, int H, int W) {
    int span = H * W;
    long long n = (long long)span * 192;
    k_fd_early_pack<<<(int)((n + 255) / 256), 256>>>((const bf16*)stem_feat, (bf16*)out_early, span);
    CUDA_CHECK_KERNEL();
}

__global__ void k_fd_kv_norm(bf16* qkv, const float* kn, const float* vn, float eps) {
    __shared__ float s[4][64];
    int row = blockIdx.x, tid = threadIdx.x; // 256 threads
    int g = tid / 64, lane = tid % 64;
    // groups 0,1: K heads; 2,3: V heads
    int base = (g < 2) ? (512 + g * 64) : (640 + (g - 2) * 64);
    bf16* p = qkv + (long long)row * 768 + base;
    float x = bf2f(p[lane]);
    s[g][lane] = x * x;
    __syncthreads();
    // reduce 64 values within each group
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (lane < stride) s[g][lane] += s[g][lane + stride];
        __syncthreads();
    }
    float inv = rsqrtf(s[g][0] / 64.0f + eps);
    const float* w = (g < 2) ? kn : vn;
    p[lane] = f2bf(x * inv * w[lane]);
}
void launch_fd_kv_norm(void* qkv, const void* kn, const void* vn, int rows, float eps) {
    k_fd_kv_norm<<<rows, 256>>>((bf16*)qkv, (const float*)kn, (const float*)vn, eps);
    CUDA_CHECK_KERNEL();
}

__global__ void k_fd_q_rope(const bf16* qkv, const float* cs, const float* sn, bf16* out,
                            int span, int H, int W, int base_t) {
    int row = blockIdx.x, pid = threadIdx.x; // 256 pairs = 8 heads * 32
    int head = pid / 32, pair = pid % 32;
    int d0 = head * 64 + pair * 2, d1 = d0 + 1;
    int s = row % span;
    int tpos = base_t + row / span;
    long long ti = ((long long)tpos * span + s) * 64;
    float x0 = bf2f(qkv[(long long)row * 768 + d0]);
    float x1 = bf2f(qkv[(long long)row * 768 + d1]);
    float c0 = cs[ti + pair * 2], s0 = sn[ti + pair * 2];
    out[(long long)row * 512 + d0] = f2bf(x0 * c0 - x1 * s0);
    out[(long long)row * 512 + d1] = f2bf(x0 * s0 + x1 * c0);
}
void launch_fd_q_rope(const void* qkv, const void* cos_, const void* sin_, void* out, int rows, int span, int H, int W, int base_t) {
    k_fd_q_rope<<<rows, 256>>>((const bf16*)qkv, (const float*)cos_, (const float*)sin_, (bf16*)out, span, H, W, base_t);
    CUDA_CHECK_KERNEL();
}

__global__ void k_fd_context(const bf16* pastK, const bf16* pastV, const bf16* qkv,
                             const float* cs, const float* sn, bf16* ctxK, bf16* ctxV,
                             int ppast, int H, int W, int PW) {
    __shared__ float krow[128];
    int b = blockIdx.x, tid = threadIdx.x;
    int x = b % PW, t = b / PW, y = t % H, p = t / (H); // wrong order fix below: b/(H*PW)
    p = b / (H * PW);
    y = (b / PW) % H;
    x = b % PW;
    long long out_idx = ((long long)p * H * PW + (long long)y * PW + x) * 128 + tid;
    bool vx = x < W;
    long long src_row = (long long)p * (H * W) + (long long)y * W + x;
    const bf16 *kp, *vp;
    long long kstride = 128, vstride = 128, koff = 0, voff = 0;
    if (p < ppast) { kp = pastK; vp = pastV; }
    else {
        int cp = p - ppast;
        src_row = (long long)cp * (H * W) + (long long)y * W + x;
        kp = qkv; vp = qkv; kstride = 768; vstride = 768; koff = 512; voff = 640;
    }
    krow[tid] = vx ? bf2f(kp[src_row * kstride + koff + tid]) : 0.0f;
    __syncthreads();
    float kout = 0.0f;
    if (vx) {
        int d_in_head = tid & 63;
        int partner = (tid & ~63) + (d_in_head ^ 1);
        long long ti = ((long long)p * (H * W) + (long long)y * W + x) * 64 + d_in_head;
        float c = cs[ti], s = sn[ti];
        if ((tid & 1) == 0) kout = krow[tid] * c - krow[partner] * s;
        else kout = krow[partner] * s + krow[tid] * c;
    }
    ctxK[out_idx] = f2bf(kout);
    ctxV[out_idx] = vx ? vp[src_row * vstride + voff + tid] : bf16(0);
}
void launch_fd_context(const void* pastK, const void* pastV, const void* qkv, const void* cos_, const void* sin_,
                       void* ctxK, void* ctxV, int ppast, int pcur, int H, int W, int PW) {
    k_fd_context<<<(H * PW * (ppast + pcur)), 128>>>((const bf16*)pastK, (const bf16*)pastV, (const bf16*)qkv,
        (const float*)cos_, (const float*)sin_, (bf16*)ctxK, (bf16*)ctxV, ppast, H, W, PW);
    CUDA_CHECK_KERNEL();
}

__global__ void k_fd_commit(const bf16* qkv, bf16* ck, bf16* cv, int n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)n * 128) return;
    int r = (int)(i / 128), c = (int)(i % 128);
    ck[i] = qkv[(long long)r * 768 + 512 + c];
    cv[i] = qkv[(long long)r * 768 + 640 + c];
}
void launch_fd_commit_cache(const void* qkv, void* cacheK, void* cacheV, int cur_tokens) {
    long long n = (long long)cur_tokens * 128;
    k_fd_commit<<<(int)((n + 255) / 256), 256>>>((const bf16*)qkv, (bf16*)cacheK, (bf16*)cacheV, cur_tokens);
    CUDA_CHECK_KERNEL();
}

__global__ void k_fd_tp_add(const bf16* tp, const bf16* late, bf16* out, int span) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)4 * span * 512) return;
    int c = (int)(i % 512), r = (int)(i / 512), f = r / span, s = r % span;
    float a = bf2f(tp[(long long)s * 2048 + f * 512 + c]);
    float b = bf2f(late[i]);
    out[i] = f2bf(a + b);
}
void launch_fd_temporal_reorder_add(const void* tp_out, const void* late, void* out, int span) {
    long long n = (long long)4 * span * 512;
    k_fd_tp_add<<<(int)((n + 255) / 256), 256>>>((const bf16*)tp_out, (const bf16*)late, (bf16*)out, span);
    CUDA_CHECK_KERNEL();
}

__global__ void k_fd_pixels(const bf16* in, uint8_t* out, int step, int H, int W, int Wpix) {
    int emit = (step == 0) ? 1 : 4;
    long long total = (long long)emit * H * 16 * Wpix * 3;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int c = (int)(i % 3);
    long long t1 = i / 3;
    int x = (int)(t1 % Wpix);
    int y = (int)((t1 / Wpix) % (H * 16));
    int fo = (int)(t1 / ((long long)Wpix * H * 16));
    int fsrc = (step == 0) ? 3 : fo;
    int global_frame = (step == 0) ? 0 : (4 * step - 3 + fo);
    int y0 = y / 16, x0 = x / 16, dy = y % 16, dx = x % 16;
    int src_row = (fsrc * H + y0) * W + x0;
    float v = bf2f(in[(long long)src_row * 768 + c * 256 + dy * 16 + dx]);
    v = fminf(1.0f, fmaxf(-1.0f, v));
    int u = (int)rintf((v + 1.0f) * 127.5f);
    u = min(255, max(0, u));
    out[((long long)global_frame * H * 16 * Wpix + (long long)y * Wpix + x) * 3 + c] = (uint8_t)u;
}
void launch_fd_pixels_u8(const void* sp2_out, void* out_u8, int step, int span, int pixel_w) {
    int H = span / 80, W = 80;
    int emit = (step == 0) ? 1 : 4;
    long long n = (long long)emit * H * 16 * pixel_w * 3;
    k_fd_pixels<<<(int)((n + 255) / 256), 256>>>((const bf16*)sp2_out, (uint8_t*)out_u8, step, H, W, pixel_w);
    CUDA_CHECK_KERNEL();
}

__global__ void k_dit_unpatch(const float* c, const float* b, const float* noise, bf16* lat,
                              int T, int start_latent, int span_l, int lh, int lw) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)48 * T * span_l;
    if (i >= total) return;
    int ch = (int)(i / (T * span_l));
    long long rem = i % (T * span_l);
    int t = (int)(rem / span_l);
    int s = (int)(rem % span_l);
    int y = s / lw, x = s % lw;
    int py = y & 1, px = x & 1;
    int tok = t * (lh / 2) * (lw / 2) + (y / 2) * (lw / 2) + (x / 2);
    int col = (py * 2 + px) * 48 + ch;
    bf16 pb = f2bf(c[(long long)tok * 192 + col] + b[col]);
    float res = noise[i] - bf2f(pb);
    int gt = start_latent + t;
    lat[(long long)ch * (16 * span_l) + (long long)gt * span_l + s] = f2bf(res);
}
void launch_dit_unpatch_noise(const void* cfloat, const void* bias, const void* noise, void* latents_full,
                              int T, int start_latent, int span, int lh, int lw) {
    long long n = (long long)48 * T * span;
    k_dit_unpatch<<<(int)((n + 255) / 256), 256>>>((const float*)cfloat, (const float*)bias, (const float*)noise, (bf16*)latents_full, T, start_latent, span, lh, lw);
    CUDA_CHECK_KERNEL();
}

__global__ void k_commit_dit(const bf16* pastK, const bf16* pastV, const bf16* curK, const bf16* qkv_v,
                              const int* src_code, bf16* nextK, bf16* nextV, int span) {
    int dst_plane = blockIdx.x / span;
    int s = blockIdx.x % span;
    int code = src_code[dst_plane];
    long long src_row = (code >= 1000) ? ((long long)(code - 1000) * span + s) : ((long long)code * span + s);
    const bf16* kp = (code >= 1000) ? curK : pastK;
    long long krow = src_row;
    const bf16* vp = (code >= 1000) ? (qkv_v) : pastV;
    long long vrow = src_row, vstride = (code >= 1000) ? 9216 : 3072, voff = (code >= 1000) ? 6144 : 0;
    if (code >= 1000) { /* vrow indexes qkv base pointer passed at V offset */ }
    long long dst_row = (long long)dst_plane * span + s;
    for (int d = threadIdx.x; d < 3072; d += blockDim.x) {
        nextK[dst_row * 3072 + d] = kp[krow * 3072 + d];
        nextV[dst_row * 3072 + d] = vp[vrow * vstride + voff + d];
    }
}

void launch_commit_dit_cache(const void* pastK, const void* pastV, const void* curK_spatial, const void* qkv_v,
                             const void* commit_src, void* nextK, void* nextV,
                             int dst_planes, int H, int W, int span) {
    (void)H; (void)W;
    k_commit_dit<<<dst_planes * span, 256>>>((const bf16*)pastK, (const bf16*)pastV,
        (const bf16*)curK_spatial, (const bf16*)qkv_v, (const int*)commit_src,
        (bf16*)nextK, (bf16*)nextV, span);
    CUDA_CHECK_KERNEL();
}
