#pragma once

// Host-callable launch wrappers implemented in kernels.cu. Pure CUDA runtime/driver ABI.

void launch_patchify_f32(const void* in_ncthw, void* out_mk, int T, int H, int W);
void launch_patchify_bf16(const void* in_ncthw, void* out_mk, int T, int time_offset, int Ctime, int H, int W, bool zero);
void launch_add_bf16(const void* a, const void* b, void* out, long long n);
void launch_bias_bf16(const void* cfloat, const void* bias_f32, void* out_bf16, long long n, int N);
void launch_ln_mod(const void* x, const void* w, const void* b, const void* shift, const void* scale,
                   void* out, int rows, int N, float eps);
void launch_rms_rows(const void* x, void* out, const void* weight, int rows, int N, int in_stride, int out_stride, float eps);
void launch_gated_residual(void* hidden, const void* proj, const void* gate, int rows, int N);
void launch_ffn_residual(const void* cfloat, const void* bias, void* hidden, const void* gate, int rows, int N);
void launch_bias_silu(const void* cfloat, const void* bias, void* out, long long n, int N);
void launch_sim_int8_quant(void* w_bf, int N, int K, int G);
void launch_gelu_bias(const void* cfloat, const void* bias, void* out, long long n, int N);
void launch_swiglu_bias(const void* cfloat, const void* bias, void* out, int rows, int hiddenN);
void launch_dit_q_prep(const void* qkv, const void* nq, const void* nk,
                       const void* sp_cos, const void* sp_sin, const void* tm_cos, const void* tm_sin,
                       const void* query_tpos, int rows, int span, int H, int W,
                       void* q_rot, void* k_spatial);
void launch_dit_context(const void* pastK, const void* pastV, const void* curK_spatial, const void* qkv_v,
                        const void* plane_tpos, const void* tm_cos, const void* tm_sin, void* ctxK, void* ctxV,
                        int ppast, int pcur, int H, int W, int PW, int span);
void launch_commit_dit_cache(const void* pastK, const void* pastV, const void* curK_spatial, const void* qkv_v,
                             const void* commit_src, void* nextK, void* nextV,
                             int dst_planes, int H, int W, int span);

void launch_conv1_im2col(const void* lq_ncthw, void* im2col, int m0, int mrows, int total_lq_t,
                         int Hv, int Wv, int base_e1);
void launch_conv2_im2col(const void* conv1_feat, void* im2col, int m0, int mrows, int base_e2, int ring_slots);
void launch_conv_norm_silu(const void* cfloat, const void* bias, const void* weight, void* out,
                           int mrows, int C, long long dst_row0, int ring_slots);

void launch_self_attention_dit(const void* Q, const void* ctxK, const void* ctxV, void* O,
                               int QT, int H, int W, int PW, int num_planes, int heads, int wh, int ww);
void launch_cross_attention_dit(const void* Q, const void* crossK, const void* crossV, void* O,
                                int QT, int H, int W, int heads, int nctx);
void launch_self_attention_fd(const void* Q, const void* ctxK, const void* ctxV, void* O,
                              int QT, int H, int W, int PW, int num_planes);

void launch_fd_latent_prep(const void* latents_full, const void* mean, const void* std_, void* out,
                           int latent_time, int H, int W);
void launch_fd_stem_input(const void* lq_ncthw, void* out, int step, int H, int W, int total_lq_t);
void launch_fd_early_pack(const void* stem_feat, void* out_early, int H, int W);
void launch_fd_kv_norm(void* qkv, const void* kn, const void* vn, int rows, float eps);
void launch_fd_q_rope(const void* qkv, const void* cos_, const void* sin_, void* out, int rows, int span, int H, int W, int base_t);
void launch_fd_context(const void* pastK, const void* pastV, const void* qkv, const void* cos_, const void* sin_,
                       void* ctxK, void* ctxV, int ppast, int pcur, int H, int W, int PW);
void launch_fd_commit_cache(const void* qkv, void* cacheK, void* cacheV, int cur_tokens);
void launch_fd_temporal_reorder_add(const void* tp_out, const void* late, void* out, int span);
void launch_fd_pixels_u8(const void* sp2_out, void* out_u8, int step, int span, int pixel_w);
void launch_dit_unpatch_noise(const void* cfloat, const void* bias, const void* noise, void* latents_full,
                              int T, int start_latent, int span, int lh, int lw);


void set_fast_attention(int enabled);
