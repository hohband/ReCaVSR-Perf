#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

using bf16 = __nv_bfloat16;

namespace recavsr {

enum class GemmEpilogue : int { None = 0, GeluTanh = 1, SiLU = 2 };

// C[M,N] = A[M,K] * B[N,K]^T + bias[N]. B is the checkpoint's native layout.
void gemm(const bf16* a, const bf16* b, const bf16* bias, bf16* c,
          int m, int n, int k, GemmEpilogue epilogue, cudaStream_t stream);

void add_residual_gate(bf16* hidden, const bf16* value, const float* gate,
                       int rows, int channels, cudaStream_t stream);
void add_residual(bf16* hidden, const bf16* value, int64_t count, cudaStream_t stream);
void add_tensors(bf16* hidden, const bf16* a, const bf16* b, int64_t count, cudaStream_t stream);
void rms_norm(const bf16* x, const float* weight, bf16* y, int rows, int channels,
              float eps, cudaStream_t stream);
void layer_norm(const bf16* x, const float* weight, const float* bias,
                const float* scale, const float* shift, bf16* y,
                int rows, int channels, float eps, cudaStream_t stream);
void swiglu(const bf16* gate_up, const bf16* bias, bf16* out, int rows,
            int hidden, cudaStream_t stream);
void gelu(const bf16* x, bf16* y, int64_t count, cudaStream_t stream);
void channel_rms_silu(const bf16* x, const float* weight, bf16* y,
                      int rows, int channels, cudaStream_t stream);
void preprocess_b1(const uint8_t* rgb, bf16* lq, cudaStream_t stream);

// Causal (4,3,3) convolutions; level 1 is RGB/pixel-unshuffle -> 2048,
// level 2 is the previous level's NTHWC features -> 3072.
void lq_conv(const bf16* input, const bf16* weight, const bf16* bias,
             bf16* output, bf16* workspace_a, bf16* workspace_c,
             int level, cudaStream_t stream);

// Split fused DiT QKV, apply across-heads RMSNorm and spatial FP32 RoPE.
void prepare_dit_qkv(const bf16* qkv, const bf16* bias, const float* qnorm,
                     const float* knorm, const float* spatial_cos,
                     const float* spatial_sin, bf16* q, bf16* k, bf16* v,
                     int tokens, int spatial_span, cudaStream_t stream);

struct LocalAttentionParams {
  const bf16* q;
  const bf16* current_k;
  const bf16* current_v;
  const bf16* past_k;
  const bf16* past_v;
  bf16* out;
  const int* slots;          // DiT physical slots; nullptr means chronological full history.
  const int* past_positions; // DiT temporal positions.
  const int* query_positions;
  const float* temporal_cos; // DiT [position, temporal_dim/2].
  const float* temporal_sin;
  const float* decoder_cos;  // Decoder [relative_frame, y, x, 64].
  const float* decoder_sin;
  int height, width, query_frames, past_capacity, heads, kv_heads, dim, temporal_dim;
  int window_h, window_w;
};
void local_attention(const LocalAttentionParams& p, cudaStream_t stream);
void local_attention_warp(const LocalAttentionParams& p, cudaStream_t stream);

// Prompt cross-attention: Q[tokens,24,128], K/V[512,24,128].
void cross_attention(const bf16* q, const bf16* k, const bf16* v, bf16* out,
                     int tokens, cudaStream_t stream);
void cross_attention_warp(const bf16* q, const bf16* k, const bf16* v, bf16* out,
                          int tokens, cudaStream_t stream);

void prepare_patch_noise(const float* noise, bf16* out, int frames, cudaStream_t stream);
void prepare_patch_recycle(const bf16* recycle, bf16* out, int frames, cudaStream_t stream);
void finish_dit(const bf16* prediction, const float* noise, float* all_latents,
                bf16* recycle, int step, int frames, cudaStream_t stream);
void pack_lr_stem(const bf16* lq, bf16* packed, cudaStream_t stream);
void prepare_flash_qkv(const bf16* qkv, const bf16* bias, bf16* q, bf16* k, bf16* v,
                       int tokens, cudaStream_t stream);
void gather_lr_group(const bf16* features, bf16* grouped, int step, cudaStream_t stream);
void gather_lr_late(const bf16* features, bf16* gathered, cudaStream_t stream);
void prepare_refinement(const bf16* temporal, const bf16* late, bf16* hidden,
                        int step, cudaStream_t stream);
void finish_decoder(const bf16* pixels, uint8_t* rgb, int step, cudaStream_t stream);
void prepare_latent_projection(const float* latents, const float* mean, const float* std,
                               bf16* out, cudaStream_t stream);
void commit_dit_cache(const bf16* k, const bf16* v, bf16* cache_k, bf16* cache_v,
                      const int* src, int capacity, cudaStream_t stream);
void apply_dit_temporal(bf16* q, bf16* k, int frames, const int* positions,
                        const float* cos, const float* sin, cudaStream_t stream);
void apply_decoder_rope(bf16* q, bf16* k, int frames, int past,
                        const float* cos, const float* sin, cudaStream_t stream);
void apply_decoder_rope_past(const bf16* input, bf16* output, int past,
                             const float* cos, const float* sin, cudaStream_t stream);

} // namespace recavsr
