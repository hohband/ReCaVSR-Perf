// Public declarations of the ReCaVSR native CUDA executor.
#pragma once

#include <cuda_runtime.h>

#include <memory>
#include <string>

#include "rcsr/gemm.hpp"

namespace rcsr {

// ---------------------------------------------------------------- kernels
void layernorm_fp32(const void* x, const void* weight, const void* bias, void* y, int M,
                    int N, float eps, cudaStream_t stream);
void rmsnorm_bf16(const void* x, const void* weight, void* y, int M, int N, float eps,
                  cudaStream_t stream);
void scale_shift_bf16(const void* x, const void* scale, const void* shift, void* y, int M,
                      int N, cudaStream_t stream);
void scale_shift_out_bf16(const void* x, const void* scale, const void* shift, void* y,
                          int M, int N, cudaStream_t stream);
void residual_gate_bf16(const void* hidden, const void* x, const void* gate, void* out,
                        int M, int N, cudaStream_t stream);
void residual_add_bf16(const void* a, const void* b, void* out, int count,
                       cudaStream_t stream);
void silu_bf16(const void* x, void* y, int count, cudaStream_t stream);
void split_rope_qkv(const void* qkv, const void* norm_q, const void* norm_k,
                    const void* spatial_cos, const void* spatial_sin, void* q_out,
                    void* k_out, void* v_out, int M, int heads, int dim,
                    int tokens_per_latent, float eps, cudaStream_t stream);

void attn_dit_local(const void* q, const void* ck, const void* cv, const void* pk,
                    const void* pv, const void* slots, const void* ppos, const void* qpos,
                    const void* cos, const void* sin, void* out, int frames, int height,
                    int width, int heads, int dim, int window_h, int window_w, int cap,
                    int tokens_per_latent, int rope_pairs, cudaStream_t stream);
void attn_flash_local(const void* q, const void* k, const void* v, void* out,
                      const void* cos_t, const void* sin_t, const void* cos_h,
                      const void* sin_h, const void* cos_w, const void* sin_w, int height,
                      int width, int qf, int nf, int q_offset, int group_size,
                      int temporal_window, int window_size, int dim, int tokens_per_frame,
                      int query_frame_base, int heads, int kv_groups, int cache_frames,
                      cudaStream_t stream);
void attn_dense(const void* q, const void* k, const void* v, void* out, int rows, int keys,
                int heads, int dim, cudaStream_t stream);

void lq_unshuffle(const void* rgb, void* out, int T, int H, int W, cudaStream_t stream);
void lq_im2col_rgb(const void* unsh, void* A, int rows, int K, int gx, int gy, int cdim,
                   int taps, int out_base, int buffer_base, int stride_t, int stride_y,
                   int stride_x, int row_base, cudaStream_t stream);
void lq_im2col_tokens(const void* src, void* A, int rows, int K, int out_w, int out_h,
                      int src_w, int src_h, int cdim, int taps, int out_base, int buffer_base,
                      int stride_t, int stride_y, int stride_x, int row_base,
                      cudaStream_t stream);
void lq_channel_norm_silu(void* x, int positions, int channels, const void* weight,
                          float eps, cudaStream_t stream);

void gemm_nt(const void* a, const void* b, const void* bias, void* c, int M, int N, int K,
             GemmOut out, GemmAct act, cudaStream_t stream);

// --------------------------------------------------------------- executor
struct Impl;

class Executor {
 public:
  Executor();
  ~Executor();

  bool init(const std::string& pack_path, std::string* error);
  void destroy();

  // Runs the full B1 pipeline over one video; returns the RGB frames.
  // frames_in: [T][H][W][3] uint8 (decoded low resolution RGB).
  // frames_out: [T][out_h][out_w][3] uint8.
  bool run(const uint8_t* frames_in, int T, int H, int W, uint8_t* frames_out,
           bool reset_state);

  // Optional diagnostic dump of the per-step DiT latents (FP32).
  void set_latent_dump(const std::string& directory);

  // Optional diagnostic dump of the DiT hidden states (BF16), one file per
  // layer boundary, so a single layer can be compared with the reference.
  void set_hidden_dump(const std::string& directory, int layers);

  // Optional diagnostic dump of one block's attention output.
  void set_detail_layer(int layer);

  // Optional per-layer timing of the self attention kernel.
  void set_profile_attention(bool enabled);

  // Optional timing of the named pipeline stages (LQ conditioning, the DiT
  // blocks, the FlashDecoder, ...).
  void set_profile_stages(bool enabled);

  // Optional diagnostic dump of the LQ conditioning intermediates (first block).
  void set_lq_dump(const std::string& directory);

  // Optional diagnostic dump of the FlashDecoder stage tensors (BF16), one
  // file per stage, so the decoder can be compared with the reference stage
  // by stage.  Only the first `frames` decoded frames are written.
  void set_fd_dump(const std::string& directory, int frames);

  int out_h() const;
  int out_w() const;
  double last_step_ms() const;
  const char* last_error() const;

 private:
  void lq_project(Impl& e, int valid, int rgb_frames, int block_start, int latent_frames,
                  int tokens, cudaStream_t stream);
  void dit_blocks(Impl& e, int step, int latent_frames, int tokens, cudaStream_t stream);
  void fd_step(Impl& e, int f, int latent_frames, int take, int lr_offset, int rgb_offset,
               int block_start, int valid, cudaStream_t stream);
  void fd_stack(Impl& e, bool refinement, int step, int current_frames, int tokens,
                cudaStream_t stream);

  std::unique_ptr<Impl> impl_;
};

}  // namespace rcsr
