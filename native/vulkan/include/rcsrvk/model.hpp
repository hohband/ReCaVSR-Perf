// Public declarations of the ReCaVSR native Vulkan executor.
//
// The interface mirrors the CUDA executor (native/cuda/include/rcsr/model.hpp)
// so that the main program can be written the same way for both backends.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace rcsvk {

struct Impl;

// The host orchestration of the ReCaVSR pipeline.
//
// The executor owns the Vulkan device, the weight package and every compute
// pipeline; the kernels themselves live in the shader families (kern_gemm,
// kern_norms, kern_attn, kern_lq, kern_misc).
class Executor {
 public:
  Executor();
  ~Executor();

  // Opens the weight package, creates the device and every compute pipeline.
  bool init(const std::string& pack_path, std::string* error);
  void destroy();

  // Quantises the weights of the GEMMs to INT8 with a scale per output
  // channel.  The BF16 weights of the DiT are 10.60 GB and do not fit into
  // the 8 GB of the target card; with this the device only holds the INT8
  // weights (5.30 GB).  It has to be set before init().
  void set_int8_weights(bool enabled) { int8_weights = enabled; }

  // Submits and waits after every dispatch.  This is the default: a single
  // submission with thousands of dispatches makes the NVIDIA driver lose the
  // device (VK_ERROR_DEVICE_LOST).  It has to be set before init().
  void set_sync_dispatch(bool enabled) { sync_dispatch = enabled; }

  // Keeps the feed forward weights of the DiT in the host memory and uploads
  // them into a staging buffer right before the GEMM that needs them.  The
  // INT8 weights are 4.38 GB and the feed forward part is 2.64 GB of it; with
  // the streaming the device holds 1.74 GB of weights, which fits next to the
  // activations on the 8 GB target.  It has to be set before init().
  void set_stream_weights(bool enabled) { stream_weights = enabled; }

  // Runs the full pipeline over one video; returns the RGB frames.
  // frames_in:  [T][H][W][3] uint8 (the decoded low resolution RGB frames).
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

  int out_h() const;
  int out_w() const;

  // The wall clock time of the last block that was submitted.
  double last_step_ms() const;
  const char* last_error() const;

 private:
  void lq_project(Impl& e, int valid, int rgb_frames, int block_start, int latent_frames,
                  int tokens);
  void dit_blocks(Impl& e, int step, int latent_frames, int tokens);
  void fd_step(Impl& e, int f, int latent_frames, int take, int lr_offset, int rgb_offset,
               int block_start, int valid);
  void fd_stack(Impl& e, bool refinement, int step, int current_frames, int tokens);

  std::unique_ptr<Impl> impl_;
  bool int8_weights = false;
  bool sync_dispatch = true;
  bool stream_weights = false;
};

}  // namespace rcsvk
