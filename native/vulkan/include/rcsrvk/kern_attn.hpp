// Host launcher for the ReCaVSR attention compute shaders.
//
// Mirrors the CUDA API in native/cuda/include/rcsr/model.hpp (the "kernels"
// section): attn_dit_local, attn_flash_local and attn_dense.  The buffer
// order of every method is the order of the CUDA signature, so the binding
// indices of the shaders line up with the descriptors bound here.
//
// The push constant structs are plain PODs; the field order and the field
// types are the contract with the shaders (see the header comment of every
// .comp file).
#pragma once

#include "rcsrvk/vk.hpp"

#include <cmath>

namespace rcsvk {

// The CUDA kernels scale the scores with
//   (float)(pow((double)dim, -0.5) * 1.4426950408889634)
// GLSL has no double precision, so the host evaluates the constant in double
// precision and hands the result to the shader unchanged.
inline float attn_score_scale(int dim) {
  return static_cast<float>(std::pow(static_cast<double>(dim), -0.5) * 1.4426950408889634);
}

// Push constant block of shaders/attn_dit_local.comp.
struct AttnDitLocalParams {
  int frames;
  int height;
  int width;
  int heads;
  int dim;
  int window_h;
  int window_w;
  int cap;
  int tokens_per_latent;
  int rope_pairs;
  float scale;
};

// Push constant block of shaders/attn_flash_local.comp.
struct AttnFlashLocalParams {
  int height;
  int width;
  int qf;
  int nf;
  int q_offset;
  int group_size;
  int temporal_window;
  int window_size;
  int dim;
  int tokens_per_frame;
  int query_frame_base;
  int heads;
  int kv_groups;
  int cache_frames;
  int column_count;
  int column_shift;
  float scale;
};

// Push constant block of shaders/attn_dense.comp.
struct AttnDenseParams {
  int rows;
  int keys;
  int heads;
  int dim;
  float scale;
};

struct AttnKernels {
  Device* device = nullptr;
  Pipeline dit_local{}, flash_local{}, dense{};

  // Creates every pipeline from the embedded SPIR-V modules.
  bool init(Device& d) {
    device = &d;

    const SpirvModule* module = find_spirv("attn_dit_local");
    if (module == nullptr) return false;
    if (!d.createPipeline(&dit_local, module->code, module->words, 11,
                           sizeof(AttnDitLocalParams))) {
      return false;
    }

    module = find_spirv("attn_flash_local");
    if (module == nullptr) return false;
    if (!d.createPipeline(&flash_local, module->code, module->words, 10,
                           sizeof(AttnFlashLocalParams))) {
      return false;
    }

    module = find_spirv("attn_dense");
    if (module == nullptr) return false;
    if (!d.createPipeline(&dense, module->code, module->words, 4,
                           sizeof(AttnDenseParams))) {
      return false;
    }
    return true;
  }

  void destroy() {
    if (device == nullptr) return;
    device->destroyPipeline(&dit_local);
    device->destroyPipeline(&flash_local);
    device->destroyPipeline(&dense);
    device = nullptr;
  }

  // DiT local ("paired latent") self attention.
  //
  //   q / out : [tokens][heads][dim] BF16
  //   ck / cv  : [frames][tokens_per_latent][heads][dim] BF16
  //   pk / pv  : [slot][tokens_per_latent][heads][dim] BF16
  //   slots    : [cap] INT32, ppos : [cap] INT32, qpos : [frames] INT32
  //   cos/sin  : [pos][rope_pairs] FP32
  void attn_dit_local(const Buffer& q, const Buffer& ck, const Buffer& cv, const Buffer& pk,
                       const Buffer& pv, const Buffer& slots, const Buffer& ppos,
                       const Buffer& qpos, const Buffer& cos, const Buffer& sin,
                       const Buffer& out, int frames, int height, int width, int heads,
                       int dim, int window_h, int window_w, int cap,
                       int tokens_per_latent, int rope_pairs) {
    device->bind(dit_local, 0, q);
    device->bind(dit_local, 1, ck);
    device->bind(dit_local, 2, cv);
    device->bind(dit_local, 3, pk);
    device->bind(dit_local, 4, pv);
    device->bind(dit_local, 5, slots);
    device->bind(dit_local, 6, ppos);
    device->bind(dit_local, 7, qpos);
    device->bind(dit_local, 8, cos);
    device->bind(dit_local, 9, sin);
    device->bind(dit_local, 10, out);

    AttnDitLocalParams pc{};
    pc.frames = frames;
    pc.height = height;
    pc.width = width;
    pc.heads = heads;
    pc.dim = dim;
    pc.window_h = window_h;
    pc.window_w = window_w;
    pc.cap = cap;
    pc.tokens_per_latent = tokens_per_latent;
    pc.rope_pairs = rope_pairs;
    pc.scale = attn_score_scale(dim);

    // The CUDA grid is (spatial_tiles, (frames + 1) / 2, heads) with a 4 x 8
    // spatial tile.
    const uint32_t spatial_tiles =
        static_cast<uint32_t>((height + 3) / 4) * static_cast<uint32_t>((width + 7) / 8);
    device->dispatch(dit_local, spatial_tiles, static_cast<uint32_t>((frames + 1) / 2),
                     static_cast<uint32_t>(heads), &pc, sizeof(pc));
  }

  // FlashDecoder local GQA attention.
  //
  //   q / out : [head][frame][token][dim] BF16
  //   k / v   : [kv_head][frame][token][dim] BF16
  void attn_flash_local(const Buffer& q, const Buffer& k, const Buffer& v, const Buffer& out,
                        const Buffer& cos_t, const Buffer& sin_t, const Buffer& cos_h,
                        const Buffer& sin_h, const Buffer& cos_w, const Buffer& sin_w,
                        int height, int width, int qf, int nf, int q_offset,
                        int group_size, int temporal_window, int window_size, int dim,
                        int tokens_per_frame, int query_frame_base, int heads,
                        int kv_groups, int cache_frames) {
    device->bind(flash_local, 0, q);
    device->bind(flash_local, 1, k);
    device->bind(flash_local, 2, v);
    device->bind(flash_local, 3, out);
    device->bind(flash_local, 4, cos_t);
    device->bind(flash_local, 5, sin_t);
    device->bind(flash_local, 6, cos_h);
    device->bind(flash_local, 7, sin_h);
    device->bind(flash_local, 8, cos_w);
    device->bind(flash_local, 9, sin_w);

    // The reference tiles the keys with COLS = min(next_pow2(ww + 15),
    // next_pow2(width)).  The column count is a power of two, so the kernel
    // turns the division and the modulo of the key index into a shift and a
    // mask.
    int columns = 1;
    while (columns < window_size + 15) columns <<= 1;
    if (columns > width) {
      columns = 1;
      while (columns < width) columns <<= 1;
    }
    int column_shift = 0;
    while ((1 << column_shift) < columns) ++column_shift;

    AttnFlashLocalParams pc{};
    pc.height = height;
    pc.width = width;
    pc.qf = qf;
    pc.nf = nf;
    pc.q_offset = q_offset;
    pc.group_size = group_size;
    pc.temporal_window = temporal_window;
    pc.window_size = window_size;
    pc.dim = dim;
    pc.tokens_per_frame = tokens_per_frame;
    pc.query_frame_base = query_frame_base;
    pc.heads = heads;
    pc.kv_groups = kv_groups;
    pc.cache_frames = cache_frames;
    pc.column_count = columns;
    pc.column_shift = column_shift;
    pc.scale = attn_score_scale(dim);

    // The CUDA grid is (heads, qf * tiles_x * tiles_y) with a 4 x 16 spatial
    // tile.
    const uint32_t tiles_x = static_cast<uint32_t>((width + 15) / 16);
    const uint32_t tiles_y = static_cast<uint32_t>((height + 3) / 4);
    device->dispatch(flash_local, static_cast<uint32_t>(heads),
                     static_cast<uint32_t>(qf) * tiles_x * tiles_y, 1, &pc, sizeof(pc));
  }

  // DiT cross-attention over the prompt tokens.
  //
  //   q / out : [rows][heads][dim] BF16, k / v : [keys][heads][dim] BF16
  void attn_dense(const Buffer& q, const Buffer& k, const Buffer& v, const Buffer& out,
                  int rows, int keys, int heads, int dim) {
    device->bind(dense, 0, q);
    device->bind(dense, 1, k);
    device->bind(dense, 2, v);
    device->bind(dense, 3, out);

    AttnDenseParams pc{};
    pc.rows = rows;
    pc.keys = keys;
    pc.heads = heads;
    pc.dim = dim;
    pc.scale = attn_score_scale(dim);

    // The CUDA grid is (1, (rows + 63) / 64, heads).
    device->dispatch(dense, 1, static_cast<uint32_t>((rows + 63) / 64),
                     static_cast<uint32_t>(heads), &pc, sizeof(pc));
  }
};

}  // namespace rcsvk
