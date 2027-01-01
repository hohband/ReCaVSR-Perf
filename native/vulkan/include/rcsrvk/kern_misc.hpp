// Host launchers for the helper ("misc") compute kernels of the ReCaVSR
// pipeline.
//
// Every kernel has a GLSL counterpart in native/vulkan/shaders/misc_*.comp.
// The storage buffer bindings follow the pointer argument order of the CUDA
// kernel in native/cuda/src/model.cu, and the scalar arguments live in a
// single push constant block whose field order and field types mirror the GLSL
// block exactly (that mirror is part of the shader ABI).
#pragma once

#include "rcsrvk/vk.hpp"

namespace rcsvk {

// ------------------------------------------------------------ push constants
// The field order and the field types are part of the shader ABI; they mirror
// the `layout(push_constant) uniform Params` blocks of shaders/misc_*.comp.

// Shared by every kernel whose only argument is an element count.
struct CountParams {
  int count;
};

// misc_patch_embed.comp
struct PatchEmbedParams {
  int frames;
  int ch;
  int lh;
  int lw;
  int out_ch;
  int token_h;
  int token_w;
};

// misc_patch_im2col.comp
struct PatchIm2colParams {
  int ch;
  int lh;
  int lw;
  int tokens_per_frame;
  int tokens;
  int token_h;
  int token_w;
  int frame_offset;
  int src_frames;
};

// misc_final.comp
struct FinalParams {
  int frames;
  int ch;
  int lh;
  int lw;
  int token_h;
  int token_w;
  int proj_ch;
};

// misc_recycle.comp
struct RecycleParams {
  int frames;
  int keep;
  int ch;
  int lh;
  int lw;
};

// misc_pixel_shuffle16.comp
struct PixelShuffle16Params {
  int C;
  int H;
  int W;
  int frames;
};

// misc_lq_upload.comp
struct LqUploadParams {
  int frames;
  int H;
  int W;
  int OH;
  int OW;
  float scale;
};

// misc_rgb_to_lq.comp
struct RgbToLqParams {
  int frames;
  int H;
  int W;
  int OH;
  int OW;
  float inv_scale;
};

// misc_group_features.comp
struct GroupFeaturesParams {
  int groups;
  int tokens;
  int channels;
};

// misc_latent_permute.comp
struct LatentPermuteParams {
  int C;
  int H;
  int W;
  int frame_offset;
};

// misc_permute_temporal.comp
struct PermuteTemporalParams {
  int T;
  int HW;
  int dim;
  int factor;
};

// misc_permute_heads.comp, misc_permute_heads_inverse.comp
struct PermuteHeadsParams {
  int tokens;
  int heads;
  int dim;
};

// misc_permute_groups.comp
struct PermuteGroupsParams {
  int tokens;
  int groups;
  int dim;
};

// misc_rmsnorm_heads.comp
struct RmsnormHeadsParams {
  int tokens;
  int heads;
  int dim;
  float eps;
};

// ------------------------------------------------------------------ kernels
//
// The method names are the CUDA kernel names; the pipeline members carry the
// shader names without the `misc_` prefix (a data member and a member function
// cannot share a name in C++, hence the `final` pipeline and the
// `final_kernel` method).
struct MiscKernels {
  Device* device = nullptr;
  Pipeline patch_embed{}, mul{}, patch_im2col{}, add{}, final{}, bf16_to_f32{}, recycle{},
              cast_f32_bf16{}, latent_norm{}, pixel_shuffle16{}, lq_upload{}, rgb_to_lq{},
              norm_u8_to_bf16{}, group_features{}, latent_permute{}, permute_temporal{}, clamp_rgb{},
              permute_heads{}, permute_heads_inverse{}, swiglu{}, permute_groups{}, rmsnorm_heads{};

  // Creates every pipeline from the embedded SPIR-V modules.
  bool init(Device& d) {
    device = &d;
    bool ok = true;
    if (!make(&patch_embed, "misc_patch_embed", 4, sizeof(PatchEmbedParams))) ok = false;
    if (!make(&mul, "misc_mul", 3, sizeof(CountParams))) ok = false;
    if (!make(&patch_im2col, "misc_patch_im2col", 2, sizeof(PatchIm2colParams))) ok = false;
    if (!make(&add, "misc_add", 3, sizeof(CountParams))) ok = false;
    if (!make(&final, "misc_final", 3, sizeof(FinalParams))) ok = false;
    if (!make(&bf16_to_f32, "misc_bf16_to_f32", 2, sizeof(CountParams))) ok = false;
    if (!make(&recycle, "misc_recycle", 2, sizeof(RecycleParams))) ok = false;
    if (!make(&cast_f32_bf16, "misc_cast_f32_bf16", 2, sizeof(CountParams))) ok = false;
    if (!make(&latent_norm, "misc_latent_norm", 4, sizeof(CountParams))) ok = false;
    if (!make(&pixel_shuffle16, "misc_pixel_shuffle16", 2, sizeof(PixelShuffle16Params))) ok = false;
    if (!make(&lq_upload, "misc_lq_upload", 2, sizeof(LqUploadParams))) ok = false;
    if (!make(&rgb_to_lq, "misc_rgb_to_lq", 2, sizeof(RgbToLqParams))) ok = false;
    if (!make(&norm_u8_to_bf16, "misc_norm_u8_to_bf16", 2, sizeof(CountParams))) ok = false;
    if (!make(&group_features, "misc_group_features", 2, sizeof(GroupFeaturesParams))) ok = false;
    if (!make(&latent_permute, "misc_latent_permute", 4, sizeof(LatentPermuteParams))) ok = false;
    if (!make(&permute_temporal, "misc_permute_temporal", 2, sizeof(PermuteTemporalParams))) ok = false;
    if (!make(&clamp_rgb, "misc_clamp_rgb", 2, sizeof(CountParams))) ok = false;
    if (!make(&permute_heads, "misc_permute_heads", 2, sizeof(PermuteHeadsParams))) ok = false;
    if (!make(&permute_heads_inverse, "misc_permute_heads_inverse", 2, sizeof(PermuteHeadsParams))) ok = false;
    if (!make(&swiglu, "misc_swiglu", 3, sizeof(CountParams))) ok = false;
    if (!make(&permute_groups, "misc_permute_groups", 2, sizeof(PermuteGroupsParams))) ok = false;
    if (!make(&rmsnorm_heads, "misc_rmsnorm_heads", 3, sizeof(RmsnormHeadsParams))) ok = false;
    if (!ok) destroy();
    return ok;
  }

  void destroy() {
    if (device == nullptr) return;
    device->destroyPipeline(&patch_embed);
    device->destroyPipeline(&mul);
    device->destroyPipeline(&patch_im2col);
    device->destroyPipeline(&add);
    device->destroyPipeline(&final);
    device->destroyPipeline(&bf16_to_f32);
    device->destroyPipeline(&recycle);
    device->destroyPipeline(&cast_f32_bf16);
    device->destroyPipeline(&latent_norm);
    device->destroyPipeline(&pixel_shuffle16);
    device->destroyPipeline(&lq_upload);
    device->destroyPipeline(&rgb_to_lq);
    device->destroyPipeline(&norm_u8_to_bf16);
    device->destroyPipeline(&group_features);
    device->destroyPipeline(&latent_permute);
    device->destroyPipeline(&permute_temporal);
    device->destroyPipeline(&clamp_rgb);
    device->destroyPipeline(&permute_heads);
    device->destroyPipeline(&permute_heads_inverse);
    device->destroyPipeline(&swiglu);
    device->destroyPipeline(&permute_groups);
    device->destroyPipeline(&rmsnorm_heads);
    device = nullptr;
  }

  // --- CUDA: patch_embed_kernel(noise, weight, bias, out, frames, ch, lh, lw,
  //                              out_ch, token_h, token_w)
  void patch_embed_kernel(const Buffer& noise, const Buffer& weight, const Buffer& bias,
                          const Buffer& out, int frames, int ch, int lh, int lw, int out_ch,
                          int token_h, int token_w) {
    PatchEmbedParams pc{frames, ch, lh, lw, out_ch, token_h, token_w};
    device->bind(patch_embed, 0, noise);
    device->bind(patch_embed, 1, weight);
    device->bind(patch_embed, 2, bias);
    device->bind(patch_embed, 3, out);
    device->dispatch(patch_embed, uint32_t(token_h * token_w * frames), blocks(out_ch), 1, &pc,
                     sizeof(pc));
  }

  // --- CUDA: mul_kernel(a, b, out, count)
  void mul_kernel(const Buffer& a, const Buffer& b, const Buffer& out, int count) {
    CountParams pc{count};
    device->bind(mul, 0, a);
    device->bind(mul, 1, b);
    device->bind(mul, 2, out);
    device->dispatch(mul, blocks(count), 1, 1, &pc, sizeof(pc));
  }

  // --- CUDA: patch_im2col_kernel(source, A, ch, lh, lw, tokens_per_frame,
  //                               tokens, token_h, token_w, frame_offset,
  //                               src_frames)
  void patch_im2col_kernel(const Buffer& source, const Buffer& a, int ch, int lh, int lw,
                           int tokens_per_frame, int tokens, int token_h, int token_w,
                           int frame_offset, int src_frames) {
    PatchIm2colParams pc{ch, lh, lw, tokens_per_frame, tokens, token_h, token_w, frame_offset,
                          src_frames};
    device->bind(patch_im2col, 0, source);
    device->bind(patch_im2col, 1, a);
    device->dispatch(patch_im2col, blocks(tokens * 4 * ch), 1, 1, &pc, sizeof(pc));
  }

  // --- CUDA: add_kernel(a, b, out, count)
  void add_kernel(const Buffer& a, const Buffer& b, const Buffer& out, int count) {
    CountParams pc{count};
    device->bind(add, 0, a);
    device->bind(add, 1, b);
    device->bind(add, 2, out);
    device->dispatch(add, blocks(count), 1, 1, &pc, sizeof(pc));
  }

  // --- CUDA: final_kernel(noise, proj, out, frames, ch, lh, lw, token_h,
  //                        token_w, proj_ch)
  void final_kernel(const Buffer& noise, const Buffer& proj, const Buffer& out, int frames, int ch,
                    int lh, int lw, int token_h, int token_w, int proj_ch) {
    FinalParams pc{frames, ch, lh, lw, token_h, token_w, proj_ch};
    device->bind(final, 0, noise);
    device->bind(final, 1, proj);
    device->bind(final, 2, out);
    device->dispatch(final, blocks(frames * ch * lh * lw), 1, 1, &pc, sizeof(pc));
  }

  // --- CUDA: bf16_to_f32_kernel(src, dst, count)
  void bf16_to_f32_kernel(const Buffer& src, const Buffer& dst, int count) {
    CountParams pc{count};
    device->bind(bf16_to_f32, 0, src);
    device->bind(bf16_to_f32, 1, dst);
    device->dispatch(bf16_to_f32, blocks(count), 1, 1, &pc, sizeof(pc));
  }

  // --- CUDA: recycle_kernel(latents, dst, frames, keep, ch, lh, lw)
  void recycle_kernel(const Buffer& latents, const Buffer& dst, int frames, int keep, int ch,
                      int lh, int lw) {
    RecycleParams pc{frames, keep, ch, lh, lw};
    device->bind(recycle, 0, latents);
    device->bind(recycle, 1, dst);
    device->dispatch(recycle, blocks(keep * ch * lh * lw), 1, 1, &pc, sizeof(pc));
  }

  // --- CUDA: cast_f32_bf16(src, dst, count)
  void cast_f32_bf16_kernel(const Buffer& src, const Buffer& dst, int count) {
    CountParams pc{count};
    device->bind(cast_f32_bf16, 0, src);
    device->bind(cast_f32_bf16, 1, dst);
    device->dispatch(cast_f32_bf16, blocks(count), 1, 1, &pc, sizeof(pc));
  }

  // --- CUDA: latent_norm_kernel(src, mean, stdv, dst, count)
  void latent_norm_kernel(const Buffer& src, const Buffer& mean, const Buffer& stdv,
                          const Buffer& dst, int count) {
    CountParams pc{count};
    device->bind(latent_norm, 0, src);
    device->bind(latent_norm, 1, mean);
    device->bind(latent_norm, 2, stdv);
    device->bind(latent_norm, 3, dst);
    device->dispatch(latent_norm, blocks(count), 1, 1, &pc, sizeof(pc));
  }

  // --- CUDA: pixel_shuffle16_kernel(in, out, C, H, W, frames)
  void pixel_shuffle16_kernel(const Buffer& in, const Buffer& out, int C, int H, int W,
                               int frames) {
    PixelShuffle16Params pc{C, H, W, frames};
    device->bind(pixel_shuffle16, 0, in);
    device->bind(pixel_shuffle16, 1, out);
    device->dispatch(pixel_shuffle16, blocks(frames * C * 256 * H * W), 1, 1, &pc, sizeof(pc));
  }

  // --- CUDA: lq_upload_kernel(rgb, out, frames, H, W, OH, OW, scale)
  void lq_upload_kernel(const Buffer& rgb, const Buffer& out, int frames, int H, int W, int OH,
                        int OW, float scale) {
    LqUploadParams pc{frames, H, W, OH, OW, scale};
    device->bind(lq_upload, 0, rgb);
    device->bind(lq_upload, 1, out);
    device->dispatch(lq_upload, blocks(frames * OH * OW), 1, 1, &pc, sizeof(pc));
  }

  // --- CUDA: rgb_to_lq_kernel(rgb, out, frames, H, W, OH, OW, inv_scale)
  void rgb_to_lq_kernel(const Buffer& rgb, const Buffer& out, int frames, int H, int W, int OH,
                        int OW, float inv_scale) {
    RgbToLqParams pc{frames, H, W, OH, OW, inv_scale};
    device->bind(rgb_to_lq, 0, rgb);
    device->bind(rgb_to_lq, 1, out);
    device->dispatch(rgb_to_lq, blocks(frames * OH * OW), 1, 1, &pc, sizeof(pc));
  }

  // --- CUDA: norm_u8_to_bf16(src, dst, count)
  void norm_u8_to_bf16_kernel(const Buffer& src, const Buffer& dst, int count) {
    CountParams pc{count};
    device->bind(norm_u8_to_bf16, 0, src);
    device->bind(norm_u8_to_bf16, 1, dst);
    device->dispatch(norm_u8_to_bf16, blocks(count), 1, 1, &pc, sizeof(pc));
  }

  // --- CUDA: group_features_kernel(in, out, groups, tokens, channels)
  void group_features_kernel(const Buffer& in, const Buffer& out, int groups, int tokens,
                             int channels) {
    GroupFeaturesParams pc{groups, tokens, channels};
    device->bind(group_features, 0, in);
    device->bind(group_features, 1, out);
    device->dispatch(group_features, blocks(groups * tokens * 4 * channels), 1, 1, &pc,
                     sizeof(pc));
  }

  // --- CUDA: latent_permute_kernel(src, dst, C, H, W, mean, stdv, frame_offset)
  void latent_permute_kernel(const Buffer& src, const Buffer& dst, int C, int H, int W,
                             const Buffer& mean, const Buffer& stdv, int frame_offset) {
    LatentPermuteParams pc{C, H, W, frame_offset};
    device->bind(latent_permute, 0, src);
    device->bind(latent_permute, 1, dst);
    device->bind(latent_permute, 2, mean);
    device->bind(latent_permute, 3, stdv);
    device->dispatch(latent_permute, blocks(C * H * W), 1, 1, &pc, sizeof(pc));
  }

  // --- CUDA: permute_temporal_kernel(in, out, T, HW, dim, factor)
  void permute_temporal_kernel(const Buffer& in, const Buffer& out, int T, int HW, int dim,
                               int factor) {
    PermuteTemporalParams pc{T, HW, dim, factor};
    device->bind(permute_temporal, 0, in);
    device->bind(permute_temporal, 1, out);
    device->dispatch(permute_temporal, blocks(T * HW * dim), 1, 1, &pc, sizeof(pc));
  }

  // --- CUDA: clamp_rgb_kernel(in, out, count)
  void clamp_rgb_kernel(const Buffer& in, const Buffer& out, int count) {
    CountParams pc{count};
    device->bind(clamp_rgb, 0, in);
    device->bind(clamp_rgb, 1, out);
    device->dispatch(clamp_rgb, blocks(count), 1, 1, &pc, sizeof(pc));
  }

  // --- CUDA: permute_heads_kernel(in, out, tokens, heads, dim)
  void permute_heads_kernel(const Buffer& in, const Buffer& out, int tokens, int heads, int dim) {
    PermuteHeadsParams pc{tokens, heads, dim};
    device->bind(permute_heads, 0, in);
    device->bind(permute_heads, 1, out);
    device->dispatch(permute_heads, blocks(tokens * heads * dim), 1, 1, &pc, sizeof(pc));
  }

  // --- CUDA: permute_heads_inverse_kernel(in, out, tokens, heads, dim)
  void permute_heads_inverse_kernel(const Buffer& in, const Buffer& out, int tokens, int heads,
                                    int dim) {
    PermuteHeadsParams pc{tokens, heads, dim};
    device->bind(permute_heads_inverse, 0, in);
    device->bind(permute_heads_inverse, 1, out);
    device->dispatch(permute_heads_inverse, blocks(tokens * heads * dim), 1, 1, &pc, sizeof(pc));
  }

  // --- CUDA: swiglu_kernel(gate, up, out, count)
  void swiglu_kernel(const Buffer& gate, const Buffer& up, const Buffer& out, int count) {
    CountParams pc{count};
    device->bind(swiglu, 0, gate);
    device->bind(swiglu, 1, up);
    device->bind(swiglu, 2, out);
    device->dispatch(swiglu, blocks(count), 1, 1, &pc, sizeof(pc));
  }

  // --- CUDA: permute_groups_kernel(in, out, tokens, groups, dim)
  void permute_groups_kernel(const Buffer& in, const Buffer& out, int tokens, int groups,
                             int dim) {
    PermuteGroupsParams pc{tokens, groups, dim};
    device->bind(permute_groups, 0, in);
    device->bind(permute_groups, 1, out);
    device->dispatch(permute_groups, blocks(tokens * groups * dim), 1, 1, &pc, sizeof(pc));
  }

  // --- CUDA: rmsnorm_heads_kernel(x, weight, y, tokens, heads, dim, eps)
  void rmsnorm_heads_kernel(const Buffer& x, const Buffer& weight, const Buffer& y, int tokens,
                            int heads, int dim, float eps) {
    RmsnormHeadsParams pc{tokens, heads, dim, eps};
    device->bind(rmsnorm_heads, 0, x);
    device->bind(rmsnorm_heads, 1, weight);
    device->bind(rmsnorm_heads, 2, y);
    device->dispatch(rmsnorm_heads, uint32_t(tokens * heads), 1, 1, &pc, sizeof(pc));
  }

 private:
  // Looks the shader up by its file stem and creates the pipeline.
  bool make(Pipeline* pipeline, const char* name, uint32_t bindings, uint32_t push_bytes) {
    const SpirvModule* module = find_spirv(name);
    if (module == nullptr) return false;
    return device->createPipeline(pipeline, module->code, module->words, bindings, push_bytes);
  }

  // Elementwise dispatch: one workgroup of 256 invocations per 256 elements.
  static uint32_t blocks(int count) {
    if (count <= 0) return 1;
    return uint32_t((count + 255) / 256);
  }
};

}  // namespace rcsvk
