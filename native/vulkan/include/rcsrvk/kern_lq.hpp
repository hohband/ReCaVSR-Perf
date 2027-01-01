// Host launchers for the LQ conditioning kernels of the ReCaVSR Vulkan backend.
//
// Mirrors native/cuda/src/lqproj.cu: the 16x16 pixel unshuffle, the two
// implicit GEMM im2col matrices and the channel RMS norm + SiLU.
//
// The push constant blocks below are the ABI contract with the shaders in
// shaders/lq_*.comp: the field order and the field types have to match the
// push_constant blocks one to one.
#pragma once

#include "rcsrvk/vk.hpp"

namespace rcsvk {

// ------------------------------------------------------------ push constants

// lq_unshuffle.comp: int T, int H, int W
struct LqUnshufflePc {
  int T;
  int H;
  int W;
};

// lq_im2col_rgb.comp: int rows, int K, int gx, int gy, int cdim, int taps,
// int out_base, int buffer_base, int stride_t, int stride_y, int stride_x,
// int row_base
struct LqIm2colRgbPc {
  int rows;
  int K;
  int gx;
  int gy;
  int cdim;
  int taps;
  int out_base;
  int buffer_base;
  int stride_t;
  int stride_y;
  int stride_x;
  int row_base;
};

// lq_im2col_tokens.comp: int rows, int K, int out_w, int out_h, int src_w,
// int src_h, int cdim, int taps, int out_base, int buffer_base, int stride_t,
// int stride_y, int stride_x, int row_base
struct LqIm2colTokensPc {
  int rows;
  int K;
  int out_w;
  int out_h;
  int src_w;
  int src_h;
  int cdim;
  int taps;
  int out_base;
  int buffer_base;
  int stride_t;
  int stride_y;
  int stride_x;
  int row_base;
};

// lq_channel_norm_silu.comp: int positions, int channels, float eps
struct LqChannelNormSiluPc {
  int positions;
  int channels;
  float eps;
};

// ------------------------------------------------------------------- kernels

struct LqKernels {
  Device* device = nullptr;
  Pipeline unshuffle{}, im2col_rgb{}, im2col_tokens{}, channel_norm_silu{};

  // Creates every pipeline from the embedded SPIR-V modules.
  bool init(Device& d) {
    device = &d;
    const SpirvModule* m_unshuffle = find_spirv("lq_unshuffle");
    const SpirvModule* m_rgb = find_spirv("lq_im2col_rgb");
    const SpirvModule* m_tokens = find_spirv("lq_im2col_tokens");
    const SpirvModule* m_norm = find_spirv("lq_channel_norm_silu");
    if (m_unshuffle == nullptr || m_rgb == nullptr || m_tokens == nullptr ||
        m_norm == nullptr) {
      destroy();
      return false;
    }
    if (!d.createPipeline(&unshuffle, m_unshuffle->code, m_unshuffle->words, 2,
                          sizeof(LqUnshufflePc)) ||
        !d.createPipeline(&im2col_rgb, m_rgb->code, m_rgb->words, 2,
                          sizeof(LqIm2colRgbPc)) ||
        !d.createPipeline(&im2col_tokens, m_tokens->code, m_tokens->words, 2,
                          sizeof(LqIm2colTokensPc)) ||
        !d.createPipeline(&channel_norm_silu, m_norm->code, m_norm->words, 2,
                          sizeof(LqChannelNormSiluPc))) {
      destroy();
      return false;
    }
    return true;
  }

  void destroy() {
    if (device != nullptr) {
      device->destroyPipeline(&unshuffle);
      device->destroyPipeline(&im2col_rgb);
      device->destroyPipeline(&im2col_tokens);
      device->destroyPipeline(&channel_norm_silu);
    }
    device = nullptr;
  }

  // 16x16 pixel unshuffle.  rgb: [T][H][W][3] uint8, out: [T][H/16][W/16][768]
  // BF16.
  void lq_unshuffle(const Buffer& rgb, const Buffer& out, int T, int H, int W) {
    const LqUnshufflePc pc{T, H, W};
    device->bind(unshuffle, 0, rgb);
    device->bind(unshuffle, 1, out);
    const int total = T * (H / 16) * (W / 16) * 3;
    const uint32_t groups = static_cast<uint32_t>((total + 255) / 256);
    device->dispatch(unshuffle, groups, 1, 1, &pc, sizeof(pc));
  }

  // im2col of convolution 1 (RGB source).  unsh: [frames][gy][gx][cdim] BF16,
  // A: [rows][K] BF16.
  void lq_im2col_rgb(const Buffer& unsh, const Buffer& A, int rows, int K, int gx,
                     int gy, int cdim, int taps, int out_base, int buffer_base,
                     int stride_t, int stride_y, int stride_x, int row_base) {
    const LqIm2colRgbPc pc{rows,  K,      gx,     gy,      cdim,
                            taps,  out_base, buffer_base, stride_t,
                            stride_y, stride_x, row_base};
    device->bind(im2col_rgb, 0, unsh);
    device->bind(im2col_rgb, 1, A);
    device->dispatch(im2col_rgb, static_cast<uint32_t>(rows), 1, 1, &pc, sizeof(pc));
  }

  // im2col of convolution 2 (token source).  src: [frames][src_h][src_w][cdim]
  // BF16, A: [rows][K] BF16.
  void lq_im2col_tokens(const Buffer& src, const Buffer& A, int rows, int K,
                        int out_w, int out_h, int src_w, int src_h, int cdim,
                        int taps, int out_base, int buffer_base, int stride_t,
                        int stride_y, int stride_x, int row_base) {
    const LqIm2colTokensPc pc{rows,  K,       out_w,   out_h,  src_w,  src_h,
                               cdim,  taps,    out_base, buffer_base, stride_t,
                               stride_y, stride_x, row_base};
    device->bind(im2col_tokens, 0, src);
    device->bind(im2col_tokens, 1, A);
    device->dispatch(im2col_tokens, static_cast<uint32_t>(rows), 1, 1, &pc,
                     sizeof(pc));
  }

  // Channel RMS norm + SiLU, in place.  x: [positions][channels] BF16, weight:
  // [channels] BF16.
  void lq_channel_norm_silu(const Buffer& x, const Buffer& weight, int positions,
                            int channels, float eps) {
    const LqChannelNormSiluPc pc{positions, channels, eps};
    device->bind(channel_norm_silu, 0, x);
    device->bind(channel_norm_silu, 1, weight);
    device->dispatch(channel_norm_silu, static_cast<uint32_t>(positions), 1, 1,
                     &pc, sizeof(pc));
  }
};

}  // namespace rcsvk
