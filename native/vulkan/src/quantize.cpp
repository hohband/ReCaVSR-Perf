#include "rcsrvk/kern_gemm_i8.hpp"

#include <cmath>
#include <cstring>

namespace rcsvk {
namespace {

// A BF16 payload is the high half of the FP32 bit pattern, so the widening is
// exact and needs no device extension.
float bf16_to_float(uint16_t bits) {
  const uint32_t wide = static_cast<uint32_t>(bits) << 16;
  float out;
  std::memcpy(&out, &wide, sizeof(out));
  return out;
}

}  // namespace

void quantize_bf16_per_row(const void* source, size_t rows, size_t cols,
                           std::vector<int8_t>* values, std::vector<float>* scales) {
  const uint16_t* src = static_cast<const uint16_t*>(source);
  values->assign(rows * cols, 0);
  scales->assign(rows, 1.0f);
  for (size_t row = 0; row < rows; ++row) {
    const uint16_t* in = src + row * cols;
    float peak = 0.0f;
    for (size_t c = 0; c < cols; ++c) {
      const float magnitude = std::fabs(bf16_to_float(in[c]));
      if (magnitude > peak) peak = magnitude;
    }
    const float scale = peak > 0.0f ? peak / 127.0f : 1.0f;
    (*scales)[row] = scale;
    const float inverse = 1.0f / scale;
    int8_t* out = values->data() + row * cols;
    for (size_t c = 0; c < cols; ++c) {
      float q = std::nearbyint(bf16_to_float(in[c]) * inverse);
      if (q > 127.0f) q = 127.0f;
      if (q < -127.0f) q = -127.0f;
      out[c] = static_cast<int8_t>(q);
    }
  }
}

}  // namespace rcsvk
