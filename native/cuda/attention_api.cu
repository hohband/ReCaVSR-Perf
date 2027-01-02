#include "kernels.cuh"

extern "C" void attention_dit_api(
    const BF16* Q, const BF16* currentK, const BF16* currentV,
    const BF16* pastK, const BF16* pastV, const int* slots, BF16* out,
    int frames, int height, int width, int cap, int current_v_stride, cudaStream_t stream) {
    attention_dit(Q, currentK, currentV, pastK, pastV, slots, out,
                  frames, height, width, cap, current_v_stride, stream);
}
