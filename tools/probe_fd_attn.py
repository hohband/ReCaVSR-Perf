"""Compares the FlashDecoder attention with the roofline of this device.

The FlashDecoder attention is a plain dot product, so it runs on the FP32
cores rather than on the tensor cores.  The model below gives the number of
scalar products the kernel has to do and the time the FP32 cores need for them.
"""

sm = 36
clock = 2.41e9  # boost clock of the 5060 Ti in Hz
lanes = sm * 128  # 128 fp32 lanes per SM
fp32_peak = lanes * 2 * clock / 1e12  # TFLOP/s

# The FlashDecoder: 8 heads, head dim 64, spatial window 24x24, 4800 tokens
# per latent frame, 12 backbone layers and 2 refinement layers.
heads = 8
head_dim = 64
window = 24 * 24
tokens = 4800
depth_backbone = 12
depth_refine = 2
frames = 61

# The backbone sees one frame per layer, the refinement four.
for name, frames_per_layer, depth, planes in (
    ("backbone", 1, depth_backbone, 2),
    ("refine", 4, depth_refine, 8),
):
    # Every query attends to the window of every plane it can see.
    q = tokens * frames_per_layer * heads
    products = q * window * planes * head_dim * 2
    print(f"{name}: {products / 1e12:.3f} TFLOP of scalar products")
    print(f"  at the fp32 peak of {fp32_peak:.1f} TFLOP/s: "
          f"{products / 1e12 / fp32_peak * 1e3:.2f} ms per frame")

print()
print(f"fp32 peak {fp32_peak:.1f} TFLOP/s, tensor peak 47.89 TFLOP/s")
print("the attention is a dot product over 64 values, so the tensor cores")
print("would be the right unit for it, but the reference sums the products in")
print("a fixed order, so a tensor core version would change the rounding")
