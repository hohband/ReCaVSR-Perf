"""Compares the measured GEMM throughput with the roofline of this device."""

sm = 36
bw = 128 * 14001e6 / 8 / 1e9
peak = 47.89  # TFLOP/s, measured by bench_mma

print(f"RTX 5060 Ti: {sm} SMs, L2 32 MB, DRAM {bw:.0f} GB/s, mma peak {peak} TFLOP/s")
print()

measured = {
    "dit_ffn_in": (7200, 14336, 3072, 20.605),
    "dit_ffn_out": (7200, 3072, 14336, 14.826),
    "dit_qkv": (7200, 9216, 3072, 13.299),
    "dit_attn_out": (7200, 3072, 3072, 2.826),
    "fd_refine_g": (19200, 2048, 512, 0.954),
}

for name, (M, N, K, ms) in measured.items():
    flops = 2 * M * N * K
    # With a 128x128 tile the weight matrix is read M/128 times and the
    # activation N/128 times; the L2 absorbs part of it.
    traffic = M * K * 2 * (N // 128) + N * K * 2 * (M // 128) + M * N * 2
    compute_ms = flops / (peak * 1e12) * 1e3
    dram_ms = traffic / 1e9 / bw * 1e3
    print(f"{name:13s} {flops / 1e9:7.1f} GF  measured {ms:7.2f} ms")
    print(f"{'':13s} compute floor {compute_ms:6.2f} ms   DRAM floor {dram_ms:6.2f} ms"
          f"   (no L2 reuse)")
    tflops = flops / (ms * 1e-3) / 1e12
    print(f"{'':13s} achieved {tflops:6.2f} TFLOP/s = {tflops / peak * 100:5.1f}% of the mma peak")
