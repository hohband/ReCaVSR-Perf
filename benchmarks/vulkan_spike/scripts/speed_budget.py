"""Combine measured RX 9060 XT bandwidth/throughput with ReCaVSR B1 FLOPs and budgets."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EVID = ROOT / "benchmarks" / "vulkan_spike" / "evidence"


def main():
    probe = json.loads((EVID / "probe_raw.json").read_text())
    comp = json.loads((EVID / "compute_raw.json").read_text())
    gemm_direct = json.loads((EVID / "gemm_direct_raw.json").read_text())
    gemm_shared = json.loads((EVID / "gemm_v3_raw.json").read_text())
    budget = json.loads((EVID / "memory_budget.json").read_text())

    h2d = {r["label"]: r for r in probe["copy_bandwidth"]}
    h2d_gbps = h2d["H2D_384MiB"]["gbps_gpu"]
    d2d_gbps = h2d["D2D_384MiB"]["gbps_gpu"]
    peak = {r["type"]: max(x["tflops"] for x in comp["throughput_benchmarks"] if x["type"] == r["type"] and x["ok"])
            for r in comp["throughput_benchmarks"]}

    # DiT block FLOPs per token (attention QKV+out x2 + FFN), d=3072, ffn=14336
    d, ffn = 3072, 14336
    attn_flops = 4 * d * d * 2  # per attention module (Q,K,V,out)
    ffn_flops = 2 * d * ffn * 2
    per_block = 2 * attn_flops + ffn_flops
    per_token = per_block * 30
    tok_per_latent_frame = 30 * 40  # B1 1280x960: latent 60x80, patch 2x2 -> 30x40 tokens
    prefix_tokens = 6 * tok_per_latent_frame
    body_tokens = 2 * tok_per_latent_frame
    dit_prefix = per_token * prefix_tokens
    dit_body = per_token * body_tokens
    dit_total = dit_prefix + 5 * dit_body

    # lq_proj causal conv FLOPs (prefix T=21 RGB frames, body T=8) from causal streaming schedule
    # conv1: kernel (4,3,3), Cin=768, Cout=2048, spatial stride 1; conv2: kernel(4,3,3), Cin=2048, Cout=3072, spatial stride 2
    def lq_flops(T, seen1, seen2):
        n1 = 1 + (((seen1 + T - 1) // 2 * 2) - (((seen1 + 1) // 2 * 2))) // 2
        n2 = 1 + (((seen2 + n1 - 1) // 2 * 2) - (((seen2 + 1) // 2 * 2))) // 2
        # output spatial sizes at 960x1280 input: pixel-unshuffle 16x16 -> 60x80
        o1 = n1 * 2048 * 60 * 80
        o2 = n2 * 3072 * 30 * 40
        f1 = o1 * (4 * 3 * 3 * 768 * 2)
        f2 = o2 * (4 * 3 * 3 * 2048 * 2)
        return f1 + f2, n1, n2

    lq_prefix, n1p, n2p = lq_flops(21, 0, 0)
    lq_body, n1b, n2b = lq_flops(8, 21, n1p)
    lq_total = lq_prefix + 5 * lq_body
    dit_lq_total = dit_total + lq_total

    # Weight byte counts from memory budget
    trans = budget["transformer"]["categories"]
    block_params = trans["blocks_attention"]["params"] + trans["blocks_ffn"]["params"] + trans["blocks_other"]["params"]
    block_bf16 = block_params * 2 / 30
    lq_bf16 = (trans["lq_proj_conv"]["params"] + trans["lq_proj_out"]["params"] + trans["lq_proj_other"]["params"]) * 2
    cond_bf16 = trans["condition_embedder"]["params"] * 2
    # per-step streamed weights (everything except condition_embedder, which is used once at init)
    per_step_bf16 = budget["transformer"]["total_bf16_bytes"] - cond_bf16
    stream_6_steps_gb = (per_step_bf16 * 6 + cond_bf16) / 1e9
    pure_transfer_s = stream_6_steps_gb / h2d_gbps

    # Hybrid: cache 13 blocks + lq_proj in BF16 (14 blocks also fits with only 69 MB headroom),
    # stream the other 17 blocks each step + cond once
    cached_blocks = 13
    cached_bytes = cached_blocks * block_bf16 + lq_bf16
    streamed_per_step = (30 - cached_blocks) * block_bf16
    hybrid_stream_gb = (streamed_per_step * 6 + cond_bf16) / 1e9
    hybrid_transfer_s = hybrid_stream_gb / h2d_gbps

    # Budget headroom for resident weights: budget - nonweight persistent - arena(512MiB) - stream ring(256MiB)
    budget_bytes = budget["budget"]["vulkan_heap_budget_bytes"]
    nonweight = budget["persistent_non_weight_total_bytes"]
    arena = 512 * 2**20
    ring = 256 * 2**20
    resident_room = budget_bytes - nonweight - arena - ring

    # Per-step transfer times for layer-overlapped streaming
    all_step_transfer_s = per_step_bf16 / (h2d_gbps * 1e9)
    hybrid_step_transfer_s = streamed_per_step / (h2d_gbps * 1e9)
    prefix_compute_tflops = (dit_prefix + lq_prefix) / 1e12
    body_compute_tflops = (dit_body + lq_body) / 1e12
    # Speed table: compute and layer-overlapped streaming lower bounds
    speed_table = []
    eff_list = [peak["f16"], 80, 50, 35, 25, 20, 18, 17, 12.4, 8.1, 5.3]
    for eff in eff_list:
        prefix_s = prefix_compute_tflops / eff * 1e3 if False else prefix_compute_tflops / eff
        body_s = body_compute_tflops / eff
        all_bound = max(prefix_s, all_step_transfer_s) + 5.0 * max(body_s, all_step_transfer_s)
        hybrid_bound = max(prefix_s, hybrid_step_transfer_s) + 5.0 * max(body_s, hybrid_step_transfer_s)
        speed_table.append({
            "effective_tflops": round(eff, 2),
            "prefix_compute_s": round(prefix_s, 3),
            "body_compute_each_s": round(body_s, 3),
            "all_stream_step_transfer_s": round(all_step_transfer_s, 3),
            "hybrid_step_transfer_s": round(hybrid_step_transfer_s, 3),
            "all_stream_dit_lq_bound_s": round(all_bound, 3),
            "hybrid_dit_lq_bound_s": round(hybrid_bound, 3),
            "hybrid_plus_decoder_1.5s": round(hybrid_bound + 1.5, 3),
            "hybrid_plus_decoder_1.9s": round(hybrid_bound + 1.9, 3),
            "beats_trt_fp16_13.572s_with_1.5s_decoder": (hybrid_bound + 1.5) < 13.572,
        })
    # thresholds solved analytically assuming hybrid and all-stream are compute-bound mostly; report approximate
    # target = 13.572 - decoder - 0.3s fixed overhead
    thresholds = {}
    for dec in (1.5, 1.9):
        for mode_name, transfer in (("all_stream", all_step_transfer_s), ("hybrid", hybrid_step_transfer_s)):
            # binary search eff
            lo, hi = 0.001, 500.0
            for _ in range(80):
                mid = (lo + hi) / 2
                pc = prefix_compute_tflops / mid
                bc = body_compute_tflops / mid
                bound = max(pc, transfer) + 5.0 * max(bc, transfer) + dec
                if bound < 13.572:
                    hi = mid
                else:
                    lo = mid
            thresholds[f"{mode_name}_decoder_{dec}s_min_effective_tflops"] = round(hi, 2)

    out = {
        "measured": {
            "h2d_gbps_gpu": h2d_gbps,
            "d2d_gbps_gpu": d2d_gbps,
            "peak_tflops_coop_matrix": peak,
            "naive_gemm_shared_v1_tflops": {x["name"]: x["effective_tflops"] for x in gemm_shared["shapes"] if x["ok"]},
            "naive_gemm_direct_kn_tflops": {x["name"]: x["effective_tflops"] for x in gemm_direct["shapes"] if x["ok"]},
        },
        "flops_B1": {
            "per_block_per_token": per_block,
            "per_token_30blocks": per_token,
            "tokens_prefix": prefix_tokens,
            "tokens_body": body_tokens,
            "dit_prefix_tflops": dit_prefix / 1e12,
            "dit_body_each_tflops": dit_body / 1e12,
            "dit_total_6calls_tflops": dit_total / 1e12,
            "lq_proj_prefix_tflops": lq_prefix / 1e12,
            "lq_proj_body_each_tflops": lq_body / 1e12,
            "lq_proj_total_tflops": lq_total / 1e12,
            "dit_plus_lq_total_tflops": dit_lq_total / 1e12,
            "note": "does not include FlashDecoder FLOPs; decoder kept resident (~114 MB BF16) and budgeted 1.5-2.0 s separately",
        },
        "weight_sizes_bytes": {
            "block_bf16": block_bf16,
            "lq_proj_bf16": lq_bf16,
            "condition_embedder_bf16": cond_bf16,
            "per_step_streamed_bf16": per_step_bf16,
        },
        "streaming_budget": {
            "all_stream_6_steps_gb": stream_6_steps_gb,
            "all_stream_pure_transfer_s_at_measured_h2d": pure_transfer_s,
            "per_block_transfer_ms": block_bf16 / (h2d_gbps * 1e9) * 1e3,
            "hybrid_cached_blocks": cached_blocks,
            "hybrid_cached_bytes": cached_bytes,
            "hybrid_streamed_per_step_bytes": streamed_per_step,
            "hybrid_stream_6_steps_gb": hybrid_stream_gb,
            "hybrid_pure_transfer_s": hybrid_transfer_s,
            "resident_weight_room_bytes_after_512MiB_arena_256MiB_ring": resident_room,
            "resident_weight_room_gib": resident_room / 2**30,
            "hybrid_cached_fits_room": cached_bytes <= resident_room,
            "all_stream_step_transfer_s": all_step_transfer_s,
            "hybrid_step_transfer_s": hybrid_step_transfer_s,
        },
        "speed_thresholds": thresholds,
        "speed_scenarios": speed_table,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
