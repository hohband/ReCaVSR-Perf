"""Exact memory-budget model for ReCaVSR B1 on 8 GB RX 9060 XT (Vulkan budget 6.896 GiB).

Reads safetensors headers only (no weight payload loading) and the measured
Vulkan heap budget from evidence/probe_raw.json. Writes JSON to stdout.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[3]
CHECK = ROOT / "checkpoints"
EVID = ROOT / "benchmarks" / "vulkan_spike" / "evidence"

BUDGET_HEAP_BYTES = 8_271_167_488
BUDGET_USABLE_BYTES = 7_403_888_128  # VK_EXT_memory_budget heapBudget before allocations


def nparam(shape):
    n = 1
    for d in shape:
        n *= int(d)
    return n


def load_transformer_stats():
    rows = []
    with safe_open(str(CHECK / "transformer.safetensors"), "pt") as sf:
        for k in sf.keys():
            sh = tuple(sf.get_slice(k).get_shape())
            dt = sf.get_slice(k).get_dtype()
            dsz = {"BF16": 2, "F16": 2, "F32": 4, "I8": 1, "U8": 1}.get(dt, 2)
            rows.append({"name": k, "shape": sh, "numel": nparam(sh), "dtype": dt, "dtype_bytes": dsz})
    return rows


def category(name):
    parts = name.split(".")
    if parts[0] == "blocks":
        if parts[2].startswith("attn1") or parts[2].startswith("attn2"):
            return "blocks_attention"
        if parts[2] == "ffn":
            return "blocks_ffn"
        return "blocks_other"
    if name.startswith("lq_proj."):
        if name.startswith("lq_proj.conv"):
            return "lq_proj_conv"
        if name.startswith("lq_proj.out_proj"):
            return "lq_proj_out"
        return "lq_proj_other"
    if name.startswith("condition_embedder."):
        return "condition_embedder"
    if name.startswith("sr_proj."):
        return "sr_proj"
    if name.startswith("patch_embedding."):
        return "patch_embedding"
    if name.startswith("proj_out."):
        return "proj_out"
    return "other"


def is_quantizable(row):
    return len(row["shape"]) >= 2 and row["numel"] >= 1_000_000


def quant_bytes(rows, mode, group=128, scale_bytes=4):
    """Compute (quantized_weights_bytes, scale_bytes, high_precision_bytes)."""
    qw = 0
    sb = 0
    hp = 0
    for r in rows:
        if not is_quantizable(r):
            hp += r["numel"] * r["dtype_bytes"]
            continue
        n = r["numel"]
        if mode == "bf16":
            hp += n * 2
        elif mode == "int8_per_out":
            qw += n
            sb += r["shape"][0] * scale_bytes
        elif mode == "int4_g":
            qw += n // 2
            inner = n // r["shape"][0]
            groups = math.ceil(inner / group)
            sb += r["shape"][0] * groups * 2  # FP16 group scale
        elif mode == "fp8_per_out":
            qw += n
            sb += r["shape"][0] * scale_bytes
        else:
            raise ValueError(mode)
    return qw, sb, hp


def main():
    rows = load_transformer_stats()
    cat = defaultdict(lambda: {"tensors": 0, "params": 0, "bf16_bytes": 0, "dtype_bytes": 0})
    for r in rows:
        c = category(r["name"])
        cat[c]["tensors"] += 1
        cat[c]["params"] += r["numel"]
        cat[c]["bf16_bytes"] += r["numel"] * 2
        cat[c]["dtype_bytes"] += r["numel"] * r["dtype_bytes"]
    total_trans = sum(r["numel"] for r in rows)
    total_trans_bf16 = total_trans * 2

    # FlashDecoder (FP32 master on disk, BF16 runtime autocast weights)
    fd_params = 0
    fd_dtypes = defaultdict(int)
    with safe_open(str(CHECK / "flashdecoder.safetensors"), "pt") as sf:
        for k in sf.keys():
            sh = tuple(sf.get_slice(k).get_shape())
            fd_params += nparam(sh)
            fd_dtypes[sf.get_slice(k).get_dtype()] += nparam(sh)
    prompt_params = 2_097_152
    prompt_bf16 = prompt_params * 2

    # B1 KV cache exact from static_kv_router and geometry
    cfg = json.loads((CHECK / "model_config.json").read_text())
    acts = cfg["static_kv_router"]["layer_actions"]
    cap = {"none": 0, "recent_1": 1, "recent_2": 2, "recent_4": 4, "anchor": 2,
           "recent_2_anchor": 4, "recent_4_anchor": 6}
    caps = [cap[a] for a in acts]
    sum_caps = sum(caps)
    tokens_per_latent_frame = (1280 // 32) * (960 // 32)  # 30*40 = 1200
    kv_per_frame_per_layer = 2 * tokens_per_latent_frame * 3072 * 2  # K+V, BF16
    kv_cache_bf16 = kv_per_frame_per_layer * sum_caps
    kv_cache_int8 = kv_cache_bf16 // 2
    cross_kv_bf16 = 30 * 2 * 512 * 3072 * 2

    # LQ4xProj streaming state for B1 60x80 latent spatial grid (BF16)
    lq_state_bf16 = (3 * 768 * 60 * 80 + 3 * 2048 * 60 * 80) * 2

    # Quantization options (full transformer scope = all quantizable >=1M)
    option_bytes = {}
    for mode, group in (("bf16", 0), ("int8_per_out", 0), ("int4_g", 128), ("int4_g", 64), ("int4_g", 32), ("fp8_per_out", 0)):
        key = mode if not group else f"{mode}{group}"
        qw, sb, hp = quant_bytes(rows, mode, group=group)
        option_bytes[key] = {"quant_weight_bytes": qw, "scale_bytes": sb, "high_precision_bytes": hp,
                             "transformer_bytes": qw + sb + hp}

    # Mixed block options: attention/FFN separated
    def mixed_bytes(attn_mode, ffn_mode, group=128, cond_bf16=True):
        total = 0
        detail = defaultdict(int)
        for r in rows:
            c = category(r["name"])
            if not is_quantizable(r):
                total += r["numel"] * 2
                continue
            if c == "condition_embedder" and cond_bf16:
                total += r["numel"] * 2
                detail["bf16"] += r["numel"] * 2
                continue
            if c in ("blocks_attention", "blocks_ffn"):
                m = attn_mode if c == "blocks_attention" else ffn_mode
            elif c in ("lq_proj_conv", "lq_proj_out"):
                m = "int8_per_out"
            elif cond_bf16:
                m = "bf16"
            else:
                m = "int8_per_out"
            n = r["numel"]
            out = r["shape"][0]
            if m == "bf16":
                b = n * 2
            elif m == "int8_per_out":
                b = n + out * 4
            elif m == "int4_g":
                inner = n // out
                b = n // 2 + out * math.ceil(inner / group) * 2
            elif m == "fp8_per_out":
                b = n + out * 4
            else:
                raise ValueError(m)
            total += b
            detail[m] += b
        return {"total_bytes": total, "by_mode": dict(detail)}

    # Non-weight persistent state at B1
    components = {
        "flashdecoder_bf16": fd_params * 2,
        "prompt_bf16": prompt_bf16,
        "cross_kv_bf16": cross_kv_bf16,
        "kv_cache_bf16": kv_cache_bf16,
        "lq_stream_state_bf16": lq_state_bf16,
    }
    # Available budget for weights + workspace after persistent components (excluding workspace)
    persistent_non_weights = sum(components.values())

    # Estimate PyTorch B1 peak accounting from frozen JSON if present
    pt_peak_alloc = None
    try:
        pt = json.loads((EVID / "pytorch_B1.json").read_text()) if (EVID / "pytorch_B1.json").exists() else None
        if pt is None:
            pt = json.loads((ROOT / "benchmarks/evidence/20261217_baseline/pytorch_B1.json").read_text())
        pt_peak_alloc = pt["warmup"][-1]["peak_allocated_gib"] * (2 ** 30)
    except Exception:
        pass

    out = {
        "budget": {
            "vulkan_heap_size_bytes": BUDGET_HEAP_BYTES,
            "vulkan_heap_budget_bytes": BUDGET_USABLE_BYTES,
            "vulkan_heap_budget_gib": BUDGET_USABLE_BYTES / 2**30,
            "heap_size_gib": BUDGET_HEAP_BYTES / 2**30,
        },
        "transformer": {
            "total_params": total_trans,
            "total_bf16_bytes": total_trans_bf16,
            "categories": {k: v for k, v in sorted(cat.items(), key=lambda x: -x[1]["params"])},
        },
        "flashdecoder": {"params": fd_params, "fp32_master_bytes": fd_params * 4, "bf16_bytes": fd_params * 2, "dtypes": dict(fd_dtypes)},
        "prompt": {"params": prompt_params, "bf16_bytes": prompt_bf16},
        "geometry_B1": {
            "latent_grid": [60, 80], "token_grid": [30, 40],
            "tokens_per_latent_frame": tokens_per_latent_frame,
            "kv_capacity_sum_over_layers": sum_caps,
            "kv_capacities": caps,
            "kv_per_frame_per_layer_bytes": kv_per_frame_per_layer,
            "kv_cache_bf16_bytes": kv_cache_bf16,
            "kv_cache_int8_bytes": kv_cache_int8,
            "cross_kv_bf16_bytes": cross_kv_bf16,
        },
        "persistent_non_weight_components_bytes": components,
        "persistent_non_weight_total_bytes": persistent_non_weights,
        "quantization_options_transformer_bytes": option_bytes,
        "mixed_block_options": {
            "attn_bf16_ffn_int4_g128_lq_int8_cond_bf16": mixed_bytes("bf16", "int4_g", 128),
            "attn_int8_ffn_int4_g128_lq_int8_cond_bf16": mixed_bytes("int8_per_out", "int4_g", 128),
            "attn_int8_ffn_bf16_lq_int8_cond_bf16": mixed_bytes("int8_per_out", "bf16", 128),
            "int8_blocks_lq_cond_bf16": mixed_bytes("int8_per_out", "int8_per_out", 128),
            "mixed_attn_int4g128_ffn_int8_cond_bf16": mixed_bytes("int4_g", "int8_per_out", 128),
        },
        "pytorch_b1_reference_peak_allocated_bytes": pt_peak_alloc,
        "pytorch_b1_reference_peak_allocated_gib": (pt_peak_alloc / 2**30) if pt_peak_alloc else None,
        "pytorch_b1_nonweight_overhead_est_bytes": (pt_peak_alloc - sum(components.values()) - (total_trans + prompt_params + fd_params) * 2) if pt_peak_alloc else None,
    }

    # Option totals with workspace cases (streaming buffers / arena)
    def total(weight_option_bytes, arena_bytes, stream_buffer_bytes=0, decoder_bytes=None, include_condition_embedder=True):
        if decoder_bytes is None:
            decoder_bytes = fd_params * 2
        base = persistent_non_weights - fd_params * 2 + decoder_bytes
        return weight_option_bytes + base + arena_bytes + stream_buffer_bytes

    arena_cases = {"arena_512mib": 512 * 2**20, "arena_1gib": 1 * 2**30}
    options = {}
    bf16_all = total_trans_bf16
    # For steady loop, condition_embedder (88.9M params = 177.8MB BF16 / 89MB INT8) can be freed after precompute.
    cond_row_params = cat["condition_embedder"]["params"]
    cond_bf16 = cond_row_params * 2
    cond_int8 = 0
    for r in rows:
        if category(r["name"]) != "condition_embedder":
            continue
        if is_quantizable(r):
            cond_int8 += r["numel"] + r["shape"][0] * 4
        else:
            cond_int8 += r["numel"] * r["dtype_bytes"]
    for aname, ab in arena_cases.items():
        options[f"bf16_streaming_only_{aname}"] = {
            "total_bytes": total(0, ab, stream_buffer_bytes=256 * 2**20),
            "detail": "no resident transformer block weights; 256 MiB streaming ring + resident decoder/KV/state",
        }
        options[f"int8_all_resident_{aname}"] = {
            "total_bytes": total(option_bytes["int8_per_out"]["transformer_bytes"], ab),
            "detail": "INT8 all large transformer weights resident",
        }
        options[f"int8_loop_resident_no_cond_{aname}"] = {
            "total_bytes": total(option_bytes["int8_per_out"]["transformer_bytes"] - cond_int8, ab),
            "detail": "INT8 all weights, condition_embedder INT8 freed after precompute",
        }
        options[f"int4_g128_all_resident_{aname}"] = {
            "total_bytes": total(option_bytes["int4_g128"]["transformer_bytes"], ab),
            "detail": "INT4 group=128 symmetric, FP16 scales",
        }
        options[f"int4_g64_all_resident_{aname}"] = {
            "total_bytes": total(option_bytes["int4_g64"]["transformer_bytes"], ab),
            "detail": "INT4 group=64 symmetric, FP16 scales",
        }
        options[f"fp8_e4m3_all_resident_{aname}"] = {
            "total_bytes": total(option_bytes["fp8_per_out"]["transformer_bytes"], ab),
            "detail": "FP8 E4M3 per-out-channel scale (GLSL toolchain not yet verified)",
        }
        for mname, mres in out["mixed_block_options"].items():
            options[f"{mname}_{aname}"] = {"total_bytes": total(mres["total_bytes"], ab), "detail": mname}
            if mname == "int8_blocks_lq_cond_bf16":
                options[f"int8_blocks_lq_cond_freed_{aname}"] = {
                    "total_bytes": total(mres["total_bytes"] - cond_bf16, ab),
                    "detail": "condition_embedder BF16 streamed once at init then freed",
                }
    for k, v in options.items():
        v["total_gib"] = v["total_bytes"] / 2**30
        v["headroom_bytes"] = BUDGET_USABLE_BYTES - v["total_bytes"]
        v["fits_usable_budget"] = v["headroom_bytes"] >= 0
    out["options_total_bytes"] = options
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
