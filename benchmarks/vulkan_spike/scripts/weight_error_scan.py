"""Per-tensor weight quantization error scan (INT8 / FP8 E4M3 / INT4 group128).

Reads transformer.safetensors tensor-by-tensor onto CUDA, computes relative
L2 error and outlier ratio, aggregates per layer, and writes JSON.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "benchmarks" / "vulkan_spike" / "evidence" / "weight_error_scan.json"


def err_stats(w: torch.Tensor, mode: str):
    wf = w.float()
    shape = wf.shape
    flat = wf.reshape(shape[0], -1)
    n = flat.numel()
    if mode == "int8":
        amax = flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        scale = amax / 127.0
        q = torch.round(flat / scale).clamp(-127, 127)
        dq = q * scale
    elif mode == "fp8":
        amax = flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        scale = amax / 448.0
        dq = (flat / scale).to(torch.float8_e4m3fn).float() * scale
    elif mode == "int4g128":
        g = 128
        pad = (g - flat.shape[1] % g) % g
        fp = torch.nn.functional.pad(flat, (0, pad)) if pad else flat
        blocks = fp.reshape(shape[0], -1, g)
        amax = blocks.abs().amax(dim=2, keepdim=True).clamp_min(1e-12)
        scale = amax / 7.0
        q = torch.round(blocks / scale).clamp(-7, 7)
        dq = (q * scale).reshape(shape[0], -1)[:, : flat.shape[1]]
    else:
        raise ValueError(mode)
    diff = (flat - dq).double()
    denom = flat.double().norm().clamp_min(1e-12)
    rel = (diff.norm() / denom).item()
    max_rel = (diff.abs().amax() / flat.abs().amax().clamp_min(1e-12)).item()
    rms = flat.double().pow(2).mean().sqrt().item()
    amax_all = flat.abs().amax().item()
    return {
        "rel_l2": rel,
        "max_abs_rel": max_rel,
        "rms": rms,
        "amax_over_rms": amax_all / max(rms, 1e-12),
        "numel": int(n),
    }


def layer_key(name: str):
    if name.startswith("blocks."):
        parts = name.split(".")
        return f"blocks.{parts[1]}.{parts[2]}"
    if name.startswith("lq_proj."):
        return "lq_proj"
    if name.startswith("condition_embedder."):
        return "condition_embedder"
    if name.startswith("sr_proj."):
        return "sr_proj"
    return name.split(".")[0]


def main():
    modes = ["int8", "fp8", "int4g128"]
    rows = []
    with safe_open(str(ROOT / "checkpoints" / "transformer.safetensors"), "pt") as sf:
        keys = list(sf.keys())
        for i, k in enumerate(keys):
            sl = sf.get_slice(k)
            shape = tuple(sl.get_shape())
            n = 1
            for d in shape:
                n *= d
            if len(shape) < 2 or n < 1_000_000:
                continue
            w = sf.get_tensor(k).cuda()
            entry = {"name": k, "shape": list(shape), "layer": layer_key(k)}
            for m in modes:
                entry[m] = err_stats(w, m)
            rows.append(entry)
            del w
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if (i + 1) % 100 == 0:
                print(f"scanned {i+1}/{len(keys)} tensors", flush=True)

    by_layer = {}
    for m in modes:
        agg = defaultdict(lambda: [0.0, 0.0, 0])  # sumsq err, sumsq w, numel
        for r in rows:
            weight = r[m]["numel"]
            # recover approximate sumsq error ratio * norm: recompute via rel_l2^2 * norm^2 not stored; use weighted rel_l2^2 by numel as proxy
            # store per-tensor rel_l2 and aggregate max
            lk = r["layer"]
            agg[lk][0] = max(agg[lk][0], r[m]["rel_l2"])
            agg[lk][1] = max(agg[lk][1], r[m]["amax_over_rms"])
            agg[lk][2] += weight
        by_layer[m] = {
            lk: {"max_rel_l2": v[0], "max_amax_over_rms": v[1], "quantized_params": v[2]}
            for lk, v in sorted(agg.items(), key=lambda x: -x[1][0])
        }
    top = {}
    for m in modes:
        top[m] = sorted(
            [{"name": r["name"], "layer": r["layer"], **r[m]} for r in rows],
            key=lambda x: -x["rel_l2"],
        )[:20]
    out = {
        "modes": modes,
        "tensor_count": len(rows),
        "top20_worst_tensors": top,
        "by_layer": by_layer,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    for m in modes:
        print(f"=== {m} worst tensors by rel_l2")
        for r in top[m][:10]:
            print(f"  {r['name']:60s} rel_l2={r['rel_l2']:.5f} amax/rms={r['amax_over_rms']:.1f}")


if __name__ == "__main__":
    main()
