"""Incremental FlashDecoder weight packer (W8A16 group-128).

Reads the FlashDecoder safetensors checkpoint and writes a standalone group file
for the flashdecoder group (group id 31), plus a full manifest that overrides
that group via an `F <group_id> <file>` line. All other groups stay in the
existing weights file, so only this group's bytes need to be uploaded.

Usage:
  python benchmarks/vulkan_executor/scripts/pack_decoder_only.py \
      --base-manifest benchmarks/vulkan_executor/_work/pack_q8/weights_q8_manifest.txt \
      --out benchmarks/vulkan_executor/_work/pack_dec \
      --weights-name weights_fdec.bin --manifest-name weights_q8d_manifest.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from safetensors import safe_open

from pack_assets import (
    GroupBuilder,
    add_bias,
    add_linear_weight,
    add_quant_linear_weight,
    add_vector_bf16,
    add_vector_f32,
    align,
    is_flash_rmsnorm,
    npad,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weights-name", default="weights_fdec.bin")
    ap.add_argument("--manifest-name", default="weights_q8d_manifest.txt")
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--min-elems", type=int, default=0,
                    help="quantize linear weights with numel >= min-elems (default: all)")
    ap.add_argument("--keep-bf16", default="",
                    help="comma-separated substrings of tensor names to keep BF16")
    ap.add_argument("--no-fuse-qkv", action="store_true",
                    help="keep separate query/key/value weights/biases (default: fuse into attention.qkv)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    keep = [s for s in args.keep_bf16.split(",") if s]
    fuse_qkv = not args.no_fuse_qkv

    base_lines = args.base_manifest.read_text(encoding="utf-8").splitlines()
    group_lines = []
    tensor_lines = []
    extra_lines = []
    for line in base_lines:
        toks = line.split()
        if not toks:
            continue
        if toks[0] == "G":
            group_lines.append(toks)
        elif toks[0] == "T":
            tensor_lines.append(toks)
        elif toks[0] == "F":
            extra_lines.append(toks)
    dec_gid = None
    for g in group_lines:
        if g[2] == "flashdecoder":
            dec_gid = int(g[1])
    if dec_gid is None:
        raise SystemExit("flashdecoder group not found in base manifest")

    flash_path = ROOT / "checkpoints" / "flashdecoder.safetensors"
    out_w = args.out / args.weights_name
    manifest = []
    with safe_open(str(flash_path), "pt") as sf, open(out_w, "wb") as fw:
        fkeys = sorted(sf.keys())
        shapes = {k: tuple(sf.get_slice(k).get_shape()) for k in fkeys}
        gb = GroupBuilder(fw, dec_gid, "flashdecoder")
        qkv_parts = (".attention.query.", ".attention.key.", ".attention.value.")
        for k in fkeys:
            t = sf.get_tensor(k)
            if fuse_qkv and any(p in k for p in qkv_parts) and (k.endswith(".weight") or k.endswith(".bias")):
                # Emit the fused qkv tensor/bias once at the key.weight position; skip separate ones.
                if k.endswith(".attention.key.weight"):
                    base = k[: -len("key.weight")]
                    wq = sf.get_tensor(base + "query.weight")
                    wk = sf.get_tensor(base + "key.weight")
                    wv = sf.get_tensor(base + "value.weight")
                    bq = sf.get_tensor(base + "query.bias")
                    bk = sf.get_tensor(base + "key.bias")
                    bv = sf.get_tensor(base + "value.bias")
                    wcat = torch.cat([wq, wk, wv], dim=0).contiguous()
                    bcat = torch.cat([bq, bk, bv], dim=0).contiguous()
                    numel = int(wcat.shape[0] * wcat.shape[1])
                    if numel >= args.min_elems and not any(s in base for s in keep):
                        add_quant_linear_weight(gb, base + "qkv.weight", wcat, args.group, per_channel=False)
                    else:
                        add_linear_weight(gb, base + "qkv.weight", wcat)
                    add_bias(gb, base + "qkv.bias", bcat, npad(wcat.shape[0]))
                continue
            if is_flash_rmsnorm(k):
                add_vector_f32(gb, k, t)
            elif k.endswith(".weight") and t.ndim == 2:
                numel = int(t.shape[0] * t.shape[1])
                if numel >= args.min_elems and not any(s in k for s in keep):
                    add_quant_linear_weight(gb, k, t, args.group, per_channel=False)
                else:
                    add_linear_weight(gb, k, t)
            elif k.endswith(".bias") and t.ndim == 1:
                base = k[:-5] + ".weight"
                n = shapes[base][0] if base in shapes else t.numel()
                add_bias(gb, k, t, npad(n))
            else:
                add_vector_bf16(gb, k, t)
        manifest = list(gb.tensors)
        gid, off = gb.finish()
    dec_size = align(out_w.stat().st_size, 1024)

    out_manifest = []
    out_manifest.append(f"GROUPS {len(group_lines)}")
    for g in group_lines:
        gid_i = int(g[1])
        off = int(g[3]) if gid_i != dec_gid else 0
        size = int(g[4]) if gid_i != dec_gid else dec_size
        out_manifest.append(f"G {g[1]} {g[2]} {off} {size}")
    for e in extra_lines:
        if int(e[1]) != dec_gid:
            out_manifest.append(" ".join(e))
    out_manifest.append(f"F {dec_gid} {args.weights_name}")
    new_tensors = [t for t in tensor_lines if int(t[2]) != dec_gid]
    out_manifest.append(f"TENSORS {len(new_tensors) + len(manifest)}")
    for t in new_tensors:
        out_manifest.append(" ".join(t))
    for t in manifest:
        out_manifest.append(
            f"T {t['name']} {t['group']} {t['offset']} {t['numel']} {t['dtype']} {t['rows']} {t['cols']}"
        )
    qmode = "w8a16"
    for line in base_lines:
        if line.startswith("QMODE "):
            qmode = line.split()[1]
        if line.startswith("QGROUP "):
            out_manifest.append(line)
    # keep QMODE/QGROUP tail consistent with base manifest
    if not any(l.startswith("QGROUP ") for l in out_manifest):
        out_manifest.append(f"QGROUP {args.group}")
    if not any(l.startswith("QMODE ") for l in out_manifest):
        out_manifest.append(f"QMODE {qmode}")
    # place QMODE before QGROUP like pack_assets.py
    tail = [l for l in out_manifest if l.startswith(("QMODE ", "QGROUP "))]
    out_manifest = [l for l in out_manifest if not l.startswith(("QMODE ", "QGROUP "))] + tail
    (args.out / args.manifest_name).write_text("\n".join(out_manifest) + "\n", encoding="utf-8")

    nq = sum(1 for t in manifest if t["dtype"] == "i8")
    print(f"wrote {out_w} ({out_w.stat().st_size} bytes, group {dec_gid}, tensors {len(manifest)}, quantized {nq})")
    print(f"wrote {args.out / args.manifest_name}")


if __name__ == "__main__":
    main()
