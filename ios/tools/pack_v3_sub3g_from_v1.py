#!/usr/bin/env python3
"""Pack a candidate sub-3 GiB (~2.95 GiB) mixed-precision package from recavsr_ios_v1.bin:
  - L0 & L29 (first & last DiT layers): full W8A16-G128 (protects input/output distribution)
  - L1 & L28: W8A16-G128 Attention + MSE-clipped Asymmetric W4A16-G64 FFN
  - L2..L27 (26 interior DiT layers): MSE-clipped Asymmetric W4A16-G64 Attention & FFN
  - LQ4xProj conv1/conv2: W8A16-G128 (-266 MiB)
  - FlashDecoder-S: Selective W8A16-G128 on FFN gate/up/down (-41 MiB), Attention/Proj FP16
"""
from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch

from pack_v2_hybrid_from_v1 import (
    HEADER_FMT,
    HEADER_SIZE,
    LAYER_DESC_FMT,
    LAYER_DESC_SIZE,
    MAGIC,
    PAGE_SIZE,
    TENSOR_ALIGN,
    VERSION,
    pad_file,
    quantize_u4_asym_g64_mse,
    quantize_w8_g128,
    write_array,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", type=Path, default=Path("ios/work/pkg_v1"))
    ap.add_argument("--out-dir", type=Path, default=Path("ios/work/pkg_v3_sub3g"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    in_man = json.loads((args.in_dir / "manifest.json").read_text())
    in_bin = args.in_dir / in_man["file_name"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_bin = args.out_dir / "recavsr_ios_v3_sub3g.bin"
    out_man_path = args.out_dir / "manifest.json"

    num_layers = len(in_man["layers"])
    layer_descs = []
    manifest_layers = []
    manifest_fdec = []
    manifest_static = []

    attn_w_names = {
        "attn1.to_q.weight", "attn1.to_k.weight", "attn1.to_v.weight", "attn1.to_out.0.weight",
        "attn2.to_q.weight", "attn2.to_out.0.weight",
    }
    ffn_w_names = {"ffn.net.0.proj.weight", "ffn.net.2.weight"}

    with open(in_bin, "rb") as fin, open(out_bin, "wb") as fout:
        fout.write(b"\x00" * HEADER_SIZE)
        layer_table_offset = pad_file(fout, 256)
        fout.write(b"\x00" * (num_layers * LAYER_DESC_SIZE))

        def read_raw(t: dict) -> bytes:
            fin.seek(t["abs_offset"])
            return fin.read(t["bytes"])

        # 1. DiT layers
        for li, lm in enumerate(in_man["layers"]):
            layer_start = pad_file(fout, PAGE_SIZE)
            records = []
            tmap = {t["name"]: t for t in lm["tensors"]}
            w4_ffn = (1 <= li <= num_layers - 2)
            w4_attn = (2 <= li <= num_layers - 3)

            skip_names = set()
            for t in lm["tensors"]:
                name = t["name"]
                if name in skip_names:
                    continue
                do_w4 = (w4_ffn and name in ffn_w_names) or (w4_attn and name in attn_w_names)
                if do_w4:
                    ts = tmap[name + ".qscale"]
                    skip_names.add(name + ".qscale")
                    q_i8 = np.frombuffer(read_raw(t), dtype=np.int8).reshape(t["shape"])
                    s_f16 = np.frombuffer(read_raw(ts), dtype=np.float16).reshape(ts["shape"])
                    N, K = q_i8.shape
                    w_f32 = (q_i8.astype(np.float32).reshape(N, K // 128, 128) * s_f16.astype(np.float32)[..., None]).reshape(N, K)
                    packed, sc, zr = quantize_u4_asym_g64_mse(w_f32, group_size=64)
                    write_array(fout, packed, name, "u4", layer_start, records)
                    write_array(fout, sc, name + ".qscale", "f16", layer_start, records)
                    write_array(fout, zr, name + ".qzero", "f16", layer_start, records)
                else:
                    raw = read_raw(t)
                    pos = pad_file(fout, TENSOR_ALIGN)
                    fout.write(raw)
                    records.append({
                        "name": name, "dtype": t["dtype"], "shape": t["shape"],
                        "offset": pos - layer_start, "abs_offset": pos, "bytes": len(raw),
                    })

            layer_end = pad_file(fout, PAGE_SIZE)
            layer_bytes = layer_end - layer_start
            qtype = 3 if (w4_ffn or w4_attn) else 1
            layer_descs.append((li, qtype, layer_start, layer_bytes))
            manifest_layers.append({
                "layer_index": li,
                "quant_type": "w4_asym_all_g64" if w4_attn else ("w4_asym_ffn_g64" if w4_ffn else "w8a16_g128"),
                "group_size": 128,
                "file_offset": layer_start,
                "byte_size": layer_bytes,
                "tensors": records,
            })
            if li in (0, 1, 2, 15, 29):
                print(f"[pack_v3] layer {li:02d}: {layer_bytes / (1024**2):.2f} MiB", flush=True)

        # 2. FlashDecoder-S (Selective W8A16-G128 on FFN gate/up/down, FP16 on Attention & Proj)
        fdec_start = pad_file(fout, PAGE_SIZE)
        for t in in_man["flashdecoder"]["tensors"]:
            name = t["name"]
            if "feed_forward." in name and name.endswith(".weight"):
                w_f16 = np.frombuffer(read_raw(t), dtype=np.float16).reshape(t["shape"])
                q_i8, s_f16 = quantize_w8_g128(w_f16.astype(np.float32))
                write_array(fout, q_i8, name, "i8", fdec_start, manifest_fdec)
                write_array(fout, s_f16, name + ".qscale", "f16", fdec_start, manifest_fdec)
            else:
                raw = read_raw(t)
                pos = pad_file(fout, TENSOR_ALIGN)
                fout.write(raw)
                manifest_fdec.append({
                    "name": name, "dtype": t["dtype"], "shape": t["shape"],
                    "offset": pos - fdec_start, "abs_offset": pos, "bytes": len(raw),
                })
        fdec_end = pad_file(fout, PAGE_SIZE)
        fdec_bytes = fdec_end - fdec_start
        print(f"[pack_v3] FlashDecoder selective W8: {fdec_bytes/(1024**2):.1f} MiB (vs 109.1 MiB FP16)", flush=True)

        # 3. Static assets (lq_proj conv1/conv2 W8A16-G128)
        static_start = pad_file(fout, PAGE_SIZE)
        for t in in_man["static_assets"]["tensors"]:
            name = t["name"]
            if name in ("lq_proj.conv1.weight", "lq_proj.conv2.weight"):
                w_f16 = np.frombuffer(read_raw(t), dtype=np.float16).reshape(t["shape"])
                N = t["shape"][0]
                K = int(np.prod(t["shape"][1:]))
                q_i8, s_f16 = quantize_w8_g128(w_f16.astype(np.float32).reshape(N, K))
                write_array(fout, q_i8, name, "i8", static_start, manifest_static)
                write_array(fout, s_f16, name + ".qscale", "f16", static_start, manifest_static)
            else:
                raw = read_raw(t)
                pos = pad_file(fout, TENSOR_ALIGN)
                fout.write(raw)
                manifest_static.append({
                    "name": name, "dtype": t["dtype"], "shape": t["shape"],
                    "offset": pos - static_start, "abs_offset": pos, "bytes": len(raw),
                })
        static_end = pad_file(fout, PAGE_SIZE)
        static_bytes = static_end - static_start
        total_bytes = fout.tell()

        fout.seek(0)
        fout.write(struct.pack(
            HEADER_FMT, MAGIC, VERSION, num_layers, 3, total_bytes,
            layer_table_offset, num_layers, fdec_start, fdec_bytes,
            static_start, static_bytes, b"\x00" * 40,
        ))
        fout.seek(layer_table_offset)
        for d in layer_descs:
            fout.write(struct.pack(LAYER_DESC_FMT, *d))

    out_man = dict(in_man)
    out_man["format"] = "recavsr_ios_v3_sub3g"
    out_man["quant_mode"] = "w4_asym_g64_interior_w8_edge_fdec_ffn_lq"
    out_man["file_name"] = out_bin.name
    out_man["total_bytes"] = total_bytes
    out_man["total_gib"] = round(total_bytes / (1024**3), 4)
    out_man["sha256"] = ""
    out_man["layers"] = manifest_layers
    out_man["flashdecoder"] = {"file_offset": fdec_start, "byte_size": fdec_bytes, "tensors": manifest_fdec}
    out_man["static_assets"] = {"file_offset": static_start, "byte_size": static_bytes, "tensors": manifest_static}
    out_man_path.write_text(json.dumps(out_man, indent=2) + "\n")
    print(f"[pack_v3] DONE in {time.perf_counter()-t0:.1f}s | {out_bin.name} = {total_bytes/(1024**3):.3f} GiB", flush=True)


if __name__ == "__main__":
    main()
