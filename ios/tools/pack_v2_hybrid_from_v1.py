#!/usr/bin/env python3
"""Convert recavsr_ios_v1.bin (4.96 GiB W8A16-G128) into a candidate compressed hybrid package:
  - DiT Attention (all 30 layers) & Edge FFN (L0, L1, L28, L29): preserved as W8A16-G128 (i8)
  - Interior DiT FFN (L2..L27, 26 layers): MSE-clipped Asymmetric W4A16-G64 (u4 + f16 scale/zero)
  - LQ4xProj conv1 & conv2: quantized from FP16 to W8A16-G128 (i8 + f16 scale)
  - FlashDecoder-S: preserved as FP16 (109 MiB)

Target size: ~3.73 GiB (-1.23 GiB / -25% vs v1), with zero-calibration MSE-optimal clipping.
"""
from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch

MAGIC = 0x52435652
VERSION = 1
PAGE_SIZE = 16384
TENSOR_ALIGN = 256
HEADER_FMT = "<IIIIQQQQQQQ40s"
LAYER_DESC_FMT = "<IIQQ"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
LAYER_DESC_SIZE = struct.calcsize(LAYER_DESC_FMT)


def align_up(v: int, a: int) -> int:
    return (v + (a - 1)) & ~(a - 1)


def pad_file(f, alignment: int) -> int:
    pos = f.tell()
    target = align_up(pos, alignment)
    if target > pos:
        f.write(b"\x00" * (target - pos))
    return target


def write_array(f, arr: np.ndarray, name: str, dtype_str: str, base_off: int, records: list[dict]) -> None:
    pos = pad_file(f, TENSOR_ALIGN)
    raw = np.ascontiguousarray(arr).tobytes()
    f.write(raw)
    records.append({
        "name": name,
        "dtype": dtype_str,
        "shape": list(arr.shape),
        "offset": pos - base_off,
        "abs_offset": pos,
        "bytes": len(raw),
    })


def quantize_w8_g128(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    N, K = w_f32.shape
    ng = K // 128
    wg = w_f32.reshape(N, ng, 128)
    s = np.maximum(np.max(np.abs(wg), axis=-1, keepdims=True) / 127.0, 1e-12)
    q = np.clip(np.rint(wg / s), -127, 127).astype(np.int8).reshape(N, K)
    return q, s.squeeze(-1).astype(np.float16)


def quantize_u4_asym_g64_mse(w_f32: np.ndarray, group_size: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Asymmetric 4-bit quantization (q in [0..15], w ≈ q * scale + zero) with per-group MSE clipping (MPS accelerated)."""
    N, K = w_f32.shape
    ng = K // group_size
    dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    with torch.no_grad():
        wg = torch.from_numpy(w_f32).to(dev, dtype=torch.float32).view(N, ng, group_size)
        wmin = wg.amin(dim=-1, keepdim=True)
        wmax = wg.amax(dim=-1, keepdim=True)
        mid = 0.5 * (wmin + wmax)
        half_rng = 0.5 * (wmax - wmin)

        best_err = torch.full((N, ng), float("inf"), device=dev, dtype=torch.float32)
        best_s = torch.zeros((N, ng), device=dev, dtype=torch.float32)
        best_z = torch.zeros((N, ng), device=dev, dtype=torch.float32)

        for alpha in (1.00, 0.96, 0.92, 0.88):
            lo = mid - alpha * half_rng
            hi = mid + alpha * half_rng
            s = ((hi - lo) / 15.0).clamp_(min=1e-12)
            q = torch.round((wg - lo) / s).clamp_(0.0, 15.0)
            err = ((wg - (q * s + lo)) ** 2).mean(dim=-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, s.squeeze(-1), best_s)
            best_z = torch.where(better, lo.squeeze(-1), best_z)

        s_f16 = best_s.to(torch.float16)
        z_f16 = best_z.to(torch.float16)
        s_use = s_f16.float().unsqueeze(-1).clamp_(min=1e-12)
        z_use = z_f16.float().unsqueeze(-1)
        q_final = torch.round((wg - z_use) / s_use).clamp_(0.0, 15.0).to(torch.uint8).view(N, K)
        packed = (q_final[:, 0::2] | (q_final[:, 1::2] << 4)).cpu().numpy()
        return packed, s_f16.cpu().numpy(), z_f16.cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", type=Path, default=Path("ios/work/pkg_v1"))
    ap.add_argument("--out-dir", type=Path, default=Path("ios/work/pkg_v2_hybrid"))
    ap.add_argument("--edge-layers", type=int, default=2, help="Keep first/last N DiT layers FFN in W8")
    args = ap.parse_args()

    t0 = time.perf_counter()
    in_man = json.loads((args.in_dir / "manifest.json").read_text())
    in_bin = args.in_dir / in_man["file_name"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_bin = args.out_dir / "recavsr_ios_v2_hybrid.bin"
    out_man_path = args.out_dir / "manifest.json"

    num_layers = len(in_man["layers"])
    edge_set = set(range(args.edge_layers)) | set(range(num_layers - args.edge_layers, num_layers))

    layer_descs = []
    manifest_layers = []
    manifest_fdec = []
    manifest_static = []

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
            use_w4_ffn = (li not in edge_set)

            skip_names = set()
            for t in lm["tensors"]:
                name = t["name"]
                if name in skip_names:
                    continue
                if use_w4_ffn and name in ("ffn.net.0.proj.weight", "ffn.net.2.weight"):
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
                        "name": name,
                        "dtype": t["dtype"],
                        "shape": t["shape"],
                        "offset": pos - layer_start,
                        "abs_offset": pos,
                        "bytes": len(raw),
                    })

            layer_end = pad_file(fout, PAGE_SIZE)
            layer_bytes = layer_end - layer_start
            qtype = 3 if use_w4_ffn else 1
            layer_descs.append((li, qtype, layer_start, layer_bytes))
            manifest_layers.append({
                "layer_index": li,
                "quant_type": "w4_asym_ffn_g64" if use_w4_ffn else "w8a16_g128",
                "group_size": 128,
                "file_offset": layer_start,
                "byte_size": layer_bytes,
                "tensors": records,
            })
            if li in (0, 2, 15, 29):
                print(f"[pack_v2] layer {li:02d}: {layer_bytes / (1024**2):.2f} MiB ({'W4-FFN' if use_w4_ffn else 'W8'})", flush=True)

        # 2. FlashDecoder (exact copy, FP16)
        fdec_start = pad_file(fout, PAGE_SIZE)
        for t in in_man["flashdecoder"]["tensors"]:
            raw = read_raw(t)
            pos = pad_file(fout, TENSOR_ALIGN)
            fout.write(raw)
            manifest_fdec.append({
                "name": t["name"], "dtype": t["dtype"], "shape": t["shape"],
                "offset": pos - fdec_start, "abs_offset": pos, "bytes": len(raw),
            })
        fdec_end = pad_file(fout, PAGE_SIZE)
        fdec_bytes = fdec_end - fdec_start

        # 3. Static assets (quantize lq_proj.conv1 & conv2 to W8A16-G128 -> -266 MiB!)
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
                print(f"[pack_v2] static {name}: FP16 {t['bytes']/1e6:.1f} MB -> W8 {(q_i8.nbytes+s_f16.nbytes)/1e6:.1f} MB", flush=True)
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
    out_man["format"] = "recavsr_ios_v2_hybrid"
    out_man["quant_mode"] = "w4_asym_ffn_g64_w8_attn_lq"
    out_man["file_name"] = out_bin.name
    out_man["total_bytes"] = total_bytes
    out_man["total_gib"] = round(total_bytes / (1024**3), 4)
    out_man["sha256"] = ""
    out_man["layers"] = manifest_layers
    out_man["flashdecoder"] = {"file_offset": fdec_start, "byte_size": fdec_bytes, "tensors": manifest_fdec}
    out_man["static_assets"] = {"file_offset": static_start, "byte_size": static_bytes, "tensors": manifest_static}
    out_man_path.write_text(json.dumps(out_man, indent=2) + "\n")
    print(f"[pack_v2] DONE in {time.perf_counter()-t0:.1f}s | {out_bin.name} = {total_bytes/(1024**3):.3f} GiB (vs v1 4.958 GiB)", flush=True)


if __name__ == "__main__":
    main()
