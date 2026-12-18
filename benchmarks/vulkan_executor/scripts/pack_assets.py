"""Pack ReCaVSR B1 weights/inputs/constants for the native Vulkan executor.

Outputs (under --out, default benchmarks/vulkan_executor/_work/pack):
  weights.bin          BF16/FP32 packed tensor groups (blocks, lq_proj, flashdecoder,
                       condition_embedder, misc)
  weights_manifest.txt group/tensor offsets, shapes, dtypes
  assets.bin           prompt, noise chunks, RoPE tables, vae mean/std, target-res frames
  assets_manifest.txt  asset offsets/sizes and metadata
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from safetensors import safe_open

# ----------------------------- helpers -------------------------------------

def align(x: int, a: int = 256) -> int:
    return (x + a - 1) // a * a


def npad(n: int) -> int:
    return (n + 127) // 128 * 128


def torch_to_u16(t: torch.Tensor) -> np.ndarray:
    bf = t.detach().to(torch.bfloat16).contiguous()
    return bf.view(torch.uint16).cpu().numpy()


def torch_f32_np(t: torch.Tensor) -> np.ndarray:
    return t.detach().to(torch.float32).contiguous().cpu().numpy()


class GroupBuilder:
    """Writes one contiguous group file region and records tensor metadata."""

    def __init__(self, fw, group_id: int, name: str):
        self.fw = fw
        self.group_id = group_id
        self.name = name
        self.start = fw.tell()
        self.tensors = []

    def add_bytes(self, name: str, data: np.ndarray, dtype: str, rows: int, cols: int):
        # pad to 256 byte alignment
        cur = self.fw.tell() - self.start
        pad = align(cur) - cur
        if pad:
            self.fw.write(b"\0" * pad)
        rel = self.fw.tell() - self.start
        raw = data.tobytes(order="C")
        self.fw.write(raw)
        self.tensors.append({
            "name": name, "group": self.group_id, "offset": rel,
            "numel": int(data.size), "dtype": dtype, "rows": int(rows), "cols": int(cols),
        })

    def finish(self) -> tuple[int, int]:
        size = self.fw.tell() - self.start
        pad = align(size, 1024) - size
        if pad:
            self.fw.write(b"\0" * pad)
        return self.group_id, self.start


def add_linear_weight(gb: GroupBuilder, name: str, w: torch.Tensor):
    # w: [N, K] -> B_T [K, Npad] padded with zeros, BF16
    n, k = w.shape
    n_pad = npad(n)
    wt = w.detach().to(torch.bfloat16).transpose(0, 1).contiguous()  # [K, N]
    arr = np.zeros((k, n_pad), dtype=np.uint16)
    arr[:, :n] = torch_to_u16(wt)
    gb.add_bytes(name, arr, "bf16", k, n_pad)


def add_quant_linear_weight(gb: GroupBuilder, name: str, w: torch.Tensor, group: int, per_channel: bool):
    """Weight-only INT8: B_T [K, Npad] i8 + scales [ngroups, Npad] f32.
    group>0: symmetric per-group along K (per output channel, group size).
    per_channel=True: single scale per output channel over all K (ngroups=1)."""
    n, k = int(w.shape[0]), int(w.shape[1])
    n_pad = npad(n)
    wf = w.detach().float()
    if per_channel:
        g = k
        ng = 1
        flat = wf.reshape(n, k)
        amax = flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        scale = amax / 127.0
        q = torch.round(flat / scale).clamp(-127, 127).to(torch.int8)
        sc = scale.squeeze(1).to(torch.float32).cpu().numpy()  # [n]
        arr_s = np.zeros((ng, n_pad), dtype=np.float32)
        arr_s[0, :n] = sc
    else:
        g = group
        ng = (k + g - 1) // g
        pad = ng * g - k
        if pad:
            wf = torch.nn.functional.pad(wf, (0, pad))
        blocks = wf.reshape(n, ng, g)
        amax = blocks.abs().amax(dim=2, keepdim=True).clamp_min(1e-12)
        scale = amax / 127.0
        q = torch.round(blocks / scale).clamp(-127, 127).to(torch.int8).reshape(n, ng * g)[:, :k]
        sc = scale.squeeze(2).to(torch.float32).cpu().numpy()  # [n, ng]
        arr_s = np.zeros((ng, n_pad), dtype=np.float32)
        arr_s[:, :n] = sc.transpose(1, 0)
    arr_q = np.zeros((k, n_pad), dtype=np.int8)
    arr_q[:, :n] = q.t().contiguous().cpu().numpy()
    gb.add_bytes(name, arr_q, "i8", k, n_pad)
    gb.add_bytes(name + ".qscale", arr_s, "f32", ng, n_pad)


def add_bias(gb: GroupBuilder, name: str, b: torch.Tensor, n_pad: int):
    arr = np.zeros(n_pad, dtype=np.uint16)
    arr[: b.numel()] = torch_to_u16(b.reshape(-1))
    gb.add_bytes(name, arr, "bf16", 1, n_pad)


def add_vector_bf16(gb: GroupBuilder, name: str, v: torch.Tensor):
    arr = torch_to_u16(v.reshape(-1))
    gb.add_bytes(name, arr, "bf16", 1, arr.size)


def add_vector_f32(gb: GroupBuilder, name: str, v: torch.Tensor):
    arr = torch_f32_np(v.reshape(-1))
    gb.add_bytes(name, arr, "f32", 1, arr.size)


def add_conv_weight(gb: GroupBuilder, name: str, w: torch.Tensor):
    # w: [Cout, Cin, kT, kH, kW] -> B_T [kT*kH*kW*Cin, Npad] BF16, tap-major then Cin
    cout, cin, kt, kh, kw = w.shape
    n_pad = npad(cout)
    wp = w.detach().to(torch.bfloat16).permute(2, 3, 4, 1, 0).contiguous().reshape(kt * kh * kw * cin, cout)
    arr = np.zeros((kt * kh * kw * cin, n_pad), dtype=np.uint16)
    arr[:, :cout] = torch_to_u16(wp)
    gb.add_bytes(name, arr, "bf16", kt * kh * kw * cin, n_pad)


def is_flash_rmsnorm(name: str) -> bool:
    return name.endswith("attention_norm.weight") or name.endswith("feed_forward_norm.weight") \
        or name.endswith("key_norm.weight") or name.endswith("value_norm.weight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "vulkan_executor" / "_work" / "pack")
    ap.add_argument("--weights-name", default="weights.bin")
    ap.add_argument("--manifest-name", default="weights_manifest.txt")
    ap.add_argument("--skip-assets", action="store_true")
    ap.add_argument("--quant-mode", choices=["none", "w8a16", "w8a8"], default="none")
    ap.add_argument("--quant-group", type=int, default=128)
    ap.add_argument("--quant-blocks", action="store_true")
    ap.add_argument("--quant-decoder", action="store_true")
    ap.add_argument("--quant-decoder-min-elems", type=int, default=0,
                    help="only quantize flashdecoder linear weights with numel >= this (0=all)")
    args = ap.parse_args()
    qmode = args.quant_mode
    assert qmode != "none" or not (args.quant_blocks or args.quant_decoder), "quant flags require --quant-mode"
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    manifest = []
    groups_meta = []

    # ---------------------------- transformer groups -----------------------
    trans_path = ROOT / "checkpoints" / "transformer.safetensors"
    keys_by_group = {i: [] for i in range(30)}
    lq_keys, cond_keys, misc_keys = [], [], []
    with safe_open(str(trans_path), "pt") as sf:
        all_keys = list(sf.keys())
        for k in all_keys:
            if k.startswith("blocks."):
                idx = int(k.split(".")[1])
                keys_by_group[idx].append(k)
            elif k.startswith("lq_proj."):
                lq_keys.append(k)
            elif k.startswith("condition_embedder."):
                cond_keys.append(k)
            else:
                misc_keys.append(k)
       # deterministic within group
        for d in (keys_by_group,):
            for k in d:
                d[k].sort()
        lq_keys.sort(); cond_keys.sort(); misc_keys.sort()

        with open(out / args.weights_name, "wb") as fw:
            group_id = 0
            # blocks 0..29
            for bi in range(30):
                gb = GroupBuilder(fw, group_id, f"block{bi:02d}")
                for k in keys_by_group[bi]:
                    t = sf.get_tensor(k)
                    if k.endswith(".weight") and t.ndim == 2:
                        if qmode != "none" and args.quant_blocks:
                            add_quant_linear_weight(gb, k, t, args.quant_group, per_channel=(qmode == "w8a8"))
                        else:
                            add_linear_weight(gb, k, t)
                    elif k.endswith(".bias") and t.ndim == 1:
                        # Npad of associated linear is multiple of 128 for all block linears
                        if k.startswith("blocks.") and (".to_" in k or ".ffn.net." in k):
                            # if output not multiple 128 (none expected) pad via next power
                            n_pad = npad(t.numel())
                            add_bias(gb, k, t, n_pad)
                        else:
                            add_vector_bf16(gb, k, t)
                    else:
                        # norms (1D) and scale_shift_table [1,6,3072]
                        arr = torch_to_u16(t)
                        if t.ndim == 3:
                            arr = arr.reshape(t.shape[1], t.shape[2])
                            gb.add_bytes(k, arr, "bf16", t.shape[1], t.shape[2])
                        else:
                            gb.add_bytes(k, arr, "bf16", 1, arr.size)
                manifest.extend(gb.tensors)
                gid, off = gb.finish()
                groups_meta.append({"id": gid, "name": f"block{bi:02d}", "file_offset": off,
                                    "size": align(fw.tell() - off, 1024)})
                group_id += 1

            # lq_proj group
            gb = GroupBuilder(fw, group_id, "lq_proj")
            for k in lq_keys:
                t = sf.get_tensor(k)
                if k == "lq_proj.conv1.weight" or k == "lq_proj.conv2.weight":
                    add_conv_weight(gb, k, t)
                elif k == "lq_proj.out_proj.weight":
                    add_linear_weight(gb, k, t)
                elif k.endswith(".weight"):
                    add_vector_bf16(gb, k, t)
                else:
                    add_vector_bf16(gb, k, t)
            manifest.extend(gb.tensors)
            gid, off = gb.finish()
            groups_meta.append({"id": gid, "name": "lq_proj", "file_offset": off, "size": align(fw.tell() - off, 1024)})
            group_id += 1

            # flashdecoder group (FP32 master: linear/bias -> BF16, norm weights -> FP32)
            flash_path = ROOT / "checkpoints" / "flashdecoder.safetensors"
            with safe_open(str(flash_path), "pt") as fsf:
                fkeys = sorted(fsf.keys())
                shapes = {k: tuple(fsf.get_slice(k).get_shape()) for k in fkeys}
                gb = GroupBuilder(fw, group_id, "flashdecoder")
                for k in fkeys:
                    t = fsf.get_tensor(k)
                    if is_flash_rmsnorm(k):
                        add_vector_f32(gb, k, t)
                    elif k.endswith(".weight") and t.ndim == 2:
                        if qmode != "none" and args.quant_decoder and t.shape[0] * t.shape[1] >= args.quant_decoder_min_elems:
                            add_quant_linear_weight(gb, k, t, args.quant_group, per_channel=(qmode == "w8a8"))
                        else:
                            add_linear_weight(gb, k, t)
                    elif k.endswith(".bias") and t.ndim == 1:
                        base = k[:-5] + ".weight"
                        n = shapes[base][0] if base in shapes else t.numel()
                        add_bias(gb, k, t, npad(n))
                    else:
                        add_vector_bf16(gb, k, t)
                manifest.extend(gb.tensors)
                gid, off = gb.finish()
                groups_meta.append({"id": gid, "name": "flashdecoder", "file_offset": off, "size": align(fw.tell() - off, 1024)})
                group_id += 1

            # condition_embedder group
            gb = GroupBuilder(fw, group_id, "condition_embedder")
            for k in cond_keys:
                t = sf.get_tensor(k)
                if k.endswith(".weight") and t.ndim == 2:
                    add_linear_weight(gb, k, t)
                elif k.endswith(".bias") and t.ndim == 1:
                    base = k[:-5] + ".weight"
                    n = sf.get_slice(base).get_shape()[0] if base in all_keys else t.numel()
                    add_bias(gb, k, t, npad(n))
                else:
                    add_vector_bf16(gb, k, t)
            manifest.extend(gb.tensors)
            gid, off = gb.finish()
            groups_meta.append({"id": gid, "name": "condition_embedder", "file_offset": off, "size": align(fw.tell() - off, 1024)})
            group_id += 1

            # misc group: patch_embedding, sr_proj, proj_out, scale_shift_table
            gb = GroupBuilder(fw, group_id, "misc")
            for k in misc_keys:
                t = sf.get_tensor(k)
                if k == "patch_embedding.weight":
                    # [3072,48,1,2,2] -> B_T [192,3072], K order ci*4 + kh*2 + kw
                    n, kdim = t.shape[0], int(np.prod(t.shape[1:]))
                    wp = t.detach().to(torch.bfloat16).reshape(n, kdim).transpose(0, 1).contiguous()
                    arr = torch_to_u16(wp)
                    gb.add_bytes(k, arr, "bf16", kdim, n)
                elif k.endswith(".weight") and t.ndim == 2:
                    add_linear_weight(gb, k, t)
                elif k.endswith(".bias") and t.ndim == 1:
                    base = k[:-5] + ".weight"
                    if base in misc_keys:
                        n = sf.get_slice(base).get_shape()[0]
                    else:
                        n = t.numel()
                    add_bias(gb, k, t, npad(n))
                else:
                    arr = torch_to_u16(t)
                    if t.ndim == 3:
                        arr = arr.reshape(t.shape[1], t.shape[2])
                        gb.add_bytes(k, arr, "bf16", t.shape[1], t.shape[2])
                    else:
                        gb.add_bytes(k, arr, "bf16", 1, arr.size)
            manifest.extend(gb.tensors)
            gid, off = gb.finish()
            groups_meta.append({"id": gid, "name": "misc", "file_offset": off, "size": align(fw.tell() - off, 1024)})
            group_id += 1

    # write manifest
    with open(out / args.manifest_name, "w", encoding="utf-8") as f:
        f.write(f"GROUPS {len(groups_meta)}\n")
        for g in groups_meta:
            f.write(f"G {g['id']} {g['name']} {g['file_offset']} {g['size']}\n")
        f.write(f"TENSORS {len(manifest)}\n")
        for t in manifest:
            f.write(f"T {t['name']} {t['group']} {t['offset']} {t['numel']} {t['dtype']} {t['rows']} {t['cols']}\n")
        f.write(f"QMODE {qmode}\n")
        f.write(f"QGROUP {args.quant_group}\n")

    if args.skip_assets:
        print("wrote", out, "weights", (out / args.weights_name).stat().st_size)
        return

    # ------------------------------ assets ---------------------------------
    assets = []  # (name, rel_offset, nbytes, dtype, rows, cols, extra)

    with open(out / "assets.bin", "wb") as fa:
        def add_asset(name, data: bytes, dtype="u8", rows=1, cols=1, extra=""):
            cur = fa.tell()
            pad = align(cur) - cur
            if pad:
                fa.write(b"\0" * pad)
            off = fa.tell()
            fa.write(data)
            assets.append({"name": name, "offset": off, "nbytes": len(data), "dtype": dtype,
                           "rows": rows, "cols": cols, "extra": extra})

        # prompt
        with safe_open(str(ROOT / "checkpoints" / "prompt.safetensors"), "pt") as sf:
            positive = sf.get_tensor("positive")
            arr = torch_to_u16(positive)
            add_asset("prompt", arr.tobytes(), "bf16", 512, 4096)

        # noise blocks (NHWC float32)
        for step in range(6):
            n = np.load(ROOT / "benchmarks" / "reference" / "B1" / "noise" / f"noise_{step:02d}.npy")
            # NCDHW [1,48,T,60,80] -> [T,60,80,48]
            nhwc = np.ascontiguousarray(n[0].transpose(1, 2, 3, 0).astype(np.float32))
            T = nhwc.shape[0]
            add_asset(f"noise_{step:02d}", nhwc.tobytes(), "f32", T, 60 * 80 * 48,
                      f"T={T}")

        # RoPE tables
        from recavsr_infer.runtime.rope import RollingRoPE
        from recavsr_infer.models.flashdecoder.flashdecoder_wan22 import _RotaryEmbedding3D
        rope = RollingRoPE(128, 30, 40, device=torch.device("cpu"))
        spac_cos = rope.spatial_cos.reshape(1200, 128).float().contiguous().numpy()
        spac_sin = rope.spatial_sin.reshape(1200, 128).float().contiguous().numpy()
        temp_cos = rope.temporal_cos.float().contiguous().numpy()  # [22,22]
        temp_sin = rope.temporal_sin.float().contiguous().numpy()
        add_asset("dit_spatial_cos", spac_cos.tobytes(), "f32", 1200, 128)
        add_asset("dit_spatial_sin", spac_sin.tobytes(), "f32", 1200, 128)
        add_asset("dit_temporal_cos", temp_cos.tobytes(), "f32", 22, 22)
        add_asset("dit_temporal_sin", temp_sin.tobytes(), "f32", 22, 22)

        fr = _RotaryEmbedding3D()
        t = torch.arange(8).repeat_interleave(60 * 80)
        y = torch.arange(60).repeat_interleave(80).repeat(8)
        x = torch.arange(80).repeat(60).repeat(8)
        fcos, fsin = fr.frequencies(t, y, x, dtype=torch.float32)
        fcos = fcos.reshape(8, 4800, 64).contiguous().numpy()
        fsin = fsin.reshape(8, 4800, 64).contiguous().numpy()
        add_asset("flash_rope_cos", fcos.tobytes(), "f32", 8 * 4800, 64)
        add_asset("flash_rope_sin", fsin.tobytes(), "f32", 8 * 4800, 64)

        # vae mean/std -> BF16
        vcfg = json.loads((ROOT / "checkpoints" / "vae_config.json").read_text())
        mean_bf = torch_to_u16(torch.tensor(vcfg["latents_mean"], dtype=torch.float32))
        std_bf = torch_to_u16(torch.tensor(vcfg["latents_std"], dtype=torch.float32))
        add_asset("vae_mean_bf16", mean_bf.tobytes(), "bf16", 1, len(mean_bf))
        add_asset("vae_std_bf16", std_bf.tobytes(), "bf16", 1, len(std_bf))

        # enlarged uint8 RGB frames [61,960,1280,3] (cv2 INTER_LINEAR as prepare_block)
        import cv2
        from recavsr_infer.video import read_video
        frames, _rate = read_video(ROOT / "assets" / "bench" / "demo_2.mp4", limit=61)
        enlarged = np.stack([
            cv2.resize(f, (1280, 960), interpolation=cv2.INTER_LINEAR) for f in frames
        ]).astype(np.uint8)
        add_asset("frames_u8", enlarged.tobytes(), "u8", 61, 960 * 1280 * 3)
        print("frames_u8 sha256", __import__("hashlib").sha256(enlarged.tobytes()).hexdigest())

    with open(out / "assets_manifest.txt", "w", encoding="utf-8") as f:
        for a in assets:
            f.write(f"A {a['name']} {a['offset']} {a['nbytes']} {a['dtype']} {a['rows']} {a['cols']} {a['extra']}\n")

    print("wrote", out)
    print("groups", len(groups_meta), "tensors", len(manifest), "assets", len(assets))
    print("weights bytes", (out / args.weights_name).stat().st_size)
    print("assets bytes", (out / "assets.bin").stat().st_size)


if __name__ == "__main__":
    main()
