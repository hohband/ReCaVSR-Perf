"""Deterministically export FP16 [K,N] weights for Vulkan GEMM/streaming tests.

Default exports 8 unique real DiT layer weight sets (2.156 GiB) mapped round-robin to 30 logical
layers by vk_gemm_bench.exe. Original checkpoints and the BF16 CUDA pack are read-only.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "native_cuda/pack"
SLOTS = [("qkv.w", 9216, 3072), ("selfout.w", 3072, 3072), ("cq.w", 3072, 3072),
         ("crossout.w", 3072, 3072), ("ff1.w", 14336, 3072), ("ff2.w", 3072, 14336)]


def align(x: int, a: int = 256) -> int:
    return (x + a - 1) // a * a


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-layers", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "vulkan_executor/pack")
    args = ap.parse_args()
    nsrc = args.source_layers
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.set_num_threads(8)
    info = json.loads((PACK / "pack_info.json").read_text())
    ent = {e["name"]: e for e in info["entries"]}
    mm = np.memmap(PACK / "dit_bf16.pack", dtype=np.uint8, mode="r")

    def get_w(name: str) -> torch.Tensor:
        e = ent[name]
        u = np.frombuffer(mm[e["offset"]:e["offset"] + e["bytes"]], dtype=np.uint16).reshape(e["shape"]).copy()
        return torch.from_numpy(u).view(torch.bfloat16)

    fname = "dit_linear_fp16_bt.bin" if nsrc == 30 else f"dit_linear_fp16_bt_{nsrc}src.bin"
    mname = "vk_weights_manifest.txt" if nsrc == 30 else f"vk_weights_manifest_{nsrc}src.txt"
    path = out / fname
    lines = [f"VKDIT1 {nsrc}"]
    layers_json = []
    cur = 0
    with open(path, "wb") as f:
        for li in range(nsrc):
            layer_off = cur
            rel = 0
            buf = bytearray()
            ops = []
            for slot, (suffix, N, K) in enumerate(SLOTS):
                key = f"b{li}.{suffix}"
                w = get_w(key)
                assert list(w.shape) == [N, K]
                raw = w.half().t().contiguous().numpy().tobytes()
                rel = align(rel)
                while len(buf) < rel:
                    buf.extend(b"\0" * min(65536, rel - len(buf)))
                buf.extend(raw)
                ops.append({"slot": slot, "name": key, "N": N, "K": K, "rel_offset": rel, "bytes": len(raw)})
                rel = align(rel + len(raw))
            layer_bytes = align(rel)
            while len(buf) < layer_bytes:
                buf.extend(b"\0" * min(65536, layer_bytes - len(buf)))
            f.write(buf)
            lines.append(f"L {li} {layer_off} {layer_bytes}")
            for o in ops:
                lines.append(f"O {li} {o['slot']} {o['N']} {o['K']} {o['rel_offset']} {o['bytes']}")
            layers_json.append({"layer": li, "file_offset": layer_off, "bytes": layer_bytes, "ops": ops})
            cur += layer_bytes
            print(f"layer {li+1}/{nsrc} ({cur/2**20:.1f} MiB)", flush=True)
    (out / mname).write_text("\n".join(lines) + "\n", encoding="utf-8")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    (out / (mname.replace(".txt", ".json"))).write_text(json.dumps({"file": fname, "bytes": path.stat().st_size, "sha256": h.hexdigest(), "layers": layers_json, "export_seconds": time.time() - t0}, indent=2))

    # Fixed standalone QKV test vectors.
    g = torch.Generator().manual_seed(123)
    A = (torch.randn((7200, 3072), generator=g, dtype=torch.float32) * 0.2).to(torch.float16)
    B = get_w("b0.qkv.w").half().t().contiguous()
    (out / "single_a_fp16.bin").write_bytes(A.numpy().tobytes())
    (out / "single_b_fp16.bin").write_bytes(B.numpy().tobytes())
    print("sha256", h.hexdigest(), "elapsed", time.time() - t0)


if __name__ == "__main__":
    main()
