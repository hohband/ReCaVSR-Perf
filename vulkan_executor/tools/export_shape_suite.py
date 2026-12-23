"""Export the 12 representative B1 GEMM weight matrices for run_shape_suite_remote.py."""
from pathlib import Path
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "native_cuda/pack"
OUT = ROOT / "vulkan_executor/pack/shape_b"
OUT.mkdir(parents=True, exist_ok=True)
info = json.loads((PACK / "pack_info.json").read_text())
ent = {e["name"]: e for e in info["entries"]}
mm = np.memmap(PACK / "dit_bf16.pack", dtype=np.uint8, mode="r")

specs = [
    ("dit_qkv_p", 7200, 9216, 3072, "b0.qkv.w"), ("dit_qkv_b", 2400, 9216, 3072, "b0.qkv.w"),
    ("dit_ff1_p", 7200, 14336, 3072, "b0.ff1.w"), ("dit_ff1_b", 2400, 14336, 3072, "b0.ff1.w"),
    ("dit_ff2_p", 7200, 3072, 14336, "b0.ff2.w"), ("dit_ff2_b", 2400, 3072, 14336, "b0.ff2.w"),
    ("dit_xout_b", 2400, 3072, 3072, "b0.crossout.w"), ("dit_xout_p", 7200, 3072, 3072, "b0.crossout.w"),
    ("fd_gu_backbone", 4800, 4096, 512, "fdb.0.gu.w"), ("fd_down_backbone", 4800, 512, 2048, "fdb.0.down.w"),
    ("fd_qkv_backbone", 4800, 768, 512, "fdb.0.qkv.w"), ("fd_gu_refine", 19200, 4096, 512, "fdr.0.gu.w"),
]
meta = []
for tag, M, N, K, key in specs:
    e = ent[key]
    u = np.frombuffer(mm[e["offset"]:e["offset"] + e["bytes"]], dtype=np.uint16).reshape(e["shape"]).copy()
    t = torch.from_numpy(u).view(torch.bfloat16).half().t().contiguous()
    fn = f"{tag}_b_fp16.bin"
    (OUT / fn).write_bytes(t.numpy().tobytes())
    meta.append({"tag": tag, "M": M, "N": N, "K": K, "weight_file": fn, "weight_bytes": t.numel() * 2})
(OUT / "shapes.json").write_text(json.dumps(meta, indent=2))
print("wrote", len(meta), "matrices to", OUT)
