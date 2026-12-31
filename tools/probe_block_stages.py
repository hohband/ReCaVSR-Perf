"""Recompute the DiT block stages with torch from the packed weights.

    python tools/probe_block_stages.py --pack <pack> --native <hidden dir> --reference <hidden dir>

Stage 1 (self attention residual):
    mid = hidden_in + (attn1_out.weight @ attention + attn1_out.bias) * gate
Stage 2 (cross attention residual):
    xattn = mid + cross_out(cross_attention(rmsnorm(cross_q(norm2(mid)))))

Both stages are compared against the native dumps.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from read_pack import read_pack  # noqa: E402


def bf16(path: Path) -> np.ndarray:
    bits = np.fromfile(path, dtype=np.uint16).astype(np.uint32) << 16
    return bits.view(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()

    raw = args.pack.read_bytes()
    _, entries = read_pack(args.pack)

    def tensor(name: str) -> torch.Tensor:
        dtype, dims, offset, n = entries[name]
        if dtype == 1:
            bits = np.frombuffer(raw, dtype=np.uint16, count=n, offset=offset)
            arr = (bits.astype(np.uint32) << 16).view(np.float32).reshape(dims)
        else:
            arr = np.frombuffer(raw, dtype=np.float32, count=n, offset=offset).reshape(dims)
        return torch.from_numpy(np.ascontiguousarray(arr))

    hidden_in = torch.from_numpy(bf16(args.reference / "hidden_in_step0.bin").reshape(-1, 3072))
    attn = torch.from_numpy(bf16(args.reference / "ref_attn1_out_step0.bin").reshape(-1, 3072))
    mod = tensor("L0.modulation").reshape(6, -1)
    gate = mod[2]
    w1 = tensor("L0.attn1_out.weight")
    b1 = tensor("L0.attn1_out.bias")
    mid = hidden_in + (attn @ w1.T + b1) * gate
    mid_bf16 = mid.to(torch.bfloat16).float().numpy()

    native_mid = bf16(args.native / "dit_blk0_mid.bin").reshape(-1, 3072)
    d = np.abs(native_mid - mid_bf16)
    print(f"stage1 (self attention residual): max_abs={d.max():.4e} mean_abs={d.mean():.4e} "
          f"ref_absmax={np.abs(mid_bf16).max():.4f} exact={100 * (1 - np.count_nonzero(d) / d.size):.3f}%")

    # Stage 2: cross attention.
    eps = float(tensor("dit.eps").reshape(-1)[0])
    n2w = tensor("L0.norm2.weight").reshape(-1)
    n2b = tensor("L0.norm2.bias").reshape(-1)
    cq_w = tensor("L0.cross_q.weight")
    cq_b = tensor("L0.cross_q.bias")
    cn_w = tensor("L0.cross_norm_q.weight").reshape(-1)
    co_w = tensor("L0.cross_out.weight")
    co_b = tensor("L0.cross_out.bias")
    ck = tensor("L0.cross_k").reshape(512, 24, 128)
    cv = tensor("L0.cross_v").reshape(512, 24, 128)

    x = mid.to(torch.float32)
    mean = x.mean(dim=1, keepdim=True)
    var = (x * x).mean(dim=1, keepdim=True) - mean * mean
    normed = (x - mean) / torch.sqrt(var + eps) * n2w + n2b
    q = (normed.to(torch.bfloat16) @ cq_w.T + cq_b).to(torch.bfloat16).reshape(-1, 24, 128)
    ssq = (q.float() ** 2).mean(dim=2, keepdim=True)
    q = (q.float() / torch.sqrt(ssq + eps) * cn_w).to(torch.bfloat16)
    scores = torch.einsum("thd,khd->thk", q.float(), ck.float()) * (128 ** -0.5)
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("thk,khd->thd", probs, cv.float()).reshape(-1, 3072)
    xattn = (mid + (out.to(torch.bfloat16) @ co_w.T + co_b).to(torch.bfloat16).float()).numpy()
    native_x = bf16(args.native / "dit_xattn0.bin").reshape(-1, 3072) if (args.native / "dit_xattn0.bin").exists() else None
    if native_x is not None:
        d = np.abs(native_x - xattn)
        print(f"stage2 (cross attention residual): max_abs={d.max():.4e} mean_abs={d.mean():.4e} "
              f"ref_absmax={np.abs(xattn).max():.4f} exact={100 * (1 - np.count_nonzero(d) / d.size):.3f}%")


if __name__ == "__main__":
    main()
