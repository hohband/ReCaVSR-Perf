"""Find which reference hidden state the frozen latent was projected from.

    python tools/probe_which_hidden.py --pack <pack> --reference <hidden dir>

The frozen reference latent satisfies ``latent = noise - proj_out(modulated)``.
This script projects every dumped hidden state and reports which one
reproduces the frozen latent.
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

    eps = float(tensor("dit.eps").reshape(-1)[0])
    ss = tensor("dit.out_scale_shift").reshape(2, -1).float()
    w = tensor("dit.proj_out.weight").float()
    b = tensor("dit.proj_out.bias").float()

    noise = np.load(Path(r"E:\ReCaVSR_minimax_01\reference\B1\noise\noise_00.npy")).reshape(-1)
    latent = np.load(Path(r"E:\ReCaVSR_minimax_01\reference\B1\latents\latent_00.npy")).reshape(-1)
    target = (noise - latent).astype(np.float32)

    y, x = np.meshgrid(np.arange(60), np.arange(80), indexing="ij")
    tok_in_frame = (y // 2) * 40 + (x // 2)
    col = (y % 2) * 2 + (x % 2)

    for layer in range(30):
        path = args.reference / f"hidden_out_{layer:02d}_step0.bin"
        if not path.exists():
            continue
        hidden = torch.from_numpy(bf16(path).reshape(-1, 3072)).float()
        mean = hidden.mean(dim=1, keepdim=True)
        var = (hidden * hidden).mean(dim=1, keepdim=True) - mean * mean
        norm = (hidden - mean) / torch.sqrt(var + eps)
        for name, proj in (
            ("scale=row1,shift=row0", norm * (1.0 + ss[1]) + ss[0]),
            ("scale=row0,shift=row1", norm * (1.0 + ss[0]) + ss[1]),
        ):
            p = (proj @ w.T + b).to(torch.bfloat16).float().numpy()
            pred = np.empty((48, 6, 60, 80), dtype=np.float32)
            for f in range(6):
                base = f * 1200
                for c in range(48):
                    pred[c, f] = p[base + tok_in_frame, col + 4 * c]
            d = np.abs(pred.reshape(-1) - target)
            if d.mean() < 0.5:
                print(f"layer {layer:02d} {name}: max {d.max():.4e} mean {d.mean():.4e}")


if __name__ == "__main__":
    main()
