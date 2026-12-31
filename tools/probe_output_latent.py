"""Recompute the DiT output latent from the reference hidden state.

    python tools/probe_output_latent.py --pack <pack> --reference <hidden dir> --native <latent dir>

The reference block output is projected with norm_out -> scale/shift -> proj_out
and subtracted from the noise.  This script rebuilds that chain with torch and
compares it against the native latent dump.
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
    parser.add_argument("--native", type=Path, required=True)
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
    hidden = torch.from_numpy(bf16(args.reference / "hidden_out_29_step0.bin").reshape(-1, 3072))
    ss = tensor("dit.out_scale_shift").reshape(2, -1).float()
    w = tensor("dit.proj_out.weight").float()
    b = tensor("dit.proj_out.bias").float()

    x = hidden.float()
    mean = x.mean(dim=1, keepdim=True)
    var = (x * x).mean(dim=1, keepdim=True) - mean * mean
    norm = (x - mean) / torch.sqrt(var + eps)
    modulated = norm * (1.0 + ss[1]) + ss[0]
    proj = (modulated @ w.T + b).to(torch.bfloat16).float().numpy()

    native = np.fromfile(args.native / "latent_00.raw", dtype=np.float32).reshape(-1, 48, 6, 60, 80)
    print("native latent[0] absmax", np.abs(native).max())

    # Rebuild the prediction with the reference unpatchify and compare with the
    # native latent through the noise term.
    frames, h, w_dim = 6, 60, 80
    pred = np.zeros((48, frames, h, w_dim), dtype=np.float32)
    for f in range(frames):
        for y in range(h):
            for x in range(w_dim):
                tok = f * 1200 + (y // 2) * 40 + (x // 2)
                col = (y % 2) * 2 + (x % 2)
                pred[:, f, y, x] = proj[tok, col::4]
    print("proj absmax", np.abs(proj).max())

    # The noise term cancels: native = noise - pred, so the difference of the
    # two latents equals the difference of the predictions.
    pred_ref = pred.reshape(-1)
    # Recover the native prediction from the latent using the frozen noise.
    noise_path = Path(r"E:\ReCaVSR_minimax_01\reference\B1\noise\noise_00.npy")
    nz = np.load(noise_path).reshape(-1)
    native_flat = native.reshape(-1)
    native_pred = nz - native_flat
    d = np.abs(native_pred - pred_ref)
    print(f"prediction diff: max_abs={d.max():.6e} mean_abs={d.mean():.6e} "
          f"ref_absmax={np.abs(pred_ref).max():.4f}")


if __name__ == "__main__":
    main()
