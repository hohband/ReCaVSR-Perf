"""Check whether the reference patch embedding is reproducible.

    python tools/probe_conv_repro.py --pack <pack> --checkpoint-dir <ckpt> \
        --case B1 --native <hidden dir>

The model's own ``patch_embedding`` call is compared against a plain
``F.conv3d`` with the same tensors in the same process, and both are compared
against the frozen reference dump and the native executor.  A difference
between the two convolutions means cuDNN picks a different algorithm for the
same mathematical operation, so the reference value cannot be reproduced by
any GEMM-based implementation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from recavsr_infer.video import read_video, scaled_size
from recavsr_infer.weights import load_model

sys.path.insert(0, str(ROOT / "tools"))
from read_pack import read_pack  # noqa: E402


def bf16_to_float(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--case", default="B1")
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))
    from common import CASES

    spec = CASES[args.case]
    device = torch.device("cuda:0")
    frames, _ = read_video(spec["input"], limit=spec["frames"])
    height, width = scaled_size(*frames.shape[1:3], 4.0)

    model = load_model(args.checkpoint_dir, device=device)
    conv = model.patch_embedding
    print(f"patch_embedding weight dtype={conv.weight.dtype}")

    raw = args.pack.read_bytes()
    _, entries = read_pack(args.pack)
    _, dims, offset, n = entries["noise0"]
    noise = np.frombuffer(raw, dtype=np.float32, count=n, offset=offset).reshape(dims)
    x = torch.from_numpy(noise).unsqueeze(0).to(device=device, dtype=torch.bfloat16)

    with torch.inference_mode():
        via_model = conv(x).flatten(2).transpose(1, 2).reshape(-1, 3072).float().cpu().numpy()
        via_fn = F.conv3d(x, conv.weight, conv.bias, stride=(1, 2, 2))
        via_fn = via_fn.flatten(2).transpose(1, 2).reshape(-1, 3072).float().cpu().numpy()
        # A second call with a differently aligned buffer.
        padded = torch.empty(x.numel() + 16, dtype=x.dtype, device=x.device)
        padded[16:] = x.reshape(-1)
        x2 = padded[16:].reshape(x.shape)
        via_model2 = conv(x2).flatten(2).transpose(1, 2).reshape(-1, 3072).float().cpu().numpy()

    native = bf16_to_float(
        np.fromfile(args.native / "patch_hidden_step0.bin", dtype=np.uint16)
    ).reshape(-1, 3072)
    reference = bf16_to_float(
        np.fromfile(args.reference / "patch_hidden_step0.bin", dtype=np.uint16)
    ).reshape(-1, 3072)

    def report(label: str, a: np.ndarray, b: np.ndarray) -> None:
        n = min(len(a), len(b))
        diff = np.abs(a[:n] - b[:n])
        print(f"{label:32s} max={diff.max():.6e} mean={diff.mean():.6e} "
              f"exact={100 * (1 - np.count_nonzero(diff) / diff.size):.2f}%")

    report("model call vs F.conv3d", via_model, via_fn)
    report("model call (aligned) vs model call", via_model2, via_model)
    report("model call vs reference dump", via_model, reference)
    report("F.conv3d vs reference dump", via_fn, reference)
    report("model call vs native", via_model, native)
    report("F.conv3d vs native", via_fn, native)


if __name__ == "__main__":
    main()
