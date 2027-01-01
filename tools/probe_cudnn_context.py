"""Test whether the reference patch embedding depends on the CUDA memory state.

    python tools/probe_cudnn_context.py --pack <pack> --checkpoint-dir <ckpt> \
        --case B1

The same convolution is evaluated twice in one process: once in a fresh CUDA
context and once after the reference model has been loaded, i.e. with roughly
ten gigabytes less free device memory.  cuDNN chooses its algorithm from the
available workspace, so a difference shows that the frozen reference value
depends on the memory state and cannot be reproduced by an independent
implementation.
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


def conv3d(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> np.ndarray:
    out = F.conv3d(x, weight, bias, stride=(1, 2, 2))
    return out.flatten(2).transpose(1, 2).reshape(-1, 3072).float().cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--case", default="B1")
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))
    from common import CASES

    spec = CASES[args.case]
    device = torch.device("cuda:0")

    raw = args.pack.read_bytes()
    _, entries = read_pack(args.pack)

    def tensor(name: str) -> np.ndarray:
        dtype, dims, offset, n = entries[name]
        if dtype == 1:
            bits = np.frombuffer(raw, dtype=np.uint16, count=n, offset=offset)
            return (bits.astype(np.uint32) << 16).view(np.float32).reshape(dims)
        return np.frombuffer(raw, dtype=np.float32, count=n, offset=offset).reshape(dims)

    noise = tensor("noise0")
    weight = torch.from_numpy(tensor("dit.patch_emb.weight_gemm")).to(
        device=device, dtype=torch.bfloat16)
    bias = torch.from_numpy(tensor("dit.patch_emb.bias")).to(
        device=device, dtype=torch.bfloat16)
    x = torch.from_numpy(noise).unsqueeze(0).to(device=device, dtype=torch.bfloat16)
    conv_weight = weight.reshape(3072, 48, 1, 2, 2)

    def free_mb() -> float:
        return torch.cuda.mem_get_info()[0] / 2**20

    print(f"free before: {free_mb():.0f} MiB")
    with torch.inference_mode():
        fresh = conv3d(x, conv_weight, bias)

    frames, _ = read_video(spec["input"], limit=spec["frames"])
    height, width = scaled_size(*frames.shape[1:3], 4.0)
    model = load_model(args.checkpoint_dir, device=device)
    print(f"free after loading the model: {free_mb():.0f} MiB")
    with torch.inference_mode():
        loaded = conv3d(x, conv_weight, bias)
        via_model = model.patch_embedding(x).flatten(2).transpose(1, 2)
        via_model = via_model.reshape(-1, 3072).float().cpu().numpy()

    def report(label: str, a: np.ndarray, b: np.ndarray) -> None:
        n = min(len(a), len(b))
        diff = np.abs(a[:n] - b[:n])
        print(f"{label:44s} max={diff.max():.6e} mean={diff.mean():.6e} "
              f"exact={100 * (1 - np.count_nonzero(diff) / diff.size):.2f}%")

    report("fresh context vs model loaded", fresh, loaded)
    report("fresh context vs model.patch_embedding", fresh, via_model)
    report("model loaded vs model.patch_embedding", loaded, via_model)


if __name__ == "__main__":
    main()
