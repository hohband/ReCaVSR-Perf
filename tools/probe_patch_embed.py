"""Diagnose the DiT patch-embedding layout with numpy only.

The reference patch embedding is ``nn.Conv3d(C, hidden, kernel_size=(1, 2, 2),
stride=(1, 2, 2))`` applied to a ``[B, C, T, H, W]`` tensor.  This script
rebuilds that convolution as an explicit GEMM over an im2col matrix and tries
both plausible memory orders of the source tensor (channel-major ``[C][T]``
versus time-major ``[T][C]``) against the frozen reference dump and the native
executor dump.  Whichever hypothesis reproduces the reference identifies the
correct order; whichever reproduces the native dump identifies what the CUDA
kernel actually did.

    python tools/probe_patch_embed.py --pack <pack> --native <dir> --reference <dir>
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

DTYPE_FP32 = 0
DTYPE_BF16 = 1
DTYPE_FP16 = 2


def read_pack(path: Path):
    raw = path.read_bytes()
    magic, version, count = struct.unpack_from("<8sII", raw, 0)
    assert magic == b"RCVSPK01", magic
    index_offset, data_offset = struct.unpack_from("<qq", raw, 16)
    entries = {}
    for i in range(count):
        entry = index_offset + i * 160
        name = raw[entry : entry + 96].split(b"\x00")[0].decode()
        dtype, ndim = struct.unpack_from("<II", raw, entry + 96)
        dims = struct.unpack_from("<5q", raw, entry + 104)
        offset, count_elems = struct.unpack_from("<qq", raw, entry + 144)
        entries[name] = (dtype, dims[:ndim], data_offset + offset, count_elems)
    return raw, entries


def tensor(raw: bytes, entry, as_float=True):
    dtype, dims, offset, n = entry
    if dtype == DTYPE_FP32:
        arr = np.frombuffer(raw, dtype=np.float32, count=n, offset=offset)
    elif dtype == DTYPE_BF16:
        bits = np.frombuffer(raw, dtype=np.uint16, count=n, offset=offset)
        arr = (bits.astype(np.uint32) << 16).view(np.float32)
    elif dtype == DTYPE_FP16:
        arr = np.frombuffer(raw, dtype=np.float16, count=n, offset=offset).astype(np.float32)
    else:
        raise ValueError(f"unsupported dtype {dtype}")
    if not as_float:
        return arr
    return arr.reshape(dims)


def bf16(x: np.ndarray) -> np.ndarray:
    return (x.astype(np.float32).view(np.uint32) + 0x7FFF + ((x.astype(np.float32).view(np.uint32) >> 16) & 1)) >> 16


def to_bf16_float(x: np.ndarray) -> np.ndarray:
    """Round a float32 array to bfloat16 precision, returned as float32."""
    bits = x.astype(np.float32).view(np.uint32)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return (rounded << 16).view(np.float32)


def build_im2col(flat: np.ndarray, ch: int, frames: int, lh: int, lw: int,
                 token_h: int, token_w: int, order: str) -> np.ndarray:
    """Im2col matrix [tokens, ch*4] with k = c*4 + kh*2 + kw.

    ``order='cmajor'`` treats ``flat`` as [C][T][H][W] (the reference layout),
    ``order='tmajor'`` treats it as [T][C][H][W].
    """
    tokens = frames * token_h * token_w
    out = np.empty((tokens, ch * 4), dtype=np.float32)
    for t in range(frames):
        for ty in range(token_h):
            for tx in range(token_w):
                tok = t * token_h * token_w + ty * token_w + tx
                for c in range(ch):
                    if order == "cmajor":
                        base = (c * frames + t) * lh * lw
                    else:
                        base = (t * ch + c) * lh * lw
                    for kh in range(2):
                        row = base + (2 * ty + kh) * lw
                        for kw in range(2):
                            col = row + 2 * tx + kw
                            out[tok, c * 4 + kh * 2 + kw] = flat[col]
    return out


def report(tag: str, got: np.ndarray, ref: np.ndarray) -> None:
    diff = np.abs(got - ref)
    scale = max(float(np.abs(ref).max()), 1e-9)
    print(
        f"{tag:28s} max_abs={diff.max():.6e} mean_abs={diff.mean():.6e} "
        f"ref_max={scale:.4f} mismatch={int(np.count_nonzero(diff))}/{diff.size}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()

    raw, entries = read_pack(args.pack)
    noise = tensor(raw, entries["noise0"]).reshape(-1)  # [C][T][H][W] flat
    weight = tensor(raw, entries["dit.patch_emb.weight_gemm"])  # [hidden, ch*4]
    bias = tensor(raw, entries["dit.patch_emb.bias"]).reshape(-1)

    ch, frames, lh, lw = 48, 6, 60, 80
    token_h, token_w = lh // 2, lw // 2
    print(f"weight {weight.shape} bias {bias.shape} noise elems {noise.size}")

    ref = (np.fromfile(args.reference / "patch_hidden_step0.bin", dtype=np.uint16)
           .astype(np.uint32) << 16).view(np.float32).reshape(-1, weight.shape[0])
    nat = (np.fromfile(args.native / "patch_hidden_step0.bin", dtype=np.uint16)
           .astype(np.uint32) << 16).view(np.float32).reshape(-1, weight.shape[0])
    print(f"ref {ref.shape} nat {nat.shape}")

    for order in ("cmajor", "tmajor"):
        a = build_im2col(noise, ch, frames, lh, lw, token_h, token_w, order)
        out = to_bf16_float(a @ weight.T + bias)
        report(f"[{order}] vs reference", out, ref)
        report(f"[{order}] vs native", out, nat)


if __name__ == "__main__":
    main()
