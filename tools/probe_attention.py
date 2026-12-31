"""Recompute one query token of the DiT self attention with numpy.

The native executor dumps the rotated queries and the attention output of
block 0.  This script recomputes a single (token, head) attention row from
those tensors and reports the difference, which localises window, mask,
softmax or value errors inside the attention kernel.

    python tools/probe_attention.py --pack <pack> --native <hidden dir>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from read_pack import read_pack  # noqa: E402

HEADS = 24
DIM = 128
TOKEN_H, TOKEN_W = 30, 40
TOKENS_PER_LATENT = TOKEN_H * TOKEN_W
WINDOW_H, WINDOW_W = 22, 40
FRAMES = 6


def bf16(path: Path) -> np.ndarray:
    bits = np.fromfile(path, dtype=np.uint16).astype(np.uint32) << 16
    return bits.view(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--token", type=int, default=0)
    parser.add_argument("--head", type=int, default=0)
    args = parser.parse_args()

    raw = args.pack.read_bytes()
    _, entries = read_pack(args.pack)

    def tensor(name: str) -> np.ndarray:
        dtype, dims, offset, n = entries[name]
        if dtype == 1:
            bits = np.frombuffer(raw, dtype=np.uint16, count=n, offset=offset)
            return (bits.astype(np.uint32) << 16).view(np.float32).reshape(dims)
        return np.frombuffer(raw, dtype=np.float32, count=n, offset=offset).reshape(dims)

    tcos = tensor("rope.temporal_cos").astype(np.float64)
    tsin = tensor("rope.temporal_sin").astype(np.float64)
    rope_pairs = tcos.shape[1]

    q = bf16(args.native / "dit_q0.bin").reshape(-1, HEADS, DIM).astype(np.float64)
    k = bf16(args.native / "dit_k0.bin").reshape(-1, HEADS, DIM).astype(np.float64)
    qkv = bf16(args.native / "dit_qkv0.bin").reshape(-1, 3 * HEADS * DIM).astype(np.float64)
    v = qkv[:, 2 * HEADS * DIM:].reshape(-1, HEADS, DIM)
    attn = bf16(args.native / "dit_attn0.bin").reshape(-1, HEADS, DIM).astype(np.float64)

    tok, head = args.token, args.head
    frame = tok // TOKENS_PER_LATENT
    rem = tok % TOKENS_PER_LATENT
    qy, qx = rem // TOKEN_W, rem % TOKEN_W

    def temporal(vec: np.ndarray, pos: int) -> np.ndarray:
        out = vec.copy()
        for p in range(rope_pairs):
            c, s = tcos[pos, p], tsin[pos, p]
            e, o = out[2 * p], out[2 * p + 1]
            out[2 * p] = e * c - o * s
            out[2 * p + 1] = e * s + o * c
        return out

    qv = temporal(q[tok, head], frame)

    top = min(max(qy - WINDOW_H // 2, 0), TOKEN_H - WINDOW_H)
    left = min(max(qx - WINDOW_W // 2, 0), TOKEN_W - WINDOW_W)
    scores = []
    keys = []
    for f in range(FRAMES):
        for y in range(top, top + WINDOW_H):
            for x in range(left, left + WINDOW_W):
                ktok = f * TOKENS_PER_LATENT + y * TOKEN_W + x
                kv = temporal(k[ktok, head], f)
                scores.append(np.dot(qv, kv) * (DIM ** -0.5 * 1.4426950408889634))
                keys.append(ktok)
    scores = np.asarray(scores)
    keys = np.asarray(keys)
    order = np.argsort(-scores)
    print(f"  score max={scores.max():.4f} min={scores.min():.4f} mean={scores.mean():.4f} "
          f"first_key_score={scores[0]:.4f}")
    print("  top 5 keys: " + ", ".join(
        f"tok={keys[i]} s={scores[i]:.3f}" for i in order[:5]))
    probs = np.exp2(scores - scores.max())
    denominator = probs.sum()
    probs = probs / denominator
    out = np.zeros(DIM)
    for p, ktok in zip(probs, keys):
        out += p * v[ktok, head]

    got = attn[tok, head]
    diff = np.abs(out - got)
    print(f"token {tok} (frame {frame}, y {qy}, x {qx}) head {head}: keys={len(scores)}")
    print(f"  denominator(sum prob) = {denominator:.4f}")
    print(f"  max_abs={diff.max():.6e} mean_abs={diff.mean():.6e} "
          f"ref_absmax={np.abs(out).max():.6f} got_absmax={np.abs(got).max():.6f}")
    ratio = got / np.where(np.abs(out) > 1e-6, out, np.nan)
    print(f"  ratio got/ref: mean={np.nanmean(ratio):.5f} std={np.nanstd(ratio):.5f}")
    print(f"  out[:6]={out[:6]}")
    print(f"  got[:6]={got[:6]}")
    print(f"  corr={np.corrcoef(out, got)[0, 1]:.6f}")

    ref_path = args.native.parent / "ref" / "ref_attn1_out_step0.bin"
    if ref_path.exists():
        ref = bf16(ref_path).reshape(-1, HEADS, DIM).astype(np.float64)
        r = ref[tok, head]
        d2 = np.abs(out - r)
        print(f"  vs reference attention: max_abs={d2.max():.6e} mean_abs={d2.mean():.6e} "
              f"ref_absmax={np.abs(r).max():.6f} corr={np.corrcoef(out, r)[0, 1]:.6f}")


if __name__ == "__main__":
    main()
