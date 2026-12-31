"""Search which key set reproduces the native DiT attention output.

    python tools/probe_attention_hyp.py --pack <pack> --native <hidden dir>

The script recomputes the attention row of one (token, head) under several
hypotheses (number of current frames, window rectangle, key tiling) and
reports the correlation with the native output.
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
TPL = TOKEN_H * TOKEN_W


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
    rp = tcos.shape[1]

    q = bf16(args.native / "dit_q0.bin").reshape(-1, HEADS, DIM).astype(np.float64)
    k = bf16(args.native / "dit_k0.bin").reshape(-1, HEADS, DIM).astype(np.float64)
    qkv = bf16(args.native / "dit_qkv0.bin").reshape(-1, 3 * HEADS * DIM).astype(np.float64)
    v = qkv[:, 2 * HEADS * DIM:].reshape(-1, HEADS, DIM).astype(np.float64)
    attn = bf16(args.native / "dit_attn0.bin").reshape(-1, HEADS, DIM).astype(np.float64)

    tok, head = args.token, args.head
    frame = tok // TPL
    rem = tok % TPL
    qy, qx = rem // TOKEN_W, rem % TOKEN_W

    def temporal(vec: np.ndarray, pos: int) -> np.ndarray:
        out = vec.copy()
        for p in range(rp):
            c, s = tcos[pos, p], tsin[pos, p]
            e, o = out[2 * p], out[2 * p + 1]
            out[2 * p] = e * c - o * s
            out[2 * p + 1] = e * s + o * c
        return out

    qv = temporal(q[tok, head], frame)
    got = attn[tok, head]

    def evaluate(label: str, frames: list[int], y0: int, x0: int, wh: int, ww: int) -> None:
        scores, keys = [], []
        for f in frames:
            for y in range(y0, y0 + wh):
                for x in range(x0, x0 + ww):
                    ktok = f * TPL + y * TOKEN_W + x
                    kv = temporal(k[ktok, head], f)
                    scores.append(np.dot(qv, kv) * (DIM ** -0.5 * 1.4426950408889634))
                    keys.append(ktok)
        scores = np.asarray(scores)
        keys = np.asarray(keys)
        probs = np.exp2(scores - scores.max())
        probs /= probs.sum()
        out = np.zeros(DIM)
        for p, ktok in zip(probs, keys):
            out += p * v[ktok, head]
        corr = float(np.corrcoef(out, got)[0, 1])
        scale = float(np.dot(out, got) / max(np.dot(out, out), 1e-30))
        print(f"  {label:44s} keys={len(scores):6d} corr={corr:+.5f} scale={scale:.5f} "
              f"rmse={np.sqrt(((out - got) ** 2).mean()):.4e}")

    print(f"token {tok} (frame {frame}, y {qy}, x {qx}) head {head}")
    all_frames = list(range(6))
    evaluate("6 frames, per-query window", all_frames,
             min(max(qy - 11, 0), TOKEN_H - 22), min(max(qx - 20, 0), TOKEN_W - 40), 22, 40)
    evaluate("6 frames, full grid", all_frames, 0, 0, TOKEN_H, TOKEN_W)
    evaluate("1 frame (query frame), window", [frame],
             min(max(qy - 11, 0), TOKEN_H - 22), min(max(qx - 20, 0), TOKEN_W - 40), 22, 40)
    evaluate("2 frames, window", all_frames[:2],
             min(max(qy - 11, 0), TOKEN_H - 22), min(max(qx - 20, 0), TOKEN_W - 40), 22, 40)
    evaluate("3 frames, window", all_frames[:3],
             min(max(qy - 11, 0), TOKEN_H - 22), min(max(qx - 20, 0), TOKEN_W - 40), 22, 40)
    evaluate("6 frames, tile-based window", all_frames, 0, 0, 25, 40)


if __name__ == "__main__":
    main()
