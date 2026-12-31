"""Test temporal-position hypotheses for the native DiT attention.

    python tools/probe_attention_pos.py --pack <pack> --native <hidden dir>

For one (token, head) the script recomputes the attention under several
temporal rotary position assignments and reports which one reproduces the
native output.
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
WINDOW_H, WINDOW_W = 22, 40


def bf16(path: Path) -> np.ndarray:
    bits = np.fromfile(path, dtype=np.uint16).astype(np.uint32) << 16
    return bits.view(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--token", type=int, default=1200)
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
    got = attn[tok, head]

    def temporal(vec: np.ndarray, pos: int) -> np.ndarray:
        out = vec.copy()
        for p in range(rp):
            c, s = tcos[pos, p], tsin[pos, p]
            e, o = out[2 * p], out[2 * p + 1]
            out[2 * p] = e * c - o * s
            out[2 * p + 1] = e * s + o * c
        return out

    top = min(max(qy - WINDOW_H // 2, 0), TOKEN_H - WINDOW_H)
    left = min(max(qx - WINDOW_W // 2, 0), TOKEN_W - WINDOW_W)

    def run(label: str, qpos: int, kpos) -> None:
        qv = temporal(q[tok, head], qpos)
        scores, keys = [], []
        for f in range(6):
            kp = kpos(f)
            for y in range(top, top + WINDOW_H):
                for x in range(left, left + WINDOW_W):
                    ktok = f * TPL + y * TOKEN_W + x
                    kv = temporal(k[ktok, head], kp)
                    scores.append(np.dot(qv, kv) * (DIM ** -0.5 * 1.4426950408889634))
                    keys.append(ktok)
        scores = np.asarray(scores)
        keys = np.asarray(keys)
        probs = np.exp2(scores - scores.max())
        probs /= probs.sum()
        out = np.zeros(DIM)
        for p, ktok in zip(probs, keys):
            out += p * v[ktok, head]
        d = np.abs(out - got)
        print(f"  {label:34s} max_abs={d.max():.4e} mean_abs={d.mean():.4e} "
              f"corr={np.corrcoef(out, got)[0, 1]:.6f}")

    print(f"token {tok} (frame {frame}, y {qy}, x {qx}) head {head}")
    run("query=frame, key=frame (reference)", frame, lambda f: f)
    run("query=0, key=frame", 0, lambda f: f)
    run("query=frame, key=0", frame, lambda f: 0)
    run("query=0, key=0", 0, lambda f: 0)
    run("query=frame, key=frame+1", frame, lambda f: f + 1)
    run("query=frame-1, key=frame", frame - 1, lambda f: f)


if __name__ == "__main__":
    main()
