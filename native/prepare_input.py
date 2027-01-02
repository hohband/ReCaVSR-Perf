"""Decode B1 once for native benchmarks and package only RGB plus seeded noise."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))

from common import CASES, array_sha256, sha256_file
from recavsr_infer.video import read_video

MAGIC = b"RCVIN001"
HEADER_BYTES = 64 * 1024


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default="B1", choices=["B1"])
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {args.out}")
    spec = CASES[args.case]
    frames, rate = read_video(spec["input"], limit=spec["frames"])
    noise = [np.load(args.reference_dir / "noise" / f"noise_{i:02d}.npy") for i in range(6)]
    payload = [np.ascontiguousarray(frames).tobytes()]
    payload.extend(np.ascontiguousarray(item).tobytes() for item in noise)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream:
        stream.write(MAGIC + struct.pack("<Q", HEADER_BYTES))
        stream.write(b"\0" * HEADER_BYTES)
        for item in payload:
            stream.write(item)
    metadata = {
        "format": "RCVIN001",
        "case": args.case,
        "frames": list(frames.shape),
        "fps": str(rate),
        "input_sha256": sha256_file(spec["input"]),
        "rgb_sha256": array_sha256(frames),
        "noise": [{"shape": list(item.shape), "sha256": array_sha256(item)} for item in noise],
        "rgb_offset": 16 + HEADER_BYTES,
        "noise_offsets": [16 + HEADER_BYTES + len(payload[0]) + sum(len(x) for x in payload[1:i + 1]) for i in range(6)],
        "timing": "MP4 decode is outside model loop; resize, normalization, inference and RGB readback are inside",
    }
    encoded = json.dumps(metadata, indent=2).encode()
    if len(encoded) > HEADER_BYTES:
        raise ValueError("Input header too large")
    with args.out.open("r+b") as stream:
        stream.seek(16)
        stream.write(encoded + b" " * (HEADER_BYTES - len(encoded)))
    print(json.dumps({"out": str(args.out), "bytes": args.out.stat().st_size, "metadata": metadata}, indent=2))


if __name__ == "__main__":
    main()
