"""Compares the BF16 weights inside an RCVSPK01 pack with the safetensors.

The pack is built once from the released checkpoint; if the checkpoint is
re-downloaded later the two can drift, and every backend that uses the pack
would then be measured with different weights than the backends that read the
safetensors directly.  This script reports the tensors that differ.

    python tools/compare_pack_weights.py --pack <pack> --model-dir checkpoints
"""

from __future__ import annotations

import argparse
import hashlib
import struct
from pathlib import Path

import torch
from safetensors import safe_open

MAGIC = b"RCVSPK01"
HEADER_BYTES = 4096
INDEX_ENTRY_BYTES = 160


def read_pack(path: Path):
    data = path.read_bytes()
    if data[:8] != MAGIC:
        raise SystemExit(f"{path} is not an RCVSPK01 package")
    (version,) = struct.unpack_from("<I", data, 8)
    if version != 1:
        raise SystemExit(f"unsupported pack version {version}")
    (count,) = struct.unpack_from("<I", data, 12)
    (index_offset,) = struct.unpack_from("<Q", data, 16)
    (data_offset,) = struct.unpack_from("<Q", data, 24)
    tensors = {}
    for i in range(count):
        entry = data[index_offset + i * INDEX_ENTRY_BYTES :]
        name = entry[:96].split(b"\0", 1)[0].decode("utf-8")
        (dtype,) = struct.unpack_from("<I", entry, 96)
        (ndim,) = struct.unpack_from("<I", entry, 100)
        dims = struct.unpack_from("<5q", entry, 104)
        (offset,) = struct.unpack_from("<Q", entry, 144)
        tensors[name] = {
            "dtype": dtype,
            "ndim": ndim,
            "dims": dims[:ndim],
            "offset": data_offset + offset,
        }
    return data, tensors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--limit", type=int, default=0, help="0 = check every tensor")
    args = parser.parse_args()

    data, tensors = read_pack(args.pack)
    print(f"pack {args.pack} holds {len(tensors)} tensors")

    files = sorted(args.model_dir.glob("*.safetensors"))
    if not files:
        raise SystemExit(f"no safetensors in {args.model_dir}")

    checked = 0
    identical = 0
    differing = []
    missing = []
    for file in files:
        with safe_open(file, framework="pt") as stream:
            for key in stream.keys():
                name = key
                if name not in tensors:
                    missing.append(name)
                    continue
                tensor = stream.get_tensor(key)
                # bfloat16 has no numpy dtype, so compare the raw bytes.
                raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
                info = tensors[name]
                start = info["offset"]
                pack_bytes = data[start : start + len(raw)]
                if len(pack_bytes) != len(raw):
                    differing.append((name, "size"))
                    continue
                checked += 1
                if hashlib.sha256(pack_bytes).digest() == hashlib.sha256(raw).digest():
                    identical += 1
                else:
                    differing.append((name, "content"))
                if args.limit and checked >= args.limit:
                    break
        if args.limit and checked >= args.limit:
            break

    print(f"checked {checked} tensors: {identical} identical, {len(differing)} differing")
    for name, why in differing[:40]:
        print(f"  DIFF {why}: {name}")
    if missing:
        print(f"  {len(missing)} safetensors tensors are not in the pack (fused or derived)")
    return 0 if not differing else 1


if __name__ == "__main__":
    raise SystemExit(main())
