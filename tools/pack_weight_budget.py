"""Groups the GEMM weights of an RCVSPK01 package by category.

The 8 GB target of the Vulkan executor cannot hold the BF16 weights of the
model (10.60 GB).  The executor quantises the weight matrices of the GEMMs to
INT8 with one scale per output channel and keeps the feed forward matrices of
the DiT in the host memory (the streaming path).  This tool reports how much
device memory each category needs, which is the budget of the 8 GB plan.

    python tools/pack_weight_budget.py --pack <pack>
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

MAGIC = b"RCVSPK01"
INDEX_ENTRY_BYTES = 160


def read_pack_index(path: Path):
    with open(path, "rb") as handle:
        header = handle.read(4096)
        if header[:8] != MAGIC:
            raise SystemExit(f"{path} is not an RCVSPK01 package")
        (count,) = struct.unpack_from("<I", header, 12)
        (index_offset,) = struct.unpack_from("<Q", header, 16)
        handle.seek(index_offset)
        index = handle.read(count * INDEX_ENTRY_BYTES)

    tensors = []
    for i in range(count):
        entry = index[i * INDEX_ENTRY_BYTES : (i + 1) * INDEX_ENTRY_BYTES]
        name = entry[:96].split(b"\0", 1)[0].decode("utf-8")
        (ndim,) = struct.unpack_from("<I", entry, 100)
        dims = struct.unpack_from("<5q", entry, 104)
        (offset,) = struct.unpack_from("<Q", entry, 144)
        tensors.append((name, ndim, dims[:ndim], offset))
    return tensors


def category(name: str) -> str:
    """The part of the model a weight belongs to."""
    if name.startswith("L") and name[1:2].isdigit():
        if ".qkv." in name:
            return "dit.qkv"
        if ".ffn_in." in name or ".ffn_out." in name:
            return "dit.ffn"
        return "dit.other"
    if name.startswith("fd"):
        return "fd"
    if name.startswith("dit.lq"):
        return "dit.lq"
    if name.startswith("dit.patch_emb") or name.startswith("dit.proj_out"):
        return "dit.misc"
    return "other"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    args = parser.parse_args()

    groups: dict[str, list[tuple[str, int]]] = {}
    total_params = 0
    for name, ndim, dims, _ in read_pack_index(args.pack):
        is_weight = ndim == 2 and (name.endswith(".weight") or name.endswith(".weight_gemm"))
        if not is_weight:
            continue
        count = 1
        for d in dims:
            count *= d
        groups.setdefault(category(name), []).append((name, count * 2))
        total_params += count

    print(f"{'category':12s} {'tensors':>8s} {'BF16 MiB':>12s} {'INT8 MiB':>12s}  example")
    bf16_total = 0
    int8_total = 0
    for key in sorted(groups):
        entries = groups[key]
        bf16 = sum(e[1] for e in entries)
        bf16_total += bf16
        int8_total += bf16 // 2
        example = max(entries, key=lambda e: e[1])[0]
        print(
            f"{key:12s} {len(entries):8d} {bf16 / 2**20:12.1f} "
            f"{bf16 / 2 / 2**20:12.1f}  {example}"
        )
    print(
        f"{'TOTAL':12s} {sum(len(v) for v in groups.values()):8d} "
        f"{bf16_total / 2**20:12.1f} {int8_total / 2**20:12.1f}"
    )
    print(f"total GEMM parameters: {total_params / 1e6:.1f} M")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
