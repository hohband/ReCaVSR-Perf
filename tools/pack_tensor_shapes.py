"""Lists the tensors of an RCVSPK01 weight package with their shape.

The Vulkan executor addresses every tensor by its byte offset inside the data
section of the package, and the shape decides how many bytes the tensor
occupies.  The tool is used to check the offsets against the descriptor ranges
and to size the buffers of the executor.

    python tools/pack_tensor_shapes.py --pack <pack> [--match lq]
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

MAGIC = b"RCVSPK01"
INDEX_ENTRY_BYTES = 160


def read_pack_index(path: Path):
    """Returns the tensors of the package without reading the payload."""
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--match", default="", help="only the tensors whose name contains this")
    args = parser.parse_args()

    for name, ndim, dims, offset in read_pack_index(args.pack):
        if args.match and args.match not in name:
            continue
        count = 1
        for d in dims:
            count *= d
        print(f"{name:44s} ndim={ndim} dims={list(dims)} elements={count} bytes={count * 2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
