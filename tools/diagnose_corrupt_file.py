"""Locates the damaged chunks of a downloaded weight file.

The parallel range downloader writes every chunk at its own offset.  When the
server answers a range request with a full 200 response instead of a 206
partial response, the beginning of the file is written at the chunk offset and
the file silently rots.  This script compares every chunk with the first one
and reports the offsets that do not match.

    python tools/diagnose_corrupt_file.py <file> [--chunk-mib 16]
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--chunk-mib", type=int, default=16)
    args = parser.parse_args()

    chunk = args.chunk_mib << 20
    size = args.file.stat().st_size
    with open(args.file, "rb") as handle:
        first = handle.read(chunk)
        digest = hashlib.sha256()
        while True:
            block = handle.read(8 << 20)
            if not block:
                break
            digest.update(block)

        handle.seek(0)
        duplicates = []
        unexpected = []
        index = 0
        while True:
            handle.seek(index * chunk)
            block = handle.read(chunk)
            if not block:
                break
            if len(block) == len(first):
                if block == first:
                    duplicates.append(index)
                else:
                    unexpected.append(index)
            else:
                unexpected.append(index)
            index += 1

    print(f"file      : {args.file}")
    print(f"size      : {size} bytes, {size / chunk:.1f} chunks of {args.chunk_mib} MiB")
    print(f"sha256    : {digest.hexdigest()}")
    print(f"chunks equal to the first chunk (a 200 response written at the "
          f"chunk offset): {duplicates}")
    print(f"other differing chunks: {unexpected[:40]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
