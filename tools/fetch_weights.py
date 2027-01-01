"""Downloads the checkpoint files with parallel range requests.

The single connection of huggingface_hub is slow on this link, so the files are
fetched in chunks and the chunks are written into a sparse file.  The download
resumes, so an interrupted run continues where it stopped.

    python build/fetch_weights.py <dest-dir> [threads]
"""

from __future__ import annotations

import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

REPO = "kopper/ReCaVSR"
BASE = f"https://huggingface.co/{REPO}/resolve/main"

FILES = (
    "transformer.safetensors",
    "prompt.safetensors",
    "flashdecoder.safetensors",
)

CHUNK = 16 << 20  # 16 MiB


def size_of(name: str) -> int:
    request = urllib.request.Request(f"{BASE}/{name}", method="HEAD")
    with urllib.request.urlopen(request, timeout=60) as response:
        return int(response.headers["Content-Length"])


def fetch_range(name: str, start: int, end: int, path: Path) -> bool:
    """Writes the byte range [start, end) into the file at the given offset."""
    request = urllib.request.Request(f"{BASE}/{name}")
    request.add_header("Range", f"bytes={start}-{end - 1}")
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                with open(path, "r+b") as handle:
                    handle.seek(start)
                    while True:
                        block = response.read(1 << 20)
                        if not block:
                            break
                        handle.write(block)
                        start += len(block)
                        if start >= end:
                            return True
            return start >= end
        except Exception as error:  # noqa: BLE001 - retry any transport error
            if attempt == 5:
                print(f"  chunk {start}-{end} failed: {error}", flush=True)
                return False
            time.sleep(2 * (attempt + 1))
    return False


def download(name: str, dest: Path, threads: int) -> None:
    target = dest / name
    total = size_of(name)
    if target.is_file() and target.stat().st_size == total:
        print(f"skip {name}: already complete", flush=True)
        return

    part = dest / (name + ".part")
    if not part.is_file() or part.stat().st_size != total:
        with open(part, "wb") as handle:
            handle.truncate(total)

    chunks = [(i, min(i + CHUNK, total)) for i in range(0, total, CHUNK)]
    done = [False] * len(chunks)
    if part.is_file() and part.stat().st_size == total:
        # A sparse file is always full size, so progress is tracked in the
        # sidecar file instead.
        marker = dest / (name + ".chunks")
        if marker.is_file():
            for index, flag in enumerate(marker.read_text().split()):
                done[index] = flag == "1"

    marker = dest / (name + ".chunks")
    lock = threading.Lock()
    index = [0]

    def worker() -> None:
        while True:
            with lock:
                if index[0] >= len(chunks):
                    return
                i = index[0]
                index[0] += 1
            if done[i]:
                continue
            start, end = chunks[i]
            if fetch_range(name, start, end, part):
                done[i] = True
                with lock:
                    marker.write_text(" ".join("1" if d else "0" for d in done))
                    total_done = sum(done)
                    print(f"  {name}: {total_done}/{len(chunks)} chunks "
                          f"({total_done * CHUNK / 1e6:.0f} MB)", flush=True)

    print(f"downloading {name} ({total / 1e9:.2f} GB) with {threads} threads", flush=True)
    started = time.time()
    workers = [threading.Thread(target=worker, daemon=True) for _ in range(threads)]
    for worker_thread in workers:
        worker_thread.start()
    for worker_thread in workers:
        worker_thread.join()
    if not all(done):
        print(f"  {name}: incomplete, rerun to resume", flush=True)
        return
    os.replace(part, target)
    marker.unlink(missing_ok=True)
    elapsed = time.time() - started
    print(f"done {name} in {elapsed / 60:.1f} min", flush=True)


def main() -> int:
    dest = Path(sys.argv[1] if len(sys.argv) > 1 else "checkpoints")
    threads = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    dest.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        download(name, dest, threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
