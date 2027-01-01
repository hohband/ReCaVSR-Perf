"""Downloads the checkpoint files with parallel range requests.

The single connection of huggingface_hub is slow on this link, so the files are
fetched in chunks and the chunks are written into a sparse file.  The download
resumes, so an interrupted run continues where it stopped.

    python build/fetch_weights.py <dest-dir> [threads]
"""

from __future__ import annotations

import hashlib
import json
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


def remote_sha256(name: str) -> str | None:
    """The sha256 the Hugging Face API reports for the file, if it has one."""
    try:
        with urllib.request.urlopen(
            urllib.request.Request(f"https://huggingface.co/api/models/{REPO}?blobs=true"),
            timeout=60,
        ) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:  # noqa: BLE001 - the hash is optional
        return None
    for sibling in payload.get("siblings", []):
        if sibling.get("rfilename") == name:
            lfs = sibling.get("lfs") or {}
            return lfs.get("sha256")
    return None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_range(name: str, start: int, end: int, path: Path) -> bool:
    """Writes the byte range [start, end) into the file at the given offset.

    The server has to answer with a 206 and a matching Content-Range: a plain
    200 would deliver the whole file, and writing its beginning at the chunk
    offset silently corrupts the file (that is how the first download of the
    transformer checkpoint went wrong).

    Every attempt asks for the same range.  Resuming from the byte where the
    previous attempt stopped would ask for a range the CDN does not have
    cached, and it answers with the range of the first request instead.
    """
    request = urllib.request.Request(f"{BASE}/{name}")
    request.add_header("Range", f"bytes={start}-{end - 1}")
    expected_range = f"bytes {start}-{end - 1}/"
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                status = getattr(response, "status", response.getcode())
                content_range = response.headers.get("Content-Range", "")
                if status != 206:
                    raise OSError(f"expected 206, got {status}")
                if not content_range.startswith(expected_range):
                    raise OSError(f"unexpected Content-Range {content_range!r}")
                cursor = start
                with open(path, "r+b") as handle:
                    handle.seek(start)
                    while True:
                        block = response.read(1 << 20)
                        if not block:
                            break
                        handle.write(block)
                        cursor += len(block)
                        if cursor >= end:
                            return True
                raise OSError(f"short range: {cursor - start} of {end - start} bytes")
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
    expected = remote_sha256(name)
    if expected is not None:
        actual = file_sha256(target)
        if actual != expected:
            print(f"  {name}: sha256 mismatch, expected {expected} got {actual}", flush=True)
            target.unlink(missing_ok=True)
            raise SystemExit(f"{name} failed the checksum, delete it and rerun")
        print(f"  {name}: sha256 verified ({actual})", flush=True)


def main() -> int:
    dest = Path(sys.argv[1] if len(sys.argv) > 1 else "checkpoints")
    threads = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    dest.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        download(name, dest, threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
