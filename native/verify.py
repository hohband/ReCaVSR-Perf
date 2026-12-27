"""Score every emitted B1 clip against the unmodified PNG reference."""
import hashlib
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / "benchmarks/scripts")]
from common import array_sha256, compare_videos, load_png_sequence, sha256_file
from recavsr_infer.video import write_video

folder = Path(sys.argv[1])
ref = load_png_sequence(root / 'benchmarks/reference/B1/frames')
reference_hash = array_sha256(ref)
if reference_hash != '09519f2a47a5b808fc805deda8f5b31a9c07a9696f522783fb96a9b1a456a2c1':
    raise ValueError('unexpected reference hash')
paths = sorted(folder.glob('*.rgb'))
if not paths or any(p.stat().st_size != ref.nbytes for p in paths):
    raise ValueError('incomplete raw output')
hashes = {p.name: sha256_file(p) for p in paths}
results = {}
for p in paths:
    key = hashes[p.name]
    if key in results:
        continue
    frames = np.memmap(p, mode='r', dtype=np.uint8, shape=ref.shape)
    quality = compare_videos(frames, ref)
    s = quality['summary']
    passed = s['psnr_y']['mean'] >= 42.99 and s['ssim_y']['mean'] >= 0.9940
    results[key] = dict(summary=s, quality_pass=bool(passed), frame_count=len(frames))
    print(key, s, flush=True)
    with (folder / (key+'.json')).open('x') as f:
        json.dump(quality, f, indent=2)
deterministic = len(paths) >= 3 and len(results) == 1
report = dict(hashes=hashes, reference=reference_hash, results=results, deterministic=deterministic)
if deterministic and passed:
    path = folder / 'B1.mp4'
    if path.exists():
        raise FileExistsError(path)
    t = time.perf_counter()
    write_video(path, frames, Fraction(25))
    report.update(encode_s=time.perf_counter()-t, mp4_sha256=sha256_file(path))
with (folder/'quality.json').open('x') as f:
    json.dump(report, f, indent=2)
if not deterministic or not passed:
    sys.exit(1)
