"""Measure one cold process from B1 MP4 input through encoded output.

The adapter only does video I/O. The executable gets a clean PATH and an
independent process. Place the output beside the model pack on the same volume.
"""
import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import av
import numpy as np


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    args = argparse.ArgumentParser()
    args.add_argument('exe', type=Path)
    args.add_argument('pack', type=Path)
    args.add_argument('out', type=Path)
    args.add_argument('resident', type=int)
    opt = args.parse_args()
    exe, pack, out = opt.exe.resolve(), opt.pack.resolve(), opt.out.resolve()
    source = Path(__file__).resolve().parents[1] / 'assets/bench/demo_2.mp4'
    if sha(source) != '18ec399da9018ef5072975660ba888fd723b67ffd0d87b607a8c4ed8edf00319':
        raise ValueError('B1 input mismatch')
    out.mkdir()
    for filename in ('model.bin', 'index.txt'):
        (out / filename).hardlink_to(pack / filename)
    env = dict(os.environ, PATH=r'C:\Windows\system32;C:\Windows', CUDA_DISABLE_PTX_JIT='1')
    t0 = time.perf_counter()
    with av.open(str(source)) as video, (out / 'lr.rgb').open('xb') as lr:
        stream = video.streams.video[0]
        rate = stream.average_rate
        for i, frame in enumerate(video.decode(stream)):
            lr.write(frame.to_ndarray(format='rgb24').tobytes())
            if i == 60:
                break
    if (out/'lr.rgb').stat().st_size != 61*240*320*3 or rate != 25:
        raise ValueError('B1 geometry or rate mismatch')
    t1 = time.perf_counter()
    with (out/'process.txt').open('xb') as f:
        subprocess.run([exe, out, out/'raw', str(opt.resident), '0', '1'],
                       cwd=exe.parent, env=env, stdout=f, check=True)
    t2 = time.perf_counter()
    raw = out/'raw/0.rgb'
    frames = np.fromfile(raw, dtype=np.uint8).reshape(61, 960, 1280, 3)
    target = out/'B1.mp4'
    with av.open(str(target), 'w') as output:
        stream = output.add_stream('libx264', rate=rate)
        stream.width, stream.height = 1280, 960
        stream.pix_fmt = 'yuv420p'
        stream.options = dict(crf='18', preset='medium')
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format='rgb24')):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    t3 = time.perf_counter()
    with av.open(str(target)) as video:
        if video.streams.video[0].average_rate != rate or sum(1 for _ in video.decode(video=0)) != 61:
            raise ValueError('encoded timeline mismatch')
    report = dict(decode_and_write_s=t1-t0, native_process_s=t2-t1, read_encode_s=t3-t2,
                  wall_s=t3-t0, frames=61, rate=str(rate), exe=sha(exe),
                  lr=sha(out/'lr.rgb'), rgb=sha(raw), mp4=sha(target),
                  resident=opt.resident, prefetch=bool(env.get('ASTRA_PREFETCH')))
    with (out/'e2e.json').open('x') as f:
        json.dump(report, f, indent=2)
    print(report)


if __name__ == '__main__':
    main()
