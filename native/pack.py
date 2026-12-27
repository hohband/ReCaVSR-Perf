"""Offline B1 conversion. No model predictions, reference pixels or latents are exported."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks/scripts")]
from common import CASES, sha256_file
from recavsr_infer.video import read_video
from recavsr_infer.runtime.transformer import TransformerSession
from recavsr_infer.runtime.flashdecoder import load_flashdecoder
from recavsr_infer.weights import load_model


@torch.inference_mode()
def pack(out):
    out.mkdir(parents=True)
    torch.set_num_threads(6)
    model_dir = ROOT / 'checkpoints'
    ref = ROOT / 'benchmarks/reference/B1'
    video = CASES['B1']['input']
    if sha256_file(video) != '18ec399da9018ef5072975660ba888fd723b67ffd0d87b607a8c4ed8edf00319':
        raise ValueError('wrong B1 input')
    t = time.perf_counter()
    frames, rate = read_video(video, limit=61)
    decode = time.perf_counter() - t
    assert frames.shape == (61, 240, 320, 3)
    frames.tofile(out / "lr.rgb")
    t = time.perf_counter()
    enlarged = np.stack([cv2.resize(f, (1280, 960), interpolation=cv2.INTER_LINEAR) for f in frames])
    prep = time.perf_counter() - t
    enlarged.tofile(out / 'input.rgb')
    del enlarged
    print('input', rate, decode, prep, flush=True)
    cfg = json.loads((model_dir / 'vae_config.json').read_text())
    dec = load_flashdecoder(cfg, model_dir / 'flashdecoder.safetensors', device='cpu')
    model = load_model(model_dir, device='cpu')
    prompt = load_file(model_dir / 'prompt.safetensors')['positive']
    session = TransformerSession(model, prompt, 960, 1280, seed=42, window=(22, 40))
    print('conditioning ready', flush=True)
    data = (out / 'model.bin').open('xb')
    idx = (out / 'index.txt').open('x')
    digest = hashlib.sha256()

    def emit(group, key, x, dtype=torch.float16):
        if x.ndim == 5:
            x = x.permute(0, 2, 3, 4, 1)
        x = x.to(dtype).contiguous().numpy()
        if not np.isfinite(x).all():
            raise ValueError(key)
        blob = memoryview(x).cast('B')
        print(group, key, data.tell(), len(blob), file=idx)
        data.write(blob)
        digest.update(blob)
        pad = bytes(-len(blob) % 256)
        data.write(pad)
        digest.update(pad)

    # Group zero stays on device. Store decoder, fixed geometry and noise.
    for k, v in dec.state_dict().items():
        emit(0, k, v)
    emit(0, 'mean', torch.tensor(cfg['latents_mean']))
    emit(0, 'std', torch.tensor(cfg['latents_std']))
    for i in range(6):
        noise = np.load(ref / 'noise' / f'noise_{i:02d}.npy')
        emit(0, f'noise{i}', torch.from_numpy(noise).permute(0, 2, 3, 4, 1).squeeze(0), torch.float32)

    def rotary(name, axes):
        arrays = []
        for count, inv in axes:
            angle = torch.arange(count)[:, None] * inv[None, :]
            arrays.append(torch.stack((angle.cos(), angle.sin()), -1))
        a, b, c = arrays
        table = torch.cat([x.expand(len(a), len(b), len(c), -1, -1) for x in
                           (a[:, None, None], b[None, :, None], c[None, None])], 3)
        emit(0, name, table.flatten(), torch.float32)

    r = dec.backbone.rope
    rotary('decrope', [(8, r.temporal_inv_freq), (60, r.height_inv_freq), (80, r.width_inv_freq)])
    r = session.rope
    table = torch.stack([x.view(1200, 128)[:, ::2] for x in (r.spatial_cos, r.spatial_sin)], -1)
    table = table.repeat(16, 1, 1, 1)
    table[:, :, :22] = torch.stack((r.temporal_cos[:16], r.temporal_sin[:16]), -1)[:, None]
    emit(0, 'ditrope', table.flatten(), torch.float32)
    out_mod = model.scale_shift_table.unsqueeze(0) + session.conditioning.temb.unsqueeze(2)
    emit(0, 'outmod', out_mod)
    for k, v in model.state_dict().items():
        if k.startswith(('lq_proj.', 'patch_embedding.', 'sr_proj.', 'proj_out.')):
            emit(1 if '.conv1.' in k else 2 if '.conv2.' in k else 0, k, v)
    for i, core in enumerate(session.cores):
        prefix = f'blocks.{i}.'
        for k, v in core.block.state_dict().items():
            if not k.startswith(('attn2.to_k.', 'attn2.to_v.', 'attn2.norm_k.', 'scale_shift_table')):
                emit(i+3, prefix+k, v)
        emit(i+3, prefix+'cross_k', core.cross_k)
        emit(i+3, prefix+'cross_v', core.cross_v)
        emit(i+3, prefix+'mod', core.modulation)
    idx.close()
    data.close()
    (out / 'manifest.json').write_text(json.dumps(dict(
        model_sha256=digest.hexdigest(), index_sha256=sha256_file(out / 'index.txt'),
        lr_sha256=sha256_file(out / "lr.rgb"), rgb_sha256=sha256_file(out / 'input.rgb'), decode_s=decode, resize_s=prep, rate=str(rate),
        torch=torch.__version__, numpy=np.__version__, cv2=cv2.__version__), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    pack(parser.parse_args().out)
