import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
info = json.loads((ROOT / 'native_cuda/pack/pack_info.json').read_text())
by = {e['name']: e for e in info['entries']}
mm = np.memmap(ROOT / 'native_cuda/pack/dit_bf16.pack', dtype=np.uint8, mode='r')
sufs = ['qkv.w','selfout.w','cq.w','crossout.w','ff1.w','ff2.w']
names = [f'b{li}.{s}' for li in range(30) for s in sufs] + ['lq1.w','lq2.w','lqout.w']
out_bin = ROOT / 'vulkan_executor/pack_scales32/vk_scales_f32.bin'
out_txt = ROOT / 'vulkan_executor/pack_scales32/vk_scales_f32.txt'
out_bin.parent.mkdir(parents=True, exist_ok=True)
cur = 0
lines = []
with open(out_bin, 'wb') as f:
    for nm in names:
        e = by[nm]
        u = np.frombuffer(mm[e['offset']:e['offset']+e['bytes']], dtype=np.uint16).reshape(e['shape'])
        f32 = (u.astype(np.uint32) << 16).view(np.float32)
        N, K = f32.shape
        bt = np.ascontiguousarray(f32.T).reshape(K // 128, 128, N)
        mx = np.max(np.abs(bt), axis=1)
        sc16 = (mx / np.float32(127.0)).astype(np.float16)
        sc32 = (mx / np.float32(127.0)).astype(np.float32)
        raw = np.ascontiguousarray(sc32).tobytes()
        al = (cur + 255) & ~255
        if al > cur:
            f.write(b'\0' * (al - cur)); cur = al
        f.write(raw)
        lines.append(f'{nm}.sc {cur // 4}')
        cur += len(raw)
out_txt.write_text('\n'.join(lines) + '\n')
print('scale blob bytes', cur, 'entries', len(lines), flush=True)
