"""Dump LQ4xProj streaming intermediates for the first two B1 blocks (conv1, norm1+silu, conv2, norm2+silu, out_proj)."""
from __future__ import annotations
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, torch
import torch.nn.functional as F
from recavsr_infer.weights import load_model

def main():
    out = Path(sys.argv[1]); ref = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    with torch.inference_mode():
        model = load_model(ROOT / "checkpoints", device=device)
        state = model.lq_proj.create_streaming_state()
        for step in (0, 1):
            lq = torch.from_numpy(np.load(ref / f"dit{step}_lq.npy")).to(device)  # [1,3,T,960,1280] float32 (bf16 values)
            x = lq.to(torch.bfloat16)
            x = model.lq_proj._pixel_unshuffle(x)
            c1 = model.lq_proj.conv1.forward_streaming(x, state.conv1)
            np.save(out / f"lq{step}_conv1.npy", c1.float().cpu().numpy())
            # norm1 + silu (ChannelRMSNorm3d then SiLU)
            n1 = model.lq_proj.norm1(c1); a1 = model.lq_proj.act1(n1)
            np.save(out / f"lq{step}_norm1.npy", n1.float().cpu().numpy())
            np.save(out / f"lq{step}_act1.npy", a1.float().cpu().numpy())
            c2 = model.lq_proj.conv2.forward_streaming(a1, state.conv2)
            np.save(out / f"lq{step}_conv2.npy", c2.float().cpu().numpy())
            n2 = model.lq_proj.norm2(c2); a2 = model.lq_proj.act2(n2)
            np.save(out / f"lq{step}_act2.npy", a2.float().cpu().numpy())
            toks = a2.reshape(1, -1, 3072)
            np.save(out / f"lq{step}_act2_tokens.npy", toks.float().cpu().numpy())
            o = model.lq_proj.out_proj(toks)
            np.save(out / f"lq{step}_outproj.npy", o.float().cpu().numpy())
            print(step, c1.shape, c2.shape, o.shape, flush=True)

if __name__ == "__main__":
    main()
