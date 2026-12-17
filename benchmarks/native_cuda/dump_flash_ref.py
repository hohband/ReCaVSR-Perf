"""Dump PyTorch FlashDecoder reference stages for inputs matching a native run dump."""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from recavsr_infer.video import prepare_block, read_video
from recavsr_infer.runtime.decoder import load_decoder
from recavsr_infer.runtime.flashdecoder import FlashDecoderSession
from recavsr_infer.video import scaled_size

def save_bf16(t, path):
    t.detach().cpu().contiguous().view(torch.uint8).numpy().tofile(path)

def main():
    dump = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "benchmarks/native_cuda/work/dumps"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "benchmarks/native_cuda/work/ref_dumps_flash"
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    frames, _ = read_video(ROOT / "assets/bench/demo_2.mp4", limit=61)
    height, width = scaled_size(*frames.shape[1:3], 4.0)
    lq = prepare_block(frames, 0, 21, 21, device=device, scale=4.0)
    lr_path = dump / "lr_buf_0.bin"
    if lr_path.exists() and "--cv2-lr" not in sys.argv:
        raw = np.fromfile(lr_path, dtype=np.uint16)
        x = torch.from_numpy(raw.copy()).view(torch.bfloat16).reshape(5, 60, 80, 3, 16, 16)
        x = x.permute(0, 3, 1, 4, 2, 5).reshape(5, 3, 960, 1280).permute(1, 0, 2, 3).unsqueeze(0).float().to(device)
        lq = x
        print("using native lr_buf_0.bin lq input")
    vae = load_decoder(ROOT / "checkpoints", device=device, decoder="flashdecoder",
                       checkpoint_path=ROOT / "checkpoints/flashdecoder.safetensors")
    sess = FlashDecoderSession(vae, compile_decoder=False)
    lat_nat = np.fromfile(dump / "latent_0.bin", dtype=np.float32).reshape(6, 48, 60, 80)
    latent = torch.from_numpy(lat_nat).to(device).permute(1, 0, 2, 3).unsqueeze(0).contiguous()
    saved = {}
    fi = [-1]
    def hook(name, fn):
        def h(m, i, o):
            if fi[0] in (0, 1):
                saved[(fi[0], name)] = fn(m, i, o)
        return h
    def pre(name, fn):
        def h(m, i):
            if fi[0] in (0, 1):
                saved[(fi[0], name)] = fn(m, i)
        return h
    vae.latent_projection.register_forward_hook(hook("latent_proj", lambda m,i,o: o.detach().reshape(-1,512)))
    vae.lr_stem.register_forward_hook(hook("lr_feat", lambda m,i,o: o.detach().reshape(-1,48)))
    vae.lr_early_projection.register_forward_hook(hook("early", lambda m,i,o: o.detach().reshape(-1,512)))
    vae.lr_late_projection.register_forward_hook(hook("late", lambda m,i,o: o.detach().reshape(-1,512)))
    vae.backbone.blocks[0].register_forward_pre_hook(pre("bb_in", lambda m,i: i[0].detach().reshape(-1,512)))
    for li in (0, 11):
        vae.backbone.blocks[li].register_forward_hook(hook(f"bb_l{li}", lambda m,i,o: o[0].detach().reshape(-1,512)))
    # attention submodule output of layer 0 backbone
    vae.backbone.blocks[0].attention.output.register_forward_hook(
        hook("bb_out0", lambda m,i,o: o.detach().reshape(-1,512)))
    vae.temporal_refinement.blocks[0].register_forward_pre_hook(pre("rf_in", lambda m,i: i[0].detach().reshape(-1,512)))
    for li in (0, 1):
        vae.temporal_refinement.blocks[li].register_forward_hook(
            hook(f"rf_l{li}", lambda m,i,o: o[0].detach().reshape(-1,512)))
    vae.temporal_refinement.blocks[1].attention.output.register_forward_hook(
        hook("rf_out1", lambda m,i,o: o.detach().reshape(-1,512)))
    vae.spatial_projection[2].register_forward_hook(hook("pixels", lambda m,i,o: o.detach().reshape(-1,768)))
    mean, std = sess.mean, sess.std
    with torch.inference_mode():
        for i in range(2):
            fi[0] = i
            raw = latent[:, :, i:i+1].to(mean.dtype) * std + mean
            save_bf16(raw[0, :, 0].permute(1, 2, 0).reshape(-1, 48), out / f"f{i}_raw.bin")
            take = 1 if i == 0 else 4
            off = 0 if i == 0 else 1
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                rgb, sess.state = vae.decode_step(raw[:, :, 0], sess.state, lr_up=lq[:, :, off:off+take])
            if (i, "lr_feat") in saved:
                natf = np.fromfile(dump / f"f{i}_lr_feat.bin", dtype=np.uint16)
                nat_t = torch.from_numpy(natf.copy()).view(torch.bfloat16).reshape(-1, 48).cuda()
                cur = saved[(i, "lr_feat")].bfloat16()
                print("debug lr_feat", i, cur.shape, "neq", (cur != nat_t).sum().item(), "first", cur[0, :4].float().tolist(), nat_t[0, :4].float().tolist())
            save_bf16(rgb.reshape(-1).cpu() if rgb.numel() < 10 else rgb.reshape(1, -1).squeeze(0), out / f"f{i}_rgb_ignore.bin") if False else None
            for name in ("latent_proj", "lr_feat", "early", "late", "bb_in", "bb_l0", "bb_l11",
                         "bb_out0", "rf_in", "rf_l0", "rf_l1", "rf_out1", "pixels"):
                if (i, name) in saved:
                    t = saved[(i, name)]
                    if i == 0 and name == "late":
                        t = t.reshape(4, -1, 512)[0]
                    save_bf16(t, out / f"f{i}_{name}.bin")
    print("wrote", out)

if __name__ == "__main__":
    main()
