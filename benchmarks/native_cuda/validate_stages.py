"""Dump PyTorch reference stages and compare against native dumps (dev validation)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from benchmarks.scripts.common import load_png_sequence, compare_videos, CASES
from recavsr_infer.video import block_schedule, prepare_block, read_video, scaled_size
from recavsr_infer.runtime.transformer import TransformerSession
from recavsr_infer.runtime.decoder import create_decoder_session, load_decoder
from recavsr_infer.runtime.flashdecoder import FlashDecoderSession
from recavsr_infer.weights import load_model
from safetensors.torch import load_file


def save_bf16(t: torch.Tensor, path: Path) -> None:
    arr = t.detach().float().cpu() if False else None
    raw = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    path.write_bytes(raw)


def save_f32(t: torch.Tensor, path: Path) -> None:
    t.detach().float().cpu().contiguous().numpy().tofile(path)


def load_bf16(path: Path, shape) -> torch.Tensor:
    b = np.fromfile(path, dtype=np.uint16)
    return torch.from_numpy(b.copy()).view(torch.bfloat16).reshape(shape)


def load_f32(path: Path, shape) -> torch.Tensor:
    return torch.from_numpy(np.fromfile(path, dtype=np.float32).reshape(shape))


def stats(name, a: torch.Tensor, b: torch.Tensor):
    a = a.float(); b = b.float()
    if a.shape != b.shape:
        print(f"{name}: SHAPE MISMATCH {tuple(a.shape)} vs {tuple(b.shape)}")
        return
    d = (a - b).abs()
    denom = b.abs().mean().item() + 1e-12
    print(f"{name:24s} shape={tuple(a.shape)} mean_abs={d.mean().item():.6g} max={d.max().item():.6g} rel={d.mean().item()/denom:.6g} finite={bool(torch.isfinite(a).all())}")


def dump_ref(args):
    out = Path(args.ref_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    frames, _ = read_video(CASES["B1"]["input"], limit=61)
    height, width = scaled_size(*frames.shape[1:3], 4.0)
    model = load_model(ROOT / "checkpoints", device=device)
    vae = load_decoder(ROOT / "checkpoints", device=device, decoder="flashdecoder",
                       checkpoint_path=ROOT / "checkpoints/flashdecoder.safetensors")
    prompt = load_file(ROOT / "checkpoints/prompt.safetensors")["positive"]
    transformer = TransformerSession(model, prompt, height, width, seed=42, window=(22, 40))
    decoder = create_decoder_session(vae, compile_decoder=False)
    schedule = list(block_schedule(61))

    captured = {}
    orig_lq = model.lq_proj.forward_streaming
    def lq_wrap(video, state):
        r = orig_lq(video, state)
        captured["lq"] = r.detach()
        return r
    model.lq_proj.forward_streaming = lq_wrap

    pre_hooks, post_hooks = [], []
    layer_out = {}
    for i, core in enumerate(transformer.cores):
        def pre(mod, inp, i=i):
            if "hidden_in" not in captured:
                captured["hidden_in"] = inp[0].detach()
        h1 = core.register_forward_pre_hook(pre)
        pre_hooks.append(h1)
    # We need outputs of selected layers; use forward hooks on cores with capture flag set for step
    def mk_post(i):
        def post(mod, inp, out):
            if capture_step in (0, 1):
                layer_out[(capture_step, i)] = out[0].detach()
        return post
    for i, core in enumerate(transformer.cores):
        if i in (0, 1, 14, 29):
            post_hooks.append(core.register_forward_hook(mk_post(i)))

    # Flash hooks
    flash_capture = {"frame": -1}
    flash_saved = {}
    def hook_save(name, fn):
        def h(mod, inp, out):
            if flash_capture["frame"] in (0, 1):
                flash_saved[(flash_capture["frame"], name)] = fn(mod, inp, out)
        return h
    # latent projection on [1,60,80,48]
    decoder.model.latent_projection.register_forward_hook(
        hook_save("latent_proj", lambda m, i, o: o.detach().reshape(-1, 512)))
    decoder.model.lr_stem.register_forward_hook(
        hook_save("lr_feat", lambda m, i, o: o.detach().reshape(-1, 48)))
    decoder.model.lr_early_projection.register_forward_hook(
        hook_save("early", lambda m, i, o: o.detach().reshape(-1, 512)))
    decoder.model.lr_late_projection.register_forward_hook(
        hook_save("late", lambda m, i, o: o.detach().reshape(-1, 512)))
    decoder.model.backbone.blocks[0].register_forward_pre_hook(
        lambda m, i: flash_saved.__setitem__((flash_capture["frame"], "bb_in"), i[0].detach().reshape(-1, 512))
        if flash_capture["frame"] in (0, 1) else None)
    for li in (0, 11):
        decoder.model.backbone.blocks[li].register_forward_hook(
            lambda m, i, o, li=li: flash_saved.__setitem__((flash_capture["frame"], f"bb_l{li}"), o[0].detach().reshape(-1, 512))
            if flash_capture["frame"] in (0, 1) else None)
    decoder.model.temporal_refinement.blocks[0].register_forward_pre_hook(
        lambda m, i: flash_saved.__setitem__((flash_capture["frame"], "rf_in"), i[0].detach().reshape(-1, 512))
        if flash_capture["frame"] in (0, 1) else None)
    for li in (0, 1):
        decoder.model.temporal_refinement.blocks[li].register_forward_hook(
            lambda m, i, o, li=li: flash_saved.__setitem__((flash_capture["frame"], f"rf_l{li}"), o[0].detach().reshape(-1, 512))
            if flash_capture["frame"] in (0, 1) else None)
    decoder.model.spatial_projection[2].register_forward_hook(
        hook_save("pixels", lambda m, i, o: o.detach().reshape(-1, 768)))

    capture_step = -1
    with torch.inference_mode():
        for b, (start, valid, block) in enumerate(schedule[:2]):
            capture_step = b
            captured.clear(); layer_out.clear()
            lq = prepare_block(frames, start, valid, block, device=device, scale=4.0)
            noise_np = np.load(ROOT / f"benchmarks/reference/B1/noise/noise_{b:02d}.npy")
            noise = torch.from_numpy(noise_np).to(device=device)
            latent = transformer.step(lq, noise=noise)
            tag = 0 if b == 0 else 6
            save_bf16(captured["lq"], out / f"lq_tokens_{tag}.bin")
            save_bf16(captured["hidden_in"], out / f"hidden_in_{tag}.bin")
            for li in (0, 1, 14, 29):
                save_bf16(layer_out[(b, li)], out / f"hidden_l{li:02d}_{tag}.bin")
            # native layout [T,48,60,80]
            lat_native = latent[0].permute(1, 0, 2, 3).contiguous()
            save_f32(lat_native, out / f"latent_{tag}.bin")

        # Flash validation: use native-dumped latent if available, else reference latent.
        lat_src = Path(args.dump_dir) / "latent_0.bin"
        if lat_src.exists():
            lat_native = load_f32(lat_src, (6, 48, 60, 80))
            latent = lat_native.permute(1, 0, 2, 3).unsqueeze(0).to(device)
            print("flash reference uses native latent_0.bin")
        else:
            latent = saved_latent if 'saved_latent' in dir() else None
        lq = prepare_block(frames, 0, 21, 21, device=device, scale=4.0)
        # Use FlashDecoderSession manually to capture per-frame state
        sess = FlashDecoderSession(decoder.model, compile_decoder=False)
        # Step frame i=0 and i=1 from the prefix block
        saved_latent = latent
        # emulate session.step with hooks by calling per-frame
        mean = sess.mean; std = sess.std
        # We need the raw latent BF16 input for each frame and hooks on decode_step
        for fi in range(2):
            flash_capture["frame"] = fi
            raw = latent[:, :, fi:fi + 1].to(mean.dtype) * std + mean
            # native raw layout [4800][48]: raw[0,:,0] is [48,60,80] -> permute to [60,80,48]
            save_bf16(raw[0, :, 0].permute(1, 2, 0).reshape(-1, 48), out / f"f{fi}_raw.bin")
            take = 1 if fi == 0 else 4
            off = 0 if fi == 0 else 1
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                rgb, sess.state = decoder.model.decode_step(
                    raw[:, :, 0], sess.state, lr_up=lq[:, :, off:off + take])
            for name in ("latent_proj", "lr_feat", "early", "late", "bb_in", "bb_l0", "bb_l11",
                         "rf_in", "rf_l0", "rf_l1", "pixels"):
                key = (fi, name)
                if key in flash_saved:
                    t = flash_saved[key]
                    if fi == 0 and name == "late":
                        # native dumps only the 1 input frame for first step; python has 4 repeated frames
                        t = t.reshape(4, -1, 512)[0]
                    save_bf16(t, out / f"f{fi}_{name}.bin")
        flash_capture["frame"] = -1
    print("wrote reference dumps to", out)


def compare(args):
    ref = Path(args.ref_dir)
    nat = Path(args.dump_dir)
    print("== DiT stage comparison ==")
    for tag, T in ((0, 6), (6, 2)):
        M = T * 1200
        stats(f"lq_tokens_{tag}", load_bf16(nat / f"lq_tokens_{tag}.bin", (M, 3072)),
              load_bf16(ref / f"lq_tokens_{tag}.bin", (M, 3072)))
        stats(f"hidden_in_{tag}", load_bf16(nat / f"hidden_in_{tag}.bin", (M, 3072)),
              load_bf16(ref / f"hidden_in_{tag}.bin", (M, 3072)))
        for li in (0, 1, 14, 29):
            stats(f"hidden_l{li:02d}_{tag}",
                  load_bf16(nat / f"hidden_l{li:02d}_{tag}.bin", (M, 3072)),
                  load_bf16(ref / f"hidden_l{li:02d}_{tag}.bin", (M, 3072)))
        stats(f"latent_{tag}", load_f32(nat / f"latent_{tag}.bin", (T, 48, 60, 80)),
              load_f32(ref / f"latent_{tag}.bin", (T, 48, 60, 80)))
    print("== Flash stage comparison ==")
    specs = {
        "raw": ((4800, 48), (4800, 48)),
        "latent_proj": ((4800, 512), (4800, 512)),
        "lr_feat": None,
        "early": ((4800, 512), (4800, 512)),
        "bb_in": ((4800, 512), (4800, 512)),
        "bb_l0": ((4800, 512), (4800, 512)),
        "bb_l11": ((4800, 512), (4800, 512)),
        "rf_in": ((19200, 512), (19200, 512)),
        "rf_l0": ((19200, 512), (19200, 512)),
        "rf_l1": ((19200, 512), (19200, 512)),
        "pixels": ((19200, 768), (19200, 768)),
    }
    for fi, n_lr in ((0, 1), (1, 4)):
        for name, shape in specs.items():
            if name in ("raw", "latent_proj"):
                shape = ((4800, 48) if name == "raw" else (4800, 512),) * 2
            elif name == "lr_feat":
                shape = ((n_lr * 4800, 48),) * 2
            elif name == "late":
                shape = ((n_lr * 4800, 512),) * 2
            else:
                shape = specs[name]
            npath = nat / f"f{fi}_{name}.bin"
            rpath = ref / f"f{fi}_{name}.bin"
            if npath.exists() and rpath.exists():
                stats(f"f{fi}_{name}", load_bf16(npath, shape[0]), load_bf16(rpath, shape[1]))
            else:
                print(f"f{fi}_{name}: missing ({npath.exists()}, {rpath.exists()})")
        # late separately
        npath = nat / f"f{fi}_late.bin"; rpath = ref / f"f{fi}_late.bin"
        if npath.exists() and rpath.exists():
            stats(f"f{fi}_late", load_bf16(npath, (n_lr * 4800, 512)),
                  load_bf16(rpath, (n_lr * 4800, 512)))


def compare_frames(args):
    out = np.fromfile(args.native_frames, dtype=np.uint8).reshape(61, 3, 960, 1280).transpose(0, 2, 3, 1)
    ref = np.load(ROOT / "benchmarks/reference/B1/frames.npy")
    res = compare_videos(out, ref)
    s = res["summary"]
    print("frames PSNR-Y mean/min", s["psnr_y"]["mean"], s["psnr_y"]["min"],
          "SSIM-Y mean", s["ssim_y"]["mean"], "RGB-PSNR", s["psnr_rgb"]["mean"],
          "mean_abs", s["mean_abs"]["mean"], "worst", s["psnr_y"]["worst_frame"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-ref", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--compare-frames", action="store_true")
    ap.add_argument("--ref-dir", default=str(ROOT / "benchmarks/native_cuda/work/ref_dumps"))
    ap.add_argument("--dump-dir", default=str(ROOT / "benchmarks/native_cuda/work/dumps"))
    ap.add_argument("--native-frames", default=str(ROOT / "benchmarks/native_cuda/work/out_frames.bin"))
    args = ap.parse_args()
    if args.dump_ref:
        dump_ref(args)
    if args.compare:
        compare(args)
    if args.compare_frames:
        compare_frames(args)


if __name__ == "__main__":
    main()
