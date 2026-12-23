"""Export B1 weights for the native Vulkan executor (INT8 group-quantized DiT linear weights + FP16/FP32 other tensors).

Reads native_cuda/pack/dit_bf16.pack and pack_info.json read-only. Writes a single weight blob and JSON manifest.
Does not modify checkpoints, benchmark scripts or frozen references.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PACK_DIR = ROOT / "native_cuda/pack"
EXTRA_LQ_INT8 = {"lq1.w", "lq2.w", "lqout.w"}
DI_T_LINEAR = {
    "qkv.w": (9216, 3072),
    "selfout.w": (3072, 3072),
    "cq.w": (3072, 3072),
    "crossout.w": (3072, 3072),
    "ff1.w": (14336, 3072),
    "ff2.w": (3072, 14336),
}


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--lq-int8", action="store_true")
    ap.add_argument("--f32scale", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "vulkan_executor/pack_b1")
    args = ap.parse_args()
    assert args.group in (32, 64, 128) and (args.group % 16) == 0
    G = args.group
    args.out_dir.mkdir(parents=True, exist_ok=True)
    info = json.loads((PACK_DIR / "pack_info.json").read_text(encoding="utf-8"))
    mm = np.memmap(PACK_DIR / "dit_bf16.pack", dtype=np.uint8, mode="r")
    tag_lq = ("_lqi8" if args.lq_int8 else "") + ("_f32sc" if args.f32scale else "")
    bin_path = args.out_dir / f"vk_b1_weights_g{G}{tag_lq}.bin"
    json_path = args.out_dir / f"vk_b1_weights_g{G}{tag_lq}.json"
    t0 = time.time()
    entries = []
    cur = 0
    max_abs_bf = 0.0
    tiny_subnormal_count = 0

    with open(bin_path, "wb") as f:
        def pad():
            nonlocal cur
            al = (cur + 255) & ~255
            if al > cur:
                f.write(b"\0" * (al - cur))
                cur = al

        def write_entry(name, kind, raw, out_shape, N=None, K=None):
            nonlocal cur
            pad()
            off = cur
            f.write(raw)
            cur += len(raw)
            e = {"name": name, "kind": kind, "offset": off, "bytes": len(raw), "shape": list(out_shape)}
            if N is not None:
                e["N"] = int(N)
            if K is not None:
                e["K"] = int(K)
            entries.append(e)

        by_name = {e["name"]: e for e in info["entries"]}
        # Deterministic ordering: DiT layer weights first, then remaining entries sorted by name.
        dit_names = []
        for li in range(30):
            for suf in DI_T_LINEAR:
                dit_names.append(f"b{li}.{suf}")
        lq_names = sorted(EXTRA_LQ_INT8) if args.lq_int8 else []
        other_names = sorted(e["name"] for e in info["entries"] if e["name"] not in dit_names and e["name"] not in lq_names)
        ordered = [(n, True) for n in dit_names] + [(n, True) for n in lq_names] + [(n, False) for n in other_names]

        for idx, (name, is_dit_lin) in enumerate(ordered):
            e = by_name[name]
            raw_u8 = np.frombuffer(mm[e["offset"]:e["offset"] + e["bytes"]], dtype=np.uint8)
            if e["dtype"] == "bfloat16":
                u16 = raw_u8.view(np.uint16)
                f32 = bf16_u16_to_f32(u16).reshape(e["shape"])
                a = np.abs(f32)
                if a.size:
                    max_abs_bf = max(max_abs_bf, float(a.max()))
                if is_dit_lin:
                    N, K = f32.shape
                    assert K % G == 0
                    bt = np.ascontiguousarray(f32.T)  # [K, N]
                    b3 = bt.reshape(K // G, G, N)
                    mx = np.max(np.abs(b3), axis=1)
                    if args.f32scale:
                        sc32 = (mx / np.float32(127.0)).astype(np.float32)
                        scf = np.maximum(sc32, np.float32(1e-12))
                        q = np.clip(np.round(b3 / scf[:, None, :]), -127, 127).astype(np.int8).reshape(K, N)
                        write_entry(name, "i8w", np.ascontiguousarray(q).tobytes(), [K, N], N=N, K=K)
                        write_entry(name + ".sc", "f32scale", np.ascontiguousarray(sc32).tobytes(), [K // G, N], N=N, K=K)
                    else:
                        sc16 = (mx / 127.0).astype(np.float16)
                        scf = np.maximum(sc16.astype(np.float32), 1e-12)
                        q = np.clip(np.round(b3 / scf[:, None, :]), -127, 127).astype(np.int8).reshape(K, N)
                        write_entry(name, "i8w", np.ascontiguousarray(q).tobytes(), [K, N], N=N, K=K)
                        write_entry(name + ".sc", "f16scale", np.ascontiguousarray(sc16).tobytes(), [K // G, N], N=N, K=K)
                else:
                    fp16 = f32.astype(np.float16)
                    tiny_subnormal_count += int(np.count_nonzero((fp16 != 0) & (np.abs(fp16.astype(np.float32)) < 6.1e-5)))
                    if name.endswith(".w"):
                        # Matrix weights used by GEMM B: store transposed [K, N] FP16.
                        K, N = fp16.shape[1], fp16.shape[0]
                        # Original [N, K] -> transpose [K, N]
                        assert fp16.shape == (N, K), (name, fp16.shape)
                        bkn = np.ascontiguousarray(fp16.T)
                        write_entry(name, "fp16bkn", bkn.tobytes(), [K, N], N=N, K=K)
                    else:
                        write_entry(name, "fp16", np.ascontiguousarray(fp16).tobytes(), fp16.shape)
            elif e["dtype"] == "float32":
                arr = raw_u8.view(np.float32).reshape(e["shape"])
                write_entry(name, "f32", arr.tobytes(), arr.shape)
            else:
                raise RuntimeError(f"Unexpected dtype {e['dtype']} for {name}")
            if idx % 50 == 0 or idx == len(ordered) - 1:
                print(f"{idx+1}/{len(ordered)} {name} cur={cur/2**30:.3f} GiB elapsed={time.time()-t0:.1f}s", flush=True)

    h = hashlib.sha256()
    with open(bin_path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    manifest = {
        "format": "RCVVKB1W1",
        "group": G,
        "lq_int8": args.lq_int8,
        "bytes": cur,
        "sha256": h.hexdigest(),
        "entries": entries,
        "max_abs_bf16_weight": max_abs_bf,
        "fp16_subnormal_nonzero_count": tiny_subnormal_count,
    }
    json_path.write_text(json.dumps(manifest), encoding="utf-8")
    # Plain-text manifest for the native Vulkan host loader (fixed filenames when exported with default naming).
    txt_name = f"vk_b1_weights_g{G}{tag_lq}.txt"
    lines = [f"{len(entries)} {G}"]
    for e in entries:
        lines.append(f"{e['name']} {e['kind']} {e.get('N',0)} {e.get('K',0)} {e['offset']} {e['bytes']}")
    (args.out_dir / txt_name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {bin_path} bytes={cur} ({cur/2**30:.3f} GiB) sha256={h.hexdigest()} max_abs_bf16={max_abs_bf}", flush=True)


if __name__ == "__main__":
    main()
