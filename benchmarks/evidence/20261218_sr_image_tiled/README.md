# 20261218_sr_image_tiled - Single-image tiled 2x/4x ReCaVSR test

Input: `E:/PycharmProjects/SR_Deblur_DeNoise/testfiles/hd-model/原图.png`
(SHA-256 `9aa9018aec4c356dc2fa248f16c4796263952114f0a6bf21f05e601f84e6fdaf`,
1418x2015 RGB PNG). Outputs and comparison PNGs stay outside the repository in
`testfiles/hd-model/` (the 4x PNG is 36 MB).

## Method

`benchmarks/scripts/sr_image_tiled.py` uses the PyTorch BF16 runtime with the
release FlashDecoder (no compile, seed 42, window 22x40). The source frame is
linearly pre-scaled to the target size, reflect-padded to stride-32 geometry,
and covered by 1152x1152 output tiles (36x36 DiT tokens, one latent step per
tile; the 21-frame prefix repeats the input frame). Only the first decoded RGB
frame is kept per tile. Overlapping tiles are feather-blended (96 px) and
normalized.

## Verified runs

| Run | Output | Tiles | Loop wall | Wall incl. load | Peak alloc |
| --- | --- | ---: | ---: | ---: | ---: |
| 2x | 2836x4030 | 12 | 62.1 s | ~84 s | 12.85 GiB |
| 4x | 5672x8060 | 48 (6x8) | 186.1 s | 218.6 s | 12.74 GiB |

- 4x padding 5696x8064; x starts `[0, 896, 1824, 2720, 3648, 4544]`,
  y starts `[0, 992, 1984, 2976, 3936, 4928, 5920, 6912]`.
- 4x logs/JSON: `recavsr4_x4_run.log`, `recavsr4_x4_info.json`
  (per-tile timing and peak allocation).
- 2x log: `recavsr2x_run.log`; 2x summary: `summary_2x.json`.
- Visual/seam checks: face crop, camera/shelf region, horizontal seam strip
  around y=992 (higher gradient from venetian-blind lines, continuous),
  vertical seam strips. No visible tile seams found; no GT available for
  PSNR/SSIM.

## Output hashes (external files, not committed)

- `ReCaVSR-2倍输出.png` (2836x4030):
  `db134a69927ddbce751e5f1ad53f51e36a2fdc6d3026921a8cd15a307988e48f`
- `ReCaVSR-4倍输出.png` (5672x8060):
  `f99e1ea213ada19107699fc17a19619d318dfada7cc4dc574aaae47c461c7f10`
- `ReCaVSR-4倍-面部细节.png` (1280x1280):
  `703d40068273a65dca829dafe451476aa90aef037b6b7a259d377f7f33791188`
- `ReCaVSR-对比-整图-4倍并排.png` (3272x949; original / Ours Ultra 2x /
  Ours Super Ultra 2x / Competitor / ReCaVSR 4x):
  `ed2c06dbb42d9cc4f883b209965aff3a6261a6599f6a8341e383368547618fb6`

## Reproduce

```powershell
.venv\Scripts\python.exe benchmarks\scripts\sr_image_tiled.py ^
  --input "E:\PycharmProjects\SR_Deblur_DeNoise\testfiles\hd-model\原图.png" ^
  --out-dir D:\recavsr_imgtest\x4 --scale 4 --tile 1152 --min-overlap 160 ^
  --feather 96 --save-prefix recavsr4
```

Limits: tiled local-context approximation (single-pass 4x = 45.7 MP exceeds
the 16 GB safe single-raster budget); outputs are not GT-paired and the
comparison PNG panels share display height for visual review only.
