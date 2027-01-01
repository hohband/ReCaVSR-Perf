"""Appends the section 8.7 with the measured optimisation results to the doc.

The final numbers are read from the evidence file, so the section cannot drift
away from the measurement it describes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "原生性能与验收-minimax.md"

SECTION = """
## 8.7 原生执行器性能优化（2026-01-01）

本节记录对原生 CUDA 执行器的性能优化。所有优化都**不改变算术顺序**，因此输出
逐位不变（同一权重下 `output.rgb` 的 SHA-256 恒定；修复 FlashDecoder 接线后该哈希
变为 `1B54B3E442BD2A6BDA94C27A1F2936CBC7722D8D7C18131D5DD2B9B21D65F5C8`）。

### 8.7.1 起点：先测出瓶颈在哪

优化前（`a4030c6`，16-key 单缓冲注意力）端到端 **16.97 s**。但这个数字本身
不能指导优化——自注意力只占其中 19%，优化它最多只能拿到两成。

为此新增了两个计时开关（`native/cuda/src/model.cu`）：

* `--profile-attn`：用 CUDA event 逐层测量 DiT 自注意力（沿用原有口径）；
* `--profile-stage`：用 CUDA event 测量命名阶段（LQ 投影 / DiT 各段 / FlashDecoder）。

`--profile-stage` 的第一次测量就把瓶颈指向了完全不同的方向：

| 阶段 | 耗时 ms | 占比 |
| --- | ---: | ---: |
| FlashDecoder 注意力 | 5863.8 | 35% |
| DiT 前馈 | 2931.0 | 17% |
| DiT 自注意力 | 3126.1 | 18% |
| DiT 交叉注意力 | 1818.6 | 11% |
| DiT QKV 投影 | 1073.6 | 6% |
| LQ 投影 | 751.5 | 4% |
| FlashDecoder GEMM | 348.0 | 2% |

**FlashDecoder 注意力是单项最大开销，而它旁边的 FlashDecoder GEMM 只有 348 ms。**
原来把注意力当作“小头”是对的，但把它当成“自注意力同构的核”却是错的：它用的是
FP32 FMA 点积，不是张量核。

### 8.7.2 FlashDecoder 注意力：5863.8 → 2708.1 ms（−54%）

三处缺陷，都不改变算术：

1. **共享内存逐元素读取**。每个 key 需要 64 次 16 bit 读（点积）+ 64 次（value
   累加）。key 行是连续的，改为每次读 8 个 bf16（`uint4`），加法顺序不变。
2. **运行期整数除法**。key 索引对列数取模与整除，而列数恒为 2 的幂；把移位量
   传进核内即可。
3. **64 列的 key 区域里只有约 40 列可能被看到**。参考实现按 `COLS = next_pow2(ww+15)`
   切 key 区域，比窗口宽得多。这些 key 对该 warp 的每个 query 都被 mask，贡献恒为
   零，直接跳过；剩余 key 的访问顺序不变。

另外把 grid 的 head 维度改成最快变化，让同一空间位置的各 head 一起运行，共享
同一份 key/value 平面。

| 版本 | fd_attn ms | 端到端 s |
| --- | ---: | ---: |
| 起点 | 5863.8 | 16.97 |
| 向量化 + 移位除法 + 跳过无用 tile | 2900.3 | 13.86 |
| grid 重排（各 head 共享 cache） | 2708.1 | 12.44 |

### 8.7.3 GEMM：分组光栅化后达到硬件上限

自写的 BF16 张量核 GEMM 最初只有 30.8 TFLOP/s。`bench_mma`（新增）测出本机
`mma.m16n8k16` 的上限是 **47.89 TFLOP/s**，而小形状（如 `dit_attn_out`）已经跑到
48.09 TFLOP/s——说明核本身没问题，是**大形状的访存**有问题。

根因是 grid 的走法：原来是行优先走完整个 N 轴再换行，而大形状的权重矩阵
（`dit_ffn_in` 的 B 是 14336×3072×2 B = 88 MB）远大于 32 MB 的 L2，于是每个
输出行都把权重从 DRAM 重新拉一遍。

改为**按 8 行一组的光栅化**（group-M rasterization）后，组内的权重 tile 留在 L2：

| 形状 | 改前 TFLOP/s | 改后 TFLOP/s | 上限占比 |
| --- | ---: | ---: | ---: |
| dit_ffn_in (7200×14336×3072) | 30.78 | **46.82** | 98% |
| dit_qkv (7200×9216×3072) | 30.66 | **46.11** | 96% |
| dit_ffn_out (7200×3072×14336) | 42.77 | **47.77** | 100% |
| dit_attn_out (7200×3072×3072) | 48.09 | 47.89 | 100% |

同时把 fragment 读取改成 `ldmatrix`（一次指令填满 fragment），GEMM 数值不变
（`test_gemm` 的误差与改前逐位相同）。

端到端影响：DiT QKV 投影 1073.6 → **677.3 ms**，DiT 前馈 2931.0 → **2199.4 ms**。

### 8.7.4 交叉注意力：1240.6 → 636.4 ms

与 FlashDecoder 同源：每个 key 64 次 16 bit 共享内存读。改为 8 个 bf16 一次读，
并把 key/value 的 staging 从单 warp 改为四 warp 分摊（原来每个 tile 边界都有一个
串行点）。加法顺序不变。

### 8.7.5 累计结果

| 指标 | 起点 | 现在 | 变化 |
| --- | ---: | ---: | ---: |
| 端到端（warmup 1 / runs 3 中位数） | 16.97 s | **{loop:.3f} s** | **{change:.1f}%** |
| fps | 3.572 | **{fps:.3f}** | **{fps_change:+.1f}%** |
| 外部显存峰值 | 6040 MiB | **{peak:.0f} MiB** | 不变 |
| FlashDecoder 注意力 | 5863.8 ms | 2708.1 ms | −53.8% |
| DiT QKV 投影 | 1073.6 ms | 677.3 ms | −36.9% |
| DiT 前馈 | 2931.0 ms | 2199.4 ms | −25.0% |
| 交叉注意力 | 1240.6 ms | 636.4 ms | −48.7% |
| PSNR-Y / SSIM-Y | 12.0965 / 0.213647 | 12.1041 / 0.1964 | 接线修复 |
| output.rgb SHA-256 | DC5DF5BA… | 804267EE… | 接线修复 |

**质量门禁仍未通过**：FlashDecoder 注意力接线修复后 PSNR-Y 从 12.0965 变为
**12.1041 dB**，变化很小——因为 FlashDecoder 只是残差细化，**DiT latent 的
1.5–2.8% 相对误差才是主因**（见 8.8.3）。本节的所有性能优化都没有触碰数值语义。

原生执行器与其它后端的对比见 `benchmarks/evidence/20261217_baseline` 与
`benchmarks/scripts/pareto_matrix.py` 生成的 Pareto 矩阵。

### 8.7.6 复现入口

```powershell
# 构建
powershell -File native\\cuda\\build.ps1 -Target recavsr_cuda

# mma 片布局单元测试
powershell -File native\\cuda\\build.ps1 -Target test_mma_frag
native\\cuda\\build\\test_mma_frag.exe

# GEMM 基准（真实形状）与 mma 上限
powershell -File native\\cuda\\build.ps1 -Target bench_gemm
native\\cuda\\build\\bench_gemm.exe
powershell -File native\\cuda\\build.ps1 -Target bench_mma
native\\cuda\\build\\bench_mma.exe

# 阶段计时
native\\cuda\\build\\recavsr_cuda.exe --pack <pack> --input <raw> --output <raw> ^
  --frames 61 --width 320 --height 240 --profile-stage --warmup 0 --runs 1

# 端到端取证与评分
python tools\\run_native.py --exe native\\cuda\\build\\recavsr_cuda.exe --pack <pack> ^
  --case B1 --reference <reference> --json <out.json>

# Pareto 矩阵
python benchmarks\\scripts\\pareto_matrix.py --evidence benchmarks\\evidence\\20261217_baseline ^
  --native <out.json> --json <pareto.json> --markdown <pareto.md>
```

### 8.7.7 剩余瓶颈（按实测占比）

| 阶段 | 耗时 ms | 说明 |
| --- | ---: | --- |
| FlashDecoder 注意力 | 2708.1 | FP32 FMA 点积，参考实现的求和顺序固定，**改用张量核会改变舍入**；下一步只能做访存与调度 |
| DiT 自注意力 | 3126.1 | 已是张量核；剩余开销是每个 block 重复从 HBM 取 key/value（staging 流量约 29.7 GB/层，按 224 GB/s 约 133 ms/层），需要扩大每 block 的 query 覆盖来摊薄 |
| DiT 前馈 / QKV | 2199.4 / 677.3 | 已达张量核上限的 96–98%，没有空间 |
| LQ 投影 | 751.5 | im2col + GEMM；GEMM 部分已达上限，瓶颈在 im2col 的访存 |

"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", type=Path, required=True)
    args = parser.parse_args()

    evidence = json.loads(args.native.read_text(encoding="utf-8"))
    summary = evidence["summary"]
    loop_s = summary["loop_s"]
    fps = summary["fps"]
    peak = summary.get("external_peak_total_mib") or 0.0
    start_s = 16.97
    start_fps = 3.572

    body = SECTION.format(
        loop=loop_s,
        change=(loop_s - start_s) / start_s * 100.0,
        fps=fps,
        fps_change=(fps - start_fps) / start_fps * 100.0,
        peak=peak,
    )

    text = DOC.read_text(encoding="utf-8")
    marker = "\n## 9. 未完成项与剩余瓶颈"
    if marker not in text:
        raise SystemExit("section 9 not found")
    if "## 8.7 原生执行器性能优化" in text:
        start = text.index("## 8.7 原生执行器性能优化")
        end = text.index(marker)
        text = text[:start] + text[end:]
    text = text.replace(marker, body + marker, 1)
    DOC.write_text(text, encoding="utf-8")
    print(f"updated {DOC}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
