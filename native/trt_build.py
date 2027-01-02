"""Run the baseline TRT builder from shallow independent worktrees."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "benchmarks" / "scripts" / "build_trt_engine.py"
code = source.read_text(encoding="utf-8").replace(
    "ROOT = Path(__file__).resolve().parents[4]",
    "ROOT = Path(__file__).resolve().parents[2]",
)
exec(compile(code, str(source), "exec"), {"__file__": str(source), "__name__": "__main__"})
