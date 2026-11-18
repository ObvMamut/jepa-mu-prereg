"""Thermal re-bench: how much slower does this laptop get after an hour under load? (plan Task 13;
ruling R14; digest 05 section 1.6 (c); ED row 3.)

The 2026-11-08 benchmark (``tools/bench_gpu.py``) ran for seconds, so it saw a cold GPU; its own
last line says to "discount sustained rates ~20-30%". This module measures that discount
instead of guessing it: it loops the same ViT-Tiny training step for an hour and logs images per
second in short windows. The thermal discount is then

    D = min(1, median img/s over minutes 40-60  /  median img/s over minutes 0-5)

and every tabular epoch cap is sized with ``epoch_s / D`` (``runner.budget.tabular_time_cap``).

``tools/bench_gpu.py`` is kept verbatim and cannot be imported (it asserts CUDA and runs its
benchmarks at import), so ``TinyViT`` below is a copy, and a test compares the two parameter
counts by parsing the original with ``ast``.

The same code runs on CPU for the tests, with ``batch`` and the model injectable; the GPU path
differs only by ``torch.cuda.synchronize()`` around the timed windows.
"""

from __future__ import annotations

import csv
import json
import statistics
import subprocess
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import torch
from torch import nn

from jepa_mu.runner.budget import COLD_WINDOW_S, LATE_WINDOW_S, thermal_discount, window_median
from jepa_mu.utils.log import CsvLog, atomic_write_json, utc_now

CSV_NAME = "thermal_rebench.csv"
BASELINE_NAME = "thermal_baseline.json"
BENCH_BATCH = 256  # tools/bench_gpu.py: the middle of (128, 256, 512)
FULL_DURATION_S = 3600.0
SEED = 0


# Copied verbatim from tools/bench_gpu.py (class TinyViT, 2026-11-08 benchmark), which is kept
# verbatim and cannot be imported: it asserts CUDA and runs its benchmarks at import time.
# tests/monitor/test_monitor_rebench.py::test_tiny_vit_matches_bench keeps the two in step.
class TinyViT(nn.Module):
    """ViT-Tiny-class: 32x32 input, patch 4 -> 64 tokens, dim 192, depth 12, heads 3."""

    def __init__(self, dim: int = 192, depth: int = 12, heads: int = 3, n_cls: int = 10):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, kernel_size=4, stride=4)
        self.pos = nn.Parameter(torch.zeros(1, 64, dim))
        layer = nn.TransformerEncoderLayer(
            dim, heads, dim * 4, dropout=0.0, batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(layer, depth)
        self.head = nn.Linear(dim, n_cls)

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        return self.head(self.blocks(x).mean(1))


def tiny_vit(dim: int = 192, depth: int = 12, heads: int = 3, n_cls: int = 10) -> nn.Module:
    """The benchmark model (defaults = bench_gpu.py's); the arguments exist for the CPU test."""
    return TinyViT(dim, depth, heads, n_cls)


def cold_sm_clock_mhz(gpu_log: Path, start_utc: str, minutes: float = 5.0) -> int | None:
    """Median SM clock of the sidecar rows in the first ``minutes`` after ``start_utc``;
    ``None`` when there is no sidecar log or no row in the window."""
    if not Path(gpu_log).exists():
        return None
    t0 = _parse(start_utc)
    t1 = t0 + timedelta(minutes=minutes)
    clocks = []
    with Path(gpu_log).open(newline="") as fh:
        for row in csv.DictReader(fh):
            if row["clocks_sm_mhz"] != "" and t0 <= _parse(row["timestamp_utc"]) < t1:
                clocks.append(float(row["clocks_sm_mhz"]))
    if not clocks:
        return None
    return round(statistics.median(clocks))


def _parse(ts: str) -> datetime:
    return datetime.fromisoformat(ts)


def query_driver() -> str | None:
    """NVIDIA driver version, for the baseline file (GPU tool only; tests pass ``driver=``)."""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip().splitlines()[0]


def rebench(
    out_dir: Path,
    *,
    duration_s: float = FULL_DURATION_S,
    window_s: float = 10,
    device: torch.device,
    batch: int = BENCH_BATCH,
    warmup_steps: int = 5,
    model_fn: Callable[[], nn.Module] = tiny_vit,
    driver: str | None = None,
) -> dict:
    """Loop the training step for ``duration_s``; write ``thermal_rebench.csv`` (``t_s``,
    ``img_s`` per window; appended window by window so a crash keeps what was measured) and
    ``thermal_baseline.json`` into ``out_dir``, and return the baseline dict.

    The step is bench_gpu.py's: batch 256 of fixed-seed synthetic 3x32x32 images, bf16 autocast,
    AdamW lr 1e-3, cross-entropy, ``zero_grad(set_to_none=True)``. ``cold_sm_clock_mhz`` comes
    from ``out_dir/gpu_log.csv`` (the sidecar run with ``run_dir=out_dir``) over minutes 0-5.

    D uses the 0-5 / 40-60 minute windows of a 3600 s run. A shorter ``duration_s`` (the CPU
    test) is stretched onto that timeline, so the same code path produces D; the real run is
    exactly 3600 s and is not rescaled. Existing outputs are never overwritten.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, json_path = out_dir / CSV_NAME, out_dir / BASELINE_NAME
    for p in (csv_path, json_path):
        if p.exists():
            raise FileExistsError(f"{p} exists; a measurement is never overwritten")
    if duration_s <= 0 or window_s <= 0:
        raise ValueError("duration_s and window_s must be positive")

    torch.manual_seed(SEED)
    model = model_fn().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(SEED)
    x = torch.randn(batch, 3, 32, 32, generator=gen).to(device)
    y = torch.randint(0, 10, (batch,), generator=gen).to(device)
    lossf = nn.CrossEntropyLoss()
    is_cuda = device.type == "cuda"

    def step() -> None:
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            loss = lossf(model(x), y)
        loss.backward()
        opt.step()

    def sync() -> None:
        if is_cuda:
            torch.cuda.synchronize()

    for _ in range(warmup_steps):
        step()
    sync()

    log = CsvLog(csv_path, ("t_s", "img_s"))
    t_s: list[float] = []
    img_s: list[float] = []
    start_utc = utc_now()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < duration_s:
        w0 = time.perf_counter()
        steps = 0
        while True:
            step()
            steps += 1
            if time.perf_counter() - w0 >= window_s:
                break
        sync()
        rate = steps * batch / (time.perf_counter() - w0)
        t_s.append(round(w0 - t0, 3))
        img_s.append(rate)
        log.append({"t_s": t_s[-1], "img_s": rate})
    end_utc = utc_now()

    stretch = FULL_DURATION_S / duration_s
    t_scaled = [t * stretch for t in t_s]
    result = {
        "cold_img_s": window_median(t_scaled, img_s, *COLD_WINDOW_S),
        "late_img_s": window_median(t_scaled, img_s, *LATE_WINDOW_S),
        "D": thermal_discount(t_scaled, img_s),
        "cold_sm_clock_mhz": cold_sm_clock_mhz(out_dir / "gpu_log.csv", start_utc),
        "driver": driver,
        "start_utc": start_utc,
        "end_utc": end_utc,
        "duration_s": duration_s,
        "window_s": window_s,
        "batch": batch,
        "n_windows": len(t_s),
        "device": device.type,
    }
    atomic_write_json(json_path, result)
    return json.loads(json_path.read_text())  # the file's view (floats are rounded on write)
