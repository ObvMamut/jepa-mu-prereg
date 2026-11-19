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
import signal
import statistics
import subprocess
import sys
import time
import warnings
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import torch
from torch import nn

from jepa_mu.runner.budget import (
    COLD_WINDOW_S,
    LATE_WINDOW_S,
    charge,
    next_attempt,
    thermal_discount,
    window_median,
)
from jepa_mu.utils.log import CsvLog, atomic_write_json, utc_now

CSV_NAME = "thermal_rebench.csv"
BASELINE_NAME = "thermal_baseline.json"
BENCH_BATCH = 256  # tools/bench_gpu.py: the middle of (128, 256, 512)
FULL_DURATION_S = 3600.0
SEED = 0


_NESTED_TENSOR_NOTICE = r"enable_nested_tensor is True, but self\.use_nested_tensor is False"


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
    """The benchmark model (defaults = bench_gpu.py's); the arguments exist for the CPU test.

    ``TinyViT`` stays a verbatim copy, so torch's construction-time notice that nested tensors
    are off (``norm_first=True`` already disables them; nothing changes) is filtered here.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_NESTED_TENSOR_NOTICE, category=UserWarning)
        return TinyViT(dim, depth, heads, n_cls)


def cold_sm_clock_mhz(
    gpu_log: Path, start_utc: str, window_s: tuple[float, float] = COLD_WINDOW_S
) -> int | None:
    """Median SM clock of the sidecar rows in ``start_utc + window_s`` (default minutes 0-5);
    ``None`` when there is no sidecar log or no row in the window."""
    if not Path(gpu_log).exists():
        return None
    t0 = _parse(start_utc)
    t_lo, t_hi = t0 + timedelta(seconds=window_s[0]), t0 + timedelta(seconds=window_s[1])
    clocks = []
    with Path(gpu_log).open(newline="") as fh:
        for row in csv.DictReader(fh):
            if row["clocks_sm_mhz"] != "" and t_lo <= _parse(row["timestamp_utc"]) < t_hi:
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
    early_window_s: tuple[float, float] = COLD_WINDOW_S,
    late_window_s: tuple[float, float] = LATE_WINDOW_S,
) -> dict:
    """Loop the training step for ``duration_s``; write ``thermal_rebench.csv`` (``t_s``,
    ``img_s`` per window; appended window by window so a crash keeps what was measured) and
    ``thermal_baseline.json`` into ``out_dir``, and return the baseline dict.

    The step is bench_gpu.py's: batch 256 of fixed-seed synthetic 3x32x32 images, bf16 autocast,
    AdamW lr 1e-3, cross-entropy, ``zero_grad(set_to_none=True)``. ``cold_sm_clock_mhz`` comes
    from ``out_dir/gpu_log.csv`` (the sidecar run with ``run_dir=out_dir``) over minutes 0-5.

    D compares the median img/s in ``late_window_s`` with that in ``early_window_s`` (frozen
    defaults: minutes 40-60 over minutes 0-5 of a 3600 s run). Only the CPU test passes other
    windows, explicitly, to fit a sub-second run. If a window holds no sample, D cannot be
    computed: the baseline file is still written, with ``"D": null`` and an ``"error"`` string,
    so the hour that was measured is not lost, and the caller must treat that as a failure.
    ``timed_loop_s`` (the summed window durations) is recorded for the budget ledger.
    Existing outputs are never overwritten.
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
    timed_loop_s = 0.0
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
        w_dt = time.perf_counter() - w0
        timed_loop_s += w_dt
        rate = steps * batch / w_dt
        t_s.append(round(w0 - t0, 3))
        img_s.append(rate)
        log.append({"t_s": t_s[-1], "img_s": rate})
    end_utc = utc_now()

    try:
        cold = window_median(t_s, img_s, *early_window_s)
        late = window_median(t_s, img_s, *late_window_s)
        d = thermal_discount(t_s, img_s, early_window_s, late_window_s)
        error = None
    except ValueError as exc:
        cold = late = d = None
        error = str(exc)
    result = {
        "cold_img_s": cold,
        "late_img_s": late,
        "D": d,
        "error": error,
        "cold_sm_clock_mhz": cold_sm_clock_mhz(out_dir / "gpu_log.csv", start_utc, early_window_s),
        "driver": driver,
        "start_utc": start_utc,
        "end_utc": end_utc,
        "duration_s": duration_s,
        "window_s": window_s,
        "early_window_s": list(early_window_s),
        "late_window_s": list(late_window_s),
        "batch": batch,
        "n_windows": len(t_s),
        "timed_loop_s": timed_loop_s,
        "device": device.type,
    }
    atomic_write_json(json_path, result)
    return json.loads(json_path.read_text())  # the file's view (floats are rounded on write)


REBENCH_RUN_ID = "p1-rebench"
LEDGER_NOTE = "rebench: cuda_gpu_s = timed-loop seconds, no CUDA-event meter"


def charged_rebench(
    out_dir: Path,
    ledger: Path,
    *,
    device: torch.device,
    code_commit: str,
    driver_fn: Callable[[], str | None] = query_driver,
    device_check: Callable[[], None] = lambda: None,
    start_sidecar: Callable[[], Any] | None = None,
    rebench_fn: Callable[..., dict] = rebench,
    **rebench_kwargs: Any,
) -> dict:
    """Run :func:`rebench` and charge it to the budget ledger as ``row3/rebench``.

    * Setup is validated first, before the clock starts: outputs must not exist, the device
      check and the driver query must work. A setup failure charges nothing (no GPU was used).
    * The attempt number is 1 + the largest already ledgered for ``p1-rebench``, so a rerun
      after a failed attempt is a new row, never a ``DuplicateKeyError``.
    * SIGTERM (a queue kill) is turned into ``SystemExit`` so the charge below still runs.
    * ``cuda_gpu_s`` is the summed timed-loop seconds (there is no CUDA-event meter here); when
      the run died before returning, it falls back to the wall time. Both are said in ``note``.
    * A charge failure never masks the exception that ended the run: it is printed to stderr and
      re-raised only when the run itself succeeded.
    """
    out_dir = Path(out_dir)
    for name in (CSV_NAME, BASELINE_NAME):
        if (out_dir / name).exists():
            raise FileExistsError(
                f"{out_dir / name} exists; a measurement is never overwritten (move it aside)"
            )
    device_check()
    driver = driver_fn()
    attempt = next_attempt(ledger, REBENCH_RUN_ID)

    def _term(signum: int, frame: Any) -> None:
        raise SystemExit(128 + signum)

    try:
        previous = signal.signal(signal.SIGTERM, _term)
        installed = True
    except ValueError:  # not the main thread: the caller owns signal handling
        previous, installed = None, False

    def _restore_handler() -> None:
        # signal.signal returns None when the old handler was not set from Python: use SIG_DFL.
        if installed:
            signal.signal(signal.SIGTERM, signal.SIG_DFL if previous is None else previous)

    try:  # still setup: a sidecar that fails to start charges nothing, like the checks above
        sidecar = start_sidecar() if start_sidecar is not None else None
    except BaseException:
        _restore_handler()
        raise
    start_utc, t0 = utc_now(), time.monotonic()
    outcome, result, primary = "failed", None, None
    try:
        result = rebench_fn(out_dir, device=device, driver=driver, **rebench_kwargs)
        outcome = "done" if result["D"] is not None else "failed"
        return result
    except BaseException as exc:
        primary = exc
        outcome = "interrupted" if isinstance(exc, KeyboardInterrupt | SystemExit) else "failed"
        raise
    finally:
        try:  # stopping the sidecar must never skip the handler restore or the charge
            if sidecar is not None:
                sidecar.terminate()
                sidecar.wait()
        except (OSError, subprocess.SubprocessError) as stop_exc:
            print(f"sidecar stop failed: {stop_exc!r}", file=sys.stderr)
        finally:
            _restore_handler()
        wall_s = time.monotonic() - t0
        timed = result["timed_loop_s"] if result is not None else wall_s
        note = LEDGER_NOTE
        if result is not None and result["D"] is None:
            note += f"; D not computed: {result['error']}"
        if result is None:
            note += "; run ended before a result, cuda_gpu_s = wall_s"
        try:
            charge(
                ledger,
                run_id=REBENCH_RUN_ID,
                attempt=attempt,
                category="row3/rebench",
                wall_s=wall_s,
                cuda_gpu_s=timed,
                start_utc=start_utc,
                end_utc=utc_now(),
                outcome=outcome,
                code_commit=code_commit,
                note=note,
            )
        except Exception as charge_exc:
            print(
                f"BUDGET CHARGE FAILED for {REBENCH_RUN_ID} attempt {attempt}: {charge_exc!r}",
                file=sys.stderr,
            )
            if primary is None:
                raise
