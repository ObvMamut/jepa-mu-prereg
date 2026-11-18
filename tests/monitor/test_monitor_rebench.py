"""Thermal re-bench (plan Task 13), CPU twin only: no CUDA, tiny sizes."""

import ast
import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from jepa_mu.monitor import rebench

REPO = Path(__file__).resolve().parents[2]
CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def _no_cuda_context(monkeypatch):
    """``Optimizer.step`` probes ``torch.cuda.is_current_stream_capturing()`` whenever a GPU is
    visible, which creates a CUDA context. Phase 2 runs no CUDA, and a live context would break
    ``test_process_flags`` ("CUDA not initialized") later in the session, so hide the GPU."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _tiny():
    return rebench.tiny_vit(dim=24, depth=1, heads=3)


def _kw(duration_s: float) -> dict:
    return {
        "duration_s": duration_s,
        "window_s": 0.1,
        "device": CPU,
        "batch": 8,
        "warmup_steps": 1,
        "model_fn": _tiny,
    }


def test_rebench_cpu_short(tmp_path):
    out = rebench.rebench(tmp_path, **_kw(0.5))
    rows = list(csv.DictReader((tmp_path / "thermal_rebench.csv").open()))
    assert len(rows) >= 3 and tuple(rows[0]) == ("t_s", "img_s")
    assert float(rows[0]["t_s"]) == 0.0 and all(float(r["img_s"]) > 0 for r in rows)
    base = json.loads((tmp_path / "thermal_baseline.json").read_text())
    assert base == out
    assert 0 < base["D"] <= 1.0
    keys = {"cold_img_s", "late_img_s", "D", "cold_sm_clock_mhz", "driver", "start_utc", "end_utc"}
    assert keys <= set(base)
    assert base["cold_sm_clock_mhz"] is None  # no sidecar log beside it
    assert base["start_utc"].endswith("Z") and base["end_utc"].endswith("Z")


def test_rebench_refuses_to_overwrite(tmp_path):
    rebench.rebench(tmp_path, **_kw(0.3))
    with pytest.raises(FileExistsError):
        rebench.rebench(tmp_path, **_kw(0.3))


def test_cold_clock_from_sidecar_rows(tmp_path):
    rows = [  # minutes 0-5 of the bench = the first 300 s after start
        ("2026-11-19T10:00:00.000Z", 1700),
        ("2026-11-19T10:02:00.000Z", 1600),
        ("2026-11-19T10:04:50.000Z", 1650),
        ("2026-11-19T10:06:00.000Z", 900),  # after minute 5: ignored
    ]
    with (tmp_path / "gpu_log.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp_utc", "clocks_sm_mhz"])
        w.writerows(rows)
    start = "2026-11-19T10:00:00.000Z"
    assert rebench.cold_sm_clock_mhz(tmp_path / "gpu_log.csv", start) == 1650
    assert rebench.cold_sm_clock_mhz(tmp_path / "missing.csv", start) is None


def test_tiny_vit_matches_bench():
    """bench_gpu.py asserts CUDA at import, so its TinyViT is read with ast, never imported."""
    src = (REPO / "tools" / "bench_gpu.py").read_text()
    node = next(
        n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "TinyViT"
    )
    ns = {"nn": nn, "torch": torch}
    exec(ast.get_source_segment(src, node), ns)  # noqa: S102 - our own committed source
    ref = sum(p.numel() for p in ns["TinyViT"]().parameters())
    mine = rebench.tiny_vit()
    assert sum(p.numel() for p in mine.parameters()) == ref
    assert mine(torch.zeros(2, 3, 32, 32)).shape == (2, 10)


def test_tool_refuses_without_confirm(tmp_path):
    r = subprocess.run(
        [sys.executable, str(REPO / "tools" / "thermal_rebench.py"), "--out-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert r.returncode == 2 and "--i-confirm-gpu" in r.stderr
    assert not list(tmp_path.iterdir())
