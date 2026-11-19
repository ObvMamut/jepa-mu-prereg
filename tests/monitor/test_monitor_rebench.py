"""Thermal re-bench (plan Task 13), CPU twin only: no CUDA, tiny sizes."""

import ast
import csv
import inspect
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
from torch import nn

from jepa_mu.monitor import rebench
from jepa_mu.runner import budget
from jepa_mu.runner.budget import BUDGET_COLUMNS
from jepa_mu.utils.store import DuplicateKeyError, LockedCsv

REPO = Path(__file__).resolve().parents[2]
CPU = torch.device("cpu")


def _tiny():
    return rebench.tiny_vit(dim=24, depth=1, heads=3)


def _kw(duration_s: float, **extra) -> dict:
    return {
        "duration_s": duration_s,
        "window_s": 0.02,
        "device": CPU,
        "batch": 8,
        "warmup_steps": 1,
        "model_fn": _tiny,
        # a 0.6 s run: the frozen minutes-0-5 / 40-60 windows scaled by 1/6000, stated explicitly
        "early_window_s": (0.0, 0.2),
        "late_window_s": (0.4, 0.6),
        **extra,
    }


def test_rebench_cpu_short(tmp_path):
    out = rebench.rebench(tmp_path, **_kw(0.6))
    rows = list(csv.DictReader((tmp_path / "thermal_rebench.csv").open()))
    assert len(rows) >= 3 and tuple(rows[0]) == ("t_s", "img_s")
    assert float(rows[0]["t_s"]) == 0.0 and all(float(r["img_s"]) > 0 for r in rows)
    t = [float(r["t_s"]) for r in rows]
    assert sum(1 for x in t if x < 0.2) >= 3 and sum(1 for x in t if x >= 0.4) >= 3
    base = json.loads((tmp_path / "thermal_baseline.json").read_text())
    assert base == out
    assert 0 < base["D"] <= 1.0 and base["error"] is None
    keys = {"cold_img_s", "late_img_s", "D", "cold_sm_clock_mhz", "driver", "start_utc", "end_utc"}
    assert keys <= set(base)
    assert base["duration_s"] == 0.6
    assert base["early_window_s"] == [0.0, 0.2] and base["late_window_s"] == [0.4, 0.6]
    assert 0 < base["timed_loop_s"] <= base["duration_s"] + 0.5
    assert base["cold_sm_clock_mhz"] is None  # no sidecar log beside it
    assert base["start_utc"].endswith("Z") and base["end_utc"].endswith("Z")


def test_rebench_defaults_are_the_frozen_windows():
    sig = inspect.signature(rebench.rebench).parameters
    assert tuple(sig["early_window_s"].default) == (0, 300)
    assert tuple(sig["late_window_s"].default) == (2400, 3600)
    assert sig["duration_s"].default == 3600


def test_rebench_d_not_computable_still_writes_baseline(tmp_path):
    out = rebench.rebench(tmp_path, **_kw(0.2, late_window_s=(100.0, 200.0)))  # no such samples
    assert out["D"] is None and "window" in out["error"]
    base = json.loads((tmp_path / "thermal_baseline.json").read_text())
    assert base["D"] is None and base["error"] and base["n_windows"] >= 1
    assert (tmp_path / "thermal_rebench.csv").exists()


def test_rebench_refuses_to_overwrite(tmp_path):
    rebench.rebench(tmp_path, **_kw(0.2))
    with pytest.raises(FileExistsError):
        rebench.rebench(tmp_path, **_kw(0.2))


# --------------------------------------------------------------------------- charged_rebench


class _Sidecar:
    terminated = waited = False

    def terminate(self):
        self.terminated = True

    def wait(self):
        self.waited = True


def _ok_result(**kw):
    return {"D": 0.9, "error": None, "timed_loop_s": 3590.0, **kw}


def _fake_rebench(result=None, exc=None, calls=None):
    def fn(out_dir, **kw):
        if calls is not None:
            calls.append(kw)
        if exc is not None:
            raise exc
        return result if result is not None else _ok_result()

    return fn


def _run(tmp_path, ledger, **kw):
    args = {"device": CPU, "code_commit": "abc", "driver_fn": lambda: "595.1", **kw}
    return rebench.charged_rebench(tmp_path / "out", ledger, **args)


def _rows(ledger):
    return LockedCsv(ledger, BUDGET_COLUMNS, key=("run_id", "attempt")).read()


def _raise(exc):
    def fn():
        raise exc

    return fn


def test_charged_rebench_charges_attempt_one(tmp_path):
    ledger, calls, sc = tmp_path / "budget.csv", [], _Sidecar()
    out = _run(tmp_path, ledger, rebench_fn=_fake_rebench(calls=calls), start_sidecar=lambda: sc)
    assert out["D"] == 0.9 and calls[0]["driver"] == "595.1"
    (row,) = _rows(ledger)
    assert (row["run_id"], row["attempt"], row["category"]) == ("p1-rebench", "1", "row3/rebench")
    assert row["outcome"] == "done" and float(row["cuda_gpu_s"]) == 3590.0
    assert "no CUDA-event meter" in row["note"]
    assert sc.terminated and sc.waited


def test_next_attempt_after_existing_row(tmp_path):
    ledger = tmp_path / "budget.csv"
    for attempt in (1, 2):
        budget.charge(
            ledger,
            run_id="p1-rebench",
            attempt=attempt,
            category="row3/rebench",
            wall_s=1.0,
            cuda_gpu_s=1.0,
            start_utc="2026-11-20T00:00:00.000Z",
            end_utc="2026-11-20T00:00:01.000Z",
            outcome="failed",
            code_commit="abc",
        )
    assert budget.next_attempt(ledger, "p1-rebench") == 3
    assert budget.next_attempt(ledger, "other") == 1
    _run(tmp_path, ledger, rebench_fn=_fake_rebench())
    assert [r["attempt"] for r in _rows(ledger)] == ["1", "2", "3"]


@pytest.mark.parametrize("what", ["outputs_exist", "driver_fails", "device_fails"])
def test_setup_failure_charges_nothing(tmp_path, what):
    ledger, calls = tmp_path / "budget.csv", []
    kw = {"rebench_fn": _fake_rebench(calls=calls)}
    if what == "outputs_exist":
        (tmp_path / "out").mkdir()
        (tmp_path / "out" / "thermal_baseline.json").write_text("{}")
    elif what == "driver_fails":
        kw["driver_fn"] = _raise(RuntimeError("no nvidia-smi"))
    else:
        kw["device_check"] = _raise(SystemExit("CUDA is not available"))
    with pytest.raises((FileExistsError, RuntimeError, SystemExit)):
        _run(tmp_path, ledger, **kw)
    assert _rows(ledger) == [] and calls == []


def test_rerun_after_failed_attempt_charges_attempt_two(tmp_path):
    ledger = tmp_path / "budget.csv"
    with pytest.raises(RuntimeError, match="boom"):
        _run(tmp_path, ledger, rebench_fn=_fake_rebench(exc=RuntimeError("boom")))
    _run(tmp_path, ledger, rebench_fn=_fake_rebench())
    rows = _rows(ledger)
    assert [(r["attempt"], r["outcome"]) for r in rows] == [("1", "failed"), ("2", "done")]
    assert "cuda_gpu_s = wall_s" in rows[0]["note"]


def test_d_none_is_a_failed_attempt(tmp_path):
    ledger = tmp_path / "budget.csv"
    res = _ok_result(D=None, error="no samples in the window [2400, 3600) s")
    out = _run(tmp_path, ledger, rebench_fn=_fake_rebench(result=res))
    assert out["D"] is None
    (row,) = _rows(ledger)
    assert row["outcome"] == "failed" and "D not computed" in row["note"]


def test_interrupt_is_charged_as_interrupted(tmp_path):
    ledger = tmp_path / "budget.csv"
    with pytest.raises(SystemExit):
        _run(tmp_path, ledger, rebench_fn=_fake_rebench(exc=SystemExit(143)))
    (row,) = _rows(ledger)
    assert row["outcome"] == "interrupted"


def test_sigterm_during_run_is_charged(tmp_path):
    ledger = tmp_path / "budget.csv"
    before = signal.getsignal(signal.SIGTERM)

    def killed(out_dir, **kw):
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(1)  # the handler raises before this returns

    with pytest.raises(SystemExit):
        _run(tmp_path, ledger, rebench_fn=killed)
    (row,) = _rows(ledger)
    assert row["outcome"] == "interrupted"
    assert signal.getsignal(signal.SIGTERM) == before


def test_sidecar_start_failure_charges_nothing_and_restores_handler(tmp_path):
    ledger, calls = tmp_path / "budget.csv", []
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(OSError, match="no nvidia-smi"):
        _run(
            tmp_path,
            ledger,
            rebench_fn=_fake_rebench(calls=calls),
            start_sidecar=_raise(OSError("no nvidia-smi")),
        )
    assert _rows(ledger) == [] and calls == []
    assert signal.getsignal(signal.SIGTERM) == before


def test_sidecar_stop_failure_still_charges_and_restores_handler(tmp_path, capsys):
    class _Stuck(_Sidecar):
        def wait(self):
            raise subprocess.TimeoutExpired("nvidia-smi", 5)

    ledger = tmp_path / "budget.csv"
    before = signal.getsignal(signal.SIGTERM)
    out = _run(tmp_path, ledger, rebench_fn=_fake_rebench(), start_sidecar=_Stuck)
    assert out["D"] == 0.9
    (row,) = _rows(ledger)
    assert row["outcome"] == "done"
    assert signal.getsignal(signal.SIGTERM) == before
    assert "sidecar stop failed" in capsys.readouterr().err


def test_charge_failure_does_not_mask_the_run_exception(tmp_path, monkeypatch, capsys):
    def bad_charge(*a, **kw):
        raise DuplicateKeyError("conflict")

    monkeypatch.setattr(rebench, "charge", bad_charge)
    with pytest.raises(RuntimeError, match="boom"):  # the primary exception survives
        _run(tmp_path, tmp_path / "b.csv", rebench_fn=_fake_rebench(exc=RuntimeError("boom")))
    assert "BUDGET CHARGE FAILED" in capsys.readouterr().err
    with pytest.raises(DuplicateKeyError):  # a successful run with an unledgered charge is loud
        _run(tmp_path, tmp_path / "b.csv", rebench_fn=_fake_rebench())


# --------------------------------------------------------------------------- the rest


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


def _class_node(path: Path, name: str) -> ast.ClassDef:
    tree = ast.parse(path.read_text())
    return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)


@pytest.mark.filterwarnings(f"ignore:{rebench._NESTED_TENSOR_NOTICE}:UserWarning")
def test_tiny_vit_matches_bench():
    """bench_gpu.py asserts CUDA at import, so its TinyViT is read with ast, never imported."""
    bench = REPO / "tools" / "bench_gpu.py"
    node = _class_node(bench, "TinyViT")
    mine_node = _class_node(Path(inspect.getsourcefile(rebench)), "TinyViT")
    assert ast.dump(mine_node) == ast.dump(node)  # verbatim apart from comments and layout
    ns = {"nn": nn, "torch": torch}
    exec(ast.get_source_segment(bench.read_text(), node), ns)  # noqa: S102 - committed source
    ref = sum(p.numel() for p in ns["TinyViT"]().parameters())
    mine = rebench.tiny_vit()
    assert sum(p.numel() for p in mine.parameters()) == ref
    assert mine(torch.zeros(2, 3, 32, 32)).shape == (2, 10)


def test_tool_refuses_without_confirm(tmp_path):
    tool = str(REPO / "tools" / "thermal_rebench.py")
    r = subprocess.run(
        [sys.executable, tool, "--out-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert r.returncode == 2 and "--i-confirm-gpu" in r.stderr
    assert not list(tmp_path.iterdir())


def test_tool_does_not_expose_duration_or_windows():
    r = subprocess.run(
        [sys.executable, str(REPO / "tools" / "thermal_rebench.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert r.returncode == 0
    for opt in ("--duration-s", "--window-s", "--early", "--late"):
        assert opt not in r.stdout
