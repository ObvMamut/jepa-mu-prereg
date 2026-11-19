"""The weekly cadence report: thermal week, spent per category, projection, disk, scoop (plan
Task 24; digest D G-16, T-18; 05 §8.3, 06 §5.3; rulings §3).

Everything is fixtures: a synthetic ``gpu_log_all.csv``, a scratch ledger, an injected disk
state. Without ``--scoop`` the tool never calls ``fetch`` (no network in tests, rulings §3).
"""

import importlib.util
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from jepa_mu.analysis import results_io as rio
from jepa_mu.analysis import scoop
from jepa_mu.eval.protocol import LAYER
from jepa_mu.monitor import weekly
from jepa_mu.monitor.disk import DiskState
from jepa_mu.monitor.gpu_log import GPU_COLUMNS
from jepa_mu.runner import plan
from jepa_mu.runner.budget import CATEGORIES, Projection, charge
from jepa_mu.utils.log import CsvLog, encode_csv_line

REPO = Path(__file__).resolve().parents[2]
START = datetime(2026, 11, 12, tzinfo=UTC)
END = START + timedelta(days=7)
BASELINE = {"D": 0.9, "cold_sm_clock_mhz": 1800}


def _ts(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}Z"


def _sample(t, *, temp, util, clock=1500, sw=0, hw=0, run_id="p2-forda-b1-jepa-s0"):
    return {
        "run_id": run_id,
        "timestamp_utc": _ts(t),
        "temperature_gpu": temp,
        "utilization_gpu": util,
        "power_draw_w": 41.5,
        "clocks_sm_mhz": clock,
        "event_reasons_active": "0x0000000000000000",
        "sw_thermal_slowdown": sw,
        "hw_thermal_slowdown": hw,
        "memory_used_mib": 1200,
        "ac_online": 1,
    }


def _gpu_log(path: Path, start: datetime = START, end: datetime = END) -> Path:
    """T-18's week: six busy samples at [60, 70, 80, 80, 85, 90] C and 1500 MHz, two of them
    throttled (one sw, one hw); idle and unreadable samples, and samples outside [start, end)."""
    log = CsvLog(path, ("run_id", *GPU_COLUMNS))
    t0 = start + timedelta(hours=1)
    for i, temp in enumerate((60, 70, 80, 80, 85, 90)):
        log.append(
            _sample(
                t0 + timedelta(seconds=10 * i), temp=temp, util=97, sw=int(i == 2), hw=int(i == 5)
            )
        )
    # idle (< 50 % utilization): not busy, so neither its temperature nor its throttle counts
    log.append(_sample(t0 + timedelta(seconds=60), temp=45, util=12, clock=210, hw=1))
    log.append(_sample(t0 + timedelta(seconds=70), temp=46, util="", clock="", sw=""))  # [N/A]
    # outside the window: just before start, and exactly at end (the window is half-open)
    log.append(_sample(start - timedelta(seconds=10), temp=99, util=99, clock=900, hw=1))
    log.append(_sample(end, temp=99, util=99, clock=900, hw=1))
    return path


def test_thermal_week_t18(tmp_path):
    """D T-18: median 80.0, p95 (linear) 88.75, two throttled 10 s samples = 0.3333 min, clock
    1500 / cold 1800 = derate 0.8333 (tolerance: float rounding only)."""
    tw = weekly.thermal_week(_gpu_log(tmp_path / "all.csv"), BASELINE, START, END)
    assert tw.median_c == 80.0
    assert tw.p95_c == pytest.approx(88.75, abs=1e-12)
    assert tw.throttled_min == pytest.approx(20.0 / 60.0, abs=1e-12)
    assert round(tw.throttled_min, 4) == 0.3333
    assert tw.derate == pytest.approx(1500 / 1800, abs=1e-12)
    assert round(tw.derate, 4) == 0.8333


def test_thermal_week_empty_and_unusable_inputs(tmp_path):
    """No log, or no busy sample: NaN statistics and 0 throttle minutes; no cold clock in the
    baseline: derate NaN. A naive datetime is refused (the log is UTC)."""
    tw = weekly.thermal_week(tmp_path / "absent.csv", BASELINE, START, END)
    assert math.isnan(tw.median_c) and math.isnan(tw.p95_c) and math.isnan(tw.derate)
    assert tw.throttled_min == 0.0
    log = _gpu_log(tmp_path / "all.csv")
    later = END + timedelta(days=30)
    tw = weekly.thermal_week(log, BASELINE, later, later + timedelta(days=7))
    assert math.isnan(tw.median_c) and tw.throttled_min == 0.0
    tw = weekly.thermal_week(log, {"D": 0.9, "cold_sm_clock_mhz": None}, START, END)
    assert tw.median_c == 80.0 and math.isnan(tw.derate)
    with pytest.raises(ValueError, match="timezone"):
        weekly.thermal_week(log, BASELINE, START.replace(tzinfo=None), END)


def _ledger(path: Path) -> Path:
    for rid, att, cat, wall in (
        ("p1-forda-b1-jepa-s0", 1, "row1/timing", 1800.0),
        ("p1-forda-b1-jepa-s0", 2, "row1/timing", 900.0),
        ("p1-smoke-x", 1, "row2/smoke-pair", 3600.0),
        ("p2-forda-b1-jepa-s0-lrA", 1, "reserve/tuning", 720.0),
    ):
        charge(path, run_id=rid, attempt=att, category=cat, wall_s=wall, cuda_gpu_s=wall / 2,
               start_utc=_ts(START), end_utc=_ts(START), outcome="done", code_commit="abcdef0")  # fmt: skip
    return path


def test_spent_by_category_every_key(tmp_path):
    spent = weekly.spent_by_category(_ledger(tmp_path / "budget.csv"))
    assert set(spent) == set(CATEGORIES)
    assert spent["row1/timing"] == pytest.approx(0.75)
    assert spent["row2/smoke-pair"] == pytest.approx(1.0)
    assert spent["reserve/tuning"] == pytest.approx(0.2)
    assert (
        sum(
            v
            for k, v in spent.items()
            if k not in ("row1/timing", "row2/smoke-pair", "reserve/tuning")
        )
        == 0.0
    )
    assert weekly.spent_by_category(tmp_path / "none.csv") == dict.fromkeys(CATEGORIES, 0.0)


def _row(run_id, endpoint, *, thermal: bool):
    """One valid kNN results row (no val rows needed) with or without its thermal cells."""
    run = plan.parse_run_id(run_id)
    row = {
        "timestamp_utc": "2026-11-19T01:02:03.456Z",
        "phase": run.phase,
        "run_id": run_id,
        "cell_id": run.cell_id,
        "domain": "ts",
        "dataset": run.dataset,
        "backbone": run.backbone,
        "arm": run.arm,
        "train_seed": str(run.seed),
        "endpoint": endpoint,
        "probe_seed": "-1",
        "layer": LAYER,
        "checkpoint": "primary",
        "metric": "top1_acc",
        "value": repr(0.5),
        "n_test": "1320",
        "epochs_trained": "87",
        "stopped_by": "plateau",
        "train_gpu_h": repr(0.4321),
        "peak_vram_gib": repr(1.23) if thermal else "",
        "throttle_pct": repr(0.0) if thermal else "",
        "median_sm_clock_mhz": "1740" if thermal else "",
        "rank_slope_e1": repr(0.0125),
        "rankme_final": repr(55.5),
        "rankme_c_final": repr(50.25),
        "realized_unstable_count": "3",
        "config_hash": "0123456789ab",
        "code_commit": "abcdef0",
        "env_fingerprint": "ba9876543210",
        "status": "ok",
        "note": "",
        "probe_lr": "",
    }
    if run.arm != "jepa":
        row.update(dict.fromkeys(rio.MEDIATOR_COLUMNS, ""))
    if run.arm == "rand":
        row.update(stopped_by="", epochs_trained="0", train_gpu_h=repr(0.0))
    row["row_id"] = rio.row_id(row)
    return [row[c] for c in rio.COLUMNS]


def _summary(runs: Path, run_id: str, device: str) -> None:
    (runs / run_id).mkdir(parents=True)
    (runs / run_id / "train_summary.json").write_text(json.dumps({"device": device}))


def test_thermal_missing_counts_cuda_trained_rows(tmp_path):
    """Controller note: the CUDA training rows whose thermal block was None (empty cells). Arm R
    is exempt (it trains nothing, Task 17); a CPU run has no GPU to report."""
    runs, results = tmp_path / "runs", tmp_path / "results.csv"
    cells = [
        ("p2-forda-b1-jepa-s1", "cuda", False),  # counted: 3 rows
        ("p2-forda-b1-jepa-s2", "cuda", True),  # has its thermal cells
        ("p2-forda-b1-sup-s0", "cpu", False),  # CPU: no GPU, not a gap
        ("p2-forda-b1-rand-s0", "cuda", False),  # Arm R: exempt
    ]
    lines = [encode_csv_line(rio.COLUMNS)]
    for rid, device, thermal in cells:
        _summary(runs, rid, device)
        lines += [encode_csv_line(_row(rid, e, thermal=thermal)) for e in rio.KNN_ENDPOINTS]
    results.write_bytes(b"".join(lines))
    assert len(rio.read_results(results)) == 12  # the rows are valid
    assert weekly.thermal_missing(results, runs) == {"p2-forda-b1-jepa-s1": 3}
    assert weekly.thermal_missing(tmp_path / "absent.csv", runs) == {}
    (runs / "p2-forda-b1-jepa-s1" / "train_summary.json").unlink()
    with pytest.raises(FileNotFoundError, match="p2-forda-b1-jepa-s1"):
        weekly.thermal_missing(results, runs)


def _proj() -> Projection:
    return Projection(
        spent=12.0,
        remaining={"P": 100.0, "S": 50.0, "eval": 3.0, "smoke": 1.0},
        total=166.0,
        ratios={"P": 1.0, "S": 1.0, "eval": 1.0, "P_s0": 1.0, "P_s12": 1.0},
        remaining_s0_p=20.0,
        ladder_basis={1: 15.0, 2: 2.0, 4: 0.0},
        ladder_eval_basis={1: 0.2, 3: 0.4},
    )


def test_weekly_report_scope(tmp_path, monkeypatch, capsys):
    """D G-16: the thermal block over [now - 7 d, now), one spent value per category, the
    projection as given (None before G3), the injected disk state, no scoop unless given; and the
    tool without --scoop never calls fetch."""
    root = tmp_path / "root"
    (root / "results" / "p1").mkdir(parents=True)
    (root / "results" / "p1" / "thermal_baseline.json").write_text(json.dumps(BASELINE))
    budget = _ledger(root / "results" / "budget.csv")
    log = _gpu_log(root / "results" / "gpu_log_all.csv")
    state = DiskState("warn", 15 * 10**9, 40 * 10**9, "free 15.0 GB < 20.0 GB")
    seen = []

    def disk_check(r):
        seen.append(r)
        return state

    rep = weekly.weekly(
        budget, log, BASELINE, now=END, projection=None, disk_check=disk_check, root=root
    )
    assert rep.thermal == weekly.thermal_week(log, BASELINE, START, END)
    assert (rep.start, rep.end) == (START, END)
    assert set(rep.spent) == set(CATEGORIES) and rep.spent["row2/smoke-pair"] == pytest.approx(1.0)
    assert rep.projection is None and rep.scoop is None
    assert rep.disk is state and seen == [root]
    assert rep.thermal_missing == {}
    proj = _proj()
    rep = weekly.weekly(
        budget, log, BASELINE, now=END, projection=proj, disk_check=disk_check, root=root
    )
    assert rep.projection is proj

    # Before G3 (no results/cells.csv) there is no projection to compute.
    assert weekly.grid_projection(root, root / "runs") is None

    # The tool, without --scoop: fetch is never called (it would raise here).
    def no_network(url):
        raise AssertionError(f"fetch called without --scoop: {url}")

    spec = importlib.util.spec_from_file_location("tool_weekly", REPO / "tools" / "weekly.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    monkeypatch.setattr(scoop, "http_fetch", no_network)
    before = sorted(p.relative_to(root) for p in root.rglob("*"))
    assert tool.main(["--root", str(root), "--now", "2026-11-19T00:00:00Z"]) == 0
    text = capsys.readouterr().out
    assert "Weekly summary" in text and "TODO(user)" in text
    assert "80.0" in text and "88.75" in text and "0.8333" in text
    assert "no sweep this week" in text
    assert sorted(p.relative_to(root) for p in root.rglob("*")) == before  # it wrote nothing
