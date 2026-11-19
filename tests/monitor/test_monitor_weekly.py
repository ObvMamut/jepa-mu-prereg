"""The weekly cadence report: thermal week, spent per category, projection, disk, scoop (plan
Task 24; digest D G-16, T-18; 05 §8.3, 06 §5.3; rulings §3).

Everything is fixtures: a synthetic ``gpu_log_all.csv``, a scratch ledger, an injected disk
state. Without ``--scoop`` the tool never calls ``fetch`` (no network in tests, rulings §3).
"""

import importlib.util
import json
import math
import urllib.parse
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fixtures.grid_root import grid_config, make_root

from jepa_mu.analysis import g3, scoop
from jepa_mu.analysis import results_io as rio
from jepa_mu.eval.protocol import LAYER
from jepa_mu.monitor import gpu_log, weekly
from jepa_mu.monitor.disk import DiskState
from jepa_mu.monitor.gpu_log import GPU_COLUMNS
from jepa_mu.runner import budget as budget_mod
from jepa_mu.runner import plan, smoke
from jepa_mu.runner.budget import CATEGORIES, Projection, charge
from jepa_mu.utils.log import CsvLog, encode_csv_line

REPO = Path(__file__).resolve().parents[2]
FIX = REPO / "tests" / "fixtures" / "scoop"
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
    assert tw.n_busy == 6 and tw.busy_h == pytest.approx(60.0 / 3600.0)  # the load behind it
    # the throttle count is gpu_log's own, shared with summarize's throttle_pct
    window = [r for r in weekly._rows(tmp_path / "all.csv") if r["utilization_gpu"] == "97"]
    assert gpu_log.throttled_count(window) == 2
    assert gpu_log.summarize(window)["throttle_pct"] == pytest.approx(100.0 * 2 / 6)


def test_thermal_week_empty_and_unusable_inputs(tmp_path):
    """No log, or no busy sample: NaN statistics and 0 throttle minutes; no cold clock in the
    baseline: derate NaN. A naive datetime is refused (the log is UTC)."""
    tw = weekly.thermal_week(tmp_path / "absent.csv", BASELINE, START, END)
    assert math.isnan(tw.median_c) and math.isnan(tw.p95_c) and math.isnan(tw.derate)
    assert tw.throttled_min == 0.0 and tw.n_busy == 0 and tw.busy_h == 0.0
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
        anchor_s0_p=0.0,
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

    # R5: a done final's GPU stage (0.1 h) is inside its row's 0.5 h, reported under row 13
    charge(budget, run_id="p2-forda-b1-jepa-s0", attempt=1, category="row4/ts-p", wall_s=1800.0,
           cuda_gpu_s=1000.0, start_utc=_ts(START), end_utc=_ts(START), outcome="done",
           code_commit="abcdef0")  # fmt: skip
    stage = root / "runs" / "p2-forda-b1-jepa-s0" / "eval"
    stage.mkdir(parents=True)
    (stage / "gpu_stage.json").write_text(json.dumps({"wall_s": 360.0}))
    rep = weekly.weekly(
        budget, log, BASELINE, now=END, projection=None, disk_check=disk_check, root=root
    )
    assert rep.thermal == weekly.thermal_week(log, BASELINE, START, END)
    assert (rep.start, rep.end) == (START, END)
    assert set(rep.spent) == set(CATEGORIES) and rep.spent["row2/smoke-pair"] == pytest.approx(1.0)
    assert rep.projection is None and rep.scoop is None
    assert rep.disk is state and seen == [root]
    assert rep.thermal_missing == {}
    assert rep.stage_h == pytest.approx(0.1) == budget_mod.gpu_stage_h(budget, root / "runs")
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
    assert "over 6 busy samples (0.02 h)" in text
    assert "of which GPU eval stages: 0.100 h (R5: reported under row 13" in text
    assert "no sweep this week" in text
    assert sorted(p.relative_to(root) for p in root.rglob("*")) == before  # it wrote nothing

    # --scoop sweeps today; --now re-renders a past week: both is a usage error, before any fetch
    with pytest.raises(SystemExit) as exc:
        tool.main(["--root", str(root), "--scoop", "--now", "2026-11-19T00:00:00Z"])
    assert exc.value.code == 2
    assert "use one or the other" in capsys.readouterr().err
    assert sorted(p.relative_to(root) for p in root.rglob("*")) == before


def _fetch(url: str) -> bytes:
    """The scoop fixtures, as ``tests/analysis/test_analysis_scoop.py`` serves them."""
    qs = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
    if "id_list" in qs:
        return (FIX / "id_list.xml").read_bytes()
    jepa = qs["search_query"][0].startswith('all:"JEPA"')
    return (FIX / ("q8.xml" if jepa else "q1.xml")).read_bytes()


def test_report_at_takes_the_weeks_latest_sweep(tmp_path):
    """Minor 5: ``report_at`` shows the latest saved sweep dated after ``now - 7 d`` (UTC date)
    and up to ``now``: a sweep on the boundary day belongs to the week before, never to two."""
    root = tmp_path / "root"
    sc = root / weekly.SCOOP
    state = DiskState("ok", 400 * 10**9, 1, "free 400.0 GB")
    for day in (12, 13, 15):
        scoop.sweep(sc, fetch=_fetch, sleep_s=0.0, now=datetime(2026, 11, day, 9, tzinfo=UTC))

    def pick(now: datetime):
        s = weekly.report_at(root, now=now, disk_check=lambda r: state).scoop
        return None if s is None else s.date.day

    assert pick(datetime(2026, 11, 19, 0, 0, tzinfo=UTC)) == 15  # (11-12, 11-19]: 13 and 15
    assert pick(datetime(2026, 11, 22, 0, 0, tzinfo=UTC)) is None  # (11-15, 11-22]: 15 is lo
    assert pick(datetime(2026, 11, 21, 23, 59, tzinfo=UTC)) == 15  # (11-14, 11-21]
    assert pick(datetime(2026, 11, 14, 0, 0, tzinfo=UTC)) == 13  # (11-07, 11-14]: 15 is later
    given = scoop.read_sweep(sc / "2026-11-12")
    assert weekly.report_at(root, now=END, scoop=given, disk_check=lambda r: state).scoop == given


# --------------------------------------------------------------------------- the grid projection

# One in-grid cell (forda__b1, both arms) and the two P6 anchors: 2 x 1 + 2 = 4 smoke shapes. P2
# also queues the cell's Arm R row, which trains nothing and so is no shape (R-T24e).
# A real phase starts with its sweep points (grid.py; R-T21b: a smoke base row takes no derived lr)
P2_IDS = (
    "p2-forda-b1-jepa-s0-lrA",
    "p2-forda-b1-sup-s0-lrA",
    "p2-forda-b1-jepa-s0",
    "p2-forda-b1-sup-s0",
    "p2-forda-b1-rand-s0",
)
P6_IDS = ("p6-cifar100-b1-jepa-s0", "p6-cifar100-b3-jepa-s0")
SMOKE_H = 4.0  # G3's projection of every P2-P6 smoke


def _cells_csv(root: Path) -> None:
    """The 26 pre-G3 cells as G3 publishes them (G-20); only forda__b1 is in the grid, so the
    other 23 have no runs. ``phase_projection`` reads ``domain`` only to tell the anchors."""
    cols = (
        "position,cell_id,domain,dataset,backbone,in_grid,planned_gpu_h_P,planned_gpu_h_S,"
        "planned_sweep_point_h_P,planned_sweep_point_h_S,planned_eval_ckpt_h,planned_att_h"
    )
    lines = [cols]
    for i, cid in enumerate(sorted(plan.GRID_CELLS_PRE_G3, key=str.encode)):
        ds, bb = cid.split("__")
        dom = "anchor" if cid in plan.GRID_ANCHORS else "ts"
        lines.append(f"{i},{cid},{dom},{ds},{bb},{str(cid == 'forda__b1').lower()},5,4,1,1,0.1,0.2")
    (root / "results" / "cells.csv").write_text("\n".join(lines) + "\n")


def _queue(path: Path, run_ids: tuple[str, ...]) -> None:
    lines = ["order,run_id,kind,depends_on,max_resumes,budget_category"]
    for i, rid in enumerate(run_ids):
        r = plan.parse_run_id(rid)
        kind = "anchor" if r.phase == "p6" else "rand" if r.arm == "rand" else "final"
        cat = budget_mod.category_for(
            kind, r.arm, "anchor" if kind == "anchor" else "ts", r.dataset
        )
        lines.append(f"{i},{rid},train,,3,{cat}")
    path.write_text("\n".join(lines) + "\n")


def _grid_root(tmp_path: Path) -> Path:
    """A scratch root after G3: cells.csv, g3.json, the grid configs and the five queues."""
    root = make_root(tmp_path / "root")
    _cells_csv(root)
    for rid in (*P2_IDS, *P6_IDS):
        grid_config(root, rid)
    qdir = root / "configs" / "queues"
    qdir.mkdir()
    for phase in ("p2", "p3", "p4", "p5", "p6"):
        _queue(qdir / f"{phase}a.csv", {"p2": P2_IDS, "p6": P6_IDS}.get(phase, ()))
    (root / "results" / "g3").mkdir()
    (root / weekly.G3_JSON).write_bytes(g3.g3_json_bytes(_g3_record()))
    return root


def _g3_record() -> g3.G3Result:
    def cell(cid: str) -> g3.G3Cell:
        anchor = cid in plan.GRID_ANCHORS
        return g3.G3Cell(cid, not anchor, 1000, 200, 256, 0 if anchor else 256,
                         5.0, 0.0 if anchor else 4.0, 1.0, 1.0, 0.1, 0.2)  # fmt: skip

    return g3.G3Result(
        rows=(g3.G3Row("L0-A", 100.0, 120.0, True),),
        choice="L0-A",
        sweep_points=3,
        dropped=None,
        swaps={},
        cells=tuple(cell(c) for c in ("cifar100__b1", "cifar100__b3", "forda__b1")),
        caps={},
        one_class_domains=(),
        h2_domains_max=4,
        d_factor=0.85,
        tab=(),
        longest_epoch_s=100.0,
        smoke_h=SMOKE_H,
        sc=g3.ScRecord(
            candidate="sc35",
            s_priced_by="epoch",
            s_per_epoch={f"{b}/{a}": 150.0 for b in plan.BACKBONES for a in g3.ARMS},
            block_h=40.0,
            test_i_h=100.0,
            grid_total_h=120.0,
        ),
    )


def _smoke_result(root: Path, phase: str, passed, device="cuda") -> None:
    d = root / "results" / "smoke"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{phase}.json").write_text(json.dumps({"phase": phase, "device": device, "pass": passed}))


def test_grid_projection_smoke_term_per_phase(tmp_path):
    """R-T24a: the projection's smoke term is G3's smoke_h for the P2-P6 smokes not yet passed,
    by shape count (P2 2 of 4, P6 2 of 4); a passed smoke is in ``spent`` and never added again."""
    root = _grid_root(tmp_path)
    runs = root / "runs"
    # R-T24e: P2's Arm R row is no shape, so the queues still hold the 2n + 2 = 4 G3 priced.
    assert smoke.smoke_shapes("p2", root=root) == [("forda", "b1", "jepa"), ("forda", "b1", "sup")]
    proj = weekly.grid_projection(root, runs)
    assert proj.remaining["smoke"] == SMOKE_H  # nothing smoked yet: all of it
    assert proj.spent == 0.0
    # P2's smoke passed (1.5 h ledgered): only P3-P6's share remains, so it is counted once
    charge(root / weekly.BUDGET_CSV, run_id="p2-smoke", attempt=1, category="reserve/phase-smoke",
           wall_s=1.5 * 3600, cuda_gpu_s=3000.0, start_utc=_ts(START), end_utc=_ts(START),
           outcome="done", code_commit="abcdef0")  # fmt: skip
    _smoke_result(root, "p2", True)
    proj = weekly.grid_projection(root, runs)
    assert proj.spent == pytest.approx(1.5)
    assert proj.remaining["smoke"] == pytest.approx(SMOKE_H * 2 / 4)
    # P6's smoke failed: still to run (its attempts stay in spent)
    _smoke_result(root, "p6", False)
    assert weekly.grid_projection(root, runs).remaining["smoke"] == pytest.approx(2.0)
    _smoke_result(root, "p6", True)
    assert weekly.grid_projection(root, runs).remaining["smoke"] == 0.0
    assert g3.remaining_smoke_h(SMOKE_H, 1, root=root) == 0.0

    # The report reads the same root: the tools have no override (X0.2).
    rep = weekly.report_at(root, now=END, disk_check=lambda r: DiskState("ok", 1, 1, "ok"))
    assert rep.projection == weekly.grid_projection(root, runs)

    # Refusals: a non-boolean pass; queues whose shapes are not the 2n + 2 G3 priced.
    _smoke_result(root, "p3", "yes")
    with pytest.raises(ValueError, match="not a boolean"):
        weekly.grid_projection(root, runs)
    (root / "results" / "smoke" / "p3.json").unlink()
    with pytest.raises(ValueError, match=r"hold 4 smoke shapes .* priced 6"):
        g3.remaining_smoke_h(SMOKE_H, 2, root=root)
    (root / "configs" / "queues" / "p4a.csv").unlink()
    with pytest.raises(FileNotFoundError, match="p4a.csv"):
        weekly.grid_projection(root, runs)


def test_gate_block_phase_prints_the_disk_projection(tmp_path, capsys):
    """Review I2 (F2a): ``tools/gate_block.py phase`` adds the disk projection to the gate,
    over every grid queue under the root. Nothing has finished here, so every class is T26's
    estimate, scaled by the repository's param report, and the line says so."""
    root = _grid_root(tmp_path)
    interim = tmp_path / "interim.md"
    interim.write_text("READ-ONLY INTERIM\n")
    spec = importlib.util.spec_from_file_location("tool_gate", REPO / "tools" / "gate_block.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    argv = ["phase", "p2", "--interim", str(interim), "--root", str(root)]
    assert tool.main([*argv, "--runs-root", str(root / "runs")]) == 0
    out = capsys.readouterr().out
    assert "disk projection (estimated): usage " in out
    assert f"for {len(P2_IDS) + len(P6_IDS)} remaining runs" in out
    assert "`b3` P final continuing: 1 remaining" in out  # the b3 anchor, seed 0


def test_only_a_cuda_smoke_counts_as_smoked(tmp_path):
    """R-T24g: a CPU smoke charges nothing (the smoke ledgers only its CUDA attempts), so a
    passed CPU smoke leaves the phase's share of smoke_h still to run; a device that is neither
    is refused, as a non-boolean pass is."""
    root = _grid_root(tmp_path)
    _smoke_result(root, "p2", True, device="cpu")
    assert not g3.phase_smoked("p2", root=root)
    assert weekly.grid_projection(root, root / "runs").remaining["smoke"] == SMOKE_H
    _smoke_result(root, "p2", True, device="cuda")
    assert g3.phase_smoked("p2", root=root)
    assert weekly.grid_projection(root, root / "runs").remaining["smoke"] == pytest.approx(2.0)
    _smoke_result(root, "p2", True, device="gpu")
    with pytest.raises(ValueError, match="'device' is 'gpu'"):
        g3.phase_smoked("p2", root=root)
