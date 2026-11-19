"""Sweep LR selection, cap_S and the derived layer's records (plan Task 15).

Spec: digest C G-3 (RD-C3), G-4 (RD-C4), G-8, G-9, G-10, §6 items 10-11; digest D G-11, G-12;
controller ruling X9; plan R3, R11, R12, R20, R21.

The selection picks every grid final's LR, so its pinned cases are C §6 item 11's verbatim, and
cap_S's are C §6 item 10's. Every test runs on a scratch ``--root`` (``fixtures.grid_root``) and
scratch run directories: the point records, P-final summaries and train logs are fixtures in the
formats Task 27's CPU stage and Task 12's loop write (data contracts, not code dependencies).
"""

import dataclasses
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fixtures.grid_root import grid_config, make_root
from fixtures.p1_runs import LOG_COLUMNS, log_row

from jepa_mu.runner import sweep
from jepa_mu.runner.resolve import REPO_ROOT, SWEEP_LRS, ConfigError, derived_path, read_run_config
from jepa_mu.runner.sweep import (
    CELL_BUDGETS_COLUMNS,
    DERIVED_COLUMNS,
    POINT_FILE,
    SweepError,
    SweepPoint,
    cap,
    lrsel,
    main,
    read_point_record,
    select_sweep_lr,
    sweep_grid,
    write_derived,
    write_point_record,
)
from jepa_mu.utils.hashing import canonical_json, sha256_file
from jepa_mu.utils.log import CsvLog, atomic_write_json

GRID3 = (3e-4, 1e-3, 3e-3)
N_VAL = 1000
SUFFIXES = ("lrA", "lrB", "lrC")
P_ROW, S_ROW, CAP_ROW = "p2-lrsel-forda-b1-jepa", "p2-lrsel-forda-b1-sup", "p2-cap-forda-b1"
P_FINALS = tuple(f"p2-forda-b1-jepa-s{k}" for k in range(3))
S_FINALS = tuple(f"p2-forda-b1-sup-s{k}" for k in range(5))
INPUTS = "0" * 64


def points(arm: str, suffixes=SUFFIXES, cell: str = "forda-b1") -> tuple[str, ...]:
    return tuple(f"p2-{cell}-{arm}-s0-{s}" for s in suffixes)


def p_point(run_id: str, count: int, *, stopped_by: str = "epoch_cap", finite: bool = True):
    """An Arm P point whose best probe LR scores ``count`` (C G-10: the max over probe LRs)."""
    lr = SWEEP_LRS[run_id.rsplit("-", 1)[1]]
    val = {3e-4: count - 7, 1e-3: count, 3e-3: count - 3}
    return SweepPoint(run_id, lr, stopped_by, finite, N_VAL, val, count)


def s_point(run_id: str, count: int, *, stopped_by: str = "compute_cap", finite: bool = True):
    lr = SWEEP_LRS[run_id.rsplit("-", 1)[1]]
    return SweepPoint(run_id, lr, stopped_by, finite, N_VAL, None, count)


def cell_root(tmp_path: Path, suffixes=SUFFIXES, name: str = "root") -> Path:
    """A scratch root with forda__b1's frozen grid: P and S sweep points, P and S finals."""
    root = make_root(tmp_path / name)
    for rid in (*points("jepa", suffixes), *P_FINALS, *points("sup", suffixes), *S_FINALS):
        grid_config(root, rid)
    return root


def record_points(runs: Path, made) -> None:
    for pt in made:
        write_point_record(runs / pt.run_id, pt)


def summary(runs: Path, rid: str, **fields) -> Path:
    """A P final's ``train_summary.json`` as runner.run writes it (canonical_json), naming its
    own run (``run_id``) unless ``fields`` overrides it."""
    d = runs / rid
    d.mkdir(parents=True, exist_ok=True)
    doc = {"epochs_trained": 1, "steps": 1, "run_id": rid, **fields}
    atomic_write_json(d / "train_summary.json", doc)
    return d / "train_summary.json"


def p_summaries(runs: Path, gpu: tuple[float, float, float], cell: str = "forda-b1") -> None:
    """RD-C3's three cases: s0 plateaued then continued (hfix), so its primary GPU-s is below
    its run total; s1 reached the cap; s2 diverged. For s1 and s2 the two are equal."""
    s0, s1, s2 = gpu
    summary(runs, f"p2-{cell}-jepa-s0", stopped_by="epoch_cap", primary_stopped_by="plateau",
            gpu_s=s0 + 321.5, primary_gpu_s=s0)  # fmt: skip
    summary(runs, f"p2-{cell}-jepa-s1", stopped_by="epoch_cap", primary_stopped_by="epoch_cap",
            gpu_s=s1, primary_gpu_s=s1)  # fmt: skip
    summary(runs, f"p2-{cell}-jepa-s2", stopped_by="diverged", primary_stopped_by="diverged",
            gpu_s=s2, primary_gpu_s=s2)  # fmt: skip


def write_log(path: Path, losses) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    log = CsvLog(path, LOG_COLUMNS)
    for e, loss in enumerate(losses, start=1):
        log.append(log_row(e, 12 * e, 1.0, train_loss=loss))


def notes(run_dir: Path, what: str) -> list[dict]:
    path = run_dir / "events.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if r["kind"] == "note" and r.get("what") == what]


def tree(path: Path) -> dict[str, str]:
    """``{relative path: sha256}`` of every file under ``path`` ({} if it does not exist)."""
    if not path.exists():
        return {}
    return {p.relative_to(path).as_posix(): sha256_file(p) for p in path.rglob("*") if p.is_file()}


# --------------------------------------------------------------------------- selection


def test_select_sweep_lr():
    # C §6 item 11, on the grid (3e-4, 1e-3, 3e-3); counts are integers, ties go to the lower LR
    ids = points("jepa")

    def made(*counts, diverged=(), nonfinite=()):
        return [
            p_point(i, c, stopped_by="diverged" if k in diverged else "epoch_cap",
                    finite=k not in nonfinite)
            for k, (i, c) in enumerate(zip(ids, counts, strict=False))
        ]  # fmt: skip

    d = select_sweep_lr(made(812, 845, 845), GRID3)
    assert (d.winner, d.rule) == (1e-3, "max_count")  # the tie goes to the lower LR
    assert (d.cell_id, d.arm, d.grid) == ("forda__b1", "jepa", GRID3)
    assert [p.lr for p in d.points] == list(GRID3)
    d = select_sweep_lr(made(812, 845, 900, diverged=(2,)), GRID3)
    assert (d.winner, d.rule) == (1e-3, "max_count")  # an ineligible point is ignored, however high
    d = select_sweep_lr(made(812, 845, 900, nonfinite=(2,)), GRID3)
    assert d.winner == 1e-3  # non-finite truncation features are ineligible too
    d = select_sweep_lr(made(812, 845, 900, diverged=(0, 1, 2)), GRID3)
    assert (d.winner, d.rule) == (3e-4, "all_diverged")
    d = select_sweep_lr(made(850, 845), GRID3[:2])  # the 2-point grid
    assert (d.winner, d.rule, d.grid) == (3e-4, "max_count", GRID3[:2])
    # the input order never matters
    assert select_sweep_lr(made(812, 845, 845)[::-1], GRID3) == select_sweep_lr(
        made(812, 845, 845), GRID3
    )
    # Arm S: the count behind val_metric = k/n; no probe LRs
    s = [s_point(i, c) for i, c in zip(points("sup"), (700, 650, 701), strict=True)]
    assert select_sweep_lr(s, GRID3).winner == 3e-3
    # the points must be exactly the grid's, of one cell and arm
    with pytest.raises(ValueError):
        select_sweep_lr(made(812, 845), GRID3)  # a grid point without a record
    with pytest.raises(ValueError):
        select_sweep_lr(made(812, 845, 845), GRID3[:2])  # a record outside the grid
    with pytest.raises(ValueError):
        select_sweep_lr([*made(812, 845), p_point(ids[1], 845)], GRID3)  # twice the same LR
    with pytest.raises(ValueError):
        other = p_point("p2-elecdev-b1-jepa-s0-lrC", 845)
        select_sweep_lr([*made(812, 845), other], GRID3)
    with pytest.raises(ValueError):
        select_sweep_lr([*made(812, 845), s_point(points("sup")[2], 845)], GRID3)
    with pytest.raises(ValueError):
        select_sweep_lr(made(812, 845, 845), (1e-3, 3e-4, 3e-3))  # not ascending
    with pytest.raises(ValueError):
        select_sweep_lr([], GRID3)


def test_select_sweep_lr_one_n_val(tmp_path):
    # M4: counts compare only over one val split, so every point must share its n_val; lrsel
    # refuses such records (exit 3) and writes nothing
    ids = points("jepa")
    made = [p_point(i, c) for i, c in zip(ids, (812, 845, 845), strict=True)]
    made[2] = dataclasses.replace(made[2], n_val=N_VAL + 1)
    with pytest.raises(ValueError, match="n_val"):
        select_sweep_lr(made, GRID3)
    root, runs = cell_root(tmp_path), tmp_path / "runs"
    record_points(runs, made)
    before = tree(root)
    assert lrsel(P_ROW, root=root, runs_root=runs) == 3
    assert tree(root) == before


def test_sweep_point_p_count_is_max_over_probe_lrs():
    # C §6 item 11: a P value of max([800, 812, 790]) = 812 over the probe LRs
    rid = points("jepa")[0]
    val = {3e-4: 800, 1e-3: 812, 3e-3: 790}
    pt = SweepPoint(rid, 3e-4, "epoch_cap", True, N_VAL, val, 812)
    assert pt.count == max([800, 812, 790]) == 812
    bad = [
        {"count": 800},  # not the max over probe LRs
        {"val_correct": {3e-4: 800, 1e-3: 812}},  # a probe LR missing
        {"val_correct": None},  # Arm P always has its probe counts
        {"lr": 1e-3},  # lrA is 3e-4 (C G-9)
        {"run_id": "p2-forda-b1-jepa-s0"},  # not a sweep point
        {"stopped_by": "sideways"},
        {"n_val": 0},
        {"count": True},
        {"val_correct": {3e-4: 800, 1e-3: 1812, 3e-3: 790}, "count": 1812},  # above n_val
    ]
    base = {"run_id": rid, "lr": 3e-4, "stopped_by": "epoch_cap", "finite": True,
            "n_val": N_VAL, "val_correct": val, "count": 812}  # fmt: skip
    for over in bad:
        with pytest.raises(ValueError):
            SweepPoint(**{**base, **over})
    with pytest.raises(ValueError):  # Arm S carries no probe counts
        SweepPoint(points("sup")[0], 3e-4, "compute_cap", True, N_VAL, val, 812)


def test_point_record_round_trip(tmp_path):
    p = p_point(points("jepa")[1], 845)
    s = s_point(points("sup")[2], 700, stopped_by="diverged", finite=False)
    for pt in (p, s):
        run_dir = tmp_path / pt.run_id
        path = write_point_record(run_dir, pt)
        assert path == run_dir / POINT_FILE == run_dir / "eval" / "sweep_point.json"
        assert read_point_record(run_dir) == pt
    doc = json.loads((tmp_path / p.run_id / POINT_FILE).read_text(encoding="utf-8"))
    assert doc["val_correct"] == {"0.0003": 838, "0.001": 845, "0.003": 842}  # repr keys
    assert not list(tmp_path.rglob("*.tmp"))  # atomic
    (tmp_path / "bad" / "eval").mkdir(parents=True)
    for text in ('{"count": 1, "count": 2}', "[1]", "{", '{"run_id": "x"}'):
        (tmp_path / "bad" / POINT_FILE).write_text(text, encoding="utf-8")
        with pytest.raises(SweepError):
            read_point_record(tmp_path / "bad")
    with pytest.raises(SweepError, match="no sweep point record"):
        read_point_record(tmp_path / "absent")


# --------------------------------------------------------------------------- derived records


def test_derived_written_once_and_recorded(tmp_path, monkeypatch):
    root = cell_root(tmp_path)
    rid = P_FINALS[1]
    sha = write_derived(rid, {"lr": 1e-3}, written_by=P_ROW, inputs_sha256=INPUTS, root=root)
    path = derived_path(rid, root)
    assert path == root / "configs" / "derived" / f"{rid}.json"
    assert path.read_text(encoding="utf-8") == '{"lr":0.001}\n'  # repr floats, sorted keys
    assert sha == sha256_file(path)
    table = sweep.derived_table(root)
    assert table.path == root / "results" / "derived.csv" and table.key == ("run_id",)
    assert DERIVED_COLUMNS == (
        "run_id", "sha256", "fields", "written_by", "written_utc", "inputs_sha256",
    )  # fmt: skip
    (row,) = table.read()
    assert (row["run_id"], row["sha256"], row["fields"]) == (rid, sha, '{"lr":0.001}')
    assert (row["written_by"], row["inputs_sha256"]) == (P_ROW, INPUTS)
    assert row["written_utc"].endswith("Z")
    assert read_run_config(
        root / "configs" / "runs" / f"{rid}.yaml", root=root / "configs", derived=path,
        cells_csv=root / "results" / "cells.csv",
    ).lr == 1e-3  # fmt: skip
    frozen = (path.read_bytes(), table.path.read_bytes())

    # a second write of another value, or from other inputs, is refused and changes nothing
    for fields, inputs in (({"lr": 3e-3}, INPUTS), ({"lr": 1e-3}, "1" * 64)):
        with pytest.raises(SweepError, match="written once"):
            write_derived(rid, fields, written_by=P_ROW, inputs_sha256=inputs, root=root)
        assert (path.read_bytes(), table.path.read_bytes()) == frozen
    # the same record again is a no-op (a re-run row after a crash), not a second write
    assert (
        write_derived(rid, {"lr": 1e-3}, written_by=P_ROW, inputs_sha256=INPUTS, root=root) == sha
    )
    assert (path.read_bytes(), table.path.read_bytes()) == frozen

    # a crash between the file and its row: the next call completes the record
    other = P_FINALS[2]

    def crash(self, rows):
        raise OSError("simulated crash before the derived.csv append")

    with monkeypatch.context() as m:
        m.setattr(sweep.LockedCsv, "append", crash)
        with pytest.raises(OSError):
            write_derived(other, {"lr": 1e-3}, written_by=P_ROW, inputs_sha256=INPUTS, root=root)
    assert derived_path(other, root).is_file() and len(table.read()) == 1
    write_derived(other, {"lr": 1e-3}, written_by=P_ROW, inputs_sha256=INPUTS, root=root)
    assert [r["run_id"] for r in table.read()] == [rid, other]
    # a file nobody recorded, with other bytes, is refused; so is a recorded file that changed
    stray = derived_path(P_FINALS[0], root)
    stray.write_text('{"lr":0.003}\n', encoding="utf-8")
    with pytest.raises(SweepError):
        write_derived(P_FINALS[0], {"lr": 1e-3}, written_by=P_ROW, inputs_sha256=INPUTS, root=root)
    path.write_text('{"lr":0.0010}\n', encoding="utf-8")
    with pytest.raises(SweepError):
        write_derived(rid, {"lr": 1e-3}, written_by=P_ROW, inputs_sha256=INPUTS, root=root)


def test_rd_c4_known_lrs_not_derived(tmp_path):
    # RD-C4: a sweep point's lr and the anchor's 1e-3 are known at G3, so they live in the frozen
    # layer; derived files hold only mid-grid values (R20). Every refusal writes nothing.
    root = cell_root(tmp_path)
    grid_config(root, "p6-cifar100-b1-jepa-s0")
    refused = [
        ("p2-forda-b1-jepa-s0-lrA", {"lr": 3e-4}),  # P sweep: no derived file at all
        ("p2-forda-b1-sup-s0-lrB", {"lr": 1e-3}),  # S sweep: only compute_cap_gpu_s
        ("p2-forda-b1-sup-s0-lrB", {"lr": 1e-3, "compute_cap_gpu_s": 1200.0}),
        ("p6-cifar100-b1-jepa-s0", {"lr": 1e-3}),  # the anchor's LR is pinned (pr:1966)
        ("p2-forda-b1-jepa-s0", {"lr": 1e-3, "compute_cap_gpu_s": 1200.0}),  # P has no cap
        ("p2-forda-b1-sup-s0", {"lr": 1e-3}),  # the S final takes both
        ("p2-forda-b1-jepa-s0", {"lr": 0.0}),
        ("p2-forda-b1-jepa-s0", {"lr": math.nan}),
        ("p2-forda-b1-jepa-s0", {}),
        ("p2-forda-b1-jepa-s3", {"lr": 1e-3}),  # no frozen config: nothing to derive into
    ]
    for rid, fields in refused:
        with pytest.raises(ConfigError):
            write_derived(rid, fields, written_by="test", inputs_sha256=INPUTS, root=root)
    assert not (root / "configs" / "derived").exists()
    assert not (root / "results" / "derived.csv").exists()
    for bad in ("", "a\nb"):
        with pytest.raises(ValueError):
            write_derived(
                P_FINALS[0], {"lr": 1e-3}, written_by=bad, inputs_sha256=INPUTS, root=root
            )
    with pytest.raises(ValueError):
        write_derived(P_FINALS[0], {"lr": 1e-3}, written_by="t", inputs_sha256="abc", root=root)


# --------------------------------------------------------------------------- lrsel


def test_lrsel_grid_from_frozen_configs(tmp_path, capsys):
    # I16: the grid is the frozen sweep configs, never the point records that happen to exist
    root, runs = cell_root(tmp_path), tmp_path / "runs"
    assert sweep_grid("forda__b1", "jepa", "p2", root=root) == GRID3
    ids = points("jepa")
    record_points(runs, [p_point(ids[0], 812), p_point(ids[2], 845)])  # lrB has no record
    assert lrsel(P_ROW, root=root, runs_root=runs) == 3
    assert ids[1] in capsys.readouterr().err
    assert not (root / "configs" / "derived").exists()  # never a silent 2-point decision
    assert sorted(p.name for p in (root / "results").iterdir()) == []

    two = cell_root(tmp_path, ("lrA", "lrB"), name="two")
    assert sweep_grid("forda__b1", "jepa", "p2", root=two) == GRID3[:2]
    record_points(runs, [p_point(ids[1], 845)])  # now every 3-point record exists
    assert lrsel(P_ROW, root=two, runs_root=runs) == 0  # lrC's record is not in the frozen set
    rec = json.loads((two / "results" / "sweeps" / "forda__b1__jepa.json").read_text("utf-8"))
    assert rec["grid"] == list(GRID3[:2]) and [p["run_id"] for p in rec["points"]] == list(ids[:2])
    assert (rec["winner"], rec["rule"]) == (1e-3, "max_count")
    for fid in P_FINALS:
        assert json.loads(derived_path(fid, two).read_text(encoding="utf-8")) == {"lr": 1e-3}
    assert [d["run_id"] for d in rec["derived"]] == list(P_FINALS)
    for d in rec["derived"]:
        assert d["sha256"] == sha256_file(derived_path(d["run_id"], two))
    assert {p["run_id"]: p["sha256"] for p in rec["points"]} == {
        i: sha256_file(runs / i / POINT_FILE) for i in ids[:2]
    }

    # a frozen set that is neither the 3- nor the 2-point grid, or none at all, is refused
    odd = cell_root(tmp_path, ("lrA", "lrC"), name="odd")
    with pytest.raises(SweepError):
        sweep_grid("forda__b1", "jepa", "p2", root=odd)
    assert lrsel(P_ROW, root=odd, runs_root=runs) == 3
    with pytest.raises(SweepError):
        sweep_grid("elecdev__b1", "jepa", "p2", root=root)


def test_lrsel_decides_and_is_idempotent(tmp_path, capsys):
    root, runs = cell_root(tmp_path), tmp_path / "runs"
    ids = points("jepa")
    record_points(runs, [p_point(i, c) for i, c in zip(ids, (812, 845, 845), strict=True)])
    assert lrsel(P_ROW, root=root, runs_root=runs) == 0
    out = capsys.readouterr().out
    assert "LEDGER:" not in out
    for fid in P_FINALS:
        assert json.loads(derived_path(fid, root).read_text(encoding="utf-8")) == {"lr": 1e-3}
    before = tree(root)
    assert lrsel(P_ROW, root=root, runs_root=runs) == 0  # a re-run after a crash: no change
    after = tree(root)
    assert after == before
    # a changed point record cannot change a written LR
    write_point_record(runs / ids[2], p_point(ids[2], 900))
    assert lrsel(P_ROW, root=root, runs_root=runs) == 3
    assert "written once" in capsys.readouterr().err
    assert tree(root) == before
    # the S lrsel needs cap_S first
    s_ids = points("sup")
    record_points(runs, [s_point(i, c) for i, c in zip(s_ids, (700, 701, 650), strict=True)])
    assert lrsel(S_ROW, root=root, runs_root=runs) == 3
    assert "cell_budgets" in capsys.readouterr().err
    assert tree(root) == before


def test_all_diverged_event_and_ledger_line(tmp_path, capsys):
    # C G-10 / pr:2039: if all diverge the lowest LR is used and logged; the ledger line is
    # rendered for the user to paste, never appended (D G-15)
    root, runs = cell_root(tmp_path), tmp_path / "runs"
    ids = points("jepa")
    record_points(runs, [p_point(i, 845, stopped_by="diverged") for i in ids[:2]])
    record_points(runs, [p_point(ids[2], 900, finite=False)])
    assert lrsel(P_ROW, root=root, runs_root=runs) == 0
    out = capsys.readouterr().out.splitlines()
    (ledger,) = [ln for ln in out if ln.startswith("LEDGER: ")]
    assert P_ROW in ledger and "forda__b1" in ledger and "0.0003" in ledger
    (note,) = notes(runs / P_ROW, "sweep_all_diverged")
    assert (note["cell_id"], note["arm"], note["winner"]) == ("forda__b1", "jepa", 3e-4)
    assert note["points"] == list(ids) and note["source"] == "sweep"
    for fid in P_FINALS:
        assert json.loads(derived_path(fid, root).read_text(encoding="utf-8")) == {"lr": 3e-4}
    rec = json.loads((root / "results" / "sweeps" / "forda__b1__jepa.json").read_text("utf-8"))
    assert rec["rule"] == "all_diverged" and not any(p["eligible"] for p in rec["points"])
    # nothing but the derived layer and the sweep record was written: no ledger anywhere
    assert sorted(tree(root / "results")) == ["derived.csv", "derived.csv.lock",
                                              "sweeps/forda__b1__jepa.json"]  # fmt: skip


# --------------------------------------------------------------------------- cap_S


def test_rd_c3_cap_from_primary_gpu_s(tmp_path, capsys):
    # RD-C3: each P seed contributes its GPU-s at its primary stop decision (`primary_gpu_s`):
    # e_p if the plateau fired (seed 0 continues past it, so its run total is larger), the cap
    # epoch if epoch_cap, the divergence epoch if diverged. C §6 item 10's values.
    root, runs = cell_root(tmp_path), tmp_path / "runs"
    for rid in (*points("sup", cell="elecdev-b1"), *(f"p2-elecdev-b1-jepa-s{k}" for k in range(3))):
        grid_config(root, rid)
    p_summaries(runs, (1200.5, 1100.25, 1300.125))
    p_summaries(runs, (1200.0, 1100.0, 1300.0), cell="elecdev-b1")
    assert cap(CAP_ROW, root=root, runs_root=runs) == 0
    assert cap("p2-cap-elecdev-b1", root=root, runs_root=runs) == 0
    rows = {r["cell_id"]: r for r in sweep.cell_budgets_table(root).read()}
    assert tuple(sweep.cell_budgets_table(root).columns) == CELL_BUDGETS_COLUMNS
    assert sweep.cell_budgets_table(root).key == ("cell_id",)
    assert rows["forda__b1"]["cap_s_gpu_s"] == "1200.2916666666667"
    assert rows["elecdev__b1"]["cap_s_gpu_s"] == "1200.0"
    assert sweep.cell_cap_s("forda__b1", root=root) == 1200.2916666666667
    f = rows["forda__b1"]
    assert [f[f"primary_gpu_s_s{k}"] for k in range(3)] == ["1200.5", "1100.25", "1300.125"]
    assert [f[f"primary_stopped_by_s{k}"] for k in range(3)] == ["plateau", "epoch_cap", "diverged"]
    want = hashlib.sha256(
        "".join(
            f"{sha256_file(runs / i / 'train_summary.json')}  {i}/train_summary.json\n"
            for i in P_FINALS
        ).encode()
    ).hexdigest()
    assert f["inputs_sha256"] == want and f["written_by"] == CAP_ROW
    assert "1200.2916666666667" in capsys.readouterr().out

    # refusals (exit 3, nothing written): a missing seed; no primary_gpu_s; a seed that never
    # continued whose primary_gpu_s is not its gpu_s; a primary above the run total; a stop
    # reason no P final has; a value that is not a positive number of seconds; a summary that
    # is another run's, or names none (M3: identity, as lrsel checks its point records)
    s0, s1, s2 = P_FINALS
    cases = [
        lambda r: summary(r, s1, run_id=s0, stopped_by="epoch_cap", primary_stopped_by="epoch_cap",
                          gpu_s=1100.25, primary_gpu_s=1100.25),
        lambda r: summary(r, s1, run_id=None, stopped_by="epoch_cap",
                          primary_stopped_by="epoch_cap", gpu_s=1100.25, primary_gpu_s=1100.25),
        lambda r: (r / s2 / "train_summary.json").unlink(),
        lambda r: summary(r, s1, stopped_by="epoch_cap", primary_stopped_by="epoch_cap",
                          gpu_s=1100.25),
        lambda r: summary(r, s1, stopped_by="epoch_cap", primary_stopped_by="epoch_cap",
                          gpu_s=1100.25, primary_gpu_s=1000.0),
        lambda r: summary(r, s1, stopped_by="epoch_cap", primary_stopped_by="plateau",
                          gpu_s=1100.25, primary_gpu_s=1100.5),
        lambda r: summary(r, s1, stopped_by="max_steps", primary_stopped_by="max_steps",
                          gpu_s=1100.25, primary_gpu_s=1100.25),
        lambda r: summary(r, s2, stopped_by="diverged", primary_stopped_by="diverged",
                          gpu_s=-1.0, primary_gpu_s=-1.0),
        lambda r: summary(r, s2, stopped_by="diverged", primary_stopped_by="diverged",
                          gpu_s="1300.125", primary_gpu_s="1300.125"),
    ]  # fmt: skip
    for k, bad in enumerate(cases):
        fresh, fresh_runs = cell_root(tmp_path, name=f"bad{k}"), tmp_path / f"runs{k}"
        p_summaries(fresh_runs, (1200.5, 1100.25, 1300.125))
        bad(fresh_runs)
        assert cap(CAP_ROW, root=fresh, runs_root=fresh_runs) == 3, k
        assert tree(fresh / "results") == {} and not (fresh / "configs" / "derived").exists(), k


def test_s_sweep_derived_is_cap_s(tmp_path):
    # R3 (C G-8 over D G-11): an S sweep point's derived value is cap_S itself, the finals'
    # number; the loop truncates at the first boundary with cum >= cap/4
    root, runs = cell_root(tmp_path), tmp_path / "runs"
    p_summaries(runs, (1200.5, 1100.25, 1300.125))
    assert cap(CAP_ROW, root=root, runs_root=runs) == 0
    cap_value = 1200.2916666666667
    by_id = {r["run_id"]: r for r in sweep.derived_table(root).read()}
    assert sorted(by_id) == sorted(points("sup"))
    for rid in points("sup"):
        path = derived_path(rid, root)
        assert json.loads(path.read_text(encoding="utf-8")) == {"compute_cap_gpu_s": cap_value}
        cfg = read_run_config(
            root / "configs" / "runs" / f"{rid}.yaml", root=root / "configs", derived=path,
            cells_csv=root / "results" / "cells.csv",
        )  # fmt: skip
        assert cfg.compute_cap_gpu_s == cap_value != 0.25 * cap_value
        assert by_id[rid]["sha256"] == sha256_file(path) and by_id[rid]["written_by"] == CAP_ROW
    # the S lrsel then gives the S finals both values, cap_S read from cell_budgets.csv
    s_ids = points("sup")
    record_points(runs, [s_point(i, c) for i, c in zip(s_ids, (700, 701, 701), strict=True)])
    assert lrsel(S_ROW, root=root, runs_root=runs) == 0
    for fid in S_FINALS:
        got = json.loads(derived_path(fid, root).read_text(encoding="utf-8"))
        assert got == {"compute_cap_gpu_s": cap_value, "lr": 1e-3}
    rec = json.loads((root / "results" / "sweeps" / "forda__b1__sup.json").read_text("utf-8"))
    assert rec["compute_cap_gpu_s"] == cap_value and rec["winner"] == 1e-3


def test_sweep_final_prefix_note(tmp_path):
    # C G-8: the winning P sweep and seed 0's final share every stream and the full-cap schedule,
    # so their first ceil(cap/4) train_loss rows should be bitwise equal: logged, never gated
    root, runs = cell_root(tmp_path), tmp_path / "runs"
    ids = points("jepa")
    record_points(runs, [p_point(i, c) for i, c in zip(ids, (812, 845, 845), strict=True)])
    assert lrsel(P_ROW, root=root, runs_root=runs) == 0  # winner lrB = 1e-3
    p_summaries(runs, (1200.5, 1100.25, 1300.125))
    n = 75  # ceil(300 / 4)
    losses = [repr(1.0 / (1 + 0.01 * e)) for e in range(1, 301)]
    write_log(runs / ids[1] / "train_log.csv", losses[:n])
    write_log(runs / P_FINALS[0] / "train_log.csv", losses[:90])
    assert cap(CAP_ROW, root=root, runs_root=runs) == 0
    (note,) = notes(runs / CAP_ROW, "sweep_final_prefix")
    assert note["equal"] is True and note["epochs"] == n
    assert (note["sweep_run"], note["final_run"]) == (ids[1], P_FINALS[0])
    assert note["first_diff_epoch"] is None

    # different prefixes: the note says so and the row still exits 0 (an audit, not a gate)
    changed = [*losses[:39], repr(9.0), *losses[40:90]]
    (runs / P_FINALS[0] / "train_log.csv").unlink()
    write_log(runs / P_FINALS[0] / "train_log.csv", changed)
    assert cap(CAP_ROW, root=root, runs_root=runs) == 0
    note = notes(runs / CAP_ROW, "sweep_final_prefix")[-1]
    assert note["equal"] is False and note["first_diff_epoch"] == 40
    # a missing log is reported the same way
    (runs / ids[1] / "train_log.csv").unlink()
    assert cap(CAP_ROW, root=root, runs_root=runs) == 0
    note = notes(runs / CAP_ROW, "sweep_final_prefix")[-1]
    assert note["equal"] is False and ids[1] in note["detail"]


def test_prefix_note_never_gates_on_a_malformed_log(tmp_path):
    # M1: the audit never gates, so a train_log.csv it cannot read (no train_loss column, a
    # ragged row, not UTF-8, a field over csv's limit, unreadable) still lets cap exit 0, and
    # the failure is in the note's detail, naming the file
    root, runs = cell_root(tmp_path), tmp_path / "runs"
    ids = points("jepa")
    record_points(runs, [p_point(i, c) for i, c in zip(ids, (812, 845, 845), strict=True)])
    assert lrsel(P_ROW, root=root, runs_root=runs) == 0
    p_summaries(runs, (1200.5, 1100.25, 1300.125))
    write_log(runs / ids[1] / "train_log.csv", [repr(0.5)] * 75)
    log = runs / P_FINALS[0] / "train_log.csv"
    write_log(log, [repr(0.5)] * 75)
    good = log.read_bytes()
    bad = [  # (the log's bytes, what the note's detail says)
        (b"epoch,loss\n1,0.5\n", "KeyError"),
        (good + b"76,0.5\n", "ValueError"),
        (good + b"\xff\xfe\n", "UnicodeDecodeError"),
        (b"epoch,train_loss\n1," + b"9" * 200_000 + b"\n", "field larger than field limit"),
    ]
    for k, (data, said) in enumerate(bad, start=1):
        log.write_bytes(data)
        assert cap(CAP_ROW, root=root, runs_root=runs) == 0, said
        all_notes = notes(runs / CAP_ROW, "sweep_final_prefix")
        assert len(all_notes) == k, said
        assert all_notes[-1]["equal"] is False, said
        assert str(log) in all_notes[-1]["detail"] and said in all_notes[-1]["detail"], said
    if os.geteuid() != 0:  # root reads a mode-000 file, so this case needs a normal user
        log.write_bytes(good)
        log.chmod(0)
        try:
            assert cap(CAP_ROW, root=root, runs_root=runs) == 0
        finally:
            log.chmod(0o644)
        note = notes(runs / CAP_ROW, "sweep_final_prefix")[-1]
        assert note["equal"] is False and "PermissionError" in note["detail"]


# --------------------------------------------------------------------------- the CLI (R21)


def test_sweep_cli_root(tmp_path, capsys):
    # R21: with --root and --runs-root set to scratch, every write lands there; the repo's
    # configs/derived/ and results/ stay byte-unchanged
    watched = (REPO_ROOT / "configs" / "derived", REPO_ROOT / "results")
    before = [tree(p) for p in watched]
    root, runs = cell_root(tmp_path), tmp_path / "runs"
    flags = ["--root", str(root), "--runs-root", str(runs)]
    ids, s_ids = points("jepa"), points("sup")
    record_points(runs, [p_point(i, c) for i, c in zip(ids, (812, 845, 845), strict=True)])
    assert main(["lrsel", P_ROW, *flags]) == 0
    p_summaries(runs, (1200.5, 1100.25, 1300.125))
    assert main(["cap", CAP_ROW, *flags]) == 0
    record_points(runs, [s_point(i, c) for i, c in zip(s_ids, (700, 701, 650), strict=True)])
    assert main(["lrsel", S_ROW, *flags]) == 0
    recorded = {r["run_id"] for r in sweep.derived_table(root).read()}
    assert recorded == {*P_FINALS, *s_ids, *S_FINALS}
    assert sorted(tree(root / "results" / "sweeps")) == ["forda__b1__jepa.json",
                                                         "forda__b1__sup.json"]  # fmt: skip
    assert (root / "results" / "cell_budgets.csv").is_file()
    assert [tree(p) for p in watched] == before

    # usage errors exit 2, before anything is read or written
    for argv in (["lrsel", CAP_ROW, *flags], ["cap", P_ROW, *flags], ["lrsel", "p6-lrsel-cifar100-b1-jepa"],
                 ["cap", "p2-cap-forda-b1-x"]):  # fmt: skip
        assert main(argv) == 2, argv
    capsys.readouterr()
    for argv in ([], ["nope", CAP_ROW], ["lrsel"]):
        with pytest.raises(SystemExit) as e:
            main(argv)
        assert e.value.code == 2
    r = subprocess.run(
        [sys.executable, "-I", "-m", "jepa_mu.runner.sweep", "lrsel", "p2-lrsel-forda-b1"],
        capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    assert r.returncode == 2, r.stderr


def test_sweep_imports_stay_light():
    # the lrsel/cap rows run as CPU bench children (X1): no torch, no numpy
    code = (
        "import sys, jepa_mu.runner.sweep;"
        "bad = [m for m in ('torch', 'numpy') if m in sys.modules];"
        "sys.exit(1 if bad else 0)"
    )
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, timeout=60,
                       check=False)  # fmt: skip
    assert r.returncode == 0, r.stderr


def test_canonical_json_would_round_cap_s():
    # Why derived files and records use repr floats, not canonical_json's %.12g: cap_S would
    # come back rounded, and the S finals would stop against a different number than cell_budgets
    assert canonical_json(1200.2916666666667) == "1200.29166667\n"
    assert float(json.dumps(1200.2916666666667)) == 1200.2916666666667
