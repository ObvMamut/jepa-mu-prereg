"""The grid generator: cells.csv, the P2-P7 configs, queues and manifests, the amendment-1 draft,
and the two amendment-gated re-emits (plan Task 23; D T-12, T-14 to T-16; RD-C4, RD-C5, RD-D5).

The G3 record is synthetic (``fixtures.grid_g3``): the generator reads G3's decisions, never P1's
rates. Pinned counts are D section 6's.

Ruling R-T23a. ``queue.read_queue`` accepts the category ``uncharged`` (the lrsel, cap and
p7-reeval bench rows, R10) only from Task 22 on, and ``genset.write_set`` validates its own queue
text with ``read_queue`` before any write (ruling 3). Until Task 22 lands, ``write_grid`` therefore
refuses the P2-P5 and P7 queues and writes nothing. The tests that need a full ``write_grid`` are
``xfail(strict=True, raises=ValueError)`` under ``NEEDS_T22``; Task 22 removes the marker. The pure
parts, and P6 (anchors only, no uncharged row) end to end, are tested now.
"""

import csv
import hashlib
import io
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from fixtures.grid_g3 import synthetic_g3

from jepa_mu.analysis.frozen import READINGS, load_predictions
from jepa_mu.runner import budget, genset, grid
from jepa_mu.runner.grid import (
    CELLS_COLUMNS,
    cells_rows,
    drop_continuation,
    grid_runs,
    micro_batch_override,
    queue_rows,
    write_grid,
)
from jepa_mu.runner.plan import GRID_ANCHORS, parse_run_id, read_cell_positions
from jepa_mu.runner.queue import QUEUE_COLUMNS
from jepa_mu.runner.resolve import (
    ANCHOR_LR,
    SWEEP_LRS,
    ConfigError,
    from_dict,
    required_derived,
    to_dict,
)

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "tools" / "gen_configs.py"
PHASES = ("p2", "p3", "p4", "p5", "p6", "p7")
SC_B = {"sc35": "sc35b"}  # L0-B, the central choice

NEEDS_T22 = pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="R-T23a: read_queue accepts the `uncharged` lrsel/cap/p7-reeval rows only from Task 22 "
    "(R10); until then write_set's own read_queue check (ruling 3) refuses the P2-P5 and P7 "
    "queues before any write. Task 22 removes this marker.",
)


def _tool(*argv: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", str(TOOL), *map(str, argv)],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )


def _ok(r: subprocess.CompletedProcess) -> None:
    """A tool run that must succeed. Its one known refusal before Task 22 is re-raised as the
    ValueError ``NEEDS_T22`` expects; anything else fails the test outright."""
    if r.returncode == 1 and "'uncharged'" in r.stderr:
        raise ValueError(r.stderr)
    assert r.returncode == 0, r.stderr


def _tree(root: Path) -> dict[str, bytes]:
    if not root.exists():
        return {}
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _positions(rows: list[dict[str, str]]) -> dict[str, int]:
    return {r["cell_id"]: int(r["position"]) for r in rows}


def _all_train(runs) -> dict[str, dict]:
    return {rid: cfg for phase in runs.values() for rid, cfg in phase.items()}


def _cells_file(path: Path, g3) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(grid.cells_csv_bytes(g3))
    return path


def _p6_on_disk(root: Path, g3=None):
    """``root/configs`` + ``root/results`` holding cells.csv and the P6 set, written exactly as
    ``write_grid`` writes them (P6's queue has no uncharged row, so this works before Task 22)."""
    g3 = synthetic_g3(swaps=SC_B) if g3 is None else g3
    out, results = root / "configs", root / "results"
    _cells_file(results / "cells.csv", g3)
    runs = grid_runs(g3)["p6"]
    genset.write_set(
        "p6a", runs, queue_rows("p6", runs), out_root=out, manifest="MANIFEST-p6.sha256"
    )
    return out, results


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def l0():
    g3 = synthetic_g3(swaps=SC_B)
    return g3, grid_runs(g3)


@pytest.fixture(scope="module")
def l0_3pt():
    g3 = synthetic_g3(swaps=SC_B, sweep_points=3)
    return g3, grid_runs(g3)


@pytest.fixture(scope="module")
def l1():
    g3 = synthetic_g3(swaps=SC_B, dropped="adult")
    return g3, grid_runs(g3)


@pytest.fixture(scope="module")
def l1_3pt():
    g3 = synthetic_g3(swaps=SC_B, dropped="adult", sweep_points=3)
    return g3, grid_runs(g3)


# --------------------------------------------------------------------------- cells.csv (RD-D5)


def test_rd_d5_cells_csv_positions(tmp_path, l0):
    # RD-D5 (X3, D T-12): position = the row index of the byte-sorted, post-swap, pre-drop list.
    base = cells_rows(synthetic_g3())
    assert [r["position"] for r in base] == [str(i) for i in range(26)]
    pos = _positions(base)
    firsts = {
        "adult": 0,
        "audiomnist": 3,
        "elecdev": 8,
        "forda": 11,
        "helena": 14,
        "jannis": 17,
        "pendigits": 20,
        "sc35": 23,
    }
    for slug, first in firsts.items():
        assert [pos[f"{slug}__b{k}"] for k in (1, 2, 3)] == [first, first + 1, first + 2], slug
    assert (pos["cifar100__b1"], pos["cifar100__b3"]) == (6, 7)
    sc = _positions(cells_rows(synthetic_g3(swaps=SC_B)))
    assert [sc[f"sc35b__b{k}"] for k in (1, 2, 3)] == [23, 24, 25]
    hg = _positions(cells_rows(synthetic_g3(swaps={"adult": "higgs"})))
    assert (hg["higgs__b1"], hg["helena__b1"], hg["audiomnist__b1"]) == (14, 11, 0)

    # the header, the planned figures Task 9 reads, and the literal in_grid / anchor rows (R19)
    assert tuple(base[0]) == CELLS_COLUMNS
    assert CELLS_COLUMNS[:16] == (
        "position",
        "cell_id",
        "domain",
        "dataset",
        "backbone",
        "in_grid",
        "n_test",
        "epoch_cap",
        "micro_batch_P",
        "micro_batch_S",
        "planned_gpu_h_P",
        "planned_gpu_h_S",
        "planned_sweep_point_h_P",
        "planned_sweep_point_h_S",
        "planned_eval_ckpt_h",
        "planned_att_h",
    )
    for r in base:
        anchor = r["cell_id"] in GRID_ANCHORS
        assert (r["domain"] == "anchor") == anchor
        assert r["in_grid"] == ("false" if anchor else "true")  # never format_cell's True/False

    # the file round-trips through the runner's reader, and its floats through float()
    g3 = synthetic_g3(swaps=SC_B)
    path = _cells_file(tmp_path / "sc" / "cells.csv", g3)
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        table = list(reader)
    assert tuple(reader.fieldnames) == CELLS_COLUMNS
    assert read_cell_positions(path) == _positions(table) == sc
    for row, cell in zip(table, g3.cells, strict=True):
        assert row["cell_id"] == cell.cell_id
        assert float(row["planned_sweep_point_h_P"]) == cell.planned_sweep_point_h_P
        assert float(row["planned_att_h"]) == cell.planned_att_h
        assert int(row["epoch_cap"]) == cell.epoch_cap

    # an L1 drop keeps its 26 rows: the dropped slot stays, with in_grid=false (R19)
    dropped = synthetic_g3(dropped="adult")
    rows = cells_rows(dropped)
    assert len(rows) == 26 and _positions(rows) == pos
    assert {r["cell_id"] for r in rows if r["in_grid"] == "false"} == {
        "adult__b1",
        "adult__b2",
        "adult__b3",
        *GRID_ANCHORS,
    }
    assert read_cell_positions(_cells_file(tmp_path / "l1" / "cells.csv", dropped)) == pos

    # the swap case validates against that file (C3): sc35b__b1 keys on 23; without the file
    # the pre-G3 list has no sc35b and the resolver refuses
    cfg = l0[1]["p4"]["p4-sc35b-b1-jepa-s0"]
    assert cfg["run"]["cell_int"] == 23
    assert to_dict(from_dict(cfg, cells_csv=path)) == cfg
    with pytest.raises(ConfigError, match="cell_int"):
        from_dict(cfg, cells_csv=tmp_path / "absent" / "cells.csv")


def test_cells_csv_copies_the_filed_predictions_verbatim():
    # 05 section 2.4: the mu and control columns are the frozen predictions' own strings
    preds = load_predictions()
    header = tuple(preds[0])
    assert grid.PREDICTION_COLUMNS == header[4:]
    assert header[:4] == ("cell_id", "dataset", "backbone", "domain")
    by_cell = {r["cell_id"]: r for r in preds}
    for row in cells_rows(synthetic_g3(swaps={"helena": "aloi", "sc35": "sc35c"})):
        filed = by_cell[row["cell_id"]]
        assert {c: row[c] for c in header[1:]} == {c: filed[c] for c in header[1:]}


def test_cells_rows_refuses_a_malformed_record():
    g3 = synthetic_g3()
    with pytest.raises(ValueError, match="26"):  # R19: a dropped cell keeps its row
        cells_rows(replace(g3, cells=g3.cells[:25]))
    with pytest.raises(ValueError, match="twice"):
        cells_rows(replace(g3, cells=(g3.cells[0], *g3.cells[:25])))
    anchor_in = tuple(
        replace(c, in_grid=True) if c.cell_id in GRID_ANCHORS else c for c in g3.cells
    )
    with pytest.raises(ValueError, match="anchor"):  # 05 P6: the anchors are in_grid = false
        cells_rows(replace(g3, cells=anchor_in))


# --------------------------------------------------------------------------- queues (D T-14 - T-16)


def _queues(runs) -> dict[str, list[dict[str, str]]]:
    return {phase: queue_rows(phase, runs.get(phase, {})) for phase in PHASES}


def test_queue_row_counts(l0, l0_3pt, l1, l1_3pt):
    # D T-14: sweep + lrsel + finals + cap + S sweep + S lrsel + S finals + rand
    want = {
        "l0": {"p2": 162, "p3": 54, "p4": 54, "p5": 162, "p6": 6, "p7": 1},
        "l0_3pt": {"p2": 180, "p3": 60, "p4": 60, "p5": 180, "p6": 6, "p7": 1},
        "l1": {"p2": 162, "p3": 54, "p4": 54, "p5": 108, "p6": 6, "p7": 1},
        "l1_3pt": {"p2": 180, "p3": 60, "p4": 60, "p5": 120, "p6": 6, "p7": 1},
    }
    for name, (_, runs) in (("l0", l0), ("l0_3pt", l0_3pt), ("l1", l1), ("l1_3pt", l1_3pt)):
        got = {phase: len(rows) for phase, rows in _queues(runs).items()}
        assert got == want[name], name


def test_run_totals(l0, l0_3pt, l1, l1_3pt):
    # D T-15. Training runs: sweep points, finals, anchors (Arm R trains nothing).
    def totals(runs):
        kinds = [cfg["run"]["kind"] for cfg in _all_train(runs).values()]
        probed = sum(budget.probed_checkpoints(parse_run_id(r)) for r in _all_train(runs))
        trained = sum(k in ("sweep", "final", "anchor") for k in kinds)
        finals = sum(k in ("final", "anchor") for k in kinds)
        return trained, finals, kinds.count("rand"), probed

    assert totals(l0[1]) == (294, 198, 72, 296)
    assert totals(l0_3pt[1])[0] == 342
    assert totals(l1[1]) == (258, 174, 63, 260)
    assert totals(l1_3pt[1])[0] == 300


def test_queue_shape(l0, l0_3pt, l1):
    # D T-16 (its read_queue check is Task 22's, I5): the header, order 0..n-1, dependencies on
    # earlier rows only, max_resumes bench 1 / train 3, and no id in two phase files
    for _, runs in (l0, l0_3pt, l1):
        seen: dict[str, str] = {}
        for phase, rows in _queues(runs).items():
            table = list(csv.reader(io.StringIO(genset.queue_text(rows))))
            assert tuple(table[0]) == QUEUE_COLUMNS
            body = [dict(zip(QUEUE_COLUMNS, cells, strict=True)) for cells in table[1:]]
            assert [r["order"] for r in body] == [str(i) for i in range(len(body))]
            earlier: set[str] = set()
            for r in body:
                deps = r["depends_on"].split(";") if r["depends_on"] else []
                assert set(deps) <= earlier, (phase, r)
                assert r["max_resumes"] == {"bench": "1", "train": "3"}[r["kind"]]
                assert r["run_id"] not in seen, (r["run_id"], seen.get(r["run_id"]), phase)
                seen[r["run_id"]] = phase
                earlier.add(r["run_id"])
            assert {r["run_id"] for r in body if r["kind"] == "train"} == set(runs.get(phase, {}))


def _step(row: dict[str, str]) -> int:
    rid = row["run_id"]
    if row["kind"] == "bench":
        if "-lrsel-" in rid:
            return 1 if rid.endswith("-jepa") else 5
        return 3 if "-cap-" in rid else 8
    run = parse_run_id(rid)
    if run.arm == "rand":
        return 7
    if run.suffix is not None:
        return 0 if run.arm == "jepa" else 4
    return 2 if run.arm == "jepa" else 6


def test_queue_order_dependencies_and_categories(l0):
    # 05 P2's six steps: P sweep, P lrsel, P finals, cap, S sweep, S lrsel, S finals, rand;
    # then the cell position, then the point (lrA < lrB) or the seed (D G-12)
    _, runs = l0
    queues = _queues(runs)
    p2 = queues["p2"]
    assert [r["run_id"] for r in p2[:4]] == [
        "p2-elecdev-b1-jepa-s0-lrA",
        "p2-elecdev-b1-jepa-s0-lrB",
        "p2-elecdev-b2-jepa-s0-lrA",
        "p2-elecdev-b2-jepa-s0-lrB",
    ]
    for phase in PHASES[:5]:
        cfgs = runs[phase]
        keys = []
        for r in queues[phase]:
            cell = r["run_id"].split("-")
            pos = (
                cfgs[r["run_id"]]["run"]["cell_int"]
                if r["kind"] == "train"
                else _positions(cells_rows(l0[0]))[f"{cell[2]}__{cell[3]}"]
            )
            keys.append((_step(r), pos))
        assert keys == sorted(keys), phase
    by_id = {r["run_id"]: r for r in p2}
    p_points = "p2-forda-b1-jepa-s0-lrA;p2-forda-b1-jepa-s0-lrB"
    s_points = "p2-forda-b1-sup-s0-lrA;p2-forda-b1-sup-s0-lrB"
    p_finals = ";".join(f"p2-forda-b1-jepa-s{k}" for k in (0, 1, 2))
    want = {
        "p2-forda-b1-jepa-s0-lrA": ("train", "", "reserve/tuning"),
        "p2-lrsel-forda-b1-jepa": ("bench", p_points, "uncharged"),
        "p2-forda-b1-jepa-s1": ("train", "p2-lrsel-forda-b1-jepa", "row4/ts-p"),
        "p2-cap-forda-b1": ("bench", p_finals, "uncharged"),
        "p2-forda-b1-sup-s0-lrB": ("train", "p2-cap-forda-b1", "reserve/tuning"),
        "p2-lrsel-forda-b1-sup": ("bench", s_points, "uncharged"),
        "p2-forda-b1-sup-s4": ("train", "p2-lrsel-forda-b1-sup", "row5/ts-s"),
        "p2-forda-b1-rand-s2": ("train", "", "row13/eval"),
    }
    for rid, (kind, deps, category) in want.items():
        r = by_id[rid]
        assert (r["kind"], r["depends_on"], r["budget_category"]) == (kind, deps, category), rid
    for phase in PHASES[:5]:
        for r in queues[phase]:
            if r["kind"] == "train":
                cfg = runs[phase][r["run_id"]]
                run, ds = cfg["run"], cfg["dataset"]
                want_cat = budget.category_for(run["kind"], run["arm"], ds["domain"], ds["slug"])
                assert r["budget_category"] == want_cat
            else:
                assert r["budget_category"] == budget.UNCHARGED
    finals = {"p3": "row6/au-p", "p4": "row8/sc-p", "p5": "row10/tab-p"}
    for phase, cat in finals.items():
        assert {r["budget_category"] for r in queues[phase] if r["run_id"].endswith("jepa-s1")} == {
            cat
        }
    assert queues["p6"] == [
        {
            "run_id": f"p6-cifar100-{b}-jepa-s{k}",
            "kind": "train",
            "depends_on": "",
            "max_resumes": "3",
            "budget_category": "row12/anchor",
        }
        for b in ("b1", "b3")
        for k in (0, 1, 2)
    ]
    assert queues["p7"] == [
        {
            "run_id": "p7-reeval",
            "kind": "bench",
            "depends_on": "",
            "max_resumes": "1",
            "budget_category": "uncharged",
        }
    ]
    with pytest.raises(ValueError, match="p7"):
        queue_rows("p7", runs["p2"])


# --------------------------------------------------------------------------- configs (R22, RD-C4)


def test_layers_root(tmp_path):
    # R22: the rehearsal's scratch datasets layer, forda epoch_cap 16, drives every horizon
    layers = tmp_path / "layers"
    layers.mkdir()
    for name in ("base.yaml", "datasets", "backbones", "arms"):
        src = REPO / "configs" / name
        (shutil.copytree if src.is_dir() else shutil.copyfile)(src, layers / name)
    forda = layers / "datasets" / "forda.yaml"
    forda.write_text(forda.read_text("utf-8").replace("epoch_cap: 300", "epoch_cap: 16"), "utf-8")
    g3 = synthetic_g3(epoch_caps={"forda": 16})
    runs = grid_runs(g3, layers_root=layers)
    cells_csv = _cells_file(tmp_path / "results" / "cells.csv", g3)
    horizons = {}
    for rid, cfg in runs["p2"].items():
        assert to_dict(from_dict(cfg, cells_csv=cells_csv)) == cfg
        if rid.startswith("p2-forda-b1-"):
            h = cfg["horizon"]
            horizons[rid] = (h["schedule_epochs"], h["max_epochs"])
    assert horizons["p2-forda-b1-jepa-s0-lrA"] == (16, 4)  # ceil(16 / 4)
    assert horizons["p2-forda-b1-jepa-s1"] == (16, 16)
    assert horizons["p2-forda-b1-sup-s0-lrB"] == (16, 48)
    assert horizons["p2-forda-b1-sup-s3"] == (16, 48)  # 3 x E
    assert horizons["p2-forda-b1-rand-s0"] == (16, 0)
    assert runs["p2"]["p2-elecdev-b1-jepa-s1"]["horizon"]["max_epochs"] == 300
    # G3's record and the datasets layer must agree on every cap: one source of truth
    with pytest.raises(ValueError, match="forda"):
        grid_runs(synthetic_g3(), layers_root=layers)


def test_rd_c4_frozen_layer_lrs(tmp_path, l0):
    # RD-C4 [frozen reading]: the G3-known LRs (sweep points, anchor) are in the frozen layer;
    # the finals' LR and Arm S's cap are null there and come from the derived layer (R20)
    g3, runs = l0
    cells_csv = _cells_file(tmp_path / "cells.csv", g3)
    seen = set()
    for rid, cfg in _all_train(runs).items():
        run = parse_run_id(rid)
        kind = cfg["run"]["kind"]
        derived = required_derived(from_dict(cfg, cells_csv=cells_csv))
        assert cfg["run"]["amendment"] == 1  # D G-21
        assert cfg["compute_cap_gpu_s"] is None
        if kind == "sweep":
            assert cfg["lr"] == SWEEP_LRS[run.suffix]
            assert derived == ({"compute_cap_gpu_s"} if run.arm == "sup" else set())
        elif kind == "anchor":
            assert cfg["lr"] == ANCHOR_LR and derived == set()
        elif kind == "rand":
            assert cfg["lr"] is None and derived == set()
        else:
            assert kind == "final" and cfg["lr"] is None
            assert derived == ({"lr"} if run.arm == "jepa" else {"lr", "compute_cap_gpu_s"})
        hfix = cfg["horizon"]["hfix"]
        assert hfix == (kind in ("final", "anchor") and run.arm == "jepa" and run.seed == 0)
        seen.add((kind, run.arm))
    assert seen == {
        ("sweep", "jepa"),
        ("sweep", "sup"),
        ("final", "jepa"),
        ("final", "sup"),
        ("rand", "rand"),
        ("anchor", "jepa"),
    }
    # the 2-point grid is lrA and lrB (C G-9); the 3-point adds lrC
    assert {parse_run_id(r).suffix for r in _all_train(runs)} == {None, "lrA", "lrB"}


def test_micro_batch_per_cell_and_arm():
    # pr:1968: G3 fixes one micro-batch per (cell, arm) for its sweep and all its seeds
    runs = grid_runs(synthetic_g3(micro_batch=128))
    for rid, cfg in _all_train(runs).items():
        arm = parse_run_id(rid).arm
        assert cfg["trainer"]["micro_batch"] == (256 if arm == "rand" else 128), rid


# --------------------------------------------------------------------------- write_grid


def test_write_grid_refuses_before_any_write(tmp_path, monkeypatch):
    # ruling 3, across phases: every queue is checked before cells.csv or any config is written.
    # The bench rows take a category today's read_queue accepts, so that the one refusal is the
    # bad row planted in the LAST phase's queue (this test does not depend on Task 22).
    real = grid.queue_rows

    def bad_p7(phase, runs):
        rows = [
            {**r, "budget_category": "reserve/tuning"} if r["kind"] == "bench" else r
            for r in real(phase, runs)
        ]
        if phase == "p7":
            rows[0] = {**rows[0], "budget_category": "row99/bogus"}
        return rows

    monkeypatch.setattr(grid, "queue_rows", bad_p7)
    out, results = tmp_path / "configs", tmp_path / "results"
    with pytest.raises(ValueError, match=r"p7a\.csv.*row99/bogus"):
        write_grid(synthetic_g3(swaps=SC_B), out_root=out, results_root=results)
    assert _tree(tmp_path) == {}


@NEEDS_T22
def test_write_grid_writes_every_phase_once(tmp_path):
    g3 = synthetic_g3(swaps=SC_B)
    out, results = tmp_path / "configs", tmp_path / "results"
    written = write_grid(g3, out_root=out, results_root=results)
    assert written[0] == results / "cells.csv"
    assert (results / "cells.csv").read_bytes() == grid.cells_csv_bytes(g3)
    runs = grid_runs(g3)
    for phase in PHASES:
        rows = genset.read_queue_rows(out / "queues" / f"{phase}a.csv")
        assert [{k: r[k] for k in genset.ROW_FIELDS} for r in rows] == queue_rows(
            phase, runs.get(phase, {})
        )
        pins = genset.read_manifest(out / "runs" / f"MANIFEST-{phase}.sha256")
        assert set(pins) == {f"configs/runs/{rid}.yaml" for rid in runs.get(phase, {})}
        for rel, digest in pins.items():
            assert _sha(tmp_path / rel) == digest
    snap = _tree(tmp_path)
    assert write_grid(g3, out_root=out, results_root=results) == []  # a repeat is a no-op
    assert _tree(tmp_path) == snap
    with pytest.raises(FileExistsError, match="cells.csv"):  # G3 never re-decides
        write_grid(synthetic_g3(swaps={"sc35": "sc35c"}), out_root=out, results_root=results)
    assert _tree(tmp_path) == snap


@NEEDS_T22
def test_grid_generation_leaves_p1_bytes(tmp_path):
    # Review Focus 4 (X0.4): the generator and the widened schema leave every P1 byte as it is
    root = tmp_path / "repo"
    shutil.copytree(REPO / "configs", root / "configs")
    shutil.copytree(REPO / "results", root / "results")
    p1_before = {
        rel: data
        for rel, data in _tree(root / "configs").items()
        if rel.startswith(("runs/p1-", "queues/p1")) or rel == "runs/MANIFEST-p1.sha256"
    }
    write_grid(
        synthetic_g3(swaps=SC_B),
        out_root=root / "configs",
        layers_root=root / "configs",
        results_root=root / "results",
    )
    r = subprocess.run(
        ["sha256sum", "-c", "configs/runs/MANIFEST-p1.sha256"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0 and r.stdout.count(": OK\n") == len(r.stdout.splitlines()), r.stdout
    after = _tree(root / "configs")
    assert {rel: after[rel] for rel in p1_before} == p1_before
    assert {rel for rel in after if rel.startswith(("runs/p1-", "queues/p1"))} == {
        rel for rel in p1_before if rel != "runs/MANIFEST-p1.sha256"
    }
    from jepa_mu.runner.p1 import write_p1a  # P1's generator still runs beside the grid

    assert write_p1a(root / "configs").written == ()
    assert _tree(root / "configs") == after


# --------------------------------------------------------------------------- RD-C5, ladder item 3


def test_rd_c5_override_needs_amendment(tmp_path):
    # RD-C5 [frozen reading]: an OOM that recurs at the G3 micro-batch re-runs the WHOLE
    # (cell, arm) set at a lower one, under a new amendment number; never without one
    out, results = _p6_on_disk(tmp_path)
    r = _tool("--micro-batch-override", "cifar100__b1:jepa:128", "--out", out)
    assert r.returncode == 2 and "--amendment" in r.stderr
    before = _tree(out)
    ids = [f"p6-cifar100-b1-jepa-s{k}" for k in (0, 1, 2)]
    common = ("--out", out, "--results-root", results)
    for argv, why in (
        (("cifar100__b1:jepa:128", "--amendment", "1"), "amendment"),  # not above 1
        (("cifar100__b1:jepa:256", "--amendment", "2"), "lower"),  # not a fallback
        (("cifar100__b2:jepa:128", "--amendment", "2"), "cifar100__b2"),  # no such set
        (("cifar100__b1:sup:128", "--amendment", "2"), "sup"),  # the anchor trains Arm P only
        (("cifar100__b1-jepa-128", "--amendment", "2"), "CELL:ARM:N"),
    ):
        r = _tool("--micro-batch-override", *argv, *common)
        assert r.returncode == 2 and why in r.stderr, (argv, r.stderr)
        assert _tree(out) == before
    r = _tool("--micro-batch-override", "cifar100__b1:jepa:128", "--amendment", "2", *common)
    assert r.returncode == 0, r.stderr
    after = _tree(out)
    record = "runs/superseded/amendment-2"
    for rid in ids:
        cfg = yaml.safe_load(after[f"runs/{rid}.yaml"])
        assert (cfg["trainer"]["micro_batch"], cfg["run"]["amendment"]) == (128, 2)
        assert after[f"{record}/{rid}.yaml"] == before[f"runs/{rid}.yaml"]  # the old bytes kept
        old = yaml.safe_load(before[f"runs/{rid}.yaml"])
        old["trainer"]["micro_batch"], old["run"]["amendment"] = 128, 2
        assert cfg == old  # nothing else changed
    assert after[f"{record}/MANIFEST-p6.sha256"] == before["runs/MANIFEST-p6.sha256"]
    untouched = {
        k: v for k, v in before.items() if not k.startswith(tuple(f"runs/{i}" for i in ids))
    }
    untouched.pop("runs/MANIFEST-p6.sha256")
    assert {k: after[k] for k in untouched} == untouched  # b3's configs and the queue
    pins = genset.read_manifest(out / "runs" / "MANIFEST-p6.sha256")
    assert all(_sha(tmp_path / rel) == digest for rel, digest in pins.items())
    old_pins = genset.read_manifest(
        out / "runs" / "superseded" / "amendment-2" / "MANIFEST-p6.sha256"
    )
    assert {rel for rel in pins if pins[rel] != old_pins[rel]} == {
        f"configs/runs/{rid}.yaml" for rid in ids
    }
    r = _tool("--micro-batch-override", "cifar100__b1:jepa:128", "--amendment", "2", *common)
    assert r.returncode == 0 and _tree(out) == after  # the same amendment again: a no-op
    written = micro_batch_override(
        "cifar100__b3:jepa:64", amendment=3, out_root=out, results_root=results
    )
    assert sorted(p.name for p in written if p.parent == out / "runs") == [
        f"p6-cifar100-b3-jepa-s{k}.yaml" for k in (0, 1, 2)
    ]


@NEEDS_T22
def test_rd_c5_override_reemits_the_sweep_too(tmp_path):
    g3 = synthetic_g3(swaps=SC_B)
    out, results = tmp_path / "configs", tmp_path / "results"
    write_grid(g3, out_root=out, results_root=results)
    before = _tree(out)
    _ok(
        _tool(
            "--micro-batch-override",
            "forda__b1:sup:128",
            "--amendment",
            "2",
            "--out",
            out,
            "--results-root",
            results,
        )
    )
    after = _tree(out)
    record = "runs/superseded/amendment-2/"
    changed = {k for k in after if not k.startswith(record) and before.get(k) != after[k]}
    want = {f"runs/p2-forda-b1-sup-s0-{s}.yaml" for s in ("lrA", "lrB")} | {
        f"runs/p2-forda-b1-sup-s{k}.yaml" for k in range(5)
    }
    assert changed == want | {"runs/MANIFEST-p2.sha256"}  # the sweep too, and only this set
    assert {k for k in after if k.startswith(record)} == {
        record + k.removeprefix("runs/") for k in changed
    }
    assert after["queues/p2a.csv"] == before["queues/p2a.csv"]


def test_ladder_drop_hfix(tmp_path):
    # C G-15 (ladder item 3): the seed-0 P configs of the named phases lose the continuation
    # under the amendment; a run already started keeps its config (nothing changes mid-run)
    out, results = _p6_on_disk(tmp_path)
    runs_root = tmp_path / "runs"
    (runs_root / "p6-cifar100-b1-jepa-s0").mkdir(parents=True)  # started: it keeps its hfix
    before = _tree(out)
    with pytest.raises(ValueError, match="amendment"):
        drop_continuation(
            ["p6"], amendment=1, out_root=out, results_root=results, runs_root=runs_root
        )
    with pytest.raises(ValueError, match="p1"):
        drop_continuation(
            ["p1"], amendment=2, out_root=out, results_root=results, runs_root=runs_root
        )
    assert _tree(out) == before
    written = drop_continuation(
        ["p6"], amendment=2, out_root=out, results_root=results, runs_root=runs_root
    )
    assert out / "runs" / "p6-cifar100-b3-jepa-s0.yaml" in written
    after = _tree(out)
    changed = {k for k in before if after[k] != before[k]}
    assert changed == {"runs/p6-cifar100-b3-jepa-s0.yaml", "runs/MANIFEST-p6.sha256"}
    cfg = yaml.safe_load(after["runs/p6-cifar100-b3-jepa-s0.yaml"])
    assert (cfg["horizon"]["hfix"], cfg["run"]["amendment"]) == (False, 2)
    assert yaml.safe_load(after["runs/p6-cifar100-b1-jepa-s0.yaml"])["horizon"]["hfix"] is True
    assert (
        after["runs/superseded/amendment-2/p6-cifar100-b3-jepa-s0.yaml"]
        == before["runs/p6-cifar100-b3-jepa-s0.yaml"]
    )
    # a run with only a retired attempt (.failed.1) has started too; a repeat is a no-op
    shutil.rmtree(runs_root / "p6-cifar100-b1-jepa-s0")
    (runs_root / "p6-cifar100-b1-jepa-s0.failed.1").mkdir()
    assert (
        drop_continuation(
            ["p6"], amendment=2, out_root=out, results_root=results, runs_root=runs_root
        )
        == []
    )
    assert _tree(out) == after
    r = _tool("--ladder-drop-hfix", "p6", "--out", out)
    assert r.returncode == 2 and "--amendment" in r.stderr


@NEEDS_T22
def test_ladder_drop_hfix_leaves_earlier_phases(tmp_path):
    g3 = synthetic_g3(swaps=SC_B)
    out, results = tmp_path / "configs", tmp_path / "results"
    write_grid(g3, out_root=out, results_root=results)
    before = _tree(out)
    drop_continuation(
        ["p4", "p5"],
        amendment=2,
        out_root=out,
        results_root=results,
        runs_root=tmp_path / "runs",
    )
    after = _tree(out)
    changed = {k for k in before if after[k] != before[k]}
    seed0 = {
        f"runs/{rid}.yaml"
        for phase in ("p4", "p5")
        for rid, cfg in grid_runs(g3)[phase].items()
        if cfg["horizon"]["hfix"]
    }
    assert len(seed0) == 3 + 9
    assert changed == seed0 | {"runs/MANIFEST-p4.sha256", "runs/MANIFEST-p5.sha256"}


# --------------------------------------------------------------------------- amendment-1 draft


def test_amendment_text_carries_every_reading_verbatim():
    # X0.3, R16: the confirmed readings, verbatim from analysis.frozen.READINGS (never retyped)
    g3 = synthetic_g3(swaps=SC_B, dropped="adult")
    text = grid.amendment_text(g3)
    assert READINGS  # however many are filed: the draft takes them all
    for r in READINGS.values():
        assert r.reading in text and r.question in text and f"### {r.rid} " in text, r.rid
    assert f"{len(READINGS)} frozen readings" in text
    for needle in ("L1-B", "sc35 -> sc35b", "adult", "TODO(user)", "DRAFT"):
        assert needle in text, needle
    assert text == grid.amendment_text(g3)  # deterministic: no timestamp in the bytes


def test_amendment_draft_never_under_prereg(tmp_path):
    with pytest.raises(ValueError, match="prereg"):
        grid.draft_amendment(synthetic_g3(), out_dir=REPO / "prereg" / "amendment-1-draft")
    assert not (REPO / "prereg" / "amendment-1-draft").exists()


@NEEDS_T22
def test_amendment_draft_readings_verbatim(tmp_path):
    g3 = synthetic_g3(swaps=SC_B)
    out, results = tmp_path / "configs", tmp_path / "results"
    write_grid(g3, out_root=out, results_root=results)
    prereg_before = _tree(REPO / "prereg")
    draft = results / "g3" / "amendment-1-draft"
    md = grid.draft_amendment(g3, out_dir=draft, out_root=out, results_root=results)
    assert md == draft / "amendment-1-g3-grid-freeze.md"
    text = md.read_text("utf-8")
    for r in READINGS.values():
        assert r.reading in text, r.rid
    manifest = genset.read_manifest(draft / "MANIFEST-v1.1.sha256.draft")
    v1 = genset.read_manifest(REPO / "prereg" / "MANIFEST-v1.sha256")
    assert {k: manifest[k] for k in v1} == v1  # all of MANIFEST-v1, verbatim
    new = {k: v for k, v in manifest.items() if k not in v1}
    assert new.pop("prereg/amendment-1-g3-grid-freeze.md") == _sha(md)
    assert set(new) == {
        "results/cells.csv",
        *(f"configs/queues/{p}a.csv" for p in PHASES),
        *(f"configs/runs/MANIFEST-{p}.sha256" for p in PHASES),
    }
    for rel, digest in new.items():
        assert _sha(tmp_path / rel) == digest, rel
    lines = (draft / "MANIFEST-v1.1.sha256.draft").read_text("utf-8").splitlines()
    assert [line.split("  ")[1] for line in lines] == sorted(manifest)  # sha256sum, by path
    assert _tree(REPO / "prereg") == prereg_before  # nothing under prereg/
    assert grid.draft_amendment(g3, out_dir=draft, out_root=out, results_root=results) == md


# --------------------------------------------------------------------------- the tool


def test_gen_configs_usage_errors(tmp_path):
    for argv, why in (
        (("--phase", "grid"), "--g3"),
        (("--phase", "p1a", "--g3", tmp_path / "g3.json"), "--g3"),
        (("--phase", "p1a", "--amendment", "2"), "--amendment"),
        (("--ladder-drop-hfix", "p6"), "--amendment"),
        (("--micro-batch-override", "x:jepa:128"), "--amendment"),
        (("--phase", "p1a", "--micro-batch-override", "x:jepa:128", "--amendment", "2"), "not"),
        ((), "--phase"),
    ):
        r = _tool(*argv, "--out", tmp_path / "configs")
        assert r.returncode == 2 and why in r.stderr, (argv, r.stderr)
    assert not (tmp_path / "configs").exists()


@NEEDS_T22
def test_gen_configs_grid_cli(tmp_path):
    from jepa_mu.analysis.g3 import g3_json_bytes

    g3 = synthetic_g3(swaps=SC_B)
    g3_json = tmp_path / "results" / "g3" / "g3.json"
    g3_json.parent.mkdir(parents=True)
    g3_json.write_bytes(g3_json_bytes(g3))
    argv = ("--phase", "grid", "--g3", g3_json, "--out", tmp_path / "configs")
    r = _tool(*argv, "--results-root", tmp_path / "results")
    _ok(r)
    assert "grid:" in r.stdout
    assert (tmp_path / "results" / "cells.csv").read_bytes() == grid.cells_csv_bytes(g3)
    draft = tmp_path / "results" / "g3" / "amendment-1-draft"
    assert (draft / "amendment-1-g3-grid-freeze.md").exists()
    assert (draft / "MANIFEST-v1.1.sha256.draft").exists()
    snap = _tree(tmp_path)
    _ok(_tool(*argv, "--results-root", tmp_path / "results"))
    assert _tree(tmp_path) == snap
