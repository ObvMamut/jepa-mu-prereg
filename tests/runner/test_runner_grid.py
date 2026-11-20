"""The grid generator: cells.csv, the P2-P7 configs, queues and manifests, the amendment-1 draft,
and the two amendment-gated re-emits (plan Task 23; D T-12, T-14 to T-16; RD-C4, RD-C5, RD-D5).

The G3 record is synthetic (``fixtures.grid_g3``): the generator reads G3's decisions, never P1's
rates. Pinned counts are D section 6's.

Ruling R-T23a. ``genset.plan_set`` checks every queue text with ``queue.read_queue`` before any
write (ruling 3). ``read_queue`` accepts the category ``uncharged`` on the lrsel, cap and
p7-reeval bench rows (R10, Task 22), so ``write_grid`` writes the real P2-P7 queues. The write's
atomicity is also tested on a grid whose bench rows carry a ledger category instead
(``_charged_bench``).
"""

import contextlib
import csv
import functools
import hashlib
import importlib.util
import inspect
import io
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from fixtures.grid_g3 import synthetic_g3
from fixtures.grid_root import make_root

from jepa_mu.analysis.frozen import READINGS, load_predictions
from jepa_mu.analysis.g3 import (
    G3_JSON,
    SC_EPOCH_KEYS,
    g3_json_bytes,
    read_g3,
    remaining_smoke_h,
    sc_record_lines,
)
from jepa_mu.runner import budget, genset, grid
from jepa_mu.runner.grid import (
    CELLS_COLUMNS,
    cells_rows,
    drop_anchor_b3,
    drop_attentive,
    drop_continuation,
    grid_runs,
    micro_batch_override,
    queue_rows,
    write_grid,
)
from jepa_mu.runner.p1 import UsageRefusal
from jepa_mu.runner.plan import GRID_ANCHORS, parse_run_id, read_cell_positions
from jepa_mu.runner.queue import QUEUE_COLUMNS, read_queue
from jepa_mu.runner.resolve import (
    ANCHOR_LR,
    SWEEP_LRS,
    ConfigError,
    dump_yaml,
    from_dict,
    required_derived,
    to_dict,
)

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "tools" / "gen_configs.py"
PHASES = ("p2", "p3", "p4", "p5", "p6", "p7")
TRAIN = PHASES[:-1]
SC_B = {"sc35": "sc35b"}  # L0-B, the central choice


def _tool(*argv: str) -> subprocess.CompletedProcess:
    """The real entrypoint: ``python -I tools/gen_configs.py`` (about 2 s of imports a call)."""
    return subprocess.run(
        [sys.executable, "-I", str(TOOL), *map(str, argv)],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )


@functools.cache
def _tool_module():
    spec = importlib.util.spec_from_file_location("gen_configs_under_test", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _main(*argv: str) -> subprocess.CompletedProcess:
    """The tool's ``main`` in this process, as ``_tool`` reports it: exit code, stdout, stderr.
    For the argument cases, which would otherwise pay the subprocess's imports each."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = _tool_module().main([str(a) for a in argv])
        except SystemExit as e:
            rc = e.code
    return subprocess.CompletedProcess(argv, rc, out.getvalue(), err.getvalue())


def _ok(r: subprocess.CompletedProcess) -> None:
    """A tool run that must succeed."""
    assert r.returncode == 0, r.stderr


def _charged_bench(monkeypatch):
    """Give the grid's bench rows a ledger category instead of ``uncharged`` (``read_queue``
    accepts either on a CPU-only row), for the write's atomicity, not its bytes."""
    real = grid.queue_rows

    def rows(phase, runs):
        return [
            {**r, "budget_category": "reserve/tuning"} if r["kind"] == "bench" else r
            for r in real(phase, runs)
        ]

    monkeypatch.setattr(grid, "queue_rows", rows)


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


def _phase_on_disk(root: Path, phase: str, g3=None):
    """``root/configs`` + ``root/results`` holding cells.csv and one phase's set, written exactly
    as ``write_grid`` writes them."""
    g3 = synthetic_g3(swaps=SC_B) if g3 is None else g3
    out, results = root / "configs", root / "results"
    if not (results / "cells.csv").exists():
        _cells_file(results / "cells.csv", g3)
    runs = grid_runs(g3)[phase]
    genset.write_set(
        f"{phase}a",
        runs,
        queue_rows(phase, runs),
        out_root=out,
        manifest=f"MANIFEST-{phase}.sha256",
    )
    return out, results


def _p6_on_disk(root: Path, g3=None):
    """``root/configs`` + ``root/results`` holding cells.csv and the P6 set."""
    return _phase_on_disk(root, "p6", g3)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256sum_c(root: Path, manifest: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["sha256sum", "-c", manifest], cwd=root, capture_output=True, text=True, check=False
    )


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
    # the cells must be the record's own: the pre-G3 list under g3.swaps (Minor 7)
    with pytest.raises(ValueError, match="sc35b"):
        cells_rows(replace(synthetic_g3(swaps=SC_B), swaps={}))
    with pytest.raises(ValueError, match="sc35c"):
        cells_rows(replace(synthetic_g3(swaps=SC_B), swaps={"sc35": "sc35c"}))
    # out of the grid: exactly the anchors and the dropped slot's three cells
    l1 = synthetic_g3(dropped="adult")
    with pytest.raises(ValueError, match="adult__b1"):
        cells_rows(replace(l1, dropped=None))
    with pytest.raises(ValueError, match="helena__b"):
        cells_rows(replace(l1, dropped="helena"))
    with pytest.raises(ValueError, match="cifar100"):
        cells_rows(replace(g3, dropped="cifar100"))
    one_out = tuple(replace(c, in_grid=False) if c.cell_id == "forda__b2" else c for c in g3.cells)
    with pytest.raises(ValueError, match="forda__b2"):
        cells_rows(replace(g3, cells=one_out))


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
        probed = sum(
            budget.probed_checkpoints(parse_run_id(r), hfix=cfg["horizon"]["hfix"])
            for r, cfg in _all_train(runs).items()
        )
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
    # The one refusal is the bad row planted in the LAST phase's queue.
    _charged_bench(monkeypatch)
    charged = grid.queue_rows

    def bad_p7(phase, runs):
        rows = charged(phase, runs)
        if phase == "p7":
            rows[0] = {**rows[0], "budget_category": "row99/bogus"}
        return rows

    monkeypatch.setattr(grid, "queue_rows", bad_p7)
    out, results = tmp_path / "configs", tmp_path / "results"
    with pytest.raises(ValueError, match=r"p7a\.csv.*row99/bogus"):
        write_grid(synthetic_g3(swaps=SC_B), out_root=out, results_root=results)
    assert _tree(tmp_path) == {}


@pytest.mark.slow  # 11-12 s: five whole-grid writes, two of them refused and one crashed
def test_write_grid_is_all_or_nothing(tmp_path, monkeypatch):
    # R-T23b: a conflict in any phase leaves the tree byte-unchanged; a crash part-way leaves a
    # prefix that the same call completes, byte for byte as an uninterrupted write
    _charged_bench(monkeypatch)
    g3 = synthetic_g3(swaps=SC_B)
    out, results = tmp_path / "grid" / "configs", tmp_path / "grid" / "results"
    (out / "runs").mkdir(parents=True)
    stale = out / "runs" / "p5-helena-b1-jepa-s9.yaml"  # a p5 config that no queue lists
    stale.write_text("x: 1\n", encoding="utf-8")
    snap = _tree(tmp_path)
    with pytest.raises(ValueError, match="p5-helena-b1-jepa-s9"):
        write_grid(g3, out_root=out, results_root=results)
    assert _tree(tmp_path) == snap
    stale.unlink()
    edited = out / "runs" / "p4-sc35b-b1-jepa-s0.yaml"  # a hand-edited p4 config
    edited.write_text("edited: true\n", encoding="utf-8")
    snap = _tree(tmp_path)
    with pytest.raises(FileExistsError, match="p4-sc35b-b1-jepa-s0"):
        write_grid(g3, out_root=out, results_root=results)
    assert _tree(tmp_path) == snap
    edited.unlink()

    clean = tmp_path / "clean"
    write_grid(g3, out_root=clean / "configs", results_root=clean / "results")
    reference = _tree(clean)
    # R-T23f: P7 pins nothing, so it has no manifest; every manifest written checks
    assert "configs/runs/MANIFEST-p7.sha256" not in reference
    for phase in TRAIN:
        r = _sha256sum_c(clean, f"configs/runs/MANIFEST-{phase}.sha256")
        assert r.returncode == 0 and r.stdout.count(": OK\n") == len(r.stdout.splitlines())

    real = genset.atomic_write_bytes

    def crash_at_p4_queue(path, data):
        if Path(path).name == "p4a.csv":
            raise OSError("simulated crash")
        real(path, data)

    monkeypatch.setattr(genset, "atomic_write_bytes", crash_at_p4_queue)
    with pytest.raises(OSError, match="simulated crash"):
        write_grid(g3, out_root=out, results_root=results)
    partial = _tree(tmp_path / "grid")
    assert {k for k in partial if k.startswith("configs/queues/")} == {
        "configs/queues/p2a.csv",
        "configs/queues/p3a.csv",
    }
    assert not any(k.startswith(("configs/runs/p5-", "configs/runs/p6-")) for k in partial)
    assert all(reference[k] == v for k, v in partial.items())  # a prefix of the clean write
    monkeypatch.setattr(genset, "atomic_write_bytes", real)
    write_grid(g3, out_root=out, results_root=results)
    assert _tree(tmp_path / "grid") == reference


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
    assert not (out / "runs" / "MANIFEST-p7.sha256").exists()  # R-T23f
    for phase in TRAIN:
        pins = genset.read_manifest(out / "runs" / f"MANIFEST-{phase}.sha256")
        assert set(pins) == {f"configs/runs/{rid}.yaml" for rid in runs[phase]}
        r = _sha256sum_c(tmp_path, f"configs/runs/MANIFEST-{phase}.sha256")
        assert r.returncode == 0 and r.stdout.count(": OK\n") == len(pins), r.stdout
    snap = _tree(tmp_path)
    assert write_grid(g3, out_root=out, results_root=results) == []  # a repeat is a no-op
    assert _tree(tmp_path) == snap
    with pytest.raises(FileExistsError, match="cells.csv"):  # G3 never re-decides
        write_grid(synthetic_g3(swaps={"sc35": "sc35c"}), out_root=out, results_root=results)
    assert _tree(tmp_path) == snap


def _is_p1(rel: str) -> bool:
    """``rel`` (under ``configs/``) is P1's: a P1 config, a P1 queue, or P1's manifest."""
    return rel.startswith(("runs/p1-", "queues/p1")) or rel == "runs/MANIFEST-p1.sha256"


def _configs_less_the_grid(src: str, names: list[str]) -> set[str]:
    """``shutil.copytree`` ignore: in ``configs/runs`` and ``configs/queues``, what P1 does not
    own (the grid G3 committed: p2-p7 queues, configs and manifests). The layers stay."""
    where = Path(src).relative_to(REPO / "configs").as_posix()
    if where not in ("runs", "queues"):
        return set()
    return {name for name in names if not _is_p1(f"{where}/{name}")}


def test_grid_generation_leaves_p1_bytes(tmp_path):
    # Review Focus 4 (X0.4): the generator and the widened schema leave every P1 byte as it is.
    # The scratch repo holds the real configs/ as G3 found it: the layers and all of P1's
    # committed state (p1a, p1b). The grid G3 committed is left out, and so is results/ (its
    # cells.csv): the grid is generated once, so a second, synthetic grid would be refused.
    # write_grid writes results/ (cells.csv), it reads nothing there.
    root = tmp_path / "repo"
    shutil.copytree(REPO / "configs", root / "configs", ignore=_configs_less_the_grid)
    p1_before = {rel: data for rel, data in _tree(root / "configs").items() if _is_p1(rel)}
    write_grid(
        synthetic_g3(swaps=SC_B),
        out_root=root / "configs",
        layers_root=root / "configs",
        results_root=root / "results",
    )
    r = _sha256sum_c(root, "configs/runs/MANIFEST-p1.sha256")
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


def _draft_pins(results: Path, n: int) -> dict[str, str]:
    """Amendment n's draft prereg manifest, less the MANIFEST-v1 lines it carries verbatim."""
    draft = genset.read_manifest(results / f"amendment-{n}-draft" / f"MANIFEST-v1.{n}.sha256.draft")
    v1 = genset.read_manifest(REPO / "prereg" / "MANIFEST-v1.sha256")
    assert {k: draft[k] for k in v1} == v1
    return {k: v for k, v in draft.items() if k not in v1}


def _prereg_v1(root: Path) -> Path:
    """``root/prereg`` holding MANIFEST-v1 only: no amendment filed, the state the RD-C5 and
    ladder tests start from. Never the repository's ``prereg/`` (the re-emits' default
    ``prereg_root``), which moves on as the study files amendments (MANIFEST-v1.1 at G3, then
    v1.2, ...): a draft would build on its newest manifest and carry the pins of the study's
    grid files, which a scratch tree does not hold, and a filed amendment N would refuse N.
    MANIFEST-v1 itself never changes (prereg-v1 pins it, PF04)."""
    prereg = root / "prereg"
    prereg.mkdir(exist_ok=True)
    shutil.copy(REPO / "prereg" / "MANIFEST-v1.sha256", prereg)
    return prereg


@pytest.fixture
def tool_prereg(tmp_path, monkeypatch) -> Path:
    """``tmp_path/prereg`` (:func:`_prereg_v1`), as the prereg directory of the tool run in this
    process (:func:`_main`). The amendment modes call the re-emits without a ``prereg_root``, so
    they read its default, the repository's ``prereg/`` (``grid.PREREG``), and the tool has no
    flag for another: for this test, that default names the scratch one."""
    prereg = _prereg_v1(tmp_path)
    defaults = {
        name: fn.__kwdefaults__
        for name, fn in vars(grid).items()
        if inspect.isfunction(fn)
        and fn.__module__ == grid.__name__
        and "prereg_root" in (fn.__kwdefaults__ or {})
    }
    modes = {"micro_batch_override", "drop_continuation", "drop_attentive", "drop_anchor_b3"}
    assert modes | {"draft_manifest"} <= set(defaults)
    for kwdefaults in defaults.values():
        assert kwdefaults["prereg_root"] == grid.PREREG
        monkeypatch.setitem(kwdefaults, "prereg_root", prereg)
    return prereg


@pytest.mark.usefixtures("tool_prereg")
def test_rd_c5_override_needs_amendment(tmp_path):
    # RD-C5 [frozen reading]: an OOM that recurs at the G3 micro-batch re-runs the WHOLE
    # (cell, arm) set at a lower one, under a new amendment number; never without one
    out, results = _p6_on_disk(tmp_path)
    runs_root = tmp_path / "runs"
    (runs_root / "p6-cifar100-b1-jepa-s1").mkdir(parents=True)  # started at the old batch
    r = _tool("--micro-batch-override", "cifar100__b1:jepa:128", "--out", out)  # the real tool
    assert r.returncode == 2 and "--amendment" in r.stderr
    before, everything = _tree(out), _tree(tmp_path)
    ids = [f"p6-cifar100-b1-jepa-s{k}" for k in (0, 1, 2)]
    common = ("--out", out, "--results-root", results, "--runs-root", runs_root)
    for argv, why in (
        (("cifar100__b1:jepa:128", "--amendment", "1"), "amendment"),  # not above 1
        (("cifar100__b1:jepa:256", "--amendment", "2"), "lower"),  # not a fallback
        (("cifar100__b2:jepa:128", "--amendment", "2"), "cifar100__b2"),  # no such set
        (("cifar100__b1:sup:128", "--amendment", "2"), "sup"),  # the anchor trains Arm P only
        (("cifar100__b1-jepa-128", "--amendment", "2"), "CELL:ARM:N"),
    ):
        r = _main("--micro-batch-override", *argv, *common)
        assert r.returncode == 2 and why in r.stderr, (argv, r.stderr)
        assert _tree(tmp_path) == everything
    r = _main("--micro-batch-override", "cifar100__b1:jepa:128", "--amendment", "2", *common)
    assert r.returncode == 0, r.stderr
    # R-T23e: the set's started run, and what the executor does with it; R-T23d (c): PF05
    assert "p6-cifar100-b1-jepa-s1" in r.stdout and ".failed.{n}" in r.stdout
    _assert_filing_notice(r.stdout, 2, results)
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
    assert _sha256sum_c(tmp_path, "configs/runs/MANIFEST-p6.sha256").returncode == 0
    # R-T23d (a): the old manifest still checks, through its record
    assert genset.verify_record(out, 2, "MANIFEST-p6.sha256") == 6
    assert _sha256sum_c(tmp_path, f"configs/{record}/MANIFEST-p6.sha256").returncode != 0
    # R-T23d (c): amendment 2's draft prereg manifest pins the new per-phase manifest and records
    pins = _draft_pins(results, 2)
    assert set(pins) == {
        "configs/runs/MANIFEST-p6.sha256",
        f"configs/{record}/MANIFEST-p6.sha256",
        *(f"configs/{record}/{rid}.yaml" for rid in ids),
    }
    assert all(_sha(tmp_path / rel) == digest for rel, digest in pins.items())

    r = _main("--micro-batch-override", "cifar100__b1:jepa:128", "--amendment", "2", *common)
    assert r.returncode == 0 and _tree(out) == after  # the same amendment again: a no-op


def _assert_filing_notice(stdout: str, n: int, results: Path) -> None:
    """R-T23d (c) and N2: the PF05 line, then the executor's filing step right under it."""
    lines = stdout.splitlines()
    pf05 = f"PF05 refuses every queue row until amendment {n} is filed and tagged (prereg-v1.{n})"
    assert pf05 in lines, stdout
    notice = lines[lines.index(pf05) + 1]
    draft = results / f"amendment-{n}-draft" / f"MANIFEST-v1.{n}.sha256.draft"
    for needle in (f"amendment {n}'s .md", str(draft), f"prereg/MANIFEST-v1.{n}.sha256"):
        assert needle in notice, (needle, notice)
    assert notice.index(str(draft)) < notice.index(f"prereg/MANIFEST-v1.{n}.sha256")


def _file(prereg: Path, results: Path, n: int, md: str) -> None:
    """File amendment n as the executor does: its draft prereg manifest plus the pin of its own
    text, ``prereg/{md}``, as ``prereg/MANIFEST-v1.{n}.sha256``."""
    (prereg / md).write_text(f"# Amendment {n}\n", "utf-8")
    entries = genset.read_manifest(
        results / f"amendment-{n}-draft" / f"MANIFEST-v1.{n}.sha256.draft"
    )
    entries[f"prereg/{md}"] = _sha(prereg / md)
    text = "".join(f"{entries[k]}  {k}\n" for k in sorted(entries))
    (prereg / f"MANIFEST-v1.{n}.sha256").write_text(text, "utf-8")


def test_amendments_are_filed_in_order(tmp_path, tool_prereg):
    # N1: amendment N waits while a lower amendment that has records under runs/superseded/ is
    # unfiled (no prereg MANIFEST-v1.M.sha256): N's draft builds on the newest filed manifest,
    # so it would leave M's pins out, and M's own draft would go stale under N's writes.
    # One scratch prereg/ throughout, MANIFEST-v1 only at first, for the tool too (tool_prereg).
    out, results = _p6_on_disk(tmp_path)
    runs_root, prereg = tmp_path / "runs", tool_prereg
    common = {
        "out_root": out,
        "results_root": results,
        "runs_root": runs_root,
        "prereg_root": prereg,
    }
    micro_batch_override("cifar100__b1:jepa:128", amendment=2, **common)
    snap = _tree(tmp_path)
    for refused in (
        lambda **kw: micro_batch_override("cifar100__b3:jepa:64", amendment=3, **kw),
        lambda **kw: drop_continuation(["p6"], amendment=3, **kw),
    ):
        with pytest.raises(UsageRefusal, match=r"amendment\(s\) \[2\] .* not filed"):
            refused(**common)
        assert _tree(tmp_path) == snap
    with pytest.raises(UsageRefusal, match="MANIFEST-v1.2.sha256"):
        grid.draft_manifest(3, out_root=out, results_root=results, prereg_root=prereg)
    argv = ("p6", "--amendment", "3", "--out", out, "--results-root", results)
    r = _main("--ladder-drop-hfix", *argv, "--runs-root", runs_root)
    assert r.returncode == 2 and "MANIFEST-v1.2.sha256" in r.stderr, r.stderr
    assert _tree(tmp_path) == snap
    # amendment 2 itself is unfiled but not lower: it may still run (here a no-op repeat)
    assert micro_batch_override("cifar100__b1:jepa:128", amendment=2, **common).written == ()

    _file(prereg, results, 2, "amendment-2-oom.md")  # amendment 2 filed: MANIFEST-v1 and v1.2
    b3 = micro_batch_override("cifar100__b3:jepa:64", amendment=3, **common)
    assert (b3.amendment, b3.started) == (3, ())
    assert sorted(p.name for p in b3.written if p.parent == out / "runs") == [
        f"p6-cifar100-b3-jepa-s{k}.yaml" for k in (0, 1, 2)
    ]
    # each record still checks with a later amendment's on top
    assert genset.verify_record(out, 2, "MANIFEST-p6.sha256") == 6
    assert genset.verify_record(out, 3, "MANIFEST-p6.sha256") == 6
    # amendment 3's draft builds on the filed v1.2: its pins (amendment 2's records and .md) are
    # carried, the per-phase manifest's moves to its current bytes, and amendment 3's are added
    v1 = genset.read_manifest(prereg / "MANIFEST-v1.sha256")
    v12 = genset.read_manifest(prereg / "MANIFEST-v1.2.sha256")
    a3 = "configs/runs/superseded/amendment-3"
    pins = _draft_pins(results, 3)
    assert set(pins) == (set(v12) - set(v1)) | {
        f"{a3}/MANIFEST-p6.sha256",
        *(f"{a3}/p6-cifar100-b3-jepa-s{k}.yaml" for k in (0, 1, 2)),
    }
    assert "prereg/amendment-2-oom.md" in pins
    assert pins["configs/runs/MANIFEST-p6.sha256"] != v12["configs/runs/MANIFEST-p6.sha256"]
    assert all(_sha(tmp_path / rel) == digest for rel, digest in pins.items())
    # and amendment 4 waits for 3
    snap = _tree(tmp_path)
    with pytest.raises(UsageRefusal, match=r"amendment\(s\) \[3\]"):
        drop_continuation(["p6"], amendment=4, **common)
    assert _tree(tmp_path) == snap


def test_rd_c5_override_resumes_after_a_crash(tmp_path, monkeypatch):
    # Minor 1: a crash between the config writes and the manifest rewrite leaves live configs
    # their pins do not match; the same call again finishes the supersede, byte for byte
    # Each tree has its own prereg/ (MANIFEST-v1 only), so both drafts build on the same base.
    spec, n = "cifar100__b1:jepa:128", 2
    runs_root = tmp_path / "runs"
    clean_out, clean_results = _p6_on_disk(tmp_path / "clean")
    micro_batch_override(
        spec,
        amendment=n,
        out_root=clean_out,
        results_root=clean_results,
        runs_root=runs_root,
        prereg_root=_prereg_v1(tmp_path / "clean"),
    )
    out, results = _p6_on_disk(tmp_path / "crash")
    common = {
        "out_root": out,
        "results_root": results,
        "runs_root": runs_root,
        "prereg_root": _prereg_v1(tmp_path / "crash"),
    }
    real = genset.atomic_write_bytes

    def crash(path, data):
        if Path(path) == out / "runs" / "MANIFEST-p6.sha256":
            raise OSError("simulated crash before the manifest rewrite")
        real(path, data)

    monkeypatch.setattr(genset, "atomic_write_bytes", crash)
    with pytest.raises(OSError, match="simulated crash"):
        micro_batch_override(spec, amendment=n, **common)
    monkeypatch.setattr(genset, "atomic_write_bytes", real)
    assert _sha256sum_c(tmp_path / "crash", "configs/runs/MANIFEST-p6.sha256").returncode != 0
    snap = _tree(tmp_path / "crash")
    with pytest.raises(UsageRefusal, match=r"amendment\(s\) \[2\]"):  # N1: 2 is unfiled
        micro_batch_override(spec, amendment=3, **common)
    prereg = tmp_path / "prereg"  # even with a MANIFEST-v1.2 in place, only 2 may resume it
    prereg.mkdir()
    for name in ("MANIFEST-v1.sha256", "MANIFEST-v1.2.sha256"):
        shutil.copy(REPO / "prereg" / "MANIFEST-v1.sha256", prereg / name)
    with pytest.raises(ValueError, match="edit under amendment 3 does not give its pinned"):
        micro_batch_override(spec, amendment=3, **{**common, "prereg_root": prereg})
    assert _tree(tmp_path / "crash") == snap
    micro_batch_override(spec, amendment=n, **common)
    assert _tree(tmp_path / "crash") == _tree(tmp_path / "clean")


@pytest.mark.usefixtures("tool_prereg")
def test_rd_c5_override_reemits_the_sweep_too(tmp_path):
    g3 = synthetic_g3(swaps=SC_B)
    out, results = tmp_path / "configs", tmp_path / "results"
    write_grid(g3, out_root=out, results_root=results)
    before = _tree(out)
    argv = ("forda__b1:sup:128", "--amendment", "2", "--out", out, "--results-root", results)
    _ok(_main("--micro-batch-override", *argv, "--runs-root", tmp_path / "runs"))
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
    assert genset.verify_record(out, 2, "MANIFEST-p2.sha256") == len(grid_runs(g3)["p2"])


def test_ladder_drop_hfix(tmp_path, tool_prereg):
    # C G-15 (ladder item 3): the seed-0 P configs of the named phases lose the continuation
    # under the amendment; a run already started keeps its config (nothing changes mid-run)
    out, results = _p6_on_disk(tmp_path)
    runs_root = tmp_path / "runs"
    (runs_root / "p6-cifar100-b1-jepa-s0").mkdir(parents=True)  # started: it keeps its hfix
    before = _tree(out)
    common = {
        "out_root": out,
        "results_root": results,
        "runs_root": runs_root,
        "prereg_root": tool_prereg,
    }
    with pytest.raises(ValueError, match="amendment"):
        drop_continuation(["p6"], amendment=1, **common)
    with pytest.raises(ValueError, match="p1"):
        drop_continuation(["p1"], amendment=2, **common)
    assert _tree(out) == before
    r = _main("--ladder-drop-hfix", "p6", "--out", out)
    assert r.returncode == 2 and "--amendment" in r.stderr
    argv = ("p6", "--amendment", "2", "--out", out, "--results-root", results)
    r = _main("--ladder-drop-hfix", *argv, "--runs-root", runs_root)
    assert r.returncode == 0, r.stderr
    assert "keep their continuation: p6-cifar100-b1-jepa-s0" in r.stdout
    _assert_filing_notice(r.stdout, 2, results)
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
    assert genset.verify_record(out, 2, "MANIFEST-p6.sha256") == 6
    assert "configs/runs/MANIFEST-p6.sha256" in _draft_pins(results, 2)
    # a run with only a retired attempt (.failed.1) has started too; a repeat is a no-op
    shutil.rmtree(runs_root / "p6-cifar100-b1-jepa-s0")
    (runs_root / "p6-cifar100-b1-jepa-s0.failed.1").mkdir()
    again = drop_continuation(["p6"], amendment=2, **common)
    assert (again.written, again.started) == ((), ("p6-cifar100-b1-jepa-s0",))
    assert _tree(out) == after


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
        prereg_root=_prereg_v1(tmp_path),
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


# --------------------------------------------------------------------------- ladder items 1, 2

B1_IDS = tuple(f"p6-cifar100-b1-jepa-s{k}" for k in (0, 1, 2))
B3_IDS = tuple(f"p6-cifar100-b3-jepa-s{k}" for k in (0, 1, 2))


def _p_s0_finals(runs: dict[str, dict]) -> set[str]:
    return {
        rid
        for rid, cfg in runs.items()
        if (cfg["run"]["kind"], cfg["run"]["arm"], cfg["run"]["seed"]) == ("final", "jepa", 0)
    }


def _file_grid(root: Path, out: Path) -> Path:
    """``root/prereg`` with MANIFEST-v1 and amendment 1 filed as the grid freeze files it:
    MANIFEST-v1.1 pins, besides v1's lines, every queue and per-phase manifest under ``out``
    (``draft_amendment``'s grid files; this copy writes no g3.json or cells.csv pin)."""
    prereg = _prereg_v1(root)
    entries = genset.read_manifest(prereg / "MANIFEST-v1.sha256")
    grid_files = [*(out / "queues").glob("*.csv"), *(out / "runs").glob("MANIFEST-p*.sha256")]
    for path in grid_files:
        entries[path.relative_to(out.parent).as_posix()] = _sha(path)
    text = "".join(f"{entries[k]}  {k}\n" for k in sorted(entries))
    (prereg / "MANIFEST-v1.1.sha256").write_text(text, "utf-8")
    return prereg


def test_ladder_drop_attentive_reemits_unstarted_s0_finals(tmp_path):
    # Ladder item 2 (05 section 5.6; RD-C6): in each named phase every P seed-0 final not yet
    # started is re-emitted with eval.attentive false under the amendment, its old bytes kept in
    # the record. A started run keeps its config (nothing changes mid-run): Reemit.started.
    g3 = synthetic_g3(swaps=SC_B)
    out, results = tmp_path / "configs", tmp_path / "results"
    write_grid(g3, out_root=out, results_root=results)
    runs_root, started = tmp_path / "runs", "p2-forda-b1-jepa-s0"
    (runs_root / started).mkdir(parents=True)
    before = _tree(out)
    common = {
        "out_root": out,
        "results_root": results,
        "runs_root": runs_root,
        "prereg_root": _prereg_v1(tmp_path),
    }
    for phases, n, why in (
        (["p2"], 1, "amendment"),
        (["p1"], 2, "p1"),
        (["p7"], 2, "p7"),
        ([], 2, "phases"),
    ):
        with pytest.raises(UsageRefusal, match=why):
            drop_attentive(phases, amendment=n, **common)
    assert _tree(out) == before
    r = drop_attentive(["p2", "p5"], amendment=2, **common)
    runs = grid_runs(g3)
    p_s0 = _p_s0_finals(runs["p2"]) | _p_s0_finals(runs["p5"])
    assert len(p_s0) == 9 + 9 and started in p_s0
    after = _tree(out)
    record = "runs/superseded/amendment-2/"
    reemitted = {f"runs/{rid}.yaml" for rid in p_s0 - {started}}
    changed = {k for k in before if after[k] != before[k]}
    assert changed == reemitted | {"runs/MANIFEST-p2.sha256", "runs/MANIFEST-p5.sha256"}
    assert {k for k in after if k.startswith(record)} == {
        record + k.removeprefix("runs/") for k in changed
    }
    for k in reemitted:  # the bit and the amendment changed, nothing else; the old bytes kept
        old, new = yaml.safe_load(before[k]), yaml.safe_load(after[k])
        assert new == {**old, "eval": {"attentive": False}, "run": {**old["run"], "amendment": 2}}
        assert from_dict(new, cells_csv=results / "cells.csv").attentive is False
        assert after[record + k.removeprefix("runs/")] == before[k]
    assert "eval" not in yaml.safe_load(after[f"runs/{started}.yaml"])
    assert (r.amendment, r.started) == (2, (started,))
    assert {k for k in after if k.startswith("queues/")} == {k for k in before if "queues/" in k}
    assert all(after[k] == before[k] for k in before if k.startswith("queues/"))
    # the records verify, the live manifests check, and the draft pins both
    for phase in ("p2", "p5"):
        manifest = f"MANIFEST-{phase}.sha256"
        assert genset.verify_record(out, 2, manifest) == len(runs[phase])
        assert _sha256sum_c(tmp_path, f"configs/runs/{manifest}").returncode == 0
    assert r.draft == results / "amendment-2-draft" / "MANIFEST-v1.2.sha256.draft"
    pins = _draft_pins(results, 2)
    assert {"configs/runs/MANIFEST-p2.sha256", "configs/runs/MANIFEST-p5.sha256"} <= set(pins)
    assert {f"configs/{record}{k.removeprefix('runs/')}" for k in changed} <= set(pins)
    assert all(_sha(tmp_path / rel) == digest for rel, digest in pins.items())
    # A repeat is a no-op. A phase with no unstarted P seed-0 final left (all re-emitted, or
    # P6, which has none) re-emits nothing: an empty Reemit, not a refusal.
    again = drop_attentive(["p2", "p5"], amendment=2, **common)
    assert (again.written, again.started) == ((), (started,))
    assert drop_attentive(["p6"], amendment=2, **common).written == ()
    assert _tree(out) == after


def test_ladder_drop_anchor_b3_removes_rows_and_refuses_once_started(tmp_path):
    # Ladder item 1 (05 section 5.6; RD-C6): every cifar100__b3 row leaves p6a.csv; its configs,
    # the old queue and the old manifest move to amendment N's record (never deleted), and
    # MANIFEST-p6 is rewritten without them. Refused once any b3-anchor run has started (a run
    # directory, or only a retired .failed.{n}): RD-B10 reads a b3 anchor with no rows as dropped
    # and one with rows but no slopes as not evaluable, so a partial drop is never made.
    g3 = synthetic_g3(swaps=SC_B)
    out, results = _p6_on_disk(tmp_path, g3)
    runs_root, prereg = tmp_path / "runs", _prereg_v1(tmp_path)
    common = {
        "out_root": out,
        "results_root": results,
        "runs_root": runs_root,
        "prereg_root": prereg,
    }
    before, everything = _tree(out), _tree(tmp_path)
    with pytest.raises(UsageRefusal, match="amendment"):
        drop_anchor_b3(amendment=1, **common)
    for started in (B3_IDS[2], f"{B3_IDS[1]}.failed.1"):
        (runs_root / started).mkdir(parents=True)
        with pytest.raises(UsageRefusal, match=r"has started.*RD-B10"):
            drop_anchor_b3(amendment=2, **common)
        assert _tree(tmp_path) == everything
        shutil.rmtree(runs_root / started)
    (runs_root / B1_IDS[0]).mkdir(parents=True)  # a started b1 run is no reason to refuse
    r = drop_anchor_b3(amendment=2, **common)
    assert (r.amendment, r.started) == (2, ())
    after = _tree(out)
    record = "runs/superseded/amendment-2/"
    for rid in B3_IDS:  # moved, never deleted
        assert f"runs/{rid}.yaml" not in after
        assert after[f"{record}{rid}.yaml"] == before[f"runs/{rid}.yaml"]
    assert after[f"{record}p6a.csv"] == before["queues/p6a.csv"]
    assert after[f"{record}MANIFEST-p6.sha256"] == before["runs/MANIFEST-p6.sha256"]
    assert {k for k in after if k.startswith(record)} == {
        f"{record}{name}"
        for name in ("p6a.csv", "MANIFEST-p6.sha256", *(f"{i}.yaml" for i in B3_IDS))
    }
    # the queue keeps b1's rows, renumbered, and still reads; b1's configs are untouched
    assert tuple(row.run_id for row in read_queue(out / "queues" / "p6a.csv")) == B1_IDS
    b1_rows = [row for row in queue_rows("p6", grid_runs(g3)["p6"]) if row["run_id"] in B1_IDS]
    assert after["queues/p6a.csv"] == genset.queue_text(b1_rows).encode()
    assert all(after[f"runs/{rid}.yaml"] == before[f"runs/{rid}.yaml"] for rid in B1_IDS)
    live = genset.read_manifest(out / "runs" / "MANIFEST-p6.sha256")
    assert sorted(Path(rel).stem for rel in live) == list(B1_IDS)
    assert _sha256sum_c(tmp_path, "configs/runs/MANIFEST-p6.sha256").returncode == 0
    assert genset.verify_record(out, 2, "MANIFEST-p6.sha256") == 6  # the old manifest checks
    # the draft pins the new queue (MANIFEST-v1.1 pins the old one), the new manifest, the record
    pins = _draft_pins(results, 2)
    assert set(pins) == {
        "configs/queues/p6a.csv",
        "configs/runs/MANIFEST-p6.sha256",
        *(f"configs/{k}" for k in after if k.startswith(record)),
    }
    assert all(_sha(tmp_path / rel) == digest for rel, digest in pins.items())
    # a repeat is a no-op; a later amendment is refused: b3 is already dropped
    again = drop_anchor_b3(amendment=2, **common)
    assert (again.written, again.started) == ((), ()) and _tree(out) == after
    _file(prereg, results, 2, "amendment-2-ladder.md")  # amendment 2 filed: MANIFEST-v1 and v1.2
    snap = _tree(out)
    with pytest.raises(UsageRefusal, match="already dropped under amendment 2"):
        drop_anchor_b3(amendment=3, **common)
    assert _tree(out) == snap


@pytest.mark.parametrize("crash", ["queue", "remove", "manifest"])
def test_rd_c6_drop_anchor_b3_resumes_after_a_crash(tmp_path, monkeypatch, crash):
    # RD-C6, all or nothing: a crash before the queue rewrite, between two config moves or before
    # the manifest rewrite leaves a state the same call completes byte for byte; the record is
    # written first, so no b3 byte is ever lost. With amendment 1 filed, the resumed call checks
    # the queue and the manifest through N's record of them once the live ones moved (Minor 3).
    runs_root = tmp_path / "runs"
    clean_out, clean_results = _p6_on_disk(tmp_path / "clean")
    drop_anchor_b3(
        amendment=2,
        out_root=clean_out,
        results_root=clean_results,
        runs_root=runs_root,
        prereg_root=_file_grid(tmp_path / "clean", clean_out),
    )
    out, results = _p6_on_disk(tmp_path / "crash")
    common = {
        "out_root": out,
        "results_root": results,
        "runs_root": runs_root,
        "prereg_root": _file_grid(tmp_path / "crash", out),
    }
    real_write, real_unlink = genset.atomic_write_bytes, Path.unlink
    target = {"queue": out / "queues" / "p6a.csv", "manifest": out / "runs" / "MANIFEST-p6.sha256"}

    def write(path, data):
        if Path(path) == target.get(crash):
            raise OSError("simulated crash")
        real_write(path, data)

    unlinked = []

    def unlink(self, *a, **kw):
        if crash == "remove" and self.parent == out / "runs":
            if unlinked:
                raise OSError("simulated crash")
            unlinked.append(self)
        real_unlink(self, *a, **kw)

    monkeypatch.setattr(genset, "atomic_write_bytes", write)
    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises(OSError, match="simulated crash"):
        drop_anchor_b3(amendment=2, **common)
    monkeypatch.setattr(genset, "atomic_write_bytes", real_write)
    monkeypatch.setattr(Path, "unlink", real_unlink)
    record = out / "runs" / "superseded" / "amendment-2"
    assert all((record / f"{rid}.yaml").is_file() for rid in B3_IDS)  # the record came first
    assert _tree(tmp_path / "crash") != _tree(tmp_path / "clean")
    drop_anchor_b3(amendment=2, **common)
    assert _tree(tmp_path / "crash") == _tree(tmp_path / "clean")


SECOND_CHANGES = {  # (phase, a completed change under N, the change under N that crashes)
    "items-2-3-on-p2": (  # the reviewer's crash point
        "p2",
        lambda **kw: drop_attentive(["p2"], **kw),
        lambda **kw: drop_continuation(["p2"], **kw),
    ),
    "items-1-3-on-p6": (
        "p6",
        lambda **kw: drop_anchor_b3(**kw),
        lambda **kw: drop_continuation(["p6"], **kw),
    ),
    "items-3-1-on-p6": (
        "p6",
        lambda **kw: drop_continuation(["p6"], **kw),
        lambda **kw: drop_anchor_b3(**kw),
    ),
    "rd-c5-twice": (
        "p6",
        lambda **kw: micro_batch_override("cifar100__b1:jepa:128", **kw),
        lambda **kw: micro_batch_override("cifar100__b1:jepa:64", **kw),
    ),
}


def _crash_at(monkeypatch, path: Path):
    """Make genset's writes fail at ``path`` (a crash at that write); returns the undo."""
    real = genset.atomic_write_bytes

    def write(p, data):
        if Path(p) == path:
            raise OSError("simulated crash")
        real(p, data)

    monkeypatch.setattr(genset, "atomic_write_bytes", write)
    return lambda: monkeypatch.setattr(genset, "atomic_write_bytes", real)


def _crashed_second_change(root: Path, monkeypatch, case: str) -> dict:
    """``root`` holding ``case``'s phase after its first change and a crash of its second at the
    per-phase manifest write; returns the calls' common keywords."""
    phase, first, second = SECOND_CHANGES[case]
    out, results = _phase_on_disk(root, phase)
    common = {"amendment": 2, "out_root": out, "results_root": results,
              "runs_root": root.parent / "runs", "prereg_root": _file_grid(root, out)}  # fmt: skip
    first(**common)
    undo = _crash_at(monkeypatch, out / "runs" / f"MANIFEST-{phase}.sha256")
    with pytest.raises(OSError, match="simulated crash"):
        second(**common)
    undo()
    return common


@pytest.mark.parametrize("case", list(SECOND_CHANGES))
def test_r_x12c_a_crash_in_a_second_change_under_n_resumes(tmp_path, monkeypatch, case):
    # Ruling R-X12c: one unfiled N may change a config twice (R-X12a), so a crash in the second
    # change, after its config writes and before the manifest write, leaves configs that match
    # neither their live pin (the first change's bytes) nor N's record (the bytes before N).
    # _phase_set accepts them because undoing the rerun call's own edit gives the pinned bytes
    # (ruling R-X12e, which replaced R-X12c's ladder-field test), and they state run.amendment
    # N. Rerunning the call that crashed then completes it byte for
    # byte as a clean run: the manifest re-pins them, no record is written or rewritten, every
    # record verifies and the draft's pins hold. The p6 orders touch no config twice; they pin
    # that items 1 and 3 resume in either order.
    phase, first, second = SECOND_CHANGES[case]
    clean = tmp_path / "clean"
    out, results = _phase_on_disk(clean, phase)
    common = {"amendment": 2, "out_root": out, "results_root": results,
              "runs_root": tmp_path / "runs", "prereg_root": _file_grid(clean, out)}  # fmt: skip
    first(**common)
    second(**common)
    crash = tmp_path / "crash"
    common = _crashed_second_change(crash, monkeypatch, case)
    manifest = f"MANIFEST-{phase}.sha256"
    record = crash / "configs" / "runs" / "superseded" / "amendment-2"
    held = {p.name: p.read_bytes() for p in record.iterdir()}
    second(**common)
    assert _tree(crash) == _tree(clean)
    assert {p.name: p.read_bytes() for p in record.iterdir() if p.name in held} == held
    assert _sha256sum_c(crash, f"configs/runs/{manifest}").returncode == 0
    pins = genset.read_manifest(record / manifest)
    assert genset.verify_record(common["out_root"], 2, manifest) == len(pins)
    draft = _draft_pins(common["results_root"], 2)
    assert all(_sha(crash / rel) == digest for rel, digest in draft.items())
    assert second(**common).written == ()  # and a further repeat is a no-op


# R-X12e's refusal names the remedy as a condition (review X12 minor): which call to rerun, or
# else restore the file by hand.
CRASHED = "if a ladder call crashed, rerun it with its amendment; otherwise restore it"


@pytest.mark.parametrize("edit", ["outside-the-ladder-fields", "ladder-field-off-target"])
def test_r_x12e_a_crashed_config_drifted_otherwise_is_refused(tmp_path, monkeypatch, edit):
    # R-X12e: only the crashed call's own edit is undone (item 3: hfix back to true). A crashed
    # config drifted in any other way, or a ladder field at neither its pinned value nor the
    # call's target, is refused, by both calls and with nothing written: a human restores it.
    common = _crashed_second_change(tmp_path / "root", monkeypatch, "items-2-3-on-p2")
    path = common["out_root"] / "runs" / "p2-elecdev-b1-jepa-s0.yaml"  # a P seed-0 final
    doc = yaml.safe_load(path.read_text("utf-8"))
    assert doc["horizon"]["hfix"] is False and doc["eval"] == {"attentive": False}
    if edit == "outside-the-ladder-fields":
        doc["horizon"]["schedule_epochs"] += 1
    else:
        doc["eval"] = {"attentive": True}  # the record has no eval block; the target is false
    path.write_text(dump_yaml(doc), "utf-8")
    snap = _tree(tmp_path)
    for call in (SECOND_CHANGES["items-2-3-on-p2"][2], SECOND_CHANGES["items-2-3-on-p2"][1]):
        with pytest.raises(ValueError, match="restore it"):
            call(**common)
        assert _tree(tmp_path) == snap


@pytest.mark.parametrize(
    ("field", "value", "call"),
    [
        (("trainer", "micro_batch"), 64, lambda **kw: drop_continuation(["p2"], **kw)),
        (("horizon", "hfix"), False, lambda **kw: drop_attentive(["p2"], **kw)),
    ],
    ids=["reviewers-micro-batch-then-item-3", "hfix-false-then-item-2"],
)
def test_r_x12e_a_hand_edit_after_a_change_under_n_is_refused(tmp_path, field, value, call):
    # Ruling R-X12e. The reviewer's case: after item 2 under N, one seed-0 config's micro_batch
    # lowered by hand to 64 while its seeds 1-2 stay at the G3 value (the mix RD-C5 forbids).
    # R-X12c read it as an interrupted RD-C5 under N, and drop_continuation re-pinned it. And a
    # hand-set hfix: false, then item 2 again. Neither call made that edit, so undoing its own
    # edit cannot give the pinned bytes: both refuse, with nothing written.
    root = tmp_path / "root"
    out, results = _phase_on_disk(root, "p2")
    common = {"amendment": 2, "out_root": out, "results_root": results,
              "runs_root": tmp_path / "runs", "prereg_root": _file_grid(root, out)}  # fmt: skip
    drop_attentive(["p2"], **common)
    path = out / "runs" / "p2-elecdev-b1-jepa-s0.yaml"  # a P seed-0 final item 2 re-emitted
    doc = yaml.safe_load(path.read_text("utf-8"))
    assert doc["run"]["amendment"] == 2 and doc["eval"] == {"attentive": False}
    block, key = field
    assert doc[block][key] != value and (key != "micro_batch" or doc[block][key] > value)
    doc[block][key] = value
    path.write_text(dump_yaml(doc), "utf-8")
    snap = _tree(tmp_path)
    with pytest.raises(ValueError, match=CRASHED):
        call(**common)
    assert _tree(tmp_path) == snap


@pytest.mark.parametrize("case", ["items-2-3-on-p2", "items-1-3-on-p6", "rd-c5-twice"])
def test_r_x12e_only_the_call_that_crashed_resumes(tmp_path, monkeypatch, case):
    # R-X12e: a crash leaves configs that only the crashed call's own edit explains. Another
    # ladder call, here the one that completed before it under the same N, undoes another edit
    # (item 1 none at all), so it refuses with nothing written and names the remedy; the call
    # that crashed then resumes, and a repeat is a no-op.
    common = _crashed_second_change(tmp_path / "root", monkeypatch, case)
    _, first, second = SECOND_CHANGES[case]
    snap = _tree(tmp_path)
    with pytest.raises(ValueError, match=CRASHED):
        first(**common)
    assert _tree(tmp_path) == snap
    second(**common)
    assert second(**common).written == ()


LADDER_STEPS = {  # one gate's ladder items, each as its executor runs it
    "1": lambda **kw: drop_anchor_b3(**kw),
    "2": lambda **kw: drop_attentive(["p2"], **kw),
    "3": lambda **kw: drop_continuation(["p2", "p6"], **kw),
    "3@p2": lambda **kw: drop_continuation(["p2"], **kw),
    "3@p6": lambda **kw: drop_continuation(["p6"], **kw),
}


@pytest.mark.parametrize(
    "orders",
    [
        (("1", "2", "3"), ("3", "2", "1")),
        (("2", "3@p2"), ("3@p2", "2")),
        (("1", "3@p6"), ("3@p6", "1")),
    ],
    ids=["items-1-2-3", "items-2-3-on-p2", "items-1-3-on-p6"],
)
def test_r_x12a_one_amendment_carries_every_ladder_item(tmp_path, orders):
    # Ruling R-X12a: one unfiled amendment N carries every ladder item one gate activates, in
    # any order, though items 2 and 3 both re-emit a P seed-0 final and items 1 and 3 both touch
    # b3-s0. N records each config and per-phase manifest once, at its first change to it, and
    # never rewrites that record. After every step the live manifests check, every record N
    # keeps verifies (genset.verify_record) and the draft's pins all hold; both orders end on
    # the same bytes, and a repeat of every step is a no-op.
    g3 = synthetic_g3(swaps=SC_B)
    p2_s0 = _p_s0_finals(grid_runs(g3)["p2"])
    ends = []
    for order in orders:
        root = tmp_path / "-".join(order)
        out, results = _phase_on_disk(root, "p2", g3)
        _phase_on_disk(root, "p6", g3)
        before = _tree(out)
        common = {
            "amendment": 2,
            "out_root": out,
            "results_root": results,
            "runs_root": root / "runs",
            "prereg_root": _file_grid(root, out),  # amendment 1 filed: Minor 3's check is live
        }
        record = out / "runs" / "superseded" / "amendment-2"
        for step in order:
            r = LADDER_STEPS[step](**common)
            assert r.amendment == 2, step
            for phase in ("p2", "p6"):
                manifest = f"MANIFEST-{phase}.sha256"
                assert _sha256sum_c(root, f"configs/runs/{manifest}").returncode == 0, step
                if (record / manifest).is_file():  # N's record of it: before N's first change
                    assert (record / manifest).read_bytes() == before[f"runs/{manifest}"]
                    pins = genset.read_manifest(record / manifest)
                    assert genset.verify_record(out, 2, manifest) == len(pins), step
            pins = _draft_pins(results, 2)
            assert all(_sha(root / rel) == digest for rel, digest in pins.items()), step
            assert {
                f"configs/runs/superseded/amendment-2/{p.name}" for p in record.iterdir()
            } <= set(pins)
        # every config record holds the bytes the grid froze (amendment 1), whichever item ran first
        for path in record.glob("*.yaml"):
            assert path.read_bytes() == before[f"runs/{path.name}"], path.name
        after = _tree(root)
        for step in order:
            assert LADDER_STEPS[step](**common).written == (), step
        assert _tree(root) == after
        ends.append({k: v for k, v in after.items() if not k.startswith("prereg/")})
    assert ends[0] == ends[1]
    final = {
        k: yaml.safe_load(v)
        for k, v in ends[0].items()
        if k.endswith(".yaml") and "/superseded/" not in k
    }
    for k, cfg in final.items():  # the end state: each item's change, all under amendment 2
        rid = Path(k).stem
        if rid in p2_s0:
            want_hfix = not {"3", "3@p2"} & set(orders[0])  # item 3 on p2
            want_att = "2" not in orders[0]
            assert cfg["horizon"]["hfix"] is want_hfix and ("eval" not in cfg) is want_att, rid
            assert cfg["run"]["amendment"] == (1 if want_hfix and want_att else 2), rid
    if "1" in orders[0]:
        assert not any(f"configs/runs/{rid}.yaml" in ends[0] for rid in B3_IDS)


def test_r_x12a_a_filed_amendment_forces_the_next(tmp_path):
    # R-X12a keeps "numbers only grow" for filed amendments: once amendment 2 is filed, a later
    # ladder item needs 3. b3-s0, which amendment 2 changed (item 3), then moves to amendment 3's
    # record as amendment 2 left it; both records verify.
    out, results = _p6_on_disk(tmp_path)
    prereg = _file_grid(tmp_path, out)
    common = {"out_root": out, "results_root": results, "runs_root": tmp_path / "runs",
              "prereg_root": prereg}  # fmt: skip
    drop_continuation(["p6"], amendment=2, **common)
    _file(prereg, results, 2, "amendment-2-ladder.md")
    snap = _tree(tmp_path)
    with pytest.raises(UsageRefusal, match="not above the amendments already filed"):
        drop_anchor_b3(amendment=2, **common)
    assert _tree(tmp_path) == snap
    r = drop_anchor_b3(amendment=3, **common)
    assert r.removed == B3_IDS
    record = out / "runs" / "superseded" / "amendment-3"
    assert (record / f"{B3_IDS[0]}.yaml").read_bytes() == snap[f"configs/runs/{B3_IDS[0]}.yaml"]
    assert genset.verify_record(out, 2, "MANIFEST-p6.sha256") == 6
    assert genset.verify_record(out, 3, "MANIFEST-p6.sha256") == 6


def test_drop_anchor_b3_needs_the_filed_queue_and_manifest(tmp_path):
    # Minor 3: item 1 rewrites p6a.csv keeping every other row as it finds it, so the live queue
    # and MANIFEST-p6 must hold the bytes the newest filed prereg manifest pins. A b1 row edited
    # by hand would otherwise pass: the rows kept are the file's rows less b3's.
    out, results = _p6_on_disk(tmp_path)
    prereg = _file_grid(tmp_path, out)
    common = {"amendment": 2, "out_root": out, "results_root": results,
              "runs_root": tmp_path / "runs", "prereg_root": prereg}  # fmt: skip
    queue = out / "queues" / "p6a.csv"
    good = queue.read_text("utf-8")
    edited = good.replace(f"{B1_IDS[1]},train,,3,", f"{B1_IDS[1]},train,,2,")
    assert edited != good
    queue.write_text(edited, "utf-8")
    snap = _tree(tmp_path)
    with pytest.raises(ValueError, match=r"p6a\.csv.*MANIFEST-v1\.1\.sha256 pins"):
        drop_anchor_b3(**common)
    assert _tree(tmp_path) == snap
    manifest = out / "runs" / "MANIFEST-p6.sha256"
    queue.write_text(good, "utf-8")
    pinned = manifest.read_bytes()
    manifest.write_bytes(b"".join(reversed(pinned.splitlines(keepends=True))))  # same pins
    snap = _tree(tmp_path)
    with pytest.raises(ValueError, match=r"MANIFEST-p6\.sha256.*MANIFEST-v1\.1\.sha256 pins"):
        drop_anchor_b3(**common)
    assert _tree(tmp_path) == snap
    manifest.write_bytes(pinned)
    assert drop_anchor_b3(**common).removed == B3_IDS


def test_projection_after_ladder_activation(tmp_path):
    # RD-C6 with RD-D8: the projection sees an activation in the configs and the queues, never a
    # flag file. After item 1 p6a.csv holds no b3 row; after item 2 no unstarted P seed-0 final
    # keeps its attentive bit; after item 3 none continues. For each item the total falls by
    # exactly the saving ladder_savings predicted (every remaining run here is unstarted), item
    # 3's train part included (R-X12f, below). Each item then saves 0, so a second ladder_plan
    # never counts it again. Done runs give ratios other than the planning 1.0.
    # Minor 6: the smoke term is G-18's remaining_smoke_h of a smoke_h > 0, so item 1's other
    # effect, b3's smoke share that ladder_savings leaves out (conservative), is pinned too.
    g3 = synthetic_g3(swaps=SC_B)
    root = make_root(tmp_path / "root")  # the layers too: remaining_smoke_h reads the configs
    out, results, prereg = root / "configs", root / "results", _prereg_v1(root)
    write_grid(g3, out_root=out, results_root=results)
    runs_root, ledger = tmp_path / "runs", results / "budget.csv"
    for rid, hours, category, stage_h in (
        ("p2-forda-b1-jepa-s0", 1.3, "row4/ts-p", 0.25),  # started and done: keeps its bit
        ("p2-forda-b1-jepa-s1", 0.9, "row4/ts-p", 0.05),
        ("p2-forda-b1-sup-s0", 0.4, "row5/ts-s", 0.02),
    ):
        budget.charge(ledger, run_id=rid, attempt=1, category=category, wall_s=hours * 3600.0,
                      cuda_gpu_s=hours * 3000.0, start_utc="2026-11-20T00:00:00.000Z",
                      end_utc="2026-11-20T01:00:00.000Z", outcome="done",
                      code_commit="abc1234")  # fmt: skip
        (runs_root / rid / "eval").mkdir(parents=True)
        (runs_root / rid / "eval" / "gpu_stage.json").write_text(f'{{"wall_s": {stage_h * 3600}}}')
    queues = sorted((out / "queues").glob("p[2-7]a.csv"))
    cells = results / "cells.csv"
    n, smoke_h = sum(c.in_grid for c in g3.cells), 4.0

    def project() -> budget.Projection:
        smoke = remaining_smoke_h(smoke_h, n, root=root)
        return budget.phase_projection(ledger, cells, queues, runs_root, smoke_h=smoke)

    p0 = project()
    s0 = budget.ladder_savings(p0)
    assert s0[0] > 0 and s0[1] > 0 and p0.ratios["P"] != 1.0 and p0.ratios["eval"] != 1.0
    # R-X12f: b3-s0 continues and b3-s1/s2 do not, at two distinct ratios: item 1 prices each
    assert p0.ratios["P_s0"] > p0.ratios["P_s12"] and 0 < p0.anchor_s0_p < p0.ladder_basis[1]
    assert p0.remaining["smoke"] == smoke_h  # no phase smoked yet: all of it

    amending = {
        "out_root": out,
        "results_root": results,
        "runs_root": runs_root,
        "prereg_root": prereg,
    }
    drop_anchor_b3(amendment=2, **amending)
    p1 = project()
    s1 = budget.ladder_savings(p1)
    # G-18's smoke term: b3's shape left P6's queue, so its share of smoke_h is no longer to run
    b3_smoke = smoke_h / (2 * n + 2)
    assert p1.remaining["smoke"] == pytest.approx(smoke_h - b3_smoke, rel=0, abs=1e-12)
    assert p1.total == pytest.approx(p0.total - s0[0] - b3_smoke, rel=0, abs=1e-9)
    assert s1[0] == 0.0 and s1[1:] == pytest.approx(s0[1:], rel=0, abs=1e-12)
    assert p1.ratios == p0.ratios

    # items 1-2 under one amendment, as a ladder plan proposes them
    drop_attentive(["p2", "p3", "p4", "p5"], amendment=2, **amending)
    p2 = project()
    s2 = budget.ladder_savings(p2)
    assert p2.remaining["smoke"] == p1.remaining["smoke"]  # item 2 leaves every smoke shape
    assert p2.total == pytest.approx(p1.total - s1[1], rel=0, abs=1e-9)
    assert s2[:2] == (0.0, 0.0) and s2[2:] == pytest.approx(s1[2:], rel=0, abs=1e-12)
    assert p2.ratios == p1.ratios  # the done seed-0 run kept its bit, so its planned eval too

    # R-X12d: item 3 under the same amendment, so items 1-3 are one activation. The projection
    # reads horizon.hfix back from the configs, and R-X12f projects each remaining P final at
    # its own ratio: P_s0 while it continues, P_s12 once item 3 re-emitted it. So item 3 then
    # saves 0, and the total falls by exactly its predicted saving: the train part (its runs
    # move from P_s0 to P_s12) and the eval part (one hfix checkpoint per re-emitted run).
    train_part = p2.remaining_s0_p * (p2.ratios["P_s0"] - p2.ratios["P_s12"])
    assert s2[2] > 0 and train_part > 0 and p2.ladder_eval_basis[3] > 0
    drop_continuation(TRAIN, amendment=2, **amending)
    p3 = project()
    s3 = budget.ladder_savings(p3)
    assert p3.total == pytest.approx(p2.total - s2[2], rel=0, abs=1e-9)
    assert s3[:3] == (0.0, 0.0, 0.0) and p3.remaining_s0_p == 0.0
    assert p3.ladder_eval_basis[3] == 0.0
    assert p3.remaining["P_s0"] == 0.0  # every remaining seed-0 run was unstarted: re-emitted
    p12 = p2.remaining["P_s12"] + p2.remaining_s0_p
    assert p3.remaining["P_s12"] == pytest.approx(p12, rel=0, abs=1e-9)
    assert p3.remaining["P"] == p2.remaining["P"] and p3.remaining["S"] == p2.remaining["S"]
    assert p3.remaining["eval"] == pytest.approx(p2.remaining["eval"] - p2.ladder_eval_basis[3])
    assert p3.ratios == p2.ratios  # the done seed-0 run kept its continuation and its eval plan


def test_item_1_is_read_by_one_predicate(tmp_path):
    # Minor 4: the projection and G-18's smoke term read ladder item 1 through the same
    # budget.anchor_dropped. b3 rows deleted by hand, their configs left in place, are no drop:
    # both refuse. Once the configs are gone too (what drop_anchor_b3 leaves), both accept it.
    g3 = synthetic_g3(swaps=SC_B)
    root = make_root(tmp_path / "root")
    out, results = root / "configs", root / "results"
    write_grid(g3, out_root=out, results_root=results)
    queue, n = out / "queues" / "p6a.csv", sum(c.in_grid for c in g3.cells)
    queues = sorted((out / "queues").glob("p[2-7]a.csv"))
    b1_rows = [r for r in queue_rows("p6", grid_runs(g3)["p6"]) if r["run_id"] in B1_IDS]
    queue.write_bytes(genset.queue_text(b1_rows).encode())

    def both():
        smoke = remaining_smoke_h(4.0, n, root=root)
        cells = results / "cells.csv"
        return budget.phase_projection(
            results / "b.csv", cells, queues, root / "runs", smoke_h=smoke
        )

    assert budget.anchor_dropped(queue) is False
    with pytest.raises(ValueError, match=f"hold {2 * n + 1} smoke shapes"):
        both()
    with pytest.raises(ValueError, match=r"cifar100__b3 .* no final"):
        budget.phase_projection(results / "b.csv", results / "cells.csv", queues, root / "runs",
                                smoke_h=0.0)  # fmt: skip
    for rid in B3_IDS:
        (out / "runs" / f"{rid}.yaml").unlink()
    assert budget.anchor_dropped(queue) is True
    assert both().remaining["smoke"] == pytest.approx(4.0 * (2 * n + 1) / (2 * n + 2))


@pytest.mark.usefixtures("tool_prereg")
def test_gen_configs_ladder_items(tmp_path):
    # RD-C6's CLI: --ladder-drop-attentive PHASE [...] and --ladder-drop-anchor-b3, each with
    # --amendment N, argued, refused and reported as --ladder-drop-hfix is. One amendment can
    # carry both items (items 1-2 of a ladder plan): its draft pins every change.
    g3 = synthetic_g3(swaps=SC_B)
    out, results = _phase_on_disk(tmp_path, "p3", g3)
    _phase_on_disk(tmp_path, "p6", g3)
    runs_root = tmp_path / "runs"
    p3 = grid_runs(g3)["p3"]
    started, *rest = sorted(_p_s0_finals(p3))
    (runs_root / started).mkdir(parents=True)
    common = ("--amendment", "2", "--out", out, "--results-root", results, "--runs-root", runs_root)
    everything = _tree(tmp_path)
    for argv, why in (
        (("--ladder-drop-attentive", "p3", "--out", out), "--amendment"),
        (("--ladder-drop-anchor-b3", "--out", out), "--amendment"),
        (("--ladder-drop-attentive", "p1", *common), "p1"),
        (("--ladder-drop-attentive", "p3", *common[2:], "--amendment", "1"), "amendment"),
        (("--ladder-drop-anchor-b3", *common[2:], "--amendment", "1"), "amendment"),
        (("--ladder-drop-anchor-b3", "--ladder-drop-attentive", "p3", *common), "not allowed"),
        (("--ladder-drop-attentive", "p3", "--g3", tmp_path / "g3.json", *common), "--g3"),
    ):
        r = _main(*argv)
        assert r.returncode == 2 and why in r.stderr, (argv, r.stderr)
        assert _tree(tmp_path) == everything
    (runs_root / B3_IDS[0]).mkdir()  # item 1 is refused once a b3 run has started: exit 2
    r = _main("--ladder-drop-anchor-b3", *common)
    assert r.returncode == 2 and "has started" in r.stderr and B3_IDS[0] in r.stderr
    shutil.rmtree(runs_root / B3_IDS[0])
    assert _tree(tmp_path) == everything

    before = _tree(out)
    r = _main("--ladder-drop-attentive", "p3", *common)
    assert r.returncode == 0, r.stderr
    assert f"amendment 2, attentive deltas dropped in p3: {2 * len(rest) + 1} files" in r.stdout
    assert f"started runs that keep their attentive probe: {started}" in r.stdout
    _assert_filing_notice(r.stdout, 2, results)
    after = _tree(out)
    assert {k for k in before if after[k] != before[k]} == {
        *(f"runs/{rid}.yaml" for rid in rest),
        "runs/MANIFEST-p3.sha256",
    }
    r = _main("--ladder-drop-attentive", "p3", "p6", *common)  # a repeat, and P6 has none
    assert r.returncode == 0 and "0 files written" in r.stdout and _tree(out) == after
    assert "nothing was re-emitted" in r.stdout

    r = _main("--ladder-drop-anchor-b3", *common)
    assert r.returncode == 0, r.stderr
    record = out / "runs" / "superseded" / "amendment-2"
    assert f"amendment 2, the cifar100__b3 anchor dropped: {3 + 2 + 1} files" in r.stdout
    assert f"removed from p6a.csv: {' '.join(B3_IDS)}" in r.stdout and str(record) in r.stdout
    _assert_filing_notice(r.stdout, 2, results)
    pins = _draft_pins(results, 2)
    assert {
        "configs/queues/p6a.csv",
        "configs/runs/MANIFEST-p3.sha256",
        "configs/runs/MANIFEST-p6.sha256",
        "configs/runs/superseded/amendment-2/p6a.csv",
        "configs/runs/superseded/amendment-2/MANIFEST-p3.sha256",
        "configs/runs/superseded/amendment-2/MANIFEST-p6.sha256",
    } <= set(pins)
    assert all(_sha(tmp_path / rel) == digest for rel, digest in pins.items())
    done = _tree(tmp_path)
    r = _main("--ladder-drop-anchor-b3", *common)
    assert r.returncode == 0 and "nothing was re-emitted" in r.stdout
    assert _tree(tmp_path) == done


# --------------------------------------------------------------------------- amendment-1 draft


def test_amendment_text_carries_every_reading_verbatim():
    # X0.3, R16: the confirmed readings, verbatim from analysis.frozen.READINGS (never retyped)
    g3 = synthetic_g3(swaps=SC_B, dropped="adult")
    text = grid.amendment_text(g3)
    assert READINGS  # however many are filed: the draft takes them all
    for r in READINGS.values():
        assert r.reading in text and r.question in text and f"### {r.rid} " in text, r.rid
    assert f"{len(READINGS)} frozen readings" in text
    for needle in ("L1-B", "sc35 -> sc35b", "adult", "A07"):
        assert needle in text, needle
    assert text == grid.amendment_text(g3)  # deterministic: no timestamp in the bytes


def test_amendment_draft_bytes_are_final(tmp_path):
    # R-T23c: nothing is left to fill in (the approval is the A07 ledger line), so the bytes
    # the draft manifest pins are the bytes that get filed
    g3 = synthetic_g3(swaps=SC_B, dropped="adult")
    files = [("results/cells.csv", "0" * 64), ("configs/queues/p2a.csv", "1" * 64)]
    md, manifest = grid.amendment_draft_bytes(g3, files=files)
    text = md.decode("utf-8")
    assert "TODO(" not in text and "____" not in text
    (tmp_path / "m.sha256").write_bytes(manifest)
    pins = genset.read_manifest(tmp_path / "m.sha256")
    assert pins[grid.AMENDMENT_PATH] == hashlib.sha256(md).hexdigest()
    v1 = genset.read_manifest(REPO / "prereg" / "MANIFEST-v1.sha256")
    assert {k: pins[k] for k in v1} == v1
    assert set(pins) - set(v1) == {grid.AMENDMENT_PATH, *dict(files)}
    assert [line.split("  ")[1] for line in manifest.decode().splitlines()] == sorted(pins)
    # the executor's facts, rendered from g3.json: the longest epoch, the walk, the slot costs
    assert "120.5 s" in text
    assert "| L1-B | 170.5 | 205.25 | True |" in text
    assert "| adult | 20.0 |" in text
    assert "no grid run has started" in text
    with pytest.raises(ValueError, match="already pinned"):  # MANIFEST-v1's lines never move
        grid.amendment_draft_bytes(g3, files=[("prereg/predictions-v1.csv", "2" * 64)])


def _sc_record(g3, **changes):
    return replace(g3, sc=replace(g3.sc, **changes))


def test_amendment_draft_quotes_the_sc_record():
    # R-X11, pr:2174-2177; R-T23g: the draft prints analysis.g3.sc_record_lines, the G3 gate
    # block's renderer too: g3.sc's values quoted (one distinct value per backbone/arm, so a
    # re-derived or misplaced figure shows), then the chosen cells' already-filed μ, marked as
    # *the* audio predictions
    epochs = {k: 100.125 + i for i, k in enumerate(SC_EPOCH_KEYS)}
    g3 = _sc_record(synthetic_g3(swaps=SC_B, dropped="adult"), s_per_epoch=epochs, block_h=41.375)
    md, _ = grid.amendment_draft_bytes(g3, files=[])
    text = md.decode("utf-8")
    assert "TODO(" not in text
    block = "\n".join(sc_record_lines(g3))
    assert (
        f'### The SpeechCommands record (prereg, "the gate-3 record")\n\n{block}\n\n## Why' in text
    )
    lines = text.splitlines()
    for line in (
        "- SC record (pr:2174-2177): SC-B, `sc35b`, chosen with the grid at L1-B.",
        (
            "- re-budgeted whole-grid total, the two-threshold test as judged (pr:2157-2161): "
            "(i) 170.500 GPU-h, (ii) 205.250 GPU-h."
        ),
        "- projected block cost: 41.375 GPU-h (its 3 cells' marginal all-in, R-T28c).",
        "  | backbone | Arm P s/epoch | Arm S s/epoch |",
        "  | b1 | 100.125 | 101.125 |",  # b1/jepa, b1/sup
        "  | b2 | 102.125 | 103.125 |",
        "  | b3 | 104.125 | 105.125 |",
    ):
        assert line in lines, line
    assert any(
        x.startswith("- measured s/epoch, as the walk priced it")
        and "Arm S priced by `epoch`: min(stop epoch × s/epoch, cap_S_proj_wall)" in x
        for x in lines
    )
    sha = _sha(REPO / "prereg" / "predictions-v1.csv")
    assert (
        f"- its already-filed μ, verbatim from `prereg/predictions-v1.csv` (sha256 `{sha}`), are "
        "*the* audio predictions:" in lines
    )
    rows = {
        r["cell_id"]: (
            f"  | `{r['cell_id']}` | {r['role']} | {r['frac_unstable']} | {r['unstable_count']} "
            f"| {r['mu_max']} | {r['h2_predicted_positive']} |"
        )
        for r in load_predictions()
        if r["dataset"] in ("sc35", "sc35b", "sc35c")
    }
    assert len(rows) == 9
    for cid, row in rows.items():  # verbatim, and only the chosen candidate's
        assert (row in lines) == cid.startswith("sc35b__"), row
    # the cap path: no Arm S epoch was read, so its s/epoch is a dash, never a number
    cap = {k: None if k.endswith("/sup") else v for k, v in epochs.items()}
    capped = _sc_record(g3, s_priced_by="cap_S_proj_wall", s_per_epoch=cap)
    lines = grid.amendment_text(capped).splitlines()
    assert any(
        "Arm S priced by `cap_S_proj_wall`: the censored S pilot prices every S final at "
        "cap_S_proj_wall, so no S epoch is read (RD-D1)" in x
        for x in lines
    )
    for b, jepa in (("b1", "100.125"), ("b2", "102.125"), ("b3", "104.125")):
        assert f"  | {b} | {jepa} | — |" in lines, b
    # a record that does not match the choice is refused, never rendered
    with pytest.raises(ValueError, match="SC record's candidate is `sc35c`"):
        grid.amendment_text(_sc_record(g3, candidate="sc35c"))
    with pytest.raises(ValueError, match=r"are 170\.500/199\.000 GPU-h, but L1-B was judged at"):
        grid.amendment_text(_sc_record(g3, grid_total_h=199.0))


def _g3_json(results: Path, g3) -> Path:
    """``results/g3/g3.json`` holding exactly ``g3``, as ``analysis.g3.write_g3`` writes it."""
    path = results / G3_JSON
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(g3_json_bytes(g3))
    return path


def test_amendment_draft_pins_g3_json(tmp_path):
    # R-T23h: the draft manifest pins results/g3/g3.json, whose bytes must be this record's, so
    # the exact block cost and s/epoch behind the text's 3-decimal display stay frozen. The grid
    # files are stand-ins (the draft only hashes them), so this runs before Task 22.
    g3 = _sc_record(synthetic_g3(swaps=SC_B), block_h=41.0 + 1 / 3)  # no 3-decimal form
    out, results = tmp_path / "configs", tmp_path / "results"
    _cells_file(results / "cells.csv", g3)
    for rel in (
        *(f"queues/{p}a.csv" for p in PHASES),
        *(f"runs/MANIFEST-{p}.sha256" for p in TRAIN),
    ):
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_text(f"stand-in {rel}\n", "utf-8")
    draft = results / "g3" / "amendment-1-draft"
    common = {"out_dir": draft, "out_root": out, "results_root": results}
    with pytest.raises(ValueError, match=r"g3\.json is missing"):
        grid.draft_amendment(g3, **common)
    g3_json = _g3_json(results, replace(g3, smoke_h=9.0))  # another record's bytes
    with pytest.raises(ValueError, match=r"g3\.json is not this G3 record"):
        grid.draft_amendment(g3, **common)
    assert not draft.exists()  # refused before anything is written
    _g3_json(results, g3)
    md = grid.draft_amendment(g3, **common)
    pins = genset.read_manifest(draft / "MANIFEST-v1.1.sha256.draft")
    assert pins["results/g3/g3.json"] == _sha(g3_json)
    text = md.read_text("utf-8")
    files = text[text.index("## The files this amendment freezes") :]
    assert f"{_sha(g3_json)}  results/g3/g3.json" in files.splitlines()
    assert "41.333 GPU-h" in text  # the display rounds; the pinned bytes keep the exact figure
    assert read_g3(g3_json).sc.block_h == 41.0 + 1 / 3
    assert grid.draft_amendment(g3, **common) == md  # a repeat is a no-op


def test_amendment_draft_never_under_prereg(tmp_path):
    with pytest.raises(ValueError, match="prereg"):
        grid.draft_amendment(synthetic_g3(), out_dir=REPO / "prereg" / "amendment-1-draft")
    assert not (REPO / "prereg" / "amendment-1-draft").exists()


def test_amendment_draft_readings_verbatim(tmp_path):
    g3 = synthetic_g3(swaps=SC_B)
    out, results = tmp_path / "configs", tmp_path / "results"
    write_grid(g3, out_root=out, results_root=results)
    _g3_json(results, g3)
    prereg_before = _tree(REPO / "prereg")
    draft = results / "g3" / "amendment-1-draft"
    md = grid.draft_amendment(g3, out_dir=draft, out_root=out, results_root=results)
    assert md == draft / "amendment-1-g3-grid-freeze.md"
    text = md.read_text("utf-8")
    assert "TODO(" not in text
    for r in READINGS.values():
        assert r.reading in text, r.rid
    manifest = genset.read_manifest(draft / "MANIFEST-v1.1.sha256.draft")
    v1 = genset.read_manifest(REPO / "prereg" / "MANIFEST-v1.sha256")
    assert {k: manifest[k] for k in v1} == v1  # all of MANIFEST-v1, verbatim
    new = {k: v for k, v in manifest.items() if k not in v1}
    assert new.pop("prereg/amendment-1-g3-grid-freeze.md") == _sha(md)
    assert set(new) == {
        "results/g3/g3.json",  # R-T23h
        "results/cells.csv",
        *(f"configs/queues/{p}a.csv" for p in PHASES),
        *(f"configs/runs/MANIFEST-{p}.sha256" for p in TRAIN),  # R-T23f: no MANIFEST-p7
    }
    for rel, digest in new.items():
        assert _sha(tmp_path / rel) == digest, rel
    lines = (draft / "MANIFEST-v1.1.sha256.draft").read_text("utf-8").splitlines()
    assert [line.split("  ")[1] for line in lines] == sorted(manifest)  # sha256sum, by path
    assert _tree(REPO / "prereg") == prereg_before  # nothing under prereg/
    assert grid.draft_amendment(g3, out_dir=draft, out_root=out, results_root=results) == md


# --------------------------------------------------------------------------- the tool


def test_gen_configs_usage_errors(tmp_path):
    r = _tool("--out", tmp_path / "configs")  # the real entrypoint, once
    assert r.returncode == 2 and "--phase" in r.stderr
    for argv, why in (
        (("--phase", "grid"), "--g3"),
        (("--phase", "p1a", "--g3", tmp_path / "g3.json"), "--g3"),
        (("--phase", "p1a", "--amendment", "2"), "--amendment"),
        (("--phase", "grid", "--g3", tmp_path / "g3.json", "--runs-root", tmp_path), "--runs-root"),
        (("--ladder-drop-hfix", "p6"), "--amendment"),
        (("--micro-batch-override", "x:jepa:128"), "--amendment"),
        (
            ("--micro-batch-override", "x:jepa:128", "--tab-caps", tmp_path, "--amendment", "2"),
            "P1",
        ),
        (("--phase", "p1a", "--micro-batch-override", "x:jepa:128", "--amendment", "2"), "not"),
        ((), "--phase"),
    ):
        r = _main(*argv, "--out", tmp_path / "configs")
        assert r.returncode == 2 and why in r.stderr, (argv, r.stderr)
    assert not (tmp_path / "configs").exists()


def test_gen_configs_grid_checks_g3_json_first(tmp_path):
    # R-T23h's gap: grid mode checks results/g3/g3.json (grid.check_g3_json) before write_grid,
    # so a --g3 that is not that record refuses with the tree byte-unchanged, never a grid
    # written and then its draft refused. Nothing is written.
    g3 = synthetic_g3(swaps=SC_B)
    results = tmp_path / "results"
    elsewhere = tmp_path / "elsewhere" / "g3.json"  # a copy outside results/g3/
    elsewhere.parent.mkdir()
    elsewhere.write_bytes(g3_json_bytes(g3))
    argv = ("--phase", "grid", "--g3", elsewhere, "--out", tmp_path / "configs")
    for planted in (None, replace(g3, smoke_h=9.0)):  # no record there, then another record
        if planted is not None:
            _g3_json(results, planted)
        before = _tree(tmp_path)
        r = _tool(*argv, "--results-root", results)
        assert r.returncode == 1, (r.stdout, r.stderr)
        assert str(results / "g3" / "g3.json") in r.stderr
        assert _tree(tmp_path) == before
    assert not (tmp_path / "configs").exists() and not (results / "cells.csv").exists()
    with pytest.raises(ValueError, match="is missing"):
        grid.check_g3_json(g3, tmp_path / "nowhere")
    with pytest.raises(ValueError, match="is not this G3 record"):
        grid.check_g3_json(g3, results)
    _g3_json(results, g3)
    assert grid.check_g3_json(g3, results) == results / "g3" / "g3.json"


def test_gen_configs_grid_cli(tmp_path):
    g3 = synthetic_g3(swaps=SC_B)
    g3_json = _g3_json(tmp_path / "results", g3)
    argv = ("--phase", "grid", "--g3", g3_json, "--out", tmp_path / "configs")
    r = _tool(*argv, "--results-root", tmp_path / "results")
    _ok(r)
    assert "grid:" in r.stdout
    assert (tmp_path / "results" / "cells.csv").read_bytes() == grid.cells_csv_bytes(g3)
    draft = tmp_path / "results" / "g3" / "amendment-1-draft"
    assert (draft / "amendment-1-g3-grid-freeze.md").exists()
    pins = genset.read_manifest(draft / "MANIFEST-v1.1.sha256.draft")
    assert pins["results/g3/g3.json"] == _sha(g3_json)  # R-T23h
    snap = _tree(tmp_path)
    _ok(_tool(*argv, "--results-root", tmp_path / "results"))
    assert _tree(tmp_path) == snap
