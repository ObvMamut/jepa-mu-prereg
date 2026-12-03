"""E2, the pre-declared exploratory analysis of ``docs/paper/exploratory-plan.md`` §4.

E2a is the e* table (where Arm P's primary checkpoint sits on its stopping schedule); E2b re-reads
H4's L2 and H5's Δρ(|U|, C6) on Δ_fix against the matched seed-0 comparator Δ_0. Written and tested
on 2026-12-03, before any final result existed, on synthetic fixtures only.

The fixture is ``fixtures.synthetic_grid.POSITIVE`` (the scorecard's own synthetic full grid), with
two additions E2 needs and that grid does not carry:

* every final's ``train_summary.json`` gets the stop fields E2a reads (``best_epoch``,
  ``primary_stopped_by``, ``plateau_epoch``, ``epochs_trained``), with e* designed so that
  ``forda__b1`` has all 3 Arm P seeds early (e* <= W_ep; seed 0 sits exactly on W_ep, the tie),
  ``elecdev__b2`` only seed 0, and Arm S ``adult__b3`` seed 2;
* the seed-0 hfix linear rows are rewritten so that Δ_fix ranks like the early-rank slope in time
  series (L2_fix = 1), against it in audio (L2_fix = -1), and as filed (Δ_0 + 0.5) in tabular.
  ``helena__b1``'s continuation diverged in the grid as built, so its Δ_fix is missing.

The faithfulness tests prove that E2's statistic, fed the primary d over the complete cells,
reproduces the scorecard's own L2, ρ(|U|, d) and Δρ̂_C6 exactly, including H5's paired drop, before
any test reads the Δ_fix values.
"""

import csv
import dataclasses
import importlib.util
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fixtures import synthetic_grid as sg

from jepa_mu.analysis import robustness, scorecard, stats
from jepa_mu.analysis.frozen import DOMAIN_ORDER, H4_MED_MARGIN, H5_MARGIN
from jepa_mu.eval import rows as rows_py
from jepa_mu.runner.plan import GRID_ANCHORS, parse_run_id
from jepa_mu.train.stopping import plateau_decision_epoch
from jepa_mu.utils.hashing import canonical_json, sha256_file, write_sha256_manifest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "docs" / "paper" / "exploratory" / "e2" / "e2.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("e2_exploratory", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve the module's annotations through it
    spec.loader.exec_module(mod)
    return mod


e2 = _load_script()

SMALL_B = 200
# W_ep = ceil(W / spe), W = max(3 spe, round_half_up(0.05 spe sched)) (train.optim; ruling R5),
# with the fixture's spe = 4 and each run config's schedule_epochs: TS 300 -> W = 60 -> 15;
# AudioMNIST 100 -> 20 -> 5; SC35 80 -> 16 -> 4; tabular 50 (the fixture's floor) -> 12 -> 3.
W_EP = {"elecdev": 15, "forda": 15, "pendigits": 15, "audiomnist": 5, "sc35": 4}
W_EP_TAB = 3
PATIENCE = {"ts": 30, "audiomnist": 10, "sc35": 8, "tab": 8}  # max(8, ceil(sched / 10))
E_CAP = {"ts": 300, "audiomnist": 100, "sc35": 80, "tab": 163}  # cells.csv epoch_cap
EARLY_ALL, EARLY_S0, EARLY_SUP = "forda__b1", "elecdev__b2", ("adult__b3", 2)
P_STOP, S_STOP = 40, 60  # the fixture's primary-row epochs_trained (synthetic_grid._facts)
DIVERGED = "helena__b1"


def _w_ep(cell_id: str) -> int:
    return W_EP.get(cell_id.split("__")[0], W_EP_TAB)


def _e_star(cell_id: str, arm: str, seed: int) -> int:
    w = _w_ep(cell_id)
    if arm == "jepa":
        if cell_id == EARLY_ALL:
            return w if seed == 0 else w - 1  # seed 0 ties W_ep: "e* <= W_ep" includes it
        if cell_id == EARLY_S0 and seed == 0:
            return w
        return w + 7 + seed
    return w - 2 if (cell_id, seed) == EARLY_SUP else w + 3 + seed


def _augment_summaries(root: Path) -> None:
    """Give every grid final the stop fields of a real ``train_summary.json`` (RunOutcome)."""
    for run_dir in sorted((root / "runs").iterdir()):
        rid = parse_run_id(run_dir.name)
        if rid.cell_id in GRID_ANCHORS or rid.arm == "rand":
            continue
        path = run_dir / "train_summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        e = _e_star(rid.cell_id, rid.arm, rid.seed)
        if rid.arm == "jepa":
            cont = rid.seed == 0  # amendment 1: seed 0 continues to the cap
            diverged = cont and rid.cell_id == DIVERGED
            summary.update(
                best_epoch=e,
                primary_stopped_by="plateau",
                plateau_epoch=P_STOP,
                epochs_trained=70 if diverged else 100 if cont else P_STOP,
                stopped_by="diverged" if diverged else "epoch_cap" if cont else "plateau",
            )
        else:
            summary.update(
                best_epoch=e,
                primary_stopped_by="plateau",
                plateau_epoch=S_STOP,
                epochs_trained=S_STOP,
                stopped_by="plateau",
            )
        path.write_text(canonical_json(summary), encoding="utf-8")


def _fix_target(cell_id: str, domain: str) -> float | None:
    """The designed Δ_fix (points) of a TS or audio cell; None keeps the filed hfix rows."""
    slope = sg.POSITIVE.slope[cell_id]
    return {"ts": 5.0 * slope, "audio": -5.0 * slope}.get(domain)


def _perturb_hfix(results_csv: Path) -> None:
    rows = sg.read_csv(results_csv)
    for r in rows:
        if (r["checkpoint"], r["endpoint"], r["metric"]) != ("hfix", "linear", "top1_acc"):
            continue
        if r["value"] == "" or r["cell_id"] in GRID_ANCHORS:
            continue
        target = _fix_target(r["cell_id"], r["domain"])
        if target is not None:
            r["value"] = repr((sg.BASE + target) / 100.0)
    sg.write_csv(results_csv, rows)


def _load_inputs(root: Path) -> scorecard.Inputs:
    results = root / "results"
    return scorecard.load_inputs(
        results_csv=results / "results.csv",
        cells_csv=results / "cells.csv",
        runs_root=root / "runs",
        configs=root / "configs",
    )


@pytest.fixture(scope="module")
def grid(tmp_path_factory):
    """The augmented synthetic grid after a final scorecard's exports: ``(root, inputs)``.
    Written once and never changed; a test that breaks something works on a copy."""
    root = tmp_path_factory.mktemp("e2grid") / "root"
    paths = sg.write(root, design=sg.POSITIVE)
    _augment_summaries(root)
    _perturb_hfix(paths.results_csv)
    inputs = _load_inputs(root)
    scorecard.exports(inputs, root / "results")  # benefit.csv, predictors.csv (and grid.csv)
    return root, inputs


@pytest.fixture(scope="module")
def run(grid, tmp_path_factory):
    """One real ``main`` run over the grid: its exit code and its output directory."""
    root, _ = grid
    out = tmp_path_factory.mktemp("e2out") / "out"
    rc = e2.main(["--root", str(root), "--out", str(out)])
    return rc, out


@pytest.fixture(scope="module")
def summary(run):
    rc, out = run
    assert rc == 0
    return json.loads((out / "e2_summary.json").read_text(encoding="utf-8"))


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _same(a: float, b: float) -> bool:
    """Bit-for-bit, with NaN equal to NaN (an undefined statistic on both paths)."""
    return (math.isnan(a) and math.isnan(b)) or a == b


def _by_domain(cells, value) -> dict[str, list[float]]:
    return {dom: [value(c) for c in cells if sg.PRED[c]["domain"] == dom] for dom in DOMAIN_ORDER}


E2B_CELLS = tuple(c for c in sg.GRID if c != DIVERGED)


# --------------------------------------------------------------------------- refusals


REQUIRED = (
    "results/results.csv",
    "results/cells.csv",
    "results/benefit.csv",
    "results/predictors.csv",
    "runs",
    "configs",
)


def _placeholder_root(tmp_path: Path) -> Path:
    root = tmp_path / "root"
    (root / "results").mkdir(parents=True)
    (root / "runs").mkdir()
    (root / "configs").mkdir()
    for name in REQUIRED[:4]:
        (root / name).write_text("", encoding="utf-8")
    return root


@pytest.mark.parametrize("missing", REQUIRED)
def test_refuses_a_missing_required_input_with_exit_2(tmp_path, capsys, missing):
    root = _placeholder_root(tmp_path)
    target = root / missing
    shutil.rmtree(target) if target.is_dir() else target.unlink()
    out = tmp_path / "out"
    assert e2.main(["--root", str(root), "--out", str(out)]) == 2
    assert missing in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("sub", ["", "results", "results/sub", "runs", "runs/x", "configs"])
def test_refuses_to_write_into_the_inputs(tmp_path, capsys, sub):
    """``--out`` may be neither ``--root`` itself nor anything under its ``results/``, ``runs/``
    or ``configs/``; the refusal comes before anything is read or created."""
    root = _placeholder_root(tmp_path)
    before = sorted(p.relative_to(root) for p in root.rglob("*"))
    out = root / sub if sub else root
    assert e2.main(["--root", str(root), "--out", str(out)]) == 2
    assert "--out" in capsys.readouterr().err
    assert sorted(p.relative_to(root) for p in root.rglob("*")) == before


def test_runs_as_an_isolated_script(tmp_path):
    """``python -I e2.py --root ... --out ...`` (the documented command) imports and refuses."""
    out = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "--root", str(tmp_path / "nowhere"), "--out", str(out)],
        capture_output=True,
        text=True,
        env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin"},
        check=False,
    )
    assert proc.returncode == 2, proc.stderr
    assert "results/results.csv" in proc.stderr
    assert not out.exists()


def test_header_names_the_plan_section_and_the_label():
    doc = e2.__doc__
    assert "§4" in doc and "E2a" in doc and "E2b" in doc
    assert e2.LABEL == "Exploratory (pre-declared 2026-11-30); never a verdict"
    assert e2.LABEL in doc
    # The plan's margin is "the prereg's own margin for H4's mediation inequality and for H5".
    assert e2.MARGIN == H5_MARGIN == H4_MED_MARGIN == 0.10


# --------------------------------------------------------------------------- faithfulness


@pytest.mark.slow
def test_primary_reads_reproduce_the_scorecard_exactly(grid):
    """On the primary d over the complete cells, E2's L2, ρ(|U|, d) and Δρ̂(|U|, C6) are the
    scorecard's own H4 and H5 values, bit for bit (and so at any B: they are point estimates)."""
    _, inputs = grid
    v = scorecard.evaluate(inputs, b=SMALL_B)
    complete = [c for c in inputs.cells if c.benefit.complete]
    own = e2.endpoint_reads(
        complete, inputs.slopes, inputs.c6, {c.cell_id: c.benefit.d for c in complete}
    )
    for dom in DOMAIN_ORDER:
        assert _same(own.l2[dom], v.h4.l2_rho[dom]), dom
        assert _same(own.rho_u[dom], v.h4.rho_mu_d[dom]), dom
        assert own.n[dom] == sum(c.domain == dom for c in complete)
    assert _same(own.delta_rho, v.h5.delta_rho["C6"])
    assert own.dropped == v.h5.dropped["C6"] == ()
    # The constructed values (synthetic_grid's docstring): L2 = ρ(μ, d) = 13/15, 19/35, 1.
    assert dict(own.l2) == pytest.approx({"ts": 13 / 15, "audio": 19 / 35, "tab": 1.0}, abs=1e-12)


@pytest.mark.slow
def test_primary_reads_reproduce_h5s_paired_drop(grid):
    """A C6 constant over audio's cells drops audio for both |U| and C6 (H5's paired drop, the
    weights renormalized over TS and tabular); E2 reproduces H5's Δρ̂_C6 and its drop."""
    _, inputs = grid
    c6 = {
        cid: (0.25, 0.25, 0.25) if sg.PRED[cid]["domain"] == "audio" else seeds
        for cid, seeds in inputs.c6.items()
    }
    grid_cells = list(inputs.cells)
    h5 = robustness.h5(grid_cells, robustness.filed_controls(grid_cells), c6, b=2)
    complete = [c for c in grid_cells if c.benefit.complete]
    own = e2.endpoint_reads(complete, inputs.slopes, c6, {c.cell_id: c.benefit.d for c in complete})
    assert h5.dropped["C6"] == ("audio",) == own.dropped
    assert _same(own.delta_rho, h5.delta_rho["C6"])
    assert math.isnan(own.rho_c6["audio"]) and not math.isnan(own.rho_u["audio"])


@pytest.mark.slow
def test_the_run_records_its_faithfulness_check(summary):
    check = summary["faithfulness"]
    assert check["passed"] is True
    assert set(check["values"]) == {
        *(f"l2_rho[{d}]" for d in DOMAIN_ORDER),
        *(f"rho_mu_d[{d}]" for d in DOMAIN_ORDER),
        "delta_rho[C6]",
    }
    for pair in check["values"].values():
        assert pair["e2"] == pair["scorecard"]
    assert check["dropped_c6"] == {"e2": [], "scorecard": []}


@pytest.mark.slow
def test_a_failed_faithfulness_check_reports_nothing(grid, tmp_path, monkeypatch, capsys):
    """If E2's statistic does not reproduce the scorecard's, E2b is not reported (exit 3)."""
    root, inputs = grid
    real = e2.secondary.h4

    def off_by_an_ulp(*args, **kw):
        res = real(*args, **kw)
        l2 = {d: math.nextafter(x, 2.0) for d, x in res.l2_rho.items()}
        return dataclasses.replace(res, l2_rho=l2)

    monkeypatch.setattr(e2, "load", lambda _root: inputs)
    monkeypatch.setattr(e2.secondary, "h4", off_by_an_ulp)
    out = tmp_path / "out"
    assert e2.main(["--root", str(root), "--out", str(out)]) == 3
    assert "faithfulness" in capsys.readouterr().err
    assert not out.exists()


# --------------------------------------------------------------------------- Δ_0 and Δ_fix


@pytest.mark.slow
def test_delta_0_is_seed_0s_primary_minus_the_arm_s_mean(grid):
    """Δ_0 is benefit.delta_fix's arithmetic with seed 0's linear primary in place of its hfix:
    the mean over its 3 probe seeds minus the mean of the 5 Arm S primaries (points)."""
    _, inputs = grid
    for c in inputs.cells:
        want = float(c.runs.acc_p[0].mean() - c.runs.acc_s.mean(axis=1).mean())
        assert e2.delta_0(inputs.results, c.cell_id) == want, c.cell_id
    # The filed hfix rows of tabular are the primary's + 0.5 points: Δ_fix - Δ_0 = 0.5 there.
    adult = next(c for c in inputs.cells if c.cell_id == "adult__b2")
    assert adult.benefit.delta_fix - e2.delta_0(inputs.results, "adult__b2") == pytest.approx(0.5)


@pytest.mark.slow
def test_per_cell_table_carries_the_exported_delta_fix(run, grid):
    _, out = run
    root, inputs = grid
    exported = {r["cell_id"]: r for r in _csv_rows(root / "results" / "benefit.csv")}
    predictors = {r["cell_id"]: r for r in _csv_rows(root / "results" / "predictors.csv")}
    with (out / "e2b_cells.csv").open(newline="", encoding="utf-8") as f:
        header = next(csv.reader(f))
    # §4.2's per-cell quantities and their inputs; no derived number the plan does not declare.
    assert header == [
        "position",
        "cell_id",
        "domain",
        "label",
        "unstable_count",
        "early_rank_slope",
        "c6_one_epoch_slope",
        "delta_fix",
        "delta_fix_status",
        "delta_0",
        "in_e2b",
        "excluded_reason",
        "p_s0_e_star",
        "p_s0_e_star_minus_w_ep",
        "p_s0_early",
        "p_n_early",
    ]
    rows = _csv_rows(out / "e2b_cells.csv")
    assert [r["cell_id"] for r in rows] == [c.cell_id for c in inputs.cells]
    for r in rows:
        cid = r["cell_id"]
        assert r["delta_fix"] == exported[cid]["delta_fix"]
        assert r["delta_fix_status"] == exported[cid]["delta_fix_status"]
        assert r["early_rank_slope"] == predictors[cid]["early_rank_slope"]
        assert r["c6_one_epoch_slope"] == predictors[cid]["c6_one_epoch_slope"]
        assert r["delta_0"] == repr(e2.delta_0(inputs.results, cid))
        assert r["in_e2b"] == str(cid != DIVERGED)
    div = next(r for r in rows if r["cell_id"] == DIVERGED)
    assert div["delta_fix"] == "" and div["delta_fix_status"] == scorecard.DELTA_FIX_DIVERGED
    assert scorecard.DELTA_FIX_DIVERGED in div["excluded_reason"]
    s0 = {r["cell_id"]: r for r in rows}
    assert s0[EARLY_S0]["p_s0_early"] == "True" and s0[EARLY_S0]["p_n_early"] == "1"
    assert s0[EARLY_ALL]["p_n_early"] == "3" and s0["forda__b2"]["p_n_early"] == "0"


@pytest.mark.slow
def test_refuses_exports_that_are_not_the_scorecards(grid, tmp_path):
    """benefit.csv's Δ_fix and predictors.csv's slopes must be the ones E2 recomputes."""
    root, inputs = grid
    results = tmp_path / "results"
    results.mkdir()
    for name in ("benefit.csv", "predictors.csv"):
        shutil.copyfile(root / "results" / name, results / name)
    e2.check_exports(inputs, results)  # the scorecard's own exports pass
    rows = sg.read_csv(results / "benefit.csv")
    rows[3]["delta_fix"] = repr(float(rows[3]["delta_fix"]) + 1e-9)
    sg.write_csv(results / "benefit.csv", rows)
    with pytest.raises(ValueError, match="benefit.csv"):
        e2.check_exports(inputs, results)
    shutil.copyfile(root / "results" / "benefit.csv", results / "benefit.csv")
    rows = sg.read_csv(results / "predictors.csv")
    row = next(r for r in rows if r["in_grid"] == "true")
    row["c6_one_epoch_slope"] = repr(float(row["c6_one_epoch_slope"]) * 2)
    sg.write_csv(results / "predictors.csv", rows)
    with pytest.raises(ValueError, match="predictors.csv"):
        e2.check_exports(inputs, results)


# --------------------------------------------------------------------------- E2b


def _expected_e2b() -> dict:
    """E2b from the design alone, with the frozen primitives: Δ_0 ranks like d (seed 0 is the
    cell mean minus 0.2 points), and Δ_fix ranks by _fix_target in TS and audio and like d in
    tabular."""
    d = sg.POSITIVE.d
    fix = {
        c: _fix_target(c, sg.PRED[c]["domain"]) if sg.PRED[c]["domain"] != "tab" else d[c]
        for c in E2B_CELLS
    }
    mu = {c: float(sg.PRED[c]["unstable_count"]) for c in E2B_CELLS}
    out = {}
    for name, y in (("fix", fix), ("0", d)):
        doms = _by_domain(E2B_CELLS, lambda c: c)
        rho = {
            k: {
                dom: stats.spearman([src[c] for c in cs], [y[c] for c in cs])
                for dom, cs in doms.items()
            }
            for k, src in (("l2", sg.POSITIVE.slope), ("u", mu), ("c6", sg.POSITIVE.c6))
        }
        w = {dom: len(cs) for dom, cs in doms.items()}
        out[name] = {
            **rho,
            "delta_rho": stats.pooled(rho["u"], w) - abs(stats.pooled(rho["c6"], w)),
        }
    return out


@pytest.mark.slow
def test_e2b_reads_on_the_designed_grid(summary):
    want = _expected_e2b()
    got = summary["e2b"]
    assert got["status"] == "computed"
    assert got["n_cells"] == 23 and got["excluded"] == {
        DIVERGED: f"no Δ_fix: {scorecard.DELTA_FIX_DIVERGED}"
    }
    per = got["per_domain"]
    assert {dom: per[dom]["n"] for dom in DOMAIN_ORDER} == {"ts": 9, "audio": 6, "tab": 8}
    for dom in DOMAIN_ORDER:
        p = per[dom]
        assert p["l2_fix"] == pytest.approx(want["fix"]["l2"][dom], abs=1e-11)
        assert p["l2_0"] == pytest.approx(want["0"]["l2"][dom], abs=1e-11)
        assert p["delta_l2"] == pytest.approx(
            want["0"]["l2"][dom] - want["fix"]["l2"][dom], abs=1e-11
        )
        for k in ("u", "c6"):
            assert p[f"rho_{k}_fix"] == pytest.approx(want["fix"][k][dom], abs=1e-11)
            assert p[f"rho_{k}_0"] == pytest.approx(want["0"][k][dom], abs=1e-11)
    # The design: TS Δ_fix ranks like the slope (L2_fix = 1 > L2_0 = 13/15), audio against it.
    assert per["ts"]["l2_fix"] == 1.0 and per["audio"]["l2_fix"] == -1.0
    assert per["ts"]["delta_l2"] == pytest.approx(13 / 15 - 1)
    assert per["audio"]["delta_l2"] == pytest.approx(19 / 35 + 1)
    assert per["tab"]["delta_l2"] == 0.0
    assert {dom: per[dom]["reading_l2"]["code"] for dom in DOMAIN_ORDER} == {
        "ts": "le_minus_margin",
        "audio": "ge_margin",
        "tab": "within",
    }
    assert per["ts"]["reading_l2"]["text"] == e2.READING_L2["le_minus_margin"]
    pooled = got["pooled"]
    assert pooled["delta_rho_fix"] == pytest.approx(want["fix"]["delta_rho"], abs=1e-11)
    assert pooled["delta_rho_0"] == pytest.approx(want["0"]["delta_rho"], abs=1e-11)
    delta_c6 = want["fix"]["delta_rho"] - want["0"]["delta_rho"]
    assert pooled["delta_c6"] == pytest.approx(delta_c6, abs=1e-11)
    assert pooled["reading_c6"]["code"] == e2.reading(delta_c6)
    assert pooled["dropped_fix"] == pooled["dropped_0"] == []
    assert pooled["domain_sets_differ"] is False
    assert pooled["weights_fix"] == pooled["weights_0"] == {"ts": 9, "audio": 6, "tab": 8}
    # W3's pattern, reported and not tested: where the early-e* cells sit among E2b's cells.
    assert per["ts"]["n_cells_early_any"] == 2 and per["ts"]["n_cells_early_s0"] == 2
    assert per["audio"]["n_cells_early_any"] == 0 and per["tab"]["n_cells_early_any"] == 0


@pytest.mark.slow
def test_e2b_is_not_computable_without_any_delta_fix(grid, tmp_path):
    """Ladder item 3: Δ_fix absent everywhere. E2b says so; E2a is still computed."""
    root, inputs = grid
    cells = tuple(
        dataclasses.replace(c, benefit=dataclasses.replace(c.benefit, delta_fix=None))
        for c in inputs.cells
    )
    status = dict.fromkeys(inputs.delta_fix_status, scorecard.DELTA_FIX_NO_CONTINUATION)
    gone = dataclasses.replace(inputs, cells=cells, delta_fix_status=status)
    runs = e2.e2a(gone, root)
    assert len(runs) == 24 * 8
    part, rows = e2.e2b(gone, runs)
    assert part["status"] == "not_computable"
    assert "every" in part["reason"] and part["per_domain"] is None and part["pooled"] is None
    assert len(rows) == 24 and all(r["in_e2b"] is False for r in rows)


@pytest.mark.slow
def test_delta_c6_says_when_its_two_reads_pool_different_domains(grid):
    """Δ_fix constant over audio: Δρ_fix drops audio and Δρ_0 does not, so δ_C6 compares pools
    over different domains. The values stay as computed, and the summary says so."""
    _, inputs = grid
    cells = tuple(
        dataclasses.replace(c, benefit=dataclasses.replace(c.benefit, delta_fix=1.0))
        if c.domain == "audio" and c.benefit.delta_fix is not None
        else c
        for c in inputs.cells
    )
    part, _ = e2.e2b(dataclasses.replace(inputs, cells=cells), [])
    pooled = part["pooled"]
    assert pooled["dropped_fix"] == ["audio"] and pooled["dropped_0"] == []
    assert pooled["domain_sets_differ"] is True
    assert pooled["weights_fix"] == {"ts": 9, "tab": 8}
    assert pooled["weights_0"] == {"ts": 9, "audio": 6, "tab": 8}
    assert part["per_domain"]["audio"]["reading_l2"]["code"] == "undefined"


def test_endpoint_reads_drop_an_undefined_domain_and_renormalize():
    """A constant endpoint in one domain: its Spearman is undefined and the domain is dropped for
    both |U| and C6, the weights renormalized over the rest (the H1 / H5 rule)."""
    cells = [c for c in _toy_cells()]
    y = {c.cell_id: (1.0 if c.domain == "audio" else float(i)) for i, c in enumerate(cells)}
    slopes = {c.cell_id: (0.1 * i, 0.1 * i, 0.1 * i) for i, c in enumerate(cells)}
    c6 = {c.cell_id: (-0.1 * i,) * 3 for i, c in enumerate(cells)}
    r = e2.endpoint_reads(cells, slopes, c6, y)
    assert math.isnan(r.l2["audio"]) and math.isnan(r.rho_u["audio"])
    assert r.dropped == ("audio",)
    ts, tab = r.n["ts"], r.n["tab"]
    want = (ts * r.rho_u["ts"] + tab * r.rho_u["tab"]) / (ts + tab) - abs(
        (ts * r.rho_c6["ts"] + tab * r.rho_c6["tab"]) / (ts + tab)
    )
    assert r.delta_rho == pytest.approx(want, abs=1e-12)


def _toy_cells():
    """Minimal CellInputs for the pure-function tests (only domain, cell_id and μ are read)."""
    from jepa_mu.analysis.benefit import CellInput

    out = []
    for dom, ds in (("ts", "forda"), ("audio", "sc35"), ("tab", "adult")):
        for k, bb in enumerate(("b1", "b2", "b3")):
            cid = f"{ds}__{bb}"
            out.append(
                CellInput(
                    cell_id=cid,
                    domain=dom,
                    dataset=ds,
                    backbone=bb,
                    position=len(out),
                    mu=float(10 + k),
                    runs=None,
                    benefit=None,
                    row={},
                )
            )
    return out


@pytest.mark.parametrize(
    ("delta", "code"),
    [
        (0.10, "ge_margin"),
        (0.10 - 5e-10, "ge_margin"),  # RD-B9: within 1e-9 of 0.10 is a tie, and ">=" includes it
        (0.10 + 2e-9, "ge_margin"),
        (0.10 - 2e-9, "within"),  # just outside the tie band: strictly between
        (0.0999, "within"),
        (0.0, "within"),
        (-0.0999, "within"),
        (-0.10, "le_minus_margin"),
        (-0.10 + 5e-10, "le_minus_margin"),
        (-0.10 + 2e-9, "within"),  # just outside the tie band: strictly between
        (-0.10 - 2e-9, "le_minus_margin"),
        (-0.5, "le_minus_margin"),
        (math.nan, "undefined"),
    ],
)
def test_reading_rule(delta, code):
    assert e2.reading(delta) == code
    assert (
        set(e2.READING_L2)
        == set(e2.READING_C6)
        == {
            "ge_margin",
            "within",
            "le_minus_margin",
            "undefined",
        }
    )


# --------------------------------------------------------------------------- E2a


@pytest.mark.slow
def test_e2a_runs_table(run, grid):
    _, out = run
    _, inputs = grid
    rows = _csv_rows(out / "e2a_runs.csv")
    assert len(rows) == 24 * (3 + 5)
    positions = {c.cell_id: c.position for c in inputs.cells}
    order = [(positions[r["cell_id"]], r["arm"] != "jepa", int(r["seed"])) for r in rows]
    assert order == sorted(order)
    epochs = {
        r["run_id"]: r["epochs_trained"] for r in inputs.results if r["checkpoint"] == "primary"
    }
    for r in rows:
        cid, arm, seed = r["cell_id"], r["arm"], int(r["seed"])
        dom = sg.PRED[cid]["domain"]
        slot = dom if dom in ("ts", "tab") else cid.split("__")[0]
        e, w = _e_star(cid, arm, seed), _w_ep(cid)
        stop = P_STOP if arm == "jepa" else S_STOP
        assert int(r["e_star"]) == e and int(r["w_ep"]) == w
        assert int(r["e_stop"]) == stop and r["e_stop"] == epochs[r["run_id"]]
        assert int(r["patience"]) == PATIENCE[slot] and int(r["e_cap"]) == E_CAP[slot]
        assert r["primary_stopped_by"] == "plateau"
        assert float(r["e_star_over_e_stop"]) == e / stop
        assert float(r["e_star_over_e_cap"]) == e / E_CAP[slot]
        assert int(r["e_star_minus_w_ep"]) == e - w
        assert r["early_e_star"] == str(e <= w)
    early = {(r["cell_id"], r["arm"], int(r["seed"])) for r in rows if r["early_e_star"] == "True"}
    assert early == {
        (EARLY_ALL, "jepa", 0),
        (EARLY_ALL, "jepa", 1),
        (EARLY_ALL, "jepa", 2),
        (EARLY_S0, "jepa", 0),
        (*EARLY_SUP[:1], "sup", EARLY_SUP[1]),
    }


@pytest.mark.slow
def test_e2a_cells_and_counts(run, summary):
    _, out = run
    rows = {(r["cell_id"], r["arm"]): r for r in _csv_rows(out / "e2a_cells.csv")}
    assert len(rows) == 48
    f = rows[(EARLY_ALL, "jepa")]
    assert f["e_star_by_seed"] == "15;14;14" and float(f["median_e_star"]) == 14.0
    assert f["e_star_minus_w_ep_by_seed"] == "0;-1;-1"
    assert (f["n_early"], f["early_any"], f["early_all"]) == ("3", "True", "True")
    g = rows[(EARLY_S0, "jepa")]
    assert (g["n_early"], g["early_any"], g["early_all"]) == ("1", "True", "False")
    s = rows[("adult__b3", "sup")]
    assert s["seeds"] == "0;1;2;3;4" and s["e_star_by_seed"] == "6;7;1;9;10"
    assert float(s["median_e_star"]) == 7.0 and s["n_early"] == "1"
    a = summary["e2a"]
    assert a["early_rule"] == "e* <= W_ep"
    assert (a["jepa"]["n_runs"], a["jepa"]["n_early"], a["jepa"]["n_e_star_undefined"]) == (
        72,
        4,
        0,
    )
    assert a["jepa"]["cells_any_early"] == [EARLY_S0, EARLY_ALL]  # position order
    assert a["jepa"]["cells_all_early"] == [EARLY_ALL]
    assert a["sup"]["n_runs"] == 120 and a["sup"]["n_early"] == 1
    assert a["sup"]["cells_any_early"] == ["adult__b3"] and a["sup"]["cells_all_early"] == []
    assert a["jepa"]["by_domain"]["ts"] == {
        "n_runs": 27,
        "n_early": 4,
        "n_cells_any_early": 2,
        "n_cells_all_early": 1,
    }


@pytest.mark.slow
def test_e2a_refuses_a_stop_epoch_the_rows_do_not_carry(grid, tmp_path):
    """e_stop is results.csv's epochs_trained on the run's primary rows (eval/rows.py's rule);
    a summary that disagrees with its own rows is refused, and a missing one is a missing input."""
    root, inputs = grid
    copy = tmp_path / "root"
    shutil.copytree(root, copy)
    run_id = next(
        r.run_id
        for r in inputs.runs.values()
        if r.arm == "jepa" and r.seed == 1 and r.kind == "final"
    )
    path = copy / "runs" / run_id / "train_summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(canonical_json({**summary, "plateau_epoch": P_STOP + 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="epochs_trained"):
        e2.e2a(inputs, copy)
    path.unlink()
    with pytest.raises(e2.MissingInput, match="train_summary.json"):
        e2.e2a(inputs, copy)


# Every stop the trainer can write, for one cell (forda__b2: W_ep 15, patience 30, E 300). The
# summary's stop fields are built as train/loop.py writes them at the stop (``decided`` is
# ``hfix and plateau_fired``; then ``plateau_epoch = plateau_decision_epoch(...)``), with Arm S's
# ``plateau_epoch`` from ``train/supervised.sup_summary_fields``; the primary rows' fields are
# eval/rows.py's own ``_training`` on that summary.
STOP_CELL = "forda__b2"
STOPS = [
    pytest.param("jepa", 0, "epoch_cap", 300, True, 20, id="p-s0-plateau-then-cap"),
    pytest.param("jepa", 0, "diverged", 120, True, 20, id="p-s0-plateau-then-diverged"),
    pytest.param("jepa", 0, "epoch_cap", 300, False, 280, id="p-s0-cap-without-plateau"),
    pytest.param("jepa", 0, "diverged", 20, False, 12, id="p-s0-diverged-before-plateau"),
    pytest.param("jepa", 1, "plateau", 50, True, 20, id="p-s1-plateau"),
    pytest.param("jepa", 1, "epoch_cap", 300, False, 280, id="p-s1-epoch-cap"),
    pytest.param("jepa", 2, "diverged", 3, False, None, id="p-s2-diverged-never-validated"),
    pytest.param("jepa", 2, "manual", 33, False, 25, id="p-s2-manual"),
    pytest.param("sup", 0, "plateau", 60, True, 30, id="s-plateau"),
    pytest.param("sup", 1, "compute_cap", 77, False, 70, id="s-compute-cap"),
    pytest.param("sup", 2, "hard_ceiling", 900, False, 850, id="s-hard-ceiling"),
    pytest.param("sup", 3, "diverged", 5, False, 4, id="s-diverged"),
    pytest.param("sup", 4, "manual", 12, False, 8, id="s-manual"),
]


def _trainer_summary(arm, seed, reason, epochs, *, fired, best) -> dict:
    """The stop fields of ``train_summary.json`` as the trainer writes them."""
    if arm == "jepa" and seed == 0 and fired:  # hfix: the plateau decided e_p, training went on
        primary_by = "plateau"
        plateau_epoch = plateau_decision_epoch(best, W_EP["forda"], PATIENCE["ts"])
    else:  # the primary is the stop (Arm S has no hfix; sup_summary_fields agrees)
        primary_by, plateau_epoch = reason, epochs if reason == "plateau" else None
    return {
        "stopped_by": reason,
        "epochs_trained": epochs,
        "best_epoch": best,
        "plateau_epoch": plateau_epoch,
        "primary_stopped_by": primary_by,
        "gpu_s": 1.0,
        "primary_gpu_s": 1.0,
    }


def _stop_case(grid, tmp_path, arm, seed, fields):
    """A root holding only what ``_run_row`` reads for one run of STOP_CELL, the run's summary
    given ``fields``: ``(state, cell, cells_row, root, summary)``."""
    root, inputs = grid
    state = next(
        s
        for s in inputs.runs.values()
        if s.kind == "final" and (s.cell_id, s.arm, s.seed) == (STOP_CELL, arm, seed)
    )
    copy = tmp_path / "root"
    (copy / "runs" / state.run_id).mkdir(parents=True)
    (copy / "results").mkdir()
    shutil.copytree(root / "configs", copy / "configs")
    shutil.copyfile(root / "results" / "cells.csv", copy / "results" / "cells.csv")
    path = root / "runs" / state.run_id / "train_summary.json"
    summary = {**json.loads(path.read_text(encoding="utf-8")), **fields}
    (copy / "runs" / state.run_id / "train_summary.json").write_text(
        canonical_json(summary), encoding="utf-8"
    )
    cell = next(c for c in inputs.cells if c.cell_id == STOP_CELL)
    cells_row = next(r for r in inputs.cells_rows if r["cell_id"] == STOP_CELL)
    return state, cell, cells_row, copy, summary


@pytest.mark.slow
@pytest.mark.parametrize(("arm", "seed", "reason", "epochs", "fired", "best"), STOPS)
def test_e2a_reads_every_stop_as_rows_py_files_it(
    grid, tmp_path, arm, seed, reason, epochs, fired, best
):
    """For every stop reason, e_stop and the stop reason E2a reads from the summary are what
    eval/rows.py files on the run's primary rows, so the check accepts every real run."""
    fields = _trainer_summary(arm, seed, reason, epochs, fired=fired, best=best)
    state, cell, cells_row, copy, summary = _stop_case(grid, tmp_path, arm, seed, fields)
    filed = rows_py._training(parse_run_id(state.run_id), summary, "primary", "test")
    state = dataclasses.replace(state, stopped_by=filed["stopped_by"])  # the loader's rows' value
    row = e2._run_row(
        state, cell, cells_row, [{"epochs_trained": filed["epochs_trained"]}], root=copy
    )
    assert str(row["e_stop"]) == filed["epochs_trained"]
    assert row["primary_stopped_by"] == filed["stopped_by"]
    # Seed 0 after a plateau: the primary's own epoch e_p, not the continuation's last epoch.
    assert row["e_stop"] == (
        summary["plateau_epoch"] if seed == 0 and fired and arm == "jepa" else epochs
    )
    undefined = (
        "e_star",
        "e_star_over_e_stop",
        "e_star_over_e_cap",
        "e_star_minus_w_ep",
        "early_e_star",
    )
    if best is None:
        assert all(row[k] is None for k in undefined)
    else:
        assert row["e_star_minus_w_ep"] == best - W_EP["forda"]
        assert row["early_e_star"] is (best <= W_EP["forda"])


@pytest.mark.slow
def test_e2a_refuses_rows_that_carry_seed_0s_continuation(grid, tmp_path):
    """Seed 0 trained on to the cap after its plateau; its primary rows describe the primary (e_p,
    "plateau"). Rows carrying the continuation's epoch or stop reason, or two different epochs,
    are refused."""
    fields = _trainer_summary("jepa", 0, "epoch_cap", 300, fired=True, best=20)
    state, cell, cells_row, copy, summary = _stop_case(grid, tmp_path, "jepa", 0, fields)
    e_p = str(summary["plateau_epoch"])
    ok = dataclasses.replace(state, stopped_by="plateau")
    assert e2._run_row(ok, cell, cells_row, [{"epochs_trained": e_p}], root=copy)["e_stop"] == 50
    with pytest.raises(ValueError, match="epochs_trained"):
        e2._run_row(ok, cell, cells_row, [{"epochs_trained": "300"}], root=copy)
    with pytest.raises(ValueError, match="epochs_trained"):
        e2._run_row(
            ok, cell, cells_row, [{"epochs_trained": e_p}, {"epochs_trained": "300"}], root=copy
        )
    cont = dataclasses.replace(state, stopped_by="epoch_cap")
    with pytest.raises(ValueError, match="primary_stopped_by"):
        e2._run_row(cont, cell, cells_row, [{"epochs_trained": e_p}], root=copy)


@pytest.mark.slow
def test_a_run_that_never_validated_has_no_e_star(grid, tmp_path):
    """``best_epoch`` null (a run that never validated): E2 still writes everything. The run's e*
    columns and flag are empty, the cell's median is over the seeds that have an e*, and the run
    counts in ``n_runs`` and ``n_e_star_undefined``, never as early."""
    root, inputs = grid
    copy = tmp_path / "root"
    shutil.copytree(root, copy)
    run_id = next(
        s.run_id
        for s in inputs.runs.values()
        if s.kind == "final" and (s.cell_id, s.arm, s.seed) == (STOP_CELL, "sup", 3)
    )
    path = copy / "runs" / run_id / "train_summary.json"
    s = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(canonical_json({**s, "best_epoch": None}), encoding="utf-8")
    out = tmp_path / "out"
    assert e2.main(["--root", str(copy), "--out", str(out)]) == 0
    r = next(r for r in _csv_rows(out / "e2a_runs.csv") if r["run_id"] == run_id)
    undefined = (
        "e_star",
        "e_star_over_e_stop",
        "e_star_over_e_cap",
        "e_star_minus_w_ep",
        "early_e_star",
    )
    assert [r[k] for k in undefined] == [""] * len(undefined)
    assert (r["e_stop"], r["w_ep"], r["e_cap"]) == (str(S_STOP), "15", "300")
    c = next(
        c
        for c in _csv_rows(out / "e2a_cells.csv")
        if (c["cell_id"], c["arm"]) == (STOP_CELL, "sup")
    )
    e = [_e_star(STOP_CELL, "sup", k) for k in range(5)]  # 18, 19, 20, (21), 22
    assert c["n_runs"] == "5" and c["seeds"] == "0;1;2;3;4"
    assert c["e_star_by_seed"] == f"{e[0]};{e[1]};{e[2]};;{e[4]}"
    assert float(c["median_e_star"]) == 19.5  # over the four defined seeds
    assert float(c["median_e_stop"]) == float(S_STOP)  # over all five
    assert c["e_star_minus_w_ep_by_seed"].split(";")[3] == ""
    assert (c["n_early"], c["early_any"], c["early_all"]) == ("0", "False", "False")
    a = json.loads((out / "e2_summary.json").read_text(encoding="utf-8"))["e2a"]
    assert (a["sup"]["n_runs"], a["sup"]["n_e_star_undefined"], a["sup"]["n_early"]) == (120, 1, 1)
    assert a["jepa"]["n_e_star_undefined"] == 0


@pytest.mark.slow
def test_the_early_flag_compares_through_rd_b9(grid, monkeypatch):
    """Plan §2: every comparison with a threshold goes through the RD-B9 helpers. The flag is
    ``stats.at_most(e*, W_ep)``, which on integer epochs is exactly e* <= W_ep."""
    root, inputs = grid
    calls = []
    real = stats.at_most
    monkeypatch.setattr(stats, "at_most", lambda x, t: calls.append((x, t)) or real(x, t))
    runs = e2.e2a(inputs, root)
    assert calls == [(r["e_star"], r["w_ep"]) for r in runs]


# --------------------------------------------------------------------------- outputs


@pytest.mark.slow
def test_runs_behind_a_symlink_give_the_same_outputs(run, grid, tmp_path):
    """``runs/`` a symlink to another disk: every file is named by its path under ``--root``, so
    E2 writes the same bytes as from the plain root (the manifests never resolve out of it)."""
    root, _ = grid
    copy = tmp_path / "root"
    shutil.copytree(root, copy)
    shutil.move(copy / "runs", tmp_path / "disk2")
    (copy / "runs").symlink_to(tmp_path / "disk2", target_is_directory=True)
    out = tmp_path / "out"
    assert e2.main(["--root", str(copy), "--out", str(out)]) == 0
    _, plain = run
    for n in (*e2.OUTPUTS, e2.DIGEST):
        assert (out / n).read_bytes() == (plain / n).read_bytes(), n


@pytest.mark.slow
def test_outputs_digest_and_determinism(run, grid, tmp_path, monkeypatch):
    rc, out = run
    assert rc == 0
    names = sorted(p.name for p in out.iterdir())
    assert names == sorted([*e2.OUTPUTS, e2.DIGEST])
    lines = (out / e2.DIGEST).read_text(encoding="utf-8").splitlines()
    assert lines == [f"{sha256_file(out / n)}  {n}" for n in sorted(e2.OUTPUTS)]
    text = (out / "e2_summary.json").read_text(encoding="utf-8")
    assert canonical_json(json.loads(text)) == text  # canonical JSON, byte for byte
    s = json.loads(text)
    assert s["label"] == e2.LABEL and s["analysis"] == "E2" and s["margin"] == 0.1
    assert set(s["inputs"]) == {
        "results.csv",
        "cells.csv",
        "benefit.csv",
        "predictors.csv",
        "predictions-v1.csv",
        "train_summaries",
        "run_configs",
        "loader_run_files",
        "backbone_recipes",
    }
    root, inputs = grid
    for name in ("results.csv", "cells.csv", "benefit.csv", "predictors.csv"):
        assert s["inputs"][name] == sha256_file(root / "results" / name)
    # The per-run files, one fingerprint per family: the sha256 of the repository's own
    # sha256sum-format manifest of them (utils.hashing.write_sha256_manifest).
    run_ids = [r["run_id"] for r in _csv_rows(out / "e2a_runs.csv")]
    families = {
        "train_summaries": [root / "runs" / i / "train_summary.json" for i in run_ids],
        "run_configs": [root / "configs" / "runs" / f"{i}.yaml" for i in run_ids],
        "loader_run_files": [p for p in inputs.sources if (root / "runs") in p.parents],
        # read_run_config checks every run config against its frozen recipe (_backbone_block)
        "backbone_recipes": [
            root / "configs" / "backbones" / f"{b}.yaml" for b in ("b1", "b2", "b3")
        ],
    }
    for key, paths in families.items():
        digest = write_sha256_manifest(paths, root, tmp_path / f"{key}.sha256")
        n = len({q.resolve() for q in paths})  # duplicates collapse, as in the manifest
        assert s["inputs"][key] == {"n_files": n, "manifest_sha256": digest}, key
    assert s["inputs"]["train_summaries"]["n_files"] == 192
    assert s["inputs"]["loader_run_files"]["n_files"] > 192
    monkeypatch.setattr(e2, "load", lambda _root: inputs)
    again = tmp_path / "again"
    assert e2.main(["--root", str(root), "--out", str(again)]) == 0
    for n in (*e2.OUTPUTS, e2.DIGEST):
        assert (again / n).read_bytes() == (out / n).read_bytes(), n
