"""The scorecard: the one place H1-H5, the gate and the secondaries become reported verdicts
(plan Task 20).

Spec: 05 §8.1 (the tree, ``--interim``), 04 §7.6-§7.8; digest B R3, R28, R29, C4, C9, G9, G14,
G16; digest A G-A16; digest D G-20; rulings §4 (the synthetic full grid) and the parked Task-20
rulings (Δ_fix completeness, the Arm R floor count, anchor OK in the scoping row, assembly only).

The end-to-end run reads ``fixtures.synthetic_grid.POSITIVE``, whose verdicts are known by
construction (that module's docstring derives each one). It runs every bootstrap at the frozen B,
so it is slow and runs once per module; the other tests copy the written grid and break one thing.
"""

import dataclasses
import shutil
from pathlib import Path

import pytest
from fixtures import synthetic_grid as sg

from jepa_mu.analysis import confirm, frozen, robustness, scorecard, secondary
from jepa_mu.analysis.frozen import READINGS

FULL_POSITIVE = "H1+H2 pass, H5 passes"


# --------------------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def grid(tmp_path_factory) -> sg.GridPaths:
    """The synthetic grid, written once and never changed: every test works on a copy."""
    return sg.write(tmp_path_factory.mktemp("synthetic") / "root", design=sg.POSITIVE)


@pytest.fixture(scope="module")
def final(grid, tmp_path_factory):
    """One final ``main`` run on a copy of the grid: its exit code, the Inputs and Verdicts it
    evaluated, and the root it wrote ``scorecard.md`` and the exports into."""
    paths = copy_grid(grid, tmp_path_factory.mktemp("final") / "root")
    seen = {}
    real = scorecard.evaluate

    def spy(inputs):
        seen["inputs"] = inputs
        seen["verdicts"] = real(inputs)
        return seen["verdicts"]

    mp = pytest.MonkeyPatch()
    mp.setattr(scorecard, "evaluate", spy)
    try:
        rc = scorecard.main(["--root", str(paths.root)])
    finally:
        mp.undo()
    return rc, seen["inputs"], seen["verdicts"], paths.root


def copy_grid(grid: sg.GridPaths, dst: Path) -> sg.GridPaths:
    shutil.copytree(grid.root, dst)
    return sg.GridPaths(
        dst, dst / "results/results.csv", dst / "results/cells.csv", dst / "runs", dst / "configs"
    )


def load(paths: sg.GridPaths) -> scorecard.Inputs:
    return scorecard.load_inputs(
        results_csv=paths.results_csv,
        cells_csv=paths.cells_csv,
        runs_root=paths.runs_root,
        configs=paths.configs,
    )


def drop_rows(paths: sg.GridPaths, keep) -> None:
    rows = sg.read_csv(paths.results_csv)
    sg.write_csv(paths.results_csv, [r for r in rows if keep(r)])


# --------------------------------------------------------------------------- the end-to-end run


@pytest.mark.slow
def test_scorecard_synthetic_known_verdicts(final):
    rc, inputs, v, root = final
    assert rc == 0
    # The constructed verdicts (synthetic_grid's docstring derives each one).
    assert v.h1.verdict == "pass"
    assert v.h1.rho_dom["ts"] == pytest.approx(13 / 15, abs=1e-12)
    assert v.h1.rho_dom["audio"] == pytest.approx(19 / 35, abs=1e-12)
    assert v.h1.rho_dom["tab"] == pytest.approx(1.0, abs=1e-12)
    assert v.h2.verdict == "pass"
    assert v.h2.scored == ("ts", "audio", "tab") and v.h2.n_resolvable == 24
    assert dict(v.h2.ba) == pytest.approx({"ts": 6 / 7, "audio": 7 / 8, "tab": 1.0})
    assert v.h3.verdict == "pass"
    assert dict(v.h3.order_match) == {"ts": True, "audio": True, "tab": False}
    assert v.h3.share >= 0.6
    assert v.h4.verdict == "pass"
    assert set(v.h4.l1.values()) == {"holds"}
    assert dict(v.h4.l2) == {"ts": "holds", "audio": "indeterminate", "tab": "holds"}
    assert set(v.h4.localizing.values()) == {None}
    assert v.anchor is not None and v.anchor.ok
    assert v.h5.verdict == "pass"
    assert v.h5.dropped["C4"] == ("audio",)
    # The closest control: C4, Δρ̂ = (13/15 + 1)/2 - |ρ_C4| over TS and tabular (pr:1608-1615).
    assert v.h5.delta_rho["C4"] == pytest.approx((13 / 15 + 1) / 2 - abs(_rho_c4()), abs=1e-12)
    # Exactly the constructed tree row (RD-B7).
    assert scorecard.tree_paths(v) == [FULL_POSITIVE]
    # The context the fixture planted.
    by_id = {c.cell_id: c for c in inputs.cells}
    assert by_id["forda__b2"].benefit.flagged_k == 1
    assert inputs.delta_fix_status["helena__b1"] == scorecard.DELTA_FIX_DIVERGED
    assert by_id["helena__b1"].benefit.delta_fix is None
    assert {s for c, s in inputs.delta_fix_status.items() if c != "helena__b1"} == {"ok"}
    assert set(inputs.arm_r_n.values()) == {3}

    md = (root / "results" / "scorecard.md").read_text(encoding="utf-8")
    for hyp, family in (
        ("H1", "confirmatory"),
        ("H2", "confirmatory"),
        ("H3", "secondary"),
        ("H4", "secondary"),
        ("H5", "secondary"),
    ):
        assert f"| {hyp} | {family} | **pass** |" in md
    assert md.count("| **pass** |") == 5
    assert "## Tree path" in md and FULL_POSITIVE in md
    # The frozen-key header (B R28; X10/RD-B9 disclosed from the registry, never hard-coded).
    assert "SeedSequence([20261118, 900, analysis_id, *extra])" in md
    assert "B = 10,000" in md and "B = 2,000" in md
    assert "[219, 281]" in md and "[941, 1059]" in md
    assert READINGS["RD-B2"].reading in md
    assert READINGS["RD-B9"].reading in md
    # The context tables (B G9): the attentive delta with n_params, kNN d and knn_rho.
    assert "### Attentive delta per domain" in md
    for n in sg.N_PARAMS.values():
        assert str(n) in md
    assert "### kNN" in md and "knn200 d" in md
    assert scorecard.INTERIM_STAMP not in md
    for name in scorecard.EXPORTS:
        assert (root / "results" / name).is_file()


def _rho_c4() -> float:
    """The filed C4 against POSITIVE's d: TS and tabular blocks, audio dropped (constant)."""
    from jepa_mu.analysis import stats

    out = []
    for dom in ("ts", "tab"):
        cells = [c for c in sg.GRID if sg.PRED[c]["domain"] == dom]
        out.append(
            stats.spearman(
                [float(sg.PRED[c]["data_side_only"]) for c in cells],
                [sg.POSITIVE.d[c] for c in cells],
            )
        )
    return sum(out) / 2


@pytest.mark.slow
def test_rd_b7_tree_rows(final):
    """RD-B7: every row of 05:1175-1182 whose condition holds, in the table's order."""
    v = final[2]
    rows = [r.outcome for r in scorecard.TREE_ROWS]
    assert len(rows) == 6 and rows[2] == FULL_POSITIVE

    def h4_with(**per_domain):
        l1 = {**v.h4.l1, **per_domain.get("l1", {})}
        loc = {**v.h4.localizing, **per_domain.get("localizing", {})}
        return dataclasses.replace(v.h4, l1=l1, localizing=loc)

    # Row 1 needs anchor OK as well (parked ruling 3, 05:1176).
    scoping = h4_with(l1={"tab": "fails"}, localizing={"tab": "scoping_null"})
    assert scorecard.tree_paths(dataclasses.replace(v, h4=scoping)) == [rows[0], rows[2]]
    no_anchor = dataclasses.replace(v.anchor, ok=False)
    assert scorecard.tree_paths(dataclasses.replace(v, h4=scoping, anchor=no_anchor)) == [rows[2]]
    assert scorecard.tree_paths(dataclasses.replace(v, h4=scoping, anchor=None)) == [rows[2]]
    # Row 2: L1 holds and L2 fails in a domain (the localizing outcome).
    mech = h4_with(localizing={"audio": "mechanism_null"})
    assert scorecard.tree_paths(dataclasses.replace(v, h4=mech)) == [rows[1], rows[2]]
    # Rows 3 and 4 split on H5; "not supported" is neither (reported in the md as a note).
    falsified = dataclasses.replace(v.h5, verdict="falsified")
    assert scorecard.tree_paths(dataclasses.replace(v, h5=falsified)) == [rows[3]]
    unsupported = dataclasses.replace(v.h5, verdict="not_supported")
    assert scorecard.tree_paths(dataclasses.replace(v, h5=unsupported)) == []
    # Row 5: everything that is not H1 and H2 both passing is mixed (pr:1944).
    h2_under = dataclasses.replace(v.h2, verdict="underpowered")
    assert scorecard.tree_paths(dataclasses.replace(v, h2=h2_under)) == [rows[4]]
    # Row 6: σ²_BC > σ²_B + σ²_D on the zeroed components, ties by RD-B9 (not by H3's verdict:
    # an ordering falsification is not interaction-dominated).
    c = dict(v.h3.components)
    tie = {**c, "sigma2_bc": c["sigma2_b"] + c["sigma2_d"]}
    over = {**c, "sigma2_bc": c["sigma2_b"] + c["sigma2_d"] + 1.0}
    assert scorecard.tree_paths(
        dataclasses.replace(v, h3=dataclasses.replace(v.h3, components=tie))
    ) == [rows[2]]
    inter = dataclasses.replace(v.h3, components=over, verdict="falsified")
    assert scorecard.tree_paths(dataclasses.replace(v, h3=inter)) == [rows[2], rows[5]]
    order_only = dataclasses.replace(v.h3, verdict="falsified")
    assert scorecard.tree_paths(dataclasses.replace(v, h3=order_only)) == [rows[2]]
    # Rows overlap: all of them at once, in the table's order.
    every = dataclasses.replace(
        v,
        h4=h4_with(l1={"tab": "fails"}, localizing={"tab": "scoping_null", "ts": "mechanism_null"}),
        h2=h2_under,
        h3=inter,
    )
    assert scorecard.tree_paths(every) == [rows[0], rows[1], rows[4], rows[5]]


# --------------------------------------------------------------------------- interim


def test_interim_refuses_scorecard_md(grid, tmp_path, capsys):
    paths = copy_grid(grid, tmp_path / "root")
    for out in (paths.root / "results" / "scorecard.md", tmp_path / "elsewhere" / "scorecard.md"):
        rc = scorecard.main(["--interim", "p2", "--root", str(paths.root), "--out", str(out)])
        assert rc == 2
        assert "scorecard.md" in capsys.readouterr().err
        assert not out.exists()
    assert not (paths.root / "results" / "interim").exists()


def test_interim_no_verdicts_stamped(grid, tmp_path, monkeypatch):
    """G14: the P3 interim (TS and audio done, tabular not run) prints the benefit and sign
    tables and ρ_dom of the complete domains, stamped, and evaluates no verdict."""
    paths = copy_grid(grid, tmp_path / "root")
    drop_rows(paths, lambda r: r["domain"] != "tab")

    def boom(*a, **k):
        raise AssertionError("the interim evaluated a verdict")

    for mod, name in (
        (confirm, "h1"),
        (confirm, "h2"),
        (confirm, "h1_leverage"),
        (secondary, "h3"),
        (secondary, "h4"),
        (secondary, "anchor_ok"),
        (robustness, "h5"),
        (robustness, "global_gate"),
        (robustness, "frac_eq"),
        (scorecard, "evaluate"),
    ):
        monkeypatch.setattr(mod, name, boom)
    assert scorecard.main(["--interim", "p3", "--root", str(paths.root)]) == 0
    (out,) = (paths.root / "results" / "interim").iterdir()
    assert out.name.startswith("p3-") and out.suffix == ".md"
    md = out.read_text(encoding="utf-8")
    assert md.startswith(f"# {scorecard.INTERIM_STAMP}")
    assert md.count(scorecard.INTERIM_STAMP) >= 2  # top and bottom: every output stamped
    assert "## Per-cell benefit" in md and "## Signs and resolvability" in md
    assert "elecdev__b1" in md and "sc35__b3" in md
    assert "| ts | 9 of 9 | 0.8667 |" in md
    assert "| audio | 6 of 6 | 0.5429 |" in md
    assert "| tab | 0 of 9 | pending |" in md
    # No verdict, no tree, no export, no scorecard.md.
    assert "**pass**" not in md and "## Verdicts" not in md and "## Tree path" not in md
    assert not (paths.root / "results" / "scorecard.md").exists()
    for name in scorecard.EXPORTS:
        assert not (paths.root / "results" / name).exists()


def test_interim_names_the_bad_cell(grid, tmp_path):
    """Parked ruling 2: a bad Arm R (or attentive) row raises inside ``cell_inputs``; the
    message names the cell it came from."""
    paths = copy_grid(grid, tmp_path / "root")
    drop_rows(
        paths,
        lambda r: (
            not (
                r["run_id"] == "p2-forda-b1-rand-s1"
                and r["metric"] == "top1_acc"
                and r["probe_seed"] == "2"
            )
        ),
    )
    with pytest.raises(ValueError, match=r"cells\.csv forda__b1: .*p2-forda-b1-rand-s1"):
        scorecard.main(["--interim", "p2", "--root", str(paths.root)])


# --------------------------------------------------------------------------- inputs


def test_cells_csv_mu_must_match(grid, tmp_path):
    """B C4: μ is the filed predictions-v1.csv value; cells.csv's copies must be string-equal
    (a numerically equal respelling refuses too), or the scorecard refuses."""
    for i, (col, cell, new) in enumerate(
        (
            ("unstable_count", "elecdev__b1", "9216.0"),  # == 9216 as a number, not as filed
            ("unstable_count", "cifar100__b3", "1"),  # an anchor's copy is checked too
            ("data_side_only", "forda__b1", "497"),  # a control column copy
        )
    ):
        paths = copy_grid(grid, tmp_path / f"r{i}")
        rows = sg.read_csv(paths.cells_csv)
        (row,) = [r for r in rows if r["cell_id"] == cell]
        row[col] = new
        sg.write_csv(paths.cells_csv, rows)
        with pytest.raises(ValueError, match=rf"{cell}.*{col}"):
            load(paths)
    paths = copy_grid(grid, tmp_path / "nomu")
    rows = [
        {k: v for k, v in r.items() if k != "unstable_count"} for r in sg.read_csv(paths.cells_csv)
    ]
    sg.write_csv(paths.cells_csv, rows)
    with pytest.raises(ValueError, match="unstable_count"):
        load(paths)


@pytest.mark.slow
def test_mediator_slope_matches_rank_slope_e1(grid, final, tmp_path):
    """B R3 / A G-A16: the slopes come from ``mediators.jsonl`` through ``trajectory_summary``,
    and its ``one_epoch_slope`` must equal the rows' ``rank_slope_e1``."""
    inputs = final[1]
    for cell in sg.GRID:
        assert inputs.slopes[cell] == pytest.approx(
            [sg.POSITIVE.slope[cell] + 0.01 * (s - 1) for s in range(3)], abs=1e-9
        )
        assert inputs.c6[cell] == pytest.approx(
            [sg.POSITIVE.c6[cell] + 0.005 * (s - 1) for s in range(3)], abs=1e-9
        )
    for anchor in ("cifar100__b1", "cifar100__b3"):
        assert min(inputs.slopes[anchor]) > 0
    # One snapshot inside epochs 0-1 moved (epoch 0.25: off the window's centre, which OLS
    # ignores): the recomputed one-epoch slope no longer matches the rows' rank_slope_e1.
    paths = copy_grid(grid, tmp_path / "root")
    med = paths.runs_root / "p3-sc35-b2-jepa-s1" / "mediators.jsonl"
    snaps = sg.snapshot_lines(med)
    assert snaps[1]["epoch_frac"] == 0.25
    snaps[1]["rankme_c"] += 0.5
    med.write_text("".join(sg.canonical_json(s) for s in snaps), encoding="utf-8")
    with pytest.raises(ValueError, match=r"p3-sc35-b2-jepa-s1.*rank_slope_e1"):
        load(paths)


@pytest.mark.slow
def test_exports_regenerated_not_read(grid, final, tmp_path):
    """B C9: grid.csv, benefit.csv and predictors.csv are derived exports, regenerated from the
    inputs on every run and never read back."""
    _, inputs, _, root = final
    results = root / "results"
    first = {name: (results / name).read_bytes() for name in scorecard.EXPORTS}
    out = tmp_path / "again"
    out.mkdir()
    paths = scorecard.exports(inputs, out)
    assert [p.name for p in paths] == list(scorecard.EXPORTS)
    assert {p.name: p.read_bytes() for p in paths} == first
    # Deleted, then regenerated by a fresh read of the inputs, whatever stood in their place:
    # byte for byte the same, and no export is among the files the inputs were read from.
    copy = copy_grid(grid, tmp_path / "root")
    for name in scorecard.EXPORTS:
        (copy.root / "results" / name).write_text("garbage\n", encoding="utf-8")
    again = load(copy)
    assert not {p.name for p in again.sources} & set(scorecard.EXPORTS)
    assert not {p.name for p in inputs.sources} & set(scorecard.EXPORTS)
    for name in scorecard.EXPORTS:
        (copy.root / "results" / name).unlink()
    regen = scorecard.exports(again, copy.root / "results")
    assert {p.name: p.read_bytes() for p in regen} == first
    # benefit.csv files both bootstrap variances (RD-B5) and the two scorecard columns.
    head = first["benefit.csv"].split(b"\n", 1)[0].decode().split(",")
    assert {"var_d_boot", "var_delta_boot", "delta_fix_status", "arm_r_n"} <= set(head)


# --------------------------------------------------------------------------- parked rulings


@pytest.mark.slow
def test_rd_c2_delta_fix_status_and_arm_r_count(grid, final, tmp_path):
    """Parked rulings 1 and 2. Δ_fix's None says why (diverged, or no continuation by ladder
    item 3), after the expected rows are checked complete; the Arm R floor carries its count,
    and a floor over fewer than 3 runs is marked."""
    v = final[2]
    paths = copy_grid(grid, tmp_path / "root")
    # Ladder item 3 on jannis__b2: amendment 2 drops seed 0's continuation, so no hfix rows.
    run = "p4-jannis-b2-jepa-s0"
    cfg = paths.runs_root / run / "config.yaml"
    text = cfg.read_text(encoding="utf-8")
    assert "hfix: true" in text and "amendment: 1" in text
    cfg.write_text(
        text.replace("hfix: true", "hfix: false").replace("amendment: 1", "amendment: 2")
    )
    # One Arm R run of forda__b1 never ran.
    drop_rows(
        paths,
        lambda r: (
            not (r["run_id"] == run and r["checkpoint"] == "hfix")
            and r["run_id"] != "p2-forda-b1-rand-s2"
        ),
    )
    inputs = load(paths)
    assert inputs.delta_fix_status["jannis__b2"] == scorecard.DELTA_FIX_NO_CONTINUATION
    assert inputs.delta_fix_status["helena__b1"] == scorecard.DELTA_FIX_DIVERGED
    assert inputs.arm_r_n["forda__b1"] == 2 and inputs.arm_r_n["forda__b2"] == 3
    out = tmp_path / "exports"
    out.mkdir()
    scorecard.exports(inputs, out)
    rows = {r["cell_id"]: r for r in sg.read_csv(out / "benefit.csv")}
    assert rows["jannis__b2"]["delta_fix"] == "" and rows["helena__b1"]["delta_fix"] == ""
    assert rows["jannis__b2"]["delta_fix_status"] == scorecard.DELTA_FIX_NO_CONTINUATION
    assert rows["forda__b1"]["arm_r_n"] == "2" and rows["forda__b2"]["arm_r_n"] == "3"
    md = scorecard.render(v, inputs, interim=None)
    assert "over 2 runs (< 3)" in md

    # A run whose expected rows are incomplete refuses the export and the final scorecard.
    partial = copy_grid(grid, tmp_path / "partial")
    drop_rows(
        partial,
        lambda r: (
            not (
                r["run_id"] == "p2-elecdev-b3-jepa-s0"
                and r["checkpoint"] == "hfix"
                and r["endpoint"] == "knn20"
            )
        ),
    )
    with pytest.raises(ValueError, match="p2-elecdev-b3-jepa-s0"):
        scorecard.main(["--root", str(partial.root)])
    assert not (partial.root / "results" / "scorecard.md").exists()


@pytest.mark.slow
def test_rd_b9_header_from_readings(final, monkeypatch):
    """X10/RD-B9: the header discloses the tie rule from the readings registry, not a copy."""
    _, inputs, v, _ = final
    real = frozen.READINGS
    fake = {**real, "RD-B9": dataclasses.replace(real["RD-B9"], reading="SENTINEL TIE RULE")}
    monkeypatch.setattr(frozen, "READINGS", fake)
    for md in (
        scorecard.render(v, inputs, interim=None),
        scorecard.render(None, inputs, interim="p2"),
    ):
        assert "SENTINEL TIE RULE" in md
        assert real["RD-B9"].reading not in md


def test_rd_b7_owner_cites_the_reading():
    """X0.2: RD-B7 names this module as an owner, and its ID is at the code that applies it."""
    assert "analysis/scorecard.py" in READINGS["RD-B7"].owners
    text = Path(scorecard.__file__).read_text(encoding="utf-8")
    assert "RD-B7" in text and "def tree_paths" in text
