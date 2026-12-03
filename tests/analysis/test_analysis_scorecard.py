"""The scorecard: the one place H1-H5, the gate and the secondaries become reported verdicts
(plan Task 20).

Spec: 05 §8.1 (the tree, ``--interim``), 04 §7.6-§7.8; digest B R3, R28, R29, C4, C9, G9, G14,
G16; digest A G-A16; digest D G-20; rulings §4 (the synthetic full grid), the parked Task-20
rulings (Δ_fix completeness, the Arm R floor count, anchor OK in the scoping row, assembly only)
and fix round 1 (RD-B10, the anchor drop rule, the P2/P3-only interim).

Every test reads ``fixtures.synthetic_grid.POSITIVE``, whose verdicts are known by construction
(that module's docstring derives each one). The grid is written once per module and never
changed; a test that breaks something works on a copy. Two lanes: ``small`` reads the grid once
and evaluates it at a small B (a fast end-to-end smoke, and the verdicts the tree tests edit);
the ``slow`` test runs ``main`` itself at the frozen B and checks the constructed numbers.
"""

import dataclasses
import itertools
import json
import re
import shutil
from pathlib import Path
from types import MappingProxyType

import pytest
import yaml
from fixtures import synthetic_grid as sg

from jepa_mu.analysis import benefit, confirm, frozen, robustness, scorecard, secondary, stats
from jepa_mu.analysis.frozen import READINGS
from jepa_mu.runner.resolve import dump_yaml
from jepa_mu.utils.hashing import canonical_json

SMALL_B = 200
ROWS = [r.outcome for r in scorecard.TREE_ROWS]
FULL_POSITIVE = "H1+H2 pass, H5 passes"
B1, B3 = "cifar100__b1", "cifar100__b3"


# --------------------------------------------------------------------------- fixtures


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


@pytest.fixture(scope="module")
def grid(tmp_path_factory) -> sg.GridPaths:
    """The synthetic grid, written once and never changed: every test works on a copy."""
    return sg.write(tmp_path_factory.mktemp("synthetic") / "root", design=sg.POSITIVE)


@pytest.fixture(scope="module")
def small(grid):
    """The grid's Inputs, and its Verdicts at ``SMALL_B`` replicates."""
    inputs = load(grid)
    return inputs, scorecard.evaluate(inputs, b=SMALL_B)


@pytest.fixture(scope="module")
def final(grid, tmp_path_factory):
    """One final ``main`` run on a copy of the grid, at the frozen B: its exit code, the Inputs
    and Verdicts it evaluated, and the root it wrote ``scorecard.md`` and the exports into.
    Garbage stands where the exports go: the run must neither read it nor keep it (B C9)."""
    paths = copy_grid(grid, tmp_path_factory.mktemp("final") / "root")
    for name in scorecard.EXPORTS:
        (paths.root / "results" / name).write_text("garbage\n", encoding="utf-8")
    seen = {}
    real = scorecard.evaluate

    def spy(inputs, **kw):
        assert kw == {}  # main uses each owner's frozen B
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


# --------------------------------------------------------------------------- end to end


def _assert_constructed(v) -> None:
    """The verdicts synthetic_grid builds (its docstring derives each), at any B used here."""
    assert (v.h1.verdict, v.h2.verdict, v.h3.verdict, v.h4.verdict, v.h5.verdict) == ("pass",) * 5
    assert v.h1.rho_dom["ts"] == pytest.approx(13 / 15, abs=1e-12)
    assert v.h1.rho_dom["audio"] == pytest.approx(19 / 35, abs=1e-12)
    assert v.h1.rho_dom["tab"] == pytest.approx(1.0, abs=1e-12)
    assert v.h2.scored == ("ts", "audio", "tab") and v.h2.n_resolvable == 24
    assert dict(v.h2.ba) == pytest.approx({"ts": 6 / 7, "audio": 7 / 8, "tab": 1.0})
    assert dict(v.h3.order_match) == {"ts": True, "audio": True, "tab": False}
    assert v.h3.share >= 0.6 and not v.h3.interaction_dominated
    assert set(v.h4.l1.values()) == {"holds"}
    assert dict(v.h4.l2) == {"ts": "holds", "audio": "indeterminate", "tab": "holds"}
    assert set(v.h4.localizing.values()) == {None}
    assert v.anchor is not None and v.anchor.ok and v.anchor_notes == ()
    assert v.h5.dropped["C4"] == ("audio",)
    # The closest control: C4, Δρ̂ = (13/15 + 1)/2 - |ρ_C4| over TS and tabular (pr:1608-1615).
    assert v.h5.delta_rho["C4"] == pytest.approx((13 / 15 + 1) / 2 - abs(_rho_c4()), abs=1e-12)
    assert scorecard.tree_paths(v) == [FULL_POSITIVE]


def _rho_c4() -> float:
    """The filed C4 against POSITIVE's d: TS and tabular blocks, audio dropped (constant)."""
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


def _assert_report(md: str) -> None:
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
    # The frozen-key header (B R28; RD-B2, RD-B9 and RD-B10 quoted from the registry).
    assert "SeedSequence([20261118, 900, analysis_id, *extra])" in md
    assert "B = 10,000" in md and "B = 2,000" in md
    assert "[219, 281]" in md and "[941, 1059]" in md
    for rid in ("RD-B2", "RD-B9", "RD-B10"):
        assert READINGS[rid].reading in md, rid
    assert "closest control C4: one-sided 90% bound" in md  # the decisive minimum bound
    # The context tables (B G9): the attentive delta with n_params, kNN d and knn_rho.
    assert "### Attentive delta per domain" in md
    for n in sg.N_PARAMS.values():
        assert str(n) in md
    assert "### kNN" in md and "knn200 d" in md
    assert scorecard.INTERIM_STAMP not in md


@pytest.mark.slow
def test_scorecard_synthetic_known_verdicts(final, small):
    """The constructed verdicts and tree row at the frozen B, through ``main``, which writes
    ``scorecard.md`` and the three exports."""
    rc, inputs, v, root = final
    assert rc == 0
    _assert_constructed(v)
    # H5 passes on its bounds: every one above 0, and none is MC-fragile at B = 10,000.
    assert all(b > 0 for b in v.h5.bound.values()) and not any(v.h5.mc_fragile.values())
    md = (root / "results" / "scorecard.md").read_text(encoding="utf-8")
    _assert_report(md)
    assert md == scorecard.render(v, inputs, interim=None)
    # B C9: main read past the garbage in the exports' place (no input is an export) and
    # replaced it with what any other read of the same inputs regenerates, byte for byte.
    assert not {p.name for p in inputs.sources} & set(scorecard.EXPORTS)
    out = root / "again"
    out.mkdir()
    regen = {p.name: p.read_bytes() for p in scorecard.exports(small[0], out)}
    assert regen == {n: (root / "results" / n).read_bytes() for n in scorecard.EXPORTS}


def test_scorecard_end_to_end_smoke(small, tmp_path):
    """Fast lane: the same grid through load, evaluate (B = 200), render and the exports."""
    inputs, v = small
    _assert_constructed(v)
    _assert_report(scorecard.render(v, inputs, interim=None))
    # The context the fixture planted.
    by_id = {c.cell_id: c for c in inputs.cells}
    assert by_id["forda__b2"].benefit.flagged_k == 1
    assert inputs.delta_fix_status["helena__b1"] == scorecard.DELTA_FIX_DIVERGED
    assert by_id["helena__b1"].benefit.delta_fix is None
    assert {s for c, s in inputs.delta_fix_status.items() if c != "helena__b1"} == {"ok"}
    assert set(inputs.arm_r_n.values()) == {3}
    paths = scorecard.exports(inputs, tmp_path)
    assert [p.name for p in paths] == list(scorecard.EXPORTS)
    pred = {r["cell_id"]: r for r in sg.read_csv(tmp_path / "predictors.csv")}
    assert len(pred) == 26
    assert float(pred["forda__b2"]["early_rank_slope"]) == secondary.seed_mean(
        inputs.slopes["forda__b2"], "forda__b2"
    )
    assert pred["forda__b2"]["unstable_count"] == sg.PRED["forda__b2"]["unstable_count"]


# --------------------------------------------------------------------------- the tree (RD-B10)


def _with(v, **parts):
    """``v`` with fields replaced: ``h1=``/``h2=``/``h5=`` a verdict string, ``l1=``/``loc=``
    per-domain overrides of H4, ``inter=`` H3's interaction flag, ``anchor=`` an AnchorResult."""
    out = v
    for name in ("h1", "h2", "h5"):
        if name in parts:
            out = dataclasses.replace(
                out, **{name: dataclasses.replace(getattr(v, name), verdict=parts[name])}
            )
    if "l1" in parts or "loc" in parts:
        h4 = dataclasses.replace(
            v.h4,
            l1={**v.h4.l1, **parts.get("l1", {})},
            localizing={**v.h4.localizing, **parts.get("loc", {})},
        )
        out = dataclasses.replace(out, h4=h4)
    if "inter" in parts:
        h3 = dataclasses.replace(v.h3, interaction_dominated=parts["inter"])
        out = dataclasses.replace(out, h3=h3)
    if "anchor" in parts:
        out = dataclasses.replace(out, anchor=parts["anchor"])
    return out


def test_rd_b10_tree_rows(small):
    """RD-B10: each 05:1320-1327 row reads its owners' verdict fields; RD-B7: every row that
    holds, in the table's order."""
    v = small[1]
    paths = scorecard.tree_paths
    assert len(ROWS) == 6 and paths(v) == [ROWS[2]]
    # Row 1: a scoping-null domain AND anchor OK (05:1321); not without anchor OK.
    scoping = {"l1": {"tab": "fails"}, "loc": {"tab": "scoping_null"}}
    assert paths(_with(v, **scoping)) == [ROWS[0], ROWS[2]]
    not_ok = dataclasses.replace(v.anchor, ok=False)
    assert paths(_with(v, **scoping, anchor=not_ok)) == [ROWS[2]]
    assert paths(_with(v, **scoping, anchor=None)) == [ROWS[2]]
    # An indeterminate L1 is no failure: no row 1 (kills `any(l != "holds")` on L1).
    assert paths(_with(v, l1={"ts": "indeterminate"})) == [ROWS[2]]
    # Row 2: some domain's localizing call is the mechanism null.
    assert paths(_with(v, loc={"audio": "mechanism_null"})) == [ROWS[1], ROWS[2]]
    # Rows 3 and 4 split H1+H2-pass on H5: falsified and not supported both reach row 4.
    assert paths(_with(v, h5="falsified")) == [ROWS[3]]
    assert paths(_with(v, h5="not_supported")) == [ROWS[3]]
    # Row 5 iff not both H1 and H2 pass (pr:1944); H1 alone failing is enough (kills h12 = H2).
    for h1 in ("falsified", "not_supported"):
        assert paths(_with(v, h1=h1)) == [ROWS[4]], h1
    for h2 in ("falsified", "underpowered"):
        assert paths(_with(v, h2=h2)) == [ROWS[4]], h2
    # Row 4 needs H1 too: H1 failing with H5 not passing is mixed, not a demotion.
    assert paths(_with(v, h1="falsified", h5="falsified")) == [ROWS[4]]
    # Row 6: H3's own interaction flag, not its verdict (an ordering falsification is not it).
    assert paths(_with(v, inter=True)) == [ROWS[2], ROWS[5]]
    order_only = dataclasses.replace(v, h3=dataclasses.replace(v.h3, verdict="falsified"))
    assert paths(order_only) == [ROWS[2]]
    # Rows overlap: all that hold, in the table's order.
    every = _with(
        v,
        l1={"tab": "fails"},
        loc={"tab": "scoping_null", "ts": "mechanism_null"},
        h2="underpowered",
        inter=True,
    )
    assert paths(every) == [ROWS[0], ROWS[1], ROWS[4], ROWS[5]]


def test_rd_b10_row4_names_the_deciding_controls(small):
    """Under row 4 the scorecard names the control(s) that decided H5's non-pass."""
    inputs, v = small
    h5 = v.h5
    falsified = dataclasses.replace(
        h5, bound=MappingProxyType({**h5.bound, "C5": -0.01}), verdict="falsified"
    )
    assert robustness.deciding_controls(falsified) == ("C5",)
    md = scorecard.render(dataclasses.replace(v, h5=falsified), inputs, interim=None)
    assert scorecard.row4_outcome(falsified) in md and "H5 is falsified, decided by C5 (" in md
    weak = dataclasses.replace(
        h5, delta_rho=MappingProxyType({**h5.delta_rho, "C4": 0.05}), verdict="not_supported"
    )
    assert robustness.deciding_controls(weak) == ("C4",)
    md = scorecard.render(dataclasses.replace(v, h5=weak), inputs, interim=None)
    assert "H5 is not supported, decided by C4 (Δρ̂ 0.0500" in md
    assert robustness.deciding_controls(h5) == ()


def _h5(h5, verdict, *, bound=None, delta=None):
    """``h5`` with some controls' bounds or Δρ̂ replaced, and the verdict they imply."""
    return dataclasses.replace(
        h5,
        bound=MappingProxyType({**h5.bound, **(bound or {})}),
        delta_rho=MappingProxyType({**h5.delta_rho, **(delta or {})}),
        verdict=verdict,
    )


C6_TIES = "1-epoch diagnostic ties μ"  # 05:1325's parenthetical


def test_row4_label_names_what_decided_h5(small):
    """Task X102, B3. Row 4 still holds for any H5 that does not pass (RD-B10's condition,
    unchanged), but its printed label is true of the H5 at hand: it names the control(s) that
    decided the non-pass, and says "1-epoch diagnostic ties μ" only when C6 is among the
    controls that tie or beat μ (bound <= 0). A margin shortfall is no tie."""
    inputs, v = small
    h5 = v.h5
    assert all(b > 0 for b in h5.bound.values())  # the constructed pass: no tie anywhere
    nan = float("nan")
    cases = [
        # C6 alone ties or beats μ: 05's own label, word for word.
        (
            _h5(h5, "falsified", bound={"C6": -0.02}),
            "H1+H2 pass, H5 fails (1-epoch diagnostic ties μ)",
        ),
        # C1-C5 only: named, and no claim about the 1-epoch diagnostic.
        (_h5(h5, "falsified", bound={"C1": -0.01}), "H1+H2 pass, H5 fails (C1 ties or beats μ)"),
        (
            _h5(h5, "falsified", bound={"C3": 0.0, "C1": -0.01}),
            "H1+H2 pass, H5 fails (C1, C3 tie or beat μ)",
        ),
        # C6 with another control.
        (
            _h5(h5, "falsified", bound={"C6": -0.02, "C2": -0.03}),
            "H1+H2 pass, H5 fails (1-epoch diagnostic ties μ; C2 also ties or beats μ)",
        ),
        # A margin shortfall without a tie, on C6 and on C4: not supported, no "ties".
        (
            _h5(h5, "not_supported", delta={"C6": 0.05}),
            (
                "H1+H2 pass, H5 not supported (no control ties μ; Δρ̂ below the 0.10 margin "
                "against C6)"
            ),
        ),
        (
            _h5(h5, "not_supported", delta={"C4": 0.05}),
            (
                "H1+H2 pass, H5 not supported (no control ties μ; Δρ̂ below the 0.10 margin "
                "against C4)"
            ),
        ),
        # An undefined comparison: named as such, and no "no control ties μ" claim for it.
        (
            _h5(h5, "not_supported", bound={"C5": nan}, delta={"C6": 0.05}),
            (
                "H1+H2 pass, H5 not supported (Δρ̂ below the 0.10 margin against C6; "
                "comparison undefined for C5)"
            ),
        ),
    ]
    for new, label in cases:
        nv = dataclasses.replace(v, h5=new)
        assert scorecard.tree_paths(nv) == [ROWS[3]], label  # RD-B10: the row still holds
        md = scorecard.render(nv, inputs, interim=None)
        assert (C6_TIES in md) == ("C6" in robustness.deciding_controls(new) and "fails" in label)
        assert f"| {label} | {scorecard.TREE_ROWS[3].framing} |" in md, label
    for new, label in cases:
        assert scorecard.row4_outcome(new) == label
    with pytest.raises(ValueError, match="pass"):
        scorecard.row4_outcome(h5)  # row 4 never holds on a pass


def test_rd_b10_anchor_selection(small):
    """R-T20c / RD-B10: an anchor with no rows is read as dropped only for b3 (ladder item 1,
    05:1330); a final scorecard without b1 rows is refused, whatever b3 does; an anchor with rows
    but without its 3 slopes leaves anchor OK not evaluable, row 1 then cannot hold, and the
    scorecard says why."""
    inputs, v = small

    def without(*cells, slopes_only=False):
        runs = (
            inputs.runs
            if slopes_only
            else {k: r for k, r in inputs.runs.items() if r.cell_id not in cells}
        )
        slopes = {c: s for c, s in inputs.slopes.items() if c not in cells}
        return dataclasses.replace(
            inputs, runs=MappingProxyType(runs), slopes=MappingProxyType(slopes)
        )

    anchor, notes = scorecard.anchor_selection(inputs)
    assert anchor == v.anchor and notes == ()
    # b3 dropped: anchor OK over b1 alone, and the note.
    anchor, notes = scorecard.anchor_selection(without(B3))
    assert set(anchor.ci) == {B1} and anchor.ok
    assert notes == ("b3 anchor: no rows (read as dropped by ladder item 1; 05:1330)",)
    # b1 without rows is refused, with b3 or without it: no ladder item drops b1.
    for cells in ((B1,), (B1, B3)):
        with pytest.raises(ValueError, match=rf"{B1}: no rows; no ladder item drops the b1"):
            scorecard.anchor_selection(without(*cells))
    # Rows but no 3 slopes: not evaluable, and why.
    anchor, notes = scorecard.anchor_selection(without(B3, slopes_only=True))
    assert anchor is None and len(notes) == 1 and notes[0].startswith(f"{B3}: rows, but not")
    # In the report: a scoping null with anchor OK not evaluable gets no row 1, and a reason.
    nv = dataclasses.replace(
        _with(v, l1={"tab": "fails"}, loc={"tab": "scoping_null"}, anchor=None),
        anchor_notes=notes,
    )
    assert scorecard.tree_paths(nv) == [ROWS[2]]
    md = scorecard.render(nv, inputs, interim=None)
    assert "L1 fails in tab, but anchor OK is not evaluable" in md
    assert f"{B3}: rows, but not the 3 Arm P early-rank slopes" in md
    dropped = dataclasses.replace(v, anchor_notes=(scorecard.ANCHOR_B3_DROPPED,))
    assert scorecard.ANCHOR_B3_DROPPED in scorecard.render(dropped, inputs, interim=None)


# --------------------------------------------------------------------------- interim


def test_interim_is_p2_p3_only(grid, tmp_path, capsys):
    """R-T20d: 05:1162 schedules the interim peeks at P2 and P3 only."""
    assert scorecard.INTERIM_PHASES == ("p2", "p3")
    paths = copy_grid(grid, tmp_path / "root")
    for phase in ("p1", "p4", "p5", "p6", "p7"):
        with pytest.raises(SystemExit) as e:
            scorecard.main(["--interim", phase, "--root", str(paths.root)])
        assert e.value.code == 2, phase
        assert "invalid choice" in capsys.readouterr().err
    assert not (paths.root / "results" / "interim").exists()


def test_interim_refuses_scorecard_md(grid, tmp_path, capsys):
    paths = copy_grid(grid, tmp_path / "root")
    for out in (paths.root / "results" / "scorecard.md", tmp_path / "elsewhere" / "scorecard.md"):
        rc = scorecard.main(["--interim", "p2", "--root", str(paths.root), "--out", str(out)])
        assert rc == 2
        assert "scorecard.md" in capsys.readouterr().err
        assert not out.exists()
    assert not (paths.root / "results" / "interim").exists()


def test_out_must_be_a_new_md(grid, small, tmp_path, capsys):
    """``--out`` is a ``.md`` file that is neither an input nor an export."""
    paths = copy_grid(grid, tmp_path / "root")
    results = paths.root / "results"
    before = (results / "results.csv").read_bytes()
    for out in (results / "results.csv", results / "benefit.csv", tmp_path / "report.txt"):
        rc = scorecard.main(["--interim", "p2", "--root", str(paths.root), "--out", str(out)])
        assert rc == 2 and "is not a .md file" in capsys.readouterr().err
    assert (results / "results.csv").read_bytes() == before
    inputs = small[0]
    planted = dataclasses.replace(inputs, sources=(*inputs.sources, tmp_path / "input.md"))
    why = scorecard._refuse_out(tmp_path / "input.md", planted, results)
    assert why is not None and "an input or an export" in why
    assert scorecard._refuse_out(tmp_path / "peek.md", inputs, results) is None


def test_interim_no_verdicts_stamped(grid, tmp_path, monkeypatch):
    """G14: the P3 interim (P2's TS and P3's AudioMNIST done; SpeechCommands, P4, and tabular,
    P5, not run) prints the benefit and sign tables and ρ_dom of the complete domains, stamped,
    and evaluates no verdict."""
    paths = copy_grid(grid, tmp_path / "root")
    drop_rows(paths, lambda r: r["domain"] != "tab" and r["dataset"] != "sc35")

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
        (scorecard, "anchor_selection"),
    ):
        monkeypatch.setattr(mod, name, boom)
    assert scorecard.main(["--interim", "p3", "--root", str(paths.root)]) == 0
    (out,) = (paths.root / "results" / "interim").iterdir()
    assert out.name.startswith("p3-") and out.suffix == ".md"
    md = out.read_text(encoding="utf-8")
    assert md.startswith(f"# {scorecard.INTERIM_STAMP}")
    assert md.count(scorecard.INTERIM_STAMP) >= 2  # top and bottom: every output stamped
    assert "## Per-cell benefit" in md and "## Signs and resolvability" in md
    assert "| elecdev__b1 | ts |" in md and "| audiomnist__b3 | audio |" in md
    assert "| sc35__b3 | audio |" not in md  # not complete: listed as pending, not tabled
    assert "| ts | 9 of 9 | 0.8667 |" in md
    assert "| audio | 3 of 6 | pending |" in md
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
            ("unstable_count", B3, "1"),  # an anchor's copy is checked too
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


def test_mediator_slope_matches_rank_slope_e1(grid, small, tmp_path):
    """B R3 / A G-A16: the slopes come from ``mediators.jsonl`` through ``trajectory_summary``,
    and its ``one_epoch_slope`` must equal the rows' ``rank_slope_e1``; an Arm P run with rows
    and no ``mediators.jsonl`` is refused."""
    inputs = small[0]
    for cell in sg.GRID:
        assert inputs.slopes[cell] == pytest.approx(
            [sg.POSITIVE.slope[cell] + 0.01 * (s - 1) for s in range(3)], abs=1e-9
        )
        assert inputs.c6[cell] == pytest.approx(
            [sg.POSITIVE.c6[cell] + 0.005 * (s - 1) for s in range(3)], abs=1e-9
        )
    for anchor in (B1, B3):
        assert min(inputs.slopes[anchor]) > 0
    # One snapshot inside epochs 0-1 moved (epoch 0.25: off the window's centre, which OLS
    # ignores): the recomputed one-epoch slope no longer matches the rows' rank_slope_e1.
    paths = copy_grid(grid, tmp_path / "root")
    run = "p4-sc35-b2-jepa-s1"
    med = paths.runs_root / run / "mediators.jsonl"
    snaps = sg.snapshot_lines(med)
    assert snaps[1]["epoch_frac"] == 0.25
    snaps[1]["rankme_c"] += 0.5
    med.write_text("".join(sg.canonical_json(s) for s in snaps), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"{run}.*rank_slope_e1"):
        load(paths)
    med.unlink()
    with pytest.raises(ValueError, match=rf"{run}: rows in results.csv but no .*mediators.jsonl"):
        load(paths)


def test_exports_regenerated_not_read(small, tmp_path):
    """B C9: grid.csv, benefit.csv and predictors.csv are derived exports, regenerated from the
    inputs on every run and never read back. (The slow test runs ``main`` over garbage in their
    place: it is never read, and is replaced by these same bytes.)"""
    inputs = small[0]
    assert not {p.name for p in inputs.sources} & set(scorecard.EXPORTS)
    first = {p.name: p.read_bytes() for p in scorecard.exports(inputs, tmp_path)}
    assert list(first) == list(scorecard.EXPORTS)
    for name in scorecard.EXPORTS:  # deleted, then regenerated: byte for byte the same
        (tmp_path / name).unlink()
    again = {p.name: p.read_bytes() for p in scorecard.exports(inputs, tmp_path)}
    assert again == first
    # benefit.csv files both bootstrap variances (RD-B5) and the two scorecard columns.
    head = first["benefit.csv"].split(b"\n", 1)[0].decode().split(",")
    assert {"var_d_boot", "var_delta_boot", "delta_fix_status", "arm_r_n"} <= set(head)


# --------------------------------------------------------------------------- disclosures (X102)

CAP, EITHER = "budget_censored_cap", "budget_censored_cap_or_ceiling"


def _set_s_stops(paths: sg.GridPaths, stops: dict[str, tuple[str, ...]]) -> None:
    """Rewrite ``stopped_by`` on every row of each listed cell's Arm S runs, seed by seed."""
    rows = sg.read_csv(paths.results_csv)
    for r in rows:
        if r["arm"] == "sup" and r["cell_id"] in stops:
            r["stopped_by"] = stops[r["cell_id"]][int(r["train_seed"])]
    sg.write_csv(paths.results_csv, rows)


def test_budget_censored_flag_is_exported_under_both_readings(grid, small, tmp_path):
    """Task X102, A1. pr:2031-2032 and 02:483-486: a cell where every Arm S seed stopped at the
    compute cap is flagged as budget-censored in the analysis export. The text does not settle
    whether ``hard_ceiling`` counts as "the cap", so both readings are exported, in benefit.csv,
    and printed. A disclosure only: the verdicts are those of the unedited grid."""
    cap5, ceil5 = ("compute_cap",) * 5, ("hard_ceiling",) * 5
    stops = {
        "forda__b1": cap5,  # every S seed at the cap: flagged under both readings
        "forda__b3": ceil5,  # every S seed at the ceiling: only the inclusive reading
        "elecdev__b1": ("compute_cap",) * 3 + ("hard_ceiling",) * 2,  # a mix: inclusive only
        "elecdev__b2": ("compute_cap",) * 4 + ("plateau",),  # one plateaued: neither
    }
    want = {
        "forda__b1": (True, True),
        "forda__b3": (False, True),
        "elecdev__b1": (False, True),
        "elecdev__b2": (False, False),
    }
    paths = copy_grid(grid, tmp_path / "root")
    _set_s_stops(paths, stops)
    inputs = load(paths)
    out = tmp_path / "exports"
    out.mkdir()
    scorecard.exports(inputs, out)
    ben = {r["cell_id"]: r for r in sg.read_csv(out / "benefit.csv")}
    assert len(ben) == 24
    for cell, row in ben.items():
        cap, either = want.get(cell, (False, False))  # every other cell plateaued
        assert (row[CAP], row[EITHER]) == (str(cap), str(either)), cell
    # Printed too, with the readings named, as a disclosure.
    md = scorecard.render(small[1], inputs, interim=None)
    assert "## Arm S stops and budget censoring (disclosure; enters no verdict)" in md
    assert "| forda__b1 | ts | compute_cap 5 | yes | yes |" in md
    assert "| forda__b3 | ts | hard_ceiling 5 | no | yes |" in md
    assert "| elecdev__b1 | ts | compute_cap 3, hard_ceiling 2 | no | yes |" in md
    assert "| elecdev__b2 | ts | plateau 1, compute_cap 4 | no | no |" in md
    assert "| pendigits__b1 | ts | plateau 5 | no | no |" in md
    # No S run at all: neither reading is defined.
    assert scorecard.budget_censored({}) == {CAP: None, EITHER: None}
    # Never a verdict: the edited grid evaluates exactly as the unedited one.
    assert repr(scorecard.evaluate(inputs, b=20)) == repr(scorecard.evaluate(small[0], b=20))


def test_budget_censored_flag_needs_every_planned_s_seed(grid, small, tmp_path):
    """Task X102 fix round 1, I1. pr:2031 quantifies over every S seed, and the frozen design
    plans five (``g3_cost.S_SEEDS``). So the flag is True only when all five planned seeds have
    a stop and each counts as the cap; False as soon as one present seed stopped otherwise,
    whatever the missing seeds did; and undetermined (None: exported empty, printed "—"), never
    True and never a silent False, while seeds are missing and every present one counts."""
    planned = scorecard._ARM_SEEDS["sup"]
    assert planned == (0, 1, 2, 3, 4)
    bc = scorecard.budget_censored
    at_cap = dict.fromkeys(planned, "compute_cap")
    assert bc(at_cap) == {CAP: True, EITHER: True}  # all five at the cap
    for present in ((0, 1, 2), (0,), (1, 2, 3, 4)):  # missing seeds, the rest at the cap
        assert bc({s: "compute_cap" for s in present}) == {CAP: None, EITHER: None}, present
    stops = {0: "compute_cap", 1: "compute_cap", 2: "compute_cap", 3: "plateau"}
    assert bc(stops) == {CAP: False, EITHER: False}  # seed 4 missing, seed 3 plateaued
    # Each reading decides on its own: a ceiling stop is "otherwise" for the cap reading only.
    assert bc({0: "hard_ceiling", 1: "compute_cap"}) == {CAP: False, EITHER: None}
    assert bc({**at_cap, 4: "hard_ceiling"}) == {CAP: False, EITHER: True}

    # End to end: forda__b1 has all five at the cap; forda__b2 seeds 0-2 at the cap and 3-4
    # never ran; elecdev__b3 seeds 0-2 at the cap, seed 3 plateaued and seed 4 never ran.
    paths = copy_grid(grid, tmp_path / "root")
    cap5 = ("compute_cap",) * 5
    _set_s_stops(
        paths,
        {
            "forda__b1": cap5,
            "forda__b2": cap5,
            "elecdev__b3": ("compute_cap",) * 3 + ("plateau",) * 2,
        },
    )
    gone = {("forda__b2", "3"), ("forda__b2", "4"), ("elecdev__b3", "4")}
    drop_rows(paths, lambda r: not (r["arm"] == "sup" and (r["cell_id"], r["train_seed"]) in gone))
    inputs = load(paths)
    out = tmp_path / "exports"
    out.mkdir()
    scorecard.exports(inputs, out)
    ben = {r["cell_id"]: r for r in sg.read_csv(out / "benefit.csv")}
    assert (ben["forda__b1"][CAP], ben["forda__b1"][EITHER]) == ("True", "True")
    assert (ben["forda__b2"][CAP], ben["forda__b2"][EITHER]) == ("", "")
    assert (ben["elecdev__b3"][CAP], ben["elecdev__b3"][EITHER]) == ("False", "False")
    md = scorecard.render(small[1], inputs, interim=None)
    assert "| forda__b1 | ts | compute_cap 5 | yes | yes |" in md
    assert "| forda__b2 | ts | compute_cap 3, no rows 2 | — | — |" in md
    assert "| elecdev__b3 | ts | plateau 1, compute_cap 3, no rows 1 | no | no |" in md
    assert "Undetermined (an Arm S seed has no rows): `budget_censored_cap` forda__b2;" in md


# --------------------------------------------------------------------------- parked rulings


def test_rd_c2_delta_fix_status_and_arm_r_count(grid, small, tmp_path, monkeypatch):
    """Parked rulings 1 and 2. Δ_fix's None says why (diverged, or no continuation by ladder
    item 3), after the expected rows are checked complete; the Arm R floor carries its count,
    and a floor over fewer than 3 runs is marked. A run missing expected rows refuses the
    exports and the final scorecard."""
    v = small[1]
    paths = copy_grid(grid, tmp_path / "root")
    # Ladder item 3 on jannis__b2: amendment 2 drops seed 0's continuation, so no hfix rows.
    run = "p5-jannis-b2-jepa-s0"
    cfg = paths.runs_root / run / "config.yaml"
    text = cfg.read_text(encoding="utf-8")
    assert "hfix: true" in text and "amendment: 1" in text
    cfg.write_text(
        text.replace("hfix: true", "hfix: false").replace("amendment: 1", "amendment: 2")
    )
    partial = "p2-elecdev-b3-jepa-s0"
    drop_rows(
        paths,
        lambda r: (
            not (r["run_id"] == run and r["checkpoint"] == "hfix")
            and r["run_id"] != "p2-forda-b1-rand-s2"  # one Arm R run of forda__b1 never ran
            and not (  # and one expected row of a seed-0 continuation is missing
                r["run_id"] == partial and r["checkpoint"] == "hfix" and r["endpoint"] == "knn20"
            )
        ),
    )
    inputs = load(paths)
    assert inputs.runs[partial].missing == 1 and inputs.runs[run].missing == 0
    assert inputs.delta_fix_status["jannis__b2"] == scorecard.DELTA_FIX_NO_CONTINUATION
    assert inputs.delta_fix_status["helena__b1"] == scorecard.DELTA_FIX_DIVERGED
    assert inputs.arm_r_n["forda__b1"] == 2 and inputs.arm_r_n["forda__b2"] == 3
    # The partial run refuses the exports and the final scorecard (parked ruling 1).
    with pytest.raises(ValueError, match=rf"{partial} \(1 missing\)"):
        scorecard.exports(inputs, tmp_path)
    monkeypatch.setattr(scorecard, "load_inputs", lambda **kw: inputs)
    with pytest.raises(ValueError, match=partial):
        scorecard.main(["--root", str(paths.root)])
    assert not (paths.root / "results" / "scorecard.md").exists()
    # Once complete, Δ_fix's None is exported with its reason, the floor with its count.
    state = dataclasses.replace(inputs.runs[partial], missing=0)
    done = dataclasses.replace(inputs, runs=MappingProxyType({**inputs.runs, partial: state}))
    out = tmp_path / "exports"
    out.mkdir()
    scorecard.exports(done, out)
    rows = {r["cell_id"]: r for r in sg.read_csv(out / "benefit.csv")}
    assert rows["jannis__b2"]["delta_fix"] == "" and rows["helena__b1"]["delta_fix"] == ""
    assert rows["jannis__b2"]["delta_fix_status"] == scorecard.DELTA_FIX_NO_CONTINUATION
    assert rows["helena__b1"]["delta_fix_status"] == scorecard.DELTA_FIX_DIVERGED
    assert rows["forda__b1"]["arm_r_n"] == "2" and rows["forda__b2"]["arm_r_n"] == "3"
    assert "over 2 runs (< 3)" in scorecard.render(v, done, interim=None)


def test_rd_c6_attentive_n_params_follows_the_bit(grid, tmp_path):
    """RD-C6 with G-A15: a run's attentive n_params is read from its eval/primary.json exactly
    when it has attentive rows, and a sidecar without the block is then refused at load. Ladder
    item 2 re-emits a P seed-0 final with eval.attentive false: it fits no attentive probe, so it
    has no attentive rows, its sidecar no block, and it is complete. Attentive rows on such a run
    are refused, never read."""
    paths = copy_grid(grid, tmp_path / "root")
    run, cell = "p2-forda-b1-jepa-s0", "forda__b1"
    side = paths.runs_root / run / "eval" / "primary.json"
    side.write_text("{}", encoding="utf-8")  # the bit is true: the block must be there
    with pytest.raises(ValueError, match=rf"{run}: attentive rows .*no attentive n_params"):
        load(paths)
    cfg = paths.runs_root / run / "config.yaml"
    doc = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    doc["eval"], doc["run"]["amendment"] = {"attentive": False}, 2
    cfg.write_text(dump_yaml(doc), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"{run}: attentive rows .*eval\.attentive is false"):
        load(paths)
    drop_rows(paths, lambda r: not (r["run_id"] == run and r["endpoint"] == "attentive"))
    inputs = load(paths)
    assert inputs.runs[run].missing == 0 and inputs.runs[run].attentive is False
    assert run not in inputs.sidecars and cell in inputs.complete
    assert benefit.cell_attentive_delta(inputs.results, cell) is None
    dom = next(c.domain for c in inputs.cells if c.cell_id == cell)
    att = benefit.attentive_delta(inputs.results, inputs.sidecars)
    assert cell not in att[dom].n_params and att[dom].n_cells == len(att[dom].n_params)


@pytest.mark.parametrize("rid", ["RD-B9", "RD-B10"])
def test_readings_disclosed_from_the_registry(small, monkeypatch, rid):
    """X10/RD-B9 (header) and RD-B10 (tree): quoted from the readings registry, never a copy."""
    inputs, v = small
    real = frozen.READINGS
    fake = {**real, rid: dataclasses.replace(real[rid], reading="SENTINEL READING")}
    monkeypatch.setattr(frozen, "READINGS", fake)
    reports = [scorecard.render(v, inputs, interim=None)]
    if rid == "RD-B9":  # the interim has the header, but no tree
        reports.append(scorecard.render(None, inputs, interim="p2"))
    for md in reports:
        assert "SENTINEL READING" in md
        assert real[rid].reading not in md


def test_h2_one_sided_exclusion_is_worded_untestable_after_g3(small):
    """Audit #24: pr:1234 words a one-sided exclusion "untestable after G3". The edge rule keeps
    its own reason (it is outcome-based, so "after G3" would be wrong for it)."""
    inputs, v = small
    h2 = v.h2
    one_sided = dataclasses.replace(
        h2,
        scored=tuple(d for d in h2.scored if d != "tab"),
        excluded=MappingProxyType({"tab": "one_sided"}),
    )
    md = scorecard.render(dataclasses.replace(v, h2=one_sided), inputs, interim=None)
    assert "untestable after G3" in md and "excluded (one_sided)" not in md
    edge = dataclasses.replace(one_sided, excluded=MappingProxyType({"tab": "edge"}))
    md = scorecard.render(dataclasses.replace(v, h2=edge), inputs, interim=None)
    assert "excluded (edge)" in md and "untestable after G3" not in md


DISCLOSED_RULES = (
    ("#29", "secondary._backbone_order", "1e-9", "RD-B9"),
    ("#33", "secondary.h3", "pooled SD", "bootstrap replicate"),
    ("#56", "snapshots.trajectory_summary", "RankMe", "not finite"),
    ("N4", "realized_unstable_count_k2_t2", "never promoted", "kappa = 2"),
)


def test_header_discloses_the_as_implemented_rules(small):
    """X103: the scorecard header states #29, #33, #56 and N4 with their code anchors, in the
    final report and in the interim peek (both print the header). Disclosure only."""
    inputs, v = small
    reports = [
        scorecard.render(v, inputs, interim=None),
        scorecard.render(None, inputs, interim="p2"),
    ]
    for md in reports:
        head = md.split("## Frozen analysis keys", 1)[1].split("\n## ", 1)[0]
        assert "As-implemented rules (disclosure only; no verdict changes)" in head
        for tag, anchor, *phrases in DISCLOSED_RULES:
            assert tag in head and anchor in head, tag
            assert all(p in head for p in phrases), tag


def test_tree_readings_cite_their_owner():
    """X0.2: RD-B7 and RD-B10 name this module as an owner, and their IDs are at its code."""
    text = Path(scorecard.__file__).read_text(encoding="utf-8")
    for rid in ("RD-B7", "RD-B10"):
        assert "analysis/scorecard.py" in READINGS[rid].owners, rid
        assert rid in text, rid
    assert "def tree_paths" in text


REALIZED = (
    "realized_unstable_count",
    "realized_unstable_count_k2_t5",
    "realized_unstable_count_k1_t2",
)


def _rewrite_snapshots(path: Path, snaps: list[dict]) -> None:
    path.write_text("".join(sg.canonical_json(s) for s in snaps), encoding="utf-8")


def test_realized_unstable_count_reported_never_promoted(grid, small, tmp_path):
    """Task X102, A2. Prereg §10.5 (pr:1835-1839): the per-cell realized unstable-mode count
    (κ = 1 at the end of epoch 5, the mean over the 3 Arm P seeds, A48) and the pre-listed
    secondaries κ = 2 and t = epoch 2 "are reported and never promoted". All three come from
    ``mediators.jsonl`` through ``trajectory_summary`` (the eval stage writes the primary's
    ``results.csv`` column from the same call); they are exported in predictors.csv and printed,
    and no verdict reads them.

    The fixture's centred spectra are (4 + 0.1k, 2, 1, 0.5) at step k (4 steps per epoch): at
    epochs 5 and 2 only the top value exceeds its step-0 value (count 1), and never twice it
    (count 0)."""
    inputs, v = small
    plain = tmp_path / "plain"
    plain.mkdir()
    scorecard.exports(inputs, plain)
    pred = {r["cell_id"]: r for r in sg.read_csv(plain / "predictors.csv")}
    for cell in (*sg.GRID, B1, B3):
        assert [pred[cell][k] for k in REALIZED] == ["1.0", "0.0", "1.0"], cell

    # sc35__b2: seed 1's epoch-5 spectrum grows (count 2 at κ = 1, 1 at κ = 2); seed 2 loses its
    # epoch-2 snapshot, so its t = 2 count, and the cell's mean, are undefined. RankMe is
    # untouched and epoch 2 lies outside the one-epoch window, so rank_slope_e1 still matches.
    paths = copy_grid(grid, tmp_path / "root")
    runs = {k: paths.runs_root / f"p4-sc35-b2-jepa-s{k}" / "mediators.jsonl" for k in (1, 2)}
    snaps = sg.snapshot_lines(runs[1])
    assert snaps[20]["step"] == 20
    snaps[20]["sv_c"] = [9.0, 2.5, 1.0, 0.5]
    _rewrite_snapshots(runs[1], snaps)
    snaps = sg.snapshot_lines(runs[2])
    assert snaps[8]["step"] == 8
    _rewrite_snapshots(runs[2], snaps[:8] + snaps[9:])
    rows = sg.read_csv(paths.results_csv)
    for r in rows:  # the primary count's results.csv column, as the eval stage would write it
        if r["run_id"] == "p4-sc35-b2-jepa-s1":
            r["realized_unstable_count"] = "2"
    sg.write_csv(paths.results_csv, rows)
    edited = load(paths)
    out = tmp_path / "edited"
    out.mkdir()
    scorecard.exports(edited, out)
    row = {r["cell_id"]: r for r in sg.read_csv(out / "predictors.csv")}["sc35__b2"]
    assert float(row["realized_unstable_count"]) == pytest.approx(4 / 3, abs=1e-15)
    assert float(row["realized_unstable_count_k2_t5"]) == pytest.approx(1 / 3, abs=1e-15)
    assert row["realized_unstable_count_k1_t2"] == ""
    md = scorecard.render(v, edited, interim=None)
    assert "## Realized unstable-mode count (pre-listed secondary; reported, never promoted)" in md
    mu = sg.PRED["sc35__b2"]["unstable_count"]
    assert f"| sc35__b2 | audio | {mu} | 1.3333 | 0.3333 | — |" in md
    assert f"| elecdev__b1 | ts | {sg.PRED['elecdev__b1']['unstable_count']} | 1.0000 |" in md

    # Never promoted: the verdicts never read the counts (an Inputs without them evaluates).
    assert scorecard.evaluate(dataclasses.replace(inputs, realized=None), b=20).h1.verdict

    # One record (fix round 1, M2): a results.csv count that disagrees with the count
    # recomputed from mediators.jsonl (a stale eval stage, a hand-repaired row) is refused, as a
    # disagreeing rank_slope_e1 is, so predictors.csv and results.csv cannot quote two counts.
    for r in rows:
        if r["run_id"] == "p4-sc35-b2-jepa-s1":
            r["realized_unstable_count"] = "1"  # the count before the spectrum grew
    sg.write_csv(paths.results_csv, rows)
    with pytest.raises(ValueError, match=r"p4-sc35-b2-jepa-s1: realized_unstable_count '1'"):
        load(paths)


# --------------------------------------------------------------------------- the ◆ fields (D11)
# results/diamond_fields.json: the results template's §1.2 fields, exported and nothing else. The
# tests build each field's answer by hand on edited Verdicts or Inputs, boundary values included.

NAN = float("nan")
DOMS = ("ts", "audio", "tab")


def _fields(v, inputs):
    return scorecard.diamond_fields(v, inputs)


def _edit_cells(inputs, change):
    """``inputs`` with ``change(cell)`` -> (benefit overrides, row overrides) applied per cell."""
    cells = []
    for c in inputs.cells:
        b_over, r_over = change(c)
        cells.append(
            dataclasses.replace(
                c, benefit=dataclasses.replace(c.benefit, **b_over), row={**c.row, **r_over}
            )
        )
    return dataclasses.replace(inputs, cells=tuple(cells))


def test_diamond_h1_counts_and_low_domains(small):
    """◆h1.n_high: rho_dom >= 0.5 through at_least (exactly 0.5 counts, undefined does not);
    ◆h1.n_low and ◆h1.low_domains: rho_dom <= 0 through at_most (exactly 0 counts, in domain
    order, undefined does not)."""
    inputs, v = small
    for rho, n_high, n_low, low in [
        ({"ts": 0.5, "audio": 0.4999, "tab": NAN}, 1, 0, []),
        ({"ts": 0.5, "audio": 0.5001, "tab": 0.7}, 3, 0, []),
        ({"ts": 0.0, "audio": 0.3, "tab": 0.0}, 0, 2, ["ts", "tab"]),
        ({"ts": -0.2, "audio": NAN, "tab": 0.2}, 0, 1, ["ts"]),
        ({"ts": NAN, "audio": NAN, "tab": NAN}, 0, 0, []),
        ({"ts": 0.5, "audio": -0.3, "tab": 0.0001}, 1, 1, ["audio"]),
    ]:
        nv = dataclasses.replace(v, h1=dataclasses.replace(v.h1, rho_dom=rho))
        out = _fields(nv, inputs)
        assert out["h1.n_high"] == n_high, rho
        assert out["h1.n_low"] == n_low, rho
        assert out["h1.low_domains"] == low, rho


def test_diamond_h2_n_scored_and_domain_lists(small):
    """◆h2.n_scored = len(h2.scored); ◆h2.fals_domains: scored domains whose ci lower bound
    <= 0.5 (a tie counts); ◆h2.below_domains: scored domains whose ba < 0.75 (0.75 is not
    below); a domain that is not scored is in neither list."""
    inputs, v = small
    h2 = dataclasses.replace(
        v.h2,
        scored=("ts", "tab"),
        ba={"ts": 0.75, "audio": 0.4, "tab": 0.7499},
        ci={"ts": (0.5, 0.9), "audio": (0.1, 0.2), "tab": (0.5001, 0.9)},
    )
    out = _fields(dataclasses.replace(v, h2=h2), inputs)
    assert out["h2.n_scored"] == 2
    assert out["h2.fals_domains"] == ["ts"]  # 0.5 ties; audio is not scored; 0.5001 is above
    assert out["h2.below_domains"] == ["tab"]  # ba 0.75 is not below; audio is not scored
    none = dataclasses.replace(v.h2, scored=())
    out = _fields(dataclasses.replace(v, h2=none), inputs)
    assert (out["h2.n_scored"], out["h2.fals_domains"], out["h2.below_domains"]) == (0, [], [])


def test_diamond_ties_go_through_the_rd_b9_helpers(small):
    """RD-B9: the export decides a value inside TIE_EPS of a threshold the way the verdict does
    (the helpers' band, not a plain comparison), on both sides of each threshold, and a
    two-member list keeps domain order (alphabetical order would fail it)."""
    inputs, v = small
    eps = frozen.TIE_EPS
    # H1: >= 0.5 and <= 0. 0.5 - eps/2 is high, 0.5 - 2 eps is not; eps/2 and a computed
    # "exact zero" (3.7e-17, stats.py's own example) are low, 2 eps and 1e-8 are not.
    for rho, n_high, low in [
        ({"ts": 0.5 - eps / 2, "audio": 0.5 - 2 * eps, "tab": 0.5 + eps / 2}, 2, []),
        ({"ts": eps / 2, "audio": 3.7e-17, "tab": 2 * eps}, 0, ["ts", "audio"]),
        ({"ts": 1e-8, "audio": -eps / 2, "tab": -3.7e-17}, 0, ["audio", "tab"]),
    ]:
        nv = dataclasses.replace(v, h1=dataclasses.replace(v.h1, rho_dom=rho))
        out = _fields(nv, inputs)
        assert (out["h1.n_high"], out["h1.low_domains"], out["h1.n_low"]) == (
            n_high,
            low,
            len(low),
        ), rho
    # H2: ci.lo <= 0.5 falsifies (0.5 + eps/2 does, 0.5 + 2 eps does not); ba < 0.75 is below
    # (0.75 - eps/2 is not, 0.75 - 2 eps is). All three domains scored: the order is ts, audio, tab.
    h2 = dataclasses.replace(
        v.h2,
        scored=DOMS,
        ci={"ts": (0.5 + eps / 2, 1.0), "audio": (0.5 + 2 * eps, 1.0), "tab": (0.5 - eps, 1.0)},
        ba={"ts": 0.75 - eps / 2, "audio": 0.75 - 2 * eps, "tab": 0.75 - 2 * eps},
    )
    out = _fields(dataclasses.replace(v, h2=h2), inputs)
    assert out["h2.fals_domains"] == ["ts", "tab"]
    assert out["h2.below_domains"] == ["audio", "tab"]
    every = dataclasses.replace(h2, ba=dict.fromkeys(DOMS, 0.1), ci=dict.fromkeys(DOMS, (0.1, 1.0)))
    out = _fields(dataclasses.replace(v, h2=every), inputs)
    assert out["h2.fals_domains"] == out["h2.below_domains"] == list(DOMS)


TIE_RHO = (0.9, 0.5, 0.5 - frozen.TIE_EPS / 2, 0.5 - 2 * frozen.TIE_EPS, 0.0, frozen.TIE_EPS / 2)
TIE_RHO += (3.7e-17, -frozen.TIE_EPS / 2, 2 * frozen.TIE_EPS, 1e-8, -0.3, NAN)
TIE_LO = (0.5, 0.5 + frozen.TIE_EPS / 2, 0.5 + 2 * frozen.TIE_EPS, 0.5 - 2 * frozen.TIE_EPS)
TIE_BA = (0.75, 0.75 - frozen.TIE_EPS / 2, 0.75 - 2 * frozen.TIE_EPS, 0.9)


def test_diamond_counts_agree_with_the_verdict_functions(small):
    """The export's H1 and H2 counts are the counts the verdict functions decide on: over every
    triple of tie-band values, ``confirm._h1_verdict`` passes iff n_high >= 2 and falsifies (with
    n_high < 2) iff n_low >= 2, and ``confirm._h2_verdict`` falsifies iff two scored domains
    are in fals_domains and else passes iff below_domains is empty. This pins the duplicated H1
    falsifier literal (0.0) and every helper to the owner's own behaviour."""
    inputs, v = small
    for rho in itertools.product(TIE_RHO, repeat=3):
        rho_dom = dict(zip(DOMS, rho, strict=True))
        out = _fields(dataclasses.replace(v, h1=dataclasses.replace(v.h1, rho_dom=rho_dom)), inputs)
        verdict = confirm._h1_verdict(rho_dom, 0.1, 0.05)  # pooled and lower clear: counts decide
        if out["h1.n_high"] >= confirm.MIN_DOMAINS:
            assert verdict == "pass", rho
        elif out["h1.n_low"] >= confirm.MIN_DOMAINS:
            assert verdict == "falsified", rho
        else:
            assert verdict == "not_supported", rho
    for cells in itertools.product(itertools.product(TIE_LO, TIE_BA), repeat=3):
        ci = {d: (lo, 1.0) for d, (lo, _) in zip(DOMS, cells, strict=True)}
        ba = {d: b for d, (_, b) in zip(DOMS, cells, strict=True)}
        h2 = dataclasses.replace(v.h2, scored=DOMS, ci=ci, ba=ba)
        out = _fields(dataclasses.replace(v, h2=h2), inputs)
        verdict = confirm._h2_verdict(frozen.H2_MIN_RESOLVABLE, DOMS, ba, ci)
        if len(out["h2.fals_domains"]) >= confirm.MIN_DOMAINS:
            assert verdict == "falsified", cells
        elif not out["h2.below_domains"]:
            assert verdict == "pass", cells
        else:
            assert verdict == "not_supported", cells


def test_diamond_h2_res_is_the_resolvable_line(small):
    """◆h2.res[d]: the "Resolvable: ts k of n" counts, per domain, over every grid cell."""
    inputs, v = small
    seen = {d: 0 for d in DOMS}
    want = {d: 0 for d in DOMS}

    def change(c):
        keep = want[c.domain] % 2 == 0  # alternate resolvable / not within each domain
        want[c.domain] += 1
        seen[c.domain] += keep
        return {"resolvable": keep}, {}

    edited = _edit_cells(inputs, change)
    out = _fields(v, edited)
    assert out["h2.res"] == seen and list(out["h2.res"]) == list(DOMS)
    assert sum(seen.values()) > 0 and seen != {d: want[d] for d in DOMS}
    md = scorecard.render(v, edited, interim=None)  # the printed line says the same numbers
    line = "Resolvable: " + "; ".join(f"{d} {seen[d]} of {want[d]}" for d in DOMS) + "."
    assert line in md


def test_diamond_h2_as_filed(small):
    """◆h2.as_filed[d]: true iff d is scored and every resolvable cell of d has one filed class;
    false when two classes occur among the resolvable cells, and false for an unscored domain."""
    inputs, v = small
    ts = [c for c in inputs.cells if c.domain == "ts"]
    assert len(ts) >= 3

    def one_class(c):  # ts: every cell resolvable, every filed class true
        return {"resolvable": True}, ({"h2_predicted_positive": "true"} if c.domain == "ts" else {})

    out = _fields(v, _edit_cells(inputs, one_class))
    assert out["h2.as_filed"]["ts"] is True
    assert list(out["h2.as_filed"]) == list(DOMS)

    def two_classes(c):
        cls = "true" if c.cell_id != ts[0].cell_id else "false"
        return {"resolvable": True}, ({"h2_predicted_positive": cls} if c.domain == "ts" else {})

    assert _fields(v, _edit_cells(inputs, two_classes))["h2.as_filed"]["ts"] is False

    def odd_one_unresolvable(c):  # the odd class sits on an unresolvable cell: it does not count
        res = c.cell_id != ts[0].cell_id or c.domain != "ts"
        cls = "false" if c.cell_id == ts[0].cell_id else "true"
        return {"resolvable": res}, ({"h2_predicted_positive": cls} if c.domain == "ts" else {})

    edited = _edit_cells(inputs, odd_one_unresolvable)
    assert _fields(v, edited)["h2.as_filed"]["ts"] is True
    unscored = dataclasses.replace(v, h2=dataclasses.replace(v.h2, scored=("audio", "tab")))
    assert _fields(unscored, edited)["h2.as_filed"]["ts"] is False  # not scored


def test_diamond_h3_match_and_mismatch(small):
    """◆h3.n_match, ◆h3.n_mismatch: the H3b table's "match" and "mismatch" rows; an undefined
    order counts as neither."""
    inputs, v = small
    for match, undefined, n_match, n_mismatch in [
        ({"ts": True, "audio": True, "tab": False}, (), 2, 1),
        ({"ts": False, "audio": False, "tab": False}, (), 0, 3),
        ({"ts": False, "audio": False, "tab": False}, ("tab",), 0, 2),
        ({"ts": True, "audio": False, "tab": False}, ("audio", "tab"), 1, 0),
        ({"ts": True, "audio": True, "tab": True}, (), 3, 0),
    ]:
        h3 = dataclasses.replace(v.h3, order_match=match, order_undefined=undefined)
        out = _fields(dataclasses.replace(v, h3=h3), inputs)
        assert (out["h3.n_match"], out["h3.n_mismatch"]) == (n_match, n_mismatch), match
    # the same rows the scorecard prints in its H3b table
    md = scorecard.render(dataclasses.replace(v, h3=h3), inputs, interim=None)
    assert "| ts | match |" in md


def test_diamond_h4_not_holding_and_med_failing(small):
    """◆h4.not_holding: domains whose L1 is indeterminate or undefined (a fails or holds L1 is
    not); ◆h4.med_failing: domains whose mediation is fails or undefined (uninformative or holds
    is not). Both in domain order."""
    inputs, v = small
    h4 = dataclasses.replace(
        v.h4,
        l1={"ts": "holds", "audio": "indeterminate", "tab": "undefined"},
        mediation={"ts": "undefined", "audio": "uninformative", "tab": "fails"},
    )
    out = _fields(dataclasses.replace(v, h4=h4), inputs)
    assert out["h4.not_holding"] == ["audio", "tab"]
    assert out["h4.med_failing"] == ["ts", "tab"]
    h4 = dataclasses.replace(
        v.h4,
        l1={"ts": "fails", "audio": "holds", "tab": "holds"},
        mediation={"ts": "holds", "audio": "uninformative", "tab": "holds"},
    )
    out = _fields(dataclasses.replace(v, h4=h4), inputs)
    assert out["h4.not_holding"] == [] and out["h4.med_failing"] == []


def test_diamond_deciding_controls_under_each_h5_verdict(small):
    """◆deciding_controls: robustness.deciding_controls's own value, filed with H5's verdict so a
    reader never has to guess which rule produced the list."""
    inputs, v = small
    fals = _h5(v.h5, "falsified", bound={"C3": 0.0, "C1": -0.01})
    out = _fields(dataclasses.replace(v, h5=fals), inputs)
    assert out["deciding_controls"] == {"h5": "falsified", "controls": ["C1", "C3"]}
    weak = _h5(v.h5, "not_supported", delta={"C6": 0.05}, bound={"C5": NAN})
    out = _fields(dataclasses.replace(v, h5=weak), inputs)
    assert out["deciding_controls"] == {"h5": "not_supported", "controls": ["C5", "C6"]}
    assert out["deciding_controls"]["controls"] == list(robustness.deciding_controls(weak))
    out = _fields(v, inputs)  # the constructed pass: nothing decided
    assert out["deciding_controls"] == {"h5": "pass", "controls": []}


def test_diamond_n_sd_above_is_strict_and_per_cell(small):
    """◆n_sd_above: cells with s_p > 4.0 or s_s > 4.0, strictly (4.0 is not above), a cell
    counted once when both are above, an undefined SD never."""
    inputs, v = small
    from jepa_mu.analysis import gate_blocks

    assert gate_blocks.SD_REVIEW_PTS == 4.0
    sds = [
        (4.0, 4.0),  # on the line: no
        (4.0000001, 1.0),  # s_p above
        (1.0, 4.5),  # s_s above
        (9.0, 9.0),  # both above: one cell
        (NAN, 4.0001),  # s_s above, s_p undefined
        (NAN, NAN),  # undefined: no
    ]
    it = iter(sds)

    def change(c):
        s_p, s_s = next(it, (0.5, 0.5))
        return {"s_p": s_p, "s_s": s_s}, {}

    assert len(inputs.cells) > len(sds)
    assert _fields(v, _edit_cells(inputs, change))["n_sd_above"] == 4
    assert (
        _fields(v, _edit_cells(inputs, lambda c: ({"s_p": 4.0, "s_s": 4.0}, {})))["n_sd_above"] == 0
    )


TEMPLATE = Path(__file__).resolve().parents[2] / "docs/paper/drafts/results-template.md"
# The constructed grid's (POSITIVE) fields, as the scorecard writes them; the verdicts they follow
# from are the ones _assert_constructed pins (tests/fixtures/synthetic_grid.py derives each).
GOLDEN = (
    '{"deciding_controls":{"controls":[],"h5":"pass"},"h1.low_domains":[],"h1.n_high":3,'
    '"h1.n_low":0,"h2.as_filed":{"audio":false,"tab":false,"ts":false},"h2.below_domains":[],'
    '"h2.fals_domains":[],"h2.n_scored":3,"h2.res":{"audio":6,"tab":9,"ts":9},"h3.n_match":2,'
    '"h3.n_mismatch":1,"h4.med_failing":[],"h4.not_holding":[],"n_sd_above":0}\n'
)


def _template_diamond_keys() -> set[str]:
    """The field names of the ◆ rows of results-template.md §1.2, without the ◆ and any [d]."""
    text = TEMPLATE.read_text(encoding="utf-8")
    sec = text[text.index("### 1.2 The ◆ derivations") :]
    sec = sec[: sec.index("\n---\n")]
    rows = [ln.split("|")[1] for ln in sec.splitlines() if ln.startswith("| `◆")]
    return {name for first_column in rows for name in re.findall(r"`◆([a-z0-9_.]+)", first_column)}


def test_diamond_keys_are_the_templates(small):
    """The export's keys are the ◆ rows of template §1.2, so the two cannot drift apart."""
    inputs, v = small
    keys = _template_diamond_keys()
    assert len(keys) == 14
    assert set(_fields(v, inputs)) == keys
    assert scorecard.DIAMOND == "diamond_fields.json"
    assert scorecard.DIAMOND not in scorecard.EXPORTS  # figures.py asserts EXPORTS stays three


def test_diamond_final_run_writes_canonical_json_and_changes_no_export(final, tmp_path):
    """main writes diamond_fields.json beside the exports: the constructed grid's known values
    (golden), canonically; the scorecard and the three exports are the bytes the code computes
    without it (the new write only adds a file)."""
    rc, inputs, verdicts, root = final
    assert rc == 0
    results = root / "results"
    raw = (results / scorecard.DIAMOND).read_bytes()
    assert raw == GOLDEN.encode("utf-8")
    assert canonical_json(json.loads(raw)).encode("utf-8") == raw  # canonical: same bytes again
    assert json.loads(raw) == _fields(verdicts, inputs)
    again = scorecard.exports(inputs, tmp_path)
    assert [p.name for p in again] == list(scorecard.EXPORTS)
    for p in again:
        assert (results / p.name).read_bytes() == p.read_bytes(), p.name
    md = scorecard.render(verdicts, inputs, interim=None)
    assert (results / scorecard.SCORECARD).read_bytes() == md.encode("utf-8")
    assert {q.name for q in results.glob("*.json")} == {scorecard.DIAMOND}  # one new file


def test_diamond_main_prints_its_path(grid, tmp_path, capsys, monkeypatch):
    """A cheap run (the verdicts at SMALL_B: only stdout is read here)."""
    paths = copy_grid(grid, tmp_path / "root")
    real = scorecard.evaluate
    monkeypatch.setattr(scorecard, "evaluate", lambda i: real(i, b=SMALL_B))
    assert scorecard.main(["--root", str(paths.root)]) == 0
    results = paths.root / "results"
    printed = capsys.readouterr().out.split()
    assert printed == [
        *(str(results / n) for n in scorecard.EXPORTS),
        str(results / scorecard.DIAMOND),
        str(results / scorecard.SCORECARD),
    ]
    assert (results / scorecard.DIAMOND).read_bytes() == GOLDEN.encode("utf-8")


def test_diamond_interim_writes_none(grid, tmp_path):
    paths = copy_grid(grid, tmp_path / "root")
    assert scorecard.main(["--interim", "p2", "--root", str(paths.root)]) == 0
    assert not (paths.root / "results" / scorecard.DIAMOND).exists()
    assert not list((paths.root / "results" / "interim").glob("*.json"))


def test_diamond_file_is_taken_and_refused_as_out(grid, small, tmp_path, capsys):
    """_refuse_out's taken set names the new file beside the exports, and ``--out`` naming it is
    refused (by its suffix, before anything is read) with the file left alone."""
    inputs = small[0]
    results = tmp_path / "results"
    taken = {p.name for p in scorecard._taken(inputs, results)}
    assert {*scorecard.EXPORTS, scorecard.DIAMOND} <= taken
    paths = copy_grid(grid, tmp_path / "root")
    target = paths.root / "results" / scorecard.DIAMOND
    target.write_text("keep\n", encoding="utf-8")
    rc = scorecard.main(["--root", str(paths.root), "--out", str(target)])
    assert rc == 2 and "is not a .md file" in capsys.readouterr().err
    assert target.read_text(encoding="utf-8") == "keep\n"
