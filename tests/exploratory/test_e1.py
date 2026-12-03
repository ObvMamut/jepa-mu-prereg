"""E1 (``docs/paper/exploratory-plan.md`` §3): does |U| beat the dimension product ``n_modes``?

Exploratory (pre-declared 2026-11-30); never a verdict. The script lives under ``docs/`` (E3's
precedent), so it is loaded by path. Every test runs on ``fixtures.synthetic_grid.POSITIVE`` in a
tmp dir, read by the scorecard's own ``load_inputs``; no test reads a real result.

What the tests pin, and the production change each one catches:

* **Faithfulness** (plan §3, "before E1 is reported"): E1's rebuilt H5 replicates give
  ``robustness.h5``'s Δρ̂_c and bound for all six real controls bit for bit (``repr`` equality).
  It fails if the mirror draws from another stream, walks the grid in another order, or computes
  C6 off the shared ``ip``. And when the reproduction fails, E1 is withheld.
* **The statistic**: ρ_dom(n_modes, d) against an independent Spearman on the design's d, and
  Δρ̂_E1 = ρ_pooled(|U|) − |ρ_pooled(n_modes)|; the |U| side agrees with ``confirm.h1``.
* **Pairing**: E1's Δρ*_E1 and the ρ_pooled(n_modes) CI are computed on the very replicate objects
  ``robustness._replicate`` returned to the mirror.
* **The reading rule** (plan §3's table, H5's predicates, RD-B9 ties).
* **The CLI**: refusals (exit 2), the printed cross-check against ``scorecard.md``, canonical
  JSON, ``digest.txt`` and byte-stable output.
"""

import contextlib
import dataclasses
import functools
import importlib.util
import io
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fixtures import synthetic_grid as sg

from jepa_mu.analysis import confirm, frozen, robustness, scorecard, stats
from jepa_mu.analysis.frozen import DOMAIN_ORDER
from jepa_mu.utils.hashing import canonical_json, sha256_file

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "docs" / "paper" / "exploratory" / "e1" / "e1.py"
SMALL_B = 200  # every in-process run; main itself runs at the frozen B (the CLI has no --b)
LABEL = "Exploratory (pre-declared 2026-11-30); never a verdict"


@functools.cache
def _e1():
    """The script, loaded by path (a module under docs/ is not on the package path)."""
    spec = importlib.util.spec_from_file_location("e1_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)
    return mod


def _main(*argv: object) -> tuple[int, str, str]:
    """``main`` in this process at ``SMALL_B``: exit code, stdout, stderr."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = _e1().main([str(a) for a in argv], b=SMALL_B)
    return rc, out.getvalue(), err.getvalue()


# --------------------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def grid(tmp_path_factory) -> sg.GridPaths:
    """The synthetic grid, written once and never changed."""
    return sg.write(tmp_path_factory.mktemp("e1") / "root", design=sg.POSITIVE)


@pytest.fixture(scope="module")
def inputs(grid):
    """The grid read exactly as the final scorecard reads it."""
    return scorecard.load_inputs(
        results_csv=grid.results_csv,
        cells_csv=grid.cells_csv,
        runs_root=grid.runs_root,
        configs=grid.configs,
    )


@pytest.fixture(scope="module")
def h5(inputs):
    """H5 as ``scorecard.evaluate`` calls it, at ``SMALL_B``."""
    cells = list(inputs.cells)
    return robustness.h5(cells, robustness.filed_controls(cells), inputs.c6, b=SMALL_B)


@pytest.fixture(scope="module")
def verdicts(inputs):
    """The scorecard's verdicts on the grid at ``SMALL_B``."""
    return scorecard.evaluate(inputs, b=SMALL_B)


@pytest.fixture(scope="module")
def rendered_md(inputs, verdicts) -> str:
    """The scorecard's own report on the grid at ``SMALL_B`` (its H5 table is the printed one)."""
    return scorecard.render(verdicts, inputs, interim=None)


@pytest.fixture(scope="module")
def doc(inputs, rendered_md):
    return _e1().evaluate(inputs, b=SMALL_B, scorecard_md=rendered_md)


def _rebuild(inputs, **kw):
    cells = list(inputs.cells)
    return _e1().rebuild(cells, robustness.filed_controls(cells), inputs.c6, b=SMALL_B, **kw)


def _evaluate_edited(inputs, verdicts, cells):
    """E1 on edited cells, cross-checked against the scorecard's own render of H5 on those cells
    (the other sections are the unedited grid's; only the H5 table is read)."""
    edited = dataclasses.replace(inputs, cells=cells)
    h5 = robustness.h5(list(cells), robustness.filed_controls(list(cells)), inputs.c6, b=SMALL_B)
    md = scorecard.render(dataclasses.replace(verdicts, h5=h5), edited, interim=None)
    return _e1().evaluate(edited, b=SMALL_B, scorecard_md=md)


def _root_copy(grid: sg.GridPaths, dst: Path, md: str | None) -> Path:
    """A copy of the grid's root, with ``md`` as its ``results/scorecard.md`` when given."""
    shutil.copytree(grid.root, dst)
    if md is not None:
        (dst / "results" / scorecard.SCORECARD).write_text(md, encoding="utf-8")
    return dst


# --------------------------------------------------------------------------- faithfulness


def test_rebuilt_replicates_reproduce_h5_bit_for_bit(inputs, h5):
    rebuilt = _rebuild(inputs)
    for n in robustness.CONTROLS:  # all six real controls, C6 through the shared ip
        assert repr(rebuilt.delta[n]) == repr(h5.delta_rho[n]), n
        assert repr(rebuilt.bound[n]) == repr(h5.bound[n]), n
        assert rebuilt.dropped[n] == h5.dropped[n], n
        assert rebuilt.discarded[n] == h5.discarded_replicates[n], n
    # the fixture exercises the paired drop on the full data (C4 is 1,024 in every audio cell)
    assert h5.dropped["C4"] == ("audio",)
    assert not any(math.isnan(h5.bound[n]) for n in robustness.CONTROLS)


def test_faithfulness_is_recorded_before_e1(doc, h5):
    f = doc["faithfulness"]
    assert f["reproduced"] is True and f["not_reported_because"] is None
    assert f["scorecard_md"] == {
        "checked": True,
        "passed": True,
        "detail": "every control's printed Δρ̂ and 90% bound match",
    }
    assert list(f["controls"]) == sorted(robustness.CONTROLS)
    for n in robustness.CONTROLS:
        row = f["controls"][n]
        assert row["bit_equal"] is True
        assert row["delta_rho"] == scorecard.fmt(h5.delta_rho[n])
        assert row["bound"] == scorecard.fmt(h5.bound[n])
        assert row["h5_exact"] == [repr(h5.delta_rho[n]), repr(h5.bound[n])]
        assert row["e1_exact"] == row["h5_exact"]
    assert doc["e1"] is not None and doc["e1_exact"] is not None


def test_faithful_when_cells_are_incomplete(inputs, verdicts):
    """RD-B4: an incomplete cell, and a wholly incomplete dataset, leave the layout and so H5's
    draws; the mirror walks the same layout, so it still reproduces H5 bit for bit."""
    gone = {"helena__b1", "sc35__b1", "sc35__b2", "sc35__b3"}
    cells = tuple(
        dataclasses.replace(c, benefit=dataclasses.replace(c.benefit, complete=False))
        if c.cell_id in gone
        else c
        for c in inputs.cells
    )
    out = _evaluate_edited(inputs, verdicts, cells)
    assert out["faithfulness"]["reproduced"] is True
    assert all(row["bit_equal"] for row in out["faithfulness"]["controls"].values())
    assert out["e1"]["weights"] == {"ts": 9, "audio": 3, "tab": 8}


def test_without_a_scorecard_md_e1_is_withheld(inputs):
    """Fix round 1 (I2): never ``reproduced: true`` without the printed-value comparison."""
    out = _e1().evaluate(inputs, b=SMALL_B, scorecard_md=None)
    f = out["faithfulness"]
    assert all(row["bit_equal"] for row in f["controls"].values())  # the bits alone agree
    assert f["scorecard_md"]["checked"] is False and f["scorecard_md"]["passed"] is False
    assert f["reproduced"] is False and out["e1"] is None and out["e1_exact"] is None
    assert "scorecard.md" in f["not_reported_because"]


def test_another_stream_withholds_e1(inputs, rendered_md, monkeypatch):
    """A mirror off H5's stream (id 7 instead of 6) cannot reproduce the bounds: E1 is withheld."""
    e1 = _e1()
    monkeypatch.setattr(e1, "H5_AID", frozen.AID["frac_eq"])
    out = e1.evaluate(inputs, b=SMALL_B, scorecard_md=rendered_md)
    f = out["faithfulness"]
    assert f["reproduced"] is False
    assert out["e1"] is None and out["e1_exact"] is None
    assert not all(row["bit_equal"] for row in f["controls"].values())
    assert "not reproduced bit for bit" in f["not_reported_because"]


# --------------------------------------------------------------------------- the statistic


def test_e1_statistic_on_the_fixture(doc):
    """ρ_dom(n_modes, d) against an independent Spearman on the design's d, and Δρ̂_E1."""
    rho_modes, rho_mu = {}, {}
    for dom in DOMAIN_ORDER:
        cells = [c for c in sg.GRID if sg.PRED[c]["domain"] == dom]
        d = [sg.POSITIVE.d[c] for c in cells]
        rho_modes[dom] = stats.spearman([float(sg.PRED[c]["n_modes"]) for c in cells], d)
        rho_mu[dom] = stats.spearman([float(sg.PRED[c]["unstable_count"]) for c in cells], d)
    w = frozen.DOMAIN_WEIGHTS
    pooled_modes, pooled_mu = stats.pooled(rho_modes, w), stats.pooled(rho_mu, w)
    e1, ex = doc["e1"], doc["e1_exact"]
    for dom in DOMAIN_ORDER:
        assert float(ex["rho_dom_modes"][dom]) == pytest.approx(rho_modes[dom], abs=1e-12)
        assert e1["rho_dom_modes"][dom] == scorecard.fmt(float(ex["rho_dom_modes"][dom]))
    assert float(ex["rho_modes"]) == pytest.approx(pooled_modes, abs=1e-12)
    assert float(ex["delta"]) == pytest.approx(pooled_mu - abs(pooled_modes), abs=1e-12)
    assert e1["delta"] == scorecard.fmt(float(ex["delta"]))
    assert e1["bound"] == scorecard.fmt(float(ex["bound"]))
    assert e1["rho_modes"] == scorecard.fmt(float(ex["rho_modes"]))
    assert e1["ci"] == {k: scorecard.fmt(float(ex["ci"][k])) for k in ("lo", "hi")}
    assert e1["weights"] == {"ts": 9, "audio": 6, "tab": 9}
    assert e1["dropped"] == [] and e1["reason"] is None
    # Plan §3's P0 fact: in TS |U| and n_modes have identical ranks, so the two ρ are equal.
    assert ex["rho_dom_modes"]["ts"] == ex["rho_dom_mu"]["ts"]
    # The reading is the rule's, on the exact values; without exact ties in d on the complete
    # grid, Δρ̂_E1 <= 0.0956 (plan §3), so "beats" is unreachable here.
    assert (e1["reading"], e1["template"]) == _e1().reading(float(ex["delta"]), float(ex["bound"]))
    assert float(ex["delta"]) <= 0.0956 and e1["reading"] != "beats"


def test_the_mu_side_agrees_with_h1(inputs, doc):
    """ρ_dom(|U|, d) and ρ_pooled(|U|) are H1's (the script recomputes them beside n_modes)."""
    h1 = confirm.h1(list(inputs.cells), b=SMALL_B)
    ex = doc["e1_exact"]
    for dom in DOMAIN_ORDER:
        assert float(ex["rho_dom_mu"][dom]) == pytest.approx(h1.rho_dom[dom], abs=1e-12)
        assert doc["e1"]["rho_dom_mu"][dom] == scorecard.fmt(h1.rho_dom[dom])
    assert float(ex["rho_pooled_mu"]) == pytest.approx(h1.rho_pooled, abs=1e-12)


def test_e1_is_computed_on_h5s_replicates(inputs, monkeypatch):
    """Δρ*_E1 and ρ_pooled(n_modes)* come from the replicate objects H5's own ``_replicate``
    returned to the mirror; the bound is their 10th percentile, the CI their 2.5/97.5th."""
    seen = []
    real = robustness._replicate

    def spy(rng, layout):
        rep = real(rng, layout)
        seen.append(rep)
        return rep

    monkeypatch.setattr(robustness, "_replicate", spy)
    rebuilt = _rebuild(inputs)
    assert len(seen) == SMALL_B
    deltas, pools = [], []
    for rep in seen:
        rmu, rnm, w = {}, {}, {}
        for dom, copies in rep.items():
            d = [x.d for x in copies]
            rmu[dom] = stats.spearman([x.cell.mu for x in copies], d)
            rnm[dom] = stats.spearman([float(x.cell.row["n_modes"]) for x in copies], d)
            w[dom] = len(copies)
        dl, _ = robustness._paired(rmu, rnm, w)
        if dl is not None:
            deltas.append(dl)
        p = stats.pooled(rnm, w)
        if not math.isnan(p):
            pools.append(p)
    assert list(rebuilt.kept["n_modes"]) == deltas
    assert rebuilt.discarded["n_modes"] == SMALL_B - len(deltas)
    assert rebuilt.bound["n_modes"] == np.percentile(deltas, 10, method="linear")
    assert list(rebuilt.pooled_modes) == pools
    assert rebuilt.ci_modes == (
        np.percentile(pools, 2.5, method="linear"),
        np.percentile(pools, 97.5, method="linear"),
    )


def test_structural_concordant_replicates(inputs, doc, monkeypatch):
    """Fix round 1: the replicates where |U| and n_modes rank the cells identically in every
    domain, counted from the cells each replicate holds. By plan §3's P0 facts (no discordant
    pair; the only cross-dataset n_modes ties are audio's, between its two datasets, and
    helena__b3 = jannis__b2), that is exactly: audio drew one dataset twice, and tabular's pick
    lacks helena or jannis. Counted here from the picks alone, never from d."""
    seen = []
    real = robustness._replicate

    def spy(rng, layout):
        rep = real(rng, layout)
        seen.append(rep)
        return rep

    monkeypatch.setattr(robustness, "_replicate", spy)
    rebuilt = _rebuild(inputs)
    expected = sum(
        len({x.cell.dataset for x in rep["audio"]}) == 1
        and not {"helena", "jannis"} <= {x.cell.dataset for x in rep["tab"]}
        for rep in seen
    )
    assert 0 < expected < SMALL_B
    assert rebuilt.concordant == expected
    assert doc["e1"]["structural_concordant_replicates"] == expected  # same stream, same picks
    # In each such replicate Δρ*_E1 = ρ − |ρ| <= 0, whatever d is (here: the fixture's d).
    assert sum(dl <= 0 for dl in rebuilt.kept["n_modes"]) >= expected


def test_undefined_when_no_domain_is_defined_on_the_full_data(inputs, verdicts):
    """A constant d in every domain leaves no defined domain on the full data: T-E1-4."""
    flat = tuple(
        dataclasses.replace(c, benefit=dataclasses.replace(c.benefit, d=1.0)) for c in inputs.cells
    )
    out = _evaluate_edited(inputs, verdicts, flat)
    assert out["faithfulness"]["reproduced"] is True  # H5's NaN Δρ̂ reproduced as NaN
    e1 = out["e1"]
    assert (e1["reading"], e1["template"]) == ("undefined", "T-E1-4")
    assert e1["delta"] == "undefined" and out["e1_exact"]["delta"] == "nan"
    assert e1["dropped"] == ["ts", "audio", "tab"]
    assert "time series, audio and tabular" in e1["reason"]


@pytest.mark.parametrize(
    ("delta", "bound", "want"),
    [
        (0.20, 0.05, ("beats", "T-E1-1")),
        (0.10 - 1e-12, 0.05, ("beats", "T-E1-1")),  # RD-B9: Δρ̂ tying 0.10 counts as >= 0.10
        (0.10 - 1e-6, 0.05, ("not_separated", "T-E1-3")),
        (0.20, 1e-12, ("ties_or_beaten", "T-E1-2")),  # RD-B9: a bound tying 0 is <= 0
        (0.05, -0.02, ("ties_or_beaten", "T-E1-2")),
        (0.05, 0.01, ("not_separated", "T-E1-3")),
        (0.20, math.nan, ("not_separated", "T-E1-3")),  # an undefined bound meets neither clause
        (math.nan, 0.05, ("undefined", "T-E1-4")),
        (math.nan, math.nan, ("undefined", "T-E1-4")),
    ],
)
def test_reading_rule(delta, bound, want):
    assert _e1().reading(delta, bound) == want


# --------------------------------------------------------------------------- the printed check


def test_a_scorecard_without_an_h5_table_withholds_e1(inputs):
    out = _e1().evaluate(inputs, b=SMALL_B, scorecard_md="# Scorecard\n\nno tables here\n")
    sc = out["faithfulness"]["scorecard_md"]
    assert sc["checked"] is True and sc["passed"] is False
    assert out["faithfulness"]["reproduced"] is False and out["e1"] is None
    assert "H5 table" in out["faithfulness"]["not_reported_because"]


def test_main_checks_the_printed_h5_table(grid, rendered_md, tmp_path):
    path = tmp_path / "scorecard.md"
    path.write_text(rendered_md, encoding="utf-8")
    rc, _, _ = _main("--root", grid.root, "--out", tmp_path / "out", "--scorecard", path)
    out = json.loads((tmp_path / "out" / "e1.json").read_text(encoding="utf-8"))
    assert rc == 0
    sc = out["faithfulness"]["scorecard_md"]
    assert sc["checked"] is True and sc["passed"] is True
    assert out["inputs"]["scorecard.md"] == sha256_file(path)
    assert out["e1"] is not None


def test_main_withholds_e1_on_a_printed_mismatch(grid, rendered_md, h5, tmp_path):
    """One printed bound off: exit 1, and the report says why instead of giving E1."""
    want = scorecard.fmt(h5.bound["C3"])
    lines = rendered_md.splitlines(keepends=True)
    (i,) = [k for k, s in enumerate(lines) if s.startswith("| C3 | ")]
    cells = lines[i].split(" | ")
    assert cells[2] == want  # | C3 | Δρ̂ | 90% bound | ...
    cells[2] = "9.9999"
    lines[i] = " | ".join(cells)
    path = tmp_path / "scorecard.md"
    path.write_text("".join(lines), encoding="utf-8")
    rc, _, err = _main("--root", grid.root, "--out", tmp_path / "out", "--scorecard", path)
    out = json.loads((tmp_path / "out" / "e1.json").read_text(encoding="utf-8"))
    assert rc == 1
    assert out["e1"] is None and out["faithfulness"]["reproduced"] is False
    why = out["faithfulness"]["not_reported_because"]
    assert "C3" in why and "9.9999" in why and want in why
    assert "not reported" in err
    assert (tmp_path / "out" / "digest.txt").is_file()


# --------------------------------------------------------------------------- the CLI


def test_main_writes_canonical_json_and_digest(grid, rendered_md, tmp_path):
    """The default ``ROOT/results/scorecard.md``; canonical JSON; the digest; byte-stable output,
    and a re-run into its own ``--out`` is allowed (its digest lists only e1.json)."""
    root = _root_copy(grid, tmp_path / "root", rendered_md)
    rc, stdout, _ = _main("--root", root, "--out", tmp_path / "a")
    assert rc == 0
    raw = (tmp_path / "a" / "e1.json").read_bytes()
    out = json.loads(raw)
    assert raw.decode("utf-8") == canonical_json(out)
    assert out["label"] == LABEL and LABEL in _e1().__doc__
    assert out["plan"] == "docs/paper/exploratory-plan.md §3"
    assert (out["b"], out["analysis_id"]) == (SMALL_B, frozen.AID["h5"])
    assert out["faithfulness"]["reproduced"] is True
    assert out["faithfulness"]["scorecard_md"]["passed"] is True
    assert out["inputs"]["results.csv"] == sha256_file(grid.results_csv)
    assert out["inputs"]["cells.csv"] == sha256_file(grid.cells_csv)
    assert out["inputs"]["predictions-v1.csv"] == sha256_file(frozen.PREDICTIONS)
    assert out["inputs"]["scorecard.md"] == sha256_file(root / "results" / scorecard.SCORECARD)
    assert out["code"]["e1.py"] == sha256_file(SCRIPT)
    digest = (tmp_path / "a" / "digest.txt").read_text(encoding="utf-8")
    assert digest == f"{sha256_file(tmp_path / 'a' / 'e1.json')}  e1.json\n"
    assert out["e1"]["template"] in stdout
    # byte-stable: a second run into the same --out writes the same bytes
    rc2, _, _ = _main("--root", root, "--out", tmp_path / "a")
    assert rc2 == 0 and (tmp_path / "a" / "e1.json").read_bytes() == raw


def test_main_refuses_without_a_scorecard_md(grid, tmp_path):
    """Fix round 1 (I2): with ``ROOT/results/scorecard.md`` absent, exit 2 and write nothing."""
    assert not (grid.root / "results" / scorecard.SCORECARD).exists()
    rc, _, err = _main("--root", grid.root, "--out", tmp_path / "o")
    assert rc == 2
    assert str(grid.root / "results" / scorecard.SCORECARD) in err
    assert not (tmp_path / "o").exists()


def test_main_refuses_a_named_scorecard_that_is_missing(grid, tmp_path):
    missing = tmp_path / "nope.md"
    rc, _, err = _main("--root", grid.root, "--out", tmp_path / "o", "--scorecard", missing)
    assert rc == 2 and str(missing) in err
    assert not (tmp_path / "o").exists()


def test_main_refuses_a_scorecard_that_is_a_directory(grid, tmp_path):
    """Fix round 1 (M2): a directory is not a scorecard.md."""
    (tmp_path / "md").mkdir()
    rc, _, err = _main("--root", grid.root, "--out", tmp_path / "o", "--scorecard", tmp_path / "md")
    assert rc == 2 and str(tmp_path / "md") in err
    assert not (tmp_path / "o").exists()


@pytest.mark.parametrize("name", ["train_summary.json", "config.yaml", "eval/primary.json"])
def test_main_refuses_a_missing_run_file(grid, rendered_md, tmp_path, name):
    """Fix rounds 1 and 2 (M1): a missing per-run file is a missing input: exit 2, naming it,
    nothing written. ``config.yaml`` reaches E1 as ``resolve.ConfigError`` (fix round 2)."""
    root = _root_copy(grid, tmp_path / "root", rendered_md)
    run = next(p for p in sorted((root / "runs").glob("*-jepa-s0")) if p.is_dir())
    gone = run / name  # a grid seed-0 primary: it has all three files
    gone.unlink()
    rc, _, err = _main("--root", root, "--out", tmp_path / "o")
    assert rc == 2 and str(gone) in err
    assert not (tmp_path / "o").exists()


def test_main_refuses_an_out_shared_with_another_script(grid, rendered_md, tmp_path):
    """Fix round 1 (M3): an --out whose digest.txt lists another script's output is refused."""
    path = tmp_path / "scorecard.md"
    path.write_text(rendered_md, encoding="utf-8")
    out = tmp_path / "o"
    out.mkdir()
    other = f"{'0' * 64}  e2.json\n"
    (out / "digest.txt").write_text(other, encoding="utf-8")
    rc, _, err = _main("--root", grid.root, "--out", out, "--scorecard", path)
    assert rc == 2 and "e2.json" in err
    assert (out / "digest.txt").read_text(encoding="utf-8") == other
    assert not (out / "e1.json").exists()


def test_cli_refuses_a_missing_input(grid, tmp_path):
    """The real entrypoint, ``python -I docs/paper/exploratory/e1/e1.py``: no results.csv."""
    root = tmp_path / "root"
    (root / "results").mkdir(parents=True)
    (root / "runs").mkdir()
    (root / "configs").mkdir()
    shutil.copyfile(grid.cells_csv, root / "results" / "cells.csv")
    p = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "--root", str(root), "--out", str(tmp_path / "out")],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert p.returncode == 2, p.stderr
    assert str(root / "results" / "results.csv") in p.stderr
    assert not (tmp_path / "out").exists()
