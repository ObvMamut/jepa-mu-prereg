"""The paper's figure pipeline: exports -> tidy CSVs + pgfplots snippets (docs/paper/figures.md).

Every input here is synthetic (``fixtures.figure_exports``): headers from the package's column
constants, values made up. No test reads ``results/``, ``runs/`` or any real result.

What is pinned:

* the data transforms: which rows each figure keeps, in what order, with which columns; that
  CIs are carried through exactly (float round trip); that flagged and incomplete cells are kept
  and marked, never dropped;
* the cross-checks that refuse inconsistent exports (Δ from ``grid.csv`` vs ``benefit.csv``, μ in
  ``predictors.csv`` vs ``benefit.csv``, a filed H2 class that is not a threshold);
* that every ``.tex`` references its own CSVs and only columns those CSVs have;
* determinism: the same inputs give byte-identical files.
"""

import csv
import dataclasses
import importlib.util
import io
import math
import re
from pathlib import Path
from types import MappingProxyType

import pytest
from fixtures import figure_exports as fx

from jepa_mu.analysis import benefit, confirm, figures, frozen, scorecard, secondary
from jepa_mu.analysis.robustness import CONTROLS, H5_BOUND_PCTL
from jepa_mu.analysis.secondary import COMPONENTS, T_B_ORDER

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def ex() -> figures.Exports:
    return figures.exports_from_bytes(fx.export_bytes())


@pytest.fixture(scope="module")
def v():
    return fx.verdicts()


def records(table: figures.Table) -> list[dict]:
    return [dict(zip(table.columns, row, strict=True)) for row in table.rows]


def by_cell(table: figures.Table) -> dict[str, dict]:
    return {r["cell_id"]: r for r in records(table)}


def parsed(table: figures.Table) -> list[dict[str, str]]:
    """The table as written: what pgfplots (or a reader) sees."""
    return list(csv.DictReader(io.StringIO(table.to_bytes().decode("utf-8"))))


def same(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or a == b


def _bracketed(text: str, start: int) -> tuple[str, int]:
    """The text from ``start`` up to the ``]`` that closes it outside any ``{...}``."""
    depth = 0
    for i in range(start, len(text)):
        c = text[i]
        depth += (c == "{") - (c == "}")
        if c == "]" and depth == 0:
            return text[start:i], i + 1
    raise AssertionError(f"unclosed [ at {start}")


_ATOM = re.compile(r"\\thisrow\{(\w+)\}\s*(==|!=|>=|<=|>|<)\s*(-?[0-9.]+)")


def plots(tex: str) -> list[dict]:
    """Every ``\\addplot[...] table[...] {\\jepafigdir/x.csv}`` of a snippet: its options, the
    ``\\thisrow`` atoms of its row filter, its x and y columns and its CSV."""
    out, i = [], 0
    while (i := tex.find("\\addplot[", i)) != -1:
        opts, j = _bracketed(tex, i + len("\\addplot["))
        i = j
        m = re.match(r"\s*table\s*\[", tex[j:])
        if not m:
            continue
        topts, k = _bracketed(tex, j + m.end())
        src = re.match(r"\s*\{\\jepafigdir/([A-Za-z0-9_]+\.csv)\}", tex[k:])
        x, y = re.search(r"\bx=(\w+)", topts), re.search(r"\by=(\w+)", topts)
        out.append(
            {
                "opts": opts,
                "atoms": {f"{c}{op}{v}" for c, op, v in _ATOM.findall(opts)},
                "x": x and x.group(1),
                "y": y and y.group(1),
                "csv": src and src.group(1),
            }
        )
    return out


# --------------------------------------------------------------------------- reading


def test_exports_need_the_constant_headers(tmp_path):
    data = fx.export_bytes()
    bad = data["benefit.csv"].replace(b"d_ci_lo", b"d_ci_low", 1)
    with pytest.raises(ValueError, match="benefit.csv"):
        figures.exports_from_bytes({**data, "benefit.csv": bad})
    fx.write_exports(tmp_path)
    (tmp_path / "predictors.csv").unlink()
    with pytest.raises(FileNotFoundError, match="predictors.csv"):
        figures.read_exports(tmp_path)


def test_exports_refuse_a_ragged_row():
    data = fx.export_bytes()
    with pytest.raises(ValueError, match="grid.csv"):
        figures.exports_from_bytes({**data, "grid.csv": data["grid.csv"] + b"a,b\n"})


@pytest.mark.parametrize("name", scorecard.EXPORTS)
def test_exports_refuse_a_file_with_no_data_row(name):
    data = fx.export_bytes()
    header_only = data[name].split(b"\n", 1)[0] + b"\n"
    with pytest.raises(ValueError, match=f"{name}: no data row"):
        figures.exports_from_bytes({**data, name: header_only})


def test_exports_keep_the_bytes_they_were_parsed_from(tmp_path):
    # the --root check compares regenerated exports with these bytes, never a second read
    data = fx.export_bytes()
    ex = figures.read_exports(fx.write_exports(tmp_path))
    assert dict(ex.raw) == data
    for name in scorecard.EXPORTS:
        (tmp_path / name).write_bytes(b"changed on disk after the read\n")
    assert dict(ex.raw) == data


# --------------------------------------------------------------------------- F2


def test_f2_keeps_every_cell_in_domain_then_dataset_order(ex):
    t = figures.f2_benefit_grid(ex)
    rows = records(t)
    assert len(rows) == len(fx.grid_cells())  # incomplete and flagged cells are not dropped
    pos = fx.positions()
    want = []
    for dom in frozen.DOMAIN_ORDER:
        cells = [c for c in fx.grid_cells() if fx.domain_of(c) == dom]
        datasets = sorted({c.split("__")[0] for c in cells}, key=lambda ds: pos[f"{ds}__b1"])
        want += [f"{ds}__{b}" for ds in datasets for b in fx.BACKBONES]
    assert [r["cell_id"] for r in rows] == want
    # one heatmap row per dataset, one column per backbone, a gap between domains
    assert [r["col"] for r in rows[:3]] == [0, 1, 2]
    ys = sorted({r["row"] for r in rows})
    assert len(ys) == sum(len(d) for d in fx.DOMAINS.values())
    assert ys == sorted(ys) and len(set(ys)) == len(ys)


def test_f2_carries_d_and_its_ci_exactly_and_marks_special_cells(ex):
    rows = by_cell(figures.f2_benefit_grid(ex))
    for b in fx.benefit_rows():
        r = rows[b["cell_id"]]
        assert same(r["d"], b["d"])
        assert same(r["d_ci_lo"], b["d_ci_lo"]) and same(r["d_ci_hi"], b["d_ci_hi"])
        assert r["resolvable"] == int(b["resolvable"])
    assert rows[fx.FLAGGED]["flagged"] == 1 and rows[fx.FLAGGED]["flagged_k"] == 1
    assert rows[fx.INCOMPLETE]["complete"] == 0 and rows[fx.INCOMPLETE]["label"] == "incomplete"
    assert rows[fx.UNRESOLVABLE]["label"] == "unresolvable"
    assert rows[fx.INF_CI]["d_ci_hi"] == math.inf
    # and as written: NaN and inf in spellings pgfplots reads
    written = {r["cell_id"]: r for r in parsed(figures.f2_benefit_grid(ex))}
    assert written[fx.INCOMPLETE]["d_ci_lo"] == "nan"
    assert written[fx.INF_CI]["d_ci_hi"] == "inf"
    assert float(written["forda__b2"]["d"]) == rows["forda__b2"]["d"]  # repr round trip


def test_f2_floor_reads_arm_levels_from_grid_csv(ex):
    rows = by_cell(figures.f2_arm_floor(ex))
    assert set(rows) == set(fx.grid_cells())
    for b in fx.benefit_rows():
        r = rows[b["cell_id"]]
        assert r["arm_r_floor"] == b["arm_r_floor"]
        assert r["arm_p_acc"] - r["arm_s_acc"] == pytest.approx(b["delta"], abs=1e-9)
    runs = fx.arm_runs("forda__b1")
    assert rows["forda__b1"]["arm_s_acc"] == pytest.approx(
        sum(sum(r) / 3 for r in runs["sup"]) / 5, abs=1e-9
    )
    assert rows[fx.INCOMPLETE]["complete"] == 0  # partial levels, marked


def test_f2_floor_refuses_a_grid_csv_that_disagrees_with_benefit_csv(ex):
    data = fx.export_bytes()
    rows = list(csv.DictReader(io.StringIO(data["grid.csv"].decode())))
    for r in rows:
        if r["cell_id"] == "adult__b3" and r["arm"] == "jepa" and r["checkpoint"] == "primary":
            r["top1_acc"] = (
                repr(float(r["top1_acc"]) + 0.01) if r["endpoint"] == "linear" else r["top1_acc"]
            )
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=benefit.GRID_COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    bad = figures.exports_from_bytes({**data, "grid.csv": buf.getvalue().encode()})
    with pytest.raises(ValueError, match="adult__b3"):
        figures.f2_arm_floor(bad)


# --------------------------------------------------------------------------- F3


def test_f3_marks_one_panel_per_domain(ex):
    rows = records(figures.f3_rank_transport(ex))
    assert len(rows) == len(fx.grid_cells())
    for r in rows:
        assert r["panel"] == frozen.DOMAIN_ORDER.index(r["domain"])
    panels = [r["panel"] for r in rows]
    assert panels == sorted(panels)
    cells = by_cell(figures.f3_rank_transport(ex))
    assert cells[fx.FLAGGED]["flagged"] == 1
    assert cells[fx.INCOMPLETE]["complete"] == 0  # kept, drawn hollow: out of the ranks
    for b in fx.benefit_rows():
        assert cells[b["cell_id"]]["mu"] == b["mu"]
    # an infinite CI bound is carried as is and flagged, so the snippet labels it; a cell whose
    # d itself is infinite is flagged as such instead (its CI is infinite too)
    assert math.isinf(cells[fx.INF_CI]["d_ci_hi"]) and cells[fx.INF_CI]["ci_unbounded"] == 1
    assert {c for c, r in cells.items() if r["ci_unbounded"]} == {fx.INF_CI}


def test_f3_summary_reads_h1_and_marks_undefined(v):
    rows = records(figures.f3_rank_summary(v))
    assert [r["key"] for r in rows] == [*frozen.DOMAIN_ORDER, "pooled"]
    ts, audio, tab, pooled = rows
    assert ts["rho"] == 0.6 and (ts["loo_lo"], ts["loo_hi"]) == (0.4, 0.8)
    assert math.isnan(ts["ci_lo"])  # H1 files no per-domain CI
    assert math.isnan(audio["rho"]) and audio["rho_text"] == "undefined"
    assert (pooled["rho"], pooled["ci_lo"], pooled["ci_hi"]) == (0.42, 0.05, 0.71)
    assert tab["rho_text"] == "0.30"
    assert [r["row"] for r in rows] == [0, 1, 2, 3] and audio["label_x"] == 0.0


def _with_d(ex_bytes: dict[str, bytes], cell: str, d: str) -> figures.Exports:
    """The fixture's exports with one cell's d (and its CI) set to ``d``, e.g. ``-inf``."""
    rows = list(csv.DictReader(io.StringIO(ex_bytes["benefit.csv"].decode())))
    for r in rows:
        if r["cell_id"] == cell:
            r["d"] = r["d_ci_lo"] = r["d_ci_hi"] = d
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=scorecard.BENEFIT_CSV_COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return figures.exports_from_bytes({**ex_bytes, "benefit.csv": buf.getvalue().encode()})


def test_an_infinite_d_stays_in_every_table_marked_and_placed_at_the_edge(ex):
    # G10: constant arms give d = ±inf; the cell enters ρ at its extreme rank, so it must stay
    # in the figures, marked, at the panel's edge: never discarded as an unbounded coordinate
    assert by_cell(figures.f2_benefit_grid(ex))[fx.INF_D]["d_unbounded"] == 1
    for table, cols in (
        (figures.f3_rank_transport(ex), ("d", "d_ci_lo", "d_ci_hi")),
        (figures.f5_mediator_chain(ex), ("d",)),
    ):
        rows = by_cell(table)
        r = rows[fx.INF_D]
        assert r["d"] == math.inf and r["d_unbounded"] == 1 and r["complete"] == 1, table.name
        panel = [x for x in rows.values() if x["panel"] == r["panel"]]
        finite = [x[c] for x in panel for c in cols if math.isfinite(x[c])]
        assert r["d_edge"] > max([0.0, *finite]), table.name
        assert all(math.isnan(x["d_edge"]) for x in rows.values() if x["d_unbounded"] == 0)
    assert by_cell(figures.f3_rank_transport(ex))[fx.INF_D]["ci_unbounded"] == 0
    neg = _with_d(fx.export_bytes(), fx.INF_D, "-inf")
    r = by_cell(figures.f3_rank_transport(neg))[fx.INF_D]
    tab = [x for x in records(figures.f3_rank_transport(neg)) if x["domain"] == "tab"]
    assert r["d_unbounded"] == -1
    assert r["d_edge"] < min([0.0, *(x["d"] for x in tab if math.isfinite(x["d"]))])


def test_an_infinite_d_is_drawn_and_labelled_never_discarded(ex, v):
    figs = {f.stem: f for f in _figs(ex, v)}
    for stem, x in (("f3_rank_transport", "mu"), ("f5_mediator_chain", "early_rank_slope")):
        ps = plots(figs[stem].tex)
        for p in ps:  # the finite-d marks leave the infinite ones to the edge plots
            if p["y"] == "d" and ("jf dot" in p["opts"] or "jf flagged" in p["opts"]):
                assert "d_unbounded==0" in p["atoms"], (stem, p["opts"])
        edge = [p for p in ps if p["y"] == "d_edge"]
        assert {p["x"] for p in edge} == {x}, stem
        assert any("jf dot" in p["opts"] and "d_unbounded!=0" in p["atoms"] for p in edge), stem
        assert any("jf flagged" in p["opts"] and "d_unbounded!=0" in p["atoms"] for p in edge)
        for sign, text in ((">0", "+\\infty"), ("<0", "-\\infty")):
            assert any(f"d_unbounded{sign}" in p["atoms"] and text in p["opts"] for p in edge), (
                stem,
                sign,
            )
    f2 = plots(figs["f2_benefit_grid"].tex)
    colour = [p for p in f2 if "scatter" in p["opts"]]
    assert colour and all("d_unbounded==0" in p["atoms"] for p in colour)
    for sign, text in ((">0", "+\\infty"), ("<0", "-\\infty")):
        assert any(f"d_unbounded{sign}" in p["atoms"] and text in p["opts"] for p in f2), sign


def test_mu_axes_are_logarithmic_when_every_mu_is_positive(ex, v):
    # H1 and L1 read ranks; filed μ spans about two decades across datasets, so a linear axis
    # bunches whole datasets. A log axis keeps the left-to-right order (the ranks) and the values.
    figs = {f.stem: f for f in _figs(ex, v)}
    assert figs["f3_rank_transport"].tex.count("xmode=log") == len(frozen.DOMAIN_ORDER)
    assert figs["f5_mediator_chain"].tex.count("xmode=log") == len(frozen.DOMAIN_ORDER) + 1
    data = fx.export_bytes()
    zero = {
        **data,
        "benefit.csv": data["benefit.csv"].replace(
            b",adult__b1,tab,adult,b1,100.0,", b",adult__b1,tab,adult,b1,0.0,", 1
        ),
        "predictors.csv": data["predictors.csv"].replace(
            b",adult__b1,tab,adult,b1,true,100,", b",adult__b1,tab,adult,b1,true,0,", 1
        ),
    }
    assert zero != data
    figs = {
        f.stem: f
        for f in figures.build(figures.exports_from_bytes(zero), predictions=fx.predictions())
    }
    assert "xmode=log" not in figs["f3_rank_transport"].tex  # a μ of 0 has no log: linear
    assert "xmode=log" not in figs["f5_mediator_chain"].tex


@pytest.mark.parametrize(
    ("mus", "ticks", "limits"),
    [
        ((1800.0, 9000.0, 262000.0), (10000.0, 100000.0), None),  # decades, when two fit
        ((2500.0, 40000.0), (3000.0, 10000.0, 30000.0), None),  # else 1-3 steps
        ((150.0, 290.0), (100.0, 200.0, 500.0), (100.0, 500.0)),  # else 1-2-5, bracketed
        ((140.0, 190.0), (100.0, 200.0), (100.0, 200.0)),
    ],
)
def test_log_mu_ticks_are_round_values(mus, ticks, limits):
    # pgfplots alone puts fractional-decade ticks (159, 263) on a panel spanning under a decade
    assert figures._log_ticks(mus) == (ticks, limits)


# --------------------------------------------------------------------------- F4


def test_f4_orders_by_frac_unstable_and_places_the_filed_threshold(ex):
    t = figures.f4_sign_prediction(ex, fx.predictions())
    rows = records(t)
    ts = [r for r in rows if r["domain"] == "ts"]
    # ties (forda__b3 and elecdev__b2 at 1.0) break by cell id, bytewise
    assert [r["cell_id"] for r in ts] == [
        "forda__b1",
        "elecdev__b1",
        "forda__b2",
        "elecdev__b3",
        "elecdev__b2",
        "forda__b3",
    ]
    assert [r["rank"] for r in ts] == [1, 2, 3, 4, 5, 6]
    assert [r["predicted_positive"] for r in ts] == [0, 0, 0, 1, 1, 1]
    th = {r["domain"]: r for r in records(figures.f4_sign_threshold(ex, fx.predictions()))}
    assert th["ts"]["boundary"] == 3.5 and th["ts"]["theta_star"] == frozen.THETA_STAR["ts"]
    assert th["audio"]["boundary"] == 1.5
    # the hybrid interval, not the percentile CI, is the sign call's interval
    cells = by_cell(t)
    b = {r["cell_id"]: r for r in fx.benefit_rows()}["adult__b3"]
    assert (cells["adult__b3"]["hybrid_lo"], cells["adult__b3"]["hybrid_hi"]) == (
        b["delta_hybrid_lo"],
        b["delta_hybrid_hi"],
    )
    assert cells[fx.UNRESOLVABLE]["resolvable"] == 0


def test_f4_refuses_filed_classes_that_are_not_a_threshold(ex):
    preds = fx.predictions()
    for p in preds:
        if p["cell_id"] == "forda__b1":
            p["h2_predicted_positive"] = "true"  # the lowest ts cell, filed positive
    with pytest.raises(ValueError, match="ts"):
        figures.f4_sign_prediction(ex, preds)
    with pytest.raises(ValueError, match="sc35__b2"):
        figures.f4_sign_prediction(ex, [p for p in fx.predictions() if p["cell_id"] != "sc35__b2"])


def test_f4_refuses_filed_classes_that_disagree_with_the_frozen_threshold(ex):
    # a monotone class order that is not frac_unstable >= θ*_dom: the dashed line (from the
    # classes) and the printed θ* (from frozen) would describe two thresholds
    preds = fx.predictions()
    for p in preds:
        if p["cell_id"] == "forda__b2":  # 0.90 < θ*_ts, filed positive: still monotone
            p["h2_predicted_positive"] = "true"
    with pytest.raises(ValueError, match="forda__b2.*theta"):
        figures.f4_sign_prediction(ex, preds)
    preds = fx.predictions()
    preds[0]["theta_star_domain"] = "0.5"
    with pytest.raises(ValueError, match="theta_star_domain"):
        figures.f4_sign_prediction(ex, preds)


def test_f4_summary_names_each_domain_status(v):
    rows = {r["domain"]: r for r in records(figures.f4_sign_summary(v))}
    assert rows["ts"]["status"] == "scored" and rows["ts"]["ba"] == 0.83
    assert (rows["ts"]["ba_ci_lo"], rows["ts"]["ba_ci_hi"]) == (0.6, 1.0)
    assert rows["audio"]["status"] == "excluded one sided" and math.isnan(rows["audio"]["ba"])
    assert rows["tab"]["status"] == "not scored"
    assert f"under {frozen.H2_MIN_SCORED} resolvable" in rows["tab"]["note"]
    # a domain with no grid cell at all is neither scored nor excluded; edge covers zero or
    # one-signed resolvable cells
    h2 = dataclasses.replace(
        v.h2,
        ba=MappingProxyType({"ts": 0.83}),
        ci=MappingProxyType({"ts": (0.6, 1.0)}),
        excluded=MappingProxyType({"audio": "edge"}),
    )
    rows = {r["domain"]: r for r in records(figures.f4_sign_summary(dataclasses.replace(v, h2=h2)))}
    assert (rows["tab"]["status"], rows["tab"]["note"]) == ("no cell", "no grid cell")
    assert "none; or all one true sign" in rows["audio"]["note"]


# --------------------------------------------------------------------------- F5


def test_f5_joins_slopes_and_d_and_keeps_the_anchors_as_context(ex):
    rows = by_cell(figures.f5_mediator_chain(ex))
    assert fx.DROPPED not in rows  # a gate-3-dropped slot is in no figure
    assert set(rows) == {*fx.grid_cells(), *fx.ANCHORS}
    for a in fx.ANCHORS:
        assert rows[a]["role"] == "anchor" and rows[a]["panel"] == 3 and math.isnan(rows[a]["d"])
    b = {r["cell_id"]: r for r in fx.benefit_rows()}
    for c in fx.grid_cells():
        assert rows[c]["role"] == "grid" and same(rows[c]["d"], b[c]["d"])
    assert math.isnan(rows[fx.INCOMPLETE]["early_rank_slope"])
    assert rows[fx.FLAGGED]["flagged"] == 1


def test_f5_refuses_mu_that_differs_between_exports():
    data = fx.export_bytes()
    bad = data["predictors.csv"].replace(b",true,110,", b",true,111,", 1)
    assert bad != data["predictors.csv"]
    with pytest.raises(ValueError, match="unstable_count"):
        figures.f5_mediator_chain(figures.exports_from_bytes({**data, "predictors.csv": bad}))


def test_f5_strip_reads_h4_per_domain_and_link(v):
    rows = records(figures.f5_links(v))
    assert len(rows) == 3 * 3
    got = {(r["domain"], r["link"]): r for r in rows}
    assert got[("ts", "L1")]["status"] == "holds" and got[("ts", "L1")]["rho"] == 0.8
    assert got[("audio", "L2")]["status"] == "undefined"
    assert got[("tab", "mediation")]["status"] == "holds"
    loc = {r["domain"]: r["localizing"] for r in rows}
    assert loc == {"ts": "mechanism null", "audio": "none", "tab": "scoping null"}


# --------------------------------------------------------------------------- F6, F7, F8


def test_f6_tables_read_h3(v):
    shares = records(figures.f6_variance_shares(v))
    assert [r["quantity"] for r in shares] == ["main", "backbone", "dataset", "interaction"]
    assert (shares[0]["share"], shares[0]["ci_lo"], shares[0]["ci_hi"]) == (0.7, 0.45, 0.88)
    assert shares[1]["share"] == 0.2 and shares[3]["ci_hi"] == 0.5
    order = records(figures.f6_backbone_order(v))
    ts = [r for r in order if r["domain"] == "ts"]
    assert [r["backbone"] for r in ts] == list(T_B_ORDER)
    assert [r["x"] for r in ts] == [0, 1, 2]
    assert {r["order"] for r in ts} == {"match"}
    assert {r["order"] for r in order if r["domain"] == "tab"} == {"undefined"}
    assert {r["order"] for r in order if r["domain"] == "audio"} == {"mismatch"}


def test_f7_reads_h5_in_control_order(v):
    rows = records(figures.f7_controls(v))
    assert [r["control"] for r in rows] == list(CONTROLS)
    c4 = rows[CONTROLS.index("C4")]
    assert math.isnan(c4["delta_rho"]) and c4["dropped"] == "audio"
    assert rows[0]["bound"] == 0.1 and rows[0]["dropped"] == "none"


def test_f7_notes_a_defined_delta_whose_bound_is_undefined(ex, v):
    h5 = dataclasses.replace(
        v.h5, bound=MappingProxyType({**v.h5.bound, "C1": math.nan})
    )  # every replicate discarded, Δρ̂ still defined: no whisker is not a tight bound
    tex = figures._f7_tex(ex, figures.f7_controls(dataclasses.replace(v, h5=h5))).tex
    assert "bound undefined (all replicates discarded)" in tex


def test_f6_component_labels_are_bound_by_name():
    assert dict(figures._COMPONENT_OF) == {
        "backbone": "sigma2_b",
        "dataset": "sigma2_d",
        "interaction": "sigma2_bc",
    }
    assert set(figures._COMPONENT_OF.values()) == set(COMPONENTS)


def test_f8_drops_an_anchor_without_a_slope_and_says_why(ex, v):
    data = fx.export_bytes()
    rows = list(csv.DictReader(io.StringIO(data["predictors.csv"].decode())))
    for r in rows:
        if r["cell_id"] == fx.ANCHORS[1]:
            r["early_rank_slope"] = ""  # ladder item 1 dropped the b3 anchor's runs
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=scorecard.PREDICTOR_COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    dropped = figures.exports_from_bytes({**data, "predictors.csv": buf.getvalue().encode()})
    assert [r["cell_id"] for r in records(figures.f8_anchor(dropped, None))] == [fx.ANCHORS[0]]
    note = "cifar100__b3: rows, but not the 3 Arm P early-rank slopes"
    figs = figures.build(
        dropped,
        predictions=fx.predictions(),
        verdicts=dataclasses.replace(v, anchor=None, anchor_notes=(note,)),
    )
    tex = next(f for f in figs if f.stem == "f8_anchor_smoke").tex
    assert "b3 anchor: no early-rank slope" in tex
    assert r"cifar100\_\_b3: rows, but not the 3 Arm P early-rank slopes" in tex


def _h2_order_from_the_code() -> list[str]:
    """H2's order of checks, read off ``confirm._h2_verdict`` itself: for each adjacent pair of
    outcomes, an input that meets both, and the one the code reports first."""
    n_ok, n_low = frozen.H2_MIN_RESOLVABLE, frozen.H2_MIN_RESOLVABLE - 1
    two = ("ts", "tab")
    hi_ba, lo_ba = {"ts": frozen.H2_BA, "tab": frozen.H2_BA}, {"ts": frozen.H2_BA, "tab": 0.6}
    lb_low = {d: (frozen.H2_FALSIFY_LB, 1.0) for d in two}
    lb_ok = {d: (frozen.H2_FALSIFY_LB + 0.1, 1.0) for d in two}
    verdict = confirm._h2_verdict
    first = verdict(n_low, two, hi_ba, lb_low)  # underpowered and falsified both hold
    second = verdict(n_ok, two, hi_ba, lb_low)  # falsified and pass both hold
    third = verdict(n_ok, two, hi_ba, lb_ok)  # pass
    last = verdict(n_ok, two, lo_ba, lb_ok)  # not supported
    return [first, second, third, last]


def test_f4_caption_states_h2_checks_in_the_codes_order():
    order = _h2_order_from_the_code()
    assert order == ["underpowered", "falsified", "pass", "not_supported"]
    assert [v for v, _ in figures.H2_RULES] == order
    text = figures.CAPTION_F4
    where = [text.index(phrase) for _, phrase in figures.H2_RULES]
    assert where == sorted(where)


def test_captions_format_the_frozen_thresholds():
    # Every threshold a caption states comes from frozen (or the module that owns it), so an
    # amendment cannot leave a caption behind. The checks are whole clauses, not bare numbers:
    # "0.5" alone also occurs elsewhere in a caption, so it would not catch a dropped clause
    # (figures re-review N3).
    n_dom = len(frozen.DOMAIN_ORDER)
    want = {
        "CAPTION_F3": [
            rf"bar $\rho_{{\mathrm{{dom}}}} \ge {frozen.H1_RHO_DOM:g}$",
            f"H1 passes if at least {confirm.MIN_DOMAINS} of {n_dom} domains reach it",
            rf"at least {confirm.MIN_DOMAINS} domains have $\rho_{{\mathrm{{dom}}}} \le 0$",
        ],
        "CAPTION_F4": [
            f"(at least {frozen.H2_MIN_SCORED} resolvable cells)",
            f"fewer than {frozen.H2_MIN_RESOLVABLE} resolvable cells",
            f"or fewer than {confirm.MIN_DOMAINS} scored domains",
            (
                rf"at least {confirm.MIN_DOMAINS} scored domains have a CI lower bound $\le "
                rf"{frozen.H2_FALSIFY_LB:g}$"
            ),
            rf"balanced accuracy $\ge {frozen.H2_BA:g}$",
        ],
        "CAPTION_F5": [
            rf"a link fails at $\rho < {frozen.H4_FAIL:g}$",
            rf"holds at $\rho \ge {frozen.H4_HOLD:g}$",
            rf"\ge |\rho(|U|, d)| - {frozen.H4_MED_MARGIN:g}$",
            rf"uninformative where $|\rho(|U|, d)| < {frozen.H4_MED_MARGIN:g}$",
        ],
        "CAPTION_F6": [
            f"($B$ = {frozen.B_H3:,})",
            f"the pre-registered {frozen.H3_SHARE * 100:g}\\% bar",
            f"chance 1/{math.factorial(len(secondary.BACKBONES))} per domain",
            f"a match in at least {secondary.H3_MIN_ORDER_DOMAINS} of {n_dom} domains",
            f"a mismatch in at least {secondary.H3_MIN_ORDER_DOMAINS} domains when H1 passes",
        ],
        "CAPTION_F7": [
            f"{H5_BOUND_PCTL:g}th percentile",
            f"the pre-registered margin {frozen.H5_MARGIN:.2f}",
            rf"$\Delta\hat\rho \ge {frozen.H5_MARGIN:.2f}$ with its bound above 0",
        ],
    }
    for name, parts in want.items():
        for part in parts:
            assert part in getattr(figures, name), (name, part)
    assert "H1 passes" in figures.CAPTION_F6  # RD-B6's second falsifier needs H1 to pass


def test_f8_anchor_and_smoke(ex, v):
    rows = by_cell(figures.f8_anchor(ex, v.anchor))
    assert set(rows) == set(fx.ANCHORS)
    assert (rows[fx.ANCHORS[1]]["ci_lo"], rows[fx.ANCHORS[1]]["ci_hi"]) == (-0.1, 2.4)
    no_ci = by_cell(figures.f8_anchor(ex, None))
    assert math.isnan(no_ci[fx.ANCHORS[0]]["ci_lo"])
    smoke = records(figures.f8_smoke(fx.smoke()))
    mulo = [r for r in smoke if r["run"] == "mulo"]
    assert [r["step"] for r in mulo] == list(range(21))  # sorted, one per step
    assert next(r for r in mulo if r["step"] == 8)["rankme_c"] == 50.0 - 3.0 * 2  # first logged


# --------------------------------------------------------------------------- tex


_COLUMN_REFS = (
    re.compile(r"\\thisrow\{([A-Za-z0-9_]+)\}"),
    re.compile(r"\b(?:x|y|meta|x error|y error)=([A-Za-z0-9_]+)\b"),
)


def _figs(ex, v):
    return figures.build(ex, predictions=fx.predictions(), verdicts=v, smoke=fx.smoke())


def test_every_tex_plots_its_own_csvs_and_only_their_columns(ex, v):
    figs = _figs(ex, v)
    assert [f.stem for f in figs] == [
        "f2_benefit_grid",
        "f2b_arm_floor",
        "f3_rank_transport",
        "f4_sign_prediction",
        "f5_mediator_chain",
        "f6_variance",
        "f7_controls",
        "f8_anchor_smoke",
    ]
    # tables whose few values the snippet types in (a threshold line, a note) instead of plotting;
    # the snippet still names them in a comment, so the CSV stays the record of what is drawn
    inlined = {"f4_sign_threshold.csv", "f4_sign_summary.csv"}
    for f in figs:
        names = {t.name for t in f.tables}
        plotted = set(re.findall(r"\]\s*\{\\jepafigdir/([A-Za-z0-9_]+\.csv)\}", f.tex))
        noted = set(
            re.findall(r"% values inlined from \{\\jepafigdir/([A-Za-z0-9_]+\.csv)\}", f.tex)
        )
        assert plotted == names - inlined, f.stem  # no foreign file is read
        assert noted == names & inlined, f.stem
        for t in f.tables:
            # every \addplot table block on this file names only this file's columns
            for block in re.findall(r"table\s*\[([^\]]*)\]\s*\{\\jepafigdir/" + t.name, f.tex):
                for pat in _COLUMN_REFS:
                    for col in pat.findall(block):
                        assert col in t.columns, (f.stem, t.name, col)
        cols = {c for t in f.tables for c in t.columns}
        for col in _COLUMN_REFS[0].findall(f.tex):
            assert col in cols, (f.stem, col)
        assert "Caption draft" in f.tex and f.caption.strip()
        # every horizontal zero line comes with an unmarked row at 0, so 0 is inside the y range
        assert f.tex.count(r"\jfhline{jf zero}{0}") == f.tex.count("y expr=0"), f.stem


def _has(ps: list[dict], style: str, atoms: set[str], x: str, y: str) -> bool:
    """A plot drawn with ``style`` over exactly the rows ``atoms`` select, at (x, y)."""
    return any(
        style in p["opts"] and p["atoms"] == atoms and (p["x"], p["y"]) == (x, y) for p in ps
    )


def test_every_flagged_column_is_drawn_as_a_mark(ex, v):
    # flagged cells stay in every statistic, so every figure that carries the flag marks them
    for f in _figs(ex, v):
        ps = plots(f.tex)
        for t in f.tables:
            if "flagged" in t.columns:
                assert any(p["csv"] == t.name and "flagged==1" in p["atoms"] for p in ps), (
                    f.stem,
                    t.name,
                )
    f4 = next(f for f in _figs(ex, v) if f.stem == "f4_sign_prediction")
    assert r"\addlegendentry{\dag{} flagged Arm P run}" in f4.tex


def test_f3_f4_f5_draw_each_style_over_the_rows_it_names(ex, v):
    # what is drawn, not just which columns exist: a swapped x/y, an inverted flag or a filled
    # mark on unresolvable cells all fail here
    figs = {f.stem: plots(f.tex) for f in _figs(ex, v)}
    for i in range(len(frozen.DOMAIN_ORDER)):
        panel = f"panel=={i}"
        f3, f4, f5 = (
            figs["f3_rank_transport"],
            figs["f4_sign_prediction"],
            figs["f5_mediator_chain"],
        )
        fin = "d_unbounded==0"
        assert _has(f3, "jf dot", {panel, "complete==1", "flagged==0", fin}, "mu", "d")
        assert _has(f3, "jf flagged", {panel, "complete==1", "flagged==1", fin}, "mu", "d")
        assert _has(f3, "jf hollow", {panel, "complete==0"}, "mu", "d")
        assert _has(f4, "jf dot", {panel, "resolvable==1"}, "rank", "delta")
        assert _has(f4, "jf hollow", {panel, "resolvable==0", "complete==1"}, "rank", "delta")
        assert _has(f4, "mark=x", {panel, "complete==0"}, "rank", "delta")
        assert _has(f4, r"\dag", {panel, "flagged==1"}, "rank", "delta")
        for y, extra in (("early_rank_slope", set()), ("d", {fin})):
            x = "mu" if y == "early_rank_slope" else "early_rank_slope"
            assert _has(f5, "jf dot", {panel, "complete==1", "flagged==0", *extra}, x, y)
            assert _has(f5, "jf flagged", {panel, "complete==1", "flagged==1", *extra}, x, y)
            assert _has(f5, "jf hollow", {panel, "complete==0"}, x, y)
    # filled marks never stand for an unresolvable cell, and no mark style reads the wrong flag
    for p in figs["f4_sign_prediction"]:
        if "jf dot" in p["opts"]:
            assert "resolvable==1" in p["atoms"], p["opts"]


def test_one_layout_rule_for_the_grid_rows():
    # one row per key, half a row of gap between consecutive non-empty domains, whatever
    # domain comes first
    assert figures._grouped_rows([("ts", "a"), ("ts", "b"), ("tab", "c")]) == {
        "a": 0.0,
        "b": 1.0,
        "c": 2.5,
    }
    assert figures._grouped_rows([("audio", "x"), ("tab", "y"), ("tab", "x")]) == {
        "x": 0.0,
        "y": 1.5,
    }


def test_f2_ticks_come_from_the_table_it_plots_and_data_text_is_escaped(ex):
    t = figures.f2_benefit_grid(ex)
    renamed = dataclasses.replace(
        t,
        rows=tuple(
            tuple(
                "for_da&x" if (c == "dataset" and val == "forda") else val
                for c, val in zip(t.columns, row, strict=True)
            )
            for row in t.rows
        ),
    )
    tex = figures._f2_tex(ex, renamed).tex
    assert r"{for\_da\&x}" in tex and "for_da&x" not in tex
    ticks = re.search(r"ytick=\{([^}]*)\}", tex).group(1)
    assert [float(x) for x in ticks.split(",")] == sorted({r["row"] for r in records(t)})
    b = figures.f2_arm_floor(ex)
    renamed_b = dataclasses.replace(
        b,
        rows=tuple(
            tuple(
                "for_da" if (c == "dataset" and val == "forda") else val
                for c, val in zip(b.columns, row, strict=True)
            )
            for row in b.rows
        ),
    )
    assert r"for\_da b1" in figures._f2b_tex(ex, renamed_b).tex


def test_f4_types_in_exactly_the_threshold_and_note_values(ex, v):
    f4 = next(f for f in _figs(ex, v) if f.stem == "f4_sign_prediction")
    by_name = {t.name: t for t in f4.tables}
    th = records(by_name["f4_sign_threshold.csv"])
    bare = next(f for f in figures.build(ex, predictions=fx.predictions()) if f.stem == f4.stem)
    for r in th:  # the outline's "unresolvable cells ... counted", with or without verdicts
        count = f"{r['n_resolvable']} of {r['n_cells']} resolvable"
        assert count in f4.tex and count in bare.tex
    lines = re.findall(r"\\jfvline\{jf bar\}\{([0-9.]+)\}", f4.tex)
    assert [float(x) for x in lines] == [r["boundary"] for r in th]
    for r in th:
        assert f"{r['theta_star']:.4f}" in f4.tex
    for r in records(by_name["f4_sign_summary.csv"]):
        assert "{" + r["note"] + "}" in f4.tex


def test_figures_without_verdicts_drop_only_the_verdict_layers(ex):
    figs = {f.stem: f for f in figures.build(ex, predictions=fx.predictions())}
    assert set(figs) == {
        "f2_benefit_grid",
        "f2b_arm_floor",
        "f3_rank_transport",
        "f4_sign_prediction",
        "f5_mediator_chain",
        "f8_anchor_smoke",
    }
    assert [t.name for t in figs["f3_rank_transport"].tables] == ["f3_rank_transport.csv"]
    assert [t.name for t in figs["f8_anchor_smoke"].tables] == ["f8_anchor.csv"]


def test_text_cells_are_pgfplots_safe(ex, v):
    for f in _figs(ex, v):
        for t in f.tables:
            for row in parsed(t):
                for cell in row.values():
                    assert cell and not set(cell) & set(',"%#&$^~\\{}'), (t.name, cell)
    with pytest.raises(ValueError, match="TeX"):
        figures.Table("x.csv", ("a",), (("a,b",),)).to_bytes()


# --------------------------------------------------------------------------- determinism + write


def test_output_is_byte_identical_across_runs(tmp_path, ex, v):
    a = figures.write(_figs(ex, v), tmp_path / "a")
    again = figures.exports_from_bytes(fx.export_bytes())
    b = figures.write(_figs(again, fx.verdicts()), tmp_path / "b")
    assert [p.name for p in a] == [p.name for p in b]
    for pa, pb in zip(a, b, strict=True):
        assert pa.read_bytes() == pb.read_bytes(), pa.name
    assert "figures-preview.tex" in {p.name for p in a}


def test_write_refuses_a_directory_with_foreign_files(tmp_path, ex):
    out = tmp_path / "out"
    out.mkdir()
    (out / "f6_variance.tex").write_text("stale\n")
    with pytest.raises(ValueError, match="f6_variance.tex"):
        figures.write(figures.build(ex, predictions=fx.predictions()), out)


# --------------------------------------------------------------------------- the tool


def _tool():
    spec = importlib.util.spec_from_file_location("tool_figures", REPO / "tools" / "figures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tool_writes_from_exports_and_refuses_bad_paths(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(frozen, "load_predictions", lambda: fx.predictions())
    tool = _tool()
    src = fx.write_exports(tmp_path / "results")
    out = tmp_path / "figs"
    assert tool.main(["--in", str(src), "--out", str(out)]) == 0
    printed = capsys.readouterr().out.split()
    assert (out / "f2_benefit_grid.tex").is_file() and str(out / "f2_benefit_grid.csv") in printed
    assert not (out / "f6_variance.tex").exists()  # no --root: no verdict layers
    assert tool.main(["--in", str(src), "--out", str(src)]) == 2
    (src / "grid.csv").unlink()
    assert tool.main(["--in", str(src), "--out", str(tmp_path / "other")]) == 1


# Exports that differ from the fixture's in a value no figure reads, so ``build`` accepts them and
# only the --root byte comparison can tell them apart from what the root regenerates.
_UNREAD_EDIT = {
    "grid.csv": (b",knn10,-1,0.001,0.33,", b",knn10,-1,0.001,0.34,"),
    "benefit.csv": (b",0.1,0.2,0.05,", b",0.11,0.2,0.05,"),
    "predictors.csv": (b",3.5,", b",3.6,"),
}


def _edited(name: str) -> dict[str, bytes]:
    data = fx.export_bytes()
    old, new = _UNREAD_EDIT[name]
    assert old in data[name], name
    return {**data, name: data[name].replace(old, new, 1)}


class _Root:
    """A fake ROOT for ``verdict_layers``: the scorecard's loader, exports, evaluation and render
    replaced (no real result is read), ``results/scorecard.md`` written as given."""

    def __init__(self, tmp_path, monkeypatch, *, regenerated=None, report="# scorecard\n"):
        self.path = tmp_path / "root"
        self.results = fx.write_exports(self.path / "results")
        self.regenerated = regenerated or fx.export_bytes()
        self.report = report
        self.calls = {}
        (self.results / scorecard.SCORECARD).write_bytes(report.encode("utf-8"))
        monkeypatch.setattr(scorecard, "load_inputs", self._load)
        monkeypatch.setattr(scorecard, "exports", self._exports)
        monkeypatch.setattr(scorecard, "evaluate", lambda inputs: fx.verdicts())
        monkeypatch.setattr(scorecard, "render", self._render)
        monkeypatch.setattr(
            figures.p1, "read_snapshots", lambda p: fx.smoke()[p.parent.name.rsplit("-", 1)[1]]
        )

    def _load(self, **kw):
        self.calls["load"] = kw
        return "inputs"

    def _exports(self, inputs, out_dir):
        self.calls["exports"] = Path(out_dir)
        for name, data in self.regenerated.items():
            (Path(out_dir) / name).write_bytes(data)
        return [Path(out_dir) / n for n in scorecard.EXPORTS]

    def _render(self, v, inputs, *, interim):
        assert inputs == "inputs" and interim is None and isinstance(v, scorecard.Verdicts)
        return self.report


def test_verdict_layers_evaluate_the_root_that_regenerates_the_exports(tmp_path, monkeypatch):
    root = _Root(tmp_path, monkeypatch)
    ex = figures.read_exports(root.results)
    v = figures.verdict_layers(root.path, ex)
    assert isinstance(v, scorecard.Verdicts)
    assert root.calls["load"]["results_csv"] == root.results / "results.csv"
    assert root.calls["load"]["runs_root"] == root.path / "runs"
    assert not root.calls["exports"].is_relative_to(root.path)  # regenerated aside


@pytest.mark.parametrize("name", scorecard.EXPORTS)
def test_verdict_layers_refuse_each_export_the_root_does_not_regenerate(
    tmp_path, monkeypatch, name
):
    root = _Root(tmp_path, monkeypatch)
    stale = figures.exports_from_bytes(_edited(name))
    figures.build(stale, predictions=fx.predictions())  # the marks alone cannot tell
    with pytest.raises(ValueError, match=f"is not the {name} that"):
        figures.verdict_layers(root.path, stale)


def test_verdict_layers_refuse_a_scorecard_md_that_is_not_the_render(tmp_path, monkeypatch):
    root = _Root(tmp_path, monkeypatch, report="# scorecard, as the code renders it now\n")
    ex = figures.read_exports(root.results)
    (root.results / scorecard.SCORECARD).write_bytes(b"# scorecard, as committed\n")
    with pytest.raises(ValueError, match="scorecard.md"):
        figures.verdict_layers(root.path, ex)
    (root.results / scorecard.SCORECARD).unlink()
    with pytest.raises(ValueError, match="scorecard.md"):
        figures.verdict_layers(root.path, ex)


def test_tool_root_adds_the_verdict_layers_from_the_same_data(tmp_path, monkeypatch):
    monkeypatch.setattr(frozen, "load_predictions", lambda: fx.predictions())
    root = _Root(tmp_path, monkeypatch)
    out = tmp_path / "figs"
    argv = ["--in", str(root.results), "--out", str(out), "--root", str(root.path)]
    assert _tool().main(argv) == 0
    assert (out / "f6_variance.tex").is_file() and (out / "f8_smoke.csv").is_file()


@pytest.mark.parametrize("name", scorecard.EXPORTS)
def test_tool_root_refuses_stale_exports_with_the_reason(tmp_path, monkeypatch, capsys, name):
    monkeypatch.setattr(frozen, "load_predictions", lambda: fx.predictions())
    root = _Root(tmp_path, monkeypatch)
    (root.results / name).write_bytes(_edited(name)[name])
    argv = ["--in", str(root.results), "--out", str(tmp_path / "figs"), "--root", str(root.path)]
    assert _tool().main(argv) == 1
    assert f"is not the {name} that" in capsys.readouterr().err
    assert not (tmp_path / "figs").exists()  # nothing written, nothing mixed


def test_tool_root_compares_the_bytes_it_plots_not_a_second_read(tmp_path, monkeypatch, capsys):
    # the race: the scorecard rewrites results/ while the figures regenerate. The marks come
    # from the first read, so the comparison must be against those bytes, not the new files.
    monkeypatch.setattr(frozen, "load_predictions", lambda: fx.predictions())
    new = _edited("benefit.csv")
    root = _Root(tmp_path, monkeypatch, regenerated=new)
    regenerate = root._exports

    def exports_while_the_scorecard_writes(inputs, out_dir):
        (root.results / "benefit.csv").write_bytes(new["benefit.csv"])
        return regenerate(inputs, out_dir)

    monkeypatch.setattr(scorecard, "exports", exports_while_the_scorecard_writes)
    argv = ["--in", str(root.results), "--out", str(tmp_path / "figs"), "--root", str(root.path)]
    assert _tool().main(argv) == 1
    assert "is not the benefit.csv that" in capsys.readouterr().err


def test_fixture_verdicts_are_the_real_type(v):
    # the synthetic verdicts are a real scorecard.Verdicts, so a field rename breaks this test
    assert dataclasses.is_dataclass(v) and isinstance(v, scorecard.Verdicts)
