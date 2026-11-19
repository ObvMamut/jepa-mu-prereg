"""Gate 3's walk, TAB ID, ``g3.json`` and the G3 tool (plan Task 28; digest D section 1 items 9,
10, 13 and 17, G-9, G-10, G-18, G-20, T-7 to T-9, T-11, T-13, T-21; rulings X6, X8; R12, R19).

The walk's pinned numbers are ``tests/fixtures/g3_scenario_h.py``'s ``T28_PINS``: an independent
oracle in the scenario's own terms, never ``analysis.g3_cost``. The walk runs on the same scenario
as the cost model's inputs (``model_inputs``) and the P1 ledger rows (``write_ledger``), so a pin
that does not reproduce is a disagreement between the walk and the oracle, not a tolerance issue.
"""

import dataclasses
import importlib.util
import json
from pathlib import Path
from types import MappingProxyType

import pytest
from fixtures import g3_scenario_h as H
from fixtures.p1_runs import (
    MUHI,
    MULO,
    REPO,
    s_pilot_dir,
    set_state,
    smoke_dir,
    write_queue_file,
)

from jepa_mu.analysis import g3
from jepa_mu.analysis.frozen import load_predictions
from jepa_mu.analysis.g3_cost import Cell, Rates, cell_plans
from jepa_mu.analysis.p1 import GIB
from jepa_mu.runner.budget import charge
from jepa_mu.utils.log import atomic_write_json

TOL = 1e-9  # GPU-h: the walk and the oracle are two derivations of the same arithmetic


def _inputs(v=H.CENTRAL):
    rates, _, pilots, eval_timing = H.model_inputs("A", v)
    return rates, dict(pilots), eval_timing


def _walk(tmp_path, v=H.CENTRAL, *, rates=None, pilots=None, reserve_h=0.0, **kw):
    r0, p0, eval_timing = _inputs(v)
    tmp_path.mkdir(parents=True, exist_ok=True)
    ledger = H.write_ledger(tmp_path / "budget.csv", v)
    return g3.walk(
        r0 if rates is None else rates,
        p0 if pilots is None else pilots,
        load_predictions(),
        ledger,
        eval_timing=eval_timing,
        reserve_h=reserve_h,
        **kw,
    )


def _check_pins(r: g3.G3Result, pin: dict) -> None:
    """Every walk value of ``pin`` (``walk_oracle``), to ``TOL``."""
    assert r.sweep_3pt_h == pytest.approx(pin["sweep_3pt_L0A_h"], abs=TOL)
    assert set(r.slot_costs) == set(pin["slot_costs"])
    for slot, cost in pin["slot_costs"].items():
        assert r.slot_costs[slot] == pytest.approx(cost, abs=TOL), slot
    assert g3.l1_drop(r.slot_costs) == pin["dropped"]
    rows = {row.combo: row for row in r.rows}
    assert list(rows) == list(pin["rows"])  # all 9, in walk order
    for name, (i, ii, ok) in pin["rows"].items():
        assert rows[name].test_i_h == pytest.approx(i, abs=TOL), name
        assert rows[name].test_ii_h == pytest.approx(ii, abs=TOL), name
        assert rows[name].passed is ok, name
    assert r.choice == pin["choice"]
    chosen = rows[r.choice]
    headroom = (g3.TEST_I_H - chosen.test_i_h, g3.TEST_II_H - chosen.test_ii_h)
    assert headroom == pytest.approx(pin["headroom"], abs=TOL)
    level = r.choice.split("-")[0]
    assert r.sweep_points == (2 if level == "L2" else pin["points"])
    assert r.dropped == (None if level == "L0" else pin["dropped"])


# --------------------------------------------------------------------------- the walk (D T-7)


def test_walk_scenario_h(tmp_path):
    """D T-7, re-pinned (R-T18a-e): L0-B 178.607 / 207.024 (headroom 1.393 / 32.976); L1 drops
    jannis by slot cost (its sweep's truncation extraction included, ruling 1); L2-x = L1-x
    because L0-A's 3-point sweep (50.94 h) puts the 2-point grid everywhere."""
    pin = H.T28_PINS["T-7"]
    r = _walk(tmp_path)
    _check_pins(r, pin)
    assert r.choice == "L0-B" and pin["points"] == 2 and pin["dropped"] == "jannis"
    assert r.sweep_3pt_h == pytest.approx(50.943, abs=5e-4)
    rows = {row.combo: row for row in r.rows}
    chosen = rows["L0-B"]
    assert (chosen.test_i_h, chosen.test_ii_h) == pytest.approx((178.607, 207.024), abs=5e-4)
    assert (g3.TEST_I_H - chosen.test_i_h, g3.TEST_II_H - chosen.test_ii_h) == pytest.approx(
        (1.393, 32.976), abs=5e-4
    )
    for sc in "ABC":
        assert (rows[f"L2-{sc}"].test_i_h, rows[f"L2-{sc}"].test_ii_h) == (
            rows[f"L1-{sc}"].test_i_h,
            rows[f"L1-{sc}"].test_ii_h,
        )
    assert dict(r.swaps) == {"sc35": "sc35b"}  # SC-B; no TAB swap
    assert [t.reason for t in r.tab] == ["ok", "ok", "ok"]
    assert [t.slot for t in r.tab] == list(g3.TAB_PRIMARIES)
    assert r.d_factor == 1.0
    assert dict(r.caps) == {"adult": 160, "helena": 160, "jannis": 160}


@pytest.mark.parametrize("name", ["T-8 high validation", "T-8 B2/B3 x1.25"])
def test_walk_sc_fix(tmp_path, name):
    """D T-8, re-pinned: high validation -> L0-C 171.843 / 197.492; B2/B3 x1.25 (Arm P only,
    the closure register's mB) -> L0-C 178.873 / 206.334."""
    pin = H.T28_PINS[name]
    r = _walk(tmp_path, H.VARIANTS[name])
    _check_pins(r, pin)
    want = {"T-8 high validation": (171.843, 197.492), "T-8 B2/B3 x1.25": (178.873, 206.334)}
    chosen = next(row for row in r.rows if row.combo == r.choice)
    assert r.choice == "L0-C"
    assert (chosen.test_i_h, chosen.test_ii_h) == pytest.approx(want[name], abs=5e-4)
    assert dict(r.swaps) == {"sc35": "sc35c"}


def test_g2_debug_coupling(tmp_path):
    """D T-21, re-pinned: 5.0 h of row2/g2-debug is paid out of test (i), so L0-B fails at
    183.607 and L0-C passes at 172.271."""
    pin = H.T28_PINS["T-21"]
    r = _walk(tmp_path, H.G2_DEBUG_5)
    _check_pins(r, pin)
    rows = {row.combo: row for row in r.rows}
    assert rows["L0-B"].test_i_h == pytest.approx(183.607, abs=5e-4)
    assert not rows["L0-B"].passed
    assert rows["L0-C"].test_i_h == pytest.approx(172.271, abs=5e-4)
    assert r.choice == "L0-C"


def test_walk_reserve_enters_ii_only(tmp_path):
    """RD-D3: the reserve spent before G3 is in (ii), never in (i)."""
    base = {row.combo: row for row in _walk(tmp_path).rows}
    more = {row.combo: row for row in _walk(tmp_path / "x", reserve_h=12.5).rows}
    for name, row in base.items():
        assert more[name].test_i_h == row.test_i_h
        assert more[name].test_ii_h == pytest.approx(row.test_ii_h + 12.5, abs=1e-12)


def test_l2_reachable():
    """D T-9: L0-A/B/C (i) 200/190/181, L1-A (i) 179, 3-point sweep 24 h (<= 25: no cut), 2-point
    16 h, reserve 40 h. L1-A (ii) = 243 fails, L2-A (ii) = 235 passes: the walk takes L2-A. The
    digest gives L1-A only; L1-B/C are held at its figures so the order reaches L2."""
    points = g3.sweep_grid(24.0)
    assert points == 3 and g3.sweep_grid(25.0) == 3 and g3.sweep_grid(25.000001) == 2
    order = g3.combinations(points)
    assert [n for n, _ in order] == [f"{lv}-{sc}" for lv in ("L0", "L1", "L2") for sc in "ABC"]
    assert dict(order) == {**{f"L{k}-{sc}": 3 for k in (0, 1) for sc in "ABC"},
                           **{f"L2-{sc}": 2 for sc in "ABC"}}  # fmt: skip
    test_i = {"L0-A": 200.0, "L0-B": 190.0, "L0-C": 181.0}
    sweep = {3: 24.0, 2: 16.0}
    rows = [
        g3.judge(n, test_i.get(n, 179.0), test_i.get(n, 179.0) + sweep[p], 40.0) for n, p in order
    ]
    by = {r.combo: r for r in rows}
    assert by["L1-A"].test_ii_h == 243.0 and not by["L1-A"].passed
    assert by["L2-A"].test_ii_h == 235.0 and by["L2-A"].passed
    assert g3.choose(rows).combo == "L2-A"
    assert [n for n, _ in g3.combinations(2, l0=False)] == [
        f"{lv}-{sc}" for lv in ("L1", "L2") for sc in "ABC"
    ]


def test_no_combination_fires_the_trigger():
    """Nothing passes both tests: the pilot-budget trigger (DM section 5 trigger 2) fires, with
    every row tried."""
    rows = [g3.judge(n, 181.0, 200.0, 0.0) for n, _ in g3.combinations(2)]
    with pytest.raises(g3.PilotBudgetTrigger, match="pilot-budget trigger") as e:
        g3.choose(rows)
    assert e.value.rows == tuple(rows)
    assert isinstance(e.value, g3.G3Refused)


def test_l1_drop_tie():
    """D T-11: the highest slot cost; a tie goes to the slug first in byte order."""
    assert g3.l1_drop({"adult": 20.0, "helena": 20.0, "jannis": 19.0}) == "adult"
    assert g3.l1_drop({"adult": 19.0, "helena": 20.0, "jannis": 20.0}) == "helena"
    assert g3.l1_drop({"jannis": 20.0, "helena": 20.0, "adult": 19.0}) == "helena"


def test_slot_cost_includes_the_truncation_extraction(tmp_path):
    """Ruling 1 (pr:2313-2318): a slot's cost is its 3 P and 5 S finals and its sweep points per
    cell (the P point's truncation extraction inside, as ``CellPlan`` prices it), continuations
    0 h. In scenario H the three costs differ only by that extraction, which puts jannis
    highest."""
    rates, pilots, et = _inputs()
    cells = [Cell.of(f"{s}__{b}") for s in H.TAB_SLOTS for b in H.BACKBONES]
    plans = cell_plans(rates, cells, pilots, eval_timing=et)
    by_slot = {s: [p for p in plans if p.cell_id.startswith(f"{s}__")] for s in H.TAB_SLOTS}
    for slot in H.TAB_SLOTS:
        assert g3.slot_cost(by_slot[slot], 2) == pytest.approx(H.slot_cost(slot, 2), abs=TOL)
    costs = {s: g3.slot_cost(by_slot[s], 2) for s in H.TAB_SLOTS}
    assert g3.l1_drop(costs) == "jannis"


# --------------------------------------------------------------------------- domains (D T-13)


def _grid(slots):
    return [f"{s}__{b}" for s in slots for b in H.BACKBONES]


def test_one_class_domains():
    """D T-13: the filed H2 predictions over the post-G3 grid cells. Under any L1 drop of the
    primaries no domain is one class, so H2 can score all 3; {adult, higgs} (both all-true) makes
    tab one class, so at most 2."""
    pred = load_predictions()
    rest = (*H.TS_SLOTS, "sc35b", "audiomnist")
    for drop in H.TAB_SLOTS:
        tab = [s for s in H.TAB_SLOTS if s != drop]
        assert g3.one_class_domains(_grid((*rest, *tab)), pred) == ()
    assert g3.one_class_domains(_grid((*rest, "adult", "higgs")), pred) == ("tab",)
    with pytest.raises(ValueError, match="no filed prediction"):
        g3.one_class_domains(["nosuch__b1"], pred)


def test_two_datasets_per_domain(tmp_path):
    """D section 1 item 17: every domain keeps >= 2 in-grid datasets, or G3 refuses. The walk
    records the longest measured epoch a grid run trains (05:618); an alternate's P1 rows that
    the grid does not use do not count."""
    g3.check_domains(_grid((*H.TS_SLOTS, "sc35", "audiomnist", "adult", "helena")))
    with pytest.raises(g3.G3Refused, match="audio"):
        g3.check_domains(_grid((*H.TS_SLOTS, "sc35", "adult", "helena")))
    with pytest.raises(g3.G3Refused, match="tab"):
        g3.check_domains(_grid((*H.TS_SLOTS, "sc35", "audiomnist", "higgs")))
    rates, _, _ = _inputs()
    r = _walk(tmp_path)
    # The longest epoch any grid run trains: the in-grid cells' two arms and the anchors' P, at
    # their micro-batch (an SC variant's row is sc35's, its upper bound).
    trained = [(c.split("__")[0], c.split("__")[1], arm)
               for c in H.grid_cell_ids("B")
               for arm in (("jepa",) if c in H.ANCHOR_CELLS else ("jepa", "sup"))]  # fmt: skip
    assert r.longest_epoch_s == max(rates.row(*k).epoch_s for k in trained)
    assert r.longest_epoch_s == rates.row("sc35", "b1", "jepa").epoch_s  # the 83-min timing run
    unused = dataclasses.replace(rates.rows[("adult", "b1", "jepa", 256)], kind="shape")
    scaled = dataclasses.replace(
        unused, epoch_s=1e5, proj_epoch_s=1e5, per_step_s=1e5 / unused.spe, val_s=0.0
    )
    rates2 = Rates(d=rates.d, rows={**rates.rows, ("aloi", "b1", "jepa", 256): scaled},
                   launch_s=rates.launch_s)  # fmt: skip
    assert _walk(tmp_path / "x", rates=rates2).longest_epoch_s == r.longest_epoch_s


def test_walk_cells_are_the_26_post_swap_pre_drop(tmp_path):
    """R19 / X3: 26 cells sorted by cell_id bytes, after the SC choice, before any drop; the L1
    drop's cells and the anchors are not in the grid; G-20's planned figures are the cost
    model's ``CellPlan``; anchors have no Arm S."""
    r = _walk(tmp_path, H.G2_DEBUG_5)  # L0-C: SC-C, nothing dropped
    ids = [c.cell_id for c in r.cells]
    assert len(ids) == 26 and ids == sorted(ids, key=str.encode)
    assert set(ids) == set(H.grid_cell_ids("C"))
    assert {c.cell_id for c in r.cells if not c.in_grid} == set(H.ANCHOR_CELLS)
    rates, pilots, et = _inputs(H.G2_DEBUG_5)
    plans = {p.cell_id: p for p in cell_plans(
        rates, [Cell.of(i) for i in ids], pilots, eval_timing=et)}  # fmt: skip
    for c in r.cells:
        p = plans[c.cell_id]
        assert (c.planned_gpu_h_P, c.planned_gpu_h_S, c.planned_sweep_point_h_P,
                c.planned_sweep_point_h_S, c.planned_eval_ckpt_h, c.planned_att_h) == (
            p.planned_gpu_h_P, p.planned_gpu_h_S, p.planned_sweep_point_h_P,
            p.planned_sweep_point_h_S, p.planned_eval_ckpt_h, p.planned_att_h)  # fmt: skip
        manifest = json.loads((REPO / "data/manifests" / f"{c.cell_id.split('__')[0]}.json")
                              .read_text(encoding="utf-8"))  # fmt: skip
        assert c.n_test == manifest["split_counts"]["test"]
        assert c.micro_batch_P == 256
        assert c.micro_batch_S == (0 if c.cell_id in H.ANCHOR_CELLS else 256)
    caps = {c.cell_id.split("__")[0]: c.epoch_cap for c in r.cells}
    assert caps == {"forda": 300, "elecdev": 300, "pendigits": 300, "sc35c": 80,
                    "audiomnist": 100, "adult": 160, "helena": 160, "jannis": 160,
                    "cifar100": 200}  # fmt: skip
    assert r.one_class_domains == () and r.h2_domains_max == 3


def test_walk_l1_choice_keeps_the_dropped_cells(tmp_path):
    """An L1 choice (enough reserve spent that every L0 combination fails (ii)): the dropped
    slot's cells stay among the 26, ``in_grid`` false; G-18's remaining phase smokes shrink with
    the grid (44 of P1's 50 shapes)."""
    ledger = H.write_ledger(tmp_path / "budget.csv")
    charge(ledger, run_id="p1-smoke", attempt=1, category="reserve/phase-smoke", wall_s=2.5 * 3600,
           cuda_gpu_s=0.0, start_utc="2026-11-19T00:00:00.000Z",
           end_utc="2026-11-19T01:00:00.000Z", outcome="done", code_commit="0" * 40)  # fmt: skip
    rates, pilots, et = _inputs()
    pin = H.T28_PINS["T-7"]["rows"]
    reserve = 240.0 - pin["L0-C"][1] + 1e-3  # L0-C, the cheapest L0 row, fails (ii) by 1e-3 h
    r = g3.walk(rates, pilots, load_predictions(), ledger, eval_timing=et, reserve_h=reserve)
    rows = {row.combo: row for row in r.rows}
    assert not any(rows[f"L0-{sc}"].passed for sc in "ABC") and not rows["L1-A"].passed
    assert r.choice == "L1-B" and r.dropped == "jannis" and r.sweep_points == 2
    assert rows["L1-B"].test_ii_h == pytest.approx(pin["L1-B"][1] + reserve, abs=TOL)
    out = {c.cell_id for c in r.cells if not c.in_grid}
    assert out == {*(f"jannis__{b}" for b in H.BACKBONES), *H.ANCHOR_CELLS}
    assert len(r.cells) == 26
    assert r.smoke_h == pytest.approx(2.5 * 44 / 50, abs=1e-12)
    assert r.one_class_domains == () and r.h2_domains_max == 3


def test_smoke_h_projects_p1s_phase_smoke(tmp_path):
    """G-18: the P2-P6 phase smokes (P2 18, P3 6, P4 6, P5 18, P6 2 shapes: 50 at L0, 44 at L1)
    at P1's measured smoke rate (its reserve/phase-smoke spend over its 50 shapes)."""
    assert g3.smoke_projection_h(2.5, 24) == pytest.approx(2.5)
    assert g3.smoke_projection_h(2.5, 21) == pytest.approx(2.5 * 44 / 50)
    assert g3.smoke_projection_h(0.0, 24) == 0.0
    assert _walk(tmp_path).smoke_h == 0.0  # scenario H spent no phase smoke


# --------------------------------------------------------------------------- TAB ID


def _tab_kw(**over):
    rates, _, _ = _inputs()
    kw = {
        "rates": rates,
        "peaks_gib": {"adult": 1.2},
        "crashes": {},
        "caps": {"adult": 160},
        "ooms": frozenset(),
        "l2c": lambda slot: True,
    }
    return {**kw, **over}


def test_tab_id_clauses():
    """D section 1 item 13 (05:637-679; pr:2227-2249): one synthetic slot per infeasibility
    reason, and a feasible one."""
    ok = g3.tab_id("adult", **_tab_kw())
    assert ok == g3.TabCheck("adult", True, "ok")
    cases = {
        "budget_l2c": _tab_kw(l2c=lambda slot: False),
        "time_cap_lt_50": _tab_kw(caps={"adult": 49}),
        "peak_gt_3.3gib": _tab_kw(peaks_gib={"adult": 3.4}),
        "oom_mb64": _tab_kw(ooms=frozenset({"adult"})),
        "crash_recurs": _tab_kw(crashes={"adult": 2}),
    }
    for reason, kw in cases.items():
        assert g3.tab_id("adult", **kw) == g3.TabCheck("adult", False, reason), reason
    assert g3.tab_id("adult", **_tab_kw(caps={"adult": None})).reason == "time_cap_lt_50"
    assert g3.tab_id("adult", **_tab_kw(caps={"adult": 50})).reason == "ok"
    assert g3.tab_id("adult", **_tab_kw(peaks_gib={"adult": 3.3})).reason == "ok"
    assert g3.tab_id("adult", **_tab_kw(crashes={"adult": 1})).reason == "ok"  # one re-run
    # The L2-C clause is priced only once the measured clauses pass.
    seen = []
    g3.tab_id("adult", **_tab_kw(caps={"adult": 49}, l2c=seen.append))
    assert seen == []
    with pytest.raises(ValueError, match="no P1 rate"):
        g3.tab_id("higgs", **_tab_kw())


def test_tab_replacement_order():
    """Replacements are higgs, then aloi; none feasible -> the primary is L1's drop; a second
    infeasible primary with no alternate left -> fewer than 2 tabular rows -> trigger."""
    T = g3.TabCheck
    prim = [T("adult", True, "ok"), T("helena", False, "budget_l2c"), T("jannis", True, "ok")]
    both = {"aloi": T("aloi", True, "ok"), "higgs": T("higgs", True, "ok")}
    assert g3.tab_replacements(prim, both) == ({"helena": "higgs"}, None, False)
    only_aloi = {"higgs": T("higgs", False, "peak_gt_3.3gib"), "aloi": T("aloi", True, "ok")}
    assert g3.tab_replacements(prim, only_aloi) == ({"helena": "aloi"}, None, False)
    none = {"higgs": T("higgs", False, "oom_mb64"), "aloi": T("aloi", False, "crash_recurs")}
    assert g3.tab_replacements(prim, none) == ({}, "helena", False)
    two = [T("adult", False, "time_cap_lt_50"), prim[1], prim[2]]
    assert g3.tab_replacements(two, both) == ({"adult": "higgs", "helena": "aloi"}, None, False)
    assert g3.tab_replacements(two, only_aloi) == ({"adult": "aloi"}, "helena", False)
    assert g3.tab_replacements(two, none) == ({}, "adult", True)
    assert g3.tab_replacements(prim[::2] + [prim[1]], {}) == ({}, "helena", False)


def _costly_jannis(pilots):
    """jannis's S pilot censored at 2x the wall/cuda: its Arm S runs cost cap_S_proj_wall x 2,
    so L2-C with jannis and the cheapest other primary fails (i) (194.2 > 180)."""
    p = pilots["jannis"]
    return {**pilots, "jannis": dataclasses.replace(
        p, stopped_by="epoch_cap", censored=True, wall_per_cuda=p.wall_per_cuda * 2)}  # fmt: skip


def _with_alternate(rates, pilots, alt, like="adult"):
    """``alt`` measured with ``like``'s rates and pilot (the cost model reads ``alt``'s own split
    counts from its manifest)."""
    rows = {**rates.rows}
    rows.update({(alt, b, a, mb): r for (s, b, a, mb), r in rates.rows.items() if s == like})
    pil = {**pilots, alt: dataclasses.replace(pilots[like], slot=alt)}
    return Rates(d=rates.d, rows=rows, launch_s=rates.launch_s), pil


def test_walk_tab_swap(tmp_path):
    """A primary infeasible by the L2-C clause: with no alternate measured G3 asks for higgs's
    P1 treatment (RD-D7); with higgs measured it is swapped in (amendment 1)."""
    rates, pilots, _ = _inputs()
    pilots = _costly_jannis(pilots)
    with pytest.raises(g3.AlternateNeeded, match="gen_configs --phase p1c --alternate higgs"):
        _walk(tmp_path, rates=rates, pilots=pilots)
    rates2, pilots2 = _with_alternate(rates, pilots, "higgs")
    r = _walk(tmp_path / "x", rates=rates2, pilots=pilots2)
    assert [(t.slot, t.reason) for t in r.tab] == [
        ("adult", "ok"), ("helena", "ok"), ("jannis", "budget_l2c"), ("higgs", "ok")]  # fmt: skip
    assert r.swaps["jannis"] == "higgs" and set(r.swaps) <= {"jannis", "sc35"}
    ids = {c.cell_id for c in r.cells}
    assert {f"higgs__{b}" for b in H.BACKBONES} <= ids and not any(
        i.startswith("jannis__") for i in ids
    )
    assert len(ids) == 26 and set(r.caps) == {"adult", "helena", "higgs"}
    # An alternate measured without its S pilot (p1c's second step) is not priced either.
    del pilots2["higgs"]
    with pytest.raises(g3.AlternateNeeded, match="--tab-caps"):
        _walk(tmp_path / "y", rates=rates2, pilots=pilots2)


def test_walk_tab_drop_is_the_l1_drop(tmp_path):
    """No feasible alternate: the infeasible primary is dropped, the drop is L1's, and the walk
    starts at L1 (no L0 row exists)."""
    rates, pilots, _ = _inputs()
    pilots = _costly_jannis(pilots)
    for alt in ("higgs", "aloi"):
        rates, pilots = _with_alternate(rates, pilots, alt)
    over = {(s, b, a, mb): dataclasses.replace(r, peak_vram_bytes=int(3.5 * GIB))
            for (s, b, a, mb), r in rates.rows.items() if s in ("higgs", "aloi")}  # fmt: skip
    rows = {k: dataclasses.replace(r, peak_vram_bytes=GIB) for k, r in rates.rows.items()}
    rows.update(over)
    for (s, b, a, _), r in over.items():  # measured at 64 too, still over the envelope
        rows[(s, b, a, 64)] = r
    rates = Rates(d=rates.d, rows=rows, launch_s=rates.launch_s)
    r = _walk(tmp_path, rates=rates, pilots=pilots)
    assert [(t.slot, t.reason) for t in r.tab][2:] == [
        ("jannis", "budget_l2c"), ("higgs", "peak_gt_3.3gib"), ("aloi", "peak_gt_3.3gib")]  # fmt: skip
    assert r.dropped == "jannis" and r.choice.startswith("L1-")
    assert r.rows[0].combo == "L1-A"
    assert "jannis" not in r.swaps
    out = {c.cell_id for c in r.cells if not c.in_grid}
    assert out == {*(f"jannis__{b}" for b in H.BACKBONES), *H.ANCHOR_CELLS}


def test_micro_batch_none_needs_m4(tmp_path):
    """X6 / G-9: a key with no micro-batch within 3.3 GiB halts G3 with "M4 needed", naming the
    p1mb tool and the next micro-batch down; at 64 already, a tabular slot is TAB-infeasible."""
    rates, pilots, _ = _inputs()
    rows = {k: dataclasses.replace(r, peak_vram_bytes=GIB) for k, r in rates.rows.items()}
    key = ("forda", "b2", "jepa", 256)
    rows[key] = dataclasses.replace(rows[key], peak_vram_bytes=int(3.4 * GIB))
    hot = Rates(d=rates.d, rows=rows, launch_s=rates.launch_s)
    with pytest.raises(
        g3.MicroBatchNeeded,
        match=r"M4 needed: .*gen_configs --phase p1mb --retry p1-forda-b2-jepa-s0-shape:128",
    ):
        _walk(tmp_path, rates=hot, pilots=pilots)
    rows[("forda", "b2", "jepa", 128)] = rows[key]
    hot = Rates(d=rates.d, rows=rows, launch_s=rates.launch_s)
    with pytest.raises(g3.MicroBatchNeeded, match="p1-forda-b2-jepa-s0-shape:64"):
        _walk(tmp_path / "x", rates=hot, pilots=pilots)
    timing = ("helena", "b1", "jepa", 256)
    rows = {k: dataclasses.replace(r, peak_vram_bytes=GIB) for k, r in rates.rows.items()}
    rows[timing] = dataclasses.replace(rows[timing], peak_vram_bytes=int(3.4 * GIB))
    hot = Rates(d=rates.d, rows=rows, launch_s=rates.launch_s)
    with pytest.raises(g3.MicroBatchNeeded, match="--retry p1-helena-b1-jepa-s0:128"):
        _walk(tmp_path / "y", rates=hot, pilots=pilots)


# --------------------------------------------------------------------------- g3.json


def test_read_g3_round_trip(tmp_path):
    """``read_g3`` is the exact inverse of ``write_g3``'s g3.json: every field, the 26 cells and
    their six planned figures bitwise; the outputs are never overwritten."""
    r = _walk(tmp_path, H.G2_DEBUG_5)
    inp = tmp_path / "budget.csv"
    ref = [{"slot": "forda", "backbone": "b1", "arm": "jepa", "micro_batch": "256",
            "img_per_s": "1234.5", "n_epochs": "25", "source": "timing"}]  # fmt: skip
    out = tmp_path / "results"
    paths = g3.write_g3(r, out_dir=out, inputs=[inp], throughput_ref=ref)
    assert paths == [out / "throughput_ref.csv", out / "g3/inputs.sha256", out / "g3/g3.json"]
    back = g3.read_g3(out / "g3/g3.json")
    assert back == r
    assert isinstance(back.swaps, MappingProxyType) and isinstance(back.cells, tuple)
    for a, b in zip(back.cells, r.cells, strict=True):
        for f in ("planned_gpu_h_P", "planned_gpu_h_S", "planned_sweep_point_h_P",
                  "planned_sweep_point_h_S", "planned_eval_ckpt_h", "planned_att_h"):  # fmt: skip
            assert getattr(a, f).hex() == getattr(b, f).hex()
    for a, b in zip(back.rows, r.rows, strict=True):
        assert (a.test_i_h.hex(), a.test_ii_h.hex()) == (b.test_i_h.hex(), b.test_ii_h.hex())
    lines = (out / "g3/inputs.sha256").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and lines[0].endswith(f"  {inp}")
    assert (out / "throughput_ref.csv").read_text(encoding="utf-8").splitlines() == [
        "slot,backbone,arm,micro_batch,img_per_s,n_epochs,source",
        "forda,b1,jepa,256,1234.5,25,timing",
    ]
    # Identical bytes again: nothing is rewritten; different bytes: refused, nothing written.
    before = {p: p.stat().st_mtime_ns for p in paths}
    assert g3.write_g3(r, out_dir=out, inputs=[inp], throughput_ref=ref) == paths
    assert {p: p.stat().st_mtime_ns for p in paths} == before
    other = dataclasses.replace(r, smoke_h=r.smoke_h + 1.0)
    with pytest.raises(g3.G3Refused, match="never overwrites"):
        g3.write_g3(other, out_dir=out, inputs=[inp], throughput_ref=ref)
    assert g3.read_g3(out / "g3/g3.json") == r
    bad = json.loads((out / "g3/g3.json").read_text(encoding="utf-8"))
    bad["extra"] = 1
    (tmp_path / "bad.json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="extra"):
        g3.read_g3(tmp_path / "bad.json")


# --------------------------------------------------------------------------- P1 completeness


def _status(runs_root: Path, run_id: str, state: str, causes: tuple[str, ...] = ()) -> None:
    d = runs_root / run_id
    d.mkdir(parents=True, exist_ok=True)
    history = [{"attempt": k, "cause": c} for k, c in enumerate(causes, 1)]
    atomic_write_json(d / "status.json", {"run_id": run_id, "state": state, "history": history})


def test_p1_pending_mb_supersession(tmp_path):
    """Ruling 2 (D G-10): a base run superseded by a done -mbN retry is covered, and so is a
    -mb128 superseded by a -mb64; a retry not yet done covers nothing."""
    runs, q = tmp_path / "runs", tmp_path / "queues"
    q.mkdir()
    a = "p1-adult-b2-jepa-s0-shape"
    s = "p1-forda-b3-sup-s0-shape"
    p1a = write_queue_file(q / "p1a.csv", [(a, "row1/shape"), (s, "row1/shape")])
    p1mb = write_queue_file(q / "p1mb.csv", [(f"{a}-mb128", "row1/shape"),
                                              (f"{s}-mb128", "row1/shape"),
                                              (f"{s}-mb64", "row1/shape")])  # fmt: skip
    for rid in (a, s, f"{s}-mb128"):
        _status(runs, rid, "failed", ("oom",))
    set_state(runs, f"{a}-mb128", "done")
    set_state(runs, f"{s}-mb64", "done")
    assert g3.p1_pending(runs, [p1a, p1mb]) == []
    set_state(runs, f"{s}-mb64", "running")
    assert g3.p1_pending(runs, [p1a, p1mb]) == [s, f"{s}-mb128", f"{s}-mb64"]
    assert g3.p1_pending(runs, [p1a]) == [a, s]  # a retry counts only from a queue G3 reads


def test_p1_pending_tab_terminal(tmp_path):
    """A tabular slot's timing or shape run that failed TAB ID's way (a crash recurring on its one
    re-run; OOM at micro-batch 64) is settled by cause; any other failure stays pending."""
    runs, q = tmp_path / "runs", tmp_path / "queues"
    q.mkdir()
    crash, oom = "p1-helena-b1-jepa-s0", "p1-jannis-b3-sup-s0-shape"
    ts_crash, once = "p1-forda-b1-jepa-s0", "p1-adult-b2-sup-s0-shape"
    rows = [(r, "row1/timing") for r in (crash, oom, ts_crash, once)]
    p1a = write_queue_file(q / "p1a.csv", rows)
    p1mb = write_queue_file(q / "p1mb.csv", [(f"{oom}-mb128", "row1/shape"),
                                              (f"{oom}-mb64", "row1/shape")])  # fmt: skip
    _status(runs, crash, "failed", ("crash", "crash"))
    _status(runs, ts_crash, "failed", ("crash", "crash"))
    _status(runs, once, "failed", ("crash", "oom"))
    for rid in (oom, f"{oom}-mb128", f"{oom}-mb64"):
        _status(runs, rid, "failed", ("oom",))
    assert g3.p1_pending(runs, [p1a, p1mb]) == [ts_crash, once]
    crashes, ooms = g3.tab_failures(runs, [p1a, p1mb])
    assert dict(crashes) == {"helena": 2, "adult": 1}
    assert ooms == frozenset({"jannis"})


# --------------------------------------------------------------------------- the tool


def _tool():
    spec = importlib.util.spec_from_file_location("tool_g3", REPO / "tools" / "g3.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G2_PASS = """# Gate ledger

## Entry 7 — G2: the smoke pair (2026-11-20)

- **Event:** G2, the smoke-pair gate (05:567-608).
- **Outcome:** pass. Both slopes and counts order as pre-registered.
"""


def _tool_root(tmp_path, *, d=0.9, ledger=G2_PASS, done=True, muhi_slope=0.5):
    """A minimal G3 tree: one queue (the smoke pair, done), the gate ledger, a passing smoke pair,
    the thermal baseline and scenario H's ledger rows."""
    root, runs = tmp_path / "root", tmp_path / "runs"
    (root / "configs/queues").mkdir(parents=True)
    (root / "results/p1").mkdir(parents=True)
    write_queue_file(root / "configs/queues/p1a.csv", [(MULO, "row2/smoke-pair"),
                                                        (MUHI, "row2/smoke-pair")])  # fmt: skip
    smoke_dir(runs, MULO, slope=0.1, count=3)
    smoke_dir(runs, MUHI, slope=muhi_slope, count=12)
    if done:
        set_state(runs, MULO, "done")
        set_state(runs, MUHI, "done")
    (root / "results/gate-ledger.md").write_text(ledger, encoding="utf-8")
    atomic_write_json(root / "results/p1/thermal_baseline.json", {"D": d})
    H.write_ledger(root / "results/budget.csv")
    return root, runs


REF = [{"slot": "forda", "backbone": "b1", "arm": "jepa", "micro_batch": "256",
        "img_per_s": "1000.0", "n_epochs": "25", "source": "timing"}]  # fmt: skip


def _seam(tool, monkeypatch, calls, *, rates=None):
    """The tool's disk reader replaced by scenario H's inputs (the cost model's own tests cover
    ``Rates.load`` on real run directories)."""
    r0, pilots, et = _inputs()

    def load_inputs(root, runs_root, d, queues):
        calls.append(d)
        return tool.Inputs(
            rates=r0 if rates is None else rates,
            pilots=pilots,
            eval_timing=et,
            crashes={},
            ooms=frozenset(),
            paths=(root / "results/budget.csv",),
            throughput_ref=REF,
        )

    monkeypatch.setattr(tool, "load_inputs", load_inputs)


def _run(tool, root, runs, capsys):
    code = tool.main(["--root", str(root), "--runs-root", str(runs)])
    out, err = capsys.readouterr()
    return code, out, err


def test_tool_writes_g3(tmp_path, monkeypatch, capsys):
    tool, calls = _tool(), []
    root, runs = _tool_root(tmp_path)
    _seam(tool, monkeypatch, calls)
    code, out, err = _run(tool, root, runs, capsys)
    assert code == 0, err
    r = g3.read_g3(root / "results/g3/g3.json")
    assert r.choice == "L0-B" and calls == [0.9]
    assert "L0-B" in out and "< 0.85" not in out
    assert (root / "results/throughput_ref.csv").is_file()
    assert (root / "results/g3/inputs.sha256").is_file()


def test_tool_refusals(tmp_path, monkeypatch, capsys):
    """Incomplete P1, no G2 entry, an existing output, and a micro-batch that needs M4."""
    tool, calls = _tool(), []
    _seam(tool, monkeypatch, calls)

    root, runs = _tool_root(tmp_path / "a", done=False)
    code, _, err = _run(tool, root, runs, capsys)
    assert code == 1 and "P1 is not complete" in err and MULO in err

    root, runs = _tool_root(tmp_path / "b", ledger="# Gate ledger\n")
    code, _, err = _run(tool, root, runs, capsys)
    assert code == 1 and "G2" in err

    failed = G2_PASS.replace("pass. Both", "fail. Neither")
    root, runs = _tool_root(tmp_path / "c", ledger=failed)
    code, _, err = _run(tool, root, runs, capsys)
    assert code == 1 and "G2" in err

    proceed = G2_PASS.replace("pass. Both", "ruled: proceed, recorded as failed. Neither")
    root, runs = _tool_root(tmp_path / "d", ledger=proceed)
    assert _run(tool, root, runs, capsys)[0] == 0

    # The ledger says pass but the smoke pair does not: refused.
    root, runs = _tool_root(tmp_path / "e", muhi_slope=0.05)
    code, _, err = _run(tool, root, runs, capsys)
    assert code == 1 and "g2_verdict" in err

    root, runs = _tool_root(tmp_path / "f")
    (root / "results/g3").mkdir()
    (root / "results/g3/g3.json").write_text("{}\n", encoding="utf-8")
    code, _, err = _run(tool, root, runs, capsys)
    assert code == 1 and "never overwrites" in err
    assert (root / "results/g3/g3.json").read_text(encoding="utf-8") == "{}\n"
    assert not (root / "results/throughput_ref.csv").exists()

    rates, _, _ = _inputs()
    rows = {k: dataclasses.replace(r, peak_vram_bytes=GIB) for k, r in rates.rows.items()}
    key = ("forda", "b2", "jepa", 256)
    rows[key] = dataclasses.replace(rows[key], peak_vram_bytes=int(3.4 * GIB))
    _seam(tool, monkeypatch, calls, rates=Rates(d=1.0, rows=rows, launch_s=rates.launch_s))
    root, runs = _tool_root(tmp_path / "g")
    code, _, err = _run(tool, root, runs, capsys)
    assert code == 1 and "M4 needed" in err
    assert "gen_configs --phase p1mb --retry p1-forda-b2-jepa-s0-shape:128" in err
    assert not (root / "results/g3").exists()


def test_d_below_085_reported_not_applied(tmp_path, monkeypatch, capsys):
    """X8 (C G-13): D < 0.85 at G3 is printed for the user, and not applied to the throughput
    reference, which keeps the raw pilot img/s; the projections divide by D as always."""
    tool, calls = _tool(), []
    root, runs = _tool_root(tmp_path, d=0.8)
    _seam(tool, monkeypatch, calls)
    code, out, err = _run(tool, root, runs, capsys)
    assert code == 0, err
    assert "D = 0.8 < 0.85" in out and "not applied" in out
    assert calls == [0.8]
    lines = (root / "results/throughput_ref.csv").read_text(encoding="utf-8").splitlines()
    assert lines[1] == "forda,b1,jepa,256,1000.0,25,timing"
    root2, runs2 = _tool_root(tmp_path / "null", d=None)
    code, _, err = _run(tool, root2, runs2, capsys)
    assert code == 1 and "D" in err


def test_tool_pilots_follow_mb_retry(tmp_path):
    """Ruling 2: a slot's S pilot is its done run, the base or the -mbN retry that superseded
    it."""
    tool = _tool()
    runs = tmp_path / "runs"
    walls, gpus = [10.0] * 30, [8.0] * 30
    s_pilot_dir(runs, "p1-adult-b1-sup-s0", stopped_by="plateau", walls=walls, gpus=gpus,
                best_epoch=20)  # fmt: skip
    _status(runs, "p1-adult-b1-sup-s0", "failed", ("oom",))
    s_pilot_dir(runs, "p1-adult-b1-sup-s0-mb128", stopped_by="plateau", walls=[12.0] * 30,
                gpus=gpus, best_epoch=20)  # fmt: skip
    set_state(runs, "p1-adult-b1-sup-s0-mb128", "done")
    s_pilot_dir(runs, "p1-helena-b1-sup-s0", stopped_by="plateau", walls=walls, gpus=gpus,
                best_epoch=20)  # fmt: skip
    set_state(runs, "p1-helena-b1-sup-s0", "done")
    pilots, dirs = tool.load_pilots(runs, ("adult", "helena"))
    assert pilots["adult"].epoch_wall_s[0] == 12.0 and pilots["helena"].epoch_wall_s[0] == 10.0
    assert [d.name for d in dirs] == ["p1-adult-b1-sup-s0-mb128", "p1-helena-b1-sup-s0"]
    with pytest.raises(g3.G3Refused, match="jannis"):
        tool.load_pilots(runs, ("jannis",))


def test_g2_ledger_outcome(tmp_path):
    p = tmp_path / "ledger.md"
    p.write_text(G2_PASS, encoding="utf-8")
    assert g3.g2_ledger_outcome(p) == "pass"
    later = G2_PASS + G2_PASS.split("\n", 2)[2].replace("Entry 7", "Entry 8").replace(
        "pass. Both", "ruled: proceed, recorded as failed. The user"
    )
    p.write_text(later, encoding="utf-8")
    assert g3.g2_ledger_outcome(p) == "proceed, recorded as failed"  # the last G2 entry
    p.write_text(G2_PASS.replace("**Event:** G2", "**Event:** G3"), encoding="utf-8")
    with pytest.raises(g3.G3Refused, match="no G2 entry"):
        g3.g2_ledger_outcome(p)
