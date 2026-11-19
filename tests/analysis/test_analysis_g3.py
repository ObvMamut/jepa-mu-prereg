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
import math
import shutil
from pathlib import Path
from types import MappingProxyType

import pytest
from fixtures import g3_scenario_h as H
from fixtures.p1_runs import (
    MUHI,
    MULO,
    REPO,
    launch_ledger,
    log_row,
    s_pilot_dir,
    set_state,
    shape_run,
    smoke_dir,
    timing_run,
    write_log,
    write_queue_file,
)

from jepa_mu.analysis import g3, g3_cost
from jepa_mu.analysis.frozen import load_predictions
from jepa_mu.analysis.g3_cost import Cell, Combo, Rates, allin_h, cell_plans, n_probed, sweep_h
from jepa_mu.analysis.p1 import GIB, p1_rates
from jepa_mu.runner.budget import charge
from jepa_mu.runner.p1 import P1_SLOTS, SHAPE_COMBOS, steps_per_epoch
from jepa_mu.runner.plan import GRID_ANCHORS, parse_run_id
from jepa_mu.runner.queue import read_queue
from jepa_mu.runner.throughput import REF_COLUMNS as RUNNER_REF_COLUMNS
from jepa_mu.runner.throughput import _read_table
from jepa_mu.utils.log import atomic_write_json

TOL = 1e-9  # GPU-h: the walk and the oracle are two derivations of the same arithmetic


def _inputs(v=H.CENTRAL):
    rates, _, pilots, eval_timing = H.model_inputs("A", v)
    return rates, dict(pilots), eval_timing


def _spend(ledger, category, hours, run_id="p1-reserve"):
    """``hours`` GPU-h of ``category`` charged to ``ledger``."""
    charge(ledger, run_id=run_id, attempt=1, category=category, wall_s=hours * 3600,
           cuda_gpu_s=0.0, start_utc="2026-11-19T00:00:00.000Z",
           end_utc="2026-11-19T01:00:00.000Z", outcome="done", code_commit="0" * 40)  # fmt: skip
    return ledger


def _walk(tmp_path, v=H.CENTRAL, *, rates=None, pilots=None, reserve_h=0.0, **kw):
    """The walk on scenario H's inputs and ledger; ``reserve_h`` GPU-h of reserve/lost are spent
    in that ledger first (test (ii) reads the reserve from the ledger: R-T28b)."""
    r0, p0, eval_timing = _inputs(v)
    tmp_path.mkdir(parents=True, exist_ok=True)
    ledger = H.write_ledger(tmp_path / "budget.csv", v)
    if reserve_h:
        _spend(ledger, "reserve/lost", reserve_h)
    return g3.walk(
        r0 if rates is None else rates,
        p0 if pilots is None else pilots,
        load_predictions(),
        ledger,
        eval_timing=eval_timing,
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
    # R-X11: the gate-3 SC record, against the oracle's cell-by-cell block (not a difference)
    sc = pin["sc"]
    assert r.sc.candidate == sc["candidate"] == g3.SC_SLUG[r.choice.split("-")[1]]
    assert list(r.sc.s_per_epoch) == list(sc["s_per_epoch"])
    for key, s in sc["s_per_epoch"].items():
        assert r.sc.s_per_epoch[key] == pytest.approx(s, abs=TOL), key
    assert r.sc.s_priced_by == sc["s_priced_by"]
    assert r.sc.block_h == pytest.approx(sc["block_h"], abs=TOL)
    assert r.sc.test_i_h == pytest.approx(sc["test_i_h"], abs=TOL)
    assert r.sc.grid_total_h == pytest.approx(sc["grid_total_h"], abs=TOL)
    assert (r.sc.test_i_h, r.sc.grid_total_h) == (chosen.test_i_h, chosen.test_ii_h)  # as judged


# --------------------------------------------------------------------------- the walk (D T-7)


def test_walk_scenario_h(tmp_path):
    """D T-7, re-pinned (R-T18a-e): L0-B 178.607 / 207.024 (headroom 1.393 / 32.976); L1 drops
    jannis by slot cost (R-T28c's marginal all-in); L2-x = L1-x because L0-A's 3-point sweep
    (50.94 h) puts the 2-point grid everywhere."""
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
    # R-X11, the gate-3 SC record (pr:2174-2177): SC-B; its s/epoch is RD-D2's (165/331 of sc35's
    # steps plus the full validation: P 165 s x (165/331 + 0.21), S 28.8 s x (165/331 + 0.04));
    # its block costs 36.762 h; the re-budgeted whole-grid total is L0-B's (i) 178.607 h and
    # (ii) 207.024 h as judged (pr:2157-2161).
    assert r.sc.candidate == "sc35b" and r.sc.s_priced_by == "epoch"
    assert {k: round(s, 3) for k, s in r.sc.s_per_epoch.items()} == {
        f"{b}/{arm}": {"jepa": 116.901, "sup": 15.508}[arm] for b in H.BACKBONES for arm in g3.ARMS
    }
    assert r.sc.block_h == pytest.approx(36.762, abs=5e-4)
    assert (r.sc.test_i_h, r.sc.grid_total_h) == pytest.approx((178.607, 207.024), abs=5e-4)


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


# ------------------------------------------------- the user page's derived figures (R-T25b)

SUP_TIME_FIELDS = ("epoch_s", "proj_epoch_s", "cuda_epoch_s", "per_step_s", "val_s", "snap_s",
                   "ckpt_s")  # fmt: skip


def _launch(rates: Rates, launch_s: float) -> Rates:
    return Rates(d=rates.d, rows=rates.rows, launch_s=launch_s)


def _b23_sup_scaled(rates: Rates, f: float) -> Rates:
    """Every time of the b2 and b3 Arm S rows times ``f``. ``Variant.m_b`` scales Arm P only, so
    this is the register's mB applied to both arms (ledger, Task 18 review)."""
    rows = dict(rates.rows)
    for key, row in rates.rows.items():
        if key[2] == "sup" and key[1] in ("b2", "b3"):
            rows[key] = dataclasses.replace(
                row, **{n: getattr(row, n) * f for n in SUP_TIME_FIELDS}
            )
    return Rates(d=rates.d, rows=rows, launch_s=rates.launch_s)


def test_user_page_budget_figures(tmp_path):
    """R-T25b: the figures that ``docs/superpowers/phase3-user-review.md`` §1 derives from
    scenario H beyond the D T-7/T-8/T-21 pins, so a change to the cost model breaks this test
    rather than silently staling the page.

    * The launch tipping point: L0-B passes test (i) iff the mean launch overhead is <= 56.08 s
      per child (bisection on L0-B's (i), 0.01 s). (i) moves 0.075 h per second of launch, 270
      children (198 finals and anchor runs, 72 Arm R runs), so debugging and launch share the one
      1.393 h margin. At 15 s, the low end of digest A's 15-60 s range, the headroom is 3.08 h;
      at 60 s L0-B fails (180.294) and the walk takes L0-C (168.959 / 195.206).
    * B2/B3 1.25x on both arms: L0-C fails (i) at 182.915 and the walk takes L1-B, 176.578 /
      202.209, dropping jannis.
    * P2 (the 9 time-series cells) at L0-B: finals 16.925 + sweep points 3.611 + row 13's GPU
      stage 1.322 = 21.858 GPU-h. The five phases' splits rebuild the walk's matrix and sweeps,
      so with P1's 15.6 h they give L0-B's (ii), 207.024.
    * The Arm S sweep points' over-projection: priced at 0.25 x cap_S_proj_wall, whose wall/cuda
      ratio includes per-epoch validation that a sweep point does not run (the fixture's pilot
      wall is exactly gpu x (1 + S_VAL), so the validation-free ratio is 1). 0.643 h at L0-B:
      0.423 h on the non-SC cells, 0.220 h on SC-B's, where R-T18b's variant ratio makes the
      full-split validation a larger share."""
    rates, combo, pilots, et = H.model_inputs("B")
    ledger = H.write_ledger(tmp_path / "budget.csv")

    def l0b_i(launch_s: float) -> float:
        matrix = g3_cost.matrix_h(combo, _launch(rates, launch_s), pilots, eval_timing=et)
        return g3_cost.test_i(ledger, matrix)

    assert l0b_i(H.LAUNCH_S) == pytest.approx(178.607, abs=5e-4)
    slope = (l0b_i(60.0) - l0b_i(H.LAUNCH_S)) / (60.0 - H.LAUNCH_S)
    assert slope == pytest.approx(270 / 3600, abs=1e-9)  # 0.075 h of (i) per second of launch
    assert g3.TEST_I_H - l0b_i(15.0) == pytest.approx(3.08, abs=5e-3)  # digest A's range: 15 s
    lo, hi = H.LAUNCH_S, 60.0
    assert l0b_i(lo) <= g3.TEST_I_H < l0b_i(hi)
    for _ in range(20):
        if hi - lo <= 0.005:
            break
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if l0b_i(mid) <= g3.TEST_I_H else (lo, mid)
    assert hi - lo <= 0.005
    assert (lo + hi) / 2 == pytest.approx(56.08, abs=0.01)
    at60 = _walk(tmp_path / "w60", rates=_launch(_inputs()[0], 60.0))
    rows = {row.combo: row for row in at60.rows}
    assert rows["L0-B"].test_i_h == pytest.approx(180.294, abs=5e-4) and not rows["L0-B"].passed
    assert (rows["L0-C"].test_i_h, rows["L0-C"].test_ii_h) == pytest.approx(
        (168.959, 195.206), abs=5e-4
    )
    assert at60.choice == "L0-C"

    scaled = _b23_sup_scaled(_inputs(H.B23_125)[0], 1.25)
    both = _walk(tmp_path / "both", H.B23_125, rates=scaled)
    rows = {row.combo: row for row in both.rows}
    assert rows["L0-C"].test_i_h == pytest.approx(182.915, abs=5e-4) and not rows["L0-C"].passed
    assert both.choice == "L1-B" and both.dropped == "jannis"
    assert (rows["L1-B"].test_i_h, rows["L1-B"].test_ii_h) == pytest.approx(
        (176.578, 202.209), abs=5e-4
    )

    plans = cell_plans(rates, combo.cells, pilots, eval_timing=et)
    phases = {"p2": H.TS_SLOTS, "p3": ("audiomnist",), "p4": ("sc35b",), "p5": H.TAB_SLOTS,
              "p6": ("cifar100",)}  # fmt: skip
    split = {}
    for phase, slots in phases.items():
        pairs = [(c, p) for c, p in zip(combo.cells, plans, strict=True) if c.dataset in slots]
        finals = sum(3 * p.planned_gpu_h_P + 5 * p.planned_gpu_h_S for _, p in pairs)
        points = sweep_h([p for _, p in pairs], combo.points)
        row13 = sum(n_probed(c) * p.planned_eval_ckpt_h + p.planned_att_h for c, p in pairs)
        split[phase] = (finals, points, row13)
    assert sum(len([c for c in combo.cells if c.dataset in s]) for s in phases.values()) == 26
    assert split["p2"] == pytest.approx((16.925, 3.611, 1.322), abs=5e-4)
    assert sum(split["p2"]) == pytest.approx(21.858, abs=5e-4)
    matrix = g3_cost.matrix_h(combo, rates, pilots, eval_timing=et)
    assert sum(f + r for f, _, r in split.values()) + g3_cost.row14_h()[0] == pytest.approx(
        matrix, abs=1e-9
    )
    assert sum(s for _, s, _ in split.values()) == pytest.approx(sweep_h(plans, 2), abs=1e-9)
    p1_h = sum(h for _, h in H.LEDGER_H)
    assert p1_h == pytest.approx(15.6, abs=1e-9)
    assert sum(map(sum, split.values())) + p1_h == pytest.approx(207.024, abs=5e-4)

    over = {"sc35b": 0.0, "other": 0.0}
    for c, p in zip(combo.cells, plans, strict=True):
        if c.is_anchor:
            continue
        cap = g3_cost.p_epochs(rates, c)
        pilot = g3_cost.pilot_for(pilots, c)
        ratio = (
            g3_cost.cap_s_proj_wall_h(rates, c, pilot, cap)
            * 3600
            / g3_cost.cap_s_proj_gpu_s(rates, c, cap)
        )
        point_h = p.planned_sweep_point_h_S - rates.launch_s / 3600
        over["sc35b" if c.dataset == "sc35b" else "other"] += (
            combo.points * point_h * (1 - 1 / ratio)
        )
    assert (over["other"], over["sc35b"]) == pytest.approx((0.423, 0.220), abs=5e-4)
    assert sum(over.values()) == pytest.approx(0.643, abs=5e-4)


def test_walk_reserve_enters_ii_only(tmp_path):
    """RD-D3 / R-T28b: test (ii) is ``g3_cost.test_ii``, which reads the reserve spent before G3
    from the ledger; it is in (ii), never in (i), and the walk takes no reserve argument."""
    base = _walk(tmp_path)
    more = _walk(tmp_path / "x", reserve_h=12.5)
    by = {row.combo: row for row in more.rows}
    for row in base.rows:
        assert by[row.combo].test_i_h == row.test_i_h
        assert by[row.combo].test_ii_h == pytest.approx(row.test_ii_h + 12.5, abs=1e-12)
    assert more.smoke_h == base.smoke_h  # reserve/lost is not P1's phase smoke
    assert "reserve_h" not in g3.walk.__code__.co_varnames


def test_sc_record_total_is_test_ii_as_judged(tmp_path):
    """R-X11b: the re-budgeted whole-grid total is the two-threshold test (pr:2157-2161), so the
    SC record holds the chosen row's (i) and (ii) as judged. With reserve spent before G3, (ii)
    is the all-in plus that reserve, not the all-in; the block cost, a difference of all-ins, is
    unchanged (the reserve cancels)."""
    base = _walk(tmp_path)
    more = _walk(tmp_path / "x", reserve_h=12.5)
    chosen = {row.combo: row for row in more.rows}[more.choice]
    assert more.choice == base.choice == "L0-B"
    assert (more.sc.test_i_h, more.sc.grid_total_h) == (chosen.test_i_h, chosen.test_ii_h)
    rates, combo, pilots, eval_timing = H.model_inputs("B")  # L0-B on the 2-point grid
    allin = allin_h(combo, rates, pilots, tmp_path / "x/budget.csv", eval_timing=eval_timing)
    assert more.sc.grid_total_h == pytest.approx(allin + 12.5, abs=1e-12)
    assert more.sc.grid_total_h != allin
    assert more.sc.block_h == base.sc.block_h
    assert more.sc.test_i_h == base.sc.test_i_h


def _sc35_pilot(pilots, **kw) -> dict:
    """``pilots`` with sc35's S pilot (SC-B/C's too) replaced by ``kw``."""
    return {**pilots, "sc35": dataclasses.replace(pilots["sc35"], **kw)}


def test_sc_record_s_epoch_is_the_priced_one(tmp_path):
    """R-X11a: an Arm S key holds the epoch the walk priced the S finals at
    (``g3_cost.s_epoch_wall_s``): b1's from the S pilot's median epoch / D (RD-D1; rescaled for
    SC-B/C by RD-D2), b2/b3's from the S shape rows; an Arm P key holds ``Rates.epoch_s``, as
    ``p_run_h`` prices. Here the pilot's epochs are 1.5x the shape row's (its CUDA seconds too,
    so wall/cuda and cap_S_proj_wall do not move): b1/sup is 1.5x the S row's epoch, b2/b3 are
    not, and the record is no longer the shape rows' epochs."""
    rates, pilots, _ = _inputs()
    p = pilots["sc35"]
    slow = _sc35_pilot(pilots, epoch_wall_s=tuple(1.5 * w for w in p.epoch_wall_s),
                       gpu_s_epoch=tuple(1.5 * s for s in p.gpu_s_epoch))  # fmt: skip
    r = _walk(tmp_path, pilots=slow)
    slug = r.sc.candidate
    assert r.sc.s_priced_by == "epoch"
    for b in H.BACKBONES:
        assert r.sc.s_per_epoch[f"{b}/jepa"] == pytest.approx(H._p_epoch_s(slug, b), abs=1e-9)
        factor = 1.5 if b == "b1" else 1.0  # the oracle's terms, not g3_cost's
        assert r.sc.s_per_epoch[f"{b}/sup"] == pytest.approx(factor * H._s_epoch_s(slug), abs=1e-9)
    assert r.sc.s_per_epoch["b1/sup"] != pytest.approx(rates.epoch_s(slug, "b1", "sup"))


def test_sc_record_censored_pilot_names_the_cap_path(tmp_path):
    """R-X11a: a censored S pilot prices every S final at cap_S_proj_wall (``s_run_h``), so no S
    epoch is read: the Arm S keys are None, ``s_priced_by`` names the cap path, and nothing
    raises, even for a pilot with no epoch in the R13 window (where ``s_epoch_wall_s`` would).
    The record round-trips with its nulls."""
    _, pilots, _ = _inputs()
    p = pilots["sc35"]
    short = _sc35_pilot(pilots, stopped_by="compute_cap", censored=True, epochs_trained=3,
                        epoch_wall_s=p.epoch_wall_s[:3], gpu_s_epoch=p.gpu_s_epoch[:3])  # fmt: skip
    r = _walk(tmp_path, pilots=short)
    assert r.sc.s_priced_by == "cap_S_proj_wall"
    for b in H.BACKBONES:
        assert r.sc.s_per_epoch[f"{b}/sup"] is None
        assert r.sc.s_per_epoch[f"{b}/jepa"] == pytest.approx(
            H._p_epoch_s(r.sc.candidate, b), abs=1e-9
        )
    (tmp_path / "g3.json").write_bytes(g3.g3_json_bytes(r))
    assert g3.read_g3(tmp_path / "g3.json") == r
    with pytest.raises(ValueError, match="b1/sup is None"):  # None only on the cap path
        dataclasses.replace(r.sc, s_priced_by="epoch")
    with pytest.raises(ValueError, match="s_priced_by 'pilot'"):
        dataclasses.replace(r.sc, s_priced_by="pilot")


def test_l2_reachable():
    """D T-9: L0-A/B/C (i) 200/190/181, L1-A (i) 179, 3-point sweep 24 h (<= 25: no cut), 2-point
    16 h, reserve 40 h, so (ii) = (i) + sweep + 40. L1-A (ii) = 243 fails, L2-A (ii) = 235
    passes: the walk takes L2-A. The digest gives L1-A only; L1-B/C are held at its figures so
    the order reaches L2."""
    points = g3.sweep_grid(24.0)
    assert points == 3 and g3.sweep_grid(25.0) == 3 and g3.sweep_grid(25.000001) == 2
    order = g3.combinations(points)
    assert [n for n, _ in order] == [f"{lv}-{sc}" for lv in ("L0", "L1", "L2") for sc in "ABC"]
    assert dict(order) == {**{f"L{k}-{sc}": 3 for k in (0, 1) for sc in "ABC"},
                           **{f"L2-{sc}": 2 for sc in "ABC"}}  # fmt: skip
    test_i = {"L0-A": 200.0, "L0-B": 190.0, "L0-C": 181.0}
    sweep = {3: 24.0, 2: 16.0}
    rows = [g3.judge(n, test_i.get(n, 179.0), test_i.get(n, 179.0) + sweep[p] + 40.0)
            for n, p in order]  # fmt: skip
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
    rows = [g3.judge(n, 181.0, 200.0) for n, _ in g3.combinations(2)]
    with pytest.raises(g3.PilotBudgetTrigger, match="pilot-budget trigger") as e:
        g3.choose(rows)
    assert e.value.rows == tuple(rows)
    assert isinstance(e.value, g3.G3Refused)


def test_l1_drop_tie():
    """D T-11: the highest slot cost; a tie goes to the slug first in byte order, exactly: two
    costs one ulp apart are not a tie (no tolerance in the filed rule)."""
    assert g3.l1_drop({"adult": 20.0, "helena": 20.0, "jannis": 19.0}) == "adult"
    assert g3.l1_drop({"adult": 19.0, "helena": 20.0, "jannis": 20.0}) == "helena"
    assert g3.l1_drop({"jannis": 20.0, "helena": 20.0, "adult": 19.0}) == "helena"
    up = math.nextafter(20.0, 21.0)
    assert g3.l1_drop({"adult": 20.0, "helena": up, "jannis": 20.0}) == "helena"
    assert g3.l1_drop({"adult": up, "helena": 20.0, "jannis": up}) == "adult"


def test_slot_cost_is_the_marginal_allin(tmp_path):
    """R-T28c (pr:2315): a slot's cost is every run it would add, as the cost model prices it:
    L0-A's all-in minus L0-A's without the slot (at the walk's 2 points). So it holds the finals
    and the sweeps (the P point's truncation extraction inside: ruling 1) and also the slot's
    row-13 share, which the finals and sweeps alone miss by exactly the oracle's row-13
    difference. In scenario H the three differ only by their splits: jannis, then helena, then
    adult. The tie rule is exact, so the margins are pinned."""
    r = _walk(tmp_path)
    costs, ledger = r.slot_costs, tmp_path / "budget.csv"
    rates, pilots, et = _inputs()

    def allin(drop):
        combo = Combo("L0-A", tuple(Cell.of(i) for i in H.grid_cell_ids("A", drop)), 2)
        return allin_h(combo, rates, pilots, ledger, eval_timing=et)

    for slot in H.TAB_SLOTS:
        assert costs[slot] == pytest.approx(allin(None) - allin(slot), abs=1e-12)
        assert costs[slot] == pytest.approx(H.slot_cost(slot, 2), abs=TOL)  # the oracle
        plans = cell_plans(rates, [Cell.of(f"{slot}__{b}") for b in H.BACKBONES], pilots,
                           eval_timing=et)  # fmt: skip
        finals_and_sweeps = sum(3 * p.planned_gpu_h_P + 5 * p.planned_gpu_h_S
                                + 2 * (p.planned_sweep_point_h_P + p.planned_sweep_point_h_S)
                                for p in plans)  # fmt: skip
        row13 = H.row13_model("A") - H.row13_model("A", dropped=slot)
        assert costs[slot] - finals_and_sweeps == pytest.approx(row13, abs=TOL)
    assert costs["jannis"] - costs["helena"] == pytest.approx(1.0592628e-06, rel=1e-6)
    assert costs["helena"] - costs["adult"] == pytest.approx(2.7878920e-06, rel=1e-6)
    assert g3.l1_drop(costs) == "jannis"
    assert costs["jannis"] == pytest.approx(23.936088252, abs=5e-10)  # the reviewer's figure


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
    records the longest measured epoch a grid run trains (05:659); an alternate's P1 rows that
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
    the grid (44 of P1's 50 shapes). All the reserve is in the ledger (R-T28b), P1's 2.5 h of
    phase smoke included."""
    ledger = _spend(H.write_ledger(tmp_path / "budget.csv"), "reserve/phase-smoke", 2.5, "p1-smoke")
    rates, pilots, et = _inputs()
    pin = H.T28_PINS["T-7"]["rows"]
    reserve = 240.0 - pin["L0-C"][1] + 1e-3  # L0-C, the cheapest L0 row, fails (ii) by 1e-3 h
    _spend(ledger, "reserve/lost", reserve - 2.5)
    r = g3.walk(rates, pilots, load_predictions(), ledger, eval_timing=et)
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
    at P1's measured smoke rate (its reserve/phase-smoke spend over its 50 shapes, which are
    ``runner.smoke.smoke_targets("p1")``)."""
    assert g3.p1_smoke_shapes() == 50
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
    """D section 1 item 13 (05:678-720; pr:2227-2249): one synthetic slot per infeasibility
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


def test_all_primaries_infeasible_follow_the_rule(tmp_path):
    """Ratified reading: every primary infeasible -> the replacement rule, mechanically. Each
    alternate must be measured first (``AlternateNeeded``, RD-D7); then adult takes higgs, helena
    takes aloi (the next unused feasible alternate, in section 1b order), jannis has none left and
    is dropped (L1's drop), 2 tabular rows remain, so no trigger. With no feasible primary, each
    alternate's L2-C prices it alone."""
    rates, pilots, _ = _inputs()
    crashes = dict.fromkeys(g3.TAB_PRIMARIES, g3.CRASH_RECURS)
    with pytest.raises(g3.AlternateNeeded, match="--alternate higgs"):
        _walk(tmp_path, rates=rates, pilots=pilots, crashes=crashes)
    rates, pilots = _with_alternate(rates, pilots, "higgs")
    with pytest.raises(g3.AlternateNeeded, match="--alternate aloi"):
        _walk(tmp_path / "x", rates=rates, pilots=pilots, crashes=crashes)
    rates, pilots = _with_alternate(rates, pilots, "aloi")
    r = _walk(tmp_path / "y", rates=rates, pilots=pilots, crashes=crashes)
    assert [(t.slot, t.reason) for t in r.tab] == [
        ("adult", "crash_recurs"), ("helena", "crash_recurs"), ("jannis", "crash_recurs"),
        ("higgs", "ok"), ("aloi", "ok")]  # fmt: skip
    assert {k: v for k, v in r.swaps.items() if k != "sc35"} == {"adult": "higgs", "helena": "aloi"}
    assert r.dropped == "jannis" and r.rows[0].combo == "L1-A" and len(r.rows) == 6
    tabular = {*g3.TAB_PRIMARIES, *g3.TAB_ALTERNATES}
    in_grid = {c.cell_id.split("__")[0] for c in r.cells if c.in_grid}
    assert in_grid & tabular == {"higgs", "aloi"}
    assert set(r.caps) == {"higgs", "aloi"}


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
    # R-X11: the SC record round-trips, its floats bitwise, its s/epoch read-only
    assert back.sc == r.sc and r.sc.candidate == "sc35c"  # T-21 takes L0-C
    assert isinstance(back.sc.s_per_epoch, MappingProxyType)
    assert [s.hex() for s in back.sc.s_per_epoch.values()] == [
        s.hex() for s in r.sc.s_per_epoch.values()
    ]
    assert (back.sc.block_h.hex(), back.sc.grid_total_h.hex()) == (
        r.sc.block_h.hex(),
        r.sc.grid_total_h.hex(),
    )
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
    good = json.loads((out / "g3/g3.json").read_text(encoding="utf-8"))
    (tmp_path / "bad.json").write_text(json.dumps({**good, "extra": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="extra"):
        g3.read_g3(tmp_path / "bad.json")
    # Minor 13: every field is type-checked; a bool is never a number.
    wrong = [("choice", 1), ("sweep_points", "2"), ("sweep_points", True), ("dropped", 0),
             ("swaps", {"sc35": 1}), ("swaps", ["sc35"]), ("caps", {"adult": "160"}),
             ("caps", {"adult": None}), ("h2_domains_max", 3.0), ("d_factor", "1.0"),
             ("slot_costs", {"adult": True}), ("one_class_domains", [1]),
             ("sweep_3pt_h", "50"), ("sc", []), ("sc", {**good["sc"], "candidate": 3}),
             ("sc", {**good["sc"], "s_per_epoch": {**good["sc"]["s_per_epoch"], "b1/sup": "9"}}),
             ("sc", {**good["sc"], "block_h": True}),
             ("sc", {**good["sc"], "grid_total_h": None}), ("sc", {**good["sc"], "test_i_h": "1"}),
             ("sc", {**good["sc"], "s_priced_by": None})]  # fmt: skip
    for name, value in wrong:
        (tmp_path / "bad.json").write_text(json.dumps({**good, name: value}), encoding="utf-8")
        with pytest.raises(TypeError, match=name):
            g3.read_g3(tmp_path / "bad.json")
    # An SC record that is not the shape amendment 1 asks for: a field short, a candidate that
    # is no SC slug, an s/epoch short of a (backbone, arm); and a pre-R-X11 record without it.
    epochs = {k: v for k, v in good["sc"]["s_per_epoch"].items() if k != "b3/sup"}
    bad_sc = [({k: v for k, v in good["sc"].items() if k != "block_h"}, r"sc: missing \['block_h'\]"),
              ({**good["sc"], "candidate": "sc35d"}, "candidate 'sc35d'"),
              ({**good["sc"], "s_per_epoch": epochs}, "b3/sup")]  # fmt: skip
    for value, match in bad_sc:
        (tmp_path / "bad.json").write_text(json.dumps({**good, "sc": value}), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            g3.read_g3(tmp_path / "bad.json")
    old = {k: v for k, v in good.items() if k != "sc"}
    (tmp_path / "bad.json").write_text(json.dumps(old), encoding="utf-8")
    with pytest.raises(ValueError, match=r"missing \['sc'\]"):
        g3.read_g3(tmp_path / "bad.json")


# --------------------------------------------------------------------------- P1 completeness


def _status(runs_root: Path, run_id: str, state: str, causes: tuple = ()) -> None:
    """A ``status.json`` whose history has one entry per cause: a bare cause string (no
    ``counted`` key, so counted) or the queue's own fields as a dict."""
    d = runs_root / run_id
    d.mkdir(parents=True, exist_ok=True)
    history = [{"attempt": k, **(c if isinstance(c, dict) else {"cause": c})}
               for k, c in enumerate(causes, 1)]  # fmt: skip
    atomic_write_json(d / "status.json", {"run_id": run_id, "state": state, "history": history})


# History entries as the queue writes them (runner.queue): cause, counted, progress.
CRASH_P = {"cause": "crash", "counted": True, "progress": True}
CRASH = {"cause": "crash", "counted": True, "progress": False}
OOM = {"cause": "oom", "counted": True, "progress": False}
OK_END = {"cause": "ok", "counted": False, "progress": True}
SUSPEND = {"cause": "suspend", "counted": False, "progress": True}


def test_rd_t28a_tab_settled_reads_the_last_counted_causes():
    """R-T28a: one TAB-failure predicate. Settled as a crash iff the state is failed and the last
    two counted causes are crashes; as an OOM iff it is a -mb64 run, failed, whose last counted
    cause is an OOM. An uncounted end (a suspend) says nothing; a done run is never settled."""

    def st(state, *hist):
        return {"state": state, "history": [{"attempt": k, **h} for k, h in enumerate(hist, 1)]}

    timing = parse_run_id("p1-adult-b1-jepa-s0")
    mb64 = dataclasses.replace(timing, micro_batch=64)
    assert g3.tab_settled(timing, st("done", CRASH_P, CRASH_P, OK_END)) is None
    assert g3.tab_settled(timing, st("failed", CRASH_P, CRASH_P)) == "crash"
    assert g3.tab_settled(timing, st("failed", CRASH, CRASH, SUSPEND)) == "crash"
    assert g3.tab_settled(timing, st("failed", {"cause": "crash"}, {"cause": "crash"})) == "crash"
    assert g3.tab_settled(timing, st("failed", CRASH, OOM, CRASH)) is None
    assert g3.tab_settled(timing, st("failed", CRASH_P, CRASH_P, OOM, OOM)) is None  # at 256
    assert g3.tab_settled(mb64, st("failed", CRASH_P, CRASH_P, OOM, OOM)) == "oom"
    assert g3.tab_settled(mb64, st("failed", OOM, SUSPEND)) == "oom"
    assert g3.tab_settled(mb64, st("done", OOM, OK_END)) is None
    forda = parse_run_id("p1-forda-b1-jepa-s0")  # not a tabular slot
    assert g3.tab_settled(forda, st("failed", CRASH, CRASH)) is None


def test_rd_t28a_crash_then_done_is_tab_ok(tmp_path):
    """R-T28a, the silent wrong swap: a run that crashed twice with progress and then finished
    is done, so TAB ID is ok, not crash_recurs."""
    runs, q = tmp_path / "runs", tmp_path / "queues"
    q.mkdir()
    rid = "p1-adult-b1-jepa-s0"
    p1a = write_queue_file(q / "p1a.csv", [(rid, "row1/timing")])
    _status(runs, rid, "done", (CRASH_P, CRASH_P, OK_END))
    assert g3.p1_pending(runs, [p1a]) == []
    crashes, ooms = g3.tab_failures(runs, [p1a])
    assert dict(crashes) == {} and ooms == frozenset()
    r = _walk(tmp_path / "w", crashes=crashes, ooms=ooms)
    assert r.tab[0] == g3.TabCheck("adult", True, "ok")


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
    """A tabular slot's timing or shape run that failed TAB ID's way (R-T28a's predicate) is
    settled by cause; any other failure stays pending, and one that failed out of memory above 64
    comes with its p1mb call (X6), even after crashes (its last counted causes are OOMs)."""
    runs, q = tmp_path / "runs", tmp_path / "queues"
    q.mkdir()
    crash, oom = "p1-helena-b1-jepa-s0", "p1-jannis-b3-sup-s0-shape"
    ts_crash, once = "p1-forda-b1-jepa-s0", "p1-adult-b2-sup-s0-shape"
    then_oom = "p1-adult-b3-jepa-s0-shape"
    rows = [(r, "row1/timing") for r in (crash, oom, ts_crash, once, then_oom)]
    p1a = write_queue_file(q / "p1a.csv", rows)
    p1mb = write_queue_file(q / "p1mb.csv", [(f"{oom}-mb128", "row1/shape"),
                                              (f"{oom}-mb64", "row1/shape")])  # fmt: skip
    _status(runs, crash, "failed", ("crash", "crash"))
    _status(runs, ts_crash, "failed", ("crash", "crash"))
    _status(runs, once, "failed", ("crash", "oom"))
    _status(runs, then_oom, "failed", (CRASH_P, CRASH_P, OOM, OOM))
    for rid in (oom, f"{oom}-mb128", f"{oom}-mb64"):
        _status(runs, rid, "failed", ("oom",))
    assert g3.p1_pending(runs, [p1a, p1mb]) == [ts_crash, once, then_oom]
    crashes, ooms = g3.tab_failures(runs, [p1a, p1mb])
    assert dict(crashes) == {"helena": g3.CRASH_RECURS}
    assert ooms == frozenset({"jannis"})
    assert g3.oom_retries(runs, [p1a, p1mb], [ts_crash, once, then_oom]) == [
        f"M4 needed: {r} failed out of memory: run `gen_configs --phase p1mb --retry {r}:128`, "
        "its p1mb queue row, then G3 (X6)"
        for r in (once, then_oom)
    ]
    # A retry already queued is not asked for again; the next one down is, once.
    _status(runs, f"{then_oom}-mb128", "failed", (OOM,))
    p1mb2 = write_queue_file(q / "p1mb.csv", [(f"{oom}-mb128", "row1/shape"),
                                               (f"{oom}-mb64", "row1/shape"),
                                               (f"{then_oom}-mb128", "row1/shape")])  # fmt: skip
    want = (
        f"M4 needed: {then_oom} failed out of memory: run `gen_configs --phase p1mb --retry "
        f"{then_oom}:64`, its p1mb queue row, then G3 (X6)"
    )
    assert g3.oom_retries(runs, [p1a, p1mb2], [then_oom, f"{then_oom}-mb128"]) == [want]


# --------------------------------------------------------------------------- the tool


def _tool():
    spec = importlib.util.spec_from_file_location("tool_g3", REPO / "tools" / "g3.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G2_PASS = """# Gate ledger

## Entry 7 — G2: the smoke pair (2026-11-20)

- **Event:** G2, the smoke-pair gate (05:608-649).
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
    # The slot costs in full and their gaps: the tie rule is exact, so 6 dp would hide them.
    assert all(f"{s} {c!r}" in out for s, c in r.slot_costs.items())
    gap = r.slot_costs["jannis"] - r.slot_costs["helena"]
    assert f"slot-cost gaps: jannis - helena = {gap!r} h, helena - adult = " in out
    assert (root / "results/throughput_ref.csv").is_file()
    assert (root / "results/g3/inputs.sha256").is_file()


def test_tool_refusals(tmp_path, monkeypatch, capsys):
    """Incomplete P1 (with the p1mb call for a run that failed out of memory at 256, after two
    crashes), no G2 entry, an existing output, a micro-batch that needs M4, and the pilot-budget
    trigger (every combination's (i) and (ii) printed)."""
    tool, calls = _tool(), []
    _seam(tool, monkeypatch, calls)

    root, runs = _tool_root(tmp_path / "a", done=False)
    code, _, err = _run(tool, root, runs, capsys)
    assert code == 1 and "P1 is not complete" in err and MULO in err

    root, runs = _tool_root(tmp_path / "a2")
    then_oom = "p1-adult-b3-jepa-s0-shape"
    write_queue_file(root / "configs/queues/p1a.csv", [(MULO, "row2/smoke-pair"),
                                                        (MUHI, "row2/smoke-pair"),
                                                        (then_oom, "row1/shape")])  # fmt: skip
    _status(runs, then_oom, "failed", (CRASH_P, CRASH_P, OOM, OOM))
    code, _, err = _run(tool, root, runs, capsys)
    assert code == 1 and f"P1 is not complete: 1 row(s) not done ({then_oom})" in err
    assert f"M4 needed: {then_oom} failed out of memory" in err
    assert f"gen_configs --phase p1mb --retry {then_oom}:128" in err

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

    # The trigger as ``choose`` raises it. (On scenario H a ledger with 100 h of reserve spent
    # never gets there: TAB ID's L2-C clause fails every primary first and asks for higgs.)
    _seam(tool, monkeypatch, calls)
    root, runs = _tool_root(tmp_path / "h")
    _spend(root / "results/budget.csv", "reserve/lost", 100.0)
    code, _, err = _run(tool, root, runs, capsys)
    assert code == 1 and "--alternate higgs" in err
    tried = [g3.judge(n, 181.0, 200.0) for n, _ in g3.combinations(2)]

    def no_combination(*args, **kwargs):
        return g3.choose(tried)

    monkeypatch.setattr(g3, "walk", no_combination)
    code, _, err = _run(tool, root, runs, capsys)
    assert code == 1 and "pilot-budget trigger" in err
    printed = [line for line in err.splitlines() if line.startswith("  L")]
    assert [line.split()[0] for line in printed] == [n for n, _ in g3.combinations(2)]
    assert all(line.endswith("fail") for line in printed)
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
    listed = {"p1-adult-b1-sup-s0", "p1-adult-b1-sup-s0-mb128", "p1-helena-b1-sup-s0"}
    pilots, dirs = tool.load_pilots(runs, ("adult", "helena"), among=listed)
    assert pilots["adult"].epoch_wall_s[0] == 12.0 and pilots["helena"].epoch_wall_s[0] == 10.0
    assert [d.name for d in dirs] == ["p1-adult-b1-sup-s0-mb128", "p1-helena-b1-sup-s0"]
    with pytest.raises(g3.G3Refused, match="jannis"):
        tool.load_pilots(runs, ("jannis",), among=listed)


def test_tool_reads_only_queued_mb_retries(p1_tree, tmp_path, capsys):
    """Ruling 2 / minor 14, as ``p1_pending``: G3 reads an S pilot's ``-mbN`` retry only when a
    queue it reads lists that retry. A done ``-mb128`` directory beside a done base is ignored
    (the base is read), and with the base failed it covers nothing: P1 stays incomplete. Listed
    in p1mb.csv, it is the pilot G3 reads."""
    shutil.copytree(p1_tree, tmp_path / "t")
    root, runs, tool = tmp_path / "t/root", tmp_path / "t/runs", _tool()
    base, retry = "p1-adult-b1-sup-s0", "p1-adult-b1-sup-s0-mb128"
    s_pilot_dir(runs, retry, stopped_by="plateau", walls=[99.0] * 30, gpus=[50.0] * 30,
                best_epoch=20)  # fmt: skip
    set_state(runs, retry, "done")
    queues = [root / f"configs/queues/{q}.csv" for q in ("p1a", "p1b")]
    inp = tool.load_inputs(root, runs, 0.9, queues)
    assert runs / base / "train_summary.json" in inp.paths
    assert runs / retry / "train_summary.json" not in inp.paths
    assert inp.pilots["adult"].epoch_wall_s[0] == pytest.approx(0.7 * WALL_S["adult"])

    _status(runs, base, "failed", (OOM,))
    code, _, err = _run(tool, root, runs, capsys)
    assert code == 1 and f"P1 is not complete: 1 row(s) not done ({base})" in err
    with pytest.raises(g3.G3Refused, match="adult: no done S pilot"):
        tool.load_inputs(root, runs, 0.9, queues)

    p1mb = write_queue_file(root / "configs/queues/p1mb.csv", [(retry, "row1/s-pilot")])
    inp = tool.load_inputs(root, runs, 0.9, [*queues, p1mb])
    assert runs / retry / "train_summary.json" in inp.paths
    assert inp.pilots["adult"].epoch_wall_s[0] == 99.0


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
    # Minor 12: only the user's ruling, opening the Outcome line, reads as proceed.
    mentions = (
        "proceed, recorded as failed.",
        "fallback, not ruled: proceed, recorded as failed.",
        "ruled: proceed, recorded as failedx",
    )
    for outcome in mentions:
        p.write_text(G2_PASS.replace("pass. Both slopes", outcome), encoding="utf-8")
        with pytest.raises(g3.G3Refused, match="needs pass or"):
            g3.g2_ledger_outcome(p)
    p.write_text(G2_PASS.replace("pass. Both", "Ruled: proceed, recorded as failed; both"),
                 encoding="utf-8")  # fmt: skip
    assert g3.g2_ledger_outcome(p) == "proceed, recorded as failed"


# --------------------------------------------------------------------------- a P1-shaped tree

# Each P1 slot's late-epoch wall (s); jannis the costliest tabular slot.
WALL_S = {"forda": 2.0, "elecdev": 2.0, "pendigits": 2.0, "sc35": 6.0, "audiomnist": 3.0,
          "adult": 8.0, "helena": 9.0, "jannis": 10.0, "cifar100": 5.0}  # fmt: skip
G2_PASS_SHORT = (
    "# Gate ledger\n\n## Entry 7 — G2\n\n- **Event:** G2, the smoke-pair gate.\n"
    "- **Outcome:** pass.\n"
)


@pytest.fixture(scope="module")
def p1_tree(tmp_path_factory):
    """A complete P1 tree on disk (the Fix round 1 reviewer's, Important 5): per P1 slot its
    timing run, its 5 shape runs and its S pilot, the cifar100 b3 shape run, the smoke pair (75
    epochs), the committed p1a.csv and a p1b of the 8 S pilots, every row done, each run's ledger
    attempt its logged epochs plus a 30 s launch, the eval timing, D = 0.9, G2 passed, and the
    rates file written from the runs. Read-only: a test that edits it copies it first."""
    base = tmp_path_factory.mktemp("p1tree")
    root, runs = base / "root", base / "runs"
    (root / "configs/queues").mkdir(parents=True)
    (root / "results/p1").mkdir(parents=True)
    runs.mkdir()
    for slot in P1_SLOTS:
        spe, w = steps_per_epoch(slot), WALL_S[slot]
        timing_run(runs, f"p1-{slot}-b1-jepa-s0", spe, wall=w, gpu=0.8 * w, t_train=0.7 * w,
                t_val=0.2 * w)  # fmt: skip
        for b, arm in SHAPE_COMBOS:
            steps = min(200, spe)
            f = {"b1": 1.0, "b2": 1.2, "b3": 1.5}[b] * (0.6 if arm == "sup" else 1.0)
            shape_run(runs, f"p1-{slot}-{b}-{arm}-s0-shape", spe=spe, steps=steps,
                   t_train=0.7 * w * f * steps / spe, gpu=0.6 * w * f * steps / spe,
                   t_val=0.2 * w, ckpt=0.05 * w, snap=0.0)  # fmt: skip
        s_pilot_dir(runs, f"p1-{slot}-b1-sup-s0", stopped_by="plateau", walls=[0.7 * w] * 30,
                    gpus=[0.5 * w] * 30, best_epoch=20)  # fmt: skip
    spe = steps_per_epoch("cifar100")
    shape_run(runs, "p1-cifar100-b3-jepa-s0-shape", spe=spe, steps=min(200, spe),
           t_train=0.7 * 5 * 1.5, gpu=0.6 * 5 * 1.5, t_val=1.0, ckpt=0.25)  # fmt: skip
    for rid, slope, count in ((MULO, 0.1, 3), (MUHI, 0.5, 12)):
        d = smoke_dir(runs, rid, slope=slope, count=count)
        (d / "train_log.csv").unlink()
        write_log(d, [log_row(e, e * 175, 60.0, val_metric=1.0 / e, gpu_s_epoch=40.0,
                              t_train_s=45.0, t_val_s=10.0, t_other_s=5.0, img_per_s=900.0 + e)
                      for e in range(1, 76)])  # fmt: skip
    shutil.move(launch_ledger(runs, 30.0), root / "results/budget.csv")
    shutil.copyfile(REPO / "configs/queues/p1a.csv", root / "configs/queues/p1a.csv")
    write_queue_file(root / "configs/queues/p1b.csv",
                     [(f"p1-{s}-b1-sup-s0", "row1/s-pilot") for s in P1_SLOTS])  # fmt: skip
    for q in ("p1a", "p1b"):
        for row in read_queue(root / f"configs/queues/{q}.csv"):
            set_state(runs, row.run_id, "done")
    et = H.model_inputs("A")[3]
    (root / "results/p1/eval_timing.json").write_text(json.dumps(et), encoding="utf-8")
    atomic_write_json(root / "results/p1/thermal_baseline.json", {"D": 0.9})
    (root / "results/gate-ledger.md").write_text(G2_PASS_SHORT, encoding="utf-8")
    p1_rates(runs, root / "results/p1/p1_rates.csv")
    return base


def test_tool_end_to_end_on_a_p1_tree(p1_tree, tmp_path, capsys):
    """Important 5: the tool on a real P1-shaped tree, no seam. It exits 0 with a choice;
    g3.json round-trips byte for byte; every trained key of the 26 cells has exactly one
    throughput_ref.csv row under ``REF_COLUMNS``, and the runner's own reader accepts the file;
    an edited train_log makes the rates file stale and G3 refuses; a jannis timing run failed
    with [crash, crash] makes jannis infeasible, and G3 asks for higgs's P1 treatment."""
    shutil.copytree(p1_tree, tmp_path / "t")
    root, runs, tool = tmp_path / "t/root", tmp_path / "t/runs", _tool()
    code, out, err = _run(tool, root, runs, capsys)
    assert code == 0, err
    r = g3.read_g3(root / "results/g3/g3.json")
    assert out.startswith(f"G3: {r.choice} ") and r.choice == "L0-A"
    assert g3.g3_json_bytes(r) == (root / "results/g3/g3.json").read_bytes()
    assert RUNNER_REF_COLUMNS == g3.REF_COLUMNS
    ref = _read_table(root / "results/throughput_ref.csv")
    keys = [(row["slot"], row["backbone"], row["arm"], row["micro_batch"]) for row in ref]
    trained = [(g3.SC_VARIANTS.get(c.cell_id.split("__")[0], c.cell_id.split("__")[0]),
                c.cell_id.split("__")[1], arm, str(mb))
               for c in r.cells if c.in_grid or c.cell_id in GRID_ANCHORS
               for arm, mb in (("jepa", c.micro_batch_P), ("sup", c.micro_batch_S)) if mb]  # fmt: skip
    assert len(trained) == 24 * 2 + 2
    assert all(keys.count(k) == 1 for k in trained), [k for k in trained if keys.count(k) != 1]

    log = runs / "p1-forda-b1-jepa-s0/train_log.csv"
    original = log.read_bytes()
    lines = original.decode().splitlines()
    col = lines[0].split(",").index("epoch_wall_s")
    last = lines[-1].split(",")
    last[col] = repr(float(last[col]) * 1.5)
    log.write_text("\n".join([*lines[:-1], ",".join(last)]) + "\n", encoding="utf-8")
    code, _, err = _run(tool, root, runs, capsys)
    assert code == 1 and "is not what the P1 runs" in err
    log.write_bytes(original)

    # The jannis timing run crashed on both attempts with no progress: no summary or log, a
    # failed status, and the ledger as the queue charges it (lost work, attempt 2 failed).
    jannis = runs / "p1-jannis-b1-jepa-s0"
    for name in ("train_summary.json", "train_log.csv"):
        (jannis / name).unlink()
    _status(runs, jannis.name, "failed", (CRASH, CRASH))
    budget = root / "results/budget.csv"
    text = budget.read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if line.startswith(f"{jannis.name},1,"))
    lost = row.replace(",row1/timing,", ",reserve/lost,").replace(",done,", ",lost,")
    budget.write_text(text.replace(row, lost), encoding="utf-8")
    charge(budget, run_id=jannis.name, attempt=2, category="reserve/lost", wall_s=60.0,
           cuda_gpu_s=0.0, start_utc="2026-11-19T02:00:00.000Z",
           end_utc="2026-11-19T02:01:00.000Z", outcome="failed", code_commit="0" * 40)  # fmt: skip
    (root / "results/p1/p1_rates.csv").unlink()
    p1_rates(runs, root / "results/p1/p1_rates.csv")
    assert g3.p1_pending(runs, [root / "configs/queues/p1a.csv"]) == []  # TAB-settled: covered
    with pytest.raises(g3.AlternateNeeded, match="--alternate higgs"):
        tool.run(root, runs)


def test_walk_three_point_sweep_l2_differs(p1_tree):
    """pr:2323-2328 under the cut: L0-A's 3-point sweep is 24.649 h <= 25 h, so L0 and L1 keep 3
    points and only L2 has 2. Each L2-x has L1-x's (i) and an (ii) smaller by exactly L1-x's
    3-point minus 2-point sweep; the choice, L0-A, keeps 3 points."""
    root, runs, tool = p1_tree / "root", p1_tree / "runs", _tool()
    queues = [root / f"configs/queues/{q}.csv" for q in ("p1a", "p1b")]
    inp = tool.load_inputs(root, runs, 0.9, queues)
    r = g3.walk(inp.rates, inp.pilots, load_predictions(), root / "results/budget.csv",
                eval_timing=inp.eval_timing, crashes=inp.crashes, ooms=inp.ooms)  # fmt: skip
    assert r.sweep_3pt_h == pytest.approx(24.649, abs=5e-4)
    assert r.choice == "L0-A" and r.sweep_points == 3
    drop = g3.l1_drop(r.slot_costs)
    assert drop == "jannis"
    rows = {row.combo: row for row in r.rows}
    for sc in "ABC":
        l1, l2 = rows[f"L1-{sc}"], rows[f"L2-{sc}"]
        slots = (*g3.TS_SLOTS, g3.SC_SLUG[sc], g3.AUDIOMNIST, "adult", "helena")
        cells = [Cell.of(f"{s}__{b}") for s in slots for b in H.BACKBONES]
        plans = cell_plans(inp.rates, [*cells, *map(Cell.of, GRID_ANCHORS)], inp.pilots,
                           eval_timing=inp.eval_timing)  # fmt: skip
        assert l2.test_i_h == l1.test_i_h
        cut = sweep_h(plans, 3) - sweep_h(plans, 2)
        assert cut > 0 and l1.test_ii_h - l2.test_ii_h == pytest.approx(cut, abs=1e-9)
