"""G3 cost model (plan Task 18; digest D G-1 to G-4 = RD-D1 to RD-D4, T-1, T-2, T-4 to T-6, T-10,
T-20; digest C G-13; controller rulings X1 and the Task-18 column rulings).

Pinned numbers are quoted from digest D section 6 and recomputed through the code. Two inputs are
used: synthetic P1 run directories built with ``tests/fixtures/p1_runs.py`` (so ``Rates.load``
reads what ``analysis.p1.p1_rates`` and the loop write), and the closure register's scenario H
(``tests/fixtures/g3_scenario_h.py``), whose filed totals and whose values under the readings are
both stated there in the scenario's own terms.
"""

import math
import statistics
from pathlib import Path

import pytest
from fixtures import g3_scenario_h as H
from fixtures.p1_runs import (
    MUHI,
    MULO,
    log_row,
    make_run_dir,
    s_pilot_dir,
    write_log,
    write_stop,
    write_summary,
)

from jepa_mu.analysis import frozen
from jepa_mu.analysis import g3_cost as g3
from jepa_mu.analysis.g3_cost import Cell, CellPlan, RateRow, Rates
from jepa_mu.analysis.p1 import SPilot, p1_rates, s_pilot_summary
from jepa_mu.runner.budget import charge, probed_checkpoints, tabular_time_cap, thermal_discount
from jepa_mu.runner.p1 import steps_per_epoch
from jepa_mu.runner.plan import RunId

SRC = Path(g3.__file__)


# --------------------------------------------------------------------------- builders


def _timing(
    root: Path,
    run_id: str,
    spe: int,
    *,
    wall: float,
    gpu: float,
    t_train: float = 0.0,
    t_val: float = 0.0,
    img: float = 1000.0,
    epochs: int = 30,
) -> Path:
    """A finished timing run: epochs 1-5 slower (R13 ignores them), epochs 6..N at ``wall``."""
    d = make_run_dir(root, run_id)
    write_summary(d, stopped_by="epoch_cap", epochs=epochs, steps=epochs * spe, spe=spe)
    rows = []
    for e in range(1, epochs + 1):
        slow = e <= 5
        rows.append(
            log_row(
                e,
                e * spe,
                wall + (5.0 if slow else 0.0),
                gpu_s_epoch=gpu,
                t_train_s=t_train,
                t_val_s=t_val + (5.0 if slow else 0.0),
                img_per_s=img / 2 if slow else img + (e % 2) * 100.0,
            )
        )
    write_log(d, rows)
    return d


def _shape(
    root: Path,
    run_id: str,
    *,
    spe: int,
    steps: int,
    t_train: float,
    gpu: float,
    t_val: float = 1.0,
    ckpt: float = 0.5,
    snap: float = 0.0,
    img: float = 900.0,
) -> Path:
    """A finished shape run of ``steps`` steps (``min(200, spe)``); its epoch projects to
    ``t_train/steps * spe + t_val + snap + ckpt`` (``analysis.p1.shape_rate``)."""
    d = make_run_dir(root, run_id)
    stop = "epoch_cap" if steps == spe else "max_steps"
    write_summary(d, stopped_by=stop, epochs=1, steps=steps, spe=spe)
    write_log(
        d,
        [
            log_row(
                1,
                steps,
                t_train + t_val,
                t_train_s=t_train,
                t_val_s=t_val,
                gpu_s_epoch=gpu,
                img_per_s=img,
            )
        ],
    )
    write_stop(d, stopped_by=stop, epoch=1, step=steps, ckpt_s=ckpt, final_snapshot_s=snap)
    return d


def _rates(root: Path, d: float, a14: dict) -> Rates:
    return Rates.load(p1_rates(root, root / "p1_rates.csv"), d, a14, root)


def _row(
    epoch: float, *, spe: int = 12, cuda: float | None = None, kind: str = "shape", d: float = 1.0
) -> RateRow:
    """An in-memory rate row whose epoch is all steps (no validation, snapshot or checkpoint)."""
    return RateRow(
        kind=kind,
        spe=spe,
        epoch_s=epoch,
        proj_epoch_s=epoch / d,
        cuda_epoch_s=epoch if cuda is None else cuda,
        per_step_s=epoch / spe,
        val_s=0.0,
        snap_s=0.0,
        ckpt_s=0.0,
        peak_vram_bytes=None,
    )


def _eval_timing(extract: tuple[float, float], fits: tuple[float, float]) -> dict:
    return {
        "dataset": "cifar100",
        "n_train": 45000,
        "n_val": 5000,
        "runs": {
            rid: {
                "load_s": 1.0,
                "extract_train_s": x,
                "extract_val_s": 1.0,
                "probe_fits_s": f,
                "total_s": 9.0,
            }
            for rid, x, f in zip((MULO, MUHI), extract, fits, strict=True)
        },
    }


# --------------------------------------------------------------------------- D T-1, T-2, T-4


def test_thermal_discount_t1():
    """D T-1 (pinned regression of budget.thermal_discount): 1 h of 10 s samples, 1400 img/s for
    t < 300, 1300 to 2400, 1190 after -> D = 1190/1400 = 0.85."""
    t = [10.0 * i for i in range(360)]
    img = [1400.0 if x < 300 else 1300.0 if x < 2400 else 1190.0 for x in t]
    assert thermal_discount(t, img) == pytest.approx(0.85, abs=1e-12)


def test_tabular_time_cap_t2():
    """D T-2 at D 0.85: floor(5760 s / mean(epoch/D)); below 50 epochs is infeasible (None)."""
    assert tabular_time_cap({"b1": 30.0, "b2": 25.0, "b3": 35.0}, 0.85) == 163
    assert tabular_time_cap({"b1": 100.0, "b2": 120.0, "b3": 140.0}, 0.85) is None
    assert tabular_time_cap({b: 97.92 for b in ("b1", "b2", "b3")}, 0.85) == 50
    assert tabular_time_cap({b: 97.93 for b in ("b1", "b2", "b3")}, 0.85) is None


def test_spe_from_manifests():
    """D T-4: spe = train // 256 from the manifests; the SC variants read sc35's rows (RD-D2)."""
    assert [steps_per_epoch(s) for s in ("sc35", "sc35b", "sc35c")] == [331, 165, 82]
    assert dict(g3.SC_VARIANTS) == {"sc35b": "sc35", "sc35c": "sc35"}
    rates = Rates(d=1.0, rows={("sc35", "b2", "jepa", 256): _row(331.0, spe=331)})
    assert rates.epoch_s("sc35b", "b2", "jepa") == pytest.approx(165.0, abs=1e-9)
    assert rates.epoch_s("sc35c", "b2", "jepa") == pytest.approx(82.0, abs=1e-9)
    assert rates.cuda_epoch_s("sc35b", "b2", "jepa") == pytest.approx(165.0, abs=1e-9)


# --------------------------------------------------------------------------- RD-D2 (D T-5)


def test_rd_d2_sc_scaling(tmp_path):
    """D T-5: per_step 0.30, val 20, snap 2, ckpt 1, D 0.85. SC-A epoch 122.3 s; an 80-epoch SC-B
    run is 1.8954 h under RD-D2 (b), against 1.5987 h for the rejected whole-epoch x 0.5 (a).
    The SC-B value is read through Rates.load from a real sc35 shape run (200 of 331 steps)."""
    assert g3.sc_variant_epoch_s(0.30, 331, 20.0, 2.0, 1.0) == pytest.approx(122.3, abs=1e-9)
    _shape(
        tmp_path,
        "p1-sc35-b2-jepa-s0-shape",
        spe=331,
        steps=200,
        t_train=60.0,
        gpu=50.0,
        t_val=20.0,
        ckpt=1.0,
        snap=2.0,
    )
    rates = _rates(tmp_path, 0.85, {})
    assert rates.epoch_s("sc35", "b2", "jepa") == pytest.approx(122.3 / 0.85, rel=1e-12)
    cell = Cell.of("sc35b__b2")
    run_b = g3.p_run_h(rates, cell, 80)
    literal_a = 80 * 0.5 * 122.3 / 0.85 / 3600
    assert run_b == pytest.approx(80 * (0.30 * 165 + 23.0) / 0.85 / 3600, rel=1e-12)
    assert run_b == pytest.approx(1.8954, abs=5e-5)
    assert literal_a == pytest.approx(1.5987, abs=5e-5)
    # The CUDA clock brackets the steps only, so it scales by spe exactly: 50/200 s per step.
    assert rates.cuda_epoch_s("sc35b", "b2", "jepa") == pytest.approx(0.25 * 165 / 0.85)


def test_rd_d2_timing_row_and_a14(tmp_path):
    """A timing row has no shape decomposition: its step part is the R13 median of
    (t_train_s + t_other_s), the rest of the steady epoch does not scale (RD-D2). A14's
    late-window epoch replaces / D for the row and everything scaled from it (RD-D6)."""
    rid = "p1-sc35-b1-jepa-s0"
    _timing(tmp_path, rid, 331, wall=119.3, gpu=90.0, t_train=99.3, t_val=20.0)
    rates = _rates(tmp_path, 0.85, {rid: None})
    assert rates.epoch_s("sc35", "b1", "jepa") == pytest.approx(119.3 / 0.85, rel=1e-12)
    assert rates.epoch_s("sc35b", "b1", "jepa") == pytest.approx((0.3 * 165 + 20.0) / 0.85)
    late = _rates(tmp_path, 0.85, {rid: 130.0})
    factor = 130.0 / 119.3  # the late window, no further / D
    assert late.epoch_s("sc35", "b1", "jepa") == pytest.approx(130.0, rel=1e-12)
    assert late.epoch_s("sc35b", "b1", "jepa") == pytest.approx((0.3 * 165 + 20.0) * factor)
    assert late.cuda_epoch_s("sc35c", "b1", "jepa") == pytest.approx(90.0 * 82 / 331 * factor)
    with pytest.raises(ValueError, match="a14"):
        _rates(tmp_path, 0.85, {})  # every timing/smoke run must be measured for A14


# --------------------------------------------------------------------------- RD-D1 (D T-10)


def test_rd_d1_s_projection(tmp_path):
    """D T-10 at D = 1: P cap 300, P epoch 10.0 s wall / 8.0 s cuda, S epoch 4.0 / 3.0.
    cap_S_proj = 300 x 8.0 = 2,400 GPU-s; a plateau at 120 epochs costs 120 x 4.0 / 3600 =
    0.1333 h (0.1569 h at D = 0.85); a censored pilot costs cap_S_proj_wall = 2400 x 4/3 s =
    0.8889 h; an S sweep point is 0.25 of that."""
    _timing(tmp_path, "p1-forda-b1-jepa-s0", 12, wall=10.0, gpu=8.0)
    a14 = {"p1-forda-b1-jepa-s0": None}
    plateau = s_pilot_summary(
        s_pilot_dir(
            tmp_path,
            "p1-forda-b1-sup-s0",
            stopped_by="plateau",
            walls=[4.0] * 120,
            gpus=[3.0] * 120,
            best_epoch=100,
        )
    )
    censored = s_pilot_summary(
        s_pilot_dir(
            tmp_path / "c",
            "p1-forda-b1-sup-s0",
            stopped_by="epoch_cap",
            walls=[4.0] * 300,
            gpus=[3.0] * 300,
            best_epoch=300,
        )
    )
    rates, cell = _rates(tmp_path, 1.0, a14), Cell.of("forda__b1")
    assert g3.p_run_h(rates, cell, 300) == pytest.approx(300 * 10.0 / 3600)
    assert g3.cap_s_proj_gpu_s(rates, cell, 300) == pytest.approx(2400.0, rel=1e-12)
    assert g3.cap_s_proj_wall_h(rates, cell, plateau, 300) == pytest.approx(2400 * 4 / 3 / 3600)
    assert g3.s_run_h(rates, cell, plateau, 300) == pytest.approx(120 * 4.0 / 3600, rel=1e-12)
    assert g3.s_run_h(rates, cell, plateau, 300) == pytest.approx(0.1333, abs=5e-5)
    assert g3.s_run_h(rates, cell, censored, 300) == pytest.approx(0.8889, abs=5e-5)
    hot = _rates(tmp_path, 0.85, a14)
    assert g3.s_run_h(hot, cell, plateau, 300) == pytest.approx(0.1569, abs=5e-5)
    # The stop epoch is what a run pays, but never more than cap_S in wall terms.
    long = s_pilot_summary(
        s_pilot_dir(
            tmp_path / "l",
            "p1-forda-b1-sup-s0",
            stopped_by="plateau",
            walls=[4.0] * 900,
            gpus=[3.0] * 900,
            best_epoch=880,
        )
    )
    assert g3.s_run_h(rates, cell, long, 300) == pytest.approx(2400 * 4 / 3 / 3600)


def test_rd_d1_b2_b3_from_shape_pass(tmp_path):
    """The pilot is b1 only: a b2 S run pays the pilot's stop epoch at the b2 S shape-pass epoch
    (7.5 s), not the pilot's (4.0 s); its cap_S_proj is the b2 P run's CUDA seconds (8.0/epoch)
    converted with the b1 pilot's wall/cuda."""
    _timing(tmp_path, "p1-forda-b1-jepa-s0", 12, wall=10.0, gpu=8.0)
    _shape(tmp_path, "p1-forda-b2-jepa-s0-shape", spe=12, steps=12, t_train=10.0, gpu=8.0)
    _shape(tmp_path, "p1-forda-b2-sup-s0-shape", spe=12, steps=12, t_train=6.0, gpu=5.0)
    pilot = s_pilot_summary(
        s_pilot_dir(
            tmp_path,
            "p1-forda-b1-sup-s0",
            stopped_by="plateau",
            walls=[4.0] * 120,
            gpus=[3.0] * 120,
            best_epoch=100,
        )
    )
    rates = _rates(tmp_path, 1.0, {"p1-forda-b1-jepa-s0": None})
    b2 = Cell.of("forda__b2")
    assert rates.epoch_s("forda", "b2", "sup") == pytest.approx(7.5)
    assert g3.s_run_h(rates, b2, pilot, 300) == pytest.approx(120 * 7.5 / 3600, rel=1e-12)
    assert g3.cap_s_proj_wall_h(rates, b2, pilot, 300) == pytest.approx(300 * 8.0 * 4 / 3 / 3600)


# --------------------------------------------------------------------------- RD-D3 (D T-20)


def test_rd_d3_tests(tmp_path):
    """D T-20: row1/timing 6.0, row2/smoke-pair 3.4, row2/g2-debug 2.0, row3/rebench 1.0 and
    reserve/phase-smoke 1.2 give (i) 12.4 (G2 debugging is paid out of (i), R-f) and (ii) adds
    1.2. A row10+ charge is no "row1/" spend (the prefix ends in "/")."""
    path = tmp_path / "budget.csv"
    for k, (cat, h) in enumerate(
        [
            ("row1/timing", 6.0),
            ("row2/smoke-pair", 3.4),
            ("row2/g2-debug", 2.0),
            ("row3/rebench", 1.0),
            ("reserve/phase-smoke", 1.2),
            ("row13/eval", 0.7),
        ]
    ):
        charge(
            path,
            run_id=f"r{k}",
            attempt=1,
            category=cat,
            wall_s=h * 3600,
            cuda_gpu_s=0.0,
            start_utc="2026-11-19T00:00:00.000Z",
            end_utc="2026-11-19T01:00:00.000Z",
            outcome="done",
            code_commit="0" * 40,
        )
    assert g3.test_i(path, 0.0) == pytest.approx(12.4, abs=1e-9)
    assert g3.test_i(path, 100.0) == pytest.approx(112.4, abs=1e-9)
    assert g3.test_ii(path, 12.4) - 12.4 == pytest.approx(1.2, abs=1e-9)


# --------------------------------------------------------------------------- RD-D4


def _pilot(slot: str, walls: list[float], gpus: list[float], stopped_by: str = "plateau"):
    """An in-memory S pilot, as ``s_pilot_summary`` returns it."""
    return SPilot(
        slot=slot,
        stopped_by=stopped_by,
        epochs_trained=len(walls),
        best_epoch=len(walls) - 5 if walls else None,
        censored=stopped_by != "plateau",
        epoch_wall_s=tuple(walls),
        gpu_s_epoch=tuple(gpus),
        wall_per_cuda=sum(walls) / sum(gpus) if sum(gpus) > 0 else math.nan,
    )


def _d4_world():
    """forda b1 (P epoch 10 s, S epoch 2 s) and the cifar100 b1 anchor (the R16 reference, 60 s)."""
    rows = {
        ("forda", "b1", "jepa", 256): _row(10.0),
        ("forda", "b1", "sup", 256): _row(2.0),
        ("cifar100", "b1", "jepa", 256): _row(60.0, spe=175, kind="smoke"),
    }
    pilot = _pilot("forda", [2.0] * 50, [2.0] * 50)
    return (
        Rates(d=1.0, rows=rows),
        (Cell.of("forda__b1"), Cell.of("cifar100__b1")),
        {"forda": pilot},
    )


def test_rd_d4_rows_13_14():
    """Row 14 = 0 h with its reason. Row 13 per probed checkpoint (12 per grid cell, 4 per anchor):
    extraction = extract_s / (CIFAR b1 jepa epoch) x the cell's epoch x (n_train+n_val+n_test)/
    n_train, plus the audit (0.05 h over 78 P runs) and the attentive delta (A44 midpoint 2.5 h
    over the 24 grid cells); the CPU fits (probe_fits_s x n_train/45,000) are reported, never
    charged (X1). extract_s and probe_fits_s are the medians over the two smoke runs."""
    h, reason = g3.row14_h()
    assert h == 0.0 and "snapshot" in reason
    rates, (forda, cifar), pilots = _d4_world()
    et = _eval_timing((30.0, 34.0), (40.0, 44.0))
    ext_f = 32.0 / 60.0 * 10.0 * (3241 + 360 + 1320) / 3241
    ext_c = 32.0 * (45000 + 5000 + 10000) / 45000
    audit = 3 * 0.05 / 78
    want = 12 * ext_f / 3600 + audit + 2.5 / 24 + 4 * ext_c / 3600 + audit
    assert g3.row13_h(rates, (forda, cifar), et) == pytest.approx(want, rel=1e-12)
    plans = {p.cell_id: p for p in g3.cell_plans(rates, (forda, cifar), pilots, et)}
    assert plans["forda__b1"].planned_eval_ckpt_h == pytest.approx(ext_f / 3600 + audit / 12)
    assert plans["forda__b1"].planned_att_h == pytest.approx(2.5 / 24)
    assert plans["cifar100__b1"].planned_eval_ckpt_h == pytest.approx(ext_c / 3600 + audit / 4)
    assert plans["cifar100__b1"].planned_att_h == 0.0
    assert plans["forda__b1"].cpu_fit_h == pytest.approx(12 * 42.0 * 3241 / 45000 / 3600)
    assert plans["cifar100__b1"].cpu_fit_h == pytest.approx(4 * 42.0 / 3600)
    # X1: the fits never reach the charged row.
    slower = _eval_timing((30.0, 34.0), (400.0, 440.0))
    assert g3.row13_h(rates, (forda, cifar), slower) == pytest.approx(want, rel=1e-12)
    with pytest.raises(ValueError, match="45000"):
        g3.row13_h(rates, (forda,), {**et, "n_train": 50000})


def test_n_probed_agrees_with_budget():
    """D T-15 / R-T9b: 12 probed checkpoints per grid cell (P 2+1+1, S 5, R 3), 4 per anchor; the
    same set budget.probed_checkpoints charges at a phase gate."""
    grid, anchor = Cell.of("forda__b1"), Cell.of("cifar100__b3")
    assert (g3.n_probed(grid), g3.n_probed(anchor)) == (12, 4)
    runs = [RunId("p2", "forda", "b1", "jepa", s) for s in g3.P_SEEDS]
    runs += [RunId("p2", "forda", "b1", "sup", s) for s in g3.S_SEEDS]
    runs += [RunId("p2", "forda", "b1", "rand", s) for s in g3.R_SEEDS]
    assert sum(map(probed_checkpoints, runs)) == 12
    assert 24 * 12 + 2 * 4 == 296 and 21 * 12 + 2 * 4 == 260  # D24's L0 / L1 counts


# --------------------------------------------------------------------------- sweeps (D T-6)


def _filed_sweep_plans(sc: str) -> tuple[CellPlan, ...]:
    """Scenario H's filed sweep base per cell: one bare ED P run, S at f = 1."""
    base = {
        "ts": H.TS_P / 27,
        "audiomnist": H.AU_P / 9,
        "sc": H.SC_P / 9 * H.SCFRAC[sc],
        "tab": H.TAB_P / 27,
        "anchor": 0.0,
    }
    plans = []
    for cid in H.grid_cell_ids(sc):
        slot = cid.split("__")[0]
        p = base[H.group("sc35" if slot.startswith("sc35") else slot)]
        plans.append(CellPlan(cid, p, 0.0, 0.25 * p, 0.25 * p * H.F_CAP, 0.0, 0.0, 0.0))
    return tuple(plans)


def test_sweep_h():
    """D T-6 (f = 1): L0-A sum of one P run per cell 32.1667; 3-point 48.25 (> 25 h, so the
    2-point grid applies everywhere) against 2-point 32.1667; L0-B 2-point 26.6667. Anchors run no
    sweep (P6: the LR is pinned)."""
    a, b = _filed_sweep_plans("A"), _filed_sweep_plans("B")
    assert sum(p.planned_gpu_h_P for p in a) == pytest.approx(32.1667, abs=5e-5)
    assert g3.sweep_h(a, 3) == pytest.approx(48.25, abs=1e-9)
    assert g3.sweep_h(a, 3) > 25
    assert g3.sweep_h(a, 2) == pytest.approx(32.1667, abs=5e-5)
    assert g3.sweep_h(b, 2) == pytest.approx(26.6667, abs=5e-5)
    assert g3.sweep_h(b, 2) == pytest.approx(H.sweep_filed("B", 2), abs=1e-9)
    with pytest.raises(ValueError, match="points"):
        g3.sweep_h(a, 1)


# --------------------------------------------------------------------------- scenario H


def test_scenario_h_port_reproduces_the_filed_numbers():
    """The ported closure arithmetic gives the filed L0-B 175.125 / 201.79 and L0-A's 3-point
    48.25 h (closure register section 4.3; digest D T-7)."""
    assert H.matrix_filed("B") == pytest.approx(175.125, abs=1e-9)
    assert H.matrix_filed("B") + H.sweep_filed("B", 2) == pytest.approx(201.7917, abs=5e-5)
    assert H.matrix_filed("A") == pytest.approx(201.3, abs=0.05)
    assert H.sweep_filed("A", 3) == pytest.approx(48.25, abs=1e-9)


def test_cell_plans_sum_to_totals():
    """Scenario H at L0-B: the per-cell columns sum to the totals G3 tests, so the phase gate
    (budget.phase_projection, reading cells.csv) sees the same quantity. Sweeps: sum of points x
    (P + S point). Row 13 (charged, GPU stage only, X1): sum of n_probed x planned_eval_ckpt_h +
    planned_att_h. The filed 3.6 h excludes the fits (linear/kNN on the CPU, A61), so row13_h
    itself is compared with it: 1.0 + 2.5 + 0.05 = 3.55 h, the filed figure being the rounded
    midpoint of A61's 2.6-4.6 h. Each identity within 1e-9."""
    rates, combo, pilots, et = H.model_inputs("B")
    plans = g3.cell_plans(rates, combo.cells, pilots, et)
    assert [p.cell_id for p in plans] == [c.cell_id for c in combo.cells]
    n = {c.cell_id: g3.n_probed(c) for c in combo.cells}
    assert sorted(set(n.values())) == [4, 12] and sum(n.values()) == 296
    for points in (2, 3):
        total = sum(points * (p.planned_sweep_point_h_P + p.planned_sweep_point_h_S) for p in plans)
        assert g3.sweep_h(plans, points) == pytest.approx(total, abs=1e-9)
    row13 = g3.row13_h(rates, combo.cells, et)
    per_cell = sum(n[p.cell_id] * p.planned_eval_ckpt_h + p.planned_att_h for p in plans)
    assert row13 == pytest.approx(per_cell, abs=1e-9)
    assert row13 == pytest.approx(H.EXTRACTION_H + H.ATTENTIVE_MID_H + H.AUDIT_TOTAL_H, abs=1e-9)
    assert H.ROW13 - row13 == pytest.approx(0.05, abs=1e-9)
    assert sum(p.cpu_fit_h for p in plans) > 0  # reported, never charged
    by = {p.cell_id: p for p in plans}
    # Every run costs what scenario H says (P with its validation; S planned, uncensored).
    assert by["forda__b2"].planned_gpu_h_P == pytest.approx(H.TS_P / 27 * (1 + H.R_VAL))
    assert by["forda__b2"].planned_gpu_h_S == pytest.approx(H.TS_S / 45 * (1 + H.S_VAL))
    assert by["jannis__b3"].planned_gpu_h_P == pytest.approx(H.TAB_P / 27)
    assert by["audiomnist__b1"].planned_gpu_h_P == pytest.approx(H.AU_P / 9 * (1 + H.R_AU))
    for anchor in H.ANCHOR_CELLS:
        p = by[anchor]
        assert p.planned_gpu_h_P == pytest.approx(H.ANCHOR / 6 * (1 + H.R_VAL))
        assert (
            p.planned_gpu_h_S,
            p.planned_sweep_point_h_P,
            p.planned_sweep_point_h_S,
            p.planned_att_h,
        ) == (0.0, 0.0, 0.0, 0.0)
    # The column rulings: P point = 0.25 x one P run; S point = 0.25 x cap_S_proj_wall (RD-D1).
    cell = next(c for c in combo.cells if c.cell_id == "sc35b__b1")
    cap = g3.p_epochs(rates, cell)
    assert by["sc35b__b1"].planned_sweep_point_h_P == 0.25 * by["sc35b__b1"].planned_gpu_h_P
    assert by["sc35b__b1"].planned_sweep_point_h_S == pytest.approx(
        0.25 * g3.cap_s_proj_wall_h(rates, cell, pilots["sc35"], cap)
    )


@pytest.mark.parametrize("sc", ["A", "B", "C"])
def test_scenario_h_under_the_readings(sc, tmp_path):
    """Scenario H through the model, at each SpeechCommands choice: test (i) without row 13, and
    the all-in projection, equal the filed arithmetic with each reading applied term by term
    (fixture part 4). At L0-B, where row 13 is 3.55 h, that is 175.712 / 205.070 against the
    filed 175.125 / 201.792: RD-D4 row 14 -3.0 and row 13 -0.05; RD-D2 SC-B P +3.415 and S
    +0.222; the sweep columns +2.691 (P points carry their validation; S points carry the
    pilot's wall/cuda). Test (ii) adds no pre-G3 reserve here (the ledger has none)."""
    rates, combo, pilots, et = H.model_inputs(sc)
    ledger = H.write_ledger(tmp_path / "budget.csv")
    matrix = g3.matrix_h(combo, rates, pilots, et)
    row13 = g3.row13_h(rates, combo.cells, et)
    i = g3.test_i(ledger, matrix)
    allin = g3.allin_h(combo, rates, pilots, et, ledger)
    assert i - row13 == pytest.approx(H.train_model(sc), abs=1e-9)
    assert allin - i == pytest.approx(H.sweep_model(sc, 2), abs=1e-9)
    assert g3.test_ii(ledger, allin) == pytest.approx(allin, abs=1e-12)
    if sc == "B":
        assert row13 == pytest.approx(H.ROW13_MODEL_B, abs=1e-9)
        assert (round(i, 3), round(allin, 3)) == (175.712, 205.07)
        filed = H.matrix_filed("B")
        assert (round(filed, 3), round(filed + H.sweep_filed("B", 2), 3)) == (175.125, 201.792)


# --------------------------------------------------------------------------- Rates details


def test_rates_micro_batch_and_tab_cap():
    """A21: the micro-batch is the largest of 256/128/64 within 3.3 GiB (one row stands when no
    peak is known); the SC variants inherit sc35's. The tabular cap is budget.tabular_time_cap
    over the three families' measured Arm P epochs (D T-2: {30, 25, 35} at 0.85 -> 163), and a
    P run is projected at it; None (< 50 epochs) is infeasible and cannot be projected."""
    gib = 2**30
    big = RateRow(
        kind="shape",
        spe=331,
        epoch_s=50.0,
        proj_epoch_s=50.0,
        cuda_epoch_s=40.0,
        per_step_s=50.0 / 331,
        val_s=0.0,
        snap_s=0.0,
        ckpt_s=0.0,
        peak_vram_bytes=int(3.5 * gib),
    )
    small = RateRow(
        kind="shape",
        spe=331,
        epoch_s=60.0,
        proj_epoch_s=60.0,
        cuda_epoch_s=45.0,
        per_step_s=60.0 / 331,
        val_s=0.0,
        snap_s=0.0,
        ckpt_s=0.0,
        peak_vram_bytes=int(2.0 * gib),
    )
    rows = {("sc35", "b3", "jepa", 256): big, ("sc35", "b3", "jepa", 128): small}
    tab = {
        ("adult", b, "jepa", 256): _row(e, spe=137, d=0.85)
        for b, e in (("b1", 30.0), ("b2", 25.0), ("b3", 35.0))
    }
    rates = Rates(d=0.85, rows={**rows, **tab})
    assert rates.micro_batch("sc35", "b3", "jepa") == 128
    assert rates.micro_batch("sc35c", "b3", "jepa") == 128
    assert rates.epoch_s("sc35", "b3", "jepa") == 60.0
    assert rates.tab_cap("adult") == 163
    adult = Cell.of("adult__b2")
    assert g3.p_epochs(rates, adult) == 163
    assert g3.p_run_h(rates, adult, 163) == pytest.approx(163 * 25.0 / 0.85 / 3600)
    slow = Rates(
        d=0.85,
        rows={("adult", b, "jepa", 256): _row(100.0, spe=137, d=0.85) for b in ("b1", "b2", "b3")},
    )
    assert slow.tab_cap("adult") is None
    with pytest.raises(ValueError, match="infeasible"):
        g3.p_epochs(slow, adult)
    oom = Rates(d=1.0, rows={("sc35", "b3", "jepa", 256): big})
    assert oom.micro_batch("sc35", "b3", "jepa") is None
    with pytest.raises(ValueError, match="micro-batch"):
        oom.epoch_s("sc35", "b3", "jepa")


def test_cell_of_reads_configs_and_manifests():
    c = Cell.of("sc35b__b1")
    assert (c.dataset, c.backbone, c.domain, c.is_anchor) == ("sc35b", "b1", "audio", False)
    assert (c.n_train, c.n_val, c.n_test) == (42422, 9981, 11005)
    assert Cell.of("cifar100__b3").is_anchor
    assert g3.p_epochs(Rates(d=1.0, rows={}), c) == 80  # pr:1970: SC 80
    with pytest.raises(ValueError):
        Cell.of("forda_b1")


def test_censored_pilot_without_epochs_raises():
    """A first-epoch divergence has no wall/cuda to convert cap_S with (G-19): loud, not NaN."""
    rates, (forda, _), _ = _d4_world()
    empty = _pilot("forda", [], [], stopped_by="diverged")
    assert empty.censored and math.isnan(empty.wall_per_cuda)
    with pytest.raises(ValueError, match="wall/cuda"):
        g3.s_run_h(rates, forda, empty, 300)


# --------------------------------------------------------------------------- C G-13


def test_throughput_ref_table(tmp_path):
    """C G-13: the reference is the median img_per_s over epochs >= 6 of a timing run (R13), or
    the single row of a shape run; SC variants use sc35's row. Columns REF_COLUMNS exactly."""
    _timing(tmp_path, "p1-forda-b1-jepa-s0", 12, wall=10.0, gpu=8.0, img=1000.0)
    _shape(
        tmp_path, "p1-sc35-b2-jepa-s0-shape", spe=331, steps=200, t_train=60.0, gpu=50.0, img=2000.0
    )
    assert g3.REF_COLUMNS == (
        "slot",
        "backbone",
        "arm",
        "micro_batch",
        "img_per_s",
        "n_epochs",
        "source",
    )
    ref = g3.ref_table(tmp_path)
    assert all(tuple(r) == g3.REF_COLUMNS for r in ref)
    by = {(r["slot"], r["backbone"], r["arm"]): r for r in ref}
    assert sorted(by) == [
        ("forda", "b1", "jepa"),
        ("sc35", "b2", "jepa"),
        ("sc35b", "b2", "jepa"),
        ("sc35c", "b2", "jepa"),
    ]
    steady = [1000.0 + (e % 2) * 100.0 for e in range(6, 31)]
    assert by[("forda", "b1", "jepa")] == {
        "slot": "forda",
        "backbone": "b1",
        "arm": "jepa",
        "micro_batch": "256",
        "img_per_s": repr(statistics.median(steady)),
        "n_epochs": "25",
        "source": "timing",
    }
    shape = by[("sc35", "b2", "jepa")]
    assert (shape["img_per_s"], shape["n_epochs"], shape["source"]) == ("2000.0", "1", "shape")
    for v in ("sc35b", "sc35c"):
        assert by[(v, "b2", "jepa")] == {**shape, "slot": v}


# --------------------------------------------------------------------------- registry


def test_rd_d1_to_d4_owned_here():
    """X0.2: each of RD-D1 to RD-D4 names this module as its owner and its ID is at the code."""
    text = SRC.read_text(encoding="utf-8")
    for rid in ("RD-D1", "RD-D2", "RD-D3", "RD-D4"):
        assert "analysis/g3_cost.py" in frozen.READINGS[rid].owners
        assert rid in text, rid
