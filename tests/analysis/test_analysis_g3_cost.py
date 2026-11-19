"""G3 cost model (plan Task 18; digest D G-1 to G-4 = RD-D1 to RD-D4, T-1 to T-6, T-10, T-20;
digest C G-13; controller rulings X1, the Task-18 column rulings and R-T18a-e of fix rounds 1-2).

Pinned numbers are quoted from digest D section 6 and recomputed through the code. Two inputs are
used: synthetic P1 run directories built with ``tests/fixtures/p1_runs.py`` (so ``Rates.load``
reads what ``analysis.p1.p1_rates``, the loop and the queue write), and the closure register's
scenario H (``tests/fixtures/g3_scenario_h.py``), whose filed totals and whose values under the
readings are both stated there in the scenario's own terms, independently of this module.
"""

import inspect
import math
import statistics
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fixtures import g3_scenario_h as H
from fixtures.grid_root import grid_config, make_root
from fixtures.p1_runs import (
    MUHI,
    MULO,
    attempts_dir,
    log_row,
    make_run_dir,
    s_pilot_dir,
    write_event_at,
    write_log,
    write_stop,
    write_summary,
)

from jepa_mu.analysis import frozen
from jepa_mu.analysis import g3_cost as g3
from jepa_mu.analysis.g3_cost import Cell, RateRow, Rates
from jepa_mu.analysis.p1 import SPilot, p1_rates, s_pilot_summary
from jepa_mu.runner.budget import charge, probed_checkpoints, tabular_time_cap, thermal_discount
from jepa_mu.runner.p1 import steps_per_epoch
from jepa_mu.runner.plan import RunId

SRC = Path(g3.__file__)
T0 = datetime(2026, 11, 19, tzinfo=UTC)  # attempts_dir's first attempt start (a day apart)


# --------------------------------------------------------------------------- builders


def _charge(
    path: Path,
    run_id: str,
    attempt: int,
    wall_s: float,
    outcome: str = "done",
    category: str = "row1/timing",
) -> None:
    charge(
        path,
        run_id=run_id,
        attempt=attempt,
        category=category,
        wall_s=wall_s,
        cuda_gpu_s=0.0,
        start_utc="2026-11-19T00:00:00.000Z",
        end_utc="2026-11-19T01:00:00.000Z",
        outcome=outcome,
        code_commit="0" * 40,
    )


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
    """A finished timing run: epochs 1-5 slower (R13 ignores them), epochs 6..N at ``wall``. As
    in the loop, ``t_other_s`` is the rest of the epoch, so the components sum to the wall."""
    d = make_run_dir(root, run_id)
    write_summary(d, stopped_by="epoch_cap", epochs=epochs, steps=epochs * spe, spe=spe)
    rows = []
    for e in range(1, epochs + 1):
        slow = 5.0 if e <= 5 else 0.0
        rows.append(
            log_row(
                e,
                e * spe,
                wall + slow,
                gpu_s_epoch=gpu,
                t_train_s=t_train,
                t_val_s=t_val + slow,
                t_other_s=wall - t_train - t_val,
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
    stopped_by: str | None = None,
) -> Path:
    """A finished shape run of ``steps`` steps (``min(200, spe)``); its epoch projects to
    ``t_train/steps * spe + t_val + snap + ckpt`` (``analysis.p1.shape_rate``)."""
    d = make_run_dir(root, run_id)
    stop = stopped_by or ("epoch_cap" if steps == spe else "max_steps")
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


def _launch_ledger(root: Path, launch: float) -> Path:
    """Give every run under ``root`` one fresh, completed queue attempt whose ledger ``wall_s``
    is its logged epochs plus ``launch`` (R-T18c); idempotent, so ``_rates`` can be called twice."""
    ledger = root / "budget.csv"
    for d in sorted(p for p in root.iterdir() if (p / "config.yaml").is_file()):
        events = d / "events.jsonl"
        if events.is_file() and b"attempt_start" in events.read_bytes():
            continue
        write_event_at(d, "attempt_start", T0, attempt=1)
        logged = (d / "train_log.csv").read_text().splitlines()
        col = logged[0].split(",").index("epoch_wall_s")
        _charge(ledger, d.name, 1, sum(float(r.split(",")[col]) for r in logged[1:]) + launch)
    return ledger


def _rates(root: Path, d: float, a14: dict, launch: float = 30.0) -> Rates:
    ledger = _launch_ledger(root, launch)
    return Rates.load(p1_rates(root, root / "p1_rates.csv"), d, a14, root, ledger)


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


def _eval_timing(
    extract: tuple[float, float], fits: tuple[float, float], load: tuple[float, float] = (1.0, 1.0)
) -> dict:
    return {
        "dataset": "cifar100",
        "n_train": 45000,
        "n_val": 5000,
        "runs": {
            rid: {
                "load_s": ld,
                "extract_train_s": x,
                "extract_val_s": 1.0,
                "probe_fits_s": f,
                "total_s": 9.0,
            }
            for rid, x, f, ld in zip((MULO, MUHI), extract, fits, load, strict=True)
        },
    }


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
    rates = Rates(d=1.0, rows={("sc35", "b2", "jepa", 256): _row(331.0, spe=331)}, launch_s=0.0)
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
    # R-T18a: a sweep epoch keeps the steps, the snapshot and the checkpoint, not the validation.
    assert rates.sweep_epoch_s("sc35b", "b2", "jepa") == pytest.approx((0.30 * 165 + 3.0) / 0.85)


def test_rd_d2_timing_row_and_a14(tmp_path):
    """A timing row's parts are its median epoch's (R13): steps (t_train_s + t_other_s), then
    validation, snapshot and checkpoint as logged; only the step part scales (RD-D2). A14's
    late-window epoch replaces / D for the row and everything scaled from it (RD-D6)."""
    rid = "p1-sc35-b1-jepa-s0"
    _timing(tmp_path, rid, 331, wall=119.3, gpu=90.0, t_train=99.3, t_val=20.0)
    rates = _rates(tmp_path, 0.85, {rid: None})
    row = rates.row("sc35", "b1", "jepa")
    assert (row.per_step_s, row.val_s, row.snap_s, row.ckpt_s) == pytest.approx((0.3, 20, 0, 0))
    assert rates.epoch_s("sc35", "b1", "jepa") == pytest.approx(119.3 / 0.85, rel=1e-12)
    assert rates.epoch_s("sc35b", "b1", "jepa") == pytest.approx((0.3 * 165 + 20.0) / 0.85)
    late = _rates(tmp_path, 0.85, {rid: 130.0})
    factor = 130.0 / 119.3  # the late window, no further / D
    assert late.epoch_s("sc35", "b1", "jepa") == pytest.approx(130.0, rel=1e-12)
    assert late.epoch_s("sc35b", "b1", "jepa") == pytest.approx((0.3 * 165 + 20.0) * factor)
    assert late.cuda_epoch_s("sc35c", "b1", "jepa") == pytest.approx(90.0 * 82 / 331 * factor)
    with pytest.raises(ValueError, match="a14"):
        _rates(tmp_path, 0.85, {})  # every timing/smoke run must be measured for A14


@pytest.mark.parametrize(
    ("steady", "mid"),
    [
        # 5 steady epochs: the median is the middle one by wall (10.5 s).
        ([(10.0, 0.5), (12.0, 0.5), (10.5, 1.0), (11.0, 0.5), (9.8, 0.3)], [2]),
        # 6: the mean of the two middle ones (10.5 and 11.0), part by part.
        ([(10.0, 0.5), (12.0, 0.5), (10.5, 1.0), (11.0, 0.5), (9.8, 0.3), (13.0, 0.5)], [2, 3]),
    ],
)
def test_timing_row_decomposes_its_median_epoch(tmp_path, steady, mid):
    """R-T18a needs a timing row's validation apart from its other parts; they are taken from the
    epoch(s) the R13 median selects, so they sum to the rates file's epoch exactly. Each steady
    epoch here is (wall, t_val) with 2.0 s of snapshot on the 12.0 s epoch and 1.0 s of
    checkpoint on the 11.0 s one; the rest is steps."""
    spe, rid = 12, "p1-forda-b1-jepa-s0"
    d = make_run_dir(tmp_path, rid)
    rows, parts = [], []
    for e, (wall, val) in enumerate([(20.0, 5.0)] * 5 + steady, start=1):
        snap, ckpt = (2.0 if wall == 12.0 else 0.0), (1.0 if wall == 11.0 else 0.0)
        train = wall - val - snap - ckpt - 0.2
        rows.append(
            log_row(
                e,
                e * spe,
                wall,
                gpu_s_epoch=8.0,
                t_train_s=train,
                t_val_s=val,
                t_snap_s=snap,
                t_ckpt_s=ckpt,
                t_other_s=0.2,
            )
        )
        if e > 5:
            parts.append(((train + 0.2) / spe, val, snap, ckpt))
    write_summary(d, stopped_by="epoch_cap", epochs=len(rows), steps=len(rows) * spe, spe=spe)
    write_log(d, rows)
    rates = _rates(tmp_path, 1.0, {rid: None})
    row = rates.row("forda", "b1", "jepa")
    order = sorted(range(len(steady)), key=lambda i: steady[i][0])
    want = [statistics.fmean(parts[order[i]][k] for i in mid) for k in range(4)]
    assert (row.per_step_s, row.val_s, row.snap_s, row.ckpt_s) == pytest.approx(want, rel=1e-12)
    assert row.epoch_s == statistics.median(w for w, _ in steady)
    assert rates.sweep_epoch_s("forda", "b1", "jepa") == pytest.approx(
        want[0] * spe + want[2] + want[3], rel=1e-12
    )


# --------------------------------------------------------------------------- RD-D1 (D T-10)


def test_rd_d1_s_projection(tmp_path):
    """D T-10 at D = 1: P cap 300, P epoch 10.0 s wall / 8.0 s cuda, S epoch 4.0 / 3.0.
    cap_S_proj = 300 x 8.0 = 2,400 GPU-s; a plateau at 120 epochs costs 120 x 4.0 / 3600 =
    0.1333 h (0.1569 h at D = 0.85); a censored pilot costs cap_S_proj_wall = 2400 x 4/3 s =
    0.8889 h."""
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


def _sc_world() -> Rates:
    """sc35's Arm P rows (b1 timing, b2 shape) and its b1 S shape row, each with validation."""

    def row(kind: str, per_step: float, val: float, cuda: float) -> RateRow:
        epoch = per_step * 331 + val
        return RateRow(kind, 331, epoch, epoch, cuda, per_step, val, 0.0, 0.0, None)

    rows = {
        ("sc35", "b1", "jepa", 256): row("timing", 0.3, 20.7, 90.0),  # 120.0 s
        ("sc35", "b2", "jepa", 256): row("shape", 0.25, 10.0, 70.0),
        ("sc35", "b1", "sup", 256): row("shape", 0.2, 13.8, 60.0),  # 80.0 s
    }
    return Rates(d=1.0, rows=rows, launch_s=0.0)


def test_rd_d1_variant_wall_ratio_r_t18b():
    """RD-D1 as amended (R-T18b): for SC-B/C the pilot's wall/cuda is rescaled to the variant,
    ratio_v = ratio_pilot x (epoch(v, b1, sup) / epoch(sc35, b1, sup)) / (spe_v / spe_sc35),
    because the variant's validation does not shrink. Pilot 80 s wall / 60 s cuda (4/3); the
    b1 S epoch is 80.0 s at SC-A, 0.2 x 165 + 13.8 = 46.8 s at SC-B, 0.2 x 82 + 13.8 = 30.2 s at
    SC-C. cap_S_proj_wall = cap x CUDA epoch_v x ratio_v, in which the spe ratios cancel:
    80 x 90 x 4/3 x 46.8/80 / 3600 = 1.56 h for sc35b__b1 (0.997 h with the pilot's ratio)."""
    rates = _sc_world()
    plateau = _pilot("sc35", [80.0] * 120, [60.0] * 120)
    censored = _pilot("sc35", [80.0] * 30, [60.0] * 30, stopped_by="diverged")
    sc_a, sc_b, sc_c = Cell.of("sc35__b1"), Cell.of("sc35b__b1"), Cell.of("sc35c__b1")
    ratio_b = 4 / 3 * (46.8 / 80) / (165 / 331)
    assert g3.cap_s_proj_wall_h(rates, sc_a, plateau, 80) == pytest.approx(80 * 90 * 4 / 3 / 3600)
    want_b = 80 * 90 * 165 / 331 * ratio_b / 3600
    assert want_b == pytest.approx(1.56, rel=1e-12)
    assert g3.cap_s_proj_wall_h(rates, sc_b, plateau, 80) == pytest.approx(want_b, rel=1e-12)
    assert g3.cap_s_proj_wall_h(rates, sc_c, plateau, 80) == pytest.approx(
        80 * 90 * 4 / 3 * 30.2 / 80 / 3600, rel=1e-12
    )
    # The same ratio serves every backbone of the variant (the pilot and the sup rows are b1).
    b2 = Cell.of("sc35b__b2")
    assert g3.cap_s_proj_wall_h(rates, b2, plateau, 80) == pytest.approx(
        80 * 70 * 4 / 3 * 46.8 / 80 / 3600, rel=1e-12
    )
    # A censored SC-A pilot prices a variant's S run at the variant's cap_S_proj_wall.
    assert g3.s_run_h(rates, sc_b, censored, 80) == pytest.approx(want_b, rel=1e-12)
    assert g3.s_run_h(rates, sc_a, censored, 80) == pytest.approx(80 * 90 * 4 / 3 / 3600)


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


def test_g3_tests_are_not_collected_and_eval_timing_is_keyword_only():
    """test_i / test_ii are module functions, not pytest tests (M5); eval_timing is keyword-only
    wherever it is taken, so a positional ledger path can never land in it (M8)."""
    assert g3.test_i.__test__ is False and g3.test_ii.__test__ is False
    for fn in (g3.cell_plans, g3.row13_h, g3.matrix_h, g3.allin_h):
        kind = inspect.signature(fn).parameters["eval_timing"].kind
        assert kind is inspect.Parameter.KEYWORD_ONLY, fn.__name__


# --------------------------------------------------------------------------- R-T18c launch


def test_launch_overhead_r_t18c(tmp_path):
    """R-T18c/R-T18e: launch_s is the mean over P1 attempts that started fresh (no ``resume``
    event in the attempt) and completed (``done``) of the attempt's ledger wall_s minus its
    logged epoch_wall_s. Here: a 1-epoch run, 10 s logged in 40 s (30); a 2-epoch run, 200 s in
    250 s (50); a run whose first attempt failed (100 s, out) and whose second resumed (out); a
    1-epoch run, 20 s in 30 s (10); an attempt without a ledger row yet (out). Mean of 30, 50,
    10 = 30."""
    ledger = tmp_path / "budget.csv"
    attempts_dir(tmp_path, "p1-forda-b2-jepa-s0-shape", [[10.0]])
    _charge(ledger, "p1-forda-b2-jepa-s0-shape", 1, 40.0)
    attempts_dir(tmp_path, "p1-sc35-b1-jepa-s0", [[100.0, 100.0]])
    _charge(ledger, "p1-sc35-b1-jepa-s0", 1, 250.0)
    d = attempts_dir(tmp_path, "p1-forda-b1-jepa-s0", [[5.0], [5.0]])
    write_event_at(d, "resume", T0 + timedelta(days=1, seconds=1), epoch=1, step=10)
    _charge(ledger, "p1-forda-b1-jepa-s0", 1, 100.0, outcome="failed")
    _charge(ledger, "p1-forda-b1-jepa-s0", 2, 20.0)
    attempts_dir(tmp_path, "p1-adult-b2-jepa-s0-shape", [[20.0]])
    _charge(ledger, "p1-adult-b2-jepa-s0-shape", 1, 30.0)
    attempts_dir(tmp_path, "p1-adult-b3-jepa-s0-shape", [[20.0]])  # still running: no charge
    assert g3.launch_overhead_s(tmp_path, ledger) == pytest.approx(30.0, rel=1e-12)
    # The value is the attempt's own: its epochs, not the run's, are subtracted.
    _charge(ledger, "p1-adult-b3-jepa-s0-shape", 1, 21.0)
    # 1, 10, 30, 50: the mean 22.75, not the median 20 (R-T18e).
    assert g3.launch_overhead_s(tmp_path, ledger) == pytest.approx(22.75, rel=1e-12)
    with pytest.raises(ValueError, match="R-T18c"):
        g3.launch_overhead_s(tmp_path, tmp_path / "none.csv")  # no ledger: nothing measured
    bad = tmp_path / "bad"
    bad.mkdir()
    attempts_dir(bad, "p1-forda-b2-jepa-s0-shape", [[10.0]])
    _charge(bad / "budget.csv", "p1-forda-b2-jepa-s0-shape", 1, 9.0)
    with pytest.raises(ValueError, match="less than its logged epochs"):
        g3.launch_overhead_s(bad, bad / "budget.csv")


def test_launch_overhead_is_the_mean_r_t18e(tmp_path):
    """R-T18e: G3 multiplies launch_s by every child it launches (270 to 366), so it must price
    their total: n x the mean. Under right skew the median under-prices it. Overheads 10, 10
    and 70 s (one slow cold start): the median is 10, the mean 30, and 3 launches cost 90 s."""
    ledger = tmp_path / "budget.csv"
    rids = (
        "p1-forda-b2-jepa-s0-shape",
        "p1-adult-b2-jepa-s0-shape",
        "p1-adult-b3-jepa-s0-shape",
    )
    overheads = (10.0, 10.0, 70.0)
    for rid, launch in zip(rids, overheads, strict=True):
        attempts_dir(tmp_path, rid, [[20.0]])
        _charge(ledger, rid, 1, 20.0 + launch)
    assert statistics.median(overheads) == 10.0  # what a median reading would give
    measured = g3.launch_overhead_s(tmp_path, ledger)
    assert measured == pytest.approx(30.0, rel=1e-12)
    assert len(overheads) * measured == pytest.approx(sum(overheads), rel=1e-12)


def test_launch_overhead_counts_p1_runs_only(tmp_path):
    """R-T18c: only P1 attempts measure the overhead. A grid run (here a P2 final, its frozen
    layer written by the G3 generator's fixture) with a done, fresh attempt and a ledger row
    is skipped, however large its overhead; a P1 attempt beside it is the whole sample."""
    ledger = tmp_path / "budget.csv"
    runs = tmp_path / "runs"
    runs.mkdir()
    attempts_dir(runs, "p1-forda-b2-jepa-s0-shape", [[10.0]])
    _charge(ledger, "p1-forda-b2-jepa-s0-shape", 1, 40.0)  # 30 s
    rid = "p2-forda-b1-jepa-s0"
    config = grid_config(make_root(tmp_path / "root"), rid)
    d = runs / rid
    d.mkdir()
    (d / "config.yaml").write_bytes(config.read_bytes())
    write_event_at(d, "attempt_start", T0, attempt=1)
    write_log(d, [log_row(1, 10, 10.0, ts_utc="2026-11-19T00:00:10.000Z")])
    _charge(ledger, rid, 1, 1010.0, category="row4/ts-p")  # 1,000 s, were it counted
    assert g3._config(d).run.phase == "p2"  # a valid run directory, not a malformed one
    assert g3.launch_overhead_s(runs, ledger) == pytest.approx(30.0, rel=1e-12)


# --------------------------------------------------------------------------- RD-D4


def _d4_world(launch: float = 0.0):
    """forda b1 (P epoch 10 s, S epoch 2 s) and the cifar100 b1 anchor (the R16 reference, 60 s)."""
    rows = {
        ("forda", "b1", "jepa", 256): _row(10.0),
        ("forda", "b1", "sup", 256): _row(2.0),
        ("cifar100", "b1", "jepa", 256): _row(60.0, spe=175, kind="smoke"),
    }
    pilot = _pilot("forda", [2.0] * 50, [2.0] * 50)
    return (
        Rates(d=1.0, rows=rows, launch_s=launch),
        (Cell.of("forda__b1"), Cell.of("cifar100__b1")),
        {"forda": pilot},
    )


def test_rd_d4_rows_13_14():
    """Row 14 = 0 h with its reason. Row 13 per probed checkpoint (12 per grid cell, 4 per anchor):
    extraction = extract_s / (CIFAR b1 jepa epoch) x the cell's epoch x (n_train+n_val+n_test)/
    n_train, plus load_s (R-T18d), the audit (0.05 h over 78 P runs), one launch per Arm R child
    (R-T18c: 3 x 20 s per grid cell) and the attentive delta (A44 midpoint 2.5 h over the 24 grid
    cells); the CPU fits (probe_fits_s x n_train/45,000) are reported, never charged (X1).
    extract_s, probe_fits_s and load_s are the medians over the two smoke runs."""
    h, reason = g3.row14_h()
    assert h == 0.0 and "snapshot" in reason
    rates, (forda, cifar), pilots = _d4_world(launch=20.0)
    et = _eval_timing((30.0, 34.0), (40.0, 44.0), load=(1.0, 3.0))
    ext_f = 32.0 / 60.0 * 10.0 * (3241 + 360 + 1320) / 3241
    ext_c = 32.0 * (45000 + 5000 + 10000) / 45000
    audit, load, r_launch = 3 * 0.05 / 78, 2.0, 3 * 20.0 / 3600
    want = 12 * (ext_f + load) / 3600 + audit + r_launch + 2.5 / 24
    want += 4 * (ext_c + load) / 3600 + audit
    assert g3.row13_h(rates, (forda, cifar), eval_timing=et) == pytest.approx(want, rel=1e-12)
    plans = {p.cell_id: p for p in g3.cell_plans(rates, (forda, cifar), pilots, eval_timing=et)}
    assert plans["forda__b1"].planned_eval_ckpt_h == pytest.approx(
        (ext_f + load) / 3600 + audit / 12 + r_launch / 12
    )
    assert plans["forda__b1"].planned_att_h == pytest.approx(2.5 / 24)
    assert plans["cifar100__b1"].planned_eval_ckpt_h == pytest.approx(
        (ext_c + load) / 3600 + audit / 4
    )
    assert plans["cifar100__b1"].planned_att_h == 0.0
    assert plans["forda__b1"].cpu_fit_h == pytest.approx(12 * 42.0 * 3241 / 45000 / 3600)
    assert plans["cifar100__b1"].cpu_fit_h == pytest.approx(4 * 42.0 / 3600)
    # X1: the fits never reach the charged row.
    slower = _eval_timing((30.0, 34.0), (400.0, 440.0), load=(1.0, 3.0))
    assert g3.row13_h(rates, (forda, cifar), eval_timing=slower) == pytest.approx(want, rel=1e-12)
    with pytest.raises(ValueError, match="45000"):
        g3.row13_h(rates, (forda,), eval_timing={**et, "n_train": 50000})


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


# --------------------------------------------------------------------------- sweeps and children


def test_child_costs_r_t18a_r_t18c():
    """Each cell column is one child's cost, a launch included (R-T18c, 20 s here), at D 0.85:

    * P final = cap x the full epoch; S final = RD-D1's S run.
    * P sweep point (R-T18a) = ceil(cap/4) epochs of steps, snapshot and checkpoint, no per-epoch
      validation (02:512), plus one truncation extraction of train + val at row 13's rate. forda
      b2: 0.5 s x 12 steps + 0.4 snap + 0.6 ckpt (+ 2.0 val, left out), cap 300 -> 75 epochs.
      adult b2 (the tabular time-cap, D T-2 -> 163 epochs) runs ceil(163/4) = 41.
    * S sweep point = 0.25 x cap_S_proj_wall (RD-D1, literally)."""
    assert [g3.p_sweep_epochs(c) for c in (300, 100, 80, 200, 163, 1)] == [75, 25, 20, 50, 41, 1]
    d, launch = 0.85, 20.0
    forda_p = RateRow("shape", 12, 9.0, 9.0 / d, 5.0, 0.5, 2.0, 0.4, 0.6, None)
    rows = {
        ("forda", "b2", "jepa", 256): forda_p,
        ("forda", "b2", "sup", 256): _row(3.0, d=d),
        ("cifar100", "b1", "jepa", 256): _row(60.0, spe=175, kind="smoke", d=d),
        **{
            ("adult", b, "jepa", 256): _row(e, spe=137, d=d)
            for b, e in (("b1", 30.0), ("b2", 25.0), ("b3", 35.0))
        },
        ("adult", "b2", "sup", 256): _row(10.0, spe=137, d=d),
    }
    rates = Rates(d=d, rows=rows, launch_s=launch)
    pilots = {
        "forda": _pilot("forda", [2.0] * 50, [2.0] * 50),
        "adult": _pilot("adult", [5.0] * 40, [4.0] * 40),
    }
    cells = (Cell.of("forda__b2"), Cell.of("adult__b2"), Cell.of("cifar100__b1"))
    et = _eval_timing((30.0, 34.0), (40.0, 44.0))
    by = {p.cell_id: p for p in g3.cell_plans(rates, cells, pilots, eval_timing=et)}
    lh, ref = launch / 3600, 60.0 / d

    f, fc = by["forda__b2"], cells[0]
    assert f.planned_gpu_h_P == pytest.approx(300 * 9.0 / d / 3600 + lh, rel=1e-12)
    s_f = g3.s_run_h(rates, fc, pilots["forda"], 300)
    assert f.planned_gpu_h_S == pytest.approx(s_f + lh, rel=1e-12)
    trunc_f = 32.0 / ref * (9.0 / d) * (3241 + 360) / 3241 / 3600
    assert f.planned_sweep_point_h_P == pytest.approx(
        75 * (6.0 + 0.4 + 0.6) / d / 3600 + trunc_f + lh, rel=1e-12
    )
    cap_wall_f = g3.cap_s_proj_wall_h(rates, fc, pilots["forda"], 300)
    assert cap_wall_f == pytest.approx(300 * 5.0 / d / 3600, rel=1e-12)  # wall/cuda 1.0
    assert f.planned_sweep_point_h_S == pytest.approx(0.25 * cap_wall_f + lh, rel=1e-12)

    a, ac = by["adult__b2"], cells[1]
    assert g3.p_epochs(rates, ac) == 163
    n_tr, n_va = ac.n_train, ac.n_val
    trunc_a = 32.0 / ref * (25.0 / d) * (n_tr + n_va) / n_tr / 3600
    assert a.planned_sweep_point_h_P == pytest.approx(41 * 25.0 / d / 3600 + trunc_a + lh)
    cap_wall_a = 163 * 25.0 / d * 5 / 4 / 3600
    assert a.planned_sweep_point_h_S == pytest.approx(0.25 * cap_wall_a + lh, rel=1e-12)

    anchor = by["cifar100__b1"]
    assert anchor.planned_gpu_h_P == pytest.approx(200 * 60.0 / d / 3600 + lh, rel=1e-12)
    assert (anchor.planned_gpu_h_S, anchor.planned_sweep_point_h_P) == (0.0, 0.0)
    assert anchor.planned_sweep_point_h_S == 0.0


def test_sweep_h():
    """M4: through cell_plans on scenario H. L0-A's 3-point sweep is above 25 h (so the 2-point
    grid applies everywhere, D T-6's rule), and each sweep equals the fixture's oracle; a point
    count other than 2 or 3 raises."""
    plans = {}
    for sc in ("A", "B"):
        rates, combo, pilots, et = H.model_inputs(sc)
        plans[sc] = g3.cell_plans(rates, combo.cells, pilots, eval_timing=et)
    assert g3.sweep_h(plans["A"], 3) > 25
    assert g3.sweep_h(plans["A"], 3) == pytest.approx(H.sweep_model("A", 3), abs=1e-9)
    assert g3.sweep_h(plans["A"], 2) == pytest.approx(H.sweep_model("A", 2), abs=1e-9)
    assert g3.sweep_h(plans["B"], 2) == pytest.approx(H.sweep_model("B", 2), abs=1e-9)
    with pytest.raises(ValueError, match="points"):
        g3.sweep_h(plans["A"], 1)


# --------------------------------------------------------------------------- scenario H


def test_scenario_h_port_reproduces_the_filed_numbers():
    """The ported closure arithmetic gives the filed L0-B 175.125 / 201.79 and L0-A's 3-point
    48.25 h (closure register section 4.3; digest D T-7)."""
    assert H.matrix_filed("B") == pytest.approx(175.125, abs=1e-9)
    assert H.matrix_filed("B") + H.sweep_filed("B", 2) == pytest.approx(201.7917, abs=5e-5)
    assert H.matrix_filed("A") == pytest.approx(201.3, abs=0.05)
    assert H.sweep_filed("A", 3) == pytest.approx(48.25, abs=1e-9)
    # The variants' definitions, ported (T28_PINS rests on them): L1 as 2 tabular slots (digest
    # D T-7), high validation and B2/B3 x1.25 (register section 4.3), each filed to 0.1 h.
    filed = {
        ("A", 2, H.CENTRAL): (183.2, 210.6),
        ("B", 2, H.CENTRAL): (157.0, 178.9),
        ("C", 2, H.CENTRAL): (143.9, 163.0),
        ("B", 3, H.HIGH_VAL): (178.9, 205.5),
        ("C", 3, H.B23_125): (172.7, 200.6),
    }
    for (sc, slots, v), pins in filed.items():
        m = H.matrix_filed(sc, slots, v)
        assert (round(m, 1), round(m + H.sweep_filed(sc, 2, slots, v), 1)) == pins, (sc, slots, v)


def test_cell_plans_sum_to_totals():
    """Scenario H at L0-B: the per-cell columns sum to the totals G3 tests, so the phase gate
    (budget.phase_projection, reading cells.csv) sees the same quantity. Sweeps: sum of points x
    (P + S point). Row 13 (charged, GPU stage only, X1): sum of n_probed x planned_eval_ckpt_h +
    planned_att_h. Each identity within 1e-9."""
    rates, combo, pilots, et = H.model_inputs("B")
    plans = g3.cell_plans(rates, combo.cells, pilots, eval_timing=et)
    assert [p.cell_id for p in plans] == [c.cell_id for c in combo.cells]
    n = {c.cell_id: g3.n_probed(c) for c in combo.cells}
    assert sorted(set(n.values())) == [4, 12] and sum(n.values()) == 296
    for points in (2, 3):
        total = sum(points * (p.planned_sweep_point_h_P + p.planned_sweep_point_h_S) for p in plans)
        assert g3.sweep_h(plans, points) == pytest.approx(total, abs=1e-9)
    row13 = g3.row13_h(rates, combo.cells, eval_timing=et)
    per_cell = sum(n[p.cell_id] * p.planned_eval_ckpt_h + p.planned_att_h for p in plans)
    assert row13 == pytest.approx(per_cell, abs=1e-9)
    assert row13 == pytest.approx(H.row13_model("B"), abs=1e-9)
    assert sum(p.cpu_fit_h for p in plans) > 0  # reported, never charged
    by = {p.cell_id: p for p in plans}
    lh = H.LAUNCH_H
    # Every final costs what scenario H says (P with its validation; S planned), plus a launch.
    assert by["forda__b2"].planned_gpu_h_P == pytest.approx(H.TS_P / 27 * (1 + H.R_VAL) + lh)
    assert by["forda__b2"].planned_gpu_h_S == pytest.approx(H.TS_S / 45 * (1 + H.S_VAL) + lh)
    assert by["jannis__b3"].planned_gpu_h_P == pytest.approx(H.TAB_P / 27 + lh)
    assert by["audiomnist__b1"].planned_gpu_h_P == pytest.approx(H.AU_P / 9 * (1 + H.R_AU) + lh)
    for anchor in H.ANCHOR_CELLS:
        p = by[anchor]
        assert p.planned_gpu_h_P == pytest.approx(H.ANCHOR / 6 * (1 + H.R_VAL) + lh)
        assert (
            p.planned_gpu_h_S,
            p.planned_sweep_point_h_P,
            p.planned_sweep_point_h_S,
            p.planned_att_h,
        ) == (0.0, 0.0, 0.0, 0.0)
    # R-T18a / RD-D1 at sc35b__b1: P point = 20 epochs of steps only (SC 80 -> 20) + a train+val
    # extraction + a launch; S point = 0.25 x cap_S_proj_wall (variant ratio, R-T18b) + a launch.
    cell = next(c for c in combo.cells if c.cell_id == "sc35b__b1")
    v = 165 / 331
    steps_h = 20 * H.SC_P / 9 / 80 * v
    assert by["sc35b__b1"].planned_sweep_point_h_P > steps_h + lh
    assert by["sc35b__b1"].planned_sweep_point_h_S == pytest.approx(
        0.25 * g3.cap_s_proj_wall_h(rates, cell, pilots["sc35"], 80) + lh
    )
    assert g3.cap_s_proj_wall_h(rates, cell, pilots["sc35"], 80) == pytest.approx(
        H.SC_P / 9 * (v + H.S_VAL)
    )


@pytest.mark.parametrize(
    ("sc", "pins"),
    [("A", (201.332, 235.294)), ("B", (178.607, 207.024)), ("C", (167.271, 192.919))],
)
def test_scenario_h_under_the_readings(sc, pins, tmp_path):
    """Scenario H through the model at each SpeechCommands choice equals the fixture's oracle
    (``train_model`` + ``row13_model`` for test (i), plus ``sweep_model`` for the all-in), which
    re-derives each term in the scenario's own terms without this module. Test (ii) adds no pre-G3
    reserve here (the ledger has none). These pins supersede the plan's pre-reading digest figures
    for scenario H (controller, fix round 1).

    L0-B against the filed 175.125 / 201.792. The readings first give 175.712 / 202.895: row 14
    -3.0 (RD-D4); row 13 -0.05 (3.55 h of components against 3.6); RD-D2 SC-B P +3.415 and S
    +0.222; and sweeps of 27.183 h against 26.667 (R-T18a: P points without per-epoch validation,
    SC-B at its spe; S points at the pilot's wall/cuda 1.04). Then, each with its own number:

    * launch, 37.5 s per child (the fixture's LAUNCH_S, digest A's Arm R midpoint):
      198 finals and anchor runs +2.0625 h and 72 Arm R runs +0.75 h in (i); 96 sweep points
      +1.0 h in the sweeps;
    * load_s, 1.0 s per probed checkpoint x 296: +0.0822 h in (i);
    * the sweep's truncation extraction, train + val once per P point x 48: +0.1244 h;
    * the SC-B wall ratio (R-T18b), (v + 0.04) / v = 1.0802 against 1.04 on the 6 SC-B S points:
      +0.1103 h.

    So (i) = 175.712 + 2.0625 + 0.75 + 0.0822 = 178.607 and the all-in = 202.895 + 2.8947 +
    1.0 + 0.1244 + 0.1103 = 207.024."""
    rates, combo, pilots, et = H.model_inputs(sc)
    ledger = H.write_ledger(tmp_path / "budget.csv")
    matrix = g3.matrix_h(combo, rates, pilots, eval_timing=et)
    row13 = g3.row13_h(rates, combo.cells, eval_timing=et)
    i = g3.test_i(ledger, matrix)
    allin = g3.allin_h(combo, rates, pilots, ledger, eval_timing=et)
    assert row13 == pytest.approx(H.row13_model(sc), abs=1e-9)
    assert i - row13 == pytest.approx(H.train_model(sc), abs=1e-9)
    assert allin - i == pytest.approx(H.sweep_model(sc, 2), abs=1e-9)
    assert g3.test_ii(ledger, allin) == pytest.approx(allin, abs=1e-12)
    assert (round(i, 3), round(allin, 3)) == pins
    if sc == "B":
        filed = H.matrix_filed("B")
        assert (round(filed, 3), round(filed + H.sweep_filed("B", 2), 3)) == (175.125, 201.792)


# Task 28's walk pins (D T-7, T-8, T-21), as T28_PINS states them (3 dp): the choice, its (i)/(ii)
# headroom, and the combinations each digest case names. Every variant runs the 2-point grid and
# its L1 drops jannis.
T28_EXPECTED = {
    "T-7": {
        "choice": "L0-B",
        "headroom": (1.393, 32.976),
        "rows": {
            "L0-A": (201.332, 235.294),
            "L0-B": (178.607, 207.024),
            "L0-C": (167.271, 192.919),
            "L1-A": (182.408, 211.358),
            "L1-B": (159.683, 183.088),
            "L1-C": (148.347, 168.983),
        },
    },
    "T-8 high validation": {
        "choice": "L0-C",
        "headroom": (8.157, 42.508),
        "rows": {"L0-B": (183.168, 211.586), "L0-C": (171.843, 197.492)},
    },
    "T-8 B2/B3 x1.25": {
        "choice": "L0-C",
        "headroom": (1.127, 33.666),
        "rows": {"L0-B": (191.597, 222.289), "L0-C": (178.873, 206.334)},
    },
    "T-21": {
        "choice": "L0-C",
        "headroom": (7.729, 42.081),
        "rows": {"L0-B": (183.607, 212.024), "L0-C": (172.271, 197.919)},
    },
}


@pytest.mark.parametrize("name", list(T28_EXPECTED))
def test_t28_pins_are_the_models_figures(name, tmp_path):
    """T28_PINS (the fixture's oracle, never this module) against the model: on each variant's
    inputs, at every combination L0-A ... L2-C, the model's test (i) and (ii) equal the oracle's
    within 1e-9 h, and the pinned figures round to the expected values. L2-x = L1-x, because the
    2-point grid already applies everywhere (L0-A's 3-point estimate is above 25 h)."""
    pin, want, v = H.T28_PINS[name], T28_EXPECTED[name], H.VARIANTS[name]
    ledger = H.write_ledger(tmp_path / "budget.csv", v)
    for combo_name, (i, ii, ok) in pin["rows"].items():
        level, sc = combo_name.split("-")
        rates, combo, pilots, et = H.model_inputs(sc, v, None if level == "L0" else "jannis")
        model_i = g3.test_i(ledger, g3.matrix_h(combo, rates, pilots, eval_timing=et))
        model_ii = g3.test_ii(ledger, g3.allin_h(combo, rates, pilots, ledger, eval_timing=et))
        assert (model_i, model_ii) == (pytest.approx(i, abs=1e-9), pytest.approx(ii, abs=1e-9))
        assert ok == (i <= 180 and ii <= 240)
        if level == "L2":
            assert (i, ii) == pin["rows"][f"L1-{sc}"][:2]
    assert pin["sweep_3pt_L0A_h"] > 25 and pin["points"] == 2
    assert pin["dropped"] == "jannis"
    assert pin["choice"] == want["choice"]
    assert tuple(round(h, 3) for h in pin["headroom"]) == want["headroom"]
    for combo_name, pins in want["rows"].items():
        assert tuple(round(x, 3) for x in pin["rows"][combo_name][:2]) == pins, combo_name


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
    rates = Rates(d=0.85, rows={**rows, **tab}, launch_s=0.0)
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
        launch_s=0.0,
    )
    assert slow.tab_cap("adult") is None
    with pytest.raises(ValueError, match="infeasible"):
        g3.p_epochs(slow, adult)
    oom = Rates(d=1.0, rows={("sc35", "b3", "jepa", 256): big}, launch_s=0.0)
    assert oom.micro_batch("sc35", "b3", "jepa") is None
    with pytest.raises(ValueError, match="micro-batch"):
        oom.epoch_s("sc35", "b3", "jepa")
    with pytest.raises(ValueError, match="launch_s"):
        Rates(d=1.0, rows={}, launch_s=math.nan)


def test_cell_of_reads_configs_and_manifests():
    c = Cell.of("sc35b__b1")
    assert (c.dataset, c.backbone, c.domain, c.is_anchor) == ("sc35b", "b1", "audio", False)
    assert (c.n_train, c.n_val, c.n_test) == (42422, 9981, 11005)
    assert Cell.of("cifar100__b3").is_anchor
    assert g3.p_epochs(Rates(d=1.0, rows={}, launch_s=0.0), c) == 80  # pr:1970: SC 80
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
    the single row of a shape run; SC variants use sc35's row. Columns REF_COLUMNS exactly. The
    run selection is the rates file's (I4: one helper, analysis.p1.rate_runs): a shape run that
    stopped before its horizon is in neither."""
    _timing(tmp_path, "p1-forda-b1-jepa-s0", 12, wall=10.0, gpu=8.0, img=1000.0)
    _shape(
        tmp_path, "p1-sc35-b2-jepa-s0-shape", spe=331, steps=200, t_train=60.0, gpu=50.0, img=2000.0
    )
    _shape(
        tmp_path,
        "p1-forda-b3-jepa-s0-shape",
        spe=12,
        steps=7,
        t_train=6.0,
        gpu=5.0,
        stopped_by="nonfinite",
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
    rates_csv = p1_rates(tmp_path, tmp_path / "p1_rates.csv").read_text().splitlines()[1:]
    in_rates = {tuple(line.split(",")[:3]) for line in rates_csv}
    assert in_rates == {k for k in by if k[0] not in g3.SC_VARIANTS}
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
    assert "ratio_v" in frozen.READINGS["RD-D1"].reading  # R-T18b's amendment
