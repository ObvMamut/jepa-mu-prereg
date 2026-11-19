"""P1 pilot analysis (plan Task 15a; digest 05 §1.6-§1.8, rulings R13, R15, R16).

Every run directory here is synthetic: a committed P1 config copied in as ``config.yaml`` (the
run.py copy), a ``train_summary.json``, a ``train_log.csv`` written through ``utils.log.CsvLog``
with the loop's 17 columns, and a ``mediators.jsonl`` written through ``utils.log.JsonlLog`` as
``asdict(Snapshot) | {"encoder": "online"}``. Those are the formats the parallel tasks (9, 14b)
write, so these tests pin what ``analysis.p1`` reads without running the loop or the runner.
The builders live in ``tests/fixtures/p1_runs.py`` (plan Task 7), shared with the G3 tests. Task 7
adds the S-pilot reader, A14's late window (RD-D6, attempts per R18) and ``p1_complete``.
``analysis.p1`` imports ``runner.run`` (for ``read_status``) and ``runner.queue`` (for
``read_queue``). Against an import cycle, the run path (queue, run, budget, throughput) imports
only ``analysis.results_io``; ``runner.grid`` also reads the G3 record and frozen readings.
"""

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from fixtures.p1_runs import (
    LOG_COLUMNS,
    MUHI,
    MULO,
    REPO,
    S0,
    SMOKE_SPE,
    TIMING_RUN,
    attempts_dir,
    drop_snapshot,
    log_row,
    make_run_dir,
    s_pilot_dir,
    set_state,
    shape_dir,
    smoke_dir,
    snap,
    timing_dir,
    write_log,
    write_mediators,
    write_queue_file,
    write_stop,
    write_summary,
)

from jepa_mu.analysis import p1
from jepa_mu.data.masks import MASK_SPECS
from jepa_mu.data.tokenizers import TOKENIZER_SPECS
from jepa_mu.mediators.snapshots import snapshot_steps
from jepa_mu.models.encoders import build_encoder
from jepa_mu.models.recipes import load_recipe
from jepa_mu.runner.budget import tabular_time_cap
from jepa_mu.train.checkpoint import write_weights
from jepa_mu.train.data import SplitTensors, TrainData
from jepa_mu.train.loop import TRAIN_LOG_COLUMNS
from jepa_mu.utils.log import atomic_write_json, event

GIB = 2**30
CPU = torch.device("cpu")


def test_fixture_log_columns_are_the_loops():
    """tests/fixtures/p1_runs.py restates the loop's columns (it must not import the loop to
    stay a plain format fixture); this pins the restatement to the real tuple."""
    assert LOG_COLUMNS == TRAIN_LOG_COLUMNS


def test_steady_state():
    rows = [{"epoch": str(e), "epoch_wall_s": repr(12.0 if e <= 5 else 10.0)} for e in range(1, 31)]
    out = p1.steady_state_epoch_s(rows)
    assert out["steady_s"] == 10.0  # median over epochs 6..30
    assert out["mean_1_5_s"] == 12.0
    assert out["mean_s"] == pytest.approx((5 * 12.0 + 25 * 10.0) / 30)
    assert out["max_s"] == 12.0
    assert out["n_epochs"] == 30
    # Only epochs 6..N count: over all 8 epochs the median would be 12, over 6..8 it is 10.
    short = [{"epoch": str(e), "epoch_wall_s": "12.0" if e <= 5 else "10.0"} for e in range(1, 9)]
    assert p1.steady_state_epoch_s(short)["steady_s"] == 10.0


def test_steady_state_rejects_gaps_and_blank_walls():
    rows = [{"epoch": str(e), "epoch_wall_s": "10.0"} for e in (1, 2, 4)]
    with pytest.raises(ValueError, match="epochs"):
        p1.steady_state_epoch_s(rows)
    with pytest.raises(ValueError, match="epoch_wall_s"):
        p1.steady_state_epoch_s([{"epoch": "1", "epoch_wall_s": ""}])


def test_steady_state_short_run_has_no_steady_value():
    """A run that stopped before epoch 6 (e.g. a diverged timing run) has no steady state."""
    out = p1.steady_state_epoch_s([{"epoch": str(e), "epoch_wall_s": "9.0"} for e in (1, 2, 3)])
    assert out["steady_s"] is None and out["mean_1_5_s"] == 9.0


# --------------------------------------------------------------------------- micro-batch


def test_choose_micro_batch():
    assert p1.choose_micro_batch({256: int(3.5 * GIB), 128: int(1.9 * GIB)}) == 128
    assert (
        p1.choose_micro_batch({256: int(3.5 * GIB), 128: int(3.4 * GIB), 64: int(3.31 * GIB)})
        is None
    )
    assert p1.choose_micro_batch({256: int(1.12 * GIB), 128: int(0.7 * GIB)}) == 256
    # The envelope is inclusive: measured peak <= 3.3 GiB fits (prereg §12.2, A12).
    assert p1.choose_micro_batch({256: math.floor(3.3 * GIB)}) == 256
    assert p1.choose_micro_batch({}) is None
    with pytest.raises(ValueError, match="micro-batch"):
        p1.choose_micro_batch({100: GIB})


# --------------------------------------------------------------------------- G2


def test_g2_verdict_pass(tmp_path):
    lo = smoke_dir(tmp_path, MULO, slope=0.1, count=3)
    hi = smoke_dir(tmp_path, MUHI, slope=0.5, count=12)
    v = p1.g2_verdict(lo, hi)
    assert v.passed and v.reasons == () and v.notes == ()
    assert v.finished == {"mulo": True, "muhi": True}
    assert v.slopes["mulo"] == pytest.approx(0.1) and v.slopes["muhi"] == pytest.approx(0.5)
    assert v.counts == {"mulo": 3, "muhi": 12}
    assert v.class_agrees == {"mulo": True, "muhi": True}


def test_g2_verdict_equal_slopes_fail(tmp_path):
    lo = smoke_dir(tmp_path, MULO, slope=0.3, count=3)
    hi = smoke_dir(tmp_path, MUHI, slope=0.3, count=12)
    v = p1.g2_verdict(lo, hi)
    assert not v.passed
    assert v.reasons == ("slope_not_greater",)  # a tie is a fail (strict)


def test_g2_verdict_equal_counts_fail(tmp_path):
    lo = smoke_dir(tmp_path, MULO, slope=0.1, count=5)
    hi = smoke_dir(tmp_path, MUHI, slope=0.5, count=5)
    v = p1.g2_verdict(lo, hi)
    assert not v.passed and v.reasons == ("count_not_greater",)


def test_g2_verdict_74_epochs_fail(tmp_path):
    lo = smoke_dir(tmp_path, MULO, slope=0.1, count=3)
    hi = smoke_dir(tmp_path, MUHI, slope=0.5, count=12, epochs=74)
    v = p1.g2_verdict(lo, hi)
    assert not v.passed
    assert v.finished == {"mulo": True, "muhi": False}
    assert "not_finished_muhi" in v.reasons and "epochs_not_75_muhi" in v.reasons
    assert not any(r.endswith("_mulo") for r in v.reasons)


def test_g2_verdict_nan_val_loss_fail(tmp_path):
    lo = smoke_dir(tmp_path, MULO, slope=0.1, count=3, nan_val_epoch=40)
    hi = smoke_dir(tmp_path, MUHI, slope=0.5, count=12)
    v = p1.g2_verdict(lo, hi)
    assert not v.passed and v.finished["mulo"] is False
    assert set(v.reasons) == {"not_finished_mulo", "nonfinite_loss_mulo"}


def test_g2_verdict_requires_the_epoch_cap_stop(tmp_path):
    """75 logged epochs are not enough: the run must have stopped at its fixed horizon."""
    lo = smoke_dir(tmp_path, MULO, slope=0.1, count=3)
    hi = smoke_dir(tmp_path, MUHI, slope=0.5, count=12, stopped_by="diverged")
    v = p1.g2_verdict(lo, hi)
    assert not v.passed and set(v.reasons) == {"not_finished_muhi", "not_epoch_cap_muhi"}


def test_g2_verdict_class_disagreement_never_gates(tmp_path):
    lo = smoke_dir(tmp_path, MULO, slope=0.1, count=3)
    hi = smoke_dir(tmp_path, MUHI, slope=0.5, count=12, class_agrees=False)
    v = p1.g2_verdict(lo, hi)
    assert v.class_agrees == {"mulo": True, "muhi": False}
    assert v.passed and v.reasons == ()


def test_g2_verdict_refuses_swapped_dirs(tmp_path):
    lo = smoke_dir(tmp_path, MULO, slope=0.1, count=3)
    hi = smoke_dir(tmp_path, MUHI, slope=0.5, count=12)
    with pytest.raises(ValueError, match="mulo"):
        p1.g2_verdict(hi, lo)


def test_g2_verdict_missing_epoch5_snapshot_is_undefined(tmp_path):
    """A count with no epoch-5 snapshot is undefined (None), never 0, and fails the gate; the
    short slope is only a note."""
    lo = smoke_dir(tmp_path, MULO, slope=0.1, count=3)
    hi = smoke_dir(tmp_path, MUHI, slope=0.5, count=12)
    drop_snapshot(hi, 5 * SMOKE_SPE)
    v = p1.g2_verdict(lo, hi)
    assert not v.passed and v.counts["muhi"] is None
    assert v.reasons == ("count_undefined_muhi",)
    assert "slope_points_muhi" in v.notes


def test_g2_verdict_short_slope_is_a_note_not_a_reason(tmp_path):
    """Frozen §6.2 gates on finished, slope and count only: a 20-point slope that is still
    greater, with valid counts that are greater, passes and is noted for the ledger."""
    lo = smoke_dir(tmp_path, MULO, slope=0.1, count=3)
    hi = smoke_dir(tmp_path, MUHI, slope=0.5, count=12)
    drop_snapshot(hi, snapshot_steps(SMOKE_SPE, 5 * SMOKE_SPE)[7])  # a quarter step, not 0 or 5
    v = p1.g2_verdict(lo, hi)
    assert v.passed and v.reasons == ()
    assert v.notes == ("slope_points_muhi",)
    assert v.slopes["muhi"] == pytest.approx(0.5) and v.counts == {"mulo": 3, "muhi": 12}


# --------------------------------------------------------------------------- A14 late window


def test_rd_d6_late_window(tmp_path):
    """RD-D6 (D T-19): epochs 1-20 at 120 s and 21-30 at 130 s (3,700 s in all). Epochs 21-29
    lie wholly inside [2400, 3600) (epoch 30 ends at 3700), so the value is their median, 130.0,
    with no further division by D (the D path would give 120/0.85 = 141.18)."""
    d = attempts_dir(tmp_path, TIMING_RUN, [[120.0] * 20 + [130.0] * 10])
    assert p1.late_window_epoch_s(d) == 130.0
    assert round(120.0 / 0.85, 2) == 141.18  # the path the late window replaces
    # Epoch 29 ends at exactly 3570 and is kept when hi = 3570 (end <= hi); nothing fits a window
    # shorter than one epoch (epoch 21 spans 2400-2530).
    assert p1.late_window_epoch_s(d, 2400.0, 3570.0) == 130.0
    assert p1.late_window_epoch_s(d, 2400.0, 2500.0) is None


def test_rd_d6_window_edges(tmp_path):
    """An epoch is in the window iff start >= lo and end <= hi on the attempt's clock. Epoch 20
    (200 s) spans 2280-2480 and straddles lo; epoch 22 ends at exactly hi = 2720 and is kept;
    epoch 23 (300 s, 2720-3020) runs past hi. Only epochs 21 (100 s) and 22 (140 s) count, so the
    median is 120.0; admitting the straddler or epoch 23 would give 140.0."""
    d = attempts_dir(tmp_path, TIMING_RUN, [[120.0] * 19 + [200.0, 100.0, 140.0, 300.0]])
    assert p1.late_window_epoch_s(d, 2400.0, 2720.0) == 120.0


def test_rd_d6_pooled_attempts(tmp_path):
    """RD-D6, controller ruling: when several attempts qualify, their window epochs are pooled.
    Both attempts qualify (lo = 100 s) with three window epochs each, at 130 s and at 150 s: the
    pooled median is 140.0, which a first-attempt (130.0) or last-attempt (150.0) reading would
    not give. (Short walls and a small lo keep the equal counts exact.)"""
    d = attempts_dir(
        tmp_path, TIMING_RUN, [[100.0, 130.0, 130.0, 130.0], [100.0, 150.0, 150.0, 150.0]]
    )
    assert p1.late_window_epoch_s(d, 100.0, 10_000.0) == 140.0


def test_rd_d6_empty_window_none(tmp_path):
    """A 2,400 s run qualifies (sum >= lo) but no epoch starts at or after 2400 s: None, so the
    caller divides by D."""
    d = attempts_dir(tmp_path, TIMING_RUN, [[100.0] * 24])
    assert p1.late_window_epoch_s(d) is None
    # A run short of lo does not qualify either.
    short = attempts_dir(tmp_path, "p1-adult-b1-jepa-s0", [[100.0] * 23])
    assert p1.late_window_epoch_s(short) is None


def test_rd_d6_per_attempt(tmp_path):
    """R18: two attempts of 1,500 s each (3,000 s of log in all) are no 40-minute pass: a resume
    restarts the thermal clock, so neither attempt qualifies. The same 3,000 s in one attempt
    does."""
    two = attempts_dir(tmp_path, TIMING_RUN, [[100.0] * 15, [100.0] * 15])
    assert p1.late_window_epoch_s(two) is None
    one = attempts_dir(tmp_path, "p1-adult-b1-jepa-s0", [[100.0] * 30])
    assert p1.late_window_epoch_s(one) == 100.0


def test_rd_d6_attempt_clock_is_the_attempts_own(tmp_path):
    """The window is on the qualifying attempt's own cumulative time: a short first attempt must
    not shift the second attempt's epochs into or out of [2400, 3600)."""
    d = attempts_dir(tmp_path, TIMING_RUN, [[50.0] * 4, [120.0] * 20 + [130.0] * 10])
    assert p1.late_window_epoch_s(d) == 130.0


def test_late_window_without_events_is_one_attempt(tmp_path):
    d = make_run_dir(tmp_path, TIMING_RUN)
    write_log(d, [log_row(e, e, 100.0) for e in range(1, 31)])
    assert p1.late_window_epoch_s(d) == 100.0


def test_late_window_needs_its_columns(tmp_path):
    d = make_run_dir(tmp_path, TIMING_RUN)
    (d / "train_log.csv").write_text("epoch,epoch_wall_s\n1,1.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ts_utc"):
        p1.late_window_epoch_s(d)


# --------------------------------------------------------------------------- S pilot


def test_s_pilot_censoring(tmp_path):
    """G-19: anything but a plateau stop is censored, divergence included."""
    rid = "p1-adult-b1-sup-s0"
    plateau = s_pilot_dir(
        tmp_path / "a", rid, stopped_by="plateau", walls=[10.0, 12.0, 14.0],
        gpus=[8.0, 8.0, 8.0], best_epoch=2,
    )  # fmt: skip
    got = p1.s_pilot_summary(plateau)
    assert not got.censored and (got.slot, got.stopped_by) == ("adult", "plateau")
    assert (got.epochs_trained, got.best_epoch) == (3, 2)
    assert got.epoch_wall_s == (10.0, 12.0, 14.0) and got.gpu_s_epoch == (8.0, 8.0, 8.0)
    assert got.wall_per_cuda == pytest.approx(36.0 / 24.0)
    diverged = s_pilot_dir(
        tmp_path / "b",
        rid,
        stopped_by="diverged",
        walls=[10.0, 11.0],
        gpus=[8.0, 8.0],
        best_epoch=1,
    )
    assert p1.s_pilot_summary(diverged).censored
    # D G-1/G-19: censored = stopped_by != "plateau", for every other StopReason.
    for stop in ("epoch_cap", "hard_ceiling", "compute_cap", "max_steps", "manual"):
        d = s_pilot_dir(
            tmp_path / stop, rid, stopped_by=stop, walls=[1.0], gpus=[1.0], best_epoch=1
        )
        assert p1.s_pilot_summary(d).censored
    # A pilot that diverged before logging an epoch has no ratio, and no best epoch.
    empty = s_pilot_dir(
        tmp_path / "c", rid, stopped_by="diverged", walls=[], gpus=[], best_epoch=None
    )
    got = p1.s_pilot_summary(empty)
    assert got.censored and got.best_epoch is None and math.isnan(got.wall_per_cuda)


def test_s_pilot_validates_stop_and_epochs(tmp_path):
    rid = "p1-adult-b1-sup-s0"
    bogus = s_pilot_dir(
        tmp_path / "a", rid, stopped_by="bogus", walls=[1.0], gpus=[1.0], best_epoch=1
    )
    with pytest.raises(ValueError, match="stopped_by"):
        p1.s_pilot_summary(bogus)
    for k, bad in enumerate((3.5, "3", True)):
        d = s_pilot_dir(
            tmp_path / f"b{k}", rid, stopped_by="plateau", walls=[1.0], gpus=[1.0], best_epoch=1
        )
        path = d / "train_summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        atomic_write_json(path, summary | {"epochs_trained": bad})
        with pytest.raises(TypeError, match="epochs_trained"):
            p1.s_pilot_summary(d)


def test_s_pilot_refuses_non_s_runs_and_missing_columns(tmp_path):
    p = s_pilot_dir(
        tmp_path, "p1-adult-b1-sup-s0", stopped_by="plateau", walls=[1.0], gpus=[1.0], best_epoch=1
    )
    (p / "train_log.csv").write_text("epoch,epoch_wall_s\n1,1.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="gpu_s_epoch"):
        p1.s_pilot_summary(p)
    jepa = timing_dir(tmp_path, TIMING_RUN, 10)
    with pytest.raises(ValueError, match="not an Arm S run"):
        p1.s_pilot_summary(jepa)


# --------------------------------------------------------------------------- completeness


def test_p1_complete(tmp_path):
    """One running row among done and gc rows: only its id comes back (queue order); a row with
    no status at all has not started and is listed too."""
    q1 = write_queue_file(
        tmp_path / "a.csv",
        [("p1-adult-b1-jepa-s0", "row1/timing"), ("p1-forda-b1-jepa-s0", "row1/timing")],
    )
    q2 = write_queue_file(tmp_path / "b.csv", [("p1-helena-b1-jepa-s0", "row1/timing")])
    runs = tmp_path / "runs"
    set_state(runs, "p1-adult-b1-jepa-s0", "done")
    set_state(runs, "p1-forda-b1-jepa-s0", "running")
    set_state(runs, "p1-helena-b1-jepa-s0", "gc")
    assert p1.p1_complete(runs, [q1, q2]) == ["p1-forda-b1-jepa-s0"]
    set_state(runs, "p1-forda-b1-jepa-s0", "done")
    assert p1.p1_complete(runs, [q1, q2]) == []
    (runs / "p1-helena-b1-jepa-s0" / "status.json").unlink()
    assert p1.p1_complete(runs, [q1, q2]) == ["p1-helena-b1-jepa-s0"]
    assert p1.p1_complete(runs, [q2, q2]) == ["p1-helena-b1-jepa-s0"]  # each id once


# --------------------------------------------------------------------------- shape pass


def test_shape_rate_scales_steps_to_the_epoch(tmp_path):
    d = make_run_dir(tmp_path, "p1-sc35-b2-jepa-s0-shape")  # spe 331 > 200: steps are scaled
    write_summary(d, stopped_by="max_steps", epochs=0, steps=200, spe=331, peak=int(1.5 * GIB))
    # Row 1 holds no checkpoint (there is no epoch 0) and times the 2 cadence snapshots only.
    write_log(d, [log_row(1, 200, 29.0, t_train_s=20.0, t_val_s=5.0, t_snap_s=2.0,
                            t_ckpt_s=0.0, t_other_s=2.0)])  # fmt: skip
    # step 0 (outside every row), quarters 83 and 166, then the final snapshot at the stop
    write_mediators(d, [snap(0, 331, S0, 10.0), snap(83, 331, S0, 10.0),
                         snap(166, 331, S0, 10.0), snap(200, 331, S0, 10.0, ("final",))])  # fmt: skip
    write_stop(d, stopped_by="max_steps", epoch=1, step=200, ckpt_s=1.5, final_snapshot_s=0.9)
    r = p1.shape_rate(d)
    assert r["n_steps"] == 200 and r["n_snapshots"] == 2 and r["spe"] == 331
    assert r["per_step_s"] == pytest.approx(22.0 / 200)
    assert r["snap_s"] == pytest.approx(1.0)  # 2.0 s over the 2 cadence snapshots
    assert r["val_s"] == 5.0 and r["ckpt_s"] == 1.5  # the stop-time checkpoint
    assert r["epoch_s"] == pytest.approx(22.0 / 200 * 331 + 5.0 + 1.0 + 1.5)
    assert r["peak_vram_bytes"] == int(1.5 * GIB) and r["micro_batch"] == 256


def test_shape_rate_counts_merged_cadence_records_and_falls_back_to_the_final(tmp_path):
    # spe 12: quarters 3, 6, 9, 12; the final snapshot merges into the step-12 record.
    d = make_run_dir(tmp_path, "p1-forda-b2-jepa-s0-shape")
    write_summary(d, stopped_by="epoch_cap", epochs=1, steps=12, spe=12)
    write_log(d, [log_row(1, 12, 4.0, t_train_s=1.2, t_val_s=0.4, t_snap_s=2.0)])
    roles = {0: ("init",), 12: ("quarter", "final")}
    write_mediators(d, [snap(s, 12, S0, 10.0, roles.get(s, ())) for s in (0, 3, 6, 9, 12)])
    write_stop(d, stopped_by="epoch_cap", epoch=1, step=12, ckpt_s=0.3, final_snapshot_s=0.0)
    r = p1.shape_rate(d)
    assert r["n_snapshots"] == 4 and r["snap_s"] == pytest.approx(0.5)
    assert r["epoch_s"] == pytest.approx(1.2 + 0.4 + 0.5 + 0.3)
    # An epoch with no cadence snapshot is charged the stop event's final snapshot instead.
    e = make_run_dir(tmp_path / "b", "p1-sc35-b2-jepa-s0-shape")
    write_summary(e, stopped_by="max_steps", epochs=0, steps=200, spe=331)
    write_log(e, [log_row(1, 200, 20.0, t_train_s=20.0)])
    write_mediators(e, [snap(0, 331, S0, 10.0), snap(200, 331, S0, 10.0, ("final",))])
    write_stop(e, stopped_by="max_steps", epoch=1, step=200, ckpt_s=1.0, final_snapshot_s=0.7)
    r = p1.shape_rate(e)
    assert r["n_snapshots"] == 0 and r["snap_s"] == pytest.approx(0.7)


def test_shape_rate_replayed_stop_takes_the_stop_checkpoint_time_from_its_event(tmp_path):
    # A child killed between its stopping checkpoint and ``done`` restarts and replays only the
    # stop: that stop event carries ckpt_s 0.0 and replayed True, and the real write time stays
    # in the first process's ``checkpoint`` event (reason "stop").
    d = make_run_dir(tmp_path, "p1-forda-b2-sup-s0-shape")
    write_summary(d, stopped_by="epoch_cap", epochs=1, steps=12, spe=12)
    write_log(d, [log_row(1, 12, 1.7, t_train_s=1.2, t_val_s=0.5)])
    event(d, "checkpoint", "trainer", epoch=1, step=6, reasons=["cadence"], duration_s=9.0)
    event(d, "checkpoint", "trainer", epoch=1, step=12, reasons=["stop"], duration_s=0.25)
    event(d, "stop", "trainer", stopped_by="epoch_cap", epoch=1, step=12, ckpt_s=0.25,
          final_snapshot_s=0.0, replayed=False)  # fmt: skip
    event(d, "stop", "trainer", stopped_by="epoch_cap", epoch=1, step=12, ckpt_s=0.0,
          final_snapshot_s=0.0, replayed=True)  # fmt: skip
    r = p1.shape_rate(d)
    assert r["ckpt_s"] > 0 and r["ckpt_s"] == 0.25
    assert r["epoch_s"] == pytest.approx(1.2 + 0.5 + 0.25)
    # A replayed stop with no stop checkpoint event to take the time from fails loudly.
    e = make_run_dir(tmp_path / "b", "p1-forda-b2-sup-s0-shape")
    write_summary(e, stopped_by="epoch_cap", epochs=1, steps=12, spe=12)
    write_log(e, [log_row(1, 12, 1.7, t_train_s=1.2, t_val_s=0.5)])
    event(e, "stop", "trainer", stopped_by="epoch_cap", epoch=1, step=12, ckpt_s=0.0,
          final_snapshot_s=0.0, replayed=True)  # fmt: skip
    with pytest.raises(ValueError, match="stop checkpoint"):
        p1.shape_rate(e)


def test_shape_rate_sup_has_no_snapshot_and_refuses_partial_runs(tmp_path):
    d = make_run_dir(tmp_path, "p1-forda-b2-sup-s0-shape")  # spe 12 <= 200: one whole epoch
    write_summary(d, stopped_by="epoch_cap", epochs=1, steps=12, spe=12)
    write_log(d, [log_row(1, 12, 1.7, t_train_s=1.2, t_val_s=0.5)])
    with pytest.raises(ValueError, match="stop event"):
        p1.shape_rate(d)  # the stop-time checkpoint is only in the stop event: fail loudly
    write_stop(d, stopped_by="epoch_cap", epoch=1, step=12, ckpt_s=0.25, final_snapshot_s=0.0)
    r = p1.shape_rate(d)
    assert r["snap_s"] == 0.0 and r["n_snapshots"] == 0 and r["peak_vram_bytes"] is None
    assert r["epoch_s"] == pytest.approx(1.2 + 0.5 + 0.25)
    write_summary(d, stopped_by="max_steps", epochs=0, steps=7, spe=12)
    with pytest.raises(ValueError, match="steps"):
        p1.shape_rate(d)


# --------------------------------------------------------------------------- rates file


def _rates(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def test_p1_rates_keying_and_idempotent_rewrite(tmp_path):
    runs = tmp_path / "runs"
    timing_dir(runs, "p1-forda-b1-jepa-s0", spe=12)
    shape_dir(runs, "p1-forda-b2-sup-s0-shape", spe=12, t_train=4.0)
    lo = make_run_dir(runs, MULO)
    hi = make_run_dir(runs, MUHI)
    for d, wall in ((lo, 50.0), (hi, 70.0)):
        write_summary(d, stopped_by="epoch_cap", epochs=75, steps=75 * SMOKE_SPE, spe=SMOKE_SPE)
        write_log(d, [log_row(e, e * SMOKE_SPE, wall) for e in range(1, 76)])
    make_run_dir(runs, "p1-adult-b1-jepa-s0")  # config copied, no summary: still running -> skipped
    out = tmp_path / "results" / "p1_rates.csv"

    assert p1.p1_rates(runs, out) == out
    first = out.read_bytes()
    rows = _rates(out)
    assert tuple(rows[0]) == p1.RATE_COLUMNS
    keys = [tuple(r[k] for k in p1.RATE_KEY) for r in rows]
    assert keys == sorted(keys) and len(set(keys)) == len(keys)
    assert set(keys) == {
        ("cifar100", "b1", "jepa", "256"),
        ("forda", "b1", "jepa", "256"),
        ("forda", "b2", "sup", "256"),
    }
    by = {k: r for k, r in zip(keys, rows, strict=True)}
    timing = by[("forda", "b1", "jepa", "256")]
    assert (timing["kind"], timing["domain"], float(timing["epoch_s"])) == ("timing", "ts", 10.0)
    assert float(timing["epoch_s_mean_1_5"]) == 12.0
    shape = by[("forda", "b2", "sup", "256")]
    # 4 s train + 1 s val + 0.5 s stop-time checkpoint (no snapshot: Arm S)
    assert shape["kind"] == "shape" and float(shape["epoch_s"]) == pytest.approx(5.5)
    assert float(shape["ckpt_s"]) == 0.5
    # The smoke pair is one key (same data, model and micro-batch): its epochs are pooled.
    smoke = by[("cifar100", "b1", "jepa", "256")]
    assert smoke["run_ids"] == f"{MUHI};{MULO}"
    assert float(smoke["epoch_s"]) == 60.0 and smoke["n_epochs"] == "150"

    # Idempotent: the same run dirs give the same bytes, and a newly finished run is added once.
    p1.p1_rates(runs, out)
    assert out.read_bytes() == first
    adult = runs / "p1-adult-b1-jepa-s0"
    write_summary(adult, stopped_by="epoch_cap", epochs=30, steps=30 * 137, spe=137)
    write_log(adult, [log_row(e, e * 137, 8.0) for e in range(1, 31)])
    p1.p1_rates(runs, out)
    again = _rates(out)
    assert len(again) == 4
    assert [r for r in again if r["dataset"] != "adult"] == rows


# --------------------------------------------------------------------------- tabular caps


def test_phase_smoke_runs_are_refused(tmp_path):
    """A run trained with ``runner.run --smoke-steps`` (meta.json ``smoke_steps``) had its horizon
    cut: no P1 measurement. ``p1_rates``, ``shape_rate`` and ``g2_verdict`` refuse it by name and
    write nothing; a normal run's meta.json, which has no such key, changes nothing."""
    runs = tmp_path / "runs"
    timing_dir(runs, "p1-forda-b1-jepa-s0", spe=12)
    shape = shape_dir(runs, "p1-forda-b2-sup-s0-shape", spe=12, t_train=4.0)
    atomic_write_json(shape / "meta.json", {"run_id": shape.name, "starts": []})
    assert len(_rates(p1.p1_rates(runs, tmp_path / "ok.csv"))) == 2
    atomic_write_json(shape / "meta.json", {"run_id": shape.name, "starts": [], "smoke_steps": 50})
    with pytest.raises(ValueError, match=r"p1-forda-b2-sup-s0-shape: a phase-smoke run"):
        p1.p1_rates(runs, tmp_path / "smoke.csv")
    assert not (tmp_path / "smoke.csv").exists()
    with pytest.raises(ValueError, match="smoke_steps=50"):
        p1.shape_rate(shape)
    lo = smoke_dir(tmp_path / "g2", MULO, slope=0.1, count=3)
    hi = smoke_dir(tmp_path / "g2", MUHI, slope=0.5, count=12)
    assert p1.g2_verdict(lo, hi).passed
    atomic_write_json(hi / "meta.json", {"smoke_steps": 4})
    with pytest.raises(ValueError, match="a phase-smoke run"):
        p1.g2_verdict(lo, hi)


def _write_rates(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=p1.RATE_COLUMNS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in p1.RATE_COLUMNS})


def _rate(dataset, backbone, arm, epoch_s, domain="tab", mb=256, peak=""):
    return {"dataset": dataset, "backbone": backbone, "arm": arm, "micro_batch": mb,
            "domain": domain, "epoch_s": epoch_s, "peak_vram_bytes": peak}  # fmt: skip


def test_tabular_caps_from_rates(tmp_path):
    rates = tmp_path / "p1_rates.csv"
    _write_rates(
        rates,
        [
            _rate("adult", "b1", "jepa", 4.0),
            _rate("adult", "b2", "jepa", 6.0),
            _rate("adult", "b3", "jepa", 8.0),
            _rate("adult", "b1", "sup", 1000.0),  # Arm S rows never enter the cap
            _rate("helena", "b1", "jepa", 200.0),
            _rate("helena", "b2", "jepa", 200.0),
            _rate("helena", "b3", "jepa", 200.0),
            _rate("forda", "b1", "jepa", 3.0, domain="ts"),  # not tabular
        ],
    )
    caps = p1.tabular_caps(rates, d=0.8)
    # floor(1.6 h / mean(e / D)): adult mean 6 s / 0.8 = 7.5 s -> 768; helena 250 s -> 23 < 50
    assert caps == {"adult": 768, "helena": None}
    assert caps["adult"] == tabular_time_cap({"b1": 4.0, "b2": 6.0, "b3": 8.0}, 0.8)


def test_tabular_caps_needs_all_families_and_uses_the_chosen_micro_batch(tmp_path):
    rates = tmp_path / "p1_rates.csv"
    _write_rates(rates, [_rate("jannis", "b1", "jepa", 4.0), _rate("jannis", "b2", "jepa", 6.0)])
    with pytest.raises(ValueError, match="b3"):
        p1.tabular_caps(rates, d=1.0)
    # b3 measured at 256 (over the envelope) and at 128 (fits): the 128 rate is the cap's input.
    _write_rates(
        rates,
        [
            _rate("jannis", "b1", "jepa", 4.0),
            _rate("jannis", "b2", "jepa", 6.0),
            _rate("jannis", "b3", "jepa", 1.0, mb=256, peak=int(3.6 * GIB)),
            _rate("jannis", "b3", "jepa", 8.0, mb=128, peak=int(2.0 * GIB)),
        ],
    )
    assert p1.tabular_caps(rates, d=1.0) == {"jannis": 960}  # 5760 / mean(4, 6, 8)


# --------------------------------------------------------------------------- eval timing (R16)


@pytest.fixture
def two_threads():
    """Tiny tensors: a full intra-op pool only oversubscribes a loaded machine (measured 3 s idle,
    32 s at load 15 on 20 cores). Restored afterwards."""
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


@pytest.mark.usefixtures("tf32_off", "two_threads")
def test_eval_timing_seconds_only(tmp_path, monkeypatch):
    d = make_run_dir(tmp_path, MULO)
    spec = TOKENIZER_SPECS["cifar100"]
    torch.manual_seed(0)
    enc = build_encoder(load_recipe("b1", root=REPO / "configs" / "backbones"), spec)
    write_weights(d / "primary.pt", {"encoder": enc.state_dict()})
    g = torch.Generator().manual_seed(1)

    def split(n):
        values = torch.randn(n, spec.n_tokens, max(spec.width), generator=g)
        return SplitTensors(values=values, y=torch.randint(0, 100, (n,), generator=g))

    data = TrainData(
        pool_slug="cifar100",
        data_slug="cifar100",
        spec=spec,
        mask_spec=MASK_SPECS["cifar100"],
        train=split(40),
        val=split(24),
        medprobe_idx=np.arange(40, dtype=np.int64),
        n_classes=100,
        medprobe_sha256="0" * 64,
    )
    calls = []
    real = p1.run_protocol

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(p1, "run_protocol", spy)
    out = p1.eval_timing(d, data, device=CPU)
    assert set(out) == set(p1.EVAL_TIMING_KEYS)
    assert all(k.endswith("_s") and isinstance(v, float) and v >= 0 for k, v in out.items())
    assert out["total_s"] >= out["extract_train_s"] + out["extract_val_s"] + out["probe_fits_s"]
    # R15: one 9-fit protocol, train -> val only; the test split is never read.
    assert [c.get("use_test") for c in calls] == [False]
