"""The trainer's 60% throughput alert (plan Task 19; 06:516-518; digest C G-13, §6 item 12).

``ThroughputGuard`` is checked on its own with the digest's numbers (an alert only, once per
episode, process-local), then inside ``run_training`` on Task 9's tiny Arm P: it reads the
``img_per_s`` and ``epoch_wall_s`` the loop logs, it changes nothing but ``events.jsonl``, a run
under it resumes bitwise, and the queue's run mean over a resumed run counts each epoch once.

On this CPU an epoch takes well under a second, so the loop tests stand in a reference far above
any real rate (every epoch is "slow") and a zero window (the first slow epoch alerts). No CUDA
anywhere: the suite hides the GPU (tests/conftest.py).
"""

import math
from pathlib import Path

import pytest
import torch
from test_train_jepa import (  # process_state: autouse, restores flags and global RNGs
    SPE,
    _Crash,
    _tiny_recipe,
    cfg_for,
    crash_after_step,
    events,
    grid_cfg,
    ident,
    process_state,  # noqa: F401
    tiny_data,
    weights_equal,
)

from jepa_mu.runner.throughput import run_mean_img_per_s
from jepa_mu.train import jepa as tj
from jepa_mu.train import loop as tl
from jepa_mu.train.loop import ThroughputGuard

CPU = torch.device("cpu")
HUGE_REF = 1e12  # img/s: every CPU epoch is far below 0.6 x this


@pytest.fixture
def tiny(monkeypatch):
    monkeypatch.setattr(tj, "load_recipe", _tiny_recipe)


def observe_all(guard, img_per_s, wall=600.0, first=1):
    """``{epoch: alert}`` for every epoch whose ``observe`` returned one."""
    out = {}
    for e, x in enumerate(img_per_s, start=first):
        alert = guard.observe(e, x, wall)
        if alert is not None:
            out[e] = alert
    return out


def train(cfg, data, run_dir, *, ref, beat=None):
    """Build the arm as the runner does (fresh iff no checkpoint) and run with ``ref``."""
    arm = tj.JepaArm(cfg, data, device=CPU, fresh=not tl.has_checkpoint(run_dir))
    return tl.run_training(cfg, run_dir, arm, data, device=CPU, identity=ident(cfg, arm),
                           beat=beat or (lambda fields: None), throughput_ref=ref)  # fmt: skip


def log_rows(run_dir):
    return tl.CsvLog(Path(run_dir) / tl.TRAIN_LOG, tl.TRAIN_LOG_COLUMNS).rows()


def non_timing(run_dir):
    keep = [c for c in tl.TRAIN_LOG_COLUMNS if c not in tl.TIMING_COLUMNS]
    return [[r[c] for c in keep] for r in log_rows(run_dir)]


def payload_layout(path):
    """A checkpoint's group names and each dict group's keys: what a guard state would change."""
    ck = torch.load(path, weights_only=False)
    return {k: sorted(v) if isinstance(v, dict) else type(v).__name__ for k, v in ck.items()}


# --------------------------------------------------------------------------- ThroughputGuard


def test_guard_alert_epoch_4():
    """C §6 item 12: ref 1000, 600 s epochs at 550 img/s alert at epoch 4, where the span is
    2,400 > 1,800; at epoch 3 it was 1,800, which is not greater."""
    guard = ThroughputGuard(1000.0)
    alerts = observe_all(guard, [550.0] * 4)
    assert alerts == {4: {"epoch": 4, "ratio": 0.55, "window_s": 2400.0, "ref": 1000.0}}
    assert (tl.THROUGHPUT_ALERT_FRACTION, tl.THROUGHPUT_WINDOW_S) == (0.6, 1800.0)


def test_guard_no_alert():
    """C §6 item 12: [700, 550, 590, 580, 610] gives no alert: the slow run 550-590-580 spans
    exactly 1,800 s, and 610 ends it."""
    assert observe_all(ThroughputGuard(1000.0), [700.0, 550.0, 590.0, 580.0, 610.0]) == {}


def test_guard_once_per_episode():
    """One alert per episode, however long it lasts; an epoch at or above 0.6 x ref (600 is not
    below 600) or with no rate (NaN) ends the episode, and the next slow run is a new one."""
    guard = ThroughputGuard(1000.0)
    xs = [550.0] * 6 + [600.0] + [550.0] * 4 + [math.nan] + [550.0] * 4
    assert sorted(observe_all(guard, xs)) == [4, 11, 16]
    uneven = observe_all(ThroughputGuard(1000.0), [500.0, 599.0], wall=1000.0)
    assert uneven == {2: {"epoch": 2, "ratio": 0.599, "window_s": 2000.0, "ref": 1000.0}}


def test_guard_refuses_a_bad_ref():
    for bad in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="ref"):
            ThroughputGuard(bad)


# --------------------------------------------------------------------------- inside the loop


def test_loop_alert_reads_logged_values(tiny, monkeypatch, tmp_path):
    """The guard reads the row the loop logs: the alert's ratio and window are epoch 1's
    ``img_per_s / ref`` and ``epoch_wall_s`` (events.jsonl keeps 12 significant digits)."""
    monkeypatch.setattr(tl, "THROUGHPUT_WINDOW_S", 0.0)
    train(grid_cfg("final", max_epochs=3), tiny_data(), tmp_path, ref=HUGE_REF)
    (alert,) = events(tmp_path, "throughput_alert")
    row = log_rows(tmp_path)[0]
    assert (alert["epoch"], alert["ref"], alert["source"]) == (1, HUGE_REF, "trainer")
    assert alert["ratio"] == pytest.approx(float(row["img_per_s"]) / HUGE_REF, rel=1e-11)
    assert alert["window_s"] == pytest.approx(float(row["epoch_wall_s"]), rel=1e-11)


def test_guard_changes_nothing_but_events(tiny, monkeypatch, tmp_path):
    """A guarded run and an unguarded one (``throughput_ref=None``, P1's and the CPU's) differ
    only by the alert: same log, weights, checkpoint layout and every other event kind."""
    monkeypatch.setattr(tl, "THROUGHPUT_WINDOW_S", 0.0)
    cfg, data = grid_cfg("final", max_epochs=3, force_epochs=(1,)), tiny_data()
    train(cfg, data, tmp_path / "off", ref=None)
    train(cfg, data, tmp_path / "on", ref=HUGE_REF)
    assert events(tmp_path / "off", "throughput_alert") == []
    assert [a["epoch"] for a in events(tmp_path / "on", "throughput_alert")] == [1]
    assert non_timing(tmp_path / "on") == non_timing(tmp_path / "off")
    for name in ("init.pt", "primary.pt"):
        a, b = (torch.load(tmp_path / d / name, weights_only=True) for d in ("off", "on"))
        assert weights_equal(a, b), name
    last = Path("ckpt") / "last.pt"
    assert payload_layout(tmp_path / "on" / last) == payload_layout(tmp_path / "off" / last)

    def kinds(d):
        return [e["kind"] for e in events(tmp_path / d) if e["kind"] != "throughput_alert"]

    assert kinds("on") == kinds("off")


def test_guard_resume_is_process_local(tiny, monkeypatch, tmp_path):
    """The guard is never checkpointed: a run that dies in epoch 2 resumes from epoch 1 and ends
    bitwise as an uninterrupted guarded run, and the new process starts a new episode (its
    first slow epoch alerts again). The queue's run mean over the resumed log counts each epoch
    once, although epoch 2 trained twice."""
    monkeypatch.setattr(tl, "THROUGHPUT_WINDOW_S", 0.0)
    cfg = grid_cfg("final", max_epochs=3, force_epochs=(1,), heartbeat_s=0.0)
    data, whole_dir, res_dir = tiny_data(), tmp_path / "whole", tmp_path / "res"
    whole = train(cfg, data, whole_dir, ref=HUGE_REF)
    with pytest.raises(_Crash):
        train(cfg, data, res_dir, ref=HUGE_REF, beat=crash_after_step(SPE + 2))  # in epoch 2
    res = train(cfg, data, res_dir, ref=HUGE_REF)
    assert res.resumed and (res.stopped_by, res.steps) == (whole.stopped_by, whole.steps)
    for name in ("init.pt", "primary.pt"):
        a, b = (torch.load(d / name, weights_only=True) for d in (whole_dir, res_dir))
        assert weights_equal(a, b), name
    assert non_timing(res_dir) == non_timing(whole_dir)
    seq = [(e["kind"], e.get("epoch")) for e in events(res_dir)
           if e["kind"] in ("throughput_alert", "resume")]  # fmt: skip
    assert seq == [("throughput_alert", 1), ("resume", 1), ("throughput_alert", 2)]
    rows = log_rows(res_dir)
    assert [int(r["epoch"]) for r in rows] == [1, 2, 3]
    t_train = math.fsum(float(r["t_train_s"]) for r in rows)
    assert run_mean_img_per_s(res_dir, SPE) == 3 * SPE * 256 / t_train


def test_loop_refuses_a_ref_outside_the_grid(tiny, tmp_path):
    """The guard is grid-only (C G-13: "no guard runs on P1"): a P1 kind given a reference is
    refused before it trains, and a grid run's reference must be a positive rate."""
    data = tiny_data()
    with pytest.raises(ValueError, match="grid"):
        train(cfg_for(max_epochs=1), data, tmp_path / "p1", ref=1000.0)
    assert not (tmp_path / "p1" / tl.TRAIN_LOG).exists()
    with pytest.raises(ValueError, match="ref"):
        train(grid_cfg("final", max_epochs=1), data, tmp_path / "zero", ref=0.0)
