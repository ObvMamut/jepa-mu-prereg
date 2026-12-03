"""Exploratory analysis E5 (docs/paper/exploratory-plan.md §6b): Arm S's stop rule re-applied to
its own training logs with cap_S x (1 - f_cell).

Fixtures only. Every ``train_log.csv`` and ``train_summary.json`` here is written in a tmp dir by
the real trainer (``train.loop.run_training`` with ``train.supervised.SupArm`` on the CPU, the
tiny recipe of the train tests, a GPU-seconds meter that charges a scripted amount per epoch and a
scripted validation top-1), or derived from one. No file of the real repository's ``results/`` or
``runs/`` is read. The W1 bench files and the frozen configs read here are P0-era engineering
inputs (task brief).

The script mirrors a decision the trainer makes inline (``loop._Training._stop_reason``, the
stopper update of ``_epoch`` and the primary choice of ``_stop``), so these tests prove the mirror
twice over:

1. at the recorded cap (f_cell = 0) the replay reproduces the trainer's own stop reason, stop
   epoch, best epoch and primary checkpoint (the primary's step from the trainer's ``stop`` event);
2. at cap x (1 - f) the replay of the *first* log predicts exactly what the trainer itself does
   when re-run from scratch at that cap: "a smaller cap only stops the same trajectory earlier"
   (exploratory-plan.md §6b) is checked, not assumed.

Definitions under test (controller rulings I1 and I4, 2026-12-03, before any result): the stop
epoch is ``epochs_trained``, so a change of stop reason alone is no change; a cell is flagged iff
a reading moves at least one Arm S primary checkpoint in it (a final's, or a sweep point's
truncation weights); a stop epoch that moves while the checkpoint does not is counted, never
flagged.
"""

import csv
import dataclasses
import importlib.util
import itertools
import json
import math
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests" / "train"))  # the trainer tests' tiny harness

from fixtures.grid_root import grid_config, make_root
from test_train_jepa import (  # noqa: F401
    _Crash,
    _tiny_recipe,
    crash_after_step,
    events,
    process_state,
    tiny_data,
)
from test_train_supervised import ident, sup_cfg, sweep_cfg

from jepa_mu.runner import run as runner_run
from jepa_mu.runner import sweep
from jepa_mu.runner.resolve import DataCfg, derived_path
from jepa_mu.train import loop as tl
from jepa_mu.train import supervised as ts
from jepa_mu.utils.hashing import sha256_file
from jepa_mu.utils.log import atomic_write_json, decode_csv_lines, encode_csv_line

SCRIPT = REPO / "docs" / "paper" / "exploratory" / "e5" / "e5.py"
CPU = torch.device("cpu")
SPE = 4  # tiny_data: 1,024 training rows -> 4 steps per epoch
FS = (0.05, 0.2, 0.5)  # counterfactual mask shares for the trainer-equivalence test


def _load_script():
    spec = importlib.util.spec_from_file_location("e5", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["e5"] = mod  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)
    return mod


e5 = _load_script()


@pytest.fixture
def tiny(monkeypatch):
    """Arm S on the train tests' narrow recipe (d_fam 16, one block): a 12-epoch run < 1 s."""
    monkeypatch.setattr(ts, "load_recipe", _tiny_recipe)


# --------------------------------------------------------------------------- the trainer harness


def meter(profile: Callable[[int], float]):
    """A ``GpuSecondsMeter`` stand-in charging ``profile(e)`` GPU-seconds for epoch e (the loop
    calls ``epoch_total`` exactly once per epoch, a divergence's included). The count restarts in
    each process, as a real meter's does."""

    class _Meter:
        def __init__(self, device):
            self.e = 0

        def start(self):
            pass

        def stop(self):
            pass

        def epoch_total(self):
            self.e += 1
            return float(profile(self.e))

    return _Meter


def scripted(value_at: Callable[[int], float], nan_loss_step: int | None = None):
    """A hook: ``validate`` returns ``value_at(e)`` for the epoch just trained, and the optimizer
    step ``nan_loss_step`` raises ``Diverged`` (a non-finite train loss, before its row)."""

    def hook(arm):
        last = {"k": -1}
        real = arm.train_step

        def step(values, y, k):
            if k == nan_loss_step:
                raise tl.Diverged("train_loss", k, math.nan)
            last["k"] = k
            return real(values, y, k)

        arm.train_step = step
        arm.validate = lambda on_batch: value_at(last["k"] // SPE + 1)

    return hook


def train(monkeypatch, cfg, data, run_dir, *, gpu, value_at, nan_loss_step=None):
    """One fresh Arm S run through the real loop; returns (RunOutcome, primary epoch), the primary
    epoch read from the trainer's own ``stop`` event (``primary_step``; 0 = init.pt)."""
    monkeypatch.setattr(tl, "GpuSecondsMeter", meter(gpu))
    arm = ts.SupArm(cfg, data, device=CPU, fresh=True)
    scripted(value_at, nan_loss_step)(arm)
    out = tl.run_training(
        cfg, run_dir, arm, data, device=CPU, identity=ident(cfg), beat=lambda fields: None
    )
    (stop,) = events(run_dir, "stop")
    assert stop["primary_step"] % data.spe == 0
    return out, stop["primary_step"] // data.spe


def outcome_key(out, primary_epoch):
    return (out.stopped_by, out.epochs_trained, out.best_epoch, primary_epoch)


def stop_key(s):
    return (s.stopped_by, s.stop_epoch, s.best_epoch, s.primary_epoch)


def ten(e):
    return 10.0


def rising(e):
    return e / 100


def flat(e):
    return 0.5


def peak_at(p):
    """Top-1 rising to epoch ``p``, then lower: the best epoch is ``p``."""
    return lambda e: e / 20 if e <= p else p / 20 - 0.01


def nan_at(n):
    return lambda e: math.nan if e == n else e / 100


# --------------------------------------------------------------------------- 1. the stop rule


SCENARIOS = {
    # name: (sweep, schedule_epochs, cap_S, GPU-s per epoch, top-1 by epoch, NaN-loss step)
    # the cap binds (11 + 10 + 12 + 11 + ... GPU-s; the nearest-boundary rule), best epoch 6
    "cap": (False, 4, 95.0, lambda e: 10.0 + (e % 3), peak_at(6), None),
    # flat top-1: the plateau and the cap both fire at 11 (110 + 5 >= 112); plateau wins (R11)
    "plateau_over_cap": (False, 4, 112.0, ten, flat, None),
    # a rising top-1 and a cap that never binds: the hard ceiling 3 x 4 = 12
    "ceiling": (False, 4, 1e6, ten, rising, None),
    # the cap and the hard ceiling at the same boundary, 12 (120 + 5 >= 125): the cap wins
    "cap_ceiling": (False, 4, 125.0, ten, rising, None),
    # the plateau and the hard ceiling at 12 (best epoch 4, patience 8): the plateau wins
    "plateau_ceiling": (False, 4, 1e6, ten, peak_at(4), None),
    # schedule 8 (patience 8, floor 11): best epoch 6, so the patience clause binds at 14, past
    # the floor, where the cap ties it (140 + 5 >= 145); the plateau wins
    "patience": (False, 8, 145.0, ten, peak_at(6), None),
    # a NaN validation at epoch 7, before the cap's epoch 9: diverged, primary = epoch 6
    "val_nan": (False, 4, 95.0, ten, nan_at(7), None),
    # a NaN validation at epoch 1: diverged before any improvement, primary = init.pt
    "val_nan_e1": (False, 4, 95.0, ten, nan_at(1), None),
    # a NaN train loss at optimizer step 33, inside epoch 9 (no row 9): diverged at stop epoch 8
    "loss_nan": (False, 4, 95.0, ten, rising, 8 * SPE + 1),
    # a NaN train loss inside epoch 1: a header-only log, diverged, primary = init.pt
    "loss_nan_e1": (False, 4, 95.0, ten, rising, 1),
    # a sweep point: plateau off, truncated at the first boundary with cum >= cap / 4
    "sweep": (True, 4, 130.0, lambda e: 7.5 + 2.5 * (e % 2), flat, None),
    # a sweep point truncated at exactly cum == cap / 4 (30 at epoch 3): equality truncates
    "sweep_quarter": (True, 4, 120.0, ten, flat, None),
    # a sweep point whose cap never truncates: the hard ceiling 3 x 2 = 6
    "sweep_ceiling": (True, 2, 1e6, ten, flat, None),
    # a sweep point whose only validation is NaN: diverged at its truncation, primary = init.pt
    "sweep_val_nan": (True, 4, 130.0, ten, lambda e: math.nan, None),
    # a sweep point whose train loss goes NaN in epoch 3, before its truncation at 4
    "sweep_loss_nan": (True, 4, 130.0, ten, flat, 2 * SPE + 1),
}


def scenario_cfg(name, cap=None):
    is_sweep, sched, cap_s, *_ = SCENARIOS[name]
    make = sweep_cfg if is_sweep else sup_cfg
    return make(schedule_epochs=sched, max_epochs=3 * sched, compute_cap_gpu_s=cap or cap_s)


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_replay_is_the_trainers_stop_rule(name, tiny, monkeypatch, tmp_path):
    """The script's replay against the trainer itself, at f = 0 and at three reduced caps."""
    _, _, cap, gpu, value_at, nan_step = SCENARIOS[name]
    cfg = scenario_cfg(name)
    data = tiny_data()
    out, primary = train(
        monkeypatch, cfg, data, tmp_path / "f0", gpu=gpu, value_at=value_at, nan_loss_step=nan_step
    )
    rows = e5.read_train_log(tmp_path / "f0" / "train_log.csv")
    spec = e5.StopSpec.of(cfg, data.spe)
    for f in FS:
        f0, cf = e5.replay_run(rows, spec, cap, f)
        assert stop_key(f0) == outcome_key(out, primary), "f_cell = 0 must reproduce the run"
        assert f0.stop_epoch == len(rows), "the log ends at the recorded stop"
        assert cf.stop_epoch <= f0.stop_epoch, "a smaller cap can only stop earlier"
        cap_f = cap * (1.0 - f)
        out_f, primary_f = train(
            monkeypatch,
            dataclasses.replace(cfg, compute_cap_gpu_s=cap_f),
            data,
            tmp_path / f"f{f}",
            gpu=gpu,
            value_at=value_at,
            nan_loss_step=nan_step,
        )
        if cf.val_known:
            assert stop_key(cf) == outcome_key(out_f, primary_f), f"f = {f}"
        else:  # a sweep truncated where it never validated: a NaN there would read diverged
            assert (cf.stop_epoch, cf.best_epoch) == (out_f.epochs_trained, None)
            assert (out_f.stopped_by, primary_f) in {
                (cf.stopped_by, cf.primary_epoch), ("diverged", 0)}  # fmt: skip
        # the re-run's log is the first log's prefix: the same trajectory, stopped earlier
        n = out_f.epochs_trained
        again = e5.read_train_log(tmp_path / f"f{f}" / "train_log.csv")
        assert [dataclasses.replace(r, val=None) for r in again] == [
            dataclasses.replace(r, val=None) for r in rows[:n]
        ]


def test_the_scenarios_cover_every_stop_and_some_change(tiny, monkeypatch, tmp_path):
    """The scenarios above are not vacuous: they reach every Arm S stop reason at f = 0, and at
    f = 0.2 they move these stop epochs and these primaries, and change one stop reason only."""
    reasons, moved_stop, moved_primary, reason_only = set(), set(), set(), set()
    for name, (_, _, cap, gpu, value_at, nan_step) in SCENARIOS.items():
        cfg = scenario_cfg(name)
        data = tiny_data()
        train(monkeypatch, cfg, data, tmp_path / name, gpu=gpu, value_at=value_at,
              nan_loss_step=nan_step)  # fmt: skip
        rows = e5.read_train_log(tmp_path / name / "train_log.csv")
        f0, cf = e5.replay_run(rows, e5.StopSpec.of(cfg, data.spe), cap, 0.2)
        reasons.add(f0.stopped_by)
        if cf.stop_epoch != f0.stop_epoch:
            moved_stop.add(name)
        if cf.primary_epoch != f0.primary_epoch:
            moved_primary.add(name)
        if cf.stopped_by != f0.stopped_by and (cf.stop_epoch, cf.primary_epoch) == (
            f0.stop_epoch, f0.primary_epoch):  # fmt: skip
            reason_only.add(name)
    assert reasons == {"plateau", "compute_cap", "hard_ceiling", "diverged"}
    assert moved_stop == {"cap", "plateau_over_cap", "cap_ceiling", "patience", "sweep",
                          "sweep_val_nan"}  # fmt: skip
    assert moved_primary == {"cap_ceiling", "sweep", "sweep_val_nan"}
    # I1: died inside epoch 9 at f = 0, stopped by the cap at 8 at f = 0.2: the same 8 epochs
    assert reason_only == {"loss_nan"}


def test_a_reason_only_change_is_no_change():
    """I1 (the reviewer's probe): a final with 8 rows that died inside epoch 9 stops at epoch 8,
    its ``epochs_trained`` (supervised.py:314-316). At a 20 % smaller cap it stops by the cap at 8
    with the same primary: only the reason differs, and that is no change."""
    spec = e5.StopSpec(sweep=False, plateau_stop=True, schedule_epochs=4, max_epochs=12, spe=SPE)
    rows = tuple(e5.LogRow(e, e * SPE, e / 100, True, e, 10.0 * e) for e in range(1, 9))
    f0, cf = e5.replay_run(rows, spec, 95.0, 0.2)
    assert (f0.stopped_by, cf.stopped_by) == ("diverged", "compute_cap")
    assert f0.stop_epoch == cf.stop_epoch == 8 and f0.primary_epoch == cf.primary_epoch == 8


def test_replay_refuses_a_log_the_rule_does_not_produce(tiny, monkeypatch, tmp_path):
    """The logged ``improved`` / ``best_epoch`` columns are re-derived on every row; a row the
    frozen rule would not have written is an inconsistency, never silently accepted. So is a
    sweep row with a top-1 where the sweep did not stop."""
    cfg = sup_cfg(schedule_epochs=4, max_epochs=12, compute_cap_gpu_s=95.0)
    data = tiny_data()
    train(monkeypatch, cfg, data, tmp_path / "final", gpu=ten, value_at=peak_at(6))
    rows = list(e5.read_train_log(tmp_path / "final" / "train_log.csv"))
    rows[3] = dataclasses.replace(rows[3], best_epoch=2)
    with pytest.raises(e5.Inconsistent, match="best_epoch"):
        e5.replay_run(tuple(rows), e5.StopSpec.of(cfg, data.spe), 95.0, 0.1)
    cfg = scenario_cfg("sweep_loss_nan")  # diverged inside epoch 3: no row validated
    train(monkeypatch, cfg, data, tmp_path / "sweep", gpu=ten, value_at=flat,
          nan_loss_step=2 * SPE + 1)  # fmt: skip
    rows = list(e5.read_train_log(tmp_path / "sweep" / "train_log.csv"))
    rows[-1] = dataclasses.replace(rows[-1], val=0.5)
    with pytest.raises(e5.Inconsistent, match="only where it stopped"):
        e5.replay_run(tuple(rows), e5.StopSpec.of(cfg, data.spe), 130.0, 0.1)


def test_a_resumed_run_replays_from_its_own_log(tiny, monkeypatch, tmp_path):
    """A final that crashes in epoch 7 (its last checkpoint at 5), resumes with a meter that
    charges the resumed epochs differently, crashes again in its stop phase (before primary.pt),
    and replays the stop. The replay of its final log reproduces it, and each counterfactual
    equals a fresh trainer run charged this log's own per-epoch GPU-seconds."""
    cfg = sup_cfg(schedule_epochs=4, max_epochs=12, compute_cap_gpu_s=95.0, force_epochs=(5,),
                  heartbeat_s=0.0)  # fmt: skip
    data = tiny_data()
    run_dir = tmp_path / "run"
    value_at = peak_at(6)

    def attempt(beat):
        monkeypatch.setattr(tl, "GpuSecondsMeter", meter(lambda e: 10.0 + (e % 3)))
        arm = ts.SupArm(cfg, data, device=CPU, fresh=not tl.has_checkpoint(run_dir))
        scripted(value_at)(arm)
        return tl.run_training(cfg, run_dir, arm, data, device=CPU, identity=ident(cfg),
                               beat=beat)  # fmt: skip

    with pytest.raises(_Crash):
        attempt(crash_after_step(6 * SPE + 1))
    real = tl.write_weights

    def crash_on_primary(path, *a, **k):
        if Path(path).name == "primary.pt":
            raise _Crash("simulated crash before primary.pt")
        return real(path, *a, **k)

    monkeypatch.setattr(tl, "write_weights", crash_on_primary)
    with pytest.raises(_Crash):
        attempt(lambda fields: None)
    monkeypatch.setattr(tl, "write_weights", real)
    out = attempt(lambda fields: None)
    assert out.resumed
    primary = events(run_dir, "stop")[-1]["primary_step"] // data.spe
    rows = e5.read_train_log(run_dir / "train_log.csv")
    spec = e5.StopSpec.of(cfg, data.spe)
    f0, _ = e5.replay_run(rows, spec, 95.0, 0.0)
    assert stop_key(f0) == outcome_key(out, primary)
    per_epoch = [rows[0].gpu_s_cum] + [
        b.gpu_s_cum - a.gpu_s_cum for a, b in itertools.pairwise(rows)
    ]
    assert per_epoch != [10.0 + (e % 3) for e in range(1, len(rows) + 1)]  # the resume shows
    for f in FS:
        _, cf = e5.replay_run(rows, spec, 95.0, f)
        o, p = train(monkeypatch, dataclasses.replace(cfg, compute_cap_gpu_s=95.0 * (1.0 - f)),
                     data, tmp_path / f"re{f}", gpu=lambda e: per_epoch[e - 1],
                     value_at=value_at)  # fmt: skip
        assert stop_key(cf) == outcome_key(o, p), f


# --------------------------------------------------------------------------- 2. the W1 shares


def test_fractions_are_the_w1_median_shares():
    """The real W1 bench files (P0-era engineering measurements): f_cell is the median row's
    ``share_of_P_step_pct`` / 100, one per primary cell; the CIFAR anchor rows are read but no
    Arm S run asks for them."""
    w1 = REPO / e5.W1
    pcore = e5.read_fractions(w1 / e5.READINGS["P"])
    ecore = e5.read_fractions(w1 / e5.READINGS["E"])
    datasets = ("forda", "elecdev", "pendigits", "audiomnist", "sc35", "adult", "helena", "jannis")
    primary = {f"{d}__b{b}" for d in datasets for b in (1, 2, 3)}
    assert primary <= set(pcore) and primary <= set(ecore)
    assert pcore["sc35__b2"] == 7.565845398309411 / 100
    assert ecore["forda__b2"] == 27.10393403232312 / 100
    assert max(pcore[c] for c in primary) < 0.08 and max(ecore[c] for c in primary) < 0.28


def test_fractions_refuse_a_duplicate_median(tmp_path):
    path = tmp_path / "f.csv"
    write_fraction_file(path, {"forda__b1": 5.0})
    with path.open("a", encoding="utf-8") as f:
        f.write("forda,b1,median,1,1,timing,1,6.0,6.0\n")
    with pytest.raises(e5.Inconsistent, match="forda__b1"):
        e5.read_fractions(path)


# --------------------------------------------------------------------------- 3. real configs


def test_real_frozen_arm_s_configs_load(tmp_path):
    """The script reads a run's horizon through the runner's own reader (frozen layer + derived
    layer). Checked on two committed grid configs, a tabular final and a TS sweep point, with a
    made-up derived file (no real derived value is read). The run-directory copies it checks are
    the runner's file names."""
    assert (e5.RUN_CONFIG, e5.DERIVED_COPY) == (runner_run.RUN_CONFIG, runner_run.DERIVED_FILE)
    assert e5.SUMMARY_FILE == runner_run.SUMMARY_FILE and e5.EVENTS == tl.EVENTS
    root = make_root(tmp_path)
    for run_id in ("p5-adult-b1-sup-s0", "p2-forda-b1-sup-s0-lrA"):
        shutil.copyfile(REPO / "configs" / "runs" / f"{run_id}.yaml",
                        root / "configs" / "runs" / f"{run_id}.yaml")  # fmt: skip
    write_derived(root, "p5-adult-b1-sup-s0", 1234.5)
    write_derived(root, "p2-forda-b1-sup-s0-lrA", 1234.5)
    final = e5.load_config(root, "p5-adult-b1-sup-s0")
    point = e5.load_config(root, "p2-forda-b1-sup-s0-lrA")
    assert final.compute_cap_gpu_s == point.compute_cap_gpu_s == 1234.5
    fs, ps = e5.StopSpec.of(final, 137), e5.StopSpec.of(point, 13)
    assert (fs.sweep, fs.plateau_stop, ps.sweep, ps.plateau_stop) == (False, True, True, False)
    # the committed horizons: adult b1's G3 time-cap 399 and FordA's epoch cap 300, x 3
    assert (fs.schedule_epochs, fs.max_epochs, ps.schedule_epochs, ps.max_epochs) == (
        399, 1197, 300, 900)  # fmt: skip
    assert (ps.patience, ps.warmup_epochs) == (30, 15)


def test_every_real_arm_s_config_reads(tmp_path):
    """All committed Arm S grid configs: the script finds 168 (24 cells x 5 finals + 2 sweep
    points), reads each through the runner's reader (made-up derived caps), and each is a horizon
    the replay mirrors: a final with the plateau rule, a sweep point without, the hard ceiling at
    3 x the schedule."""
    root = make_root(tmp_path)
    for path in sorted((REPO / "configs" / "runs").glob("p*-*-sup-s*.yaml")):
        shutil.copyfile(path, root / "configs" / "runs" / path.name)
    ids = e5.arm_s_runs(root)
    seen = {}
    for rid in ids:
        write_derived(root, str(rid), 1234.5)
        cfg = e5.load_config(root, str(rid))
        spec = e5.StopSpec.of(cfg, 7)
        assert spec.sweep == (rid.suffix is not None) and spec.plateau_stop == (not spec.sweep)
        assert spec.max_epochs == 3 * spec.schedule_epochs
        key = (cfg.dataset.domain, spec.sweep)
        seen[key] = seen.get(key, 0) + 1
    assert len(ids) == 168
    assert seen == {("ts", False): 45, ("ts", True): 18, ("audio", False): 30,
                    ("audio", True): 12, ("tab", False): 45, ("tab", True): 18}  # fmt: skip


# --------------------------------------------------------------------------- 4. end to end

SCHED = 4  # every fixture dataset layer gets epoch_cap 4: S finals 4 / 12, patience 8, floor 11


@dataclasses.dataclass(frozen=True)
class CellPlan:
    """One fixture cell: its cap_S, GPU-s per epoch, the 5 finals' (top-1, NaN-loss step) and the
    sweep points' top-1."""

    n_classes: int
    cap: float
    gpu: Callable[[int], float]
    finals: tuple
    sweep: Callable[[int], float]


def creep(e):
    """Best epoch 5: after it, gains below the 0.1 % threshold never reset the patience clock."""
    return e / 10 if e <= 5 else 0.5 + 0.00004 * (e - 5)


PLANS = {
    # TS. cap 112 at 10 GPU-s per epoch: the finals stop at 11 (compute_cap, or plateau when
    # flat), s2 diverges at 7 (val NaN), s3 inside epoch 9 (train loss; stop epoch 8). P (7 %)
    # moves the cap to epoch 10 and E (25 %) to 8; no final's best epoch is cut, so only stop
    # epochs move (stop-only: counted, never flagged). Under E, s3 stops by the cap at 8: the
    # same 8 epochs and primary as its divergence, so no change at all (I1).
    "forda__b1": CellPlan(
        2,
        112.0,
        ten,
        (
            (peak_at(5), None),
            (flat, None),
            (nan_at(7), None),
            (rising, 8 * SPE + 1),
            (peak_at(3), None),
        ),
        flat,
    ),
    # TS. A cap that never binds: the hard ceiling (rising) or the plateau (flat) at f = 0 and
    # under every reading.
    "elecdev__b2": CellPlan(
        7,
        1e6,
        ten,
        ((rising, None), (flat, None), (peak_at(2), None), (creep, None), (rising, None)),
        flat,
    ),
    # Tabular. cap 86: the finals stop at 9; P (6 %) at 8, E (30 %) at 6. Rising finals lose
    # their best epoch (the proxy); the sweep truncation moves under E only (3 -> 2).
    "adult__b1": CellPlan(
        2,
        86.0,
        ten,
        ((rising, None), (peak_at(4), None), (peak_at(8), None), (creep, None), (rising, None)),
        flat,
    ),
    # Audio. 12/8 GPU-s per epoch, cap 82: the finals stop at 8 and the sweeps at 3 (32 >= 20.5).
    # P (3 %) moves only the sweeps (20 >= 19.885): a sweep-only cell. E (30 %) moves all.
    "audiomnist__b1": CellPlan(
        10,
        82.0,
        lambda e: 12.0 if e % 2 else 8.0,
        ((rising, None), (flat, None), (peak_at(2), None), (flat, None), (rising, None)),
        flat,
    ),
}
PCT = {
    "P": {"forda__b1": 7.0, "elecdev__b2": 7.0, "adult__b1": 6.0, "audiomnist__b1": 3.0},
    "E": {"forda__b1": 25.0, "elecdev__b2": 25.0, "adult__b1": 30.0, "audiomnist__b1": 30.0},
}
# a GPU re-measurement (reading G): FordA's stop epochs move (cap 98.56 -> epoch 10), nothing
# else; so G changes runs but flags no cell
GPU = {"forda__b1": 12.0, "elecdev__b2": 0.0, "adult__b1": 1.0, "audiomnist__b1": 1.0}
ZERO = {r: dict.fromkeys(PCT[r], 0.0) for r in PCT}
FINALS, POINTS = tuple(f"s{k}" for k in range(5)), ("s0-lrA", "s0-lrB")


def run_ids(cell_id):
    ds, bb = cell_id.split("__")
    return [f"p2-{ds}-{bb}-sup-{s}" for s in (*FINALS, *POINTS)]


def write_derived(root, run_id, cap):
    fields = {"compute_cap_gpu_s": cap}
    if not run_id.endswith(("-lrA", "-lrB")):
        fields["lr"] = 1e-3  # an S final also gets its LR from the derived layer
    path = derived_path(run_id, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fields, sort_keys=True), encoding="utf-8")


def write_fraction_file(path, pct):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("slug", "backbone", "stat", "step_P_ms", "step_S_ms", "p_source", "mask_ms",
                    "share_of_P_step_pct", "cap_S_inflation_pct"))  # fmt: skip
        for cell, x in pct.items():
            slug, bb = cell.split("__")
            # mean and p90 differ from the median, so a reader of the wrong row fails the tests
            for stat, v in (("median", x), ("mean", x + 1.0), ("p90", x + 2.0)):
                w.writerow((slug, bb, stat, "100.0", "80.0", "timing", "1.0", repr(v), repr(v)))


def write_fractions(root, pct):
    for reading, name in e5.READINGS.items():
        write_fraction_file(root / e5.W1 / name, pct[reading])


def share(pct, cell):
    return float(repr(pct[cell])) / 100.0  # exactly the script's parse


def trainer_cfg(cfg, cap=None):
    """What the trainer needs on the CPU in a test; nothing here touches a stop input."""
    cfg = dataclasses.replace(
        cfg,
        data=DataCfg(num_workers=0, persistent_workers=False, pin_memory=False),
        checkpoint=dataclasses.replace(cfg.checkpoint, min_interval_s=1e9, force_epochs=()),
        heartbeat_s=3600.0,
    )
    return cfg if cap is None else dataclasses.replace(cfg, compute_cap_gpu_s=cap)


def cell_data(cell_id, plan):
    ds = cell_id.split("__")[0]
    return dataclasses.replace(tiny_data(), pool_slug=ds, data_slug=ds, n_classes=plan.n_classes)


def schedule_of(plan, run_id):
    """(top-1, NaN-loss step) of one fixture run."""
    if run_id.endswith(POINTS):
        return plan.sweep, None
    return plan.finals[int(run_id.rsplit("-s", 1)[1])]


def build_root(tmp_path, monkeypatch, plans, pct):
    """A scratch ``--root``: config layers, short-cap dataset layers, the frozen Arm S grid
    configs (finals s0-s4, sweep points lrA/lrB), their derived layers, ``cell_budgets.csv``,
    the two W1 share files, and ``runs/`` written by the trainer, with the run-directory copies
    of the config and the derived file that ``runner.run`` makes. Returns (root, truth): truth
    maps each run id to the trainer's (RunOutcome, primary epoch)."""
    root = make_root(tmp_path / "root")
    for cell_id in plans:
        layer = root / "configs" / "datasets" / f"{cell_id.split('__')[0]}.yaml"
        text = layer.read_text(encoding="utf-8")
        lines = [ln if not ln.startswith("  epoch_cap:") else f"  epoch_cap: {SCHED}"
                 for ln in text.splitlines()]  # fmt: skip
        layer.write_text("\n".join(lines) + "\n", encoding="utf-8")
    truth = {}
    for cell_id, plan in plans.items():
        ds, bb = cell_id.split("__")
        sweep.cell_budgets_table(root).append([{
            "cell_id": cell_id, "phase": "p2", "cap_s_gpu_s": plan.cap,
            **{f"primary_gpu_s_s{k}": plan.cap for k in range(3)},
            **{f"primary_stopped_by_s{k}": "plateau" for k in range(3)},
            "written_by": f"p2-cap-{ds}-{bb}", "written_utc": "2026-12-03T00:00:00Z",
            "inputs_sha256": "0" * 64,
        }])  # fmt: skip
        data = cell_data(cell_id, plan)
        for run_id in run_ids(cell_id):
            grid_config(root, run_id)
            write_derived(root, run_id, plan.cap)
            cfg = sweep.read_frozen_config(run_id, root=root, derived=derived_path(run_id, root))
            run_dir = root / "runs" / run_id
            value_at, nan_step = schedule_of(plan, run_id)
            out, primary = train(monkeypatch, trainer_cfg(cfg), data, run_dir, gpu=plan.gpu,
                                 value_at=value_at, nan_loss_step=nan_step)  # fmt: skip
            truth[run_id] = (out, primary)
            # runner.run's first-start copies (R20), then its summary
            shutil.copyfile(root / "configs" / "runs" / f"{run_id}.yaml",
                            run_dir / runner_run.RUN_CONFIG)  # fmt: skip
            shutil.copyfile(derived_path(run_id, root), run_dir / runner_run.DERIVED_FILE)
            atomic_write_json(run_dir / "train_summary.json", {
                **dataclasses.asdict(out), "primary_path": "primary.pt", "hfix_path": None,
                "run_id": run_id, "kind": cfg.run.kind, "spe": data.spe, "device": "cpu",
                "end_utc": "2026-12-03T00:00:00Z", "thermal": None,
                **ts.sup_summary_fields(out, cfg),
            })  # fmt: skip
    write_fractions(root, pct)
    return root, truth


def run_main(root, out, *extra):
    return e5.main(["--root", str(root), "--out", str(out), *extra])


def read_runs_csv(out):
    with (out / e5.RUNS_CSV).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summary_of(out):
    return json.loads((out / e5.SUMMARY_JSON).read_text(encoding="utf-8"))


def by_domain(rd, key):
    return {d: v[key] for d, v in rd["by_domain"].items()}


def _int(s):
    return None if s == "" else int(s)


def test_f0_reproduces_every_fixture_run(tiny, monkeypatch, tmp_path, capsys):
    """The required sanity check: with f_cell = 0 under both readings, the script reproduces every
    fixture run's recorded stop (reason, epoch, best epoch) and primary checkpoint exactly, and
    reports no change anywhere. No reading G without ``--fractions-remeasured``, and it says so."""
    root, truth = build_root(tmp_path, monkeypatch, PLANS, ZERO)
    out = tmp_path / "out"
    assert run_main(root, out) == 0
    rows = read_runs_csv(out)
    assert len(rows) == 2 * len(truth)
    for r in rows:
        o, primary = truth[r["run_id"]]
        want = (o.stopped_by, o.epochs_trained, o.best_epoch, primary)
        assert (r["rec_stopped_by"], int(r["rec_stop_epoch"]), _int(r["rec_best_epoch"]),
                int(r["rec_primary_epoch"])) == want  # fmt: skip
        assert (r["cf_stopped_by"], int(r["cf_stop_epoch"]), _int(r["cf_best_epoch"]),
                int(r["cf_primary_epoch"])) == want  # fmt: skip
        assert r["changed"] == "False" and float(r["cap_reduced"]) == float(r["cap_s"])
        # kept from round 0: the stop epoch is epochs_trained, so the two columns now agree
        assert (r["rec_epochs_trained"], r["cf_epochs_trained"]) == (
            r["rec_stop_epoch"], r["cf_stop_epoch"])  # fmt: skip
    s = summary_of(out)
    assert s["label"] == "Exploratory (pre-declared 2026-11-30); never a verdict"
    assert s["n_runs"] == s["f0"]["n_reproduced"] == len(truth) == 28
    assert {truth[i][0].stopped_by for i in truth} == {
        "plateau", "compute_cap", "hard_ceiling", "diverged"}  # fmt: skip
    for reading in ("P", "E"):
        rd = s["readings"][reading]
        assert rd["n_changed"] == rd["n_checkpoint_changed"] == rd["n_stop_only"] == 0
        assert rd["flags_cells"] is False and rd["affected_cells"] == []
        assert rd["template"] == "T-E5-1"
        assert by_domain(rd, "n_runs") == {"ts": 14, "audio": 7, "tab": 7}
        assert rd["fractions"].startswith(f"docs/paper/exploratory/w1/{e5.READINGS[reading]}: ")
    assert s["readings"]["P"]["d26_flags_cells"] is False
    assert s["template_fields"]["T-E5-1 or T-E5-2"] == "T-E5-1"
    assert "G" not in s["readings"] and s["remeasured"]["given"] is False
    assert s["template_fields"]["e5.remeasured"] is None
    assert "G: no --fractions-remeasured" in capsys.readouterr().out
    assert not any("benefit" in k for k in s["inputs"])


def test_counts_cells_and_the_trainer_agree(tiny, monkeypatch, tmp_path, capsys):
    """Non-zero shares. Every P and E counterfactual the script prints is checked against the
    trainer re-run from scratch at cap_S x (1 - f_cell); then the counts per domain, the flagged
    cells (a moved checkpoint flags, a moved stop epoch alone does not), their bases (proxy,
    sweep_only), the template fields, and reading G from ``--fractions-remeasured``."""
    root, _ = build_root(tmp_path, monkeypatch, PLANS, PCT)
    remeasured = tmp_path / "remeasured.csv"
    write_fraction_file(remeasured, GPU)
    out = tmp_path / "out"
    assert run_main(root, out, "--fractions-remeasured", str(remeasured)) == 0
    rows = read_runs_csv(out)
    assert len(rows) == 3 * 28
    by = {(r["reading"], r["run_id"]): r for r in rows}
    pct = {**PCT, "G": GPU}
    for (reading, run_id), r in by.items():
        cell_id = r["cell_id"]
        plan, f = PLANS[cell_id], share(pct[reading], cell_id)
        assert float(r["f_cell"]) == f and float(r["cap_reduced"]) == plan.cap * (1.0 - f)
        if reading == "G":
            continue  # the same replay; its counts are checked below
        frozen = sweep.read_frozen_config(run_id, root=root, derived=derived_path(run_id, root))
        cfg = trainer_cfg(frozen, cap=plan.cap * (1.0 - f))
        value_at, nan_step = schedule_of(plan, run_id)
        o, primary = train(monkeypatch, cfg, cell_data(cell_id, plan),
                           tmp_path / "rerun" / reading / run_id, gpu=plan.gpu,
                           value_at=value_at, nan_loss_step=nan_step)  # fmt: skip
        assert (r["cf_stopped_by"], int(r["cf_stop_epoch"]), _int(r["cf_best_epoch"]),
                int(r["cf_primary_epoch"])) == (o.stopped_by, o.epochs_trained, o.best_epoch,
                                                primary), (reading, run_id)  # fmt: skip
    s = summary_of(out)
    p, e, g = (s["readings"][k] for k in "PEG")
    # P: forda s0, s1, s4 stop only; adult s0, s4 checkpoint, s1-s3 stop only; audio both sweeps
    assert (p["n_changed"], p["n_checkpoint_changed"], p["n_stop_only"]) == (10, 4, 6)
    assert by_domain(p, "n_changed") == {"ts": 3, "audio": 2, "tab": 5}
    assert by_domain(p, "n_checkpoint_changed") == {"ts": 0, "audio": 2, "tab": 2}
    assert by_domain(p, "n_stop_only") == {"ts": 3, "audio": 0, "tab": 3}
    assert (p["n_checkpoint_changed_finals"], p["n_checkpoint_changed_sweep"]) == (2, 2)
    assert p["n_primary_changed"] == p["n_checkpoint_changed"]
    # I4: FordA's stop epochs move under P but no checkpoint does: counted, not flagged
    assert p["flags_cells"] is True and p["d26_flags_cells"] is True
    assert p["template"] == "T-E5-2"
    assert p["affected_cells"] == ["adult__b1", "audiomnist__b1"]
    assert {c: p["cells"][c]["basis"] for c in p["affected_cells"]} == {
        "adult__b1": "proxy", "audiomnist__b1": "sweep_only"}  # fmt: skip
    assert p["clauses"] == {"not_kept": ["adult__b1"], "sweep_only": ["audiomnist__b1"],
                            "sweep_changed": ["audiomnist__b1"]}  # fmt: skip
    # E: I1 - forda s3 stops at 8 either way (diverged inside epoch 9, or the cap at 8)
    assert (e["n_changed"], e["n_checkpoint_changed"], e["n_stop_only"]) == (17, 9, 8)
    assert by_domain(e, "n_changed") == {"ts": 3, "audio": 7, "tab": 7}
    assert by_domain(e, "n_checkpoint_changed") == {"ts": 0, "audio": 4, "tab": 5}
    assert e["affected_cells"] == ["adult__b1", "audiomnist__b1"] and e["template"] == "T-E5-2"
    assert e["clauses"] == {"not_kept": ["adult__b1", "audiomnist__b1"], "sweep_only": [],
                            "sweep_changed": ["adult__b1", "audiomnist__b1"]}  # fmt: skip
    s3 = by[("E", "p2-forda-b1-sup-s3")]
    assert (s3["rec_stopped_by"], s3["cf_stopped_by"]) == ("diverged", "compute_cap")
    assert s3["rec_stop_epoch"] == s3["cf_stop_epoch"] == "8" and s3["changed"] == "False"
    # G: the re-measured share moves FordA's stop epochs only: three runs change, nothing flags
    assert (g["n_changed"], g["n_checkpoint_changed"], g["n_stop_only"]) == (3, 0, 3)
    assert g["flags_cells"] is False and g["affected_cells"] == [] and g["template"] == "T-E5-1"
    assert "d26_flags_cells" not in g and "d26_flags_cells" not in e
    assert s["remeasured"]["given"] is True
    assert s["inputs"][s["remeasured"]["path"]] == sha256_file(remeasured)
    # proxy: the mean over the 5 finals of val top-1 (points) at the recorded primary and at the
    # checkpoint Arm S would have selected had it stopped earlier, from the logs; no Δ
    proxy = p["cells"]["adult__b1"]
    finals = [by[("P", i)] for i in run_ids("adult__b1")[:5]]
    fin = [schedule_of(PLANS["adult__b1"], i)[0] for i in run_ids("adult__b1")[:5]]
    rec = [v(int(r["rec_primary_epoch"])) for v, r in zip(fin, finals, strict=True)]
    cf = [v(int(r["cf_primary_epoch"])) for v, r in zip(fin, finals, strict=True)]
    assert proxy["val_primary"] == pytest.approx(100 * sum(rec) / 5, abs=1e-9)
    assert proxy["val_earlier"] == pytest.approx(100 * sum(cf) / 5, abs=1e-9)
    assert proxy["val_earlier"] < proxy["val_primary"]
    assert (proxy["val_n_finals"], proxy["val_finals_excluded"]) == (5, [])
    assert proxy["finals_primary_changed"] == ["p2-adult-b1-sup-s0", "p2-adult-b1-sup-s4"]
    assert proxy["finals_stop_only"] == [f"p2-adult-b1-sup-s{k}" for k in (1, 2, 3)]
    assert proxy["sweep_changed"] is False and proxy["sweep_points_changed"] == []
    assert "delta_earlier" not in proxy and "delta_primary" not in proxy
    # sweep-only: the truncation moved; its top-1 there was never logged; no value to fill
    only = p["cells"]["audiomnist__b1"]
    assert only["sweep_changed"] is True and only["val_earlier"] is None
    assert only["sweep_points_changed"] == [f"p2-audiomnist-b1-sup-{x}" for x in POINTS]
    moved = [by[("P", i)] for i in run_ids("audiomnist__b1")[5:]]
    assert all(r["primary_changed"] == "True" and r["cf_val_known"] == "False" for r in moved)
    assert all(r["val_earlier"] == "" and r["earlier_ckpt_kept"] == "False" for r in moved)
    # a stop-only run keeps its evaluated checkpoint
    f0r = by[("P", "p2-forda-b1-sup-s0")]
    assert (f0r["stop_changed"], f0r["primary_changed"], f0r["stop_only"]) == (
        "True", "False", "True")  # fmt: skip
    assert f0r["earlier_ckpt_kept"] == "True"
    # the literal reading of the plan's proxy, row e' of train_log.csv, is printed per run
    s0 = by[("P", "p2-adult-b1-sup-s0")]
    assert float(s0["val_at_cf_stop_epoch"]) == rising(int(s0["cf_stop_epoch"]))
    # the template's fields, by their exact names
    tf = s["template_fields"]
    assert tf["T-E5-1 or T-E5-2"] == "T-E5-2" and tf["e5.p.cells"] == p["affected_cells"]
    assert (tf["e5.p.n_changed"], tf["e5.e.n_changed"]) == (10, 17)
    # T1: the stop-only counts (stop epoch moved, checkpoint not), for T-E5-1/-3's wording
    assert (tf["e5.p.n_stop_only"], tf["e5.e.n_stop_only"]) == (
        p["n_stop_only"], e["n_stop_only"]) == (6, 8)  # fmt: skip
    assert tf["e5.p.domains"] == by_domain(p, "n_changed")
    assert tf["e5.e.domains"] == by_domain(e, "n_changed")
    assert tf["e5.val_earlier"] == {"adult__b1": proxy["val_earlier"]}
    assert tf["e5.val_primary"] == {"adult__b1": proxy["val_primary"]}
    assert tf["e5.remeasured"]["n_checkpoint_changed"] == 0 and tf["e5.gpu_h"] is None
    # G's domains count the runs that change, like e5.p.domains and e5.e.domains
    assert tf["e5.remeasured"]["domains"] == by_domain(g, "n_changed") == {
        "ts": 3, "audio": 0, "tab": 0}  # fmt: skip
    # every input under the root is pinned by sha256
    for rel in ("results/cell_budgets.csv", "configs/runs/p2-adult-b1-sup-s0.yaml",
                "configs/derived/p2-adult-b1-sup-s0.json", "configs/backbones/b1.yaml",
                *(f"runs/p2-adult-b1-sup-s0/{n}" for n in (
                    "train_log.csv", "train_summary.json", "events.jsonl", "config.yaml",
                    "derived.json"))):  # fmt: skip
        assert s["inputs"][rel] == sha256_file(root / rel), rel
    said = capsys.readouterr().out
    assert "e5: P:" in said and "e5: G:" in said


def test_the_proxy_averages_the_finals_that_have_a_value(tiny, monkeypatch, tmp_path):
    """A final that diverged before any improvement keeps init.pt, which has no logged top-1: the
    proxy averages the other finals, at both checkpoints, and names the one left out."""
    plan = PLANS["adult__b1"]
    finals = (*plan.finals[:3], (nan_at(1), None), plan.finals[4])
    root, _ = build_root(tmp_path, monkeypatch, {"adult__b1": dataclasses.replace(
        plan, finals=finals)}, PCT)  # fmt: skip
    out = tmp_path / "out"
    assert run_main(root, out) == 0
    proxy = summary_of(out)["readings"]["P"]["cells"]["adult__b1"]
    assert (proxy["val_n_finals"], proxy["val_finals_excluded"]) == (4, ["p2-adult-b1-sup-s3"])
    assert proxy["val_primary"] == pytest.approx(100 * (0.09 + 0.2 + 0.4 + 0.09) / 4, abs=1e-9)
    assert proxy["val_earlier"] == pytest.approx(100 * (0.08 + 0.2 + 0.4 + 0.08) / 4, abs=1e-9)


def test_digest_lists_every_output(tiny, monkeypatch, tmp_path):
    plans = {"adult__b1": PLANS["adult__b1"]}
    root, _ = build_root(tmp_path, monkeypatch, plans, PCT)
    out = tmp_path / "out"
    assert run_main(root, out) == 0
    lines = (out / e5.DIGEST).read_text(encoding="utf-8").splitlines()
    assert lines == [f"{sha256_file(out / n)}  {n}" for n in sorted((e5.RUNS_CSV, e5.SUMMARY_JSON))]
    first = {n: (out / n).read_bytes() for n in (e5.RUNS_CSV, e5.SUMMARY_JSON, e5.DIGEST)}
    assert run_main(root, tmp_path / "again") == 0  # deterministic: same inputs, same bytes
    assert first == {n: (tmp_path / "again" / n).read_bytes() for n in first}


# --------------------------------------------------------------------------- 5. refusals


_ONE_CELL: dict[str, Path] = {}


@pytest.fixture
def one_cell(tiny, monkeypatch, tmp_path, tmp_path_factory):
    """A private copy of a one-cell root (adult__b1, affected under both readings). The trainer
    writes it once, inside the first requesting test (so ``process_state`` restores the process
    flags as for any trainer test); every later test copies it."""
    if "root" not in _ONE_CELL:
        base = tmp_path_factory.mktemp("e5-one-cell")
        _ONE_CELL["root"], _ = build_root(base, monkeypatch, {"adult__b1": PLANS["adult__b1"]},
                                          PCT)  # fmt: skip
    root = tmp_path / "root"
    shutil.copytree(_ONE_CELL["root"], root)
    return root


@pytest.mark.parametrize(
    "missing",
    [
        "results/cell_budgets.csv",
        f"{e5.W1}/bench_fractions_pcore.csv",
        f"{e5.W1}/bench_fractions_ecore.csv",
        "runs/p2-adult-b1-sup-s3/train_log.csv",
        "runs/p2-adult-b1-sup-s0-lrB/train_summary.json",
        "configs/derived/p2-adult-b1-sup-s1.json",
        "runs/p2-adult-b1-sup-s2/events.jsonl",
        "runs/p2-adult-b1-sup-s4/derived.json",
        "runs/p2-adult-b1-sup-s0-lrA/config.yaml",
    ],
)
def test_missing_input_is_exit_2(one_cell, tmp_path, capsys, missing):
    (one_cell / missing).unlink()
    out = tmp_path / "out"
    assert run_main(one_cell, out) == 2
    assert "missing" in capsys.readouterr().err and not out.exists()


def test_no_arm_s_config_is_exit_2(tmp_path, capsys):
    root = make_root(tmp_path / "root")
    assert run_main(root, tmp_path / "out") == 2
    assert "Arm S" in capsys.readouterr().err


def test_a_missing_or_partial_remeasured_file_is_exit_2(one_cell, tmp_path, capsys):
    out = tmp_path / "out"
    assert run_main(one_cell, out, "--fractions-remeasured", str(tmp_path / "no.csv")) == 2
    assert "missing" in capsys.readouterr().err and not out.exists()
    partial = tmp_path / "partial.csv"
    write_fraction_file(partial, {"forda__b1": 5.0})  # no adult__b1 row
    assert run_main(one_cell, out, "--fractions-remeasured", str(partial)) == 2
    err = capsys.readouterr().err
    assert "missing" in err and "adult__b1" in err and not out.exists()


def test_out_inside_the_inputs_or_a_file_is_exit_2(one_cell, tmp_path, capsys):
    """M4: an ``--out`` that is the root, or lies in its results/, runs/, configs/ or the W1
    directory, is refused before anything is read; so is an existing file."""
    for out in (one_cell, one_cell / "results" / "e5", one_cell / "runs" / "x",
                one_cell / "configs", one_cell / e5.W1 / "out"):  # fmt: skip
        before = sorted(p.name for p in out.parent.iterdir())
        assert run_main(one_cell, out) == 2, out
        assert "--out" in capsys.readouterr().err
        assert sorted(p.name for p in out.parent.iterdir()) == before
    a_file = tmp_path / "file"
    a_file.write_text("x", encoding="utf-8")
    assert run_main(one_cell, a_file) == 2
    assert "--out" in capsys.readouterr().err and a_file.read_text(encoding="utf-8") == "x"


def _edit_summary(root, run, /, **fields):
    path = root / "runs" / run / "train_summary.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    atomic_write_json(path, {**doc, **fields})


def _edit_budget(root, cap):
    path = root / "results" / "cell_budgets.csv"
    text = path.read_text(encoding="utf-8").replace(",86.0,", f",{cap!r},", 1)
    path.write_text(text, encoding="utf-8")


def _edit_stop_event(root, run, **fields):
    path = root / "runs" / run / "events.jsonl"
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        doc = json.loads(line)
        if doc["kind"] == "stop":
            doc = {**doc, **fields}
        lines.append(json.dumps(doc, sort_keys=True))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _append(root, rel, data):
    path = root / rel
    path.write_bytes(path.read_bytes() + data)


def _extend_log(root, run):
    """One more row after the recorded stop: epoch n + 1, as if the run had gone on."""
    path = root / "runs" / run / "train_log.csv"
    table = decode_csv_lines(path.read_bytes())
    head, last = table[0], dict(zip(table[0], table[-1], strict=True))
    n = int(last["epoch"])
    last.update(epoch=str(n + 1), step=str((n + 1) * SPE),
                gpu_s_cum=repr(float(last["gpu_s_cum"]) + 10.0))  # fmt: skip
    _append(root, path.relative_to(root), encode_csv_line([last[c] for c in head]))


@pytest.mark.parametrize(
    "edit, match",
    [
        # a summary the frozen rule does not reproduce from the run's own log
        (lambda r: _edit_summary(r, "p2-adult-b1-sup-s1", epochs_trained=7), "f_cell = 0"),
        (lambda r: _edit_summary(r, "p2-adult-b1-sup-s2", stopped_by="plateau"), "f_cell = 0"),
        (lambda r: _edit_summary(r, "p2-adult-b1-sup-s0", best_epoch=3), "f_cell = 0"),
        (lambda r: _edit_summary(r, "p2-adult-b1-sup-s0", run_id="p2-adult-b1-sup-s4"), "run_id"),
        # M2: the primary is read from the trainer's stop event, not derived
        (lambda r: _edit_stop_event(r, "p2-adult-b1-sup-s1", primary_step=3 * SPE), "f_cell = 0"),
        (lambda r: _edit_stop_event(r, "p2-adult-b1-sup-s1", primary_step=17), "primary_step"),
        # M1: the log goes on past the stop the rule replays
        (lambda r: _extend_log(r, "p2-adult-b1-sup-s0"), "past"),
        # the cap a run trained against is not the cell's cap_S
        (lambda r: _edit_budget(r, 86.5), "cap"),
        # M3: the run did not train on the committed derived file or config
        (lambda r: _append(r, "runs/p2-adult-b1-sup-s3/derived.json", b" "), "derived.json"),
        (lambda r: _append(r, "runs/p2-adult-b1-sup-s0-lrA/config.yaml", b"\n"), "config.yaml"),
    ],
)
def test_inconsistent_input_is_exit_3(one_cell, tmp_path, capsys, edit, match):
    edit(one_cell)
    out = tmp_path / "out"
    assert run_main(one_cell, out) == 3
    err = capsys.readouterr().err
    assert "inconsistent" in err and match in err and not out.exists()
