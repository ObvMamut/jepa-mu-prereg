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
"""

import csv
import dataclasses
import importlib.util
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
from test_train_jepa import _tiny_recipe, events, process_state, tiny_data  # noqa: F401
from test_train_supervised import ident, sup_cfg, sweep_cfg

from jepa_mu.analysis.scorecard import BENEFIT_CSV_COLUMNS
from jepa_mu.runner import sweep
from jepa_mu.runner.resolve import DataCfg, derived_path
from jepa_mu.train import loop as tl
from jepa_mu.train import supervised as ts
from jepa_mu.utils.hashing import sha256_file
from jepa_mu.utils.log import atomic_write_json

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
    calls ``epoch_total`` exactly once per epoch, a divergence's included)."""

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
    return (s.stopped_by, s.epochs_trained, s.best_epoch, s.primary_epoch)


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
    # a NaN validation at epoch 7, before the cap's epoch 9: diverged, primary = epoch 6
    "val_nan": (False, 4, 95.0, ten, nan_at(7), None),
    # a NaN train loss at optimizer step 33, inside epoch 9 (no row 9): diverged
    "loss_nan": (False, 4, 95.0, ten, rising, 8 * SPE + 1),
    # a sweep point: plateau off, truncated at the first boundary with cum >= cap / 4
    "sweep": (True, 4, 130.0, lambda e: 7.5 + 2.5 * (e % 2), flat, None),
    # a sweep point whose cap never truncates: the hard ceiling 3 x 2 = 6
    "sweep_ceiling": (True, 2, 1e6, ten, flat, None),
    # a sweep point whose only validation is NaN: diverged at its truncation, primary = init.pt
    "sweep_val_nan": (True, 4, 130.0, ten, lambda e: math.nan, None),
}


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_replay_is_the_trainers_stop_rule(name, tiny, monkeypatch, tmp_path):
    """The script's replay against the trainer itself, at f = 0 and at three reduced caps."""
    is_sweep, sched, cap, gpu, value_at, nan_step = SCENARIOS[name]
    make = sweep_cfg if is_sweep else sup_cfg
    cfg = make(schedule_epochs=sched, max_epochs=3 * sched, compute_cap_gpu_s=cap)
    data = tiny_data()
    out, primary = train(
        monkeypatch, cfg, data, tmp_path / "f0", gpu=gpu, value_at=value_at, nan_loss_step=nan_step
    )
    rows = e5.read_train_log(tmp_path / "f0" / "train_log.csv")
    spec = e5.StopSpec.of(cfg, data.spe)
    for f in FS:
        f0, cf = e5.replay_run(rows, spec, cap, f)
        assert stop_key(f0) == outcome_key(out, primary), "f_cell = 0 must reproduce the run"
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
            assert (cf.epochs_trained, cf.best_epoch) == (out_f.epochs_trained, None)
            assert (out_f.stopped_by, primary_f) in {
                (cf.stopped_by, cf.primary_epoch), ("diverged", 0)}  # fmt: skip
        # the re-run's log is the first log's prefix: the same trajectory, stopped earlier
        n = out_f.epochs_trained
        again = e5.read_train_log(tmp_path / f"f{f}" / "train_log.csv")
        assert [dataclasses.replace(r, val=None) for r in again] == [
            dataclasses.replace(r, val=None) for r in rows[:n]
        ]


def test_the_scenarios_cover_every_stop_and_some_change(tiny, monkeypatch, tmp_path):
    """The scenarios above are not vacuous: they reach every Arm S stop reason at f = 0 and the
    reduced caps move some stop epochs and some primaries."""
    reasons, moved_stop, moved_primary = set(), 0, 0
    for name, (is_sweep, sched, cap, gpu, value_at, nan_step) in SCENARIOS.items():
        make = sweep_cfg if is_sweep else sup_cfg
        cfg = make(schedule_epochs=sched, max_epochs=3 * sched, compute_cap_gpu_s=cap)
        data = tiny_data()
        train(monkeypatch, cfg, data, tmp_path / name, gpu=gpu, value_at=value_at,
              nan_loss_step=nan_step)  # fmt: skip
        rows = e5.read_train_log(tmp_path / name / "train_log.csv")
        f0, cf = e5.replay_run(rows, e5.StopSpec.of(cfg, data.spe), cap, 0.2)
        reasons.add(f0.stopped_by)
        moved_stop += cf.stop_epoch != f0.stop_epoch
        moved_primary += cf.primary_epoch != f0.primary_epoch
    assert reasons == {"plateau", "compute_cap", "hard_ceiling", "diverged"}
    assert moved_stop >= 4 and moved_primary >= 2


def test_replay_refuses_a_log_the_rule_does_not_produce(tiny, monkeypatch, tmp_path):
    """The logged ``improved`` / ``best_epoch`` columns are re-derived on every row; a row the
    frozen rule would not have written is an inconsistency, never silently accepted."""
    cfg = sup_cfg(schedule_epochs=4, max_epochs=12, compute_cap_gpu_s=95.0)
    data = tiny_data()
    train(monkeypatch, cfg, data, tmp_path, gpu=ten, value_at=peak_at(6))
    rows = list(e5.read_train_log(tmp_path / "train_log.csv"))
    rows[3] = dataclasses.replace(rows[3], best_epoch=2)
    with pytest.raises(e5.Inconsistent, match="best_epoch"):
        e5.replay_run(tuple(rows), e5.StopSpec.of(cfg, data.spe), 95.0, 0.1)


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
    made-up derived file (no real derived value is read)."""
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
    # flat), s2 diverges at 7 (val NaN), s3 inside epoch 9 (train loss). P (7 %) moves the cap
    # to epoch 10 and E (25 %) to 8; no final's best epoch is cut, so only stop epochs move.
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
    # under both readings.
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
ZERO = {r: dict.fromkeys(PCT[r], 0.0) for r in PCT}
DELTAS = {"forda__b1": 2.5, "elecdev__b2": -0.5, "adult__b1": -1.25, "audiomnist__b1": 0.75}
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


def share(pct, reading, cell):
    return float(repr(pct[reading][cell])) / 100.0  # exactly the script's parse


def write_benefit(root, deltas):
    path = root / "results" / "benefit.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, BENEFIT_CSV_COLUMNS, restval="", lineterminator="\n")
        w.writeheader()
        for cell, d in deltas.items():
            w.writerow({"cell_id": cell, "delta": repr(d), "domain": "x"})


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


def build_root(tmp_path, monkeypatch, plans, pct, *, deltas=None):
    """A scratch ``--root``: config layers, short-cap dataset layers, the frozen Arm S grid
    configs (finals s0-s4, sweep points lrA/lrB), their derived layers, ``cell_budgets.csv``,
    the two W1 share files, and ``runs/`` written by the trainer. Returns (root, truth): truth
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
            atomic_write_json(run_dir / "train_summary.json", {  # as runner.run writes it
                **dataclasses.asdict(out), "primary_path": "primary.pt", "hfix_path": None,
                "run_id": run_id, "kind": cfg.run.kind, "spe": data.spe, "device": "cpu",
                "end_utc": "2026-12-03T00:00:00Z", "thermal": None,
                **ts.sup_summary_fields(out, cfg),
            })  # fmt: skip
    write_fractions(root, pct)
    if deltas is not None:
        write_benefit(root, deltas)
    return root, truth


def run_main(root, out):
    return e5.main(["--root", str(root), "--out", str(out)])


def read_runs_csv(out):
    with (out / e5.RUNS_CSV).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summary_of(out):
    return json.loads((out / e5.SUMMARY_JSON).read_text(encoding="utf-8"))


def _int(s):
    return None if s == "" else int(s)


def test_f0_reproduces_every_fixture_run(tiny, monkeypatch, tmp_path):
    """The required sanity check: with f_cell = 0 under both readings, the script reproduces every
    fixture run's recorded stop (reason, epoch, best epoch) and primary checkpoint exactly, and
    reports no change anywhere. No cell is affected, so ``benefit.csv`` is not needed."""
    root, truth = build_root(tmp_path, monkeypatch, PLANS, ZERO)
    out = tmp_path / "out"
    assert run_main(root, out) == 0
    rows = read_runs_csv(out)
    assert len(rows) == 2 * len(truth)
    for r in rows:
        o, primary = truth[r["run_id"]]
        want = (o.stopped_by, o.epochs_trained, o.best_epoch, primary)
        assert (r["rec_stopped_by"], int(r["rec_epochs_trained"]), _int(r["rec_best_epoch"]),
                int(r["rec_primary_epoch"])) == want  # fmt: skip
        assert (r["cf_stopped_by"], int(r["cf_epochs_trained"]), _int(r["cf_best_epoch"]),
                int(r["cf_primary_epoch"])) == want  # fmt: skip
        assert r["changed"] == "False" and float(r["cap_reduced"]) == float(r["cap_s"])
    s = summary_of(out)
    assert s["label"] == "Exploratory (pre-declared 2026-11-30); never a verdict"
    assert s["n_runs"] == s["f0"]["n_reproduced"] == len(truth) == 28
    assert {truth[i][0].stopped_by for i in truth} == {
        "plateau", "compute_cap", "hard_ceiling", "diverged"}  # fmt: skip
    for reading in ("P", "E"):
        rd = s["readings"][reading]
        assert rd["n_changed"] == 0 and rd["affected_cells"] == [] and rd["template"] == "T-E5-1"
        assert {d: v["n_runs"] for d, v in rd["by_domain"].items()} == {
            "ts": 14, "audio": 7, "tab": 7}  # fmt: skip
    assert "results/benefit.csv" not in s["inputs"]


def test_counts_cells_and_the_trainer_agree(tiny, monkeypatch, tmp_path):
    """Non-zero shares. Every counterfactual the script prints is checked against the trainer
    re-run from scratch at cap_S x (1 - f_cell); then the per-domain counts and the per-cell
    reading (kept: Δ beside Δ; proxy: Arm S val top-1; sweep-only) that the template fills."""
    root, _ = build_root(tmp_path, monkeypatch, PLANS, PCT, deltas=DELTAS)
    out = tmp_path / "out"
    assert run_main(root, out) == 0
    rows = read_runs_csv(out)
    by = {(r["reading"], r["run_id"]): r for r in rows}
    for (reading, run_id), r in by.items():
        cell_id = r["cell_id"]
        plan, f = PLANS[cell_id], share(PCT, reading, cell_id)
        assert float(r["f_cell"]) == f and float(r["cap_reduced"]) == plan.cap * (1.0 - f)
        frozen = sweep.read_frozen_config(run_id, root=root, derived=derived_path(run_id, root))
        cfg = trainer_cfg(frozen, cap=plan.cap * (1.0 - f))
        value_at, nan_step = schedule_of(plan, run_id)
        o, primary = train(monkeypatch, cfg, cell_data(cell_id, plan),
                           tmp_path / "rerun" / reading / run_id, gpu=plan.gpu,
                           value_at=value_at, nan_loss_step=nan_step)  # fmt: skip
        assert (r["cf_stopped_by"], int(r["cf_epochs_trained"]), _int(r["cf_best_epoch"]),
                int(r["cf_primary_epoch"])) == (o.stopped_by, o.epochs_trained, o.best_epoch,
                                                primary), (reading, run_id)  # fmt: skip
    s = summary_of(out)
    p, e = s["readings"]["P"], s["readings"]["E"]
    # P: forda s0, s1, s4 (stop only; s2 and s3 diverge first); adult all 5 finals; audio sweeps
    assert {d: v["n_changed"] for d, v in p["by_domain"].items()} == {"ts": 3, "audio": 2, "tab": 5}
    assert p["n_changed"] == 10 and p["n_changed_sweep"] == 2 and p["template"] == "T-E5-2"
    assert p["affected_cells"] == ["adult__b1", "audiomnist__b1", "forda__b1"]
    assert {c: p["cells"][c]["basis"] for c in p["affected_cells"]} == {
        "forda__b1": "kept", "adult__b1": "proxy", "audiomnist__b1": "sweep_only"}  # fmt: skip
    assert p["clauses"] == {"kept": ["forda__b1"], "not_kept": ["adult__b1"],
                            "sweep_only": ["audiomnist__b1"]}  # fmt: skip
    # E: forda s3 now stops at 8 before its NaN step too; adult and audio change all 7 runs
    assert {d: v["n_changed"] for d, v in e["by_domain"].items()} == {"ts": 4, "audio": 7, "tab": 7}
    assert e["n_changed"] == 18
    # kept: the earlier stop keeps the evaluated primary, so Δ is the primary Δ exactly
    kept = p["cells"]["forda__b1"]
    assert kept["delta_primary"] == kept["delta_earlier"] == DELTAS["forda__b1"]
    assert kept["val_primary"] is None and kept["val_earlier"] is None
    # proxy: the mean over the 5 finals of val top-1 (points) at the recorded primary and at the
    # earlier stop's primary, from the logs; no Δ
    proxy = p["cells"]["adult__b1"]
    assert proxy["delta_primary"] == DELTAS["adult__b1"] and proxy["delta_earlier"] is None
    finals = [by[("P", i)] for i in run_ids("adult__b1")[:5]]
    fin = [schedule_of(PLANS["adult__b1"], i)[0] for i in run_ids("adult__b1")[:5]]
    rec = [v(int(r["rec_primary_epoch"])) for v, r in zip(fin, finals, strict=True)]
    cf = [v(int(r["cf_primary_epoch"])) for v, r in zip(fin, finals, strict=True)]
    assert proxy["val_primary"] == pytest.approx(100 * sum(rec) / 5, abs=1e-9)
    assert proxy["val_earlier"] == pytest.approx(100 * sum(cf) / 5, abs=1e-9)
    assert proxy["val_earlier"] < proxy["val_primary"]
    assert sorted(proxy["finals_primary_changed"]) == ["p2-adult-b1-sup-s0", "p2-adult-b1-sup-s4"]
    # sweep-only: the truncation moved, its val count there was never logged; nothing to fill
    only = p["cells"]["audiomnist__b1"]
    assert only["sweep_changed"] is True and only["delta_earlier"] is None
    assert only["val_earlier"] is None
    moved = [by[("P", i)] for i in run_ids("audiomnist__b1")[5:]]
    assert all(r["changed"] == "True" and r["cf_val_known"] == "False" for r in moved)
    assert all(r["val_earlier"] == "" and r["earlier_ckpt_kept"] == "False" for r in moved)
    # the literal reading of the plan's proxy, row e' of train_log.csv, is printed per run
    s0 = by[("P", "p2-adult-b1-sup-s0")]
    assert float(s0["val_at_cf_stop_epoch"]) == rising(int(s0["cf_stop_epoch"]))
    # inputs are pinned by sha256
    assert s["inputs"]["results/benefit.csv"] == sha256_file(root / "results" / "benefit.csv")
    log = f"runs/{run_ids('adult__b1')[0]}/train_log.csv"
    assert s["inputs"]["runs"][log] == sha256_file(root / log)


def test_digest_lists_every_output(tiny, monkeypatch, tmp_path):
    plans = {"adult__b1": PLANS["adult__b1"]}
    root, _ = build_root(tmp_path, monkeypatch, plans, PCT, deltas=DELTAS)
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
                                          PCT, deltas=DELTAS)  # fmt: skip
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
        "results/benefit.csv",  # adult__b1 is affected, so its primary Δ is required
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


def _edit_summary(root, run, /, **fields):
    path = root / "runs" / run / "train_summary.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    atomic_write_json(path, {**doc, **fields})


def _edit_budget(root, cap):
    path = root / "results" / "cell_budgets.csv"
    text = path.read_text(encoding="utf-8").replace(",86.0,", f",{cap!r},", 1)
    path.write_text(text, encoding="utf-8")


@pytest.mark.parametrize(
    "edit, match",
    [
        # a summary the frozen rule does not reproduce from the run's own log
        (lambda r: _edit_summary(r, "p2-adult-b1-sup-s1", epochs_trained=7), "f_cell = 0"),
        (lambda r: _edit_summary(r, "p2-adult-b1-sup-s2", stopped_by="plateau"), "f_cell = 0"),
        (lambda r: _edit_summary(r, "p2-adult-b1-sup-s0", best_epoch=3), "f_cell = 0"),
        (lambda r: _edit_summary(r, "p2-adult-b1-sup-s0", run_id="p2-adult-b1-sup-s4"), "run_id"),
        # the cap a run trained against is not the cell's cap_S
        (lambda r: _edit_budget(r, 86.5), "cap"),
    ],
)
def test_inconsistent_input_is_exit_3(one_cell, tmp_path, capsys, edit, match):
    edit(one_cell)
    out = tmp_path / "out"
    assert run_main(one_cell, out) == 3
    err = capsys.readouterr().err
    assert "inconsistent" in err and match in err and not out.exists()
