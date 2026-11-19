"""Arm S, the matched supervised baseline, through the arm-agnostic loop (plan Task 10).

Spec: 02 §1.5 (Arm S), §1.7 (plateau mirror, compute cap, hard ceiling); digest 02 G10, G14;
plan rulings R3, R11, R12.

Arm S reuses everything the loop owns (data order, LR schedule, GPU-seconds meter, stopping,
logs, checkpoints), so these tests drive it through ``run_training`` exactly as Task 9's tests
drive Arm P. The training tests swap ``train.supervised.load_recipe`` for Task 9's narrow copy of
the real recipe (same family and code paths, d_fam 16, one block), which keeps a 12-epoch run
under a second. The forward-shape test and the two-process resume test use the real recipes.

The stop-rule tests replace the loop's ``GpuSecondsMeter`` with one that charges exactly 10 s per
epoch, so the compute cap fires at a known boundary (02 §1.7: stop at the end of epoch e iff
G_e + (G_e / e) / 2 >= cap_S). No CUDA anywhere: the suite hides the GPU (tests/conftest.py).
"""

import dataclasses
import functools
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from test_train_data import _fake
from test_train_jepa import (  # process_state: autouse, restores flags and global RNGs
    _Crash,
    _tiny_recipe,
    by_epoch,
    ckpt_weights,
    crash_after_step,
    crash_before_primary,
    events,
    one_thread,  # noqa: F401  (a fixture)
    process_state,  # noqa: F401
    tiny_data,
    weights_equal,
)
from test_train_resume import _assert_tree_equal, _checkpoint_seen, _weights, kept_on_failure
from torch import nn

from jepa_mu.models.encoders import build_encoder
from jepa_mu.runner.resolve import ConfigError, DataCfg, dump_yaml, read_run_config, to_dict
from jepa_mu.train import jepa as tj
from jepa_mu.train import loop as tl
from jepa_mu.train import supervised as ts
from jepa_mu.train.checkpoint import Identity, load_checkpoint
from jepa_mu.train.data import SplitTensors
from jepa_mu.train.optim import param_groups
from jepa_mu.train.stopping import PlateauStopper, hard_ceiling_epochs
from jepa_mu.utils.log import CsvLog, JsonlLog
from jepa_mu.utils.seeding import ROOT, Arm, init_seed

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "configs" / "runs"
CPU = torch.device("cpu")
SUP_B1 = "p1-forda-b1-sup-s0-shape"
JEPA_B1 = "p1-forda-b1-jepa-s0"
SPE = 4  # tiny_data: n_train 1,024 -> 4 steps per epoch
ETA_MIN = 1e-5  # the P1 base LR 1e-3 / 100 (prereg §10.7)


# --------------------------------------------------------------------------- fixtures


@pytest.fixture
def tiny(monkeypatch):
    monkeypatch.setattr(ts, "load_recipe", _tiny_recipe)
    monkeypatch.setattr(tj, "load_recipe", _tiny_recipe)


class _TenSecondMeter:
    """A ``GpuSecondsMeter`` stand-in: every epoch costs exactly 10 GPU-seconds (the loop calls
    ``epoch_total`` once per epoch)."""

    def __init__(self, device):
        pass

    def start(self):
        pass

    def stop(self):
        pass

    def epoch_total(self):
        return 10.0


@pytest.fixture
def ten_s_epochs(monkeypatch):
    monkeypatch.setattr(tl, "GpuSecondsMeter", _TenSecondMeter)


class _ThirtySecondMeter(_TenSecondMeter):
    """C §6 item 9's meter: exactly 30 GPU-seconds per epoch."""

    def epoch_total(self):
        return 30.0


@pytest.fixture
def thirty_s_epochs(monkeypatch):
    monkeypatch.setattr(tl, "GpuSecondsMeter", _ThirtySecondMeter)


@functools.cache
def _base(run_id):
    return read_run_config(RUNS / f"{run_id}.yaml")


def sup_cfg(
    run_id=SUP_B1,
    *,
    schedule_epochs=4,
    max_epochs=4,
    plateau_stop=True,
    compute_cap_gpu_s=None,
    force_epochs=(),
    micro_batch=None,
    heartbeat_s=3600.0,
):
    """An Arm S config on the in-memory data: ``schedule_epochs`` plays the slot's P cap."""
    cfg = _base(run_id)
    horizon = dataclasses.replace(
        cfg.horizon,
        schedule_epochs=schedule_epochs,
        max_epochs=max_epochs,
        max_steps=None,
        plateau_stop=plateau_stop,
    )
    return dataclasses.replace(
        cfg,
        horizon=horizon,
        checkpoint=dataclasses.replace(
            cfg.checkpoint, min_interval_s=1e9, force_epochs=tuple(force_epochs)
        ),
        trainer=dataclasses.replace(
            cfg.trainer, micro_batch=micro_batch or cfg.trainer.micro_batch
        ),
        data=DataCfg(num_workers=0, persistent_workers=False, pin_memory=False),
        compute_cap_gpu_s=compute_cap_gpu_s,
        heartbeat_s=heartbeat_s,
    )


def ident(cfg):
    return Identity(
        config_hash="c" * 12,
        manifest_sha256="m" * 64,
        seed_key=(ROOT, cfg.run.cell_int, int(Arm.SUP), cfg.run.seed),
        micro_batch=cfg.trainer.micro_batch,
        val_masks_sha256=None,
    )


def train(cfg, data, run_dir, *, beat=None, hook=None):
    """Build Arm S the way the runner does (fresh iff no checkpoint) and run the loop."""
    arm = ts.SupArm(cfg, data, device=CPU, fresh=not tl.has_checkpoint(run_dir))
    if hook is not None:
        hook(arm)
    out = tl.run_training(
        cfg, run_dir, arm, data, device=CPU, identity=ident(cfg),
        beat=beat or (lambda fields: None),
    )  # fmt: skip
    return out, arm


def scripted(values):
    """A hook that replaces ``validate`` with a fixed sequence of top-1 values (it takes the
    loop's per-batch beat and ignores it)."""
    it = iter(values)
    return lambda arm: setattr(arm, "validate", lambda on_batch: next(it))


RISING = [e / 100 for e in range(1, 100)]  # each epoch beats the last by far more than 0.1 %


def log_rows(run_dir):
    return CsvLog(Path(run_dir) / "train_log.csv", tl.TRAIN_LOG_COLUMNS).rows()


# --------------------------------------------------------------------------- the network


@pytest.mark.parametrize("backbone", ["b1", "b2", "b3"])
def test_sup_forward_shape(backbone):
    """The real recipes: logits (B, C) = head(mean over tokens of the encoder output)."""
    cfg, data = sup_cfg(f"p1-forda-{backbone}-sup-s0-shape"), tiny_data()
    arm = ts.SupArm(cfg, data, device=CPU, fresh=True)
    values = data.train.values[:5]
    with torch.no_grad():
        logits = arm.net(values)
        pooled = arm.encoder(values).mean(1)
    assert logits.shape == (5, cfg.dataset.n_classes) and logits.dtype == torch.float32
    assert isinstance(arm.head, nn.Linear)
    assert (arm.head.in_features, arm.head.out_features) == (pooled.shape[1], 2)
    assert torch.equal(logits, arm.head(pooled))


def test_sup_arm_contract(tiny):
    cfg, data = sup_cfg(), tiny_data()
    arm = ts.SupArm(cfg, data, device=CPU, fresh=True)
    assert (arm.name, arm.metric_mode, arm.val_masks_sha256) == ("sup", "max", None)
    mods = arm.modules()
    assert set(mods) == {"encoder", "head"} and arm.modules() == mods
    assert mods["encoder"] is arm.online_encoder() is arm.net.encoder
    assert mods["head"] is arm.net.head
    # One AdamW over encoder + head, split by module type: the head's weight decays, its bias not.
    decay, no_decay = param_groups(arm.encoder, arm.head)
    groups = arm.optimizer.param_groups
    assert [id(p) for p in groups[0]["params"]] == [id(p) for p in decay]
    assert [id(p) for p in groups[1]["params"]] == [id(p) for p in no_decay]
    assert (groups[0]["weight_decay"], groups[1]["weight_decay"]) == (0.05, 0.0)
    assert any(p is arm.head.weight for p in groups[0]["params"])
    assert any(p is arm.head.bias for p in groups[1]["params"])
    assert arm.extra_state() == {}


def test_sup_init_independent_of_p(tiny):
    data = tiny_data()
    cfg_s, cfg_p = sup_cfg(), _base(JEPA_B1)
    assert (cfg_s.run.cell_int, cfg_s.run.seed) == (cfg_p.run.cell_int, cfg_p.run.seed)
    s = ts.SupArm(cfg_s, data, device=CPU, fresh=True)
    p = tj.JepaArm(cfg_p, data, device=CPU, fresh=True)
    s_sd, p_sd = s.encoder.state_dict(), p.encoder.state_dict()
    assert s_sd.keys() == p_sd.keys()
    linears = [n for n, m in s.encoder.named_modules() if isinstance(m, nn.Linear)]
    assert linears
    for name in linears:  # every randomly initialized weight differs from Arm P's
        assert not torch.equal(s_sd[f"{name}.weight"], p_sd[f"{name}.weight"]), name
    # Arm S's own init stream: encoder, then a torch-default head, on the CPU.
    torch.manual_seed(init_seed(cfg_s.run.cell_int, Arm.SUP, cfg_s.run.seed))
    enc = build_encoder(_tiny_recipe("b1"), data.spec)
    head = nn.Linear(16, data.n_classes)
    want = {"encoder": enc.state_dict(), "head": head.state_dict()}
    assert weights_equal(want, {n: m.state_dict() for n, m in s.modules().items()})


@pytest.mark.parametrize(
    "change, match",
    [
        (lambda c: _base(JEPA_B1), "Arm S"),
        (lambda c: dataclasses.replace(c, arm=dataclasses.replace(c.arm, mediators=True)),
         "mediator"),
        (lambda c: dataclasses.replace(c, compute_cap_gpu_s=100.0), "hard ceiling"),
        (lambda c: dataclasses.replace(
            c, compute_cap_gpu_s=0.0, horizon=dataclasses.replace(c.horizon, max_epochs=12)),
         "compute_cap_gpu_s"),
        (lambda c: dataclasses.replace(
            c, dataset=dataclasses.replace(c.dataset, n_classes=3)), "classes"),
        (lambda c: dataclasses.replace(
            c, run=dataclasses.replace(c.run, pred_init_gain=10.0)), "pred_init_gain"),
        (lambda c: dataclasses.replace(
            c, run=dataclasses.replace(c.run, pool_slug="elecdev")), "is not the config's"),
    ],
)  # fmt: skip
def test_sup_refuses_bad_configs(tiny, change, match):
    with pytest.raises(ValueError, match=match):
        ts.SupArm(change(sup_cfg()), tiny_data(), device=CPU, fresh=True)


# --------------------------------------------------------------------------- one step


@pytest.mark.usefixtures("one_thread")
@pytest.mark.parametrize("micro_batch", [128, 64])
def test_sup_step_cross_entropy_and_microbatch(tiny, micro_batch):
    """Plain fp32 CE; micro-batches weighted by their share give the full-batch gradient.

    Equal in exact arithmetic; in fp32 the sums run in another order. Measured on this machine
    (tiny b1, forda): a relative gap of 1.5e-6 single-threaded, 1.6e-7 at 14 threads. The bound
    1e-5 sits above that noise and far below any real error: a missing share weight is a
    factor 2-4 (gap >= 1), label smoothing 0.1 a gap of order 0.1."""
    data = tiny_data()
    values, y = data.train.values[:256], data.train.y[:256]
    grads, losses = {}, {}
    for mb in (256, micro_batch):
        arm = ts.SupArm(sup_cfg(micro_batch=mb), data, device=CPU, fresh=True)
        with torch.no_grad():
            want = float(F.cross_entropy(arm.net(values).float(), y))
        params = list(arm.net.parameters())

        def record(*a, _params=params, _mb=mb, **k):  # the step sees the clipped gradient
            grads[_mb] = [p.grad.detach().clone() for p in _params]

        arm.optimizer.step = record
        out = arm.train_step(values, y, 0)
        losses[mb] = out.loss
        assert out.loss == pytest.approx(want, rel=1e-6) and out.n_samples == 256
        clipped = float(torch.cat([g.flatten() for g in grads[mb]]).norm())
        assert clipped == pytest.approx(min(out.grad_norm, 1.0), rel=1e-5)
        assert all(p.grad is None for p in params)  # zeroed after the step
    ref = torch.cat([g.flatten() for g in grads[256]])
    got = torch.cat([g.flatten() for g in grads[micro_batch]])
    assert float((got - ref).norm()) <= 1e-5 * float(ref.norm())
    assert losses[micro_batch] == pytest.approx(losses[256], rel=1e-6)


def test_sup_clip_is_global_over_encoder_and_head(tiny):
    """``trainer.grad_clip`` bounds the global norm over encoder + head: every gradient,
    the head's included, is scaled by clip / norm (a tiny clip, so it surely binds)."""
    data = tiny_data()
    values, y = data.train.values[:256], data.train.y[:256]
    grads, norms = {}, {}
    for clip in (1e9, 1e-3):
        cfg = sup_cfg()
        cfg = dataclasses.replace(cfg, trainer=dataclasses.replace(cfg.trainer, grad_clip=clip))
        arm = ts.SupArm(cfg, data, device=CPU, fresh=True)
        params = list(arm.net.parameters())
        assert {id(p) for p in params} == {
            id(p) for m in (arm.encoder, arm.head) for p in m.parameters()
        }

        def record(*a, _params=params, _clip=clip, **k):
            grads[_clip] = [p.grad.detach().clone() for p in _params]

        arm.optimizer.step = record
        norms[clip] = arm.train_step(values, y, 0).grad_norm  # the pre-clip norm
    assert norms[1e-3] == pytest.approx(norms[1e9], rel=1e-6) and norms[1e9] > 1e-3
    scale = 1e-3 / norms[1e9]
    for raw, clipped in zip(grads[1e9], grads[1e-3], strict=True):
        assert torch.allclose(clipped, raw * scale, rtol=1e-4, atol=1e-12)
    total = float(torch.cat([g.flatten() for g in grads[1e-3]]).norm())
    assert total == pytest.approx(1e-3, rel=1e-4)


def test_sup_nan_loss_diverges(tiny, tmp_path):
    calls = []

    def hook(arm):
        def poison(module, args, out):
            if module.training:
                calls.append(None)
                return out * float("nan") if len(calls) == 3 else out  # step k = 2
            return out

        arm.head.register_forward_hook(poison)

    out, _ = train(sup_cfg(), tiny_data(), tmp_path, hook=hook)
    assert (out.stopped_by, out.steps, out.best_epoch) == ("diverged", 2, None)
    (bad,) = events(tmp_path, "nonfinite")
    assert (bad["what"], bad["step"]) == ("train_loss", 2)
    init = torch.load(tmp_path / "init.pt", weights_only=True)
    assert weights_equal(init, torch.load(tmp_path / "primary.pt", weights_only=True))


def test_sup_nan_grad_diverges_before_step(tiny, tmp_path):
    steps = []

    def hook(arm):
        arm.head.weight.register_hook(lambda g: torch.full_like(g, float("nan")))
        real = arm.optimizer.step
        arm.optimizer.step = lambda *a, **k: steps.append(None) or real(*a, **k)

    out, arm = train(sup_cfg(), tiny_data(), tmp_path, hook=hook)
    assert (out.stopped_by, out.steps) == ("diverged", 0) and steps == []
    (bad,) = events(tmp_path, "nonfinite")
    assert bad["what"] == "grad_norm"
    assert all(torch.isfinite(p).all() for p in arm.net.parameters())


# --------------------------------------------------------------------------- validation


def test_val_top1_exact_count(tiny):
    cfg, data = sup_cfg(), tiny_data(n_val=300)  # 2 validation batches: 256 + 44
    arm = ts.SupArm(cfg, data, device=CPU, fresh=True)
    net, val = arm.net, data.val
    net.eval()
    with torch.no_grad():
        correct = int((net(val.values).argmax(1) == val.y).sum())
    net.train()
    got = ts.val_top1(net, val, device=CPU)
    assert got == correct / 300 and 0 < correct < 300
    assert ts.val_top1(net, val, device=CPU, batch=7) == got  # batching never changes it
    assert all(m.training for m in net.modules())  # train mode restored
    net.eval()
    ts.val_top1(net, val, device=CPU)
    assert not any(m.training for m in net.modules())  # and eval mode too
    net.train()
    beats = []
    assert arm.validate(lambda: beats.append(None)) == got  # the full val split
    assert len(beats) == 2  # one beat per validation batch (06 §1.6, K17)
    assert ts.val_top1(net, val, device=CPU, batch=7, on_batch=lambda: beats.append(None)) == got
    assert len(beats) == 2 + math.ceil(300 / 7)


def test_val_top1_counts_ties_and_labels(tiny):
    """A fixed net: top-1 is argmax == label, counted as an integer over the whole split."""
    cfg, data = sup_cfg(), tiny_data()
    arm = ts.SupArm(cfg, data, device=CPU, fresh=True)
    values = data.val.values[:10]
    with torch.no_grad():
        pred = arm.net(values).argmax(1)
    y = pred.clone()
    y[:3] = 1 - y[:3]  # 3 of 10 wrong
    assert ts.val_top1(arm.net, SplitTensors(values, y), device=CPU, batch=4) == 7 / 10


def test_val_top1_nan_logits_are_nan(tiny):
    """``argmax`` returns a NaN's index, so NaN logits must not become a finite top-1."""
    cfg, data = sup_cfg(), tiny_data(n_val=300)  # 2 validation batches: 256 + 44
    arm = ts.SupArm(cfg, data, device=CPU, fresh=True)
    assert math.isfinite(ts.val_top1(arm.net, data.val, device=CPU))
    calls, beats = [], []

    def second_batch_nan(module, args, out):
        calls.append(None)
        return out * float("nan") if len(calls) == 2 else out

    handle = arm.head.register_forward_hook(second_batch_nan)
    got = ts.val_top1(arm.net, data.val, device=CPU, on_batch=lambda: beats.append(None))
    assert math.isnan(got) and len(beats) == 2  # one bad batch suffices; still a beat per batch
    handle.remove()
    with torch.no_grad():
        arm.head.bias.fill_(float("nan"))
    assert math.isnan(arm.validate(lambda: None))


def test_sup_nan_validation_diverges(tiny, tmp_path):
    """Through the loop: a NaN top-1 at epoch 2 stops the run as ``diverged`` (02:652-656),
    and the primary weights are epoch 1's, the best finite validation."""
    evals = []

    def hook(arm):
        def poison(module, args, out):
            if module.training:
                return out
            evals.append(None)  # one validation batch per epoch (n_val 64)
            return out * float("nan") if len(evals) == 2 else out

        arm.head.register_forward_hook(poison)

    out, _ = train(sup_cfg(max_epochs=4), tiny_data(), tmp_path, hook=hook)
    assert (out.stopped_by, out.epochs_trained, out.best_epoch) == ("diverged", 2, 1)
    (bad,) = events(tmp_path, "nonfinite")
    assert (bad["what"], bad["epoch"]) == ("val_metric", 2)
    (stop,) = events(tmp_path, "stop")
    assert (stop["stopped_by"], stop["primary"]) == ("diverged", "best")
    best = torch.load(tmp_path / "ckpt" / "best.pt", weights_only=True)
    assert weights_equal(best, torch.load(tmp_path / "primary.pt", weights_only=True))


def test_sup_autocast_reaches_train_and_validation(tiny):
    """The CUDA path's bf16 autocast (G10: validation as training), through its CPU twin."""
    cfg, data = sup_cfg(), tiny_data()
    arm = ts.SupArm(cfg, data, device=CPU, fresh=True)
    assert arm.autocast_dtype is None  # off on the CPU, like Arm P
    arm.autocast_dtype = torch.bfloat16
    seen = []
    arm.encoder.embed.proj.register_forward_hook(
        lambda m, a, out: seen.append((m.training, torch.is_autocast_enabled("cpu"), out.dtype))
    )
    out = arm.train_step(data.train.values[:256], data.train.y[:256], 0)
    top1 = arm.validate(lambda: None)
    assert math.isfinite(out.loss) and 0.0 <= top1 <= 1.0
    assert {s[0] for s in seen} == {True, False}  # both the step and the validation ran
    assert all(enabled and dtype == torch.bfloat16 for _, enabled, dtype in seen)


# --------------------------------------------------------------------------- stopping


def test_sup_plateau_max(tiny, tmp_path):
    """Max mode on val top-1 (02 §1.7). Schedule 2 at spe 4: patience 8, W = 12 steps ->
    W_ep 3, floor 11. Top-1 rises to epoch 5, then creeps by less than 0.1 % (no reset), so the
    plateau fires at 5 + 8 = 13. A min-mode stopper would see its best at epoch 1 and stop at
    the floor, 11."""
    vals = [0.10, 0.20, 0.30, 0.40, 0.50] + [0.5004] * 20
    cfg = sup_cfg(schedule_epochs=2, max_epochs=20)
    out, _ = train(cfg, tiny_data(), tmp_path, hook=scripted(vals))
    assert (out.stopped_by, out.epochs_trained, out.best_epoch) == ("plateau", 13, 5)
    rows = log_rows(tmp_path)
    assert [r["improved"] for r in rows] == ["True"] * 5 + ["False"] * 8
    assert ts.sup_summary_fields(out, cfg) == {
        "plateau_epoch": 13, "share_of_ceiling": 13 / 20, "cap_residual_s": None,
    }  # fmt: skip
    best = torch.load(tmp_path / "ckpt" / "best.pt", weights_only=True)
    assert weights_equal(best, torch.load(tmp_path / "primary.pt", weights_only=True))


def test_sup_compute_cap(tiny, ten_s_epochs, tmp_path):
    """10 GPU-s per epoch, cap 95. Epoch 8: 80 + 10/2 = 85 < 95; epoch 9: 90 + 5 = 95 >= 95, so
    S stops after epoch 9, the boundary nearest the cap (the plateau floor is 11)."""
    cfg = sup_cfg(schedule_epochs=4, max_epochs=12, compute_cap_gpu_s=95.0)
    out, _ = train(cfg, tiny_data(), tmp_path)
    assert (out.stopped_by, out.epochs_trained, out.gpu_s) == ("compute_cap", 9, 90.0)
    assert [float(r["gpu_s_cum"]) for r in log_rows(tmp_path)] == [10.0 * e for e in range(1, 10)]
    (stop,) = events(tmp_path, "stop")
    assert (stop["stopped_by"], stop["epoch"], stop["gpu_s"]) == ("compute_cap", 9, 90.0)
    assert ts.sup_summary_fields(out, cfg) == {
        "plateau_epoch": None, "share_of_ceiling": 0.75, "cap_residual_s": 90.0 - 95.0,
    }  # fmt: skip


def test_sup_compute_cap_survives_resume(tiny, ten_s_epochs, monkeypatch, tmp_path):
    """The GPU-s counter is restored, not restarted, so a resumed run stops at the same
    boundary, bitwise equal to an uninterrupted one; a crash after the stopping checkpoint
    replays the stop and recomputes ``compute_cap`` from the restored counter."""
    cfg = sup_cfg(schedule_epochs=4, max_epochs=12, compute_cap_gpu_s=95.0, force_epochs=(5,),
                  heartbeat_s=0.0)  # fmt: skip
    data = tiny_data()
    ref, _ = train(cfg, data, tmp_path / "ref")
    with pytest.raises(_Crash):  # dies in epoch 7; the last checkpoint is epoch 5's
        train(cfg, data, tmp_path / "res", beat=crash_after_step(6 * SPE + 1))
    real = tl.write_weights

    def crash_on_primary(path, *a, **k):
        if Path(path).name == "primary.pt":
            raise _Crash("simulated crash before primary.pt")
        return real(path, *a, **k)

    monkeypatch.setattr(tl, "write_weights", crash_on_primary)
    with pytest.raises(_Crash):  # resumes at epoch 5, stops at 9, dies before primary.pt
        train(cfg, data, tmp_path / "res")
    monkeypatch.setattr(tl, "write_weights", real)
    out, _ = train(cfg, data, tmp_path / "res")
    assert out.resumed and (out.stopped_by, out.epochs_trained, out.gpu_s) == (
        "compute_cap", 9, 90.0,
    )  # fmt: skip
    assert (ref.stopped_by, ref.epochs_trained, ref.gpu_s) == ("compute_cap", 9, 90.0)
    resumes = events(tmp_path / "res", "resume")
    assert [(r["epoch"], r["gpu_s"]) for r in resumes] == [(5, 50.0), (9, 90.0)]
    (stop,) = events(tmp_path / "res", "stop")
    assert stop["replayed"] is True and stop["stopped_by"] == "compute_cap"
    for name in ("init.pt", "primary.pt", "ckpt/best.pt"):
        a = torch.load(tmp_path / "ref" / name, weights_only=True)
        assert weights_equal(a, torch.load(tmp_path / "res" / name, weights_only=True)), name
    keep = [c for c in tl.TRAIN_LOG_COLUMNS if c not in tl.TIMING_COLUMNS or c == "gpu_s_cum"]
    table = [[r[c] for c in keep] for r in log_rows(tmp_path / "ref")]
    assert table == [[r[c] for c in keep] for r in log_rows(tmp_path / "res")]


@pytest.mark.parametrize(
    "vals, cap, want",
    [
        # flat top-1: the plateau fires at the floor, 11; so does the cap (110 + 5 >= 115)
        ([0.5] * 20, 115.0, ("plateau", 11)),
        # rising top-1: no plateau; at 12 both the cap (120 + 5 >= 120) and the ceiling hold
        (RISING, 120.0, ("compute_cap", 12)),
    ],
)
def test_sup_stop_priority(tiny, ten_s_epochs, tmp_path, vals, cap, want):
    """R11 / G14: at one boundary, plateau > compute_cap > hard_ceiling."""
    cfg = sup_cfg(schedule_epochs=4, max_epochs=12, compute_cap_gpu_s=cap)
    out, _ = train(cfg, tiny_data(), tmp_path, hook=scripted(vals))
    assert (out.stopped_by, out.epochs_trained) == want


def test_sup_hard_ceiling(tiny, monkeypatch, tmp_path):
    """No plateau (top-1 keeps rising) and a compute cap that never binds: S stops at the hard
    ceiling, 3 x the P cap (schedule 4 -> 12 epochs). The cosine is the P cap's: past
    S = 4 x spe = 16 steps every step runs at eta_min."""
    lrs = []
    real = tl.set_lr
    monkeypatch.setattr(tl, "set_lr", lambda opt, lr: lrs.append(lr) or real(opt, lr))
    cfg = sup_cfg(schedule_epochs=4, max_epochs=hard_ceiling_epochs(4), compute_cap_gpu_s=1e12)
    assert cfg.horizon.max_epochs == 12
    out, _ = train(cfg, tiny_data(), tmp_path, hook=scripted(RISING))
    assert (out.stopped_by, out.epochs_trained, out.steps) == ("hard_ceiling", 12, 12 * SPE)
    assert len(lrs) == 12 * SPE
    assert all(lr > ETA_MIN for lr in lrs[: 4 * SPE])
    assert lrs[4 * SPE :] == [ETA_MIN] * (8 * SPE)
    assert ts.sup_summary_fields(out, cfg) == {
        "plateau_epoch": None, "share_of_ceiling": 1.0, "cap_residual_s": out.gpu_s - 1e12,
    }  # fmt: skip


def test_sup_pilot_ceiling_is_the_p_cap(tiny, tmp_path):
    """A P1 S pilot has no compute cap; its ceiling = cosine length = the slot's P cap (R12)."""
    cfg = sup_cfg(schedule_epochs=4, max_epochs=4, compute_cap_gpu_s=None)
    out, _ = train(cfg, tiny_data(), tmp_path, hook=scripted(RISING))
    assert (out.stopped_by, out.epochs_trained) == ("hard_ceiling", 4)
    assert ts.sup_summary_fields(out, cfg) == {
        "plateau_epoch": None, "share_of_ceiling": 1.0, "cap_residual_s": None,
    }  # fmt: skip


def test_sup_summary_fields_refuses_arm_p():
    out = tl.RunOutcome("epoch_cap", 3, 12, 2, 1.0, None, None, False)
    with pytest.raises(ValueError, match="Arm S"):
        ts.sup_summary_fields(out, _base(JEPA_B1))


# --------------------------------------------------------------------------- grid horizons


def test_lr_none_refused(tiny):
    """C G-11: an S final's frozen layer carries ``lr: null`` until the derived layer merges."""
    cfg = dataclasses.replace(sup_cfg(), lr=None)
    with pytest.raises(ConfigError, match="lr is null: the derived layer was not merged"):
        ts.SupArm(cfg, tiny_data(), device=CPU, fresh=True)


def test_s_stopper_strictness(tiny, tmp_path):
    """C §6 item 6: the strict 0.1 % rule in max mode (p 8, W_ep 3). 0.5 at epoch 1 improves,
    0.5005 does not (0.5 x 1.001 is not exceeded), 0.5006 does, so best_epoch is 3. The loop
    builds that stopper for Arm S at schedule 2 (spe 4: W = 12 steps -> W_ep 3, patience 8) and
    logs the same three decisions."""
    s = PlateauStopper(mode="max", patience=8, warmup_epochs=3)
    assert [s.update(e, v) for e, v in enumerate((0.5, 0.5005, 0.5006), 1)] == [True, False, True]
    assert s.best_epoch == 3
    cfg = sup_cfg(schedule_epochs=2, max_epochs=3)
    out, _ = train(cfg, tiny_data(), tmp_path, hook=scripted([0.5, 0.5005, 0.5006]))
    assert [(r["improved"], r["best_epoch"]) for r in log_rows(tmp_path)] == [
        ("True", "1"), ("False", "1"), ("True", "3"),
    ]  # fmt: skip
    assert out.best_epoch == 3
    stopper = torch.load(tmp_path / "ckpt" / "last.pt", weights_only=False)["stopper"]
    assert (stopper["mode"], stopper["patience"], stopper["warmup_epochs"]) == ("max", 8, 3)


def sweep_cfg(**kw):
    """An Arm S sweep point (C G-8): plateau off, read at its truncation."""
    cfg = sup_cfg(plateau_stop=False, **kw)
    return dataclasses.replace(cfg, run=dataclasses.replace(cfg.run, kind="sweep"))


def test_s_sweep_truncation(tiny, thirty_s_epochs, tmp_path):
    """C §6 item 9 (G-8, plan R3) at 30.0 GPU-s per epoch. An S sweep point carries the finals'
    cap_S and stops at the first boundary with cum >= cap_S / 4 (``s_sweep_truncated``), as
    ``compute_cap``, validating only there: cap 1000 -> epoch 9 (270; 240 < 250), cap 960 ->
    epoch 8 (240: the equality counts). The ceiling 3 x the P cap still binds. The final at cap
    1000 stops at the boundary nearest the cap, epoch 33 (990), so cap_residual_s is -10.0."""
    data = tiny_data()
    for cap, epochs in ((1000.0, 9), (960.0, 8)):
        cfg, run, calls = sweep_cfg(max_epochs=12, compute_cap_gpu_s=cap), tmp_path / f"{cap}", []
        out, _ = train(cfg, data, run, hook=by_epoch(lambda e: 0.5, calls))
        assert (out.stopped_by, out.epochs_trained) == ("compute_cap", epochs)
        assert out.gpu_s == 30.0 * epochs and calls == [epochs] and out.best_epoch is None
        assert [r["val_metric"] for r in log_rows(run)] == [""] * (epochs - 1) + [repr(0.5)]
        primary = torch.load(run / "primary.pt", weights_only=True)
        assert weights_equal(primary, ckpt_weights(run / "ckpt" / "last.pt"))  # the truncation's
        assert ts.sup_summary_fields(out, cfg)["cap_residual_s"] == 30.0 * epochs - cap
    calls = []  # a cap that never truncates: the hard ceiling, 3 x schedule 2
    cfg = sweep_cfg(schedule_epochs=2, max_epochs=6, compute_cap_gpu_s=1e6)
    out, _ = train(cfg, data, tmp_path / "ceiling", hook=by_epoch(lambda e: 0.5, calls))
    assert (out.stopped_by, out.epochs_trained, calls) == ("hard_ceiling", 6, [6])
    # The final keeps the nearest-boundary rule: 990 + 15 >= 1000 > 960 + 15.
    cfg = sup_cfg(schedule_epochs=12, max_epochs=36, compute_cap_gpu_s=1000.0)
    out, _ = train(cfg, data, tmp_path / "final", hook=scripted(RISING))
    assert (out.stopped_by, out.epochs_trained, out.gpu_s) == ("compute_cap", 33, 990.0)
    assert ts.sup_summary_fields(out, cfg)["cap_residual_s"] == -10.0


def test_sweep_resume_equivalence(tiny, thirty_s_epochs, monkeypatch, tmp_path):
    """R-T12a (C G-8, plan R3): an S sweep resumes like an uninterrupted one at 30 GPU-s per
    epoch and cap_S 1000, truncating at epoch 9 (270 >= 250). The first attempt dies in epoch 7
    (the last checkpoint is the forced one at 5, 150 GPU-s), the second after its stopping
    checkpoint at 9 but before primary.pt, and the third replays the stop only. It recomputes
    ``compute_cap`` with ``s_sweep_truncated`` from the restored GPU-s; the finals' rule
    (``compute_cap_stop``: 270 + 15 < 1000) holds nowhere there. Only epoch 9 validates, once
    over all attempts; rows 1-8 keep their empty val_metric. primary.pt (the truncation's
    weights) and the log, GPU-s columns included, match; Arm S writes no mediators."""
    cfg = sweep_cfg(max_epochs=12, compute_cap_gpu_s=1000.0, force_epochs=(5,), heartbeat_s=0.0)
    data, ref_dir, res_dir = tiny_data(), tmp_path / "ref", tmp_path / "res"

    def attempt(run_dir, calls, **kw):
        return train(cfg, data, run_dir, hook=by_epoch(lambda e: e / 100, calls), **kw)[0]

    ref_calls, calls = [], ([], [], [])
    ref = attempt(ref_dir, ref_calls)
    with pytest.raises(_Crash):
        attempt(res_dir, calls[0], beat=crash_after_step(6 * SPE + 1))
    with crash_before_primary(monkeypatch):
        attempt(res_dir, calls[1])
    res = attempt(res_dir, calls[2])
    assert ref_calls == [9] and calls == ([], [9], [])
    for o in (ref, res):
        assert (o.stopped_by, o.epochs_trained, o.gpu_s, o.best_epoch) == (
            "compute_cap", 9, 270.0, None,
        )  # fmt: skip
        assert (o.primary_stopped_by, o.primary_gpu_s, o.plateau_epoch) == ("compute_cap", 270.0,
                                                                            None)  # fmt: skip
        assert ts.sup_summary_fields(o, cfg)["cap_residual_s"] == -730.0
    assert res.resumed and not ref.resumed
    assert [(r["epoch"], r["gpu_s"]) for r in events(res_dir, "resume")] == [(5, 150.0), (9, 270.0)]
    (stop,) = events(res_dir, "stop")
    assert (stop["stopped_by"], stop["replayed"], stop["primary"]) == ("compute_cap", True, "final")
    cks = [(c["epoch"], c["reasons"]) for c in events(res_dir, "checkpoint")]
    assert cks == [(5, ["force"]), (9, ["stop"])]
    keep = [c for c in tl.TRAIN_LOG_COLUMNS if c not in tl.TIMING_COLUMNS or c.startswith("gpu_s")]
    table = [[r[c] for c in keep] for r in log_rows(ref_dir)]
    assert table == [[r[c] for c in keep] for r in log_rows(res_dir)]
    assert [r["val_metric"] for r in log_rows(res_dir)] == [""] * 8 + [repr(0.09)]
    assert [float(r["gpu_s_cum"]) for r in log_rows(res_dir)] == [30.0 * e for e in range(1, 10)]
    for name in ("init.pt", "primary.pt"):
        a = torch.load(ref_dir / name, weights_only=True)
        assert weights_equal(a, torch.load(res_dir / name, weights_only=True)), name
    primary = torch.load(res_dir / "primary.pt", weights_only=True)
    assert weights_equal(primary, ckpt_weights(res_dir / "ckpt" / "last.pt"))
    assert not any((d / "ckpt" / "best.pt").exists() for d in (ref_dir, res_dir))
    assert not any((d / "mediators.jsonl").exists() for d in (ref_dir, res_dir))


def test_sup_plateau_epoch_matches_outcome(tiny, tmp_path):
    """R8: one meaning of ``plateau_epoch``. ``sup_summary_fields`` (merged into
    train_summary.json after the outcome) and ``RunOutcome.plateau_epoch`` agree: the epoch at
    whose end the plateau rule fired, else None. Arm S has no continuation, so its primary is
    its stop."""
    data = tiny_data()
    creep = [0.10, 0.20, 0.30, 0.40, 0.50] + [0.5004] * 20  # test_sup_plateau_max: fires at 13
    cases = (
        (sup_cfg(schedule_epochs=2, max_epochs=20), creep, "plateau", 13),
        (sup_cfg(schedule_epochs=2, max_epochs=2), RISING, "hard_ceiling", None),
    )
    for i, (cfg, vals, stop, plateau) in enumerate(cases):
        out, _ = train(cfg, data, tmp_path / str(i), hook=scripted(vals))
        assert (out.stopped_by, out.plateau_epoch) == (stop, plateau)
        assert ts.sup_summary_fields(out, cfg)["plateau_epoch"] == out.plateau_epoch
        assert (out.primary_stopped_by, out.primary_gpu_s, out.hfix_path) == (stop, out.gpu_s, None)


# --------------------------------------------------------------------------- run files


def test_sup_no_mediators(tiny, tmp_path):
    cfg, data = sup_cfg(schedule_epochs=4, max_epochs=2, force_epochs=(1,)), tiny_data()
    out, fresh_arm = train(cfg, data, tmp_path)
    assert (out.stopped_by, out.epochs_trained) == ("hard_ceiling", 2)
    assert not (tmp_path / "mediators.jsonl").exists()
    assert not (tmp_path / "step0_mu.json").exists()
    for name in ("init.pt", "primary.pt", "ckpt/best.pt"):
        assert set(torch.load(tmp_path / name, weights_only=True)) == {"encoder", "head"}, name
    ckpt = load_checkpoint(tmp_path, ident(cfg))
    assert set(ckpt["weights"]) == {"encoder", "head"}
    assert ckpt["flags"] == {"pred_init_gain_applied": False, "step0_mu_sha256": None}
    assert ckpt["rng"]["arm"] == {} and set(ckpt["rng"]["gens"]) == {"data"}
    assert ckpt["snapshot_cursor"] is None and ckpt["sv_c0"] is None
    (stop,) = events(tmp_path, "stop")
    assert stop["final_snapshot_s"] == 0.0 and stop["primary_snapshot_s"] == 0.0
    assert all(0.0 <= float(r["val_metric"]) <= 1.0 for r in log_rows(tmp_path))
    # The ArmSpec freshness contract, kept although Arm S's build does not depend on it.
    assert not tl.has_checkpoint(tmp_path / "other")
    with pytest.raises(RuntimeError, match="fresh"):
        ts.SupArm(cfg, data, device=CPU, fresh=False).fresh_start(tmp_path / "other")
    with pytest.raises(RuntimeError, match="fresh"):
        fresh_arm.load_extra_state({})


# --------------------------------------------------------------------------- two processes


THREADS = "4"
TIMEOUT_S = 900
EPOCHS = 4


def _slow_config(tmp: Path, workers: int) -> Path:
    d = to_dict(read_run_config(RUNS / f"{SUP_B1}.yaml"))
    d["horizon"].update(max_epochs=EPOCHS, max_steps=None, schedule_epochs=30, plateau_stop=True)
    d["checkpoint"].update(min_interval_s=1.0e9, force_epochs=[2])
    d["data"].update(num_workers=workers, persistent_workers=workers > 0, pin_memory=False)
    path = tmp / f"{SUP_B1}.yaml"
    path.write_text(dump_yaml(d), encoding="utf-8")
    return path


def _launch(config: Path, run_dir: Path, data_root: Path, log: Path) -> subprocess.Popen:
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",  # hide the GPU before the child imports torch
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "OMP_NUM_THREADS": THREADS,
        "MKL_NUM_THREADS": THREADS,
    }
    cmd = [
        sys.executable, "-I", "-m", "jepa_mu.train.supervised", "--config", str(config),
        "--run-dir", str(run_dir), "--data-root", str(data_root), "--device", "cpu",
    ]  # fmt: skip
    return subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log.open("wb"), stderr=subprocess.STDOUT)


@pytest.mark.slow
def test_sup_resume_equivalence(tmp_path):
    """Task 9's two-process test for Arm S on the real b1 recipe (fake forda, spe 4, 4 epochs,
    a forced checkpoint at epoch 2, 2 persistent loader workers): SIGKILL right after the
    epoch-2 checkpoint, resume in a new ``python -I`` process, end bitwise equal."""
    t0 = time.monotonic()
    data_root = tmp_path / "data"
    _fake(data_root, "forda", (1, 500), np.float32, 2, sizes={"train": 1024, "val": 64, "test": 20})
    cfg = _slow_config(tmp_path, workers=2)
    ref, res = tmp_path / "ref", tmp_path / "res"
    p_ref = _launch(cfg, ref, data_root, tmp_path / "ref.log")
    p_kill = _launch(cfg, res, data_root, tmp_path / "kill.log")
    p_resume = None
    try:
        while True:
            if p_resume is None and p_kill.poll() is None and _checkpoint_seen(res, 2):
                p_kill.send_signal(signal.SIGKILL)
                p_kill.wait()
            if p_resume is None and p_kill.poll() is not None:
                p_resume = _launch(cfg, res, data_root, tmp_path / "resume.log")
            procs = (p_ref, p_kill, p_resume)
            if all(p is not None and p.poll() is not None for p in procs):
                break
            assert time.monotonic() - t0 < TIMEOUT_S, "resume test timed out"
            time.sleep(0.02)
    finally:
        for p in (p_ref, p_kill, p_resume):
            if p is not None and p.poll() is None:
                p.kill()
                p.wait()
    logs = {p.name: p.read_text(errors="replace")[-3000:] for p in tmp_path.glob("*.log")}
    assert p_ref.returncode == 0 and p_resume.returncode == 0, logs
    assert p_kill.returncode == -signal.SIGKILL, "the kill came too late"

    resumes = [e for e in JsonlLog(res / "events.jsonl").rows() if e["kind"] == "resume"]
    stops = [e for e in JsonlLog(res / "events.jsonl").rows() if e["kind"] == "stop"]
    assert len(stops) == 1 and len(resumes) == 1
    assert (resumes[0]["loaded_from"], resumes[0]["epoch"], resumes[0]["step"]) == (
        "last", 2, 8,
    )  # fmt: skip
    with kept_on_failure(tmp_path):  # review M6: a failure names the run dirs
        for name in ("init.pt", "primary.pt", "ckpt/best.pt"):
            _assert_tree_equal(_weights(ref / name), _weights(res / name), name)
        # last.pt is the stopping checkpoint (epoch 4); prev.pt the forced one (epoch 2), which the
        # resumed run's own last.pt rotated over (the killed process wrote it).
        # prev.pt first (review M6): a divergence there was already in the killed process.
        for ckpt in ("prev.pt", "last.pt"):
            a = torch.load(ref / "ckpt" / ckpt, map_location="cpu", weights_only=False)
            b = torch.load(res / "ckpt" / ckpt, map_location="cpu", weights_only=False)
            keys = ("weights", "best_weights", "optimizer", "counters", "stopper", "flags", "rng")
            for key in keys:  # rng: torch CPU, numpy legacy, python, the data generator, the arm's
                _assert_tree_equal(a[key], b[key], f"{ckpt}[{key}]")
            assert a["snapshot_cursor"] == b["snapshot_cursor"] is None
            assert a["sv_c0"] == b["sv_c0"] is None
            assert a["primary"] == b["primary"]
            assert set(a["weights"]) == {"encoder", "head"} and a["rng"]["arm"] == {}
            assert set(a["rng"]) >= {"torch_cpu", "numpy_legacy", "python", "gens", "arm"}
            assert set(a["rng"]["gens"]) == {"data"}
        assert [torch.load(d / "ckpt" / c, weights_only=False)["counters"]["epoch"]
                for d in (ref, res) for c in ("last.pt", "prev.pt")] == [4, 2, 4, 2]  # fmt: skip

        keep = [c for c in tl.TRAIN_LOG_COLUMNS if c not in tl.TIMING_COLUMNS]
        rows_ref, rows_res = log_rows(ref), log_rows(res)
        assert [r["epoch"] for r in rows_res] == [str(e) for e in range(1, EPOCHS + 1)]
        assert [[r[c] for c in keep] for r in rows_ref] == [[r[c] for c in keep] for r in rows_res]
        gpu = [float(r["gpu_s_cum"]) for r in rows_res]
        assert gpu == sorted(gpu) and resumes[0]["gpu_s"] <= gpu[2], "GPU-s went backwards"
        for d in (ref, res):
            assert not (d / "mediators.jsonl").exists() and not (d / "step0_mu.json").exists()
        outcome = json.loads((tmp_path / "resume.log").read_text().strip().splitlines()[-1])
        assert outcome["resumed"] is True and outcome["stopped_by"] == "hard_ceiling"
    print(f"\nS resume test wall time: {time.monotonic() - t0:.1f} s")
