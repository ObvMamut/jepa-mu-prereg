"""Arm P (JEPA) and the arm-agnostic epoch loop, on the CPU (plan Task 9).

Spec: 02 §1.4 (loss, masks, step pseudo-code, validation, step0_mu.json), §1.8-§1.10 (checkpoint,
snapshots, precision); digest 02 §4 tests, D07, D13, D21, D25; plan rulings R5, R8-R12.

Why the models are tiny here: the frozen recipes cost about a second per optimizer step on this
CPU (b1 forda 0.75 s, cifar100 1.3 s), and a dozen multi-epoch runs would take minutes. Every
test that trains swaps ``train.jepa.load_recipe`` for a narrow, shallow copy of the real recipe
(same family, same code paths: ViT / conv / mixer trunk, the same predictor class). The step-0 mu
test keeps the real b1 recipe, because mu reads the real predictor's geometry, and the
two-process resume test (``test_train_resume.py``) runs the real recipes end to end.

Data are in-memory ``TrainData`` (forda and cifar100 specs, n_train 1,024 -> spe 4), so no
dataset files are needed. No CUDA anywhere: the suite hides the GPU (tests/conftest.py).
"""

import contextlib
import dataclasses
import functools
import json
import math
import random
import warnings
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from jepa_mu.data.masks import MASK_SPECS
from jepa_mu.data.tokenizers import TOKENIZER_SPECS
from jepa_mu.mediators.snapshots import Snapshot, snapshot_steps, trajectory_summary
from jepa_mu.models.ema import ema_momentum
from jepa_mu.models.recipes import load_recipe
from jepa_mu.runner.resolve import SWEEP_LRS, ConfigError, DataCfg, read_run_config
from jepa_mu.train import jepa as tj
from jepa_mu.train import loop as tl
from jepa_mu.train import supervised as ts
from jepa_mu.train.checkpoint import (
    LOADED_FROM,
    Identity,
    IdentityMismatch,
    load_checkpoint,
    save_checkpoint,
)
from jepa_mu.train.data import MaskIdx, SplitTensors, TrainData, mask_indices
from jepa_mu.train.optim import lr_at
from jepa_mu.train.stopping import p_sweep_epochs
from jepa_mu.utils.hashing import sha256_file
from jepa_mu.utils.log import JsonlLog
from jepa_mu.utils.seeding import CUBLAS_WORKSPACE_CONFIG, ROOT

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "configs" / "runs"
CPU = torch.device("cpu")
FORDA_B1 = "p1-forda-b1-jepa-s0"
FORDA_B2 = "p1-forda-b2-jepa-s0-shape"
FORDA_B3 = "p1-forda-b3-jepa-s0-shape"
MULO = "p1-cifar100-b1-jepa-s0-mulo"
MUHI = "p1-cifar100-b1-jepa-s0-muhi"
SPE = 4
PROBE_SHA = "ab" * 32  # stands in for sha256(medprobe.json) of an on-disk dataset
CADENCE = {"init", "quarter", "every5"}


# --------------------------------------------------------------------------- fixtures


@pytest.fixture(autouse=True)
def process_state(monkeypatch):
    """The arm and the loop apply the process flags and seed the global RNGs; put both back."""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE_CONFIG)
    b = torch.backends
    flags = (
        b.cudnn.benchmark,
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        b.cuda.matmul.allow_tf32,
        b.cudnn.allow_tf32,
        b.cuda.matmul.fp32_precision,
        b.cudnn.fp32_precision,
    )
    rng = (torch.get_rng_state(), np.random.get_state(), random.getstate())
    yield
    bench, det, warn_only, mm_tf32, cudnn_tf32, mm_prec, cudnn_prec = flags
    b.cudnn.benchmark = bench
    torch.use_deterministic_algorithms(det, warn_only=warn_only)
    b.cuda.matmul.allow_tf32 = mm_tf32
    b.cudnn.allow_tf32 = cudnn_tf32
    b.cuda.matmul.fp32_precision = mm_prec
    b.cudnn.fp32_precision = cudnn_prec
    torch.set_rng_state(rng[0])
    np.random.set_state(rng[1])
    random.setstate(rng[2])


def _tiny_recipe(name, root=None):
    """The real recipe of ``name``, narrowed to d_fam 16 and one block, same family and code."""
    real = load_recipe(name, REPO / "configs" / "backbones")
    trunk = dict(real.trunk)
    if trunk["kind"] == "vit":
        trunk.update(depth=1, heads=2, mlp_ratio=2)
    elif trunk["kind"] == "conv":
        trunk.update(
            stages=2, blocks_per_stage=1, groups=4, dilation_ts=(1, 2), dilation_tab=(1, 1)
        )
    else:
        trunk.update(depth=1, token_hidden=8, channel_hidden=16)
    return dataclasses.replace(
        real,
        d_fam=16,
        trunk=MappingProxyType(trunk),
        pred_dim=8,
        pred_depth=1,
        pred_heads=2,
        mlp_ratio=2,
    )


@pytest.fixture
def tiny(monkeypatch):
    monkeypatch.setattr(tj, "load_recipe", _tiny_recipe)


@pytest.fixture
def one_thread():
    """Single-threaded CPU kernels for the test, restored afterwards. ``data.spectro`` sets
    ``torch.set_num_threads(1)`` process-wide, so under ``make check`` a later test runs
    single-threaded or not depending on test order. A numeric bound on fp32 reduction-order
    noise must not depend on that order, so the micro-batch tests pin it (the single-threaded
    case is also the noisier one on this machine)."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@functools.cache
def _base_cfg(run_id):
    return read_run_config(RUNS / f"{run_id}.yaml")


def cfg_for(
    run_id=FORDA_B1,
    *,
    max_epochs=3,
    max_steps=None,
    schedule_epochs=None,
    plateau_stop=False,
    force_epochs=(),
    min_interval_s=1e9,
    micro_batch=None,
    heartbeat_s=3600.0,
):
    cfg = _base_cfg(run_id)
    horizon = dataclasses.replace(
        cfg.horizon,
        max_epochs=max_epochs,
        max_steps=max_steps,
        plateau_stop=plateau_stop,
        schedule_epochs=schedule_epochs or cfg.horizon.schedule_epochs,
    )
    return dataclasses.replace(
        cfg,
        horizon=horizon,
        checkpoint=dataclasses.replace(
            cfg.checkpoint, min_interval_s=min_interval_s, force_epochs=tuple(force_epochs)
        ),
        trainer=dataclasses.replace(
            cfg.trainer, micro_batch=micro_batch or cfg.trainer.micro_batch
        ),
        data=DataCfg(num_workers=0, persistent_workers=False, pin_memory=False),
        heartbeat_s=heartbeat_s,
    )


def tiny_data(slug="forda", n_train=1024, n_val=64, n_probe=256, seed=0):
    """In-memory train/val splits with the real tokenizer and mask specs of ``slug``."""
    spec = TOKENIZER_SPECS[slug]
    g = torch.Generator().manual_seed(seed)
    shape = (spec.n_tokens, max(spec.width))

    def split(n):
        return SplitTensors(torch.randn(n, *shape, generator=g), torch.arange(n) % 2)

    return TrainData(
        pool_slug=slug,
        data_slug=slug,
        spec=spec,
        mask_spec=MASK_SPECS[slug],
        train=split(n_train),
        val=split(n_val),
        medprobe_idx=np.arange(n_probe, dtype=np.int64),
        n_classes=2,
        medprobe_sha256=PROBE_SHA,
    )


def ident(cfg, arm):
    return Identity(
        config_hash="c" * 12,
        manifest_sha256="m" * 64,
        seed_key=(ROOT, cfg.run.cell_int, 0, cfg.run.seed),
        micro_batch=cfg.trainer.micro_batch,
        val_masks_sha256=arm.val_masks_sha256,
    )


def train(cfg, data, run_dir, *, beat=None, fresh=None, hook=None):
    """Build an arm the way the runner does (fresh iff no checkpoint) and run the loop."""
    fresh = not tl.has_checkpoint(run_dir) if fresh is None else fresh
    arm = tj.JepaArm(cfg, data, device=CPU, fresh=fresh)
    if hook is not None:
        hook(arm)
    out = tl.run_training(
        cfg,
        run_dir,
        arm,
        data,
        device=CPU,
        identity=ident(cfg, arm),
        beat=beat or (lambda fields: None),
    )
    return out, arm


def events(run_dir, kind=None):
    rows = JsonlLog(Path(run_dir) / "events.jsonl").rows()
    return [r for r in rows if kind is None or r["kind"] == kind]


def mediator_rows(run_dir):
    return JsonlLog(Path(run_dir) / "mediators.jsonl").rows()


def weights_equal(a, b):
    return a.keys() == b.keys() and all(
        a[n].keys() == b[n].keys() and all(torch.equal(a[n][k], b[n][k]) for k in a[n]) for n in a
    )


class _Crash(Exception):
    pass


def crash_after_step(limit):
    """A beat callback that kills the run (an exception out of ``run_training``) once the run
    reports a step past ``limit``: the in-process twin of a SIGKILL."""

    def beat(fields):
        if fields.get("step", 0) > limit:
            raise _Crash(f"simulated crash at step {fields['step']}")

    return beat


@contextlib.contextmanager
def crash_before_primary(monkeypatch):
    """The run inside dies in its stop phase, after the stopping checkpoint (and the stop
    records, and ``hfix.pt``) but before ``primary.pt``; the next start replays the stop."""
    real = tl.write_weights

    def write(path, *a, **k):
        if Path(path).name == "primary.pt":
            raise _Crash("simulated crash before primary.pt")
        return real(path, *a, **k)

    with monkeypatch.context() as m, pytest.raises(_Crash):
        m.setattr(tl, "write_weights", write)
        yield


def by_epoch(value_at, calls=None):
    """A hook: ``validate`` returns ``value_at(e)`` for the epoch just trained, read from the
    arm's last step (e = k // spe + 1), so a resumed run, even in a new process, reads the same
    script. Each validated epoch is appended to ``calls`` when given."""

    def hook(arm):
        last = {"k": -1}
        real = arm.train_step

        def step(values, y, k):
            last["k"] = k
            return real(values, y, k)

        def validate(on_batch):
            e = last["k"] // SPE + 1
            if calls is not None:
                calls.append(e)
            return value_at(e)

        arm.train_step, arm.validate = step, validate

    return hook


def grid_cfg(kind, *, hfix=False, **kw):
    """``cfg_for`` with a grid ``run.kind`` and ``horizon.hfix`` (the loop reads both)."""
    cfg = cfg_for(**kw)
    return dataclasses.replace(
        cfg,
        run=dataclasses.replace(cfg.run, kind=kind),
        horizon=dataclasses.replace(cfg.horizon, hfix=hfix),
    )


HFIX_CAP = 50  # C §6 item 7: spe 4, cap 50 -> W 12 steps, W_ep 3, patience 8, floor 11


def hfix_cfg(**kw):
    """The digest's seed-0 continuation case: a P final at cap 50 with hfix on."""
    return grid_cfg("final", hfix=True, max_epochs=HFIX_CAP, schedule_epochs=HFIX_CAP,
                    plateau_stop=True, **kw)  # fmt: skip


def hfix_val(e, *, diverge_at=None):
    """C §6 item 7: 1 - 0.1e for e <= 5, then 0.5, so the plateau fires at 13 with e* = 5; from
    epoch 20 the value improves to 0.1, which a frozen stopper must ignore. NaN at
    ``diverge_at``."""
    if e == diverge_at:
        return math.nan
    if e <= 5:
        return 1.0 - 0.1 * e
    return 0.1 if e >= 20 else 0.5


def stop_records(run_dir):
    """The ``(step, roles)`` of every mediator record that is not a cadence snapshot."""
    return [
        (r["step"], r["roles"]) for r in mediator_rows(run_dir) if not CADENCE & set(r["roles"])
    ]


def ckpt_weights(path):
    return torch.load(path, weights_only=False)["weights"]


# --------------------------------------------------------------------------- the loss


def test_jepa_loss_reduction(tiny):
    cfg, data = cfg_for(), tiny_data()
    arm = tj.JepaArm(cfg, data, device=CPU, fresh=True)
    values = data.train.values[:6]
    idx = mask_indices(data.mask_spec, np.random.default_rng(3), 6)
    with torch.no_grad():
        tgt = tj.teacher_targets(arm.teacher, values)
        got = tj.jepa_per_sample_loss(arm.encoder, arm.predictor, tgt, values, idx, fill=False)
        pred = arm.predictor(arm.encoder(values, idx.ctx), idx.ctx, idx.tgt[0])
    d = tgt.shape[-1]
    assert got.shape == (6,) and got.dtype == torch.float32
    hand = []
    for i in range(6):  # (1/|M_i|) sum_{t in M_i} (1/d) ||g_t - tgt_t||^2, written out
        terms = [
            float(((pred[i, j] - tgt[i, t]) ** 2).sum()) / d for j, t in enumerate(idx.tgt[0][i])
        ]
        hand.append(sum(terms) / len(terms))
    assert got.tolist() == pytest.approx(hand, rel=1e-5)
    # The reduction is per-dimension: summing over d instead would be d_fam times larger.
    assert float(got.mean()) == pytest.approx(sum(hand) / 6, rel=1e-5)
    assert d * float(got.mean()) != pytest.approx(sum(hand) / 6, rel=1e-2)


def test_target_layernorm_no_affine_eps():
    class Stub(torch.nn.Module):
        def forward(self, values):
            return values * 1e-3  # tiny variance: eps 1e-5 vs 1e-6 is visible

    v = torch.randn(3, 5, 4, generator=torch.Generator().manual_seed(0))
    got = tj.teacher_targets(Stub(), v)
    z = (v * 1e-3).double()
    want = (z - z.mean(-1, keepdim=True)) / torch.sqrt(
        z.var(-1, unbiased=False, keepdim=True) + 1e-5
    )
    assert got.dtype == torch.float32
    torch.testing.assert_close(got.double(), want, rtol=1e-5, atol=1e-6)
    other = F.layer_norm(v * 1e-3, (4,), eps=1e-6)
    assert not torch.allclose(got, other, rtol=1e-3, atol=1e-3)


def test_targets_no_grad(tiny):
    cfg, data = cfg_for(), tiny_data()
    arm = tj.JepaArm(cfg, data, device=CPU, fresh=True)
    v = data.train.values[:4]
    tgt = tj.teacher_targets(arm.teacher, v)
    assert not tgt.requires_grad and tgt.grad_fn is None
    assert all(not p.requires_grad for p in arm.teacher.parameters())
    arm.train_step(data.train.values[:256], data.train.y[:256], 0)
    assert all(p.grad is None for p in arm.teacher.parameters())
    in_opt = {id(p) for g in arm.optimizer.param_groups for p in g["params"]}
    assert not in_opt & {id(p) for p in arm.teacher.parameters()}


@pytest.mark.parametrize("run_id", [FORDA_B2, FORDA_B3])
def test_b2b3_ctx_discards_fill(tiny, run_id):
    cfg, data = cfg_for(run_id), tiny_data()
    arm = tj.JepaArm(cfg, data, device=CPU, fresh=True)
    assert arm.fill
    seen = {}
    arm.encoder.register_forward_hook(lambda m, a, out: seen.update(enc=out))
    arm.predictor.register_forward_pre_hook(lambda m, a: seen.update(ctx=a[0]))
    v = data.train.values[:8]
    idx = mask_indices(data.mask_spec, np.random.default_rng(1), 8)
    tgt = tj.teacher_targets(arm.teacher, v)
    tj.jepa_per_sample_loss(arm.encoder, arm.predictor, tgt, v, idx, fill=True)
    enc, ctx = seen["enc"], seen["ctx"]
    assert enc.shape[1] == data.spec.n_tokens  # the trunk saw the mask-filled full sequence
    assert ctx.shape[1] == idx.ctx.shape[1] < data.spec.n_tokens
    want = enc.gather(1, idx.ctx[..., None].expand(-1, -1, enc.shape[-1]))
    assert torch.equal(ctx, want)  # only visible positions reach the predictor


def test_b1_fill_flag(tiny):
    assert not tj.JepaArm(cfg_for(), tiny_data(), device=CPU, fresh=True).fill


def test_multiblock_four_passes(tiny):
    cfg, data = cfg_for(MULO), tiny_data("cifar100")
    arm = tj.JepaArm(cfg, data, device=CPU, fresh=True)
    calls = []
    arm.predictor.register_forward_hook(lambda m, a, out: calls.append(a[2].shape))
    arm.train_step(data.train.values[:256], data.train.y[:256], 0)
    assert len(calls) == 4  # one predictor pass per target block, context reused
    v = data.train.values[:16]
    idx = mask_indices(data.mask_spec, np.random.default_rng(2), 16)
    assert len(idx.tgt) == 4
    with torch.no_grad():
        tgt = tj.teacher_targets(arm.teacher, v)
        whole = tj.jepa_per_sample_loss(arm.encoder, arm.predictor, tgt, v, idx, fill=False)
        blocks = [
            tj.jepa_per_sample_loss(
                arm.encoder, arm.predictor, tgt, v, MaskIdx(ctx=idx.ctx, tgt=(t,)), fill=False
            )
            for t in idx.tgt
        ]
    torch.testing.assert_close(whole, torch.stack(blocks).mean(0), rtol=1e-6, atol=0.0)


@pytest.mark.parametrize("run_id", [FORDA_B1, FORDA_B2, FORDA_B3])
def test_microbatch_same_masks_and_grads(tiny, one_thread, monkeypatch, run_id):
    data = tiny_data()
    values, y = data.train.values[:256], data.train.y[:256]
    drawn, grads = {}, {}
    real_mask_indices = tj.mask_indices
    for mb in (256, 128, 64):
        cfg = cfg_for(run_id, micro_batch=mb)
        arm = tj.JepaArm(cfg, data, device=CPU, fresh=True)
        assert arm.autocast_dtype is None  # fp32 on the CPU: autocast is off for this test

        def spy(spec, rng, n, mb=mb):
            idx = real_mask_indices(spec, rng, n)
            drawn.setdefault(mb, []).append((n, idx))
            return idx

        monkeypatch.setattr(tj, "mask_indices", spy)
        params = [p for m in (arm.encoder, arm.predictor) for p in m.parameters()]
        step = arm.optimizer.step

        def record(*a, mb=mb, params=params, step=step, **k):
            grads[mb] = [None if p.grad is None else p.grad.clone() for p in params]
            return step(*a, **k)

        arm.optimizer.step = record
        arm.train_step(values, y, 0)
    # "Within 1e-6 relative" is measured against the global gradient norm: some parameters
    # have a gradient that is zero in exact arithmetic (a per-token bias that the next
    # LayerNorm removes), so their own norm is fp32 noise and no ratio to it means anything.
    ref = [g for g in grads[256] if g is not None]
    scale = float(torch.cat([g.flatten() for g in ref]).norm())
    for mb in (128, 64):
        ((n, a),), ((n0, b),) = drawn[mb], drawn[256]
        assert n == n0 == 256  # one draw for all 256 rows, before the split
        assert torch.equal(a.ctx, b.ctx) and all(map(torch.equal, a.tgt, b.tgt))
        diff = []
        for g, g0 in zip(grads[mb], grads[256], strict=True):
            assert (g is None) == (g0 is None)
            if g0 is not None:
                assert float((g - g0).norm()) <= 1e-6 * scale
                diff.append((g - g0).flatten())
        assert float(torch.cat(diff).norm()) <= 1e-6 * scale


def test_autocast_reaches_teacher_and_validation(tiny):
    """The CUDA path's bf16 autocast, exercised through its CPU twin on a tiny model."""
    cfg, data = cfg_for(), tiny_data()
    arm = tj.JepaArm(cfg, data, device=CPU, fresh=True)
    arm.autocast_dtype = torch.bfloat16
    seen = []  # an inner Linear of the teacher: its output dtype is autocast's
    arm.teacher.encoder.embed.proj.register_forward_hook(
        lambda m, a, out: seen.append((torch.is_autocast_enabled("cpu"), out.dtype))
    )
    out = arm.train_step(data.train.values[:256], data.train.y[:256], 0)
    v = arm.validate(lambda: None)
    assert math.isfinite(out.loss) and math.isfinite(v)
    assert seen and all(enabled and dtype == torch.bfloat16 for enabled, dtype in seen)


# --------------------------------------------------------------------------- validation


def test_val_teacher_once_per_batch(tiny):
    cfg, data = cfg_for(), tiny_data(n_val=300)  # 2 validation batches: 256 + 44
    arm = tj.JepaArm(cfg, data, device=CPU, fresh=True)
    calls, losses = [], []
    arm.teacher.register_forward_hook(lambda m, a, out: calls.append(a[0].shape[0]))
    real = tj.jepa_per_sample_loss

    def spy(*a, **k):
        out = real(*a, **k)
        losses.append(out)
        return out

    tj_loss, batches = tj.jepa_per_sample_loss, []
    try:
        tj.jepa_per_sample_loss = spy
        v = arm.validate(lambda: batches.append(len(calls)))
    finally:
        tj.jepa_per_sample_loss = tj_loss
    assert calls == [256, 44]  # once per batch, reused for all 8 draws
    assert batches == [1, 2]  # on_batch (the loop's heartbeat) after each validation batch
    assert len(losses) == 2 * cfg.validation.n_draws
    per_draw = [
        (float(losses[d].double().sum()) + float(losses[8 + d].double().sum())) / 300
        for d in range(8)
    ]
    assert v == pytest.approx(sum(per_draw) / 8, rel=1e-12)
    assert arm.encoder.training and arm.predictor.training  # modes restored


# --------------------------------------------------------------------------- divergence


def test_divergence(tiny, monkeypatch, tmp_path):
    cfg, data = cfg_for(), tiny_data()
    real, calls = tj.jepa_per_sample_loss, []

    def poisoned(*a, **k):
        out = real(*a, **k)
        calls.append(None)
        return out * float("nan") if len(calls) == 4 else out  # the 4th step: k = 3

    monkeypatch.setattr(tj, "jepa_per_sample_loss", poisoned)
    out, _ = train(cfg, data, tmp_path)
    assert out.stopped_by == "diverged" and out.steps == 3 and out.best_epoch is None
    init = torch.load(tmp_path / "init.pt", weights_only=True)
    primary = torch.load(tmp_path / "primary.pt", weights_only=True)
    assert weights_equal(init, primary)
    (stop,) = events(tmp_path, "stop")
    assert stop["stopped_by"] == "diverged" and stop["primary"] == "init"
    (bad,) = events(tmp_path, "nonfinite")
    assert bad["what"] == "train_loss" and bad["step"] == 3
    assert not events(tmp_path, "checkpoint")  # never a checkpoint of diverged weights


def test_grad_nan_diverges(tiny, tmp_path):
    cfg, data = cfg_for(), tiny_data()
    steps = []

    def hook(arm):
        arm.predictor.out_proj.weight.register_hook(lambda g: torch.full_like(g, float("nan")))
        real = arm.optimizer.step

        def counted(*a, **k):
            steps.append(None)
            return real(*a, **k)

        arm.optimizer.step = counted

    out, arm = train(cfg, data, tmp_path, hook=hook)
    assert out.stopped_by == "diverged" and out.steps == 0
    assert steps == []  # opt.step never ran on the poisoned gradient
    (bad,) = events(tmp_path, "nonfinite")
    assert bad["what"] == "grad_norm"
    assert all(torch.isfinite(p).all() for p in arm.predictor.parameters())


def test_val_nan_diverges(tiny, tmp_path):
    cfg, data = cfg_for(max_epochs=3), tiny_data()
    vals = iter([2.0, float("nan")])

    def hook(arm):
        arm.validate = lambda on_batch: next(vals)

    out, _ = train(cfg, data, tmp_path, hook=hook)
    assert out.stopped_by == "diverged" and out.best_epoch == 1 and out.epochs_trained == 2
    best = torch.load(tmp_path / "ckpt" / "best.pt", weights_only=True)
    assert weights_equal(best, torch.load(tmp_path / "primary.pt", weights_only=True))
    rows = (tmp_path / "train_log.csv").read_text().splitlines()
    assert len(rows) == 3  # header + epochs 1, 2; epoch 2 carries the empty (NaN) val metric


# --------------------------------------------------------------------------- the gain and mu


def test_gain_fresh_only(tiny, tmp_path):
    cfg, data = (
        cfg_for(MULO, max_epochs=2, force_epochs=(1,), heartbeat_s=0.0),
        tiny_data("cifar100"),
    )
    assert cfg.run.pred_init_gain == 10.0
    plain = tj.JepaArm(cfg, data, device=CPU, fresh=False)
    gained = tj.JepaArm(cfg, data, device=CPU, fresh=True)
    for name, p in gained.predictor.named_parameters():
        q = dict(plain.predictor.named_parameters())[name]
        if name in ("in_proj.weight", "out_proj.weight"):
            assert torch.equal(p, q * 10.0)
        else:
            assert torch.equal(p, q)
    with pytest.raises(_Crash):
        train(cfg, data, tmp_path, beat=crash_after_step(SPE + 1))
    step0 = tmp_path / "step0_mu.json"
    before = (step0.read_bytes(), step0.stat().st_mtime_ns)
    ckpt = load_checkpoint(tmp_path, ident(cfg, gained))
    assert ckpt["flags"]["pred_init_gain_applied"] is True
    assert ckpt["flags"]["step0_mu_sha256"] == sha256_file(step0)
    out, arm = train(cfg, data, tmp_path)
    assert out.resumed and out.stopped_by == "epoch_cap"
    assert (step0.read_bytes(), step0.stat().st_mtime_ns) == before  # never rewritten
    assert not arm.gain_applied
    # The resumed predictor started from the checkpoint, not from a second gain.
    (resume,) = events(tmp_path, "resume")
    assert resume["epoch"] == 1 and resume["loaded_from"] == "last"
    # A checkpoint whose flag contradicts the config is refused.
    payload = load_checkpoint(tmp_path, ident(cfg, gained))
    payload.pop(LOADED_FROM)
    payload["flags"] = {**payload["flags"], "pred_init_gain_applied": False}
    payload["primary"] = {**payload["primary"], "stop_epoch": None}
    save_checkpoint(tmp_path, payload)
    with pytest.raises(IdentityMismatch, match="pred_init_gain_applied"):
        train(cfg, data, tmp_path)


def test_arm_refuses_wrong_freshness(tiny, tmp_path):
    cfg, data = cfg_for(max_epochs=1), tiny_data()
    with pytest.raises(RuntimeError, match="no checkpoint"):
        train(cfg, data, tmp_path / "a", fresh=False)
    train(cfg, data, tmp_path / "b")
    with pytest.raises(RuntimeError, match="fresh"):
        train(cfg, data, tmp_path / "b", fresh=True)


@pytest.mark.parametrize(("run_id", "cell", "klass"), [
    (MULO, "cifar100pis0020__b1", "zero"),
    (MUHI, "cifar100pis0010__b1", "positive"),
])  # fmt: skip
def test_step0_mu_fields(tmp_path, run_id, cell, klass):
    cfg, data = cfg_for(run_id), tiny_data("cifar100", n_train=256, n_val=16)
    arm = tj.JepaArm(cfg, data, device=CPU, fresh=True)  # the real b1 recipe: mu reads it
    sha = tj.write_step0_mu(arm, cfg, tmp_path)
    path = tmp_path / "step0_mu.json"
    assert sha == sha256_file(path)
    got = json.loads(path.read_text())
    assert set(got) == {
        "run_id", "cell_id", "pred_init_gain", "unstable_count", "frac_unstable", "mu_max",
        "n_excluded_pred", "filed_unstable_count_min", "filed_unstable_count_max",
        "setting_class", "class_agrees",
    }  # fmt: skip
    filed = json.loads((REPO / "prereg" / "mu-v1" / "cells" / f"{cell}.json").read_text())
    smoke = json.loads((REPO / "prereg" / "mu-v1" / "smoke_pair.json").read_text())
    (entry,) = [g for g in smoke["grid"] if g["slug"] == cell.split("__")[0]]
    assert (got["run_id"], got["cell_id"]) == (cfg.run.run_id, cell)
    assert got["pred_init_gain"] == cfg.run.pred_init_gain == filed["pred_init_gain"]
    assert got["filed_unstable_count_min"] == filed["unstable_count_min"]
    assert got["filed_unstable_count_max"] == filed["unstable_count_max"]
    assert got["setting_class"] == entry["class"] == klass
    assert isinstance(got["unstable_count"], int) and isinstance(got["n_excluded_pred"], int)
    assert got["class_agrees"] is ((got["unstable_count"] > 0) == (klass == "positive"))
    n_r = len(filed["r_modes"])
    assert 0.0 <= got["frac_unstable"] <= 1.0
    assert got["frac_unstable"] == pytest.approx(
        got["unstable_count"] / (n_r * (192 - got["n_excluded_pred"])), rel=1e-11
    )
    assert got["mu_max"] > 0


def test_step0_mu_non_smoke_has_no_class(tmp_path):
    cfg, data = cfg_for(FORDA_B1), tiny_data()
    arm = tj.JepaArm(cfg, data, device=CPU, fresh=True)
    tj.write_step0_mu(arm, cfg, tmp_path)
    got = json.loads((tmp_path / "step0_mu.json").read_text())
    assert got["cell_id"] == "forda__b1" and got["pred_init_gain"] == 1.0
    assert got["setting_class"] is None and got["class_agrees"] is None


# --------------------------------------------------------------------------- the loop


def test_snapshots_logged(tiny, tmp_path):
    cfg, data = cfg_for(max_epochs=3), tiny_data()
    out, _ = train(cfg, data, tmp_path)
    assert out.stopped_by == "epoch_cap" and out.steps == 3 * SPE
    rows = mediator_rows(tmp_path)
    cadence = [r for r in rows if CADENCE & set(r["roles"])]
    assert [r["step"] for r in cadence] == snapshot_steps(SPE, 3 * SPE)
    assert rows[: len(cadence)] == cadence and rows[0]["roles"] == ["init"]
    # Append-only: both stop steps are cadence steps, so the stop records are copies.
    final, primary = rows[len(cadence) :]
    assert (final["step"], final["roles"]) == (3 * SPE, ["final"])
    assert (primary["step"], primary["roles"]) == (out.best_epoch * SPE, ["primary"])
    by_step = {r["step"]: r for r in cadence}
    for copy in (final, primary):
        assert {**copy, "roles": by_step[copy["step"]]["roles"]} == by_step[copy["step"]]
    (stop,) = events(tmp_path, "stop")
    assert stop["final_snapshot_s"] == 0.0 and stop["primary_snapshot_s"] == 0.0
    assert all(r["probe_set_hash"] == PROBE_SHA for r in rows)
    for r in rows:
        assert len(r["sv"]) == len(r["sv_c"]) == 16  # min(n_probe 256, d_fam 16)
        assert all(math.isfinite(x) for x in r["sv"] + r["sv_c"])
        assert r["epoch_frac"] == pytest.approx(r["step"] / SPE)
        assert r["encoder"] == "online" and r["n_rows"] == 256
    ckpt = load_checkpoint(tmp_path, ident(cfg, tj.JepaArm(cfg, data, device=CPU, fresh=False)))
    assert ckpt["snapshot_cursor"] == 3 * SPE
    assert ckpt["sv_c0"] == pytest.approx(rows[0]["sv_c"], rel=1e-11)


def test_fixed_horizon_no_plateau(tiny, tmp_path):
    flat = {"hook": lambda arm: setattr(arm, "validate", lambda on_batch: 1.0)}
    data = tiny_data()
    # schedule 10 epochs at spe 4: patience 8, W = 12 steps -> W_ep 3, so a plateau fires at 11
    cfg = cfg_for(max_epochs=12, schedule_epochs=10, plateau_stop=True)
    out, _ = train(cfg, data, tmp_path / "plateau", **flat)
    assert (out.stopped_by, out.epochs_trained, out.best_epoch) == ("plateau", 11, 1)
    cfg = cfg_for(max_epochs=12, schedule_epochs=10, plateau_stop=False)
    out, _ = train(cfg, data, tmp_path / "fixed", **flat)
    assert (out.stopped_by, out.epochs_trained, out.best_epoch) == ("epoch_cap", 12, 1)


def test_shape_max_steps(tiny, tmp_path):
    cfg, data = cfg_for(max_epochs=1, max_steps=3, schedule_epochs=1), tiny_data()
    n_val = []

    def hook(arm):
        real = arm.validate
        arm.validate = lambda on_batch: n_val.append(None) or real(on_batch)

    out, _ = train(cfg, data, tmp_path, hook=hook)
    assert (out.stopped_by, out.steps, out.epochs_trained) == ("max_steps", 3, 1)
    assert len(n_val) == 1
    final, primary = mediator_rows(tmp_path)  # the one embedding, then its primary copy
    assert (final["step"], final["roles"], primary["roles"]) == (3, ["final"], ["primary"])
    assert {**primary, "roles": ["final"]} == final
    (ck,) = events(tmp_path, "checkpoint")
    assert ck["step"] == 3 and "stop" in ck["reasons"] and ck["duration_s"] > 0
    (stop,) = events(tmp_path, "stop")
    assert (stop["stopped_by"], stop["epoch"], stop["step"]) == ("max_steps", 1, 3)
    assert stop["ckpt_s"] == ck["duration_s"] and stop["final_snapshot_s"] > 0
    assert stop["primary_snapshot_s"] == 0.0 and "duration_s" not in stop
    kinds = [e["kind"] for e in events(tmp_path)]
    assert kinds.index("checkpoint") < kinds.index("stop")
    log = (tmp_path / "train_log.csv").read_text().splitlines()
    assert len(log) == 2 and log[1].split(",")[1] == "3"


def test_stop_sequence(tiny, monkeypatch, tmp_path):
    """Controller ruling: validate, row, stopping checkpoint, final snapshot, primary, stop."""
    # spe 4, 7 epochs: the final step 28 and the best step 24 are not cadence steps, so both
    # stop snapshots are embedded (and the primary one from the best weights, not the final).
    cfg, data = cfg_for(max_epochs=7), tiny_data()
    vals = iter([7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 2.5])
    order = []

    def spy(name, real, label):
        def wrapped(*a, **k):
            order.append(label(*a, **k))
            return real(*a, **k)

        monkeypatch.setattr(tl, name, wrapped)

    spy("save_checkpoint", tl.save_checkpoint, lambda *a, **k: "ckpt")
    spy("take_snapshot", tl.take_snapshot, lambda *a, **k: "snap:" + "+".join(k["roles"]))
    spy("write_weights", tl.write_weights, lambda path, *a, **k: Path(path).name)
    spy("event", tl.event, lambda run_dir, kind, *a, **k: "event:" + kind)
    real_append = tl.CsvLog.append
    monkeypatch.setattr(
        tl.CsvLog, "append", lambda self, row: order.append("row") or real_append(self, row)
    )

    def hook(arm):
        arm.validate = lambda on_batch: order.append("validate") or next(vals)

    out, _ = train(cfg, data, tmp_path, hook=hook)
    assert (out.stopped_by, out.best_epoch, out.steps) == ("epoch_cap", 6, 28)
    assert order[-9:] == [
        "validate", "row", "best.pt", "ckpt", "event:checkpoint",
        "snap:final", "snap:primary", "primary.pt", "event:stop",
    ]  # fmt: skip
    rows = mediator_rows(tmp_path)
    assert [(r["step"], r["roles"]) for r in rows[-2:]] == [(28, ["final"]), (24, ["primary"])]
    (stop,) = events(tmp_path, "stop")
    (ck,) = events(tmp_path, "checkpoint")
    assert stop["ckpt_s"] == ck["duration_s"] and "duration_s" not in stop
    assert stop["final_snapshot_s"] > 0 and stop["primary_snapshot_s"] > 0
    assert (stop["stopped_by"], stop["epoch"], stop["step"]) == ("epoch_cap", 7, 28)
    # The primary row embeds the best weights: recompute it from primary.pt.
    enc = tj.JepaArm(cfg, data, device=CPU, fresh=False).encoder
    enc.load_state_dict(torch.load(tmp_path / "primary.pt", weights_only=True)["encoder"])
    snap = tl.take_snapshot(
        enc, data.train.values[:256], step=24, spe=SPE, roles=("primary",),
        probe_set_hash="x", device=CPU,
    )  # fmt: skip
    assert list(snap.sv_c) == pytest.approx(rows[-1]["sv_c"], rel=1e-11)
    assert rows[-1]["sv_c"] != pytest.approx(rows[-2]["sv_c"], rel=1e-6)
    # t_snap_s counts the cadence snapshots inside an epoch only: epochs 6 and 7 have none.
    log = tl.CsvLog(tmp_path / "train_log.csv", tl.TRAIN_LOG_COLUMNS).rows()
    assert [float(r["t_snap_s"]) for r in log[5:]] == [0.0, 0.0]
    assert all(float(r["t_snap_s"]) > 0 for r in log[:5])


def test_resume_into_stop_replays_stop(tiny, monkeypatch, tmp_path):
    """A crash after the stopping checkpoint (the stop records already appended) replays
    only the stop phase: the rewind drops the stop records, so each is appended exactly once."""
    cfg, data = cfg_for(max_epochs=3), tiny_data()
    ref, _ = train(cfg, data, tmp_path / "ref")
    real = tl.write_weights

    def crash_on_primary(path, *a, **k):
        if Path(path).name == "primary.pt":
            raise _Crash("simulated crash before primary.pt")
        return real(path, *a, **k)

    monkeypatch.setattr(tl, "write_weights", crash_on_primary)
    with pytest.raises(_Crash):
        train(cfg, data, tmp_path / "res")
    monkeypatch.setattr(tl, "write_weights", real)
    out, _ = train(cfg, data, tmp_path / "res")
    assert out.resumed and (out.stopped_by, out.steps, out.best_epoch) == (
        ref.stopped_by, ref.steps, ref.best_epoch,
    )  # fmt: skip
    (resume,) = events(tmp_path / "res", "resume")
    assert resume["dropped_mediator_steps"] == [3 * SPE, out.best_epoch * SPE]
    assert resume["dropped_train_log_epochs"] == [] and "stripped_stop_roles_steps" not in resume
    (stop,) = events(tmp_path / "res", "stop")
    assert stop["replayed"] is True and stop["ckpt_s"] == 0.0
    assert len(events(tmp_path / "res", "checkpoint")) == 1  # the stop was not re-trained
    fields = ("step", "roles", "sv", "sv_c", "rankme", "rankme_c")
    assert [[r[f] for f in fields] for r in mediator_rows(tmp_path / "res")] == [
        [r[f] for f in fields] for r in mediator_rows(tmp_path / "ref")
    ]
    a = torch.load(tmp_path / "ref" / "primary.pt", weights_only=True)
    assert weights_equal(a, torch.load(tmp_path / "res" / "primary.pt", weights_only=True))


def test_peak_vram_is_run_wide(tiny, monkeypatch, tmp_path):
    """Ruling (Task 14b review): the outcome's peak VRAM is the run's, not the last process's.
    ``process_peak_vram`` stands in for CUDA's per-process peak (nothing touches CUDA). Process
    1 peaks at X, writes its stopping checkpoint and crashes before primary.pt; the replay
    peaks at Y < X and must still report X. On the CPU the checkpoint carries 0 and the
    outcome None."""
    cfg, data = cfg_for(max_epochs=3), tiny_data()
    ref, _ = train(cfg, data, tmp_path / "cpu")
    last = torch.load(tmp_path / "cpu" / "ckpt" / "last.pt", weights_only=False)
    assert (ref.peak_vram_bytes, last["counters"]["peak_vram_bytes"]) == (None, 0)

    x, y = 3 * 2**30, 1 * 2**30
    run_dir, real = tmp_path / "run", tl.write_weights

    def crash_on_primary(path, *a, **k):
        if Path(path).name == "primary.pt":
            raise _Crash("simulated crash before primary.pt")
        return real(path, *a, **k)

    monkeypatch.setattr(tl, "process_peak_vram", lambda device: x)
    monkeypatch.setattr(tl, "write_weights", crash_on_primary)
    with pytest.raises(_Crash):
        train(cfg, data, run_dir)
    last = torch.load(run_dir / "ckpt" / "last.pt", weights_only=False)
    assert last["counters"]["peak_vram_bytes"] == x
    monkeypatch.setattr(tl, "write_weights", real)
    monkeypatch.setattr(tl, "process_peak_vram", lambda device: y)
    out, _ = train(cfg, data, run_dir)
    assert out.resumed and out.peak_vram_bytes == x
    (stop,) = events(run_dir, "stop")
    assert stop["replayed"] is True and stop["peak_vram_bytes"] == x


def test_summary_unchanged_by_copy_records(tiny, tmp_path):
    """The stop copies duplicate cadence steps; trajectory_summary's first-logged-wins rule
    makes them invisible to every per-run summary."""
    cfg, data = cfg_for(max_epochs=3), tiny_data()
    train(cfg, data, tmp_path)
    fields = [f.name for f in dataclasses.fields(Snapshot)]

    def snap(r):
        return Snapshot(**{f: tuple(r[f]) if isinstance(r[f], list) else r[f] for f in fields})

    rows = mediator_rows(tmp_path)
    steps = [r["step"] for r in rows]
    assert len(steps) > len(set(steps))  # the copies do duplicate steps
    everything = trajectory_summary([snap(r) for r in rows], SPE)
    cadence = trajectory_summary([snap(r) for r in rows if CADENCE & set(r["roles"])], SPE)
    assert everything == cadence
    assert everything["one_epoch_n_points"] == 5 and math.isfinite(everything["early_rank_slope"])


def test_ema_momentum_holds_past_horizon(tiny, tmp_path):
    """Past S, m holds at m_end (as lr_at holds eta_min): it never exceeds 1."""
    assert ema_momentum(999, 1000, 0.996, 1.0) < 1.0
    assert ema_momentum(1000, 1000, 0.996, 1.0) == 1.0
    assert ema_momentum(5000, 1000, 0.996, 1.0) == 1.0
    with pytest.raises(ValueError):
        ema_momentum(-1, 1000, 0.996, 1.0)
    # Through the arm: schedule 1 epoch, 2 trained; epoch 2's EMA updates use m = 1 exactly, so
    # the teacher at the end equals the teacher at the epoch-1 checkpoint, bit for bit.
    cfg, data = cfg_for(max_epochs=2, schedule_epochs=1, force_epochs=(1,)), tiny_data()
    train(cfg, data, tmp_path)
    last = torch.load(tmp_path / "ckpt" / "last.pt", weights_only=False)
    prev = torch.load(tmp_path / "ckpt" / "prev.pt", weights_only=False)
    assert (prev["counters"]["step"], last["counters"]["step"]) == (SPE, 2 * SPE)
    t0, t1 = prev["weights"]["teacher"], last["weights"]["teacher"]
    assert all(torch.equal(t0[k], t1[k]) for k in t0)
    e0, e1 = prev["weights"]["encoder"], last["weights"]["encoder"]
    assert not all(torch.equal(e0[k], e1[k]) for k in e0)  # the online encoder kept training


def test_run_refuses_arm_device_mismatch(tiny, tmp_path):
    cfg, data = cfg_for(max_epochs=1), tiny_data()
    arm = tj.JepaArm(cfg, data, device=torch.device("cuda"), fresh=True)  # no CUDA call
    with pytest.raises(ValueError, match="built for device cuda"):
        tl.run_training(
            cfg, tmp_path, arm, data, device=CPU, identity=ident(cfg, arm), beat=lambda f: None
        )
    assert not (tmp_path / "init.pt").exists()


def test_step0_mu_all_modes_excluded(tiny, monkeypatch, tmp_path):
    cfg, data = cfg_for(), tiny_data()
    arm = tj.JepaArm(cfg, data, device=CPU, fresh=True)
    d = arm.predictor.out_proj.weight.shape[0]
    fake = SimpleNamespace(t=np.full((1, d), np.nan), n_excluded=np.array([d]))
    monkeypatch.setattr(tj, "pred_side_from_matrices", lambda w, p: fake)
    with pytest.raises(ValueError, match="predictor modes are excluded"):
        tj.write_step0_mu(arm, cfg, tmp_path)
    assert not (tmp_path / "step0_mu.json").exists()


def test_force_epochs_checkpoint(tiny, tmp_path):
    cfg, data = cfg_for(max_epochs=3, force_epochs=(2,), min_interval_s=1e9), tiny_data()
    train(cfg, data, tmp_path)
    cks = events(tmp_path, "checkpoint")
    assert [c["epoch"] for c in cks] == [2, 3]
    assert cks[0]["reasons"] == ["force"] and "stop" in cks[1]["reasons"]


def test_interval_checkpoint(tiny, tmp_path):
    cfg, data = cfg_for(max_epochs=2, min_interval_s=0.0), tiny_data()
    train(cfg, data, tmp_path)
    assert [c["epoch"] for c in events(tmp_path, "checkpoint")] == [1, 2]


def test_log_rewind_on_resume(tiny, tmp_path):
    cfg, data = cfg_for(max_epochs=4, force_epochs=(2,), heartbeat_s=0.0), tiny_data()
    with pytest.raises(_Crash):
        train(cfg, data, tmp_path, beat=crash_after_step(3 * SPE + 1))  # dies in epoch 4
    log = tmp_path / "train_log.csv"
    assert [ln.split(",")[0] for ln in log.read_text().splitlines()[1:]] == ["1", "2", "3"]
    out, _ = train(cfg, data, tmp_path)
    assert out.resumed and out.stopped_by == "epoch_cap"
    epochs = [ln.split(",")[0] for ln in log.read_text().splitlines()[1:]]
    assert epochs == ["1", "2", "3", "4"]  # each epoch exactly once
    (resume,) = events(tmp_path, "resume")
    assert resume["epoch"] == 2 and resume["dropped_train_log_epochs"] == [3]
    assert resume["dropped_mediator_steps"] == list(range(2 * SPE + 1, 3 * SPE + 2))
    cadence = [r["step"] for r in mediator_rows(tmp_path) if CADENCE & set(r["roles"])]
    assert cadence == snapshot_steps(SPE, 4 * SPE)  # each cadence step exactly once


def test_resume_matches_uninterrupted_in_process(tiny, tmp_path):
    """Bitwise resume in one process (the cheap twin of the two-process slow test)."""
    cfg, data = cfg_for(max_epochs=3, force_epochs=(1,), heartbeat_s=0.0), tiny_data()
    ref, _ = train(cfg, data, tmp_path / "ref")
    with pytest.raises(_Crash):
        train(cfg, data, tmp_path / "res", beat=crash_after_step(SPE + 2))
    res, _ = train(cfg, data, tmp_path / "res")
    assert res.resumed and (res.stopped_by, res.steps) == (ref.stopped_by, ref.steps)
    for name in ("init.pt", "primary.pt", "ckpt/best.pt"):
        a = torch.load(tmp_path / "ref" / name, weights_only=True)
        b = torch.load(tmp_path / "res" / name, weights_only=True)
        assert weights_equal(a, b), name
    keep = [c for c in tl.TRAIN_LOG_COLUMNS if c not in tl.TIMING_COLUMNS]

    def table(d):
        lines = (tmp_path / d / "train_log.csv").read_text().splitlines()
        header = lines[0].split(",")
        return [
            [dict(zip(header, ln.split(","), strict=True))[c] for c in keep] for ln in lines[1:]
        ]

    assert table("ref") == table("res")
    fields = ("step", "roles", "sv", "sv_c", "rankme", "rankme_c")
    assert [[r[f] for f in fields] for r in mediator_rows(tmp_path / "ref")] == [
        [r[f] for f in fields] for r in mediator_rows(tmp_path / "res")
    ]


# torch's generic warn_only message (an op with no deterministic kernel at all).
GENERIC_DET_MSG = (
    "scatter_add_cuda_kernel does not have a deterministic implementation, but you set "
    "'torch.use_deterministic_algorithms(True, warn_only=True)'."
)
# The fused-attention backward's own messages (Task X100). Flash's is verbatim from the CUDA
# run (results/determinism/2026-11-21-sdpa-cuda/cuda_result.json); the other two are built from
# the same strings in this torch's libtorch_cuda.so (their source line is illustrative).
_ATTN_TAIL = (
    " defaults to a non-deterministic algorithm. To explicitly enable determinism call "
    "torch.use_deterministic_algorithms(True, warn_only=False). (Triggered internally at "
    "/__w/pytorch/pytorch/aten/src/ATen/native/transformers/cuda/attention_backward.cu:{}.)"
)
ATTENTION_KERNEL_MSGS = (
    "Flash Attention" + _ATTN_TAIL.format(157),
    "Memory Efficient attention" + _ATTN_TAIL.format(391),
    "cuDNN Attention" + _ATTN_TAIL.format(214),
)


def test_determinism_warnings_logged_once(tiny, tmp_path):
    """Through the real loop: a generic warn-only message and an attention-kernel message, each
    raised at every step, become one ``determinism_warning`` event each, with their class; an
    unrelated warning passes through to whoever handled warnings before."""
    cfg, data = cfg_for(max_epochs=1), tiny_data()
    flash = ATTENTION_KERNEL_MSGS[0]

    def hook(arm):
        real = arm.train_step

        def noisy(values, y, k):
            warnings.warn(GENERIC_DET_MSG, UserWarning, stacklevel=1)
            warnings.warn(flash, UserWarning, stacklevel=1)
            return real(values, y, k)

        arm.train_step = noisy

    with warnings.catch_warnings(record=True) as other:
        warnings.simplefilter("always")
        train(cfg, data, tmp_path, hook=hook)
        warnings.warn("an unrelated warning", UserWarning, stacklevel=1)
    got = [(ev["message"], ev["warning_kind"]) for ev in events(tmp_path, "determinism_warning")]
    assert got == [(GENERIC_DET_MSG, "generic"), (flash, "attention_kernel")]
    assert [str(w.message) for w in other if "deterministic" in str(w.message)] == []
    assert any(str(w.message) == "an unrelated warning" for w in other)


@pytest.mark.parametrize(
    "msg, kind",
    [*((m, "attention_kernel") for m in ATTENTION_KERNEL_MSGS), (GENERIC_DET_MSG, "generic")],
    ids=["flash", "mem_efficient", "cudnn", "generic"],
)
def test_each_determinism_message_becomes_one_event(tmp_path, msg, kind):
    """The capture itself (``train.loop``): each of torch's three fused-attention backward
    messages, which name no op and do not say "does not have a deterministic implementation",
    and the generic message become ONE ``determinism_warning`` event with ``warning_kind`` set,
    however often they are raised; an unrelated ``UserWarning`` is passed on, not recorded."""
    with warnings.catch_warnings(record=True) as other:
        warnings.simplefilter("always")
        with tl._determinism_warnings_to_events(tmp_path):
            for _ in range(3):
                warnings.warn(msg, UserWarning, stacklevel=1)
            warnings.warn("an unrelated warning", UserWarning, stacklevel=1)
    (ev,) = events(tmp_path, "determinism_warning")
    assert (ev["message"], ev["warning_kind"]) == (msg, kind)
    assert tl.determinism_warning_kind(msg) == kind
    assert [str(w.message) for w in other] == ["an unrelated warning"]
    assert tl.determinism_warning_kind("an unrelated warning") is None


def test_workers_fork_before_cuda(tiny, monkeypatch, tmp_path):
    """With loader workers on a CUDA run, CUDA must not be initialized before the fork."""
    cfg, data = cfg_for(max_epochs=1), tiny_data()
    cfg = dataclasses.replace(
        cfg, data=DataCfg(num_workers=2, persistent_workers=True, pin_memory=True)
    )
    arm = tj.JepaArm(cfg, data, device=torch.device("cuda"), fresh=True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    with pytest.raises(RuntimeError, match="before the first CUDA call"):
        tl.run_training(
            cfg, tmp_path, arm, data, device=torch.device("cuda"), identity=ident(cfg, arm),
            beat=lambda f: None,
        )  # fmt: skip


def test_heartbeat_rate_limited(tiny, tmp_path):
    cfg, data = cfg_for(max_epochs=2, heartbeat_s=3600.0), tiny_data()
    beats = []
    train(cfg, data, tmp_path, beat=beats.append)
    first, rest = beats[0], beats[1:]
    assert set(first) == {"epoch", "step", "cuda_gpu_s"} and first["step"] == 0
    assert [b["ckpt_step"] for b in rest] == [2 * SPE]  # the stop checkpoint, unthrottled
    beats.clear()
    train(cfg_for(max_epochs=2, heartbeat_s=0.0), data, tmp_path / "b", beat=beats.append)
    timed = [b for b in beats if "ckpt_step" not in b]
    # start; 4 steps, pre-validation, 1 validation batch; the same for epoch 2; the stop phase
    assert [b["step"] for b in timed] == [0, 1, 2, 3, 4, 4, 4, 5, 6, 7, 8, 8, 8, 8]
    assert "img_per_s" not in timed[6] and timed[7]["img_per_s"] > 0  # after epoch 1's row
    gpu = [b["cuda_gpu_s"] for b in timed]
    assert gpu == sorted(gpu) and gpu[0] == 0.0 and gpu[-1] > 0


def test_beat_keys_and_checkpoint_beats(tiny, tmp_path):
    """Controller ruling: the queue's beat writer refuses unknown keys, and resets its retry
    counter when ``ckpt_step`` advances, so every checkpoint is followed by such a beat."""
    allowed = {"epoch", "step", "ckpt_step", "img_per_s", "cuda_gpu_s", "cooldown_requested"}
    assert allowed == tl.BEAT_KEYS
    cfg = cfg_for(max_epochs=3, min_interval_s=0.0, heartbeat_s=3600.0)
    data, seen = tiny_data(), []

    def beat(fields):
        assert set(fields) <= allowed, fields
        seen.append((dict(fields), events(tmp_path)))

    train(cfg, data, tmp_path, beat=beat)
    cks = [(f, evs) for f, evs in seen if "ckpt_step" in f]
    checkpoints = events(tmp_path, "checkpoint")
    assert [f["ckpt_step"] for f, _ in cks] == [c["step"] for c in checkpoints] == [4, 8, 12]
    for f, evs in cks:  # each one right after its checkpoint event
        assert evs[-1]["kind"] == "checkpoint" and evs[-1]["step"] == f["ckpt_step"]
    with pytest.raises(ValueError, match="phase"):
        tl._Beat(lambda f: None, 0.0)(phase="train")


# --------------------------------------------------------------------------- grid horizons


def test_lr_none_refused(tiny):
    """C G-11: a grid final's frozen layer carries ``lr: null``. An arm built before the derived
    layer was merged must refuse it, not train at some default."""
    cfg = dataclasses.replace(cfg_for(), lr=None)
    with pytest.raises(ConfigError, match="lr is null: the derived layer was not merged"):
        tj.JepaArm(cfg, tiny_data(), device=CPU, fresh=True)


def test_grid_horizon_guards(tiny, monkeypatch, tmp_path):
    """The loop's own guards on the grid horizons, all five (the resolver refuses these configs
    too). A sweep is read at truncation, so it takes neither the plateau rule nor the
    continuation. The continuation is Arm P's, needs a plateau rule to continue past, and runs
    to the epoch cap, never to a step budget. Each config breaks exactly one condition, and the
    message names the guard that caught it."""
    monkeypatch.setattr(ts, "load_recipe", _tiny_recipe)
    data = tiny_data()
    sup = read_run_config(RUNS / "p1-forda-b1-sup-s0-shape.yaml")
    sup = dataclasses.replace(
        sup,
        run=dataclasses.replace(sup.run, kind="final"),
        horizon=dataclasses.replace(
            sup.horizon, max_epochs=3, max_steps=None, plateau_stop=True, hfix=True
        ),
        data=DataCfg(num_workers=0, persistent_workers=False, pin_memory=False),
    )
    sweep, hfix = "a sweep is read at truncation", "horizon.hfix continues an Arm P run"
    bad = {
        "sweep-plateau": (sweep, grid_cfg("sweep", max_epochs=3, plateau_stop=True)),
        "sweep-hfix": (sweep, grid_cfg("sweep", hfix=True, max_epochs=3)),
        "hfix-no-plateau": (hfix, grid_cfg("final", hfix=True, max_epochs=3)),
        "hfix-max-steps": (
            hfix,
            grid_cfg("final", hfix=True, max_epochs=3, max_steps=5, plateau_stop=True),
        ),
        "hfix-arm-s": (hfix, sup),
    }
    for name, (match, cfg) in bad.items():
        build = ts.SupArm if cfg.arm.name == "sup" else tj.JepaArm
        arm = build(cfg, data, device=CPU, fresh=True)
        with pytest.raises(ValueError, match=match):
            tl.run_training(cfg, tmp_path / name, arm, data, device=CPU,
                            identity=ident(cfg, arm), beat=lambda f: None)  # fmt: skip
        assert not (tmp_path / name / "init.pt").exists(), name


def test_sweep_full_cap_schedule():
    """C §6 item 2: a sweep point trains on the full-cap schedule (schedule_epochs = cap). A
    forda P sweep at lrB truncates after 75 x 12 steps, so its last step k = 899 runs at the
    final's LR there (a ceil(cap/4)-long schedule would be at eta_min), and the full schedule
    ends at bitwise base/100 for every grid point."""
    assert p_sweep_epochs(300) * 12 - 1 == 899
    assert lr_at(899, 1e-3, 12, 300) == 0.0008959036724044783
    for b in SWEEP_LRS.values():
        assert lr_at(3600, b, 12, 300) == b / 100


def test_p_sweep_validates_once(tiny, tmp_path):
    """C §6 item 8 (G-8): a P sweep at cap 50 stops at ceil(50/4) = 13 epochs of the 50-epoch
    schedule, as ``epoch_cap``. The stop is decided before validating, so only epoch 13
    validates and rows 1-12 log an empty val_metric, which is never a divergence. The stopper
    never updates: no best epoch, no ``best.pt``, and primary.pt holds the truncation weights."""
    cfg = grid_cfg("sweep", max_epochs=p_sweep_epochs(50), schedule_epochs=50)
    assert (cfg.horizon.max_epochs, cfg.horizon.schedule_epochs) == (13, 50)
    calls = []
    out, _ = train(cfg, tiny_data(), tmp_path, hook=by_epoch(lambda e: 0.5, calls))
    assert calls == [13]
    assert (out.stopped_by, out.epochs_trained, out.steps, out.best_epoch) == (
        "epoch_cap", 13, 13 * SPE, None,
    )  # fmt: skip
    assert (out.primary_stopped_by, out.plateau_epoch, out.hfix_path) == ("epoch_cap", None, None)
    rows = tl.CsvLog(tmp_path / "train_log.csv", tl.TRAIN_LOG_COLUMNS).rows()
    assert [r["val_metric"] for r in rows] == [""] * 12 + [repr(0.5)]
    assert {(r["improved"], r["best_epoch"]) for r in rows} == {("False", "")}
    # The LR at the truncation step is the 50-epoch schedule's, not a 13-epoch one's.
    k = 13 * SPE - 1
    assert float(rows[-1]["lr"]) == lr_at(k, cfg.lr, SPE, 50) > lr_at(k, cfg.lr, SPE, 13)
    primary = torch.load(tmp_path / "primary.pt", weights_only=True)
    assert weights_equal(primary, ckpt_weights(tmp_path / "ckpt" / "last.pt"))  # epoch 13's
    assert not (tmp_path / "ckpt" / "best.pt").exists()
    (stop,) = events(tmp_path, "stop")
    assert (stop["stopped_by"], stop["primary"], stop["primary_step"]) == (
        "epoch_cap", "final", 13 * SPE,
    )  # fmt: skip
    assert stop_records(tmp_path) == [(13 * SPE, ["final"]), (13 * SPE, ["primary"])]


def test_sweep_resume_equivalence(tiny, monkeypatch, tmp_path):
    """R-T12a (C G-8): a P sweep resumes like an uninterrupted one. The first attempt dies in
    epoch 8 (the last checkpoint is the forced one at 5), the second after its stopping
    checkpoint at 13 but before primary.pt, and the third replays the stop only, recomputing
    ``epoch_cap`` from the restored epoch. Only epoch 13 validates, once over all attempts, and
    rows 1-12 keep their empty val_metric. primary.pt (the truncation's weights), the log and
    the mediators match the uninterrupted run; the metered GPU-s columns are not compared."""
    cfg = grid_cfg("sweep", max_epochs=p_sweep_epochs(50), schedule_epochs=50, force_epochs=(5,),
                   heartbeat_s=0.0)  # fmt: skip
    data, ref_dir, res_dir = tiny_data(), tmp_path / "ref", tmp_path / "res"

    def attempt(run_dir, calls, **kw):
        return train(cfg, data, run_dir, hook=by_epoch(lambda e: 1.0 / e, calls), **kw)[0]

    ref_calls, calls = [], ([], [], [])
    ref = attempt(ref_dir, ref_calls)
    with pytest.raises(_Crash):
        attempt(res_dir, calls[0], beat=crash_after_step(7 * SPE + 1))
    with crash_before_primary(monkeypatch):
        attempt(res_dir, calls[1])
    res = attempt(res_dir, calls[2])
    assert ref_calls == [13] and calls == ([], [13], [])
    fields = ("stopped_by", "epochs_trained", "steps", "best_epoch", "primary_stopped_by",
              "plateau_epoch", "hfix_path")  # fmt: skip
    assert [getattr(ref, f) for f in fields] == ["epoch_cap", 13, 13 * SPE, None, "epoch_cap",
                                                 None, None]  # fmt: skip
    assert [getattr(res, f) for f in fields] == [getattr(ref, f) for f in fields]
    assert res.resumed and not ref.resumed
    assert [r["epoch"] for r in events(res_dir, "resume")] == [5, 13]
    (stop,) = events(res_dir, "stop")
    assert (stop["stopped_by"], stop["replayed"], stop["primary"]) == ("epoch_cap", True, "final")
    cks = [(c["epoch"], c["reasons"]) for c in events(res_dir, "checkpoint")]
    assert cks == [(5, ["force"]), (13, ["stop"])]
    keep = [c for c in tl.TRAIN_LOG_COLUMNS if c not in tl.TIMING_COLUMNS]

    def table(run_dir):
        rows = tl.CsvLog(run_dir / tl.TRAIN_LOG, tl.TRAIN_LOG_COLUMNS).rows()
        return [[r[c] for c in keep] for r in rows]

    assert table(res_dir) == table(ref_dir)
    rows = tl.CsvLog(res_dir / tl.TRAIN_LOG, tl.TRAIN_LOG_COLUMNS).rows()
    assert [r["val_metric"] for r in rows] == [""] * 12 + [repr(1.0 / 13)]
    for name in ("init.pt", "primary.pt"):
        a = torch.load(ref_dir / name, weights_only=True)
        assert weights_equal(a, torch.load(res_dir / name, weights_only=True)), name
    primary = torch.load(res_dir / "primary.pt", weights_only=True)
    assert weights_equal(primary, ckpt_weights(res_dir / "ckpt" / "last.pt"))
    assert not any((d / "ckpt" / "best.pt").exists() for d in (ref_dir, res_dir))
    med = ("step", "roles", "sv", "sv_c", "rankme", "rankme_c")
    assert [[r[f] for f in med] for r in mediator_rows(res_dir)] == [
        [r[f] for f in med] for r in mediator_rows(ref_dir)
    ]
    assert stop_records(res_dir) == [(13 * SPE, ["final"]), (13 * SPE, ["primary"])]


def test_outcome_fields_non_hfix(tiny, tmp_path):
    """C G-7: a run without the continuation reports its primary as its stop:
    ``primary_stopped_by = stopped_by``, ``primary_gpu_s = gpu_s``, ``plateau_epoch`` = the stop
    epoch iff the plateau fired, and no ``hfix.pt``."""
    data = tiny_data()
    cases = {
        # schedule 10 at spe 4: patience 8, W = 12 steps -> W_ep 3, so a flat metric fires at 11
        "plateau": (cfg_for(max_epochs=12, schedule_epochs=10, plateau_stop=True), 1.0, 11),
        "epoch_cap": (cfg_for(max_epochs=2), 1.0, None),
        "diverged": (cfg_for(max_epochs=2), math.nan, None),
    }
    for want, (cfg, value, plateau) in cases.items():
        run = tmp_path / want
        out, _ = train(cfg, data, run, hook=by_epoch(lambda e, v=value: v))
        assert out.stopped_by == out.primary_stopped_by == want
        assert (out.plateau_epoch, out.primary_gpu_s) == (plateau, out.gpu_s)
        assert out.hfix_path is None and not (run / tl.HFIX_FILE).exists()
    # The four fields are defaulted: an 8-field construction (every Phase-2 caller) still works.
    old = tl.RunOutcome("epoch_cap", 3, 12, 2, 1.0, None, None, False)
    assert (old.plateau_epoch, old.primary_stopped_by, old.primary_gpu_s, old.hfix_path) == (
        None, None, None, None,
    )  # fmt: skip


def _flat(e):
    return 0.5  # e* = 1: at cap 12 (patience 8, W_ep 3) the plateau fires at max(9, 11) = 11


def _rising(e):
    return 1.0 / e  # improves every epoch: the plateau never fires


def _nan_at(at, then=_flat):
    return lambda e: math.nan if e == at else then(e)


@pytest.mark.parametrize(
    ("seed", "hfix", "value_at", "want"),
    [
        pytest.param(1, False, _flat, ("plateau", "plateau", 11), id="seed1-plateau"),
        pytest.param(2, False, _rising, ("epoch_cap", "epoch_cap", None), id="seed2-cap"),
        pytest.param(0, False, _flat, ("plateau", "plateau", 11), id="seed0-ladder3-no-hfix"),
        pytest.param(0, True, _flat, ("epoch_cap", "plateau", 11), id="seed0-hfix"),
        pytest.param(0, True, _rising, ("epoch_cap", "epoch_cap", None), id="seed0-hfix-never"),
        pytest.param(
            0, True, _nan_at(6), ("diverged", "diverged", None), id="seed0-hfix-diverge-before-ep"
        ),
        pytest.param(
            0, True, _nan_at(12), ("diverged", "plateau", 11), id="seed0-hfix-diverge-after-ep"
        ),
    ],
)
def test_primary_outcome_on_every_final(tiny, tmp_path, seed, hfix, value_at, want):
    """R-T12b (Task 15's ``cap`` contract): every P final reports its primary's stop. That
    covers seeds 1-2, a ladder-item-3 seed 0 without the continuation, seed 0 with it, whether
    the plateau fires or not, and a divergence before or after e_p. ``primary_stopped_by`` is
    never None; whenever it equals ``stopped_by``, ``primary_gpu_s == gpu_s`` exactly; otherwise
    the primary stopped at e_p and its GPU-s is row e_p's. ``hfix_path`` is set iff the
    continuation reached the cap."""
    cfg = grid_cfg("final", hfix=hfix, max_epochs=12, schedule_epochs=12, plateau_stop=True)
    cfg = dataclasses.replace(cfg, run=dataclasses.replace(cfg.run, seed=seed))
    out, _ = train(cfg, tiny_data(), tmp_path, hook=by_epoch(value_at))
    assert out.primary_stopped_by is not None
    assert (out.stopped_by, out.primary_stopped_by, out.plateau_epoch) == want
    if out.stopped_by == out.primary_stopped_by:
        assert out.primary_gpu_s == out.gpu_s
    else:
        rows = tl.CsvLog(tmp_path / tl.TRAIN_LOG, tl.TRAIN_LOG_COLUMNS).rows()
        assert out.primary_gpu_s == float(rows[out.plateau_epoch - 1]["gpu_s_cum"]) < out.gpu_s
    reached = hfix and out.stopped_by == "epoch_cap"
    assert out.hfix_path == (tmp_path / tl.HFIX_FILE if reached else None)
    assert (tmp_path / tl.HFIX_FILE).exists() == reached


def _prefix_weights(cfg, data, run_dir, epochs):
    """The weights of ``cfg``'s run at the end of epoch ``epochs``: the same config cut there
    (same streams, the same full-length LR and EMA schedule, the same scripted metric), read
    from that run's stopping checkpoint."""
    h = dataclasses.replace(cfg.horizon, max_epochs=epochs, plateau_stop=False, hfix=False)
    train(dataclasses.replace(cfg, horizon=h), data, run_dir, hook=by_epoch(hfix_val))
    return ckpt_weights(run_dir / "ckpt" / "last.pt")


def test_hfix_roles_and_files(tiny, tmp_path):
    """C §6 item 7 (G-6, G-7): seed 0 continues past its plateau to the cap. The plateau fires
    at e_p = max(e* + p, W_ep + p) = max(5 + 8, 3 + 8) = 13: a forced ``["plateau"]``
    checkpoint marks the run as continuing (``plateau_fired`` with no ``stop_epoch``), role
    ``final`` marks the decision, and the stopper freezes, so the 0.1 from epoch 20 is not an
    improvement. At the cap: primary.pt = e* (epoch 5), hfix.pt = the cap's weights."""
    cfg, data = hfix_cfg(), tiny_data()
    run = tmp_path / "run"
    out, arm = train(cfg, data, run, hook=by_epoch(hfix_val))
    assert (out.stopped_by, out.epochs_trained, out.steps, out.best_epoch) == (
        "epoch_cap", 50, 50 * SPE, 5,
    )  # fmt: skip
    rows = tl.CsvLog(run / "train_log.csv", tl.TRAIN_LOG_COLUMNS).rows()
    assert [int(r["epoch"]) for r in rows] == list(range(1, 51))
    assert (out.primary_stopped_by, out.plateau_epoch) == ("plateau", 13)
    assert out.primary_gpu_s == float(rows[12]["gpu_s_cum"]) < out.gpu_s
    assert (out.hfix_path, out.primary_path) == (run / tl.HFIX_FILE, run / "primary.pt")
    assert tl.HFIX_FILE == "hfix.pt"
    # Every epoch validates; after e_p nothing improves and the best epoch stays 5.
    assert [float(r["val_metric"]) for r in rows] == [hfix_val(e) for e in range(1, 51)]
    assert [r["improved"] for r in rows] == ["True"] * 5 + ["False"] * 45
    assert all(r["best_epoch"] == "5" for r in rows[4:])
    cks = [(c["epoch"], c["reasons"]) for c in events(run, "checkpoint")]
    assert cks == [(13, ["plateau"]), (50, ["stop"])]
    prev, last = (torch.load(run / "ckpt" / n, weights_only=False) for n in ("prev.pt", "last.pt"))
    assert prev["counters"]["epoch"] == 13 and prev["snapshot_cursor"] == 13 * SPE
    assert prev["primary"] == {"best_epoch": 5, "plateau_fired": True, "stop_epoch": None}
    assert last["primary"] == {"best_epoch": 5, "plateau_fired": True, "stop_epoch": 50}
    assert prev["stopper"] == last["stopper"]  # frozen at e_p
    # Weights: same format as primary.pt; e* for the primary, the cap for H_fix.
    epoch5 = _prefix_weights(cfg, data, tmp_path / "prefix", 5)
    primary = torch.load(run / "primary.pt", weights_only=True)
    hfix = torch.load(run / "hfix.pt", weights_only=True)
    assert weights_equal(primary, epoch5) and weights_equal(primary, prev["best_weights"])
    assert weights_equal(hfix, last["weights"]) and not weights_equal(hfix, primary)
    assert set(hfix) == set(primary) == set(arm.modules())
    # Roles: final at the decision (step 52, not a cadence step: embedded from epoch 13's
    # weights), then hfix at the cap (200) and primary at e* (20), both cadence steps: copies.
    assert stop_records(run) == [(52, ["final"]), (200, ["hfix"]), (20, ["primary"])]
    med = mediator_rows(run)
    enc = tj.JepaArm(cfg, data, device=CPU, fresh=False).encoder
    enc.load_state_dict(prev["weights"]["encoder"])
    snap = tl.take_snapshot(
        enc, data.train.values[:256], step=52, spe=SPE, roles=("final",),
        probe_set_hash="x", device=CPU,
    )  # fmt: skip
    (final,) = [r for r in med if r["roles"] == ["final"]]
    assert list(snap.sv_c) == pytest.approx(final["sv_c"], rel=1e-11)
    by_step = {r["step"]: r for r in med if CADENCE & set(r["roles"])}
    for r in med:
        if r["roles"] in (["hfix"], ["primary"]):
            assert {**r, "roles": by_step[r["step"]]["roles"]} == by_step[r["step"]]
    (stop,) = events(run, "stop")
    assert (stop["stopped_by"], stop["primary"], stop["primary_step"]) == ("epoch_cap", "best", 20)


def test_hfix_stop_replay_keeps_decision(tiny, monkeypatch, tmp_path):
    """M1 (C G-6) at e_p = 13 < cap 50: a crash in seed 0's stop phase, after the cap's stopping
    checkpoint, the stop records and hfix.pt, but before primary.pt. The replay restores
    ``plateau_fired``, so the rewind keeps the decision record (``final`` at 52) and drops only
    the stop phase's ``hfix`` (200) and ``primary`` (20). It appends those again, identically,
    with no second ``final``. primary.pt holds the checkpoint's best (e*) weights, hfix.pt the
    cap's, and the outcome is an uninterrupted run's (test_hfix_roles_and_files)."""
    cfg, data = hfix_cfg(), tiny_data()
    run = tmp_path / "run"
    with crash_before_primary(monkeypatch):
        train(cfg, data, run, hook=by_epoch(hfix_val))
    assert not (run / "primary.pt").exists()
    med = ("step", "roles", "sv", "sv_c", "rankme", "rankme_c")
    crashed = [[r[f] for f in med] for r in mediator_rows(run)]
    hfix0 = torch.load(run / tl.HFIX_FILE, weights_only=True)
    out, _ = train(cfg, data, run, hook=by_epoch(hfix_val))
    assert out.resumed and (out.stopped_by, out.epochs_trained, out.best_epoch) == (
        "epoch_cap", 50, 5,
    )  # fmt: skip
    assert (out.primary_stopped_by, out.plateau_epoch, out.hfix_path) == (
        "plateau", 13, run / tl.HFIX_FILE,
    )  # fmt: skip
    rows = tl.CsvLog(run / tl.TRAIN_LOG, tl.TRAIN_LOG_COLUMNS).rows()
    assert [int(r["epoch"]) for r in rows] == list(range(1, 51))
    assert out.primary_gpu_s == float(rows[12]["gpu_s_cum"])
    (resume,) = events(run, "resume")
    assert resume["epoch"] == 50 and resume["dropped_mediator_steps"] == [200, 20]
    (stop,) = events(run, "stop")
    assert (stop["stopped_by"], stop["replayed"], stop["ckpt_s"]) == ("epoch_cap", True, 0.0)
    cks = [(c["epoch"], c["reasons"]) for c in events(run, "checkpoint")]
    assert cks == [(13, ["plateau"]), (50, ["stop"])]  # the stop was not re-trained
    assert stop_records(run) == [(52, ["final"]), (200, ["hfix"]), (20, ["primary"])]
    assert [[r[f] for f in med] for r in mediator_rows(run)] == crashed
    last = torch.load(run / "ckpt" / "last.pt", weights_only=False)
    assert last["primary"] == {"best_epoch": 5, "plateau_fired": True, "stop_epoch": 50}
    primary = torch.load(run / "primary.pt", weights_only=True)
    hfix = torch.load(run / tl.HFIX_FILE, weights_only=True)
    assert weights_equal(primary, last["best_weights"])
    assert weights_equal(hfix, last["weights"]) and weights_equal(hfix, hfix0)


def test_rd_c2_hfix_divergence(tiny, monkeypatch, tmp_path):
    """RD-C2 (C G-2 (a)): seed 0 diverging after e_p (during the continuation) or before it (it
    never continues) leaves no ``hfix.pt`` and ``hfix_path`` None; the primary is unaffected,
    the e* weights. After e_p the primary's stop was the plateau at 13; before it, there is no
    plateau epoch and no ``["plateau"]`` checkpoint. The divergence is a validation NaN, and
    (M2) a train-step ``Diverged`` after e_p, which ends epoch 20 before its row."""
    cfg, data = hfix_cfg(), tiny_data()
    epoch5 = _prefix_weights(cfg, data, tmp_path / "prefix", 5)
    for at in (20, 10):
        run = tmp_path / f"diverge{at}"
        out, _ = train(cfg, data, run, hook=by_epoch(functools.partial(hfix_val, diverge_at=at)))
        assert (out.stopped_by, out.epochs_trained, out.best_epoch) == ("diverged", at, 5)
        assert weights_equal(torch.load(run / "primary.pt", weights_only=True), epoch5)
        assert not (run / tl.HFIX_FILE).exists() and out.hfix_path is None
        cks = [(c["epoch"], c["reasons"]) for c in events(run, "checkpoint")]
        if at > 13:
            rows = tl.CsvLog(run / "train_log.csv", tl.TRAIN_LOG_COLUMNS).rows()
            assert (out.primary_stopped_by, out.plateau_epoch) == ("plateau", 13)
            assert out.primary_gpu_s == float(rows[12]["gpu_s_cum"])
            assert cks == [(13, ["plateau"])]
            assert stop_records(run) == [(52, ["final"]), (20, ["primary"])]
        else:
            assert (out.primary_stopped_by, out.plateau_epoch) == ("diverged", None)
            assert out.primary_gpu_s == out.gpu_s and cks == []
            assert stop_records(run) == [(at * SPE, ["final"]), (20, ["primary"])]
    # M2: the real arm's NaN-loss path at step k = 77 (epoch 20's second step). The epoch never
    # reaches its row: epochs_trained 19, 77 steps done; the primary's stop is still the plateau.
    bad_k, poisoned = 19 * SPE + 1, {"on": False}
    real_loss = tj.jepa_per_sample_loss

    def loss(*a, **k):
        out = real_loss(*a, **k)
        return out * math.nan if poisoned["on"] else out

    def hook(arm):
        by_epoch(hfix_val)(arm)
        step = arm.train_step

        def poison(values, y, k):
            poisoned["on"] = k == bad_k
            return step(values, y, k)

        arm.train_step = poison

    monkeypatch.setattr(tj, "jepa_per_sample_loss", loss)
    run = tmp_path / "diverge-step"
    out, _ = train(cfg, data, run, hook=hook)
    assert (out.stopped_by, out.epochs_trained, out.steps, out.best_epoch) == (
        "diverged", 19, bad_k, 5,
    )  # fmt: skip
    rows = tl.CsvLog(run / tl.TRAIN_LOG, tl.TRAIN_LOG_COLUMNS).rows()
    assert [int(r["epoch"]) for r in rows] == list(range(1, 20))  # no row for epoch 20
    assert (out.primary_stopped_by, out.plateau_epoch) == ("plateau", 13)
    assert out.primary_gpu_s == float(rows[12]["gpu_s_cum"]) < out.gpu_s
    assert not (run / tl.HFIX_FILE).exists() and out.hfix_path is None
    assert weights_equal(torch.load(run / "primary.pt", weights_only=True), epoch5)
    (bad,) = events(run, "nonfinite")
    assert (bad["what"], bad["step"]) == ("train_loss", bad_k)
    assert [(c["epoch"], c["reasons"]) for c in events(run, "checkpoint")] == [(13, ["plateau"])]
    assert stop_records(run) == [(52, ["final"]), (20, ["primary"])]


def test_hfix_plateau_at_or_past_the_cap(tiny, monkeypatch, tmp_path):
    """C G-7's edge cases, at cap 12 (spe 4: patience 8, W_ep 3, floor 11). If the plateau never
    fires, the primary's stop is the cap (``epoch_cap``, no plateau epoch) and hfix.pt is still
    written. If e_p = cap (e* = 4: max(4 + 8, 11) = 12), both happen at that epoch: one
    ``["plateau", "stop"]`` checkpoint, ``primary_stopped_by`` plateau, ``stopped_by``
    epoch_cap. A crash after that checkpoint replays the stop only, and the rewind keeps the
    decision's ``final`` record while dropping the stop phase's ``hfix`` and ``primary``."""
    data = tiny_data()
    cfg = grid_cfg("final", hfix=True, max_epochs=12, schedule_epochs=12, plateau_stop=True)
    never = tmp_path / "never"
    out, _ = train(cfg, data, never, hook=by_epoch(lambda e: 1.0 / e))  # improves every epoch
    assert (out.stopped_by, out.primary_stopped_by, out.plateau_epoch, out.best_epoch) == (
        "epoch_cap", "epoch_cap", None, 12,
    )  # fmt: skip
    assert out.primary_gpu_s == out.gpu_s and out.hfix_path == never / tl.HFIX_FILE
    hfix = torch.load(never / tl.HFIX_FILE, weights_only=True)
    assert weights_equal(hfix, ckpt_weights(never / "ckpt" / "last.pt"))
    assert [(c["epoch"], c["reasons"]) for c in events(never, "checkpoint")] == [(12, ["stop"])]
    assert stop_records(never) == [(48, ["final"]), (48, ["hfix"]), (48, ["primary"])]

    at_cap = by_epoch(lambda e: 1.0 - 0.1 * min(e, 4))  # e* = 4, then flat
    ref, _ = train(cfg, data, tmp_path / "ref", hook=at_cap)
    with crash_before_primary(monkeypatch):
        train(cfg, data, tmp_path / "res", hook=at_cap)
    res, _ = train(cfg, data, tmp_path / "res", hook=at_cap)
    for o in (ref, res):
        assert (o.stopped_by, o.primary_stopped_by, o.plateau_epoch, o.best_epoch) == (
            "epoch_cap", "plateau", 12, 4,
        )  # fmt: skip
        assert o.primary_gpu_s == o.gpu_s  # row 12, the last one
    assert res.resumed and not ref.resumed
    cks = [(c["epoch"], c["reasons"]) for c in events(tmp_path / "res", "checkpoint")]
    assert cks == [(12, ["plateau", "stop"])]
    (resume,) = events(tmp_path / "res", "resume")
    assert resume["dropped_mediator_steps"] == [48, 16]  # hfix and primary; final@48 is kept
    assert stop_records(tmp_path / "res") == stop_records(tmp_path / "ref")
    assert stop_records(tmp_path / "ref") == [(48, ["final"]), (48, ["hfix"]), (16, ["primary"])]
    for name in ("primary.pt", "hfix.pt"):
        a = torch.load(tmp_path / "ref" / name, weights_only=True)
        assert weights_equal(a, torch.load(tmp_path / "res" / name, weights_only=True)), name
