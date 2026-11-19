"""Arm S: the matched supervised baseline (same encoder, a linear head, cross-entropy).

Spec: 02 §1.5 (Arm S), §1.7 (plateau mirror, compute cap, hard ceiling), §1.10 (precision);
digest 02 §1.5, G5, G10, G14; plan rulings R3, R10, R11, R12.

Why this arm exists
-------------------
Arm S answers "what would the same network learn from the labels alone, for comparable
compute?". Everything that is not the objective is held fixed against Arm P: the same family
encoder (the gate-1-frozen recipe, the same tokenized inputs), the same AdamW, weight decay,
clip, batch and warmup-cosine, the same data order mechanism, the same loop. The only changes are
the ones the objective forces:

* a head ``nn.Linear(d_fam, n_classes)`` on the mean over tokens of the encoder's final
  feature map (the same pooling the probes read, ``eval.features.encode_pooled``), torch's
  default init;
* plain cross-entropy ``F.cross_entropy(logits.float(), y)``: no label smoothing, no
  augmentation, no masks, no predictor, no EMA teacher;
* validation is top-1 accuracy on the full validation split, and the plateau rule is the
  mirror of Arm P's: ``max`` mode, a strict 0.1 % relative improvement (02:200-201).

At evaluation the head is discarded and the probes refit on the frozen trunk, exactly as for
Arm P (02:58-66); this module only trains.

Seeds (R3). The weights are built on the CPU under ``torch.manual_seed(init_seed(cell,
Arm.SUP, seed))``: the encoder first, then the head. Arm S keys on its own arm id, so its init is
independent of Arm P's for the same cell and seed (02:562-563). The data order is the loop's
stream-1 generator for the run's own key, exactly as for Arm P.

What the loop does for Arm S (``train.loop``)
---------------------------------------------
The loop owns the stopping rules, so this module repeats none of them. At every epoch boundary
it asks, in this order (R11, G14): the plateau rule (when ``horizon.plateau_stop``), then the
compute cap (when ``compute_cap_gpu_s`` is set: ``stopping.compute_cap_stop`` on the cumulative
GPU-seconds, which stops at the boundary nearest the cap predicted from the running mean epoch
time; an S sweep point instead stops at the first boundary with ``cum >= cap / 4``,
``stopping.s_sweep_truncated``, plan R3), then the ceiling ``horizon.max_epochs``
(``stopped_by "hard_ceiling"``). The LR schedule
has length ``horizon.schedule_epochs``, which the Arm S configs set to the slot's Arm P epoch
cap; past it every step runs at eta_min (``optim.lr_at``).

The ceiling, and why this arm checks it (02:349-350, R12). With a compute cap (the grid's final
S runs, Phase 3) S is a runaway-guarded run: its ceiling is ``hard_ceiling_epochs(P cap)`` =
3 x ``schedule_epochs``, which should never bind. The config must state that value as
``horizon.max_epochs``, and ``SupArm`` refuses one that does not, rather than overriding it:
what runs is what the config file says. Without a compute cap (the P1 S pilots) the ceiling is
whatever ``max_epochs`` the config states; ruling R12 makes it the slot's P cap, equal to the
cosine length.

Precision (G10). On CUDA the forward pass runs under the training bf16 autocast and the loss is
computed in fp32 outside it; validation runs under the same autocast, the mirror of Arm P's. On
the CPU autocast is off, for the reason ``train.jepa`` gives (CPU bf16 is not the GPU path and is
many times slower). ``SupArm.autocast_dtype`` is the switch, so a test can drive the autocast
path on a tiny model.

Debugging CLI (tests only; ``runner.run`` is the production entry, Task 14)::

    python -I -m jepa_mu.train.supervised --config PATH --run-dir DIR --data-root DIR --device cpu
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import math
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from jepa_mu.models.encoders import build_encoder
from jepa_mu.models.recipes import load_recipe
from jepa_mu.runner.resolve import CONFIGS, ConfigError, repo_path
from jepa_mu.train.checkpoint import CheckpointCorrupt
from jepa_mu.train.loop import Diverged, StepOut
from jepa_mu.train.optim import build_adamw
from jepa_mu.train.stopping import hard_ceiling_epochs
from jepa_mu.utils.hashing import canonical_json
from jepa_mu.utils.log import jsonable
from jepa_mu.utils.seeding import (
    CUBLAS_WORKSPACE_CONFIG,
    Arm,
    apply_process_flags,
    init_seed,
    seed_library_globals,
)

if TYPE_CHECKING:
    from jepa_mu.runner.resolve import RunConfig
    from jepa_mu.train.data import SplitTensors, TrainData
    from jepa_mu.train.loop import RunOutcome

_AUTOCAST = {"bfloat16": torch.bfloat16}  # PrecisionCfg admits only bfloat16
NO_STEP0_FLAGS = {"pred_init_gain_applied": False, "step0_mu_sha256": None}
"""Arm S's checkpoint flags: no predictor, so no gain and no step-0 mu record (02 §1.8)."""


def _autocast(device: torch.device, dtype: torch.dtype | None) -> contextlib.AbstractContextManager:
    return torch.autocast(device.type, dtype=dtype or torch.bfloat16, enabled=dtype is not None)


# --------------------------------------------------------------------------- the network


class SupervisedNet(nn.Module):
    """``head(encoder(values).mean(1))``: logits (B, n_classes) from the mean over tokens of the
    encoder's final feature map. ``head`` is ``nn.Linear(d_fam, n_classes)`` with torch's default
    init, built after the encoder, so it draws from the init stream right after it."""

    def __init__(self, encoder: nn.Module, d_fam: int, n_classes: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(d_fam, n_classes)

    def forward(self, values: Tensor) -> Tensor:
        return self.head(self.encoder(values).mean(1))


@torch.no_grad()
def val_top1(
    net: SupervisedNet,
    val: SplitTensors,
    *,
    device: torch.device,
    batch: int = 256,
    autocast_dtype: torch.dtype | None | Literal["auto"] = "auto",
    on_batch: Callable[[], None] | None = None,
) -> float:
    """Top-1 accuracy over the whole split: the integer count of ``argmax(logits) == y``
    divided by ``len(val)``, so it is exactly k / n and does not depend on ``batch``.

    Eval mode during the pass; every module's own mode is restored afterwards. ``autocast_dtype``
    is the training autocast (G10): ``"auto"`` means bf16 on CUDA and off elsewhere, which is
    what ``SupArm`` trains with; ``None`` forces fp32. ``on_batch`` is called once after each
    batch (the loop's throttled beat, 06 §1.6 K17: a long validation must not look like a hang).

    NaN if any logit of any batch is non-finite. ``argmax`` returns a NaN's index, so NaN logits
    would otherwise yield a finite top-1, and the loop's non-finite-validation rule (stop with
    ``diverged``, 02:572-576) could never fire for Arm S.
    """
    device = torch.device(device)
    if isinstance(autocast_dtype, str):
        if autocast_dtype != "auto":
            raise ValueError(f"autocast_dtype {autocast_dtype!r}: want a dtype, None or 'auto'")
        autocast_dtype = torch.bfloat16 if device.type == "cuda" else None
    n = len(val)
    if n == 0:
        raise ValueError("val_top1 of an empty split")
    modes = [(m, m.training) for m in net.modules()]
    net.eval()
    try:
        correct = torch.zeros((), dtype=torch.int64, device=device)
        nonfinite = torch.zeros((), dtype=torch.bool, device=device)
        for a in range(0, n, batch):
            v = val.values[a : a + batch].to(device, non_blocking=True)
            y = val.y[a : a + batch].to(device, non_blocking=True)
            with _autocast(device, autocast_dtype):
                logits = net(v)
            nonfinite |= ~torch.isfinite(logits).all()
            correct += (logits.argmax(dim=1) == y).sum()
            if on_batch is not None:
                on_batch()
        if bool(nonfinite):  # host syncs at the end only, not per batch
            return math.nan
        return int(correct) / n
    finally:
        for m, training in modes:
            m.train(training)


# --------------------------------------------------------------------------- Arm S


def _check_config(cfg: RunConfig, data: TrainData) -> None:
    """Refuse a config Arm S cannot run as registered (see the module docstring)."""
    if cfg.arm.name != "sup":
        raise ValueError(f"SupArm needs an Arm S config, got arm {cfg.arm.name!r}")
    if cfg.lr is None:  # an S final's frozen layer (C G-11): runner.run merges the derived one
        raise ConfigError("lr is null: the derived layer was not merged")
    if cfg.arm.mediators:
        raise ValueError("Arm S takes no mediator snapshots: arm.mediators must be false "
                         "(configs/arms/sup.yaml; its mediator results are NaN, 05:1001-1004)")  # fmt: skip
    if cfg.run.pred_init_gain != 1.0:
        raise ValueError(f"Arm S has no predictor; run.pred_init_gain must be 1.0, got "
                         f"{cfg.run.pred_init_gain}")  # fmt: skip
    if data.pool_slug != cfg.run.pool_slug or data.data_slug != cfg.run.dataset:
        raise ValueError(f"data ({data.pool_slug}, {data.data_slug}) is not the config's "
                         f"({cfg.run.pool_slug}, {cfg.run.dataset})")  # fmt: skip
    if data.n_classes != cfg.dataset.n_classes:
        raise ValueError(f"data has {data.n_classes} classes, dataset.n_classes says "
                         f"{cfg.dataset.n_classes}")  # fmt: skip
    cap, h = cfg.compute_cap_gpu_s, cfg.horizon
    if cap is not None:
        if not cap > 0:
            raise ValueError(f"compute_cap_gpu_s must be > 0 GPU-seconds, got {cap}")
        ceiling = hard_ceiling_epochs(h.schedule_epochs)
        if h.max_epochs != ceiling:
            raise ValueError(
                f"a compute-capped Arm S run stops at the hard ceiling 3 x the P cap "
                f"(schedule_epochs {h.schedule_epochs}) = {ceiling} epochs (02:349-350), but "
                f"horizon.max_epochs is {h.max_epochs}"
            )


class SupArm:
    """Arm S for ``train.loop.run_training`` (implements ``ArmSpec``).

    Build order (``ArmSpec`` construction rules): process flags; under
    ``torch.manual_seed(init_seed(cell, Arm.SUP, seed))`` the encoder, then the head, on the CPU;
    ``seed_library_globals``; AdamW over encoder + head. Nothing touches the device: the loop
    moves ``modules()`` after forking the loader workers. ``modules()`` = ``{"encoder",
    "head"}``; the analysis reads the trunk under ``"encoder"``, as for Arm P.

    ``fresh`` changes nothing in the build (there is no gain to apply), but the arm keeps the
    contract Arm P enforces: ``fresh_start`` refuses an arm built for a resume and
    ``load_extra_state`` one built fresh, so a runner that gets ``fresh`` wrong fails on both arms.
    """

    name = "sup"
    metric_mode = "max"
    val_masks_sha256 = None  # Arm S validates without masks (Identity.val_masks_sha256)

    def __init__(
        self, cfg: RunConfig, data: TrainData, *, device: torch.device, fresh: bool
    ) -> None:
        apply_process_flags()
        _check_config(cfg, data)
        self.cfg, self.data, self.fresh = cfg, data, bool(fresh)
        self.device = torch.device(device)
        recipe = load_recipe(cfg.run.backbone, repo_path(CONFIGS / "backbones"))
        cell, seed = cfg.run.cell_int, cfg.run.seed
        torch.manual_seed(init_seed(cell, Arm.SUP, seed))
        self.net = SupervisedNet(build_encoder(recipe, data.spec), recipe.d_fam, data.n_classes)
        self.encoder, self.head = self.net.encoder, self.net.head
        seed_library_globals(cell, Arm.SUP, seed)
        self.optimizer = build_adamw([self.encoder, self.head], cfg.lr, cfg.trainer)
        self._params = list(self.net.parameters())  # the clip's global norm: encoder + head
        on_cuda = self.device.type == "cuda"
        self.autocast_dtype = _AUTOCAST[cfg.precision.autocast_dtype] if on_cuda else None

    # ------------------------------------------------------------------ ArmSpec

    def modules(self) -> dict[str, nn.Module]:
        return {"encoder": self.encoder, "head": self.head}

    def online_encoder(self) -> nn.Module:
        return self.encoder

    def train_step(self, values: Tensor, y: Tensor, k: int) -> StepOut:
        """One optimizer step on the batch: micro-batches of ``trainer.micro_batch`` rows, each
        loss weighted by its share of the batch so the accumulated gradient is the full-batch
        gradient; ``Diverged`` on a non-finite loss or global grad norm, before ``opt.step()``
        (R10); clip at ``trainer.grad_clip`` over encoder + head."""
        n, mb, dev = values.shape[0], self.cfg.trainer.micro_batch, self.device
        values, y = values.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        self.net.train()
        total = torch.zeros((), dtype=torch.float32, device=dev)
        for a in range(0, n, mb):
            b = min(a + mb, n)
            with _autocast(dev, self.autocast_dtype):
                logits = self.net(values[a:b])
            part = F.cross_entropy(logits.float(), y[a:b]) * ((b - a) / n)  # fp32, no autocast
            part.backward()
            total += part.detach()
        loss = float(total)
        if not math.isfinite(loss):
            raise Diverged("train_loss", k, loss)
        norm = float(torch.nn.utils.clip_grad_norm_(self._params, self.cfg.trainer.grad_clip))
        if not math.isfinite(norm):
            raise Diverged("grad_norm", k, norm)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return StepOut(loss=loss, grad_norm=norm, n_samples=n)

    def validate(self, on_batch: Callable[[], None]) -> float:
        """Top-1 on the full validation split under the training autocast (G10), calling
        ``on_batch`` (the loop's throttled beat, K17) once per validation batch."""
        return val_top1(self.net, self.data.val, device=self.device,
                        batch=self.cfg.validation.batch, autocast_dtype=self.autocast_dtype,
                        on_batch=on_batch)  # fmt: skip

    def extra_state(self) -> dict:
        return {}  # no arm-private generator: Arm S draws no masks

    def load_extra_state(self, d: dict) -> None:
        if self.fresh:
            raise RuntimeError("SupArm was built fresh but the run is resuming; build it with "
                               "fresh=not has_checkpoint(run_dir)")  # fmt: skip
        if d != {}:
            raise CheckpointCorrupt(f"Arm S has no extra state, the checkpoint has {sorted(d)}")

    def fresh_start(self, run_dir: Path) -> dict:
        """Nothing to write: Arm S has no predictor, so no step-0 mu record (02 §1.8)."""
        if not self.fresh:
            raise RuntimeError("SupArm was built for a resume (fresh=False) but the run has no "
                               "checkpoint; build it with fresh=not has_checkpoint(run_dir)")  # fmt: skip
        return dict(NO_STEP0_FLAGS)


# --------------------------------------------------------------------------- summary


def sup_summary_fields(outcome: RunOutcome, cfg: RunConfig) -> dict:
    """The Arm S fields of ``train_summary.json`` (05:437-444; ``runner.run`` merges them).

    ``plateau_epoch``: the epoch at whose end the plateau rule fired, else None (the meaning of
    ``RunOutcome.plateau_epoch``, plan R8; this key is merged after it).
    ``share_of_ceiling`` = stop epoch / ``horizon.max_epochs`` (the share of its ceiling the run
    used; gate 3 projects Arm S's cost from it). The stop epoch is ``outcome.epochs_trained``,
    the epoch boundaries reached. None when the config states no epoch ceiling (a
    ``max_steps``-only horizon), where the share is undefined.
    ``cap_residual_s`` = ``gpu_s - compute_cap_gpu_s`` (99 §7 item 15: G_e - cap_S), how far the
    stop boundary landed from cap_S (the nearest-boundary rule keeps it within half an epoch for
    a final; a sweep point stops near cap_S / 4). None without a compute cap.
    """
    if cfg.arm.name != "sup":
        raise ValueError(f"sup_summary_fields reads an Arm S run, got arm {cfg.arm.name!r}")
    ceiling, cap = cfg.horizon.max_epochs, cfg.compute_cap_gpu_s
    return {
        "plateau_epoch": outcome.epochs_trained if outcome.stopped_by == "plateau" else None,
        "share_of_ceiling": None if ceiling is None else outcome.epochs_trained / ceiling,
        "cap_residual_s": None if cap is None else outcome.gpu_s - cap,
    }


# --------------------------------------------------------------------------- debugging CLI


def main(argv: Sequence[str] | None = None) -> int:
    """Train one Arm S config (fresh or resumed); print the ``RunOutcome`` as one JSON line.

    Exit codes follow R17 where they apply: 0 finished (including ``diverged``), 2 usage or
    config error, 4 identity refusal, 6 checkpoint corrupt.
    """
    from jepa_mu.runner.resolve import ConfigError, read_run_config
    from jepa_mu.train.checkpoint import IdentityMismatch
    from jepa_mu.train.data import load_train_data
    from jepa_mu.train.jepa import _git_head  # the one HEAD lookup of the debugging CLIs
    from jepa_mu.train.loop import has_checkpoint, make_identity, run_training

    ap = argparse.ArgumentParser(prog="python -I -m jepa_mu.train.supervised",
                                 description=main.__doc__)  # fmt: skip
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    # cuBLAS reads this when CUDA initializes, which has not happened yet in this process.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE_CONFIG)
    device = torch.device(args.device)
    try:
        cfg = read_run_config(args.config)
    except (ConfigError, OSError) as e:
        print(f"supervised: {e}", file=sys.stderr)
        return 2
    data = load_train_data(cfg.run.pool_slug, cfg.run.dataset, args.data_root)
    run_dir = args.run_dir
    try:
        arm = SupArm(cfg, data, device=device, fresh=not has_checkpoint(run_dir))
    except ValueError as e:
        print(f"supervised: {e}", file=sys.stderr)
        return 2
    identity = make_identity(cfg, args.config, val_masks_sha256=arm.val_masks_sha256,
                             code_commit=_git_head())  # fmt: skip
    try:
        out = run_training(cfg, run_dir, arm, data, device=device, identity=identity,
                           beat=lambda fields: None)  # fmt: skip
    except IdentityMismatch as e:
        print(f"supervised: {e}", file=sys.stderr)
        return 4
    except CheckpointCorrupt as e:
        print(f"supervised: {e}", file=sys.stderr)
        return 6
    sys.stdout.write(canonical_json(jsonable(dataclasses.asdict(out))) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
