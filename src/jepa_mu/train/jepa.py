"""Arm P: the JEPA objective, its optimizer step, validation and the step-0 mu record.

Spec: 02 §1.4 (loss A17-A19, masks A20, validation A22, predictor gain D6, step0_mu.json);
02 §1.10 (precision); digest 02 §1.4, G13, G21; plan rulings R3, R10.

The loss (02:80-95, pre-registered)
-----------------------------------
For a batch of B rows, with M_i the target tokens of row i and d = d_fam::

    L = (1/B) Σ_i (1/|M_i|) Σ_{t ∈ M_i} (1/d) ‖ĝ_t − LN(z_t)‖²        in fp32

``z`` is the EMA teacher's output on the *full* unmasked sequence (no gradient), and LN is
``F.layer_norm(z, (d,), eps=1e-5)`` with no affine parameters: normalizing the targets per token
keeps their scale fixed, so the online network cannot shrink the loss by shrinking the targets.
The per-dimension mean (1/d) makes the loss comparable across families of different widths.
The anchor/smoke rows (multiblock) have 4 target blocks: the predictor runs once per block with
the same context, and the row's loss is the mean of the 4 block losses. The union of the blocks
is never formed, as in I-JEPA.

How each family sees the context (01 §4.3, §5.2): B1 (ViT) drops the masked tokens, so its
encoder returns only the visible positions. A convolution or a token-mixing MLP needs the whole
lattice, so B2/B3 see the masked tokens replaced by a learned mask vector, and their outputs at
those filled positions are discarded before the predictor: the predictor must never read the
trunk's guess at a token it is asked to predict.

One optimizer step (02 §1.4 pseudo-code)
----------------------------------------
Masks for all 256 rows are drawn with **one** call on the stream-2 generator before any
micro-batch split (A20), so the micro-batch size can change neither the mask distribution nor
the generator's position. The teacher runs once on the full batch; each micro-batch loss is
scaled by its share of the batch before ``backward``, so the accumulated gradient is the
full-batch gradient. Then: a non-finite loss raises ``Diverged``; the global grad norm over the
online encoder and predictor is clipped at 1.0, and a non-finite norm raises ``Diverged`` before
``opt.step()`` (R10); then AdamW steps and the teacher moves by m_k (02 §1.4 EMA, horizon S =
spe × ``horizon.schedule_epochs``).

Precision. On CUDA the forward passes (teacher included) run under bf16 autocast; the loss and
target LayerNorm are computed in fp32 with autocast off. On the CPU, autocast is off: CPU bf16
autocast is not the GPU path anyway, and it costs 5-90x per forward on this machine (b1 forda
0.30 s -> 1.5 s, b2 forda 0.23 s -> 20 s), which would make every CPU rehearsal infeasible.
``JepaArm.autocast_dtype`` is the switch (None = off), so a test can still drive the autocast
path on a tiny model.

The step-0 mu record (02 §1.8, 02:276-302)
------------------------------------------
On a fresh start, after the gain and before step 0, ``write_step0_mu`` reads the run's predictor
W_p = W_out·W_in, puts it through the frozen mu predictor side at the cell's filed p_tgt, and
counts the unstable modes against the cell's filed data side, exactly as the P0 pipeline did per
draw. For the two smoke runs this checks the one real draw against the 64-draw filed range and
the smoke grid's class (zero / positive). It never re-seeds anything.

Debugging CLI (tests only; ``runner.run`` is the production entry, Task 14)::

    python -I -m jepa_mu.train.jepa --config PATH --run-dir DIR --data-root DIR --device cpu
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from jepa_mu.models.ema import EMATeacher, ema_momentum
from jepa_mu.models.encoders import build_encoder
from jepa_mu.models.predictors import apply_pred_init_gain, build_predictor, predictor_linear_path
from jepa_mu.models.recipes import load_recipe
from jepa_mu.mu.aggregate import unstable_count
from jepa_mu.mu.predictor_side import pred_side_from_matrices
from jepa_mu.runner.resolve import CONFIGS, ConfigError, repo_path
from jepa_mu.train.checkpoint import CheckpointCorrupt, IdentityMismatch
from jepa_mu.train.data import MaskIdx, TrainData, build_val_masks, mask_indices, val_masks_digest
from jepa_mu.train.loop import Diverged, StepOut
from jepa_mu.train.optim import build_adamw, total_steps
from jepa_mu.utils.hashing import canonical_json, sha256_file
from jepa_mu.utils.log import atomic_write_json, jsonable
from jepa_mu.utils.seeding import (
    CUBLAS_WORKSPACE_CONFIG,
    Arm,
    Stream,
    apply_process_flags,
    generator,
    init_seed,
    seed_library_globals,
)

if TYPE_CHECKING:
    from jepa_mu.runner.resolve import RunConfig

TARGET_LN_EPS = 1e-5  # 02:87-89
MU_ROOT = Path("prereg/mu-v1")
STEP0_MU = "step0_mu.json"
_AUTOCAST = {"bfloat16": torch.bfloat16}


# --------------------------------------------------------------------------- the objective


def _gather(x: Tensor, idx: Tensor) -> Tensor:
    """Rows ``x[b, idx[b, j], :]``: (B, T, d) and (B, k) -> (B, k, d)."""
    return x.gather(1, idx[..., None].expand(-1, -1, x.shape[-1]))


@torch.no_grad()
def teacher_targets(teacher: nn.Module, values: Tensor) -> Tensor:
    """``F.layer_norm(z.float(), (d,), eps=1e-5)`` of the teacher's full-sequence latents, no
    affine, no gradient. The teacher forward runs under the caller's autocast; the LayerNorm
    runs in fp32 with autocast off."""
    z = teacher(values)
    with torch.autocast(z.device.type, enabled=False):
        return F.layer_norm(z.float(), (z.shape[-1],), eps=TARGET_LN_EPS)


def jepa_per_sample_loss(
    encoder: nn.Module,
    predictor: nn.Module,
    targets: Tensor,
    values: Tensor,
    idx: MaskIdx,
    *,
    fill: bool,
) -> Tensor:
    """(B,) fp32: per row, (1/|M_i|) Σ_{t∈M_i} (1/d) ‖ĝ_t − tgt_t‖²; for several target blocks
    the mean of the block losses (one predictor pass per block, the context reused).

    ``fill`` (B2/B3): the encoder sees the mask-filled sequence and returns every position; the
    visible positions are gathered here, before the predictor. B1 (``fill=False``) returns the
    visible positions itself. ``targets`` is ``teacher_targets`` of the same rows.
    """
    h = encoder(values, idx.ctx)
    ctx = _gather(h, idx.ctx) if fill else h
    if ctx.shape[1] != idx.ctx.shape[1]:
        raise ValueError(f"context has {ctx.shape[1]} tokens, the mask {idx.ctx.shape[1]}; "
                         f"is fill={fill} right for this encoder?")  # fmt: skip
    blocks = []
    for tgt_idx in idx.tgt:
        pred = predictor(ctx, idx.ctx, tgt_idx)
        with torch.autocast(pred.device.type, enabled=False):
            err = (pred.float() - _gather(targets, tgt_idx).float()).pow(2)
            blocks.append(err.mean(dim=-1).mean(dim=-1))  # (1/d) over dims, (1/|M|) over tokens
    with torch.autocast(values.device.type, enabled=False):
        return torch.stack(blocks).mean(dim=0)


def _rows(idx: MaskIdx, a: int, b: int) -> MaskIdx:
    return MaskIdx(ctx=idx.ctx[a:b], tgt=tuple(t[a:b] for t in idx.tgt))


def _to(idx: MaskIdx, device: torch.device) -> MaskIdx:
    return MaskIdx(
        ctx=idx.ctx.to(device, non_blocking=True),
        tgt=tuple(t.to(device, non_blocking=True) for t in idx.tgt),
    )


# --------------------------------------------------------------------------- Arm P


class JepaArm:
    """Arm P for ``train.loop.run_training`` (implements ``ArmSpec``).

    Build order (02 §1.1 init procedure; ``ArmSpec`` construction rules): process flags; under
    ``torch.manual_seed(init_seed(cell, Arm.JEPA, seed))`` the encoder, then the predictor, on
    the CPU; the D6 gain iff ``fresh`` and ``run.pred_init_gain != 1.0``; ``seed_library_globals``;
    the EMA teacher (an exact copy); AdamW; the stream-2 mask generator; the validation masks.
    Nothing touches the device: the loop moves ``modules()`` after forking the loader workers.

    ``modules()`` = ``{"encoder", "predictor", "teacher"}`` (controller ruling: the analysis
    reads the online encoder under ``"encoder"``).
    """

    name = "jepa"
    metric_mode = "min"

    def __init__(
        self, cfg: RunConfig, data: TrainData, *, device: torch.device, fresh: bool
    ) -> None:
        apply_process_flags()
        if cfg.arm.name != "jepa":
            raise ValueError(f"JepaArm needs an Arm P config, got arm {cfg.arm.name!r}")
        if cfg.lr is None:  # a grid final's frozen layer (C G-11): runner.run merges the derived
            raise ConfigError("lr is null: the derived layer was not merged")
        if data.pool_slug != cfg.run.pool_slug or data.data_slug != cfg.run.dataset:
            raise ValueError(f"data ({data.pool_slug}, {data.data_slug}) is not the config's "
                             f"({cfg.run.pool_slug}, {cfg.run.dataset})")  # fmt: skip
        self.cfg, self.data, self.fresh = cfg, data, bool(fresh)
        self.device = torch.device(device)
        self.recipe = load_recipe(cfg.run.backbone, repo_path(CONFIGS / "backbones"))
        cell, seed = cfg.run.cell_int, cfg.run.seed
        torch.manual_seed(init_seed(cell, Arm.JEPA, seed))
        self.encoder = build_encoder(self.recipe, data.spec)
        self.predictor = build_predictor(self.recipe, data.spec.n_tokens)
        self.gain_applied = self.fresh and cfg.run.pred_init_gain != 1.0
        if self.gain_applied:
            apply_pred_init_gain(self.predictor, cfg.run.pred_init_gain)
        seed_library_globals(cell, Arm.JEPA, seed)
        self.teacher = EMATeacher(self.encoder)
        self.optimizer = build_adamw([self.encoder, self.predictor], cfg.lr, cfg.trainer)
        self._params = [p for m in (self.encoder, self.predictor) for p in m.parameters()]
        self.rng_mask = generator(cell, Arm.JEPA, seed, Stream.MASK)
        v = cfg.validation
        self.val_masks = build_val_masks(data.mask_spec, len(data.val), v.n_draws, v.seed_base,
                                         v.batch)  # fmt: skip
        self.val_masks_sha256 = val_masks_digest(self.val_masks)
        self.fill = self.recipe.trunk["kind"] != "vit"
        self.ema_steps = total_steps(data.spe, cfg.horizon.schedule_epochs)
        self.m0, self.m_end = float(self.recipe.ema["m0"]), float(self.recipe.ema["m_end"])
        on_cuda = self.device.type == "cuda"
        self.autocast_dtype = _AUTOCAST[cfg.precision.autocast_dtype] if on_cuda else None

    # ------------------------------------------------------------------ ArmSpec

    def modules(self) -> dict[str, nn.Module]:
        return {"encoder": self.encoder, "predictor": self.predictor, "teacher": self.teacher}

    def online_encoder(self) -> nn.Module:
        return self.encoder

    def _autocast(self) -> contextlib.AbstractContextManager:
        dtype = self.autocast_dtype
        return torch.autocast(self.device.type, dtype=dtype or torch.bfloat16,
                              enabled=dtype is not None)  # fmt: skip

    def train_step(self, values: Tensor, y: Tensor, k: int) -> StepOut:
        n, mb = values.shape[0], self.cfg.trainer.micro_batch
        idx = mask_indices(self.data.mask_spec, self.rng_mask, n)  # one call, all rows (A20)
        dev = self.device
        values, idx = values.to(dev, non_blocking=True), _to(idx, dev)
        self.encoder.train()
        self.predictor.train()
        with self._autocast():
            targets = teacher_targets(self.teacher, values)
        total = torch.zeros((), dtype=torch.float32, device=dev)
        for a in range(0, n, mb):
            b = min(a + mb, n)
            with self._autocast():
                per = jepa_per_sample_loss(self.encoder, self.predictor, targets[a:b],
                                           values[a:b], _rows(idx, a, b), fill=self.fill)  # fmt: skip
            part = per.mean() * ((b - a) / n)  # each micro-loss weighted by its share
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
        self.teacher.update(self.encoder, ema_momentum(k, self.ema_steps, self.m0, self.m_end))
        return StepOut(loss=loss, grad_norm=norm, n_samples=n)

    @torch.no_grad()
    def validate(self, on_batch: Callable[[], None]) -> float:
        """Mean over the fixed draws of the mean per-sample loss over the full validation split
        (02:173-188, A22): eval mode, the current teacher once per batch for every draw.
        ``on_batch()`` runs after each validation batch (the loop's heartbeat, K17)."""
        modes = [(m, m.training) for m in (self.encoder, self.predictor)]
        self.encoder.eval()
        self.predictor.eval()
        try:
            val, bs = self.data.val, self.cfg.validation.batch
            draws = self.val_masks.draws
            sums = torch.zeros(len(draws), dtype=torch.float64, device=self.device)
            for j, a in enumerate(range(0, len(val), bs)):
                v = val.values[a : a + bs].to(self.device, non_blocking=True)
                with self._autocast():
                    targets = teacher_targets(self.teacher, v)
                    for d, batches in enumerate(draws):
                        idx = _to(batches[j], self.device)
                        per = jepa_per_sample_loss(self.encoder, self.predictor, targets, v, idx,
                                                   fill=self.fill)  # fmt: skip
                        sums[d] += per.double().sum()
                on_batch()
            per_draw = (sums / len(val)).tolist()
            return math.fsum(per_draw) / len(per_draw)
        finally:
            for m, training in modes:
                m.train(training)

    def extra_state(self) -> dict:
        return {"mask_rng": self.rng_mask.bit_generator.state}

    def load_extra_state(self, d: dict) -> None:
        if self.fresh:
            raise RuntimeError("JepaArm was built fresh (gain applied) but the run is resuming; "
                               "build it with fresh=not has_checkpoint(run_dir)")  # fmt: skip
        if set(d) != {"mask_rng"}:
            raise CheckpointCorrupt(f"Arm P extra state keys {sorted(d)} != ['mask_rng']")
        self.rng_mask.bit_generator.state = d["mask_rng"]

    def fresh_start(self, run_dir: Path) -> dict:
        if not self.fresh:
            raise RuntimeError("JepaArm was built for a resume (fresh=False) but the run has no "
                               "checkpoint, so its gain would be missing")  # fmt: skip
        sha = write_step0_mu(self, self.cfg, run_dir)  # every fresh Arm P run (02 §1.8)
        return {"pred_init_gain_applied": self.gain_applied, "step0_mu_sha256": sha}


# --------------------------------------------------------------------------- step-0 mu


def write_step0_mu(arm: JepaArm, cfg: RunConfig, run_dir: Path, mu_root: Path = MU_ROOT) -> str:
    """Write ``run_dir/step0_mu.json`` for the arm's step-0 predictor; return its sha256.

    Per-draw definitions are the frozen aggregate's (digest 02 G21): ``unstable_count`` =
    #{(k, l) : r_k·t_l > 1}; ``frac_unstable`` = count / (#r · #valid t); ``mu_max`` =
    r_max · max(valid t); ``n_excluded_pred`` = predictor modes excluded by D7. ``r`` (``r_modes``),
    ``p_tgt`` and the filed 64-draw range come from ``cells/<run.mu_cell>.json``. ``setting_class``
    is the smoke grid's class for (cell dataset, gain), None off the grid; ``class_agrees`` =
    ``(count > 0) == (class == "positive")``. A relative ``mu_root`` is the repository's.
    """
    mu_root = repo_path(mu_root)
    cell = json.loads((mu_root / "cells" / f"{cfg.run.mu_cell}.json").read_text("utf-8"))
    gain = cfg.run.pred_init_gain
    if float(cell["pred_init_gain"]) != gain:
        raise ValueError(f"{cfg.run.mu_cell} was filed at gain {cell['pred_init_gain']}, the run "
                         f"uses {gain}")  # fmt: skip
    ps = pred_side_from_matrices(predictor_linear_path(arm.predictor)[None], cell["p_tgt"])
    r = np.asarray(cell["r_modes"], dtype=np.float64)
    t = ps.t[0]
    t_valid = t[~np.isnan(t)]
    if t_valid.size == 0:
        raise ValueError(f"{cfg.run.run_id}: all {t.size} predictor modes are excluded (D7) at "
                         f"step 0, so the step-0 mu record has no modes to count")  # fmt: skip
    count = unstable_count(r, t)
    smoke = json.loads((mu_root / "smoke_pair.json").read_text("utf-8"))
    slug = cfg.run.mu_cell.split("__")[0]
    grid = [g for g in smoke["grid"] if g["slug"] == slug and float(g["gain"]) == gain]
    if len(grid) > 1:
        raise ValueError(f"smoke grid has {len(grid)} entries for ({slug}, {gain})")
    if not grid and cfg.run.kind == "smoke":
        raise ValueError(f"smoke run {cfg.run.run_id}: no smoke-grid entry for ({slug}, {gain})")
    klass = grid[0]["class"] if grid else None
    record = {
        "run_id": cfg.run.run_id,
        "cell_id": cfg.run.mu_cell,
        "pred_init_gain": gain,
        "unstable_count": int(count),
        "frac_unstable": count / (r.size * t_valid.size),
        "mu_max": float(r.max() * t_valid.max()),
        "n_excluded_pred": int(ps.n_excluded[0]),
        "filed_unstable_count_min": int(cell["unstable_count_min"]),
        "filed_unstable_count_max": int(cell["unstable_count_max"]),
        "setting_class": klass,
        "class_agrees": None if klass is None else (count > 0) == (klass == "positive"),
    }
    path = Path(run_dir) / STEP0_MU
    atomic_write_json(path, record)
    return sha256_file(path)


# --------------------------------------------------------------------------- debugging CLI


def _git_head() -> str:
    try:
        r = subprocess.run(["git", "-C", str(repo_path(".")), "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=30, check=False)  # fmt: skip
    except OSError:
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def main(argv: Sequence[str] | None = None) -> int:
    """Train one Arm P config (fresh or resumed); print the ``RunOutcome`` as one JSON line.

    Exit codes follow R17 where they apply: 0 finished (including ``diverged``), 2 usage or
    config error, 4 identity refusal, 6 checkpoint corrupt.
    """
    from jepa_mu.runner.resolve import ConfigError, read_run_config
    from jepa_mu.train.data import load_train_data
    from jepa_mu.train.loop import has_checkpoint, make_identity, run_training

    ap = argparse.ArgumentParser(prog="python -I -m jepa_mu.train.jepa", description=main.__doc__)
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
        print(f"jepa: {e}", file=sys.stderr)
        return 2
    data = load_train_data(cfg.run.pool_slug, cfg.run.dataset, args.data_root)
    run_dir = args.run_dir
    arm = JepaArm(cfg, data, device=device, fresh=not has_checkpoint(run_dir))
    identity = make_identity(cfg, args.config, val_masks_sha256=arm.val_masks_sha256,
                             code_commit=_git_head())  # fmt: skip
    try:
        out = run_training(cfg, run_dir, arm, data, device=device, identity=identity,
                           beat=lambda fields: None)  # fmt: skip
    except IdentityMismatch as e:
        print(f"jepa: {e}", file=sys.stderr)
        return 4
    except CheckpointCorrupt as e:
        print(f"jepa: {e}", file=sys.stderr)
        return 6
    sys.stdout.write(canonical_json(jsonable(dataclasses.asdict(out))) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
