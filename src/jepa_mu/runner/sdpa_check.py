"""``runner.sdpa_check``: is attention forward+backward BITWISE reproducible at every model shape
a phase trains? (Task X100; 06 §7.2; the measurement it promotes:
``results/determinism/2026-11-21-sdpa-cuda/``.)

Why this exists
---------------
Training calls ``torch.use_deterministic_algorithms(True, warn_only=True)``
(``jepa_mu.utils.seeding.apply_process_flags``), yet on CUDA PyTorch warns "Flash Attention
defaults to a non-deterministic algorithm" during the SDPA backward (``train.loop`` records it as
a ``determinism_warning`` event of class ``attention_kernel``). With ``warn_only=True`` the fused
backward really does take its non-deterministic path. Whether that path ever produces a different
bit pattern at *our* shapes is an empirical question: the backward reorders an accumulation over
key blocks, and at ≤ 64 tokens every sequence is one key block, so there may be nothing to
reorder. The warning cannot tell; this check measures it. The phase smoke (``runner.smoke``) runs
it once on CUDA for the phase's shapes, and an attention-kernel warning is a shape error only when
this check did not pass for the shape (06 §7.2). Any other determinism warning stays an error.

What one "shape" is
-------------------
Every distinct (dataset, pool row, backbone, trainable arm) among the grid's committed run configs
``configs/runs/{phase}-*.yaml`` (``--phase``, repeatable; by default every grid phase, P2-P6),
kinds sweep / final / anchor, arms jepa and sup (rand trains nothing), each read and type-checked
by the repo's own resolver (``jepa_mu.runner.resolve.read_run_config``). The trainer batch /
micro-batch / precision come from those configs; ``results/cells.csv`` is read only as a
cross-check, on the selected datasets' rows. Configs that differ in batch, micro-batch, precision
or predictor gain are separate variants (``__v0``, ``__v1``). An Arm S shape whose network has no
SDPA call (B2 conv, B3 mixer) is listed as skipped: it exercises no attention. P1 has no grid kind
and P7 trains nothing, so neither is a phase here.

What one measurement is, per shape, mirroring ``train.jepa.JepaArm`` / ``train.supervised.SupArm``
-----------------------------------------------------------------------------------------------
* ``apply_process_flags()`` (deterministic algorithms warn-only, cudnn.benchmark off, TF32 off);
  ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` set before torch is imported, as ``runner.run`` does
  (:func:`run_cli` calls ``runner.run.set_process_env``).
* The real modules, built in training's order and seeds: ``torch.manual_seed(init_seed(cell, arm,
  seed))``, encoder, predictor (Arm P) or linear head (Arm S), ``seed_library_globals``, the EMA
  teacher (Arm P), then ``.to(device)`` in fp32.
* A fixed random batch at the real token geometry (B = trainer.batch, T, D_max; zero beyond each
  token's width), and for Arm P the run's real first mask draw (``train.data.mask_indices`` on the
  run's stream-2 generator, one call for all B rows, as A20 requires).
* One train-step forward+backward exactly as ``train_step`` does it, minus clip / AdamW / EMA:
  the teacher once on the full batch under the training autocast (bf16 on CUDA, off on CPU), then
  per micro-batch ``jepa_per_sample_loss`` (the real objective) or cross-entropy, scaled by its
  share, ``backward``. Gradients are reset to None before every pass, so every pass starts from
  identical weights (checked by hashing every weight before and after) and identical inputs.
* sha256 of the loss, the teacher targets and every parameter gradient (raw bytes). A shape is
  ``bitwise_ok`` iff all ``--repeats`` passes give one combined digest.

Extra evidence, per shape
-------------------------
* A probe pass before the repeats (not counted in ``bitwise_ok``) under the torch profiler (CPU
  activity only: it records the aten op names, forward and backward, so which SDPA kernel ran is
  observed, not inferred) and with ``F.scaled_dot_product_attention`` wrapped to record every
  call's shape, dtype and ``torch._fused_sdp_choice`` backend. The hashed repeats run unwrapped
  and unprofiled.
* An isolated SDPA test per distinct grad-carrying SDPA call signature: random q/k/v in the
  Attention module's own (B, L, 3, H, E) -> permute layout and dtype, a fixed upstream gradient in
  the layout ``out.transpose(1, 2).reshape`` hands back, repeated forward+backward, hashed. If the
  model-level test differs, this separates attention from everything else (gather / index
  backward, matmuls, convs). A shape passes only if both tests are bitwise ok.
* Every warning raised (``catch_warnings(record=True)``, ``simplefilter("always")``), distinct
  messages with counts. Caveat: C++ ``TORCH_WARN_ONCE`` warnings fire once per *process*, so a
  shape after the first may show none even when the same kernel ran; use ``--only`` to run one
  shape per process when the per-shape warning set matters.

CUDA is the measurement; the CPU is plumbing only
-------------------------------------------------
On ``--device cpu`` the same code runs on the CPU, where torch's SDPA is a different kernel
(``_scaled_dot_product_flash_attention_for_cpu`` and its backward) with no warn-only message. A
CPU pass therefore says nothing about the CUDA kernels the grid trains with: it checks that the
harness runs, hashes and reports (the tests in ``tests/runner/test_runner_sdpa_check.py`` run it
there), never the reproducibility claim. The smoke runs the check on CUDA only.

How it runs
-----------
The smoke's child::

    uv run --frozen --offline --no-sync python -I -B -m jepa_mu.runner.sdpa_check \\
        --device cuda --phase p5 --repeats 10 --out <runs root>/sdpa-bitwise/result.json

By hand, ``tools/sdpa_bitwise.py`` (the same options, plus ``--i-confirm-gpu`` on CUDA). ``-B``
because the check can run beside a live checkout: it must never write bytecode into ``src/``.
This module imports no torch at import time; :func:`run_cli` sets the process environment first.

Exit code: 0 every shape bitwise ok, 1 any shape differs, 2 on any error. The result JSON is
written in every case (``fatal_error`` set when the check could not run at all), except a usage
error: argparse exits 2 before anything is written (an unknown device or phase, ``--phase p1``
included, ``--repeats`` below 2, a bad ``--batch`` or ``--arms``). The ``results/cells.csv``
cross-check gives notes only: a missing file or column is one note, never an error.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import fnmatch
import gc
import hashlib
import json
import os
import sys
import time
import traceback
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from jepa_mu.runner import queue as q
from jepa_mu.runner import run
from jepa_mu.runner.resolve import (
    ANCHOR_PHASE,
    CELL_PHASES,
    CONFIGS,
    GRID_KINDS,
    REPO_ROOT,
    read_run_config,
    repo_path,
)
from jepa_mu.utils.log import atomic_write_json

MODULE = "jepa_mu.runner.sdpa_check"
GRID_PHASES = (*CELL_PHASES, ANCHOR_PHASE)  # the phases whose configs carry grid kinds
DEVICES = ("cuda", "cpu")
TRAIN_ARMS = ("jepa", "sup")  # rand (Arm R) is eval-only: runner.run.TRAINABLE_ARMS
DEFAULT_REPEATS = 10  # the CUDA measurement's (cuda_result.json); the smoke passes it too
INPUT_SEED = 1234  # torch.Generator seed of the fixed input batch (and Arm S labels)
SDPA_SEED = 4321  # torch.Generator seed of the isolated SDPA tensors
EXIT_OK, EXIT_DIFF, EXIT_ERROR = 0, 1, 2


# --------------------------------------------------------------------------- the command line


def parser() -> argparse.ArgumentParser:
    """The options (``tools/sdpa_bitwise.py`` adds ``--i-confirm-gpu`` to this parser)."""
    ap = argparse.ArgumentParser(
        prog=f"python -I -B -m {MODULE}",
        description="Bitwise reproducibility of SDPA forward+backward at every model shape of "
        "the grid phases given (06 §7.2). On the CPU it checks the plumbing only: torch runs a "
        "different attention kernel there.",
    )
    ap.add_argument("--device", choices=DEVICES, default="cuda")
    ap.add_argument(
        "--phase",
        action="append",
        choices=GRID_PHASES,
        default=None,
        help="a grid phase whose shapes to check (repeatable; default every one)",
    )
    ap.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help=f"hashed passes per shape (default {DEFAULT_REPEATS})",
    )
    ap.add_argument("--out", type=Path, required=True, help="JSON result path")
    ap.add_argument(
        "--batch",
        type=int,
        default=None,
        help="override trainer.batch (micro-batch = min(config, this)); for a quick "
        "CPU check only: the measurement that counts uses the real batch",
    )
    ap.add_argument("--arms", default="jepa,sup", help="comma list of jepa, sup (default both)")
    ap.add_argument(
        "--only",
        action="append",
        default=None,
        metavar="GLOB",
        help="run only shapes whose id matches (fnmatch; repeatable), e.g. 'sc35__b1__*'",
    )
    return ap


def parse_args(
    argv: Sequence[str] | None = None, ap: argparse.ArgumentParser | None = None
) -> argparse.Namespace:
    """Parse and check ``argv`` (``sys.argv[1:]`` when None); a bad value exits 2 (argparse)."""
    ap = parser() if ap is None else ap
    argv = list(sys.argv[1:] if argv is None else argv)
    args = ap.parse_args(argv)
    args.argv = argv
    args.arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    if not args.arms or set(args.arms) - set(TRAIN_ARMS):
        ap.error(f"--arms must be a non-empty subset of {TRAIN_ARMS}")
    if args.repeats < 2:
        ap.error("--repeats must be >= 2 to compare anything")
    if args.batch is not None and args.batch < 1:
        ap.error("--batch must be >= 1")
    return args


# --------------------------------------------------------------------------- digests


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tensor_digest(t) -> str:
    """sha256 of dtype, shape and the raw bytes (any dtype, bf16 included)."""
    import torch

    t = t.detach()
    h = hashlib.sha256(f"{t.dtype}|{tuple(t.shape)}|".encode())
    h.update(t.reshape(-1).contiguous().cpu().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def weights_digest(modules: dict) -> str:
    h = hashlib.sha256()
    for grp in sorted(modules):
        for name, t in sorted(modules[grp].state_dict(keep_vars=False).items()):
            h.update(f"{grp}.{name}={tensor_digest(t)};".encode())
    return h.hexdigest()


def backend_name(code: int) -> str:
    from torch.nn.attention import SDPBackend

    for name, member in SDPBackend.__members__.items():
        if int(member.value) == int(code):
            return name
    return f"UNKNOWN({code})"


def _git_head() -> str | None:
    try:
        return q.git_head(REPO_ROOT)
    except (OSError, RuntimeError, ValueError):  # recorded as null: evidence, not a check
        return None


# --------------------------------------------------------------------------- enumeration


def enumerate_shapes(
    arms: Sequence[str] = TRAIN_ARMS, phases: Sequence[str] | None = None
) -> tuple[list[dict], dict]:
    """Distinct (dataset, backbone, arm, pool row, batch/precision variant) over the configs of
    ``phases`` (default every grid phase); ``ValueError`` for a phase that is not one."""
    phases = GRID_PHASES if phases is None else tuple(phases)
    if not phases or set(phases) - set(GRID_PHASES):
        raise ValueError(f"phases must be a non-empty subset of the grid phases {GRID_PHASES}, "
                         f"got {list(phases)}")  # fmt: skip
    runs_dir = repo_path(CONFIGS / "runs")
    groups: dict[tuple, dict[tuple, list]] = {}
    n_read = 0
    for path in sorted(runs_dir.glob("*.yaml")):
        if path.name.split("-", 1)[0] not in phases:
            continue
        cfg = read_run_config(path)
        n_read += 1
        r = cfg.run
        if r.phase not in phases or r.kind not in GRID_KINDS or r.arm not in arms:
            continue
        key = (r.dataset, r.backbone, r.arm, r.pool_slug)
        t = cfg.trainer
        variant = (t.batch, t.micro_batch, cfg.precision.autocast_dtype, cfg.precision.tf32,
                   float(r.pred_init_gain))  # fmt: skip
        groups.setdefault(key, {}).setdefault(variant, []).append((path, cfg))
    shapes = []
    for key in sorted(groups):
        dataset, bb, arm, pool = key
        variants = groups[key]
        for vi, variant in enumerate(sorted(variants)):
            members = variants[variant]
            path, cfg = min(members, key=lambda m: (m[1].run.seed, m[1].run.run_id))
            sid = f"{dataset}__{bb}__{arm}"
            if pool != dataset:
                sid += f"__{pool}"
            if len(variants) > 1:
                sid += f"__v{vi}"
            shapes.append({
                "id": sid,
                "dataset": dataset,
                "pool_slug": pool,
                "backbone": bb,
                "arm": arm,
                "domain": cfg.dataset.domain,
                "cfg": cfg,
                "config": str(path.relative_to(repo_path("."))),
                "n_configs": len(members),
                "phases": sorted({c.run.phase for _, c in members}),
                "kinds": sorted({c.run.kind for _, c in members}),
                "config_batch": variant[0],
                "config_micro_batch": variant[1],
                "autocast_dtype_cfg": variant[2],
                "tf32_cfg": variant[3],
                "pred_init_gain": variant[4],
            })  # fmt: skip
    source = {
        "configs": f"{runs_dir.relative_to(repo_path('.'))}/{{{','.join(phases)}}}-*.yaml",
        "phases": list(phases),
        "kinds_selected": sorted({k for s in shapes for k in s["kinds"]}),
        "arms": list(arms),
        "n_configs_read": n_read,
        "n_configs_selected": sum(s["n_configs"] for s in shapes),
        "resolver": "jepa_mu.runner.resolve.read_run_config",
    }
    return shapes, source


def cross_check_cells(shapes: list[dict], arms: Sequence[str]) -> list[str]:
    """``results/cells.csv`` against the enumerated shapes, on the rows of their datasets only (a
    phase filter selects some datasets); attaches in_grid / role / cell_id. Notes, never errors:
    :func:`check` turns a missing file or column (``OSError``, ``KeyError``, ``ValueError``)
    into one note."""
    import csv

    with repo_path("results/cells.csv").open(newline="", encoding="utf-8") as f:
        datasets = {s["dataset"] for s in shapes}
        rows = [r for r in csv.DictReader(f) if r["dataset"] in datasets]
    notes = []
    by_key = {(s["dataset"], s["backbone"], s["arm"]): s for s in shapes
              if s["pool_slug"] == s["dataset"]}  # fmt: skip
    cell_of = {(r["dataset"], r["backbone"]): r for r in rows}
    for row in rows:
        for arm, col in (("jepa", "micro_batch_P"), ("sup", "micro_batch_S")):
            if arm not in arms:
                continue
            mb = int(row[col])
            s = by_key.get((row["dataset"], row["backbone"], arm))
            if mb == 0:
                if s is not None:
                    notes.append(
                        f"cells.csv {row['cell_id']}: {col}=0 but grid configs train {s['id']}"
                    )
                continue
            if s is None:
                notes.append(
                    f"cells.csv {row['cell_id']}: {col}={mb} but no grid config for arm {arm}"
                )
            elif s["config_micro_batch"] != mb:
                notes.append(f"{s['id']}: config micro_batch {s['config_micro_batch']} != "
                             f"cells.csv {col}={mb}")  # fmt: skip
    for s in shapes:
        row = cell_of.get((s["dataset"], s["backbone"]))
        if row is None:
            notes.append(
                f"{s['id']}: no results/cells.csv row for ({s['dataset']}, {s['backbone']})"
            )
            continue
        s["cell_id"], s["in_grid"], s["role"] = (
            row["cell_id"],
            row["in_grid"] == "true",
            row["role"],
        )
    return notes


# --------------------------------------------------------------------------- one shape


def _short_op(name: str) -> str:
    return name.removeprefix("aten::")


def isolated_sdpa(sig: dict, device, autocast, repeats: int) -> dict:
    """Repeated SDPA forward+backward on random q/k/v at one call signature, hashed."""
    import torch
    import torch.nn.functional as F

    b, h, length, e = sig["q_shape"]
    dtype = getattr(torch, sig["dtype"].removeprefix("torch."))
    g = torch.Generator().manual_seed(SDPA_SEED)
    base = torch.randn(b, length, 3, h, e, generator=g).to(device=device, dtype=dtype)
    base.requires_grad_(True)  # the Attention module's qkv layout, before its permute
    # The upstream gradient as Attention hands it back: (B, L, H, E) memory, viewed (B, H, L, E).
    gout = torch.randn(b, length, h, e, generator=g).to(device=device, dtype=dtype).transpose(1, 2)
    digests = []
    for _ in range(repeats):
        base.grad = None
        with autocast():
            q_, k_, v_ = base.permute(2, 0, 3, 1, 4)
            out = F.scaled_dot_product_attention(q_, k_, v_)
        out.backward(gout)
        digests.append(_sha(tensor_digest(out) + tensor_digest(base.grad)))
    with torch.no_grad():
        q_, k_, v_ = base.detach().permute(2, 0, 3, 1, 4)
        choice = backend_name(torch._fused_sdp_choice(q_, k_, v_))
    return {
        "group": sig["group"],
        "q_shape": sig["q_shape"],
        "dtype": sig["dtype"],
        "backend_choice": choice,
        "repeats": repeats,
        "distinct_hashes": len(set(digests)),
        "bitwise_ok": len(set(digests)) == 1,
    }


def run_shape(shape: dict, device, repeats: int, batch_override: int | None) -> dict:
    """One shape's record (module docstring): ``status`` ``ran`` (with ``bitwise_ok``,
    ``isolated_sdpa_ok`` and the evidence) or ``skipped`` (no attention module)."""
    import torch
    import torch.nn.functional as F
    from torch.profiler import ProfilerActivity, profile

    from jepa_mu.data.masks import MASK_SPECS
    from jepa_mu.data.registry import DEFAULT_DATA_ROOT
    from jepa_mu.models.ema import EMATeacher
    from jepa_mu.models.encoders import Attention, build_encoder
    from jepa_mu.models.predictors import apply_pred_init_gain, build_predictor
    from jepa_mu.models.recipes import load_recipe
    from jepa_mu.train.data import mask_indices, tokenizer_spec
    from jepa_mu.train.jepa import _AUTOCAST, _rows, _to, jepa_per_sample_loss, teacher_targets
    from jepa_mu.train.supervised import SupervisedNet
    from jepa_mu.train.supervised import _autocast as sup_autocast
    from jepa_mu.utils.seeding import (
        Arm,
        Stream,
        apply_process_flags,
        generator,
        init_seed,
        seed_library_globals,
    )

    cfg, arm = shape["cfg"], shape["arm"]
    res = {k: v for k, v in shape.items() if k != "cfg"}
    t0 = time.perf_counter()
    on_cuda = device.type == "cuda"
    if on_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    # --- build, in JepaArm / SupArm order (train/jepa.py, train/supervised.py)
    apply_process_flags()
    recipe = load_recipe(cfg.run.backbone, repo_path(CONFIGS / "backbones"))
    spec = tokenizer_spec(cfg.run.pool_slug, cfg.run.dataset, DEFAULT_DATA_ROOT)
    mask_spec = MASK_SPECS[cfg.run.pool_slug]
    if mask_spec.n_tokens != spec.n_tokens:
        raise ValueError(f"tokenizer {spec.n_tokens} tokens != mask {mask_spec.n_tokens}")
    n = batch_override if batch_override is not None else cfg.trainer.batch
    mb = min(cfg.trainer.micro_batch, n)
    ac_dtype = _AUTOCAST[cfg.precision.autocast_dtype] if on_cuda else None  # as JepaArm

    def autocast():  # JepaArm._autocast (SupArm's _autocast is the same rule)
        return torch.autocast(device.type, dtype=ac_dtype or torch.bfloat16,
                              enabled=ac_dtype is not None)  # fmt: skip

    g = torch.Generator().manual_seed(INPUT_SEED)
    d_max = max(spec.width)
    values = torch.randn(n, spec.n_tokens, d_max, generator=g)
    values = values * (torch.arange(d_max)[None, :] < torch.tensor(spec.width)[:, None])
    cell, seed = cfg.run.cell_int, cfg.run.seed
    if arm == "jepa":
        torch.manual_seed(init_seed(cell, Arm.JEPA, seed))
        encoder = build_encoder(recipe, spec)
        predictor = build_predictor(recipe, spec.n_tokens)
        if cfg.run.pred_init_gain != 1.0:  # only the smoke pair; never in the grid
            apply_pred_init_gain(predictor, cfg.run.pred_init_gain)
        seed_library_globals(cell, Arm.JEPA, seed)
        teacher = EMATeacher(encoder)
        modules = {"encoder": encoder, "predictor": predictor, "teacher": teacher}
        trainable = {"encoder": encoder, "predictor": predictor}
        idx = mask_indices(mask_spec, generator(cell, Arm.JEPA, seed, Stream.MASK), n)
        fill = recipe.trunk["kind"] != "vit"
        res["mask"] = {"kind": mask_spec.kind, "n_ctx": int(idx.ctx.shape[1]),
                       "n_tgt_blocks": [int(t.shape[1]) for t in idx.tgt]}  # fmt: skip
    else:
        torch.manual_seed(init_seed(cell, Arm.SUP, seed))
        net = SupervisedNet(build_encoder(recipe, spec), recipe.d_fam, cfg.dataset.n_classes)
        seed_library_globals(cell, Arm.SUP, seed)
        modules = {"encoder": net.encoder, "head": net.head}
        trainable = modules
        y = torch.randint(0, cfg.dataset.n_classes, (n,), generator=g)
        res["mask"] = None
    attn_names = {grp: [nm for nm, m in mod.named_modules() if isinstance(m, Attention)]
                  for grp, mod in modules.items()}  # fmt: skip
    res.update({
        "n_tokens": spec.n_tokens,
        "d_max": d_max,
        "batch": n,
        "micro_batch": mb,
        "batch_is_real": n == cfg.trainer.batch and mb == cfg.trainer.micro_batch,
        "dtype": {"params": "float32",
                  "autocast": str(ac_dtype).removeprefix("torch.") if ac_dtype else None,
                  "tf32": bool(torch.backends.cuda.matmul.allow_tf32)},
        "attention_modules": {grp: len(v) for grp, v in attn_names.items()},
        "repeats": repeats,
    })  # fmt: skip
    if not any(attn_names.values()):
        res.update(status="skipped", reason="the network has no SDPA call (no Attention module)",
                   seconds=round(time.perf_counter() - t0, 3))  # fmt: skip
        return res

    for m in modules.values():  # as the loop does, after the build
        m.to(device)
    values_d = values.to(device)
    named = [
        (f"{grp}.{nm}", p) for grp, mod in trainable.items() for nm, p in mod.named_parameters()
    ]

    if arm == "jepa":
        idx_d = _to(idx, device)

        def step() -> dict:  # JepaArm.train_step, without clip / AdamW / EMA
            encoder.train()
            predictor.train()
            with autocast():
                targets = teacher_targets(teacher, values_d)
            total = torch.zeros((), dtype=torch.float32, device=device)
            for a in range(0, n, mb):
                b = min(a + mb, n)
                with autocast():
                    per = jepa_per_sample_loss(encoder, predictor, targets[a:b], values_d[a:b],
                                               _rows(idx_d, a, b), fill=fill)  # fmt: skip
                part = per.mean() * ((b - a) / n)
                part.backward()
                total += part.detach()
            return {"loss": total, "targets": targets}
    else:
        y_d = y.to(device)

        def step() -> dict:  # SupArm.train_step, without clip / AdamW
            net.train()
            total = torch.zeros((), dtype=torch.float32, device=device)
            for a in range(0, n, mb):
                b = min(a + mb, n)
                with sup_autocast(device, ac_dtype):
                    logits = net(values_d[a:b])
                part = F.cross_entropy(logits.float(), y_d[a:b]) * ((b - a) / n)
                part.backward()
                total += part.detach()
            return {"loss": total}

    def one_pass() -> tuple[str, dict, dict]:
        for _, p in named:
            p.grad = None  # optimizer.zero_grad(set_to_none=True)
        outs = step()
        rec: dict[str, Any] = {k: tensor_digest(v) for k, v in outs.items()}
        rec["grads"] = {nm: tensor_digest(p.grad) if p.grad is not None else "none"
                        for nm, p in named}  # fmt: skip
        return _sha(json.dumps(rec, sort_keys=True)), rec, outs

    w_before = weights_digest(modules)

    # --- probe pass: profiler + SDPA call recorder (not counted in bitwise_ok)
    calls: collections.Counter = collections.Counter()
    current: dict[str, str | None] = {"module": None}
    hooks = []
    for grp, mod in modules.items():
        for nm, m in mod.named_modules():
            if isinstance(m, Attention):
                hooks.append(m.register_forward_pre_hook(
                    lambda _m, _a, tag=f"{grp}.{nm}": current.__setitem__("module", tag)))  # fmt: skip
    orig_sdpa = F.scaled_dot_product_attention

    def recording_sdpa(q_, k_, v_, *a, **kw):
        eff = q_.dtype
        if torch.is_autocast_enabled(q_.device.type) and q_.dtype == torch.float32:
            eff = torch.get_autocast_dtype(q_.device.type)
        with torch.no_grad():
            choice = torch._fused_sdp_choice(q_.to(eff), k_.to(eff), v_.to(eff), *a, **kw)
        grp = (current["module"] or "?").split(".", 1)[0]
        calls[(grp, tuple(q_.shape), str(eff), bool(q_.requires_grad), backend_name(choice))] += 1
        return orig_sdpa(q_, k_, v_, *a, **kw)

    prof, prof_error = None, None
    try:
        prof = profile(activities=[ProfilerActivity.CPU])
        prof.start()
    except Exception as e:  # noqa: BLE001  recorded; the backend is then known from the choice only
        prof, prof_error = None, f"{type(e).__name__}: {e}"
    F.scaled_dot_product_attention = recording_sdpa
    try:
        probe_digest, _, _ = one_pass()
        if on_cuda:
            torch.cuda.synchronize(device)
    finally:
        F.scaled_dot_product_attention = orig_sdpa
        for hk in hooks:
            hk.remove()
        if prof is not None:
            prof.stop()
    ops: collections.Counter = collections.Counter()
    if prof is not None:
        for ev in prof.events():
            nm = ev.name
            if "attention" in nm.lower() or "scaled_dot_product" in nm:
                ops[_short_op(nm)] += 1
    res["sdpa_calls"] = [
        {"group": grp, "q_shape": list(qs), "dtype": dts, "requires_grad": rg, "backend_choice": be,
         "calls": c}
        for (grp, qs, dts, rg, be), c in sorted(calls.items())
    ]  # fmt: skip
    res["sdpa_ops_profiled"] = dict(sorted(ops.items()))
    res["profiler_error"] = prof_error

    # --- the hashed repeats
    digests: list[str] = []
    diffs = []
    ref_rec: dict = {}
    ref_grads: dict = {}
    ref_outs: dict = {}
    for r in range(repeats):
        dg, rec, outs = one_pass()
        if r == 0:
            ref_rec = rec
            ref_grads = {nm: p.grad.detach().cpu().clone() for nm, p in named if p.grad is not None}
            ref_outs = {k: v.detach().cpu().clone() for k, v in outs.items()}
        elif dg != digests[0]:
            differing = []
            for k in outs:
                if rec[k] != ref_rec[k]:
                    d = (outs[k].detach().cpu().double() - ref_outs[k].double()).abs()
                    differing.append({"tensor": k, "max_abs_diff": float(d.max()),
                                      "n_elements_differ": int((d != 0).sum())})  # fmt: skip
            for nm, p in named:
                if rec["grads"][nm] != ref_rec["grads"][nm]:
                    item: dict[str, Any] = {"tensor": f"grad:{nm}"}
                    if p.grad is not None and nm in ref_grads:
                        d = (p.grad.detach().cpu().double() - ref_grads[nm].double()).abs()
                        item.update(
                            max_abs_diff=float(d.max()), n_elements_differ=int((d != 0).sum())
                        )
                    differing.append(item)
            diffs.append({"repeat": r, "n_tensors_differ": len(differing), "first": differing[:25]})
        digests.append(dg)
    if weights_digest(modules) != w_before:
        raise RuntimeError("module weights changed across passes; the repeats are not comparable")

    # --- isolated SDPA at each distinct grad-carrying call signature
    sigs: dict[tuple, dict] = {}
    for grp, qs, dts, rg, _be in calls:
        if rg:
            sigs.setdefault((grp, qs, dts), {"group": grp, "q_shape": list(qs), "dtype": dts})
    iso = [isolated_sdpa(s, device, autocast, repeats) for _, s in sorted(sigs.items())]

    res.update({
        "status": "ran",
        "bitwise_ok": len(set(digests)) == 1,
        "distinct_hashes": len(set(digests)),
        "digest_repeat0": digests[0],
        "probe_pass_matches": probe_digest == digests[0],
        "n_tensors_hashed": 1 + (arm == "jepa") + len(named),
        "differences": diffs,
        "isolated_sdpa": iso,
        "isolated_sdpa_ok": all(i["bitwise_ok"] for i in iso),
        "weights_unchanged": True,
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 1) if on_cuda else None,
        "seconds": round(time.perf_counter() - t0, 3),
    })  # fmt: skip
    return res


# --------------------------------------------------------------------------- reporting


def environment(device) -> dict:
    import torch

    import jepa_mu

    cudnn_ok = torch.backends.cudnn.is_available()
    env = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if cudnn_ok else None,
        "jepa_mu_file": jepa_mu.__file__,
        "repo_root": str(REPO_ROOT),
        "git_head": _git_head(),
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_num_threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic_flag": torch.backends.cudnn.deterministic,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "sdp_enabled": {
            "flash": torch.backends.cuda.flash_sdp_enabled(),
            "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "math": torch.backends.cuda.math_sdp_enabled(),
            "cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
            "fp16_bf16_reduction_math": torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed(),
        },
        "flash_attention_built": torch.backends.cuda.is_flash_attention_available(),
    }
    if device.type == "cuda":
        env["gpu"] = torch.cuda.get_device_name(device)
        env["gpu_capability"] = list(torch.cuda.get_device_capability(device))
    return env


def table_row(r: dict) -> str:
    if r.get("status") == "error":
        return f"{r['id']:<28} ERROR  {r['error'].splitlines()[-1][:90]}"
    mask = r.get("mask")
    m = "-" if not mask else f"{mask['n_ctx']}+{'/'.join(map(str, mask['n_tgt_blocks']))}"
    if r.get("status") == "skipped":
        return (f"{r['id']:<28} {r['domain']:<6} T={r['n_tokens']:<3} B={r['batch']}/{r['micro_batch']:<4} "
                f"SKIPPED ({r['reason']})")  # fmt: skip
    ac = (r["dtype"]["autocast"] or "fp32")[:4]
    choices: collections.Counter = collections.Counter()
    for c in r["sdpa_calls"]:
        choices[c["backend_choice"]] += c["calls"]
    be = ",".join(f"{k}x{v}" for k, v in sorted(choices.items()))
    bwd = ",".join(sorted({k.replace("_scaled_dot_product_", "").replace("attention", "attn")
                           for k in r["sdpa_ops_profiled"] if k.endswith("backward")})) or "?"  # fmt: skip
    ok = "OK" if r["bitwise_ok"] else "DIFF"
    iso = "OK" if r["isolated_sdpa_ok"] else "DIFF"
    n_warn = sum(w["count"] for w in r["warnings"])
    return (f"{r['id']:<28} {r['domain']:<6} T={r['n_tokens']:<3} B={r['batch']}/{r['micro_batch']:<4} "
            f"ctx+tgt={m:<12} {ac:<5} sdpa={be:<28} bwd={bwd:<36} model={ok} "
            f"({r['distinct_hashes']}/{r['repeats']}) iso={iso} warn={n_warn} {r['seconds']:.1f}s")  # fmt: skip


def summarize(results: Sequence[dict]) -> dict:
    """The verdict over the shape records: ``not_ok`` (model-level), ``isolated_sdpa_not_ok``,
    ``errors``, ``skipped_no_attention`` (ids each) and the distinct warnings with counts."""
    ran = [r for r in results if r.get("status") == "ran"]
    all_warn: collections.Counter = collections.Counter()
    for r in results:
        for w in r["warnings"]:
            all_warn[w["message"]] += w["count"]
    bad = [r["id"] for r in ran if not r["bitwise_ok"]]
    return {
        "shapes_run": len(ran),
        "bitwise_ok": len(ran) - len(bad),
        "not_ok": bad,
        "isolated_sdpa_not_ok": [r["id"] for r in ran if not r["isolated_sdpa_ok"]],
        "errors": [r["id"] for r in results if r.get("status") == "error"],
        "skipped_no_attention": [r["id"] for r in results if r.get("status") == "skipped"],
        "distinct_warnings": dict(all_warn),
    }


def exit_code_of(summary: dict) -> int:
    if summary["errors"]:
        return EXIT_ERROR
    return EXIT_DIFF if summary["not_ok"] or summary["isolated_sdpa_not_ok"] else EXIT_OK


def check(args: argparse.Namespace) -> int:
    """Run the check as ``args`` asks (:func:`parse_args`); write ``args.out``; the exit code. The
    process environment must already be set (:func:`run_cli`)."""
    out = Path(args.out).resolve()
    phases = list(args.phase or GRID_PHASES)
    doc: dict = {
        "module": MODULE,
        "argv": list(args.argv),
        "started_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "device": args.device,
        "phases": phases,
        "repeats": args.repeats,
        "batch_override": args.batch,
        "notes": [
            (
                "bitwise_ok compares the --repeats hashed passes (loss, teacher targets, every "
                "parameter gradient); the probe pass is extra and only reported as "
                "probe_pass_matches."
            ),
            (
                "warnings: C++ TORCH_WARN_ONCE fires once per process, so later shapes can show "
                "none for the same kernel; run with --only <shape> for a per-shape warning set."
            ),
            "device cpu checks the plumbing only: torch's CPU SDPA is a different kernel.",
        ],
    }
    exit_code = EXIT_ERROR
    try:
        import torch

        from jepa_mu.utils.seeding import CUBLAS_WORKSPACE_CONFIG, apply_process_flags

        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != CUBLAS_WORKSPACE_CONFIG:
            raise RuntimeError(f"CUBLAS_WORKSPACE_CONFIG must be {CUBLAS_WORKSPACE_CONFIG!r} before "
                               "torch is imported (run_cli sets it)")  # fmt: skip
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda but torch.cuda.is_available() is False")
        device = torch.device(args.device)
        apply_process_flags()  # before environment(): record the flags training runs with
        doc["environment"] = environment(device)

        shapes, source = enumerate_shapes(args.arms, phases)
        try:
            cells_notes = cross_check_cells(shapes, args.arms)
        except (OSError, KeyError, ValueError) as e:  # notes, never errors (review M3)
            cells_notes = [f"cells.csv cross-check skipped: {type(e).__name__}: {e}"]
        doc["enumeration"] = {"source": source, "n_shapes": len(shapes),
                              "cells_csv_notes": cells_notes}  # fmt: skip
        if args.only:
            shapes = [s for s in shapes if any(fnmatch.fnmatch(s["id"], p) for p in args.only)]
        if not shapes:
            raise RuntimeError(f"no shape to check (phases {phases}, --only {args.only})")
        print(f"device={args.device} torch={torch.__version__} phases={','.join(phases)} "
              f"repeats={args.repeats} batch_override={args.batch} shapes={len(shapes)} "
              f"(from {source['n_configs_read']} grid configs)", flush=True)  # fmt: skip
        for note in doc["enumeration"]["cells_csv_notes"]:
            print(f"  cells.csv note: {note}", flush=True)

        results = []
        for shape in shapes:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    r = run_shape(shape, device, args.repeats, args.batch)
                except Exception:  # noqa: BLE001  that shape's error, in the JSON; the rest still run
                    r = {k: v for k, v in shape.items() if k != "cfg"}
                    r.update(status="error", error=traceback.format_exc())
            wc = collections.Counter((w.category.__name__, str(w.message)) for w in caught)
            r["warnings"] = [
                {"category": c, "message": m, "count": n} for (c, m), n in sorted(wc.items())
            ]
            results.append(r)
            print(table_row(r), flush=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        summary = summarize(results)
        doc["shapes"] = results
        doc["summary"] = summary
        exit_code = exit_code_of(summary)
        print(f"SUMMARY: {summary['shapes_run']} shapes run, {summary['bitwise_ok']} bitwise_ok, "
              f"not ok: {summary['not_ok'] or 'none'}; isolated SDPA not ok: "
              f"{summary['isolated_sdpa_not_ok'] or 'none'}; errors: {summary['errors'] or 'none'}; "
              f"skipped (no attention): {len(summary['skipped_no_attention'])}", flush=True)  # fmt: skip
        for msg, c in summary["distinct_warnings"].items():
            print(f"  warning x{c}: {msg[:200]}", flush=True)
    except Exception:  # noqa: BLE001  the check could not run: recorded as fatal_error, exit 2
        doc["fatal_error"] = traceback.format_exc()
        print(doc["fatal_error"], file=sys.stderr, flush=True)
        exit_code = EXIT_ERROR
    doc["finished_utc"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    doc["exit_code"] = exit_code
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out, doc)
        print(f"wrote {out} (exit {exit_code})", flush=True)
    except OSError as e:
        print(f"could not write {out}: {e}", file=sys.stderr, flush=True)
        exit_code = EXIT_ERROR
    return exit_code


def run_cli(args: argparse.Namespace) -> int:
    """Set the process environment before torch is imported (``runner.run.set_process_env``:
    the pinned cuBLAS workspace; on the CPU the GPU hidden), then :func:`check`."""
    run.set_process_env(args.device)
    return check(args)


def main(argv: Sequence[str] | None = None) -> int:
    """``python -I -B -m jepa_mu.runner.sdpa_check ...`` (module docstring)."""
    return run_cli(parse_args(argv))


if __name__ == "__main__":
    # Run the canonical module, not this ``__main__`` copy (as runner.run does).
    from jepa_mu.runner.sdpa_check import main as _main

    raise SystemExit(_main())
