"""The evaluation stages: the GPU stage, the CPU stage, Arm R's primary and P7's re-evaluation
(plan Task 27).

Spec: digest A G-A1, G-A5, G-A8 (RD-A8), G-A12, G-A14, G-A15, G-A17, T16, T17; digest C G-12;
rulings X1, X2, X9; plan R5, R6, R21; the controller's parked rulings for Task 27.

Why the evaluation is split in two (X1)
---------------------------------------
Everything that needs the GPU runs inside the run child, before ``done``, so the attempt's
``wall_s`` pays for it (R5); everything else runs afterwards in a GPU-hidden subprocess that the
budget never sees. Fitting the linear probes inside the child would bill 1.6 to 7 hours of CPU
work to the GPU budget (A §7).

==================  ===========================================  =================================
stage               what                                         where / charged
==================  ===========================================  =================================
:func:`gpu_stage`   pooled extraction of the planned             the run child, ``device`` =
                    checkpoints; the audit's two masked views    the run's; charged via the
                    (Arm P primaries); the attentive probe (the  attempt's ``wall_s``; reported
                    P seed-0 grid primary), on tokens kept in    from ``eval/gpu_stage.json``
                    RAM                                          (R5)
:func:`cpu_stage`   linear probes, kNN, the audit's null, the    ``python -I -m jepa_mu.eval.stage
                    S-head number, the sweep point record, the   cpu RUN_DIR`` (R6) under
                    sidecars, then the staged rows               ``CUDA_VISIBLE_DEVICES=""``;
                                                                 uncharged
==================  ===========================================  =================================

The two stages meet on disk only: ``features/{checkpoint}/`` (``eval.cache``: the pooled arrays,
``meta.json`` last, plus ``audit.npz``/``audit.json``) and ``eval/gpu_stage.json`` (the attentive
results, a sweep point's ``n_val``, the accumulated ``wall_s``). Tokens are never written; a
re-extraction after a crash must reproduce the pooled bytes the cache recorded, or the stage
refuses (:class:`DeterminismFailure`, G-A5).

What each run evaluates (:func:`plan_checkpoints`)
--------------------------------------------------
``results_io.expected_rows`` is the one statement of a run's rows, and the endpoints of each
checkpoint (linear, kNN, retrieval, attentive) are read from it, never restated here. A P sweep
point has no rows: its truncation features (train + val only, never test, X9; the one cache,
``features/primary/`` with the split set ``("train", "val")``, since a sweep's weights are its
``primary.pt``) give the point record ``eval/sweep_point.json`` that ``runner.sweep lrsel``
selects from; an S sweep point needs no features at all, its count is the head's own
``val_metric`` in ``train_log.csv`` over the ``n_val`` the GPU stage recorded.

Frozen readings implemented here (each its one path, pinned by a ``test_rd_*``)
-------------------------------------------------------------------------------
* **RD-A8** (computation side; ``eval.rows`` writes the rows): a non-finite value in any split of
  a checkpoint's cache, **or in its audit views** (controller ruling: they are the checkpoint's
  too), means no probe is fit. The values are :func:`majority_shares`, the train-majority class's
  share of each split, ties to the smallest class index; the counts per split are the cache's
  ``meta.json`` ``nonfinite`` (``eval.cache.write_cache``) and the views' in ``audit.json``.
  Non-finite views also mean no audit (``audit=None``); finite views beside non-finite features
  still give the audit, for the sidecar.

Sidecars (G-A15)
----------------
``eval/{checkpoint}.json`` (:func:`sidecar_path`, ``canonical_json``) holds what 05 §6.2 has no
column for, so the LR choice stays re-checkable: the linear and attentive ``val_correct`` per LR
and probe seed, ``chosen_lr``, n_val, ``test_correct`` (and the attentive ``n_params``); the audit
(mrr, top1, p99.9, ``null_degenerate``, n); Arm S's ``s_head_test_top1``; the threads, the eval
commit and the cache-meta sha256. Sidecars are written before ``stage_rows``; the rows stay
authoritative (X5).
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import hashlib
import io
import json
import math
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from jepa_mu.analysis.p1 import read_snapshots
from jepa_mu.analysis.results_io import (
    HFIX_FILE,
    MEDIATOR_COLUMNS,
    commit_staged,
    expected_rows,
    hfix_diverged,
    missing_rows,
    read_results,
    stage_rows,
)
from jepa_mu.data import registry
from jepa_mu.data.masks import MASK_SPECS
from jepa_mu.eval.attentive import AttentiveProbe, attentive_head
from jepa_mu.eval.cache import (
    AUDIT_FILES,
    SPLITS,
    StaleCache,
    _npy_bytes,
    cache_dir,
    load_cache,
    nonfinite_counts,
    write_cache,
)
from jepa_mu.eval.cache import read_meta as read_cache_meta
from jepa_mu.eval.cache_gc import gc_run  # torch-free (R-T27f)
from jepa_mu.eval.features import encode_pooled, encode_tokens, encoder_sha256
from jepa_mu.eval.knn import knn_correct
from jepa_mu.eval.linear_probe import ProbeResult, _threads, run_protocol
from jepa_mu.eval.protocol import (
    CPU_PROBE_THREADS,
    EXTRACT_BATCH,
    PROBE_LRS,
)
from jepa_mu.eval.retrieval_audit import audit_stats, audit_views
from jepa_mu.eval.rows import EndpointInputs, endpoint_rows, hfix_diverged_rows
from jepa_mu.eval.rows import _endpoints as checkpoint_endpoints
from jepa_mu.mediators.snapshots import trajectory_summary
from jepa_mu.models.encoders import build_encoder
from jepa_mu.models.recipes import load_recipe
from jepa_mu.monitor.disk import GcRefused
from jepa_mu.runner.plan import parse_run_id
from jepa_mu.runner.queue import DONE_STATES, git_head, read_queue
from jepa_mu.runner.resolve import CONFIGS, GRID_KINDS, REPO_ROOT, ConfigError, RunConfig, repo_path
from jepa_mu.runner.run import (
    SUMMARY_FILE,
    MetaUnreadable,
    RunLocked,
    acquire_run_lock,
    read_status,
)
from jepa_mu.runner.run import read_meta as read_run_meta
from jepa_mu.runner.sweep import (
    EXIT_OK,
    EXIT_REFUSED,
    EXIT_USAGE,
    TRAIN_LOG,
    SweepPoint,
    read_frozen_config,
    write_point_record,
)
from jepa_mu.train.checkpoint import write_weights
from jepa_mu.train.data import (
    ValMasks,
    load_eval_split,
    load_train_data,
    split_set_sha256,
    tokenizer_spec,
    val_masks_digest,
)
from jepa_mu.train.loop import INIT_PT, MEDIATORS, PRIMARY_PT
from jepa_mu.utils.hashing import canonical_json, sha256_file
from jepa_mu.utils.log import (
    atomic_write_bytes,
    decode_csv_lines,
    event,
    format_cell,
    rows_as_dicts,
)
from jepa_mu.utils.seeding import ARM_BY_NAME, Arm, init_seed
from jepa_mu.utils.store import DuplicateKeyError

# {run_id, checkpoints, attentive, wall_s[, n_val]}: R5's report, rewritten after each checkpoint
GPU_STAGE_FILE = "eval/gpu_stage.json"
SWEEP_SPLITS = ("train", "val")  # a P sweep point's cache split set (X9: never the test split)
SOURCE = "eval.stage"  # the ``source`` of the events written here
P7 = "p7"
WEIGHTS = {"primary": PRIMARY_PT, "hfix": HFIX_FILE}  # never ckpt/last.pt (G-A14)
ONLINE_ENCODER = "encoder"  # the online encoder's key in primary.pt / hfix.pt
S_HEAD = "head"  # Arm S's classifier in primary.pt (SupArm.modules)
AUDIT_NPZ, AUDIT_JSON = AUDIT_FILES
META = "meta.json"  # the cache's meta file (eval.cache writes it last)

Beat = Callable[[Mapping[str, Any]], None]


class StageRefused(RuntimeError):
    """A run the CPU stage will not evaluate as it stands (exit 3): its inputs are missing or
    inconsistent, and the remedy is upstream (re-run the GPU stage, fix the run directory)."""


class DeterminismFailure(RuntimeError):
    """G-A5: a re-extraction of the same weights on the same splits did not reproduce the pooled
    bytes the cache recorded. Nothing is written; the old cache stays as it was."""


# --------------------------------------------------------------------------- small helpers


def sidecar_path(run_dir: Path, checkpoint: str) -> Path:
    """``run_dir/eval/{checkpoint}.json``: the checkpoint's validation evidence (G-A15)."""
    if checkpoint not in WEIGHTS:
        raise ValueError(f"checkpoint must be one of {tuple(WEIGHTS)}, got {checkpoint!r}")
    return Path(run_dir) / "eval" / f"{checkpoint}.json"


def _write_json(path: Path, doc: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(path, canonical_json(doc).encode("utf-8"))


def _read_json(path: Path) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise TypeError(f"{path}: not a JSON object")
    return doc


def _labels(y: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(y.numpy(), dtype=np.int64)


def _recipe(cfg: RunConfig):
    return load_recipe(cfg.run.backbone, repo_path(CONFIGS / "backbones"))


def _is_count(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _key(cfg: RunConfig) -> tuple[int, Arm, int]:
    """The probe key (cell, arm, seed): no checkpoint slot, so primary, hfix and attentive share
    their streams (G-A14); Arm R keys on ``Arm.RAND`` (G-A12)."""
    return cfg.run.cell_int, ARM_BY_NAME[cfg.run.arm], cfg.run.seed


def _majority_class(y_train: np.ndarray) -> int:
    y = np.asarray(y_train, dtype=np.int64)
    if y.ndim != 1 or y.size == 0 or y.min() < 0:
        raise ValueError(f"train labels must be a non-empty (n,) array of class ids, got {y.shape}")
    # RD-A8: np.argmax returns the first maximum, i.e. ties go to the smallest class index.
    return int(np.argmax(np.bincount(y)))


def majority_shares(y_train, y_val, y_test) -> dict[str, float]:
    """RD-A8: the train-majority class's share of each split (ties to the smallest class index),
    ``{"train", "val", "test"}``, each ``count / n`` exactly (``eval.rows`` recovers the count)."""
    c = _majority_class(y_train)
    out = {}
    for split, y in (("train", y_train), ("val", y_val), ("test", y_test)):
        y = np.asarray(y, dtype=np.int64)
        out[split] = int(np.count_nonzero(y == c)) / int(y.shape[0])
    return out


# --------------------------------------------------------------------------- weights


def plan_checkpoints(cfg: RunConfig, summary: Mapping) -> tuple[str, ...]:
    """The checkpoints the stages evaluate, in order.

    * final / anchor: ``("primary",)``, plus ``"hfix"`` iff ``horizon.hfix``. When seed 0 left no
      ``hfix.pt`` (``hfix_diverged(cfg, summary)``, I2) the ``"hfix"`` entry stays: the GPU stage
      extracts nothing for it and the CPU stage stages ``hfix_diverged_rows`` (RD-C2).
    * rand: ``("primary",)``; a P sweep point: ``("primary",)``, train + val only (X9).
    * an S sweep point (its count is in ``train_log.csv``), P1's kinds and smoke runs (a horizon
      cut by ``--smoke-steps``, which a grid config never has): ``()``.

    ``summary`` is read for its ``hfix_path`` only, so a malformed one is refused here.
    """
    kind = cfg.run.kind
    if kind not in GRID_KINDS or cfg.horizon.max_steps is not None:
        return ()
    if kind == "sweep":
        return ("primary",) if cfg.run.arm == "jepa" else ()
    hfix_diverged(cfg, summary)  # refuses a malformed hfix_path now, not mid-stage
    return ("primary", "hfix") if cfg.horizon.hfix else ("primary",)


def load_encoder(
    run_dir: Path,
    cfg: RunConfig,
    checkpoint: str,
    *,
    device: torch.device | str,
    data_root: Path,
) -> tuple[nn.Module, str]:
    """The online encoder of ``primary.pt`` / ``hfix.pt`` (``["encoder"]``), on ``device`` in eval
    mode, and the weights file's sha256. Never ``ckpt/last.pt`` (G-A14). The file is read once,
    so the sha256 is of exactly the bytes that were loaded. ``data_root`` has no default (a
    forgotten one would read the real ``<repo>/data``); the geometry is
    ``train.data.tokenizer_spec``, the training loader's own."""
    if checkpoint not in WEIGHTS:
        raise ValueError(f"checkpoint must be one of {tuple(WEIGHTS)}, got {checkpoint!r}")
    raw = (Path(run_dir) / WEIGHTS[checkpoint]).read_bytes()
    weights = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    spec = tokenizer_spec(cfg.run.pool_slug, cfg.run.dataset, data_root)
    encoder = build_encoder(_recipe(cfg), spec)
    encoder.load_state_dict(weights[ONLINE_ENCODER], strict=True)
    return encoder.to(torch.device(device)).eval(), hashlib.sha256(raw).hexdigest()


def _jepa_twin(cfg: RunConfig) -> str:
    r = parse_run_id(cfg.run.run_id)
    return f"{r.phase}-{r.dataset}-{r.backbone}-jepa-s{r.seed}"


def build_rand_primary(
    cfg: RunConfig,
    run_dir: Path,
    *,
    device: torch.device | str,
    data_root: Path,
) -> Path:
    """Arm R's weights (X2, G-A12): ``primary.pt = {"encoder": state}`` and its path.

    The two calls of ``JepaArm.__init__`` (jepa.py:200-201): ``torch.manual_seed(init_seed(cell,
    Arm.RAND, k))``, whose stream is Arm P's init stream, then ``build_encoder``. So Arm R's
    encoder is bitwise Arm P's step-0 encoder for the same (cell, seed). The draw is on the CPU,
    as JepaArm's is, whatever ``device`` the GPU stage then extracts on. When the matching P
    run's ``init.pt`` exists (``runs/p{n}-{ds}-{bb}-jepa-s{k}/init.pt``) a ``note`` event
    ``what=rand_init_equal`` records whether the two encoders are equal: a check, not a
    dependency, so without it there is no note and no error. ``data_root`` is required, as for
    :func:`load_encoder`.
    """
    if cfg.run.arm != "rand":
        raise ValueError(f"{cfg.run.run_id}: build_rand_primary is Arm R's, not {cfg.run.arm!r}")
    run_dir = Path(run_dir)
    spec = tokenizer_spec(cfg.run.pool_slug, cfg.run.dataset, data_root)  # reads no RNG
    torch.manual_seed(init_seed(cfg.run.cell_int, Arm.RAND, cfg.run.seed))
    encoder = build_encoder(_recipe(cfg), spec)
    path = run_dir / PRIMARY_PT
    write_weights(path, {ONLINE_ENCODER: encoder.state_dict()})
    twin = _jepa_twin(cfg)
    init = run_dir.parent / twin / INIT_PT
    if init.is_file():
        theirs = torch.load(init, map_location="cpu", weights_only=True)[ONLINE_ENCODER]
        mine = encoder.state_dict()
        equal = set(mine) == set(theirs) and all(torch.equal(mine[k], theirs[k]) for k in mine)
        event(
            run_dir,
            "note",
            SOURCE,
            what="rand_init_equal",
            equal=equal,
            jepa_run=twin,
            encoder_sha256=encoder_sha256(encoder),
        )
    return path


# --------------------------------------------------------------------------- the GPU stage


def _check_reproduced(
    reference: Mapping | None, arrays: Mapping[str, np.ndarray], where: str
) -> None:
    """G-A5: with a recorded cache of the same weights on the same splits, the new pooled bytes
    must be exactly the recorded ones; otherwise :class:`DeterminismFailure`."""
    if reference is None:
        return
    got = {k: hashlib.sha256(_npy_bytes(a)).hexdigest() for k, a in arrays.items()}
    differ = [k for k in got if reference["array_sha256"][k] != got[k]]
    if differ:
        raise DeterminismFailure(
            f"{where}: a re-extraction of the same weights on the same splits gave other bytes "
            f"for {differ} than the cache recorded (G-A5); refusing, the cache is unchanged"
        )


def _same_extraction(
    meta: Mapping | None, weights_sha256: str, split_sha256: str, splits: Sequence[str]
) -> bool:
    """The old meta is the G-A5 reference: the same weights, on the same splits, of the same split
    set (a sweep's train + val cache is never a grid run's reference, nor the reverse)."""
    return (
        meta is not None
        and meta["weights_sha256"] == weights_sha256
        and meta["split_sha256"] == split_sha256
        and set(meta["split_sizes"]) == set(splits)
    )


def _cache_verified(
    run_dir: Path, checkpoint: str, weights_sha256: str, splits: Sequence[str]
) -> bool:
    """Minor 2: the skip path trusts a cache only once ``load_cache(verify=True)`` has re-hashed
    every array; a ``StaleCache`` (a changed byte, a missing file) means "re-extract"."""
    try:
        load_cache(run_dir, checkpoint, weights_sha256=weights_sha256, verify=True, splits=splits)
    except StaleCache:
        return False
    return True


def _audit_complete(run_dir: Path, checkpoint: str) -> bool:
    d = cache_dir(run_dir, checkpoint)
    return all((d / name).is_file() for name in AUDIT_FILES)


def _write_audit(run_dir: Path, checkpoint: str, v1: np.ndarray, v2: np.ndarray, masks) -> None:
    """``audit.npz`` (``v1``, ``v2``) then ``audit.json`` (n, both views' ``val_masks_digest``,
    their non-finite row counts) into the checkpoint's cache directory; ``audit.json`` last, so
    the pair is complete only once it exists.

    ``masks`` is the ``ValMasks`` that ``audit_views`` handed back (Minor 8: the digests are of
    the masks actually used, never of a rebuild). View v's digest is of its own draw alone,
    ``ValMasks((draws[v],))``, which is what a one-draw ``build_val_masks`` at seed 1001 + v
    gives (A T8)."""
    d = cache_dir(run_dir, checkpoint)
    buf = io.BytesIO()
    np.savez(buf, v1=v1, v2=v2)
    atomic_write_bytes(d / AUDIT_NPZ, buf.getvalue())
    digests = [val_masks_digest(ValMasks(draws=(draw,))) for draw in masks.draws]
    doc = {
        "n": int(v1.shape[0]),
        "val_masks_digest": digests,
        "nonfinite": nonfinite_counts({"v1": v1, "v2": v2}),
    }
    _write_json(d / AUDIT_JSON, doc)


def _load_audit(run_dir: Path, checkpoint: str) -> tuple[np.ndarray, np.ndarray]:
    d = cache_dir(run_dir, checkpoint)
    if not _audit_complete(run_dir, checkpoint):
        raise StaleCache(f"{d}: no complete audit.npz + audit.json (re-run the GPU stage)")
    with np.load(io.BytesIO((d / AUDIT_NPZ).read_bytes()), allow_pickle=False) as z:
        return z["v1"], z["v2"]


def _views_nonfinite(v1: np.ndarray, v2: np.ndarray) -> bool:
    return any(nonfinite_counts({"v1": v1, "v2": v2}).values())


def _attentive_n_params(d: int, n_classes: int) -> int:
    with torch.random.fork_rng(devices=[]):  # the constructor's default init must not move RNG
        return AttentiveProbe(d, n_classes).n_params


def _attentive_done(previous: Mapping | None, weights_sha256: str) -> bool:
    return isinstance(previous, Mapping) and previous.get("weights_sha256") == weights_sha256


def _probe_doc(result: ProbeResult | None) -> dict | None:
    if result is None:
        return None
    return {
        "chosen_lr": repr(result.chosen_lr),
        "val_correct": {repr(lr): list(v) for lr, v in result.val_correct.items()},
        "n_val": result.n_val,
        "test_correct": None if result.test_correct is None else list(result.test_correct),
        "n_test": result.n_test,
    }


def _probe_result(doc: Mapping, where: str) -> ProbeResult:
    """A :class:`ProbeResult` back from :func:`_probe_doc` (``eval/gpu_stage.json``)."""
    chosen = float(doc["chosen_lr"])
    if chosen not in PROBE_LRS or repr(chosen) != doc["chosen_lr"]:
        raise StageRefused(f"{where}: chosen_lr {doc['chosen_lr']!r} is not a probe LR")
    val = {lr: tuple(int(c) for c in doc["val_correct"][repr(lr)]) for lr in PROBE_LRS}
    test = tuple(int(c) for c in doc["test_correct"])
    return ProbeResult(chosen, val, int(doc["n_val"]), test, int(doc["n_test"]))


def _fit_attentive(
    cfg: RunConfig,
    tokens: Mapping[str, np.ndarray] | None,
    labels: Mapping[str, np.ndarray],
    weights_sha256: str,
    *,
    nonfinite: bool,
    device: torch.device,
    beat: Beat,
) -> dict:
    """The attentive probe's 9 fits on the token sets (A G-A6/G-A13; on the run's device, so in
    the charged stage). RD-A8: a non-finite checkpoint fits nothing; ``n_params`` is recorded
    either way (``analysis.benefit.attentive_delta`` reads it).

    ``beat`` runs after every epoch of every probe seed (``on_epoch``, R-T27a): the fit is one
    long call, and a silent one would read as a hang. On the CPU the fit runs under the CPU
    stage's thread pin (Minor 7), so a CPU run's attentive counts are reproducible like its linear
    ones; on a GPU the thread count does not enter the kernels' arithmetic."""
    n_classes = cfg.dataset.n_classes
    doc: dict[str, Any] = {
        "weights_sha256": weights_sha256,
        "n_params": _attentive_n_params(_recipe(cfg).d_fam, n_classes),
        "nonfinite": nonfinite,
    }
    if nonfinite:
        return doc | dict.fromkeys(("chosen_lr", "val_correct", "n_val", "test_correct", "n_test"))
    assert tokens is not None  # extracted in this call whenever the fit is not done
    result = run_protocol(
        tokens,
        labels,
        n_classes,
        _key(cfg),
        use_test=True,
        make_head=attentive_head,
        device=device,
        threads=CPU_PROBE_THREADS if device.type == "cpu" else None,
        on_epoch=functools.partial(beat, {}),
    )
    return doc | _probe_doc(result)


def _extract(
    encoder: nn.Module,
    data: Any,
    splits: Sequence[str],
    *,
    device: torch.device,
    beat: Beat,
    tokens: bool,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    """Pooled features (and, for the attentive probe, the token sets) of ``splits``, one
    ``EXTRACT_BATCH`` forward pass per chunk, beating after every chunk (``on_batch``, R-T27a)."""
    tick = functools.partial(beat, {})
    pooled: dict[str, np.ndarray] = {}
    toks: dict[str, np.ndarray] = {}
    for s in splits:
        values = getattr(data, s).values
        if tokens:  # one forward: pooled is bitwise encode_pooled's (A T15)
            pooled[s], toks[s] = encode_tokens(encoder, values, device=device, on_batch=tick)
        else:
            pooled[s] = encode_pooled(
                encoder, values, device=device, batch_size=EXTRACT_BATCH, on_batch=tick
            )
    return pooled, (toks if tokens else None)


def _gpu_checkpoint(
    run_dir: Path,
    cfg: RunConfig,
    summary: Mapping,
    checkpoint: str,
    *,
    device: torch.device,
    beat: Beat,
    data_root: Path,
    data: Callable[[], Any],
    commit: Callable[[], str],
    previous: Mapping | None,
) -> tuple[dict, dict | None]:
    """One checkpoint's GPU work; returns its ``checkpoints`` entry and the attentive record.
    ``data()`` loads the splits and ``commit()`` reads HEAD, each once and only when needed."""
    where = f"{cfg.run.run_id} {checkpoint}"
    tick = functools.partial(beat, {})
    endpoints = checkpoint_endpoints(cfg, summary, checkpoint)
    audited, attentive = "retrieval" in endpoints, "attentive" in endpoints
    weights_sha = sha256_file(run_dir / WEIGHTS[checkpoint])
    split_sha = split_set_sha256(cfg.run.dataset, data_root)
    # Task 4's contract: read the old meta BEFORE re-extracting; it is the G-A5 reference.
    old = read_cache_meta(run_dir, checkpoint)
    reference = old if _same_extraction(old, weights_sha, split_sha, SPLITS) else None
    complete = reference is not None and _cache_verified(run_dir, checkpoint, weights_sha, SPLITS)
    att_done = attentive and _attentive_done(previous, weights_sha)
    need_tokens = attentive and not att_done
    info: dict[str, Any] = {
        "weights_file": WEIGHTS[checkpoint],
        "weights_sha256": weights_sha,
        "extracted": False,
        "audit_written": False,
    }
    if complete and not need_tokens and (not audited or _audit_complete(run_dir, checkpoint)):
        info["nonfinite"] = bool(any(reference["nonfinite"].values()))
        if audited:
            info["nonfinite"] |= _views_nonfinite(*_load_audit(run_dir, checkpoint))
        return info, (dict(previous) if att_done else None)

    encoder, loaded_sha = load_encoder(run_dir, cfg, checkpoint, device=device, data_root=data_root)
    if loaded_sha != weights_sha:
        raise StageRefused(f"{where}: {WEIGHTS[checkpoint]} changed during the stage")
    tick()  # the first window is the data load plus the train split's first chunk
    splits = data()
    tick()
    if splits.split_sha256 != split_sha:
        raise StageRefused(f"{where}: the loaded splits are not the manifest's")
    labels = {s: _labels(getattr(splits, s).y) for s in SPLITS}
    tokens = None
    if not complete or need_tokens:
        pooled, tokens = _extract(
            encoder, splits, SPLITS, device=device, beat=beat, tokens=need_tokens
        )
        arrays = {**pooled, **{f"{s}_y": labels[s] for s in SPLITS}}
        _check_reproduced(reference, arrays, where)
        if not complete:
            meta = {
                "run_id": cfg.run.run_id,
                "weights_file": WEIGHTS[checkpoint],
                "weights_sha256": weights_sha,
                "encoder_sha256": encoder_sha256(encoder),
                "split_sha256": split_sha,
                "device": device.type,
                "eval_commit": commit(),
            }
            write_cache(run_dir, checkpoint, arrays, meta)
            info["extracted"] = True
    now = read_cache_meta(run_dir, checkpoint)
    nonfinite = bool(any(now["nonfinite"].values()))
    if audited:
        if not _audit_complete(run_dir, checkpoint):
            mask_spec = MASK_SPECS[cfg.run.pool_slug]
            used: list[ValMasks] = []
            v1, v2 = audit_views(
                encoder,
                splits.train.values,
                splits.medprobe_idx,
                mask_spec,
                device=device,
                on_masks=used.append,
            )
            (masks,) = used
            _write_audit(run_dir, checkpoint, v1, v2, masks)
            info["audit_written"] = True
            tick()
        nonfinite |= _views_nonfinite(*_load_audit(run_dir, checkpoint))
    record = None
    if attentive:
        if att_done:
            record = dict(previous)
        else:
            record = _fit_attentive(
                cfg, tokens, labels, weights_sha, nonfinite=nonfinite, device=device, beat=beat
            )
    info["nonfinite"] = nonfinite
    return info, record


def _gpu_sweep(
    run_dir: Path,
    cfg: RunConfig,
    *,
    device: torch.device,
    beat: Beat,
    data_root: Path,
    commit: Callable[[], str],
) -> dict:
    """A P sweep point (X9): pooled train + val of the truncation weights (``primary.pt``), in
    the one cache (``eval.cache.write_cache(splits=("train", "val"))``, so ``features/primary/``
    with ``meta.json`` last, swapped in atomically). ``load_train_data`` never opens the test
    split. The same G-A5 rules as a grid checkpoint: verified skip, recorded reference."""
    where = f"{cfg.run.run_id} sweep"
    weights_sha = sha256_file(run_dir / PRIMARY_PT)
    split_sha = split_set_sha256(cfg.run.dataset, data_root)
    old = read_cache_meta(run_dir, "primary")
    reference = old if _same_extraction(old, weights_sha, split_sha, SWEEP_SPLITS) else None
    info: dict[str, Any] = {
        "weights_file": PRIMARY_PT,
        "weights_sha256": weights_sha,
        "extracted": False,
    }
    if reference is not None and _cache_verified(run_dir, "primary", weights_sha, SWEEP_SPLITS):
        info["nonfinite"] = bool(any(reference["nonfinite"].values()))
        info["n_val"] = int(reference["split_sizes"]["val"])
        return info
    encoder, _ = load_encoder(run_dir, cfg, "primary", device=device, data_root=data_root)
    beat({})  # before the data load (the first window)
    td = load_train_data(cfg.run.pool_slug, cfg.run.dataset, data_root)  # never the test split
    beat({})
    pooled, _ = _extract(encoder, td, SWEEP_SPLITS, device=device, beat=beat, tokens=False)
    arrays = {**pooled, "train_y": _labels(td.train.y), "val_y": _labels(td.val.y)}
    _check_reproduced(reference, arrays, where)
    meta = {
        "run_id": cfg.run.run_id,
        "weights_file": PRIMARY_PT,
        "weights_sha256": weights_sha,
        "encoder_sha256": encoder_sha256(encoder),
        "split_sha256": split_sha,
        "device": device.type,
        "eval_commit": commit(),
    }
    write_cache(run_dir, "primary", arrays, meta, splits=SWEEP_SPLITS)
    info["extracted"] = True
    info["nonfinite"] = bool(any(read_cache_meta(run_dir, "primary")["nonfinite"].values()))
    info["n_val"] = int(arrays["val"].shape[0])
    return info


def _s_sweep_n_val(cfg: RunConfig, data_root: Path) -> int:
    """An S sweep point's n_val, the denominator of its head's ``val_metric = k / len(val)``: the
    manifest's val count, which ``registry.load_arrays`` holds the split to (no array is read)."""
    manifest = registry.read_manifest(cfg.run.dataset, data_root)
    if manifest is None:
        raise FileNotFoundError(f"{cfg.run.dataset}: no manifest under {data_root}")
    return int(manifest["split_counts"]["val"])


def _previous_stage(run_dir: Path) -> dict:
    """``eval/gpu_stage.json`` of an earlier attempt, or ``{}``; its ``wall_s`` must be a finite
    number >= 0 (it is carried forward, R5)."""
    try:
        doc = _read_json(run_dir / GPU_STAGE_FILE)
    except FileNotFoundError:
        return {}
    wall = doc.get("wall_s", 0.0)
    if isinstance(wall, bool) or not isinstance(wall, int | float) or not math.isfinite(wall):
        raise StageRefused(f"{run_dir / GPU_STAGE_FILE}: wall_s {wall!r} is not a finite number")
    if wall < 0:
        raise StageRefused(f"{run_dir / GPU_STAGE_FILE}: wall_s {wall!r} is negative")
    return doc


def time_eval_split_load(cfg: RunConfig, data_root: Path) -> float:
    """The wall seconds (``time.monotonic``) of :func:`gpu_stage`'s one ``load_eval_split``
    call, for ``cfg``'s dataset under ``data_root``.

    It exists **only** for the phase smoke's hang-window check (ruling R-T21a): the call beats
    only before and after, so ``runner.smoke`` holds it to 0.8 x ``runner.queue.HANG_S``. The
    loaded splits are dropped as soon as the call returns: no tensor leaves this function and
    nothing is computed from the test split, which stays read here, in the evaluation stage's
    module, only (R15)."""
    t0 = time.monotonic()
    load_eval_split(cfg, data_root)  # the result is not bound: freed on return
    return time.monotonic() - t0


def gpu_stage(
    run_dir: Path,
    cfg: RunConfig,
    *,
    device: torch.device | str,
    beat: Beat,
    data_root: Path,
) -> dict:
    """The run child's evaluation work, before ``done`` (X1; charged through the attempt's
    ``wall_s``, R5). Returns the record it writes to ``eval/gpu_stage.json``.

    Per planned checkpoint with weights (:func:`plan_checkpoints`):

    1. **Skip** when the cache is complete for these weights on these splits, its arrays re-hash
       to ``meta.json``'s sha256s (``load_cache(verify=True)``), and the audit and attentive work
       below is done too. A cache that is incomplete or stale is re-extracted; the old
       ``meta.json`` is read first, and a re-extraction of the same weights on the same splits must
       reproduce its pooled sha256s exactly, or :class:`DeterminismFailure` (G-A5; nothing is
       written).
    2. **Extract** with ``encode_pooled``, or, for the P seed-0 grid primary, ``encode_tokens``:
       one forward gives the pooled cache and the token sets, which stay in RAM.
    3. **Audit views** for Arm P primaries: ``audit.npz`` + ``audit.json`` in the cache dir.
    4. **Attentive** (P seed-0 grid primary): ``run_protocol(tokens, make_head=attentive_head,
       device=device, use_test=True)``; its counts and ``n_params`` go to the record. An earlier
       attempt's record for the same weights is reused, not refit.

    A diverged seed 0's ``"hfix"`` is recorded as ``{"hfix_diverged": true}`` and nothing is
    extracted for it (I2). A sweep records ``n_val`` (P: its cached val rows; S, which extracts
    nothing: the manifest's val count), so the CPU stage needs no data root.

    **Heartbeat (R-T27a).** ``beat({})`` runs before and after the data load, after every
    extraction chunk, after the audit and after every epoch of the attentive fit; the beat
    writer's own rate limit applies.

    **Wall time (R5).** ``wall_s`` accumulates: an earlier attempt's ``wall_s`` plus this call's
    monotonic wall time, never lowered. The file is rewritten after **each** checkpoint (and
    once for a plan without one), so a crash in the hfix checkpoint keeps the primary's finished
    attentive record for the next attempt.

    ``data_root`` has no default: a forgotten one would read the real ``<repo>/data``.
    """
    t0 = time.monotonic()
    run_dir, device = Path(run_dir), torch.device(device)
    summary = _read_json(run_dir / SUMMARY_FILE)
    plan = plan_checkpoints(cfg, summary)
    before = _previous_stage(run_dir)
    previous = before.get("attentive")
    commit = functools.cache(lambda: git_head(REPO_ROOT))
    checkpoints: dict[str, dict] = {}
    doc: dict[str, Any] = {"run_id": cfg.run.run_id, "checkpoints": checkpoints, "attentive": None}

    def flush() -> dict:  # returns the record as written (canonical_json rounds floats)
        doc["wall_s"] = float(before.get("wall_s", 0.0)) + (time.monotonic() - t0)
        _write_json(run_dir / GPU_STAGE_FILE, doc)
        return _read_json(run_dir / GPU_STAGE_FILE)

    beat({})
    if cfg.run.kind == "sweep":
        if plan:
            checkpoints["primary"] = _gpu_sweep(
                run_dir, cfg, device=device, beat=beat, data_root=data_root, commit=commit
            )
            doc["n_val"] = checkpoints["primary"]["n_val"]
        elif cfg.run.arm == "sup":
            doc["n_val"] = _s_sweep_n_val(cfg, data_root)
        return flush()
    data = functools.cache(lambda: load_eval_split(cfg, data_root))  # only if it extracts
    written = None
    for ckpt in plan:
        if ckpt == "hfix" and hfix_diverged(cfg, summary):
            checkpoints[ckpt] = {"hfix_diverged": True}  # RD-C2, I2: no hfix.pt
        else:
            checkpoints[ckpt], record = _gpu_checkpoint(
                run_dir,
                cfg,
                summary,
                ckpt,
                device=device,
                beat=beat,
                data_root=data_root,
                data=data,
                commit=commit,
                previous=previous,
            )
            if record is not None:
                doc["attentive"] = record
        written = flush()  # after each checkpoint (Minor 3)
    return flush() if written is None else written


# --------------------------------------------------------------------------- the CPU stage


def _refusal(threads: int | None) -> str | None:
    """Why the CPU stage may not run in this process, or None."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd != "":
        return (
            f"CUDA_VISIBLE_DEVICES={cvd!r}: the CPU stage runs with the GPU hidden "
            '(CUDA_VISIBLE_DEVICES="", X1), so it can never touch the GPU slot'
        )
    if isinstance(threads, bool) or not isinstance(threads, int) or threads != CPU_PROBE_THREADS:
        return (
            f"threads={threads!r}: the probe threads are a bit-pin, exactly the fingerprint's "
            f"cpu_probe_threads = {CPU_PROBE_THREADS} (G-A17); None is refused (G-A13)"
        )
    return None


def _refuse(where: str, why: str) -> int:
    print(f"{where}: refused: {why}", file=sys.stderr, flush=True)
    return EXIT_REFUSED


def _launch(run_dir: Path) -> dict[str, str]:
    """The run's launch provenance (05 cols 27-29): ``config_hash`` and the **first** start's
    ``code_commit`` ("HEAD at launch", col 28) and ``env_fingerprint``, never the eval's own."""
    try:
        meta = read_run_meta(run_dir)
    except MetaUnreadable as e:
        raise StageRefused(str(e)) from None
    if meta is None or not meta["starts"]:
        raise StageRefused(f"{run_dir}: no meta.json start (no launch provenance)")
    first = meta["starts"][0]
    return {
        "config_hash": meta.get("config_hash"),
        "code_commit": first.get("code_commit"),
        "env_fingerprint": first.get("env_fingerprint"),
    }


def _mediator_cells(
    run_dir: Path, cfg: RunConfig, summary: Mapping, checkpoint: str
) -> dict[str, str]:
    """05 cols 23-26 (G-A16): Arm P's from ``mediators.jsonl``, empty for sup and rand.

    ``rank_slope_e1`` is the one-epoch slope and ``realized_unstable_count`` the trajectory's
    count (None -> empty), both run-level; ``rankme_final`` / ``rankme_c_final`` are the snapshot
    at the evaluated weights' step: role ``primary`` for the primary, role ``hfix`` (Task 12: the
    cap's snapshot, where hfix.pt's weights are) for hfix."""
    if cfg.run.arm != "jepa":
        return dict.fromkeys(MEDIATOR_COLUMNS, "")
    snaps = read_snapshots(run_dir / MEDIATORS)
    role = "primary" if checkpoint == "primary" else "hfix"
    at = [s for s in snaps if role in s.roles]
    if not at:
        raise StageRefused(f"{run_dir / MEDIATORS}: no {role!r} snapshot for the {checkpoint} rows")
    traj = trajectory_summary(snaps, int(summary["spe"]))
    count = traj["realized_unstable_count"]
    return {
        "rank_slope_e1": format_cell(float(traj["one_epoch_slope"])),
        "rankme_final": format_cell(float(at[0].rankme)),
        "rankme_c_final": format_cell(float(at[0].rankme_c)),
        "realized_unstable_count": "" if count is None else str(int(count)),
    }


def _s_head_top1(run_dir: Path, z_test: np.ndarray, y_test: np.ndarray) -> float:
    """G-A15: Arm S's trained head on the pooled test features, on the CPU (``SupervisedNet`` is
    ``head(encoder(v).mean(1))``, so the head reads exactly the cached layer)."""
    head = torch.load(run_dir / PRIMARY_PT, map_location="cpu", weights_only=True)[S_HEAD]
    with torch.no_grad():
        logits = nn.functional.linear(torch.from_numpy(z_test), head["weight"], head["bias"])
    hits = int((logits.argmax(dim=1) == torch.from_numpy(y_test)).sum())
    return hits / int(y_test.shape[0])


def _gpu_attentive(run_dir: Path, weights_sha256: str, where: str) -> dict:
    try:
        doc = _read_json(run_dir / GPU_STAGE_FILE).get("attentive")
    except FileNotFoundError:
        doc = None
    if not _attentive_done(doc, weights_sha256):
        raise StageRefused(
            f"{where}: {GPU_STAGE_FILE} has no attentive result for these weights "
            "(re-run the GPU stage)"
        )
    return doc


def _checkpoint_rows(
    run_dir: Path, cfg: RunConfig, facts: Mapping, checkpoint: str, *, threads: int, commit: str
) -> list[dict[str, str]]:
    """One checkpoint's fits, its sidecar, and its rows (``eval.rows.endpoint_rows``)."""
    where = f"{cfg.run.run_id} {checkpoint}"
    endpoints = checkpoint_endpoints(cfg, facts, checkpoint)
    weights_sha = sha256_file(run_dir / WEIGHTS[checkpoint])
    arrays = load_cache(run_dir, checkpoint, weights_sha256=weights_sha)  # StaleCache: refused
    meta_raw = (cache_dir(run_dir, checkpoint) / META).read_bytes()
    meta = json.loads(meta_raw)
    z = {s: arrays[s] for s in SPLITS}
    y = {s: arrays[f"{s}_y"] for s in SPLITS}
    n_val, n_test, n_classes = (
        int(y["val"].shape[0]),
        int(y["test"].shape[0]),
        cfg.dataset.n_classes,
    )
    views = _load_audit(run_dir, checkpoint) if "retrieval" in endpoints else None
    views_bad = views is not None and _views_nonfinite(*views)
    # RD-A8 [frozen reading]: a non-finite value anywhere in the checkpoint's cache, the audit
    # views included (controller ruling), and no probe is fit: the train-majority shares stand in.
    nonfinite = bool(any(meta["nonfinite"][s] for s in SPLITS)) or views_bad
    audit = None
    if views is not None and not views_bad:  # finite views give the audit even then (sidecar)
        audit = dataclasses.asdict(audit_stats(views[0], views[1], cfg.run.cell_int, cfg.run.seed))
    att_doc = _gpu_attentive(run_dir, weights_sha, where) if "attentive" in endpoints else None
    if att_doc is not None and att_doc["nonfinite"] != nonfinite:
        raise StageRefused(f"{where}: the GPU stage's attentive non-finite flag disagrees")
    linear = knn = attentive = shares = None
    if nonfinite:
        shares = majority_shares(y["train"], y["val"], y["test"])
    else:
        linear = run_protocol(z, y, n_classes, _key(cfg), use_test=True, threads=threads)
        knn = knn_correct(z["train"], y["train"], z["test"], y["test"], n_classes)
        if att_doc is not None:
            attentive = _probe_result(att_doc, where)
    inputs = EndpointInputs(
        checkpoint, n_val, n_test, linear, knn, attentive, audit, nonfinite, shares
    )
    rows = endpoint_rows(cfg, facts, inputs, _mediator_cells(run_dir, cfg, facts, checkpoint))
    side: dict[str, Any] = {
        "run_id": cfg.run.run_id,
        "checkpoint": checkpoint,
        "weights_file": WEIGHTS[checkpoint],
        "weights_sha256": weights_sha,
        "cache_meta_sha256": hashlib.sha256(meta_raw).hexdigest(),
        "eval_commit": commit,
        "threads": threads,
        "n_val": n_val,
        "n_test": n_test,
        "nonfinite": nonfinite,
        "majority_shares": shares,
        "linear": _probe_doc(linear),
        "knn": None if knn is None else {str(k): int(c) for k, c in knn.items()},
    }
    if views is not None:
        side["audit"] = audit
    if att_doc is not None:
        side["attentive"] = {"n_params": att_doc["n_params"], **(_probe_doc(attentive) or {})}
    if cfg.run.arm == "sup" and checkpoint == "primary":
        test_ok = meta["nonfinite"]["test"] == 0  # a NaN row has no class to compare
        side["s_head_test_top1"] = _s_head_top1(run_dir, z["test"], y["test"]) if test_ok else None
    _write_json(sidecar_path(run_dir, checkpoint), side)  # before the rows are staged (G-A15)
    return rows


def _s_count(path: Path, n_val: int, where: str) -> tuple[bool, int]:
    """(finite, k) of an S sweep point: ``val_metric = k / n_val`` in the last ``train_log.csv``
    row, its repr cell read exactly (never the summary's %.12g); an empty (NaN) cell is
    non-finite, count 0.

    Validated as an integer count (Minor 5): ``k = round(value * n_val)`` must lie in
    ``[0, n_val]`` and give back the logged double exactly (``k / n_val == value``); anything
    else is no count of this val split and is refused."""
    rows = rows_as_dicts(decode_csv_lines(path.read_bytes()), path)
    if not rows:
        raise StageRefused(f"{where}: {path} has no rows")
    cell = rows[-1]["val_metric"]
    if cell == "":
        return False, 0
    value = float(cell)
    if not math.isfinite(value):
        return False, 0
    k = round(value * n_val)
    if not 0 <= k <= n_val or k / n_val != value:
        raise StageRefused(f"{where}: val_metric {cell} is not k/{n_val} for a count 0 <= k <= n")
    return True, k


def _recorded_n_val(run_dir: Path, where: str) -> int:
    """The sweep point's n_val as the GPU stage recorded it in ``eval/gpu_stage.json`` (so the
    CPU stage reads no data root)."""
    try:
        n_val = _read_json(run_dir / GPU_STAGE_FILE).get("n_val")
    except FileNotFoundError:
        n_val = None
    if not _is_count(n_val) or n_val == 0:
        raise StageRefused(f"{where}: {GPU_STAGE_FILE} records no n_val (re-run the GPU stage)")
    return n_val


def _sweep_point(run_dir: Path, cfg: RunConfig, summary: Mapping, *, threads: int) -> SweepPoint:
    """X9: one sweep point at its truncation (``runner.sweep.SweepPoint``)."""
    where = f"{cfg.run.run_id} sweep"
    stopped = summary["stopped_by"]
    n_val = _recorded_n_val(run_dir, where)
    if cfg.run.arm == "sup":
        finite, k = _s_count(run_dir / TRAIN_LOG, n_val, where)  # val_metric = k / len(val)
        return SweepPoint(cfg.run.run_id, cfg.lr, stopped, finite, n_val, None, k)
    arrays = load_cache(  # StaleCache: refused
        run_dir, "primary", weights_sha256=sha256_file(run_dir / PRIMARY_PT), splits=SWEEP_SPLITS
    )
    z = {"train": arrays["train"], "val": arrays["val"]}
    y = {"train": arrays["train_y"], "val": arrays["val_y"]}
    if int(y["val"].shape[0]) != n_val:
        raise StageRefused(f"{where}: the cache has {y['val'].shape[0]} val rows, n_val {n_val}")
    finite = not any(nonfinite_counts(z).values())
    if finite:
        # probe seed 0 only, its own streams (prereg:2069); the test split is never read
        result = run_protocol(
            z,
            y,
            cfg.dataset.n_classes,
            _key(cfg),
            use_test=False,
            probe_seeds=(0,),
            threads=threads,
        )
        val = {lr: int(result.val_correct[lr][0]) for lr in PROBE_LRS}
    else:  # RD-A8's values; the point is ineligible anyway (finite False)
        val = dict.fromkeys(
            PROBE_LRS, int(np.count_nonzero(y["val"] == _majority_class(y["train"])))
        )
    if not all(_is_count(c) and c <= n_val for c in val.values()):
        raise StageRefused(f"{where}: val counts {val} are not counts of {n_val} rows")
    return SweepPoint(cfg.run.run_id, cfg.lr, stopped, finite, n_val, val, max(val.values()))


def _cpu_stage(run_dir: Path, cfg: RunConfig, *, threads: int) -> int:
    if cfg.run.run_id != run_dir.name:
        raise StageRefused(f"{run_dir}: the config is run {cfg.run.run_id!r}")
    summary = _read_json(run_dir / SUMMARY_FILE)
    with _threads(threads):  # kNN and the S head too: every CPU number under the one pin
        if cfg.run.kind == "sweep":
            point = _sweep_point(run_dir, cfg, summary, threads=threads)
            write_point_record(run_dir, point)
            return EXIT_OK
        plan = plan_checkpoints(cfg, summary)
        if not plan:
            raise StageRefused(f"{run_dir}: a {cfg.run.kind} run (or a smoke run) has no rows")
        facts = {**summary, **_launch(run_dir)}
        commit = git_head(REPO_ROOT)
        rows: list[dict[str, str]] = []
        for ckpt in plan:
            if ckpt == "hfix" and hfix_diverged(cfg, summary):
                rows += hfix_diverged_rows(cfg, facts)  # RD-C2: no weights, nothing to fit
            else:
                rows += _checkpoint_rows(run_dir, cfg, facts, ckpt, threads=threads, commit=commit)
        stage_rows(run_dir, rows)  # after every sidecar; the rows stay authoritative (X5)
    return EXIT_OK


def cpu_stage(
    run_dir: Path,
    cfg: RunConfig,
    *,
    threads: int,
    root: Path = REPO_ROOT,
) -> int:
    """The uncharged CPU stage of one run (X1, R6); 0 when done, 3 when refused.

    Refuses unless ``CUDA_VISIBLE_DEVICES == ""`` and ``threads == CPU_PROBE_THREADS`` (the
    fingerprint's bit-pin, Minor 6; None is refused), and holds the run-dir lock for its whole
    run, so a second stage on the same run (or a live child) exits 3. Then:

    * a grid final, anchor or rand run: per planned checkpoint, the cache (``load_cache``,
      hash-checked) and, for Arm P primaries, the audit views; RD-A8 if any of them is
      non-finite, else the linear protocol (``use_test=True``, ``threads``), kNN, the audit's
      null (``audit_stats(cell_int, seed)``) and the GPU stage's attentive result; Arm S's head
      on the pooled test cache (``s_head_test_top1``). Each checkpoint's sidecar is written, then
      the rows of all checkpoints are staged as one batch (``results_io.stage_rows``);
    * a sweep point: ``eval/sweep_point.json`` (P: probe seed 0 only, ``use_test=False``, on the
      train + val cache; S: the count behind ``train_log.csv``'s repr ``val_metric``), its n_val
      the GPU stage's record.

    ``root`` is the R21 tree ``cfg`` was read from (``read_frozen_config(root=...)``); nothing is
    written under it: rows are staged in ``run_dir`` and ``COMMIT_STAGED`` appends them. No data
    root: the stage reads the run directory only.
    """
    run_dir = Path(run_dir)
    where = f"eval.stage cpu {run_dir.name}"
    why = _refusal(threads)
    if why is not None:
        return _refuse(where, why)
    if not run_dir.is_dir():
        return _refuse(where, f"{run_dir} is not a run directory")
    try:
        fd = acquire_run_lock(run_dir)
    except RunLocked as e:
        return _refuse(where, str(e))
    try:
        return _cpu_stage(run_dir, cfg, threads=threads)
    except (StageRefused, StaleCache) as e:
        return _refuse(where, str(e))
    finally:
        os.close(fd)


# --------------------------------------------------------------------------- P7


def _commit_and_gc(run_dir: Path, results_csv: Path, where: str, *, commit: bool) -> int:
    """R-T27c: what the queue does after a ``RE_EVAL``, under the run lock: ``commit_staged``
    (when ``commit``), then ``cache_gc.gc_run``. Three things are refused (3): a conflict with
    committed rows (``DuplicateKeyError``), a lock someone else holds, and a checkpoint the
    collection rule refuses (``GcRefused``, user decision §9.6; nothing is deleted). The queue's
    own ``GC`` blocks its row on that last one as well (X96 review I1)."""
    try:
        fd = acquire_run_lock(run_dir)
    except RunLocked as e:
        return _refuse(where, str(e))
    try:
        if commit:
            commit_staged(run_dir, results_csv)
        gc_run(run_dir, source=SOURCE)
    except DuplicateKeyError as e:
        return _refuse(where, f"the staged rows conflict with {results_csv}: {e}")
    except GcRefused as e:  # refused before anything was deleted; the run stays done
        return _refuse(where, f"gc refused: {e}")
    finally:
        os.close(fd)
    return EXIT_OK


def reeval(
    phase: str,
    *,
    runs_root: Path,
    queues: Sequence[Path] | None = None,
    root: Path = REPO_ROOT,
) -> int:
    """P7 (R4): :func:`cpu_stage` for every done run with missing rows, over the train rows of
    ``queues``; None means the committed phase queues ``root/configs/queues/p{2..6}*.csv``.

    **Queue row only: never run ``eval.stage reeval`` by hand alongside a live queue.** It writes
    ``results.csv`` and the status of runs the queue owns while they have no live child.

    "Missing" is ``results_io.missing_rows`` of the run's ``expected_rows`` against
    ``root/results/results.csv``; a run with no rows (a sweep point) is never re-evaluated. A run
    id listed in more than one queue file is taken once (the first listing). After each
    successful stage the staged rows are committed to that file and the run is collected
    (``commit_staged`` then ``cache_gc.gc_run``, R-T27c): P7's queue is one bench row, and the
    queue reconciles only its own rows, so nothing else would commit them. A ``done`` run whose
    rows are all committed but whose arrays are still on disk (a crash between the commit and the
    GC) is collected only: no stage, nothing committed. So a second P7 does nothing.

    Exit: 2 for a usage error (the phase, or a config of ``root`` that does not read). 3 and an
    immediate halt when a commit or GC is refused: staged rows that conflict with committed ones
    (``DuplicateKeyError``), a held run lock, or a checkpoint the collection rule refuses
    (``monitor.disk.GcRefused``, a symlink say, with nothing deleted). The queue then blocks the
    bench row and halts, as its own ``GC`` does on a refusal. Otherwise every such run is tried,
    and the result is 0 or the first non-zero stage exit.
    """
    if phase != P7:
        print(f"eval.stage reeval: usage: --phase {P7}, not {phase!r}", file=sys.stderr)
        return EXIT_USAGE
    why = _refusal(CPU_PROBE_THREADS)
    if why is not None:
        return _refuse("eval.stage reeval", why)
    root, runs = repo_path(root), repo_path(runs_root)
    paths = sorted(root.glob("configs/queues/p[2-6]*.csv")) if queues is None else list(queues)
    results_csv = root / "results" / "results.csv"
    results = read_results(results_csv)
    seen: set[str] = set()
    worst = EXIT_OK
    for path in paths:
        for row in read_queue(path):
            if row.kind != "train" or row.run_id in seen:
                continue
            seen.add(row.run_id)
            run_dir = runs / row.run_id
            status = read_status(run_dir) if run_dir.is_dir() else None
            if status is None or status["state"] not in DONE_STATES:
                continue
            where = f"eval.stage reeval {row.run_id}"
            try:
                cfg = read_frozen_config(row.run_id, root=root)
            except (ConfigError, OSError) as e:
                print(f"{where}: usage: config: {e}", file=sys.stderr)
                return EXIT_USAGE
            summary = _read_json(run_dir / SUMMARY_FILE)
            expected = expected_rows(
                row.run_id,
                kind=cfg.run.kind,
                hfix=cfg.horizon.hfix,
                hfix_diverged=hfix_diverged(cfg, summary),
                attentive=cfg.attentive,  # RD-C6
            )
            if not expected:
                continue  # a sweep point: no rows, never collected
            if not missing_rows(results, expected):
                # committed but not marked gc: arrays left by a crash between commit and GC, or
                # already deleted by a crash inside gc_run (which is idempotent: it finishes the job)
                if status["state"] == "done":
                    rc = _commit_and_gc(run_dir, results_csv, where, commit=False)
                    if rc != EXIT_OK:
                        return rc
                continue
            rc = cpu_stage(run_dir, cfg, threads=CPU_PROBE_THREADS, root=root)
            if rc == EXIT_OK:
                rc = _commit_and_gc(run_dir, results_csv, where, commit=True)
                if rc != EXIT_OK:
                    return rc  # a refused commit or GC halts P7
            elif worst == EXIT_OK:
                worst = rc
    return worst


# --------------------------------------------------------------------------- the CLI


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -I -m jepa_mu.eval.stage",
        description="The uncharged CPU evaluation stage (X1, R6): cpu RUN_DIR evaluates one run "
        "(the queue's RE_EVAL); reeval --phase p7 evaluates every done run with missing rows, "
        "then commits and collects it (queue row only: never run `eval.stage reeval` by hand "
        'alongside a live queue). Needs CUDA_VISIBLE_DEVICES="". Exit 0 done, 2 usage, '
        "3 refused.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    cpu = sub.add_parser("cpu", help="one run's CPU stage")
    cpu.add_argument("run_dir", metavar="RUN_DIR", type=Path)
    reeval_help = (
        "P7: every done run with missing rows. Queue row only: never run `eval.stage reeval` "
        "by hand alongside a live queue"
    )
    re = sub.add_parser("reeval", help=reeval_help, description=reeval_help)
    re.add_argument("--phase", required=True, help=P7)
    re.add_argument("--runs-root", type=Path, default=None, help="default: <repo>/runs")
    for p in (cpu, re):
        p.add_argument("--root", type=Path, default=None,
                       help="holds configs/ and results/ (default: the repository; R21)")  # fmt: skip
    args = ap.parse_args(argv)
    root = REPO_ROOT if args.root is None else repo_path(args.root)
    if args.cmd == "reeval":
        runs = repo_path(args.runs_root if args.runs_root is not None else "runs")
        return reeval(args.phase, runs_root=runs, root=root)
    run_dir = repo_path(args.run_dir)
    try:
        cfg = read_frozen_config(run_dir.name, root=root)
    except (ConfigError, OSError) as e:
        print(f"eval.stage cpu {run_dir.name}: usage: config: {e}", file=sys.stderr, flush=True)
        return EXIT_USAGE
    return cpu_stage(run_dir, cfg, threads=CPU_PROBE_THREADS, root=root)


if __name__ == "__main__":
    # Run the canonical module, not this ``__main__`` copy (as runner.run does).
    from jepa_mu.eval.stage import main as _main

    raise SystemExit(_main())
