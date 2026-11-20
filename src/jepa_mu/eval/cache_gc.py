"""Collecting an evaluated run, torch- and numpy-free (plan Task 27, ruling R-T27f).

**Why a module of its own.** After a run's rows are committed, the queue collects it (Task 22's
``GC``; P7 does the same, ``eval.stage.reeval``). The queue is a long-lived process that must
never load torch or numpy (R-T5a: ``import jepa_mu.runner.queue`` loads neither), and
``eval.cache`` needs numpy for the arrays. So the file-and-JSON half of the cache that collection
needs lives here: the layout constants, the ``meta.json`` validation (an orphaned old cache is
restored only if its meta is valid), the crash recovery, :func:`gc_cache` and :func:`gc_run`.
``eval.cache`` builds the array side on these and re-exports them (one home, as
``eval.lr_select`` is the LR rule's). Nothing here imports ``eval.stage`` or ``runner.queue``, so
the queue importing this module makes no import cycle.

**What collection deletes.** It deletes the pooled arrays (:func:`gc_cache`). Since the user's
decision of 2026-11-20 (user page §9.6, gate ledger Entry 9) it also deletes the training
checkpoints ``ckpt/last.pt``, ``ckpt/best.pt`` and ``ckpt/prev.pt``. The rule and its one
validated deleter live in ``monitor.disk`` (stdlib only, so this module stays torch- and
numpy-free), and the reasons are in that module's docstring. In short, nothing reads ``ckpt/``
after ``gc``. It keeps ``init.pt``, ``primary.pt``, ``hfix.pt``, every ``meta.json``, the audit
files, the logs and the records.

The cache's contract itself (what is cached, the directory swap, staleness) is documented in
``eval.cache``.
"""

import json
import os
import shutil
from collections.abc import Sequence
from pathlib import Path

from jepa_mu.monitor.disk import check_plan, collected_plan, delete_plan
from jepa_mu.runner.run import write_status
from jepa_mu.utils.log import event, fsync_dir

CHECKPOINTS = ("primary", "hfix")
SPLITS = ("train", "val", "test")
ARRAY_NAMES = (*SPLITS, *(f"{s}_y" for s in SPLITS))
AUDIT_FILES = ("audit.npz", "audit.json")  # written by the audit stage, kept by gc

# What the caller states about the extraction (``eval.cache.write_cache`` adds the rest).
_CALLER_KEYS = (
    "run_id",
    "weights_file",
    "weights_sha256",
    "encoder_sha256",
    "split_sha256",
    "device",
    "eval_commit",
)


def _array_names(splits: Sequence[str]) -> tuple[str, ...]:
    return (*splits, *(f"{s}_y" for s in splits))


def _nonempty_str(v: object) -> bool:
    return isinstance(v, str) and v != ""


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _valid_meta(meta: object, checkpoint: str) -> bool:
    """Shape and types of everything ``write_cache`` sets, so no reader can hit a KeyError. The
    split set is ``split_sizes``' keys; ``array_sha256`` and ``nonfinite`` must name exactly it."""
    if not isinstance(meta, dict) or meta.get("complete") is not True:
        return False
    sha, sizes, nonfinite = meta.get("array_sha256"), meta.get("split_sizes"), meta.get("nonfinite")
    if not isinstance(sizes, dict) or not sizes or not set(sizes) <= set(SPLITS):
        return False
    splits = tuple(s for s in SPLITS if s in sizes)
    return (
        all(_nonempty_str(meta.get(k)) for k in _CALLER_KEYS)
        and meta.get("checkpoint") == checkpoint
        and _nonempty_str(meta.get("layer"))
        and _is_int(meta.get("batch"))
        and isinstance(sha, dict)
        and set(sha) == set(_array_names(splits))
        and all(_nonempty_str(v) for v in sha.values())
        and all(_is_int(v) for v in sizes.values())
        and isinstance(nonfinite, dict)
        and set(nonfinite) == set(splits)
        and all(_is_int(v) for v in nonfinite.values())
    )


def _meta_at(d: Path, checkpoint: str) -> dict | None:
    try:
        meta = json.loads((d / "meta.json").read_text("utf-8"))
    except (OSError, ValueError):  # missing file or dir, or not JSON / not UTF-8
        return None
    return meta if _valid_meta(meta, checkpoint) else None


def _stale_dirs(features: Path, checkpoint: str = "*") -> list[Path]:
    """Leftover ``.{checkpoint}.tmp-*`` / ``.{checkpoint}.old-*`` dirs of a crashed rewrite."""
    return sorted(
        p for kind in ("tmp", "old") for p in features.glob(f".{checkpoint}.{kind}-*") if p.is_dir()
    )


def _recover_orphan(features: Path, checkpoint: str) -> None:
    """Undo a crash between ``write_cache``'s two renames: if ``features/{checkpoint}/`` is missing
    and a ``.{checkpoint}.old-*`` dir holds a valid meta, rename that dir back into place (the
    first by name if several). Then the caller's cleanup finds no orphan worth keeping."""
    final = features / checkpoint
    if final.exists():
        return
    for old in _stale_dirs(features, checkpoint):
        if ".old-" in old.name and _meta_at(old, checkpoint) is not None:
            os.replace(old, final)
            fsync_dir(features)
            return


def cached_arrays(run_dir: Path) -> list[Path]:
    """The array files :func:`gc_cache` would delete, ``features/*/*.npy``, sorted."""
    return sorted((Path(run_dir) / "features").glob("*/*.npy"))


def gc_cache(run_dir: Path) -> list[Path]:
    """Delete ``features/*/*.npy`` and return what was deleted (sorted). ``meta.json``,
    ``audit.npz`` and ``audit.json`` stay; an absent ``features`` directory is not an error.
    It also removes the stale ``.{checkpoint}.tmp-*`` and ``.old-*`` dirs of a crashed rewrite
    (not in the returned list), after first restoring an orphaned valid
    ``.old-*`` cache whose ``features/{checkpoint}/`` is missing."""
    features = Path(run_dir) / "features"
    for checkpoint in CHECKPOINTS:
        _recover_orphan(features, checkpoint)
    for stale in _stale_dirs(features):
        shutil.rmtree(stale, ignore_errors=True)
    gone = cached_arrays(run_dir)
    for p in gone:
        p.unlink()
    return gone


def gc_run(run_dir: Path, *, source: str) -> list[Path]:
    """The queue's ``GC`` of one run whose rows are committed (Task 22). The pooled arrays go
    (:func:`gc_cache`), and so do the training checkpoints (``monitor.disk.collected_plan``,
    user decision §9.6). ``meta.json``, the audit files and the weights files stay. Then one
    ``gc`` event, and state ``gc``. ``source`` is the event's writer (``"eval.stage"`` for P7;
    the queue's own name for Task 22).

    * **The event** lists every deleted path, the arrays then the checkpoints. Its ``bytes`` are
      the checkpoints' ``st_size``, as in ``monitor.disk.gc_apply``'s event.
    * **Returns** the same paths, in the same order.
    * **The order** is a refusal check, then the arrays, the checkpoints, the event, the state.
      The checkpoints are validated first (``monitor.disk.check_plan``), so a refused one (a
      symlink, say) raises ``monitor.disk.GcRefused`` with nothing deleted.
    * **Idempotent.** A crash before the state write repeats the collection harmlessly. A second
      call deletes nothing more and writes an event with no paths.

    The caller holds the run lock, as for any write to a run directory with no live child."""
    if not _nonempty_str(source):
        raise ValueError(f"source must be a non-empty string, got {source!r}")
    run_dir = Path(run_dir)
    ckpts = collected_plan(run_dir)
    check_plan(ckpts, run_dir, collected=True)  # refuse before the arrays go
    gone = gc_cache(run_dir)
    rels, freed = delete_plan(ckpts, run_dir, collected=True)
    paths = [*(p.relative_to(run_dir).as_posix() for p in gone), *rels]
    event(run_dir, "gc", source, paths=paths, bytes=freed)
    write_status(run_dir, state="gc")
    return [*gone, *ckpts]
