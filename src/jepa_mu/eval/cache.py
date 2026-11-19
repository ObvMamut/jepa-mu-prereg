"""The pooled-feature cache: ``runs/{run_id}/features/{checkpoint}/`` (digest A G-A5, G-A14, T16).

**What is cached.** One extraction pass's pooled features for the three splits, ``{train,val,
test}.npy`` float32 ``(n, d)`` C-order, and the labels ``{train,val,test}_y.npy`` int64
(``np.save``, never pickle). **Tokens are never written** (they are 6.94 GB for the largest cell
and live in RAM for the attentive stage; after a crash they are re-extracted and must reproduce
the recorded pooled bytes).

**Completeness.** ``meta.json`` is written **last**, by ``canonical_json``, and a directory
without a valid one is incomplete. "Valid" is checked by ``read_meta``: ``complete: true`` and every
key the writer sets, with the right types. A malformed meta (stripped keys, not JSON, wrong types)
is incomplete too, never a ``KeyError``.

**Atomic rewrite (directory swap).** ``write_cache`` never edits ``features/{checkpoint}/`` in
place. It writes every file (``meta.json`` last, each ``atomic_write_bytes``, so fsynced) into
``features/.{checkpoint}.tmp-<pid>/``, renames an existing cache to ``.{checkpoint}.old-<pid>``,
renames the tmp dir into place, fsyncs ``features/`` and only then deletes the old dir. A crash
at any point leaves either the old cache whole (its recorded ``array_sha256`` is what the G-A5
determinism check compares a re-extraction against) or the new one whole; the one window where
``features/{checkpoint}/`` is missing reads as "incomplete". ``write_cache`` and ``gc_cache``
remove stale ``.{checkpoint}.tmp-*`` and ``.{checkpoint}.old-*`` dirs. ``audit.npz`` and
``audit.json`` are carried into the new directory only if the old meta is valid and pins the same
``weights_sha256`` and ``split_sha256`` as the new one (a re-extraction of the same weights on the
same splits); otherwise they are dropped, and the audit stage must write them again.

**Orphan recovery.** A crash between the two renames leaves no ``features/{checkpoint}/`` and a valid
cache in ``.{checkpoint}.old-<pid>``. ``write_cache`` and ``gc_cache`` first rename such a dir back
(``_recover_orphan``), so ``read_meta`` sees the old meta again and the old ``array_sha256`` survives
for the determinism check; an orphan without a valid meta is just deleted.

**Contract for the evaluation stage (Task 27).** Treat both ``cache_complete(...) == False`` and a
``StaleCache`` from ``load_cache`` as "re-extract", and call ``read_meta`` **before** re-extracting:
the old meta's ``array_sha256`` is the reference the determinism comparison needs, and
``write_cache`` replaces it.

**Staleness.** ``meta.json`` pins the weights file's sha256 (G-A14: a silent science error is a
cache built from other weights than the checkpoint now on disk) and each array file's sha256.
``load_cache`` refuses a different weights sha, a missing array, or (``verify=True``) a changed
array byte, with ``StaleCache``; ``cache_complete`` answers the same question without raising.

**GC.** ``gc_cache`` deletes ``features/*/*.npy`` once the rows are verified (queue ``GC``). It
keeps ``meta.json``, ``audit.npz`` and ``audit.json`` (about 1 to 2 MB per run). A GC'd cache is
not "complete" any more (its arrays are gone), so a later re-evaluation re-extracts.

``audit.npz`` and ``audit.json`` are written by the audit stage, not here.

**Split sets.** The default is the three splits above. ``splits=("train", "val")`` is a P sweep
point's cache (X9: a sweep never reads the test split), in the same ``features/primary/`` (the
sweep's weights are its ``primary.pt``) and by the same writer and reader. The split set is the
keys of ``meta.json``'s ``split_sizes`` (so a three-split meta is byte-for-byte what it always
was), ``array_sha256`` and ``nonfinite`` must name exactly those splits, and ``load_cache`` /
``cache_complete`` refuse a cache whose split set is not the one asked for: a sweep cache never
reads as a grid run's, nor the reverse. A split set is an ordered, duplicate-free, non-empty
subset of ``SPLITS``, spelled in ``SPLITS`` order.
"""

import hashlib
import io
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import numpy as np

from jepa_mu.eval.protocol import EXTRACT_BATCH, LAYER
from jepa_mu.utils.hashing import canonical_json
from jepa_mu.utils.log import atomic_write_bytes, fsync_dir

CHECKPOINTS = ("primary", "hfix")
SPLITS = ("train", "val", "test")
ARRAY_NAMES = (*SPLITS, *(f"{s}_y" for s in SPLITS))
AUDIT_FILES = ("audit.npz", "audit.json")  # written by the audit stage, kept by gc

# What the caller states about the extraction (``write_cache`` adds the rest).
_CALLER_KEYS = (
    "run_id",
    "weights_file",
    "weights_sha256",
    "encoder_sha256",
    "split_sha256",
    "device",
    "eval_commit",
)
# What ``write_cache`` computes; a caller may not set these.
_WRITER_KEYS = (
    "checkpoint",
    "layer",
    "split_sizes",
    "array_sha256",
    "batch",
    "nonfinite",
    "complete",
)


class StaleCache(RuntimeError):
    """The cache is incomplete, built from other weights, or its bytes changed since it was
    written. The remedy is to re-extract; never to read it."""


def cache_dir(run_dir: Path, checkpoint: Literal["primary", "hfix"]) -> Path:
    """``run_dir/features/{checkpoint}/``."""
    if checkpoint not in CHECKPOINTS:
        raise ValueError(f"checkpoint must be one of {CHECKPOINTS}, got {checkpoint!r}")
    return Path(run_dir) / "features" / checkpoint


def nonfinite_counts(arrays: Mapping[str, np.ndarray]) -> dict[str, int]:
    """Per floating-point array, the number of **rows** with any NaN or inf (labels are skipped).

    A row is the unit the analysis acts on: a non-finite feature row makes the cell's value the
    majority-class one with ``note=nonfinite_features`` (T16), so the count is rows, not scalars.
    """
    out: dict[str, int] = {}
    for name, a in arrays.items():
        if np.issubdtype(a.dtype, np.floating):
            out[name] = int((~np.isfinite(a.reshape(a.shape[0], -1))).any(axis=1).sum())
    return out


def _npy_bytes(a: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, a, allow_pickle=False)
    return buf.getvalue()


def _split_set(splits: Sequence[str]) -> tuple[str, ...]:
    """``splits`` as a tuple, or ``ValueError`` unless it is a non-empty, duplicate-free subset of
    ``SPLITS`` in ``SPLITS`` order (one spelling per split set)."""
    got = tuple(splits)
    if not got or got != tuple(s for s in SPLITS if s in got) or len(set(got)) != len(got):
        raise ValueError(f"splits must be a non-empty subset of {SPLITS} in that order, got {got}")
    return got


def _array_names(splits: Sequence[str]) -> tuple[str, ...]:
    return (*splits, *(f"{s}_y" for s in splits))


def _meta_splits(meta: Mapping) -> tuple[str, ...]:
    """The split set a valid meta records: its ``split_sizes`` keys, in ``SPLITS`` order."""
    return tuple(s for s in SPLITS if s in meta["split_sizes"])


def _check_arrays(arrays: Mapping[str, np.ndarray], splits: tuple[str, ...]) -> dict[str, int]:
    """Validate names, dtypes, memory order and row counts; return the split sizes."""
    names = _array_names(splits)
    missing = [k for k in names if k not in arrays]
    extra = sorted(set(arrays) - set(names))
    if missing or extra:
        raise ValueError(f"cache arrays: missing {missing}, unexpected {extra}")
    sizes: dict[str, int] = {}
    for s in splits:
        x, y = arrays[s], arrays[f"{s}_y"]
        if x.shape[0] == 0:
            raise ValueError(f"{s}: no rows (an empty split cannot be cached)")
        if x.dtype != np.float32 or x.ndim != 2 or not x.flags.c_contiguous:
            raise ValueError(f"{s}: want (n, d) C-order float32, got {x.dtype} {x.shape}")
        if y.dtype != np.int64 or y.ndim != 1:
            raise ValueError(f"{s}_y: want (n,) int64, got {y.dtype} {y.shape}")
        if x.shape[0] != y.shape[0]:
            raise ValueError(f"{s}: {x.shape[0]} feature rows but {y.shape[0]} label rows")
        sizes[s] = int(x.shape[0])
    return sizes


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


def write_cache(
    run_dir: Path,
    checkpoint: Literal["primary", "hfix"],
    arrays: Mapping[str, np.ndarray],
    meta: Mapping,
    *,
    splits: Sequence[str] = SPLITS,
) -> Path:
    """Write the arrays, then ``meta.json`` last, as one directory swap (module docstring);
    return the cache directory.

    ``arrays`` has exactly the ``splits`` (default ``train, val, test``; float32 ``(n, d)``
    C-order, n >= 1) and their labels ``{split}_y`` (int64). ``meta`` must carry ``run_id,
    weights_file, weights_sha256, encoder_sha256, split_sha256, device, eval_commit`` as non-empty
    strings (extra keys are kept); the writer adds ``checkpoint, layer, split_sizes, array_sha256,
    batch, nonfinite`` (keyed by the splits) and ``complete: true``. If this raises, an existing
    cache is left as it was.
    """
    final = cache_dir(run_dir, checkpoint)
    splits = _split_set(splits)
    names = _array_names(splits)
    sizes = _check_arrays(arrays, splits)
    absent = [k for k in _CALLER_KEYS if k not in meta]
    reserved = [k for k in _WRITER_KEYS if k in meta]
    bad = [k for k in _CALLER_KEYS if k in meta and not _nonempty_str(meta[k])]
    if absent or reserved or bad:
        raise ValueError(
            f"cache meta: missing {absent}, writer-owned keys given {reserved}, "
            f"not non-empty strings {bad}"
        )
    features = final.parent
    features.mkdir(parents=True, exist_ok=True)
    _recover_orphan(features, checkpoint)
    for stale in _stale_dirs(features, checkpoint):
        shutil.rmtree(stale, ignore_errors=True)
    tmp = features / f".{checkpoint}.tmp-{os.getpid()}"
    old = features / f".{checkpoint}.old-{os.getpid()}"
    blobs = {k: _npy_bytes(arrays[k]) for k in names}
    full = {
        **meta,
        "checkpoint": checkpoint,
        "layer": LAYER,
        "split_sizes": sizes,
        "array_sha256": {k: hashlib.sha256(b).hexdigest() for k, b in blobs.items()},
        "batch": EXTRACT_BATCH,
        "nonfinite": nonfinite_counts({s: arrays[s] for s in splits}),
        "complete": True,
    }
    moved = False
    try:
        tmp.mkdir()
        for k in names:
            atomic_write_bytes(tmp / f"{k}.npy", blobs[k])
        # The audit sidecars are not part of the swap. Carry them over only for a re-extraction of
        # the same weights on the same splits (the determinism re-run), where they stay valid; for
        # other weights or splits, or an old cache whose meta is missing or invalid, a stale audit
        # must not sit next to the new features.
        old_meta = read_meta(run_dir, checkpoint)
        if old_meta is not None and all(
            old_meta[k] == meta[k] for k in ("weights_sha256", "split_sha256")
        ):
            for name in AUDIT_FILES:
                if (final / name).is_file():
                    atomic_write_bytes(tmp / name, (final / name).read_bytes())
        atomic_write_bytes(tmp / "meta.json", canonical_json(full).encode("utf-8"))
        if final.exists():
            os.replace(final, old)
            moved = True
        os.replace(tmp, final)
    except BaseException:
        if moved and not final.exists():
            os.replace(old, final)  # put the old cache back
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    fsync_dir(features)
    shutil.rmtree(old, ignore_errors=True)
    return final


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


def read_meta(run_dir: Path, checkpoint: Literal["primary", "hfix"]) -> dict | None:
    """The cache's ``meta.json`` as a dict, or None if it is missing, not JSON, not
    ``complete: true`` or malformed (a missing key or a wrong type). Does not look at the arrays.

    The evaluation stage calls this **before** re-extracting, to keep the old ``array_sha256`` for
    the determinism comparison (G-A5).
    """
    return _meta_at(cache_dir(run_dir, checkpoint), checkpoint)


def cache_complete(
    run_dir: Path,
    checkpoint: Literal["primary", "hfix"],
    *,
    weights_sha256: str,
    splits: Sequence[str] = SPLITS,
) -> bool:
    """True iff ``read_meta`` accepts the meta, it pins ``weights_sha256`` and the split set
    ``splits``, and every array file exists.

    False for a missing, torn, malformed or foreign-weights cache, for one of another split set
    and for one whose arrays were GC'd; all of them mean "extract again". **It does not hash the
    arrays** (``load_cache`` does).
    """
    splits = _split_set(splits)
    d = cache_dir(run_dir, checkpoint)
    meta = read_meta(run_dir, checkpoint)
    return (
        meta is not None
        and meta["weights_sha256"] == weights_sha256
        and _meta_splits(meta) == splits
        and all((d / f"{k}.npy").is_file() for k in _array_names(splits))
    )


def load_cache(
    run_dir: Path,
    checkpoint: Literal["primary", "hfix"],
    *,
    weights_sha256: str,
    verify: bool = True,
    splits: Sequence[str] = SPLITS,
) -> dict[str, np.ndarray]:
    """The arrays of ``splits`` (default all three: six arrays), or ``StaleCache`` if the cache
    is incomplete or malformed, pins other weights or another split set, lacks an array, or
    (``verify``) an array file's sha256 differs from ``meta.json``'s."""
    splits = _split_set(splits)
    d = cache_dir(run_dir, checkpoint)
    meta = read_meta(run_dir, checkpoint)
    if meta is None:
        raise StaleCache(f"{d}: incomplete (no valid complete meta.json)")
    if meta["weights_sha256"] != weights_sha256:
        raise StaleCache(
            f"{d}: built from weights {meta['weights_sha256']}, wanted {weights_sha256}"
        )
    if _meta_splits(meta) != splits:
        raise StaleCache(f"{d}: holds splits {_meta_splits(meta)}, wanted splits {splits}")
    out: dict[str, np.ndarray] = {}
    for k in _array_names(splits):
        try:
            raw = (d / f"{k}.npy").read_bytes()
        except FileNotFoundError:
            raise StaleCache(f"{d}: {k}.npy is missing") from None
        if verify and hashlib.sha256(raw).hexdigest() != meta["array_sha256"][k]:
            raise StaleCache(f"{d}: {k}.npy does not match its sha256 in meta.json")
        out[k] = np.load(io.BytesIO(raw), allow_pickle=False)
    return out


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
    gone = sorted(features.glob("*/*.npy"))
    for p in gone:
        p.unlink()
    return gone
