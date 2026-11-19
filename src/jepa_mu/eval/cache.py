"""The pooled-feature cache: ``runs/{run_id}/features/{checkpoint}/`` (digest A G-A5, G-A14, T16).

**What is cached.** One extraction pass's pooled features for the three splits, ``{train,val,
test}.npy`` float32 ``(n, d)`` C-order, and the labels ``{train,val,test}_y.npy`` int64
(``np.save``, never pickle). **Tokens are never written** (they are 6.94 GB for the largest cell
and live in RAM for the attentive stage; after a crash they are re-extracted and must reproduce
the recorded pooled bytes).

**Completeness.** ``meta.json`` is written **last**, by ``canonical_json``; a directory without it
is an interrupted write and counts as incomplete. ``write_cache`` removes any old ``meta.json``
*before* it touches an array, so a crash while rewriting can never leave an old meta vouching for
new, half-written arrays. Every file goes through ``atomic_write_bytes``.

**Staleness.** ``meta.json`` pins the weights file's sha256 (G-A14: a silent science error is a
cache built from other weights than the checkpoint now on disk) and each array file's sha256.
``load_cache`` refuses a different weights sha, a missing array, or (``verify=True``) a changed
array byte, with ``StaleCache``; ``cache_complete`` answers the same question without raising.

**GC.** ``gc_cache`` deletes ``features/*/*.npy`` once the rows are verified (queue ``GC``). It
keeps ``meta.json``, ``audit.npz`` and ``audit.json`` (about 1 to 2 MB per run). A GC'd cache is
not "complete" any more (its arrays are gone), so a later re-evaluation re-extracts.

``audit.npz`` and ``audit.json`` are written by the audit stage, not here.
"""

import hashlib
import io
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import numpy as np

from jepa_mu.eval.protocol import EXTRACT_BATCH, LAYER
from jepa_mu.utils.hashing import canonical_json
from jepa_mu.utils.log import atomic_write_bytes

CHECKPOINTS = ("primary", "hfix")
SPLITS = ("train", "val", "test")
ARRAY_NAMES = (*SPLITS, *(f"{s}_y" for s in SPLITS))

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


def _check_arrays(arrays: Mapping[str, np.ndarray]) -> dict[str, int]:
    """Validate names, dtypes, memory order and row counts; return the split sizes."""
    missing = [k for k in ARRAY_NAMES if k not in arrays]
    extra = sorted(set(arrays) - set(ARRAY_NAMES))
    if missing or extra:
        raise ValueError(f"cache arrays: missing {missing}, unexpected {extra}")
    sizes: dict[str, int] = {}
    for s in SPLITS:
        x, y = arrays[s], arrays[f"{s}_y"]
        if x.dtype != np.float32 or x.ndim != 2 or not x.flags.c_contiguous:
            raise ValueError(f"{s}: want (n, d) C-order float32, got {x.dtype} {x.shape}")
        if y.dtype != np.int64 or y.ndim != 1:
            raise ValueError(f"{s}_y: want (n,) int64, got {y.dtype} {y.shape}")
        if x.shape[0] != y.shape[0]:
            raise ValueError(f"{s}: {x.shape[0]} feature rows but {y.shape[0]} label rows")
        sizes[s] = int(x.shape[0])
    return sizes


def write_cache(
    run_dir: Path,
    checkpoint: Literal["primary", "hfix"],
    arrays: Mapping[str, np.ndarray],
    meta: Mapping,
) -> Path:
    """Write the six arrays, then ``meta.json`` last; return the cache directory.

    ``arrays`` has exactly ``train, val, test`` (float32 ``(n, d)`` C-order) and ``train_y, val_y,
    test_y`` (int64). ``meta`` must carry ``run_id, weights_file, weights_sha256, encoder_sha256,
    split_sha256, device, eval_commit`` (extra keys are kept); the writer adds ``checkpoint,
    layer, split_sizes, array_sha256, batch, nonfinite`` and ``complete: true``.
    """
    d = cache_dir(run_dir, checkpoint)
    sizes = _check_arrays(arrays)
    absent = [k for k in _CALLER_KEYS if k not in meta]
    reserved = [k for k in _WRITER_KEYS if k in meta]
    if absent or reserved:
        raise ValueError(f"cache meta: missing {absent}, writer-owned keys given {reserved}")
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").unlink(missing_ok=True)  # the old meta must not vouch for new arrays
    blobs = {k: _npy_bytes(arrays[k]) for k in ARRAY_NAMES}
    for k in ARRAY_NAMES:
        atomic_write_bytes(d / f"{k}.npy", blobs[k])
    full = {
        **meta,
        "checkpoint": checkpoint,
        "layer": LAYER,
        "split_sizes": sizes,
        "array_sha256": {k: hashlib.sha256(b).hexdigest() for k, b in blobs.items()},
        "batch": EXTRACT_BATCH,
        "nonfinite": nonfinite_counts({s: arrays[s] for s in SPLITS}),
        "complete": True,
    }
    atomic_write_bytes(d / "meta.json", canonical_json(full).encode("utf-8"))
    return d


def _read_meta(d: Path) -> dict | None:
    """The cache's ``meta.json`` if it exists, parses and says ``complete: true``; else None."""
    try:
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None
    return meta if isinstance(meta, dict) and meta.get("complete") is True else None


def cache_complete(
    run_dir: Path, checkpoint: Literal["primary", "hfix"], *, weights_sha256: str
) -> bool:
    """True iff ``meta.json`` is complete, pins ``weights_sha256``, and every array file exists.

    False for a missing, torn or foreign-weights cache and for one whose arrays were GC'd; all of
    them mean "extract again". It does not hash the arrays (``load_cache`` does).
    """
    d = cache_dir(run_dir, checkpoint)
    meta = _read_meta(d)
    return (
        meta is not None
        and meta.get("weights_sha256") == weights_sha256
        and all((d / f"{k}.npy").is_file() for k in ARRAY_NAMES)
    )


def load_cache(
    run_dir: Path,
    checkpoint: Literal["primary", "hfix"],
    *,
    weights_sha256: str,
    verify: bool = True,
) -> dict[str, np.ndarray]:
    """The six arrays, or ``StaleCache`` if the cache is incomplete, pins other weights, lacks an
    array, or (``verify``) an array file's sha256 differs from ``meta.json``'s."""
    d = cache_dir(run_dir, checkpoint)
    meta = _read_meta(d)
    if meta is None:
        raise StaleCache(f"{d}: incomplete (no complete meta.json)")
    if meta.get("weights_sha256") != weights_sha256:
        raise StaleCache(
            f"{d}: built from weights {meta.get('weights_sha256')}, wanted {weights_sha256}"
        )
    out: dict[str, np.ndarray] = {}
    for k in ARRAY_NAMES:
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
    ``audit.npz`` and ``audit.json`` stay; an absent ``features`` directory is not an error."""
    gone = sorted(Path(run_dir).glob("features/*/*.npy"))
    for p in gone:
        p.unlink()
    return gone
