"""Dataset registry, trust-on-first-use (TOFU) raw integrity, manifests, and the 03 §8.2 checks.

What this module guarantees (03 §0, §7, §8):

* ``raw/`` is written once, hashed into the manifest, and made read-only. Later calls re-hash
  and raise ``IntegrityError`` on any difference (changed, missing or unexpected file).
  A raw tree of ``RAW_LIST_MAX`` (1,000) files or fewer is recorded as the per-file
  ``raw_sha256`` map. A larger tree (SpeechCommands has ~105,800 clips) is recorded as
  ``raw_tree_sha256`` (sha256 of the sorted ``"<relpath>\\t<sha256>\\n"`` lines) plus
  ``raw_file_count``, which keeps the committed manifest small; the check is the same
  (a changed, missing or extra file changes the digest), only the diagnosis is coarser.
  An entry may carry a ``raw_digest(raw_dir) -> {name: sha256}`` hook that replaces the per-file
  hashing for datasets whose raw dir holds publisher-editable metadata next to the data (OpenML);
  the returned dict is recorded and checked in place of the per-file map. Without it nothing changes.
* ``processed/<slug>/<prep_version>/`` is a deterministic function of ``raw/`` plus code.
  ``prep_version`` is the sha256-12 of the prep function, its module, the shared data-layer
  helper modules and its config, so a preprocessing fix creates a new directory instead of
  overwriting the old generation. Within one ``prep_version`` a rebuild must reproduce the
  hashes already recorded in the manifest (a fresh checkout has the committed manifest but no
  ``processed/``); a difference is an ``IntegrityError``, never a re-pin. That also catches
  third-party library changes, which ``prep_version`` cannot see.
* ``manifests/<slug>.json`` (canonical JSON, committed) records every hash; ``verify`` runs
  checks 1-4 of 03 §8.2; ``rebuild_check`` is check 5 (delete + regenerate + byte-compare).

Contract for a dataset's ``prep(raw_dir, out_dir)`` (``out_dir`` is a fresh, empty directory;
write files with ``jepa_mu.data.io.write_npz``, ``jepa_mu.data.splits.write_index_file`` and
``canonical_json`` so bytes are stable; never ``np.savez``):

    train.npz val.npz test.npz   arrays ``x`` (float16/float32) and ``y`` (int64, dense in [0, C));
                                 extra arrays are allowed, floats must be finite
    splits/{train,val,test}.json index files (``write_index_file``): sorted indices into the
                                 full dataset, which must be pairwise disjoint and cover
                                 ``range(n_total)``
    medprobe.json                min(2048, n_train) indices into the *train split* (03 §5.3)
    mu_subsample.json            min(20000, n_train) indices into the train split (03 §5.1)
    norm_stats.json              train-split normalisation statistics
    observed_counts.json         the counts the prep measured in ``raw`` before splitting; must
                                 equal ``DatasetEntry.published_counts`` (check 2)
    manifest_extra.json          optional dict merged into the manifest top level (``label_map``,
                                 tabular level maps, ...); may not override registry-owned keys

Other files are allowed and are hashed into ``processed_sha256``.

``fetch(raw_dir)`` downloads into the directory it is given. The registry hands it a fresh
partial directory and only moves it to ``raw/<raw_subdir>`` once its hashes are recorded or
verified, so an interrupted or mismatching download is never installed. Resumable transfers
(``jepa_mu.data.download.fetch_url``) keep their ``.part`` files in ``<data_root>/downloads/``,
outside every raw dir, so the cache is never hashed.

Tasks 7-9 add datasets by calling ``register(DatasetEntry(...))`` at import time of their own
modules and listing those modules in ``ENTRY_MODULES`` (the CLI imports them). No network or
torch import happens here.
"""

import argparse
import hashlib
import importlib
import inspect
import json
import os
import re
import shutil
import stat
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from jepa_mu.data.splits import read_index_file
from jepa_mu.utils.hashing import canonical_json, sha256_file

MEDPROBE_K = 2048
MU_SUBSAMPLE_K = 20_000
RAW_LIST_MAX = 1000  # raw trees with more files than this are recorded as a digest + count
SPLITS = ("train", "val", "test")
OBSERVED_COUNTS = "observed_counts.json"
MANIFEST_EXTRA = "manifest_extra.json"
DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[3] / "data"
# Shared data-layer code whose source is part of every prep_version (sorted, defined once).
HELPER_MODULES = (
    "jepa_mu.data.io",
    "jepa_mu.data.spectro",
    "jepa_mu.data.splits",
    "jepa_mu.data.ts_common",
    "jepa_mu.utils.hashing",
    "jepa_mu.utils.numeric",
)
# Modules whose import registers dataset entries (Tasks 7-9 append here).
ENTRY_MODULES: tuple[str, ...] = (
    "jepa_mu.data.audiomnist",
    "jepa_mu.data.cifar",
    "jepa_mu.data.speech",
    "jepa_mu.data.tabular",
    "jepa_mu.data.ucr",
    "jepa_mu.data.uea",
)

_SLUG_RE = re.compile(r"[a-z0-9]+")
_SUBSETS = {"medprobe": MEDPROBE_K, "mu_subsample": MU_SUBSAMPLE_K}
_REQUIRED = (
    *(f"{s}.npz" for s in SPLITS),
    *(f"splits/{s}.json" for s in SPLITS),
    "medprobe.json",
    "mu_subsample.json",
    "norm_stats.json",
    OBSERVED_COUNTS,
)
# Manifest keys the registry owns; manifest_extra.json may not override them.
_OWNED = frozenset(
    {
        "name",
        "slot",
        "source_url",
        "loader",
        "retrieval_date",
        "license_note",
        "raw_sha256",
        "raw_tree_sha256",
        "raw_file_count",
        "published_counts",
        "split_counts",
        "split_sha256",
        "prep_version",
        "processed_sha256",
        "norm_stats_sha256",
        "class_histogram",
    }
)
_FLOAT_DTYPES = (np.dtype("float16"), np.dtype("float32"))


class IntegrityError(Exception):
    """A hash, count or invariant of 03 §8.2 failed. Always a hard abort, never a re-pin."""


@dataclass(frozen=True)
class DatasetEntry:
    """One dataset. ``fetch(raw_dir)`` downloads; ``prep(raw_dir, out_dir)`` builds processed/.

    ``published_counts`` is the pre-registered table (03 §1b.3); ``prep_config`` joins the
    prep source in ``prep_version``; ``meta`` supplies manifest provenance (``name``, ``slot``,
    ``source_url``, ``loader``, ``license_note``, optionally ``retrieval_date``);
    ``raw_subdir`` (default: the slug) is the directory under ``data/raw/`` that holds exactly
    this dataset's raw files, e.g. ``"ucr_uea/forda"``.

    ``raw_digest`` (default ``None``) replaces check 1's per-file hashing for a dataset whose raw
    dir mixes data with metadata that its publisher may edit without changing a data byte (OpenML's
    description, tags and recomputed qualities). It maps the raw dir to a ``{name: sha256}`` dict
    covering only the data-defining content; the registry records and re-checks that dict in the
    manifest's ``raw_sha256`` exactly as it would the per-file map (and applies the same
    ``RAW_LIST_MAX`` rule). The raw files are still stored and made read-only. With ``None`` every
    file is hashed as before, so a hook-less manifest is byte-identical to one written without
    this field. The hook must raise ``IntegrityError`` if the data-defining files are missing.
    """

    slug: str
    domain: str
    role: str
    fetch: Callable[[Path], None]
    prep: Callable[[Path, Path], None]
    published_counts: dict
    prep_config: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    raw_subdir: str | None = None
    raw_digest: Callable[[Path], dict[str, str]] | None = None


REGISTRY: dict[str, DatasetEntry] = {}


def register(entry: DatasetEntry) -> DatasetEntry:
    """Add ``entry`` to ``REGISTRY``; reject duplicate slugs and slugs outside ``[a-z0-9]+``."""
    if not _SLUG_RE.fullmatch(entry.slug):
        raise ValueError(f"slug {entry.slug!r} must match [a-z0-9]+ (03 §1b)")
    if entry.slug in REGISTRY:
        raise ValueError(f"slug {entry.slug!r} is already registered")
    sub = entry.raw_subdir
    if sub is not None and (Path(sub).is_absolute() or ".." in Path(sub).parts or not sub):
        raise ValueError(f"raw_subdir {sub!r} must be a relative path without '..'")
    REGISTRY[entry.slug] = entry
    return entry


def get_entry(slug: str) -> DatasetEntry:
    try:
        return REGISTRY[slug]
    except KeyError:
        raise KeyError(f"unknown dataset {slug!r}; registered: {sorted(REGISTRY)}") from None


# ------------------------------------------------------------------ paths and manifest I/O


def raw_dir(entry: DatasetEntry, data_root: Path) -> Path:
    return Path(data_root) / "raw" / (entry.raw_subdir or entry.slug)


def manifest_path(slug: str, data_root: Path) -> Path:
    return Path(data_root) / "manifests" / f"{slug}.json"


def processed_dir(slug: str, prep_ver: str, data_root: Path) -> Path:
    return Path(data_root) / "processed" / slug / prep_ver


def read_manifest(slug: str, data_root: Path) -> dict | None:
    p = manifest_path(slug, data_root)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _write_manifest(slug: str, data_root: Path, manifest: dict) -> None:
    p = manifest_path(slug, data_root)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(canonical_json(manifest), encoding="utf-8")
    os.replace(tmp, p)  # atomic: a crash never leaves a half-written manifest


def _module_source(name: str) -> str:
    """Full source text of an importable module (the seam tests patch to simulate an edit)."""
    return inspect.getsource(importlib.import_module(name))


def prep_version(entry: DatasetEntry) -> str:
    """sha256-12 of everything that decides the processed bytes (03 §7 rule ii).

    Hashed: the prep function's source, the full source of the module that defines it, the
    full source of every module in ``HELPER_MODULES`` (splits, index/npz writers, canonical
    JSON, rounding), and ``prep_config``. A change to any of them gives a new directory
    instead of silently re-generating the old one.

    Limit: third-party code (numpy, sklearn, aeon, ...) cannot be hashed this way. That is
    what ``build_processed`` backstops: with an unchanged ``prep_version``, a rebuild must
    reproduce the hashes recorded in the committed manifest, so a library change that alters
    the bytes is an ``IntegrityError``, not a silent re-pin.
    """
    module = inspect.getmodule(entry.prep)
    try:
        fn_source = inspect.getsource(entry.prep)
        if module is None:
            raise TypeError("defining module not found")
        prep_module = _module_source(module.__name__)
        helpers = {name: _module_source(name) for name in HELPER_MODULES}
    except (OSError, TypeError) as e:
        raise ValueError(f"cannot read source for prep of {entry.slug!r}: {e}") from e
    blob = canonical_json(
        {
            "prep": fn_source,
            "prep_module": prep_module,
            "helpers": helpers,
            "config": entry.prep_config,
        }
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


# ------------------------------------------------------------------ file helpers


def _hash_tree(root: Path) -> dict[str, str]:
    """sha256 of every file under ``root``, keyed by sorted relative posix path."""
    return {
        p.relative_to(root).as_posix(): sha256_file(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _make_readonly(root: Path) -> None:
    for p in [*root.rglob("*"), root]:
        if not p.is_symlink():
            p.chmod(stat.S_IMODE(p.stat().st_mode) & ~0o222)


def _rmtree(path: Path) -> None:
    """``shutil.rmtree`` that also removes read-only trees (a read-only dir blocks unlinking).

    Only directories are chmodded; file modes are left alone (see below)."""
    for p in [path, *path.rglob("*")]:
        # Directories only: unlinking needs write permission on the directory, not the file.
        # A file may be hard-linked into an installed sibling raw dir (SC), and chmod acts on
        # the shared inode.
        if p.is_dir() and not p.is_symlink():
            p.chmod(stat.S_IMODE(p.stat().st_mode) | 0o700)
    shutil.rmtree(path)


def raw_files(entry: DatasetEntry, root: Path) -> dict[str, str]:
    """What check 1 compares: the entry's ``raw_digest`` of ``root``, else every file's sha256."""
    return entry.raw_digest(root) if entry.raw_digest is not None else _hash_tree(root)


def _diff(recorded: dict[str, str], actual: dict[str, str]) -> str:
    changed = sorted(k for k in recorded.keys() & actual.keys() if recorded[k] != actual[k])
    missing = sorted(recorded.keys() - actual.keys())
    extra = sorted(actual.keys() - recorded.keys())
    parts = [f"{label}: {', '.join(names)}" for label, names in
             (("changed", changed), ("missing", missing), ("unexpected", extra)) if names]  # fmt: skip
    return "; ".join(parts)


def _fail(slug: str, check: str, msg: str) -> IntegrityError:
    return IntegrityError(f"[{slug}] {check}: {msg}")


# ------------------------------------------------------------------ raw: TOFU


def ensure_raw(slug: str, data_root: Path) -> Path:
    """Download once, record sha256 per raw file (TOFU), make it read-only; verify thereafter.

    First call: ``fetch`` into a partial directory, hash it into the manifest, move it to
    ``raw/``. If the manifest already holds hashes but ``raw/`` is gone (a fresh checkout), the
    re-download must reproduce them exactly or it is discarded and ``IntegrityError`` raised.
    """
    entry = get_entry(slug)
    raw = raw_dir(entry, data_root)
    manifest = read_manifest(slug, data_root) or {}
    recorded = _recorded_raw(manifest)

    if raw.exists():
        if recorded is None:
            raise _fail(slug, "check 1 (raw)", f"{raw} exists but the manifest has no hashes")
        _check_raw(slug, recorded, raw_files(entry, raw))
        _make_readonly(raw)  # idempotent: repairs a crash between the move and the chmod
        return raw

    partial = raw.parent / f".{raw.name}.partial"
    if partial.exists():
        _rmtree(partial)
    partial.mkdir(parents=True)
    try:
        entry.fetch(partial)
        if not any(p.is_file() for p in partial.rglob("*")):
            raise _fail(slug, "check 1 (raw)", "fetch produced no files")
        actual = raw_files(entry, partial)
        if recorded is not None:
            _check_raw(slug, recorded, actual)
        else:
            manifest.setdefault("name", entry.meta.get("name", slug))
            for key in ("slot", "source_url", "loader", "license_note"):
                manifest.setdefault(key, entry.meta.get(key))
            manifest.setdefault(
                "retrieval_date",
                entry.meta.get("retrieval_date", datetime.now(UTC).date().isoformat()),
            )
            for key in ("raw_sha256", "raw_tree_sha256", "raw_file_count"):
                manifest.pop(key, None)
            manifest.update(_raw_record(actual))
            manifest["published_counts"] = entry.published_counts
            _write_manifest(slug, data_root, manifest)  # before the move: see module docstring
        os.replace(partial, raw)
    except BaseException:
        if partial.exists():
            _rmtree(partial)
        raise
    _make_readonly(raw)
    return raw


def _raw_record(files: dict[str, str]) -> dict[str, Any]:
    """The manifest fragment for a raw tree: the per-file map, or digest + count if it is large."""
    if len(files) <= RAW_LIST_MAX:
        return {"raw_sha256": files}
    bad = [k for k in files if "\t" in k or "\n" in k]
    if bad:
        raise IntegrityError(f"raw file names may not contain tab or newline: {bad[:3]}")
    lines = "".join(f"{k}\t{files[k]}\n" for k in sorted(files))
    return {
        "raw_tree_sha256": hashlib.sha256(lines.encode("utf-8")).hexdigest(),
        "raw_file_count": len(files),
    }


def _recorded_raw(manifest: dict) -> dict[str, Any] | None:
    """The raw-tree record of a manifest (either form), or None if it has none."""
    if "raw_sha256" in manifest:
        return {"raw_sha256": manifest["raw_sha256"]}
    if "raw_tree_sha256" in manifest and "raw_file_count" in manifest:
        return {k: manifest[k] for k in ("raw_tree_sha256", "raw_file_count")}
    return None


def _check_raw(slug: str, recorded: dict[str, Any], actual: dict[str, str]) -> None:
    """Check 1: the hashed tree ``actual`` must equal the manifest's record, in either form."""
    now = _raw_record(actual)
    if recorded == now:
        return
    if "raw_sha256" in recorded and "raw_sha256" in now:
        detail = _diff(recorded["raw_sha256"], actual)
    elif "raw_tree_sha256" in recorded and "raw_tree_sha256" in now:
        detail = (
            f"tree digest {now['raw_tree_sha256'][:12]}... != recorded "
            f"{recorded['raw_tree_sha256'][:12]}... ({now['raw_file_count']} files now, "
            f"{recorded['raw_file_count']} recorded)"
        )
    else:  # the file count crossed RAW_LIST_MAX, so the two forms cannot be compared directly
        recorded_count = recorded.get("raw_file_count", len(recorded.get("raw_sha256", {})))
        detail = f"{len(actual)} files now, {recorded_count} recorded"
    raise _fail(
        slug,
        "check 1 (raw hashes)",
        f"{detail}. A changed upstream file means the pinned version no "
        "longer exists: an alternate-slot event, never a silent re-pin.",
    )


# ------------------------------------------------------------------ processed


def _run_prep(entry: DatasetEntry, raw: Path, out: Path) -> None:
    if out.exists():
        _rmtree(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir()
    entry.prep(raw, out)


def _load_arrays(out: Path) -> dict[str, dict[str, np.ndarray]]:
    arrays = {}
    for s in SPLITS:
        with np.load(out / f"{s}.npz", allow_pickle=False) as z:
            arrays[s] = {k: z[k] for k in z.files}
    return arrays


def _class_histogram(arrays: dict[str, dict[str, np.ndarray]]) -> dict[str, dict[str, int]]:
    hist = {}
    for s, a in arrays.items():
        labels, counts = np.unique(a["y"], return_counts=True)
        hist[s] = {str(int(label)): int(c) for label, c in zip(labels, counts, strict=True)}
    return hist


def _dedicated_keys() -> set[str]:
    return {f"splits/{s}.json" for s in SPLITS} | {"medprobe.json", "mu_subsample.json",
                                                    "norm_stats.json"}  # fmt: skip


def _processed_fields(slug: str, out: Path) -> dict[str, Any]:
    """Manifest fields derived from a freshly built processed directory."""
    files = _hash_tree(out)
    missing = [r for r in _REQUIRED if r not in files]
    if missing:
        raise _fail(slug, "build", f"prep did not produce: {', '.join(missing)}")
    fields: dict[str, Any] = {
        "split_sha256": {
            **{s: files[f"splits/{s}.json"] for s in SPLITS},
            **{k: files[f"{k}.json"] for k in _SUBSETS},
        },
        "norm_stats_sha256": files["norm_stats.json"],
        "processed_sha256": {k: v for k, v in files.items() if k not in _dedicated_keys()},
        "split_counts": {
            s: int(read_index_file(out / "splits" / f"{s}.json").size) for s in SPLITS
        },
        "class_histogram": _class_histogram(_load_arrays(out)),
    }
    extra_path = out / MANIFEST_EXTRA
    if extra_path.exists():
        extra = json.loads(extra_path.read_text(encoding="utf-8"))
        clash = sorted(set(extra) & _OWNED)
        if clash:
            raise _fail(slug, "build", f"{MANIFEST_EXTRA} may not set registry-owned keys {clash}")
        fields.update(extra)
    return fields


_MANIFEST_KEYS = (
    "published_counts", "split_counts", "split_sha256", "prep_version",
    "processed_sha256", "norm_stats_sha256", "class_histogram",
)  # fmt: skip


def _require_keys(slug: str, manifest: dict) -> None:
    """A hand-edited or truncated manifest is an IntegrityError, not a KeyError."""
    missing = [k for k in _MANIFEST_KEYS if k not in manifest]
    if _recorded_raw(manifest) is None:
        missing.append("raw_sha256 (or raw_tree_sha256 + raw_file_count)")
    sha = manifest.get("split_sha256")
    if isinstance(sha, dict):
        missing += [f"split_sha256.{k}" for k in (*SPLITS, *_SUBSETS) if k not in sha]
    if missing:
        raise _fail(slug, "manifest", f"missing keys {missing}")


def _recorded_processed_hashes(slug: str, manifest: dict) -> dict[str, str]:
    _require_keys(slug, manifest)
    files = dict(manifest["processed_sha256"])
    for s in SPLITS:
        files[f"splits/{s}.json"] = manifest["split_sha256"][s]
    for k in _SUBSETS:
        files[f"{k}.json"] = manifest["split_sha256"][k]
    files["norm_stats.json"] = manifest["norm_stats_sha256"]
    return files


def build_processed(slug: str, data_root: Path) -> Path:
    """Build ``processed/<slug>/<prep_version>/`` from ``raw/`` and record its hashes.

    Idempotent. A different ``prep_version`` is a new generation: it gets its own directory,
    old ones are kept, and the manifest is re-pinned to it. With the *same* ``prep_version`` the
    manifest's recorded hashes are authoritative: a rebuild (fresh checkout, deleted
    ``processed/``) must reproduce them byte for byte or ``IntegrityError`` is raised and
    nothing is written. The build happens in a scratch directory and is checked there; only a
    passing build is moved into place.
    """
    entry = get_entry(slug)
    raw = ensure_raw(slug, data_root)
    pv = prep_version(entry)
    out = processed_dir(slug, pv, data_root)
    manifest = read_manifest(slug, data_root) or {}
    pinned = manifest.get("prep_version") == pv and "processed_sha256" in manifest

    if pinned and out.exists():
        verify(slug, data_root)
        return out

    scratch = out.parent / f".build-{pv}"
    try:
        _run_prep(entry, raw, scratch)  # inside the try: a failing prep leaves no scratch dir
        actual = _hash_tree(scratch)
        if pinned:
            recorded = _recorded_processed_hashes(slug, manifest)
            if actual != recorded:
                raise _fail(
                    slug,
                    "build",
                    f"rebuild under unchanged prep_version {pv} differs from the manifest "
                    f"({_diff(recorded, actual)}). Library or environment drift? A re-pin "
                    "needs a new prep_version (03 §7 rule ii).",
                )
        if out.exists() and actual != _hash_tree(out):
            raise _fail(slug, "build", f"{out} differs from a fresh build: prep is not "
                        "deterministic for this prep_version")  # fmt: skip
        candidate = {**manifest, "prep_version": pv, **_processed_fields(slug, scratch)}
        _verify_manifest(entry, candidate, data_root, processed=scratch)
        if out.exists():
            _rmtree(scratch)
        else:
            os.replace(scratch, out)
    except BaseException:
        if scratch.exists():
            _rmtree(scratch)
        raise
    _write_manifest(slug, data_root, candidate)
    return out


def rebuild_check(slug: str, data_root: Path) -> None:
    """03 §8.2 check 5: regenerate processed/ from raw/ elsewhere and byte-compare all hashes."""
    entry = get_entry(slug)
    manifest = read_manifest(slug, data_root)
    if not manifest or "processed_sha256" not in manifest:
        raise _fail(slug, "check 5 (determinism)", "not built; run fetch first")
    _check_prep_version(entry, manifest)
    raw = ensure_raw(slug, data_root)
    scratch = processed_dir(slug, manifest["prep_version"], data_root).parent / ".rebuild-check"
    try:
        _run_prep(entry, raw, scratch)
        actual = _hash_tree(scratch)
    finally:
        if scratch.exists():
            _rmtree(scratch)
    recorded = _recorded_processed_hashes(slug, manifest)
    if actual != recorded:
        raise _fail(slug, "check 5 (determinism)", f"rebuild differs from the manifest: "
                    f"{_diff(recorded, actual)}")  # fmt: skip


# ------------------------------------------------------------------ verify (03 §8.2, checks 1-4)


def _check_prep_version(entry: DatasetEntry, manifest: dict) -> None:
    pv = prep_version(entry)
    if manifest.get("prep_version") != pv:
        raise _fail(
            entry.slug,
            "prep_version",
            f"manifest has {manifest.get('prep_version')!r} but the registered prep hashes to "
            f"{pv!r}; rebuild (build_processed) or restore the code",
        )


def verify(slug: str, data_root: Path) -> None:
    """Run 03 §8.2 checks 1-4 against the manifest; raise ``IntegrityError`` on any failure."""
    entry = get_entry(slug)
    manifest = read_manifest(slug, data_root)
    if not manifest or "processed_sha256" not in manifest:
        raise _fail(slug, "verify", "not built; run fetch first")
    _verify_manifest(entry, manifest, data_root)


def _verify_manifest(
    entry: DatasetEntry, manifest: dict, data_root: Path, processed: Path | None = None
) -> None:
    """Checks 1-4. ``processed`` overrides the directory (used to vet a scratch build)."""
    slug = entry.slug
    _require_keys(slug, manifest)
    _check_prep_version(entry, manifest)

    # Check 1: raw hashes.
    raw = raw_dir(entry, data_root)
    if not raw.is_dir():
        raise _fail(slug, "check 1 (raw hashes)", f"{raw} is missing")
    _check_raw(slug, _recorded_raw(manifest), raw_files(entry, raw))

    # Check 3a: every processed file (incl. all index files) hash-matches the manifest.
    out = processed or processed_dir(slug, manifest["prep_version"], data_root)
    if not out.is_dir():
        raise _fail(slug, "check 3 (files)", f"{out} is missing")
    recorded = _recorded_processed_hashes(slug, manifest)
    actual = _hash_tree(out)
    if actual != recorded:
        raise _fail(slug, "check 3 (file hashes)", _diff(recorded, actual))
    arrays = _load_arrays(out)
    labels = {s: arrays[s]["y"] for s in SPLITS}

    # Check 2: published counts.
    _check_published(entry, manifest, out, labels)

    # Check 3b: split sanity.
    sizes = _check_splits(slug, manifest, out, labels)

    # Check 4: tensor sanity.
    _check_tensors(slug, arrays, sizes, manifest)

    hist = _class_histogram(arrays)
    if canonical_json(hist) != canonical_json(manifest["class_histogram"]):
        raise _fail(slug, "check 4 (histogram)", "class_histogram differs from the manifest")
    extra_path = out / MANIFEST_EXTRA
    if extra_path.exists():
        for k, v in json.loads(extra_path.read_text(encoding="utf-8")).items():
            if canonical_json(manifest.get(k)) != canonical_json(v):
                raise _fail(
                    slug, "check 3 (extra)", f"manifest[{k!r}] differs from {MANIFEST_EXTRA}"
                )


def _check_published(entry: DatasetEntry, manifest: dict, out: Path, labels: dict) -> None:
    slug, want = entry.slug, canonical_json(entry.published_counts)
    if canonical_json(manifest.get("published_counts")) != want:
        raise _fail(slug, "check 2 (published counts)", f"manifest has "
                    f"{manifest.get('published_counts')}, registry pre-registers "
                    f"{entry.published_counts}")  # fmt: skip
    observed = json.loads((out / OBSERVED_COUNTS).read_text(encoding="utf-8"))
    if canonical_json(observed) != want:
        raise _fail(slug, "check 2 (published counts)", f"prep observed {observed} in raw, "
                    f"pre-registered {entry.published_counts}")  # fmt: skip
    if "classes" in entry.published_counts:
        measured = int(np.unique(np.concatenate(list(labels.values()))).size)
        if measured != entry.published_counts["classes"]:
            raise _fail(slug, "check 2 (published counts)", f"classes: labels hold {measured}, "
                        f"pre-registered {entry.published_counts['classes']}")  # fmt: skip


def _check_splits(slug: str, manifest: dict, out: Path, labels: dict) -> dict[str, int]:
    check = "check 3 (splits)"
    idx = {s: read_index_file(out / "splits" / f"{s}.json") for s in SPLITS}
    for s, a in idx.items():
        if a.size and (a[0] < 0 or (np.diff(a) <= 0).any()):
            raise _fail(slug, check, f"splits/{s}.json is not sorted, unique and non-negative")
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1 :]:
            shared = np.intersect1d(idx[a], idx[b]).size
            if shared:
                raise _fail(slug, check, f"{a} and {b} are not disjoint ({shared} shared indices)")
    total = sum(a.size for a in idx.values())
    if not np.array_equal(np.sort(np.concatenate(list(idx.values()))), np.arange(total)):
        raise _fail(slug, check, f"the union of the splits does not cover range({total})")
    sizes = {s: int(a.size) for s, a in idx.items()}
    if sizes != manifest["split_counts"]:
        raise _fail(slug, check, f"split_counts {manifest['split_counts']} != index files {sizes}")
    for s in SPLITS:
        if labels[s].shape[0] != sizes[s]:
            raise _fail(
                slug, check, f"{s}.npz has {labels[s].shape[0]} rows, index file {sizes[s]}"
            )
    classes = np.unique(np.concatenate(list(labels.values())))
    for s in SPLITS:
        absent = np.setdiff1d(classes, labels[s])
        if absent.size:
            raise _fail(slug, check, f"class(es) {absent.tolist()} absent from {s}")
    for name in _SUBSETS:
        _check_subset(slug, check, name, read_index_file(out / f"{name}.json"), sizes["train"])
    return sizes


def _check_subset(slug: str, check: str, name: str, sub: np.ndarray, n: int) -> None:
    """``name``.json must hold min(k, n) sorted unique indices into the n-row train split."""
    k = _SUBSETS[name]
    ok = sub.size == min(k, n) and (sub.size == 0 or (sub[0] >= 0 and sub[-1] < n))
    if not ok or (sub.size > 1 and (np.diff(sub) <= 0).any()):
        raise _fail(slug, check, f"{name}.json must be min({k}, {n}) = {min(k, n)} sorted "
                    f"unique indices into the train split")  # fmt: skip


def _check_tensors(slug: str, arrays: dict, sizes: dict[str, int], manifest: dict) -> None:
    check = "check 4 (tensors)"
    tails = set()
    for s in SPLITS:
        a = arrays[s]
        if "x" not in a or "y" not in a:
            raise _fail(slug, check, f"{s}.npz needs arrays 'x' and 'y', has {sorted(a)}")
        for name, arr in a.items():
            if arr.dtype.kind == "f":
                if arr.dtype not in _FLOAT_DTYPES:
                    raise _fail(slug, check, f"{s}.npz[{name}] dtype {arr.dtype}, want float16/32")
                if not np.isfinite(arr).all():
                    raise _fail(
                        slug, check, f"{s}.npz[{name}] has non-finite values: all must be finite"
                    )
        if a["x"].dtype.kind != "f":
            raise _fail(slug, check, f"{s}.npz[x] dtype {a['x'].dtype}, want float16/32")
        if a["y"].dtype != np.int64 or a["y"].ndim != 1:
            raise _fail(
                slug, check, f"{s}.npz[y] dtype/shape {a['y'].dtype}{a['y'].shape}, want 1-D int64"
            )
        if a["x"].shape[0] != a["y"].shape[0]:
            raise _fail(slug, check, f"{s}.npz x and y have different lengths")
        tails.add(a["x"].shape[1:])
        if "cat" in a:
            _check_cat(slug, s, a, manifest)
        else:
            _require_cat(slug, check, s, a, manifest)
    if len(tails) != 1:
        raise _fail(slug, check, f"x shapes differ across splits: {sorted(map(str, tails))}")
    classes = np.unique(np.concatenate([arrays[s]["y"] for s in SPLITS]))
    if not np.array_equal(classes, np.arange(classes.size)):
        raise _fail(slug, check, "labels are not dense in [0, C)")


def _tabular_schema(slug: str, manifest: dict, check: str) -> dict | None:
    """The manifest's ``tabular`` object (03 §3.3), or None; a malformed one is an IntegrityError.

    Only what the integer-code checks read is validated: ``categorical_columns`` (a list), and
    ``levels`` and ``train_level_counts`` (objects with an entry per categorical column).
    """
    tab = manifest.get("tabular")
    if tab is None:
        return None
    if not isinstance(tab, dict):
        raise _fail(slug, check, "manifest['tabular'] must be an object")
    names = tab.get("categorical_columns")
    if not isinstance(names, list):
        raise _fail(slug, check, "manifest['tabular']['categorical_columns'] must be a list")
    for key in ("levels", "train_level_counts"):
        entries = tab.get(key)
        if not isinstance(entries, dict):
            raise _fail(slug, check, f"manifest['tabular'][{key!r}] must be an object")
        absent = [n for n in names if n not in entries]
        if absent:
            raise _fail(slug, check, f"manifest['tabular'][{key!r}] has no entry for {absent}")
    return tab


def _require_cat(slug: str, check: str, split: str, arrays: dict, manifest: dict) -> None:
    """A split without a ``cat`` block is only valid if the tabular schema lists no such column."""
    if "cat" in arrays:
        return
    tab = _tabular_schema(slug, manifest, check)
    if tab and tab["categorical_columns"]:
        raise _fail(
            slug,
            check,
            f"{split}.npz has no 'cat' array, but manifest['tabular'] lists "
            f"{len(tab['categorical_columns'])} categorical columns",
        )


def _check_cat(slug: str, split: str, a: dict, manifest: dict) -> None:
    """Check 4 for the integer-code block ``cat`` of a tabular split (03 §3.3).

    Always: 2-D int64 with one row per ``x`` row. With the manifest's ``tabular`` schema: one column
    per categorical column, every code in ``[0, len(levels[col]))``, and (train) the per-code counts
    equal ``train_level_counts``, which is what the tokenizer derives its slots from.
    """
    check, cat = "check 4 (tensors)", a["cat"]
    if cat.ndim != 2 or cat.dtype != np.int64 or cat.shape[0] != a["x"].shape[0]:
        raise _fail(slug, check, f"{split}.npz[cat] is {cat.dtype}{cat.shape}, want 2-D int64 "
                    f"with {a['x'].shape[0]} rows")  # fmt: skip
    tab = _tabular_schema(slug, manifest, check)
    if tab is None:
        return
    names = tab["categorical_columns"]
    if cat.shape[1] != len(names):
        raise _fail(slug, check, f"{split}.npz[cat] has {cat.shape[1]} columns, manifest lists "
                    f"{len(names)}")  # fmt: skip
    for j, name in enumerate(names):
        n_levels = len(tab["levels"][name])
        col = cat[:, j]
        if col.size and (col.min() < 0 or col.max() >= n_levels):
            raise _fail(slug, check, f"{split}.npz[cat][:, {name!r}] has a code outside "
                        f"[0, {n_levels})")  # fmt: skip
        if split == "train":
            counts = np.bincount(col, minlength=n_levels).tolist()
            if counts != tab["train_level_counts"][name]:
                raise _fail(slug, check, f"train level counts of {name!r} differ from the manifest")


def load_arrays(
    slug: str, split: Literal["train", "val", "test"], data_root: Path
) -> dict[str, np.ndarray]:
    """Every array of one split (``x``, ``y`` and extras such as tabular ``cat``), after
    re-hashing its file against the manifest."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    manifest = read_manifest(slug, data_root)
    if not manifest or "processed_sha256" not in manifest:
        raise _fail(slug, "load_arrays", "not built; run fetch first")
    _require_keys(slug, manifest)
    path = processed_dir(slug, manifest["prep_version"], data_root) / f"{split}.npz"
    if not path.is_file() or sha256_file(path) != manifest["processed_sha256"][f"{split}.npz"]:
        raise _fail(slug, "load_arrays", f"{split}.npz is missing or does not match the manifest")
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    if arrays["x"].shape[0] != manifest["split_counts"][split]:
        raise _fail(slug, "load_arrays", f"{split}.npz has {arrays['x'].shape[0]} rows, manifest "
                    f"{manifest['split_counts'][split]}")  # fmt: skip
    _require_cat(slug, "load_arrays", split, arrays, manifest)
    return arrays


def load_split(
    slug: str, split: Literal["train", "val", "test"], data_root: Path
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(x, y)`` of one split, after re-hashing its file against the manifest."""
    arrays = load_arrays(slug, split, data_root)
    return arrays["x"], arrays["y"]


def load_index(slug: str, name: Literal["medprobe", "mu_subsample"], data_root: Path) -> np.ndarray:
    """A train-split index file (``medprobe.json`` or ``mu_subsample.json``) as int64 indices
    into the train split, after checking the file's sha256 against
    ``manifest["split_sha256"][name]`` (digest 04 G22).

    Why here and not ``mu.reader.load_index``: that one is frozen with the μ pipeline and takes
    the manifest and train size from its caller. Training and the mediator snapshots read the
    medprobe set through the same hash-checked path as ``load_arrays``. Past the hash, the
    contents get check 3b's subset rule (min(k, n_train) sorted unique indices inside the train
    split), so a hand-edited manifest that re-pins a bad file still fails loudly.
    """
    if name not in _SUBSETS:
        raise ValueError(f"index file must be one of {tuple(_SUBSETS)}, got {name!r}")
    manifest = read_manifest(slug, data_root)
    if not manifest or "processed_sha256" not in manifest:
        raise _fail(slug, "load_index", "not built; run fetch first")
    _require_keys(slug, manifest)
    path = processed_dir(slug, manifest["prep_version"], data_root) / f"{name}.json"
    if not path.is_file() or sha256_file(path) != manifest["split_sha256"][name]:
        raise _fail(slug, "load_index", f"{name}.json is missing or does not match the manifest")
    idx = read_index_file(path)
    _check_subset(slug, "load_index", name, idx, manifest["split_counts"]["train"])
    return idx


# ------------------------------------------------------------------ CLI


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m jepa_mu.data.registry", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    help_ = {
        "fetch": "download raw once (TOFU), build processed/, run the integrity checks",
        "verify": "run 03 §8.2 checks 1-4 against the manifest",
        "rebuild": "regenerate processed/ in scratch space and byte-compare (check 5)",
    }
    for name, text in help_.items():
        p = sub.add_parser(name, help=text)
        p.add_argument("slug", nargs="?")
        p.add_argument("--all", action="store_true", help="every registered slug, sorted")
        p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
        if name == "rebuild":
            p.add_argument("--check", action="store_true", required=True,
                           help="compare only; never replaces existing artifacts")  # fmt: skip
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)
    if bool(args.slug) == bool(args.all):
        ap.error("give exactly one of SLUG or --all")
    for module in ENTRY_MODULES:
        importlib.import_module(module)
    if args.all:
        slugs = sorted(REGISTRY)
        if not slugs:
            print("no datasets registered")
    else:
        if args.slug not in REGISTRY:
            print(f"unknown dataset {args.slug!r}; registered: {sorted(REGISTRY)}", file=sys.stderr)
            return 2
        slugs = [args.slug]
    status = 0
    for slug in slugs:
        print(f"{args.cmd} {slug}")
        try:
            if args.cmd == "fetch":
                build_processed(slug, args.data_root)
            elif args.cmd == "verify":
                verify(slug, args.data_root)
            else:
                rebuild_check(slug, args.data_root)
        except IntegrityError as e:
            print(f"  FAILED {e}", file=sys.stderr)
            status = 1
        else:
            print("  ok")
    return status


if __name__ == "__main__":
    # Re-enter through the canonical module so entry modules that ``import
    # jepa_mu.data.registry`` and the CLI share one REGISTRY (``-m`` runs this file as __main__).
    from jepa_mu.data.registry import main as _main

    raise SystemExit(_main())
