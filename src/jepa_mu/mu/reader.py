"""The μ pipeline's train-only data reader [FROZEN, gate 1].

What it reads, and nothing else
-------------------------------
For one dataset slug under a data root: its manifest, ``train.npz`` and the two train-split index
files ``mu_subsample.json`` (03 §5.1) and ``medprobe.json`` (03 §5.3). There is no split
argument anywhere and no path to ``val.npz``, ``test.npz`` or ``splits/``: 03 §0 forbids μ from
reading them, and a reader that cannot name them cannot read them.

Why a separate module (controller ruling, Task 13 fix round 1)
---------------------------------------------------------------
``predict`` used to read through ``jepa_mu.data.registry``, which put the registry, ``splits``
and sklearn into the gate-1 frozen set (``verify.frozen_paths``). Any later data-layer fix would
then fail Phase 2's ``verify --hash-only``. The registry's code adds nothing to reproducibility
here: the bytes μ reads are pinned by the sha256 values the manifest records, and the manifests
themselves are pinned in ``prereg/MANIFEST-v1.sha256``. So the reader needs only the layout and
the hash checks, and those fit in this module (numpy and the standard library only).

The mirror of ``jepa_mu.data.registry`` (03 §7, as implemented there)
--------------------------------------------------------------------
* ``manifest_path``   = ``registry.manifest_path``: ``<root>/manifests/<slug>.json``.
* ``processed_dir``   = ``registry.processed_dir``: ``<root>/processed/<slug>/<prep_version>``.
* ``read_manifest``   = ``registry.read_manifest`` (``json.loads`` of that file), except that a
  missing manifest raises instead of returning ``None``, and the keys this module reads are
  checked. (``registry._require_keys`` checks the whole manifest schema; that is the registry's
  job at build time, not this reader's.)
* ``load_train``      = ``registry.load_arrays(slug, "train", root)``: the file is
  ``processed_dir / "train.npz"``; its sha256 must equal ``manifest["processed_sha256"]
  ["train.npz"]``; ``np.load(allow_pickle=False)`` returns every array; ``x`` must have
  ``manifest["split_counts"]["train"]`` rows. One difference: the bytes are read once, and the
  hash is taken of the very bytes that are then parsed, so a file swapped between the check and
  the load cannot slip through.
* ``load_index``      reads ``processed_dir / "<name>.json"`` (``splits.write_index_file``'s
  format: ``{"indices", "seed", ...}``), with its sha256 checked against
  ``manifest["split_sha256"][name]``, the hash ``registry`` records for it.

``tests/mu/test_predict.py::test_reader_mirrors_registry`` checks that each of these agrees with
the registry function it mirrors on the fixture data root. The test may import the registry; this
module may not.

Errors: every failed hash, count or shape is an ``IntegrityError`` (the registry's name for the
same class of failure, 03 §8.2): a hard abort, never something to work around.
"""

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np

TRAIN_FILE = "train.npz"
INDEX_FILES = ("mu_subsample", "medprobe")


class IntegrityError(Exception):
    """A recorded hash, count or invariant of the train-split inputs failed (03 §8.2)."""


def manifest_path(slug: str, data_root: Path) -> Path:
    return Path(data_root) / "manifests" / f"{slug}.json"


def processed_dir(slug: str, prep_version: str, data_root: Path) -> Path:
    return Path(data_root) / "processed" / slug / prep_version


def _field(slug: str, manifest: Any, *keys: str) -> Any:
    v = manifest
    for k in keys:
        if not isinstance(v, dict) or k not in v:
            raise IntegrityError(f"[{slug}] manifest: no {'.'.join(keys)}")
        v = v[k]
    return v


def read_manifest(slug: str, data_root: Path) -> dict:
    """The manifest, with the fields this reader uses present."""
    path = manifest_path(slug, data_root)
    if not path.is_file():
        raise IntegrityError(f"[{slug}] manifest: {path} does not exist")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for keys in (
        ("prep_version",),
        ("processed_sha256", TRAIN_FILE),
        ("split_counts", "train"),
        *(("split_sha256", name) for name in INDEX_FILES),
    ):
        _field(slug, manifest, *keys)
    if not isinstance(manifest["prep_version"], str) or not manifest["prep_version"]:
        raise IntegrityError(f"[{slug}] manifest: prep_version must be a non-empty string")
    return manifest


def _verified_bytes(slug: str, path: Path, recorded: Any) -> bytes:
    """The file's bytes, after checking their sha256 against the manifest's record."""
    if not path.is_file():
        raise IntegrityError(f"[{slug}] {path.name}: {path} does not exist")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != recorded:
        raise IntegrityError(f"[{slug}] {path.name}: sha256 does not match the manifest")
    return data


def load_train(slug: str, data_root: Path, manifest: dict) -> dict[str, np.ndarray]:
    """Every array of the train split (``x``, ``y`` and extras such as tabular ``cat``)."""
    path = processed_dir(slug, manifest["prep_version"], data_root) / TRAIN_FILE
    data = _verified_bytes(slug, path, _field(slug, manifest, "processed_sha256", TRAIN_FILE))
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    want = _field(slug, manifest, "split_counts", "train")
    if "x" not in arrays or arrays["x"].ndim < 1 or arrays["x"].shape[0] != want:
        got = arrays["x"].shape if "x" in arrays else "no x"
        raise IntegrityError(f"[{slug}] {TRAIN_FILE}: x is {got}, manifest has {want} train rows")
    return arrays


def load_index(
    slug: str, name: str, data_root: Path, manifest: dict, n_train: int
) -> tuple[np.ndarray, Any]:
    """``(indices, seed)`` of a train-split index file: hash-checked, a 1-D integer list that is
    strictly increasing and inside ``[0, n_train)``. The seed is returned unchecked; its pinned
    value is the pipeline config's business."""
    if name not in INDEX_FILES:
        raise ValueError(f"index file must be one of {INDEX_FILES}, got {name!r}")
    path = processed_dir(slug, manifest["prep_version"], data_root) / f"{name}.json"
    data = _verified_bytes(slug, path, _field(slug, manifest, "split_sha256", name))
    doc = json.loads(data.decode("utf-8"))
    raw = doc.get("indices") if isinstance(doc, dict) else None
    if not isinstance(raw, list) or not all(
        isinstance(i, int) and not isinstance(i, bool) for i in raw
    ):
        raise IntegrityError(f"[{slug}] {path.name}: indices must be a list of integers")
    idx = np.asarray(raw, dtype=np.int64).reshape(-1)
    if idx.size and (idx[0] < 0 or idx[-1] >= n_train or np.any(np.diff(idx) <= 0)):
        raise IntegrityError(
            f"[{slug}] {path.name}: indices must be sorted, unique and inside train [0, {n_train})"
        )
    return idx, doc.get("seed")
