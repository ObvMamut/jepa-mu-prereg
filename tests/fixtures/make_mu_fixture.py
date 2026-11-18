"""Generate ``tests/fixtures/mu_fixture/``: a small synthetic data root for ``predict --fixture``.

    uv run --frozen python -I tests/fixtures/make_mu_fixture.py            # the committed fixture
    uv run --frozen python -I tests/fixtures/make_mu_fixture.py --out DIR  # anywhere else

What it is. Six synthetic datasets in the registry's processed layout (03 §7, as implemented):
``manifests/<slug>.json`` and ``processed/<slug>/<prep_version>/`` holding ``{train,val,test}.npz``
(arrays ``x``, ``y`` and, for tabular, ``cat``), ``splits/*.json``, ``mu_subsample.json``,
``medprobe.json``, ``norm_stats.json`` and ``observed_counts.json``. ``predict`` reads it through
``registry.load_arrays`` exactly as it reads ``data/``. The pool that uses these datasets is the
hand-written ``mu_fixture/pool.yaml``.

Why 440 samples, not the plan's 200. C3 (``controls.c3_mst_id``) needs at least 384 distinct
medprobe rows (04 §6.1 P13: three grid sizes 128:128:N), so a 200-sample train split could not
exercise it. Each dataset has 400 train, 20 val and 20 test rows; the train split holds the
first 400 rows, so every index file is sorted. ``mu_subsample.json`` (320 rows) and
``medprobe.json`` (384 rows) are strict subsets of train, drawn as the real preps draw them
(``splits.subset(n_train, k, seed=0)``), with the smaller sizes the fixture's ``pool.yaml``
overrides. Because of those sizes, ``registry.verify`` (whose subset rule uses the real 20,000 /
2,048) is not expected to pass on this fixture; ``predict`` re-hashes every file it opens.

The data are seeded (``default_rng(seed)`` per dataset) and shaped for the pool slug whose
tokenizer and mask the fixture row borrows:

    slug       shape            borrowed spec        what it exercises
    fxtsa      (n, 1, 46)       crop                 ts: p = 2, 23 tokens
    fxtsb      (n, 2, 8)        pendigits            ts: two channels, time-aligned spans
    fxtab      x (n, 6), cat    adult                tab: one-hot tokens, pooled slots (D7)
    fxtsalt    (n, 1, 24)       melbournepedestrian  an alternate row
    fxtabalt   x (n, 27)        helena               tab, numeric only (cat is (n, 0))
    fxanchor   (n, 2, 8)        pendigits            the anchor and both smoke grids

The time series are sums of three sinusoids with random amplitude, integer frequency and phase,
plus AR(1) noise and a per-channel offset (so Σ is far from isotropic and uncentred). Tabular
numerics are Gaussian mixed by a fixed matrix with decaying singular values, z-scored on train.
Categorical codes are skewed; one declared level never occurs, as R6's pooled slot allows.
Labels alternate 0/1; μ never reads them.
"""

import argparse
import shutil
from pathlib import Path

import numpy as np

from jepa_mu.data.io import write_npz
from jepa_mu.data.splits import subset, write_index_file
from jepa_mu.utils.hashing import canonical_json, sha256_file

FIXTURE_DIR = Path(__file__).resolve().parent / "mu_fixture"
PREP_VERSION = "fx0000000001"  # a fixed label: the fixture is generated, not prepped
N_TRAIN, N_VAL, N_TEST = 400, 20, 20
MU_SUBSAMPLE_K, MEDPROBE_K = 320, 384  # = mu_fixture/pool.yaml overrides
SEED = 0  # the subset seed, as in every real prep (03 §5)

# slug -> (kind, shape or (n_numeric, categorical level counts), generator seed)
DATASETS = {
    "fxtsa": ("ts", (1, 46), 1),
    "fxtsb": ("ts", (2, 8), 2),
    "fxtab": ("tab", (6, (3, 4, 2, 5, 3, 2, 4, 3)), 3),
    "fxtsalt": ("ts", (1, 24), 4),
    "fxtabalt": ("tab", (27, ()), 5),
    "fxanchor": ("ts", (2, 8), 6),
}


def _series(rng: np.random.Generator, n: int, channels: int, length: int) -> np.ndarray:
    t = np.arange(length, dtype=np.float64)
    amp = rng.normal(1.0, 0.3, size=(n, channels, 3, 1))
    freq = rng.choice(np.array([1.0, 2.0, 3.0, 5.0]), size=(n, channels, 3, 1))
    phase = rng.uniform(0.0, 2.0 * np.pi, size=(n, channels, 3, 1))
    x = (amp * np.sin(2.0 * np.pi * freq * t / length + phase)).sum(axis=2)
    noise = rng.normal(0.0, 0.3, size=(n, channels, length))
    for k in range(1, length):  # AR(1), rho = 0.7
        noise[:, :, k] += 0.7 * noise[:, :, k - 1]
    offset = rng.normal(0.0, 1.0, size=(1, channels, 1))
    return (x + noise + offset).astype(np.float32)


def _tabular(
    rng: np.random.Generator, n: int, n_num: int, levels: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray, dict]:
    q, _ = np.linalg.qr(rng.normal(size=(n_num, n_num)))
    mix = q * (0.8 ** np.arange(n_num))[None, :]
    z = rng.normal(size=(n, n_num)) @ mix.T
    mean, std = z[:N_TRAIN].mean(axis=0), z[:N_TRAIN].std(axis=0)
    x = ((z - mean) / std).astype(np.float32)
    cat = np.zeros((n, len(levels)), dtype=np.int64)
    for j, k in enumerate(levels):
        weights = 0.6 ** np.arange(k)
        if j == 1:
            weights[-1] = 0.0  # a declared level that never occurs (pooled slot, 03 R6)
        cat[:, j] = rng.choice(k, size=n, p=weights / weights.sum())
    numeric = [f"num{i}" for i in range(n_num)]
    categorical = [f"cat{j}" for j in range(len(levels))]
    schema = {
        "schema_version": 1,
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "levels": {
            c: [f"l{i}" for i in range(k)] for c, k in zip(categorical, levels, strict=True)
        },
        "train_level_counts": {
            c: np.bincount(cat[:N_TRAIN, j], minlength=k).tolist()
            for j, (c, k) in enumerate(zip(categorical, levels, strict=True))
        },
        "n_missing": dict.fromkeys(categorical, 0),
    }
    return x, cat, schema


def _write_dataset(root: Path, slug: str, kind: str, shape: tuple, seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = N_TRAIN + N_VAL + N_TEST
    extra: dict = {}
    if kind == "ts":
        arrays = {"x": _series(rng, n, *shape)}
    else:
        x, cat, schema = _tabular(rng, n, *shape)
        arrays = {"x": x, "cat": cat}
        extra["tabular"] = schema
    y = (np.arange(n) % 2).astype(np.int64)
    bounds = {
        "train": (0, N_TRAIN),
        "val": (N_TRAIN, N_TRAIN + N_VAL),
        "test": (N_TRAIN + N_VAL, n),
    }
    out = root / "processed" / slug / PREP_VERSION
    (out / "splits").mkdir(parents=True)
    hist = {}
    for split, (a, b) in bounds.items():
        write_npz(out / f"{split}.npz", **{k: v[a:b] for k, v in arrays.items()}, y=y[a:b])
        write_index_file(out / "splits" / f"{split}.json", np.arange(a, b), seed=SEED)
        labels, counts = np.unique(y[a:b], return_counts=True)
        hist[split] = {str(int(lab)): int(c) for lab, c in zip(labels, counts, strict=True)}
    write_index_file(out / "mu_subsample.json", subset(N_TRAIN, MU_SUBSAMPLE_K, SEED), seed=SEED)
    write_index_file(out / "medprobe.json", subset(N_TRAIN, MEDPROBE_K, SEED), seed=SEED)
    (out / "norm_stats.json").write_text(canonical_json({"synthetic": True}), encoding="utf-8")
    published = {"rows": n, "classes": 2}
    (out / "observed_counts.json").write_text(canonical_json(published), encoding="utf-8")
    manifest = {
        "name": slug,
        "slot": "fixture",
        "source_url": None,
        "loader": "tests/fixtures/make_mu_fixture.py",
        "retrieval_date": "2026-11-18",
        "license_note": "synthetic test fixture",
        "raw_sha256": {},
        "published_counts": published,
        "split_counts": {s: b - a for s, (a, b) in bounds.items()},
        "split_sha256": {
            **{s: sha256_file(out / "splits" / f"{s}.json") for s in bounds},
            "medprobe": sha256_file(out / "medprobe.json"),
            "mu_subsample": sha256_file(out / "mu_subsample.json"),
        },
        "prep_version": PREP_VERSION,
        "processed_sha256": {
            name: sha256_file(out / name)
            for name in ("observed_counts.json", "test.npz", "train.npz", "val.npz")
        },
        "norm_stats_sha256": sha256_file(out / "norm_stats.json"),
        "class_histogram": hist,
        **extra,
    }
    (root / "manifests").mkdir(parents=True, exist_ok=True)
    (root / "manifests" / f"{slug}.json").write_text(canonical_json(manifest), encoding="utf-8")


def generate(root: Path) -> None:
    """(Re)write ``root/manifests`` and ``root/processed``; ``root/pool.yaml`` is left alone."""
    root = Path(root)
    for sub in ("manifests", "processed"):
        if (root / sub).exists():
            shutil.rmtree(root / sub)
    for slug, (kind, shape, seed) in DATASETS.items():
        _write_dataset(root, slug, kind, shape, seed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=FIXTURE_DIR)
    generate(ap.parse_args().out)
