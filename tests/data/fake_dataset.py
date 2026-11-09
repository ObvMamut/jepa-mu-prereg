"""A tiny fake dataset that exercises the whole registry path without any network.

Raw data are two CSVs under ``tests/fixtures/fake_dataset/`` (generated once with
``default_rng(20261109)``): ``fake_train.csv`` (100 rows) and ``fake_test.csv`` (40 rows),
3 classes, 4 features, label in column 0. ``prep`` mimics the time-series rule of 03 §4: the
published test is kept and val is a stratified round_half_up(0.1 * 100) = 10 carve of the
published train. Split indices address the concatenated array (train rows first).
"""

import itertools
import shutil
from pathlib import Path

import numpy as np

from jepa_mu.data.io import write_npz
from jepa_mu.data.registry import (
    MEDPROBE_K,
    MU_SUBSAMPLE_K,
    OBSERVED_COUNTS,
    DatasetEntry,
)
from jepa_mu.data.splits import holdout, subset, write_index_file
from jepa_mu.utils.hashing import canonical_json

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "fake_dataset"
SLUG = "fakeds"
CSV_NAMES = ("fake_test.csv", "fake_train.csv")
PUBLISHED = {"train": 100, "test": 40, "features": 4, "classes": 3}

fetch_calls: list[Path] = []
# Flip on to make ``prep`` non-deterministic without changing its source (and so its prep_version).
noise = {"on": False, "counter": itertools.count()}


def fetch(raw_dir: Path) -> None:
    """Stand-in for a download: copy the fixture CSVs (records each call)."""
    fetch_calls.append(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in CSV_NAMES:
        shutil.copyfile(FIXTURE_DIR / name, raw_dir / name)


def prep(raw_dir: Path, out_dir: Path) -> None:
    train = np.loadtxt(raw_dir / "fake_train.csv", delimiter=",")
    test = np.loadtxt(raw_dir / "fake_test.csv", delimiter=",")
    full = np.concatenate([train, test])
    y = full[:, 0].astype(np.int64)
    x = full[:, 1:].astype(np.float64)
    n_pub = len(train)

    tr_idx, va_idx = holdout(y[:n_pub], 0.1, seed=0)
    te_idx = np.arange(n_pub, len(full))
    mean, std = x[tr_idx].mean(axis=0), x[tr_idx].std(axis=0)
    z = ((x - mean) / std).astype(np.float32)

    (out_dir / "splits").mkdir(parents=True)
    for name, idx in (("train", tr_idx), ("val", va_idx), ("test", te_idx)):
        write_npz(out_dir / f"{name}.npz", x=z[idx], y=y[idx])
        write_index_file(out_dir / "splits" / f"{name}.json", idx, seed=0)
    write_index_file(out_dir / "medprobe.json", subset(len(tr_idx), MEDPROBE_K), seed=0)
    write_index_file(out_dir / "mu_subsample.json", subset(len(tr_idx), MU_SUBSAMPLE_K), seed=0)
    stats = {"mean": [float(v) for v in mean], "std": [float(v) for v in std]}
    (out_dir / "norm_stats.json").write_text(canonical_json(stats))
    (out_dir / OBSERVED_COUNTS).write_text(canonical_json(PUBLISHED))
    if noise["on"]:
        (out_dir / "noise.txt").write_text(str(next(noise["counter"])))
    (out_dir / "manifest_extra.json").write_text(
        canonical_json({"label_map": {"0": 0, "1": 1, "2": 2}})
    )


def make_entry(**overrides) -> DatasetEntry:
    fields = {
        "slug": SLUG,
        "domain": "ts",
        "role": "fixture",
        "fetch": fetch,
        "prep": prep,
        "published_counts": dict(PUBLISHED),
        "meta": {"name": "FakeDS", "source_url": "file://fixture", "license_note": "none"},
    }
    fields.update(overrides)
    return DatasetEntry(**fields)
