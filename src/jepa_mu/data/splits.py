"""Deterministic, stratified splits with exact round_half_up sizes (03 §2.3, §4, R7).

Every split is materialised as an explicit index file (``write_index_file``); loaders consume
the files and nothing re-derives a split at run time.
"""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import sklearn
from sklearn.model_selection import train_test_split

from jepa_mu.utils.hashing import canonical_json
from jepa_mu.utils.numeric import round_half_up


def _holdout_size(frac: float | Fraction, n: int) -> int:
    """``round_half_up(frac * n)`` computed on the decimal ``frac`` prints as, in exact arithmetic."""
    return round_half_up(Fraction(str(frac)) * n)


def holdout(y: np.ndarray, frac: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Stratified split of ``range(len(y))`` into ``(rest, held_out)``, both sorted.

    The held-out size is the *integer* ``round_half_up(frac * n)`` handed to sklearn as an int
    ``test_size``. A fractional ``test_size`` would be ceil-rounded by sklearn (Flag 23).
    """
    n = len(y)
    n_held = _holdout_size(frac, n)
    rest, held = train_test_split(
        np.arange(n), test_size=n_held, stratify=y, random_state=seed, shuffle=True
    )
    return np.sort(rest), np.sort(held)


def tabular_split(
    y: np.ndarray, test_frac: float = 0.2, val_frac: float = 0.1, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The two-stage tabular rule (03 §2.3): returns sorted ``(train, val, test)`` indices.

    Stage 1 holds out test = rhu(0.2 * n); stage 2 holds out val = rhu(0.1 * (n - n_test)) from
    the remainder. Both are stratified with ``random_state=seed``. Adult: 35,167 / 3,907 / 9,768.
    """
    pool, test = holdout(y, test_frac, seed)
    train_pos, val_pos = holdout(y[pool], val_frac, seed)
    return pool[train_pos], pool[val_pos], test


def subset(n: int, k: int, seed: int = 0) -> np.ndarray:
    """``k`` distinct indices from ``range(n)`` (all of them if ``k >= n``), sorted.

    Used for ``medprobe`` (k=2,048) and the mu subsample (k=20,000), 03 §5.
    """
    return np.sort(np.random.default_rng(seed).choice(n, size=min(k, n), replace=False))


def write_index_file(path: Path, indices: np.ndarray, seed: int) -> None:
    """Write sorted integer indices plus the generation seed and library versions (03 §4)."""
    idx = np.asarray(indices, dtype=np.int64)
    if idx.ndim != 1 or (idx.size > 1 and not (np.diff(idx) > 0).all()):
        raise ValueError("index files hold a 1-D, strictly increasing integer array")
    doc = {
        "indices": idx.tolist(),
        "seed": seed,
        "versions": {"numpy": np.__version__, "scikit-learn": sklearn.__version__},
    }
    Path(path).write_text(canonical_json(doc), encoding="utf-8")


def read_index_file(path: Path) -> np.ndarray:
    """Inverse of ``write_index_file``: an int64 array."""
    return np.asarray(json.loads(Path(path).read_text(encoding="utf-8"))["indices"], dtype=np.int64)
