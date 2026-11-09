from fractions import Fraction

import numpy as np
import pytest

from jepa_mu.data.splits import holdout, read_index_file, subset, tabular_split, write_index_file
from jepa_mu.utils.numeric import round_half_up


@pytest.mark.parametrize(
    ("x", "want"),
    [(15.5, 16), (13.5, 14), (2.5, 3), (0.5, 1), (0.4, 0), (1.5, 2), (360.1, 360), (0, 0), (7, 7)],
)
def test_round_half_up(x, want):
    assert round_half_up(x) == want
    assert isinstance(round_half_up(x), int)


def test_round_half_up_is_exact_for_decimal_fractions():
    # Float arithmetic lands just below the true half: 0.145 * 100 == 14.499999999999998.
    assert 0.145 * 100 < 14.5
    assert round_half_up(Fraction("0.145") * 100) == 15
    assert round_half_up(Fraction("0.1") * 8926) == 893
    assert round_half_up(Fraction(1, 2)) == 1
    assert round_half_up(Fraction(-1, 2)) == 0  # half rounds toward +inf


def _y(n, classes, seed=0):
    """Labels with class sizes as even as possible, shuffled."""
    y = np.arange(n) % classes
    return np.random.default_rng(seed).permutation(y)


@pytest.mark.parametrize(
    ("n", "n_val"), [(3601, 360), (8926, 893), (7494, 749), (50000, 5000), (1000, 100)]
)
def test_split_counts_round_half_up(n, n_val):
    train, val = holdout(_y(n, 4), 0.1)
    assert len(val) == n_val
    assert len(train) == n - n_val


def test_tabular_two_stage_adult_counts():
    # Adult: 48,842 rows, 2 classes (~76/24); the class sizes do not move the counts.
    y = (np.random.default_rng(1).random(48_842) < 0.24).astype(np.int64)
    train, val, test = tabular_split(y)
    assert (len(train), len(val), len(test)) == (35_167, 3_907, 9_768)


@pytest.mark.parametrize(
    ("n", "want"),
    [
        (65_196, (46_941, 5_216, 13_039)),  # Helena
        (83_733, (60_287, 6_699, 16_747)),  # Jannis
        (98_050, (70_596, 7_844, 19_610)),  # Higgs
    ],
)
def test_tabular_two_stage_pool_counts(n, want):
    y = _y(n, 4)
    train, val, test = tabular_split(y)
    assert (len(train), len(val), len(test)) == want


def test_split_disjoint_cover_all_classes():
    y = _y(1000, 7)
    train, val, test = tabular_split(y)
    everything = np.concatenate([train, val, test])
    assert np.array_equal(np.sort(everything), np.arange(1000))  # disjoint and covering
    for part in (train, val, test):
        assert np.array_equal(part, np.sort(part))
        assert set(y[part]) == set(range(7))
    a, b = holdout(y, 0.1)
    assert np.intersect1d(a, b).size == 0
    assert np.array_equal(np.sort(np.concatenate([a, b])), np.arange(1000))
    assert set(y[a]) == set(y[b]) == set(range(7))


def test_split_is_deterministic_and_seeded():
    y = _y(500, 5)
    assert all(np.array_equal(p, q) for p, q in zip(holdout(y, 0.1), holdout(y, 0.1), strict=True))
    assert not np.array_equal(holdout(y, 0.1, seed=0)[1], holdout(y, 0.1, seed=1)[1])


def test_subset_deterministic():
    a, b = subset(10_000, 2048), subset(10_000, 2048)
    assert np.array_equal(a, b)
    assert len(a) == 2048 and len(np.unique(a)) == 2048
    assert np.array_equal(a, np.sort(a)) and a.min() >= 0 and a.max() < 10_000
    assert np.array_equal(a, np.sort(np.random.default_rng(0).choice(10_000, 2048, replace=False)))
    assert not np.array_equal(a, subset(10_000, 2048, seed=1))


def test_subset_takes_everything_when_k_exceeds_n():
    # 900-sample train splits (03 §5.3): medprobe is the whole split.
    assert np.array_equal(subset(900, 2048), np.arange(900))


def test_index_file_roundtrip(tmp_path):
    p = tmp_path / "idx.json"
    write_index_file(p, np.array([1, 5, 9]), seed=3)
    assert read_index_file(p).tolist() == [1, 5, 9]
    assert read_index_file(p).dtype == np.int64
    text = p.read_text()
    assert text.endswith("\n") and '"seed":3' in text
    with pytest.raises(ValueError):
        write_index_file(tmp_path / "bad.json", np.array([5, 1]), seed=0)  # must be sorted
