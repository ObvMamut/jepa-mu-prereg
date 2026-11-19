"""``eval.knn``: the pinned cosine kNN (plan Task 8; digest A G-A10, T1-T3).

Every step is a fixed function, so no seed exists: L2-normalized float32, float32 SGEMM in query
chunks, neighbours ordered by (-similarity, gallery index), weights ``exp(s / tau)`` in float32
summed in neighbour order, the first maximum wins (ties go to the smallest class).
"""

import numpy as np
import pytest

from jepa_mu.eval import protocol
from jepa_mu.eval.knn import knn_correct


def _unit(deg: float) -> list[float]:
    r = np.deg2rad(deg)
    return [float(np.cos(r)), float(np.sin(r))]


def _one(gallery, y_tr, query, y_te, ks, n_classes=3):
    z_tr = np.asarray(gallery, dtype=np.float32)
    z_te = np.asarray([query], dtype=np.float32)
    return knn_correct(z_tr, np.asarray(y_tr), z_te, np.asarray([y_te]), n_classes, ks)


def test_knn_constants_are_the_frozen_ones():
    assert protocol.KNN_KS == (10, 20, 200)
    assert protocol.KNN_TAU == 0.07
    assert protocol.KNN_CHUNK == 1024


def test_knn_by_hand():
    # A T1: unit vectors at 0, 10, 20, 90, 180 degrees, classes [0, 1, 1, 2, 0].
    gallery = [_unit(d) for d in (0, 10, 20, 90, 180)]
    y_tr = [0, 1, 1, 2, 0]
    # Query (1, 0): similarities [1.0, 0.984808, 0.939693, 0.0, -1.0].
    # k=3: e^(0.984808/0.07) + e^(0.939693/0.07) = 1.288e6 + 0.676e6 beats e^(1/0.07) = 1.600e6.
    expect = {1: 0, 2: 0, 3: 1, 5: 1}
    for k, cls in expect.items():
        for y_te in (0, 1):
            got = _one(gallery, y_tr, [1.0, 0.0], y_te, (k,))
            assert got == {k: int(y_te == cls)}, (k, y_te, got)
    # Query (0, 1) -> class 2 at every k (90 degrees is the nearest, then 20/10/0, then 180).
    for k in (1, 2, 3, 5):
        assert _one(gallery, y_tr, [0.0, 1.0], 2, (k,)) == {k: 1}
    # One call serves every k.
    assert _one(gallery, y_tr, [1.0, 0.0], 1, (1, 2, 3, 5)) == {1: 0, 2: 0, 3: 1, 5: 1}


def test_knn_vote_tie():
    # A T2: both neighbours are equally similar; the class votes are exactly equal in float32 and
    # the argmax takes the smallest class.
    gallery = [[1.0, 1.0], [1.0, -1.0]]
    assert _one(gallery, [1, 0], [1.0, 0.0], 0, (2,), n_classes=2) == {2: 1}
    assert _one(gallery, [1, 0], [1.0, 0.0], 1, (2,), n_classes=2) == {2: 0}


def test_knn_kth_tie():
    # A T3: neighbours 1 and 2 tie at similarity 0; k=2 takes gallery rows [0, 1] by index.
    gallery = [[1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]
    assert _one(gallery, [0, 1, 2], [1.0, 0.0], 0, (2,)) == {2: 1}


def test_knn_kth_tie_is_broken_by_gallery_index_not_class():
    # Two neighbours tie at s = 0 and only one fits (k=1). Index order keeps row 0 (class 2); a
    # smallest-class rule would keep row 1 (class 1). The answer must be class 2.
    gallery = [[0.0, 1.0], [0.0, -1.0]]
    assert _one(gallery, [2, 1], [1.0, 0.0], 2, (1,)) == {1: 1}
    assert _one(gallery, [2, 1], [1.0, 0.0], 1, (1,)) == {1: 0}


def _naive(z_tr, y_tr, z_te, y_te, c, ks):
    """The spec read literally: a full lexsort per query, float32 votes added in neighbour order."""
    a = z_tr / np.linalg.norm(z_tr, axis=1, keepdims=True)
    b = z_te / np.linalg.norm(z_te, axis=1, keepdims=True)
    s = (b.astype(np.float32) @ a.astype(np.float32).T).astype(np.float32)
    out = dict.fromkeys(ks, 0)
    for i in range(len(z_te)):
        order = np.lexsort((np.arange(len(z_tr)), -s[i]))
        for k in ks:
            votes = np.zeros(c, dtype=np.float32)
            for j in order[:k]:
                votes[y_tr[j]] += np.exp(s[i, j] / np.float32(protocol.KNN_TAU))
            out[k] += int(np.argmax(votes) == y_te[i])
    return out


def test_knn_matches_a_naive_reference_across_chunks(monkeypatch):
    rng = np.random.default_rng(3)
    n_tr, n_te, d, c = 300, 70, 12, 5
    z_tr = rng.standard_normal((n_tr, d)).astype(np.float32)
    z_te = rng.standard_normal((n_te, d)).astype(np.float32)
    y_tr = rng.integers(0, c, n_tr)
    y_te = rng.integers(0, c, n_te)
    ks = (3, 10, 40)
    ref = _naive(z_tr, y_tr, z_te, y_te, c, ks)
    assert knn_correct(z_tr, y_tr, z_te, y_te, c, ks) == ref
    # The chunk size changes how the SGEMM is blocked, never the neighbour sets of this fixture.
    import jepa_mu.eval.knn as knn_mod

    monkeypatch.setattr(knn_mod, "KNN_CHUNK", 16)
    assert knn_correct(z_tr, y_tr, z_te, y_te, c, ks) == ref


def test_knn_matches_the_naive_reference_under_heavy_ties():
    # Binary features make most similarities exact ties, at and inside the k-th boundary.
    rng = np.random.default_rng(5)
    n_tr, n_te, d, c = 200, 60, 4, 4
    z_tr = rng.integers(0, 2, (n_tr, d)).astype(np.float32) + np.float32(1.0)
    z_te = rng.integers(0, 2, (n_te, d)).astype(np.float32) + np.float32(1.0)
    y_tr = rng.integers(0, c, n_tr)
    y_te = rng.integers(0, c, n_te)
    ks = (1, 5, 17, 60)
    assert knn_correct(z_tr, y_tr, z_te, y_te, c, ks) == _naive(z_tr, y_tr, z_te, y_te, c, ks)


def test_knn_default_ks_and_clamping():
    rng = np.random.default_rng(0)
    z = rng.standard_normal((30, 4)).astype(np.float32)
    y = rng.integers(0, 2, 30)
    got = knn_correct(z, y, z, y, 2)
    assert set(got) == {10, 20, 200}  # k=200 > gallery size is clamped to the whole gallery
    assert all(0 <= v <= 30 for v in got.values())
    # k >= n votes over the whole gallery: every query gets the same (majority-weighted) answer.
    assert got[200] == knn_correct(z, y, z, y, 2, (30,))[30]


def test_knn_validates_inputs():
    z = np.ones((4, 3), dtype=np.float32)
    y = np.array([0, 1, 0, 1])
    with pytest.raises(ValueError, match="rows"):
        knn_correct(z, y[:3], z, y, 2, (1,))
    with pytest.raises(ValueError, match="width|dim"):
        knn_correct(z, y, z[:, :2], y, 2, (1,))
    with pytest.raises(ValueError, match="n_classes"):
        knn_correct(z, np.array([0, 1, 2, 0]), z, y, 2, (1,))
    with pytest.raises(ValueError, match="k"):
        knn_correct(z, y, z, y, 2, (0,))
    with pytest.raises(ValueError, match="distinct"):
        knn_correct(z, y, z, y, 2, (2, 2))
    bad = z.copy()
    bad[1, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        knn_correct(bad, y, z, y, 2, (1,))
    with pytest.raises(ValueError, match="non-finite"):
        knn_correct(z, y, bad, y, 2, (1,))
