"""The pinned cosine kNN endpoint (prereg §10.3; digest A G-A10).

Every step is a fixed function of the cached features, so the endpoint has no seed:

1. both sides are L2-normalized in float32;
2. similarities are one float32 SGEMM per chunk of ``KNN_CHUNK`` queries (GEMM blocking can change
   bits, so the chunk size is pinned);
3. a query's neighbours are ordered by ``np.lexsort((gallery_idx, -s))``: highest similarity first,
   the smaller gallery index first among equal similarities;
4. each neighbour votes ``np.exp(s / KNN_TAU)`` (float32), summed per class in neighbour order;
5. the winner is the first maximum, so a vote tie goes to the smallest class.

One top-``max(ks)`` pass serves every k: the per-class sums after the first k neighbours are the
k-vote.
"""

from collections.abc import Sequence

import numpy as np

from jepa_mu.eval.protocol import KNN_CHUNK, KNN_KS, KNN_TAU


def l2_normalize(z: np.ndarray) -> np.ndarray:
    """Rows scaled to unit L2 norm in float32; an all-zero row stays zero (cosine 0 to everything)."""
    z = np.ascontiguousarray(z, dtype=np.float32)
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    return np.ascontiguousarray(z / np.where(norm > 0, norm, np.float32(1.0)), dtype=np.float32)


def _top_neighbours(s: np.ndarray, kmax: int) -> np.ndarray:
    """``(rows, kmax)`` gallery indices in ``lexsort((gallery_idx, -s))`` order, row by row.

    With ``thr`` the ``kmax``-th largest similarity of a row, the neighbours are every entry
    strictly above ``thr`` (fewer than ``kmax`` of them), ordered by ``(-s, index)`` (a stable
    argsort over ascending indices), then the *first* entries equal to ``thr`` in index order.
    That is the exact ``lexsort`` prefix without sorting a collapsed gallery's n-way tie.
    """
    n = s.shape[1]
    thr = np.partition(s, n - kmax, axis=1)[:, n - kmax]
    out = np.empty((s.shape[0], kmax), dtype=np.int64)
    for i in range(s.shape[0]):
        row = s[i]
        above = np.flatnonzero(row > thr[i])
        above = above[np.argsort(-row[above], kind="stable")]
        ties = np.flatnonzero(row == thr[i])[: kmax - above.size]
        out[i] = np.concatenate((above, ties))
    return out


def knn_correct(
    z_tr: np.ndarray,
    y_tr: np.ndarray,
    z_te: np.ndarray,
    y_te: np.ndarray,
    n_classes: int,
    ks: Sequence[int] = KNN_KS,
) -> dict[int, int]:
    """Correctly classified test rows per k (an integer count; accuracy is count / n_test).

    ``z_tr`` is the gallery ``(n_tr, d)`` and ``y_tr`` its classes; ``z_te``/``y_te`` the queries.
    A k above the gallery size votes over the whole gallery. There is no self-exclusion: the
    queries must be disjoint from the gallery (a query that is also a gallery row is its own
    nearest neighbour). Features must be finite; RD-A8's non-finite checkpoints are handled by
    the stage before this call.
    """
    z_tr = np.asarray(z_tr)
    z_te = np.asarray(z_te)
    y_tr = np.asarray(y_tr, dtype=np.int64)
    y_te = np.asarray(y_te, dtype=np.int64)
    if z_tr.ndim != 2 or z_te.ndim != 2 or z_tr.shape[1] != z_te.shape[1]:
        raise ValueError(f"feature width mismatch: gallery {z_tr.shape}, queries {z_te.shape}")
    if y_tr.shape != (z_tr.shape[0],) or y_te.shape != (z_te.shape[0],):
        raise ValueError(
            f"label rows differ from feature rows: y_tr {y_tr.shape} vs {z_tr.shape}, "
            f"y_te {y_te.shape} vs {z_te.shape}"
        )
    if not (np.isfinite(z_tr).all() and np.isfinite(z_te).all()):
        raise ValueError("non-finite features (RD-A8 is the stage's rule, not the kNN's)")
    if n_classes < 1 or (y_tr.size and (y_tr.min() < 0 or y_tr.max() >= n_classes)):
        raise ValueError(f"y_tr must lie in [0, n_classes={n_classes})")
    ks = tuple(ks)
    if (
        not ks
        or any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in ks)
        or len(set(ks)) != len(ks)
    ):
        raise ValueError(f"ks must be distinct positive ints (k >= 1), got {ks}")
    n_tr = z_tr.shape[0]
    if n_tr == 0:
        raise ValueError("empty gallery")

    gallery = l2_normalize(z_tr)
    queries = l2_normalize(z_te)
    eff = {k: min(k, n_tr) for k in ks}
    kmax = max(eff.values())
    tau = np.float32(KNN_TAU)
    correct = dict.fromkeys(ks, 0)
    for start in range(0, queries.shape[0], KNN_CHUNK):
        q = queries[start : start + KNN_CHUNK]
        s = (q @ gallery.T).astype(np.float32, copy=False)
        nbr = _top_neighbours(s, kmax)
        sims = np.take_along_axis(s, nbr, axis=1)
        w = np.exp(sims / tau).astype(np.float32, copy=False)
        cls = y_tr[nbr]
        rows = np.arange(q.shape[0])
        votes = np.zeros((q.shape[0], n_classes), dtype=np.float32)
        truth = y_te[start : start + KNN_CHUNK]
        for r in range(kmax):
            votes[rows, cls[:, r]] += w[:, r]  # float32, neighbour order; one class per row
            for k in ks:
                if eff[k] == r + 1:
                    correct[k] += int((votes.argmax(axis=1) == truth).sum())
    return correct
