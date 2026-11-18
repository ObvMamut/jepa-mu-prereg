"""H5 trivial-baseline controls C1-C3: gate-1 FROZEN (04 §6 and §6.1; 07 D2 and §7.1).

Why this module is frozen
-------------------------
H5 asks whether μ beats trivial statistics at predicting the JEPA-vs-supervised benefit. The
controls' values are filed with the predictions at gate 1, so the code that computes them is
part of the pre-registered instrument. Its sha256 is in the gate-1 manifest (01 §6.6, item 7),
and any change after the freeze is a logged deviation.

What it provides
----------------
* ``c1_log_size(n_train)``: C1 = log10 of the train-split sample count (04 §6).
* ``c2_spectral_slope(lam)``: C2 = OLS slope of log λ_i on log i over ranks
  i = 1..min(64, #{λ > 1e-12·λ_max}). Task 13 calls it as ``c2_spectral_slope(ds.lam_centred)``,
  **never** on ``ds.lam`` (user ruling 2026-11-09; 07 D2, §7.1). The uncentred spectrum's λ₁ is
  dominated by the mean term x̄x̄ᵀ, which would make the fit measure the mean instead of the
  spectrum's decay. ``test_c2_centred_vs_uncentred_on_a_large_mean`` shows the difference.
* ``c3_mst_id(x_flat)``: C3 = the MST intrinsic dimension of the raw tokenized medprobe rows,
  ``x_flat = tokenizers.flatten(tokenize(spec, x_medprobe))``, shape (2048, N) float64 (or the
  whole train split for the four small alternates, 03 §5.3).
* ``mst_length(x)``: the Eq. 2 length of the rows' minimum spanning tree. C3 computes the same
  quantity from its precomputed distance matrix; the function is exposed for the tests.
* The pins as module constants (``C2_*``, ``C3_*``), each explained in 04 §6.1.

Provenance (C3)
---------------
C3 is the Minimum Spanning Tree dimension estimator dim_MST of arXiv:2606.03338v1 (Mordacq,
Kalogeiton and Oudot, "IdEst: Assessing Self-Supervised Learning Representations via Intrinsic
Dimension", ICML 2026). The title and abstract were checked through the arXiv Atom API on
2026-11-18, and the text was read from https://arxiv.org/html/2606.03338 (v1):

* §3.2.2, Eq. (2): L(G) = Σ_{(z,z')∈E} ‖z − z'‖₂. The MST is the spanning tree minimizing it.
* §3.2.2, Eq. (3) (Costa and Hero): n^{-(d-1)/d} · L(MST(X_n)) converges almost surely, so L
  grows like n^{(d-1)/d}. Definition 3.2 makes that exponent the definition of dim_MST.
* The unnumbered display after Definition 3.2:
  log(L(MST(X_{n_i}))) ≈ ((d − 1)/d) log(n_i) + log(C), and "the resulting slope m yields the
  intrinsic dimension via the relation d = 1/(1 − m)".
* Appendix A, Algorithm 1: subsample sizes n_min:Δ:N, one random subsample per size,
  "linear regression(log(n_min:Δ:N), log(E))", then dim_MST(Z) = 1/(1 − m).

The paper does not give n_min or Δ, and Algorithm 1's loop (``while n < N``) and its
regression vector (``n_min:Δ:N``) disagree about the endpoint. 04 §6.1 pins every such choice
(P1-P13). This module implements exactly those pins and nothing else.

Determinism and the frozen-core rules (01 §6.6)
-----------------------------------------------
* numpy, scipy and the standard library only. No torch, directly or transitively (a test runs
  the import in a ``python -I`` subprocess).
* float64 throughout. Nothing here calls BLAS. ``pdist`` evaluates each pair as √Σ(x − y)²
  in its own C loop, the MST is a single-threaded graph algorithm, and every sum is
  ``math.fsum``, which is correctly rounded and therefore independent of order. C2 and C3
  are bit-identical run to run, whatever the thread settings.
* One explicit generator, ``numpy.random.default_rng(C3_SEED)``, is created fresh inside each
  ``c3_mst_id`` call. The global RNG is never touched. A C3 value is therefore a pure function
  of ``x_flat``, and the order in which datasets are processed cannot change it.
"""

import math

import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

# C2 (04 §6): the rank cap and the relative "nonzero" floor (the same 1e-12 as 07 D7).
C2_MAX_RANK = 64
C2_REL_FLOOR = 1e-12

# C3 (04 §6.1): subsample grid n_min:Δ:N (P2-P4), the generator's seed (P6) and the fewest
# grid sizes a fit may use (P13).
C3_N_MIN = 128
C3_DELTA = 128
C3_SEED = 0
C3_MIN_SIZES = 3

# P8: a stored stand-in for a zero-length edge. scipy's csgraph reads an explicit 0 as "no edge"
# on some paths, so exact zeros are stored as the smallest positive float and summed as 0.
# No real distance can equal it: the smallest positive √Σ(x − y)² is about 2.2e-162. C3 drops
# repeated rows first (P1), so only ``mst_length`` on a multiset ever stores it.
_ZERO_EDGE = float(np.nextafter(0.0, 1.0))


# --------------------------------------------------------------------------- C1
def c1_log_size(n_train: int) -> float:
    """C1 = log10(n_train), with n_train the train-split sample count (04 §6; 03 §4)."""
    if isinstance(n_train, bool) or not isinstance(n_train, (int, np.integer)):
        raise TypeError(f"n_train must be an int, got {type(n_train).__name__}")
    if n_train < 1:
        raise ValueError(f"n_train must be >= 1, got {n_train}")
    return math.log10(int(n_train))


# --------------------------------------------------------------------------- C2
def c2_spectral_slope(lam: np.ndarray) -> float:
    """C2: the OLS slope of log λ_i on log i, i = 1..min(64, #{λ > 1e-12·λ_max}).

    ``lam`` must be one spectrum in descending order, float64, as ``DataSide.lam_centred`` is
    (07 §7.1). Call it as ``c2_spectral_slope(ds.lam_centred)``, never on ``ds.lam`` (07 D2).
    A spectrum that is not non-increasing is rejected rather than sorted, because the likely
    cause is eigh's ascending output passed without the reversal.
    """
    lam = np.asarray(lam)
    if lam.dtype != np.float64 or lam.ndim != 1:
        raise ValueError(f"lam must be a 1-D float64 array, got {lam.dtype} with shape {lam.shape}")
    if not np.all(np.isfinite(lam)):
        raise ValueError("lam must be finite")
    if np.any(np.diff(lam) > 0.0):
        raise ValueError("lam must be in descending order (reverse eigh's ascending output)")
    if lam.size == 0 or not lam[0] > 0.0:
        raise ValueError("lam has no positive eigenvalue")
    # In a descending array the values above the floor are a prefix, so ranks 1..k are lam[:k].
    k = min(C2_MAX_RANK, int(np.count_nonzero(lam > C2_REL_FLOOR * lam[0])))
    if k < 2:
        raise ValueError(f"only {k} eigenvalue(s) above {C2_REL_FLOOR:g}·λ_max: no slope")
    ranks = np.arange(1, k + 1, dtype=np.float64)
    return _ols_slope(np.log(ranks), np.log(lam[:k]))


# --------------------------------------------------------------------------- C3
def mst_length(x: np.ndarray) -> float:
    """L(MST(x)) of arXiv:2606.03338 Eq. (2): the total Euclidean length of the rows' MST.

    Duplicate rows are joined by zero-length edges (P8), so a multiset's length equals that of
    its distinct rows. Ties cannot move the result (P9): every MST of a graph has the same
    multiset of edge weights, and ``math.fsum`` adds it in an order-independent way.
    """
    _check_points(x, "x")
    if x.shape[0] < 2:
        raise ValueError(f"x needs at least 2 rows, got {x.shape[0]}")
    return _tree_length(squareform(pdist(x, metric="euclidean")))


def c3_mst_id(x_flat: np.ndarray) -> float:
    """C3: dim_MST of the rows of ``x_flat`` by arXiv:2606.03338 Algorithm 1, pinned in 04 §6.1.

    1. Distances (P7): ``pdist(x_flat, "euclidean")`` once, in float64. Every subsample's
       distances are read from that matrix, which gives the same bits as recomputing them.
    2. Point set (P1): row j is dropped iff its distance to some earlier row is exactly 0, so
       Z is the set of distinct rows, in their original order, and N = their count.
    3. Grid (P2-P4): sizes n = 128, 256, ... up to and including N when 128 divides N; that is
       16 sizes for 2,048 distinct medprobe rows.
    4. Subsamples (P5, P6): a fresh ``default_rng(0)``; for each size in grid order,
       ``rng.choice(N, size=n, replace=False)``, sorted; one subsample per size.
    5. Length (P8, P9): L_n = the Eq. 2 length of that subsample's MST, through
       ``scipy.sparse.csgraph.minimum_spanning_tree``.
    6. Fit (P10, P11): m = the OLS slope of ln L_n on ln n, with an intercept; d = 1/(1 − m).

    Raises ValueError (P12, P13) on a non-float64, non-2-D or non-finite input, on fewer than
    3 grid sizes (N < 384 distinct rows) and on m >= 1, where d = 1/(1 − m) is undefined.
    """
    _check_points(x_flat, "x_flat")
    dist = squareform(pdist(x_flat, metric="euclidean"))  # (n, n) float64; 32 MB at n = 2,048
    repeat = np.triu(dist == 0.0, k=1).any(axis=0)  # row j repeats an earlier row (P1)
    if repeat.any():
        keep = np.flatnonzero(~repeat)
        dist = dist[np.ix_(keep, keep)]
    n_rows = dist.shape[0]
    sizes = list(range(C3_N_MIN, n_rows + 1, C3_DELTA))
    if len(sizes) < C3_MIN_SIZES:
        need = C3_N_MIN + (C3_MIN_SIZES - 1) * C3_DELTA
        raise ValueError(
            f"x_flat has {n_rows} distinct row{'s' * (n_rows != 1)} (of {x_flat.shape[0]}); the grid "
            f"{C3_N_MIN}:{C3_DELTA}:N needs at least {C3_MIN_SIZES} sizes, i.e. at least "
            f"{need} distinct rows"
        )
    rng = np.random.default_rng(C3_SEED)
    lengths = []
    for n in sizes:
        idx = np.sort(rng.choice(n_rows, size=n, replace=False))
        # Distinct rows have pairwise distances > 0, so every L_n > 0 and its log is defined.
        lengths.append(_tree_length(dist[np.ix_(idx, idx)]))
    m = _ols_slope([math.log(n) for n in sizes], [math.log(v) for v in lengths])
    if not m < 1.0:
        raise ValueError(
            f"log-log slope m = {m!r} >= 1: L(MST) grows at least linearly in n, so "
            "d = 1/(1 - m) is undefined (04 §6.1 P12)"
        )
    return 1.0 / (1.0 - m)


# --------------------------------------------------------------------------- helpers
def _check_points(x: np.ndarray, name: str) -> None:
    if not isinstance(x, np.ndarray) or x.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array (n_samples, n_coords)")
    if x.dtype != np.float64:
        raise ValueError(f"{name} must be float64, got {x.dtype}")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must be finite")


def _tree_length(dist: np.ndarray) -> float:
    """Eq. (2) for the points whose (n, n) Euclidean distance matrix is ``dist`` (P8, P9).

    Every pair i < j is stored explicitly in a CSR upper triangle. scipy's dense input path
    would drop every entry within about 1e-8 of zero as a non-edge (measured on scipy 1.17.1),
    which silently lengthens the tree whenever rows coincide.
    """
    n = dist.shape[0]
    rows, cols = np.triu_indices(n, k=1)  # row-major: row i holds columns i+1..n-1
    w = dist[rows, cols]  # fancy indexing returns a copy
    w[w == 0.0] = _ZERO_EDGE
    indptr = np.zeros(n + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(np.arange(n - 1, -1, -1, dtype=np.int64))
    tree = minimum_spanning_tree(csr_array((w, cols, indptr), shape=(n, n)))
    edges = tree.data
    if edges.size != n - 1:
        raise RuntimeError(f"MST has {edges.size} edges for {n} points: the graph is not spanning")
    return math.fsum(np.where(edges == _ZERO_EDGE, 0.0, edges).tolist())


def _ols_slope(u, v) -> float:
    """Slope of the OLS line v ≈ m·u + b (with an intercept), sums by ``math.fsum`` (P10)."""
    u = [float(a) for a in u]
    v = [float(b) for b in v]
    k = len(u)
    u_bar = math.fsum(u) / k
    v_bar = math.fsum(v) / k
    du = [a - u_bar for a in u]
    s_uv = math.fsum(a * (b - v_bar) for a, b in zip(du, v, strict=True))
    s_uu = math.fsum(a * a for a in du)
    return s_uv / s_uu
