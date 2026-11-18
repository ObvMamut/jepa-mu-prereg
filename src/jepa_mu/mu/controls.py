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
  i = 1..min(64, #{λ > 1e-12·λ_max}), the floor being ``spectrum.EXCLUDE_REL`` (07 D7). Task 13 calls it as ``c2_spectral_slope(ds.lam_centred)``,
  **never** on ``ds.lam`` (user ruling 2026-11-09; 07 D2, §7.1). The uncentred spectrum's λ₁ is
  dominated by the mean term x̄x̄ᵀ, which would make the fit measure the mean instead of the
  spectrum's decay. ``test_c2_centred_vs_uncentred_on_a_large_mean`` shows the difference.
* ``c3_mst(x_flat) -> C3Result``: C3 = the MST intrinsic-dimension fit of the raw tokenized
  medprobe rows, ``x_flat = tokenizers.flatten(tokenize(spec, x_medprobe))``, shape (2048, N),
  C-contiguous float64 (or the whole train split for the four small alternates, 03 §5.3).
  ``C3Result`` files the log-log slope ``slope_m`` **always** and the dimension
  ``id_d = 1/(1 − m)`` only when m < 1, else ``None`` (P11, P12; controller ruling, Task 12 fix
  round 1). **H5 ranks C3 by m** (04 §7.5): 1/(1 − m) is strictly increasing on m < 1, so the
  ranks agree wherever d exists, and m stays defined where d does not. Plain outliers do push
  m to 1 or above (04 §6.1 table G), so "d only" would leave cells without a value.
* ``mst_length(x)``: the Eq. 2 length of the rows' minimum spanning tree. C3 computes the same
  quantity from its precomputed distance matrix; the function is exposed for the tests.
* The pins as module constants (``C2_MAX_RANK``, ``C3_*``), each explained in 04 §6 and §6.1.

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

**One deliberate deviation from Algorithm 1 (P5; controller ruling, Task 12 fix round 2).**
Algorithm 1 draws one subsample per size. Here every size n < N gets ``C3_REPEATS`` = 8
independent subsamples, and the fit uses the mean of their ln L. The full set (n = N) is used
once, because every repeat of it would be identical. Why: with one draw, the same data give d̂
with a seed CV of up to 16% at high d̂ (04 §6.1 table H). A noisy control is easy for μ to
beat, so H5 would be testing μ against a strawman. Averaging makes the control as strong as
we reasonably can, which is the conservative choice against our own hypothesis.

Determinism and the frozen-core rules (01 §6.6)
-----------------------------------------------
* numpy, scipy and the standard library only. No torch, directly or transitively (a test runs
  the import in a ``python -I`` subprocess).
* float64 throughout. Nothing here calls BLAS. ``pdist`` evaluates each pair as √Σ(x − y)²
  in its own C loop, the MST is a single-threaded graph algorithm, and every sum is
  ``math.fsum``, which is correctly rounded and therefore independent of order. C2 and C3
  are bit-identical run to run, whatever the thread settings.
* One explicit generator, ``numpy.random.default_rng(C3_SEED)``, is created fresh inside each
  ``c3_mst`` call. The global RNG is never touched. A C3 value is therefore a pure function
  of ``x_flat``, and the order in which datasets are processed cannot change it.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

# The relative "nonzero" floor is 07 D7's, imported rather than restated so the two cannot drift.
from jepa_mu.mu.spectrum import EXCLUDE_REL

# C2 (04 §6): the rank cap.
C2_MAX_RANK = 64

# C3 (04 §6.1): subsample grid n_min:Δ:N (P2-P4), subsamples per size n < N (P5), the
# generator's seed (P6) and the fewest grid sizes a fit may use (P13).
C3_N_MIN = 128
C3_DELTA = 128
C3_REPEATS = 8
C3_SEED = 0
C3_MIN_SIZES = 3

# P8: a stored stand-in for a zero-length edge. scipy's csgraph reads an explicit 0 as "no edge"
# on some paths, so exact zeros are stored as the smallest positive float and summed as 0.
# No real distance can equal it: the smallest positive √Σ(x − y)² is about 2.2e-162. C3 drops
# repeated rows first (P1), so only ``mst_length`` on a multiset ever stores it.
_ZERO_EDGE = float(np.nextafter(0.0, 1.0))


@dataclass(frozen=True)
class C3Result:
    """What C3 files per dataset × tokenizer (04 §6.1 P11, P12). H5 ranks by ``slope_m``."""

    slope_m: float  # m: OLS slope of ln L_n on ln n (P10). Always finite and always filed
    id_d: float | None  # d = 1/(1 − m) when m < 1; None (JSON null) when m >= 1 (P12)
    n_distinct: int  # N: rows left after P1 (== x_flat.shape[0] when no row repeats)
    n_sizes: int  # len(n_min:Δ:N): 16 at N = 2,048, but 15 at N = 2,047 (one repeat)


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
    k = min(C2_MAX_RANK, int(np.count_nonzero(lam > EXCLUDE_REL * lam[0])))
    if k < 2:
        raise ValueError(f"only {k} eigenvalue(s) above {EXCLUDE_REL:g}·λ_max: no slope")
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
    return _tree_length(_distances(x, "x"))


def c3_mst(x_flat: np.ndarray) -> C3Result:
    """C3: the dim_MST fit of the rows of ``x_flat`` (arXiv:2606.03338 Alg. 1; 04 §6.1).

    1. Distances (P7): ``pdist(x_flat, "euclidean")`` once, in float64. Every subsample's
       distances are read from that matrix, which gives the same bits as recomputing them.
    2. Point set (P1): row j is dropped iff its distance to some earlier row is exactly 0, so
       Z is the set of distinct rows, in their original order, and N = their count.
    3. Grid (P2-P4): sizes n = 128, 256, ... up to and including N when 128 divides N; that is
       16 sizes for 2,048 distinct medprobe rows.
    4. Subsamples (P5, P6): one fresh ``default_rng(0)``. For each size n < N, in ascending
       order, repeats r = 0..7 in turn each draw ``rng.choice(N, size=n, replace=False)``,
       sorted. At n = N the full set is used once and nothing is drawn.
    5. Length (P8, P9): L_{n,r} = the Eq. 2 length of that subsample's MST, through
       ``scipy.sparse.csgraph.minimum_spanning_tree``; y_n = the mean over r of ln L_{n,r}.
    6. Fit (P10): m = the OLS slope of y_n on ln n, with an intercept, one point per size.
    7. Output (P11, P12): ``slope_m`` = m always; ``id_d`` = 1/(1 − m) if m < 1, else None.
       m >= 1 is a value, not an error: a few far outliers produce it (table G), because each
       one adds a long edge to a size-n subsample with probability about n/N.

    Raises ValueError (P13) on an input that is not 2-D, float64, C-contiguous and finite, on
    pairwise distances that overflow float64, on fewer than 3 grid sizes (N < 384 distinct
    rows) and on a non-finite m.
    """
    _check_points(x_flat, "x_flat")
    dist = _distances(x_flat, "x_flat")  # (n, n) float64; 32 MB at n = 2,048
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
    mean_log_lengths = []
    for n in sizes:  # ascending (P6)
        # Distinct rows have pairwise distances > 0, so every L > 0 and its log is defined.
        if n == n_rows:  # the full set: every repeat would be the same tree, so no draw (P5)
            logs = [math.log(_tree_length(dist))]
        else:
            logs = []
            for _ in range(C3_REPEATS):  # repeats r = 0..R-1, from the one generator (P6)
                idx = np.sort(rng.choice(n_rows, size=n, replace=False))
                logs.append(math.log(_tree_length(dist[np.ix_(idx, idx)])))
        mean_log_lengths.append(math.fsum(logs) / len(logs))
    m = _ols_slope([math.log(n) for n in sizes], mean_log_lengths)
    if not math.isfinite(m):
        raise ValueError(f"log-log slope m = {m!r} is not finite")
    return C3Result(
        slope_m=m,
        id_d=1.0 / (1.0 - m) if m < 1.0 else None,
        n_distinct=n_rows,
        n_sizes=len(sizes),
    )


# --------------------------------------------------------------------------- helpers
def _check_points(x: np.ndarray, name: str) -> None:
    if not isinstance(x, np.ndarray) or x.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array (n_samples, n_coords)")
    if x.dtype != np.float64:
        raise ValueError(f"{name} must be float64, got {x.dtype}")
    if not x.flags.c_contiguous:  # as spectrum.data_side_from_x (07 §7.1 step 1)
        raise ValueError(f"{name} must be C-contiguous")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must be finite")


def _distances(x: np.ndarray, name: str) -> np.ndarray:
    """(n, n) float64 Euclidean distances by ``pdist`` (P7); raises if any overflows float64."""
    condensed = pdist(x, metric="euclidean")
    if not np.all(np.isfinite(condensed)):
        raise ValueError(f"pairwise distances of {name} are not finite (float64 overflow)")
    return squareform(condensed)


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
