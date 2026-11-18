"""Tests for the gate-1 FROZEN H5 trivial-baseline controls (``jepa_mu.mu.controls``, Task 12).

Spec: docs/architecture/04-evaluation.md §6 (the C1-C3 table) and §6.1 (C3: arXiv:2606.03338's
estimator quoted verbatim, every free choice pinned as P1-P13, and the measured bias table the
tolerances below come from); 07-mu-estimator.md D2 and §7.1 (C2 reads ``lam_centred``, never
``lam``). Each test checks the code against something it did not compute: a closed form, an
independent O(n²) Prim's algorithm, ``numpy.polyfit``, or a manifold of known dimension.

Nothing here reads real data. All inputs are synthetic and seeded with explicit generators.
"""

import math
import subprocess
import sys

import numpy as np
import pytest
import scipy.linalg

from jepa_mu.mu import controls
from jepa_mu.mu.controls import c1_log_size, c2_spectral_slope, c3_mst_id, mst_length

# 04 §6.1 "Measured accuracy": the 5-cube in R^64 at N = 2,048 has mean 4.611 and SD 0.138 over
# 10 data draws (bias -0.389). The band is |bias| + 4 SD = 0.94, rounded up to 1.0.
TOL_CUBE5 = 1.0
# The circle in R^10: mean 1.012, SD 0.002 (bias +0.012). |bias| + 4 SD = 0.02, widened to 0.05.
TOL_CIRCLE = 0.05


# --------------------------------------------------------------------------- generators
def _embed(z: np.ndarray, ambient: int, rng: np.random.Generator) -> np.ndarray:
    """Isometric linear embedding of the rows of z into R^ambient (orthonormal columns)."""
    q, _ = np.linalg.qr(rng.standard_normal((ambient, z.shape[1])))
    return np.ascontiguousarray(z @ q.T)


def _cube(n: int, d: int, ambient: int, seed: int) -> np.ndarray:
    """n points uniform in [0, 1]^d, isometrically embedded in R^ambient (04 §6.1 table A)."""
    rng = np.random.default_rng(seed)
    return _embed(rng.uniform(size=(n, d)), ambient, rng)


def _circle(n: int, ambient: int, seed: int) -> np.ndarray:
    """n points uniform on the unit circle, isometrically embedded in R^ambient."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(0.0, 2.0 * np.pi, n)
    return _embed(np.column_stack([np.cos(t), np.sin(t)]), ambient, rng)


def _prim_length(x: np.ndarray) -> float:
    """Reference MST length (Eq. 2) by Prim's algorithm on the dense distance matrix.

    Independent of scipy's csgraph: it has no "zero means no edge" convention, so duplicate
    rows contribute their true length 0.
    """
    d = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=-1))
    n = len(x)
    in_tree = np.zeros(n, dtype=bool)
    in_tree[0] = True
    best = d[0].copy()
    total = 0.0
    for _ in range(n - 1):
        cand = np.where(in_tree, np.inf, best)
        j = int(np.argmin(cand))
        total += float(cand[j])
        in_tree[j] = True
        best = np.minimum(best, d[j])
    return total


def _eigs_desc(m: np.ndarray) -> np.ndarray:
    """07 §7 linear algebra: eigh of the symmetrized matrix, eigenvalues only, descending."""
    return scipy.linalg.eigh((m + m.T) / 2.0, eigvals_only=True)[::-1].copy()


def _lam_uncentred(x: np.ndarray) -> np.ndarray:
    """DataSide.lam's recipe (07 D2): eigenvalues of Σ = XᵀX / n."""
    return _eigs_desc(x.T @ x / x.shape[0])


def _lam_centred(x: np.ndarray) -> np.ndarray:
    """DataSide.lam_centred's recipe (07 D2): X_c = X - mean, C = X_cᵀX_c / n."""
    xc = x - x.mean(axis=0)
    return _eigs_desc(xc.T @ xc / x.shape[0])


# --------------------------------------------------------------------------- C1
def test_c1_log_size():
    assert c1_log_size(1000) == 3.0
    assert c1_log_size(1) == 0.0
    assert c1_log_size(3241) == math.log10(3241)  # FordA's train count (03 §4)
    assert c1_log_size(np.int64(45000)) == math.log10(45000)


@pytest.mark.parametrize("bad", [0, -5, 2.5, 3.0, True, "100"])
def test_c1_rejects_non_positive_and_non_int(bad):
    with pytest.raises((TypeError, ValueError)):
        c1_log_size(bad)


# --------------------------------------------------------------------------- C2
def test_c2_power_law_exact():
    """λ_i = i^-1.5 is an exact power law, so the OLS slope is -1.5 to rounding."""
    lam = np.arange(1, 201, dtype=np.float64) ** -1.5
    assert abs(c2_spectral_slope(lam) - (-1.5)) < 1e-12


def test_c2_rank_cap_64():
    """Only ranks 1..64 enter: a different decay from rank 65 on changes nothing."""
    i = np.arange(1, 101, dtype=np.float64)
    lam = np.where(i <= 64, i**-1.5, 64.0**-1.5 * (i / 64.0) ** -6.0)
    assert abs(c2_spectral_slope(lam) - (-1.5)) < 1e-12
    assert np.all(lam > 1e-12 * lam[0])  # every rank is "nonzero"; the cap alone cuts at 64


def test_c2_nonzero_rule():
    """Ranks count only while λ > 1e-12·λ_max (strict). Below that, values are dropped."""
    head = np.arange(1, 11, dtype=np.float64) ** -2.0
    # Exactly at the floor, below it, zero and eigh's tiny negative rounding: all dropped.
    tail = np.array([1e-12, 5e-13, 0.0, -3e-16])
    assert abs(c2_spectral_slope(np.concatenate([head, tail])) - (-2.0)) < 1e-12
    # One value just above the floor is counted: the slope becomes the OLS fit over 11 ranks.
    lam11 = np.concatenate([head, [2e-12], tail])
    i = np.arange(1, 12, dtype=np.float64)
    ref = np.polyfit(np.log(i), np.log(lam11[:11]), 1)[0]
    got = c2_spectral_slope(lam11)
    assert abs(got - ref) < 1e-12
    assert got < -2.5  # the tiny 11th value steepens the fit visibly


@pytest.mark.parametrize(
    "bad",
    [
        np.arange(1.0, 10.0),  # ascending: eigh's raw order, not reversed
        np.zeros(8),  # no positive eigenvalue
        np.array([1.0, 1e-13, 0.0]),  # one rank above the floor: no slope
        np.array([1.0, np.nan, 0.1]),
        np.array([[1.0, 0.5]]),  # 2-D
        np.array([3, 2, 1]),  # int dtype
    ],
)
def test_c2_rejects(bad):
    with pytest.raises(ValueError):
        c2_spectral_slope(bad)


def test_c2_centred_vs_uncentred_on_a_large_mean():
    """Why C2 is called on ``lam_centred`` and never on ``lam`` (07 D2, user ruling 2026-11-09).

    X has a covariance whose eigenvalues decay as i^-2. Adding a constant mean of 1e3 to every
    coordinate leaves the centred spectrum, and so C2, unchanged. The uncentred spectrum
    instead gains the rank-one term x̄x̄ᵀ (λ₁ ≈ 32·1e6), which dominates the log-log fit.
    """
    rng = np.random.default_rng(0)
    n, dim = 2000, 32
    scales = np.arange(1, dim + 1, dtype=np.float64) ** -1.0  # SD_i = 1/i, so λ_i ≈ i^-2
    x = rng.standard_normal((n, dim)) * scales
    shifted = x + 1e3

    c2_centred = c2_spectral_slope(_lam_centred(x))
    c2_centred_shifted = c2_spectral_slope(_lam_centred(shifted))
    c2_uncentred_shifted = c2_spectral_slope(_lam_uncentred(shifted))

    assert abs(c2_centred - (-2.0)) < 0.1  # the data's own decay
    assert abs(c2_centred_shifted - c2_centred) < 1e-9  # the mean does not move C2
    assert c2_uncentred_shifted < c2_centred - 1.0  # λ₁ = the mean image steepens the fit


# --------------------------------------------------------------------------- MST length
@pytest.mark.parametrize("case", ["generic", "duplicates", "near_duplicates"])
def test_mst_length_matches_prim(case):
    """Eq. 2 against an independent Prim's algorithm, including zero and sub-1e-8 edges.

    scipy's dense csgraph input treats entries within about 1e-8 of zero as "no edge" (04 §6.1
    P8), which would make a duplicate pair cost a full edge instead of 0. These cases catch it.
    """
    rng = np.random.default_rng(7)
    x = rng.standard_normal((60, 7))
    if case == "duplicates":
        x[50:] = x[:10]  # 10 exact duplicate rows
    elif case == "near_duplicates":
        x[50:] = x[:10] + 1e-10  # distances ~2.6e-10, below scipy's dense null tolerance
    ref = _prim_length(x)
    assert mst_length(x) == pytest.approx(ref, rel=1e-12, abs=0.0)


def test_mst_length_ties_exact():
    """A 6×6 unit lattice has many tied MSTs; every one has length exactly 35."""
    g = np.arange(6, dtype=np.float64)
    x = np.array([[a, b] for a in g for b in g])
    assert mst_length(x) == 35.0
    assert mst_length(x[::-1].copy()) == 35.0  # row order cannot move the sum (math.fsum)


# --------------------------------------------------------------------------- C3
def test_c3_linear_subspace():
    """2,048 points uniform in a 5-D cube, linearly (isometrically) embedded in R^64."""
    x = _cube(2048, 5, 64, seed=1000)
    d = c3_mst_id(x)
    assert abs(d - 5.0) <= TOL_CUBE5, d


def test_c3_circle():
    """A second known-dimension manifold: the unit circle (d = 1) in R^10."""
    x = _circle(2048, 10, seed=1000)
    d = c3_mst_id(x)
    assert abs(d - 1.0) <= TOL_CIRCLE, d


def test_c3_orders_dimensions():
    """C3 is used through ranks (Spearman, 04 §7.5): it must order cubes of d = 2 < 5 < 8."""
    ds = [c3_mst_id(_cube(2048, d, 64, seed=1000)) for d in (2, 5, 8)]
    assert ds[0] < ds[1] < ds[2], ds


def test_c3_reproduces_the_pinned_procedure():
    """An independent re-implementation of P2-P10 (grid, sampling, seed, Prim, OLS) agrees."""
    x = _cube(512, 3, 6, seed=3)
    rng = np.random.default_rng(0)  # P6: a fresh default_rng(0) per call
    sizes = [128, 256, 384, 512]  # P2-P4: 128:128:N with N = 512
    lengths = []
    for n in sizes:
        idx = np.sort(rng.choice(512, size=n, replace=False))  # P5: without replacement
        lengths.append(_prim_length(x[idx]))
    m = np.polyfit(np.log(sizes), np.log(lengths), 1)[0]  # P10: OLS of log L on log n
    assert c3_mst_id(x) == pytest.approx(1.0 / (1.0 - m), rel=1e-10)


def test_c3_deterministic():
    """Bit-identical on repeat, independent of and invisible to the global RNG (P6)."""
    x = _cube(1024, 4, 16, seed=11)
    np.random.seed(123)
    state = np.random.get_state()
    a = c3_mst_id(x)
    after = np.random.get_state()
    assert state[0] == after[0] and np.array_equal(state[1], after[1]) and state[2:] == after[2:]
    np.random.seed(999)  # a different global seed cannot matter: the generator is internal
    b = c3_mst_id(x)
    assert a == b  # bit for bit


def test_c3_grid_adapts_to_small_alternates():
    """The four small alternates have 900 or 1,075 medprobe rows (03 §5.3): grid 128:128:N."""
    for n_rows in (900, 1075):
        d = c3_mst_id(_cube(n_rows, 3, 8, seed=5))
        assert math.isfinite(d) and 2.0 < d < 3.5


def test_c3_drops_repeated_rows():
    """P1: Z is the set of distinct rows. Repeats appended after their first occurrence leave
    C3 unchanged, bit for bit. Counting them instead would halve the estimate when every row
    is doubled (04 §6.1, table F). Duplicates do occur in practice: every constant z-normed
    series maps to the zero row (03 §3.1)."""
    x = _cube(1024, 3, 8, seed=2)
    with_repeats = np.vstack([x, x[:300], x[5:10]])
    assert c3_mst_id(with_repeats) == c3_mst_id(x)


def test_c3_rejects_superlinear_growth():
    """The vertices of a regular simplex: L = (n - 1)·√2 grows faster than n, so m > 1 and
    d = 1/(1 - m) is undefined (P12). The control raises rather than file a number."""
    with pytest.raises(ValueError, match="slope"):
        c3_mst_id(np.eye(512))


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        (np.random.default_rng(1).standard_normal((383, 3)), "383 distinct rows"),  # P13: < 3 sizes
        # 512 rows but only 300 distinct ones: P1 runs before P13.
        (np.random.default_rng(1).standard_normal((300, 3))[np.arange(512) % 300], "300 distinct"),
        (np.zeros((512, 4)), "1 distinct row"),  # one point, repeated
        (np.ones((512, 3), dtype=np.float32), "float64"),
        (np.ones(512), "2-D"),
        (np.full((512, 3), np.nan), "finite"),
    ],
)
def test_c3_rejects_bad_input(bad, match):
    with pytest.raises(ValueError, match=match):
        c3_mst_id(bad)


def test_c3_pins_are_the_documented_constants():
    """04 §6.1's pins as module constants (the gate-1 hash covers this file)."""
    assert (controls.C3_N_MIN, controls.C3_DELTA, controls.C3_SEED) == (128, 128, 0)
    assert controls.C3_MIN_SIZES == 3
    assert (controls.C2_MAX_RANK, controls.C2_REL_FLOOR) == (64, 1e-12)


# --------------------------------------------------------------------------- frozen-core rule
def test_controls_import_is_torch_free():
    """01 §6.6: the μ core, controls included, never imports torch, directly or transitively."""
    code = (
        "import sys\n"
        "import jepa_mu.mu.controls\n"
        "bad = sorted(m for m in sys.modules if m == 'torch' or m.startswith('torch.'))\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-I", "-c", code], check=True)
