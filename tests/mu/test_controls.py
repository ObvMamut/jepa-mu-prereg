"""Tests for the gate-1 FROZEN H5 trivial-baseline controls (``jepa_mu.mu.controls``, Task 12).

Spec: docs/architecture/04-evaluation.md §6 (the C1-C3 table), §6.1 (C3: arXiv:2606.03338's
estimator quoted verbatim, every free choice pinned as P1-P13, and the measured bias table the
tolerances below come from) and §7.5 (H5 ranks C3 by its slope m); 07-mu-estimator.md D2 and
§7.1 (C2 reads ``lam_centred``, never ``lam``). Each test checks the code against something it did not compute: a closed form, an
independent O(n²) Prim's algorithm, ``numpy.polyfit``, or a manifold of known dimension.

Nothing here reads real data. All inputs are synthetic and seeded with explicit generators.
"""

import functools
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import scipy.linalg

from jepa_mu.mu import controls, spectrum
from jepa_mu.mu.controls import C3Result, c1_log_size, c2_spectral_slope, c3_mst, mst_length
from jepa_mu.mu.spectrum import centred_covariance, second_moment

# 04 §6.1 "Measured accuracy", table A at R = 8 (fix round 2): the 5-cube in R^64 at N = 2,048
# has mean 4.584 and SD 0.053 over 10 data draws (bias -0.416). The band is |bias| + 4 SD =
# 0.628, rounded up to 0.7. (At R = 1 it was 0.389 + 4 x 0.138 = 0.94, so 1.0.)
TOL_CUBE5 = 0.7
# The circle in R^10: mean 1.013, SD 0.001 (bias +0.013). |bias| + 4 SD = 0.017, rounded up to
# 0.02. (At R = 1 the band had been widened to 0.05.)
TOL_CIRCLE = 0.02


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


@functools.cache
def _c3_cube(d: int, seed: int) -> C3Result:
    """c3_mst of _cube(2048, d, 64, seed), shared by the tests that need it.

    ``c3_mst`` is a pure function of its input (P6), so caching changes no result. It only
    avoids repeating a call that takes about 12 s at R = 8.
    """
    return c3_mst(_cube(2048, d, 64, seed=seed))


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
    """07 §7 linear algebra: eigh (the input is already symmetrized), descending."""
    return scipy.linalg.eigh(m, eigvals_only=True)[::-1].copy()


def _lam_uncentred(x: np.ndarray) -> np.ndarray:
    """DataSide.lam's recipe (07 D2): eigenvalues of Σ = XᵀX / n, from the frozen spectrum.py."""
    return _eigs_desc(second_moment(x))


def _lam_centred(x: np.ndarray) -> np.ndarray:
    """DataSide.lam_centred's recipe (07 D2): eigenvalues of C = X_cᵀX_c / n (spectrum.py)."""
    return _eigs_desc(centred_covariance(x))


def _with_outliers(x: np.ndarray, k: int, radius: float, seed: int) -> np.ndarray:
    """x with its first k rows moved by ``radius`` along random unit directions."""
    u = np.random.default_rng(seed).standard_normal((k, x.shape[1]))
    out = x.copy()
    out[:k] += radius * u / np.linalg.norm(u, axis=1, keepdims=True)
    return out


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
    r = _c3_cube(5, 1000)
    assert isinstance(r, C3Result) and (r.n_distinct, r.n_sizes) == (2048, 16)
    assert r.id_d is not None and abs(r.id_d - 5.0) <= TOL_CUBE5, r
    assert r.id_d == 1.0 / (1.0 - r.slope_m)  # P11: d is exactly the paper's relation of m


def test_c3_circle():
    """A second known-dimension manifold: the unit circle (d = 1) in R^10."""
    r = c3_mst(_circle(2048, 10, seed=1000))
    assert r.id_d is not None and abs(r.id_d - 1.0) <= TOL_CIRCLE, r


def test_c3_orders_dimensions():
    """C3 is used through ranks (Spearman, 04 §7.5): cubes of d = 2 < 5 < 8 are ordered, and
    ranking by m (what H5 uses) gives the same order as ranking by d wherever d exists."""
    rs = [_c3_cube(d, 1000) for d in (2, 5, 8)]
    assert rs[0].slope_m < rs[1].slope_m < rs[2].slope_m, rs
    assert rs[0].id_d < rs[1].id_d < rs[2].id_d, rs


def test_c3_files_the_slope_when_m_reaches_1():
    """P12 (controller ruling, Task 12 fix round 1): m >= 1 is filed, not raised.

    Three outliers at distance 1,000 from a 5-cube of 2,048 rows. A size-n subsample holds
    each one with probability n/N, so the small subsamples mostly miss all three (ln L is the
    bulk's alone) while the large ones always hold them (each adds an edge of ~1,000). That
    jump steepens the log-log line past 1, and since it is a property of the expectation,
    averaging the 8 subsamples per size (P5) keeps it (04 §6.1 table G′: m = 1.398 here).
    d = 1/(1 - m) is undefined there, so ``id_d`` is None, while m still ranks the cell (at the
    top) in H5. Fix round 2 moved the outliers from 100 to 1,000: with R = 8, distance 100
    gives m = 0.913 and no longer reaches 1.
    """
    r = c3_mst(_with_outliers(_cube(2048, 5, 64, seed=1000), k=3, radius=1000.0, seed=0))
    assert r.slope_m >= 1.0 and r.id_d is None, r
    assert 1.35 < r.slope_m < 1.45, r  # the recorded value, 1.398, with room for BLAS in QR
    assert (r.n_distinct, r.n_sizes) == (2048, 16)
    # The vertices of a regular simplex are the extreme case: L = (n - 1)·√2, so m > 1.
    simplex = c3_mst(np.eye(512))
    assert simplex.slope_m > 1.0 and simplex.id_d is None


@pytest.mark.parametrize(
    ("n_rows", "sizes"),
    [
        (512, [128, 256, 384, 512]),  # 128 divides N: the top size is N, the full set once
        # 128 does not divide N (as for the small alternates, or N = 2,047 after one repeat):
        # the grid stops at 512 < N, so every size, the top one included, gets 8 subsamples.
        (600, [128, 256, 384, 512]),
    ],
)
def test_c3_reproduces_the_pinned_procedure(n_rows, sizes):
    """An independent re-implementation of P2-P10 agrees: the grid, R = 8 averaged subsamples
    per size n < N with the full set once only at n = N, the draw order, the seed, Prim's MST
    and polyfit's OLS."""
    x = _cube(n_rows, 3, 6, seed=3)
    rng = np.random.default_rng(0)  # P6: one fresh default_rng(0) per call
    mean_logs = []
    for n in sizes:  # P2-P4 grid 128:128:N; P6: sizes ascending, then repeats 0..7 within a size
        if n == n_rows:  # P5: the full set, once, with no draw
            mean_logs.append(math.log(_prim_length(x)))
            continue
        logs = []
        for _ in range(8):  # P5: R = 8, each without replacement and sorted
            idx = np.sort(rng.choice(n_rows, size=n, replace=False))
            logs.append(math.log(_prim_length(x[idx])))
        mean_logs.append(np.mean(logs))
    m = np.polyfit(np.log(sizes), mean_logs, 1)[0]  # P10: OLS of mean ln L on ln n
    r = c3_mst(x)
    assert r.slope_m == pytest.approx(m, rel=1e-10)
    assert r.id_d == pytest.approx(1.0 / (1.0 - m), rel=1e-10)
    assert (r.n_distinct, r.n_sizes) == (n_rows, len(sizes))


def test_c3_deterministic():
    """Bit-identical on repeat, independent of and invisible to the global RNG (P6)."""
    x = _cube(1024, 4, 16, seed=11)
    np.random.seed(123)
    state = np.random.get_state()
    a = c3_mst(x)
    after = np.random.get_state()
    assert state[0] == after[0] and np.array_equal(state[1], after[1]) and state[2:] == after[2:]
    np.random.seed(999)  # a different global seed cannot matter: the generator is internal
    b = c3_mst(x)
    assert a == b  # every field, bit for bit


def test_c3_grid_adapts_to_small_alternates():
    """The four small alternates have 900 or 1,075 medprobe rows (03 §5.3): grid 128:128:N."""
    for n_rows, n_sizes in ((900, 7), (1075, 8)):  # 128..896 and 128..1024
        r = c3_mst(_cube(n_rows, 3, 8, seed=5))
        assert (r.n_distinct, r.n_sizes) == (n_rows, n_sizes)
        assert r.id_d is not None and 2.0 < r.id_d < 3.5, r


def test_c3_drops_repeated_rows():
    """P1: Z is the set of distinct rows. Repeats appended after their first occurrence leave
    C3 unchanged, bit for bit. Counting them instead would halve the estimate when every row
    is doubled (04 §6.1, table F). Duplicates do occur in practice: every constant z-normed
    series maps to the zero row (03 §3.1)."""
    x = _cube(1024, 3, 8, seed=2)
    with_repeats = np.vstack([x, x[:300], x[5:10]])
    r = c3_mst(with_repeats)
    assert r == c3_mst(x) and r.n_distinct == 1024


def test_c3_one_repeat_drops_the_top_grid_point():
    """P1 with P4: a single repeated row makes N = 2,047, so the grid stops at 1,920 (15 sizes)
    and every subsample is redrawn from a different population. The result is exactly that of
    the 2,047 distinct rows; ``n_distinct`` and ``n_sizes`` record it (04 §6.1 P1)."""
    x = _cube(2048, 5, 64, seed=1000)
    x[-1] = x[0]
    r = c3_mst(x)
    assert (r.n_distinct, r.n_sizes) == (2047, 15)
    assert r == c3_mst(np.ascontiguousarray(x[:2047]))


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        (np.random.default_rng(1).standard_normal((383, 3)), "383 distinct rows"),  # P13: < 3 sizes
        # 512 rows but only 300 distinct ones: P1 runs before P13.
        (np.random.default_rng(1).standard_normal((300, 3))[np.arange(512) % 300], "300 distinct"),
        (np.zeros((512, 4)), "1 distinct row"),  # one point, repeated
        (np.ones((512, 3), dtype=np.float32), "float64"),
        (np.ones(512), "2-D"),
        (np.asfortranarray(np.random.default_rng(1).standard_normal((512, 3))), "C-contiguous"),
        (np.full((512, 3), np.nan), "finite"),
        # Finite coordinates whose squared differences overflow: no distance, so no m.
        (np.random.default_rng(1).standard_normal((512, 3)) * 1e200, "pairwise distances"),
    ],
)
def test_c3_rejects_bad_input(bad, match):
    with pytest.raises(ValueError, match=match):
        c3_mst(bad)


def test_c3_pins_are_the_documented_constants():
    """04 §6 and §6.1's pins as module constants (the gate-1 hash covers this file)."""
    assert (controls.C3_N_MIN, controls.C3_DELTA, controls.C3_SEED) == (128, 128, 0)
    assert controls.C3_REPEATS == 8  # P5, fix round 2
    assert controls.C3_MIN_SIZES == 3
    assert controls.C2_MAX_RANK == 64
    # C2's floor is 07 D7's, imported from the frozen spectrum.py rather than restated.
    assert controls.EXCLUDE_REL is spectrum.EXCLUDE_REL and spectrum.EXCLUDE_REL == 1e-12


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


_THREAD_PROBE = """
import numpy as np
from jepa_mu.mu.controls import c2_spectral_slope, c3_mst
# Inputs built without BLAS (elementwise ops only), so only the controls could depend on threads.
rng = np.random.default_rng(4)
x = np.ascontiguousarray(rng.uniform(size=(1024, 6)) * np.array([1.0, 1.0, 1.0, 0.5, 0.1, 0.01]))
x[:2] += 50.0  # two far rows, so the outlier path is exercised as well
lam = np.sort(rng.uniform(size=200))[::-1].copy()
r = c3_mst(x)
print(repr(r.slope_m), repr(r.id_d), r.n_distinct, r.n_sizes, repr(c2_spectral_slope(lam)))
"""


def test_controls_thread_invariant_across_subprocesses():
    """C2 and C3 are bit-identical at 1 and 8 BLAS/OpenMP threads (01 §6.6 item 2).

    It must be a subprocess: this directory's conftest pins in-process BLAS to 1 thread, and a
    thread pool is sized once, when numpy loads. The environment is scrubbed to PATH plus the
    thread variables, and ``-I`` drops PYTHONPATH, the user site and the working directory.
    """
    outs = []
    for threads in ("1", "8"):
        env = {"PATH": os.environ.get("PATH", "")}
        env.update(
            dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"), threads)
        )
        res = subprocess.run(
            [sys.executable, "-I", "-c", _THREAD_PROBE],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        outs.append(res.stdout)
    assert outs[0] == outs[1], outs
    assert outs[0].split()[2:4] == ["1024", "8"]
