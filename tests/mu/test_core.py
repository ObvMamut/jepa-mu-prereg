"""Tests for the frozen μ core: ``jepa_mu.mu.{spectrum, predictor_side, aggregate}`` (Task 11).

Spec: docs/architecture/07-mu-estimator.md §6.2 (the oracle), §7 and §7.1 (pinned signatures,
step-by-step recipes, extra tests), D1-D15. The tests check behaviour against something the
code under test did not compute: a closed form, a brute-force materialization, the upstream
golden (``tests/golden/upstream_oracle.json``), an exact definition evaluated by enumeration,
or the numbers 07 Appendix A printed from its own (numpy.linalg) prototype.

Nothing here reads real data, and only ``test_init_parity_with_torch`` imports torch (inside the
test), because the μ core must never pull it in (01 §6.6).
"""

import functools
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg
import scipy.stats

from jepa_mu.data.masks import keep_moments
from jepa_mu.models.recipes import load_recipe
from jepa_mu.mu import predictor_side as pside_mod
from jepa_mu.mu.aggregate import (
    cell_summary,
    degeneracy_report,
    h2_row_fields,
    h2_theta_star,
    pred_factor_scalar,
    side_ablations,
    unstable_count,
    upstream_sorted_count,
)
from jepa_mu.mu.predictor_side import (
    PredSide,
    init_draws,
    pred_side_from_matrices,
    predictor_side,
)
from jepa_mu.mu.spectrum import (
    DataSide,
    centred_covariance,
    data_side_from_x,
    expand_moments,
    masked_moments,
    second_moment,
)
from jepa_mu.utils.hashing import canonical_json

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests" / "golden" / "upstream_oracle.json"
RECIPES = ROOT / "configs" / "backbones"


# --------------------------------------------------------------------------- helpers


@functools.cache
def _golden() -> dict:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


@functools.cache
def _recipe(name: str):
    return load_recipe(name, RECIPES)


@functools.cache
def _d6(name: str, p_tgt: float = 0.5) -> PredSide:
    """The 64 D6 draws of a backbone, exactly as Task 13 builds them (fresh rng(0))."""
    return predictor_side(_recipe(name), p_tgt, 64, np.random.default_rng(0))


def _bernoulli(n_coord: int, p: float) -> tuple[np.ndarray, np.ndarray]:
    """Analytic i.i.d. Bernoulli(p) keep moments: ρ = p·1, P = p²·11ᵀ + (p − p²)·I (07 D3)."""
    return np.full(n_coord, p), np.full((n_coord, n_coord), p * p) + (p - p * p) * np.eye(n_coord)


def _rel(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b) / np.abs(b)))


def _block_masks(rng: np.random.Generator, n: int, n_tokens: int, never: tuple = ()) -> np.ndarray:
    """(n, T) bool token-keep masks with correlated neighbours: keep one random contiguous run of
    tokens per sample (a structured, non-Bernoulli mask), minus the ``never`` tokens."""
    m = np.zeros((n, n_tokens), dtype=bool)
    for i in range(n):
        lo = int(rng.integers(0, n_tokens))
        hi = int(rng.integers(lo + 1, n_tokens + 1))
        m[i, lo:hi] = True
    m[:, list(never)] = False
    return m


def _structured_side(seed: int = 0, n: int = 300, widths=(1, 3, 2, 4), never: tuple = ()):
    """A small data side with structured (block) masks and non-unit token widths."""
    rng = np.random.default_rng(seed)
    coord_token = np.repeat(np.arange(len(widths), dtype=np.int64), widths)
    n_coord = coord_token.size
    mix = rng.standard_normal((n_coord, n_coord)) * 0.5 + np.eye(n_coord)
    x = np.ascontiguousarray(rng.standard_normal((n, n_coord)) @ mix + 0.3)
    rho_t, p_t = keep_moments(_block_masks(rng, 1024, len(widths), never))
    rho, p = expand_moments(rho_t, p_t, coord_token)
    return x, rho, p


def _random_pred(seed: int, d: int = 7, ranks=(7, 7, 7, 4, 4, 4), scale: float = 0.2) -> np.ndarray:
    """(len(ranks), d, d) float64 W_p stack; draw i has rank ranks[i]."""
    rng = np.random.default_rng(seed)
    out = []
    for k in ranks:
        out.append(scale * (rng.standard_normal((d, k)) @ rng.standard_normal((k, d))) / k)
    return np.stack(out)


def _brute_stats(r: np.ndarray, t_row: np.ndarray, thresh: float, d_fam: int, n_dim: int) -> dict:
    """Every per-draw statistic from the materialized product (07 D1, D8): the reference."""
    tv = t_row[~np.isnan(t_row)]
    prod = r[:, None] * tv[None, :]
    hit = prod > thresh
    return {
        "count": int(hit.sum()),
        "frac": int(hit.sum()) / (r.size * tv.size),
        "mu_max": float(prod.max()),
        "r_tight": min(int(hit.any(axis=0).sum()), int(hit.any(axis=1).sum()), d_fam, n_dim),
    }


# --------------------------------------------------------------------------- import hygiene


def test_no_torch_import():
    code = (
        "import sys\n"
        "import jepa_mu.mu.spectrum, jepa_mu.mu.predictor_side, jepa_mu.mu.aggregate\n"
        "bad = sorted(m for m in sys.modules if m == 'torch' or m.startswith('torch.'))\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-I", "-c", code], check=True)


# --------------------------------------------------------------------------- data side


def test_masked_moments_bernoulli_closed_form():
    """Eq. 10: under i.i.d. Bernoulli(p), Σ11 = p·diag(Σ) + p²·offdiag(Σ) and ΣX1 = p·Σ."""
    rng = np.random.default_rng(3)
    g = rng.standard_normal((40, 9))
    sigma = g.T @ g / 40 + 0.1
    for p in (0.5, 0.3, 0.85):
        rho, pp = _bernoulli(9, p)
        s11, sx1 = masked_moments(sigma, rho, pp)
        d = np.diag(np.diag(sigma))
        np.testing.assert_allclose(s11, p * d + p * p * (sigma - d), rtol=0, atol=1e-12)
        np.testing.assert_allclose(sx1, p * sigma, rtol=0, atol=1e-12)


def test_masked_moments_match_definition():
    """Σ11 = E[x₁x₁ᵀ] and ΣX1 = E[x x₁ᵀ] with x₁ = m ⊙ x, the mask drawn independently of x (Eq. 2,
    07 D3), evaluated by enumerating every (sample, mask) pair. Non-constant ρ pins that
    Σ·diag(ρ) scales the *columns* (the context side), not the rows."""
    rng = np.random.default_rng(4)
    x = rng.standard_normal((25, 6)) + 0.5
    masks = rng.random((30, 6)) < np.array([0.9, 0.1, 0.5, 0.7, 0.3, 0.6])
    s11_ref = np.zeros((6, 6))
    sx1_ref = np.zeros((6, 6))
    for m in masks:
        x1 = x * m
        s11_ref += x1.T @ x1 / x.shape[0]
        sx1_ref += x.T @ x1 / x.shape[0]
    s11_ref /= masks.shape[0]
    sx1_ref /= masks.shape[0]
    rho, pp = keep_moments(masks)
    s11, sx1 = masked_moments(x.T @ x / x.shape[0], rho, pp)
    np.testing.assert_allclose(s11, s11_ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(sx1, sx1_ref, rtol=0, atol=1e-12)
    assert not np.allclose(sx1, sx1.T)  # structured masks: ΣX1 is not symmetric


def test_expand_moments_equals_coordinate_level_moments():
    """Token → coordinate expansion (07 D3) equals the moments of the coordinate-level masks
    obtained by repeating each token's keep bit over its width, bit for bit."""
    rng = np.random.default_rng(5)
    widths = np.array([1, 3, 2, 4, 1])
    coord_token = np.repeat(np.arange(widths.size, dtype=np.int64), widths)
    masks = _block_masks(rng, 200, widths.size)
    rho_t, p_t = keep_moments(masks)
    rho, pp = expand_moments(rho_t, p_t, coord_token)
    rho_ref, p_ref = keep_moments(np.repeat(masks, widths, axis=1))
    assert rho.dtype == np.float64 and pp.dtype == np.float64
    assert np.array_equal(rho, rho_ref)
    assert np.array_equal(pp, p_ref)


def _whitened_x(rng: np.random.Generator, n: int, q: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """Gaussian-looking rows whose uncentred second moment is exactly Q diag(λ) Qᵀ (to rounding):
    x = √n · U diag(√λ) Qᵀ with U the orthonormal left factor of a Gaussian (n, N) matrix."""
    u = np.linalg.svd(rng.standard_normal((n, lam.size)), full_matrices=False)[0]
    return np.ascontiguousarray(math.sqrt(n) * (u * np.sqrt(lam)) @ q.T)


def _hadamard(n: int) -> np.ndarray:
    h = np.array([[1.0]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def test_gaussian_analytic():
    """06 §7.1 correctness anchor. Σ = Q diag(λ) Qᵀ with Q = H/√N (so diag(Σ) = mean(λ)·1) and
    Bernoulli(p) masks give, in closed form (Eq. 10 + Eq. 7):
    a_k = p²λ_k + p(1 − p)λ̄, c_k = pλ_k, r_k = λ_k / (pλ_k + (1 − p)λ̄), δ_dec = 0.
    The count is then hand-computable for a predictor with equal singular values."""
    n_dim, p = 16, 0.3
    lam = 1.0 / np.arange(1, n_dim + 1)
    lam_bar = lam.mean()
    q = _hadamard(n_dim) / 4.0
    x = _whitened_x(np.random.default_rng(0), 256, q, lam)
    ds = data_side_from_x(x, *_bernoulli(n_dim, p))
    assert ds.n_excluded == 0
    assert _rel(ds.lam, lam) < 1e-10
    assert _rel(ds.a, p * p * lam + p * (1 - p) * lam_bar) < 1e-10
    assert _rel(ds.c, p * lam) < 1e-10
    r_closed = lam / (p * lam + (1 - p) * lam_bar)
    assert _rel(ds.r, r_closed) < 1e-10
    assert ds.decoupling_residual < 1e-10
    # Predictor W_p = 0.25·Q: all 16 singular values 0.25, so t ≡ 0.5 / 0.25 = 2. Then
    # r_k·2 > 1 ⇔ λ_k(1 − p/2) > (1 − p)λ̄/2 ⇔ 1/k > 0.08704 ⇔ k ≤ 11: |U| = 11 × 16 = 176.
    ps = pred_side_from_matrices((0.25 * q)[None], 0.5)
    assert np.min(np.abs(r_closed * 2.0 - 1.0)) > 0.03  # the hand count has a wide margin
    assert unstable_count(ds.r, ps.t[0]) == 176
    assert cell_summary(ds, ps)["unstable_count"] == 176.0


def test_data_side_fields():
    """07 §7.1 shapes, dtypes and order; a == a_all[:n_valid] exactly; a_all >= 0; desc arrays."""
    x, rho, pp = _structured_side(seed=1, never=(2,))  # token 2 (2 coordinates) never context
    ds = data_side_from_x(x, rho, pp)
    n_dim = x.shape[1]
    n_valid = ds.a.size
    assert isinstance(ds, DataSide)
    assert ds.n_excluded == n_dim - n_valid == 2 and type(ds.n_excluded) is int
    assert type(ds.decoupling_residual) is float and 0 < ds.decoupling_residual < 1
    for name in ("lam", "lam_centred", "a_all", "gamma_data"):
        assert getattr(ds, name).shape == (n_dim,)
    for name in ("a", "c", "r"):
        assert getattr(ds, name).shape == (n_valid,)
    for name in ("lam", "lam_centred", "a", "c", "r", "a_all", "gamma_data"):
        arr = getattr(ds, name)
        assert arr.dtype == np.float64 and arr.flags.c_contiguous
        with pytest.raises(ValueError):
            arr[0] = 0.0  # read-only: one data side is shared by three backbone cells
    for name in ("lam", "lam_centred", "a", "a_all", "gamma_data"):
        arr = getattr(ds, name)
        assert np.all(arr[:-1] >= arr[1:]), name
    assert np.array_equal(ds.a, ds.a_all[:n_valid])
    assert np.all(ds.a_all >= 0.0)
    assert np.array_equal(ds.r, np.abs(ds.c) / ds.a)
    assert np.all(ds.a > 1e-12 * ds.a[0])


def test_negative_drive_uses_absolute_value():
    """07 D4 / Eq. 51: r_k = |c_k| / a_k. Under a non-symmetric ΣX1 a Rayleigh quotient can be
    negative; it is filed signed in ``c``, counted in ``n_negative_c``, and enters r by modulus.
    Σ = [[1, -0.95], [-0.95, 1]] with test-only moments ρ = (0.9, 0.1), P = [[0.9, 0.3], [0.3, 0.1]]
    gives c₂ < 0; the reference is numpy.linalg.eigh plus the Rayleigh quotient by hand."""
    sigma = np.array([[1.0, -0.95], [-0.95, 1.0]])
    x = np.ascontiguousarray(math.sqrt(2.0) * np.linalg.cholesky(sigma).T)  # XᵀX/2 = Σ
    rho, pp = np.array([0.9, 0.1]), np.array([[0.9, 0.3], [0.3, 0.1]])
    ds = data_side_from_x(x, rho, pp)
    a, v = np.linalg.eigh(sigma * pp)
    a, v = a[::-1], v[:, ::-1]
    c = np.array([v[:, k] @ (sigma * rho[None, :]) @ v[:, k] for k in range(2)])
    assert c[1] < -0.1
    assert _rel(ds.a, a) < 1e-12 and _rel(ds.c, c) < 1e-12
    assert _rel(ds.r, np.abs(c) / a) < 1e-12
    q = pred_side_from_matrices(
        np.full((1, 1, 1), 0.5), 0.5
    )  # one mode, t = 1: |U| = #{k : r_k > 1}
    summary = cell_summary(ds, q)
    assert summary["n_negative_c"] == 1
    assert summary["unstable_count"] == 2.0  # r = (1.11, 11.45); a signed c would give 1


def test_data_side_rejects_contract_violations():
    """07 §7.1 step 1: float64, 2-D, C-contiguous, finite x; moments of matching shapes."""
    x, rho, pp = _structured_side(seed=2)
    data_side_from_x(x, rho, pp)  # the valid call
    bad_x = [
        x.astype(np.float32),
        np.asfortranarray(x),
        np.where(np.arange(x.size).reshape(x.shape) == 7, np.nan, x),
        x[None],
    ]
    for bad in bad_x:
        with pytest.raises(ValueError):
            data_side_from_x(bad, rho, pp)
    with pytest.raises(ValueError):
        data_side_from_x(x, rho[:-1], pp)
    with pytest.raises(ValueError):
        data_side_from_x(x, rho, pp[:-1])


def test_lam_centred_shift_invariant():
    """07 §7.1: centring removes a constant shift. The pinned recipe (centre X, then XᵀX/n) keeps
    1e-9; the shortcut Σ − x̄x̄ᵀ does not (07 measured 7.7e-7), so the test can tell them apart."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2000, 32))
    shifted = np.ascontiguousarray(x + 1e4)
    moments = _bernoulli(32, 0.5)
    base = data_side_from_x(x, *moments).lam_centred
    assert _rel(data_side_from_x(shifted, *moments).lam_centred, base) < 1e-9
    mean = shifted.mean(axis=0)
    shortcut = scipy.linalg.eigh(second_moment(shifted) - np.outer(mean, mean), eigvals_only=True)
    assert _rel(shortcut[::-1], base) > 1e-9
    np.testing.assert_allclose(  # centred_covariance is the divisor-n covariance
        centred_covariance(x), np.cov(x, rowvar=False, ddof=0), rtol=0, atol=1e-13
    )


def test_gamma_data_is_svd():
    """07 §7.1: gamma_data equals scipy.linalg.svdvals(ΣX1) to 1e-10 relative on non-zero values."""
    for never in ((), (1,)):
        x, rho, pp = _structured_side(seed=6, never=never)
        ds = data_side_from_x(x, rho, pp)
        sx1 = masked_moments(second_moment(x), rho, pp)[1]
        ref = scipy.linalg.svdvals(sx1)
        nz = ref > 1e-6 * ref[0]
        assert nz.sum() == x.shape[1] - 3 * len(never)
        assert _rel(ds.gamma_data[nz], ref[nz]) < 1e-10
        assert np.all(ds.gamma_data >= 0.0)


def test_zero_variance_coordinate_excluded():
    """07 D7: a never-seen one-hot slot (an all-zero coordinate) and a never-context token
    (ρ = 0) are zero rows of Σ11, so their modes are excluded and reported, never counted.
    The remaining factors equal those of the reduced problem without those coordinates."""
    rng = np.random.default_rng(8)
    x = rng.standard_normal((400, 8)) + 0.2
    x[:, 3] = 0.0  # never-seen one-hot slot
    masks = _block_masks(rng, 1024, 8, never=(6,))  # token (= coordinate) 6 never context
    rho, pp = keep_moments(masks)
    ds = data_side_from_x(np.ascontiguousarray(x), rho, pp)
    assert ds.n_excluded == 2
    keep = [0, 1, 2, 4, 5, 7]
    red_rho, red_p = keep_moments(masks[:, keep])
    red = data_side_from_x(np.ascontiguousarray(x[:, keep]), red_rho, red_p)
    assert red.n_excluded == 0
    assert _rel(ds.a, red.a) < 1e-12
    assert _rel(ds.r, red.r) < 1e-10
    assert np.all(np.isfinite(ds.r)) and np.all(np.isfinite(ds.c))
    s = cell_summary(ds, pred_side_from_matrices(_random_pred(1), 0.5))
    assert s["n_valid_data"] == 6 and s["n_excluded_data"] == 2
    for key, v in s.items():
        if isinstance(v, float):
            assert math.isfinite(v), key


def test_exclusion_threshold_relative():
    """07 D7 on both sides: excluded iff value <= 1e-12 × the largest, a *relative* rule. Diagonal
    inputs come back exact from LAPACK, so the boundary value 1e-12·max is itself testable."""
    for scale in (1.0, 2.0**-30, 2.0**30):  # exact power-of-two scalings: scale invariance
        diag = scale * np.array([1.0, 2e-12, 1e-12, 5e-13])
        ps = pred_side_from_matrices(np.diag(diag)[None], 0.5)
        assert np.array_equal(ps.s[0], diag)
        assert int(ps.n_excluded[0]) == 2  # 1e-12·max sits exactly on the boundary: excluded
        assert np.array_equal(np.isnan(ps.t[0]), [False, False, True, True])
        # Data side: X = 2·I over 4 samples gives Σ = I exactly, and the (test-only) moments
        # ρ = diag, P = diag(diag) then make Σ11 = Σ ⊙ P = diag(diag) exactly.
        x = np.ascontiguousarray(2.0 * np.eye(4))
        ds = data_side_from_x(x, diag.copy(), np.diag(diag))
        assert np.array_equal(ds.a_all, diag)
        assert ds.n_excluded == 2 and ds.a.size == 2


# --------------------------------------------------------------------------- the oracle


def _oracle_x() -> np.ndarray:
    return np.ascontiguousarray(np.asarray(_golden()["fixture"]["tokens_pm1"], dtype=np.float64))


def _oracle_wp(fixture: str) -> np.ndarray:
    f = _golden()["fixture"][fixture]
    w_embed = np.asarray(f["w_embed_numerators"], dtype=np.float64) / f["denominator_embed"]
    w_proj = np.asarray(f["w_proj_numerators"], dtype=np.float64) / f["denominator_proj"]
    return (w_proj @ w_embed)[None]  # W_p = W_proj · W_embed, one draw (07 §6.2)


def _oracle_sides(fixture: str) -> tuple[DataSide, PredSide]:
    fx = _golden()["fixture"]
    p_ctx = fx["p_ctx"]
    ds = data_side_from_x(_oracle_x(), *_bernoulli(fx["n_dim"], p_ctx))
    return ds, pred_side_from_matrices(_oracle_wp(fixture), fx["p_tgt"])


def test_upstream_oracle():
    """07 §6.2: identity embedding + the golden's weights; upstream (float32-exact fixture) and
    our float64 estimator must agree to 1e-6 relative on every quantity §6.2 lists."""
    g = _golden()
    assert g["provenance"]["upstream_commit"] == "3176215b2d16"
    assert g["fixture"]["p_tgt"] == 0.5 and g["fixture"]["n_samples"] == 512
    for fixture in ("F1", "F2"):
        up = g[f"{fixture}_upstream"]
        ds, ps = _oracle_sides(fixture)
        # data side: a and the drive spectrum
        assert ds.n_excluded == 0
        assert _rel(ds.a, up["eig_Sigma_11"]) < 1e-6
        abs_c = np.abs(ds.c)
        assert _rel(np.sort(abs_c)[::-1], up["eig_Sigma_X1"]) < 1e-6
        assert _rel(abs_c, up["eig_Sigma_X1"]) < 1e-6  # shared basis, same order (V4 vanishes)
        # predictor side: s² on valid modes, p_tgt·s, and the 8 exact zeros
        eig_p = np.asarray(up["eig_WpTWp"])
        assert np.max(np.abs(eig_p[8:])) <= 1e-12 * eig_p.max()
        assert int(ps.n_excluded[0]) == 8
        assert np.all(np.isnan(ps.t[0, 8:])) and not np.any(np.isnan(ps.t[0, :8]))
        s = ps.s[0, :8]
        assert _rel(s * s, eig_p[:8]) < 1e-6
        assert _rel(ps.p_tgt * s, up["eig_WpT_M2"][:8]) < 1e-6
        assert np.allclose(ps.t[0, :8], 0.5 / s, rtol=0, atol=0)
    # F2: t ≡ 1, so sorting and pairing give the same multiset of μ (V1 vanishes)
    up = g["F2_upstream"]
    ds, ps = _oracle_sides("F2")
    tv = ps.t[0, :8]
    ours = np.sort((ds.r[:, None] * tv[None, :]).ravel())
    theirs = np.sort([v for v in up["mu_values"] if v is not None])
    assert ours.size == theirs.size == up["n_total"] == 128
    assert _rel(ours, theirs) < 1e-6
    assert unstable_count(ds.r, ps.t[0]) == up["n_learning"] == 56
    summary = cell_summary(ds, ps)
    assert summary["unstable_count"] == 56.0 and summary["n_modes"] == 128.0


def test_upstream_oracle_f1_self_regression():
    """NON-ORACLE self-regression (07 §6.2): our paired count on F1 is 18 of 128, where upstream's
    sorted count is 0. The gap is deviation V1, documented, not a bug."""
    ds, ps = _oracle_sides("F1")
    assert unstable_count(ds.r, ps.t[0]) == 18
    assert _golden()["documentary_not_asserted"]["F1"]["paired_unstable_count"] == 18


def test_upstream_sorted_count_matches_oracle():
    """07 D1's report-only sorted recipe mirrors mu_utils.py:179-222. On the fixture V2-V6
    vanish, so applied to our factors it must reproduce upstream's own μ list (in σ-sorted
    order), n_learning and n_total: F1 0 / 128 (μ_max 0.9155) and F2 56 / 128."""
    from jepa_mu.mu.aggregate import _upstream_sorted_mu

    for fixture in ("F1", "F2"):
        up = _golden()[f"{fixture}_upstream"]
        ds, ps = _oracle_sides(fixture)
        mu = _upstream_sorted_mu(ds.a_all, ds.gamma_data, ps.s[0], ps.p_tgt)
        theirs = np.asarray([v for v in up["mu_values"] if v is not None])
        assert mu.size == theirs.size == up["n_total"]
        assert _rel(mu, theirs) < 1e-6
        out = upstream_sorted_count(ds, ps)
        assert out == {
            "upstream_sorted_count": float(up["n_learning"]),
            "upstream_sorted_total": float(up["n_total"]),
            "upstream_sorted_frac": up["n_learning"] / up["n_total"],
        }


def _side(a_all: list[float], gamma: list[float]) -> DataSide:
    """A hand-built DataSide carrying only what the sorted recipe reads (a_all, gamma_data)."""
    z = np.zeros(len(a_all))
    one = np.ones(1)
    return DataSide(z, z, one, one, one, np.array(a_all), np.array(gamma), 0, 0.0)


def test_upstream_sorted_count_strict_and_absolute_floor():
    """D1 steps 4-6 on dyadic factors, where every product and quotient is exact. a = (2, 1, 0),
    γ = (4, 2, 0), s = (1, 0.5), p_tgt = 0.5: σ_sorted = (2, 1, 0.5, 0.25, 0, 0) and
    γ_sorted = (2, 1, 1, 0.5, 0, 0), so the valid quotients are (1, 1, 2, 2): strict > counts 2 of
    4. Scaling a by 1e-12 leaves only σ = 2e-12 above upstream's *absolute* 1e-12 floor."""
    ps = pred_side_from_matrices(np.diag([1.0, 0.5])[None], 0.5)
    out = upstream_sorted_count(_side([2.0, 1.0, 0.0], [4.0, 2.0, 0.0]), ps)
    want = {"upstream_sorted_count": 2.0, "upstream_sorted_total": 4.0, "upstream_sorted_frac": 0.5}
    assert out == want
    tiny = upstream_sorted_count(_side([2e-12, 1e-12, 0.0], [4.0, 2.0, 0.0]), ps)
    assert tiny["upstream_sorted_total"] == 1.0


# --------------------------------------------------------------------------- the exact counter


def test_unstable_count_bruteforce():
    rng = np.random.default_rng(10)
    for _ in range(200):
        r = rng.lognormal(0.0, 1.0, size=int(rng.integers(0, 51)))
        t = rng.lognormal(0.0, 1.0, size=int(rng.integers(0, 51)))
        t[rng.random(t.size) < 0.2] = np.nan  # excluded predictor modes are dropped
        tv = t[~np.isnan(t)]
        assert unstable_count(r, t) == int((r[:, None] * tv[None, :] > 1.0).sum())
    # strict >: a product exactly equal to the threshold is not unstable
    r, t = np.array([2.0, 0.5]), np.array([0.5, 2.0, 4.0])
    assert unstable_count(r, t) == 3  # products 1, 4, 8 / 0.25, 1, 2
    assert unstable_count(np.array([0.0, 1.0]), np.array([np.nan, 1.0, 3.0])) == 1
    assert unstable_count(np.array([1.0]), np.array([np.nan])) == 0


def test_unstable_count_exact():
    """07 §7: equality with the materialized brute force, integer for integer, at the three
    thresholds, on (i) log-normal r, t and (ii) adversarial t holding thresh/r_k and its two
    float neighbours for every k. The naive t > thresh/r count must fail on (ii) somewhere,
    or the adversarial set would not be testing anything."""
    from jepa_mu.mu.aggregate import _n_above

    rng = np.random.default_rng(123)
    naive_wrong = 0
    for thresh in (1.0, 1.0 - 1e-6, 1.0 + 1e-6):
        for _ in range(20):
            r = rng.lognormal(0.0, 1.0, size=200)
            t = rng.lognormal(0.0, 1.0, size=300)
            assert unstable_count(r, t, thresh) == int((r[:, None] * t[None, :] > thresh).sum())
        r = rng.lognormal(0.0, 1.0, size=64)
        base = thresh / r
        t = np.concatenate([base, np.nextafter(base, 0.0), np.nextafter(base, np.inf), base])
        brute_rows = (r[:, None] * t[None, :] > thresh).sum(axis=1)
        assert unstable_count(r, t, thresh) == int(brute_rows.sum())
        t_sorted = np.sort(t)
        assert np.array_equal(_n_above(r, t_sorted, thresh), brute_rows)
        naive = t.size - np.searchsorted(t_sorted, thresh / r, side="right")
        naive_wrong += int(np.count_nonzero(naive != brute_rows))
    assert naive_wrong > 0


def test_unstable_count_large_fast():
    """CIFAR scale: N = 3,072 data modes against L = 256 predictor modes, well under 0.1 s."""
    rng = np.random.default_rng(11)
    r = rng.lognormal(0.0, 1.0, size=3072)
    t = rng.lognormal(0.0, 1.0, size=256)
    expected = int((r[:, None] * t[None, :] > 1.0).sum())
    assert unstable_count(r, t) == expected  # warm-up and correctness
    best = math.inf
    for _ in range(3):
        start = time.perf_counter()
        unstable_count(r, t)
        best = min(best, time.perf_counter() - start)
    assert best < 0.1, best


def test_unstable_count_rejects_bad_factors():
    t = np.array([1.0, 2.0])
    for bad_r in (np.array([np.nan]), np.array([-1.0]), np.array([np.inf]), np.array([[1.0]])):
        with pytest.raises(ValueError):
            unstable_count(bad_r, t)
    for bad_t in (np.array([-1.0]), np.array([np.inf]), np.array([1.0], dtype=np.float32)):
        with pytest.raises(ValueError):
            unstable_count(np.array([1.0]), bad_t)


# --------------------------------------------------------------------------- predictor side


def test_init_draws_pinned_stream():
    """07 D6 literally: per draw, W_in = 0.02·N(0,1) (d_pred × d_fam) before W_out (d_fam × d_pred),
    from the one generator passed in."""
    for name in ("b1", "b2", "b3"):
        rec = _recipe(name)
        ref = np.random.default_rng(0)
        draws = list(init_draws(rec, 3, np.random.default_rng(0)))
        assert len(draws) == 3
        for w_in, w_out in draws:
            assert w_in.shape == (rec.pred_dim, rec.d_fam)
            assert w_out.shape == (rec.d_fam, rec.pred_dim)
            assert np.array_equal(w_in, 0.02 * ref.standard_normal((rec.pred_dim, rec.d_fam)))
            assert np.array_equal(w_out, 0.02 * ref.standard_normal((rec.d_fam, rec.pred_dim)))
    with pytest.raises(TypeError):
        next(init_draws(_recipe("b1"), 1, np.random.RandomState(0)))


def test_predictor_side_appendix_a_numbers():
    """The 64 D6 draws reproduce the constants 07 quotes (Appendix A.1, A.1b, A.4; D11), which
    its prototype printed with numpy.linalg; scipy gesdd agrees to rounding."""
    worst_t_min = {"b1": 3.0087, "b2": 3.5835, "b3": 1.8550}  # A.4, p_tgt = 0.5
    t_b = {"b1": 8.88, "b2": 27.1, "b3": 13.4}  # D11
    rho_med = {"b1": 0.365, "b2": 0.417, "b3": 0.409}  # A.1b
    ov_med = {"b1": 0.0479, "b2": 0.0605, "b3": 0.0425}  # A.1b
    n_excl = {"b1": 96, "b2": 0, "b3": 0}  # A.1
    for name in ("b1", "b2", "b3"):
        ps = _d6(name)
        assert ps.s.shape == (64, _recipe(name).d_fam) and ps.p_tgt == 0.5
        assert np.all(ps.n_excluded == n_excl[name])
        assert round(0.5 / ps.s[:, 0].max(), 4) == worst_t_min[name]
        assert float(f"{pred_factor_scalar(ps):.3g}") == t_b[name]
        assert float(f"{np.median(ps.spectral_radius_over_smax):.3g}") == rho_med[name]
        assert float(f"{np.nanmedian(ps.overlap):.3g}") == ov_med[name]
    ps = _d6("b1")
    s_min = ps.s[:, 95]  # B1's smallest valid singular value per draw
    assert (round(s_min.min(), 6), round(s_min.max(), 6)) == (0.012348, 0.015627)
    assert round((ps.s[:, 0] / s_min).min(), 3) == 10.131


def test_rank_deficient_excluded():
    """07 D7: B1's W_p = W_out·W_in has rank 96 < 192, so exactly 96 modes are excluded per draw,
    with NaN t; no count is ever inf or NaN."""
    ps = _d6("b1")
    assert ps.n_excluded.dtype == np.int64 and np.all(ps.n_excluded == 96)
    assert np.all(np.isnan(ps.t[:, 96:])) and np.all(np.isfinite(ps.t[:, :96]))
    assert np.all(np.isnan(ps.overlap[:, 96:])) and np.all(np.isfinite(ps.overlap[:, :96]))
    assert np.all(ps.s[:, 96:] <= 1e-12 * ps.s[:, :1])
    assert np.all(ps.s[:, 95] > 1e-2 * ps.s[:, 0])  # a wide gap: no borderline mode
    x, rho, pp = _structured_side(seed=12)
    s = cell_summary(data_side_from_x(x, rho, pp), ps)
    assert s["n_excluded_pred"] == [96] * 64
    assert all(type(c) is int for c in s["counts_per_draw"])
    assert max(s["counts_per_draw"]) <= x.shape[1] * 96
    assert s["n_modes"] == x.shape[1] * 96.0
    for key, v in s.items():
        if isinstance(v, float):
            assert math.isfinite(v), key
    assert 0.0 <= s["frac_unstable"] <= 1.0
    assert all(v is None for row in s["t_modes_per_draw"] for v in row[96:])


def test_gain_scales_each_factor_once():
    """07 D6 init gain: W_p = (g·W_out)·(g·W_in), each factor scaled once in float64, then
    multiplied; gain = 1.0 is bit-identical to the D6 path, and s(g) = g²·s(1) to rounding."""
    rec = _recipe("b1")
    base = predictor_side(rec, 0.45, 4, np.random.default_rng(0))
    one = predictor_side(rec, 0.45, 4, np.random.default_rng(0), gain=1.0)
    assert np.array_equal(base.s, one.s)
    assert np.array_equal(base.t, one.t, equal_nan=True)
    g = 2.5
    gained = predictor_side(rec, 0.45, 4, np.random.default_rng(0), gain=g)
    w_p = np.stack(
        [(g * w_out) @ (g * w_in) for w_in, w_out in init_draws(rec, 4, np.random.default_rng(0))]
    )
    ref = pred_side_from_matrices(w_p, 0.45)
    assert np.array_equal(gained.s, ref.s)
    assert np.array_equal(gained.t, ref.t, equal_nan=True)
    assert _rel(gained.s[:, :96], g * g * base.s[:, :96]) < 1e-12
    assert np.all(gained.n_excluded == 96)
    for bad in (0.0, -1.0, math.inf, math.nan, True):
        with pytest.raises(ValueError):
            predictor_side(rec, 0.45, 1, np.random.default_rng(0), gain=bad)


def test_predictor_side_calls_pred_side_from_matrices(monkeypatch):
    """07 D5: predictor_side *must* go through pred_side_from_matrices, so the oracle test (which
    feeds the golden's W_p to it) exercises the P0 code path."""
    calls = []
    real = pside_mod.pred_side_from_matrices

    def spy(w_p, p_tgt):
        calls.append((w_p.shape, p_tgt))
        return real(w_p, p_tgt)

    monkeypatch.setattr(pside_mod, "pred_side_from_matrices", spy)
    pside_mod.predictor_side(_recipe("b2"), 0.5, 2, np.random.default_rng(0))
    assert calls == [((2, 128, 128), 0.5)]


def test_pred_side_readouts_closed_form():
    """R5 report-only readouts on matrices with known answers. A scaled rotation s·R(θ) (A.4's own
    example) is normal: spectral radius = s_max, and |⟨u_ℓ, y_ℓ⟩| = |cos θ| for any SVD basis.
    A nilpotent matrix has spectral radius 0."""

    def rot(theta: float) -> np.ndarray:
        return np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])

    w = np.zeros((4, 4))
    w[:2, :2] = 0.3 * rot(0.4)
    w[2:, 2:] = 0.1 * rot(1.1)
    nil = np.zeros((4, 4))
    nil[0, 1] = 2.0
    ps = pred_side_from_matrices(np.stack([w, nil]), 0.4)
    np.testing.assert_allclose(ps.s[0], [0.3, 0.3, 0.1, 0.1], rtol=1e-14)
    np.testing.assert_allclose(
        ps.overlap[0], np.abs(np.cos([0.4, 0.4, 1.1, 1.1])), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(ps.t[0], 0.4 / ps.s[0], rtol=0, atol=0)
    assert abs(ps.spectral_radius_over_smax[0] - 1.0) < 1e-12
    assert ps.spectral_radius_over_smax[1] == 0.0
    assert int(ps.n_excluded[1]) == 3 and ps.s[1, 0] == 2.0
    with pytest.raises(ValueError):
        pred_side_from_matrices(w[None].astype(np.float32), 0.4)
    with pytest.raises(ValueError):
        pred_side_from_matrices(w, 0.4)  # 2-D, not a stack
    with pytest.raises(ValueError):
        pred_side_from_matrices(w[None], 0.0)


def _assert_init_moments(w: np.ndarray, std: float, z: float = 3.5) -> None:
    """Sample mean 0 and sample std ``std`` within z standard errors of n = w.size entries.

    For n i.i.d. N(0, σ²) entries, SE(mean) = σ/√n and SE(std)/σ ≈ 1/√(2n). The KS test above
    only notices a std mismatch of ≳ 8 % at n ≈ 18k; this check, at z = 3.5, notices 1.0-1.9 %
    (b3's 65,536 entries to b2's 16,384), and a correct draw fails it with probability ≈ 5e-4
    per check. The truncation at ±2 = ±100σ (D6) changes neither moment measurably."""
    n = w.size
    assert abs(float(np.mean(w))) < z * std / math.sqrt(n)
    assert abs(float(np.std(w, ddof=1)) / std - 1.0) < z / math.sqrt(2 * n)


def test_init_parity_with_torch():
    """07 D6: the torch predictor's two linear maps are drawn from the same distribution as the
    μ core's numpy draws (two-sample KS, p > 0.001), both have the spec's moments (mean 0, std
    0.02, ``_assert_init_moments``), and the torch linear path feeds the μ core."""
    import torch

    from jepa_mu.models.predictors import build_predictor, predictor_linear_path

    for name in ("b1", "b2", "b3"):
        rec = _recipe(name)
        w_in, w_out = next(init_draws(rec, 1, np.random.default_rng(0)))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            pred = build_predictor(rec, 16)
        t_in = pred.in_proj.weight.detach().double().numpy()
        t_out = pred.out_proj.weight.detach().double().numpy()
        assert t_in.shape == w_in.shape and t_out.shape == w_out.shape
        assert scipy.stats.ks_2samp(w_in.ravel(), t_in.ravel()).pvalue > 0.001
        assert scipy.stats.ks_2samp(w_out.ravel(), t_out.ravel()).pvalue > 0.001
        for w in (t_in, t_out, w_in, w_out):  # moments against the spec, not just each other
            _assert_init_moments(w, float(rec.init["pred_proj"]["std"]))
        ps = pred_side_from_matrices(predictor_linear_path(pred)[None], 0.5)
        assert int(ps.n_excluded[0]) == rec.d_fam - min(rec.d_fam, rec.pred_dim)


# --------------------------------------------------------------------------- aggregation


def _small_cell(seed: int = 20, p_tgt: float = 0.43):
    x, rho, pp = _structured_side(seed=seed)
    return data_side_from_x(x, rho, pp), pred_side_from_matrices(_random_pred(seed), p_tgt)


def test_cell_summary_matches_bruteforce():
    """07 D8 field by field against the materialized product per draw, including the threshold
    audit, r̃_tight (Eq. 52), the I.8 readout (s_eq = s / s_max) and the Rayleigh readout."""
    ds, ps = _small_cell()
    s = cell_summary(ds, ps)
    n_dim, d_fam = ds.a_all.size, ps.s.shape[1]
    ref = {th: [_brute_stats(ds.r, row, th, d_fam, n_dim) for row in ps.t]
           for th in (1.0, 1.0 - 1e-6, 1.0 + 1e-6)}  # fmt: skip
    main = ref[1.0]
    counts = [d["count"] for d in main]
    assert s["counts_per_draw"] == counts
    assert 0 < min(counts) and max(counts) < ds.r.size * 7  # μ = 1 sits inside the spectrum
    assert s["unstable_count"] == float(np.mean(counts))
    assert s["unstable_count_sd"] == float(np.std(np.asarray(counts, dtype=float), ddof=0))
    assert (s["unstable_count_min"], s["unstable_count_max"]) == (min(counts), max(counts))
    assert type(s["unstable_count_min"]) is int
    assert s["unstable_count_eps_lo"] == float(np.mean([d["count"] for d in ref[1.0 - 1e-6]]))
    assert s["unstable_count_eps_hi"] == float(np.mean([d["count"] for d in ref[1.0 + 1e-6]]))
    fracs = [d["frac"] for d in main]
    assert s["frac_unstable"] == float(np.mean(fracs))
    assert s["frac_unstable_sd"] == float(np.std(fracs, ddof=0))
    mus = [d["mu_max"] for d in main]
    assert (s["mu_max"], s["mu_max_min"], s["mu_max_max"]) == (
        float(np.mean(mus)), min(mus), max(mus)
    )  # fmt: skip
    rt = [d["r_tight"] for d in main]
    assert (s["r_tight_tilde"], s["r_tight_tilde_min"], s["r_tight_tilde_max"]) == (
        float(np.mean(rt)), min(rt), max(rt)
    )  # fmt: skip
    assert s["n_excluded_pred"] == [0, 0, 0, 3, 3, 3]
    pairs = [ds.r.size * (7 - k) for k in s["n_excluded_pred"]]
    assert s["n_modes"] == float(np.mean(pairs))
    assert s["n_excluded"] == float(np.mean([n_dim * d_fam - p for p in pairs]))
    # I.8 readout: s rescaled per draw to s_max = 1
    valid = ~np.isnan(ps.t)
    t_eq = np.where(valid, ps.p_tgt / np.where(valid, ps.s / ps.s[:, :1], 1.0), np.nan)
    eq = [_brute_stats(ds.r, row, 1.0, d_fam, n_dim) for row in t_eq]
    assert s["unstable_count_eq"] == float(np.mean([d["count"] for d in eq]))
    assert s["frac_unstable_eq"] == float(np.mean([d["frac"] for d in eq]))
    assert s["mu_max_eq"] == float(np.mean([d["mu_max"] for d in eq]))
    # Rayleigh readout t^R = t·|<u, y>| (D5 R5)
    ray = [_brute_stats(ds.r, row, 1.0, d_fam, n_dim) for row in ps.t * ps.overlap]
    assert s["frac_unstable_rayleigh"] == float(np.mean([d["frac"] for d in ray]))
    assert s["frac_unstable_rayleigh"] < s["frac_unstable"]
    # factors and diagnostics
    assert s["r_modes"] == ds.r.tolist() and s["p_tgt"] == ps.p_tgt
    assert s["lam_centred"] == ds.lam_centred.tolist()
    assert s["n_valid_data"] == ds.r.size and s["n_excluded_data"] == ds.n_excluded
    assert s["n_negative_c"] == int(np.count_nonzero(ds.c < 0))
    assert s["decoupling_residual"] == ds.decoupling_residual
    assert s["spectral_radius_over_smax"] == ps.spectral_radius_over_smax.tolist()
    assert s["overlap_median"] == float(np.nanmedian(ps.overlap))
    for row, t_row in zip(s["t_modes_per_draw"], ps.t, strict=True):
        assert row == [None if math.isnan(v) else v for v in t_row.tolist()]
    canonical_json(s)  # JSON-ready: no NaN, no numpy arrays


def _r_side(r: list[float]) -> DataSide:
    """A hand-built DataSide with the given r (a = 1, c = r), for aggregation-only tests."""
    rv, ones = np.array(r), np.ones(len(r))
    return DataSide(ones, ones, ones, rv.copy(), rv, ones, ones, 0, 0.0)


def test_r_tight_projections_bind():
    """07 Eq. 52: r̃_tight = min(|π_ℓU|, |π_kU|, d_fam, N), each projection binding in one draw.
    Dyadic factors, so every product is exact: r = (8, 1/2, 1/4, 1/8), N = 4, d_fam = 3.
    Draw 0, s = (4, 2, 1): t = (1/8, 1/4, 1/2); only r = 8 passes, with 2 and 4 (8·1/8 = 1 exactly
    is not > 1): |π_ℓU| = 2, |π_kU| = 1, so π_k binds and r̃ = 1.
    Draw 1, s = (4, 4 − 2⁻²⁰, 1/16): t = (1/8, ≈(1 + 2⁻²²)/8, 8); t = 8 passes for r = 8, 1/2, 1/4
    and fl(8·t₂) is in (1, 1 + 1e-6]: |π_ℓU| = 2, |π_kU| = 3, so π_ℓ binds and r̃ = 2. The
    exact-1 product pins π_ℓ's strictness from below, the 1 + 2.4e-7 one from above."""
    ds = _r_side([8.0, 0.5, 0.25, 0.125])
    w_p = np.stack([np.diag([4.0, 2.0, 1.0]), np.diag([4.0, 4.0 - 2.0**-20, 1.0 / 16])])
    ps = pred_side_from_matrices(w_p, 0.5)
    assert np.array_equal(ps.s, np.array([[4.0, 2.0, 1.0], [4.0, 4.0 - 2.0**-20, 1.0 / 16]]))
    assert 8.0 * ps.t[0, 0] == 1.0 and 1.0 < 8.0 * ps.t[1, 1] <= 1.0 + 1e-6
    s = cell_summary(ds, ps)
    ref = [_brute_stats(ds.r, row, 1.0, 3, 4) for row in ps.t]
    assert [d["r_tight"] for d in ref] == [1, 2]
    assert s["counts_per_draw"] == [d["count"] for d in ref] == [2, 4]
    assert (s["r_tight_tilde"], s["r_tight_tilde_min"], s["r_tight_tilde_max"]) == (1.5, 1, 2)


def test_cell_summary_eq_readout_is_gain_invariant():
    """07 D9: the I.8 readout does not depend on the init scale (s_eq is s / s_max), while the
    primary count falls with g (Eq. 9)."""
    rec = _recipe("b1")
    x, rho, pp = _structured_side(seed=21)
    ds = data_side_from_x(x, rho, pp)
    low = cell_summary(ds, predictor_side(rec, 0.43, 8, np.random.default_rng(0)))
    high = cell_summary(ds, predictor_side(rec, 0.43, 8, np.random.default_rng(0), gain=4.0))
    assert high["unstable_count"] < low["unstable_count"]
    for key in ("unstable_count_eq", "frac_unstable_eq"):
        assert high[key] == low[key]
    assert abs(high["mu_max_eq"] / low["mu_max_eq"] - 1.0) < 1e-12


def test_factorization_recomposition():
    """06 §7.1 / 07 D1, D10: log μ_kℓ = log r_k + log t_ℓ, and the side-ablated counts recompose
    the full count when the other factor is constant: |U| = C4·L when every t_ℓ = t̄, and
    |U| = Σ_draws C5_i·n_valid when every r_k = r̄."""
    ds, ps = _small_cell(seed=22)
    tv = ps.t[0][~np.isnan(ps.t[0])]
    mu = ds.r[:, None] * tv[None, :]
    np.testing.assert_allclose(np.log(mu), np.log(ds.r)[:, None] + np.log(tv)[None, :],
                               rtol=0, atol=1e-13)  # fmt: skip
    # constant predictor factor: W_p = 0.31·Q (orthogonal Q), the only grid cell
    q = _hadamard(8) / math.sqrt(8)
    flat_p = pred_side_from_matrices(np.stack([0.31 * q, 0.31 * q]), 0.45)
    abl = side_ablations({"flat__b1": (ds, flat_p)}, ["flat__b1"])["flat__b1"]
    assert abs(abl["t_bar"] / (0.45 / 0.31) - 1.0) < 1e-14
    assert np.min(np.abs(ds.r * abl["t_bar"] - 1.0)) > 1e-9
    full = cell_summary(ds, flat_p)
    assert full["unstable_count"] == abl["data_side_only"] * 8
    # constant data factor: Σ = σ²·I and Bernoulli masks give r_k ≡ 1/(p + (1 − p)) = 1 ... use
    # p = 0.4 and Σ = I: a_k = p² + p(1 − p) = p, c_k = p, so every r_k = 1 = r̄.
    x = np.ascontiguousarray(math.sqrt(6.0) * np.eye(6))
    const_d = data_side_from_x(x, *_bernoulli(6, 0.4))
    np.testing.assert_allclose(const_d.r, 1.0, rtol=0, atol=1e-14)
    abl = side_ablations({"iso__b1": (const_d, ps)}, ["iso__b1"])["iso__b1"]
    full = cell_summary(const_d, ps)
    assert math.isclose(full["unstable_count"], abl["pred_side_only"] * 6, rel_tol=1e-15)


def test_side_ablations():
    """07 D10, D11 against independent references: t̄ and r̄ are pooled geometric means over the
    grid cells only (scipy.stats.gmean); C4 = #{k : r_k·t̄ > 1}; C5 = mean over draws of
    #{ℓ : r̄·t_ℓ > 1}; T_b = gmean(0.5 / s) of the backbone's D6 draws, the same in every cell of
    that backbone, including a non-grid cell with another gain or p_tgt."""
    ds_a = data_side_from_x(*_structured_side(seed=30))
    ds_b = data_side_from_x(*_structured_side(seed=31, widths=(2, 2, 3)))
    wp1 = _random_pred(32, scale=1.0)
    wp2 = _random_pred(33, d=5, ranks=(5, 3, 5, 3, 5, 3), scale=1.0)
    cells = {
        "a__b1": (ds_a, pred_side_from_matrices(wp1, 0.42)),  # p_tgt != 0.5: T_b uses 0.5
        "b__b1": (ds_b, pred_side_from_matrices(wp1, 0.5)),
        "a__b2": (ds_a, pred_side_from_matrices(wp2, 0.42)),
        "b__b2": (ds_b, pred_side_from_matrices(wp2, 0.5)),
        "anchor__b1": (ds_b, pred_side_from_matrices(9.0 * wp1, 0.3)),  # not a grid cell
    }
    grid = ["a__b1", "b__b1", "a__b2", "b__b2"]
    out = side_ablations(cells, grid)
    assert set(out) == set(cells)
    all_t = np.concatenate([ps.t[~np.isnan(ps.t)] for c in grid for ps in [cells[c][1]]])
    all_r = np.concatenate([cells[c][0].r for c in grid])
    t_bar, r_bar = scipy.stats.gmean(all_t), scipy.stats.gmean(all_r)
    t_b = {b: scipy.stats.gmean(0.5 / cells[f"a__{b}"][1].s[~np.isnan(cells[f"a__{b}"][1].t)])
           for b in ("b1", "b2")}  # fmt: skip
    for cid, (ds, ps) in cells.items():
        o = out[cid]
        assert set(o) == {
            "data_side_only",
            "pred_side_only",
            "pred_factor_scalar",
            "t_bar",
            "r_bar",
        }
        assert abs(o["t_bar"] / t_bar - 1) < 1e-13 and abs(o["r_bar"] / r_bar - 1) < 1e-13
        assert o["data_side_only"] == int(np.count_nonzero(ds.r * t_bar > 1.0))
        assert type(o["data_side_only"]) is int
        per_draw = [int(np.count_nonzero(r_bar * row[~np.isnan(row)] > 1.0)) for row in ps.t]
        assert o["pred_side_only"] == float(np.mean(per_draw))
        b = cid.rsplit("__", 1)[1]
        assert abs(o["pred_factor_scalar"] / t_b[b] - 1) < 1e-13
    assert 0 < out["a__b1"]["data_side_only"] < ds_a.r.size  # neither degenerate
    # the anchor is out of both means: changing it changes no grid constant
    cells["anchor__b1"] = (ds_a, pred_side_from_matrices(3.0 * wp1, 0.9))
    again = side_ablations(cells, grid)
    assert again["a__b1"] == out["a__b1"]
    with pytest.raises(ValueError):  # a grid cell's backbone draws must be shared
        side_ablations({**cells, "b__b1": (ds_b, pred_side_from_matrices(2 * wp1, 0.42))}, grid)
    with pytest.raises(ValueError):
        side_ablations(cells, ["a__b1", "missing__b1"])


def test_geo_mean_rejects_non_positive_and_non_finite():
    """The core's stance (aggregate Readings): degenerate inputs raise. A zero r_k (c_k = 0.0) has
    no logarithm; silently returning r̄ = 0 would file every C5 as 0. So r̄, t̄ and T_b raise on
    any value <= 0 or non-finite, and on no values at all."""
    from jepa_mu.mu.aggregate import _geo_mean

    assert math.isclose(_geo_mean(np.array([2.0, 8.0])), 4.0, rel_tol=1e-15)
    for bad in ([1.0, 0.0], [1.0, -2.0], [1.0, np.inf], [1.0, np.nan], []):
        with pytest.raises(ValueError, match="geometric mean"):
            _geo_mean(np.array(bad, dtype=np.float64))
    ps = pred_side_from_matrices(np.diag([2.0, 1.0])[None], 0.5)
    grid = ["z__b1", "ok__b1"]
    cells = {"z__b1": (_r_side([2.0, 0.0]), ps), "ok__b1": (_r_side([2.0, 0.5]), ps)}
    with pytest.raises(ValueError, match="geometric mean"):
        side_ablations(cells, grid)
    assert side_ablations({"ok__b1": cells["ok__b1"]}, ["ok__b1"])["ok__b1"]["r_bar"] == 1.0


def _summ(frac: float, count: float, mu: float = 2.0, frac_eq: float = 0.1) -> dict:
    return {
        "frac_unstable": frac,
        "unstable_count": count,
        "mu_max": mu,
        "frac_unstable_eq": frac_eq,
    }


def test_degeneracy_report_fields():
    """07 D9's field table exactly, on hand-built summaries: saturated = frac >= 0.99 and zero =
    count == 0.0 on unrounded floats; the trigger fires iff all 24 cells are one or the other."""
    cells = [f"d{i:02d}__b{1 + i % 3}" for i in range(24)]
    summaries = {c: _summ(0.5 + 0.01 * i, 100.0 + i, 3.0 + i, 0.2 + 0.001 * i)
                 for i, c in enumerate(cells)}  # fmt: skip
    summaries[cells[0]] = _summ(0.99, 5.0)  # exactly the threshold: saturated (>=)
    summaries[cells[1]] = _summ(0.989999999999996, 6.0)  # prints 0.99, is not saturated
    summaries[cells[2]] = _summ(0.0, 0.0, 0.5)
    summaries["anchor__b1"] = _summ(1.0, 1.0)  # not a grid cell: ignored
    rep = degeneracy_report(summaries, list(reversed(cells)))
    assert set(rep) == {
        "n_cells", "saturation_statistic", "saturation_threshold", "cells", "n_saturated",
        "n_zero", "saturated_cells", "zero_cells", "all_saturated", "all_zero", "trigger_fires",
        "n_distinct", "frac_unstable_range", "frac_unstable_eq_range",
    }  # fmt: skip
    assert rep["n_cells"] == 24 and rep["saturation_statistic"] == "frac_unstable"
    assert rep["saturation_threshold"] == 0.99
    assert [c["cell_id"] for c in rep["cells"]] == sorted(cells)
    first = rep["cells"][0]
    assert first == {"cell_id": cells[0], "frac_unstable": 0.99, "unstable_count": 5.0,
                     "saturated": True, "zero": False}  # fmt: skip
    assert rep["cells"][1]["saturated"] is False
    assert rep["saturated_cells"] == [cells[0]] and rep["n_saturated"] == 1
    assert rep["zero_cells"] == [cells[2]] and rep["n_zero"] == 1
    assert rep["all_saturated"] is False and rep["all_zero"] is False
    assert rep["trigger_fires"] is False
    assert rep["n_distinct"] == {"unstable_count": 24, "frac_unstable": 23, "mu_max": 23}
    assert rep["frac_unstable_range"] == [0.0, 0.99]
    assert rep["frac_unstable_eq_range"] == [0.1, 0.2 + 0.001 * 23]
    canonical_json(rep)
    sat = {c: _summ(0.995, 10.0) for c in cells}
    assert degeneracy_report(sat, cells)["trigger_fires"] is True
    assert degeneracy_report(sat, cells)["all_saturated"] is True
    zero = {c: _summ(0.0, 0.0, 0.5) for c in cells}
    assert degeneracy_report(zero, cells)["all_zero"] is True
    split = {**sat, **{c: _summ(0.0, 0.0) for c in cells[:12]}}  # two-valued, not degenerate
    assert degeneracy_report(split, cells)["trigger_fires"] is False
    mixed = {**zero, cells[7]: _summ(0.001, 0.5, 1.5)}  # some draws zero, mean 0.5: not zero
    assert degeneracy_report(mixed, cells)["n_zero"] == 23
    assert degeneracy_report(mixed, cells)["all_zero"] is False
    almost = {**sat, cells[5]: _summ(0.98, 10.0)}  # 23 of 24 saturated fires nothing
    assert degeneracy_report(almost, cells)["trigger_fires"] is False
    with pytest.raises(ValueError):
        degeneracy_report(sat, cells[:23])
    with pytest.raises(ValueError):
        degeneracy_report(sat, cells[:23] + cells[:1])


def test_h2_theta_star():
    """07 D13 / §7.1: θ*_dom = float(np.median(...)) of the unrounded frac_unstable; odd n gives
    x₍₅₎, the n = 6 audio domain gives (x₃ + x₄)/2; ≥ 5 of 9 cells at exactly 1.0 give θ* = 1.0
    and `>=` predicts those cells positive; anchor-domain rows get null for both fields."""
    ts = {f"t{i}__b1": 0.1 * (i + 1) for i in range(9)}  # 0.1 … 0.9, shuffled below
    audio = {f"s{i}__b2": v for i, v in enumerate([0.41, 0.55, 0.62, 0.70, 1.0, 1.0])}
    tab = {f"q{i}__b3": (1.0 if i < 5 else 0.2 + 0.05 * i) for i in range(9)}
    fracs = {**ts, **audio, **tab, "cifar100__b1": 0.97}
    summaries = {c: {"frac_unstable": f} for c, f in fracs.items()}
    domains = {"ts": list(reversed(ts)), "audio": list(audio), "tab": list(tab)}
    theta = h2_theta_star(summaries, domains)
    assert theta == {"ts": 0.5, "audio": (0.62 + 0.70) / 2, "tab": 1.0}
    assert all(type(v) is float for v in theta.values())
    assert h2_row_fields(fracs["t4__b1"], "ts", theta) == {
        "theta_star_domain": 0.5, "h2_predicted_positive": True,
    }  # fmt: skip
    assert h2_row_fields(fracs["t3__b1"], "ts", theta)["h2_predicted_positive"] is False
    positive = [c for c in tab if h2_row_fields(fracs[c], "tab", theta)["h2_predicted_positive"]]
    assert positive == [f"q{i}__b3" for i in range(5)]  # `>=`: the saturated cells are positive
    assert h2_row_fields(0.97, "anchor", theta) == {
        "theta_star_domain": None, "h2_predicted_positive": None,
    }  # fmt: skip
    with pytest.raises(ValueError):
        h2_row_fields(0.5, "unknown", theta)
    with pytest.raises(ValueError):
        h2_theta_star(summaries, {"ts": []})
    with pytest.raises(ValueError):
        h2_theta_star(summaries, {"ts": ["nope__b1"]})


# --------------------------------------------------------------------------- determinism


def test_in_process_determinism():
    """Two in-process evaluations of the whole Task 11 chain are bit-identical (01 §6.6)."""

    def run() -> tuple[str, list[bytes]]:
        x, rho, pp = _structured_side(seed=40)
        ds = data_side_from_x(x, rho, pp)
        ps = predictor_side(_recipe("b1"), 0.43, 6, np.random.default_rng(0))
        summary = {**cell_summary(ds, ps), **upstream_sorted_count(ds, ps)}
        summary.update(side_ablations({"x__b1": (ds, ps)}, ["x__b1"])["x__b1"])
        arrays = [getattr(ds, f).tobytes() for f in ("lam", "lam_centred", "a", "c", "r",
                                                    "a_all", "gamma_data")]  # fmt: skip
        arrays += [ps.s.tobytes(), ps.t.tobytes(), ps.overlap.tobytes()]
        return canonical_json(summary), arrays

    assert run() == run()
