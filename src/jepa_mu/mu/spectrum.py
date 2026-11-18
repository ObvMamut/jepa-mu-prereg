"""The data side of the μ estimator: Σ, the masked moments, and the data factor r [FROZEN, gate 1].

Provenance (07 D14: written from the paper's equations; nothing is copied from upstream)
-----------------------------------------------------------------------------------------
* Paper: Drive-vs-Decay, arXiv:2610.02344v1. Eq. 1-2 define the two data moments
  Σ₁₁ = E[x₁x₁ᵀ] and Σ_X1 = E[x x₁ᵀ] with x₁ = m₁ ⊙ x (uncentred). Eq. 7 pairs each data mode k
  with its decay a_k and drive c_k; Eq. 51 takes |c_k| / a_k; Eq. 10 is the Bernoulli special
  case that ``masked_moments`` reduces to.
* Mirrors (does not copy) ``image/src/mu_utils.py::compute_mu_at_init`` of
  jose-melo/drive-vs-decay @ 3176215b2d16: lines 160-165 (Σ_XX = ZᵀZ / n), 167-169 (the scalar
  Bernoulli Σ₁₁ and Σ_X1) and 179-181 (``eig_Sigma_11`` and the singular values of Σ_X1).
  ``image/`` is CC BY-NC 4.0, which is why this is a re-derivation and not a port. Where this
  file departs from upstream, 07 §5.1 names the deviation: V2 (raw tokens flattened over
  positions instead of embedded tokens pooled over positions), V3 (the exact moments of the real
  mask distribution instead of a scalar Bernoulli p), V4 (Rayleigh quotients on Σ₁₁'s
  eigenvectors instead of independently sorted singular values), V6 (a relative exclusion rule),
  V9 (float64 throughout).
* ``lam_centred`` (the C2 control's only input, 07 D2) is the one centred quantity. Upstream's
  tabular code centres its covariances too (``tabular/src/collapse_metrics.py:325-334``), but
  μ itself does not: Eq. 2's moments are raw second moments.

What the data side is, and why it looks like this
-------------------------------------------------
μ's data factor asks, for every direction v in input space: how much does the masked context
view see of it (the decay a = vᵀΣ₁₁v), and how much of it does the context view share with the
full input (the drive c = vᵀΣ_X1v)? Their ratio r = |c| / a is the data side's vote for "this
mode escapes collapse". Three choices make it computable without any training (07 §3):

1. **Raw tokens, before any learned layer** (D2). x is the tokenizer output flattened into ℝᴺ,
   so the data side is the same for every backbone. That separation is the factorization H3
   tests: data × predictor, never mixed.
2. **Exact mask moments** (D3). If the mask is drawn independently of x, then
   Σ₁₁ = Σ ⊙ P and Σ_X1 = Σ · diag(ρ) hold *exactly*, with ρ = E[m₁] and P = E[m₁m₁ᵀ]. For
   i.i.d. Bernoulli(p) masks this is Eq. 10; for spans and blocks P carries the correlation of
   neighbouring keep bits, which is the structure that defines the cell.
3. **Eigenvector pairing** (D4). The modes are Σ₁₁'s eigenvectors v_k, and each keeps its own
   a_k and its own Rayleigh quotient c_k = v_kᵀΣ_X1v_k. Sorting the two spectra independently
   (as upstream does) can pair a large drive with the wrong decay, which A.4 says miscounts.
   How far Σ_X1 is from diagonal in that basis is measured, not assumed: ``decoupling_residual``.

Modes whose decay is a numerical zero (a_k ≤ 1e-12 · a_max: never-context tokens, never-seen
one-hot slots, rank deficiency) are excluded (D7): μ = 0/0 there is a hole in the instrument,
not an escape. They are reported as ``n_excluded`` and never counted.

The recipe (07 §7.1, ``data_side_from_x``; the step numbers are the spec's)
--------------------------------------------------------------------------
1. Check x: float64, 2-D, C-contiguous, finite; ρ (N,) and P (N, N), float64.
2. Σ = ``second_moment(x)``; ``lam`` = ``scipy.linalg.eigh(Σ, eigvals_only=True)``, reversed.
3. (Σ₁₁, Σ_X1) = ``masked_moments(Σ, ρ, P)``.
4. (a_raw, V) = ``scipy.linalg.eigh((Σ₁₁ + Σ₁₁ᵀ)/2)``; reverse a_raw and V's columns together.
5. n_valid = #{k : a_raw,k > 1e-12 · a_raw,1}; the valid modes are a_raw's first n_valid
   entries (a_raw is descending): ``a`` = a_raw[:n_valid], V_v = V[:, :n_valid].
6. M = V_vᵀ Σ_X1 V_v (evaluated left to right); ``c`` = diag(M); ``r`` = |c| / a;
   ``decoupling_residual`` = ‖M − diag(diag M)‖_F / ‖M‖_F.
7. ``a_all`` = max(a_raw, 0), all N entries (so ``a == a_all[:n_valid]`` exactly).
8. B = Σ_X1ᵀΣ_X1; ``gamma_data`` = √max(0, ``eigh((B + Bᵀ)/2, eigvals_only=True)``), reversed.
9. ``lam_centred`` = ``eigh(centred_covariance(x), eigvals_only=True)``, reversed.

Steps 1-6 are the frozen μ core; 7-9 feed report-only fields (upstream's sorted count, D1) and
C2. Every ``eigh`` call leaves all other arguments at their scipy 1.17.1 defaults (07 §7).

Readings (07 is silent; each choice is the one most consistent with D1-D15)
---------------------------------------------------------------------------
* Σ · diag(ρ) is computed as the column scaling ``sigma * rho[None, :]``: entry (i, j) is
  Σ_ij·ρ_j = E[x_i m_j x_j], the definition, with no matrix product.
* The moments must already be float64 (no silent cast), like x.
* A data side with no valid mode, or with ‖M‖_F = 0, raises: neither has a defined r or δ_dec.
* Returned arrays are read-only. One data side is shared by three backbone cells, so an
  accidental in-place edit in one cell would otherwise corrupt the other two.

numpy and scipy only, float64 throughout, no randomness at all (01 §6.6).
"""

from dataclasses import dataclass

import numpy as np
import scipy.linalg

EXCLUDE_REL = 1e-12  # 07 D7: a mode is excluded iff its value <= EXCLUDE_REL × the largest


@dataclass(frozen=True)
class DataSide:
    """One dataset's data factor (07 §7.1). Every array is float64; "desc" = descending."""

    lam: np.ndarray  # (N,) eigh(Σ), desc. Report-only (D2)
    lam_centred: np.ndarray  # (N,) eigh(C), desc. The only C2 input (D2)
    a: np.ndarray  # (n_valid,) non-excluded eigh(Σ11), desc (D4, D7)
    c: np.ndarray  # (n_valid,) signed v_kᵀ Σ_X1 v_k, in a's order (D4)
    r: np.ndarray  # (n_valid,) |c| / a, in a's order; filed as r_modes (D15)
    a_all: np.ndarray  # (N,) all eigh(Σ11), desc, clamped at 0 (D1 step 1)
    gamma_data: np.ndarray  # (N,) singular values of Σ_X1, desc (D1 step 2)
    n_excluded: int  # N - n_valid (D7)
    decoupling_residual: float  # δ_dec over the non-excluded modes (D4)


def _frozen(a: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(a, dtype=np.float64)
    out.flags.writeable = False
    return out


def _check_samples(x: np.ndarray, where: str) -> int:
    if not isinstance(x, np.ndarray) or x.dtype != np.float64 or x.ndim != 2 or x.shape[0] < 1:
        got = f"{x.dtype} {x.shape}" if isinstance(x, np.ndarray) else type(x).__name__
        raise ValueError(f"{where}: x must be a non-empty (n, N) float64 array, got {got}")
    return x.shape[0]


def _check_square(name: str, m: np.ndarray, n: int) -> None:
    if not isinstance(m, np.ndarray) or m.dtype != np.float64 or m.shape != (n, n):
        got = f"{m.dtype} {m.shape}" if isinstance(m, np.ndarray) else type(m).__name__
        raise ValueError(f"{name} must be a ({n}, {n}) float64 array, got {got}")


def _check_vector(name: str, v: np.ndarray, n: int) -> None:
    if not isinstance(v, np.ndarray) or v.dtype != np.float64 or v.shape != (n,):
        got = f"{v.dtype} {v.shape}" if isinstance(v, np.ndarray) else type(v).__name__
        raise ValueError(f"{name} must be a ({n},) float64 array, got {got}")


def second_moment(x: np.ndarray) -> np.ndarray:
    """(n, N) -> (N, N): S = xᵀx / n, returned as (S + Sᵀ) / 2 (D2). Uncentred, as Eq. 2."""
    n = _check_samples(x, "second_moment")
    s = (x.T @ x) / n
    return (s + s.T) / 2


def centred_covariance(x: np.ndarray) -> np.ndarray:
    """(n, N) -> (N, N): X_c = x - mean(x, axis=0); C = X_cᵀX_c / n; returns (C + Cᵀ) / 2 (D2).

    Centring X first, rather than forming Σ − x̄x̄ᵀ, is the pinned recipe: where the mean
    dominates (raw pixels), the subtraction would cancel most of C's significant digits.
    """
    n = _check_samples(x, "centred_covariance")
    xc = x - x.mean(axis=0)
    c = (xc.T @ xc) / n
    return (c + c.T) / 2


def expand_moments(
    m_mean: np.ndarray, m_outer: np.ndarray, coord_token: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Token-level keep moments -> coordinate level (07 D3): (ρ[tok], P[tok, tok]).

    ``m_mean`` (T,) = ρ = E[m₁] and ``m_outer`` (T, T) = P = E[m₁m₁ᵀ] over tokens (masks.py's
    ``keep_moments``); ``coord_token`` (N,) int64 is the token of each flattened coordinate
    (tokenizers.py's ``coord_token_index``). A token's keep bit is repeated over its coordinates,
    so this is an exact gather: no arithmetic, hence bit-identical to the moments of the
    expanded masks.
    """
    idx = coord_token
    if not isinstance(idx, np.ndarray) or idx.dtype != np.int64 or idx.ndim != 1:
        raise ValueError("coord_token must be a 1-D int64 array")
    if not isinstance(m_mean, np.ndarray) or m_mean.ndim != 1:
        raise ValueError("m_mean must be a 1-D float64 array")
    n_tokens = m_mean.shape[0]
    _check_vector("m_mean", m_mean, n_tokens)
    _check_square("m_outer", m_outer, n_tokens)
    if idx.size and (idx.min() < 0 or idx.max() >= n_tokens):
        raise ValueError(f"coord_token values must lie in [0, {n_tokens})")
    return m_mean[idx], m_outer[np.ix_(idx, idx)]


def masked_moments(
    sigma: np.ndarray, m_mean: np.ndarray, m_outer: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(Σ₁₁, Σ_X1) = (Σ ⊙ P, Σ · diag(ρ)) from coordinate-level ρ and P (07 D3; Eq. 2, Eq. 10).

    Exact, not an approximation, whenever the mask is independent of x:
    E[(m ⊙ x)(m ⊙ x)ᵀ]_ij = E[m_i m_j]·E[x_i x_j] and E[x (m ⊙ x)ᵀ]_ij = E[x_i x_j]·E[m_j].
    The context side is the *second* index, so ρ scales Σ's columns.
    """
    if not isinstance(sigma, np.ndarray) or sigma.ndim != 2:
        raise ValueError("sigma must be an (N, N) float64 array")
    n = sigma.shape[0]
    _check_square("sigma", sigma, n)
    _check_vector("m_mean", m_mean, n)
    _check_square("m_outer", m_outer, n)
    return sigma * m_outer, sigma * m_mean[None, :]


def data_side_from_x(x: np.ndarray, m_mean: np.ndarray, m_outer: np.ndarray) -> DataSide:
    """x: (n, N) float64, C-contiguous, rows in mu_subsample.json order (03 §5.1).

    m_mean (N,) and m_outer (N, N) are the coordinate-level ρ and P of D3, i.e. the output of
    expand_moments. Runs 07 §7.1 steps 1-9 (module docstring).
    """
    # Step 1: the input contract.
    _check_samples(x, "data_side_from_x")
    n_dim = x.shape[1]
    if not x.flags.c_contiguous:
        raise ValueError("data_side_from_x: x must be C-contiguous (07 §7.1 step 1)")
    if not np.all(np.isfinite(x)):
        raise ValueError("data_side_from_x: x must be finite (07 §7.1 step 1)")
    _check_vector("m_mean", m_mean, n_dim)
    _check_square("m_outer", m_outer, n_dim)

    # Step 2: Σ and its spectrum (report-only).
    sigma = second_moment(x)
    lam = scipy.linalg.eigh(sigma, eigvals_only=True)[::-1]

    # Step 3: the masked moments.
    s11, sx1 = masked_moments(sigma, m_mean, m_outer)

    # Step 4: Σ11's eigenpairs, descending.
    a_raw, v = scipy.linalg.eigh((s11 + s11.T) / 2)
    a_raw, v = a_raw[::-1], v[:, ::-1]
    if np.any(a_raw[:-1] < a_raw[1:]):  # LAPACK returns ascending; guard the prefix rule
        raise RuntimeError("eigh eigenvalues are not sorted")

    # Step 5: the D7 exclusion (relative), a prefix of the descending spectrum.
    n_valid = int(np.count_nonzero(a_raw > EXCLUDE_REL * a_raw[0]))
    if n_valid == 0:
        raise ValueError("data_side_from_x: every data mode is excluded (Σ11 is zero)")
    a = a_raw[:n_valid]
    v_v = np.ascontiguousarray(v[:, :n_valid])

    # Step 6: the drive in the decay's own basis, and how far from diagonal that basis leaves it.
    m = v_v.T @ sx1 @ v_v
    c = np.diagonal(m).copy()
    r = np.abs(c) / a
    norm_m = float(np.linalg.norm(m))
    if norm_m == 0.0:
        raise ValueError("data_side_from_x: Σ_X1 vanishes on every valid mode")
    residual = float(np.linalg.norm(m - np.diag(c))) / norm_m

    # Step 7: all N decays, clamped at 0 (input of upstream's sorted count, D1 step 1).
    a_all = np.maximum(a_raw, 0.0)

    # Step 8: the singular values of Σ_X1 via the eigenvalues of Σ_X1ᵀΣ_X1 (D1 step 2).
    b = sx1.T @ sx1
    gamma_data = np.sqrt(np.maximum(0.0, scipy.linalg.eigh((b + b.T) / 2, eigvals_only=True)))
    gamma_data = gamma_data[::-1]

    # Step 9: the centred covariance's spectrum, C2's only input.
    lam_centred = scipy.linalg.eigh(centred_covariance(x), eigvals_only=True)[::-1]

    return DataSide(
        lam=_frozen(lam),
        lam_centred=_frozen(lam_centred),
        a=_frozen(a),
        c=_frozen(c),
        r=_frozen(r),
        a_all=_frozen(a_all),
        gamma_data=_frozen(gamma_data),
        n_excluded=n_dim - n_valid,
        decoupling_residual=residual,
    )
