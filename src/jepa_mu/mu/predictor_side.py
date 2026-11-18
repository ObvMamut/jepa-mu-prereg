"""The predictor side of the μ estimator: the D6 init draws and the predictor factor t [FROZEN].

Provenance (07 D14: written from the paper's equations; nothing is copied from upstream)
-----------------------------------------------------------------------------------------
* Paper: Drive-vs-Decay, arXiv:2610.02344v1. Eq. 7 needs the decay p_ℓ = s_ℓ² (eigenvalues of
  W_pᵀW_p) and the drive |q_ℓ| of W_pᵀM̄₂ with M̄₂ = p_tgt·I; we take |q_ℓ| = p_tgt·s_ℓ, the
  singular-value form of Eq. 31 (R5, below). Eq. 9 (μ ∝ 1/α in the predictor scale) is why the
  init scale is pinned before any real-data μ exists, and why the smoke grid varies a gain.
  App. A.4 and Theorem A.2(v) are the caveats R5 carries.
* Mirrors (does not copy) jose-melo/drive-vs-decay @ 3176215b2d16:
  ``image/src/mu_utils.py::compute_mu_at_init`` lines 173-177 (``W_p = W_proj @ W_embed``,
  biases ignored) and 183-192 (``eig_WpTWp`` and ``eig_WpT_M2 = target_ratio * sqrt(...)``);
  ``image/src/models/vision_transformer.py`` lines 208, 212, 229, 244-248 and
  ``image/src/utils/tensors.py:37`` (both maps ``trunc_normal_(std=0.02, a=-2, b=2)``, absolute
  bounds, bias 0); the gain as a multiplier after init, as ``tabular/experiment_2.py:240-247``
  applies ``pred_init_scale``. Deviations (07 §5.1): V5 (p_tgt is the realized target fraction
  of the cell's own mask draws, not 1 − context_ratio), V6 (relative exclusion), V7 (a 64-draw
  ensemble, not the run's one init), and the gain touches only the two maps μ reads (Flag 22).

What the predictor side is, and why singular values (R5)
--------------------------------------------------------
The linear model's predictor is one matrix W_p ∈ ℝ^{d×d}. Our transformer predictor has exactly
one linear path that survives in that model: ``out_proj`` after ``in_proj``, so
W_p = W_out · W_in (D5). Each predictor mode ℓ decays like s_ℓ² and is driven like p_tgt·s_ℓ,
so its factor is the ratio t_ℓ = p_tgt / s_ℓ: a *small* init (small s) means a large t, i.e. the
predictor favours escape (Eq. 9).

Why singular values and not eigenvalues: a Gaussian W_p is non-normal, so the eigenvalues of
W_pᵀ that literal Eq. 7 asks for are complex, and their moduli are not p_tgt·s_ℓ (our W_p's
spectral radius is only about 0.4·s_max). The singular-value form is what Eq. 31, upstream's
``eig_WpT_M2`` and the paper's own image probe (K.1) use, and with M̄₂ = p_tgt·I it orders drive
and decay identically, so A.4's mis-pairing cannot happen on this side. The cost is stated in 07
D5: Proposition C.4's upper bound and Lemma 3.4's eigenvalue count do not transfer. The
report-only ``overlap`` |⟨u_ℓ, y_ℓ⟩| and ``spectral_radius_over_smax`` make that non-normality
visible, and ``aggregate.cell_summary`` files the Rayleigh alternative t^R = t·overlap.

The recipes
-----------
``init_draws`` (D6): per draw, from the one generator passed in, W_in = std·N(0, 1) of shape
(d_pred, d_fam) and then W_out = std·N(0, 1) of shape (d_fam, d_pred), with std, a, b read from
``recipe.init["pred_proj"]`` (0.02, −2, 2). The truncation bound is checked on every draw
(a < w < b) and raises if it would ever bind: trunc_normal_ would have redrawn that value, so the
two distributions would no longer be the same.

``pred_side_from_matrices`` (07 §7.1):

1. w_p must be float64 of shape (n_draws, d_fam, d_fam).
2. Per draw: s = ``scipy.linalg.svd(W_p, compute_uv=False, lapack_driver="gesdd")``, desc;
   excluded where s_ℓ <= 1e-12·s₁ (D7); t = p_tgt / s, NaN where excluded.
3. Report-only: (U, _, Vh) = ``scipy.linalg.svd(W_p, lapack_driver="gesdd")``;
   overlap_ℓ = |U[:, ℓ] · Vh[ℓ, :]| (y_ℓ = Vh[ℓ, :] is an eigenvector of W_pᵀW_p), NaN where
   step 2 excludes; spectral_radius_over_smax = max|``scipy.linalg.eigvals(W_p)``| / s₁.
   Step 3's singular values are never used.

``predictor_side`` (D5, D6): W_p = (g·W_out) · (g·W_in) per draw, each factor scaled once in
float64 and then multiplied, then ``pred_side_from_matrices``. g = 1.0 multiplies by 1.0, which is
exact, so the default is bit-identical to the D6 path. Going through ``pred_side_from_matrices``
is mandatory: the oracle test feeds the golden's W_p to it, so it exercises the P0 code path.

Readings (07 is silent; each choice is the one most consistent with D1-D15)
---------------------------------------------------------------------------
* p_tgt must be a finite number in (0, 1]: it is a mean target fraction (D5), and t > 0 is what
  makes the exact counter's monotonicity argument hold.
* The generator must be a ``numpy.random.Generator`` on PCG64 (global constraints; no global RNG).
* A W_p whose largest singular value is 0 raises: every mode would be excluded and s₁ would
  divide the spectral radius by zero.
* Returned arrays are read-only: the 64 draws of a backbone are shared by all its cells (D8).

numpy and scipy only, float64 throughout, deterministic given the generator (01 §6.6). The recipe
loader is torch-free, so importing this module never imports torch.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import scipy.linalg

from jepa_mu.models.recipes import Recipe
from jepa_mu.mu.spectrum import EXCLUDE_REL


@dataclass(frozen=True)
class PredSide:
    """One backbone's predictor factor at one p_tgt (07 §7.1). "desc" = descending."""

    s: np.ndarray  # (n_draws, d_fam) all singular values, desc (D5)
    t: np.ndarray  # (n_draws, d_fam) p_tgt / s, NaN where D7 excludes
    n_excluded: np.ndarray  # (n_draws,) int64
    p_tgt: float  # the cell's realized p_tgt (D5)
    overlap: np.ndarray  # (n_draws, d_fam) |<u_l, y_l>|, NaN where excluded. Report-only
    spectral_radius_over_smax: np.ndarray  # (n_draws,) report-only (Appendix A.1b)


def _frozen(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


def _check_positive_real(name: str, v: float) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
        raise ValueError(f"{name} must be a finite number > 0, got {v!r}")
    return float(v)


def _check_p_tgt(p_tgt: float) -> float:
    p = _check_positive_real("p_tgt", p_tgt)
    if p > 1.0:
        raise ValueError(f"p_tgt is a target fraction and must be <= 1, got {p_tgt!r}")
    return p


def init_draws(
    recipe: Recipe, n_draws: int, rng: np.random.Generator
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield n_draws pairs (W_in (d_pred, d_fam), W_out (d_fam, d_pred)), W_in drawn first (D6).

    The caller creates ``rng`` (Task 13: a fresh ``default_rng(0)`` per backbone); this function
    only consumes it, sequentially. Arguments are checked when called, not on first ``next``.
    """
    if not isinstance(rng, np.random.Generator) or not isinstance(
        rng.bit_generator, np.random.PCG64
    ):
        raise TypeError("rng must be a numpy.random.Generator on PCG64")
    if isinstance(n_draws, bool) or not isinstance(n_draws, int) or n_draws < 1:
        raise ValueError(f"n_draws must be a positive int, got {n_draws!r}")
    proj = recipe.init["pred_proj"]
    std, lo, hi = float(proj["std"]), float(proj["a"]), float(proj["b"])
    return _draws(recipe.d_fam, recipe.pred_dim, std, lo, hi, n_draws, rng)


def _draws(d_fam, d_pred, std, lo, hi, n_draws, rng) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    for i in range(n_draws):
        w_in = std * rng.standard_normal((d_pred, d_fam))
        w_out = std * rng.standard_normal((d_fam, d_pred))
        for name, w in (("W_in", w_in), ("W_out", w_out)):
            if not (np.all(w > lo) and np.all(w < hi)):
                raise RuntimeError(
                    f"draw {i}: {name} reaches the truncation bound ({lo}, {hi}); the numpy draw "
                    "would no longer match trunc_normal_ (07 D6)"
                )
        yield w_in, w_out


def pred_side_from_matrices(w_p: np.ndarray, p_tgt: float) -> PredSide:
    """w_p: (n_draws, d_fam, d_fam) float64, one W_p per draw -> PredSide (07 §7.1). Deterministic."""
    if not isinstance(w_p, np.ndarray) or w_p.dtype != np.float64 or w_p.ndim != 3:
        raise ValueError("w_p must be a float64 array of shape (n_draws, d_fam, d_fam)")
    n_draws, d_fam, d2 = w_p.shape
    if n_draws < 1 or d_fam < 1 or d2 != d_fam:
        raise ValueError(f"w_p must be (n_draws >= 1, d_fam, d_fam), got {w_p.shape}")
    p = _check_p_tgt(p_tgt)
    s = np.empty((n_draws, d_fam))
    t = np.full((n_draws, d_fam), np.nan)
    overlap = np.full((n_draws, d_fam), np.nan)
    n_excluded = np.empty(n_draws, dtype=np.int64)
    radius = np.empty(n_draws)
    for i in range(n_draws):
        w = w_p[i]
        # Step 2: the frozen-core singular values, D7 exclusion and t.
        si = scipy.linalg.svd(w, compute_uv=False, lapack_driver="gesdd")
        if not si[0] > 0.0:
            raise ValueError(f"draw {i}: W_p is zero, every predictor mode would be excluded")
        if np.any(si[:-1] < si[1:]):
            raise RuntimeError("svd singular values are not sorted")
        valid = si > EXCLUDE_REL * si[0]
        s[i] = si
        t[i, valid] = p / si[valid]
        n_excluded[i] = d_fam - int(np.count_nonzero(valid))
        # Step 3: report-only non-normality readouts.
        u, _, vh = scipy.linalg.svd(w, lapack_driver="gesdd")
        overlap[i, valid] = np.abs(np.einsum("il,li->l", u, vh))[valid]
        radius[i] = float(np.max(np.abs(scipy.linalg.eigvals(w)))) / si[0]
    return PredSide(
        s=_frozen(s),
        t=_frozen(t),
        n_excluded=_frozen(n_excluded),
        p_tgt=p,
        overlap=_frozen(overlap),
        spectral_radius_over_smax=_frozen(radius),
    )


def predictor_side(
    recipe: Recipe, p_tgt: float, n_draws: int, rng: np.random.Generator, gain: float = 1.0
) -> PredSide:
    """The D6 ensemble at one p_tgt (07 D5-D8): W_p = (gain·W_out)·(gain·W_in) per draw, then
    ``pred_side_from_matrices``. ``gain`` != 1 only on the smoke init-gain grid (D13)."""
    g = _check_positive_real("gain", gain)
    w_p = np.stack([(g * w_out) @ (g * w_in) for w_in, w_out in init_draws(recipe, n_draws, rng)])
    return pred_side_from_matrices(w_p, p_tgt)
