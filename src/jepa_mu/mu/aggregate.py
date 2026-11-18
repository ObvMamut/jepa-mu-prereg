"""Aggregation of the μ estimator: the exact unstable-mode count and every filed statistic [FROZEN].

Provenance (07 D14: written from the paper's equations; nothing is copied from upstream)
-----------------------------------------------------------------------------------------
* Paper: Drive-vs-Decay, arXiv:2610.02344v1. §3.3 defines U = {(k, ℓ) : μ_kℓ > 1} and Lemma 3.4
  makes |U| the unstable-mode count (under exact decoupling); Eq. 7 factorizes
  μ_kℓ = (c_k/a_k)·(q_ℓ/p_ℓ), and Eq. 51 is its eigenvector-paired absolute-value form, the one
  validated against effective rank (Table 2/7). Eq. 52 defines r̃_tight. App. I.8 (the
  predictor re-equilibrates to λ_max(W_pᵀW_p) ≈ 1) motivates the report-only ``_eq`` readout.
* Mirrors (does not copy) ``image/src/mu_utils.py::compute_mu_at_init`` of
  jose-melo/drive-vs-decay @ 3176215b2d16, lines 187-222: the products, the pairing, the
  validity floor and ``n_learning`` / ``n_total``. We pair modes by eigenvector (D1) where
  upstream sorts the two product lists independently (lines 199-200, deviation V1), we exclude
  per factor with a relative rule where upstream floors the product absolutely (V6), we
  aggregate a 64-draw ensemble (V7), and we file ``unstable_count`` and named secondaries in
  place of upstream's quantiles (V10). ``upstream_sorted_count`` re-implements upstream's sorted
  recipe *on our factors* as a report-only diagnostic of V1's size (D1).

The count, exactly (07 D1, §7)
------------------------------
μ_kℓ = r_k · t_ℓ, and "μ_kℓ > thresh" means the IEEE-754 binary64 product ``r[k] * t[l]``,
rounded to nearest, compared strictly: bit for bit what ``(r[:, None] * t[None, :] > thresh).sum()``
computes. The count is hashed at gate 1, so two correct implementations must not differ by one
pair at a rounding boundary. At CIFAR scale the product matrix would be 3,072 × 256 per draw, so
it is never materialized:

1. drop NaN (excluded) t; sort t ascending;
2. per k, a candidate boundary j = searchsorted(t, thresh / r_k, side="right");
3. move each j left while ``r[k] * t[j-1] > thresh``, then right while
   ``not r[k] * t[j] > thresh``.

This is exact because rounded multiplication is monotone: for r_k ≥ 0, fl(r_k·t) never decreases
as t grows, so the passing ℓ are a suffix of the sorted t, and step 3 places j at its true start.
Step 2 alone is *not* exact (thresh / r_k rounds differently from the product; 07 Appendix A finds
32 adversarial rows where they disagree), which is why step 3 exists and why the test feeds
nextafter neighbours of thresh / r_k. The same monotonicity, in r, gives
|π_ℓU| = #{ℓ : fl(r_max·t_ℓ) > thresh} and ``mu_max`` = fl(r_max·t_max).

What is filed per cell (07 D8 table, D9, D15) and why per draw first
--------------------------------------------------------------------
Every statistic is computed per predictor draw i and only then aggregated, because the mean of
counts is not the count at the mean t. ``cell_summary`` returns, as plain Python values ready for
the canonical JSON writer (NaN -> ``None``):

* primary: ``unstable_count`` (mean of count_i), ``_sd`` (ddof 0), ``_min``, ``_max``,
  ``counts_per_draw``; audit ``unstable_count_eps_lo`` / ``_eps_hi`` (thresh 1 ∓ 1e-6, means);
* pre-listed secondaries: ``frac_unstable`` = mean of count_i / (n_valid_data·L_valid,i) and
  ``frac_unstable_sd``; ``mu_max`` = mean of fl(r_max·t_max,i), ``mu_max_min``, ``mu_max_max``;
* report-only: ``r_tight_tilde`` (min(|π_ℓU_i|, |π_kU_i|, d_fam, N), mean / min / max);
  ``frac_unstable_rayleigh`` (t^R = t·overlap in place of t, D5 R5); the I.8 readout
  ``unstable_count_eq``, ``frac_unstable_eq``, ``mu_max_eq`` with s_eq = s / s[:, :1] and
  t_eq = p_tgt / s_eq (D9);
* factors and diagnostics: ``r_modes``, ``t_modes_per_draw``, ``p_tgt``, ``lam_centred``,
  ``n_valid_data``, ``n_excluded_data``, ``n_excluded_pred``, ``n_negative_c``,
  ``decoupling_residual``, ``spectral_radius_over_smax``, ``overlap_median``;
* ``n_modes`` / ``n_excluded`` for the predictions CSV (see Readings).

The cell fields that need more than one cell's (DataSide, PredSide) come from the other
functions here: ``upstream_sorted_count`` (anchor row only), ``side_ablations`` (C4, C5, T_b and
the grid constants), ``h2_theta_star`` + ``h2_row_fields`` (H2's θ* and prediction) and
``degeneracy_report`` (the pipeline trigger). ``pred_init_gain`` and ``frac_unstable_replicate``
are the caller's (Task 13): the gain is its configuration, and the replicate is this function's
``frac_unstable`` on the replicate mask stream's data side.

Readings (07 is silent; each choice is the one most consistent with D1-D15)
---------------------------------------------------------------------------
* Means are ``np.mean`` and SDs ``np.std(ddof=0)`` of the float64 per-draw values, in draw order;
  medians are ``np.median`` / ``np.nanmedian``. Geometric means are exp(np.mean(log v)) over the
  concatenation of the grid cells' values in sorted ``cell_id`` order, each cell's values in
  row-major (draw, mode) order. A factor <= 0 or non-finite (e.g. r_k = 0 from c_k = 0.0) raises:
  it has no logarithm, and a silent r̄ = 0 would file every C5 as 0.
* ``n_modes`` (CSV column, defined nowhere in 07) is the mean over draws of the number of
  non-excluded pairs, n_valid_data·L_valid,i, i.e. ``frac_unstable``'s denominator; ``n_excluded``
  is the mean over draws of the excluded pairs, N·d_fam − n_valid_data·L_valid,i. Both count
  (k, ℓ) pairs, the unit of the "unstable-mode count", and they sum to N·d_fam.
* ``side_ablations(cells, grid_cells)`` takes the grid explicitly (the plan's one-argument form
  could not tell grid cells from the anchor). T_b (D11, "the 64 D6 draws") is a per-backbone
  constant read from the backbone's grid cells, whose s must be bit-identical (D8: the s-draws
  are shared); the backbone is the ``{dataset}__{backbone}`` cell id's suffix (05). A non-grid
  cell (the anchor, an alternate, an init-gain row) gets its backbone's grid T_b.
* ``degeneracy_report`` asserts ``n_expected`` = 24 cells by default; Task 13's ``--fixture`` run
  may pass its own count, as it skips the 9 / 6 / 9 assertion for θ*.
* ``h2_row_fields`` is the per-row half of 07 §7.1's H2 recipe as a pure function: a row whose
  domain has a θ* gets it and ``frac >= θ*``; an ``anchor`` row gets ``None`` twice; any other
  domain raises rather than silently filing ``null``.
* Degenerate inputs raise instead of filing NaN: a cell with no valid data mode or a draw with no
  valid predictor mode, an empty or unknown θ* domain, a sorted count with no valid product, a
  geometric mean (t̄, r̄, T_b) over a value <= 0 or non-finite.

numpy only, float64 throughout, no randomness (01 §6.6).
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from jepa_mu.mu.predictor_side import PredSide
from jepa_mu.mu.spectrum import EXCLUDE_REL, DataSide

THRESH = 1.0  # D1: U = {(k, l) : fl(r_k * t_l) > 1}, strict
EPS = 1e-6  # D1 threshold audit
THRESH_LO = 1.0 - EPS
THRESH_HI = 1.0 + EPS
SORTED_FLOOR = 1e-12  # upstream's absolute validity floor on the sorted products (D1 step 5)
H3B_P_TGT = 0.5  # D11: T_b = geometric mean of 0.5 / s_l
SATURATION_STATISTIC = "frac_unstable"  # D9
SATURATION_THRESHOLD = 0.99  # D9: saturated iff frac_unstable >= 0.99 (unrounded)
N_GRID_CELLS = 24  # D9: the primary cells


# --------------------------------------------------------------------------- the exact counter


def _check_r(r: np.ndarray) -> np.ndarray:
    if not isinstance(r, np.ndarray) or r.dtype != np.float64 or r.ndim != 1:
        raise ValueError("r must be a 1-D float64 array")
    if not np.all(np.isfinite(r)) or np.any(r < 0.0):
        raise ValueError("r must be finite and >= 0 (the counter's monotonicity needs r >= 0)")
    return r


def _valid_t(t: np.ndarray) -> np.ndarray:
    """Drop NaN (D7-excluded) entries; the rest must be finite and >= 0."""
    if not isinstance(t, np.ndarray) or t.dtype != np.float64 or t.ndim != 1:
        raise ValueError("t must be a 1-D float64 array")
    tv = t[~np.isnan(t)]
    if not np.all(np.isfinite(tv)) or np.any(tv < 0.0):
        raise ValueError("t must be finite and >= 0 outside its NaN (excluded) entries")
    return tv


def _n_above(r: np.ndarray, t_sorted: np.ndarray, thresh: float) -> np.ndarray:
    """Per k: #{l : fl(r_k * t_sorted[l]) > thresh}, for ascending t_sorted (module docstring)."""
    size = t_sorted.size
    with np.errstate(divide="ignore", over="ignore"):  # r_k = 0 or tiny: thresh / r_k -> inf
        j = np.searchsorted(t_sorted, thresh / r, side="right")
    while True:  # left while the product just below j already passes
        move = j > 0
        move[move] = r[move] * t_sorted[j[move] - 1] > thresh
        if not move.any():
            break
        j[move] -= 1
    while True:  # right while the product at j does not pass
        move = j < size
        move[move] = ~(r[move] * t_sorted[j[move]] > thresh)
        if not move.any():
            break
        j[move] += 1
    return size - j


def unstable_count(r: np.ndarray, t: np.ndarray, thresh: float = THRESH) -> int:
    """#{(k, l) : fl(r_k · t_l) > thresh}, exactly, without materializing r ⊗ t (07 D1, §7).

    ``r`` (K,) and ``t`` (L,) are 1-D float64; NaN entries of ``t`` (excluded modes) are dropped
    first. The result equals ``int((r[:, None] * t[None, :] > thresh).sum())`` integer for integer.
    """
    if isinstance(thresh, bool) or not isinstance(thresh, (int, float)):
        raise TypeError(f"thresh must be a number, got {thresh!r}")
    if not math.isfinite(thresh) or thresh <= 0:
        raise ValueError(f"thresh must be finite and > 0, got {thresh!r}")
    r = _check_r(r)
    t_sorted = np.sort(_valid_t(t))
    return int(_n_above(r, t_sorted, float(thresh)).sum())


# --------------------------------------------------------------------------- one cell


def _mean(v) -> float:
    return float(np.mean(np.asarray(v, dtype=np.float64)))


def _sd(v) -> float:
    return float(np.std(np.asarray(v, dtype=np.float64), ddof=0))


def _pred_valid(ps: PredSide) -> np.ndarray:
    """(n_draws, d_fam) D7 mask recomputed from s (07 D9: "as usual"), checked against t's NaNs."""
    valid = ps.s > EXCLUDE_REL * ps.s[:, :1]
    if not np.array_equal(valid, ~np.isnan(ps.t)):
        raise ValueError("PredSide.t's NaN pattern is not the D7 exclusion of PredSide.s")
    if not np.all(valid.any(axis=1)):
        raise ValueError("a predictor draw has no valid mode")
    return valid


def _draw_counts(
    r: np.ndarray, t_valid: np.ndarray, thresholds: Sequence[float]
) -> tuple[list[np.ndarray], np.ndarray]:
    """One draw's valid t: the per-k counts at each threshold, and t sorted ascending."""
    t_sorted = np.sort(t_valid)
    per_k = [_n_above(r, t_sorted, th) for th in thresholds]
    return per_k, t_sorted


def cell_summary(ds: DataSide, ps: PredSide) -> dict[str, Any]:
    """Every per-cell statistic derivable from one (DataSide, PredSide) pair (07 D8, D9, D15).

    The values are plain Python ints, floats, lists and ``None`` (an excluded t), unrounded, so
    the caller can compare them (D9, D13) before ``canonical_json`` rounds them to ``%.12g``.
    """
    r = _check_r(ds.r)
    if r.size == 0:
        raise ValueError("the data side has no valid mode")
    n_valid = int(r.size)
    n_dim = int(ds.a_all.size)
    d_fam = int(ps.s.shape[1])
    r_max = r.max()
    r_max_arr = np.array([r_max])
    valid = _pred_valid(ps)
    s_eq = ps.s / ps.s[:, :1]  # I.8 readout: each draw rescaled to s_max = 1
    t_ray = ps.t * ps.overlap  # D5 R5 Rayleigh alternative, NaN where excluded

    counts, lo, hi, fracs, mus, r_tight, pairs = [], [], [], [], [], [], []
    counts_eq, fracs_eq, mus_eq, fracs_ray = [], [], [], []
    for i in range(ps.s.shape[0]):
        t_i = ps.t[i, valid[i]]
        n_pairs = n_valid * int(t_i.size)
        (main, k_lo, k_hi), t_sorted = _draw_counts(r, t_i, (THRESH, THRESH_LO, THRESH_HI))
        count = int(main.sum())
        pi_k = int(np.count_nonzero(main))
        pi_l = int(_n_above(r_max_arr, t_sorted, THRESH)[0])
        counts.append(count)
        lo.append(int(k_lo.sum()))
        hi.append(int(k_hi.sum()))
        fracs.append(count / n_pairs)
        mus.append(float(r_max * t_sorted[-1]))
        r_tight.append(min(pi_l, pi_k, d_fam, n_dim))
        pairs.append(n_pairs)

        t_eq = ps.p_tgt / s_eq[i, valid[i]]
        (eq,), t_eq_sorted = _draw_counts(r, t_eq, (THRESH,))
        counts_eq.append(int(eq.sum()))
        fracs_eq.append(int(eq.sum()) / n_pairs)
        mus_eq.append(float(r_max * t_eq_sorted[-1]))

        (ray,), _ = _draw_counts(r, t_ray[i, valid[i]], (THRESH,))
        fracs_ray.append(int(ray.sum()) / n_pairs)

    return {
        # primary and audit (D1, D8)
        "unstable_count": _mean(counts),
        "unstable_count_sd": _sd(counts),
        "unstable_count_min": min(counts),
        "unstable_count_max": max(counts),
        "counts_per_draw": counts,
        "unstable_count_eps_lo": _mean(lo),
        "unstable_count_eps_hi": _mean(hi),
        # pre-listed secondaries
        "frac_unstable": _mean(fracs),
        "frac_unstable_sd": _sd(fracs),
        "mu_max": _mean(mus),
        "mu_max_min": min(mus),
        "mu_max_max": max(mus),
        # report-only
        "r_tight_tilde": _mean(r_tight),
        "r_tight_tilde_min": min(r_tight),
        "r_tight_tilde_max": max(r_tight),
        "frac_unstable_rayleigh": _mean(fracs_ray),
        "unstable_count_eq": _mean(counts_eq),
        "frac_unstable_eq": _mean(fracs_eq),
        "mu_max_eq": _mean(mus_eq),
        # factors (D15)
        "r_modes": r.tolist(),
        "t_modes_per_draw": [[None if math.isnan(v) else v for v in row] for row in ps.t.tolist()],
        "p_tgt": float(ps.p_tgt),
        "lam_centred": ds.lam_centred.tolist(),
        # diagnostics
        "n_valid_data": n_valid,
        "n_excluded_data": int(ds.n_excluded),
        "n_excluded_pred": [int(k) for k in ps.n_excluded],
        "n_negative_c": int(np.count_nonzero(ds.c < 0.0)),
        "decoupling_residual": float(ds.decoupling_residual),
        "n_modes": _mean(pairs),
        "n_excluded": _mean([n_dim * d_fam - p for p in pairs]),
        # predictor non-normality (report-only)
        "spectral_radius_over_smax": ps.spectral_radius_over_smax.tolist(),
        "overlap_median": float(np.nanmedian(ps.overlap)),
    }


# --------------------------------------------------------------------------- upstream's sorted count


def _upstream_sorted_mu(
    a_all: np.ndarray, gamma_data: np.ndarray, s: np.ndarray, p_tgt: float
) -> np.ndarray:
    """D1's sorted recipe for one draw, steps 3-6: the valid quotients γ_sorted,j / σ_sorted,j."""
    p = s * s  # step 3: all d_fam modes, no D7 exclusion
    q = p_tgt * s
    sigma_sorted = np.sort(np.outer(a_all, p).ravel())[::-1]  # step 4, independently
    gamma_sorted = np.sort(np.outer(gamma_data, q).ravel())[::-1]
    n_valid = int(np.count_nonzero(sigma_sorted > SORTED_FLOOR))  # step 5: a prefix
    return gamma_sorted[:n_valid] / sigma_sorted[:n_valid]  # step 6: the quotient, not D1's product


def upstream_sorted_count(ds: DataSide, ps: PredSide) -> dict[str, float]:
    """D1's sorted recipe. Called on the three anchor-row cells only.

    Mirrors ``mu_utils.py:179-222`` step by step on *our* factors (``ds.a_all``, ``ds.gamma_data``,
    ``ps.s``, ``ps.p_tgt``), so beside the paired count it isolates deviation V1's size. It is not
    expected to tie to upstream's own 1,507 / 147,072, which also carries V2, V3, V5 and V7.
    """
    counts, totals, fracs = [], [], []
    for s in ps.s:
        mu = _upstream_sorted_mu(ds.a_all, ds.gamma_data, s, ps.p_tgt)
        if mu.size == 0:
            raise ValueError("upstream_sorted_count: no product above the 1e-12 floor")
        count = int(np.count_nonzero(mu > 1.0))
        counts.append(count)
        totals.append(int(mu.size))
        fracs.append(count / int(mu.size))
    return {
        "upstream_sorted_count": _mean(counts),
        "upstream_sorted_total": _mean(totals),
        "upstream_sorted_frac": _mean(fracs),
    }


# --------------------------------------------------------------------------- H5 controls and H3b


def _geo_mean(values: np.ndarray) -> float:
    """exp(mean(log v)) over a non-empty array of finite values > 0, else ValueError."""
    if values.size == 0:
        raise ValueError("geometric mean of no values")
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError(
            "geometric mean needs finite values > 0 (a zero r_k, i.e. c_k = 0.0, has no log)"
        )
    return float(np.exp(np.mean(np.log(values))))


def pred_factor_scalar(ps: PredSide) -> float:
    """H3b's T_b (07 D11): the geometric mean of 0.5 / s_l over the valid modes of every draw."""
    return _geo_mean(H3B_P_TGT / ps.s[_pred_valid(ps)])


def _backbone(cell_id: str) -> str:
    if "__" not in cell_id:
        raise ValueError(f"cell id {cell_id!r} is not of the form {{dataset}}__{{backbone}}")
    return cell_id.rsplit("__", 1)[1]


def _grid_ids(present: Mapping[str, Any], grid_cells: Sequence[str]) -> list[str]:
    grid = list(grid_cells)
    if not grid or len(set(grid)) != len(grid):
        raise ValueError("grid_cells must be a non-empty list of distinct cell ids")
    missing = sorted(set(grid) - set(present))
    if missing:
        raise ValueError(f"grid cells without a value: {missing}")
    return sorted(grid)


def side_ablations(
    cells: Mapping[str, tuple[DataSide, PredSide]], grid_cells: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """H5 controls C4 / C5 (07 D10) and H3b's T_b (D11) for every cell in ``cells``.

    The grid constants come from ``grid_cells`` only (the anchor and every other non-grid row are
    out of both means): t̄ = the geometric mean of every valid t_l, all draws, all grid cells, each
    with its own p_tgt; r̄ = the geometric mean of every valid r_k of the grid cells. Per cell:
    ``data_side_only`` = #{k : fl(r_k·t̄) > 1}, ``pred_side_only`` = the mean over draws of
    #{l : fl(r̄·t_l) > 1}, ``pred_factor_scalar`` = T_b of the cell's backbone, plus ``t_bar`` and
    ``r_bar``. Counts use the exact counter.
    """
    grid = _grid_ids(cells, grid_cells)
    t_bar = _geo_mean(np.concatenate([cells[c][1].t[_pred_valid(cells[c][1])] for c in grid]))
    r_bar = _geo_mean(np.concatenate([_check_r(cells[c][0].r) for c in grid]))
    t_b: dict[str, float] = {}
    first: dict[str, np.ndarray] = {}
    for c in grid:
        b, s = _backbone(c), cells[c][1].s
        if b not in first:
            first[b] = s
            t_b[b] = pred_factor_scalar(cells[c][1])
        elif not np.array_equal(first[b], s):
            raise ValueError(f"grid cells of backbone {b!r} do not share their D6 draws (D8)")
    t_bar_arr, r_bar_arr = np.array([t_bar]), np.array([r_bar])
    out: dict[str, dict[str, Any]] = {}
    for cid in sorted(cells):
        ds, ps = cells[cid]
        b = _backbone(cid)
        if b not in t_b:
            raise ValueError(f"cell {cid!r}: backbone {b!r} has no grid cell to take T_b from")
        out[cid] = {
            "data_side_only": unstable_count(ds.r, t_bar_arr),
            "pred_side_only": _mean([unstable_count(r_bar_arr, row) for row in ps.t]),
            "pred_factor_scalar": t_b[b],
            "t_bar": t_bar,
            "r_bar": r_bar,
        }
    return out


# --------------------------------------------------------------------------- H2's θ*


def h2_theta_star(
    summaries: Mapping[str, Mapping[str, Any]],
    domain_cells: Mapping[str, Sequence[str]],
) -> dict[str, float]:
    """{domain: float(np.median(frac_unstable over domain_cells[domain]))} (D13).

    The values are the unrounded float64 means ``cell_summary`` returns. Computed after every
    summary exists and frozen at gate 1; never recomputed (07 D13).
    """
    theta: dict[str, float] = {}
    for domain, cells in domain_cells.items():
        cells = list(cells)
        if not cells:
            raise ValueError(f"h2_theta_star: domain {domain!r} has no cell")
        if len(set(cells)) != len(cells):
            raise ValueError(f"h2_theta_star: domain {domain!r} lists a cell twice")
        unknown = [c for c in cells if c not in summaries]
        if unknown:
            raise ValueError(
                f"h2_theta_star: domain {domain!r} names cells without a summary: {unknown}"
            )
        fracs = [summaries[c]["frac_unstable"] for c in cells]
        theta[domain] = float(np.median(np.asarray(fracs, dtype=np.float64)))
    return theta


def h2_row_fields(
    frac_unstable: float, domain: str, theta_star: Mapping[str, float]
) -> dict[str, float | bool | None]:
    """A row's ``theta_star_domain`` and ``h2_predicted_positive`` (07 D13, §7.1).

    A row whose domain has a θ* gets it and ``frac_unstable >= θ*`` (unrounded; `>=` so that a
    median of 1.0 from saturated cells still predicts those cells positive). An ``anchor`` row
    (the anchor and both smoke grids) gets ``None`` for both, which is JSON ``null``.
    """
    if domain in theta_star:
        theta = float(theta_star[domain])
        return {"theta_star_domain": theta, "h2_predicted_positive": bool(frac_unstable >= theta)}
    if domain == "anchor":
        return {"theta_star_domain": None, "h2_predicted_positive": None}
    raise ValueError(f"h2_row_fields: domain {domain!r} has no θ* and is not 'anchor'")


# --------------------------------------------------------------------------- the pipeline trigger


def degeneracy_report(
    summaries: Mapping[str, Mapping[str, Any]],
    grid_cells: Sequence[str],
    n_expected: int = N_GRID_CELLS,
) -> dict[str, Any]:
    """``degeneracy_report.json``'s content: exactly 07 D9's field table, over the primary cells.

    A cell is saturated iff ``frac_unstable >= 0.99`` and zero iff ``unstable_count == 0.0``, both
    on the unrounded float64 means. ``trigger_fires`` iff every cell is saturated or every cell is
    zero; nothing else fires it. ``n_distinct`` and the two ranges are report-only.
    """
    grid = _grid_ids(summaries, grid_cells)
    if len(grid) != n_expected:
        raise ValueError(f"degeneracy_report: {len(grid)} grid cells, expected {n_expected}")
    rows = []
    for c in grid:
        frac = float(summaries[c]["frac_unstable"])
        count = float(summaries[c]["unstable_count"])
        rows.append({
            "cell_id": c,
            "frac_unstable": frac,
            "unstable_count": count,
            "saturated": frac >= SATURATION_THRESHOLD,
            "zero": count == 0.0,
        })  # fmt: skip
    saturated = [row["cell_id"] for row in rows if row["saturated"]]
    zero = [row["cell_id"] for row in rows if row["zero"]]
    all_saturated, all_zero = len(saturated) == len(grid), len(zero) == len(grid)

    def distinct(key: str) -> int:
        return len({f"{float(summaries[c][key]):.12g}" for c in grid})

    def value_range(key: str) -> list[float]:
        values = [float(summaries[c][key]) for c in grid]
        return [min(values), max(values)]

    return {
        "n_cells": len(grid),
        "saturation_statistic": SATURATION_STATISTIC,
        "saturation_threshold": SATURATION_THRESHOLD,
        "cells": rows,
        "n_saturated": len(saturated),
        "n_zero": len(zero),
        "saturated_cells": saturated,
        "zero_cells": zero,
        "all_saturated": all_saturated,
        "all_zero": all_zero,
        "trigger_fires": all_saturated or all_zero,
        "n_distinct": {k: distinct(k) for k in ("unstable_count", "frac_unstable", "mu_max")},
        "frac_unstable_range": value_range("frac_unstable"),
        "frac_unstable_eq_range": value_range("frac_unstable_eq"),
    }
