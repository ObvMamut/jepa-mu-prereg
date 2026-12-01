"""The secondary hypotheses H3 and H4, and the anchor-OK qualifier (plan Task 14).

Spec: prereg §5 (H3, H4 and the closure-Q5 gloss), §10.5 (the early-rank slope), §10.6 (the
analysis ids and the draw order); 04 §7.4-§7.6; 05 §8.1 (anchor OK); digest B R21, R22, G4
(RD-B4, H3 side), G5-G7 (RD-B5-RD-B7), G10, §6 T12 and T18; RD-B9 (ties at thresholds); the
controller rulings §2. The primitives (the draw order, Spearman, the percentile rule, the
mean-square arithmetic, a resampled cell's Δ*, s* and d* ``stats.cell_parts``, the tie-aware
comparisons) are
``stats``'s; the per-cell d and v-bar are ``benefit``'s. This module only assembles them.

**Ties (RD-B9).** Every decisive comparison of a real statistic with a frozen threshold goes
through ``stats.at_least`` / ``above`` / ``at_most`` / ``below``: |x - θ| <= 1e-9 is a tie, and
the prereg's own inequality settles it (>= and <= include it, > and < exclude it). That covers
H3's falsifier (σ²_BC > σ²_B + σ²_D), its share (>= 0.60), a component sum of 0 ("every
component <= 0"), H3b's strict order, L1/L2's three clauses, the mediation inequality and its
"uninformative" cut, the anchor bound and every MC-band decision. The domain counts (2 of 3)
compare exactly; the zero tests on s_pooled and s* are exact (G10), resting on X10b's exact
zeros for constant arms.

H3: is the benefit grid main-effect shaped, the way μ's factorization says?
------------------------------------------------------------------------------
μ factors into a predictor side (one scalar T_b per backbone) and a data side (per dataset), so
the theory expects the grid of cell effect sizes d_bc to look like "backbone effect + dataset
effect" rather than an interaction pattern. The model is d_bc = m + α_b + β_c + γ_bc + ε_bc, with
the per-cell sampling noise ε as a *known* error stratum, estimated by expected mean squares
(prereg Q5; ``stats.h3_components`` holds the one copy of the arithmetic)::

    σ²_B = (MS_B - MS_BC)/n_D,   σ²_D = (MS_D - MS_BC)/n_B,   σ²_BC = MS_BC - v̄

on the full grid (n_D and n_B are the balanced EMS coefficients; a grid with a cell left out
uses its own, below). A negative component is set to 0 and reported; the shares are over
σ²_B + σ²_D + σ²_BC.

* **(a)** passes when the main effects hold >= 60% of that sum; the grid is *interaction
  dominated* (the falsifier) when σ²_BC > σ²_B + σ²_D, both on the zeroed components; and when all
  three are 0 there is nothing to share out: "not estimable".
* **(b)** per domain, refit on the domain's own grid and compare the descending order of the
  fitted backbone effects α̂_b with that of T_b (b2 > b3 > b1). Match iff identical, each
  strictly above the next; a gap within 1e-9 is a tie (RD-B9), and a tie is a mismatch (it has
  no order).

**v̄ (RD-B5)** is ``benefit``'s ``v_bar = Var*(Δ*) / s_pooled²`` averaged over the cells used: the
sampling noise of a cell's mean on the d scale. The rejected Var*(d*) also absorbs the noise of
the 6-df denominator and is about 8.6 times larger on digest B's T18 grid, enough to flip H3 from
falsified to not estimable. Inside the bootstrap v̄ is **held at its full-data value**: it is the
known error stratum, not something the replicate re-estimates.

**Cells left out of the mean squares, and why.** The mean squares need one finite d per cell.

* An *incomplete* cell (RD-B4) has no d as defined (n_P = 3, n_S = 5 are pinned): it is left out
  of the layout, listed in ``incomplete``, and never resampled, so it draws nothing.
* A *complete* cell whose 8 runs are identical has s_pooled = 0 (controller ruling, Task 14): its
  d is ±inf, or 0.0 at Δ = 0 (G10), and its v_bar is NaN, because there is no d scale. It is
  listed in ``degenerate`` and left out of v̄ and of the mean squares (an infinite d has no
  variance decomposition, and a d of 0 by convention is not a measurement on the d scale). It is
  still a complete grid cell, so it is still resampled in each replicate: RD-B2's draw order is
  over the complete cells, and every other cell keeps its draws.

With a cell left out the backbone x dataset layout is unbalanced, and the balanced formulas
(``stats.ems_decomposition``) no longer apply. RD-B4 (R-T14b) fixes Henderson's method III. The
mean squares come from the least-squares fit of the additive model d = m + α_b + β_c on the N
cells that remain (the "fitting constants")::

    MS_B  = ||ŷ_add - ŷ_dataset||² / (n_B - 1)       (backbones, adjusted for datasets)
    MS_D  = ||ŷ_add - ŷ_backbone||² / (n_D - 1)      (datasets, adjusted for backbones)
    MS_BC = ||d - ŷ_add||² / (N - n_B - n_D + 1)     (the residual: interaction + noise)

where ŷ_dataset (ŷ_backbone) are the cells' dataset (backbone) means. The components then solve
that layout's own expected mean squares, E[MS_B] = σ²_e + k_B σ²_B and E[MS_D] = σ²_e + k_D σ²_D
(σ²_e = σ²_BC + v̄, E[MS_BC] = σ²_e), with::

    k_B = (N - n_D)/(n_B - 1),   k_D = (N - n_B)/(n_D - 1)

passed to ``stats.h3_components`` as its coefficients and reported as ``coef_b``, ``coef_d``.
One cell missing from 3 x 8 gives 7.5 and 20/7. On a balanced grid N = n_B n_D, so k_B = n_D and
k_D = n_B: the mean squares and the components are then exactly the filed balanced ones. With one
cell missing the mean squares equal Yates' classical missing-plot estimates (the tests check
both). Keeping n_D and n_B there would bias σ²_B and σ²_D low (6.25% and 4.8% for one missing
cell of 3 x 8), toward the falsifier.

**The bootstrap (analysis id 4, B = 2,000; RD-B2).** It draws no datasets: inference is
conditional on the grid's datasets. Each replicate resamples every complete cell with
``stats.resample_cell``, in domain order then ``cell_id`` order, recomputes each d*, refits (a) and
the three (b) orders, and records the shares. Two kinds of replicate cannot give a share, and
each is counted and left out of the percentiles, never silently dropped and never a crash:

* ``discarded_replicates``: a cell of the layout had s* = 0, so the replicate has no d scale
  for it: d* is ±inf (Δ* != 0), which ``stats.ems_decomposition`` refuses by design, or G10's
  conventional 0 (Δ* = 0), which is not a measurement on the d scale. This is the full-data rule
  for a degenerate cell applied to the replicate. The screen is made here, before the call:
  s* = 0 exactly when both arms' resampled run means are constant (X10b's exact zeros, so an
  ulp of rounding residue cannot pass for a d scale). s* and d* both come from one
  ``stats.cell_parts`` call per cell (R-X10d);
* ``undefined_share_replicates``: every component was 0, so the shares are 0/0.

No minimum number of surviving replicates is filed, so none is imposed: the counts are reported.
The (b) refits give ``order_match_rate``, the share of kept replicates whose order matches
(report only; the verdict reads the full-data orders).

**The verdict (RD-B6).** Falsified iff σ²_BC > σ²_B + σ²_D, OR (>= 2 domains mismatch AND H1
passed); pass iff (a) passes AND (b) matches in >= 2 of 3 domains; not estimable iff every
component is 0 (and (b) does not falsify); not supported otherwise. Pass and falsified cannot both
hold. A domain whose order cannot be formed (a backbone with no usable cell there) is "undefined"
and counts as neither a match nor a mismatch, as an undefined full-data Spearman meets neither
clause in H1 and H4 (controller ruling, 2026-11-18).

H4: does the realized early training dynamics carry μ's prediction?
------------------------------------------------------------------
Per domain, over the complete cells (RD-B4), with the slope of a cell the mean over its 3 Arm P
seeds of the early-rank slope (centred RankMe, epochs 0-5; pr §10.5):

* **L1** = Spearman(μ, slope): **fails** iff ρ < 0.4 or its CI's lower bound <= 0 (checked first),
  **holds** iff ρ >= 0.7 and it has not failed, otherwise **indeterminate**.
* **L2** = Spearman(slope, d), the mirror of L1.
* **Mediation**: |ρ(slope, d)| >= |ρ(μ, d)| - 0.1. Where |ρ(μ, d)| < 0.1 the right side is negative
  and the inequality holds automatically, so it is **uninformative** there (and counts as holding).
  "μ consistently beats the trajectory" (exploratory, flagged) means the inequality fails in every
  informative domain, with at least 2 informative domains (B R22). Sign agreement of ρ(μ, d) and
  ρ(slope, d) is reported alongside.

A full-data Spearman that is undefined (a constant column) makes that link **undefined**: it meets
neither clause (controller ruling, 2026-11-18).

**The CIs (analysis id 5, B = 10,000; RD-B2, RD-B3).** L1, L2 and the mediation gap
|ρ(slope, d)| - |ρ(μ, d)| share one set of replicates. In each replicate and each domain, in the
order TS, audio, tabular: draw ``pick = integers(0, n_ds, n_ds)`` over the domain's datasets
that have a complete cell, in byte order (RD-B4/I14: a dataset whose cells are all incomplete
leaves the resampling before any draw, as in H1), then for each copy, in pick order, resample
its complete cells b1, b2, b3 with ``stats.resample_cell_draw``. A cell's slope* is the mean of
its seeds' slopes at that draw's ``ip``, the same P runs its d* is recomputed from
(``stats.cell_parts``), so slope and d move together as they would in a new experiment. A
replicate whose correlation is undefined is left out of that statistic's percentile and counted
in ``undefined_replicates`` (04 §7.5's executor reading).

**The verdict (RD-B7).** Pass iff L1 holds in all 3 domains AND the mediation inequality holds or
is uninformative in every domain. Otherwise the localizing outcomes decide, scoping first: L1
fails in a domain -> **scoping null** (the theory does not transport there); L1 holds and L2 fails
in a domain -> **mechanism null** (early collapse is not the bottleneck). Pass does not read L2,
so a domain can carry a mechanism null under a passing H4; ``localizing`` reports the per-domain
outcome in every case, and the scorecard lists every tree row whose condition holds. The tree's
"(anchor OK)" qualifier is :func:`anchor_ok`, combined by the scorecard.

Anchor OK, and the report-only MC band
--------------------------------------
"Anchor OK" (05 §8.1) means each anchor cell's early-rank-slope CI lies above 0 (lower bound > 0,
closure Q2), each from its own stream ``analysis_rng(9, position)``: per replicate
``integers(0, 3, 3)`` resamples the 3 Arm P seeds. B = 10,000, so the lower bound is the minimum
slope whenever P(all 3 draws are it) = 1/27 > 0.025 holds (digest B T12): OK iff all 3 slopes > 0.

RD-B2 also asks for the order-statistic band around each *decisive* bound (L1's and L2's lower
bounds, and each anchor's): ``mc_fragile`` is True when the sorted replicates at
``stats.order_band``'s two ranks give different answers to the bound's own decision ("> 0" by
RD-B9's ``stats.above``: L1 and L2 fail at <= 0, an anchor is OK at > 0), that is
s[lo] <= 0 < s[hi] with a tie at 0 counted as 0, so that another stream could put the bound on
its other side. Equal answers at both ends cannot flip, as in H1 and H2.
It is reported and never decides anything, and it draws nothing.

The cells left out (``incomplete``, ``degenerate``) are listed by cell_id in byte order, as H1 and
H2 list them; the draws run in domain order, then cell_id order.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from jepa_mu.analysis import stats
from jepa_mu.analysis.benefit import CellInput
from jepa_mu.analysis.frozen import (
    AID,
    B_H3,
    B_MAIN,
    DOMAIN_ORDER,
    H3_SHARE,
    H4_FAIL,
    H4_HOLD,
    H4_MED_MARGIN,
    T_B,
)
from jepa_mu.analysis.stats import N_P, CellRuns
from jepa_mu.runner.plan import GRID_ANCHORS

H3Verdict = Literal["pass", "falsified", "not_estimable", "not_supported"]
H4Verdict = Literal["pass", "scoping_null", "mechanism_null", "not_supported"]
Link = Literal["holds", "fails", "indeterminate", "undefined"]
Mediation = Literal["holds", "fails", "uninformative", "undefined"]
Localizing = Literal["scoping_null", "mechanism_null"]
Order = Literal["match", "mismatch", "undefined"]

COMPONENTS = ("sigma2_b", "sigma2_d", "sigma2_bc")
BACKBONES = tuple(sorted(T_B))
# H3b's predictor-side order: the backbones by descending T_b (b2, b3, b1; pr §7).
T_B_ORDER = tuple(sorted(T_B, key=T_B.__getitem__, reverse=True))
# H3b: a match in at least 2 of the 3 domains passes (with the share); a mismatch in at least 2
# domains while H1 holds falsifies (pr:1023-1032). An amendment that changes only one of
# the two uses must split the constant.
H3_MIN_ORDER_DOMAINS = 2
H4_STATS = ("l1", "l2", "mediation_gap")  # the bootstrapped H4 statistics, one CI each
_NAN2 = (math.nan, math.nan)

Key = tuple[str, str]  # (backbone, dataset): one cell of the H3 layout


# --------------------------------------------------------------------------- result types


@dataclass(frozen=True)
class H3Result:
    """H3 (module docstring). Components and shares are of the full data; CIs are percentile 95%
    over the kept replicates of analysis 4, NaN when none is kept."""

    components: Mapping[str, float]  # σ²_B, σ²_D, σ²_BC, negatives set to 0
    raw: Mapping[str, float]  # the same before zeroing (reported, pr Q5)
    zeroed: tuple[str, ...]  # the components that were < 0
    mean_squares: Mapping[str, float]  # ms_b, ms_d, ms_bc of the layout (RD-B4)
    n_b: int
    n_d: int
    coef_b: float  # RD-B4: σ²_B's EMS coefficient, k_B (n_D on a full grid)
    coef_d: float  # RD-B4: σ²_D's EMS coefficient, k_D (n_B on a full grid)
    v_bar: float  # RD-B5, the full-data value, held fixed in every replicate
    share: float  # (σ²_B + σ²_D) / sum; NaN when every component is 0
    share_ci: tuple[float, float]
    shares: Mapping[str, float]  # each component over the sum (pr:1919-1920)
    shares_ci: Mapping[str, tuple[float, float]]
    order_match: Mapping[str, bool]  # (b), per domain; False when undefined
    order_undefined: tuple[str, ...]  # domains with no 3-backbone order: neither clause
    alpha: Mapping[str, Mapping[str, float]]  # per domain, the fitted α̂_b (sum to 0)
    order_match_rate: Mapping[str, float]  # report only: matching share of kept replicates
    incomplete: tuple[str, ...]  # RD-B4: left out of the mean squares, drew nothing; byte order
    degenerate: tuple[str, ...]  # ruling: complete, s_pooled = 0; out of v̄ and the MS; byte order
    discarded_replicates: int  # a layout cell with s* = 0: no d scale in that replicate
    undefined_share_replicates: int  # every component 0 in the replicate (0/0 shares)
    # σ²_BC > σ²_B + σ²_D on ``components`` (RD-B6's first falsifier; RD-B10's tree row 6)
    interaction_dominated: bool
    verdict: H3Verdict


@dataclass(frozen=True)
class H4Result:
    """H4 (module docstring), per domain in ``DOMAIN_ORDER``. CIs are percentile 95% over the
    replicates of analysis 5 in which that statistic is defined, NaN when none is."""

    l1: Mapping[str, Link]
    l1_rho: Mapping[str, float]  # Spearman(μ, slope)
    l1_ci: Mapping[str, tuple[float, float]]
    l2: Mapping[str, Link]
    l2_rho: Mapping[str, float]  # Spearman(slope, d)
    l2_ci: Mapping[str, tuple[float, float]]
    rho_mu_d: Mapping[str, float]  # Spearman(μ, d), the mediation inequality's right side
    mediation: Mapping[str, Mediation]
    mediation_gap: Mapping[str, float]  # |ρ(slope, d)| - |ρ(μ, d)|; report only
    mediation_gap_ci: Mapping[str, tuple[float, float]]
    sign_agree: Mapping[str, bool | None]  # sign ρ(μ, d) == sign ρ(slope, d); None if undefined
    localizing: Mapping[str, Localizing | None]  # RD-B7, per domain
    mu_beats_trajectory: bool  # exploratory flag (B R22)
    mc_fragile: Mapping[str, Mapping[str, bool]]  # RD-B2 band, "l1"/"l2" -> domain; report only
    undefined_replicates: Mapping[str, Mapping[str, int]]  # statistic -> domain -> count
    incomplete: tuple[str, ...]  # RD-B4: not ranked, drew nothing; byte order
    verdict: H4Verdict


@dataclass(frozen=True)
class AnchorResult:
    """Anchor OK: each anchor cell's early-rank-slope CI (analysis 9), and whether all lie > 0."""

    ci: Mapping[str, tuple[float, float]]
    ok: bool
    mc_fragile: Mapping[str, bool]  # RD-B2 band around each lower bound; report only


# --------------------------------------------------------------------------- shared helpers


def _count(b: object) -> int:
    if isinstance(b, bool) or not isinstance(b, (int, np.integer)) or b < 1:
        raise ValueError(f"b must be an int >= 1, got {b!r}")
    return int(b)


def _ci(values: ArrayLike) -> tuple[float, float]:
    """The percentile 95% CI (``stats.pctl``, linear); NaN when there is no value."""
    v = np.asarray(values, dtype=np.float64)
    return (stats.pctl(v, 2.5), stats.pctl(v, 97.5)) if v.size else _NAN2


def _above_zero(x: float) -> bool:
    """The decision of every decisive lower bound here: L1/L2 fail at <= 0, anchor OK at > 0.
    RD-B9: a bound within TIE_EPS of 0 is a tie, so not above."""
    return stats.above(x, 0.0)


def _mc_fragile(values: ArrayLike, decide: Callable[[float], bool]) -> bool:
    """RD-B2 (report only): True iff the sorted replicates at the ranks of
    ``stats.order_band(n, 0.025)`` (0-based, clipped to the replicates there are) give different
    answers to ``decide``, the bound's own decision; for "> 0" that is s[lo] <= 0 < s[hi]. Equal
    answers, including a degenerate distribution sitting on the threshold, cannot flip. Draws
    nothing."""
    v = np.sort(np.asarray(values, dtype=np.float64))
    if not v.size:
        return False
    lo, hi = (min(max(k, 0), v.size - 1) for k in stats.order_band(v.size, 0.025))
    return decide(float(v[lo])) != decide(float(v[hi]))


def _byte_order(ids: Iterable[str]) -> tuple[str, ...]:
    """Cell ids listed in byte order, as H1 and H2 (Task 13) list them."""
    return tuple(sorted(ids, key=str.encode))


def _grid(cells: Sequence[CellInput]) -> list[CellInput]:
    """The grid cells, checked, in domain then ``cell_id`` order (RD-B2's order for every
    cell-level draw here; the listings of cells left out are in byte order)."""
    seen: set[str] = set()
    for c in cells:
        if not isinstance(c, CellInput):
            raise TypeError(f"cells must be benefit.CellInput, got {type(c).__name__}")
        if c.domain not in DOMAIN_ORDER:
            raise ValueError(
                f"{c.cell_id}: domain {c.domain!r} is not a grid domain {DOMAIN_ORDER}"
            )
        if c.backbone not in T_B:
            raise ValueError(f"{c.cell_id}: backbone {c.backbone!r} is not one of {BACKBONES}")
        if c.cell_id in seen:
            raise ValueError(f"cell {c.cell_id} appears twice")
        seen.add(c.cell_id)
        if c.benefit.complete != (c.runs is not None and c.runs.complete):
            raise ValueError(f"{c.cell_id}: benefit.complete disagrees with its runs")
    return sorted(cells, key=lambda c: (DOMAIN_ORDER.index(c.domain), c.cell_id))


def _run_means(runs: CellRuns) -> tuple[np.ndarray, np.ndarray]:
    """acc(r) of each run of one (resampled) cell, per arm: the mean over its probe seeds,
    ``stats.arm_mean`` (X10b: exact on a run whose seeds agree, as ``benefit`` and H1 take it)."""
    return stats.arm_mean(runs.acc_p), stats.arm_mean(runs.acc_s)


def _parts(runs: CellRuns) -> tuple[float, float, float]:
    """``(Δ*, s*, d*)`` of one (resampled) cell: ``stats.cell_parts`` on its run means (R-X10d,
    the one home of a cell's Δ, s_pooled and d). X10b makes s* exactly 0.0 when both arms' run
    means are constant; d* then follows G10 (±inf, or 0 at Δ* = 0)."""
    delta, s, d = stats.cell_parts(*_run_means(runs))
    return float(delta), float(s), float(d)


# --------------------------------------------------------------------------- H3 layout


def _axes(d: Mapping[Key, float]) -> tuple[list[str], list[str]]:
    return sorted({b for b, _ in d}), sorted({c for _, c in d})


class _Fit(NamedTuple):
    rows: list[str]
    cols: list[str]
    keys: list[Key]
    y: np.ndarray
    fitted: np.ndarray
    coef: np.ndarray  # intercept, then backbones rows[1:] relative to rows[0], then datasets


def _additive_fit(d: Mapping[Key, float]) -> _Fit | None:
    """The least-squares fit of d = m + α_b + β_c on the cells present; None when the layout is
    not connected (some α or β difference is not identified)."""
    rows, cols = _axes(d)
    keys = sorted(d)
    y = np.array([d[k] for k in keys], dtype=np.float64)
    x = np.zeros((len(keys), len(rows) + len(cols) - 1))
    x[:, 0] = 1.0
    for i, (b, c) in enumerate(keys):
        r, k = rows.index(b), cols.index(c)
        if r:
            x[i, r] = 1.0
        if k:
            x[i, len(rows) - 1 + k] = 1.0
    if np.linalg.matrix_rank(x) < x.shape[1]:
        return None
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    return _Fit(rows, cols, keys, y, x @ coef, coef)


def _group_means(fit: _Fit, axis: int) -> np.ndarray:
    """Each cell's mean over the cells sharing its backbone (axis 0) or dataset (axis 1)."""
    groups: dict[str, list[float]] = {}
    for k, v in zip(fit.keys, fit.y, strict=True):
        groups.setdefault(k[axis], []).append(float(v))
    means = {g: math.fsum(v) / len(v) for g, v in groups.items()}
    return np.array([means[k[axis]] for k in fit.keys])


def _unbalanced_mean_squares(d: Mapping[Key, float]) -> dict:
    """RD-B4 (Henderson's method III): the mean squares of a layout with cells left out (module
    docstring): backbones adjusted for datasets, datasets adjusted for backbones, and the residual
    of the additive fit; and the layout's EMS coefficients ``coef_b`` = k_B = (N - n_D)/(n_B - 1)
    and ``coef_d`` = k_D = (N - n_B)/(n_D - 1). Each SS is a squared norm, so it is never
    negative. Raises ``ValueError`` when the cells left are not an estimable layout (fewer than 2
    backbones or datasets, disconnected, or no residual df): that is a broken study, not a
    replicate to discard."""
    rows, cols = _axes(d)
    df_res = len(d) - len(rows) - len(cols) + 1
    fit = _additive_fit(d) if len(rows) >= 2 and len(cols) >= 2 and df_res >= 1 else None
    if fit is None:
        raise ValueError(
            f"H3: the {len(d)} cells left ({len(rows)} backbones x {len(cols)} datasets) are not "
            "an estimable layout for the mean squares"
        )
    n, n_b, n_d = len(d), len(rows), len(cols)
    return {
        "ms_b": float(((fit.fitted - _group_means(fit, 1)) ** 2).sum()) / (n_b - 1),
        "ms_d": float(((fit.fitted - _group_means(fit, 0)) ** 2).sum()) / (n_d - 1),
        "ms_bc": float(((fit.y - fit.fitted) ** 2).sum()) / df_res,
        "n_b": n_b,
        "n_d": n_d,
        "coef_b": (n - n_d) / (n_b - 1),  # RD-B4: k_B, = n_D on a full grid
        "coef_d": (n - n_b) / (n_d - 1),  # RD-B4: k_D, = n_B on a full grid
    }


def _decompose(d: Mapping[Key, float], v_bar: float) -> dict:
    """H3's components of one layout of finite d values: ``stats.ems_decomposition`` on a
    balanced grid (coefficients n_D, n_B), otherwise RD-B4's Henderson III mean squares and
    coefficients through ``stats.h3_components``. The same keys either way (``ms_*``, ``n_b``,
    ``n_d``, ``coef_b``, ``coef_d``, ``v_bar``, the components, ``raw``, ``zeroed``)."""
    rows, cols = _axes(d)
    if len(d) == len(rows) * len(cols):
        grid = np.array([[d[(b, c)] for c in cols] for b in rows], dtype=np.float64)
        ems = stats.ems_decomposition(grid, v_bar)
        return {**ems, "coef_b": float(ems["n_d"]), "coef_d": float(ems["n_b"])}  # it passed
    ms = _unbalanced_mean_squares(d)
    comp = stats.h3_components(
        ms["ms_b"], ms["ms_d"], ms["ms_bc"], v_bar, ms["coef_b"], ms["coef_d"]
    )
    return {**ms, "v_bar": float(v_bar), **comp}


def _shares(components: Mapping[str, float]) -> dict[str, float] | None:
    """Each (zeroed) component over their sum, and the main-effect share; None when every
    component is 0 (RD-B6's "every component <= 0", each read with RD-B9's tie)."""
    if all(stats.at_most(components[k], 0.0) for k in COMPONENTS):  # RD-B6 + RD-B9, per component
        return None
    total = math.fsum(components[k] for k in COMPONENTS)
    main = components["sigma2_b"] + components["sigma2_d"]
    return {"main": main / total, **{k: components[k] / total for k in COMPONENTS}}


def _backbone_order(d: Mapping[Key, float]) -> tuple[Order, dict[str, float]]:
    """H3b on one domain's layout: whether the fitted backbone effects descend in T_b's order,
    and the effects α̂_b (summing to 0).

    On a balanced domain grid the effects are the backbone means (less their mean), and the order
    is read off those means exactly, so an exact tie stays a tie. With cells left out they are the
    additive fit's. A tie is a mismatch (pr Q5); no order exists, "undefined", when a backbone has
    no cell in the domain or the layout is not connected.
    """
    rows, cols = _axes(d)
    if tuple(rows) != BACKBONES:
        return "undefined", {}
    if len(d) == len(rows) * len(cols):
        key = {b: math.fsum(d[(b, c)] for c in cols) / len(cols) for b in rows}
    else:
        fit = _additive_fit(d)
        if fit is None:
            return "undefined", {}
        key = {b: 0.0 if i == 0 else float(fit.coef[i]) for i, b in enumerate(rows)}
    centre = math.fsum(key.values()) / len(key)
    alpha = {b: key[b] - centre for b in rows}
    want = [key[b] for b in T_B_ORDER]
    # RD-B9: strictly above the next, so a gap within TIE_EPS is a tie, and a tie is a mismatch.
    descending = all(stats.above(a, b) for a, b in itertools.pairwise(want))
    return ("match" if descending else "mismatch"), alpha


def _interaction_dominated(components: Mapping[str, float]) -> bool:
    """σ²_BC > σ²_B + σ²_D on the zeroed components, a tie not dominant (RD-B9): H3's first
    falsifier (RD-B6), and the scorecard's tree row 6 (RD-B10) through ``H3Result``."""
    sig_b, sig_d, sig_bc = (components[k] for k in COMPONENTS)
    return stats.above(sig_bc, sig_b + sig_d)


def _h3_verdict(
    components: Mapping[str, float], order: Mapping[str, Order], *, h1_pass: bool
) -> H3Verdict:
    """RD-B6 (B G6), on the zeroed components and the per-domain (b) orders.

    Falsified iff σ²_BC > σ²_B + σ²_D OR (>= 2 mismatches AND H1 passed); pass iff the main-effect
    share >= 0.60 AND >= 2 matches; not estimable iff every component is 0 (b not falsifying, as
    the first branch already returned); not supported otherwise. An undefined order is neither.
    """
    matches = sum(o == "match" for o in order.values())
    mismatches = sum(o == "mismatch" for o in order.values())
    # RD-B9: the real comparisons through the tie-aware helpers; the domain counts are exact.
    if _interaction_dominated(components) or (mismatches >= H3_MIN_ORDER_DOMAINS and h1_pass):
        return "falsified"
    shares = _shares(components)
    if shares is None:
        return "not_estimable"
    if stats.at_least(shares["main"], H3_SHARE) and matches >= H3_MIN_ORDER_DOMAINS:
        return "pass"
    return "not_supported"


# --------------------------------------------------------------------------- H3


def h3(cells: Sequence[CellInput], *, h1_pass: bool, b: int = B_H3) -> H3Result:
    """H3 on the grid cells (module docstring); ``h1_pass`` is H1's verdict == "pass".

    Bootstrapped on ``analysis_rng(4)``, ``b`` replicates. Raises ``ValueError`` if the cells left
    after RD-B4 and the s_pooled = 0 rule do not form an estimable layout.
    """
    if not isinstance(h1_pass, bool):
        raise TypeError(f"h1_pass must be a bool (H1's verdict is pass), got {h1_pass!r}")
    b = _count(b)
    grid = _grid(cells)
    incomplete = _byte_order(c.cell_id for c in grid if not c.benefit.complete)  # RD-B4
    drawn = [c for c in grid if c.benefit.complete]  # RD-B2: domain, then cell_id order
    # Controller ruling (Task 14): s_pooled = 0 leaves no d scale (d = ±inf or 0, v_bar NaN).
    # An exact zero test (G10), not an RD-B9 threshold: X10b makes a constant cell's s_pooled
    # exactly 0.0, so this sees every degenerate cell and nothing else.
    degenerate = _byte_order(c.cell_id for c in drawn if not c.benefit.s_pooled > 0)
    layout = [c for c in drawn if c.benefit.s_pooled > 0]
    if not layout:
        raise ValueError("H3: no complete cell with a d scale")
    for c in layout:
        if not (math.isfinite(c.benefit.d) and math.isfinite(c.benefit.v_bar)):
            raise ValueError(
                f"{c.cell_id}: complete with s_pooled > 0 but d or v_bar is not finite"
            )
    where = {c.cell_id: (c.backbone, c.dataset) for c in layout}
    by_domain = {dom: [c.cell_id for c in layout if c.domain == dom] for dom in DOMAIN_ORDER}

    # RD-B5: v-bar = the mean over the cells used of Var*(Δ*)/s²_pooled, fixed from here on.
    v_bar = math.fsum(c.benefit.v_bar for c in layout) / len(layout)
    d_full = {c.cell_id: c.benefit.d for c in layout}
    full = _decompose({where[i]: d_full[i] for i in where}, v_bar)
    order: dict[str, Order] = {}
    alpha: dict[str, Mapping[str, float]] = {}
    for dom, ids in by_domain.items():
        o, a = _backbone_order({where[i]: d_full[i] for i in ids})
        order[dom], alpha[dom] = o, MappingProxyType(a)

    # RD-B2 (id 4): no dataset draw; every complete cell, in order, one resample_cell each.
    rng = stats.analysis_rng(AID["h3"])
    boot: dict[str, list[float]] = {k: [] for k in ("main", *COMPONENTS)}
    matched = dict.fromkeys(DOMAIN_ORDER, 0)
    discarded = undefined = 0
    for _ in range(b):
        parts = {}
        for c in drawn:
            rep = stats.resample_cell(rng, c.runs)
            if c.cell_id in where:  # a degenerate cell draws, and its d* is not used
                parts[c.cell_id] = _parts(rep)
        # Rulings 1 and 2 (Task 14): a layout cell with s* = 0 has no d scale in this replicate
        # (d* = ±inf, refused by ems_decomposition, or G10's 0 at Δ* = 0): count and discard. An
        # exact zero test (G10, X10b's exact zeros), not an RD-B9 threshold, as on the full data.
        if any(not s_star > 0 for _, s_star, _ in parts.values()):
            discarded += 1
            continue
        d_star = {i: d for i, (_, _, d) in parts.items()}
        shares = _shares(_decompose({where[i]: v for i, v in d_star.items()}, v_bar))
        if shares is None:
            undefined += 1
        else:
            for k, v in shares.items():
                boot[k].append(v)
        for dom, ids in by_domain.items():  # the H3b refits (analysis 4 includes them)
            matched[dom] += _backbone_order({where[i]: d_star[i] for i in ids})[0] == "match"

    kept = b - discarded
    full_shares = _shares(full)
    return H3Result(
        components=MappingProxyType({k: full[k] for k in COMPONENTS}),
        raw=MappingProxyType(dict(full["raw"])),
        zeroed=full["zeroed"],
        mean_squares=MappingProxyType({k: full[k] for k in ("ms_b", "ms_d", "ms_bc")}),
        n_b=full["n_b"],
        n_d=full["n_d"],
        coef_b=full["coef_b"],
        coef_d=full["coef_d"],
        v_bar=v_bar,
        share=math.nan if full_shares is None else full_shares["main"],
        share_ci=_ci(boot["main"]),
        shares=MappingProxyType(
            {k: math.nan if full_shares is None else full_shares[k] for k in COMPONENTS}
        ),
        shares_ci=MappingProxyType({k: _ci(boot[k]) for k in COMPONENTS}),
        order_match=MappingProxyType({dom: order[dom] == "match" for dom in DOMAIN_ORDER}),
        order_undefined=tuple(dom for dom in DOMAIN_ORDER if order[dom] == "undefined"),
        alpha=MappingProxyType(alpha),
        order_match_rate=MappingProxyType(
            {
                dom: matched[dom] / kept if kept and order[dom] != "undefined" else math.nan
                for dom in DOMAIN_ORDER
            }
        ),
        incomplete=incomplete,
        degenerate=degenerate,
        discarded_replicates=discarded,
        undefined_share_replicates=undefined,
        interaction_dominated=_interaction_dominated(full),
        verdict=_h3_verdict(full, order, h1_pass=h1_pass),
    )


# --------------------------------------------------------------------------- H4


class _H4Cell(NamedTuple):
    cell_id: str
    dataset: str
    backbone: str
    mu: float
    runs: CellRuns
    slopes: np.ndarray  # (3,) the early-rank slope of each Arm P seed
    d: float


class _H4Domain(NamedTuple):
    domain: str
    cells: tuple[_H4Cell, ...]  # its complete cells, cell_id order (the full-data statistics)
    # per dataset with a complete cell (byte order): its complete cells b1..b3 (RD-B4/I14)
    datasets: tuple[tuple[_H4Cell, ...], ...]


def _three_slopes(v: object, cell_id: str) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    if a.shape != (N_P,) or not np.isfinite(a).all():
        raise ValueError(f"{cell_id}: needs 3 finite early-rank slopes (Arm P seeds), got {v!r}")
    a.setflags(write=False)
    return a


def seed_mean(v: object, cell_id: str) -> float:
    """A cell's full-data slope: the mean of its 3 Arm P seeds' slopes, as H4 ranks it (and the
    scorecard's ``predictors.csv`` reports it)."""
    return float(_three_slopes(v, cell_id).mean())


def _h4_layout(
    cells: Sequence[CellInput], slopes: Mapping[str, Sequence[float]]
) -> tuple[_H4Domain, ...]:
    """Every grid domain, with its complete cells and, in byte order, its datasets that have a
    complete cell, each with its complete cells only (RD-B4/I14: a dataset whose cells are all
    incomplete leaves the resampling before any draw, as Task 13's clusters). A complete cell's
    slopes are required (a missing one is a ``KeyError``); other cells' are not read."""
    grid = _grid(cells)
    out = []
    for dom in DOMAIN_ORDER:
        dcells = [c for c in grid if c.domain == dom]
        usable = [
            _H4Cell(
                c.cell_id,
                c.dataset,
                c.backbone,
                float(c.mu),
                c.runs,
                _three_slopes(slopes[c.cell_id], c.cell_id),
                float(c.benefit.d),
            )
            for c in dcells
            if c.benefit.complete
        ]
        # RD-B4/I14: a dataset with no complete cell leaves the resampling before any draw
        datasets = sorted({h.dataset for h in usable}, key=str.encode)
        by_ds = tuple(
            tuple(sorted((h for h in usable if h.dataset == ds), key=lambda h: h.backbone))
            for ds in datasets
        )
        out.append(_H4Domain(dom, tuple(usable), by_ds))
    return tuple(out)


Row = tuple[str, float, float, float]  # (cell_id, μ, slope, d)


def _h4_replicate(rng: np.random.Generator, layout: Sequence[_H4Domain]) -> dict[str, list[Row]]:
    """One replicate of analysis 5 (RD-B2, ids 2/5/6/7): per domain in order, ``pick`` over its
    datasets, then each copy's complete cells b1, b2, b3, each one ``resample_cell_draw``
    (``stats.domain_draws``, the loop's one copy).
    The slope* and d* of a cell come from that one draw's ``ip`` (RD-B2: shared P runs)."""
    out: dict[str, list[Row]] = {}
    for dom in layout:
        rows: list[Row] = []
        for cell, rep, draw in stats.domain_draws(rng, dom.datasets):  # RD-B2 (review M9)
            _, _, d_star = _parts(rep)  # R-X10d: the one home of a cell's d*
            rows.append((cell.cell_id, cell.mu, float(cell.slopes[draw.ip].mean()), d_star))
        out[dom.domain] = rows
    return out


def _h4_stats(rows: Sequence[Row]) -> dict[str, float]:
    """L1, L2, ρ(μ, d) and the mediation gap of one domain's rows; NaN where undefined."""
    mu = [r[1] for r in rows]
    slope = [r[2] for r in rows]
    d = [r[3] for r in rows]
    l2, mu_d = stats.spearman(slope, d), stats.spearman(mu, d)
    return {
        "l1": stats.spearman(mu, slope),
        "l2": l2,
        "mu_d": mu_d,
        "mediation_gap": abs(l2) - abs(mu_d),  # NaN if either is
    }


def _link(rho: float, lo: float) -> Link:
    """L1 / L2 (pr Q5): fails iff ρ < 0.4 or the lower bound <= 0, checked first; holds iff
    ρ >= 0.7; otherwise indeterminate. An undefined ρ, or a CI with no defined replicate where ρ
    alone does not already fail, is undefined: neither clause."""
    if math.isnan(rho):
        return "undefined"
    # RD-B9: each comparison through the tie-aware helpers (< and > exclude a tie, <= and >=
    # include it).
    if stats.below(rho, H4_FAIL):
        return "fails"
    if math.isnan(lo):
        return "undefined"
    if stats.at_most(lo, 0.0):
        return "fails"
    return "holds" if stats.at_least(rho, H4_HOLD) else "indeterminate"


def _mediation(rho_mu_d: float, rho_traj_d: float) -> Mediation:
    """|ρ(traj, d)| >= |ρ(μ, d)| - 0.1. Uninformative where |ρ(μ, d)| < 0.1, the same 0.1: the
    right side is then negative and the inequality holds automatically (pr Q5). RD-B7: undefined
    when ρ(μ, d) is NaN, and also when ρ(slope, d) is NaN, which is tested before the cut (a NaN
    ρ(slope, d) is a constant slope, so L1 is NaN too and H4 cannot pass either way)."""
    if math.isnan(rho_mu_d) or math.isnan(rho_traj_d):
        return "undefined"
    if stats.below(abs(rho_mu_d), H4_MED_MARGIN):  # RD-B9: a tie at 0.1 is informative
        return "uninformative"
    # RD-B9: ">=" includes a tie (0.4 - 0.1 computes as 0.30000000000000004).
    return "holds" if stats.at_least(abs(rho_traj_d), abs(rho_mu_d) - H4_MED_MARGIN) else "fails"


def h4(
    cells: Sequence[CellInput], slopes: Mapping[str, Sequence[float]], *, b: int = B_MAIN
) -> H4Result:
    """H4 on the grid cells (module docstring). ``slopes`` maps each complete cell's id to its 3
    Arm P seeds' early-rank slopes, in seed order. Bootstrapped on ``analysis_rng(5)``."""
    b = _count(b)
    layout = _h4_layout(cells, slopes)
    incomplete = _byte_order(c.cell_id for c in _grid(cells) if not c.benefit.complete)  # RD-B4
    point = {
        dom.domain: _h4_stats(
            [(c.cell_id, c.mu, seed_mean(c.slopes, c.cell_id), c.d) for c in dom.cells]
        )
        for dom in layout
    }
    boot = {s: {dom: [] for dom in DOMAIN_ORDER} for s in H4_STATS}
    undefined = {s: dict.fromkeys(DOMAIN_ORDER, 0) for s in H4_STATS}
    rng = stats.analysis_rng(AID["h4"])
    for _ in range(b):
        for dom, rows in _h4_replicate(rng, layout).items():
            rep = _h4_stats(rows)
            for s in H4_STATS:
                # 04 §7.5: an undefined replicate is left out of the percentile, and counted.
                if math.isnan(rep[s]):
                    undefined[s][dom] += 1
                else:
                    boot[s][dom].append(rep[s])
    ci = {s: {dom: _ci(boot[s][dom]) for dom in DOMAIN_ORDER} for s in H4_STATS}

    l1 = {dom: _link(point[dom]["l1"], ci["l1"][dom][0]) for dom in DOMAIN_ORDER}
    l2 = {dom: _link(point[dom]["l2"], ci["l2"][dom][0]) for dom in DOMAIN_ORDER}
    mediation = {dom: _mediation(point[dom]["mu_d"], point[dom]["l2"]) for dom in DOMAIN_ORDER}
    # RD-B7: per domain, L1 failing (scoping) is read before L1 holding with L2 failing.
    localizing: dict[str, Localizing | None] = {
        dom: "scoping_null"
        if l1[dom] == "fails"
        else "mechanism_null"
        if l1[dom] == "holds" and l2[dom] == "fails"
        else None
        for dom in DOMAIN_ORDER
    }
    informative = [dom for dom in DOMAIN_ORDER if mediation[dom] in ("holds", "fails")]
    mu_beats = len(informative) >= 2 and all(mediation[dom] == "fails" for dom in informative)
    sign_agree = {
        dom: None
        if math.isnan(point[dom]["mu_d"]) or math.isnan(point[dom]["l2"])
        else bool(np.sign(point[dom]["mu_d"]) == np.sign(point[dom]["l2"]))
        for dom in DOMAIN_ORDER
    }
    # RD-B7: pass first (it does not read L2), then the localizing nulls, scoping first.
    verdict: H4Verdict
    if all(l1[d] == "holds" for d in DOMAIN_ORDER) and all(
        mediation[d] in ("holds", "uninformative") for d in DOMAIN_ORDER
    ):
        verdict = "pass"
    elif "scoping_null" in localizing.values():
        verdict = "scoping_null"
    elif "mechanism_null" in localizing.values():
        verdict = "mechanism_null"
    else:
        verdict = "not_supported"

    def per_domain(m: Mapping) -> MappingProxyType:
        return MappingProxyType({dom: m[dom] for dom in DOMAIN_ORDER})

    return H4Result(
        l1=per_domain(l1),
        l1_rho=per_domain({dom: point[dom]["l1"] for dom in DOMAIN_ORDER}),
        l1_ci=per_domain(ci["l1"]),
        l2=per_domain(l2),
        l2_rho=per_domain({dom: point[dom]["l2"] for dom in DOMAIN_ORDER}),
        l2_ci=per_domain(ci["l2"]),
        rho_mu_d=per_domain({dom: point[dom]["mu_d"] for dom in DOMAIN_ORDER}),
        mediation=per_domain(mediation),
        mediation_gap=per_domain({dom: point[dom]["mediation_gap"] for dom in DOMAIN_ORDER}),
        mediation_gap_ci=per_domain(ci["mediation_gap"]),
        sign_agree=per_domain(sign_agree),
        localizing=per_domain(localizing),
        mu_beats_trajectory=mu_beats,
        mc_fragile=MappingProxyType(
            {
                s: per_domain({dom: _mc_fragile(boot[s][dom], _above_zero) for dom in DOMAIN_ORDER})
                for s in ("l1", "l2")
            }
        ),
        undefined_replicates=MappingProxyType({s: per_domain(undefined[s]) for s in H4_STATS}),
        incomplete=incomplete,
        verdict=verdict,
    )


# --------------------------------------------------------------------------- anchor OK


def anchor_ok(
    slopes_by_cell: Mapping[str, Sequence[float]], positions: Mapping[str, int]
) -> AnchorResult:
    """Anchor OK (05 §8.1): every anchor cell's early-rank-slope CI lies above 0.

    ``slopes_by_cell`` maps each anchor cell still in the study (both, or the one left if the
    ladder drops b3) to its 3 Arm P seeds' slopes; ``positions`` gives each one's row in
    ``results/cells.csv``. Per cell, ``analysis_rng(9, position)`` and B = 10,000 replicates of
    ``integers(0, 3, 3)`` (RD-B2), each the mean of the resampled seeds' slopes.
    """
    if not slopes_by_cell:
        raise ValueError("anchor_ok: no anchor cell")
    if unknown := sorted(set(slopes_by_cell) - set(GRID_ANCHORS)):
        raise ValueError(f"anchor_ok: {unknown} are not anchor cells {GRID_ANCHORS}")
    if missing := sorted(set(slopes_by_cell) - set(positions)):
        raise ValueError(f"anchor_ok: no position for {missing} (its row in results/cells.csv)")
    ci, fragile = {}, {}
    for cid in sorted(slopes_by_cell):
        s = _three_slopes(slopes_by_cell[cid], cid)
        rng = stats.analysis_rng(AID["anchor"], positions[cid])
        boot = np.empty(B_MAIN)
        for r in range(B_MAIN):
            boot[r] = s[rng.integers(0, N_P, N_P)].mean()
        ci[cid] = _ci(boot)
        fragile[cid] = _mc_fragile(boot, _above_zero)
    return AnchorResult(
        ci=MappingProxyType(ci),
        # "CI above 0": lower bound > 0 (closure Q2), a tie at 0 not above (RD-B9).
        ok=all(_above_zero(lo) for lo, _ in ci.values()),
        mc_fragile=MappingProxyType(fragile),
    )
