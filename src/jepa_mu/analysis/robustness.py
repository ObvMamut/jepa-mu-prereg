"""H5, the global gate and the exploratory ``frac_unstable_eq`` readout (plan Task 29).

Spec: prereg §5 H5 (pr:1105-1115), §8 (the H5 test, pr:1581-1617), §10.6 (the global gate and
``frac_unstable_eq``, pr:1902-1932; analysis ids 6 and 7); 04 §7.5; digest B R23-R25, G2 (RD-B2),
G4 (RD-B4), G8 (RD-B8), G10, §6 T13 and T14 as RD-B9 amends it; the controller rulings §2. All three are **secondary or
exploratory**: none enters the confirmatory family {H1, H2} (pr:1933).

H5: does μ beat the trivial baselines?
--------------------------------------
μ is only interesting if it ranks the benefit d better than things anyone could compute without
the theory. The six controls (pr §8) are C1 dataset size, C2 the spectral-decay slope, C3 the MST
intrinsic-dimension slope m, C4 the data-side-only count, C5 the predictor-side-only count, and C6
the one-epoch RankMe slope. For each control c (pr:1581-1586)::

    Δρ_c = ρ_pooled(μ) − |ρ_pooled(c)|

where ρ_pooled is H1's estimator: per-domain Spearman with d, pooled with the cell counts as
weights. The **absolute value** is there because a practitioner can flip a control's sign for
free: a strongly *inverse* control is a threat, not a weak predictor.

* **Paired bootstrap** (analysis id 6, B = 10,000). Each replicate resamples the datasets and
  seeds once, and μ and all six controls are evaluated on that same replicate, so Δρ*_c is a
  paired difference and its spread excludes the noise the two correlations share.
* **One-sided 90% lower bound** = the 10th percentile of Δρ*_c (closure register A50).
* **Verdict** (pr:1591-1592). *Falsified* iff some control's bound is <= 0 ("ties or beats μ").
  *Pass* iff every control has Δρ̂_c >= 0.10 **and** a bound > 0. *Not supported* otherwise. The
  first two cannot both hold. An undefined Δρ̂ or bound (below) meets neither clause.
* **C6 is recomputed inside each replicate from the same resampled Arm P seeds as d**
  (pr:1589-1590; **RD-B2**: "H4 and H5: the slope, C6 and d reuse the same ``ip``"). C6 is a
  per-run quantity (the slope of one pretraining run's log); the cell's value is the mean over
  its 3 P seeds, so a replicate's value is the mean over the resampled seeds ``ip``, the very
  indices d* was built from. Drawing C6 separately would break the pairing for the one control
  that is itself noisy.
* **C3 enters through m** (``c3_mst_slope``), never through d = 1/(1 − m) (pr:1603, 04 §7.5):
  the ranks agree wherever d exists, and m is defined where d is not. :data:`CONTROL_COLUMNS`
  pins it.

The paired drop, and why replicates get discarded
-------------------------------------------------
A control that is constant over a domain's cells has no ranks: its Spearman is undefined. C1-C4
are dataset-level (one value per dataset, the same for its three backbones), so this happens:

* **On the full data**: C4 is 1,024 in every audio cell (pr:1608-1615). The domain is dropped
  **for both μ and that control in that comparison** (a paired drop), the weights renormalized:
  μ-versus-C4 is ``(9 ρ_TS + 9 ρ_TAB)/18``, or ``(9 ρ_TS + 6 ρ_TAB)/15`` after a tabular drop,
  while μ's comparisons with the other controls keep audio. :attr:`H5Result.dropped` says so.
* **In a replicate**: audio has two datasets, so about half the replicates draw one of them twice,
  and C1-C3 are then constant over the resampled audio cells; the same happens in TS or tab when
  one dataset is drawn three times. That domain is dropped for both, in that replicate only.
* **A replicate with no defined domain for a comparison is discarded**; the bound uses the rest,
  and the number is reported per comparison (controller ruling R-a; the Phase-3 controller's
  parked ruling: count and discard, never crash, never drop silently, and no minimum-survivor
  threshold, because neither the brief nor the readings state one). On the full grid a
  dataset-level control loses a replicate only when all three domains repeat one dataset.

A domain enters a comparison only when μ's Spearman is defined there too; μ is never constant
within a domain (its values differ per backbone), so in practice only d* could make it undefined,
and then the control's is undefined as well.

A degenerate d* (G10) is **not** a reason to discard: a resampled cell whose runs coincide has
s* = 0 and d* = ±inf, and ranks handle ±inf. Only an undefined (constant) correlation is dropped.
A replicate's d* is ``stats.cell_d`` on the resampled per-run means (``stats.arm_mean``), the one
d* of a resampled cell that H1 uses too (X10c); a constant arm is exact there (X10b).

Ties at the thresholds (RD-B9)
------------------------------
Δρ̂ and its bound are differences of pooled rationals, and a Spearman with tied ranks is
irrational, so a statistic that ties a threshold exactly can compute one ulp to the wrong side
(3/5 − 1/2 computes as 0.09999999999999998; an exact Δρ* of 0 as 1.1e-16). Every decisive
comparison here therefore goes through ``stats.at_least`` / ``above`` / ``at_most``, which count
``|x − θ| <= 1e-9`` as a tie and let the prereg's own inequality settle it: "bound <= 0" and
"Δρ̂ >= 0.10" include the tie, "bound > 0", "R̂ > 0" and "|ρ_dis| > 1" exclude it, "ρ_global >=
0.7" includes it. The MC-fragile flag asks the bound's own decision at both band ends, so it uses
the same helper. Integer counts (replicates, splits) compare exactly.

The order-statistic band (RD-B2, report only)
----------------------------------------------
A bound is the 10th percentile of B random replicates, so another stream could move it. With
``order_band(n, 0.10)`` (indices [941, 1059] at n = 10,000) the band is the pair of sorted kept
Δρ* at those ranks (values, not ranks). The decision is "bound <= 0", so the bound is
**MC-fragile** iff that decision differs at the band's two ends (as H1's, ``confirm``): for
sorted values, its low end <= 0 < its high end. It is reported, never decided on, and draws
nothing.

The global gate (secondary, demoted)
------------------------------------
``ρ_global`` = the Spearman of μ with d over every complete grid cell, across domains; it passes
at >= 0.7 (04:1287) and never falsifies the headline. Its disattenuated companion is
``ρ_obs / √R̂`` (pr:1902-1908): R̂ is the split-half reliability of the d ranking. Each of the 30
pinned splits ``stats.SPLITS`` (1P+3S | 2P+2S) computes every cell's d on each half
(``stats.half_d``) and correlates the two half-grids; r̄ is their mean and R̂ = 2r̄/(1 + r̄)
(Spearman-Brown). R̂ <= 0 means "not estimable" (``r_hat`` None); |ρ_dis| > 1 is reported as is
and flagged. A split whose half-grid is constant has an undefined Spearman, which
``spearman_brown`` refuses, so such a split is discarded before the mean and counted (no
minimum-survivor rule is stated, so none is applied). It draws nothing.

``frac_unstable_eq`` (exploratory; RD-B8)
-----------------------------------------
The I.8 readout (μ's fraction at the theory's equilibrium predictor scale) is reported as its
per-domain Spearman with d and the pooled 9/6/9 value, each with a percentile 95% CI from analysis
id 7 in RD-B2's order. **No threshold and no verdict**: it enters no H1-H5 verdict and is never
promoted (pr:1924-1932). It exists because μ at the D6 init is near-saturated on real data, so the
readout that removes the init scale is where the grid could show a different ordering.

The draw order (RD-B2) and incomplete cells (RD-B4)
---------------------------------------------------
Ids 6 and 7 each draw one stream, ``analysis_rng(id)``, replicates outermost. Inside a replicate,
the domains in the order TS, audio, tab; in each, ``pick = integers(0, n_ds, n_ds)`` over its
datasets in byte order; then for each copy in pick order, ``stats.resample_cell_draw`` on its
cells in b1, b2, b3 order. A dataset drawn twice gets independent seed resamples (pr:1885).

An incomplete cell (a run that could not be completed) has no d as defined, so it is dropped from
every rank statistic here before any draw and **draws nothing**, exactly as in H1
(``confirm._usable``/``_clusters``): the resampling units are the datasets with at least one
complete cell, each holding its complete cells only. A dataset whose cells are all incomplete is
not a cluster, so it leaves the pick and ``n_ds`` shrinks; a domain with no complete cell does not
draw at all. The weights count the cells used (in a replicate, the resampled cells). So an
incomplete cell, or a wholly incomplete dataset, leaves every other draw exactly as if it were
absent from the grid.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, NamedTuple

import numpy as np

from jepa_mu.analysis import stats
from jepa_mu.analysis.benefit import CellInput
from jepa_mu.analysis.frozen import AID, B_MAIN, DOMAIN_ORDER, GLOBAL_RHO, H5_MARGIN
from jepa_mu.analysis.stats import N_P, CellRuns

# C1-C5 as filed in predictions-v1.csv (pr §8's "Filed as" column). C3 is ranked by m, the
# log-log slope, never by d = 1/(1 - m) (``c3_mst_id``, empty when m >= 1; pr:1603).
CONTROL_COLUMNS: Mapping[str, str] = MappingProxyType(
    {
        "C1": "c1_log_size",
        "C2": "c2_spectral_slope",
        "C3": "c3_mst_slope",
        "C4": "data_side_only",
        "C5": "pred_side_only",
    }
)
CONTROLS: tuple[str, ...] = (*CONTROL_COLUMNS, "C6")  # C6, the one-epoch slope, from the logs
H5_BOUND_PCTL = 10.0  # the one-sided 90% lower bound is the 10th percentile (pr:1588, A50)
CI_PCTL = (2.5, 97.5)  # frac_unstable_eq's percentile 95% CI
_FRAC_EQ = "frac_unstable_eq"  # the predictions-v1.csv column of the I.8 readout

Verdict = Literal["pass", "falsified", "not_supported"]


# --------------------------------------------------------------------------- result types


@dataclass(frozen=True)
class H5Result:
    """H5, per control in :data:`CONTROLS` order, and its verdict (pr §8; digest B R23)."""

    delta_rho: Mapping[str, float]  # Δρ̂_c on the full data; NaN when no domain is defined
    bound: Mapping[str, float]  # 10th percentile of the kept Δρ*_c; NaN when none is kept
    dropped: Mapping[str, tuple[str, ...]]  # full-data paired drops, e.g. C4: ("audio",)
    discarded_replicates: Mapping[str, int]  # replicates with no defined domain, per control
    band: Mapping[str, tuple[float, float]]  # RD-B2: sorted kept Δρ* at order_band(n, 0.10)
    mc_fragile: Mapping[str, bool]  # RD-B2, report only: "bound <= 0" differs at the band ends
    verdict: Verdict


@dataclass(frozen=True)
class GlobalGate:
    """The secondary global gate (pr:1902-1908; digest B R24, T13)."""

    rho_global: float  # Spearman(μ, d) over every complete grid cell; NaN if undefined
    passed: bool  # rho_global >= 0.7
    r_hat: float | None  # None: not estimable (R̂ <= 0, or no split defined)
    rho_dis: float | None  # rho_global / sqrt(R̂); None when r_hat is
    flagged: bool  # |rho_dis| > 1, reported as is
    discarded_splits: int  # splits whose half-grid Spearman is undefined, of the 30


@dataclass(frozen=True)
class FracEq:
    """``frac_unstable_eq``'s Spearman with d (RD-B8). Exploratory: no threshold, no verdict."""

    rho: Mapping[str, float]  # per domain present, DOMAIN_ORDER order; NaN if undefined
    pooled: float  # the 9/6/9 pooled value (weights: the complete cells used)
    ci: Mapping[str, tuple[float, float]]  # percentile 95%, per domain and "pooled"
    discarded: Mapping[str, int]  # replicates where that statistic is undefined


# --------------------------------------------------------------------------- the layout


class _Domain(NamedTuple):
    name: str
    datasets: tuple[tuple[CellInput, ...], ...]  # byte order; each its COMPLETE cells, b1-b3
    cells: tuple[CellInput, ...]  # every complete cell of the domain (the full-data set)


class _Copy(NamedTuple):
    """One resampled cell of a replicate: its d* and the P runs it drew (RD-B2's shared ``ip``)."""

    cell: CellInput
    d: float
    ip: np.ndarray


def _layout(cells: Sequence[CellInput]) -> tuple[_Domain, ...]:
    """The grid as the resampler walks it, as H1 walks it (``confirm._clusters``): the domains in
    DOMAIN_ORDER that have a complete cell, each with its datasets that have a complete cell in
    byte order, each such dataset with its complete cells in backbone order (RD-B4)."""
    seen: set[str] = set()
    by_ds: dict[tuple[str, str], list[CellInput]] = {}
    for c in cells:
        if not isinstance(c, CellInput):
            raise TypeError(f"cells must be benefit.CellInput, got {type(c).__name__}")
        if c.cell_id in seen:
            raise ValueError(f"cell {c.cell_id} appears twice")
        seen.add(c.cell_id)
        if c.domain not in DOMAIN_ORDER:
            raise ValueError(f"{c.cell_id}: domain {c.domain!r} is not one of {DOMAIN_ORDER}")
        if c.benefit.complete and not (isinstance(c.runs, CellRuns) and c.runs.complete):
            raise ValueError(f"{c.cell_id}: a complete benefit needs complete runs")
        by_ds.setdefault((c.domain, c.dataset), []).append(c)
    for (dom, ds), group in by_ds.items():
        if len({c.backbone for c in group}) != len(group):
            raise ValueError(f"{dom}/{ds}: two cells share a backbone")
    if len({ds for _, ds in by_ds}) != len(by_ds):
        raise ValueError("a dataset appears in two domains")
    out = []
    for dom in DOMAIN_ORDER:
        # RD-B4 (as H1, confirm.py:_clusters): incomplete cells are dropped before any draw, so a
        # dataset with no complete cell is not a resampling unit (it leaves the pick and n_ds
        # shrinks), and a domain with none does not draw at all.
        clusters = []
        for ds in sorted((ds for d, ds in by_ds if d == dom), key=str.encode):
            group = tuple(
                sorted(
                    (c for c in by_ds[(dom, ds)] if c.benefit.complete),
                    key=lambda c: c.backbone.encode(),
                )
            )
            if group:
                clusters.append(group)
        if clusters:
            out.append(_Domain(dom, tuple(clusters), tuple(c for g in clusters for c in g)))
    return tuple(out)


def _replicate(rng: np.random.Generator, layout: tuple[_Domain, ...]) -> dict[str, list[_Copy]]:
    """One nested-cluster replicate, consuming ``rng`` in RD-B2's order (ids 6 and 7).

    RD-B2: per domain (TS, audio, tab), ``pick = integers(0, n_ds, n_ds)`` over its datasets in
    byte order; then, per copy in pick order, ``resample_cell_draw`` on its cells in b1, b2, b3
    order. Every copy draws afresh, so a dataset drawn twice gets independent seed resamples.
    RD-B4: an incomplete cell is not in ``layout`` and draws nothing. Each copy's d* is
    ``stats.cell_d``, the one d* of a resampled cell (X10c), on its per-run means
    (``stats.arm_mean``, exact for a run whose resampled probe seeds agree, X10b); a zero s*
    gives ±inf (G10).
    """
    out: dict[str, list[_Copy]] = {}
    for dom in layout:
        n_ds = len(dom.datasets)
        copies: list[_Copy] = []
        for k in rng.integers(0, n_ds, n_ds):
            for cell in dom.datasets[k]:
                boot, draw = stats.resample_cell_draw(rng, cell.runs)
                d = stats.cell_d(stats.arm_mean(boot.acc_p), stats.arm_mean(boot.acc_s))
                copies.append(_Copy(cell, float(d), draw.ip))
        out[dom.name] = copies
    return out


def _paired(
    rho_mu: Mapping[str, float], rho_c: Mapping[str, float], weights: Mapping[str, int]
) -> tuple[float | None, tuple[str, ...]]:
    """``(Δρ, dropped)`` for one comparison: the domains where μ's or the control's Spearman is
    undefined are dropped for both (the paired drop, pr:1593-1601), the weights renormalized
    over the rest by ``stats.pooled``. Δρ is None when no domain is left."""
    dropped = tuple(k for k in rho_mu if math.isnan(rho_mu[k]) or math.isnan(rho_c[k]))
    kept = [k for k in rho_mu if k not in dropped]
    if not kept:
        return None, dropped
    w = {k: weights[k] for k in kept}
    mu = stats.pooled({k: rho_mu[k] for k in kept}, w)
    c = stats.pooled({k: rho_c[k] for k in kept}, w)
    return mu - abs(c), dropped


# H5's two decisive comparisons (pr:1591-1592), one place each, shared by the verdict and the
# MC-fragile flag. RD-B9: through the tie-aware helpers, so a tie at a threshold falls on the side
# the prereg's inequality puts it. A NaN (an undefined comparison) makes both False.


def _falsifies(bound: float) -> bool:
    """A control falsifies H5 iff its lower bound is <= 0 (pr:1591); RD-B9: a tie at 0 counts."""
    return stats.at_most(bound, 0.0)


def _clears(delta: float, bound: float) -> bool:
    """A control is beaten iff "Δρ̂_c >= 0.10 and a lower bound > 0" (pr:1591-1592). RD-B9:
    Δρ̂ tying 0.10 counts; a bound tying 0 does not."""
    return stats.at_least(delta, H5_MARGIN) and stats.above(bound, 0.0)


def _finite(x: object, what: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float, np.floating, np.integer)):
        raise TypeError(f"{what} must be a number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{what} must be finite, got {v!r}")
    return v


def _filed(cell: CellInput, column: str) -> float:
    """A cell's filed predictions-v1.csv value, as a float; an empty or non-finite one refuses."""
    s = cell.row[column]
    if s == "":
        raise ValueError(f"{cell.cell_id}: {column} is empty in predictions-v1.csv")
    return _finite(float(s), f"{cell.cell_id} {column}")


def _b(b: object) -> int:
    if isinstance(b, bool) or not isinstance(b, (int, np.integer)) or b < 1:
        raise ValueError(f"b must be an int >= 1, got {b!r}")
    return int(b)


# --------------------------------------------------------------------------- H5


def filed_controls(cells: Sequence[CellInput]) -> dict[str, dict[str, float]]:
    """C1-C5 per cell, read from each cell's ``predictions-v1.csv`` row as filed (pr §8).

    ``{control: {cell_id: value}}`` with the columns of :data:`CONTROL_COLUMNS` (C3 by m). The
    scorecard passes this to :func:`h5`; C6 comes from the training logs instead.
    """
    return {
        name: {c.cell_id: _filed(c, col) for c in cells} for name, col in CONTROL_COLUMNS.items()
    }


def _check_h5_inputs(
    layout: tuple[_Domain, ...],
    controls: Mapping[str, Mapping[str, float]],
    c6: Mapping[str, Sequence[float]],
) -> tuple[dict[str, dict[str, float]], dict[str, np.ndarray]]:
    """The fixed control values of every complete cell, and its 3 per-run C6 slopes."""
    if set(controls) != set(CONTROL_COLUMNS):
        raise ValueError(
            f"controls must be exactly {tuple(CONTROL_COLUMNS)} (C6 comes in c6), "
            f"got {tuple(controls)}"
        )
    cells = [c for dom in layout for c in dom.cells]
    fixed = {
        name: {c.cell_id: _finite(controls[name][c.cell_id], f"{name} {c.cell_id}") for c in cells}
        for name in CONTROL_COLUMNS
    }
    runs: dict[str, np.ndarray] = {}
    for c in cells:
        v = [_finite(x, f"C6 {c.cell_id}") for x in c6[c.cell_id]]
        if len(v) != N_P:
            raise ValueError(f"C6 {c.cell_id}: need the {N_P} Arm P seeds' slopes, got {len(v)}")
        runs[c.cell_id] = np.array(v)
    return fixed, runs


def h5(
    cells: Sequence[CellInput],
    controls: Mapping[str, Mapping[str, float]],
    c6: Mapping[str, Sequence[float]],
    *,
    b: int = B_MAIN,
) -> H5Result:
    """H5's paired bootstrap and verdict (module docstring; pr §8, digest B R23).

    ``cells`` are the grid cells (``benefit.cell_inputs``); incomplete ones are dropped and draw
    nothing (RD-B4). ``controls`` is ``{C1..C5: {cell_id: value}}``, normally
    :func:`filed_controls`; ``c6`` maps each complete cell to its 3 Arm P runs' one-epoch slopes
    in seed order (extra keys are ignored). ``b`` replicates on ``analysis_rng(6)``; every
    statistic shares them.
    """
    layout = _layout(cells)
    b = _b(b)
    fixed, c6_runs = _check_h5_inputs(layout, controls, c6)

    def values(name: str, copies: Sequence[_Copy]) -> list[float]:
        if name == "C6":
            # RD-B2: C6 from the same resampled P seeds ``ip`` as d (pr:1589-1590).
            return [float(c6_runs[x.cell.cell_id][x.ip].mean()) for x in copies]
        return [fixed[name][x.cell.cell_id] for x in copies]

    def rhos(copies_by_dom: Mapping[str, Sequence[_Copy]]):
        """Per domain: μ's Spearman with d, each control's, and the cells used (the weight)."""
        rho_mu, rho_c, w = {}, {n: {} for n in CONTROLS}, {}
        for dom, copies in copies_by_dom.items():
            d = [x.d for x in copies]
            rho_mu[dom] = stats.spearman([x.cell.mu for x in copies], d)
            for n in CONTROLS:
                rho_c[n][dom] = stats.spearman(values(n, copies), d)
            w[dom] = len(copies)
        return rho_mu, rho_c, w

    # The full data: d as benefit computed it, C6 the mean over all 3 seeds (ip = 0, 1, 2).
    every = np.arange(N_P)
    full = {dom.name: [_Copy(c, c.benefit.d, every) for c in dom.cells] for dom in layout}
    rho_mu, rho_c, w = rhos(full)
    delta, dropped = {}, {}
    for n in CONTROLS:
        dl, dropped[n] = _paired(rho_mu, rho_c[n], w)
        delta[n] = math.nan if dl is None else dl

    # RD-B2: one stream, id 6, shared by μ and C1-C6 (the paired bootstrap, pr:1581-1584).
    rng = stats.analysis_rng(AID["h5"])
    kept: dict[str, list[float]] = {n: [] for n in CONTROLS}
    for _ in range(b):  # replicates outermost; one shared replicate for μ and C1-C6
        rmu, rc, rw = rhos(_replicate(rng, layout))
        for n in CONTROLS:
            dl, _ = _paired(rmu, rc[n], rw)
            if dl is not None:  # else: no defined domain, discarded and counted (ruling R-a)
                kept[n].append(dl)

    bound, band, fragile = {}, {}, {}
    for n in CONTROLS:
        s = np.sort(np.array(kept[n], dtype=np.float64))
        if s.size == 0:
            bound[n], band[n], fragile[n] = math.nan, (math.nan, math.nan), False
            continue
        bound[n] = stats.pctl(s, H5_BOUND_PCTL)
        # RD-B2, report only: the replicate values at the order-statistic band's ranks around
        # the 10% bound; fragile iff the bound's own decision (RD-B9's helper, in _falsifies)
        # differs at the two ends.
        lo, hi = stats.order_band(s.size, H5_BOUND_PCTL / 100.0)
        lo, hi = max(lo, 0), min(hi, s.size - 1)
        band[n] = (float(s[lo]), float(s[hi]))
        fragile[n] = _falsifies(band[n][0]) != _falsifies(band[n][1])

    # pr:1591-1592, ties by RD-B9. A NaN bound or Δρ̂ (an undefined comparison) meets neither.
    if any(_falsifies(bound[n]) for n in CONTROLS):
        verdict: Verdict = "falsified"
    elif all(_clears(delta[n], bound[n]) for n in CONTROLS):
        verdict = "pass"
    else:
        verdict = "not_supported"
    return H5Result(
        delta_rho=MappingProxyType(delta),
        bound=MappingProxyType(bound),
        dropped=MappingProxyType(dropped),
        discarded_replicates=MappingProxyType({n: b - len(kept[n]) for n in CONTROLS}),
        band=MappingProxyType(band),
        mc_fragile=MappingProxyType(fragile),
        verdict=verdict,
    )


def deciding_controls(result: H5Result) -> tuple[str, ...]:
    """The controls whose comparison decided an H5 that did not pass, in ``CONTROLS`` order: those
    that falsify it (bound <= 0) when it is falsified, else those not beaten (pr:1591-1592; the
    verdict's own predicates). Empty on a pass. The scorecard names them under tree row 4."""
    if result.verdict == "falsified":
        return tuple(n for n in CONTROLS if _falsifies(result.bound[n]))
    if result.verdict == "not_supported":
        return tuple(n for n in CONTROLS if not _clears(result.delta_rho[n], result.bound[n]))
    return ()


# --------------------------------------------------------------------------- global gate


def disattenuate(rho_obs: float, r_bar: float) -> tuple[float | None, float | None, bool]:
    """``(R̂, ρ_dis, flagged)`` from the mean split-half Spearman r̄ (pr:1904-1908; B T13).

    R̂ = 2r̄/(1 + r̄) (``stats.spearman_brown``); R̂ <= 0 is "not estimable": ``(None, None,
    False)``. Otherwise ρ_dis = ρ_obs/√R̂, reported as is, and flagged iff |ρ_dis| > 1. A NaN
    ρ_obs gives a NaN ρ_dis, unflagged. RD-B9: both are "> θ", so a tie (R̂ at 0, |ρ_dis| at 1)
    does not count: an R̂ within 1e-9 of 0 is not estimable, a |ρ_dis| within 1e-9 of 1 is not
    flagged.
    """
    r_hat = stats.spearman_brown(r_bar)
    if not stats.above(r_hat, 0.0):
        return None, None, False
    rho_dis = rho_obs / math.sqrt(r_hat)
    return r_hat, rho_dis, stats.above(abs(rho_dis), 1.0)


def global_gate(cells: Sequence[CellInput]) -> GlobalGate:
    """The global Spearman over every complete grid cell and its disattenuated companion.

    RD-B4: incomplete cells are dropped. Passes at ρ_global >= 0.7 (RD-B9: a tie at 0.7 passes;
    an undefined ρ_global does not). R̂ uses the 30 pinned
    ``stats.SPLITS``; a split with an undefined half-grid Spearman (a constant half, e.g. every
    half-d ±inf) is discarded and counted, and with no split left R̂ is not estimable. Draws
    nothing.
    """
    full = [c for dom in _layout(cells) for c in dom.cells]
    rho = stats.spearman([c.mu for c in full], [c.benefit.d for c in full])
    # acc(r), each run's mean over its probe seeds, as benefit computes it (exact on agreeing
    # seeds, X10b); half_d is cell_d on the half (X10c).
    per_run = [(stats.arm_mean(c.runs.acc_p), stats.arm_mean(c.runs.acc_s)) for c in full]
    split_r: list[float] = []
    for a_p, a_s, b_p, b_s in stats.SPLITS:
        half_a = [stats.half_d(p[list(a_p)], s[list(a_s)]) for p, s in per_run]
        half_b = [stats.half_d(p[list(b_p)], s[list(b_s)]) for p, s in per_run]
        r = stats.spearman(half_a, half_b)
        if not math.isnan(r):  # else: undefined, discarded and counted (spearman_brown refuses)
            split_r.append(r)
    if split_r:
        r_hat, rho_dis, flagged = disattenuate(rho, math.fsum(split_r) / len(split_r))
    else:
        r_hat, rho_dis, flagged = None, None, False
    return GlobalGate(
        rho_global=rho,
        passed=stats.at_least(rho, GLOBAL_RHO),
        r_hat=r_hat,
        rho_dis=rho_dis,
        flagged=flagged,
        discarded_splits=len(stats.SPLITS) - len(split_r),
    )


# --------------------------------------------------------------------------- frac_unstable_eq


def frac_eq(cells: Sequence[CellInput], *, b: int = B_MAIN) -> FracEq:
    """RD-B8: ``frac_unstable_eq``'s per-domain Spearman with d and the pooled value, each with a
    percentile 95% CI from ``analysis_rng(7)`` in RD-B2's order. No threshold, no verdict.

    The pooled weights are the complete cells used (9/6/9 on the full grid; RD-B4), the resampled
    cells in a replicate. A replicate in which a statistic is undefined is left out of that
    statistic's CI and counted in ``discarded``.
    """
    # RD-B8: the readout as filed in predictions-v1.csv, its Spearman with d and a CI; nothing
    # here compares it with a threshold or returns a verdict.
    layout = _layout(cells)
    b = _b(b)
    fe = {c.cell_id: _filed(c, _FRAC_EQ) for dom in layout for c in dom.cells}

    def rhos(copies_by_dom: Mapping[str, Sequence[tuple[CellInput, float]]]):
        rho, w = {}, {}
        for dom, copies in copies_by_dom.items():
            rho[dom] = stats.spearman([fe[c.cell_id] for c, _ in copies], [d for _, d in copies])
            w[dom] = len(copies)
        return rho, stats.pooled(rho, w)

    rho, pooled = rhos({dom.name: [(c, c.benefit.d) for c in dom.cells] for dom in layout})

    rng = stats.analysis_rng(AID["frac_eq"])
    keys = (*rho, "pooled")
    kept: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(b):  # replicates outermost (RD-B2)
        rep = _replicate(rng, layout)
        r, p = rhos({dom: [(x.cell, x.d) for x in copies] for dom, copies in rep.items()})
        for k, v in (*r.items(), ("pooled", p)):
            if not math.isnan(v):
                kept[k].append(v)
    ci = {
        k: (stats.pctl(v, CI_PCTL[0]), stats.pctl(v, CI_PCTL[1])) if v else (math.nan, math.nan)
        for k, v in kept.items()
    }
    return FracEq(
        rho=MappingProxyType(rho),
        pooled=pooled,
        ci=MappingProxyType(ci),
        discarded=MappingProxyType({k: b - len(v) for k, v in kept.items()}),
    )
