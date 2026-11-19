"""The confirmatory tests H1 and H2: the study's headline verdicts (plan Task 13).

Spec: prereg §5 (H1 pr:756-780, H2 pr:965-999) and §10.6 (pr:1850-1912); digest B R13-R20,
G1-G4 (RD-B1-RD-B4), G17 and §6 T3, T7, T8, T10, T17; the controller rulings §2; and the parked
controller ruling that H2 counts its resolvable cells as ``sum(c.benefit.resolvable)``.

The confirmatory family is exactly {H1, H2}, with no alpha spending, and the abstract claims a
positive result only if both pass (pr:1933-1944). Everything here is a function of
:class:`benefit.CellInput` rows (one per grid cell, built once by ``benefit.cell_inputs``), and
every statistic goes through ``stats``' primitives: Spearman, the pooling, the cell resample, the
stratified BA, the percentiles and the order-statistic band each have exactly one implementation
(X0.2), and this module only sequences them.

H1: does μ rank the benefit within each domain?
-----------------------------------------------
Per domain, ρ_dom = Spearman(μ, d) over the domain's cells, μ the filed unstable-mode count and d
the per-cell effect size. ρ_pooled = (9·ρ_TS + 6·ρ_AU + 9·ρ_TAB)/24 (pr:1892), the weights being
the cells each domain uses. Its 95% percentile CI comes from a nested cluster bootstrap on
``analysis_rng(2)``: datasets are resampled within each domain (a dataset's backbone triplet moves
together, because its cells share data and are not independent), and inside each cell the
training seeds, with each resampled run's probe seeds nested (RD-B3, through
``stats.resample_cell``).

* **Pass** iff ρ_dom >= 0.5 in at least 2 of the 3 domains AND the pooled lower bound is > 0.
* **Falsified** iff the pooled lower bound is <= 0, OR ρ_dom <= 0 in at least 2 domains.
* **Not supported** otherwise. The two clauses cannot both hold (pass needs two domains >= 0.5,
  which leaves at most one <= 0, and a lower bound > 0).

An **undefined** Spearman (a constant μ or d over a domain's cells, or fewer than 2 cells) drops
that domain and renormalizes the weights, in every replicate and in the full-data point alike
(pr:764-780, G17): one ``stats.pooled`` serves both, so the point is a point of its own CI. On the
full data an undefined domain meets neither "2 of 3" clause; with no defined domain at all, the
pooled point is undefined and H1 is *not supported*. A replicate whose pooled value is undefined
is discarded and counted (``dropped_replicates``); the percentiles are over the rest.

**RD-B4 (incomplete cells).** A cell with an incomplete seed set has no d as defined (n_P = 3 and
n_S = 5 are pinned), so it is dropped from every rank statistic before anything else happens: from
ρ_dom, from the weights (which count the cells used), and from the bootstrap, where it is never
resampled and so consumes no draw. The cell is listed in ``incomplete``; its partial Δ and d are
in ``benefit.csv``. Dropping it first means the datasets a domain resamples are those with at
least one complete cell, so adding an incomplete cell, to a dataset or as a dataset of its own,
leaves every other cell's draws unchanged (I14). **In a bootstrap replicate each domain's weight
is the number of complete cells that replicate resampled for it** (R-T13a), a duplicated
dataset's cells counted twice: the statistic's own weight rule, applied to the resampled data.
On a complete grid that is always 9/6/9; with an incomplete cell it moves with the datasets
drawn.

**RD-B2 (the draw order).** The prereg pins the stream, B and "replicates outermost, domains TS,
audio, tabular", but not the draws inside a replicate, and on a synthetic grid two honest orders
put H1's lower bound on opposite sides of 0 (digest B G2). So it is pinned here, before any grid
data exist: in each replicate, each domain in ``DOMAIN_ORDER`` draws
``pick = integers(0, n_ds, n_ds)`` over its datasets in byte order; then, for each copy in pick
order, each of that dataset's cells in b1, b2, b3 order is resampled by one
``stats.resample_cell`` call. A dataset drawn twice gets independent seed resamples (pr:1885),
and a duplicated cell enters the replicate's Spearman twice (tied in μ, average ranks).

**The MC band (RD-B2, report only).** ``band`` is ``stats.order_band(n, 0.025)`` over the n kept
replicates: the sorted ranks between which the 2.5% order statistic would fall in 95% of streams.
``mc_fragile`` is True iff the sorted replicates at those two ranks fall on opposite sides of the
decision (here ``> 0``), i.e. another stream could put the lower bound on the other side of 0. It
is never decided on.

:func:`h1_leverage` reports each ρ_dom's leave-one-dataset-out range (pr:1896-1901); it draws
nothing. In audio (2 datasets) dropping one leaves 3 cells, so its values lie in {-1, -1/2, 1/2,
1} when no ties occur: reported, not interpreted.

H2: does θ* predict the sign of the benefit?
--------------------------------------------
A cell is predicted positive iff its ``frac_unstable`` >= θ*_dom, filed in ``predictions-v1.csv``
as ``h2_predicted_positive`` and never recomputed (pr:965-967): this module reads that column as
filed. Per domain, over its **sign-resolvable** cells only, the balanced accuracy
½·(TPR + TNR) has "benefit > 0" (Δ > 0) as the positive class, and its 95% percentile CI comes
from a stratified bootstrap on ``analysis_rng(3)``.

* **Resolvable** means the hybrid interval excludes 0 strictly: ``CellBenefit.resolvable``. It is
  never read from ``label``: a T4-like cell (label ``"ok"``, a percentile CI excluding 0, a hybrid
  interval containing it) is ``"ok"`` and not resolvable (parked controller ruling). An
  incomplete cell is never resolvable and stays in the denominator (pr:1813-1815).
* **One-sided exclusion** (pr:974-980): a domain whose filed predictions over all of its grid
  cells, resolvable or not, are one class is excluded as untestable (``"one_sided"``). Gate 3
  can see that before any grid run; on the filed grid it never fires (B T17).
* **Edge rule** (pr:972-973): a domain whose resolvable cells are all one *true* sign (or that has
  none) has an undefined BA and is excluded (``"edge"``).
* **Scored**: not excluded and >= 6 resolvable cells. A scored domain whose resolvable cells
  carry one predicted class is "scored as filed: balanced accuracy 0.5, CI {0.5}" (pr:980-983).
  That needs no special case: under RD-B1's true-class strata every replicate's BA* is then 0.5.
* **The verdict**, the first that applies (pr:986-999): **underpowered** if fewer than 12 cells
  are resolvable (absolute, also after a drop) or fewer than 2 domains are scored; **falsified**
  if the CI's lower bound is <= 0.5 in at least 2 scored domains; **pass** if every scored domain
  has BA >= 0.75; else **not supported**. The order matters: B T3's domain has BA = 0.75 and a
  lower bound of 0.375, so it meets the pass threshold and counts toward falsification at once.
  An excluded domain counts toward neither side, but its resolvable cells count toward the 12.

**RD-B1 (the strata).** "Positives and negatives resampled separately" (pr:1911) resamples the
*true* classes: that sentence's own positive class, the only reading under which TPR* and TNR*
are always defined, and the only one under which "CI {0.5}" is computable (``stats.stratified_ba``
implements it). **RD-B2 for id 3:** in each replicate, every domain whose BA is defined (not
excluded, both strata non-empty) draws, in ``DOMAIN_ORDER``, **scored or not**: its positives with
``integers(0, n, n)``, then its negatives, each in ``cell_id`` order (one ``stratified_ba`` call
with b = 1 per domain and replicate). An unscored domain still drawing keeps a later domain's
indices independent of how many cells some other domain resolved (I11). ``band`` and
``mc_fragile`` report the 2.5% band per scored domain, against the decision ``<= 0.5``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import numpy as np

from jepa_mu.analysis import stats
from jepa_mu.analysis.benefit import CellInput
from jepa_mu.analysis.frozen import (
    AID,
    B_MAIN,
    DOMAIN_ORDER,
    H1_RHO_DOM,
    H2_BA,
    H2_FALSIFY_LB,
    H2_MIN_RESOLVABLE,
    H2_MIN_SCORED,
)

H1Verdict = Literal["pass", "falsified", "not_supported"]
H2Verdict = Literal["underpowered", "falsified", "pass", "not_supported"]

_MIN_DOMAINS = 2  # "at least 2 of the 3 domains" (H1, pr:756-760); "fewer than 2 scored" (H2)
_Q_LO = 0.025  # the lower bound's quantile, as a fraction (order_band); pctl takes 2.5


# --------------------------------------------------------------------------- results


@dataclass(frozen=True)
class H1Result:
    """H1's verdict and what it rests on (module docstring). NaN where undefined."""

    rho_dom: Mapping[str, float]  # every domain in DOMAIN_ORDER; NaN = undefined
    rho_pooled: float
    ci: tuple[float, float]  # percentile 95%, analysis id 2, over the kept replicates
    verdict: H1Verdict
    undefined: tuple[str, ...]  # domains whose full-data ρ is undefined, in DOMAIN_ORDER
    dropped_replicates: int  # replicates with no defined domain, discarded
    incomplete: tuple[str, ...]  # RD-B4: cell ids dropped from the ranks, byte order
    band: tuple[int, int]  # RD-B2: order_band at 2.5% over the kept replicates, report only
    mc_fragile: bool  # RD-B2: the band straddles the lower bound's decision (> 0), report only


@dataclass(frozen=True)
class H2Result:
    """H2's verdict and what it rests on (module docstring).

    ``ba`` and ``ci`` hold every domain whose BA is defined (it drew), scored or not; an excluded
    domain is in ``excluded`` with its reason (``"one_sided"`` or ``"edge"``) and in neither.
    """

    ba: Mapping[str, float]
    ci: Mapping[str, tuple[float, float]]  # percentile 95%, analysis id 3
    scored: tuple[str, ...]  # DOMAIN_ORDER
    excluded: Mapping[str, str]
    n_resolvable: int  # over every cell, excluded domains included (parked ruling: `resolvable`)
    verdict: H2Verdict
    band: tuple[int, int]  # RD-B2: order_band(b, 0.025), report only
    mc_fragile: Mapping[str, bool]  # RD-B2, per scored domain: the band straddles "<= 0.5"


# --------------------------------------------------------------------------- shared helpers


def _replicates(b: object) -> int:
    if isinstance(b, bool) or not isinstance(b, (int, np.integer)) or b < 1:
        raise ValueError(f"b must be an int >= 1, got {b!r}")
    return int(b)


def _checked(cells: Sequence[CellInput]) -> list[CellInput]:
    """``cells`` as a list, refusing a non-``CellInput``, a domain outside ``DOMAIN_ORDER`` (an
    anchor is never a grid cell) and a cell given twice."""
    seen: set[str] = set()
    out = []
    for c in cells:
        if not isinstance(c, CellInput):
            raise TypeError(f"expected benefit.CellInput, got {type(c).__name__}")
        if c.domain not in DOMAIN_ORDER:
            raise ValueError(f"{c.cell_id}: domain {c.domain!r} is not one of {DOMAIN_ORDER}")
        if c.cell_id in seen:
            raise ValueError(f"{c.cell_id}: given twice")
        seen.add(c.cell_id)
        out.append(c)
    return out


def _by_id(cells: Sequence[CellInput]) -> list[CellInput]:
    return sorted(cells, key=lambda c: c.cell_id.encode())


def _ranks_and_band(
    reps: np.ndarray, decide: Callable[[float], bool]
) -> tuple[tuple[float, float], tuple[int, int], bool]:
    """The percentile 95% CI of ``reps`` (all defined), the RD-B2 band at 2.5% and the MC flag.

    The flag is True iff the sorted replicates at the band's two ranks (0-based, clipped to the
    array) give different answers to ``decide``, the lower bound's decision: another stream could
    then put the bound on its other side. Equal answers at both ends, including a degenerate
    distribution sitting exactly on the threshold, cannot flip. Report only.
    """
    ci = (stats.pctl(reps, 2.5), stats.pctl(reps, 97.5))
    band = stats.order_band(reps.size, _Q_LO)
    s = np.sort(reps)
    lo, hi = (min(max(k, 0), s.size - 1) for k in band)
    return ci, band, decide(float(s[lo])) != decide(float(s[hi]))


# --------------------------------------------------------------------------- H1


def _usable(cells: Sequence[CellInput]) -> tuple[list[CellInput], tuple[str, ...]]:
    """RD-B4: ``(complete cells, incomplete cell ids in byte order)``. The rank statistics use
    the complete cells only; an incomplete one is dropped before any draw."""
    used, incomplete = [], []
    for c in cells:
        if not c.benefit.complete:
            incomplete.append(c.cell_id)
            continue
        if c.runs is None or not c.runs.complete:
            raise ValueError(f"{c.cell_id}: a complete benefit needs its complete runs")
        used.append(c)
    return used, tuple(sorted(incomplete, key=str.encode))


def _clusters(used: Sequence[CellInput]) -> dict[str, list[tuple[CellInput, ...]]]:
    """Per domain, its datasets in byte order (those with a complete cell, RD-B4), each its
    complete cells in backbone order: the resampling units of RD-B2."""
    by_ds: dict[str, dict[str, list[CellInput]]] = {dom: defaultdict(list) for dom in DOMAIN_ORDER}
    for c in used:
        by_ds[c.domain][c.dataset].append(c)
    return {
        dom: [
            tuple(sorted(by_ds[dom][ds], key=lambda c: c.backbone.encode()))
            for ds in sorted(by_ds[dom], key=str.encode)
        ]
        for dom in DOMAIN_ORDER
    }


def _rho(cells: Sequence[CellInput]) -> float:
    """Spearman(μ, d) over ``cells``; NaN (undefined) for a constant column or < 2 cells."""
    return stats.spearman([c.mu for c in cells], [c.benefit.d for c in cells])


def _replicate_rho(
    rng: np.random.Generator, clusters: Sequence[tuple[CellInput, ...]]
) -> tuple[float, int]:
    """One replicate of one domain: ``(ρ*, cells used)`` (RD-B2, RD-B3).

    ``pick`` resamples the datasets; each copy's cells are resampled in backbone order, and each
    resampled cell's d* is the cell's d on its resampled runs (``stats.pooled_sd`` and
    ``stats.cohen_d``, as ``benefit`` computes d; a zero s* gives ±inf, G10).
    """
    n = len(clusters)
    pick = rng.integers(0, n, n)
    mus, run_p, run_s = [], [], []
    for k in pick:
        for c in clusters[k]:
            rep = stats.resample_cell(rng, c.runs)
            mus.append(c.mu)
            run_p.append(rep.acc_p.mean(axis=1))
            run_s.append(rep.acc_s.mean(axis=1))
    p, s = np.array(run_p), np.array(run_s)
    d_star = stats.cohen_d(p.mean(axis=1) - s.mean(axis=1), stats.pooled_sd(p, s))
    return stats.spearman(mus, d_star), len(mus)


def _h1_verdict(rho_dom: Mapping[str, float], rho_pooled: float, lower: float) -> H1Verdict:
    """pr:756-780. An undefined domain counts toward neither clause; a NaN lower bound (every
    replicate dropped) meets neither ``> 0`` nor ``<= 0``."""
    if math.isnan(rho_pooled):
        return "not_supported"  # no defined domain at all (pr:778-780)
    defined = [r for r in rho_dom.values() if not math.isnan(r)]
    if sum(r >= H1_RHO_DOM for r in defined) >= _MIN_DOMAINS and lower > 0:
        return "pass"
    if lower <= 0 or sum(r <= 0 for r in defined) >= _MIN_DOMAINS:
        return "falsified"
    return "not_supported"


def h1(cells: Sequence[CellInput], *, b: int = B_MAIN) -> H1Result:
    """H1 on the grid cells ``cells`` (module docstring), ``b`` replicates on ``analysis_rng(2)``.

    ``cells`` are ``benefit.cell_inputs`` rows: every domain present uses its own cells (21 after
    a gate-3 drop, pr:1850-1853). A domain with no cell in ``cells`` is undefined.
    """
    cells = _checked(cells)
    b = _replicates(b)
    # RD-B4: incomplete cells are dropped from every rank statistic, before any draw (I14).
    used, incomplete = _usable(cells)
    clusters = _clusters(used)
    dom_cells = {dom: [c for cl in clusters[dom] for c in cl] for dom in DOMAIN_ORDER}
    rho_dom = {dom: _rho(dom_cells[dom]) for dom in DOMAIN_ORDER}
    # G17: the one pooled() of the point and of every replicate; RD-B4: weights = cells used.
    rho_pooled = stats.pooled(rho_dom, {dom: len(dom_cells[dom]) for dom in DOMAIN_ORDER})

    rng = stats.analysis_rng(AID["h1"])
    reps = np.empty(b)
    for r in range(b):  # replicates outermost (pr:1879-1881)
        rhos: dict[str, float] = {}
        weights: dict[str, int] = {}
        for dom in DOMAIN_ORDER:  # RD-B2: TS, audio, tab; every domain with a dataset draws
            if clusters[dom]:
                # RD-B4: the weight is the complete cells this replicate resampled for dom.
                rhos[dom], weights[dom] = _replicate_rho(rng, clusters[dom])
            else:
                rhos[dom], weights[dom] = math.nan, 0
        reps[r] = stats.pooled(rhos, weights)  # an undefined domain: dropped + renormalized
    kept = reps[~np.isnan(reps)]
    if kept.size:
        ci, band, fragile = _ranks_and_band(kept, lambda x: x > 0)
    else:  # no replicate has a defined domain: no CI, nothing to be fragile about
        ci, band, fragile = (math.nan, math.nan), stats.order_band(b, _Q_LO), False
    return H1Result(
        rho_dom=MappingProxyType(rho_dom),
        rho_pooled=rho_pooled,
        ci=ci,
        verdict=_h1_verdict(rho_dom, rho_pooled, ci[0]),
        undefined=tuple(dom for dom in DOMAIN_ORDER if math.isnan(rho_dom[dom])),
        dropped_replicates=b - int(kept.size),
        incomplete=incomplete,
        band=band,
        mc_fragile=fragile,
    )


def h1_leverage(cells: Sequence[CellInput]) -> Mapping[str, tuple[float, float]]:
    """Each ρ_dom's leave-one-dataset-out ``(min, max)`` (pr:1896-1901; report only, no draws).

    Over the domain's complete cells (RD-B4): drop each dataset's backbone triplet in turn and
    take the Spearman of the rest. Undefined leave-one-out values are left out; a domain with no
    defined one (fewer than 2 datasets, say) gets ``(nan, nan)``. Keys: every domain in
    ``DOMAIN_ORDER``.
    """
    used, _ = _usable(_checked(cells))
    out = {}
    for dom, clusters in _clusters(used).items():
        vals = [
            _rho([c for j, cl in enumerate(clusters) if j != i for c in cl])
            for i in range(len(clusters))
        ]
        vals = [v for v in vals if not math.isnan(v)]
        out[dom] = (min(vals), max(vals)) if vals else (math.nan, math.nan)
    return MappingProxyType(out)


# --------------------------------------------------------------------------- H2


def _predicted(c: CellInput) -> bool:
    """The filed H2 class (pr:965-967), read as filed and never recomputed from θ*."""
    v = c.row["h2_predicted_positive"]
    if v not in ("true", "false"):
        raise ValueError(f"{c.cell_id}: h2_predicted_positive {v!r} is not a filed class")
    return v == "true"


def _true_sign(c: CellInput) -> bool:
    """A resolvable cell's true class, "benefit > 0" (Δ > 0), checked against its own hybrid
    interval, which excludes 0 on that side."""
    lo, hi = c.benefit.delta_hybrid
    pos = c.benefit.delta > 0
    if not (lo > 0 if pos else hi < 0):
        raise ValueError(
            f"{c.cell_id}: resolvable with Δ = {c.benefit.delta!r} but hybrid ({lo!r}, {hi!r})"
        )
    return pos


def _h2_verdict(
    n_resolvable: int, scored: Sequence[str], ba: Mapping[str, float], ci: Mapping
) -> H2Verdict:
    """pr:986-999, checked in this order, the first that applies reported."""
    if n_resolvable < H2_MIN_RESOLVABLE or len(scored) < _MIN_DOMAINS:
        return "underpowered"
    if sum(ci[dom][0] <= H2_FALSIFY_LB for dom in scored) >= _MIN_DOMAINS:
        return "falsified"
    if all(ba[dom] >= H2_BA for dom in scored):
        return "pass"
    return "not_supported"


def h2(cells: Sequence[CellInput], *, b: int = B_MAIN) -> H2Result:
    """H2 on the grid cells ``cells`` (module docstring), ``b`` replicates on ``analysis_rng(3)``.

    ``cells`` are every post-G3 grid cell (``benefit.cell_inputs``): the one-sided check runs over
    all of a domain's cells and the 12 counts every resolvable cell. A domain with no cell in
    ``cells`` takes no part (it is neither scored nor excluded).
    """
    cells = _checked(cells)
    b = _replicates(b)
    # Parked controller ruling: the sign-resolvable predicate, never `label` (B finding 7).
    n_resolvable = sum(c.benefit.resolvable for c in cells)

    excluded: dict[str, str] = {}
    strata: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # dom -> (pred, truth), cell_id order
    n_res: dict[str, int] = {}
    for dom in DOMAIN_ORDER:
        grid = _by_id([c for c in cells if c.domain == dom])
        if not grid:
            continue
        preds = [_predicted(c) for c in grid]  # all grid cells, resolvable or not (pr:974-980)
        res = [c for c in grid if c.benefit.resolvable]
        n_res[dom] = len(res)
        if all(preds) or not any(preds):
            excluded[dom] = "one_sided"
            continue
        truth = [_true_sign(c) for c in res]
        if all(truth) or not any(truth):  # the edge rule: BA undefined (pr:972-973)
            excluded[dom] = "edge"
            continue
        strata[dom] = (np.array([_predicted(c) for c in res]), np.array(truth))

    ba = {dom: stats.balanced_accuracy(*st) for dom, st in strata.items()}
    rng = stats.analysis_rng(AID["h2"])
    reps = {dom: np.empty(b) for dom in strata}
    for r in range(b):  # replicates outermost
        # RD-B2: every domain whose BA is defined draws, scored or not, in DOMAIN_ORDER.
        # RD-B1: stratified on the true classes, positives then negatives (stats.stratified_ba).
        for dom, st in strata.items():
            reps[dom][r] = stats.stratified_ba(rng, *st, 1)[0]
    scored = tuple(dom for dom in strata if n_res[dom] >= H2_MIN_SCORED)
    ci, fragile = {}, {}
    band = stats.order_band(b, _Q_LO)
    for dom in strata:
        ci[dom], _, flag = _ranks_and_band(reps[dom], lambda x: x <= H2_FALSIFY_LB)
        if dom in scored:
            fragile[dom] = flag
    return H2Result(
        ba=MappingProxyType(ba),
        ci=MappingProxyType(ci),
        scored=scored,
        excluded=MappingProxyType(excluded),
        n_resolvable=n_resolvable,
        verdict=_h2_verdict(n_resolvable, scored, ba, ci),
        band=band,
        mc_fragile=MappingProxyType(fragile),
    )
