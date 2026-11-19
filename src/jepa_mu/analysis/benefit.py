"""The per-cell benefit, its hybrid interval, Δ_fix, and the attentive and kNN context (plan Task 11).

Spec: prereg §10.4 (the benefit metric), §10.3 (kNN, the attentive delta), pr:2006-2008 (Δ_fix);
digest B R4-R8, R29, G4 (RD-B4), G5 (RD-B5), G9, G10, C9 and §6 T4, T6; digest C G-2 (RD-C2);
digest A §1 item 6 and G-A3 (RD-A3); 04:842 (flagged cells stay in); 04 §7.8 (the exports).

What a cell's benefit is
------------------------
A cell is one (dataset, backbone). It has 3 Arm P (JEPA) runs and 5 Arm S (supervised) runs, and
each run is read by 3 linear-probe seeds. ``acc(r)`` is the mean over its probe seeds of run r's
test top-1, in **points** (100 x the fraction ``results.csv`` stores). Then (pr:1782-1789)::

    Δ = mean_P acc - mean_S acc            (no seed is ever dropped)
    s_pooled = sqrt(((n_P - 1) s_P² + (n_S - 1) s_S²) / (n_P + n_S - 2))
    d = Δ / s_pooled,   J·d with Hedges' exact J(6) = 0.8686 as a sensitivity column

where s_P, s_S are the sample SDs (ddof=1) of the per-run accuracies. d is what H1-H5 rank.

Two intervals, on purpose
-------------------------
* **The percentile CIs** for Δ and d come from the two-stage cluster bootstrap of analysis id 1
  (B = 10,000): resample the training seeds per arm, then each resampled run's probe seeds, with
  the one pinned draw order of ``stats.resample_cell`` (RD-B2, RD-B3). The stream is
  ``analysis_rng(1, position)``, the cell's row in ``results/cells.csv`` (pr:1874), so a cell's CI
  does not depend on which other cells exist or in what order they are computed.
* **Sign-resolvability** uses a different interval (pr:1793-1805). A percentile bootstrap over 3
  and 5 runs treats the observed runs as the whole population and uses normal quantiles where a t
  with about 4 df is honest; in the closure register's simulation it called a true-zero cell
  resolvable 13.5-15.9% of the time. So the bootstrap supplies only a **standard error**: per arm,
  the variance (ddof=1) of the bootstrap arm means, rescaled by n/(n - 1); SE is the root of their
  sum. The **hybrid interval** is Δ ± t₀.₉₇₅,df · SE with the Welch df on the per-run means, and
  a cell is resolvable iff it excludes 0 *strictly*. In test cell T4 the percentile CI excludes 0
  and the hybrid does not (digest B finding 7): code that tested the percentile CI would get H2
  silently wrong, so resolvability is read from :attr:`CellBenefit.resolvable` only.

Labels
------
``label`` says whether the numbers *exist*; ``resolvable`` is the sign call.

* ``"ok"``: a complete cell (3 P and 5 S runs) with a defined hybrid interval.
* ``"incomplete"`` (**RD-B4**): a run failed and could not be completed. d is defined with
  n_P = 3 and n_S = 5 pinned, so such a cell has no d as defined: it gets its *partial* Δ and d
  (from the runs it has, with s_pooled from sums of squares, G10), every CI and bootstrap
  variance NaN, and **it draws nothing**. It is never resolvable and stays in H2's denominator
  (pr:1813); the rank statistics drop it (``confirm``, ``secondary``, ``robustness``, and
  :func:`knn_rho` here). Drawing nothing matters: a cell that consumed draws would shift nobody
  else's (each cell has its own stream), but a CI over 2 P runs would be a different estimand.
* ``"unresolvable"`` (G10): a complete cell whose hybrid interval is undefined, because SE = 0 or
  the Welch df is (both per-run SDs 0). It is not resolvable, and the label says why.

v-bar for H3 (**RD-B5**)
------------------------
H3 needs "the mean within-cell seed variance of d". Two readings differ by a factor of about 3.4
in cell T4 and flip H3 on a synthetic grid (digest B G5). The filed one is
``v_bar = var_delta_boot / s_pooled²``: the sampling noise of the cell mean, on the d scale.
``var_d_boot`` = Var*(d*) is filed too, but not used: d* = Δ*/s*, and s* has only 6 df, so
Var*(d*) also absorbs the denominator's heavy-tailed noise. Both are ddof=1 over the B replicates.
``secondary`` holds v-bar at this full-data value inside its own replicates.

Context that never feeds a verdict
----------------------------------
* **The degenerate flag, per cell (RD-A3).** The retrieval audit flags *runs*; a cell is flagged
  iff at least 1 of its 3 Arm P primaries is, and k/3 is reported as ``flagged_k``. The flag is
  for interpretation only: **flagged cells stay in every statistic** (04:842), because a collapsed
  representation is exactly what low μ predicts.
* **Δ_fix (RD-C2)** = Arm P seed 0 at H_fix minus the mean of the 5 Arm S primaries, a point
  estimate (n_P = 1 has no seed CI). A seed 0 that diverged has no ``hfix.pt``, so its hfix rows
  are empty (``note=hfix_diverged``) and Δ_fix is None, reported as missing.
* **kNN d (G9)**: for k in (10, 20, 200), d computed from the one kNN accuracy per run, and its
  within-domain Spearman against the linear d (:func:`knn_rho`). "Ranks only" (pr:1752).
* **The attentive delta (G9)**: per domain, the mean over its cells of (attentive - linear) at
  the P seed-0 primary, with the probe's parameter count (pr:1755-1761).

These three are **point estimates and draw nothing**: no analysis id exists for their CIs, and
drawing randomness without a frozen id is what pr:1858-1859 forbids.

Inputs and outputs
------------------
``results`` is what ``results_io.read_results`` returns (every status kept: the analysis never
filters on status). μ is the filed ``unstable_count`` from ``predictions-v1.csv`` (pr:1890), read
through ``frozen.load_predictions``; ``cells.csv`` supplies the positions and ``in_grid``.
:func:`benefit_table` and :func:`grid_table` build ``benefit.csv`` and ``grid.csv`` (04 §7.8): they
are derived exports, regenerated on every scorecard run and never read back (C9). Their cells are
Python scalars (None or NaN for missing), to be written with ``utils.log.format_cell``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, NamedTuple

import numpy as np
from scipy import stats as _sps

from jepa_mu.analysis import stats
from jepa_mu.analysis.frozen import AID, B_MAIN, DOMAIN_ORDER
from jepa_mu.analysis.results_io import CHECKPOINTS, ENDPOINTS
from jepa_mu.analysis.stats import N_P, N_S, CellRuns
from jepa_mu.eval.protocol import KNN_KS, PROBE_SEEDS

Label = Literal["ok", "incomplete", "unresolvable"]

POINTS = 100.0  # results.csv stores fractions; Δ and d are in percentage points (pr:1784)
_ARMS = ("jepa", "sup")  # the two arms Δ compares; Arm R is a floor and never enters it
_ARM_ORDER = ("jepa", "sup", "rand")
_PROBED = ("linear", "attentive")  # endpoints read by 3 probe seeds
_SEED_CELLS = tuple(str(s) for s in PROBE_SEEDS)
_NAN2 = (math.nan, math.nan)
_CELL_ROLES = ("primary", "alternate")  # predictions rows a grid cell can be (G3 may swap one in)


# --------------------------------------------------------------------------- result types


@dataclass(frozen=True)
class CellBenefit:
    """One cell's benefit (module docstring). Points throughout; NaN where undefined."""

    cell_id: str
    complete: bool
    label: Label
    delta: float
    s_p: float
    s_s: float
    s_pooled: float
    d: float
    jd: float  # J(n_P + n_S - 2) · d, the Hedges sensitivity column
    delta_ci: tuple[float, float]  # percentile 95%, analysis id 1
    d_ci: tuple[float, float]
    delta_se: float  # the hybrid's SE, df and bounds (pr:1793-1805; benefit.csv columns)
    delta_df: float
    delta_hybrid: tuple[float, float]
    resolvable: bool  # the hybrid excludes 0 strictly; never the percentile CI
    var_d_boot: float  # Var*(d*), ddof=1; filed, not used (RD-B5)
    var_delta_boot: float  # Var*(Δ*), ddof=1
    v_bar: float  # RD-B5: v_bar = var_delta_boot / s_pooled²
    flagged_k: int  # RD-A3: Arm P primaries flagged degenerate, 0..3
    delta_fix: float | None  # RD-C2: None when seed 0's hfix is missing
    knn_d: Mapping[int, float]  # G9: point estimates only, keyed by k


@dataclass(frozen=True)
class CellInput:
    """Everything the hypothesis code needs about one grid cell, joined once."""

    cell_id: str
    domain: str
    dataset: str
    backbone: str
    position: int  # the row index in results/cells.csv (pr:2071-2074, RD-D5)
    mu: float  # predictions-v1.csv ``unstable_count`` as filed (pr:1890)
    runs: CellRuns | None  # None when an arm has no run at all
    benefit: CellBenefit
    row: Mapping[str, str]  # the cell's predictions-v1.csv row (θ*, the H2 class, controls)


@dataclass(frozen=True)
class AttentiveDelta:
    """One domain's attentive-minus-linear delta at the P seed-0 primaries (pr:1755-1761)."""

    domain: str
    delta: float  # points
    n_cells: int
    n_params: Mapping[str, int]  # cell_id -> the attentive probe's parameter count


class Hybrid(NamedTuple):
    """The hybrid interval of pr:1793-1805. ``defined`` is False when SE = 0 or df is NaN."""

    se: float
    df: float
    lo: float
    hi: float
    defined: bool
    resolvable: bool


class _Point(NamedTuple):
    delta: float
    s_p: float
    s_s: float
    s_pooled: float
    d: float
    jd: float


# --------------------------------------------------------------------------- small checks


def _int_in(x: object, lo: int, hi: float, what: str) -> int:
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or not lo <= x <= hi:
        raise ValueError(f"{what} must be an int in [{lo}, {hi}], got {x!r}")
    return int(x)


def _position(cell: str, cell_id: str) -> int:
    """A ``cells.csv`` position cell: a non-negative int in plain ``str`` form."""
    if not cell.isdigit() or str(int(cell)) != cell:
        raise ValueError(f"cells.csv {cell_id}: position {cell!r} is not a non-negative int")
    return int(cell)


# --------------------------------------------------------------------------- reading rows


def _run_values(
    results: Sequence[Mapping[str, str]], cell_id: str, endpoint: str, checkpoint: str
) -> dict[str, dict[int, tuple[float | None, ...]]]:
    """``{arm: {seed: values}}`` for Arm P and Arm S of ``cell_id``: the test top-1 of
    ``endpoint`` at ``checkpoint``, in points, one value per probe seed (0-2) for the probed
    endpoints and one value for kNN. An empty value (RD-C2's rows) is None.

    Raises ``ValueError`` if a run has some probe seeds but not all, or if one (arm, seed) has rows
    under two run ids (the same cell trained in two phases).
    """
    want = _SEED_CELLS if endpoint in _PROBED else ("-1",)
    by_run: dict[str, dict[str, str]] = defaultdict(dict)
    arm_seed: dict[str, tuple[str, int]] = {}
    for r in results:
        if (
            r["cell_id"] != cell_id
            or r["endpoint"] != endpoint
            or r["checkpoint"] != checkpoint
            or r["metric"] != "top1_acc"
            or r["arm"] not in _ARMS
        ):
            continue
        run = r["run_id"]
        if r["probe_seed"] in by_run[run]:
            raise ValueError(f"{run} {endpoint} {checkpoint}: probe seed {r['probe_seed']} twice")
        by_run[run][r["probe_seed"]] = r["value"]
        arm_seed[run] = (r["arm"], int(r["train_seed"]))
    out: dict[str, dict[int, tuple[float | None, ...]]] = {arm: {} for arm in _ARMS}
    owner: dict[tuple[str, int], str] = {}
    for run, vals in sorted(by_run.items()):
        if set(vals) != set(want):
            raise ValueError(
                f"{run} {endpoint} {checkpoint}: probe seeds {sorted(vals)}, expected {list(want)}"
            )
        arm, seed = arm_seed[run]
        if (arm, seed) in owner:
            raise ValueError(
                f"{cell_id}: {arm} seed {seed} has {endpoint} rows under two run ids "
                f"({owner[(arm, seed)]}, {run})"
            )
        owner[(arm, seed)] = run
        out[arm][seed] = tuple(None if vals[s] == "" else POINTS * float(vals[s]) for s in want)
    return out


def _table(runs: Mapping[int, tuple[float | None, ...]], what: str) -> np.ndarray:
    """The runs as a (seeds in order, values) array; an empty value is refused."""
    rows = [runs[k] for k in sorted(runs)]
    if any(v is None for row in rows for v in row):
        raise ValueError(f"{what}: an empty value where a measurement is required")
    return np.array(rows, dtype=np.float64)


def cell_runs(
    results: Sequence[Mapping[str, str]],
    cell_id: str,
    *,
    endpoint: str = "linear",
    checkpoint: str = "primary",
) -> CellRuns | None:
    """``cell_id``'s linear test accuracies (points) as :class:`stats.CellRuns`, rows = training
    seeds in order, columns = probe seeds 0-2; None if Arm P or Arm S has no run with rows.

    Only the linear primary has both arms with 3 probe seeds, so ``endpoint`` and ``checkpoint``
    admit exactly those values; anything else raises ``ValueError`` and names where to look.
    Every status is kept (flagged runs stay in, 04:842). An incomplete seed set gives an
    incomplete ``CellRuns`` (RD-B4), never a padded one.
    """
    if endpoint in tuple(f"knn{k}" for k in KNN_KS):
        raise ValueError(f"{endpoint} has one value per run, no probe seeds: see cell_knn_d")
    if endpoint == "attentive":
        raise ValueError("attentive rows are Arm P seed 0's only: see attentive_delta")
    if checkpoint == "hfix":
        raise ValueError("Arm S has no hfix checkpoint: Δ_fix is delta_fix")
    if endpoint != "linear" or checkpoint != "primary":
        raise ValueError(f"no cell runs for endpoint {endpoint!r} at checkpoint {checkpoint!r}")
    vals = _run_values(results, cell_id, endpoint, checkpoint)
    if not vals["jepa"] or not vals["sup"]:
        return None
    return CellRuns(
        _table(vals["jepa"], f"{cell_id} Arm P"), _table(vals["sup"], f"{cell_id} Arm S")
    )


def cell_flagged_k(results: Sequence[Mapping[str, str]], cell_id: str) -> int:
    """RD-A3: how many of ``cell_id``'s Arm P primaries are flagged degenerate (0..3).

    The flag is per run and covers every row of that run's primary (``results_io``); a cell is
    flagged iff this is >= 1. It is never stored (derived here) and never filters anything.
    """
    flagged = {
        r["run_id"]
        for r in results
        if r["cell_id"] == cell_id
        and r["arm"] == "jepa"
        and r["checkpoint"] == "primary"
        and r["status"] == "flagged_degenerate"
    }
    return _int_in(len(flagged), 0, N_P, f"{cell_id}: flagged Arm P runs")


# --------------------------------------------------------------------------- point estimates


def _point(rp: np.ndarray, rs: np.ndarray) -> _Point:
    """Δ, s_P, s_S, s_pooled, d and J·d from the per-run accuracies of each arm (1-D, points).

    s_pooled comes from sums of squares, ``sqrt((SS_P + SS_S) / (n_P + n_S - 2))``, so an arm with
    one run contributes 0 rather than NaN (G10); s of a one-run arm is NaN (undefined). d follows
    ``stats.cohen_d``'s degenerate-denominator rule; it is NaN only when s_pooled is.
    """
    n_p, n_s = rp.size, rs.size
    delta = float(rp.mean() - rs.mean())
    ss_p, ss_s = float(((rp - rp.mean()) ** 2).sum()), float(((rs - rs.mean()) ** 2).sum())
    s_p = math.sqrt(ss_p / (n_p - 1)) if n_p >= 2 else math.nan
    s_s = math.sqrt(ss_s / (n_s - 1)) if n_s >= 2 else math.nan
    m = n_p + n_s - 2
    s_pooled = math.sqrt((ss_p + ss_s) / m) if m >= 1 else math.nan
    d = math.nan if math.isnan(s_pooled) else float(stats.cohen_d(delta, s_pooled))
    jd = stats.hedges_j(m) * d if m >= 2 else math.nan
    return _Point(delta, s_p, s_s, s_pooled, d, jd)


def hybrid_interval(
    delta: float,
    var_mean_p: float,
    var_mean_s: float,
    s_p: float,
    s_s: float,
    *,
    n_p: int = N_P,
    n_s: int = N_S,
) -> Hybrid:
    """The 95% hybrid interval for Δ and the sign call (pr:1793-1805; digest B T6, G10).

    ``var_mean_p``/``var_mean_s`` are the bootstrap variances (ddof=1) of the arm means; each is
    rescaled by n/(n - 1) and ``se = sqrt`` of their sum. ``df`` is Welch-Satterthwaite on the
    per-run SDs ``s_p``/``s_s``. The interval is ``Δ ± t₀.₉₇₅,df · se``; ``resolvable`` iff it
    excludes 0 **strictly** (a bound exactly at 0 is not). With se = 0 or an undefined df the
    interval is undefined (NaN bounds, ``defined`` False) and the cell is not resolvable.
    """
    se = math.sqrt(var_mean_p * n_p / (n_p - 1) + var_mean_s * n_s / (n_s - 1))
    df = stats.welch_df(s_p * s_p, n_p, s_s * s_s, n_s)
    if not (se > 0 and math.isfinite(se) and math.isfinite(df)):
        return Hybrid(se, df, math.nan, math.nan, False, False)
    half = float(_sps.t.ppf(0.975, df)) * se
    lo, hi = delta - half, delta + half
    return Hybrid(se, df, lo, hi, True, lo > 0 or hi < 0)


def _bound(x: np.ndarray, q: float) -> float:
    """``stats.pctl(x, q)``, except when both order statistics it interpolates are equal.

    Then the linear percentile is that value exactly, and for a d* of ±inf (G10: a replicate
    whose s* is 0) it is that infinity, where numpy's interpolation computes inf - inf = NaN and
    ``pctl`` refuses. For finite neighbours the two agree bit for bit. Mixed infinite neighbours
    (-inf and +inf) still raise: that bound is undefined.
    """
    s = np.sort(x)
    h = (s.size - 1) * (q / 100.0)  # numpy's "linear" index
    lo, hi = s[math.floor(h)], s[math.ceil(h)]
    return float(lo) if lo == hi else stats.pctl(x, q)


def _ci(x: np.ndarray) -> tuple[float, float]:
    return _bound(x, 2.5), _bound(x, 97.5)


# --------------------------------------------------------------------------- one cell


def _context(
    cell_id: str, flagged_k: int, delta_fix: float | None, knn_d: Mapping[int, float] | None
) -> dict:
    if not isinstance(cell_id, str):
        raise TypeError(f"cell_id must be a str, got {cell_id!r}")
    if delta_fix is not None and not isinstance(delta_fix, float):
        raise TypeError(f"delta_fix must be a float or None, got {delta_fix!r}")
    return {
        "cell_id": cell_id,
        "flagged_k": _int_in(flagged_k, 0, N_P, "flagged_k"),
        "delta_fix": delta_fix,
        "knn_d": MappingProxyType({int(k): float(v) for k, v in (knn_d or {}).items()}),
    }


def _no_bootstrap(pt: _Point, complete: bool, label: Label, ctx: dict) -> CellBenefit:
    """A benefit with its point estimates and every bootstrap quantity NaN."""
    return CellBenefit(
        complete=complete,
        label=label,
        **pt._asdict(),
        delta_ci=_NAN2,
        d_ci=_NAN2,
        delta_se=math.nan,
        delta_df=math.nan,
        delta_hybrid=_NAN2,
        resolvable=False,
        var_d_boot=math.nan,
        var_delta_boot=math.nan,
        v_bar=math.nan,
        **ctx,
    )


def cell_benefit(
    runs: CellRuns,
    cell_position: int,
    *,
    b: int = B_MAIN,
    cell_id: str = "",
    flagged_k: int = 0,
    delta_fix: float | None = None,
    knn_d: Mapping[int, float] | None = None,
) -> CellBenefit:
    """The benefit of one cell (module docstring), bootstrapped on ``analysis_rng(1, position)``.

    ``b`` replicates, each one ``stats.resample_cell`` call (RD-B2's order, RD-B3's nesting).
    RD-B4: an incomplete cell gets its partial Δ and d, CIs and variances NaN, and draws nothing
    (I14): ``analysis_rng`` is not even called. The keyword-only context (``cell_id``,
    ``flagged_k``, ``delta_fix``, ``knn_d``) is carried through unchanged; :func:`cell_inputs`
    fills it from the rows, and the statistics never depend on it (RD-A3: a flag changes nothing).
    """
    if not isinstance(runs, CellRuns):
        raise TypeError(f"runs must be a stats.CellRuns, got {type(runs).__name__}")
    position = _int_in(cell_position, 0, math.inf, "cell_position")
    b = _int_in(b, 2, math.inf, "b")
    ctx = _context(cell_id, flagged_k, delta_fix, knn_d)
    pt = _point(runs.acc_p.mean(axis=1), runs.acc_s.mean(axis=1))
    if not runs.complete:
        # RD-B4 (B G4): no d as defined (n_P = 3, n_S = 5 are pinned), so the partial numbers
        # are reported labelled "incomplete", and nothing is drawn: a CI over the runs that
        # happen to exist would be a different estimand. Never resolvable (pr:1813).
        return _no_bootstrap(pt, False, "incomplete", ctx)

    rng = stats.analysis_rng(AID["cell"], position)
    run_p = np.empty((b, N_P))
    run_s = np.empty((b, N_S))
    for r in range(b):  # replicates outermost; one resample_cell call each (RD-B2)
        rep = stats.resample_cell(rng, runs)
        run_p[r] = rep.acc_p.mean(axis=1)
        run_s[r] = rep.acc_s.mean(axis=1)
    mean_p, mean_s = run_p.mean(axis=1), run_s.mean(axis=1)
    delta_star = mean_p - mean_s
    ss = ((run_p - mean_p[:, None]) ** 2).sum(axis=1) + ((run_s - mean_s[:, None]) ** 2).sum(axis=1)
    d_star = stats.cohen_d(delta_star, np.sqrt(ss / (N_P + N_S - 2)))  # G10 for s* = 0

    hy = hybrid_interval(
        pt.delta, float(np.var(mean_p, ddof=1)), float(np.var(mean_s, ddof=1)), pt.s_p, pt.s_s
    )
    var_delta = float(np.var(delta_star, ddof=1))
    # Var*(d*) is undefined when a replicate's d* is ±inf (s* = 0): NaN, never inf - inf.
    var_d = float(np.var(d_star, ddof=1)) if np.isfinite(d_star).all() else math.nan
    # RD-B5 (B G5): v-bar is Var*(Δ*) on the d scale, the sampling noise of the cell mean. Both
    # variances are filed; v-bar has no d scale when s_pooled = 0 (d itself is degenerate).
    v_bar = var_delta / pt.s_pooled**2 if pt.s_pooled > 0 else math.nan
    return CellBenefit(
        complete=True,
        label="ok" if hy.defined else "unresolvable",
        **pt._asdict(),
        delta_ci=_ci(delta_star),
        d_ci=_ci(d_star),
        delta_se=hy.se,
        delta_df=hy.df,
        delta_hybrid=(hy.lo, hy.hi),
        resolvable=hy.resolvable,
        var_d_boot=var_d,
        var_delta_boot=var_delta,
        v_bar=v_bar,
        **ctx,
    )


def delta_fix(results: Sequence[Mapping[str, str]], cell_id: str) -> float | None:
    """Δ_fix = Arm P seed 0's linear test top-1 at H_fix minus the mean of the Arm S primaries
    (pr:2006-2008), in points; a point estimate, no draws.

    RD-C2 (C G-2): a seed 0 that diverged has no ``hfix.pt``, so its hfix rows are R15's empty
    ``hfix_diverged`` rows and Δ_fix is None (missing, and reported so). None too while the hfix
    rows or every S primary are not in ``results`` yet. A partial S set gives its partial mean,
    as the cell's ``incomplete`` label already says (RD-B4).
    """
    hfix = _run_values(results, cell_id, "linear", "hfix")
    if hfix["sup"] or set(hfix["jepa"]) - {0}:
        raise ValueError(f"{cell_id}: hfix rows other than Arm P seed 0's")
    if not hfix["jepa"]:
        return None
    vals = hfix["jepa"][0]
    if all(v is None for v in vals):
        return None  # RD-C2: diverged, no H_fix checkpoint
    if any(v is None for v in vals):
        raise ValueError(f"{cell_id}: P seed 0's hfix rows are partly empty")
    sup = _run_values(results, cell_id, "linear", "primary")["sup"]
    if not sup:
        return None
    s = _table(sup, f"{cell_id} Arm S")
    return float(np.mean(vals) - s.mean(axis=1).mean())


def cell_knn_d(results: Sequence[Mapping[str, str]], cell_id: str) -> dict[int, float]:
    """G9: d for each kNN k, from the one kNN accuracy per run (points), at the primary.

    Point estimates only, no draws (no analysis id exists for them). The runs are exactly the
    linear runs (one batch writes both; a mismatch raises). NaN for a k when an arm has no run.
    """
    linear = _run_values(results, cell_id, "linear", "primary")
    out = {}
    for k in KNN_KS:
        vals = _run_values(results, cell_id, f"knn{k}", "primary")
        for arm in _ARMS:
            if set(vals[arm]) != set(linear[arm]):
                raise ValueError(
                    f"{cell_id}: knn{k} {arm} seeds {sorted(vals[arm])} != linear "
                    f"{sorted(linear[arm])}"
                )
        if not vals["jepa"] or not vals["sup"]:
            out[k] = math.nan
            continue
        rp = _table(vals["jepa"], f"{cell_id} knn{k} Arm P")[:, 0]
        rs = _table(vals["sup"], f"{cell_id} knn{k} Arm S")[:, 0]
        out[k] = _point(rp, rs).d
    return out


# --------------------------------------------------------------------------- the grid


def cell_inputs(
    results: Sequence[Mapping[str, str]],
    cells_csv_rows: Sequence[Mapping[str, str]],
    predictions: Sequence[Mapping[str, str]],
) -> list[CellInput]:
    """One :class:`CellInput` per ``in_grid`` row of ``cells.csv``, in position order.

    ``cells_csv_rows`` are ``results/cells.csv``'s rows (``position``, ``cell_id``, ``domain``,
    ``dataset``, ``backbone``, ``in_grid`` as ``true``/``false``; anchors and dropped cells are
    ``false``, R19). ``predictions`` are ``frozen.load_predictions()``'s rows: μ is their
    ``unstable_count`` (pr:1890), and a cells.csv row whose domain, dataset or backbone disagrees
    with them refuses. A cell with no run in one arm gets ``runs=None`` and an incomplete,
    all-NaN benefit; it draws nothing either.
    """
    preds: dict[str, Mapping[str, str]] = {}
    for p in predictions:
        if p["cell_id"] in preds:
            raise ValueError(f"predictions: cell {p['cell_id']} appears twice")
        preds[p["cell_id"]] = p
    out = []
    for row in cells_csv_rows:
        cid = row["cell_id"]
        if row["in_grid"] not in ("true", "false"):
            raise ValueError(f"cells.csv {cid}: in_grid {row['in_grid']!r} is not true/false")
        if row["in_grid"] == "false":
            continue
        p = preds.get(cid)
        if p is None or p["role"] not in _CELL_ROLES:
            raise ValueError(f"cells.csv {cid}: in the grid, but not a primary or alternate cell")
        for col in ("domain", "dataset", "backbone"):
            if row[col] != p[col]:
                raise ValueError(
                    f"cells.csv {cid}: {col} {row[col]!r} != predictions-v1.csv {p[col]!r}"
                )
        position = _position(row["position"], cid)
        runs = cell_runs(results, cid)
        flagged = cell_flagged_k(results, cid)  # RD-A3
        fix = delta_fix(results, cid)  # RD-C2
        if runs is None:
            knn = dict.fromkeys(KNN_KS, math.nan)
            nan_point = _Point(*(math.nan,) * len(_Point._fields))
            ben = _no_bootstrap(nan_point, False, "incomplete", _context(cid, flagged, fix, knn))
        else:
            knn = cell_knn_d(results, cid)
            ben = cell_benefit(
                runs, position, cell_id=cid, flagged_k=flagged, delta_fix=fix, knn_d=knn
            )
        out.append(
            CellInput(
                cell_id=cid,
                domain=p["domain"],
                dataset=p["dataset"],
                backbone=p["backbone"],
                position=position,
                mu=float(p["unstable_count"]),
                runs=runs,
                benefit=ben,
                row=MappingProxyType(dict(p)),
            )
        )
    out.sort(key=lambda c: c.position)
    if len({c.position for c in out}) != len(out):
        raise ValueError("cells.csv: two grid cells share a position")
    return out


def knn_rho(inputs: Sequence[CellInput]) -> dict[tuple[str, int], float]:
    """G9: per domain and k in (10, 20, 200), the Spearman of kNN d_k against linear d.

    Over the domain's complete cells (RD-B4: incomplete cells are dropped from every rank
    statistic); NaN where undefined (fewer than 2 cells, or a constant column). Point estimates,
    no draws. Keys are every (domain, k) in ``DOMAIN_ORDER`` x ``KNN_KS``.
    """
    out = {}
    for dom in DOMAIN_ORDER:
        cells = [c for c in inputs if c.domain == dom and c.benefit.complete]
        lin = [c.benefit.d for c in cells]
        for k in KNN_KS:
            out[(dom, k)] = stats.spearman([c.benefit.knn_d[k] for c in cells], lin)
    return out


def attentive_delta(
    results: Sequence[Mapping[str, str]], sidecars: Mapping[str, Mapping]
) -> dict[str, AttentiveDelta]:
    """B G9, pr:1755-1761: per domain, the mean over its cells of (attentive - linear) test top-1
    at the Arm P seed-0 primary, each the mean over probe seeds 0-2 (points); a point estimate.

    The cells are those with attentive rows. ``sidecars`` maps each such run id to its
    ``runs/{run_id}/eval/primary.json`` contents (G-A15), whose ``["attentive"]["n_params"]`` is
    the probe's parameter count, reported alongside (probe capacity is itself a confounder). A
    missing sidecar is a ``KeyError``. Domains without such a cell are absent from the result.
    Context only: never an input to H1-H5.
    """
    runs: dict[str, tuple[str, str]] = {}  # cell_id -> (P seed-0 run id, domain)
    for r in results:
        if r["endpoint"] == "attentive" and r["metric"] == "top1_acc":
            runs.setdefault(r["cell_id"], (r["run_id"], r["domain"]))
    deltas: dict[str, list[float]] = defaultdict(list)
    n_params: dict[str, dict[str, int]] = defaultdict(dict)
    for cid, (run_id, dom) in sorted(runs.items()):
        att = _run_values(results, cid, "attentive", "primary")["jepa"]
        lin = _run_values(results, cid, "linear", "primary")["jepa"]
        if set(att) != {0} or 0 not in lin:
            raise ValueError(f"{cid}: attentive rows need P seed 0's attentive and linear rows")
        a = _table(att, f"{cid} attentive")[0]
        lp = _table({0: lin[0]}, f"{cid} linear")[0]
        deltas[dom].append(float(a.mean() - lp.mean()))
        n = sidecars[run_id]["attentive"]["n_params"]
        n_params[dom][cid] = _int_in(n, 1, math.inf, f"{run_id} attentive n_params")
    return {
        dom: AttentiveDelta(
            domain=dom,
            delta=math.fsum(deltas[dom]) / len(deltas[dom]),
            n_cells=len(deltas[dom]),
            n_params=MappingProxyType(n_params[dom]),
        )
        for dom in DOMAIN_ORDER
        if dom in deltas
    }


# --------------------------------------------------------------------------- exports (C9)

BENEFIT_COLUMNS: tuple[str, ...] = (
    "position",
    "cell_id",
    "domain",
    "dataset",
    "backbone",
    "mu",
    "complete",
    "label",
    "flagged_k",
    "flagged",
    "delta",
    "s_p",
    "s_s",
    "s_pooled",
    "d",
    "jd",
    "delta_ci_lo",
    "delta_ci_hi",
    "d_ci_lo",
    "d_ci_hi",
    "delta_se",
    "delta_df",
    "delta_hybrid_lo",
    "delta_hybrid_hi",
    "resolvable",
    "var_d_boot",
    "var_delta_boot",
    "v_bar",
    "delta_fix",
    *(f"knn{k}_d" for k in KNN_KS),
)

GRID_COLUMNS: tuple[str, ...] = (
    "cell_id",
    "domain",
    "dataset",
    "backbone",
    "arm",
    "train_seed",
    "run_id",
    "checkpoint",
    "endpoint",
    "probe_seed",
    "probe_lr",
    "top1_acc",
    "status",
    "note",
)


def benefit_table(inputs: Sequence[CellInput]) -> list[dict]:
    """``results/benefit.csv``'s rows (04 §7.8), one per cell in ``inputs`` order.

    The hybrid's columns keep the prereg's names (``delta_se``, ``delta_df``,
    ``delta_hybrid_lo``, ``delta_hybrid_hi``, pr:1803-1804); both bootstrap variances are filed
    (RD-B5); ``flagged`` is ``flagged_k >= 1`` (RD-A3); ``delta_fix`` is None when missing (RD-C2).
    """
    out = []
    for c in inputs:
        b = c.benefit
        out.append(
            {
                "position": c.position,
                "cell_id": c.cell_id,
                "domain": c.domain,
                "dataset": c.dataset,
                "backbone": c.backbone,
                "mu": c.mu,
                "complete": b.complete,
                "label": b.label,
                "flagged_k": b.flagged_k,
                "flagged": b.flagged_k >= 1,
                "delta": b.delta,
                "s_p": b.s_p,
                "s_s": b.s_s,
                "s_pooled": b.s_pooled,
                "d": b.d,
                "jd": b.jd,
                "delta_ci_lo": b.delta_ci[0],
                "delta_ci_hi": b.delta_ci[1],
                "d_ci_lo": b.d_ci[0],
                "d_ci_hi": b.d_ci[1],
                "delta_se": b.delta_se,
                "delta_df": b.delta_df,
                "delta_hybrid_lo": b.delta_hybrid[0],
                "delta_hybrid_hi": b.delta_hybrid[1],
                "resolvable": b.resolvable,
                "var_d_boot": b.var_d_boot,
                "var_delta_boot": b.var_delta_boot,
                "v_bar": b.v_bar,
                "delta_fix": b.delta_fix,
                **{f"knn{k}_d": b.knn_d.get(k, math.nan) for k in KNN_KS},
            }
        )
    return out


def grid_table(results: Sequence[Mapping[str, str]]) -> list[dict]:
    """``results/grid.csv``'s rows (04 §7.8): one per test accuracy of every arm, training seed,
    checkpoint, endpoint (linear, kNN, attentive) and probe seed, with the chosen probe LR and the
    run's degeneracy status. All seeds, no exclusions; val and retrieval rows are not accuracies
    of a probe fit and stay in ``results.csv``. ``top1_acc`` is the stored fraction (None for
    RD-C2's empty rows). Sorted by cell, arm (P, S, R), seed, checkpoint, endpoint, probe seed.
    """
    rows = [r for r in results if r["metric"] == "top1_acc" and r["endpoint"] != "retrieval"]
    rows.sort(
        key=lambda r: (
            r["cell_id"],
            _ARM_ORDER.index(r["arm"]),
            int(r["train_seed"]),
            CHECKPOINTS.index(r["checkpoint"]),
            ENDPOINTS.index(r["endpoint"]),
            int(r["probe_seed"]),
        )
    )
    return [
        {
            "cell_id": r["cell_id"],
            "domain": r["domain"],
            "dataset": r["dataset"],
            "backbone": r["backbone"],
            "arm": r["arm"],
            "train_seed": int(r["train_seed"]),
            "run_id": r["run_id"],
            "checkpoint": r["checkpoint"],
            "endpoint": r["endpoint"],
            "probe_seed": int(r["probe_seed"]),
            "probe_lr": r["probe_lr"],
            "top1_acc": None if r["value"] == "" else float(r["value"]),
            "status": r["status"],
            "note": r["note"],
        }
        for r in rows
    ]
