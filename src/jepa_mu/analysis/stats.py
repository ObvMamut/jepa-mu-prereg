"""Statistics primitives every H1-H5 verdict is computed through (plan Task 6; digest B).

Spec: prereg §10.4 (the benefit metric) and §10.6 (the statistical analysis plan); digest B R10-R12,
G1-G3 (RD-B1-RD-B3), G4 (RD-B4), G10, G17, with the pinned values of its §6 (T1-T5, T8, T9, T13,
T14); the controller rulings §2. This module holds only primitives. The per-cell benefit, the
hybrid interval and v-bar are built from them in ``benefit.py``; the hypotheses in ``confirm.py``,
``secondary.py`` and ``robustness.py``.

Why the primitives live in one place
------------------------------------
A bootstrap CI is a function of its random stream *and* of the order in which a replicate consumes
it. The prereg pins the stream (one ``SeedSequence`` per analysis id) and "replicates outermost,
domains TS, audio, tabular", but not the order of the dataset, run and probe draws inside a
replicate, and on a synthetic grid two honest orders put H1's pooled lower bound on opposite sides
of 0 (digest B G2). So the order is pinned here, once, in code (RD-B2), before any grid data
exist, and every analysis resamples a cell through the same :func:`resample_cell`. Changing it
after the data arrive would be indistinguishable from shopping for a seed.

The pieces
----------
* **Ranks.** Spearman is the Pearson correlation of average ranks (ties averaged), never the
  ``1 - 6 Σd²`` shortcut, which is wrong under ties (pr:1889). A constant input has no ranks to
  correlate: it is *undefined* (NaN, no warning), and the callers drop that domain and renormalize
  the pooling weights (:func:`pooled`, G17).
* **Percentiles** are ``np.percentile(..., method="linear")`` (pr:1884), and :func:`pctl` refuses
  NaN instead of passing an undefined bound into a verdict (G10). Its one extension (R-T11d): it
  interpolates in the extended reals, so a degenerate d* of ±inf (G10) gives the exact infinite
  bound where numpy's arithmetic computes inf - inf or 0 * inf. Only neighbours -inf and +inf, the
  one true inf - inf, still raise.
* **Streams.** :func:`analysis_rng` is the only door to analysis randomness, keyed
  ``[20261118, 900, analysis_id, *extra]`` (pr:1857-1878). 900 is the analysis namespace: a
  training key has a cell id (0-25) in that slot, so the two families cannot collide.
* **Cells.** :class:`CellRuns` holds one cell's test accuracies (runs x probe seeds, points).
  :func:`resample_cell` is the two-stage cluster bootstrap of §10.4: training seeds per arm, then
  each resampled run's probe seeds (RD-B3). :func:`domain_draws` is RD-B2's per-domain loop
  over the datasets and their cells (ids 2, 5, 6 and 7), written once.
* **Balanced accuracy** for H2, with the bootstrap stratified on the true classes (RD-B1).
* **Small closed forms**: Hedges' exact J, the Welch-Satterthwaite df, the sums-of-squares
  s_pooled, Cohen's d with the degenerate-denominator rule, H3's expected mean squares, the Spearman-Brown step and the 30
  disattenuation splits of the global gate, and the report-only order-statistic band.
* **Arms (X10b, X10c).** :func:`arm_mean`, :func:`sum_sq` and :func:`var1` are the mean, sum of
  squares and ddof=1 variance over the last axis, exact on constant data; :func:`cell_parts` is
  the one (Δ, s_pooled, d) of a (resampled) cell, and :func:`cell_d` its d.

Floating point at the thresholds (RD-B9). H1 compares ρ with 0.5 and 0, H2 compares BA with
0.75. A single untied Spearman and a BA land exactly on those values when the exact answer does
(digest B T14): Pearson divides by ``sqrt(sxx * syy)``, never ``sqrt(sxx) * sqrt(syy)``, and BA is
one integer ratio. A *pooled* ρ and a Spearman with tied ranks need not (the Task 29 review: an
exact pooled ρ of 0 computes as +3.7e-17), and a tied ρ is irrational, so exact arithmetic is out.
So every decisive comparison goes through :func:`at_least`, :func:`above`, :func:`at_most` or
:func:`below`, which count ``|x - θ| <= TIE_EPS`` (1e-9) as a tie and let the prereg's own
inequality settle it. Non-tie values sit >= 5e-5 from a threshold and the float error on these
paths is <= ~4e-13, so the band decides only ties.

Exact zeros (X10b). G10's zero tests (``s_pooled > 0`` in :func:`cohen_d`, ``se > 0`` in the
hybrid interval, ``den > 0`` in :func:`welch_df`) are exact tests on purpose: a point value is
either 0 or not. They are made correct at the root: the mean of n identical floats need not equal
them, so a constant arm's plain SS came out ~1e-34, not 0. :func:`arm_mean` and :func:`sum_sq`
test ``ptp == 0`` first and return the common value and 0.0 exactly; on every other row they are
the plain ``x.mean(axis=-1)`` and ``((x - mean)**2).sum(axis=-1)``, bit for bit.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats as _sps

from jepa_mu.analysis.frozen import AID, TIE_EPS
from jepa_mu.eval.protocol import ANALYSIS_NS, PROBE_SEEDS

# The study's root entropy, the first element of every analysis key (pr:1857). It is the same
# value as ``utils.seeding.ROOT`` (a test pins that); this module does not import the training
# seeding module, whose keys are a separate family.
ANALYSIS_ROOT = 20261118

N_P = 3  # Arm P training seeds per cell (pr:1786)
N_S = 5  # Arm S training seeds per cell
N_PROBE = len(PROBE_SEEDS)  # probe seeds per run (pr §10.2)

# How many integers each analysis id appends to its key (pr:1874-1878): ids 1 and 9 append the
# cell's position in results/cells.csv, id 8 appends that position and the run's seed index, and
# every other id draws one stream with no suffix. Checked, so no caller can mint a new stream.
_EXTRA_LEN = {AID["cell"]: 1, AID["anchor"]: 1, AID["audit"]: 2}


def _int_at_least(x: object, lo: int, what: str) -> int:
    """``x`` as an int if it is an integer (not a bool) >= ``lo``; ValueError otherwise."""
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < lo:
        raise ValueError(f"{what} must be an int >= {lo}, got {x!r}")
    return int(x)


# --------------------------------------------------------------------------- thresholds (RD-B9)


def _real(x: object, name: str) -> float:
    """``x`` as a float if it is a real scalar (int or float, numpy's included); TypeError for a
    bool, a complex, an array (0-d included) or anything else."""
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real scalar (an int or a float), got {x!r}")
    return float(x)


# RD-B9: every decisive comparison of a real-valued statistic with a frozen threshold goes through
# one of these four. |x - θ| <= TIE_EPS counts as x = θ, and the prereg's inequality settles the
# tie: >= and <= include it, > and < exclude it. NaN meets none of them; ±inf compares as itself.
# Integer counts never come here: they compare exactly.


def at_least(x: float, theta: float) -> bool:
    """The prereg's "x >= θ" (RD-B9): ``x >= θ - TIE_EPS``; a tie counts."""
    return _real(x, "x") >= _real(theta, "theta") - TIE_EPS


def above(x: float, theta: float) -> bool:
    """The prereg's "x > θ" (RD-B9): ``x > θ + TIE_EPS``; a tie does not count."""
    return _real(x, "x") > _real(theta, "theta") + TIE_EPS


def at_most(x: float, theta: float) -> bool:
    """The prereg's "x <= θ" (RD-B9): ``x <= θ + TIE_EPS``; a tie counts."""
    return _real(x, "x") <= _real(theta, "theta") + TIE_EPS


def below(x: float, theta: float) -> bool:
    """The prereg's "x < θ" (RD-B9): ``x < θ - TIE_EPS``; a tie does not count."""
    return _real(x, "x") < _real(theta, "theta") - TIE_EPS


# --------------------------------------------------------------------------- ranks


def _vector(x: ArrayLike, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {a.shape}")
    if np.isnan(a).any():
        raise ValueError(f"{name} has NaN; drop undefined values explicitly before ranking")
    return a


def rank_avg(x: ArrayLike) -> np.ndarray:
    """Average ranks, 1-based (ties share the mean of the ranks they span; pr:1853).

    ±inf ranks as the extreme value (a degenerate d, G10). NaN raises: an undefined value is the
    caller's to drop, never silently ranked.
    """
    return _sps.rankdata(_vector(x, "x"), method="average")


def spearman(x: ArrayLike, y: ArrayLike) -> float:
    """Spearman's ρ as the Pearson correlation of average ranks (pr:1889; digest B R12, T1, T14).

    Returns NaN, without a warning, when either input is constant (or has fewer than 2 values):
    such a correlation is undefined, and the frozen rules drop the domain (pr:764-780). The
    denominator is ``sqrt(sxx * syy)`` so that a permutation with exact ρ = 0.5 computes to 0.5.
    """
    rx, ry = rank_avg(x), rank_avg(y)
    if rx.shape != ry.shape:
        raise ValueError(f"x and y differ in length: {rx.size} vs {ry.size}")
    if rx.size < 2 or rx.min() == rx.max() or ry.min() == ry.max():
        return math.nan
    xm, ym = rx - rx.mean(), ry - ry.mean()
    r = float((xm * ym).sum()) / math.sqrt(float((xm * xm).sum()) * float((ym * ym).sum()))
    return min(1.0, max(-1.0, r))


def pooled(rhos: Mapping[str, float], weights: Mapping[str, int]) -> float:
    """The weighted mean of the defined per-domain ρ, weights renormalized over them (G17).

    ``(9 ρ_TS + 6 ρ_AU + 9 ρ_TAB) / 24`` on the full grid (pr:1892). A NaN ρ (an undefined domain)
    is dropped and the weights of the others are renormalized (pr:764-780); with no defined domain
    the result is NaN. One function serves the point estimate and every replicate, so the two
    cannot disagree. ``weights`` counts the cells each domain actually uses (RD-B4).

    An undefined domain is dropped before its weight is read, so a domain with no usable cell
    (weight 0) and an undefined ρ is simply left out. A defined ρ needs a positive int weight.
    """
    num, den = [], 0
    for dom, rho in rhos.items():
        if dom not in weights:
            raise KeyError(f"domain {dom!r} has no weight")  # a typo must never pass, even if NaN
        if math.isnan(rho):
            continue  # undefined: dropped (pr:764-780, G17), whatever its weight
        w = _int_at_least(weights[dom], 1, f"the weight of {dom}")
        num.append(w * float(rho))
        den += w
    return math.fsum(num) / den if den else math.nan


def pctl(x: ArrayLike, q: float) -> float:
    """``np.percentile(x, q, method="linear")``; raises on NaN (pr:1884, G10).

    **``q`` is a percent in [0, 100]**, as numpy takes it: ``pctl(ba, 2.5)`` is the 2.5% bound.
    (:func:`order_band` takes a fraction instead: ``order_band(b, 0.025)``.)

    The linear rule takes ``h = (n - 1) q/100`` and interpolates the sorted values ``a = s[i]`` and
    ``b = s[i + 1]`` (``i = floor(h)``; ``b = a`` at the last index) at the fraction ``t = h - i``
    in [0, 1). numpy computes it as ``a + (b - a) t`` (``b - (b - a)(1 - t)`` for t >= 0.5), which
    gives NaN for some infinite neighbours. **R-T11d: this function interpolates in the extended
    reals instead**, so a degenerate d* of ±inf (G10) gives its exact bound:

    * ``t == 0``: ``a`` exactly, whatever ``b`` is (the order statistic itself);
    * ``a == b``, both +inf or both -inf included: ``a``;
    * ``a`` finite and ``b = +inf``, ``t > 0``: +inf;
    * ``a = -inf`` and ``b`` finite, ``t < 1`` (always): -inf;
    * ``a = -inf`` and ``b = +inf``, ``t > 0``: ``ValueError``, the one true inf - inf (G10: raise
      rather than propagate it).

    Wherever numpy's result is not NaN it is already that value, and it is returned unchanged:
    finite data are bit-identical to ``np.percentile(method="linear")``. Raises ``ValueError`` too
    if ``x`` holds a NaN: an undefined bound must not pass silently into a verdict.
    """
    a = np.asarray(x, dtype=np.float64)
    if np.isnan(a).any():
        raise ValueError("pctl: input has NaN")
    with np.errstate(invalid="ignore"):
        v = float(np.percentile(a, q, method="linear"))
    if not math.isnan(v):
        return v
    # numpy computed inf - inf or 0 * inf: redo its interpolation in the extended reals, on its
    # own neighbours and fraction (the "linear" virtual index is the same expression).
    s = np.sort(a, axis=None)
    h = (s.size - 1) * (q / 100.0)
    i = math.floor(h)
    t = h - i
    lo, hi = float(s[i]), float(s[min(i + 1, s.size - 1)])
    if t == 0.0 or lo == hi:
        return lo
    if lo == -math.inf and hi == math.inf:
        raise ValueError(f"pctl: the {q}th percentile is NaN (-inf and +inf neighbours: inf - inf)")
    if hi == math.inf:  # a finite, t > 0
        return math.inf
    if lo == -math.inf:  # b finite, t < 1
        return -math.inf
    raise ValueError(f"pctl: the {q}th percentile is NaN between finite neighbours {lo}, {hi}")


# --------------------------------------------------------------------------- streams


def analysis_rng(aid: int, *extra: int) -> np.random.Generator:
    """The analysis stream ``default_rng(SeedSequence([20261118, 900, aid, *extra]))`` (pr:1857).

    ``aid`` must be one of the frozen ``frozen.AID`` values, and ``extra`` must have the length
    pr:1874-1878 pins for it (1 for ids 1 and 9, 2 for id 8, else 0), all non-negative ints.
    """
    aid = _int_at_least(aid, 0, "analysis_id")
    if aid not in AID.values():
        raise ValueError(f"analysis_id {aid} is not one of the frozen ids {sorted(AID.values())}")
    want = _EXTRA_LEN.get(aid, 0)
    if len(extra) != want:
        raise ValueError(
            f"analysis_id {aid} takes {want} key suffix element(s) (pr:1874-1878), got {extra}"
        )
    suffix = [_int_at_least(e, 0, "a key element (non-negative)") for e in extra]
    key = [ANALYSIS_ROOT, ANALYSIS_NS, aid, *suffix]
    return np.random.default_rng(np.random.SeedSequence(key))


# --------------------------------------------------------------------------- cells


@dataclass(frozen=True, eq=False)
class CellRuns:
    """One cell's test top-1 accuracies in points: rows are training seeds, columns probe seeds.

    ``acc_p`` is (n_P, 3) with 1 <= n_P <= 3, ``acc_s`` is (n_S, 3) with 1 <= n_S <= 5. Fewer runs
    than 3 and 5 are accepted (a run that failed and could not be completed): such a cell is not
    :attr:`complete`, gets a partial Δ and d labelled "incomplete", and is never resampled (RD-B4).
    The arrays are copied and made read-only. Equality is identity (``eq=False``): elementwise
    array comparison has no single truth value.
    """

    acc_p: np.ndarray
    acc_s: np.ndarray

    def __post_init__(self) -> None:
        for name, cap in (("acc_p", N_P), ("acc_s", N_S)):
            a = np.array(getattr(self, name), dtype=np.float64)
            if a.ndim != 2 or a.shape[1] != N_PROBE or not 1 <= a.shape[0] <= cap:
                raise ValueError(f"{name} must be (1..{cap}, {N_PROBE}), got shape {a.shape}")
            if not np.isfinite(a).all():
                raise ValueError(f"{name} must be finite")
            a.setflags(write=False)
            object.__setattr__(self, name, a)

    @property
    def complete(self) -> bool:
        """Every seed is present: shapes exactly (3, 3) and (5, 3) (pr:1813)."""
        return self.acc_p.shape == (N_P, N_PROBE) and self.acc_s.shape == (N_S, N_PROBE)


class CellDraw(NamedTuple):
    """One replicate's indices for one cell, in the order they were drawn (RD-B2)."""

    ip: np.ndarray  # (3,) the resampled Arm P runs
    jp: np.ndarray  # (3, 3) row k: the probe seeds of resampled P slot k
    i_s: np.ndarray  # (5,) the resampled Arm S runs
    j_s: np.ndarray  # (5, 3) row k: the probe seeds of resampled S slot k


def resample_cell_draw(rng: np.random.Generator, cell: CellRuns) -> tuple[CellRuns, CellDraw]:
    """:func:`resample_cell`, also returning the indices it drew.

    H4 and H5 resample a per-run quantity (the early-rank slope, C6) with the same ``ip`` as d
    (RD-B2), so they need the indices; every caller still goes through this one draw.
    """
    # RD-B4 / I14: an incomplete cell raises BEFORE its first draw, so it consumes nothing in any
    # replicate of any analysis, and dropping it leaves every other cell's draws unchanged.
    if not cell.complete:
        raise ValueError(
            f"incomplete cell (P {cell.acc_p.shape}, S {cell.acc_s.shape}) is never resampled"
        )
    # RD-B2: the pinned order, P runs, P probes, S runs, S probes, with exactly these calls.
    # `integers(0, n, n)` draws the same values as `choice(n, n)`, and one (k, 3) call the same as
    # k size-3 calls (digest B T4), so the order is unambiguous across equivalent spellings.
    ip = rng.integers(0, N_P, N_P)
    jp = rng.integers(0, N_PROBE, (N_P, N_PROBE))
    i_s = rng.integers(0, N_S, N_S)
    j_s = rng.integers(0, N_PROBE, (N_S, N_PROBE))
    # RD-B3: two-stage, probe seeds nested. Resampled slot k takes run ip[k], then resamples that
    # run's own probe seeds with jp[k] (independently per slot, so a run drawn twice gets two
    # independent probe resamples, pr:1885). The run means therefore move; they are never held
    # fixed, as a training-seeds-only bootstrap would.
    boot = CellRuns(cell.acc_p[ip[:, None], jp], cell.acc_s[i_s[:, None], j_s])
    return boot, CellDraw(ip, jp, i_s, j_s)


def domain_draws[Cell](
    rng: np.random.Generator, datasets: Sequence[Sequence[Cell]]
) -> Iterator[tuple[Cell, CellRuns, CellDraw]]:
    """RD-B2's draw loop for one domain in one replicate (ids 2, 5, 6 and 7): its one copy.

    ``datasets`` are the domain's datasets in byte order, each the sequence of its complete
    cells in b1, b2, b3 order; RD-B4 leaves an incomplete cell, and a dataset with none, out
    before any draw (the caller's layout). Draws ``pick = integers(0, n, n)`` over them, then,
    for each copy in pick order, :func:`resample_cell_draw` on each of its cells, and yields
    ``(cell, resampled runs, draw)``. Every copy draws afresh, so a dataset drawn twice gets
    independent resamples. ``cell`` is the caller's own object; only its ``runs`` is read. An
    empty domain draws nothing: ``integers(0, 0, 0)`` is empty and consumes no state.

    A generator: the draws happen as the caller iterates, so a caller consumes it whole and
    draws nothing else from ``rng`` meanwhile (each caller's per-copy work is arithmetic).
    Review M9: the loop was written three times, in ``confirm``, ``secondary`` and
    ``robustness``; each caller keeps its own d* (:func:`cell_d`, or :func:`cell_parts` in H4).
    """
    n = len(datasets)
    for k in rng.integers(0, n, n):
        for cell in datasets[k]:
            boot, draw = resample_cell_draw(rng, cell.runs)
            yield cell, boot, draw


def resample_cell(rng: np.random.Generator, cell: CellRuns) -> CellRuns:
    """One two-stage bootstrap replicate of a complete cell (pr §10.4; RD-B2, RD-B3, RD-B4).

    Draws, in this order: ``ip = integers(0,3,3)``, ``jp = integers(0,3,(3,3))``,
    ``iS = integers(0,5,5)``, ``jS = integers(0,3,(5,3))``. Raises ``ValueError`` on an incomplete
    cell before drawing anything.
    """
    return resample_cell_draw(rng, cell)[0]


# --------------------------------------------------------------------------- effect sizes


def hedges_j(df: int) -> float:
    """Hedges' exact small-sample factor ``J(m) = Γ(m/2) / (√(m/2) Γ((m-1)/2))`` (pr:1787).

    J(6) = 0.8686266878274125; the usual ``1 - 3/(4m - 1)`` (0.8696) is not used.
    """
    df = _int_at_least(df, 2, "df")
    return math.exp(math.lgamma(df / 2) - math.lgamma((df - 1) / 2)) / math.sqrt(df / 2)


def welch_df(var_p: float, n_p: int, var_s: float, n_s: int) -> float:
    """Welch-Satterthwaite df on the per-run means (pr:1799-1800).

    ``(a + b)² / (a²/(n_p - 1) + b²/(n_s - 1))`` with ``a = var_p/n_p`` and ``b = var_s/n_s``
    (sample variances, ddof=1). Both variances 0 leave it undefined: NaN, and the hybrid interval
    then makes the cell unresolvable (G10).
    """
    n_p, n_s = _int_at_least(n_p, 2, "n_p"), _int_at_least(n_s, 2, "n_s")
    for v in (var_p, var_s):
        if not math.isfinite(v) or v < 0:
            raise ValueError(f"variances must be finite and >= 0, got {v!r}")
    a, b = var_p / n_p, var_s / n_s
    den = a * a / (n_p - 1) + b * b / (n_s - 1)
    return (a + b) ** 2 / den if den > 0 else math.nan


def cohen_d(delta: ArrayLike, s_pooled: ArrayLike) -> float | np.ndarray:
    """``d = Δ / s_pooled``, with G10's rule for a zero denominator.

    ``s_pooled = 0`` gives ``copysign(inf, Δ)``, or 0.0 when Δ = 0 (rather than NaN): ranks handle
    ±inf, so a replicate whose resampled runs coincide still has a d. Works elementwise on arrays;
    returns a float for scalar input.
    """
    dl = np.asarray(delta, dtype=np.float64)
    s = np.asarray(s_pooled, dtype=np.float64)
    if np.isnan(dl).any() or np.isnan(s).any() or (s < 0).any():
        raise ValueError("cohen_d: delta and s_pooled must be non-NaN, s_pooled >= 0")
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(s > 0, dl / s, np.where(dl == 0, 0.0, np.copysign(np.inf, dl)))
    return float(d) if d.ndim == 0 else d


# --------------------------------------------------------------------------- arms (X10b)


def _last_axis(acc: ArrayLike, what: str, n_min: int) -> np.ndarray:
    a = np.asarray(acc, dtype=np.float64)
    if a.ndim < 1 or a.shape[-1] < n_min:
        raise ValueError(f"{what} needs >= {n_min} values on the last axis, got shape {a.shape}")
    return a


def _scalar_or_array(x: np.ndarray) -> float | np.ndarray:
    return float(x) if x.ndim == 0 else x


def _constant(a: np.ndarray) -> np.ndarray:
    """Per last-axis row: ``ptp == 0`` (every value equal; False for a row with a NaN)."""
    return a.max(axis=-1) == a.min(axis=-1)


def arm_mean(acc: ArrayLike) -> float | np.ndarray:
    """The mean over the last axis; exactly the common value where ``ptp == 0`` (X10b).

    The mean of n identical floats need not equal them (``(a + a + a)/3`` rounds twice), so a
    constant row returns its common value; every other row is ``x.mean(axis=-1)``, bit for bit.
    The runs (or probe seeds) are the last axis, as in :func:`pooled_sd`. Returns a float for 1-D
    input.
    """
    a = _last_axis(acc, "arm_mean", 1)
    return _scalar_or_array(np.where(_constant(a), a[..., 0], a.mean(axis=-1)))


def sum_sq(acc: ArrayLike) -> float | np.ndarray:
    """``Σ (x - mean)²`` over the last axis; exactly 0.0 where ``ptp == 0`` (X10b).

    A constant row's plain SS is ~1e-34 whenever its plain mean is off by an ulp (15% of 3-value
    and 9% of 5-value accuracy rows, the Task 29 review); every other row is
    ``((x - x.mean(axis=-1))**2).sum(axis=-1)``, bit for bit. Returns a float for 1-D input.
    """
    a = _last_axis(acc, "sum_sq", 1)
    ss = ((a - a.mean(axis=-1, keepdims=True)) ** 2).sum(axis=-1)
    return _scalar_or_array(np.where(_constant(a), 0.0, ss))


def var1(acc: ArrayLike) -> float | np.ndarray:
    """The sample variance (ddof=1) over the last axis, ``sum_sq / (n - 1)``; needs n >= 2 (X10b).

    Exactly 0.0 on a constant row; on every other row bit-identical to ``np.var(x, ddof=1)``.
    Returns a float for 1-D input.
    """
    a = _last_axis(acc, "var1", 2)
    return sum_sq(a) / (a.shape[-1] - 1)


# --------------------------------------------------------------------------- balanced accuracy


def _binary(x: ArrayLike, name: str) -> np.ndarray:
    a = np.asarray(x)
    if a.ndim != 1 or not np.isin(a, (0, 1)).all():
        raise ValueError(f"{name} must be a 1-D array of 0 or 1 (bool), got {a!r}")
    return a.astype(bool)


def _strata(pred: ArrayLike, truth: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """``(hit_pos, hit_neg)``: per true positive, predicted positive; per true negative, predicted
    negative; each in input order. Raises unless both true classes are present."""
    p, t = _binary(pred, "pred"), _binary(truth, "truth")
    if p.shape != t.shape:
        raise ValueError(f"pred and truth differ in length: {p.size} vs {t.size}")
    if t.all() or not t.any():
        raise ValueError("balanced accuracy needs both true classes (benefit > 0 and <= 0)")
    return p[t], ~p[~t]


def _ba(tp, n_pos: int, tn, n_neg: int):
    # ½ (TP/n_pos + TN/n_neg) as one integer ratio: a single correctly rounded division, so an
    # exact BA of 3/4 computes to exactly 0.75 (digest B T14).
    return (tp * n_neg + tn * n_pos) / (2 * n_pos * n_neg)


def balanced_accuracy(pred: ArrayLike, truth: ArrayLike) -> float:
    """``½ (TPR + TNR)`` with "benefit > 0" (``truth`` True) as the positive class (pr:1909).

    ``pred`` and ``truth`` are aligned 0/1 (or bool) vectors. Raises ``ValueError`` if either true
    class is empty: such a domain is excluded by the edge rule (pr:972-985) before any BA.
    """
    hit_pos, hit_neg = _strata(pred, truth)
    return float(_ba(int(hit_pos.sum()), hit_pos.size, int(hit_neg.sum()), hit_neg.size))


def stratified_ba(
    rng: np.random.Generator, pred: ArrayLike, truth: ArrayLike, b: int
) -> np.ndarray:
    """``b`` stratified-bootstrap replicates of :func:`balanced_accuracy` (pr:1911; RD-B1, RD-B2).

    The inputs are one domain's resolvable cells in ``cell_id`` order. Raises before drawing if a
    true class is empty, so an undefined domain consumes nothing.
    """
    hit_pos, hit_neg = _strata(pred, truth)
    b = _int_at_least(b, 1, "b")
    n_pos, n_neg = hit_pos.size, hit_neg.size
    tp = np.empty(b, dtype=np.int64)
    tn = np.empty(b, dtype=np.int64)
    # RD-B1: the strata are the TRUE classes (benefit > 0 or not), not the predicted ones. Then
    # TPR* and TNR* are defined in every replicate, and a one-predicted-class domain gives
    # BA* = 0.5 in each, as "scored as filed: balanced accuracy 0.5, CI {0.5}" requires.
    # RD-B2: per replicate, the positives `integers(0, n_pos, n_pos)`, then the negatives. One
    # replicate at a time, so a caller interleaving domains per replicate (b = 1 per call) draws
    # exactly what this loop draws for a single domain.
    for r in range(b):
        tp[r] = hit_pos[rng.integers(0, n_pos, n_pos)].sum()
        tn[r] = hit_neg[rng.integers(0, n_neg, n_neg)].sum()
    return _ba(tp, n_pos, tn, n_neg)


# --------------------------------------------------------------------------- H3


def h3_components(
    ms_b: float, ms_d: float, ms_bc: float, v_bar: float, coef_b: float, coef_d: float
) -> dict:
    """H3's variance components from the mean squares, negatives set to 0 and reported.

    ``σ²_B = (MS_B - MS_BC)/coef_b``, ``σ²_D = (MS_D - MS_BC)/coef_d``, ``σ²_BC = MS_BC - v̄``,
    where ``coef_b`` and ``coef_d`` are the coefficients of σ²_B and σ²_D in the layout's expected
    mean squares. On a balanced n_B x n_D grid they are n_D and n_B (pr:1059-1067, the filed
    formula; :func:`ems_decomposition` passes those); on an unbalanced layout (RD-B4, a cell left
    out) they are Henderson III's k_B = (N - n_D)/(n_B - 1) and k_D = (N - n_B)/(n_D - 1), which
    the H3 analysis passes. They are real, >= 1, and have no default. ``v_bar`` is the known
    within-cell error stratum (RD-B5 fixes which variance). The result holds the zeroed
    ``sigma2_b``, ``sigma2_d`` and ``sigma2_bc``, their unzeroed values under ``raw``, and under
    ``zeroed`` the names that were < 0. This is the one place the component arithmetic lives:
    :func:`ems_decomposition` and the H3 analysis both call it.
    """
    for name, v in (("ms_b", ms_b), ("ms_d", ms_d), ("ms_bc", ms_bc), ("v_bar", v_bar)):
        if not math.isfinite(v) or v < 0:
            raise ValueError(f"{name} must be finite and >= 0, got {v!r}")
    for name, v in (("coef_b", coef_b), ("coef_d", coef_d)):
        real = not isinstance(v, bool) and isinstance(v, (int, float, np.integer, np.floating))
        if not (real and math.isfinite(v) and v >= 1):
            raise ValueError(f"{name} must be a finite real >= 1, got {v!r}")
    raw = {
        "sigma2_b": (ms_b - ms_bc) / coef_b,
        "sigma2_d": (ms_d - ms_bc) / coef_d,
        "sigma2_bc": ms_bc - v_bar,
    }
    return {
        **{k: max(0.0, v) for k, v in raw.items()},
        "raw": raw,
        "zeroed": tuple(k for k, v in raw.items() if v < 0),
    }


def ems_decomposition(d: np.ndarray, v_bar: float) -> dict:
    """H3's expected-mean-squares random-effects estimator on a balanced grid (pr:1059-1067).

    ``d`` is (n_B, n_D): rows backbones, columns datasets, one d per cell (two-way layout without
    replication). With row means r̄_b, column means c̄_c and grand mean m::

        MS_B  = n_D Σ_b (r̄_b - m)² / (n_B - 1)
        MS_D  = n_B Σ_c (c̄_c - m)² / (n_D - 1)
        MS_BC = Σ (d_bc - r̄_b - c̄_c + m)² / ((n_B - 1)(n_D - 1))

    The components then come from :func:`h3_components`, with the balanced EMS coefficients
    ``coef_b = n_D`` and ``coef_d = n_B``. The result holds ``ms_b``, ``ms_d``, ``ms_bc``,
    ``n_b``, ``n_d``, ``v_bar`` and everything :func:`h3_components` returns.

    **The caller screens the grid.** Every d must be finite: a replicate with a ±inf d* (G10, a
    resampled cell whose s* is 0) raises ``ValueError`` by design, and the H3 analysis counts and
    discards every replicate with an s* = 0 cell rather than letting inf - inf into a mean
    square. A grid with an incomplete cell is not balanced; its mean squares without that cell
    (RD-B4) are computed by the H3 analysis, which then calls :func:`h3_components` itself with
    Henderson III's coefficients.
    """
    y = np.asarray(d, dtype=np.float64)
    if y.ndim != 2 or min(y.shape) < 2 or not np.isfinite(y).all():
        raise ValueError(f"d must be a finite (n_B >= 2, n_D >= 2) grid, got shape {y.shape}")
    n_b, n_d = y.shape
    m, rb, cd = y.mean(), y.mean(axis=1), y.mean(axis=0)
    ms_b = float(n_d * ((rb - m) ** 2).sum() / (n_b - 1))
    ms_d = float(n_b * ((cd - m) ** 2).sum() / (n_d - 1))
    resid = y - rb[:, None] - cd[None, :] + m
    ms_bc = float((resid**2).sum() / ((n_b - 1) * (n_d - 1)))
    return {
        "ms_b": ms_b,
        "ms_d": ms_d,
        "ms_bc": ms_bc,
        "n_b": n_b,
        "n_d": n_d,
        "v_bar": float(v_bar),
        **h3_components(ms_b, ms_d, ms_bc, v_bar, n_d, n_b),  # coef_b = n_D, coef_d = n_B
    }


# --------------------------------------------------------------------------- global gate


def spearman_brown(r_bar: float) -> float:
    """``R̂ = 2 r̄ / (1 + r̄)``, the split-half reliability stepped up to the full set (pr:1904).

    R̂ <= 0 means "not estimable" (the caller's rule); r̄ = -1 gives -inf, the limit.

    **The caller screens the splits.** r̄ must be a number in [-1, 1]. A split whose half-grid d
    vector is constant has an undefined Spearman (NaN), and a NaN r̄ raises ``ValueError`` by
    design: the global gate counts and discards such splits before averaging, rather than letting
    an undefined correlation into R̂.
    """
    if not -1.0 <= r_bar <= 1.0:
        raise ValueError(f"r_bar must be in [-1, 1], got {r_bar!r}")
    return -math.inf if r_bar == -1.0 else 2.0 * r_bar / (1.0 + r_bar)


# The 30 pinned disjoint seed splits of the global gate's disattenuation (pr:1902-1908): 3 ways to
# pick the single P seed x 10 ways to pick 3 of the 5 S seeds. Each entry is
# (A_P, A_S, B_P, B_S) = (1P; 3S) | (2P; 2S), P outer and S inner in itertools order, so
# SPLITS[0] = ((0,), (0, 1, 2), (1, 2), (3, 4)). R̂ uses their mean, so the order carries no weight.
Seeds = tuple[int, ...]
SPLITS: tuple[tuple[Seeds, Seeds, Seeds, Seeds], ...] = tuple(
    (
        (p,),
        s3,
        tuple(i for i in range(N_P) if i != p),
        tuple(i for i in range(N_S) if i not in s3),
    )
    for p in range(N_P)
    for s3 in itertools.combinations(range(N_S), 3)
)


def pooled_sd(acc_p: ArrayLike, acc_s: ArrayLike) -> float | np.ndarray:
    """``s_pooled = sqrt((SS_P + SS_S) / (n_P + n_S - 2))`` from sums of squares (pr:1786; G10).

    The runs are the **last axis** of each input (per-run accuracies, points), so one call serves
    a single cell (1-D) and a stack of bootstrap replicates ((B, n_P) with (B, n_S)); the leading
    shapes must agree. This equals ``sqrt(((n_P - 1) s_P² + (n_S - 1) s_S²) / (n_P + n_S - 2))``
    with ddof=1 variances, but a one-run arm contributes ``SS = 0`` instead of a NaN variance, so
    the 1P+3S split half gets ``sqrt(SS_S / 2)``. The SS are :func:`sum_sq`'s (X10b), so two
    constant arms give exactly 0.0, and :func:`cohen_d`'s zero test then sees a true zero. The one
    home of this arithmetic is :func:`cell_parts` (R-X10d); every other caller goes through it.
    Needs >= 1 run per arm and >= 3 in all. Returns a float for 1-D input.
    """
    p, s = np.asarray(acc_p, dtype=np.float64), np.asarray(acc_s, dtype=np.float64)
    if p.ndim < 1 or s.ndim < 1 or p.shape[:-1] != s.shape[:-1]:
        raise ValueError(f"pooled_sd: run axes must be last, got shapes {p.shape} and {s.shape}")
    n_p, n_s = p.shape[-1], s.shape[-1]
    if n_p < 1 or n_s < 1 or n_p + n_s < 3:
        raise ValueError(f"pooled_sd needs >= 1 run per arm and >= 3 in all, got {n_p} and {n_s}")
    out = np.sqrt((sum_sq(p) + sum_sq(s)) / (n_p + n_s - 2))
    return float(out) if out.ndim == 0 else out


CellParts = tuple[float | np.ndarray, float | np.ndarray, float | np.ndarray]


def cell_parts(acc_p: ArrayLike, acc_s: ArrayLike) -> CellParts:
    """The one Δ, s_pooled and d of a (resampled) cell: H1 (via cell_d), H3/H4 (secondary), H5
    (robustness) and benefit all call this.

    ``(Δ, s_pooled, d)`` with ``Δ = arm_mean(p) - arm_mean(s)``, ``s_pooled = pooled_sd(p, s)``
    and ``d = cohen_d(Δ, s_pooled)``, on the per-run accuracies (points). The runs are the **last
    axis**, with any matching leading shape, so one call serves a cell (1-D: three floats) and a
    stack of bootstrap replicates ((B, n_P) with (B, n_S): three (B,) arrays). X10c / R-X10d: Δ,
    s_pooled and d are spelled here once (X0.2), and s_pooled is returned because d alone cannot
    tell s* = 0 from s* > 0 at Δ* = 0 (both give d = 0.0), which H3 must (it discards a replicate
    with any s* = 0 before d*). Constant arms are exact (X10b): s_pooled is then exactly 0.0, so
    equal arms give d = 0.0 and different ones ±inf (G10), never a ratio of rounding residues.
    """
    sd = pooled_sd(acc_p, acc_s)  # validates the shapes before the means broadcast
    delta = arm_mean(acc_p) - arm_mean(acc_s)
    return delta, sd, cohen_d(delta, sd)


def cell_d(acc_p: ArrayLike, acc_s: ArrayLike) -> float | np.ndarray:
    """The d* of a (resampled) cell, ``cell_parts(acc_p, acc_s)[2]``, for a caller that needs d
    alone (H1's replicates, the global gate's split halves). Same axes and returns as
    :func:`cell_parts`."""
    return cell_parts(acc_p, acc_s)[2]


def half_d(acc_p: np.ndarray, acc_s: np.ndarray) -> float:
    """d on one split half, from its per-run accuracies (1-D, points; digest B G10, T13).

    :func:`cell_d` on the half: ``s_pooled`` is :func:`pooled_sd`, from sums of squares, so the
    1P+3S half gets ``sqrt(SS_S / 2)``; a ddof=1 variance of the one-run P arm would be NaN. A
    zero ``s_pooled`` follows :func:`cohen_d`.
    """
    p, s = _vector(acc_p, "acc_p"), _vector(acc_s, "acc_s")
    if p.size < 1 or s.size < 1 or p.size + s.size < 3 or not np.isfinite([*p, *s]).all():
        raise ValueError("half_d needs finite runs, >= 1 per arm and >= 3 in all")
    return cell_d(p, s)


# --------------------------------------------------------------------------- MC fragility


def order_band(b: int, q: float) -> tuple[int, int]:
    """The order-statistic band around the q-quantile of ``b`` replicates (RD-B2, report only).

    **``q`` is a fraction in (0, 1)**: ``order_band(10_000, 0.025)`` for the 2.5% bound.
    (:func:`pctl` takes a percent instead: ``pctl(x, 2.5)``.)

    ``(floor(bq - z√(bq(1-q))), ceil(bq + z√(bq(1-q))))`` with ``z = norm.ppf(0.975)``: the
    normal-approximation 95% range of Binomial(b, q), the number of replicates that fall below the
    true q-quantile. If a threshold lies between the sorted replicates at these two ranks, another
    stream could put the bound on its other side, so the bound is flagged "MC-fragile". It is
    reported, never decided on, and draws nothing. (10000, 0.025) -> (219, 281);
    (10000, 0.10) -> (941, 1059).
    """
    b = _int_at_least(b, 1, "b")
    if not 0.0 < q < 1.0:
        raise ValueError(f"q must be a fraction in (0, 1), got {q!r}")
    z = float(_sps.norm.ppf(0.975))
    centre, half = b * q, z * math.sqrt(b * q * (1.0 - q))
    return math.floor(centre - half), math.ceil(centre + half)
