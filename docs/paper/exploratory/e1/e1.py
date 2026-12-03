"""E1: does |U| beat the dimension product? (``docs/paper/exploratory-plan.md`` §3; r2 W1)

**Exploratory (pre-declared 2026-11-30); never a verdict.** Nothing here enters ``scorecard.py``'s
verdicts, the decision tree or the abstract's confirmatory sentence (plan §7). Written and tested
on synthetic fixtures on 2026-12-03, before any final result existed.

The statistic (plan §3)
-----------------------
μ's filed count |U| (``unstable_count``) sits near its ceiling ``n_modes`` = n_data · n_pred, the
dimension product (plan §2). E1 asks whether |U| ranks the benefit d better than that product::

    Δρ_E1 = ρ_pooled(|U|, d) − |ρ_pooled(n_modes, d)|

This is H5's Δρ_c with ``n_modes`` in place of a control (prereg line 1584), and everything about
it is H5's, copied so that nothing is chosen after the data:

* ρ_dom is ``stats.spearman`` over a domain's complete cells; ρ_pooled is ``stats.pooled`` with the
  cells used as weights (H1's estimator).
* The replicates are H5's own: ``analysis_rng(6)`` (``frozen.AID["h5"]``), B = 10,000, drawn by
  ``robustness._replicate`` in RD-B2's order, on ``robustness._layout``'s grid. ``n_modes`` is a
  fixed per-cell number, so evaluating it draws nothing: H5's replicates are unchanged and E1 is
  paired with H5's comparisons exactly. No new stream, so no seed is chosen.
* A domain undefined for |U| or ``n_modes`` is dropped for both (``robustness._paired``, the paired
  drop); a replicate with no defined domain is discarded and counted (controller ruling R-a).
* The one-sided 90% lower bound is the 10th percentile of the kept Δρ*_E1 (``stats.pctl``, numpy's
  "linear"; prereg line 1588, A50). The margin is ``frozen.H5_MARGIN`` = 0.10.
* The reading (plan §3's table) uses H5's own predicates, tie-aware by RD-B9:
  ``robustness._clears`` (Δρ̂ >= 0.10 and bound > 0) reads **beats** (T-E1-1);
  ``robustness._falsifies`` (bound <= 0) reads **ties or is beaten** (T-E1-2); neither reads **not
  separated** (T-E1-3); no defined domain on the full data reads **undefined** (T-E1-4).

Also reported, descriptively (plan §3): ρ_dom(n_modes, d) per domain, ρ_pooled(n_modes, d) and its
percentile 95% CI (2.5th and 97.5th, ``robustness.CI_PCTL``) over the same replicates, a replicate
whose pooled value is undefined being left out and counted; and, beside them, H1's ρ_dom(|U|, d)
and ρ_pooled(|U|, d) on the same cells.

A diagnostic of the declared statistic (fix round 1, not a new analysis):
``structural_concordant_replicates``, the number of H5's replicates in which |U| and ``n_modes``
give identical average ranks in every domain. It is computed from the cells a replicate holds and
the filed values, never from d. In such a replicate the two Spearman correlations are the same
double in every domain, so Δρ*_E1 = ρ − |ρ| <= 0 whatever d is. By plan §3's P0 facts (no
discordant pair; the only cross-dataset ``n_modes`` ties are audio's and helena__b3 = jannis__b2)
that is a replicate whose audio pick is one dataset twice and whose tabular pick lacks helena or
jannis: about ½ · 15/27 of them on the complete grid. Above a tenth of the kept replicates, it
forces the bound to <= 0, and so the reading to T-E1-2, before any benefit is known.

Faithfulness, before anything about ``n_modes`` is reported (plan §3)
--------------------------------------------------------------------
The script calls H5 exactly as ``scorecard.evaluate`` does (``robustness.h5`` on
``scorecard.load_inputs``' cells, ``robustness.filed_controls`` and the scorecard's C6), then
rebuilds H5's replicates in :func:`rebuild`, a mirror of ``robustness.h5``'s loop that adds
``n_modes`` beside C1-C6. E1 is reported only if the mirror gives H5's Δρ̂_c and bound for every
control C1-C6 **bit for bit** (``repr`` equality, the shortest string that round-trips a double),
and only if the final scorecard's ``scorecard.md`` prints those same values in its H5 table
(``scorecard.fmt``'s 4-dp strings): that ties E1 to the H5 run that was reported, so the
``scorecard.md`` is required and no ``reproduced: true`` is ever written without that comparison.
Otherwise ``e1.json`` says why, holds no E1 number, and the exit code is 1.

What it reads
-------------
The scorecard's H5 inputs, read by ``scorecard.load_inputs`` exactly as the final scorecard reads
them: ``ROOT/results/results.csv``, ``ROOT/results/cells.csv``, ``ROOT/runs/*/`` (``config.yaml``,
``train_summary.json``, ``mediators.jsonl``, ``eval/primary.json``) and ``ROOT/configs/``; μ and
``n_modes`` from ``prereg/predictions-v1.csv`` as filed (sha256-checked by
``frozen.load_predictions``). It refuses partial runs as the final scorecard does
(``scorecard._require_complete_runs``). And the final scorecard's ``scorecard.md``, required
(``--scorecard``, default ``ROOT/results/scorecard.md``).

What it writes
--------------
Into ``--out``: ``e1.json`` (``jepa_mu.utils.hashing.canonical_json``; numbers as strings: the
printed 4-dp string the results template copies, and the exact ``repr`` beside it) and
``digest.txt`` (``sha256sum`` format, the sha256 of ``e1.json``). ``e1.json``'s ``e1`` block holds
the template's ``{{e1.…}}`` fields: ``delta``, ``bound``, ``rho_modes``, ``ci.lo``, ``ci.hi``,
``reason``, and the ``reading`` and ``template`` it selects. Give E1 its own ``--out``: E2 and E5
write a ``digest.txt`` too, so an ``--out`` whose ``digest.txt`` lists another file is refused.

Run it as::

    uv run --frozen --offline --no-sync python -I docs/paper/exploratory/e1/e1.py \\
        --root <repo-root> --out <dir>

Exit codes: 0 reported; 1 with an ``e1.json``: not reported (faithfulness failed, it says why);
1 without one: the scorecard's own refusal of partial or inconsistent inputs (its ``ValueError``);
2: a required input is missing (a top-level input, a per-run file, ``scorecard.md``) or ``--out``
holds another script's digest. Nothing is written on 2.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np

from jepa_mu.analysis import benefit, frozen, robustness, scorecard, stats
from jepa_mu.analysis.benefit import CellInput
from jepa_mu.analysis.frozen import AID, B_MAIN, DOMAIN_ORDER
from jepa_mu.analysis.robustness import CI_PCTL, CONTROLS, H5_BOUND_PCTL
from jepa_mu.analysis.stats import N_P
from jepa_mu.runner.resolve import ConfigError
from jepa_mu.utils.hashing import canonical_json, sha256_file, write_sha256_manifest
from jepa_mu.utils.log import atomic_write_bytes

LABEL = "Exploratory (pre-declared 2026-11-30); never a verdict"
PLAN = "docs/paper/exploratory-plan.md §3"
MODES = "n_modes"  # the predictions-v1.csv column: n_data · n_pred, the dimension product (§2)
STATS = (*CONTROLS, MODES)  # H5's six controls, then the dimension product, on one replicate
H5_AID = AID["h5"]  # H5's stream, analysis_rng(6); E1 creates no stream of its own (plan §3)
OUT_JSON, DIGEST = "e1.json", "digest.txt"
# results-template §0.3: domain keys in prose
PROSE: Mapping[str, str] = MappingProxyType(
    {"ts": "time series", "audio": "audio", "tab": "tabular"}
)
TEMPLATES: Mapping[str, str] = MappingProxyType(
    {
        "beats": "T-E1-1",
        "ties_or_beaten": "T-E1-2",
        "not_separated": "T-E1-3",
        "undefined": "T-E1-4",
    }
)
CODE = (robustness, stats, scorecard, benefit, frozen)  # the modules E1's numbers depend on
fmt = scorecard.fmt  # the scorecard's printed number (4 dp, "undefined" for NaN)


# --------------------------------------------------------------------------- the rebuild


@dataclass(frozen=True)
class Rebuilt:
    """H5's comparisons rebuilt on H5's replicates, with ``n_modes`` beside C1-C6."""

    b: int
    delta: Mapping[str, float]  # STATS -> Δρ̂ on the full data; NaN when no domain is defined
    bound: Mapping[str, float]  # STATS -> 10th percentile of the kept Δρ*; NaN when none is kept
    dropped: Mapping[str, tuple[str, ...]]  # STATS -> full-data paired drops
    discarded: Mapping[str, int]  # STATS -> replicates with no defined domain
    kept: Mapping[str, tuple[float, ...]]  # STATS -> the kept Δρ*, in replicate order
    rho_mu: Mapping[str, float]  # full data: ρ_dom(|U|, d), the layout's domains
    rho_modes: Mapping[str, float]  # full data: ρ_dom(n_modes, d)
    weights: Mapping[str, int]  # full data: the complete cells per domain
    pooled_modes: tuple[float, ...]  # ρ_pooled(n_modes, d)* of each replicate where it is defined
    ci_modes: tuple[float, float]  # its percentile 95% CI; NaN when no replicate defines it
    # replicates where |U| and n_modes give identical average ranks in every domain (never d)
    concordant: int


def rebuild(
    cells: Sequence[CellInput],
    controls: Mapping[str, Mapping[str, float]],
    c6: Mapping[str, Sequence[float]],
    *,
    b: int = B_MAIN,
) -> Rebuilt:
    """``robustness.h5``'s point estimates and replicate loop, mirrored line for line, with
    ``n_modes`` evaluated as one more fixed per-cell statistic on every replicate.

    The arguments are ``robustness.h5``'s. The layout, the input checks, the replicate draw, the
    paired drop and the percentile are H5's own functions, called; only ``h5``'s two inner
    closures (``values`` and ``rhos``) are mirrored, because they cannot be imported. ``n_modes``
    draws nothing, so the stream is consumed exactly as H5 consumes it.
    """
    layout = robustness._layout(cells)
    b = robustness._b(b)
    fixed, c6_runs = robustness._check_h5_inputs(layout, controls, c6)
    modes = {c.cell_id: robustness._filed(c, MODES) for dom in layout for c in dom.cells}

    def values(name: str, copies: Sequence[robustness._Copy]) -> list[float]:
        if name == "C6":
            # RD-B2: C6 from the same resampled P seeds ``ip`` as d (as robustness.h5).
            return [float(c6_runs[x.cell.cell_id][x.ip].mean()) for x in copies]
        if name == MODES:
            return [modes[x.cell.cell_id] for x in copies]
        return [fixed[name][x.cell.cell_id] for x in copies]

    def rhos(copies_by_dom: Mapping[str, Sequence[robustness._Copy]]):
        rho_mu, rho_c, w = {}, {n: {} for n in STATS}, {}
        for dom, copies in copies_by_dom.items():
            d = [x.d for x in copies]
            rho_mu[dom] = stats.spearman([x.cell.mu for x in copies], d)
            for n in STATS:
                rho_c[n][dom] = stats.spearman(values(n, copies), d)
            w[dom] = len(copies)
        return rho_mu, rho_c, w

    # The full data: d as benefit computed it, C6 the mean over all 3 seeds (as robustness.h5).
    every = np.arange(N_P)
    full = {
        dom.name: [robustness._Copy(c, c.benefit.d, every) for c in dom.cells] for dom in layout
    }
    rho_mu, rho_c, w = rhos(full)
    delta, dropped = {}, {}
    for n in STATS:
        dl, dropped[n] = robustness._paired(rho_mu, rho_c[n], w)
        delta[n] = math.nan if dl is None else dl

    # H5's stream and replicates (RD-B2): replicates outermost, one shared replicate for all.
    rng = stats.analysis_rng(H5_AID)
    kept: dict[str, list[float]] = {n: [] for n in STATS}
    pooled_modes: list[float] = []
    concordant = 0
    for _ in range(b):
        rep = robustness._replicate(rng, layout)
        rmu, rc, rw = rhos(rep)
        # Diagnostic (fix round 1): the same weak order under |U| and n_modes in every domain,
        # read off the replicate's cells and the filed values only; Δρ*_E1 <= 0 there for any d.
        concordant += all(
            np.array_equal(
                stats.rank_avg([x.cell.mu for x in copies]), stats.rank_avg(values(MODES, copies))
            )
            for copies in rep.values()
        )
        for n in STATS:
            dl, _ = robustness._paired(rmu, rc[n], rw)
            if dl is not None:  # else: no defined domain, discarded and counted (ruling R-a)
                kept[n].append(dl)
        p = stats.pooled(rc[MODES], rw)  # descriptive: H1's estimator on n_modes
        if not math.isnan(p):
            pooled_modes.append(p)

    bound = {}
    for n in STATS:
        s = np.sort(np.array(kept[n], dtype=np.float64))
        bound[n] = math.nan if s.size == 0 else stats.pctl(s, H5_BOUND_PCTL)
    ci = (
        (stats.pctl(pooled_modes, CI_PCTL[0]), stats.pctl(pooled_modes, CI_PCTL[1]))
        if pooled_modes
        else (math.nan, math.nan)
    )
    return Rebuilt(
        b=b,
        delta=MappingProxyType(delta),
        bound=MappingProxyType(bound),
        dropped=MappingProxyType(dropped),
        discarded=MappingProxyType({n: b - len(kept[n]) for n in STATS}),
        kept=MappingProxyType({n: tuple(v) for n, v in kept.items()}),
        rho_mu=MappingProxyType(rho_mu),
        rho_modes=MappingProxyType(rho_c[MODES]),
        weights=MappingProxyType(w),
        pooled_modes=tuple(pooled_modes),
        ci_modes=ci,
        concordant=concordant,
    )


# --------------------------------------------------------------------------- the reading


def reading(delta: float, bound: float) -> tuple[str, str]:
    """Plan §3's reading rule and its results-template sentence, ``(reading, template)``.

    Undefined when the full data has no defined domain (Δρ̂ NaN). Otherwise H5's predicates, tie-
    aware by RD-B9: bound <= 0 ties or is beaten; Δρ̂ >= 0.10 and bound > 0 beats; else not
    separated. An undefined bound meets neither clause, as in H5, so it reads not separated.
    """
    if math.isnan(delta):
        r = "undefined"
    elif robustness._falsifies(bound):
        r = "ties_or_beaten"
    elif robustness._clears(delta, bound):
        r = "beats"
    else:
        r = "not_separated"
    return r, TEMPLATES[r]


def _exact(x: float) -> str:
    """The exact double as the shortest string that round-trips (``nan`` for NaN)."""
    return repr(float(x))


def _listed(items: Sequence[str]) -> str:
    """results-template §0.3's ``{{list: X}}``: "A", "A and B", "A, B and C"."""
    if len(items) < 2:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _reason(m: Rebuilt) -> str:
    if not m.weights:
        return "no grid cell is complete, so no domain has a d to rank"
    return (
        "on the full data no domain has both Spearman(|U|, d) and Spearman(n_modes, d) defined "
        f"({_listed([PROSE[d] for d in m.dropped[MODES]])} dropped)"
    )


def _e1_fields(m: Rebuilt) -> tuple[dict, dict]:
    """E1's block, printed (``scorecard.fmt``) and exact (``repr``)."""
    delta, bound = m.delta[MODES], m.bound[MODES]
    r, template = reading(delta, bound)
    numbers = {
        "delta": delta,
        "bound": bound,
        "rho_modes": stats.pooled(m.rho_modes, m.weights),
        "rho_pooled_mu": stats.pooled(m.rho_mu, m.weights),
    }
    per_domain = {
        "rho_dom_modes": {dom: m.rho_modes.get(dom, math.nan) for dom in DOMAIN_ORDER},
        "rho_dom_mu": {dom: m.rho_mu.get(dom, math.nan) for dom in DOMAIN_ORDER},
    }
    ci = {"lo": m.ci_modes[0], "hi": m.ci_modes[1]}
    printed: dict = {k: fmt(v) for k, v in numbers.items()}
    exact: dict = {k: _exact(v) for k, v in numbers.items()}
    printed["ci"] = {k: fmt(v) for k, v in ci.items()}
    exact["ci"] = {k: _exact(v) for k, v in ci.items()}
    for key, by_dom in per_domain.items():
        printed[key] = {dom: fmt(v) for dom, v in by_dom.items()}
        exact[key] = {dom: _exact(v) for dom, v in by_dom.items()}
    printed.update(
        reading=r,
        template=template,
        reason=_reason(m) if r == "undefined" else None,
        dropped=list(m.dropped[MODES]),
        discarded_replicates=m.discarded[MODES],
        ci_discarded_replicates=m.b - len(m.pooled_modes),
        weights=dict(m.weights),
        structural_concordant_replicates=m.concordant,
    )
    return printed, exact


# --------------------------------------------------------------------------- faithfulness


def _cells(line: str) -> list[str]:
    return [s.strip() for s in line.strip().strip("|").split("|")]


def _h5_table(md: str) -> dict[str, tuple[str, str]] | None:
    """scorecard.md's H5 table as ``{control: (Δρ̂, 90% bound)}``, the printed strings; None when
    the report has no "## H5" section with a table headed Control, Δρ̂ and 90% bound."""
    lines = md.splitlines()
    start = next((i for i, s in enumerate(lines) if s.startswith("## H5")), None)
    if start is None:
        return None
    for i in range(start + 1, len(lines)):
        if lines[i].startswith("## "):
            return None
        head = _cells(lines[i]) if lines[i].startswith("|") else []
        if {"Control", "Δρ̂", "90% bound"} <= set(head):
            k_c, k_d, k_b = (head.index(h) for h in ("Control", "Δρ̂", "90% bound"))
            table = {}
            for row in lines[i + 2 :]:  # past the header's |---| line
                if not row.startswith("|"):
                    break
                c = _cells(row)
                table[c[k_c]] = (c[k_d], c[k_b])
            return table
    return None


def _printed_check(md: str | None, h5: robustness.H5Result) -> dict:
    """Does scorecard.md print H5's Δρ̂_c and bound for every control? Without one the comparison
    is not made, and so it has not passed: E1 is never reported without it (fix round 1, I2)."""
    if md is None:
        return {
            "checked": False,
            "passed": False,
            "detail": "no scorecard.md: the printed-value comparison is required before E1 is "
            "reported (plan §3)",
        }
    table = _h5_table(md)
    if table is None:
        return {
            "checked": True,
            "passed": False,
            "detail": "scorecard.md has no H5 table (a '## H5' section, columns Control, Δρ̂ and "
            "90% bound)",
        }
    off = []
    for n in CONTROLS:
        want = (fmt(h5.delta_rho[n]), fmt(h5.bound[n]))
        got = table.get(n)
        if got != want:
            shown = "no row" if got is None else f"Δρ̂ {got[0]}, bound {got[1]}"
            off.append(f"{n} prints {shown}, rebuilt Δρ̂ {want[0]}, bound {want[1]}")
    if off:
        return {
            "checked": True,
            "passed": False,
            "detail": "scorecard.md's H5 table does not print the rebuilt values: "
            + "; ".join(off),
        }
    return {
        "checked": True,
        "passed": True,
        "detail": "every control's printed Δρ̂ and 90% bound match",
    }


def evaluate(inputs: scorecard.Inputs, *, scorecard_md: str | None, b: int | None = None) -> dict:
    """The faithfulness check, then E1 if it passed (``e1``/``e1_exact`` None otherwise).

    ``inputs`` is ``scorecard.load_inputs``' object. H5 is called exactly as
    ``scorecard.evaluate`` calls it; ``b`` overrides B as there (its frozen B when None, the only
    value ``main``'s CLI uses). ``scorecard_md`` is the text of the final scorecard.md to
    cross-check; None withholds E1, because the printed-value comparison is part of the check.
    """
    cells = list(inputs.cells)
    kw = {} if b is None else {"b": b}
    controls = robustness.filed_controls(cells)
    h5 = robustness.h5(cells, controls, inputs.c6, **kw)  # scorecard.evaluate's own call
    mine = rebuild(cells, controls, inputs.c6, b=B_MAIN if b is None else b)

    rows, off = {}, []
    for n in CONTROLS:
        h = [_exact(h5.delta_rho[n]), _exact(h5.bound[n])]
        e = [_exact(mine.delta[n]), _exact(mine.bound[n])]
        rows[n] = {
            "delta_rho": fmt(h5.delta_rho[n]),
            "bound": fmt(h5.bound[n]),
            "h5_exact": h,
            "e1_exact": e,
            "bit_equal": h == e,
        }
        if h != e:
            off.append(f"{n} (H5 {h[0]}, {h[1]}; rebuilt {e[0]}, {e[1]})")
    why = []
    if off:
        why.append("H5's Δρ̂ or bound not reproduced bit for bit: " + "; ".join(off))
    printed = _printed_check(scorecard_md, h5)
    if printed["passed"] is False:
        why.append(printed["detail"])
    reproduced = not why
    e1, e1_exact = _e1_fields(mine) if reproduced else (None, None)
    return {
        "analysis": "E1",
        "plan": PLAN,
        "label": LABEL,
        "b": mine.b,
        "analysis_id": H5_AID,
        "faithfulness": {
            "reproduced": reproduced,
            "controls": rows,
            "scorecard_md": printed,
            "not_reported_because": "; ".join(why) if why else None,
        },
        "e1": e1,
        "e1_exact": e1_exact,
    }


# --------------------------------------------------------------------------- CLI


def _shared_out(out: Path) -> str | None:
    """Why ``out`` belongs to another script, or None: its ``digest.txt`` lists a file other than
    ``e1.json`` (E2 and E5 write a ``digest.txt`` too; review M3). E1's own re-run is allowed."""
    digest = out / DIGEST
    if not digest.is_file():
        return None
    listed = [ln.split("  ", 1)[-1] for ln in digest.read_text(encoding="utf-8").splitlines() if ln]
    others = [name for name in listed if name != OUT_JSON]
    if not others:
        return None
    return (
        f"--out {out} holds another script's {DIGEST} (it lists {', '.join(others)}); give E1 its "
        "own --out"
    )


def main(argv: Sequence[str] | None = None, *, b: int | None = None) -> int:
    """The CLI. ``b`` is for tests only (a small B); the command line always runs the frozen B."""
    parser = argparse.ArgumentParser(
        prog="python -I docs/paper/exploratory/e1/e1.py",
        description=f"E1 ({PLAN}): |U| against n_modes on H5's replicates. {LABEL}.",
    )
    parser.add_argument(
        "--root", type=Path, required=True, help="holds results/, runs/, configs/ (as scorecard)"
    )
    parser.add_argument("--out", type=Path, required=True, help="directory for e1.json, digest.txt")
    parser.add_argument(
        "--scorecard",
        type=Path,
        default=None,
        help="the final scorecard.md whose H5 table is cross-checked (default "
        "ROOT/results/scorecard.md); required: E1 runs after the final scorecard",
    )
    args = parser.parse_args(argv)
    root, results = args.root, args.root / "results"
    md_path = args.scorecard if args.scorecard is not None else results / scorecard.SCORECARD
    required = [results / "results.csv", results / "cells.csv", root / "runs", root / "configs"]
    required.append(frozen.PREDICTIONS)
    missing = [p for p in required if not p.exists()]
    if not md_path.is_file():  # I2, M2: the reported scorecard, a file, before anything is read
        missing.append(md_path)
    if missing:
        listed = ", ".join(str(p) for p in missing)
        print(f"e1: refusing: required input missing: {listed}", file=sys.stderr)
        if not md_path.is_file():
            print(
                "e1: the final scorecard's report is required (plan §3: E1 reproduces the reported "
                "H5); run the scorecard first, or name its report with --scorecard",
                file=sys.stderr,
            )
        return 2
    if why := _shared_out(args.out):  # M3: E2 and E5 write a digest.txt too
        print(f"e1: refusing: {why}", file=sys.stderr)
        return 2

    try:
        inputs = scorecard.load_inputs(
            results_csv=results / "results.csv",
            cells_csv=results / "cells.csv",
            runs_root=root / "runs",
            configs=root / "configs",
        )
    except FileNotFoundError as e:  # M1: a per-run train_summary.json or eval/primary.json
        print(f"e1: refusing: required input missing: {e.filename}", file=sys.stderr)
        return 2
    except ConfigError as e:
        # M1 (fix round 2): a missing per-run config.yaml reaches here as resolve._load's
        # ConfigError("no config file …"), raised from None over the FileNotFoundError, which stays
        # its __context__. Any other ConfigError (a malformed config) is the scorecard's own
        # refusal and propagates.
        if not isinstance(e.__context__, FileNotFoundError):
            raise
        print(f"e1: refusing: required input missing: {e.__context__.filename}", file=sys.stderr)
        return 2
    scorecard._require_complete_runs(inputs)  # the final scorecard refuses partial runs; so does E1
    md_bytes = md_path.read_bytes()
    doc = evaluate(inputs, b=b, scorecard_md=md_bytes.decode("utf-8"))
    doc["inputs"] = {
        "results.csv": sha256_file(results / "results.csv"),
        "cells.csv": sha256_file(results / "cells.csv"),
        "predictions-v1.csv": sha256_file(frozen.PREDICTIONS),
        "scorecard.md": hashlib.sha256(md_bytes).hexdigest(),
    }
    doc["code"] = {
        Path(__file__).name: sha256_file(Path(__file__)),
        **{Path(m.__file__).name: sha256_file(Path(m.__file__)) for m in CODE},
    }

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    path = out / OUT_JSON
    atomic_write_bytes(path, canonical_json(doc).encode("utf-8"))
    write_sha256_manifest([path], root=out, out=out / DIGEST)
    if doc["e1"] is None:
        why = doc["faithfulness"]["not_reported_because"]
        print(f"e1: not reported: {why}", file=sys.stderr)
    else:
        e1 = doc["e1"]
        print(
            f"e1: {e1['template']} ({e1['reading']}): Δρ̂_E1 = {e1['delta']}, one-sided 90% lower "
            f"bound {e1['bound']}; ρ_pooled(n_modes) = {e1['rho_modes']} "
            f"(95% CI [{e1['ci']['lo']}, {e1['ci']['hi']}])"
        )
    print(path)
    print(out / DIGEST)
    return 0 if doc["faithfulness"]["reproduced"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
