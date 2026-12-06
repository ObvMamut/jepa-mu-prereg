"""The paper's figures as data: tidy CSVs plus pgfplots snippets (docs/paper/outline.md §5).

Spec: ``docs/paper/outline.md`` §5 (the figure plan) and §3.3 (experiment -> section -> figure);
04 §7 (what each statistic is) and §7.8 (the exports). The how-to and the why for each figure are
in ``docs/paper/figures.md``.

Why CSV + pgfplots, and no plotting library
-------------------------------------------
The environment is frozen while the grid runs: the preflight fingerprints ``uv.lock`` and the
installed set, so adding matplotlib mid-grid would change what the running grid was checked
against. So this module draws nothing. Per figure it writes

* one or more **tidy CSVs** holding exactly the values the figure plots (one row per mark), and
* one **self-contained pgfplots snippet** (``.tex``) that plots those CSVs. LaTeX draws the
  figure when the paper compiles; the paper ``\\input``s the snippet inside a ``figure``.

The CSVs are the figure's audit trail: a reviewer can check any mark against them, and they can
be re-plotted with any tool later. The snippets read them through ``\\jepafigdir`` (default
``.``), so the paper sets one macro to point at the folder.

Assembly only
-------------
As in the scorecard, every statistic belongs to the module that computes it (X0.2). The marks
come from the scorecard's exports (``grid.csv``, ``benefit.csv``, ``predictors.csv``), read with
their headers checked against the package's own column constants. The verdict layers (the H1
summary, H2's balanced accuracies, H3, H4's links, H5, anchor OK) come from a
``scorecard.Verdicts``, passed in. ``verdict_layers`` evaluates it from a root and binds it twice:
to the exact export bytes the marks are drawn from, and to the committed ``scorecard.md``.
Nothing here compares a statistic with a threshold or recomputes a CI. The one number computed
here is the Arm P and Arm S mean accuracy of F2's floor panel, which the exports do not carry; it
uses ``stats.arm_mean`` (benefit's own mean) and is checked against the exported Δ to 1e-9.

What each figure keeps
----------------------
Flagged cells stay in every figure, marked (04:972: a collapsed representation is exactly what
low μ predicts). Incomplete cells (RD-B4) stay too, drawn hollow: the rank statistics drop them,
and a reader should see what was dropped. A gate-3-dropped slot (``in_grid=false``, not an anchor)
is in no figure. The anchors appear only as context (F5, F8).

Determinism
-----------
The same inputs give byte-identical files: rows are ordered by ``DOMAIN_ORDER`` then the cells.csv
position, floats are written with ``repr`` (round-trip exact), and nothing records a time. Each
snippet's header names the sha256 of the exports it was built from.
"""

from __future__ import annotations

import csv
import hashlib
import io
import itertools
import math
import re
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np

from jepa_mu.analysis import benefit, confirm, p1, scorecard, stats
from jepa_mu.analysis.frozen import (
    B_H3,
    DOMAIN_ORDER,
    H1_RHO_DOM,
    H2_BA,
    H2_FALSIFY_LB,
    H2_MIN_RESOLVABLE,
    H2_MIN_SCORED,
    H3_SHARE,
    H4_FAIL,
    H4_HOLD,
    H4_MED_MARGIN,
    H5_MARGIN,
    T_B,
    THETA_STAR,
)
from jepa_mu.analysis.robustness import CONTROLS, H5_BOUND_PCTL
from jepa_mu.analysis.secondary import (
    BACKBONES,
    COMPONENTS,
    H3_MIN_ORDER_DOMAINS,
    T_B_ORDER,
    AnchorResult,
)
from jepa_mu.mediators.snapshots import Snapshot
from jepa_mu.runner.p1 import SMOKE_RUN_IDS, SMOKE_SUFFIXES
from jepa_mu.runner.plan import GRID_ANCHORS
from jepa_mu.utils.log import atomic_write_bytes, encode_csv_line

# The exports and their headers, from the constants that write them (never retyped).
EXPORT_COLUMNS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "grid.csv": benefit.GRID_COLUMNS,
        "benefit.csv": scorecard.BENEFIT_CSV_COLUMNS,
        "predictors.csv": scorecard.PREDICTOR_COLUMNS,
    }
)
if tuple(EXPORT_COLUMNS) != scorecard.EXPORTS:  # pragma: no cover - an import-time invariant
    raise ImportError("figures.EXPORT_COLUMNS must name exactly scorecard.EXPORTS")

PREVIEW = "figures-preview.tex"
DOMAIN_NAME = MappingProxyType({"ts": "Time series", "audio": "Audio", "tab": "Tabular"})
CONTROL_NAME = MappingProxyType(
    {
        "C1": "C1 dataset size",
        "C2": "C2 spectral-decay slope",
        "C3": "C3 intrinsic dimension",
        "C4": "C4 data-side-only $\\mu$",
        "C5": "C5 predictor-side-only $\\mu$",
        "C6": "C6 one-epoch rank slope",
    }
)
if tuple(CONTROL_NAME) != CONTROLS:  # pragma: no cover
    raise ImportError("figures.CONTROL_NAME must label exactly robustness.CONTROLS")
SHARE_ROWS = (  # F6's rows: H3's tested quantity first, then its three components
    ("main", "Main effects ($\\sigma^2_B+\\sigma^2_D$)"),
    ("backbone", "Backbone ($\\sigma^2_B$)"),
    ("dataset", "Dataset ($\\sigma^2_D$)"),
    ("interaction", "Interaction ($\\sigma^2_{BC}$)"),
)
_COMPONENT_OF = MappingProxyType(  # by name, never by COMPONENTS' order
    {"backbone": "sigma2_b", "dataset": "sigma2_d", "interaction": "sigma2_bc"}
)
if set(_COMPONENT_OF.values()) != set(COMPONENTS):  # pragma: no cover
    raise ImportError("figures._COMPONENT_OF must map exactly secondary.COMPONENTS")
STRIP_LINKS = ("L1", "L2", "mediation")
STRIP_CODE = MappingProxyType({"holds": 0, "fails": 1, "indeterminate": 2})  # else 3: no call
_POINTS = benefit.POINTS
_DIGEST = 12

# A text cell must survive pgfplots' CSV reader (no quoting: no comma, no quote) and TeX (no
# special character). Underscores are allowed in identifiers (cell ids); the columns a snippet
# typesets from a CSV carry none (``_typeset_safe``).
_TEXT = re.compile(r"[A-Za-z0-9_ .;:()+\-=/]+")


# --------------------------------------------------------------------------- tables


@dataclass(frozen=True)
class Table:
    """One tidy CSV: ``name`` is its file name, one row per plotted mark."""

    name: str
    columns: tuple[str, ...]
    rows: tuple[tuple[object, ...], ...]

    def to_bytes(self) -> bytes:
        out = [encode_csv_line(self.columns)]
        for row in self.rows:
            if len(row) != len(self.columns):
                raise ValueError(
                    f"{self.name}: a row of {len(row)} cells, {len(self.columns)} columns"
                )
            out.append(encode_csv_line([_cell(self.name, v) for v in row]))
        return b"".join(out)


def _cell(name: str, v: object) -> str:
    """One figure-CSV cell, in spellings pgfplots reads: NaN/None -> ``nan``, ±inf -> ``inf``,
    bools -> 0/1, floats by ``repr`` (exact), text checked against ``_TEXT``."""
    if v is None:
        return "nan"
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        x = float(v)
        if math.isnan(x):
            return "nan"
        if math.isinf(x):
            return "inf" if x > 0 else "-inf"
        return repr(x)
    if isinstance(v, str):
        if not _TEXT.fullmatch(v):
            raise ValueError(f"{name}: text cell {v!r} is not pgfplots/TeX-safe")
        return v
    raise TypeError(f"{name}: unsupported cell type {type(v).__name__}")


def _table(name: str, columns: Sequence[str], rows: Iterable[Mapping[str, object]]) -> Table:
    return Table(name, tuple(columns), tuple(tuple(r[c] for c in columns) for r in rows))


@dataclass(frozen=True)
class Figure:
    """One paper figure: its tables, the pgfplots snippet that plots them, and its caption
    draft (hedged: it holds under every outcome branch of outline §4)."""

    stem: str
    tables: tuple[Table, ...]
    tex: str
    caption: str


# --------------------------------------------------------------------------- the exports


@dataclass(frozen=True)
class Exports:
    """The scorecard's three exports, rows as strings, headers checked. ``raw`` holds the exact
    bytes the rows were parsed from: ``verdict_layers`` compares those bytes, never a second read
    of the folder, so the marks and the check are one read. ``digests`` holds each file's sha256
    (12 hex) for the snippets' headers."""

    grid: tuple[Mapping[str, str], ...]
    benefit: tuple[Mapping[str, str], ...]
    predictors: tuple[Mapping[str, str], ...]
    raw: Mapping[str, bytes]
    digests: Mapping[str, str]


def _parse(name: str, data: bytes) -> tuple[Mapping[str, str], ...]:
    reader = csv.reader(io.StringIO(data.decode("utf-8"), newline=""))
    header = next(reader, None)
    want = EXPORT_COLUMNS[name]
    if header is None or tuple(header) != want:
        raise ValueError(
            f"{name}: header {header!r} is not the exported columns {list(want)!r} (re-run the "
            "scorecard: python -I -m jepa_mu.analysis.scorecard)"
        )
    rows = []
    for n, cells in enumerate(reader, start=2):
        if len(cells) != len(want):
            raise ValueError(f"{name}:{n}: {len(cells)} cells, {len(want)} columns")
        rows.append(MappingProxyType(dict(zip(want, cells, strict=True))))
    if not rows:  # every export has a row per run or cell; an empty one is a failed write
        raise ValueError(f"{name}: no data row (re-run the scorecard)")
    return tuple(rows)


def exports_from_bytes(data: Mapping[str, bytes]) -> Exports:
    """The exports from their bytes (``{file name: bytes}``), headers checked; refuses a file
    with no data row."""
    missing = [n for n in EXPORT_COLUMNS if n not in data]
    if missing:
        raise ValueError(f"missing export(s): {missing}")
    return Exports(
        grid=_parse("grid.csv", data["grid.csv"]),
        benefit=_parse("benefit.csv", data["benefit.csv"]),
        predictors=_parse("predictors.csv", data["predictors.csv"]),
        raw=MappingProxyType({n: bytes(data[n]) for n in EXPORT_COLUMNS}),
        digests=MappingProxyType(
            {n: hashlib.sha256(data[n]).hexdigest()[:_DIGEST] for n in EXPORT_COLUMNS}
        ),
    )


def read_exports(in_dir: Path) -> Exports:
    """``grid.csv``, ``benefit.csv`` and ``predictors.csv`` from ``in_dir`` (the scorecard's
    ``results/``), headers checked. Each file is read once; every later step uses these bytes."""
    data = {}
    for name in EXPORT_COLUMNS:
        path = Path(in_dir) / name
        if not path.is_file():
            raise FileNotFoundError(
                f"{path}: missing (python -I -m jepa_mu.analysis.scorecard writes it at P7)"
            )
        data[name] = path.read_bytes()
    return exports_from_bytes(data)


# --------------------------------------------------------------------------- the verdict layers


def verdict_layers(root: Path, ex: Exports) -> scorecard.Verdicts:
    """The scorecard's verdicts for the exports ``ex``, evaluated from ``root`` exactly as the
    final scorecard evaluates them (``scorecard.load_inputs`` + ``evaluate``), and bound twice:

    1. the exports regenerated from ``root`` (into a temporary folder, never into ``results/``)
       must be byte-identical to ``ex.raw``, the bytes the marks are drawn from. Comparing
       against those bytes, not a second read of the folder, means a scorecard that rewrites
       ``results/`` meanwhile cannot slip fresh verdicts beside stale marks;
    2. the report those verdicts render must be byte-identical to the committed
       ``root/results/scorecard.md``, so every verdict layer is the one the paper reports, not a
       re-derivation by code changed since (the final render records no time).

    Raises ``ValueError`` on either mismatch: re-run the scorecard, then the figures. Runs every
    bootstrap the scorecard runs (CPU only)."""
    root = Path(root)
    results = root / "results"
    inputs = scorecard.load_inputs(
        results_csv=results / "results.csv",
        cells_csv=results / "cells.csv",
        runs_root=root / "runs",
        configs=root / "configs",
    )
    with tempfile.TemporaryDirectory(prefix="jepa-figures-") as tmp:
        scorecard.exports(inputs, Path(tmp))
        for name in EXPORT_COLUMNS:
            if (Path(tmp) / name).read_bytes() != ex.raw[name]:
                raise ValueError(
                    f"the {name} the figures read is not the {name} that {root} regenerates: "
                    "re-run the scorecard so the marks and the verdicts come from one grid"
                )
    verdicts = scorecard.evaluate(inputs)
    committed = results / scorecard.SCORECARD
    if not committed.is_file():
        raise ValueError(f"{committed}: missing; the verdict layers bind to the committed report")
    if committed.read_bytes() != scorecard.render(verdicts, inputs, interim=None).encode("utf-8"):
        raise ValueError(
            f"{committed} is not the report these verdicts render: the code or the inputs changed "
            "since it was written; re-run the scorecard, then the figures"
        )
    return verdicts


def smoke_logs(root: Path) -> dict[str, list[Snapshot]]:
    """The smoke pair's snapshots, ``{run suffix: snapshots}``, from ``root/runs/<run>/`` (F8's
    left panel). Refuses a run with no snapshot."""
    out = {}
    for suffix, run_id in zip(SMOKE_SUFFIXES, SMOKE_RUN_IDS, strict=True):
        path = Path(root) / "runs" / run_id / scorecard.MEDIATORS
        snaps = p1.read_snapshots(path)
        if not snaps:
            raise ValueError(f"{path}: no snapshots for the smoke pair's -{suffix} run")
        out[suffix] = list(snaps)
    return out


# --------------------------------------------------------------------------- reading cells


def _float(row: Mapping[str, str], col: str) -> float:
    """An exported number: ``""`` (None or NaN, ``format_cell``) -> NaN."""
    v = row[col]
    if v == "":
        return math.nan
    try:
        return float(v)
    except ValueError:
        raise ValueError(f"{row.get('cell_id', '?')}: {col} {v!r} is not a number") from None


def _bool(row: Mapping[str, str], col: str, spelling: tuple[str, str] = ("True", "False")) -> bool:
    v = row[col]
    if v not in spelling:
        raise ValueError(f"{row.get('cell_id', '?')}: {col} {v!r} is not one of {spelling}")
    return v == spelling[0]


def _domain_rank(dom: str, cell_id: str) -> int:
    if dom not in DOMAIN_ORDER:
        raise ValueError(f"{cell_id}: domain {dom!r} is not one of {DOMAIN_ORDER}")
    return DOMAIN_ORDER.index(dom)


def _cells(ex: Exports) -> list[Mapping[str, str]]:
    """``benefit.csv``'s rows (the grid cells) by domain, then cells.csv position."""
    rows = sorted(
        ex.benefit, key=lambda r: (_domain_rank(r["domain"], r["cell_id"]), int(r["position"]))
    )
    ids = [r["cell_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("benefit.csv: a cell appears twice")
    for r in rows:
        if r["backbone"] not in BACKBONES:
            raise ValueError(f"{r['cell_id']}: backbone {r['backbone']!r} not in {BACKBONES}")
    return rows


def _grouped_rows(items: Sequence[tuple[str, str]]) -> dict[str, float]:
    """F2's and F2b's rows: ``items`` are (domain, key) in plotting order; one row per distinct
    key (its first appearance), with half a row of gap between consecutive non-empty domains.
    The one layout rule for both panels."""
    rows: dict[str, float] = {}
    gaps, last = 0, None
    for dom, key in items:
        if key in rows:
            continue
        if last is not None and dom != last:
            gaps += 1
        last = dom
        rows[key] = len(rows) + 0.5 * gaps
    return rows


# An infinite d (G10: constant arms, s_pooled = 0) ranks as the extreme value, so the cell is in
# every ρ; pgfplots would discard it as an unbounded coordinate. It is drawn at the panel's edge
# instead, this share of the panel's finite span beyond the finite extent, and labelled.
_EDGE = 0.15


def _sign_of_inf(x: float) -> int:
    return (x == math.inf) - (x == -math.inf)


def _mark_unbounded(rows: Sequence[dict], cols: Sequence[str]) -> None:
    """Set ``d_unbounded`` (+1, -1, 0) and ``d_edge`` (where an infinite d is drawn; NaN for a
    finite d) on ``rows``, per ``panel``, from the finite values of ``cols`` and 0 (the zero
    line is in every d panel)."""
    by_panel: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_panel[r["panel"]].append(r)
    for panel in by_panel.values():
        finite = _finite([0.0, *(r[c] for r in panel for c in cols)])
        lo, hi = min(finite), max(finite)
        pad = _EDGE * ((hi - lo) or 1.0)
        for r in panel:
            sign = _sign_of_inf(r["d"])
            r["d_unbounded"] = sign
            r["d_edge"] = hi + pad if sign > 0 else lo - pad if sign < 0 else math.nan


# --------------------------------------------------------------------------- F2


F2_COLUMNS = (
    "cell_id",
    "domain",
    "dataset",
    "backbone",
    "col",
    "row",
    "d",
    "d_ci_lo",
    "d_ci_hi",
    "d_unbounded",
    "complete",
    "resolvable",
    "flagged",
    "flagged_k",
    "label",
)


def f2_benefit_grid(ex: Exports) -> Table:
    """F2, the benefit grid: one row per cell, ``col`` = backbone, ``row`` = dataset (with a
    gap between domains), d and its percentile 95% CI as exported, and the marks: ``resolvable``
    (the hybrid interval excludes 0), ``flagged`` (RD-A3), ``complete`` (RD-B4)."""
    cells = _cells(ex)
    rows = _grouped_rows([(r["domain"], r["dataset"]) for r in cells])
    out = []
    for r in cells:
        out.append(
            {
                "cell_id": r["cell_id"],
                "domain": r["domain"],
                "dataset": r["dataset"],
                "backbone": r["backbone"],
                "col": BACKBONES.index(r["backbone"]),
                "row": rows[r["dataset"]],
                "d": _float(r, "d"),
                "d_ci_lo": _float(r, "d_ci_lo"),
                "d_ci_hi": _float(r, "d_ci_hi"),
                "d_unbounded": _sign_of_inf(_float(r, "d")),
                "complete": _bool(r, "complete"),
                "resolvable": _bool(r, "resolvable"),
                "flagged": _bool(r, "flagged"),
                "flagged_k": int(r["flagged_k"]),
                "label": r["label"],
            }
        )
    return _table("f2_benefit_grid.csv", F2_COLUMNS, out)


F2B_COLUMNS = (
    "cell_id",
    "domain",
    "dataset",
    "backbone",
    "row",
    "arm_p_acc",
    "arm_s_acc",
    "arm_r_floor",
    "arm_r_n",
    "complete",
    "flagged",
)


def _arm_levels(ex: Exports) -> dict[tuple[str, str], float]:
    """Per (cell, arm), the arm's mean linear-primary test top-1 in points: each run's mean over
    its probe seeds, then the mean over runs, both by ``stats.arm_mean`` (benefit's own)."""
    acc: dict[tuple[str, str], dict[int, dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    for r in ex.grid:
        if r["endpoint"] != "linear" or r["checkpoint"] != "primary":
            continue
        if r["top1_acc"] == "":
            raise ValueError(f"{r['run_id']}: an empty linear primary top-1 in grid.csv")
        acc[(r["cell_id"], r["arm"])][int(r["train_seed"])][int(r["probe_seed"])] = _POINTS * float(
            r["top1_acc"]
        )
    out = {}
    for key, runs in acc.items():
        seeds = [sorted(v) for v in runs.values()]
        if any(s != seeds[0] for s in seeds):
            raise ValueError(f"{key}: runs with different probe seeds in grid.csv")
        table = np.array([[runs[s][p] for p in seeds[0]] for s in sorted(runs)], dtype=np.float64)
        out[key] = float(stats.arm_mean(np.atleast_1d(stats.arm_mean(table))))
    return out


def f2_arm_floor(ex: Exports) -> Table:
    """F2's floor panel: per cell, the Arm P and Arm S mean accuracies (points, from
    ``grid.csv``), the exported Arm R floor (04 §3.3) and the flag. Refuses exports whose Arm P minus Arm
    S mean is not the exported Δ (to 1e-9): the two files would then not be one grid."""
    cells = _cells(ex)
    levels = _arm_levels(ex)
    rows = _grouped_rows([(r["domain"], r["cell_id"]) for r in cells])
    out = []
    for r in cells:
        cid = r["cell_id"]
        p, s = levels.get((cid, "jepa"), math.nan), levels.get((cid, "sup"), math.nan)
        delta = _float(r, "delta")
        both_missing = math.isnan(delta) and (math.isnan(p) or math.isnan(s))
        if not both_missing and not abs((p - s) - delta) <= 1e-9:
            raise ValueError(
                f"{cid}: Arm P - Arm S mean from grid.csv is {p - s!r}, benefit.csv Δ is "
                f"{delta!r}: the exports are not from one scorecard run"
            )
        out.append(
            {
                "cell_id": cid,
                "domain": r["domain"],
                "dataset": r["dataset"],
                "backbone": r["backbone"],
                "row": rows[cid],
                "arm_p_acc": p,
                "arm_s_acc": s,
                "arm_r_floor": _float(r, "arm_r_floor"),
                "arm_r_n": int(r["arm_r_n"]),
                "complete": _bool(r, "complete"),
                "flagged": _bool(r, "flagged"),
            }
        )
    return _table("f2b_arm_floor.csv", F2B_COLUMNS, out)


# --------------------------------------------------------------------------- F3


F3_COLUMNS = (
    "cell_id",
    "domain",
    "panel",
    "dataset",
    "backbone",
    "mu",
    "d",
    "d_ci_lo",
    "d_ci_hi",
    "ci_unbounded",
    "d_unbounded",
    "d_edge",
    "complete",
    "flagged",
)
F3_SUMMARY_COLUMNS = (
    "key",
    "row",
    "is_pooled",
    "rho",
    "loo_lo",
    "loo_hi",
    "ci_lo",
    "ci_hi",
    "label_x",
    "rho_text",
)


def f3_rank_transport(ex: Exports) -> Table:
    """F3's marks (H1): per grid cell, the filed μ count against d with its 95% CI; one panel
    per domain. ``ci_unbounded`` marks a finite d whose CI has an infinite bound (G10: d* = ±inf
    in at least 2.5% of the replicates), which pgfplots would otherwise draw as a short one-sided
    bar; ``d_unbounded`` and ``d_edge`` mark and place a d that is itself infinite."""
    out = []
    for r in _cells(ex):
        lo, hi, d = _float(r, "d_ci_lo"), _float(r, "d_ci_hi"), _float(r, "d")
        out.append(
            {
                "cell_id": r["cell_id"],
                "domain": r["domain"],
                "panel": DOMAIN_ORDER.index(r["domain"]),
                "dataset": r["dataset"],
                "backbone": r["backbone"],
                "mu": _float(r, "mu"),
                "d": d,
                "d_ci_lo": lo,
                "d_ci_hi": hi,
                "ci_unbounded": math.isfinite(d) and (math.isinf(lo) or math.isinf(hi)),
                "complete": _bool(r, "complete"),
                "flagged": _bool(r, "flagged"),
            }
        )
    _mark_unbounded(out, ("d", "d_ci_lo", "d_ci_hi"))
    return _table("f3_rank_transport.csv", F3_COLUMNS, out)


def _text2(x: float) -> str:
    return "undefined" if math.isnan(x) else f"{x:.2f}"


def f3_rank_summary(v: scorecard.Verdicts) -> Table:
    """F3's summary panel (H1), one row per domain then the pooled row: each ρ_dom with its
    leave-one-dataset-out range (report only; H1 files no per-domain CI), then ρ_pooled with its
    95% CI. ``label_x`` places the printed value: at ρ, or at 0 where ρ is undefined."""
    h1 = v.h1
    nan = math.nan
    out = []
    for i, dom in enumerate(DOMAIN_ORDER):
        rho = h1.rho_dom[dom]
        lo, hi = v.h1_leverage[dom]
        out.append(
            {
                "key": dom,
                "row": i,
                "is_pooled": False,
                "rho": rho,
                "loo_lo": lo,
                "loo_hi": hi,
                "ci_lo": nan,
                "ci_hi": nan,
                "label_x": 0.0 if math.isnan(rho) else rho,
                "rho_text": _text2(rho),
            }
        )
    out.append(
        {
            "key": "pooled",
            "row": len(DOMAIN_ORDER),
            "is_pooled": True,
            "rho": h1.rho_pooled,
            "loo_lo": nan,
            "loo_hi": nan,
            "ci_lo": h1.ci[0],
            "ci_hi": h1.ci[1],
            "label_x": 0.0 if math.isnan(h1.rho_pooled) else h1.rho_pooled,
            "rho_text": _text2(h1.rho_pooled),
        }
    )
    return _table("f3_rank_summary.csv", F3_SUMMARY_COLUMNS, out)


# --------------------------------------------------------------------------- F4


F4_COLUMNS = (
    "cell_id",
    "domain",
    "panel",
    "rank",
    "frac_unstable",
    "predicted_positive",
    "delta",
    "hybrid_lo",
    "hybrid_hi",
    "resolvable",
    "complete",
    "flagged",
)
F4_THRESHOLD_COLUMNS = (
    "domain",
    "panel",
    "theta_star",
    "boundary",
    "n_cells",
    "n_resolvable",
    "n_predicted_positive",
)
F4_SUMMARY_COLUMNS = ("domain", "panel", "status", "ba", "ba_ci_lo", "ba_ci_hi", "note")


def _sign_cells(
    ex: Exports, predictions: Sequence[Mapping[str, str]]
) -> dict[str, list[dict[str, object]]]:
    """Per domain, the grid cells ordered by filed ``frac_unstable`` (ties by cell id, bytewise),
    each with its filed H2 class. The class is read as filed (``confirm.predicted``'s rule),
    never recomputed from θ*, and the figure refuses unless the filing is the one threshold it
    draws: every filed negative ordered before every positive (the dashed line sits between
    them), each filed ``theta_star_domain`` equal to ``frozen.THETA_STAR`` (the θ* it prints),
    and each class equal to ``frac_unstable >= θ*_dom`` (07 D13's rule). A refusal, never a
    reclassification."""
    pred = {r["cell_id"]: r for r in ex.predictors}
    filed = {p["cell_id"]: p for p in predictions}
    by_dom: dict[str, list[dict[str, object]]] = {d: [] for d in DOMAIN_ORDER}
    for r in _cells(ex):
        cid = r["cell_id"]
        if cid not in pred:
            raise ValueError(f"{cid}: in benefit.csv but not in predictors.csv")
        if cid not in filed:
            raise ValueError(f"{cid}: no filed prediction (predictions-v1.csv)")
        cls = filed[cid]["h2_predicted_positive"]
        if cls not in ("true", "false"):
            raise ValueError(f"{cid}: h2_predicted_positive {cls!r} is not a filed class")
        dom = r["domain"]
        theta = filed[cid].get("theta_star_domain", "")
        if not re.fullmatch(r"[0-9.eE+-]+", theta) or float(theta) != THETA_STAR[dom]:
            raise ValueError(
                f"{cid}: filed theta_star_domain {theta!r} is not frozen.THETA_STAR[{dom!r}] "
                f"= {THETA_STAR[dom]!r}"
            )
        frac = pred[cid]["frac_unstable"]
        if "frac_unstable" in filed[cid] and filed[cid]["frac_unstable"] != frac:
            raise ValueError(
                f"{cid}: predictors.csv frac_unstable {frac!r} is not the filed "
                f"{filed[cid]['frac_unstable']!r}"
            )
        by_dom[r["domain"]].append(
            {
                "row": r,
                "frac": float(frac),
                "positive": cls == "true",
            }
        )
    for dom, cells in by_dom.items():
        cells.sort(key=lambda c: (c["frac"], c["row"]["cell_id"].encode()))
        classes = [c["positive"] for c in cells]
        if classes != sorted(classes):
            raise ValueError(
                f"{dom}: the filed H2 classes, ordered by frac_unstable, are not one threshold "
                f"({[c['row']['cell_id'] for c in cells]} -> {classes})"
            )
        for c in cells:
            if (c["frac"] >= THETA_STAR[dom]) != c["positive"]:
                cls = "positive" if c["positive"] else "negative"
                raise ValueError(
                    f"{c['row']['cell_id']}: filed {cls} with frac_unstable {c['frac']!r} against "
                    f"theta*_{dom} = {THETA_STAR[dom]!r} (07 D13: positive iff frac_unstable >= "
                    "theta*)"
                )
    return by_dom


def f4_sign_prediction(ex: Exports, predictions: Sequence[Mapping[str, str]]) -> Table:
    """F4's marks (H2): per domain, the cells by filed ``frac_unstable`` rank, Δ in points with
    its hybrid 95% interval (the sign call's interval, never the percentile CI), and the
    resolvable / filed-class marks."""
    out = []
    for dom, cells in _sign_cells(ex, predictions).items():
        for k, c in enumerate(cells, start=1):
            r = c["row"]
            out.append(
                {
                    "cell_id": r["cell_id"],
                    "domain": dom,
                    "panel": DOMAIN_ORDER.index(dom),
                    "rank": k,
                    "frac_unstable": c["frac"],
                    "predicted_positive": c["positive"],
                    "delta": _float(r, "delta"),
                    "hybrid_lo": _float(r, "delta_hybrid_lo"),
                    "hybrid_hi": _float(r, "delta_hybrid_hi"),
                    "resolvable": _bool(r, "resolvable"),
                    "complete": _bool(r, "complete"),
                    "flagged": _bool(r, "flagged"),
                }
            )
    return _table("f4_sign_prediction.csv", F4_COLUMNS, out)


def f4_sign_threshold(ex: Exports, predictions: Sequence[Mapping[str, str]]) -> Table:
    """F4's threshold line per domain: θ*_dom as frozen, and where it falls on the rank axis
    (between the last filed negative and the first filed positive)."""
    out = []
    for dom, cells in _sign_cells(ex, predictions).items():
        if not cells:
            continue
        n_neg = sum(not c["positive"] for c in cells)
        out.append(
            {
                "domain": dom,
                "panel": DOMAIN_ORDER.index(dom),
                "theta_star": THETA_STAR[dom],
                "boundary": n_neg + 0.5,
                "n_cells": len(cells),
                "n_resolvable": sum(_bool(c["row"], "resolvable") for c in cells),
                "n_predicted_positive": len(cells) - n_neg,
            }
        )
    return _table("f4_sign_threshold.csv", F4_THRESHOLD_COLUMNS, out)


_EXCLUDED = MappingProxyType(
    {
        "one_sided": "excluded: one filed class after G3 (untestable; no score)",
        "edge": "excluded: resolvable cells: none, or all one true sign (edge rule; no score)",
    }
)


def f4_sign_summary(v: scorecard.Verdicts) -> Table:
    """F4's panel notes (H2): each domain's status (scored, excluded and why, not scored, or no
    grid cell: ``confirm.h2`` leaves a domain with no cell out of both ``ba`` and ``excluded``)
    and, where it drew, its balanced accuracy and 95% CI."""
    h2 = v.h2
    nan = math.nan
    out = []
    for i, dom in enumerate(DOMAIN_ORDER):
        ba = h2.ba.get(dom, nan)
        lo, hi = h2.ci.get(dom, (nan, nan))
        if dom in h2.excluded:
            why = h2.excluded[dom].replace("_", " ")
            status = f"excluded {why}"
            note = _EXCLUDED.get(h2.excluded[dom], f"excluded: {why}")
        elif dom in h2.scored:
            status, note = "scored", f"scored: BA {ba:.2f} (CI {lo:.2f} to {hi:.2f})"
        elif dom in h2.ba:
            status = "not scored"
            note = f"not scored: under {H2_MIN_SCORED} resolvable (BA {ba:.2f})"
        else:
            status, note = "no cell", "no grid cell"
        out.append(
            {
                "domain": dom,
                "panel": i,
                "status": status,
                "ba": ba,
                "ba_ci_lo": lo,
                "ba_ci_hi": hi,
                "note": note.replace(",", ";"),
            }
        )
    return _table("f4_sign_summary.csv", F4_SUMMARY_COLUMNS, out)


# --------------------------------------------------------------------------- F5


F5_COLUMNS = (
    "cell_id",
    "domain",
    "panel",
    "role",
    "backbone",
    "mu",
    "early_rank_slope",
    "d",
    "d_unbounded",
    "d_edge",
    "complete",
    "flagged",
)
F5_LINK_COLUMNS = (
    "domain",
    "col",
    "link",
    "row",
    "status",
    "status_code",
    "rho",
    "ci_lo",
    "ci_hi",
    "localizing",
)
ANCHOR_PANEL = len(DOMAIN_ORDER)


def f5_mediator_chain(ex: Exports) -> Table:
    """F5's marks (H4): per grid cell its filed μ count, its early-rank slope (the mean over its
    Arm P seeds, as exported) and its d; the anchors as context (panel ``ANCHOR_PANEL``, no d).
    A dropped slot is left out. μ must agree between ``predictors.csv`` (as filed) and
    ``benefit.csv`` (its float), or the figure refuses."""
    ben = {r["cell_id"]: r for r in ex.benefit}
    out = []
    grid_ids = set()
    for p in sorted(ex.predictors, key=lambda r: int(r["position"])):
        cid = p["cell_id"]
        in_grid = _bool(p, "in_grid", ("true", "false"))
        if not in_grid and cid not in GRID_ANCHORS:
            continue  # a gate-3-dropped slot: in no figure
        mu = _float(p, "unstable_count")
        row = {
            "cell_id": cid,
            "domain": p["domain"],
            "panel": ANCHOR_PANEL,
            "role": "anchor",
            "backbone": p["backbone"],
            "mu": mu,
            "early_rank_slope": _float(p, "early_rank_slope"),
            "d": math.nan,
            "complete": True,
            "flagged": False,
        }
        if in_grid:
            grid_ids.add(cid)
            if cid not in ben:
                raise ValueError(f"{cid}: in_grid in predictors.csv but not in benefit.csv")
            b = ben[cid]
            if _float(b, "mu") != mu:
                raise ValueError(
                    f"{cid}: predictors.csv unstable_count {p['unstable_count']!r} != "
                    f"benefit.csv mu {b['mu']!r}"
                )
            row |= {
                "panel": _domain_rank(p["domain"], cid),
                "role": "grid",
                "d": _float(b, "d"),
                "complete": _bool(b, "complete"),
                "flagged": _bool(b, "flagged"),
            }
        out.append(row)
    if grid_ids != set(ben):
        raise ValueError(f"benefit.csv cells not in_grid in predictors.csv: {set(ben) - grid_ids}")
    out.sort(key=lambda r: r["panel"])  # stable: position order within a panel
    _mark_unbounded(out, ("d",))
    return _table("f5_mediator_chain.csv", F5_COLUMNS, out)


def f5_links(v: scorecard.Verdicts) -> Table:
    """F5's verdict strip (H4): per domain, L1, L2 and the mediation inequality as H4 read them,
    with the ρ and CI they rest on (the mediation row's ρ is ρ(μ, d), its right side), and the
    domain's localizing call."""
    h4 = v.h4
    nan = math.nan
    out = []
    for col, dom in enumerate(DOMAIN_ORDER):
        loc = h4.localizing[dom]
        links = (
            ("L1", h4.l1[dom], h4.l1_rho[dom], h4.l1_ci[dom]),
            ("L2", h4.l2[dom], h4.l2_rho[dom], h4.l2_ci[dom]),
            ("mediation", h4.mediation[dom], h4.rho_mu_d[dom], (nan, nan)),
        )
        for row, (link, status, rho, ci) in enumerate(links):
            out.append(
                {
                    "domain": dom,
                    "col": col,
                    "link": link,
                    "row": row,
                    "status": status,
                    "status_code": STRIP_CODE.get(status, len(STRIP_CODE)),
                    "rho": rho,
                    "ci_lo": ci[0],
                    "ci_hi": ci[1],
                    "localizing": "none" if loc is None else loc.replace("_", " "),
                }
            )
    return _table("f5_links.csv", F5_LINK_COLUMNS, out)


# --------------------------------------------------------------------------- F6


F6_SHARE_COLUMNS = ("quantity", "row", "share", "ci_lo", "ci_hi")
F6_ORDER_COLUMNS = ("domain", "panel", "backbone", "x", "t_b", "alpha", "order")


def f6_variance_shares(v: scorecard.Verdicts) -> Table:
    """F6 left (H3): the main-effect share (H3's tested quantity) and the three component
    shares of non-seed variance, each with its percentile 95% CI."""
    h3 = v.h3
    out = []
    for row, (q, _) in enumerate(SHARE_ROWS):
        if q == "main":
            share, (lo, hi) = h3.share, h3.share_ci
        else:
            comp = _COMPONENT_OF[q]
            share, (lo, hi) = h3.shares[comp], h3.shares_ci[comp]
        out.append({"quantity": q, "row": row, "share": share, "ci_lo": lo, "ci_hi": hi})
    return _table("f6_variance_shares.csv", F6_SHARE_COLUMNS, out)


def f6_backbone_order(v: scorecard.Verdicts) -> Table:
    """F6 right (H3b): per domain, the fitted backbone main effects α̂_b with the backbones in
    T_b's descending order (x = 0, 1, 2), and the domain's call (match, mismatch, undefined)."""
    h3 = v.h3
    out = []
    for panel, dom in enumerate(DOMAIN_ORDER):
        if dom in h3.order_undefined:
            order = "undefined"
        else:
            order = "match" if h3.order_match[dom] else "mismatch"
        for x, b in enumerate(T_B_ORDER):
            out.append(
                {
                    "domain": dom,
                    "panel": panel,
                    "backbone": b,
                    "x": x,
                    "t_b": T_B[b],
                    "alpha": h3.alpha[dom].get(b, math.nan),
                    "order": order,
                }
            )
    return _table("f6_backbone_order.csv", F6_ORDER_COLUMNS, out)


# --------------------------------------------------------------------------- F7


F7_COLUMNS = ("control", "row", "delta_rho", "bound", "dropped")


def f7_controls(v: scorecard.Verdicts) -> Table:
    """F7 (H5): per control, Δρ̂ and its one-sided 90% lower bound, and the domains dropped for
    both μ and that control on the full data."""
    h5 = v.h5
    out = [
        {
            "control": c,
            "row": i,
            "delta_rho": h5.delta_rho[c],
            "bound": h5.bound[c],
            "dropped": " ".join(h5.dropped[c]) or "none",
        }
        for i, c in enumerate(CONTROLS)
    ]
    return _table("f7_controls.csv", F7_COLUMNS, out)


# --------------------------------------------------------------------------- F8


F8_ANCHOR_COLUMNS = ("cell_id", "backbone", "x", "mu", "early_rank_slope", "ci_lo", "ci_hi")
F8_SMOKE_COLUMNS = ("run", "run_index", "step", "epoch_frac", "rankme_c")


def f8_anchor(ex: Exports, anchor: AnchorResult | None) -> Table:
    """F8 right: the anchor cells in ``predictors.csv`` with an exported early-rank slope (the
    mean over their Arm P seeds) and, when anchor OK was evaluated, its 95% CI (analysis 9). An
    anchor with no slope (ladder item 1 dropped its runs) has no mark: it is left out here and
    named under the figure (``_anchor_gaps``), never an empty tick."""
    rows = [
        p
        for p in ex.predictors
        if p["cell_id"] in GRID_ANCHORS and math.isfinite(_float(p, "early_rank_slope"))
    ]
    rows.sort(key=lambda p: GRID_ANCHORS.index(p["cell_id"]))
    out = []
    for x, p in enumerate(rows):
        lo, hi = (math.nan, math.nan)
        if anchor is not None and p["cell_id"] in anchor.ci:
            lo, hi = anchor.ci[p["cell_id"]]
        out.append(
            {
                "cell_id": p["cell_id"],
                "backbone": p["backbone"],
                "x": x,
                "mu": _float(p, "unstable_count"),
                "early_rank_slope": _float(p, "early_rank_slope"),
                "ci_lo": lo,
                "ci_hi": hi,
            }
        )
    return _table("f8_anchor.csv", F8_ANCHOR_COLUMNS, out)


def _anchor_gaps(ex: Exports, v: scorecard.Verdicts | None) -> list[str]:
    """F8's notes: each anchor in ``predictors.csv`` without a slope, then ``anchor_notes`` (which
    anchors anchor OK read, and why it is not evaluated if it is not), escaped for TeX."""
    out = [
        f"{p['backbone']} anchor: no early-rank slope"
        for p in sorted(
            (p for p in ex.predictors if p["cell_id"] in GRID_ANCHORS),
            key=lambda p: GRID_ANCHORS.index(p["cell_id"]),
        )
        if not math.isfinite(_float(p, "early_rank_slope"))
    ]
    out += [] if v is None else list(v.anchor_notes)
    return [_typeset_safe(n) for n in out]


def f8_smoke(smoke: Mapping[str, Sequence[Snapshot]]) -> Table:
    """F8 left: the smoke pair's centred RankMe per distinct step, as ``trajectory_summary``
    reads a run (first-logged wins on a repeated step), each run in step order."""
    out = []
    for k, (run, snaps) in enumerate(smoke.items()):
        by_step: dict[int, Snapshot] = {}
        for s in snaps:
            by_step.setdefault(s.step, s)
        out += [
            {
                "run": run,
                "run_index": k,
                "step": st,
                "epoch_frac": s.epoch_frac,
                "rankme_c": s.rankme_c,
            }
            for st, s in sorted(by_step.items())
        ]
    return _table("f8_smoke.csv", F8_SMOKE_COLUMNS, out)


# --------------------------------------------------------------------------- tex: shared


_STYLE = r"""\providecommand{\jepafigdir}{.}%
\definecolor{jfInk}{HTML}{191919}%     primary ink
\definecolor{jfInkTwo}{HTML}{666666}%  secondary ink: ticks, labels, notes
\definecolor{jfAxis}{HTML}{C2C2C2}%    axes and the zero line
\definecolor{jfBlue}{HTML}{257DE0}%    categorical slot 1 (the one series)
\definecolor{jfOrange}{HTML}{F47230}%  categorical slot 2 (a second series, anchors)
\definecolor{jfNeg}{HTML}{EC4647}%     diverging pole, d < 0
\definecolor{jfMid}{HTML}{EFEFEF}%     diverging midpoint, d = 0
\definecolor{jfPos}{HTML}{338CED}%     diverging pole, d > 0
\definecolor{jfGood}{HTML}{0AAC23}%    status: holds
\definecolor{jfWarn}{HTML}{FBB315}%    status: indeterminate
\definecolor{jfBad}{HTML}{DC3C3D}%     status: fails
\tikzset{jf zero/.style={jfAxis, line width=0.5pt},% the zero line: solid, recessive
  jf bar/.style={jfInkTwo, line width=0.5pt, dashed},% a pre-registered threshold: dashed
  jf note/.style={font=\scriptsize, text=jfInkTwo, align=left}}%
\providecommand{\jfhline}[2]{\draw[#1] ({rel axis cs:0,0}|-{axis cs:0,#2}) -- ({rel axis cs:1,0}|-{axis cs:0,#2});}%
\providecommand{\jfvline}[2]{\draw[#1] ({rel axis cs:0,0}-|{axis cs:#2,0}) -- ({rel axis cs:0,1}-|{axis cs:#2,0});}%
\pgfplotsset{
  jf/.style={table/col sep=comma, unbounded coords=discard, axis lines*=left,
    axis line style={jfAxis, line width=0.4pt}, tick style={jfAxis, line width=0.4pt},
    major tick length=2pt, tick label style={font=\scriptsize, text=jfInkTwo},
    label style={font=\scriptsize, text=jfInkTwo}, title style={font=\footnotesize, text=jfInk},
    legend style={font=\scriptsize, draw=none, fill=none, text=jfInkTwo},
    legend cell align=left, clip=false},
  jf dot/.style={only marks, mark=*, mark size=1.9pt,
    mark options={fill=jfBlue, draw=white, line width=0.5pt}},
  jf flagged/.style={only marks, mark=triangle*, mark size=2.5pt,
    mark options={fill=jfBlue, draw=jfInk, line width=0.4pt}},
  jf hollow/.style={only marks, mark=o, mark size=1.9pt,
    mark options={draw=jfInkTwo, line width=0.6pt}},
  jf yci/.style={error bars/y dir=both, error bars/y explicit, error bars/error mark=none,
    error bars/error bar style={line width=0.6pt, #1}},
  jf yci/.default=jfBlue,
  jf xci/.style={error bars/x dir=both, error bars/x explicit, error bars/error mark=none,
    error bars/error bar style={line width=0.6pt, #1}},
  jf xci/.default=jfBlue,
}%
"""

_PREAMBLE_NEEDS = (
    "% Needs in the preamble: \\usepackage{pgfplots} \\usepgfplotslibrary{groupplots}\n"
    "% \\pgfplotsset{compat=1.18}. Data folder: \\newcommand{\\jepafigdir}{<dir>} (default .).\n"
)


def _header(stem: str, caption: str, ex: Exports, sources: Sequence[str]) -> str:
    """The snippet's comment header: provenance and the caption draft."""
    digests = ", ".join(f"{n} {ex.digests[n]}" for n in EXPORT_COLUMNS)
    lines = [
        f"% {stem}.tex: generated by tools/figures.py (jepa_mu.analysis.figures); never edit by",
        "% hand, regenerate. Plots: " + ", ".join(sources) + ".",
        f"% Built from the scorecard exports, sha256-{_DIGEST}: {digests}.",
        _PREAMBLE_NEEDS.rstrip("\n"),
        "% Caption draft (hedged: it holds under every outcome branch of outline Sec. 4):",
        *(f"%   {line}" for line in _wrap(caption)),
    ]
    return "\n".join(lines) + "\n"


def _wrap(text: str, width: int = 94) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}" if cur else w
    return [*lines, cur] if cur else lines


def _src(name: str) -> str:
    return rf"{{\jepafigdir/{name}}}"


def _num(x: float) -> str:
    """A number written into a snippet (positions, limits): exact, TeX-readable."""
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"a non-finite layout number {x!r}")
    return repr(round(x, 10))


def _filter(cond: str, axis: str = "y") -> str:
    return rf"{axis} filter/.expression={{({cond}) ? {axis} : nan}}"


def _zero_row(x: str, data: str, cond: str) -> str:
    """An unmarked plot at y = 0 over the panel's own x values. It puts 0 inside the y range, so
    the solid zero line always lies inside its panel, even when every value has one sign (with
    ``clip=false`` it would otherwise be drawn outside the axis, or a reader could miss that the
    axis does not reach 0)."""
    return (
        rf"\addplot[forget plot, draw=none, mark=none, {_filter(cond)}] table[x={x}, y expr=0] "
        rf"{data};" + "\n"
    )


_TEX_SPECIAL = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "$": r"\$",
    "&": r"\&",
    "#": r"\#",
    "_": r"\_",
    "%": r"\%",
    "^": r"\^{}",
    "~": r"\~{}",
}


def _typeset_safe(text: str) -> str:
    """Data text a snippet typesets (tick labels, notes), every TeX special escaped: a dataset
    name or a note is never TeX source."""
    return "".join(_TEX_SPECIAL.get(c, c) for c in text)


def _ticks(values: Sequence[float]) -> str:
    return ",".join(_num(v) for v in values)


def _labels(texts: Sequence[str]) -> str:
    return ",".join("{" + t + "}" for t in texts)


def _yci(lo: str, hi: str, mid: str) -> str:
    return (
        rf"y error plus expr=\thisrow{{{hi}}}-\thisrow{{{mid}}}, "
        rf"y error minus expr=\thisrow{{{mid}}}-\thisrow{{{lo}}}"
    )


def _xci(lo: str, hi: str, mid: str) -> str:
    return (
        rf"x error plus expr=\thisrow{{{hi}}}-\thisrow{{{mid}}}, "
        rf"x error minus expr=\thisrow{{{mid}}}-\thisrow{{{lo}}}"
    )


def _finite(values: Iterable[float]) -> list[float]:
    return [x for x in values if math.isfinite(x)]


def _col(t: Table, name: str) -> list:
    i = t.columns.index(name)
    return [row[i] for row in t.rows]


def _recs(t: Table) -> list[dict]:
    return [dict(zip(t.columns, row, strict=True)) for row in t.rows]


def _snippet(stem: str, caption: str, ex: Exports, tables: Sequence[Table], body: str) -> Figure:
    tex = _header(stem, caption, ex, [t.name for t in tables]) + _STYLE + body
    return Figure(stem=stem, tables=tuple(tables), tex=tex, caption=caption)


# --------------------------------------------------------------------------- tex: F2


CAPTION_F2 = (
    r"The benefit grid: every pre-registered cell. Each cell is one (dataset, backbone) pair. "
    r"Its colour and printed value give the effect size $d$, the mean Arm P (JEPA) linear-probe "
    r"top-1 minus the mean Arm S (supervised) top-1 in pooled seed-SD units, with the percentile "
    r"95\% cluster-bootstrap CI below it. A heavy outline marks a sign-resolvable cell (its "
    r"hybrid $t$ interval for $\Delta$ excludes 0); \dag{} marks a cell with at least one of "
    r"its three Arm P runs flagged degenerate by the retrieval audit, which stays in every "
    r"statistic; an empty cell is incomplete (a run failed and could not be completed) and "
    r"enters no rank statistic. The $d$ interval is not the resolvability test; with 3 and 5 "
    r"seeds it can exclude 0 where the hybrid interval for $\Delta$ does not. "
    r"A cell whose two arms are each constant has $d = \pm\infty$ "
    r"(G10): it keeps its extreme rank in every statistic and is drawn as a neutral, labelled "
    r"tile, off the colour scale. The colour scale is symmetric about 0, and the printed sign "
    r"carries the polarity in greyscale. The figure selects nothing: it shows every grid cell, "
    r"whatever its sign."
)


def _f2_tex(ex: Exports, t: Table) -> Figure:
    recs = _recs(t)
    # ticks and domain spans from the table itself, so tiles and labels cannot disagree
    ds_rows = sorted(dict.fromkeys((r["dataset"], r["row"]) for r in recs), key=lambda kv: kv[1])
    spans = []
    for dom in DOMAIN_ORDER:
        ys = [r["row"] for r in recs if r["domain"] == dom]
        if ys:
            spans.append((dom, min(ys), max(ys)))
    dmax = max([abs(x) for r in recs if r["complete"] for x in _finite([r["d"]])] or [1.0])
    lim = max(0.5, math.ceil(dmax * 2) / 2)
    ux, uy = 46.0, 19.0  # pt per backbone column / dataset row
    hw, hh = ux / 2 - 1.0, uy / 2 - 1.0  # the 2pt surface gap
    data = _src(t.name)
    seps = "".join(
        rf"\draw[jfInkTwo, line width=0.4pt] (axis cs:-0.5,{_num(last + 0.75)}) -- "
        rf"(axis cs:2.5,{_num(last + 0.75)});" + "\n"
        for _, _, last in spans[:-1]
    )
    doms = "".join(
        rf"\node[jf note, anchor=west] at (axis cs:2.55,{_num((a + b) / 2)}) "
        rf"{{{DOMAIN_NAME[d]}}};" + "\n"
        for d, a, b in spans
    )
    inf_labels = [
        rf"\addplot[only marks, mark=none, nodes near coords={{$d = {text}\infty$\\[-2pt]{{\tiny G10}}}}, "
        rf"every node near coord/.style={{anchor=center, align=center, font=\scriptsize, text=jfInk}}, "
        rf"{_filter(rf'\thisrow{{complete}}==1 && \thisrow{{d_unbounded}}{sign}')}] table[x=col, y=row] {data};"
        + "\n"
        for sign, text in ((">0", "+"), ("<0", "-"))
    ]
    cell = (_num(-hw), _num(-hh), _num(2 * hw), _num(2 * hh))
    ring = (_num(0.7 - hw), _num(0.7 - hh), _num(2 * hw - 1.4), _num(2 * hh - 1.4))
    body = rf"""\pgfdeclareplotmark{{jfcell}}{{\pgfpathrectangle{{\pgfqpoint{{{cell[0]}pt}}{{{cell[1]}pt}}}}{{\pgfqpoint{{{cell[2]}pt}}{{{cell[3]}pt}}}}\pgfusepathqfill}}%
\pgfdeclareplotmark{{jfring}}{{\pgfpathrectangle{{\pgfqpoint{{{ring[0]}pt}}{{{ring[1]}pt}}}}{{\pgfqpoint{{{ring[2]}pt}}{{{ring[3]}pt}}}}\pgfusepathqstroke}}%
\begin{{tikzpicture}}
\begin{{axis}}[jf, x={ux}pt, y={uy}pt, y dir=reverse, axis lines=box, axis line style={{draw=none}}, major tick length=0pt,
  xmin=-0.5, xmax=2.5, ymin={_num(ds_rows[0][1] - 0.5)}, ymax={_num(ds_rows[-1][1] + 0.5)},
  xtick={{0,1,2}}, xticklabels={{{",".join(BACKBONES)}}}, xticklabel pos=upper,
  ytick={{{_ticks([r for _, r in ds_rows])}}}, yticklabels={{{_labels([_typeset_safe(ds) for ds, _ in ds_rows])}}},
  colormap={{jfdiv}}{{color=(jfNeg) color=(jfMid) color=(jfPos)}},
  point meta min={_num(-lim)}, point meta max={_num(lim)},
  colorbar horizontal, colorbar style={{height=5pt, width={3 * ux}pt, xlabel={{$d$ (Arm P $-$ Arm S, pooled-SD units)}},
    tick label style={{font=\scriptsize, text=jfInkTwo}}, label style={{font=\scriptsize, text=jfInkTwo}},
    axis line style={{draw=none}}, major tick length=0pt}}]
% complete cells: fill by d (an incomplete cell has no d as defined, so no fill; an infinite d,
% G10, has no colour on a bounded scale: a neutral tile, printed)
\addplot[scatter, only marks, mark=jfcell, point meta=explicit, scatter/use mapped color={{fill=mapped color, draw=none}},
  {_filter(r"\thisrow{complete}==1 && \thisrow{d_unbounded}==0")}] table[x=col, y=row, meta=d] {data};
\addplot[only marks, mark=jfcell, mark options={{fill=jfMid, draw=none}},
  {_filter(r"\thisrow{complete}==1 && \thisrow{d_unbounded}!=0")}] table[x=col, y=row] {data};
{"".join(inf_labels)}
% sign-resolvable cells: a heavy outline
\addplot[only marks, mark=jfring, mark options={{draw=jfInk, line width=1.4pt}},
  {_filter(r"\thisrow{resolvable}==1")}] table[x=col, y=row] {data};
% incomplete cells: an empty frame and a word
\addplot[only marks, mark=jfring, mark options={{draw=jfAxis, line width=0.6pt}},
  nodes near coords={{incomplete}}, every node near coord/.style={{anchor=center, font=\tiny, text=jfInkTwo}},
  {_filter(r"\thisrow{complete}==0")}] table[x=col, y=row] {data};
% the printed d and its 95% CI (a separate plot: nodes near coords would recolour the fills)
\addplot[only marks, mark=none, point meta=explicit,
  visualization depends on={{\thisrow{{d_ci_lo}} \as \jfcilo}}, visualization depends on={{\thisrow{{d_ci_hi}} \as \jfcihi}},
  nodes near coords={{\pgfmathprintnumber[fixed, fixed zerofill, precision=2, showpos]{{\pgfplotspointmeta}}\\[-2pt]{{\tiny[\pgfmathprintnumber[fixed, fixed zerofill, precision=2]{{\jfcilo}}, \pgfmathprintnumber[fixed, fixed zerofill, precision=2]{{\jfcihi}}]}}}},
  every node near coord/.style={{anchor=center, align=center, font=\scriptsize, text=jfInk}},
  {_filter(r"\thisrow{complete}==1 && \thisrow{d_unbounded}==0")}] table[x=col, y=row, meta=d] {data};
% flagged cells: a dagger in the corner
\addplot[only marks, mark=none, nodes near coords={{\dag}},
  every node near coord/.style={{anchor=north east, font=\tiny, text=jfInk, xshift={hw}pt, yshift={hh}pt}},
  {_filter(r"\thisrow{flagged}==1")}] table[x=col, y=row] {data};
{seps}{doms}\end{{axis}}
\end{{tikzpicture}}
"""
    return _snippet("f2_benefit_grid", CAPTION_F2, ex, [t], body)


CAPTION_F2B = (
    r"The Arm R floor. For each grid cell, the linear-probe test top-1 (points) of the mean "
    r"Arm P (JEPA-pretrained) run, the mean Arm S (supervised) run and the Arm R floor "
    r"(random-init encoders, mean over up to three runs). The floor puts each benefit against "
    r"`any features at all'; it is context and enters no hypothesis test. A cell marked "
    r"incomplete shows the means of the runs it has; \dag{} marks a cell with a degenerate-flagged "
    r"Arm P run (kept in every statistic)."
)


def _f2b_tex(ex: Exports, t: Table) -> Figure:
    recs = _recs(t)
    data = _src(t.name)
    ys = [r["row"] for r in recs]
    labels = [
        _typeset_safe(f"{r['dataset']} {r['backbone']}")
        + ("" if r["complete"] else " (incomplete)")
        for r in recs
    ]
    seps = ""
    for a, b in itertools.pairwise(recs):
        if a["domain"] != b["domain"]:
            y = (a["row"] + b["row"]) / 2
            seps += rf"\jfhline{{jfInkTwo, line width=0.4pt}}{{{_num(y)}}}" + "\n"
    body = rf"""\pgfdeclareplotmark{{jftick}}{{\pgfpathmoveto{{\pgfqpoint{{0pt}}{{-\pgfplotmarksize}}}}\pgfpathlineto{{\pgfqpoint{{0pt}}{{\pgfplotmarksize}}}}\pgfusepathqstroke}}%
\begin{{tikzpicture}}
\begin{{axis}}[jf, width=0.62\linewidth, y=10pt, y dir=reverse, axis lines*=left,
  ymin={_num(ys[0] - 0.7)}, ymax={_num(ys[-1] + 0.7)}, ytick={{{_ticks(ys)}}},
  yticklabels={{{_labels(labels)}}}, xlabel={{Linear-probe test top-1 (points)}},
  xmajorgrids, major grid style={{jfAxis!40, line width=0.3pt}},
  legend style={{at={{(0.5,1.02)}}, anchor=south, /tikz/every even column/.append style={{column sep=8pt}}}}, legend columns=4]
\addlegendimage{{only marks, mark=*, mark size=1.9pt, mark options={{fill=jfBlue, draw=white}}}}\addlegendentry{{Arm P mean}}
\addlegendimage{{only marks, mark=square*, mark size=1.7pt, mark options={{fill=jfOrange, draw=white}}}}\addlegendentry{{Arm S mean}}
\addlegendimage{{only marks, mark=jftick, mark size=3pt, mark options={{draw=jfInk, line width=1pt}}}}\addlegendentry{{Arm R floor}}
\addlegendimage{{empty legend}}\addlegendentry{{\dag{{}} flagged Arm P run}}
\addplot[forget plot, only marks, mark=jftick, mark size=3pt, mark options={{draw=jfInk, line width=1pt}}] table[x=arm_r_floor, y=row] {data};
\addplot[forget plot, only marks, mark=square*, mark size=1.7pt, mark options={{fill=jfOrange, draw=white, line width=0.4pt}}] table[x=arm_s_acc, y=row] {data};
\addplot[forget plot, only marks, mark=*, mark size=1.9pt, mark options={{fill=jfBlue, draw=white, line width=0.4pt}}] table[x=arm_p_acc, y=row] {data};
\addplot[forget plot, only marks, mark=none, nodes near coords={{\dag}}, every node near coord/.style={{anchor=west, xshift=2pt, font=\scriptsize, text=jfInk}},
  {_filter(r"\thisrow{flagged}==1")}] table[x=arm_p_acc, y=row] {data};
{seps}\end{{axis}}
\end{{tikzpicture}}
"""
    return _snippet("f2b_arm_floor", CAPTION_F2B, ex, [t], body)


# --------------------------------------------------------------------------- tex: F3


CAPTION_F3 = (
    r"Within-domain rank transport (H1, confirmatory). One panel per domain: each grid cell's "
    r"filed unstable-mode count $|U|$ (computed before any training, frozen at gate 1; a log "
    r"axis when every count is positive, which keeps the rank order H1 reads) against its "
    r"benefit $d$, with the percentile 95\% CI; triangles mark cells with a degenerate-flagged "
    r"Arm P run (kept in every statistic), hollow circles incomplete cells (out of the ranks); a "
    r"CI with an infinite bound is labelled, not drawn, and a cell with $d = \pm\infty$ (G10: "
    r"both arms constant), which ranks at its extreme, is drawn at the panel edge and labelled. "
    r"Right panel: each domain's Spearman $\rho_{\mathrm{dom}}$ (grey whisker: "
    r"leave-one-dataset-out range, report-only) and the size-weighted pooled $\rho$ with its "
    r"95\% nested cluster-bootstrap CI (black). Dashed line: the pre-registered bar "
    rf"$\rho_{{\mathrm{{dom}}}} \ge {H1_RHO_DOM:g}$. H1 passes if at least "
    rf"{confirm.MIN_DOMAINS} of {len(DOMAIN_ORDER)} domains reach it and both the pooled "
    rf"$\rho$ and its CI's lower bound are above 0; it is falsified if that bound is at or "
    rf"below 0 or at least "
    rf"{confirm.MIN_DOMAINS} domains have $\rho_{{\mathrm{{dom}}}} \le 0$, and is not "
    r"supported otherwise. A flat or falling cloud is the evidence against H1, read the same way."
)


def _log_ticks(values: Sequence[float]) -> tuple[tuple[float, ...], tuple[float, float] | None]:
    """Round tick values for a log μ axis over ``values``: the decades inside the range when two
    fit, else the 1-3 steps, else the 1-2-5 steps; with fewer than two inside, the 1-2-5 values
    that bracket the range, returned as the axis limits too."""
    lo, hi = min(values), max(values)
    ks = range(math.floor(math.log10(lo)) - 1, math.ceil(math.log10(hi)) + 2)
    for mults in ((1,), (1, 3), (1, 2, 5)):
        cands = sorted(float(m * 10**k) for k in ks for m in mults)
        inside = tuple(c for c in cands if lo <= c <= hi)
        if len(inside) >= 2:
            return inside, None
    below = max(c for c in cands if c <= lo)
    above = min(c for c in cands if c >= hi and c > below)  # one value: still a range
    return (below, *inside, above), (below, above)


def _mu_axis(values: Iterable[float]) -> str:
    """A μ panel's axis keys: logarithmic when every finite μ is positive (H1 and L1 read ranks;
    filed μ spans about two decades across datasets, so a linear axis bunches whole datasets,
    while a log axis keeps the left-to-right order and the values), with round ticks; linear
    otherwise, since a μ of 0 has no log and would be dropped."""
    mus = _finite(values)
    if not mus or min(mus) <= 0:
        return ""
    ticks, limits = _log_ticks(mus)
    keys = f", xmode=log, log ticks with fixed point, xtick={{{_ticks(ticks)}}}"
    if limits is not None:
        keys += f", xmin={_num(limits[0])}, xmax={_num(limits[1])}"
    return keys


def _infinite_d(sel: str, x: str, data: str) -> str:
    """An infinite d's marks at the panel edge (``d_edge``), dot or triangle as its flag says,
    and the label that says which infinity it is."""
    out = ""
    for style, flag in (("jf dot", 0), ("jf flagged", 1)):
        cond = sel + rf" && \thisrow{{flagged}}=={flag} && \thisrow{{d_unbounded}}!=0"
        out += rf"\addplot[forget plot, {style}, {_filter(cond)}] table[x={x}, y=d_edge] {data};"
        out += "\n"
    for sign, text in ((">0", "+"), ("<0", "-")):
        out += (
            rf"\addplot[forget plot, only marks, mark=none, nodes near coords={{$d = {text}\infty$ "
            rf"(G10)}}, every node near coord/.style={{anchor=west, xshift=2pt, font=\tiny, "
            rf"text=jfInkTwo}}, {_filter(sel + rf' && \thisrow{{d_unbounded}}{sign}')}] "
            rf"table[x={x}, y=d_edge] {data};" + "\n"
        )
    return out


# A CI with an infinite bound is labelled, never drawn as a short bar (pgfplots drops the
# infinite side of an error bar silently).
_CI_OPEN = (
    r"nodes near coords={CI unbounded}, every node near coord/.style={anchor=west, "
    r"xshift=2pt, font=\tiny, text=jfInkTwo}"
)


def _f3_tex(ex: Exports, marks: Table, summary: Table | None) -> Figure:
    data = _src(marks.name)
    recs = _recs(marks)
    every_mu = _col(marks, "mu")
    n = len(DOMAIN_ORDER) + (summary is not None)
    panels = []
    for i, dom in enumerate(DOMAIN_ORDER):
        first = i == 0
        legend = ""
        if first:  # the legend sits under the panels (below the first panel's x label)
            legend = (
                r"\addlegendimage{jf dot}\addlegendentry{cell, 95\% CI}" + "\n"
                r"\addlegendimage{jf flagged}\addlegendentry{flagged Arm P run}" + "\n"
                r"\addlegendimage{jf hollow}\addlegendentry{incomplete (out of the ranks)}" + "\n"
            )
        sel = rf"\thisrow{{panel}}=={i}"
        fin = r" && \thisrow{d_unbounded}==0"
        log_mu = _mu_axis([r["mu"] for r in recs if r["panel"] == i]) if _mu_axis(every_mu) else ""
        panels.append(
            rf"""\nextgroupplot[title={{{DOMAIN_NAME[dom]}}}, xlabel={{count $|U|$}}{log_mu}{", ylabel={$d$ (pooled-SD units)}" if first else ""}]
{legend}\jfhline{{jf zero}}{{0}}
{_zero_row("mu", data, sel)}\addplot[forget plot, jf dot, jf yci, {_filter(sel + r" && \thisrow{complete}==1 && \thisrow{flagged}==0" + fin)}]
  table[x=mu, y=d, {_yci("d_ci_lo", "d_ci_hi", "d")}] {data};
\addplot[forget plot, jf flagged, jf yci, {_filter(sel + r" && \thisrow{complete}==1 && \thisrow{flagged}==1" + fin)}]
  table[x=mu, y=d, {_yci("d_ci_lo", "d_ci_hi", "d")}] {data};
\addplot[forget plot, jf hollow, {_filter(sel + r" && \thisrow{complete}==0")}] table[x=mu, y=d] {data};
\addplot[forget plot, only marks, mark=none, {_CI_OPEN}, {_filter(sel + r" && \thisrow{ci_unbounded}==1")}]
  table[x=mu, y=d] {data};
{_infinite_d(sel + r" && \thisrow{complete}==1", "mu", data)}"""
        )
    tables = [marks]
    if summary is not None:
        tables.append(summary)
        s = _src(summary.name)
        panels.append(
            rf"""\nextgroupplot[title={{Spearman $\rho(\mu, d)$}}, y dir=reverse, xmin=-1.1, xmax=1.1,
  ymin=-0.6, ymax={_num(len(DOMAIN_ORDER) + 0.5)}, xtick={{-1,-0.5,0,0.5,1}}, xticklabels={{$-1$,,0,,1}},
  ytick={{{_ticks(range(len(DOMAIN_ORDER) + 1))}}}, axis y line*=right,
  yticklabels={{{_labels([DOMAIN_NAME[d] for d in DOMAIN_ORDER] + ["Pooled"])}}}, xlabel={{$\rho$}}]
\jfvline{{jf zero}}{{0}}
\jfvline{{jf bar}}{{{_num(H1_RHO_DOM)}}}
\addplot[forget plot, only marks, mark=none, jf xci=jfInkTwo, {_filter(r"\thisrow{is_pooled}==0")}]
  table[x=rho, y=row, {_xci("loo_lo", "loo_hi", "rho")}] {s};
\addplot[forget plot, jf dot, {_filter(r"\thisrow{is_pooled}==0")}] table[x=rho, y=row] {s};
\addplot[forget plot, only marks, mark=*, mark size=2.2pt, mark options={{fill=jfInk, draw=white}},
  error bars/x dir=both, error bars/x explicit, error bars/error mark=none,
  error bars/error bar style={{jfInk, line width=1.2pt}}, {_filter(r"\thisrow{is_pooled}==1")}]
  table[x=rho, y=row, {_xci("ci_lo", "ci_hi", "rho")}] {s};
\addplot[forget plot, only marks, mark=none, point meta=explicit symbolic, nodes near coords,
  every node near coord/.style={{anchor=south, yshift=2pt, font=\scriptsize, text=jfInk,
  fill=white, inner sep=1pt}}]
  table[x=label_x, y=row, meta=rho_text] {s};
"""
        )
    body = rf"""\begin{{tikzpicture}}
\begin{{groupplot}}[jf, group style={{group size={n} by 1, horizontal sep=0.75cm}},
  width={_num(1.0 / n + 0.02)}\linewidth, height=4.4cm,
  legend style={{at={{(0,-0.32)}}, anchor=north west, /tikz/every even column/.append style={{column sep=8pt}}}},
  legend columns=3]
{"".join(panels)}\end{{groupplot}}
\end{{tikzpicture}}
"""
    return _snippet("f3_rank_transport", CAPTION_F3, ex, tables, body)


# --------------------------------------------------------------------------- tex: F4


# H2's checks in ``confirm._h2_verdict``'s order, the first that applies reported (a test
# derives the order from that function and pins this tuple to it).
H2_RULES = (
    (
        "underpowered",
        (
            rf"H2 is underpowered with fewer than {H2_MIN_RESOLVABLE} resolvable cells or fewer "
            rf"than {confirm.MIN_DOMAINS} scored domains"
        ),
    ),
    (
        "falsified",
        (
            rf"otherwise falsified if at least {confirm.MIN_DOMAINS} scored domains have a CI "
            rf"lower bound $\le {H2_FALSIFY_LB:g}$"
        ),
    ),
    (
        "pass",
        rf"otherwise it passes if every scored domain has balanced accuracy $\ge {H2_BA:g}$",
    ),
    ("not_supported", r"and is not supported if not"),
)
CAPTION_F4 = (
    r"Sign prediction (H2, confirmatory). Each domain's grid cells ordered by their filed "
    r"$\mathrm{frac\_unstable}$; dashed line: the frozen per-domain threshold "
    r"$\theta^*_{\mathrm{dom}}$ (the domain median, fixed at gate 1), so cells to its right are "
    r"filed as predicted positive. Points: $\Delta$ in points with its hybrid 95\% interval, "
    r"the interval that decides sign-resolvability; filled: sign-resolvable, hollow: not "
    r"resolvable, crosses: incomplete; \dag{} marks a cell with a degenerate-flagged Arm P run "
    r"(kept in every statistic). Under each panel: its count of resolvable cells, then the "
    r"domain's balanced accuracy and 95\% stratified-bootstrap CI when it is scored (at least "
    rf"{H2_MIN_SCORED} resolvable cells), or the pre-registered reason it is not. "
    + "; ".join(phrase for _, phrase in H2_RULES)
    + "."
)


def _f4_tex(ex: Exports, marks: Table, threshold: Table, summary: Table | None) -> Figure:
    data = _src(marks.name)
    th = {r["domain"]: r for r in _recs(threshold)}
    notes = {} if summary is None else {r["domain"]: r["note"] for r in _recs(summary)}
    recs = _recs(marks)
    doms = [d for d in DOMAIN_ORDER if d in th]
    panels = []
    for dom in doms:
        i = DOMAIN_ORDER.index(dom)
        cells = [r for r in recs if r["domain"] == dom]
        names = [_typeset_safe(r["cell_id"].replace("__", " ")) for r in cells]
        sel = rf"\thisrow{{panel}}=={i}"
        first = dom == doms[0]
        legend = ""
        if first:
            legend = (
                r"\addlegendimage{jf dot}\addlegendentry{resolvable}" + "\n"
                r"\addlegendimage{jf hollow}\addlegendentry{not resolvable}" + "\n"
                r"\addlegendimage{only marks, mark=x, mark size=2pt, jfInkTwo}"
                r"\addlegendentry{incomplete}" + "\n"
                r"\addlegendimage{empty legend}\addlegendentry{\dag{} flagged Arm P run}" + "\n"
            )
        # the outline's "unresolvable cells ... counted": always, with or without verdicts
        count = f"{th[dom]['n_resolvable']} of {th[dom]['n_cells']} resolvable"
        text = f"{{{count}}}" + (rf"\\{{{notes[dom]}}}" if dom in notes else "")
        note = (
            rf"\node[jf note, anchor=north west, align=left, text width={_num(0.9 / len(doms))}\linewidth] at "
            rf"(rel axis cs:0,-0.42) {{{text}}};" + "\n"
        )
        b = th[dom]["boundary"]
        theta = rf"$\theta^*_{{\mathrm{{{dom}}}}}$ = {th[dom]['theta_star']:.4f}"
        panels.append(
            rf"""\nextgroupplot[title={{{DOMAIN_NAME[dom]}\\{theta}}}, title style={{align=center}},
  xmin=0.4, xmax={_num(len(cells) + 0.6)},
  xtick={{{_ticks(range(1, len(cells) + 1))}}}, xticklabels={{{_labels(names)}}},
  x tick label style={{rotate=55, anchor=north east, font=\tiny}}{", ylabel={$\\Delta$ (points)}" if first else ""}]
{legend}\jfhline{{jf zero}}{{0}}
{_zero_row("rank", data, sel)}\jfvline{{jf bar}}{{{_num(b)}}}
\node[jf note, anchor=south east, font=\tiny] at ({{axis cs:{_num(b)},0}}|-{{rel axis cs:0,0}}) {{pred.\ $-$}};
\node[jf note, anchor=south west, font=\tiny] at ({{axis cs:{_num(b)},0}}|-{{rel axis cs:0,0}}) {{pred.\ $+$}};
\addplot[forget plot, jf dot, jf yci, {_filter(sel + r" && \thisrow{resolvable}==1")}]
  table[x=rank, y=delta, {_yci("hybrid_lo", "hybrid_hi", "delta")}] {data};
\addplot[forget plot, jf hollow, jf yci=jfInkTwo, {_filter(sel + r" && \thisrow{resolvable}==0 && \thisrow{complete}==1")}]
  table[x=rank, y=delta, {_yci("hybrid_lo", "hybrid_hi", "delta")}] {data};
\addplot[forget plot, only marks, mark=x, mark size=2pt, jfInkTwo, {_filter(sel + r" && \thisrow{complete}==0")}]
  table[x=rank, y=delta] {data};
\addplot[forget plot, only marks, mark=none, nodes near coords={{\dag}}, every node near coord/.style={{anchor=south west, xshift=1pt, font=\scriptsize, text=jfInk}},
  {_filter(sel + r" && \thisrow{flagged}==1")}] table[x=rank, y=delta] {data};
{note}"""
        )
    tables = [marks, threshold] + ([summary] if summary is not None else [])
    # the threshold and summary tables are drawn from their inlined values; reference them so
    # the snippet names every file it was built from
    refs = "".join(rf"% values inlined from {_src(t.name)}" + "\n" for t in tables[1:])
    body = rf"""{refs}\begin{{tikzpicture}}
\begin{{groupplot}}[jf, group style={{group size={len(doms)} by 1, horizontal sep=0.8cm}},
  width={_num(0.98 / len(doms) + 0.05)}\linewidth, height=4.4cm,
  legend style={{at={{(0,1.36)}}, anchor=south west, /tikz/every even column/.append style={{column sep=8pt}}}},
  legend columns=4]
{"".join(panels)}\end{{groupplot}}
\end{{tikzpicture}}
"""
    return _snippet("f4_sign_prediction", CAPTION_F4, ex, tables, body)


# --------------------------------------------------------------------------- tex: F5


CAPTION_F5 = (
    r"The mediator chain (H4, secondary, localizing). Top row, L1: each grid cell's filed "
    r"count $|U|$ (a log axis when every count is positive) against its early-rank slope "
    r"(centred RankMe per epoch over epochs 0--5, mean over the three Arm P seeds). The right "
    r"panel shows the CIFAR-100 anchor cells as context only: the source theory calls the "
    r"init-time quantity null on images, so the anchors are not a check that the code is right. "
    r"Bottom row, L2: the early-rank slope against benefit $d$; a cell with $d = \pm\infty$ "
    r"(G10) ranks at its extreme and is drawn at the panel edge, labelled. Panel titles: the "
    r"domain's Spearman $\rho$ for that link with its 95\% bootstrap CI. Strip: each link's "
    r"pre-registered reading per domain (a link fails at $\rho < "
    rf"{H4_FAIL:g}$ or a CI lower bound $\le 0$, checked first, and holds at $\rho \ge "
    rf"{H4_HOLD:g}$; mediation holds where $|\rho(\mathrm{{slope}}, d)| \ge |\rho(|U|, d)| - "
    rf"{H4_MED_MARGIN:g}$ and is uninformative where $|\rho(|U|, d)| < {H4_MED_MARGIN:g}$). The "
    r"strip localizes a failure on whichever link it falls; a null here is a result, not a "
    r"missing one."
)


def _ci_text(rho: float, ci: tuple[float, float]) -> tuple[str, str]:
    """ρ and its 95% CI as two printed strings (the CI empty when it is not defined)."""
    if math.isnan(rho):
        return "undefined", ""
    if any(math.isnan(x) for x in ci):
        return f"{rho:.2f}", ""
    return f"{rho:.2f}", f"95\\% CI [{ci[0]:.2f}, {ci[1]:.2f}]"


def _f5_tex(ex: Exports, marks: Table, links: Table | None) -> Figure:
    data = _src(marks.name)
    lk = {} if links is None else {(r["domain"], r["link"]): r for r in _recs(links)}
    has_anchor = any(r["role"] == "anchor" for r in _recs(marks))
    panels = []

    def title(head: str, dom: str, link: str) -> str:
        """The panel title, with H4's ρ and CI for this link as a second line when known."""
        r = lk.get((dom, link))
        if r is None:
            return head
        rho, ci = _ci_text(r["rho"], (r["ci_lo"], r["ci_hi"]))
        out = rf"{head}\\{{\scriptsize {link} $\rho$ = {rho}}}"
        return out + (rf"\\{{\scriptsize {ci}}}" if ci else "")

    def cells(sel: str, x: str, y: str) -> str:
        fin = r" && \thisrow{d_unbounded}==0" if y == "d" else ""
        out = "".join(
            rf"\addplot[forget plot, {style}, {_filter(sel + cond)}] table[x={x}, y={y}] {data};"
            + "\n"
            for style, cond in (
                ("jf dot", r" && \thisrow{complete}==1 && \thisrow{flagged}==0" + fin),
                ("jf flagged", r" && \thisrow{complete}==1 && \thisrow{flagged}==1" + fin),
                ("jf hollow", r" && \thisrow{complete}==0"),
            )
        )
        if y == "d":
            out += _infinite_d(sel + r" && \thisrow{complete}==1", x, data)
        return out

    recs = _recs(marks)
    log = bool(_mu_axis(_col(marks, "mu")))  # one axis kind for the whole figure

    def mu_axis(panel: int) -> str:
        return _mu_axis([r["mu"] for r in recs if r["panel"] == panel]) if log else ""

    for i, dom in enumerate(DOMAIN_ORDER):
        panels.append(
            rf"""\nextgroupplot[title={{{title(DOMAIN_NAME[dom], dom, "L1")}}}, xlabel={{count $|U|$}}{mu_axis(i)}{", ylabel={early-rank slope}" if i == 0 else ""}]
{cells(rf"\thisrow{{panel}}=={i}", "mu", "early_rank_slope")}"""
        )
    if has_anchor:
        panels.append(
            rf"""\nextgroupplot[title={{Anchors (context)}}, xlabel={{count $|U|$}}{mu_axis(ANCHOR_PANEL)}]
\addplot[forget plot, only marks, mark=diamond*, mark size=2.6pt, mark options={{fill=jfOrange, draw=white}},
  point meta=explicit symbolic, nodes near coords, every node near coord/.style={{anchor=west, font=\scriptsize, text=jfInk}},
  {_filter(rf"\thisrow{{panel}}=={ANCHOR_PANEL}")}] table[x=mu, y=early_rank_slope, meta=backbone] {data};
"""
        )
    else:
        panels.append("\\nextgroupplot[group/empty plot, xmin=0, xmax=1, ymin=0, ymax=1]\n")
    for i, dom in enumerate(DOMAIN_ORDER):
        legend = ""
        if i == 0:  # under the bottom-left panel (the groupplot's legend style)
            legend = (
                r"\addlegendimage{jf dot}\addlegendentry{grid cell}" + "\n"
                r"\addlegendimage{jf flagged}\addlegendentry{flagged Arm P run}" + "\n"
                r"\addlegendimage{jf hollow}\addlegendentry{incomplete}" + "\n"
                r"\addlegendimage{only marks, mark=diamond*, mark size=2.6pt, "
                r"mark options={fill=jfOrange, draw=white}}\addlegendentry{anchor (context)}" + "\n"
            )
        panels.append(
            rf"""\nextgroupplot[title={{{title(DOMAIN_NAME[dom], dom, "L2")}}}, xlabel={{early-rank slope}}{", ylabel={$d$ (pooled-SD units)}" if i == 0 else ""}]
{legend}\jfhline{{jf zero}}{{0}}
{_zero_row("early_rank_slope", data, rf"\thisrow{{panel}}=={i}")}{cells(rf"\thisrow{{panel}}=={i}", "early_rank_slope", "d")}"""
        )
    panels.append("\\nextgroupplot[group/empty plot, xmin=0, xmax=1, ymin=0, ymax=1]\n")
    tables = [marks]
    strip = ""
    if links is not None:
        tables.append(links)
        s = _src(links.name)
        loc = {r["domain"]: r["localizing"] for r in _recs(links)}
        locs = "".join(
            rf"\node[jf note, anchor=west, text=jfInk] at (axis cs:{_num(i - 0.12)},3) {{{loc[d]}}};"
            + "\n"
            for i, d in enumerate(DOMAIN_ORDER)
        )
        # status colours ship with the status word (never colour alone): holds / fails /
        # indeterminate take the reserved status hues, every other reading a hollow grey ring
        classes = (
            (0, r"mark=*, mark options={fill=jfGood, draw=white}"),
            (1, r"mark=*, mark options={fill=jfBad, draw=white}"),
            (2, r"mark=*, mark options={fill=jfWarn, draw=white}"),
            (3, r"mark=o, mark options={draw=jfInkTwo}"),
        )
        dots = "".join(
            rf"\addplot[forget plot, only marks, mark size=2.6pt, {style}, "
            rf"{_filter(rf'\thisrow{{status_code}}=={code}')}] table[x=col, y=row] {s};" + "\n"
            for code, style in classes
        )
        strip = rf"""\begin{{axis}}[jf, at={{(group c1r2.south west)}}, anchor=north west, yshift=-2.7cm,
  width=0.92\linewidth, height=3.0cm, scale only axis, axis lines=box, axis line style={{draw=none}},
  major tick length=0pt, y dir=reverse, xmin=-0.3, xmax=2.7, ymin=-0.6, ymax=3.5,
  xtick={{0,1,2}}, xticklabels={{{_labels([DOMAIN_NAME[d] for d in DOMAIN_ORDER])}}}, xticklabel pos=upper,
  x tick label style={{anchor=south west, xshift=-4pt, font=\scriptsize, text=jfInk}},
  ytick={{0,1,2,3}}, yticklabels={{{{L1 ($\mu$ $\rightarrow$ slope)}},{{L2 (slope $\rightarrow$ $d$)}},{{mediation}},{{localizing call}}}},
  title={{H4 readings per domain}}]
{dots}\addplot[forget plot, only marks, mark=none, point meta=explicit symbolic, nodes near coords,
  every node near coord/.style={{anchor=west, xshift=4pt, font=\scriptsize, text=jfInk}}] table[x=col, y=row, meta=status] {s};
{locs}\end{{axis}}
"""
    body = rf"""\begin{{tikzpicture}}
\begin{{groupplot}}[jf, group style={{group size=4 by 2, horizontal sep=0.85cm, vertical sep=2.3cm}},
  width=0.29\linewidth, height=3.9cm, title style={{align=center}},
  legend style={{at={{(0,-0.34)}}, anchor=north west, /tikz/every even column/.append style={{column sep=8pt}}}},
  legend columns=4]
{"".join(panels)}\end{{groupplot}}
{strip}\end{{tikzpicture}}
"""
    return _snippet("f5_mediator_chain", CAPTION_F5, ex, tables, body)


# --------------------------------------------------------------------------- tex: F6


CAPTION_F6 = (
    r"Variance decomposition of the benefit grid (H3, secondary). Left: shares of non-seed "
    r"variance from the expected-mean-squares estimator (a negative component is set to 0 and "
    rf"reported), with percentile 95\% CIs from the full-pipeline bootstrap ($B$ = {B_H3:,}); "
    rf"dashed line: the pre-registered {H3_SHARE * 100:g}\% bar for the main-effect share. "
    r"Right: per domain, the fitted backbone main effects $\hat\alpha_b$, with the backbones "
    r"placed in the descending order of $\mu$'s predictor-side factor $T_b$, so a strictly "
    rf"falling line is an exact rank match (chance 1/{math.factorial(len(BACKBONES))} per domain). "
    rf"H3 passes with the {H3_SHARE * 100:g}\% share and a match in at least "
    rf"{H3_MIN_ORDER_DOMAINS} of {len(DOMAIN_ORDER)} domains; it is falsified by an interaction "
    r"share above the combined main effects, or by a mismatch in at least "
    rf"{H3_MIN_ORDER_DOMAINS} domains when H1 passes."
)


def _f6_tex(ex: Exports, shares: Table, order: Table) -> Figure:
    s, o = _src(shares.name), _src(order.name)
    rows = list(range(len(SHARE_ROWS)))
    calls = {}
    for r in _recs(order):
        calls[r["domain"]] = r["order"]
    panels = [
        rf"""\nextgroupplot[width=0.34\linewidth, y dir=reverse, xmin=0, xmax=1, ymin=-0.6, ymax={_num(len(rows) - 0.4)},
  ytick={{{_ticks(rows)}}}, yticklabels={{{_labels([lab for _, lab in SHARE_ROWS])}}},
  xlabel={{share of non-seed variance}}, title={{Variance shares}}]
\jfvline{{jf bar}}{{{_num(H3_SHARE)}}}
\addplot[forget plot, only marks, mark=*, mark size=2.2pt, mark options={{fill=jfInk, draw=white}}, jf xci=jfInk,
  {_filter(r"\thisrow{row}==0")}] table[x=share, y=row, {_xci("ci_lo", "ci_hi", "share")}] {s};
\addplot[forget plot, only marks, mark=*, mark size=1.9pt, mark options={{fill=jfInkTwo, draw=white}}, jf xci=jfInkTwo,
  {_filter(r"\thisrow{row}>0")}] table[x=share, y=row, {_xci("ci_lo", "ci_hi", "share")}] {s};
"""
    ]
    alphas = defaultdict(list)
    for r in _recs(order):
        alphas[r["domain"]].append(r["alpha"])
    for i, dom in enumerate(DOMAIN_ORDER):
        call = calls.get(dom, "undefined")
        empty = not _finite(alphas[dom])
        # a domain without a 3-backbone order has no α̂ to draw: fixed limits and a word, so
        # the panel reads "undefined" rather than collapsing to an empty range
        limits = ", ymin=-1, ymax=1" if empty else ""
        word = (
            r"\node[jf note, anchor=center, align=center, fill=white, font=\tiny] "
            r"at (rel axis cs:0.5,0.5) {no 3-backbone\\order};" + "\n"
            if empty
            else ""
        )
        panels.append(
            rf"""\nextgroupplot[width=0.22\linewidth, title={{{DOMAIN_NAME[dom]}\\{{\scriptsize {call}}}}}{limits},
  xmin=-0.4, xmax=2.4, xtick={{0,1,2}}, xticklabels={{{",".join(T_B_ORDER)}}},
  xlabel={{by $T_b$, desc.}}{", ylabel={$\\hat\\alpha_b$}" if i == 0 else ""}]
\jfhline{{jf zero}}{{0}}
{_zero_row("x", o, rf"\thisrow{{panel}}=={i}")}{word}\addplot[forget plot, jfBlue, line width=0.8pt, mark=*, mark size=1.9pt, mark options={{fill=jfBlue, draw=white}},
  {_filter(rf"\thisrow{{panel}}=={i}")}] table[x=x, y=alpha] {o};
"""
        )
    body = rf"""\begin{{tikzpicture}}
\begin{{groupplot}}[jf, group style={{group size=4 by 1, horizontal sep=0.9cm}}, height=4.0cm,
  title style={{align=center}}]
{"".join(panels)}\end{{groupplot}}
\end{{tikzpicture}}
"""
    return _snippet("f6_variance", CAPTION_F6, ex, [shares, order], body)


# --------------------------------------------------------------------------- tex: F7


CAPTION_F7 = (
    r"The count $|U|$ against the trivial controls (H5, secondary). For each control, the "
    r"paired-bootstrap "
    r"$\Delta\rho = \rho_{\mathrm{pooled}}(|U|) - |\rho_{\mathrm{pooled}}(\mathrm{control})|$ "
    rf"(dot) and its one-sided {100 - H5_BOUND_PCTL:g}\% lower bound (the "
    rf"{H5_BOUND_PCTL:g}th percentile; left whisker end). Solid line: 0; dashed line: the "
    rf"pre-registered margin {H5_MARGIN:.2f}. H5 passes only if every control has "
    rf"$\Delta\hat\rho \ge {H5_MARGIN:.2f}$ with its bound above 0; a control whose bound is "
    r"at or below 0 falsifies H5, since $|U|$ is then not shown to beat it; for the one-epoch "
    r"slope (control C6) the pre-registration then withdraws the `before any training' "
    r"framing. A domain where a control is constant is dropped for both $|U|$ and that "
    r"control, and a bound left undefined by discarded replicates is noted (at right)."
)


def _f7_tex(ex: Exports, t: Table) -> Figure:
    recs = _recs(t)
    data = _src(t.name)
    xs = _finite([*(r["delta_rho"] for r in recs), *(r["bound"] for r in recs)])
    lo, hi = min([0.0, *xs]) - 0.05, max([H5_MARGIN, *xs]) + 0.05
    notes = ""
    for r in recs:
        parts = []
        if math.isnan(r["delta_rho"]):
            parts.append("undefined")
        elif math.isnan(r["bound"]):  # no whisker is not a tight bound: say so
            parts.append("bound undefined (all replicates discarded)")
        if r["dropped"] != "none":
            parts.append(f"dropped: {r['dropped']}")
        if parts:
            notes += (
                rf"\node[jf note, anchor=west] at ({{rel axis cs:1,0}}|-{{axis cs:0,{r['row']}}}) "
                rf"{{{'; '.join(parts)}}};" + "\n"
            )
    body = rf"""\begin{{tikzpicture}}
\begin{{axis}}[jf, width=0.62\linewidth, height=4.6cm, y dir=reverse, ymin=-0.6, ymax={_num(len(recs) - 0.4)},
  xmin={_num(lo)}, xmax={_num(hi)}, ytick={{{_ticks(range(len(recs)))}}},
  yticklabels={{{_labels([CONTROL_NAME[r["control"]] for r in recs])}}},
  xlabel={{$\Delta\rho = \rho_{{\mathrm{{pooled}}}}(|U|) - |\rho_{{\mathrm{{pooled}}}}(\mathrm{{control}})|$}}]
\jfvline{{jf zero}}{{0}}
\jfvline{{jf bar}}{{{_num(H5_MARGIN)}}}
\addplot[forget plot, jf dot, error bars/x dir=minus, error bars/x explicit, error bars/error mark=|,
  error bars/error bar style={{jfBlue, line width=0.8pt}}, error bars/error mark options={{jfBlue, line width=0.8pt, mark size=2.5pt}}]
  table[x=delta_rho, y=row, x error minus expr=\thisrow{{delta_rho}}-\thisrow{{bound}}] {data};
{notes}\end{{axis}}
\end{{tikzpicture}}
"""
    return _snippet("f7_controls", CAPTION_F7, ex, [t], body)


# --------------------------------------------------------------------------- tex: F8


CAPTION_F8 = (
    r"Smoke-test sanity check and anchor context. Left: centred RankMe trajectories of the "
    r"CIFAR-100 predictor init-gain pair \texttt{-mulo}/\texttt{-muhi}, chosen to straddle "
    r"$|U| = 0$ at initialization. This is a sanity check, not a reproduction of the source "
    r"paper's tabular phase boundary: the collapse side sits at gain $g \ge 10$, more than 15 "
    r"times the paper's equilibrium $s_{\max}$, and the predictor re-equilibrates in training. "
    r"Right: the anchor cells' early-rank slope (mean over three Arm P seeds) with its 95\% CI "
    r"where anchor OK was evaluated (anchor OK asks whether every lower bound is above 0); an "
    r"anchor without a slope, and the reason anchor OK is not evaluated when it is not, are "
    r"noted below. Evidence that the code implements its specification comes from the oracle "
    r"comparison (\S 4.2.1) and the clean-room audits (App.~A.9.2), not from this figure."
)


def _f8_tex(
    ex: Exports, anchor: Table | None, smoke: Table | None, notes: Sequence[str] = ()
) -> Figure:
    panels, tables = [], []
    if smoke is not None:
        tables.append(smoke)
        s = _src(smoke.name)
        recs = _recs(smoke)
        runs = list(dict.fromkeys(r["run"] for r in recs))
        if len(runs) > 2:
            raise ValueError(f"the smoke panel draws a pair, got runs {runs}")
        colors = ("jfBlue", "jfOrange")  # categorical slots 1-2: validated all-pairs
        lines, ends = "", ""
        for k, run in enumerate(runs):
            # one table, both runs: each line keeps its own rows (run_index)
            lines += (
                rf"\addplot[{colors[k]}, line width=1pt, mark=none, "
                rf"{_filter(rf'\thisrow{{run_index}}=={k}')}] table[x=epoch_frac, y=rankme_c] {s};"
                + "\n"
                + rf"\addlegendentry{{\texttt{{-{run}}}}}"
                + "\n"
            )
            last = [r for r in recs if r["run"] == run and math.isfinite(r["rankme_c"])]
            if last:  # a direct label at the line's end, besides the legend
                ends += (
                    rf"\node[jf note, anchor=west] at (axis cs:{_num(last[-1]['epoch_frac'])},"
                    rf"{_num(last[-1]['rankme_c'])}) {{\texttt{{-{run}}}}};" + "\n"
                )
        panels.append(
            rf"""\nextgroupplot[title={{Smoke pair (sanity check)}}, xlabel={{epoch}}, ylabel={{centred RankMe}},
  legend style={{at={{(0.02,0.98)}}, anchor=north west}}]
{lines}{ends}"""
        )
    if anchor is not None and anchor.rows:
        tables.append(anchor)
        a = _src(anchor.name)
        recs = _recs(anchor)
        panels.append(
            rf"""\nextgroupplot[title={{Anchor cells}}, xmin=-0.6, xmax={_num(len(recs) - 0.4)}, xtick={{{_ticks(range(len(recs)))}}},
  xticklabels={{{_labels([_typeset_safe(r["backbone"]) for r in recs])}}}, xlabel={{CIFAR-100 backbone}}, ylabel={{early-rank slope}}]
\jfhline{{jf zero}}{{0}}
{_zero_row("x", a, r"\thisrow{x}>=0")}\addplot[forget plot, only marks, mark=diamond*, mark size=2.6pt, mark options={{fill=jfOrange, draw=white}}, jf yci=jfOrange]
  table[x=x, y=early_rank_slope, {_yci("ci_lo", "ci_hi", "early_rank_slope")}] {a};
"""
        )
    body = rf"""\begin{{tikzpicture}}
\begin{{groupplot}}[jf, group style={{group size={len(panels)} by 1, horizontal sep=1.3cm}},
  width=0.42\linewidth, height=4.2cm]
{"".join(panels)}\end{{groupplot}}
{_notes_below(notes)}\end{{tikzpicture}}
"""
    return _snippet("f8_anchor_smoke", CAPTION_F8, ex, tables, body)


def _notes_below(notes: Sequence[str]) -> str:
    """Escaped notes under a whole picture, one per line."""
    if not notes:
        return ""
    lines = r"\\".join(notes)
    return (
        r"\node[jf note, anchor=north west, align=left, text width=0.84\linewidth] at "
        rf"([yshift=-2pt]current bounding box.south west) {{{lines}}};" + "\n"
    )


# --------------------------------------------------------------------------- build + write


def build(
    ex: Exports,
    *,
    predictions: Sequence[Mapping[str, str]],
    verdicts: scorecard.Verdicts | None = None,
    smoke: Mapping[str, Sequence[Snapshot]] | None = None,
) -> tuple[Figure, ...]:
    """Every figure the inputs support, in outline order (F1 is a hand-drawn schematic with no
    data, so it is not here). Without ``verdicts`` the verdict layers are left out: F3's summary
    panel, F4's notes, F5's strip, F8's anchor CIs, and F6 and F7 entirely. F8's smoke panel
    needs ``smoke`` (``{run suffix: snapshots}``)."""
    figs = [
        _f2_tex(ex, f2_benefit_grid(ex)),
        _f2b_tex(ex, f2_arm_floor(ex)),
        _f3_tex(ex, f3_rank_transport(ex), None if verdicts is None else f3_rank_summary(verdicts)),
        _f4_tex(
            ex,
            f4_sign_prediction(ex, predictions),
            f4_sign_threshold(ex, predictions),
            None if verdicts is None else f4_sign_summary(verdicts),
        ),
        _f5_tex(ex, f5_mediator_chain(ex), None if verdicts is None else f5_links(verdicts)),
    ]
    if verdicts is not None:
        figs.append(_f6_tex(ex, f6_variance_shares(verdicts), f6_backbone_order(verdicts)))
        figs.append(_f7_tex(ex, f7_controls(verdicts)))
    anchor = f8_anchor(ex, None if verdicts is None else verdicts.anchor)
    smoke_t = None if smoke is None else f8_smoke(smoke)
    if anchor.rows or smoke_t is not None:
        notes = _anchor_gaps(ex, verdicts)
        figs.append(_f8_tex(ex, anchor if anchor.rows else None, smoke_t, notes))
    return tuple(figs)


def _preview(figs: Sequence[Figure]) -> str:
    """A standalone document with one page per figure, to check that every snippet compiles. Run
    ``pdflatex -output-directory=<elsewhere> figures-preview.tex`` from the output folder: its
    ``.aux``/``.log``/``.pdf`` left there would make the next ``write`` refuse the folder."""
    inputs = "".join(f"\\input{{{f.stem}.tex}}\n" for f in figs)
    return (
        "% figures-preview.tex: generated by tools/figures.py; one page per figure.\n"
        "\\documentclass[tikz, border=4pt]{standalone}\n"
        "\\usepackage{pgfplots}\n\\usepgfplotslibrary{groupplots}\n\\pgfplotsset{compat=1.18}\n"
        "\\newcommand{\\jepafigdir}{.}\n"
        "\\begin{document}\n" + inputs + "\\end{document}\n"
    )


def write(figs: Sequence[Figure], out_dir: Path) -> list[Path]:
    """Write every figure's CSVs and snippet, and ``figures-preview.tex``, atomically, into
    ``out_dir``; return the paths in write order.

    Refuses a folder holding any file this run would not write: a figure left from an earlier
    run on other data (say F6 from a run with verdicts) would otherwise sit beside fresh ones."""
    out_dir = Path(out_dir)
    files: dict[str, bytes] = {}
    for f in figs:
        for t in f.tables:
            files[t.name] = t.to_bytes()
        files[f"{f.stem}.tex"] = f.tex.encode("utf-8")
    files[PREVIEW] = _preview(figs).encode("utf-8")
    if out_dir.exists():
        foreign = sorted(p.name for p in out_dir.iterdir() if p.name not in files)
        if foreign:
            raise ValueError(
                f"{out_dir}: holds files this run does not write ({', '.join(foreign)}); use an "
                "empty folder so no figure from other data sits beside these"
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, data in files.items():
        atomic_write_bytes(out_dir / name, data)
        paths.append(out_dir / name)
    return paths
