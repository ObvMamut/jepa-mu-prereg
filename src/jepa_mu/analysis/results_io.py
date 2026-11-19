"""``results/results.csv``: the study's one table of measurements, and its only writer.

Spec: 05 §6 (the table, its 32 columns, "a second write of an existing key is an error"), 06:450
(only this module appends, under ``results/.lock``); digest B G11-G15, C1, C2, R27 and T15; digest
A §5 (rows per checkpoint), G-A3 and G-A8 (status and note); digest C G-2 / G-7; controller
rulings X4 and X5; plan rulings R9 (the ``expected_rows`` signature, ``ANY_LR``) and R15 (a diverged
seed 0's rows); the Task 5 fix-round rulings R-T5a, R-T5b and R-T5c.

**The file is append-only for the life of the study**, so its schema cannot change after the first
row is written: any later change is a migration of a file whose whole point is that nobody edits
it. Everything below is therefore fixed before P2, and **every rule the reader checks is also
checked on the way in**, so no sequence of appends can produce a file ``read_results`` refuses.

Schema
------
``COLUMNS`` is 05 §6.2's 32 columns in their order (13b ``checkpoint`` sits after ``layer``), plus
``probe_lr`` as column 33 (X5, B G11). One row is one measurement; the run's facts (epochs, GPU-h,
mediator summaries) are copied onto each of its rows so an analysis is one read and a ``groupby``.
Nothing derived (Δ, d, ρ, a verdict) is ever stored (05 §6.1).

The dedupe key is ``DEDUPE_KEY = (run_id, endpoint, probe_seed, layer, checkpoint, metric,
probe_lr)``. 05's five-tuple lacked two fields:

* ``metric`` (B C1): every audited run writes a retrieval ``mrr`` row *and* a ``top1_acc`` row, and
  under the five-tuple the second is a duplicate key.
* ``probe_lr`` (B C3/G11): the LR choice is made on validation accuracy, which 05 never stored, so
  nobody could re-check it. Each probed checkpoint now writes 9 ``val_top1_acc`` rows (3 LRs x 3
  probe seeds; ``value`` = correct/n_val and ``n_test`` holds n_val) and 3 ``top1_acc`` test rows
  whose ``probe_lr`` is the chosen LR. A test row's key therefore names the LR it was read at.

Why the 12 probe rows go in **one** append batch, with the 3 kNN rows (Review Focus 5). A
re-evaluation that reproduces the numbers is skipped row by row: ``LockedCsv`` ignores
``timestamp_utc`` (its ``volatile`` column) when it compares an existing key's bytes. A
re-evaluation that picked a *different* LR would bring new test keys, which alone would append a
second answer. But the batch must carry the 9 val rows (below), whose keys do not depend on the
choice and whose values must have changed for the choice to change: they collide,
``DuplicateKeyError`` is raised before any byte is written, and the batch is all-or-nothing.

``row_id`` is the sha1-12 of the key's cells joined by ``\\x1f``. ``balanced_acc`` is not a metric
(B C2): no endpoint produces it, and H2's BA is a derived domain statistic. ``hard_ceiling`` is
stored verbatim (X4), never relabelled ``epoch_cap``. ``stopped_by=""`` is Arm R's, and only its
(R2: a rand run trains 0 epochs). Values are floats written with ``repr`` and parsed with
``float()``: bit-exact both ways (pandas' default parser is not; use
``float_precision="round_trip"``). ``validate_row`` refuses any other spelling, so a re-evaluation
cannot collide on ``"0.5"`` vs ``"0.50"``.

Which runs have rows (R-T5c)
----------------------------
Only unsuffixed grid runs (p2-p7) of a cell the grid may train: a primary or alternate row of
``predictions-v1.csv`` (G3 may swap an alternate in) or one of the two grid anchors. Seeds are
Arm P 0-2, Arm S 0-4, Arm R 0-2, and anchor cells train Arm P only. Sweep, P1 and smoke runs
never have rows. ``validate_row`` and ``expected_rows`` call the same predicate, so the writer
and the expected set cannot disagree. A row's ``domain`` is its cell's domain in
``predictions-v1.csv`` (read once, sha256-checked by ``analysis.frozen.load_predictions``).

Status and note (digest A)
--------------------------
* **RD-A3** (A G-A3): a degenerate-retrieval flag is per run and puts ``flagged_degenerate`` on
  every row of that Arm P run's *primary* checkpoint; hfix, Arm S and Arm R rows are never
  flagged. A flagged row gives its reason in ``note`` (05 col 30): ``retrieval_flag``, or
  ``nonfinite_features``; ``retrieval_flag`` appears on flagged rows only.
* **RD-A8** (A G-A8): if a checkpoint's features hold a non-finite value, every row of that
  checkpoint carries ``note=nonfinite_features``; linear, kNN and attentive report the
  train-majority share (so the val counts tie and the test rows sit at ``select_lr``'s tie-break
  LR), and the retrieval rows are empty and flagged.
* ``excluded_prereg`` has no reason vocabulary yet; a later amendment can add one (adding a note
  value only loosens the check, so old rows stay valid).

Batch rules (R-T5b), checked by ``stage_rows``, ``commit_staged`` and ``read_results`` alike
-----------------------------------------------------------------------------------------
* No key twice; one ``top1_acc`` answer per key minus ``probe_lr``.
* Each linear or attentive test row (except R15's) has its group's 9 val rows **in the same
  batch**, sharing one n_val; each val value is an exact count over n_val (``value x n_val``
  recovered and re-divided); the test row's ``probe_lr`` is ``select_lr`` of those counts.
* Per (run, checkpoint): the run facts (epochs, ``stopped_by``, GPU-h, thermal context, mediators,
  hashes) are one set of values; the flag covers all rows or none (RD-A3); so does the
  non-finite note (RD-A8).

``stage_rows`` writes the batch in a fixed order (primary before hfix, then endpoint, val rows
before test rows), so every prefix of a batch, which is what a torn append can leave, still
satisfies these rules. ``commit_staged`` re-validates the staged file (it sat on disk) and makes
**one** ``LockedCsv.append`` under ``results/.lock``; inside that append's exclusive lock it also
reads the file's current rows of the run and checks the batch against them, so a batch that is
fine alone cannot add a second answer beside rows already there. A crash after the append is
harmless: re-running appends 0. ``results/`` must already exist (a wrong ``--root`` fails, naming
the directory; this module never creates it).

Nothing here loads torch or numpy, because the long-lived queue process calls ``commit_staged``
and, for ``rows_state``, ``read_results``/``expected_rows``/``missing_rows``. ``select_lr`` comes
from ``eval.lr_select``, the pure-Python home ``eval.linear_probe`` re-exports (R-T5a).

Reading
-------
``read_results`` returns every row, whatever its ``status`` (B G12: the analysis never filters on
status; flagged cells stay in), after validating each row and the batch rules over the whole file.

Expected rows (B G15, T15; R9)
------------------------------
Per probed checkpoint: **linear** 9 val + 3 test (seeds 0-2); **kNN** knn10/20/200, probe seed -1,
``probe_lr=""``. Per run:

==========================================  ==============================================
run                                         rows
==========================================  ==============================================
Arm P grid seed 0 (``kind=final``)          primary: linear, kNN, retrieval (``mrr`` +
                                            ``top1_acc``), attentive (9 val + 3 test);
                                            hfix: linear, kNN                     = 44
Arm P grid seeds 1-2                        primary: linear, kNN, retrieval       = 17
Arm P anchor seed 0 (``kind=anchor``)       primary: linear, kNN, retrieval; hfix = 32
Arm P anchor seeds 1-2                      primary: linear, kNN, retrieval       = 17
Arm S seeds 0-4 (``kind=final``)            primary: linear, kNN                  = 15
Arm R seeds 0-2 (``kind=rand``)             primary: linear, kNN                  = 15
sweep, P1 and smoke runs                    none
==========================================  ==============================================

So 198 per grid cell, 66 per anchor cell, 4,884 over the 26-cell grid (4,290 with one tabular
dataset dropped), 2,004 of them test rows. A test slot's LR is unknown in advance, so its
``probe_lr`` is ``ANY_LR = "*"``, which ``missing_rows`` matches against exactly one row with a
chosen LR (two such rows are two answers, an error).

**RD-C2** (digest C G-2 (a), plan R15): when seed 0 diverges with no ``hfix.pt``, before or after
its plateau decision e_p, the hfix checkpoint has exactly 6 slots, the linear test rows of probe
seeds 0-2 and the 3 kNN rows, each with ``value=""``, ``probe_lr=""``, ``stopped_by=diverged`` and
``note=hfix_diverged``; no val rows. The primary is unaffected (its frozen best weights are e*'s).
``hfix_diverged(cfg, summary)`` is the predicate the queue passes to ``expected_rows``.

**RD-C6** (ladder item 2, 05 section 5.6): a P seed-0 final whose config states
``eval.attentive: false`` (``RunConfig.attentive``; amendment >= 2 only) fits no attentive probe,
so its 12 attentive slots are not expected: 32 rows (17 without hfix, 23 with a diverged hfix).
Every caller passes the config's bit; on any other run the bit is never false.
"""

from __future__ import annotations

import fcntl
import functools
import hashlib
import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from jepa_mu.analysis.frozen import load_predictions
from jepa_mu.eval.lr_select import select_lr
from jepa_mu.eval.protocol import LAYER, PROBE_LRS, PROBE_SEEDS
from jepa_mu.runner.plan import GRID_ANCHORS, PHASES, REPO_ROOT, RunId, parse_run_id
from jepa_mu.utils.log import atomic_write_bytes, decode_csv_lines, encode_csv_line, rows_as_dicts
from jepa_mu.utils.store import DuplicateKeyError, LockedCsv

if TYPE_CHECKING:
    from jepa_mu.runner.resolve import RunConfig

# 05 §6.2's 32 columns in order (13b `checkpoint` after `layer`), then `probe_lr` (X5, B G11).
COLUMNS: tuple[str, ...] = (
    "row_id",
    "timestamp_utc",
    "phase",
    "run_id",
    "cell_id",
    "domain",
    "dataset",
    "backbone",
    "arm",
    "train_seed",
    "endpoint",
    "probe_seed",
    "layer",
    "checkpoint",
    "metric",
    "value",
    "n_test",
    "epochs_trained",
    "stopped_by",
    "train_gpu_h",
    "peak_vram_gib",
    "throttle_pct",
    "median_sm_clock_mhz",
    "rank_slope_e1",
    "rankme_final",
    "rankme_c_final",
    "realized_unstable_count",
    "config_hash",
    "code_commit",
    "env_fingerprint",
    "status",
    "note",
    "probe_lr",
)
DEDUPE_KEY = ("run_id", "endpoint", "probe_seed", "layer", "checkpoint", "metric", "probe_lr")
ENDPOINTS = ("linear", "knn10", "knn20", "knn200", "attentive", "retrieval")
METRICS = ("top1_acc", "val_top1_acc", "mrr")  # balanced_acc dropped (X5, B C2)
STATUSES = ("ok", "flagged_degenerate", "excluded_prereg")
# X4: hard_ceiling verbatim; "" is Arm R's (it trains nothing, R2).
STOPPED_BY = (
    "plateau",
    "epoch_cap",
    "compute_cap",
    "hard_ceiling",
    "diverged",
    "max_steps",
    "manual",
    "",
)
NOTES = ("", "nonfinite_features", "hfix_diverged", "retrieval_flag")
CHECKPOINTS = ("primary", "hfix")  # 05 §6.2 col 13b
ANY_LR = "*"  # an expected test slot: the chosen LR is unknown until the val rows exist (R9)
RESULTS_CSV = REPO_ROOT / "results/results.csv"
STAGED = "rows.csv"  # runs/{run_id}/rows.csv, written by the CPU stage, read by COMMIT_STAGED

HFIX_FILE = "hfix.pt"  # train_summary.json "hfix_path" when the continuation finished (C G-7)
KNN_ENDPOINTS = ("knn10", "knn20", "knn200")
_PROBED = ("linear", "attentive")  # endpoints fit at 3 LRs x 3 probe seeds
_NO_PROBE_SEED = (*KNN_ENDPOINTS, "retrieval")
_LR_CELLS = tuple(repr(lr) for lr in PROBE_LRS)  # "0.0003", "0.001", "0.003"
_SEED_CELLS = tuple(str(s) for s in PROBE_SEEDS)
MEDIATOR_COLUMNS = ("rank_slope_e1", "rankme_final", "rankme_c_final", "realized_unstable_count")
_GRID_PHASES = PHASES[2:]  # p2-p7
_ROW_SEEDS = {"jepa": (0, 1, 2), "sup": (0, 1, 2, 3, 4), "rand": (0, 1, 2)}  # 05 §5; X2
_CELL_ROLES = ("primary", "alternate")  # predictions roles a grid run may train (plus anchors)
# Kinds whose runs stage rows, and the arms each one trains; every other kind stages none.
_ROW_KINDS = {"final": ("jepa", "sup"), "anchor": ("jepa",), "rand": ("rand",)}
_NO_ROW_KINDS = frozenset({"timing", "smoke", "shape", "s_pilot", "sweep"})
_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z")
_HASH12_RE = re.compile(r"[0-9a-f]{12}")  # sha256-12 (05 cols 27, 29)
_COMMIT_RE = re.compile(r"[0-9a-f]{7,40}")  # a git hash, short or full (05 col 28)
# Typed run-fact columns: (column, may be empty, lower bound, upper bound).
_FLOAT_FACTS = (
    ("train_gpu_h", False, 0.0, math.inf),
    ("peak_vram_gib", True, 0.0, math.inf),
    ("throttle_pct", True, 0.0, 100.0),
    ("rank_slope_e1", True, -math.inf, math.inf),
    ("rankme_final", True, -math.inf, math.inf),
    ("rankme_c_final", True, -math.inf, math.inf),
)
_INT_FACTS = (
    ("epochs_trained", False, 0),
    ("median_sm_clock_mhz", True, 0),
    ("realized_unstable_count", True, 0),
)
# One value per (run, checkpoint): the run facts copied onto every row of that checkpoint.
_FACT_COLS = (
    "epochs_trained",
    "stopped_by",
    *(c for c, *_ in _FLOAT_FACTS),
    *(c for c, *_ in _INT_FACTS[1:]),
    "config_hash",
    "code_commit",
    "env_fingerprint",
)


# --------------------------------------------------------------------------- which runs


@functools.cache
def _cell_domains() -> Mapping[str, str]:
    """``cell_id -> domain`` for every cell a grid run may train (module docstring)."""
    return MappingProxyType(
        {
            r["cell_id"]: r["domain"]
            for r in load_predictions()
            if r["role"] in _CELL_ROLES or r["cell_id"] in GRID_ANCHORS
        }
    )


def _check_row_run(run: RunId) -> None:
    """``ValueError`` unless ``run`` may have rows at all (R-T5c). ``validate_row`` and
    ``expected_rows`` both call it, so the writer and the expected set cannot disagree."""
    if run.suffix is not None:
        raise ValueError(
            f"run_id {run}: a suffix -{run.suffix} run (sweep, smoke, shape) has no rows"
        )
    if run.phase not in _GRID_PHASES:
        raise ValueError(f"run_id {run}: phase {run.phase}; only the grid phases p2-p7 have rows")
    if run.seed not in _ROW_SEEDS[run.arm]:
        raise ValueError(f"run_id {run}: seed {run.seed} is not an arm-{run.arm} seed")
    if run.cell_id not in _cell_domains():
        raise ValueError(
            f"run_id {run}: cell {run.cell_id} is not a primary, alternate or grid-anchor cell "
            "of predictions-v1.csv"
        )
    if run.cell_id in GRID_ANCHORS and run.arm != "jepa":
        raise ValueError(f"run_id {run}: the anchor cells train Arm P only")


# --------------------------------------------------------------------------- one row


def row_id(row: Mapping[str, str]) -> str:
    """sha1-12 of the key's cells joined by ``\\x1f`` (a byte no cell contains)."""
    return hashlib.sha1("\x1f".join(row[k] for k in DEDUPE_KEY).encode("utf-8")).hexdigest()[:12]


def _key(row: Mapping[str, str]) -> tuple[str, ...]:
    return tuple(row[k] for k in DEDUPE_KEY)


def _float_cell(s: str) -> float | None:
    """The float ``s`` spells in ``repr`` form, or None (another spelling, or not finite)."""
    try:
        f = float(s)
    except ValueError:
        return None
    return f if math.isfinite(f) and repr(f) == s else None


def _int_cell(s: str) -> int | None:
    """The int ``s`` spells in ``str`` form (no sign, padding or ``_``), or None."""
    try:
        i = int(s)
    except ValueError:
        return None
    return i if str(i) == s else None


def _is_utc_timestamp(s: str) -> bool:
    if not _TS_RE.fullmatch(s):
        return False
    try:
        datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S")  # a real date and time (no month 13)
    except ValueError:
        return False
    return True


def validate_row(row: Mapping[str, str]) -> None:
    """``ValueError`` unless ``row`` is one well-formed ``results.csv`` row (module docstring).

    Checked: the 33 columns, all ``str``; the run may have rows at all, and the identity columns
    (domain included) agree with it; the enums; ``row_id`` and the timestamp; the slot's shape
    (which endpoint takes which metric, probe seed, LR and checkpoint); the value and its empty
    cases; the run facts' spelling; the status / note pairings.
    """
    if set(row) != set(COLUMNS):
        missing, extra = sorted(set(COLUMNS) - set(row)), sorted(set(row) - set(COLUMNS))
        raise ValueError(f"results row: columns differ (missing {missing}, extra {extra})")
    not_str = [c for c in COLUMNS if not isinstance(row[c], str)]
    if not_str:
        raise ValueError(f"results row: cells must be str (not {not_str})")

    def fail(msg: str) -> ValueError:
        return ValueError(f"results row {row['run_id']}/{row['endpoint']}/{row['metric']}: {msg}")

    try:
        run = parse_run_id(row["run_id"])
    except ValueError as e:
        raise fail(f"run_id: {e}") from None
    try:
        _check_row_run(run)
    except ValueError as e:
        raise fail(str(e)) from None
    for col, want in (
        ("phase", run.phase),
        ("cell_id", run.cell_id),
        ("domain", _cell_domains()[run.cell_id]),
        ("dataset", run.dataset),
        ("backbone", run.backbone),
        ("arm", run.arm),
        ("train_seed", str(run.seed)),
    ):
        if row[col] != want:
            raise fail(f"{col} {row[col]!r} != {want!r} from the run id")
    for col, allowed in (
        ("endpoint", ENDPOINTS),
        ("layer", (LAYER,)),
        ("checkpoint", CHECKPOINTS),
        ("metric", METRICS),
        ("stopped_by", STOPPED_BY),
        ("status", STATUSES),
        ("note", NOTES),
    ):
        if row[col] not in allowed:
            raise fail(f"{col} {row[col]!r} not in {allowed}")
    if row["row_id"] != row_id(row):
        raise fail(f"row_id {row['row_id']!r} != sha1-12 of the key ({row_id(row)})")
    if not _is_utc_timestamp(row["timestamp_utc"]):
        raise fail(f"timestamp_utc {row['timestamp_utc']!r} is not ISO-8601 UTC with Z")
    _check_slot(row, run.arm, run.seed, fail)
    _check_value(row, fail)
    _check_facts(row, run.arm, fail)
    _check_status(row, run.arm, fail)


def _check_slot(row: Mapping[str, str], arm: str, seed: int, fail: Callable) -> None:
    endpoint, metric, ckpt, note = row["endpoint"], row["metric"], row["checkpoint"], row["note"]
    # Which endpoint writes which metric (B G11-G12; A §5).
    metrics = {"retrieval": ("mrr", "top1_acc"), **dict.fromkeys(KNN_ENDPOINTS, ("top1_acc",))}
    if metric not in metrics.get(endpoint, ("top1_acc", "val_top1_acc")):
        raise fail(f"metric {metric!r} is not written by endpoint {endpoint!r}")
    # Probe seed -1 exactly for the endpoints without one (05 col 12).
    if endpoint in _NO_PROBE_SEED:
        if row["probe_seed"] != "-1":
            raise fail(f"probe_seed {row['probe_seed']!r}: kNN and retrieval rows carry -1")
    elif row["probe_seed"] not in _SEED_CELLS:
        raise fail(f"probe_seed {row['probe_seed']!r} not in {_SEED_CELLS}")
    # probe_lr "" exactly for kNN, retrieval and R15's rows; otherwise one LR of the grid.
    no_lr = endpoint in _NO_PROBE_SEED or note == "hfix_diverged"
    if no_lr and row["probe_lr"] != "":
        raise fail(f"probe_lr {row['probe_lr']!r}: kNN, retrieval and hfix_diverged rows have none")
    if not no_lr and row["probe_lr"] not in _LR_CELLS:
        raise fail(f"probe_lr {row['probe_lr']!r} not in {_LR_CELLS}")
    # Which runs and checkpoints each endpoint reads (A §5, B G15).
    if endpoint in ("retrieval", "attentive"):
        if arm != "jepa":
            raise fail(f"arm {arm!r}: only Arm P runs are audited or attentive-probed")
        if ckpt != "primary":
            raise fail(f"checkpoint {ckpt!r}: {endpoint} reads the primary checkpoint only")
    if endpoint == "attentive" and (seed != 0 or row["cell_id"] in GRID_ANCHORS):
        raise fail("attentive rows are the seed-0 Arm P grid primary's only")
    if ckpt == "hfix":
        if arm != "jepa" or seed != 0:
            raise fail(f"checkpoint 'hfix' is Arm P seed 0's only (arm {arm}, seed {seed})")
        if endpoint not in ("linear", *KNN_ENDPOINTS):
            raise fail(f"checkpoint 'hfix' is probed by linear and kNN only, not {endpoint}")


def _check_value(row: Mapping[str, str], fail: Callable) -> None:
    value, note, endpoint = row["value"], row["note"], row["endpoint"]
    if note == "hfix_diverged":  # RD-C2 / R15's six rows
        if not (
            value == ""
            and row["checkpoint"] == "hfix"
            and row["stopped_by"] == "diverged"
            and row["metric"] == "top1_acc"
        ):
            raise fail("hfix_diverged rows are empty hfix top1_acc rows with stopped_by=diverged")
    elif row["checkpoint"] == "hfix" and row["stopped_by"] == "diverged":
        raise fail("a diverged run's hfix rows are R15's, with note=hfix_diverged")
    if value == "":
        if not (
            note == "hfix_diverged" or (note == "nonfinite_features" and endpoint == "retrieval")
        ):
            raise fail(
                "an empty value needs note hfix_diverged, or nonfinite_features on retrieval"
            )
    else:
        v = _float_cell(value)
        if v is None or not 0.0 <= v <= 1.0:
            raise fail(f"value {value!r} is not a repr-spelled fraction in [0, 1]")
    n = _int_cell(row["n_test"])
    if not (n is not None and n >= 1) and not (row["n_test"] == "" and value == ""):
        raise fail(f"n_test {row['n_test']!r} is not a positive int")


def _check_facts(row: Mapping[str, str], arm: str, fail: Callable) -> None:
    for col, nullable, lo, hi in _FLOAT_FACTS:
        if row[col] == "" and nullable:
            continue
        f = _float_cell(row[col])
        if f is None or not lo <= f <= hi:
            raise fail(f"{col} {row[col]!r} is not a repr-spelled float in [{lo}, {hi}]")
    for col, nullable, lo in _INT_FACTS:
        if row[col] == "" and nullable:
            continue
        i = _int_cell(row[col])
        if i is None or i < lo:
            raise fail(f"{col} {row[col]!r} is not an int >= {lo}")
    for col, pattern in (
        ("config_hash", _HASH12_RE),
        ("code_commit", _COMMIT_RE),
        ("env_fingerprint", _HASH12_RE),
    ):
        if not pattern.fullmatch(row[col]):
            raise fail(f"{col} {row[col]!r} does not match {pattern.pattern}")
    # Arm R trains nothing (R2); sup and rand have no mediators (05 cols 23-26, A G-A16).
    if (row["stopped_by"] == "") != (arm == "rand"):
        raise fail(f"stopped_by {row['stopped_by']!r}: empty for Arm R and only for Arm R")
    if arm == "rand" and row["epochs_trained"] != "0":
        raise fail(f"epochs_trained {row['epochs_trained']!r}: Arm R trains 0 epochs")
    if arm != "jepa":
        filled = [c for c in MEDIATOR_COLUMNS if row[c] != ""]
        if filled:
            raise fail(f"{filled[0]} is set, but {arm} runs have no mediators (cols 23-26)")


def _check_status(row: Mapping[str, str], arm: str, fail: Callable) -> None:
    status, note = row["status"], row["note"]
    # RD-A3 (A G-A3): the audit reads Arm P primaries, so a flag sits on an Arm P run's primary
    # rows only (hfix rows stay ok); the flagged row's reason is its note (05 col 30, B G12).
    if status == "flagged_degenerate":
        if arm != "jepa" or row["checkpoint"] != "primary":
            raise fail("flagged_degenerate is on Arm P primary rows only (RD-A3)")
        if note not in ("retrieval_flag", "nonfinite_features"):
            raise fail(
                f"note {note!r}: a flagged row's reason is retrieval_flag or nonfinite_features"
            )
    if note == "retrieval_flag" and status != "flagged_degenerate":
        raise fail("note retrieval_flag is the reason of a flagged_degenerate row only")
    # RD-A8 (A G-A8): a non-finite checkpoint's retrieval files NaN (empty) and is flagged.
    nonfinite_retrieval = note == "nonfinite_features" and row["endpoint"] == "retrieval"
    if nonfinite_retrieval and (row["value"] != "" or status != "flagged_degenerate"):
        raise fail("a nonfinite_features retrieval row is empty and flagged_degenerate (RD-A8)")


# --------------------------------------------------------------------------- several rows


def _check_rows(rows: Sequence[Mapping[str, str]], where: object) -> None:
    """The rules over several (already valid) rows: a batch, a run's rows, or the whole file."""
    keys = Counter(_key(r) for r in rows)
    twice = sorted(k for k, n in keys.items() if n > 1)
    if twice:
        raise ValueError(f"{where}: key {twice[0]} appears twice")
    answers = Counter(k[:-1] for k in keys if k[5] == "top1_acc")
    twice = sorted(k for k, n in answers.items() if n > 1)
    if twice:
        raise ValueError(f"{where}: two top1_acc answers (two probe_lr) for {twice[0]}")
    groups: dict[tuple[str, str], list[Mapping[str, str]]] = defaultdict(list)
    for r in rows:
        groups[(r["run_id"], r["checkpoint"])].append(r)
    for (run, ckpt), grp in sorted(groups.items()):
        if len({tuple(r[c] for c in _FACT_COLS) for r in grp}) > 1:
            raise ValueError(f"{where}: {run} {ckpt}: run facts differ between rows {_FACT_COLS}")
        if len({r["status"] == "flagged_degenerate" for r in grp}) > 1:  # RD-A3
            raise ValueError(f"{where}: {run} {ckpt}: flagged_degenerate on some rows only")
        if len({r["note"] == "nonfinite_features" for r in grp}) > 1:  # RD-A8
            raise ValueError(f"{where}: {run} {ckpt}: nonfinite_features on some rows only")
    _check_chosen_lr(rows, where)


def _val_count(row: Mapping[str, str]) -> int:
    """The correct count behind a ``val_top1_acc`` row: ``value x n_val``, exactly."""
    n, v = int(row["n_test"]), float(row["value"])
    c = round(v * n)
    if c / n != v:
        raise ValueError(f"val row {row['row_id']}: value {row['value']} is not a count / {n}")
    return c


def _check_chosen_lr(rows: Sequence[Mapping[str, str]], where: object) -> None:
    """Each test row's ``probe_lr`` is ``select_lr`` of its 9 val rows, present in ``rows``
    (B G11). R15's ``hfix_diverged`` rows are exempt: they have no val rows and no LR."""
    val: dict[tuple[str, ...], dict[tuple[str, str], Mapping[str, str]]] = defaultdict(dict)
    test: dict[tuple[str, ...], list[Mapping[str, str]]] = defaultdict(list)
    for row in rows:
        if row["endpoint"] not in _PROBED:
            continue
        group = (row["run_id"], row["endpoint"], row["layer"], row["checkpoint"])
        if row["metric"] == "val_top1_acc":
            val[group][(row["probe_lr"], row["probe_seed"])] = row
        elif row["note"] != "hfix_diverged":
            test[group].append(row)
    full = {(lr, s) for lr in _LR_CELLS for s in _SEED_CELLS}
    for group, tests in sorted(test.items()):
        fits = val.get(group, {})
        if set(fits) != full:
            raise ValueError(f"{where}: {group} has test rows without its 9 val rows")
        n_val = {fits[slot]["n_test"] for slot in full}
        if len(n_val) != 1:
            raise ValueError(f"{where}: {group} val rows disagree on n_val {sorted(n_val)}")
        counts = {float(lr): [_val_count(fits[(lr, s)]) for s in _SEED_CELLS] for lr in _LR_CELLS}
        chosen = repr(select_lr(counts))
        for row in tests:
            if row["probe_lr"] != chosen:
                raise ValueError(
                    f"{where}: {group} probe seed {row['probe_seed']} was read at "
                    f"probe_lr {row['probe_lr']}, but select_lr of its val rows is {chosen}"
                )


def _order(row: Mapping[str, str]) -> tuple[int, ...]:
    """Primary before hfix, then endpoint, val rows before test rows, then LR and probe seed:
    every prefix of a batch in this order satisfies ``_check_rows``."""
    lr = row["probe_lr"]
    return (
        CHECKPOINTS.index(row["checkpoint"]),
        ENDPOINTS.index(row["endpoint"]),
        METRICS.index(row["metric"]) if row["metric"] != "val_top1_acc" else -1,
        _LR_CELLS.index(lr) if lr in _LR_CELLS else -1,
        int(row["probe_seed"]),
    )


# --------------------------------------------------------------------------- staging


def _check_batch(run_dir: Path, rows: Sequence[Mapping[str, str]]) -> None:
    """Every row valid and of the run ``run_dir`` names, then the batch rules on the batch."""
    if not rows:
        raise ValueError(f"{run_dir}: no rows in the batch")
    for row in rows:
        validate_row(row)
        if row["run_id"] != run_dir.name:
            raise ValueError(f"{run_dir}: a row of run_id {row['run_id']!r} in this run's batch")
    _check_rows(rows, run_dir)


class _ResultsTable(LockedCsv):
    """``results.csv`` under ``results/.lock`` (06:450), ``timestamp_utc`` volatile.

    ``append`` runs ``precheck(current rows)`` *inside* its exclusive lock: ``LockedCsv.append``
    takes the lock through ``_locked(LOCK_EX)`` and then reads and appends while holding it, so the
    rows the precheck sees are exactly the rows the batch is appended to (R-T5b).
    """

    def __init__(
        self, path: Path, precheck: Callable[[list[dict[str, str]]], None] | None = None
    ) -> None:
        path = Path(path)
        if not path.parent.is_dir():
            raise FileNotFoundError(
                f"{path.parent}: no such results directory (a --root must already hold results/)"
            )
        super().__init__(path, COLUMNS, DEDUPE_KEY, lock=path.with_name(".lock"))
        self._precheck = precheck

    def _locked(self, op: int) -> int:
        fd = super()._locked(op)
        if op == fcntl.LOCK_EX and self._precheck is not None:
            try:
                table = decode_csv_lines(self.path.read_bytes()) if self.path.exists() else []
                if table and tuple(table[0]) != COLUMNS:
                    raise ValueError(f"{self.path}: header != results.csv COLUMNS")
                self._precheck(rows_as_dicts(table, self.path))
            except BaseException:
                os.close(fd)
                raise
        return fd


def _check_against(
    existing: Sequence[Mapping[str, str]], batch: Sequence[Mapping[str, str]], where: object
) -> None:
    """The batch against the run's rows already in the file: a key there with other values is a
    ``DuplicateKeyError`` (as ``LockedCsv`` would raise); the rows it adds must keep the batch
    rules over the run's rows."""
    run_id = batch[0]["run_id"]
    mine = [r for r in existing if r["run_id"] == run_id]
    have = {_key(r): r for r in mine}
    fresh = []
    for row in batch:
        old = have.get(_key(row))
        if old is None:
            fresh.append(row)
        elif any(old[c] != row[c] for c in COLUMNS if c not in _ResultsTable.volatile):
            raise DuplicateKeyError(f"{where}: key {_key(row)} exists with different values")
    if fresh:
        _check_rows([*mine, *fresh], where)


def stage_rows(run_dir: Path, rows: Sequence[Mapping[str, str]]) -> Path:
    """Validate ``rows`` as one batch and write ``run_dir/rows.csv`` atomically, in the fixed
    order; return its path. A second call replaces the staged file: what is committed is the
    latest evaluation, and ``commit_staged`` refuses it if it disagrees with ``results.csv``."""
    run_dir = Path(run_dir)
    _check_batch(run_dir, rows)
    data = encode_csv_line(COLUMNS) + b"".join(
        encode_csv_line([row[c] for c in COLUMNS]) for row in sorted(rows, key=_order)
    )
    path = run_dir / STAGED
    atomic_write_bytes(path, data)
    return path


def commit_staged(run_dir: Path, results_csv: Path = RESULTS_CSV) -> int:
    """Append ``run_dir/rows.csv`` to ``results_csv`` in ONE ``LockedCsv.append`` batch, after the
    batch rules on the batch and, inside the lock, against the run's rows already there; return
    how many rows were new. Identical rows (any timestamp) are skipped; a changed value under an
    existing key raises ``DuplicateKeyError`` and nothing is written."""
    run_dir = Path(run_dir)
    path = run_dir / STAGED
    table = decode_csv_lines(path.read_bytes())
    if not table or tuple(table[0]) != COLUMNS:
        found = tuple(table[0]) if table else None
        raise ValueError(f"{path}: header {found} != results.csv COLUMNS")
    rows = rows_as_dicts(table, path)
    _check_batch(run_dir, rows)  # validate first: _order assumes known checkpoints
    rows = sorted(rows, key=_order)
    results = _ResultsTable(
        results_csv, precheck=lambda existing: _check_against(existing, rows, results_csv)
    )
    return results.append(rows)


# --------------------------------------------------------------------------- reading


def read_results(results_csv: Path = RESULTS_CSV) -> list[dict[str, str]]:
    """Every row of ``results_csv``, whatever its status, each validated and the batch rules
    checked over the whole file; ``[]`` if the file does not exist yet (its directory must)."""
    rows = _ResultsTable(results_csv).read()
    for row in rows:
        if tuple(row) != COLUMNS:
            raise ValueError(f"{results_csv}: header != COLUMNS")
        validate_row(row)
    _check_rows(rows, results_csv)
    return rows


# --------------------------------------------------------------------------- expected rows


def _probe_slots(run_id: str, endpoint: str, checkpoint: str) -> list[tuple[str, ...]]:
    """9 val slots (3 LRs x 3 probe seeds) + 3 test slots at ``ANY_LR``."""
    val = [
        (run_id, endpoint, s, LAYER, checkpoint, "val_top1_acc", lr)
        for lr in _LR_CELLS
        for s in _SEED_CELLS
    ]
    return val + [(run_id, endpoint, s, LAYER, checkpoint, "top1_acc", ANY_LR) for s in _SEED_CELLS]


def _knn_slots(run_id: str, checkpoint: str) -> list[tuple[str, ...]]:
    return [(run_id, k, "-1", LAYER, checkpoint, "top1_acc", "") for k in KNN_ENDPOINTS]


def expected_rows(
    run_id: str, *, kind: str, hfix: bool, hfix_diverged: bool = False, attentive: bool = True
) -> frozenset[tuple[str, ...]]:
    """The dedupe keys ``run_id`` must have in ``results.csv`` (module docstring's table).

    ``kind`` is the config's ``run.kind``, ``hfix`` its ``horizon.hfix``, ``hfix_diverged``
    ``hfix_diverged(cfg, summary)`` and ``attentive`` its ``RunConfig.attentive`` (RD-C6). A
    combination the grid never builds raises ``ValueError``: a run that may have no rows (the
    predicate ``validate_row`` uses), a P seed-0 final or anchor without ``hfix`` (or any other
    run with it), ``attentive`` false on any run but a P seed-0 final, an arm the kind does not
    train, an anchor-cell final, a non-anchor anchor.
    """
    run = parse_run_id(run_id)
    if hfix_diverged and not hfix:
        raise ValueError(f"{run_id}: hfix_diverged without the hfix checkpoint")
    if kind in _NO_ROW_KINDS:
        if hfix:
            raise ValueError(f"{run_id}: a {kind} run has no hfix checkpoint")
        return frozenset()  # sweep, P1 and smoke runs emit no rows (D24)
    if kind not in _ROW_KINDS:
        raise ValueError(f"{run_id}: unknown kind {kind!r}")
    _check_row_run(run)
    if run.arm not in _ROW_KINDS[kind]:
        raise ValueError(f"{run_id}: a {kind} run is arm {_ROW_KINDS[kind]}, not {run.arm!r}")
    if (kind == "anchor") != (run.cell_id in GRID_ANCHORS):
        raise ValueError(f"{run_id}: the anchor cells {GRID_ANCHORS} are exactly the anchor runs")
    p_seed0 = run.arm == "jepa" and run.seed == 0
    if hfix and not p_seed0:
        raise ValueError(f"{run_id}: hfix={hfix}, but hfix is Arm P seed 0's only")
    # Arm P seed 0 without hfix is ladder item 3 (C G-15, R-T2a): read_run_config admits it only
    # at amendment >= 2, so ``hfix`` here comes from a config that has already passed that rule.
    # RD-C6: so is a false ``attentive`` (ladder item 2), on the one run that has the probe.
    if not attentive and not (p_seed0 and kind == "final"):
        raise ValueError(f"{run_id}: attentive=False, but only a P seed-0 final has the probe")

    keys = _probe_slots(run_id, "linear", "primary") + _knn_slots(run_id, "primary")
    if run.arm == "jepa":
        keys += [(run_id, "retrieval", "-1", LAYER, "primary", m, "") for m in ("mrr", "top1_acc")]
    if p_seed0 and kind == "final" and attentive:
        keys += _probe_slots(run_id, "attentive", "primary")
    if hfix and hfix_diverged:
        # RD-C2 (C G-2 (a)), R15: no hfix.pt, so 6 empty rows and no val rows.
        keys += [(run_id, "linear", s, LAYER, "hfix", "top1_acc", "") for s in _SEED_CELLS]
        keys += _knn_slots(run_id, "hfix")
    elif hfix:
        keys += _probe_slots(run_id, "linear", "hfix") + _knn_slots(run_id, "hfix")
    return frozenset(keys)


def missing_rows(
    results: Sequence[Mapping[str, str]], expected: frozenset[tuple[str, ...]]
) -> frozenset[tuple[str, ...]]:
    """The keys of ``expected`` that no row of ``results`` fills. A slot whose ``probe_lr`` is
    ``ANY_LR`` is filled by exactly one row with a chosen LR; two such rows raise ``ValueError``
    (two answers for one probe seed)."""
    present = {_key(row) for row in results}
    chosen = Counter(_key(row)[:-1] for row in results if row["probe_lr"] != "")
    missing = set()
    for k in expected:
        if k[-1] != ANY_LR:
            if k not in present:
                missing.add(k)
            continue
        n = chosen[k[:-1]]
        if n > 1:
            raise ValueError(f"{k[:-1]}: {n} test rows with a probe_lr fill one slot")
        if n == 0:
            missing.add(k)
    return frozenset(missing)


def hfix_diverged(cfg: RunConfig, summary: Mapping) -> bool:
    """True when ``cfg`` has the seed-0 hfix continuation and ``train_summary.json`` records no
    ``hfix.pt`` (``hfix_path`` None): seed 0 diverged before or after e_p (I2, RD-C2).

    A config without ``horizon.hfix`` is never diverged-hfix and its summary is not read; an hfix
    summary without ``hfix_path`` is a ``KeyError``, and any path but ``hfix.pt`` a ``ValueError``.
    """
    if not cfg.horizon.hfix:
        return False
    path = summary["hfix_path"]
    if path is not None and path != HFIX_FILE:
        raise ValueError(f"train_summary hfix_path {path!r} is neither None nor {HFIX_FILE!r}")
    return path is None
