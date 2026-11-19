"""``results/results.csv``: the study's one table of measurements, and its only writer.

Spec: 05 §6 (the table, its 32 columns, "a second write of an existing key is an error"), 06:450
(only this module appends, under ``results/.lock``); digest B G11-G15, C1, C2, R27 and T15; digest
A §5 (rows per checkpoint); digest C G-2 / G-7; controller rulings X4 and X5; plan rulings R9
(the ``expected_rows`` signature, ``ANY_LR``) and R15 (a diverged seed 0's rows).

**The file is append-only for the life of the study**, so its schema cannot change after the first
row is written: any later change is a migration of a file whose whole point is that nobody edits
it. Everything below is therefore fixed before P2, and every rule is checked on the way in
(``validate_row``) and again on the way out (``read_results``).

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
second answer. But the same batch carries the 9 val rows, whose keys do not depend on the choice,
and whose values must have changed for the choice to change: they collide, ``DuplicateKeyError``
is raised before any byte is written, and the batch is all-or-nothing, so nothing gets in.

``row_id`` is the sha1-12 of the key's cells joined by ``\\x1f``. ``balanced_acc`` is not a metric
(B C2): no endpoint produces it, and H2's BA is a derived domain statistic. ``hard_ceiling`` is
stored verbatim (X4), never relabelled ``epoch_cap``. ``stopped_by=""`` is Arm R's, and only its
(R2: a rand run trains 0 epochs).

Staging and committing
----------------------
The CPU eval stage calls ``stage_rows(run_dir, rows)``: it validates the whole batch and writes
``runs/{id}/rows.csv`` atomically (a re-stage replaces it). The queue's ``COMMIT_STAGED`` calls
``commit_staged(run_dir)``: it re-validates the staged file (it sat on disk) and appends it to
``results.csv`` in **one** ``LockedCsv.append``, under ``results/.lock`` (06:450). A crash after
the append is harmless: re-running appends 0.

``commit_staged`` runs inside the long-lived queue process, which must never load torch (or
numpy): this module imports only stdlib, ``utils``, ``runner.plan`` and ``eval.protocol``. The one
torch-backed dependency, ``eval.linear_probe.select_lr``, is imported inside ``read_results``.

Reading
-------
``read_results`` returns every row, whatever its ``status`` (B G12: the analysis never filters on
status; flagged cells stay in). It re-validates each row and adds the checks a single row cannot
make (B G11):

* the key is unique, and so is the key minus ``probe_lr`` among ``top1_acc`` rows: one answer per
  (run, endpoint, probe seed, layer, checkpoint);
* each test row's ``probe_lr`` is ``select_lr`` of its 9 val rows, the counts being recovered as
  ``value x n_val`` (a value that is not a count over ``n_val`` is refused). R15's
  ``hfix_diverged`` rows are exempt: they have no val rows and ``probe_lr=""``.

Values are floats written with ``repr`` and parsed with ``float()``: bit-exact both ways. (pandas'
default parser is not; use ``float_precision="round_trip"`` there.) ``validate_row`` refuses any
other spelling, so a re-evaluation cannot collide on ``"0.5"`` vs ``"0.50"``.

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
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from jepa_mu.eval.protocol import LAYER, PROBE_LRS, PROBE_SEEDS
from jepa_mu.runner.plan import GRID_ANCHORS, PHASES, REPO_ROOT, parse_run_id
from jepa_mu.utils.log import atomic_write_bytes, decode_csv_lines, encode_csv_line, rows_as_dicts
from jepa_mu.utils.store import LockedCsv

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
DOMAINS = ("ts", "audio", "tab", "anchor")
ANY_LR = "*"  # an expected test slot: the chosen LR is unknown until the val rows exist (R9)
RESULTS_CSV = REPO_ROOT / "results/results.csv"
STAGED = "rows.csv"  # runs/{run_id}/rows.csv, written by the CPU stage, read by COMMIT_STAGED

HFIX_FILE = "hfix.pt"  # train_summary.json "hfix_path" when the continuation finished (C G-7)
_KNN = ("knn10", "knn20", "knn200")
_PROBED = ("linear", "attentive")  # endpoints fit at 3 LRs x 3 probe seeds
_NO_PROBE_SEED = (*_KNN, "retrieval")
_LR_CELLS = tuple(repr(lr) for lr in PROBE_LRS)  # "0.0003", "0.001", "0.003"
_SEED_CELLS = tuple(str(s) for s in PROBE_SEEDS)
_MEDIATOR_COLS = ("rank_slope_e1", "rankme_final", "rankme_c_final", "realized_unstable_count")
_GRID_PHASES = PHASES[2:]  # p2-p7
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


def validate_row(row: Mapping[str, str]) -> None:
    """``ValueError`` unless ``row`` is one well-formed ``results.csv`` row (module docstring).

    Checked: the 33 columns, all ``str``; the run id parses and the identity columns agree with
    it; the enums; ``row_id``; the slot's shape (which endpoint takes which metric, probe seed,
    LR and checkpoint); the value and its empty cases; the run facts' spelling.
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
    for col, want in (
        ("phase", run.phase),
        ("cell_id", run.cell_id),
        ("dataset", run.dataset),
        ("backbone", run.backbone),
        ("arm", run.arm),
        ("train_seed", str(run.seed)),
    ):
        if row[col] != want:
            raise fail(f"{col} {row[col]!r} != {want!r} from the run id")
    for col, allowed in (
        ("phase", PHASES[1:]),
        ("domain", DOMAINS),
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
    if not _TS_RE.fullmatch(row["timestamp_utc"]):
        raise fail(f"timestamp_utc {row['timestamp_utc']!r} is not ISO-8601 UTC with Z")
    _check_slot(row, run.arm, run.seed, fail)
    _check_value(row, fail)
    _check_facts(row, run.arm, fail)


def _check_slot(row: Mapping[str, str], arm: str, seed: int, fail: Callable) -> None:
    endpoint, metric, ckpt, note = row["endpoint"], row["metric"], row["checkpoint"], row["note"]
    # Which endpoint writes which metric (B G11-G12; A §5).
    metrics = {"retrieval": ("mrr", "top1_acc"), **dict.fromkeys(_KNN, ("top1_acc",))}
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
        if endpoint not in ("linear", *_KNN):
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
        filled = [c for c in _MEDIATOR_COLS if row[c] != ""]
        if filled:
            raise fail(f"{filled[0]} is set, but {arm} runs have no mediators (cols 23-26)")


# --------------------------------------------------------------------------- staging


def _check_batch(run_dir: Path, rows: Sequence[Mapping[str, str]]) -> None:
    """Every row valid and of the run ``run_dir`` names, and no key twice."""
    if not rows:
        raise ValueError(f"{run_dir}: no rows in the batch")
    seen: set[tuple[str, ...]] = set()
    for row in rows:
        validate_row(row)
        if row["run_id"] != run_dir.name:
            raise ValueError(f"{run_dir}: a row of run_id {row['run_id']!r} in this run's batch")
        k = _key(row)
        if k in seen:
            raise ValueError(f"{run_dir}: key {k} appears twice in one batch")
        seen.add(k)


def _table(results_csv: Path) -> LockedCsv:
    """``results.csv`` under ``results/.lock`` (06:450); ``timestamp_utc`` is volatile."""
    results_csv = Path(results_csv)
    return LockedCsv(results_csv, COLUMNS, DEDUPE_KEY, lock=results_csv.with_name(".lock"))


def stage_rows(run_dir: Path, rows: Sequence[Mapping[str, str]]) -> Path:
    """Validate ``rows`` as one batch and write ``run_dir/rows.csv`` atomically; return its path.

    A second call replaces the staged file: what is committed is the latest evaluation, and
    ``commit_staged`` then refuses it if it disagrees with rows already in ``results.csv``.
    """
    run_dir = Path(run_dir)
    _check_batch(run_dir, rows)
    data = encode_csv_line(COLUMNS) + b"".join(
        encode_csv_line([row[c] for c in COLUMNS]) for row in rows
    )
    path = run_dir / STAGED
    atomic_write_bytes(path, data)
    return path


def commit_staged(run_dir: Path, results_csv: Path = RESULTS_CSV) -> int:
    """Append ``run_dir/rows.csv`` to ``results_csv`` in ONE ``LockedCsv.append`` batch; return
    how many rows were new. Identical rows (any timestamp) are skipped; a changed value under an
    existing key raises ``DuplicateKeyError`` and nothing is written. Imports no torch."""
    run_dir = Path(run_dir)
    path = run_dir / STAGED
    table = decode_csv_lines(path.read_bytes())
    if not table or tuple(table[0]) != COLUMNS:
        found = tuple(table[0]) if table else None
        raise ValueError(f"{path}: header {found} != results.csv COLUMNS")
    rows = rows_as_dicts(table, path)
    _check_batch(run_dir, rows)
    return _table(results_csv).append(rows)


# --------------------------------------------------------------------------- reading


def read_results(results_csv: Path = RESULTS_CSV) -> list[dict[str, str]]:
    """Every row of ``results_csv``, whatever its status, after the read-time checks (module
    docstring); ``[]`` if the file does not exist yet."""
    rows = _table(results_csv).read()
    seen: set[tuple[str, ...]] = set()
    for row in rows:
        if tuple(row) != COLUMNS:
            raise ValueError(f"{results_csv}: header != COLUMNS")
        validate_row(row)
        k = _key(row)
        if k in seen:
            raise ValueError(f"{results_csv}: key {k} appears twice")
        seen.add(k)
    answers = Counter(k[:-1] for k in seen if k[5] == "top1_acc")
    twice = sorted(k for k, n in answers.items() if n > 1)
    if twice:
        raise ValueError(f"{results_csv}: two top1_acc answers (two probe_lr) for {twice[0]}")
    if rows:
        # Imported here only: eval.linear_probe loads torch, and the queue process, which calls
        # commit_staged, must not.
        from jepa_mu.eval.linear_probe import select_lr

        _check_chosen_lr(rows, select_lr, results_csv)
    return rows


def _val_count(row: Mapping[str, str]) -> int:
    """The correct count behind a ``val_top1_acc`` row: ``value x n_val``, exactly."""
    n, v = int(row["n_test"]), float(row["value"])
    c = round(v * n)
    if c / n != v:
        raise ValueError(f"val row {row['row_id']}: value {row['value']} is not a count / {n}")
    return c


def _check_chosen_lr(
    rows: Sequence[Mapping[str, str]], select_lr: Callable, results_csv: Path
) -> None:
    """Each test row's ``probe_lr`` is ``select_lr`` of its 9 val rows (B G11). R15's
    ``hfix_diverged`` rows are exempt: they have no val rows and no LR."""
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
            raise ValueError(f"{results_csv}: {group} has test rows without its 9 val rows")
        n_val = {fits[slot]["n_test"] for slot in full}
        if len(n_val) != 1:
            raise ValueError(f"{results_csv}: {group} val rows disagree on n_val {sorted(n_val)}")
        counts = {float(lr): [_val_count(fits[(lr, s)]) for s in _SEED_CELLS] for lr in _LR_CELLS}
        chosen = repr(select_lr(counts))
        for row in tests:
            if row["probe_lr"] != chosen:
                raise ValueError(
                    f"{results_csv}: {group} probe seed {row['probe_seed']} was read at "
                    f"probe_lr {row['probe_lr']}, but select_lr of its val rows is {chosen}"
                )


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
    return [(run_id, k, "-1", LAYER, checkpoint, "top1_acc", "") for k in _KNN]


def expected_rows(
    run_id: str, *, kind: str, hfix: bool, hfix_diverged: bool = False
) -> frozenset[tuple[str, ...]]:
    """The dedupe keys ``run_id`` must have in ``results.csv`` (module docstring's table).

    ``kind`` is the config's ``run.kind``, ``hfix`` its ``horizon.hfix`` and ``hfix_diverged``
    ``hfix_diverged(cfg, summary)``. A combination the grid never builds raises ``ValueError``:
    a P seed-0 final or anchor without ``hfix`` (or any other run with it), an arm the kind does
    not train, an anchor-cell final, a non-anchor anchor.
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
    if run.arm not in _ROW_KINDS[kind]:
        raise ValueError(f"{run_id}: a {kind} run is arm {_ROW_KINDS[kind]}, not {run.arm!r}")
    if run.suffix is not None or run.phase not in _GRID_PHASES:
        raise ValueError(f"{run_id}: a {kind} run is an unsuffixed p2-p7 run")
    if (kind == "anchor") != (run.cell_id in GRID_ANCHORS):
        raise ValueError(f"{run_id}: the anchor cells {GRID_ANCHORS} are exactly the anchor runs")
    p_seed0 = run.arm == "jepa" and run.seed == 0
    if hfix != p_seed0:
        raise ValueError(f"{run_id}: hfix={hfix}, but hfix is exactly Arm P seed 0's")

    keys = _probe_slots(run_id, "linear", "primary") + _knn_slots(run_id, "primary")
    if run.arm == "jepa":
        keys += [(run_id, "retrieval", "-1", LAYER, "primary", m, "") for m in ("mrr", "top1_acc")]
    if p_seed0 and kind == "final":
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
