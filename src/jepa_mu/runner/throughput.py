"""The throughput reference and the queue's 75% run-mean verdict (plan Task 19).

Spec: 06:559-561 (the 60% alert), 05:1155-1159 (the 75% stop); digest C G-13, C-5, §6 item 12;
controller ruling X8; plan rulings R12, R21.

Two throughput rules, both kept (C-5)
-------------------------------------
* **The 60% alert** (06:559-561) is the trainer's. ``train.loop.ThroughputGuard`` logs a
  ``throughput_alert`` event once the epochs have run below 0.6 x ref for more than 30 min. It is
  an alert only: it never stops the run, and its state is process-local.
* **The 75% stop** (05:1157-1158: "A run whose mean throughput is < 75% of the pilot rate stops
  the queue at the next run boundary") is the queue's. After a grid run exits 0,
  :func:`throughput_verdict` compares the run's mean training throughput with the reference, and
  below 0.75 x ref the queue halts before its next launch, with cause ``throughput``. "The
  investigation may fix the environment (thermal, background load), never the protocol."

Neither rule applies to P1, which measures the reference, or to a CPU run, which says nothing
about the GPU (C G-13). :func:`ref_for` returns None for both, and None means no alert and no
verdict. Arm R (``kind: rand``, plan R2) trains nothing, so it has no reference either.

The reference (C G-13, R12)
---------------------------
``results/throughput_ref.csv`` is a G3 artifact: ``analysis.g3_cost.ref_table`` computes it from
P1's runs, and ``analysis.g3.write_g3`` writes it. For each (slot, backbone, arm, micro_batch),
``img_per_s`` is the median of the rate the loop logs over epochs >= 6 of the timing run (R13), or
the single row of a shape run. That rate is training only (images / ``t_train_s``), so it is
comparable across horizons. ``epoch_s`` would mix in validation, snapshot and checkpoint time,
which vary with the horizon. The SC variants sc35b and sc35c read sc35's row (RD-D2: they are
projected from sc35's measurements). The comparison is with the **raw** pilot rate, as 05 states
it. If the thermal factor D is below 0.85 at G3, the user rules whether to use ref x D (X8);
nothing here applies D.

The run path (queue, run, budget, throughput) imports only ``analysis.results_io``; ``runner.grid``
also reads the G3 record and frozen readings (``tests/test_phase3_guards.py``). So
:data:`REF_COLUMNS` and :data:`SC_VARIANTS` restate Task 18's values as a data contract, and a test
pins them equal to ``analysis.g3_cost``'s.

Refusals (R-T19a, R-T19b)
-------------------------
Every bad input this module reads is a ``resolve.ConfigError``, never a plain ``ValueError``. The
run child maps ``ConfigError`` to exit 2, a refusal, and the queue halts once on it. A plain
``ValueError`` would be exit 1, a crash: the queue retries a crash with backoff until ``failed``,
and does not halt on ``failed``. So one broken G3 table would fail every grid row in turn, each
attempt charged to ``reserve/lost``. Bad *arguments* (a non-positive ``ref`` or ``spe``) are
caller bugs and stay ``ValueError``.

* **The table must answer exactly.** A trained grid run with no row of its own, its key on two
  rows, another header, a ragged or undecodable line, or a rate that is not positive is refused.
  A broken G3 artifact never silently turns the guard off.
* **On CUDA the table must exist** (R-T19b, over the brief's "None ... or no table"). Grid configs
  exist only once G3 has written the table, so a trained grid kind on CUDA with no table means a
  G3 artifact is missing. Failing open would silently drop both the 60% alert and the 75% stop for
  the whole grid, and those are the budget's protection. Off CUDA (the CPU rehearsal) and for P1
  kinds or Arm R, the table is never read and ``ref_for`` is None.

The run mean
------------
``run mean = epochs x spe x 256 / sum(t_train_s)`` over the run's ``train_log.csv``: training time
only, like the reference.

The log holds each epoch exactly once. A resume rewinds it to its checkpoint before appending
(``train.loop``), so an epoch replayed after a crash replaces the lost attempt's row instead of
adding a second one. :func:`run_mean_img_per_s` checks this rather than trusting it. The rows must
be epochs 1..n in order, with ``step = epoch x spe`` (which is also how a wrong ``spe`` shows), and
each must have a positive ``t_train_s``. Anything else is refused, so the verdict can never
double-count.

Grid runs have no ``max_steps``, so every logged epoch is a full one. An epoch cut short by a
divergence has no row, so it counts in neither sum. A run that diverged inside epoch 1 logged
nothing: its mean is NaN, and NaN never halts, because no measurement is no evidence of a slow GPU.
Only that divergence explains an empty log, so an empty log needs the run's
``train_summary.json`` to say ``stopped_by: diverged``. Any other stop, or no readable summary, is
refused.

No torch and no numpy: the queue imports this module.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from jepa_mu.runner.resolve import GRID_KINDS, REPO_ROOT, ConfigError, repo_path
from jepa_mu.utils.log import decode_csv_lines, rows_as_dicts

if TYPE_CHECKING:
    from jepa_mu.runner.resolve import RunConfig

THROUGHPUT_REF_REL = Path("results/throughput_ref.csv")  # under a --root (R21)
THROUGHPUT_REF_CSV = REPO_ROOT / THROUGHPUT_REF_REL
# Task 18's layout of the table (analysis.g3_cost.REF_COLUMNS), restated as a data contract.
REF_COLUMNS = ("slot", "backbone", "arm", "micro_batch", "img_per_s", "n_epochs", "source")
# RD-D2: the SpeechCommands subsample variants read sc35's row (analysis.g3_cost.SC_VARIANTS).
SC_VARIANTS = MappingProxyType({"sc35b": "sc35", "sc35c": "sc35"})
# The grid kinds that train, which are the ones guarded. Arm R trains nothing (plan R2).
GUARDED_KINDS = tuple(k for k in GRID_KINDS if k != "rand")
HALT_FRACTION = 0.75  # 05:1157: a run mean below 75% of the pilot rate halts the queue
BATCH = 256  # the pinned optimizer batch (train.data.BATCH; that module imports torch)
TRAIN_LOG = "train_log.csv"  # train.loop.TRAIN_LOG
SUMMARY_FILE = "train_summary.json"  # runner.run.SUMMARY_FILE (run.py is not imported here)
_LOG_NEEDS = ("epoch", "step", "t_train_s")


def _positive(cell: str, where: str) -> float:
    try:
        x = float(cell)
    except ValueError:
        raise ConfigError(f"{where}: {cell!r} is not a number") from None
    if not (math.isfinite(x) and x > 0):
        raise ConfigError(f"{where}: {cell!r} is not a positive finite number")
    return x


def _int(cell: str, where: str) -> int:
    try:
        return int(cell)
    except ValueError:
        raise ConfigError(f"{where}: {cell!r} is not an integer") from None


def _read_csv(path: Path) -> tuple[tuple[str, ...] | None, list[dict[str, str]]]:
    """``(header, rows)`` of a CSV file (its complete lines). An unreadable line is refused."""
    data = path.read_bytes()
    try:
        table = decode_csv_lines(data)
        return (tuple(table[0]) if table else None), rows_as_dicts(table, path)
    except UnicodeDecodeError as e:  # before ValueError, its base class
        raise ConfigError(f"{path}: not UTF-8 ({e.reason} at byte {e.start})") from None
    except ValueError as e:  # rows_as_dicts: a row's cells != the header's (it names the path)
        raise ConfigError(str(e)) from None
    except csv.Error as e:  # e.g. a NUL byte
        raise ConfigError(f"{path}: {e}") from None


def _read_table(path: Path) -> list[dict[str, str]]:
    header, rows = _read_csv(path)
    if header != REF_COLUMNS:
        raise ConfigError(f"{path}: header {header} != {REF_COLUMNS} (analysis.g3_cost)")
    return rows


def _stopped_by(path: Path) -> object:
    """``stopped_by`` of a ``train_summary.json``; a missing or malformed summary is refused."""
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
        return summary["stopped_by"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ConfigError(f"{path}: no readable stopped_by ({type(e).__name__}: {e})") from None


def ref_for(cfg: RunConfig, *, device_type: str, table: Path = THROUGHPUT_REF_CSV) -> float | None:
    """The reference img/s for ``cfg``'s cell shape: ``img_per_s`` of the (slot, backbone, arm,
    micro_batch) row of ``table``, where the slot is the run's dataset, or sc35 for an SC variant.

    Returns None (no guard, no verdict) for every P1 kind and for Arm R, and on any device but
    CUDA; none of these reads ``table``. A trained grid kind on CUDA raises ``ConfigError`` when
    ``table`` is missing (R-T19b) or cannot answer (R-T19a; module docstring). A relative
    ``table`` resolves against the repository root."""
    if cfg.run.kind not in GUARDED_KINDS or device_type != "cuda":
        return None
    table = repo_path(table)
    if not table.is_file():  # R-T19b: fail closed, never a grid without its throughput rules
        raise ConfigError(f"{table}: throughput_ref.csv missing: G3 writes it before any grid run")
    slot = SC_VARIANTS.get(cfg.run.dataset, cfg.run.dataset)
    key = (slot, cfg.run.backbone, cfg.run.arm, str(cfg.trainer.micro_batch))
    hits = [
        r
        for r in _read_table(table)
        if (r["slot"], r["backbone"], r["arm"], r["micro_batch"]) == key
    ]
    if len(hits) != 1:
        found = f"{len(hits)} rows" if hits else "no row"
        raise ConfigError(
            f"{table}: {found} for {cfg.run.run_id}'s (slot, backbone, arm, micro_batch) {key}; "
            f"G3 writes exactly one"
        )
    return _positive(hits[0]["img_per_s"], f"{table}: {key} img_per_s")


def run_mean_img_per_s(run_dir: Path, spe: int, batch: int = BATCH) -> float:
    """The run's mean training throughput: ``epochs x spe x batch / sum(t_train_s)`` over its
    ``train_log.csv``. Each epoch is counted once, or this raises ``ConfigError`` (module
    docstring), as it does for a missing log. NaN when no epoch was logged, which the run's
    ``train_summary.json`` must explain with ``stopped_by: diverged``."""
    if spe < 1 or batch < 1:
        raise ValueError(f"spe {spe} and batch {batch} must be positive")
    path = Path(run_dir) / TRAIN_LOG
    if not path.is_file():
        raise ConfigError(f"{path}: missing; a run that exited 0 always has its train_log.csv")
    header, rows = _read_csv(path)
    if header is None or not set(_LOG_NEEDS) <= set(header):
        raise ConfigError(f"{path}: the header lacks one of {_LOG_NEEDS}")
    epochs = [_int(r["epoch"], f"{path}: an epoch cell") for r in rows]
    if epochs != list(range(1, len(rows) + 1)):
        raise ConfigError(
            f"{path}: epochs {epochs}, want 1..{len(rows)} once each, in order (a resume "
            f"rewinds the log, so a repeated row would count an epoch twice)"
        )
    for e, r in zip(epochs, rows, strict=True):
        step = _int(r["step"], f"{path}: epoch {e}'s step")
        if step != e * spe:
            raise ConfigError(f"{path}: epoch {e} ends at step {step}, not epoch x spe {spe}")
    if not rows:  # it diverged inside epoch 1: nothing was measured, and nothing else explains it
        summary = Path(run_dir) / SUMMARY_FILE
        stopped = _stopped_by(summary)
        if stopped != "diverged":
            raise ConfigError(f"{path}: no epoch logged, but {summary} says stopped_by "
                              f"{stopped!r}; only a divergence inside epoch 1 logs none")  # fmt: skip
        return math.nan
    where = f"{path}: t_train_s of epoch"
    t_train = math.fsum(_positive(r["t_train_s"], f"{where} {r['epoch']}") for r in rows)
    return len(rows) * spe * batch / t_train


def throughput_verdict(run_dir: Path, ref: float, spe: int) -> tuple[float, bool]:
    """``(ratio, halt)`` for a grid run that exited 0: ``ratio`` = its run mean / ``ref``
    (``ref_for``'s value), and ``halt`` iff ``ratio < 0.75`` (05:1157, strict). A NaN ratio (no
    epoch logged, by a run that diverged inside epoch 1) never halts. A log or summary that
    cannot answer is ``run_mean_img_per_s``'s ``ConfigError``. A pure function of the run
    directory: it writes nothing, so a queue that crashes mid-halt reaches the same verdict
    again."""
    if not (math.isfinite(ref) and ref > 0):
        raise ValueError(f"ref {ref!r} must be a positive finite img/s (ref_for's value)")
    ratio = run_mean_img_per_s(run_dir, spe) / ref
    return ratio, ratio < HALT_FRACTION  # NaN compares False
