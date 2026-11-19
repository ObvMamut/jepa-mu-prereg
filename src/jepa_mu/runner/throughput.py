"""The throughput reference and the queue's 75% run-mean verdict (plan Task 19).

Spec: 06:516-518 (the 60% alert), 05:1035-1039 (the 75% stop); digest C G-13, C-5, §6 item 12;
controller ruling X8; plan rulings R12, R21.

Two throughput rules, both kept (C-5)
-------------------------------------
* **The 60% alert** (06:516-518) is the trainer's. ``train.loop.ThroughputGuard`` logs a
  ``throughput_alert`` event once the epochs have run below 0.6 x ref for more than 30 min. It is
  an alert only: it never stops the run, and its state is process-local.
* **The 75% stop** (05:1037-1038: "A run whose mean throughput is < 75% of the pilot rate stops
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

``runner`` never imports ``analysis``. So :data:`REF_COLUMNS` and :data:`SC_VARIANTS` restate Task
18's values as a data contract, and a test pins them equal to ``analysis.g3_cost``'s.

A table that exists must answer exactly. A trained grid run with no row of its own, its key on two
rows, another header, or a rate that is not positive raises ``ValueError``: a broken G3 artifact
never silently turns the guard off. A missing table gives None, because before G3 there is no
table and no grid run either.

The run mean
------------
``run mean = epochs x spe x 256 / sum(t_train_s)`` over the run's ``train_log.csv``: training time
only, like the reference.

The log holds each epoch exactly once. A resume rewinds it to its checkpoint before appending
(``train.loop``), so an epoch replayed after a crash replaces the lost attempt's row instead of
adding a second one. :func:`run_mean_img_per_s` checks this rather than trusting it. The rows must
be epochs 1..n in order, with ``step = epoch x spe`` (which is also how a wrong ``spe`` shows), and
each must have a positive ``t_train_s``. Anything else raises, so the verdict can never
double-count.

Grid runs have no ``max_steps``, so every logged epoch is a full one. An epoch cut short by a
divergence has no row, so it counts in neither sum. A run that diverged inside epoch 1 logged
nothing: its mean is NaN, and NaN never halts, because no measurement is no evidence of a slow GPU.

No torch and no numpy: the queue imports this module.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from jepa_mu.runner.resolve import GRID_KINDS, REPO_ROOT, repo_path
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
HALT_FRACTION = 0.75  # 05:1037: a run mean below 75% of the pilot rate halts the queue
BATCH = 256  # the pinned optimizer batch (train.data.BATCH; that module imports torch)
TRAIN_LOG = "train_log.csv"  # train.loop.TRAIN_LOG
_LOG_NEEDS = ("epoch", "step", "t_train_s")


def _positive(cell: str, where: str) -> float:
    try:
        x = float(cell)
    except ValueError:
        raise ValueError(f"{where}: {cell!r} is not a number") from None
    if not (math.isfinite(x) and x > 0):
        raise ValueError(f"{where}: {cell!r} is not a positive finite number")
    return x


def _read_table(path: Path) -> list[dict[str, str]]:
    table = decode_csv_lines(path.read_bytes())
    header = tuple(table[0]) if table else None
    if header != REF_COLUMNS:
        raise ValueError(f"{path}: header {header} != {REF_COLUMNS} (analysis.g3_cost)")
    return rows_as_dicts(table, path)


def ref_for(cfg: RunConfig, *, device_type: str, table: Path = THROUGHPUT_REF_CSV) -> float | None:
    """The reference img/s for ``cfg``'s cell shape: ``img_per_s`` of the (slot, backbone, arm,
    micro_batch) row of ``table``, where the slot is the run's dataset, or sc35 for an SC variant.

    Returns None (no guard, no verdict) for every P1 kind and for Arm R, on any device but CUDA,
    and when ``table`` does not exist. Raises ``ValueError`` when ``table`` exists but cannot
    answer (module docstring). A relative ``table`` resolves against the repository root."""
    if cfg.run.kind not in GUARDED_KINDS or device_type != "cuda":
        return None
    table = repo_path(table)
    if not table.is_file():
        return None
    slot = SC_VARIANTS.get(cfg.run.dataset, cfg.run.dataset)
    key = (slot, cfg.run.backbone, cfg.run.arm, str(cfg.trainer.micro_batch))
    hits = [
        r
        for r in _read_table(table)
        if (r["slot"], r["backbone"], r["arm"], r["micro_batch"]) == key
    ]
    if len(hits) != 1:
        found = f"{len(hits)} rows" if hits else "no row"
        raise ValueError(
            f"{table}: {found} for {cfg.run.run_id}'s (slot, backbone, arm, micro_batch) {key}; "
            f"G3 writes exactly one"
        )
    return _positive(hits[0]["img_per_s"], f"{table}: {key} img_per_s")


def run_mean_img_per_s(run_dir: Path, spe: int, batch: int = BATCH) -> float:
    """The run's mean training throughput: ``epochs x spe x batch / sum(t_train_s)`` over its
    ``train_log.csv``. Each epoch is counted once, or this raises ``ValueError`` (module
    docstring). NaN when no epoch was logged. ``FileNotFoundError`` when there is no log."""
    if spe < 1 or batch < 1:
        raise ValueError(f"spe {spe} and batch {batch} must be positive")
    path = Path(run_dir) / TRAIN_LOG
    table = decode_csv_lines(path.read_bytes())
    if not table or not set(_LOG_NEEDS) <= set(table[0]):
        raise ValueError(f"{path}: the header lacks one of {_LOG_NEEDS}")
    rows = rows_as_dicts(table, path)
    epochs = [int(r["epoch"]) for r in rows]
    if epochs != list(range(1, len(rows) + 1)):
        raise ValueError(
            f"{path}: epochs {epochs}, want 1..{len(rows)} once each, in order (a resume "
            f"rewinds the log, so a repeated row would count an epoch twice)"
        )
    for r in rows:
        if int(r["step"]) != int(r["epoch"]) * spe:
            raise ValueError(
                f"{path}: epoch {r['epoch']} ends at step {r['step']}, not epoch x spe {spe}"
            )
    if not rows:
        return math.nan  # it diverged inside epoch 1: nothing was measured
    where = f"{path}: t_train_s of epoch"
    t_train = math.fsum(_positive(r["t_train_s"], f"{where} {r['epoch']}") for r in rows)
    return len(rows) * spe * batch / t_train


def throughput_verdict(run_dir: Path, ref: float, spe: int) -> tuple[float, bool]:
    """``(ratio, halt)`` for a grid run that exited 0: ``ratio`` = its run mean / ``ref``
    (``ref_for``'s value), and ``halt`` iff ``ratio < 0.75`` (05:1037, strict). A NaN ratio (no
    epoch logged) never halts. A pure function of the run directory: it writes nothing, so a
    queue that crashes mid-halt reaches the same verdict again."""
    if not (math.isfinite(ref) and ref > 0):
        raise ValueError(f"ref {ref!r} must be a positive finite img/s (ref_for's value)")
    ratio = run_mean_img_per_s(run_dir, spe) / ref
    return ratio, ratio < HALT_FRACTION  # NaN compares False
