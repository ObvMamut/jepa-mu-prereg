"""E5 (docs/paper/exploratory-plan.md §6b): is Arm S's compute cap too generous?

**Exploratory (pre-declared 2026-11-30); never a verdict.** Written and tested on synthetic
fixtures only, on 2026-12-03, before any final result existed. It changes no H1-H5 verdict and
never replaces the primary Δ. Its definitions follow the controller's rulings of 2026-12-03 (fix
round 1, I1-I4), also made before any result.

The question
------------
cap_S is the mean of Arm P's measured GPU-seconds, and Arm P's step times its host-side mask draw
inside the CUDA-event bracket (gap N3). So cap_S is too generous to Arm S by the mask draw's share
f_cell of Arm P's step. cap_S is read only by Arm S's stop test, and a smaller cap only stops the
same trajectory earlier, so the check is exact on the existing logs, with no GPU time.

The statistic, as the plan fixes it
-----------------------------------
For every Arm S run of the grid, the 5 finals and the LR-sweep points of each cell, re-apply the
frozen stop rule to the run's own ``train_log.csv`` with ``cap_S x (1 - f_cell)``, under each
reading of f_cell:

* **E5-P** (``P``): the share on a performance core, the realistic reading
  (``bench_fractions_pcore.csv``);
* **E5-E** (``E``): the share on an efficiency core, the stated upper bound
  (``bench_fractions_ecore.csv``);
* **G**, only with ``--fractions-remeasured``: the share from the GPU re-measurement that D26
  allows when E5-P flags cells (same schema; the ledger, not E5, records its GPU-hours).

f_cell is ``share_of_P_step_pct / 100`` of the cell's ``stat == median`` row. The rule re-applied
is the trainer's, decision for decision (``train.loop._Training._stop_reason``, the stopper update
in ``_epoch``, the primary in ``_stop``):

* a final: per epoch, the A15 plateau stopper in max mode on the logged val top-1 (relative
  threshold 1e-3, patience ``patience_for(schedule)``, warm-up floor
  ``warmup_epochs(spe, schedule)``); then at the boundary plateau > compute cap > hard ceiling
  (R11), the cap being ``compute_cap_stop(gpu_s_cum, e, cap)`` (the nearest boundary, A26); a
  non-finite val top-1 is a divergence. Its primary is the best epoch.
* a sweep point: no plateau; truncation at the first boundary with ``gpu_s_cum >= cap / 4``
  (``s_sweep_truncated``, plan R3), decided before it validates. Its primary is the truncation's
  weights.
* a run whose log ends with no rule firing diverged inside the next epoch (a non-finite train
  loss, which leaves no row).

The pure pieces are imported from ``jepa_mu.train.stopping`` and ``jepa_mu.train.optim``; only
their order is mirrored here, because the trainer makes the decision inline. Comparisons are the
trainer's own; no RD-B9 tie tolerance applies.

Definitions (rulings I1, I4)
----------------------------
* **Stop epoch** = ``epochs_trained``, the epoch boundaries reached (``supervised.py:314-316``):
  a divergence inside epoch n + 1 stops at n. A change of stop reason alone, with the same stop
  epoch and the same primary, is no change.
* **Primary checkpoint** = the epoch whose weights are ``primary.pt`` (0: ``init.pt``).
* A run **changes** if its stop epoch or its primary checkpoint moves; it is **stop-only** if its
  stop epoch moves and its checkpoint does not; its **checkpoint moves** if its primary does.
* A cell is **flagged** under a reading iff that reading moves at least one Arm S primary
  checkpoint in it, of a final or of an LR-sweep point (a sweep point's truncation weights). A
  stop-only run is counted and flags nothing. T-E5-1 iff E5-P flags no cell, else T-E5-2; D26's
  GPU re-measurement trigger is the same condition under E5-P (``d26_flags_cells``).

Checks before anything is reported
----------------------------------
For every run: its derived cap equals ``cell_budgets.csv``'s cap_S exactly, and the run
directory's ``derived.json`` and ``config.yaml`` are byte-identical to the committed files (so
the trainer used that cap and that horizon); every log row's ``improved`` and ``best_epoch`` are
the rule's; the log ends where the rule stops at the recorded cap; and that stop reproduces the
run's record exactly: ``stopped_by``, ``epochs_trained`` and ``best_epoch`` from
``train_summary.json``, the primary from the trainer's last ``stop`` event (``primary_step`` =
spe x primary epoch). Any failure: nothing is written (exit 3).

Reported (per reading)
----------------------
* per domain, the runs (finals and sweep points) that change, whose checkpoint moves, and that
  are stop-only;
* the flagged cells, each with one *basis*:

  - ``proxy``: some final's primary moves to an earlier epoch. Checkpoint GC (user page §9.6)
    keeps only ``init.pt``, ``primary.pt`` and ``hfix.pt``, so that checkpoint was not kept and
    has no probe result. The proxy (ruling I2), from ``train_log.csv`` with no probe re-run, is
    Arm S's val top-1 at the checkpoint it would have selected had it stopped at the earlier
    epoch: the mean, in points, over the cell's finals that have a logged top-1 at both
    checkpoints (``val_earlier``), beside the same mean at the recorded primaries
    (``val_primary``). A proxy is not a Δ. A final left out (its primary is ``init.pt``, which
    has no logged top-1) is named; the means are null only if no final qualifies;
  - ``sweep_only``: no final's primary moves; some sweep point's truncation does. A sweep
    validates only at its truncation, so the top-1 the LR selection would have read there was
    never logged: no value can be formed, and E5 cannot say whether the selected LR would change.

  A final whose primary does not move keeps ``primary.pt``, the evaluated checkpoint, so "Δ with
  the earlier checkpoint where it was kept" is always the primary Δ itself; E5 reads no Δ.
  ``e5_runs.csv`` also prints, per run, the literal "val top-1 at the earlier stop epoch" (row e'
  of the log; ``val_at_cf_stop_epoch``).

What it reads (under ``--root``; it writes nothing there but one lock file)
--------------------------------------------------------------------------
* ``configs/runs/p{2-5}-*-sup-s*.yaml``: the frozen Arm S grid configs, finals and sweep points,
  with ``configs/derived/{run_id}.json``, through the runner's own reader
  (``runner.sweep.read_frozen_config``, which also reads ``configs/backbones/{bb}.yaml`` and
  ``results/cells.csv`` if it exists);
* ``results/cell_budgets.csv``: cap_S per cell (``runner.sweep.cell_cap_s``, whose shared lock
  creates ``results/cell_budgets.csv.lock`` if it is absent: the one write under ``--root``);
* ``docs/paper/exploratory/w1/bench_fractions_{pcore,ecore}.csv``: the W1 shares (P0-era
  engineering measurements);
* per Arm S run, ``runs/{run_id}/``: ``train_log.csv``, ``train_summary.json``, ``events.jsonl``,
  ``config.yaml`` and ``derived.json``;
* the ``--fractions-remeasured`` file, if given.

What it writes (into ``--out``)
-------------------------------
``e5_runs.csv`` (one row per reading and run; floats as ``repr``), ``e5_summary.json`` (canonical
JSON: the counts, the flagged cells, the template fields, every input's sha256) and
``digest.txt`` (sha256 of both; the sha256 of ``digest.txt`` itself, printed on stdout, is the
output digest the fill record cites). ``--out`` may not be ``--root`` or lie in its
``results/``, ``runs/``, ``configs/`` or W1 directory. Exit 0 done; 2 a usage error or a missing
input; 3 an inconsistent input. On 2 or 3 nothing is written.

    uv run --frozen --offline --no-sync python -I docs/paper/exploratory/e5/e5.py \\
        --root <repo-root> --out <dir> [--fractions-remeasured <csv>]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from jepa_mu.analysis.frozen import DOMAIN_ORDER
from jepa_mu.runner.plan import RunId, parse_run_id
from jepa_mu.runner.resolve import CELL_PHASES, ConfigError, RunConfig, derived_path
from jepa_mu.runner.sweep import (
    CELL_BUDGETS_REL,
    SUMMARY_FILE,
    SweepError,
    cell_cap_s,
    read_frozen_config,
)
from jepa_mu.train.loop import EVENTS, TRAIN_LOG, TRAIN_LOG_COLUMNS
from jepa_mu.train.optim import warmup_epochs
from jepa_mu.train.stopping import (
    PlateauStopper,
    compute_cap_stop,
    patience_for,
    s_sweep_truncated,
)
from jepa_mu.utils.hashing import canonical_json, sha256_file, write_sha256_manifest
from jepa_mu.utils.log import (
    atomic_write_bytes,
    complete_lines,
    decode_csv_lines,
    encode_csv_line,
    format_cell,
    rows_as_dicts,
)

LABEL = "Exploratory (pre-declared 2026-11-30); never a verdict"
PLAN = "docs/paper/exploratory-plan.md §6b"
W1 = Path("docs/paper/exploratory/w1")
READINGS = {"P": "bench_fractions_pcore.csv", "E": "bench_fractions_ecore.csv"}
REMEASURED = "G"  # the optional third reading (--fractions-remeasured)
READING_NAMES = {
    "P": "E5-P: the mask-draw share on a performance core (the realistic reading)",
    "E": "E5-E: the mask-draw share on an efficiency core (the stated upper bound)",
    "G": "G: the mask-draw share re-measured on the GPU (D26), from --fractions-remeasured",
}
FRACTION_STAT, FRACTION_COLUMN = "median", "share_of_P_step_pct"
RUN_CONFIG, DERIVED_COPY = "config.yaml", "derived.json"  # runner.run's run-directory copies
OUT_FORBIDDEN = (Path("results"), Path("runs"), Path("configs"), W1)
RUNS_CSV, SUMMARY_JSON, DIGEST = "e5_runs.csv", "e5_summary.json", "digest.txt"
EXIT_OK, EXIT_MISSING, EXIT_INCONSISTENT = 0, 2, 3
RUN_COLUMNS = (
    "reading", "run_id", "cell_id", "domain", "kind", "seed", "lr_point", "f_cell", "cap_s",
    "cap_reduced", "spe",
    "rec_stopped_by", "rec_stop_epoch", "rec_epochs_trained", "rec_best_epoch",
    "rec_primary_epoch",
    "cf_stopped_by", "cf_stop_epoch", "cf_epochs_trained", "cf_best_epoch", "cf_primary_epoch",
    "cf_val_known",
    "stop_changed", "primary_changed", "stop_only", "changed", "earlier_ckpt_kept",
    "val_primary", "val_earlier", "val_at_cf_stop_epoch",
)  # fmt: skip


class MissingInput(Exception):
    """A required input file does not exist (exit 2)."""


class Inconsistent(Exception):
    """An input exists but disagrees with another or with the frozen rule (exit 3)."""


# --------------------------------------------------------------------------- the stop rule


@dataclass(frozen=True)
class StopSpec:
    """What Arm S's stop decision reads from a grid config, plus the run's steps per epoch."""

    sweep: bool
    plateau_stop: bool
    schedule_epochs: int
    max_epochs: int
    spe: int

    @property
    def patience(self) -> int:
        return patience_for(self.schedule_epochs)  # the loop's PlateauStopper(patience=...)

    @property
    def warmup_epochs(self) -> int:
        return warmup_epochs(self.spe, self.schedule_epochs)  # ... and its warmup_epochs

    @classmethod
    def of(cls, cfg: RunConfig, spe: int) -> StopSpec:
        """An Arm S grid run's spec. ``hfix`` and ``max_steps`` are refused: no Arm S run has a
        continuation and no grid run a step budget (``resolve._check_kind``), so the mirror
        leaves both branches of ``_stop_reason`` out."""
        h = cfg.horizon
        if cfg.arm.name != "sup":
            raise ValueError(f"{cfg.run.run_id}: E5 reads Arm S runs only")
        if h.hfix or h.max_steps is not None or h.max_epochs is None:
            raise ValueError(f"{cfg.run.run_id}: not an Arm S grid horizon: {h}")
        if type(spe) is not int or spe < 1:
            raise ValueError(f"{cfg.run.run_id}: spe {spe!r} is not an int >= 1")
        return cls(
            sweep=cfg.run.kind == "sweep",
            plateau_stop=h.plateau_stop,
            schedule_epochs=h.schedule_epochs,
            max_epochs=h.max_epochs,
            spe=spe,
        )


@dataclass(frozen=True)
class LogRow:
    """The stop-relevant cells of one ``train_log.csv`` row. ``val`` None is an empty cell: a
    NaN (``format_cell``), or a sweep epoch that did not validate."""

    epoch: int
    step: int
    val: float | None
    improved: bool
    best_epoch: int | None
    gpu_s_cum: float


@dataclass(frozen=True)
class Stop:
    """Where a run stops. ``epochs_trained`` is the stop epoch (ruling I1). ``at_boundary`` is
    False only for a divergence inside the next epoch, which leaves no row. ``primary_epoch`` is
    the epoch whose weights are ``primary.pt`` (0: ``init.pt``). ``val_known`` is False only for
    a sweep truncated, counterfactually, at an epoch that never validated."""

    stopped_by: str
    epochs_trained: int
    best_epoch: int | None
    primary_epoch: int
    val_known: bool = True
    at_boundary: bool = True

    @property
    def stop_epoch(self) -> int:
        """``supervised.py:314-316``: "The stop epoch is ``outcome.epochs_trained``"."""
        return self.epochs_trained

    def recorded_key(self) -> tuple:
        return (self.stopped_by, self.epochs_trained, self.best_epoch, self.primary_epoch)


def stop_reason(e: int, gpu_s_cum: float, stopper: PlateauStopper, spec: StopSpec, cap: float):
    """``loop._Training._stop_reason`` for an Arm S grid run: plateau (finals only), then the
    compute cap (a sweep's truncation, a final's nearest boundary), then the hard ceiling."""
    if spec.plateau_stop and stopper.should_stop(e):
        return "plateau"
    capped = (
        s_sweep_truncated(gpu_s_cum, cap) if spec.sweep else compute_cap_stop(gpu_s_cum, e, cap)
    )
    if capped:
        return "compute_cap"
    if e >= spec.max_epochs:
        return "hard_ceiling"
    return None


def _primary(stopper: PlateauStopper, reason: str, e: int) -> int:
    """``loop._Training._stop``: the best weights if any epoch improved; else ``init.pt`` after a
    divergence; else the final weights (a sweep's truncation)."""
    if stopper.best_epoch is not None:
        return stopper.best_epoch
    return 0 if reason == "diverged" else e


def replay(
    rows: Sequence[LogRow],
    spec: StopSpec,
    cap: float,
    *,
    recorded: bool = False,
    validated_epoch: int | None = None,
) -> Stop:
    """Re-run ``loop._Training._epoch``'s stop decision over the logged rows against ``cap``.

    A sweep validates only where it stops. ``recorded``: this is the run's own cap, so a sweep
    validated wherever the replay stops it, and a logged top-1 anywhere else is an
    inconsistency. Otherwise only ``validated_epoch`` (the recorded truncation, None if the run
    diverged inside an epoch) has a logged top-1; a sweep stopped anywhere else never validated
    there, so its top-1 is unknown (``Stop.val_known`` False) and it is not read as a NaN.
    """
    if not (math.isfinite(cap) and cap > 0):
        raise ValueError(f"cap {cap!r} is not a finite GPU-second count > 0")
    stopper = PlateauStopper(mode="max", patience=spec.patience, warmup_epochs=spec.warmup_epochs)
    for row in rows:
        e = row.epoch
        if row.step != e * spec.spe:
            raise Inconsistent(f"epoch {e}: step {row.step} != {e} x spe {spec.spe}")
        known = True
        if spec.sweep:
            # A sweep decides its stop before validating (C G-8); a final validates every epoch.
            reason = stop_reason(e, row.gpu_s_cum, stopper, spec, cap)
            validates = reason is not None and (recorded or e == validated_epoch)
            if row.val is not None and not validates:
                raise Inconsistent(f"epoch {e}: a sweep logs a val_metric only where it stopped")
            known = reason is None or validates
            value = (math.nan if row.val is None else row.val) if validates else None
        else:
            reason, value = None, math.nan if row.val is None else row.val
        diverged = value is not None and not math.isfinite(value)
        improved = False if diverged or spec.sweep else stopper.update(e, value)
        if (improved, stopper.best_epoch) != (row.improved, row.best_epoch):
            raise Inconsistent(
                f"epoch {e}: the log has improved={row.improved}, best_epoch={row.best_epoch}; "
                f"the frozen rule gives {improved}, {stopper.best_epoch}"
            )
        if diverged:
            reason = "diverged"
        elif not spec.sweep:
            reason = stop_reason(e, row.gpu_s_cum, stopper, spec, cap)
        if reason is not None:
            return Stop(reason, e, stopper.best_epoch, _primary(stopper, reason, e), known)
    # No boundary stopped the run: it diverged inside the next epoch, before that epoch's row
    # (a non-finite train loss or grad norm; loop._epoch returns "diverged" with no row). Its
    # stop epoch is the last boundary it reached (I1).
    n = len(rows)
    best = stopper.best_epoch
    return Stop("diverged", n, best, _primary(stopper, "diverged", n), at_boundary=False)


def replay_run(rows: Sequence[LogRow], spec: StopSpec, cap: float, f: float) -> tuple[Stop, Stop]:
    """(the replay at the recorded cap, the replay at ``cap x (1 - f)``) of one run's log. At the
    reduced cap a sweep knows a top-1 only at the recorded truncation, if it reached one."""
    f0 = replay(rows, spec, cap, recorded=True)
    validated = f0.epochs_trained if f0.at_boundary else None
    cf = replay(rows, spec, cap * (1.0 - f), validated_epoch=validated)
    return f0, cf


# --------------------------------------------------------------------------- reading inputs


def read_train_log(path: Path) -> tuple[LogRow, ...]:
    """The rows of a ``train_log.csv`` (read-only: a torn last line is ignored, never cut). The
    header must be the trainer's and the rows epochs 1..n with a non-decreasing ``gpu_s_cum``."""
    if not path.is_file():
        raise MissingInput(f"no {path}")
    table = decode_csv_lines(path.read_bytes())
    if not table or tuple(table[0]) != TRAIN_LOG_COLUMNS:
        raise Inconsistent(f"{path}: header {table[0] if table else None} != {TRAIN_LOG_COLUMNS}")
    rows: list[LogRow] = []
    try:
        records = rows_as_dicts(table, path)
    except ValueError as e:
        raise Inconsistent(str(e)) from None
    for i, r in enumerate(records, 1):
        try:
            row = LogRow(
                epoch=int(r["epoch"]),
                step=int(r["step"]),
                val=None if r["val_metric"] == "" else float(r["val_metric"]),
                improved={"True": True, "False": False}[r["improved"]],
                best_epoch=None if r["best_epoch"] == "" else int(r["best_epoch"]),
                gpu_s_cum=float(r["gpu_s_cum"]),
            )
        except (ValueError, KeyError) as e:
            raise Inconsistent(f"{path}: row {i}: {type(e).__name__}: {e}") from None
        if row.epoch != i:
            raise Inconsistent(f"{path}: row {i} is epoch {row.epoch}; want epochs 1..n")
        if not math.isfinite(row.gpu_s_cum) or (rows and row.gpu_s_cum < rows[-1].gpu_s_cum):
            raise Inconsistent(f"{path}: epoch {i}: gpu_s_cum {row.gpu_s_cum!r} is not a total")
        rows.append(row)
    return tuple(rows)


def read_fractions(path: Path) -> dict[str, float]:
    """``{cell_id: f_cell}`` from a share file (W1's, or a re-measurement in its schema):
    ``share_of_P_step_pct / 100`` of each ``stat == median`` row, one per (slug, backbone)."""
    if not path.is_file():
        raise MissingInput(f"no share file {path}")
    out: dict[str, float] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        need = {"slug", "backbone", "stat", FRACTION_COLUMN}
        if not need <= set(reader.fieldnames or ()):
            raise Inconsistent(f"{path}: header {reader.fieldnames} lacks {sorted(need)}")
        for row in reader:
            if row["stat"] != FRACTION_STAT:
                continue
            cell = f"{row['slug']}__{row['backbone']}"
            if cell in out:
                raise Inconsistent(f"{path}: two {FRACTION_STAT} rows for {cell}")
            try:
                f = float(row[FRACTION_COLUMN]) / 100.0
            except ValueError:
                raise Inconsistent(f"{path}: {cell}: {row[FRACTION_COLUMN]!r}") from None
            if not (math.isfinite(f) and 0.0 <= f < 1.0):
                raise Inconsistent(f"{path}: {cell}: share {f!r} is not in [0, 1)")
            out[cell] = f
    return out


def arm_s_runs(root: Path) -> list[RunId]:
    """Every Arm S grid run the frozen configs define (finals and sweep points), by run id."""
    runs = root / "configs" / "runs"
    ids = []
    for path in sorted(runs.glob("p*-*-sup-s*.yaml")):
        try:
            rid = parse_run_id(path.stem)
        except ValueError:
            continue
        if rid.phase in CELL_PHASES and rid.arm == "sup":
            ids.append(rid)
    if not ids:
        raise MissingInput(f"no Arm S grid config (p2-p5, arm sup) under {runs}")
    return ids


def load_config(root: Path, run_id: str) -> RunConfig:
    """The run's frozen config with its derived layer merged, as the runner reads it."""
    frozen = root / "configs" / "runs" / f"{run_id}.yaml"
    derived = derived_path(run_id, root)
    for path in (frozen, derived):
        if not path.is_file():
            raise MissingInput(f"no {path}")
    try:
        return read_frozen_config(run_id, root=root, derived=derived)
    except ConfigError as e:
        raise Inconsistent(f"{run_id}: {e}") from None


def check_run_copies(root: Path, run_id: str) -> None:
    """The run trained on the committed config and derived file: ``runner.run`` copies both into
    the run directory at the first start and refuses a restart if either changed (RUNCFG, C
    G-11), so the copies must be byte-identical to the committed files (review M3)."""
    run_dir = root / "runs" / run_id
    for name, source in (
        (RUN_CONFIG, root / "configs" / "runs" / f"{run_id}.yaml"),
        (DERIVED_COPY, derived_path(run_id, root)),
    ):
        copy = run_dir / name
        if not copy.is_file():
            raise MissingInput(f"no {copy}")
        if copy.read_bytes() != source.read_bytes():
            raise Inconsistent(f"{copy} differs from {source}: the run did not train on it")


def read_summary(path: Path, run_id: str, cfg: RunConfig) -> dict:
    if not path.is_file():
        raise MissingInput(f"no {path}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as e:
        raise Inconsistent(f"{path}: {e}") from None
    if not isinstance(doc, dict) or doc.get("run_id") != run_id:
        raise Inconsistent(f"{path}: names run_id {doc.get('run_id')!r}, not {run_id!r}")
    if doc.get("kind") != cfg.run.kind:
        raise Inconsistent(f"{path}: kind {doc.get('kind')!r}, the config's is {cfg.run.kind!r}")
    best, epochs = doc.get("best_epoch"), doc.get("epochs_trained")
    if not (type(epochs) is int and (best is None or type(best) is int)):
        raise Inconsistent(f"{path}: epochs_trained {epochs!r} / best_epoch {best!r}")
    return doc


def recorded_primary(path: Path, spe: int) -> int:
    """The primary epoch the trainer recorded: its last ``stop`` event's ``primary_step`` / spe
    (``loop._stop``; review M2). Read-only: a torn last line is ignored, never cut."""
    if not path.is_file():
        raise MissingInput(f"no {path}")
    try:
        docs = [json.loads(line) for line in complete_lines(path.read_bytes())]
    except ValueError as e:
        raise Inconsistent(f"{path}: {e}") from None
    stops = [d for d in docs if d.get("kind") == "stop" and d.get("source") == "trainer"]
    if not stops:
        raise Inconsistent(f"{path}: no trainer stop event")
    step = stops[-1].get("primary_step")
    if type(step) is not int or step < 0 or step % spe:
        raise Inconsistent(f"{path}: primary_step {step!r} is not a multiple of spe {spe}")
    return step // spe


# --------------------------------------------------------------------------- the analysis


@dataclass(frozen=True)
class RunResult:
    run: RunId
    domain: str
    kind: str
    cap: float
    spe: int
    rows: tuple[LogRow, ...]
    f0: Stop
    f: dict[str, float] = field(default_factory=dict)
    cf: dict[str, Stop] = field(default_factory=dict)

    def val(self, epoch: int) -> float | None:
        """The logged val top-1 of ``epoch`` (None: init.pt, no row, or an empty cell)."""
        return self.rows[epoch - 1].val if 1 <= epoch <= len(self.rows) else None

    def stop_changed(self, r: str) -> bool:
        return self.cf[r].stop_epoch != self.f0.stop_epoch

    def primary_changed(self, r: str) -> bool:
        return self.cf[r].primary_epoch != self.f0.primary_epoch

    def stop_only(self, r: str) -> bool:
        return self.stop_changed(r) and not self.primary_changed(r)

    def changed(self, r: str) -> bool:
        return self.stop_changed(r) or self.primary_changed(r)


def analyse_run(root: Path, rid: RunId, fractions: dict[str, dict[str, float]]) -> RunResult:
    run_id, cell = str(rid), rid.cell_id
    cfg = load_config(root, run_id)
    try:
        cap = cell_cap_s(cell, root=root)
    except SweepError as e:
        raise Inconsistent(str(e)) from None
    if cfg.compute_cap_gpu_s != cap:
        raise Inconsistent(
            f"{run_id}: trained against cap {cfg.compute_cap_gpu_s!r} (derived layer), but "
            f"{CELL_BUDGETS_REL} records cap_S {cap!r} for {cell}"
        )
    if cfg.dataset.domain not in DOMAIN_ORDER:
        raise Inconsistent(f"{run_id}: domain {cfg.dataset.domain!r} is not one of {DOMAIN_ORDER}")
    check_run_copies(root, run_id)
    run_dir = root / "runs" / run_id
    rows = read_train_log(run_dir / TRAIN_LOG)
    summary = read_summary(run_dir / SUMMARY_FILE, run_id, cfg)
    try:
        spec = StopSpec.of(cfg, summary.get("spe"))
    except ValueError as e:
        raise Inconsistent(str(e)) from None
    primary = recorded_primary(run_dir / EVENTS, spec.spe)
    try:
        f0, _ = replay_run(rows, spec, cap, 0.0)
    except Inconsistent as e:
        raise Inconsistent(f"{run_id}: {e}") from None
    if f0.epochs_trained != len(rows):
        raise Inconsistent(
            f"{run_id}: the frozen rule stops at epoch {f0.epochs_trained} ({f0.stopped_by}), "
            f"but {TRAIN_LOG} goes on past it, to epoch {len(rows)}"
        )
    recorded = (
        summary.get("stopped_by"),
        summary["epochs_trained"],
        summary["best_epoch"],
        primary,
    )
    if f0.recorded_key() != recorded:
        raise Inconsistent(
            f"{run_id}: the frozen rule at the recorded cap (f_cell = 0) gives (stopped_by, "
            f"epochs_trained, best_epoch, primary epoch) = {f0.recorded_key()}, but the run "
            f"recorded {recorded} ({SUMMARY_FILE}; the primary from {EVENTS})"
        )
    res = RunResult(rid, cfg.dataset.domain, cfg.run.kind, cap, spec.spe, rows, f0)
    for reading, shares in fractions.items():
        if cell not in shares:
            raise MissingInput(
                f"reading {reading}'s share file has no {FRACTION_STAT} row for {cell}"
            )
        res.f[reading] = shares[cell]
        res.cf[reading] = replay_run(rows, spec, cap, shares[cell])[1]
    return res


def _counts(results: Sequence[RunResult], r: str) -> dict:
    changed = [x for x in results if x.changed(r)]
    moved = [x for x in results if x.primary_changed(r)]
    return {
        "n_runs": len(results),
        "n_changed": len(changed),
        "n_changed_finals": sum(x.kind == "final" for x in changed),
        "n_changed_sweep": sum(x.kind == "sweep" for x in changed),
        "n_stop_changed": sum(x.stop_changed(r) for x in results),
        "n_checkpoint_changed": len(moved),
        "n_checkpoint_changed_finals": sum(x.kind == "final" for x in moved),
        "n_checkpoint_changed_sweep": sum(x.kind == "sweep" for x in moved),
        "n_primary_changed": len(moved),  # the pre-ruling name of n_checkpoint_changed, kept
        "n_stop_only": sum(x.stop_only(r) for x in results),
    }


def _proxy(finals: Sequence[RunResult], r: str) -> dict:
    """The proxy's means (points) over the finals with a logged top-1 at both checkpoints."""
    pairs, left_out = [], []
    for x in finals:
        rec, cf = x.val(x.f0.primary_epoch), x.val(x.cf[r].primary_epoch)
        if rec is None or cf is None or not (math.isfinite(rec) and math.isfinite(cf)):
            left_out.append(str(x.run))
        else:
            pairs.append((rec, cf))
    n = len(pairs)
    return {
        "val_primary": 100.0 * math.fsum(p for p, _ in pairs) / n if n else None,
        "val_earlier": 100.0 * math.fsum(c for _, c in pairs) / n if n else None,
        "val_n_finals": n,
        "val_finals_excluded": sorted(left_out),
    }


def _cell(results: Sequence[RunResult], r: str) -> dict:
    """One flagged cell's reading (module docstring, "Reported")."""
    finals = [x for x in results if x.kind == "final"]
    moved_primary = sorted(str(x.run) for x in finals if x.primary_changed(r))
    stop_only = sorted(str(x.run) for x in finals if x.stop_only(r))
    sweeps = sorted(str(x.run) for x in results if x.kind == "sweep" and x.primary_changed(r))
    basis = "proxy" if moved_primary else "sweep_only"
    first = results[0]
    if basis == "proxy":
        proxy = _proxy(finals, r)
    else:  # no final's checkpoint moved: there is no proxy to form
        proxy = {"val_primary": None, "val_earlier": None, "val_n_finals": 0,
                 "val_finals_excluded": []}  # fmt: skip
    return {
        "domain": first.domain,
        "f_cell": first.f[r],
        "cap_s": first.cap,
        "cap_reduced": first.cap * (1.0 - first.f[r]),
        "basis": basis,
        "changed_runs": sorted(str(x.run) for x in results if x.changed(r)),
        "checkpoint_changed_runs": sorted(str(x.run) for x in results if x.primary_changed(r)),
        "finals_primary_changed": moved_primary,
        "finals_stop_only": stop_only,
        "sweep_points_changed": sweeps,
        "sweep_changed": bool(sweeps),
        "n_finals": len(finals),
        **proxy,
    }


def _reading(results: Sequence[RunResult], r: str, source: str) -> dict:
    by_cell: dict[str, list[RunResult]] = {}
    for x in results:
        by_cell.setdefault(x.run.cell_id, []).append(x)
    flagged = sorted(c for c, xs in by_cell.items() if any(x.primary_changed(r) for x in xs))
    cells = {c: _cell(by_cell[c], r) for c in flagged}
    out = {
        "name": READING_NAMES[r],
        "fractions": f"{source}: {FRACTION_COLUMN} / 100, stat {FRACTION_STAT}",
        **_counts(results, r),
        "by_domain": {d: _counts([x for x in results if x.domain == d], r) for d in DOMAIN_ORDER},
        "flags_cells": bool(flagged),
        "affected_cells": flagged,
        "cells": cells,
        # ruling I4: T-E5-1 iff the reading moves no Arm S primary checkpoint
        "template": "T-E5-2" if flagged else "T-E5-1",
        "clauses": {
            "not_kept": [c for c in flagged if cells[c]["basis"] == "proxy"],
            "sweep_only": [c for c in flagged if cells[c]["basis"] == "sweep_only"],
            "sweep_changed": [c for c in flagged if cells[c]["sweep_changed"]],
        },
    }
    if r == "P":
        out["d26_flags_cells"] = bool(flagged)  # D26's GPU re-measurement trigger (I4)
    return out


def _template_fields(readings: dict) -> dict:
    """The fields of results-template.md §8 (T-E5-1..3) as worded on 2026-12-03, by their exact
    names, each with the one value it takes (review M5). ``{{list: "domain n"}}`` is
    ``e5.p.domains`` / ``e5.e.domains``. No reading prints a Δ: ``e5.delta_earlier`` has no
    value under ruling I4 (a final whose checkpoint was kept did not move). ``e5.gpu_h`` comes
    from the ledger, not from E5."""
    p, e, g = readings["P"], readings["E"], readings.get(REMEASURED)

    def domains(rd):
        return {d: rd["by_domain"][d]["n_changed"] for d in DOMAIN_ORDER}

    remeasured = None
    if g is not None:
        keys = ("n_changed", "n_checkpoint_changed", "n_stop_only", "affected_cells")
        remeasured = {
            **{k: g[k] for k in keys},
            "domains": domains(g),
        }
    not_kept = p["clauses"]["not_kept"]
    return {
        "T-E5-1 or T-E5-2": p["template"],
        "e5.p.n_changed": p["n_changed"],
        "e5.p.n_stop_only": p["n_stop_only"],  # re-review T1: T-E5-1 states the stop-only runs
        "e5.p.domains": domains(p),
        "e5.p.cells": p["affected_cells"],
        "e5.val_earlier": {c: p["cells"][c]["val_earlier"] for c in not_kept},
        "e5.val_primary": {c: p["cells"][c]["val_primary"] for c in not_kept},
        "e5.delta_earlier": None,
        "e5.e.n_changed": e["n_changed"],
        "e5.e.n_stop_only": e["n_stop_only"],
        "e5.e.domains": domains(e),
        "e5.remeasured": remeasured,
        "e5.gpu_h": None,
    }


def _run_row(x: RunResult, r: str) -> list[str]:
    cf, changed = x.cf[r], x.changed(r)
    return [
        format_cell(v)
        for v in (
            r, str(x.run), x.run.cell_id, x.domain, x.kind, x.run.seed, x.run.suffix or "",
            x.f[r], x.cap, x.cap * (1.0 - x.f[r]), x.spe,
            x.f0.stopped_by, x.f0.stop_epoch, x.f0.epochs_trained, x.f0.best_epoch,
            x.f0.primary_epoch,
            cf.stopped_by, cf.stop_epoch, cf.epochs_trained, cf.best_epoch, cf.primary_epoch,
            cf.val_known,
            x.stop_changed(r), x.primary_changed(r), x.stop_only(r), changed,
            # the earlier stop's primary is a kept, evaluated checkpoint iff it is primary.pt
            (not x.primary_changed(r)) if changed else None,
            x.val(x.f0.primary_epoch),
            x.val(cf.primary_epoch) if cf.val_known else None,
            x.val(cf.stop_epoch) if cf.val_known else None,
        )
    ]  # fmt: skip


def _label(path: Path, root: Path) -> str:
    """``path`` relative to ``root`` if it lies there, else absolute (the summary's input keys)."""
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def analyse(root: Path, remeasured: Path | None = None) -> tuple[dict, bytes]:
    """The summary and the ``e5_runs.csv`` bytes. Raises ``MissingInput`` / ``Inconsistent``."""
    runs = arm_s_runs(root)
    share_files = {r: root / W1 / name for r, name in READINGS.items()}
    if remeasured is not None:
        share_files[REMEASURED] = remeasured
    fractions = {r: read_fractions(path) for r, path in share_files.items()}
    budgets = root / CELL_BUDGETS_REL
    if not budgets.is_file():
        raise MissingInput(f"no {budgets}")
    results = [analyse_run(root, rid, fractions) for rid in runs]
    # every file read, by sha256 (review M8)
    read = [*share_files.values(), budgets]
    cells_csv = root / "results" / "cells.csv"
    if cells_csv.is_file():
        read.append(cells_csv)
    for x in results:
        rid = str(x.run)
        read += [root / "configs" / "runs" / f"{rid}.yaml", derived_path(rid, root),
                 root / "configs" / "backbones" / f"{x.run.backbone}.yaml"]  # fmt: skip
        read += [root / "runs" / rid / n for n in (TRAIN_LOG, SUMMARY_FILE, EVENTS, RUN_CONFIG,
                                                   DERIVED_COPY)]  # fmt: skip
    inputs = {_label(p, root): sha256_file(p) for p in read}
    readings = {r: _reading(results, r, _label(share_files[r], root)) for r in fractions}
    summary = {
        "analysis": "E5",
        "label": LABEL,
        "plan": PLAN,
        "rulings": "controller rulings I1-I4 of 2026-12-03 (fix round 1), before any result",
        "question": "Is Arm S's compute cap too generous? (gap N3)",
        "statistic": (
            "per Arm S run (finals and LR-sweep points), the frozen stop rule (A15 plateau with "
            "its warm-up floor, the compute cap, the hard ceiling; a sweep's truncation at "
            "cap / 4) re-applied to its train_log.csv with cap_S x (1 - f_cell); the stop epoch "
            "is epochs_trained; a run changes if its stop epoch or its primary checkpoint moves; "
            "a cell is flagged iff at least one Arm S primary checkpoint in it moves"
        ),
        "script_sha256": sha256_file(Path(__file__)),
        "inputs": dict(sorted(inputs.items())),
        "n_runs": len(results),
        "f0": {
            "n_reproduced": len(results),
            "what": "at the recorded cap (f_cell = 0) the replay reproduces every run's recorded "
            "stopped_by, epochs_trained, best_epoch (train_summary.json) and primary checkpoint "
            "(its last stop event), and its log ends at that stop",
        },
        "remeasured": {"given": False, "note": "no --fractions-remeasured given: no reading G"}
        if remeasured is None
        else {"given": True, "path": _label(remeasured, root)},
        "readings": readings,
        "template_fields": _template_fields(readings),
        "units": {
            "val_primary, val_earlier": "points: 100 x the mean over the cell's Arm S finals "
            "with a logged top-1 at both checkpoints of the val top-1 at the recorded primary / "
            "at the checkpoint Arm S would have selected had it stopped at the earlier epoch; a "
            "proxy, not a Δ",
            "e5_runs.csv val_*": "the logged val top-1 fraction",
            "stop epochs": "epochs_trained, the epoch boundaries reached",
        },
    }
    table = encode_csv_line(RUN_COLUMNS) + b"".join(
        encode_csv_line(_run_row(x, r)) for r in fractions for x in results
    )
    return summary, table


def write_outputs(out: Path, summary: dict, table: bytes) -> str:
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(out / RUNS_CSV, table)
    atomic_write_bytes(out / SUMMARY_JSON, canonical_json(summary).encode("utf-8"))
    return write_sha256_manifest([out / RUNS_CSV, out / SUMMARY_JSON], root=out, out=out / DIGEST)


def out_refusal(out: Path, root: Path) -> str | None:
    """Why ``--out`` is refused (review M4), or None: it is ``--root`` itself, lies in one of
    its input directories, or exists and is not a directory."""
    if out == root or any(out == root / d or (root / d) in out.parents for d in OUT_FORBIDDEN):
        return f"--out {out} is --root or lies in its inputs ({', '.join(map(str, OUT_FORBIDDEN))})"
    if out.exists() and not out.is_dir():
        return f"--out {out} exists and is not a directory"
    return None


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="e5.py",
        description="Exploratory analysis E5 (exploratory-plan.md §6b): Arm S's stop rule "
        "re-applied to its logs with cap_S x (1 - f_cell). " + LABEL + ".",
    )
    ap.add_argument("--root", type=Path, required=True, help="the repository root (read)")
    ap.add_argument("--out", type=Path, required=True, help="the output directory")
    ap.add_argument(
        "--fractions-remeasured",
        type=Path,
        default=None,
        help="a re-measured share file in the W1 schema (its median rows): reading G",
    )
    args = ap.parse_args(argv)
    root, out = args.root.resolve(), args.out.resolve()
    refusal = out_refusal(out, root)
    if refusal is not None:
        print(f"e5: usage: {refusal}; refused", file=sys.stderr)
        return EXIT_MISSING
    remeasured = None if args.fractions_remeasured is None else args.fractions_remeasured.resolve()
    try:
        summary, table = analyse(root, remeasured)
    except MissingInput as e:
        print(f"e5: missing input: {e}", file=sys.stderr)
        return EXIT_MISSING
    except Inconsistent as e:
        print(f"e5: inconsistent input: {e}", file=sys.stderr)
        return EXIT_INCONSISTENT
    digest = write_outputs(out, summary, table)
    for r, rd in summary["readings"].items():
        doms = ", ".join(f"{d} {rd['by_domain'][d]['n_checkpoint_changed']}" for d in DOMAIN_ORDER)
        print(f"e5: {r}: {rd['n_checkpoint_changed']} of {rd['n_runs']} Arm S checkpoints move "
              f"({doms}); {rd['n_stop_only']} stop-only; flagged cells {rd['affected_cells']}; "
              f"{rd['template']}")  # fmt: skip
    if REMEASURED not in summary["readings"]:
        print(f"e5: {REMEASURED}: no --fractions-remeasured given; no reading {REMEASURED}")
    print(f"e5: wrote {out / RUNS_CSV}, {out / SUMMARY_JSON}; digest.txt sha256 {digest}")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
