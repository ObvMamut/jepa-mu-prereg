"""E5 (docs/paper/exploratory-plan.md §6b): is Arm S's compute cap too generous?

**Exploratory (pre-declared 2026-11-30); never a verdict.** Written and tested on synthetic
fixtures only, on 2026-12-03, before any final result existed. It changes no H1-H5 verdict and
never replaces the primary Δ.

The question
------------
cap_S is the mean of Arm P's measured GPU-seconds, and Arm P's step times its host-side mask draw
inside the CUDA-event bracket (gap N3). So cap_S is too generous to Arm S by the mask draw's share
f_cell of Arm P's step. cap_S is read only by Arm S's stop test, and a smaller cap only stops the
same trajectory earlier, so the check is exact on the existing logs, with no GPU time.

The statistic, as the plan fixes it
-----------------------------------
For every Arm S run of the grid, the 5 finals and the LR-sweep points of each cell, re-apply the
frozen stop rule to the run's own ``train_log.csv`` with ``cap_S x (1 - f_cell)``, under two
readings of f_cell:

* **E5-P**: the share on a performance core, the realistic reading (``bench_fractions_pcore.csv``);
* **E5-E**: the share on an efficiency core, the stated upper bound (``bench_fractions_ecore.csv``).

f_cell is ``share_of_P_step_pct / 100`` of the cell's ``stat == median`` row (the plan's "at most
7.6 %" and "about 27 %" are medians). The rule re-applied is the trainer's, decision for decision
(``train.loop._Training._stop_reason``, the stopper update in ``_epoch``, the primary in ``_stop``):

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
their order is mirrored here, because the trainer makes the decision inline. Every row's logged
``improved`` and ``best_epoch`` are re-derived and must match, and at the recorded cap (f_cell = 0)
the replay must reproduce each run's recorded stop and primary (``train_summary.json``) exactly, or
nothing is written (exit 3). Comparisons are the trainer's own; no RD-B9 tie tolerance applies.

Reported (per reading)
----------------------
* per domain, how many Arm S runs, finals and sweep points, change their stop epoch or their
  primary checkpoint;
* for each cell where any changes, one *basis*:

  - ``kept``: every changed final keeps its primary checkpoint (only its stop epoch moves), so the
    earlier Arm S checkpoint is the evaluated ``primary.pt`` itself and Δ with it is the primary
    Δ exactly (``results/benefit.csv`` column ``delta``, printed beside it);
  - ``proxy``: some final's primary moves to an earlier epoch. Checkpoint GC (user page §9.6)
    keeps only ``init.pt``, ``primary.pt`` and ``hfix.pt``, so that checkpoint was not kept and
    has no probe result. The proxy, from ``train_log.csv`` with no probe re-run, is the mean over
    the cell's 5 Arm S finals of val top-1 (points) at the earlier stop's primary
    (``val_earlier``), beside the same mean at the recorded primaries (``val_primary``). A proxy
    is not a Δ;
  - ``sweep_only``: only sweep truncations move. A sweep validates only at its truncation, so the
    count the LR selection would have read at the earlier truncation was never logged: no Δ and
    no proxy can be formed.

  ``e5_runs.csv`` also prints, per run, the literal "val top-1 at the earlier stop epoch" (row
  e' of the log; ``val_at_cf_stop_epoch``).

What it reads (all under ``--root``, read-only)
----------------------------------------------
* ``configs/runs/p{2-5}-*-sup-s*.yaml``: the frozen Arm S grid configs, finals and sweep points,
  with ``configs/derived/{run_id}.json``, through the runner's own reader
  (``runner.sweep.read_frozen_config``);
* ``results/cell_budgets.csv``: cap_S per cell (``runner.sweep.cell_cap_s``); each run's derived
  ``compute_cap_gpu_s`` must equal it exactly;
* ``docs/paper/exploratory/w1/bench_fractions_{pcore,ecore}.csv``: the W1 shares (P0-era
  engineering measurements);
* ``runs/{run_id}/train_log.csv`` and ``train_summary.json`` of every Arm S run;
* ``results/benefit.csv`` (written by the final scorecard), only if some cell is affected under
  either reading.

What it writes (into ``--out``)
-------------------------------
``e5_runs.csv`` (one row per reading and run; floats as ``repr``), ``e5_summary.json`` (canonical
JSON: the counts, the per-cell readings, the template the results fill uses, every input's
sha256) and ``digest.txt`` (sha256 of both). Exit 0 done; 2 a usage error or a required input is
missing; 3 an input is inconsistent. On 2 or 3 nothing is written.

    uv run --frozen --offline --no-sync python -I docs/paper/exploratory/e5/e5.py \\
        --root <repo-root> --out <dir>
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

from jepa_mu.analysis.benefit import BENEFIT_COLUMNS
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
from jepa_mu.train.loop import TRAIN_LOG, TRAIN_LOG_COLUMNS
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
    decode_csv_lines,
    encode_csv_line,
    format_cell,
    rows_as_dicts,
)

LABEL = "Exploratory (pre-declared 2026-11-30); never a verdict"
PLAN = "docs/paper/exploratory-plan.md §6b"
W1 = Path("docs/paper/exploratory/w1")
READINGS = {"P": "bench_fractions_pcore.csv", "E": "bench_fractions_ecore.csv"}
READING_NAMES = {
    "P": "E5-P: the mask-draw share on a performance core (the realistic reading)",
    "E": "E5-E: the mask-draw share on an efficiency core (the stated upper bound)",
}
FRACTION_STAT, FRACTION_COLUMN = "median", "share_of_P_step_pct"
BENEFIT_REL = Path("results/benefit.csv")
RUNS_CSV, SUMMARY_JSON, DIGEST = "e5_runs.csv", "e5_summary.json", "digest.txt"
EXIT_OK, EXIT_MISSING, EXIT_INCONSISTENT = 0, 2, 3
RUN_COLUMNS = (
    "reading", "run_id", "cell_id", "domain", "kind", "seed", "lr_point", "f_cell", "cap_s",
    "cap_reduced", "spe",
    "rec_stopped_by", "rec_stop_epoch", "rec_epochs_trained", "rec_best_epoch",
    "rec_primary_epoch",
    "cf_stopped_by", "cf_stop_epoch", "cf_epochs_trained", "cf_best_epoch", "cf_primary_epoch",
    "cf_val_known", "stop_changed", "primary_changed", "changed", "earlier_ckpt_kept",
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
    """Where a run stops. ``stop_epoch`` is the epoch of the stop decision; for a divergence
    inside an epoch (no row) it is that epoch, one past ``epochs_trained``. ``primary_epoch`` is
    the epoch whose weights are ``primary.pt`` (0: ``init.pt``). ``val_known`` is False only for
    a sweep truncated, counterfactually, at an epoch that never validated."""

    stopped_by: str
    stop_epoch: int
    epochs_trained: int
    best_epoch: int | None
    primary_epoch: int
    val_known: bool = True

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
    rows: Sequence[LogRow], spec: StopSpec, cap: float, *, validated_epoch: int | None
) -> Stop:
    """Re-run ``loop._Training._epoch``'s stop decision over the logged rows against ``cap``.

    ``validated_epoch`` matters for a sweep only: the one epoch whose ``val_metric`` the run
    computed (its own truncation). A sweep stopped anywhere else never validated there, so its
    top-1 is unknown (``Stop.val_known`` False) and it is not read as a NaN.
    """
    if not (math.isfinite(cap) and cap > 0):
        raise ValueError(f"cap {cap!r} is not a finite GPU-second count > 0")
    stopper = PlateauStopper(mode="max", patience=spec.patience, warmup_epochs=spec.warmup_epochs)
    for row in rows:
        e = row.epoch
        if row.step != e * spec.spe:
            raise Inconsistent(f"epoch {e}: step {row.step} != {e} x spe {spec.spe}")
        if spec.sweep and e != validated_epoch and row.val is not None:
            raise Inconsistent(f"epoch {e}: a sweep logs a val_metric only where it stopped")
        # A sweep decides its stop before validating (C G-8); a final validates every epoch.
        reason = stop_reason(e, row.gpu_s_cum, stopper, spec, cap) if spec.sweep else None
        value, known = None, True
        if not spec.sweep or (reason is not None and e == validated_epoch):
            value = math.nan if row.val is None else row.val
        elif reason is not None:
            known = False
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
            return Stop(reason, e, e, stopper.best_epoch, _primary(stopper, reason, e), known)
    # No boundary stopped the run: it diverged inside the next epoch, before that epoch's row
    # (a non-finite train loss or grad norm; loop._epoch returns "diverged" with no row).
    n = len(rows)
    return Stop("diverged", n + 1, n, stopper.best_epoch, _primary(stopper, "diverged", n))


def replay_run(rows: Sequence[LogRow], spec: StopSpec, cap: float, f: float) -> tuple[Stop, Stop]:
    """(the replay at the recorded cap, the replay at ``cap x (1 - f)``) of one run's log.

    At the recorded cap a sweep validated at its last row, if it stopped at a row at all; the
    counterfactual knows a top-1 only there."""
    f0 = replay(rows, spec, cap, validated_epoch=rows[-1].epoch if rows else None)
    validated = f0.stop_epoch if f0.stop_epoch <= len(rows) else None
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
    """``{cell_id: f_cell}`` from a W1 bench file: ``share_of_P_step_pct / 100`` of each
    ``stat == median`` row, one per (slug, backbone)."""
    if not path.is_file():
        raise MissingInput(f"no W1 bench file {path}")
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


def recorded_key(summary: dict) -> tuple:
    """(stopped_by, epochs_trained, best_epoch, primary epoch) as the run recorded them; the
    primary epoch follows ``loop._stop``: the best epoch, else init.pt (0) after a divergence,
    else the final weights."""
    best, stopped_by = summary["best_epoch"], summary.get("stopped_by")
    primary = (
        best if best is not None else 0 if stopped_by == "diverged" else summary["epochs_trained"]
    )
    return (stopped_by, summary["epochs_trained"], best, primary)


def read_deltas(path: Path, cells: Sequence[str]) -> dict[str, float | None]:
    """The primary Δ (``benefit.csv`` column ``delta``, points) of each of ``cells``."""
    if not path.is_file():
        raise MissingInput(
            f"no {path}: the final scorecard writes it, and the primary Δ of the affected "
            f"cells {list(cells)} is printed beside E5's reading"
        )
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if not set(BENEFIT_COLUMNS) <= set(reader.fieldnames or ()):
            raise Inconsistent(f"{path}: not a benefit.csv (header {reader.fieldnames})")
        rows: dict[str, str] = {}
        for row in reader:
            if row["cell_id"] in rows:
                raise Inconsistent(f"{path}: cell {row['cell_id']} appears twice")
            rows[row["cell_id"]] = row["delta"]
    out = {}
    for cell in cells:
        if cell not in rows:
            raise Inconsistent(f"{path}: no row for the affected cell {cell}")
        try:
            out[cell] = None if rows[cell] == "" else float(rows[cell])
        except ValueError:
            raise Inconsistent(f"{path}: {cell}: delta {rows[cell]!r}") from None
    return out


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
    run_dir = root / "runs" / run_id
    rows = read_train_log(run_dir / TRAIN_LOG)
    summary = read_summary(run_dir / SUMMARY_FILE, run_id, cfg)
    try:
        spec = StopSpec.of(cfg, summary.get("spe"))
    except ValueError as e:
        raise Inconsistent(str(e)) from None
    try:
        f0, _ = replay_run(rows, spec, cap, 0.0)
    except Inconsistent as e:
        raise Inconsistent(f"{run_id}: {e}") from None
    if f0.recorded_key() != recorded_key(summary):
        raise Inconsistent(
            f"{run_id}: the frozen rule at the recorded cap (f_cell = 0) gives (stopped_by, "
            f"epochs_trained, best_epoch, primary epoch) = {f0.recorded_key()}, but "
            f"{SUMMARY_FILE} records {recorded_key(summary)}"
        )
    res = RunResult(rid, cfg.dataset.domain, cfg.run.kind, cap, spec.spe, rows, f0)
    for reading, name in READINGS.items():
        if cell not in fractions[reading]:
            raise MissingInput(f"{W1 / name} has no {FRACTION_STAT} row for {cell}")
        f = fractions[reading][cell]
        res.f[reading] = f
        res.cf[reading] = replay_run(rows, spec, cap, f)[1]
    return res


def _counts(results: Sequence[RunResult], r: str) -> dict:
    changed = [x for x in results if x.changed(r)]
    return {
        "n_runs": len(results),
        "n_changed": len(changed),
        "n_changed_finals": sum(x.kind == "final" for x in changed),
        "n_changed_sweep": sum(x.kind == "sweep" for x in changed),
        "n_stop_changed": sum(x.stop_changed(r) for x in results),
        "n_primary_changed": sum(x.primary_changed(r) for x in results),
    }


def _mean_points(vals: Sequence[float | None]) -> float | None:
    """100 x the mean of finite fractions (val top-1 -> points, Δ's unit); None if any is not."""
    if not vals or any(v is None or not math.isfinite(v) for v in vals):
        return None
    return 100.0 * math.fsum(vals) / len(vals)


def _cell(results: Sequence[RunResult], r: str, deltas: dict[str, float | None]) -> dict:
    """One affected cell's reading (module docstring, "Reported")."""
    finals = [x for x in results if x.kind == "final"]
    moved_primary = sorted(str(x.run) for x in finals if x.primary_changed(r))
    stop_only = sorted(str(x.run) for x in finals if x.changed(r) and not x.primary_changed(r))
    sweeps = sorted(str(x.run) for x in results if x.kind == "sweep" and x.changed(r))
    basis = "proxy" if moved_primary else "kept" if stop_only else "sweep_only"
    cell = results[0].run.cell_id
    delta = deltas[cell]
    return {
        "domain": results[0].domain,
        "f_cell": results[0].f[r],
        "cap_s": results[0].cap,
        "cap_reduced": results[0].cap * (1.0 - results[0].f[r]),
        "basis": basis,
        "changed_runs": sorted(str(x.run) for x in results if x.changed(r)),
        "finals_primary_changed": moved_primary,
        "finals_stop_only": stop_only,
        "sweep_points_changed": sweeps,
        "sweep_changed": bool(sweeps),
        "n_finals": len(finals),
        "delta_primary": delta,
        "delta_earlier": delta if basis == "kept" else None,
        "val_primary": _mean_points([x.val(x.f0.primary_epoch) for x in finals])
        if basis == "proxy"
        else None,
        "val_earlier": _mean_points([x.val(x.cf[r].primary_epoch) for x in finals])
        if basis == "proxy"
        else None,
    }


def _reading(results: Sequence[RunResult], r: str, deltas: dict[str, float | None]) -> dict:
    by_cell: dict[str, list[RunResult]] = {}
    for x in results:
        by_cell.setdefault(x.run.cell_id, []).append(x)
    affected = sorted(c for c, xs in by_cell.items() if any(x.changed(r) for x in xs))
    cells = {c: _cell(by_cell[c], r, deltas) for c in affected}
    counts = _counts(results, r)
    return {
        "name": READING_NAMES[r],
        "fractions": f"{W1 / READINGS[r]}: {FRACTION_COLUMN} / 100, stat {FRACTION_STAT}",
        **counts,
        "by_domain": {d: _counts([x for x in results if x.domain == d], r) for d in DOMAIN_ORDER},
        "affected_cells": affected,
        "cells": cells,
        # results-template.md: T-E5-1 when nothing changes, else T-E5-2 with its clauses
        "template": "T-E5-1" if counts["n_changed"] == 0 else "T-E5-2",
        "clauses": {
            "kept": [c for c in affected if cells[c]["basis"] == "kept"],
            "not_kept": [c for c in affected if cells[c]["basis"] == "proxy"],
            "sweep_only": [c for c in affected if cells[c]["basis"] == "sweep_only"],
        },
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
            cf.val_known, x.stop_changed(r), x.primary_changed(r), changed,
            # the earlier stop's primary is a kept, evaluated checkpoint iff it is primary.pt
            (not x.primary_changed(r)) if changed else None,
            x.val(x.f0.primary_epoch),
            x.val(cf.primary_epoch) if cf.val_known else None,
            x.val(cf.stop_epoch) if cf.val_known else None,
        )
    ]  # fmt: skip


def analyse(root: Path) -> tuple[dict, bytes]:
    """The summary and the ``e5_runs.csv`` bytes. Raises ``MissingInput`` / ``Inconsistent``."""
    runs = arm_s_runs(root)
    inputs: dict = {}
    fractions = {}
    for r, name in READINGS.items():
        path = root / W1 / name
        fractions[r] = read_fractions(path)
        inputs[str(W1 / name)] = sha256_file(path)
    budgets = root / CELL_BUDGETS_REL
    if not budgets.is_file():
        raise MissingInput(f"no {budgets}")
    inputs[str(CELL_BUDGETS_REL)] = sha256_file(budgets)
    results = [analyse_run(root, rid, fractions) for rid in runs]
    run_inputs = {}
    for x in results:
        for name in (TRAIN_LOG, SUMMARY_FILE):
            rel = f"runs/{x.run}/{name}"
            run_inputs[rel] = sha256_file(root / rel)
    inputs["runs"] = run_inputs
    affected = sorted({x.run.cell_id for x in results for r in READINGS if x.changed(r)})
    deltas: dict[str, float | None] = {}
    if affected:
        deltas = read_deltas(root / BENEFIT_REL, affected)
        inputs[str(BENEFIT_REL)] = sha256_file(root / BENEFIT_REL)
    summary = {
        "analysis": "E5",
        "label": LABEL,
        "plan": PLAN,
        "question": "Is Arm S's compute cap too generous? (gap N3)",
        "statistic": (
            "per Arm S run (finals and LR-sweep points), the frozen stop rule (A15 plateau with "
            "its warm-up floor, the compute cap, the hard ceiling; a sweep's truncation at "
            "cap / 4) re-applied to its train_log.csv with cap_S x (1 - f_cell); a run changes "
            "if its stop epoch or its primary checkpoint changes"
        ),
        "script_sha256": sha256_file(Path(__file__)),
        "inputs": inputs,
        "n_runs": len(results),
        "f0": {
            "n_reproduced": len(results),
            "what": "at the recorded cap (f_cell = 0) the replay reproduces every run's recorded "
            "stopped_by, epochs_trained, best_epoch and primary checkpoint",
        },
        "readings": {r: _reading(results, r, deltas) for r in READINGS},
        "units": {
            "delta": "points (benefit.csv)",
            "val_primary, val_earlier": "points: 100 x the mean over the cell's Arm S finals of "
            "the logged val top-1 at their primary checkpoint (recorded / at the earlier stop); "
            "a proxy, not a Δ",
            "e5_runs.csv val_*": "the logged val top-1 fraction",
        },
    }
    table = encode_csv_line(RUN_COLUMNS) + b"".join(
        encode_csv_line(_run_row(x, r)) for r in READINGS for x in results
    )
    return summary, table


def write_outputs(out: Path, summary: dict, table: bytes) -> str:
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(out / RUNS_CSV, table)
    atomic_write_bytes(out / SUMMARY_JSON, canonical_json(summary).encode("utf-8"))
    return write_sha256_manifest([out / RUNS_CSV, out / SUMMARY_JSON], root=out, out=out / DIGEST)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="e5.py",
        description="Exploratory analysis E5 (exploratory-plan.md §6b): Arm S's stop rule "
        "re-applied to its logs with cap_S x (1 - f_cell). " + LABEL + ".",
    )
    ap.add_argument("--root", type=Path, required=True, help="the repository root (read-only)")
    ap.add_argument("--out", type=Path, required=True, help="the output directory")
    args = ap.parse_args(argv)
    try:
        summary, table = analyse(args.root.resolve())
    except MissingInput as e:
        print(f"e5: missing input: {e}", file=sys.stderr)
        return EXIT_MISSING
    except Inconsistent as e:
        print(f"e5: inconsistent input: {e}", file=sys.stderr)
        return EXIT_INCONSISTENT
    digest = write_outputs(args.out, summary, table)
    for r in READINGS:
        rd = summary["readings"][r]
        doms = ", ".join(f"{d} {rd['by_domain'][d]['n_changed']}" for d in DOMAIN_ORDER)
        print(f"e5: {r}: {rd['n_changed']} of {rd['n_runs']} Arm S runs change ({doms}); "
              f"affected cells {rd['affected_cells']}; {rd['template']}")  # fmt: skip
    print(f"e5: wrote {args.out / RUNS_CSV}, {args.out / SUMMARY_JSON}; digest.txt sha256 {digest}")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
