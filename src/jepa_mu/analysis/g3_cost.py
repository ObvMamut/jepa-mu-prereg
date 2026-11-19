"""Gate 3's cost model: P1's measurements turned into per-cell GPU-hours and the two G3 tests
(plan Task 18; digest D G-1 to G-4 = readings RD-D1 to RD-D4, digest C G-13; rulings X1, R12).

Why this module exists. Gate 3 decides how big the grid may be: it passes iff (i) the projected
training matrix is <= 180 GPU-h and (ii) the all-in projection is <= 240 GPU-h (pr:2303-2310). The
inputs are P1's measurements on this laptop: the rates file (``analysis.p1.p1_rates``), the
thermal discount D, the S plateau pilots, the R16 eval-timing pass and the budget ledger. This
module prices one run, one cell and one combination; the walk over L0-A ... L2-C, the TAB ID test
and ``g3.json`` are ``analysis.g3`` (Task 28), which consumes the types here.

Units and clocks (budget.py's D22). Every hour here is the *budget* clock (suspend-excluded wall
time while the run holds the GPU), except ``cap_s_proj_gpu_s``, which is the *cap* clock (CUDA-event
seconds around the training step), because cap_S is defined in it (pr:2024-2032). "Projected" means
measured / D (the 1 h re-bench's late/cold throughput ratio), or A14's late-window epoch for a rate
source long enough to have one (RD-D6, ``analysis.p1.late_window_epoch_s``).

The rate table (``Rates``). One ``RateRow`` per ``(dataset, backbone, arm, micro_batch)`` of the
rates file. Besides the measured epoch it carries the epoch's decomposition into a part that
scales with the train split (``per_step_s x spe``) and a part that does not (validation on the
full val split, the snapshot, the checkpoint), because the SpeechCommands variants need it
(RD-D2), and the CUDA seconds per epoch, because cap_S is projected from them (RD-D1). The rates
file has the decomposition of a shape row but not of a timing row, and has no CUDA seconds at
all, so ``Rates.load`` also reads each source run's ``train_log.csv`` (over R13's steady window,
epochs 6..N, for a timing or smoke row; the single row of a shape run).

The readings implemented here, each as its one recommended reading (X0.2, no switch):

* **RD-D1** (Arm S and cap_S). cap_S_proj = the P run's projected CUDA seconds at its epoch cap
  (conservative: the real cap_S uses plateau GPU-s, which are <= that), converted to wall with
  the S pilot's sum of epoch_wall_s / sum of gpu_s_epoch. An S run costs min(epochs_trained x
  S_epoch_wall/D, cap_S_proj_wall); the b1 S epoch is the pilot's own (its R13 median), the b2/b3
  S epochs come from the shape pass; a censored pilot (anything but a plateau stop, divergence
  included) costs cap_S_proj_wall; an S sweep point costs 0.25 x cap_S_proj_wall.
* **RD-D2** (SC-B, SC-C). Only the step part scales, by the variant's own spe (165, 82 against
  sc35's 331): ``per_step_s x spe + val_s + snap_s + ckpt_s``. Validation stays on the full val
  split at any fraction (pr:2279), and the variants share sc35's tokenization, so the per-step
  rate and the micro-batch carry over.
* **RD-D3** (pre-G3 spend). (i) = matrix + rows 1-3 spent (G2 debugging included); (ii) = (i) +
  projected sweeps + continuations (0 h) + the reserve spent before G3.
* **RD-D4** (rows 13 and 14). Row 14 is 0 h: every projected epoch already contains a snapshot.
  Row 13 is priced per probed checkpoint: extraction scaled from the R16 pass, plus the audit
  views and the attentive deltas; the linear and kNN fits run in the uncharged CPU stage (X1), so
  they are reported (``cpu_fit_h``) and never charged.

Per-cell output (``CellPlan``). G3 publishes these in ``results/cells.csv``, and the phase-gate
projection (``runner.budget.phase_projection``, RD-D8) reads them back as the planned figures, so
they must sum to exactly what G3 tested: the sweeps (``sweep_h``) and row 13 (``row13_h``) are sums
of these columns by construction. The controller's column rulings: a P sweep point is 0.25 x one
P run (05:961); an S sweep point is 0.25 x cap_S_proj_wall (RD-D1); ``planned_eval_ckpt_h`` is the
GPU stage of one probed checkpoint (extraction + audit views); the attentive cost is
``planned_att_h`` on the cell's P seed-0 grid primary.

Planning constants that no P1 run measures (RD-D4 names their sources): the attentive deltas,
A44's 1.5-3.5 GPU-h for the 24 grid cells' P seed-0 primaries, priced at the midpoint; the
retrieval-audit views, digest A's 0.05 h for the 78 P runs. A run of Arm R is priced as one probed
checkpoint; its launch overhead is unmeasured and not in the reading.

The throughput reference (``ref_table``, C G-13) is here too because it is a P1 rate read at G3:
the median ``img_per_s`` the loop logs over epochs >= 6 (R13), or the single row of a shape run.
``analysis.g3`` writes it to ``results/throughput_ref.csv`` (R12); ``runner.throughput`` reads it.
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import MappingProxyType

import yaml

from jepa_mu.analysis.p1 import (
    CONFIG,
    RATE_KINDS,
    SHAPE_STOPS,
    STEADY_FROM_EPOCH,
    SUMMARY,
    TRAIN_LOG,
    VRAM_LIMIT_GIB,
    SPilot,
    _config,
    _read_csv,
    _read_json,
    _read_rates,
    _seconds,
    choose_micro_batch,
)
from jepa_mu.runner.budget import probed_checkpoints, spent_h, tabular_time_cap
from jepa_mu.runner.p1 import MANIFESTS, p_cap, steps_per_epoch
from jepa_mu.runner.plan import BACKBONES, SMOKE_CELL, RunId
from jepa_mu.runner.resolve import CONFIGS, repo_path
from jepa_mu.utils.log import format_cell

RateKey = tuple[str, str, str, int]  # (dataset, backbone, arm, micro_batch), the rates file's key

# RD-D2: the SpeechCommands subsample variants are projected from sc35's measurements.
SC_SOURCE = "sc35"
SC_VARIANTS: Mapping[str, str] = MappingProxyType({"sc35b": SC_SOURCE, "sc35c": SC_SOURCE})

# Seeds per (cell, arm), the 3/5/3 floors (05:1064): Arm P 3, Arm S 5, Arm R 3; anchors Arm P only.
P_SEEDS = (0, 1, 2)
S_SEEDS = (0, 1, 2, 3, 4)
R_SEEDS = (0, 1, 2)
SWEEP_FRACTION = 0.25  # a sweep point runs a quarter of the final's horizon (pr:2039; 05:961)
SWEEP_POINTS = (2, 3)  # the 3-point grid, or the 2-point one when G3 selects it (pr:2036)
# Seed 0's fixed-horizon continuation runs to the cap, and Arm P is already projected at its cap
# (pr:2265), so the continuation adds nothing on top (A27, pr:2291-2293).
CONTINUATIONS_H = 0.0
# RD-D4, row 14 (ED row 14, mediator logging, 3.0 h as planned).
ROW14_REASON = (
    "mediator snapshots counted inside measured epochs: every projected epoch already charges "
    "one snapshot (the shape projection, analysis/p1.py), so a separate row 14 would double-count"
)
# RD-D4, row 13. The fits scale from the R16 pass on cifar100 (45,000 train rows).
FITS_REF_N_TRAIN = 45_000
ATTENTIVE_H = (1.5, 3.5)  # A44: the attentive deltas, GPU-h for the 24 grid cells (216 fits)
ATTENTIVE_MID_H = sum(ATTENTIVE_H) / 2
ATTENTIVE_CELLS = 24
AUDIT_H = 0.05  # digest A section 7: the audit views of the 78 P runs (24 x 3 + 6 anchor runs)
AUDIT_P_RUNS = 78
_REF_DATASET, _REF_BACKBONE = SMOKE_CELL.split("__")  # R16 times the smoke pair: cifar100 b1 jepa

REF_COLUMNS = ("slot", "backbone", "arm", "micro_batch", "img_per_s", "n_epochs", "source")

_STEADY_COLS = ("epoch", "epoch_wall_s", "gpu_s_epoch", "t_train_s", "t_other_s")


@cache
def _spe(slug: str) -> int:
    return steps_per_epoch(slug)


def _positive(v: object, where: str) -> float:
    x = float(v)  # type: ignore[arg-type]
    if not (math.isfinite(x) and x > 0):
        raise ValueError(f"{where}: {v!r} is not a positive finite number")
    return x


# --------------------------------------------------------------------------- RD-D2


def sc_variant_epoch_s(
    per_step_s: float, spe: int, val_s: float, snap_s: float, ckpt_s: float
) -> float:
    """RD-D2 (b): one full-protocol epoch of ``spe`` steps, the shape pass's decomposition
    (analysis/p1.py ``shape_rate``). Only the step part depends on the train split's size."""
    return per_step_s * spe + val_s + snap_s + ckpt_s


# --------------------------------------------------------------------------- rates


@dataclass(frozen=True)
class RateRow:
    """One measured rate, in seconds per epoch.

    ``epoch_s`` is the measured full-protocol epoch (R13's steady median for a timing or smoke
    row, the shape projection for a shape row); ``proj_epoch_s`` its projection (``epoch_s / D``,
    or A14's late-window epoch, RD-D6). ``cuda_epoch_s`` is the measured CUDA-event seconds of
    one epoch's steps. ``per_step_s x spe + val_s + snap_s + ckpt_s == epoch_s``: for a shape row
    these are ``shape_rate``'s parts; a timing row has no such parts in the rates file, so its
    ``per_step_s`` is the steady median of ``(t_train_s + t_other_s) / spe`` and ``val_s`` holds
    the rest of the steady epoch (validation, plus whatever snapshot or checkpoint the median
    epoch carries: usually none), ``snap_s = ckpt_s = 0``."""

    kind: str
    spe: int
    epoch_s: float
    proj_epoch_s: float
    cuda_epoch_s: float
    per_step_s: float
    val_s: float
    snap_s: float
    ckpt_s: float
    peak_vram_bytes: int | None

    def __post_init__(self) -> None:
        if self.kind not in RATE_KINDS:
            raise ValueError(f"rate kind {self.kind!r} is not one of {RATE_KINDS}")
        if isinstance(self.spe, bool) or not isinstance(self.spe, int) or self.spe <= 0:
            raise ValueError(f"spe must be a positive int, got {self.spe!r}")
        for name in ("epoch_s", "proj_epoch_s"):
            _positive(getattr(self, name), name)
        for name in ("cuda_epoch_s", "per_step_s", "val_s", "snap_s", "ckpt_s"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v >= 0):
                raise ValueError(f"{name} must be finite and >= 0, got {v!r}")
        parts = sc_variant_epoch_s(self.per_step_s, self.spe, self.val_s, self.snap_s, self.ckpt_s)
        if not math.isclose(parts, self.epoch_s, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"the parts sum to {parts!r} s, not the epoch's {self.epoch_s!r} s")

    @property
    def factor(self) -> float:
        """Projected / measured: 1/D, or A14's late window over the steady epoch."""
        return self.proj_epoch_s / self.epoch_s


def _a14_epoch(
    key: RateKey, run_ids: Sequence[str], a14: Mapping[str, float | None]
) -> float | None:
    """RD-D6 for one timing/smoke row: the median of its runs' late-window epochs (the smoke
    pair pools, as ``late_window_epoch_s`` pools qualifying attempts), or ``None`` for / D."""
    missing = [r for r in run_ids if r not in a14]
    if missing:
        raise ValueError(
            f"a14 has no entry for {missing} (rates key {key}): pass "
            "analysis.p1.late_window_epoch_s of every timing and smoke run, None when it does "
            "not qualify (RD-D6)"
        )
    late = [_positive(a14[r], f"a14[{r!r}]") for r in run_ids if a14[r] is not None]
    return statistics.median(late) if late else None


@dataclass(frozen=True)
class Rates:
    """P1's rates at thermal discount ``d``, keyed ``(dataset, backbone, arm, micro_batch)``.
    Every lookup takes ``(dataset, backbone, arm)`` at the micro-batch A21 fixes for it, so a
    cell's sweep and seeds share one; ``sc35b``/``sc35c`` read ``sc35``'s rows (RD-D2)."""

    d: float
    rows: Mapping[RateKey, RateRow]

    def __post_init__(self) -> None:
        if not (math.isfinite(self.d) and 0 < self.d <= 1):
            raise ValueError(f"D must be in (0, 1], got {self.d!r}")
        object.__setattr__(self, "rows", MappingProxyType(dict(self.rows)))

    @classmethod
    def load(
        cls, rates_csv: Path, d: float, a14: Mapping[str, float | None], runs_root: Path
    ) -> Rates:
        """Read ``p1_rates.csv`` and, for what it lacks, each row's source runs under
        ``runs_root``: the CUDA seconds per epoch (all rows) and the step/rest split of a timing
        or smoke row. ``a14`` maps every timing and smoke run id to its
        ``late_window_epoch_s`` (``None`` when it does not qualify); a run missing from it
        raises, so a forgotten A14 measurement is never a silent / D."""
        rates_csv, runs_root = repo_path(rates_csv), repo_path(runs_root)
        rows: dict[RateKey, RateRow] = {}
        for r in _read_rates(rates_csv):
            key = (r["dataset"], r["backbone"], r["arm"], int(r["micro_batch"]))
            if r["epoch_s"] == "":
                raise ValueError(f"{rates_csv}: {key} has no epoch time (no steady state, R13)")
            ids, kind = r["run_ids"].split(";"), r["kind"]
            epoch, spe = float(r["epoch_s"]), int(r["spe"])
            if kind == "shape":
                log = _read_csv(runs_root / ids[0] / TRAIN_LOG, ("step", "gpu_s_epoch"))
                if len(log) != 1:
                    raise ValueError(f"{ids[0]}: a shape run logs one epoch row, found {len(log)}")
                cuda = _seconds(log[0], "gpu_s_epoch", ids[0]) / int(log[0]["step"]) * spe
                parts = tuple(float(r[c]) for c in ("per_step_s", "val_s", "snap_s", "ckpt_s"))
                proj = epoch / d  # A14 never applies to the 2-min shape runs (RD-D6)
            else:
                steady = [
                    (rid, row)
                    for rid in ids
                    for row in _read_csv(runs_root / rid / TRAIN_LOG, _STEADY_COLS)
                    if int(row["epoch"]) >= STEADY_FROM_EPOCH
                ]
                if not steady:
                    raise ValueError(f"{key}: no epoch >= {STEADY_FROM_EPOCH} in {ids} (R13)")
                step = statistics.median(
                    (_seconds(row, "t_train_s", rid) + _seconds(row, "t_other_s", rid)) / spe
                    for rid, row in steady
                )
                cuda = statistics.median(_seconds(row, "gpu_s_epoch", rid) for rid, row in steady)
                # max(): median(x / spe) * spe can exceed median(x) by an ulp; a real excess
                # fails RateRow's parts check instead.
                parts = (step, max(0.0, epoch - step * spe), 0.0, 0.0)
                late = _a14_epoch(key, ids, a14)
                proj = late if late is not None else epoch / d
            peak = int(r["peak_vram_bytes"]) if r["peak_vram_bytes"] != "" else None
            rows[key] = RateRow(kind, spe, epoch, proj, cuda, *parts, peak)
        return cls(d=d, rows=rows)

    def micro_batch(self, dataset: str, backbone: str, arm: str) -> int | None:
        """A21: the largest micro-batch whose measured peak is within 3.3 GiB, or the only row
        when no peak was measured (the CPU); ``None`` when none fits."""
        src = SC_VARIANTS.get(dataset, dataset)
        rows = {
            mb: r for (ds, b, a, mb), r in self.rows.items() if (ds, b, a) == (src, backbone, arm)
        }
        if not rows:
            raise ValueError(f"no P1 rate for {(src, backbone, arm)}")
        known = {mb: r.peak_vram_bytes for mb, r in rows.items() if r.peak_vram_bytes is not None}
        if not known and len(rows) == 1:
            return next(iter(rows))
        if len(known) != len(rows):
            raise ValueError(
                f"{(src, backbone, arm)}: {len(rows)} micro-batches, peak VRAM known for "
                f"{len(known)}; cannot choose"
            )
        return choose_micro_batch(known)

    def row(self, dataset: str, backbone: str, arm: str) -> RateRow:
        """The row at the chosen micro-batch (of ``sc35`` for a variant)."""
        mb = self.micro_batch(dataset, backbone, arm)
        if mb is None:
            raise ValueError(
                f"{(dataset, backbone, arm)}: no micro-batch within {VRAM_LIMIT_GIB} GiB; the "
                "P1 fallback (`gen_configs --phase p1mb --retry RUN_ID:N`, X6) must run first"
            )
        return self.rows[(SC_VARIANTS.get(dataset, dataset), backbone, arm, mb)]

    def epoch_s(self, dataset: str, backbone: str, arm: str) -> float:
        """The projected full-protocol epoch (wall s). RD-D2 for a variant: the step part at the
        variant's spe, the rest unchanged, then the source row's projection factor."""
        r = self.row(dataset, backbone, arm)
        if dataset not in SC_VARIANTS:
            return r.proj_epoch_s
        raw = sc_variant_epoch_s(r.per_step_s, _spe(dataset), r.val_s, r.snap_s, r.ckpt_s)
        return raw * r.factor

    def cuda_epoch_s(self, dataset: str, backbone: str, arm: str) -> float:
        """The projected CUDA seconds of one epoch: the clock brackets the steps only, so a
        variant scales by its spe exactly."""
        r = self.row(dataset, backbone, arm)
        steps = _spe(dataset) / r.spe if dataset in SC_VARIANTS else 1.0
        return r.cuda_epoch_s * steps * r.factor

    def tab_cap(self, slot: str) -> int | None:
        """The tabular time-cap (pr:1970): ``budget.tabular_time_cap`` over the three families'
        measured Arm P epochs at their micro-batch, as ``analysis.p1.tabular_caps`` computes it;
        ``None`` (< 50 epochs) is infeasible."""
        return tabular_time_cap({b: self.row(slot, b, "jepa").epoch_s for b in BACKBONES}, self.d)


# --------------------------------------------------------------------------- cells


@dataclass(frozen=True)
class Cell:
    """One cell of a combination: a grid cell (P, S and R runs) or an anchor (P only). The split
    sizes are the manifest's; row 13 scales extraction and the fits by them."""

    cell_id: str
    dataset: str
    backbone: str
    domain: str
    n_train: int
    n_val: int
    n_test: int

    @property
    def is_anchor(self) -> bool:
        return self.domain == "anchor"

    @classmethod
    def of(cls, cell_id: str) -> Cell:
        """From ``configs/datasets/{slug}.yaml`` (the domain) and ``data/manifests/{slug}.json``
        (the split counts)."""
        dataset, sep, backbone = cell_id.partition("__")
        if not (sep and dataset and backbone in BACKBONES):
            raise ValueError(f"not a cell id ({{dataset}}__b{{1,2,3}}): {cell_id!r}")
        layer = yaml.safe_load(repo_path(CONFIGS / "datasets" / f"{dataset}.yaml").read_text())
        manifest = repo_path(MANIFESTS / f"{dataset}.json").read_text(encoding="utf-8")
        counts = json.loads(manifest)["split_counts"]
        return cls(
            cell_id,
            dataset,
            backbone,
            layer["dataset"]["domain"],
            counts["train"],
            counts["val"],
            counts["test"],
        )


def n_probed(cell: Cell) -> int:
    """Probed checkpoints of the cell's finals and Arm R runs (D T-15: 12 per grid cell, 4 per
    anchor), counted by ``budget.probed_checkpoints`` itself so the phase gate charges the same
    set. The phase in the run ids is a placeholder: the count does not depend on it."""
    runs = [RunId("p2", cell.dataset, cell.backbone, "jepa", s) for s in P_SEEDS]
    if not cell.is_anchor:
        runs += [RunId("p2", cell.dataset, cell.backbone, "sup", s) for s in S_SEEDS]
        runs += [RunId("p2", cell.dataset, cell.backbone, "rand", s) for s in R_SEEDS]
    return sum(map(probed_checkpoints, runs))


def p_epochs(rates: Rates, cell: Cell) -> int:
    """The epoch cap a cell's Arm P runs are projected at (pr:2265): the planned cap (TS 300,
    AudioMNIST 100, SC 80, anchor 200), or the tabular time-cap; an infeasible one raises."""
    cap = p_cap(cell.dataset, cell.domain) if cell.domain != "tab" else rates.tab_cap(cell.dataset)
    if cap is None:
        raise ValueError(f"{cell.cell_id}: the tabular time-cap is below 50 epochs: infeasible")
    return cap


# --------------------------------------------------------------------------- runs (RD-D1)


def p_run_h(rates: Rates, cell: Cell, epochs: int) -> float:
    """One Arm P run of ``epochs`` projected full-protocol epochs (validation, snapshots and
    checkpoints included), in GPU-h."""
    return epochs * rates.epoch_s(cell.dataset, cell.backbone, "jepa") / 3600


def cap_s_proj_gpu_s(rates: Rates, cell: Cell, cap_p: int) -> float:
    """RD-D1: cap_S_proj, the P run's projected CUDA seconds at its epoch cap ``cap_p``."""
    return cap_p * rates.cuda_epoch_s(cell.dataset, cell.backbone, "jepa")


def _check_pilot(cell: Cell, pilot: SPilot) -> None:
    slot = SC_VARIANTS.get(cell.dataset, cell.dataset)
    if pilot.slot != slot:
        raise ValueError(f"{cell.cell_id} is projected from the {slot} pilot, not {pilot.slot}'s")


def cap_s_proj_wall_h(rates: Rates, cell: Cell, pilot: SPilot, cap_p: int) -> float:
    """RD-D1: cap_S_proj_wall, cap_S_proj converted to the budget clock with the S pilot's
    sum of epoch_wall_s / sum of gpu_s_epoch, in GPU-h."""
    _check_pilot(cell, pilot)
    ratio = pilot.wall_per_cuda
    if not (math.isfinite(ratio) and ratio > 0):
        raise ValueError(
            f"{pilot.slot}: the S pilot logged no usable epoch, so there is no wall/cuda ratio "
            f"to convert cap_S with (RD-D1, G-19): {ratio!r}"
        )
    return cap_s_proj_gpu_s(rates, cell, cap_p) * ratio / 3600


def _s_epoch_wall_s(rates: Rates, cell: Cell, pilot: SPilot) -> float:
    """RD-D1's S_epoch_wall(dataset, family)/D. b1: the pilot's R13 median epoch / D (RD-D2 for a
    variant, from the b1 S shape pass's decomposition); b2/b3: the S shape pass."""
    if cell.backbone != "b1":
        return rates.epoch_s(cell.dataset, cell.backbone, "sup")
    steady = pilot.epoch_wall_s[STEADY_FROM_EPOCH - 1 :]
    if not steady:
        raise ValueError(f"{pilot.slot}: a plateau pilot with no epoch >= {STEADY_FROM_EPOCH}")
    epoch = statistics.median(steady) / rates.d
    if cell.dataset in SC_VARIANTS:
        src = SC_VARIANTS[cell.dataset]
        epoch *= rates.epoch_s(cell.dataset, "b1", "sup") / rates.epoch_s(src, "b1", "sup")
    return epoch


def s_run_h(rates: Rates, cell: Cell, pilot: SPilot, cap_p: int) -> float:
    """RD-D1: one Arm S run, min(epochs_trained x S_epoch_wall/D, cap_S_proj_wall), with the
    pilot's stop epoch because that is what a run pays; a censored pilot costs cap_S_proj_wall."""
    cap_wall = cap_s_proj_wall_h(rates, cell, pilot, cap_p)
    if pilot.censored:
        return cap_wall
    return min(pilot.epochs_trained * _s_epoch_wall_s(rates, cell, pilot) / 3600, cap_wall)


# --------------------------------------------------------------------------- row 13 (RD-D4)


def _eval_inputs(eval_timing: Mapping) -> tuple[float, float]:
    """``(extract_s, probe_fits_s)`` of the R16 pass (``results/p1/eval_timing.json``): the
    train-split extraction and the 9 CPU fits, each the median over the timed smoke runs."""
    if eval_timing.get("dataset") != _REF_DATASET:
        raise ValueError(f"eval timing is on {eval_timing.get('dataset')!r}, not {_REF_DATASET}")
    if eval_timing.get("n_train") != FITS_REF_N_TRAIN:
        raise ValueError(
            f"eval timing n_train {eval_timing.get('n_train')!r}: RD-D4 scales the fits by "
            f"n_train/{FITS_REF_N_TRAIN} of the R16 pass"
        )
    runs = list(eval_timing["runs"].values())
    if not runs:
        raise ValueError("eval timing has no timed run")
    ext = statistics.median(_positive(r["extract_train_s"], "extract_train_s") for r in runs)
    fits = statistics.median(_positive(r["probe_fits_s"], "probe_fits_s") for r in runs)
    return ext, fits


def _eval_terms(rates: Rates, cell: Cell, ext_s: float, fits_s: float) -> tuple[float, ...]:
    """RD-D4 per cell: ``(planned_eval_ckpt_h, cpu_fit_h, planned_att_h)``.

    * Extraction of one probed checkpoint = extract_s / the CIFAR b1 jepa epoch x the cell's
      Arm P epoch x (n_train + n_val + n_test) / n_train: the R16 pass times one train split, and
      a forward pass costs in proportion to an epoch of the same backbone and data. Both epochs
      are projected (the R16 pass ran on the hot machine, right after the smoke pair).
    * The audit views (AUDIT_H over the 78 P runs) are spread over the cell's probed checkpoints,
      so n_probed x planned_eval_ckpt_h carries exactly the cell's 3 P runs' share.
    * The fits = probe_fits_s x n_train / 45,000 per checkpoint, CPU, uncharged (X1).
    * The attentive delta: A44's midpoint over its 24 grid cells, on the cell's P seed-0 grid
      primary; anchors take none."""
    n = n_probed(cell)
    ref = rates.epoch_s(_REF_DATASET, _REF_BACKBONE, "jepa")
    epoch = rates.epoch_s(cell.dataset, cell.backbone, "jepa")
    splits = (cell.n_train + cell.n_val + cell.n_test) / cell.n_train
    extraction_h = ext_s / ref * epoch * splits / 3600
    audit_h = len(P_SEEDS) * AUDIT_H / AUDIT_P_RUNS / n
    fit_h = n * fits_s * cell.n_train / FITS_REF_N_TRAIN / 3600
    att_h = 0.0 if cell.is_anchor else ATTENTIVE_MID_H / ATTENTIVE_CELLS
    return extraction_h + audit_h, fit_h, att_h


def row13_h(rates: Rates, cells: Sequence[Cell], eval_timing: Mapping) -> float:
    """RD-D4, charged row 13: the GPU stage of every probed checkpoint plus the attentive deltas.
    The CPU fits are not in it (X1); ``CellPlan.cpu_fit_h`` reports them."""
    ext, fits = _eval_inputs(eval_timing)
    total = 0.0
    for cell in cells:
        eval_h, _, att_h = _eval_terms(rates, cell, ext, fits)
        total += n_probed(cell) * eval_h + att_h
    return total


def row14_h() -> tuple[float, str]:
    """RD-D4: row 14 is 0 h, with the reason recorded."""
    return 0.0, ROW14_REASON


# --------------------------------------------------------------------------- per cell


@dataclass(frozen=True)
class CellPlan:
    """The per-cell figures G3 publishes in ``cells.csv`` (05:1031-1033), in GPU-h.

    ``planned_gpu_h_P``/``_S`` are one final run of each arm (an anchor has no S: 0).
    ``planned_sweep_point_h_P`` = 0.25 x one P run (05:961); ``planned_sweep_point_h_S`` =
    0.25 x cap_S_proj_wall (RD-D1; pr:2041, no plateau stop inside a sweep); anchors run no sweep.
    ``planned_eval_ckpt_h`` is the GPU stage of one probed checkpoint (extraction + audit views);
    ``cpu_fit_h`` is the cell's linear-fit time, reported only and never charged (X1), and not a
    ``cells.csv`` column; ``planned_att_h`` is the attentive delta on the P seed-0 grid primary."""

    cell_id: str
    planned_gpu_h_P: float
    planned_gpu_h_S: float
    planned_sweep_point_h_P: float
    planned_sweep_point_h_S: float
    planned_eval_ckpt_h: float
    cpu_fit_h: float
    planned_att_h: float


def _pilot_for(pilots: Mapping[str, SPilot], cell: Cell) -> SPilot:
    slot = SC_VARIANTS.get(cell.dataset, cell.dataset)
    try:
        return pilots[slot]
    except KeyError:
        raise ValueError(f"{cell.cell_id}: no S pilot for slot {slot!r}") from None


def cell_plans(
    rates: Rates, cells: Sequence[Cell], pilots: Mapping[str, SPilot], eval_timing: Mapping
) -> tuple[CellPlan, ...]:
    """One ``CellPlan`` per cell, in order. ``pilots`` maps a slot to its S pilot
    (``analysis.p1.s_pilot_summary``); an SC variant uses sc35's, an anchor none."""
    ids = [c.cell_id for c in cells]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate cells: {ids}")
    ext, fits = _eval_inputs(eval_timing)
    plans = []
    for cell in cells:
        cap = p_epochs(rates, cell)
        p = p_run_h(rates, cell, cap)
        eval_h, fit_h, att_h = _eval_terms(rates, cell, ext, fits)
        if cell.is_anchor:
            s = sweep_p = sweep_s = 0.0
        else:
            pilot = _pilot_for(pilots, cell)
            s = s_run_h(rates, cell, pilot, cap)
            sweep_p = SWEEP_FRACTION * p
            sweep_s = SWEEP_FRACTION * cap_s_proj_wall_h(rates, cell, pilot, cap)  # RD-D1
        plans.append(CellPlan(cell.cell_id, p, s, sweep_p, sweep_s, eval_h, fit_h, att_h))
    return tuple(plans)


def sweep_h(cells: Sequence[CellPlan], points: int) -> float:
    """The LR sweeps: ``points`` per (cell, arm), each a sweep point of the cell's plan."""
    if points not in SWEEP_POINTS:
        raise ValueError(f"sweep points must be one of {SWEEP_POINTS}, got {points!r}")
    return sum(points * (p.planned_sweep_point_h_P + p.planned_sweep_point_h_S) for p in cells)


# --------------------------------------------------------------------------- combinations


@dataclass(frozen=True)
class Combo:
    """One G3 combination (``L0-A`` ... ``L2-C``): the cells it trains (grid cells and anchors,
    after any SC choice, TAB swap or L1 drop) and its sweep points (3, or 2 under the 25 h rule
    or at L2). ``analysis.g3`` builds them."""

    name: str
    cells: tuple[Cell, ...]
    points: int

    def __post_init__(self) -> None:
        if self.points not in SWEEP_POINTS:
            raise ValueError(f"{self.name}: sweep points {self.points!r} not in {SWEEP_POINTS}")
        if not self.cells:
            raise ValueError(f"{self.name}: no cells")


def matrix_h(
    combo: Combo, rates: Rates, pilots: Mapping[str, SPilot], eval_timing: Mapping
) -> float:
    """The projected training matrix of ``combo`` (ED rows 4-14; rows 1-3 are spent, ``test_i``):
    3 P runs and 5 S runs per grid cell, 3 P runs per anchor, row 13 and row 14 (RD-D4)."""
    plans = cell_plans(rates, combo.cells, pilots, eval_timing)
    train = sum(len(P_SEEDS) * p.planned_gpu_h_P + len(S_SEEDS) * p.planned_gpu_h_S for p in plans)
    return train + row13_h(rates, combo.cells, eval_timing) + row14_h()[0]


def test_i(budget_csv: Path, matrix: float) -> float:
    """RD-D3, test (i): the matrix plus rows 1-3 spent (P1, the G2 pair and its debugging, the
    re-bench), each prefix ending in "/" so row10-row13 never match."""
    return matrix + sum(spent_h(budget_csv, p) for p in ("row1/", "row2/", "row3/"))


def allin_h(
    combo: Combo,
    rates: Rates,
    pilots: Mapping[str, SPilot],
    eval_timing: Mapping,
    budget_csv: Path,
) -> float:
    """(i) plus the projected sweeps and the continuations (0 h); ``test_ii`` adds the pre-G3
    reserve spend (RD-D3)."""
    plans = cell_plans(rates, combo.cells, pilots, eval_timing)
    matrix = matrix_h(combo, rates, pilots, eval_timing)
    return test_i(budget_csv, matrix) + sweep_h(plans, combo.points) + CONTINUATIONS_H


def test_ii(budget_csv: Path, allin: float) -> float:
    """RD-D3, test (ii): ``allin_h`` plus every GPU-h of reserve spent before G3 (phase smoke,
    lost work, re-executions), so none spent before G3 escapes (ii) (pr:2309-2310)."""
    return allin + spent_h(budget_csv, "reserve/")


# --------------------------------------------------------------------------- C G-13


def _img(row: Mapping[str, str], where: str) -> float:
    return _positive(row["img_per_s"] if row["img_per_s"] != "" else "nan", f"{where} img_per_s")


def ref_table(runs_root: Path) -> list[dict[str, str]]:
    """The throughput reference (C G-13) from the P1 runs under ``runs_root``: per rates key, the
    median ``img_per_s`` over epochs >= 6 of a timing run (the smoke pair pooled), or the single
    row of a shape run; ``sc35b``/``sc35c`` copy sc35's rows. Rows are ``REF_COLUMNS`` strings,
    sorted by key. The selection is ``p1_rates``': finished P1 timing, smoke and shape runs."""
    runs_root = repo_path(runs_root)
    groups: dict[RateKey, list[tuple[Path, str]]] = {}
    for run_dir in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        if not (run_dir / CONFIG).is_file() or not (run_dir / SUMMARY).is_file():
            continue
        cfg = _config(run_dir)
        if cfg.run.phase != "p1" or cfg.run.kind not in RATE_KINDS:
            continue
        if (
            cfg.run.kind == "shape"
            and _read_json(run_dir / SUMMARY)["stopped_by"] not in SHAPE_STOPS
        ):
            continue
        key = (cfg.run.dataset, cfg.run.backbone, cfg.run.arm, cfg.trainer.micro_batch)
        groups.setdefault(key, []).append((run_dir, cfg.run.kind))
    out = []
    for key, members in sorted(groups.items()):
        kinds = {k for _, k in members}
        if len(kinds) != 1 or (len(members) > 1 and kinds != {"smoke"}):
            raise ValueError(f"rates key {key}: measured by {[d.name for d, _ in members]}")
        if kinds == {"shape"}:
            [(d, _)] = members
            log = _read_csv(d / TRAIN_LOG, ("img_per_s",))
            if len(log) != 1:
                raise ValueError(f"{d.name}: a shape run logs one epoch row, found {len(log)}")
            values, source = [_img(log[0], d.name)], "shape"
        else:
            values = [
                _img(row, d.name)
                for d, _ in members
                for row in _read_csv(d / TRAIN_LOG, ("epoch", "img_per_s"))
                if int(row["epoch"]) >= STEADY_FROM_EPOCH
            ]
            if not values:
                raise ValueError(f"{key}: no epoch >= {STEADY_FROM_EPOCH} (R13)")
            source = "timing"
        cells = (*key, statistics.median(values), len(values), source)
        out.append(dict(zip(REF_COLUMNS, map(format_cell, cells), strict=True)))
    variants = [{**r, "slot": v} for r in out if r["slot"] == SC_SOURCE for v in SC_VARIANTS]
    return sorted(
        out + variants, key=lambda r: (r["slot"], r["backbone"], r["arm"], int(r["micro_batch"]))
    )
