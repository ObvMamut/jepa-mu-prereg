"""Scenario H of the closure register, embedded for the G3 cost tests (plan Task 18).

Scenario H is the closure register's central planning case (§4.3,
``docs/superpowers/phase2-prep/closure-register.md``): ``corrected(...)`` with ``CENTRAL`` and
``tab_timecap=True``. As filed it gives **L0-B 175.125 / 201.79** (matrix (i) / all-in (ii)). The
session scripts that computed it live on a tmpfs, so no test may depend on them; this file carries
four things instead:

1. **The inputs**, verbatim from the closure script: the ED §6 rows (GPU-h), the validation
   overheads, the corrected row 13, the P1 additions; plus the two per-child overheads the filed
   arithmetic never had (``LAUNCH_S``, ``LOAD_S``; how each was chosen is at its definition).
2. **The filed arithmetic, ported** for scenario H only (``mB = 1``, Arm S "planned", the tabular
   time-cap): ``matrix_filed``, ``p_perrun_sum`` and ``sweep_filed``. They reproduce the filed
   numbers, so the port is pinned.
3. **The same scenario as the G3 cost model's inputs** (``model_inputs``): a ``Rates`` table,
   the cells, the S pilots, an ``eval_timing.json`` document and the P1 ledger rows, built so that
   every P and S run costs exactly what scenario H says it costs.
4. **The oracle** (``train_model``, ``row13_model``, ``sweep_model``): what the model must give
   on those inputs once the frozen readings and the controller's rulings are applied, stated in
   the scenario's own terms (ED rows, overheads, spe, the manifests' split counts) and computed
   without ``analysis.g3_cost``, so a test comparing the two checks the model against an
   independent derivation. The plan rule's digest figures predate RD-D1 to RD-D4 and are
   superseded for scenario H (controller, fix round 1); the readings move the filed numbers on
   purpose, term by term:

   * RD-D4: row 14 is 0 h (filed 3.0); row 13 is its components, extraction 1.0 h + attentive
     2.5 h (the midpoint of A44's 1.5-3.5 h) + audit 0.05 h = 3.55 h (filed 3.6, the rounded
     midpoint of A61's 2.6-4.6 h), plus ``load_s`` per probed checkpoint (R-T18d) and one launch
     per Arm R child (R-T18c).
   * RD-D2: SC-B/C scale only the step part, by the spe ratio (165/331, 82/331), and keep the
     full validation; the filed model scaled the whole SC row by 0.5 / 0.25.
   * R-T18a: a P sweep point is the sweep run's own cost, ceil(cap/4) epochs with no per-epoch
     validation (02:512) plus one truncation extraction of train + val; an S sweep point is
     0.25 x cap_S_proj_wall (RD-D1, literally), i.e. the P run's CUDA seconds x the S pilot's
     wall/cuda, rescaled to the variant for SC-B/C (R-T18b). The filed sweep used the bare ED P
     row for both arms (f = 1).
   * R-T18c: one launch per child, every final, anchor run, sweep point and Arm R run.

Every number in part 3 is planning arithmetic, D = 1 (the scenario's rates are already
projected), micro-batch 256, no VRAM peak (one row per key, as on the CPU).
"""

import json
import math
from collections.abc import Mapping
from pathlib import Path

from fixtures.p1_runs import MUHI, MULO

from jepa_mu.analysis.g3_cost import Cell, Combo, RateRow, Rates
from jepa_mu.analysis.p1 import SPilot
from jepa_mu.runner.budget import charge
from jepa_mu.runner.p1 import MANIFESTS, steps_per_epoch
from jepa_mu.runner.resolve import repo_path

# --------------------------------------------------------------------------- 1. inputs (GPU-h)

FIXED_P1 = 10.4  # ED rows 1-3
P1_ADD = 5.2  # P1 additions under Q7 option 1 (timing validation 1.2, shape pass 1.8, S pilots 2.2)
ANCHOR = 30.0  # row 12: b1 15 + b3 15
ROW13 = 3.6  # corrected row 13, central (2.6-4.6; linear/kNN on the CPU)
ROW14 = 3.0  # mediator logging
TS_P, TS_S = 9.5, 4.5  # rows 4-5
AU_P, AU_S = 11.0, 4.5  # rows 6-7
SC_P, SC_S = 33.0, 12.0  # rows 8-9 at SC-A
TAB_P, TAB_S = 43.0, 11.0  # rows 10-11 under the time-cap, 3 slots
SCFRAC = {"A": 1.0, "B": 0.5, "C": 0.25}
R_VAL, R_AU, S_VAL = 0.21, 0.375, 0.04  # CENTRAL: P validation (AudioMNIST apart), S validation
F_CAP = 1.0  # Arm S's share of cap_S in the filed sweep formula

# The model's row-13 components (closure register A61, A44; digest A section 7).
EXTRACTION_H = 1.0  # "extraction ~ 1 h" over the L0 probed checkpoints
ATTENTIVE_MID_H = 2.5  # A44's 1.5-3.5 GPU-h, midpoint
AUDIT_TOTAL_H = 0.05  # "retrieval ~ 0.05 h"
PROBE_FITS_S = 36.6  # 9 CPU fits at cifar100 (D G-4's synthetic 0.61 min); reported, never charged

# R-T18c: the per-child launch overhead (P1 measures it as the median of fresh attempts' wall_s
# minus their epochs). Chosen here as digest A section 5's only figure for it: Arm R's 72
# eval-only launches cost "plausibly 0.3-1.2 h" in total; the midpoint 0.75 h / 72 = 37.5 s.
LAUNCH_S = 37.5
# R-T18d: eval_timing's load_s (encoder build + checkpoint load + device move). Chosen as 1.0 s:
# the encoders have at most 367,204 parameters (RD-A7), so a local checkpoint loads and moves in
# about a second; P1's R16 pass measures the real value.
LOAD_S = 1.0

# --------------------------------------------------------------------------- 2. filed arithmetic


def _tab_rows(slots: int) -> tuple[float, float]:
    return (TAB_P, TAB_S) if slots == 3 else (TAB_P * 2 / 3, TAB_S * 2 / 3)


def matrix_filed(sc: str, slots: int = 3) -> float:
    """``corrected(...)[0]`` at scenario H (mB = 1, s_mode planned, tabular time-cap)."""
    fr = SCFRAC[sc]
    tp, tsup = _tab_rows(slots)
    p_rows = TS_P + AU_P + SC_P * fr + tp
    val = R_VAL * (TS_P + SC_P * fr + ANCHOR) + R_AU * AU_P  # the time-cap holds tab's validation
    s_tot = TS_S + AU_S + SC_S * fr + tsup
    return (FIXED_P1 + P1_ADD) + p_rows + ANCHOR + val + s_tot * (1 + S_VAL) + ROW13 + ROW14


def p_perrun_sum(sc: str, slots: int = 3) -> float:
    """Sum over grid cells of one Arm P run (the filed sweep base, 02 section 4.2)."""
    return TS_P / 27 * 9 + AU_P / 9 * 3 + SC_P / 9 * 3 * SCFRAC[sc] + _tab_rows(slots)[0] / 3


def sweep_filed(sc: str, points: int, slots: int = 3) -> float:
    return points * 0.25 * p_perrun_sum(sc, slots) * (1 + F_CAP)


# --------------------------------------------------------------------------- 3. the model's inputs

SC_SLUG = {"A": "sc35", "B": "sc35b", "C": "sc35c"}
TS_SLOTS = ("forda", "elecdev", "pendigits")
TAB_SLOTS = ("adult", "helena", "jannis")
BACKBONES = ("b1", "b2", "b3")
ANCHOR_CELLS = ("cifar100__b1", "cifar100__b3")
MB = 256
PILOT_EPOCHS = 100  # any plateau epoch works: S run = epochs x S epoch is pinned to the row
TAB_CAP = 160  # floor(5760 / e) = 160 for e = TAB_P/27 h / 160 epochs, so the P run is TAB_P/27
CAPS = {"ts": 300, "audiomnist": 100, "sc": 80, "anchor": 200, "tab": TAB_CAP}
LEDGER_H = (("row1/timing", 11.2), ("row2/smoke-pair", 3.4), ("row3/rebench", 1.0))  # = 15.6


def group(slot: str) -> str:
    if slot in TS_SLOTS:
        return "ts"
    if slot in TAB_SLOTS:
        return "tab"
    if slot.startswith("sc35"):
        return "sc"
    return {"audiomnist": "audiomnist", "cifar100": "anchor"}[slot]


# Per group: (P run GPU-h without validation, P validation fraction, S run GPU-h without validation)
_PER_RUN = {
    "ts": (TS_P / 27, R_VAL, TS_S / 45),
    "audiomnist": (AU_P / 9, R_AU, AU_S / 15),
    "sc": (SC_P / 9, R_VAL, SC_S / 15),
    "tab": (TAB_P / 27, 0.0, TAB_S / 45),  # the time-cap's 1.6 h already holds validation
    "anchor": (ANCHOR / 6, R_VAL, None),  # P6: Arm P only
}


def _p_train_s(slot: str) -> float:
    """The step part of one Arm P epoch of the slot's source rows (sc35's for SC-B/C)."""
    g = group(slot)
    return _PER_RUN[g][0] * 3600 / CAPS[g]


def _row(kind: str, slot: str, train_s: float, val_frac: float) -> RateRow:
    """A rate row whose epoch is ``train_s`` of steps plus ``val_frac`` of it in validation; the
    CUDA clock brackets the steps only."""
    spe = steps_per_epoch(slot)
    epoch = train_s * (1 + val_frac)
    return RateRow(
        kind=kind,
        spe=spe,
        epoch_s=epoch,
        proj_epoch_s=epoch,  # D = 1
        cuda_epoch_s=train_s,
        per_step_s=train_s / spe,
        val_s=train_s * val_frac,
        snap_s=0.0,
        ckpt_s=0.0,
        peak_vram_bytes=None,
    )


def _slot_rows(slot: str) -> dict:
    p_val, s_h = _PER_RUN[group(slot)][1:]
    rows = {}
    for b in BACKBONES:
        if slot == "cifar100" and b == "b2":
            continue  # the anchor runs b1 and b3
        kind = "shape" if b != "b1" else ("smoke" if slot == "cifar100" else "timing")
        rows[(slot, b, "jepa", MB)] = _row(kind, slot, _p_train_s(slot), p_val)
        if s_h is not None:  # b1 sup is a shape row too (P1's 5 shape combos)
            rows[(slot, b, "sup", MB)] = _row("shape", slot, s_h * 3600 / PILOT_EPOCHS, S_VAL)
    return rows


def _pilot(slot: str) -> SPilot:
    t = _PER_RUN[group(slot)][2] * 3600 / PILOT_EPOCHS
    walls, gpus = (t * (1 + S_VAL),) * PILOT_EPOCHS, (t,) * PILOT_EPOCHS
    return SPilot(
        slot=slot,
        stopped_by="plateau",
        epochs_trained=PILOT_EPOCHS,
        best_epoch=PILOT_EPOCHS - 10,
        censored=False,
        epoch_wall_s=walls,
        gpu_s_epoch=gpus,
        wall_per_cuda=sum(walls) / sum(gpus),
    )


def grid_cell_ids(sc: str) -> tuple[str, ...]:
    """The 24 L0 grid cells with SpeechCommands at ``sc``, then the 2 anchors."""
    slots = (*TS_SLOTS, SC_SLUG[sc], "audiomnist", *TAB_SLOTS)
    return (*(f"{s}__{b}" for s in slots for b in BACKBONES), *ANCHOR_CELLS)


def _splits(slot: str) -> tuple[int, int, int]:
    """``(n_train, n_val, n_test)`` from the slot's manifest, read here directly."""
    manifest = json.loads(repo_path(MANIFESTS / f"{slot}.json").read_text(encoding="utf-8"))
    c = manifest["split_counts"]
    return c["train"], c["val"], c["test"]


def _spe_v(slot: str) -> float:
    """RD-D2: the step part of an SC epoch scales by the spe ratio (1 outside SC-B/C)."""
    return steps_per_epoch(slot) / steps_per_epoch("sc35") if slot in ("sc35b", "sc35c") else 1.0


def _p_epoch_s(slot: str) -> float:
    """One full-protocol Arm P epoch in scenario terms: steps (x the spe ratio for SC-B/C) plus
    the full validation."""
    return _p_train_s(slot) * (_spe_v(slot) + _PER_RUN[group(slot)][1])


def _n_probed(cell_id: str) -> int:
    return 4 if cell_id in ANCHOR_CELLS else 12  # D T-15


def _extract_train_s() -> float:
    """The eval-timing ``extract_train_s`` for which the L0-B probed checkpoints' extraction
    totals ``EXTRACTION_H`` (encoding A61's "extraction ~ 1 h"; RD-D4's scaling). Solved at L0-B
    only, so at A and C the same measurement prices other SC epochs."""
    ref = _p_epoch_s("cifar100")
    per_unit = 0.0
    for cid in grid_cell_ids("B"):
        slot = cid.split("__")[0]
        n_tr, n_va, n_te = _splits(slot)
        per_unit += _n_probed(cid) * _p_epoch_s(slot) / ref * (n_tr + n_va + n_te) / n_tr
    return EXTRACTION_H * 3600 / per_unit


EXTRACT_TRAIN_S = _extract_train_s()


def model_inputs(sc: str) -> tuple[Rates, Combo, Mapping[str, SPilot], dict]:
    """Scenario H at L0 with SpeechCommands ``sc`` ("A", "B" or "C") as the cost model's inputs:
    ``(rates, combo, pilots, eval_timing)``. The combo runs the 2-point sweep (the 25 h rule:
    L0-A's 3-point sweep is far above 25 h, filed and modelled)."""
    rates = Rates(
        d=1.0,
        rows={
            k: v
            for s in (*TS_SLOTS, "sc35", "audiomnist", *TAB_SLOTS, "cifar100")
            for k, v in _slot_rows(s).items()
        },
        launch_s=LAUNCH_S,
    )
    cells = tuple(Cell.of(c) for c in grid_cell_ids(sc))
    pilots = {s: _pilot(s) for s in (*TS_SLOTS, "sc35", "audiomnist", *TAB_SLOTS)}
    x = EXTRACT_TRAIN_S
    run = {
        "load_s": LOAD_S,
        "extract_train_s": x,
        "extract_val_s": x / 9,
        "probe_fits_s": PROBE_FITS_S,
    }
    eval_timing = {
        "device": "cuda",
        "pool_slug": "cifar100",
        "dataset": "cifar100",
        "n_train": 45000,
        "n_val": 5000,
        "runs": {MULO: {**run, "total_s": 1.0}, MUHI: {**run, "total_s": 1.0}},
    }
    return rates, Combo(f"L0-{sc}", cells, 2), pilots, eval_timing


def write_ledger(path: Path) -> Path:
    """The P1 spend at G3 (rows 1-3 = FIXED_P1 + P1_ADD = 15.6 h) as ledger rows."""
    for k, (category, hours) in enumerate(LEDGER_H):
        charge(
            path,
            run_id=f"p1-ledger-{k}",
            attempt=1,
            category=category,
            wall_s=hours * 3600,
            cuda_gpu_s=0.0,
            start_utc="2026-11-19T00:00:00.000Z",
            end_utc="2026-11-19T01:00:00.000Z",
            outcome="done",
            code_commit="0" * 40,
        )
    return path


# --------------------------------------------------------------------------- 4. the oracle

LAUNCH_H = LAUNCH_S / 3600
N_GRID, N_ANCHOR = 24, len(ANCHOR_CELLS)
FINAL_LAUNCHES = N_GRID * (3 + 5) + N_ANCHOR * 3  # 198: every final and anchor run
R_LAUNCHES = N_GRID * 3  # 72: digest A's "Arm R, 72 eval-only launches", charged in row 13
PROBED = N_GRID * 12 + N_ANCHOR * 4  # 296


def _extraction_h(slot: str, n_rows: int) -> float:
    """RD-D4's extraction rate model: extract_s / the CIFAR b1 epoch x the cell's epoch x the
    extracted rows over n_train."""
    n_tr = _splits(slot)[0]
    return EXTRACT_TRAIN_S / _p_epoch_s("cifar100") * _p_epoch_s(slot) * n_rows / n_tr / 3600


def train_model(sc: str) -> float:
    """Test (i) minus row 13 on ``model_inputs(sc)``: the filed matrix without its rows 13 and 14
    (RD-D4 puts row 14 at 0), the SC rows scaled by RD-D2 in both arms, plus one launch per final
    and anchor run (R-T18c)."""
    v, fr = _spe_v(SC_SLUG[sc]), SCFRAC[sc]
    d_sc_p = SC_P * (v + R_VAL) - SC_P * fr * (1 + R_VAL)
    d_sc_s = SC_S * (v + S_VAL) - SC_S * fr * (1 + S_VAL)
    return matrix_filed(sc) - ROW14 - ROW13 + d_sc_p + d_sc_s + FINAL_LAUNCHES * LAUNCH_H


def row13_model(sc: str) -> float:
    """Charged row 13 (RD-D4, X1, R-T18c/d): per probed checkpoint the extraction of all three
    splits and ``load_s``; the attentive midpoint; the audit (0.05 h over the 78 P runs, all of
    which are in L0); one launch per Arm R child."""
    total = ATTENTIVE_MID_H + AUDIT_TOTAL_H + R_LAUNCHES * LAUNCH_H
    for cid in grid_cell_ids(sc):
        slot = cid.split("__")[0]
        total += _n_probed(cid) * (_extraction_h(slot, sum(_splits(slot))) + LOAD_S / 3600)
    return total


def sweep_model(sc: str, points: int) -> float:
    """The sweeps on ``model_inputs(sc)``, ``points`` per (grid cell, arm), each one child:

    * P point (R-T18a): ceil(cap/4) epochs of steps only (the scenario's rows put no snapshot or
      checkpoint in an epoch; SC-B/C at the spe ratio) + one truncation extraction of train + val
      + a launch.
    * S point (RD-D1): 0.25 x cap x the P epoch's CUDA seconds (= its step part here) x the S
      pilot's wall/cuda (1 + S_VAL), rescaled for SC-B/C by R-T18b to
      (1 + S_VAL) x ((v + S_VAL) / (1 + S_VAL)) / v = (v + S_VAL) / v; + a launch."""
    total = 0.0
    for cid in grid_cell_ids(sc)[:N_GRID]:
        slot = cid.split("__")[0]
        cap, v = CAPS[group(slot)], _spe_v(slot)
        n_tr, n_va, _ = _splits(slot)
        step_s = _p_train_s(slot) * v
        ratio = (v + S_VAL) / v if v != 1.0 else 1 + S_VAL
        p_point = math.ceil(cap / 4) * step_s / 3600 + _extraction_h(slot, n_tr + n_va) + LAUNCH_H
        s_point = 0.25 * cap * step_s * ratio / 3600 + LAUNCH_H
        total += points * (p_point + s_point)
    return total
