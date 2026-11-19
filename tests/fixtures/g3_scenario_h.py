"""Scenario H of the closure register, embedded for the G3 cost tests (plan Task 18).

Scenario H is the closure register's central planning case (§4.3,
``docs/superpowers/phase2-prep/closure-register.md``): ``corrected(...)`` with ``CENTRAL`` and
``tab_timecap=True``. As filed it gives **L0-B 175.125 / 201.79** (matrix (i) / all-in (ii)). The
session scripts that computed it live on a tmpfs, so no test may depend on them; this file carries
five things instead:

1. **The inputs**, verbatim from the closure script: the ED §6 rows (GPU-h), the validation
   overheads, the corrected row 13, the P1 additions; plus the two per-child overheads the filed
   arithmetic never had (``LAUNCH_S``, ``LOAD_S``; how each was chosen is at its definition); and
   the scenario's ``Variant``s (the register's high validation and B2/B3 x1.25, digest D T-21's
   G2 debugging).
2. **The filed arithmetic, ported** for scenario H and its variants (Arm S "planned", the tabular
   time-cap; the register's ``r_val``, ``r_au`` and ``mB``; L1 as 2 tabular slots):
   ``matrix_filed``, ``p_perrun_sum`` and ``sweep_filed``. They reproduce the filed numbers
   (register section 4.3, digest D T-7), so the port is pinned.
3. **The same scenario as the G3 cost model's inputs** (``model_inputs``): a ``Rates`` table,
   the cells, the S pilots, an ``eval_timing.json`` document and the P1 ledger rows, built so that
   every P and S run costs exactly what scenario H says it costs.
4. **The oracle** (``train_model``, ``row13_model``, ``sweep_model``): what the model must give
   on those inputs (any variant, at L0 or with an L1 drop) once the frozen readings and the
   controller's rulings are applied, stated in the scenario's own terms (ED rows, overheads, spe,
   the manifests' split counts) and computed without ``analysis.g3_cost``, so a test comparing the
   two checks the model against an independent derivation. The plan rule's digest figures predate
   RD-D1 to RD-D4 and are superseded for scenario H (controller, fix round 1); the readings move
   the filed numbers on purpose, term by term:

   * RD-D4: row 14 is 0 h (filed 3.0); row 13 is its components, extraction 1.0 h + attentive
     2.5 h (the midpoint of A44's 1.5-3.5 h) + audit 0.05 h = 3.55 h (filed 3.6, the exact
     midpoint of A61's 2.6-4.6 h), plus ``load_s`` per probed checkpoint (R-T18d) and one launch
     per Arm R child (R-T18c).
   * RD-D2: SC-B/C scale only the step part, by the spe ratio (165/331, 82/331), and keep the
     full validation; the filed model scaled the whole SC row by 0.5 / 0.25.
   * R-T18a: a P sweep point is the sweep run's own cost, ceil(cap/4) epochs with no per-epoch
     validation (02:557) plus one truncation extraction of train + val; an S sweep point is
     0.25 x cap_S_proj_wall (RD-D1, literally), i.e. the P run's CUDA seconds x the S pilot's
     wall/cuda, rescaled to the variant for SC-B/C (R-T18b). The filed sweep used the bare ED P
     row for both arms (f = 1).
   * R-T18c: one launch per child, every final, anchor run, sweep point and Arm R run.
   * The tabular time-cap floors its epoch count (pr:1970), exactly, in the model; the filed
     arithmetic fixed row 10 at 43.0 h. At mB = 1 the floor is 160 epochs and the two agree.

5. **The walk, for Task 28** (``walk_oracle``, ``T28_PINS``): digest D T-7, T-8 and T-21 re-pinned
   from the oracle, never from ``analysis.g3_cost``: each combination's (i) and (ii), the sweep
   grid, the L1 drop, the choice and its headroom, and the choice's gate-3 SC record (R-X11), for
   scenario H and its three variants.

Every number in part 3 is planning arithmetic, D = 1 (the scenario's rates are already
projected), micro-batch 256, no VRAM peak (one row per key, as on the CPU).
"""

import functools
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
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

# R-T18c/R-T18e: the per-child launch overhead (P1 measures it as the mean of fresh attempts'
# wall_s minus their epochs). Chosen here as digest A section 5's only figure for it: Arm R's 72
# eval-only launches cost "plausibly 0.3-1.2 h" in total; the midpoint 0.75 h / 72 = 37.5 s.
LAUNCH_S = 37.5
# R-T18d: eval_timing's load_s (encoder build + checkpoint load + device move). Chosen as 1.0 s:
# the encoders have at most 367,204 parameters (RD-A7), so a local checkpoint loads and moves in
# about a second; P1's R16 pass measures the real value.
LOAD_S = 1.0


@dataclass(frozen=True)
class Variant:
    """Scenario H or one of its variants, in the closure register's own keywords (budget.py
    ``corrected``, section 4.3) and digest D T-21's.

    * ``r_val``, ``r_au``: Arm P validation as a fraction of an epoch's steps (AudioMNIST apart);
      Arm S's stays ``S_VAL``.
    * ``m_b``: the register's mB, the B2/B3 cost against B1 *on Arm P*: the b2 and b3 P rows
      (steps and validation) and the anchor's b3. Arm S's planned rows are not scaled; cap_S, and
      so the S sweep points, follow the P runs.
    * ``g2_debug_h``: GPU-h of ``row2/g2-debug`` spent before G3, paid out of test (i) (R-f).
    """

    r_val: float = R_VAL
    r_au: float = R_AU
    m_b: float = 1.0
    g2_debug_h: float = 0.0


CENTRAL = Variant()  # scenario H
HIGH_VAL = Variant(r_val=0.26, r_au=0.46)  # register 4.3 "high validation (26% / 46%)"; D T-8
B23_125 = Variant(m_b=1.25)  # register 4.3 "B2/B3 at 1.25x"; D T-8
G2_DEBUG_5 = Variant(g2_debug_h=5.0)  # D T-21: scenario H + 5.0 h of row2/g2-debug

# --------------------------------------------------------------------------- 2. filed arithmetic


def _tab_rows(slots: int) -> tuple[float, float]:
    return (TAB_P, TAB_S) if slots == 3 else (TAB_P * 2 / 3, TAB_S * 2 / 3)


def _k(v: Variant) -> float:
    """The register's B2/B3 factor on an Arm P row: 1/3 of it is b1, 2/3 is b2 + b3."""
    return 1 / 3 + 2 / 3 * v.m_b


def matrix_filed(sc: str, slots: int = 3, v: Variant = CENTRAL) -> float:
    """``corrected(...)[0]`` at scenario H or ``v`` (s_mode planned, tabular time-cap); ``slots``
    = 2 is L1. The time-cap fixes the tabular P row (its validation inside) whatever mB is."""
    fr, k = SCFRAC[sc], _k(v)
    tp, tsup = _tab_rows(slots)
    anchor = ANCHOR / 2 * (1 + v.m_b)  # b1 15 + b3 15 x mB
    p_rows = (TS_P + AU_P + SC_P * fr) * k + tp
    val = v.r_val * ((TS_P + SC_P * fr) * k + anchor) + v.r_au * AU_P * k
    s_tot = TS_S + AU_S + SC_S * fr + tsup
    return (FIXED_P1 + P1_ADD) + p_rows + anchor + val + s_tot * (1 + S_VAL) + ROW13 + ROW14


def p_perrun_sum(sc: str, slots: int = 3) -> float:
    """Sum over grid cells of one Arm P run (the filed sweep base, 02 section 4.2)."""
    return TS_P / 27 * 9 + AU_P / 9 * 3 + SC_P / 9 * 3 * SCFRAC[sc] + _tab_rows(slots)[0] / 3


def sweep_filed(sc: str, points: int, slots: int = 3, v: Variant = CENTRAL) -> float:
    return points * 0.25 * p_perrun_sum(sc, slots) * _k(v) * (1 + F_CAP)


# --------------------------------------------------------------------------- 3. the model's inputs

SC_SLUG = {"A": "sc35", "B": "sc35b", "C": "sc35c"}
TS_SLOTS = ("forda", "elecdev", "pendigits")
TAB_SLOTS = ("adult", "helena", "jannis")
BACKBONES = ("b1", "b2", "b3")
ANCHOR_CELLS = ("cifar100__b1", "cifar100__b3")
MB = 256
PILOT_EPOCHS = 100  # any plateau epoch works: S run = epochs x S epoch is pinned to the row
TAB_CAP = 160  # floor(5760 / e) = 160 for e = TAB_P/27 h / 160 epochs, so the P run is TAB_P/27
TAB_BUDGET_S = 1.6 * 3600  # the tabular time-cap's 1.6 GPU-h (pr:1970)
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


# Per group: (b1 P run GPU-h without validation, S run GPU-h without validation)
_PER_RUN = {
    "ts": (TS_P / 27, TS_S / 45),
    "audiomnist": (AU_P / 9, AU_S / 15),
    "sc": (SC_P / 9, SC_S / 15),
    "tab": (TAB_P / 27, TAB_S / 45),
    "anchor": (ANCHOR / 6, None),  # P6: Arm P only
}


def _p_val(g: str, v: Variant = CENTRAL) -> float:
    """Arm P validation as a fraction of the steps; 0 for tabular, whose time-cap's 1.6 h already
    holds it."""
    return {"audiomnist": v.r_au, "tab": 0.0}.get(g, v.r_val)


def _p_train_s(slot: str, backbone: str = "b1", v: Variant = CENTRAL) -> float:
    """The step part of one Arm P epoch of the slot's source rows (sc35's for SC-B/C), with
    ``v``'s B2/B3 factor on b2 and b3."""
    g = group(slot)
    return _PER_RUN[g][0] * 3600 / CAPS[g] * (1.0 if backbone == "b1" else v.m_b)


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


def _slot_rows(slot: str, v: Variant = CENTRAL) -> dict:
    p_val, s_h = _p_val(group(slot), v), _PER_RUN[group(slot)][1]
    rows = {}
    for b in BACKBONES:
        if slot == "cifar100" and b == "b2":
            continue  # the anchor runs b1 and b3
        kind = "shape" if b != "b1" else ("smoke" if slot == "cifar100" else "timing")
        rows[(slot, b, "jepa", MB)] = _row(kind, slot, _p_train_s(slot, b, v), p_val)
        if s_h is not None:  # b1 sup is a shape row too (P1's 5 shape combos)
            rows[(slot, b, "sup", MB)] = _row("shape", slot, s_h * 3600 / PILOT_EPOCHS, S_VAL)
    return rows


def _pilot(slot: str) -> SPilot:
    t = _PER_RUN[group(slot)][1] * 3600 / PILOT_EPOCHS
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


def grid_cell_ids(sc: str, dropped: str | None = None) -> tuple[str, ...]:
    """The grid cells with SpeechCommands at ``sc`` (24 at L0; 21 at L1, without the tabular slot
    ``dropped``), then the 2 anchors."""
    tab = tuple(s for s in TAB_SLOTS if s != dropped)
    if dropped is not None and len(tab) != len(TAB_SLOTS) - 1:
        raise ValueError(f"{dropped!r} is not a tabular slot")
    slots = (*TS_SLOTS, SC_SLUG[sc], "audiomnist", *tab)
    return (*(f"{s}__{b}" for s in slots for b in BACKBONES), *ANCHOR_CELLS)


@functools.cache
def _splits(slot: str) -> tuple[int, int, int]:
    """``(n_train, n_val, n_test)`` from the slot's manifest, read here directly."""
    manifest = json.loads(repo_path(MANIFESTS / f"{slot}.json").read_text(encoding="utf-8"))
    c = manifest["split_counts"]
    return c["train"], c["val"], c["test"]


def _spe_v(slot: str) -> float:
    """RD-D2: the step part of an SC epoch scales by the spe ratio (1 outside SC-B/C)."""
    return steps_per_epoch(slot) / steps_per_epoch("sc35") if slot in ("sc35b", "sc35c") else 1.0


def _p_epoch_s(slot: str, backbone: str = "b1", v: Variant = CENTRAL) -> float:
    """One full-protocol Arm P epoch in scenario terms: steps (x the spe ratio for SC-B/C) plus
    the full validation."""
    return _p_train_s(slot, backbone, v) * (_spe_v(slot) + _p_val(group(slot), v))


def _cap(slot: str, v: Variant = CENTRAL) -> int:
    """The Arm P epoch cap: the dataset's, or for tabular the time-cap, floor(1.6 GPU-h / the mean
    over the three families of the full-protocol epoch) (pr:1970): 160 at mB = 1, 137 at 1.25."""
    g = group(slot)
    if g != "tab":
        return CAPS[g]
    cap = math.floor(TAB_BUDGET_S / (sum(_p_epoch_s(slot, b, v) for b in BACKBONES) / 3))
    if cap < 50:
        raise ValueError(f"{slot}: time-cap {cap} < 50 epochs")
    return cap


def _n_probed(cell_id: str) -> int:
    return 4 if cell_id in ANCHOR_CELLS else 12  # D T-15


def _extract_train_s() -> float:
    """The eval-timing ``extract_train_s`` for which the L0-B probed checkpoints' extraction
    totals ``EXTRACTION_H`` (encoding A61's "extraction ~ 1 h"; RD-D4's scaling). Solved at L0-B
    of scenario H only, so at A and C, and in every variant, the same measurement prices other
    epochs."""
    ref = _p_epoch_s("cifar100")
    per_unit = 0.0
    for cid in grid_cell_ids("B"):
        slot = cid.split("__")[0]
        n_tr, n_va, n_te = _splits(slot)
        per_unit += _n_probed(cid) * _p_epoch_s(slot) / ref * (n_tr + n_va + n_te) / n_tr
    return EXTRACTION_H * 3600 / per_unit


EXTRACT_TRAIN_S = _extract_train_s()


def model_inputs(
    sc: str, v: Variant = CENTRAL, dropped: str | None = None
) -> tuple[Rates, Combo, Mapping[str, SPilot], dict]:
    """Scenario H (or ``v``) with SpeechCommands ``sc`` ("A", "B" or "C") at L0, or at L1 without
    the tabular slot ``dropped``, as the cost model's inputs: ``(rates, combo, pilots,
    eval_timing)``. The combo runs the 2-point sweep (the 25 h rule: L0-A's 3-point sweep is far
    above 25 h, filed and modelled, in every variant: ``walk_oracle``)."""
    rates = Rates(
        d=1.0,
        rows={
            key: row
            for s in (*TS_SLOTS, "sc35", "audiomnist", *TAB_SLOTS, "cifar100")
            for key, row in _slot_rows(s, v).items()
        },
        launch_s=LAUNCH_S,
    )
    cells = tuple(Cell.of(c) for c in grid_cell_ids(sc, dropped))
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
    level = "L0" if dropped is None else "L1"
    return rates, Combo(f"{level}-{sc}", cells, 2), pilots, eval_timing


def write_ledger(path: Path, v: Variant = CENTRAL) -> Path:
    """The P1 spend at G3 (rows 1-3 = FIXED_P1 + P1_ADD = 15.6 h) as ledger rows, plus ``v``'s
    ``row2/g2-debug`` hours when it has any (D T-21)."""
    rows = (*LEDGER_H, ("row2/g2-debug", v.g2_debug_h)) if v.g2_debug_h else LEDGER_H
    for k, (category, hours) in enumerate(rows):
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
FINAL_LAUNCHES = N_GRID * (3 + 5) + N_ANCHOR * 3  # 198 at L0 (174 at L1): every final, anchor run
R_LAUNCHES = N_GRID * 3  # 72 at L0 (63 at L1): digest A's "Arm R, 72 eval-only launches", row 13
PROBED = N_GRID * 12 + N_ANCHOR * 4  # 296 at L0 (260 at L1)


def _n_grid(dropped: str | None) -> int:
    return N_GRID if dropped is None else N_GRID - len(BACKBONES)


def _extraction_h(slot: str, n_rows: int, backbone: str = "b1", v: Variant = CENTRAL) -> float:
    """RD-D4's extraction rate model: extract_s / the CIFAR b1 epoch x the cell's epoch x the
    extracted rows over n_train. ``EXTRACT_TRAIN_S`` is a measurement, the same in every variant."""
    n_tr = _splits(slot)[0]
    ref = _p_epoch_s("cifar100", "b1", v)
    return EXTRACT_TRAIN_S / ref * _p_epoch_s(slot, backbone, v) * n_rows / n_tr / 3600


def train_model(sc: str, v: Variant = CENTRAL, dropped: str | None = None) -> float:
    """Test (i) minus row 13 on ``model_inputs(sc, v, dropped)``: the filed matrix without its rows
    13 and 14 (RD-D4 puts row 14 at 0), the SC rows scaled by RD-D2 in both arms (Arm P's with
    mB), the tabular time-cap's floor, one launch per final and anchor run (R-T18c), and the G2
    debugging spent (D T-21)."""
    slots = len(TAB_SLOTS) - (dropped is not None)
    spe, fr, k = _spe_v(SC_SLUG[sc]), SCFRAC[sc], _k(v)
    d_sc_p = k * SC_P * ((spe + v.r_val) - fr * (1 + v.r_val))
    d_sc_s = SC_S * ((spe + S_VAL) - fr * (1 + S_VAL))
    # The filed row 10 is a fixed 1.6 h a run; the model's runs are cap x epoch, the cap floored
    # (pr:1970): per slot 3 seeds x cap x e x (1 + 2 mB), against 3 seeds x 3 x TAB_CAP x e.
    d_tab = _tab_rows(slots)[0] * (_cap("adult", v) * (1 + 2 * v.m_b) / (3 * TAB_CAP) - 1)
    launches = (_n_grid(dropped) * (3 + 5) + N_ANCHOR * 3) * LAUNCH_H
    filed = matrix_filed(sc, slots, v) - ROW14 - ROW13
    return filed + d_sc_p + d_sc_s + d_tab + launches + v.g2_debug_h


def row13_model(sc: str, v: Variant = CENTRAL, dropped: str | None = None) -> float:
    """Charged row 13 (RD-D4, X1, R-T18c/d): per probed checkpoint the extraction of all three
    splits and ``load_s``; the attentive midpoint, 1/24 per grid cell; the audit, 0.05 h over the
    78 P runs of L0, by each cell's 3 P runs (an anchor's too); one launch per Arm R child."""
    n = _n_grid(dropped)
    total = ATTENTIVE_MID_H * n / N_GRID + AUDIT_TOTAL_H * (3 * n + 3 * N_ANCHOR) / 78
    total += 3 * n * LAUNCH_H
    for cid in grid_cell_ids(sc, dropped):
        slot, b = cid.split("__")
        total += _n_probed(cid) * (_extraction_h(slot, sum(_splits(slot)), b, v) + LOAD_S / 3600)
    return total


def _points_h(slot: str, b: str, v: Variant = CENTRAL) -> tuple[float, float]:
    """One (P, S) sweep point of the grid cell ``slot__b``:

    * P (R-T18a): ceil(cap/4) epochs of steps only (the scenario's rows put no snapshot or
      checkpoint in an epoch; SC-B/C at the spe ratio) + one truncation extraction of train + val
      + a launch.
    * S (RD-D1): 0.25 x cap x the P epoch's CUDA seconds (= its step part here, mB included) x the
      S pilot's wall/cuda (1 + S_VAL), rescaled for SC-B/C by R-T18b to
      (1 + S_VAL) x ((v + S_VAL) / (1 + S_VAL)) / v = (v + S_VAL) / v; + a launch."""
    cap, spe = _cap(slot, v), _spe_v(slot)
    n_tr, n_va, _ = _splits(slot)
    step_s = _p_train_s(slot, b, v) * spe
    ratio = (spe + S_VAL) / spe if spe != 1.0 else 1 + S_VAL
    p_point = math.ceil(cap / 4) * step_s / 3600 + _extraction_h(slot, n_tr + n_va, b, v) + LAUNCH_H
    s_point = 0.25 * cap * step_s * ratio / 3600 + LAUNCH_H
    return p_point, s_point


def sweep_model(sc: str, points: int, v: Variant = CENTRAL, dropped: str | None = None) -> float:
    """The sweeps on ``model_inputs(sc, v, dropped)``: ``points`` per (grid cell, arm), each one
    child (``_points_h``)."""
    cells = grid_cell_ids(sc, dropped)[:-N_ANCHOR]
    return sum(points * sum(_points_h(*cid.split("__"), v)) for cid in cells)


# --------------------------------------------------------------------------- 5. the walk (Task 28)

TEST_I_H, TEST_II_H = 180.0, 240.0  # pr:2303-2310
SWEEP_CUT_H = 25.0  # L0-A's 3-point estimate above this: the 2-point grid everywhere (pr:2323-2328)


def allin_oracle(sc: str, points: int, v: Variant = CENTRAL, dropped: str | None = None) -> float:
    """Test (ii) on ``model_inputs(sc, v, dropped)`` with no reserve spent: test (i) (the matrix,
    rows 1-3 and row 13) plus the sweeps; continuations 0 h."""
    return (
        train_model(sc, v, dropped)
        + row13_model(sc, v, dropped)
        + sweep_model(sc, points, v, dropped)
    )


def slot_cost(slot: str, points: int, v: Variant = CENTRAL, sc: str = "A") -> float:
    """L1's slot cost under R-T28c: "the sum of the projected GPU-h of every run it would add"
    (pr:2315), as the all-in projection of L0-``sc`` minus that of L0-``sc`` without ``slot``. So
    it holds the slot's 3 P and 5 S finals per cell with their launches and its sweep points (the
    P point's truncation extraction of train + val inside), and also its row-13 share: the
    probed checkpoints' extraction of all three splits and loads, its Arm R launches, its 1/24
    of the attentive midpoint and its 9/78 of the audit. In scenario H the three slots differ only
    by their splits (the extractions' rows over n_train), which puts jannis highest, then helena,
    then adult, by gaps of about 1.06e-6 h and 2.79e-6 h."""
    return allin_oracle(sc, points, v) - allin_oracle(sc, points, v, slot)


def _s_epoch_s(slot: str) -> float:
    """One full-protocol Arm S epoch of the slot's source rows in scenario terms: the S row's
    steps (x the spe ratio for SC-B/C, RD-D2) plus ``S_VAL`` of them in validation. Arm S's rows
    are never scaled by mB, and the b1 pilot's epoch is the same (``_pilot``)."""
    return _PER_RUN[group(slot)][1] * 3600 / PILOT_EPOCHS * (_spe_v(slot) + S_VAL)


def sc_epoch_oracle(sc: str, v: Variant = CENTRAL) -> dict[str, float]:
    """R-X11a's priced s/epoch of SpeechCommands at ``sc``, per ``backbone/arm``: Arm P's
    full-protocol epoch (``_p_epoch_s``) and Arm S's (``_s_epoch_s``). b1's Arm S epoch is priced
    from the S pilot's median epoch (rescaled for SC-B/C), which in scenario H is the S row's
    epoch exactly (``_pilot``), so one formula serves the three backbones."""
    slug = SC_SLUG[sc]
    return {
        f"{b}/{arm}": _p_epoch_s(slug, b, v) if arm == "jepa" else _s_epoch_s(slug)
        for b in BACKBONES
        for arm in ("jepa", "sup")
    }


def sc_block_oracle(sc: str, points: int, v: Variant = CENTRAL) -> float:
    """R-X11's projected block cost: the SpeechCommands cells' share of the all-in, summed cell by
    cell in the scenario's own terms (not as a difference of ``allin_oracle``, whose filed matrix
    holds no per-cell SC term). Per SC cell: 3 P finals of cap epochs; 5 S finals at the pilot's
    stop, or cap_S_proj_wall if lower (it is not, here); one launch per final and per Arm R child;
    the 12 probed checkpoints' extraction of all three splits and loads; ``points`` sweep points
    per arm (``_points_h``). Over the three: their 3/24 of the attentive midpoint and the 9/78 of
    the audit their P runs carry. No term depends on an L1 drop."""
    slug = SC_SLUG[sc]
    n = len(BACKBONES)
    total = ATTENTIVE_MID_H * n / N_GRID + AUDIT_TOTAL_H * 3 * n / 78
    for b in BACKBONES:
        spe = _spe_v(slug)
        cap_wall = CAPS["sc"] * _p_train_s(slug, b, v) * (spe + S_VAL) / 3600  # cap x CUDA x w/c
        p_final = CAPS["sc"] * _p_epoch_s(slug, b, v) / 3600
        s_final = min(PILOT_EPOCHS * _s_epoch_s(slug) / 3600, cap_wall)
        total += 3 * p_final + 5 * s_final + (3 + 5 + 3) * LAUNCH_H
        extraction = _extraction_h(slug, sum(_splits(slug)), b, v) + LOAD_S / 3600
        total += _n_probed(f"{slug}__{b}") * extraction
        total += points * sum(_points_h(slug, b, v))
    return total


def walk_oracle(v: Variant = CENTRAL) -> dict:
    """Digest D section 1 items 9-10 on the oracle: the sweep grid from L0-A's 3-point estimate;
    L1 drops the tabular slot with the highest ``slot_cost`` (ties: byte order); L2 is L1 on the
    2-point grid; the first of L0-A ... L2-C with (i) <= 180 and (ii) <= 240 is the choice.
    ``rows`` maps each combination to ``(test (i), test (ii), passes)``; no reserve is spent.
    ``sc`` is the choice's gate-3 SC record (R-X11; pr:2174-2177): the candidate, its priced
    s/epoch, its block cost and the re-budgeted whole-grid total, the choice's (i) and (ii)
    (pr:2157-2161)."""
    s3 = sweep_model("A", 3, v)
    points = 2 if s3 > SWEEP_CUT_H else 3
    costs = {slot: slot_cost(slot, points, v) for slot in TAB_SLOTS}
    dropped = max(sorted(costs), key=costs.__getitem__)  # the first maximum in byte order
    rows = {}
    for level in ("L0", "L1", "L2"):
        drop = None if level == "L0" else dropped
        pts = 2 if level == "L2" else points
        for sc in "ABC":
            i = train_model(sc, v, drop) + row13_model(sc, v, drop)
            ii = allin_oracle(sc, pts, v, drop)
            rows[f"{level}-{sc}"] = (i, ii, i <= TEST_I_H and ii <= TEST_II_H)
    choice = next((name for name, (_, _, ok) in rows.items() if ok), None)
    headroom = None if choice is None else (TEST_I_H - rows[choice][0], TEST_II_H - rows[choice][1])
    sc_record = None
    if choice is not None:  # R-X11: the gate-3 SC record of the choice (its pilots plateau)
        level, sc = choice.split("-")
        sc_record = {
            "candidate": SC_SLUG[sc],
            "s_priced_by": "epoch",
            "s_per_epoch": sc_epoch_oracle(sc, v),
            "block_h": sc_block_oracle(sc, 2 if level == "L2" else points, v),
            "test_i_h": rows[choice][0],
            "grid_total_h": rows[choice][1],
        }
    return {
        "sweep_3pt_L0A_h": s3,
        "points": points,
        "slot_costs": costs,
        "dropped": dropped,
        "rows": rows,
        "choice": choice,
        "headroom": headroom,
        "sc": sc_record,
    }


# Task 28's pins (D T-7, T-8, T-21), re-derived under RD-D1 to RD-D4 and R-T18a to R-T18e:
# computed by the independent oracle above and never by analysis.g3_cost (the G3 cost tests check
# the model against them). VARIANTS gives each pin's inputs to ``model_inputs``/``write_ledger``.
VARIANTS = {
    "T-7": CENTRAL,
    "T-8 high validation": HIGH_VAL,
    "T-8 B2/B3 x1.25": B23_125,
    "T-21": G2_DEBUG_5,
}
T28_PINS = {name: walk_oracle(v) for name, v in VARIANTS.items()}
