"""Gate 3: the walk over L0-A ... L2-C, the TAB ID rule, and the G3 record ``g3.json`` (plan
Task 28; digest D section 1 items 9, 10, 13 and 17, G-9, G-10, G-18, G-20; rulings X6, X8; plan
R12, R19; the controller's rulings on slot cost, P1 coverage and the P1 helpers).

Why this module exists. Gate 3 fixes the grid's scale for the whole study, from P1's measured
rates and nothing else. ``analysis.g3_cost`` (Task 18) prices one run, one cell and one
combination; this module makes the decisions on top of those prices, in the prereg's order
(pr:2300-2342; 05 G3):

1. **Micro-batches** (A21, X6, G-9). Every (dataset, family, arm) the grid trains takes the
   largest micro-batch whose measured peak is within 3.3 GiB. When none is and a smaller one has
   not been tried, G3 stops with "M4 needed" and the exact ``gen_configs --phase p1mb`` call
   (``MicroBatchNeeded``). Only a tabular slot can become infeasible this way (TAB ID, below);
   any other slot stops G3 for the user.
2. **TAB ID** (05:637-679; pr:2227-2249). Each tabular primary, in the prereg's order (adult,
   helena, jannis), is infeasible if a crash recurs on its one re-run, if it runs out of memory
   even at micro-batch 64, if its peak is above 3.3 GiB at the micro-batch G3 fixes, if its
   time-capped epoch count is below 50, or if the budget test fails even in the cheapest grid
   that can hold it (L2-C, with that slot and the cheapest other tabular primary). The clauses
   are checked in that order, measurements first, because the budget clause needs every
   measurement the others test. An infeasible primary is replaced by higgs, then aloi (the
   prereg's order, not the predictions file's), each after its own P1 treatment (RD-D7,
   ``AlternateNeeded`` until it has been measured); with none left it is dropped, and that drop
   is L1's. Fewer than 2 tabular rows fire the pilot-budget trigger.
3. **The sweep cut** (pr:2323-2328). L0-A's 3-point sweep, computed once: above 25 h, the
   2-point sweep applies at every level.
4. **The L1 drop** (pr:2313-2318, an executor pin). The tabular slot with the highest slot cost,
   the projected GPU-h of every run it adds: its 3 P and 5 S finals and its sweep points per
   cell, each with its launch, the P point's truncation extraction included (controller ruling 1:
   ``CellPlan``'s sweep columns, so exactly what G3 tests), continuations 0 h. Ties go to the
   slug first in byte order.
5. **The walk** (pr:2319-2322). L0-A, L0-B, L0-C, L1-A, ... L2-C; L2 is L1 on the 2-point grid.
   Every combination is priced and recorded (the prereg asks for (i) and (ii) of every
   combination tried); G3 takes the first that passes (i) <= 180 h and (ii) <= 240 h. RD-D3:
   (i) is ``g3_cost.test_i``, the matrix plus rows 1-3 spent; (ii) is ``g3_cost.allin_h``, (i)
   plus the sweeps and the continuations, plus ``reserve_h``, the reserve spent before G3 (the
   tool passes ``spent_h(budget.csv, "reserve/")``, which is ``g3_cost.test_ii``'s term). None
   passing fires the pilot-budget trigger (``PilotBudgetTrigger``).
6. **The record.** At least 2 in-grid datasets per domain (D section 1 item 17), or the trigger
   fires. The domains whose filed H2 predictions over the post-G3 grid cells are all one class
   (05 G3 step 6), so H2 can score at most the others. The 26 cells after the swaps and before
   any drop (R19, X3), with the per-cell planned figures ``cells.csv`` publishes (G-20), copied
   from Task 18's ``CellPlan``. The longest measured epoch (05:618). The remaining phase smokes
   (G-18). ``write_g3`` writes it once, with its inputs' hashes and the throughput reference
   (R12, C G-13); ``read_g3`` is its exact inverse.

P1 completeness (D G-10, controller ruling 2). G3 runs only once every P1 row is done
(``p1_pending``). A base run superseded by a done ``-mbN`` retry counts as covered, and so does a
``-mb128`` superseded by a ``-mb64``; the retries are the ``configs/queues/p1mb.csv`` rows, so that
queue must be among those read. A tabular slot's timing or shape run that failed the way TAB ID
settles (a crash that recurred on its one re-run, or an OOM at micro-batch 64) is covered too:
the prereg handles such a failure "by cause" (pr:2241-2244), so it is G3's input, not a hole.
"""

from __future__ import annotations

import functools
import json
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, get_args

import yaml

from jepa_mu.analysis.frozen import DOMAIN_ORDER
from jepa_mu.analysis.g3_cost import (
    CONTINUATIONS_H,
    P_SEEDS,
    REF_COLUMNS,
    S_SEEDS,
    SC_VARIANTS,
    Cell,
    CellPlan,
    Combo,
    Rates,
    allin_h,
    cell_plans,
    matrix_h,
    p_epochs,
    sweep_h,
    test_i,
)
from jepa_mu.analysis.p1 import GIB, MICRO_BATCHES, VRAM_LIMIT_GIB, SPilot, p1_complete
from jepa_mu.runner.budget import TABULAR_CAP_FLOOR, spent_h
from jepa_mu.runner.p1 import MB_VALUES, P1_SLOTS, SHAPE_COMBOS
from jepa_mu.runner.plan import BACKBONES, GRID_ANCHORS, SMOKE_CELL, RunId, parse_run_id
from jepa_mu.runner.queue import read_queue
from jepa_mu.runner.resolve import CONFIGS, REPO_ROOT, repo_path
from jepa_mu.runner.run import read_status
from jepa_mu.runner.smoke import CATEGORY as PHASE_SMOKE_CATEGORY
from jepa_mu.utils.hashing import sha256_file
from jepa_mu.utils.log import atomic_write_bytes, encode_csv_line

# --------------------------------------------------------------------------- the rule's constants

TAB_PRIMARIES = ("adult", "helena", "jannis")  # §1b order (05:637-679)
TAB_ALTERNATES = ("higgs", "aloi")  # the replacement order (pr:2230), not the predictions file's
TS_SLOTS = ("forda", "elecdev", "pendigits")
SC_SOURCE = "sc35"
AUDIOMNIST = "audiomnist"
SC_SLUG: Mapping[str, str] = MappingProxyType({"A": "sc35", "B": "sc35b", "C": "sc35c"})
LEVELS = ("L0", "L1", "L2")
TEST_I_H, TEST_II_H = 180.0, 240.0  # pr:2303-2310
SWEEP_CUT_H = 25.0  # L0-A's 3-point sweep above this: the 2-point grid everywhere (pr:2323-2328)
FULL_POINTS, L2_POINTS = 3, 2
CRASH_RECURS = 2  # a crash, then the same on its one re-run (A12; runner.p1.ONE_RERUN)
MIN_DATASETS_PER_DOMAIN = 2  # D section 1 item 17
ARMS = ("jepa", "sup")  # the trained arms; an anchor trains Arm P only (P6)
# G-18: P1's smoke covered 50 shapes (8 slots x the timing shape and SHAPE_COMBOS, plus the two
# anchors); the P2-P6 smokes cover each in-grid cell's two arms and the two anchors (P2 18, P3 6,
# P4 6, P5 18 or 12 at L1, P6 2: 50 at L0, 44 at L1).
P1_SMOKE_SHAPES = len(P1_SLOTS) * (1 + len(SHAPE_COMBOS)) + len(GRID_ANCHORS)

G3_JSON = Path("g3/g3.json")
INPUTS_SHA256 = Path("g3/inputs.sha256")
THROUGHPUT_REF = Path("throughput_ref.csv")

Reason = Literal["ok", "budget_l2c", "time_cap_lt_50", "peak_gt_3.3gib", "oom_mb64", "crash_recurs"]
REASONS = get_args(Reason)


# --------------------------------------------------------------------------- refusals


class G3Refused(Exception):
    """G3 cannot decide from what it was given; the message says what must happen first."""


class MicroBatchNeeded(G3Refused):
    """X6 / G-9: no micro-batch within 3.3 GiB yet, and a smaller one is untried ("M4 needed")."""


class AlternateNeeded(G3Refused):
    """RD-D7: TAB ID needs a tabular alternate that has not had its P1 treatment yet."""


class PilotBudgetTrigger(G3Refused):
    """DM section 5 trigger 2: no combination passes, fewer than 2 tabular rows remain, or a
    domain keeps fewer than 2 datasets. The switch to the fallback is the user's ruling."""

    def __init__(self, message: str, rows: Iterable[G3Row] = ()) -> None:
        super().__init__(message)
        self.rows = tuple(rows)


# --------------------------------------------------------------------------- the record's types


@dataclass(frozen=True)
class G3Row:
    """One combination tried: its two tests and whether both pass."""

    combo: str
    test_i_h: float
    test_ii_h: float
    passed: bool


@dataclass(frozen=True)
class G3Cell:
    """One of the 26 cells (R19), with what ``cells.csv`` publishes for it (G-20). The planned
    figures are Task 18's ``CellPlan`` columns: one final run of each arm, one sweep point of
    each arm, one probed checkpoint's GPU stage, the attentive delta. An anchor has no Arm S
    (``micro_batch_S`` 0, its S columns 0). A dropped tabular primary that TAB ID found
    unmeasurable (crash, OOM, VRAM, time-cap) has 0 in every measured field."""

    cell_id: str
    in_grid: bool
    n_test: int
    epoch_cap: int
    micro_batch_P: int
    micro_batch_S: int
    planned_gpu_h_P: float
    planned_gpu_h_S: float
    planned_sweep_point_h_P: float
    planned_sweep_point_h_S: float
    planned_eval_ckpt_h: float
    planned_att_h: float


@dataclass(frozen=True)
class TabCheck:
    """One tabular slot's TAB ID verdict."""

    slot: str
    feasible: bool
    reason: Reason

    def __post_init__(self) -> None:
        if self.reason not in REASONS:
            raise ValueError(f"{self.slot}: TAB ID reason {self.reason!r} not in {REASONS}")
        if self.feasible != (self.reason == "ok"):
            raise ValueError(f"{self.slot}: feasible={self.feasible} with reason {self.reason!r}")


@dataclass(frozen=True)
class G3Result:
    """The G3 record (05 G3 step 6; pr:2338-2342).

    ``rows``: every combination tried, in walk order; ``choice``: the first that passes;
    ``sweep_points``: the chosen grid's (2 at L2 or under the 25 h cut, else 3); ``dropped``: the
    L1 drop when the choice is at L1 or L2; ``swaps``: TAB swaps (primary -> alternate) and the
    SC choice (``sc35`` -> ``sc35b``/``sc35c``, absent at SC-A); ``cells``: the 26 cells after
    the swaps and before any drop; ``caps``: the tabular time-caps of the 26's tabular slots;
    ``one_class_domains``: the domains whose post-G3 grid cells' filed H2 predictions are all one
    class, so H2 scores at most ``h2_domains_max`` domains; ``d_factor``: the thermal discount D
    the projections used; ``tab``: TAB ID's verdicts, the primaries then each alternate it
    measured; ``longest_epoch_s``: the longest measured epoch a grid run trains (05:618); ``smoke_h``: the P2-P6
    phase smokes projected at P1's rate (G-18); ``slot_costs``: the L1 slot costs (pr:2313);
    ``sweep_3pt_h``: L0-A's 3-point sweep estimate behind the cut (pr:2323)."""

    rows: tuple[G3Row, ...]
    choice: str
    sweep_points: int
    dropped: str | None
    swaps: Mapping[str, str]
    cells: tuple[G3Cell, ...]
    caps: Mapping[str, int]
    one_class_domains: tuple[str, ...]
    h2_domains_max: int
    d_factor: float
    tab: tuple[TabCheck, ...]
    longest_epoch_s: float
    smoke_h: float
    slot_costs: Mapping[str, float] = MappingProxyType({})
    sweep_3pt_h: float | None = None

    def __post_init__(self) -> None:
        for name in ("swaps", "caps", "slot_costs"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        for name in ("rows", "cells", "one_class_domains", "tab"):
            object.__setattr__(self, name, tuple(getattr(self, name)))


# --------------------------------------------------------------------------- the walk's pure parts


def sweep_grid(sweep_3pt_l0a_h: float) -> int:
    """The sweep points at every level: 2 if L0-A's 3-point estimate exceeds 25 h, else 3."""
    return L2_POINTS if sweep_3pt_l0a_h > SWEEP_CUT_H else FULL_POINTS


def combinations(points: int, *, l0: bool = True) -> tuple[tuple[str, int], ...]:
    """``(name, sweep points)`` in walk order; L2 is on the 2-point grid. ``l0`` False when TAB ID
    already dropped a slot, which makes the drop L1's: no L0 combination exists."""
    return tuple(
        (f"{level}-{sc}", L2_POINTS if level == "L2" else points)
        for level in LEVELS
        if l0 or level != "L0"
        for sc in SC_SLUG
    )


def judge(combo: str, test_i_h: float, allin: float, reserve_h: float) -> G3Row:
    """Both tests for one combination: (i) as given; (ii) = the all-in projection plus the
    reserve spent before G3 (RD-D3)."""
    test_ii_h = allin + reserve_h
    return G3Row(combo, test_i_h, test_ii_h, test_i_h <= TEST_I_H and test_ii_h <= TEST_II_H)


def choose(rows: Sequence[G3Row]) -> G3Row:
    """The first row passing both tests; none fires the pilot-budget trigger."""
    for row in rows:
        if row.passed:
            return row
    raise PilotBudgetTrigger(
        f"no combination passes (i) <= {TEST_I_H} h and (ii) <= {TEST_II_H} h: the pilot-budget "
        "trigger fires (DM section 5 trigger 2); the user rules on the fallback",
        rows,
    )


def slot_cost(plans: Sequence[CellPlan], points: int) -> float:
    """pr:2313-2318: the projected GPU-h of every run a tabular slot adds, over its cells' plans:
    3 P and 5 S finals and ``points`` sweep points of each arm per cell (launches and the P
    point's truncation extraction inside, as ``CellPlan`` prices them), continuations 0 h."""
    return sum(
        len(P_SEEDS) * p.planned_gpu_h_P
        + len(S_SEEDS) * p.planned_gpu_h_S
        + points * (p.planned_sweep_point_h_P + p.planned_sweep_point_h_S)
        + CONTINUATIONS_H
        for p in plans
    )


def l1_drop(slot_costs: Mapping[str, float]) -> str:
    """The slot with the highest cost; a tie goes to the slug first in byte order."""
    if not slot_costs:
        raise ValueError("no slot costs")
    return max(sorted(slot_costs, key=str.encode), key=slot_costs.__getitem__)


def one_class_domains(
    cell_ids: Iterable[str], predictions: Sequence[Mapping[str, str]]
) -> tuple[str, ...]:
    """The domains (``DOMAIN_ORDER``) whose cells among ``cell_ids`` all carry the same filed
    ``h2_predicted_positive`` (05 G3 step 6)."""
    by_cell = {r["cell_id"]: r for r in predictions}
    classes: dict[str, set[str]] = {}
    for cid in cell_ids:
        row = by_cell.get(cid)
        if row is None:
            raise ValueError(f"{cid}: no filed prediction in predictions-v1.csv")
        value = row["h2_predicted_positive"]
        if value not in ("true", "false"):
            raise ValueError(f"{cid}: h2_predicted_positive {value!r} is not true/false")
        classes.setdefault(row["domain"], set()).add(value)
    return tuple(d for d in DOMAIN_ORDER if len(classes.get(d, ())) == 1)


@functools.cache
def _cell(cell_id: str) -> Cell:
    return Cell.of(cell_id)


def check_domains(cell_ids: Iterable[str]) -> None:
    """D section 1 item 17: every domain keeps >= 2 in-grid datasets, or the pilot-budget trigger
    fires (pr:2225-2226)."""
    datasets: dict[str, set[str]] = {d: set() for d in DOMAIN_ORDER}
    for cid in cell_ids:
        cell = _cell(cid)
        datasets.setdefault(cell.domain, set()).add(cell.dataset)
    short = {d: sorted(s) for d, s in datasets.items() if len(s) < MIN_DATASETS_PER_DOMAIN}
    if short:
        raise PilotBudgetTrigger(
            f"fewer than {MIN_DATASETS_PER_DOMAIN} in-grid datasets per domain: {short}; the "
            "pilot-budget trigger fires (D section 1 item 17)"
        )


def smoke_projection_h(spent_smoke_h: float, n_grid_cells: int) -> float:
    """G-18: the P2-P6 phase smokes still to run, at P1's measured smoke rate: P1's
    ``reserve/phase-smoke`` spend over its 50 shapes, times the grid's shapes (each in-grid
    cell's two arms and the two anchors: 50 at L0, 44 at L1)."""
    return spent_smoke_h * (len(ARMS) * n_grid_cells + len(GRID_ANCHORS)) / P1_SMOKE_SHAPES


# --------------------------------------------------------------------------- micro-batches (X6)


def _base_run_id(dataset: str, backbone: str, arm: str) -> str:
    """The P1 run behind a rates key, the one ``gen_configs --phase p1mb --retry`` takes: the
    timing run for (b1, jepa), else the shape run."""
    if f"{dataset}__{backbone}" == SMOKE_CELL and arm == "jepa":
        raise G3Refused(
            f"{dataset} {backbone} {arm} is measured by the smoke pair, which has no micro-batch "
            "retry (runner.p1.write_p1mb): the user rules"
        )
    if (backbone, arm) == ("b1", "jepa"):
        return str(RunId("p1", dataset, backbone, arm, 0))
    return str(RunId("p1", dataset, backbone, arm, 0, "shape"))


def _measured_mbs(rates: Rates, dataset: str, backbone: str, arm: str) -> list[int]:
    src = SC_VARIANTS.get(dataset, dataset)
    return sorted(mb for (ds, b, a, mb) in rates.rows if (ds, b, a) == (src, backbone, arm))


def _micro_batch(rates: Rates, dataset: str, backbone: str, arm: str) -> int | None:
    """A21's micro-batch (``Rates.micro_batch``), or ``None`` when every micro-batch down to 64
    was measured above 3.3 GiB. A smaller one still untried is X6's "M4 needed"."""
    mb = rates.micro_batch(dataset, backbone, arm)
    if mb is not None:
        return mb
    tried = _measured_mbs(rates, dataset, backbone, arm)
    lower = [m for m in MICRO_BATCHES if m < min(tried)]
    if lower:
        src = SC_VARIANTS.get(dataset, dataset)
        rid = _base_run_id(src, backbone, arm)
        raise MicroBatchNeeded(
            f"M4 needed: {src} {backbone} {arm} has no micro-batch within {VRAM_LIMIT_GIB} GiB "
            f"(measured at {tried[::-1]}): run `gen_configs --phase p1mb --retry {rid}:{lower[0]}`"
            ", its p1mb queue row, then P1's rates again (X6; G-9)"
        )
    return None


def _slot_peak_gib(rates: Rates, slot: str) -> float | None:
    """The largest measured peak over the slot's (family, arm) keys at A21's micro-batch, or at
    the smallest one measured where none fits; ``None`` when no peak was measured (the CPU)."""
    peaks = []
    for b in BACKBONES:
        for arm in ARMS:
            mb = _micro_batch(rates, slot, b, arm)
            mb = min(_measured_mbs(rates, slot, b, arm)) if mb is None else mb
            peak = rates.rows[(slot, b, arm, mb)].peak_vram_bytes
            if peak is not None:
                peaks.append(peak / GIB)
    return max(peaks) if peaks else None


# --------------------------------------------------------------------------- TAB ID


def tab_measured(
    slot: str,
    *,
    rates: Rates,
    peaks_gib: Mapping[str, float | None],
    crashes: Mapping[str, int],
    caps: Mapping[str, int | None],
    ooms: frozenset[str] | set[str] = frozenset(),
) -> Reason | None:
    """TAB ID's measured clauses, in order: a crash that recurred on its one re-run; OOM even at
    micro-batch 64; a peak above 3.3 GiB at the G3 micro-batch; a time-cap below 50 epochs (or
    none). ``None`` when the slot passes all four, so the budget clause can price it."""
    if crashes.get(slot, 0) >= CRASH_RECURS:
        return "crash_recurs"
    if slot in ooms:
        return "oom_mb64"
    if not any(key[0] == slot for key in rates.rows):
        raise ValueError(f"{slot}: no P1 rate, so TAB ID cannot judge it")
    peak = peaks_gib.get(slot)
    if peak is not None and peak > VRAM_LIMIT_GIB:
        return "peak_gt_3.3gib"
    cap = caps.get(slot)
    if cap is None or cap < TABULAR_CAP_FLOOR:
        return "time_cap_lt_50"
    return None


def tab_id(
    slot: str,
    *,
    rates: Rates,
    peaks_gib: Mapping[str, float | None],
    crashes: Mapping[str, int],
    caps: Mapping[str, int | None],
    ooms: frozenset[str] | set[str] = frozenset(),
    l2c: Callable[[str], bool],
) -> TabCheck:
    """D section 1 item 13 (05:637-679; pr:2227-2249): the measured clauses
    (``tab_measured``), then the budget clause ``l2c(slot)``: does L2-C with that slot and the
    cheapest other tabular primary pass both tests? It is called only for a slot the
    measurements leave priceable."""
    reason = tab_measured(
        slot, rates=rates, peaks_gib=peaks_gib, crashes=crashes, caps=caps, ooms=ooms
    )
    if reason is None:
        reason = "ok" if l2c(slot) else "budget_l2c"
    return TabCheck(slot, reason == "ok", reason)


def tab_replacements(
    checks: Sequence[TabCheck], alternates: Mapping[str, TabCheck]
) -> tuple[Mapping[str, str], str | None, bool]:
    """``(swaps, dropped, trigger)``: each infeasible primary, in order, takes the first feasible
    alternate not yet taken, higgs then aloi; with none left it is dropped (the first drop is L1's
    drop); fewer than 2 tabular rows left fires the trigger. ``alternates`` holds the alternates
    TAB ID measured (one not needed may be absent)."""
    swaps: dict[str, str] = {}
    drops: list[str] = []
    for check in checks:
        if check.feasible:
            continue
        alt = next(
            (
                a
                for a in TAB_ALTERNATES
                if a in alternates and alternates[a].feasible and a not in swaps.values()
            ),
            None,
        )
        if alt is None:
            drops.append(check.slot)
        else:
            swaps[check.slot] = alt
    return swaps, (drops[0] if drops else None), len(checks) - len(drops) < 2


# --------------------------------------------------------------------------- the walk


@dataclass
class _Pricer:
    """The cost model bound to one G3's inputs."""

    rates: Rates
    pilots: Mapping[str, SPilot]
    eval_timing: Mapping
    budget_csv: Path
    reserve_h: float

    def cells(self, sc: str, tab_slots: Sequence[str]) -> tuple[Cell, ...]:
        """TS, SC, AudioMNIST, the tabular slots, then the anchors."""
        slots = (*TS_SLOTS, SC_SLUG[sc], AUDIOMNIST, *tab_slots)
        grid = (f"{s}__{b}" for s in slots for b in BACKBONES)
        return tuple(_cell(c) for c in (*grid, *GRID_ANCHORS))

    def plans(self, cells: Sequence[Cell]) -> tuple[CellPlan, ...]:
        return cell_plans(self.rates, cells, self.pilots, eval_timing=self.eval_timing)

    def row(self, name: str, cells: tuple[Cell, ...], points: int) -> G3Row:
        combo = Combo(name, cells, points)
        kw = {"eval_timing": self.eval_timing}
        i = test_i(self.budget_csv, matrix_h(combo, self.rates, self.pilots, **kw))
        allin = allin_h(combo, self.rates, self.pilots, self.budget_csv, **kw)
        return judge(name, i, allin, self.reserve_h)

    def slot_cost(self, slot: str, points: int) -> float:
        return slot_cost(self.plans([_cell(f"{slot}__{b}") for b in BACKBONES]), points)

    def l2c(self, slot: str, partner: str | None) -> bool:
        """L2-C with ``slot`` and ``partner`` (the cheapest other primary) passes both tests."""
        tab = (slot,) if partner is None else (slot, partner)
        return self.row("L2-C", self.cells("C", tab), L2_POINTS).passed


def _cheapest(cost2: Mapping[str, float], pool: Iterable[str], slot: str) -> str | None:
    """The cheapest slot of ``pool`` other than ``slot`` by 2-point slot cost (ties: byte
    order), or ``None``."""
    others = sorted((p for p in pool if p != slot), key=str.encode)
    return min(others, key=cost2.__getitem__) if others else None


def _tab(
    pricer: _Pricer, crashes: Mapping[str, int], ooms: frozenset[str]
) -> tuple[list[TabCheck], dict[str, TabCheck], dict[str, int | None]]:
    """TAB ID over the primaries, then over as many alternates as the infeasible primaries need
    (each measured first: RD-D7). Returns the primaries' checks, the alternates' and the caps."""
    rates = pricer.rates
    peaks: dict[str, float | None] = {}
    caps: dict[str, int | None] = {}

    def measure(slot: str) -> Reason | None:
        if crashes.get(slot, 0) < CRASH_RECURS and slot not in ooms:
            peaks[slot] = _slot_peak_gib(rates, slot)
            fits = peaks[slot] is None or peaks[slot] <= VRAM_LIMIT_GIB
            caps[slot] = rates.tab_cap(slot) if fits else None
        return tab_measured(
            slot, rates=rates, peaks_gib=peaks, crashes=crashes, caps=caps, ooms=ooms
        )

    def check(slot: str, pool: Sequence[str], cost2: Mapping[str, float]) -> TabCheck:
        def l2c(s: str) -> bool:
            return pricer.l2c(s, _cheapest(cost2, pool, s))

        return tab_id(
            slot, rates=rates, peaks_gib=peaks, crashes=crashes, caps=caps, ooms=ooms, l2c=l2c
        )

    measured = {s: measure(s) for s in TAB_PRIMARIES}
    priceable = [s for s in TAB_PRIMARIES if measured[s] is None]
    cost2 = {s: pricer.slot_cost(s, L2_POINTS) for s in priceable}
    primaries = [check(s, priceable, cost2) for s in TAB_PRIMARIES]
    feasible = [c.slot for c in primaries if c.feasible]
    needed = sum(not c.feasible for c in primaries)
    alternates: dict[str, TabCheck] = {}
    for alt in TAB_ALTERNATES:
        if sum(c.feasible for c in alternates.values()) >= needed:
            break
        if crashes.get(alt, 0) < CRASH_RECURS and alt not in ooms:
            _require_measured(rates, alt)
        reason = measure(alt)
        if reason is None:
            if alt not in pricer.pilots:
                raise AlternateNeeded(
                    f"TAB ID needs {alt}'s S pilot (RD-D7, the p1c second step): run "
                    f"`gen_configs --phase p1c --alternate {alt} --tab-caps PATH` with its "
                    f"time-cap {caps[alt]} epochs, queue p1c, then G3 again"
                )
            if not feasible:
                raise G3Refused(
                    f"every tabular primary is infeasible, so L2-C has no cheapest primary to "
                    f"price {alt} with: the user rules"
                )
            cost2[alt] = pricer.slot_cost(alt, L2_POINTS)
        alternates[alt] = check(alt, feasible, cost2)
    return primaries, alternates, caps


def _require_measured(rates: Rates, alt: str) -> None:
    """RD-D7: an alternate is judged only after its full P1 treatment (timing run and the 5
    shape combinations)."""
    have = {(ds, b, a) for (ds, b, a, _) in rates.rows}
    missing = [(b, a) for b in BACKBONES for a in ARMS if (alt, b, a) not in have]
    if missing:
        raise AlternateNeeded(
            f"TAB ID needs {alt}'s P1 treatment (RD-D7): run `gen_configs --phase p1c --alternate "
            f"{alt}`, queue p1c, rewrite P1's rates, then G3 again (no P1 rate for {missing})"
        )


def _layer_epoch_cap(layers_root: Path, dataset: str) -> int | None:
    path = repo_path(layers_root) / "datasets" / f"{dataset}.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))["dataset"]["epoch_cap"]


def _n_test(manifests_dir: Path, dataset: str) -> int:
    manifest = json.loads((repo_path(manifests_dir) / f"{dataset}.json").read_text("utf-8"))
    return int(manifest["split_counts"]["test"])


def _g3_cells(
    rates: Rates,
    cells: Sequence[Cell],
    plans: Mapping[str, CellPlan],
    in_grid: set[str],
    caps: Mapping[str, int],
    layers_root: Path,
    manifests_dir: Path,
) -> tuple[G3Cell, ...]:
    """G-20's per-cell fields for the 26, sorted by cell_id bytes. A cell without a plan (a
    dropped primary that TAB ID found unmeasurable) carries 0 in every measured field."""
    out = []
    for cell in sorted(cells, key=lambda c: c.cell_id.encode()):
        ds, b = cell.dataset, cell.backbone
        layer_cap = _layer_epoch_cap(layers_root, ds)
        cap = layer_cap if layer_cap is not None else caps.get(ds, 0)
        plan = plans.get(cell.cell_id)
        if plan is None:
            mb_p = mb_s = 0
            figures = (0.0,) * 6
        else:
            if cap != p_epochs(rates, cell):
                raise ValueError(
                    f"{cell.cell_id}: epoch cap {cap} in the layer differs from the "
                    f"{p_epochs(rates, cell)} the projection used"
                )
            mb_p = _micro_batch(rates, ds, b, "jepa") or 0
            mb_s = 0 if cell.is_anchor else (_micro_batch(rates, ds, b, "sup") or 0)
            figures = (
                plan.planned_gpu_h_P,
                plan.planned_gpu_h_S,
                plan.planned_sweep_point_h_P,
                plan.planned_sweep_point_h_S,
                plan.planned_eval_ckpt_h,
                plan.planned_att_h,
            )
        out.append(
            G3Cell(
                cell.cell_id,
                cell.cell_id in in_grid,
                _n_test(manifests_dir, ds),
                cap,
                mb_p,
                mb_s,
                *figures,
            )
        )
    return tuple(out)


def _longest_epoch_s(rates: Rates, cells: Sequence[Cell], in_grid: set[str]) -> float:
    """05:618: the longest measured epoch (``RateRow.epoch_s``) of any run the grid trains, the
    in-grid cells' two arms and the anchors' Arm P, at their micro-batch; an SC variant's is
    sc35's row, its upper bound."""
    return max(
        rates.row(c.dataset, c.backbone, arm).epoch_s
        for c in cells
        if c.is_anchor or c.cell_id in in_grid
        for arm in (("jepa",) if c.is_anchor else ARMS)
    )


def walk(
    rates: Rates,
    pilots: Mapping[str, SPilot],
    predictions: Sequence[Mapping[str, str]],
    budget_csv: Path,
    *,
    eval_timing: Mapping,
    reserve_h: float,
    layers_root: Path = CONFIGS,
    manifests_dir: Path = REPO_ROOT / "data/manifests",
    crashes: Mapping[str, int] = MappingProxyType({}),
    ooms: frozenset[str] = frozenset(),
) -> G3Result:
    """Gate 3 on P1's measurements (module docstring, steps 1-6). ``pilots`` maps each slot to
    its S pilot (an SC variant uses sc35's; a measured alternate its own); ``predictions`` is
    ``analysis.frozen.load_predictions()``; ``budget_csv`` the ledger, for rows 1-3 spent and
    P1's phase smoke; ``reserve_h`` the reserve spent before G3 (RD-D3). ``crashes`` and
    ``ooms`` are TAB ID's failure inputs (``tab_failures``)."""
    if not (math.isfinite(reserve_h) and reserve_h >= 0):
        raise ValueError(f"reserve_h must be finite and >= 0, got {reserve_h!r}")
    pricer = _Pricer(rates, pilots, eval_timing, Path(budget_csv), reserve_h)

    # 1. Micro-batches of every non-tabular key the grid trains (X6): a None stops G3 here.
    for slot in (*TS_SLOTS, SC_SOURCE, AUDIOMNIST):
        for b in BACKBONES:
            for arm in ARMS:
                if _micro_batch(rates, slot, b, arm) is None:
                    raise G3Refused(
                        f"{slot} {b} {arm}: out of memory down to micro-batch 64; only a tabular "
                        "slot can be dropped for it (TAB ID): the user rules"
                    )
    for anchor in GRID_ANCHORS:
        ds, b = anchor.split("__")
        if _micro_batch(rates, ds, b, "jepa") is None:
            raise G3Refused(f"{anchor}: out of memory down to micro-batch 64: the user rules")

    # 2. TAB ID.
    primaries, alternates, caps = _tab(pricer, crashes, ooms)
    tab_swaps, tab_drop, trigger = tab_replacements(primaries, alternates)
    if trigger:
        raise PilotBudgetTrigger(
            f"fewer than 2 feasible tabular rows remain after TAB ID "
            f"({[(c.slot, c.reason) for c in (*primaries, *alternates.values())]}): the "
            "pilot-budget trigger fires (pr:2237-2238)"
        )
    tab = (*primaries, *alternates.values())
    priceable = {c.slot for c in tab if c.reason in ("ok", "budget_l2c")}
    tab_slots = tuple(tab_swaps.get(s, s) for s in TAB_PRIMARIES)  # the alternate takes the place
    grid_tab = tuple(s for s in tab_slots if s != tab_drop)

    # 3. The sweep cut, once, on L0-A (the grid before any level's cut).
    s3 = sweep_h(pricer.plans(pricer.cells("A", grid_tab)), FULL_POINTS)
    points = sweep_grid(s3)

    # 4. The L1 drop: TAB ID's, or the costliest slot.
    slot_costs = {s: pricer.slot_cost(s, points) for s in tab_slots if s in priceable}
    drop = tab_drop if tab_drop is not None else l1_drop(slot_costs)

    # 5. The walk: every combination priced, the first passing one taken.
    rows = []
    for name, pts in combinations(points, l0=tab_drop is None):
        level, sc = name.split("-")
        slots = tab_slots if level == "L0" else tuple(s for s in tab_slots if s != drop)
        rows.append(pricer.row(name, pricer.cells(sc, slots), pts))
    chosen = choose(rows)
    level, sc = chosen.combo.split("-")
    dropped = None if level == "L0" else drop
    sweep_points = dict(combinations(points, l0=tab_drop is None))[chosen.combo]

    # 6. The record.
    cells = pricer.cells(sc, tab_slots)  # post-swap, pre-drop: the 26 (R19)
    in_grid = {c.cell_id for c in cells if not c.is_anchor and c.dataset != dropped}
    check_domains(in_grid)
    one = one_class_domains(sorted(in_grid), predictions)
    plannable = [c for c in cells if c.dataset != tab_drop or tab_drop in priceable]
    plans = {p.cell_id: p for p in pricer.plans(plannable)}
    tab_caps = {s: c for s in tab_slots if (c := caps.get(s)) is not None}
    swaps = {**tab_swaps, **({SC_SOURCE: SC_SLUG[sc]} if SC_SLUG[sc] != SC_SOURCE else {})}
    return G3Result(
        rows=tuple(rows),
        choice=chosen.combo,
        sweep_points=sweep_points,
        dropped=dropped,
        swaps=swaps,
        cells=_g3_cells(rates, cells, plans, in_grid, tab_caps, layers_root, manifests_dir),
        caps=tab_caps,
        one_class_domains=one,
        h2_domains_max=len(DOMAIN_ORDER) - len(one),
        d_factor=rates.d,
        tab=tab,
        longest_epoch_s=_longest_epoch_s(rates, cells, in_grid),
        smoke_h=smoke_projection_h(spent_h(budget_csv, PHASE_SMOKE_CATEGORY), len(in_grid)),
        slot_costs=slot_costs,
        sweep_3pt_h=s3,
    )


# --------------------------------------------------------------------------- P1 completeness


def _is_tab_timing_or_shape(rid: RunId) -> bool:
    """A tabular slot's timing run (b1 jepa, no suffix) or shape run, at any micro-batch."""
    tabular = rid.dataset in (*TAB_PRIMARIES, *TAB_ALTERNATES)
    timing = rid.suffix is None and (rid.backbone, rid.arm) == ("b1", "jepa")
    return rid.phase == "p1" and tabular and (timing or rid.suffix == "shape")


def _tab_runs(runs_root: Path, queues: Sequence[Path]) -> list[tuple[RunId, dict]]:
    """The tabular timing and shape runs of ``queues`` that have a status, in queue order."""
    out = []
    for queue in queues:
        for row in read_queue(Path(queue)):
            if row.kind != "train":
                continue
            rid = parse_run_id(row.run_id)
            status = read_status(Path(runs_root) / row.run_id)
            if _is_tab_timing_or_shape(rid) and status is not None:
                out.append((rid, status))
    return out


def _causes(status: Mapping[str, Any]) -> list[str]:
    return [h.get("cause") for h in status.get("history", [])]


def _crash_count(status: Mapping[str, Any]) -> int:
    return _causes(status).count("crash")


def _oom_at_64(rid: RunId, status: Mapping[str, Any]) -> bool:
    causes = _causes(status)
    return (
        rid.micro_batch == MB_VALUES[-1] and status["state"] == "failed" and causes[-1:] == ["oom"]
    )


def tab_failures(
    runs_root: Path, queues: Sequence[Path]
) -> tuple[Mapping[str, int], frozenset[str]]:
    """TAB ID's failure inputs from the queues' run statuses: per tabular slot, the most crashes
    one of its timing or shape runs had (TAB ID needs 2: a crash recurring on its one re-run);
    and the slots with a ``-mb64`` run that failed out of memory."""
    crashes: dict[str, int] = {}
    ooms = set()
    for rid, status in _tab_runs(runs_root, queues):
        if n := _crash_count(status):
            crashes[rid.dataset] = max(crashes.get(rid.dataset, 0), n)
        if _oom_at_64(rid, status):
            ooms.add(rid.dataset)
    return MappingProxyType(crashes), frozenset(ooms)


def p1_pending(runs_root: Path, queues: Sequence[Path]) -> list[str]:
    """``analysis.p1.p1_complete`` with the two coverings of the module docstring: a run
    superseded by a lower ``-mbN`` retry of the same base that is done (or TAB-settled), and a
    tabular timing or shape run that failed TAB ID's way. ``[]`` lets G3 run."""
    pending = p1_complete(runs_root, queues)
    listed = [row.run_id for queue in queues for row in read_queue(Path(queue))]
    settled = {
        str(rid)
        for rid, st in _tab_runs(runs_root, queues)
        if st["state"] == "failed" and (_crash_count(st) >= CRASH_RECURS or _oom_at_64(rid, st))
    }
    finished = (set(listed) - set(pending)) | settled

    def covered(run_id: str) -> bool:
        if run_id in settled:
            return True
        try:
            rid = parse_run_id(run_id)
        except ValueError:
            return False  # a bench row (re-bench, eval timing): no retry covers it
        lower = [m for m in MB_VALUES if rid.micro_batch is None or m < rid.micro_batch]
        return rid.phase == "p1" and any(
            str(replace(rid, micro_batch=m)) in finished for m in lower
        )

    return [r for r in pending if not covered(r)]


# --------------------------------------------------------------------------- G2 in the ledger

_ENTRY_RE = re.compile(r"(?m)^## Entry ")
_EVENT_RE = re.compile(r"(?m)^- \*\*Event:\*\* (.*)$")
_OUTCOME_RE = re.compile(r"(?m)^- \*\*Outcome:\*\* (.*)$")
G2_PROCEED = "proceed, recorded as failed"


def g2_ledger_outcome(ledger_md: Path) -> str:
    """``"pass"`` or ``"proceed, recorded as failed"`` from the gate ledger's last G2 entry (its
    Event line starts with G2), or ``G3Refused`` (D G-10)."""
    entries = _ENTRY_RE.split(Path(ledger_md).read_text(encoding="utf-8"))[1:]
    g2 = [e for e in entries if (m := _EVENT_RE.search(e)) and re.match(r"G2\b", m.group(1))]
    if not g2:
        raise G3Refused(f"{ledger_md}: no G2 entry; G3 runs after G2 (D G-10)")
    m = _OUTCOME_RE.search(g2[-1])
    outcome = m.group(1).strip() if m else ""
    if re.match(r"pass\b", outcome, re.IGNORECASE):
        return "pass"
    if G2_PROCEED in outcome:
        return G2_PROCEED
    raise G3Refused(
        f"{ledger_md}: the last G2 entry's outcome is {outcome!r}; G3 needs pass or "
        f'"{G2_PROCEED}" (D G-10)'
    )


# --------------------------------------------------------------------------- g3.json


def _plain(obj: Any) -> Any:
    if isinstance(obj, (G3Row, G3Cell, TabCheck)):
        return {f.name: getattr(obj, f.name) for f in fields(obj)}
    if isinstance(obj, Mapping):
        return dict(obj)
    if isinstance(obj, tuple):
        return [_plain(x) for x in obj]
    return obj


def g3_json_bytes(result: G3Result) -> bytes:
    """g3.json: every field, keys sorted, floats as ``repr`` (exact round trip), no timestamp."""
    obj = {f.name: _plain(getattr(result, f.name)) for f in fields(G3Result)}
    return (json.dumps(obj, sort_keys=True, indent=1, allow_nan=False) + "\n").encode("utf-8")


def _record(cls: type, obj: Any, where: str) -> Any:
    """``cls`` (a record dataclass) from its JSON object, every field present and typed."""
    if not isinstance(obj, dict):
        raise TypeError(f"{where}: not an object")
    names = [f.name for f in fields(cls)]
    missing, extra = set(names) - set(obj), set(obj) - set(names)
    if missing or extra:
        raise ValueError(f"{where}: missing {sorted(missing)}, extra {sorted(extra)}")
    values = []
    for f in fields(cls):
        v = obj[f.name]
        kind = str(f.type)
        if kind == "float" and isinstance(v, (int, float)) and not isinstance(v, bool):
            v = float(v)
        elif kind == "int" and (isinstance(v, bool) or not isinstance(v, int)):
            raise ValueError(f"{where}.{f.name}: {v!r} is not an integer")
        elif kind == "bool" and not isinstance(v, bool):
            raise ValueError(f"{where}.{f.name}: {v!r} is not a boolean")
        elif kind == "str" and not isinstance(v, str):
            raise ValueError(f"{where}.{f.name}: {v!r} is not a string")
        values.append(v)
    return cls(*values)


def read_g3(path: Path) -> G3Result:
    """The exact inverse of ``write_g3``'s g3.json: the same types (tuples, read-only
    mappings) and the same floats, bit for bit."""
    where = str(path)
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    names = {f.name for f in fields(G3Result)}
    if not isinstance(obj, dict) or set(obj) != names:
        got = set(obj) if isinstance(obj, dict) else set()
        raise ValueError(f"{where}: missing {sorted(names - got)}, extra {sorted(got - names)}")
    s3 = obj["sweep_3pt_h"]
    return G3Result(
        rows=tuple(_record(G3Row, r, f"{where}:rows[{k}]") for k, r in enumerate(obj["rows"])),
        choice=obj["choice"],
        sweep_points=obj["sweep_points"],
        dropped=obj["dropped"],
        swaps=obj["swaps"],
        cells=tuple(_record(G3Cell, c, f"{where}:cells[{k}]") for k, c in enumerate(obj["cells"])),
        caps=obj["caps"],
        one_class_domains=tuple(obj["one_class_domains"]),
        h2_domains_max=obj["h2_domains_max"],
        d_factor=float(obj["d_factor"]),
        tab=tuple(_record(TabCheck, t, f"{where}:tab[{k}]") for k, t in enumerate(obj["tab"])),
        longest_epoch_s=float(obj["longest_epoch_s"]),
        smoke_h=float(obj["smoke_h"]),
        slot_costs={k: float(v) for k, v in obj["slot_costs"].items()},
        sweep_3pt_h=None if s3 is None else float(s3),
    )


def _display(path: Path) -> str:
    """A path as ``inputs.sha256`` lists it: relative to the repository when inside it."""
    path = Path(path).resolve()
    return path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else str(path)


def write_g3(
    result: G3Result,
    *,
    out_dir: Path,
    inputs: Sequence[Path],
    throughput_ref: Sequence[Mapping[str, str]],
) -> list[Path]:
    """The G3 outputs under the results directory ``out_dir`` (R12, D G-10), in this order:
    ``throughput_ref.csv`` (``g3_cost.ref_table``'s rows, ``REF_COLUMNS``, the raw pilot img/s:
    X8), ``g3/inputs.sha256`` (``<sha256>  <path>`` per input: the rates file, the thermal
    baseline, the ledger, the eval timing, the S-pilot summaries) and ``g3/g3.json`` last, so a
    present g3.json means a complete record. Never overwrites: an output already there with the
    same bytes is kept, one with other bytes refuses before anything is written. Returns the
    three paths."""
    out_dir = repo_path(out_dir)
    for k, row in enumerate(throughput_ref):
        if set(row) != set(REF_COLUMNS):
            raise ValueError(f"throughput_ref[{k}]: columns {sorted(row)} != {REF_COLUMNS}")
    ref = encode_csv_line(REF_COLUMNS) + b"".join(
        encode_csv_line([row[c] for c in REF_COLUMNS]) for row in throughput_ref
    )
    paths = dict.fromkeys(repo_path(p) for p in inputs)
    sums = "".join(f"{sha256_file(p)}  {_display(p)}\n" for p in paths).encode("utf-8")
    outputs = [
        (out_dir / THROUGHPUT_REF, ref),
        (out_dir / INPUTS_SHA256, sums),
        (out_dir / G3_JSON, g3_json_bytes(result)),
    ]
    for path, data in outputs:
        if path.exists() and path.read_bytes() != data:
            raise G3Refused(
                f"{path} exists with other bytes: G3 never overwrites an output (D G-10)"
            )
    for path, data in outputs:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_bytes(path, data)
    return [p for p, _ in outputs]
