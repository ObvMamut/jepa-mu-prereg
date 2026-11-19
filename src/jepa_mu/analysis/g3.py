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
   is L1's. Fewer than 2 tabular rows fire the pilot-budget trigger. The rule is applied
   mechanically even when every primary is infeasible (ratified reading): each takes the next
   unused feasible alternate, the one left is dropped, and 2 rows remain, so no trigger.
3. **The sweep cut** (pr:2323-2328). L0-A's 3-point sweep, computed once: above 25 h, the
   2-point sweep applies at every level. After a TAB drop there is no full L0-A, so the cut is
   computed on the post-drop grid (ratified reading).
4. **The L1 drop** (pr:2313-2318, an executor pin). The tabular slot with the highest slot cost.
   R-T28c: the slot cost is "the sum of the projected GPU-h of every run it would add" (pr:2315)
   and the cost model computes it itself: ``allin_h`` of L0-A (at the walk's sweep points) minus
   ``allin_h`` of L0-A without that slot's three cells. So it holds the finals with their
   launches, the Arm R launches and the slot's row-13 share, the sweeps with the P point's
   truncation extraction (ruling 1), continuations 0 h, and no formula is restated here. Ties go
   to the slug first in byte order, exactly: no tolerance (the filed tie rule).
5. **The walk** (pr:2319-2322). L0-A, L0-B, L0-C, L1-A, ... L2-C; L2 is L1 on the 2-point grid.
   All 9 combinations are priced and recorded (ratified reading of "(i) and (ii) for every
   combination tried"); G3 takes the first that passes (i) <= 180 h and (ii) <= 240 h. RD-D3 and
   R-T28b: (i) is ``g3_cost.test_i`` (the matrix plus rows 1-3 spent) and (ii) is
   ``g3_cost.test_ii`` (``allin_h``, i.e. (i) plus the sweeps and the continuations, plus the
   reserve the ledger shows spent before G3). None passing fires the pilot-budget trigger
   (``PilotBudgetTrigger``, carrying every row).
6. **The record.** At least 2 in-grid datasets per domain (D section 1 item 17), or the trigger
   fires. The domains whose filed H2 predictions over the post-G3 grid cells are all one class
   (05 G3 step 6), so H2 can score at most the others. The 26 cells after the swaps and before
   any drop (R19, X3), with the per-cell planned figures ``cells.csv`` publishes (G-20), copied
   from Task 18's ``CellPlan``. The longest measured epoch (05:618). The remaining phase smokes
   (G-18). The gate-3 SC record (amendment 1, pr:2174-2177; R-X11, ``ScRecord``): the chosen
   candidate, the s/epoch its runs were priced at, its block cost (R-T28c's marginal all-in) and
   the re-budgeted whole-grid total, the chosen row's (i) and (ii) as judged (pr:2157-2161).
   ``sc_record_lines`` is its one rendering, which the amendment-1 draft and the G3 gate block
   both print. ``write_g3`` writes it once, with its inputs' hashes and the
   throughput reference (R12, C G-13); ``read_g3`` is its exact inverse.

P1 completeness (D G-10, controller ruling 2). G3 runs only once every P1 row is done
(``p1_pending``). A base run superseded by a done ``-mbN`` retry counts as covered, and so does a
``-mb128`` superseded by a ``-mb64`` (``done_run``, the one helper for "the run or its done
retry"). A tabular slot's timing or shape run that failed the way TAB ID settles is covered too
(ratified reading): the prereg handles such a failure "by cause" (pr:2241-2244), so it is G3's
input, not a hole. R-T28a: one predicate (``tab_settled``) decides that for both ``p1_pending``
and ``tab_failures``. Only a ``failed`` run is settled, by its *counted* causes (a cause the queue
did not count, such as a suspend, says nothing about the run): a crash that recurred is the last
two counted causes being crashes; an OOM at 64 is a ``-mb64`` run whose last counted cause is an
OOM. A run that crashed and then finished ``done`` is not a failure at all.
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, get_args

import yaml

from jepa_mu.analysis.frozen import DOMAIN_ORDER, PREDICTIONS, load_predictions
from jepa_mu.analysis.g3_cost import (
    REF_COLUMNS,
    SC_VARIANTS,
    Cell,
    CellPlan,
    Combo,
    Rates,
    allin_h,
    cell_plans,
    matrix_h,
    p_epochs,
    pilot_for,
    s_epoch_wall_s,
    sweep_h,
    test_i,
    test_ii,
)
from jepa_mu.analysis.p1 import GIB, MICRO_BATCHES, VRAM_LIMIT_GIB, SPilot, p1_complete
from jepa_mu.runner.budget import TABULAR_CAP_FLOOR, anchor_dropped, spent_h
from jepa_mu.runner.p1 import MB_VALUES, SMOKE_RUN_IDS
from jepa_mu.runner.plan import BACKBONES, GRID_ANCHORS, SMOKE_CELL, RunId, parse_run_id
from jepa_mu.runner.queue import DONE_STATES, read_queue
from jepa_mu.runner.resolve import ANCHOR_PHASE, CONFIGS, REPO_ROOT, repo_path
from jepa_mu.runner.run import read_status
from jepa_mu.runner.smoke import CATEGORY as PHASE_SMOKE_CATEGORY
from jepa_mu.runner.smoke import DEVICES as SMOKE_DEVICES
from jepa_mu.runner.smoke import RESULTS as SMOKE_RESULTS
from jepa_mu.runner.smoke import smoke_shapes, smoke_targets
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


SC_EPOCH_KEYS = tuple(f"{b}/{arm}" for b in BACKBONES for arm in ARMS)  # ScRecord.s_per_epoch
SPricedBy = Literal["epoch", "cap_S_proj_wall"]
S_PRICED_BY = get_args(SPricedBy)


@dataclass(frozen=True)
class ScRecord:
    """The gate-3 SC record (amendment 1, pr:2174-2177; R-X11), less the already-filed μ, which
    the G3 block quotes verbatim from the predictions file next to it.

    ``candidate``: the chosen SpeechCommands candidate, ``sc35``, ``sc35b`` or ``sc35c``.

    ``s_priced_by``: how the walk priced the candidate's Arm S finals (``g3_cost.s_run_h``).
    ``"epoch"``: min(the S pilot's stop epoch x the S epoch, cap_S_proj_wall), RD-D1.
    ``"cap_S_proj_wall"``: the S pilot (sc35's, for every candidate) is censored, so every S
    final costs cap_S_proj_wall and no S epoch is read.

    ``s_per_epoch``: its measured s/epoch, per ``backbone/arm`` of the grid (``SC_EPOCH_KEYS``),
    exactly the value the walk priced with, never recomputed here (R-X11a).
    Arm P: ``Rates.epoch_s``, as ``g3_cost.p_run_h`` prices: P1's measured row at the thermal
    discount, RD-D2's ``sc_variant_epoch_s`` on sc35's decomposition for SC-B/C.
    Arm S: ``g3_cost.s_epoch_wall_s``. b1 is the S pilot's R13 median epoch / D (rescaled for
    SC-B/C, RD-D2) and b2/b3 the S shape rows. On the cap path it is None (``s_priced_by``).

    ``block_h``: the projected block cost, the SC cells' share of the choice's all-in by R-T28c's
    rule: ``allin_h`` of the choice minus ``allin_h`` of the choice without its three SC cells (so
    their finals, launches, sweep points and row-13 share). The reserve spent before G3 is in
    neither, so it cancels.

    ``test_i_h``, ``grid_total_h``: the re-budgeted whole-grid total, which pr:2157-2161 makes the
    two-threshold test, so the chosen row's (i) and (ii) as judged (R-X11b). (ii) includes the
    reserve spent before G3."""

    candidate: str
    s_priced_by: SPricedBy
    s_per_epoch: Mapping[str, float | None]
    block_h: float
    test_i_h: float
    grid_total_h: float

    def __post_init__(self) -> None:
        if self.candidate not in SC_SLUG.values():
            raise ValueError(
                f"SC record: candidate {self.candidate!r} not in {tuple(SC_SLUG.values())}"
            )
        if self.s_priced_by not in S_PRICED_BY:
            raise ValueError(f"SC record: s_priced_by {self.s_priced_by!r} not in {S_PRICED_BY}")
        if set(self.s_per_epoch) != set(SC_EPOCH_KEYS):
            raise ValueError(
                f"SC record: s/epoch for {sorted(self.s_per_epoch)}, not {list(SC_EPOCH_KEYS)}"
            )
        epochs = {k: self.s_per_epoch[k] for k in SC_EPOCH_KEYS}  # one order, however it was built
        for key, s in epochs.items():
            unpriced = key.endswith("/sup") and self.s_priced_by == "cap_S_proj_wall"
            if (s is None) != unpriced:
                raise ValueError(
                    f"SC record: s/epoch {key} is {s!r} with Arm S priced by {self.s_priced_by!r} "
                    "(None exactly for the Arm S keys of the cap path)"
                )
        object.__setattr__(self, "s_per_epoch", MappingProxyType(epochs))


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
    phase smokes projected at P1's rate (G-18); ``sc``: the gate-3 SC record (amendment 1,
    R-X11; ``ScRecord``); ``slot_costs``: the L1 slot costs (pr:2313,
    R-T28c: each slot's marginal all-in on L0-A);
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
    sc: ScRecord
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


def judge(combo: str, test_i_h: float, test_ii_h: float) -> G3Row:
    """Both tests for one combination (pr:2303-2310): (i) <= 180 h and (ii) <= 240 h, the two
    figures as ``g3_cost.test_i`` and ``g3_cost.test_ii`` give them (RD-D3)."""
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


def l1_drop(slot_costs: Mapping[str, float]) -> str:
    """The slot with the highest cost; a tie goes to the slug first in byte order. Exact: the
    filed tie rule has no tolerance, so two costs one ulp apart are not a tie."""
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


@functools.cache
def p1_smoke_shapes() -> int:
    """The shapes P1's phase smoke ran (``runner.smoke.smoke_targets("p1")``: 50)."""
    return len(smoke_targets("p1"))


def smoke_projection_h(spent_smoke_h: float, n_grid_cells: int) -> float:
    """G-18 (ratified reading; an engineering gap, never part of test (ii)): the P2-P6 phase
    smokes still to run, at P1's measured smoke rate. P1's ``reserve/phase-smoke`` spend over its
    shapes (``p1_smoke_shapes``, 50), times the grid's shapes: each in-grid cell's two arms and
    the two anchors, 2n + 2 (P2 18, P3 6, P4 6, P5 18 or 12 at L1, P6 2: 50 at L0, 44 at L1)."""
    shapes = len(ARMS) * n_grid_cells + len(GRID_ANCHORS)
    return spent_smoke_h * shapes / p1_smoke_shapes()


GRID_SMOKE_PHASES = ("p2", "p3", "p4", "p5", "p6")  # the phases smoke_projection_h prices


def phase_smoked(phase: str, *, root: Path = REPO_ROOT) -> bool:
    """R-T24a, R-T24g: ``root/results/smoke/{phase}.json`` exists with ``pass`` true and
    ``device`` ``cuda``. A failed or aborted smoke is still to run (its spent attempts stay in the
    ledger, so in RD-D8's ``spent``); so is a passed CPU smoke, which charges nothing (the smoke
    ledgers only its CUDA children), so the phase's share of ``smoke_h`` is still to be paid."""
    path = Path(root) / SMOKE_RESULTS / f"{phase}.json"
    if not path.is_file():
        return False
    doc = json.loads(path.read_text(encoding="utf-8"))
    passed, device = doc.get("pass"), doc.get("device")
    if passed is not True and passed is not False:  # the JSON literal itself (1 is not true)
        raise ValueError(f"{path}: 'pass' is {passed!r}, not a boolean")
    if device not in SMOKE_DEVICES:
        raise ValueError(f"{path}: 'device' is {device!r}, not one of {SMOKE_DEVICES}")
    return passed and device == "cuda"


def remaining_smoke_h(smoke_h: float, n_grid_cells: int, *, root: Path = REPO_ROOT) -> float:
    """R-T24a: the part of G3's ``smoke_h`` (``smoke_projection_h``, every P2-P6 smoke) still to
    run, the RD-D8 projection's unscaled ``smoke`` term:
    ``smoke_h * sum(n(p) for p not smoked) / sum(n(p))``, n(p) the shapes of phase p's queue under
    ``root`` (``runner.smoke.smoke_shapes``) and "smoked" ``phase_smoked``.

    Why per phase: a smoke that ran is in ``spent`` already (``phase_projection`` sums the whole
    ledger), so adding all of ``smoke_h`` again counts it twice, and the extra hours can turn a
    ``none`` ladder plan into ``propose`` and drop the b3 anchor. Refuses (``ValueError``) unless
    the queues hold exactly the 2n + 2 shapes ``smoke_projection_h`` priced, so the fraction is of
    the same shapes; a missing queue file raises ``FileNotFoundError``.

    Once ladder item 1 has run (RD-C6: ``runner.grid.drop_anchor_b3``; read by
    ``runner.budget.anchor_dropped``, the projection's own predicate), P6's queue has no b3
    shape: the queues then hold 2n + 1, and the b3 shape's share of ``smoke_h`` is no longer to
    run, so the fraction stays over the 2n + 2 priced."""
    shapes = {p: len(smoke_shapes(p, root=root)) for p in GRID_SMOKE_PHASES}
    total = sum(shapes.values())
    priced = len(ARMS) * n_grid_cells + len(GRID_ANCHORS)
    anchor_queue = Path(root) / CONFIGS / "queues" / f"{ANCHOR_PHASE}a.csv"
    dropped = int(anchor_dropped(anchor_queue))  # ladder item 1 (RD-C6)
    if total + dropped != priced:
        raise ValueError(
            f"the P2-P6 queues under {root} hold {total} smoke shapes {shapes}, but G3's smoke_h "
            f"priced {priced} (2 x {n_grid_cells} in-grid cells + {len(GRID_ANCHORS)} anchors"
            f"{', the b3 anchor dropped by ladder item 1' if dropped else ''})"
        )
    todo = sum(n for p, n in shapes.items() if not phase_smoked(p, root=root))
    return smoke_h * todo / priced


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

    def cells(self, sc: str, tab_slots: Sequence[str]) -> tuple[Cell, ...]:
        """TS, SC, AudioMNIST, the tabular slots, then the anchors."""
        slots = (*TS_SLOTS, SC_SLUG[sc], AUDIOMNIST, *tab_slots)
        grid = (f"{s}__{b}" for s in slots for b in BACKBONES)
        return tuple(_cell(c) for c in (*grid, *GRID_ANCHORS))

    def plans(self, cells: Sequence[Cell]) -> tuple[CellPlan, ...]:
        return cell_plans(self.rates, cells, self.pilots, eval_timing=self.eval_timing)

    def allin_of(self, name: str, cells: tuple[Cell, ...], points: int) -> float:
        combo = Combo(name, cells, points)
        return allin_h(
            combo, self.rates, self.pilots, self.budget_csv, eval_timing=self.eval_timing
        )

    def allin(self, sc: str, tab_slots: Sequence[str], points: int) -> float:
        return self.allin_of(f"SC-{sc}", self.cells(sc, tab_slots), points)

    def row(self, name: str, cells: tuple[Cell, ...], points: int) -> G3Row:
        """RD-D3 / R-T28b: (i) ``test_i``, (ii) ``test_ii`` (the reserve spent, from the ledger)."""
        combo = Combo(name, cells, points)
        kw = {"eval_timing": self.eval_timing}
        i = test_i(self.budget_csv, matrix_h(combo, self.rates, self.pilots, **kw))
        allin = allin_h(combo, self.rates, self.pilots, self.budget_csv, **kw)
        return judge(name, i, test_ii(self.budget_csv, allin))

    def slot_costs(self, sc: str, tab_slots: Sequence[str], points: int) -> dict[str, float]:
        """R-T28c: each slot's cost as the cost model gives it, the all-in projection of the
        combination with ``tab_slots`` minus that of the same combination without the slot."""
        full = self.allin(sc, tab_slots, points)
        return {
            s: full - self.allin(sc, [t for t in tab_slots if t != s], points) for s in tab_slots
        }

    def sc_record(self, sc: str, tab_slots: Sequence[str], points: int, chosen: G3Row) -> ScRecord:
        """R-X11: the gate-3 SC record of the chosen grid (SC-``sc``, ``tab_slots``, ``points``
        sweep points), whose judged row is ``chosen``. The s/epoch is what the cost model priced
        the candidate's runs at: Arm P ``Rates.epoch_s`` (``p_run_h``), Arm S ``s_epoch_wall_s``
        on the pilot ``cell_plans`` uses, unless that pilot is censored (``s_run_h`` then prices
        at cap_S_proj_wall and never reads an epoch). The block cost follows R-T28c's rule (the
        all-in minus the all-in without the three SC cells). (i) and (ii) are ``chosen``'s."""
        slug, cells = SC_SLUG[sc], self.cells(sc, tab_slots)
        full = self.allin_of(f"SC-{sc}", cells, points)
        rest = self.allin_of(f"SC-{sc}", tuple(c for c in cells if c.dataset != slug), points)
        sc_cells = {c.backbone: c for c in cells if c.dataset == slug}
        pilot = pilot_for(self.pilots, sc_cells["b1"])
        epochs: dict[str, float | None] = {}
        for b in BACKBONES:
            epochs[f"{b}/jepa"] = self.rates.epoch_s(slug, b, "jepa")
            epochs[f"{b}/sup"] = (
                None if pilot.censored else s_epoch_wall_s(self.rates, sc_cells[b], pilot)
            )
        return ScRecord(
            candidate=slug,
            s_priced_by="cap_S_proj_wall" if pilot.censored else "epoch",
            s_per_epoch=epochs,
            block_h=full - rest,
            test_i_h=chosen.test_i_h,
            grid_total_h=chosen.test_ii_h,
        )

    def l2c(self, slot: str, partner: str | None) -> bool:
        """L2-C with ``slot`` and ``partner`` (the cheapest other primary) passes both tests; with
        no partner, ``slot`` alone (ratified reading)."""
        tab = (slot,) if partner is None else (slot, partner)
        return self.row("L2-C", self.cells("C", tab), L2_POINTS).passed


def _cheapest(cost2: Mapping[str, float], pool: Iterable[str], slot: str) -> str | None:
    """The cheapest slot of ``pool`` other than ``slot`` by its slot cost in L2-C (ties: byte
    order), or ``None`` when ``pool`` has no other slot."""
    others = sorted((p for p in pool if p != slot), key=str.encode)
    return min(others, key=cost2.__getitem__) if others else None


def _tab(
    pricer: _Pricer, crashes: Mapping[str, int], ooms: frozenset[str]
) -> tuple[list[TabCheck], dict[str, TabCheck], dict[str, int | None]]:
    """TAB ID over the primaries, then over as many alternates as the infeasible primaries need
    (each measured first: RD-D7). Returns the primaries' checks, the alternates' and the caps.

    The L2-C partner of a primary is the cheapest other priceable primary, and of an alternate
    the cheapest feasible primary, by slot cost in L2-C with every priceable primary. With none
    (one priceable primary; or every primary infeasible, where the replacement rule still
    applies mechanically) the slot is priced alone (ratified readings)."""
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
    cost2 = pricer.slot_costs("C", priceable, L2_POINTS) if priceable else {}
    primaries = [check(s, priceable, cost2) for s in TAB_PRIMARIES]
    feasible = [c.slot for c in primaries if c.feasible]
    needed = sum(not c.feasible for c in primaries)
    alternates: dict[str, TabCheck] = {}
    for alt in TAB_ALTERNATES:
        if sum(c.feasible for c in alternates.values()) >= needed:
            break
        if crashes.get(alt, 0) < CRASH_RECURS and alt not in ooms:
            _require_measured(rates, alt)
        if measure(alt) is None and alt not in pricer.pilots:
            raise AlternateNeeded(
                f"TAB ID needs {alt}'s S pilot (RD-D7, the p1c second step): run "
                f"`gen_configs --phase p1c --alternate {alt} --tab-caps PATH` with its "
                f"time-cap {caps[alt]} epochs, queue p1c, then G3 again"
            )
        # Ratified reading: with every primary infeasible, ``feasible`` is empty and the
        # alternate's L2-C prices it alone; the replacement rule then applies mechanically.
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
    layers_root: Path = CONFIGS,
    manifests_dir: Path = REPO_ROOT / "data/manifests",
    crashes: Mapping[str, int] = MappingProxyType({}),
    ooms: frozenset[str] = frozenset(),
) -> G3Result:
    """Gate 3 on P1's measurements (module docstring, steps 1-6). ``pilots`` maps each slot to
    its S pilot (an SC variant uses sc35's; a measured alternate its own); ``predictions`` is
    ``analysis.frozen.load_predictions()``; ``budget_csv`` the ledger, for rows 1-3 spent, the
    reserve spent before G3 (test (ii), RD-D3) and P1's phase smoke. ``crashes`` and ``ooms`` are
    TAB ID's failure inputs (``tab_failures``)."""
    pricer = _Pricer(rates, pilots, eval_timing, Path(budget_csv))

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

    # 3. The sweep cut, once, on L0-A (the grid before any level's cut); after a TAB drop, on
    # the post-drop grid, since no full L0-A exists (ratified reading).
    s3 = sweep_h(pricer.plans(pricer.cells("A", grid_tab)), FULL_POINTS)
    points = sweep_grid(s3)

    # 4. The L1 drop: TAB ID's, or the costliest slot by R-T28c's marginal all-in on L0-A.
    slot_costs = pricer.slot_costs("A", [s for s in tab_slots if s in priceable], points)
    drop = tab_drop if tab_drop is not None else l1_drop(slot_costs)

    # 5. The walk: all 9 combinations priced and recorded (ratified reading), the first passing
    # one taken.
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
    chosen_tab = tuple(s for s in tab_slots if s != dropped)  # the chosen row's tabular slots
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
        sc=pricer.sc_record(sc, chosen_tab, sweep_points, chosen),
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


def _counted_causes(status: Mapping[str, Any]) -> list[str]:
    """The causes of the attempts the queue counted (a history entry without ``counted`` is
    counted); an uncounted end (a suspend, a refusal, a clean exit) says nothing about the run."""
    return [h.get("cause") for h in status.get("history", []) if h.get("counted", True)]


def tab_settled(rid: RunId, status: Mapping[str, Any]) -> Literal["crash", "oom"] | None:
    """R-T28a, the one TAB-failure predicate (``tab_failures`` and ``p1_pending`` both use it).
    A tabular slot's timing or shape run is settled iff its state is ``failed`` and its last two
    counted causes are crashes (``"crash"``: the crash recurred on its one re-run), or it is a
    ``-mb64`` run whose last counted cause is an OOM (``"oom"``: OOM even at 64). A run that
    crashed and then finished is ``done``, not settled; one that failed out of memory above 64
    is not settled either, it needs the p1mb retry (X6)."""
    if not _is_tab_timing_or_shape(rid) or status["state"] != "failed":
        return None
    counted = _counted_causes(status)
    if counted[-CRASH_RECURS:] == ["crash"] * CRASH_RECURS:
        return "crash"
    if rid.micro_batch == MB_VALUES[-1] and counted[-1:] == ["oom"]:
        return "oom"
    return None


def _chain(rid: RunId) -> list[RunId]:
    """``rid`` and the lower ``-mbN`` retries of its base, in fall-back order (256, 128, 64)."""
    lower = [m for m in MB_VALUES if rid.micro_batch is None or m < rid.micro_batch]
    return [rid, *(replace(rid, micro_batch=m) for m in lower)]


def queued_run_ids(queues: Sequence[Path]) -> frozenset[str]:
    """The run ids the rows of ``queues`` list (the queues G3 reads)."""
    return frozenset(row.run_id for queue in queues for row in read_queue(Path(queue)))


def done_run(
    runs_root: Path, run_id: RunId | str, *, among: Iterable[str] | None = None
) -> Path | None:
    """Ruling 2 and minor 14, the one helper for "the run or its done retry": the directory of
    ``run_id`` or of a lower ``-mbN`` retry of its base, the first in fall-back order whose state
    is done (or gc); ``None`` when none is. With ``among`` (``queued_run_ids`` of the queues G3
    reads), only those count. ``p1_pending`` and the G3 tool's S-pilot reader both pass it, so a
    done ``-mbN`` directory that no queue lists is never read."""
    rid = parse_run_id(run_id) if isinstance(run_id, str) else run_id
    allowed = None if among is None else set(among)
    for r in _chain(rid):
        if allowed is not None and str(r) not in allowed:
            continue
        status = read_status(Path(runs_root) / str(r))
        if status is not None and status["state"] in DONE_STATES:
            return Path(runs_root) / str(r)
    return None


def tab_failures(
    runs_root: Path, queues: Sequence[Path]
) -> tuple[Mapping[str, int], frozenset[str]]:
    """TAB ID's failure inputs from the queues' run statuses, by ``tab_settled``: the tabular
    slots with a crash-settled timing or shape run (mapped to ``CRASH_RECURS``, the count TAB ID
    tests), and those with an OOM-settled ``-mb64`` run."""
    crashes: dict[str, int] = {}
    ooms = set()
    for rid, status in _tab_runs(runs_root, queues):
        verdict = tab_settled(rid, status)
        if verdict == "crash":
            crashes[rid.dataset] = CRASH_RECURS
        elif verdict == "oom":
            ooms.add(rid.dataset)
    return MappingProxyType(crashes), frozenset(ooms)


def p1_pending(runs_root: Path, queues: Sequence[Path]) -> list[str]:
    """``analysis.p1.p1_complete`` with the two coverings of the module docstring, the second a
    ratified reading: a run whose base or lower ``-mbN`` retry is done (``done_run``) or
    TAB-settled, and a tabular timing or shape run that is itself TAB-settled
    (``tab_settled``). ``[]`` lets G3 run."""
    pending = p1_complete(runs_root, queues)
    listed = queued_run_ids(queues)
    settled = {str(rid) for rid, st in _tab_runs(runs_root, queues) if tab_settled(rid, st)}

    def covered(run_id: str) -> bool:
        try:
            rid = parse_run_id(run_id)
        except ValueError:
            return False  # a bench row (re-bench, eval timing): no retry covers it
        if rid.phase != "p1":
            return False
        settled_chain = any(str(r) in settled for r in _chain(rid))
        return settled_chain or done_run(runs_root, rid, among=listed) is not None

    return [r for r in pending if not covered(r)]


def oom_retries(runs_root: Path, queues: Sequence[Path], run_ids: Iterable[str]) -> list[str]:
    """X6 for P1's refusal (minor 10): for each of ``run_ids`` (``p1_pending``'s) that failed out
    of memory (its last counted cause) above micro-batch 64, the ``gen_configs --phase p1mb``
    call that retries its base at the next micro-batch no queue lists yet; each call once, under
    the first run that needs it. The smoke pair has no retry (``runner.p1.write_p1mb``)."""
    listed = queued_run_ids(queues)
    out: list[str] = []
    calls: set[str] = set()
    for run_id in run_ids:
        try:
            rid = parse_run_id(run_id)
        except ValueError:
            continue  # a bench row
        status = read_status(Path(runs_root) / run_id)
        base = replace(rid, micro_batch=None)
        if (
            status is None
            or status["state"] != "failed"
            or _counted_causes(status)[-1:] != ["oom"]
            or str(base) in SMOKE_RUN_IDS
        ):
            continue
        untried = [r for r in _chain(rid)[1:] if str(r) not in listed]
        call = f"{base}:{untried[0].micro_batch}" if untried else None
        if call is not None and call not in calls:
            calls.add(call)
            out.append(
                f"M4 needed: {run_id} failed out of memory: run `gen_configs --phase p1mb "
                f"--retry {call}`, its p1mb queue row, then G3 (X6)"
            )
    return out


# --------------------------------------------------------------------------- G2 in the ledger

_ENTRY_RE = re.compile(r"(?m)^## Entry ")
_EVENT_RE = re.compile(r"(?m)^- \*\*Event:\*\* (.*)$")
_OUTCOME_RE = re.compile(r"(?m)^- \*\*Outcome:\*\* (.*)$")
G2_PROCEED = "proceed, recorded as failed"
# Minor 12: the user's ruling must open the Outcome line, so a mention ("not proceed, recorded as
# failed", "fallback; proceed, recorded as failed was rejected") never reads as one.
_PROCEED_RE = re.compile(rf"ruled: {re.escape(G2_PROCEED)}\b", re.IGNORECASE)


def g2_ledger_outcome(ledger_md: Path) -> str:
    """``"pass"`` or ``"proceed, recorded as failed"`` from the gate ledger's last G2 entry (its
    Event line starts with G2): its Outcome line opens with ``pass`` or with the user's ruling
    ``ruled: proceed, recorded as failed``; anything else is ``G3Refused`` (D G-10)."""
    entries = _ENTRY_RE.split(Path(ledger_md).read_text(encoding="utf-8"))[1:]
    g2 = [e for e in entries if (m := _EVENT_RE.search(e)) and re.match(r"G2\b", m.group(1))]
    if not g2:
        raise G3Refused(f"{ledger_md}: no G2 entry; G3 runs after G2 (D G-10)")
    m = _OUTCOME_RE.search(g2[-1])
    outcome = m.group(1).strip() if m else ""
    if re.match(r"pass\b", outcome, re.IGNORECASE):
        return "pass"
    if _PROCEED_RE.match(outcome):
        return G2_PROCEED
    raise G3Refused(
        f"{ledger_md}: the last G2 entry's outcome is {outcome!r}; G3 needs pass or "
        f'"ruled: {G2_PROCEED}" (D G-10)'
    )


# --------------------------------------------------------------------------- g3.json


def _plain(obj: Any) -> Any:
    if isinstance(obj, (G3Row, G3Cell, TabCheck, ScRecord)):
        return {f.name: _plain(getattr(obj, f.name)) for f in fields(obj)}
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


def _typed(v: Any, kinds: tuple[type | None, ...], where: str) -> Any:
    """``v`` when it is one of the JSON ``kinds`` (``None`` for null; a bool is never an int or
    a float), else ``TypeError``. A float field's integer is returned as a float."""

    def is_a(k: type | None) -> bool:
        if k is None or isinstance(v, bool):
            return v is k or k is bool
        return isinstance(v, (int, float) if k is float else k)

    if not any(map(is_a, kinds)):
        names = " or ".join("null" if k is None else k.__name__ for k in kinds)
        raise TypeError(f"{where}: {v!r} is not {names}")
    return float(v) if float in kinds and type(v) is int else v


def _items(obj: Any, kinds: tuple[type | None, ...], where: str) -> dict[str, Any]:
    """A JSON object of string keys and ``kinds`` values."""
    _typed(obj, (dict,), where)
    return {_typed(k, (str,), where): _typed(v, kinds, f"{where}[{k!r}]") for k, v in obj.items()}


def _list(obj: Any, where: str) -> list:
    return _typed(obj, (list,), where)


def _sc_record(obj: Any, where: str) -> ScRecord:
    """The SC record from its JSON object: every field present and typed (``ScRecord`` then
    checks the candidate and the s/epoch keys)."""
    _typed(obj, (dict,), where)
    names = {f.name for f in fields(ScRecord)}
    if set(obj) != names:
        raise ValueError(
            f"{where}: missing {sorted(names - set(obj))}, extra {sorted(set(obj) - names)}"
        )
    return ScRecord(
        candidate=_typed(obj["candidate"], (str,), f"{where}.candidate"),
        s_priced_by=_typed(obj["s_priced_by"], (str,), f"{where}.s_priced_by"),
        s_per_epoch=_items(obj["s_per_epoch"], (float, None), f"{where}.s_per_epoch"),
        block_h=_typed(obj["block_h"], (float,), f"{where}.block_h"),
        test_i_h=_typed(obj["test_i_h"], (float,), f"{where}.test_i_h"),
        grid_total_h=_typed(obj["grid_total_h"], (float,), f"{where}.grid_total_h"),
    )


def read_g3(path: Path) -> G3Result:
    """The exact inverse of ``write_g3``'s g3.json: the same types (tuples, read-only
    mappings) and the same floats, bit for bit. Every field is type-checked (minor 13), so a
    hand-edited record fails here, not in a consumer."""
    where = str(path)
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    names = {f.name for f in fields(G3Result)}
    if not isinstance(obj, dict) or set(obj) != names:
        got = set(obj) if isinstance(obj, dict) else set()
        raise ValueError(f"{where}: missing {sorted(names - got)}, extra {sorted(got - names)}")

    def num(name: str, *, null: bool = False) -> Any:
        return _typed(obj[name], (float, None) if null else (float,), f"{where}:{name}")

    return G3Result(
        rows=tuple(
            _record(G3Row, r, f"{where}:rows[{k}]") for k, r in enumerate(_list(obj["rows"], where))
        ),
        choice=_typed(obj["choice"], (str,), f"{where}:choice"),
        sweep_points=_typed(obj["sweep_points"], (int,), f"{where}:sweep_points"),
        dropped=_typed(obj["dropped"], (str, None), f"{where}:dropped"),
        swaps=_items(obj["swaps"], (str,), f"{where}:swaps"),
        cells=tuple(
            _record(G3Cell, c, f"{where}:cells[{k}]")
            for k, c in enumerate(_list(obj["cells"], where))
        ),
        caps=_items(obj["caps"], (int,), f"{where}:caps"),
        one_class_domains=tuple(
            _typed(d, (str,), f"{where}:one_class_domains")
            for d in _list(obj["one_class_domains"], where)
        ),
        h2_domains_max=_typed(obj["h2_domains_max"], (int,), f"{where}:h2_domains_max"),
        d_factor=num("d_factor"),
        tab=tuple(
            _record(TabCheck, t, f"{where}:tab[{k}]")
            for k, t in enumerate(_list(obj["tab"], where))
        ),
        longest_epoch_s=num("longest_epoch_s"),
        smoke_h=num("smoke_h"),
        sc=_sc_record(obj["sc"], f"{where}:sc"),
        slot_costs=_items(obj["slot_costs"], (float,), f"{where}:slot_costs"),
        sweep_3pt_h=num("sweep_3pt_h", null=True),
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


# --------------------------------------------------------------------------- the SC record, rendered

_S_PRICED_LABEL: Mapping[str, str] = MappingProxyType(
    {
        "epoch": (
            "min(stop epoch × s/epoch, cap_S_proj_wall) (RD-D1), its s/epoch "
            "`g3_cost.s_epoch_wall_s`: b1 the S pilot's median epoch / D, b2/b3 the S shape rows"
        ),
        "cap_S_proj_wall": (
            "the censored S pilot prices every S final at cap_S_proj_wall, so no S epoch is read "
            "(RD-D1)"
        ),
    }
)  # how the walk priced Arm S, per ScRecord.s_priced_by (g3_cost.s_run_h)


def sc_record_lines(
    result: G3Result, predictions: Path = PREDICTIONS, *, indent: str = ""
) -> list[str]:
    """The gate-3 SC record (amendment 1, pr:2174-2177; R-X11) as markdown lines: the one
    rendering that the amendment-1 draft (``runner.grid``) and the G3 gate block
    (``gate_blocks``) both print (X0.2: one renderer, one set of checks).

    ``result.sc``'s values are quoted, never re-derived: the chosen candidate, the re-budgeted
    whole-grid total as judged (pr:2157-2161), the projected block cost (R-T28c) and the s/epoch
    the walk priced with, per backbone and arm, "—" where none was read (Arm S on the cap path).
    Then come the candidate's already-filed μ, verbatim from ``predictions``, marked as *the*
    audio predictions. ``frozen.load_predictions`` checks that file against the freeze manifest.

    The record must agree with itself, or nothing is rendered (``ValueError``). The choice names
    one of ``result.rows``, the swaps and ``result.sc`` both name the choice's SC candidate, and
    ``result.sc``'s (i) and (ii) are that row's. Every non-blank line is prefixed with
    ``indent``, so the block can nest in a list."""
    sc, rows = result.sc, {r.combo: r for r in result.rows}
    if result.choice not in rows:
        raise ValueError(f"g3 record: choice {result.choice} is none of the rows {list(rows)}")
    chosen = rows[result.choice]
    letter = result.choice.rpartition("-")[2]
    if letter not in SC_SLUG:
        raise ValueError(f"g3 record: choice {result.choice} names no SC candidate")
    slug, swapped = SC_SLUG[letter], result.swaps.get(SC_SOURCE, SC_SOURCE)
    if swapped != slug:
        raise ValueError(
            f"g3 record: choice {result.choice} is SC-{letter} (`{slug}`), but the swaps give "
            f"{SC_SOURCE} -> {swapped}"
        )
    if sc.candidate != slug:
        raise ValueError(
            f"g3 record: choice {result.choice} is SC-{letter} (`{slug}`), but the SC record's "
            f"candidate is `{sc.candidate}`"
        )
    if (sc.test_i_h, sc.grid_total_h) != (chosen.test_i_h, chosen.test_ii_h):
        raise ValueError(
            f"g3 record: the SC record's (i)/(ii) are {sc.test_i_h:.3f}/{sc.grid_total_h:.3f} "
            f"GPU-h, but {chosen.combo} was judged at {chosen.test_i_h:.3f}/"
            f"{chosen.test_ii_h:.3f}"
        )
    filed = [r for r in load_predictions(predictions) if r["dataset"] == slug]
    if not filed:
        raise ValueError(f"{predictions}: no filed prediction for {slug}")

    def s(key: str) -> str:
        v = sc.s_per_epoch[key]
        return "—" if v is None else f"{v:.3f}"

    lines = [
        (
            f"- SC record (pr:2174-2177): SC-{letter}, `{slug}`, chosen with the grid at "
            f"{result.choice}."
        ),
        (
            "- re-budgeted whole-grid total, the two-threshold test as judged (pr:2157-2161): "
            f"(i) {sc.test_i_h:.3f} GPU-h, (ii) {sc.grid_total_h:.3f} GPU-h."
        ),
        f"- projected block cost: {sc.block_h:.3f} GPU-h (its 3 cells' marginal all-in, R-T28c).",
        (
            "- measured s/epoch, as the walk priced it (Arm P `Rates.epoch_s`; Arm S priced by "
            f"`{sc.s_priced_by}`: {_S_PRICED_LABEL[sc.s_priced_by]}; RD-D2 for SC-B/C):"
        ),
        "",
        "  | backbone | Arm P s/epoch | Arm S s/epoch |",
        "  |---|---|---|",
        *(f"  | {b} | {s(f'{b}/jepa')} | {s(f'{b}/sup')} |" for b in BACKBONES),
        "",
        (
            f"- its already-filed μ, verbatim from `{_display(predictions)}` (sha256 "
            f"`{sha256_file(predictions)}`), are *the* audio predictions:"
        ),
        "",
        "  | cell | role | frac_unstable | unstable_count | mu_max | H2 predicted positive |",
        "  |---|---|---|---|---|---|",
        *(
            f"  | `{r['cell_id']}` | {r['role']} | {r['frac_unstable']} | {r['unstable_count']} "
            f"| {r['mu_max']} | {r['h2_predicted_positive']} |"
            for r in filed
        ),
    ]
    return [f"{indent}{line}" if line else line for line in lines]
