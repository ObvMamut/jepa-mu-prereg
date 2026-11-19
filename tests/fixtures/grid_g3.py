"""A synthetic gate-3 record (``analysis.g3.G3Result``) for the grid generator (plan Task 23).

G3 itself needs P1's measured rates; the generator only needs its *record*. :func:`synthetic_g3`
builds one: the 26 cells after the given swaps and before any drop (R19), with the planned epoch
caps of pr:1970 (TS 300, AudioMNIST 100, SC 80, anchor 200, a tabular time-cap), the manifests'
``n_test``, micro-batch 256, and distinct planned figures, so a test can tell the columns apart.
Tasks 21 and 22 use it, through ``runner.grid.write_grid``, to get real P2-P7 configs and queues.
Import as ``from fixtures.grid_g3 import synthetic_g3`` (``tests/`` is on ``sys.path``).
"""

import json
from collections.abc import Mapping
from pathlib import Path

from jepa_mu.analysis.g3 import SC_EPOCH_KEYS, G3Cell, G3Result, G3Row, ScRecord, TabCheck
from jepa_mu.runner.plan import GRID_ANCHORS, GRID_CELLS_PRE_G3

REPO = Path(__file__).resolve().parents[2]
TAB_PRIMARIES = ("adult", "helena", "jannis")
TAB_CAP = 163  # D T-2's time-cap at D 0.85
PLANNED_CAPS = {"forda": 300, "elecdev": 300, "pendigits": 300, "audiomnist": 100, "cifar100": 200}
SC = ("sc35", "sc35b", "sc35c")  # SC 80 (pr:1970)


def _n_test(dataset: str) -> int:
    manifest = json.loads((REPO / "data" / "manifests" / f"{dataset}.json").read_text("utf-8"))
    return int(manifest["split_counts"]["test"])


def synthetic_g3(
    *,
    swaps: Mapping[str, str] | None = None,
    dropped: str | None = None,
    sweep_points: int = 2,
    tab_cap: int = TAB_CAP,
    epoch_caps: Mapping[str, int] | None = None,
    micro_batch: int = 256,
) -> G3Result:
    """A G3 record for the 26 cells of ``GRID_CELLS_PRE_G3`` with ``swaps`` applied (a dataset
    slug -> its replacement, e.g. ``{"sc35": "sc35b"}``) and ``dropped`` (a tabular slug, after
    the swaps) out of the grid. ``epoch_caps`` overrides a non-tabular dataset's cap (R22: a
    scratch datasets layer with a short cap); every tabular slot gets ``tab_cap``."""
    swaps = dict(swaps or {})
    caps_by_ds = {**PLANNED_CAPS, **{s: 80 for s in SC}, **dict(epoch_caps or {})}
    cells = []
    tab_slots = tuple(swaps.get(s, s) for s in TAB_PRIMARIES)
    if dropped is not None and dropped not in tab_slots:
        raise ValueError(f"{dropped} is not a tabular slot of {tab_slots}")
    ids = []
    for cid in GRID_CELLS_PRE_G3:
        ds, bb = cid.split("__")
        ids.append(f"{swaps.get(ds, ds)}__{bb}")
    for k, cid in enumerate(sorted(ids, key=str.encode)):
        ds = cid.split("__")[0]
        anchor = cid in GRID_ANCHORS
        cap = tab_cap if ds in tab_slots else caps_by_ds[ds]
        cells.append(
            G3Cell(
                cell_id=cid,
                in_grid=not anchor and ds != dropped,
                n_test=_n_test(ds),
                epoch_cap=cap,
                micro_batch_P=micro_batch,
                micro_batch_S=0 if anchor else micro_batch,
                planned_gpu_h_P=0.5 + k / 64,
                planned_gpu_h_S=0.25 + k / 128,
                planned_sweep_point_h_P=0.125 + k / 256,
                planned_sweep_point_h_S=0.0 if anchor else 0.0625 + k / 512,
                planned_eval_ckpt_h=0.01 + k / 1024,
                planned_att_h=0.0 if anchor else 0.1 + k / 2048,
            )
        )
    level = "L0" if dropped is None else "L1"
    choice = f"{level}-{'B' if swaps.get('sc35') == 'sc35b' else 'A'}"
    return G3Result(
        rows=(G3Row(choice, 170.5, 205.25, True),),
        choice=choice,
        sweep_points=sweep_points,
        dropped=dropped,
        swaps=swaps,
        cells=tuple(cells),
        caps={s: tab_cap for s in tab_slots},
        one_class_domains=(),
        h2_domains_max=3,
        d_factor=0.9,
        tab=tuple(TabCheck(s, True, "ok") for s in TAB_PRIMARIES),
        longest_epoch_s=120.5,
        smoke_h=2.25,
        slot_costs={s: 20.0 + i for i, s in enumerate(tab_slots)},
        sweep_3pt_h=30.0,
        sc=ScRecord(  # R-X11: the gate-3 SC record, matching the one row's (i)/(ii)
            candidate=swaps.get("sc35", "sc35"),
            s_priced_by="epoch",
            s_per_epoch={k: 150.0 for k in SC_EPOCH_KEYS},
            block_h=40.0,
            test_i_h=170.5,
            grid_total_h=205.25,
        ),
    )
