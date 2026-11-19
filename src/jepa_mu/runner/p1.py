"""The P1 pilot: its run set, each run's config layer, and the generator (05 §1.5-§1.6).

P1 measures what gate 3 needs to plan the grid on *this* GPU; it produces no endpoints. All runs
are seed 0, LR 1e-3 (the base LR of every non-swept run, pr:1966), batch 256.

Run set and order (rulings R12, R16; digest 05 §1.5). ``p1a`` is generated now:

1. **smoke pair** ``p1-cifar100-b1-jepa-s0-mulo`` / ``-muhi``: 75 epochs, fixed horizon, on the
   anchor's data and mask spec. The gains and the mu cells come from
   ``prereg/mu-v1/smoke_pair.json``'s ``pair``: ``-mulo`` is the smallest-gain |U| = 0 setting
   and ``-muhi`` the largest-gain |U| > 0 one, so mulo's gain (10) is *larger* than muhi's (5).
   They are read by name and never sorted by gain. Both key their seeds on ``cifar100__b1``
   (cell int 1009), so they differ only in gain (ruling R3). First, because a G2 code fix would
   invalidate every later timing.
2. **8 timing runs** ``p1-{slot}-b1-jepa-s0``: 30 epochs, full protocol, never plateau-stopped,
   forced checkpoints at epochs 10 and 20 so checkpoint I/O is in the timed loop.
3. **40 shape runs** ``p1-{slot}-{bb}-{arm}-s0-shape`` over ``SHAPE_COMBOS`` (every
   family x arm except (b1, jepa), which the timing run already covers): ``min(200, spe)``
   optimizer steps on a 1-epoch schedule, then 1 validation, 1 snapshot (jepa) and 1 checkpoint.
4. **R16**: ``p1-cifar100-b3-jepa-s0-shape``, because anchor b3 is otherwise never timed.

``p1b`` (generated mid-P1, once the tabular time-caps exist): **8 Arm S plateau pilots**
``p1-{slot}-b1-sup-s0``. The Arm S plateau rule is on, and the ceiling and the cosine length are
the slot's planned P cap: TS 300, AudioMNIST 100, SC 80, and the time-cap for tabular slots.

``budget_category`` and ``max_resumes`` are queue attributes, not config values. Timing and shape
rows get ``max_resumes`` 1, because a crash that recurs on one re-run makes the slot infeasible
(A12). Every other run gets the default 3 (06 §8.1). The thermal re-bench (ruling R14) is queue row
0, ``p1-rebench``, ``kind`` ``bench``. It is not a run, so it has no config. Its ``max_resumes``
is 0, since a restarted re-bench no longer starts on a cold GPU.

Queue CSV (``configs/queues/p1a.csv``, ``p1b.csv``): ``order,run_id,kind,depends_on,
max_resumes,budget_category``; ``kind`` is ``bench`` or ``train``. ``depends_on`` is a
``;``-joined run-id list, and it is empty for every P1 row: the order alone sequences P1.

The generator refuses to overwrite an existing file whose bytes differ: a generated config is
pinned in ``configs/runs/MANIFEST-p1.sha256``, so changing one is a deliberate delete, never a
side effect. Identical files are a no-op. All refusals happen before the first write.
``MANIFEST-p1.sha256`` (paths relative to the repository root) is rewritten over every
``configs/runs/p1-*.yaml`` on disk after each generation.
"""

import csv
import io
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from jepa_mu.runner.plan import SMOKE_CELL, SMOKE_SUFFIXES, RunId, prediction_rows, seed_cell_int
from jepa_mu.runner.resolve import (
    CONFIGS,
    dump_yaml,
    from_dict,
    load_layers,
    repo_path,
    resolve_dict,
    to_dict,
)
from jepa_mu.utils.hashing import write_sha256_manifest
from jepa_mu.utils.log import atomic_write_bytes

# 03 §1b.2 pool order (configs/mu/pipeline.yaml `pool`, the 8 primaries).
P1_SLOTS = ("forda", "elecdev", "pendigits", "sc35", "audiomnist", "adult", "helena", "jannis")
SHAPE_COMBOS = (("b1", "sup"), ("b2", "jepa"), ("b2", "sup"), ("b3", "jepa"), ("b3", "sup"))
P_CAPS = {"ts": 300, "audiomnist": 100, "sc35": 80, "anchor": 200}  # pr:1970; tabular: None
SC_FAMILY = ("sc35", "sc35b", "sc35c", "sc11")  # SpeechCommands views: the "SC 80" cap
P1_LR = 1e-3  # pr:1966: base LR of the non-swept runs (P1 timing, G2 smoke, P6 anchor)
TIMING_EPOCHS = 30
TIMING_FORCE_EPOCHS = (10, 20)
SMOKE_EPOCHS = 75
SHAPE_MAX_STEPS = 200
ANCHOR, SMOKE_BACKBONE = SMOKE_CELL.split("__")  # the smoke pair trains on cifar100 with b1
R16_SHAPE = (ANCHOR, "b3", "jepa")
DEFAULT_MAX_RESUMES = 3  # 06 §8.1: three automatic resumes
ONE_RERUN = 1  # A12: timing and shape rows
CATEGORIES = {
    "timing": "row1/timing",
    "shape": "row1/shape",
    "s_pilot": "row1/s-pilot",
    "smoke": "row2/smoke-pair",
}
SMOKE_PAIR = Path("prereg/mu-v1/smoke_pair.json")
MANIFESTS = Path("data/manifests")
MANIFEST_NAME = "MANIFEST-p1.sha256"
QUEUE_COLUMNS = ("order", "run_id", "kind", "depends_on", "max_resumes", "budget_category")
REBENCH_ROW = ("p1-rebench", "bench", "", 0, "row3/rebench")  # ruling R14; not a run


@dataclass(frozen=True)
class P1Run:
    """One P1 training run: what ``run_fields`` writes plus its queue attributes."""

    run_id: RunId
    kind: str
    horizon: Mapping[str, Any]
    pred_init_gain: float
    pool_slug: str
    mu_cell: str
    force_epochs: tuple[int, ...]
    budget_category: str
    max_resumes: int


def steps_per_epoch(slug: str, data_root_manifests: Path = MANIFESTS, batch: int = 256) -> int:
    """``split_counts.train // batch`` from the committed manifest (drop_last=True, pr:1971)."""
    path = repo_path(data_root_manifests) / f"{slug}.json"
    return json.loads(path.read_text(encoding="utf-8"))["split_counts"]["train"] // batch


def p_cap(slug: str, domain: str) -> int | None:
    """The planned Arm P epoch cap (pr:1970): TS 300, AudioMNIST 100, SC 80, anchor 200; tabular
    ``None`` (its cap is the time-cap computed mid-P1)."""
    if domain == "tab":
        return None
    if domain == "audio":
        if slug != "audiomnist" and slug not in SC_FAMILY:
            raise ValueError(f"no planned P cap for audio dataset {slug!r}")
        return P_CAPS["sc35" if slug in SC_FAMILY else slug]
    if domain not in P_CAPS:
        raise ValueError(f"no planned P cap for domain {domain!r} ({slug!r})")
    return P_CAPS[domain]


def _horizon(schedule_epochs: int, max_epochs: int, max_steps: int | None, plateau_stop: bool):
    return MappingProxyType(
        {
            "schedule_epochs": schedule_epochs,
            "max_epochs": max_epochs,
            "max_steps": max_steps,
            "plateau_stop": plateau_stop,
            "hfix": False,  # the seed-0 fixed-horizon snapshot is a grid feature
        }
    )


def _run(
    dataset,
    backbone,
    arm,
    suffix,
    kind,
    horizon,
    max_resumes,
    *,
    gain=1.0,
    mu_cell=None,
    force_epochs=(),
) -> P1Run:
    rid = RunId("p1", dataset, backbone, arm, 0, suffix)
    return P1Run(
        run_id=rid,
        kind=kind,
        horizon=horizon,
        pred_init_gain=float(gain),
        pool_slug=dataset,
        mu_cell=mu_cell or rid.cell_id,
        force_epochs=tuple(force_epochs),
        budget_category=CATEGORIES[kind],
        max_resumes=max_resumes,
    )


def _positive_int(where: str, v: Any) -> int:
    if type(v) is not int or v < 1:
        raise ValueError(f"{where}: {v!r}, want a positive int")
    return v


def _smoke_runs(smoke_pair: Mapping) -> list[P1Run]:
    pair = smoke_pair.get("pair") if isinstance(smoke_pair, Mapping) else None
    want = {f"{s}{k}" for s in SMOKE_SUFFIXES for k in ("", "_gain")}
    if not isinstance(pair, Mapping) or set(pair) != want:
        got = sorted(pair) if isinstance(pair, Mapping) else pair
        raise ValueError(f"smoke_pair.json `pair`: {got!r}, want exactly the keys {sorted(want)}")
    runs = []
    for suffix in SMOKE_SUFFIXES:  # ("mulo", "muhi") by name: never sorted by gain
        slug, gain = pair[suffix], pair[f"{suffix}_gain"]
        if type(slug) is not str:
            raise ValueError(f"smoke_pair.json pair.{suffix}: {slug!r}, want a slug")
        if type(gain) not in (int, float) or not (math.isfinite(gain) and gain > 0):
            raise ValueError(f"smoke_pair.json pair.{suffix}_gain: {gain!r}, want a gain > 0")
        horizon = _horizon(SMOKE_EPOCHS, SMOKE_EPOCHS, None, False)
        runs.append(
            _run(
                ANCHOR,
                SMOKE_BACKBONE,
                "jepa",
                suffix,
                "smoke",
                horizon,
                DEFAULT_MAX_RESUMES,
                gain=gain,
                mu_cell=f"{slug}__{SMOKE_BACKBONE}",
            )
        )
    return runs


def _shape_run(dataset: str, backbone: str, arm: str, spe: Mapping[str, int]) -> P1Run:
    steps = min(SHAPE_MAX_STEPS, _positive_int(f"steps per epoch of {dataset}", spe.get(dataset)))
    return _run(dataset, backbone, arm, "shape", "shape", _horizon(1, 1, steps, False), ONE_RERUN)


def p1a_runs(smoke_pair: Mapping, spe: Mapping[str, int]) -> list[P1Run]:
    """Smoke mulo, smoke muhi, 8 timing (slot order), 40 shape (slot x ``SHAPE_COMBOS``), then
    the R16 cifar100 b3 shape run. ``smoke_pair`` is the parsed ``smoke_pair.json``; ``spe``
    maps every slot and ``cifar100`` to its steps per epoch."""
    runs = _smoke_runs(smoke_pair)
    timing = _horizon(TIMING_EPOCHS, TIMING_EPOCHS, None, False)
    runs += [
        _run(
            slot, "b1", "jepa", None, "timing", timing, ONE_RERUN, force_epochs=TIMING_FORCE_EPOCHS
        )
        for slot in P1_SLOTS
    ]
    runs += [_shape_run(slot, bb, arm, spe) for slot in P1_SLOTS for bb, arm in SHAPE_COMBOS]
    runs.append(_shape_run(*R16_SHAPE, spe))
    return runs


def p1b_runs(
    tab_caps: Mapping[str, int], spe: Mapping[str, int], *, root: Path = CONFIGS
) -> list[P1Run]:
    """The 8 Arm S plateau pilots, slot order. Ceiling = cosine length = the slot's planned P cap:
    ``epoch_cap`` of ``root/datasets/{slot}.yaml``, or ``tab_caps[slot]`` where that is null.
    ``tab_caps`` must name exactly the tabular slots. ``spe`` is not used (an S pilot's horizon
    is in epochs); it is taken so both run-set functions take the same inputs."""
    caps = {
        slot: load_layers(slot, "b1", "sup", root)[1]["dataset"]["epoch_cap"] for slot in P1_SLOTS
    }
    tabular = [slot for slot in P1_SLOTS if caps[slot] is None]
    if missing := [slot for slot in tabular if slot not in tab_caps]:
        raise ValueError(f"no tabular time-cap for {missing}; P1b needs all of {tabular}")
    if extra := sorted(set(tab_caps) - set(tabular)):
        raise ValueError(f"time-caps given for {extra}, which have a planned P cap already")
    runs = []
    for slot in P1_SLOTS:
        cap = caps[slot] if caps[slot] is not None else tab_caps[slot]
        cap = _positive_int(f"S-pilot ceiling of {slot}", cap)
        runs.append(
            _run(
                slot,
                "b1",
                "sup",
                None,
                "s_pilot",
                _horizon(cap, cap, None, True),
                DEFAULT_MAX_RESUMES,
            )
        )
    return runs


def run_fields(r: P1Run, rows: Sequence[str]) -> dict:
    """The per-run layer of ``r``'s config: ``run``, ``lr``, ``horizon``, ``checkpoint.force_epochs``.
    ``rows`` is ``plan.prediction_rows()``, for the seed key's cell integer."""
    rid = r.run_id
    return {
        "run": {
            "run_id": str(rid),
            "phase": rid.phase,
            "kind": r.kind,
            "dataset": rid.dataset,
            "pool_slug": r.pool_slug,
            "mu_cell": r.mu_cell,
            "backbone": rid.backbone,
            "arm": rid.arm,
            "seed": rid.seed,
            "suffix": rid.suffix,
            "cell_int": seed_cell_int(rid, rows),
            "pred_init_gain": float(r.pred_init_gain),
        },
        "lr": P1_LR,
        "horizon": dict(r.horizon),
        "checkpoint": {"force_epochs": list(r.force_epochs)},
    }


def queue_csv(runs: Sequence[P1Run], *, rebench: bool) -> str:
    """The queue file text; with ``rebench`` the thermal re-bench is row 0."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(QUEUE_COLUMNS)
    rows = [REBENCH_ROW] if rebench else []
    rows += [(str(r.run_id), "train", "", r.max_resumes, r.budget_category) for r in runs]
    for order, row in enumerate(rows):
        w.writerow((order, *row))
    return buf.getvalue()


def read_tab_caps(path: Path) -> dict[str, int]:
    """``{slot: epochs}`` from a JSON file (relative paths resolve against the repo root)."""
    doc = json.loads(repo_path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise TypeError(f"{path}: want a JSON object {{slot: epochs}}")
    return doc


# --------------------------------------------------------------------------- generation


def _inputs() -> tuple[dict, dict[str, int]]:
    pair = json.loads(repo_path(SMOKE_PAIR).read_text(encoding="utf-8"))
    return pair, {slug: steps_per_epoch(slug) for slug in (*P1_SLOTS, ANCHOR)}


def _known_ids(pair: Mapping, spe: Mapping[str, int]) -> set[str]:
    pilots = {str(RunId("p1", slot, "b1", "sup", 0)) for slot in P1_SLOTS}
    return {str(r.run_id) for r in p1a_runs(pair, spe)} | pilots


def _write_set(runs: list[P1Run], queue: str, out_root: Path, layers_root: Path) -> list[Path]:
    out_root = repo_path(out_root)
    runs_dir = out_root / "runs"
    rows = prediction_rows()
    files = {
        runs_dir / f"{r.run_id}.yaml": dump_yaml(
            to_dict(from_dict(resolve_dict(run_fields(r, rows), layers_root)))
        )
        for r in runs
    }
    files[out_root / "queues" / queue] = queue_csv(runs, rebench=queue == "p1a.csv")
    known = _known_ids(*_inputs())
    if stale := sorted(p.name for p in runs_dir.glob("p1-*.yaml") if p.stem not in known):
        raise ValueError(f"{runs_dir}: {stale} are not in the P1 run set; remove them first")
    for path, text in files.items():  # every refusal before the first write
        if path.exists() and path.read_bytes() != text.encode():
            raise FileExistsError(
                f"{path} exists with different content; refusing to overwrite "
                "a generated file (delete it deliberately to regenerate)"
            )
    for path, text in files.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_bytes(path, text.encode())
    write_sha256_manifest(
        sorted(runs_dir.glob("p1-*.yaml")), out_root.parent, runs_dir / MANIFEST_NAME
    )
    return [p for p in files if p.parent == runs_dir]


def write_p1a(out_root: Path = CONFIGS, *, layers_root: Path = CONFIGS) -> list[Path]:
    """Generate ``out_root/runs/<id>.yaml`` for the 51 p1a runs and ``out_root/queues/p1a.csv``,
    then rewrite ``MANIFEST-p1.sha256``. Returns the config paths."""
    return _write_set(p1a_runs(*_inputs()), "p1a.csv", out_root, layers_root)


def write_p1b(
    tab_caps: Mapping[str, int], out_root: Path = CONFIGS, *, layers_root: Path = CONFIGS
) -> list[Path]:
    """Generate the 8 S-pilot configs and ``out_root/queues/p1b.csv``; rewrite the manifest."""
    _, spe = _inputs()
    return _write_set(p1b_runs(tab_caps, spe, root=layers_root), "p1b.csv", out_root, layers_root)
