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
is 0, since a restarted re-bench no longer starts on a cold GPU. The R16 eval-timing pass
(``tools/eval_timing.py``) is the bench row ``p1-evaltiming`` right after the smoke pair: it
times extraction and the linear probe fits on both smoke runs' weights, ``max_resumes`` 1,
charged to ``row1/eval``.

Queue CSV (``configs/queues/p1a.csv``, ``p1b.csv``, and ``p1c.csv`` / ``p1mb.csv`` below):
``order,run_id,kind,depends_on,max_resumes,budget_category``; ``kind`` is ``bench`` or ``train``. ``depends_on`` is a
``;``-joined run-id list. The order sequences P1; the one dependency is ``p1-evaltiming`` on the
two smoke runs, whose ``primary.pt`` it reads, so a failed smoke run holds it back instead of
letting it fail on a missing file. Every train row's ``depends_on`` is empty.

The generator. ``write_p1a`` and ``write_p1b`` each write one phase, then rewrite
``configs/runs/MANIFEST-p1.sha256`` (``sha256sum`` format, paths relative to the repository
root), which pins every P1 config. The refuse-and-manifest core is ``runner.genset.write_set``
(its docstring has the rules: a changed file, an id in another phase's queue, a stale config and
an edited other-phase config are all refused before the first write, and other phases' pins are
verified and carried over, never re-hashed). This module builds each phase's run set, resolves
its configs and queue rows, and calls the core.

Two more phases append instead of rewriting, so a later call never touches an earlier byte:

* ``write_p1mb`` (X6; C G-14): the micro-batch fallback after an OOM at 256. A run id with a
  ``-mb128``/``-mb64`` tail, its config the base's with ``trainer.micro_batch`` changed, in
  ``queues/p1mb.csv`` and the committed list ``configs/p1-mb-retries.json``.
* ``write_p1c`` (RD-D7): a swapped-in alternate's full P1 treatment in ``queues/p1c.csv``,
  category ``row1/alt-timing``: step 1 its timing run and 5 shape runs, step 2 (once the tabular
  time-cap exists) its S pilot.
"""

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

from jepa_mu.runner import genset
from jepa_mu.runner.plan import (
    SMOKE_CELL,
    SMOKE_SUFFIXES,
    RunId,
    _prediction_table,
    parse_run_id,
    prediction_rows,
    seed_cell_int,
)
from jepa_mu.runner.resolve import (
    CONFIGS,
    from_dict,
    load_layers,
    read_run_config,
    repo_path,
    resolve_dict,
    to_dict,
)
from jepa_mu.utils.hashing import sha256_file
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
ALT_CATEGORY = "row1/alt-timing"  # every run of an alternate's P1 treatment (RD-D7)
MB_VALUES = (128, 64)  # the -mb fallbacks below the 256 that P1 measures at (X6)
MB_RETRIES = Path("p1-mb-retries.json")  # under the configs directory

SMOKE_PAIR = Path("prereg/mu-v1/smoke_pair.json")
MANIFESTS = Path("data/manifests")
MANIFEST_NAME = "MANIFEST-p1.sha256"
QUEUE_COLUMNS = genset.QUEUE_COLUMNS
REBENCH_ROW = ("p1-rebench", "bench", "", 0, "row3/rebench")  # ruling R14; not a run
# The smoke pair's run ids, by suffix ("mulo", "muhi"): what smoke_pair.json's ``pair`` names.
SMOKE_RUN_IDS = tuple(
    str(RunId("p1", ANCHOR, SMOKE_BACKBONE, "jepa", 0, s)) for s in SMOKE_SUFFIXES
)
# Ruling R16: the eval-timing pass on both smoke runs' primary.pt; not a run, no config.
EVAL_TIMING_ROW = ("p1-evaltiming", "bench", ";".join(SMOKE_RUN_IDS), 1, "row1/eval")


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
    category=None,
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
        budget_category=category or CATEGORIES[kind],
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


def _shape_run(
    dataset: str, backbone: str, arm: str, spe: Mapping[str, int], *, category: str | None = None
) -> P1Run:
    steps = min(SHAPE_MAX_STEPS, _positive_int(f"steps per epoch of {dataset}", spe.get(dataset)))
    horizon = _horizon(1, 1, steps, False)
    return _run(dataset, backbone, arm, "shape", "shape", horizon, ONE_RERUN, category=category)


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


def _pilot_runs(
    slots: Sequence[str],
    tab_caps: Mapping[str, int],
    root: Path,
    *,
    what: str,
    category: str | None = None,
) -> list[P1Run]:
    """One Arm S plateau pilot per slot, in order. Ceiling = cosine length = the slot's planned P
    cap: ``epoch_cap`` of ``root/datasets/{slot}.yaml``, or ``tab_caps[slot]`` where that is null.
    ``tab_caps`` must name exactly the tabular slots."""
    caps = {slot: load_layers(slot, "b1", "sup", root)[1]["dataset"]["epoch_cap"] for slot in slots}
    tabular = [slot for slot in slots if caps[slot] is None]
    if missing := [slot for slot in tabular if slot not in tab_caps]:
        raise ValueError(f"no tabular time-cap for {missing}; {what} needs all of {tabular}")
    if extra := sorted(set(tab_caps) - set(tabular)):
        raise ValueError(f"time-caps given for {extra}, which have a planned P cap already")
    runs = []
    for slot in slots:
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
                category=category,
            )
        )
    return runs


def p1b_runs(
    tab_caps: Mapping[str, int], spe: Mapping[str, int], *, root: Path = CONFIGS
) -> list[P1Run]:
    """The 8 Arm S plateau pilots, slot order (``_pilot_runs``). ``spe`` is not used (an S pilot's
    horizon is in epochs); it is taken so both run-set functions take the same inputs."""
    return _pilot_runs(P1_SLOTS, tab_caps, root, what="P1b")


def alternate_slugs() -> tuple[str, ...]:
    """The datasets that the frozen predictions mark ``role == alternate``, in file order."""
    # plan's reader, not analysis.frozen.load_predictions (sha-checked): runner modules never
    # import the analysis package, and the file is frozen by the prereg manifest anyway.
    rows = _prediction_table(Path("prereg/predictions-v1.csv"))
    return tuple(dict.fromkeys(r["dataset"] for r in rows if r["role"] == "alternate"))


def _alternates(alternates: Sequence[str]) -> list[str]:
    known = alternate_slugs()
    if not alternates:
        raise UsageRefusal("no alternates: name at least one dataset")
    if len(set(alternates)) != len(alternates):
        raise UsageRefusal(f"alternates repeat a dataset: {list(alternates)}")
    if bad := [a for a in alternates if a not in known]:
        raise UsageRefusal(f"{bad} are not alternates (the frozen predictions list {list(known)})")
    return list(alternates)


def p1c_runs(
    alternates: Sequence[str],
    spe: Mapping[str, int],
    *,
    tab_caps: Mapping[str, int] | None = None,
    root: Path = CONFIGS,
) -> list[P1Run]:
    """RD-D7 [frozen reading]: a swapped-in alternate gets the full P1 treatment, in two steps like
    p1a and p1b, all of it in category ``row1/alt-timing`` (about 1.5 GPU-h per alternate).

    * Step 1 (``tab_caps`` None): per alternate, in the order given, its B1 jepa timing run
      (30 epochs, forced checkpoints at 10 and 20) then the 5 ``SHAPE_COMBOS`` shape runs.
    * Step 2 (``tab_caps`` given, once the tabular time-caps exist): one Arm S plateau pilot per
      alternate, its ceiling and cosine length the planned P cap, or ``tab_caps[slug]`` for a
      tabular one (``tab_caps`` names exactly those; ``{}`` when there are none).

    Why the pilot: without one the only conservative projection of the slot is 100% of cap_S,
    about +20 h, which would make the alternate the costliest slot and let L1 drop the very row the
    swap added (D G-7). The ids and seed keys are the primaries' (``p1-{slug}-b1-jepa-s0``, cell
    integer 1000 + the slug's predictions row; D G-7b).
    """
    slugs = _alternates(alternates)
    if tab_caps is not None:
        return _pilot_runs(slugs, tab_caps, root, what="P1c", category=ALT_CATEGORY)
    timing = _horizon(TIMING_EPOCHS, TIMING_EPOCHS, None, False)
    runs: list[P1Run] = []
    for slug in slugs:
        runs.append(
            _run(
                slug,
                "b1",
                "jepa",
                None,
                "timing",
                timing,
                ONE_RERUN,
                force_epochs=TIMING_FORCE_EPOCHS,
                category=ALT_CATEGORY,
            )
        )
        runs += [_shape_run(slug, bb, arm, spe, category=ALT_CATEGORY) for bb, arm in SHAPE_COMBOS]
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


def queue_rows(runs: Sequence[P1Run], *, rebench: bool) -> list[dict[str, str]]:
    """The queue's rows (``genset.ROW_FIELDS``); with ``rebench`` the thermal re-bench is row 0.
    When ``runs`` holds the smoke pair, the eval-timing row follows the later of the two (R16)."""
    rows = [REBENCH_ROW] if rebench else []
    ids = [str(r.run_id) for r in runs]
    after = max(ids.index(i) for i in SMOKE_RUN_IDS) if set(SMOKE_RUN_IDS) <= set(ids) else None
    for i, r in enumerate(runs):
        rows.append((str(r.run_id), "train", "", r.max_resumes, r.budget_category))
        if i == after:
            rows.append(EVAL_TIMING_ROW)
    return [dict(zip(genset.ROW_FIELDS, map(str, row), strict=True)) for row in rows]


def queue_csv(runs: Sequence[P1Run], *, rebench: bool) -> str:
    """The queue file text (``queue_rows``, numbered from 0)."""
    return genset.queue_text(queue_rows(runs, rebench=rebench))


def read_tab_caps(path: Path) -> dict[str, int]:
    """``{slot: epochs}`` from a JSON file (relative paths resolve against the repo root)."""
    doc = json.loads(repo_path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise TypeError(f"{path}: want a JSON object {{slot: epochs}}")
    return doc


# --------------------------------------------------------------------------- generation


class UsageRefusal(ValueError):
    """A refusal that is the caller's argument being wrong (a retry list, an alternate), as
    against a file the generator would have to overwrite: ``tools/gen_configs.py`` exits 2."""


def _inputs() -> tuple[dict, dict[str, int]]:
    pair = json.loads(repo_path(SMOKE_PAIR).read_text(encoding="utf-8"))
    return pair, {slug: steps_per_epoch(slug) for slug in (*P1_SLOTS, ANCHOR)}


@dataclass(frozen=True)
class Generated:
    """What one generator call did. ``configs``: this phase's run configs. ``written`` /
    ``unchanged``: this phase's files (configs and queue) created now / already byte-identical.
    ``manifest_entries``: lines of the rewritten ``MANIFEST-p1.sha256``."""

    configs: tuple[Path, ...]
    written: tuple[Path, ...]
    unchanged: tuple[Path, ...]
    manifest_entries: int


def _write_set(
    runs: list[P1Run],
    phase: str,
    out_root: Path,
    layers_root: Path,
    *,
    rebench: bool,
    append: bool = False,
) -> Generated:
    """Resolve ``runs`` and hand them to ``genset.write_set`` (the refuse-and-manifest core)."""
    rows = prediction_rows()
    configs = {
        str(r.run_id): to_dict(from_dict(resolve_dict(run_fields(r, rows), layers_root)))
        for r in runs
    }
    written = genset.write_set(
        phase,
        configs,
        queue_rows(runs, rebench=rebench),
        out_root=out_root,
        manifest=MANIFEST_NAME,
        append=append,
    )
    out = repo_path(out_root)
    paths = tuple(out / "runs" / f"{i}.yaml" for i in configs)
    unchanged = tuple(p for p in (*paths, out / "queues" / f"{phase}.csv") if p not in written)
    entries = len(genset.read_manifest(out / "runs" / MANIFEST_NAME))
    return Generated(paths, tuple(written), unchanged, entries)


def write_p1a(out_root: Path = CONFIGS, *, layers_root: Path = CONFIGS) -> Generated:
    """Generate ``out_root/runs/<id>.yaml`` for the 51 p1a runs and ``out_root/queues/p1a.csv``
    (re-bench row 0), then rewrite ``MANIFEST-p1.sha256``."""
    return _write_set(p1a_runs(*_inputs()), "p1a", out_root, layers_root, rebench=True)


def write_p1b(
    tab_caps: Mapping[str, int], out_root: Path = CONFIGS, *, layers_root: Path = CONFIGS
) -> Generated:
    """Generate the 8 S-pilot configs and ``out_root/queues/p1b.csv``; rewrite the manifest."""
    _, spe = _inputs()
    runs = p1b_runs(tab_caps, spe, root=layers_root)
    return _write_set(runs, "p1b", out_root, layers_root, rebench=False)


def write_p1c(
    alternates: Sequence[str],
    *,
    out_root: Path = CONFIGS,
    tab_caps: Mapping[str, int] | None = None,
    layers_root: Path = CONFIGS,
) -> list[Path]:
    """RD-D7 (``p1c_runs``): write the alternates' P1 treatment to ``queues/p1c.csv`` and append
    its configs' lines to ``MANIFEST-p1.sha256``. Call it without ``tab_caps`` for the timing and
    shape runs, again with them for the S pilots; the second call appends to the queue. Every
    line and byte that was there is untouched, and a repeated call changes nothing. Returns the
    files written now."""
    spe = {slug: steps_per_epoch(slug) for slug in _alternates(alternates)}
    runs = p1c_runs(alternates, spe, tab_caps=tab_caps, root=layers_root)
    g = _write_set(runs, "p1c", out_root, layers_root, rebench=False, append=True)
    return list(g.written)


def _p1_queue_rows(out_root: Path) -> dict[str, dict[str, str]]:
    """``{run_id: row}`` over the train rows of the p1a, p1b and p1c queues that exist."""
    found: dict[str, dict[str, str]] = {}
    for phase in ("p1a", "p1b", "p1c"):
        path = repo_path(out_root) / "queues" / f"{phase}.csv"
        if path.exists():
            found |= {r["run_id"]: r for r in genset.read_queue_rows(path) if r["kind"] == "train"}
    return found


def _mb_tried(out: Path) -> dict[str, list[int]]:
    """``{base_id: [N, ...]}`` from the ``-mbN`` train rows of ``queues/p1mb.csv``, in queue order.
    The queue is the source of truth; ``p1-mb-retries.json`` is rendered from it, so a crash
    between the two writes is healed by the next call."""
    path = out / "queues" / "p1mb.csv"
    tried: dict[str, list[int]] = {}
    for row in genset.read_queue_rows(path) if path.exists() else []:
        mb = parse_run_id(row["run_id"])
        base = str(replace(mb, micro_batch=None))
        tried.setdefault(base, []).append(mb.micro_batch)
    return tried


def write_p1mb(
    retries: Mapping[str, int], *, out_root: Path = CONFIGS, layers_root: Path = CONFIGS
) -> list[Path]:
    """The P1 micro-batch fallback after an OOM at 256 (X6; C G-14): per ``{base_id: N}``, the
    config ``{base_id}-mb{N}`` (the base config with ``run.run_id`` and ``trainer.micro_batch N``,
    so its kind, seed key and horizon are the base's), one row in ``queues/p1mb.csv`` (the
    base's ``max_resumes`` and category) and a line appended to ``MANIFEST-p1.sha256``.
    ``configs/p1-mb-retries.json`` is the committed list ``{base_id: [N, ...]}``.

    The base must be a train row of the p1a, p1b or p1c queue, with its config pinned and intact;
    ``N`` is 128 or 64; a base falls back, never up (64 after 128 is allowed; the same ``N`` again
    or 128 after 64 is not). Each breach raises ``UsageRefusal`` before anything is written.
    Existing lines, rows and bytes are untouched; the failed 256 attempt has no summary, so it
    never feeds the P1 rates (C G-14). Returns the files written now."""
    if not retries:
        raise UsageRefusal("no retries")
    out = repo_path(out_root)
    runs_dir, listing = out / "runs", out / MB_RETRIES
    queued = _p1_queue_rows(out_root)
    pinned = genset.read_manifest(runs_dir / MANIFEST_NAME)
    tried = _mb_tried(out)  # from p1mb.csv's rows, the source of truth (M2)
    configs, rows = {}, []
    for base_id, n in retries.items():
        try:
            rid = parse_run_id(base_id)
        except ValueError as e:
            raise UsageRefusal(f"--retry {base_id}: {e}") from None
        if rid.phase != "p1" or rid.micro_batch is not None:
            raise UsageRefusal(f"{base_id}: only a plain p1 run id has a micro-batch retry")
        if n not in MB_VALUES:
            raise UsageRefusal(
                f"{base_id}: micro-batch {n!r}, want one of {MB_VALUES} (256 is P1's)"
            )
        path = runs_dir / f"{base_id}.yaml"
        row = queued.get(base_id)
        if (
            row is None
            or not path.exists()
            or pinned.get(path.relative_to(out.parent).as_posix()) != sha256_file(path)
        ):
            raise UsageRefusal(
                f"{base_id}: not a pinned P1 run (a train row of p1a, p1b or p1c, its config "
                f"listed in {MANIFEST_NAME} and unchanged)"
            )
        if n in tried.get(base_id, ()):
            raise UsageRefusal(f"{base_id}: already retried at micro-batch {n}")
        if tried.get(base_id) and n > min(tried[base_id]):
            raise UsageRefusal(
                f"{base_id}: retried at {tried[base_id]} already; it falls back, never up"
            )
        mb_id = str(replace(rid, micro_batch=n))
        base_cfg = read_run_config(path, root=layers_root)
        if base_cfg.run.kind == "smoke":  # smoke_pair.json and p1-evaltiming name the base ids
            raise UsageRefusal(f"{base_id}: a smoke run has no micro-batch retry")
        d = to_dict(base_cfg)
        d["run"]["run_id"], d["trainer"]["micro_batch"] = mb_id, n
        configs[mb_id] = to_dict(from_dict(d))  # the resolver's -mb check is the last word
        rows.append({**{k: row[k] for k in genset.ROW_FIELDS}, "run_id": mb_id})
        tried = {**tried, base_id: [*tried.get(base_id, []), n]}
    written = genset.write_set(
        "p1mb", configs, rows, out_root=out_root, manifest=MANIFEST_NAME, append=True
    )
    text = (json.dumps(tried, indent=2, sort_keys=True) + "\n").encode()
    if not listing.exists() or listing.read_bytes() != text:
        atomic_write_bytes(listing, text)
        written.append(listing)
    return written
