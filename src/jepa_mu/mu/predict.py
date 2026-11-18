"""The μ pipeline's entrypoint: every gate-1 output, from the frozen config [FROZEN, gate 1].

    python -I -m jepa_mu.mu.predict --data-root data --out prereg/mu-v1
    python -I -m jepa_mu.mu.predict --fixture tests/fixtures/mu_fixture --out <dir>/mu-v1

Spec: 07 §7 and §7.1 (outputs, CSV, write order, H2), D3 (masks, seeding), D9
(``degeneracy_report.json``), D13 (``smoke_pair.json``), D15 (cell JSON); 03 §0 (train only),
§1b (the pool), §5 (``mu_subsample.json``, ``medprobe.json``); 06 §6.1 (bitwise determinism).

Why this module is frozen
-------------------------
This is the program whose output *is* the pre-registration: ``prereg/predictions-v1.csv`` and
the files gate 1 hash-pins. If it could drift, the freeze would certify bytes that a re-run
no longer produces, so it is CPU-only, float64, single-threaded and seeded, and ``verify``
re-runs it and compares bytes. Every number it depends on is read from
``configs/mu/pipeline.yaml`` (also frozen); where a frozen module holds the same value as a
constant, the two are asserted equal.

What it writes (07 §7, D9, D13, D15)
------------------------------------
Into ``--out`` (nothing is overwritten; the directory appears atomically, complete)::

    cells/{cell_id}.json      one canonical JSON per (pool row × backbone), cell_id = slug__b
    degeneracy_report.json    D9's pipeline-trigger record over the primary (grid) cells
    smoke_pair.json           D13: the init-gain classification, the order checks, the pair or
                              the escalation, and the mask-grid readout
    OUTPUTS.sha256            sha256sum lines for all of the above and ../predictions-v1.csv,
                              sorted by path, written last
    ../predictions-v1.csv     the 31 columns of 07 §7, one line per cell, sorted by cell_id

How a pool row is computed (07 D2-D8, D13)
------------------------------------------
1. Read the row's manifest, ``train.npz`` and ``mu_subsample.json`` / ``medprobe.json`` through
   ``jepa_mu.mu.reader`` (each file's sha256 checked against the manifest before use; indices
   sorted and inside the train split), then assert the seed and the size min(cap, n_train).
   The reader cannot name val, test or ``splits/`` (03 §0); the registry is not imported, so
   it is not part of the frozen set (controller ruling, Task 13 fix round 1).
2. x = ``flatten(tokenize(spec, train[mu_subsample]))``, rows in index-file order; the medprobe
   rows likewise, for C3.
3. Masks: ``mu_draws(MASK_SPECS[slug], default_rng(12345), 1024)`` with a FRESH generator for
   this row; ρ, P = ``keep_moments(draws.context)``; p_tgt = mean target fraction of the same
   draws; ``expand_moments`` to coordinates. Mask-grid rows repeat this with a fresh
   ``default_rng(12346)`` for the replicate.
4. ``data_side_from_x`` once per row; per backbone a FRESH ``default_rng(0)`` for
   ``predictor_side`` at the row's p_tgt and gain; ``cell_summary``; anchor-role cells add
   ``upstream_sorted_count``; mask-grid cells add ``frac_unstable_replicate``.
5. C1-C3 per row: ``c1_log_size(n_train)``, ``c2_spectral_slope(ds.lam_centred)``,
   ``c3_mst(x_medprobe)``, filed as ``c3_mst_slope`` (m), ``c3_mst_id`` (d = 1/(1 − m), JSON
   null when m ≥ 1) and ``c3_n_distinct`` (controller ruling from the Task 12 review).

Then, with every summary in hand: ``side_ablations`` over the primary grid cells, θ* per domain
from the primary cells (``h2_theta_star``), the two H2 fields on every row (``h2_row_fields``),
``degeneracy_report``, the smoke pair, the bit-for-bit row equalities of 03 §1b.2, and only then
the files (07 §7.1 / D15 write order). Every cell's predictor side is computed independently,
with no cache, as 03 §1b.2 asks for the data side ("no special case in code").

Readings (07 is silent or loose; each is the choice most consistent with D1-D15)
-------------------------------------------------------------------------------
* **Cell JSON = the D15 table, plus every CSV column** (controller ruling, 2026-11-18): the
  identity fields ``cell_id, dataset, backbone, domain, role``, ``c1_log_size``,
  ``c2_spectral_slope``, ``c3_mst_id``, ``c3_mst_slope``, ``c3_n_distinct``,
  ``mu_subsample_sha256``, ``mask_moments_sha256``, ``n_modes``, ``n_excluded``. The CSV is a
  pure projection of the cell files. Its last column is ``c3_mst_slope`` (07 §7 lists all 31),
  and ``c3_mst_id`` is an empty field when d is undefined (controller ruling, Task 12 review).
* ``dataset`` is the pool row's slug (so ``cell_id == f"{dataset}__{backbone}"``); the
  registry slug whose files a smoke row reads (``cifar100``) is configuration, not output.
* ``mu_subsample_sha256`` = sha256 of ``x.tobytes()``: the exact (n, N) C-contiguous float64
  matrix the data side receives (tokenizers.py: "the subsample hash"). It pins the index file,
  the data and the tokenizer at once; the index file's own hash is the manifest's.
* ``mask_moments_sha256`` = sha256 of ``ρ.tobytes() + P.tobytes()``, the token-level float64
  moments ``keep_moments`` returns. The coordinate expansion is an exact gather.
* ``OUTPUTS.sha256`` lists the CSV as ``../predictions-v1.csv``, so one file certifies every
  output and ``sha256sum -c OUTPUTS.sha256`` works from the output directory; the paths do
  not depend on the directory's name, which lets ``verify`` re-run into scratch space.
* The replicate is a full μ record (its own data side and p_tgt, the same 64 predictor draws
  at that p_tgt); only its mean ``frac_unstable`` is filed, as ``frac_unstable_replicate``
  (D13, D15). The readout's per-draw fractions are count_i / (n_valid_data · L_valid,i), from
  the filed per-draw fields, asserted to average exactly to ``frac_unstable``.
* Smoke-pair escalation reason: the first failing order check (``order_check_failed:<n>``)
  wins over ``no_zero_setting``, because a failed check means a bug and must not be hidden.
  Checks 2 and 3 need both a zero and a positive setting and are evaluated only then.
  ``r_max`` is max r_k of the ``anchor`` row's data side (07 D13: "the anchor's").
* The 03 §1b.2 equalities (``equal_rows``) are asserted, not just reported: a difference is a
  determinism or data bug, and predict raises before writing anything. Compared on every field
  the two cells share except the identity fields and ``upstream_sorted_*`` /
  ``frac_unstable_replicate`` (D15), with exact (unrounded) equality.
* ``--fixture DIR``: DIR is the data root and ``DIR/pool.yaml`` replaces the pool, the anchor
  and ``equal_rows``. It may override only the Monte-Carlo sizes ``n_init_draws``,
  ``mu_subsample_cap`` and ``medprobe_size`` (so the fixture runs in seconds and exercises
  strict subsets); seeds and thresholds always come from pipeline.yaml. The real pool's count
  assertions (37 / 77 / 24 / 9-6-9, D9's n_expected = 24) are skipped, as 07 §7.1 allows.
* In the real pool ``tokenizer`` and ``mask`` must equal the slug. Only a fixture row may
  borrow another slug's tokenizer or mask (``tokenizers.spec_for`` and ``masks.MASK_SPECS``
  are keyed by pool slug, and the fixture must stay small).
* An existing ``--out`` or CSV is never overwritten: superseded outputs are moved by hand
  (plan Task 14 Step 4), not clobbered.
* ``--data-root`` defaults to ``<repo>/data``, anchored on ``REPO_ROOT`` as the config paths
  are, so the default does not depend on the working directory.
* Threads are checked three times: ``main`` asserts one thread per pool *before*
  ``threadpool_limits`` (the only point where a failed import-time pin is still visible), and
  ``run`` asserts again inside it, before and after the computation.
"""

# Thread pinning comes first (06 §6.1, 07 §7). BLAS and OpenMP size their thread pools once,
# when the library loads, so these must be set before numpy is imported anywhere in this
# process. They are hard-set, not setdefault: a caller's OMP_NUM_THREADS=8 must not reach the
# frozen pipeline, because a different thread count reorders floating-point reductions.
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import hashlib
import itertools
import math
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from jepa_mu.data.masks import MASK_SPECS, keep_moments, mu_draws
from jepa_mu.data.tokenizers import coord_token_index, flatten, spec_for, tokenize
from jepa_mu.models.recipes import load_recipe, strict_yaml_load
from jepa_mu.mu import aggregate, reader, spectrum
from jepa_mu.mu import controls as h5_controls
from jepa_mu.mu.aggregate import (
    cell_summary,
    degeneracy_report,
    h2_row_fields,
    h2_theta_star,
    side_ablations,
    upstream_sorted_count,
)
from jepa_mu.mu.predictor_side import PredSide, predictor_side
from jepa_mu.mu.spectrum import DataSide, data_side_from_x, expand_moments
from jepa_mu.utils.hashing import canonical_json, sha256_file

REPO_ROOT = Path(__file__).resolve().parents[3]
PIPELINE_YAML = REPO_ROOT / "configs" / "mu" / "pipeline.yaml"
DATA_ROOT = REPO_ROOT / "data"  # the --data-root default: anchored like the config, not on cwd
FIXTURE_POOL = "pool.yaml"
OUTPUTS_FILE = "OUTPUTS.sha256"

# 07 §7: the predictions CSV, column for column: the 31 columns of 07 §7, in its order.
CSV_COLUMNS = (
    "cell_id", "dataset", "backbone", "domain", "role",
    "unstable_count", "unstable_count_sd", "unstable_count_min", "unstable_count_max",
    "unstable_count_eps_lo", "unstable_count_eps_hi", "mu_max", "frac_unstable",
    "data_side_only", "pred_side_only", "pred_factor_scalar",
    "c1_log_size", "c2_spectral_slope", "c3_mst_id",
    "n_modes", "n_excluded", "decoupling_residual",
    "mu_subsample_sha256", "mask_moments_sha256",
    "frac_unstable_eq", "unstable_count_eq", "mu_max_eq",
    "pred_init_gain", "theta_star_domain", "h2_predicted_positive",
    "c3_mst_slope",
)  # fmt: skip
IDENTITY_FIELDS = ("cell_id", "dataset", "backbone", "domain", "role")
# Fields only one role carries; excluded from the 03 §1b.2 equality (07 D15 "Row-specific").
ROLE_SPECIFIC_FIELDS = (
    "upstream_sorted_count",
    "upstream_sorted_total",
    "upstream_sorted_frac",
    "frac_unstable_replicate",
)
ROLES = ("primary", "anchor", "alternate", "smoke")
DOMAINS = ("ts", "audio", "tab", "anchor")
H2_DOMAINS = ("ts", "audio", "tab")
FIXTURE_OVERRIDABLE = ("n_init_draws", "mu_subsample_cap", "medprobe_size")


class PipelineError(Exception):
    """A pinned input, invariant or configuration of the frozen pipeline failed: a hard stop."""


# --------------------------------------------------------------------------- configuration


@dataclass(frozen=True)
class Row:
    """One pool row (03 §1b.2). ``data`` / ``tokenizer`` / ``mask`` default to ``slug``."""

    slug: str
    role: str
    domain: str
    backbones: tuple[str, ...]
    data: str
    tokenizer: str
    mask: str
    grid: str | None = None  # "mask" (mask-ratio grid) or "gain" (init-gain grid); smoke only
    key: str | None = None  # the 07 D13 key of a smoke row
    context_ratio: float | None = None  # mask-grid rows
    gain: float = 1.0  # init-gain rows: g (07 D6, D13); 1.0 everywhere else
    nominal_std: float | None = None  # init-gain rows: 0.02·g, a label


@dataclass(frozen=True)
class Config:
    seed_mask: int
    seed_mask_replicate: int
    seed_init: int
    seed_subsample: int
    n_mask_draws: int
    n_init_draws: int
    mu_subsample_cap: int
    medprobe_size: int
    backbones: tuple[str, ...]
    backbone_root: Path
    predictions_csv: str
    anchor: str
    equal_rows: tuple[tuple[str, str], ...]
    pool: tuple[Row, ...]
    fixture: bool
    expected: Mapping[str, Any] | None  # pipeline.yaml ``expected``; None under --fixture


_PIPELINE_KEYS = (
    "seeds", "n_mask_draws", "n_init_draws", "mu_subsample_cap", "medprobe_size", "thresholds",
    "backbones", "backbone_root", "predictions_csv", "pool_source", "expected", "anchor",
    "equal_rows", "pool",
)  # fmt: skip
_SEED_KEYS = ("mask", "mask_replicate", "init", "subsample")
_EXPECTED_KEYS = (
    "pool_rows", "roles", "cells", "grid_cells", "domain_cells", "mask_grid", "gain_grid",
    "smoke_backbones",
)  # fmt: skip
_ROW_REQUIRED = ("slug", "role", "domain", "backbones")
_ROW_OPTIONAL = ("data", "tokenizer", "mask", "grid", "key", "context_ratio", "gain", "nominal_std")
_SMOKE_FIELDS = {"mask": ("key", "context_ratio"), "gain": ("key", "gain", "nominal_std")}


def _keys(where: str, got: Any, required: Sequence[str], optional: Sequence[str] = ()) -> None:
    if not isinstance(got, dict):
        raise PipelineError(f"{where}: want a mapping, got {type(got).__name__}")
    missing = sorted(set(required) - set(got))
    unknown = sorted(set(got) - set(required) - set(optional))
    if missing or unknown:
        raise PipelineError(f"{where}: missing keys {missing}, unknown keys {unknown}")


def _int(where: str, v: Any, minimum: int = 0) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < minimum:
        raise PipelineError(f"{where}: {v!r} is not an int >= {minimum}")
    return v


def _positive(where: str, v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
        raise PipelineError(f"{where}: {v!r} is not a finite number > 0")
    return float(v)


def _parse_row(i: int, raw: Any) -> Row:
    where = f"pool[{i}]"
    _keys(where, raw, _ROW_REQUIRED, _ROW_OPTIONAL)
    slug = raw["slug"]
    if not isinstance(slug, str) or not slug:
        raise PipelineError(f"{where}: slug {slug!r}")
    where = f"pool row {slug!r}"
    if raw["role"] not in ROLES or raw["domain"] not in DOMAINS:
        raise PipelineError(f"{where}: role {raw['role']!r} / domain {raw['domain']!r}")
    backbones = raw["backbones"]
    if not isinstance(backbones, list) or not backbones or len(set(backbones)) != len(backbones):
        raise PipelineError(f"{where}: backbones must be a non-empty list without repeats")
    grid = raw.get("grid")
    if (raw["role"] == "smoke") != (grid is not None):
        raise PipelineError(f"{where}: exactly the smoke rows carry a grid (mask or gain)")
    if raw["role"] in ("anchor", "smoke") and raw["domain"] != "anchor":
        raise PipelineError(f"{where}: anchor and smoke rows have domain 'anchor' (03 §1b.2)")
    smoke_fields = {f for fields in _SMOKE_FIELDS.values() for f in fields}
    if grid is None:
        extra = sorted(smoke_fields & set(raw))
    else:
        if grid not in _SMOKE_FIELDS:
            raise PipelineError(f"{where}: grid {grid!r}, want one of {sorted(_SMOKE_FIELDS)}")
        missing = sorted(set(_SMOKE_FIELDS[grid]) - set(raw))
        if missing:
            raise PipelineError(f"{where}: a {grid}-grid row needs {missing}")
        extra = sorted((smoke_fields - set(_SMOKE_FIELDS[grid])) & set(raw))
    if extra:
        raise PipelineError(f"{where}: fields {extra} do not belong to this row's grid")
    for name in ("data", "tokenizer", "mask", "key"):
        if name in raw and (not isinstance(raw[name], str) or not raw[name]):
            raise PipelineError(f"{where}: {name} {raw[name]!r}")
    return Row(
        slug=slug,
        role=raw["role"],
        domain=raw["domain"],
        backbones=tuple(backbones),
        data=raw.get("data", slug),
        tokenizer=raw.get("tokenizer", slug),
        mask=raw.get("mask", slug),
        grid=grid,
        key=raw.get("key"),
        context_ratio=_positive(f"{where}.context_ratio", raw["context_ratio"])
        if "context_ratio" in raw
        else None,
        gain=_positive(f"{where}.gain", raw["gain"]) if "gain" in raw else 1.0,
        nominal_std=_positive(f"{where}.nominal_std", raw["nominal_std"])
        if "nominal_std" in raw
        else None,
    )


def _check_module_pins(p: Mapping[str, Any]) -> None:
    """pipeline.yaml and the frozen modules' constants must agree (never choose between them)."""
    th = p["thresholds"]
    _keys("pipeline.thresholds", th, ("unstable", "eps", "exclude_rel", "saturation"))
    pins = (
        ("thresholds.unstable", th["unstable"], aggregate.THRESH),
        ("thresholds.eps", th["eps"], aggregate.EPS),
        ("thresholds.exclude_rel", th["exclude_rel"], spectrum.EXCLUDE_REL),
        ("thresholds.saturation", th["saturation"], aggregate.SATURATION_THRESHOLD),
        ("expected.grid_cells", p["expected"]["grid_cells"], aggregate.N_GRID_CELLS),
    )
    for name, value, constant in pins:
        if isinstance(value, bool) or value != constant:
            raise PipelineError(f"pipeline.yaml {name} = {value!r}, frozen module has {constant!r}")


def _check_pool(rows: Sequence[Row], backbones: Sequence[str], anchor: str, fixture: bool) -> None:
    slugs = [r.slug for r in rows]
    if len(set(slugs)) != len(slugs):
        raise PipelineError("pool slugs must be unique")
    by_slug = {r.slug: r for r in rows}
    for r in rows:
        if not set(r.backbones) <= set(backbones):
            raise PipelineError(f"pool row {r.slug!r}: backbones {r.backbones} not in {backbones}")
        if r.mask not in MASK_SPECS:
            raise PipelineError(f"pool row {r.slug!r}: no mask spec {r.mask!r}")
        if not fixture and (r.tokenizer != r.slug or r.mask != r.slug):
            raise PipelineError(f"pool row {r.slug!r}: only a fixture row may borrow a spec")
    if anchor not in by_slug or by_slug[anchor].role != "anchor":
        raise PipelineError(f"anchor {anchor!r} is not an anchor-role pool row")
    if [r.slug for r in rows if r.role == "anchor"] != [anchor]:
        raise PipelineError("the pool must have exactly one anchor-role row, the anchor")
    for grid in ("mask", "gain"):
        members = [r for r in rows if r.grid == grid]
        if len(members) < 2:
            raise PipelineError(f"the {grid} grid needs at least 2 settings")
        if any(len(r.backbones) != 1 for r in members):
            raise PipelineError(f"{grid}-grid rows have exactly one backbone (07 D13)")
        label = [r.context_ratio if grid == "mask" else r.gain for r in members]
        if len(set(label)) != len(label):
            raise PipelineError(f"{grid}-grid settings must be distinct (07 D13: no ties)")
    smoke_backbones = {r.backbones for r in rows if r.grid is not None}
    if len(smoke_backbones) != 1:
        raise PipelineError("both smoke grids use one and the same backbone (07 D13)")


def _check_real_pool(rows: Sequence[Row], p: Mapping[str, Any]) -> None:
    """The real pool is exactly 03 §1b.2, in its order (= masks.MASK_SPECS order)."""
    exp = p["expected"]
    _keys("pipeline.expected", exp, _EXPECTED_KEYS)
    if [r.slug for r in rows] != list(MASK_SPECS):
        raise PipelineError("pool rows != masks.MASK_SPECS (03 §1b.2 order)")
    if len(rows) != exp["pool_rows"]:
        raise PipelineError(f"{len(rows)} pool rows, expected {exp['pool_rows']}")
    roles = {role: sum(r.role == role for r in rows) for role in ROLES}
    if roles != dict(exp["roles"]):
        raise PipelineError(f"pool roles {roles}, expected {exp['roles']}")
    n_cells = sum(len(r.backbones) for r in rows)
    if n_cells != exp["cells"]:
        raise PipelineError(f"{n_cells} cells, expected {exp['cells']}")
    for grid in ("mask", "gain"):
        n = sum(r.grid == grid for r in rows)
        if n != exp[f"{grid}_grid"]:
            raise PipelineError(f"{n} {grid}-grid rows, expected {exp[f'{grid}_grid']}")
    for r in rows:
        if r.grid is not None and (list(r.backbones) != exp["smoke_backbones"] or
                                   r.data != p["anchor"]):  # fmt: skip
            raise PipelineError(f"{r.slug}: smoke rows read the anchor's data with B1 (07 D13)")
        if r.grid is None and (r.data != r.slug or list(r.backbones) != list(p["backbones"])):
            raise PipelineError(f"{r.slug}: a dataset row reads its own data, all backbones")


def load_config(fixture_dir: Path | None = None, pipeline_yaml: Path = PIPELINE_YAML) -> Config:
    """``configs/mu/pipeline.yaml``, checked; with ``fixture_dir``, its ``pool.yaml`` replaces the
    pool, the anchor and ``equal_rows`` and may override the Monte-Carlo sizes (Readings)."""
    doc = strict_yaml_load(pipeline_yaml)
    _keys(str(pipeline_yaml), doc, ("pipeline",))
    p = doc["pipeline"]
    _keys("pipeline", p, _PIPELINE_KEYS)
    _keys("pipeline.seeds", p["seeds"], _SEED_KEYS)
    _check_module_pins(p)
    sizes = {k: p[k] for k in ("n_mask_draws", *FIXTURE_OVERRIDABLE)}
    pool_doc = {"pool": p["pool"], "anchor": p["anchor"], "equal_rows": p["equal_rows"]}
    if fixture_dir is not None:
        fx = strict_yaml_load(Path(fixture_dir) / FIXTURE_POOL)
        _keys(f"{fixture_dir}/{FIXTURE_POOL}", fx, ("fixture",))
        fx = fx["fixture"]
        _keys("fixture", fx, ("pool", "anchor", "equal_rows", "overrides"))
        _keys("fixture.overrides", fx["overrides"], (), FIXTURE_OVERRIDABLE)
        sizes.update(fx["overrides"])
        pool_doc = {k: fx[k] for k in pool_doc}
    for name, v in sizes.items():
        _int(name, v, minimum=1)
    seeds = {k: _int(f"seeds.{k}", p["seeds"][k]) for k in _SEED_KEYS}
    backbones = tuple(p["backbones"])
    if not isinstance(pool_doc["pool"], list):
        raise PipelineError("pool must be a list of rows")
    rows = tuple(_parse_row(i, raw) for i, raw in enumerate(pool_doc["pool"]))
    fixture = fixture_dir is not None
    _check_pool(rows, backbones, pool_doc["anchor"], fixture)
    if not fixture:
        _check_real_pool(rows, p)
    slugs = {r.slug for r in rows}
    equal_rows = []
    for pair in pool_doc["equal_rows"]:
        if not isinstance(pair, list) or len(pair) != 2 or not set(pair) <= slugs:
            raise PipelineError(f"equal_rows entry {pair!r} must name two pool rows")
        equal_rows.append((pair[0], pair[1]))
    return Config(
        seed_mask=seeds["mask"],
        seed_mask_replicate=seeds["mask_replicate"],
        seed_init=seeds["init"],
        seed_subsample=seeds["subsample"],
        n_mask_draws=sizes["n_mask_draws"],
        n_init_draws=sizes["n_init_draws"],
        mu_subsample_cap=sizes["mu_subsample_cap"],
        medprobe_size=sizes["medprobe_size"],
        backbones=backbones,
        backbone_root=REPO_ROOT / p["backbone_root"],
        predictions_csv=p["predictions_csv"],
        anchor=pool_doc["anchor"],
        equal_rows=tuple(equal_rows),
        pool=rows,
        fixture=fixture,
        expected=None if fixture else p["expected"],
    )


# --------------------------------------------------------------------------- threads


def assert_single_threaded(info: Sequence[Mapping[str, Any]] | None = None) -> None:
    """Every thread pool threadpoolctl sees must run 1 thread, and a BLAS pool must be visible
    (otherwise the check would pass vacuously)."""
    info = threadpool_info() if info is None else info
    if not any(pool.get("user_api") == "blas" for pool in info):
        raise PipelineError("threadpoolctl sees no BLAS pool: cannot check thread pinning")
    bad = [
        f"{pool.get('internal_api')} ({pool.get('filepath')}): {pool.get('num_threads')}"
        for pool in info
        if pool.get("num_threads") != 1
    ]
    if bad:
        raise PipelineError(f"thread pools not pinned to 1 thread: {bad}")


# --------------------------------------------------------------------------- inputs (train only)


@dataclass(frozen=True, eq=False)
class TrainData:
    arrays: dict[str, np.ndarray]
    n_train: int
    mu_idx: np.ndarray
    med_idx: np.ndarray
    manifest: dict

    def rows(self, idx: np.ndarray, tabular: bool) -> Any:
        x = self.arrays["x"][idx]
        return (x, self.arrays["cat"][idx]) if tabular else x


def _subset(
    slug: str, name: str, data_root: Path, manifest: dict, n_train: int, k: int, seed: int
) -> np.ndarray:
    """A train-split index file (``reader.load_index``: hash-checked, sorted, inside train) with
    the pinned seed and size min(k, n_train) (03 §5.1, §5.3)."""
    idx, got_seed = reader.load_index(slug, name, data_root, manifest, n_train)
    if isinstance(got_seed, bool) or got_seed != seed:
        raise PipelineError(f"[{slug}] {name}.json: seed {got_seed!r}, pinned {seed} (03 §5)")
    if idx.size != min(k, n_train):
        raise PipelineError(f"[{slug}] {name}.json: {idx.size} indices, want min({k}, {n_train})")
    return idx


def load_train(slug: str, data_root: Path, cfg: Config) -> TrainData:
    """The only reads of a dataset, all through ``reader``: manifest, train.npz, two index files."""
    manifest = reader.read_manifest(slug, data_root)
    arrays = reader.load_train(slug, data_root, manifest)
    n_train = int(arrays["x"].shape[0])
    seed = cfg.seed_subsample
    mu_idx = _subset(slug, "mu_subsample", data_root, manifest, n_train, cfg.mu_subsample_cap, seed)
    med_idx = _subset(slug, "medprobe", data_root, manifest, n_train, cfg.medprobe_size, seed)
    return TrainData(arrays, n_train, mu_idx, med_idx, manifest)


# --------------------------------------------------------------------------- one pool row


@dataclass(frozen=True, eq=False)
class MaskMoments:
    p_tgt: float
    m_mean: np.ndarray  # coordinate-level ρ
    m_outer: np.ndarray  # coordinate-level P
    sha256: str  # of the token-level ρ and P bytes


def mask_moments(mask: str, seed: int, n_draws: int, coord: np.ndarray) -> MaskMoments:
    """07 D3 with a FRESH generator: never shared between rows, never reused for anything else."""
    draws = mu_draws(MASK_SPECS[mask], np.random.default_rng(seed), n_draws)
    rho, p_outer = keep_moments(draws.context)
    p_tgt = float(draws.target.mean())  # the same draws (07 D5)
    rho = np.ascontiguousarray(rho, dtype=np.float64)
    p_outer = np.ascontiguousarray(p_outer, dtype=np.float64)
    sha = hashlib.sha256(rho.tobytes() + p_outer.tobytes()).hexdigest()
    m_mean, m_outer = expand_moments(rho, p_outer, coord)
    return MaskMoments(p_tgt, m_mean, m_outer, sha)


@dataclass(eq=False)
class RowResult:
    ds: DataSide
    controls: dict[str, Any]  # c1-c3 and the two hashes, shared by the row's cells
    cells: dict[str, tuple[PredSide, dict[str, Any]]]  # cell_id -> (PredSide, summary)


def compute_row(row: Row, cfg: Config, data_root: Path, recipes: Mapping[str, Any]) -> RowResult:
    data = load_train(row.data, data_root, cfg)
    spec = spec_for(row.tokenizer, data.manifest)
    if MASK_SPECS[row.mask].n_tokens != spec.n_tokens:
        raise PipelineError(f"{row.slug}: mask has {MASK_SPECS[row.mask].n_tokens} tokens, "
                            f"tokenizer {spec.n_tokens}")  # fmt: skip
    tabular = spec.kind == "tab"
    x = flatten(tokenize(spec, data.rows(data.mu_idx, tabular)))  # rows in index-file order
    x_med = flatten(tokenize(spec, data.rows(data.med_idx, tabular)))
    coord = coord_token_index(spec)
    mm = mask_moments(row.mask, cfg.seed_mask, cfg.n_mask_draws, coord)
    ds = data_side_from_x(x, mm.m_mean, mm.m_outer)
    c3 = h5_controls.c3_mst(x_med)  # H5 ranks C3 by m; d is None when m >= 1
    controls = {
        "c1_log_size": h5_controls.c1_log_size(data.n_train),
        "c2_spectral_slope": h5_controls.c2_spectral_slope(ds.lam_centred),  # never ds.lam (D2)
        "c3_mst_slope": c3.slope_m,
        "c3_mst_id": c3.id_d,
        "c3_n_distinct": c3.n_distinct,
        "mu_subsample_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
        "mask_moments_sha256": mm.sha256,
    }
    replicate = None
    if row.grid == "mask":  # 07 D13: the same record on the replicate mask stream
        mm_rep = mask_moments(row.mask, cfg.seed_mask_replicate, cfg.n_mask_draws, coord)
        replicate = (mm_rep.p_tgt, data_side_from_x(x, mm_rep.m_mean, mm_rep.m_outer))
    del x, x_med, data
    cells: dict[str, tuple[PredSide, dict[str, Any]]] = {}
    for b in row.backbones:
        ps = _pred(recipes[b], mm.p_tgt, row.gain, cfg)
        summary = cell_summary(ds, ps)
        if row.role == "anchor":
            summary.update(upstream_sorted_count(ds, ps))
        if replicate is not None:
            p_rep, ds_rep = replicate
            ps_rep = _pred(recipes[b], p_rep, row.gain, cfg)
            summary["frac_unstable_replicate"] = cell_summary(ds_rep, ps_rep)["frac_unstable"]
        cells[f"{row.slug}__{b}"] = (ps, summary)
    return RowResult(ds, controls, cells)


def _pred(recipe: Any, p_tgt: float, gain: float, cfg: Config) -> PredSide:
    """The D6 ensemble with a FRESH ``default_rng(0)``: every cell draws the same 64 W_p."""
    rng = np.random.default_rng(cfg.seed_init)
    return predictor_side(recipe, p_tgt, cfg.n_init_draws, rng, gain=gain)


# --------------------------------------------------------------------------- smoke pair (D13)


def classify(summary: Mapping[str, Any]) -> str:
    """07 D13: zero iff every draw has |U| = 0, positive iff every draw has |U| >= 1."""
    if summary["unstable_count_max"] == 0:
        return "zero"
    if summary["unstable_count_min"] >= 1:
        return "positive"
    return "mixed"


def select_pair(settings: Sequence[Mapping[str, Any]]) -> tuple[dict | None, str | None]:
    """07 D13 Case 1 on settings in strictly increasing gain order.

    Each setting needs ``slug``, ``gain``, ``class``, ``mu_max`` and, for check 5, ``r_modes``
    and ``p_tgt`` (unrounded). Returns ``(pair, None)`` or ``(None, reason)``.
    """
    gains = [s["gain"] for s in settings]
    if any(a >= b for a, b in itertools.pairwise(gains)):
        raise PipelineError(f"init-gain settings are not in strictly increasing gain: {gains}")
    cls = [s["class"] for s in settings]
    zero = [i for i, c in enumerate(cls) if c == "zero"]
    positive = [i for i, c in enumerate(cls) if c == "positive"]
    lo = zero[0] if zero else None  # -mulo: the smallest-g zero setting
    hi = positive[-1] if positive else None  # -muhi: the largest-g positive setting
    n = len(settings)
    checks: dict[int, bool] = {
        1: any(s["gain"] == 1.0 and c == "positive" for s, c in zip(settings, cls, strict=True)),
    }
    if lo is not None and hi is not None:
        checks[2] = all(cls[j] == "zero" for j in range(lo + 1, n)) and all(
            cls[j] == "positive" for j in range(hi)
        )
        between = range(hi + 1, lo)
        checks[3] = hi < lo and len(between) <= 1 and all(cls[j] == "mixed" for j in between)
    mu = [s["mu_max"] for s in settings]
    checks[4] = all(a > b for a, b in itertools.pairwise(mu))
    first = settings[0]
    checks[5] = all(
        s["r_modes"] == first["r_modes"] and s["p_tgt"] == first["p_tgt"] for s in settings
    )
    failed = [k for k in sorted(checks) if not checks[k]]
    if failed:
        return None, f"order_check_failed:{failed[0]}"
    if lo is None:
        return None, "no_zero_setting"
    mulo, muhi = settings[lo], settings[hi]
    return {
        "mulo": mulo["slug"],
        "muhi": muhi["slug"],
        "mulo_gain": mulo["gain"],
        "muhi_gain": muhi["gain"],
    }, None


def per_draw_fractions(summary: Mapping[str, Any]) -> list[float]:
    """count_i / (n_valid_data · L_valid,i), the per-draw values ``frac_unstable`` averages."""
    d_fam = len(summary["t_modes_per_draw"][0])
    n_valid = summary["n_valid_data"]
    fracs = [
        c / (n_valid * (d_fam - k))
        for c, k in zip(summary["counts_per_draw"], summary["n_excluded_pred"], strict=True)
    ]
    if float(np.mean(np.asarray(fracs, dtype=np.float64))) != summary["frac_unstable"]:
        raise PipelineError("per-draw fractions do not average to frac_unstable")
    return fracs


def mask_grid_readout(settings: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """07 D13's report-only separation readout over the mask-ratio settings.

    Each setting needs ``slug``, ``context_ratio``, ``frac_unstable``, ``fracs`` (per draw) and
    ``frac_rep`` (the replicate's mean). lo = argmin, hi = argmax of ``frac_unstable``; an exact
    tie goes to the smaller context ratio for lo and the larger for hi.
    """
    lo = min(settings, key=lambda s: (s["frac_unstable"], s["context_ratio"]))
    hi = max(settings, key=lambda s: (s["frac_unstable"], s["context_ratio"]))
    d = np.asarray(hi["fracs"], dtype=np.float64) - np.asarray(lo["fracs"], dtype=np.float64)
    mean_d = float(np.mean(d))
    se_d = float(np.std(d, ddof=1)) / math.sqrt(d.size)  # the paired SD (07 D13)
    return {
        "lo": lo["slug"],
        "hi": hi["slug"],
        "mean_diff": mean_d,
        "se_diff": se_d,
        "frac_rep_lo": lo["frac_rep"],
        "frac_rep_hi": hi["frac_rep"],
        "separated": bool(mean_d > 3.0 * se_d and hi["frac_rep"] > lo["frac_rep"]),
    }


def smoke_pair(cfg: Config, summaries: Mapping[str, Mapping[str, Any]], r_max: float) -> dict:
    gain_rows = sorted((r for r in cfg.pool if r.grid == "gain"), key=lambda r: r.gain)
    grid, settings = [], []
    for r in gain_rows:
        s = summaries[f"{r.slug}__{r.backbones[0]}"]
        entry = {
            "slug": r.slug,
            "key": r.key,
            "gain": r.gain,
            "nominal_std": r.nominal_std,
            "class": classify(s),
            **{k: s[k] for k in ("unstable_count", "unstable_count_min", "unstable_count_max",
                                 "frac_unstable", "mu_max")},
        }  # fmt: skip
        grid.append(entry)
        settings.append({**entry, "r_modes": s["r_modes"], "p_tgt": s["p_tgt"]})
    pair, escalation = select_pair(settings)
    mask_rows = sorted((r for r in cfg.pool if r.grid == "mask"), key=lambda r: r.context_ratio)
    readout = []
    for r in mask_rows:
        s = summaries[f"{r.slug}__{r.backbones[0]}"]
        readout.append({
            "slug": r.slug,
            "context_ratio": r.context_ratio,
            "frac_unstable": s["frac_unstable"],
            "fracs": per_draw_fractions(s),
            "frac_rep": s["frac_unstable_replicate"],
        })  # fmt: skip
    return {
        "grid": grid,
        "r_max": r_max,
        "pair": pair,
        "escalation": escalation,
        "mask_grid_readout": mask_grid_readout(readout),
    }


# --------------------------------------------------------------------------- assembly


def _merge(*parts: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for part in parts:
        clash = sorted(set(out) & set(part))
        if clash:
            raise PipelineError(f"cell record fields defined twice: {clash}")
        out.update(part)
    return out


def check_equal_rows(cfg: Config, records: Mapping[str, Mapping[str, Any]]) -> None:
    """03 §1b.2 / 07 D15: the listed rows equal their reference bit for bit on shared fields."""
    skip = {"cell_id", "dataset", "role", *ROLE_SPECIFIC_FIELDS}
    rows = {r.slug: r for r in cfg.pool}
    for a, ref in cfg.equal_rows:
        common = [b for b in rows[a].backbones if b in rows[ref].backbones]
        if not common:
            raise PipelineError(f"equal_rows {a} / {ref}: no common backbone")
        for b in common:
            ra, rr = records[f"{a}__{b}"], records[f"{ref}__{b}"]
            ka, kr = set(ra) - skip, set(rr) - skip
            diff = sorted(ka ^ kr) + sorted(k for k in ka & kr if ra[k] != rr[k])
            if diff:
                raise PipelineError(f"{a}__{b} differs from {ref}__{b} (03 §1b.2) in {diff}")


def compute(cfg: Config, data_root: Path, log=None) -> dict[str, Any]:
    """Every summary first, then θ*, the H2 fields, the reports and the equality checks
    (07 §7.1 / D15 write order). Writes nothing."""
    log = log or (lambda msg: print(f"[predict] {msg}", file=sys.stderr, flush=True))
    recipes = {b: load_recipe(b, cfg.backbone_root) for b in cfg.backbones}
    results: dict[str, RowResult] = {}
    for row in cfg.pool:
        t0 = time.monotonic()
        results[row.slug] = res = compute_row(row, cfg, data_root, recipes)
        log(f"{row.slug}: N={res.ds.a_all.size} cells={len(res.cells)} "
            f"({time.monotonic() - t0:.1f} s)")  # fmt: skip

    cells = {cid: (res.ds, ps) for res in results.values() for cid, (ps, _) in res.cells.items()}
    summaries = {cid: s for res in results.values() for cid, (_, s) in res.cells.items()}
    row_of = {cid: row for row in cfg.pool for cid in results[row.slug].cells}
    primary = sorted(cid for cid, row in row_of.items() if row.role == "primary")
    domain_cells = {d: [c for c in primary if row_of[c].domain == d] for d in H2_DOMAINS}
    domain_cells = {d: cs for d, cs in domain_cells.items() if cs}
    if not cfg.fixture:  # 07 §7.1: 9 / 6 / 9, and D9's 24; only a fixture skips this
        exp = cfg.expected
        lengths = {d: len(cs) for d, cs in domain_cells.items()}
        if lengths != dict(exp["domain_cells"]) or len(primary) != exp["grid_cells"]:
            raise PipelineError(f"primary cells per domain {lengths}, expected "
                                f"{exp['domain_cells']} (07 §7.1)")  # fmt: skip
    # Controller ruling (2026-11-18): D9's n_expected stays at its default 24 on the real pool.
    n_expected = aggregate.N_GRID_CELLS if not cfg.fixture else len(primary)

    side = side_ablations(cells, primary)  # grid = the primary cells; anchor out (07 D10)
    theta = h2_theta_star(summaries, domain_cells)  # after every summary exists (07 §7.1)
    records = {}
    for cid in sorted(summaries):
        row = row_of[cid]
        identity = {
            "cell_id": cid,
            "dataset": row.slug,
            "backbone": cid.rsplit("__", 1)[1],
            "domain": row.domain,
            "role": row.role,
            "pred_init_gain": row.gain,
        }
        h2 = h2_row_fields(summaries[cid]["frac_unstable"], row.domain, theta)
        records[cid] = _merge(identity, summaries[cid], side[cid], results[row.slug].controls, h2)
    check_equal_rows(cfg, records)
    return {
        "records": records,
        "degeneracy": degeneracy_report(summaries, primary, n_expected=n_expected),
        "smoke_pair": smoke_pair(cfg, summaries, float(np.max(results[cfg.anchor].ds.r))),
        "theta_star": theta,
    }


# --------------------------------------------------------------------------- writing


def _csv_field(v: Any) -> str:
    """07 §7: floats ``%.12g`` (as canonical JSON), ``null`` -> empty, bools ``true``/``false``."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if not math.isfinite(v):
            raise PipelineError(f"non-finite CSV value {v!r}")
        return f"{float(v):.12g}"
    if isinstance(v, str) and not any(ch in v for ch in ',"\n\r'):
        return v
    raise PipelineError(f"value {v!r} has no CSV form")


def predictions_csv(records: Mapping[str, Mapping[str, Any]]) -> str:
    lines = [",".join(CSV_COLUMNS)]
    for cid in sorted(records):
        lines.append(",".join(_csv_field(records[cid][col]) for col in CSV_COLUMNS))
    return "\n".join(lines) + "\n"


def _write_text(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def write_outputs(out: Path, csv_name: str, result: Mapping[str, Any]) -> None:
    """Stage everything, write ``OUTPUTS.sha256`` last, then move the directory and only then the
    CSV into place. A crash leaves no half-written ``out``; nothing existing is overwritten. The
    one non-atomic step is between the two moves: a crash there leaves ``out`` without the CSV,
    which ``verify`` reports (``MISSING ../predictions-v1.csv``), never a lone CSV that would
    read as a finished run. Recovery: move ``out`` aside and run again."""
    out = Path(out)
    csv_path = out.parent / csv_name
    for p in (out, csv_path):
        if p.exists():
            raise FileExistsError(f"{p} exists; move superseded outputs aside, never overwrite")
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = out.parent / f".{out.name}.partial"
    stage_csv = out.parent / f".{csv_name}.partial"
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "cells").mkdir(parents=True)
    for cid, rec in sorted(result["records"].items()):
        _write_text(stage / "cells" / f"{cid}.json", canonical_json(rec))
    _write_text(stage / "degeneracy_report.json", canonical_json(result["degeneracy"]))
    _write_text(stage / "smoke_pair.json", canonical_json(result["smoke_pair"]))
    _write_text(stage_csv, predictions_csv(result["records"]))
    listing = {p.relative_to(stage).as_posix(): sha256_file(p)
               for p in stage.rglob("*") if p.is_file()}  # fmt: skip
    listing[f"../{csv_name}"] = sha256_file(stage_csv)
    _write_text(stage / OUTPUTS_FILE, "".join(f"{listing[k]}  {k}\n" for k in sorted(listing)))
    os.replace(stage, out)
    os.replace(stage_csv, csv_path)


def run(cfg: Config, data_root: Path, out: Path, log=None) -> dict[str, Any]:
    """Compute every output single-threaded, then write them. Returns ``compute``'s result."""
    out, csv_path = Path(out), Path(out).parent / cfg.predictions_csv
    for p in (out, csv_path):  # fail before an hour of CPU, not after
        if p.exists():
            raise FileExistsError(f"{p} exists; move superseded outputs aside, never overwrite")
    with threadpool_limits(limits=1):
        assert_single_threaded()
        result = compute(cfg, data_root, log=log)
        assert_single_threaded()  # libraries loaded lazily during the run are pinned too
    write_outputs(out, cfg.predictions_csv, result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -I -m jepa_mu.mu.predict", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--data-root", type=Path, default=None, help="default: <repo>/data")
    ap.add_argument("--out", type=Path, required=True, help="e.g. prereg/mu-v1")
    ap.add_argument("--fixture", type=Path, default=None,
                    help="a fixture data root holding pool.yaml (replaces --data-root)")  # fmt: skip
    args = ap.parse_args(argv)
    if args.fixture is not None and args.data_root is not None:
        ap.error("--fixture DIR is the data root; do not also pass --data-root")
    # Before threadpool_limits: inside it every pool reads 1 thread, so only this call can see
    # that the import-time pin above failed (numpy loaded first, by a wrapper or a sitecustomize).
    assert_single_threaded()
    data_root = args.fixture if args.fixture is not None else (args.data_root or DATA_ROOT)
    cfg = load_config(args.fixture)
    result = run(cfg, data_root, args.out)
    sp = result["smoke_pair"]
    print(f"wrote {len(result['records'])} cells to {args.out} and "
          f"{args.out.parent / cfg.predictions_csv}")  # fmt: skip
    print(f"theta_star: {result['theta_star']}")
    print(f"trigger_fires: {result['degeneracy']['trigger_fires']}")
    print(f"smoke pair: {sp['pair']} escalation: {sp['escalation']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
