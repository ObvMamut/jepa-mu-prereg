"""Tests for the μ pipeline entrypoints ``jepa_mu.mu.predict`` and ``jepa_mu.mu.verify`` (Task 13).

Spec: 07 §7 / §7.1 (outputs, CSV, write order, H2), D3, D9, D13, D15; 03 §0, §1b, §5; 06 §6.1 and
§7.1 (determinism, golden). Everything runs on the synthetic fixture ``tests/fixtures/mu_fixture``
(``make_mu_fixture.py``); nothing reads ``data/``.

Fresh processes. ``tests/mu/conftest.py`` pins BLAS to one thread for in-process tests, which would
hide a failure of predict's own pinning, so the thread and determinism tests run in fresh
``python -I`` subprocesses with a scrubbed environment. The subprocesses put the ``src`` directory
of the ``jepa_mu`` this test imported first on ``sys.path``, so they always run the same source
tree as the test (a worktree or a scratch copy included).

Golden (06 §7.1; regenerate only for an intentional, reviewed change before gate 1)::

    uv run --frozen python -I -m jepa_mu.mu.predict --fixture tests/fixtures/mu_fixture --out D/mu-v1
    cp D/predictions-v1.csv tests/golden/mu_fixture_predictions.csv
    sha256sum D/mu-v1/OUTPUTS.sha256      # -> GOLDEN_OUTPUTS_SHA256 below

The CSV golden is the readable one (a diff shows which cell moved); the second pin, the sha256 of
``OUTPUTS.sha256``, covers every byte of every output, including the cell-only fields the CSV does
not carry (``frac_unstable_replicate``, ``t_modes_per_draw``, the reports).
"""

import ast
import copy
import dataclasses
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml

import jepa_mu
from jepa_mu.data import registry, splits  # test-only: the frozen code may not import them
from jepa_mu.data.masks import MASK_SPECS, keep_moments, mu_draws
from jepa_mu.data.tokenizers import coord_token_index, flatten, spec_for, tokenize
from jepa_mu.mu import aggregate, predict, reader, verify
from jepa_mu.utils.hashing import canonical_json, write_sha256_manifest

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(jepa_mu.__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "mu_fixture"
GOLDEN = ROOT / "tests" / "golden" / "mu_fixture_predictions.csv"
PIPELINE = ROOT / "configs" / "mu" / "pipeline.yaml"
# a2216a5 (fxaua/b/c added as primaries) changed pred_side_only on 16 of the 30 older rows and
# nothing else: r̄ in side_ablations is grid-wide over the primary cells, so it moved with them.
GOLDEN_OUTPUTS_SHA256 = "87d49e65e4cb663f03b6db0d1a88f839bdf3bc7fe63903a7621d16a11957f415"

# 07 §7, copied literally: the 30 columns, then the controller's 31st (Task 12 review ruling).
SPEC_COLUMNS = [
    "cell_id",
    "dataset",
    "backbone",
    "domain",
    "role",
    "unstable_count",
    "unstable_count_sd",
    "unstable_count_min",
    "unstable_count_max",
    "unstable_count_eps_lo",
    "unstable_count_eps_hi",
    "mu_max",
    "frac_unstable",
    "data_side_only",
    "pred_side_only",
    "pred_factor_scalar",
    "c1_log_size",
    "c2_spectral_slope",
    "c3_mst_id",
    "n_modes",
    "n_excluded",
    "decoupling_residual",
    "mu_subsample_sha256",
    "mask_moments_sha256",
    "frac_unstable_eq",
    "unstable_count_eq",
    "mu_max_eq",
    "pred_init_gain",
    "theta_star_domain",
    "h2_predicted_positive",
    "c3_mst_slope",  # controller ruling, Task 12 review
]
# 07 D15's table, group by group, plus the identity fields and the controller's C3 fields.
D15_FIELDS = {
    "r_modes", "t_modes_per_draw", "p_tgt", "pred_init_gain",
    "unstable_count", "unstable_count_sd", "unstable_count_min", "unstable_count_max",
    "counts_per_draw", "unstable_count_eps_lo", "unstable_count_eps_hi",
    "frac_unstable", "frac_unstable_sd", "mu_max", "mu_max_min", "mu_max_max",
    "r_tight_tilde", "r_tight_tilde_min", "r_tight_tilde_max", "frac_unstable_rayleigh",
    "unstable_count_eq", "frac_unstable_eq", "mu_max_eq",
    "lam_centred", "theta_star_domain", "h2_predicted_positive",
    "n_valid_data", "n_excluded_data", "n_excluded_pred", "n_negative_c", "decoupling_residual",
    "data_side_only", "pred_side_only", "pred_factor_scalar", "t_bar", "r_bar",
    "spectral_radius_over_smax", "overlap_median",
    "cell_id", "dataset", "backbone", "domain", "role",
    "c1_log_size", "c2_spectral_slope", "c3_mst_id", "c3_mst_slope", "c3_n_distinct",
    "mu_subsample_sha256", "mask_moments_sha256", "n_modes", "n_excluded",
}  # fmt: skip
ANCHOR_ONLY = {"upstream_sorted_count", "upstream_sorted_total", "upstream_sorted_frac"}
MASK_GRID_ONLY = {"frac_unstable_replicate"}

# --------------------------------------------------------------------------- helpers


def _scrubbed_env(**extra: str) -> dict[str, str]:
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LANG": "C.UTF-8"}
    if "HOME" in os.environ:
        env["HOME"] = os.environ["HOME"]
    env.update(extra)
    return env


HOSTILE_THREADS = {"OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8", "MKL_NUM_THREADS": "8"}


def _isolated(code: str, env: dict[str, str] | None = None, cwd: Path = ROOT):
    """``python -I -c`` with a scrubbed environment and this test's ``src`` first on sys.path."""
    boot = f"import sys\nsys.path.insert(0, {str(SRC)!r})\n" + code
    return subprocess.run(
        [sys.executable, "-I", "-c", boot],
        env=env if env is not None else _scrubbed_env(),
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )


def _cli(module: str, args: list[str], env=None, prelude: str = ""):
    """``module.main(args)`` in a fresh process: the module is imported first (so predict's thread
    pin runs before numpy loads), then ``prelude``, then ``main``."""
    code = f"import {module} as M\n{prelude}\nsys.exit(M.main({args!r}))\n"
    return _isolated(code, env=env)


def _run_fixture(out: Path, data_root: Path = FIXTURE) -> dict:
    cfg = predict.load_config(data_root)
    return predict.run(cfg, data_root, out, log=lambda msg: None)


def _csv_rows(path: Path) -> list[list[str]]:
    return [line.split(",") for line in path.read_text(encoding="utf-8").splitlines()]


def _fmt(v) -> str:
    """An independent formatter for 07 §7's CSV pins (not predict's own)."""
    if v is None:
        return ""
    if v is True or v is False:
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return f"{v:.12g}"
    return v


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """One in-process fixture run, instrumented to record the order of the D15 write steps."""
    out = tmp_path_factory.mktemp("fixture-run") / "mu-v1"
    events: list[str] = []

    def spy(name, fn):
        def wrapped(*a, **k):
            events.append(name)
            return fn(*a, **k)

        return wrapped

    with pytest.MonkeyPatch.context() as mp:
        for name in ("cell_summary", "h2_theta_star", "h2_row_fields", "_write_text"):
            mp.setattr(predict, name, spy(name, getattr(predict, name)))
        result = _run_fixture(out)
    return {
        "out": out,
        "csv": out.parent / "predictions-v1.csv",
        "result": result,
        "events": events,
    }


def _cells(run) -> dict[str, dict]:
    return {
        p.stem: json.loads(p.read_text()) for p in sorted((run["out"] / "cells").glob("*.json"))
    }


# --------------------------------------------------------------------------- the frozen config


def test_pipeline_yaml_traces_to_spec():
    p = yaml.safe_load(PIPELINE.read_text(encoding="utf-8"))["pipeline"]
    assert p["seeds"] == {"mask": 12345, "mask_replicate": 12346, "init": 0, "subsample": 0}
    assert (p["n_mask_draws"], p["n_init_draws"]) == (1024, 64)  # 07 D3, D6
    assert (p["mu_subsample_cap"], p["medprobe_size"]) == (20000, 2048)  # 03 §5.1, §5.3
    assert p["thresholds"] == {"unstable": 1.0, "eps": 1e-6, "exclude_rel": 1e-12,
                               "saturation": 0.99}  # fmt: skip
    assert p["backbones"] == ["b1", "b2", "b3"]
    cfg = predict.load_config()
    assert (cfg.seed_mask, cfg.seed_mask_replicate, cfg.seed_init) == (12345, 12346, 0)
    assert [r.slug for r in cfg.pool] == list(MASK_SPECS)  # 03 §1b.2 order
    assert Counter(r.role for r in cfg.pool) == {"primary": 8, "anchor": 1, "alternate": 11,
                                                 "smoke": 17}  # fmt: skip
    assert sum(len(r.backbones) for r in cfg.pool) == 77
    primaries = {d: [r.slug for r in cfg.pool if r.role == "primary" and r.domain == d]
                 for d in ("ts", "audio", "tab")}  # fmt: skip
    assert primaries == {"ts": ["forda", "elecdev", "pendigits"], "audio": ["sc35", "audiomnist"],
                         "tab": ["adult", "helena", "jannis"]}  # fmt: skip
    gain = [r for r in cfg.pool if r.grid == "gain"]
    assert [r.gain for r in gain] == [1, 2.5, 5, 10, 25, 40, 50, 100, 250, 500]  # 07 D13
    assert [r.nominal_std for r in gain] == [0.02, 0.05, 0.1, 0.2, 0.5, 0.8, 1, 2, 5, 10]
    assert [r.key for r in gain] == [f"smoke_{r.slug[8:]}" for r in gain]
    mask = [r for r in cfg.pool if r.grid == "mask"]
    assert [r.context_ratio for r in mask] == [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85]  # 03 §1b.5
    assert {(r.data, r.backbones, r.domain) for r in gain + mask} == {("cifar100", ("b1",),
                                                                       "anchor")}  # fmt: skip
    assert cfg.anchor == "cifar100"
    assert cfg.equal_rows == (("sc11", "sc35"), ("cifar100ctx85", "cifar100"),
                              ("cifar100pis0002", "cifar100"))  # fmt: skip


def _edited_pipeline(tmp_path: Path, edit) -> Path:
    doc = yaml.safe_load(PIPELINE.read_text(encoding="utf-8"))
    edit(doc["pipeline"])
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "edit",
    [
        lambda p: p["thresholds"].update(saturation=0.98),  # != aggregate.SATURATION_THRESHOLD
        lambda p: p["thresholds"].update(unstable=1.0 + 1e-9),  # != aggregate.THRESH
        lambda p: p["thresholds"].update(exclude_rel=1e-10),  # != spectrum.EXCLUDE_REL
        lambda p: p["expected"].update(grid_cells=23),  # != aggregate.N_GRID_CELLS
        lambda p: p["pool"][0].update(tokenizer="crop"),  # a real row may not borrow a spec
        lambda p: p["pool"].pop(),  # 36 rows
        lambda p: p["pool"][20].update(data="cifar100ctx20"),  # smoke rows read the anchor's data
        lambda p: p["pool"][29].update(gain=1.0),  # two equal gains
        lambda p: p.update(stray=1),  # unknown key
    ],
)
def test_config_is_checked(tmp_path, edit):
    with pytest.raises(predict.PipelineError):
        predict.load_config(pipeline_yaml=_edited_pipeline(tmp_path, edit))


def test_pipeline_caps_match_registry():
    """The two subset sizes are pinned twice: pipeline.yaml (frozen, read by predict) and the
    registry that draws the index files (not frozen, not imported by predict). They must agree."""
    cfg = predict.load_config()
    assert (cfg.mu_subsample_cap, cfg.medprobe_size) == (
        registry.MU_SUBSAMPLE_K,
        registry.MEDPROBE_K,
    )


def test_pipeline_yaml_rejects_a_duplicate_key(tmp_path):
    """strict_yaml_load: a repeated key is an error, never "the last value wins"."""
    text = PIPELINE.read_text(encoding="utf-8")
    line = "  n_mask_draws: 1024"
    assert text.count(line) == 1
    path = tmp_path / "pipeline.yaml"
    path.write_text(text.replace(line, line + "\n  n_mask_draws: 512"), encoding="utf-8")
    with pytest.raises(yaml.YAMLError, match="duplicate key 'n_mask_draws'"):
        predict.load_config(pipeline_yaml=path)


def test_fixture_cli_rejects_two_data_roots(tmp_path):
    with pytest.raises(SystemExit):
        predict.main(["--fixture", str(FIXTURE), "--data-root", "data", "--out", str(tmp_path)])


# --------------------------------------------------------------------------- outputs


def test_fixture_golden(run):
    assert run["csv"].read_bytes() == GOLDEN.read_bytes()
    listing = (run["out"] / "OUTPUTS.sha256").read_bytes()
    assert hashlib.sha256(listing).hexdigest() == GOLDEN_OUTPUTS_SHA256


def test_csv_header_rows_and_serialization(run):
    rows = _csv_rows(run["csv"])
    assert rows[0] == SPEC_COLUMNS and len(SPEC_COLUMNS) == 31
    body = rows[1:]
    cfg = predict.load_config(FIXTURE)
    assert len(body) == sum(len(r.backbones) for r in cfg.pool) == 41
    assert [r[0] for r in body] == sorted(r[0] for r in body)
    assert all(len(r) == 31 for r in body)
    col = {name: i for i, name in enumerate(SPEC_COLUMNS)}
    for r in body:
        assert r[0] == f"{r[1]}__{r[2]}"
        h2 = r[col["h2_predicted_positive"]]
        if r[col["domain"]] == "anchor":
            assert r[col["theta_star_domain"]] == "" and h2 == ""  # JSON null -> empty field
        else:
            assert h2 in ("true", "false")


def test_outputs_tree_and_listing(run):
    out = run["out"]
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    cells = sorted(f"cells/{cid}.json" for cid in run["result"]["records"])
    assert files == sorted([*cells, "degeneracy_report.json", "smoke_pair.json", "OUTPUTS.sha256"])
    lines = (out / "OUTPUTS.sha256").read_text().splitlines()
    names = [line[66:] for line in lines]
    assert names == sorted(names)
    assert set(names) == set(files) - {"OUTPUTS.sha256"} | {"../predictions-v1.csv"}
    for line in lines:  # what `sha256sum -c OUTPUTS.sha256` checks, from the output dir
        digest, name = line[:64], line[66:]
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    for p in out.rglob("*.json"):  # canonical JSON, byte for byte
        assert p.read_text() == canonical_json(json.loads(p.read_text()))
    assert not list(out.parent.glob(".*partial"))


def test_write_order(run):
    """07 §7.1 / D15: every summary, then θ*, then the H2 fields, and only then any file."""
    ev = run["events"]
    first_write = ev.index("_write_text")
    assert ev.count("h2_theta_star") == 1
    theta = ev.index("h2_theta_star")
    assert max(i for i, e in enumerate(ev) if e == "cell_summary") < theta
    h2 = [i for i, e in enumerate(ev) if e == "h2_row_fields"]
    assert len(h2) == len(run["result"]["records"]) and theta < min(h2) and max(h2) < first_write


def test_csv_is_a_projection_of_the_cell_files(run):
    cells = _cells(run)
    rows = _csv_rows(run["csv"])[1:]
    assert len(rows) == len(cells)
    for r in rows:
        assert r == [_fmt(cells[r[0]][c]) for c in SPEC_COLUMNS]


def test_cell_json_fields(run):
    cfg = predict.load_config(FIXTURE)
    row_of = {f"{r.slug}__{b}": r for r in cfg.pool for b in r.backbones}
    for cid, c in _cells(run).items():
        row = row_of[cid]
        want = set(D15_FIELDS)
        want |= ANCHOR_ONLY if row.role == "anchor" else set()
        want |= MASK_GRID_ONLY if row.grid == "mask" else set()
        assert set(c) == want, cid
        assert c["pred_init_gain"] == row.gain
        d_fam = len(c["t_modes_per_draw"][0])
        for t, k in zip(c["t_modes_per_draw"], c["n_excluded_pred"], strict=True):
            assert len(t) == d_fam and t.count(None) == k  # JSON null exactly at excluded t
            assert all(v is None for v in t[d_fam - k :])  # descending s: excluded are the tail
        assert len(c["r_modes"]) == c["n_valid_data"]
        assert c["n_valid_data"] + c["n_excluded_data"] == len(c["lam_centred"])
        n_pairs = [c["n_valid_data"] * (d_fam - k) for k in c["n_excluded_pred"]]
        assert c["n_modes"] == pytest.approx(np.mean(n_pairs), rel=1e-11)
        assert c["n_modes"] + c["n_excluded"] == pytest.approx(len(c["lam_centred"]) * d_fam)
        # D15 recomputability: μ = r ⊗ t from the stored factors reproduces the filed counts.
        r = np.array(c["r_modes"])
        for t, count in zip(c["t_modes_per_draw"], c["counts_per_draw"], strict=True):
            tv = np.array([v for v in t if v is not None])
            assert abs(int((r[:, None] * tv[None, :] > 1.0).sum()) - count) <= 1
    by = _cells(run)
    assert by["fxtab__b1"]["n_excluded_data"] > 0  # R6's empty pooled slots (D7)


def test_boundary_pair_reaches_the_eps_audits(run):
    """07 D1's boundary audit end to end. make_mu_fixture calibrates fxpisbnd's gain so one pair
    of one draw sits at r·t = 1 + 0.3 eps: inside (1, 1 + eps], so ``unstable_count`` and
    ``_eps_lo`` count it and ``_eps_hi`` does not. Recounted from the stored factors."""
    cells = _cells(run)
    split = {cid for cid, c in cells.items()
             if c["unstable_count_eps_lo"] != c["unstable_count_eps_hi"]}  # fmt: skip
    assert "fxpisbnd__b1" in split
    c = cells["fxpisbnd__b1"]
    n_draws = len(c["counts_per_draw"])
    assert c["unstable_count"] == c["unstable_count_eps_lo"]
    assert c["unstable_count_eps_lo"] - c["unstable_count_eps_hi"] == 1 / n_draws
    r = np.array(c["r_modes"])
    products = [r[:, None] * np.array([v for v in t if v is not None])[None, :]
                for t in c["t_modes_per_draw"]]  # fmt: skip
    for thresh, field in ((aggregate.THRESH_LO, "unstable_count_eps_lo"),
                          (aggregate.THRESH_HI, "unstable_count_eps_hi")):  # fmt: skip
        assert np.mean([int((m > thresh).sum()) for m in products]) == c[field]
    near = [float(m.flat[np.argmin(np.abs(m - 1.0))]) for m in products]
    assert sum(abs(v - 1.0) < aggregate.EPS for v in near) == 1  # one pair, in one draw
    assert min(near, key=lambda v: abs(v - 1.0)) == pytest.approx(
        1.0 + 0.3 * aggregate.EPS, abs=1e-9
    )


def test_negative_c_takes_the_abs_branch(run):
    """07 D2: r_k = |c_k| / a_k. fxaub's two strong sparse factors make two c_k negative; an
    independent numpy recomputation of c from the fixture's train rows agrees with the filed
    ``n_negative_c`` and ``r_modes``, so the |c| branch is reached and taken."""
    cfg = predict.load_config(FIXTURE)
    row = next(r for r in cfg.pool if r.slug == "fxaub")
    manifest = reader.read_manifest(row.data, FIXTURE)
    x_all = reader.load_train(row.data, FIXTURE, manifest)["x"]
    idx, _ = reader.load_index(row.data, "mu_subsample", FIXTURE, manifest, x_all.shape[0])
    spec = spec_for(row.tokenizer, manifest)
    x = flatten(tokenize(spec, x_all[idx]))
    draws = mu_draws(MASK_SPECS[row.mask], np.random.default_rng(cfg.seed_mask), cfg.n_mask_draws)
    rho, p_outer = keep_moments(draws.context)
    tok = coord_token_index(spec)
    sigma = x.T @ x / x.shape[0]
    s11 = sigma * np.asarray(p_outer)[np.ix_(tok, tok)]
    sx1 = sigma * np.asarray(rho)[tok][None, :]
    a, v = np.linalg.eigh((s11 + s11.T) / 2)
    a, v = a[::-1], v[:, ::-1]
    c = np.einsum("ik,ij,jk->k", v, sx1, v)
    assert int((c < 0).sum()) == 2
    for b in row.backbones:
        cell = _cells(run)[f"fxaub__{b}"]
        assert cell["n_negative_c"] == 2 and cell["n_valid_data"] == a.size
        np.testing.assert_allclose(cell["r_modes"], np.abs(c) / a, rtol=1e-7)
        assert min(cell["r_modes"]) > 0
    assert {cid for cid, c in _cells(run).items() if c["n_negative_c"]} == {
        f"fxaub__{b}" for b in row.backbones
    }


def test_multiblock_row_reaches_the_output(run):
    """D13's multiblock masks on a primary row (fxaua: 64 tab tokens, the cifar100 mask): each
    draw is sample 0 of its own 256-sample collated batch (``mu_draws``), the target union's size
    varies from draw to draw, and the cell's p_tgt and mask-moment hash are those draws' (D3, D5),
    so p_tgt is not k/64 for any fixed k."""
    cfg = predict.load_config(FIXTURE)
    row = next(r for r in cfg.pool if r.slug == "fxaua")
    assert MASK_SPECS[row.mask].kind == "multiblock" and MASK_SPECS[row.mask].n_tokens == 64
    draws = mu_draws(MASK_SPECS[row.mask], np.random.default_rng(cfg.seed_mask), cfg.n_mask_draws)
    sizes = np.asarray(draws.target).sum(axis=1)
    assert len(np.unique(sizes)) > 1  # a variable-size target union
    rho, p_outer = keep_moments(draws.context)
    rho = np.ascontiguousarray(rho, dtype=np.float64)
    p_outer = np.ascontiguousarray(p_outer, dtype=np.float64)
    sha = hashlib.sha256(rho.tobytes() + p_outer.tobytes()).hexdigest()
    recs = run["result"]["records"]
    for b in row.backbones:
        rec = recs[f"fxaua__{b}"]
        assert rec["p_tgt"] == float(np.asarray(draws.target).mean())
        assert rec["mask_moments_sha256"] == sha
    p_tgt = recs["fxaua__b1"]["p_tgt"]
    assert p_tgt * 64 != round(p_tgt * 64)
    assert {MASK_SPECS[r.mask].kind for r in cfg.pool} == {
        "ts_span", "tab_subset", "spec_block", "multiblock"
    }  # fmt: skip


def test_audio_row_runs_end_to_end(run):
    """An audio primary on audio's real path: float16 x (03 §7) read through the reader,
    tokenized by the ``spec`` tokenizer and masked by ``spec_block`` (pre-run review, Minor 7)."""
    cfg = predict.load_config(FIXTURE)
    row = next(r for r in cfg.pool if r.slug == "fxauc")
    manifest = reader.read_manifest(row.data, FIXTURE)
    x = reader.load_train(row.data, FIXTURE, manifest)["x"]
    assert row.domain == "audio" and row.role == "primary" and x.dtype == np.float16
    assert spec_for(row.tokenizer, manifest).kind == "spec"
    assert MASK_SPECS[row.mask].kind == "spec_block"
    recs = run["result"]["records"]
    for b in row.backbones:
        rec = recs[f"fxauc__{b}"]
        assert rec["n_valid_data"] + rec["n_excluded_data"] == x[0].size  # N = 32 x 32
        assert rec["h2_predicted_positive"] is (
            rec["frac_unstable"] >= run["result"]["theta_star"]["audio"]
        )


def test_h2_fields(run):
    res = run["result"]
    recs = res["records"]
    prim = {d: [c for c, v in recs.items() if v["role"] == "primary" and v["domain"] == d]
            for d in ("ts", "audio", "tab")}  # fmt: skip
    assert {d: len(cs) for d, cs in prim.items()} == {"ts": 6, "audio": 9, "tab": 3}
    assert set(res["theta_star"]) == {"ts", "audio", "tab"}
    for d, cs in prim.items():
        assert res["theta_star"][d] == float(np.median([recs[c]["frac_unstable"] for c in cs]))
    for v in recs.values():
        if v["domain"] == "anchor":
            assert v["theta_star_domain"] is None and v["h2_predicted_positive"] is None
        else:
            theta = res["theta_star"][v["domain"]]
            assert v["theta_star_domain"] == theta
            assert v["h2_predicted_positive"] is (v["frac_unstable"] >= theta)
    # The fixture is ts 6 / audio 9 / tab 3 (the real pool: ts 9 / audio 6 / tab 9). An odd median
    # IS a cell's value; `>=` (not `>`) predicts that cell positive (07 D13). The even ts median
    # (n = 6) is a midpoint.
    for d in ("tab", "audio"):
        tied = [c for c in prim[d] if recs[c]["frac_unstable"] == res["theta_star"][d]]
        assert len(tied) == 1 and recs[tied[0]]["h2_predicted_positive"] is True, d
        below = [c for c in prim[d] if recs[c]["frac_unstable"] < res["theta_star"][d]]
        assert len(below) == len(prim[d]) // 2, d


def test_degeneracy_report(run):
    rep = json.loads((run["out"] / "degeneracy_report.json").read_text())
    recs = run["result"]["records"]
    grid = sorted(c for c, v in recs.items() if v["role"] == "primary")
    assert rep["n_cells"] == len(grid) == 18  # n_expected follows the fixture's grid
    assert [row["cell_id"] for row in rep["cells"]] == grid
    expected = aggregate.degeneracy_report(recs, grid, n_expected=len(grid))
    assert canonical_json(rep) == canonical_json(expected)
    assert rep["trigger_fires"] is False


def test_smoke_pair(run):
    sp = json.loads((run["out"] / "smoke_pair.json").read_text())
    assert set(sp) == {"grid", "r_max", "pair", "escalation", "mask_grid_readout"}
    grid = sp["grid"]
    assert [g["gain"] for g in grid] == sorted(g["gain"] for g in grid) and len(grid) == 12
    for g in grid:
        assert g["class"] == ("zero" if g["unstable_count_max"] == 0 else
                              "positive" if g["unstable_count_min"] >= 1 else "mixed")  # fmt: skip
    zero = [g for g in grid if g["class"] == "zero"]
    pos = [g for g in grid if g["class"] == "positive"]
    assert sp["escalation"] is None
    assert sp["pair"] == {"mulo": zero[0]["slug"], "muhi": pos[-1]["slug"],
                          "mulo_gain": zero[0]["gain"], "muhi_gain": pos[-1]["gain"]}  # fmt: skip
    # The calibrated fxpismix (make_mu_fixture) is the one mixed setting, and it lies strictly
    # between -muhi and -mulo, so D13's order check 3 passes on a real mixed class.
    slugs = [g["slug"] for g in grid]
    mixed = [g for g in grid if g["class"] == "mixed"]
    assert [g["slug"] for g in mixed] == ["fxpismix"]
    assert slugs.index(sp["pair"]["muhi"]) + 1 == slugs.index("fxpismix")
    assert slugs.index("fxpismix") + 1 == slugs.index(sp["pair"]["mulo"])
    assert mixed[0]["unstable_count_min"] == 0 < mixed[0]["unstable_count_max"]
    anchor = json.loads((run["out"] / "cells" / "fxanchor__b1.json").read_text())
    assert sp["r_max"] == max(anchor["r_modes"])
    ro = sp["mask_grid_readout"]
    assert set(ro) == {"lo", "hi", "mean_diff", "se_diff", "frac_rep_lo", "frac_rep_hi",
                       "separated"}  # fmt: skip
    cells = _cells(run)
    assert ro["frac_rep_lo"] == cells[f"{ro['lo']}__b1"]["frac_unstable_replicate"]
    assert ro["frac_rep_hi"] == cells[f"{ro['hi']}__b1"]["frac_unstable_replicate"]


def test_smoke_pair_escalates_on_the_fixtures_summaries(run):
    """D13's escalation path on real summaries. One pool has one gain grid, so a passing pair
    (above) and an escalation cannot both come from one run; ``smoke_pair`` is run on the
    fixture's own records with the gain grid cut down instead."""
    cfg = predict.load_config(FIXTURE)
    recs = run["result"]["records"]
    r_max = max(recs["fxanchor__b1"]["r_modes"])

    def escalation(keep):
        pool = tuple(r for r in cfg.pool if r.grid != "gain" or keep(r.gain))
        sp = predict.smoke_pair(dataclasses.replace(cfg, pool=pool), recs, r_max)
        assert sp["pair"] is None
        return sp["escalation"], [g["class"] for g in sp["grid"]]

    reason, classes = escalation(lambda g: g < 10.0)  # every zero setting dropped
    assert reason == "no_zero_setting" and "mixed" in classes and "zero" not in classes
    reason, classes = escalation(lambda g: g != 1.0)  # g = 1 dropped: check 1 cannot pass
    assert reason == "order_check_failed:1" and classes[0] == "positive"


def test_equal_rows_hold_and_are_enforced(run):
    cfg = predict.load_config(FIXTURE)
    recs = run["result"]["records"]
    predict.check_equal_rows(cfg, recs)  # 03 §1b.2 equalities hold on the fixture
    a, ref = recs["fxpis0002__b1"], recs["fxanchor__b1"]
    assert a["mu_subsample_sha256"] == ref["mu_subsample_sha256"]
    assert a["mask_moments_sha256"] == ref["mask_moments_sha256"]
    bad = copy.deepcopy(dict(recs))
    bad["fxctx85__b1"]["r_modes"] = [*bad["fxctx85__b1"]["r_modes"][:-1], 0.5]
    with pytest.raises(predict.PipelineError, match="fxctx85__b1"):
        predict.check_equal_rows(cfg, bad)


# --------------------------------------------------------------------------- D13 rules (units)


def _settings(classes, mu=None, gains=(1.0, 2.5, 5.0, 10.0, 25.0)):
    mu = mu or [10.0 / g for g in gains]
    return [{"slug": f"s{i}", "gain": g, "class": c, "mu_max": m, "r_modes": [2.0, 1.5],
             "p_tgt": 0.43} for i, (g, c, m) in enumerate(zip(gains, classes, mu, strict=True))]  # fmt: skip


P, Z, M = "positive", "zero", "mixed"


@pytest.mark.parametrize(
    ("classes", "edit", "pair", "reason"),
    [
        ([P, P, P, Z, Z], None, ("s3", "s2"), None),
        ([P, P, M, Z, Z], None, ("s3", "s1"), None),  # one mixed setting between: allowed
        ([P, P, P, P, P], None, None, "no_zero_setting"),
        ([M, P, P, Z, Z], None, None, "order_check_failed:1"),  # g = 1 is not positive
        ([Z, Z, Z, Z, Z], None, None, "order_check_failed:1"),
        ([P, P, Z, P, Z], None, None, "order_check_failed:2"),  # positive above -mulo
        ([P, Z, P, Z, Z], None, None, "order_check_failed:2"),  # zero below -muhi
        ([P, P, Z, M, Z], None, None, "order_check_failed:2"),  # only: mixed above -mulo
        ([P, M, P, Z, Z], None, None, "order_check_failed:2"),  # only: mixed below -muhi
        ([P, M, M, Z, Z], None, None, "order_check_failed:3"),  # two settings between
        ([P, P, P, Z, Z], ("mu_max", 3, 1.0), None, "order_check_failed:4"),  # not decreasing
        ([P, P, P, Z, Z], ("r_modes", 4, [2.0, 1.25]), None, "order_check_failed:5"),
        ([P, P, P, Z, Z], ("p_tgt", 1, 0.44), None, "order_check_failed:5"),
        ([P, P, P, P, P], ("p_tgt", 1, 0.44), None, "order_check_failed:5"),  # wins over no_zero
        # 07 D13 F13 (f837ea6) pins it: checks 2 and 3 run only with both a zero and a positive
        # setting, so a mixed setting below -muhi, or three mixed, give no_zero_setting.
        ([P, M, P, P, M], None, None, "no_zero_setting"),
        ([P, P, M, M, M], None, None, "no_zero_setting"),
    ],
)
def test_select_pair(classes, edit, pair, reason):
    s = _settings(classes)
    if edit:
        key, i, v = edit
        if key == "mu_max":
            s[i]["mu_max"] = s[i - 1]["mu_max"]  # equal neighbours: not strictly decreasing
        else:
            s[i][key] = v
    got, why = predict.select_pair(s)
    assert why == reason
    if pair is None:
        assert got is None
    else:
        by = {x["slug"]: x["gain"] for x in s}
        assert got == {"mulo": pair[0], "muhi": pair[1], "mulo_gain": by[pair[0]],
                       "muhi_gain": by[pair[1]]}  # fmt: skip


def test_select_pair_needs_increasing_gains():
    s = _settings([P, P, P, Z, Z])
    s[1], s[2] = s[2], s[1]
    with pytest.raises(predict.PipelineError):
        predict.select_pair(s)


def test_classify():
    assert predict.classify({"unstable_count_min": 0, "unstable_count_max": 0}) == "zero"
    assert predict.classify({"unstable_count_min": 1, "unstable_count_max": 9}) == "positive"
    assert predict.classify({"unstable_count_min": 0, "unstable_count_max": 1}) == "mixed"


def test_mask_grid_readout():
    base = [0.50, 0.52, 0.49, 0.51]
    s = [
        {"slug": "a", "context_ratio": 0.2, "frac_unstable": 0.5, "fracs": base, "frac_rep": 0.4},
        {"slug": "b", "context_ratio": 0.3, "frac_unstable": 0.5, "fracs": base, "frac_rep": 0.6},
        {"slug": "c", "context_ratio": 0.4, "frac_unstable": 0.5, "fracs": base, "frac_rep": 0.5},
    ]
    ro = predict.mask_grid_readout(s)  # an exact tie: lo -> smaller ratio, hi -> larger ratio
    assert (ro["lo"], ro["hi"], ro["mean_diff"], ro["separated"]) == ("a", "c", 0.0, False)
    # Paired: hi = lo + 0.01 in every draw, so the paired SE is 0 while the unpaired one is not.
    hi = [v + 0.01 for v in base]
    s = [
        {"slug": "a", "context_ratio": 0.2, "frac_unstable": 0.505, "fracs": base, "frac_rep": 0.4},
        {"slug": "b", "context_ratio": 0.3, "frac_unstable": 0.515, "fracs": hi, "frac_rep": 0.6},
    ]
    ro = predict.mask_grid_readout(s)
    assert (ro["lo"], ro["hi"]) == ("a", "b")
    assert ro["mean_diff"] == pytest.approx(0.01) and ro["se_diff"] < 1e-15
    assert ro["separated"] is True
    s[1]["frac_rep"] = 0.3  # the replicate reverses the order: not separated
    assert predict.mask_grid_readout(s)["separated"] is False
    d = np.array([0.01, 0.03, -0.01, 0.01])
    s[1]["fracs"], s[1]["frac_rep"] = list(np.array(base) + d), 0.6
    ro = predict.mask_grid_readout(s)
    assert ro["se_diff"] == pytest.approx(np.std(d, ddof=1) / 2.0)  # ddof 1, sqrt(n_draws)


# --------------------------------------------------------------------------- train only, inputs


def _copy_fixture(tmp_path: Path) -> Path:
    dst = tmp_path / "mu_fixture"
    shutil.copytree(FIXTURE, dst)
    return dst


@pytest.fixture(scope="module")
def poisoned_run(tmp_path_factory):
    """One fresh ``python -I`` fixture run of the real CLI, with val and test poisoned (NaN arrays,
    garbage index files) and an audit hook recording every file opened; at exit it also records
    which ``jepa_mu`` modules the run loaded and whether torch was imported."""
    tmp = tmp_path_factory.mktemp("poisoned")
    root = _copy_fixture(tmp)
    for proc in (root / "processed").glob("*/*"):
        for split in ("val", "test"):
            with np.load(proc / f"{split}.npz") as z:
                arrays = {k: z[k] for k in z.files}
            arrays["x"] = np.full_like(arrays["x"], np.nan)
            np.savez(proc / f"{split}.npz", **arrays)
            (proc / "splits" / f"{split}.json").write_text("poisoned", encoding="utf-8")
    out = tmp / "run" / "mu-v1"
    log = tmp / "audit.json"
    prelude = (
        "import os, json as _j, atexit\n_opened = []\n"
        "sys.addaudithook(lambda ev, a: _opened.append(os.fsdecode(a[0])) if ev == 'open' and "
        "isinstance(a[0], (str, bytes, os.PathLike)) else None)\n"
        "def _dump():\n"
        "    mods = sorted(m.__file__ for m in list(sys.modules.values()) "
        f"if (getattr(m, '__file__', None) or '').startswith({str(SRC)!r}))\n"
        "    names = list(sys.modules)\n"
        "    doc = {'opened': _opened, 'modules': mods, 'torch': 'torch' in names,\n"
        "           'sklearn': any(n.split('.')[0] == 'sklearn' for n in names)}\n"
        f"    open({str(log)!r}, 'w').write(_j.dumps(doc))\n"
        "atexit.register(_dump)\n"
    )
    r = _cli("jepa_mu.mu.predict", ["--fixture", str(root), "--out", str(out)], prelude=prelude)
    assert r.returncode == 0, r.stderr
    return {"root": root.resolve(), "out": out, "audit": json.loads(log.read_text())}


def test_reads_train_only(poisoned_run):
    """03 §0: val and test poisoned with NaN (and their index files corrupted) change nothing,
    and the audit hook shows no file opened but the manifests, train.npz and the two subsets."""
    out, root = poisoned_run["out"], poisoned_run["root"]
    assert (out.parent / "predictions-v1.csv").read_bytes() == GOLDEN.read_bytes()
    allowed = {"train.npz", "mu_subsample.json", "medprobe.json"}
    opened = {Path(p).resolve() for p in poisoned_run["audit"]["opened"]}
    under = [p.relative_to(root) for p in opened if p.is_relative_to(root)]
    assert under, "the audit hook saw no fixture read"
    for rel in under:
        assert rel.parts[0] in ("manifests", "pool.yaml", "processed"), rel
        if rel.parts[0] == "processed":
            assert rel.name in allowed and len(rel.parts) == 4, rel
    assert {rel.name for rel in under if rel.parts[0] == "processed"} == allowed


def test_no_torch_and_runtime_imports_are_frozen(poisoned_run):
    """After a whole run: no torch, no sklearn, no registry or splits (fix round 1), and every
    jepa_mu module the run loaded (lazy imports included) is in the frozen set, so the AST walk
    misses nothing the pipeline executes."""
    audit = poisoned_run["audit"]
    assert audit["torch"] is False and audit["sklearn"] is False
    loaded = {Path(m).relative_to(SRC).as_posix() for m in audit["modules"]}
    assert not loaded & {"jepa_mu/data/registry.py", "jepa_mu/data/splits.py"}
    frozen = {str(p) for p in verify.frozen_paths(SRC.parent)}
    assert audit["modules"] and set(audit["modules"]) <= frozen


def _rewrite_index(root: Path, slug: str, name: str, edit) -> None:
    proc = next((root / "processed" / slug).iterdir())
    doc = json.loads((proc / f"{name}.json").read_text())
    edit(doc)
    (proc / f"{name}.json").write_text(canonical_json(doc), encoding="utf-8")
    mpath = root / "manifests" / f"{slug}.json"
    manifest = json.loads(mpath.read_text())
    digest = hashlib.sha256((proc / f"{name}.json").read_bytes()).hexdigest()
    manifest["split_sha256"][name] = digest
    mpath.write_text(canonical_json(manifest), encoding="utf-8")


@pytest.mark.parametrize(
    ("name", "edit", "error", "match"),
    [  # structure: the reader's train-only guarantee; seed and size: the pipeline's pins
        ("mu_subsample", lambda d: d["indices"].__setitem__(-1, 400), "reader", "inside train"),
        ("medprobe", lambda d: d["indices"].__setitem__(0, -1), "reader", "inside train"),
        ("mu_subsample", lambda d: d.update(indices=d["indices"][::-1]), "reader", "sorted"),
        ("medprobe", lambda d: d["indices"].__setitem__(0, 0.5), "reader", "integers"),
        ("mu_subsample", lambda d: d.update(indices=d["indices"][:-1]), "pipeline", "min"),
        ("medprobe", lambda d: d.update(seed=1), "pipeline", "seed"),
    ],
)
def test_index_sets_are_checked(tmp_path, name, edit, error, match):
    root = _copy_fixture(tmp_path)
    _rewrite_index(root, "fxtsa", name, edit)
    exc = reader.IntegrityError if error == "reader" else predict.PipelineError
    with pytest.raises(exc, match=match):
        predict.load_train("fxtsa", root, predict.load_config(root))


def test_index_file_hash_is_checked(tmp_path):
    root = _copy_fixture(tmp_path)
    proc = next((root / "processed" / "fxtsa").iterdir())
    (proc / "mu_subsample.json").write_text((proc / "mu_subsample.json").read_text() + " ")
    with pytest.raises(reader.IntegrityError, match="mu_subsample.json: sha256"):
        predict.load_train("fxtsa", root, predict.load_config(root))


# --------------------------------------------------------------------------- the reader


def _fixture_slugs() -> list[str]:
    return sorted(p.stem for p in (FIXTURE / "manifests").glob("*.json"))


def test_reader_mirrors_registry():
    """reader.py's layout and reads agree with the registry functions they mirror, on every
    fixture dataset: same manifest path, manifest, processed dir, train arrays (bytes, dtype,
    shape) and index files."""
    slugs = _fixture_slugs()
    assert len(slugs) == 9
    for slug in slugs:
        assert reader.manifest_path(slug, FIXTURE) == registry.manifest_path(slug, FIXTURE)
        manifest = reader.read_manifest(slug, FIXTURE)
        assert manifest == registry.read_manifest(slug, FIXTURE)
        pv = manifest["prep_version"]
        pdir = reader.processed_dir(slug, pv, FIXTURE)
        assert pdir == registry.processed_dir(slug, pv, FIXTURE)
        ours = reader.load_train(slug, FIXTURE, manifest)
        theirs = registry.load_arrays(slug, "train", FIXTURE)
        assert sorted(ours) == sorted(theirs)
        for k in ours:
            a, b = ours[k], theirs[k]
            assert (a.dtype, a.shape, a.tobytes()) == (b.dtype, b.shape, b.tobytes()), (slug, k)
        n_train = theirs["x"].shape[0]
        for name in reader.INDEX_FILES:
            idx, seed = reader.load_index(slug, name, FIXTURE, manifest, n_train)
            want = splits.read_index_file(pdir / f"{name}.json")
            assert idx.dtype == want.dtype and np.array_equal(idx, want)
            assert seed == json.loads((pdir / f"{name}.json").read_text())["seed"]


def test_reader_rejects_tampered_train(tmp_path):
    root = _copy_fixture(tmp_path)
    path = next((root / "processed" / "fxtsa").iterdir()) / "train.npz"
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0x01  # one bit, inside the x array's bytes
    path.write_bytes(bytes(data))
    manifest = reader.read_manifest("fxtsa", root)
    with pytest.raises(reader.IntegrityError, match=r"\[fxtsa\] train.npz: sha256"):
        reader.load_train("fxtsa", root, manifest)
    with pytest.raises(reader.IntegrityError, match="train.npz"):  # and so does a predict run
        _run_fixture(tmp_path / "out" / "mu-v1", data_root=root)
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").iterdir())


def test_reader_refuses_pickled_arrays(tmp_path):
    """allow_pickle=False, as the registry: an object array in train.npz is refused even when
    the manifest's hash matches it (loading a pickle executes code)."""
    root = _copy_fixture(tmp_path)
    path = next((root / "processed" / "fxtsb").iterdir()) / "train.npz"
    np.savez(path, x=np.array([{"row": i} for i in range(400)], dtype=object), y=np.zeros(400))
    mpath = root / "manifests" / "fxtsb.json"
    manifest = json.loads(mpath.read_text())
    manifest["processed_sha256"]["train.npz"] = hashlib.sha256(path.read_bytes()).hexdigest()
    mpath.write_text(canonical_json(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="allow_pickle"):
        reader.load_train("fxtsb", root, reader.read_manifest("fxtsb", root))


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda m: m["processed_sha256"].pop("train.npz"), "no processed_sha256.train.npz"),
        (lambda m: m["split_sha256"].pop("medprobe"), "no split_sha256.medprobe"),
        (lambda m: m.update(prep_version=""), "prep_version"),
        (lambda m: m["split_counts"].update(train=399), "399 train rows"),
    ],
)
def test_reader_checks_the_manifest(tmp_path, edit, match):
    root = _copy_fixture(tmp_path)
    mpath = root / "manifests" / "fxtsb.json"
    manifest = json.loads(mpath.read_text())
    edit(manifest)
    mpath.write_text(canonical_json(manifest), encoding="utf-8")
    with pytest.raises(reader.IntegrityError, match=match):
        m = reader.read_manifest("fxtsb", root)
        reader.load_train("fxtsb", root, m)


def test_reader_missing_manifest(tmp_path):
    with pytest.raises(reader.IntegrityError, match="does not exist"):
        reader.read_manifest("fxtsa", tmp_path)


def test_reader_cannot_name_val_or_test():
    """03 §0 by construction: no split parameter, no string naming val, test or splits/ outside
    docstrings, the only .npz it can open is train.npz, and only the two subsets are indexable."""
    tree = ast.parse(Path(reader.__file__).read_text(encoding="utf-8"))
    docs = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef))
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    literals = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs
    ]
    assert literals  # the walk sees the module's strings
    assert [v for v in literals if re.search(r"\b(val|test)\b|splits", v)] == []
    assert {v for v in literals if ".npz" in v} == {"train.npz"}
    params = {a.arg for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) for a in n.args.args}
    assert "split" not in params
    assert reader.INDEX_FILES == ("mu_subsample", "medprobe")
    manifest = reader.read_manifest("fxtsa", FIXTURE)
    with pytest.raises(ValueError, match="index file"):
        reader.load_index("fxtsa", "val", FIXTURE, manifest, 400)


def test_never_overwrites(tmp_path):
    out = tmp_path / "mu-v1"
    out.mkdir()
    with pytest.raises(FileExistsError):
        _run_fixture(out)


def test_never_overwrites_the_csv(run, tmp_path, monkeypatch):
    """The pre-registered CSV is never replaced: a CSV next to a fresh ``--out`` stops ``run``
    before any compute, and ``write_outputs`` refuses on its own as well."""
    csv = tmp_path / "predictions-v1.csv"
    csv.write_text("filed\n")

    def no_compute(*a, **k):
        raise AssertionError("computed before refusing")

    monkeypatch.setattr(predict, "compute", no_compute)
    with pytest.raises(FileExistsError, match="predictions-v1.csv"):
        _run_fixture(tmp_path / "mu-v1")
    with pytest.raises(FileExistsError, match="predictions-v1.csv"):
        predict.write_outputs(tmp_path / "mu-v1", "predictions-v1.csv", run["result"])
    assert csv.read_text() == "filed\n" and not (tmp_path / "mu-v1").exists()


def test_directory_lands_before_the_csv(run, tmp_path, monkeypatch):
    """A crash between the two moves leaves ``mu-v1/`` without its CSV, which verify reports,
    never a lone CSV that reads as a finished P0 (review Minor 6)."""
    real, moved = os.replace, []

    def crash_second(src, dst):
        moved.append(Path(dst).name)
        if len(moved) == 2:
            raise OSError("crash between the two moves")
        return real(src, dst)

    monkeypatch.setattr(predict.os, "replace", crash_second)
    out = tmp_path / "mu-v1"
    with pytest.raises(OSError, match="crash"):
        predict.write_outputs(out, "predictions-v1.csv", run["result"])
    monkeypatch.undo()
    assert moved == ["mu-v1", "predictions-v1.csv"]
    assert out.is_dir() and not (tmp_path / "predictions-v1.csv").exists()
    assert verify.check_outputs(out) == ["MISSING ../predictions-v1.csv"]


def _stub_compute(monkeypatch, seen: list[int]) -> None:
    """``compute`` with the per-row work and the two reports stubbed: only its own bookkeeping
    (domain cells, the 07 §7.1 count assertion, D9's n_expected) runs."""
    ds = type("DS", (), {"r": np.ones(1), "a_all": np.ones(1)})()

    def row(r, cfg, data_root, recipes):
        cells = {f"{r.slug}__{b}": (None, {"frac_unstable": 0.5}) for b in r.backbones}
        return predict.RowResult(ds, {}, cells)

    monkeypatch.setattr(predict, "load_recipe", lambda b, root: None)
    monkeypatch.setattr(predict, "compute_row", row)
    monkeypatch.setattr(predict, "side_ablations", lambda cells, primary: {c: {} for c in cells})
    monkeypatch.setattr(predict, "smoke_pair", lambda cfg, summaries, r_max: {})

    def report(summaries, grid, n_expected):
        seen.append(n_expected)
        return {}

    monkeypatch.setattr(predict, "degeneracy_report", report)


def _primaries(cfg, counts: dict[str, int]) -> tuple:
    """The fixture pool with its primaries replaced by ``counts[d] / 3`` stand-ins per domain."""
    template = next(r for r in cfg.pool if r.role == "primary")
    fake = tuple(dataclasses.replace(template, slug=f"{d}{i}", domain=d, data=f"{d}{i}")
                 for d, n in counts.items() for i in range(n // 3))  # fmt: skip
    return fake + tuple(r for r in cfg.pool if r.role != "primary")


@pytest.mark.parametrize(
    ("counts", "grid", "error"),
    [
        (None, None, "primary cells per domain"),  # the fixture's 6/9/3 is not 07 §7.1's 9/6/9
        ({"ts": 9, "audio": 6, "tab": 9}, 24, None),  # the real counts pass
        ({"ts": 12, "audio": 6, "tab": 9}, 24, "primary cells per domain"),
        ({"ts": 12, "audio": 6, "tab": 9}, 27, None),  # passes; n_expected stays 24 (D9)
    ],
)
def test_real_pool_counts_are_asserted(monkeypatch, counts, grid, error):
    """The branch only P0 executes (``cfg.fixture`` False): 07 §7.1's per-domain primary cells
    and D9's 24 grid cells are asserted, and D9's n_expected is the constant 24, not the count."""
    cfg = predict.load_config(FIXTURE)
    expected = copy.deepcopy(yaml.safe_load(PIPELINE.read_text(encoding="utf-8"))["pipeline"])
    expected = expected["expected"]
    if grid is not None:
        expected["grid_cells"] = grid
        expected["domain_cells"] = {"ts": 9, "audio": 6, "tab": 9} if grid == 24 else counts
    pool = cfg.pool if counts is None else _primaries(cfg, counts)
    real = dataclasses.replace(cfg, fixture=False, expected=expected, pool=pool)
    seen: list[int] = []
    _stub_compute(monkeypatch, seen)
    if error:
        with pytest.raises(predict.PipelineError, match=error):
            predict.compute(real, FIXTURE, log=lambda msg: None)
        assert seen == []
    else:
        predict.compute(real, FIXTURE, log=lambda msg: None)
        assert seen == [aggregate.N_GRID_CELLS] == [24]


def test_fixture_regenerates(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "make_mu_fixture", FIXTURE.parent / "make_mu_fixture.py"
    )
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    gen.generate(tmp_path)

    def tree(root):
        files = {p.relative_to(root).as_posix(): p.read_bytes()
                 for sub in ("manifests", "processed") for p in (root / sub).rglob("*")
                 if p.is_file()}  # fmt: skip
        return {**files, "pool.yaml": (root / "pool.yaml").read_bytes()}

    assert tree(tmp_path) == tree(FIXTURE)  # pool.yaml too: its two gains are calibrated


# --------------------------------------------------------------------------- fresh processes


def test_threads_pinned():
    """With a hostile environment (8 threads requested), importing predict pins every pool to 1
    before numpy loads, with no threadpool_limits in sight (06 §6.1)."""
    code = (
        "assert 'numpy' not in sys.modules\n"
        "import jepa_mu.mu.predict as P\n"
        "import json, os\nfrom threadpoolctl import threadpool_info\n"
        "P.assert_single_threaded()\n"
        "print(json.dumps({'info': threadpool_info(), 'env': {k: os.environ[k] for k in "
        "('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}}))\n"
    )
    r = _isolated(code, env=_scrubbed_env(**HOSTILE_THREADS))
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["env"] == dict.fromkeys(HOSTILE_THREADS, "1")
    assert any(pool["user_api"] == "blas" for pool in got["info"])
    assert {pool["num_threads"] for pool in got["info"]} == {1}


def test_assert_single_threaded_rejects():
    blas = {"user_api": "blas", "internal_api": "openblas", "filepath": "x", "num_threads": 1}
    predict.assert_single_threaded([blas])
    with pytest.raises(predict.PipelineError, match="not pinned"):
        predict.assert_single_threaded([blas, {**blas, "user_api": "openmp", "num_threads": 4}])
    with pytest.raises(predict.PipelineError, match="no BLAS"):
        predict.assert_single_threaded([])


@pytest.mark.skipif((os.cpu_count() or 1) < 2, reason="one core: BLAS cannot run 8 threads")
def test_main_checks_threads_before_limiting_them(tmp_path):
    """numpy imported before predict (a wrapper, a sitecustomize) defeats the import-time pin.
    Inside ``threadpool_limits(1)`` every pool then reads 1 thread, so only ``main``'s first
    check can see it, and it refuses to run (pre-run review, Minor 1)."""
    out = tmp_path / "mu-v1"
    args = ["--fixture", str(FIXTURE), "--out", str(out)]
    code = f"import numpy\nimport jepa_mu.mu.predict as M\nsys.exit(M.main({args!r}))\n"
    r = _isolated(code, env=_scrubbed_env(**HOSTILE_THREADS))
    assert r.returncode != 0 and "thread pools not pinned to 1 thread" in r.stderr, r.stderr
    assert "[predict]" not in r.stderr  # refused before the first row
    assert not out.exists() and not (tmp_path / "predictions-v1.csv").exists()


def test_determinism_two_subprocesses(run, tmp_path):
    """Two fresh `python -I` runs, scrubbed env, one of them asking for 8 threads: identical
    OUTPUTS.sha256 (every output byte), equal to the in-process run's (06 §6.1, §7.1)."""
    listings = []
    for i, env in enumerate((_scrubbed_env(), _scrubbed_env(**HOSTILE_THREADS))):
        out = tmp_path / f"run{i}" / "mu-v1"
        r = _cli("jepa_mu.mu.predict", ["--fixture", str(FIXTURE), "--out", str(out)], env=env)
        assert r.returncode == 0, r.stderr
        listings.append((out / "OUTPUTS.sha256").read_bytes())
    assert listings[0] == listings[1] == (run["out"] / "OUTPUTS.sha256").read_bytes()


# --------------------------------------------------------------------------- verify


def test_verify_detects_tamper(run, tmp_path, capsys):
    out = tmp_path / "filed" / "mu-v1"
    shutil.copytree(run["out"], out)
    shutil.copy(run["csv"], out.parent / "predictions-v1.csv")
    args = ["--fixture", str(FIXTURE), "--out", str(out), "--manifest", str(tmp_path / "none")]
    r = _cli("jepa_mu.mu.verify", args)  # the real CLI, untouched outputs
    assert r.returncode == 0 and r.stdout == "", r.stdout + r.stderr

    cell = out / "cells" / "fxtsa__b1.json"
    original = cell.read_bytes()
    cell.write_bytes(original.replace(b"fxtsa", b"fxtsA", 1))  # flip one byte
    gone = out / "cells" / "fxtsb__b1.json"
    kept = gone.read_bytes()
    gone.unlink()  # deleted; its OUTPUTS.sha256 line stays
    (out / "cells" / "stray.json").write_text("{}\n")
    assert verify.main(args) == 1
    assert capsys.readouterr().out.splitlines() == ["MISMATCH cells/fxtsa__b1.json",
                                                    "MISSING cells/fxtsb__b1.json",
                                                    "UNLISTED cells/stray.json"]  # fmt: skip
    cell.write_bytes(original)
    gone.write_bytes(kept)
    (out / "cells" / "stray.json").unlink()

    # A forged CSV whose listing line is forged too passes check 2 but not the bitwise re-run.
    csv = out.parent / "predictions-v1.csv"
    data = bytearray(csv.read_bytes())
    data[-3] = ord("1") if data[-3] != ord("1") else ord("2")
    csv.write_bytes(bytes(data))
    listing = (out / "OUTPUTS.sha256").read_text().splitlines()
    forged = hashlib.sha256(bytes(data)).hexdigest()
    listing = [f"{forged}  {ln[66:]}" if ln.endswith("../predictions-v1.csv") else ln
               for ln in listing]  # fmt: skip
    (out / "OUTPUTS.sha256").write_text("\n".join(listing) + "\n")
    assert verify.main(args) == 1
    assert capsys.readouterr().out.splitlines() == ["RERUN-DIFFERS ../predictions-v1.csv"]


def _repo_copy(tmp_path: Path, run=None) -> Path:
    """The frozen code in a scratch repo; with ``run``, also what check 1 certifies besides the
    code (``_certify``)."""
    repo = tmp_path / "repo"
    for p in verify.frozen_paths(ROOT):
        dst = repo / p.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(p, dst)
    if run is not None:
        _certify(repo, run)
    return repo


def _certify(repo: Path, run) -> None:
    """Dataset manifests (the fixture's stand in for data/), uv.lock, the two prereg CSVs and a
    complete output directory: the controller's fix-round-2 list."""
    shutil.copy(ROOT / "uv.lock", repo / "uv.lock")
    shutil.copytree(FIXTURE / "manifests", repo / "data" / "manifests")
    shutil.copytree(run["out"], repo / "prereg" / "mu-v1")
    shutil.copy(run["csv"], repo / "prereg" / "predictions-v1.csv")
    (repo / "prereg" / "recipes-v1.csv").write_text("slug,backbone\n", encoding="utf-8")


def _freeze(repo: Path, drop: set[str] = frozenset()) -> Path:
    """MANIFEST-v1 over ``verify.required_paths`` (minus ``drop``), as plan Task 15 writes it."""
    manifest = repo / "prereg" / "MANIFEST-v1.sha256"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    paths = [repo / rel for rel in verify.required_paths(repo) if rel not in drop]
    write_sha256_manifest([p for p in paths if p.is_file()], repo, manifest)
    return manifest


def test_hash_only_detects_code_change(run, tmp_path, capsys):
    repo = _repo_copy(tmp_path, run)
    _freeze(repo)
    args = ["--hash-only", "--repo-root", str(repo)]
    r = _cli("jepa_mu.mu.verify", args)  # the real CLI; a complete manifest passes
    assert r.returncode == 0 and r.stdout == "", r.stdout + r.stderr

    spectrum = repo / "src" / "jepa_mu" / "mu" / "spectrum.py"
    spectrum.write_text(spectrum.read_text() + "# an edit after the freeze\n")
    r = _cli("jepa_mu.mu.verify", args)
    assert r.returncode == 1 and r.stdout.splitlines() == ["MISMATCH src/jepa_mu/mu/spectrum.py"]

    _freeze(repo)  # re-freeze, then add a new in-repo import to the μ code: it must be covered
    shutil.copy(ROOT / "src" / "jepa_mu" / "data" / "io.py", repo / "src" / "jepa_mu" / "data")
    predict_py = repo / "src" / "jepa_mu" / "mu" / "aggregate.py"
    predict_py.write_text(predict_py.read_text() + "\nimport jepa_mu.data.io  # noqa\n")
    assert verify.main(args) == 1
    assert capsys.readouterr().out.splitlines() == ["MISMATCH src/jepa_mu/mu/aggregate.py",
                                                    "UNLISTED src/jepa_mu/data/io.py"]  # fmt: skip

    _freeze(repo)  # a listed file that nothing imports, deleted: MISSING, not silently dropped
    (repo / "configs" / "backbones" / "b3.yaml").unlink()
    (repo / "data" / "manifests" / "fxnew.json").write_text("{}\n")  # new after the freeze
    (repo / "prereg" / "mu-v1" / "cells" / "extra.json").write_text("{}\n")
    assert verify.main(args) == 1
    assert capsys.readouterr().out.splitlines() == [
        "MISSING configs/backbones/b3.yaml",
        "UNLISTED data/manifests/fxnew.json",
        "UNLISTED prereg/mu-v1/cells/extra.json",
    ]

    (repo / "prereg" / "MANIFEST-v1.sha256").unlink()
    assert verify.main(args) == 1
    assert capsys.readouterr().out.splitlines() == ["MISSING prereg/MANIFEST-v1.sha256"]


@pytest.mark.parametrize(
    ("rel", "absent"),
    [
        ("data/manifests/fxtsa.json", False),
        ("uv.lock", False),
        ("uv.lock", True),  # required by name: an absent uv.lock cannot be listed either
        ("prereg/predictions-v1.csv", False),
        ("prereg/recipes-v1.csv", False),
        ("prereg/mu-v1/cells/fxtsa__b1.json", False),
        ("prereg/mu-v1/OUTPUTS.sha256", False),
    ],
)
def test_manifest_must_list_what_the_freeze_certifies(run, tmp_path, capsys, rel, absent):
    """Controller ruling (fix round 2): MANIFEST-v1 lists every data/manifests/*.json, uv.lock,
    both prereg CSVs and every file under prereg/mu-v1/; one left out is UNLISTED, exit 1."""
    repo = _repo_copy(tmp_path, run)
    if absent:
        (repo / rel).unlink()
    _freeze(repo, drop={rel})
    assert verify.main(["--hash-only", "--repo-root", str(repo)]) == 1
    assert capsys.readouterr().out.splitlines() == [f"UNLISTED {rel}"]


def _own_verify(repo: Path, argv: list[str], after: str = "") -> str:
    """Code for ``_isolated`` that runs the repo copy's own verify (so its REPO_ROOT is the copy
    and every default path resolves there), then ``after``, then exits with main's code."""
    return (
        f"sys.path.insert(0, {str(repo / 'src')!r})\nfrom pathlib import Path\n"
        f"import jepa_mu.mu.verify as V\nassert V.REPO_ROOT == Path({str(repo)!r}).resolve()\n"
        f"rc = V.main({argv!r})\n{after}sys.exit(rc)\n"
    )


def test_full_mode_requires_the_certified_files_too(run, tmp_path):
    """The completeness rule in full mode: a manifest without uv.lock is UNLISTED uv.lock and
    nothing else; checks 2 and 3 pass on the copied outputs, found at the default --out of the
    copy although the working directory is elsewhere (Minor 3)."""
    repo = _repo_copy(tmp_path, run)
    _freeze(repo, drop={"uv.lock"})
    r = _isolated(_own_verify(repo, ["--fixture", str(FIXTURE)]), cwd=tmp_path)
    assert r.returncode == 1 and r.stdout.splitlines() == ["UNLISTED uv.lock"], r.stdout + r.stderr


def test_hash_only_imports_nothing_it_certifies(run, tmp_path):
    """--hash-only never imports predict (nor numpy): a post-freeze edit that breaks predict's
    imports is a MISMATCH line and exit 1, not a traceback (review Minor 4)."""
    repo = _repo_copy(tmp_path, run)
    _freeze(repo)
    predict_py = repo / "src" / "jepa_mu" / "mu" / "predict.py"
    predict_py.write_text("import a_module_that_does_not_exist\n" + predict_py.read_text())
    loaded = (
        "print(sorted(m for m in ('numpy', 'scipy', 'jepa_mu.mu.predict') if m in sys.modules))\n"
    )
    r = _isolated(_own_verify(repo, ["--hash-only"], after=loaded), cwd=tmp_path)
    assert r.returncode == 1 and "Traceback" not in r.stderr, r.stderr
    assert r.stdout.splitlines() == ["MISMATCH src/jepa_mu/mu/predict.py", "[]"]


def test_full_mode_rejects_a_foreign_repo_root(tmp_path, capsys):
    """Checks 2 and 3 re-run the running code with its own config, so a full check against
    another tree would mix bases; it is refused (review Minor 5)."""
    with pytest.raises(SystemExit) as exc:
        verify.main(["--repo-root", str(tmp_path)])
    assert exc.value.code == 2 and "only --hash-only may point elsewhere" in capsys.readouterr().err


def test_default_paths_are_anchored_on_the_repo(tmp_path, monkeypatch):
    """predict's --data-root and verify's --out / --data-root default under REPO_ROOT, not the
    working directory (pre-run review, Minor 3). Nothing is computed or read."""
    monkeypatch.chdir(tmp_path)
    seen = {}

    def fake_run(cfg, data_root, out, log=None):
        seen["predict"] = data_root
        return {"records": {}, "theta_star": {}, "degeneracy": {"trigger_fires": False},
                "smoke_pair": {"pair": None, "escalation": None}}  # fmt: skip

    def fake_outputs(out):
        seen["out"] = out
        return []

    def fake_rerun(cfg, data_root, out):
        seen["verify"] = data_root
        return []

    monkeypatch.setattr(predict, "run", fake_run)
    assert predict.main(["--out", str(tmp_path / "mu-v1")]) == 0
    monkeypatch.setattr(verify, "check_outputs", fake_outputs)
    monkeypatch.setattr(verify, "check_rerun", fake_rerun)
    assert verify.main(["--manifest", str(tmp_path / "none")]) == 0
    assert seen == {"predict": ROOT / "data", "verify": ROOT / "data",
                    "out": ROOT / "prereg" / "mu-v1"}  # fmt: skip
    assert verify.REPO_ROOT == predict.REPO_ROOT == ROOT
    assert verify.OUTPUTS_FILE == predict.OUTPUTS_FILE


def test_frozen_set_covers_imports():
    paths = verify.frozen_paths(ROOT)
    rel = [p.relative_to(ROOT).as_posix() for p in paths]
    assert rel == sorted(rel) and len(rel) == len(set(rel))
    assert verify.frozen_paths(ROOT) == paths  # deterministic
    py = {
        "src/jepa_mu/__init__.py",
        "src/jepa_mu/data/__init__.py",
        "src/jepa_mu/data/masks.py",
        "src/jepa_mu/data/tokenizers.py",
        "src/jepa_mu/models/__init__.py",
        "src/jepa_mu/models/recipes.py",
        "src/jepa_mu/mu/__init__.py",
        "src/jepa_mu/mu/aggregate.py",
        "src/jepa_mu/mu/controls.py",
        "src/jepa_mu/mu/predict.py",
        "src/jepa_mu/mu/predictor_side.py",
        "src/jepa_mu/mu/reader.py",
        "src/jepa_mu/mu/spectrum.py",
        "src/jepa_mu/mu/verify.py",
        "src/jepa_mu/utils/__init__.py",
        "src/jepa_mu/utils/hashing.py",
        "src/jepa_mu/utils/numeric.py",
    }
    configs = {"configs/mu/pipeline.yaml", "configs/backbones/b1.yaml",
               "configs/backbones/b2.yaml", "configs/backbones/b3.yaml"}  # fmt: skip
    assert set(rel) == py | configs
    for p in paths:  # no module of the closure imports torch, even lazily
        if p.suffix == ".py":
            text = p.read_text(encoding="utf-8")
            assert "import torch" not in text and "from torch" not in text, p


def test_frozen_paths_rejects_an_unresolvable_import(tmp_path):
    repo = _repo_copy(tmp_path)
    mod = repo / "src" / "jepa_mu" / "mu" / "controls.py"
    mod.write_text(mod.read_text() + "\nimport jepa_mu.nowhere  # noqa\n")
    with pytest.raises(ImportError, match="jepa_mu.nowhere"):
        verify.frozen_paths(repo)


@pytest.mark.parametrize(
    "line",
    [
        "importlib.import_module('jepa_mu.data.io')",
        "import importlib",
        "import importlib.util",
        "from importlib import import_module",
        "import runpy",
        "__import__('jepa_mu.data.io')",
        "exec('import jepa_mu.data.io')",
        "eval('1')",
        "builtins.__import__('jepa_mu.data.io')",  # the attribute form (fix round 3)
        "compile('import jepa_mu.data.io', 'x', 'exec')",
        "__builtins__['__import__']('jepa_mu.data.io')",
        "import builtins",
        "from builtins import __import__ as load",
    ],
)
def test_frozen_paths_rejects_a_dynamic_import(tmp_path, line):
    """A string-named import would escape the AST walk, so the walk refuses it (pre-run review,
    Minor 2): in a temp module of the μ directory, every file there being a closure root."""
    repo = _repo_copy(tmp_path)
    (repo / "src" / "jepa_mu" / "mu" / "probe.py").write_text(f"def f():\n    {line}\n")
    with pytest.raises(ImportError, match="dynamic import"):
        verify.frozen_paths(repo)


def test_frozen_paths_allows_ordinary_attributes(tmp_path):
    """The guard is syntactic but not a text search: ``re.compile`` and a docstring naming
    ``__import__`` are ordinary code, and the walk accepts them."""
    repo = _repo_copy(tmp_path)
    probe = repo / "src" / "jepa_mu" / "mu" / "probe.py"
    probe.write_text('"""Never uses __import__ or exec."""\nimport re\n\nPAT = re.compile("x")\n')
    assert probe in verify.frozen_paths(repo)


def test_hash_only_reports_a_manifest_outside_the_repo(tmp_path, capsys):
    """A --manifest outside the repo root that does not exist is one MISSING line and exit 1,
    not a traceback (re-review, fix round 3)."""
    manifest = tmp_path / "elsewhere" / "MANIFEST-v1.sha256"
    assert verify.main(["--hash-only", "--manifest", str(manifest)]) == 1
    assert capsys.readouterr().out.splitlines() == [f"MISSING {manifest.resolve()}"]


def test_frozen_paths_resolves_relative_imports(tmp_path):
    """The relative-import arithmetic, one style per line, from a scratch package a closure
    root imports: exactly the imported files join the frozen set (task review, Minor 1)."""
    repo = _repo_copy(tmp_path)
    before = {p.relative_to(repo).as_posix() for p in verify.frozen_paths(repo)}
    pkg = "src/jepa_mu/probe"
    entry = (
        "from typing import TYPE_CHECKING\n"
        "from . import sib\n"  # level 1, no module
        "from .. import top\n"  # level 2, no module: jepa_mu.top
        "from ..probe.deep import f\n"  # level 2 with a module, importing a function
        "from .sub import leaf\n"  # level 1 into a subpackage
        "def g():\n    from .lazy import h\n"  # function level
        "if TYPE_CHECKING:\n    from . import typed\n"  # conditional
    )
    files = {
        f"{pkg}/__init__.py": "", f"{pkg}/entry.py": entry, f"{pkg}/sib.py": "",
        "src/jepa_mu/top.py": "", f"{pkg}/deep.py": "def f():\n    pass\n",
        f"{pkg}/sub/__init__.py": "", f"{pkg}/sub/leaf.py": "",
        f"{pkg}/lazy.py": "def h():\n    pass\n", f"{pkg}/typed.py": "",
        f"{pkg}/unused.py": "",  # imported by nothing: stays out
    }  # fmt: skip
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    root = repo / "src" / "jepa_mu" / "mu" / "aggregate.py"
    root.write_text(root.read_text() + "\nimport jepa_mu.probe.entry  # noqa\n")
    after = {p.relative_to(repo).as_posix() for p in verify.frozen_paths(repo)}
    assert after - before == set(files) - {f"{pkg}/unused.py"}


def test_read_sha256_file_rejects_garbage(tmp_path):
    p = tmp_path / "m"
    p.write_text("not a line\n")
    with pytest.raises(ValueError):
        verify.read_sha256_file(p)
    digest = "0" * 64
    p.write_text(f"{digest}  a\n{digest} *b\n")
    assert verify.read_sha256_file(p) == {"a": digest, "b": digest}
