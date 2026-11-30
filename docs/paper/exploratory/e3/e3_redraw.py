"""E3 (exploratory-plan.md): a report-only data-side re-draw of mu on the 24 primary cells.

Uses the FROZEN mu code of the main checkout unchanged: it imports jepa_mu.mu.* and calls the
library functions, changing only two seeds, which are fixed by the plan and never changed:

    row subsample   splits.subset(n_train, 20000, seed)   seed 0 (filed)     -> 1 (re-draw)
    mask moments    predict.mask_moments(mask, seed, ...)  seed 12345 (filed) -> 12346 (re-draw)
    predictor side  predict._pred: a fresh default_rng(0), 64 draws, unchanged in both

Modes:
    --check   reproduce ONE primary cell (adult__b1) with the ORIGINAL seeds, regenerating the
              row subsample with splits.subset (not the filed index file), and compare every
              field with prereg/mu-v1/cells/adult__b1.json and prereg/predictions-v1.csv.
              Also checks subset(n_train, cap, 0) == the filed mu_subsample.json for all 8
              primary datasets. Exits 1 on any mismatch.
    --redraw  the alternate draw for all 24 primary cells; writes e3/ outputs. Run once.

Reads data/processed/, data/manifests/, configs/mu/pipeline.yaml, configs/backbones/,
prereg/predictions-v1.csv and prereg/mu-v1/cells/ read-only. Writes only into OUT_DIR.
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"  # before numpy, as predict.py does
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from jepa_mu.analysis import stats  # noqa: E402
from jepa_mu.data.splits import subset  # noqa: E402
from jepa_mu.data.tokenizers import coord_token_index, flatten, spec_for, tokenize  # noqa: E402
from jepa_mu.models.recipes import load_recipe  # noqa: E402
from jepa_mu.mu import predict, reader  # noqa: E402
from jepa_mu.mu.aggregate import cell_summary, h2_row_fields, h2_theta_star  # noqa: E402
from jepa_mu.mu.spectrum import data_side_from_x  # noqa: E402
from jepa_mu.utils.hashing import canonical_json  # noqa: E402

REPO = predict.REPO_ROOT
PRED_CSV = REPO / "prereg" / "predictions-v1.csv"
CELLS_DIR = REPO / "prereg" / "mu-v1" / "cells"
OUT_DIR = Path(__file__).resolve().parent
SEEDS_ORIG = {"subsample": 0, "mask": 12345}
SEEDS_REDRAW = {"subsample": 1, "mask": 12346}  # fixed by exploratory-plan.md E3; never changed
CHECK_CELL = ("adult", "b1")  # n_train 35,167 > 20,000, so the subsample path is exercised
DOMAINS = ("ts", "audio", "tab")
# The cell-local predictions-v1.csv columns (everything except C1-C5, T_b, theta*, H2 and ids).
CSV_LOCAL = (
    "unstable_count", "unstable_count_sd", "unstable_count_min", "unstable_count_max",
    "unstable_count_eps_lo", "unstable_count_eps_hi", "mu_max", "frac_unstable",
    "n_modes", "n_excluded", "decoupling_residual", "mu_subsample_sha256", "mask_moments_sha256",
    "frac_unstable_eq", "unstable_count_eq", "mu_max_eq", "pred_init_gain",
)  # fmt: skip
KEEP = (
    "unstable_count", "unstable_count_sd", "unstable_count_min", "unstable_count_max",
    "frac_unstable", "frac_unstable_sd", "mu_max", "n_modes", "n_excluded", "n_valid_data",
    "n_excluded_data", "p_tgt", "decoupling_residual", "counts_per_draw",
)  # fmt: skip


def log(msg: str) -> None:
    print(f"[e3 {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def filed_rows() -> dict[str, dict[str, str]]:
    with PRED_CSV.open(encoding="utf-8", newline="") as f:
        return {r["cell_id"]: r for r in csv.DictReader(f)}


def primary_rows(cfg: predict.Config) -> list[predict.Row]:
    rows = [r for r in cfg.pool if r.role == "primary"]
    assert len(rows) == 8 and sum(len(r.backbones) for r in rows) == 24, rows
    return rows


def compute_row(row, cfg, recipes, seeds, backbones, data_root):
    """compute_row's mu part (predict.py:528-566) with the two data-side seeds as arguments."""
    data = predict.load_train(row.data, data_root, cfg)  # filed index files, hash-checked
    idx = subset(data.n_train, cfg.mu_subsample_cap, seeds["subsample"])
    same_as_filed = bool(np.array_equal(idx, data.mu_idx))
    if seeds["subsample"] == cfg.seed_subsample and not same_as_filed:
        raise SystemExit(f"{row.slug}: subset(n_train, cap, 0) != the filed mu_subsample.json")
    spec = spec_for(row.tokenizer, data.manifest)
    tabular = spec.kind == "tab"
    x = flatten(tokenize(spec, data.rows(idx, tabular)))
    coord = coord_token_index(spec)
    mm = predict.mask_moments(row.mask, seeds["mask"], cfg.n_mask_draws, coord)
    ds = data_side_from_x(x, mm.m_mean, mm.m_outer)
    ids = {
        "mu_subsample_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
        "mask_moments_sha256": mm.sha256,
        "n_train": int(data.n_train),
        "n_subsample": int(idx.size),
        "subsample_equals_filed": same_as_filed,
    }
    del x, data
    out = {}
    for b in backbones:
        ps = predict._pred(recipes[b], mm.p_tgt, row.gain, cfg)
        out[f"{row.slug}__{b}"] = cell_summary(ds, ps)
    return ids, out


def check(cfg, recipes, data_root) -> int:
    bad = 0
    # 1. The regenerated seed-0 subsample equals the filed index file, for every primary dataset.
    for row in primary_rows(cfg):
        manifest = reader.read_manifest(row.data, data_root)
        n_train = int(manifest["split_counts"]["train"])
        idx_f, seed_f = reader.load_index(row.data, "mu_subsample", data_root, manifest, n_train)
        idx = subset(n_train, cfg.mu_subsample_cap, cfg.seed_subsample)
        ok = seed_f == 0 and np.array_equal(idx, idx_f)
        idx1 = subset(n_train, cfg.mu_subsample_cap, SEEDS_REDRAW["subsample"])
        log(f"subset check {row.slug}: n_train={n_train} k={idx.size} seed0==filed: {ok}; "
            f"seed1==seed0: {np.array_equal(idx1, idx)}")  # fmt: skip
        bad += not ok
    # 2. One primary cell, original seeds, every field.
    slug, b = CHECK_CELL
    row = next(r for r in primary_rows(cfg) if r.slug == slug)
    t0 = time.monotonic()
    ids, cells = compute_row(row, cfg, recipes, SEEDS_ORIG, (b,), data_root)
    cid = f"{slug}__{b}"
    mine = {**cells[cid], "mu_subsample_sha256": ids["mu_subsample_sha256"],
            "mask_moments_sha256": ids["mask_moments_sha256"], "pred_init_gain": row.gain}  # fmt: skip
    log(f"{cid} recomputed in {time.monotonic() - t0:.1f} s")
    filed_json = json.loads((CELLS_DIR / f"{cid}.json").read_text(encoding="utf-8"))
    n_json = 0
    for k, v in mine.items():
        if k not in filed_json:
            log(f"  JSON: field {k} not in the filed cell file")
            bad += 1
            continue
        n_json += 1
        if canonical_json(v) != canonical_json(filed_json[k]):
            log(f"  JSON MISMATCH {k}")
            bad += 1
    frow = filed_rows()[cid]
    for col in CSV_LOCAL:
        got = predict._csv_field(mine[col])
        if got != frow[col]:
            log(f"  CSV MISMATCH {col}: {got} vs filed {frow[col]}")
            bad += 1
    log(f"check {cid}: {n_json} cell-JSON fields and {len(CSV_LOCAL)} CSV columns compared; "
        f"mismatches: {bad}")  # fmt: skip
    print(json.dumps({"check_cell": cid, "json_fields": n_json, "csv_columns": len(CSV_LOCAL),
                      "mismatches": bad}))  # fmt: skip
    return 1 if bad else 0


def _order_changes(a, b):
    """Discordant pairs: sign(a_i - a_j) != sign(b_i - b_j) (a new or broken tie counts)."""
    n, disc = len(a), 0
    for i, j in itertools.combinations(range(n), 2):
        if np.sign(a[i] - a[j]) != np.sign(b[i] - b[j]):
            disc += 1
    return disc, n * (n - 1) // 2


def redraw(cfg, recipes, data_root) -> int:
    filed = filed_rows()
    rows = primary_rows(cfg)
    summaries, ids_by_row = {}, {}
    t_all = time.monotonic()
    for row in rows:
        t0 = time.monotonic()
        ids, cells = compute_row(row, cfg, recipes, SEEDS_REDRAW, row.backbones, data_root)
        ids_by_row[row.slug] = ids
        summaries.update(cells)
        log(f"{row.slug}: {len(cells)} cells ({time.monotonic() - t0:.1f} s); {ids}")
    log(f"all rows in {time.monotonic() - t_all:.1f} s")
    domain_of = {f"{r.slug}__{b}": r.domain for r in rows for b in r.backbones}
    domain_cells = {d: sorted(c for c in domain_of if domain_of[c] == d) for d in DOMAINS}
    theta_redraw = h2_theta_star(summaries, domain_cells)
    theta_filed = {d: float(filed[domain_cells[d][0]]["theta_star_domain"]) for d in DOMAINS}

    table = []
    for cid in sorted(summaries):
        s, fr, dom = summaries[cid], filed[cid], domain_of[cid]
        slug = cid.rsplit("__", 1)[0]
        h2_re = h2_row_fields(s["frac_unstable"], dom, theta_redraw)["h2_predicted_positive"]
        h2_frozen_theta = bool(s["frac_unstable"] >= theta_filed[dom])
        table.append({
            "cell_id": cid, "domain": dom,
            "U_orig": fr["unstable_count"], "U_redraw": predict._csv_field(s["unstable_count"]),
            "f_orig": fr["frac_unstable"], "f_redraw": predict._csv_field(s["frac_unstable"]),
            "n_excluded_orig": fr["n_excluded"], "n_excluded_redraw": predict._csv_field(s["n_excluded"]),
            "n_modes_orig": fr["n_modes"], "n_modes_redraw": predict._csv_field(s["n_modes"]),
            "U_sd_redraw": predict._csv_field(s["unstable_count_sd"]),
            "h2_pos_orig": fr["h2_predicted_positive"],
            "h2_pos_redraw": "true" if h2_re else "false",
            "h2_pos_redraw_frozen_theta": "true" if h2_frozen_theta else "false",
            "mu_subsample_changed": ids_by_row[slug]["mu_subsample_sha256"] != fr["mu_subsample_sha256"],
            "mask_moments_changed": ids_by_row[slug]["mask_moments_sha256"] != fr["mask_moments_sha256"],
            "p_tgt_redraw": predict._csv_field(s["p_tgt"]),
        })  # fmt: skip

    with (OUT_DIR / "e3_cells.csv").open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    (OUT_DIR / "e3_redraw_summaries.json").write_text(
        canonical_json({c: {k: summaries[c][k] for k in KEEP} for c in sorted(summaries)}),
        encoding="utf-8",
    )

    by_dom = {}
    for d in DOMAINS:
        t = [r for r in table if r["domain"] == d]
        u0 = [float(r["U_orig"]) for r in t]
        u1 = [float(summaries[r["cell_id"]]["unstable_count"]) for r in t]
        f0 = [float(r["f_orig"]) for r in t]
        f1 = [float(summaries[r["cell_id"]]["frac_unstable"]) for r in t]
        du, nu = _order_changes(u0, u1)
        df_, nf = _order_changes(f0, f1)
        by_dom[d] = {
            "n_cells": len(t),
            "spearman_U_orig_redraw": stats.spearman(u0, u1),
            "spearman_f_orig_redraw": stats.spearman(f0, f1),
            "U_discordant_pairs": du, "f_discordant_pairs": df_, "n_pairs": nu,
            "U_ordering_changed": du > 0, "f_ordering_changed": df_ > 0,
            "max_abs_rel_change_U": max(abs(b - a) / a for a, b in zip(u0, u1, strict=True)),
            "max_abs_change_f": max(abs(b - a) for a, b in zip(f0, f1, strict=True)),
            "theta_star_filed": theta_filed[d], "theta_star_redraw": theta_redraw[d],
            "h2_changed": sum(r["h2_pos_orig"] != r["h2_pos_redraw"] for r in t),
            "h2_changed_frozen_theta": sum(r["h2_pos_orig"] != r["h2_pos_redraw_frozen_theta"] for r in t),
            "h2_changed_cells": [r["cell_id"] for r in t if r["h2_pos_orig"] != r["h2_pos_redraw"]],
            "h2_changed_cells_frozen_theta": [
                r["cell_id"] for r in t if r["h2_pos_orig"] != r["h2_pos_redraw_frozen_theta"]],
        }  # fmt: skip
    summary = {
        "seeds_orig": SEEDS_ORIG, "seeds_redraw": SEEDS_REDRAW,
        "predictor_side": "fresh default_rng(0), 64 draws, per cell (unchanged)",
        "rows": ids_by_row,
        "h2_changed_total": sum(v["h2_changed"] for v in by_dom.values()),
        "h2_changed_total_frozen_theta": sum(v["h2_changed_frozen_theta"] for v in by_dom.values()),
        "per_domain": by_dom,
        "wall_s": time.monotonic() - t_all,
    }  # fmt: skip
    (OUT_DIR / "e3_summary.json").write_text(canonical_json(summary), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--redraw", action="store_true")
    args = ap.parse_args()
    predict.assert_single_threaded()
    cfg = predict.load_config()  # configs/mu/pipeline.yaml, read-only, checked
    assert (cfg.seed_subsample, cfg.seed_mask, cfg.seed_init, cfg.n_init_draws) == (0, 12345, 0, 64)
    recipes = {b: load_recipe(b, cfg.backbone_root) for b in cfg.backbones}
    data_root = predict.DATA_ROOT
    with threadpool_limits(limits=1):
        predict.assert_single_threaded()
        rc = check(cfg, recipes, data_root) if args.check else redraw(cfg, recipes, data_root)
        predict.assert_single_threaded()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
