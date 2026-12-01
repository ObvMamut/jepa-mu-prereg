"""P0 facts for exploratory-plan.md E1 and E4. Reads prereg/predictions-v1.csv only (read-only).

Spearman = jepa_mu.analysis.stats.spearman (Pearson of average ranks, pr:1889).
"""

import csv
import json
import sys
from pathlib import Path

from jepa_mu.analysis import stats
from jepa_mu.analysis.frozen import DOMAIN_ORDER, DOMAIN_WEIGHTS

PRED = Path("/home/mamut/all/programming/JEPA-RESEARCH/prereg/predictions-v1.csv")

rows = [r for r in csv.DictReader(PRED.open(encoding="utf-8")) if r["role"] == "primary"]
assert len(rows) == 24, len(rows)
out = {"n_primary": len(rows), "per_domain": {}}
max_rel = 0.0
for dom in DOMAIN_ORDER:
    rs = sorted((r for r in rows if r["domain"] == dom), key=lambda r: r["cell_id"])
    u = [float(r["unstable_count"]) for r in rs]
    f = [float(r["frac_unstable"]) for r in rs]
    nm = [float(r["n_modes"]) for r in rs]
    c4 = [float(r["data_side_only"]) for r in rs]
    c5 = [float(r["pred_side_only"]) for r in rs]
    prod = [a * b for a, b in zip(c4, c5, strict=True)]
    ratio = [a / b for a, b in zip(u, nm, strict=True)]
    rel = [abs(q - fr) / fr for q, fr in zip(ratio, f, strict=True)]
    max_rel = max(max_rel, *rel)
    out["per_domain"][dom] = {
        "n": len(rs),
        "spearman_U_f": stats.spearman(u, f),
        "spearman_U_nmodes": stats.spearman(u, nm),
        "spearman_U_C4xC5": stats.spearman(u, prod),
        "spearman_f_nmodes": stats.spearman(f, nm),
        "max_rel_diff_f_vs_U_over_nmodes": max(rel),
        "cells": [
            {
                "cell_id": r["cell_id"],
                "U": r["unstable_count"],
                "f": r["frac_unstable"],
                "n_modes": r["n_modes"],
                "n_excluded": r["n_excluded"],
                "C4": r["data_side_only"],
                "C5": r["pred_side_only"],
                "h2_pos": r["h2_predicted_positive"],
            }
            for r in rs
        ],
    }
out["max_rel_diff_f_vs_U_over_nmodes"] = max_rel
out["pooled_weights"] = DOMAIN_WEIGHTS
json.dump(out, sys.stdout, indent=1)
print()
