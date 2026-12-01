"""P0: the largest reachable |U|-minus-n_modes Spearman gap per domain, over every strict d ordering."""
import csv, itertools, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
PRED = Path("/home/mamut/all/programming/JEPA-RESEARCH/prereg/predictions-v1.csv")
rows = [r for r in csv.DictReader(PRED.open(encoding="utf-8")) if r["role"] == "primary"]
def centred_ranks(v):
    r = rankdata(v, method="average"); r = r - r.mean(); return r / np.sqrt((r * r).sum())
out = {}
for dom in ("ts", "audio", "tab"):
    rs = sorted((r for r in rows if r["domain"] == dom), key=lambda r: r["cell_id"])
    n = len(rs)
    ru = centred_ranks([float(r["unstable_count"]) for r in rs])
    rn = centred_ranks([float(r["n_modes"]) for r in rs])
    perms = np.array(list(itertools.permutations(range(n))), dtype=np.float64)  # d ranks, no ties
    pd = perms - perms.mean(axis=1, keepdims=True); pd /= np.sqrt((pd * pd).sum(axis=1, keepdims=True))
    rho_u, rho_n = pd @ ru, pd @ rn
    gap = rho_u - rho_n
    dgap = rho_u - np.abs(rho_n)
    out[dom] = {"n": n, "n_orderings": len(perms), "max_gap": float(gap.max()), "min_gap": float(gap.min()),
                "max_rhoU_minus_abs_rhoN": float(dgap.max())}
w = {"ts": 9, "audio": 6, "tab": 9}
out["pooled_max_gap_upper_bound"] = sum(w[d] * out[d]["max_gap"] for d in w) / 24
json.dump(out, sys.stdout, indent=1)
