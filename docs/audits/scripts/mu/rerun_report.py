"""Re-run on the extended fixture (a2216a5): per-column max rel / abs differences, oracle vs the
golden CSV and vs production's cell JSONs, plus explicit checks of the five new paths.

Usage: python -I rerun_report.py <prod mu-v1 dir> <oracle_out.json> <golden csv>
Reads only: the oracle output, production's output files and the golden CSV (no jepa_mu import).
"""

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

prod_dir, orc_path, golden = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
orc = json.loads(orc_path.read_text())
oc = orc["cells"]
pc = {p.stem: json.loads(p.read_text()) for p in sorted((prod_dir / "cells").glob("*.json"))}


def g12(v):
    return "%.12g" % v


def leaves(v, path=""):
    if isinstance(v, dict):
        for k in sorted(v):
            yield from leaves(v[k], f"{path}.{k}")
    elif isinstance(v, list):
        for i, x in enumerate(v):
            yield from leaves(x, f"{path}[{i}]")
    else:
        yield path, v


class Col:
    def __init__(self):
        self.n = 0
        self.nfloat = 0
        self.max_rel = 0.0
        self.max_abs = 0.0
        self.bad = []


def cmp(col, path, a, b):
    """a = oracle (unrounded), b = reference (production JSON or CSV value)."""
    col.n += 1
    if a is None or b is None or isinstance(a, (bool, str)) or isinstance(b, (bool, str)):
        if a != b:
            col.bad.append(f"{path}: oracle={a!r} ref={b!r}")
        return
    if isinstance(a, int) and isinstance(b, int):
        if a != b:
            col.bad.append(f"{path}: oracle={a!r} ref={b!r}")
        return
    a, b = float(a), float(b)
    col.nfloat += 1
    d = abs(a - b)
    col.max_abs = max(col.max_abs, d)
    m = max(abs(a), abs(b))
    if m:
        col.max_rel = max(col.max_rel, d / m)
    if g12(a) != g12(b):
        col.bad.append(f"{path}: %.12g oracle={g12(a)} ref={g12(b)}")


# ---- 1. oracle vs the golden CSV, per column
with golden.open() as f:
    rows = list(csv.DictReader(f))
cols = list(rows[0])
csv_cols = defaultdict(Col)
not_in_oracle = set()
for row in rows:
    o = oc[row["cell_id"]]
    for c in cols:
        if c not in o:
            not_in_oracle.add(c)
            continue
        v, s = o[c], row[c]
        ref = None if s == "" else ("true" == s if s in ("true", "false") else s)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and ref is not None:
            ref = int(ref) if isinstance(v, int) and ref.lstrip("-").isdigit() else float(ref)
        if isinstance(v, str):
            ref = s
        cmp(csv_cols[c], f"{row['cell_id']}.{c}", v, ref)
        # exact string identity at %.12g, the CSV's own format
        if isinstance(v, float) and s != g12(v):
            csv_cols[c].bad.append(f"{row['cell_id']}.{c}: csv={s} oracle %.12g={g12(v)}")

print(f"## Oracle vs golden CSV ({golden.name}): {len(rows)} rows x {len(cols)} columns")
print(f"columns the oracle does not compute: {sorted(not_in_oracle)}")
print("| column | values | max rel | max abs | mismatches |")
print("|---|---|---|---|---|")
tot = 0
for c in cols:
    if c in not_in_oracle:
        continue
    k = csv_cols[c]
    tot += k.n
    print(f"| `{c}` | {k.n} | {k.max_rel:.3g} | {k.max_abs:.3g} | {len(k.bad)} |")
print(f"total CSV values compared: {tot}; mismatches: {sum(len(k.bad) for k in csv_cols.values())}")
for k in csv_cols.values():
    for line in k.bad[:5]:
        print("   ", line)

# ---- 2. oracle vs production cell JSONs, per field (max abs added to compare.py's table)
fields = defaultdict(Col)
for cid in sorted(oc):
    o, p = oc[cid], pc[cid]
    for k in sorted(set(o) & set(p)):
        for (pa, a), (pb, b) in zip(leaves(o[k]), leaves(p[k])):
            assert pa == pb
            cmp(fields[k], f"{cid}.{k}{pa}", a, b)
print("\n## Oracle vs production cell JSONs, per field")
print("| field | values | of which float | max rel | max abs | mismatches |")
print("|---|---|---|---|---|---|")
tot = 0
for k in sorted(fields):
    c = fields[k]
    tot += c.n
    print(f"| `{k}` | {c.n} | {c.nfloat} | {c.max_rel:.3g} | {c.max_abs:.3g} | {len(c.bad)} |")
print(f"total cell values: {tot}; mismatches: {sum(len(c.bad) for c in fields.values())}")
for c in fields.values():
    for line in c.bad[:5]:
        print("   ", line)

# ---- 3. run-level files
for name in ("degeneracy_report", "smoke_pair"):
    p = json.loads((prod_dir / f"{name}.json").read_text())
    c = Col()
    la, lb = dict(leaves(orc[name])), dict(leaves(p))
    assert set(la) == set(lb), sorted(set(la) ^ set(lb))
    for path in sorted(la):
        cmp(c, path, la[path], lb[path])
    print(f"\n{name}.json: values {c.n}, max rel {c.max_rel:.3g}, max abs {c.max_abs:.3g}, mismatches {len(c.bad)}")
    for line in c.bad[:5]:
        print("   ", line)

# ---- 4. the five new paths
print("\n## New paths")
# (i) boundary
for cid in sorted(oc):
    o, p = oc[cid], pc[cid]
    if o["unstable_count_eps_lo"] != o["unstable_count_eps_hi"] or p["unstable_count_eps_lo"] != p["unstable_count_eps_hi"]:
        r = o["r_modes"]
        near = []
        for i, row in enumerate(o["t_modes_per_draw"]):
            for l, t in enumerate(row):
                if t is None:
                    continue
                for k, rk in enumerate(r):
                    prod = rk * t
                    if abs(prod - 1.0) <= 1e-6:
                        near.append((i, k, l, prod, prod > 1.0))
        print(f"boundary {cid}: oracle count/eps_lo/eps_hi = {o['unstable_count']}/"
              f"{o['unstable_count_eps_lo']}/{o['unstable_count_eps_hi']}; prod = {p['unstable_count']}/"
              f"{p['unstable_count_eps_lo']}/{p['unstable_count_eps_hi']}; counts_per_draw equal: "
              f"{o['counts_per_draw'] == p['counts_per_draw']}")
        for i, k, l, pr, above in near:
            print(f"   pair within 1e-6: draw {i}, k={k}, l={l}: fl(r*t) - 1 = {pr - 1.0:.3e} "
                  f"({(pr - 1.0) / 2**-52:.2f} ulp of 1), counted {'above' if above else 'not above'} 1")
# (ii) c < 0
for cid in sorted(oc):
    o, p = oc[cid], pc[cid]
    if o["n_negative_c"] or p["n_negative_c"]:
        print(f"c<0 {cid}: n_negative_c oracle {o['n_negative_c']} prod {p['n_negative_c']}; "
              f"n_valid_data {o['n_valid_data']}/{p['n_valid_data']}; r_modes equal at %.12g: "
              f"{[g12(v) for v in o['r_modes']] == [g12(v) for v in p['r_modes']]}")
# (iii) multiblock: the cells whose p_tgt is not k/T for the mask's fixed count
for cid in sorted(oc):
    if cid.startswith("fxaua__"):
        o, p = oc[cid], pc[cid]
        print(f"multiblock {cid}: p_tgt oracle {o['p_tgt']!r} prod {p['p_tgt']}; mask_moments_sha256 "
              f"equal {o['mask_moments_sha256'] == p['mask_moments_sha256']}; mu_subsample_sha256 equal "
              f"{o['mu_subsample_sha256'] == p['mu_subsample_sha256']}; frac_unstable {g12(o['frac_unstable'])} / {p['frac_unstable']}")
# (iv) smoke pair
so, sp = orc["smoke_pair"], json.loads((prod_dir / "smoke_pair.json").read_text())
print("smoke grid (oracle class / prod class):")
for a, b in zip(so["grid"], sp["grid"]):
    print(f"   {a['slug']:10s} g={a['gain']:<12g} {a['class']:8s} / {b['class']:8s} "
          f"min/max {a['unstable_count_min']}/{a['unstable_count_max']}")
print(f"pair oracle {so['pair']} / prod {sp['pair']}; escalation {so['escalation']} / {sp['escalation']}")
print(f"mask_grid_readout oracle {so['mask_grid_readout']} / prod {sp['mask_grid_readout']}")
# (v) θ*
theta = orc["theta"]
for d in sorted(theta):
    vals = sorted(oc[c]["frac_unstable"] for c in oc if oc[c]["role"] == "primary" and oc[c]["domain"] == d)
    pv = {pc[c]["theta_star_domain"] for c in pc if pc[c]["domain"] == d}
    print(f"theta* {d}: n = {len(vals)}, oracle median {theta[d]!r}, prod field {sorted(pv)}; "
          f"middle value(s) {[g12(v) for v in vals[(len(vals) - 1) // 2: len(vals) // 2 + 1]]}")
ties = [c for c in oc if oc[c]["theta_star_domain"] is not None and oc[c]["frac_unstable"] == oc[c]["theta_star_domain"]]
print(f"cells whose frac_unstable equals its theta* exactly (>= decides them): {sorted(ties)}")
