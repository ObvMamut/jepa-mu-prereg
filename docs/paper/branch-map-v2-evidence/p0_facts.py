"""Re-derive two P0 facts (r2 W2, W4) from prereg/predictions-v1.csv only (filed before training).
No result file is read. Stdlib only."""
import csv, math, sys
from collections import defaultdict

path = sys.argv[1]
rows = [r for r in csv.DictReader(open(path, newline="", encoding="utf-8")) if r["role"] == "primary"]
assert len(rows) == 24, len(rows)

def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r

def pearson(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den

def spearman(a, b):
    return pearson(ranks(a), ranks(b))

by_dom = defaultdict(list)
for r in rows:
    by_dom[r["domain"]].append(r)

print("W2: within-domain Spearman(|U| = unstable_count, f = frac_unstable), primary rows")
for d in ("ts", "audio", "tab"):
    rs = by_dom[d]
    u = [float(r["unstable_count"]) for r in rs]
    f = [float(r["frac_unstable"]) for r in rs]
    print(f"  {d:5s} n={len(rs)}  rho={spearman(u, f):.3f}")

print("W4: two-way (dataset x backbone) decomposition of log |U|, shares of total SS")
for d in ("ts", "audio", "tab"):
    rs = by_dom[d]
    ds = sorted({r["dataset"] for r in rs}); bs = sorted({r["backbone"] for r in rs})
    y = {(r["dataset"], r["backbone"]): math.log(float(r["unstable_count"])) for r in rs}
    g = sum(y.values()) / len(y)
    dm = {a: sum(y[(a, b)] for b in bs) / len(bs) for a in ds}
    bm = {b: sum(y[(a, b)] for a in ds) / len(ds) for b in bs}
    ss_d = len(bs) * sum((dm[a] - g) ** 2 for a in ds)
    ss_b = len(ds) * sum((bm[b] - g) ** 2 for b in bs)
    ss_i = sum((y[(a, b)] - dm[a] - bm[b] + g) ** 2 for a in ds for b in bs)
    tot = ss_d + ss_b + ss_i
    print(f"  {d:5s} dataset={ss_d/tot:.5f} backbone={ss_b/tot:.5f} interaction={ss_i/tot:.6f} ({100*ss_i/tot:.4f} %)")
