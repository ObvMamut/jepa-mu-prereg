"""Compare oracle_out.json with the production fixture outputs, field by field.

Usage: python -I compare.py <prod mu-v1 dir> <oracle_out.json>
Prints a per-field summary over cells and every mismatch.
Rules: ints and bools and strings exact; floats rel 1e-9 (and whether %.12g strings agree);
lists elementwise with null positions exact; spectra also reported scale-relative.
"""

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

REL_TOL = 1e-9


def rel(a, b):
    if a == b:
        return 0.0
    d = max(abs(a), abs(b))
    return abs(a - b) / d if d else 0.0


def g12(v):
    return "%.12g" % v


class Acc:
    def __init__(self):
        self.n = 0
        self.max_rel = 0.0
        self.max_scale_rel = 0.0
        self.str_mismatch = 0
        self.exact_fail = []  # descriptions
        self.kind = set()


def walk(acc, path, a, b, scale=None, int_exact=False):
    """a = oracle value, b = production value."""
    acc.n += 1
    if a is None or b is None:
        if not (a is None and b is None):
            acc.exact_fail.append(f"{path}: oracle={a!r} prod={b!r}")
        acc.kind.add("null")
        return
    if isinstance(a, bool) or isinstance(b, bool):
        acc.kind.add("bool")
        if a is not b:
            acc.exact_fail.append(f"{path}: oracle={a!r} prod={b!r}")
        return
    if isinstance(a, str) or isinstance(b, str):
        acc.kind.add("str")
        if a != b:
            acc.exact_fail.append(f"{path}: oracle={a!r} prod={b!r}")
        return
    if isinstance(a, list) or isinstance(b, list):
        if not (isinstance(a, list) and isinstance(b, list)) or len(a) != len(b):
            acc.exact_fail.append(f"{path}: shape oracle={type(a)}/{_len(a)} prod={type(b)}/{_len(b)}")
            return
        acc.n -= 1
        sc = scale
        if sc is None and a and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in a):
            sc = max(abs(v) for v in a)
        for i, (x, y) in enumerate(zip(a, b)):
            walk(acc, f"{path}[{i}]", x, y, scale=sc, int_exact=int_exact)
        return
    if isinstance(a, dict) or isinstance(b, dict):
        acc.n -= 1
        ka, kb = set(a), set(b)
        if ka != kb:
            acc.exact_fail.append(f"{path}: keys oracle-only={sorted(ka - kb)} prod-only={sorted(kb - ka)}")
        for k in sorted(ka & kb):
            walk(acc, f"{path}.{k}", a[k], b[k], int_exact=int_exact)
        return
    # numbers
    if int_exact or (isinstance(b, int) and isinstance(a, int)):
        acc.kind.add("int")
        if a != b:
            acc.exact_fail.append(f"{path}: oracle={a!r} prod={b!r}")
        return
    acc.kind.add("float")
    a, b = float(a), float(b)
    if not (math.isfinite(a) and math.isfinite(b)):
        acc.exact_fail.append(f"{path}: non-finite oracle={a!r} prod={b!r}")
        return
    rr = rel(a, b)
    acc.max_rel = max(acc.max_rel, rr)
    if scale:
        acc.max_scale_rel = max(acc.max_scale_rel, abs(a - b) / scale)
    if g12(a) != g12(b):
        acc.str_mismatch += 1


def _len(v):
    try:
        return len(v)
    except TypeError:
        return None


# Fields whose values are integer counts (or means of integer counts): must be exact.
INT_FIELDS = {
    "counts_per_draw", "unstable_count", "unstable_count_min", "unstable_count_max",
    "unstable_count_eps_lo", "unstable_count_eps_hi", "unstable_count_eq",
    "r_tight_tilde", "r_tight_tilde_min", "r_tight_tilde_max", "n_excluded_pred",
    "n_valid_data", "n_excluded_data", "n_negative_c", "data_side_only", "pred_side_only",
    "n_modes", "n_excluded", "upstream_sorted_count", "upstream_sorted_total",
}


def main():
    prod_dir = Path(sys.argv[1])
    orc = json.loads(Path(sys.argv[2]).read_text())
    ocells = orc["cells"]
    pcells = {p.stem: json.loads(p.read_text()) for p in sorted((prod_dir / "cells").glob("*.json"))}
    print(f"cells: oracle {len(ocells)}, prod {len(pcells)}")
    print("oracle-only cells:", sorted(set(ocells) - set(pcells)))
    print("prod-only cells:", sorted(set(pcells) - set(ocells)))
    per_field = defaultdict(Acc)
    per_field_cells = defaultdict(list)
    missing = defaultdict(list)
    for cid in sorted(set(ocells) & set(pcells)):
        o, p = ocells[cid], pcells[cid]
        for k in sorted(set(o) | set(p)):
            if k not in o or k not in p:
                missing[k].append((cid, "oracle" if k in o else "prod"))
                continue
            acc = per_field[k]
            before = (len(acc.exact_fail), acc.str_mismatch, acc.max_rel)
            walk(acc, f"{cid}.{k}", o[k], p[k], int_exact=k in INT_FIELDS)
            per_field_cells[k].append(cid)
    print("\nfields present on one side only:")
    for k, v in sorted(missing.items()):
        sides = sorted({s for _, s in v})
        print(f"  {k}: only in {sides} on {len(v)} cells")
    print("\n| field | cells | values | kind | exact failures | %.12g mismatches | max rel diff | max scale-rel diff | status |")
    print("|---|---|---|---|---|---|---|---|---|")
    bad = []
    for k in sorted(per_field):
        a = per_field[k]
        ok = not a.exact_fail and a.max_rel <= REL_TOL
        st = "match" if ok else "MISMATCH"
        if not ok:
            bad.append(k)
        print(f"| `{k}` | {len(per_field_cells[k])} | {a.n} | {'/'.join(sorted(a.kind))} | {len(a.exact_fail)} | "
              f"{a.str_mismatch} | {a.max_rel:.3g} | {a.max_scale_rel:.3g} | {st} |")
    for k in bad:
        a = per_field[k]
        print(f"\n## {k}: {len(a.exact_fail)} exact failures, max rel {a.max_rel:.3g}")
        for line in a.exact_fail[:20]:
            print("   ", line)
    # run-level files
    for name in ("degeneracy_report", "smoke_pair"):
        p = json.loads((prod_dir / f"{name}.json").read_text())
        acc = Acc()
        walk(acc, name, orc[name], p)
        ok = not acc.exact_fail and acc.max_rel <= REL_TOL
        print(f"\n{name}.json: values {acc.n}, exact failures {len(acc.exact_fail)}, "
              f"%.12g mismatches {acc.str_mismatch}, max rel {acc.max_rel:.3g} -> {'match' if ok else 'MISMATCH'}")
        for line in acc.exact_fail[:20]:
            print("   ", line)
    # CSV is a pure projection of the production cell JSONs (07 §7)
    csvp = prod_dir.parent / "predictions-v1.csv"
    with csvp.open() as f:
        rows = list(csv.DictReader(f))
    nbad = 0
    for row in rows:
        cj = pcells[row["cell_id"]]
        for col, val in row.items():
            v = cj.get(col, "<absent>")
            if v is None:
                exp = ""
            elif isinstance(v, bool):
                exp = "true" if v else "false"
            elif isinstance(v, float):
                exp = g12(v)
            else:
                exp = str(v)
            if exp != val:
                nbad += 1
                if nbad <= 10:
                    print(f"  CSV {row['cell_id']}.{col}: csv={val!r} cell={exp!r}")
    print(f"\nCSV: {len(rows)} rows x {len(rows[0])} columns; cells differing from cell JSON: {nbad}")
    # CSV vs oracle for the oracle-covered columns
    nbad = 0
    ncmp = 0
    for row in rows:
        oc = ocells[row["cell_id"]]
        for col, val in row.items():
            if col not in oc:
                continue
            v = oc[col]
            ncmp += 1
            if v is None:
                same = val == ""
            elif isinstance(v, bool):
                same = val == ("true" if v else "false")
            elif isinstance(v, (int, float)):
                same = val != "" and (rel(float(val), float(v)) <= REL_TOL)
            else:
                same = val == str(v)
            if not same:
                nbad += 1
                if nbad <= 10:
                    print(f"  CSV-vs-oracle {row['cell_id']}.{col}: csv={val!r} oracle={v!r}")
    print(f"CSV vs oracle: {ncmp} values compared, {nbad} differ")


if __name__ == "__main__":
    main()
