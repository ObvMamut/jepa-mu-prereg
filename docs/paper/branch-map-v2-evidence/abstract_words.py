"""Word budget of every abstract assembly (stdlib only; reads abstract.md, no results)."""
import itertools, re, sys

path = sys.argv[1]
blocks, cur = {}, None
for line in open(path, encoding="utf-8"):
    if line.startswith("## Shared opening"): cur = "opening"
    elif line.startswith("## The confirmatory sentence"): cur = "confirmatory"
    elif line.startswith("## The release sentence"): cur = "release"
    elif line.startswith("## "): cur = None
    m = re.match(r"^<!-- (B[^>]*?) -->", line)
    if m: cur = m.group(1)
    if line.startswith(">") and cur:
        blocks[cur] = blocks.get(cur, 0) + len(line[1:].split())

def key(prefix):
    ks = [k for k in blocks if k == prefix] or [k for k in blocks if k.startswith(prefix)]
    assert len(ks) == 1, (prefix, ks); return ks[0]

W = {name: blocks[key(p)] for name, p in {
    "opening": "opening", "conf": "confirmatory", "release": "release",
    "B1": "B1", "B1-held": "B1, if both", "B1-open": "B1, if the mediator",
    "B2": "B2", "B2-C6": "B2, if", "B6": "B6",
    "B6-rank": "B6, if H1", "B6-sign": "B6, if H2", "B6-nh": "B6, if neither",
    "B7": "B7", "B7-exc": "B7, if fewer than 12 cells resolved and realised standard errors exceeded",
    "B7-win": "B7, if fewer than 12 cells resolved and realised standard errors stayed",
    "B3": "B3", "B4": "B4", "B0": "B0", "chain": "B3, B4, B0",
    "B9": "B9", "B5": "B5", "B8": "B8"}.items()}
SHORT_RELEASE = len("We release the grid with every seed.".split())

heads = {  # name: (blocks, B7 possible, chain rule)
    "B1 held": (["B1", "B1-held"], False, "none"),
    "B1 open": (["B1", "B1-open"], False, "nonempty"),
    "B2": (["B2"], False, "any"), "B2 + C6": (["B2", "B2-C6"], False, "any"),
    "B6 rank": (["B6", "B6-rank"], True, "any"), "B6 sign": (["B6", "B6-sign"], False, "any"),
    "B6 neither": (["B6"], True, "nonempty"), "B6 neither, held": (["B6", "B6-nh"], True, "none"),
}
chains = [c for r in range(4) for c in itertools.combinations(["B3", "B4", "B0"], r)]
rows, worst_after = [], 0
for h, (hb, b7ok, rule) in heads.items():
    raw_max = fit_max = 0; steps_used = set(); n = 0
    for b7 in ([None, "B7", "B7-exc", "B7-win"] if b7ok else [None]):
        for ch in chains:
            if rule == "none" and ch: continue
            if rule == "nonempty" and not ch: continue
            for d in ["B9", "B5", "B8"]:
                n += 1
                parts = ["opening", "conf", *hb, "release", *ch, d]
                if b7: parts += ["B7"] + ([b7] if b7 != "B7" else [])
                total = sum(W[p] for p in parts); raw_max = max(raw_max, total)
                step = ""
                if total > 250:  # (a)
                    parts = [p for p in parts if p not in ("B8", "B7-exc", "B7-win")]; step = "a"
                    total = sum(W[p] for p in parts)
                if total > 250 and len(ch) >= 2:  # (b)
                    parts = [p for p in parts if p not in ("B3", "B4", "B0")] + ["chain"]; step = "ab"
                    total = sum(W[p] for p in parts)
                if total > 250:  # (c)
                    total = total - W["release"] + SHORT_RELEASE; step += "c"
                steps_used.add(step or "-"); fit_max = max(fit_max, total)
    worst_after = max(worst_after, fit_max)
    rows.append((h, n, sum(W[p] for p in ["opening", "conf", *hb, "release"]), raw_max, fit_max, ",".join(sorted(steps_used))))
print("block words:", ", ".join(f"{k} {v}" for k, v in W.items()))
print("| Headline | Assemblies | Smallest (no chain, B7 or H3 block) | Largest as written | Largest after the overflow steps | Steps needed |")
print("|---|---|---|---|---|---|")
for r in rows: print("| %s | %d | %d | %d | %d | %s |" % r)
print("worst assembly after the overflow steps:", worst_after, "->", "FITS" if worst_after <= 250 else "OVER")
