"""Coverage proof for docs/paper/branch-map-v2.md (pure Python, stdlib only, reads no file).

It enumerates every combination of the verdict states that the scorecard's tree rows and the
paper's framing read, as the code at main 5b64eab produces them, and checks that:

  [1] each combination gets exactly one framing in each layer, and exactly one variant inside its
      framing; each domain gets exactly one chain clause;
  [2] exactly one of tree rows 3, 4, 5 holds, so "no row holds" is unreachable;
  [3] each framing co-occurs with the tree rows the map's table states;
  [4] every U1-U8, S-C1..S-C4, S-B3 (results-template report) and D1/D5 case is non-empty and lies inside
      the one framing (and, where the map says so, the one variant) it is assigned to;
  [5] the identities the map states hold: B3 anchored <=> row 1, B4 <=> row 2, B5 <=> row 6,
      B1 <=> row 3, B2 <=> row 4, B6 <=> row 5, B7 => B6.

The verdict logic is re-implemented, not imported (importing the scorecard pulls in torch); each
function cites the lines it copies. The enumeration is a SUPERSET of what is reachable: it ignores
numerical couplings between hypotheses (for example, H1's rho_dom and H4's rho(mu, d) are the same
number), so a map that covers it covers every reachable outcome.

Factorisation (why the loops are split). The layers read disjoint inputs:
  A (headline)          h1, h2, h5 (+ deciding controls), and the chain (for B1's variant)
  B (sign testability)  h2, the underpowered trigger, the realised-SE band
  C (chain)             the per-domain (L1, L2, mediation) triples and the anchor
  D (factorisation)     h3 (with h1, because H3's ordering clause needs H1 pass)
Rows 1-5 read A's and C's inputs; row 6 reads h3 only. So the full product is enumerated over A's
and C's inputs together, and B and D over their own inputs: a combination of the full product is
mapped exactly once per layer iff its projection is, and every case predicate reads one group only.
"""

from __future__ import annotations

import itertools
from collections import Counter, defaultdict

DOMAINS = ("ts", "audio", "tab")
LINK = ("holds", "fails", "indeterminate", "undefined")  # secondary.py:192 Link
MED = ("holds", "fails", "uninformative", "undefined")  # secondary.py:193 Mediation
H1S = ("pass", "falsified", "not_supported")  # confirm.py:137
H2S = ("pass", "falsified", "not_supported", "underpowered")  # confirm.py:138
# H5 (robustness.py:153) with deciding_controls (robustness.py:457-465) abstracted to
# (verdict, C6 among the deciders, any of C1-C5 among them); non-empty iff H5 != pass.
H5S = (
    ("pass", False, False),
    ("falsified", True, False), ("falsified", True, True), ("falsified", False, True),
    ("not_supported", True, False), ("not_supported", True, True), ("not_supported", False, True),
)
ANCHOR = ("ok", "not_ok", "not_evaluable")  # scorecard.py:497-522; "refused" stops the scorecard
# H3 (secondary.py:482-501, RD-B6). falsified_id: interaction_dominated (the ordering clause may
# hold too); falsified_order: the ordering clause alone, which needs H1 pass (secondary.py:494).
H3S = ("pass", "falsified_id", "falsified_order", "not_estimable", "not_supported")
# H2's underpowered trigger (confirm.py:398-401): < 12 resolvable, < 2 scored domains, or both.
UPW = ("resolvable", "scored", "both")
SE = ("above_plan", "within_plan")  # median delta_se over complete cells > 1.5 points, or not


# ------------------------------------------------------------- code logic (re-implemented)

def localizing(l1: str, l2: str) -> str | None:
    """secondary.py:769-776 (RD-B7: scoping read first)."""
    if l1 == "fails":
        return "scoping_null"
    if l1 == "holds" and l2 == "fails":
        return "mechanism_null"
    return None


def h4_verdict(chain) -> str:
    """secondary.py:786-796 (RD-B7: pass first, and it does not read L2)."""
    if all(l1 == "holds" for l1, _, _ in chain) and all(m in ("holds", "uninformative") for _, _, m in chain):
        return "pass"
    locs = [localizing(l1, l2) for l1, l2, _ in chain]
    if "scoping_null" in locs:
        return "scoping_null"
    if "mechanism_null" in locs:
        return "mechanism_null"
    return "not_supported"


def tree_rows(h1, h2, h5, anchor, chain, h3=None) -> frozenset[int]:
    """scorecard.py:548-562 (RD-B10). Row 6 is added only when h3 is given."""
    locs = [localizing(l1, l2) for l1, l2, _ in chain]
    h12 = h1 == "pass" and h2 == "pass"
    holds = (
        "scoping_null" in locs and anchor == "ok",
        "mechanism_null" in locs,
        h12 and h5 == "pass",
        h12 and h5 != "pass",
        not h12,
        h3 == "falsified_id",
    )
    return frozenset(i + 1 for i, ok in enumerate(holds) if ok)


# ------------------------------------------------------------- the map (branch-map-v2 §3)

def chain_held(chain) -> bool:
    """Every domain: L1 holds, L2 holds, mediation holds or is uninformative."""
    return all(l1 == "holds" and l2 == "holds" and m in ("holds", "uninformative") for l1, l2, m in chain)


def layer_a(h1, h2, h5):
    """Headline framings: the code's tree trio, one framing per row."""
    both = h1 == "pass" and h2 == "pass"
    return {"B1": both and h5 == "pass", "B2": both and h5 != "pass", "B6": not both}


def variant_a(framing, h1, h2, h5, c6, chain) -> dict[str, bool]:
    if framing == "B1":
        return {"B1-held": chain_held(chain), "B1-open": not chain_held(chain)}
    if framing == "B2":
        parity = h5 == "falsified" and c6
        return {"B2-C6": parity, "B2-other": not parity}
    return {"B6-rank": h1 == "pass" and h2 != "pass", "B6-sign": h2 == "pass" and h1 != "pass",
            "B6-neither": h1 != "pass" and h2 != "pass"}


def layer_b(h2, upw, se):
    return {
        "B7-noise": h2 == "underpowered" and upw in ("resolvable", "both") and se == "above_plan",
        "B7-size": h2 == "underpowered" and upw in ("resolvable", "both") and se == "within_plan",
        "B7-scoring": h2 == "underpowered" and upw == "scored",
        "tested": h2 != "underpowered",
    }


def clause(l1, l2, med, anchor) -> dict[str, bool]:
    """The per-domain chain clause (exactly one per domain)."""
    return {
        "B3-anchored": l1 == "fails" and anchor == "ok",
        "B3-unanchored": l1 == "fails" and anchor != "ok",
        "B4": l1 == "holds" and l2 == "fails",
        "B0": (l1 in ("indeterminate", "undefined"))
        or (l1 == "holds" and l2 != "fails" and (l2 != "holds" or med in ("fails", "undefined"))),
        "HELD": l1 == "holds" and l2 == "holds" and med in ("holds", "uninformative"),
    }


def layer_d(h3):
    return {"B9": h3 == "pass", "B5": h3 == "falsified_id",
            "B8": h3 in ("falsified_order", "not_estimable", "not_supported")}


def one(d: dict[str, bool], fail: Counter, what: str) -> str:
    hits = [k for k, v in d.items() if v]
    if len(hits) != 1:
        fail[what] += 1
    return hits[0] if hits else "(none)"


# ------------------------------------------------------------- the reports' cases
# name -> (layer, framing it must lie in, variant it must lie in or None)
CASES = {
    "U1": ("A", "B2", "B2-other"), "U2": ("A", "B2", "B2-other"), "U3": ("C", "C-LOCAL", "B0"),
    "U4": ("C", "C-LOCAL", None), "U5": ("A", "B6", "B6-neither"), "U6": ("D", "B8", None),
    "U7": ("B", "B7", "not B7-noise"), "U8": ("C", "C-LOCAL", "B3+B4"),
    "S-C1": ("A", "B1", "B1-open"), "S-C2": ("C", "C-LOCAL", "B4"), "S-C3": ("A", "B6", "B6-rank"),
    "S-C4": ("C", "C-LOCAL", "B3"), "S-B3": ("A", "B2", "B2-other"),
    "D1": ("C", "C-LOCAL", "B3-unanchored"), "D5": ("A", "B6", "B6-rank"),
}


def main() -> None:
    fail = Counter()
    hits = Counter()
    bad = Counter()
    rows_by = defaultdict(set)
    counts = Counter()

    def check(name, framing, variant_ok):
        hits[name] += 1
        if framing != CASES[name][1] or not variant_ok:
            bad[name] += 1

    # ---- per-domain reduction: 64 raw states -> classes that every predicate reads identically
    def dclass(l1, l2, med):
        return (l1, l2 if l2 in ("holds", "fails") else "open", "ok" if med in ("holds", "uninformative") else "notok")

    rep, weight = {}, Counter()
    for raw in itertools.product(LINK, LINK, MED):
        c = dclass(*raw)
        sig = (localizing(raw[0], raw[1]), tuple(tuple(sorted(clause(*raw, a).items())) for a in ANCHOR),
               raw[0] == "holds" and raw[1] == "holds" and raw[2] in ("holds", "uninformative"))
        if c in rep and rep[c][1] != sig:
            fail["per-domain reduction not exact"] += 1
        rep.setdefault(c, (raw, sig))
        weight[c] += 1
    reps = [v[0] for v in rep.values()]
    chains = []
    for combo in itertools.combinations_with_replacement(range(len(reps)), 3):
        w = len(set(itertools.permutations(combo)))
        for i in combo:
            w *= weight[dclass(*reps[i])]
        chains.append((tuple(reps[i] for i in combo), w))
    assert sum(w for _, w in chains) == 64 ** 3
    print(f"per-domain states: 64 raw -> {len(reps)} classes; reduction exact: "
          f"{fail['per-domain reduction not exact'] == 0}")
    print(f"chains: {len(chains):,} multisets of 3 classes = {sum(w for _, w in chains):,} ordered raw "
          "triples (every predicate reads the domains through any/all, so order is irrelevant)")

    # ---- group 1: headline (A) x chain (C) x anchor, with rows 1-5
    n1 = 0
    for chain, _ in chains:
        l1s = {l1 for l1, _, _ in chain}
        locs = [localizing(l1, l2) for l1, l2, _ in chain]
        held = chain_held(chain)
        for anchor in ANCHOR:
            cls = [one(clause(*d, anchor), fail, "clause not exactly one") for d in chain]
            cset = set(cls)
            c_fr = "C-HELD" if cset == {"HELD"} else "C-LOCAL"
            if (c_fr == "C-HELD") != held:
                fail["C-HELD != chain_held"] += 1
            for h1, h2, (h5, c6, cpu) in itertools.product(H1S, H2S, H5S):
                n1 += 1
                rows = tree_rows(h1, h2, h5, anchor, chain)
                a_fr = one(layer_a(h1, h2, h5), fail, "layer A not exactly one")
                a_var = one(variant_a(a_fr, h1, h2, h5, c6, chain), fail, "variant A not exactly one")
                if len(rows & {3, 4, 5}) != 1:
                    fail["not exactly one of rows 3/4/5"] += 1
                for fr, row in (("B1", 3), ("B2", 4), ("B6", 5)):
                    if (a_fr == fr) != (row in rows):
                        fail[f"{fr} <=> row {row}"] += 1
                if (1 in rows) != ("B3-anchored" in cset):
                    fail["B3 anchored <=> row 1"] += 1
                if (2 in rows) != ("B4" in cset):
                    fail["B4 <=> row 2"] += 1
                if c_fr == "C-HELD" and rows & {1, 2}:
                    fail["chain held but row 1 or 2"] += 1
                key = tuple(sorted(rows))
                for fr in (a_fr, a_var, c_fr):
                    rows_by[fr].add(key)
                for c in cset:
                    rows_by["clause " + c].add(key)
                counts[a_var] += 1
                both = h1 == "pass" and h2 == "pass"
                lhe = all(l1 == "holds" and l2 == "holds" for l1, l2, _ in chain)
                if both and lhe and h5 == "falsified" and not c6:
                    check("U1", a_fr, a_var == "B2-other")
                if both and lhe and h5 == "not_supported":
                    check("U2", a_fr, a_var == "B2-other")
                if l1s & {"indeterminate", "undefined"} and "fails" not in l1s:
                    check("U3", c_fr, "B0" in cset)
                if (h1 == "pass" or h2 == "pass") and ("fails" in l1s or "mechanism_null" in locs):
                    check("U4", c_fr, True)
                if lhe and h1 in ("falsified", "not_supported") and h2 in ("falsified", "not_supported"):
                    check("U5", a_fr, a_var == "B6-neither")
                if "fails" in l1s and any(l1 == "holds" and l2 == "fails" for l1, l2, _ in chain):
                    check("U8", c_fr, {"B4"} <= cset and cset & {"B3-anchored", "B3-unanchored"})
                if 3 in rows and (1 in rows or 2 in rows):
                    check("S-C1", a_fr, a_var == "B1-open")
                if 2 in rows and l1s & {"fails", "indeterminate", "undefined"}:
                    check("S-C2", c_fr, "B4" in cset)
                if h1 == "pass" and h2 != "pass" and h5 != "pass":
                    check("S-C3", a_fr, a_var == "B6-rank")
                if "fails" in l1s:
                    check("S-C4", c_fr, bool(cset & {"B3-anchored", "B3-unanchored"}))
                if 4 in rows and not (h5 == "falsified" and c6):
                    check("S-B3", a_fr, a_var == "B2-other")
                if "fails" in l1s and anchor != "ok":
                    check("D1", c_fr, "B3-unanchored" in cset)
                if h1 == "pass" and h2 != "pass" and h5 != "pass" and c6:
                    check("D5", a_fr, a_var == "B6-rank")

    # ---- group 2: sign testability (B)
    n2 = 0
    for h2 in H2S:
        for upw in (UPW if h2 == "underpowered" else ("none",)):
            for se in SE:
                n2 += 1
                b = one(layer_b(h2, upw, se), fail, "layer B not exactly one")
                fr = "B7" if b.startswith("B7") else b
                counts[b] += 1
                # B7 => B6: H2 underpowered means H2 != pass, so row 5 / B6 holds whatever H1 is.
                if fr == "B7" and any(layer_a(h1, h2, "pass")["B6"] is False for h1 in H1S):
                    fail["B7 without B6"] += 1
                if h2 == "underpowered" and se == "within_plan":
                    check("U7", fr, b != "B7-noise")

    # ---- group 3: factorisation (D), with row 6
    n3 = 0
    for h1, h3 in itertools.product(H1S, H3S):
        if h3 == "falsified_order" and h1 != "pass":
            continue  # unreachable: H3's ordering clause needs H1 pass (secondary.py:494)
        n3 += 1
        d = one(layer_d(h3), fail, "layer D not exactly one")
        counts[d] += 1
        row6 = 6 in tree_rows(h1, "pass", "pass", "ok", (("holds", "holds", "holds"),) * 3, h3)
        if (d == "B5") != row6:
            fail["B5 <=> row 6"] += 1
        rows_by[d].add((6,) if row6 else ())
        if h3 in ("falsified_order", "not_supported", "not_estimable"):
            check("U6", d, True)

    total = n1 * n2 * n3
    print(f"group sizes: headline x chain {n1:,}; sign testability {n2}; factorisation {n3}")
    print(f"full product covered: {total:,} combinations of classes")

    print("\n[1] exactly-one checks (violations, must all be 0):")
    for k in ("layer A not exactly one", "variant A not exactly one", "layer B not exactly one",
              "layer D not exactly one", "clause not exactly one", "C-HELD != chain_held"):
        print(f"    {k}: {fail[k]}")
    print("\n[2] tree trio (violations, must be 0):")
    print(f"    not exactly one of rows 3/4/5: {fail['not exactly one of rows 3/4/5']}")
    print("\n[3] framing -> tree rows that always / sometimes co-occur:")
    for fr in ("B1", "B1-held", "B1-open", "B2", "B2-C6", "B2-other", "B6", "B6-rank", "B6-sign",
               "B6-neither", "C-HELD", "C-LOCAL", "clause B3-anchored", "clause B3-unanchored",
               "clause B4", "clause B0", "clause HELD", "B9", "B5", "B8"):
        sets = rows_by[fr]
        always = sorted(set.intersection(*(set(t) for t in sets))) if sets else []
        ever = sorted({r for t in sets for r in t})
        print(f"    {fr:21s} always {str(always):9s} sometimes {str(sorted(set(ever) - set(always)))}")
    print("\n[4] report cases: combinations hit, and hits outside the assigned framing/variant:")
    for name, (layer, fr, var) in CASES.items():
        print(f"    {name:7s} layer {layer} -> {fr:8s} {str(var or ''):16s} hits {hits[name]:>8,}  "
              f"outside {bad[name]}")
    print("\n[5] identities (violations, must be 0):")
    for k in ("B1 <=> row 3", "B2 <=> row 4", "B6 <=> row 5", "B3 anchored <=> row 1", "B4 <=> row 2",
              "B5 <=> row 6", "chain held but row 1 or 2", "B7 without B6"):
        print(f"    {k}: {fail[k]}")
    print("\nvariant counts (headline x chain group; B and D groups):")
    print("    " + ", ".join(f"{k} {v:,}" for k, v in sorted(counts.items())))
    ok = not any(fail.values()) and not any(bad.values()) and all(hits[k] > 0 for k in CASES)
    print(f"\nRESULT: {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
