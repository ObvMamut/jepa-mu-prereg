import json
import sys

t1 = json.load(open(sys.argv[1]))
t2 = {r["name"]: r for r in json.load(open(sys.argv[2]))}
rows = []
for k in t1["mu_draws"]:
    e = t1["mu_draws"][k]
    exact = e["context_equal"] and e["target_equal"]
    r = t2[k]
    pmin = min(v[0] for v in r["tests"].values())
    worst = min(r["tests"].items(), key=lambda kv: kv[1][0])[0]
    ninv = sum(1 for v in r["invariants"].values())
    rows.append((k, r["kind"], "bit-exact" if exact else "stream differs", r["n_big"], len(r["tests"]),
                 f"{pmin:.3g}", worst, len(r["fails"]), ninv, len(r["inv_fails"]),
                 r["info"].get("p_tgt_pinned"), t1["p_tgt"][k]["oracle"]))
print("| slug | kind | tier 1 (rng 12345, 1,024) | n per side | tests | min p | test with min p | fails | invariants | violated | p_tgt pinned (prod) | p_tgt pinned (oracle) |")
print("|" + "---|" * 12)
for r in rows:
    print("| " + " | ".join(str(x) for x in r) + " |")
print()
for k, r in t2.items():
    if r["fails"] or r["inv_fails"]:
        print("FAIL", k, r["fails"], r["inv_fails"])
