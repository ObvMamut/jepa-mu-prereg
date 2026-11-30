"""W1: per-domain bound table from bench_fractions{,_ecore}.csv (no torch, no data)."""

import csv
from pathlib import Path

OUT = Path(__file__).resolve().parent
TAIL_MS = 4.0  # assumed max GPU optimizer+EMA tail still pending when masks start (estimate)


def load(tag):
    rows = list(csv.DictReader(open(OUT / f"bench_fractions{tag}.csv")))
    return {(r["slug"], r["backbone"], r["stat"]): r for r in rows}


base, ecore = load(""), load("_ecore")
slugs = []
for k in base:
    if k[0] not in slugs:
        slugs.append(k[0])

print("| Domain | M med (ms) | M p90 (ms) | P step (ms), b1/b2/b3 | share of P step, med (max bb) "
      "| share, p90 | cap_S inflation (upper) | lower est. (overlap 4 ms) | E-core stress share |")
print("|---|---|---|---|---|---|---|---|---|")
for s in slugs:
    bbs = [bb for bb in ("b1", "b2", "b3") if (s, bb, "median") in base]
    med = {bb: base[(s, bb, "median")] for bb in bbs}
    p90 = {bb: base[(s, bb, "p90")] for bb in bbs}
    worst = max(bbs, key=lambda bb: float(med[bb]["share_of_P_step_pct"]))
    m = float(med[worst]["mask_ms"])
    step = float(med[worst]["step_P_ms"])
    lo = 100 * max(0.0, m - TAIL_MS) / step
    e = ecore[(s, worst, "median")]
    steps = "/".join(f"{float(med[bb]['step_P_ms']):.0f}" if bb in med else "—"
                     for bb in ("b1", "b2", "b3"))
    print(f"| {s} | {m:.2f} | {float(p90[worst]['mask_ms']):.2f} | {steps} | "
          f"{float(med[worst]['share_of_P_step_pct']):.2f} % ({worst}) | "
          f"{float(p90[worst]['share_of_P_step_pct']):.2f} % | "
          f"{float(med[worst]['cap_S_inflation_pct']):.2f} % | {lo:.2f} % | "
          f"{float(e['share_of_P_step_pct']):.1f} % |")
