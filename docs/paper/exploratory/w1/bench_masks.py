"""W1: CPU micro-benchmark of Arm P's per-step mask call, jepa_mu.train.data.mask_indices.

This is exactly what JepaArm.train_step (src/jepa_mu/train/jepa.py:238) runs inside the GPU-s
bracket: one call with n = 256 (the batch; masks are drawn before any micro-batch split, A20).
CPU only, single-threaded. Writes w1/bench_masks.csv and w1/bench_fractions.csv next to itself.

Timing reference: results/throughput_ref.csv only (img/s per slot, backbone, arm, micro_batch);
step_s = 256 / img_per_s.
"""

from __future__ import annotations

import csv
import os
import statistics
import sys
import time
from pathlib import Path

assert os.environ.get("CUDA_VISIBLE_DEVICES", None) == "", "run with CUDA_VISIBLE_DEVICES="

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)

from jepa_mu.data.masks import MASK_SPECS  # noqa: E402
from jepa_mu.train.data import BATCH, mask_indices  # noqa: E402

MAIN = Path("/home/mamut/all/programming/JEPA-RESEARCH")
OUT = Path(__file__).resolve().parent
SLUGS = ["forda", "elecdev", "pendigits", "audiomnist", "sc35", "adult", "helena", "jannis",
         "cifar100"]
WARMUP = 5
N_CALLS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
TAG = sys.argv[2] if len(sys.argv) > 2 else ""


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def bench(slug: str, seed: int) -> dict:
    spec = MASK_SPECS[slug]
    rng = np.random.default_rng(seed)
    for _ in range(WARMUP):
        mask_indices(spec, rng, BATCH)
    wall, cpu = [], []
    idx_bytes = 0
    for _ in range(N_CALLS):
        c0, w0 = time.thread_time_ns(), time.perf_counter_ns()
        idx = mask_indices(spec, rng, BATCH)
        w1, c1 = time.perf_counter_ns(), time.thread_time_ns()
        wall.append((w1 - w0) / 1e6)
        cpu.append((c1 - c0) / 1e6)
        idx_bytes = max(idx_bytes, sum(t.numel() * t.element_size() for t in (idx.ctx, *idx.tgt)))
    return {
        "slug": slug,
        "kind": spec.kind,
        "n_tokens": spec.n_tokens,
        "n_calls": N_CALLS,
        "wall_ms_median": statistics.median(wall),
        "wall_ms_mean": statistics.fmean(wall),
        "wall_ms_p90": q(wall, 0.90),
        "wall_ms_max": max(wall),
        "cpu_ms_median": statistics.median(cpu),
        "cpu_ms_mean": statistics.fmean(cpu),
        "cpu_ms_p90": q(cpu, 0.90),
        "idx_bytes_max": idx_bytes,
    }


def main() -> None:
    assert not torch.cuda.is_initialized()
    rows = [bench(s, 1000 + i) for i, s in enumerate(SLUGS)]
    assert not torch.cuda.is_initialized()
    with open(OUT / f"bench_masks{TAG}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    ref = list(csv.DictReader(open(MAIN / "results/throughput_ref.csv", newline="")))
    by = {(r["slot"], r["backbone"], r["arm"], int(r["micro_batch"])): r for r in ref}
    frac_rows = []
    for r in rows:
        for bb in ("b1", "b2", "b3"):
            p = by.get((r["slug"], bb, "jepa", 256))
            if p is None:
                continue
            s = by.get((r["slug"], bb, "sup", 256))
            step_p = BATCH / float(p["img_per_s"]) * 1e3  # ms per optimizer step (wall, training)
            step_s = BATCH / float(s["img_per_s"]) * 1e3 if s else float("nan")
            for stat in ("median", "mean", "p90"):
                m = r[f"wall_ms_{stat}"]
                frac_rows.append({
                    "slug": r["slug"], "backbone": bb, "stat": stat,
                    "step_P_ms": step_p, "step_S_ms": step_s, "p_source": p["source"],
                    "mask_ms": m,
                    "share_of_P_step_pct": 100 * m / step_p,
                    "cap_S_inflation_pct": 100 * m / (step_p - m),
                })
    with open(OUT / f"bench_fractions{TAG}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(frac_rows[0]))
        w.writeheader()
        w.writerows(frac_rows)

    print(f"{'slug':11s} {'kind':10s} {'T':>4s} {'wall_med':>9s} {'wall_p90':>9s} "
          f"{'cpu_med':>8s} {'idx_KB':>7s}")
    for r in rows:
        print(f"{r['slug']:11s} {r['kind']:10s} {r['n_tokens']:4d} {r['wall_ms_median']:9.3f} "
              f"{r['wall_ms_p90']:9.3f} {r['cpu_ms_median']:8.3f} {r['idx_bytes_max'] / 1024:7.1f}")
    print()
    print(f"{'slug':11s} {'bb':3s} {'stepP_ms':>9s} {'stepS_ms':>9s} {'src':6s} "
          f"{'med%':>6s} {'p90%':>6s} {'capS+%(med)':>11s}")
    fr = {(x["slug"], x["backbone"], x["stat"]): x for x in frac_rows}
    for (slug, bb, stat), x in fr.items():
        if stat != "median":
            continue
        p90 = fr[(slug, bb, "p90")]
        print(f"{slug:11s} {bb:3s} {x['step_P_ms']:9.2f} {x['step_S_ms']:9.2f} {x['p_source']:6s} "
              f"{x['share_of_P_step_pct']:6.2f} {p90['share_of_P_step_pct']:6.2f} "
              f"{x['cap_S_inflation_pct']:11.2f}")


if __name__ == "__main__":
    main()
