# Phase 3 prep — the grid stack (CPU-built while the user reviews Phase 2)

Phase 3 = everything P2–P7 and the G3/G4 gates need that Phase 2 deferred
(`docs/superpowers/plans/2026-11-19-phase2-train-stack.md`, "Out of scope (Phase 3 plan, before P2)"):
sweep mode and LR selection, seed-0 continuation (`hfix`), Arm R, kNN, the retrieval audit, the
attentive probe, `results.csv` schema and endpoint rows, `expected_rows`, benefit/Δ/d/hybrid
intervals, the G3 budget walk and grid config generation, the throughput guard and the 75% stop,
the weekly thermal summary — plus the analysis modules 06 §2 lists (`analysis/results_io.py`,
`analysis/stats.py`, `analysis/scorecard.py`).

Why now: none of it needs the GPU, and every line of analysis code that exists and is tested
before the first grid number exists is one fewer degree of freedom after it.

Constraint carried from Phase 2: **no GPU execution** of any kind until the user has completed
`docs/superpowers/phase2-user-review.md`. Phase 3 is built and verified on the CPU only.

Digests (one per area, written by fresh readers of the specs and the merged code):

| Digest | Scope |
|---|---|
| `digests/A-eval-endpoints.md` | kNN, attentive probe, retrieval audit, the run's evaluation phase and endpoint rows, feature cache |
| `digests/B-analysis.md` | results.csv I/O, benefit/Δ/d/intervals, statistics, H1–H5 scorecard, interim mode, expected rows |
| `digests/C-grid-training.md` | sweep mode + LR selection, seed-0 continuation, Arm R, grid horizons, throughput guard, 75% stop |
| `digests/D-gates-and-queues.md` | G2→G3 walk, slot fill, grid config + queue generation P2–P7, budget gate, weekly thermal summary, G4 |
