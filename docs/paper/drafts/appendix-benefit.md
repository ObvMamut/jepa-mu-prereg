# Draft — Appendix B: per-cell benefit

**Status.** Written at M7 on 2026-12-06 (task M7-POLISH). Unlike the other drafts it has no
pre-result version: at `6c99ac8` the LaTeX build held only a red stub for Appendix B. §5.3 points
to "the per-cell standard errors of Δ (`delta_se`, Appendix B)", and §1 says the appendices hold
per-cell tables, so this appendix gives the one table both pointers need. It states no framing and
no interpretation, so it reads the same under every outcome branch, including the resolved one
(B6, B7, B3 and B5; results template §11).

**Sources.** Every value is copied from `results/benefit.csv`, sha256
`06f57f1d064309e473127c813dd263c176527ca20592a28e8fb37bf1de892737`, written by the final scorecard
at `6c99ac8` (gate ledger Entry 22). The table was generated once from that file, after its hash
was checked, by a short uncommitted script: rows sorted by `position`; `delta`, `delta_se`,
`delta_hybrid_lo`, `delta_hybrid_hi` and `d` printed with Python's `f"{x:.4f}"`; the interval
written `[lo,hi]` with no space, so that the build's column-width rule (each column at least its
longest word) keeps it on one line; `resolvable` printed as yes or no; `domain` spelled out, with
`ts` written as one word, "time-series", for the same reason. The script's text is in the task
report, `.superpowers/sdd/2026-11-19-phase3-grid-stack/task-M7-POLISH-report.md` (outside git). The
columns Δ̂, the hybrid interval, "resolvable" and d were then checked against the strings
`results/scorecard.md` prints ("Signs and resolvability", "Per-cell benefit"): all 24 rows are
equal, the interval once the scorecard's space after its comma is removed. `delta_se` is the one
column the scorecard does not print.

*M7 fix round* (2026-12-06, task M7-FIX; whole-paper review B, B-I1, the controller's ruling item
8). A second table adds, per cell, the mean Arm P and Arm S linear-probe test top-1 and the Arm R
floor, so that the count in §6.3 (Arm P below its cell's floor in 11 of 24 cells) can be checked in
the text, not only in Figure F2b. Its values are `docs/paper/latex/figures/f2b_arm_floor.csv`
(sha256 `cde1fbad…`), which the figure pipeline wrote from the scorecard's exports and which
regenerates byte for byte (`tools/figures.py --in results --root <main checkout>`, re-run in the
fix round). Before printing, the uncommitted script checked every row: `arm_r_floor` equals
`benefit.csv`'s exactly, `arm_p_acc − arm_s_acc` equals `benefit.csv`'s `delta` to 1e-9, and each
per-arm mean equals the mean over training seeds of the mean over probe seeds of `results/grid.csv`'s
primary linear `top1_acc` × 100 (largest difference 1.4e-14). Rows are in `benefit.csv`'s
`position` order, values printed with `f"{x:.4f}"`, domains spelled as in the first table. The floor
column equals the scorecard's "Arm R floor (pts)" strings. The script is in the fix report
(`.superpowers/sdd/2026-11-19-phase3-grid-stack/task-M7-FIX-report.md`).

---

## Appendix B: Per-cell benefit

The table lists the 24 grid cells of `results/benefit.csv` (sha256
`06f57f1d064309e473127c813dd263c176527ca20592a28e8fb37bf1de892737`), which the final scorecard
wrote (gate ledger Entry 22), one row per cell in the file's `position` order, with every value
rounded to 4 decimals. Δ̂ is the mean Arm P minus the mean Arm S linear-probe test top-1 in points
and d the same difference in pooled seed-SD units (Eq. 16), and `delta_se` is the standard error
that sets the hybrid 95% interval Δ̂ ± t₀.₉₇₅,df · SE (Eq. 17), whose strict exclusion of 0 makes a
cell resolvable.

| Cell | Domain | Δ̂ (pts) | `delta_se` (pts) | Hybrid 95% interval (pts) | Resolvable | d |
|---|---|---|---|---|---|---|
| `adult__b1` | tabular | -0.4470 | 0.0707 | [-0.6219,-0.2722] | yes | -3.8249 |
| `adult__b2` | tabular | -0.5872 | 0.0903 | [-0.8360,-0.3383] | yes | -4.8785 |
| `adult__b3` | tabular | -0.0764 | 0.2042 | [-0.5892,0.4364] | no | -0.2215 |
| `audiomnist__b1` | audio | -41.2422 | 1.7344 | [-48.1140,-34.3704] | yes | -22.7951 |
| `audiomnist__b2` | audio | -8.1781 | 1.5349 | [-14.7126,-1.6437] | yes | -5.2565 |
| `audiomnist__b3` | audio | -8.1793 | 0.2926 | [-9.2574,-7.1011] | yes | -25.4484 |
| `elecdev__b1` | time-series | -13.6789 | 0.6522 | [-15.2757,-12.0820] | yes | -13.2290 |
| `elecdev__b2` | time-series | -2.4554 | 0.8620 | [-5.2480,0.3373] | no | -2.4058 |
| `elecdev__b3` | time-series | -1.1303 | 0.7539 | [-3.4311,1.1706] | no | -1.2113 |
| `forda__b1` | time-series | -13.5758 | 0.9039 | [-17.3735,-9.7780] | yes | -14.8428 |
| `forda__b2` | time-series | -4.1801 | 1.7540 | [-11.5375,3.1772] | no | -2.3634 |
| `forda__b3` | time-series | 1.4411 | 0.4761 | [-0.2364,3.1185] | no | 2.7053 |
| `helena__b1` | tabular | -6.1041 | 0.3605 | [-7.4202,-4.7880] | yes | -15.2912 |
| `helena__b2` | tabular | -9.5621 | 0.3008 | [-10.3847,-8.7394] | yes | -23.9116 |
| `helena__b3` | tabular | -2.1309 | 0.4213 | [-3.1635,-1.0982] | yes | -3.2475 |
| `jannis__b1` | tabular | -5.3728 | 0.2104 | [-6.0725,-4.6731] | yes | -21.7591 |
| `jannis__b2` | tabular | -8.1934 | 0.1075 | [-8.4670,-7.9199] | yes | -52.7640 |
| `jannis__b3` | tabular | -4.4820 | 0.3051 | [-5.2870,-3.6770] | yes | -8.2607 |
| `pendigits__b1` | time-series | -18.0319 | 3.9476 | [-34.9364,-1.1274] | yes | -4.5314 |
| `pendigits__b2` | time-series | -2.1879 | 0.1764 | [-2.6337,-1.7422] | yes | -7.4471 |
| `pendigits__b3` | time-series | -1.6619 | 0.2570 | [-2.3777,-0.9461] | yes | -4.8572 |
| `sc35__b1` | audio | -68.1024 | 8.3395 | [-103.9699,-32.2348] | yes | -8.1440 |
| `sc35__b2` | audio | -48.8529 | 1.5780 | [-55.5591,-42.1467] | yes | -31.0064 |
| `sc35__b3` | audio | -45.8499 | 0.8389 | [-49.2613,-42.4385] | yes | -52.6696 |

The second table gives, per cell, the mean linear-probe test top-1 of the Arm P runs and of the
Arm S runs at their primary checkpoints and the Arm R floor, in points at 4 decimals, as the
figure pipeline exports them for Figure F2b (`docs/paper/latex/figures/f2b_arm_floor.csv`, from
the scorecard's `grid.csv`; the floor equals `benefit.csv`'s `arm_r_floor`, and Arm P minus
Arm S equals its Δ̂ before rounding).

| Cell | Domain | Arm P (pts) | Arm S (pts) | Arm R floor (pts) |
|---|---|---|---|---|
| `adult__b1` | tabular | 85.6129 | 86.0599 | 85.6322 |
| `adult__b2` | tabular | 85.4297 | 86.0169 | 85.1067 |
| `adult__b3` | tabular | 85.7630 | 85.8395 | 85.7141 |
| `audiomnist__b1` | audio | 56.8444 | 98.0867 | 61.9130 |
| `audiomnist__b2` | audio | 91.3852 | 99.5633 | 93.2889 |
| `audiomnist__b3` | audio | 90.0574 | 98.2367 | 87.4630 |
| `elecdev__b1` | time-series | 51.6693 | 65.3482 | 52.6002 |
| `elecdev__b2` | time-series | 61.2502 | 63.7055 | 52.3480 |
| `elecdev__b3` | time-series | 61.9044 | 63.0346 | 58.7055 |
| `forda__b1` | time-series | 77.8535 | 91.4293 | 82.1296 |
| `forda__b2` | time-series | 89.7643 | 93.9444 | 84.9916 |
| `forda__b3` | time-series | 91.9613 | 90.5202 | 78.5354 |
| `helena__b1` | tabular | 32.0696 | 38.1737 | 35.3180 |
| `helena__b2` | tabular | 29.5268 | 39.0889 | 34.7274 |
| `helena__b3` | tabular | 35.9119 | 38.0428 | 36.5442 |
| `jannis__b1` | tabular | 65.8340 | 71.2068 | 66.8969 |
| `jannis__b2` | tabular | 64.8023 | 72.9958 | 64.3319 |
| `jannis__b3` | tabular | 67.4927 | 71.9747 | 66.3031 |
| `pendigits__b1` | time-series | 78.9626 | 96.9945 | 83.2380 |
| `pendigits__b2` | time-series | 96.0168 | 98.2047 | 96.9284 |
| `pendigits__b3` | time-series | 96.0549 | 97.7168 | 94.7176 |
| `sc35__b1` | audio | 24.6009 | 92.7033 | 16.7550 |
| `sc35__b2` | audio | 45.1492 | 94.0021 | 43.6468 |
| `sc35__b3` | audio | 45.1360 | 90.9859 | 25.5833 |

---

## Why it's written this way

- **One table, and only what the paper points to.** The outline planned Appendix B as every
  per-cell table (all seeds, all arms, kNN and attentive deltas, retrieval audits, Arm R floors).
  The paper as assembled already places the context endpoints and the per-cell Δ_fix and realized
  counts in Appendix C, and §5.1 sends the Arm R floors to Figure F2b. What no part of the paper
  printed was the standard error behind each sign call, which §5.3 sends the reader here for. A
  table of every seed would be a data release, and the release is its own decision (D13).
- **Why these columns.** Δ̂, `delta_se` and the hybrid interval are the three numbers that decide a
  cell's sign call (Eq. 17), so a reader can redo every call from one row. d is the statistic that
  H1, H4 and H5 rank, so it sits beside them. The domain is there because every rank statistic is
  computed within a domain.
- **Why copied, not recomputed.** The project's rule for the paper is that numbers are copied as
  the analysis printed them. The script only rounds what `benefit.csv` holds, and the check against
  `scorecard.md` shows the rounding is the scorecard's own.
- **Why no reading of the numbers.** §5 says what they mean for each hypothesis, and the
  Discussion interprets. An appendix table that also interpreted would be a second, unreviewed
  results section.
