# Audit: does the verdict code compute what the pre-registration says? (2026-11-30)

**Auditor:** V5, wave 3. **Code audited:** the main checkout at `5b64eab`, read-only. That is the
code P4 runs, and the code before agent U's changes on `fix/analysis-prereg`. U's branch is
**not** audited here.

**Binding texts:** `prereg/preregistration.md` (prereg-v1) §5 H1–H5, §6.1, §8, §10.2–§10.7, and
`prereg/amendment-1-g3-grid-freeze.md` (the frozen readings RD-*). `docs/architecture/04-evaluation.md`
§7 is cited only where the prereg defers to it.

**Bottom line.** 72 computational statements checked: 62 match, 8 are discrepancies, and 2
"reported" items are not implemented.

- **One discrepancy can change a verdict:** H1's pass clause ignores the point estimate.
- **It can do so only in a narrow region.** The percentile CI would have to lie wholly above a
  pooled ρ that is ≤ 0. No such grid was constructed.
- **The other nine findings change no verdict.** Six need disclosure, and three are cosmetic.
- **Order of evaluation:** no verdict is reached by an order the binding texts do not sanction.
- **Thresholds:** every threshold value and every inequality direction matches. RD-B9's 1e-9 tie
  band is applied consistently, and in one place beyond its literal scope (H3b).

---

## 0. How to read this audit

### What "prereg-fidelity" means here

The analysis package `src/jepa_mu/analysis/` turns `results.csv` into the five verdicts and the
decision-tree rows. A pre-registration protects a study only if the code computes **exactly**
the frozen rule. That covers the estimator, which side of a threshold a tie falls on, which
verdict wins when two could apply, and which random stream a bootstrap draws.

A rule that drifts by one inequality sign is a forking path, even if nobody intended it. So each
computational sentence of the binding text was traced to the line of code that implements it,
and checked for:

- **the formula:** estimator, weights, percentile rule, B;
- **the inequality:** strict or not, and how a tie is settled (RD-B9);
- **NaN and undefined handling:** an undefined Spearman, a replicate with no defined domain, an
  incomplete cell;
- **the stream:** the `SeedSequence` key and the order a replicate consumes it (RD-B2);
- **the verdict order:** whether a verdict can be reached by an order the text does not sanction;
- **the outputs:** whether every item the text says is "reported" is computed and exported.

### How the code is laid out

The mermaid diagram below shows where each verdict is computed. Every finding sits on one of
these boxes.

```mermaid
flowchart LR
  R[results.csv<br/>results_io.read_results] --> B[benefit.cell_inputs<br/>Δ, d, CIs, hybrid, v̄]
  P[predictions-v1.csv<br/>frozen.load_predictions<br/>μ, θ* classes, C1–C5] --> B
  M[runs/*/mediators.jsonl<br/>trajectory_summary<br/>slopes, C6] --> S
  B --> C[confirm.py<br/>H1, H2]
  B --> S[secondary.py<br/>H3, H4, anchor OK]
  B --> RB[robustness.py<br/>H5, global gate, frac_eq]
  M --> RB
  C --> SC[scorecard.py<br/>tree rows RD-B10<br/>scorecard.md + 3 CSVs]
  S --> SC
  RB --> SC
```

All randomness flows through `stats.analysis_rng(id, *extra)`, and every comparison with a
threshold goes through `stats.at_least / above / at_most / below`. So two checks cover most of
the stream and tie questions at once:

- the stream key and draw order (§10.6, RD-B2);
- the four comparison helpers (RD-B9).

### Severity scale

| Severity | Meaning |
|---|---|
| **can change a verdict** | Some input reachable from data makes the code's verdict differ from the binding text's. |
| **disclosure only** | No verdict changes. The paper or scorecard must say something it currently does not, or the code applies a rule that is not frozen. |
| **cosmetic** | A label or wording differs. Verdicts and numbers are unchanged. |

### Evidence

"P*n*" points to a synthetic probe. The probes are in
`/tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/v5probes/probes.py`.
That scratchpad can be cleared, so §3 inlines each decisive call and its output. All probes:

- used constructed inputs only, never real results;
- ran on CPU, `nice -n 19`, with small B;
- left the main checkout untouched: a `find -newer` check over `src/` and `tests/` after each run
  found nothing.

---

## 1. The audit table

Each "pr:*n*" is a line of `prereg/preregistration.md`. Each code anchor is a path under
`src/jepa_mu/analysis/` unless it says otherwise.

### H1 — within-domain rank transport (confirmatory; §5 H1, §10.6)

| # | Prereg anchor | Code anchor | Verdict | Severity | Evidence |
|---|---|---|---|---|---|
| 1 | ρ_dom = Spearman(μ count, d) per domain; Spearman = Pearson of average ranks (pr:1889–1891); undefined if μ or d is constant (pr:764–771) | `stats.spearman` (stats.py:158), `confirm.rho_dom` (264) | matches | — | the denominator is `sqrt(sxx·syy)`, so an exact 0.5 computes to 0.5; constant input or < 2 values gives NaN |
| 2 | ρ_pooled = (9ρ_TS + 6ρ_AU + 9ρ_TAB)/24, or /21 after a drop (pr:1892); weights = cells used (RD-B4); an undefined domain is dropped and the weights renormalized (pr:772–780) | `stats.pooled` (175), `confirm.h1` (321) | matches | — | P1a: (9·0.5 + 6·0.5 − 9·0.9)/24 = −0.025 |
| 3 | 95% CI from a nested cluster bootstrap: datasets within domain, training seeds within cell, probe seeds nested (pr:1893–1894; RD-B3); B = 10,000; id 2 | `confirm.h1` (323–340), `stats.domain_draws` (337), `stats.resample_cell_draw` (310) | matches | — | one `analysis_rng(2)`; replicates outermost; domains TS, audio, tab; RD-B2's draw order |
| 4 | **Pass:** ρ_dom ≥ 0.5 in ≥ 2 of 3 domains **and** "the pooled estimate is > 0 with its 95% CI excluding 0" (pr:732–734, 756–758) | `confirm._h1_verdict` (299) | **discrepancy** | **can change a verdict** | P1b: ρ_dom = (0.5, 0.5, −0.9), ρ_pooled = −0.025, lower bound +0.01 → `pass`. The code checks only `above(lower, 0)`. See §2.1 |
| 5 | The "≥ 2 of 3 at ≥ 0.5" count; RD-B9 ties | `_h1_verdict` (298) | matches | — | P2c: ρ = 0.5 − 5e-10 counts as 0.5 (a tie, ≥ includes it) |
| 6 | **Falsified:** lower bound ≤ 0 (Q2 reading of "CI includes 0"), or ρ_dom ≤ 0 in ≥ 2 domains (pr:760–761) | `_h1_verdict` (301–303) | matches | — | P2a: lower = 0.0 → `falsified`; P2b: lower = 5e-10 (a tie) → `falsified` |
| 7 | **Not supported** otherwise; no defined domain → not supported (pr:762–763, 779–780) | `_h1_verdict` (295–296, 304) | matches | — | P2d |
| 8 | Inside a replicate, an undefined domain is dropped and the weights renormalized; a replicate with no defined domain is discarded (pr:764–767; Q6) | `confirm.h1` (328–335) | matches | — | `dropped_replicates` is reported |
| 9 | A domain undefined on the full data meets neither clause; the pooled point is over the defined domains, "exactly as in a replicate" (pr:767–780) | `_h1_verdict` (297), `stats.pooled` | matches (**the prereg's rationale is false**) | disclosure only (prereg text) | P10: audio's d constant → ρ_AU undefined on the full data, yet ρ_AU* is defined in **400 of 400** replicates. The point is two-domain and the CI three-domain. See §2.9 |
| 10 | Leverage diagnostic: leave-one-dataset-out min/max of each ρ_dom, report-only (pr:1896–1901) | `confirm.h1_leverage` (354) | matches | — | no draws; over complete cells |
| 11 | Global gate: Spearman over all cells ≥ 0.7; disattenuated ρ/√R̂ from 30 splits (1P+3S \| 2P+2S); R̂ = 2r̄/(1+r̄); R̂ ≤ 0 not estimable; \|ρ_dis\| > 1 flagged (pr:1902–1908) | `robustness.global_gate` (487), `stats.SPLITS` (633), `disattenuate` (471) | matches | — | `SPLITS[0]` = ((0,), (0,1,2), (1,2), (3,4)), the prereg's example |

### H2 — balanced sign prediction (confirmatory; §5 H2, §6.1, §10.4, §10.6)

| # | Prereg anchor | Code anchor | Verdict | Severity | Evidence |
|---|---|---|---|---|---|
| 12 | Predicted positive iff `frac_unstable ≥ θ*_dom`, filed and never recomputed (pr:965–967, 1213–1223) | `confirm.predicted` (377) reads `h2_predicted_positive` | matches | — | `frozen.THETA_STAR` is never used for a verdict |
| 13 | Resolvable iff the hybrid interval excludes 0 **strictly** (pr:968–969, 1793–1795; RD-B9 for the sign call) | `benefit.hybrid_interval` (368, 397) | matches | — | P4a: lo = 0.0 → not resolvable; P4b: lo = 2e-9 → resolvable |
| 14 | Hybrid: SE from Var* of the bootstrap arm means × n/(n−1); Welch df on per-run SDs; Δ̂ ± t₀.₉₇₅,df·SE; SE = 0 or df undefined → not resolvable (pr:1796–1803) | `benefit.cell_benefit` (508–512), `hybrid_interval`, `stats.welch_df` (384) | matches | — | the columns `delta_se`, `delta_df`, `delta_hybrid_lo/hi` are in `benefit.csv` |
| 15 | A cell without a complete seed set is not resolvable and stays in the denominator (pr:970–971, 1813–1815) | `benefit._no_bootstrap` (`resolvable=False`), `confirm.h2` (422) | matches | — | an incomplete cell draws nothing (id 1 is not called) |
| 16 | Edge rule: resolvable cells all one *true* sign (or none) → excluded (pr:972–973) | `confirm.h2` (438) | matches | — | — |
| 17 | One-sided exclusion: the filed predictions over **all** post-G3 grid cells (resolvable or not) are one class (pr:974–983) | `confirm.h2` (431–435); the scorecard passes every in-grid cell | matches | — | amendment 1: "One-class domains: none", so it cannot fire on the frozen grid |
| 18 | Order of the two exclusions: 04 §7.3 items 1–2 apply the edge rule "first", then one-sided "otherwise" (04-evaluation.md:1050–1060; pr:972–983 lists them 3, 4) | `confirm.h2` (434 before 438) | discrepancy | cosmetic | both exclude; only the printed reason differs when both apply; unreachable on the frozen grid |
| 19 | Scored = not excluded and ≥ 6 resolvable cells (pr:984–985) | `confirm.h2` (451) | matches | — | — |
| 20 | BA = ½(TPR + TNR), positive class "benefit > 0" (pr:1909–1910) | `stats.balanced_accuracy` (496), `confirm.true_sign` (385) | matches | — | one integer ratio, so an exact 3/4 computes to exactly 0.75 |
| 21 | BA CI: stratified bootstrap, positives and negatives resampled separately, 95% percentile; id 3; RD-B1's true-class strata; RD-B2's draws, "scored or not" | `stats.stratified_ba` (506), `confirm.h2` (444–457) | matches | — | P3: all predicted positive → BA* = 0.5 in every replicate, so the CI is {0.5} and the domain counts toward falsification ("scored as filed", pr:980–983) |
| 22 | Verdict order: underpowered (< 12 resolvable, absolute, or < 2 scored) → falsified (lower bound ≤ 0.5 in ≥ 2 scored) → pass (every scored BA ≥ 0.75) → not supported (pr:986–999) | `confirm._h2_verdict` (398) | matches | — | P2e–P2i |
| 23 | An excluded domain counts toward neither side of "≥ 2 domains"; its resolvable cells count toward the 12 (pr:996–999) | `confirm.h2` (422, 451) | matches | — | — |
| 24 | An excluded one-sided domain "is reported as *untestable after G3*" (pr:1233–1235; 04 §7.3) | `scorecard._h_sections` (798) prints `excluded (one_sided)` | discrepancy | cosmetic | wording only |

### H3 — variance decomposition (secondary; §5 H3, §10.6; RD-B4, RD-B5, RD-B6)

| # | Prereg anchor | Code anchor | Verdict | Severity | Evidence |
|---|---|---|---|---|---|
| 25 | EMS estimator: σ²_B = (MS_B − MS_BC)/n_D, σ²_D = (MS_D − MS_BC)/n_B, σ²_BC = MS_BC − v̄ (pr:1059–1061) | `stats.ems_decomposition` (569), `stats.h3_components` (534) | matches | — | balanced two-way formulas, coef_b = n_D, coef_d = n_B |
| 26 | A negative component is set to 0 and reported (pr:1061–1062) | `h3_components` (`raw`, `zeroed`) | matches | — | printed in the scorecard |
| 27 | (a) pass at main share ≥ 0.60; falsifier σ²_BC > σ²_B + σ²_D (strict) (pr:1062–1064) | `secondary._shares` (438), `_interaction_dominated` (475), `_h3_verdict` (499) | matches | — | P5c: share exactly 0.6 → `pass`; P5d: σ²_BC = σ²_B + σ²_D → not dominant |
| 28 | v̄ = mean Var*(Δ*)/s²_pooled, held at its full-data value inside the replicates (RD-B5) | `benefit.cell_benefit` (519), `secondary.h3` (535) | matches | — | — |
| 29 | H3b: match iff the descending order of T_b (b2 > b3 > b1) equals that of α̂_b; "**exact** float ties count as a mismatch" (pr:1052–1053, 1065–1067) | `secondary._backbone_order` (471) | discrepancy | disclosure only | P5e: b2 above b3 by 5e-10, a true strict order matching T_b → `mismatch`. RD-B9's band is for "comparison … with a frozen threshold", not between two statistics. See §2.2 |
| 30 | Overall: falsified iff interaction-dominated OR (≥ 2 mismatches AND H1 passes); pass iff (a) and ≥ 2 matches; not estimable iff every component ≤ 0 "and (b) does not falsify"; else not supported (RD-B6) | `secondary._h3_verdict` (482) | matches RD-B6 | disclosure (see earlier B1) | P5a: all components 0, 2 mismatches, H1 pass → `falsified`; P5b: H1 not pass → `not_estimable` |
| 31 | Full-pipeline bootstrap, B = 2,000, id 4, no dataset draws, percentile CIs on the three shares, H3b refits included (pr:1915–1921; RD-B2) | `secondary.h3` (545–570) | matches | — | — |
| 32 | A cell left out → Henderson III mean squares, k_B = (N − n_D)/(n_B − 1), k_D = (N − n_B)/(n_D − 1) (RD-B4) | `secondary._unbalanced_mean_squares` (393) | matches | — | — |
| 33 | No prereg or RD-* text drops a **complete** cell from H3, or discards a replicate | `secondary.h3` (522–523, 558–560): cells with s_pooled = 0 are left out of the layout and v̄; replicates with any s* = 0 are discarded | discrepancy (an unfrozen rule) | disclosure only | the "controller ruling, Task 14" is not among amendment 1's 30 frozen readings. See §2.3 |

### H4 — early-rank links and anchor OK (secondary; §5 H4, §10.5; RD-B7)

| # | Prereg anchor | Code anchor | Verdict | Severity | Evidence |
|---|---|---|---|---|---|
| 34 | L1 = Spearman(μ count, early-rank slope), where the slope is the mean over the cell's 3 P seeds (pr:1840–1846) | `secondary.h4` (745–750), `seed_mean` (635) | matches | — | — |
| 35 | L1 fails iff ρ < 0.4 or lower bound ≤ 0, checked first; holds iff ρ ≥ 0.7; else indeterminate; ρ ≥ 0.4 with no defined replicate → undefined (pr:1087–1089; RD-B7) | `secondary._link` (707) | matches | — | P6a–P6e |
| 36 | L2 = Spearman(slope, d), the mirror of L1 (pr:1090–1091) | `secondary.h4` (766) | matches | — | — |
| 37 | Mediation \|ρ(traj, d)\| ≥ \|ρ(μ, d)\| − 0.1; uninformative where \|ρ(μ, d)\| < 0.1 (pr:1092–1095) | `secondary._mediation` (724) | matches | — | P6g: 0.3 vs 0.4 − 0.1 = 0.30000000000000004 → `holds` (tie); P6h: \|ρ(μ, d)\| = 0.1 is informative |
| 38 | Mediation is "also undefined when ρ(slope, d) is NaN" (RD-B7) | `_mediation` (729–732) returns `uninformative` before it tests ρ(slope, d) | discrepancy | cosmetic | P6f: `_mediation(0.05, nan)` → `uninformative`. It cannot change H4. See §2.4 |
| 39 | "μ consistently beats the trajectory": every informative domain, ≥ 2 informative; sign agreement reported (pr:1094–1095) | `secondary.h4` (777–784) | matches | — | — |
| 40 | CIs: id 5, one replicate set for L1, L2 and the gap; slope* and d* share `ip`; an undefined replicate is dropped and counted (pr:1099–1103; RD-B2) | `secondary._h4_replicate` (678, 688), `h4` (754–763) | matches | — | — |
| 41 | Overall H4 (RD-B7): pass iff L1 holds everywhere and mediation holds or is uninformative everywhere; else scoping_null, else mechanism_null, else not_supported | `secondary.h4` (787–796) | matches RD-B7 | disclosure (see earlier B2) | pass does not read L2; `localizing` is reported in every case |
| 42 | Anchor OK: each anchor cell's slope-CI lower bound > 0; id 9 + position; B = 10,000; `integers(0,3,3)`; a dropped b3 leaves b1 to decide (pr:1096–1098; RD-B10) | `secondary.anchor_ok` (830), `scorecard.anchor_selection` (497) | matches | — | — |

### H5 — μ against the trivial controls (secondary; §5 H5, §8)

| # | Prereg anchor | Code anchor | Verdict | Severity | Evidence |
|---|---|---|---|---|---|
| 43 | Δρ_c = ρ_pooled(μ) − \|ρ_pooled(c)\|, by H1's estimator (pr:1161–1162, 1581–1586) | `robustness._paired` (275) | matches | — | the absolute value is taken of the pooled ρ, as written |
| 44 | Paired bootstrap: μ and C1–C6 on the same resampled datasets and seeds; id 6 | `robustness.h5` (415–422) | matches | — | one `_replicate` per replicate, shared by all six |
| 45 | One-sided 90% lower bound = 10th percentile (pr:1588) | `robustness.h5` (430) | matches | — | `np.percentile(method="linear")` |
| 46 | Falsified iff some bound ≤ 0; pass iff every Δρ̂ ≥ 0.10 and bound > 0; else not supported (pr:1591–1592) | `robustness._falsifies` (296), `_clears` (301), `h5` (440–445) | matches | — | P7b, P7c; a NaN bound or Δρ̂ meets neither clause |
| 47 | Paired drop on the full data and in replicates, weights renormalized; a replicate with no defined domain is discarded and counted; C4 drops audio (pr:1593–1601, 1608–1615) | `robustness._paired`, `h5` (409–422) | matches | — | P7a: audio NaN → Δ = (9·0.6 + 9·0.4)/18 − \|(9·0.1 − 9·0.2)/18\| = 0.45, dropped = ('audio',) |
| 48 | C6 recomputed in each replicate from the same resampled P seeds as d (pr:1589–1590; RD-B2) | `robustness.h5` (391) | matches | — | `c6_runs[...][x.ip]` |
| 49 | C1–C5 as filed; C3 ranked by m; dataset-level ties take average ranks (pr:1556–1563, 1602–1603) | `robustness.CONTROL_COLUMNS` (139) | matches | — | P7e |
| 50 | A control with no defined domain → the comparison meets neither clause; H5 cannot pass (pr:1173–1183) | `robustness.h5` (412, 428, 440–445) | matches | — | NaN Δρ̂ fails `_clears`; NaN bound fails `_falsifies` |

### The benefit metric and mediators (§10.4, §10.5)

| # | Prereg anchor | Code anchor | Verdict | Severity | Evidence |
|---|---|---|---|---|---|
| 51 | acc(r) = mean over 3 probe seeds; Δ = mean_P − mean_S in points; no seed dropped (pr:1782–1784) | `benefit.cell_benefit` (490), `stats.cell_parts` (670) | matches | — | `POINTS = 100` |
| 52 | d = Δ/s_pooled with the pooled-SD formula; J(6)·d as a sensitivity column, J = 0.8686 exact gamma form (pr:1785–1789) | `stats.pooled_sd` (645), `stats.hedges_j` (375), `benefit._point` (345) | matches | — | P4c: J(6) = 0.8686266878274125 |
| 53 | Per-cell CI: two-stage cluster bootstrap, B = 10,000, percentile 95% for Δ and d, every cell; id 1 + position (pr:1790–1792, 1874) | `benefit.cell_benefit` (497–525) | matches | — | the stream does not depend on the other cells |
| 54 | `results/benefit.csv` carries `delta_se`, `delta_df`, `delta_hybrid_lo`, `delta_hybrid_hi` (pr:1801–1803) | `benefit.BENEFIT_COLUMNS` (755) | matches | — | — |
| 55 | Early-rank slope = OLS of centred RankMe on step/spe over epochs 0–5; C6 over epochs 0–1 (pr:1840–1844) | `mediators/snapshots.py` `trajectory_summary` (202) | matches | — | outside `analysis/`, but it feeds H4 and H5 |
| 56 | "the slope uses the distinct points, with their count logged" (pr:1825–1827) | `snapshots.ols_slope` / `window` (225): a snapshot with non-finite centred RankMe is skipped silently | discrepancy | disclosure only | a fully collapsed embedding (centred spectrum all 0) gives RankMe NaN and is dropped from its own run's slope. See §2.5 |
| 57 | Realized unstable-mode count (κ = 1, t = epoch 5), per cell the mean over 3 seeds; "pre-listed secondaries κ = 2 and t = epoch 2 are reported and never promoted" (pr:1835–1839) | per run only: `trajectory_summary` computes all four; `results.csv` keeps κ = 1/t = 5; the scorecard and exports carry none | **not implemented** | disclosure only | P9c: no realized-count column in `predictors.csv` or `benefit.csv`; no scorecard section |

### Shared mechanics (§10.6, RD-B2, RD-B3, RD-B9) and the other analysis-relevant §10 items

| # | Prereg anchor | Code anchor | Verdict | Severity | Evidence |
|---|---|---|---|---|---|
| 58 | Streams `SeedSequence([20261118, 900, id, *extra])`; ids 1 and 9 add the position, id 8 the position and seed (pr:1857–1878) | `stats.analysis_rng` (249), `_EXTRA_LEN` (90) | matches | — | the id is checked against `frozen.AID`; the suffix length is checked |
| 59 | Replicates outermost; domains TS, audio, tab; RD-B2's per-cell order `ip, jp, iS, jS`; probe seeds nested (RD-B3) | `stats.resample_cell_draw` (310–334), `domain_draws` (337) | matches | — | one loop serves ids 2, 5, 6 and 7 |
| 60 | B = 10,000, except B = 2,000 for H3 (pr:1855) | `frozen.B_MAIN`, `B_H3` | matches | — | — |
| 61 | Percentiles `np.percentile(method="linear")` (pr:1884) | `stats.pctl` (198) | matches | — | refuses NaN; the extension for ±inf neighbours is bit-identical on finite data |
| 62 | A dataset drawn twice gets independent seed resamples (pr:1885) | `stats.domain_draws` | matches | — | — |
| 63 | `frac_unstable_eq`: per-domain and pooled Spearman with d, CI from id 7, no threshold, no verdict (pr:1924–1932; RD-B8) | `robustness.frac_eq` (525) | matches | — | — |
| 64 | A positive result only if H1 and H2 both pass; everything else is "mixed" (pr:1943–1944) | `scorecard.tree_paths` (559) | matches | — | — |
| 65 | MC bands: sorted ranks [219, 281] at 2.5% and [941, 1059] at 10%, report-only (RD-B2) | `stats.order_band` (711) | matches | — | P7d |
| 66 | Probe LR: mean val top-1 over 3 seeds, ties to the smaller LR (pr:1735) | `eval/lr_select.select_lr`, re-checked by `results_io` | matches | — | a sum of counts over seeds with equal n_val equals the mean |
| 67 | Flagged cells are never excluded; per cell, flagged iff ≥ 1 of 3, k/3 reported (pr:1776–1778; RD-A3) | `benefit.cell_flagged_k` (325); no status filter anywhere | matches | — | `flagged_k`, `flagged` in `benefit.csv` |
| 68 | Δ_fix = P seed 0 at H_fix − mean of the 5 S primaries, a point estimate; missing when seed 0 diverged (pr:1740; RD-C2) | `benefit.delta_fix` (537), `scorecard._delta_fix_status` | matches | — | — |
| 69 | kNN "ranks only"; attentive domain mean with parameter count; Arm R floor per cell (pr:1749–1766) | `benefit.knn_rho` (697), `attentive_delta` (713), `cell_arm_r_floor` (588) | matches | — | — |
| 70 | §10.7: "a cell where every S seed hits the cap is flagged as budget-censored" (pr:2030–2032) | none; `GRID_COLUMNS` (benefit.py:792) omits `stopped_by` | **not implemented** | disclosure only | found by the earlier report (A1), not in this audit's own pass; verified, see §4 |

### The decision tree (05 §8.1 as RD-B10 reads it)

| # | Prereg / amendment anchor | Code anchor | Verdict | Severity | Evidence |
|---|---|---|---|---|---|
| 71 | Row conditions: row 1 = some L1 fails ∧ anchor OK; row 2 = some mechanism null; row 3 = H1 ∧ H2 ∧ H5 pass; row 4 = H1 ∧ H2 pass ∧ H5 ≠ pass, naming the deciding control(s); row 5 = not both; row 6 = interaction-dominated (RD-B10) | `scorecard.tree_paths` (548–562), `_tree` (737–747), `robustness.deciding_controls` (457) | matches | — | P8a, P8b |
| 72 | prereg §5 H5's reframe is specific to C6: "one-epoch-diagnostic parity kills the 'before any training' headline — the paper then leads with the mediator chain" (pr:1111–1114) | `scorecard.TREE_ROWS[3]` (203): the row label always reads "H5 fails (1-epoch diagnostic ties μ)" / "mediator chain is the headline" | discrepancy | disclosure only | P8c: H5 falsified by **C1 only** prints the label "1-epoch diagnostic ties μ"; the note under it correctly says "decided by C1". See §2.6 |

**Counts.**

| | Count |
|---|---|
| Checked | 72 |
| Matches | 62 |
| Discrepancies | 8 |
| Not implemented | 2 |

| Severity of the 10 non-matches | Count | Rows |
|---|---|---|
| can change a verdict | 1 | #4 |
| disclosure only | 6 | #29, #33, #56, #57, #70, #72 |
| cosmetic | 3 | #18, #24, #38 |

Row 9 is counted as a match. The code follows the frozen rules, but a sentence of the
prereg's own rationale is false, and the paper should say so.

**Outside the prereg (not counted).**

- **Anchor-OK wording.** The scorecard docstring (scorecard.py:53–56) says anchor OK is "exactly
  what the anchor cells exist to rule out" (a code fault). The tree note (753) says the anchors
  "vouch for the code". The prereg defines anchor OK only as a qualifier (pr:1045–1046,
  1096–1098). The controller's provisional ruling C4 says a passing anchor *reduces*, but does
  not rule out, an implementation fault. Cosmetic, a docstring and a note. The earlier report's
  C4 covers it.
- **The `results/mediators/` deliverable.** 04 §7.8 item 3 lists it. No code writes it; the
  per-run logs stay in `runs/*/mediators.jsonl`. 04 only, cosmetic.

---

## 2. The findings, explained

### 2.1 H1 passes without checking that the pooled estimate is positive (#4) — can change a verdict

**The text.** The Quantitative prediction reads: "the pooled hierarchical within-domain rank
estimate … > 0 with 95% bootstrap CI excluding 0" (pr:733–734). The summary restates it as
"the pooled estimate is > 0 with its 95% CI excluding 0, that is, a lower bound > 0"
(pr:756–758).

**The code.** confirm.py:299 is `if n_high >= _MIN_DOMAINS and stats.above(lower, 0.0): return "pass"`.
It never reads `rho_pooled`, except to return `not_supported` when it is NaN.

**Why it matters.** A percentile lower bound need not lie below the point estimate. The cluster
bootstrap duplicates datasets, which adds ties and can bias replicate Spearmans. If the whole
replicate distribution sits above a pooled point ≤ 0, the code calls H1 **pass**. Read with both
conditions, the text calls it **not supported**. The two readings then disagree on a
confirmatory verdict.

**How narrow it is.** Pass already needs two domains at ρ ≥ 0.5. The pooled point can be ≤ 0
only if:

- the two passing domains are TS and audio, and tabular has ρ ≤ −0.833; or
- they are audio and tabular, and TS has ρ ≤ −0.833.

TS and tabular cannot be the pair: audio would then need ρ ≤ −1.5. On top of that, the CI must
lie wholly above that point. P1 shows that the verdict function accepts it. No realistic grid
was constructed in which `confirm.h1` itself produces it. So "can change a verdict" is the
correct class, but the likelihood is low.

**The ruling.** The phrase "that is, a lower bound > 0" admits the code's single-condition
reading. The controller's provisional ruling (wave 3, H1/A3) takes the conjunction, and U is
aligning the code on `fix/analysis-prereg`.

### 2.2 H3b counts a gap of up to 1e-9 as a tie (#29) — disclosure only

**The text.** "Exact float ties count as a mismatch" (pr:1053, 1066).

**The code.** secondary.py:471 uses `stats.above(a, b)` between consecutive backbone effects, so
a gap ≤ 1e-9 is a tie, and a tie is a mismatch.

**Why it is a discrepancy.** RD-B9's scope is "every decisive comparison of a real-valued
statistic **with a frozen threshold**". Comparing α̂_b2 with α̂_b3 compares two statistics. P5e:
a strict float order b2 > b3 (by 5e-10) that matches T_b is scored `mismatch`.

**Why only disclosure.** Two backbone means of d agreeing to 1e-9 has a probability of order
1e-9. The extension is defensible engineering, so that one-ulp rounding cannot decide H3b, but
it is not frozen. The scorecard header should say RD-B9 is applied to H3b too.

### 2.3 H3 drops degenerate cells and discards replicates under an unfrozen rule (#33) — disclosure only

**The code.**

- A complete cell with s_pooled = 0 (all 8 runs at identical mean accuracy) has d = ±inf and no
  v̄. secondary.py:522–523 leaves it out of the mean squares and of v̄, but still resamples it.
- A replicate in which any layout cell has s* = 0 is discarded and counted (558–560).

**Why it is a discrepancy.** Both rules cite a "controller ruling, Task 14". They are not among
amendment 1's 30 frozen readings, and the prereg does not contain them.

**Why only disclosure.** The rules are reasonable: an infinite d has no variance decomposition.
They are also nearly unreachable. s_pooled = 0 needs, for example, both arms collapsed to the
train-majority predictor (RD-A8). They are, however, rules chosen after the freeze. Either a
later amendment files them, or the scorecard discloses them as engineering rulings, as it
already does for RD-B9.

### 2.4 H4 mediation label (#38) — cosmetic

**The text.** RD-B7: mediation "is undefined when ρ(μ, d) is NaN … also undefined when
ρ(slope, d) is NaN".

**The code.** `_mediation` tests the uninformative cut |ρ(μ, d)| < 0.1 before it tests
ρ(slope, d), so (0.05, NaN) gives `uninformative`.

**Why it cannot change a verdict.** All three correlations are over the same cells, and ρ(μ, d)
is defined, so d is not constant. A NaN ρ(slope, d) therefore means the slope is constant. Then
L1 = ρ(μ, slope) is NaN too, so L1 is `undefined`, H4 cannot pass, and the label is never read
by the verdict. The mediation count (`informative`) ignores both labels.

### 2.5 The mediator slope skips non-finite snapshots silently (#56) — disclosure only

**The text.** "the slope uses the distinct points, with their count logged" (pr:1825–1827).

**The code.** `trajectory_summary`'s `window` filters `math.isfinite(s.rankme_c)`. `rankme`
returns NaN when Σs = 0, which is a fully collapsed, constant embedding.

**Why it matters.** A run that collapses exactly loses those snapshots from its own early-rank
slope and C6, the very runs that low μ predicts. The count (`early_rank_n_points`) is computed
but not exported by the scorecard.

**Why only disclosure.** Exact collapse is unlikely in float32, and the point count would show
it. This is outside `analysis/`. It is listed because the slope feeds H4 and H5.

### 2.6 Tree row 4's label names C6 whatever control decided (#72) — disclosure only

**The text.** RD-B10 fires row 4 for any H5 ≠ pass and asks the scorecard to name the deciding
control(s). The code does both.

**The code.** The row label is 05's fixed string, "H1+H2 pass, H5 fails (1-epoch diagnostic ties
μ)", with the framing "honest demotion: mediator chain is the headline".

**Why it matters.** The prereg's own reframe is tied to **C6** parity (pr:1111–1114). P8: H5
falsified by C1 alone prints the C6 label, with a correct note underneath ("decided by C1"). No
verdict changes, but a reader of the tree table alone gets a false sentence. The controller's
provisional ruling B3 already requires the label and framing to name the actual control(s).

### 2.7 Realized unstable-mode count not reported (#57) and the budget-censored flag (#70) — disclosure only

**What the text promises.** Both are promised as reported or flagged:

- pr:1835–1839, the per-cell realized count and its κ = 2 and t = epoch 2 secondaries;
- pr:2030–2032, a cell where every S seed hits the cap is flagged as budget-censored.

**Where they stop today.**

- **The realized count.** `trajectory_summary` computes all four counts per run. Only the κ = 1,
  t = 5 count reaches `results.csv`, and only per run. The per-cell float mean (A48) and the
  secondaries appear nowhere.
- **The budget-censored flag.** `results.csv` has `stopped_by` per run, but no analysis code
  reads it for the flag, and `grid.csv` omits the column.

**Why they matter.** Neither feeds a verdict. Adding either after P7 is a change to reporting
code under the HEAD freeze, so it should be ruled on before P7.

### 2.8 Exclusion order and wording in H2 (#18, #24) — cosmetic

**The order.** The code checks one-sided before the edge rule. 04 §7.3 applies the edge rule
"first" and one-sided "otherwise". Both exclude the domain, so only the printed reason can
differ, and only when both apply. Amendment 1 records that no domain is one-sided, so this
cannot happen on the frozen grid.

**The wording.** The scorecard prints `excluded (one_sided)` where the prereg says "untestable
after G3".

### 2.9 A false sentence in the prereg's own rationale (#9) — the code matches; the paper should disclose it

**What the prereg says.** pr:776–778 justifies the full-data rule for an undefined domain: "a
constant d within a domain is constant in every replicate too, so the CI is already a two-domain
CI".

**Why that is false.** Under the pre-registered *seed-level* bootstrap, each replicate resamples
every cell's runs, so the replicate d* are no longer constant. P10 made all six audio cells
bit-identical, so d is constant and ρ_AU is undefined on the full data. ρ_AU* was then defined in
**400 of 400** replicates.

| | Domains it covers | Value |
|---|---|---|
| Pooled point | TS and tabular | 0.858 |
| CI | TS, audio and tabular | [0.240, 0.869] |

The CI's upper end sits just above the point.

**Why the code is still right.** It implements both rules exactly as written: the replicate rule
of Q6 and the executor reading for the full data. Only the sentence claiming they agree is wrong.

**Why it is unlikely to matter.** It needs a domain whose d is exactly constant on the full data,
which continuous accuracies make practically impossible. A domain undefined because it has
fewer than 2 complete cells stays undefined in every replicate, so there the claim holds. This
is a disclosure item for the paper's appendix, not a code fix.

---

## 3. Probe record (synthetic inputs only)

Run as
`CUDA_VISIBLE_DEVICES= nice -n 19 .venv/bin/python -I -B probes.py <ids>`
from the scratchpad, with the main venv read-only. Abridged output:

```
P1a pooled of {ts 0.5, audio 0.5, tab -0.9} (9/6/9)          -> -0.024999999999999984
P1b _h1_verdict(rho, pooled, lower=+0.01)                     -> 'pass'
P2a H1 lower bound exactly 0, two domains >= 0.5              -> 'falsified'
P2b H1 lower bound 5e-10 (RD-B9 tie)                          -> 'falsified'
P2c H1 rho_dom = 0.5 - 5e-10 in 2 domains, lb 0.1             -> 'pass'
P2d H1 undefined pooled                                       -> 'not_supported'
P2e H2 11 resolvable, 2 scored BA 0.8 LB 0.6                  -> 'underpowered'
P2f H2 12 resolvable, 2 scored, LB 0.5 both                   -> 'falsified'
P2g H2 12 resolvable, 2 scored, one LB 0.5, BA 0.8 both       -> 'pass'
P2h H2 12 resolvable, 1 scored                                -> 'underpowered'
P3  stratified BA*, all predicted positive (min, max)         -> (0.5, 0.5)
P4a hybrid with lo == 0 (resolvable?)                         -> (0.0, False)
P4b hybrid with lo == 2e-9 (resolvable?)                      -> (2.0e-09, True)
P4c Hedges J(6)                                               -> 0.8686266878274125
P5a H3 all components 0, 2 mismatches, H1 pass                -> 'falsified'
P5b H3 all components 0, 2 mismatches, H1 not pass            -> 'not_estimable'
P5c H3 share 0.6 exactly, 2 matches                           -> 'pass'
P5d H3 sigma2_bc == sum of mains                              -> (not dominant, 'not_supported')
P5e H3b order, b2 > b3 by 5e-10                               -> 'mismatch'
P6a _link(0.75, lo=-0.01)                                     -> 'fails'
P6b _link(0.39, lo=nan)                                       -> 'fails'
P6c _link(0.5, lo=nan)                                        -> 'undefined'
P6d _link(0.7, lo=0.1) / P6e _link(0.69, lo=0.1)              -> 'holds' / 'indeterminate'
P6f _mediation(0.05, nan)                                     -> 'uninformative'   (RD-B7: undefined)
P6g _mediation(0.4, 0.3)                                      -> 'holds' (tie at the margin)
P7a H5 paired drop, audio NaN                                 -> (0.45, ('audio',))
P7b _falsifies(0.0), (5e-10), (nan)                           -> (True, True, False)
P7c _clears(0.10-5e-10, .01), (0.0999, .01), (nan, .01)       -> (True, False, False)
P7d order_band(10000, .025), (10000, .10)                     -> ((219, 281), (941, 1059))
P8a tree_paths, H1+H2 pass, H5 falsified by C1 only           -> ['H1+H2 pass, H5 fails (1-epoch diagnostic ties μ)']
P8b deciding_controls                                         -> ('C1',)
P9c realized-count column in predictors.csv / benefit.csv     -> []
P10 audio cells bit-identical: rho_dom                        -> ts 0.783, audio nan, tab 0.933
P10 rho_pooled; CI; replicates with audio rho* defined        -> 0.858; (0.240, 0.869); 400 of 400
```

**The existing tests.** `tests/analysis` ran once at `5b64eab`, on CPU, at `nice -n 19`, with
`-p no:cacheprovider -B`, after confirming that no other pytest was running. Result: **362
passed, 1 deselected (419 s), exit 0**. Nothing was written to the main checkout.

This audit's findings do not depend on that result. The existing tests pin the code's chosen
readings, so they pass with #4 in place. Only a test written against the prereg's own wording,
such as P1, can catch a reading that differs from it.

---

## 4. Comparison with the earlier report's 11 discrepancies

**Source.** `docs/paper/drafts/reports/2026-11-30-results-template-report.md` §2, read **after**
this audit's own pass was written down. The own-pass list was recorded in the scratchpad at
10:38Z, before §2 was opened.

**Independence caveat.** The wave-3 context file, read before the audit, already named the
topics of A3 (the H1 pass clause), B3 (tree row 4) and C4 (anchor-OK wording) through its
controller rulings. Those three are therefore not fully independent confirmations.

| Earlier item | This audit | Note |
|---|---|---|
| **A1** budget-censored flag not computed | **confirmed** (#70) | **Missed by this audit's own pass**, which scoped §10.7 as training protocol. Verified after reading: pr:2030–2032; no analysis code computes it; `GRID_COLUMNS` omits `stopped_by` (`results.csv` has it, so it can be derived from there, not from the exports). |
| **A2** realized count and secondaries not reported | **confirmed, with a correction** (#57) | Found independently. "Neither computed nor exported" overstates it. `trajectory_summary` computes all four counts per run, and the κ = 1/t = 5 count is in `results.csv` per run. What is missing is the per-cell mean (A48) and any report of the κ = 2 and t = 2 secondaries. |
| **A3** H1 "estimate > 0" not checked | **confirmed** (#4) | Found independently, though the topic was pre-named. Same mechanism. This audit classes it "can change a verdict" (narrow region, low likelihood). The earlier "Low" is compatible. |
| **A4** order of the H2 exclusion reasons | **confirmed** (#18), cosmetic | Seen during the own pass but not logged as a discrepancy, because the prereg's numbered list states no evaluation order. 04 §7.3's "first … otherwise" does. |
| **B1** H3 falsified before not_estimable | **confirmed as a fact** (#30, P5a/P5b) | Characterization qualified. prereg-v1 contains **two** unconditional sentences that both hold in that case: the Q5 gloss's "not estimable" and the falsification clause's "mismatch in ≥ 2 domains while H1 holds". RD-B6 resolves a conflict inside prereg-v1 rather than departing from a single rule. Disclosure stands. |
| **B2** H4 pass does not read L2 | **confirmed as a fact** (#41) | Characterization qualified. prereg-v1 calls H4's falsifiers "localizing, not global" (pr:1075) and defines no overall H4 verdict, so RD-B7 fills a gap. A pass beside a per-domain mechanism null is consistent with "not global", but the paper must say both. |
| **B3** tree row 4 fires for any H5 ≠ pass under a C6 label | **confirmed** (#72) | Found independently, though the topic was pre-named. The row condition matches RD-B10 (#71). The label is the problem. |
| **C1** full positive (row 3) does not read L1/L2 | **confirmed as a code fact** | `tree_paths` row 3 = H1 ∧ H2 ∧ H5. This matches RD-B10. The conflict is with ED §9 and outline B1, not with the prereg, so it is outside a prereg-fidelity count. |
| **C2** row 2 fires on a mechanism null in any one domain | **confirmed as a code fact** | Matches RD-B10. The conflict is with outline B4 ("L1 holds everywhere"), outside the prereg. |
| **C3** "H1 holds, H5 fails" unreachable as named | **confirmed as a code fact** | Row 4 needs H1 ∧ H2 (RD-B10, 05's own row text). RQ §5's table names the case on H1 alone. Outside the prereg. |
| **C4** what anchor OK shows | **confirmed** for the scorecard docstring and note (scorecard.py:53–56, 753) | Seen independently in the docstring, though the topic was pre-named. ED §9 and RQ §5 were verified to carry "proves our code is sound" / "proves it is the domain, not our code". The prereg defines anchor OK only as a qualifier. |

**Tally against the 11.**

| | Count | Items |
|---|---|---|
| Confirmed | 11 | all |
| Refuted | 0 | — |
| Factual correction | 1 | A2 |
| Characterization qualified | 2 | B1, B2 |
| Confirmed as code facts but outside prereg fidelity | 3 | C1–C3 |
| Missed by this audit's own pass | 1 | A1 |

**New here (not among the 11).**

1. #29: the H3b 1e-9 tie band (RD-B9 applied beyond its scope). Disclosure.
2. #33: H3's degenerate-cell exclusion and s* = 0 replicate discard rest on an unfrozen ruling.
   Disclosure.
3. #38: the H4 mediation label is `uninformative` where RD-B7 says `undefined`. Cosmetic,
   verdict-invariant.
4. #24: an excluded H2 domain is not worded "untestable after G3". Cosmetic.
5. #56: the mediator slope skips non-finite RankMe snapshots silently. Disclosure; outside
   `analysis/`.
6. #9: the prereg's rationale at pr:776–778 is false. The code is right; disclose in the paper.

---

## 5. Requests to owners (this audit edits nothing else)

| Owner | Request |
|---|---|
| U (`fix/analysis-prereg`) | #4: add `above(rho_pooled, 0)` to H1's pass, per the provisional ruling. #72: make the row-4 label name the deciding control(s). The next two are for the controller to rule on before P7: #57 and #70 as report-only additions; #33's rules frozen by amendment or disclosed in the scorecard header. #29: either disclose RD-B9's use in H3b or compare H3b exactly, as pr:1053 says. |
| V1 (results template, framing) | Template guard G-H1-1 already covers #4. Add a disclosure sentence for #9 (prereg rationale) and for #33 if it fires. Row 4's framing must follow the deciding control, not the label. |
| V2 (appendix-preregistration) | List #9, #29, #33 and #56 as known deviations or clarifications. List B1 and B2 as RD-B6 and RD-B7 resolving gaps in prereg-v1. |
| Controller | Rule on #57 and #70 before P7, because adding them later is a change to reporting code. |
