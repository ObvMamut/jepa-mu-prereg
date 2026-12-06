# Draft — §5 Results

**Status.** Filled on 2026-12-03 from the pre-committed template
`docs/paper/drafts/results-template.md`, after the final scorecard ran once at `main` `6c99ac8`
(gate ledger Entry 22). The template's sentences were fixed before any result. Here they are filled,
never reworded: each sentence was selected by the verdict string printed in `results/scorecard.md`
(template §0.5), each field was copied by the template's §0.4 rules, and every clause whose trigger
holds was appended in the listed order. The template's IDs, triggers, untaken alternatives and notes
are dropped. The fill record, with the digests and the framing, is the template's §11. At the fill
no sentence was reworded. Since then four sentences were changed after the fill, each logged in the
template's §11 (rows 1–4; row 1 amended in the M7 fix round of 2026-12-06).

**Sources.** All of them are committed on `main` at `6729769`. Each digest was re-hashed before
anything was copied and matches gate ledger Entry 22.

| File | sha256 |
|---|---|
| `results/scorecard.md` | `83d3f94a1ab8e342b202ebefa32139787eb7e7f036c1bc1fbfef25d4356701f0` |
| `results/grid.csv` | `9a204dcd70f9785e94c6dd3b801533d1303f80a4c475625ce59d70b66456167c` |
| `results/benefit.csv` | `06f57f1d064309e473127c813dd263c176527ca20592a28e8fb37bf1de892737` |
| `results/predictors.csv` | `14b3329ddbda9b11a8cc82152ae43729d9df8c261c682f967c8309a55166688a` |
| `results/diamond_fields.json` | `089c7944a72d0c7ff7f9c5bcb259c352cba573fc31f099f6b0f1e2ba5a2e8d5b` |
| `docs/paper/exploratory/e1/out/e1.json` (E1 at `18fe632`) | `ff44c443543bf98dfa61cef5f96506ee726d21ed99ac1bffb57b9ef8bcdaa080` |
| `docs/paper/exploratory/e2/out/e2_summary.json` (E2 at `39e5c92`) | `2a61cb28ca1b354701ee2add6f6cebc3d0556d057a27672a6f954824940f851f` |
| `docs/paper/exploratory/e5/out-g/e5_summary.json` (E5's second run, at `29ee682`; on `main` at `69055a2`) | `6626d0c072f3c7ef6a2dfe6a34314c428dc842aed608fd0f6ae16ce00d5370e9` |

**What is where.**

- §5.1 to §5.6 and the decision tree are the paper's §5. The LaTeX build typesets them.
- The part headed "Appendix C" holds the template's §8 outputs: the global gate,
  frac_unstable_eq, the realized count, exploratory analyses E1, E2 and E5, the as-implemented
  rules and the context endpoints. Since M7 (2026-12-06) the build typesets that part as the
  paper's Appendix C, with D26's disclosure table after the E5 block.
- **Deviations since the fill** (template §11; Appendix A §A.4.7): 1, the H5 paragraph's C6
  clause (amended in the M7 fix round: the clause "; the data do not show control C6 ranking
  benefit as well as |U|" is deleted, and a sentence says why the pre-registration's third
  consequence of parity is not drawn); 2, an added §5.1 sentence on the sign of Δ; 3, the §5.4.1
  pointer; 4, the key "W3" → "r2 W3" in Appendix C's E2b clause (made in `0fea24f`, logged in the
  fix round).
- **Exploratory analysis E5** is filled from its second run, which has reading G, as template §8
  and §0.6 require. That run's `readings.P` and `readings.E` equal the first run's. The GPU-hours
  are D26's charge (`docs/paper/exploratory/d26/out/env.json`, `budget.charged_gpu_h`), which gate
  ledger Entry 23 records.
- The abstract's confirmatory sentence belongs to `abstract.md`, and the framing to the
  Discussion. Neither file is edited here. The template's §11 records the framing.

**Typography.** Cell IDs are set in code font, as the template's own sentences set them.
Numbers are the scorecard's printed strings, minus signs included. The two seed SDs in §5.1,
which the scorecard does not print, are `benefit.csv`'s `s_p` at 4 decimals. The exploratory
numbers follow §0.4's rule for them.

## 5.1 The benefit grid — Figures F2 and F2b

The grid has 24 cells: 3 backbones × 8 datasets, 9 time-series, 6 audio and 9 tabular (gate 3 dropped no slot; amendment 1). Of these, 24 have a complete seed set and a defined hybrid interval, 0 are incomplete, and 0 are complete but have an undefined hybrid interval (Figure F2).

19 of the 24 cells are sign-resolvable: their hybrid 95% interval for Δ, Δ̂ ± t₀.₉₇₅,df · SE, excludes 0 strictly (5 of 9 time-series, 6 of 6 audio, 8 of 9 tabular cells; Figure F2, heavy outline).

All 19 sign-resolvable cells have Δ̂ < 0: in each, the Arm P runs' mean test top-1 is below the Arm S runs'. Over all 24 cells, Δ̂ < 0 in 23; the exception, `forda__b3` (Δ̂ = 1.4411), is not sign-resolvable (Figure F2).

The retrieval audit flagged no Arm P primary as degenerate (prereg §10.3).

2 cells have an arm seed SD above the 4-point review trigger (`pendigits__b1` (Arm P, 6.8638) and `sc35__b1` (Arm P, 14.4789)). The trigger opens a review that may only look for a bug or record a fact. It changed no threshold, seed or arm (05 §4.4; gate ledger Entries 15 and 17). Power was planned at seed SDs of about 1–2 pts (threat S2).

3 cells are budget-censored: all five Arm S seeds stopped at the compute cap before plateauing (`audiomnist__b1`, `pendigits__b1` and `sc35__b1`), so Δ there is benefit over a compute-limited baseline (prereg §10.7; threat C3). Counting Arm S's runaway guard (`hard_ceiling`) as the cap as well would flag `audiomnist__b1`, `pendigits__b1` and `sc35__b1`. The flag above counts the compute cap only, the stop the pre-registration names. Neither enters a verdict or a statistic.

Δ_fix, Arm P seed 0's linear test accuracy at the fixed horizon H_fix minus the mean of the five Arm S primaries, is a point estimate with no CI (RD-C2). It is available for 24 cells. It is reported per cell in Appendix C and enters no hypothesis.

Each cell's Arm R floor, the linear-probe accuracy of a frozen random-initialisation encoder averaged over its 3 Arm R runs (up to 3), is shown in Figure F2b. It is context and enters no hypothesis.

## 5.2 H1 — within-domain rank transport (confirmatory) — Figure F3

H1 is falsified: the pooled estimate's 95% CI, [-0.0107, 0.6233], has its lower bound at or below 0. Within domains, ρ(|U|, d) = 0.4667 (time series), -0.7143 (audio) and 0.5667 (tabular), and the pooled estimate is ρ_pooled = 0.2089 (Figure F3).

Leave-one-dataset-out ranges of ρ (report only): time series [0.4857, 0.5429], audio [-1.0000, -0.5000], tabular [0.1429, 0.7143]. Audio has two datasets, so its range takes values in {−1, −½, ½, 1} and is not interpreted (prereg §10.6). F3's per-domain whiskers are these leave-one-dataset-out ranges, not CIs. H1 files a CI for the pooled estimate only.

At the planned seed noise, H1's power is 0.44 at a true within-domain ρ of about 0.6 (prereg §10.6), so a non-pass at moderate true correlations is weak evidence of absence.

|U| is the initialisation-time count. It is saturated (unstable fraction ≥ 0.99) in 10 of the 24 primary cells. Within every domain it orders no pair of cells oppositely to the mode dimension n_data · n_pred, and differs from it only by breaking that dimension's ties, a fact established from the filed predictions before any result (`exploratory-plan.md` §3). This grid therefore cannot show |U| carrying ranking information beyond that dimension. H5 (§5.6) tests the data-side and predictor-side counts one at a time, and exploratory analysis E1 compares |U| with their product.

The filed standard deviation of |U| covers the predictor-side draws only. In exploratory analysis E3, one alternate data-side draw moved |U| by a median of about 4.5 filed standard deviations, and by up to about 27, in the cells with a nonzero filed SD. No within-domain ordering of |U| changed (`exploratory-plan.md` §5).

## 5.3 H2 — balanced sign prediction (confirmatory) — Figure F4

H2 is underpowered: 0 domains are scored (none), fewer than the 2 that the pre-registration requires. It is reported as underpowered, never as support, and no sign-accuracy claim is made (prereg §5 H2; Figure F4).

H2 was expected to be declared underpowered unless benefits are about 3 points or more in most cells of at least two domains (prereg §10.6). The per-cell standard errors of Δ (`delta_se`, Appendix B) are reported against the planned 0.9–1.5-point envelope (outline §4, B7).

In time series, the resolvable cells all have the same true sign, or none is resolvable, so balanced accuracy is undefined and the domain is excluded (edge rule). In audio, the resolvable cells all have the same true sign, or none is resolvable, so balanced accuracy is undefined and the domain is excluded (edge rule). In tabular, the resolvable cells all have the same true sign, or none is resolvable, so balanced accuracy is undefined and the domain is excluded (edge rule).

## 5.4 H4 — the mediator chain, and the anchor qualifier — Figures F5 and F8

In time series, L1 fails (ρ(|U|, early-rank slope) = -0.6667, 95% CI [-0.9527, 0.4743]), L2 fails (ρ(slope, d) = -0.6167, CI [-0.9412, 0.3096]), and the mediation inequality holds (|ρ(slope, d)| − |ρ(|U|, d)| = 0.1500, CI [-0.3988, 0.3626]; ρ(|U|, d) = 0.4667). The signs of ρ(|U|, d) and ρ(slope, d) disagree.

In audio, L1 fails (ρ(|U|, early-rank slope) = 0.0286, 95% CI [-0.4924, 0.0286]), L2 fails (ρ(slope, d) = -0.3714, CI [-0.9429, 0.6571]), and the mediation inequality fails (|ρ(slope, d)| − |ρ(|U|, d)| = -0.3429, CI [-0.6857, 0.8286]; ρ(|U|, d) = -0.7143). The signs of ρ(|U|, d) and ρ(slope, d) agree.

In tabular, L1 fails (ρ(|U|, early-rank slope) = -0.5167, 95% CI [-0.9527, -0.3038]), L2 fails (ρ(slope, d) = 0.1000, CI [-0.5500, 0.4603]), and the mediation inequality fails (|ρ(slope, d)| − |ρ(|U|, d)| = -0.4667, CI [-0.7355, 0.2667]; ρ(|U|, d) = 0.5667). The signs of ρ(|U|, d) and ρ(slope, d) agree.

H4 returns a theory-scoping null: in time series, audio and tabular, L1 fails (ρ = -0.6667 below 0.4, ρ = 0.0286 below 0.4 and ρ = -0.5167 below 0.4), so the initialisation-time count |U| does not rank realized early collapse there (Figure F5).

This design cannot tell 'the initialisation-time estimator is the wrong instrument here' from 'the theory does not transport here'. The paper states both readings. The counts were also computed on data that only loosely satisfies the theory's decoupling assumption (decoupling residuals 0.031–0.36 on the primary rows, filed at P0 in `prereg/predictions-v1.csv`, column `decoupling_residual`).

The rank mediators are instruments with their own failure modes: effective rank can rise while a representation degrades (threat C5). Each link verdict inherits them.

### 5.4.1 Anchor OK

Anchor OK does not hold: the early-rank-slope CI of `cifar100__b1` reaches 0 or below ([-0.9907, 0.0264]). The tree's theory-scoping row therefore cannot hold, even where L1 fails (RD-B10; Figure F8).

With three seeds and 10,000 replicates, each anchor's lower bound is the smallest of its three seed slopes (digest B T12), so anchor OK amounts to all three seeds' slopes being positive.

The anchor therefore does not make an implementation fault less likely. The evidence for the implementation rests on the oracle comparison and the clean-room re-implementations alone (Appendix A.9.2).

## 5.5 H3 — factorization and the backbone ordering — Figure F6

H3 is falsified: the benefit grid is interaction-dominated: the backbone × dataset interaction component, σ²_BC = 190.0795, exceeds the two main effects combined (σ²_B = 0.0000, σ²_D = 53.7057), and the main-effect share is 0.2203 (95% CI [0.0000, 0.6735]). Our filed counts are, to within 0.2 % of their variance, additive in log across dataset and backbone (§4.2.4), so they cannot follow a benefit grid dominated by interactions. The count in general can, so this is a property of our initialisation, not of the theory (Figure F6).

Components: σ²_B = 0.0000, σ²_D = 53.7057, σ²_BC = 190.0795 (zeroed: `sigma2_b`), with v̄ = 0.4809 as the known within-cell error. Shares: backbone 0.0000, dataset 0.2203, interaction 0.7797 (2,000-replicate bootstrap CIs in F6). Inference is conditional on the grid's 8 datasets (prereg §5 H3).

H3b per domain: time series mismatch, audio mismatch and tabular mismatch. An undefined order counts as neither a match nor a mismatch. Two backbone effects within 10⁻⁹ of each other are a tie, and a tie counts as a mismatch.

H3 is secondary and cannot rescue a failed confirmatory family (04 §7.7).

## 5.6 H5 — the count against the trivial controls — Figure F7

Dataset size (log₁₀ n_train) (control C1): Δρ̂ = -0.1898, one-sided 90% lower bound -0.2169; |U| is not shown to beat it.

Spectral-decay slope (control C2): Δρ̂ = 0.1067, one-sided 90% lower bound -0.1227; |U| is not shown to beat it.

Intrinsic dimension (the MST log-log slope m) (control C3): Δρ̂ = -0.0712, one-sided 90% lower bound -0.1840; |U| is not shown to beat it.

Data-side-only μ (control C4): Δρ̂ = 0.1741, one-sided 90% lower bound 0.0016; cleared.

Predictor-side-only μ (control C5): Δρ̂ = -0.0567, one-sided 90% lower bound -0.2188; |U| is not shown to beat it.

One-epoch RankMe slope (control C6): Δρ̂ = 0.1866, one-sided 90% lower bound -0.0909; |U| is not shown to beat it.

H5 is falsified: against control C1, control C2, control C3, control C5 and control C6, the paired-bootstrap one-sided 90% lower bound of Δρ = ρ_pooled(|U|) − |ρ_pooled(control)| is at or below 0, so |U| is not shown to beat them (Figure F7). Against the one-epoch diagnostic (control C6), |U| is ahead at the point estimate but is not shown to beat it (Δρ̂ = 0.1866, one-sided 90% lower bound -0.0909). The pre-registration reads "any control ties or beats μ" as "μ is not shown to beat it" (prereg §5 H5), so it scores this as one-epoch parity, and by the pre-registration that parity removes the 'before any training' headline. The pre-registration's further consequence of one-epoch parity, that collapse diagnostics rather than the a-priori theory carry the predictive power (prereg §5 H5), is not drawn here: control C6's own pooled correlation with benefit is near zero (|ρ_pooled| = 0.2089 − 0.1866 = 0.0223). The mediator-chain lead that the pre-registration attaches to this parity belongs to the pre-declared framing in which H1 and H2 both pass; this paper's framing is the decision tree's, below.

Control C4 is 1,024 in every audio cell, so its Spearman there is undefined. The audio domain is dropped from both sides of the comparison of |U| with control C4, which becomes (9 ρ_TS + 9 ρ_TAB)/18 (prereg §8).

Controls C1–C4 are dataset-level, so they tie across a dataset's three backbones and are limited by ties within a domain by construction. Control C5 is the comparison on μ's predictor-side axis.

Within a domain, the ranking of |U| is already close to the product of controls C4 and C5 (ρ(count, C4 × C5) = 1.000, 0.956 and 1.000 at P0; prereg §8). The pre-registration names this as the likely reason for failing against either.

71 of 10,000 replicates had no defined domain for control C1 and were discarded. 71 of 10,000 replicates had no defined domain for control C2 and were discarded. 71 of 10,000 replicates had no defined domain for control C3 and were discarded. 120 of 10,000 replicates had no defined domain for control C4 and were discarded.

The lower bound for control C4 is Monte-Carlo-fragile (band [-0.0045, 0.0108] straddles 0). The verdict stands as computed (RD-B2).

H5 is secondary (04 §7.7).

## The decision tree

L1 fails in time series, audio and tabular, but the pre-registered anchor qualifier is not met, so the tree does not read this as a theory-scoping null. The L1 failure is reported as an H4 result only (05 §8.1).

Tree row 5 holds: the confirmatory pair did not both pass (H1 is falsified, H2 is underpowered), so the result is reported as mixed (prereg §10.6).

Tree row 6 holds: the grid is interaction-dominated (H3, §5.5).

## Appendix C: Secondary, exploratory and context outputs

### The fixed-horizon benefit Δ_fix, per cell

Each cell's Δ_fix (§5.1) beside its primary Δ, both in points, as the scorecard's per-cell benefit table prints them. Δ_fix is a point estimate with no CI (RD-C2), and it enters no hypothesis.

| Cell | Domain | Δ (pts) | Δ_fix (pts) |
|---|---|---|---|
| `adult__b1` | tabular | -0.4470 | -0.1979 |
| `adult__b2` | tabular | -0.5872 | -0.3529 |
| `adult__b3` | tabular | -0.0764 | -1.1787 |
| `audiomnist__b1` | audio | -41.2422 | -0.4033 |
| `audiomnist__b2` | audio | -8.1781 | -1.0133 |
| `audiomnist__b3` | audio | -8.1793 | -4.1589 |
| `elecdev__b1` | time series | -13.6789 | 0.4928 |
| `elecdev__b2` | time series | -2.4554 | -2.0101 |
| `elecdev__b3` | time series | -1.1303 | 1.6997 |
| `forda__b1` | time series | -13.5758 | -0.7727 |
| `forda__b2` | time series | -4.1801 | -0.7626 |
| `forda__b3` | time series | 1.4411 | 3.1667 |
| `helena__b1` | tabular | -6.1041 | -0.2260 |
| `helena__b2` | tabular | -9.5621 | -4.2012 |
| `helena__b3` | tabular | -2.1309 | 0.7434 |
| `jannis__b1` | tabular | -5.3728 | 0.6409 |
| `jannis__b2` | tabular | -8.1934 | -4.2770 |
| `jannis__b3` | tabular | -4.4820 | -3.4430 |
| `pendigits__b1` | time series | -18.0319 | -0.2249 |
| `pendigits__b2` | time series | -2.1879 | -2.2927 |
| `pendigits__b3` | time series | -1.6619 | -0.8996 |
| `sc35__b1` | audio | -68.1024 | -2.4141 |
| `sc35__b2` | audio | -48.8529 | -2.8072 |
| `sc35__b3` | audio | -45.8499 | -30.3771 |

### The global gate (secondary, demoted)

The demoted global gate is not met: ρ_global = -0.0930, below 0.7. Its disattenuated companion is -0.1037, with split-half reliability R̂ = 0.8058 from the 30 pinned seed splits (1P+3S | 2P+2S). The two halves differ in arm composition, while the Spearman–Brown correction assumes equivalent halves (04 §7.6, the unequal-half caveat). The gate never falsifies the headline on its own (prereg §10.6).

### frac_unstable_eq (exploratory)

Exploratory, added after P0 and before any benefit existed: frac_unstable_eq, the unstable fraction at the theory's equilibrium predictor scale, has Spearman ρ with d of 0.7000 (time series), -0.7714 (audio) and 0.4667 (tabular), pooled 0.2446 (95% CI [0.0128, 0.6445]). It has no threshold and no verdict, enters no H1–H5 decision and is never promoted (prereg §10.6).

### The realized unstable-mode count (pre-listed secondary)

The realized unstable-mode count, the number of directions of the centred embedding spectrum whose singular value at epoch t exceeds κ times its value at initialisation, both sorted in descending order (Eq. 19), averaged over each cell's three Arm P seeds, is reported per cell in Appendix C for κ = 1 at the end of epoch 5, the pre-listed count, and for its two pre-listed secondaries, κ = 2 at epoch 5 and κ = 1 at epoch 2 (prereg §10.5). It is reported and never promoted: it enters no verdict. The code also computes κ = 2 at epoch 2, a combination the pre-registration did not list. It is not reported here; any later report of it is exploratory.

Per cell, as the scorecard prints them, beside the filed count |U|:

| Cell | Domain | \|U\| (filed) | κ = 1, epoch 5 (the count) | κ = 2, epoch 5 | κ = 1, epoch 2 |
|---|---|---|---|---|---|
| `adult__b1` | tabular | 7731.765625 | 1.0000 | 0.0000 | 1.0000 |
| `adult__b2` | tabular | 10388.34375 | 2.0000 | 0.0000 | 1.3333 |
| `adult__b3` | tabular | 20602.890625 | 11.0000 | 3.3333 | 1.0000 |
| `audiomnist__b1` | audio | 98201.921875 | 5.0000 | 0.6667 | 3.3333 |
| `audiomnist__b2` | audio | 131005.40625 | 90.6667 | 19.3333 | 20.3333 |
| `audiomnist__b3` | audio | 261599.96875 | 15.0000 | 0.3333 | 1.3333 |
| `elecdev__b1` | time series | 9216 | 2.0000 | 0.0000 | 1.0000 |
| `elecdev__b2` | time series | 12288 | 26.6667 | 3.6667 | 3.3333 |
| `elecdev__b3` | time series | 24576 | 10.3333 | 2.0000 | 1.0000 |
| `forda__b1` | time series | 46714.0625 | 1.6667 | 0.0000 | 1.0000 |
| `forda__b2` | time series | 63029 | 4.0000 | 0.0000 | 3.0000 |
| `forda__b3` | time series | 122650.625 | 1.0000 | 0.0000 | 1.0000 |
| `helena__b1` | tabular | 1831.375 | 166.0000 | 99.3333 | 2.0000 |
| `helena__b2` | tabular | 2869.359375 | 33.3333 | 8.0000 | 4.6667 |
| `helena__b3` | tabular | 5131.640625 | 4.3333 | 0.0000 | 2.0000 |
| `jannis__b1` | tabular | 4454.671875 | 151.6667 | 94.0000 | 3.6667 |
| `jannis__b2` | tabular | 6349.765625 | 12.6667 | 7.0000 | 3.6667 |
| `jannis__b3` | tabular | 12085.078125 | 10.3333 | 3.6667 | 4.6667 |
| `pendigits__b1` | time series | 1470.1875 | 0.6667 | 0.0000 | 0.6667 |
| `pendigits__b2` | time series | 2016.5625 | 3.0000 | 0.0000 | 0.0000 |
| `pendigits__b3` | time series | 3734.078125 | 10.3333 | 0.0000 | 0.3333 |
| `sc35__b1` | audio | 98299 | 190.0000 | 187.6667 | 191.0000 |
| `sc35__b2` | audio | 131072 | 128.0000 | 49.0000 | 81.0000 |
| `sc35__b3` | audio | 261797.90625 | 16.0000 | 0.0000 | 7.3333 |

### Exploratory analysis E1: |U| against the mode dimension

Exploratory analysis E1: Δρ̂_E1 = -0.0520, one-sided 90% lower bound -0.0682. The count's ranking of benefit is not separable from the dimension product, so any H1 or H5 success is equally explained by dimension. This reading was fixed before any benefit existed: in 2,712 of H5's 10,000 replicates, |U| and the mode dimension order the cells identically within every domain, so the lower bound cannot exceed 0 whatever the benefits. Exploratory analysis E1 therefore cannot show separation on this grid; it is reported, and it decides nothing. ρ_pooled(n_modes) = 0.2610 (95% CI [0.0425, 0.6354]). Before any result, the filed predictions fixed that on the complete grid, without exact ties in d, Δρ̂_E1 cannot exceed 0.096 (`exploratory-plan.md` §3).

### Exploratory analysis E2: where e\* sits, and whether L2 and control C6 ride on it

Exploratory analysis E2a: Arm P's primary checkpoint e\* is inside or at the end of warm-up (e\* ≤ W_ep) in 45 of 72 Arm P runs. 17 of the 24 cells have at least one such seed, and 13 have all three. For Arm S, whose e\* is the epoch of the best validation accuracy, the counts are 22 of 120 runs, 7 cells with at least one such seed and 3 with all five. The e\* table (Appendix C) contains no benefit and no μ. It is an engineering fact about the stopping rule, so it has no reading rule.

The e\* table gives, per cell, W_ep and, seed by seed, each arm's primary checkpoint e\* and stop epoch: Arm P's seeds 0–2 and Arm S's seeds 0–4, from exploratory analysis E2's `docs/paper/exploratory/e2/out/e2a_cells.csv`.

| Cell | W_ep | Arm P e\* | Arm P stop | Arm S e\* | Arm S stop |
|---|---|---|---|---|---|
| `adult__b1` | 20 | 9, 9, 8 | 60, 60, 60 | 4, 5, 3, 8, 12 | 60, 60, 60, 60, 60 |
| `adult__b2` | 20 | 8, 8, 8 | 60, 60, 60 | 14, 13, 6, 13, 10 | 60, 60, 60, 60, 60 |
| `adult__b3` | 20 | 3, 4, 3 | 60, 60, 60 | 8, 9, 4, 4, 3 | 60, 60, 60, 60, 60 |
| `audiomnist__b1` | 5 | 3, 4, 3 | 15, 15, 15 | 18, 15, 14, 13, 17 | 19, 19, 19, 19, 19 |
| `audiomnist__b2` | 5 | 9, 6, 4 | 19, 16, 15 | 9, 19, 14, 14, 12 | 19, 29, 24, 24, 22 |
| `audiomnist__b3` | 5 | 7, 6, 7 | 17, 16, 17 | 30, 27, 21, 14, 16 | 32, 32, 31, 24, 26 |
| `elecdev__b1` | 15 | 11, 13, 14 | 45, 45, 45 | 54, 41, 29, 28, 54 | 60, 60, 59, 58, 60 |
| `elecdev__b2` | 15 | 45, 50, 43 | 75, 80, 73 | 39, 54, 53, 58, 42 | 69, 84, 83, 88, 72 |
| `elecdev__b3` | 15 | 30, 43, 40 | 60, 73, 70 | 42, 22, 36, 14, 11 | 72, 52, 66, 45, 45 |
| `forda__b1` | 15 | 15, 14, 12 | 45, 45, 45 | 27, 25, 19, 25, 36 | 57, 55, 49, 55, 57 |
| `forda__b2` | 15 | 31, 175, 138 | 61, 205, 168 | 19, 18, 12, 34, 37 | 49, 48, 45, 64, 67 |
| `forda__b3` | 15 | 104, 108, 69 | 134, 138, 99 | 11, 42, 34, 33, 34 | 45, 72, 64, 63, 64 |
| `helena__b1` | 11 | 5, 5, 5 | 32, 32, 32 | 17, 18, 20, 18, 15 | 35, 30, 36, 28, 36 |
| `helena__b2` | 11 | 5, 5, 5 | 32, 32, 32 | 14, 19, 18, 15, 14 | 35, 40, 39, 36, 35 |
| `helena__b3` | 11 | 4, 4, 4 | 32, 32, 32 | 12, 13, 10, 9, 11 | 33, 34, 32, 32, 32 |
| `jannis__b1` | 5 | 3, 3, 3 | 15, 15, 15 | 9, 15, 8, 19, 16 | 18, 19, 18, 19, 19 |
| `jannis__b2` | 5 | 3, 3, 4 | 15, 15, 15 | 8, 8, 8, 7, 7 | 18, 18, 18, 17, 17 |
| `jannis__b3` | 5 | 4, 3, 3 | 15, 15, 15 | 9, 8, 13, 11, 11 | 19, 18, 23, 21, 21 |
| `pendigits__b1` | 15 | 17, 12, 16 | 47, 45, 46 | 60, 55, 57, 48, 63 | 64, 63, 62, 62, 63 |
| `pendigits__b2` | 15 | 295, 226, 279 | 300, 256, 300 | 27, 21, 27, 25, 42 | 57, 51, 57, 55, 72 |
| `pendigits__b3` | 15 | 27, 34, 34 | 57, 64, 64 | 51, 43, 32, 21, 37 | 81, 73, 62, 51, 67 |
| `sc35__b1` | 4 | 2, 5, 2 | 12, 13, 12 | 11, 14, 15, 14, 14 | 14, 14, 15, 15, 15 |
| `sc35__b2` | 4 | 2, 2, 3 | 12, 12, 12 | 9, 18, 22, 12, 15 | 17, 22, 22, 20, 22 |
| `sc35__b3` | 4 | 4, 5, 4 | 12, 13, 12 | 15, 18, 14, 20, 18 | 23, 23, 22, 23, 23 |

Exploratory analysis E2b, time series: on its 9 cells in Exploratory analysis E2b, L2 is -0.2667 at the fixed horizon and -0.2667 at Arm P seed 0's primary checkpoint, so δ_L2 = 0.0000. No sign, at this resolution, that the coupling drives L2 there. In 3 of these cells some Arm P seed's e\* is inside or at the end of warm-up, and in 2 seed 0's is.

Exploratory analysis E2b, audio: on its 6 cells in Exploratory analysis E2b, L2 is -0.3143 at the fixed horizon and -0.9429 at Arm P seed 0's primary checkpoint, so δ_L2 = -0.6286. The fixed horizon reads a *stronger* link. The coupling does not explain L2 there. In 5 of these cells some Arm P seed's e\* is inside or at the end of warm-up, and in 4 seed 0's is.

Exploratory analysis E2b, tabular: on its 9 cells in Exploratory analysis E2b, L2 is 0.5667 at the fixed horizon and 0.0167 at Arm P seed 0's primary checkpoint, so δ_L2 = -0.5500. The fixed horizon reads a *stronger* link. The coupling does not explain L2 there. In 9 of these cells some Arm P seed's e\* is inside or at the end of warm-up, and in 9 seed 0's is.

Exploratory analysis E2b, pooled: H5's statistic Δρ(|U|, control C6), recomputed on Exploratory analysis E2b's cells, is -0.4062 at the fixed horizon and 0.1446 at Arm P seed 0's primary checkpoint, so δ_C6 = -0.5509. The opposite: control C6 looks stronger at the fixed horizon. These are single-seed, descriptive reads. Among 6 cells, a Spearman change of 0.10 is about two adjacent swaps; among 9 cells, it is about six. r2 W3's mechanism predicts the largest δ_L2 where exploratory analysis E2a flags early e\*. That pattern is reported, not tested. H4's and H5's verdicts stand as computed.

### Exploratory analysis E5: is Arm S's compute cap too generous?

Exploratory analysis E5 re-applied the frozen Arm S stop rule to the training logs of every Arm S run, finals and LR-sweep points, with cap_S reduced by each cell's mask-draw share on a performance core (E5-P, the realistic reading). It changes the stop epoch or primary checkpoint of 59 Arm S runs (time series 28, audio 22 and tabular 9), and moves the primary checkpoint of 26 of them. In the affected cells where an Arm S final's checkpoint moves, `jannis__b1`, `pendigits__b1`, `sc35__b1` and `sc35__b2`, the primary Δ is biased downward, against Arm P, whatever Δ's sign. This is a labelled sensitivity reading: it changes no verdict and does not replace the primary Δ. In `adult__b1`, `adult__b2`, `audiomnist__b2`, `audiomnist__b3`, `elecdev__b1`, `elecdev__b2`, `elecdev__b3`, `forda__b2`, `forda__b3`, `helena__b1`, `pendigits__b2` and `pendigits__b3`, no Arm S final's checkpoint moves; there the bias could act only through the learning-rate choice, and its direction is not established. Where the earlier checkpoint was not kept, the proxy is Arm S's validation top-1 at the checkpoint it would have selected had it stopped at the earlier epoch, read from its training log, with no probe re-run: `jannis__b1` 70.6882 (at the primary checkpoint 70.8225), `pendigits__b1` 98.7450 (at the primary checkpoint 98.7717), `sc35__b1` 92.0709 (at the primary checkpoint 92.1791) and `sc35__b2` 93.9705 (at the primary checkpoint 94.0046). A proxy is not a Δ. In `adult__b1`, `adult__b2`, `audiomnist__b2`, `audiomnist__b3`, `elecdev__b1`, `elecdev__b2`, `elecdev__b3`, `forda__b2`, `forda__b3`, `helena__b1`, `pendigits__b1`, `pendigits__b2` and `pendigits__b3`, the truncation of an LR-sweep point moves earlier. A sweep validates only where it stops, so the value the learning-rate selection would have read there was never computed, and Exploratory analysis E5 cannot say whether the selected rate would change. The mask-draw share was then re-measured on the GPU (0.3040 GPU-h; gate ledger Entry 23): 30 Arm S primary checkpoints move, in `adult__b1`, `adult__b2`, `audiomnist__b2`, `audiomnist__b3`, `elecdev__b1`, `elecdev__b2`, `elecdev__b3`, `forda__b1`, `forda__b2`, `forda__b3`, `helena__b1`, `jannis__b1`, `pendigits__b1`, `pendigits__b2`, `pendigits__b3`, `sc35__b1` and `sc35__b2`; 63 runs change their stop epoch or primary checkpoint (time series 32, audio 22 and tabular 9). It is reported beside E5-P and changes no verdict.

On an efficiency core, the stated upper bound (E5-E), 83 Arm S runs would change their stop epoch or primary checkpoint (time series 33, audio 34 and tabular 16). The trainer's threads were observed on performance cores during the grid, so E5-P is the realistic reading (`exploratory-plan.md` §6b). Of the 83 runs under E5-E, 28 would stop earlier on the same checkpoint.

**D26's disclosure (not a template sentence).** The table gives, per cell, reading G's median mask-draw share and the conditions of its GPU re-measurement: the step ratio (the measured mean step time over that of the cell's real Arm P seed-0 final), the clock ratio (the measured busy median SM clock over the final's) and the measured busy GPU temperature, at 4 decimals where the record has more. The re-measurement script, `docs/paper/exploratory/d26/remeasure.py` at `3d65a41`, was written after the results and measures timing only; its records are at `29ee682`, and it charged 0.3040 GPU-h (gate ledger Entry 23). The rule that these conditions are disclosed beside reading G, and that every cell is used as measured, was declared before the GPU run (`docs/paper/exploratory/d26/README.md`, "How reading G is read"). In 14 measured steps the masks were drawn on an efficiency core (`docs/paper/exploratory/d26/out/env.json`). Across the cells, as Entry 23 summarises them, the median share is 2.90–7.70 % in time series, 4.38–5.93 % in audio and 0.67–2.06 % in tabular; the step ratio is 0.884–1.040, the clock ratio 0.911–1.260, and the busy temperature 68.5–75 °C.

| Cell | Median share (%) | Step ratio | Clock ratio | Busy temperature (°C) |
|---|---|---|---|---|
| `adult__b1` | 1.3521 | 0.9040 | 1.1875 | 68.5 |
| `adult__b2` | 2.0633 | 0.8927 | 1.2277 | 69 |
| `adult__b3` | 0.9228 | 0.8841 | 1.2602 | 69.5 |
| `audiomnist__b1` | 5.4286 | 0.9356 | 1.1400 | 72 |
| `audiomnist__b2` | 5.6787 | 0.9561 | 1.0857 | 72 |
| `audiomnist__b3` | 4.3789 | 0.9562 | 1.0513 | 73 |
| `elecdev__b1` | 6.1122 | 0.9556 | 1.0973 | 73.5 |
| `elecdev__b2` | 6.4349 | 0.9451 | 1.0699 | 73 |
| `elecdev__b3` | 5.5337 | 0.9673 | 1.1095 | 73 |
| `forda__b1` | 7.6990 | 0.9476 | 1.0887 | 73 |
| `forda__b2` | 7.6822 | 0.9428 | 1.1330 | 74 |
| `forda__b3` | 7.0475 | 0.9201 | 1.1978 | 74 |
| `helena__b1` | 1.0774 | 0.9364 | 1.0889 | 74 |
| `helena__b2` | 1.0342 | 0.9508 | 1.0945 | 74 |
| `helena__b3` | 0.9755 | 0.9455 | 1.0667 | 74 |
| `jannis__b1` | 0.6714 | 1.0401 | 0.9105 | 75 |
| `jannis__b2` | 0.7657 | 0.9805 | 1.0698 | 74 |
| `jannis__b3` | 0.7260 | 0.9616 | 1.0629 | 74 |
| `pendigits__b1` | 4.8459 | 0.9178 | 1.1382 | 72 |
| `pendigits__b2` | 4.1604 | 0.8952 | 1.1483 | 72 |
| `pendigits__b3` | 2.9003 | 0.8870 | 1.1897 | 72 |
| `sc35__b1` | 5.9271 | 0.8854 | 1.2261 | 71.5 |
| `sc35__b2` | 5.2378 | 0.9040 | 1.1829 | 72 |
| `sc35__b3` | 5.2877 | 0.8883 | 1.2129 | 69 |

### The as-implemented rules

The analysis code applies four rules that the pre-registration and its frozen readings do not state, and the scorecard prints them as a disclosure. (i) In the backbone-order test of H3, two backbone effects within 10⁻⁹ of each other are a tie, and a tie is a mismatch. (ii) In H3, a complete cell whose pooled seed standard deviation is exactly 0 is left out of the mean squares and of v̄, and a bootstrap replicate in which a resampled cell has a pooled standard deviation of 0 is discarded and counted. (iii) The early-rank slope skips a snapshot whose centred RankMe is not finite and is fitted to the remaining points. (iv) The realized unstable-mode count at κ = 2 and epoch 2 is computed but not reported.

### Context endpoints (never an input to H1–H5)

kNN, ranks only: the within-domain Spearman of the kNN-based d with the linear d is time series: k=10 0.9167, k=20 0.8667, k=200 0.7000, audio: k=10 0.8286, k=20 0.8286, k=200 0.8286 and tabular: k=10 0.6167, k=20 0.6667, k=200 0.9333 (scorecard Context).

The attentive-minus-linear accuracy at Arm P seed 0's primary averages 4.1683 (time series), 28.5671 (audio) and 3.6959 (tabular) points, with probe parameter counts of `elecdev__b1` 154759, `elecdev__b2` 70407, `elecdev__b3` 271879, `forda__b1` 150914, `forda__b2` 67842, `forda__b3` 266754, `pendigits__b1` 157066, `pendigits__b2` 71946, `pendigits__b3` 274954 (time series), `audiomnist__b1` 157066, `audiomnist__b2` 71946, `audiomnist__b3` 274954, `sc35__b1` 176291, `sc35__b2` 84771, `sc35__b3` 300579 (audio) and `adult__b1` 150914, `adult__b2` 67842, `adult__b3` 266754, `helena__b1` 226276, `helena__b2` 118116, `helena__b3` 367204, `jannis__b1` 152452, `jannis__b2` 68868, `jannis__b3` 268804 (tabular). Probe capacity is itself a confounder (prereg §10.3).
