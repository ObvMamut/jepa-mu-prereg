# Exploratory analysis plan, declared before any final result (2026-11-30)

**Status at the time of writing (2026-11-30).** No final result exists.

- The μ predictions were filed at P0 (`prereg/predictions-v1.csv`, 2026-11-18).
- Grid phases P1–P3 are complete, P4 is running, and P5–P7 have not run.
- No H1–H5 verdict has been computed.
- The author of this plan did not read any value of `results/results.csv`, `results/interim/`,
  `runs/*/` metrics or `results/derived.csv`.
- Read-only interim reports for P2 and P3 exist (`results/interim/`; gate-ledger Entries 15
  and 16). They were not read for this plan, and nothing here depends on them.
- The four analyses below come from referee review r2 (`docs/paper/drafts/review-r2.md` §6,
  items W1, W2, W3 and W6). r2 states that it used P0 values only.

**Status of every analysis in this file:** *exploratory, never promoted; cannot change any H1–H5
verdict.* That label applies to E1, E2, E3 and E4 wherever they appear: in the paper, in a
figure caption or in a table. Other documents cite them as "pre-declared exploratory
(exploratory-plan.md)", by ID.

**Cost.** Everything here runs on the CPU: 0 GPU-h and 0 GB of VRAM. The 300 GPU-h budget of
`research/constraints.md` is unchanged.

---

## 0. Why declare exploratory analyses at all, and why now

The pre-registration fixes a small confirmatory family and labels everything else
exploratory. The binding sentence, quoted exactly from `prereg/preregistration.md` lines
1935–1936 (§10.6, "Multiplicity"), is:

> Anything not enumerated in 04 is exploratory and labelled so.

r2 paraphrases this as "anything not enumerated… is exploratory". The full sentence above is
the binding one.

r2 asks for analyses that 04 does not enumerate. They are useful, because each one answers a
question a referee will ask of any verdict. They are also dangerous in one specific way.

- **The danger: forking paths.** Suppose these analyses were chosen *after* the benefits were
  seen. Then there are many ways to define them: which dimension count, which endpoint, which
  interval, which margin. An analyst who knows the outcome can, without meaning to, pick the
  version that tells the nicer story.
- **The cure: fix everything in advance.** Each analysis below gets five things before any
  final result exists:
  - its exact statistic;
  - its exact inputs (file and column);
  - its interval method and margin, copied from a pre-registered test wherever one exists;
  - a reading rule that says, in words, what each possible outcome will be read as;
  - its status label.

  Then the outcome can only fill in a number. It cannot change what the number means.
- **Why they stay exploratory anyway.** These rules are fixed after P0's μ values were
  visible, and after r2 was written. So they are not part of the frozen confirmatory design,
  and they never become part of it. The `frac_unstable_eq` readout is the precedent: added
  after P0 and before any benefit, it is labelled exploratory wherever it appears
  (prereg lines 1924–1932). The same applies here.

```mermaid
flowchart LR
  subgraph P0["Filed at P0 (predictions-v1.csv)"]
    U["|U| = unstable_count"]
    F["f = frac_unstable = |U| / n_modes"]
    NM["n_modes = n_data · n_pred"]
  end
  subgraph CONF["Pre-registered tests (frozen)"]
    H1["H1: Spearman(|U|, d)"]
    H2["H2: sign of f vs θ*"]
    H4["H4 L2: Spearman(slope, d)"]
    H5["H5: |U| vs C1–C6"]
  end
  subgraph EXP["Exploratory (this file)"]
    E1["E1: |U| vs n_modes"]
    E2["E2: e* table; L2 and C6 on Δ_fix"]
    E3["E3: data-side re-draw of |U| and f"]
    E4["E4: Spearman(|U|, f)"]
  end
  U --> H1
  U --> H5
  F --> H2
  NM --> E1
  E1 -. "what an H1/H5 result means" .-> H5
  E2 -. "is L2 / C6 inflated by e*?" .-> H4
  E3 -. "are |U| and f stable to sampling?" .-> H1
  E4 -. "H1 and H2 use different summaries" .-> H2
```

The dotted arrows are the point of the file. **No exploratory analysis feeds a verdict.** Each
one changes only how a verdict is *worded*: what it can be said to mean.

## 1. Summary

| ID | r2 item | Question | Statistic | When computed |
|---|---|---|---|---|
| E1 | W1 | Does \|U\| rank benefit better than the dimension product n_data · n_pred? | Δρ_E1 = ρ_pooled(\|U\|, d) − \|ρ_pooled(n_modes, d)\|, H5's paired bootstrap and margin | P7, with H5 |
| E2 | W3 | Where does the primary checkpoint e\* sit, and are L2 and C6 inflated by it? | (a) the e\* table; (b) L2 and Δρ(\|U\|, C6) recomputed on Δ_fix against a matched seed-0 comparator | P7 |
| E3 | W6 | Are \|U\| and f stable to the data-side sampling? | One alternate row-subsample and mask draw; H2 class changes, Spearman(\|U\|_orig, \|U\|_redraw), discordant pairs | **2026-11-30, done** (§5) |
| E4 | W2 | How far do H1's and H2's statistics agree? | Within-domain Spearman(\|U\|, f), a P0 fact | **2026-11-30, done** (§6) |

## 2. Shared definitions

These hold for every analysis below.

- **Cells.** The 24 primary grid cells: 3 backbones × 8 datasets, TS 9, audio 6, tabular 9.
  Gate 3 chose L0-A with no dropped slot and no swap (`prereg/amendment-1-g3-grid-freeze.md`),
  so there is no 21-cell variant.
- **|U|** is `unstable_count` in `prereg/predictions-v1.csv`: the mean over the 64 predictor
  draws of the exact count #{(k, ℓ) : fl(r_k · t_ℓ) > 1}. H1, H3, H4 and H5 use it.
- **f** is `frac_unstable`, used by H2. It is the mean over draws of
  count_i / (n_valid_data · L_valid,i).
- **n_data, n_pred and n_modes, exactly from the code.** In `src/jepa_mu/mu/aggregate.py`:
  - `cell_summary` computes `n_pairs = n_valid * int(t_i.size)` per draw i;
  - n_valid is the number of data modes that survive the D7 exclusion (decay a_k > 10⁻¹² ×
    a_max), filed in the cell JSON as `n_valid_data`;
  - t_i.size is the number of predictor modes of draw i that survive the same exclusion,
    L_valid,i = d_fam − `n_excluded_pred[i]`;
  - `n_modes` = the mean over draws of `n_pairs`.

  So **n_data = `n_valid_data`** and **n_pred = L_valid**, and `n_modes` is their product. It is
  the denominator of f.
- **Two P0 facts make this exact on our grid.** Both were checked on 2026-11-30 from
  `prereg/mu-v1/cells/*.json` and `prereg/predictions-v1.csv`.
  - **L_valid does not vary across the 64 draws in any primary cell.** It is 96 for b1 (d_fam =
    192, 96 modes excluded in every draw), 128 for b2 and 256 for b3. So `n_modes` is the
    integer n_data · n_pred, and C5 (`pred_side_only`) equals n_pred.
  - **f equals |U| / `n_modes`.** The largest relative difference between filed f and filed
    |U| / filed `n_modes`, over the 24 cells, is 6 × 10⁻¹³. That is the CSV's 12-digit
    rounding.
- **`n_modes` is the dimension product.** `n_excluded` is not: it is N · d_fam − `n_modes`,
  where N is the number of data coordinates, so it mixes data-side and predictor-side
  exclusions. No analysis here uses `n_excluded` as a dimension. E3 reports it only as a
  diagnostic.
- **d** is `results/benefit.csv` column `d`: Δ_cell / s_pooled, the effect size H1 ranks
  (prereg §10.4).
- **Spearman** is `jepa_mu.analysis.stats.spearman`: the Pearson correlation of average ranks,
  NaN when either input is constant (prereg line 1889, A40).
- **Pooling** is `stats.pooled`: (9·ρ_TS + 6·ρ_AU + 9·ρ_TAB) / 24, with the weights counting the
  cells actually used, and an undefined domain dropped and the weights renormalized (prereg
  line 1892, G17).
- **Threshold ties.** Every comparison with a threshold goes through `stats.at_least`,
  `above`, `at_most` or `below`. These treat |x − θ| ≤ 10⁻⁹ as a tie, and the inequality as
  written settles it (RD-B9).

## 3. E1: does |U| beat the dimension product? (r2 W1)

**Motivation.** Within each domain, μ's count is close to its ceiling `n_modes` (prereg lines
1625–1640). A product of a data-dimension count and a predictor-width count can rank cells
better than either factor alone, for purely dimensional reasons. So an H5 pass against C4 and
C5 one at a time does not separate stability from dimension (r2 W1). The honest comparison is
against the product itself, and r2 fixes its reading in advance: **μ's distinctive content is
supported only if |U| beats the dimension product.**

**Statistic.**

- Per domain: ρ_dom(n_modes) = Spearman(`n_modes`, d) over the domain's complete cells, beside
  H1's ρ_dom(|U|) = Spearman(`unstable_count`, d).
- Pooled: ρ_pooled(n_modes), H1's estimator (§2).
- The comparison: **Δρ_E1 = ρ_pooled(|U|) − |ρ_pooled(n_modes)|**. This is H5's Δρ_c with
  `n_modes` in place of a control (prereg line 1584). The absolute value is H5's: an inverse
  predictor is a threat, not a weak one.

**Interval and margin, copied from H5 so that nothing is chosen later.**

- **Margin 0.10** (`frozen.H5_MARGIN`).
- **One-sided 90% lower bound** = the 10th percentile (`np.percentile`, method "linear") of the
  paired-bootstrap Δρ*_E1 (prereg line 1588, A50).
- **The replicates are H5's own.** They come from `analysis_rng(6)` =
  `SeedSequence([20261118, 900, 6])`, B = 10,000, drawn in RD-B2's order by
  `robustness._replicate`: replicates outermost, domains TS, audio, tab, datasets as clusters,
  seeds within cells.
  - `n_modes` is a fixed per-cell number like C1–C5, so evaluating it draws nothing. H5's
    replicates are therefore unchanged, and E1 is paired with H5's comparisons exactly.
  - No new random stream is created, so no seed is chosen.
- **Undefined Spearman: H5's rules.** A domain undefined inside a replicate is dropped for both
  |U| and `n_modes` in that replicate (the paired drop), and a replicate with no defined domain is
  discarded and counted (controller ruling R-a).
  - `n_modes` varies with the backbone, so it is never constant within a domain. Only a
    constant d\* can make a domain undefined, and that drops |U| too.
- **Also reported, descriptively.** ρ_dom(n_modes) for each domain, ρ_pooled(n_modes), and its
  percentile 95% CI from the same replicates.

**Inputs.**

- `prereg/predictions-v1.csv` columns `unstable_count` and `n_modes`, as filed. The string-equal
  copies in `results/cells.csv` are checked by the scorecard (B C4).
- The scorecard's H5 inputs: `results/results.csv`, `results/cells.csv` and
  `runs/*/mediators.jsonl`, joined into `CellInput` by `scorecard.py`, exactly as for the H5
  call.
- E1 is computed on the replicates of the H5 run that produces the *reported* H5 verdict. If the
  analysis code changes before P7 (branch `fix/analysis-prereg`), the final scorecard's H5
  replicates are the ones used.

**Faithfulness check, before E1 is reported.** E1's script rebuilds H5's replicates. It must
reproduce the scorecard's Δρ̂_c and lower bound for every control, C1–C6, bit for bit, before
it reports anything about `n_modes`. If it does not, E1 is not reported, and the report says why.

**What P0 already fixes about E1** (computed 2026-11-30 from `predictions-v1.csv`; these are
facts about the predictor, not about benefit).

- **No pair of cells is ordered oppositely by |U| and `n_modes`.** In all three domains the
  number of discordant pairs is zero: 0 of 36 (TS), 0 of 15 (audio), 0 of 36 (tab). |U| differs
  from `n_modes` *only by breaking ties* in `n_modes`.
  - **Time series.** No ties, so |U| and `n_modes` have identical ranks. ρ_TS(|U|, d) =
    ρ_TS(n_modes, d) exactly, in every replicate: TS contributes nothing to Δρ_E1, by
    construction.
  - **Audio.** `n_modes` ties the two datasets at each backbone (98,304 / 131,072 / 262,144:
    both have 1,024 valid data modes). |U| breaks each tie in favour of `sc35`. These three
    tie-breaks are the whole difference between the two statistics in audio.
  - **Tabular.** One tie: `helena__b3` = `jannis__b2` = 6,912, which |U| breaks in favour of
    `jannis__b2`.
- This is why ρ(|U|, `n_modes`) = 1.000 / 0.956 / 0.996 (TS / audio / tab, re-derived;
  prereg line 1629 has the same values). The values below 1 come from ties alone.
- **How large Δρ̂_E1 can possibly be.** Because |x| ≥ x, Δρ_E1 ≤ ρ_pooled(|U|) −
  ρ_pooled(n_modes). So bounding the per-domain gap ρ_dom(|U|, d) − ρ_dom(n_modes, d) over
  every possible benefit outcome bounds E1.
  - **Over every strict ordering of the benefits within a domain**, the largest gap is:
    - **0.278** in audio (all 720 orderings enumerated);
    - **0.069** in tabular (all 362,880 orderings);
    - 0 in TS, by the identity above.
  - **So on the complete 24-cell grid, every outcome without exact ties in d gives
    Δρ̂_E1 ≤ (6 · 0.278 + 9 · 0.069) / 24 = 0.096 < 0.10.**
  - **Two corner cases lift the bound,** and both are named now.
    - *Exact ties in d within a domain.* The largest gap over all tie patterns is 0.293 in
      audio and 0.091 in tabular, so the bound becomes 0.107. Reaching it needs, for example,
      each audio dataset's three cells to share one value of d exactly.
    - *A reweighting that shrinks TS's share.* If TS is undefined, or has missing cells, the
      bound rises to at most 0.172.
- **The consequence, fixed now.** On the complete grid, and without exact ties in d, E1
  **cannot** read *beats*. It can read only *ties or is beaten* or *not separated*.
  - This is a property of the filed P0 values, not of any outcome. At the D6 initialisation the
    count sits at its dimension ceiling (prereg §13), so the theory's stability content survives
    in |U| only as tie-breaks.
  - So whatever the benefits are, the paper states that **this grid cannot show μ's filed count
    carrying benefit-ranking information beyond n_data · n_pred**.
  - E1 is still computed and reported, because the size of Δρ̂_E1 and its bound are still worth
    stating.
  - Method: `p0_e1_reach.py` and `p0_e1_reach_weak.py` (V4 report). The tie-pattern maximum
    scans the 2ⁿ⁻¹ block compositions in the order of the gap vector, which also reproduces the
    strict-order maxima.

**Reading rule (fixed now).**

| Outcome | Condition (H5's rules, copied) | Read as |
|---|---|---|
| **Beats** | Δρ̂_E1 ≥ 0.10 **and** lower bound > 0 | On this grid, the filed count ranks benefit beyond what n_data · n_pred explains. This is r2's condition for "μ's distinctive content is supported". It is unreachable on the complete grid without exact ties in d (see above). |
| **Ties or is beaten** | lower bound ≤ 0 | The count's ranking of benefit is not separable from the dimension product. Any H1 or H5 success is reported as *equally explained by dimension*, and the paper does not claim stability content beyond dimension. |
| **Not separated** | neither | No support for distinctive content, and reported so. It is not a partial pass. |
| **Undefined** | no defined domain on the full data | Reported as undefined, with the reason. |

- E1 changes no verdict. A failed H1 is not rescued by E1, and a passed H1 or H5 is not
  withdrawn by it. E1 only fixes the sentence that says what the verdict means.
- The reading holds in every domain, not only in saturated cells. Tabular has no saturated cell
  and ρ(|U|, `n_modes`) = 0.996 there (r2 W1).

**Clarification, 2026-12-03, before any result.** It was filed before the branch was pushed and
before the final scorecard ran, and no benefit, no d and no result was read for it. Its source is
the independent review of E1's script (2026-12-03, item I1), which worked from the P0 facts above
and H5's random stream alone. It changes no statistic and no rule. It corrects two reachability
claims above, which are kept as written.

- **The structural fact.** Which cells an H5 replicate holds depends only on the stream
  (`analysis_rng(6)`) and on which cells are complete, never on d. By the P0 facts above (no
  discordant pair; the only `n_modes` ties are audio's three and `helena__b3` = `jannis__b2`),
  |U| and `n_modes` give identical average ranks in every domain of a replicate whose audio pick
  is one dataset twice and whose tabular pick lacks helena or jannis. There the two Spearman
  correlations are the same double in every domain, so Δρ*_E1 = ρ − |ρ| ≤ 0 exactly, whatever d
  is.
- **The review's numbers.** The expected share of such replicates is ½ · 15/27 = 15/54 ≈ 0.278.
  On H5's stream, with B = 10,000 on the complete grid, it is **2,712 of 10,000**: the pre-result
  measurement, on which the review's data-free replay and the script's own count agree. The 10th
  percentile of 10,000 kept values is ≤ 0 as soon as 1,001 of them are ≤ 0. So E1's one-sided
  90% lower bound is ≤ 0 for every benefit outcome. In every incomplete-cell layout checked, the
  count stays at about a quarter or more (2,435 to 5,542 of 10,000), so incomplete cells do not
  change this.
- **The consequence.** On this grid, *beats* and *not separated* are unreachable. This is a
  property of the P0 facts and of H5's resampling layout, not of the data. E1 reads *ties or is
  beaten*, or *undefined* when no domain is defined on the full data. *Not separated* would need
  a defined Δρ̂_E1 with all 10,000 replicates discarded, that is, d\* constant in every domain of
  every replicate.
- **Corrections to this section's text.**
  - "It can read only *ties or is beaten* or *not separated*" (under "The consequence, fixed
    now") is wrong about *not separated*: on H5's replicates the bound is ≤ 0 first.
  - The two corner cases (exact ties in d; a grid that lost time-series weight) lift only the
    ceiling on Δρ̂_E1 (0.096 → 0.107 or 0.172), never the lower bound. So they do not make
    *beats* reachable, as the **Beats** row of the reading rule implies they could.
  - "The size of Δρ̂_E1 and its bound are still worth stating" now holds for Δρ̂_E1 only: the
    bound's sign is fixed in advance.
- **Unchanged.** E1's statistic, its interval, H5's replicates and the reading rule stay exactly as
  declared above: D25 forbids new analyses, and E1 is exploratory. E1's script reports the run's
  own count as `e1.structural_concordant_replicates`, a diagnostic of the declared statistic that
  is computed without d.
- **How the paper reports E1.** As structurally uninformative about separation. The paper states
  Δρ̂_E1, with its P0 ceiling of 0.096, and the bound, and says that the reading was fixed by the
  grid before any benefit existed (the results template's T-E1-2 carries a mandatory clause that
  says so). H5's own comparisons are not decided this way: the share of such replicates is 0 % for
  controls C1–C4 and 0.71 % for C5, and C6 is not a P0 fact.

## 4. E2: where e\* sits, and whether L2 and C6 ride on it (r2 W3)

**Motivation.** Arm P's primary checkpoint is the epoch e\* of the lowest validation JEPA loss
(prereg lines 1995–2002). When e\* comes early, near the end of warm-up, the benefit endpoint is
read off the early rank trajectory itself (threats-to-validity I2). Two pre-registered
quantities are built from that same early trajectory:

- H4's L2 = Spearman(early-rank slope over epochs 0–5, d) (prereg line 1090);
- H5's C6 = the epoch 0→1 RankMe slope (prereg line 1843).

So both can correlate with benefit *mechanically*. A faster early rise gives a higher rank at an
early e\*, and so a higher probe accuracy there, whatever pretraining banked. This would bias L2
toward "holds", and bias H5 toward failing against C6 (r2 W3). E2 measures how early e\* is, and
re-reads L2 and C6 at a checkpoint where e\* plays no role.

### 4.1 E2a: the e\* table (design-blind engineering)

**What it is.** One row per Arm P run (arm `jepa`, seeds 0–2) of the 24 grid cells, with these
columns:

| Column | Definition | Source |
|---|---|---|
| e\* | `best_epoch` | `runs/{run_id}/train_summary.json` |
| e_stop | `plateau_epoch` if `primary_stopped_by` = `plateau`, else `epochs_trained` | same file. This equals `results.csv` `epochs_trained` on the run's primary rows (`eval/rows.py`'s rule). |
| `primary_stopped_by` | as filed | same file |
| W_ep | the warm-up epochs the stopper used: `jepa_mu.train.optim.warmup_epochs(spe, sched)` on the run's config | `configs/runs/{run_id}.yaml` |
| E_cap | the dataset's epoch cap; for tabular, the gate-3 time-cap epochs (amendment 1: adult 399, helena 206, jannis 91) | dataset config / amendment 1 |
| e\* / e_stop | the fraction r2 asks for | derived |
| e\* / E_cap | the position on the schedule | derived |
| e\* − W_ep | epochs after the end of warm-up. A value ≤ 0 means "inside or at the end of warm-up". | derived |

- **Per cell.** The three seeds' values and their median.
- **Flags.** A run is flagged *early-e\** iff e\* ≤ W_ep. The table reports how many runs and
  cells are flagged: a cell with ≥ 1 flagged seed, and a cell with 3 of 3.
- **Arm S companion.** Arm S (`sup`, seeds 0–4) gets the same columns as a companion table. It
  uses the mirror rule on validation top-1, so its e\* is the epoch of the best validation
  accuracy. I2's second consequence is exactly the asymmetry between the two arms.
- **Why e\* / e_stop is not very informative on its own.** Under a plateau stop,
  e_stop = max(e\*, W_ep) + patience (`stopping.plateau_decision_epoch`). So e\* / e_stop is a
  function of e\*, W_ep and patience. It is reported because r2 asks for it. e\* − W_ep and
  e\* / E_cap are the columns that answer W3.
- **Design-blind.** The table contains no benefit and no μ. It is an engineering fact about the
  stopping rule, so it has no reading rule. It tells a reader which cells E2b concerns.

### 4.2 E2b: L2 and Δρ(|U|, C6) re-read at the fixed horizon

**The endpoint, and the right comparator.**

- **Δ_fix** is `results/benefit.csv` column `delta_fix`: Arm P seed 0's linear test top-1 at
  H_fix (the epoch cap) minus the mean of the five Arm S primaries, in points
  (`benefit.delta_fix`; prereg lines 2003–2008). A missing Δ_fix is `None`, and its reason is
  the `delta_fix_status` column.
- **Δ_0, the matched comparator.** Arm P seed 0's linear test top-1 at its *primary* checkpoint
  minus the same Arm S mean. It is `benefit.delta_fix`'s arithmetic with the `hfix` rows
  replaced by seed 0's `primary` rows: endpoint `linear`, metric `top1_acc`, the selected probe
  LR, the mean over the 3 probe seeds.
- **Why Δ_0 and not d.** Comparing a statistic on d with the same statistic on Δ_fix would mix
  three changes at once:
  - the checkpoint (e\* against H_fix);
  - the number of P seeds (3 against 1);
  - the scale (a standardized d against raw points).

  Δ_0 and Δ_fix share the seed and the Arm S mean, and differ *only* in the checkpoint. So their
  difference isolates the effect W3 is about.

**The predictors, as H4 and H5 use them.** These are the scorecard's `results/predictors.csv`
columns, each a mean over the cell's 3 Arm P seeds, from `runs/*/mediators.jsonl`:

- the early-rank slope: `early_rank_slope`;
- C6: `c6_one_epoch_slope`.

They are measured over epochs 0–5 and 0–1, so the endpoint checkpoint does not change them. Only
the endpoint changes between the two reads.

**Statistics.** All are computed on the cells whose Δ_fix is present, with the same cell set for
Δ_0.

- **L2, per domain.** L2_fix = Spearman(slope, Δ_fix) and L2_0 = Spearman(slope, Δ_0). Their
  difference is **δ_L2 = L2_0 − L2_fix**.
- **C6, pooled.**
  - Δρ_fix(|U|, C6) = ρ_pooled(|U|, Δ_fix) − |ρ_pooled(C6, Δ_fix)|.
  - Δρ_0(|U|, C6) = ρ_pooled(|U|, Δ_0) − |ρ_pooled(C6, Δ_0)|.
  - Their difference is **δ_C6 = Δρ_fix − Δρ_0**.
- **Also reported.** The per-domain ρ(|U|, ·) and ρ(C6, ·) on both endpoints, and n per domain.
- **Point estimates only.** Δ_fix has one P seed per cell, and the prereg reports it as a point
  estimate with no seed CI (prereg lines 2006–2008). E2b adds no interval and creates no random
  stream.
- **Undefined Spearman.** A constant input drops the domain, and the weights are renormalized
  (the H1 rule).
- **If Δ_fix is absent everywhere** (ladder item 3, prereg §12.2 / 05 §5.6), E2b is reported as
  "not computable". E2a is still reported.

**Reading rule (fixed now).** The margin is 0.10, the prereg's own margin for H4's mediation
inequality and for H5.

| Quantity | Condition | Read as |
|---|---|---|
| δ_L2, per domain | ≥ 0.10 | Consistent with the e\* coupling inflating L2 in that domain. |
| | strictly between −0.10 and 0.10 | No sign, at this resolution, that the coupling drives L2 there. |
| | ≤ −0.10 | The fixed horizon reads a *stronger* link. The coupling does not explain L2 there. |
| δ_C6, pooled | ≥ 0.10 | Consistent with the coupling biasing H5's C6 comparison against \|U\|. This is W3's predicted direction: C6 looks stronger at the early endpoint. |
| | strictly between −0.10 and 0.10 | No sign of that bias at this resolution. |
| | ≤ −0.10 | The opposite: C6 looks stronger at the fixed horizon. |

- **These are single-seed, descriptive reads.** Among 6 cells, a Spearman change of 0.10 is
  about two adjacent swaps; among 9 cells, it is about six. W3's mechanism predicts the largest
  δ_L2 where E2a flags early e\*. That pattern is reported, not tested.
- **No verdict changes.** Suppose the decision tree's row 2 (the mechanism null, L2 fails) or
  row 4 (H5 ≠ pass) fires. Then E2b's reading is reported beside it, labelled exploratory. H4's
  and H5's verdicts stand as computed.

## 5. E3: a data-side re-draw of μ (r2 W6), run 2026-11-30

**Motivation.** μ's data side is one estimate: one row subsample of
n = min(n_train, 20,000) and one stream of 1,024 mask draws. The count's filed SD is over the 64
predictor draws only, so data-side sampling error is not propagated anywhere. This matters
most where the filed ordering rests on small residuals. In audio, for example, the stable pairs
number 0–544 out of 98,304–262,144 (r2 W6). E3 draws the data side once more and asks how much
of the filed H1 ordering and H2 classification moves.

**What is re-drawn.** These are fixed here and are never changed. There is exactly one
alternate draw, and no second one will be run.

| Component | Filed (P0) | Re-draw (E3) | Code path (frozen, unmodified) |
|---|---|---|---|
| Row subsample | `subset(n_train, 20000, seed=0)` | **seed = 1** | `jepa_mu.data.splits.subset`: the sorted `default_rng(seed).choice(n, min(k, n), replace=False)` the data prep used (03 §5.1) |
| Mask moments, and p_tgt from the same draws | `default_rng(12345)`, 1,024 draws | **`default_rng(12346)`**, 1,024 draws | `jepa_mu.mu.predict.mask_moments` (07 D3, D5) |
| Predictor ensemble | fresh `default_rng(0)` per cell, 64 draws | **unchanged** | `jepa_mu.mu.predict._pred` |
| Tokenizers, thresholds, exclusions, the counter | as frozen | unchanged | `jepa_mu.mu.*` at main `5b64eab` |

- **Where seed 12346 has been used before.** It is the pipeline's `mask_replicate` seed. At P0
  it was used only for the CIFAR-100 mask-grid replicate (07 D13). On the primary rows it is a
  stream never used before.
- **The row re-draw changes nothing for half the datasets.** This was found by the check below,
  before the re-draw ran. Four of the 8 datasets have n_train ≤ 20,000: `forda` (3,241),
  `elecdev` (8,033), `pendigits` (6,745) and `audiomnist` (20,000). For them the "subsample" is
  the whole train split under any seed, so only the mask stream changes. The row re-draw is
  real for `sc35` (84,843), `adult` (35,167), `helena` (46,941) and `jannis` (60,287).
- **What is not re-drawn.** The medprobe set (C3's input) is not part of μ, so it is not
  re-drawn. C1–C5 are not recomputed.

**Statistics (fixed before the re-draw ran).**

1. **H2 class changes.** The number of the 24 cells whose `h2_predicted_positive` under the
   re-draw differs from the filed value.
   - The headline recomputes θ\* by the frozen rule: `aggregate.h2_theta_star`, the per-domain
     median of the re-draw's f. That is the prediction the pipeline would have filed under the
     alternate draw.
   - Secondary: the re-draw's f against the filed θ\* (`frozen.THETA_STAR`).
   - With a median rule and no ties, a domain always has the same number of positives: 5 of 9,
     or 3 of 6. So headline changes come in pairs, one cell in and one out.
2. **Within-domain Spearman(|U|_orig, |U|_redraw)**, and the same for f.
3. **Ordering changes.** Per domain, the number of *discordant pairs*: cell pairs whose order
   flips, or where a tie is made or broken. They are counted for |U| (H1's statistic) and for f
   (H2's), and every such pair is named.
4. **Diagnostics.** Whether each dataset's `mu_subsample_sha256` and `mask_moments_sha256`
   changed, the largest relative change in |U|, the largest absolute change in f, and
   `n_excluded` and `n_modes` for both draws.

**Reading rule (fixed before the re-draw ran).** One alternate draw can reveal fragility. It
cannot prove stability.

| Outcome | Read as |
|---|---|
| 0 H2 class changes | The filed H2 classes are stable to this one alternate data-side draw. |
| any H2 class change | The changed cells are named, and their domain is flagged. Any H2 result for that domain is reported with the sentence "the sign prediction for cells … depends on the data-side draw (E3)". |
| 0 discordant \|U\| pairs in a domain | H1's predictor ordering in that domain is stable to this draw. |
| any discordant \|U\| pair | The pairs are named and the domain is flagged. Its H1 ρ is reported with the note that its predictor order is partly sampling-dependent, and Spearman(\|U\|_orig, \|U\|_redraw) is quoted. |

E3 cannot change the frozen predictions. `predictions-v1.csv`, θ\* and every verdict use the
filed values only.

### 5.1 How it was run

**The wrapper.** `e3_redraw.py`, kept with its outputs in the session scratchpad (see the
report `fleet/V4-report.md`). It imports the frozen `jepa_mu.mu.*` modules of the main checkout
and calls them with the two alternate seeds. No tracked file was modified.

- **Reads (read-only).** `data/manifests/`, `data/processed/` (train split and index files,
  sha256-checked by `mu.reader`), `configs/mu/pipeline.yaml`, `configs/backbones/`,
  `prereg/predictions-v1.csv` and `prereg/mu-v1/cells/`.
- **Settings.** CPU only (`CUDA_VISIBLE_DEVICES=` empty), single-threaded (OMP, OpenBLAS and
  MKL pinned to 1, asserted with `threadpoolctl`), `nice -n 19`.

**The faithfulness check, run first** (2026-11-30T10:34:30Z):

```
cd <scratchpad> && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 /home/mamut/all/programming/JEPA-RESEARCH/.venv/bin/python -I -B e3/e3_redraw.py --check
```

- **The subsample generator.** For all 8 primary datasets, `subset(n_train, 20000, 0)`
  reproduces the filed `mu_subsample.json` index for index.
- **One cell, original seeds.** `adult__b1` was recomputed with the original seeds (0 and
  12345). Its row subsample was regenerated with `subset`, not read from the index file, so
  the regeneration path itself is tested. `adult` is a dataset where the subsample really
  depends on the seed.
  - All 35 fields the wrapper computes equal the filed `prereg/mu-v1/cells/adult__b1.json`,
    compared as canonical JSON. These include `counts_per_draw`, `r_modes`,
    `t_modes_per_draw`, `lam_centred` and both sha256 identities.
  - All 17 cell-local columns of `predictions-v1.csv` are string-equal.
  - **0 mismatches.**

**The re-draw, run once, after the check.**

```
cd <scratchpad> && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 /home/mamut/all/programming/JEPA-RESEARCH/.venv/bin/python -I -B e3/e3_redraw.py --redraw
```

- **The run.** It ran once, from 2026-11-30T10:56:20Z to 10:57:12Z: 49.9 s of compute for the
  8 rows, single-threaded, at `nice -n 19`. The gate opened with no pytest running and 22.7 GB
  available. r2 estimated about 16 minutes. On the primary rows alone it takes under a minute.
- **A failed launch, disclosed.** An earlier launch at 10:56:09Z failed before Python started:
  a shell quoting error ("No such file or directory", exit 127). Nothing was computed, so the run
  above is the only re-draw.
- **The rules predate the numbers.** This plan's §5, with its statistics and reading rules and
  with the results left blank, was saved with its sha256 at 10:40:13Z, before the re-draw ran:
  - `exploratory-plan.pre-run.md`, sha256 `3ec2dbc9bbf7…`;
  - wrapper `e3_redraw.py`, sha256 `90580ae07c3b…`.

  The re-draw then ran unchanged. Outputs: `e3_cells.csv` (sha256 `bfcb1d2a4619…`) and
  `e3_summary.json` (`ff5eae564d3d…`).

### 5.2 Results — computed 2026-11-30, P0 inputs only; cannot change the frozen predictions

*Exploratory, never promoted; cannot change any H1–H5 verdict. Computed 2026-11-30 from P0
inputs only. The frozen predictions and θ\* are unchanged and remain the ones scored.*

**Headline.**

| Domain | H2 class changes (θ\* re-derived) | H2 class changes (filed θ\*) | Spearman(\|U\|_orig, \|U\|_redraw) | Discordant \|U\| pairs | Spearman(f_orig, f_redraw) | Discordant f pairs | θ\* filed → re-derived | Largest relative change in \|U\| | Largest change in f |
|---|---|---|---|---|---|---|---|---|---|
| Time series | 0 of 9 | 1 of 9 (`pendigits__b2`) | 1.000 | 0 of 36 | 0.987 | 2 of 36 | 0.984649658203 → 0.982070922852 | 1.0% | 0.0092 |
| Audio | 0 of 6 | 0 of 6 | 1.000 | 0 of 15 | 0.943 | 1 of 15 | 0.999226768812 → 0.999327868223 | 0.04% | 0.0004 |
| Tabular | 0 of 9 | 0 of 9 | 1.000 | 0 of 36 | 1.000 | 0 of 36 | 0.874209933811 → 0.876580132378 | 1.3% | 0.0091 |
| **All** | **0 of 24** | **1 of 24** | | **0** | | **3** | | | |

**Reading, by the rules fixed before the run.**

- **H2: 0 class changes.** The filed H2 classes are stable to this one alternate data-side draw,
  and no domain is flagged.
  - The secondary count, against the *filed* θ\*, names one cell: `pendigits__b2`. It is TS's
    median cell, so its filed f *equals* θ\*_TS (0.984649658203). Its positive class rests on
    the `>=` tie by construction, and any downward move of its f crosses the filed threshold.
  - `jannis__b3` is tabular's median cell in the same way. It moved up and stayed positive.
  - Both are reported as knife-edge cells: they sit on θ\* by the median rule, not by chance.
- **H1: 0 discordant |U| pairs and ρ = 1.000 in every domain.** H1's predictor ordering is
  stable to this draw in all three domains.
- **f's ordering: 3 discordant pairs, none of which changes an H2 class.**
  - TS: `elecdev__b3` leaves the three-way tie at f = 1 (now 0.99991), which breaks its ties with
    `elecdev__b1` and `elecdev__b2`.
  - Audio: `sc35__b3` (0.99868 → 0.99908) passes `audiomnist__b1` (0.99896, unchanged).
  - In each case both cells stay on the same side of θ\*.
- **Diagnostics.**
  - The row subsample changed for `sc35`, `adult`, `helena` and `jannis`. The mask moments
    changed for all 8 datasets.
  - `n_valid_data`, `n_modes`, `n_excluded` and p_tgt are identical in all 24 cells.
  - The same 10 cells are saturated (f ≥ 0.99) in both draws.
- **What E3 adds to r2 W6: the size of the data-side error.**
  - The filed `unstable_count_sd` covers the 64 predictor draws only. The data-side shift in |U|
    is several times larger: in 14 of the 20 cells with a nonzero filed SD it exceeds 2 SDs.
    The median is about 4.5 SDs, and the largest is 26.7 SDs (`adult__b2`: −35.6 pairs against
    an SD of 1.34).
  - The orderings survive only because the gaps between cells are set by `n_modes` (E1), and
    those gaps are far larger than any shift.
  - So **the filed SD understates |U|'s sampling uncertainty several-fold**. That belongs in the
    threats section's disclosure (C1).
- **The audio residuals r2 W6 names.** These are the stable pairs, `n_modes` − |U|, for
  b1 / b2 / b3, filed → re-draw:
  - AudioMNIST 102 / 67 / 544 → 102 / 56 / 615;
  - SpeechCommands 5 / 0 / 346 → 2.9 / 0 / 241.

  They move by up to about 30%, and their order within each backbone and each dataset holds.

**Per cell.** Class signs: + is predicted positive, − predicted negative. The parenthesis gives
the re-draw's f against the filed θ\*. Values are as written by `predict._csv_field` (`%.12g`).

| Cell | Domain | \|U\| filed | \|U\| re-draw | f filed | f re-draw | n_excluded filed / re-draw | H2 class filed → re-draw (filed θ\*) |
|---|---|---|---|---|---|---|---|
| `elecdev__b1` | ts | 9216 | 9216 | 1 | 1 | 9216 / 9216 | + → + (+) |
| `elecdev__b2` | ts | 12288 | 12288 | 1 | 1 | 0 / 0 | + → + (+) |
| `elecdev__b3` | ts | 24576 | 24573.734375 | 1 | 0.999907811483 | 0 / 0 | + → + (+) |
| `forda__b1` | ts | 46714.0625 | 46698.25 | 0.981058100218 | 0.980726016465 | 47616 / 47616 | − → − (−) |
| `forda__b2` | ts | 63029 | 63020.0625 | 0.992770287298 | 0.992629512664 | 0 / 0 | + → + (+) |
| `forda__b3` | ts | 122650.625 | 122610.28125 | 0.965935491746 | 0.965617764381 | 0 / 0 | − → − (−) |
| `pendigits__b1` | ts | 1470.1875 | 1459.0625 | 0.957153320312 | 0.949910481771 | 1536 / 1536 | − → − (−) |
| `pendigits__b2` | ts | 2016.5625 | 2011.28125 | 0.984649658203 | 0.982070922852 | 0 / 0 | + → + (−) |
| `pendigits__b3` | ts | 3734.078125 | 3696.53125 | 0.911640167236 | 0.902473449707 | 0 / 0 | − → − (−) |
| `audiomnist__b1` | audio | 98201.921875 | 98201.921875 | 0.998961607615 | 0.998961607615 | 98304 / 98304 | − → − (−) |
| `audiomnist__b2` | audio | 131005.40625 | 131016.140625 | 0.999491930008 | 0.99957382679 | 0 / 0 | + → + (+) |
| `audiomnist__b3` | audio | 261599.96875 | 261529.015625 | 0.997924685478 | 0.997654020786 | 0 / 0 | − → − (−) |
| `sc35__b1` | audio | 98299 | 98301.109375 | 0.99994913737 | 0.999970595042 | 98304 / 98304 | + → + (+) |
| `sc35__b2` | audio | 131072 | 131072 | 1 | 1 | 0 / 0 | + → + (+) |
| `sc35__b3` | audio | 261797.90625 | 261903.328125 | 0.998679757118 | 0.999081909657 | 0 / 0 | − → − (−) |
| `adult__b1` | tab | 7731.765625 | 7722.640625 | 0.982185673908 | 0.98102650216 | 9024 / 9024 | + → + (+) |
| `adult__b2` | tab | 10388.34375 | 10352.703125 | 0.989743116425 | 0.986347477611 | 768 / 768 | + → + (+) |
| `adult__b3` | tab | 20602.890625 | 20554.59375 | 0.981463920779 | 0.979163193121 | 1536 / 1536 | + → + (+) |
| `helena__b1` | tab | 1831.375 | 1855.0625 | 0.706548996914 | 0.715687692901 | 2592 / 2592 | − → − (−) |
| `helena__b2` | tab | 2869.359375 | 2875 | 0.830254448785 | 0.831886574074 | 0 / 0 | − → − (−) |
| `helena__b3` | tab | 5131.640625 | 5132.34375 | 0.742424858941 | 0.742526584201 | 0 / 0 | − → − (−) |
| `jannis__b1` | tab | 4454.671875 | 4475.34375 | 0.859311704282 | 0.863299334491 | 5184 / 5184 | − → − (−) |
| `jannis__b2` | tab | 6349.765625 | 6377.296875 | 0.918658221209 | 0.922641330295 | 0 / 0 | + → + (+) |
| `jannis__b3` | tab | 12085.078125 | 12117.84375 | 0.874209933811 | 0.876580132378 | 0 / 0 | + → + (+) |

`n_excluded` counts excluded (k, ℓ) pairs, data-side and predictor-side together (§2). It is
unchanged because neither draw moved any mode across the 10⁻¹² exclusion floor.

## 6. E4: how far H1's and H2's statistics agree (r2 W2)

**Motivation.** H1 ranks cells by |U|. H2 thresholds f. Both have been called "μ". Within a
domain they can order the cells very differently. So a *split* verdict could reflect the choice
of summary statistic rather than the theory: H1 passes and H2 does not, or the reverse.

**The P0 facts.** These were re-derived 2026-11-30 from `prereg/predictions-v1.csv`, primary
rows, with `stats.spearman`. They match r2 W2.

| Domain | n | Spearman(\|U\|, f) | Discordant pairs (\|U\| vs f) |
|---|---|---|---|
| Time series | 9 | **0.220** | 15 of 36 |
| Audio | 6 | **−0.429** | 9 of 15 |
| Tabular | 9 | **0.767** | 7 of 36 |

- **What f is, exactly.** f = |U| / `n_modes` (§2). So f is the count with the dimension product
  divided out. E1 shows that |U|'s within-domain order is the order of `n_modes`, with ties
  broken. The two confirmatory statistics therefore sit at opposite ends:
  - |U| is almost pure dimension;
  - f is the count with exactly that dimension removed.

  This explains the low and negative agreement.
- **Audio example (r2 W2).** The count places both B3 cells at the top of audio. The fraction
  predicts both B3 cells negative.

**E4 needs no further computation.** At P7, the table above is printed beside H1's and H2's
verdicts.

**Reading rule for the verdict pair (fixed now).** A split verdict is reported as a statement
about the summary statistic, not about μ as such.

| H1 | H2 | Reported as |
|---|---|---|
| pass | pass | Both summaries of μ succeed: the count ranks benefit, and the fraction predicts its sign. E1's reading qualifies the first half. |
| pass | not pass | "The count \|U\| ranked benefit within domains; the fraction f did not predict its sign." Never "μ predicts rank but not sign". With E1: if E1 reads *ties*, the rank success is not separable from dimension. |
| not pass | pass | "The fraction f predicted the sign; the count \|U\| did not rank benefit." f is the dimension-free summary, so this is the branch in which μ's content net of dimension carried information. It remains a statement about the summary. |
| not pass | not pass | Neither summary succeeds. The disagreement between them is reported, not used to explain the failure away. |

Here "not pass" covers falsified, not supported and underpowered. An underpowered H2 has no
sign verdict, so no split reading is made from it.

## 6b. E5: is Arm S's compute cap too generous? (gap N3; added by the controller 2026-11-30, before any final result)

**Why.** Arm S's cap, `cap_S`, comes from Arm P's measured GPU-seconds, and those are CUDA-event
times. The timer's own docstring (`train/checkpoint.py:396–451`) says CUDA events count GPU idle
time. Arm P draws its masks on the main thread at the start of each step (`train/jepa.py:238`),
inside the timed window (`train/loop.py:762–770`), and the step waits for the GPU twice before
its optimizer step (`jepa.py:254, 257`). So the mask draw barely overlaps GPU work. Arm S has no
host-side mask work.

The asymmetry inflates `cap_S` and favours Arm S, which biases the benefit Δ = P − S **downward, against Arm P**, whatever Δ's sign (toward zero only
when Δ > 0; correction 2026-11-30, before any result). Red-team ruling 20 (`99-redteam-report.md:76`) picked CUDA-event timing precisely to
exclude "JEPA's mask sampling". Prereg A20 later moved the draw into the main process, and no
spec records that it then fell inside the timed window.

**Bound.** This was measured before any result: a CPU micro-benchmark of the sampler, 200 calls
per geometry, against the step times in `results/throughput_ref.csv`. The mask draw is at most
7.6 % of Arm P's step time (SC35 b2), so `cap_S` is up to 8.2 % too generous. By domain:
time series and audio 4.2–7.6 %, tabular ≤ 1.5 %. The CIFAR anchor has no Arm S. These figures
assume the trainer's main thread runs on a performance core. On an efficiency core the sampler
is 3.3–3.6× slower, and the share could reach about 27 % (FordA b2). Evidence:
`docs/paper/exploratory/w1/`.

*Erratum, 2026-12-03, before any result (the E5 review, M11).* The figures above come from the
benchmark run with no core pinned (`bench_fractions.csv`). The two pinned runs, which E5 reads,
give slightly different figures. On a performance core (`bench_fractions_pcore.csv`) the draw is
at most 7.7 % of Arm P's step (AudioMNIST b2), 4.5–7.7 % in time series and audio (the worst
backbone per dataset), and at most about 1.5 % (1.53 %, Adult b2) in tabular, so `cap_S` is up
to 8.3 % too generous. On an efficiency core (`bench_fractions_ecore.csv`) the share reaches
27.1 % (FordA b2), which is a cap inflation of 37 %. All three files were committed together on
2026-11-30 (aa28be0). E5 uses each cell's own share, so its statistic does not change. Against
the "3.3–3.6× slower" above, the pinned files' E-core/P-core ratios of the sampler's median wall
time (`bench_masks_ecore.csv` / `bench_masks_pcore.csv`) are 3.26–3.67× in time series, audio,
Adult and Helena, and 2.85–2.89× for Jannis and CIFAR-100.
(Additions of 2026-12-03, before any result, from the re-review of E5, N3 and N4: "at most" and
"Adult b2", since Helena b2 is 1.16 % and Jannis b2 0.80 %; and the ratios.)

**Statistic, fixed now.** `cap_S` is read only by Arm S's stop test (`loop.py:874`), and a smaller
cap only stops the same trajectory earlier. So the check is exact on the existing logs, with no
GPU time. After P6, for every Arm S final, re-apply the frozen stop rule (A15 and the compute cap)
to its `train_log.csv`, with `cap_S × (1 − f_cell)`. Here f_cell is the cell's measured mask share
under two readings:
- **E5-P:** the share on a performance core (the bound above);
- **E5-E:** the share on an efficiency core.

**Reported:**
- the number of Arm S runs (finals and LR-sweep points) whose stop epoch or primary checkpoint
  would change, per domain;
- for cells where any changes:
  - Δ recomputed with the earlier Arm S checkpoint, beside the primary Δ, where that checkpoint
    was kept;
  - where checkpoint GC (§9.6) did not keep it, the Arm S validation metric at the earlier stop
    epoch, read from `train_log.csv`, as a labelled proxy. No probe is re-run. (Correction made
    2026-11-30 before any result, after the Methods consolidation found that the earlier
    checkpoint is not generally kept.)

*Clarification of the proxy, 2026-12-03, before any result (controller ruling I2 on the E5
review).* The proxy is Arm S's validation top-1 at the checkpoint it would have selected had it
stopped at the earlier epoch, read from its training log: E5's `val_earlier`, the mean over the
cell's Arm S finals with a logged top-1 at both checkpoints, in points, beside the same mean at
the recorded primary (`val_primary`). It is not the value at the earlier stop epoch itself. A
plateau stop comes `patience` epochs after its best epoch, so that value would show a drop even
in finals whose checkpoint did not move. E5 keeps the literal per-run value, as
`val_at_cf_stop_epoch` in `e5_runs.csv`.

The core placement of Arm P's trainer thread is sampled during the grid (`ps -L -o psr`), as an
engineering fact. It decides which reading is the realistic one.

**Placement sample, 2026-11-30 11:16:47–11:21Z.** The run was `p4-sc35-b3-jepa-s0-lrA` (Arm P,
JEPA, an LR-sweep point), trainer pid 7128, sampled 15 times at 20 s intervals. Its two busiest
threads were on P-core CPUs (0–11; `/sys/devices/cpu_core/cpus` = 0-11, `cpu_atom` = 12-19) in all
30 busy-thread samples, and on an E-core in none. Evidence: `docs/paper/exploratory/w1/psr-samples.txt`.
**E5-P is therefore the realistic reading.** E5-E is kept as the stated upper bound.

**Reading rule, fixed now:**
- If E5-P changes no Arm S checkpoint, the bias is reported as bounded and immaterial.
- If it changes some, the affected cells' Δ under the earlier checkpoint is reported as a
  labelled sensitivity, or the validation-metric proxy where that checkpoint was not kept. The
  text states the direction: the primary Δ is biased downward, against Arm P, in those cells,
  whatever Δ's sign.
- E5 never changes a verdict and never replaces the primary Δ.
- A GPU re-measurement (≤ 2 GPU-h, after P6) runs only if E5-P flags cells and the user
  approves it.

*Definition of a flagged cell, 2026-12-03, before any result (controller ruling I4 on the E5
review).*
- A cell is flagged under a reading iff that reading moves at least one Arm S **primary
  checkpoint** in it, of a final or of an LR-sweep point.
- A run whose stop epoch (its `epochs_trained`) moves while its checkpoint does not flags
  nothing, but is counted (E5's `n_stop_only`).
- Under E5-P, the results template's T-E5-1 holds iff no cell is flagged, and T-E5-2 otherwise
  (`readings.P.flags_cells`). D26's GPU re-measurement is triggered by the same condition
  (`readings.P.d26_flags_cells`).
- This reconciles four wordings: this reading rule ("changes no Arm S checkpoint"), the template's
  T-E5-1 ("changes no Arm S run", as worded before this note), D26's question ("flags Arm S checkpoints that would move") and
  D26's ruling and the ledger ("flags cells").
- A flagged cell always has a moved checkpoint that was never kept. So "Δ recomputed with the
  earlier Arm S checkpoint … where that checkpoint was kept" (under **Reported**) cannot occur, and
  E5 reports no Δ.

*E5-review ruling I5 of the template review, 2026-12-03, before any result.* The direction "the
primary Δ is biased downward, against Arm P, whatever Δ's sign" is stated only for the flagged
cells in which an Arm S final's checkpoint moves (E5's `readings.P.clauses.not_kept`). In a cell
flagged only through an LR-sweep point (`readings.P.clauses.sweep_only`), no final's checkpoint
moves; there the bias could act only through the learning-rate choice, and its direction is
reported as not established. If every flagged cell is sweep-only, no direction is stated. *Why:*
E5 establishes the direction only through a moved final checkpoint: a cap that is too generous
lets a final train longer and select a later checkpoint.

*The D26 re-measurement, 2026-12-03, before any result (the E5 re-review, T2 and N2).* If it runs,
it writes W1's schema (`slug, backbone, stat, share_of_P_step_pct`, with `median` rows) for **all
24 Arm S cells**, tabular included, not only the flagged ones; otherwise E5 refuses the file
(exit 2). The file is committed inside the repository, under `docs/paper/exploratory/`, before
E5 reads it with `--fractions-remeasured`, so that E5's recorded inputs do not depend on where it
sat. E5 reports it as reading G, in a second run whose readings P and E must equal the first
run's (the results template, §8 and §0.6; fix round 1 of the template review, I4). Its GPU-hours come from the ledger, not from E5.

## 7. Boundaries

- **No verdict moves.** No E-analysis enters `scorecard.py`'s verdicts, the decision tree
  (05 §8.1 / RD-B10), or the abstract's confirmatory sentence. In the paper they appear in a
  section or appendix headed "Exploratory analyses (pre-declared 2026-11-30)", and each result
  carries its label.
- **Nothing is added later without a label.** An analysis not in this file, if one is ever run,
  is a dated addendum labelled *post hoc*. It is not a revision of this plan.
- **This is not an amendment.** This file does not touch `prereg/`. It is a dated declaration
  that sits under the prereg's own rule for exploratory analyses (prereg lines 1935–1936).

## 8. How to verify the date

What makes this plan worth anything is that it existed before the results. A reader can check
that in four steps.

1. **The commit.** This file is committed on branch `paper/drafts-r2` before the P4 phase gate
   (gate-ledger Entry 17 or later), and pushed to the GitHub remote once the user approves the
   push.
   - `git log --format='%H %cI' -- docs/paper/exploratory-plan.md` gives its first commit and
     commit time.
2. **The push.** A commit's own date is set by the committer's machine, so on its own it proves
   nothing. The independent timestamp is when GitHub *received* the push. It shows in the
   branch's commit list on GitHub and in the repository's push events.
3. **The gates.** Each later phase-gate ledger entry, from P4's on, records sha256 values and
   dates. If this file's commit precedes the ledger entry that first reports any final verdict,
   the plan predates the results.
4. **E3's numbers.** These can be re-derived from P0 inputs alone: the wrapper of §5.1, run
   against `5b64eab`'s frozen code and the hash-checked data, reproduces them. They need no
   training output.
