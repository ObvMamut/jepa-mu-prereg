# V3 report: Methods §4.3–§4.6 (`docs/paper/drafts/methods-protocol.md`)

**Status: DONE_WITH_CONCERNS.**

**Produced:** `/home/mamut/all/programming/JEPA-RESEARCH/.claude/worktrees/paper-drafts/docs/paper/drafts/methods-protocol.md`.
It is a new file, uncommitted, and no other file was touched.

**Contents:**
- §4.3: arms and matching, including cap_S and Table 4, the per-dataset horizons.
- §4.4: endpoints.
- §4.5: mediators.
- §4.6: the statistical plan. It holds one decision table (Table 5) and, after the table, the
  B1/B2 paragraph (§4.6.4).

**Numbering:** it continues `methods.md`. Tables start at Table 4 and equations at Eq. 6, because
methods has Tables 1–3 and Eqs. 1–5.

**Word count** (`wc -w`): **8,573** in total.

| Part | Words |
|---|---|
| Front matter | 423 |
| §4.3 | 2,728 |
| §4.4 | 1,620 |
| §4.5 | 775 |
| §4.6 | 3,027 |
| Table 5 alone (inside §4.6) | 1,318 |

The line anchors, the six [Code note] blocks and the five [Open item] blocks are editorial. They
shrink at M7, but the section stays long for a Methods part (see the concerns).

## 0. Premise correction (said once, then followed the prereg)

The task names "Arm J (JEPA)" and "Arm P (the continuation/probe arm, per the prereg)". Neither
the prereg nor the code has an Arm J.

- In the prereg, **Arm P is the JEPA pretraining arm** (code `jepa`), Arm S is supervised from
  scratch (`sup`), and Arm R is the random-init floor (`rand`; `runner/plan.py:58`).
- The "continuation" is **Arm P seed 0's run to H_fix = the epoch cap** (pr:2003–2008). It is
  part of Arm P.

The draft uses the prereg's names and says once, under "Scope and conventions", that the
continuation is not a fourth arm.

## 1. Claim → anchor table

pr = `prereg/preregistration.md` (prereg-v1.1). am1 = `prereg/amendment-1-g3-grid-freeze.md`.
Code is at main `5b64eab`, relative to `src/jepa_mu/`. Every pr/am1 line was re-checked by grep
against the files.

| § | Claim in the draft | Prereg / amendment anchor | Code anchor |
|---|---|---|---|
| 4.3.1 | Three arms. Arm P has 3 seeds, Arm S 5 seeds, and Arm R is Arm P's step-0 encoders, eval mode, no BN recalibration | pr:1959–2032, 2016–2018, 2075–2076, 1762–1766 | `runner/plan.py:58` ARMS; `eval/stage.py:301` build_rand_primary |
| 4.3.1 | The anchor is Arm P only, LR 1e-3, unswept, with no S and no R | pr:1966, 1741, 1765 | — |
| 4.3.1 | P and S differ only in objective and data. Shared optimizer, wd, clipping, batch, schedule over the P cap; no augmentation | pr:1957–1975, 2016–2023 | `train/optim.py:68–100` |
| 4.3.2 | Eq. 6: warmup-cosine over S = spe·cap, W = max(3spe, rhu(0.05S)), η_min = base/100 | pr:1967 | `train/optim.py:68` warmup_steps, `:83` lr_at |
| 4.3.2 | Validation signal: JEPA loss with 8 fixed mask draws, rng(2000+j); S uses val top-1 | pr:1977–1994 | — |
| 4.3.2 | Eq. 7, A15: relative 1e-3, strict; best from epoch 1; stop iff e−e\* ≥ p ∧ e ≥ W_ep+p; p = max(8, ⌈cap/10⌉); S mirror | pr:1995–2002 | `train/stopping.py:40` REL, `:44` patience_for, `:54` PlateauStopper |
| 4.3.2 | W_ep = ⌈W/spe⌉, which equals the literal fractional clause for integer e | pr:1998; 02 §1.6 (R5) | `train/optim.py:74` warmup_epochs |
| 4.3.2 | Table 4: caps, patience, W_ep, earliest stop, sweep truncation, 3×cap ceiling. Data-free arithmetic; tabular W_ep holds for spe ≥ 2 | pr:1970; am1:11 | `train/stopping.py:44, 111, 149` |
| 4.3.2 | Seed 0 continues to H_fix; primary stays e\*; cap_S uses the decision epoch | pr:2003–2008 | `train/loop.py:85–96` |
| 4.3.2 | Divergence: primary is the best finite checkpoint or step 0; never dropped; RD-C2 gives no hfix | pr:2009–2012; RD-C2 am1:248–254 | `train/jepa.py:254–259` |
| 4.3.3 | Eq. 8: cap_S = mean over 3 P seeds of GPU-s at the primary stop decision; RD-C3 for cap/diverged; probe term 0 | pr:2024–2028; RD-C3 am1:256–262 | `runner/sweep.py:666` _primary_gpu_s; `train/stopping.py:170` plateau_decision_epoch, `:178` cap_s |
| 4.3.3 | GPU-s bracket definition | pr:2026–2028 | `train/checkpoint.py:396` GpuSecondsMeter; `train/loop.py:762–770` (N3) |
| 4.3.3 | S stops at the nearest boundary, predicted: G + G/(2e) ≥ cap_S; priority plateau > cap > ceiling; ceiling = 3 × P cap; η_min past the P cap | pr:2018–2020, 2029–2031; 02 §2.2 A26 | `train/stopping.py:111, 116, 128`; `train/loop.py:862–885`; `train/supervised.py:202–207` |
| 4.3.3 | Budget-censored flag | pr:2031–2032 | not computed (A1); `analysis/benefit.py:792` GRID_COLUMNS |
| 4.3.4 | Two-point grid {3e-4, 1e-3}; the 25 h rule; estimate 32.4 GPU-h | pr:2038, 2322–2325; am1:8, 16 | `runner/sweep.py:128` LEGAL_GRIDS |
| 4.3.4 | Seed 0 only; P read at ⌈cap/4⌉ on the full-cap schedule with plateau off; S read at first boundary ≥ cap_S/4 | pr:2039 | `train/stopping.py:149, 158`; `train/loop.py:862–885` |
| 4.3.4 | Selection: P by val linear probe (probe seed 0, own 3-LR grid), S by its own head; ties lower; non-finite ineligible; all diverge gives the lowest LR | pr:2040–2041, 2045–2054 | `runner/sweep.py:287` select_sweep_lr |
| 4.3.4 | Order P sweep → P finals → cap_S → S sweep → S finals; excluded from cap_S; "parity by construction" | pr:2042–2043 | `runner/sweep.py` (module) |
| 4.3.4 | Two config layers. Derived holds the winning LR and cap_S; RD-C4 keeps sweep LRs and the anchor 1e-3 frozen; derived.csv row = ledger record; Entry 17+ mirror (ADJ-1b) | pr:2083–2089; RD-C4 am1:264–270; 99 ADJ-1b (99-redteam-report.md:2186) | `runner/sweep.py:110–112` DERIVED_CSV |
| 4.4.1 | Terminal layer, mean-pooled; no layer search; online encoder (Q4) | pr:1707–1725 | `eval/protocol.py:11` LAYER |
| 4.4.2 | Probe BN1d(affine=False)→Linear; AdamW wd 0, cosine, 100 ep, batch 1024; LR grid; selection by mean val top-1 over 3 seeds, ties smaller; CPU float32; 2,664 fits | pr:1729–1745 | `eval/protocol.py:16–20`; `eval/lr_select.py:14`; `eval/linear_probe.py:288` |
| 4.4.3 | Eq. 9: Δ, d, s_pooled; no seed dropped; J = 0.8686 | pr:1782–1789 | `analysis/stats.py:670` cell_parts, `:375` hedges_j; `analysis/benefit.py:459` cell_benefit |
| 4.4.3 | Two-stage cluster bootstrap, B = 10,000, id 1, percentile CIs | pr:1790–1792, 1862–1872 | `analysis/stats.py:310` resample_cell_draw |
| 4.4.3 | Eq. 10: hybrid interval; SE from rescaled bootstrap arm-mean variances; Welch ν; strict exclusion; 13.5–15.9% vs 2.9–4.5%; the cost at 1.5 pts | pr:946–959, 1793–1812 | `analysis/benefit.py:368` hybrid_interval; `analysis/stats.py:384` welch_df |
| 4.4.3 | An incomplete cell is not resolvable and stays in the denominator; dropped from rank stats; RD-A8 non-finite features | pr:1813–1815; RD-B4 am1:192–198; RD-A8 am1:144–150 | `analysis/benefit.py` (cell_inputs) |
| 4.4.4 | Δ_fix: seed 0 at H_fix minus the mean of 5 S; no CI; missing on divergence or ladder item 3 | pr:1740, 2003–2008; RD-C2 | `analysis/benefit.py:537` delta_fix; `analysis/scorecard.py:151–156` |
| 4.4.5 | kNN k ∈ {10, 20, 200}, τ = 0.07, gallery train−val, "ranks only" | pr:1749–1754 | `eval/protocol.py:35–36`; `eval/knn.py:51`; `analysis/benefit.py:563, 697` (N1) |
| 4.4.5 | Attentive delta on P seed 0, context only | pr:1755–1761; RD-A7 am1:136–142 | `analysis/benefit.py:618, 713` |
| 4.4.5 | Retrieval audit: mask seeds 1001/1002, 1,000 permutations, strict < 99.9th pct; cell flagged iff ≥ 1 of 3 runs; never excluded | pr:1767–1778; RD-A2 am1:112–118; RD-A3 am1:120–126 | `eval/retrieval_audit.py:119`; `analysis/benefit.py:325` |
| 4.5.1 | Snapshot cadence: step 0, quarter epochs 1–5 at rhu(k·spe/4), every 5th epoch, primary, final; full SVs centred and uncentred | pr:1819–1829 | `mediators/snapshots.py:58` snapshot_steps |
| 4.5.2 | Eq. 11: RankMe; no ε; not normalised; centred used | pr:1830–1834 | `mediators/snapshots.py:91` rankme |
| 4.5.3 | Early-rank slope 21 pts; C6 5 pts; per-cell seed mean; same resampled ip as d | pr:1840–1844; RD-B2 am1:176–182 | `mediators/snapshots.py:128, 202`; `analysis/robustness.py:369` (C6 via ip) |
| 4.5.4 | Eq. 12: realised count κ = 1, t = 5, strict, centred, seed mean; secondaries reported, never promoted | pr:1835–1839 | `mediators/snapshots.py:111, 202–249`; `eval/stage.py:847–864` (A2, N4) |
| 4.5.5 | L1, L2, L3 = H1; mediation uses the slope | pr:1845–1847 | `analysis/secondary.py:737` |
| 4.6.1 | 24 cells, 9/6/9; no drop | pr:1851–1855; am1:9 | `analysis/frozen.py:85` DOMAIN_WEIGHTS |
| 4.6.1 | Spearman = Pearson of average ranks | pr:1889–1890 | `analysis/stats.py:149, 158` |
| 4.6.1 | Eq. 13: pooled estimator; renormalised over defined domains | pr:764–780, 1891–1895 | `analysis/stats.py:175` pooled |
| 4.6.1 | Streams [20261118, 900, id, …], ids 1–9, B 10,000/2,000, replicates outermost, TS/audio/tab order, dataset clusters, draw order, linear percentiles, conditional on test sets | pr:1851–1888; RD-B2/B3 am1:176–190 | `analysis/stats.py:249, 310, 337`; `analysis/frozen.py:60–73` |
| 4.6.1 | Tie tolerance 1e-9; MC-fragile band 219–281 / 941–1059 | RD-B9 am1:232–238; RD-B2 am1:176–182 | `analysis/stats.py:117–134, 711`; `analysis/frozen.py:56` |
| 4.6.2 | Spearman(\|U\|, f) = 0.220 / −0.429 / 0.767 over the 24 filed primary rows (P0 fact, re-derived) | r2 W2; `prereg/predictions-v1.csv` | script `scratchpad/v3/w2_spearman.py` (output: ts 9 0.22; audio 6 −0.429; tab 9 0.767) |
| 4.6.2 | T_b order B2 > B3 > B1 against the \|U\| backbone order B1 < B2 < B3; H3 reads \|U\| only through H1's pass | pr:1034, 1063–1067 (H3 clauses), methods §4.2.6 | `analysis/frozen.py:82` T_B; `analysis/secondary.py:482` |
| 4.6.3 T5 | H1 statistic, pass/falsified/not supported/undefined; leverage report-only | pr:730–780, 1891–1901 | `analysis/confirm.py:288, 307, 354`; `analysis/frozen.py:44` |
| 4.6.3 T5 | H2 statistic (f ≥ θ\*), BA, RD-B1 strata, verdict order, scored, exclusions, incomplete | pr:928–944, 946–959, 963–999, 1909–1914; RD-B1 am1:160–166; am1:12 | `analysis/confirm.py:377, 385, 398, 412`; `analysis/stats.py:506`; `analysis/frozen.py:45–48` |
| 4.6.3 T5 / Eq. 14 | H3 EMS, v̄ (RD-B5), B = 2,000 with no dataset draws, H3b vs T_b, ties mismatch, verdict RD-B6, Henderson III | pr:1021–1067, 1915–1921; RD-B4–B6 am1:192–214 | `analysis/secondary.py:448, 475, 482, 507`; `analysis/stats.py:569`; `analysis/frozen.py:49` |
| 4.6.3 T5 | H4 links fail < 0.4 or lower ≤ 0 (first); hold ≥ 0.7; mediation 0.1; uninformative < 0.1; pass per RD-B7; localizing labels; exploratory flag | pr:1069–1103, 1036–1046; RD-B7 am1:216–222 | `analysis/secondary.py:707, 724, 737, 787–790`; `analysis/frozen.py:50–52` |
| 4.6.3 T5 | Anchor OK: id 9, B = 10,000, both lower > 0; b1 alone if b3 dropped; at n = 3, lower = min seed (data-free, checked) | pr:1045–1046, 1096–1098; RD-B10 am1:168–174 | `analysis/secondary.py:830`; `analysis/scorecard.py:497` |
| 4.6.3 T5 / Eq. 15 | H5 Δρ_c, paired id 6, 10th-percentile bound, margin 0.10, verdicts, C4-audio drop, discarded replicates, undefined comparison, C3 by m | pr:1105–1183, 1556–1563, 1581–1615 | `analysis/robustness.py:139, 149, 275, 296, 301, 369, 457`; `analysis/frozen.py:53` |
| 4.6.3 T5 | Global gate ≥ 0.7; disattenuation; R̂ ≤ 0 not estimable; flagged > 1 | pr:736–737, 1902–1908 | `analysis/robustness.py:471, 487`; `analysis/stats.py:613, 633` |
| 4.6.3 T5 | frac_unstable_eq: exploratory, id 7, no threshold | pr:1924–1932; RD-B8 am1:224–230 | `analysis/robustness.py:525` |
| 4.6.3 T5 | Tree rows 1–6, flat and non-exclusive; row 4 names the deciding controls | 05:1320–1327; RD-B10 am1:168–174; pr:1943–1944 | `analysis/scorecard.py:181–209, 548–562`; `analysis/robustness.py:457` |
| 4.6.3 | W8 example: 4 positive + 2 negative, 2 + 2 right, gives point BA 0.75 and lower bound 0.5 (data-free, checked) | pr:986–993 | `analysis/stats.py:506` |
| 4.6.4 | B1 = RD-B6 against pr:1049–1050, 1063–1064; B2 = RD-B7 against pr:1075–1080; both frozen at G3 before any grid run | am1:104–106, 208–222 | `analysis/secondary.py:482–504, 787–790` |
| 4.6.5 | Confirmatory family {H1, H2}; no alpha spending; power planning numbers | pr:1933–1944 | — |

## 2. NEW code ↔ prereg discrepancies (beyond the results-template report's 11): **5**

None changes a confirmatory verdict. Two need a ruling before the paper reports the quantity
(N1, N3). One needs only a disclosure (N5). Two are text-level (N2, N4).

**N1 — What the kNN secondary statistic is. Low; needs a ruling before reporting.**
- **Prereg:** pr:1753–1754 says kNN "feeds only the within-domain Spearman of a kNN-based
  benefit column". It does not say Spearman of what against what.
- **Code:** `analysis/benefit.py:697` `knn_rho` computes Spearman(d_kNN,k, d_linear) per domain
  and k. That is agreement with the linear benefit, an engineering reading (digest B G9), not a
  frozen RD reading.
- **Alternative reading:** Spearman(|U|, d_kNN,k), which is H1's statistic on the kNN column.
  04 §3.1's "LP ranking is not a probe artifact" fits the code's reading.
- **Effect:** none on any verdict. It decides which number the paper prints.
- **Draft:** written as [Open item N1] in §4.4.5.

**N2 — How "the nearest boundary" to cap_S is chosen. Text-level, no behaviour change.**
- **Prereg:** pr:2029–2031 says only "S stops at the boundary whose cumulative GPU-s is nearest
  cap_S".
- **Canonical 02 at the freeze:** it adds "predicted from the running mean epoch time (A26)".
  This was checked with `git show prereg-v1:docs/architecture/02-training.md`, lines 347–348.
  pr:1952 makes 02 canonical.
- **Code:** `train/stopping.py:116–125` follows 02: stop iff cum + (cum/e)/2 ≥ cap.
- **Effect:** none. The prereg's copy is incomplete, and no online rule could know the next
  epoch's GPU-s.
- **Draft:** written as [Open item N2] in §4.3.3.

**N3 — The GPU-seconds bracket is wider than the prereg's definition. Low to medium; unmeasured.**
- **Prereg:** pr:2026–2028 says "CUDA-event GPU-seconds bracketing forward, backward, optimizer
  step and EMA update".
- **Code:** `train/loop.py:762–770` brackets the whole `arm.train_step`. That includes:
  - Arm P's host-side mask draw, `mask_indices` (`train/jepa.py:238`);
  - the host-to-device copy;
  - the two host syncs, `float(total)` and `float(norm)`.

  `GpuSecondsMeter`'s docstring (`train/checkpoint.py:396–411`) confirms that CUDA events count
  GPU idle time inside the bracket. No spec text discloses this (02 and 06 were grepped).
- **Effect:** Arm P does more host work per step (mask sampling), so the extra time inflates
  Arm P's GPU-s and therefore cap_S. That is generous to Arm S, and so biases Δ downward. The
  size is unknown: it is a few milliseconds of host time per step, against GPU step times. It
  could be measured from existing P1 or P2 logs only if host-side timings were logged, which I
  did not check.
- **Draft:** written as [Open item N3] in §4.3.3.

**N4 — An unlisted fourth realised-count combination. Text-level; no effect while A2 stands.**
- **Prereg:** pr:1838–1839 pre-lists the secondaries "κ = 2 and t = epoch 2" (read: κ = 2 at
  t = 5, and κ = 1 at t = 2).
- **Code:** `mediators/snapshots.py:248` also computes `realized_unstable_count_k2_t2`
  (κ = 2, t = 2).
- **Draft:** if it is ever reported, it is labelled exploratory ([Open item N4], §4.5.4).

**N5 — Divergence also fires on a non-finite gradient norm. Low; needs disclosure only.**
- **Prereg:** pr:2009–2010 says "training or validation loss becomes non-finite".
- **Code:** `train/jepa.py:257–259` raises `Diverged("grad_norm")` before `opt.step()`. It
  follows 02 plan ruling R10 (02-training.md:784–791). That ruling is Phase 2, so after the
  freeze, and it is not in amendment 1.
- **Effect:** a divergence moves about one optimizer step earlier. The primary checkpoint is
  unchanged. cap_S via RD-C3 changes negligibly for a diverged seed.
- **Draft:** written as [Open item N5] in §4.3.2.

**Checked and not counted:**

- **W_ep = ⌈W/spe⌉** (02 R5, `train/optim.py:74`). For integer e, "e ≥ W/spe + p" ⇔
  "e ≥ ⌈W/spe⌉ + p". The ceiling *is* the literal reading, so there is no discrepancy. This
  holds even for the three tabular caps, where W/spe is fractional. The draft says so in §4.3.2.
  02's claim that the clause "has no meaning for a fractional W_ep" is wrong but harmless.
- **Probe LR selection by summed correct counts** (`eval/lr_select.py:14`). It is equivalent to
  the mean val top-1 over one validation split.
- **Sweep "parity by construction"** (pr:2043). This is parity in run count and rule, not in
  tuning GPU-s, because P sweep points run ⌈cap/4⌉ epochs while S points run cap_S/4. It is a
  design property, not a code deviation. The draft states it plainly in §4.3.4. V2 may want it
  in the threats section.
- **H2 edge rule on a domain with zero resolvable cells.** It is verdict-neutral and already
  inventoried elsewhere.

## 3. Rulings applied in the text (as instructed)

- **A1** (§4.3.3, Table 5): the prereg text is the plan, with a bracketed note. The note also
  carries the report's open sub-question, whether `hard_ceiling` counts as "the cap".
- **A2** (§4.5.4): the prereg is the plan, with a bracketed note. Per-run counts exist; the
  per-cell mean and the secondaries do not.
- **A3** (Table 5, H1): pass requires point > 0 **and** lower > 0, with the note naming the
  controller ruling.
- **A4** (Table 5, H2): the prereg order (edge rule, then one-sided) is the plan, with a note
  that the code order differs and that only the printed reason can change.
- **B3** (Table 5, tree): the row fires for any H5 ≠ pass. The deciding controls are named, and
  the paper says "the one-epoch diagnostic ties μ" only if C6 is among them. The code fix is on
  `fix/analysis-prereg`.
- **C4** (Table 5, anchor OK): passing reduces, but does not rule out, an implementation fault.
- **W1:** the r2 replacement idea is in the §4.6.3 H5 bullet. "Despite this" is not used.
- **W2:** |U|, f and T_b are named apart (§4.6.2). The P0 Spearman values were re-derived.
- **W8:** stated plainly in the reading notes, with a **corrected** example (see §5).
- **ADJ-1b:** stated as the plan in §4.3.4.
- **B1/B2:** disclosed as amendment-1 readings in §4.6.4.

## 4. Requests to other owners (not edited)

- **V2, `methods.md`:**
  - (a) Lines 20–26 still say §4.3–§4.6 "are drafted separately". Point them to
    `methods-protocol.md`, or merge it in at M7.
  - (b) §4.2.8's last paragraph still has "If μ beats them, it does so despite this" (r2 W1).
  - (c) If §4.2.6 gains the W2 agreement numbers, they must match 0.220 / −0.429 / 0.767.
  - (d) Methods.md "H5 compares μ with C4 and C5" should say |U| (W2 naming).
  - (e) Table and equation numbering: mine continue at Table 4 and Eq. 6. Renumber if methods
    gains any.
- **V2, threats S5 / I1:**
  - Do not reuse r2 W8's audio example as a case of "CI includes 0.5" (§5 below).
  - N3 belongs in I1's "Not covered" list once it is ruled on.
  - The sweep's parity is in runs, not GPU-s (§2, checked and not counted).
- **V4, `exploratory-plan.md`:** checked against V4's file on disk (lines 94–97): E1 = W1
  dimension product, E2 = W3 e*/Δ_fix, E4 = W2 agreement. My references in §4.5.3, §4.6.2 and
  §4.6.3 match. No action.
- **V5, the audit:** N1–N5 above, plus the W8 example correction.
- **V1:** the tree is flat. Row 3 does not read L1/L2 and can co-occur with rows 1 and 2
  (already C1 in the template report). The branch map should not assume exclusivity.
- **Controller:**
  - ruling needed on N1 (which kNN Spearman is reported) and on N3 (measure or disclose);
  - A1's hard-ceiling sub-question;
  - N5 and N2 need only disclosure, which the draft provides.

## 5. Other findings

- **r2 W8's example does not show what W8 claims.** The audio case is 5 positives (3 right) and
  1 negative (right). Under RD-B1's stratified bootstrap it has point BA 0.80 but a **CI lower
  bound of 0.60**, not ≤ 0.5:
  - TNR\* is always 1, because the single negative is resampled from a correct cell;
  - P(TPR\* = 0) = 0.4⁵ ≈ 1%, which is below 2.5%.

  W8's conclusion (a point pass with a CI that includes 0.5) is still reachable. The draft uses a
  verified example: 4 positives (2 right) and 2 negatives (both right) give point 0.75 and
  lower bound 0.50, since P(TPR\* = 0) = 1/16. Both were checked with a pure-Python bootstrap,
  B = 10,000, linear percentile (`scratchpad/v3/w8_check.py`). Output: `(0.8, 0.6)`,
  `(0.75, 0.5)`, and the anchor lower bound equal to the minimum seed, 0.3 = 0.3.
- **A citation in the prereg does not hold up.** pr:1743–1745 cites arXiv:2501.18452 for "the
  optimal probe LR shifts with the pretraining setup". I fetched it this session through the
  arXiv API. Its title is "Clustering Properties of Self-Supervised Learning" (ReSA, ICML 2025),
  and the abstract says nothing about probe LRs. `research/literature/00-landscape.md:132` and
  ED:261 cite the same ID for "sub-minute CIFAR probes", which the abstract does not state
  either. The draft explains the probe grid **without** this citation. The paper must not repeat
  it.
- **The wave-3 context overstates where |U| is used.** It says |U| is "used by H1, H3, H4 and
  H5". H3's statistic is the grid decomposition and T_b. H3 reads |U| only through "H1 passes"
  in its falsification clause. The draft states this precisely (§4.6.2).
- **2 pytest processes were running** (another agent's) when I ran the small pure-Python check,
  which ran under `nice -n 19` in milliseconds. Nothing heavy ran. MemAvailable was 20.4 GB.

## 6. Citations

- **arXiv:2210.02885** (RankMe, `garrido2022rankme`): reused from review-r1 §1c (✅), as allowed.
- **arXiv:2501.18452:** fetched this session, title "Clustering Properties of Self-Supervised
  Learning". **Not cited** (see §5).
- No other ID appears in the draft.

## 7. Validation done, and not done

**Done:**
- Every pr/am1 line anchor was grep-checked against the frozen files.
- Code anchors were read at main `5b64eab`.
- Table structure: 21 rows, 8 pipes each. No line in the file matches `]:`.
- Inline math: there is no space before a closing `$`, and every math span sits on one line.
- `pandoc 3.6 -f markdown -t latex --columns=72` parses the file. Both tables become
  `longtable`, and all 12 [Code note]/[Open item]/[Ruling] blocks survive.
- The data-free W8 and anchor arithmetic was checked by script.
- Spearman(|U|, f) was re-derived from `prereg/predictions-v1.csv` (`scratchpad/v3/w2_spearman.py`).

**Not done:**
- No LaTeX compile of the file, and no `build.py` run. The build script would need this file
  added to its list.
- No measurement of N3.
- No check of the `fix/analysis-prereg` branch's state.
