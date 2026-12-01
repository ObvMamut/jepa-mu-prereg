# V2 report — referee review r2 applied to Methods, Threats, Related Work and Appendices A and D

**Status: DONE_WITH_CONCERNS.**

- **Worktree:** `/home/mamut/all/programming/JEPA-RESEARCH/.claude/worktrees/paper-drafts`, branch `paper/drafts-r2`, base `ebaa809`. Nothing was committed.
- **Files touched** (all mine), with `git diff --stat` against HEAD:
  - `docs/paper/drafts/methods.md`: +/- 283 lines
  - `docs/paper/drafts/threats-to-validity.md`: 208
  - `docs/paper/drafts/related-work.md`: 107
  - `docs/paper/drafts/appendix-reproducibility.md`: 35
  - `docs/paper/drafts/appendix-preregistration.md`: 46
- **Not touched:** `docs/paper/references.bib`. No new arXiv ID entered any file.
- **Counts:**
  - 33 r2 items fixed;
  - 2 partly fixed (X7, CL2);
  - 1 deferred and rejected for this pass (CL4);
  - 3 needing no change in my files (X4 and O14, fixed at `a24e174`; W9, whose fix is in the outline);
  - 3 r2 sub-claims rejected on evidence (§2 below).

---

## 1. Item by item

### Majors

| Item | Status | Where, and what |
|---|---|---|
| **W1** | fixed | **methods §3.4:** names the comparator. Spearman(\|U\|, n_data·n_pred) is 1.000 / 0.956 / 0.996, and the dimension reading holds "not only in saturated cells: no tabular cell is saturated, and the tabular correlation is still 0.996". **methods §4.2.8:** uses r2's sentence, "A product of the two dimension counts could beat each one alone, so an H5 pass against C4 and C5 does not separate stability from dimension". It openly corrects the prereg §8 "although" gloss, without changing the test, and points to E1 with "|U|'s content beyond dimension is supported only if |U| beats that product" (prereg §10.6 makes it exploratory). **threats C1:** the bullet "the count tracks dimension in every domain, saturated or not"; the mitigation says controls C4 and C5 each cover one half and neither covers the product; "Not covered" is rewritten in verdict terms. |
| **W2** | fixed | **methods §3:** a notation box separating \|U\| (`unstable_count`; H1, H4 and H5, and H3 through "while H1 holds") from f (`frac_unstable` = \|U\|/(n_data·n_pred); H2). **§4.2.4 and §4.2.6:** each statistic is named at every use. **§4.2.6:** a new paragraph, "Two summaries of μ, which order the cells differently", gives 0.220 / −0.429 / 0.767 and the audio B3 example. **threats:** new threat C7, "H1 and H2 test two different summaries of μ" (threat, mitigation, not covered), with exploratory analysis E4. A split verdict is a statement about the summary. |
| **W3** | fixed | **threats I2:** now "Three consequences". The new bullet "Coupling with the early-rank statistics" names L2 (Spearman of the early-rank slope over epochs 0–5 with benefit) and control C6 (RankMe slope over epochs 0–1). Its direction is known: toward L2 "holds" and toward an H5 shortfall decided by control C6. Its size is not. Added a mitigation bullet (exploratory analysis E2: the e\* table, and L2 and Δρ(\|U\|, C6) on Δ_fix) and a "not covered" bullet. **methods §4.2.8:** a C6–L2 coupling sentence pointing to I2 and E2. |
| **W4** | fixed, with one number corrected | **methods §3.3:** r2's replacement. Additivity holds per pair, not for the count; the {2,2} versus {1.2,1.2,1.2} counterexample. The filed counts are "to within 0.2 % of their variance, additive in log across dataset and backbone… a property of our initialisation, not of the theory". **§4.2.4:** a new "third fact" paragraph gives the exact shares. **Correction:** r2's "≤ 0.14 %" is slightly wrong. The tabular interaction share is 0.1411 %, so the paper says 0.141 % or "within 0.2 %" (§2, [3]/[11]). |
| **W5** | fixed (my part) | **methods Scope:** §4.3–§4.6 are "drafted separately, in `methods-protocol.md`". The content is V3's. |
| **O3** | fixed | **rw §2.2:** removed "built to tell them apart" and "If μ still fails, the second reading gains weight". It now says: "the variation it shows does not come from differences of protocol between studies. The variance decomposition (H3) says how much of that variation is systematic, and μ is one pre-registered candidate…". It adds that a failure of μ is evidence against μ or its init-time estimate, not evidence for the second reading. |

### Minors and nits

| Item | Status | Where, and what |
|---|---|---|
| **W6** | fixed | **methods §4.2.2:** new paragraph. The data side is a single estimate: one hashed subsample and one 1,024-draw mask stream. Four primary rows are 20,000-row subsamples (SpeechCommands has 84,843 clips). The filed spread covers only the 64 predictor draws. Points to threat C1 and E3. **threats C1:** a "third problem" block. Audio's dataset share of log \|U\| is about 10⁻⁶, so within audio H1 tests backbone order. The audio dataset ordering and the H2 split rest on 0–544 stable pairs (listed). The time-series dataset share of 0.926 mostly reflects input dimension (16 / 96 / 496). There is one data-side draw, with the SD over predictor draws only, and exploratory analysis E3 re-draws it. |
| **W7** | fixed | **methods §4.2.6:** H3b paragraph. The two backbone predictions disagree: T_b orders B2 > B3 > B1, while \|U\| orders B1 < B2 < B3. A mechanism claim rests on H3b's T_b ordering. **threats C4:** a "third fact" bullet and an updated mitigation. "Not covered" says neither ordering shows that width drives a backbone effect. |
| **W8** | fixed | **threats S5:** renamed "Multiplicity, and a point-threshold pass rule". H2 passes on a point BA ≥ 0.75, while falsification needs ≥ 2 scored domains with CI lower bound ≤ 0.5. Worked audio example: BA = (3/5 + 1/1)/2 = 0.80, with the class counts and the CI beside every BA. **methods §4.2.6:** "Its pass rule is a point threshold on balanced accuracy, with no interval required, as §4.6 states". V3's `methods-protocol.md` now states this (l.702–712). |
| W9 | no change in my files | The fix goes in the outline's §7 list (V1). I2 and I3 already carry the disclosure. |
| **O4** | fixed (rw) | **rw §2.1:** "We take as a working hypothesis that whether pretraining helps is a property of a (data, recipe) pair, not of the method alone…". The intro half belongs to V1. |
| **O6** | fixed | **rw §2.5:** "Several informative 2026 JEPA studies run at small scale." 2608.10145 is described as "roughly 25 US dollars of rented compute and evaluated entirely on one laptop CPU". The dollar sign is spelled out to avoid pandoc math. |
| **O7** | fixed | **rw §2.6:** "One small-compute JEPA study already practises…" (2611.05577, "each tested once on held-out data"). 2606.11387 is moved "Outside JEPA… run on A100 and L40S hosts, froze its promotion rules before its expensive continuations". Its abstract confirms val_bpb, "Windows A100 and Linux L40S" and "frozen promotion rules before expensive continuations". |
| **O8** | fixed | **A-JEPA:** "state-of-the-art results on several audio and speech classification tasks, against models with externally supervised pretraining", which matches the abstract; the AudioMAE claim is removed. **Audio-JEPA:** "comparable to wav2vec 2.0 and data2vec on X-ARES with under a fifth of their training data", which also matches. |
| **O9** | fixed | "trailed plain value prediction across 147 real datasets, at 32:70 wins to losses on classification and 8:24 on regression, in one run per arm", matching the abstract. |
| **O10** | fixed | "with encoders pretrained on one corpus, V-JEPA was level with VideoMAE on the POCUS benchmark under linear probing (65.4 ± 11.7 against 66.5 ± 13.1)…", matching the abstract. "In-distribution" is removed. |
| **O11** | fixed | "on images, where the source paper disclaims that quantity, and on an image-like audio token grid, where we take the disclaimer to apply by analogy". |
| **O12** | fixed (rw) | The positioning summary drops "qualitative or empirical" and hedges with "mostly compare self-supervised objectives". |
| **O13** | fixed | **appendix D.7:** "Bitwise agreement is claimed only on this machine… We have not tested whether it holds on another card of the same type." |
| O14 | already fixed at `a24e174` | — |
| **O15** | fixed | "long established" becomes "established". |
| **O19** | fixed | **methods §3.3:** "all on one A100" is dropped (not needed there). **methods §4.2.8:** "spectral metrics are known to be sensitive to estimation choices [2608.23182]". rw l.219 keeps "all on one A100" (see §2). |
| **X1** | fixed (my side) | **rw §2.3** now has the X1 wording: "evidence about the theory's extension and about our estimator, which the design cannot separate… The mediator chain (H4) can say which link failed, not why". The positioning summary matches. The intro (V1) still needs it. |
| X4 | already fixed at `a24e174` | — |
| **X5** | fixed | **methods §3.4 and §4.2.8:** Spearman(\|U\|, C4·C5) = 1.000 / 0.956 / 1.000 and Spearman(\|U\|, n_modes) = 1.000 / 0.956 / 0.996, each named. |
| **X6** | fixed | **methods §4.2.11:** "about 100 s (99.96 s measured; amendment 1). The 110.3 s per epoch that amendment 1's pricing table gives… is a thermally discounted pricing rate, not a measurement". **appendix D.4.1:** "about 100 s (99.96 s; amendment 1, Entry 10)". |
| **X7** | partly | All three of my sites (rw §2.5, threats E4, appendix D.7) carry the figure, hedged. The TBD now reads: "pin the section; the figure is from the project survey's full-text read, while the abstract reports only GPU-matched comparisons ("19 points on the same kind of GPU")". r2's premise that the full text is unread is wrong (§2). |
| **X8** | fixed | **threats 7.0 table:** C6 and C7 rows added; the C1 and C4 residuals updated; S5 renamed. The "new" lists at both sites read "I1–I6, C1, C3, C6, C7, S2, S4 and S5". |
| **X9** | fixed | **appendix D.3 and threats I5:** "the two FordA Arm P recipes, B1 and B2. Both contain attention, through their transformer predictors". |
| **X10** | fixed | "§7 (threat I5) carries the residual risk; threat I6 covers how the fix was classified." |
| **X11** | fixed | accDescr: "three times so far: one out-of-memory kill and two shutdowns. Each time the run resumed." |
| **X12** | fixed | **methods status:** "in progress (phases P2–P6, then the final evaluation sweep P7)". Placeholder index: "open until the grid finishes (P6) and the final evaluation sweep (P7) has run". |
| **F4** | fixed | **threats S2:** the prereg's correction, "the unresolvable band is wider than 1 pt… at a per-run SD of 1.5 pts, only about half of the cells with a true 3-pt benefit resolve (prereg §5, H2, the correction to RQ:446)". |
| **CL1** | fixed | The notation table at the start of methods §3 covers μ_kℓ, r_k / t_ℓ, n_data / n_pred, \|U\|, f, θ\*_dom, T_b and C1–C6. |
| **CL2** | partly | **Applied:** new **Appendix A.8, "Project-internal references"**, mapping every pointer kind to its file and freeze tag. Methods' Sources paragraph points to A.8. A note also separates threat IDs C1–C7 and E1–E4 from controls C1–C6, exploratory analyses E1–E4, backbones B1–B3 and outline branches. **Not applied:** the parenthetical pointers stay in the body. Removing them is M7 work (with CL4), and they are provenance the integrity rules want visible. |
| **CL3** | fixed | "the user" becomes "the investigator" throughout methods. **§4.2.11:** a new "Who decided" paragraph defines investigator, controller (the AI agent that operated the study) and executors, pointing to Appendix A.6. Appendix A already had "Who is who". Verbatim ledger quotes containing "the user" are kept as quotes (appendix A l.375 and l.593). |
| CL4 | deferred / not applied | Moving §4.2.9–§4.2.11 now would break cross-references that V1's files and V3's new file cite (intro and rw cite §4.2.11 and §4.2.1), while both are being drafted. Do it in one M7 pass. |
| **CL5** | fixed | "C5 and C6 are the controls that vary with the backbone; C5 is the CPU one". |
| **CL6** | fixed | **methods §4.2.11:** the tag names `245cfd7`, was pushed together with `main` and a new branch at `8578bfd`, and GitHub recorded the push at 2026-11-20T19:50:30Z (Entry 14; Appendix A.1.4). |

### Brief items outside r2's lists

- **LaTeX build fix.** Methods Table 3 V5 now reads `$p_{\mathrm{tgt}} = 1 - \text{context ratio}$ (0.15 at the anchor)`. It previously had a space before the closing `$`.
  - All five files go through `pandoc -f markdown -t latex` with 0 warnings and 0 escaped `\$`.
  - The only remaining line-start `[...]:` matches are two footnote definitions in rw, which are valid pandoc.
  - No line starts `[if`.
- **ADJ-1b**, stated as the plan (provisional). In methods §4.2.11, the sha256 rows in `results/derived.csv` (run, fields, writer, time, inputs hash; checked by PF07b) are the "ledger record" (prereg §10.7; RD-C4). Entries 15–16 cite the commits holding the derived layer. From Entry 17 on, every phase-gate entry mirrors sha256(`results/derived.csv`) and its row count.
- **Controller ruling C4**, in methods §4.1.1. "Anchor OK" means both anchor early-rank-slope CIs lie above 0 (prereg §5, H4). It "reduces, but does not rule out" an implementation fault. The anchor does not validate the μ estimator.
- **Branch numbers removed from threats.** V1 may relabel the branches when splitting B2, so threats S2, S3, the preface and "Why it's written" now name verdicts ("underpowered", "mixed or scoped-validity") instead of B6/B7.
- **Label collision found and fixed.** Threats uses E1–E4 for external-validity threats, and `exploratory-plan.md` uses E1–E4 for analyses. Threats now always writes "exploratory analysis E*n*", and §7.0 says so.
- **Appendix A §A.1.1:** "The study's claim is that μ… predicts" becomes "hypothesis".

---

## 2. Where r2 is wrong, with evidence

1. **X7 and §5, "until the full text is read".** The project survey did read the full texts:
   - `research/literature/08-critiques-competitors.md:100` and `:271` give 2609.32481 "notes up to 4-point differences between GPU types for identical configs" (ar5iv full text fetched);
   - `:109-110` gives 2610.19375 "one 15M-parameter architecture";
   - `04-theory-training-dynamics.md:190` gives 2610.02344 "all experiments on a single NVIDIA A100 40 GB".

   I kept these figures but hedged each one, with the provenance named in the text and a TBD to pin the section. I did not drop them. The sections are still unpinned.
2. **W4, "≤ 0.14 %".** The tabular interaction share is 1.411e-3 = 0.1411 % (script [3] and [11]), so "≤ 0.14 %" is false at the third decimal. The paper uses 0.141 % and "within 0.2 %".
3. **§5 / O6, the implied removal of "15M".** See item 1: the figure comes from the survey's full-text read, and the rw sentence now says so.

---

## 3. Re-derived P0 numbers

**Script:** `/tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/fleet/V2-p0-rederive.py` (sha256 `dbbe0522…28df`). It is read-only and reads `prereg/predictions-v1.csv` only; it reads no results file.

- It checks the file's sha256 = `527a2e59…9337`, and the check passes.
- It computes each Spearman twice, as Pearson on average ranks and with `scipy.stats.spearmanr`, and asserts the two agree to 1e-12.

**Command:**

```
cd /tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/fleet && \
  CUDA_VISIBLE_DEVICES= nice -n 19 /home/mamut/all/programming/JEPA-RESEARCH/.venv/bin/python -I -B V2-p0-rederive.py > V2-p0-rederive.out 2>&1
```

- An earlier run of sections [1]–[10] used `nice -n 10`.
- The final run covers [1]–[12], exits 0 and writes `V2-p0-rederive.out` (78 lines, sha256 `a1b8fa45…a65c`).

| Number in the drafts | Value re-derived | Section |
|---|---|---|
| Spearman(\|U\|, f) within domain | ts 0.220, audio −0.429, tab 0.767 | [1] |
| Spearman(\|U\|, n_modes) | 1.000 / 0.956 / 0.996 | [1] |
| Spearman(\|U\|, C4·C5) | 1.000 / 0.956 / 1.000 | [1] |
| Spearman(\|U\|, C4) | 0.949 / undefined (C4 constant in audio) / 0.791 | [1] |
| Spearman(\|U\|, C5) | 0.316 / 0.956 / 0.580 | [1] |
| f = \|U\|/n_modes | max error 5.0e-13 | [2] |
| n_modes = C4·C5 in ts and audio | exact (0) | [2] |
| log \|U\| shares (dataset / backbone / interaction) | ts 0.9257 / 0.0742 / 8.03e-5; audio 8.34e-7 / 0.999999 / 5.68e-8; tab 0.6496 / 0.3490 / 1.411e-3 | [3], [11] |
| backbone order by \|U\| | B1 < B2 < B3 in all 8 primary datasets | [4] |
| audio stable pairs (n_modes − \|U\|) | AudioMNIST 102.08 / 66.59 / 544.03; SC35 5 / 0 / 346.09; n_modes 98,304 / 131,072 / 262,144 | [5], [6] |
| audio top-\|U\| cell, and its H2 prediction | B3 in both datasets; `h2_predicted_positive` false for both | [7] |
| W8 worked example | lowest-\|U\| audio cell `audiomnist__b1`; TPR 3/5, TNR 1/1, BA 0.800 | [8] |
| saturated cells (f ≥ 0.99) | 10: audiomnist b1–b3, elecdev b1–b3, forda b2, sc35 b1–b3 | [9] |
| primary f range; tabular maximum | 0.706549 to 1.0; tab max 0.989743 | [9] |
| θ\* = per-domain median of f | 0.984649658203 / 0.999226768812 / 0.874209933811, matching the filed values | [9] |
| T_b | 8.87984 / 27.0868 / 13.4162 (B1 / B2 / B3) | [9] |
| min \|U\|; frac_unstable_eq range | 1470.1875; 0.3768–0.7626 | [9] |
| subsample sizes | 20,000 for adult (35,167), helena (46,941), jannis (60,287) and sc35 (84,843); all rows for audiomnist (20,000), elecdev (8,033), forda (3,241) and pendigits (6,745) | [10] |
| decoupling residual | jannis 0.0314, helena 0.0427; other primaries 0.161–0.360; anchor (cifar100) 0.4749 | [12] |
| ts valid data modes (C4) | pendigits 16, elecdev 96, forda 496 | [12] |

**Not from the CSV:**

- The 110.3 s pricing rate: `CUDA_VISIBLE_DEVICES= nice -n 19 …/.venv/bin/python -I -B -c "print(99.95876998184224/0.90592040268)"` gives 110.339. The inputs are amendment 1 l.13–14 (D, and the longest measured epoch).
- **Disclosure:** an earlier one-off arithmetic check of this ratio used the system `python3`, which breaks fleet rule 4. It read no file and changed nothing. It was re-run with the venv as above.

---

## 4. arXiv verification

Every ID I touched was already in the drafts and in `references.bib`; no new ID was added.

**Fetch:** one Atom API request at 2026-11-30T10:32:37Z, with a generic UA:

```
curl -sS -A "Mozilla/5.0 (compatible; research-client)" "https://export.arxiv.org/api/query?id_list=2311.15830,2507.02915,2609.25541,2609.16551,2606.11387,2611.05577,2608.10145,2610.32562,2610.19375,2609.32481,2608.23182,2610.02344&max_results=20"
```

It was saved to `…/scratchpad/fleet/V2-arxiv/atom.xml` (sha256 `933868de…2856`).

**Fetched titles:**

| ID | Title |
|---|---|
| 2311.15830v3 | A-JEPA: Joint-Embedding Predictive Architecture Can Listen |
| 2507.02915v2 | Audio-JEPA: Joint-Embedding Predictive Architecture for Audio Representation Learning |
| 2609.25541v1 | A JEPA Recipe for Tabular Foundation Models |
| 2609.16551v1 | Which Pretext Task Transfers? Self-Supervised Pretraining Objectives for Lung Ultrasound |
| 2606.11387v1 | Small Experiments, Cheaper Decisions: A Case Study in Staged Promotion for Micro-Pretraining |
| 2611.05577v1 | Readable Is Not Steerable: Pre-Registered Tests of Physical Structure in Learned Fluid Representations |
| 2608.10145v1 | The Evaluation Protocol Determines the Result: An Independent Reproduction of LeWorldModel on TwoRoom |
| 2610.32562v1 | Shared Is Not Enough: Predictor Width and Factor Readability Under Masked Latent Prediction |
| 2610.19375v1 | One-Step Prediction Fidelity Is a Poor Proxy for Planning Performance in JEPA World Models |
| 2609.32481v1 | JEPA Learns What the Mask Leaves Unrecoverable |
| 2608.23182v1 | A Comparative Study of Label-free Representation Quality Metrics in Deep Learning |
| 2610.02344v1 | Drive vs. Decay: On the Training Dynamics of Joint-Embedding Predictive Architectures |

Each rewritten sentence in rw (O6–O10) was checked against the abstract text in that file. The two exceptions are named in the text: the 15M figure and the 4-point figure, which come from the survey's full-text read.

---

## 5. Requests to other owners

**V1** (outline, intro, abstract, discussion, results template, branch map):

- Apply the X7 hedge at `outline:347-348`.
- Apply the X1 replacement at `intro:109-111`; rw now uses the same wording.
- Carry the W2 naming into the abstract and intro: \|U\| (`unstable_count`) for H1, f (`frac_unstable`) for H2, and never "μ predicted rank and sign".
- Note that the threat IDs C1–C7 and E1–E4 are distinct from H5's controls C1–C6 and the exploratory analyses E1–E4. Threats writes "control C*n*" and "exploratory analysis E*n*". Please do the same.
- Branch labels: threats no longer cites B6/B7 by number. If you renumber when splitting B2, no threats text breaks.
- Outline B1: tie any backbone-mechanism claim to H3b's T_b ordering (W7). The two backbone orderings disagree (threats C4).
- W9: add I2 and I3 to the outline §7 list.
- O4: apply the intro half.

**V3** (`methods-protocol.md`): no request outstanding.

- Methods cites "§4.6 states" for the W8 point threshold, and your l.702–712 states it, with class counts and CIs.
- Threats I2 cites "Methods §4.5" for L2, which you define in §4.5.5.
- Methods' Scope line points to your file.

**V4** (`exploratory-plan.md`): the mapping is confirmed from your file's §1 table. E1 = W1, the dimension product, with its "supported only if \|U\| beats" reading. E2 = W3, e\* and Δ_fix. E3 = W6, the data-side re-draw. E4 = W2, agreement. My text matches it.

- **One wording check:** I describe E3 as "a second mask stream and a second row subsample (which differs only for the four datasets with more than 20,000 training rows)", which follows your §5. I did not quote any E3 result.

**Controller:**

- ADJ-1b and the C4 ruling are written as the plan. The user should confirm both at the P4 gate.
- CL4, the restructuring of methods, should be scheduled as one M7 pass.
- CL2's body pointers were kept; Appendix A.8 maps them.

---

## 6. Concerns

1. **Two ledger figures quoted in my files may not reproduce.** I flag them only; I did not edit them.
   - Entry 8's thermal sentence (1,821 of 2,177 samples, 82 °C): the engineering audit finds 2,417 of 2,556 and 84 °C in the aggregate log.
   - Entry 15's P2 throughput median: the audit gives 1.233, not 1.231.

   Both are quoted in appendix D.6 and threat I1. They need a ledger correction entry, or a requote, by the controller.
2. **P4 status.** The fleet rules say P4 is running, but the wave-3 context says it is halted by a throughput block. My files now use neutral wording ("during phase P4", "P4 has started"), which holds either way.
3. **E3 has already run** (`exploratory-plan.md` §5, P0 inputs only), but I quote none of its results. If the controller wants its outcome in threat C1, that is a separate decision: it is P0-derived, so it is allowed.
4. **The `$` in prose was a real pandoc hazard.** "$25" became "25 US dollars" in rw. Other owners quoting 2608.10145 should do the same.
5. **One system-python call** (arithmetic only), disclosed in §3.
