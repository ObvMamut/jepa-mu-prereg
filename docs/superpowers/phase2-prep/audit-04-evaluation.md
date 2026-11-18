# Audit: `04-evaluation.md` §1–§5 and §7, before the `prereg-v1` freeze

**Date:** 2026-11-18 · **Scope:** the measurement protocol that `prereg/preregistration.md`
§10 copies: the fixed layer (§1), the linear probe (§2), kNN, the attentive probe, Arm R
and the retrieval audit (§3), the benefit metric (§4), the mediator instruments (§5), and
the statistical plan (§7). §6 (controls C1–C3) is out of scope and was skimmed only for
cross-references. **Read:** 04 in full for §1–§5 and §7; prereg §5 and §10 (and the §6.1
H2 text they point to); research-question §4; experiment-design; 02 §0–§7; 05 §1–§8;
03 §1–§1b, §3–§6; `research/constraints.md`; 06 §2, §6.2, §8.3.

**Method.**
- I read the documents and recorded every decision that a fresh implementer would still
  have to guess.
- For the statistical rules I ran small **synthetic CPU simulations** in the project env
  (`uv run --frozen python -I`). No project data, no GPU and no `jepa_mu.mu.predict` were
  involved. Their models, settings and outputs are in Appendix A, so every number below
  can be re-derived.
- I also took one CPU-only timing of a synthetic linear-probe fit (torch on CPU, with
  `CUDA_VISIBLE_DEVICES=""`).

**Limitations, stated plainly.**
- 04 §7.3, the prereg, RQ and ED were edited while this audit ran. I re-read 04 §7.3, the
  prereg's H2 text and the RQ H2 glosses at the end. All file:line citations are to the
  files **as they stood on 2026-11-18 at the end of this audit**, and they will drift.
- The simulations use simple generative models (normal seed noise; independent cells
  within the stated cluster structure). They show how the rules behave. They are not
  forecasts of this study's outcomes.
- I ran one `git status` by mistake while collecting line numbers. It is read-only, but
  the brief said "no git operations", so I record it. I made no other git call and edited
  no file except this report.

---

## 0. Verdict first

- **The guess list has 38 items, and 37 of them must be closed before the freeze.** The
  remaining one (the output-file layout) can wait until the build starts. See §2.
- **Five problems touch a binding threshold.** All five are in the confirmatory family or
  feed it.
  1. **The sign-resolvability CI does not have 95% coverage.** At n_P = 3 and n_S = 5, the
     two-stage percentile bootstrap of 04 §4 (04:223–234) covers the true Δ only **84–89%**
     of the time. Cells with true Δ = 0 are therefore declared "sign-resolvable" **11–16%**
     of the time, against the nominal 5%. A Welch t interval holds 3.9–5.0%. H2 scores only
     resolvable cells, so this rule decides which cells H2 sees.
  2. **H2 can still pass vacuously, and its two clauses can both fire.**
     - The new "≥ 2 scored domains" minimum (04:836–843; RQ:326–330) closes the vacuous
       pass **only if "scored" means a domain with ≥ 6 resolvable cells**. Under the
       literal reading (any domain that gets a balanced accuracy), the null false-pass
       rate is **5–25%**, and up to **16%** of all outcomes are passes with **no**
       domain meeting the "≥ 6 resolvable" pass clause.
     - Separately, 6–10 of the passing configurations at each count of 6–9 resolvable
       cells also have a 95% CI that includes 0.5. Such a domain both passes and counts
       toward falsification, and no precedence rule says which verdict wins.
  3. **The two falsification clauses miss below-chance results.** H2's "CI includes 0.5"
     and H1's "pooled CI includes 0" do not fire when μ predicts significantly in the
     *wrong* direction: a CI entirely below 0.5 or below 0 does not "include" the null
     value. A perfect anti-predictor in H2 has CI {0} and counts toward neither pass nor
     falsification.
  4. **H4's "L2 fails" has no definition** in RQ §4 (RQ:379–383) or in 04 (04:917–923,
     04:943). Yet the "mechanism-level null" outcome depends on it.
  5. **H5's comparison has no pinned sign.** Δρ = ρ_pooled(μ) − ρ_pooled(control) is
     signed (04:924–926). A control that predicts benefit strongly *negatively* is
     therefore "beaten" by any positive μ. RQ:394–396 does not say whether "exceeds" means
     the signed value or the absolute one.
- **What is sound.**
  - H1 as operationalized behaves well in simulation. Its null pass rate is 1.5–1.8%. It
    passes 44% of the time at a true within-domain ρ ≈ 0.59 and 93% at ρ ≈ 0.81. That
    holds although the audio domain's 2-cluster bootstrap resamples one dataset twice in
    50% of replicates.
  - H5's "beat every control" is an intersection-union test, so it needs no multiplicity
    correction.
  - The C3 control (out of scope here) is the best-specified instrument in the doc set.
- **Feasibility is mostly fine, but row 13 (eval, 5 GPU-h) is uncosted and enters G3
  unmeasured.**
  - The docs say "~250 fits" four times. The protocol implies about **2,600** linear-probe
    fits: 3 learning rates × 3 probe seeds × about 288 grid checkpoints.
  - I estimate the attentive probe alone at **about 3 GPU-h** (05:716 says "~1 h"). This
    is a FLOP estimate, not a measurement.
  - At planning rates G3 test (i) passes with only 3.1 h of slack (05:538, 176.9 h against
    180 h), so a 3 h eval overrun would flip the grid choice from L0-A to L0-B.
  - Measured on the CPU, linear probes cost about 19 s per SpeechCommands-size fit, so
    they can run CPU-side at 0 GPU-h.

---

## 1. What "a guess" means here

An item is on the list when two careful implementers, each reading only 04 and its cited
siblings, could reasonably write **different code**, and the difference could change a
number that H1–H5 are scored on, or a reported endpoint that the prereg freezes. A thing
that is pinned but questionable (for example the CI method) appears both as a guess
(the details that are open) and in §3 (whether the pin is valid).

---

## 2. The guess list (38 items, ordered by consequence)

**Tier A** items can flip a confirmatory (H1/H2) verdict or move every Arm P or Arm S
number. **Tier B** items change a secondary verdict (H3–H5, the global gate) or one of its
inputs. **Tier C** items are frozen secondary endpoints, audits and bookkeeping. Every item
is pre-freeze unless its row says otherwise. "Fix" points to §6.

### Tier A — confirmatory verdicts, or every endpoint

| # | What the implementer must guess | Where it is (or should be) | Why it matters | Fix |
|---|---|---|---|---|
| A1 | The sign-resolvability CI: percentile vs a calibrated interval; `np.percentile` interpolation; "excludes 0" strict or not | 04:223–234; ED:533 | The as-specified interval false-resolves 11–16% of null cells (§3.1). It decides H2's input set and the "< 12 resolvable" count | F-A1 |
| A2 | What a **"scored domain"** is in the new "H2 needs ≥ 2 scored domains" rule: any domain with a defined BA, or one with ≥ 6 resolvable cells | 04:836–843; RQ:326–330 | Literal reading: null false-pass 5–25%, vacuous pass up to 16%. Qualifying reading: ≤ 2% (§3.3) | F-A2 |
| A3 | **Verdict precedence for H2**: underpowered, falsified, pass, or none of these | 04:938–941; RQ:271–278 | Pass and "CI includes 0.5" co-occur in 6–10 configurations per n_res (Appendix A.2). Without an order, the scorecard can print both | F-A3 |
| A4 | "In ≥ 2 domains **with enough resolvable cells**": is "enough" ≥ 6? | 04:941; RQ:276 | It decides which CIs count toward falsification | F-A4 |
| A5 | Does a CI **entirely below** chance count as "includes 0.5" (H2) or "includes 0" (H1)? | RQ:208, 276; 04:940–941 | A significantly wrong-signed μ currently escapes falsification | F-A5 |
| A6 | The name and handling of the third verdict: neither pass nor falsified (H1, H2, H3a, H4-L1) | 04 §7.6 | Simulated H1 lands in "neither" 0.8–10% of the time (Appendix A.3); the scorecard code needs a state for it | F-A6 |
| A7 | **Which Arm P encoder is probed**: online or EMA target | 04:72 "the encoder"; 02:156–158 "what gets probed and what the EMA teacher state is read from"; 02:505 (both are stored) | It changes every Arm P accuracy, hence every Δ and d. Mediators use the online encoder (04:246) | F-A7 |
| A8 | **Probe LR selection mechanics**: one LR per run chosen on what statistic (mean val over the 3 probe seeds?); val read at epoch 100 or best epoch; tie-break; whether each Arm R init and each H_fix checkpoint gets its own selection; same init and order across the three LRs for a given probe seed | 04:116 | A different aggregator or tie-break changes the selected LR on small val sets (FordA val = 360) and so the endpoint | F-A8 |
| A9 | **Feature-extraction precision**: fp32 compute, or bf16 autocast with an fp32 cache | 04:93 and prereg:818 say float32; 02:445–446 says autocast bf16 "for all training and feature extraction" | Byte-identical features are the premise of 04:91–95. bf16 rounding enters every endpoint | F-A9 |
| A10 | Probe mini-batch mechanics: `drop_last`; per-epoch shuffle; cosine stepped per step or per epoch; warmup; BN running-stat momentum and eval mode at val and test; head init | 04:112–118 | With `drop_last=True` the 900-row pool alternates (StarLightCurves, Wafer, TwoPatterns; 03:393–395) give **zero** steps at batch 1024. Step-count conventions change the optimization budget | F-A10 |
| A11 | The **device and thread count** for probes and kNN (CPU or GPU) | absent | Floating-point results differ by device, so the protocol is not reproducible to the byte without it. It also decides whether probe time is GPU-h at all | F-A11 |
| A12 | Shared **bootstrap mechanics**: RNG seeds and streams; percentile method; whether a dataset drawn twice in a nested replicate gets independent seed resamples; what d is when a resample has s_pooled = 0 | 04:223–229, 711–731, 740–743 | Borderline CIs move with the seed and the interpolation. s_pooled = 0 replicates occur (division warnings in Appendix A.3) | F-A12 |
| A13 | An **undefined Spearman** (one input constant within a domain, or within a replicate) | absent | A dataset-level control (C1–C4) is constant whenever a domain's replicate draws one dataset repeatedly: **50% of audio replicates**, 11–12% of TS and TAB, 50% of TAB after a drop (Appendix A.3). H5 cannot be computed without a rule | F-A13 |
| A14 | **A failed or diverged run**: a non-finite loss, no finite val loss, non-finite features, or a cell that cannot be trained at all | absent from 04; 05:133–136 covers only re-execution | "No seed is ever dropped" (04:203–205) has no operational meaning without it | F-A14 |
| A15 | The Spearman formula with ties (Pearson on average ranks, not the 1 − 6Σd²/… shortcut), and which μ serialization enters it (cell JSON float64 or CSV `%.12g`) | 04:714 (§7.1 bullet "average ranks") | The shortcut is wrong with ties, and dataset-level controls tie by construction | F-A15 |
| A16 | Does G3's 2-point LR cut also apply to the **probe** grid? | 04:61–62 cuts "the LR sweep"; the probe grid (04:116) has the same three values | The two grids share values, and one sentence prevents a silent change to the endpoint | F-A16 |

### Tier B — secondary verdicts and their inputs

| # | What the implementer must guess | Where | Why it matters | Fix |
|---|---|---|---|---|
| B1 | H5 sign: is Δρ computed with the control's signed ρ or its absolute value? | 04:924–926; RQ:394–396 | A strongly negative control is "beaten" by any positive μ (§3.6) | F-B1 |
| B2 | What H5's "ties" means, and per-control precedence | RQ:398; 04:944 | It decides whether H5 has an inconclusive state | F-B2 |
| B3 | H5's one-sided 90% CI (which percentile), and whether C6 (from P seeds) is resampled jointly with d | 04:924–926 | C6 and d share seeds. Unpaired resampling breaks the pairing the test relies on | F-B3 |
| B4 | The **H3 estimator**: the expected-mean-square algebra; what "each debiased by the average v̂" means for the main effects; the share denominator; where v̂_bc comes from; point estimate or CI against 60% | 04:900–909; ED:545 | Read literally, the main-effect components absorb σ²_γ/c and bias H3 toward a pass (§3.4) | F-B4 |
| B5 | H3b: the α̂_b estimator; the *direction* of agreement (larger T_b means larger α̂_b?); ties; "while H1 holds" = H1's pass verdict | 04:910–913; prereg §7 T_b (B2 > B3 > B1) | Without the direction, a reversed ordering can count as a "match" | F-B5 |
| B6 | **When L2 "fails"** | RQ:379–383; 04:943 | The "mechanism-level null" branch (RQ §5; 05:837) cannot be evaluated | F-B6 |
| B7 | L1's CI: level, sidedness, bootstrap; precedence when ρ ≥ 0.7 but the CI includes 0 | 04:917–918; RQ:379–380 | With 2–3 clusters, a high ρ with a CI that includes 0 is possible, and L1 would both pass and fail | F-B7 |
| B8 | "μ **consistently** beating the realized trajectory by > 0.1"; mediation-inequality vacuity; sign consistency | 04:919–922; RQ:383–384 | The inequality holds automatically when \|ρ(μ, d)\| ≤ 0.1 (§3.5) | F-B8 |
| B9 | The **anchor's role in L1** ("anchor OK", 05:838) with 2 cells | 05:618–621, 838; 04 is silent | A within-anchor Spearman over 2 cells is ±1 by construction | F-B9 |
| B10 | **RankMe's definition**: entropy or exp(entropy); ε; normalized by d_fam or not (B1 192, B2 128, B3 256) | 04:255 says "entropy of the normalized singular-value spectrum" | The slope ranks across backbones within a domain change with the convention, and so do L1, L2 and C6 | F-B10 |
| B11 | The slope x-axis (epoch fraction or step); ¼-epoch step rounding; the "every 5 epochs thereafter" grid; when the plateau snapshot is taken | 04:246–249, 259–260; 02:420–422 | A step-based x-axis makes slopes incomparable across datasets with different steps per epoch | F-B11 |
| B12 | Realized unstable count: per-cell aggregate (mean over 3 seeds?); index matching; strict inequality | 04:258 | It is the pre-listed secondary H4 summary | F-B12 |
| B13 | Disattenuation: which halves pair (1P+2S \| 2P+3S, or 1P+3S \| 2P+2S); R̂ ≤ 0; \|ρ_disatt\| > 1; which ρ_obs | 04:947–952 | R̂ ≤ 0 in 7% of low-spread grids (Appendix A.4) | F-B13 |
| B14 | The **fixed-horizon sensitivity comparator**: only Arm P seed 0 has an H_fix checkpoint (02:165–171), so what is Δ_hfix, and is there a d? | 04:91–93, 130–134; prereg:831 | d is undefined with n_P = 1, and the S comparator is unnamed | F-B14 |
| B15 | The Hedges J formula (exact gamma form or the 1 − 3/(4m − 1) approximation) | 04:219–221 | A reported sensitivity column; small but frozen | F-B15 |

### Tier C — frozen secondary endpoints, audits, bookkeeping

| # | What the implementer must guess | Where | Why it matters | Fix |
|---|---|---|---|---|
| C1 | **kNN**: the vote formula (exp(s/τ) weights?); tie-breaks; gallery with or without val; which arms and checkpoints; and what "used for ranks only" computes (which k, which statistic) | 04:142–146 | "A probe-free cross-check" names no statistic, so nothing is computed | F-C1 |
| C2 | **Retrieval audit**: primary or final checkpoint; which encoder; how a masked view is encoded per family; how the 1001/1002 masks are drawn per row; ties; the permutation RNG; the percentile method; MRR or "bits" | 04:164–185; 02:437; 05:771–775 | Two contradictions (§4 rows 1–2) and five open choices | F-C2 |
| C3 | **Attentive probe**: what "one cross-attention block" contains (LN, MLP, residual?); BN before the head; query init; whether the 3-LR grid applies; which arm(s); how the un-pooled cache is streamed | 04:150–156 | Context-only, but frozen. It also drives the eval cost (§5) | F-C3 |
| C4 | Arm R semantics: eval mode at init (B2's BatchNorm running stats, if any); does the anchor get Arm R? | 04:160–162; 02:309–313 | The floor number per cell | F-C4 |
| C5 | Which probe cost enters cap_S: 3 fits or 9; GPU-s if probes run on the CPU | 02:286–287; 05:664–665 | It shifts Arm S's compute cap, and so Δ | F-C5 |
| C6 | Deliverable files and schema: 04's `grid.csv` / `benefit.csv` / `predictors.csv` vs 05's `results.csv` / `cells.csv`; no LR column; the selected LR's val accuracies not stored | 04:970–981; 05:742, 755–795 | LR selection is not auditable as specified. **Can follow the freeze** (it is not prereg text), but must come before the build | F-C6 |
| C7 | The leverage diagnostic in a 2-dataset domain: dropping one dataset leaves 3 cells | 04:750–756 | Its values are then restricted to {−1, −½, ½, 1}, which should be said | F-C7 |

**Count: 16 + 15 + 7 = 38. Pre-freeze: 37. Only C6 can follow the freeze.**

---

## 3. Statistical validity, hypothesis by hypothesis

### 3.1 Sign-resolvability: the gate in front of H2

**What is specified.** A cell is sign-resolvable iff the 95% percentile CI of a two-stage
cluster bootstrap excludes 0 (04:223–234): resample 3 P seeds and 5 S seeds with
replacement, then each resampled run's 3 probe seeds.

**Why it under-covers.** The bootstrap treats the 3 observed P runs as the whole
population. The variance of a bootstrap mean is the plug-in variance divided by n, that is
(n − 1)/n times the unbiased estimate: 2/3 for P and 4/5 for S. The percentile interval
also uses normal-like quantiles, where the honest reference at ~4 degrees of freedom is a
t with much heavier tails (t₀.₉₇₅,₄ ≈ 2.78 against 1.96). Resampling the probe seeds a
second time adds a little variance back, but probe seeds vary far less than training
seeds, so it compensates little.

**Measured (Appendix A.1, 3,000 synthetic cells per row, B = 4,000).**

| Per-run SD σ_t (pts) | Probe-seed SD σ_p | As-specified: false-resolvable at Δ = 0 | Coverage | Welch t: false-resolvable | Coverage |
|---|---|---|---|---|---|
| 1.0 | 0.1 | **0.159** | 0.841 | 0.041 | 0.959 |
| 1.5 | 0.5 | **0.161** | 0.839 | 0.048 | 0.952 |
| 2.0 | 1.0 | **0.142** | 0.858 | 0.043 | 0.957 |

Rescaling the bootstrap deviations by √(n/(n − 1)) per arm fixes the variance but not the
quantile, and still gives 10–11% (Appendix A.1b).

**The power cost of a calibrated interval.** It is real, and the docs understate it.

| True Δ (σ_t = 1.5, σ_p = 0.3) | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| P(resolvable), as specified | 0.148 | 0.304 | 0.587 | 0.850 |
| P(resolvable), Welch t | 0.042 | 0.116 | 0.288 | 0.522 |

RQ §6.4 (RQ:446) and 04:232 say that "cells with true |benefit| ≲ 1 pt are
sign-unresolvable by design". With a calibrated interval, the unresolvable band at
σ_t = 1.5 extends to about 3 pts: only half the cells at Δ = 3 pts resolve. With the
as-specified interval, one cell in seven with Δ = 0 is declared resolvable, and its "sign"
is a coin flip that H2 then scores.

**Scope note.** Every CI in 04 is conditional on the fixed test set. No test example is
resampled, so test-sample noise is not in any interval. That is a defensible estimand
("benefit on this pinned test set"), but the prereg should say so in one sentence.

### 3.2 H1 — within-domain rank transport (confirmatory)

- **Does it test the RQ threshold as worded?** Yes.
  - ρ_dom ≥ 0.5 in ≥ 2 of 3 domains is scored on full-data point estimates (04:753–756).
  - ρ_pooled > 0 with a 95% CI excluding 0 is a one-sided 2.5% criterion, reached through
    a two-sided interval.
  - Pass requires both clauses. That is an intersection, so it needs no multiplicity
    correction.
- **The unit of resampling.**
  - Datasets within domain (3 / 2 / 3), then seeds within cell (04:740–743). That is the
    right unit, because a dataset's three backbone cells share data and μ's data side.
  - The cluster count is tiny. In the audio domain, **50%** of replicates are one dataset
    drawn twice, and 11–12% in TS and tabular (Appendix A.3). The bootstrap distribution
    is therefore lumpy.
  - Even so, the simulated operating characteristics are acceptable. Under the null:
    - P(CI lower > 0) is 2.3–4.2%, against a one-sided nominal 2.5%;
    - P(H1 pass) is 1.5–1.8%.
- **Power.** Not stated anywhere in 04. Simulated, with seed noise σ = 1.5 pts:

  | Expected true within-domain Spearman | 0.41 | 0.59 | 0.66 | 0.81 | 0.86–0.93 |
  |---|---|---|---|---|---|
  | P(H1 pass) | 0.24 (dataset effect) | 0.44 | 0.80 (dataset effect) | 0.93 | ≥ 0.995 |

  H1 is adequately powered for a true ρ ≳ 0.7 and weak below 0.6. That matches RQ §1's
  attenuation remark, and the prereg should state it.
- **Can it be satisfied vacuously?** No. The two gaps are elsewhere:
  - **wrong-sign escape** (A5): ρ = (−0.9, +0.1, +0.1) gives a pooled ρ of −0.28 with a CI
    possibly entirely below 0, and only one domain at ≤ 0. That is neither pass nor
    falsified under the literal text;
  - **no third verdict** (A6): "neither" occurred in 0.8–10% of simulated studies.
- **Undefined cases** (A13): a constant d or a constant μ within a domain. That is
  unlikely for H1, but the code needs a rule.

### 3.3 H2 — balanced sign prediction (confirmatory)

The as-edited rules are: edge rule; outcome-blind one-sided exclusion (04:817–822);
resolvable-only one-class cases scored as filed (04:845–849); at least 2 scored domains
(04:836–843); pass = BA ≥ 0.75 in each domain with ≥ 6 resolvable cells; falsified = CI
includes 0.5 in ≥ 2 such domains; underpowered = fewer than 12 resolvable cells.

- **Does it test the RQ threshold as worded?** Only after four readings are pinned
  (A2–A5). The current text admits outcomes that the RQ's intent rules out.

**1. A vacuous pass survives the new minimum unless "scored" means "qualifying".**
Appendix A.2c simulates three domains (9 / 6 / 9 cells). Each cell is resolvable with
probability q, and under the null its sign is independent of its median-split prediction.

| Scenario | "Scored" = BA defined (R1): P(pass) | Of which no domain has ≥ 6 resolvable | "Scored" = ≥ 6 resolvable (R2): P(pass) | R2: P(underpowered) |
|---|---|---|---|---|
| null, q = 0.6 everywhere | **0.253** | **0.163** | 0.007 | 0.64 |
| null, q = (0.8, 0.7, 0.3) for TS, AU, TAB | 0.151 | 0.038 | 0.004 | 0.76 |
| null, q = (0.9, 0.5, 0.2) | 0.097 | 0.003 | 0.000 | 0.75 |
| null, q = 0.8 everywhere | 0.047 | 0.007 | 0.018 | 0.15 |

Under R1, H2's type-I error as a confirmatory test is 5–25%. Under R2 it is ≤ 2%.

**2. Pass and falsification can co-occur.** The stratified bootstrap resamples positives
and negatives separately. A stratum with a perfect rate therefore has zero variance, while
a small imperfect stratum can resample to zero. Example: 3 resolvable positives all
predicted right (TPR = 1) and 3 resolvable negatives with 2 right (TNR = 2/3). Then:
- BA = 0.833, which passes the domain;
- TNR\* = 0 with probability (1/3)³ = 3.7% > 2.5%;
- so the 95% CI's lower end is exactly 0.5, the CI "includes 0.5", and the domain counts
  toward falsification.

Exhaustive enumeration (Appendix A.2, part A) finds 6 of 17 passing configurations at 6
resolvable cells, and 10 of 44 at 9, that do both.

**3. Falsification is nearly unreachable at realistic resolvability.** It needs ≥ 2
domains with ≥ 6 resolvable cells, and audio has only 6 cells in all, so all 6 must
resolve. With q = (0.8, 0.7, 0.3), one domain qualifies in 72% of simulated studies, and
the null is "falsified" only 5.7% of the time (0.8% at q = (0.9, 0.5, 0.2)). Under R2
these become "underpowered", which is honest. Under R1 they become passes or "neither".

**4. Power.**
- Under R2, at a cell-level sign agreement of 0.9 (μ's median split right 9 times in 10),
  P(pass) is 0.73 at q = 0.8 everywhere, 0.21 at q = 0.6, and 0.02–0.11 at the
  heterogeneous q.
- With the calibrated resolvability rule of §3.1, q falls further.
- **The honest prospective statement is that H2 will most likely be declared underpowered
  unless benefits are ≳ 3 pts in most cells of at least two domains.** It belongs in the
  prereg.

**5. The unit of resampling.** The cells within a domain are the unit, which is
appropriate for a sign-accuracy statistic. Two limits should be disclosed:
- the CI is conditional on which cells resolved, and on their signs;
- with strata of 2–4 cells the bootstrap distribution has only a handful of atoms, and is
  a single point when TPR = 1 and TNR = 1.

**6. The ruling taken as given.** The outcome-blind one-sided exclusion is now internally
consistent in 04 and RQ. The prereg still states the older outcome-dependent trigger (§4,
row 9).

The verdict order proposed in F-A3 makes the clauses mutually exclusive:

```mermaid
flowchart TD
    accTitle: Proposed H2 verdict order
    accDescr: The H2 rules are checked in a fixed order, so that exactly one verdict is reported. Underpowered is checked first, then falsified, then pass; everything else is not supported.
    s["resolvable cells, signs,<br/>filed predictions"] --> e["apply edge rule and<br/>outcome-blind one-sided exclusion"]
    e --> q["qualifying domain := not excluded<br/>AND ≥ 6 resolvable cells"]
    q --> u{"< 12 resolvable cells<br/>OR < 2 qualifying domains?"}
    u -- yes --> U["UNDERPOWERED"]
    u -- no --> f{"≥ 2 qualifying domains with<br/>CI lower bound ≤ 0.5?"}
    f -- yes --> F["FALSIFIED"]
    f -- no --> p{"every qualifying domain<br/>BA ≥ 0.75?"}
    p -- yes --> P["PASS"]
    p -- no --> N["NOT SUPPORTED<br/>(neither pass nor falsified)"]
```

### 3.4 H3 — variance decomposition (secondary)

- **The estimator as written is ambiguous and, read literally, biased toward a pass.**
  - Model: one estimate d̂_bc per cell (b = 3 backbones, c = 8 datasets), with known
    sampling variance v̂_bc. The random-effects expected mean squares are:
    - E[MS_B] = v̄ + σ²_γ + c·σ²_α;
    - E[MS_C] = v̄ + σ²_γ + b·σ²_β;
    - E[MS_BC] = v̄ + σ²_γ.
  - The unbiased main-effect components therefore subtract **MS_BC**, not v̄. 04:905's
    "each debiased by the average v̂" subtracts v̄ from MS_B and MS_C, which leaves
    σ²_γ/c and σ²_γ/b inside the "main" effects.
  - That inflates the main-effect share exactly where H3 asks whether interaction
    dominates. F-B4 gives the formulas.
- **The share denominator.** "Total between-cell variance minus mean v̂" (04:906) is a
  different quantity from the sum of the three components. Its expectation mixes the
  components with weights (b − 1)/(bc − 1) and so on, so the "shares" need not sum to 1.
  Pin the shares as ratios of the components to their sum.
- **v̂_bc's source.**
  - The bootstrap variance of d at n = 3 + 5 is heavy-tailed: replicates with a
    near-zero s_pooled give a huge |d|. The variance is then dominated by a few
    replicates.
  - Pin v̂_bc = Var\*(Δ\*)/s_pooled,bc², with the denominator held fixed, or use an
    analytic approximation. Do not use the raw bootstrap variance of d.
- **Few degrees of freedom.** σ²_α rests on 2 df (3 backbones). Its CI will be wide, and
  the prereg should say that H3a is a point-estimate test (F-B4).
- **Unit.** H3's bootstrap resamples seeds only (04:908–909), contrary to §7.1's "datasets
  are the clusters for between-cell inference" (04:727–729). That is acceptable if H3 is
  explicitly conditional on these 8 datasets. It must say so.
- **H3b under the null.**
  - P(an exact 3-rank match in ≥ 2 of 3 domains) = 0.074, an acceptable false-pass rate.
  - But P(a mismatch in ≥ 2 domains) = 0.926, so H3b's falsification clause ("mismatch in
    ≥ 2 domains while H1 holds") fires almost surely unless μ's backbone ordering is right.
    That is fine as written: it is H1-conditional and informative.
  - The direction of a "match" must be pinned (B5).
- **Vacuity.** If every component truncates to 0 (all variance is seed noise), the shares
  are 0/0. H3 needs a "not estimable" verdict.

### 3.5 H4 — the mediator chain (secondary, localizing)

- **L1's threshold.** ρ ≥ 0.7 in all 3 domains, scored on point estimates. Its power at
  n = 9 / 6 / 9 is low unless the realized link is very tight (Appendix A.5):

  | Latent r between μ count and realized slope | 0.7 | 0.8 | 0.9 | 0.95 |
  |---|---|---|---|---|
  | P(L1 "all 3 domains ≥ 0.7") | 0.11 | 0.28 | 0.64 | 0.87 |
  | P(ρ < 0.4) in the 6-cell audio domain (the L1 failure clause) | 0.22 | 0.12 | 0.04 | 0.01 |

  A true r = 0.8 link fails to "hold" 72% of the time, and fails *outright* in audio 12% of
  the time. That is not a bug, but it belongs in the prereg as the power statement H4
  lacks.
- **L1's CI is unspecified.** 04:918 says only "the §7.1 bootstrap CI". The level,
  sidedness and seed pairing are open (B7). Because a 2-cluster bootstrap is lumpy, ρ ≥ 0.7
  with a CI that includes 0 is possible, and L1 would then "hold" and "fail" at once. A
  precedence rule is needed.
- **L2 has no failure criterion** (B6). This is a gap in the binding RQ text itself, so it
  needs a user ruling.
- **The mediation inequality is vacuous in one case.** |ρ(slope, d)| ≥ |ρ(μ, d)| − 0.1
  holds automatically whenever |ρ(μ, d)| ≤ 0.1, that is, when μ does not predict. It also
  ignores sign: a strongly *negative* ρ(slope, d) alongside a positive ρ(μ, d) satisfies
  it, yet contradicts the chain. Report it as uninformative when |ρ(μ, d)| < 0.1, and
  report sign consistency (F-B8).
- **Multiplicity.** "All 3 domains" is an intersection, so no correction is needed. The
  per-domain L1 failure statements are localizing descriptions, not tests of a family
  hypothesis, so leaving them uncorrected is acceptable if they are labelled so.
- **Instrument definitions.** RankMe (B10), the slope axis (B11) and the realized count
  (B12) are open. Within a domain the three backbones have d_fam = 192, 128 and 256.
  Whether RankMe is normalized by d_fam changes which backbone has the steeper slope, and
  hence L1, L2 and C6.

### 3.6 H5 — incremental value over controls (secondary)

- **The sign of the comparison is open** (B1). Consider a control with ρ_pooled = −0.8,
  for example dataset size if more data favours scratch training. It ranks benefit as well
  as a control with +0.8, but Δρ = ρ_μ − (−0.8) "beats" it trivially. Crediting each
  control with its better orientation is conservative against μ, which is the direction
  H5's own rationale asks for.
- **A computation gap** (A13). C1–C4 are dataset-level (C4 is "one number per dataset",
  prereg §8). In a nested replicate that draws a single dataset repeatedly for a domain, a
  dataset-level control is **constant**, and its Spearman is undefined. That happens in
  half of all audio replicates. The paired Δρ distribution cannot be formed without a
  pinned rule.
- **Multiplicity.**
  - "H5 passes only if μ clears every control" is an intersection-union test. With each
    control at a one-sided 10% level, H5's overall false-pass rate is at most 10%, and no
    correction is needed.
  - The structural advantage μ gets over dataset-level controls, which tie within a
    dataset, remains (04 Flag 7). The paper should separate "beats dataset trivia" from
    "beats C4, C5 and C6".
- **"Ties"** (B2). "Any control ties or beats μ" should be read as "any control not
  beaten". Otherwise a Δρ of 0.05 with a CI above 0 is neither a pass nor a falsification.

### 3.7 The global gate and disattenuation (secondary, demoted)

The procedure is pinned except for the half pairing and the edge cases (B13). On 24
synthetic cells (Appendix A.4):
- R̂ is biased **low** by 0.04–0.07 against the full-grid rank reliability it estimates.
  The disattenuated ρ is therefore inflated by about 2–4%.
- At a low benefit spread (cell SD of Δ = 1 pt), R̂ ≤ 0 in 7% of grids, and √R̂ is then
  undefined.
- The two possible pairings differ by ≤ 0.01. Pin the balanced one, (1P + 3S) against
  (2P + 2S), and add the R̂ ≤ 0 and |ρ| > 1 rules.

### 3.8 Multiplicity across the confirmatory family

04 §7.7 is right that threshold rules plus a freeze are the main defence. But the
*family's* false-claim rate is set by its weakest member.
- Under the global null, P(at least one of H1 and H2 passes) ≈ 2% + P(H2 false pass).
- That is about 4% if "scored" is pinned as qualifying (R2), and up to about 27% under the
  literal reading (R1).
- Pinning F-A2 is therefore also the multiplicity fix.

04 §7.7 should also say how the abstract combines the two. ED §9's tree treats "H1 + H2
pass" as the positive branch and anything else as mixed, and that conjunction should be
the stated rule.

### 3.9 Power: what the documents state, and what they do not

- **Stated:**
  - SE(Δ) ≈ √(σ²_P/3 + σ²_S/5) ≈ 0.9–1.5 pts (04:226–229; ED:533–536). Correct.
  - The attenuation of a true ρ = 0.8 to an observed 0.66–0.72 (RQ §1). Consistent with my
    H1 simulation.
- **Not stated anywhere:**
  - the power of H1's pass rule;
  - H2's probability of being underpowered, and its power;
  - H4-L1's power at n = 9 / 6 / 9;
  - H5's power against C6.

  The first three are in §3.2–§3.5 above. I did not simulate H5 against C6, because its
  power depends on how closely the epoch-1 slope tracks benefit, and there is no basis for
  guessing that.

---

## 4. Contradictions (file:line on both sides)

| # | Topic | Side A | Side B | Resolution |
|---|---|---|---|---|
| 1 | Retrieval-audit **checkpoint** | 04:168–169 and prereg:847: the *primary* checkpoint | 04:261 "final checkpoints"; 05:627 "every final checkpoint"; 05:688 "the phase's final checkpoints"; ED:517 "every final checkpoint"; 02:437 "final primary checkpoint only". The final checkpoint ≠ the primary: training stops *patience* epochs after the best epoch (02:156–158) | F-C2 (primary) |
| 2 | Retrieval-audit **statistic** | 04:175–178: top-1, MRR, a 1,000-permutation null, flag below its 99.9th percentile | 02:437 "bits vs log2(2048) chance"; 05:771 endpoint `retrieval_bits`; 05:775 metric `bits_vs_chance` | F-C2 (MRR; define "bits" or delete it) |
| 3 | Retrieval-audit seeds | 04:174 "mask seeds 1001/1002" | 05:803–804 "retrieval audits: deterministic, no seed"; 02:437 "one fresh frozen mask draw" | F-C2 |
| 4 | Medprobe size | 02:418–419 "every dataset's train split exceeds 2,048" | 03:985–991 and prereg:871: four alternates have 900 or 1,075 train rows, and their medprobe is the whole train split | Amend 02 |
| 5 | Snapshot end point | 04:247–248 and prereg:873–874 "at the plateau checkpoint" | 02:420–421 "plus step 0 and the final step" | F-B11 |
| 6 | Extraction precision | 04:93 and prereg:818 "float32" | 02:445–446 autocast bf16 "for all training and feature extraction" (02:449–450 keeps only the *cache* fp32) | F-A9 |
| 7 | Number of probe fits | 04:119 "~250-fit eval phase"; ED:322 "~250 fits"; 05:95 "~250 probe fits"; 02:379 "3 × ~250 fits" | 04:116–118 imply 3 LRs × 3 probe seeds per checkpoint: ≈ 2,600 fits on ≈ 288 grid checkpoints (§5) | Recount in all four places |
| 8 | Attentive-probe cost | 05:716 "Drop attentive-probe deltas: −~1 h" | The 04:150–156 recipe (24 cells × 3 LRs × 3 seeds on un-pooled tokens) is ≈ 3 GPU-h by FLOP estimate (§5) | Measure at P1 (F-C3) |
| 9 | H2 one-sided **exclusion trigger** | 04:817–822 and RQ:331–338: outcome-blind (filed predictions over *all* post-G3 cells); the resolvable-only case is scored as filed (04:845–849; RQ:334–337) | prereg:493–499, 583–592 and 909–912 still say "a domain whose **resolvable cells** are all predicted the same class" is excluded, and prereg:591 still describes deciding it after outcomes | Update the prereg to 04 §7.3 items 2 and 5. Also add the ≥ 2-scored-domains minimum (04:836–843; RQ:326–330), which the prereg lacks |
| 10 | RQ's two G1 glosses on H2 | RQ:312–319: the trigger stated on "resolvable cells" | RQ:331–338: the trigger stated on filed predictions over post-G3 cells | The later gloss says that it "qualifies" the earlier one. The prereg should quote only the governing text |
| 11 | Deliverables | 04:972–973 `results/grid.csv` with "probe LR chosen, degeneracy flag" (plus `benefit.csv`, `predictors.csv`) | 05:742 `results/results.csv`; 05:755–795 schema has no LR column, and adds `balanced_acc` (05:775) | F-C6 |
| 12 | H3's resampling unit | 04:727–729 "datasets are the clusters for between-cell inference" | 04:908–909 H3 resamples training seeds only | F-B4 (state the conditional estimand) |
| 13 | H3's estimator | ED:545 "two-way random-effects decomposition" | 04:904–907 "each debiased by the average v̂", which is not the random-effects estimator for main effects | F-B4 |
| 14 | Fixed-horizon sensitivity | 04:91–93, 130–134 and prereg:831: the capped/fixed-horizon checkpoint is probed "with the identical protocol" as a sensitivity re-read | 02:165–171: only Arm P seed 0 gets an H_fix checkpoint, and there is no Arm S counterpart, so no Δ or d is defined | F-B14 |
| 15 | The anchor in L1 | 05:618–621 (anchor rows serve "the L1 analysis only") and 05:838 "(anchor OK)" | 04:917–918: L1 is per domain, with no anchor rule | F-B9 |
| 16 | kNN restatement | 04:142–143: similarity-weighted vote at τ = 0.07 | 02:386–387 (which says it restates 04 and "must not drift") and ED:253 give only k and cosine | F-C1 (02 follows 04) |
| 17 | The unresolvable band | RQ:446 and 04:232: cells with true \|benefit\| ≲ 1 pt are unresolvable "by design" | Appendix A.1: the as-specified rule resolves 21–41% of cells at Δ = 1 pt and 14–15% at Δ = 0; a calibrated rule needs ≈ 3 pts at σ_t = 1.5 | F-A1, with the claim corrected |

Stale but marked text, which the prereg copy must not reproduce:
- 04:52–55, superseded by 04:57–66;
- 04 §7.3's first-checkpoint θ\* paragraphs (04:765–788);
- 04 Flag 10's round-2 bullet (04:1048–1052, superseded at 04:1055–1056);
- 05 §4.2 item 4's two-stage θ\* text (05:234–241).

---

## 5. Feasibility: probes, kNN and audits against `constraints.md` and 05's budget

**Counts implied by 04.**
- Grid checkpoints: 72 Arm P + 120 Arm S + 72 Arm R + 24 H_fix (Arm P, seed 0) = **288**,
  plus about 8 on the anchor. That rises to 312 if Arm S also gets H_fix, which is
  unspecified (B14).
- Linear fits: 288 × 9 (3 LRs × 3 probe seeds) ≈ **2,600**.
- Attentive fits: 24 × 9 = **216**, on Arm P seed-0 primaries only (C3).
- Retrieval audits: 72 + 6.

| Work item | Basis | Estimate | Device | Status |
|---|---|---|---|---|
| Pooled feature extraction | ≈ 13.7 M sample-forwards (366,150 samples × 3 backbones × 12 checkpoints, plus the anchor), at an assumed ~4,000 samples/s forward-only (about 3× the measured 1,390 img/s training anchor, constraints.md:21–23) | ≈ 1 GPU-h | GPU | **unmeasured** |
| Linear probes | **Measured on the CPU** (synthetic features, 8 threads): 19.4 s for an SC-size fit (84,843 × 256, 35 classes, 8,300 steps); 2.7 s for a FordA-size fit (3,241 × 192, 400 steps) | ≈ 6–7 CPU-h in one stream (≈ 3 h with two streams), **0 GPU-h**; on the GPU probably 1–3 GPU-h | either | CPU measured; GPU **unmeasured** |
| kNN (top-200, 3 k values from one search) | SC: 11,005 × 84,843 × 256 ≈ 0.24 TFLOP per checkpoint | < 0.2 GPU-h, or < 1 CPU-h | either | estimate |
| Attentive probe | SC B3: K/V projections ≈ 4.3 TFLOP per epoch (forward + backward), plus 5.6 GB of host→device traffic per epoch (the un-pooled train cache does not fit in 3.3 GiB); × 100 epochs × 9 fits; other domains scaled by n·T | ≈ 3–3.5 GPU-h in fp32 (perhaps half that under bf16 autocast). 05:716 assumes ~1 h | GPU | **unmeasured** |
| Retrieval audits | 2 × 2,048 forwards, a 2,048² cosine and 1,000 CPU permutations per run | < 0.05 GPU-h | GPU forward, CPU null | estimate |
| Mediator snapshots | 37–81 snapshots per run (1 + 20 + ⌊(cap − 5)/5⌋ + 1), each 2,048 forwards plus a CPU float64 SVD | plausibly inside row 14's 3 h | GPU + CPU | **unmeasured** |

**Against the budget.**
- Row 13 is budgeted at 5.0 GPU-h, inside the matrix's fixed part (rows 12–14 = 38.0 h,
  05:552–555). My estimate is ≈ 4.5–8 GPU-h with probes on the GPU, or ≈ 4.3–4.8 GPU-h
  with linear probes and kNN on the CPU.
- G3's test (i) passes at planning rates with **3.1 h of slack** (05:538, 176.9 h against
  180 h). A row-13 overrun of that size flips the rule's choice from L0-A to L0-B, which
  halves SpeechCommands.
- P1 measures only training (05:358–363), so row 13 enters G3 at its planning value,
  unmeasured.
- Recommendation: add one eval pass to each P1 timing run (extraction, the 9 linear fits,
  kNN, and one attentive fit on its checkpoint), so that row 13 is projected from
  measurement at G3. This costs minutes per slot.

**VRAM** (against ≤ 3.3 GiB usable, constraints.md:12).
- Linear probe: under 0.1 GiB.
- Attentive probe at batch 1024 × 64 tokens × 256 dims: about 0.5–1 GiB of activations.
- Extraction without gradients: under 1 GiB.
- All fit, **provided** the un-pooled SC caches stream from host RAM:
  - 5.2 GB (B1) to 6.9 GB (B3) per checkpoint for train + val + test;
  - this exceeds VRAM but fits the 31 GB of RAM;
  - 04 should say so (C3).

**Disk** (against ≤ 60 GB in total, constraints.md:16). Pooled caches total about 10 GB if
all are retained; 06 §8.3's GC evicts them once their rows are verified. Un-pooled SC
caches are transient at about 7 GB each. Both are within budget, but neither is in 06 §8.3's
"O(100 MB) per finished run" estimate.

**Numbers that are missing, to be measured before G3:**
1. the probe fit time per domain on the pinned device;
2. the attentive-probe time per epoch, and whether the 3-LR grid applies;
3. extraction throughput per family;
4. the un-pooled cache size per family (B2's last-stage position count is not in 04);
5. the checkpoint count, once B14 settles whether Arm S gets H_fix;
6. the probe GPU-s that enter cap_S (C5);
7. the measured mediator-snapshot overhead.

---

## 6. Fixes: exact recommended pins

**Who decides.** "User" means the pin changes or reads binding text (RQ §4, or an ED rule
that RQ defers to), so it needs a user ruling before the freeze. "Executor" means it fills
a gap that no binding text addresses. Every fix is pre-freeze except F-C6.

### Tier A

- **F-A1 (user): calibrate sign-resolvability.**
  - **Recommended:** a cell is sign-resolvable iff the two-sided 95% **Welch t** interval
    on the per-run accuracies (acc(r) = mean of the 3 probe seeds; 3 P runs against 5 S
    runs; Welch–Satterthwaite df; t₀.₉₇₅,df) excludes 0 strictly (lower > 0 or upper < 0).
  - Keep the two-stage bootstrap CIs for *reporting* Δ and d.
  - *Why:* the as-specified interval false-resolves 11–16% of null cells, and Welch holds
    3.9–5.0% (§3.1).
  - *Cost:* fewer resolvable cells, so H2 is more often underpowered. State that cost in
    the prereg, and correct RQ:446 and 04:232 to "≲ 3 pts at σ ≈ 1.5".
  - *Alternative:* keep the bootstrap and disclose "nominal 95%, measured coverage 84–89%
    at n = 3/5" in the prereg. That is honest but weaker. A bootstrap-t interval is
    another option that I did not test.
- **F-A2 (user): define "scored domain" as "qualifying".** A qualifying domain is one not
  excluded by the edge rule or the one-sided rule, **and** with ≥ 6 resolvable cells. The
  minimum reads "H2 needs ≥ 2 qualifying domains, else underpowered". *Why:* it is the
  only reading that closes the vacuous pass, taking the null false-pass rate from 5–25%
  to ≤ 2% (§3.3). It also matches the falsification clause, which can only count domains
  with "enough resolvable cells".
- **F-A3 (user): the H2 verdict order** (§3.3 diagram). Underpowered (fewer than 12
  resolvable, or fewer than 2 qualifying domains) → falsified (≥ 2 qualifying domains whose
  CI lower bound is ≤ 0.5) → pass (every qualifying domain has BA ≥ 0.75) → otherwise
  "not supported". *Why:* the clauses co-occur (Appendix A.2), and "never spun as support"
  argues that falsification should take precedence over a pass.
- **F-A4 (executor, flag it): "enough resolvable cells" means ≥ 6**, the pass clause's own
  number.
- **F-A5 (user): close the wrong-sign escape.** Read H2's "CI includes 0.5" as "the CI's
  lower bound is ≤ 0.5", and H1's "pooled estimate's CI includes 0" as "the pooled CI's
  lower bound is ≤ 0". *Why:* a significantly wrong-signed μ is the strongest evidence
  against the hypothesis, and the literal text exempts it.
- **F-A6 (executor): add a third verdict, "not supported (neither pass nor falsified)"**,
  for H1, H2, H3a and H4-L1. The scorecard prints exactly one verdict per hypothesis.
- **F-A7 (user): pin the probed encoder.**
  - **Recommended:** Arm P endpoints (linear, kNN, attentive, retrieval) read the
    **online** encoder of the primary checkpoint. *Why:* the mediator snapshots read it
    (04:246), so L2 then links a trajectory and an endpoint of the same network. Arms S and
    R have only one encoder anyway.
  - Optionally, report the EMA encoder's linear probe as a pre-listed sensitivity column.
  - The I-JEPA line is often described as probing the target encoder. I did not verify
    that against a source, so it is not cited here, and it is the reason this pin needs the
    user.
- **F-A8 (executor): probe LR selection.**
  - For each probed checkpoint (each Arm P and Arm S run, each Arm R init, each H_fix
    checkpoint), fit all 3 LRs × 3 probe seeds.
  - For a given probe seed, all 3 LRs use the same generator seed `1000·probe_seed + s`
    (06:456), so they share the head init and the data order.
  - Selection statistic: the mean over the 3 probe seeds of **epoch-100** val top-1. On an
    exact float64 tie, the **smaller** LR wins.
  - acc(r) = the mean over the 3 probe seeds of test top-1 at the selected LR.
  - Store all 9 val accuracies (F-C6).
- **F-A9 (executor; amend 02 §7.1): extract in fp32.** Run the encoder forward in fp32 with
  no autocast, in eval mode, at batch 512, and cache float32. Apply the same to the
  mediator snapshots and the retrieval audit. *Why:* extraction is cheap (≈ 1 GPU-h), it
  removes bf16 rounding from every endpoint, and it matches 04:93 and prereg:818.
- **F-A10 (executor): probe mechanics.** Reshuffle every epoch from the probe generator;
  `drop_last=False`; batch 1024; cosine stepped per optimizer step from the LR to 0 over
  100·⌈n/1024⌉ steps, with no warmup; AdamW β = (0.9, 0.999), eps 1e-8, wd 0; torch's
  default `Linear` init drawn from the probe generator; BN momentum 0.1 (torch default),
  in train mode during fitting and **eval mode** (running stats) for val and test.
- **F-A11 (executor): run linear probes and kNN on the CPU.** Use float32,
  `torch.set_num_threads(8)` and `use_deterministic_algorithms(True)`. *Why:* 0 GPU-h
  (measured 19 s per SC-size fit) and a byte-reproducible endpoint. The attentive probe
  stays on the GPU. If the GPU is chosen instead, pin it and its precision.
- **F-A12 (executor): bootstrap mechanics.**
  - B = 10,000.
  - One `numpy.random.default_rng(seed)` per statistic, with the seed pinned in the prereg
    (for example 20261118 plus a fixed per-statistic offset). Cells and domains are
    consumed in sorted `cell_id` order.
  - Quantiles by `np.percentile(..., method="linear")`. "Excludes" is strict.
  - In nested bootstraps, every drawn copy of a dataset gets **independent** seed
    resamples.
  - If s_pooled = 0 in a replicate, d = sign(Δ)·∞ for ranking (d = 0 if Δ = 0 too).
- **F-A13 (user, since it touches H5's verdict): undefined Spearman.**
  - If either input is constant within a domain (in the data or in a replicate), that
    domain is dropped from that replicate's pooled estimate and the remaining weights are
    renormalized. In H5 the drop is **paired** (μ's ρ_dom is dropped too).
  - Report the share of replicates affected.
  - *Why:* setting ρ = 0 instead would favour μ in H5, and dropping unpaired would break
    the pairing.
  - The full-data estimate is unaffected unless the data are constant. If they are, report
    that domain's ρ as undefined, and score H1's "≥ 2 of 3 domains" over the defined ones.
- **F-A14 (user): failed runs.**
  - Re-execute once with the same seed (05:133–136).
  - If the loss becomes non-finite, the primary checkpoint is the best *finite* val-loss
    checkpoint (val accuracy for Arm S). If no finite val metric ever exists, it is the
    step-0 checkpoint.
  - If cached features are non-finite, acc(r) is the majority-class test accuracy (the
    floor of a collapsed representation), and the run is flagged
    `status=flagged_degenerate`.
  - No run is dropped. A cell with an arm that cannot be trained at all is reported as
    missing, and its domain is scored on the remaining cells with n reported. Thresholds
    are unchanged.
- **F-A15 (executor):** Spearman = Pearson correlation of average ranks
  (`scipy.stats.rankdata(method="average")`). μ and the controls enter as the frozen
  `predictions-v1.csv` values (`%.12g`), the artifact the prereg hashes.
- **F-A16 (executor):** the probe grid {3e-4, 1e-3, 3e-3} is independent of the training
  sweep, and no G3 rule (§5.3, L2) cuts it.

### Tier B

- **F-B1 (user): orient H5's controls.** Δρ = ρ_pooled(μ) − |ρ_pooled(control)|, per
  replicate as well. This credits each control with its better orientation, which is
  conservative against μ.
- **F-B2 (executor, flag it): per-control verdicts.** A control is "beaten" iff Δρ ≥ 0.10
  and the one-sided 90% lower bound is > 0. H5 passes iff every control is beaten, and is
  falsified otherwise ("ties or beats" read as "not beaten").
- **F-B3 (executor):** the one-sided 90% lower bound is the 10th percentile (linear) of
  the paired Δρ\* distribution. C6's per-cell value is recomputed in each replicate from the
  **same** resampled P seeds as d.
- **F-B4 (executor; formulas replace 04:904–907).**
  - Mean squares, with y_bc = d̂_bc:
    - MS_B = c·Σ_b(ȳ_b· − ȳ··)²/(b − 1);
    - MS_C = b·Σ_c(ȳ·c − ȳ··)²/(c − 1);
    - MS_BC = Σ(y_bc − ȳ_b· − ȳ·c + ȳ··)²/((b − 1)(c − 1)).
  - v̄ = the mean of v̂_bc, with v̂_bc = Var\*(Δ\*)_bc / s_pooled,bc² (the bootstrap
    variance of Δ, denominator held fixed).
  - Components:
    - σ̂²_γ = max(0, MS_BC − v̄);
    - σ̂²_α = max(0, (MS_B − MS_BC)/c);
    - σ̂²_β = max(0, (MS_C − MS_BC)/b).
  - V = σ̂²_α + σ̂²_β + σ̂²_γ, and the shares are each component divided by V.
  - If V = 0, H3a is "not estimable".
  - Verdicts, on point estimates (the CIs are reported):
    - pass (a) iff (σ̂²_α + σ̂²_β)/V ≥ 0.60;
    - falsified (a) iff σ̂²_γ > σ̂²_α + σ̂²_β.
  - State that H3's CIs are conditional on the 8 datasets.
- **F-B5 (executor):**
  - α̂_b = ȳ_b· − ȳ·· on the domain's own cells.
  - A match means the **descending** α̂ order equals the descending T_b order (prereg §7:
    B2 > B3 > B1). A larger T_b predicts a larger benefit.
  - Any float tie in α̂ counts as a mismatch.
  - "While H1 holds" means H1's pass verdict.
- **F-B6 (user):** L2 fails in a domain iff ρ(slope, d) < 0.4 or its 95% CI lower bound is
  ≤ 0. This mirrors L1's failure clause.
- **F-B7 (executor):**
  - L1's CI is a two-sided 95% percentile interval from §7.1's nested bootstrap, with slope
    and d computed from the same resampled P seeds.
  - Per domain, L1 "fails" iff ρ < 0.4 or the CI lower bound is ≤ 0 (checked first). It
    "holds" iff ρ ≥ 0.7. Otherwise it is "indeterminate".
  - The L1 pass requires "holds" in all 3 domains.
- **F-B8 (executor):**
  - "μ consistently beating the trajectory" means |ρ(μ, d)| − |ρ(slope, d)| > 0.1 in ≥ 2
    of 3 domains.
  - Report the inequality as "uninformative" in any domain with |ρ(μ, d)| < 0.1.
  - Report sign consistency, sign(ρ_L1)·sign(ρ_L2) = sign(ρ_H1), per domain.
- **F-B9 (executor, flag it): "anchor OK".** Both anchor cells' 3-seed mean centred
  early-rank slope is > 0, with a seed-bootstrap 95% CI that excludes 0. *Why:* it is the
  home-regime sanity check 05 relies on, and a 2-cell correlation is meaningless.
- **F-B10 (executor, flag it): the RankMe definition.**
  - RankMe = exp(−Σ_k p_k log p_k), with p_k = σ_k/Σ_j σ_j + ε, on singular values of the
    2,048 × d_fam matrix. Pin ε after checking it against arXiv:2210.02885, which the repo
    already cites.
  - Use **un-normalized** RankMe for the slopes (μ's count is not normalized either).
  - Add RankMe/d_fam as a pre-listed secondary.
- **F-B11 (executor):**
  - The slope x-axis is the epoch fraction (snapshot step divided by steps per epoch).
  - The k-th quarter-epoch snapshot (k = 1…20) is taken at step round_half_up(k·spe/4).
  - Later snapshots fall at epochs 10, 15, ….
  - The plateau snapshot is computed once from `best.pt` after stopping, and the
    final-step snapshot is also logged. This resolves 04 against 02.
- **F-B12 (executor):** the realized count compares singular values sorted descending and
  index-matched to step 0, with a strict >, on the centred spectrum at epoch fraction 5.0.
  The per-cell value is the mean over the 3 seeds.
- **F-B13 (executor):**
  - The halves are (1P + 3S) against (2P + 2S): equal runs and equal pooled df. All 30
    splits are used.
  - R̂ = 2r̄/(1 + r̄). If R̂ ≤ 0, ρ_disatt is "not estimable".
  - ρ_disatt is reported uncapped, flagged when |ρ_disatt| > 1.
  - ρ_obs is the global Spearman over the 24 (or 21) cells.
- **F-B14 (executor):** Δ_hfix = acc(P seed 0 at H_fix) − mean acc(the 5 S primaries).
  Report Δ only, labelled n_P = 1: no d, no CI, and no Arm S H_fix.
- **F-B15 (executor):** J(m) = Γ(m/2)/(√(m/2)·Γ((m − 1)/2)), with m = n_P + n_S − 2. At
  m = 6, J = 0.869.

### Tier C

- **F-C1 (executor): kNN.**
  - Gallery: 03's train split (val excluded). The k nearest by cosine; similarity ties go
    to the lower gallery index.
  - Weights w = exp(cos/0.07). The class score is the sum of w over the neighbours of that
    class; ties go to the lower class index.
  - Run on every probed checkpoint.
  - d_kNN follows §4's formula on the per-run kNN accuracy.
  - The "rank cross-check" is the per-domain Spearman(d_LP, d_kNN), with k = 20 as the
    headline and k = 10 and k = 200 reported.
  - Amend 02:386–387 to match.
- **F-C2 (executor): the retrieval audit.**
  - The **primary** checkpoint, online encoder. Amend 04:261, 05:627, 05:688, ED:517 and
    02:437.
  - Each view goes through the family's training-time context path: B1 sees visible tokens
    only; B2 and B3 see the mask-filled full sequence (01 §4.3). Mean-pool over the tokens
    that path outputs.
  - Masks: `default_rng(1001)` for view 1 and `default_rng(1002)` for view 2, one mask per
    medprobe row in row order.
  - Cosine ties rank the lower index first.
  - The null uses 1,000 permutations from a pinned `default_rng`. The flag fires iff the
    observed MRR is below `np.percentile(null, 99.9, method="linear")`.
  - Define `bits_vs_chance` or delete it from 02 and 05.
- **F-C3 (executor; cost measured at P1):** the attentive head is LayerNorm on the token
  set → multi-head cross-attention (4 learned queries, trunc_normal std 0.02 init, 4 heads,
  width d_fam; no MLP, no residual) → concatenation → `BatchNorm1d(affine=False)` →
  `Linear`.
  - It uses §2's recipe, including the 3-LR grid and F-A8's selection.
  - It runs on Arm P seed-0 primaries only.
  - Un-pooled features stream from a host-RAM cache.
  - Report the parameter count.
- **F-C4 (executor):** Arm R is the encoder at its seed's init, in eval mode, with
  BatchNorm layers (if any) at their init running stats and no recalibration. There is no
  Arm R on the anchor.
- **F-C5 (executor; amend 02:286–287 and 05:664–665):** if probes run on the CPU (F-A11),
  cap_S = the mean pretrain GPU-s at plateau. Otherwise include all 9 fits of the primary
  checkpoint.
- **F-C6 (executor; may follow the freeze, before the build):** align 04 §7.8 with 05 §6.
  Add `probe_lr` and the per-LR mean val accuracy (or one `linear_val` row per LR), and
  define or drop `balanced_acc`.
- **F-C7 (executor):** in 2-dataset domains, report the leverage range as the two
  single-dataset Spearmans (3 cells each), noting that their values lie in
  {−1, −½, ½, 1}.

### The five to do first

1. **F-A2 and F-A3.** Define "scored" as "qualifying", and fix H2's verdict order. They
   close the vacuous pass and the pass/falsify overlap: the largest confirmatory exposure.
2. **F-A1.** Calibrate sign-resolvability, and restate the unresolvable band honestly.
3. **F-A5.** Make below-chance results falsify, for H1 and H2.
4. **F-A7 + F-A8 + F-A9.** Pin the probed encoder, the LR-selection statistic and the
   extraction precision. Every Arm P and Arm S number depends on them.
5. **F-B6 + F-B1, and F-A13.** Define L2's failure, H5's orientation, and the
   undefined-Spearman rule. Without them H4 and H5 cannot be computed as written.

---

## Appendix A. Simulations (synthetic, CPU only)

All runs used `uv run --frozen --project /home/mamut/all/programming/JEPA-RESEARCH python
-I <script>` (numpy 2.3.5, scipy 1.17.1). The scripts are in this session's scratchpad,
`/tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/sims/`,
which a reboot can clear. The models are described below in enough detail to re-implement
them.

**A.1 Sign-resolvability coverage** (`sim1_resolvability.py 3000 4000`).
- *Model:* 3 P runs and 5 S runs; acc = mean + a_r + e_rk, with a_r ~ N(0, σ_t²), e ~
  N(0, σ_p²) and 3 probe seeds per run.
- *The rule as specified:* the two-stage bootstrap of 04 §4, percentile 95% (numpy
  linear). It is compared with a Welch t interval on the run means.
- *Results:*
  - false-resolvable at Δ = 0: 0.110–0.164 (bootstrap) against 0.039–0.050 (Welch), over
    σ_t ∈ {1, 1.5, 2} and σ_p ∈ {0.1, 0.5, 1};
  - coverage: 0.836–0.890 against 0.950–0.961;
  - P(resolvable) at σ_t = 1.5, σ_p = 0.3, for Δ = 0.5, 1, 1.5, 2, 3: 0.193, 0.291, 0.428,
    0.613, 0.841.

  *A.1b* (`sim1b_repairs.py 2000 4000`): the one-stage bootstrap with √(n/(n − 1))
  rescaling gives a false-resolvable rate of 0.101–0.111. Its power, and Welch's, are in
  §3.1.

**A.2 H2 verdict logic** (`sim2_h2.py`, `sim2b_h2_hetero.py`, `sim2c_h2_current.py`).
- *Part A, exact:* for every (n_pos, n_neg, TP, TN) with 6–9 resolvable cells, the exact
  distribution of the stratified bootstrap (TP\* ~ Bin(n_pos, TPR), TN\* ~ Bin(n_neg,
  TNR)) and its 2.5% quantile.
  - Passing configurations whose CI includes 0.5: 6 / 17 at n = 6; 6 / 24 at n = 7;
    7 / 32 at n = 8; 10 / 44 at n = 9.
  - Example: n_pos = n_neg = 3, TP = 3, TN = 2 gives BA 0.833 with CI lower 0.5, since
    P\*(BA\* ≤ 0.5) = 0.037.
  - BA = 0 gives CI {0}, which does not "include 0.5".
- *Part B / 2b / 2c, Monte Carlo, 60,000–100,000 studies per row:*
  - domains TS 9 cells (5 predicted +), AU 6 (3+), TAB 9 (5+); each cell resolvable with
    probability q; sign independent of the prediction (null) or agreeing with probability
    a;
  - **Part B and 2b use the earlier rule set**: the edge rule; a domain whose resolvable
    cells are all one predicted class is excluded; "< 12 → underpowered"; no minimum
    number of scored domains. They supply the "pass and falsified together ≤ 1%" figure
    and the share of studies with exactly one qualifying domain, which is 72–75% under
    2b's heterogeneous q.
  - **2c uses the rules as edited on 2026-11-18**: the edge rule; item 5 of 04 §7.3
    (scored as filed); "< 12 → underpowered"; the minimum of 2 scored domains, under
    readings R1 and R2; falsification checked before pass. The full 9/6/9 grid is used,
    so the outcome-blind gate-3 trigger never fires. The §3.3 table comes from 2c.

**A.3 H1 nested bootstrap** (`sim3_h1.py 600 2000`).
- *Model, per domain with 3 / 2 / 3 datasets × 3 backbones:*
  - μ = A_j + C_b + η, with A, C ~ N(0, 1) and η ~ N(0, 0.25);
  - Δ_true = β·z(μ) + U_j + V_b + W, with V, W ~ N(0, 1) and U ~ N(0, s_u²), s_u ∈ {0, 2};
  - 3 P runs ~ N(Δ_true, 1.5²) and 5 S runs ~ N(0, 1.5²); d as in 04 §4.
- *Bootstrap:* datasets within domain with replacement, then each drawn copy's P and S
  runs resampled independently; percentile 95%.
- *Single-dataset-repeated replicate shares:* TS 0.108, AU 0.504, TAB 0.121.

| β | s_u | E[true within-domain ρ] | P(CI lower > 0) | P(≥ 2 domains ≥ 0.5) | P(pass) | P(falsified) | P(neither) |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.006 | 0.042 | 0.050 | 0.018 | 0.958 | 0.023 |
| 1 | 0 | 0.587 | 0.540 | 0.600 | 0.442 | 0.460 | 0.098 |
| 2 | 0 | 0.814 | 0.952 | 0.967 | 0.932 | 0.048 | 0.020 |
| 4 | 0 | 0.929 | 0.997 | 1.000 | 0.997 | 0.003 | 0.000 |
| 0 | 2 | −0.002 | 0.023 | 0.078 | 0.015 | 0.977 | 0.008 |
| 1 | 2 | 0.410 | 0.342 | 0.383 | 0.240 | 0.660 | 0.100 |
| 2 | 2 | 0.664 | 0.883 | 0.837 | 0.795 | 0.117 | 0.088 |
| 4 | 2 | 0.860 | 0.998 | 0.997 | 0.995 | 0.002 | 0.003 |

**A.4 Disattenuation** (`sim4_disatt.py`, 600 grids per row).
- *Model:* 24 cells, Δ_true ~ N(0, τ²), σ = 1.5.
- *R_true:* the mean Spearman between the d̂ grids of two independent full replications.

| τ (pts) | R_true | mean R̂, pairing (1P+2S \| 2P+3S) | mean R̂, pairing (1P+3S \| 2P+2S) | P(R̂ ≤ 0) | SD of R̂ |
|---|---|---|---|---|---|
| 1 | 0.411 | 0.342 | 0.347 | 0.070 | 0.216 |
| 2 | 0.706 | 0.658 | 0.667 | 0.000 | 0.110 |
| 3 | 0.821 | 0.784 | 0.795 | 0.000 | 0.063 |

**A.5 Spearman thresholds at small n** (`sim5_h4.py`, 200,000 draws).
- *Model:* bivariate normal with latent r.

| Latent r | P(ρ̂ ≥ 0.7), n = 9 | P(ρ̂ ≥ 0.7), n = 6 | P(all 3 of 9 / 6 / 9) | P(ρ̂ < 0.4), n = 6 |
|---|---|---|---|---|
| 0.70 | 0.468 | 0.495 | 0.108 | 0.218 |
| 0.80 | 0.664 | 0.641 | 0.283 | 0.121 |
| 0.90 | 0.883 | 0.825 | 0.643 | 0.038 |
| 0.95 | 0.968 | 0.924 | 0.867 | 0.012 |

- Null P(ρ̂ ≥ 0.5): 0.088 at n = 9 and 0.147 at n = 6.
- H3b under the null: P(≥ 2 of 3 exact matches) = 16/216 = 0.074, and P(≥ 2 mismatches)
  = 0.926.

**A.6 CPU probe timing** (`bench_probe_cpu.py`, `CUDA_VISIBLE_DEVICES=""`, torch on CPU,
8 threads).
- The 04 §2 recipe (BN(affine=False) → Linear, AdamW wd 0, cosine to 0, 100 epochs,
  batch 1024) on synthetic features.
- n = 84,843, d = 256, C = 35: 8,300 steps, **19.4 s** (2.33 ms per step).
- n = 3,241, d = 192, C = 2: 400 steps, **2.7 s**.
- These are single measurements on a machine that was also running other work. Treat them
  as order-of-magnitude figures.
