# Adversarial Review 1 — `mu-preflight-gauge`

**Reviewer:** adversarial reviewer 1 · **Date:** 2026-11-09
**Candidate:** Can μ = γ/σ (arXiv:2610.02344), computed on CPU before any training, predict
the pre-registered sign and rank-ordering (Spearman ≥ 0.7) of JEPA-pretraining benefit over
matched from-scratch training across a backbone × dataset grid spanning UCR/UEA,
SpeechCommands, and tabular domains?

**Verdict: PROCEED WITH CHANGES — score 7.5/10.**
Not scooped (verified live 2026-11-09). Scientifically the best-posed candidate on the
slate. But as written it has three faults that would each, alone, degrade the paper: (1) the
budget's "~1.2 GPU-h average cell" rests on A100/V100-hour citations silently converted 1:1
to RTX-3050-hours, and one unstated tokenization choice (SpeechCommands) swings the plan by
>100 h; (2) the pre-registered global Spearman ≥ 0.7 gate has a material probability of
false falsification from measurement noise alone — the gate, not the theory, could decide
the headline; (3) without logging the mediator chain (μ → realized collapse/rank → benefit),
the advertised "strongest null on the slate" is actually an *uninterpretable* null. All
three are fixable before any GPU run. Required changes at the end.

---

## 1. Scooping (live search, 2026-11-09)

Method: 8 arXiv API queries (export.arxiv.org, 3 s spacing, sorted by submission date) plus
2 web searches. Raw XML saved in the session scratchpad (`arxiv/q1…q12`).

| Query | Result |
|---|---|
| `all:"stability ratio" AND all:"JEPA"` | **1 hit: 2610.02344 itself.** Nothing builds on μ. |
| `abs:"stability ratio" AND cat:cs.LG`, 2026-only | 3 hits; only 2610.02344 is JEPA-related. |
| `abs:"JEPA" AND abs:"transferability"` (20 newest) | All application papers (Touch-JEPA, Slot-JEPA 2610.28074, EndoWorld-JEPA, …). No benefit-prediction paper. |
| `abs:"joint-embedding" AND abs:"when pretraining helps"` | **Zero hits.** |
| `abs:"JEPA" AND abs:"before training"`, 2026-only | 1 hit: 2609.32481 (mask-recoverability — see near-neighbors). |
| `abs:"JEPA" AND (abs:"time series" OR abs:"tabular")`, Sep–Nov 2026 | 11 hits incl. 2609.31680, 2609.25541, 2611.02489 — all already in the repo; none predicts benefit pre-training. |
| `abs:"JEPA" AND abs:"predict" AND abs:"benefit"` (30) | No hit on the question. 2610.07540 ("Preserving Unstable Modes…") uses control-theoretic unstable modes (controllability Gramian), not μ — abstract fetched and checked; already in repo. |
| `all:"JEPA"`, 2026-10-20 → 2026-11-09 (freshness sweep) | 44 papers, titles scanned: no bridge paper, no domain-fit predictor, no μ follow-up. |

**2610.02344 version check (fetched live):** still v1 (submitted 2026-10-01, no revision).
The abstract confirms the candidate's premise exactly: μᵢ = γᵢ/σᵢ "factorises into
independent data-side and predictor-side terms," validated as a **collapse phase boundary**
on 800+ Tabular-JEPA configs + CIFAR/STL/ImageNet I-JEPA. It contains no transplant-benefit
experiments and no cross-domain benefit claim. The bridge is open.

**Near-neighbors found (not scoops, but the paper must position against them):**

- **2609.32481** (repo + live hit): a CPU-precomputable, pre-training-time score predicting
  downstream outcomes — the *same instrument class*, targeting mask ranking within images.
  The candidate's "works-before-training predictors are the rarest instrument class" framing
  must cite this as the existing member of the class; the novelty is the target (benefit,
  cross-domain), not the instrument class itself.
- **Transferability-estimation genre** (live: 2610.17573, benchmark of 23 3D-medical SSL
  models + TE metrics, Oct 2026; 2602.23916, topology-driven TE for segmentation): predicts
  *which pretrained checkpoint* to adapt, requires trained models, says nothing about
  pretrain-vs-scratch. A reviewer WILL ask how μ relates to the TE literature; one related-work
  paragraph settles it, but its absence invites a "this is just TE" misreading.
- **2610.32067** (live, Oct 23): controlled evaluation of EEG foundation models with
  random-init controls, multi-seed, five benchmarks — evidence that "controlled
  pretrain-vs-random-init grids" are being published domain-by-domain *right now*. It
  slightly erodes the "first controlled matched benefit grid" subsidiary claim (scope it to
  "first cross-domain grid with pre-registered predictions") and, more importantly, it
  documents that **validation-selected probes reverse readings** — a confound this design
  must pre-register away (§4).

**Scooping verdict: not scooped.** The two literatures still have zero cross-citation, and
nothing in the Oct 20–Nov 9 window moves toward the bridge. The ~10-papers/week field rate
means the clock runs at roughly a 3–6-month horizon; the candidate's week-one timestamped μ
pre-registration is the right insurance and should be treated as a hard milestone.

---

## 2. Feasibility: redoing the arithmetic

Constraints: ≤ 3.3 GiB usable VRAM; plan at 8–9 TFLOPS bf16 sustained; ≤ 240 planned GPU-h
(300 minus ≥ 20% reserve); longest run ≤ 96 h; ≥ 3 seeds. Measured anchor: ViT-Tiny-class
5.4M at 32×32 → 1,390 img/s supervised; JEPA ≈ 2–2.5× cost.

**Their plan (candidates.md):** 72 pretrain+probe cells × ~1.2 GPU-h = 86 h; 72 scratch
× 0.4 h = 29 h; CIFAR/STL anchor 30 h; total ≈ 145–150 h, "~90 h reserve."

**My redo:**

- **Anchor cell — CONFIRMED.** 1,390/2.5–2.0 ≈ 560–695 img/s → CIFAR epoch 72–89 s →
  200 epochs ≈ 4.0–4.9 h → 6 runs = 24–30 h. Matches their 30 h. This is the *only* line of
  the plan that rests on constraints.md's measured numbers.
- **UCR/UEA slots — cheap, confirmed.** Train sets of 10²–5×10³ short series; minutes per
  epoch at ViT-Tiny class. 27 cells ≈ 3–14 h even at 200 epochs. Fine.
- **Tabular slots — silent hardware assumption #1.** The per-cell figure descends from
  T-JEPA's **0.34–3.64 A100-hours/dataset** (2410.05016). An A100-hour is not an
  RTX-3050-hour: measured 3050 bf16 peak is 11.35 TFLOPS (plan 8–9 sustained) vs ~312
  peak for the A100-40GB; even granting the A100 only 10–25% utilization on these small
  models, the honest conversion is **~3–8×**, and slice 02 itself assumes "5–10× slowdown."
  At 5×, a mid-range T-JEPA dataset (≈2 A100-h) is 10 h/cell → 36 tabular cells = **360 h
  — instant death**. The plan survives only if tabular slots are picked from the ≤0.5
  A100-h end (→ ~1.5–2.5 h/cell on the 3050, 36 cells ≈ 54–90 h). That dataset-selection
  constraint is load-bearing and appears nowhere in the writeup.
- **SpeechCommands — silent assumption #2, the single biggest swing.** SC-v2 ≈ 105k clips.
  At 64×64 spectrograms (the common choice), pixel count is 4× the measured 32×32 workload
  → ~350 img/s supervised → ~140–175 img/s JEPA → **~10–12.5 min/epoch → 100 epochs ≈
  17–21 h/cell → the 9-cell SC column alone ≈ 150–190 h.** At 32×32 spectrogram
  tokenization: ~4–5 h/cell at 100 epochs → column ≈ 36–45 h. The plan's "~1.2 GPU-h avg"
  is reachable only with 32×32 (or subsampled SC) and ≤ ~60 epochs — a choice that is
  never stated and that also changes the data-side spectra entering μ. Nail it down
  *before* pre-registering μ, since tokenization is part of the μ pipeline.
- **Scratch baselines:** 0.4 h average is fine for UCR/tabular but not for SC (≈1–2 h each
  at 64×64; ~0.5 h at 32×32). Add ~5–15 h.
- **Corrected realistic total** (cheap-end tabular + 32×32 SC + ≤100 epochs): UCR 3–14 h +
  tabular 54–90 h + SC 25–45 h + scratch 15–30 h + anchor 30 h ≈ **155–200 h** — feasible
  under the 240 h cap, but the claimed "150 h with 90 h reserve" is optimistic by 30–50%;
  real slack is ~40–85 h. Acceptable *only with* the week-one pilot required below.
- **VRAM:** no issue. Largest model class measured at 2.18 GiB peak (batch 512); all
  transplant backbones are smaller. EMA copy (no grads/optimizer) fits trivially.
- **Longest single run:** ≤ ~5 h (anchor) under the corrected design — far inside 96 h.
- **Seeds:** 3 per cell are in the arithmetic. But see §4: scratch arms should go to 5+
  seeds (cheap) for power reasons.
- **Eval endpoints:** "probes sub-minute" cites CIFAR linear probes (2501.18452). True for
  frozen linear probes; if any arm drifts to fine-tuning endpoints the budget explodes.
  Freeze the endpoint as frozen-probe (§4).

**Feasibility verdict:** fits the envelope, but the stated plan is not derived from the
measured numbers — it inherits cross-hardware GPU-hour citations at face value. Mandatory
fix: a **week-one, single-seed, single-backbone pilot per dataset slot** on the 3050 to
replace every borrowed number with a measured one before the grid is frozen. The grid
composition (which tabular sets, SC tokenization, epoch budget) must be fixed from pilot
measurements and written into the pre-registration.

---

## 3. So-what

**Who cites it.** (a) The theory camp: first external-validity test of 2610.02344 outside
its home regime — the authors' own follow-ups must engage either outcome. (b) The
transplant-negatives camp: 2609.31680 explicitly handed the backbone-dependence mechanism
to the community; 2609.25541 / 2610.29528 / 2609.16551 get their first candidate
explanation. (c) The ~620-hit X-JEPA genre, if and only if the gauge survives the controls
in §4.

**What decision changes.** Honest version: for *these* domains, pretraining is hours-cheap,
so "save compute with a go/no-go gauge" is a weak practical pitch — a skeptic will say the
gauge is validated precisely where it isn't needed, and the regimes where it would matter
(video, robotics) are exactly where this project cannot validate it. The decision that
*actually* changes is **backbone selection**: 2609.31680 showed benefit is a property of
the backbone, and practitioners currently pick backbones blind. A μ-based backbone go/no-go
is a real design decision even when compute is cheap. The paper should lead with
theory-scoping + backbone-dependence mechanism, and demote "compute savings" to a
corollary, explicitly scoped to small-scale transplants.

**"CIFAR-scale, who cares?"** Mostly preempted — this is the rare candidate whose scale
objection is structurally weak: UCR/UEA, SpeechCommands, and small tabular are the *native*
scales of the literature under test (2609.25541 ran 147 tabular datasets; 2609.31680 ran
9 backbones × 11 TS benchmarks). The claims being adjudicated live at exactly this compute
class. The residual objection is extrapolation of the gauge upward, which the paper must
disclaim rather than defend.

**The dangerous positive-result objection (currently unhandled).** If μ predicts benefit,
a sharp reviewer will say: "μ predicts early-training collapse; you have shown JEPA helps
when it doesn't collapse. A 5-minute training probe would tell me the same thing." If a
cheap *post-start* diagnostic (rank/variance trajectory after one epoch) predicts benefit
as well as μ does, the zero-GPU framing loses its punch and the contribution shrinks to
"collapse diagnostics work." **Required:** include a one-epoch-diagnostic baseline arm
(near-free) and report μ's incremental predictive power over it. If μ wins, the
before-any-training claim is earned; if it ties, the paper's honest headline is about the
mediator chain, and it is better to know that before writing the abstract.

---

## 4. Rigor

**4.1 The Spearman ≥ 0.7 gate is statistically fragile as written.**
n = 24 grid points (3 backbones × 8 datasets). Significance is not the problem (critical
value at α=0.05 one-sided, n=24, is ≈0.34). **Attenuation is.** Per-cell benefit
Δ = acc_pre − acc_scratch carries SE(Δ) ≈ √(σ²+σ²)/√3 ≈ 0.8–1.6 pts given per-seed σ of
1–2 pts — which is what the record supports: binomial SE alone is ~1.8 pts at a UCR test
set of n=500; identical configs differ by up to 4 probe points across GPU types
(2609.32481); a cherry-picked seed is worth ~1 std (2109.08203). Meanwhile the *true*
between-cell benefit spread in two of three domains is plausibly small: tabular deltas are
flat-negative and ~1 pt (2609.25541's 32:70 win:loss), TS maybe ±3 pts (2609.31680). With
true-spread SD ≈ 1.5–2 pts and noise SD ≈ 1 pt, reliability R ≈ 0.6–0.8 and observed
ρ ≈ true ρ × √R: **a true ρ = 0.8 reads as ~0.66–0.72 — straddling the gate.** The
pre-registered threshold can fail on noise while the theory is substantially right.
Fixes (all cheap): pick UCR datasets with test n ≥ 1000; raise scratch arms to 5+ seeds;
pre-register a disattenuated/hierarchical estimate alongside raw Spearman; demote the
single global ρ ≥ 0.7 to a secondary outcome and make the primary a within-domain rank
prediction + sign accuracy with bootstrap CIs.

**4.2 Sign prediction is gameable by domain constants.** If tabular benefit is uniformly
negative (2609.25541) and μ predicts "negative" across tabular, sign accuracy inflates for
free. Pre-register sign accuracy *within* domain and report balanced accuracy over sign
classes, or the sign claim is hollow.

**4.3 Cross-domain rank-ordering mixes incommensurable units.** A global Spearman ranks
accuracy deltas across TS/audio/tabular endpoints. Pre-register the benefit metric
(recommend: Δ normalized by pooled seed std, i.e. an effect size) and make within-domain
correlations primary; the pooled number is a headline garnish, not the test.

**4.4 The μ pipeline is a garden of forking paths unless frozen.** Data-side spectra depend
on tokenizer (patch length for TS, spectrogram params for audio, feature-subset masking for
tabular), mask distribution, and normalization; μ is per-mode, so a scalar per cell
requires an aggregation choice (count of unstable modes — the theory's rank-tracking
quantity — vs max μ vs fraction μ>1). Each choice is a free parameter that could be tuned
post hoc to rescue a correlation. **Required:** freeze the entire μ pipeline (code hash,
one primary aggregation statistic = unstable-mode count, listed secondaries) and timestamp
it before the first GPU run. This is also the scoop insurance — do it in week one.

**4.5 Trivial-baseline controls are mandatory for the positive reading.** μ's data-side
term is a function of the token correlation spectrum, which correlates with mundane
dataset statistics. Without controls, "μ predicts benefit" is indistinguishable from
"spectral decay slope predicts benefit." Pre-register comparisons against: dataset size,
spectral-decay slope, intrinsic dimension, data-side-only μ, predictor-side-only μ, and
the one-epoch diagnostic of §3. μ must beat them to claim the theory, not just the
spectrum, is doing the work.

**4.6 The factorization is itself the sharpest pre-registerable prediction — use it.**
μ factorizes into data-side × predictor-side terms (2610.02344 abstract, verified). A
factorized score is structurally incapable of predicting backbone × dataset *interactions*
(crossed rankings); it can only capture main effects and their product. 2609.31680's claim
is precisely that benefit is backbone-main-effect-dominated. So pre-register a variance
decomposition of the benefit grid (backbone main + dataset main + interaction): if the
interaction term dominates, μ fails *for a structural reason the theory itself predicts* —
a far more informative outcome than a low Spearman. This costs nothing and turns the
candidate's weakest spot (μ is an early-collapse quantity) into its sharpest test.

**4.7 Protocol-fragility audit (the 84%→8% question).** The literature's catastrophic
collapse (2608.10145) came from undocumented *planning* evaluation conventions; this
design has no planning arm, so that exact failure cannot recur. But four analogs are live
and documented:
1. **Stopping rule flips benefit signs**: 2609.25541 found a fixed training horizon masked
   the negative result; plateau-based stopping reversed it. The matched pretrain-vs-scratch
   comparison here is exactly that measurement. Pre-register plateau-based stopping as
   primary, fixed-horizon as sensitivity, and matched *total* compute between arms —
   otherwise "benefit" is partly "extra compute."
2. **Probe/layer selection**: validation-selected probes reverse readings (2610.32067,
   live). Pre-register layer and probe-fitting protocol.
3. **Endpoint type**: linear probe vs fine-tune vs kNN produced a full ranking reversal
   OOD (2609.16551). Pre-register frozen linear probe as primary, kNN as secondary.
4. **Dataset conventions**: UCR default splits/tiny test sets; SpeechCommands v1/v2 and
   12-vs-35-class variants. Pin versions and splits in the pre-registration.
With these pinned, the design is *less* fragile than the field's norm — probes on fixed
splits are the most stable endpoint class in the repo's evidence base.

**4.8 Tuning parity.** Scratch baselines must get the same per-backbone tuning budget as
pretrained arms (2003.08505 discipline), or the grid measures baseline undertuning and μ
gets credit for predicting an artifact.

**4.9 The null is only "strong" if the mediator chain is logged.** The advertised null —
"μ governs collapse but not benefit" — requires *showing μ still governs collapse here*.
Log, for every pretraining run, the realized early-training collapse/rank trajectory
(cheap SVDs on cached embeddings), and pre-register the three links: μ → realized
rank/collapse; realized collapse → benefit; μ → benefit. Then every outcome localizes:
theory fails off-domain at link 1 (a scoping result for 2610.02344), or holds at link 1
and breaks at link 2 (the mechanism-level null the writeup promises). Without this, a
mid-range Spearman is an unpublishable shrug. This is the single most important change.

---

## 5. Required changes (conditions on PROCEED)

1. **Week-one pilot before freezing the grid:** one backbone × one seed per dataset slot,
   measured on the 3050; replace every A100/V100-derived cell estimate; fix SpeechCommands
   tokenization (32×32 spectrograms or subsample) and tabular slot selection (≤0.5
   A100-h-class datasets) in writing. Re-budget; hold the plan ≤ ~180 h.
2. **Freeze and timestamp the full μ pipeline** (tokenizers, masks, aggregation =
   unstable-mode count primary) before any GPU run — also the scoop insurance.
3. **Mediator logging + three-link pre-registration** (μ → collapse → benefit). Non-negotiable;
   this is what makes the null citable.
4. **Power fix:** UCR datasets with test n ≥ 1000; ≥5 seeds on scratch arms; disattenuated
   estimate pre-registered; within-domain rank + sign (balanced, within-domain) as primary
   outcomes; global Spearman ≥ 0.7 demoted to secondary.
5. **Trivial-baseline + one-epoch-diagnostic controls** (dataset size, spectral slope,
   intrinsic dim, side-ablated μ, 1-epoch rank trajectory); report μ's incremental value.
6. **Pre-register the factorization/interaction test** (variance decomposition of the
   benefit grid) as a first-class prediction.
7. **Protocol pins:** plateau stopping + matched total compute; frozen linear probe
   primary; fixed layers; pinned dataset versions/splits; identical tuning budget per arm.
8. **Framing:** headline = external-validity test of the field's only dynamics theory +
   mechanism for 2609.31680's backbone dependence; the zero-GPU gauge is the corollary,
   explicitly scoped to small-scale transplants; add a related-work paragraph versus
   transferability estimation (2610.17573, 2602.23916) and the pre-training-score
   precedent (2609.32481).

## 6. Scorecard

| Axis | Finding |
|---|---|
| Scooped | **No** (8 arXiv queries + 2 web searches, 2026-11-09; 2610.02344 still v1; freshness sweep of all 44 JEPA papers Oct 20–Nov 9 clean) |
| Feasibility | Fits: corrected ~155–200 h vs 240 h cap; VRAM trivial; longest run ~5 h. Stated 150 h is 30–50% optimistic; 2 silent hardware assumptions found |
| So-what | Strong if reframed (theory-scoping + backbone mechanism); gauge-as-compute-saver is the weak pitch; scale objection structurally preempted |
| Rigor | Fixable: gate fragility (attenuation), forking-path μ pipeline, stopping-rule and probe-selection traps all have documented precedents and cheap pins |
| Biggest risk | Noise-driven false falsification at the pre-registered ρ ≥ 0.7 gate / uninterpretable mid-range result if the mediator chain isn't logged |
| Score | **7.5 / 10 — proceed with changes** |
