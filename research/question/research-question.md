# Research Question — The μ Pre-Flight Gauge

**Role:** hypothesis & experiment designer (post-selection stage) · **Date:** 2026-11-09
**Inputs:** `research/question/decision-memo.md` (§4 changes are **binding** on this document),
`research/question/candidates.md` §1, `research/question/reviews/review-1-mu-preflight-gauge.md`,
`research/constraints.md`, `research/gaps/gap-analysis.md` (gap 4), literature slices 00/02/04/07.
**Citation discipline:** every arXiv ID below appears in the repo's `research/` files. One live
check was made this session (2026-11-09, arXiv Atom API): **2610.02344 is still v1** — the
scoop window is unchanged since review 1's sweep. No ID is cited from memory.
**Companion:** `experiment-design.md` (same directory) is the executable plan for everything here.

---

## 1. The question (binding form, from decision-memo §4.1)

> **Does the stability ratio μ = γ/σ of Drive-vs-Decay (arXiv:2610.02344) — computed on CPU
> before any training, with the full μ pipeline (tokenizers, mask distributions, aggregation
> statistic = unstable-mode count primary) frozen, code-hashed, and timestamped before the
> first GPU run — predict, under pre-registration, the within-domain rank-ordering and
> within-domain balanced sign of JEPA-pretraining benefit over matched from-scratch training
> (plateau-stopped, total-compute-matched, equal-tuning-budget arms; frozen linear probe at a
> fixed layer as primary endpoint) across a 3-backbone × 8-dataset grid spanning time series
> (UCR/UEA, test n ≥ 1000), audio (SpeechCommands at pilot-fixed ≤32×32-equivalent
> tokenization), and cheap-end tabular (≤0.5 A100-h-class) datasets — with μ's incremental
> predictive power reported over trivial baselines (dataset size, spectral-decay slope,
> intrinsic dimension, side-ablated μ) and a one-epoch training diagnostic, every null
> localized by the pre-registered three-link mediator chain (μ → early rank/collapse
> trajectory → benefit), and μ's factorized data-side × predictor-side structure tested
> against a pre-registered variance decomposition of the benefit grid (backbone main +
> dataset main + interaction)?**

> **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** "cheap-end tabular (≤0.5
> A100-h-class)" cannot be met as written. T-JEPA's Table 11 (arXiv:2410.05016) gives every
> candidate classification set more than 0.5 A100-h: Adult 0.84, Helena 1.03, Jannis 1.27.
> "Cheap-end" is therefore fixed by the pilot-timing rule. The three tabular IDs are
> chosen at gate 3 from measured pilot timing, among rows whose μ prediction was filed at
> gate 1. Record: `docs/architecture/07-mu-estimator.md` §8 item 10; experiment-design §1
> and §6 row 10 (budget risk for P5).

> **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** second checkpoint, user ruling of the same
> day. The grid may shrink from **8 datasets to 7** (3 time series + 2 audio + 2 tabular,
> 21 cells), and only by one route.
> - *The route.* If the gate-3 pilot projects total spend above 180 h, a pre-registered,
>   outcome-blind rule drops the tabular slot with the highest pilot-projected cost. Only
>   if that is not enough is the LR sweep cut to 2 points (experiment-design §1, §4 and §6
>   glosses).
> - *What stays.* Every domain keeps ≥ 2 datasets, and the three domains, the backbones
>   and the arms are unchanged.
> - *The thresholds in §4 are unchanged,* including H2's absolute "< 12 sign-resolvable
>   cells → underpowered", which then counts out of 21 cells. Each per-domain statistic
>   runs on that domain's actual cells (`docs/architecture/04-evaluation.md` §7.1).
> - Record: `docs/architecture/07-mu-estimator.md` §8 item 13;
>   `docs/architecture/05-experiments.md` G3.

> **Gloss (gate-1 checkpoint, 2026-11-18, user-approved):** the user's decisions of 2026-11-18. This
> supersedes the route in the 2026-11-09 gloss above, which said "projects total spend
> above 180 h".
> - *The user's words* (2026-11-09) were: "If the gate-3 pilot projects over 180 h, drop
>   to 2 tabular slots first (still ≥ 2 datasets per domain), then cut LR-sweep breadth."
> - *The test* (2026-11-18). The route is taken only if the gate-3 budget test fails.
>   That test needs both (i) the projected training matrix ≤ 180 h and (ii) the all-in
>   projection (the matrix plus the reserve-funded LR sweeps and fixed-horizon
>   continuations) ≤ 240 h.
> - *The order* (2026-11-18). SpeechCommands is subsampled first. Only then is a tabular
>   slot dropped, and only then is the LR sweep cut. Which tabular slot (the costliest,
>   ties by byte order) is an executor pin accepted by the controller, not a user ruling.
> - The 8 → 7 datasets, 21 cells, and unchanged thresholds of the gloss above stand. At
>   planning rates no slot is dropped (experiment-design §6, 2026-11-18 gloss).
> - Record: `docs/architecture/05-experiments.md` G3.

**Headline framing (decision-memo change 8, binding):** the paper leads as (a) the **first
external-validity test of the field's only quantitative JEPA dynamics theory (2610.02344)
outside its home regime**, and (b) the **first candidate mechanism for the backbone-dependence
puzzle of 2609.31680**. The zero-GPU go/no-go gauge is the *corollary*, explicitly scoped to
small-scale transplants. The global Spearman ≥ 0.7 gate is a **secondary** outcome (at n = 24
cells, measurement noise alone attenuates a true ρ = 0.8 to an observed ~0.66–0.72 — review 1
§4.1 — so a single global gate could decide the headline on noise, not theory).

---

## 2. Why it matters — positioning against specific papers

### 2.1 Two literatures with zero cross-citation

**The theory camp.** Drive-vs-Decay (arXiv:2610.02344) is the first quantitative training-
dynamics theory for JEPAs: linearizing the coupled encoder–predictor gradient flow around the
trivial (collapsed) fixed point yields a per-mode stability ratio μᵢ = γᵢ/σᵢ — a driving force
(structure the mask leaves predictable, pulling the mode away from collapse) against a decay
force (pull toward the trivial solution). Three published properties make it uniquely testable
here:

1. **The unstable-mode count tracks emergent representation rank** — μ is not a vibe, it
   predicts a measurable trajectory.
2. **μ factorizes into a data-side term × a predictor-side term** — a structural claim about
   *what kind of* benefit pattern it could ever explain (see H3).
3. **EMA rate, mask ratio, and predictor scale are equivalent knobs on μ** — the theory
   unifies the collapse heuristics, which is exactly why the field will care whether it
   transports.

Its validation is strictly **in-regime**: a phase boundary confirmed across 800+ Tabular-JEPA
configs plus CIFAR/STL/ImageNet I-JEPA, all on one A100 (slice 04). Nobody has tested whether
μ predicts anything *outside* the collapse question, or outside those substrates.

**The transplant-negatives camp.** A 2026 wave of careful negative/diagnostic results asks
"when does JEPA pretraining help at all?" and answers with a shrug: benefit is **a property of
the backbone, not the dataset**, in time series — mechanism explicitly "handed to the
community" (arXiv:2609.31680, 9 backbones × 11 benchmarks); flat-negative on 147 tabular
datasets (arXiv:2609.25541); negative on longitudinal EHRs (arXiv:2610.29528); near-chance OOD
in lung ultrasound with a full ranking reversal across endpoints (arXiv:2609.16551). Slices
02, 06 and 08 all state it: **no predictive theory of domain fit exists.**

These two literatures do not cite each other. μ is the only published quantity that *could*
bridge them: it is computable before training, per (dataset, tokenizer, mask, predictor
parametrization) cell, and its factorization predicts precisely the "backbone-main-effect"
structure 2609.31680 reports. Either the bridge holds (the field gains its first domain-fit
predictor) or it measurably fails (the field's only dynamics theory gets its first scoping
result, and the leading mechanism candidate for 2609.31680 is eliminated). Both outcomes are
citable by both camps — that is the design's core asset.

### 2.2 Near-neighbors we must position against (not scoops — review 1 §1, verified live)

- **arXiv:2609.32481** — the existing member of the pre-training-time-score instrument class
  (CPU-computable mask-recoverability predicting downstream outcomes, images only). Our
  novelty is the *target* (pretrain-vs-scratch benefit, cross-domain), not the instrument
  class. Cite as precedent, not competitor.
- **Transferability estimation** (arXiv:2610.17573, arXiv:2602.23916) — predicts *which
  trained checkpoint* to adapt; requires trained models; says nothing about
  pretrain-vs-scratch. One related-work paragraph prevents the "this is just TE" misreading.
- **arXiv:2610.32067** — controlled pretrain-vs-random-init grids with multi-seed rigor exist
  for EEG (single domain). Our subsidiary claim is therefore scoped to: **first
  *cross-domain* controlled benefit grid with pre-registered predictions.** (It also
  documents that validation-selected probes reverse readings — which is why our probe layer
  is frozen in the pre-registration.)

### 2.3 Why this compute class is the *right* scale, not a compromise

The "CIFAR-scale, who cares" objection is structurally preempted: UCR/UEA, SpeechCommands,
and small tabular are the **native scales of the literature under test** — 2609.25541 ran 147
tabular datasets; 2609.31680 ran 9 backbones × 11 TS benchmarks; T-JEPA pretrains in 0.34–3.64
A100-h per dataset (arXiv:2410.05016); TS-JEPA ran on one V100 at batch 32 (arXiv:2509.25449).
The claims being adjudicated live at exactly this compute class. The residual objection —
extrapolating the gauge upward to video/robotics — is **disclaimed, not defended** (§6).

### 2.4 What decision actually changes if μ works

Honestly: not compute savings — in these domains pretraining costs hours, so a go/no-go gauge
saves little. The decision that changes is **backbone selection**: 2609.31680 showed benefit
rides on the backbone, and practitioners currently pick backbones blind. A μ-based backbone
go/no-go is a real design decision even when compute is cheap, and the ~620-hit X-JEPA
transplant genre computes it for free. (This reframing is review 1's §3, folded in as binding.)

---

## 3. Background mechanics, pedagogically (what you need to hold in your head)

**What μ is.** Early in JEPA training, each latent "mode" (think: a direction in embedding
space, associated with a mode of the token-correlation spectrum) is in a tug-of-war. The
*drive* γᵢ comes from predictable structure: if visible tokens carry information about masked
tokens along this mode, the prediction loss pushes the mode to grow. The *decay* σᵢ is the
pull toward the trivial solution (everything maps to a constant — the collapse JEPA folklore
fears). μᵢ = γᵢ/σᵢ > 1 means the mode escapes and contributes rank; μᵢ < 1 means it dies. The
**unstable-mode count** (#{i : μᵢ > 1}) is our primary aggregation statistic because it is the
quantity the theory itself ties to emergent rank (decision-memo change 2 freezes this choice
*before* any GPU run precisely so it cannot be tuned post hoc — review 1 §4.4 calls the
alternative a garden of forking paths).

**Why μ is computable before training.** The data-side term needs only the token correlation
spectrum under the chosen tokenizer and mask distribution — statistics of the dataset, CPU
work. The predictor-side term needs only the pinned predictor parametrization at init. No
gradients, no GPU.

**What "external validity" means here.** The theory was built and validated as an
*early-collapse* account in its home regime. We are asking it to do two harder things at
once: (1) operate on substrates it never saw (UCR/UEA series, SpeechCommands spectrograms,
new tabular sets under our tokenizers), and (2) predict a quantity it was never validated
against (downstream transplant benefit vs matched scratch training, through a frozen probe).
The mediator chain (§4, H4) is what keeps these two leaps separable when something breaks.

**The one subtlety about "backbone".** In this design a *backbone family* is a complete
pinned recipe — encoder architecture + embedding dim + predictor proportions — the unit a
practitioner actually adopts. μ's predictor-side term sees the recipe through the predictor
parametrization and embedding spectrum. We therefore test μ at the resolution the transplant
literature reports its puzzle (whole recipes), and we pre-register side-ablated μ variants
(data-only, predictor-only) to show which side does the work. What we cannot do at 3 families
is fully disentangle encoder-architecture effects from predictor-parametrization effects —
stated as a scope limit (§6), with 2610.32562's predictor-width reversal as the cautionary
precedent.

---

## 4. Hypotheses

Format per hypothesis: **mechanism → quantitative prediction → falsification criterion.** All
thresholds below are the pre-registered values; they are frozen (with the μ pipeline hash) at
week-one gate 1, before any GPU run. Primary family: H1 + H2. H3–H5 are first-class but
secondary for multiplicity control.

### H1 — Off-domain rank transport (the external-validity core)

- **Mechanism.** Modes with μ > 1 grow during early pretraining and carry representational
  rank; a frozen linear probe can only read structure that pretraining actually banked.
  Within a domain (shared endpoint units and tokenizer family), cells whose (data, recipe)
  pair licenses more unstable modes bank more probe-readable structure, so JEPA benefit over
  matched scratch training is larger.
- **Quantitative prediction.** Within-domain Spearman ρ(unstable-mode count, benefit effect
  size d) ≥ +0.5 in ≥ 2 of 3 domains, and the pooled hierarchical within-domain rank estimate
  (pre-registered estimator, experiment-design §8) > 0 with 95% bootstrap CI excluding 0.
- **Falsification.** Pooled estimate's CI includes 0, **or** domain-level ρ ≤ 0 in ≥ 2 of 3
  domains. (Secondary, not falsifying: the global cross-domain Spearman and its ≥ 0.7 gate,
  reported with a disattenuated companion estimate.)

### H2 — Phase-boundary sign prediction (the go/no-go corollary)

- **Mechanism.** The theory is a *phase* story: below the stability boundary, modes die, the
  encoder banks ~nothing transferable, and pretraining is a compute tax (benefit ≤ 0); above
  it, banked structure yields positive benefit. So a threshold on the unstable-mode count —
  calibrated once on the theory's published home-regime boundary plus our CIFAR anchor cell,
  then frozen — should classify benefit *sign*.

  > **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** the threshold θ\* on "the
  > unstable-mode count" is expressed as the **fraction of unstable pairs**
  > (`frac_unstable`, the pre-listed secondary "fraction μ > 1"). A cell is predicted
  > positive iff its fraction exceeds θ\*.
  > - *Why a fraction.* Raw pair counts differ across cells by orders of magnitude (N from
  >   tens of tabular features to 3,072 CIFAR coordinates), so a CIFAR-unit count would
  >   decide small-N domains in advance.
  > - *What "the published home-regime boundary plus our CIFAR anchor cell" means.* The
  >   paper's tabular phase boundary (Fig. 4, μ = 1) plus the P1 CIFAR smoke pair. That
  >   pair is selected from a pre-listed predictor init-gain grid, the closest settings
  >   with |U| = 0 and with |U| > 0.
  > - *Two-stage calibration.* The rule is frozen at gate 1 and gives θ\* = 0 ("any
  >   unstable mode"). The value is recorded at gate 3, before any grid run, only if the
  >   smoke test passes.
  > - The Quantitative prediction and Falsification below are unchanged.
  >
  > Record: `docs/architecture/07-mu-estimator.md` D13, §8 items 1, 5 and 7;
  > `docs/architecture/04-evaluation.md` §7.3.

  > **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** second checkpoint, user ruling of
  > the same day. It **replaces the calibration** in the gloss above. The fraction units
  > stand.
  > - *The threshold.* θ\*_dom is the **median `frac_unstable` of the domain's primary
  >   cells**, computed from μ alone (no outcome data) and frozen in the pre-registration
  >   at gate 1:
  >   - time series: 3 datasets × 3 backbones = 9 cells, median = the 5th value;
  >   - audio: 2 × 3 = 6 cells, median = the mean of the 3rd and 4th values;
  >   - tabular: 3 × 3 = 9 cells, median = the 5th value.
  >
  >   Each cell's value is the unrounded mean over the 64 predictor-init draws. θ\* is
  >   never recomputed, including after a gate-3 swap or a dropped slot.
  > - *The prediction.* A cell is predicted positive iff its fraction is **≥** θ\*_dom.
  >   This replaces "exceeds" above. A saturated cell has a fraction of exactly 1.0, and if
  >   more than half a domain saturates the median is 1.0, so "exceeds" would predict no
  >   positive cell at all.
  > - *What H2 now tests.* Within each domain: do the cells μ places in its upper half
  >   benefit, and those in its lower half not? It is a relative, within-domain sign test
  >   ("do higher-μ cells benefit more?"). It no longer tests the absolute μ = 1 boundary,
  >   which every primary cell exceeds at the pre-registered init.
  > - *Why the calibration was replaced (kept for the record).* Under θ\* = 0 every
  >   primary cell was predicted positive, because at the pre-registered init every cell
  >   has unstable modes. Such a constant classifier has balanced accuracy exactly 0.5, and
  >   its bootstrap CI is the single point 0.5. So H2 failed in every domain where it could
  >   be scored, and the outcome was fixed before any GPU run.
  > - *The smoke pair* no longer sets θ\*. It stays as the μ-collapse sanity check. The
  >   two-stage calibration in the gloss above is withdrawn.
  > - The Quantitative prediction and Falsification below are unchanged, including the
  >   absolute "< 12 of 24 cells".
  >
  > Record: `docs/architecture/07-mu-estimator.md` D13, §8 item 12;
  > `docs/architecture/04-evaluation.md` §7.3.
- **Quantitative prediction.** Within-domain **balanced** sign accuracy ≥ 0.75 (chance 0.5),
  computed only over sign-resolvable cells (benefit CI excluding 0), in each domain with ≥ 6
  resolvable cells. Balanced-within-domain scoring is mandatory: tabular benefit is plausibly
  uniformly negative (2609.25541), and a constant "negative" guess must earn zero credit
  (review 1 §4.2).
- **Falsification.** Balanced accuracy's 95% CI includes 0.5 in ≥ 2 domains with enough
  resolvable cells; **or** < 12 of 24 cells are sign-resolvable, in which case H2 is declared
  *underpowered* (reported as such, never spun as support).

  > **Gloss (gate-1 checkpoint, 2026-11-18, user-approved):** the cell count after a gate-3
  > tabular drop. If gate 3 drops one tabular slot (§1 glosses), the grid has **21**
  > cells, and the clause reads "< 12 of **21** cells are sign-resolvable → underpowered".
  > The 12 is an absolute count and is unchanged. Each domain is still scored on its own
  > cells, so the tabular domain has 6. "≥ 6 resolvable cells" then needs all 6 of them
  > resolvable.
  > - *Why the threshold is not rescaled.* Scaling 12/24 to 10.5/21 would change a
  >   pre-registered number. Keeping 12 is the stricter choice.
  > - *Scope of this gloss.* The drop rule and the 21-cell count follow from the user's
  >   rulings of 2026-11-09 and 2026-11-18. Keeping 12 follows from experiment-design §1's
  >   binding text, which lets the pilot change "never the count, domains, or thresholds".
  >   The 2026-11-09 §1 gloss above records it the same way.
  > - Record: `docs/architecture/04-evaluation.md` §7.1 and §7.3.

  > **Gloss (gate-1 checkpoint, 2026-11-18, executor reading — for user confirmation at G1):** a correction
  > of the gloss above and a statement of its status.
  > - *The quote.* Its "Scope" bullet garbles experiment-design §1. It says that text "lets
  >   the pilot change 'never the count, domains, or thresholds'". The binding text actually
  >   reads: "the only thing the pilot may change is which named candidate fills a slot —
  >   never the count, domains, or thresholds". The pilot may change *which candidate*
  >   fills a slot, and never a threshold. The one exception to "never the count" is the
  >   2026-11-09 slot-drop ruling.
  > - *The status.* Keeping the absolute 12 after a drop ("< 12 of 21") is the executor's
  >   derivation from that sentence. The user has not ruled on it, although the gloss
  >   above carries the "user-approved" marker. It is therefore on the G1 checklist for
  >   the user's confirmation. The alternative is to rescale the 12.
  > - Record: `docs/architecture/99-redteam-report.md` §6.4 lines 46–47; ledger entry 4.

> **Gloss (G1 confirmation, 2026-11-18, user decision):** two decisions on H2's Falsification
> bullet, made by the user at the G1 checklist.
> - *The absolute 12 after a drop: confirmed.* After a gate-3 tabular drop the clause reads
>   "< 12 of 21 cells sign-resolvable → underpowered", and the 12 is not rescaled.
> - *A domain left one-sided by gate 3: excluded.* If a gate-3 drop, swap or SC choice leaves
>   a domain whose resolvable cells are all predicted the same class, that domain is **not
>   scored** and is reported as untestable after G3, exactly as a domain whose resolvable cells
>   are all one sign is excluded. It has no CI, so it counts toward neither side of "≥ 2
>   domains". Its resolvable cells still count toward the 12. θ\* is not recomputed. This
>   replaces the executor's earlier pin, "score as filed" (BA = 0.5, cannot pass, counts toward
>   falsification), which is recorded in `docs/architecture/04-evaluation.md` §7.3 as the
>   rejected alternative.
> - Record: `docs/architecture/04-evaluation.md` §7.3 and Flag 13;
>   `docs/architecture/99-redteam-report.md` §6.4 line 47 and §6.5 line 25; ledger entry 5.

> **Gloss (G1 checklist, 2026-11-18; user decision on the minimum, controller ruling on the trigger, executor statement of consequences):** three records on H2's Falsification
> bullet, each with its author. They qualify the G1 confirmation gloss above, which is left
> as written.
> 1. *The minimum (user decision).* H2 needs at least 2 scored domains. If fewer than 2
>    domains are scored after the edge rule and the one-sided exclusion, H2 is declared
>    **underpowered**: it is reported as underpowered, never as support. This mirrors "≥ 2
>    domains" in the falsification clause above, and it stops H2 passing on one scored
>    domain or on none.
> 2. *The trigger (controller ruling, interpreting the user's decision to exclude).* The
>    one-sided exclusion applies when the domain's **filed predictions over its post-G3
>    scored cells** are all one class (`h2_predicted_positive` all true or all false), which
>    gate 3 can see before any grid run. It does **not** apply when the predictions are
>    two-sided but the *resolvable* cells happen to carry one predicted class: that domain is
>    scored as filed (balanced accuracy 0.5, CI {0.5}, cannot pass, counts toward
>    falsification with ≥ 6 resolvable cells). Why: balanced accuracy is defined when the
>    predicted class is empty among resolvable cells, unlike the edge rule, and a trigger
>    that fires after outcomes could only remove a domain that would fail.
> 3. *The consequences (the executor's statement of what the edge rule implies; not user
>    decisions).* An excluded domain has no CI, so it counts toward neither side of "≥ 2
>    domains" in the falsification clause. Its resolvable cells still count toward the 12 of
>    "< 12 of 24 (or 21) cells are sign-resolvable". The gloss above lists these under the
>    user's decision. They are the executor's reading, and this gloss corrects the
>    authorship.
> - Record: `docs/architecture/04-evaluation.md` §7.3 items 2, 3 and 5 and Flag 13;
>   `docs/architecture/99-redteam-report.md` §6.5 lines 28 and 30.

### H3 — Factorization ↔ the backbone-dependence mechanism (the sharpest theory-native test)

- **Mechanism.** μ factorizes into data-side × predictor-side terms, so log μ is additive in
  dataset and recipe. A factorized score is *structurally incapable* of predicting
  backbone × dataset interactions (crossed rankings); it can carry main effects and their
  product only. 2609.31680's claim is that benefit is backbone-main-effect-dominated — if μ
  is the mechanism behind that puzzle, the benefit grid must be main-effect-shaped **and**
  the backbone ordering must match μ's predictor-side factor.
- **Quantitative prediction.** (a) In the pre-registered variance decomposition of the
  benefit grid (backbone main + dataset main + interaction, seed replicates as error),
  main effects jointly account for ≥ 60% of non-seed variance. (b) The predictor-side μ
  factor's backbone ordering matches the fitted backbone main-effect ordering (exact match of
  3 ranks; chance 1/6) in ≥ 2 of 3 domains.
- **Falsification.** Interaction variance share exceeds the combined main effects (an
  interaction-dominated grid): μ then fails *for a structural reason the theory itself
  predicts* — the most informative possible negative (review 1 §4.6). Or backbone-ordering
  mismatch in ≥ 2 domains while H1 holds (μ predicts, but not through its claimed
  factorization).

### H4 — The three-link mediator chain (what makes every null citable)

- **Mechanism.** μ is an early-dynamics quantity; if it predicts benefit at all, the causal
  route must pass through the realized early rank/collapse trajectory. Logging that
  trajectory for every run (cheap SVDs on cached embeddings) splits any failure into a
  *which-link* statement: L1: μ → realized early rank growth; L2: realized trajectory →
  benefit; L3: μ → benefit (≈ L1 ∘ L2).
- **Quantitative prediction.** L1: within-domain ρ(μ, realized early-rank slope) ≥ +0.7 in
  all 3 domains — this is the theory's own validated claim transported, and should be the
  *easiest* link. Mediation: in each domain, |ρ(trajectory, d)| ≥ |ρ(μ, d)| − 0.1 (μ should
  not beat the realized dynamics it claims to summarize).
- **Falsification (localizing, not global).** L1 fails in a domain (ρ < 0.4 or CI includes
  0) → **the theory itself does not transport there** (link-1 scoping null — a result about
  2610.02344's domain of validity, publishable on its own). L1 holds and L2 fails → **early
  collapse is not the bottleneck for transplant benefit** (the mechanism-level null three
  repo-cited papers name as open). μ consistently beating the realized trajectory by > 0.1
  would contradict the mediation account itself — flagged exploratory and reported.

### H5 — Incremental value over trivial baselines (the "so it's just the spectrum" defense)

- **Mechanism.** μ's data-side term is a function of the token correlation spectrum, which
  co-varies with mundane statistics. The theory's content is the specific drive/decay
  *competition*, not the raw spectrum; if any trivial statistic matches μ's predictions, the
  theory adds nothing here. The most dangerous competitor is not pre-training at all: a
  one-epoch rank-trajectory diagnostic ("JEPA helps when it trains stably — a 5-minute probe
  tells me the same," review 1 §3).
- **Quantitative prediction.** μ's pooled within-domain rank correlation exceeds that of
  *each* control — dataset size, spectral-decay slope, intrinsic dimension (MST estimator),
  data-side-only μ, predictor-side-only μ, and the one-epoch diagnostic — by ≥ 0.10 (paired
  bootstrap, one-sided 90% CI above 0).
- **Falsification.** Any control ties or beats μ. Specifically: one-epoch-diagnostic parity
  kills the "before any training" headline — the paper then leads with the mediator chain and
  theory scoping (decision-memo change 8 already pre-commits this reframe), and reports
  honestly that collapse diagnostics, not the a-priori theory, carry the predictive power.

---

## 5. The null-result story

The design is built so that **no outcome is a shrug** (review 1 §4.9 called this the single
most important change, and the decision memo made it non-negotiable):

| Outcome | What it means | Who must cite it |
|---|---|---|
| H1+H2 hold, H5 holds | Theory transports; first pre-training-time domain-fit predictor; backbone mechanism for 2609.31680 | theory camp, transplant camp, X-JEPA genre |
| H1 holds, H5 fails (1-epoch ties μ) | "Collapse diagnostics predict benefit" — gauge demoted, mediator chain is the result | transplant camp, metrics/diagnostics line |
| L1 fails off-domain | First scoping result for the field's only dynamics theory: where the linearization breaks (anchor cell proves it is the domain, not our code) | theory camp (2610.02344 follow-ups must engage) |
| L1 holds, L2 fails | Mechanism-level null: early-phase stability is *not* the bottleneck for transplant benefit — the leading candidate mechanism for 2609.31680 is eliminated | both camps |
| Interaction-dominated grid (H3 falsified) | Factorized μ is structurally insufficient; the backbone puzzle needs an interaction-capable account | theory camp, 2609.31680 line |
| Mixed across domains | Scoped validity map (e.g. holds for TS/audio, noise-limited in tabular) — exactly the kind of boundary the transplant genre lacks | transplant camp |

Unconditionally, the project delivers the **first cross-domain controlled
pretrain-vs-scratch benefit grid with pre-registered predictions** (24 cells × matched arms ×
3–5 seeds, plateau-stopped, tuning-parity) — reusable baseline numbers both camps need,
scoped against 2610.32067's single-domain precedent. Because every prediction is filed and
timestamped before training, a failed prediction is a clean falsification, not a fishing
expedition.

---

## 6. Scope limits — what a 4 GB-VRAM study will NOT claim, and how the paper frames it

1. **No upward extrapolation.** The gauge is validated where pretraining costs hours. We say
   nothing about ImageNet-scale, video, or robotic JEPA transplants — the regimes where a
   go/no-go gauge would save real compute are exactly the regimes we cannot test. The paper
   states this as a limitation and frames the gauge's decision value as *backbone selection*
   at small scale (§2.4), never compute savings at large scale.
2. **One JEPA instantiation.** EMA-teacher masked-latent JEPA (I-JEPA-class, 2301.08243, via
   the EB-JEPA reference stack 2602.03604) — the regime μ's derivation lives in. We claim
   nothing about SIGReg/LeJEPA-style training (2511.08544); whether μ-like quantities govern
   teacher-free dynamics is explicitly future work. This mirrors 2609.31680's own
   single-instantiation limitation, and we say so.
3. **Endpoint scope.** Frozen linear probe (+BN) at a pre-registered fixed layer, kNN
   secondary. Fine-tuning endpoints can fully reorder methods (2609.16551); our claims are
   probe-scoped, and the paper says "benefit" always means "frozen-probe benefit."
4. **Statistical reach.** n = 24 cells. Global cross-domain correlations are
   attenuation-fragile (review 1 §4.1), hence within-domain primaries and the demoted global
   gate. Per-cell benefit SEs (~0.9–1.5 pts even at test n ≥ 1000 and 3–5 seeds) mean
   cells with true |benefit| ≲ 1 pt are sign-unresolvable by design; H2's resolvability rule
   handles this honestly rather than hiding it.
5. **Tabular may be noise-limited.** 2609.25541's spreads are ~1 pt and flat-negative; the
   domain may contribute mostly to sign and mediator analyses (decision-memo residual risk 1
   — tolerated, disclosed).
6. **Backbone-vs-predictor entanglement.** With 3 pinned recipes we cannot separate encoder
   architecture from predictor parametrization within a family (2610.32562 shows predictor
   width alone can reverse small-scale orderings). Side-ablated μ controls partially address
   this; the full factorial is future work.
7. **Single-GPU determinism scope.** Identical configs can differ by up to 4 probe points
   across GPU types (2609.32481); all our numbers are one-GPU-type numbers, stated as such.
8. **No planning/world-model claims.** No planning arms; nothing about rollout or control
   endpoints. (This also removes the worst protocol-fragility channel, 2608.10145.)

The paper's framing sentence, pre-committed: *"We test whether the field's only quantitative
JEPA dynamics theory predicts transplant benefit in the one regime where a controlled,
multi-seed, pre-registered test is possible at all — the native scale of the transplant
literature itself — and we map which link of the mechanism survives."*

---

## 7. Mediator chain at a glance

```mermaid
flowchart LR
    accTitle: Three-link mediator chain for the mu pre-flight gauge
    accDescr: mu computed on CPU before training feeds link 1 to the realized early rank and collapse trajectory, which feeds link 2 to the pretrain-versus-scratch benefit. Link 3 is the direct mu-to-benefit prediction. Each link failing localizes a different null result.

    mu["μ pipeline (CPU, frozen, hashed)<br/>unstable-mode count per cell"]
    traj["Realized early dynamics<br/>rank/collapse trajectory<br/>(cheap SVDs, logged every run)"]
    ben["Benefit d = (probe acc pretrain − scratch)<br/>per cell, effect-size units"]

    mu -- "L1: theory transports?" --> traj
    traj -- "L2: collapse is the bottleneck?" --> ben
    mu -. "L3 = headline prediction" .-> ben

    classDef cpu fill:#dbeafe,stroke:#2563eb,color:#1e3a5f
    classDef gpu fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef out fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    class mu cpu
    class traj gpu
    class ben out
```

L1 failing → theory-scoping null. L1 holding + L2 failing → mechanism-level null. All links
holding → the bridge exists, and H5 decides whether the *a-priori* theory or merely the
realized diagnostics carry it.

> **Gloss (batch 4 review, 2026-11-18, executor):** item 2 of the G1 checklist gloss above
> (the trigger) **supersedes** the trigger wording of the G1 confirmation gloss before it,
> which wrote "a domain whose resolvable cells are all predicted the same class", that is,
> a trigger over the *resolvable* cells. The trigger is outcome-blind: the filed predictions over the post-G3 scored cells.
> Nothing else in the earlier gloss changes, and the user's decisions (exclusion, minimum
> of 2 scored domains) are as recorded.

> **Gloss (G1 checklist, 2026-11-18, executor reading — for user confirmation at G1):** on item 3 of the
> source theory's "equivalent knobs" list ("EMA rate, mask ratio, and predictor scale are
> equivalent knobs on μ", the paragraph at RQ:96). "Equivalent knobs on μ" is the source
> paper's abstract phrasing. Read it as *knobs on the dynamics μ governs*. Only mask ratio
> and predictor scale move the init-time unstable-mode count this study files. The EMA rate
> changes how fast a mode escapes or collapses, not whether it does
> (`docs/architecture/07-mu-estimator.md` D12; the source's Mechanism 3). No hypothesis,
> threshold or prediction changes. Record: closure register A57 (07 Flag 19a, K2).

> **Gloss (G1 checklist, 2026-11-18, executor reading — for user confirmation at G1):** on the sentence
> "Its validation is strictly in-regime: … configs plus CIFAR/STL/ImageNet I-JEPA" (RQ:101).
> The quantitative init-time boundary is confirmed on tabular data only. For images the
> source states that the init-time quantity is null (its Appendix K.2), and its
> CIFAR/STL/ImageNet evidence is equilibrium-time. This study's "published boundary" is the
> tabular boundary plus the 07 D13 smoke pair (07 §8 item 7). No hypothesis changes.
> Record: closure register A58 (07 Flag 19b, K2). Both glosses restate 07's own adjudicated
> background wording, which is why they are class A and not B.

> **Gloss (pre-freeze closure, 2026-11-18, user decision — Q1 to Q3, Q5, Q6; scope note):**
> the user answered the pre-freeze closure questions Q1 to Q8 with their recommended
> option 1 (`docs/superpowers/phase2-prep/closure-register.md` §1). The glosses below record
> the five that read this document's hypotheses. **No threshold paragraph above changes.**
> These are readings of text that was unclear about what to compute, and each says which
> sentence it reads. The decisions on training (Q4) and budget and gates (Q7, Q8) are in
> the experiment-design and decision-memo glosses and in `research/constraints.md`.

> **Gloss (pre-freeze closure, 2026-11-18, user decision — Q1):** **H2: what a "scored" domain is, and which verdict wins.** Reads "in each domain
> with ≥ 6 resolvable cells" and "in ≥ 2 domains with enough resolvable cells; or < 12 of 24
> cells are sign-resolvable".
> - A **scored** domain is one that is **not excluded and has ≥ 6 resolvable cells**.
>   "Enough resolvable cells" means the same, ≥ 6. The edge rule and the outcome-blind
>   one-sided exclusion (gloss above) are applied first.
> - The verdicts are checked in this order, and the first that applies is reported:
>   (1) **underpowered** if fewer than 12 (of 24, or 21) cells are resolvable, or fewer than
>   2 domains are scored; (2) **falsified** if the BA CI includes 0.5 (read under Q2) in at
>   least 2 scored domains; (3) **pass** if every scored domain has BA ≥ 0.75; (4)
>   otherwise **not supported**, which is reported as no support.
> - A cell without a complete seed set at analysis time is *not resolvable* and stays in
>   the 24 (or 21) denominator.
> - Why: read literally, a domain with 2 resolvable cells is "scored", and a null study
>   could pass 5–25% of the time. Under this reading the chance of a false pass is ≤ 2%
>   (the closure register's simulation). The price is that H2 will often be reported as
>   underpowered.

> **Gloss (pre-freeze closure, 2026-11-18, user decision — Q2):** **H1 and H2: a wrong-signed result is falsification.** Reads "pooled estimate's CI
> includes 0" (H1) and "balanced accuracy's 95% CI includes 0.5" (H2).
> - "CI includes v" is read as "**CI lower bound ≤ v**": the interval does not lie entirely
>   above the null. H1 is falsified iff the pooled CI's lower bound is ≤ 0, or ρ ≤ 0 in ≥ 2
>   of 3 domains. H2 counts a scored domain toward falsification iff its BA CI's lower
>   bound is ≤ 0.5.
> - H1 gets the same third verdict as H2: **not supported**, when neither the pass nor the
>   falsification clause is met.
> - Why: a significantly backwards μ (a CI wholly below the null) does not literally
>   "include" it, so it would escape falsification. The pass rule is untouched, so the
>   pass clause's error rate is unchanged.

> **Gloss (pre-freeze closure, 2026-11-18, user decision — Q3):** **H2: the interval that makes a cell's sign "resolvable".** Reads "sign-resolvable
> (benefit CI excluding 0)" and the ED statement of a 95% cluster bootstrap CI.
> - The two-stage cluster bootstrap stays exactly as specified, but it supplies only the
>   **standard error**. Per arm, the variance of the bootstrap arm means is rescaled by
>   n/(n − 1). The interval is Δ̂ ± t₀.₉₇₅,df · SE, with df from Welch–Satterthwaite on the
>   per-run means. "Excludes 0" is strict.
> - Why: with 3 P runs and 5 S runs the plain percentile interval is too narrow. A cell
>   whose true benefit is 0 was called resolvable about 14–16% of the time (register
>   simulation), against the intended 5%. The hybrid gives about 4%.
> - **Correction to the sentence at RQ:446 ("cells with true |benefit| ≲ 1 pt are
>   sign-unresolvable by design"):** under this interval the unresolvable band is wider than
>   1 pt. At a per-run SD of 1.5 pts, only about half of the cells with a true 3-pt benefit
>   resolve. H2's underpowered verdict is the honest outcome when benefits are small.
>   (`04-evaluation.md` §4 carries the same correction as body text.)

> **Gloss (pre-freeze closure, 2026-11-18, user decision — Q5):** **H3 and H4: when a link fails, and how H3 is estimated.** Reads H4's "L1 fails in
> a domain (ρ < 0.4 or CI includes 0)", its mediation inequality, and H3's decomposition.
> - **L2 fails** iff ρ(trajectory, d) < 0.4 or its CI's lower bound ≤ 0 (the mirror of L1).
>   **L1** is checked for failure first, and holds iff ρ ≥ 0.7 and it has not failed;
>   otherwise it is "indeterminate".
> - The **mediation inequality** is reported as *uninformative* in a domain where
>   |ρ(μ, d)| < 0.1, because it then holds automatically. "μ consistently beats the
>   trajectory" means it does so in every informative domain, with at least 2 informative
>   domains. Sign agreement is reported alongside.
> - **"Anchor OK"** means both anchor cells' early-rank-slope CIs lie above 0. If the
>   ladder drops `b3`, the one remaining cell decides.
> - **H3** uses the expected-mean-squares random-effects estimator: σ²_B = (MS_B −
>   MS_BC)/n_D, σ²_D = (MS_D − MS_BC)/n_B, σ²_BC = MS_BC − v̄, with v̄ the mean within-cell
>   seed variance of d. A negative component is set to 0 and reported. Shares are over
>   σ²_B + σ²_D + σ²_BC. If all three are ≤ 0, H3 is "not estimable". Inference is
>   conditional on the grid's 8 (or 7) datasets.
> - **H3b** is a match iff the descending order of T_b equals the descending order of α̂_b.
>   Exact float ties count as a mismatch. "While H1 holds" means H1's pass verdict.
> - Why: without these, several H3 and H4 verdicts cannot be computed from the frozen
>   outputs, and L2's "mechanism-level null" could not be reached.

> **Gloss (pre-freeze closure, 2026-11-18, user decision — Q6):** **H5: how "μ beats every trivial control" is scored.** Reads "μ's pooled
> within-domain rank correlation exceeds that of *each* control … by ≥ 0.10" and "any control
> ties or beats μ".
> - **Δρ = ρ_μ − |ρ_control|**, because a practitioner can flip a control's sign for free.
> - **Falsified** iff, for at least one control, the one-sided 90% CI's lower bound of Δρ
>   is ≤ 0 (μ is not shown to beat it). **Pass** iff, for every control, Δρ̂ ≥ 0.10 and the
>   lower bound is > 0. Otherwise **not supported**.
> - An **undefined Spearman** inside a bootstrap replicate drops that domain for both μ and
>   that control in that replicate (a paired drop), with the domain weights renormalized.
>   If it is undefined on the full data, the domain is dropped for that control only, with
>   disclosure. The same rule applies to H1 and H4.
> - Why: a strongly inverse control (ρ = −0.6) is a threat, not a weak predictor.

> **Gloss (pre-freeze closure, 2026-11-18, executor reading of the Q6 bundle (B21) — for user confirmation at G1):** the undefined-Spearman rule for H5
> (the gloss above, "an undefined Spearman …", stays as written). A full-data undefined
> Spearman for a (domain, control) pair drops that domain **for both μ and that control**
> in that comparison (paired, like the replicate rule), with disclosure. A bootstrap
> replicate in which **no** domain is defined for a comparison is discarded. The CI uses
> the remaining replicates, and the number discarded is reported. This will fire: the data-only
> control C4 is constant (1024) in every audio cell. Why a reading and not a user decision:
> the user chose the paired drop (B21) but not these two consequences. Record: controller
> ruling R-a, `.superpowers/sdd/2026-11-09-phase1-p0-mu-freeze/docs-batch5-fix-brief.md`.

> **Gloss (pre-freeze closure, 2026-11-18, correction to two glosses above):** two label fixes. Existing glosses are left as written.
> 1. *R-a.* The gloss above headed "executor reading of the Q6 bundle (B21)" records a
>    **controller ruling (reading of the user's Q6 bundle B21) — for user confirmation at
>    G1**. The content is unchanged.
> 2. *"post-G3 scored cells".* The batch-4 gloss that says the trigger is over "the post-G3
>    scored cells" means the **post-G3 grid cells**. "Scored" is the term of the Q1 gloss
>    (a domain that is not excluded and has ≥ 6 resolvable cells), which is a different
>    set. `04-evaluation.md` has used "post-G3 grid cells" since review r1.
