# Paper Outline — The μ Pre-Flight Gauge

**Status:** skeleton written 2026-11-09, before implementation, before any GPU run.
Revised 2026-11-18 (paper-drafts fix round 1) to match `07-mu-estimator.md` D9, D12, D13 and
the gate-3 rules of `05-experiments.md` G3 and `04-evaluation.md` §7.3; still before any μ on
real data and before any GPU run.
**Binding inputs:** `research/question/research-question.md` (H1–H5, scope limits),
`research/question/experiment-design.md` (datasets, arms, matrix, statistical plan,
decision tree — source of truth), `research/question/decision-memo.md` §4 (headline
framing), `research/constraints.md` (hardware facts).
**Citation discipline:** every arXiv ID below already appears, verified, in a
`research/` file. At writing time (M7) each one is re-verified against the arXiv API.

---

## 0. Why the paper is outlined before the experiments exist

Two reasons, and they are both methodological, not clerical. First, this project's
central discipline is pre-registration: the claims are decided by thresholds frozen
before training. Writing the paper skeleton now — including what we will say under
*every* outcome branch — extends that discipline to the narrative itself. A paper whose
story is drafted only after the results are in drifts, almost involuntarily, toward the
framing the results flatter; a paper whose per-branch claims were written down in advance
cannot. Second, the outline is a design check: if some planned run fed no section and no
figure, it would be wasted compute, and if some section had no run feeding it, the matrix
would have a hole. Walking the mapping below (§3.3) confirms neither is the case.

The outline is written for the *unknown* outcome. Square-bracketed placeholders like
`[ρ_TS]` are filled at M7. Where the text must commit to a direction ("supports" vs
"falsifies"), both variants are kept until the pre-registered scorecard decides.

---

## 1. Working title options

The title must contain the token "JEPA" — the decision pipeline itself nearly missed a
direct scoop (arXiv:2610.35766) because that paper's title lacked it (decision-memo §3);
we do not inflict the same discoverability failure on our own paper. It should also
signal pre-registration, the field's scarcest credibility asset at this scale.

| # | Title | When to prefer it |
|---|---|---|
| T1 | **Does a Stability Ratio Predict When JEPA Pretraining Helps? A Pre-Registered Test of Drive-vs-Decay Beyond Its Home Regime** | Default; works for positive, mixed, and negative outcomes |
| T2 | **μ Before You Train: A Pre-Registered Cross-Domain Test of JEPA's Stability Theory as a Transplant Gauge** | Positive branch (B1) — the gauge earns the marquee |
| T3 | **When Does JEPA Pretraining Beat Training From Scratch? A Pre-Registered 3-Backbone × 8-Dataset Benefit Grid and a Theory-Based Predictor** | Grid-forward framing; strongest for mixed/underpowered branches where the grid artifact is the headline |
| T4 | **Where Drive-vs-Decay Breaks: Scoping a Quantitative JEPA Stability Theory Outside Its Home Regime** | Theory-scoping null (B3) |
| T5 | **Early Stability Is Not the Bottleneck: JEPA Collapse Dynamics Transport Across Domains but Do Not Predict Transplant Benefit** | Mechanism-level null (B4) |

Subtitle convention for all variants: the phrase "pre-registered" appears in title or
subtitle, never only in the body.

---

## 2. Abstract draft (hedged for unknown outcomes)

Placeholders in `[brackets]`; branch-dependent sentences marked ⟨B#⟩. Target ≤ 200 words.

> Joint-embedding predictive architectures (JEPAs) are transplanted into new domains at a
> rate of hundreds of papers per year, yet a 2026 wave of negative results — time series
> (arXiv:2609.31680), tabular (arXiv:2609.25541), EHR (arXiv:2610.29528) — shows the
> benefit of JEPA pretraining over training from scratch is unpredictable and
> backbone-dependent, with no settled account of domain fit. Separately, Drive-vs-Decay
> (arXiv:2610.02344) derives a quantitative theory of early JEPA training dynamics:
> a CPU-computable stability ratio μ = γ/σ governing early collapse. We pre-registered
> the bridge: μ, with its full
> pipeline frozen and timestamped before any GPU run, predicting within-domain benefit
> rank and sign across a 3-backbone × 8-dataset grid (time series, audio, tabular;
> matched compute, plateau stopping, equal tuning, frozen-probe endpoint; [N] runs,
> [T] GPU-hours on one 4 GB consumer GPU). ⟨B1⟩ μ predicted benefit rank in [k]/3
> domains (pooled ρ = [ρ], CI [..]) and sign at [a]% balanced accuracy, beating all
> trivial baselines. / ⟨B3–B5⟩ μ failed at pre-registered link [L]: [one-sentence
> localization]. In either case we release the first cross-domain controlled
> pretrain-vs-scratch benefit grid with pre-registered predictions, and a per-link
> verdict on whether the field's only dynamics theory transports.

Why hedged this way: the two fixed sentences (the gap; the design) are true under every
branch; only the results sentence swaps. The final sentence states the unconditional
deliverable, which is what makes the paper citable even on the worst branch
(`research-question.md` §5).

---

## 3. Section-by-section outline

### 3.1 Skeleton with hypothesis mapping

| § | Section | Content | Feeds from | Tests |
|---|---|---|---|---|
| 1 | Introduction | The two non-citing literatures; the bridge question; headline framing per decision-memo change 8 (external-validity test + backbone-mechanism candidate first, gauge as corollary); contributions list; outcome-branch honesty paragraph | — | — |
| 2 | Related work | (a) Theory camp: 2610.02344 and what it validated in-regime; (b) transplant negatives: 2609.31680, 2609.25541, 2610.29528, 2609.16551; (c) the instrument class: pre-training-time scores (2609.32481 — precedent; images and video, ImageNet-100 and UCF101); (d) transferability estimation (2610.17573, 2602.23916) — needs trained checkpoints, different target, one paragraph to prevent the "this is just TE" misreading; (e) controlled benefit grids: 2610.32067 (single-domain EEG) — our subsidiary claim is scoped against it | literature slices 02, 04, 06, 08 | — |
| 3 | Background: the μ theory | Pedagogical recap of drive γ vs decay σ; why μ is CPU-computable pre-training; the two published properties under test (rank tracking, factorization); the paper's third claim, that predictor scale, mask ratio and EMA are "equivalent knobs" on μ, stated as an **open question, not a property under test**: under `07-mu-estimator.md` D12 the EMA is not an input of the init-time μ, and under D13 only predictor scale moves the init-time count (the mask ratio provably cannot reach \|U\| = 0 at the D6 init); whether `research-question.md`'s "equivalent knobs on μ" still binds awaits a user ruling (07 Flag 19a); exact statement of what "external validity" demands of it | slice 04; `research-question.md` §3 | — |
| 4 | Pre-registered design | 4.1 grid (3 recipes × 8 datasets + CIFAR-100 anchor); 4.2 μ pipeline + freeze protocol (hash, timestamp, gate 1); 4.3 arms P/S/R and matching rules (plateau stopping, compute cap, tuning parity — each pinned to the failure mode it prevents: 2609.25541, 2003.08505); 4.4 endpoints (frozen probe+BN at fixed layer per 2304.03456, 2407.12210, 2610.32067; kNN secondary); 4.5 mediator logging (RankMe 2210.02885 centred+uncentred per 2610.09647; retrieval audit 2608.20516); 4.6 statistical plan (within-domain primaries, balanced sign, variance decomposition per 2103.03098, disattenuated secondary) | `experiment-design.md` §1–§8 | — |
| 5.1 | Results: the benefit grid | The 24-cell d grid itself (21 cells if gate 3 drops a tabular slot), both arms, floors, resolvability status per cell | P2–P5 + P7 | — (artifact) |
| 5.2 | Results: rank transport | Within-domain Spearman per domain + pooled hierarchical estimate vs frozen thresholds | P0 μ + §5.1 grid | **H1** |
| 5.3 | Results: sign prediction | Frozen threshold θ\*_dom in `frac_unstable` units = the per-domain median of the primary cells, from μ alone, frozen at gate 1; a cell is predicted positive iff `frac_unstable` ≥ θ\*_dom (ruled 2026-11-09 at the second checkpoint, `07-mu-estimator.md` D13; it replaces the earlier θ\* = 0 calibration on the tabular boundary plus the smoke pair, which made H2 constant); balanced accuracy over resolvable cells; a domain whose filed post-G3 predictions are all one class is excluded as untestable (outcome-blind, `04-evaluation.md` §7.3); underpowered verdict if < 12 resolvable (absolute, also after a drop) **or** if fewer than 2 domains are scored (user decision 2026-11-18) | P0 + §5.1 | **H2** |
| 5.4 | Results: the mediator chain | L1 (μ → realized early-rank slope, incl. anchor cell), L2 (trajectory → d), L3 coherence; per-link verdicts that name the branch | mediator logs from every pretraining run (P2–P6) | **H4** |
| 5.5 | Results: factorization | Variance decomposition of the d grid (backbone main / dataset main / interaction / seed); predictor-side μ factor vs fitted backbone ordering | §5.1 grid + P0 side-ablated μ | **H3** |
| 5.6 | Results: incremental value | μ vs dataset size, spectral slope, intrinsic dimension (2606.03338, 2608.23182), side-ablated μ, one-epoch diagnostic; paired-bootstrap deltas. Text explicitly separates the dataset-level controls (C1–C4, tie-limited within domains by construction; C4, the data-side-only μ, is one number per dataset, `07-mu-estimator.md` D10) from the backbone-aware side-ablation C5 (the predictor-side-only μ, the honest comparison on μ's predictor-side axis; 04-evaluation flag 7) | P0 controls + epoch-1 mediator logs + §5.1 | **H5** |
| 6 | Discussion | The realized outcome branch (§4 below) read against the decision tree; what each camp should take from it; the backbone-selection decision value (scoped per `research-question.md` §2.4) | all | — |
| 7 | Threats to validity | Mandatory section, drafted in §6 below | — | — |
| 8 | Conclusion + release | Scorecard summary; code/data/prereg release pointers | — | — |
| A | Appendix: pre-registration | The frozen document verbatim, hash, timestamps, and any gate-3 slot swaps with reasons | gate 1+3 artifacts | — |
| B | Appendix: per-cell tables | All seeds, all arms, kNN + attentive deltas, retrieval audits, Arm R floors | P7 | — |
| C | Appendix: sensitivity | Fixed-horizon re-read; disattenuated global Spearman (the demoted ≥ 0.7 gate, reported as secondary); probe-protocol details | P2–P7 | — |
| D | Appendix: reproduction | Exact manifests, hashes, configs, single-GPU instructions, measured wall-clocks vs plan (1909.03004 discipline: curves at compute actually spent) | all | — |

### 3.2 Why this structure

The results sections are ordered **grid → H1 → H2 → H4 → H3 → H5**, not H1…H5. The grid
comes first because it is the unconditional artifact every later section indexes into.
H4 (mediators) sits immediately after the two confirmatory hypotheses because its
per-link verdict is what *interprets* any H1/H2 failure — a reader who just saw a null in
§5.2 must not wait four sections to learn which link broke. H3 and H5 close because they
qualify the headline rather than decide it (H3: is the mechanism the claimed
factorization; H5: is the a-priori theory or merely the realized diagnostics doing the
work).

### 3.3 Experiment → section → figure map

```mermaid
flowchart LR
    accTitle: Mapping from experiment phases to paper sections and figures
    accDescr: Phase P0 mu computation feeds the rank, sign, factorization and baselines sections. Grid phases P2 through P5 feed the benefit grid section. Mediator logs feed the mediator chain section. Pilot and anchor phases feed the smoke-test and anchor-context figure. Each results section drives one main figure.

    P0["P0 μ pipeline (CPU)<br/>37-row pool, 77 predictions + controls"]
    P1["P1 pilot + smoke test"]
    GRID["P2–P5 grid arms P/S/R<br/>+ P7 probes"]
    MED["Mediator logs<br/>(SVDs, every pretraining run)"]
    P6["P6 CIFAR-100 anchor"]

    S51["§5.1 grid → F2"]
    S52["§5.2 H1 rank → F3"]
    S53["§5.3 H2 sign → F4"]
    S54["§5.4 H4 chain → F5"]
    S55["§5.5 H3 factorization → F6"]
    S56["§5.6 H5 baselines → F7"]
    S8["§4 + App. A/C/D<br/>→ F1, F8"]

    P0 --> S52 & S53 & S55 & S56
    GRID --> S51
    S51 --> S52 & S53 & S55
    MED --> S54 & S56
    P1 --> S8
    P6 --> S54
    P6 --> S8

    classDef cpu fill:#dbeafe,stroke:#2563eb,color:#1e3a5f
    classDef gpu fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef sec fill:#fef9c3,stroke:#ca8a04,color:#713f12
    class P0 cpu
    class P1,GRID,MED,P6 gpu
    class S51,S52,S53,S54,S55,S56,S8 sec
```

Every phase in `experiment-design.md` §6 feeds at least one section; every results
section is fed by at least one phase. No orphan runs, no empty sections.

---

## 4. Target claims under each outcome branch

These are the claims the paper is **allowed** to make per branch of the decision tree
(`experiment-design.md` §9), written before the data exist. Claims not listed for the
realized branch are not made — this table is the narrative pre-registration.

### B1 — Full positive (L1+L2 hold, H1+H2 pass, H5 passes)

- **Lead claim:** Drive-vs-Decay's μ transports outside its home regime: it predicts
  within-domain rank and sign of JEPA transplant benefit under pre-registration.
- First pre-training-time domain-fit predictor for JEPA transplants; first candidate
  mechanism confirmed consistent with 2609.31680's backbone-dependence (via H3).
- Corollary, explicitly scoped: a zero-GPU backbone go/no-go gauge *for small-scale
  transplants* (never framed as large-scale compute savings).
- Optional: spend ≤ 10 h of reserve on the pre-registered 2-dataset held-out confirmation
  before claiming the gauge. Title T2 or T1.

### B2 — Honest demotion (H1/H2 pass, H5 fails: one-epoch diagnostic ties μ)

- **Lead claim:** early collapse diagnostics predict transplant benefit; the a-priori
  theory adds nothing over one epoch of training.
- The mediator chain is the headline result; the "before any training" gauge is
  explicitly retracted as a selling point (pre-committed by decision-memo change 8).
- Claim forbidden: any "zero-GPU gauge" framing. Title T1 with reworked subtitle.

### B3 — Theory-scoping null (L1 fails in ≥ 1 domain)

- **Lead claim:** the init-time μ, as estimated here, does not transport to [domain(s)]:
  it fails to rank realized early collapse there. The claim is scoped by
  `07-mu-estimator.md` D9. The source paper validates the init-time quantity on tabular
  data only and calls it null on images, so a failure is as consistent with "the init-time
  estimator is the wrong instrument there" as with "the theory does not transport there",
  and the paper says both.
- The CIFAR-100 anchor does **not** show that the failure lies in the domain rather than
  in our implementation. The anchor is the image setting of the source paper's I-JEPA
  experiments, reported as context. The P1 init-gain smoke pair (D13) is a sanity check:
  its collapse side sits at g ≥ 10, more than 15× the paper's equilibrium s_max, the
  predictor re-equilibrates in training, and the paper's published boundary is tabular
  (Fig. 4), so the pair does not reproduce it. Evidence that the code implements the
  specification comes from elsewhere: the oracle comparison against the released code
  (07 D14, §5.1) and the clean-room re-implementations (`docs/audits/`, 2026-11-18).
- First scoping result for 2610.02344; a validity map its follow-ups must engage.
- The benefit grid is released as a standalone artifact. Title T4.

### B4 — Mechanism-level null (L1 holds everywhere, L2 fails)

- **Lead claim:** early-phase stability is real and μ-predictable off-domain, but it is
  **not** the bottleneck for transplant benefit — eliminating the leading candidate
  mechanism for the backbone-dependence puzzle (2609.31680).
- Strongest both-camps citation profile of the nulls. Title T5.

### B5 — Structural negative (H3: interaction-dominated grid)

- **Lead claim:** the benefit grid is backbone × dataset interaction-dominated, which a
  factorized μ is structurally incapable of predicting — a failure the theory's own
  factorization property makes precise.
- The backbone puzzle needs an interaction-capable account; factorized theories are ruled
  out as its mechanism. Reported alongside whatever H1/H2 showed.

### B6 — Mixed / scoped validity (e.g., tabular sign-unresolvable)

- **Lead claim:** a validity map — μ predicts in [domains], is noise-limited in
  [domain] — with the variance decomposition reading.
- Tabular contributes to sign/mediator analyses only; this was a disclosed residual risk
  (decision-memo §6, risk 1), reported as such, never spun. Title T3.

### B7 — H2 underpowered (< 12 of 24 cells sign-resolvable — of 21 after a gate-3 tabular drop — or < 2 scored domains)

- H2 is declared underpowered, verbatim per its falsification clause; no sign-accuracy
  claim of any kind. Either trigger suffices: fewer than 12 sign-resolvable cells (an
  absolute count, unchanged after a drop), or fewer than 2 domains scored after the edge
  rule and the outcome-blind one-sided exclusion (user decision 2026-11-18;
  `04-evaluation.md` §7.3). The second trigger is reported with the number of scored
  domains and the name and reason of each excluded one. H1 (rank) and H4 (chain) carry whatever they earned. The paper says
  the power design (test n ≥ 1000, 5 scratch seeds) was insufficient against realized
  seed noise, and reports realized SEs against the planned 0.9–1.5 pt envelope.

**Universal claims (every branch):** the first *cross-domain* controlled
pretrain-vs-scratch benefit grid with pre-registered predictions (scoped against the
single-domain EEG precedent 2610.32067); full release of grid, mediator logs, μ pipeline,
and pre-registration; all numbers one-GPU-type, ≥ 3 seeds, no seed dropped (2109.08203).

**Universal non-claims (every branch, from `research-question.md` §6):** nothing about
ImageNet/video/robotics-scale transplants; nothing beyond EMA-teacher I-JEPA-class
training (2301.08243 via the EB-JEPA stack 2602.03604 — not SIGReg/LeJEPA 2511.08544);
nothing beyond frozen-probe benefit; no fine-tuning claims; and no cross-dataset ranking claims (2609.16551 shows
method rankings reversing between two evaluation datasets under one frozen-probe protocol); no planning/world-model claims.

---

## 5. Figure plan

Eight main figures + appendix material. Every figure names the runs that feed it; a
figure whose feeding runs are incomplete is drafted with pilot/partial data and flagged.
Style: colorblind-safe, one visual system across all figures, readable grayscale.

| Fig | Shows | Type | Fed by | Section |
|---|---|---|---|---|
| F1 | The design in one picture: μ pipeline (CPU, frozen) → three-link mediator chain → benefit endpoint; gate timeline along the bottom (freeze before first GPU run) | Schematic (no data) | — | §1 |
| F2 | **The benefit grid:** 3 × 8 heatmap (3 × 7 after a gate-3 tabular drop) of effect size d (probe acc P − S in pooled-SD units), per-cell CI glyph, sign-resolvable cells outlined, Arm R floor inset per domain | Annotated heatmap | P2–P5 arms P (3 seeds) + S (5 seeds), P7 probes (3 probe seeds) | §5.1 |
| F3 | **H1:** unstable-mode count vs d, one panel per domain (n = 9/6/9; 9/6/6 after a gate-3 tabular drop), within-domain Spearman + CI per panel, pooled hierarchical estimate as a summary band | 3-panel scatter | P0 μ values + F2 grid | §5.2 |
| F4 | **H2:** benefit sign vs frozen μ threshold — per-domain dot strip of resolvable cells ordered by μ, threshold line, balanced-accuracy + CI annotation; unresolvable cells greyed, counted; a domain excluded as untestable after G3 is shown with no score and labelled | Ordered dot strip | P0 + F2 + the per-domain median θ\*_dom, one threshold line per domain (`07-mu-estimator.md` D13) | §5.3 |
| F5 | **H4:** the chain — (a) L1: μ vs realized early-rank slope, anchor cell highlighted as context (not a code-validity check: the source paper calls the init-time quantity null on images, `07-mu-estimator.md` D9); (b) L2: realized trajectory vs d; (c) per-link verdict table rendered as traffic-light strip per domain | 2 scatters + verdict strip | Mediator SVD logs from every pretraining run (P2–P6: RankMe centred+uncentred @ ¼-epoch cadence), F2 | §5.4 |
| F6 | **H3:** stacked variance shares of the d grid (backbone main / dataset main / interaction / seed error) with bootstrap CIs, one bar per domain + pooled; side panel: predictor-side μ factor ordering vs fitted backbone main-effect ordering (3 ranks, match/mismatch) | Stacked bars + rank-match panel | F2 grid with seed replicates; P0 side-ablated μ | §5.5 |
| F7 | **H5:** forest plot of paired-bootstrap Δρ (μ minus each control: dataset size, spectral-decay slope, intrinsic dimension, data-side-only μ, predictor-side-only μ, one-epoch rank slope), one-sided 90% CIs, the ≥ 0.10 pre-registered margin as a reference line | Forest plot | P0 controls (CPU) + epoch-1 slopes from mediator logs + F2 | §5.6 |
| F8 | **Anchor + smoke test:** CIFAR-100 μ smoke test — rank trajectories for the predictor init-gain pair `-mulo`/`-muhi` that straddles the \|U\| = 0 boundary (`07-mu-estimator.md` D13), labelled as a sanity check and not a reproduction of the paper's tabular boundary (Fig. 4), with D13's limits in the caption (collapse side at g ≥ 10, re-equilibration); plus anchor-cell grid results (B1, B3) | Trajectory plot + mini-grid | P1 run #2 (2 configs), P6 (6 runs) | §4 / App. C |
| A-figs | Robustness: plateau vs fixed-horizon sensitivity re-read; linear-probe vs kNN rank agreement; disattenuated global Spearman vs raw (the demoted gate); retrieval audit (MRR vs a permutation null) outcomes per cell; realized vs planned wall-clock per phase | Small multiples | P2–P7 logs; `experiment-design.md` §6 plan column | App. B–D |

**Why 8:** F2 is the artifact, F3–F7 are one-per-hypothesis (a reader can audit the
scorecard visually), F1 carries the credibility load a small-compute paper needs most, "the
design was frozen first". F8 carries the smoke-test sanity check and the anchor context,
with their limits stated; it does not claim that our μ code reproduces the theory's home
regime (`07-mu-estimator.md` D9, D13). The evidence that the code implements its
specification is the oracle comparison and the clean-room audits, reported in App. D.
Under null branches the same figures work: F5's verdict strip *is* the
localization result, and F3/F4 showing flat clouds are the evidence, not an embarrassment.

---

## 6. Venue notes

- **Primary: arXiv cs.LG.** Optional cross-list: stat.ML (pre-registered design,
  variance decomposition, disattenuation are methodological contributions in their own
  right). Keep eess/domain cross-lists off: the paper's audience is the ML methods
  community, not the application communities of the individual datasets.
- **Who this speaks to** (the three constituencies from decision-memo §2, plus one):
  1. **The theory camp** — 2610.02344 and its follow-ups: first external-validity
     evidence, whichever direction it points.
  2. **The transplant camps** — time series (2609.31680), tabular (2609.25541,
     2410.05016), audio, and the ~620-hit X-JEPA genre: a benefit grid at their native
     scale and (branch-dependent) a pre-flight gauge or a named dead end.
  3. **The evaluation/metrics-crisis line** — 2610.19375, 2608.20516, 2210.02885,
     2610.09647: the mediator-chain instrumentation and the H5 "one-epoch diagnostic"
     comparison live in their conversation.
  4. **Small-compute methodology** — the pre-registered, tuning-parity, multi-seed,
     budget-conditional reporting pattern (2003.08505, 2103.03098, 1909.03004) has no
     prior JEPA instantiation; this paper is one.
- **Timing:** the gate-1 timestamp is the priority claim; submission should follow M6
  promptly. The gate-4 scoop re-sweep (review 1's q1–q8) is re-run at submission time and
  the related-work section updated against anything new — this field produced ~530 papers
  in the 12 months before this outline.
- **Discoverability:** title contains "JEPA" (see §1); abstract contains "pre-registered",
  "time series", "audio", "tabular" — the query tokens both camps actually search.

---

## 7. Threats to validity (mandatory paper section — draft)

This section ships in the paper essentially as written here; drafting it before the
results exist is deliberate (it cannot be softened later to protect a finding). Sources:
`research-question.md` §6, `experiment-design.md` §7, decision-memo §6.

1. **No upward extrapolation.** Everything is validated where pretraining costs hours.
   The regimes where a go/no-go gauge would save serious compute (video, robotics,
   ImageNet-scale) are exactly the regimes this hardware cannot test. The gauge's decision
   value is framed as *backbone selection at small scale*, never compute savings.
2. **One JEPA instantiation.** EMA-teacher masked-latent JEPA only (2301.08243 /
   2602.03604). Whether μ-like quantities govern teacher-free (SIGReg/LeJEPA, 2511.08544)
   dynamics is untested here and stated as future work — mirroring 2609.31680's own
   single-instantiation limitation.
3. **Probe-scoped benefit.** "Benefit" always means frozen-linear-probe benefit at a
   pre-registered fixed layer (+BN). Rankings can depend on the endpoint and on the
   evaluation set: under one fixed frozen-probe protocol, 2609.16551 saw the method ranking
   reverse between two lung-ultrasound datasets. kNN and one attentive-probe delta per domain bound, but do not remove,
   endpoint dependence (2506.10178).
4. **Statistical reach: n = 24 cells, or 21 after a gate-3 tabular drop** (9/6/6 per
   domain). The hypotheses' absolute thresholds are kept after a drop (user-confirmed): H2's
   underpowered count stays 12, θ\*_dom is not recomputed, a domain whose filed post-G3
   predictions are all one class is excluded as untestable, and H2 needs at least 2 scored
   domains (`04-evaluation.md` §7.3). Global cross-domain correlations are
   attenuation-fragile at this n (a true ρ = 0.8 reads as ~0.66–0.72), hence within-domain
   primaries and a demoted, disattenuation-accompanied global gate. Cells with true
   |benefit| ≲ 1 pt are sign-unresolvable *by design*; H2's resolvability rule reports
   this rather than hiding it.
5. **Tabular may be noise-limited.** Published tabular spreads are ~1 pt and
   flat-negative (2609.25541); the domain may contribute only to sign and mediator
   analyses. Disclosed as an accepted residual risk before any run.
6. **Backbone/predictor entanglement.** Three pinned recipes cannot separate encoder
   architecture from predictor parametrization within a family — and predictor width
   alone can reverse small-scale orderings (2610.32562). Side-ablated μ controls
   partially address this; the full factorial is future work. Two recipe-level
   consequences are stated outright (red-team additions): (a) "backbone family" bundles
   the **masking interface** with the architecture — B1 processes visible tokens only
   (canonical I-JEPA) while B2/B3 must mask-fill, an architecturally forced asymmetry
   (`01-model.md` §4.3); (b) B2's tabular variant convolves over an arbitrary feature
   order (pinned: numeric columns, then categorical, each in dataset-manifest order), an inductive bias chosen for recipe
   uniformity, not plausibility.
7. **Convention and hardware fragility.** Identical configs can differ by up to 4 probe
   points across GPU types (2609.32481); small-scale rankings are convention-fragile
   (2608.10145). All numbers are single-GPU-type numbers and say so; the four known
   fragility channels (stopping rule, probe layer, endpoint type, dataset conventions)
   are each pinned in the pre-registration.
8. **Researcher degrees of freedom.** The μ pipeline (tokenizer, mask, aggregation) is
   itself tunable — which is precisely why it is frozen, hashed, and timestamped before
   the first GPU run, with secondaries pre-listed and never promoted. Any post-hoc
   reading appears only in an explicitly-labeled exploratory subsection.
9. **Selection effects we cannot fully exclude.** Dataset slots were chosen for test-set
   power and cost, not randomly from the UCR/UEA/OpenML universes; claims are about these
   8 datasets, with the slot-selection rules and pre-listed alternates published in the
   pre-registration appendix.
10. **Monitoring metrics are themselves contested.** Effective-rank metrics can misread
    degradation (2610.09647) and probe+rank can jointly read healthy on empty
    representations (2608.20516) — so rank is used two-sided and only as a *mediator*,
    never an endpoint, and every primary (plateau) checkpoint passes a retrieval audit (MRR against a permutation null).

---

## Flags for red-team

**Resolved 2026-11-09 — adjudications in `docs/architecture/99-redteam-report.md`
(§Flag resolutions): flag 1 — confirmed, decision-memo §2 now carries the 24-cell gloss
and the paper says "24-cell grid" throughout (2026-11-18: "24-cell" names the planned
grid; wherever a count, power statement or caption depends on it, the paper also states the
gate-3 branch, 21 cells after a tabular drop, per `05-experiments.md` G3); flag 2 — ruling: keep 8 main figures, no
appendix panel promoted (the plateau-vs-fixed-horizon panel stays the designated
promotion candidate if a later pass disagrees); flag 3 — confirmed: arXiv cs.LG
(+ optional stat.ML cross-list) only, no venue speculation.**

1. **Same "72-cell" inconsistency as flagged in `docs/00-PROJECT.md`:**
   decision-memo §2 says "72-cell … benefit grid"; this outline follows the binding
   24-cell definition (3 backbones × 8 datasets; 72 is the pretraining-run count). The
   paper must say "24-cell grid" throughout.
2. **Figure count vs task framing:** the workflow task asked for 6–9 figures; this plan
   fixes 8 main figures and pushes robustness panels to appendices. If a red-team pass
   prefers some appendix panel promoted (most likely candidate: the
   plateau-vs-fixed-horizon sensitivity, given 2609.25541's centrality to the matching
   argument), F8 and that panel can merge without breaking the one-figure-per-hypothesis
   mapping.
3. **Venue section deliberately names no conference/workshop targets:** the binding docs
   specify arXiv cs.LG only; naming specific 2027 venues would be speculation the repo's
   citation/verification discipline cannot back. If the user wants a conference plan, it
   should be a separate, dated decision.

4. **Uniqueness claims removed (2026-11-30, from the Introduction draft's review).** The §1
   T4 title and the §2 abstract draft called Drive-vs-Decay "the field's only quantitative
   JEPA (training-)dynamics theory", said "no theory of domain fit" exists, and said the two
   literatures "do not cite each other". The drafts now say "a quantitative theory of early
   JEPA training dynamics" and "no settled account of domain fit", and drop the third claim.
   - *Why:* our own related work cites a deep-linear JEPA dynamics analysis
     [arXiv:2407.03475]. Domain-fit accounts exist [arXiv:2603.22649; arXiv:2609.35473].
     Nobody checked the full reference lists for the "do not cite" claim.
   - *Scope:* the framing's substance (decision-memo change 8, binding) is unchanged: an
     external-validity test of Drive-vs-Decay outside its home regime, plus a candidate
     mechanism for the backbone puzzle. Only the unsupported words "only" and "first" go.
   - `research/` keeps the original wording as the dated record. `00-PROJECT.md` §1 was
     corrected the same way.
