# Paper Outline — The μ Pre-Flight Gauge

**Status:** skeleton written 2026-11-09, before implementation, before any GPU run.
Revised 2026-11-18 (paper-drafts fix round 1) to match `07-mu-estimator.md` D9, D12, D13 and
the gate-3 rules of `05-experiments.md` G3 and `04-evaluation.md` §7.3; still before any μ on
real data and before any GPU run.
Revised 2026-11-30 (wave 3, framing pass): §2 and §4 re-derived from the verdict code's flat tree
(`docs/paper/branch-map-v2.md`), review r2's outline items applied (X2, F1, F3–F5, O1, O2, W1, W2,
W4, W7, W9), during P4, before any final result; the reviser read no interim report and no result
value. Revised again the same day, still before any final result, to apply the investigator's
pre-result rulings (`pre-result-rulings-2026-11-30.md`): title T1 only (§1), and the gauge only
under B1 with the chain held and the held-out confirmation passed (§4; Flag 6).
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

## 1. Title

**The title is T1, under every outcome** (the investigator's ruling 1 of 2026-11-30, given before
any final result; `pre-result-rulings-2026-11-30.md`):

> **Does a Stability Ratio Predict When JEPA Pretraining Helps? A Pre-Registered Test of
> Drive-vs-Decay Beyond Its Home Regime**

Why this title, and why only one:

- **It contains "JEPA".** The decision pipeline itself nearly missed a direct scoop
  (arXiv:2610.35766) because that paper's title lacked the token (decision-memo §3); we do not
  inflict the same discoverability failure on our own paper.
- **It signals pre-registration** in the title itself, the field's scarcest credibility asset at
  this scale.
- **It is a question, so it is true under every outcome.** A positive, a mixed and a null result
  all answer it.
- **It was fixed before the verdicts.** The earlier outline offered one title per framing (T3 for
  the grid-forward framings, T4 for a scoping null, T5 for a mechanism-level null). Choosing among
  them after P7 would have been one more outcome-dependent choice, so the ruling's single title
  retires them.
- **T2 is rejected** ("μ Before You Train: … as a Transplant Gauge"). At our initialisation |U|
  orders cells as their mode dimension does (§4, the dimension fact), so a gauge marquee would
  overstate what any outcome of this grid can show.

---

## 2. Abstract draft (hedged for unknown outcomes)

Placeholders in `[brackets]`; framing-dependent sentences marked ⟨B#⟩ (the framings of §4).
Target ≤ 200 words. The full per-framing text is `drafts/abstract.md`.

> Joint-embedding predictive architectures (JEPAs) are transplanted into new domains at a
> rate of hundreds of papers per year, yet a 2026 wave of studies finds JEPA's benefit
> unstable across backbones (time series, arXiv:2609.31680) and below that of other
> pretraining objectives (tabular, arXiv:2609.25541; EHR, arXiv:2610.29528), with no
> settled account of domain fit. Separately, Drive-vs-Decay (arXiv:2610.02344) derives a
> quantitative theory of early JEPA training dynamics: a CPU-computable stability ratio
> μ = γ/σ governing early collapse. We pre-registered the bridge: μ, with its full pipeline
> frozen and timestamped before any GPU run, predicting the within-domain rank (by the
> unstable-mode count |U|) and sign (by the unstable fraction f) of JEPA's benefit over
> training from scratch across a 3-backbone × 8-dataset grid (time series, audio, tabular;
> matched compute, plateau stopping, equal tuning, frozen-probe endpoint; [N] runs, [T]
> GPU-hours on one 4 GB consumer GPU). Confirmatory results: H1 (rank) [passed / was not
> supported / was falsified]; H2 (sign) [passed / was not supported / was falsified / was
> declared underpowered]. ⟨if H1 passed⟩ At our initialisation |U| orders cells as their mode
> dimension does, a fact fixed before any result, so the rank result cannot show stability
> content beyond dimension. ⟨B1⟩ |U| also beat six pre-registered controls by the
> pre-registered margin. / ⟨B2⟩ |U| did not beat [controls] by the pre-registered margin,
> so its value beyond them is not established. / ⟨B6⟩ The results are mixed: [one
> sentence]. ⟨chain⟩ [One sentence: where the mediator chain held, and where it failed or
> stayed open.] In every case we release, to our knowledge, the first cross-domain
> controlled pretrain-vs-scratch benefit grid with pre-registered predictions, and a
> per-link verdict on whether Drive-vs-Decay's theory transports.

Why hedged this way:

- **True under every framing.** The two fixed opening sentences (the gap; the design) hold under
  every framing.
- **The confirmatory sentence is fixed too.** It states H1 and H2 pass or fail in every framing, as
  the prereg requires: "both results are stated pass or fail in the abstract" (pr:1933-1934; r2 F1).
- **Positive only if both pass.** The positive framing is conditional on both confirmatory
  hypotheses passing (pr:1943). Otherwise the results sentence says "mixed", and secondaries come
  after.
- **The two statistics are named apart** (|U| for rank, f for sign; r2 W2).
- **The comparator is scoped (r2 O1).** "Over training from scratch" is attached only to this
  paper's target. The cited wave compares JEPA with other objectives as often as with scratch.
- **The deliverable sentence holds under every framing.** It states the unconditional deliverable,
  which is what makes the paper citable even on the worst framing (`research-question.md` §5). Its
  priority claim carries "to our knowledge" (r2 X2).

---

## 3. Section-by-section outline

### 3.1 Skeleton with hypothesis mapping

| § | Section | Content | Feeds from | Tests |
|---|---|---|---|---|
| 1 | Introduction | The two literatures (theory and transplants); the bridge question; headline framing per decision-memo change 8 (external-validity test + backbone-mechanism candidate first; a gauge only as a corollary under B1 with the chain held and the held-out confirmation passed, §4); contributions list; outcome-branch honesty paragraph | — | — |
| 2 | Related work | (a) Theory camp: 2610.02344 and what it validated in-regime; (b) transplant negatives: 2609.31680, 2609.25541, 2610.29528, 2609.16551; (c) the instrument class: pre-training-time scores (2609.32481 — precedent; images and video, ImageNet-100 and UCF101); (d) transferability estimation (2610.17573, 2602.23916) — needs trained checkpoints, different target, one paragraph to prevent the "this is just TE" misreading; (e) controlled benefit grids: 2610.32067 (single-domain EEG) — our subsidiary claim is scoped against it | literature slices 02, 04, 06, 08 | — |
| 3 | Background: the μ theory | Pedagogical recap of drive γ vs decay σ; why μ is CPU-computable pre-training; the two published properties under test (rank tracking, factorization); the research question's paraphrase that predictor scale, mask ratio and EMA are "equivalent knobs" on μ (the source's abstract calls them "distinct mechanisms for shifting μ"), stated as **not a property under test**: under `07-mu-estimator.md` D12 the EMA is not an input of the init-time μ, and only mask ratio and predictor scale move the init-time count (the mask ratio cannot reach \|U\| = 0 at the D6 init); the gloss (closure A57) was confirmed on 2026-11-19 under delegation (Methods §4.7.6; ledger Entry 7); exact statement of what "external validity" demands of it | slice 04; `research-question.md` §3 | — |
| 4 | Pre-registered design | 4.1 grid (3 recipes × 8 datasets + CIFAR-100 anchor); 4.2 μ pipeline + freeze protocol (hash, timestamp, gate 1); 4.3 arms P/S/R and matching rules (plateau stopping, compute cap, tuning parity — each pinned to the failure mode it prevents: 2609.25541, 2003.08505); 4.4 endpoints (frozen probe+BN at fixed layer per 2304.03456, 2407.12210, 2610.32067; kNN secondary); 4.5 mediator logging (RankMe 2210.02885 centred+uncentred per 2610.09647; retrieval audit 2608.20516); 4.6 statistical plan (within-domain primaries, balanced sign, variance decomposition per 2103.03098, disattenuated secondary) | `experiment-design.md` §1–§8 | — |
| 5.1 | Results: the benefit grid | The 24-cell d grid itself (21 cells if gate 3 drops a tabular slot), both arms, floors, resolvability status per cell | P2–P5 + P7 | — (artifact) |
| 5.2 | Results: rank transport | Within-domain Spearman per domain + pooled hierarchical estimate vs frozen thresholds | P0 μ + §5.1 grid | **H1** |
| 5.3 | Results: sign prediction | Frozen threshold θ\*_dom in `frac_unstable` units = the per-domain median of the primary cells, from μ alone, frozen at gate 1; a cell is predicted positive iff `frac_unstable` ≥ θ\*_dom (ruled 2026-11-09 at the second checkpoint, `07-mu-estimator.md` D13; it replaces the earlier θ\* = 0 calibration on the tabular boundary plus the smoke pair, which made H2 constant); balanced accuracy over resolvable cells; a domain whose filed post-G3 predictions are all one class is excluded as untestable (outcome-blind, `04-evaluation.md` §7.3); underpowered verdict if < 12 resolvable (absolute, also after a drop) **or** if fewer than 2 domains are scored (user decision 2026-11-18) | P0 + §5.1 | **H2** |
| 5.4 | Results: the mediator chain | L1 (\|U\| → realized early-rank slope, incl. anchor cell), L2 (trajectory → d), mediation; per-link, per-domain verdicts that name the chain clause (B3, B4, B0 or held; §4) | mediator logs from every pretraining run (P2–P6) | **H4** |
| 5.5 | Results: factorization | Variance decomposition of the d grid (backbone main / dataset main / interaction / seed); the predictor-side scalar T_b's backbone ordering vs the fitted backbone ordering (H3b reads T_b, not \|U\| or f) | §5.1 grid + P0 side-ablated μ | **H3** |
| 5.6 | Results: incremental value | \|U\| vs dataset size, spectral slope, intrinsic dimension (2606.03338, 2608.23182), side-ablated μ, one-epoch diagnostic; paired-bootstrap deltas. Text explicitly separates the dataset-level controls (controls C1–C4, tie-limited within domains by construction; C4, the data-side-only μ, is one number per dataset, `07-mu-estimator.md` D10) from the backbone-aware side-ablation, control C5 (the predictor-side-only μ, the honest comparison on μ's predictor-side axis; 04-evaluation flag 7) | P0 controls + epoch-1 mediator logs + §5.1 | **H5** |
| 6 | Discussion | The realized framings (§4 below) read against the flat decision tree; what each camp should take from it; the backbone-selection decision value (scoped per `research-question.md` §2.4) | all | — |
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

These are the claims the paper is **allowed** to make under each framing. They were written
before the data exist. Claims not listed for the realised framings are not made: this section is
the narrative pre-registration.

**Revised 2026-11-30 (wave 3), from the code.** The B1–B7 of 2026-11-18 followed the sequential
tree of `experiment-design.md` §9. The scorecard instead evaluates the flat tree of 05 §8.1
(RD-B10): six independent rows, every row that holds printed. Some reachable outcomes had no
branch (the abstract/discussion/conclusion report's U1–U8), and some branch names promised more
than their trigger (r2 F2, F3). The framings below are re-derived from the verdict code at
`5b64eab`. `docs/paper/branch-map-v2.md` gives:

- each framing's exact trigger as code conditions, and the tree rows it co-occurs with;
- the pre-registered text that licenses its wording;
- a coverage check showing that every combination the code can produce lands in exactly one
  framing per layer.

This revision was made after the P2 and P3 interim reports existed. Its author read none of them
and no result value. It changes framings, not thresholds: every verdict is still decided by the
frozen rules.

**How a realised outcome reads.** The verdicts are orthogonal, so the framings come in four
layers. Each layer is a partition, and a realised outcome picks exactly one framing in each:

- **A, the headline:** B1, B2 or B6, which is exactly the code's row 3, 4 or 5;
- **B, sign testability:** B7, or no text;
- **C, the chain:** one clause per domain, B3, B4, B0 or "held";
- **D, factorisation:** B9, B5 or B8.

The paper's results statement is the confirmatory sentence, then the headline, then B7 if it
applies, then the chain clauses, then the H3 framing. Every framing's text is written to stand
beside every framing of the other layers.

**Labels.** `build.py` reads one-digit labels. B1–B7 keep their numbers where the framing
survives, and B0, B8 and B9 are new. A variant inside a framing is a conditional marker,
`<!-- B#, if … -->`. In paper prose, B1, B2 and B3 are the backbones, never branches.

```mermaid
flowchart TB
    accTitle: The four layers of outcome framings
    accDescr: The confirmatory sentence comes first. Layer A picks one headline from B1, B2 and B6, which correspond to the code's tree rows 3, 4 and 5. Layer B adds B7 only when H2 is underpowered. Layer C adds one chain clause per domain: B3 for a scoping null, B4 for a mechanism-level null, B0 when the chain is open, or a held clause. Layer D adds one H3 framing: B9 for a pass, B5 for an interaction-dominated grid, or B8 otherwise.

    CS["Confirmatory sentence<br/>H1 verdict (|U|); H2 verdict (f)"]
    subgraph A["Layer A · headline (exactly one)"]
        B1["B1 · positive confirmatory<br/>row 3: H1 ∧ H2 ∧ H5 pass"]
        B2["B2 · incremental value not established<br/>row 4: H1 ∧ H2 pass, H5 ≠ pass"]
        B6["B6 · mixed<br/>row 5: not both pass"]
    end
    subgraph B["Layer B · sign testability"]
        B7["B7 · H2 underpowered<br/>(only beside B6)"]
    end
    subgraph C["Layer C · chain (one clause per domain)"]
        B3["B3 · L1 fails<br/>(row 1 iff anchor OK)"]
        B4["B4 · L1 holds, L2 fails<br/>(row 2)"]
        B0["B0 · chain open"]
        HE["held"]
    end
    subgraph D["Layer D · factorisation (exactly one)"]
        B9["B9 · H3 pass"]
        B5["B5 · interaction-dominated<br/>(row 6)"]
        B8["B8 · H3 otherwise"]
    end
    CS --> A --> B --> C --> D
```

### Sentences every framing carries

- **The confirmatory sentence (r2 F1; pr:1933-1934, 1943-1944).** "Confirmatory results: H1, the
  within-domain rank of benefit by the unstable-mode count |U|, [passed / was not supported / was
  falsified]; H2, the benefit sign from the unstable fraction f, [passed / was not supported / was
  falsified / was declared underpowered]." It comes first in every results statement, abstract
  included. A positive result is claimed only if both pass. Otherwise the statement says "mixed".
- **The statistics are named apart (r2 W2, ruling).** |U| = `unstable_count` in every H1, H4 and H5
  sentence. f = `frac_unstable` = |U| / (n_data · n_pred) in every H2 sentence. T_b, μ's
  predictor-side scalar, in every H3b sentence. "μ" alone names the theory's quantity, never a
  tested statistic. Within domains, Spearman(|U|, f) on the filed primary rows is 0.220 (time
  series), −0.429 (audio) and 0.767 (tabular), a P0 fact.
- **Dimension (r2 W1, ruling).** Wherever an H5 pass is reported or relied on: "A product of the two
  dimension counts could beat each one alone, so an H5 pass against controls C4 and C5 does not
  separate stability from dimension." The dimension reading applies in every domain.
- **The dimension fact (P0, established 2026-11-30, before any result; `exploratory-plan.md` §3;
  coordinator ruling).** Within every domain, |U| and the mode dimension n_data · n_pred order no
  pair of cells oppositely; |U| only breaks the dimension's ties. On the complete grid, exploratory
  analysis E1, which compares |U| with n_data · n_pred under H5's rules, therefore cannot reach its
  0.10 margin without exact ties in benefit (largest Δρ̂ 0.096).
  - Every positive statement about H1 reads: "μ's count, which at our initialisation orders cells
    as their mode dimension does, ranks benefit".
  - No framing claims or implies that |U| shows stability content beyond dimension, and an H5
    pass does not change that.
  - f = |U| / (n_data · n_pred) divides the dimension out, so H2's statistic is, hedged, the one
    that is not a dimension proxy by construction.
- **Factorisation (r2 W4, ruling).** Wherever the count's additivity is used: "Our filed counts are,
  to within 0.2 % of their variance, additive in log across dataset and backbone (§4.2.4), so they
  cannot follow a benefit grid dominated by interactions. The count in general can, so this is a
  property of our initialisation, not of the theory."
- **Priority (r2 X2).** No "only". Every surviving "first" carries "to our knowledge" and is tied
  to the gate-4 scoop sweep re-run at submission.
- **Label hygiene.** Paper text writes "control C1" … "control C6", "threat C1", and "exploratory
  analysis E1" … "E4", never a bare Cn or En: the threats section uses C1–C7 and E1–E4 for its own
  items.

### Layer A — the headline

#### B1 — Positive confirmatory result (row 3: H1, H2 and H5 pass)

- **Lead claim:** μ's count |U|, which at our initialisation orders cells as their mode dimension
  does, ranked JEPA's benefit over training from scratch within domains (H1). f, which divides that
  dimension out, predicted its sign (H2). |U| beat each of the six pre-registered controls by the
  margin (H5), under pre-registration. The dimension sentence and the dimension fact follow, then
  exploratory analysis E1, as computed.
- **B1, if the chain held** (every domain: L1 holds, L2 holds, mediation holds or is
  uninformative):
  - The theory's count, estimated at initialisation, predicted benefit in our grid along the route
    the theory names. The count that starts the route orders cells as their mode dimension does.
  - **The held-out confirmation runs first** (ruling 3, committed 2026-11-30 before any result).
    Under this variant the pre-registered two-dataset held-out confirmation (≤ about 10 GPU-h from
    the reserve; tree row 3's execution consequence) is filed as an amendment, naming two
    pre-listed alternates with filed predictions before their first GPU run, and runs before any
    gauge is claimed. Its pass criterion is the amendment's, fixed before those runs.
  - **B1, if chain held and the held-out confirmation passes:** the corollary, explicitly scoped: a
    CPU-only backbone screen, a pre-flight gauge, *for small-scale transplants*, never framed as
    large-scale compute savings. Always with the dimension sentence of ruling 1: "here the gauge
    reads a dimension count; that it reads stability beyond dimension is not shown".
  - **B1, if chain held and the held-out confirmation fails or does not run:** the B1 positive
    stands as reported on the grid. The confirmation's result is reported in full, and the paper
    claims no gauge. (A run that does not happen, for example because the budget ladder's item 4
    dropped it, counts as no pass: the gauge was conditional on one.)
- **B1, if the chain is open** (results-template report S-C1; row 1 or 2 may also hold):
  - |U| is an empirical predictor of benefit in our grid, which at our initialisation orders cells
    as their mode dimension does, but the route is not established.
  - No gauge or screen, and no "transports" in the theory's sense.
  - The chain clauses say where the route broke.
- **Not claimed:**
  - stability content beyond dimension, in any form;
  - anything about L2 free of the checkpoint-selection coupling (threat I2; exploratory analysis
    E2);
  - a backbone mechanism, unless B9 holds.

#### B2 — Confirmatory pass, incremental value not established (row 4: H1 and H2 pass, H5 does not)

- **Lead claim:** both confirmatory hypotheses passed (|U|, which at our initialisation orders cells
  as their mode dimension does, ranked benefit; f predicted its sign), but |U| did not clear H5 against [the
  deciding controls], so its value beyond them is not established. The scorecard's row-4 note names
  the deciders, and the paper names them every time (ruling B3, RD-B10).
- **B2, if control C6 is among the falsifiers (one-epoch parity):** "a one-epoch rank diagnostic
  tied |U|: the one-sided lower bound of |U|'s advantage over it was at most 0". As pre-committed (pr:1111-1115; decision-memo change
  8), the "before any training" framing is withdrawn, and the mediator chain leads.
- **B2, otherwise** (U1, U2 and the results-template report's S-B3):
  - "|U|'s predictive value is not shown to exceed [controls]'s."
  - For a falsifier: "the lower bound of its advantage was ≤ 0".
  - For a control not cleared: "ahead, but by less than the 0.10 margin".
  - Never "ties" unless control C6 falsified.
- **Forbidden:**
  - any "zero-GPU" or "before any training" gauge;
  - "the a-priori theory adds nothing" (absence of evidence, r2 F2);
  - "early collapse dynamics predict benefit", unless L2 held in every domain.

#### B6 — Mixed (row 5: not both confirmatory hypotheses pass)

- **Lead claim:** "The results are mixed:", followed at once by both verdicts (pr:1944).
- **B6, if rank only** (H1 passed, H2 did not; also the RQ §5 case "H1 holds, H5 fails"):
  - |U|, which at our initialisation orders cells as their mode dimension does, ranked benefit,
    and f did not predict its sign.
  - Then the split sentence: "H1 and H2 test different summaries of μ, which order the cells
    differently within domains, so a split verdict is a statement about the summary, not only
    about the theory" (§7.2, threat C7).
  - The H5 deciders are named, and "a one-epoch diagnostic matched |U|" is said only if control C6
    falsified.
- **B6, if sign only:** f predicted sign, and |U| did not rank. Then the split sentence. H5 is
  about |U|, the statistic that did not pass.
- **B6, if neither:** neither confirmatory hypothesis passed. If the chain held in every domain
  (U5): each link holds at ρ ≥ 0.7, and two correlations of 0.7 do not force the direct one above
  0, so a weakening signal
  contradicts neither link.
- **Not claimed:**
  - support from a hypothesis that did not pass;
  - per-domain "μ predicts in [domain]" as a verdict, since per-domain estimates are descriptions;
  - "noise-limited", unless B7's noise variant applies.

### Layer B — sign testability

#### B7 — H2 underpowered (< 12 of 24 cells sign-resolvable — of 21 after a gate-3 tabular drop — or < 2 scored domains; always beside B6)

- **Wording.** H2 is declared underpowered, verbatim per its falsification clause, with no
  sign-accuracy claim of any kind. Either trigger suffices:
  - fewer than 12 sign-resolvable cells, an absolute count unchanged after a drop;
  - fewer than 2 domains scored, after the edge rule and the outcome-blind one-sided exclusion
    (user decision 2026-11-18; `04-evaluation.md` §7.3). This trigger is reported with the number
    of scored domains and the name and reason of each excluded one.
- **Context.** H1 (rank) and H4 (chain) carry whatever they earned. The pre-registration forecast
  this outcome as likely unless benefits were ≳ 3 pts in most cells of at least two domains.
- **B7, if noise above plan** (the resolvable trigger fired, and the median per-cell `delta_se` over
  complete cells is above 1.5 pts): the power design (test n ≥ 1000, five scratch seeds) was
  insufficient against the realised seed noise. Realised SEs are reported against the planned
  0.9–1.5-pt envelope.
- **B7, if noise within plan** (U7; median ≤ 1.5 pts): the cause is benefit size, not noise.
  Under the pre-registered interval only about half of the cells with a true 3-pt benefit resolve
  at a per-run SD of 1.5 pts (prereg correction of RQ:446).
- **B7, if scoring only** (≥ 12 resolvable, < 2 scored): the excluded domains and reasons.

### Layer C — the mediator chain, one clause per domain

#### B3 — Theory-scoping null in a domain (L1 fails)

- **Lead claim:** the initialisation-time |U|, as estimated here, does not rank realised early
  collapse in [domain(s)].
  - H4's pre-registered reading is "the theory itself does not transport there".
  - The source paper validates the initialisation-time quantity on tabular data only and calls it
    null on images (`07-mu-estimator.md` D9). The failure is therefore as consistent with "the
    initialisation-time estimator is the wrong instrument there" as with "the theory does not
    transport there", and the paper says both.
  - It is not a refutation of the theory in its home regime. The chain says which link failed, not
    why.
- **B3, if anchor OK** (tree row 1): both CIFAR-100 anchor cells' early-rank slopes lie above zero.
  That reduces, but does not rule out, an implementation fault as the cause (ruling C4).
- **B3, if anchor not OK or not evaluable:** the scoping-null row does not apply (05 §8.1, the
  scorecard's note). The failure is reported as H4's verdict only.
- **Never claimed:** that the anchor proves the code sound, or that the domain rather than the code
  is at fault.
- **The P1 init-gain smoke pair (D13) is a sanity check, not a reproduction.** Its collapse side sits
  at g ≥ 10, more than 15× the paper's equilibrium s_max. The predictor re-equilibrates in training,
  and the paper's published boundary is tabular (Fig. 4). Evidence that the code implements the
  specification comes from elsewhere: the oracle comparison against the released code (07 D14,
  §5.1) and the clean-room re-implementations (`docs/audits/`, 2026-11-18).
- **Scope.** To our knowledge, a first scoping result for 2610.02344: a validity map its follow-ups
  can engage. The benefit grid is released as a standalone artifact.

#### B4 — Mechanism-level null in a domain (L1 holds, L2 fails; tree row 2)

- **Lead claim (r2 O2).** "Early stability, as |U| predicts it, did not rank benefit in our grid [in
  domain(s)]; we find no support for it as the mechanism of our grid's backbone effects." With 6–9
  cells per domain, this is a failure to find support, not evidence of absence.
- **B4, if L1 held in all three domains:** the study-level reading in the prereg's words, "early
  collapse is not the bottleneck for transplant benefit", scoped to our grid. L1 holding means that
  |U|, which here orders cells as their mode dimension does, ranked the realised early collapse.
- **Otherwise:** the per-domain clause only (results-template report S-C2).
- **Not claimed:**
  - "eliminating the leading candidate mechanism";
  - anything about 2609.31680's forecasting backbones, since our time-series tasks are
    classification.

#### B0 — Chain open in a domain

- **When it applies.** L1 is indeterminate or undefined (U3); or L1 held and L2 is indeterminate or
  undefined; or mediation failed or is undefined.
- **Wording.** "The chain localises nothing there."
- **The exploratory flag.** If the count beat the realised trajectory in every informative domain,
  H4's exploratory flag is reported as such: it "would contradict the mediation account itself".
- **Not claimed:** any localisation.

#### Held (no label)

- Both links held in [domain], and mediation was not contradicted.
- When every domain is held, the headline's own conditional carries it.

### Layer D — factorisation

#### B9 — H3 passed

- **Lead claim (r2 O2, W7).** Consistent with a backbone-aware mechanism for the backbone effects in
  our grid.
- The match is T_b's: T_b orders the backbones B2 > B3 > B1. It is not the count's order, which is
  B1 < B2 < B3 within every dataset.
- **Not claimed:** a mechanism "confirmed" for 2609.31680's backbone-dependence.

#### B5 — Interaction-dominated grid (tree row 6)

- **Lead claim.** The benefit grid is backbone × dataset interaction-dominated. Our filed counts are
  log-additive to within 0.2 % of their variance, so they cannot follow it. This is a property of
  our initialisation, not of the theory (the W4 sentence).
- The backbone effects in our grid need an account that carries interactions.
- **Not claimed:** "structurally incapable"; "factorized theories are ruled out".
- Reported alongside whatever H1 and H2 showed.

#### B8 — H3 otherwise (U6)

- **B8, if falsified by the ordering clause** (≥ 2 mismatches while H1 passed): "μ predicts, but not
  through its claimed factorization", the prereg's words.
- **B8, if not supported or not estimable:** the verdict, with no backbone-mechanism claim.

### Universal claims and non-claims

**Universal claims (every framing).**

- To our knowledge, the first *cross-domain* controlled pretrain-vs-scratch benefit grid with
  pre-registered predictions, scoped against the single-domain EEG precedent 2610.32067 and subject
  to the gate-4 sweep at submission.
- Full release of the grid, mediator logs, μ pipeline and pre-registration.
- All numbers are from one GPU type, with ≥ 3 seeds and no seed dropped (2109.08203).

**Universal non-claims (every framing, from `research-question.md` §6):**

- nothing about ImageNet, video or robotics-scale transplants;
- nothing beyond EMA-teacher I-JEPA-class training (2301.08243 via the EB-JEPA stack 2602.03604;
  not SIGReg/LeJEPA 2511.08544);
- nothing beyond frozen-probe benefit, and no fine-tuning claims;
- no cross-dataset ranking claims (2609.16551 shows method rankings reversing between two evaluation
  datasets under one frozen-probe protocol);
- no planning or world-model claims.

---

## 5. Figure plan

Eight main figures + appendix material. Every figure names the runs that feed it; a
figure whose feeding runs are incomplete is drafted with pilot/partial data and flagged.
Style: colorblind-safe, one visual system across all figures, readable grayscale.

| Fig | Shows | Type | Fed by | Section |
|---|---|---|---|---|
| F1 | The design in one picture: μ pipeline (CPU, frozen) → three-link mediator chain → benefit endpoint; gate timeline along the bottom (freeze before first GPU run) | Schematic (no data) | — | §1 |
| F2 | **The benefit grid:** 3 × 8 heatmap (3 × 7 after a gate-3 tabular drop) of effect size d (probe acc P − S in pooled-SD units), per-cell CI glyph, sign-resolvable cells outlined, Arm R floor inset per domain | Annotated heatmap | P2–P5 arms P (3 seeds) + S (5 seeds), P7 probes (3 probe seeds) | §5.1 |
| F3 | **H1:** unstable-mode count \|U\| vs d, one panel per domain (n = 9/6/9; 9/6/6 after a gate-3 tabular drop), within-domain Spearman + CI per panel, pooled hierarchical estimate as a summary band | 3-panel scatter | P0 μ values + F2 grid | §5.2 |
| F4 | **H2:** benefit sign vs the frozen threshold θ\*_dom on the unstable fraction f — per-domain dot strip of resolvable cells ordered by f, threshold line, balanced-accuracy + CI annotation; unresolvable cells greyed, counted; a domain excluded as untestable after G3 is shown with no score and labelled | Ordered dot strip | P0 + F2 + the per-domain median θ\*_dom, one threshold line per domain (`07-mu-estimator.md` D13) | §5.3 |
| F5 | **H4:** the chain — (a) L1: \|U\| vs realized early-rank slope, anchor cell highlighted as context (not a code-validity check: the source paper calls the init-time quantity null on images, `07-mu-estimator.md` D9); (b) L2: realized trajectory vs d; (c) per-link verdict table rendered as traffic-light strip per domain | 2 scatters + verdict strip | Mediator SVD logs from every pretraining run (P2–P6: RankMe centred+uncentred @ ¼-epoch cadence), F2 | §5.4 |
| F6 | **H3:** stacked variance shares of the d grid (backbone main / dataset main / interaction / seed error) with bootstrap CIs, one bar per domain + pooled; side panel: the predictor-side scalar T_b's ordering vs fitted backbone main-effect ordering (3 ranks, match/mismatch) | Stacked bars + rank-match panel | F2 grid with seed replicates; P0 side-ablated μ | §5.5 |
| F7 | **H5:** forest plot of paired-bootstrap Δρ_c = ρ_pooled(\|U\|) − \|ρ_pooled(c)\| for each control c (dataset size, spectral-decay slope, intrinsic dimension, data-side-only μ, predictor-side-only μ, one-epoch rank slope; the absolute value per pr:1584, so a strongly inverse control counts as a strong one), one-sided 90% CIs, the ≥ 0.10 pre-registered margin as a reference line | Forest plot | P0 controls (CPU) + epoch-1 slopes from mediator logs + F2 | §5.6 |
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
  1. **The theory camp** — 2610.02344 and its follow-ups: to our knowledge, the first external-validity
     evidence, whichever direction it points.
  2. **The transplant camps** — time series (2609.31680), tabular (2609.25541,
     2410.05016), audio, and the ~620-hit X-JEPA genre: a benefit grid at their native
     scale and, only under B1 with the chain held and the held-out confirmation passed
     (§4), a pre-flight gauge; otherwise a named dead end or an open question.
  3. **The evaluation/metrics-crisis line** — 2610.19375, 2608.20516, 2210.02885,
     2610.09647: the mediator-chain instrumentation and the H5 "one-epoch diagnostic"
     comparison live in their conversation.
  4. **Small-compute methodology** — the pre-registered, tuning-parity, multi-seed,
     budget-conditional reporting pattern (2003.08505, 2103.03098, 1909.03004) has, to our
     knowledge, few JEPA instantiations (a small pre-registered JEPA study: 2611.05577); this
     paper is one.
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
   ImageNet-scale) are exactly the regimes this hardware cannot test. Where a gauge is claimed
   at all (§4: B1, chain held, held-out confirmation passed), its decision value is framed as
   *backbone selection at small scale*, never compute savings.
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
   primaries and a demoted, disattenuation-accompanied global gate. Under the pre-registered
   hybrid interval the sign-unresolvable band is wider than 1 pt: at a per-run SD of 1.5 pts, only
   about half of the cells with a true 3-pt benefit resolve, so H2's underpowered verdict is the
   honest outcome when benefits are small (the prereg's correction of RQ:446; r2 F4). H2's
   resolvability rule reports this rather than hiding it.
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
11. **The primary checkpoint is selected by a pretext signal** (threats §7.1, I2; added
    2026-11-30, r2 W9).
    - **The rule.** Arm P's primary checkpoint is the epoch e\* of lowest validation JEPA loss;
      Arm S's is the epoch of best validation accuracy. The two arms are therefore read at
      checkpoints chosen by criteria that are not equally aligned with the endpoint.
    - **The consequence.** When the loss bottoms out while the representation's rank is still
      climbing, a small difference in *when* e\* falls becomes a large difference in *what* the
      endpoint reads. That inflates Arm P's seed variance, which costs sign-resolvability.
    - **A coupling with L2 and control C6 (r2 W3).** An early e\* couples the endpoint to the early
      rank trajectory, which L2 and control C6 also read.
    - **The sensitivity read.** It is Δ_fix, seed 0 continued to the epoch cap. It rests on one
      seed per cell, so it cannot by itself separate the selection effect from seed noise.
      Exploratory analysis E2 (`exploratory-plan.md`) tabulates e\* and re-reads L2 and C6 at the
      fixed horizon.
12. **Primary checkpoints are un-annealed** (threats §7.1, I3; added 2026-11-30, r2 W9).
    - **The schedule.** The cosine schedule runs to the epoch cap, not to the realised stop, so
      plateau stopping truncates a fixed curve. A time-series run stopping at epoch 45 is still at
      ≈ 97 % of its base learning rate, and its primary checkpoint can sit even earlier, inside the
      warm-up. "Plateau" therefore means *the validation signal stopped improving under a high,
      nearly constant learning rate*, not *converged*.
    - **Symmetry.** Both arms truncate the same curve.
    - **Annealed reads.** Only seed 0's fixed-horizon continuation is annealed, and Arm S has no
      continuation, so Δ_fix bounds the sensitivity of the P side only.
    - **Caps.** The caps differ within domains, so within-domain rankings (H1) compare cells
      stopped at different points of their schedules.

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

5. **Claims table re-derived from the code (2026-11-30, wave 3).** §4's B1–B7 were the leaves of
   ED §9's sequential tree. The scorecard evaluates 05 §8.1's flat tree (RD-B10): six independent
   rows, every row that holds printed. §4 now follows `docs/paper/branch-map-v2.md`:
   - four layers of framings (B1, B2 and B6 headlines; B7; the B3, B4 and B0 chain clauses; the
     B9, B5 and B8 factorisation framings);
   - a coverage check that every combination the code can produce lands in exactly one framing
     per layer.
   - *What changed in substance:*
     - B1 no longer presumes the chain held; the gauge needs it.
     - B2 names the deciding controls; "the one-epoch diagnostic ties μ" only on parity.
     - B6 is every non-positive confirmatory outcome, as pr:1944 says.
     - B4 is per domain, with the O2 wording.
     - B5 carries the W4 sentence.
     - The U1–U8 holes are closed.
     - The remaining unhedged priority words ("first" in §2 and §4, "the field's only" in §2)
       now carry "to our knowledge" or are gone (r2 X2).
   - *What did not change:* every threshold, verdict rule and pre-registered sentence. This is a
     framing revision made during P4, before any final result; its author read no interim report
     and no result value.

6. **The investigator's pre-result rulings applied (2026-11-30, before any final result).**
   `pre-result-rulings-2026-11-30.md` records four rulings, given while P4 ran at row 6 of 54.
   This outline applies three of them:
   - **Title T1 under every outcome** (ruling 1). §1 now names one title. The per-framing title
     lines of §4 are gone.
   - **The gauge only under B1 with the chain held, always with the dimension sentence** (ruling 1),
     and **only after the held-out confirmation passes** (ruling 3). §4's "B1, if the chain held"
     now splits on that confirmation: it passes (the gauge, with "here the gauge reads a dimension
     count") or it fails or does not run (B1 stands, the failure is reported, no gauge).
   - **Branch map v2 approved with all its §8 answers** (ruling 2), so §4 no longer
     points to an "open question" of the map.
   - *Why it matters:* each choice was made blind. The title, the gauge's conditions and the
     wording under every verdict were fixed while no verdict existed, so none of them can have
     been fitted to one.
