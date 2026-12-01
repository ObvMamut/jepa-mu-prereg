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
  separate stability from dimension." The dimension reading applies in every domain. The
  comparison of |U| with n_data · n_pred is exploratory analysis E1 (`exploratory-plan.md`).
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

- **Lead claim:** |U| ranked JEPA's benefit over training from scratch within domains (H1), f
  predicted its sign (H2), and |U| beat each of the six pre-registered controls by the margin (H5),
  under pre-registration. The dimension sentence follows, then exploratory analysis E1.
- **B1, if the chain held** (every domain: L1 holds, L2 holds, mediation holds or is
  uninformative):
  - Drive-vs-Decay's μ, estimated at initialisation, transports outside its home regime in our
    grid, through the route the theory names.
  - Corollary, explicitly scoped: a CPU-only backbone screen *for small-scale transplants*, never
    framed as large-scale compute savings.
  - Optional: spend ≤ 10 h of reserve on the pre-registered two-dataset held-out confirmation
    before claiming the screen.
  - Title T2 or T1.
- **B1, if the chain is open** (results-template report C1; row 1 or 2 may also hold):
  - |U| is an empirical predictor of benefit in our grid, but the route is not established.
  - No gauge or screen, and no "transports" in the theory's sense.
  - The chain clauses say where the route broke. Title T1.
- **Not claimed:** stability content beyond dimension; anything about L2 free of the
  checkpoint-selection coupling (threat I2; exploratory analysis E2); a backbone mechanism unless
  B9 holds.

#### B2 — Confirmatory pass, incremental value not established (row 4: H1 and H2 pass, H5 does not)

- **Lead claim:** both confirmatory hypotheses passed, but |U| did not clear H5 against [the
  deciding controls], so its value beyond them is not established. The scorecard's row-4 note names
  the deciders, and the paper names them every time (ruling B3, RD-B10).
- **B2, if control C6 is among the falsifiers (one-epoch parity):** "a one-epoch rank diagnostic
  predicted benefit as well as |U| or better". As pre-committed (pr:1111-1115; decision-memo change
  8), the "before any training" framing is withdrawn, and the mediator chain leads.
- **B2, otherwise** (U1, U2 and the B3 item of the results-template report):
  - "|U|'s predictive value is not shown to exceed [controls]'s."
  - For a falsifier: "the lower bound of its advantage was ≤ 0".
  - For a control not cleared: "ahead, but by less than the 0.10 margin".
  - Never "ties" unless control C6 falsified.
- **Forbidden:**
  - any "zero-GPU" or "before any training" gauge;
  - "the a-priori theory adds nothing" (absence of evidence, r2 F2);
  - "early collapse dynamics predict benefit", unless L2 held in every domain.
- Title T1 with a reworked subtitle.

#### B6 — Mixed (row 5: not both confirmatory hypotheses pass)

- **Lead claim:** "The results are mixed:", followed at once by both verdicts (pr:1944).
- **B6, if rank only** (H1 passed, H2 did not; also the RQ §5 case "H1 holds, H5 fails"):
  - |U| ranked benefit, and f did not predict its sign.
  - Then the split sentence: "H1 and H2 test different summaries of μ, which order the cells
    differently within domains, so a split verdict is a statement about the summary, not only
    about the theory" (§7.2, threat C7).
  - The H5 deciders are named, and "a one-epoch diagnostic matched |U|" is said only if control C6
    falsified.
- **B6, if sign only:** f predicted sign, and |U| did not rank. Then the split sentence. H5 is
  about |U|, the statistic that did not pass.
- **B6, if neither:** neither confirmatory hypothesis passed. If the chain held in every domain
  (U5): the links' thresholds (0.7, 0.4) do not compose into H1's, so a weakening signal
  contradicts neither link.
- **Not claimed:**
  - support from a hypothesis that did not pass;
  - per-domain "μ predicts in [domain]" as a verdict, since per-domain estimates are descriptions;
  - "noise-limited", unless B7's noise variant applies.
- Title T3.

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
  can engage. The benefit grid is released as a standalone artifact. Title T4 if B3 is the dominant
  clause.

#### B4 — Mechanism-level null in a domain (L1 holds, L2 fails; tree row 2)

- **Lead claim (r2 O2).** "Early stability, as μ predicts it, did not rank benefit in our grid [in
  domain(s)]; we find no support for it as the mechanism of our grid's backbone effects." With 6–9
  cells per domain, this is a failure to find support, not evidence of absence.
- **B4, if L1 held in all three domains:** the study-level reading in the prereg's words, "early
  collapse is not the bottleneck for transplant benefit", scoped to our grid. Title T5.
- **Otherwise:** the per-domain clause only (results-template report C2).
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
