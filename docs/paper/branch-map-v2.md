# Branch map v2: from the scorecard's verdicts to the paper's framings

**Status.** Written 2026-11-30 (wave 3, agent V1), before any final result. P4 is the phase in
progress; P5–P7 have not run. While writing it, the author read no `results/results.csv` value, no
`results/interim/` report, no `runs/*/` metric and no `results/derived.csv` value. The only data
quoted are P0 facts: the μ values filed in `prereg/predictions-v1.csv` before any training,
re-derived for this map.

**Approved, 2026-11-30.** The investigator approved this map before any final result, with all
six answers of §8: Q2–Q6 with the map itself (ruling 2 of `pre-result-rulings-2026-11-30.md`), Q1
by ruling 1. The grid was then in P4, at row 6 of 54. The same rulings fixed two things the map had left as recommendations, and both are applied
below:

- **Ruling 1, the gauge.** The "screen backbones on a CPU" corollary appears only under B1 with the
  mediator chain held in every domain, always with the sentence "here the gauge reads a dimension
  count". The title is T1 under every outcome.
- **Ruling 3, the held-out confirmation.** Under that same outcome, the pre-registered two-dataset
  held-out confirmation (≤ about 10 GPU-h, filed as an amendment) runs before any gauge is claimed.
  If it fails, the paper claims no gauge. "B1, if chain held" therefore splits in two (§3.2, §3.3).

**Derived from.**

- The verdict code at main `5b64eab`: `src/jepa_mu/analysis/{scorecard,confirm,secondary,robustness}.py`.
  The copy in this worktree is identical.
- **Re-checked against branch `fix/analysis-prereg` at `456537e`** (2026-11-30), the analysis code
  that merges into main after the P4 gate. Its changes are H1's pass clause (ruling A3), H2's
  edge-before-one-sided order and the "untestable after G3" status, tree row 4's printed label
  (ruling B3), H4's `undefined` mediation tested before the 0.1 cut (RD-B7), the budget-censored
  flag, the realized counts and the as-implemented disclosure. None adds or removes a state of any
  field in §1, and no tree row's condition changed, so the framings and the §6 coverage proof
  stand. The line numbers in §1 and §2 are those of `456537e`.
- Read against `prereg/preregistration.md` (prereg-v1) and `prereg/amendment-1-g3-grid-freeze.md`,
  in particular RD-B6, RD-B7 and RD-B10.
- The rulings of 2026-11-30:
  - C4 (anchor): anchor OK reduces, but does not rule out, an implementation fault. Approved on the
    paper side by the investigator with this map (ruling 2);
  - B3: tree row 4 names the control(s) that decided H5. Approved on the paper side with this map
    (ruling 2); the code's label follows it at `456537e`;
  - A3: H1 passes iff the pooled estimate > 0 and its 95 % CI lower bound > 0. The code follows it
    at `456537e`; the code fixes remain the controller's provisional rulings until the investigator
    answers the gate's remaining calls;
  - r2 W1, W2 and W4: the sentences quoted in §4.
- The coordinator's corrections of the same day: H3 reads T_b, not |U|; label hygiene (control Cn,
  threat Cn, exploratory analysis En); and the dimension fact of `exploratory-plan.md` §3, which
  §1.1 states and every positive framing carries.

**Supersedes** outline §4's B1–B7 of 2026-11-18. Those followed the sequential tree of
`experiment-design.md` §9. `outline.md` §4 now restates this map. The drafts (abstract, introduction,
discussion, conclusion and results template) carry one alternative per framing.

**Coverage.** A pure-Python enumeration checks that every combination the code can produce lands in
exactly one framing of each layer. Its output is in §6.

---

## 0. Why a second map

`experiment-design.md` §9 drew the outcome tree as a sequence of gates: check L1 first, then L2,
then H1 and H2 together, then H5. The old branches B1–B7 were the leaves of that sequence.

The scorecard does not evaluate a sequence. It evaluates **six row conditions independently** (05
§8.1, frozen as RD-B10) and prints **every row whose condition holds** (RD-B7). Three things follow
that the old branches did not anticipate.

1. **Rows overlap.** Row 3 ("full positive") reads only H1, H2 and H5, so it can hold together with
   row 1 ("theory-scoping null"). A positive headline therefore does not imply that the mediator
   chain held (results-template report, item S-C1).
2. **Some reachable states had no branch.** Examples: H5 failing against a control other than the
   one-epoch diagnostic (U1); H5 "not supported" (U2); L1 "indeterminate" (U3). The
   abstract/discussion/conclusion report lists eight of these (U1–U8), and the results-template report
   lists three more (S-C1–S-C3; "S" marks that report's items, to keep them apart from controls C1–C6 and from threats C1–C7).
3. **Some branch names promised more than their trigger.**
   - B2's "one-epoch diagnostic ties μ" was attached to row 4, which fires for *any* H5 ≠ pass
     (the B3 item; r2 F2).
   - B1's "L1+L2 hold" was attached to row 3, which reads neither link (r2 F3).
   - B4's "L1 holds everywhere" was attached to row 2, which fires for a mechanism-level null in a
     *single* domain (S-C2).

The fix is to derive the framings from the code's own conditions. **The code decides every verdict.
This map decides only which words the paper prints under each verdict, and it was written before any
verdict exists.**

---

## 1. The inputs: what the code can output

Every framing below is a condition on these fields, and on nothing else.

| Field | States | Code (`456537e`) | Pre-registered anchor |
|---|---|---|---|
| **H1** verdict | pass · falsified · not_supported | `confirm.py:292-314` `_h1_verdict` | pr:730-780, Q2 gloss |
| **H2** verdict | underpowered · falsified · pass · not_supported (checked in that order) | `confirm.py:408-419` `_h2_verdict` | pr:782-999, Q1/Q3 glosses |
| H2's underpowered trigger | < 12 resolvable cells · < 2 scored domains · both | `confirm.py:413` | pr:789-791; user decision 2026-11-18 |
| **H3** verdict | falsified · not_estimable · pass · not_supported (in that order, RD-B6) | `secondary.py:482-501` `_h3_verdict` | pr:1020-1064 |
| H3's falsifying clause | `interaction_dominated` (σ²_BC > σ²_B + σ²_D), and/or the ordering clause (≥ 2 mismatches **and** H1 pass) | `secondary.py:494` | pr:1027-1031 |
| **H4** per domain: L1, L2 | holds · fails · indeterminate · undefined | `secondary.py:707-721` `_link` | pr:1070-1103, Q5 gloss |
| H4 per domain: mediation | holds · fails · uninformative · undefined (either ρ NaN, tested before the 0.1 cut) | `secondary.py:724-734` `_mediation` | pr:1072-1073, Q5 gloss |
| H4 per domain: localizing | scoping_null (L1 fails) · mechanism_null (L1 holds, L2 fails) · none | `secondary.py:769-776` | pr:1075-1080, RD-B7 |
| H4 verdict | pass (all L1 hold, all mediation holds/uninformative; **L2 not read**) · scoping_null · mechanism_null · not_supported | `secondary.py:786-796` | RD-B7 |
| H4 exploratory flag | `mu_beats_trajectory`: mediation fails in every informative domain, with ≥ 2 informative domains | `secondary.py:777-778` | pr:1079-1080 |
| **H5** verdict | falsified (any control's bound ≤ 0) · pass (every control Δρ̂ ≥ 0.10 and bound > 0) · not_supported | `robustness.py:440-445` | pr:1105-1115 |
| H5 deciding controls | the falsifiers if falsified; the controls not cleared if not_supported; none on pass | `robustness.py:457-465` | RD-B10 ("naming the control(s) that decided it") |
| **Anchor OK** | True · False · None (not evaluable); no `b1` anchor rows → the scorecard refuses | `scorecard.py:566-591` | pr:1096-1098 |

The six H5 controls are control C1 (dataset size), C2 (spectral-decay slope), C3 (MST intrinsic-dimension slope),
C4 (data-side-only μ), C5 (predictor-side-only μ) and C6 (the one-epoch RankMe slope; pr §8). Each
comparison is Δρ_c = ρ_pooled(μ) − |ρ_pooled(c)| (pr:1584), where μ means |U|. The absolute value is there because a
practitioner can flip a control's sign for free. **Label hygiene (coordinator, 2026-11-30):** the threats section uses C1–C7 and E1–E4 for its own items, so paper text always writes "control C1" … "control C6", "threat C1", and "exploratory analysis E1" … "E4", never a bare Cn or En. In this map, the results-template report's items carry an "S-" prefix (S-C1 … S-C4, S-B3).

**Three statistics, never called "μ" in a claim (r2 W2, ruling, coordinator correction).**

- **|U|** = `unstable_count`, the number of unstable mode pairs. H1, H4 and H5 use it.
- **f** = `frac_unstable` = |U| / (n_data · n_pred), the unstable fraction. H2 uses it.
- **T_b**, the predictor-side scalar (Methods §4.2.6), is H3b's statistic. H3 reads neither |U| nor f; it touches |U| only through H1's pass verdict, in its ordering clause (coordinator correction, 2026-11-30; Methods §4.6.2).

Within domains the two order the cells quite differently. Spearman(|U|, f) on the filed primary
rows is 0.220 in time series (n = 9), −0.429 in audio (n = 6) and 0.767 in tabular (n = 9). These
are P0 facts, re-derived for this map from `predictions-v1.csv`; exploratory analysis E4 (`exploratory-plan.md`) reports
them. A split confirmatory verdict is therefore a statement about the summary as well as about the
theory, and the framings below say so.


### 1.1 The dimension fact (P0, established 2026-11-30, before any result)

`exploratory-plan.md` §3 computed this from the filed `predictions-v1.csv`.

- **Within every domain, |U| and the mode dimension `n_modes` = n_data · n_pred order no pair of
  cells oppositely.** The discordant pairs are 0 of 36 in time series, 0 of 15 in audio and 0 of
  36 in tabular. |U| differs from `n_modes` only by breaking `n_modes`'s ties.
- **So exploratory analysis E1 cannot reach its margin.** E1 is the comparison Δρ_E1 =
  ρ_pooled(|U|) − |ρ_pooled(n_modes)|, scored with H5's rules. On the complete grid, every benefit
  outcome without exact ties in d gives Δρ̂_E1 ≤ 0.096, below the 0.10 margin. The bound rises
  to 0.107 with exact ties in d, and to 0.172 if time series loses weight.
- **No framing may claim or imply that |U| shows stability content beyond dimension** (the
  coordinator's ruling, 2026-11-30). Every positive statement about H1 reads: "μ's count, which at
  our initialisation orders cells as their mode dimension does, ranks benefit". An H5 pass
  against controls C4 and C5 does not change this (r2 W1).
- **f is different, hedged.** f = |U| / n_modes divides the dimension out, so H2's statistic is
  the one that is not a dimension proxy by construction. The paper may say so, hedged: that f's
  ordering carries stability content is not shown either.
- **Uncertainty (exploratory analysis E3).** The filed SD of |U| covers the 64 predictor draws
  only. In the 20 cells with a nonzero filed SD, one alternate data-side draw moved |U| by a median
  of about 4.5 filed SDs, and by up to 26.7 (`exploratory-plan.md` §5). Yet no within-domain
  ordering of |U| changed, because the gaps between cells are set by `n_modes`. No H2 class
  changed with θ* re-derived; against the filed θ*, one knife-edge median cell (`pendigits__b2`)
  moved. This is mentioned only where uncertainty is discussed (the results template's H1 and H2
  notes, and the discussion's §6.3).

---

## 2. The tree as the code implements it

`tree_paths` (`scorecard.py:617-631`) computes six booleans from the verdicts and prints the label
of every row whose boolean is true, in table order. Nothing is sequential: no row's condition reads
another row.

```mermaid
flowchart LR
    accTitle: The flat decision tree as the scorecard computes it
    accDescr: Verdicts from H1, H2, H3, H4, H5 and the anchor feed six independent row conditions. Row 1 holds if any domain is a scoping null and anchor OK is true. Row 2 holds if any domain is a mechanism-level null. Rows 3, 4 and 5 split on whether H1 and H2 both pass and, if they do, on whether H5 passes, so exactly one of them always holds. Row 6 holds if H3's grid is interaction-dominated. Every row that holds is printed.

    subgraph IN["verdicts (the scorecard's inputs)"]
        H1["H1 verdict"]
        H2["H2 verdict"]
        H5["H5 verdict<br/>+ deciding controls"]
        H4["H4 per domain:<br/>L1, L2 → localizing"]
        AN["anchor OK<br/>True / False / None"]
        H3["H3<br/>interaction_dominated"]
    end

    H12{"h12 =<br/>H1 pass ∧ H2 pass"}
    H1 --> H12
    H2 --> H12

    R1["row 1 · theory-scoping null<br/>any scoping_null ∧ anchor OK is True"]
    R2["row 2 · mechanism-level null<br/>any mechanism_null"]
    R3["row 3 · full positive<br/>h12 ∧ H5 = pass"]
    R4["row 4 · H5 did not pass<br/>h12 ∧ H5 ≠ pass<br/>(note names the deciding controls)"]
    R5["row 5 · mixed<br/>¬h12"]
    R6["row 6 · structural negative<br/>interaction_dominated"]

    H4 --> R1
    AN --> R1
    H4 --> R2
    H12 --> R3 & R4 & R5
    H5 --> R3 & R4
    H3 --> R6

    R1 & R2 & R3 & R4 & R5 & R6 --> OUT["print every row that holds,<br/>in table order (RD-B7)"]

    classDef trio fill:#dbeafe,stroke:#2563eb,color:#1e3a5f
    classDef add fill:#fef9c3,stroke:#ca8a04,color:#713f12
    class R3,R4,R5 trio
    class R1,R2,R6 add
```

Two facts about this tree organise the whole map.

1. **Rows 3, 4 and 5 always partition** (blue). Row 5 is ¬h12. Rows 3 and 4 split h12 on whether
   H5 passes. So exactly one of the three holds in every outcome; the enumeration confirms that "(no
   row holds)" is unreachable. This trio is the paper's **headline**.
2. **Rows 1, 2 and 6 are add-ons** (yellow). Any subset of them can hold beside any headline row.
   They are **qualifiers** of the headline, never alternatives to it.

The scorecard also prints two notes under the table (`scorecard.py:892-914`):

- under row 4, the controls that decided H5, with their Δρ̂ and bound. At `456537e` the row's
  printed label also names them (`row4_outcome`, `scorecard.py:642-680`): "(1-epoch diagnostic
  ties μ)" only when control C6 is among the falsifiers, "(C1 ties or beats μ)" and the like for
  other falsifiers, and "H5 not supported (no control ties μ; Δρ̂ below the 0.10 margin against
  …)" for a margin shortfall;
- when L1 fails somewhere but anchor OK is not True: "the scoping-null row does not apply: the
  anchors do not vouch for the code (05:1321)".

A third note marks an H3 falsified by its ordering clause alone.

---

## 3. The framings

### 3.1 Why layers, and how to read a realised outcome

The verdicts are orthogonal. The headline depends on H1, H2 and H5. The chain is per domain. H3 is
separate, and so is the reason H2 might be underpowered. A single flat list of framings would need
either the full product (hundreds of combinations) or overlapping entries, which is how U2, U3 and
S-C1 fell through the old list.

The map therefore has **four layers**. Each layer is a partition: every realised outcome picks
**exactly one framing in each layer**, and in the chain layer exactly one clause per domain. The
paper's text for a realised outcome is the concatenation:

> confirmatory sentence (§4) → headline framing (layer A) → sign-testability framing (layer B, if
> any) → one chain clause per domain (layer C) → factorisation framing (layer D).

Every framing's text is written to stand beside every framing of the other layers. That is what
resolves U4: the chain clauses no longer open with "the bridge is not established as a whole", which
was false beside a confirmatory pass.

### 3.2 Summary table

**Label grammar.** `docs/paper/latex/build.py` parses a branch label as `[BU]\d`, one digit. Each
framing therefore gets a single-digit B-label, and a variant inside a framing is a conditional
marker such as `<!-- B2, if control C6 is among the falsifiers -->`. The old B1–B7 keep their numbers
where the framing survives. B0, B8 and B9 are new (§7).

| Layer | Label | Framing | Trigger (code fields) | Tree rows |
|---|---|---|---|---|
| A headline | **B1** | Positive confirmatory result | H1 = pass ∧ H2 = pass ∧ H5 = pass | **3** (exactly) |
| | B1, if chain held | … through the theory's route | B1 ∧ every domain: L1 = holds ∧ L2 = holds ∧ mediation ∈ {holds, uninformative} | 3, never 1 or 2 |
| | … and the held-out confirmation passes | the gauge, with the dimension sentence (rulings 1 and 3) | B1-held ∧ the two-dataset held-out confirmation passes by its amendment's criterion | 3 |
| | … and the held-out confirmation fails or does not run | B1 stands; no gauge; the failure reported (ruling 3) | B1-held ∧ not the above | 3 |
| | B1, if chain open | … route not established (S-C1) | B1 ∧ not the above | 3, + 1 and/or 2 possible |
| | **B2** | Confirmatory pass, incremental value not established | H1 = pass ∧ H2 = pass ∧ H5 ≠ pass | **4** (exactly), + 1 and/or 2 possible |
| | B2, if one-epoch parity | the prereg's reframe | B2 ∧ H5 = falsified ∧ C6 ∈ deciding_controls | 4 |
| | B2, otherwise | names the controls (U1, U2, S-B3) | B2 ∧ ¬(H5 = falsified ∧ C6 ∈ deciding_controls) | 4 |
| | **B6** | Mixed | ¬(H1 = pass ∧ H2 = pass) | **5** (exactly), + 1 and/or 2 possible |
| | B6, if rank only | split: \|U\| ranked, f did not sign (S-C3, D5) | H1 = pass ∧ H2 ≠ pass | 5 |
| | B6, if sign only | split: f signed, \|U\| did not rank | H2 = pass ∧ H1 ≠ pass | 5 |
| | B6, if neither | neither confirmatory passed (U5) | H1 ≠ pass ∧ H2 ≠ pass | 5 |
| B sign testability | **B7** | H2 underpowered | H2 = underpowered (always beside B6) | 5 |
| | B7, if noise above plan | | trigger includes < 12 resolvable ∧ median `delta_se` > 1.5 pts | 5 |
| | B7, if noise within plan | benefits small (U7) | trigger includes < 12 resolvable ∧ median `delta_se` ≤ 1.5 pts | 5 |
| | B7, if scoring only | | ≥ 12 resolvable ∧ < 2 scored domains | 5 |
| | (no text) | H2 tested | H2 ≠ underpowered | any |
| C chain, per domain | **B3** | Theory-scoping null in a domain (S-C4, D1, D2) | L1 = fails | 1 iff anchor OK is True |
| | B3, if anchor OK | | ∧ anchor OK is True | **1** |
| | B3, if anchor not OK | (D1) | ∧ anchor OK is False or None | not 1 (scorecard note) |
| | **B4** | Mechanism-level null in a domain (S-C2, D4) | L1 = holds ∧ L2 = fails | **2** |
| | **B0** | Chain open in a domain (U3) | L1 ∈ {indeterminate, undefined}; or L1 = holds ∧ L2 ∈ {indeterminate, undefined}; or L1 = holds ∧ L2 ≠ fails ∧ mediation ∈ {fails, undefined} | neither 1 nor 2 from this domain |
| | (held clause) | Chain held in a domain | L1 = holds ∧ L2 = holds ∧ mediation ∈ {holds, uninformative} | neither |
| D factorisation | **B9** | H3 passed | H3 = pass | not 6 |
| | **B5** | Interaction-dominated grid (D8) | `interaction_dominated` | **6** (exactly) |
| | **B8** | H3 neither passed nor interaction-dominated (U6) | H3 ∈ {falsified by the ordering clause alone, not_estimable, not_supported} | not 6 |

**The held-out split is outside the code.** The scorecard knows nothing of the held-out
confirmation: it runs after P7, on two datasets outside the grid, under an amendment filed before
their first GPU run, and that amendment fixes its pass criterion. So the two sub-variants of "B1,
if chain held" are not code fields, and the §6 enumeration does not see them. They partition
B1-held exactly (the confirmation passes, or it does not: it fails or never runs), so the
coverage of §6 carries over unchanged.

The chain layer's study-level reading is a function of the per-domain clauses. When every domain is
"held", the headline's own "if chain held" text carries it. Otherwise the clauses that apply are
printed, one sentence per domain.

### 3.3 Layer A — the headline (exactly one; it *is* the code's row 3, 4 or 5)

Every headline starts with the **confirmatory sentence** of §4. Each framing below gives its
headline sentence, what it claims, what it explicitly does not claim, and the pre-registered text
that licenses the wording.

#### B1 — Positive confirmatory result (row 3: H1 pass ∧ H2 pass ∧ H5 pass)

- **Headline.** "Both confirmatory hypotheses passed: μ's count |U|, which at our initialisation
  orders cells as their mode dimension does, ranked JEPA's benefit over training from scratch within
  domains (H1), and the unstable fraction f predicted its sign (H2). The count also beat each of the
  six pre-registered controls by the pre-registered margin (H5)."
- **Always added: the dimension fact (§1.1) and the W1 sentence (r2 W1, ruling).**
  - "A product of the two dimension counts could beat each one alone, so an H5 pass against
    controls C4 and C5 does not separate stability from dimension."
  - "This grid cannot show the count carrying ranking information beyond its mode dimension,
    which we established from the filed values before any result." Exploratory analysis E1 is
    then reported as computed, with its Δρ̂ and bound; on the complete grid it cannot read
    "beats".
  - "The sign result is the one that is not a dimension ordering by construction, because f
    divides the count by that dimension." This is hedged: f's ordering is not shown to carry
    stability content either. It is only not reducible to n_modes by construction.
- **B1, if chain held.** "The mediator chain held in every domain: |U| ranked the realised
  early-rank slope (L1), and the slope ranked benefit (L2)."
  - *Claimed:* the theory's count, estimated at initialisation, predicted within-domain rank and
    sign of transplant benefit in our grid under pre-registration, beyond six simple controls,
    along the route the theory names. With the dimension limit: the count that starts the route
    orders cells as their mode dimension does.
  - *The held-out confirmation runs first* (ruling 3). Row 3's execution consequence, which 05
    §8.1 lists as optional, is committed under this variant: the pre-registered two-dataset
    held-out confirmation (≤ about 10 GPU-h from the reserve) is filed as an amendment, naming two
    pre-listed alternates with filed predictions before their first GPU run, and its result is in
    before any gauge is claimed. The amendment fixes its pass criterion before those runs. Exactly
    one of the two sub-variants below follows.
  - **B1, if chain held and the held-out confirmation passes.** "A pre-registered confirmation on
    two held-out datasets, filed before their first GPU run, passed [criterion and result]. Within
    the domains and scale tested, |U| is therefore a CPU-only reading for choosing a backbone in
    small-scale transplants, a pre-flight gauge. Here the gauge reads a dimension count; that it
    reads stability beyond dimension is not shown."
    - *Claimed:* the scoped corollary, never framed as compute savings at scale, and resting on
      more than the 24 cells that tested it.
    - *Not claimed:* that the gauge reads stability beyond dimension; any gauge outside the
      domains, the scale and the training regime tested.
  - **B1, if chain held and the held-out confirmation fails or does not run.** "A pre-registered
    confirmation on two held-out datasets, filed before their first GPU run, [failed: criterion and
    result / did not run: reason]. As committed before any result, we therefore claim no gauge.
    The confirmatory result above stands on the 24 cells that tested it."
    - *Claimed:* the confirmatory, H5 and chain results as stated, and the confirmation's result,
      reported in full.
    - *Not claimed:* any gauge or backbone screen; that the failure refutes the grid result (two
      datasets test whether the reading carries over, not whether it held on the grid).
    - A confirmation that never runs (for example because the budget ladder's item 4 dropped it)
      counts as no pass: the gauge was conditional on one.
- **B1, if chain open** (S-C1). "The mediator chain did not hold in every domain [chain clauses], so
  the route by which |U| predicts benefit is not established."
  - *Claimed:* the confirmatory and H5 results as stated. |U| is an empirical predictor of benefit
    in our grid, and at our initialisation it orders cells as their mode dimension does.
  - *Not claimed:* that the theory's mechanism explains the prediction; any gauge; "transports" in
    the theory's sense.
- **Not claimed (both variants):**
  - stability content beyond dimension, in any form (§1.1; the coordinator's ruling of
    2026-11-30). Exploratory analysis E1 cannot read "beats" on the complete grid without exact
    ties in d. In the corner cases where it could, it stays exploratory and is never promoted;
  - anything beyond the three domains, the eight datasets, EMA-teacher I-JEPA-class training and
    the frozen-probe endpoint (the universal non-claims of §4);
  - that L2 is free of the checkpoint-selection coupling (threat I2; exploratory analysis E2
    re-reads it);
  - a backbone mechanism, unless B9 holds;
  - any priority claim without "to our knowledge" (§4).
- **Licensed by:**
  - pr:1943-1944: "The abstract claims a positive result only if H1 **and** H2 both pass, the
    positive branch of the ED §9 tree";
  - 05 §8.1 row 3 ("full positive") and its consequence;
  - for "if chain open", H4's localizing clause (pr:1075-1080), quoted under B3 and B4;
  - for the dimension limit, r2 W1 and the P0 facts in `exploratory-plan.md` §3 (dated
    2026-11-30, before any result);
  - for the gauge and its two sub-variants, rulings 1 and 3 of `pre-result-rulings-2026-11-30.md`
    and 05 §8.1 row 3's execution consequence.

#### B2 — Confirmatory pass, incremental value not established (row 4: H1 pass ∧ H2 pass ∧ H5 ≠ pass)

- **Headline.** "Both confirmatory hypotheses passed (H1, H2): μ's count |U|, which at our
  initialisation orders cells as their mode dimension does, ranked benefit, and f predicted its sign.
  The count did not clear H5 against
  [deciding controls], so its value beyond [them] is not established."
- **B2, if one-epoch parity** (H5 = falsified ∧ C6 among the falsifiers):
  - *Wording.* "A one-epoch rank diagnostic predicted benefit as well as the count or better: the
    one-sided 90 % lower bound on Δρ = ρ_pooled(|U|) − |ρ_pooled(C6)| was ≤ 0. As pre-committed,
    we withdraw the 'before any training' framing. The paper leads with the mediator chain and the
    theory's scope." Name every other falsifier too.
  - *Claimed:* the predictive power we measured is matched by a diagnostic read after one epoch of
    training, so it is not shown to need the a-priori theory.
  - *Not claimed:* "the a-priori theory adds nothing", which reads absence of evidence as evidence
    of absence (r2 F2). Also not claimed: that early collapse dynamics *cause* benefit; "collapse
    dynamics carry the predictive signal" is said only if L2 held in every domain.
- **B2, otherwise** (U1, U2 and the B3 item):
  - *Wording.* "The count's predictive value is not shown to exceed [controls]'s."
  - Per control, by H5's verdict:
    - falsified: "the one-sided 90 % lower bound on its advantage over [c] was ≤ 0";
    - not supported: "it was ahead of [c], with a lower bound above 0, but by less than the
      pre-registered margin of 0.10";
    - with C6 not supported: "ahead of the one-epoch diagnostic by less than the margin". **Never
      "ties"** (ruling B3).
    - A decider whose Δρ̂ or bound is undefined is named as "undefined", not as tied or beaten.
  - If C4 or C5 decides: "This is the outcome Methods §4.2.8 names as likely: within each domain,
    the count is almost a function of its data-side and predictor-side factors."
- **Not claimed (both variants):**
  - any "zero-GPU" or "before any training" gauge;
  - "a one-epoch diagnostic did as well", unless C6 is a falsifier;
  - the printed row-4 label as a finding. At `456537e` the label is true of the H5 at hand and
    names the deciders (§2), but the paper prints its own sentences, which name the same controls
    with their Δρ̂ and bounds. One asymmetry is kept in the code (05 Flag 24): the label says
    control C6 "ties" μ even when C6's Δρ̂ shows it ahead, while it says C1–C5 "tie or beat". The
    paper's parity wording above ("as well as the count or better") covers both.
- **Licensed by:**
  - RD-B10 row 4: "row 4 iff H1 and H2 pass and H5 does not pass (falsified or not supported),
    naming the control(s) that decided it" (amend1:174);
  - pr:1111-1115, H5's falsification: "Any control ties or beats μ. Specifically:
    one-epoch-diagnostic parity kills the 'before any training' headline — the paper then leads
    with the mediator chain and theory scoping". This licenses the reframe only on **parity**, that
    is, on C6 falsifying;
  - controller ruling B3;
  - pr:1943 for the positive confirmatory sentence, which still applies because both pass.

#### B6 — Mixed (row 5: not both confirmatory hypotheses pass)

- **Headline.** "The results are mixed: [confirmatory sentence]." The prereg's word "mixed" is
  kept in every row-5 outcome. The explicit verdicts follow it immediately, so the word cannot
  mislead (§8 Q4, approved).
- **B6, if rank only** (H1 pass, H2 not; S-C3 and D5):
  - "The count |U|, which at our initialisation orders cells as their mode dimension does, ranked
    benefit within domains, but the fraction f did not predict its sign (H2
    [verdict])."
  - Then the W2 sentence: "H1 and H2 test different summaries of μ, which order the cells
    differently within domains (Spearman(|U|, f): 0.220, −0.429 and 0.767 in time series, audio
    and tabular), so a split verdict is a statement about the summary, not only about the theory."
  - If H5 ≠ pass, name the deciding controls. Say "a one-epoch diagnostic matched the count's
    ranking" only if C6 is a falsifier. This is the RQ §5 case "H1 holds, H5 fails"; D5 puts it
    here, not in B2.
  - If H5 passed, it is a secondary result under a mixed confirmatory outcome, followed by the W1
    sentence.
- **B6, if sign only** (H2 pass, H1 not): "The fraction f, the summary that divides out the mode
  dimension, predicted benefit sign, but the count
  |U| did not rank it (H1 [verdict])." Then the W2 sentence. H5 compares the *count* with the
  controls, so under this variant H5 is about the statistic that did not pass H1, and is reported
  as such.
- **B6, if neither** (U5 and others): "Neither confirmatory hypothesis passed."
  - If the chain held in every domain (U5): "Both links held in every domain, yet the count did not
    rank benefit: each link holds at ρ ≥ 0.7, and two correlations of 0.7 do not force the direct
    one above 0 (the 3 × 3 correlation matrix only needs to stay positive semidefinite), so the signal can
    weaken along the chain without contradicting either link."
- **Not claimed:**
  - support from a hypothesis that did not pass;
  - per-domain "μ predicts in [domain]" as a verdict: per-domain estimates are reported as
    descriptions only, since H1 and H2 have no per-domain verdict;
  - "noise-limited", unless B7 says so with its noise variant.
- **Licensed by:**
  - pr:1944: "Everything else is reported as mixed";
  - pr:1933-1934: "both results are stated pass or fail in the abstract";
  - 05 §8.1 row 5 ("Mixed / tabular unresolvable — scoped-validity map");
  - r2 W2 and the ruling for the split sentence.

### 3.4 Layer B — sign testability (B7 or no text)

#### B7 — H2 underpowered (always beside B6, because H2 ≠ pass)

- **Wording.** "H2 was declared underpowered: [fewer than 12 of the [24 / 21] cells were
  sign-resolvable / fewer than 2 domains could be scored / both]. As its falsification clause
  requires, we make no sign-accuracy claim of any kind." Then: "The pre-registration forecast this
  as the likely outcome unless benefits were ≳ 3 points in most cells of at least two domains."
- **B7, if noise above plan** (the resolvable trigger fired, and the median `delta_se` over
  complete cells > 1.5 pts): "The realised per-cell standard errors of Δ (median [x] pts) exceeded
  the planned 0.9–1.5-point envelope. The power design (test n ≥ 1000, five scratch seeds) was
  insufficient against the seed noise we met."
- **B7, if noise within plan** (U7; the resolvable trigger fired, and the median `delta_se` ≤ 1.5
  pts): "The realised standard errors (median [x] pts) were within the planned envelope, so the
  cause is benefit size, not noise. Under the pre-registered interval only about half of the cells
  with a true 3-point benefit resolve at a per-run SD of 1.5 points."
- **B7, if scoring only:** "[n] cells resolved, but fewer than two domains could be scored: [domain:
  reason (edge rule, or the outcome-blind one-sided exclusion)]."
- **Not claimed:** any sign accuracy; that the sign prediction failed; "noise-limited" under the
  within-plan variant; the corrected "≲ 1 pt by design" band (r2 F4).
- **Licensed by:**
  - pr:789-791: "…declared *underpowered* (reported as such, never spun as support)";
  - pr:1941-1942 (the forecast);
  - pr:955-959, the correction of RQ:446: "the unresolvable band is wider than 1 pt. At a per-run
    SD of 1.5 pts, only about half of the cells with a true 3-pt benefit resolve. H2's underpowered
    verdict is the honest outcome when benefits are small".

### 3.5 Layer C — the chain, one clause per domain

The chain is localising, not global (pr:1074). Each domain gets exactly one clause.

#### B3 — Theory-scoping null in a domain (L1 fails: ρ < 0.4 or CI lower bound ≤ 0)

- **Wording.** "In [domain(s)], |U| did not rank the realised early collapse (L1 failed). H4's
  pre-registered reading is a scoping null: 'the theory itself does not transport there'. The source
  paper validates the initialisation-time quantity on tabular data and calls it null on images (07
  D9). The failure is therefore also consistent with our initialisation-time estimator being the
  wrong instrument there, and the design cannot separate the two (§7.2, threat C1). It is not a refutation of
  the theory in its home regime. The mediator chain says which link failed, not why."
- **B3, if anchor OK** (row 1): "Both CIFAR-100 anchor cells' early-rank slopes lie above zero
  (anchor OK). That reduces, but does not rule out, an implementation fault as the cause."
- **B3, if anchor not OK** (D1; anchor OK False or None): "Anchor OK [is false / could not be
  evaluated], so the scoping-null row does not apply (05 §8.1). We report the L1 failure as H4's
  verdict only. The anchors do not make an implementation fault less likely."
- **Not claimed:**
  - that the anchor proves the code sound, or that the domain rather than the code is at fault
    (ruling C4);
  - that the theory is wrong in its home regime;
  - any rescue run: the reserve may only *verify* a failure (row 1's consequence).
  - A priority claim ("a first scoping result") appears only with "to our knowledge".
- **Licensed by:**
  - pr:1075-1077: "L1 fails in a domain (ρ < 0.4 or CI includes 0) → **the theory itself does not
    transport there** (link-1 scoping null…)";
  - 05 §8.1 row 1 and the scorecard's note (`scorecard.py:904-910`);
  - ruling C4;
  - D2: both readings are stated, the prereg's and the instrument reading, because 07 D9 scoped the
    estimator after the prereg's wording was written.

#### B4 — Mechanism-level null in a domain (L1 holds ∧ L2 fails)

- **Wording.** "In [domain(s)], |U| ranked the realised early collapse (L1 held), but early
  collapse did not rank benefit (L2 failed). Early stability, as |U| predicts it, did not rank
  benefit in our grid there. We find no support for it as the mechanism of our grid's backbone
  effects there. With 6–9 cells per domain, this is a failure to find support, not evidence of
  absence."
- **B4, if L1 held in all three domains** (the study-level sentence): "|U|, which here orders cells as
  their mode dimension does, ranked the realised early collapse in all three domains. Read with the
  prereg's mechanism-level clause, early collapse was not the bottleneck for transplant benefit in
  [domain(s)] of our grid." Without L1 holding
  everywhere (S-C2), only the per-domain clause is printed.
- **Not claimed:**
  - "eliminating the leading candidate mechanism" (r2 O2, D4);
  - anything about 2609.31680's forecasting backbones, since our time-series tasks are
    classification;
  - that L2 is free of the I2 coupling (exploratory analysis E2 re-reads it at the fixed horizon).
- **Licensed by:**
  - pr:1077-1079: "L1 holds and L2 fails → **early collapse is not the bottleneck for transplant
    benefit**";
  - 05 §8.1 row 2 ("mechanism-level null");
  - r2 O2's replacement wording.

#### B0 — Chain open in a domain (no localisation)

A domain that is neither a scoping null, nor a mechanism null, nor held. Exactly one of the
following conditionals names the reason; mediation's sentence is added when it applies.

- **B0, if L1 indeterminate or undefined** (U3): "In [domain], L1 was [indeterminate (0.4 ≤ ρ < 0.7
  with CI lower bound > 0) / undefined]: it meets neither pre-registered clause, and the chain
  localises nothing there."
- **B0, if L2 indeterminate or undefined** (L1 held): "In [domain], L1 held but L2 was
  [indeterminate / undefined]: the route from early collapse to benefit is not established there."
- **B0, if mediation failed or is undefined** (L1 held, L2 did not fail): "In [domain], the count's
  own correlation with benefit exceeded the trajectory's by more than 0.1 (mediation failed) [/ the
  mediation check is undefined], so the chain does not carry μ's prediction there."
  - If `mu_beats_trajectory` is true: "The count beat the realised trajectory in every informative
    domain. Per H4's text, this 'would contradict the mediation account itself'. It is flagged and
    reported as exploratory, beside the dimension reading (exploratory analysis E1)."
- **Not claimed:** any localisation; a mechanism-level null; that a non-mediated route is
  established.
- **Licensed by:**
  - the Q5 gloss (pr:1086-1089: "otherwise it is **indeterminate**");
  - the 2026-11-18 ruling on an undefined Spearman, which "meets neither clause";
  - pr:1079-1080 for the exploratory flag.

#### The held clause (no label)

"In [domain], both links held, and the count did not beat the trajectory by more than 0.1." When
every domain is held, the headline's own "if chain held" text carries it: B1's, or the conditional
inside B2 and B6.

### 3.6 Layer D — factorisation (exactly one)

#### B9 — H3 passed

- **Wording.** "H3 passed. Main effects carried at least 60 % of the grid's non-seed benefit
  variance, and μ's predictor-side factor T_b ordered the backbones as the fitted backbone effects in
  at least two of three domains. This is consistent with a backbone-aware mechanism for the
  backbone effects in our grid."
- **Always added (r2 W7).** "T_b orders the backbones B2 > B3 > B1, while the count orders them B1 <
  B2 < B3 within every dataset (Methods §4.2.6). The match is T_b's, not the count's."
- **Not claimed:** a "first candidate mechanism confirmed" for 2609.31680 (O2, D7); that the count's
  backbone order is right.
- **Licensed by:** pr:1022-1026 (H3's prediction); r2 O2's B1 wording; D7 (the mechanism sentence
  needs H3).

#### B5 — Interaction-dominated grid (row 6)

- **Wording.**
  - "The benefit grid was interaction-dominated: backbone × dataset interaction variance exceeded
    the two main effects combined, which falsifies H3 by its first clause."
  - Then the W4 sentence: "Our filed counts are, to within 0.2 % of their variance, additive in log
    across dataset and backbone (§4.2.4), so they cannot follow a benefit grid dominated by
    interactions. The count in general can, so this is a property of our initialisation, not of the
    theory."
  - "In our grid, the backbone effects need an account that carries interactions. The count as
    filed at our initialisation cannot supply it."
  - If the ordering clause also failed, add the B8 ordering sentence.
- **Not claimed:** "structurally incapable"; "factorized theories are ruled out as its mechanism";
  that the theory fails *because of* its factorisation property (r2 W4, O2, D8).
- **Licensed by:**
  - pr:1027-1029: "Interaction variance share exceeds the combined main effects (an
    interaction-dominated grid): μ then fails *for a structural reason the theory itself
    predicts*", narrowed by the W4 ruling to a property of our filed counts;
  - 05 §8.1 row 6.
- **The P0 fact behind "0.2 %."** The two-way interaction share of log |U| over the primary rows is
  0.0080 % in time series, 0.0000 % in audio and 0.1411 % in tabular. It was re-derived for this map
  (§6.2).

#### B8 — H3 neither passed nor interaction-dominated (U6)

- **B8, if falsified by the ordering clause:** "T_b's backbone ordering mismatched the fitted one in
  at least two domains while H1 passed. In the prereg's words, μ predicts, 'but not through its
  claimed factorization'."
- **B8, if not supported:** "H3 was not supported: [the main-effect share was below 0.6 / fewer than
  two domains matched]."
- **B8, if not estimable:** "H3 was not estimable: every variance component was zero." The amendment
  reading RD-B6 is disclosed in the results (results-template report B1).
- **Not claimed:** any backbone-mechanism sentence.
- **Licensed by:** pr:1030-1031 (H3's second clause); pr:1049-1050 and 1063-1064 (not estimable); RD-B6.

---

## 4. Sentences every framing carries

- **The confirmatory sentence (r2 F1).** "Confirmatory results: H1, the within-domain rank of
  benefit by the unstable-mode count |U|, [passed / was not supported / was falsified]; H2, the
  benefit sign from the unstable fraction f, [passed / was not supported / was falsified / was
  declared underpowered]." It comes first in every results statement, abstract included.
  Secondaries come after it (pr:1933-1934).
- **Naming (r2 W2, ruling).** |U| in every H1, H4 and H5 sentence, f in every H2 sentence, and T_b in every H3b sentence.
  "μ" alone names the theory's quantity, never a tested statistic.
- **The dimension sentence (r2 W1, ruling).** Wherever an H5 pass is reported or relied on: "A
  product of the two dimension counts could beat each one alone, so an H5 pass against controls C4 and C5
  does not separate stability from dimension." The dimension reading applies in every domain, not
  only to saturated cells.
- **The dimension fact (§1.1; coordinator ruling, 2026-11-30).** Wherever H1 or H5 is reported as
  passing, or as support: "μ's count, which at our initialisation orders cells as their mode
  dimension does". It is stated as established from the filed values before any result. No
  sentence claims or implies stability content beyond dimension.
- **The gauge sentence (rulings 1 and 3, 2026-11-30).** A gauge, or any "screen backbones on a CPU"
  corollary, is printed only under "B1, if chain held and the held-out confirmation passes", and
  always with "here the gauge reads a dimension count; that it reads stability beyond dimension is
  not shown". Every other framing that mentions a gauge says that none is claimed.
- **The factorisation sentence (r2 W4, ruling).** Wherever the count's additivity is used: the W4
  sentence quoted under B5.
- **Priority (r2 X2, D3).** No "only". Every surviving "first" carries "to our knowledge" and is tied
  to the gate-4 scoop sweep re-run at submission.
- **The comparator (r2 O1).** "Over training from scratch" is reserved for 2609.31680 and for this
  paper's own target. The tabular and EHR papers compare JEPA with other objectives.
- **Universal non-claims** (outline §4, D6):
  - no ImageNet, video or robotics-scale transplants;
  - nothing beyond EMA-teacher I-JEPA-class training;
  - nothing beyond frozen-probe benefit, and no fine-tuning claims;
  - no cross-dataset ranking claims;
  - no planning or world-model claims.

---

## 5. Where every reported case lands

Each case lands in exactly one framing of the layer that decides it. The enumeration in §6 checks
the U, S-C, S-B3, D1 and D5 rows mechanically. The other D rows are wording rules, checked by reading.

| Case | What it is | Lands in | How it is resolved |
|---|---|---|---|
| U1 | H1+H2 pass, links hold, H5 falsified by a control other than C6 | **B2, otherwise** | names the falsifiers; no "one-epoch" wording |
| U2 | H1+H2 pass, links hold, H5 not supported | **B2, otherwise** | "ahead by less than the margin"; never "ties" |
| U3 | L1 indeterminate or undefined somewhere, failing nowhere | **B0** (L1 conditional) | "the chain localises nothing there" |
| U4 | H1 and/or H2 pass while a link fails | **chain layer, B3 / B4 clauses** | clauses stand beside any headline; no "bridge not established" opener |
| U5 | links hold everywhere, H1 and H2 both fail | **B6, if neither** (+ chain-held conditional) | thresholds do not compose |
| U6 | H3 falsified by its ordering clause, not supported, or not estimable | **B8** | the prereg's "not through its claimed factorization" |
| U7 | B7 with realised SEs inside the 0.9–1.5-pt envelope | **B7, if noise within plan** (or scoring only) | the cause is benefit size; never the noise sentence |
| U8 | L1 fails in some domains, L2 fails in an L1-holding one | **chain layer, B3 + B4 clauses** | per-domain clauses; no study-level B4 sentence |
| S-C1 | row 3 with row 1 or 2 | **B1, if chain open** | no route claim, no gauge |
| S-HO | row 3 with the chain held: the held-out confirmation passes, fails or does not run (ruling 3, 2026-11-30) | **B1, if chain held**, split in two (§3.3) | the gauge only on a pass, with the dimension sentence; otherwise the confirmation's result and no gauge |
| S-C2 | mechanism null in one domain while L1 fails or is open elsewhere | **B4** (per-domain clause only) | the study-level sentence needs L1 to hold in all three |
| S-C3 | "H1 holds, H5 fails" is unreachable as RQ names it | **B6, if rank only** | named controls; "one-epoch" only if C6 falsifies |
| S-C4 | what anchor OK shows | **B3** (anchor conditionals) | ruling C4: "reduces, but does not rule out" |
| S-B3 | row 4 fires for any H5 ≠ pass | **B2** (two variants) | the label names the deciders |
| D1 | L1 fails without anchor OK | **B3, if anchor not OK** | reported as H4's verdict, without the scoping row |
| D2 | instrument or transport | **B3** | both readings, quoting H4's text |
| D3 | priority claims | **§4 priority rule** | "to our knowledge"; no "only" |
| D4 | B4's strength | **B4** | O2 wording; "leading" dropped |
| D5 | RQ's B2 entry is H1 only | **B6, if rank only** | the paper follows 05 §8.1 and the code |
| D6 | 2609.16551's scope | **§4 universal non-claims** | dataset reversal under one protocol, not fine-tuning |
| D7 | the backbone mechanism needs H3 | **B9** | the mechanism sentence only when H3 passes |
| D8 | "structurally incapable" | **B5** | the W4 sentence |
| D9 | B7's cause, and "≲ 1 pt" | **B7** (noise variants) + outline §7 item 4 | the prereg's corrected band |

D1–D9 also record disagreements inside `research/question/*` and ED §9 (for example ED §9's "anchor
cell proves our code is sound"). Those files are dated records and are not edited. The paper follows
the prereg, 05 §8.1, the code and the rulings.

---

## 6. Coverage proof

### 6.1 What the script checks, and why that is enough

`scratchpad/V1/enumerate_map.py` (stdlib only; it reads no file at all) re-implements the code's
verdict logic, cites the lines it copies, and enumerates the inputs of §1.

- **A superset of what is reachable.** It treats every verdict as free. In reality some are coupled:
  H1's ρ_dom is the same number as H4's ρ(μ, d), for example. Enumerating more than is reachable
  only makes the check stricter.
- **Per-domain states, reduced exactly.** The 64 per-domain (L1, L2, mediation) states collapse to
  24 classes, because every predicate reads L2 only as holds / fails / other and mediation only as
  ok / not ok. The script checks that this reduction is exact.
- **Three domains as a multiset.** Every predicate reads the domains through "any" or "all", so a
  chain is a multiset of three classes: 2,600 of them, standing for all 262,144 ordered triples.
- **Split loops.** The layers read disjoint inputs, so the loops are split. Layer A and the chain
  layer, with rows 1–5, are enumerated together over the full product. Layer B is enumerated over
  (H2, trigger, SE band), and layer D over (H1, H3). A combination of the full product is mapped
  exactly once per layer iff each projection is, and every case predicate reads one group only.

It checks:

1. exactly one framing per layer and one variant per framing, and exactly one clause per domain;
2. exactly one of rows 3/4/5;
3. which tree rows co-occur with each framing (the "Tree rows" column of §3.2);
4. that every U/C/B3/D1/D5 case is non-empty and lies inside its assigned framing and variant;
5. the identities B1 ⇔ row 3, B2 ⇔ row 4, B6 ⇔ row 5, B3-if-anchor-OK ⇔ row 1, B4 ⇔ row 2,
   B5 ⇔ row 6, and B7 ⇒ B6.

### 6.2 Output

Run on 2026-11-30 from this worktree:
`CUDA_VISIBLE_DEVICES= nice -n 19 uv run --frozen --offline --no-sync python -I -B enumerate_map.py`.

```text
per-domain states: 64 raw -> 24 classes; reduction exact: True
chains: 2,600 multisets of 3 classes = 262,144 ordered raw triples (every predicate reads the domains through any/all, so order is irrelevant)
group sizes: headline x chain 655,200; sign testability 12; factorisation 13
full product covered: 102,211,200 combinations of classes

[1] exactly-one checks (violations, must all be 0):
    layer A not exactly one: 0
    variant A not exactly one: 0
    layer B not exactly one: 0
    layer D not exactly one: 0
    clause not exactly one: 0
    C-HELD != chain_held: 0

[2] tree trio (violations, must be 0):
    not exactly one of rows 3/4/5: 0

[3] framing -> tree rows that always / sometimes co-occur:
    B1                    always [3]       sometimes [1, 2]
    B1-held               always [3]       sometimes []
    B1-open               always [3]       sometimes [1, 2]
    B2                    always [4]       sometimes [1, 2]
    B2-C6                 always [4]       sometimes [1, 2]
    B2-other              always [4]       sometimes [1, 2]
    B6                    always [5]       sometimes [1, 2]
    B6-rank               always [5]       sometimes [1, 2]
    B6-sign               always [5]       sometimes [1, 2]
    B6-neither            always [5]       sometimes [1, 2]
    C-HELD                always []        sometimes [3, 4, 5]
    C-LOCAL               always []        sometimes [1, 2, 3, 4, 5]
    clause B3-anchored    always [1]       sometimes [2, 3, 4, 5]
    clause B3-unanchored  always []        sometimes [2, 3, 4, 5]
    clause B4             always [2]       sometimes [1, 3, 4, 5]
    clause B0             always []        sometimes [1, 2, 3, 4, 5]
    clause HELD           always []        sometimes [1, 2, 3, 4, 5]
    B9                    always []        sometimes []
    B5                    always [6]       sometimes []
    B8                    always []        sometimes []

[4] report cases: combinations hit, and hits outside the assigned framing/variant:
    U1      layer A -> B2       B2-other         hits       12  outside 0
    U2      layer A -> B2       B2-other         hits       36  outside 0
    U3      layer C -> C-LOCAL  B0               hits  273,168  outside 0
    U4      layer C -> C-LOCAL                   hits  224,784  outside 0
    U5      layer A -> B6       B6-neither       hits      336  outside 0
    U6      layer D -> B8                        hits        7  outside 0
    U7      layer B -> B7       not B7-noise     hits        3  outside 0
    U8      layer C -> C-LOCAL  B3+B4            hits   63,504  outside 0
    S-C1    layer A -> B1       B1-open          hits    2,936  outside 0
    S-C2    layer C -> C-LOCAL  B4               hits  136,080  outside 0
    S-C3    layer A -> B6       B6-rank          hits  140,400  outside 0
    S-C4    layer C -> C-LOCAL  B3               hits  367,920  outside 0
    S-B3    layer A -> B2       B2-other         hits   31,200  outside 0
    D1      layer C -> C-LOCAL  B3-unanchored    hits  245,280  outside 0
    D5      layer A -> B6       B6-rank          hits   93,600  outside 0

[5] identities (violations, must be 0):
    B1 <=> row 3: 0
    B2 <=> row 4: 0
    B6 <=> row 5: 0
    B3 anchored <=> row 1: 0
    B4 <=> row 2: 0
    B5 <=> row 6: 0
    chain held but row 1 or 2: 0
    B7 without B6: 0

variant counts (headline x chain group; B and D groups):
    B1-held 3, B1-open 7,797, B2-C6 15,600, B2-other 31,200, B5 3, B6-neither 327,600, B6-rank 163,800, B6-sign 109,200, B7-noise 2, B7-scoring 2, B7-size 2, B8 7, B9 3, tested 6

RESULT: PASS
```

**How to read it.**

- **"Hits" are counts of enumerated combinations of verdict classes.** They are not probabilities
  and say nothing about which outcome is likely: the enumeration weights every verdict state
  equally, reachable or not. A count only shows that a case is non-empty, and "outside 0" shows
  that it never leaves its framing.
- **Layers B and D appear with no rows 1–5 in block [3].** They are enumerated in their own groups,
  as the docstring explains. By the factorisation, each of their framings co-occurs with every
  combination of rows 1–5 that the headline × chain group reaches. B7 is the exception: H2
  underpowered forces row 5, which is the "B7 without B6: 0" line.
- **The script is not part of the repository.** It lives in the session scratchpad
  (`/tmp/claude-1000/.../scratchpad/V1/enumerate_map.py`), which a reboot clears. The V1 report asks
  the controller whether to keep a copy beside this map. It is pure stdlib and reads no file, so
  it can be re-run anywhere.

The P0 facts quoted in this map come from `scratchpad/V1/p0_facts.py`, which reads only the 24
primary rows of `prereg/predictions-v1.csv`:

```text
W2: ts n=9 rho=0.220; audio n=6 rho=-0.429; tab n=9 rho=0.767
W4: ts dataset=0.92573 backbone=0.07419 interaction=0.000080 (0.0080 %)
    audio dataset=0.00000 backbone=1.00000 interaction=0.000000 (0.0000 %)
    tab dataset=0.64963 backbone=0.34896 interaction=0.001411 (0.1411 %)
```

---

### 6.3 A second check: every abstract assembly fits 250 words

Layering trades seven fixed abstracts for assemblies, so the word budget has to be checked over
every assembly the framings allow. `scratchpad/V1/abstract_words.py` (stdlib only; it reads
`drafts/abstract.md` and no result) counts each blockquote block and enumerates the assemblies:
which headline; whether B7 can sit beside it; which chain blocks; which H3 block. It then
applies the abstract's overflow steps in order: (a) drop B8 and the B7 cause conditionals; (b)
merge two or more chain blocks into the combined block; (c) shorten the release sentence. Run on
2026-11-30, its output was:

```text
block words: opening 104, conf 28, release 21, B1 42, B1-held 19, B1-open 18, B2 41, B2-C6 19, B6 11, B6-rank 27, B6-sign 18, B6-nh 15, B7 19, B7-exc 8, B7-win 15, B3 29, B4 27, B0 15, chain 24, B9 21, B5 21, B8 9
| Headline | Assemblies | Smallest (no chain, B7 or H3 block) | Largest as written | Largest after the overflow steps | Steps needed |
|---|---|---|---|---|---|
| B1 held | 3 | 214 | 235 | 235 | - |
| B1 open | 21 | 213 | 305 | 249 | -,a,ab,abc,ac |
| B2 | 24 | 194 | 286 | 250 | -,a,ab |
| B2 + C6 | 24 | 213 | 305 | 249 | -,a,ab,abc,ac |
| B6 rank | 96 | 191 | 317 | 249 | -,a,ab,abc,ac |
| B6 sign | 24 | 182 | 274 | 247 | -,ab |
| B6 neither | 84 | 164 | 290 | 249 | -,a,ab |
| B6 neither, held | 12 | 179 | 234 | 234 | - |
worst assembly after the overflow steps: 250 -> FITS
```

So the largest assembly is 250 words after the overflow steps. Any edit to an abstract block
needs the script re-run.

**Re-run after the held-out split (2026-11-30, task A4).** The abstract's "chain held" block is
now two blocks (§3.3): the held-out confirmation passed (29 words, with "here the gauge reads a
dimension count") or failed or did not run (22 words). The C6 block says "matched or beat" (17
words). The archived script, now at `docs/paper/branch-map-v2-evidence/abstract_words.py`, was
re-run unchanged, and a copy extended by the one new headline gave the extra row:

```text
block words: opening 104, conf 28, release 21, B1 42, B1-held 29, B1-hofail 22, B1-open 18, B2 41, B2-C6 17, B6 11, B6-rank 27, B6-sign 18, B6-nh 15, B7 19, B7-exc 8, B7-win 15, B3 29, B4 27, B0 15, chain 24, B9 21, B5 21, B8 9
| B1 held | 3 | 224 | 245 | 245 | - |
| B1 held, held-out failed | 3 | 217 | 238 | 238 | - |
| B2 + C6 | 24 | 211 | 303 | 249 | -,ab,abc,ac |
worst assembly after the overflow steps: 250 -> FITS
```

The other rows are unchanged. The largest assembly is still 250 words.

---

## 7. Labels and the LaTeX build

- `build.py` reads `[BU]\d`, so B0, B8 and B9 parse, and `--branch all` boxes them. But its
  `BRANCHES` list (line 45) is B1–B7, so `--branch B8` is rejected. Extending `BRANCHES` to B0–B9 is
  requested from the build's owner. Until then, a single-framing build of B0, B8 or B9 is not
  possible, and `--branch all` is unaffected.
- Variants are conditionals (`<!-- B2, if … -->`). `build.py` keeps a conditional in its labelled box
  in every build that selects its parent branch, because the branch alone does not decide it.
- The drafts use explicit closing markers (`<!-- /B# -->`) wherever an alternative spans more than
  one paragraph.
- The abstract's combined chain block is marked `<!-- B3, B4, B0, if … -->`. `parse_marker` reads it
  as a conditional on the set {B3, B4, B0}, so it is boxed in `--branch all` and kept with any of
  the three.
- **A collision to keep in mind.** In paper prose, B1, B2 and B3 are the **backbones** (Methods
  §4.1.3). Branch labels appear only inside HTML comment markers and in planning files (this map and
  the outline), never in paper text.

---

## 8. Questions, recommendations and the investigator's answers

All six recommendations below were **approved by the investigator on 2026-11-30**, before any final
result (`pre-result-rulings-2026-11-30.md`): Q1 by ruling 1, and Q2–Q6 with the map itself by
ruling 2. (Ruling 2 speaks of "the five answers in map §8": Q2–Q6, since ruling 1 settles Q1.
That is this map's reading of the count; the investigator did not list the questions.) Each
question keeps its original wording, as the record of what was approved; the line under it gives
the answer.

1. **Does the gauge corollary need the chain to hold?** *Recommendation: yes.* B1 claims the gauge
   only "if chain held". Under "if chain open", |U| still predicted (H1, H2 and H5 passed). But the
   decision memo's framing makes the gauge a corollary of the theory transporting (change 8), and
   with a link failing, the dimension reading is as good an explanation as the theory. A second
   question follows from the dimension fact (§1.1): should the gauge survive at all, when at our
   initialisation it reads a dimension count? *Recommendation: keep it only under "B1, if chain
   held", always with the sentence "here the gauge reads a dimension count; that it reads
   stability beyond dimension is not shown", and prefer title T1 over T2 ("μ Before You Train"),
   whose marquee would overstate it.
   **Approved 2026-11-30 (ruling 1).** The gauge appears only under "B1, if chain held",
   always with the dimension sentence, and the title is T1 under every outcome. Ruling 3 adds a
   condition: the pre-registered two-dataset held-out confirmation runs first, and the gauge is
   claimed only if it passes (§3.3).
2. **Where should B2 split?** r2 F2 splits it into "C6 decided" and "a CPU control decided".
   *Recommendation: split on parity instead* (H5 falsified with C6 among the falsifiers, against
   everything else). The prereg's reframe is licensed by parity, and C6 "not supported" means μ was
   *ahead* of C6, just by less than 0.10. Under r2's split, that case would print the parity reframe,
   which the ruling forbids ("never 'ties'"), and U2 would straddle both variants.
   **Approved 2026-11-30 (ruling 2):** split on parity.
3. **The rule that decides B7's cause.** *Recommendation:* the median of `delta_se` over complete
   primary cells, against the planned 1.5-point upper edge. This is the quantity the 0.9–1.5-pt
   envelope was stated in (RQ:445, ED:545), a median is robust to one wild cell, and the rule is
   fixed here, before any SE is seen.
   **Approved 2026-11-30 (ruling 2):** the median `delta_se` against 1.5 points.
4. **"Mixed" when neither confirmatory hypothesis passes.** The prereg calls every non-positive
   outcome "mixed" (pr:1944), which reads oddly when both fail. *Recommendation: keep the word*,
   followed at once by both explicit verdicts. Changing it would be a deviation from the frozen text
   to protect a framing.
   **Approved 2026-11-30 (ruling 2):** "mixed" is kept, followed by both verdicts.
5. **The RQ §5 "H1 holds, H5 fails" case (S-C3, D5).** *Recommendation:* B6-rank, as the code and 05
   §8.1 compute it, with the C6 wording only on parity. RQ §5's table stays a dated record.
   **Approved 2026-11-30 (ruling 2):** B6-rank.
6. **What if exploratory analysis E1 reads "beats"?** On the complete grid it cannot without exact
   ties in d, but it can with ties (bound 0.107) or if time series loses weight (bound 0.172)
   (§1.1). V4's reading rule then says "the filed count ranks benefit beyond what n_data · n_pred
   explains", which sits awkwardly beside the ruling that no framing implies content beyond
   dimension. *Recommendation:* the results template prints V4's sentence verbatim as
   exploratory (T-E1-1), with the corner condition that made it reachable named in the same
   sentence, and no framing quotes or relies on it. The ruling governs the framings; E1's own
   report is not a framing.
   **Approved 2026-11-30 (ruling 2):** T-E1-1 verbatim, exploratory, relied on by no framing.
