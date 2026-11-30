# P4 phase gate: the decisions waiting for you

**Status: DRAFT, 2026-11-30 (fleet agent G, for the controller).** Nothing on this page is
decided. Every recommendation waits for your answer, and where a recommendation is the
controller's *provisional* ruling, the page says so. No interim result number appears here. Only
P0 facts (values filed before any training) and engineering facts (hours, watts, counts of runs)
are quoted.

**How to use it.** Read §1, one paragraph. Skim the table at the top of §2. Then answer the 10
questions of §4, in 3 calls. One question (Q5) accepts all 16 routine items at once. Calls 1 and 2
do not depend on P4 ending; asking them **now**, before the P4 interim peek exists, keeps the
paper's framing blind to it.

**Abbreviations.** pr = `prereg/preregistration.md` (the frozen pre-registration). am1 = amendment
1 (`prereg/amendment-1-g3-grid-freeze.md`). RD-xx = one of am1's 30 frozen "readings", each a
single fixed interpretation of an ambiguous prereg sentence. SDD ledger =
`.superpowers/sdd/2026-11-19-phase3-grid-stack/progress.md`. paper-drafts = the shared docs
worktree `.claude/worktrees/paper-drafts` (branch `paper/drafts-r2`, HEAD `85ec760`). "Entry N" =
`results/gate-ledger.md`. Entry 17 will be this gate's entry.

---

## 1. Where the study stands

The study asks whether μ, a quantity from the Drive-vs-Decay theory of JEPA training dynamics
(arXiv:2610.02344) that is computed at initialisation, before any training, predicts how much JEPA
pretraining (a self-supervised method that learns by predicting hidden parts of the input in a
learned feature space) helps over training from scratch, within each domain of a 24-cell grid
(8 datasets in 3 domains × 3 backbones). Phases P1–P3 of the training grid are done and gated
(Entries 8, 15 and 16; 19.14 GPU-h spent of the 300 GPU-h budget at the P3 gate, projected total
67.14 h). **P4** (SpeechCommands, 54 queue rows) **is running** at `main` `5b64eab`. It was
relaunched on 2026-11-30 at 08:39Z after a 200 h dead-queue outage, has halted twice since (a
firmware power clamp on the GPU, then a lost charger) and was on row 5 of 54 at about 11:35Z.
**Four finished, reviewed branches wait to merge after P4:** `fix/det-capture` (the
determinism-capture fix), `paper/figures` (the figure pipeline), `fix/analysis-prereg` (the
analysis code aligned with the pre-registration; X103 landed on it at 11:37Z) and `paper/drafts-r2`
(the paper drafts, the audits, the branch map and the exploratory plan). **No final result exists:**
no H1–H5 verdict has been computed, and the only outcome-bearing reads are the P2 and P3 interim
peeks, which are powerless by rule. **The headline fact for this gate comes from P0**, the μ values
filed before any training: within every domain, μ's unstable-mode count |U| never orders two cells
differently from their mode dimension n_modes = n_data × n_pred (the number of data-mode ×
predictor-mode pairs). It only breaks ties that n_modes leaves (none in time series, 3 in audio, 1
in tabular). **So at our initialisation, |U| ranks cells as their dimension does, whatever the
grid shows,** and no outcome can show μ's count carrying stability information beyond dimension.

---

## 2. The decisions

**27 decisions: 18 can be batched, 9 need your own judgment.** "Batchable" means the
recommendation follows from rules you have already set (the prereg text, your earlier rulings,
disclosure over silence), so a single "accept all" is safe. "Judgment" means it shapes what the
paper claims, sends something outside this laptop, says how the AI operation is disclosed, or
touches your own boundary on background services. Those are asked one by one.

Ordering principle: groups run from the most consequential (what the paper can claim at all) to
the least (housekeeping). Inside a group, the riskiest item comes first.

| # | Decision | Type | Recommendation, short | Asked in |
|---|---|---|---|---|
| **1** | **The pitch under the dimension fact: gauge and title** | judgment | gauge only under "B1, chain held", with the dimension sentence; title T1 | Q1 |
| **2** | **Approve branch map v2 and its answers** | judgment | approve, with the 5 recommended answers | Q2 |
| **3** | **Pre-commit the held-out confirmation** | judgment | yes, decided now, before results | Q3 |
| 4 | P4 gate verdict, row-3 throughput review, P5 launch | batchable (asked alone) | pass; merge; make check; P5 smoke; P5 under the thermal rule | Q9 |
| 5 | Merge the four branches, in order | batchable (asked alone) | merge between P4 and the P5 smoke | Q9 |
| 6 | A3: H1 also needs a positive pooled estimate | batchable | confirm (controller's provisional ruling) | Q5 |
| 7 | A1: the budget-censored flag, and the hard ceiling | batchable | confirm (controller's rulings) | Q5 |
| 8 | A2: report the realized unstable count | batchable | confirm (controller's ruling) | Q5 |
| 9 | A4, B3 label, C4 docstring | batchable | confirm (controller's rulings) | Q5 |
| 10 | N1: which kNN Spearman is reported | batchable | keep the code's reading, disclose | Q5 |
| 11 | Export the hand-counted "◆" fields | batchable | yes, export-only, before P7 | Q5 |
| **12** | **The push to the private GitHub remote** | judgment | push before the P4 interim, again after the merges | Q4 |
| **13** | **Remote public, supplement, at submission** | judgment | not due; decide at submission | not asked now |
| **14** | **How the paper names the AI operator** | judgment | name Claude explicitly, role "the controller" | Q6 |
| **15** | **Entry 7's message: quote or paraphrase** | judgment | paraphrase; the released ledger keeps the words | Q7 |
| **16** | **The delegated confirmations, open since Entry 7** | judgment | close as "delegated, not re-read, disclosed" | Q8 |
| 17 | ADJ-1b: where derived-file hashes are recorded | batchable | derived.csv is the record; mirror its hash at each gate (provisional) | Q5 |
| 18 | ADJ-1 to ADJ-5: five wording conflicts | batchable | accept, with the follow-up edits | Q5 |
| 19 | Disclosure-only deviations (#9, #29, #33, #56, B1/B2, N2–N5) | batchable | disclose; no amendment | Q5 |
| 20 | Appendix A's account of why the det-capture fix is not an amendment | batchable | agree | Q5 |
| 21 | Entry 17 corrections: errata 1–9 and two scope fixes | batchable | record them, append-only | Q5 |
| 22 | The 2026-11-30 scoop sweep | batchable | clean | Q5 |
| 23 | Root-only items open since Entry 7 | batchable | close two; avoid system updates until P6 ends | Q5 |
| 24 | P0 values may appear in paper text | batchable | yes | Q5 |
| 25 | No further exploratory analyses (threats I2/I3) | batchable | none beyond E1–E5 | Q5 |
| 26 | Pre-approve E5's conditional GPU re-measurement | batchable | yes, ≤ 2 GPU-h, only if E5's log check flags cells | Q5 |
| **27** | **A warn-only queue check at login** | judgment (your boundary) | add it; it never relaunches anything | Q10 |

How the answers flow into the gate:

```mermaid
flowchart TD
    accTitle: Order of the P4 gate
    accDescr: Calls 1 and 2 can be answered while P4 runs. The push happens before the P4 interim. After P4 exits, the checklist and interim run, call 3 is asked, Entry 17 is committed, the branches merge, the full test suite runs, the P5 smoke runs, and P5 starts only if the smoke passes.

    NOW["Now, while P4 runs:<br/>call 1 (framing, push) and call 2 (batch, AI disclosure)"]
    PUSH["Push main and the four branches<br/>(receipt before any P4 interim)"]
    END["P4 queue exits"]
    CHK["05 §5.5 checklist,<br/>then the read-only P4 interim (powerless)"]
    Q3C["Call 3: gate verdict (Q9), login check (Q10)"]
    E17["Entry 17 committed:<br/>ruling, incidents, errata, confirmed rulings"]
    MRG["Merge: fix/det-capture → paper/figures →<br/>fix/analysis-prereg → paper/drafts-r2"]
    MC["make check on the merged head (GPU idle)"]
    SMK{"P5 smoke<br/>(first CUDA SDPA bitwise check)"}
    P5["P5 starts under the thermal relaunch rule"]
    STOP["Stop and report"]

    NOW --> PUSH --> END --> CHK --> Q3C --> E17 --> MRG --> MC --> SMK
    SMK -->|pass| P5
    SMK -->|fail| STOP
```

### Group 1 — What the paper can claim (judgment)

#### D1. The pitch under the dimension fact: is there a "gauge", and which title?

- **The question.** The paper's most attractive corollary is a *gauge*: compute μ on a CPU before
  training and use it to pick a backbone. Given the dimension fact (§1), should the paper offer
  that gauge at all, and under which title?
- **Why it matters.**
  - The dimension fact holds under every outcome, because it is a property of the filed P0
    values. If H1 (the within-domain rank of benefit by |U|) passes, the strongest honest sentence
    is "μ's count, which at our initialisation orders cells as their mode dimension does, ranked
    benefit".
  - Exploratory analysis E1 compares |U| with n_modes directly. On the complete grid it cannot
    reach its "beats" margin: its largest possible value is 0.096 against a 0.10 margin, unless
    the benefits tie exactly. So no result can show stability content beyond dimension.
  - A gauge headline, or title T2 (**"μ Before You Train: A Pre-Registered Cross-Domain Test of
    JEPA's Stability Theory as a Transplant Gauge"**), would promise more than a dimension count.
  - The sign test H2 uses f = |U| / n_modes, which divides the dimension out. It is the one
    confirmatory statistic that is not a dimension proxy by construction. That f's ordering
    carries stability content is not shown either, so the paper must hedge it.
- **Options.**
  - (a) Keep the gauge only under "B1, chain held" (every confirmatory and secondary test passes
    and the mediator chain holds in every domain), always with the sentence "here the gauge reads
    a dimension count; that it reads stability beyond dimension is not shown". Title T1:
    **"Does a Stability Ratio Predict When JEPA Pretraining Helps? A Pre-Registered Test of
    Drive-vs-Decay Beyond Its Home Regime"**.
  - (b) Drop the gauge under every outcome. Title T1.
  - (c) As (a), but allow T2 when B1 holds with the chain.
- **Recommendation: (a).** This is the controller's provisional acceptance of branch map §8,
  question 1.
- **Cost if wrong.** If (a) still reads as overclaiming to a referee, one contribution item and
  one paragraph come out at the M7 pass (hours). Under (c), the title itself overstates a
  dimension count, which a referee would likely attack first.
- **Source.** paper-drafts `docs/paper/branch-map-v2.md` §1.1 and §8 Q1;
  `docs/paper/drafts/reports/2026-11-30-branch-map-v2-report.md` §12 concern 5;
  `docs/paper/exploratory-plan.md` §3; `docs/paper/outline.md` title table (T1–T5); SDD ledger
  2026-11-30, "KEY P0 FACT" and "V1 committed as 85ec760".

#### D2. Approve branch map v2 as the pre-result guide from verdicts to words

- **The question.** Do you approve branch map v2, which fixes in advance which sentences the
  paper prints under each possible set of verdicts, together with the rulings and the five other
  answers it relies on?
- **Why it matters.**
  - The scorecard (the analysis code that computes the verdicts) evaluates six "tree rows"
    independently and prints every row whose condition holds. The old outline branches B1–B7
    assumed a sequence: check link L1, then L2, then H1 and H2, then H5.
  - So rows can co-occur, and 11 reachable combinations of verdicts had no branch: U1–U8 from the
    abstract/discussion report, and S-C1–S-C3 from the results-template report. Some branch names
    also promised more than the code checks.
  - v2 derives the framings from the code's own conditions, in four layers. Each realized outcome
    picks exactly one framing per layer:
    - the **headline**: B1 positive, B2 (both confirmatory tests pass but H5, the comparison
      with six simple controls, does not) or B6 mixed;
    - **sign testability**: B7, H2 underpowered;
    - the **mediator chain**, one clause per domain: B3 (L1 fails), B4 (L1 holds, L2 fails), B0
      (open) or held;
    - **factorisation**: B9 (H3 passed), B5 (interaction-dominated) or B8 (otherwise).
  - A script enumerates every combination the code can output and checks that each lands in
    exactly one framing per layer. It passed. Approving the map *before any final result* is
    what makes the paper's wording blind to the outcome.
- **What you approve with it.**
  - **Ruling C4 (paper side).** "Anchor OK" means both CIFAR-100 anchor cells' early-rank slopes
    lie above zero. It *reduces, but does not rule out*, an implementation fault. The research
    question §5 and experiment design §9 said the anchor "proves" the code sound. They are dated
    records and stay unedited; the paper follows the ruling.
  - **Ruling B3 (paper side).** B2 always names the control(s) that decided H5. "A one-epoch
    diagnostic tied μ" is said only when control C6 (the one-epoch rank slope) is among the
    falsifiers.
  - **The C1–C3 resolutions.** B1 is exactly tree row 3, with an "if chain held / if chain open"
    conditional. A mechanism-level null in one domain gets a per-domain clause only. The research
    question's "H1 holds, H5 fails" lands in B6.
  - **The five remaining open answers** (map §8, Q2–Q6):
    - Q2: split B2 on *one-epoch parity* (H5 falsified with C6 among the falsifiers), not on
      referee r2's "C6 decided" against "a CPU control decided";
    - Q3: B7's cause is decided by the median per-cell standard error of the benefit Δ over the
      complete primary cells, against the planned 1.5-point upper edge. This rule is fixed now,
      before any standard error is seen;
    - Q4: keep the prereg's word "mixed" even when both confirmatory tests fail, followed at once
      by both verdicts;
    - Q5: the research question's "H1 holds, H5 fails" case is B6, "rank only", as the code
      computes it;
    - Q6: if E1 ever reads "beats" (only possible in the corner cases of D1), its sentence is
      printed verbatim as exploratory, with the corner condition named, and no framing relies on
      it.
- **Options.** (a) Approve the map with all of the above. (b) Adopt the map now, but go through
  the five answers with the controller before P7. (c) Not yet; keep the old outline.
- **Recommendation: (a).** The controller accepts all six map answers, C4 and B3 provisionally.
- **Cost if wrong.** A different ruling later means rewording the B2, B3 and anchor text in five
  drafts: hours. A ruling made after results exist would make the framing depend on the outcome,
  which is exactly what the map exists to prevent.
- **Source.** `branch-map-v2.md` §0, §3, §5 and §8; branch-map-v2 report §2–§3 and §10–§12;
  `2026-11-30-results-template-report.md` §2 (B3, C1–C4);
  `2026-11-30-abstract-discussion-conclusion-report.md` §3–§4 (U1–U8, D1–D9); SDD ledger,
  "PROVISIONAL RULINGS" and "V1 committed as 85ec760".

#### D3. Pre-commit now whether a full positive triggers the held-out confirmation

- **The question.** If the outcome is B1 with the chain held, should the pre-registered
  two-dataset held-out confirmation run before any gauge is claimed?
- **Why it matters.**
  - 05 §8.1 row 3 lists it as *optional*. It costs up to 10 GPU-h from the reserve, through a new
    amendment that names two pre-listed alternate datasets (they already have filed predictions)
    before their first GPU run. It is also the first item the budget ladder drops (05 §5.6 item 4).
  - Nobody has decided whether it runs. Deciding now is blind. Deciding after P7 would make an
    extra run depend on the outcome, which a referee can question.
  - It matters only if D1 keeps a gauge.
- **Options.** (a) Pre-commit now: if B1 with the chain held, run it before any gauge claim; if it
  fails, no gauge. (b) Never run it. (c) Decide after P7.
- **Recommendation: (a).** There is no controller ruling; this is the page's recommendation. The
  budget projection at the P3 gate leaves room (67.14 h projected against the 240 h line).
- **Cost if wrong.** (a) costs up to 10 GPU-h, one amendment and some calendar days after P7. (b)
  or (c) leave any gauge resting on the same grid that produced it.
- **Source.** `docs/architecture/05-experiments.md` l.1324 (row 3's consequence) and l.1176
  (ladder item 4); `branch-map-v2.md` §3.3, B1; paper-drafts
  `docs/paper/drafts/reports/2026-11-30-introduction-report.md` concern 10.

### Group 2 — The gate itself and what follows (batchable; asked on its own as Q9)

#### D4. Pass the P4 gate, accept the row-3 throughput review, and start P5

- **The question.** When P4's 54 rows end, should the gate pass and P5 start?
- **Why it matters.**
  - The gate is 05 §5.5's checklist: completeness, audit flags, the seed-SD review trigger, the
    budget projection, thermal/throughput, the scoop watch, and the read-only interim.
  - **Item 5 already has an event.** Row 3 (`p4-sc35-b2-jepa-s0-lrA`) halted the queue on
    throughput (ratio 0.2455 of its reference) after a firmware power clamp (§3.1). The controller
    found an environmental cause. It ruled the row valid, because an LR-sweep point trains a fixed
    20 epochs at any speed. It relaunched once the GPU's power limit was back at 35 W. Your gate
    ruling covers that review, as at Entries 15–16.
  - The interim at this gate is the first one with a complete audio domain, since SpeechCommands
    is P4's dataset. Like P2's and P3's, it is powerless.
  - P4 will likely end on a later UTC date than 2026-11-30, so the gate may run its own scoop
    sweep. Its ruling goes with this question, as at Entries 15–16. D22 covers only the
    2026-11-30 sweep.
- **Recommendation, if the checklist is clean:**
  1. pass;
  2. commit Entry 17 with the scoop record, the incidents and the `derived.csv` mirror line (D17);
  3. merge the four branches (D5);
  4. run `make check` on the merged head while the GPU is idle;
  5. run the P5 smoke, which is the first CUDA run of the new attention bitwise check;
  6. start P5 with `--lid inhibit`, under the thermal relaunch rule (§3.1);
  7. prune the smoke `.pt` files after the pass (your standing rule).

  Any failure stops and is reported. **Two controller checks before the smoke:**
  - whether the merged code changes the environment fingerprint; if it does, the baseline is
    re-recorded with a ledger entry, as at Entry 13;
  - that 05 §4.4's clause on a new `code_commit` does not block the P5 launch. The appendix author
    judged that it "probably concerns re-runs only"; this is not verified.
- **Options.** (a) As recommended. (b) The same, but P5 waits until you have improved the cooling
  (§3.1). (c) Record the gate and stop: merge nothing, start nothing.
- **Cost if wrong.**
  - Starting P5 while the clamp can recur costs time on epoch-bounded rows.
  - On an Arm S row (supervised from scratch, stopped by a GPU-seconds cap matched to JEPA's
    compute), a clamp means fewer epochs, which is a hit to validity. The relaunch rule
    guards the *start* of Arm S rows, not a clamp that begins in the middle of one. P5 is the
    tabular phase (162 rows) and holds many Arm S rows.
  - Waiting for a physical fix costs calendar days.
- **Source.** `05-experiments.md` §5.5; Entries 15–16 (format and precedent);
  `entry17-incident-draft.md`, "Incident 2"; SDD ledger 2026-11-30 10:25Z and 10:26:53Z;
  paper-drafts `docs/paper/drafts/reports/2026-11-30-appendix-preregistration-report.md` §3 Q6.

#### D5. Merge the four finished branches between P4 and the P5 smoke

- **The question.** Merge into `main`, in the order `fix/det-capture` → `paper/figures` →
  `fix/analysis-prereg` → `paper/drafts-r2`?
- **Why it matters.** A merge moves `main`'s HEAD. A running queue refuses that, so merges can
  happen only between phases. P5's smoke must then run on the exact merged commit.
  - **`fix/det-capture`** (`fa5182f..195104c`, 12 commits): the determinism-capture fix, plus X101,
    which repairs a test that has failed on `main` since 2026-11-21. **You already approved this
    merge** at Entry 16 ("merged after P4 and before the P5 smoke").
  - **`paper/figures`** (`3e75bfc`): the figure pipeline. Reviewed and re-reviewed, approved.
  - **`fix/analysis-prereg`** (built on `paper/figures`): the X102 analysis fixes (D6–D9),
    reviewed and approved at `5fbc797`. **It now ends at `456537e`**: X103 (label fixes and the
    scorecard-header disclosure for #24, #29, #33, #38, #56 and N4) landed at 11:37Z. The sources
    read for this page do not say whether X103 has been reviewed.
  - **`paper/drafts-r2`** (`85ec760`): drafts, audits, the adjudication edits to specs 03, 07 and
    99, the branch map and the exploratory plan.
  - **No branch changes a file the frozen manifest certifies.** Checked for this page: no changed
    path of any of the four branches appears in `prereg/MANIFEST-v1.1.sha256`.
- **Known work at the merge.**
  - `99-redteam-report.md` will conflict. Resolve it as §10.6 first, then "Adjudications
    2026-11-30".
  - The analysis merge changes the export schemas (`benefit.csv` gains 2 columns,
    `predictors.csv` 3). The scorecard exports and figures must be regenerated, and the results
    template re-verified against the new code.
- **Recommendation: merge in that order.** This is the controller's plan.
- **Cost if wrong.** A merge defect is caught by `make check` before the smoke. Not merging means
  P5 runs with the old, blind determinism capture, and the analysis fixes wait.
- **Source.** SDD ledger 2026-11-30 ("fix/det-capture is DONE", "MERGE NOTE", "Task X102:
  complete", merge order); Entry 16 open items; `task-X102-report.md` §5 concerns 1 and 5;
  `git log fix/analysis-prereg`.

### Group 3 — The analysis code must compute what the prereg says (batchable)

*Background.* On 2026-11-30, two independent reads of the analysis code against the
pre-registration found 11 discrepancies, then 6 more. The audit found 62 of 72 statements
matching; the others are below and in D19. The fixes were built blind to final results (none
exists) on `fix/analysis-prereg` (X102). **One caveat, stated plainly:** the rulings were made
after the P2 and P3 interim peeks existed. Each one either makes the code follow the frozen text,
or only makes a test stricter, or only adds a disclosure, which limits how much those peeks could
matter.

#### D6. A3: H1 passes only if the pooled estimate is also above zero

- **The question.** Should H1 pass only when the pooled estimate is > 0 *and* its 95 % CI's lower
  bound is > 0, as the prereg text says?
- **Why it matters.**
  - The code at `5b64eab` checked only the lower bound. A probe showed a pass with a *negative*
    pooled estimate in an odd corner: two domains at ρ ≥ 0.5, the third at ≤ −0.83, and a
    percentile CI lying wholly above a non-positive point.
  - It is the **only** finding that can change a confirmatory verdict. The fix is commit `983e831`.
- **Options.** (a) Confirm: stricter, and matches the text. (b) Keep lower-bound-only, as a
  disclosed deviation from the text.
- **Recommendation: (a)**, the controller's provisional ruling A3.
- **Cost if wrong.** H1 is marginally stricter than the old code, and only in that corner.
- **Source.** results-template report §2 A3; paper-drafts
  `docs/audits/2026-11-30-analysis-prereg-fidelity.md` §2.1 (#4); SDD ledger "PROVISIONAL
  RULINGS"; `task-X102-review.md` §2 A3.

#### D7. A1: the promised budget-censored flag, and what counts as "the cap"

- **The question.** Confirm how the flag that pr:2031–2032 promises is computed. That sentence
  says a cell where every Arm S seed hits the cap is flagged "budget-censored", and no code
  computed it.
- **Why it matters.** It is disclosure only and changes no verdict. But "the cap" is ambiguous:
  Arm S stops at the earliest of its plateau, the compute cap (cap_S) and a hard ceiling of 3× the
  JEPA epoch cap, which is a runaway guard.
- **Options.**
  - (a) As ruled. "The" flag counts the compute cap only (`budget_censored_cap`). A second column
    also counts the hard ceiling and is reported as extra disclosure. The flag has three values:
    true only if all 5 planned Arm S seeds stopped at the cap; false as soon as a present seed
    stopped otherwise; undetermined (empty) if seeds are missing.
  - (b) Make cap-or-ceiling "the" flag.
- **Recommendation: (a)**, the controller's rulings "hard_ceiling" and "I1". The sentence names
  the compute cap, and 02 §2.2 orders the stop reasons so that "the censoring flag counts only
  runs that the cap actually cut short".
- **Cost if wrong.** One disclosure column is relabelled.
- **Note.** The SDD ledger calls the second column `budget_censored_any`. The code and the X102
  report call it `budget_censored_cap_or_ceiling`. The paper should use the code's name.
- **Source.** results-template report §2 A1; `task-X102-report.md` §3 and fix round 1 (I1); SDD
  ledger, "Ruling (hard_ceiling, A1)" and "Ruling I1".

#### D8. A2: report the realized unstable-mode count, with a cross-check

- **The question.** Confirm three things:
  - the per-cell realized unstable-mode count (κ = 1 at epoch 5) and its pre-listed secondaries
    (κ = 2; epoch 2) are reported and never promoted, as pr:1835–1839 says;
  - a fourth combination the code also computes (κ = 2 at epoch 2, N4) is labelled exploratory if
    it is ever shown;
  - the scorecard refuses to run if `results.csv`'s per-run count disagrees with a recount.
- **Why it matters.** The counts already existed per run; only the per-cell report was missing.
  The cross-check adds a new way for the final scorecard to stop. The controller therefore plans a
  blind check before P7 that prints only how many runs match, never values.
- **Recommendation: confirm**, the controller's ruling A2 and the review's M2.
- **Cost if wrong.** Low: reporting only.
- **Source.** results-template report §2 A2; fidelity audit #57; `task-X102-report.md` fix round 1
  (M2); SDD ledger, "TODO after AC returns"; methods-protocol report §2 N4.

#### D9. A4, the B3 label and the C4 docstring: three wording fixes in the scorecard

- **A4.** H2 checks its "edge" exclusion before its "one-sided" exclusion, as the prereg numbers
  them. Only the printed reason can change, and only if both apply. Amendment 1 records no
  one-sided domain, so it cannot happen on the frozen grid.
- **B3 (code side).** Tree row 4's printed label names the control(s) that decided H5. It says "1-epoch
  diagnostic ties μ" only when C6 is among them.
  - A kept asymmetry: when C6 *beats* μ, the label still says "ties" (05 Flag 24). The paper's
    words come from D2's map, not from the label.
- **C4 (code side).** The scorecard's docstring now says anchor OK reduces, but does not rule
  out, an implementation fault.
  - One printed note in the tree still says the anchors "do not vouch for the code" (X102
    concern 3). That is harmless, because it prints only when anchor OK is false.
- **Recommendation: confirm all three**, the controller's rulings A4, B3 and C4.
- **Cost if wrong.** Printed wording only.
- **Source.** results-template report §2 (A4, B3, C4); `task-X102-report.md` §2 and §5;
  `task-X102-review.md` §6.

#### D10. N1: which kNN statistic the paper reports

- **The question.** pr:1753–1754 says kNN "feeds only the within-domain Spearman of a kNN-based
  benefit column", but not Spearman of what against what. Which reading stands?
- **Why it matters.**
  - The code computes the Spearman between the kNN benefit and the linear benefit, per domain and
    k. That measures *agreement* between the two probes, which fits 04 §3.1's purpose: "the
    linear-probe ranking is not a probe artifact".
  - The other reading is H1's statistic on the kNN column, Spearman(|U|, d_kNN).
  - The code's reading was fixed in Phase 3, before any benefit existed, and its values have
    already appeared in the P2 and P3 interim peeks. Switching now would be a choice made after
    seeing one version.
  - It is context only and touches no verdict.
- **Options.** (a) Keep the code's reading and disclose that the prereg sentence is ambiguous.
  (b) Switch to H1's statistic on kNN. (c) Report both.
- **Recommendation: (a).** There is no controller ruling on N1; this is the page's
  recommendation.
- **Cost if wrong.** Which context number the paper prints.
- **Source.** paper-drafts `docs/paper/drafts/reports/2026-11-30-methods-protocol-report.md` §2
  N1; SDD ledger, "Pending ruling items for the P4 gate list"; Entry 15, "Context" (the heading
  only).

#### D11. Export the "◆" fields that the results template now counts by hand

- **The question.** Should the scorecard export a few values it already computes but only prints,
  or keeps internal? These are H5's deciding controls, H1's high/low domain counts and H2's
  resolvable-cell counts.
- **Why it matters.** The pre-committed results template must count these from printed tables,
  and each hand count is a small chance of error. Exporting them makes filling the template
  mechanical. It changes no verdict.
- **Recommendation: yes,** as an export-only addition on `fix/analysis-prereg`, reviewed like
  X102, before P7. There is no controller ruling; this is the page's recommendation.
- **Cost if wrong.** If done, one more small reviewed code change. If not, hand-counting at P7.
- **Source.** results-template report §3 and §4 concern 4.

### Group 4 — Sending things outside the laptop (judgment)

#### D12. The push to the private GitHub remote

- **The question.** Push now, so that GitHub's receipt time proves the branch map, the
  exploratory plan and the analysis fixes existed before the P4 interim and before any final
  result?
- **Why it matters.**
  - A commit's date is set by the laptop's own clock, so on its own it proves nothing.
    GitHub's receipt time is the independent timestamp, the same device that dated `prereg-v1` and
    amendment 1. The exploratory plan's §8 promises this push "once the user approves".
  - Nothing has been pushed since `8578bfd` (2026-11-20). So Entries 15 and 16, the P2/P3 records,
    the four branches and the pre-result framing documents have no external timestamp.
  - Amendment 1's receipt (`prereg-v1.1`) was never archived as raw API output, unlike
    `prereg-v1`'s (`docs/audits/g1/github/`). The appendix author thinks GitHub's activity API may
    still return it.
  - **Pushing does not move the running checkout's HEAD**: git writes only its remote-tracking
    references. So pushing during P4 is safe for the queue. The fleet rules forbid agents to push,
    so the controller does it with your OK.
- **Options.**
  - (a) Push `main` and the four branches as they stand, before the P4 interim is produced, and
    archive GitHub's receipts the same way as at G1, including `prereg-v1.1`'s if the API still
    returns it. Push again after the gate's merges.
  - (b) One push at the end of the gate, after the merges. Simpler, but its receipt comes after the
    P4 interim peek.
  - (c) No push until submission. The pre-result claims then rest on local commit dates.
- **Recommendation: (a).** The appendix and the exploratory plan both ask for a push; the timing
  is the page's recommendation.
- **Cost if wrong.** The remote is private, so a push exposes nothing publicly. It cannot be
  unsent, but it can be force-overwritten if ever needed. Under (b) or (c), a referee can only take
  the plan's date on trust.
- **Source.** `docs/paper/exploratory-plan.md` §8; appendix-preregistration report §3 Q4–Q5;
  introduction report concern 5; Entry 14 (the last push).

#### D13. At submission: make the remote public, and ship a supplement? (not due now)

- **The question.** At submission, is the remote made public, so that readers can check the
  receipts? Is the verbatim prereg and amendment 1 attached as a supplement, or left to the
  released repository? Does the paper name the remote?
- **Why it matters.** While the remote is private, outsiders cannot re-check any receipt time; the
  drafts say so.
- **Recommendation: no action now; decide at submission.** This is listed so that nothing pending
  is left out, but it is not asked at this gate.
- **Source.** appendix-preregistration report §3 Q3 and Q9; introduction report concern 5;
  related-work integration report, "§2.6 freeze paragraph".

### Group 5 — Disclosing how the study was operated (judgment)

*Background.* An AI agent, Claude, ran the study day to day as "the controller", with other Claude
agents as executors. You delegated two sets of confirmations to it: the G1 checklist and the
Phase-2 review (Entry 7), and the 30 Phase-3 readings (Entry 9). Entries 7, 9 and 12 already
require the paper to disclose that delegation. The drafts currently say "the controller (the AI
agent that operated the study)" and "the operator", without a product name.

#### D14. How the paper names and describes the AI operator

- **The question.** Does the paper name the AI that operated the study, and how?
- **Why it matters.**
  - The gate ledger, which will be released with the code, names "Claude". A paper that says only
    "an AI agent" would be accurate but would not match the record word for word.
  - Venues and arXiv have their own policies on disclosing AI tools; check their current text
    before submission. This page does not quote them.
- **Options.**
  - (a) Name it: "Claude (Anthropic), run through Claude Code". Call it "the controller", and
    define the investigator (you), the controller and the executor agents in Methods §4.2.11 and
    Appendix A.6, with the list of delegated decisions.
  - (b) Generic: "an AI agent (the controller)", without the product name.
- **Recommendation: (a).** It matches the released record and costs nothing in substance. There is
  no controller ruling; every report that raised this left it to you.
- **Cost if wrong.** A wording change in Methods, Appendix A and threat S6.
- **Source.** methods-refresh log §2 ("The project's controller"); appendix-preregistration report
  §3 Q1; paper-drafts `docs/paper/drafts/reports/2026-11-30-appendix-threats-report.md` §3 Q1;
  introduction report concern 6.

#### D15. Entry 7's delegation message: quote it, or paraphrase it?

- **The question.** Entry 7 records your delegation message verbatim. Should the paper quote it
  verbatim, or paraphrase it and point to the ledger?
- **Why it matters.** It is a question of tone against completeness. The released ledger keeps the
  exact words either way.
- **Options.** (a) Paraphrase in the paper, and point to the ledger, as Appendix A's draft does.
  (b) Quote it verbatim in Appendix A.
- **Recommendation: (a).**
- **Cost if wrong.** None to substance.
- **Source.** appendix-preregistration report §3 Q2.

#### D16. "Re-read the delegated confirmations": close it, or do it?

- **The question.** Since Entry 7, an open item says you should re-read the confirmations you
  delegated. Entry 9 dropped it without a closing line (erratum 3), and it is carried to this
  gate. What now?
- **Why it matters.**
  - Entry 7 warns that rejecting a confirmation now costs an amendment naming the runs already
    made.
  - You have seen the P2 and P3 interim peeks since then. Changing a frozen reading now would be a
    choice made after seeing data, which is the forking-path problem the pre-registration exists
    to prevent. In practice, a re-read can only confirm.
  - The independent analysis audit has since checked the code against the prereg: 62 of 72
    statements matched, and the rest are in D6–D11 and D19.
- **Options.**
  - (a) Close it: Entry 17 records "delegated, not re-read; disclosed in the paper".
  - (b) Before P7, re-read only the five readings that can decide a verdict (RD-B1–B4 and RD-B9),
    and record the date.
  - (c) Leave it open.
- **Recommendation: (a).** There is no controller ruling. (b) is a reasonable middle way if you
  want the paper to say you reviewed the verdict-bearing readings yourself.
- **Cost if wrong.** Under (a), a referee may note that you did not review the readings yourself;
  the paper discloses it either way. Under (b), about an hour of reading.
- **Source.** Entry 7, open item 1; Entry 8, open item 1; `entry17-incident-draft.md` erratum 3;
  appendix-preregistration report §2 item 3 and §3 Q8.

### Group 6 — The pre-registration record (batchable)

#### D17. ADJ-1b: where each derived file's hash is recorded

- **The question.** pr:2086 says each derived file's sha256 "is recorded in the ledger when
  written", and pr:83 defines "Ledger" as `results/gate-ledger.md`. The code records it in
  `results/derived.csv` (120 rows through P3), and the preflight checks it there. Which counts as
  the record? (Derived files hold the values that only appear mid-grid: a JEPA final's winning
  learning rate, and cap_S.)
- **Why it matters.** No value changes; it is a question of bookkeeping fidelity. Methods
  l.1041–1042 waits for this ruling.
- **Options.**
  - (a) Read the `derived.csv` row as the "ledger record": it is machine-checked, append-only, and
    committed with each phase's records. From Entry 17 on, each gate entry mirrors
    sha256(`derived.csv`) and its row count. Disclose this in Entry 17 and Appendix A.
  - (b) Transcribe every derived hash into the gate ledger at each gate.
- **Recommendation: (a)**, the controller's provisional ruling.
- **Cost if wrong.** A disclosure line. No result depends on it.
- **Source.** paper-drafts `docs/architecture/99-redteam-report.md`, "Adjudications 2026-11-30",
  ADJ-1b; `entry17-incident-draft.md` "ADJ-1b"; SDD ledger, "PROVISIONAL RULING (controller, to
  confirm with the user at the P4 gate)".

#### D18. Accept ADJ-1 to ADJ-5, the five spec wording conflicts

- **The question.** Accept the adjudicator's five rulings? In each, a lower-ranked spec contradicts
  the binding text, while the code follows the binding text.
  - **ADJ-1.** Am1's RD-C4 governs which values sit in the frozen config layer, over prereg A05's
    literal "every field except lr".
  - **ADJ-2.** Spec 03's preamble on validation splits is corrected to match its own table.
  - **ADJ-3.** Spec 07's expectation that the data-side shared basis is "nearly true" is
    superseded by the filed residuals, and disclosed as threat C6.
  - **ADJ-4.** The I.8 readout is an exploratory secondary, not "report-only".
  - **ADJ-5.** For P1–P4 the record of non-deterministic operations is each run's `child.log`;
    from P5 on it is `events.jsonl`. This is consistent with your Entry 16 ruling.
- **Why it matters.** It decides which documents the paper cites as binding.
- **Follow-up edits to accept with them:**
  - pointers to RD-C4 in 05 §3 and 06 §7.3;
  - after the `fix/det-capture` merge, a sentence and a flag in 06 §6.2.
- **Recommendation: accept.** The adjudicator classed ADJ-5 as a wording conflict, and calls that
  a judgement call. If 06 itself counts as binding, ADJ-5 is a real deviation that you have
  already ruled on at Entry 16.
- **Cost if wrong.** Wording in specs and Methods.
- **Source.** `99-redteam-report.md`, "Adjudications 2026-11-30";
  `2026-11-30-adjudications-report.md`; `2026-11-30-methods-refresh-log.md` §3.

#### D19. Disclose, and do not amend, the remaining small deviations

- **The question.** Each item below is a known gap between the code and the text that cannot
  realistically change a verdict. Should each be disclosed, rather than filed as an amendment or
  changed in code?
  - **#33.** H3 drops a cell whose pooled SD is exactly 0, and discards bootstrap replicates where
    that happens, under an unfrozen engineering ruling ("Task 14"). The audit offered "an
    amendment or disclosure".
  - **#29.** H3b treats a gap of ≤ 1e-9 between two backbone effects as a tie, extending RD-B9's
    tie tolerance beyond its stated scope.
  - **#56.** The early-rank slope silently skips snapshots whose RankMe is not finite.
  - **#9.** A sentence in the prereg's own rationale (pr:776–778) is false: a domain whose benefit
    is constant on the full data is not constant in every bootstrap replicate. The code follows
    the rules as written.
  - **B1/B2.** RD-B6 (H3 checks "falsified" before "not estimable") and RD-B7 (H4's pass does not
    read L2) are frozen readings that fill gaps in prereg-v1.
  - **N2.** Arm S's "nearest boundary" stop is predicted from the running mean epoch time, per
    spec 02.
  - **N5.** Divergence also fires on a non-finite gradient norm.
  - **N3.** The GPU-seconds window includes JEPA's mask sampling. This makes cap_S up to 8.2 %
    generous to Arm S, and biases the benefit toward zero. It is declared as exploratory E5, and
    red-team ruling 20's rationale is corrected in the paper.
  - **#38 and #24**, cosmetic labels.
  - X103 has already written the scorecard-header disclosures for #24, #29, #33, #38, #56 and N4.
- **Recommendation: disclose all; amend none.** The SDD ledger lists #9, #29, #33 and #56 as
  "disclose".
- **Cost if wrong.** A few disclosure lines. An amendment for #33 would add process for a rule
  that is almost unreachable.
- **Source.** fidelity audit §2.2–§2.9 and §5; methods-protocol report §2 (N2–N5); results-template
  report §2 (B1, B2); `2026-11-30-n3-matching-bias-report.md` §5; exploratory-plan.md §6b; SDD
  ledger, "Pending ruling items for the P4 gate list" and "W1 (N3) done".

#### D20. Agree with Appendix A's account of why the det-capture fix is not an amendment

- **The question.** Appendix A says openly that, read literally, 05 §4.4's "affected runs (those
  whose code path the fix touches)" covers every run. It then says the fix is classed as an
  *evidence* fix by the rule's purpose: no run's computation changes, and a CPU before/after check
  is bitwise. Do you agree with that framing?
- **Why it matters.** It is how the paper explains your Entry 16 ruling ("Fix during P4, no
  amendment").
- **Recommendation: agree.** It states your ruling honestly, including the literal reading.
- **Cost if wrong.** The paragraph is rewritten.
- **Source.** appendix-preregistration report §3 Q10 (Appendix A §A.4.5).

#### D21. Entry 17's corrections to earlier entries

- **The question.** Record these as append-only corrections in Entry 17 (none changes a recorded
  fact or result)?
  - **Errata 1–9** (`entry17-incident-draft.md`):
    - 1: Entry 9's "readings filed before any P1 measurement" is imprecise. Two `frozen.READINGS`
      edits came after P1 rows had finished, before any benefit data;
    - 2: two placeholder lines were completed in place;
    - 3: the dropped open item, which is D16;
    - 4: the clock-drift wording;
    - 5: what "run" counts;
    - 6: two budget snapshots within Entry 15;
    - 7: Entry 10's file counts;
    - 8: the P2 throughput median is 1.233, not 1.231;
    - 9: Entry 8's thermal sentence does not reproduce from the aggregate GPU log. It is to be
      recomputed from `results/p1/gpu_log.csv` before Entry 17, and then confirmed or corrected.
  - **Determinism scope.** The P1 and P4 smokes were blind too, not only the P2 and P3 smokes that
    Entry 16 named.
  - **Resume wording.** The P4 resume used the tested resume path, but this resumed run was not
    checked bitwise. Do not write "bitwise-consistent".
  - **Entry 14's open item 3**, the full-text read of the handwriting paper (arXiv:2609.35473).
    Related work says the addendum did that read. Record it as closed, or name what is still
    unread.
- **Recommendation: record them all.**
- **Cost if wrong.** None to results; the ledger is more precise.
- **Source.** `entry17-incident-draft.md` (errata, "Determinism-capture scope", Incident 1
  "Paper"); paper-drafts `docs/audits/2026-11-30-engineering-audit-p1-p4.md` check 7;
  appendix-preregistration report §2; related-work integration report §1 and concern 1.

#### D22. Rule the 2026-11-30 weekly scoop sweep clean

- **The question.** The sweep, which was overdue because of the outage, found 35 new arXiv hits.
  The triage reads 0 as μ-bridge or benefit-prediction work, and 0 under the stricter rule of
  2026-11-20. The source theory paper is still v1. Clean, or scoop?
- **Why it matters.** It is your ruling (05:934–938). A scoop would switch the study to its
  fallback question.
- **Recommendation: clean.** Three adjacent papers go to related work.
- **Cost if wrong.** A missed scoop would weaken the "to our knowledge, first" claims, which are
  re-swept at submission anyway.
- **Source.** paper-drafts `docs/audits/g4/2026-11-30-weekly-triage.md`;
  `entry17-incident-draft.md`, "Other Entry 17 items".

#### D23. Close the root-only items open since Entry 7

- **The question.** Entry 7 left three items that need `sudo`: reading the kernel log for the
  2026-11-19 CPU divergence, holding the driver and kernel packages, and installing chrony. What
  now?
- **Why it matters.** If the NVIDIA driver or the kernel changes, preflight check PF11 blocks the
  queue until a new baseline and a ledger entry are made. That costs time, not validity.
- **Recommendation.** Close the kernel log and chrony as "not done, disclosed"; the clock offset
  is measured at each gate instead. For the driver and kernel, simply **do not update system
  packages until P6 ends**, or place a package hold yourself.
- **Cost if wrong.** An accidental update stalls the grid for a re-baseline.
- **Source.** Entry 7 items 5, 6 and 9 and open item 2; Entry 9 open item 2; Entry 14 open item 2.

#### D24. P0 values may appear in the paper's text

- **The question.** The fleet rule bans interim results from paper text. P0 values, such as "10 of
  24 cells saturated" or the |U|-versus-f rank correlations, are frozen predictions filed before
  any training. Are they allowed?
- **Recommendation: yes.** They are pre-registration outputs, not outcomes. The drafts already use
  them.
- **Cost if wrong.** Several drafts change.
- **Source.** introduction report concern 7; branch-map-v2.md §1.

### Group 7 — Analysis scope, fixed before results (batchable)

#### D25. No further exploratory analyses beyond E1–E5

- **The question.** Threats I2 and I3 note two things. JEPA's primary checkpoint can sit early, on
  the early-rank curve. JEPA's learning-rate schedule anneals over its epoch cap, while Arm S may
  run past it. An "endpoint-aligned" or "annealing-matched" analysis is not pre-registered. Add
  one?
- **Why it matters.** E2 already re-reads L2 and the C6 comparison at the fixed horizon, which
  covers the endpoint part. Anything added must be declared *before* final results, or it is post
  hoc.
- **Recommendation: no new analysis.** I3 stays a disclosed threat.
- **Cost if wrong.** If a referee asks for an annealing-matched check, it can only be offered as
  post hoc.
- **Source.** appendix-threats report §3 Q5; exploratory-plan.md §4.

#### D26. Pre-approve E5's conditional GPU re-measurement

- **The question.** E5 re-applies Arm S's stop rule to the existing logs with a smaller cap_S
  (CPU only). If that check flags Arm S checkpoints that would move, a GPU re-measurement of up to
  2 GPU-h, after P6, would replace the CPU bound. The plan says it runs "only if E5-P flags cells
  and the user approves it". Approve it now, conditionally?
- **Why it matters.** Approving after the check would be a decision taken knowing which cells
  moved.
- **Recommendation: yes, pre-approve now**, conditional on the log check flagging cells.
- **Cost if wrong.** Up to 2 GPU-h from the reserve.
- **Source.** exploratory-plan.md §6b; N3 report §5.

### Group 8 — The machine (judgment: your rule on background services)

#### D27. A warn-only queue check at login

- **The question.** After a reboot the grid queue stays dead until someone notices. P4 lost 200 h
  that way, 81 h of it with the laptop up. Should a small check run at login that only *warns* you,
  through a desktop notice, when the queue is not running?
- **Why it matters.**
  - Your rule forbids background services and scheduled work unless you ask, so the controller
    added none. Its fix is to check queue liveness at the start of each session, which helps only
    if a session starts.
  - P5 is a 162-row phase.
- **Options.** (a) Add a warn-only login check. It never relaunches anything, because a relaunch
  needs the AC, 35 W and HEAD checks. (b) No autostart: you open a Claude session after each boot.
- **Recommendation: (a)**, as an exception that only you can make. There is no controller ruling;
  this is the page's recommendation.
- **Cost if wrong.** Under (a), one small autostart entry to remove later. Under (b), another
  silent multi-day stall is possible.
- **Source.** `entry17-incident-draft.md`, Incident 1, "Process fix"; the controller's memory note
  on checking queue liveness at session start.

---

## 3. Facts you should know (no decision needed)

### 3.1 The GPU power clamp, and the physical fixes

- **What happens.** The laptop's firmware (Dell's embedded controller) cuts the GPU from 35 W to
  20 W when its CPU sensor reaches about 90 °C. Training is then about 4× slower. It happened at
  08:57:34Z on 2026-11-30.
- **It has hysteresis.** The limit came back only after the sensor fell to about 54 °C, about 4
  minutes after the queue halted.
- **CPU heat feeds that sensor.** Hence the fleet rule: `nice -n 19`, one heavy process at a time.
- **The margin is thin.** At 11:21Z, under load, the sensor read 85–88 °C.
- **The evidence points to heat, not the power supply.** The limit came back on the same 100 W
  USB-C supply.
- **The relaunch rule (controller):**
  - relaunch only once the limit is back at 35 W;
  - before any Arm S row, the environment must have run one full row clean;
  - a second recurrence means waiting for your physical fix.
- **The physical fixes, effect not measured:**
  - airflow: raise the laptop, clear the vents, or use a cooling pad;
  - the 130 W Dell adapter, in place of the 100 W USB-C supply;
  - the thermal profile, currently `balanced`.
- **Cost so far.** Row 3's clamp cost about 0.95 GPU-h extra, to be confirmed from `budget.csv`
  at Entry 17. The row itself is valid.

### 3.2 The battery

- **The state.** It is worn to 32 % of its design capacity (2.378 of 7.394 Ah).
- **10:44Z.** The charger dropped. Row 4 finished on battery, and the next preflight refused (PF09,
  "not on AC power") and re-checked every 300 s.
- **The margin.** At 51 % charge, the controller estimated 15–20 minutes before a shutdown.
- **11:15:55Z.** The queue resumed by itself once AC was back.
- **What it means.** Keep the laptop on AC; the battery is not a buffer.

### 3.3 The 200 h outage (Entry 17, Incident 1)

- **What happened.** On 2026-11-22 at 00:35:46Z the charger dropped. Seven seconds later came an
  orderly shutdown, mid-row. The queue does not survive a shutdown, and nothing relaunched it
  through seven boots.
- **No training state was lost.** About 9 minutes of work re-ran from `last.pt` (≈ 482 GPU-s,
  to be confirmed at Entry 17).
- **Who started that shutdown is not established.** If you remember, tell the controller; otherwise
  the ledger says "not established".
- **The fix so far.** The controller now checks queue liveness first in every session (D27 is the
  open part).

### 3.4 Determinism

- **Every run of P1–P4, smokes included, used a capture that missed PyTorch's attention-kernel
  warning.**
- **The kernel itself is reproducible here.** It was measured bitwise identical at all 34
  attention shapes of the grid, over 10 repeats (Entry 16).
- **From P5 on,** the fix records the warning, and each smoke runs that bitwise check.
- **P1 can never be re-smoked on CUDA.** The fix refuses it by design; P1 is complete.
- **`cudnn.deterministic` is not set explicitly.** The spec relies on
  `use_deterministic_algorithms(True)`. A reviewer may ask why.

### 3.5 Facts about μ that the paper must carry (P0, not outcomes)

- **|U| and f order cells differently within domains.** So H1 and H2 test different summaries of
  μ, and a split verdict says something about the summary.
- **The filed SD of |U| covers only the predictor draws.** A data-side re-draw (E3) moved |U| by a
  median of about 4.5 filed SDs. No within-domain ordering changed, because n_modes sets the gaps.
- **The two backbone orderings disagree.** H3b's predictor-side scalar T_b orders the backbones
  B2 > B3 > B1, while |U| orders them B1 < B2 < B3 within every dataset.

### 3.6 Engineering facts

- **An independent audit of every finished run** (P1–P3 and two P4 rows) found 1,542 of 1,544
  items correct: stop rules replayed, resumes, budget rows, provenance and checkpoint GC. The two
  exceptions are the ledger figures in errata 8 and 9.
- **The mask-sampling bias (N3/E5) runs on performance cores.** Arm P's trainer sat on P-cores in
  30 of 30 samples, so E5's 8.2 % bound is the realistic one.
- **P2's throughput ratios ran above 1** (up to 1.81 against the pilot reference). No one has
  explained why. Nothing leans on it.
- **The two weekly thermal summaries overlap** (both are "week ending 2026-11-21"), so there is no
  week-over-week trend yet.
- **The laptop's free disk fell from 460.7 GB to 338 GB** between 2026-11-21 and 2026-11-30. The
  project is within its 60 GB cap, so something outside the project used about 120 GB.
- **`main` has had one failing test since 2026-11-21.** It assumed a file the P2 records commit
  added. X101 fixes it on `fix/det-capture`.
- **Agents broke the "never the system python" rule several times, with no effect.** These were
  read-only, empty or arithmetic calls. One agent fetched an `arxiv.org/html` page, outside the
  listed endpoints. None touched the GPU or the main checkout. Each was disclosed.
- **The weekly scoop sweep ran 9 days apart, not 7**, because of the outage.

### 3.7 Work the controller will do with no decision from you

- **Entry 17 numbers:**
  - the GPU-s re-run after the outage and row 3's extra charge, from `budget.csv`;
  - erratum 9's recompute;
  - this gate's clock offset;
  - the `derived.csv` hash line;
  - commit `results/scoop/2026-11-30/`, and regenerate its G4 block.
- **Before P7:**
  - the blind match-count check of `realized_unstable_count` (D8);
  - re-verify the results template on the merged analysis code, then re-run the scorecard
    exports before any figure;
  - extend `build.py`'s branch list to B0–B9.
- **After the `fix/det-capture` merge:** the follow-up edits of D18, and Methods l.1041–1042 once
  D17 is ruled.
- **The M7 paper pass:**
  - consolidate Methods;
  - disclose N3 and correct ruling 20's rationale;
  - fix the threats S2 band and the LaTeX draft constructs;
  - re-read the figure captions at the first real render.
- **Citations:**
  - pin the section behind "up to 4-point differences between GPU types" (arXiv:2609.32481);
  - weigh SynForecast (arXiv:2611.02802) for related work §2.5;
  - re-run the "133 papers" and "63 submissions" counts and the priority search at submission.

### 3.8 Where the sources disagree (none blocks the gate)

1. **The name of the second budget-censored column.** The SDD ledger has `budget_censored_any`;
   the code and the X102 report have `budget_censored_cap_or_ceiling` (D7).
2. **arXiv:2501.18452.** The methods-protocol agent read its abstract and called the prereg's
   citation unsupported. The controller then read the full text and ruled it supported by its
   Table 9. That ruling covers prereg l.1744 only. The same ID is also cited for "sub-minute CIFAR
   probes" in `research/literature/00-landscape.md:132` and experiment design l.261, and no one
   has checked that use.
3. **The full-text read of arXiv:2609.35473.** The introduction's provenance note says it is
   still undone; related work says the addendum did it (D21).
4. **Entry 8's P1 thermal sentence against the aggregate GPU log**, and **Entry 15's throughput
   median**. Both are reconciled by errata 8–9; erratum 9 is still to be recomputed.
5. **Entry 16 named only the P2 and P3 smokes as blind.** The P1 and P4 smokes ran the same code
   (D21).
6. **What the anchor shows.** RQ §5 and experiment design §9 say it "proves" the code sound; ruling
   C4 and the drafts say it does not. One printed scorecard note keeps the old frame (D9). The
   dated research records stay unedited by design.
7. **The results template is pinned to `5b64eab`, and the analysis branch has moved on.** It must
   be re-verified after the merge (D5).
8. **"Blind to outcomes".** The X102 brief says the fixes are blind because no final result
   exists. True, but the P2/P3 interim peeks did exist when the rulings were made (Group 3
   caveat).
9. **ADJ-5's class**, wording conflict (a) or real deviation (b), is a judgement call on which
   document binds. Both readings end at your Entry 16 ruling (D18).

### 3.9 Citations on this page

Fetched through the arXiv Atom API on 2026-11-30 at 11:40:27Z (raw XML in the scratchpad,
`G-arxiv/atom.xml`):

- arXiv:2610.02344v1, "Drive vs. Decay: On the Training Dynamics of Joint-Embedding Predictive
  Architectures";
- arXiv:2609.35473v2, "Handwritten Text Recognition Lives in the High-Pixel Variance Subspace";
- arXiv:2611.02802v1, "SynForecast: Controlled Synthetic Time Series for Forecasting Research";
- arXiv:2501.18452v2, "Clustering Properties of Self-Supervised Learning".

arXiv:2609.32481 is reused from `docs/paper/drafts/review-r1.md` §1.

---

## 4. Proposed AskUserQuestion calls

Three calls, 10 questions. The recommended option is always first. **Calls 1 and 2 can be asked
now.** Call 1 should be answered before any P4 interim exists. Call 3 is asked at the gate, once
the checklist has run.

### Call 1 — framing and the push (ask now, before the P4 interim)

```json
{"questions": [
  {"question": "At our initialisation, mu's count |U| ranks cells exactly as their dimension does, so no outcome can show more than a dimension effect. How far may the paper's pitch go?",
   "header": "Pitch",
   "multiSelect": false,
   "options": [
     {"label": "Gauge only if B1, chain held (Recommended)",
      "description": "Offer the 'screen backbones on a CPU' corollary only if every test passes and the mediator chain holds in every domain, always with 'here the gauge reads a dimension count'. Title T1 ('Does a Stability Ratio Predict When JEPA Pretraining Helps? …')."},
     {"label": "No gauge under any outcome",
      "description": "Drop the gauge corollary entirely. Title T1."},
     {"label": "Allow title T2 under B1",
      "description": "Keep 'μ Before You Train: …' available when B1 holds with the chain. The drafts advise against it: it overstates a dimension count."}]},
  {"question": "Approve branch map v2: the fixed, pre-result guide from the scorecard's verdicts to the paper's sentences, with its rulings (anchor OK 'reduces, does not rule out' a code fault; B2 names the controls that decided H5) and its 5 other recommended answers?",
   "header": "Branch map",
   "multiSelect": false,
   "options": [
     {"label": "Approve with its answers (Recommended)",
      "description": "Adopt the map and all its answers now, before any final result, so the paper's wording cannot depend on the outcome."},
     {"label": "Approve, discuss answers later",
      "description": "Adopt the map now; the controller walks you through the 5 answers (B2 split, B7 cause rule, 'mixed', the RQ case, E1 'beats') before P7."},
     {"label": "Not yet",
      "description": "Keep the old outline for now. It must be settled before any final result."}]},
  {"question": "If the outcome is the full positive with the mediator chain held, should the pre-registered 2-dataset held-out confirmation (up to 10 GPU-h, by amendment) run before any gauge is claimed?",
   "header": "Held-out",
   "multiSelect": false,
   "options": [
     {"label": "Yes, commit to it now (Recommended)",
      "description": "Decided blind, before results. If it fails, the paper claims no gauge."},
     {"label": "No, never run it",
      "description": "Any gauge rests on the grid alone."},
     {"label": "Decide after P7",
      "description": "Keeps an outcome-dependent choice open, which a referee may question."}]},
  {"question": "Push main and the four finished branches to your private GitHub remote, so that GitHub's receipt time proves the branch map and analysis plan existed before the P4 interim and every final result?",
   "header": "Push",
   "multiSelect": false,
   "options": [
     {"label": "Push now, again after merges (Recommended)",
      "description": "Push before the P4 interim exists (the running checkout's HEAD does not move), archive GitHub's receipts (and prereg-v1.1's if still available), and push again after the gate's merges."},
     {"label": "Push once, after the merges",
      "description": "One push at the end of the gate. Simpler, but the receipt comes after the P4 interim peek."},
     {"label": "Don't push until submission",
      "description": "The pre-result documents then rest on commit dates the laptop sets itself."}]}
]}
```

### Call 2 — the batch, and disclosing the AI operation (ask now)

```json
{"questions": [
  {"question": "Accept the 16 batchable recommendations on the gate page (decisions 6–11 and 17–26): the analysis-code fixes, the ledger corrections, the disclosures, the clean 2026-11-30 scoop ruling, and the scope of exploratory work?",
   "header": "Batch",
   "multiSelect": false,
   "options": [
     {"label": "Accept all (Recommended)",
      "description": "Each becomes the ruling as written and is recorded in Entry 17. No frozen threshold moves; only D6 can change a verdict, and only by making H1 stricter, as the prereg text says."},
     {"label": "Accept all except D6",
      "description": "Hold the H1 fix (a positive pooled estimate is also required) for a separate discussion; accept the rest."},
     {"label": "Go through them one by one",
      "description": "The controller asks about each decision in turn."}]},
  {"question": "The study was operated day to day by an AI agent, Claude, as 'the controller'. How should the paper name it?",
   "header": "AI naming",
   "multiSelect": false,
   "options": [
     {"label": "Name Claude explicitly (Recommended)",
      "description": "'Claude (Anthropic), run through Claude Code', called the controller, with your role, its role and the executor agents defined in Methods and Appendix A. This matches the released ledger."},
     {"label": "Say 'an AI agent' only",
      "description": "Describe 'an AI agent (the controller)' without the product name. The released ledger still names Claude."}]},
  {"question": "Gate-ledger Entry 7 records, word for word, the message in which you delegated the confirmations. How should the paper handle it?",
   "header": "Entry 7",
   "multiSelect": false,
   "options": [
     {"label": "Paraphrase, cite the ledger (Recommended)",
      "description": "The paper describes the delegation and points to the released ledger, which keeps the exact words."},
     {"label": "Quote it verbatim",
      "description": "Appendix A quotes your message word for word."}]},
  {"question": "Since Entry 7, an item says you should re-read the confirmations you delegated to Claude (the G1 checklist and the 30 Phase-3 readings). You have since seen the P2/P3 interim peeks, so a re-read now can only confirm. What should happen?",
   "header": "Delegation",
   "multiSelect": false,
   "options": [
     {"label": "Close it as disclosed (Recommended)",
      "description": "Entry 17 records: delegated, not re-read; the paper says so."},
     {"label": "Re-read the 5 verdict readings",
      "description": "Before P7, you read the five readings that can decide a verdict (RD-B1 to B4, RD-B9), and the ledger records the date."},
     {"label": "Leave it open",
      "description": "The item stays carried forward."}]}
]}
```

### Call 3 — at the gate, after the checklist

```json
{"questions": [
  {"question": "P4 has finished. If its checklist is clean (row 3's throughput halt was a firmware power clamp, and the row is valid), how should we go on?",
   "header": "P4 gate",
   "multiSelect": false,
   "options": [
     {"label": "Pass, merge, start P5 (Recommended)",
      "description": "Commit Entry 17, merge the four branches in order, run the full test suite on the result, run the P5 smoke, and start P5 if it passes, under the thermal relaunch rule. Any failure stops and is reported."},
     {"label": "Pass and merge, wait for cooling",
      "description": "The same, but P5 waits until you have improved the cooling (airflow, the 130 W adapter): a clamp during an Arm S row would cut its epochs."},
     {"label": "Stop at the gate",
      "description": "Record the gate; merge nothing and start nothing until you have read the page."}]},
  {"question": "After a reboot, the training queue stays dead until someone notices; P4 lost 200 h that way. Add a small login check that only warns you?",
   "header": "Queue check",
   "multiSelect": false,
   "options": [
     {"label": "Add a warn-only check (Recommended)",
      "description": "At login it checks whether the grid queue is running and shows a desktop notice if not. It never relaunches anything. This is an exception to your no-background-services rule."},
     {"label": "No, I'll open a session",
      "description": "No autostart. You open a Claude session after each boot, and the controller checks the queue first."}]}
]}
```
