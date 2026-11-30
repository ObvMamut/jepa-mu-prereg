# Draft — Abstract

**Status.** Drafted 2026-11-30, while phase P4 of the training grid is running. **The verdicts of
H1–H5 are not known, and nothing below reports one.** No benefit estimate, correlation or sign
from the grid appears here, including from the read-only interim reports (`results/interim/`),
which stay powerless. Every number the final grid will supply is a placeholder `[[TBD: …]]`.
Revised the same day (wave 3), before any result: the blocks now follow the framings of
`docs/paper/branch-map-v2.md`, which are derived from the verdict code, and the reviser read no
interim report and no result value. Revised again the same day, still before any result, to apply
the investigator's pre-result rulings (`pre-result-rulings-2026-11-30.md`): the gauge appears only
under B1 with the chain held **and** the pre-registered held-out confirmation passed, always with
"here the gauge reads a dimension count" (rulings 1 and 3), so "B1, if both links held" is now two
blocks; and the C6 block says "matched or beat", since a falsifying bound covers both (05 Flag 24).

**How to assemble it at M7.** The paper text is everything in blockquotes; everything unquoted is
a note. Keep, in this order:

1. the shared opening;
2. the confirmatory sentence;
3. exactly one headline block (B1, B2 or B6), with the conditionals under it that hold;
4. the B7 block and its conditional, if H2 is underpowered;
5. one chain block for each kind of clause that holds in some domain (B3, B4 or B0), naming the
   domains;
6. exactly one H3 block (B9, B5 or B8);
7. the shared release sentence.

**If an assembly exceeds 250 words**, apply these in order until it fits: (a) drop the B8 block
and the B7 cause conditionals, which the introduction carries; (b) replace two or more chain
blocks by the combined chain block; (c) shorten the release sentence to "We release the grid with
every seed." The priority claim it drops is in the introduction (contribution 2). The table at the
end checks that every assembly fits after these steps.

Delete every other block and every marker. Every block is written to stand beside every block of
the other layers, so no splice sentences are needed. A variant inside a framing is a conditional
marker, `<!-- B#, if … -->`.

**What every assembly contains** (pr:1933-1934; r2 F1): the verdicts of both confirmatory
hypotheses, H1 and H2, in the fixed confirmatory sentence, before any secondary result. A positive
result is claimed only under B1 and B2, where both pass (pr:1943). Every other outcome says
"mixed" (B6).

**Naming and the dimension fact.**

- The two confirmatory statistics are named apart (r2 W2): |U| = `unstable_count` for H1 (and H4,
  H5), and f = `frac_unstable` for H2. H3b reads μ's predictor-side scalar T_b.
- At our initialisation, |U| orders the cells of each domain as their mode dimension does. That was
  established from the filed values on 2026-11-30, before any result (`exploratory-plan.md` §3).
  So every block in which H1 passes says so, and no block claims stability content beyond
  dimension.

**Which numbers are already facts.** The design (24 cells, three backbone families, eight
datasets, three domains), the hardware (one 4 GB laptop GPU), the 300 GPU-hour budget, and the
freeze before any GPU run are on record (`prereg/preregistration.md`; `results/gate-ledger.md`
Entries 6 and 14). They are stated as facts. The "0.2 %" in B5 is a P0 fact (r2 W4, re-derived in
`branch-map-v2.md` §6.2).

**Citation.** One ID, in the house style: arXiv:2610.02344 (`costa2026drive`), re-fetched from the
arXiv Atom API on 2026-11-30 at 09:57Z. Its title is "Drive vs. Decay: On the Training Dynamics of
Joint-Embedding Predictive Architectures", and it is still v1.

**Word budget.** ≤ 250 words for an assembled abstract. Counts are in the table at the end.

---

## Shared opening (every framing)

> Whether pretraining a joint-embedding predictive architecture (JEPA) beats training from
> scratch on a new domain is hard to predict and backbone-dependent. Drive-vs-Decay
> [arXiv:2610.02344, `costa2026drive`] defines a stability ratio μ, computable on a CPU before
> training, that governs early JEPA collapse. Under pre-registration, we test whether μ at
> initialisation predicts the within-domain rank (via its unstable-mode count |U|) and sign (via
> its unstable fraction f) of JEPA's frozen-probe benefit over matched from-scratch training, on
> three backbone families × eight time-series, audio and tabular datasets. Predictions were frozen
> before any GPU run, a mediator chain localises failures, and everything ran on one 4 GB laptop
> GPU.

## The confirmatory sentence (every framing)

> Confirmatory results: H1 (rank) [[TBD: passed / was not supported / was falsified]]; H2 (sign)
> [[TBD: passed / was not supported / was falsified / was declared underpowered]].

---

## Layer A — the headline (exactly one)

<!-- B1 -->
> |U| also beat six pre-registered controls, a one-epoch diagnostic among them, by the
> pre-registered margin. But within each domain |U| orders cells as their mode dimension does, a
> fact fixed before any result, so this grid cannot show stability content beyond dimension.

<!-- B1, if both mediator links held in every domain and the held-out confirmation passed -->
> Both mediator links held everywhere and a pre-registered two-dataset held-out confirmation
> passed, so |U| is a CPU-only backbone gauge for small-scale transplants; here the gauge reads a
> dimension count.

<!-- B1, if the held-out confirmation failed or did not run (both mediator links held in every domain) -->
> Both mediator links held everywhere, but a pre-registered two-dataset held-out confirmation
> [[TBD: failed / did not run]], so we claim no gauge.

<!-- B1, if the mediator chain did not hold in every domain -->
> The mediator chain did not hold everywhere, so the prediction's route is not established; we
> claim no gauge.

<!-- B2 -->
> But within each domain |U| orders cells as their mode dimension does, a fact fixed before any
> result, and it did not beat [[TBD: deciding control(s)]] by the pre-registered margin, so its
> added value is not established; we claim no gauge.

<!-- B2, if the one-epoch diagnostic (control C6) is among the controls that falsified H5 -->
> A one-epoch diagnostic matched or beat |U|, so, as pre-committed, we withdraw the "before any
> training" framing.

<!-- B6 -->
> The pre-registered positive result was not reached: the results are mixed.

<!-- B6, if H1 passed and H2 did not -->
> |U|, which within each domain orders cells as their mode dimension does, ranked benefit, but f
> did not predict its sign; the two summaries order cells differently.

<!-- B6, if H2 passed and H1 did not -->
> f predicted the sign of benefit, but |U| did not rank it; the two summaries order cells
> differently.

<!-- B6, if neither passed and both mediator links held in every domain -->
> Both mediator links held everywhere, yet their thresholds did not compose into a rank
> prediction.

## Layer B — sign testability

<!-- B7 -->
> H2 was underpowered ([[TBD: n]] of 24 cells resolvable, [[TBD: m]] domains scored), so we make
> no sign claim.

<!-- B7, if fewer than 12 cells resolved and realised standard errors exceeded the planned envelope -->
> Realised standard errors exceeded the planned 0.9–1.5 points.

<!-- B7, if fewer than 12 cells resolved and realised standard errors stayed within the planned envelope -->
> Realised standard errors stayed within the planned 0.9–1.5 points: benefits were too small to
> resolve.

## Layer C — the mediator chain (one block per kind of clause that holds)

<!-- B3 -->
> The first mediator link failed in [[TBD: domain(s)]]: |U| did not rank realised early collapse
> there, which fits either a wrong instrument or a theory that does not transport.

<!-- B4 -->
> In [[TBD: domain(s)]], |U| ranked early collapse but early collapse did not rank benefit, so we
> find no support for it as our grid's backbone mechanism there.

<!-- B0 -->
> In [[TBD: domain(s)]] the mediator chain neither held nor failed, so it localises nothing there.

<!-- B3, B4, B0, if two or more chain blocks hold and the assembly exceeds 250 words: use this in place of them, keeping only the clauses that hold -->
> The mediator chain failed at its first link in [[TBD: …]], failed at its second in
> [[TBD: …]], and stayed open in [[TBD: …]].

## Layer D — factorisation (B9 or B5; B8 may be omitted from the abstract)

<!-- B9 -->
> μ's predictor-side scalar ordered the backbones as their fitted effects (H3), consistent with a
> backbone-aware mechanism for our grid's backbone effects.

<!-- B5 -->
> Backbone × dataset interactions dominated the grid ([[TBD: share]]; H3 falsified), which our
> filed counts, log-additive at our initialisation, cannot follow.

<!-- B8 -->
> H3 [[TBD: verdict]], so we claim no backbone mechanism.

---

## The release sentence (every framing)

> We release the grid, to our knowledge the first cross-domain controlled pretrain-versus-scratch
> grid with predictions filed before training, with every seed.

---

## Where the uncovered combinations went

The eight `UNCOVERED` blocks of the first draft (U1–U8) are gone. Each combination now lands in one
framing, as checked by the enumeration in `branch-map-v2.md` §6:

| Case | What it was | Now |
|---|---|---|
| U1 | H1+H2 pass, links hold, H5 falsified by a control other than the one-epoch diagnostic | B2 (names the control; no one-epoch wording) |
| U2 | H1+H2 pass, links hold, H5 not supported | B2 (names the control; never "ties") |
| U3 | L1 indeterminate or undefined somewhere, failing nowhere | B0 |
| U4 | H1 and/or H2 pass while a link fails | B1 "chain did not hold", B2 or B6, plus the B3 / B4 chain blocks |
| U5 | links hold everywhere, H1 and H2 both fail | B6, conditional "neither passed and both links held" |
| U6 | H3 falsified by its ordering clause, not supported, or not estimable | B8 |
| U7 | H2 underpowered with standard errors inside the planned envelope | B7, conditional "stayed within" |
| U8 | L1 fails somewhere and L2 fails where L1 held | the B3 and B4 chain blocks together |

---

## Word counts (measured)

Measured on 2026-11-30 with an awk word split over the blockquote lines, the same rule as `wc -w`.
Markers are excluded, and placeholders are counted as written.

Fixed parts: the shared opening has **104 words**, the confirmatory sentence **28** and the release
sentence **21** (7 when shortened). Blocks: B1 42, with chain held and the held-out confirmation
passed 29, chain held and the confirmation failed or not run 22, or chain open 18; B2 41, with
control C6 17; B6 11, with rank only 27, sign only 18, or neither-and-held 15; B7 19, with a cause
conditional 8 or 15; B3 29, B4 27, B0 15, combined chain block 24; B9 21, B5 21, B8 9.

A script enumerated every assembly the framings allow: which headline, whether B7 can occur
with it, which chain blocks, and which H3 block. It applied the overflow steps in order. The
script is `docs/paper/branch-map-v2-evidence/abstract_words.py` (reported in `branch-map-v2.md`
§6). Re-run on 2026-11-30 after the held-out split (task A4); the archived script knows one
"chain held" headline, so the row for the held-out-failed block comes from a copy extended by
that one headline, with nothing else changed. Its output:

| Headline | Assemblies | Smallest (no chain, B7 or H3 block) | Largest as written | Largest after the overflow steps | Steps needed |
|---|---|---|---|---|---|
| B1 held, held-out passed | 3 | 224 | 245 | 245 | - |
| B1 held, held-out failed or not run | 3 | 217 | 238 | 238 | - |
| B1 open | 21 | 213 | 305 | 249 | -,a,ab,abc,ac |
| B2 | 24 | 194 | 286 | 250 | -,a,ab |
| B2 + C6 | 24 | 211 | 303 | 249 | -,ab,abc,ac |
| B6 rank | 96 | 191 | 317 | 249 | -,a,ab,abc,ac |
| B6 sign | 24 | 182 | 274 | 247 | -,ab |
| B6 neither | 84 | 164 | 290 | 249 | -,a,ab |
| B6 neither, held | 12 | 179 | 234 | 234 | - |

Every assembly fits after the overflow steps; the largest is exactly 250. Steps: "-" = none
needed; a, b and c as listed under *How to assemble it*. Any edit to a block changes these
counts, so re-run the script after editing.

---

## Why it's written this way

*A note for the investigator, not paper text.*

1. **One opening, layered endings.** The opening holds under every outcome: the problem, the
   theory, the test and the design. The verdict code decides four things independently: the
   headline (tree rows 3, 4 and 5), whether H2 could be tested, the chain per domain, and H3. So
   the endings are four small layers, not seven alternatives. Writing every ending now, before the
   data, is the narrative pre-registration of outline §0. If the abstract were drafted after the
   scorecard, its framing would drift, almost without anyone noticing, toward whatever the numbers
   flatter.
2. **Both confirmatory verdicts appear in every assembly.** The prereg fixes this: H1 and H2 are
   stated pass or fail in the abstract whatever they are (pr:1933-1934). A null abstract that hid
   the verdicts behind the mediator story would be the spin the design forbids. The confirmatory
   sentence is therefore shared, not repeated per block.
3. **Each block copies outline §4 and goes no further.**
   - **B1.** The gauge appears only when both links held in every domain **and** the
     pre-registered two-dataset held-out confirmation passed (rulings 1 and 3). It is scoped to
     small-scale transplants and to choosing a backbone, and it carries the ruling's sentence
     "here the gauge reads a dimension count". If the confirmation fails or does not run, the
     block says so and claims no gauge. *Why a held-out test first:* the 24 cells both suggested
     the reading and tested it, and a gauge is a claim about cells nobody has run yet.
   - **B2.** It names the control that decided H5. Only parity with the one-epoch diagnostic
     withdraws the "before any training" framing, as the prereg pre-committed.
   - **B3.** It states both readings, instrument and transport.
   - **B4.** It uses r2 O2's wording: "no support", not "rules out".
   - **B5.** It uses r2 W4's sentence: the additivity is a property of our filed counts, not of the
     theory.

   Narrowing a permitted claim is allowed; widening it is not.
4. **The dimension fact is in every block where H1 passes.** Within every domain, |U| orders cells
   as their mode dimension does. That was found from the filed values before any result, and it
   means this grid cannot show |U| carrying stability content beyond dimension. An abstract that
   reported an H1 pass without that sentence would imply exactly the claim the grid cannot
   support. f divides the dimension out, so the hedged contrast ("not a dimension proxy by
   construction") is allowed for H2.
5. **The uncovered blocks were resolved by the code, not by a new branch.** The old tree asked
   yes/no questions, but the frozen verdict rules have three or four outcomes each. Deriving the
   framings from the code's own conditions covers every combination, and the coverage check proves
   it. No framing was added that the code cannot reach, and none was fitted to an outcome.
6. **Few citations, many placeholders.** An arXiv abstract has no room for a reference list. Only
   the theory under test is cited, and the `\citep` becomes "(arXiv:2610.02344)" on submission,
   because arXiv's abstract field is plain text. Every grid number is a `[[TBD]]`, including the
   GPU-hours used, because the grid is still running.
7. **The release sentence is shared.** It is the claim that survives the worst framing
   (`research-question.md` §5).
