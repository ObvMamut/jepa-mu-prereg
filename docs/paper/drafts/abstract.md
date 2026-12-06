# Draft — Abstract

**Status.** Assembled at M7 on 2026-12-06 from the pre-result draft (`6c99ac8`, pushed). That
draft was written on 2026-11-30, before any result, as one shared opening plus a block for every
framing of `docs/paper/branch-map-v2.md`; it stays in git history as the record of what was written
before the data. This version keeps only the blocks of the framing the decision tree resolved to
(results-template §11): headline **B6**, **B7** "if scoring only", **B3** "if anchor not OK" in time
series, audio and tabular, and **B5**. Every untaken block, every marker and every placeholder is
gone. The placeholders were filled from `results/scorecard.md` (H2's resolvable count; the H3
table's interaction share); the confirmatory sentence is the results fill's T-AB-2, taken verbatim
from `task-FILL-report.md` §6 (the filled form of results-template §9's T-AB-2).

**Changed beyond filling, by the controller's rulings of 2026-12-06** (framing deviations FD-5 and
FD-6, logged in `task-M7-FRONT-report.md`; Appendix A.4.7 and gate ledger Entry 24 record them):

- **FD-5.** B6's sentence "The pre-registered positive result was not reached: the results are
  mixed." is dropped, because T-AB-2 already ends "…so the result is reported as mixed".
- **FD-6.** A sentence is added after T-AB-2: "JEPA's frozen-probe benefit was negative in 23 of
  24 cells, including all 19 sign-resolvable cells." It states, with the same numbers, the fact
  that results-template deviation 2 added to §5.1 (`c12de57`; scorecard, signs table: 23 of 24
  Δ̂ < 0, all 19 resolvable cells "−"). B7's sentence now gives the reason no domain was scored,
  in §5.3's terms: "H2 was underpowered: in every domain the resolvable cells shared one sign, so
  no domain could be scored and we make no sign claim." Its parenthesis "(19 of 24 cells
  resolvable, 0 domains scored)" went, since the added sentence carries the 19 and "no domain
  could be scored" carries the 0.

**Changed in the M7 fix round** (2026-12-06, task M7-FIX, after two whole-paper reviews; the
controller's rulings, recorded in Appendix A.4.7 and gate ledger Entry 24):

- **The anchor (review B, B-C1).** The B3 sentence ended "…there, which fits either a wrong
  instrument or a theory that does not transport." It now ends "…there." and is followed by "The
  CIFAR-100 anchor check also did not pass, so a wrong instrument, a theory that does not transport
  and an implementation fault remain open." The abstract's B3 block had no anchor conditional, so
  it offered only the two readings that the tree withholds once anchor OK is false (§5.4.1).
- **The checkpoints (B-I1).** FD-6's sentence now opens "At the pre-registered checkpoints,".
- **The theory's claim (B-M10).** "that governs early JEPA collapse" became "proposed to govern
  early JEPA collapse": the abstract no longer states the theory's claim as fact.
- **The release sentence, by the pre-result draft's own overflow step (c).** With the three
  changes above the assembly had 264 words. Steps (a) and (b) have nothing to act on here (no B8
  block, no B7 cause conditional, one chain block), so step (c) was applied, as `6c99ac8`'s
  `abstract.md` (l.27–30) words it: "(c) shorten the release sentence to "We release the grid with
  every seed." The priority claim it drops is in the introduction (contribution 2)." The text is
  the one review B proposed (`review-M7-B.md`, "The abstract"), plus B-M10.

**How it was assembled.** The paper text is the blockquote; everything unquoted is a note. The
pre-result draft's seven slots were filled in its order:

1. the shared opening, unchanged;
2. the confirmatory sentence: T-AB-2 in place of the draft's own "Confirmatory results: …" form,
   because results-template §9 makes the abstract's confirmatory sentence the filled form of
   T-AB-1 / T-AB-2, and T-AB-2's trigger holds (H1 = falsified, H2 = underpowered);
3. the headline: B6 alone, then dropped by FD-5 (above), with the FD-6 sentence in its place.
   Its three conditionals do not hold: "if H1 passed and H2 did not" and "if H2 passed and H1 did
   not" need a pass, and "if neither passed and both mediator links held in every domain" needs
   the chain held, while L1 and L2 failed in every domain;
4. B7, without a cause conditional: both conditionals need fewer than 12 resolvable cells, and 19
   resolved. The abstract has no "if scoring only" conditional, so the B7 block stands alone, with
   FD-6's reason;
5. one chain block: B3, naming all three domains. The abstract's B3 has no anchor conditional;
6. the H3 block: B5;
7. the shared release sentence, shortened in the M7 fix round by overflow step (c).

The assembly had 248 words at M7, so no overflow step was needed then. The fix round's additions
took it over 250, and step (c) brought it to 250 (see the word count below).

**Naming and the dimension fact.**

- The two confirmatory statistics are named apart (r2 W2): |U| = `unstable_count` for H1 (and H4,
  H5), and f = `frac_unstable` for H2. H3b reads μ's predictor-side scalar T_b.
- At our initialisation, |U| orders the cells of each domain as their mode dimension does. That was
  established from the filed values on 2026-11-30, before any result (`exploratory-plan.md` §3).
  No block here claims that H1 passed, so the dimension sentence has no host in this framing.

**Which numbers are already facts.** The design (24 cells, three backbone families, eight
datasets, three domains), the hardware (one 4 GB laptop GPU), the 300 GPU-hour budget, and the
freeze before any GPU run are on record (`prereg/preregistration.md`; `results/gate-ledger.md`
Entries 6 and 14). They are stated as facts.

**Citation.** One ID, in the house style: arXiv:2610.02344 (`costa2026drive`), re-fetched from the
arXiv Atom API on 2026-11-30 at 09:57Z. Its title is "Drive vs. Decay: On the Training Dynamics of
Joint-Embedding Predictive Architectures", and it is still v1 (re-checked by the gate-day scoop
sweep of 2026-12-03, gate ledger Entry 21).

---

## Abstract

> Whether pretraining a joint-embedding predictive architecture (JEPA) beats training from
> scratch on a new domain is hard to predict and backbone-dependent. Drive-vs-Decay
> [arXiv:2610.02344, `costa2026drive`] defines a stability ratio μ, computable on a CPU before
> training, proposed to govern early JEPA collapse. Under pre-registration, we test whether μ at
> initialisation predicts the within-domain rank (via its unstable-mode count |U|) and sign (via
> its unstable fraction f) of JEPA's frozen-probe benefit over matched from-scratch training, on
> three backbone families × eight time-series, audio and tabular datasets. Predictions were
> frozen before any GPU run, a mediator chain localises failures, and everything ran on one 4 GB
> laptop GPU. Of the two confirmatory hypotheses, H1 is falsified and H2 is underpowered. By the
> pre-registration a positive result is claimed only when both pass, so the result is reported as
> mixed. At the pre-registered checkpoints, JEPA's frozen-probe benefit was negative in 23 of 24
> cells, including all 19 sign-resolvable cells. H2 was underpowered: in every domain the
> resolvable cells shared one sign, so no domain could be scored and we make no sign-prediction claim. The
> first mediator link failed in time series, audio and tabular: |U| did not rank realised early
> collapse there. The CIFAR-100 anchor check also did not pass, so a wrong instrument, a theory
> that does not transport and an implementation fault remain open. Backbone × dataset
> interactions dominated the grid (share 0.7797; H3 falsified), which our filed counts,
> log-additive at our initialisation, cannot follow. We release the grid with every seed.

---

## Word count (measured)

Measured on 2026-12-06, after the M7 fix round, with the pre-result draft's rule: a word split
over the blockquote lines, the same as `wc -w`, with the `>` marks removed. The assembly has **250
words**, exactly the 250-word budget, after overflow step (c). Per part: the shared opening 105,
T-AB-2 31, the sign sentence 19, B7 with its reason 24, B3 with its anchor sentence 43 (19 + 24),
B5 21 and the release sentence 7 (105 + 31 + 19 + 24 + 43 + 21 + 7 = 250). Before step (c) it had
264 (release sentence 21). At M7, before the fix round, it had 248 (opening 104, sign sentence
15, B3 32, release 21); before FD-5 and FD-6 it had 237 (B6 11, B7 17).

For arXiv's plain-text abstract field, the `\citep` becomes "(arXiv:2610.02344)" on submission,
because that field takes no citations or LaTeX. In that form the abstract has 1,629 characters
and 249 words (`wc -m` and `wc -w`, the lines joined by spaces, no trailing newline), under arXiv's
1,920 characters. The same measure gave 1,640 characters before the fix round.

The pre-result word-count table and the enumeration of every possible assembly
(`docs/paper/branch-map-v2-evidence/abstract_words.py`) are in `6c99ac8`. Its row for "B6
neither" (without the chain-held conditional) ranged from 164 to 290 words before the overflow
steps; this assembly needed step (c) after the fix round's additions. The budget is now full: a
further edit that adds a word must remove one.

---

## Why it's written this way

*A note for the investigator, not paper text. Written before any result; it explains how the
pre-result draft was designed, and it is unchanged at M7.*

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
