# Draft — Abstract

**Status.** Drafted 2026-11-30, while phase P4 of the training grid is running. **The verdicts of
H1–H5 are not known, and nothing below reports one.** No benefit estimate, correlation or sign
from the grid appears here, including from the read-only interim reports (`results/interim/`),
which stay powerless. Every number the final grid will supply is a placeholder `[[TBD: …]]`.

**How to assemble it at M7.** Keep the shared opening and the one block whose branch the scorecard
reaches (`docs/paper/outline.md` §4, B1–B7). Delete every other block and every marker. Two
branches can co-occur with another one, as in the introduction:

- **B5** (an interaction-dominated grid) can sit beside any branch. Use the realised branch's
  block and add the B5 splice sentence.
- **B7** (H2 underpowered) can sit beside H1 passing or failing. Use the B7 block, or add the B7
  splice sentence to the block that describes H1 and the chain.

The blocks marked `UNCOVERED` are **not pre-registered branches**. They cover verdict
combinations that no branch in outline §4 names. Their text only restates what each hypothesis's
own pre-registered wording (`research-question.md` §4) says the verdict means. Before any of them
is used, the user must rule on how the combination is framed.

**What every block must contain** (`04-evaluation.md` §7.7): the pass/fail verdict of both
confirmatory hypotheses, H1 and H2, whatever they are. Each block states them.

**Which numbers are already facts.** The design (24 cells, three backbone families, eight
datasets, three domains), the hardware (one 4 GB laptop GPU), the 300 GPU-hour budget, and the
freeze before any GPU run are on record (`prereg/preregistration.md`; `results/gate-ledger.md`
Entries 6 and 14). They are stated as facts.

**Citation.** One ID, in the house style: arXiv:2610.02344 (`costa2026drive`), re-fetched from the
arXiv Atom API on 2026-11-30 at 09:57Z. Its title is "Drive vs. Decay: On the Training Dynamics of
Joint-Embedding Predictive Architectures", and it is still v1.

**Word budget.** ≤ 250 words per variant, *counting the shared opening*: a reader sees the opening
plus one block. Counts are in the table at the end. They were measured with `wc -w` after
stripping markers, and they count placeholders as written.

---

## Shared opening (every branch)

> Whether pretraining a joint-embedding predictive architecture (JEPA) beats training from
> scratch on a new domain is hard to predict and backbone-dependent. Drive-vs-Decay
> [arXiv:2610.02344, `costa2026drive`], a quantitative theory of early JEPA training dynamics,
> defines a stability ratio μ, computable on a CPU before training, that governs early collapse.
> We test, under pre-registration, whether μ at initialisation predicts the within-domain rank and
> sign of JEPA's frozen-probe benefit over from-scratch training matched in compute, stopping and
> tuning. The grid has 24 cells: three backbone families × eight time-series, audio and tabular
> datasets. Predictions and analysis rules were frozen and externally timestamped before any GPU
> run, and a three-link mediator chain localises any failure. Everything ran on one 4 GB laptop
> GPU, within a 300 GPU-hour budget ([[TBD: GPU-hours]] used).

---

## Results and claim, one block per branch

<!-- B1 -->
> Both confirmatory hypotheses passed. μ ranked the benefit within domains (pooled Spearman
> [[TBD: ρ̂ (95% CI)]]; ρ ≥ 0.5 in [[TBD: k]] of 3 domains), and frozen per-domain thresholds
> predicted its sign (balanced accuracy [[TBD: per scored domain]]). It beat every trivial control
> and a one-epoch diagnostic by the pre-registered margin; both mediator links held.
> Drive-vs-Decay's μ thus transports outside its home regime. For small-scale transplants in the
> domains tested, it is a zero-GPU go/no-go reading for choosing a backbone. We release the grid,
> to our knowledge the first cross-domain controlled pretrain-versus-scratch grid with predictions
> filed before training, with every seed.

<!-- B1, add only if H3 passed (main effects ≥ 60 % and the backbone ordering matched); if H3 failed through interactions, add the B5 splice sentence instead; if it failed through the ordering, see U6 -->
> μ's predictor-side factor ordered the backbones as their fitted effects did, consistent with
> backbone-dependent benefit.

<!-- B2 -->
> Both confirmatory hypotheses passed. μ ranked the benefit within domains (pooled Spearman
> [[TBD: ρ̂ (95% CI)]]) and predicted its sign (balanced accuracy [[TBD: per scored domain]]), and
> both mediator links held. But a one-epoch diagnostic, the early slope of effective rank,
> predicted as well ([[TBD: Δρ, one-sided 90% CI]]): μ's incremental value failed. Early collapse
> diagnostics predict transplant benefit; the a-priori theory adds nothing measurable over one
> epoch of training, and we claim no gauge that works before training. We release the grid, to our
> knowledge the first cross-domain controlled pretrain-versus-scratch grid with predictions filed
> before training, with every seed.

<!-- B2 + U1 splice sentence (the one-epoch diagnostic ties μ, and so does another control; see U1) -->
> Nor was μ shown to beat [[TBD: control]] ([[TBD: Δρ, one-sided 90% CI]]).

<!-- B3 -->
> H1 [[TBD: verdict]]; H2 [[TBD: verdict]]. The mediator chain localises the outcome. Its first
> link failed in [[TBD: domain(s)]]: there, μ at initialisation did not rank the realised early
> collapse. The source theory validates this initialisation-time quantity on tabular data only and
> calls it null on images, so the failure fits an estimator that is the wrong instrument there as
> well as a theory that does not transport there; the design cannot tell which. We release the
> grid, to our knowledge the first cross-domain controlled pretrain-versus-scratch grid with
> predictions filed before training, with every seed.

<!-- B4 -->
> H1 [[TBD: verdict]]; H2 [[TBD: verdict]]. The mediator chain localises the outcome. μ at
> initialisation ranked the realised early collapse in every domain ([[TBD: link-1 ρ per domain]]),
> but that early collapse did not rank the benefit ([[TBD: link-2 verdicts]]). Early-phase stability
> is real and predictable from μ outside the theory's home regime, but it is not the bottleneck for
> transplant benefit, which rules it out as the mechanism behind our grid's backbone effects. We
> release the grid, to our knowledge the first cross-domain controlled pretrain-versus-scratch grid
> with predictions filed before training, with every seed.

<!-- B5 -->
> Backbone × dataset interactions carried [[TBD: share (95% CI)]] of the grid's non-seed variance,
> more than the main effects combined (H3 falsified). A factorised μ can express main effects but
> not interactions, so it is structurally unable to predict this grid, a failure the theory's own
> factorisation makes precise. The backbone dependence of benefit in this grid needs an account that
> can express interactions. H1 [[TBD: verdict]]; H2 [[TBD: verdict]]; mediator links [[TBD: verdicts]]. We
> release the grid, to our knowledge the first cross-domain controlled pretrain-versus-scratch grid
> with predictions filed before training, with every seed.

<!-- B5 splice sentence (B5 beside another branch) -->
> Backbone × dataset interactions nonetheless dominated the grid ([[TBD: share (95% CI)]] of
> non-seed variance; H3 falsified), which a factorised μ cannot express.

<!-- B6 -->
> The verdicts are mixed: H1 [[TBD: verdict]]; H2 [[TBD: verdict]]. Read domain by domain, they form
> a validity map. μ met its pre-registered within-domain criteria in [[TBD: domains]] and was
> noise-limited in [[TBD: domain]], where [[TBD: n]] of [[TBD: m]] cells were sign-resolvable.
> Backbone, dataset and interaction effects account for [[TBD: shares]] of the benefit's non-seed
> variance. That [[TBD: domain]] might be noise-limited was disclosed before any run. We release the
> grid, to our knowledge the first cross-domain controlled pretrain-versus-scratch grid with
> predictions filed before training, with every seed.

<!-- B7 -->
> H2 is underpowered: [[TBD: n]] of 24 cells were sign-resolvable and [[TBD: m]] domains could be
> scored, against pre-registered minimums of 12 and 2, so we make no claim about sign prediction.
> H1 [[TBD: verdict]] and the mediator links ([[TBD: verdicts]]) stand on their own. The power
> design, with test sets of at least 1,000 and five scratch seeds, was insufficient against the
> realised seed noise ([[TBD: realised SEs]] against a planned 0.9–1.5 points). We release the grid,
> to our knowledge the first cross-domain controlled pretrain-versus-scratch grid with predictions
> filed before training, with every seed.

<!-- B7 splice sentence (B7 beside another branch) -->
> H2 was underpowered ([[TBD: n]] of 24 cells resolvable, [[TBD: m]] domains scored); we make no
> sign claim.

---

## Combinations no branch covers (not pre-registered; for the user's ruling)

Each block below names a verdict combination that outline §4 does not map to a branch. The text
says only what the verdicts are and what the hypothesis's own pre-registered wording says they
mean. It makes no branch-level claim. The report lists all of them, U1–U8, with the reasons.
U1 is a complete block. U2–U5 are results text only, so append the release sentence of any block
(21 words) to them. U6–U8 are splice sentences.

<!-- UNCOVERED: U1 — H1+H2 pass and both links hold, μ beats the one-epoch diagnostic, but another control (dataset size, spectral slope, intrinsic dimension, or either half of μ) ties or beats μ, so H5 is falsified. B1 needs H5 to pass; B2 needs the one-epoch diagnostic to be the control that ties. (If the one-epoch diagnostic also ties, use B2 and add the "B2 + U1" splice sentence.) -->
> Both confirmatory hypotheses passed (pooled Spearman [[TBD: ρ̂ (95% CI)]]; balanced accuracy
> [[TBD: per scored domain]]), and both mediator links held. μ beat the one-epoch training
> diagnostic, but it was not shown to beat [[TBD: control]] ([[TBD: Δρ, one-sided 90% CI]]), so its
> incremental value (H5) failed. By H5's pre-registered reading, the theory adds nothing over
> [[TBD: control]] here, and we claim no gauge. We release the grid, to our knowledge the first
> cross-domain controlled pretrain-versus-scratch grid with predictions filed before training, with
> every seed.

<!-- UNCOVERED: U2 — H1+H2 pass and both links hold, but H5 is "not supported": μ beats every control with a one-sided 90 % lower bound above 0, yet by less than the 0.10 margin against at least one. B1 needs H5 to pass; B2 needs a tie. -->
> Both confirmatory hypotheses passed ([[TBD: pooled ρ̂; balanced accuracy]]) and both mediator
> links held. μ beat every control, but by less than the pre-registered margin against
> [[TBD: control(s)]], so its incremental value (H5) is not supported, and we claim no gauge.

<!-- UNCOVERED: U3 — the first link is "indeterminate" in at least one domain (0.4 ≤ ρ < 0.7 with its CI's lower bound above 0, or undefined) and fails in none. B3 needs a failure; B1, B2 and B4 need the link to hold in every domain. -->
> H1 [[TBD: verdict]]; H2 [[TBD: verdict]]. The first mediator link neither held nor failed in
> [[TBD: domain(s)]] ([[TBD: ρ (95% CI)]] against a hold threshold of 0.7 and a failure threshold of
> 0.4), so the chain localises nothing there.

<!-- UNCOVERED: U4 — H1 and/or H2 pass, but a link fails (L1 somewhere, which the tree sends to B3; or L2, which it sends to B4). Neither branch's claims address a confirmatory pass. H4's own text names this case: μ beating its own realised trajectory contradicts the mediation account and is reported as exploratory. -->
> H1 [[TBD: verdict]]; H2 [[TBD: verdict]]. μ predicted the benefit, but not through the
> pre-registered route: [[TBD: link 1 failed in … / link 2 failed in …]]. This contradicts the
> mediation account the design assumed. We report it as exploratory and claim neither the bridge nor
> a gauge.

<!-- UNCOVERED: U5 — both links hold in every domain, yet H1 and H2 both fail (falsified or not supported; H2 not underpowered). 04 §7.7 calls this "mixed", but B6's claim presupposes at least one domain where μ meets its criteria. -->
> Both mediator links held ([[TBD: ρ per link and domain]]), yet μ did not predict the benefit
> directly: H1 [[TBD: verdict]]; H2 [[TBD: verdict]]. Two links that each clear their thresholds did
> not compose into a usable prediction at this sample size.

<!-- UNCOVERED: U6 (a splice sentence) — H3 falsified by its second clause (the backbone ordering mismatches in ≥ 2 domains while H1 passes), or H3 "not supported" or "not estimable". B5 covers only the interaction clause. -->
> μ's predictor-side backbone ordering mismatched the fitted one in [[TBD: domains]] (H3
> falsified): μ predicts, but not through its factorisation.

<!-- UNCOVERED: U7 (a splice sentence replacing the B7 block's power sentence) — H2 underpowered while the realised standard errors lie inside the planned 0.9–1.5-point envelope. Outline B7 attributes underpower to seed noise; here the cause is benefit size. -->
> Realised standard errors stayed inside the planned envelope ([[TBD: realised SEs]]), so too few
> cells were resolvable because their benefits were small, not because seed noise exceeded plan.

<!-- UNCOVERED: U8 (a splice sentence for the B3 block) — L1 fails in some domains and holds in others, and L2 fails in a domain where L1 held. The tree reaches B3; B4's claim needs L1 to hold everywhere. H4's localising clause gives the per-domain reading. -->
> In [[TBD: domain(s)]], where the first link held, the second failed: there, early collapse was
> predictable from μ but did not rank the benefit.

---

## Word counts (measured)

Measured on 2026-11-30 with an awk word split over the blockquote lines (the same rule as
`wc -w`), markers excluded and placeholders counted as written. The shared opening has
**126 words**.

| Block | Block words | With the opening | Common co-occurrence | Total |
|---|---|---|---|---|
| B1 | 101 | 227 | + H3 sentence (15) / + B5 splice (23) / + U6 (20) | 242 / 250 / 247 |
| B2 | 100 | 226 | + B2-U1 splice (13) / + B5 splice (23) | 239 / 249 |
| B3 | 95 | 221 | + U8 (24) / + B5 splice (23) / + B7 splice (18) | 245 / 244 / 239 |
| B4 | 95 | 221 | + B5 splice (23) / + B7 splice (18) | 244 / 239 |
| B5 | 95 | 221 | + B7 splice (18) | 239 |
| B6 | 89 | 215 | + B5 splice (23) / + B7 splice (18) | 238 / 233 |
| B7 | 95 | 221 | U7 in place of the power sentence (28 for 29) / + B5 splice (23) | 220 / 244 |
| U1 | 85 | 211 | — | — |
| U2 | 41 | 167 | — | — |
| U3 | 39 | 165 | — | — |
| U4 | 49 | 175 | — | — |
| U5 | 42 | 168 | — | — |

Every single block, and every block with one splice, is ≤ 250. **Three-way combinations** (for
example B3 + U8 + the B7 splice, 263; or B4 + B5 + B7, 262) run 10–15 words over. At M7, shorten
the release sentence to "We release the grid with every seed." The priority claim it drops is
already in the introduction (contribution 2).

---

## Why it's written this way

*A note for the investigator, not paper text.*

1. **One opening, seven endings.** The opening holds under every outcome: the problem, the theory,
   the test and the design. Only the results sentence and the claim it licenses change. Writing all
   seven endings now, before the data, is the narrative pre-registration of outline §0. If the
   abstract were drafted after the scorecard, its framing would drift, almost without anyone
   noticing, toward whatever the numbers flatter.
2. **Both confirmatory verdicts appear in every block.** The evaluation spec fixes this
   (`04-evaluation.md` §7.7): H1 and H2 are stated pass or fail in the abstract whatever they are.
   A null abstract that hid the verdicts behind the mediator story would be the spin the design
   forbids.
3. **Each block's claim copies outline §4 and goes no further.** B1's gauge is scoped to
   "small-scale transplants in the domains tested" and framed as choosing a backbone, never as
   saving compute. B2 retracts the gauge outright. B3 states both readings, instrument and
   transport. B4 narrows "the leading candidate mechanism for 2609.31680" to "our grid's backbone
   effects", as the introduction does, because 2609.31680 studies forecasting and our time-series
   tasks are classification. Narrowing a permitted claim is allowed; widening it is not.
4. **The outline's old abstract (§2) was not reused as written.** It called Drive-vs-Decay "the
   field's only dynamics theory" and the grid "the first … grid" without a hedge. Our own related
   work cites another JEPA dynamics analysis, so "only" is gone (outline Flags item 4). "First"
   survives only as "to our knowledge", and the Discussion (§6.1) states the search it rests on.
5. **Why the uncovered blocks exist.** The decision tree asks yes/no questions, but the verdict
   rules frozen later (closure Q1–Q6) have three or four outcomes each: *pass*, *falsified*, *not
   supported*, *indeterminate*, *underpowered*. Some combinations therefore land on no branch. The
   known one is U1, where a control other than the one-epoch diagnostic ties μ. Inventing a branch
   for these now would be a post-hoc addition dressed as a prior commitment. The blocks therefore
   report the verdicts, quote what the hypothesis text says they mean, and wait for a ruling.
6. **Few citations, many placeholders.** An arXiv abstract has no room for a reference list. Only
   the theory under test is cited. The negative-result papers that motivate the question are cited
   in the introduction. Every grid number is a `[[TBD]]`, including the GPU-hours used, because
   the grid is still running. Quoting an interim number would anchor the final text to a reading
   the protocol declares powerless.
7. **The release sentence repeats in every block on purpose.** It is the claim that survives the
   worst branch (`research-question.md` §5). Each block is complete, so whichever one survives the
   M7 edit carries it.
