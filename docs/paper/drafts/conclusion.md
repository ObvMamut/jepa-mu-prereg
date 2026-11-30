# Draft — §8 Conclusion

**Status.** Drafted 2026-11-30, while phase P4 of the training grid is running. **The verdicts of
H1–H5 are not known, and nothing below reports one.** No benefit estimate, correlation or sign
from the grid appears here, including from the read-only interim reports (`results/interim/`),
which stay powerless. Every number the final grid will supply is a placeholder `[[TBD: …]]`.

**How to assemble it at M7.**

- Keep the paragraph of the realised branch (`docs/paper/outline.md` §4) and the closing paragraph,
  which holds on every branch.
- Delete the rest and the markers.
- B5 can be added beside any branch, and B7 beside any branch in which H2 is underpowered.
- The `UNCOVERED` paragraphs are not pre-registered branches. They match the uncovered blocks of
  `abstract.md` and `discussion.md`, and they need the user's ruling before use.

**Citations.** None. A conclusion restates what the paper has already supported, so every source
is cited where its claim is made (§1, §6, §7).

---

## 8. Conclusion

<!-- B1 -->
We asked whether a quantity from JEPA theory, computed on a CPU before any training, can say
where JEPA pretraining will pay off. Under pre-registration, across 24 cells in three domains, it
could. Drive-vs-Decay's μ, evaluated at initialisation, ranked the frozen-probe benefit within
domains and predicted its sign. It beat every trivial control and a one-epoch training
diagnostic, and both links of the mediator chain held. The theory's quantity therefore transports
outside its home regime. Within the domains and scale tested, it is a zero-GPU go/no-go reading
for choosing a backbone in small-scale transplants. μ at our initialisation is close to a count
of dimensions, and the theory's decoupling holds only loosely on our data. The result therefore
shows that μ predicts, not that it predicts for the theory's reasons.

<!-- B2 -->
Under pre-registration, Drive-vs-Decay's μ, evaluated at initialisation, ranked JEPA's
frozen-probe benefit within domains and predicted its sign, and both links of the mediator chain
held. But the slope of effective rank over one epoch of training predicted as well. Early collapse
diagnostics predict transplant benefit, and the a-priori theory adds nothing measurable over one
epoch of training. As we committed to before any run, we withdraw the claim of a gauge that works
before training. The mediator chain is the result.

<!-- B3 -->
We asked Drive-vs-Decay's μ, evaluated at initialisation, to predict JEPA's transplant benefit in
three domains it was never validated on. In [[TBD: domain(s)]], it failed the first step: it did
not rank the realised early collapse. This design cannot say whether the theory does not
transport there or our initialisation-time estimator is the wrong instrument there, so we say
both. The result is a scoping map for the theory outside its home regime, and the benefit grid
stands on its own.

<!-- B4 -->
μ, evaluated at initialisation, ranked the realised early collapse in every domain, but early
collapse did not rank the benefit. Early stability is real, and it is predictable before training
outside the theory's home regime. It is not the bottleneck for whether JEPA pretraining pays off in
our grid, and it is ruled out as the mechanism behind the grid's backbone effects. A practitioner
who sees stable early training has learned that the representations will grow, not that
pretraining will help.

<!-- B5 -->
The benefit grid was dominated by backbone × dataset interactions. A factorised μ separates into a
data part and a backbone part, so it cannot express them, for a reason the theory's own
factorisation makes precise. The backbone dependence of JEPA's benefit in our grid needs an
account that can express interactions, and factorised accounts are ruled out as its mechanism.

<!-- B6 -->
The verdicts were mixed, and the pre-registered reading is a validity map. μ met its
within-domain criteria in [[TBD: domains]] and was noise-limited in [[TBD: domain]], a risk
disclosed before any run. The map tells the next study two things: where the theory's extension
has been tested and survived, and where, at this scale, benefits are too small next to seed noise
for any predictor to be checked.

<!-- B7 -->
Too few cells were sign-resolvable for H2 to give a verdict: [[TBD: n]] of 24 cells, in
[[TBD: m]] scored domains. We therefore make no claim about predicting the sign of benefit. H1
[[TBD: verdict]] and the mediator chain [[TBD: link verdicts]] stand on their own. The power design
was insufficient against the realised seed noise; it used test sets of at least 1,000 and five
scratch seeds per cell. A test of sign prediction at this scale needs more seeds per cell, and
the same budget then buys fewer cells.

<!-- UNCOVERED: U1 — H1+H2 pass and both links hold, μ beats the one-epoch diagnostic, but another control ties μ (H5 falsified). Needs the user's ruling. -->
μ, evaluated at initialisation, ranked JEPA's frozen-probe benefit within domains and predicted
its sign, and both links of the mediator chain held. But μ was not shown to beat
[[TBD: control]]. By H5's pre-registered reading, the theory adds nothing over that statistic
here. We therefore claim no gauge.

<!-- UNCOVERED: U2 — H1+H2 pass, both links hold, H5 "not supported". Needs the user's ruling. -->
μ ranked and signed JEPA's frozen-probe benefit within domains, and both links held. But it beat
[[TBD: control(s)]] by less than the pre-registered margin, so its incremental value is not
supported, and we claim no gauge.

<!-- UNCOVERED: U3 — link 1 indeterminate in ≥ 1 domain, failing in none. Needs the user's ruling. -->
H1 [[TBD: verdict]] and H2 [[TBD: verdict]]. The first link of the mediator chain neither held
nor failed in [[TBD: domain(s)]], so the chain localises nothing there. We report the verdicts
without a branch-level conclusion.

<!-- UNCOVERED: U4 — H1 and/or H2 pass with a failed link. Needs the user's ruling. -->
μ predicted the benefit ([[TBD: H1, H2 verdicts]]), but not through the pre-registered route:
[[TBD: the failed link and domain(s)]]. That contradicts the mediation account the design assumed.
We report it as exploratory and claim neither the bridge nor a gauge.

<!-- UNCOVERED: U5 — both links hold, H1 and H2 both fail. Needs the user's ruling. -->
Both links of the mediator chain held, yet μ did not predict the benefit directly (H1
[[TBD: verdict]]; H2 [[TBD: verdict]]). Links that each cleared their thresholds did not compose
into a usable prediction at this sample size.

<!-- UNCOVERED: U6 — a sentence beside any paragraph: H3 falsified through the backbone ordering, or not supported / not estimable. Needs the user's ruling. -->
H3 [[TBD: verdict]]. [[TBD: if falsified through the ordering: μ predicts, but not through its
claimed factorisation.]]

<!-- UNCOVERED: U7 — replaces the B7 power sentence when realised errors stayed inside the planned envelope. Needs the user's ruling. -->
Realised standard errors stayed inside the planned envelope, so too few cells were resolvable
because JEPA's benefits at this scale were small, not because noise exceeded plan.

<!-- UNCOVERED: U8 — a sentence for the B3 paragraph: link 2 failed in a domain where link 1 held. Needs the user's ruling. -->
In [[TBD: domain(s)]], where the first link held, the second failed. We report this as H4's
per-domain verdict, without the mechanism-level claim, which needs the first link to hold
everywhere.

<!-- ALL BRANCHES: the closing paragraph -->
The pre-registered scorecard is H1 [[TBD: verdict]], H2 [[TBD: verdict]], H3 [[TBD: verdict]],
H4 [[TBD: link verdicts]] and H5 [[TBD: verdict]] (Table [[TBD]]). Whatever the verdicts, the
study leaves the same things behind [[TBD: archive and URL]]:

- the controlled 24-cell pretrain-versus-scratch grid with every seed, to our knowledge the first
  that spans several domains and filed its predictions before training (§6.1 states the search);
- the filed μ predictions with the code that recomputes them;
- the singular-value logs of every pretraining run;
- the gate ledger.

It also shows that a pre-registered, multi-seed test of a dynamics theory fits on one 4 GB laptop
GPU, within a 300 GPU-hour budget, of which it used [[TBD: total GPU-hours]].

---

## Why it's written this way

*A note for the investigator, not paper text.*

1. **One short paragraph per branch.** The outline gives the conclusion two jobs: the scorecard
   summary and the release pointers (outline §3.1, row 8). Each paragraph answers the paper's
   question in the branch's own words from outline §4, and the closing paragraph carries what holds
   on every branch. A reader who skips to the end gets the verdict and the deliverables without
   meeting a new claim.
2. **No new claim and no new citation.** A conclusion that says something the Discussion did not
   support is the most common place for overclaiming to hide. Every sentence here restates a
   sentence of the matching `discussion.md` block in fewer words.
3. **The positive paragraph keeps its caveat.** B1 ends on "μ predicts, not … for the theory's
   reasons". The caveat (threats C1 and C6) belongs to the result, not to a limitations section the
   reader may skip. A success paragraph without it would claim more than the design can show.
4. **The null paragraphs end on what still stands.** B3 ends on the grid, B4 on what a practitioner
   learns, and B7 on what the next study needs. A null result framed only as "μ failed" reads as a
   shrug. The design was built so that no outcome is one (`research-question.md` §5).
5. **The uncovered paragraphs mirror the other two files.** U1–U8 appear in all three drafts with
   the same scope. Whatever ruling the user makes on one of them then lands in three places at once,
   and the abstract, discussion and conclusion cannot drift apart.
6. **"To our knowledge" appears once, with a pointer to the search.** It points to §6.1, where the
   search and its limits are stated, so that the hedge refers to something a reader can check.
