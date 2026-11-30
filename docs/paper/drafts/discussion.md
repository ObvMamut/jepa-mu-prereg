# Draft — §6 Discussion

**Status.** Drafted 2026-11-30, while phase P4 of the training grid is running. **The verdicts of
H1–H5 are not known, and nothing below reports one.** No benefit estimate, correlation or sign
from the grid appears here, including from the read-only interim reports (`results/interim/`),
which stay powerless. Every number the final grid will supply is a placeholder `[[TBD: …]]`.

**How to assemble it at M7.**

- §6.1, §6.3, §6.4 and §6.5 hold under every branch. A sentence inside them that needs a
  particular branch is marked with that branch.
- §6.2 has one block per branch of `docs/paper/outline.md` §4. Keep the block of the realised
  branch and delete the rest and the markers. Two branches can co-occur with another:
  - **B5** (an interaction-dominated grid) can sit beside any branch, so keep its block too;
  - **B7** (H2 underpowered) can sit beside H1 passing or failing.
- The blocks marked `UNCOVERED` are **not pre-registered branches**. They cover verdict
  combinations that no branch in outline §4 names. Their text says what the verdicts are and what
  the hypothesis's own pre-registered wording (`research-question.md` §4) says they mean, and it
  makes no branch-level claim. Before any of them is used, the user must rule on the framing.

**Labels.** Branch labels (B1–B7) appear only in markers. Backbone families are named in the
paper text (the Transformer, the convolutional network, the MLP-Mixer), because the specs call
them B1–B3. "Threat C1" and "threat C6" are the construct-validity threats of §7
(`threats-to-validity.md`), not H5's controls C1–C6, which the text names instead.

**Facts used, none of them outcomes.** These were filed at P0, before any training, and are in
Methods or §7:

- the saturation count, 10 of 24 primary cells (Methods §3.4);
- the count's near-identity with the number of valid mode pairs within each domain (Methods §3.4,
  §4.2.8);
- the two backbone orderings μ carries (Methods §4.2.6);
- the decoupling residuals (§7, threat C6);
- the pre-registered power statements (`04-evaluation.md` §7.7).

No numeral in this draft comes from a grid run.

**Citation provenance.** House style `[arXiv:ID, bibkey]`. Every ID is already cited, verified, in
`introduction.md` or `related-work.md`, and none is new. All were re-fetched from the arXiv Atom
API in one `id_list` request on 2026-11-30 at 09:57Z. Each fetched title matches, and 2610.02344
is still v1. 2609.35473 (†) is used only as the introduction uses it.

### Reading aid (not a paper figure): verdicts → branches, and the holes

```mermaid
flowchart TD
    accTitle: How the final verdicts map to the pre-written outcome branches, and where no branch applies
    accDescr: After P7 the scorecard gives per-domain link verdicts and hypothesis verdicts. Link 1 failing in at least one domain leads to B3; link 1 indeterminate somewhere but failing nowhere leads to the uncovered case U3. Link 1 holding everywhere leads to link 2; link 2 failing leads to B4. With both links holding, H1 and H2 both passing leads to H5; H5 passing gives B1, H5 falsified by the one-epoch diagnostic gives B2, H5 falsified by another control gives U1, and H5 not supported gives U2. H1 and H2 mixed across domains gives B6, H2 underpowered gives B7, and both failing gives U5. A confirmatory pass under B3 or B4 is U4, and B3 with link 2 failing in a domain where link 1 held is U8. H3 sits beside every branch: interaction-dominated gives B5, and an ordering mismatch, not supported or not estimable gives U6. B7 with realised errors inside the planned envelope is U7.

    S["Scorecard after P7"] --> L1{"Link 1:<br/>μ ranks early collapse?"}
    L1 -- "fails in ≥ 1 domain" --> B3["B3 theory-scoping null"]
    L1 -- "indeterminate somewhere,<br/>fails nowhere" --> U3["U3"]
    L1 -- "holds in every domain" --> L2{"Link 2:<br/>early collapse ranks benefit?"}
    L2 -- "fails" --> B4["B4 mechanism-level null"]
    L2 -- "holds" --> H12{"H1 and H2"}
    H12 -- "both pass" --> H5{"H5: μ beats<br/>every control?"}
    H12 -- "mixed across domains" --> B6["B6 validity map"]
    H12 -- "H2 underpowered" --> B7["B7 H2 underpowered"]
    H12 -- "both fail" --> U5["U5"]
    H5 -- "pass" --> B1["B1 full positive"]
    H5 -- "one-epoch diagnostic ties" --> B2["B2 honest demotion"]
    H5 -- "another control ties" --> U1["U1 (known gap)"]
    H5 -- "not supported" --> U2["U2"]
    B3 -.-> U4["U4: H1/H2 pass<br/>with a broken link"]
    B4 -.-> U4
    B3 -.-> U8["U8: link 2 fails where<br/>link 1 held"]
    B7 -.-> U7["U7: errors inside<br/>the planned envelope"]
    H3{"H3, beside<br/>every branch"} -- "interaction-dominated" --> B5["B5 structural negative"]
    H3 -- "ordering mismatch,<br/>not supported, not estimable" --> U6["U6"]

    classDef pos fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef null fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    classDef mid fill:#dbeafe,stroke:#2563eb,color:#1e3a5f
    classDef hole fill:#fef9c3,stroke:#ca8a04,color:#713f12
    class B1 pos
    class B3,B4,B5 null
    class B2,B6,B7,S,L1,L2,H12,H5,H3 mid
    class U1,U2,U3,U4,U5,U6,U7,U8 hole
```

B7 is drawn after the links for simplicity. H2 can be declared underpowered on any path, and B7
then joins whatever the links show.

---

## 6. Discussion

### 6.1 Reading the verdicts against claims fixed in advance

This study asked a theory of early JEPA training dynamics to do two things at once that it was
never validated for. It had to work on substrates it had not seen, and it had to predict a
quantity it had never been tested against: the frozen-probe benefit of JEPA pretraining over
matched training from scratch. We also asked this of the theory's quantity *at initialisation*,
because a pre-flight reading cannot wait for training. Before any training run, we wrote down
which claims each outcome would license [[TBD: pointer to the per-branch claim table in
Appendix A]]. Two later edits, made after the interim peeks, removed unsupported priority wording
and corrected one citation's reading; neither added a claim [[TBD: confirm at M7 that no further
edit to the claim table was made]]. This section reads the realised verdicts against those claims
and nothing else. Any interpretation the table did not anticipate appears only in a paragraph
labelled exploratory.

For each outcome we ask three questions:

- What does it say about Drive-vs-Decay [arXiv:2610.02344, `costa2026drive`] outside the regime
  in which it was validated?
- What does it change for a practitioner who has to choose a backbone?
- What does it say about the backbone dependence of JEPA's benefit, which a nine-backbone study of
  time-series forecasting reported and left open [arXiv:2609.31680, `feng2026joint`]?

One boundary applies to the third question throughout. That study concerns forecasting with a
different JEPA instantiation, and our time-series tasks are classification. We therefore speak
about the backbone effects in our own grid. Whether they share a mechanism with the forecasting
result is a question this design cannot answer.

**Two backbone orderings, fixed before any data.** One fact about μ, filed before training, shapes
how the backbone question can come out, because μ carries two different orderings of the families.

- **The unstable-mode count**, which H1 and H2 test, orders the families the same way within every
  primary dataset, as their numbers of valid predictor modes do. The Transformer is lowest, the
  convolutional network next, the MLP-Mixer highest (Methods §4.2.6).
- **μ's predictor-side factor**, which H3 compares with the fitted backbone effects, orders them
  differently: the convolutional network highest, then the MLP-Mixer, then the Transformer.

H1 can therefore pass while H3's ordering test fails, or the reverse, without any inconsistency in
the data. Which ordering the benefit follows is H3's question, not H1's.

**What "to our knowledge" rests on.** Several claims below are priority claims, and each carries
that hedge. All of them rest on one search, which we state once here:

- **The queries.** A fixed set of eight arXiv queries, run before the first grid run and weekly
  since. They cover the stability ratio; JEPA together with transferability, benefit prediction,
  "before training", or the time-series and tabular literatures; and every new JEPA submission.
- **What it found.** It found no prior test of Drive-vs-Decay outside its home regime, and no other
  predictor of pretrain-versus-scratch benefit computed before training. The closest instrument
  is computed before training but predicts which mask works best within JEPA
  [arXiv:2609.32481, `xie2026jepa`].
- **Its limits.** The search is not exhaustive. Two queries return only their newest hits, hits
  were triaged from their abstracts, and the sweep will be re-run at submission [[TBD: date and
  outcome of the submission sweep]].

### 6.2 The realised outcome

<!-- B1 -->
**The theory outside its home regime.**

Drive-vs-Decay was validated as an account of early collapse. On tabular data, its
initialisation-time count tracks the rank the representations reach [arXiv:2610.02344,
`costa2026drive`]. Our result carries that quantity outside its home regime on two fronts at
once:

- **New substrates.** On time-series, audio and tabular substrates, μ at initialisation ranked the
  realised early collapse (the chain's first link).
- **A new target.** That early collapse in turn ranked the benefit (the second link), and μ itself
  ranked the frozen-probe benefit within each domain and predicted its sign. The theory was never
  validated against this target.

Drive-vs-Decay's μ therefore transports outside its home regime: under pre-registration, it
predicts the within-domain rank and sign of JEPA transplant benefit. To our knowledge (§6.1),
this is the first test of the theory outside its home regime.

Two qualifications limit what the pass says about the theory's *mechanism*, as distinct from its
usefulness.

1. **At our initialisation the count is close to a count of dimensions** (§6.3). μ beat each of
   its two halves by the pre-registered margin. That rules out either half alone as the
   explanation, but not their product, which was not a pre-registered control.
2. **The decoupling is loose.** The theory proves its stability results under a spectral
   decoupling that holds only loosely on our time-series and audio inputs (§6.3).

The pass shows that μ, computed by the theory's formula, predicts the benefit. It does not show
that μ predicts it for the reason the theory gives.

**For practitioners.**

Within the domains and the scale tested, μ is a reading a practitioner can take before any
training. It is computed on a CPU from the training inputs and the predictor's initialisation.
It ranks candidate dataset–backbone pairs by their expected frozen-probe benefit, and a
per-domain threshold says which pairs are likely to gain. Its decision value is the choice of
backbone in small-scale transplants. To our knowledge (§6.1), it is the first predictor of JEPA
transplant benefit that is computed before training.

Three limits on that use follow from the design.

1. **The sign rule is relative.** The threshold is the median, over a domain's cells, of the
   fraction of mode pairs that μ calls unstable. The rule therefore needs a set of candidate pairs
   in the domain to rank. It says nothing about the
   theory's absolute boundary μ = 1, which every primary cell exceeds at our initialisation
   (Methods §4.2.6).
2. **It is not a way to save compute at scale.** At the scale tested, pretraining costs hours.
   Nothing here licenses extrapolation to scales where skipping a run would matter (§6.3).
3. **The held-out check.** [[TBD: if the optional held-out confirmation ran: "A pre-registered
   confirmation on two held-out datasets [[TBD: result]]." Otherwise: "We did not run the optional
   held-out confirmation, so the reading rests on the same 24 cells that tested it."]]

**The backbone dependence.**

H3 [[TBD: verdict]].

<!-- B1, if H3 passed -->
Main effects carried [[TBD: share (95% CI)]] of the benefit's non-seed variance, and μ's
predictor-side factor ordered the backbone families as their fitted effects did in
[[TBD: k]] of 3 domains. That factor is therefore a candidate mechanism consistent with
backbone-dependent benefit. The consistency is shown in our grid. It does not explain the
forecasting result that motivated the question.
<!-- B1, if H3 failed: through interactions, add the B5 block; through the ordering, U6 -->

<!-- B2 -->
**The theory outside its home regime.**

Both links held and μ predicted the benefit. But the slope of effective rank over each pretraining
run's first epoch predicted it as well. Read against the theory, this is a result about the
instrument, not about the mechanism. The one-epoch slope *is* the realised early dynamics that μ
is meant to forecast (the chain's first link), measured directly instead of computed in advance.

Early collapse diagnostics predict transplant benefit, and the a-priori theory adds nothing
measurable over one epoch of training. Whether the theory explains *why* the diagnostic works is
beyond what this design can show.

**For practitioners.**

We withdraw the claim of a gauge that works before any training, as we committed to before any
run [[TBD: pointer to the pre-written claim]]. The practical reading is cheaper than the full
controlled comparison, but it is not free: train each candidate for one epoch and read the slope
of its effective rank. Two cautions apply.

1. **The diagnostic has no verdict of its own.** It entered the study only as a competitor to μ,
   never as a hypothesis with thresholds.
2. **Read its sign.** H5 compares μ with the *magnitude* of each control's correlation, so the
   direction in which the diagnostic predicts has to be read from its sign:
   [[TBD: sign of its within-domain correlation with benefit]].

Rank-based monitors also have documented failure modes [arXiv:2610.09647, `wang2026rank`;
arXiv:2608.20516, `rabby2026graph`]. That is why our logs pair them with a retrieval audit.

**The backbone dependence.**

This outcome adds no claim of its own about the backbone dependence. If H3 passed [[TBD]], the
match between μ's predictor-side ordering and the fitted backbone effects stands as a secondary
result. But this outcome gives no reason to prefer the a-priori factor to a one-epoch reading
when choosing a backbone.

<!-- B3 -->
**The theory outside its home regime.**

The first link is the theory's own validated claim, carried to new substrates: the unstable-mode
count should rank how fast the representations' rank grows early in training. It failed in
[[TBD: domain(s)]]. The scoped statement is this. The initialisation-time μ, as estimated here,
does not transport to [[TBD: domain(s)]]: there it does not rank the realised early collapse.

Two readings fit, and the design cannot separate them. Either the theory does not transport to
these substrates, or the initialisation-time estimator is the wrong instrument there. The second
reading has specific support:

- **The source's own scope.** It validates the initialisation-time quantity's link to rank on
  tabular data only. For images it calls the quantity null and measures its mediator after the
  predictor has equilibrated [arXiv:2610.02344, `costa2026drive`].
- **Saturation.** Our count is close to saturation in 10 of 24 cells.
- **Loose decoupling.** The decoupling the theory assumes is loose on our time-series and audio
  inputs (§6.3).

<!-- B3, if audio failed -->
Our audio cells are an image-like token grid, the setting in which the source itself calls the
initialisation-time quantity null.
<!-- B3, if tabular failed -->
Helena and Jannis are among the datasets on which the source reports its count tracking effective
rank (Methods §3.2). A failure there sits on a substrate the source validated, which makes it the
most specific target for follow-up work. It is not a verdict between the two readings.

To our knowledge (§6.1), this is the first scoping result for the theory outside its home regime.
It maps where the theory's initialisation-time quantity, as estimated here, stops tracking early
collapse, and follow-ups of the theory can engage with that map.

**What the anchor does and does not show.** The CIFAR-100 anchor does not show that the failure
lies in the domain rather than in our implementation. It is the image setting of the source's
I-JEPA experiments, and it is reported as context.

The smoke pair that passed gate G2 is a sanity check on the implementation, not a reproduction of
the source's boundary, for two reasons:

- its collapse-side setting has a mean top singular value at least 15 times the source's
  equilibrium value;
- the predictor re-equilibrates during training.

The source's published boundary is, in any case, tabular. The evidence
that our code implements its specification comes from elsewhere: the oracle comparison against
the released code, and the clean-room re-implementations (Methods §4.2.1; Appendix D).

**For practitioners.**

In [[TBD: domain(s)]], the initialisation-time count should not be used to choose a backbone; the
controlled comparison is still needed. In the other domains, the first link holding is necessary
but not sufficient for that use. The released benefit grid, with every seed, gives a reference for
the size and sign of JEPA's benefit at this scale in all three domains.

**The backbone dependence.**

Where the first link failed, μ cannot be tested as the mechanism of the backbone effects, because
it does not track the early dynamics through which it would act. Whether early collapse itself
carries those effects is the second link's question. Its per-domain verdicts
[[TBD: link-2 verdicts]] are reported in §5.4, with no claim attached.

<!-- B4 -->
**The theory outside its home regime.**

The first link held in every domain. On time-series, audio and tabular substrates, μ at
initialisation ranked the realised early growth of rank ([[TBD: ρ (95% CI) per domain]]). On its
own target, then, the theory's quantity transports outside its home regime. That includes the
audio cells, whose image-like token grid is the closest of our settings to the images on which
the source calls the initialisation-time quantity null. We do not read this as contradicting the
source, whose image experiments differ from ours in data, models and scale. The count is close to
saturation (§6.3), so part of what transports may be dimension rather than stability.

What failed is the extension: the realised early collapse did not rank the frozen-probe benefit
([[TBD: link-2 verdicts]]). Early-phase stability is real and predictable from μ outside the
theory's home regime, but it is not the bottleneck for transplant benefit in our grid.

This agrees with a single-domain observation: JEPA objectives on health records trained stably,
without collapse, and still underperformed [arXiv:2610.29528, `gupta2026joint`]. Here the same
gap appears against a prediction filed before training, in three domains.

**For practitioners.**

Stable early training is not evidence that pretraining will pay off. Monitoring early collapse, or
computing μ, tells a practitioner whether the representations will grow. It does not tell them
whether a frozen probe will read more from those representations than from a matched scratch
model. In our grid, that decision still needs the controlled comparison.

**The backbone dependence.**

If μ were the mechanism behind backbone-dependent benefit, its route would run through early
collapse. In our grid that route is cut at the second link. Early stability, and μ with it, is
therefore ruled out as the mechanism behind the backbone effects we measured. The forecasting
study that raised the puzzle used a different instantiation and task
[arXiv:2609.31680, `feng2026joint`], so whether the same elimination holds there is open.

<!-- B5 -->
**The theory outside its home regime.**

The variance decomposition is the sharpest test the theory's own structure allows. μ factorises
into a data-side and a predictor-side term, so log μ is additive in dataset and recipe. A score
that keeps this structure carries backbone and dataset main effects, but not their interaction.

The filed counts show the limit concretely. They order the three backbone families identically
within every primary dataset (§6.1), so they cannot express a ranking that crosses between
datasets.

Interactions carried [[TBD: share (95% CI)]] of the benefit's non-seed variance, more than the
main effects combined. A factorised μ is therefore structurally unable to predict this grid. The
reason is the factorisation the theory itself states, not seed noise, which the decomposition
separates out. H1
[[TBD: verdict]] and H2 [[TBD: verdict]] are reported alongside.

**For practitioners.**

In an interaction-dominated grid, which backbone gains most depends on the dataset. A
recommendation made per backbone does not transfer between datasets, and no score that splits
into a dataset part and a backbone part can supply one. In this grid, the backbone question has to
be settled dataset by dataset.

**The backbone dependence.**

The backbone dependence in our grid needs an account that can express interactions. Factorised
accounts, μ among them, are ruled out as its mechanism here.

<!-- B6 -->
**The theory outside its home regime.**

The verdicts differ by domain (H1 [[TBD: verdict]]; H2 [[TBD: verdict]]), and the pre-registered
reading is a validity map. μ met its within-domain criteria in [[TBD: domains]]. It was
noise-limited in [[TBD: domain]], where [[TBD: n]] of [[TBD: m]] cells were sign-resolvable.

For the theory's extension, the map is a scoping result. It says in which of our domains the
extension survived its own pre-registered test, and where the test could not be run because the
benefits were too small, next to seed noise, to resolve.

- A domain where μ met its criteria is evidence about that domain only.
- A noise-limited domain is evidence neither for μ nor against it.

<!-- B6, if the noise-limited domain is tabular -->
That tabular data might be noise-limited was disclosed as an accepted residual risk before any
run: published tabular JEPA benefits are small and flat-negative [arXiv:2609.25541,
`jeon2026jepa`].
<!-- B6, if it is audio -->
That the audio spread might be too narrow at our token resolution was listed as a risk before any
run [[TBD: pointer to the risk register in Appendix A]].

**For practitioners.**

The map is the practical output. It says where a reading of μ has been tested and met its
criteria. It also says where, at this scale, JEPA's gain or loss over a matched baseline was small
next to seed variation, so that no predictor of it could be checked.

**The backbone dependence.**

The variance decomposition gives the backbone reading. Backbone main effects carried
[[TBD: share (95% CI)]] of non-seed variance, dataset main effects [[TBD]] and interactions
[[TBD]], with H3 [[TBD: verdict]]. We report it under its verdict and claim nothing beyond it.

<!-- B7 -->
**The theory outside its home regime.**

H2 is underpowered. [[TBD: n]] of 24 cells were sign-resolvable and [[TBD: m]] domains could be
scored [[TBD: the name and the reason of each excluded domain]]. Under its own falsification
clause, H2 then gives no verdict, and we make no sign-accuracy claim of any kind, for μ or against
it.

For the theory, this means that its phase reading was not tested; it did not fail. That reading
says the cells μ places in a domain's upper half benefit and those in its lower half do not.
(H2 never tested the absolute boundary μ = 1, which every primary cell exceeds at our
initialisation.)

H1 [[TBD: verdict]] and the mediator chain [[TBD: link verdicts]] carry what they earned. They are
read in the block for their own outcome.

**For practitioners.**

The power design was insufficient against the realised seed noise. It used test sets of at least
1,000 examples and five scratch seeds per cell. The realised standard errors of the benefit were
[[TBD: range]], against a planned 0.9–1.5 points.
<!-- B7: if the errors stayed inside the envelope, replace the paragraph above with U7 -->

One mechanism that inflates the pretrained arm's seed variance is known. The rule that selects its
checkpoint can turn a small difference in *when* the validation loss bottoms out into a large
difference in *what* the probe reads (§7, threat I2).

<!-- B7, if the cell-count trigger fired (fewer than 12 resolvable cells); drop it if only the domain-count trigger fired -->
This is information for practitioners in itself. At this scale, the sign of JEPA's benefit over a
matched baseline was often unresolvable even with three pretraining and five scratch seeds per
cell. Comparisons with fewer seeds should be read with that in mind.

**The backbone dependence.**

H3 does not depend on resolvability, because the variance decomposition uses every cell. Its
verdict is [[TBD: H3 verdict]].
<!-- B7: if H3 was falsified through interactions, add the B5 block -->

<!-- UNCOVERED: U1 — the known gap. H1+H2 pass, both links hold, μ beats the one-epoch diagnostic, but another control ties or beats μ, so H5 is falsified. B1 needs H5 to pass; B2 needs the one-epoch diagnostic to be the control that ties. If the one-epoch diagnostic ties as well, use the B2 block and add this block's "What the pre-registration says" paragraph. Needs the user's ruling. -->
**Verdicts.** Both confirmatory hypotheses passed and both links held, and μ beat the one-epoch
diagnostic. But μ was not shown to beat [[TBD: control]]
([[TBD: Δρ, one-sided 90% CI]]), so H5 is falsified.

**What the pre-registration says.** H5's own reading is direct: if a trivial statistic matches
μ's predictions, the theory adds nothing over it here. What that means depends on which control
tied.

- **Dataset size, spectral slope or intrinsic dimension.** A statistic of the data alone matched
  μ. This is the "it is just the spectrum" objection H5 was built to test.
- **The data-side or predictor-side half of μ.** μ was not shown to add anything over one of its
  own halves, so the pairing of data and predictor that the theory contributes was not shown to
  matter. Within each domain, μ's ranking is almost a function of the product of its two halves,
  and Methods §4.2.8 names this as the likely reason for such a failure.

For a practitioner, the simpler statistic was not shown to do worse than μ.

**What we do not claim.** We claim no gauge, because the full positive requires H5 to pass. We
also do not make the honest-demotion claim about collapse diagnostics, because the one-epoch
diagnostic did not tie μ.

<!-- UNCOVERED: U2 — H1+H2 pass and both links hold, but H5 is "not supported": μ beats every control with a lower bound above 0, yet by less than the 0.10 margin against at least one. Needs the user's ruling. -->
**Verdicts.** μ beat every control, but by less than the pre-registered margin of 0.10 against
[[TBD: control(s)]]. H5 is therefore *not supported*: neither its pass clause nor its
falsification clause is met.

**What we do not claim.** No gauge is claimed, because the full positive requires H5 to pass. The
honest demotion does not apply either, because no control tied μ. We report H1, H2 and the chain
under their verdicts and draw no branch-level conclusion.

<!-- UNCOVERED: U3 — link 1 "indeterminate" (0.4 ≤ ρ < 0.7 with its CI's lower bound above 0, or undefined) in at least one domain, and failing in none. Needs the user's ruling. -->
**Verdicts.** The first link neither held nor failed in [[TBD: domain(s)]]
([[TBD: ρ (95% CI)]]). It needed ρ ≥ 0.7 to hold, and ρ < 0.4 or an interval reaching 0 to fail.

**What the pre-registration says.** H4's verdicts localise a failure only when a link fails or
holds. In an indeterminate domain the chain localises nothing.

- The theory-scoping claim needs a failure.
- The mechanism-level claim, and the full positive, need the first link to hold in every domain.

**What we do not claim.** We report the per-domain verdicts with their intervals, and H1 and H2
under their own verdicts. We make none of those claims.

<!-- UNCOVERED: U4 — H1 and/or H2 pass, but a link fails: link 1 somewhere (the tree sends this to B3), or link 2 (the tree sends it to B4). Neither branch's claims address a confirmatory pass. Needs the user's ruling. -->
**Verdicts.** H1 [[TBD: verdict]]; H2 [[TBD: verdict]]. μ predicted the benefit, but not through
the pre-registered route: [[TBD: link 1 failed in … / link 2 failed in …]].

**What the pre-registration says.** H4 names this case. μ predicting the benefit better than the
realised trajectory it is meant to summarise contradicts the mediation account. It is reported as
exploratory.

**What we do not claim.** We claim neither the bridge nor a gauge. The theory-scoping or
mechanism-level localisation still applies to the failed link.

**Exploratory.** One route that the design did not anticipate was visible in advance. At our
initialisation the count is close to a dimension count (§6.3). We would label any such reading
exploratory.

<!-- UNCOVERED: U5 — both links hold in every domain, yet H1 and H2 both fail (falsified or not supported, H2 not underpowered). 04 §7.7 calls this "mixed", but B6's validity map presupposes at least one domain where μ meets its criteria. Needs the user's ruling. -->
**Verdicts.** Both links held, yet μ did not predict the benefit directly: H1 [[TBD: verdict]];
H2 [[TBD: verdict]].

**What the pre-registration says.** The chain's thresholds do not make it transitive. A first link
at ρ ≥ 0.7 and a second at ρ ≥ 0.4 need not compose into a usable direct prediction at 9, 6 and 9
cells per domain.

**What we do not claim.** No branch-level claim. The first link held everywhere; that is the
theory's own claim on its own target, and it is reported as H4's verdict. The extension to benefit
failed, but at no single link.

<!-- UNCOVERED: U6 — H3 falsified by its second clause (the backbone ordering mismatches in ≥ 2 domains while H1 passes), or H3 "not supported" or "not estimable". B5 covers only the interaction clause. Can sit beside any block. Needs the user's ruling. -->
**Verdicts.** H3 [[TBD: verdict]]. [[TBD: if it was falsified through the ordering: μ's
predictor-side factor ordered the backbones differently from their fitted effects in
[[TBD: domains]] while H1 passed.]]

**What the pre-registration says.** H3's second falsification clause reads: μ predicts, but not
through its claimed factorisation. As §6.1 notes, this outcome was possible by construction,
because the count and the predictor-side factor order the backbones differently before any data.
A verdict of *not supported* or *not estimable* is reported as such.

**What we do not claim.** We claim no backbone mechanism.

<!-- UNCOVERED: U7 — B7 with the realised standard errors inside the planned 0.9–1.5-point envelope. Outline B7 attributes underpower to seed noise; here the cause would be benefit size. Replaces the first paragraph of the B7 block's "For practitioners". Needs the user's ruling. -->
**The power sentence, replaced.** The realised standard errors stayed inside the planned envelope
([[TBD: range]] against 0.9–1.5 points). Too few cells were resolvable because their benefits
were small, not because the noise exceeded plan. At this scale, JEPA's gain or loss over the
matched baseline was smaller than the design could resolve in most cells.

<!-- UNCOVERED: U8 — link 1 fails in some domains and holds in others, and link 2 fails in a domain where link 1 held. The tree reaches B3; B4's claim needs link 1 to hold everywhere. Add to the B3 block. Needs the user's ruling. -->
**In the other domains.** In [[TBD: domain(s)]], where the first link held, the second failed.
H4's localising clause reads that, there, early collapse is not the bottleneck for transplant
benefit. We report it as H4's per-domain verdict. We do not make the mechanism-level claim, which needs
the first link to hold in every domain.

### 6.3 Limits that hold on every branch

**Scope.** Every claim above is bounded the same way; Section 7 gives the threats in full.

- **The endpoint.** Benefit means frozen-linear-probe benefit at one pre-registered layer, over
  this matched scratch arm. We make no fine-tuning claim. Even under one fixed frozen-probe
  protocol, rankings of pretraining objectives have reversed between evaluation datasets
  [arXiv:2609.16551, `heidari2026pretext`].
- **The objective.** The JEPA is the EMA-teacher, masked-latent I-JEPA class
  [arXiv:2301.08243, `assran2023self`], implemented in the EB-JEPA stack
  [arXiv:2602.03604, `terver2026lightweight`]. Teacher-free objectives such as SIGReg
  [arXiv:2511.08544, `balestriero2025lejepa`] are untested.
- **The scale.** Everything was validated where pretraining costs hours on one 4 GB GPU. Nothing
  is claimed for ImageNet-, video- or robotics-scale transplants, the regimes where a go/no-go
  reading would save real compute. Under any branch, the decision value we can claim is backbone
  selection at small scale, never compute savings.
- **The backbones.** Each backbone family is a pinned recipe, so encoder architecture and
  predictor parametrisation are entangled within it. Predictor width alone has reversed
  small-scale orderings [arXiv:2610.32562, `kakati2026shared`].
- **The sample.** The claims are about these eight datasets and 24 cells, on one GPU type, with no
  planning or world-model endpoint.

**μ at initialisation, not after equilibration (threat C1).** We evaluated μ at initialisation
because a pre-flight reading cannot wait for training. The source paper, for images, measures its
mediator after the predictor has equilibrated, and it calls the initialisation-time quantity null
there [arXiv:2610.02344, `costa2026drive`].

At our pinned initialisation:

- the count is saturated in 10 of the 24 primary cells;
- within each domain it orders the cells almost exactly as the number of valid mode pairs does
  (Methods §3.4).

It is therefore closer to a count of dimensions than to a measure of stability. That cuts both
ways:

- **Under a positive outcome**, part of μ's success may be dimension. H5's side ablations
  bound that only one factor at a time.
- **Under a null**, the design cannot separate "the initialisation-time estimator is the
  wrong instrument" from "the theory does not transport".

A readout that rescales the predictor to the source's equilibrium scale is reported beside every
cell [[TBD: §5 pointer]]. It was made an exploratory secondary after its values had been seen, so
it carries no claim under any branch.

**A shared basis the data only loosely supply (threat C6).** The theory proves its stability
results under exact spectral decoupling. The decoupling residuals filed at P0, before any
training, are small only on the two all-numeric tabular datasets and larger on every other
primary dataset (§7). We therefore tested μ as computed by the theory's formula, on data that
violate its assumption to a measured degree that differs by dataset. That cuts both ways too:

- **A positive result** can be credited to the formula as a predictor, but not to the mechanism the
  theory proves.
- **A null** cannot be pinned on the theory rather than on its assumption failing on these data.

Relating the residual to μ's per-domain performance would be exploratory.

### 6.4 What a null result does and does not show

Every prediction in this study was filed and timestamped before training. A failed prediction is
therefore a clean falsification of that prediction, and it cannot be explained away by a choice
made after seeing it.

**What a null shows.** A null shows that the initialisation-time μ, as filed, did not predict the
frozen-probe benefit in the way H1 and H2 required, in these 24 cells. Through the mediator chain,
it also shows at which link the expected route broke. That is enough to rule out using this
reading, as built, to choose backbones in the domains where it failed.

**What a null does not show.** It does not show six things.

1. **It does not refute Drive-vs-Decay in its home regime.** No part of this study re-tests the
   theory's early-collapse claims on its own configurations.
2. **It does not separate the theory from our estimator.** The estimator is initialisation-time,
   near-saturated and loosely decoupled (§6.3).
3. **It is weak evidence of absence at moderate effect sizes.** By the pre-registered power
   statements, at a per-run standard deviation of 1.5 points, H1 detects a true within-domain
   correlation of about 0.6 less than half the time, and one of 0.66–0.81 in 80–93 % of cases.
4. **An underpowered H2 is no evidence at all about sign prediction.** It is a statement about the
   design's resolution.
5. **It does not show that no pre-training-time predictor of benefit exists.** Other quantities,
   other estimators of μ (for instance one at the equilibrium scale), and the empirical
   domain-fit accounts proposed so far [arXiv:2603.22649; arXiv:2609.35473†] are untouched.
6. **It does not say whether JEPA pretraining helps.** The grid itself reports, cell by cell, where
   it helped, where it hurt, and where seed noise left the sign open.

**What stands on every branch.** We release the following, so that the null can be checked and
built on:

- the controlled 24-cell grid with every seed (to our knowledge, §6.1, the first cross-domain
  pretrain-versus-scratch grid with predictions filed before training);
- the filed predictions with the code that recomputes them;
- the full singular-value logs of every pretraining run.

### 6.5 Future work

The future work is ordered from what follows from any outcome to what follows from one.

1. **An initialisation-free μ, pre-registered on a fresh grid.** The equilibrium-scale readout
   filed here is the natural starting point, but it was promoted after its values were seen, so it
   can only seed a new pre-registration. The bar is high. Any estimator that needs training
   competes with the one-epoch diagnostic, which is exactly the comparison H5 made.
2. **Separating encoder from predictor.** A full encoder × predictor factorial would separate
   architecture from predictor parametrisation, which three pinned recipes cannot do (threat C4).
   The decoupling residual should become a pre-registered moderator rather than an exploratory
   covariate.
3. **Other objectives and endpoints.** These are teacher-free JEPAs [arXiv:2511.08544,
   `balestriero2025lejepa`], fine-tuning endpoints, and further evaluation sets per dataset.
4. **The forecasting setting.** Applying the same variance decomposition to a forecasting grid
   like the one that raised the backbone puzzle [arXiv:2609.31680, `feng2026joint`] would show
   whether that grid is dominated by main effects or by interactions. This is the question our
   classification tasks cannot settle.
5. **Scale.** Larger scales, where a go/no-go reading would save real compute, cannot be reached
   on this hardware. They need a different study, not an extrapolation of this one.
6. **The grid as a benchmark.** The released grid can score any other predictor of
   pretrain-versus-scratch benefit computed before training, including the domain-fit accounts
   above, at no new GPU cost.

Some future work follows from one branch only:

- <!-- B1 --> the pre-registered held-out confirmation, if it was not run;
- <!-- B3 --> a failing domain whose substrate the source validated, as the sharpest test between
  the two readings;
- <!-- B4 --> what, other than early stability, decides whether a frozen probe reads more from a
  pretrained encoder;
- <!-- B5 --> accounts that can express backbone × dataset interactions;
- <!-- B7 --> fewer cells with more seeds and larger test sets, so that sign becomes resolvable.

---

## Why it's written this way

*A note for the investigator, not paper text.*

1. **The discussion reads the verdicts against claims written before the data.** Outline §4 is
   the narrative pre-registration. Each block copies its branch's claims and goes no further, and
   most blocks narrow them:
   - "the leading candidate mechanism for 2609.31680" becomes "the mechanism behind the backbone
     effects we measured", because that paper is forecasting and ours is classification;
   - "μ transports" is split into "μ predicts" and "not shown to be for the theory's reasons",
     because threats C1 and C6 say exactly that.

   Narrowing a permitted claim is honest. Widening it would be the drift the outline exists to
   prevent.
2. **Three questions per branch, always in the same order.** They are the theory, practice, and
   the backbone puzzle. That makes the seven blocks comparable, and a reviewer can check that no
   branch quietly skips the question it answers badly. Where a branch's outline claims say nothing
   about a question (B2 and B6 on backbones), the text says so instead of inventing an answer.
3. **The "two backbone orderings" paragraph is the most useful thing to learn here.** Before any
   training, μ's count ranks the families by predictor width (Transformer < convolutional <
   MLP-Mixer). Its predictor-side factor ranks them differently (convolutional > MLP-Mixer >
   Transformer). So H1 and H3 can disagree for a reason fixed at P0, not because the data are
   strange. Stating it now means a split verdict cannot later be "explained" after the fact.
4. **Shared limits are stated once, and each says which way it cuts.** Threats C1 (initialisation
   and saturation) and C6 (loose decoupling) weaken a positive result *and* a null. The text gives
   both directions in the same paragraph. A limits section that only ever weakened the null would
   be advocacy.
5. **"What a null does not show" lists six specific things.** "Absence of evidence is not evidence
   of absence" is a slogan. "H1 detects a true ρ ≈ 0.6 less than half the time" is a number a
   reader can weigh. The power figures are the pre-registered planning statements, not anything
   measured on the grid.
6. **The uncovered blocks report and stop.** Each gives the verdicts, what the hypothesis's own
   text says they mean, and what is *not* claimed. None proposes a framing, because a framing
   written now for an unmapped combination would look pre-registered without having been. U1 is
   the known gap. U2–U8 come from the later verdict rules (*not supported*, *indeterminate*, H3's
   second clause), which have more outcomes than the decision tree has branches.
7. **Every "first" carries "to our knowledge", and the search behind it is stated once (§6.1).**
   That includes its limits: capped queries, abstract-only triage, and a re-run due at submission.
   The hedge is only honest if the reader can see what it rests on.
8. **No grid number appears.** The facts used (10 of 24 saturated, the backbone orderings, the
   decoupling residuals) were all filed at P0, before any training, and are already in Methods or
   §7. Nothing here comes from the interim reports.
