# Draft — §6 Discussion

**Status.** Drafted 2026-11-30, while phase P4 of the training grid is running. **The verdicts of
H1–H5 are not known, and nothing below reports one.** No benefit estimate, correlation or sign
from the grid appears here, including from the read-only interim reports (`results/interim/`),
which stay powerless. Every number the final grid will supply is a placeholder `[[TBD: …]]`.

Revised again the same day (task A4), still before any result: under B1 with the chain held, the
gauge now needs the pre-registered held-out confirmation to pass, and a failed or unrun
confirmation has its own paragraph (the investigator's rulings 1 and 3,
`pre-result-rulings-2026-11-30.md`). The C6 parity sentences say "matched or beat", since a
falsifying bound covers both.

Revised the same day (wave 3), before any result:

- §6.2 now follows the layered framings of `docs/paper/branch-map-v2.md`, which are derived from
  the verdict code. The eight uncovered blocks (U1–U8) are resolved into those framings.
- Review r2's items F1, F2, O2, W1, W2 and W4 are applied, together with the coordinator's
  dimension fact.
- The reviser read no interim report and no result value.

**How to assemble it at M7.**

- §6.1, §6.3, §6.4 and §6.5 hold under every outcome. A sentence inside them that needs a
  particular framing is marked with it.
- §6.2 opens with a shared paragraph. After it, keep, in this order:
  1. exactly one headline block (B1, B2 or B6), with every conditional under it that holds;
  2. the B7 block and its conditionals, if H2 was declared underpowered;
  3. one chain block for each kind of per-domain clause that holds in some domain (B3, B4 or B0),
     naming its domains, with its conditionals. There is none if the chain held in every domain;
  4. exactly one H3 block (B9, B5 or B8).
- Every block opens with `<!-- B# -->` and closes with `<!-- /B# -->`. A variant is a
  conditional, `<!-- B#, if … -->`. Delete the blocks that did not happen and every marker.
- Every block is written to stand beside every block of the other layers, so no splice
  sentences are needed.

**Labels.**

- Framing labels (B0–B9, defined in `branch-map-v2.md`) appear only in markers.
- Backbone families are named in the paper text (the Transformer, the convolutional network, the
  MLP-Mixer), because the specs call them B1–B3.
- The text writes "control C1" … "control C6" for H5's controls, "threat C1" … "threat C7" and
  "threat I2" for §7's threats (`threats-to-validity.md`), and "exploratory analysis E1" … "E4"
  for the pre-declared exploratory analyses (`exploratory-plan.md`). It never writes a bare Cn or
  En, because §7 uses both letters for its own items.

**Statistics, named apart (r2 W2).**

- |U| is the unstable-mode count, used by H1, H4 and H5.
- f is the unstable fraction, used by H2.
- T_b is μ's predictor-side scalar, used by H3's ordering clause.

"μ" alone names the theory's quantity, never a tested statistic.

**Facts used, none of them outcomes.** These were filed or computed before any training result,
and they are in Methods, §7 or `exploratory-plan.md`:

- the saturation count, 10 of 24 primary cells (Methods §3.4);
- the dimension fact: within every domain, |U| and the mode dimension n_data · n_pred order no
  pair of cells oppositely (`exploratory-plan.md`, computed on 2026-11-30 from the filed
  predictions);
- the within-domain Spearman correlation of |U| and f: 0.22 (time series), −0.43 (audio) and 0.77
  (tabular) (threat C7);
- the log-additivity of the filed counts, with an interaction share below 0.2 % (Methods §4.2.4;
  r2 W4);
- the two backbone orderings μ carries (Methods §4.2.6);
- the decoupling residuals (threat C6);
- exploratory analysis E3's data-side re-draw (threat C1);
- the pre-registered power statements (`04-evaluation.md` §7.7).

No numeral in this draft comes from a grid run.

**Citation provenance.** House style `[arXiv:ID, bibkey]`. Every ID is already cited, verified, in
`introduction.md` or `related-work.md`, and none is new. All were re-fetched from the arXiv Atom
API in one `id_list` request on 2026-11-30 at 09:57Z. Each fetched title matches, and 2610.02344
is still v1. 2609.35473 (†) is used only as the introduction uses it.

### Reading aid (not a paper figure): how §6.2 is assembled

```mermaid
flowchart TB
    accTitle: The four layers from which section 6.2 is assembled
    accDescr: A shared paragraph states both confirmatory verdicts. Layer A keeps exactly one headline block. B1 is kept when H1, H2 and H5 all pass. B2 is kept when H1 and H2 pass but H5 does not. B6 is kept when H1 and H2 do not both pass. Layer B keeps B7 only when H2 is underpowered, which can happen only beside B6. Layer C keeps one block per kind of per-domain chain clause: B3 where the first link failed, B4 where the first link held and the second failed, and B0 where the chain stayed open. It keeps nothing where the chain held. Layer D keeps exactly one H3 block: B9 for a pass, B5 for an interaction-dominated grid, and B8 otherwise.

    CS["Shared paragraph<br/>H1 verdict (|U|) · H2 verdict (f)"]
    subgraph A["Layer A · headline (exactly one)"]
        B1["B1 · positive<br/>H1, H2, H5 pass"]
        B2["B2 · added value not established<br/>H1, H2 pass; H5 does not"]
        B6["B6 · mixed<br/>not both pass"]
    end
    subgraph B["Layer B · sign testability"]
        B7["B7 · H2 underpowered<br/>(only beside B6)"]
    end
    subgraph C["Layer C · chain (one block per clause kind)"]
        B3["B3 · first link failed"]
        B4["B4 · first held, second failed"]
        B0["B0 · chain open"]
    end
    subgraph D["Layer D · backbone question (exactly one)"]
        B9["B9 · H3 passed"]
        B5["B5 · interactions dominate"]
        B8["B8 · H3 otherwise"]
    end
    CS --> A --> B --> C --> D

    classDef pos fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef mid fill:#dbeafe,stroke:#2563eb,color:#1e3a5f
    classDef null fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    class B1,B9 pos
    class B2,B6,B7,B0,B8,CS mid
    class B3,B4,B5 null
```

The headline layer is the verdict code's own trio of tree rows 3, 4 and 5, which are mutually
exclusive and exhaustive. The coverage proof in `branch-map-v2.md` §6 checks that every
combination of verdicts lands on exactly one block per layer.

---

## 6. Discussion

### 6.1 Reading the verdicts against claims fixed in advance

This study asked a theory of early JEPA training dynamics to do two things at once that it was
never validated for. It had to work on substrates it had not seen, and it had to predict a
quantity it had never been tested against: the frozen-probe benefit of JEPA pretraining over
matched training from scratch. We also asked this of the theory's quantity *at initialisation*,
because a pre-flight reading cannot wait for training.

Before any training run, we wrote down which claims each outcome would license
[[TBD: pointer to the per-outcome claim table in Appendix A]]. Later edits changed that table's
wording, never its verdict rules:

- Two edits, made after the interim peeks, removed unsupported priority wording and corrected one
  citation's reading.
- A third edit was made on 30 November 2026, during the last training phase and before any final
  result; its author read no interim report.
  - It re-derived the outcome readings from the frozen verdict code, so that every combination of
    verdicts has exactly one pre-written reading. Where the first table had left a combination
    without a reading, the new reading narrows the hypothesis's own pre-registered wording.
  - It added the dimension limit stated below.

[[TBD: confirm at M7 that no further edit to the claim table was made.]] This section reads the
realised verdicts against those claims and nothing else. Any interpretation the table did not
anticipate appears only in a paragraph labelled exploratory.

For each outcome we ask three questions:

- What does it say about Drive-vs-Decay [arXiv:2610.02344, `costa2026drive`] outside the regime
  in which it was validated?
- What does it change for a practitioner who has to choose a backbone?
- What does it say about the backbone dependence of JEPA's benefit, which a nine-backbone study of
  time-series forecasting reported and left open [arXiv:2609.31680, `feng2026joint`]?

The first two are answered by the confirmatory and chain verdicts, the third by H3.

One boundary applies to the third question throughout. That study concerns forecasting with a
different JEPA instantiation, and our time-series tasks are classification. We therefore speak
about the backbone effects in our own grid. Whether they share a mechanism with the forecasting
result is a question this design cannot answer.

**Three summaries of μ, and two backbone orderings, fixed before any data.** The hypotheses test
different summaries of μ, and these order the cells and the backbone families differently.

- **The unstable-mode count |U|**, which H1 tests (and H4 and H5 use), orders the families the
  same way within every primary dataset, as their numbers of valid predictor modes do. The
  Transformer is lowest, the convolutional network next, the MLP-Mixer highest (Methods §4.2.6).
- **The unstable fraction f**, which H2 tests, divides |U| by the number of mode pairs. Within
  domains it orders the cells quite differently from |U|: on the filed rows their Spearman
  correlation is 0.22 in time series, −0.43 in audio and 0.77 in tabular (threat C7).
- **μ's predictor-side scalar T_b**, which H3 compares with the fitted backbone effects, orders the
  families differently again: the convolutional network highest, then the MLP-Mixer, then the
  Transformer.

H1 and H2 can therefore split, and H1 can pass while H3's ordering test fails, or the reverse,
without any inconsistency in the data. A split is partly a statement about the summary, not only
about the theory.

**The count and the mode dimension, also fixed before any data.** A second fact limits what any
verdict on H1 can mean. Within every domain, |U| and the number of mode pairs, n_data · n_pred,
order no pair of cells oppositely; |U| only breaks that dimension's ties. We established this from
the filed predictions on 30 November 2026, before any result existed (`exploratory-plan.md`). It
has three consequences, whatever the verdicts are.

1. **A pass of H1 is a statement about a dimension ordering.** It says that μ's count, which at our
   initialisation orders cells as their mode dimension does, ranks benefit. It cannot say that the
   count carries ranking information beyond that dimension.
   - The pre-declared exploratory analysis E1 compares |U| with the mode dimension under H5's
     rules.
   - On the complete grid, and without exact ties in benefit, its largest possible estimate is
     0.096, below H5's margin of 0.10.
   - So this grid cannot answer that question, whatever the benefits are.
2. **H5 does not change this.** A product of the two dimension counts could beat each one alone, so
   an H5 pass against controls C4 and C5 does not separate stability from dimension.
3. **H2's statistic is different.** f divides the count by the mode dimension, so it is not a
   dimension ordering by construction. That its ordering carries stability content is not shown
   either.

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

Of the two confirmatory hypotheses, H1, that |U| ranks benefit within domains,
[[TBD: passed / was not supported / was falsified]], and H2, that f predicts its sign,
[[TBD: passed / was not supported / was falsified / was declared underpowered]]. We read these
first, then the mediator chain domain by domain, then the backbone question.

<!-- B1 -->
**The theory outside its home regime.**

Drive-vs-Decay was validated as an account of early collapse. On tabular data, its
initialisation-time count tracks the rank the representations reach [arXiv:2610.02344,
`costa2026drive`]. Our result carries that count to a new target in three new domains.

- Under pre-registration, |U|, computed at initialisation, ranked the frozen-probe benefit of JEPA
  pretraining within domains [[TBD: pooled ρ̂ (95% CI); k of 3 domains]] (H1).
- The unstable fraction f predicted the benefit's sign [[TBD: balanced accuracy per scored
  domain]] (H2).
- |U| beat each of the six pre-registered controls, the one-epoch diagnostic among them, by the
  pre-registered margin (H5).

The theory was never validated against this target. To our knowledge (§6.1), this is the first
test of it outside its home regime.

Two qualifications limit what the pass says about the theory's *mechanism*, as distinct from its
usefulness.

1. **The count orders cells as their mode dimension does** (§6.1). The rank result is a result
   about μ's count as it stands at our initialisation, whose within-domain ordering is that of
   n_data · n_pred with the ties broken. This grid cannot show the count carrying stability
   content beyond that dimension. An H5 pass against controls C4 and C5 does not separate the
   two, and exploratory analysis E1 cannot reach the margin here
   [[TBD: E1's estimate, labelled exploratory]]. The sign result is the one that is not a
   dimension ordering by construction, because f divides that dimension out.
2. **The decoupling is loose.** The theory proves its stability results under a spectral
   decoupling that holds only loosely on our time-series and audio inputs (threat C6; §6.3).

The pass shows that the theory's count, computed by its formula, predicts the benefit here. It
does not show that the count predicts it for the reason the theory gives.

**For practitioners.**

Within the domains and the scale tested, |U| ranks candidate dataset–backbone pairs by their
expected frozen-probe benefit, and f, against a per-domain threshold, says which pairs are likely
to gain. Both are computed on a CPU from the training inputs and the predictor's initialisation.
Two limits apply under every variant.

1. **The sign rule is relative.** The threshold is the median of f over a domain's cells. The
   rule therefore needs a set of candidate pairs in the domain to rank. It says nothing about the
   theory's absolute boundary μ = 1, which every primary cell exceeds at our initialisation
   (Methods §4.2.6).
2. **It is not a way to save compute at scale.** At the scale tested, pretraining costs hours.
   Nothing here licenses extrapolation to scales where skipping a run would matter (§6.3).

Whether the reading can serve as a screen depends on the mediator chain and, where the chain
holds, on a held-out confirmation committed before any result.
<!-- /B1 -->

<!-- B1, if both links held in every domain -->
Both links of the mediator chain held in every domain [[TBD: L1 and L2 per domain]]: |U| ranked
the realised early collapse, and early collapse ranked the benefit. Within the domains and scale
tested, the prediction travels the route the theory names, although the count that starts it
orders cells as their mode dimension does.

Before any result, we committed to claim a gauge under this outcome only after a pre-registered
confirmation on two held-out datasets, named from the pre-listed alternates with predictions filed
before their first GPU run. *Why a held-out test:* the 24 cells both suggested the reading and
tested it, and a gauge is a claim about cells nobody has run yet.
<!-- /B1 -->

<!-- B1, if both links held in every domain and the held-out confirmation passed -->
That confirmation passed [[TBD: the two datasets; the amendment's criterion and the result]]. For
a practitioner, this yields a scoped corollary, which we call a pre-flight gauge: a CPU-only
reading for choosing a backbone in small-scale transplants. Here the gauge reads a dimension
count. That it reads stability beyond dimension is not shown, and the mode dimension alone orders
the cells of each domain the same way wherever it does not tie. To our knowledge (§6.1), it is the
first predictor of JEPA transplant benefit that is computed before training and confirmed under
pre-registration, on the grid and on two held-out datasets.
<!-- /B1 -->

<!-- B1, if the held-out confirmation failed or did not run (both links held in every domain) -->
That confirmation [[TBD: failed: the amendment's criterion and the result / did not run: the
reason]], so we claim no gauge. The grid result stands on the 24 cells that tested it. Two
held-out datasets test whether the reading carries beyond the grid, not whether it held on the
grid, so this is not a failure of H1, H2 or H5.
<!-- /B1 -->

<!-- B1, if the chain did not hold in every domain -->
The mediator chain did not hold in every domain; the chain paragraphs below say where and how. In
our grid, |U| is therefore an empirical predictor of benefit whose route is not established. We
claim neither that the theory's mechanism explains the prediction nor a gauge.
<!-- /B1 -->

<!-- B2 -->
**The theory outside its home regime.**

Both confirmatory hypotheses passed. |U|, which at our initialisation orders cells as their mode
dimension does (§6.1), ranked benefit within domains [[TBD: pooled ρ̂ (95% CI); k of 3 domains]],
and f predicted its sign [[TBD: balanced accuracy per scored domain]]. But |U| did not beat
[[TBD: the deciding control(s), each with Δρ̂ and its one-sided 90% bound]] by the
pre-registered margin (H5 [[TBD: falsified / not supported]]). Its value beyond
[[TBD: it / them]] is therefore not established. The pre-registered positive reading, which
needs H5 to pass, is not reached, and we claim no gauge.

**For practitioners.**

For ranking benefit in our grid, [[TBD: the deciding control(s)]] [[TBD: was / were]] not shown
to do worse than |U|. What that means depends on which control decided H5, below.
<!-- /B2 -->

<!-- B2, if H5 was falsified -->
For each control that falsified H5, the one-sided 90 % lower bound of |U|'s advantage was at most
0: |U| was not shown to beat it. That is a failure to show an advantage, not evidence that the
control predicts better.
<!-- /B2 -->

<!-- B2, if H5 was not supported -->
For each deciding control, |U| was ahead, with a one-sided 90 % lower bound above 0, but by less
than the pre-registered margin of 0.10. The control was not shown to do as well as |U|; the
margin H5 asks for was not cleared.
<!-- /B2 -->

<!-- B2, if control C1, C2 or C3 is among the deciding controls -->
A statistic of the data alone ([[TBD: dataset size / spectral-decay slope / intrinsic-dimension
slope]]) was not shown to do worse than |U|. This is the "it is just the spectrum" objection that
H5 was built to test, and on this grid it stands.
<!-- /B2 -->

<!-- B2, if control C4 or C5 is among the deciding controls -->
|U| was not shown to add anything over one of μ's own halves, so the pairing of data and
predictor that the theory contributes was not shown to matter here. This is the outcome Methods
§4.2.8 anticipates: within each domain, |U| is almost a function of its data-side and
predictor-side factors.
<!-- /B2 -->

<!-- B2, if control C6 is among the controls that falsified H5 -->
The one-epoch diagnostic, the slope of effective rank over each pretraining run's first epoch,
matched or beat |U|. Read against the theory, this is a result about the instrument, not about the
mechanism. The slope *is* the realised early dynamics that μ is meant to forecast, measured
directly instead of computed in advance. As we committed to before any run
[[TBD: pointer to the pre-written claim]], we withdraw the claim of a gauge that works before any
training. Early-collapse diagnostics predict transplant benefit here, and the a-priori theory was
not shown to add to one epoch of training. Whether the theory explains *why* the diagnostic works
is beyond what this design can show.

The practical reading is cheaper than the full controlled comparison, but it is not free: train
each candidate for one epoch and read the slope of its effective rank. Three cautions apply.

1. **The diagnostic has no verdict of its own.** It entered the study only as a competitor to the
   count, never as a hypothesis with thresholds.
2. **Read its sign.** H5 compares |U| with the *magnitude* of each control's correlation, so the
   direction in which the diagnostic predicts has to be read from its sign:
   [[TBD: sign of its within-domain correlation with benefit]].
3. **It can be coupled to checkpoint selection.** The slope is read early in the same runs whose
   primary checkpoint a pretext signal selects (threat I2).

Rank-based monitors also have documented failure modes [arXiv:2610.09647, `wang2026rank`;
arXiv:2608.20516, `rabby2026graph`]. That is why our logs pair them with a retrieval audit.
<!-- /B2 -->

<!-- B6 -->
**The theory outside its home regime.**

The pre-registered positive reading needs both confirmatory hypotheses to pass, and it was not
reached: the results are mixed. What the theory's extension earned is read from which hypothesis
passed, if either, and from the chain paragraphs below.

**For practitioners.**

No gauge is claimed. The released grid gives, cell by cell, the size and sign of JEPA's benefit at
this scale, which a practitioner can consult directly.
<!-- /B6 -->

<!-- B6, if H1 passed and H2 did not -->
|U|, which at our initialisation orders cells as their mode dimension does (§6.1), ranked benefit
within domains [[TBD: pooled ρ̂ (95% CI); k of 3 domains]], but f did not predict its sign (H2
[[TBD: verdict]]). The two summaries order cells differently within domains (§6.1), so this split
is a statement about the summary as well as about the theory (threat C7).
[[TBD: H5's verdict. If it is not a pass, name the deciding controls, and say that the one-epoch
diagnostic matched or beat |U| only if control C6 falsified H5.]]
<!-- /B6 -->

<!-- B6, if H2 passed and H1 did not -->
f predicted the sign of benefit [[TBD: balanced accuracy per scored domain]], but |U| did not
rank it within domains (H1 [[TBD: verdict]]). The two summaries order cells differently within
domains (§6.1), so this split is a statement about the summary as well as about the theory
(threat C7). f divides the count by the mode dimension, so the reading that passed is the one
that is not a dimension ordering by construction. That it carries stability content is not shown.
H5 compares the count, not f, with the controls, so its verdict ([[TBD: verdict]]) concerns the
statistic that did not pass H1.
<!-- /B6 -->

<!-- B6, if neither H1 nor H2 passed -->
Neither confirmatory hypothesis passed, and we claim neither μ's rank nor its sign prediction on
this grid. By the pre-registered power statements, this is weak evidence of absence at moderate
effect sizes (§6.4).
<!-- /B6 -->

<!-- B6, if neither passed and both links held in every domain -->
Both links of the mediator chain held in every domain, yet |U| did not rank the benefit directly.
Each link holds at ρ ≥ 0.7, and two correlations of 0.7 do not force the direct one above 0. So,
with six to nine cells per domain, a signal that weakens along the chain contradicts neither link.
The first link holding everywhere is the theory's own claim on its own target, reported as H4's
verdict. The extension to benefit failed, but at no single link.
<!-- /B6 -->

<!-- B7 -->
**Sign testability.**

H2 was declared underpowered. [[TBD: n]] of 24 cells were sign-resolvable and [[TBD: m]] domains
could be scored, against pre-registered minimums of 12 and 2 [[TBD: the name and the reason of
each excluded domain]]. Under its own falsification clause, H2 then gives no verdict, and we make
no sign-accuracy claim of any kind, for f or against it.

For the theory, this means that its phase reading was not tested; it did not fail. That reading
says the cells placed in a domain's upper half by f benefit and those in its lower half do not.
(H2 never tested the absolute boundary μ = 1, which every primary cell exceeds at our
initialisation.) The pre-registration forecast this outcome as likely unless benefits were about
3 points or more in most cells of at least two domains.

One mechanism that inflates the pretrained arm's seed variance is known. The rule that selects its
checkpoint can turn a small difference in *when* the validation loss bottoms out into a large
difference in *what* the probe reads (threat I2).
<!-- /B7 -->

<!-- B7, if fewer than 12 cells resolved and the realised standard errors exceeded the planned envelope -->
The realised per-cell standard errors of the benefit (median [[TBD: x]] points, range
[[TBD: range]]) exceeded the planned 0.9–1.5-point envelope, so the design was underpowered
against the seed noise it met. That is information for practitioners in itself. At this scale,
the sign of JEPA's benefit over a matched baseline was often unresolvable even with three
pretraining and five scratch seeds per cell. Comparisons with fewer seeds should be read with that
in mind.
<!-- /B7 -->

<!-- B7, if fewer than 12 cells resolved and the realised standard errors stayed within the planned envelope -->
The realised standard errors (median [[TBD: x]] points) stayed within the planned 0.9–1.5-point
envelope. Too few cells were resolvable because their benefits were small, not because the noise
exceeded plan. At this scale, JEPA's gain or loss over the matched baseline was smaller than the
design could resolve in most cells.
<!-- /B7 -->

<!-- B7, if tabular could not be scored -->
That tabular data might be noise-limited was disclosed as an accepted residual risk before any
run (threat S3): published tabular JEPA benefits are small and flat-negative [arXiv:2609.25541,
`jeon2026jepa`].
<!-- /B7 -->

<!-- B7, if audio could not be scored -->
That the audio spread might be too narrow at our token resolution was listed as a risk before any
run [[TBD: pointer to the risk register in Appendix A]].
<!-- /B7 -->

<!-- B3 -->
**Where the first link failed.**

The first link is the theory's own validated claim, carried to new substrates: the unstable-mode
count should rank how fast the representations' rank grows early in training. It failed in
[[TBD: domain(s)]]: there the initialisation-time count, as estimated here, does not rank the
realised early collapse.

Two readings fit, and the design cannot separate them. Either the theory does not transport to
these substrates, or the initialisation-time estimator is the wrong instrument there. The second
reading has specific support:

- **The source's own scope.** It validates the initialisation-time quantity's link to rank on
  tabular data only. For images it calls the quantity null and measures its mediator after the
  predictor has equilibrated [arXiv:2610.02344, `costa2026drive`].
- **Saturation and dimension.** Our count is saturated in 10 of 24 cells, and within each domain
  it orders cells as their mode dimension does (§6.1).
- **Loose decoupling.** The decoupling the theory assumes is loose on our time-series and audio
  inputs (threat C6).

**What the implementation evidence is.** The evidence that our code implements the theory's
specification comes from the oracle comparison against the released code and from the
clean-room re-implementations (Methods §4.2.1; Appendix D). The smoke pair that passed gate G2 is
a sanity check on the implementation, not a reproduction of the source's boundary, for two
reasons:

- its collapse-side setting has a mean top singular value at least 15 times the source's
  equilibrium value;
- the predictor re-equilibrates during training.

The source's published boundary is, in any case, tabular.

**For practitioners.** In [[TBD: domain(s)]], the initialisation-time count should not be used
to choose a backbone; the controlled comparison is still needed. The released benefit grid, with
every seed, gives a reference for the size and sign of JEPA's benefit at this scale there.

**The route to the backbone effects.** Where the first link failed, the count cannot be tested as
the mechanism of the backbone effects, because it does not track the early dynamics through which
it would act.
<!-- /B3 -->

<!-- B3, if audio is among the failing domains -->
Our audio cells are an image-like token grid, the setting in which the source itself calls the
initialisation-time quantity null.
<!-- /B3 -->

<!-- B3, if tabular is among the failing domains -->
Helena and Jannis are among the datasets on which the source reports its count tracking effective
rank (Methods §3.2). A failure there sits on a substrate the source validated, which makes it the
most specific target for follow-up work. It is not a verdict between the two readings.
<!-- /B3 -->

<!-- B3, if anchor OK -->
Both CIFAR-100 anchor cells showed the early rank growth of the theory's home regime. That makes
an implementation fault less likely, but it does not rule one out. With the anchor qualifier met,
the pre-registered tree reads the failure as a theory-scoping null. To our knowledge (§6.1), it
is the first scoping result for the theory outside its home regime. It maps where the theory's
initialisation-time quantity, as estimated here, stops tracking early collapse, and follow-ups of
the theory can engage with that map.
<!-- /B3 -->

<!-- B3, if anchor OK is false or could not be evaluated -->
The CIFAR-100 anchor cells [[TBD: did not show / could not show]] the early rank growth of the
theory's home regime. The pre-registered tree therefore does not read the failure as a
theory-scoping null, and we report it as H4's verdict only. The anchors also do not make an
implementation fault less likely: the evidence for the implementation rests on the oracle
comparison and the re-implementations alone.
<!-- /B3 -->

<!-- B3, if H1 or H2 passed -->
In [[TBD: domain(s)]], a confirmatory prediction held while the count failed to rank the early
collapse through which the theory says it acts. The prediction did not travel the pre-registered
route there. We claim neither the bridge nor, in those domains, a mechanism. Any account of how the
count predicts there would be exploratory.
<!-- /B3 -->

<!-- B4 -->
**Where the first link held and the second failed.**

In [[TBD: domain(s)]], |U| at initialisation, which orders cells as their mode dimension does,
ranked the realised early growth of rank ([[TBD: ρ (95% CI) per domain]]). On its own target, then,
the theory's count transports to these substrates, though part of what transports may be
dimension rather than stability (§6.1).

What failed there is the extension: the realised early collapse did not rank the frozen-probe
benefit ([[TBD: link-2 verdicts]]). We find no support for early-phase stability as what decides
transplant benefit in those domains. With six to nine cells per domain, this is a failure to find
support, not evidence of absence.

This agrees with a single-domain observation: JEPA objectives on health records trained stably,
without collapse, and still underperformed [arXiv:2610.29528, `gupta2026joint`]. Here the same
gap appears against a prediction filed before training.

**For practitioners.** Stable early training is not evidence that pretraining will pay off.
Monitoring early collapse, or computing the count, tells a practitioner whether the
representations will grow. In those domains, it did not tell them whether a frozen probe will read
more from those representations than from a matched scratch model. That decision still needs the
controlled comparison.

**The route to the backbone effects.** If early stability were the mechanism behind
backbone-dependent benefit, its route would run through early collapse. In those domains that
route is cut at the second link, so we find no support for early stability, or for the count that
predicts it, as the mechanism of the backbone effects we measured there. The forecasting study
that raised the puzzle used a different instantiation and task
[arXiv:2609.31680, `feng2026joint`], so whether the same holds there is open.
<!-- /B4 -->

<!-- B4, if audio is among those domains -->
That includes the audio cells, whose image-like token grid is the closest of our settings to the
images on which the source calls the initialisation-time quantity null. We do not read this as
contradicting the source, whose image experiments differ from ours in data, models and scale.
<!-- /B4 -->

<!-- B4, if the first link held in all three domains -->
|U|, which here orders cells as their mode dimension does, ranked the realised early collapse in
all three domains. Read with the pre-registration's mechanism-level clause, early collapse was not
the bottleneck for transplant benefit in [[TBD: the domains where the second link failed]] of our
grid.
<!-- /B4 -->

<!-- B4, if H1 or H2 passed -->
A confirmatory prediction held although, in [[TBD: domain(s)]], early collapse did not rank the
benefit. The prediction did not travel the pre-registered route there. We claim neither the bridge
nor, in those domains, a mechanism. Any account of how the count predicts there would be
exploratory.
<!-- /B4 -->

<!-- B0 -->
**Where the chain stayed open.**

In [[TBD: domain(s)]] the chain neither held nor failed [[TBD: the first link was indeterminate or
undefined / the second link was indeterminate or undefined / the mediation check failed or was
undefined]]. Each link fails if its ρ is below 0.4 or the lower bound of its interval is at most
0, and holds if its ρ is at least 0.7 and it has not failed. In between it is indeterminate, and
an undefined correlation meets neither clause. H4 localises a failure only when a link fails or
holds, so the chain localises nothing there. Neither the scoping reading
nor the mechanism-level reading applies, and we report the per-domain verdicts with their
intervals and no claim attached.
<!-- /B0 -->

<!-- B0, if H4's exploratory flag is set (mediation failed in every informative domain, with at least two) -->
The count's own correlation with benefit exceeded that of the realised trajectory in every
informative domain. In the pre-registration's words, this would contradict the mediation account
itself. We report it as exploratory, beside the dimension reading of §6.1.
<!-- /B0 -->

<!-- B9 -->
**The backbone dependence.**

H3 passed. Main effects carried [[TBD: share (95% CI)]] of the benefit's non-seed variance, and
μ's predictor-side scalar T_b ordered the backbone families as their fitted effects did in
[[TBD: k]] of 3 domains. The match is T_b's ordering, not that of |U|, which orders the families
differently (§6.1). It is consistent with a backbone-aware mechanism for the backbone effects in
our grid. It does not explain the forecasting result that motivated the question
[arXiv:2609.31680, `feng2026joint`], which concerns another instantiation and task.
<!-- /B9 -->

<!-- B5 -->
**The backbone dependence.**

Interactions carried [[TBD: share (95% CI)]] of the benefit's non-seed variance, more than the
main effects combined (H3 falsified through its interaction clause). The decomposition separates
seed noise out, so this is a property of the benefit grid, not of noise.

Our filed counts are, to within 0.2 % of their variance, additive in log across dataset and
backbone (Methods §4.2.4), so they cannot follow a benefit grid dominated by interactions. The
count in general can, so this is a property of our initialisation, not of the theory. Concretely,
the filed counts order the three families identically within every primary dataset (§6.1), so
they cannot express a ranking that crosses between datasets.

**For practitioners.** In an interaction-dominated grid, which backbone gains most depends on the
dataset. A recommendation made per backbone does not transfer between datasets, and no score that
splits into a dataset part and a backbone part can supply one. In this grid, the backbone question
has to be settled dataset by dataset.

The backbone dependence in our grid needs an account that can express interactions. Our filed
counts, as built at this initialisation, are not one.
<!-- /B5 -->

<!-- B8 -->
**The backbone dependence.**

H3 [[TBD: was not supported / was not estimable / was falsified by its ordering clause]]. The
variance decomposition (backbone main effects [[TBD: share]], dataset main effects
[[TBD: share]], interactions [[TBD: share]]) is reported in §5 under that verdict, and we make no
claim about the mechanism of the backbone effects in our grid.
<!-- /B8 -->

<!-- B8, if H3 was falsified by its ordering clause -->
T_b ordered the families differently from their fitted effects in [[TBD: domains]] while H1
passed. In the pre-registration's words, μ then predicts, but not through its claimed
factorisation. This outcome was possible by construction, because |U| and T_b order the families
differently before any data (§6.1).
<!-- /B8 -->

### 6.3 Limits that hold under every outcome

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
  reading would save real compute. Under any outcome, the decision value we can claim is backbone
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
- within each domain it orders no pair of cells oppositely to the mode dimension n_data · n_pred
  (§6.1; Methods §3.4).

It is therefore closer to a count of dimensions than to a measure of stability. That cuts both
ways:

- **Under a positive outcome**, the count's success is the success of an ordering the mode
  dimension already gives wherever it does not tie. H5's side ablations (controls C4 and C5) bound
  the dimension only one factor at a time, and exploratory analysis E1 cannot reach the margin on
  this grid.
- **Under a null**, the design cannot separate "the initialisation-time estimator is the
  wrong instrument" from "the theory does not transport".

A readout that rescales the predictor to the source's equilibrium scale is reported beside every
cell [[TBD: §5 pointer]]. It was made an exploratory secondary after its values had been seen, so
it carries no claim under any outcome.

**The count's uncertainty (threat C1).** The filed standard deviation of |U| covers the
predictor-side Monte Carlo draws only. Exploratory analysis E3 re-drew the data side once. In
the cells with a nonzero filed standard deviation, |U| moved by a median of about 4.5 of them, and
by up to about 27. Yet no within-domain ordering of |U| changed, because the gaps between cells
are set by the mode dimension. No H2 class changed once the threshold was re-derived; against the
filed threshold, one cell moved, a median cell that sits on that threshold by construction. The
filed standard deviations should therefore not be read as the count's full uncertainty, although
H1's ordering did not move.

**A shared basis the data only loosely supply (threat C6).** The theory proves its stability
results under exact spectral decoupling. The decoupling residuals filed at P0, before any
training, are small only on the two all-numeric tabular datasets and larger on every other
primary dataset (§7). We therefore tested μ as computed by the theory's formula, on data that
violate its assumption to a measured degree that differs by dataset. That cuts both ways too:

- **A positive result** can be credited to the formula as a predictor, but not to the mechanism the
  theory proves.
- **A null** cannot be pinned on the theory rather than on its assumption failing on these data.

Relating the residual to the count's per-domain performance would be exploratory.

### 6.4 What a null result does and does not show

Every prediction in this study was filed and timestamped before training. A failed prediction is
therefore a clean falsification of that prediction, and it cannot be explained away by a choice
made after seeing it.

**What a null shows.** A null shows that μ's filed summaries, |U| and f, did not predict the
frozen-probe benefit in the way H1 and H2 required, in these 24 cells. Through the mediator chain,
it also shows at which link the expected route broke. That is enough to rule out using these
readings, as built, to choose backbones in the domains where they failed.

**What a null does not show.** It does not show six things.

1. **It does not refute Drive-vs-Decay in its home regime.** No part of this study re-tests the
   theory's early-collapse claims on its own configurations.
2. **It does not separate the theory from our estimator.** The estimator is initialisation-time,
   near-saturated, a near-copy of the mode dimension within domains, and loosely decoupled (§6.3).
3. **It is weak evidence of absence at moderate effect sizes.** By the pre-registered power
   statements, at a per-run standard deviation of 1.5 points, H1 detects a true within-domain
   correlation of about 0.6 less than half the time, and one of 0.66–0.81 in 80–93 % of cases.
4. **An underpowered H2 is no evidence at all about sign prediction.** It is a statement about the
   design's resolution.
5. **It does not show that no pre-training-time predictor of benefit exists.** Other quantities,
   other estimators of μ (for instance one at the equilibrium scale), and the
   domain-fit accounts proposed so far [arXiv:2603.22649; arXiv:2609.35473†] are untouched.
6. **It does not say whether JEPA pretraining helps.** The grid itself reports, cell by cell, where
   it helped, where it hurt, and where seed noise left the sign open.

**What stands under every outcome.** We release the following, so that any result can be checked
and built on:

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
2. **Separating the count from the mode dimension.** On this grid, whether μ's count carries
   ranking information beyond dimension cannot be asked (§6.1). A grid on which the two order
   cells differently, for instance at initialisations where the count is far from saturation,
   would let exploratory analysis E1's question be pre-registered as a confirmatory one.
3. **Separating encoder from predictor.** A full encoder × predictor factorial would separate
   architecture from predictor parametrisation, which three pinned recipes cannot do (threat C4).
   The decoupling residual should become a pre-registered moderator rather than an exploratory
   covariate.
4. **Other objectives and endpoints.** These are teacher-free JEPAs [arXiv:2511.08544,
   `balestriero2025lejepa`], fine-tuning endpoints, and further evaluation sets per dataset.
5. **The forecasting setting.** Applying the same variance decomposition to a forecasting grid
   like the one that raised the backbone puzzle [arXiv:2609.31680, `feng2026joint`] would show
   whether that grid is dominated by main effects or by interactions. This is the question our
   classification tasks cannot settle.
6. **Scale.** Larger scales, where a go/no-go reading would save real compute, cannot be reached
   on this hardware. They need a different study, not an extrapolation of this one.
7. **The grid as a benchmark.** The released grid can score any other predictor of
   pretrain-versus-scratch benefit computed before training, including the domain-fit accounts
   above, at no new GPU cost.

Some future work follows from one outcome only:

- <!-- B1, if the held-out confirmation failed or did not run (both links held in every domain) --> a new pre-registered held-out test of the reading on further datasets, since ours [[TBD: failed / did not run]];
- <!-- B2, if control C6 is among the controls that falsified H5 --> a pre-registered test of the one-epoch diagnostic as a hypothesis with thresholds of its own;
- <!-- B3 --> a failing domain whose substrate the source validated, as the sharpest test between the two readings;
- <!-- B4 --> what, other than early stability, decides whether a frozen probe reads more from a pretrained encoder;
- <!-- B5 --> accounts that can express backbone × dataset interactions;
- <!-- B7 --> fewer cells with more seeds and larger test sets, so that sign becomes resolvable.

---

## Why it's written this way

*A note for the investigator, not paper text.*

1. **The discussion reads the verdicts against claims written before the data.** Outline §4 and
   `branch-map-v2.md` are the narrative pre-registration. Each block copies its framing's claims
   and goes no further, and most blocks narrow them:
   - "the leading candidate mechanism for 2609.31680" becomes "the backbone effects we measured",
     because that paper is forecasting and ours is classification;
   - "μ transports" is split into "the count predicts" and "not shown to be for the theory's
     reasons", because threats C1 and C6 say exactly that;
   - B4 says "we find no support", not "ruled out" (r2 O2), because six to nine cells per domain
     cannot show absence;
   - B5 says "our filed counts cannot follow it", not "μ is structurally unable" (r2 W4), because
     the additivity is a property of our initialisation, not of the theory.

   Narrowing a permitted claim is honest. Widening it would be the drift the outline exists to
   prevent.
2. **Layers, because the verdict code decides four things independently.** The headline (tree
   rows 3, 4 and 5), sign testability, the per-domain chain and H3 are separate questions with
   separate verdicts. The first draft wrote one block per "branch" and then needed eight uncovered
   blocks for the combinations the old tree did not name. Writing one block per layer covers every
   combination, as the enumeration in `branch-map-v2.md` §6 checks, and no block has to pretend
   another layer came out a particular way.
3. **The three questions are kept, but answered where their verdicts live.** The theory and
   practice questions sit in the headline and chain blocks, and the backbone question sits in the
   H3 blocks (B9, B5, B8). That is where its verdict is decided, so it is answered once, not seven
   times.
4. **The dimension fact is in §6.1, not in a branch.** It was established before any result, so
   it belongs with the other facts fixed in advance. Every block in which H1 passes then refers
   back to it in the same words: "μ's count, which at our initialisation orders cells as their
   mode dimension does". A reader cannot meet a positive H1 without meeting that limit.
5. **The "three summaries" paragraph is the most useful thing to learn here.** Before any
   training, |U| ranks the families by predictor width, f re-orders the cells within domains, and
   T_b ranks the families differently again. So H1, H2 and H3 can disagree for reasons fixed at
   P0, not because the data are strange. Stating it now means a split verdict cannot later be
   "explained" after the fact.
6. **Shared limits are stated once, and each says which way it cuts.** Threats C1 (initialisation,
   saturation, dimension and the data-side draw) and C6 (loose decoupling) weaken a positive
   result *and* a null. The text gives both directions in the same paragraph. A limits section
   that only ever weakened the null would be advocacy.
7. **"What a null does not show" lists six specific things.** "Absence of evidence is not evidence
   of absence" is a slogan. "H1 detects a true ρ ≈ 0.6 less than half the time" is a number a
   reader can weigh. The power figures are the pre-registered planning statements, not anything
   measured on the grid.
8. **The anchor is read under ruling C4.** An anchor that shows the home-regime growth "makes an
   implementation fault less likely, but does not rule one out". It never "proves the code sound".
   The code evidence that does the work is the oracle comparison and the re-implementations.
9. **Every "first" carries "to our knowledge", and the search behind it is stated once (§6.1).**
   That includes its limits: capped queries, abstract-only triage, and a re-run due at submission.
   The hedge is only honest if the reader can see what it rests on.
10. **No grid number appears.** The facts used were all filed or computed before any training
    result, and are in Methods, §7 or `exploratory-plan.md`. Nothing here comes from the interim
    reports.
