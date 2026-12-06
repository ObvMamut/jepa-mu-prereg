# Draft — §6 Discussion

**Status.** Assembled at M7 on 2026-12-06 from the pre-result draft, which is pushed at `6c99ac8`
and stays in git history as the record of what was written before the data. The verdicts are now
known (`results/scorecard.md`, final run of 2026-12-03), and §6.2 keeps only the framing the
decision tree resolved to (results template §11, "the framing the tree resolves to"):

- **the headline B6, "if neither"**: H1 falsified and H2 underpowered (tree row 5);
- **B7, "if scoring only"**: 19 of 24 cells sign-resolvable (12 needed), but 0 domains scored (2
  needed), because the edge rule excluded all three;
- **B3, "if anchor not OK"**, in time series, audio and tabular: L1 fails in each, and anchor OK
  is no, so tree row 1 does not hold;
- **B5**: the grid is interaction-dominated (tree row 6).

*M7 fix round* (2026-12-06, task M7-FIX, after the two whole-paper reviews `review-M7-A.md` and
`review-M7-B.md`; the controller's rulings, recorded in Appendix A.4.7 and gate ledger Entry 24).
In §6.2: the extension's sentence says neither hypothesis passed (B-M14); "For practitioners"
under the headline gives the sign at the pre-registered checkpoints (B-I2); the phase reading gets
"H2 gives no verdict on it, for or against" (B-M1); the forecast sentence gains B-M2's sentence;
the three paragraphs on known risks to H2 each say the risk did not decide H2 here (B-I6: 19 ≥ 12;
tabular 8 of 9 resolved; audio 6 of 6); "Where the first link failed" gives the scoping reading as
H4's pre-registered reading, which the tree does not adopt, with an implementation fault open
(B-C1); the decoupling bullet says "every primary dataset except Helena and Jannis" (B-M15); the
pointer is "Appendix A.9.2" (A-M2); the Helena and Jannis paragraph adds that the tabular L1
interval lies wholly below 0 (B-M11, worded "tends to order … in reverse", since the point
estimate is −0.5167); the anchor paragraph adds "although H4's own verdict word is one (§5.4)"
(A-M4, B-I3); and the interaction share is "in effect-size units, not of sampling noise", with
d's scale, 0.1169–8.3623 points (B-M4). In §6.3: D26's reach is the four finals and the 26 sweep
points, with the proxies' size (B-I5); E2's sentence quotes E2b's pre-declared readings, with
δ_C6 = -0.5509 as printed in Appendix C (B-I4); and a new paragraph, "Where Arm P was read
(exploratory, descriptive)", gives E2a's warm-up counts, Δ_fix's counts and the floor count, and
attributes the negative Δ to neither the checkpoint rule nor the objective (B-I1). In §6.4: "a
procedurally clean falsification", "What a null shows" for each statistic (B-M6), and item 6 gives
the sign at the pre-registered checkpoints (A-I2, B-I2).

**Sources of the filled placeholders.** Every number is copied as printed; none is recomputed.

- `results/scorecard.md`:
  - the H1 and H2 verdict words (Verdicts table);
  - H2's 19 resolvable cells and its three "excluded (edge)" domains (H2 section);
  - the sign of each resolvable cell (Signs and resolvability: all 19 are "−");
  - H3's interaction share, 0.7797, with its 95 % CI [0.3265, 1.0000] (H3 table, row `sigma2_bc`);
  - the anchor CIs behind "did not both show" (Anchor OK table: `cifar100__b1` [-0.9907, 0.0264],
    `cifar100__b3` [0.1445, 3.6773]).
- `docs/paper/drafts/results.md`: §5.3, §5.4 and §5.4.1, and its Appendix C part (pointers only).
- `results/gate-ledger.md`, Entry 21: the most recent scoop sweep (3 December 2026, ruled clean).
- `git log` of `docs/paper/outline.md` and `docs/paper/branch-map-v2.md`: the claim table was
  last edited in `8febd16`, on 30 November 2026, when the investigator's pre-result rulings were
  applied.
- Pointers only: `research/question/experiment-design.md` §10 (the risk register) and Methods
  §4.2.5 (the equilibrium readout).

The two added passages (D5, D6 below) take their numbers from the same sources:
- D5 uses the scorecard's H5 table: control C6 has Δρ̂ 0.1866 with a 90% bound of -0.0909; the
  deciding controls are C1, C2, C3, C5 and C6.
- D6 uses `results.md`'s Appendix C part:
  - E1: Δρ̂_E1 -0.0520, with a bound of -0.0682;
  - E5: the four cells where an Arm S final's checkpoint moves, and reading G's 30 checkpoints and
    63 runs.

The pre-result draft's only exploratory slot, E1's estimate, sat in the dropped B1 block.

**Framing deviations at assembly.** Four pre-result sentences were false or self-contradictory for
this outcome. Each was changed minimally to a true sentence (D1–D4), and two passages were added
(D5, D6). The controller accepted all six on 2026-12-06 (Appendix A.4.7; gate ledger Entry 24):

1. §6.1: "during the last training phase" became "during phase P4 of the training grid" (P5 and P6
   trained after 30 November).
2. §6.2, B6 "if neither": "this is weak evidence of absence at moderate effect sizes" became "H1's
   failure is weak evidence of absence at moderate effect sizes, and an underpowered H2 is no
   evidence at all about sign prediction". Beside B7, the old sentence was a claim against f.
3. §6.2, B3 "if anchor not OK": the placeholder's "did not show" became "did not both show",
   because `cifar100__b3`'s slope interval lies above 0 and only `cifar100__b1`'s reaches 0.
4. §6.4, item 4: "It is a statement about the design's resolution" became "It is a statement about
   what the design could score". 19 of 24 cells resolved; H2 failed to score because every
   resolvable cell in each domain had the same sign.
5. §6.2, added: "The count against the controls", H5's verdict in the branch map's per-control
   wording, with control C6's point estimate (R-C6), from §5.6. The resolved headline, B6 "if
   neither", has no H5 sentence of its own.
6. §6.3, added: "Exploratory analyses (Appendix C)", one paragraph that restates the reading rules
   `exploratory-plan.md` fixed before any result for E1 (l.245, l.291–296), E5 (l.720–725) and E2
   (l.401–406), with numbers copied from `results.md`'s Appendix C part.

**How it was assembled.**

- §6.1, §6.3, §6.4 and §6.5 are kept whole. §6.5's list of outcome-specific work keeps the items of
  B3, B5 and B7.
- §6.2 keeps, in order:
  1. the shared paragraph;
  2. B6, then B6 "if neither H1 nor H2 passed";
  3. B7, then B7 "if tabular could not be scored" and B7 "if audio could not be scored";
  4. B3, then B3 "if audio is among the failing domains", B3 "if tabular is among the failing
     domains" and B3 "if anchor OK is false or could not be evaluated";
  5. the added H5 paragraph (D5);
  6. B5.
- §6.3 carries the added exploratory paragraph (D6), after the equilibrium-readout paragraph.
- Dropped as untaken:
  - B1 and its four conditionals;
  - B2 and its five conditionals;
  - B6 "rank only", "sign only", and "neither passed and both links held";
  - B7's two "fewer than 12 cells resolved" conditionals;
  - B3 "if anchor OK" and B3 "if H1 or H2 passed";
  - B4 and B0, each with its conditionals;
  - B9, and B8 with its conditional.
- Every marker was removed, so `--branch all` and `--branch B6,B7,B3,B5` typeset the same text.

**Before the results.** Drafted 2026-11-30 during phase P4, and revised twice the same day, still
before any result: wave 3 put §6.2 into the layered framings of `docs/paper/branch-map-v2.md` and
applied review r2's items F1, F2, O2, W1, W2 and W4 and the dimension fact; task A4 applied the
investigator's rulings 1 and 3 (`pre-result-rulings-2026-11-30.md`). No reviser read an interim
report or a result value.

**Labels.**

- Framing labels (B0–B9, defined in `branch-map-v2.md`) appear only in these notes; the paper text
  has none.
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

**Facts used that were fixed before any result.** These were filed or computed before any
training result, and they are in Methods, §7 or `exploratory-plan.md`:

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

The only numerals from the results are those listed under "Sources" above.

**Citation provenance.** House style `[arXiv:ID, bibkey]`. Every ID is already cited, verified, in
`introduction.md` or `related-work.md`, and none is new. All were re-fetched from the arXiv Atom
API in one `id_list` request on 2026-11-30 at 09:57Z. Each fetched title matches, and 2610.02344
is still v1. 2609.35473 (†) is used only as the introduction uses it. M7 added no citation. The
dropped blocks took three citations with them: `wang2026rank`, `rabby2026graph` and
`gupta2026joint`.

### Reading aid (not a paper figure): how §6.2 was assembled

```mermaid
flowchart TB
    accTitle: The four layers from which section 6.2 was assembled, with the path this outcome took
    accDescr: A shared paragraph states both confirmatory verdicts. Layer A keeps exactly one headline block. B1 is kept when H1, H2 and H5 all pass. B2 is kept when H1 and H2 pass but H5 does not. B6 is kept when H1 and H2 do not both pass. Layer B keeps B7 only when H2 is underpowered, which can happen only beside B6. Layer C keeps one block per kind of per-domain chain clause: B3 where the first link failed, B4 where the first link held and the second failed, and B0 where the chain stayed open. It keeps nothing where the chain held. Layer D keeps exactly one H3 block: B9 for a pass, B5 for an interaction-dominated grid, and B8 otherwise. This outcome took the outlined path: the shared paragraph, B6, B7, B3 in all three domains, and B5.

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
    classDef taken stroke:#111827,stroke-width:4px
    class B1,B9 pos
    class B2,B6,B7,B0,B8,CS mid
    class B3,B4,B5 null
    class CS,B6,B7,B3,B5 taken
```

The headline layer is the verdict code's own trio of tree rows 3, 4 and 5, which are mutually
exclusive and exhaustive. The coverage proof in `branch-map-v2.md` §6 checks that every
combination of verdicts lands on exactly one block per layer. The heavy outlines mark the blocks
this outcome kept.

---

## 6. Discussion

### 6.1 Reading the verdicts against claims fixed in advance

This study asked a theory of early JEPA training dynamics to do two things at once that it was
never validated for. It had to work on substrates it had not seen, and it had to predict a
quantity it had never been tested against: the frozen-probe benefit of JEPA pretraining over
matched training from scratch. We also asked this of the theory's quantity *at initialisation*,
because a pre-flight reading cannot wait for training.

Before any training run, we wrote down which claims each outcome would license (outline §4, which
restates the outcome map `docs/paper/branch-map-v2.md`; both are in the released repository).
Later edits changed that table's wording, never its verdict rules:

- Two edits, made after the interim peeks, removed unsupported priority wording and corrected one
  citation's reading.
- A third edit was made on 30 November 2026, during phase P4 of the training grid and before any
  final result; its author read no interim report.
  - It re-derived the outcome readings from the frozen verdict code, so that every combination of
    verdicts has exactly one pre-written reading. Where the first table had left a combination
    without a reading, the new reading narrows the hypothesis's own pre-registered wording.
  - It added the dimension limit stated below.

Later the same day, still before any final result, the investigator approved the re-derived table
with rulings that narrowed it once more: a gauge may be claimed only under the positive reading
with the chain held, and only after a pre-registered held-out confirmation passes. The table has
not been edited since. Sentences of the paper that had to change after the results are logged as
deviations (Appendix A.4.7). This section reads the realised verdicts against those claims and
nothing else. Any interpretation the table did not anticipate appears only in a paragraph labelled
exploratory.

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
  were triaged from their abstracts, and the sweep will be re-run at submission (its most recent
  run, on 3 December 2026, was ruled clean; Entry 21).

### 6.2 The realised outcome

Of the two confirmatory hypotheses, H1, that |U| ranks benefit within domains, was falsified, and
H2, that f predicts its sign, was declared underpowered. We read these first, then the mediator
chain domain by domain, then the backbone question.

**The theory outside its home regime.**

The pre-registered positive reading needs both confirmatory hypotheses to pass, and it was not
reached: the results are mixed. Neither passed, so the extension earned no confirmatory support
here; the chain paragraphs below say where it broke.

**For practitioners.**

No gauge is claimed. The released grid gives, cell by cell, the size and sign of JEPA's benefit at
this scale, which a practitioner can consult directly. At the pre-registered checkpoints it was
negative wherever its sign resolved (§5.1); §6.3 states where those checkpoints sat.

Neither confirmatory hypothesis passed, and we claim neither μ's rank nor its sign prediction on
this grid. By the pre-registered power statements, H1's failure is weak evidence of absence at
moderate effect sizes, and an underpowered H2 is no evidence at all about sign prediction (§6.4).

**Sign testability.**

H2 was declared underpowered. 19 of 24 cells were sign-resolvable and 0 domains could be scored,
against pre-registered minimums of 12 and 2 (time series, audio and tabular were each excluded by
the edge rule: every sign-resolvable cell in the domain had the same true sign, negative, so its
balanced accuracy was undefined; §5.3). Under its own falsification clause, H2 then gives no
verdict, and we make no sign-accuracy claim of any kind, for f or against it.

For the theory, this means that its phase reading was not tested, and H2 gives no verdict on it,
for or against. That reading
says the cells placed in a domain's upper half by f benefit and those in its lower half do not.
(H2 never tested the absolute boundary μ = 1, which every primary cell exceeds at our
initialisation.) The pre-registration forecast this outcome as likely unless benefits were about
3 points or more in most cells of at least two domains. Here it was underpowered for a different
reason: 19 cells resolved, all with one sign (§5.3).

One mechanism that inflates the pretrained arm's seed variance is known. The rule that selects its
checkpoint can turn a small difference in *when* the validation loss bottoms out into a large
difference in *what* the probe reads (threat I2). Here seed variance did not decide H2: 19 cells
resolved, above the 12 needed.

That tabular data might be noise-limited was disclosed as an accepted residual risk before any
run (threat S3): published tabular JEPA benefits are small and flat-negative [arXiv:2609.25541,
`jeon2026jepa`]. Here 8 of the 9 tabular cells resolved, all with one sign, so noise did not
decide the domain's exclusion.

That the audio spread might be too narrow at our token resolution was listed as a risk before any
run (experiment-design §10, the risk register). Here all 6 audio cells resolved, all with one sign,
so the spread did not decide the exclusion.

**Where the first link failed.**

The first link is the theory's own validated claim, carried to new substrates: the unstable-mode
count should rank how fast the representations' rank grows early in training. It failed in all
three domains, time series, audio and tabular (§5.4): there the initialisation-time count, as
estimated here, does not rank the realised early collapse.

H4's pre-registered reading names two causes, and the design cannot separate them: either the
theory does not transport to these substrates, or the initialisation-time estimator is the wrong
instrument there. Because the anchor check did not pass (below), the tree does not adopt that
reading, and an implementation fault stays open beside both. Within the reading, the second cause
has specific support:

- **The source's own scope.** It validates the initialisation-time quantity's link to rank on
  tabular data only. For images it calls the quantity null and measures its mediator after the
  predictor has equilibrated [arXiv:2610.02344, `costa2026drive`].
- **Saturation and dimension.** Our count is saturated in 10 of 24 cells, and within each domain
  it orders cells as their mode dimension does (§6.1).
- **Loose decoupling.** The decoupling the theory assumes is loose on every primary dataset
  except Helena and Jannis (threat C6).

**What the implementation evidence is.** The evidence that our code implements the theory's
specification comes from the oracle comparison against the released code and from the
clean-room re-implementations (Methods §4.2.1; Appendix A.9.2). The smoke pair that passed gate G2 is
a sanity check on the implementation, not a reproduction of the source's boundary, for two
reasons:

- its collapse-side setting has a mean top singular value at least 15 times the source's
  equilibrium value;
- the predictor re-equilibrates during training.

The source's published boundary is, in any case, tabular.

**For practitioners.** In all three domains, the initialisation-time count should not be used
to choose a backbone; the controlled comparison is still needed. The released benefit grid, with
every seed, gives a reference for the size and sign of JEPA's benefit at this scale there.

**The route to the backbone effects.** Where the first link failed, the count cannot be tested as
the mechanism of the backbone effects, because it does not track the early dynamics through which
it would act.

Our audio cells are an image-like token grid, the setting in which the source itself calls the
initialisation-time quantity null.

Helena and Jannis are among the datasets on which the source reports its count tracking effective
rank (Methods §3.2). A failure there sits on a substrate the source validated, which makes it the
most specific target for follow-up work. In tabular the L1 interval lies wholly below 0 (§5.4):
there the count tends to order the realised early-rank slopes in reverse. It is not a verdict
between the two readings.

The CIFAR-100 anchor cells did not both show the early rank growth of the theory's home regime
(§5.4.1). §5.4 prints H4's label for these domains, "theory-scoping null"; without anchor OK
the tree does not adopt it as a reading, and we report it as H4's verdict only. The anchors also do not make an
implementation fault less likely: the evidence for the implementation rests on the oracle
comparison and the re-implementations alone.

**The count against the controls.** H5, a secondary hypothesis that cannot rescue a failed
confirmatory family, was falsified: the one-sided 90 % lower bound on |U|'s advantage over each of
control C1, control C2, control C3, control C5 and control C6 was ≤ 0. Against the one-epoch
diagnostic, control C6, |U| was ahead at the point estimate (Δρ̂ = 0.1866, one-sided 90 % lower
bound -0.0909) but was not shown to beat it. As the pre-registration commits for this case, we
withdraw any "before any training" framing (§5.6).

**The backbone dependence.**

Interactions carried 0.7797 (95% CI [0.3265, 1.0000]) of the benefit's non-seed variance, more
than the main effects combined (H3 falsified through its interaction clause). The decomposition
separates seed noise out, so this is a property of the benefit grid in effect-size units, not of
sampling noise; d's scale, the pooled seed SD, itself ranges from 0.1169 to 8.3623 points across
cells.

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
cell (Methods §4.2.5; its correlation with benefit is in Appendix C). It was made an exploratory
secondary after its values had been seen, so it carries no claim under any outcome.

**Exploratory analyses (Appendix C).** These readings are exploratory: each rule was fixed before
any result, and none changes a verdict. Exploratory analysis E1 compares |U| with the mode
dimension under H5's rules, and it reads *ties or is beaten* (Δρ̂_E1 = -0.0520, one-sided 90%
lower bound -0.0682). The count's ranking of benefit is not separable from the dimension product,
and we claim no stability content beyond dimension. That reading was fixed by the grid before any
benefit existed (§6.1). Exploratory analysis E5 re-applied Arm S's frozen stop rule with its
compute cap reduced by each cell's mask-draw share. Under its realistic reading, an Arm S final's
checkpoint moves in `jannis__b1`, `pendigits__b1`, `sc35__b1` and `sc35__b2`, and there the
primary Δ is biased downward, against Arm P, whatever its sign. With the share re-measured on the
GPU (reading G), a final's checkpoint moves in the same four cells, one final in each; the other 26
of the 30 moved primary checkpoints are LR-sweep points, and 63 runs change their stop epoch or
primary checkpoint. In the four cells, Arm S's validation top-1 at the earlier checkpoint is
0.0267–0.1343 points below its recorded primary's (Appendix C); a proxy is not a Δ.
E5 never changes a verdict and never replaces the primary Δ. Exploratory analysis E2's
fixed-horizon re-reads of L2 and of the comparison with control C6 are single-seed, descriptive
reads (by E2b's pre-declared readings, L2 is higher at the fixed horizon in audio, -0.3143
against -0.9429, and in tabular, 0.5667 against 0.0167, which the rule calls a stronger link; and
"control C6 looks stronger at the fixed horizon", δ_C6 = -0.5509; Appendix C), and
H4's and H5's verdicts stand as computed.

**Where Arm P was read (exploratory, descriptive).** The sign in §5.1 is the sign at the
pre-registered checkpoints. Arm P's primary checkpoint fell inside or at the end of the
learning-rate warm-up in 45 of 72 runs, and in all three seeds of 13 of the 24 cells (exploratory
analysis E2a; Arm S's checkpoint, chosen by validation accuracy, did so in 22 of 120 runs); there
the plateau rule fired at the earliest epoch it allows (Methods §4.3.3). The
pre-registered fixed-horizon read Δ_fix is above Δ in 22 of 24 cells, but still negative in 19 and
positive in 5 (Appendix C); it rests on one seed and sets an annealed Arm P against un-annealed Arm S primaries
(threats I3, S4). Arm P's mean probe accuracy is below its cell's random-initialisation floor in
11 of 24 cells (Figure F2b; Appendix B). These describe what the endpoint read. No pre-registered
analysis separates the checkpoint rule from the objective, so we attribute the negative Δ to
neither.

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
therefore a procedurally clean falsification of that prediction, and it cannot be explained away by a choice
made after seeing it.

**What a null shows.** A null shows that |U| did not rank the frozen-probe benefit as H1 required,
and f could not be scored as H2 required, in these 24 cells. Through the mediator chain,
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
4. **An underpowered H2 is no evidence at all about sign prediction.** It is a statement about what
   the design could score.
5. **It does not show that no pre-training-time predictor of benefit exists.** Other quantities,
   other estimators of μ (for instance one at the equilibrium scale), and the
   domain-fit accounts proposed so far [arXiv:2603.22649; arXiv:2609.35473†] are untouched.
6. **It does not say whether JEPA pretraining helps.** The grid itself reports, cell by cell, the
   sign at the pre-registered checkpoints: Arm P was below Arm S in all 19 sign-resolvable cells,
   and seed noise left the sign open in the other 5 (§5.1). No other checkpoint was tested; at the
   one other pre-registered read, the single-seed fixed horizon, Δ_fix is negative in 19 cells and
   positive in 5 (§6.3; threat I2).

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

- a failing domain whose substrate the source validated, as the sharpest test between the two
  readings;
- accounts that can express backbone × dataset interactions;
- fewer cells with more seeds and larger test sets, so that sign becomes resolvable.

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
10. **Until M7, no grid number appeared.** The facts used were all filed or computed before any
    training result, and are in Methods, §7 or `exploratory-plan.md`. Nothing here comes from the
    interim reports. At M7 the placeholders were filled from the final scorecard and §5, copied as
    printed, and the blocks of the outcomes that did not happen were deleted. The text that remains
    is the pre-result text, apart from four logged changes and two logged additions, each ruled on
    by the controller (Status note). That is the point of writing every reading before the data:
    the assembly could only choose among sentences and fill their slots. Where something new was
    needed (H5's reading, the exploratory analyses), it was added only on a ruling, in wording
    taken from the branch map and from rules filed before any result.
11. **Why some true-but-awkward sentences stayed.** A kept block can carry a sentence that is true
    but was written with another cause in mind. B7's tabular and audio sentences, for example,
    recall risks disclosed before any run (noise, a narrow spread), while H2 here failed to score
    because every resolvable cell had the same sign. They stay because their triggers hold and
    neither is false. Rewording them would be the after-the-fact editing the assembly exists to
    prevent, so the controller rules on them instead.
