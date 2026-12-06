# Draft — §1 Introduction

**Status.** Assembled at M7 on 2026-12-06 from the pre-result draft (`6c99ac8`, pushed). That
draft was written on 2026-11-30 while P4 was running, before any result, with one alternative per
framing of `docs/paper/branch-map-v2.md` in its outcome block and two marked gauge paragraphs; it
stays in git history as the record of what was written before the data. This version keeps the
framing the decision tree resolved to (results-template §11): headline **B6** with its conditional
"if neither H1 nor H2 passed", **B7** (the "scoring only" case: 19 cells resolvable, no domain
scored; neither of the draft's two cause conditionals applies, since both need fewer than 12
resolvable cells), **B3** with its conditional "if anchor OK is false or could not be evaluated",
naming time series, audio and tabular, and **B5**. The gauge paragraphs (B1 only) are gone, and so
are every other alternative and every marker. The title is T1, as under every outcome.

*M7 polish* (2026-12-06, task M7-POLISH). The roadmap's last sentence, the appendix pointer, now
says what each appendix holds: Appendix B, the per-cell benefit table, was added, and Appendix A
documents the pre-registration and both amendments rather than reproducing its text.

*M7 diagrams* (2026-12-06, task M7-DIAG). Figure 1 is typeset as Figure F1 from its mermaid
source (`docs/paper/latex/diagrams/`): its heading now names the figure, a caption paragraph
follows the diagram, the text cites "(Figure F1)", and the diagram's accessibility title no
longer calls it a draft.

*M7 fix round* (2026-12-06, task M7-FIX, after the two whole-paper reviews `review-M7-A.md` and
`review-M7-B.md`; the controller's rulings, recorded in Appendix A.4.7 and gate ledger Entry 24).
B3's base sentence now gives the scoping reading as H4's pre-registered reading ("H4's
pre-registered reading of such a failure is a scoping null: …"), and the anchor sentence that
withholds it stays (B-C1). After the sign sentence: "This is the benefit at the pre-registered
checkpoints; Arm P's fell inside or at the end of its learning-rate warm-up in 45 of 72 runs (§6.3;
threat I2)." (B-I1; exploratory analysis E2a, `docs/paper/exploratory/e2/out/e2a_cells.csv`).
After B7's forecast: "Here it was underpowered for a different reason: 19 cells resolved, all with
one sign (§5.3)." (B-M2). The scoop pointer is "(query in Appendix A.1.2; gate ledger Entry 11)"
(A-M1). Figure F1's last timeline box reads "P2–P7: grid, anchor (P6) and probes", since P6 is the
CIFAR-100 anchor, outside the grid; the diagram is re-rendered.

**Where the numbers come from.**

- The verdicts, H2's counts and H3's interaction share with its CI: `results/scorecard.md` (the
  Verdicts table; the H2 line "19 sign-resolvable cells … scored domains: none"; the H3 table's
  `sigma2_bc` row).
- The GPU-hours, all charged wall hours from the gate ledger's cumulative spend:
  - 77.366 for the whole study: `results/budget.csv`'s 77.062 (gate ledger Entry 21) plus D26's
    0.3040 (Entry 23, ruling 2);
  - 62.010 for the 24 grid cells, phases P2–P5: 69.978 at the P5 gate (Entry 19) − 7.968, the P1
    total (Entry 8). P7, the final re-evaluation, was uncharged and CPU-only (Entry 22);
  - 7.084 for the two CIFAR-100 anchor cells, phase P6: 77.062 (Entry 21) − 69.978 (Entry 19).
  These equal Appendix D's per-phase table: 5.935 + 5.237 + 18.577 + 32.261 = 62.010, and P6
  7.084.
- The 353 training runs: the phase gates' completed runs, 135 + 45 + 45 + 135 + 6 = 366 for P2–P6
  (Entries 15, 16, 17, 19, 21), less the 72 Arm R runs, which train no encoder (3 per cell × 24,
  `results/benefit.csv` `arm_r_n`), plus P1's 59 (the 51 p1a and 8 p1b training configs, Entry 8):
  366 − 72 + 59 = 353. Smoke-test runs are not counted; the LR sweep points and the anchor runs
  are.
- The end of P2–P7 in Figure F1: P7 ran on 2026-12-03 (Entry 22).

**Changed beyond filling** (framing deviations, accepted or ordered by the controller's rulings of
2026-12-06; logged in `task-M7-FRONT-report.md`, recorded in Appendix A.4.7 and gate ledger
Entry 24):

- **FD-1.** The B3 anchor conditional said "The anchor cells did not show that growth", and "that
  growth" pointed into the dropped "if anchor OK" paragraph. It now names the growth in that
  paragraph's words, and says "did not both show", because one anchor cell (`cifar100__b3`) did
  show it.
- **FD-7.** The results paragraph gains "JEPA's frozen-probe benefit was negative in 23 of 24
  cells, including all 19 sign-resolvable cells.", the fact that results-template deviation 2
  added to §5.1 (`c12de57`), with the same numbers. B7's first sentence now gives the reason no
  domain was scored, in §5.3's words, in place of "19 of 24 cells were sign-resolvable and 0
  domains could be scored, so …", whose 19 the added sentence carries.
- **FD-9.** The cost sentence said the 24 pairs took the P2–P7 total, which includes the
  CIFAR-100 anchor (P6). It now gives 62.010 GPU-hours for the 24 pairs and 7.084 for the anchor
  cells.
- **FD-10.** The run count now says what it counts: the pilot and the LR sweeps in, the smoke
  tests and the evaluation-only Arm R runs out.

**One placeholder is left:** "[[TBD: archive and URL]]" in contribution 5. No archive or URL
exists yet; whether the remote is opened and a supplement shipped is decided at submission (D13).

The statistics are named apart, as the ruling on r2 W2 requires:

- the unstable-mode count **|U|** for H1, H4 and H5;
- the unstable fraction **f** for H2;
- the predictor-side scalar **T_b** for H3b.

**Which numbers are already facts.** The design (24 cells, the arms, the seeds), the freeze
dates, the hardware and budget, the CPU cost of μ, and the P0 saturation count are on record and
are used as facts (`prereg/preregistration.md` §18; `results/gate-ledger.md` Entries 6, 8 and
10–12). Gate 3 ran at level L0-A and dropped no slot (Entry 10), so the grid has 24 cells and no
21-cell variant is needed here.

**Citation provenance.** Citation style follows `related-work.md`: `[arXiv:ID, bibkey]`, with
keys from `research/literature/bibliography.bib`. An ID marked † has no bib key yet, and an ID
with neither key nor † is in the survey without one. Every ID below was re-fetched from the arXiv
Atom API on 2026-11-30, in one request at 08:46Z and, for 2103.06944, a second one at 08:57Z
(UTC). Every fetched title matches its bib entry or the title recorded in `review-r1.md` §1,
and 2610.02344 is still v1. Each use was checked against the fetched abstract, and for 2609.35473 against the full text. All but one ID are in `review-r1.md` §1. The exception is 2609.35473 (†),
read in full (abstract and the v2 full text) on 2026-11-30 (`related-work-addendum-2026-11-30.md` §1, re-checked against the HTML in the B4 report). The full text confirms this use: the paper's statistic is read from trained encoders, it predicts CER rather than benefit over scratch, and its "benefit" means the choice of pretraining data. No citation was added at M7.

---

## 1. Introduction

Joint-embedding predictive architectures (JEPAs) learn by predicting, in representation space,
the embedding of a masked part of an input from the embedding of the visible rest
[arXiv:2301.08243, `assran2023self`]. Needing no hand-crafted augmentations, the recipe has been
carried from images to most other modalities with few changes: to audio spectrograms
[arXiv:2311.15830, `fei2023jepa`], to time series [arXiv:2509.25449, `ennadir2025joint`] and to
tabular data [arXiv:2410.05016, `thimonier2024t`]. Between 2 and 20 November 2026, 63
arXiv submissions mentioned JEPA (query in Appendix A.1.2; gate ledger Entry 11). There is
no established way to know in advance whether a transplant will pay off. A 2026 series of careful studies
finds JEPA's benefit
unstable across backbones and, against other pretraining objectives, often absent. Across nine
backbones and eleven time-series forecasting benchmarks, one JEPA instantiation gave consistent
gains over training from scratch for some backbones and consistent losses for others, even on
the same dataset [arXiv:2609.31680, `feng2026joint`]. On a tabular foundation-model
prior, a stabilised JEPA term trailed plain value prediction across 147 datasets
[arXiv:2609.25541, `jeon2026jepa`]. On longitudinal health records, three JEPA formulations
trained stably, without collapse, and still underperformed masked language modelling
[arXiv:2610.29528, `gupta2026joint`]. In lung ultrasound, V-JEPA was among the strongest
objectives in distribution and fell to near chance on an independently acquired dataset
[arXiv:2609.16551, `heidari2026pretext`]. The question is older than JEPA: on COCO, detectors
trained from random initialisation caught up with ImageNet-pretrained ones given long enough
[arXiv:1811.08883†], and with all the labels pretraining hurt [arXiv:2006.06882†]. We take
as a working hypothesis that whether pretraining helps is a property of a pairing of data and
recipe, not of the method alone.

A practitioner who wants to know whether pretraining will help their data and their backbone
therefore has one option: spend the compute and find out. For the answer to be trustworthy, that
takes more than one pretraining run. It takes a scratch baseline of the same architecture under
the same tuning budget, since unmatched comparisons have overstated progress before
[arXiv:2003.08505, `musgrave2020metric`]. It takes a stopping rule that favours neither arm
[arXiv:2609.25541, `jeon2026jepa`], several seeds
[arXiv:2109.08203, `picard2021torchmanualseed3407`] and a readout not chosen on test scores
[arXiv:2610.32067, `jeon2026controlled`]. And all of it must be repeated for every candidate
backbone, because the benefit can depend on the backbone. At the scale of most transplant studies,
where pretraining costs hours on one GPU, the expense lies in this controlled comparison, not in
the pretraining run. Here, answering it for 24 dataset–backbone pairs took 62.010 GPU-hours, and
the CIFAR-100 reference cells outside the grid another 7.084. Existing tools do not remove the
cost. Label-free quality metrics such as effective rank [arXiv:2210.02885, `garrido2022rankme`]
need a trained model, and across 260 vision models the reliability of every such metric depended
on architecture and training objective [arXiv:2608.23182, `arputharaj2026comparative`].
Transferability estimators such as LEEP [arXiv:2002.12462†] and LogME [arXiv:2102.11005†] rank
checkpoints that already exist, not models that have yet to be pretrained. The accounts of domain
fit proposed so far are each confined to one application area and mostly choose between
self-supervised objectives rather than between pretraining and training from scratch
[arXiv:2603.22649; arXiv:2609.35473†]. The closest instrument, a score of what a mask leaves
unrecoverable, is computed before training, but it predicts which mask works best within JEPA,
on images and video [arXiv:2609.32481, `xie2026jepa`].

This paper tests whether a quantity from JEPA theory can answer the question before any training.
Drive-vs-Decay [arXiv:2610.02344, `costa2026drive`] linearises the coupled encoder–predictor
gradient flow around the collapsed solution. It finds two competing effects on each mode: a
drive γ, from the structure the mask leaves predictable, and a decay σ, toward the constant
solution. A mode escapes collapse when its stability ratio μ = γ/σ exceeds 1. Under approximate
spectral decoupling, μ factorises into a data-side term and a predictor-side term, and the count
of unstable modes tracks the rank of the representations that can emerge. Both terms can be
evaluated before training, without gradients or a GPU: the data side from second moments of the
raw training inputs under the mask distribution, the predictor side from the distribution the
predictor is initialised from. The bridge we test is short to state. Suppose the modes that
escape collapse early carry the structure a frozen probe later reads. Then, within a domain, the
dataset–backbone pairs with more unstable modes should gain more from pretraining. Because μ has
a predictor-side factor, it is also backbone-aware, which makes it a candidate mechanism for the
backbone dependence that 2609.31680 reports and leaves open. That study concerns forecasting and
our time-series tasks are classification, so we test the mechanism on the backbone effects of our
own grid. We call this proposed use of μ a *pre-flight gauge*: a reading taken on the ground that
would say whether the flight is worth attempting. This paper tests the premise of such a gauge; it
does not assume one.

The theory's own evidence marks where the bridge might fail. Drive-vs-Decay was validated as an
account of early collapse. It confirms its predicted phase boundary across more than 800
Tabular-JEPA configurations, and it claims the quantitative link between the initialisation-time
count and effective rank on tabular data only. For images it calls the initialisation-time
quantity null, and it measures its mediating variable after the predictor has equilibrated. A
pre-flight gauge cannot wait for equilibration, so we evaluate μ at initialisation in every
domain, including the image-like token grid of our audio cells. We also
ask the theory to predict an outcome it was never validated against: not effective rank, but the
frozen-probe benefit of pretraining over matched training from scratch. Three further limits come
from our initialisation. First, our filed counts are, to within 0.2 % of their variance, additive
in log across dataset and backbone (§4.2.4), so they cannot follow a benefit grid dominated by
interactions. The count in general can, so this is a property of our initialisation, not of the
theory. Second, at our pinned initialisation the count is close to saturation in 10 of the 24
grid cells: nearly every mode pair there is unstable. We found this before the freeze, and we
disclosed it rather than tune the initialisation away. Third, and as a consequence, within every
domain the count orders the cells exactly as their mode dimension n_data · n_pred does: no pair
of cells is ordered oppositely, and the count differs only by breaking the dimension's ties. We
established this from the filed values on 30 November 2026, before any result existed, and it
fixes what H1 can show. A pass would say that μ's count, which at our initialisation orders
cells as their mode dimension does, ranks benefit; this grid cannot show the count carrying
ranking information beyond that dimension (pre-declared exploratory analysis E1, §7.2). The
unstable fraction f, which H2 reads, divides the count by that dimension, so it is the summary
that is not a dimension ordering by construction. A failure of μ on our grid is therefore
evidence about the theory's extension and about our estimator, which the design cannot separate
(§7.2, threat C1). It is not a refutation of the theory in its home regime. The mediator chain
says which link failed, not why.

The test is pre-registered, falsifiable and cheap (Figure F1). The grid crosses three backbone
families with eight datasets in three domains, for 24 cells. The families are a Transformer, a
convolutional network and an MLP-Mixer, each a complete pinned recipe of 4–6M parameters. The
datasets are FordA, ElectricDevices and PenDigits (time-series classification), SpeechCommands
and AudioMNIST (audio), and Adult, Helena and Jannis (tabular); CIFAR-100 is a reference cell
outside the grid. In each cell, an EMA-teacher JEPA of the I-JEPA class is compared with the same
encoder trained from scratch on the labels. The scratch arm's compute is capped at the JEPA arm's,
both arms use a validation-plateau stopping rule and the same tuning budget, and the same frozen
linear probe reads both at a fixed layer. The JEPA arm's checkpoint is chosen by validation JEPA
loss and the scratch arm's by validation accuracy, an asymmetry we analyse in §7 (threat I2).
There are 3 pretraining seeds, 5 scratch seeds and 3 probe seeds per cell, and none is dropped.
Five hypotheses carry thresholds fixed in advance.
The two confirmatory ones read two different summaries of μ. H1 asks whether the unstable-mode
count |U| ranks the benefit within domains. H2 asks whether the cells whose unstable fraction
f = |U|/(n_data · n_pred) lies in a domain's upper half are the ones whose benefit is positive.
Within a domain the two summaries can order the cells differently, so we name them apart
throughout. The secondary ones test the factorisation, through the backbone ordering of μ's
predictor-side scalar T_b (H3); the chain |U| → realised early rank → benefit, link by link
(H4); and the value of |U| over trivial statistics, its own two halves and a one-epoch training
diagnostic, the competitor that tests "before any training" (H5). The predictions were filed
first. μ was
computed on the CPU for every row that could ever enter the grid, and for the reference and
smoke-test cells, 77 cells in all, in about sixteen minutes on one thread. On 18 November 2026
these values, the thresholds, the controls and the analysis rules were hashed into a manifest,
then committed, tagged and pushed to a private remote, which recorded a server-side receipt
time. No training run of any arm had taken place on any device, and none of the 300 GPU-hours
had been spent. The grid's composition was fixed afterwards from
pilot timing alone, choosing only among rows whose predictions were already on file, and it was
timestamped the same way before the first grid run. An append-only ledger records who decided
each gate and on what evidence, including where confirmations were delegated rather than reviewed
item by item. Everything ran on one laptop GPU, an NVIDIA RTX 3050 with 4 GB of VRAM, so every
number is a single-GPU-type number. The 300 GPU-hour budget was fixed before the question was
chosen, and the study used 77.366 GPU-hours of it, over 353 training runs, counting the pilot and
the learning-rate sweeps but neither the smoke tests nor the evaluation-only runs behind the
random-initialisation floors.

Because the predictions came first, every outcome is informative, and the claims each outcome
would allow were written down before any training (§6). If both confirmatory hypotheses pass and
|U| beats every control by the pre-registered margin, the theory's prediction extends to new
substrates and a new target; whether its mechanism extends too is the mediator chain's question.
If both pass but |U| does not clear that margin against some control, its value beyond that
control is not established. A failure of the first link, |U| → realised early rank, in some
domain would, if the anchor check passes, be a scoping result: the initialisation-time estimator
or the theory does not transport there, and the design cannot say which. If the first link holds and the second fails,
early stability is predictable from |U| there, but we would find no support for it as what decides
transplant benefit in our grid. A grid dominated by interactions could not be followed by our
filed counts. The study can also end without a verdict on sign: if fewer than 12 of the 24 cells
are sign-resolvable, or fewer than two domains can be scored, H2 is declared underpowered and
reported as such. Throughout, "benefit" means frozen-linear-probe benefit. We make no claim about
fine-tuning, about teacher-free JEPA objectives such as SIGReg
[arXiv:2511.08544, `balestriero2025lejepa`], or about scales where pretraining costs weeks. At
the scale tested, the decision a gauge could change is the choice of backbone, not whether a
pretraining run can be skipped. The realised outcome is the following. Of the two confirmatory
hypotheses, H1, the within-domain rank of benefit by |U|, was falsified, and H2, the sign of
benefit from f, was declared underpowered.

The pre-registered positive result needs both confirmatory hypotheses to pass, and it was not
reached: the results are mixed. Neither confirmatory hypothesis passed, and we claim neither μ's
rank nor its sign prediction on this grid. JEPA's frozen-probe benefit was negative in 23 of 24
cells, including all 19 sign-resolvable cells. This is the benefit at the pre-registered
checkpoints, and Arm P's fell inside or at the end of its learning-rate warm-up in 45 of 72 runs;
no pre-registered analysis separates that checkpoint rule from the objective, so we attribute the
negative sign to neither (§6.3; threat I2). H2 was declared underpowered: no domain could be
scored, because in every domain the sign-resolvable cells all had the same sign, so balanced
accuracy was undefined and each domain was excluded (edge rule). We therefore make no sign-accuracy
claim of any kind. The pre-registration forecast this outcome as likely unless benefits were about
3 points or more in most cells of at least two domains. Here it was underpowered for a different
reason: 19 cells resolved, all with one sign (§5.3).

The first link failed in time series, audio and tabular: there, |U| at initialisation did not rank
the realised early collapse. H4's pre-registered reading of such a failure is a scoping null:
the theory, or our initialisation-time estimator, does not transport there, and the design cannot
say which. The CIFAR-100 anchor cells did not both show the early rank
growth of the theory's home regime, so the pre-registered tree does not read the failure as a
theory-scoping null, and the anchors do not make an implementation fault less likely.

Interactions carry 0.7797 (95% CI [0.3265, 1.0000]) of the grid's non-seed variance, more than the
main effects combined. Our filed counts are additive in log to within 0.2 % of their variance, so
they cannot follow such a grid: a property of our initialisation, not of the theory.

Each of the following contributions stands whatever the verdicts are.

1. **A pre-registered test of Drive-vs-Decay outside the regime in which it was validated.** The
   test covers three new domains and a new target, the benefit of pretraining over matched
   training from scratch, and to our knowledge it is the first such test. A three-link mediator
   chain, logged for every pretraining run, reports a verdict per link and per domain under rules
   fixed in advance (§4.6). A failure therefore says which link broke, and where.
2. **A controlled benefit grid across domains.** The grid has 24 cells with matched arms, every
   seed, random-initialisation floors, and kNN and attentive-probe readings beside the linear
   probe. Controlled pretrain-versus-scratch grids exist within one domain
   [arXiv:2610.32067, `jeon2026controlled`]. To our knowledge, ours is the first that spans
   several domains and filed its predictions before any training.
3. **A pre-registration protocol for a computed predictor.** Pre-registration has been argued
   for in machine learning [arXiv:2311.18807†; arXiv:2103.06944†] and practised in a small JEPA
   study [arXiv:2611.05577]. We register the predictions themselves, as canonical files a
   reader can re-hash and recompute with the frozen code, in a two-stage freeze with external
   timestamps and an append-only ledger of every later gate.
4. **A cheap-compute methodology.** The whole study runs on one 4 GB laptop GPU within a fixed
   budget. μ costs no GPU time, and a pilot prices the grid before it is frozen. A pre-registered
   ladder says in advance what gives way if the budget fails, and every run checkpoints and resumes
   after a crash or a sleep. Measured costs are reported against plan (Appendix D), because a
   comparison means little without the computation that produced it
   [arXiv:1909.03004, `dodge2019show`].
5. **The released artifacts.** We release the filed μ predictions for all 77 cells, with their
   controls and thresholds; the frozen μ code and its verifier; the benefit grid with every seed;
   the full singular-value logs of every pretraining run, so that any rank aggregate can be
   recomputed without retraining; and the gate ledger [[TBD: archive and URL]].

Section 2 positions the study, Section 3 restates the μ theory, and Section 4 gives the
pre-registered design. Section 5 reports the grid first, because every later analysis indexes
into it, then H1, H2, H4, H3 and H5; the mediator chain comes directly after the confirmatory
hypotheses because it is what interprets a failure of either. Section 6 reads the realised
outcome against the claims allowed in advance, Section 7 states the threats to validity, drafted
before any result existed, and Section 8 concludes. Appendix A documents the pre-registration
with its hashes, timestamps and amendments; Appendix B tabulates every cell's benefit, Appendix C
holds the secondary, exploratory and context outputs, and Appendix D the compute, environment,
determinism and incident record, with what a reader needs to re-run the study.

### Figure F1: The design and its timeline

```mermaid
flowchart TB
    accTitle: Figure F1, the design and its timeline
    accDescr: Top, the design. Before any training, on the CPU, the training data with its mask distribution and the predictor's initialisation distribution give mu for every cell. Link L1 goes from mu to the realised early rank logged in every pretraining run, and link L2 from that rank to the benefit, the frozen-probe accuracy of the JEPA arm minus that of the matched scratch arm. H1 and H2 test the direct prediction from mu to benefit. Bottom, the timeline. The P0 mu run and the gate-1 freeze on 18 November 2026 come before the first GPU training run on 19 November; the pilot, gate 2, gate 3 with amendment 1, and gate 4 come before the first grid run on 20 November.

    subgraph design["The design"]
        direction LR
        D["train split, raw tokens<br/>+ mask distribution"] --> MU["μ per cell<br/>unstable-mode count<br/>(CPU, 0 GPU-h, frozen)"]
        PI["predictor initialisation<br/>distribution"] --> MU
        MU -- "L1" --> TR["realised early rank<br/>(logged in every run)"]
        TR -- "L2" --> B["benefit = probe acc<br/>JEPA arm − scratch arm"]
        MU -. "H1 rank, H2 sign" .-> B
    end

    subgraph tl["The timeline (UTC)"]
        direction LR
        T0["P0: μ for 77 cells<br/>2026-11-18"] --> T1["G1: prereg-v1 tagged,<br/>pushed, receipt recorded<br/>2026-11-18"]
        T1 --> T2["P1 pilot: first<br/>GPU training run<br/>2026-11-19"]
        T2 --> T3["G2, G3 + amendment 1<br/>(prereg-v1.1), G4<br/>2026-11-20"]
        T3 --> T4["P2–P7: grid, anchor (P6)<br/>and probes<br/>2026-11-20 → 2026-12-03"]
    end

    design ~~~ tl

    classDef cpu fill:#dbeafe,stroke:#2563eb,color:#1e3a5f
    classDef gpu fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef out fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    classDef gate fill:#fef9c3,stroke:#ca8a04,color:#713f12
    class D,PI,MU,T0 cpu
    class TR,T2,T4 gpu
    class B out
    class T1,T3 gate
```

*Figure F1.* Top, the design: before any training, on the CPU, the training split with its
mask distribution and the predictor's initialisation distribution give μ for every cell as an
unstable-mode count; link L1 runs from μ to the early rank realised in every pretraining run,
link L2 runs from that rank to the benefit (the frozen-probe accuracy of the JEPA arm minus
that of the scratch arm), and the dotted arrow is the direct prediction from μ to the benefit,
which H1 tests by rank and H2 by sign. Bottom, the timeline (UTC): the P0 μ run and the gate-1
freeze (prereg-v1) on 18 November 2026 come before the first GPU training run, the P1 pilot,
on 19 November; gates 2, 3 and 4 and amendment 1 (prereg-v1.1) come before the first grid run
on 20 November; and phases P2–P7 ran from 20 November to 3 December. Blue marks work on the
CPU, green work on the GPU, yellow the gates and red the outcome measured.

---

## Why this framing (note for the reader; not paper text)

*Written before any result; it explains how the pre-result draft was designed, and it is
unchanged at M7.*

1. **The problem comes first, the theory second.** Theorists and practitioners both feel one
   pain: they cannot tell in advance whether pretraining will help. Opening with it gives both
   readers a reason to continue. The binding headline (decision-memo change 8) still governs what
   the paper claims. The first contribution is the external-validity test. The gauge survives
   only as a corollary paragraph marked for B1 with both links held in every domain **and** the
   pre-registered held-out confirmation passed (the investigator's rulings 1 and 3, 2026-11-30,
   before any result), and even there it carries the sentence "here the gauge reads a dimension
   count". The gauge is introduced as a proposed use that the paper tests ("this paper tests the
   premise of such a gauge"), never as a finding, so the opening reads the same under every
   framing. The title is T1 under every outcome (outline §1).

2. **The cost argument is about the controlled comparison, not one run.** The task brief put the
   problem as "spending compute to find out is expensive". At hours-scale a single pretraining run
   is cheap, and the project's own threats section says the gauge must never be sold as compute
   savings (outline §7 item 1; `research-question.md` §2.4). So the draft puts the expense where
   it really lies. A trustworthy answer needs matched arms, tuning parity, a fair stopping rule,
   seeds and a fixed readout, all repeated per backbone. The study's own GPU-hours become the
   evidence for that cost. The decision a gauge changes is then backbone selection, which is
   exactly what the binding scope allows.

3. **The weaknesses are stated in the introduction, before any result.** The fourth paragraph
   states four of them:
   - the init-time scope risk (07 D9);
   - the log-additivity of the filed counts (r2 W4: a property of our initialisation, not of the
     theory);
   - the saturation of 10 of 24 cells;
   - the dimension fact: within every domain |U| orders the cells as n_data · n_pred does, so
     exploratory analysis E1 cannot reach its margin on this grid (P0 facts, computed 2026-11-30
     in `exploratory-plan.md`).

   A reviewer who finds a weakness the authors hid stops trusting the paper. One who finds it
   already stated reads the null framings as designed outcomes, not excuses. In a pre-registered
   paper this matters twice over: an admission made before the results cannot have been fitted to
   them. The dimension fact is why every positive framing says "μ's count, which at our
   initialisation orders cells as their mode dimension does, ranks benefit", and why none implies
   stability content beyond dimension.

4. **Every "first" is scoped, and two absolute claims were left out on purpose.** Earlier drafts
   of the outline and the abstract called Drive-vs-Decay "the field's only quantitative JEPA
   dynamics theory". They no longer do (outline Flags 4 and 5).
   - Our own related-work section cites a deep-linear JEPA dynamics analysis (arXiv:2407.03475,
     fetched 2026-11-30: "How JEPA Avoids Noisy Features…"), so "only" would be refuted by our own
     bibliography.
   - The project documents also say "no predictive theory of domain fit exists", but
     arXiv:2603.22649 and arXiv:2609.35473 both propose domain-fit accounts. The draft therefore
     describes what those accounts do and do not do.

   "To our knowledge" marks every priority claim, and each of those claims rests on the gate-4
   scoop sweep, which must be re-run at submission.

5. **One block branches; the contributions do not.** If alternatives were spread through the
   text, the M7 edit would invite drift toward whatever the results flatter. That is what the
   narrative pre-registration (outline §0, §4) exists to prevent.
   - The outcome block after "The realised outcome is the following" holds one alternative per
     framing of `branch-map-v2.md`: a headline, B7, the chain clauses and the H3 framing. Each is
     written to stand beside the others, so the old B3–B7 preamble ("the bridge is not
     established as a whole"), false beside a confirmatory pass, is gone.
   - The contribution list says "each of the following", so no count changes with the outcome.
   - Branch-free contributions keep the paper citable on its worst framing, through the test,
     the grid, the protocol, the methodology and the release.
   - The one claim that needs a positive result, the gauge, is quarantined in its own marked
     paragraph, and it needs more than the grid: a held-out confirmation on two datasets chosen
     and predicted in advance. *Why:* the 24 cells both suggested the reading and tested it, and a
     gauge is a claim about cells nobody has run yet.

6. **The citations are few and chosen.** An introduction is not a related-work section. Four
   negative results from four domains show the problem is general. Two pre-JEPA ImageNet papers
   show the question is old, which pre-empts "this is a JEPA-specific worry". One or two citations
   per tool class (metrics, transferability, domain-fit accounts, pre-training-time scores) show
   why no existing tool answers the question. Each methodological requirement in the second
   paragraph carries the paper that showed what goes wrong without it.

7. **Facts and placeholders are kept apart.** Some numbers are already on record, so they are
   stated plainly: design facts, dates, the hardware, the CPU cost of μ, the P0 saturation count,
   the within-domain agreement of |U| and f, and the dimension fact. Anything the grid produces
   is a `[[TBD]]`, including the total GPU-hours, because the grid is still running. No interim
   number appears, because quoting one would anchor the M7 text to a reading the protocol says is
   powerless.

8. **Figure 1 carries the credibility argument visually.** The timeline puts the freeze (18
   November) before the first GPU training run (19 November), and amendment 1 before the first
   grid run (20 November). At this scale, a reader's first question is "was this decided before
   the data?", and the figure answers it before the methods section does.

9. **The outcome sentences changed on 2026-11-30, before any result** (wave 3; review r2 F1, F2,
   F3, X1, O1, O2, W2 and W4; the coordinator's corrections on H3's statistic and on the dimension
   fact). The change is a framing change only: the verdict rules are frozen. The reviser read no
   interim report and no result value.
