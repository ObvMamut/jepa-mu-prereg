# Draft — §1 Introduction

**Status.** Drafted 2026-11-30, while phase P4 of the training grid is running. **The verdicts of
H1–H5 are not known, and nothing below reports one.** No benefit estimate, correlation or sign
from the grid appears in this draft, including from the read-only interim reports
(`results/interim/`), which stay powerless. Every number that will come from the final results
is a placeholder `[[TBD: …]]`. The one paragraph that has to depend on the outcome is written in
alternatives, each marked with the branch of `docs/paper/outline.md` §4 it belongs to
(`<!-- B1 -->`, `<!-- B2 -->`, `<!-- B3–B7 -->`, the last with one sub-sentence per branch).
Contribution 6 is marked B1-only. At writing time (M7) keep the realised branch's text and
delete the rest and the markers. Branches can co-occur (B5 with any other, B7 with H1 passing),
so the B5 and B7 sub-sentences can join another alternative. Every other sentence is meant to
stay true under all seven branches.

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
and 2610.02344 is still v1. Each use was checked against the fetched abstract. All but one ID are in `review-r1.md` §1. The exception is 2609.35473 (†),
cited here from its fetched abstract. The full-text read that gate 4 left open was done on 2026-11-30 (`related-work-addendum-2026-11-30.md`). It confirms this use: the paper's statistic is read from trained encoders, it predicts CER rather than benefit over scratch, and its "benefit" means the choice of pretraining data.

---

## 1. Introduction

Joint-embedding predictive architectures (JEPAs) learn by predicting, in representation space,
the embedding of a masked part of an input from the embedding of the visible rest
[arXiv:2301.08243, `assran2023self`]. Needing no hand-crafted augmentations, the recipe has been
carried from images to most other modalities with few changes: to audio spectrograms
[arXiv:2311.15830, `fei2023jepa`], to time series [arXiv:2509.25449, `ennadir2025joint`] and to
tabular data [arXiv:2410.05016, `thimonier2024t`]. A single arXiv query for the term returned 63
submissions between 2 and 20 November 2026 (Appendix A). There is no established way to know in
advance whether a transplant will pay off, and a 2026 series of careful studies finds that often
it does not. Across nine backbones and eleven time-series forecasting benchmarks, one JEPA
instantiation gave consistent gains for some backbones and consistent losses for others, even on
the same dataset [arXiv:2609.31680, `feng2026joint`]. On a tabular foundation-model
prior, a stabilised JEPA term trailed plain value prediction across 147 datasets
[arXiv:2609.25541, `jeon2026jepa`]. On longitudinal health records, three JEPA formulations
trained stably, without collapse, and still underperformed masked language modelling
[arXiv:2610.29528, `gupta2026joint`]. In lung ultrasound, V-JEPA was among the strongest
objectives in distribution and fell to near chance on an independently acquired dataset
[arXiv:2609.16551, `heidari2026pretext`]. The question is older than JEPA: on COCO, detectors
trained from random initialisation caught up with ImageNet-pretrained ones given long enough
[arXiv:1811.08883†], and with all the labels pretraining hurt [arXiv:2006.06882†]. Whether
pretraining helps is a property of a pairing of data and recipe, not of the method.

A practitioner who wants to know whether pretraining will help their data and their backbone
therefore has one option: spend the compute and find out. For the answer to be trustworthy, that
takes more than one pretraining run. It takes a scratch baseline of the same architecture under
the same tuning budget, since unmatched comparisons have overstated progress before
[arXiv:2003.08505, `musgrave2020metric`]. It takes a stopping rule that favours neither arm
[arXiv:2609.25541, `jeon2026jepa`], several seeds
[arXiv:2109.08203, `picard2021torchmanualseed3407`] and a readout fixed in advance
[arXiv:2610.32067, `jeon2026controlled`]. And all of it must be repeated for every candidate
backbone, because the benefit can depend on the backbone. At the scale of most transplant studies,
where pretraining costs hours on one GPU, the expense lies in this controlled comparison, not in
the pretraining run. Here, answering it for 24 dataset–backbone pairs took
[[TBD: GPU-hours spent on the grid phases P2–P7]] GPU-hours. Existing tools do not remove the
cost. Label-free quality metrics such as effective rank [arXiv:2210.02885, `garrido2022rankme`]
need a trained model, and across 260 vision models the reliability of every such metric depended
on architecture and training objective [arXiv:2608.23182, `arputharaj2026comparative`].
Transferability estimators such as LEEP [arXiv:2002.12462†] and LogME [arXiv:2102.11005†] rank
checkpoints that already exist, not models that have yet to be pretrained. The accounts of domain
fit proposed so far are empirical, confined to one application area, and mostly choose between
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
own grid. We call this use of μ a *pre-flight gauge*: a reading taken on the ground that says
whether the flight is worth attempting.

The theory's own evidence marks where the bridge might fail. Drive-vs-Decay was validated as an
account of early collapse. It confirms its predicted phase boundary across more than 800
Tabular-JEPA configurations, and it claims the quantitative link between the initialisation-time
count and effective rank on tabular data only. For images it calls the initialisation-time
quantity null, and it measures its mediating variable after the predictor has equilibrated. A
pre-flight gauge cannot wait for equilibration, so we evaluate μ at initialisation in every
domain, including the image-like token grid of our audio cells. We also
ask the theory to predict an outcome it was never validated against: not effective rank, but the
frozen-probe benefit of pretraining over matched training from scratch. Two further limits are
structural. First, a factorised score can carry backbone and dataset main effects but no
backbone × dataset interaction, so a benefit grid dominated by interactions would defeat it for a
reason the theory itself makes precise. Second, at our pinned initialisation the count is close
to saturation in 10 of the 24 grid cells: nearly every mode pair there is unstable. We found this
before the freeze, and we disclosed it rather than tune the initialisation away. A failure of μ
on our grid is therefore evidence about the theory's extension and about our estimator. It is
not a refutation of the theory in its home regime, and the design is built to tell these
readings apart.

The test is pre-registered, falsifiable and cheap (Figure 1). The grid crosses three backbone
families with eight datasets in three domains, for 24 cells. The families are a Transformer, a
convolutional network and an MLP-Mixer, each a complete pinned recipe of 4–6M parameters. The
datasets are FordA, ElectricDevices and PenDigits (time-series classification), SpeechCommands
and AudioMNIST (audio), and Adult, Helena and Jannis (tabular); CIFAR-100 is a reference cell
outside the grid. In each cell, an EMA-teacher JEPA of the I-JEPA class is compared with the same
encoder trained from scratch on the labels. The scratch arm's compute is capped at the JEPA arm's,
both arms use a validation-plateau stopping rule and the same tuning budget, and the same frozen
linear probe reads both at a fixed layer. There are 3 pretraining seeds, 5 scratch seeds and
3 probe seeds per cell, and none is dropped. Five hypotheses carry thresholds fixed in advance.
The two confirmatory ones ask whether μ ranks the benefit within each domain (H1), and whether the cells
μ places in a domain's upper half are the ones whose benefit is positive (H2). The secondary ones
test the factorisation (H3), the chain μ → realised early rank → benefit link by link (H4), and
μ's value over trivial statistics, its own two halves and a one-epoch training diagnostic, the
competitor that tests "before any training" (H5). The predictions were filed first. μ was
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
chosen, and the study used [[TBD: total GPU-hours, P1 included]] of it, over
[[TBD: number of training runs]] training runs.

Because the predictions came first, every outcome is informative, and the claims each outcome
would allow were written down before any training (§6). A pass would extend the theory to new
substrates and a new target. A failure of the first link, μ → realised early rank, in some
domain would be a scoping result: the initialisation-time estimator or the theory does not
transport there, and the design cannot say which. If the first link holds and the second fails,
early stability is μ-predictable but not what decides transplant benefit, which rules it out as
the mechanism behind the backbone effects in our grid. A grid dominated by interactions would
rule out factorised accounts of those effects. The study can also end without a verdict on sign:
if fewer than 12 of the 24 cells are sign-resolvable, or fewer than two domains can be scored,
H2 is declared underpowered and reported as such. Throughout, "benefit" means
frozen-linear-probe benefit. We make no claim about fine-tuning, about teacher-free JEPA
objectives such as SIGReg [arXiv:2511.08544, `balestriero2025lejepa`], or about scales where
pretraining costs weeks. At the scale tested, the decision a gauge could change is the choice of
backbone, not whether a pretraining run can be skipped. The realised outcome is the following.

<!-- B1 -->
> μ passed both confirmatory tests and the test of incremental value. It ranked benefit within
> domains, with a pooled within-domain estimate of [[TBD: ρ̂ (95% CI)]] and a within-domain
> Spearman of at least +0.5 in [[TBD: k]] of 3 domains. Its frozen per-domain thresholds
> predicted the sign of benefit at a balanced accuracy of [[TBD: per scored domain, with CIs]].
> It beat every trivial control, and the one-epoch diagnostic, by the pre-registered margin, and
> both links of the mediator chain held [[TBD: per domain]]. [[TBD: H3 verdict, reported
> alongside; under B5 add the B5 sentence below.]]

<!-- B2 -->
> μ ranked benefit within domains [[TBD: pooled ρ̂ (95% CI); k of 3 domains]] and predicted its
> sign [[TBD: balanced accuracy per scored domain]] as pre-registered, but a one-epoch training
> diagnostic did as well [[TBD: Δρ against C6, one-sided 90% CI]]. Early collapse dynamics predict
> transplant benefit. The a-priori theory adds nothing measurable over one epoch of training, so
> we do not claim a gauge that works before any training.

<!-- B3–B7 -->
> The bridge is not established as a whole. The pre-registered verdicts are H1
> [[TBD: verdict]], H2 [[TBD: verdict]], H3 [[TBD: verdict]], H4 [[TBD: verdict per link and
> domain]] and H5 [[TBD: verdict]]. Keep the sentence of each branch below that applies (more
> than one can), and delete the rest.
> <!-- B3 --> The first link failed in [[TBD: domains]]: there, μ at initialisation does not rank
> the realised early collapse, so the theory or our estimator does not transport there.
> <!-- B4 --> The first link held in every domain and the second failed: early stability is
> μ-predictable off-domain, but it is not what decides transplant benefit.
> <!-- B5 --> Interactions carry [[TBD: share (CI)]] of the grid's non-seed variance, more than the
> main effects combined, which a factorised μ cannot express.
> <!-- B6 --> μ predicts in [[TBD: domains]] and is noise-limited in [[TBD: domain]].
> <!-- B7 --> H2 is underpowered: [[TBD: n]] of 24 cells are sign-resolvable and
> [[TBD: m]] domains are scored.

We make five contributions, and each stands whatever the verdicts are.

1. **A pre-registered test of Drive-vs-Decay outside the regime in which it was validated.** The
   test covers three new domains and a new target, the benefit of pretraining over matched
   training from scratch, and to our knowledge it is the first such test. A three-link mediator
   chain, logged for every pretraining run, reports a verdict per link and per domain under rules
   fixed in advance (§5). A failure therefore says which link broke, and where.
2. **A controlled benefit grid across domains.** The grid has 24 cells with matched arms, every
   seed, random-initialisation floors, and kNN and attentive-probe readings beside the linear
   probe. Controlled pretrain-versus-scratch grids exist within one domain
   [arXiv:2610.32067, `jeon2026controlled`]. To our knowledge, ours is the first that spans
   several domains and filed its predictions before any training.
3. **A pre-registration protocol for a computed predictor.** Pre-registration has been argued
   for in machine learning [arXiv:2311.18807†; arXiv:2103.06944†] and practised in small JEPA
   studies [arXiv:2611.05577]. We register the predictions themselves, as canonical files a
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

<!-- B1 only: add item 6 and change "five" to "six"; delete under every other branch. -->
> 6. **A pre-flight gauge for small-scale transplants.** Within the domains and scale tested, μ is
>    a zero-GPU go/no-go reading for choosing a backbone, filed before training and confirmed
>    under pre-registration.

Section 2 positions the study, Section 3 restates the μ theory, and Section 4 gives the
pre-registered design. Section 5 reports the grid first, because every later analysis indexes
into it, then H1, H2, H4, H3 and H5; the mediator chain comes directly after the confirmatory
hypotheses because it is what interprets a failure of either. Section 6 reads the realised
outcome against the claims allowed in advance, Section 7 states the threats to validity, drafted
before any result existed, and Section 8 concludes. Appendix A reproduces the pre-registration
with its hashes, timestamps and amendment; Appendices B–D hold per-cell tables, sensitivity
analyses and reproduction details.

### Figure 1 (draft schematic; the typeset figure is drawn at M7)

```mermaid
flowchart TB
    accTitle: Figure 1 draft, the design and its timeline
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
        T3 --> T4["P2–P7: grid and probes<br/>2026-11-20 → [[TBD: end date]]"]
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

---

## Why this framing (note for the reader; not paper text)

1. **The problem comes first, the theory second.** Theorists and practitioners both feel one
   pain: they cannot tell in advance whether pretraining will help. Opening with it gives both
   readers a reason to continue. The binding headline (decision-memo change 8) still governs what
   the paper claims. The first contribution is the external-validity test, and the gauge survives
   only as a B1-only corollary (item 6). The gauge is introduced as a hypothesis ("this paper
   tests whether"), never as a finding, so the opening reads the same under every branch.

2. **The cost argument is about the controlled comparison, not one run.** The task brief put the
   problem as "spending compute to find out is expensive". At hours-scale a single pretraining run
   is cheap, and the project's own threats section says the gauge must never be sold as compute
   savings (outline §7 item 1; `research-question.md` §2.4). So the draft puts the expense where
   it really lies. A trustworthy answer needs matched arms, tuning parity, a fair stopping rule,
   seeds and a fixed readout, all repeated per backbone. The study's own GPU-hours become the
   evidence for that cost. The decision a gauge changes is then backbone selection, which is
   exactly what the binding scope allows.

3. **The weaknesses are stated in the introduction, before any result.** The init-time scope risk
   (07 D9), the factorisation limit and the saturation of 10 of 24 cells all appear in the fourth
   paragraph. A reviewer who finds a weakness the authors hid stops trusting the paper. One who
   finds it already stated reads the null branches as designed outcomes, not excuses. In a
   pre-registered paper this matters twice over: an admission made before the results cannot
   have been fitted to them.

4. **Every "first" is scoped, and two absolute claims were left out on purpose.** The outline and
   the abstract call Drive-vs-Decay "the field's only quantitative JEPA dynamics theory". Our own
   related-work section cites a deep-linear JEPA dynamics analysis (arXiv:2407.03475, fetched
   2026-11-30: "How JEPA Avoids Noisy Features…"), so "only" would be refuted by our own
   bibliography. The project documents also say "no predictive theory of domain fit exists", but
   arXiv:2603.22649 and arXiv:2609.35473 both propose domain-fit accounts. The draft therefore
   describes what those accounts do and do not do. "To our knowledge" marks every priority claim,
   and each of those claims rests on the gate-4 scoop sweep, which must be re-run at submission.

5. **One paragraph branches; the five contributions do not.** If alternatives were spread
   through the text, the M7 edit would invite drift toward whatever the results flatter, which is
   what the narrative pre-registration (outline §0, §4) exists to prevent. Branch-free
   contributions keep the paper citable on its worst branch, through the test, the grid, the
   protocol, the methodology and the release. The one claim that needs a positive result, the
   gauge, is quarantined as the B1-only item 6.

6. **The citations are few and chosen.** An introduction is not a related-work section. Four
   negative results from four domains show the problem is general. Two pre-JEPA ImageNet papers
   show the question is old, which pre-empts "this is a JEPA-specific worry". One or two citations
   per tool class (metrics, transferability, domain-fit accounts, pre-training-time scores) show
   why no existing tool answers the question. Each methodological requirement in the second
   paragraph carries the paper that showed what goes wrong without it.

7. **Facts and placeholders are kept apart.** Design facts, dates, the hardware, the CPU cost of
   μ and the P0 saturation count are already on record, so they are stated plainly. Anything the
   grid produces is a `[[TBD]]`, including the total GPU-hours, because the grid is still
   running. No interim number appears, because quoting one would anchor the M7 text to a reading
   the protocol says is powerless.

8. **Figure 1 carries the credibility argument visually.** The timeline puts the freeze (18
   November) before the first GPU training run (19 November), and amendment 1 before the first
   grid run (20 November). At this scale, a reader's first question is "was this decided before
   the data?", and the figure answers it before the methods section does.
