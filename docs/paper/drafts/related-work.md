# Draft — §2 Related work

**Status.** Assembled at M7 on 2026-12-06 from the pre-result draft pushed at `6c99ac8`, for the
framing the decision tree resolved to (B6 as the headline, B7, B3 in all three domains, and B5;
results template §11). The section positions the study and reports no result of ours, so it
carries no branch blocks and none was kept or dropped. Its last placeholder, the section of
arXiv:2609.32481 that reports the GPU-type difference (§2.5), is filled from the paper's full
text (arXiv HTML of v1), fetched and read on 2026-12-06: §4, the experimental setup's "Images"
paragraph ("up to 4 points differently on H100 and RTX 5090"), and Appendix N ("Hardware"). Three bare control labels now read "control C2" and "control C6". The M7 report
lists every change: `.superpowers/sdd/2026-11-19-phase3-grid-stack/task-M7-METH-report.md`.

*History.* Drafted 2026-11-18, before the gate-1 freeze, when μ had not been computed on any
real dataset and no training run had taken place. Revised 2026-11-30 (next paragraph). Its
first placeholder, the freeze details in §2.6, was filled from Methods §4.7.6.

**Revision of 2026-11-30.** This revision weighs the literature addendum of that date
(`related-work-addendum-2026-11-30.md`) item by item and integrates the items that sharpen the
positioning. It also rewrites the §2.6 claim that pre-registration is rarely discussed in machine
learning, which is no longer true, and updates the positioning summary to match the introduction
draft. The grid is in phase P4. No grid result, interim number or sign appears here, and
every added sentence is meant to hold under all outcome branches of `outline.md` §4. The drafting
report for this revision records which addendum items were taken, which were dropped, and why.
One superlative was also removed: §2.2 no longer calls 2609.31680 "the largest cross-architecture
study to date", because no search we ran supports that claim. A second revision the same day
applies referee review r2 (`review-r2.md`, items O3, O4, O6–O12, O15 and X7). Each changed
sentence about a cited paper was re-checked against its abstract, fetched from the arXiv Atom API
on 2026-11-30 at 10:32Z; where a sentence rests on the full text instead, the survey's full-text
read is named.

**How this section maps onto the outline.** The outline (§3.1, row 2) asks for five
positioning moves: (a) the theory camp and what Drive-vs-Decay validated in its own regime;
(b) the transplant negatives; (c) pre-training-time scores, with 2609.32481 as precedent;
(d) transferability estimation, one paragraph to prevent the "this is just TE" misreading; and
(e) controlled benefit grids, against which our subsidiary claim is scoped. Six subsections
carry them. §2.1 (the JEPA lineage) and §2.3 (collapse and dynamics theory) carry (a); §2.2
(JEPA outside vision) carries (b); §2.4 (predicting SSL success) carries (c) and (d); §2.5
(small-compute methodology) carries (e); §2.6 covers pre-registration in ML, which the outline
assumes but does not list.

**Citation provenance.** Every arXiv ID below either appears in `research/literature/`, whose
entries were verified against the arXiv API when the survey was compiled, or was fetched from
the arXiv Atom API in this drafting session on 2026-11-18, with its title and abstract checked
against the use made of it here. Claims about a cited paper are limited to what its abstract,
or the survey's reading of its full text, states. BibTeX keys refer to
`research/literature/bibliography.bib`. The IDs verified in this session have no key yet and
are marked † on first use; they need entries before the paper is typeset.

*Additions of 2026-11-30.* Each ID added in the revision was re-fetched from the arXiv Atom API
on 2026-11-30, in one `id_list` request at 09:54Z, and each sentence about it was checked
against the fetched abstract. The exception is arXiv:2609.35473: sentences that name its
results table or an appendix rest on the addendum's full-text read of v2 (addendum §1), re-checked
against the v2 HTML on 2026-11-30 (B4 report), not on the abstract. The added IDs are marked † on first use, like the 2026-11-18 ones. They also carry
a new key of the bib file's `<firstauthor><year><word>` form, which is not yet in
`bibliography.bib`: `ren2026content` (2611.35007), `garridomunoz2026handwritten` (2609.35473),
`ill2026slices` (2611.18868), `alvarezcasado2026phenomenon` (2609.32928), `sun2026sadl`
(2611.21596), `korchinski2026learn` (2605.27734), `balestriero2024learning` (2402.11337),
`panchavati2026laya` (2603.16281), `relvas2026much` (2611.18914) and `chen2026patching`
(2611.04338). The "to our knowledge" claim of §2.5 and the pre-registration count of §2.6
rest on arXiv searches run the same day; both are given in footnotes.

*Addition of 2026-12-01.* arXiv:2611.02802 (v1, `sprangers2026synforecast`) was re-fetched from
the arXiv Atom API on 2026-12-01 at 09:42Z (laptop clock). The two §2.5 sentences that report
its results were checked against the fetched abstract. The sentence after them, which contrasts
it with this study's design, is ours. It is marked † like the other additions. It surfaced in
the 2026-11-30 grid-claim search, and the integration report judged it close in kind to H2 and
single-domain, a paper a reviewer may raise
(`reports/2026-11-30-related-work-integration-report.md`, items at l. 96 and 115).

*Additions of 2026-12-03.* Two adjacent papers from the 2026-12-02 gate-day scoop sweep, which the
user ruled go to related work (gate ledger Entry 19), are added: arXiv:2611.39709 (§2.5) and
arXiv:2611.40608 (§2.2). Both were fetched from the arXiv Atom API on 2026-12-03 at 09:49Z, in
one `id_list` request (`reports/2026-12-03-rw-r4-verify.xml`), and each sentence about them was
checked against the fetched abstract. Both are marked † on first use and have entries in
`references.bib` (`surazhsky2026persistence`, `zhang2026supplychain`). The §2.6 count was
re-taken the same day (see its footnote).

---

## 2. Related work

### 2.1 The JEPA lineage, and the recipe class this study tests

Joint-embedding predictive architectures learn by predicting, in representation space, the
embedding of a masked target from the embedding of a visible context. I-JEPA established the
recipe for images: a context encoder, an exponential-moving-average (EMA) target encoder with
a stop-gradient, and a narrow transformer predictor. It reported that predicting
representations of masked blocks beats pixel reconstruction on ImageNet linear probes, without
hand-crafted view augmentations [arXiv:2301.08243, `assran2023self`]. V-JEPA extended feature
prediction to video, with no pixels, negatives or pretrained encoders [arXiv:2404.08471].
V-JEPA 2 scaled it to more than a million hours of video, with action anticipation and
zero-shot robot planning [arXiv:2506.09985]. Since 2025 a second recipe has developed beside
the EMA teacher. LeJEPA replaces stop-gradient and teacher with SIGReg, a regulariser that
pushes embeddings toward an isotropic Gaussian, which it argues is the distribution that
minimises downstream risk [arXiv:2511.08544, `balestriero2025lejepa`]. LeWorldModel builds a
roughly 15M-parameter end-to-end JEPA world model on SIGReg, trained on one GPU in a few hours
[arXiv:2603.19312, `maes2026leworldmodel`]. EB-JEPA packages image, video and
action-conditioned JEPAs as single-GPU examples [arXiv:2602.03604, `terver2026lightweight`].

We deliberately test the older recipe class: masked-latent prediction with an EMA teacher and
a separate predictor. Our three backbones are implemented against the EB-JEPA stack. The
reason is not preference but scope. The stability theory whose predictions we test is derived
for exactly this class (§2.3). A SIGReg objective changes the anti-collapse mechanism that the
theory linearises, so testing μ under SIGReg would mix the question "does the theory
transport across domains?" with "does it transport across objectives?". The cost is real. The
recipe most practitioners at our compute scale now reach for is the SIGReg one. Much of the
2026 critique literature targets it, and our results will say nothing directly about it. Nor is
the choice of anti-collapse mechanism neutral. A recent world-model study found that a
stop-gradient target and a distributional regulariser, the common ways to prevent collapse,
both often gave poor latent geometry. Its own regulariser, SVReg, imposes a variance floor on
random projections and learned a smooth map of the agent's state. But it could discard slowly
changing, hard-to-predict factors, such as the pose of a manipulated object, that stop-gradient
variants tended to keep [arXiv:2611.35007†, `ren2026content`]. What a JEPA retains depends on
how it avoids collapse, so a result for one mechanism need not carry over to another.

### 2.2 JEPA outside vision, and where pretraining stops paying

The question of when pretraining beats training from scratch is older than JEPA, and the answer
has long been conditional. On COCO detection, models trained from random initialisation
matched their ImageNet-pretrained counterparts once trained long enough; pretraining sped up
convergence but did not necessarily improve final accuracy [arXiv:1811.08883†]. A follow-up
found that stronger augmentation and more labelled data diminish the value of pretraining:
on COCO it helped with one fifth of the labels and hurt with all of them
[arXiv:2006.06882†]. Across 16 networks and 12 image classification datasets, ImageNet
accuracy correlated strongly with transfer accuracy, whether the networks were used as fixed
feature extractors or fine-tuned. Yet on two small fine-grained datasets, pretraining on
ImageNet gave minimal benefit [arXiv:1805.08974†]. A 40-task evaluation of 13 self-supervised models found that no single
method dominated [arXiv:2011.13377†]. Pretraining on the target data alone can match ImageNet
pretraining, and masked autoencoders are more robust than joint-embedding methods to the type
and size of the pretraining data [arXiv:2112.10740, `elnouby2021large`]. In language, a second
phase of in-domain pretraining helped across four domains [arXiv:2004.10964†]. Our study
inherits this framing. We take as a working hypothesis that whether pretraining helps is a
property of a (data, recipe) pair, not of the method alone, and the open problem is to predict
it. The results above show that the benefit varies; they do not show that the method plays no
part.

JEPA has since been transplanted to most modalities, usually by porting the I-JEPA recipe with
small changes. In audio, A-JEPA applies it to spectrogram patches and reports state-of-the-art
results on several audio and speech classification tasks, against models with externally
supervised pretraining [arXiv:2311.15830, `fei2023jepa`]. Audio-JEPA, a near-verbatim I-JEPA
port, reports performance comparable to wav2vec 2.0 and data2vec on X-ARES with under a fifth of
their training data [arXiv:2507.02915, `tuncay2025audio`]. A systematic ablation of design choices exists for general audio
[arXiv:2405.08679, `riou2024investigating`]. A-JEPA's own motivation concedes that the vanilla
mask transplant does not make the task hard enough on spectrograms. In time series, a minimal
patch-mask-predict JEPA gives competitive classification and forecasting
[arXiv:2509.25449, `ennadir2025joint`]. A causal next-latent objective with SIGReg transfers
across signal families [arXiv:2607.00958, `chemeris2026lenepa`]. One encoder pretrained across
heterogeneous industrial domains improves on random initialisation under leave-one-domain-out
transfer [arXiv:2611.02489, `rico2026cross`]. A JEPA-style predictive world model pretrained on
operational supply-chain datasets and simulators, with the data of its three downstream decisions
excluded from pretraining, is reported to beat a conventional baseline on each decision
[arXiv:2611.40608†, `zhang2026supplychain`]. That is a measured gain over a conventional baseline
in one domain. Its abstract does not say the baseline is an un-pretrained (scratch) arm, and it
states no prediction of the gain. In tabular data, T-JEPA predicts the latent of
one feature subset from another and so needs no augmentations, which tabular data famously
lacks [arXiv:2410.05016, `thimonier2024t`]. Our tabular mask follows it.

The negative results matter more to us than the positive ones, because they are what makes
the benefit vary. On time-series forecasting, a cross-architecture study applied one JEPA
instantiation to nine backbones on eleven benchmarks. It found consistent
gains for some backbones and consistent degradation for others, even on the same dataset
[arXiv:2609.31680, `feng2026joint`]. Our backbone families are designed to probe this puzzle. If
benefit is backbone-dependent, a useful predictor must have a backbone-aware term, and μ's
predictor-side factor is one. On a TabPFN-style tabular foundation-model prior, a stabilised
JEPA term survived training but trailed plain value prediction across 147 real datasets, at
32:70 wins to losses on classification and 8:24 on regression, in one run per arm
[arXiv:2609.25541, `jeon2026jepa`]. On longitudinal electronic health records, three JEPA
formulations trained stably, without collapse, yet underperformed masked language modelling
[arXiv:2610.29528, `gupta2026joint`]. That is a warning that "no collapse" does not mean
"benefit", and it is the gap a collapse theory must cross to be useful here. In lung
ultrasound, with encoders pretrained on one corpus, V-JEPA was level with VideoMAE on the POCUS
benchmark under linear probing (65.4 ± 11.7 against 66.5 ± 13.1 balanced accuracy), but fell to
near chance on an independently acquired dataset where MoCo was best
[arXiv:2609.16551, `heidari2026pretext`]. On sparse ICU time series, a benchmark fixed the
inputs, the encoder, patient-level splits and two adaptation protocols, over five matched seeds.
Masked autoencoding led JEPA and contrastive learning in mean AUPRC in all nine frozen
classification comparisons. Rankings depended on the adaptation protocol, on the comparator set,
and on whether the probe loss matched the metric [arXiv:2611.18868†, `ill2026slices`]. In
contactless cardiorespiratory sensing, JEPA pretraining improved label efficiency over matched
supervised training on one dataset, with an interval that excludes zero. On two wrist-only
protocols of another dataset it did not establish an advantage
[arXiv:2609.32928†, `alvarezcasado2026phenomenon`]. In CT, JEPA's point
prediction pulls sporadic pathology toward the conditional mean while preserving predictable
anatomy [arXiv:2610.13237]. In medical imaging, a matched comparison proposed that the spatial
organisation of the signal predicts whether JEPA or view-invariant joint embedding wins
[arXiv:2603.22649]. The strongest recent pro-latent datapoint, EchoJEPA, fits that rule: latent
prediction wins where the nuisance is high-entropy and irrelevant to the task
[arXiv:2602.02603]. Handwriting recognition is the mirror case. There, an analysis of pixel
variance places the discriminative signal in the high-variance directions. A matched comparison
of six methods on six benchmarks, with full labels and encoders pretrained on the real
handwriting, found masked autoencoding (MAE), the best of the two pixel-reconstruction methods,
ahead of every JEPA-style and contrastive method on every benchmark under both frozen probes
[arXiv:2609.35473†, `garridomunoz2026handwritten`]. The other pixel method, SimMIM, is not: on
Parzival, under the BiLSTM-CTC probe, V-JEPA 2 beats it. The same study also reports a full recognition pipeline, which adds
a language-model decoder. In its results table, after full fine-tuning, both JEPA variants end
with a higher mean character error rate than the same backbone trained through that pipeline
with no self-supervised stage (V-JEPA 2 9.5% and I-JEPA 12.5%, against 5.7%). Three of the other
four methods also end above it, and only masked autoencoding ends below. The table prints a
single no-SSL figure without naming its decoder configuration; the encoder-frozen figures implied
by the table's superscripts rank the same way against it. This is our reading of a single-seed
table, and the paper draws no conclusion from that row.

Two readings of this literature compete. On the first, the benefit depends on what the mask
leaves predictable in each dataset, which is a data-side quantity that a theory could compute.
On the second, it depends on uncontrolled details of each study, such as probes, budgets, tuning
and splits, and no data statistic will predict it. Most transplant papers compare one JEPA
against one baseline on one domain, under the authors' own protocol, so they cannot separate the
two readings. Our grid holds the protocol fixed across three domains and three backbone
families, so the variation it shows does not come from differences of protocol between studies.
The variance decomposition (H3) says how much of that variation is systematic, and μ is one
pre-registered candidate for explaining it. A failure of μ would be evidence against μ, or
against its initialisation-time estimate, not evidence for the second reading, and it would say
nothing about data statistics that our controls do not sample.

### 2.3 Collapse and training-dynamics theory

The theory we test descends from the analysis of non-contrastive self-supervised learning.
BYOL showed that an online network predicting an EMA target's representation learns strong
features without negative pairs [arXiv:2006.07733]. SimSiam showed that a stop-gradient alone
prevents collapse, with no negatives, large batches or momentum encoder [arXiv:2011.10566].
The linear analysis of these methods, DirectPred, found that the predictor's eigenspace aligns
with that of the input correlation matrix. It showed that a predictor set in closed form from
input statistics works as well as a trained one [arXiv:2102.06810]. This is the closest
ancestor of μ's central move, which is to read collapse off a product of a data-moment spectrum
and a predictor spectrum. Later work identified dimensional collapse, where embeddings span a
low-dimensional subspace, in contrastive methods too [arXiv:2110.09348]. It explained how a
trainable prediction head avoids collapse [arXiv:2205.06226]. It showed that SimSiam collapses
partially when the model is small relative to the dataset, and that a collapse metric can
forecast downstream performance without labels [arXiv:2209.15007, `li2022understanding`]. And
it gave a tractable loss-landscape account in which dimensional collapse can sometimes be
beneficial [arXiv:2210.00638]. VICReg excluded collapse explicitly with variance and covariance
penalties [arXiv:2105.04906]. For JEPAs, a deep-linear analysis found self-distillation
implicitly biased toward high-influence features, where reconstruction favours high-variance
ones [arXiv:2407.03475]. C-JEPA argued that I-JEPA's EMA does not fully prevent collapse and
imported VICReg's terms [arXiv:2410.19560]. A spectral regulariser on the backbone, rather
than after a projector, targets the low effective rank that persists otherwise
[arXiv:2609.35288, `demirel2026jepa`]. One recent account traces JEPA collapse to the state at
initialisation: from the start of training, the encoder's representation is dominated by a
component shared across inputs. A batch-normalised projector removes that component, so a
regulariser placed after the projector cannot correct it, and the differences between
representations shrink until they collapse. In LeWorldModel and INTACT experiments,
constraining the encoder directly lowered the collapse rate over ten seeds from 50% to 0%.
After one epoch, encoder effective rank was 3.4 to 6.4 times the baseline's
[arXiv:2611.21596†, `sun2026sadl`]. The paper proposes a loss, not a predictor, and its
mechanism concerns regularisers placed after a projector, not the EMA teacher we test. It does,
however, read effective rank after one epoch, the horizon of our control C6. Collapse on
transplant also occurs in our recipe class. When I-JEPA and V-JEPA 2 were adapted to
handwriting lines, read as one-dimensional sequences of vertical patches, both collapsed early
in training unless their EMA targets were instance-normalised per patch
[arXiv:2609.35473, `garridomunoz2026handwritten`, Appendix B.3]. Our time-series cells are also
one-dimensional patch sequences fed to EMA-teacher JEPAs.

Drive-vs-Decay [arXiv:2610.02344, `costa2026drive`] unifies the anti-collapse heuristics in a
single early-training account, which our §3 restates. It linearises the coupled JEPA gradient
flow around the collapsed fixed point. Each mode then has a stability ratio μ, the drive the
mask leaves across the visible–masked boundary divided by the decay toward the constant
solution. A mode escapes collapse when μ exceeds 1. Under spectral decoupling, μ factorises
into a data-side term and a predictor-side term, and predictor scale, mask ratio and EMA are
presented as mechanisms that shift it. We restate its evidence to mark the edge of its
validated regime. In-regime, the paper confirms a phase boundary across more than 800
Tabular-JEPA configurations. On its tabular grid it reports Spearman correlations between the
eigenvector-paired unstable count and effective rank of +0.766, +0.897 and +0.574 on aloi,
helena and jannis. It introduces an identity-biased predictor that improves I-JEPA on CIFAR,
STL-10 and ImageNet, all on one A100. Its own limitations section is explicit that the image
extension is "an empirical prediction whose mediating variable is measured after predictor
equilibration, not at initialisation". It states that the initialisation-time quantity is
"null on images", that no μ estimator is claimed to mediate the accuracy gain, and that "the
quantitative relation between the initialisation-time budget and the effective rank is claimed
on tabular data only". The survey's reading adds that the analysis is linearised and
early-training only, that decoupling is approximate, and that interaction with SIGReg-style
regularisers is not addressed.

Our study therefore differs from Drive-vs-Decay in three ways, and each one weakens what a
positive result could claim. First, we evaluate μ at initialisation in every domain: on images,
where the source paper disclaims that quantity, and on an image-like audio token grid, where we
take the disclaimer to apply by analogy (Methods §3.4). Second, the target changes from effective rank, a mediator, to
frozen-probe benefit over matched from-scratch training, an outcome the theory was never
validated against. Third, our estimator departs from the released code in ten recorded ways,
listed in Methods §4.7.5. A failure on our grid is therefore evidence about the theory's
extension and about our estimator, which the design cannot separate; it is not a refutation of
the theory in its own regime. The mediator chain (H4) can say which link failed, not why.
A theory that does quantify the benefit of latent prediction exists, but for a synthetic family
of data. For strings generated by a probabilistic context-free grammar whose hidden tree has
depth L, supervised or token-level self-supervised learning needs a number of samples
exponential in L to recover the tree. Latent prediction needs a number constant in L, up to
logarithmic factors [arXiv:2605.27734†, `korchinski2026learn`]. That result quantifies the
benefit for one family of data. It gives no quantity to compute on a given dataset before
training, which is what our question needs. To avoid a confusion of terms, the "unstable modes"
of a contemporaneous JEPA world-model paper are control-theoretic modes of the observed system,
which next-step prediction can collapse
[arXiv:2610.07540, `toso2026preserving`]. They are unrelated to μ's unstable set.

Three further accounts compete with μ for the data side. The first, mask recoverability, says
that what forces semantic features is the coarse-scale content the mask leaves unrecoverable
by a low-level prior. It predicts block-versus-strip-versus-random outcomes on ImageNet-100
and UCF101, and it shows that the random-versus-block gap nearly closes when the EMA target is frozen
[arXiv:2609.32481, `xie2026jepa`]. The second, Predictive Closure, characterises feature
selection at the level of sets: a feature that is unpredictable on its own survives if it is
predictively useful to others [arXiv:2610.27364]. The third locates the task signal in the
variance spectrum of the input. Learning by reconstruction spends a model's capacity on the
subspace that explains the pixel variance. On TinyImageNet, a supervised classifier given only
the bottom subspace, which holds 20% of the pixel variance, reached 55% test accuracy; one given
the top subspace, which holds 90%, reached 45% [arXiv:2402.11337†, `balestriero2024learning`].
On handwriting the relation inverts: the signal sits in the high-variance directions, and pixel
reconstruction is the objective that transfers best [arXiv:2609.35473,
`garridomunoz2026handwritten`]. An EEG foundation model built on LeJEPA starts from the same
argument. It hypothesises that reconstruction biases EEG representations toward high-variance
artifacts rather than task-relevant neural structure [arXiv:2603.16281†, `panchavati2026laya`].
This account is qualitative and decided one domain at a time, and the analyses behind it use
labels to locate the signal. None of the three is a predictor of pretrain-versus-scratch
benefit, and we do not test them. The first two are reasons why a single scalar computed from
second moments might miss what decides the benefit. The third bears on our design more
directly, because μ's data side is also built from second moments of the raw inputs. Our control
C2, a spectral-decay slope of the same raw-token data μ reads, tests the label-free part of that
objection, "it is just the spectrum". The part on which the account turns, where the label
signal sits within the spectrum, cannot be measured without labels, and no control in our frozen
design measures it.

### 2.4 Predicting SSL success: after training, at initialisation, and transferability

Methods for predicting whether self-supervised learning will succeed differ mainly in when they
run and what they predict. We place μ on both axes: it runs before training, and its target is
the benefit of pretraining over training from scratch. Earlier work already runs before
training, as this subsection shows. What separates μ from the work cited here is the pairing of
that timing with that target.

*After training: label-free quality metrics.* RankMe showed that the effective rank of
embeddings indicates downstream quality and can select hyperparameters without labels
[arXiv:2210.02885, `garrido2022rankme`]. LiDAR refined it with a discriminant-based rank
[arXiv:2312.04000]. Cluster quality and embedding entropy can monitor training, but only for
some methods [arXiv:2409.06612]. Intrinsic dimension of the last hidden layer predicts test
accuracy in supervised networks [arXiv:1905.12784†]. Estimated with a minimum spanning tree,
it correlates strongly with linear-probe accuracy of SSL representations
[arXiv:2606.03338, `mordacq2026idest`]. This class has met sharp criticism in 2026. Across 260
vision models, no label-free metric was universally reliable. Intrinsic dimension was the most
reliable, and spectral metrics were "generally not reliable" [arXiv:2608.23182,
`arputharaj2026comparative`]. Under degradation of a language model, centred effective rank
rose while held-out loss worsened, so a one-sided rank monitor can rate the worst checkpoint
the healthiest [arXiv:2610.09647, `wang2026rank`]. In a Graph-JEPA, linear probes and effective
rank both read healthy while retrieval recovered none of the instance information
[arXiv:2608.20516, `rabby2026graph`]. A known-answer test trained LeJEPA encoders on synthetic
images with known generating factors. In nine of ten seeds, factor readability fell abruptly
and stayed down, while the loss kept falling and most of eleven label-free signals kept
improving; checkpoint selection by those signals mostly chose checkpoints after the decline
[arXiv:2610.35766, `kakati2026improving`]. The handwriting study of §2.2 adds a statistic to
this class. It measures an encoder's alignment with the high-variance pixel subspace: linear
maps are fitted from high- and from low-variance projections of the input to the features of
the trained, frozen encoder, and the statistic is the gap between their R². Across six datasets,
this gap tracked character error rate within each of six self-supervised methods
[arXiv:2609.35473, `garridomunoz2026handwritten`]. It needs a trained encoder, so it belongs
here, and its target is an absolute error rate, not a benefit over training from scratch. The
study's arXiv abstract also calls pixel-grounded methods "the only family to benefit from pretraining
on real handwriting". In the full text, that benefit is the change from synthetic to real
pretraining data, not pretraining against none. This literature constrains us in
two ways. It is why effective rank appears in our design only as a mediator, read in both
directions and never as an endpoint. And it supplies our strongest trivial baselines. Our
control C3 is the IdEst estimator, chosen because the comparative study found intrinsic
dimension the most reliable. Control C2 is a spectral-decay slope of the raw data, with its fitting
range pinned in advance. Control C6, a one-epoch effective-rank slope, is the cheapest
post-initialisation competitor, and it is the one that tests our "before any training"
headline.

*At initialisation: pre-training-time and zero-cost scores.* A smaller class scores a
configuration before training. The direct precedent for our instrument class is mask
recoverability [arXiv:2609.32481, `xie2026jepa`]. It is computed before training on the CPU,
it predicts downstream outcomes from the mask and the data, and it was tested in 151
pretraining runs. Its scope is images and video (ImageNet-100 and UCF101), and its target is
linear-probe accuracy across mask geometries. Our target is the benefit of pretraining over training from scratch, across three
non-image domains. We cite it as precedent, not as a competitor. An earlier analysis of
reconstruction objectives asked a related question of the pretraining configuration itself. It
proved that some corruptions, such as masking, are beneficial for perception while others, such
as additive Gaussian noise, are not, and it gave first clues for detecting a noise strategy that
is never beneficial whatever the downstream task [arXiv:2402.11337, `balestriero2024learning`].
It also found that even the benefit of masking varies with the mask's shape and ratio and with
the dataset. Its question is whether a corruption can help perception at all, not how much
pretraining gains over training from scratch on a given dataset, so it is a second precedent
for this class, older than the first. Outside SSL, neural architecture search has developed
scores computed on untrained networks. One uses the overlap
of activations between datapoints at initialisation to predict trained accuracy
[arXiv:2006.04647†]. Another proposes zero-cost proxies from a single minibatch that reach a
Spearman correlation of 0.82 with final accuracy on NAS-Bench-201 [arXiv:2101.08134†]. They
share our temporal position and our evaluation style, rank correlation against a trained
outcome. They differ in what they rank (architectures, for supervised accuracy) and in having
no mechanistic derivation. μ's claim to be more than a proxy rests on its derivation from the
gradient flow, and that is also its risk.

*Transferability estimation.* A third class, transferability estimation, predicts which
already-trained checkpoint will transfer best to a target task. LEEP scores a source
classifier by passing the target data through it once [arXiv:2002.12462†]. LogME estimates the
maximum label evidence of features from a pre-trained model, without fine-tuning
[arXiv:2102.11005†]. Task2Vec embeds tasks through a probe network's Fisher information to
choose a feature extractor [arXiv:1902.03545†]. Recent work benchmarks transferability metrics
for 3D medical SSL foundation models [arXiv:2610.17573, `tang2026benchmarking`] and proposes a
topology-driven estimator for segmentation [arXiv:2602.23916, `tang2026topology`]. Because the
"this is just transferability estimation" misreading is natural, we state the difference
plainly. Every method in this class needs a trained model, and LogME and Task2Vec, by their
abstracts' own description, also use target labels. Each
answers "which of these checkpoints should I adapt?". None answers "will pretraining this
recipe on this data beat training it from scratch?", which is a question about a model that
does not yet exist. Our μ is computed from the raw training inputs, the mask distribution and
the predictor's initialisation distribution. It uses no labels and no trained weights, and its
target is the pretrain-versus-scratch difference. The classes are complementary. A
practitioner could use μ to decide whether to pretrain, then transferability estimation to
choose among the checkpoints that result.

### 2.5 Small-compute methodology and controlled benefit grids

The study runs on one 4 GB laptop GPU, and a growing literature treats that scale as a
legitimate place to test claims rather than a compromise. Several informative 2026 JEPA studies
run at small scale. A 0.7M-parameter study found that I-JEPA with its standard
half-width predictor reads out a shared factor at about 40% of SimCLR's score. Widening the
predictor to encoder width reversed the ordering at every seed
[arXiv:2610.32562, `kakati2026shared`]. This bears directly on our recipes. B1 inherits the
half-width predictor, while B2 and B3 use encoder-width predictors, so predictor proportion is
one of the things a "backbone family" bundles. A study of one end-to-end JEPA world model, of
about 15M parameters by the survey's full-text read, found one-step prediction loss a poor proxy
for planning [arXiv:2610.19375, `cheung2026one`]. An independent reproduction of LeWorldModel,
trained on roughly 25 US dollars of rented compute and evaluated entirely on one laptop CPU, found that
the outcome hinged on four undocumented evaluation conventions that appear in no released
configuration file [arXiv:2608.10145, `singh2026evaluation`]. The mask-recoverability study
compares its masks on the same kind of GPU, and in its full text it reports differences of up
to four points between GPU types for identical configurations
[arXiv:2609.32481, `xie2026jepa`, §4 and Appendix N]. Hardware
sensitivity of this kind is one reason our μ pipeline is CPU-only, float64 and bit-reproducible
on its own machine.

Small scale also has known traps, which our design guards against explicitly. Below about
500K parameters, standard SSL can collapse entirely [arXiv:2605.08241, `wilson2026tinyssl`].
Short pretraining screens can over-promote configurations that only look strong at tiny
budgets [arXiv:2606.11387, `polania2026small`]. Representation metrics read at a training
transition can overstate their converged values by 1.3–5× [arXiv:2607.06639,
`khanh2026grok`]. A method that looks competitive at 32×32 and on synthetic tasks can reverse
sign on real data [arXiv:2606.06539]. Joint-embedding SSL needs fewer of its "required"
ingredients than once believed [arXiv:2303.01986]. These results set our floor (encoders of
4–6M parameters), our endpoint (benefit at a validation-selected plateau, not at a fixed short
budget), and our habit of reading mediators over a window rather than at a point.

The rigour norms we adopt are borrowed from fields that learned them the hard way. Deep-RL
gains were often indistinguishable from run-to-run variance [arXiv:1709.06560]. Expected
validation performance should be reported as a function of tuning budget [arXiv:1909.03004,
`dodge2019show`]. Randomising more sources of variation gives a better estimate of expected
performance at lower cost [arXiv:2103.03098, `bouthillier2021accounting`]. Scanning many seeds
finds outliers well above and below the mean [arXiv:2109.08203,
`picard2021torchmanualseed3407`]. Under fair methodology, claimed metric-learning progress
largely evaporated [arXiv:2003.08505, `musgrave2020metric`]. Properly regularised standard
LSTMs outperformed newer language-model architectures [arXiv:1707.05589†]. Most GANs reached
similar scores with enough tuning and restarts [arXiv:1711.10337†]. The last two are why our
benefit is measured between arms matched in architecture, data, budget and tuning protocol.
Without that matching, a benefit difference could be a tuning difference. Probe protocols are
themselves sensitive to hyperparameters [arXiv:2304.03456, `lee2023rethinking`]. In-domain
linear probing ranks methods well but does not predict absolute numbers
[arXiv:2407.12210, `marks2024closer`]. Our H1 is therefore a rank statistic, and our probe
layer and protocol are frozen. In world-model evaluation, one paper makes a related point about
references. It measures a persistence floor, the score of copying the most recent observation
forward, on four released world models, and reports lift, (score − floor)/(ceiling − floor). It
reports that, across three models on one encoder family, the floor is fixed by the encoder, the
data and the read-out before any predictor is trained
[arXiv:2611.39709†, `surazhsky2026persistence`]. Our Arm R, the random-initialisation arm of Methods §4.3.1
(the encoders at step 0, never trained), plays a similar role: the untrained encoders are read as
the trained ones are, so that a reader sees how much of a trained arm's accuracy features at
initialisation already give. The two differ in object. Its floor is for
scoring trained predictors of visual-latent dynamics, and it predicts no pretraining benefit.

The closest precedent for our grid is a controlled evaluation of EEG foundation models
[arXiv:2610.32067, `jeon2026controlled`]. It evaluated five released EEG foundation models and
an in-house JEPA-style model under one protocol, on five benchmarks and four added task
families, with several seeds and three controls: the same encoder untrained, band-power
features fitted on the same data, and a probed layer picked without looking at test scores.
With the layer picked on validation, random initialisation matched or beat pretraining for
half of the models on sleep and emotion, and no model beat a five-band log-power baseline on
emotion or motor imagery. Picking the probed layer by its test score instead raised the
layer-wise peak and reversed the peak-versus-output gap in 9 of 36 cells. That is why our
probe layer is fixed in the pre-registration rather than chosen afterwards. That paper establishes controlled pretrain-versus-random-initialisation
grids as a genre, published domain by domain. A November 2026 study of financial event
sequences is another single-domain instance, with a different comparator. It compared 27
methods at three label budgets, with five seeds and paired bootstrap intervals. Frozen
self-supervised embeddings from sequence models of about 0.4M parameters, pretrained per
dataset, rarely improved on a gradient-boosting baseline [arXiv:2611.18914†, `relvas2026much`].
A third single-domain instance, with synthetic rather than self-supervised pretraining, comes
from M4 forecasting. A synthetic-data prior beat the same network trained from scratch at a
fixed budget by up to 34% with a few dozen observations, lost to it at full history at each of
the five frequencies evaluated, and failed at every history length at the hourly frequency.
None of three pre-specified rescalings of history predicted where the sign changed
[arXiv:2611.02802†, `sprangers2026synforecast`]. There the sign varies with history length
within one domain. Ours varies across datasets and backbones in three domains, and our
predictor of it is filed before any training. Our benefit is measured against the same encoder
trained from scratch, not against the strongest available baseline. It therefore asks a narrower question: whether pretraining helps
this network, not whether this network is the best tool for the task. Our subsidiary claim is
scoped against these studies. To our knowledge, ours is the first controlled benefit grid that
spans several domains and files its predictions before any training.[^grid-search] We do not
claim to be the first controlled benefit grid.

[^grid-search]: The basis for "to our knowledge" is an arXiv API search run on 2026-11-30, with
    no date limit: `(abs:"pre-registered" OR abs:"preregistered" OR abs:"preregistration" OR
    abs:"pre-registration" OR abs:"pre-specified") AND (abs:"from scratch" OR abs:"random
    initialization" OR abs:"random initialisation" OR abs:"randomly initialized" OR
    abs:"untrained") AND (abs:"pretraining" OR abs:"pre-training" OR abs:"pretrained" OR
    abs:"self-supervised")`. It returned 8 papers. Judged by its abstract, none is a controlled
    pretrain-versus-scratch grid that spans several domains and files its predictions before
    training. The closest is arXiv:2611.02802, discussed above: by its abstract it works in one
    domain (M4 forecasting) and tests three pre-specified rescalings of history as predictors
    of the sign. The search reads abstracts only and depends on wording, so it is evidence, not
    proof. It must be re-run at submission.

### 2.6 Pre-registration in machine learning

Pre-registration is established in medicine and psychology, and in machine learning it is
no longer rare. An arXiv search, run on 2026-12-03, returned 152 papers in cs.LG, stat.ML, cs.AI
or cs.CV, submitted in November 2026 alone, whose abstracts mention it. Most of them mention language
models or agents, and one is a JEPA study.[^prereg-count] Its case for ML has been made in
general terms. Ideas from psychology's reproducibility reform have been translated for an ML
audience [arXiv:2104.08878†]. Pre-registration has been argued
for in NLP, together with registered reports [arXiv:2103.06944†]. It has been adapted to
predictive modelling, where data-dependent decisions and unintentional reuse of test data
threaten the integrity of results, with a lightweight template and a qualitative study of its
effect [arXiv:2311.18807†]. A survey of ML-based science found data leakage affecting 329
papers across 17 fields, and proposed reporting sheets to catch it before publication
[arXiv:2207.07048†]. Leakage is the failure our frozen reader is built to prevent for μ: it
has no path to the validation or test arrays. One small-compute JEPA study already practises
what these papers propose. It runs three pre-registered studies of physical structure in a
JEPA's latents, each tested once on held-out data, in about 70 logged hours on one consumer GPU
[arXiv:2611.05577]. Its headline test is negative: on the pre-registered criteria, the JEPA does
not organise its latents around fluid quantities better than an untrained network. Outside JEPA,
a micro-pretraining study, run on A100 and L40S hosts, froze its promotion rules before its
expensive continuations [arXiv:2606.11387, `polania2026small`].

[^prereg-count]: The query, run on 2026-12-03 against the arXiv API, was
    `(abs:"pre-registered" OR abs:"preregistered" OR abs:"preregistration" OR
    abs:"pre-registration") AND (cat:cs.LG OR cat:stat.ML OR cat:cs.AI OR cat:cs.CV) AND
    submittedDate:[202611010000 TO 202611302359]`. It returned 152 entries, and every one has
    "pre-regist…" or "preregist…" in its abstract. A keyword match (title and
    abstract, case-sensitive: `\bLLMs?\b|language model|agent|\bVLMs?\b|vision[- ]language|\bGPT`)
    finds language models, vision-language models or agents mentioned in 88 of them, and JEPA
    in one (arXiv:2611.05577, discussed in this subsection). The count depends on the search date and
    on arXiv's phrase matching. It shows that the practice is no longer rare; it is not a census.
    The same query, run on 2026-11-30 at 09:57Z, before that day's submissions had closed,
    returned 133, with JEPA in one. It also reported 80 keyword hits, but the regex behind that
    figure was not recorded, so 80 and today's 88 are not comparable. Seven of the 152 were
    submitted after that time on 30 November; we did not trace the rest of the difference, which
    later indexing may explain.

Our use of pre-registration differs in one respect that we think matters for a theory test.
What we register is a computed object as well as a plan: the full set of μ predictions,
thresholds and controls for every row that could enter the grid. At the gate-1 freeze on
18 November 2026, before any training run, these were written as canonical files, hashed into a
manifest, committed, tagged `prereg-v1`, and pushed to a private remote. The remote's
server-side receipt time for the freeze commit, 2026-11-18T19:28:02Z, does not depend on our
clock (Methods §4.7.6). The grid's composition was fixed in a second stage, amendment 1, from
pilot timing alone, and it was timestamped the same way before the first grid run. A reader can
re-hash the files and re-run the frozen pipeline to check that the predictions on record are
the ones the code produces. A reader
who re-implements the estimator from the specification can reproduce the mask distribution
but not the pinned mask values, which need the hashed module under the locked numpy
(Methods §4.2.1). A prose
commitment cannot be checked this way. The mechanism has limits that we state rather than hide.
A local timestamp proves nothing on its own, and until the remote is made public its receipt
time is one we report (Methods §4.7.6). The re-run is bit-identical only on the freeze machine.
Registering code also turns the code's defects into defects of the protocol. A recent study of
pre-registered, software-intensive experiments makes this point. It classifies the resulting
repairs by defect class and by timing, before or after data collection, and introduces a
verifiable non-impact claim for repairs made after data collection
[arXiv:2611.04338†, `chen2026patching`]. Our freeze has a rule for the same problem. Every
later deviation is its own numbered, append-only amendment. It states what changed, which
pre-listed rule authorised it, and what had been observed at the time, and one filed after
partial results is labelled as such (Methods §4.7.6). And registering a prediction does not
make it a good one; it only makes a bad one visible.

---

## Positioning summary (for the introduction's contribution paragraph)

Relative to the theory camp, this study tests Drive-vs-Decay outside its validated regime, on
a target it was not built for, using an initialisation-time estimator that the source paper
disclaims for images. A positive result would extend the theory; a negative one is evidence
about that extension and about our estimator, which the design cannot separate, and not a
refutation in its home regime. A theory
that quantifies the benefit of latent prediction exists for a synthetic grammar; μ is instead a
quantity computed on each real dataset before training. The study's scope is the EMA-teacher
recipe class and frozen-linear-probe benefit. Its results do not carry over by default to
SIGReg-class recipes, because the anti-collapse mechanism changes what a JEPA retains.
Relative to the transplant literature, it replaces single-domain, single-protocol comparisons
with a matched three-domain, three-family grid. Because μ has a predictor-side factor, it is
also a candidate mechanism for backbone-dependent benefit, which we test on the backbone effects
of our own grid. Relative to the accounts of domain fit, which are confined to one application
area at a time and mostly compare self-supervised objectives rather than pretraining against
training from scratch, μ is label-free, computed before
training, and aimed at the pretrain-versus-scratch difference in each cell. Control C2 tests the
label-free part of the variance-spectrum account. Relative to mask recoverability, the closest
pre-training-time instrument, it changes the target from the best mask within JEPA, on images
and video, to the benefit of pretraining in three non-image domains. Relative to label-free
metrics and transferability estimation, it moves the prediction before any training and changes
its target to the pretrain-versus-scratch benefit. The handwriting R² gap belongs with those
metrics, because it is read from trained encoders and predicts error, not benefit. Relative to
controlled benefit grids, which exist one domain at a time, it adds cross-domain scope and
predictions filed in advance. To our knowledge, on the search stated in §2.5, it is the first
grid to combine the two. Relative to pre-registration practice, which is no longer rare in
machine learning, it registers the predictions themselves as hashed, re-computable files, in a
two-stage freeze with external timestamps. Each of these differences has been stated in this
section together with the qualification it needs.
