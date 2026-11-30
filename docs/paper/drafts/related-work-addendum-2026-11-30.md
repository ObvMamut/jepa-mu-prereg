# Addendum to `related-work.md`: literature refresh of 2026-11-30

**Status.** A proposal only. `related-work.md` is unchanged. Every addition below names the anchor
sentence it follows in that draft, gives the exact sentence to insert, the citation, and why it
earns its place. The author accepts or rejects each one. Nothing here reports a result of ours. No
grid result, interim number or sign is quoted, and every proposed sentence holds under all outcome
branches of `outline.md` §4.

**Why this exists.** The draft's literature cut-off is about 2026-11-18. Since then the weekly scoop
watch has logged 35 new JEPA submissions (sweep of 2026-11-30). Before the draft is final, one open
item from the gate ledger (Entry 11; Entry 14, open item 3) also had to be closed: a full-text read
of arXiv:2609.35473. §1 is that read. §2 lists the proposed additions section by section. §3 lists
what was considered and rejected. §4 gives the exact queries.

**Citation provenance.** Every arXiv ID proposed here was fetched from the arXiv Atom API
(`export.arxiv.org/api/query?id_list=…`) on **2026-11-30**, and the title shown next to it is the
title as fetched. For arXiv:2609.35473 the abstract page and the full-text HTML
(`arxiv.org/html/2609.35473v2`) were also fetched and read. Claims about every other paper are
limited to what its fetched abstract states. None of the new IDs has a key in
`research/literature/bibliography.bib`, so all are marked † as the draft's convention asks. Suggested
keys follow the bib file's `<firstauthor><year><shortword>` rule.

---

## 0. Summary of proposals

"Priority" is my judgement. **Should** means a reviewer who knows the area would likely notice its absence.
**Could** means it strengthens a point that already stands.

| § | arXiv ID (fetched version) | Fetched title | Suggested key | Priority |
|---|---|---|---|---|
| 2.1 | 2611.35007v1 | The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps | `ren2026content` | should |
| 2.1 | 2603.16281v2 | Laya: A LeJEPA Approach to EEG via Latent Prediction over Reconstruction | `panchavati2026laya` | could |
| 2.1 | 2611.30955v1 | LeCellModel: Interpretable Density Estimation over the Gene Expression Manifold | `karin2026lecellmodel` | could |
| 2.2 | 2609.35473v2 | Handwritten Text Recognition Lives in the High-Pixel Variance Subspace | `garridomunoz2026handwritten` | **should** (open item) |
| 2.2 | 2611.18868v2 | SLICES: A Benchmark and Evaluation Framework for Self-Supervised Learning on Sparse ICU Time Series | `ill2026slices` | should |
| 2.2 | 2609.32928v1 | Phenomenon-Graph JEPA: Label-Efficient Representation Learning for Contactless Cardiorespiratory Sensing | `alvarezcasado2026phenomenon` | could |
| 2.2 | 2611.08199v1 | Do sEMG Foundation Models Improve Cross-Subject Generalisation? | `raftery2026semg` | could |
| 2.2 | 2611.27871v1 | World Models for Learning Quantum Many-Body Dynamics | `wang2026world` | could |
| 2.2 | 2606.13315v2 | Masked and Predictive Self-Supervised Pretraining for Brain MRI: Effects of Objective Design on Disease Detection | `ergun2026masked` | could |
| 2.3 | 2611.21596v1 | SADL: On the Demand-Supply Geometry of Representation Collapse | `sun2026sadl` | should |
| 2.3 | 2605.27734v2 | Learn from your own latents and not from tokens: A sample-complexity theory | `korchinski2026learn` | should |
| 2.3 | 2402.11337v1 | Learning by Reconstruction Produces Uninformative Features For Perception | `balestriero2024learning` | should |
| 2.3 | 2609.35473v2 | (as above; data-variance account, and collapse on transplant) | — | should |
| 2.4 | 2402.11337v1 | (as above; a pre-training-time "never beneficial" test) | — | should |
| 2.4 | 2609.35473v2 | (as above; R² gap read from trained encoders) | — | should |
| 2.4 | 2611.28777v1 | Pretraining Representation Lottery Determines Fine-tuning Generalization | `yang2026pretraining` | could |
| 2.5 | 2611.36759v1 | Benchmarking EEG Foundation Models for Decoding Alzheimer's Disease-Relevant Neural Dynamics | `barmpas2026benchmarking` | could |
| 2.5 | 2611.18914v1 | How Much Do Foundation Models Add to Gradient Boosting on Financial Event Sequences? | `relvas2026much` | should |
| 2.5 | 2611.29876v1 | Weight Averaging at Small Budgets Confounds Formula-Labeled Pretraining in Microstructure-Property Regression: A Pre-Specified Study with Post Hoc Rechecks | `lee2026weight` | could |
| 2.6 | (revision, no new ID) | the "rarely discussed in machine learning" sentence is now inaccurate | — | **should** |
| 2.6 | 2611.12141v1 | Do Time-Series Foundation Models Forecast Index-Futures Returns? A Preregistered Evaluation of Models, Metrics, and Input Representations | `upadhyay2026time` | could |
| 2.6 | 2611.04338v1 | Patching the Protocol: A Taxonomy of Pre-Registration Repairs in LLM-Proposer Experiments | `chen2026patching` | should |

**Scoop status, unchanged.** 2610.02344 is still v1 (sweep of 2026-11-30, `id_list`). Query R5
(`all:"drive" AND all:"decay" AND all:"JEPA"`) returns only the paper itself, so no follow-up names it in an
abstract. None of the papers below makes our headline claim (see the fleet report
`E-scoop-relevance.md`: 0 relevant hits of 35).

---

## 1. arXiv:2609.35473: the full-text read (closes the open item)

**Fetched:** arXiv:2609.35473**v2**, *Handwritten Text Recognition Lives in the High-Pixel Variance
Subspace*, by Carlos Garrido-Munoz and Jorge Calvo-Zaragoza (University of Alicante). It was submitted
2026-09-28 (v1), and v2 was posted 2026-10-16. Categories cs.CV and cs.LG. The comment reads "Accepted at 40th
Conference on Neural Information Processing Systems (NeurIPS 2026)". Read: the abstract (Atom API and
abs page) and the full HTML text of v2, §1–§6 plus appendices A, B.3, G and H.

### 1.1 What the paper does

1. **A data-side account of which SSL family fits a domain.** The authors start from
   Balestriero and LeCun (arXiv:2402.11337). For natural-image classification, the label signal lives in
   the *low*-variance pixel directions, so pixel reconstruction spends capacity on the wrong
   subspace. On handwriting lines the authors find the inverse (§3, Fig. 1). They compute pixel PCA on
   each dataset's training images, project the images onto top-variance or matched-energy
   bottom-variance components, and train a BiLSTM–CTC probe on each projection. The top-variance
   projection approaches the full-image error; the bottom-variance one stays near ceiling.
   From this they *predict*, qualitatively, that objectives which preserve high-variance pixel content
   (MAE, SimMIM) should transfer best to handwriting.
2. **A matched six-method test of that prediction.** The methods are MAE and SimMIM (pixel-grounded), I-JEPA and V-JEPA 2
   (JEPA-style, adapted to text lines for the first time), and MoCo v3 and SigLIP (contrastive). All share one
   ViT-B (113.55M parameters), six handwriting benchmarks in five languages, and two pretraining
   corpora (12.5M synthetic lines vs the real training splits). Pixel-grounded SSL gives the
   lowest CER on every benchmark under both frozen probes (§5.1, Table 1).
3. **An encoder-level statistic that tracks error.** For each *trained, frozen* encoder they fit
   linear maps from top- and bottom-variance projections to the encoder's features. The
   R² gap between the two tracks CER across the six datasets *within* every method, reported
   as a per-panel Spearman ρ (§5.3, Fig. 4).
4. **A full pipeline against supervised baselines.** A 200M-parameter language-model decoder is
   trained on top of each encoder in three stages (§5.4, Table 2). The table includes a "Random init."
   row: the same backbone trained through the same pipeline with no SSL stage (Appendix G).

### 1.2 The three checks the 2026-11-20 triage asked for

| Check (triage §2.2) | Answer from the full text |
|---|---|
| (a) Is the statistic computed from the data before training? | **Partly.** The pixel-PCA top-K/bottom-K analysis uses only the data, *but its probes are trained with transcription labels*, and it yields a per-domain, qualitative verdict about families. The per-dataset statistic, the R² gap, is computed on *trained* encoders. |
| (b) Is JEPA-vs-scratch benefit predicted per dataset? | **No.** The R² gap predicts CER (an absolute error), not a benefit over scratch training. The random-init control appears only in Table 2, and no statistic is tested against it. The abstract's phrase "the only family to benefit from pretraining on real handwriting" means the change from *synthetic to real pretraining data* (Fig. 3, Δ values), not pretraining vs no pretraining. |
| (c) Is 2610.02344 cited? | **No.** The bibliography has no Drive-vs-Decay entry and no stability or dynamics theory. Collapse appears only as an engineering note (next row). |
| (extra) Anything on collapse? | Yes, in Appendix B.3. Both I-JEPA and V-JEPA 2, adapted to text lines as 1D sequences of vertical patches (EMA momentum 0.9999, constant), "collapse early in training on HTR data" unless the EMA targets are instance-normalised per patch. With normalisation, training is stable. |
| (extra) Seeds and compute | Single seed per experiment (Limitations). About 2,500 GPU-hours on one RTX 5090 (Appendix H). |

**Our reading of Table 2, which the paper does not discuss.** Under both decoder configurations,
both JEPA variants end with a higher mean CER than the no-SSL random-initialisation control
(9.5% to 13.2% for the JEPA rows, against 5.7%). So do SimMIM, MoCo v3 and SigLIP. Only MAE ends below the control. This is a
single-seed, single-domain pretrain-versus-no-pretrain datum, so it is a transplant
negative for JEPA, not a test of anything.

### 1.3 How it relates to our pre-registered claims

```mermaid
flowchart LR
    accTitle: When each statistic is computed and what it predicts
    accDescr: The HTR paper's two statistics and our mu, placed by when they are computed and by their target.
    D["raw training data"] --> PCA["pixel-PCA top/bottom probe<br/>(needs labels)"]
    PCA --> T1["which SSL family fits<br/>the whole domain (qualitative)"]
    E["trained, frozen encoder"] --> R2["R² gap<br/>(top vs bottom variance)"]
    R2 --> T2["CER across 6 datasets,<br/>within one method"]
    DM["raw data + mask distribution<br/>+ predictor init"] --> MU["μ (Drive-vs-Decay)<br/>no labels, no training"]
    MU --> T3["per-cell benefit over matched<br/>scratch training (rank, sign)"]
```

The diagram teaches one distinction. The paper's two statistics sit either *before training but
with labels* (and then only answer a per-domain, which-family question) or *after training* (and then
predict an absolute error, not a benefit). μ is the only one of the three that is label-free,
training-free, and aimed at the pretrain-versus-scratch difference per cell.

- **H1 (within-domain rank).** Not touched. One domain; the per-dataset statistic is
  post-training and targets CER, not benefit.
- **H2 (sign).** Not touched as a prediction. Table 2 gives a sign datum (JEPA below no-SSL), but no
  statistic is scored against it.
- **H3 (factorisation, backbone).** Not touched. A single ViT-B backbone.
- **H4 (mediator chain).** Not touched. It is relevant only as an anecdote: EMA JEPAs collapsed when transplanted to
  1D patch sequences until the targets were normalised. It has no rank trajectory and no init-time analysis.
- **H5 (trivial baselines).** This is the real contact point. The paper is a worked example of the
  "so it's just the spectrum" objection. A second-moment description of the raw data
  (which variance directions carry the signal) accounts for which objective wins. Our C2 control
  (spectral-decay slope of the raw data) is a label-free scalar summary of that spectrum. The
  paper's top/bottom probe is not label-free, so it cannot serve as a pre-training control in our
  design as it stands. Any version of it we ran would be *exploratory*, because H5's control set is frozen in
  the pre-registration.

**Verdict.** It is not a scoop, which confirms the 2026-11-20 ruling on the abstract. It **should be
cited**, in three places: §2.2 (a domain-fit account and a JEPA transplant negative), §2.3 (the
data-variance account that competes with μ for the data side), and §2.4 (its R² gap belongs to the
after-training class). Exact sentences are in §2 below.

**Consequence for wording outside related work.** `research/question/research-question.md` §2.1 says
"**no predictive theory of domain fit exists**". After this read, that wording is too strong. This
paper, 2603.22649 (cited in the draft's §2.2) and 2402.11337 each give a *qualitative,
single-domain* account of which objective fits. On this branch, commit b662089 has already replaced
the outline's version with "no settled account of domain fit" (outline Flag 4), and the
introduction draft (commit 9912de6, its note 4) drops the absolute claim on the same grounds. The
full text supports that change. If a sharper positive statement is wanted, this one holds: "no
label-free quantity computed before training has been tested as a predictor of per-dataset
pretrain-versus-scratch benefit; the existing domain-fit accounts are qualitative and
single-domain". The RQ document lives on `main` and was not touched. This addendum only flags the
point.

---

## 2. Proposed additions, section by section

Each item gives the anchor (text quoted from `related-work.md` as it stands on 2026-11-30), the
sentence or sentences to insert, the citation, and why.

### §2.1 The JEPA lineage, and the recipe class this study tests

**2.1-a: the anti-collapse mechanism changes what a JEPA keeps** (should)

- *Insert after:* "Much of the 2026 critique literature targets it, and our results will say nothing directly about it."
- *Sentences:* "The choice of anti-collapse mechanism is not neutral. In a recent world-model study, stop-gradient targets and a variance-floor regulariser both prevented collapse but retained different content: the regulariser learned smoother latent geometry, yet could discard slowly changing, hard-to-predict factors that stop-gradient variants tended to keep [arXiv:2611.35007†]."
- *Citation:* arXiv:2611.35007v1, *The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps* (Ren, Wang, Hoang, Kuang, LeCun; submitted 2026-11-19).
- *Why:* the draft's scope argument says that SIGReg "changes the anti-collapse mechanism that the theory linearises". This is direct, current evidence that the mechanism changes the representation, which makes the cost of our scope choice concrete rather than asserted. It also comes from the group behind JEPA, so reviewers will know it.

**2.1-b: SIGReg has reached modalities next to ours** (could)

- *Insert after:* the sentence added in 2.1-a.
- *Sentences:* "The SIGReg recipe has already been carried into modalities next to ours: Laya, an EEG foundation model built on LeJEPA, reports that its objective rather than architecture or data drives its gains over matched masked-autoencoder variants under frozen linear probing [arXiv:2603.16281†], and LeCellModel builds on the same objective to model the distribution of single-cell gene-expression profiles [arXiv:2611.30955†]."
- *Citations:* arXiv:2603.16281v2, *Laya: A LeJEPA Approach to EEG via Latent Prediction over Reconstruction* (Panchavati et al.); arXiv:2611.30955v1, *LeCellModel: Interpretable Density Estimation over the Gene Expression Manifold* (Karin, Bakulin, Yosef; NeurIPS 2026 per its comment).
- *Why:* it supports the draft's sentence "the recipe most practitioners at our compute scale now reach for is the SIGReg one" with two non-image examples, one in a biosignal time-series domain. Laya is already in the survey (`06-post-cutoff-2026-sweep.md`), but not in the bib file.

### §2.2 JEPA outside vision, and where pretraining stops paying

**2.2-a: handwriting, the domain-fit rule inverted** (should; the open item)

- *Insert after:* "The strongest recent pro-latent datapoint, EchoJEPA, fits that rule: latent prediction wins where the nuisance is high-entropy and irrelevant to the task [arXiv:2602.02603]."
- *Sentences:* "Handwriting recognition shows the same rule from the other side. There the discriminative signal sits in the high-variance pixel directions, and a matched comparison of six methods on six benchmarks found pixel-reconstruction pretraining ahead of JEPA-style and contrastive pretraining on every benchmark [arXiv:2609.35473†]. In the same study's full pipeline, both JEPA variants ended with a higher mean character error rate than the same backbone trained without any self-supervised stage, in a single-seed comparison."
- *Citation:* arXiv:2609.35473v2, *Handwritten Text Recognition Lives in the High-Pixel Variance Subspace* (Garrido-Munoz, Calvo-Zaragoza; NeurIPS 2026 per its comment).
- *Why:* it is the open item, and it fits this paragraph exactly. The paragraph already argues that "the spatial organisation of the signal predicts whether JEPA … wins" (2603.22649). Handwriting is the mirror case, where the signal is the high-variance content. The second sentence rests on Table 2 (§1.2 above). It is a pretrain-versus-no-pretrain negative of the kind this paragraph collects, and the single-seed qualifier is required.

**2.2-b: ICU time series, MAE ahead of JEPA under a fixed protocol** (should)

- *Insert after:* "In lung ultrasound, V-JEPA was close behind VideoMAE in-distribution (65.4 vs 66.5 balanced accuracy under linear probing) but fell to near chance on an independently acquired dataset where MoCo was best [arXiv:2609.16551, `heidari2026pretext`]." (wording as corrected in commit 9912de6)
- *Sentences:* "On sparse ICU time series, a benchmark that fixed inputs, encoder, patient-level splits and adaptation protocols over five matched seeds found masked autoencoding ahead of JEPA in all nine frozen classification comparisons. Rankings depended on the adaptation protocol, the comparator set and whether the probe loss matched the metric [arXiv:2611.18868†]."
- *Citation:* arXiv:2611.18868v2, *SLICES: A Benchmark and Evaluation Framework for Self-Supervised Learning on Sparse ICU Time Series* (Ill, Proios, Celi, Schüffler; ML4H 2026 per its comment).
- *Why:* time series is one of our three domains, and this is a controlled, multi-seed negative for JEPA there. Its finding that rankings depend on protocol and probe loss is independent support for our frozen, pre-registered probe protocol. The 2026-11-18 scan (`research/literature/updates/scan-2026-11-18.md` §4) already recommended it.

**2.2-c: a resolved benefit next to an unresolved one, within one domain** (could)

- *Insert after:* the sentences added in 2.2-b.
- *Sentence:* "In contactless cardiorespiratory sensing, JEPA pretraining improved label efficiency over matched supervised training on one dataset, with an interval that excludes zero, but did not establish an advantage on two wrist-only protocols of another [arXiv:2609.32928†]."
- *Citation:* arXiv:2609.32928v1, *Phenomenon-Graph JEPA: Label-Efficient Representation Learning for Contactless Cardiorespiratory Sensing* (Álvarez Casado et al.).
- *Why:* a 1D-signal JEPA with a matched baseline and intervals, whose benefit is resolved in one place and unresolved in another. That is exactly the situation H2's resolvability rule is built to score honestly. The 2026-11-20 triage listed it as adjacent.

**2.2-d: biosignal foundation models, conditional benefit** (could)

- *Insert after:* "In language, a second phase of in-domain pretraining helped across four domains [arXiv:2004.10964†]."
- *Sentence:* "The same conditionality reappears in 2026 biosignal foundation models: for sEMG gesture classification, the benefit of pretraining largely disappeared under inter-subject evaluation, and with few subjects pretraining gave little or no benefit [arXiv:2611.08199†]."
- *Citation:* arXiv:2611.08199v1, *Do sEMG Foundation Models Improve Cross-Subject Generalisation?* (Raftery, Farina).
- *Why:* a non-image, time-series-like domain in which the benefit depends on the evaluation split. It strengthens the paragraph's conclusion ("the benefit of pretraining is a property of a (data, recipe) pair") with a 2026 example.

**2.2-e: a pretrain-versus-untrained positive on measurement time series** (could)

- *Insert after:* "One encoder pretrained across heterogeneous industrial domains improves on random initialisation under leave-one-domain-out transfer [arXiv:2611.02489, `rico2026cross`]."
- *Sentence:* "On measurement time series from simulated quantum many-body dynamics, a JEPA encoder of about 2.7M trainable weights recovered Hamiltonian parameters with lower error than a masked autoencoder and than the same encoder left untrained [arXiv:2611.27871†]."
- *Citation:* arXiv:2611.27871v1, *World Models for Learning Quantum Many-Body Dynamics* (Wang, Kyriienko).
- *Why:* a small-model positive with the same untrained-encoder control as our Arm R. It balances a paragraph that is about to list negatives, and it comes from the 2026-11-30 sweep (classed adjacent there).

**2.2-f: brain MRI, objective bias aligned with the task** (could; optional)

- *Insert after:* "In CT, JEPA's point prediction pulls sporadic pathology toward the conditional mean while preserving predictable anatomy [arXiv:2610.13237]."
- *Sentence:* "In 3D brain MRI, masked autoencoding generally outperformed baseline JEPA, and transfer depended on how the representational bias of each objective aligned with the downstream task [arXiv:2606.13315†]."
- *Citation:* arXiv:2606.13315v2, *Masked and Predictive Self-Supervised Pretraining for Brain MRI: Effects of Objective Design on Disease Detection* (Ergün, Chandarana, Sodickson, Unal).
- *Why:* another objective-to-task alignment result in the "first reading" of the paragraph that follows. It is lower priority because it is imaging, outside our domains.

### §2.3 Collapse and training-dynamics theory

**2.3-a: collapse traced to the state at initialisation** (should)

- *Insert after:* "A spectral regulariser on the backbone, rather than after a projector, targets the low effective rank that persists otherwise [arXiv:2609.35288, `demirel2026jepa`]."
- *Sentences:* "In JEPA world models, the encoder's representation can be dominated from initialisation by a component shared across inputs, which a batch-normalised projector hides from any regulariser placed after it. Constraining the encoder directly lowered the collapse rate over ten seeds from 50% to 0% and multiplied effective rank after one epoch by 3.4 to 6.4 [arXiv:2611.21596†]."
- *Citation:* arXiv:2611.21596v1, *SADL: On the Demand-Supply Geometry of Representation Collapse* (Sun et al.).
- *Why:* it is the one recent paper that places the cause of JEPA collapse in the state at initialisation, which is μ's home question. It reports one-epoch effective rank, the same quantity our C6 control and H4's link 1 read. It proposes a loss, not a predictor, so it does not compete with μ. The 2026-11-18 scan and the 2026-11-20 triage (candidate 4, "not a scoop") both said it belongs in related work.

**2.3-b: collapse on transplant is not hypothetical** (could)

- *Insert after:* the sentences added in 2.3-a.
- *Sentence:* "When I-JEPA and V-JEPA 2 were adapted to handwriting lines read as one-dimensional sequences of vertical patches, both collapsed early in training until the EMA targets were instance-normalised [arXiv:2609.35473†, Appendix B.3]."
- *Citation:* arXiv:2609.35473v2 (full text, Appendix B.3).
- *Why:* our time-series and audio cells are also 1D patch sequences fed to EMA-teacher JEPAs. This is a concrete instance of the transplant collapse our mediator chain is built to see. It rests on the full text, so the appendix is named.

**2.3-c: a theory that does quantify the benefit of latent prediction** (should)

- *Insert after:* "The mediator chain (H4) is our attempt to say which link broke."
- *Sentences:* "A theory that does quantify the benefit of latent prediction exists, but for a synthetic data family. On a probabilistic context-free grammar, latent prediction recovers the hidden tree with a number of samples constant in its depth, where supervised or token-level self-supervised learning needs a number exponential in it [arXiv:2605.27734†]. It bounds the benefit for that family. It gives no quantity to compute on a given dataset before training, which is what our question needs."
- *Citation:* arXiv:2605.27734v2, *Learn from your own latents and not from tokens: A sample-complexity theory* (Korchinski, Favero, Wyart; v2 2026-11-09).
- *Why:* a reviewer who knows it will ask whether a theory of JEPA *benefit* already exists. It does, in a different form. Naming it, with the reason it does not answer our question, protects both the "first test" framing and the intro's scoped priority claims. It is in the survey (`06`, `00`) but not in the draft.

**2.3-d: a third data-side account, the variance spectrum** (should). This is a revision plus an insertion.

- *Revise:* "Two further accounts compete with μ for the data side." → "Three further accounts compete with μ for the data side."
- *Insert after:* "…a feature that is unpredictable on its own survives if it is predictively useful to others [arXiv:2610.27364]."
- *Sentences:* "The third locates the task signal in the variance spectrum of the input. Reconstruction objectives spend capacity on the high-variance subspace, and on TinyImageNet a classifier restricted to the low-variance subspace beats one restricted to the high-variance subspace [arXiv:2402.11337†]. On handwriting the relation inverts, and pixel reconstruction is the objective that transfers [arXiv:2609.35473†]. An EEG model motivates latent prediction by the same argument, with high-variance artifacts in the role of the uninformative content [arXiv:2603.16281†]. This account is qualitative, decided per domain, and checked with labelled probes."
- *Revise:* "Neither is a predictor of pretrain-versus-scratch benefit, and we do not test them." → "None is a predictor of pretrain-versus-scratch benefit, and we do not test them." (In the source, "pretrain-versus-" ends a line and "scratch" starts the next, so Markdown renders "pretrain-versus- scratch"; write the compound on one line when revising.)
- *Revise:* "Both are reasons why a single scalar computed from second moments might miss what decides the benefit." → "The first two are reasons why a single scalar computed from second moments might miss what decides the benefit; the third is the reason our spectral-slope control (C2) exists, because μ's data-side term is also built from second moments of the inputs."
- *Citations:* arXiv:2402.11337v1, *Learning by Reconstruction Produces Uninformative Features For Perception* (Balestriero, LeCun; 2024); arXiv:2609.35473v2; arXiv:2603.16281v2.
- *Why:* this is the "so it's just the spectrum" objection (H5) in its most developed published form. Placing it beside mask recoverability and Predictive Closure keeps the section honest about every data-side competitor. The revised last sentence ties the account to C2, so a reader sees that the design anticipated it. 2402.11337 is in the survey (`01`, `08`) but not in the bib file.

### §2.4 Predicting SSL success: after training, at initialisation, and transferability

**2.4-a: an earlier pre-training-time "never beneficial" test** (should)

- *Insert after:* "We cite it as precedent, not as a competitor."
- *Sentences:* "An earlier analysis of reconstruction objectives asked a pre-training-time question of a related kind. It proved that some corruptions, such as masking, can help perception while others, such as additive Gaussian noise, cannot, and it gave first clues for detecting a noise strategy that is never beneficial whatever the downstream task [arXiv:2402.11337†]. Its target is whether a corruption can help at all, not the size of the benefit on a given dataset."
- *Citation:* arXiv:2402.11337v1 (as above).
- *Why:* it belongs to the at-initialisation class the paragraph defines, and it predates mask recoverability. Leaving it out would make the class look newer than it is. The last sentence keeps our novelty claim on the target (per-dataset benefit), not on the timing.

**2.4-b: the HTR R² gap belongs to the after-training class** (should)

- *Insert after:* "…checkpoint selection by those signals mostly chose checkpoints after the decline [arXiv:2610.35766, `kakati2026improving`]."
- *Sentence:* "In handwriting recognition, an encoder's alignment with the high-variance pixel subspace, measured as an R² gap between linear fits from high- and low-variance projections to its features, tracked character error rate across datasets within each of six self-supervised methods [arXiv:2609.35473†]; the statistic is read from trained encoders, so it belongs to this class."
- *Citation:* arXiv:2609.35473v2 (§5.3, Fig. 4).
- *Why:* without this sentence, a reader of 2.2-a and 2.3-d could take the paper as a pre-training-time predictor. Its per-dataset statistic needs a trained encoder, and placing it here says so.

**2.4-c: pretraining loss is a weak proxy, by seed** (could)

- *Insert after:* the sentence added in 2.4-b.
- *Sentence:* "Pretraining loss is a weak proxy too: in a synthetic setup with known concept geometry, models that differed only in training seed matched in pretraining loss yet varied substantially in fine-tuning generalisation [arXiv:2611.28777†]."
- *Citation:* arXiv:2611.28777v1, *Pretraining Representation Lottery Determines Fine-tuning Generalization* (Yang, Park).
- *Why:* it supports two design choices with one citation. The endpoint is a probe, not the loss, and Arm P runs several seeds. The claim is limited to the synthetic setup. The abstract's Pythia result concerns distillation, not this point.

### §2.5 Small-compute methodology and controlled benefit grids

**2.5-a: two more instances of the domain-by-domain controlled genre** (should for 2611.18914, could for 2611.36759)

- *Insert after:* "…grids as a genre, published domain by domain."
- *Sentences:* "Two more instances appeared in November 2026. On financial event sequences, a comparison of 27 methods at three label budgets, with five seeds and paired bootstrap intervals and with sequence models of about 0.4M parameters pretrained per dataset, found that frozen self-supervised embeddings rarely improved a gradient-boosting baseline [arXiv:2611.18914†]. In EEG, six foundation models were benchmarked against a model trained from scratch on Alzheimer's-related tasks under subject-independent cross-validation, and predicting genetic risk stayed at chance for every model [arXiv:2611.36759†]."
- *Citations:* arXiv:2611.18914v1, *How Much Do Foundation Models Add to Gradient Boosting on Financial Event Sequences?* (Relvas, Bernardo); arXiv:2611.36759v1, *Benchmarking EEG Foundation Models for Decoding Alzheimer's Disease-Relevant Neural Dynamics* (Barmpas et al.).
- *Why:* both strengthen the sentence that follows ("Our subsidiary claim is scoped against it"). Each is single-domain, so the scoped claim ("the first controlled benefit grid that spans several domains and files its predictions before any training") survives, and citing them shows it was checked. 2611.18914 is also a small-model (≈0.4M) multi-seed grid in a tabular/sequence domain, the scale this section defends.

**2.5-b: a small-budget trap from weight averaging** (could)

- *Insert after:* "Representation metrics read at a training transition can overstate their converged values by 1.3–5× [arXiv:2607.06639, `khanh2026grok`]."
- *Sentences:* "A pre-specified study of formula-labelled pretraining found another trap: an exponential moving average of the weights, started at the pretrained checkpoint, still held 16% of the initial weights after a short fine-tuning schedule, and could dominate small-budget pretrain-versus-baseline comparisons [arXiv:2611.29876†]. Our probe reads the online encoder, never the EMA target, and the scratch arm uses no weight averaging."
- *Citation:* arXiv:2611.29876v1, *Weight Averaging at Small Budgets Confounds Formula-Labeled Pretraining in Microstructure-Property Regression: A Pre-Specified Study with Post Hoc Rechecks* (Lee, Kang).
- *Why:* EMA is central to our recipe, and a reader may ask whether an EMA confound reaches our benefit. The second sentence answers from the specs. The probe features come from the online encoder (`docs/architecture/04-evaluation.md` §1, Q4; `02-training.md` §1 selection metric). Arm S has "No masking, no EMA, no predictor" (`02-training.md` §2). *Check before use* that Methods states both facts. If it does not, cite the spec section in Methods first.

### §2.6 Pre-registration in machine learning

**2.6-a: revise the opening sentence, which is now inaccurate** (should)

- *Current:* "Pre-registration is increasingly common in medicine and psychology and rarely discussed in machine learning."
- *Replace with:* "Pre-registration is long established in medicine and psychology. In machine learning it has spread quickly during 2026, mostly to evaluations of language models and agents: a search of arXiv abstracts in cs.LG, stat.ML, cs.AI and cs.CV returned 133 papers submitted in November 2026 that mention it, only one of them a JEPA study [arXiv:2611.05577]."
- *Evidence:* query R9 (§4), run 2026-11-30. All 133 abstracts contain "pre-regist…" or "preregist…" (regex-checked). A keyword match puts 87 of them on language models, agents or vision-language models. One mentions JEPA (2611.05577, already cited in this section).
- *Why:* the current sentence would be contradicted by a one-line arXiv search, and that undercuts the section. The replacement keeps the point that matters to us: pre-registration of *representation-learning theory tests* is still rare. *Hedge for the paper:* the count changes with the search date. Put the query and date in a footnote, or drop the number and keep "spread quickly during 2026, mostly to evaluations of language models and agents".

**2.6-b: repairs to pre-registered, software-intensive protocols** (should)

- *Insert after:* "Another freezes its promotion rules before running its staged screens [arXiv:2606.11387, `polania2026small`]."
- *Sentences:* "Software-intensive pre-registered studies also need a way to report repairs, because part of the protocol is code and code has defects. A recent taxonomy classes such repairs by defect type and by whether they come before or after data collection, and asks every post-data repair to carry a verifiable claim that it did not change the results [arXiv:2611.04338†]. We report our amendment in those terms (Methods §4.1.1 and §4.2.11)."
- *Citation:* arXiv:2611.04338v1, *Patching the Protocol: A Taxonomy of Pre-Registration Repairs in LLM-Proposer Experiments* (Chen, Zhang, Zhang).
- *Why:* our study has a filed amendment (the gate-3 grid freeze, Ledger Entry 12) and ten recorded estimator departures (Methods §4.2.10). This paper gives the vocabulary reviewers will use to judge them. The Methods pointers are to the working copy of `methods.md` on this branch (uncommitted at the time of writing), where amendment 1 is described in §4.1.1 ("What gate 3 chose") and §4.2.11; re-check them when that draft settles. Whether the amendment counts as "pre-data" is for the author to state. It was filed before any grid run (Entry 12), after the pilot readings it relied on.

**2.6-c: a pre-registered evaluation in a time-series domain** (could)

- *Insert after:* the sentence ending "[arXiv:2611.05577]." (the fluid-representation study), before "Another freezes its promotion rules…".
- *Sentence:* "Closer to our time-series domain, a pre-registered evaluation of zero-shot time-series foundation models on intraday index-futures returns opened its blind set once and found that none of 160 model, representation, horizon and market cells beat a no-change forecast [arXiv:2611.12141†]."
- *Citation:* arXiv:2611.12141v1, *Do Time-Series Foundation Models Forecast Index-Futures Returns? A Preregistered Evaluation of Models, Metrics, and Input Representations* (Upadhyay).
- *Why:* a pre-registered, blind-set-once study in a time-series domain with a clean negative. It shows the practice in a neighbouring field and the kind of null a pre-registration makes citable.

---

## 3. Considered and not proposed

All of these were fetched and verified this session (2026-11-30).

| arXiv ID | Fetched title | Why not |
|---|---|---|
| 2611.22158v1 | Centroid Spectral Coupling: Implicit Alignment and Representation Diversity in Self-Supervised Learning | A non-contrastive SSL objective and its optimum geometry (constant collapse is a strict saddle). It is not about JEPA, not a dynamics theory at initialisation, and has no benefit target. It adds nothing that 2.3's existing citations lack. |
| 2611.12137v1 | Good Views Are Not Enough: Global Counterexamples for Gaussian-Regularized JEPAs | A global-optimum theory for SIGReg-class JEPAs, outside our EMA scope. Already rated "optional" by the 2026-11-20 triage. |
| 2611.22537v2 | Testing World Models on Actions They Have Never Seen: Held-Out Plans, Forecast Accuracy and Price Rules in Retail | JEPA pretraining leaves a retail world model's error on held-out plans unchanged. A world-model endpoint, which our scope excludes (RQ §6.8). |
| 2611.24781v1 | Reconstruction vs. Prediction Pre-Training of Discrete Video Representations for Continuous Control | Capacity-matched AE vs V-JEPA on a control environment. A control endpoint, out of scope. |
| 2611.34830v1 | Not all world models can doubt: how training objective and architecture shape epistemic uncertainty in JEPA and RSSM world models | Its target is uncertainty in world models. Out of scope. |
| 2611.27299v1 | Re-JEPA: Coupling Representation Prediction and Signal Reconstruction for State-Conditioned EMG Tracking | An sEMG method paper with gains over one baseline after fine-tuning. It says nothing about when pretraining helps. 2.2-d covers sEMG better. |
| 2611.20269v1 | Self-supervised learning for zebrafish embryo phenotype evaluation: Systematic comparison of algorithms, label-efficient classification, and transfer learning | SSL helps label efficiency more than full-label accuracy, in imaging. True but generic, and it duplicates the draft's 1811.08883 / 2006.06882 point. |

---

## 4. Queries run (exact), 2026-11-30

All queries went to `https://export.arxiv.org/api/query`, with `sortBy=submittedDate`,
`sortOrder=descending`, a generic User-Agent, at least 4 s apart, and retries on any non-feed response.
Every response was HTTP 200 with an `opensearch:totalResults` element, so the zeros are real zeros, not
rate-limit artefacts (the failure mode recorded in `scan-2026-11-18.md` §1). The window
`[202611150000 TO 202611302359]` overlaps the draft's cut-off by three days. The raw feeds are in the
session scratchpad (`dl-arxiv-1130/`), not committed.

| # | `search_query` (exact, as echoed in the feed title) | max | total | Kept for §2 |
|---|---|---|---|---|
| R1 | `abs:"JEPA" AND (abs:"EMA" OR abs:"stop-gradient" OR abs:"SIGReg") AND submittedDate:[202611150000 TO 202611302359]` | 200 | 3 | 2611.30955 |
| R2 | `abs:"JEPA" AND (abs:"time series" OR abs:"time-series" OR abs:"audio" OR abs:"speech" OR abs:"tabular" OR abs:"EEG" OR abs:"ECG" OR abs:"sensor") AND submittedDate:[202611150000 TO 202611302359]` | 200 | 2 | — |
| R3 | `(abs:"self-supervised" OR abs:"JEPA") AND (abs:"from scratch" OR abs:"random initialization" OR abs:"randomly initialized" OR abs:"untrained") AND abs:"pretraining" AND submittedDate:[202611150000 TO 202611302359]` | 200 | 5 | — |
| R4 | `(abs:"JEPA" OR abs:"joint-embedding" OR abs:"non-contrastive") AND (abs:"collapse" OR abs:"training dynamics" OR abs:"effective rank") AND submittedDate:[202611150000 TO 202611302359]` | 200 | 5 | 2611.21596 |
| R5 | `all:"drive" AND all:"decay" AND all:"JEPA"` | 200 | 1 | (2610.02344 only: no follow-up) |
| R6 | `abs:"self-supervised" AND (abs:"label-free" OR abs:"without labels") AND (abs:"predict" OR abs:"metric") AND submittedDate:[202611150000 TO 202611302359]` | 200 | 0 | — |
| R7 | `abs:"transferability" AND (abs:"self-supervised" OR abs:"pretrained" OR abs:"pre-trained") AND submittedDate:[202611150000 TO 202611302359]` | 200 | 153 | 2611.36759, 2611.28777 (all 153 titles read) |
| R8 | `(abs:"before training" OR abs:"at initialization" OR abs:"zero-cost") AND (abs:"self-supervised" OR abs:"pretraining" OR abs:"pre-training") AND submittedDate:[202611010000 TO 202611302359]` | 200 | 128 | 2611.29876 (all 128 titles read) |
| R9 | `(abs:"pre-registered" OR abs:"preregistered" OR abs:"preregistration" OR abs:"pre-registration") AND (cat:cs.LG OR cat:stat.ML OR cat:cs.AI OR cat:cs.CV) AND submittedDate:[202611010000 TO 202611302359]` | 200 | 133 | 2611.12141, 2611.04338; the count for 2.6-a |
| R10 | `abs:"self-supervised" AND abs:"reconstruction" AND (abs:"low-variance" OR abs:"high-variance" OR abs:"variance subspace")` | 100 | 7 | 2609.35473, 2603.16281 |
| R11 | `abs:"self-supervised" AND (abs:"time series" OR abs:"tabular" OR abs:"audio") AND (abs:"does not help" OR abs:"no benefit" OR abs:"from scratch" OR abs:"random initialization") AND submittedDate:[202611150000 TO 202611302359]` | 200 | 0 | — |
| R12 | `abs:"JEPA" AND (abs:"masked autoencoder" OR abs:"MAE" OR abs:"reconstruction") AND submittedDate:[202611150000 TO 202611302359]` | 200 | 11 | 2611.27871 |
| R13 | `(abs:"foundation model" OR abs:"self-supervised" OR abs:"pretraining") AND (abs:"random initialization" OR abs:"randomly initialized" OR abs:"from scratch" OR abs:"untrained") AND (abs:"EEG" OR abs:"ECG" OR abs:"time series" OR abs:"audio" OR abs:"speech" OR abs:"tabular") AND submittedDate:[202611150000 TO 202611302359]` | 200 | 6 | 2611.36759 |
| R14 | `abs:"self-supervised" AND (abs:"collapse" OR abs:"effective rank" OR abs:"dimensional collapse") AND submittedDate:[202611150000 TO 202611302359]` | 200 | 3 | (2611.22158 considered, §3) |
| R15 | `abs:"JEPA" AND (abs:"tabular" OR abs:"audio" OR abs:"speech") AND submittedDate:[202610010000 TO 202611302359]` | 200 | 3 | — (2610.02344 and two already-triaged) |
| R17 | `abs:"self-supervised" AND (abs:"before pretraining" OR abs:"prior to pretraining" OR abs:"prior to training" OR abs:"before training") AND abs:"predict"` | 50 | 7 | — |
| R18 | `abs:"pretraining" AND (abs:"when does" OR abs:"whether pretraining") AND (abs:"from scratch" OR abs:"random initialization") AND submittedDate:[202610010000 TO 202611302359]` | 100 | 3 | — |
| R19 | `abs:"stability ratio" AND (abs:"self-supervised" OR abs:"representation learning")` | 50 | 0 | — |
| R20 | `abs:"JEPA" AND (abs:"spectral" OR abs:"spectrum" OR abs:"eigen") AND submittedDate:[202611010000 TO 202611302359]` | 100 | 3 | — (all three already known) |

**Verification fetches (`id_list`).** These were `2609.35473` (1 entry) and `2402.11337` (1 entry), plus one batch of 24:
`2402.11337, 2603.16281, 2611.36759, 2611.22158, 2611.28777, 2611.29876, 2611.24781, 2611.12141,
2611.04338, 2611.08199, 2611.18914, 2611.20269, 2611.21596, 2611.18868, 2611.27871, 2611.27299,
2611.35007, 2606.13315, 2609.32928, 2611.22537, 2605.27734, 2611.12137, 2611.30955, 2611.34830`. It returned
24 of 24 entries. Every title in this file is copied from those responses. Also fetched:
`https://arxiv.org/abs/2609.35473` (submission history v1 2026-09-28, v2 2026-10-16) and
`https://arxiv.org/html/2609.35473v2` (full text).

**Also used without re-fetching.** Several candidates came from the 2026-11-30 scoop sweep's XML
(`results/scoop/2026-11-30/`): 2611.35007, 2611.27871 and 2611.30955. Others came from the 2026-11-20 triage's
adjacent list: 2609.32928, 2606.13315, 2605.27734, 2611.22537 and 2611.12137. Each was then re-fetched in the batch
above.

---

## 5. Limitations

- Apart from 2609.35473, every claim rests on fetched abstracts. Full texts were not read, so each
  proposed sentence is limited to what the abstract states. Numbers quoted (e.g. "50% to 0%", "160
  cells", "0.4M parameters") are copied from abstracts.
- The arXiv API searches metadata only. Recall is keyword-bound, and a paper that cites 2610.02344
  only in its body cannot be found this way.
- The R9 count (2.6-a) depends on the search date and on arXiv's phrase matching. It is evidence for
  "no longer rare", not a census.
- The anchors quote `related-work.md` as of commit 9912de6 (2026-11-30 09:59 local), which corrected the lung-ultrasound sentence while this addendum was being written. If the draft changes first,
  re-locate the anchors before applying.
- Every new ID needs a bib entry before typesetting. The suggested keys follow the bib file's naming
  rule and have not been added to `bibliography.bib`.
