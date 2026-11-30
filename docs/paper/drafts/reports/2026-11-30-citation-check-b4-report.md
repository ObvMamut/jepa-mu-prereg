# B4 report: two citation uses checked against the full text

Status: DONE. Read-only apart from this report. Raw fetches are in `scratchpad/fleet/B4/{a,b}/`
(`atom.xml`, `p.html`, `p.txt`). Requests were 4 s apart, with a generic User-Agent.

## 0. Fetches

| ID | Atom API title | Version | Dates | Comment | Full text |
|---|---|---|---|---|---|
| arXiv:2501.18452 | Clustering Properties of Self-Supervised Learning | v2 | published 2025-01-30, updated 2025-05-11 | Accepted at ICML 2025 | `arxiv.org/html/2501.18452` served v2 (header "arXiv:2501.18452v2 [cs.LG] 11 May 2025") |
| arXiv:2609.35473 | Handwritten Text Recognition Lives in the High-Pixel Variance Subspace | v2 | published 2026-09-28, updated 2026-10-16 | Accepted at NeurIPS 2026 | `arxiv.org/html/2609.35473` served v2 |

Both Atom API fetches were made on 2026-11-30 at about 12:32Z.

Counts:

| ID | supported | partly | unsupported | proposed edits |
|---|---|---|---|---|
| 2501.18452 (the two asked uses, plus the prereg ruling already made) | 2 (prereg l.1744, by the controller; landscape l.132) | 1 (experiment-design l.261) | 0 | 5 (1 asked, 2 mirrors, 2 other research files) |
| 2609.35473 (U1 to U9 in §2, grouped uses in the paper drafts) | 6 | 3 | 0 | 5 |

Total proposed edits: 10. I changed no file.

---

## 1. arXiv:2501.18452 (ReSA, ICML 2025)

### What the full text says (everything relevant)

- **App. B.3, "Details in evaluating CIFAR-10/100"** (the only timing statement in the paper):
  "we adopt the same linear evaluation protocol as in W-MSE ... and INTL ...: training a linear
  classifier for 500 epochs on each labeled dataset using the Adam optimizer, without data
  augmentation. The learning rate is exponentially decayed from 10^-2 to 10^-6 and the weight decay
  is 5x10^-6. Under these settings, a single-GPU evaluation takes under one minute—substantially
  faster than the protocol in solo-learn (da Costa et al., 2022), which can take tens of minutes."
- **App. B.3, "Details in evaluating ImageNet-100/1K"** and **Table 9** ("Optimal learning rate
  (lr) for training linear classifiers", rows ImageNet-100 / ResNet-18 / batch 128 / lr 5;
  ImageNet / ResNet-50 / 256 / 10; ImageNet / ResNet-50 / 1024 / 40; ImageNet / ViT-S/16 / 1024 /
  0.03): "when using different pretraining datasets, encoders, or batch sizes, the optimal learning
  rate for evaluation varies accordingly."
- The paper does not name the GPU, does not say whether feature extraction is inside the "under one
  minute", and tests only CIFAR-10/100 (no STL-10). The timing is for ResNet-18 features and 500
  epochs on a fixed set of features.
- The paper does not say that cheaper probe settings "reach the same conclusions". It says its
  protocol makes the solo-learn models "degrade noticeably", so it reports the official numbers in
  its Table 1 instead.

### Use A: `research/literature/00-landscape.md:132`

Our sentence (table row "Representation-quality metrics"): "sub-minute CIFAR probes (2501.18452)".

Paper: App. B.3, quoted above ("a single-GPU evaluation takes under one minute", CIFAR-10/100,
500 epochs).

**Verdict: SUPPORTED.** The row is a survey of what others have run cheaply, and this is what the
paper states. Optional hardening, not needed: "a CIFAR-10/100 linear probe takes under a minute on
one GPU (2501.18452, App. B.3)". No edit proposed.

### Use B: `research/question/experiment-design.md:261`

Our sentence: "3 probe seeds, sub-minute per fit at our scale (2501.18452)."

Paper: the same App. B.3 sentence.

**Verdict: PARTLY.** The paper supports "under a minute on one GPU for 500 epochs of linear
probing on CIFAR-10/100 features". It does not support "at our scale". Our probe differs on four
points:
1. our encoder (a ViT-class backbone, not ResNet-18);
2. our protocol (100 epochs, AdamW, batch 1024, pinned LR grid);
3. our device (04-evaluation §2 puts linear probes on CPU, float32, 4 threads, so the paper's
   "single-GPU" does not carry over);
4. the paper does not say that feature extraction is included in its figure.

The wording is a plausible extrapolation, not a finding of the paper. The repo has its own
measured cost: `docs/architecture/04-evaluation.md:230` says the 2,664 linear fits are "1.6 to 7
hours of CPU work", which is about 2 to 10 s per fit. I did not re-derive that figure and did not
check where it comes from (it names "digest A §0"). Use it only if the controller confirms it.

**Proposed replacement for ED:261** (same text at `docs/architecture/02-training.md:651` and
`docs/architecture/04-evaluation.md:130`, edits E1b and E1c):

> 3 probe seeds. A probe fit is cheap: a published CIFAR-10/100 protocol (500 epochs of linear
> classification on frozen ResNet-18 features) reports under one minute on one GPU (2501.18452,
> App. B.3), and ours are CPU-side (04 §2). Why fixed:

Shorter form for the two table cells: "sub-minute per fit in a published CIFAR protocol
(arXiv:2501.18452, App. B.3); our fits run on CPU (§2 Device row)".

### Use C: `prereg/preregistration.md:1744` (already ruled, re-confirmed)

Our sentence: "the optimal probe LR shifts with the pretraining setup (arXiv:2501.18452)".

Paper: App. B.3 and Table 9, quoted above. **SUPPORTED** (confirms the controller's ruling). The
scope is the ImageNet linear-evaluation protocol of one method (ReSA), on three encoders and
three batch sizes. It is a good citation for "optimum shifts with dataset, encoder and batch
size". It is not a test of arm-asymmetry in a JEPA-versus-scratch comparison, so "one global LR
would favour whichever arm it suits" is our inference from the paper's finding. That is
acceptable as written ("so ... would"). The same applies to 04-evaluation l.134 and
99-redteam l.113.

### Paper-drafts grep (`git grep 2501.18452 HEAD`, worktree paper-drafts)

No paper-draft prose (methods, intro, related-work, discussion, outline) cites it. All hits are
reports (`methods-protocol-report.md:240,256`, `p4-gate-decision-page.md:855,886`) or
architecture, research or prereg files. The methods-protocol report says the draft explains the
grid without this citation, so nothing needs changing in the paper text.

### Other uses found by the same grep (not asked, checked against the same text)

| Location | Our wording | Verdict | Edit |
|---|---|---|---|
| `docs/architecture/02-training.md:651`, `docs/architecture/04-evaluation.md:130` | "sub-minute per fit at our scale" | PARTLY (as Use B) | E1b, E1c: same replacement as E1a |
| `research/literature/07-evaluation-protocols.md:227` | "on CIFAR-10/100 or STL-10 a 500-epoch linear probe takes under a minute on one GPU" | PARTLY: STL-10 is not in the paper | E2: delete ", or STL-10" or write "CIFAR-10/100 (and, by extension, STL-10)" |
| `research/literature/07-evaluation-protocols.md:110` | "2501.18452 reports much cheaper probe settings reach the same conclusions" | UNSUPPORTED: nothing like it in the paper. The paper's only remark on solo-learn's protocol is that models "degrade noticeably" under its protocol. | E3: replace with "2501.18452 shows that its optimal probe LR changes with pretraining dataset, encoder and batch size (Table 9), so probe settings are conventions that need a per-setting sweep" |
| `07-evaluation-protocols.md:104-105` | "optimal probe learning rate shifts ... so probe hyperparameters still need a small sweep per setting"; the timing was "via search snippet" | SUPPORTED. The snippet is now verified against App. B.3. | none |
| `research/question/candidates.md:149,188`, `research/gaps/gap-analysis.md:101`, `hunter-A.md:162` | "probes sub-minute (2501.18452)" | PARTLY, same as Use B. These are dated research records, so leave them, as the project does. | none |
| `hunter-B.md:205` | "probes cost minutes at this scale" | SUPPORTED | none |
| `research/question/reviews/review-1-mu-preflight-gauge.md:115` | "'probes sub-minute' cites CIFAR linear probes. True for frozen linear probes" | SUPPORTED for the paper's scope | none (dated review) |

---

## 2. arXiv:2609.35473 (HTR and the variance subspace)

### Every use found

`git grep -n 2609.35473 HEAD` in paper-drafts, plus `research/`. In `research/` the only hits are in
`results/`-style audit files and `docs/audits/g4/*`; `research/` itself has none. Uses that make a
claim about the paper:

1. `docs/paper/drafts/introduction.md:95-98` (the "accounts of domain fit" sentence)
2. `introduction.md:46-49` (provenance note)
3. `related-work.md:156-169` (§2.2 mirror case)
4. `related-work.md:213-217` (§2.3 collapse on transplant)
5. `related-work.md:268-272` (§2.3 third account)
6. `related-work.md:312-320` (§2.4 R² statistic)
7. `related-work.md:526-528` (§2.6 positioning, the same claim as use 1)
8. `discussion.md:732` ("empirical domain-fit accounts")
9. `docs/paper/outline.md:659` and `docs/paper/branch-map-v2-evidence/intro-notes.md:44` ("domain-fit accounts exist / both propose domain-fit accounts")
10. Provenance blocks: `related-work.md:14-22, 42-46`, `discussion.md:70`.

Facts that matter for the intro versus related-work disagreement on whether the full text was read:

- `introduction.md:46-49` says "Each use was checked against the fetched abstract ... The
  exception is 2609.35473 (†), cited here from its fetched abstract. The full-text read that gate 4
  left open was done on 2026-11-30 (`related-work-addendum-2026-11-30.md`). It confirms this
  use". The note is internally inconsistent. It says "cited from its fetched abstract" and also
  "the full-text read confirms this use". It no longer says "unread".
- `related-work.md:42-46` says sentences naming its results table or an appendix "rest on the
  addendum's full-text read of v2".
- I have now read the v2 HTML in full (all sections and appendices), so every claim below is checked
  against the paper and no longer against the addendum's account of it.

### What the paper actually says (anchors used below)

- **Abstract (arXiv metadata, as fetched from the Atom API):** "pixel-grounded SSL achieves the
  lowest CER on every benchmark and both frozen probes, exposes per-position character information
  that other families recover only through the readout, and is the only family to benefit from
  pretraining on real handwriting." The HTML abstract is worded differently ("produces the lowest
  CER on every benchmark and every probe ... is the only family that benefits from real-data
  pretraining").
- **Names:** the paper calls its own account a "structural account" (§3, §5.3, §6) and calls the
  R²-gap "a geometric property". It tests the prediction across six methods.
- **§3 and Fig. 1:** BiLSTM-CTC probes on top-K and bottom-K pixel-PCA reconstructions (trained with
  transcription labels).
- **Table 1** (§5.1-5.2, "Real-pretrained encoders", BiLSTM-CTC CER %, mean over six benchmarks):
  MAE 5.5, SimMIM 8.7, V-JEPA-2 10.6, SigLIP 14.5, I-JEPA 14.7, MoCo-v3 19.2. MAE is lowest in
  every benchmark column. **On Parzival, V-JEPA-2 (4.1) beats SimMIM (4.3).** App. E: "On Parzival,
  V-JEPA-2 ranks second at 25%, 50%, and 100% labels".
- **§5.1 and Fig. 3:** the only per-regime numbers are the mean CER. "Only pixel-grounded SSL
  benefits from real-data pretraining": the Δ values are synth-to-real shifts (MAE -2.9 pp, SimMIM
  -3.8 pp, and the other four worse).
- **§5.4 and Table 2:** "Test CERs (%). ... Superscripts: improvement (-pp) over encoder-frozen
  (stages 1+2)". The printed means are the full fine-tuning values: no-SSL "Random init." 5.7
  (one number, no superscript); MAE 4.5(-0.6), SimMIM 8.1(-1.1), I-JEPA 12.5(-0.7), V-JEPA-2
  9.5(-1.0), SigLIP 15.0(-0.4), MoCo-v3 8.4(-0.9). The encoder-frozen values are printed value
  plus superscript (MAE 5.1, which the text confirms: "MAE achieves 5.1% mean CER, lower than
  CRNN (5.5%), DTrOCRB (5.6%), and the no-SSL control (5.7%)"). **App. G:** "The SSL methods and
  the no-SSL Random init. row are likewise trained from scratch using the common backbone except
  for the SSL pretraining stage."
- **App. B.3 "Instance normalisation matters":** "Per-patch instance normalisation of the EMA
  targets is essential: without it, both I-JEPA and V-JEPA-2 collapse early in training on HTR
  data. The loss saturates near zero within a few thousand steps ... the encoder's outputs become
  low-rank and effectively constant across patches. We observed this collapse consistently on both
  synthetic and real handwriting". Input is "a 1D sequence of T=256 full-height vertical patches".
  No ablation numbers are given.
- **§5.3, Fig. 4:** "Within every encoder, datasets with higher R2-gap have lower CER"; the R²-gap is
  computed on frozen encoders from matched-variance top and bottom pixel-PCA projections at
  p in {0.10, 0.25, 0.50, 0.75, 0.90}, "integrated across thresholds p"; Spearman ρ per panel;
  there are six data points per panel (six datasets).
- **Limitations:** "a single encoder scale (ViT-B) and a single seed per experiment", Latin script
  only, other tasks untested. App. H: one RTX 5090, about 2,500 GPU-hours.

### Use-by-use verdicts

**U1. `introduction.md:95-98`.** Our sentence: "The accounts of domain fit proposed so far are
empirical, confined to one application area, and mostly choose between self-supervised objectives
rather than between pretraining and training from scratch [arXiv:2603.22649; arXiv:2609.35473†]."
Paper: §3 and §6 call it "a structural account"; Limitations ("Latin-script only", other tasks
"untested"); §4 and Table 2.
**PARTLY.** "Confined to one application area": supported. "Mostly choose between SSL objectives":
supported (six objectives; the no-SSL row in Table 2 is a control, and the paper draws no
conclusion from it). "Empirical": not accurate for this paper, which proposes a mechanism (signal
located in high-variance pixel directions) and tests a prediction from it. This is the same
point as review-r2 O12, and related-work already dropped the word (rw:526). I have not read
2603.22649, so the edit leaves it out of scope.
*Edit F1:* "The accounts of domain fit proposed so far are each confined to one application area
and mostly choose between self-supervised objectives rather than between pretraining and training
from scratch".

**U2. `introduction.md:46-49` (provenance note).** Our sentence: "cited here from its fetched
abstract. The full-text read that gate 4 left open was done ... It confirms this use: the paper's
statistic is read from trained encoders, it predicts CER rather than benefit over scratch, and
its 'benefit' means the choice of pretraining data."
Paper: §5.3 (R²-gap from frozen trained encoders; target CER); §5.1 and Fig. 3 (benefit = synth to
real).
**SUPPORTED** (all three facts). The note contradicts itself on provenance.
*Edit F2:* replace "cited here from its fetched abstract. The full-text read that gate 4 left
open was done on 2026-11-30 (`related-work-addendum-2026-11-30.md`). It confirms this use:" with
"read in full (abstract and the v2 full text) on 2026-11-30 (`related-work-addendum-2026-11-30.md`
§1, re-checked against the HTML in the B4 report). The full text confirms this use:". Also change
the earlier "Each use was checked against the fetched abstract" to "Each use was checked against the
fetched abstract, and for 2609.35473 against the full text".

**U3. `related-work.md:156-169` (§2.2).** Our sentences: "A matched comparison of six methods on
six benchmarks, with full labels, found pixel-reconstruction pretraining ahead of JEPA-style and
contrastive pretraining on every benchmark under both frozen probes ... In its results table,
under both decoder configurations, both JEPA variants end with a higher mean character error rate
than the same backbone trained through that pipeline with no self-supervised stage. Three of the
other four methods do too, and only masked autoencoding ends below that baseline. This is our
reading of a single-seed table."
Paper: Table 1, App. E, Table 2, App. G (above).
**PARTLY.** The numbers hold. The wording overreaches in three places.
(a) "Pixel-reconstruction pretraining ahead ... on every benchmark" is true for the best pixel
method (MAE) only. SimMIM is behind V-JEPA-2 on Parzival under the BiLSTM probe (4.3 against 4.1).
The abstract says "pixel-grounded SSL achieves the lowest CER", meaning MAE. The per-benchmark
evidence is Table 1 only, for encoders pretrained on the real handwriting.
(b) "Under both decoder configurations": Table 2 prints one set of means (full fine-tuning) and
one no-SSL number (5.7), and does not say which configuration that number belongs to. The
encoder-frozen means exist only as printed value plus superscript. JEPA is above 5.7 in both
(full 9.5 and 12.5; frozen 10.5 and 13.2), and the paper's own text compares frozen MAE (5.1)
with the same 5.7. A frozen random-init encoder is not a defined control, so only the
full-fine-tuning comparison is matched.
(c) "Three of the other four": checked. SimMIM 8.1 (frozen 9.2), MoCo-v3 8.4 (9.3), SigLIP 15.0
(15.4) are all above 5.7; only MAE (4.5; 5.1) is below.
*Edit F3 (replacement for the two sentences, keeping the closing "This is our reading ..."):*
> A matched comparison of six methods on six benchmarks, with full labels and encoders pretrained
> on the real handwriting, found masked autoencoding (MAE), the best of the two pixel-reconstruction
> methods, ahead of every JEPA-style and contrastive method on every benchmark under both frozen
> probes [arXiv:2609.35473†, `garridomunoz2026handwritten`]. The same study also reports a full
> recognition pipeline, which adds a language-model decoder. In its results table, after full
> fine-tuning, both JEPA variants end with a higher mean character error rate than the same
> backbone trained through that pipeline with no self-supervised stage (V-JEPA 2 9.5% and I-JEPA
> 12.5%, against 5.7%). Three of the other four methods also end above it, and only masked
> autoencoding ends below. The encoder-frozen figures implied by the table's superscripts rank the
> same way. This is our reading of a single-seed table, and the paper draws no conclusion from
> that row.

Drop the numbers if the integration rule is to keep numbers out of related work. They are the
paper's, not ours, so the interim-results rule does not apply to them.

**U4. `related-work.md:213-217` (§2.3 collapse).** Our sentence: "When I-JEPA and V-JEPA 2 were
adapted to handwriting lines, read as one-dimensional sequences of vertical patches, both
collapsed early in training unless their EMA targets were instance-normalised per patch
[arXiv:2609.35473, `garridomunoz2026handwritten`, Appendix B.3]."
Paper: App. B.3 "Instance normalisation matters" (quoted above); §4.1; B.4.
**SUPPORTED** (including the pinpoint). One caveat for the reader: it is a reported observation,
with no ablation table or collapse metric, so "was reported to collapse" would be marginally more
exact. No edit required. Optional: "both were reported to collapse".

**U5. `related-work.md:268-272` (§2.3 third account).** Our sentence: "On handwriting the relation
inverts: the signal sits in the high-variance directions, and pixel reconstruction is the
objective that transfers best [arXiv:2609.35473]."
Paper: §3 and Fig. 1; §5.1; §6.
**SUPPORTED.** The following sentences, "This account is qualitative and decided one domain at a
time, and the analyses behind it use labels to locate the signal", are also right: the PCA probes
are trained with transcription labels (§3, App. A).

**U6. `related-work.md:312-320` (§2.4 R² statistic).** Our sentences: "linear maps are fitted from
high- and from low-variance projections of the input to the features of the trained, frozen
encoder, and the statistic is the gap between their R². Across six datasets, this gap tracked
character error rate within each of six self-supervised methods ... It needs a trained encoder ...
its target is an absolute error rate, not a benefit over training from scratch. The study's
abstract also calls pixel-grounded methods 'the only family to benefit from pretraining on real
handwriting'. In the full text, that benefit is the change from synthetic to real pretraining data,
not pretraining against none."
Paper: §5.3 and Fig. 4; §5.1 and Fig. 3.
**SUPPORTED.** Two small precision points. (i) Each panel has six points (one per dataset), so
"tracked" rests on six-point rank correlations per method. (ii) The quoted phrase is the wording of
the arXiv metadata abstract; the paper's own abstract and §5.1 say "the only family that benefits
from real-data pretraining". The meaning is the same, but a verbatim-quote check on the PDF would
fail.
*Edit F5 (optional, minor):* "The study's arXiv abstract also calls ..." in place of "The study's
abstract also calls ...".

**U7. `related-work.md:526-528` (§2.6).** "Relative to the accounts of domain fit, which are
confined to one application area at a time and mostly compare self-supervised objectives rather
than pretraining against training from scratch". **SUPPORTED** (this is the corrected form of U1;
"empirical" is already gone).

**U8. `discussion.md:732`.** "the empirical domain-fit accounts proposed so far [arXiv:2603.22649;
arXiv:2609.35473†] are untouched". **PARTLY:** same word as U1.
*Edit F4:* "the domain-fit accounts proposed so far [...] are untouched".

**U9. `outline.md:659`, `intro-notes.md:44`, `discussion.md:70`, `related-work.md:42-46`.** "Domain-fit
accounts exist", "both propose domain-fit accounts", "used only as the introduction uses it".
**SUPPORTED.** The note at `related-work.md:42-46` stays correct. The claim in the integration
report ("full-text claims are second-hand, could not re-read") is now closed: every claim
checked against the v2 HTML text.

### Resolution of the intro versus related-work disagreement

Both files now agree that the full text was read. The remaining defect is the internal
contradiction in `introduction.md:46-49` (edit F2). After F2 the three provenance notes (intro,
related-work, addendum) say the same thing: read in full on 2026-11-30, v2.

### Not checked

- `2603.22649` and `2402.11337` (cited next to it): out of scope.
- The addendum's claims about 2609.35473 in `related-work-addendum-2026-11-30.md` all match the text
  (Table 2 means 9.5 to 13.2 against 5.7, single seed, App. B.3, §5.3 Fig. 4, categories cs.CV and
  cs.LG, NeurIPS comment), apart from the points in U3 and U6.
- I did not open the PDF. All claims come from the v2 HTML, whose header and the Atom API both
  report v2.

## 3. Edit list (all proposals; nobody has applied them)

| # | File and line | Change |
|---|---|---|
| E1a | `research/question/experiment-design.md:261` | replacement wording (§1 Use B) |
| E1b | `docs/architecture/02-training.md:651` | same wording in the "Cost" cell |
| E1c | `docs/architecture/04-evaluation.md:130` | same wording in the "Cost" cell |
| E2 | `research/literature/07-evaluation-protocols.md:227` | remove "or STL-10" |
| E3 | `research/literature/07-evaluation-protocols.md:110` | replace the "same conclusions" claim |
| F1 | `docs/paper/drafts/introduction.md:95-98` | drop "empirical" |
| F2 | `docs/paper/drafts/introduction.md:46-49` | provenance wording consistent with the full-text read |
| F3 | `docs/paper/drafts/related-work.md:156-169` | replacement text (U3) |
| F4 | `docs/paper/drafts/discussion.md:732` | drop "empirical" |
| F5 | `docs/paper/drafts/related-work.md:~318` | "arXiv abstract" attribution (minor, optional) |
