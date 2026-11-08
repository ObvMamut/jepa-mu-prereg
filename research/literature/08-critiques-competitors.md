# Critiques & competing approaches: where JEPA's claimed advantages are contested

Slice survey for the JEPA research project. Compiled 2026-11-08 from live arXiv API queries
(`all:"joint-embedding predictive"`, `all:JEPA`, targeted `abs:` queries, and `id_list`
verification calls) plus web discovery. Every arXiv ID below was returned by an arXiv API
response fetched during this survey session; abstracts are the primary source unless an
ar5iv full-text fetch is noted. "Compute used" reflects only what the abstract/fetched text
states.

Context for several entries: a large fraction of the 2026 critique literature targets
**LeWorldModel (LeWM)** — the end-to-end JEPA world model built on LeJEPA's SIGReg
isotropic-Gaussian anti-collapse regularizer (LeJEPA: arXiv:2511.08544) — because it is the
first widely reproduced small-scale, from-pixels JEPA world model. Critiques of LeWM are
therefore critiques of the currently most practical JEPA recipe, which is also the recipe
closest to what a 4GB-VRAM project would run.

---

## 1. Flat negative results: domains where JEPA objectives lose

### Are Joint-Embedding Predictive Objectives Effective for Longitudinal EHRs? (arXiv:2610.29528, 2026-10)
- **Claim:** On MIMIC-IV electronic health records, three JEPA formulations all train stably without collapse yet **consistently underperform standard masked language modelling** for patient-sequence representation.
- **Method:** Transformer encoders pretrained on longitudinal EHR event sequences; JEPA variants predict latent targets, baseline reconstructs masked events; downstream clinical prediction probes.
- **Compute:** not stated (abstract only).
- **Limitations/open problems:** authors find "target size, not target heterogeneity, increases prediction error, yet reducing the target size does not" close the gap — i.e. *why* latent prediction loses here is unresolved. Open question: which data modalities actually reward latent-space targets.

### Does Joint-Embedding Predictive Architecture Pretraining Help Time Series Forecasting? (arXiv:2609.31680, 2026-09)
- **Claim:** Across nine backbones and eleven forecasting benchmarks, one JEPA instantiation produces "consistent gains for some architectures and consistent degradation for others, even on the same dataset" — the benefit is a property of the backbone pairing, not of JEPA itself.
- **Method:** Large-scale cross-architecture evaluation (the most extensive for time-series JEPA to date): identical JEPA pretraining applied over temporal and spatio-temporal forecasting backbones, compared with no-pretraining baselines.
- **Compute:** not stated (abstract only), but 9 backbones x 11 benchmarks implies many small runs rather than one large one.
- **Limitations/open problems:** "evidence on their benefits remains mixed"; the field lacks a predictor of *when* JEPA pretraining transfers. Single JEPA instantiation tested.

### Which Pretext Task Transfers? Self-Supervised Pretraining Objectives for Lung Ultrasound (arXiv:2609.16551, 2026-09)
- **Claim:** Matched-everything comparison (same backbone, corpus, schedule, probes) of contrastive (MoCo) vs masked reconstruction (VideoMAE) vs V-JEPA: V-JEPA wins in-distribution (65.4 vs MoCo 42.1 balanced accuracy on POCUS) but **falls to near chance (35.1 ± 4.9) on the independently acquired out-of-distribution dataset where MoCo is best (62.7)** — the ranking fully reverses under distribution shift.
- **Method:** Pretrain on COVID-BLUeS lung-ultrasound videos; frozen-encoder linear/kNN/attentive probes at 5–100% label budgets; patient-level cross-validation on POCUS plus held-out Mendeley-Uganda data.
- **Compute:** not stated (abstract only); single-domain video corpus, so small by SSL standards.
- **Limitations/open problems (stated):** "POCUS probe accuracy alone does not identify the objective that transfers best across datasets" — in-distribution probing is a misleading model-selection signal.

### Asleep at the Wheel: JEPA's Limitations in Evaluating Novel Driving Data (arXiv:2608.01336, 2026-08)
- **Claim:** Using a frozen V-JEPA encoder's prediction error as a "novelty" score for triaging driving clips *appears* highly effective, but the apparent success "is actually a domain-shift consequence": on a fair single-dataset benchmark the mechanism collapses.
- **Method:** Frozen V-JEPA + lightweight predictor head reconstructing masked clip embeddings; clips with high embedding prediction error flagged as interesting; evaluated cross-dataset vs within-dataset.
- **Compute:** not stated (abstract only); frozen-encoder + small head, so cheap.
- **Limitations/open problems:** JEPA prediction error conflates "semantically novel" with "out-of-domain"; a negative result for the popular idea of JEPA-loss-as-curiosity/novelty signal.

### Is the reconstruction loss culprit? An attempt to outperform JEPA (arXiv:2603.14131, 2026-03)
- **Claim:** On a controlled linear-dynamical-system testbed, JEPA's apparent robustness-to-noise advantage over autoencoders is largely an artifact of "asymmetries in objectives and bottleneck/component-selection effects"; a **gated predictive autoencoder matches or outperforms JEPA** across noise levels.
- **Method:** "TV-series" toy LDS with known latent state and one noise parameter; diagnostics vs PCA baselines isolate why AEs fail; a gating mechanism lets the AE select predictable components, mimicking over-parameterized PCA's feature selection.
- **Compute:** not stated; toy-scale by construction (ideal to reproduce on 4GB).
- **Limitations/open problems:** toy testbed only; but it directly challenges the causal story "reconstruction loss ⇒ bad features," relocating the advantage to feature *selection*, which reconstruction models can also be given.

### Opinion: Learning Intuitive Physics May Require More than Visual Data (arXiv:2512.06232, 2025-12)
- **Claim:** A V-JEPA pretrained on SAYCam (developmentally realistic egocentric video, 0.01% of SOTA data volume) shows no significant gain on IntPhys 2 (~0.50, chance level) — "varying visual data volume and distribution alone may not be sufficient" for intuitive physics.
- **Method:** Pretrain V-JEPA on SAYCam; evaluate violation-of-expectation accuracy on IntPhys 2; compare against models trained on far more data (0.52–0.54, also ~chance).
- **Compute:** not stated (abstract only); SAYCam-scale pretraining is small.
- **Limitations/open problems:** directly tempers the widely cited claim (arXiv:2502.11831) that intuitive physics "emerges" from V-JEPA pretraining; the emergence result may be benchmark-dependent (easy IntPhys vs hard IntPhys 2).

---

## 2. Documented blind spots: information JEPA training provably or measurably discards

### Frozen in a Frame: The Velocity Blind Spot in JEPA World Models (arXiv:2610.04585, 2026-10)
- **Claim:** Single-frame JEPA world models have a *structural* blind spot: a motion-blur-free render depends only on configuration, so "a single-frame embedding carries no velocity information, for any encoder" — confirmed on official released LeWM checkpoints (velocity probes at/below chance on PushT, Reacher, Cube, TwoRoom while position probes hit R² ≈ 0.95).
- **Method (ar5iv full text fetched):** RateIdent, a three-stage diagnostic (probe ladder, kill experiment, planning); TI-JEPA fix splits the latent into a pose code plus explicit finite-difference motion code; measurability proof is architecture-independent.
- **Compute:** small — from-scratch ViT-Tiny/14 (hidden 192, depth 12) + 6-layer AdaLN predictor at 224², plus a small-CNN family; all runs sequential on a single 46GB GPU; CartPole/Pendulum official-scale results from one run per arm.
- **Limitations/open problems (stated):** real-PushT downstream planning is "a null result: no evidence for or against the planning claim at this scale and compute budget"; positive planning results scoped to three controlled synthetic environments.

### Preserving Unstable Modes Through Inverse Dynamics in JEPA World Models (arXiv:2610.07540, 2026-10)
- **Claim:** "Next step prediction combined with anti-collapse regularization does not guarantee that controllable unstable modes are preserved: the training loss can be minimized while these modes are collapsed, making stabilization from the learned representation impossible."
- **Method:** Analysis + experiments on visually observed unstable control systems; adds an inverse-dynamics (action-reconstruction) auxiliary loss to force control-aware representations.
- **Compute:** not stated (abstract only).
- **Limitations/open problems:** JEPA's loss is indifferent to exactly the fast, hard-to-predict modes control cares about; anti-collapse regularizers (incl. SIGReg-style) do not fix this.

### The Predictability Bias of Joint-Embedding Predictive Learning in Medical Imaging (arXiv:2610.13237, 2026-10)
- **Claim:** JEPA's point prediction "cannot reproduce variation that the context does not resolve"; in CT, predictable anatomy is preserved (Skill 0.921→0.873 through the predictive pathway) while **sporadic pathology — the clinically decisive content — is systematically pulled toward normal** (0.388→0.271; pathology moved 34.7% toward matched controls).
- **Method:** TAP-JEPA, ViT-B/3D trained on 113,611 CT volumes (competitive with SOTA CT encoders), then an audit replaying the exact training-time masking/teacher/predictor computation to quantify what prediction does to pathology vs anatomy representations.
- **Compute:** 113,611 CT volumes, ViT-B 3D — large-scale (GPU count/hours not stated in abstract).
- **Limitations/open problems:** names the general constraint "predictability bias": JEPA regresses toward the conditional mean, suppressing rare, context-unresolvable signal. (Counterpoint: arXiv:2610.27364, "Predictive Closure," shows set-level relationships can rescue individually unpredictable features — when the critique binds is open.)

### Tracking Is Not Permanence: What Video World Models Keep of a Hidden Object (arXiv:2610.07355, 2026-10)
- **Claim:** In frozen V-JEPA 2, object permanence lives in the **encoder but not the predictor**: the encoder keeps a hidden container's contents decodable for 3.5 s, while the predictor's output contains the hidden ball in only 2% of scenes 0.5 s after occlusion; a moving hidden object is lost within 0.3 s.
- **Method:** Hide an object from the predictor, compare its prediction for the hidden region against encoder representations of two worlds differing only there; targeted predictor-only fine-tuning (3k steps on synthetic containers) installs the permanence prior (0.05→1.00) and lifts IntPhys-2019 84.2%→93.3% — but a container-free curriculum gives the same lift, "and which training habit the benchmark credits changes with its scoring rule."
- **Compute:** frozen pretrained V-JEPA 2 (incl. ViT-H variants) + 3k predictor-only steps — analysis-scale, cheap beyond the released checkpoints.
- **Limitations/open problems:** benchmark scores (IntPhys) credit different "habits" under different scoring rules; intuitive-physics claims for V-JEPA depend on which component (encoder vs predictor) is probed and how.

### Motion-guided Contrastive Regularization For Latent World Models (arXiv:2611.06901, 2026-11)
- **Claim:** Identifies **static collapse** — the encoder keeps episode-specific static content and suppresses manipulation-relevant state changes — and shows it "can persist despite regularizers such as SIGReg"; randomized backgrounds substantially degrade LeWM-style planning on OGBench-Cube while the task is unchanged.
- **Method:** Controlled background-randomization study; fix is a *contrastive* term comparing predicted latent transitions with candidate same-episode transitions.
- **Compute:** not stated (abstract only); OGBench-scale (small).
- **Limitations/open problems:** distributional (Gaussian-matching) regularization is orthogonal to *which* information survives; notable that the repair is contrastive — the supposedly superseded paradigm. (Same conclusion from a different angle: arXiv:2609.23881 shows vanilla JEPA's slow-feature bias suppresses dynamic content.)

### Keeping JEPA World Models Plannable When Little of the Frame Moves (arXiv:2610.03137, 2026-10)
- **Claim:** A LeWM that solves PushT succeeds on **under 1% of trials** on SLIM (multi-object pushing with paired visual/language goals); probes locate the failure in the encoder: "its latent is nearly action-insensitive, neither pusher nor object positions can be decoded, and rollouts are no better than copying the current latent forward."
- **Method:** New SLIM benchmark; probe-based failure localization; one inverse-dynamics auxiliary loss (shared head, discarded at test) restores all probes and lifts success 0.003→0.35.
- **Compute:** not stated (abstract only); LeWM-scale (small, single-GPU class).
- **Limitations/open problems:** JEPA world-model success on single-object benchmarks (PushT) does not transfer to scenes where the task-relevant signal is a small fraction of pixel variance; 0.35 is still far from the scripted controller's 100%.

### JEPA Learns What the Mask Leaves Unrecoverable (arXiv:2609.32481, 2026-09)
- **Claim:** JEPA's notorious masking sensitivity is explained by a measurement-theoretic account: targets recoverable by a low-level prior admit a shortcut "the moving-average target encoder can make self-consistent"; what forces semantic features is the coarse-scale content the mask leaves unrecoverable. Strip masks (equal area/contiguity to blocks) land at 40.3% linear top-1 on ImageNet-100 vs 64.3% for blocks.
- **Method (ar5iv full text fetched):** Wavelet null-space score computed before training; 151 pretraining runs testing predictions; frozen-target ablation shows the 19-point random-vs-block gap closes to 1.5 without the EMA teacher; pixel targets span 7 points where latent targets span 25.
- **Compute:** small-scale and explicit — I-JEPA ViT-S/16 on ImageNet-100 and V-JEPA-style ViT-S on UCF101 (200 epochs), single-GPU runs on H100/RTX 5090; notes up to 4-point differences between GPU types for identical configs.
- **Limitations/open problems:** JEPA results are strongly mask-geometry-dependent and even GPU-type-dependent at this scale; latent targets amplify masking sensitivity relative to pixel targets (25 vs 7 points).

---

## 3. Evaluation critiques: the metrics that make JEPA look good

### One-Step Prediction Fidelity Is a Poor Proxy for Planning Performance in JEPA World Models (arXiv:2610.19375, 2026-10)
- **Claim:** Latent world models are "routinely selected, checkpointed and ablated on one-step prediction loss"; moving that metric by fine-tuning and measuring goal-conditioned planning on the same checkpoints shows the assumed correlation fails.
- **Method (ar5iv full text fetched):** Frozen-decoder protocol reporting one-step error in physical units, decomposed into encoder-held vs predictor-added parts; per-epoch ladders; 3 training seeds, paired planning seeds, 3 continuous-control environments on a recent end-to-end JEPA world model.
- **Compute:** one 15M-parameter architecture, three low-dimensional simulated environments — exactly 4GB-feasible scale (authors: "we characterize a neighbourhood rather than the space of world models").
- **Limitations/open problems (stated):** scope limited to one architecture family/planner; but the message generalizes: JEPA's native loss is uninterpretable and unreliable for model selection.

### When Graph-JEPA Learns the Wrong Thing: Diagnosing and Repairing Category-Conditional Collapse (arXiv:2608.20516, 2026-08)
- **Claim:** The two near-universal JEPA health checks — linear probing and effective rank — "both read healthily while the representation carries zero usable instance information" (probe accuracy 0.871, effective rank 18–47, yet retrieval recovers 0.00 of 14.4 bits; MRR at chance).
- **Method:** Graph-JEPA over 57,903 scientific-article subgraphs; three upper-bound controls rule out corpus/masking/pool/metric; failure traced to variance allocation (86% of variance on subgraph identity).
- **Compute:** not stated (abstract only); graph-scale (small).
- **Limitations/open problems:** after repairing, the metric saturates on a target with no structural information — a second silent failure. Evaluation for JEPA needs retrieval/information measures, not probes and rank alone.

### The Planning Limits of Latent World Models (arXiv:2609.39235, 2026-09)
- **Claim:** Across five frozen SSL backbones (V-JEPA 2, V-JEPA 2.1, VideoMAEv2, VideoPrism, DINOv2) with action-conditioned predictors, a world model "ranks actions reliably only for targets five to ten control steps ahead, whereas task goals lie 16 to 53 steps away"; an 81x larger predictor does not extend the range, and **the limit persists under perfect prediction** (real simulator: 92%→41% success as target moves 5→20 steps out).
- **Method (ar5iv full text fetched):** Frozen ViT-L encoders + trained predictors evaluated on Meta-World manipulation and BridgeData V2 real-robot data; action ranking at varying horizons.
- **Compute:** notably modest — predictor ≈5.5M params, batch size 4, one epoch, bf16, on a single NVIDIA L40S per configuration.
- **Limitations/open problems:** the binding constraint is the *goal-distance structure of latent space under planning*, not prediction quality — scaling the predictor cannot fix it; encoder choice (V-JEPA 2.1 most consistent) matters more than predictor size.

### Shared Is Not Enough: Predictor Width and Factor Readability Under Masked Latent Prediction (arXiv:2610.32562, 2026-10)
- **Claim:** In a fully known-factor simulator, I-JEPA (with its standard half-width predictor, the ViT-B proportions) reads out a shared factor at ~40% of SimCLR's score — but **widening the predictor to encoder width reverses the ordering at every seed** against both SimCLR and BYOL.
- **Method:** 0.7M-parameter encoders trained with I-JEPA, SimCLR, BYOL on identical view pairs; probe measures post-training readability of each generative factor; simulator and models released.
- **Compute:** tiny (0.7M params) — directly reproducible on 4GB.
- **Limitations/open problems:** standard JEPA hyperparameter conventions (narrow predictor) inherited from ViT-B may be *wrong at small scale*; contrastive-vs-JEPA rankings published at one predictor size do not generalize.

---

## 4. Contrastive / distillation methods vs JEPA

### Connecting Joint-Embedding Predictive Architecture with Contrastive Self-supervised Learning (arXiv:2410.19560, 2024-10)
- **Claim:** I-JEPA's EMA + stop-gradient machinery is **inadequate to fully prevent collapse and pattern-level mixing**; adding VICReg-style variance/covariance regularization (C-JEPA) stabilizes training and improves ImageNet results.
- **Method:** Theoretical + empirical analysis of I-JEPA's anti-collapse mechanism; C-JEPA integrates contrastive invariance-variance-covariance terms into the JEPA objective.
- **Compute:** not stated (abstract only); ImageNet-scale pretraining (NeurIPS 2024).
- **Limitations/open problems:** the "no negatives / no contrastive tricks needed" framing of I-JEPA was over-claimed; the fix is importing the competing paradigm's machinery.

### DUET-DINO: Simultaneous Cross-View World Modeling for Latent Planning in Robot Manipulation (arXiv:2609.10506, 2026-09)
- **Claim:** For fine-grained 7-DoF manipulation world models, "V-JEPA 2 wrist-view predictions underestimate visual dynamics induced by fine-grained actions, while DINOv3 predictions better capture action-conditioned scene changes, leading to stronger downstream planning."
- **Method:** Cross-view (side + wrist camera) action-conditioned latent world model trained from scratch on DROID/RoboArena over frozen features; encoder-family comparison V-JEPA 2 vs DINOv3.
- **Compute:** not stated (abstract only).
- **Limitations/open problems:** echoes the DINO-WM/DINO-world pattern — frozen non-JEPA encoders + trained predictors are a strong, often superior substitute for JEPA-pretrained video encoders in control. (Converging single-dataset evidence: arXiv:2509.21595 finds DINOv3 beats V-JEPA 2 on static-pose actions, V-JEPA 2 steadier on motion-dependent ones.)

### Pretext Matters: An Empirical Study of SSL Methods in Medical Imaging (arXiv:2603.22649, 2026-03)
- **Claim:** The JEA-vs-JEPA winner is predicted by the *spatial organization of the signal*: view-invariant joint-embedding (DINO-style) wins when informative signal is spatially localized (histopathology); JEPA wins when it is globally structured (liver ultrasound anatomy).
- **Method:** Matched SSL comparison across two modalities with distinct noise profiles; learned-feature relevance independently validated by board-certified radiologists and pathologists.
- **Compute:** not stated (abstract only).
- **Limitations/open problems:** no universal SSL objective; gives a concrete, testable selection rule (signal locality) for choosing JEPA vs contrastive per dataset.

### The JEPA Predictor: A Transferable Operator for Occluded Feature Completion (arXiv:2607.16274, 2026-07)
- **Claim:** JEPA's distinctive asset may be the *predictor*, not the encoder: frozen I-JEPA/V-JEPA 2 predictors bolted onto CLIP/DINOv3/DINOv2/MAE via a closed-form linear projection (fit on 500 images) recover most heavy-occlusion accuracy (Stanford Dogs 15.9%→52.1% at heavy mask).
- **Method:** Treat the predictor as a visible-context→masked-position operator; port it across encoder families; benefit grows monotonically with mask fraction in every host-donor pair.
- **Compute:** negligible beyond released checkpoints (closed-form projection on 500 ImageNet images).
- **Limitations/open problems:** encoders from non-JEPA training + a JEPA predictor can beat JEPA encoders alone under occlusion — the "JEPA encoder learns better features" story is incomplete; the usually discarded predictor carries reusable structure.

---

## 5. Pixel/reconstruction targets vs latent targets

### Learning by Reconstruction Produces Uninformative Features For Perception (arXiv:2402.11337, 2024-02)
- **Claim:** The canonical pro-JEPA argument: reconstruction allocates capacity to the top pixel-variance subspace, which is perception-poor (TinyImageNet: top-90%-variance subspace → 45% accuracy; bottom-20% subspace → 55%); masking is a beneficial noise strategy but additive Gaussian noise provably is not.
- **Method:** Subspace projections of inputs + supervised probes; theory on which denoising strategies align reconstruction with perception.
- **Compute:** not stated (abstract only); TinyImageNet-scale analyses.
- **Limitations/open problems (stated):** "tuning the noise strategy without knowledge of the perception task seems challenging"; benefits of masking vary with shape, ratio, dataset — i.e. even the pro-latent side concedes strong design-dependence.

### PiLaMIM: Toward Richer Visual Representations by Integrating Pixel and Latent Masked Image Modeling (arXiv:2501.03005, 2025-01)
- **Claim:** Pixel MIM and Latent MIM capture different levels (color/texture vs semantics), so each alone is suboptimal; one encoder with both decoders "outperforms MAE, I-JEPA and BootMAE in most cases," especially where fine-grained information matters (counting, depth).
- **Method:** Single encoder, two decoders (pixel + latent targets), CLS-token aggregation for global context.
- **Compute:** not stated (abstract only).
- **Limitations/open problems:** the pixel-vs-latent debate may be a false dichotomy; hybrid targets are a cheap, small-scale-friendly baseline any JEPA study should include.

### EchoJEPA: A Latent Predictive Foundation Model for Echocardiography (arXiv:2602.02603, 2026-02)
- **Claim:** The strongest recent pro-latent datapoint: on 18M echocardiograms, the latent-predictive model beats pixel-reconstruction counterparts by ~20% (LVEF estimation), is far more label-efficient (79% view accuracy with 1% of labels vs 42% for best baseline at 100%), and degrades 2% vs 17% under acoustic perturbation.
- **Method:** JEPA-style pretraining on 18M echocardiograms / 300K patients; frozen-backbone multi-view probing; physics-informed perturbation tests; zero-shot pediatric transfer.
- **Compute:** largest echo pretraining corpus to date (GPU details not stated in abstract) — far beyond hobby scale.
- **Limitations/open problems:** latent prediction shines where the nuisance process (speckle noise) is high-entropy and task-irrelevant — consistent with 2603.22649's selection rule; contrast with 2610.13237 where the *task-relevant* signal is the unpredictable part.

---

## 6. Generative world models vs joint-embedding world models

### V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning (arXiv:2506.09985, 2025-06)
- **Claim:** The flagship JEPA result the debate revolves around: 1M+ hours of video pretraining; SOTA action anticipation; zero-shot Franka pick-and-place via latent planning with <62h unlabeled robot video.
- **Method:** Action-free V-JEPA 2 pretraining, then V-JEPA 2-AC action-conditioned post-training; planning toward image goals.
- **Compute:** 1M+ hours video, billion-param-class encoders, 8B-param VLM alignment — frontier-lab scale; the 4GB-relevant fact is that *none of this is reproducible below cluster scale*.
- **Limitations/open problems (stated by authors):** sensitivity to camera positioning (action coordinate axes inferred implicitly from monocular video); long-horizon error accumulation with exponentially growing search space (planning effective mainly for greedy/sub-goal tasks); image goals rather than language goals.

### IntPhys 2: Benchmarking Intuitive Physics Understanding In Complex Synthetic Environments (arXiv:2506.09849, 2025-06)
- **Claim:** On a harder violation-of-expectation benchmark (Permanence, Immutability, Continuity, Solidity in complex scenes), "most models perform at chance levels (50%), in stark contrast to near-perfect human accuracy" — including the model family whose high scores on the original IntPhys motivated the benchmark.
- **Method:** Controlled possible/impossible video pairs across diverse virtual environments; evaluates SOTA video models incl. the V-JEPA family.
- **Compute:** benchmark/evaluation only.
- **Limitations/open problems:** directly contests the "intuitive physics emerges from V-JEPA" narrative of arXiv:2502.11831; scene complexity, not the core principle, breaks the models.

### Intuitive physics understanding emerges from self-supervised pretraining on natural videos (arXiv:2502.11831, 2025-02)
- **Claim:** The contested pro-JEPA result: V-JEPA-style latent prediction shows violation-of-expectation sensitivity for permanence/shape consistency where pixel-space prediction and multimodal LLMs sit near chance; even one week of unique video suffices for above-chance performance.
- **Method:** Violation-of-expectation "surprise" readouts from video prediction models on (original) IntPhys-style benchmarks; architecture comparisons (latent vs pixel vs text).
- **Compute:** not stated in abstract; V-JEPA-scale pretraining plus a notable low-data (one week of video) ablation.
- **Limitations/open problems:** subsequent work shows the result weakens on harder scenes (2506.09849), does not improve with developmental data (2512.06232), localizes oddly between encoder and predictor (2610.07355), and is sensitive to harness/scoring (arXiv:2610.41130 found two V-JEPA 2 harness revisions flip 11 and 214 per-test verdicts on IntPhys 2 while modal accuracy moves only 0.2/2.6 points) — the slice's clearest case study of a scale- and benchmark-dependent claim.

### Back to the Features: DINO as a Foundation for Video World Models (arXiv:2507.19468, 2025-07)
- **Claim:** A *frozen* DINOv2 encoder plus a trained latent predictor (DINO-world) achieves better mid-term forecasting than pixel-space COSMOS and V-JEPA (e.g. +6.3 mIoU on VSPW at 0.5s) and is competitive on intuitive-physics benchmarks — you don't need JEPA *pretraining* to get a JEPA-style world model.
- **Method:** Future-frame prediction in DINOv2 patch-token space with cross-attention predictor, smooth-L1 loss, self-rollout training; optional action-conditioned fine-tuning for planning (PushT, Wall, PointMaze).
- **Compute:** frozen ViT-B/14 backbone; predictor trained on large uncurated video (details beyond abstract not pulled).
- **Limitations/open problems:** long-horizon prediction still degrades with horizon; but it reframes the debate — the contest is less "generative vs JEPA" than "whose encoder, and is it frozen?"

### What Drives Success in Physical Planning with Joint-Embedding Predictive World Models? (arXiv:2512.24497, 2025-12)
- **Claim:** FAIR's own component study of "JEPA-WMs": architecture, training objective, and planning algorithm choices each move planning success materially; the best combination beats both DINO-WM and V-JEPA-2-AC on navigation and manipulation.
- **Method:** Systematic ablation across simulated environments and real robot data; code/checkpoints released (facebookresearch/jepa-wms).
- **Compute:** not stated in abstract; multi-environment ablation matrix (cluster scale).
- **Limitations/open problems:** headline JEPA-WM comparisons (incl. V-JEPA-2-AC) are dominated by tunable design choices rather than the objective per se — "JEPA beats X" claims without this ablation discipline are weak evidence.

### Latent Video Prediction for World Modeling: An Evaluation Uncovering Intriguing Favorable Evidence (arXiv:2605.15618, 2026-05)
- **Claim:** The counterweight within this slice: across five robustness axes (discriminability, corruption, fine-grained contact cues, occlusion, temporal direction) on SSv2/EGTEA, latent-prediction models (V-JEPA 2/2.1) degrade more gracefully than VideoMAEv2/VideoPrism and "uniquely encode the arrow of time."
- **Method:** Matched-capacity frozen-encoder comparison; each axis repeated on a second (egocentric) dataset; downstream check pairing each encoder with an identical action-conditioned predictor.
- **Compute:** evaluation on released checkpoints.
- **Limitations/open problems:** evaluates representations, not planning, and no generative/diffusion world models in the comparison set; still, it shows the robustness case *for* latent prediction is strongest exactly where critiques are weakest (perceptual degradation, not control).

---

## Additional session-verified papers (not profiled)

All IDs below were likewise returned by arXiv API calls this session; kept as one-liners to
stay within scope.

- arXiv:2511.08544 (2025-11) — *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics* — the SIGReg/isotropic-Gaussian recipe (79% IN-1k linear, ViT-H/14) that much of the 2026 critique wave stress-tests.
- arXiv:2305.00729 (2023-05) — *What Do Self-Supervised Vision Transformers Learn?* — the foundational contrastive-vs-MIM comparison (shape/low-freq vs texture/high-freq) that set the axes of today's JEPA-vs-contrastive debates.
- arXiv:2509.21595 (2025-09) — *Temporal vs. Spatial: Comparing DINOv3 and V-JEPA2...* — DINOv3 better clustering/pose actions, V-JEPA 2 steadier on motion-dependent actions (single dataset).
- arXiv:2601.14354 (2026-01) — *Variational JEPA* — deterministic regression objectives "mask probabilistic semantics"; variational fix with collapse-avoidance guarantees.
- arXiv:2606.05173 (2026-06) — *Predict and Reconstruct* (language) — JEPA+MLM hybrid changes embedding geometry but yields similar linear-probe accuracy to MLM (H100 pretraining on Wikipedia).
- arXiv:2608.05720 (2026-08) — *PhyLatent* — three named JEPA failure modes: physical-invariance, physical-distinguishability, and counterfactual-dynamics collapse.
- arXiv:2608.16287 (2026-08) — *Representation Geometry Matters for Planning with JEPA World Models* — task-relevant state can be decodable yet barely influence latent distance, corrupting the planning cost.
- arXiv:2608.17542 (2026-08) — *No Gaussian Required* — argues SIGReg stabilizes by prescribing a distribution "independently of the environment"; anti-collapse can come from transition data via contrastive inverse dynamics.
- arXiv:2608.23070 (2026-08) — *From Generation to Simulation* — survey of 200 works: all world-model routes lack formal physics guarantees and state feedback (only 6/163 expose state queries).
- arXiv:2609.04264 (2026-09) — *Spectral-Target Physical Latent Structuring* — "physical representation laziness": non-collapsed latents that still omit key physical properties, causing planning failure.
- arXiv:2609.23881 (2026-09) — *MotionJEPA* — vanilla JEPA's slow-feature bias suppresses dynamic features (temporal feature collapse).
- arXiv:2610.02860 (2026-10) — *Counterfactual Action Evaluation...* — predictor responds 50–190x less to real action counterfactuals than to matched isotropic perturbations; "neither error nor rank alone certifies physical state."
- arXiv:2610.03587 (2026-10) — *AVL-JEPA* — "causal dynamics information collapse": high-dimensional visual info preserved while physical consequences of actions are discarded.
- arXiv:2610.27364 (2026-10) — *Predictive Closure* — set-level theory of JEPA feature selection; unpredictable features survive if predictively useful to others.
- arXiv:2610.32067 (2026-10) — *Controlled Evaluation of EEG Foundation Models* — with proper controls, random init matches pretraining for half the models; none beat a band-power baseline on two task families.
- arXiv:2610.41130 (2026-10) — *One Verdict Is Not Enough* — IntPhys 2 verdicts on V-JEPA 2 flip by the hundreds under harness revisions at near-constant accuracy.
- arXiv:2611.00427 (2026-10) — *Spoofing the Latent State* — imperceptible L∞=4/255 attacks set arbitrary object poses in LeWM's latent and collapse PushT planning from 87%.
- arXiv:2610.20533 (2026-10) — *Generative Representation Learning for Scalable Latent Tokenization* — a generative objective avoiding dimensional collapse/feature suppression "in cases where DINO and LeJEPA fail."
- arXiv:2610.34033 (2026-10) — *Fovea-JEPA* — V-JEPA has "geometric blind spots" for camera motion; fixed via an external geometry expert, not more JEPA training.

---

## Open problems in this slice

- **No predictive theory of when latent targets beat reconstruction.** The outcome flips with the spatial/statistical structure of the signal: latent wins when nuisance is high-entropy and task-irrelevant (2602.02603), loses when the decisive signal is itself unpredictable (2610.13237), ties on accuracy with reshaped geometry in language (2606.05173), and is backbone-dependent in time series (2609.31680). 2603.22649's "signal locality" rule and 2610.27364's predictive closure are first steps, both untested beyond their own domains.
- **JEPA's native metrics cannot be trusted for model selection.** One-step latent loss doesn't predict planning (2610.19375); linear probes + effective rank can both read healthy at zero usable information (2608.20516); prediction error and rank don't certify action sensitivity (2610.02860); in-distribution probe accuracy picks the wrong objective for transfer (2609.16551). An agreed evaluation battery is missing.
- **Anti-collapse regularization solves the wrong problem.** SIGReg/Gaussian-matching prevents distributional collapse but not static collapse (2611.06901), causal-dynamics collapse (2610.03587), unstable-mode collapse (2610.07540), physical laziness (2609.04264), or velocity blindness (2610.04585). Nearly every published fix is an inverse-dynamics or contrastive auxiliary — information *selection* needs its own objective; distribution shaping doesn't provide it (2608.17542 makes this argument explicitly).
- **Horizon limits of latent planning appear fundamental, not a prediction-quality issue.** Reliable action ranking only 5–10 steps out while goals sit 16–53 steps out, persisting under a perfect simulator and an 81x larger predictor (2609.39235); error accumulation is also V-JEPA 2's self-stated limit (2506.09985). Sub-goaling/hierarchy remains unsolved.
- **The intuitive-physics claim is benchmark- and harness-dependent.** Emergence on IntPhys (2502.11831) vs chance on IntPhys 2 (2506.09849), no gain from developmental data (2512.06232), permanence present in the encoder but absent from the predictor (2610.07355), and per-test verdicts flipping by the hundreds under harness revisions (2610.41130).
- **OOD transfer of JEPA features is under-evidenced.** The clearest controlled comparison shows V-JEPA near chance off-distribution while MoCo transfers best (2609.16551); JEPA novelty scores collapse within-domain (2608.01336). Almost all JEPA transfer claims are in-distribution.
- **Scale-dependence of design conventions.** The standard narrow predictor is responsible for I-JEPA losing to SimCLR at 0.7M params, and widening it reverses the result (2610.32562); mask-geometry effects more than triple under latent targets vs pixel targets (2609.32481). Published large-scale recipes are unreliable guides at small scale — and vice versa.
- **Where JEPA's value actually lives is unresolved.** The frozen predictor transfers across encoder families and rescues occlusion robustness (2607.16274); frozen DINO features + a predictor beat V-JEPA at forecasting and manipulation (2507.19468, 2609.10506); and FAIR's own ablations show design choices dominate the objective (2512.24497). "JEPA pretraining produces better encoders" is the weakest link in the chain of claims.

## Relevance to a 4GB-VRAM project

The critique literature is unusually friendly to tiny compute, because the strongest results
in this slice are *diagnostic*, not scale-dependent:

- **Several key papers already run at our scale.** 2610.32562 uses 0.7M-param encoders; 2610.19375 uses one 15M-param world model on three low-dim environments; 2610.04585 is ViT-Tiny + small-CNN on classic control, single GPU; 2609.39235 trains only a ~5.5M predictor (batch size 4, bf16, one GPU) over frozen features; 2603.14131 is a toy LDS. Reproducing or extending any of these fits well under 300 GPU-hours.
- **Frozen-encoder + small-predictor is the highest-leverage pattern.** 2609.39235, 2507.19468, 2609.10506 and 2607.16274 all get publishable findings by training only a predictor/probe over released frozen features. On 4GB this means: precompute features once, then train multi-seed predictors cheaply — studying *claims about JEPA* without pretraining a JEPA.
- **Evaluation-critique experiments are nearly free and currently in demand.** The protocol gaps named by 2610.32067 (untrained-encoder control, spectral baseline, validation-selected probes), 2610.19375 (fidelity-vs-planning decoupling), and 2608.20516 (probe+rank blindness) can each be tested at CIFAR/STL-10/MiniGrid scale with ≥3 seeds — the "science over scale" lane our constraints document prescribes.
- **The open failure modes have cheap testbeds.** Velocity blindness (2610.04585: CartPole/Pendulum), static collapse under background randomization (2611.06901: OGBench-Cube-style), unstable-mode collapse (2610.07540: classic control), mask-recoverability (2609.32481: ImageNet-100/ViT-S is their *largest* setting; CIFAR/STL-10 analogues are open), predictor-width scaling (2610.32562's simulator is released). Any one of these supports a falsifiable, multi-seed, 4GB-sized study.
- **Honest comparison baselines are mandatory.** This slice shows the JEPA-vs-X ordering flips with predictor width (2610.32562), mask geometry (2609.32481), distribution shift (2609.16551), and signal locality (2603.22649). At our scale we must run MAE/SimCLR/BYOL baselines ourselves (cheap at ≤30M params) and report the conditions, not just the ordering — quoted large-scale numbers (V-JEPA 2, LeJEPA ViT-H) are explicitly out of reach and out of regime.
- **One caution:** 2609.32481 measured up to 4-point differences between GPU *types* for identical JEPA configs at small scale. On a single consumer GPU with seeds as our only replication axis, deterministic settings and seed-robustness reporting are not optional.
