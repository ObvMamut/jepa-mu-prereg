# JEPA variants by modality (slice 02)

Survey date: **2026-11-08**. Sources: arXiv Atom API (queries `all:"joint-embedding predictive"`
≈376 hits and `all:JEPA` ≈620 hits; 662 unique records retrieved and screened by title/abstract)
plus targeted web search for pre-2025 originals and ar5iv full text for five key papers; all 78
arXiv IDs below were returned by an API call or fetched page in this session and re-checked
against the API corpus. Scope: transplants of the JEPA recipe out of images — audio, point clouds, graphs,
time series, tabular, text/LLM, video-beyond-V-JEPA, multimodal, action-conditioned, and other
domains. Robotics/world-model-planning papers are left to the world-models slice except where they
changed the modality itself.

**Headline for the project:** the field exploded after our cutoff — hundreds of 2026 arXiv papers
use JEPA as the default SSL recipe for almost every data type. Two structural shifts dominate:
(1) **LeJEPA** (below) replaced the EMA-teacher/stop-gradient/predictor heuristics with a single
distributional regularizer, and half the 2026 modality transplants are now "X-LeJEPA" one-liners;
(2) a wave of **negative and diagnostic results** (tabular, EHR, time-series forecasting, medical
imaging, graph evaluation) shows the transplant does *not* automatically help, which is exactly
where a small-compute, rigor-first paper can live.

## Cross-cutting context: the 2026 recipe shift

### LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics (arXiv:2511.08544, 2025-11)
- **Claim:** The isotropic Gaussian is provably the optimal embedding distribution for minimizing worst-case downstream prediction risk, so one regularizer (SIGReg: sketched characteristic-function matching on random projections) can replace the EMA teacher, stop-gradient, and asymmetric predictor entirely.
- **Method:** Balestriero & LeCun train a single encoder with a prediction/invariance loss plus SIGReg; one hyperparameter total. Reported: trained from scratch on small specialist datasets (e.g., Galaxy10, ~11k images) it beats transfer from DINOv2/v3 frontier models.
- **Compute:** not stated in fetched material for the headline runs; the small-dataset claims are explicitly about from-scratch training at modest scale.
- **Limitations / open problems:** isotropic prior is unimodal and modality-agnostic; nearly every 2026 transplant below is a test of whether that prior survives a new modality (MM-LeJEPA argues it does not for cross-modal structure).
- **vs vanilla JEPA:** removes ~half the architecture. For a 4GB budget this halves memory (no EMA copy) — the single most consequential post-cutoff development for us.

## Audio, speech, and music

### A-JEPA: Joint-Embedding Predictive Architecture Can Listen (arXiv:2311.15830, 2023-11)
- **Claim:** The I-JEPA recipe transfers to audio spectrograms and beats pixel-reconstruction (AudioMAE-style) pretraining on audio/speech classification.
- **Method:** ViT over mel-spectrogram patches; context encoder sees visible patches, predictor regresses latent targets of masked regions from an EMA teacher. Key change: a **curriculum masking** strategy moving toward time-frequency-aware masks, because random block masking is too easy given strong correlation along time and frequency axes.
- **Compute:** not stated in fetched material (AudioSet-2M-scale pretraining, ViT backbones — well beyond 4GB scale).
- **Limitations:** masking difficulty is modality-sensitive; the paper's own motivation concedes the vanilla mask transplant fails to make the task hard enough.
- **vs vanilla JEPA:** only the mask geometry changed; architecture and loss are vanilla.

### Audio-JEPA: Joint-Embedding Predictive Architecture for Audio Representation Learning (arXiv:2507.02915, 2025-06)
- **Claim:** A near-verbatim I-JEPA port (plain ViT on spectrogram patches) matches or beats wav2vec 2.0 / data2vec on X-ARES with roughly a fifth of the data (reported via secondary summaries; treat the exact ratio cautiously).
- **Method:** masked latent prediction over AudioSet 10s/32kHz clips; deliberately minimal adaptation to isolate what the transplant needs.
- **Compute:** not stated in fetched material.
- **Limitations:** evaluation limited to X-ARES suite; interestingly its masking conclusion (random works fine) tensions with A-JEPA's curriculum argument — masking geometry for audio is unsettled.
- **vs vanilla JEPA:** essentially nothing changed — evidence the audio transplant needs few new ideas at spectrogram level. The systematic ablation "Investigating Design Choices in Joint-Embedding Predictive Architectures for General Audio Representation Learning" (arXiv:2405.08679, 2024-05, same Sony CSL group as Stem-JEPA) found the opposite nuance: context/target selection "significantly impacts" quality and "some effective design choices in the image domain lead to poor performance on audio."

### WavJEPA: Semantic learning unlocks robust audio foundation models for raw waveforms (arXiv:2509.23238, 2025-09)
- **Claim:** JEPA at the raw-waveform level (no spectrograms) beats time-domain baselines on HEAR/ARCH benchmarks at substantially lower compute.
- **Method:** wav2vec2-style conv front-end tokenizes the waveform; ViT-B context/target encoders + ViT-S predictor do masked latent prediction. A multi-channel variant (WavJEPA-Nat) trains on simulated naturalistic reverberant scenes for noise robustness.
- **Compute:** stated — 2× H100 94GB, 375k steps, batch 32; encoder 86M + predictor 22M params.
- **Limitations:** still under review (v3); time-domain tokenization is the load-bearing component rather than the objective.
- **vs vanilla JEPA:** front-end changed, objective untouched. Used downstream as a frozen semantic conditioner (e.g., JELAR, arXiv:2609.34407, conditions latent chain-of-thought of audio LLMs on frozen WavJEPA embeddings).

### Stem-JEPA: A Joint-Embedding Predictive Architecture for Musical Stem Compatibility Estimation (arXiv:2408.02514, 2024-08)
- **Claim:** Masking a *semantic unit* — an entire instrument stem of a mix — instead of spectrogram patches yields embeddings that support stem retrieval/compatibility (ISMIR 2024).
- **Method:** encoder + predictor trained to predict embeddings of a missing stem from the mix of the remaining stems; evaluated by retrieval on MUSDB18 and a user study.
- **Compute:** not stated in fetched material.
- **Limitations:** retrieval recall modest; depends on stem-separated training data.
- **vs vanilla JEPA:** redefines "mask = semantically meaningful subspace of the signal," a genuinely new idea the other audio ports lack, and one that is cheap to imitate in any modality with natural factor structure.

### GLaS-JEPA: Gaussian-Regularized Speech SSL without Engineered Prediction Targets (arXiv:2609.37798, 2026-09)
- **Claim:** Speech SSL does not need engineered targets (no contrastive negatives, no discrete units, no EMA teacher): predicting the *current* encoder's representations at masked positions, regularized by SIGReg, is enough.
- **Method:** LeJEPA-style single encoder; masked-position latent prediction + SIGReg anti-collapse. 57M params pretrained on 960h LibriSpeech; 6.89% WER frozen-encoder SUPERB ASR, beating sub-90M non-distilled baselines by 43% relative.
- **Compute:** model 57M params / 960h data stated; GPU budget not stated.
- **Limitations:** scale is deliberately small; unclear how it compares at HuBERT-large scale.
- **vs vanilla JEPA:** EMA teacher deleted (SIGReg instead). Also see CoJEPA (arXiv:2608.30974, 2026-08): a music model where a contrastive loss on the class token stabilizes training *instead of* an EMA teacher, with the JEPA loss enriching local tokens; its abstract explicitly argues "combining objectives with complementary inductive biases can substitute for scale." A related speech probe, S-JEPA (arXiv:2606.19398, 2026-06), studies soft cluster anchors as targets.

## Point clouds and 3D

### Point-JEPA: A Joint Embedding Predictive Architecture for Self-Supervised Learning on Point Cloud (arXiv:2404.16432, 2024-04)
- **Claim:** JEPA works on point clouds once tokens are given a usable spatial order; competitive ModelNet40 linear/few-shot accuracy (~93.7–94.1% reported) without reconstruction.
- **Method:** point-patch tokens (Point-MAE-style grouping); a **sequencer** orders tokens by spatial proximity so contiguous "block" context/target selection — which assumes grid adjacency in images — becomes meaningful; then standard context→target latent prediction with EMA teacher.
- **Compute:** not stated in fetched material (ShapeNet-scale pretraining; prior point-SSL at this scale runs on 1–2 consumer GPUs).
- **Limitations:** object-level clouds only (ModelNet/ScanObjectNN world); scene-scale and LiDAR left open.
- **vs vanilla JEPA:** one new component (token ordering) was necessary and sufficient — the transplant's whole difficulty was the lack of a grid. (A parallel line, 3D-JEPA, arXiv:2409.15803, 2024-09, keeps dVAE token targets, i.e., is only half-JEPA.)

### Joint-Embedding Prediction of Masked Point Tubes for Self-Supervised Learning on 4D Point Cloud Videos (arXiv:2608.24093, 2026-08)
- **Claim:** First JEPA for 4D (spatiotemporal) point-cloud videos: masking spatiotemporal "point tubes" and predicting their latents beats reconstruction-centered pretraining for action/gesture recognition.
- **Method:** mask spatiotemporal regions, predict target representations from visible context in feature space; uses **SIGReg** (from LeJEPA) for anti-collapse instead of relying on the EMA setup.
- **Compute:** not stated.
- **Limitations:** benchmark scale is small (action/gesture sets); stability of latent prediction was enough of a problem to need SIGReg.
- **vs vanilla JEPA:** mask unit (tube) + regularizer; otherwise vanilla. Related 2026 work extends JEPA to 3D Gaussian splats (Gaussian-JEPA, arXiv:2608.15651) and action-conditioned point-cloud world models (arXiv:2608.29434, which shows latent planning survives the shift from images to LiDAR-style geometry).

## Graphs and molecules

### Graph-level Representation Learning with Joint-Embedding Predictive Architectures (arXiv:2309.16014, 2023-09)
- **Claim:** First JEPA for graphs (Graph-JEPA): masked-subgraph latent prediction learns graph-level representations without negatives or augmentations, competitive on classification/regression and able to distinguish non-isomorphic graphs.
- **Method:** partition each graph into subgraphs; context subgraph(s) predict target subgraph embeddings; targets are expressed via a hyperbolic/unit-hyperbola coordinate objective to reflect latent hierarchy in graph data.
- **Compute:** not stated in fetched material (TU-dataset-scale graph classification — small by construction).
- **Limitations:** graph-level only; node/edge-level tasks need different target design (NodeJEPA, arXiv:2608.04381, and hierarchical-partition HP-JEPA, arXiv:2608.00491, are 2026 follow-ups).
- **vs vanilla JEPA:** "what is a patch" had to be reinvented (subgraphs) and the Euclidean target space was replaced — the heaviest re-engineering of any 2023–24 transplant.

### Self-Supervised Pretraining of Molecular Graph Encoders with LeJEPA (arXiv:2609.04261, 2026-09)
- **Claim:** Careful multi-seed, bootstrap-tested evaluation finds LeJEPA pretraining of molecular GNNs improves *frozen-probe* representations substantially (ogbg-molhiv ROC-AUC 0.788 vs 0.665) but does **not** robustly improve fine-tuning, and the usable signal is best harvested by concatenating truncated embeddings with Morgan fingerprints (+0.027 AUC).
- **Method:** LeJEPA (predictor-free, SIGReg) adapted to molecular graphs; GPS and D-MPNN encoders; antibiotic-activity and ogbg-molhiv benchmarks under scaffold shift.
- **Compute:** not stated, but the protocol (multi-seed on OGB-scale molecules) is single-GPU-class.
- **Limitations (stated):** fine-tuning gains "weak and partition-dependent"; embeddings saturate at ~16–32 effective dimensions.
- **vs vanilla JEPA:** nothing architectural — the contribution is honest evaluation showing where pretraining value actually shows up. Compare Mol-JEPA (arXiv:2608.22642, 2026-08), which goes the other way: multimodal masking over structures, phenotypes, binding, ADMET etc. as a molecular "world model"; and M-JEPA (arXiv:2610.25163, 2026-10), which reports JEPA beating compute-matched InfoNCE on ESOL with **15–25 min runs on a single GPU** — directly our scale.

### When Graph-JEPA Learns the Wrong Thing: Diagnosing and Repairing Category-Conditional Collapse (arXiv:2608.20516, 2026-08)
- **Claim:** A Graph-JEPA can reach 0.871 linear-probe accuracy and healthy effective rank while carrying **zero bits** of instance information (retrieval at chance), because the objective's global minimum allocates variance to the masked-aspect identity instead of content.
- **Method:** forensic study on a 57,903-subgraph scientific-reasoning corpus; variance-allocation analysis; a repaired configuration recovers 14.377/14.379 bits; releases a reducibility-audit harness.
- **Compute:** not stated (single-corpus diagnostic study).
- **Limitations (stated):** even the repair "licenses nothing about reasoning" — the target itself was reducible; probes and rank can saturate on unsupportive evaluations.
- **vs vanilla JEPA:** no new architecture; a warning that the standard JEPA evaluation stack (probe + rank) is insufficient. Essential methodology reading for any small-scale JEPA paper.

## Time series and event sequences

### LaT-PFN: A Joint Embedding Predictive Architecture for In-context Time-series Forecasting (arXiv:2405.10093, 2024-05)
- **Claim:** Combining JEPA with prior-data-fitted networks (PFN) yields zero-shot univariate forecasting by in-context learning *in latent space*, trained entirely on synthetic data.
- **Method:** JEPA embedding space + PFN-style context set conditioning; abstract normalized time axis allows any granularity/horizon; patch-like embeddings emerge without being hand-built.
- **Compute:** not stated in fetched material; synthetic-data training at PFN scale (historically single-node).
- **Limitations:** univariate, synthetic-prior-bound; real multivariate transfer untested in the original.
- **vs vanilla JEPA:** JEPA is used as the representation substrate for a different learning paradigm (ICL) — more than a transplant, an actual hybrid.

### Joint Embeddings Go Temporal — "TS-JEPA" (arXiv:2509.25449, 2025-09)
- **Claim:** A minimal patch-mask-predict JEPA on time series gives competitive classification and long-horizon forecasting, with better robustness than reconstruction baselines.
- **Method:** segment each series into 10 patches, mask, predict latents of masked patches from visible ones; standard EMA target.
- **Compute:** stated — all experiments on a **single V100**, batch 32. (NeurIPS workshop paper.)
- **Limitations:** small model/benchmark scale; little multivariate structure exploited.
- **vs vanilla JEPA:** nothing changed but the tokenizer — and it ran on one GPU. The oldest same-name cousin, Time-Series JEPA for predictive remote control (arXiv:2406.04853, 2024-06), used JEPA embeddings for control under network constraints rather than representation benchmarking.

### Does Joint-Embedding Predictive Architecture Pretraining Help Time Series Forecasting? (arXiv:2609.31680, 2026-09)
- **Claim:** Across 9 backbones × 11 benchmarks (largest cross-architecture JEPA-for-TS study), JEPA pretraining produces *consistent gains for some backbones and consistent degradation for others*, even on the same dataset — the benefit is a property of the backbone, not the data.
- **Method:** one JEPA instantiation, held fixed; temporal and spatio-temporal forecasting suites.
- **Compute:** not stated.
- **Limitations (stated):** single JEPA instantiation; mechanism of backbone-dependence unexplained — an open problem handed to the community.
- **vs vanilla JEPA:** none — this is the key evidential paper that the TS transplant is *not* settled. See also ACTS-WM (arXiv:2610.37963) adding inferred latent actions, BeliefGraph-JEPA (arXiv:2610.05409) adding typed latent-effect states for action-conditioned forecasting, and Pythia (arXiv:2610.05240) scaling to a multimodal (text-conditioned) time-series world model.

### LeNEPA: No-Augmentation Next-Latent Prediction for Time-Series Representation Learning (arXiv:2607.00958, 2026-07)
- **Claim:** A no-augmentation, causal, next-latent-token objective with SIGReg (no EMA/stop-grad) transfers across signal families with less re-tuning than an ECG-tuned JEPA recipe, and reaches within ~0.24 points of MOMENT on UCR-128 frozen-probe accuracy.
- **Method:** causal backbone predicts next latent token; SIGReg isotropy regularization replaces EMA; loss computed in a discarded projection space.
- **Compute:** not stated; PTB-XL/UCR scale (small).
- **Limitations (stated):** single-seed external check; frozen-probe protocol only.
- **vs vanilla JEPA:** masking dropped entirely (pure next-step prediction) + LeJEPA regularization — a cheap, strong recipe candidate for our hardware.

### DES-JEPA: Learning a Shared Vocabulary for High-Dimensional Discrete Event Sequences (arXiv:2610.38445, 2026-10)
- **Claim:** JEPA pretraining on *synthetic* stochastic processes can learn a shared discrete vocabulary that transfers zero-shot to eight real event-sequence datasets with up to 700 event types — where existing event-sequence foundation models cap at a few types.
- **Method:** JEPA learns the vocabulary; a prior-fitted network (DES-PFN) reuses it for in-context next-event prediction, no fine-tuning.
- **Compute:** not stated.
- **Limitations:** synthetic-prior dependence; event-time modeling fidelity vs classical TPPs not fully resolved.
- **vs vanilla JEPA:** target space is discrete events, not continuous patches — the transplant needed a vocabulary-learning reformulation. (Same synthetic-prior + JEPA pattern as LaT-PFN.)

### Cross-Domain Joint-Embedding Pretraining For Heterogeneous Industrial Time Series (arXiv:2611.02489, 2026-11)
- **Claim:** One JEPA encoder pretrained across heterogeneous industrial domains (battery, CMP, CNC, bearings) transfers under leave-one-domain-out: battery RUL RMSE 10.72→7.95, bearing-fault macro-F1 0.547→0.737 vs random init, with reduced labels.
- **Method:** JEPA-HITS preserves dataset-specific temporal scales while sharing the encoder across domains.
- **Compute:** not stated; dataset sizes are small (classic PHM corpora).
- **Limitations:** gains vs stronger SSL baselines (not just random init) less established.
- **vs vanilla JEPA:** heterogeneity handling (per-domain temporal scales) is the only addition. Everything here is 4GB-feasible.

## Tabular

### T-JEPA: Augmentation-Free Self-Supervised Learning for Tabular Data (arXiv:2410.05016, 2024-10)
- **Claim:** Predicting the latent of one feature-subset from another (no augmentations, which tabular data famously lacks) improves downstream classifiers/regressors, sometimes letting MLPs beat GBDTs.
- **Method:** mask = random feature subset; context encoder + predictor regress target-subset latents; **regularization tokens** added to stabilize training on structured data.
- **Compute:** stated — single A100, **0.34–3.64 GPU-hours per dataset** pretraining (Appendix C). Trivially within our budget even with a 5–10× slowdown on an RTX 3050.
- **Limitations:** per-dataset pretraining (no foundation-model transfer); stability needed bespoke tokens.
- **vs vanilla JEPA:** mask semantics changed from spatial to feature-subset; needed a stabilizer. The cheapest full JEPA pipeline verified in this survey.

### A JEPA Recipe for Tabular Foundation Models (arXiv:2609.25541, 2026-09)
- **Claim (negative):** On a TabPFN-style tabular foundation-model prior, a carefully stabilized JEPA latent term *survives* training but still **loses to the plain value-prediction objective** on 147 real datasets (32:70 wins:losses classification, 8:24 regression) while costing 1.42× steps / 1.66× wall-clock.
- **Method:** value head reads the encoder (not predictor); EMA-difference target; plateau-based stopping to avoid budget confounds (a fixed horizon had masked the result).
- **Compute:** relative costs stated (above); absolute budget not stated.
- **Limitations (stated):** one run per arm; one JEPA formulation.
- **vs vanilla JEPA:** evidence that for in-context tabular FMs the latent objective is a tax, not a gift — pairs with T-JEPA to bracket where tabular JEPA pays off (per-dataset SSL yes, FM pretraining apparently no).

## Text and LLMs

### LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures (arXiv:2509.14252, 2025-09)
- **Claim:** Adding a JEPA-style embedding-prediction loss between paired views (e.g., NL↔code/regex) on top of next-token prediction improves fine-tuning (and shows encouraging pretraining results) across Llama3, Gemma2, OpenELM, Olmo on NL-RX, GSM8K, Spider, RottenTomatoes, with robustness to overfitting.
- **Method:** views are two textual renderings of the same knowledge; the model predicts one view's embedding from the other's; works with LoRA (rank 512 ≈ full fine-tuning quality, faster convergence).
- **Compute:** not stated absolutely; stated limitation is the **3× training compute** to embed the views.
- **Limitations (stated):** "the main current bottleneck is the 3-fold compute cost during training required to obtain the representations of the views"; requires datasets that *have* multiple views.
- **vs vanilla JEPA:** mask-prediction is replaced by cross-view prediction because text masking has no single latent answer — the first mainstream concession that vanilla JEPA does not port to language. Follow-up ER-JEPA (arXiv:2609.36952, 2026-09) adds episodic replay of training pairs and reports consistent gains over LLM-JEPA.

### DLLM-JEPA: Joint Embedding Predictive Architectures for Masked Diffusion Language Models (arXiv:2606.00091, 2026-05)
- **Claim:** Pairing JEPA with masked-diffusion LLMs removes LLM-JEPA's two costs at once: different masking rates give free "views" (no paired data needed) and one gradient-carrying pass suffices (−33% FLOPs vs LLM-JEPA), with gains up to +18.7pp on LLaDA-8B GSM8K.
- **Method:** two views = same input at different mask ratios under bidirectional attention; JEPA loss between them alongside diffusion fine-tuning; layer-wise probing shows a "drift without forgetting" mechanism in middle layers.
- **Compute:** fine-tunes 7–8B models (LLaDA-8B, Dream-7B) — beyond our hardware, but the objective itself is scale-free.
- **Limitations:** fine-tuning only; pretraining-from-scratch untested.
- **vs vanilla JEPA:** finds the substrate (bidirectional diffusion LM) where text views come for free — arguably the first *natural* text JEPA.

### Semantic Tube Prediction: Beating LLM Data Efficiency with JEPA (arXiv:2602.22617, 2026-02)
- **Claim:** A "Geodesic Hypothesis" (token sequences trace locally linear geodesics on a semantic manifold) yields STP, a JEPA-style regularizer confining hidden-state trajectories to a tube around the geodesic — **no multi-view data needed** — matching baseline accuracy with **16× less training data** on NL-RX-SYNTH, "directly violating the data term of Chinchilla-style scaling laws."
- **Method:** Huang, LeCun & Balestriero (the LLM-JEPA authors) replace cross-view prediction with a trajectory-smoothness constraint on hidden states during LM training.
- **Compute:** not stated; single-dataset evidence so far.
- **Limitations:** one benchmark; the scaling-law violation claim is as strong as it is narrow.
- **vs vanilla JEPA:** removes LLM-JEPA's two costs (paired views, extra passes) by redefining the JEPA target as geometric regularity rather than a masked latent — the current frontier of the text transplant. Related: JEPA-Reasoner (arXiv:2512.19171, 2025-12) decouples latent-space reasoning (JEPA) from token generation (a "Talker"), reporting a 0.9B model gaining +149.5% 8-shot GSM8K over a coupled baseline on identical data.

### The JEPA Paradox in Language: The Geometry of Linguistic Alternatives (arXiv:2607.23531, 2026-07)
- **Claim (diagnostic):** Deterministic latent regression fails for text because language violates "conditional concentration": a masked span has many valid completions whose representations share no coherent center, producing centroid degeneracy and a measurable collapse cascade (MI saturation → target-variance inflation → rank degeneration → poor transfer), reproduced across 5 seeds in matched I-JEPA/T-JEPA experiments.
- **Method:** formalizes predictability / non-collapse / low-conditional-variance conditions; controlled text-vs-image comparisons.
- **Compute:** not stated (small matched models).
- **Limitations (stated):** "these results do not rule out predictive learning for language; text-compatible JEPA objectives must preserve multiple plausible completions rather than compress them into a single latent point."
- **vs vanilla JEPA:** the cleanest statement of *why* the text transplant needed new ideas (multi-view in LLM-JEPA, mask-rate views in DLLM-JEPA, or distributional predictors). Related negative data point: JEPA successor-state ranking helps local ranking but *hurts* end-to-end Lean theorem proving vs proposer ordering (arXiv:2609.32908, 2026-09).

## Sequential / action-conditioned

### seq-JEPA: Autoregressive Predictive Learning of Invariant-Equivariant World Models (arXiv:2505.03176, 2025-05)
- **Claim:** Processing a *sequence* of observation–action pairs with a transformer aggregator yields two representations at once — an equivariant per-observation one and an invariant aggregate one — resolving the invariance/equivariance trade-off without augmentation-specific predictors; also learns from simulated saccades without any augmentations (NeurIPS).
- **Method:** ResNet-18 encoder per observation; actions (rotations, saccade displacements) concatenated to embeddings; causal transformer predicts the next observation's latent conditioned on the next action.
- **Compute:** stated — **single A100-40GB**, batch 512, 1000–2000 epochs, on 3DIEBench / CIFAR-100 / Tiny-ImageNet / STL-10 (32×32 patches as "glimpses").
- **Limitations (stated):** short sequence lengths because the backbone trains end-to-end; hand-simulated action spaces.
- **vs vanilla JEPA:** replaces mask-prediction with action-conditioned sequence prediction — the closest published design to a "tiny embodied JEPA," and the entire experimental suite is already at our scale (one GPU, small datasets, ResNet-18).

### ACT-JEPA: Novel Joint-Embedding Predictive Architecture for Efficient Policy Representation Learning (arXiv:2501.14622, 2025-01)
- **Claim:** Adding JEPA-style prediction of action sequences and abstract observation sequences to imitation learning improves policy representations, performing on par with established IL baselines while reducing reliance on labeled demos.
- **Method:** policy learns to predict action chunks + future observation latents (self-supervised), integrating IL and SSL objectives.
- **Compute:** not stated.
- **Limitations:** simulation benchmarks; on-par (not above) baseline performance.
- **vs vanilla JEPA:** target switched from masked patches to future actions/observations — JEPA as auxiliary objective rather than pretraining. (The 2026 robot world-model flood — LeWAM, RoboJEPA, DeepJEPA, etc. — belongs to the world-models slice.)

## Multimodal

### MC-JEPA: A Joint-Embedding Predictive Architecture for Self-Supervised Learning of Motion and Content Features (arXiv:2307.12698, 2023-07)
- **Claim:** One shared encoder can learn optical flow (motion) and semantic content jointly: flow estimation and content SSL mutually improve.
- **Method:** multi-task JEPA: VICReg-style content branch + flow-estimation branch in a joint embedding space, trained on videos.
- **Compute:** not stated in fetched material.
- **Limitations:** flow supervision pipeline is complex; never scaled like V-JEPA.
- **vs vanilla JEPA:** "multimodal" here means multi-*task*; the real cross-sensor multimodal JEPAs arrived 2026.

### MJEPA: A Simple and Scalable Joint-Embedding Predictive Architecture for Audio-Visual Learning (arXiv:2606.25225, 2026-06)
- **Claim:** A **single unified encoder** for audio+video with one predictive objective (within and across modalities) beats modality-specific audio-visual SSL: frozen ViT-g exceeds prior frozen SOTA by +6.8 mAP on AudioSet-20K and beats fine-tuned models on ESC-50/FSD50K with 10× less video data.
- **Method:** JEPA masking where **cross-modal prediction is the critical ingredient** — without it a shared encoder degrades below unimodal baselines (Meta/FAIR authors incl. Bardes, Ballas).
- **Compute:** ViT-g scale — far beyond us; the cross-modal-prediction finding itself is scale-free.
- **Limitations:** giant backbone; audio-visual only.
- **vs vanilla JEPA:** modality-agnostic tokens + cross-modal targets. The LeJEPA-descendant AV-JEPA (arXiv:2607.15295, 2026-07) gets competitive VGGSound/AudioSet numbers with *no* EMA/decoder/negatives using modality dropout as masking; MM-LeJEPA (arXiv:2610.24681, 2026-10) derives a **correlated** (not isotropic) Gaussian target for multimodal tasks — evidence the LeJEPA prior itself is modality-structure-sensitive; MacJEPA (arXiv:2610.08192, 2026-10) repurposes masking as a supervised robustness objective against sensor outages.

## Video beyond V-JEPA

### V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning (arXiv:2506.09985, 2025-06)
- **Claim:** Scaling video JEPA (>1M hours of internet video, ViT-g ~1B params) yields SOTA motion understanding (77.3 top-1 SSv2), and a post-trained action-conditioned variant (V-JEPA 2-AC) enables zero-shot robot manipulation planning from latent rollouts.
- **Method:** masked latent prediction at scale, then action-conditioned fine-tuning of a predictor on ~62h robot data.
- **Compute:** not stated precisely in abstract; unambiguously datacenter-scale — relevant to us only via published numbers and frozen checkpoints too large for 4GB.
- **Limitations (stated in paper):** camera-pose sensitivity, long-horizon drift, no language grounding without extra alignment.
- **vs vanilla JEPA:** scale + action conditioning. Follow-on "V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning" (arXiv:2603.14482, 2026-03) targets dense image+video representations.

### LeVJEPA: Efficient & Scalable Video Pretraining without the Heuristics (arXiv:2608.27395, 2026-08)
- **Claim:** The first video encoder trained under LeJEPA's collapse-free objective **matches or surpasses V-JEPA 2 across ViT-S/B/L at 5.6–20.8× less pretraining compute**, and uniform random token dropping *improves* accuracy while cutting cost; block-causal attention comes free because no branch asymmetry is needed.
- **Method:** single encoder + projector; invariance loss over global/local clip views + SIGReg; one hyperparameter (LeCun, Balestriero et al.).
- **Compute:** relative numbers stated (above); absolute budget not stated. ViT-S at 20× less compute than V-JEPA 2 starts to graze feasible territory for tiny-resolution replications.
- **Limitations:** appearance-centric evaluations still trail image-pretrained DINOv2 (though motion-centric nearly doubles it).
- **vs vanilla JEPA (V-JEPA):** deletes EMA/stop-grad/predictor for video; the strongest evidence that the 2023-era JEPA architecture was mostly overhead. Independently, SALT ("Rethinking JEPA: Compute-Efficient Video SSL with Frozen Teachers," arXiv:2509.24317, 2025-09, Apple) shows a **frozen pixel-reconstruction teacher suffices**: the two-stage student beats V-JEPA 2 under frozen evaluation, Pareto-dominates its accuracy–FLOPs frontier, and "high-performing students emerge even with small, sub-optimal teachers" — a second, EMA-free route that is budget-friendly.

### MotionJEPA: Preventing Temporal Feature Collapse by Capturing Visual Changes in Latent Space (arXiv:2609.23881, 2026-09)
- **Claim:** Standard (video) JEPA training has a slow-feature bias that suppresses dynamic information ("temporal feature collapse"); a regularizer (DISReg) that predicts difference-image embeddings restores dynamic features without action labels or pixel losses and improves planning under static-background distractors.
- **Method:** static term shapes the image-embedding distribution (slow features); dynamic term only incentivizes presence of change features, constraining nothing else.
- **Compute:** not stated (four control environments — small-scale).
- **Limitations:** evaluated on controlled environments, not internet video.
- **vs vanilla JEPA:** adds a motion-information floor; one of several 2026 anti-slow-feature fixes (cf. EV-JEPA, arXiv:2610.14324, making V-JEPA width-elastic for edge devices — a deployment, not objective, change).

## Biosignals and medicine

### Brain-JEPA: Brain Dynamics Foundation Model with Gradient Positioning and Spatiotemporal Masking (arXiv:2409.19407, 2024-09)
- **Claim:** JEPA on fMRI time courses, with brain-gradient positional encoding and spatiotemporal masking, gives SOTA transfer on demographics, disease prognosis, and trait prediction (NeurIPS 2024).
- **Method:** ROI time-series patches; positions from functional-connectivity gradients rather than a 2D grid; cross-region/cross-time mask design.
- **Compute:** not stated in fetched material.
- **Limitations:** fMRI cohort scale; positional prior is dataset-derived.
- **vs vanilla JEPA:** positional encoding had to be reinvented for non-grid sensors — the recurring biosignal theme.

### Learning General Representation of 12-Lead Electrocardiogram with a Joint-Embedding Predictive Architecture — "ECG-JEPA" (arXiv:2410.08559, 2024-10)
- **Claim:** Masked latent prediction on 12-lead ECG with Cross-Pattern Attention (CroPA) for inter-lead structure learns general ECG representations outperforming reconstruction SSL.
- **Method:** lead×time patching; CroPA biases attention toward physiologically related lead patterns; EMA target encoder.
- **Compute:** not stated in fetched material (PTB-XL-class datasets; small by vision standards).
- **Limitations:** lead-subset generalization and rhythm-vs-morphology coverage still open (cf. FOUND-AF benchmarking, arXiv:2608.03597).
- **vs vanilla JEPA:** attention prior for sensor topology; otherwise vanilla and cheap — an existence proof that clinical-signal JEPA fits small GPUs.

### What masking geometry works best for EEG foundation models? (arXiv:2609.33487, 2026-09)
- **Claim:** First isolated ablation of masking strategy for EEG SSL: 58 models across MAE and JEPA frameworks on 12 OpenEEGBench datasets; both frameworks agree on an optimal masking configuration and shared failure modes, and with a good mask the pipeline reaches REVE-level performance **at a fraction of REVE's pretraining compute**; also identifies a JEPA-specific "bias-inflation collapse" invisible to standard collapse detectors.
- **Method:** formalize spatio-temporal mask design; single pipeline, vary only masking; linear-probe evaluation.
- **Compute:** "fraction of REVE's compute" stated qualitatively; per-run budget not stated.
- **Limitations (stated):** linear probe only; two SSL frameworks.
- **vs vanilla JEPA:** none — it is the methodological template our constraints.md asks for (controlled, multi-config, small-compute ablation science). SPERA (arXiv:2610.10571) and EEG-JEPA (arXiv:2608.00114) are the concurrent "add geometry priors, scale data" EEG JEPAs.

### Are Joint-Embedding Predictive Objectives Effective for Longitudinal EHRs? (arXiv:2610.29528, 2026-10)
- **Claim (negative):** On MIMIC-IV, three JEPA formulations all train stably without collapse yet **consistently underperform masked-language-model pretraining**; shrinking targets reduces prediction error but does not recover downstream performance.
- **Method:** controlled comparison of JEPA variants vs MLM on EHR event sequences.
- **Compute:** not stated (MIMIC-IV scale — small).
- **Limitations (stated):** "stable latent prediction alone is insufficient…highlights the challenge of defining clinically meaningful latent targets for EHR."
- **vs vanilla JEPA:** none — the value is the clean negative: for irregular, sparse, high-entropy event data, latent targets are the unsolved part. The positive counterpoint arrived months earlier: Clin-JEPA (arXiv:2605.10840, 2026-05) made EHR JEPA work on MIMIC-IV via an LLM-as-encoder plus a five-phase co-training curriculum (naive co-training collapses; two-stage training degrades 1.23–1.36× under rollout vs 1.06× co-trained), serving 34 downstream tasks — i.e., the EHR transplant is not impossible, just expensive in training-protocol engineering.

### The Predictability Bias of Joint-Embedding Predictive Learning in Medical Imaging (arXiv:2610.13237, 2026-10)
- **Claim (diagnostic):** JEPA's point-prediction objective systematically pulls *unpredictable-from-context* features — i.e., exactly the sporadic pathology that matters clinically — toward predictable anatomy: prediction drops pathology detection skill 0.388→0.271 while anatomy barely moves (0.921→0.873), and pathology representations shift 34.7% toward matched controls.
- **Method:** TAP-JEPA, a ViT-B/3D trained on 113,611 CT volumes (competitive with SOTA CT encoders), then a replay audit of the exact mask/teacher/predictor pathway.
- **Compute:** 113k CT volumes, ViT-B/3D — institutional scale; the audit methodology is cheap.
- **Limitations (stated):** "contextual predictability is not a sufficient proxy for clinical relevance… objectives should retain diagnostic features regardless of their predictability."
- **vs vanilla JEPA:** names the deepest conceptual flaw of the whole family (JEPA by design discards what context cannot predict) with a quantitative audit protocol any small lab can replicate.

## Sciences and sensing (compact)

### SuperJEPA: Pretraining with a Supervision-Augmented Joint-Embedding Predictive Architecture for High Energy Physics (arXiv:2610.36121, 2026-10)
- **Claim:** Even when huge *labeled* simulation exists (so SSL seems pointless), adding a JEPA objective to supervised pretraining improves jet tagging across tasks, model sizes, and dataset sizes, for frozen and fine-tuned encoders.
- **Method/compute:** JEPA + supervised loss on simulated jets; compute not stated. Predecessors: HEP-JEPA (arXiv:2502.03933, 2025-02) pretrained on 100M JetClass jets by predicting embeddings of unseen jet constituents from a context fraction; JetParticle-JEPA (arXiv:2606.14813, 2026-06) is the concurrent efficiency-focused variant.
- **Open problem:** when does predictive SSL add information beyond labels — directly testable at small scale.

### S2S-JEPA: Predicting the Predictable at Subseasonal-to-Seasonal Timescales (arXiv:2610.03106, 2026-10)
- **Claim:** For the S2S "predictability desert," predicting *in latent space* — discarding unpredictable fine detail — matches/exceeds the ECMWF physics ensemble on several metrics at weeks 5–6.
- **Method/compute:** JEPA with design elements from AI weather models; compute not stated.
- **Note:** the mirror image of the medical-imaging predictability bias: here discarding the unpredictable is the *feature*, not the bug — the pair frames a genuine research question about when predictability-filtering helps vs harms.

### W-JEPA: Wavelet Joint-Embedding Predictive Architecture for Wearable Activity Recognition (arXiv:2610.19411, 2026-10)
- **Claim:** Tokenizing IMU windows into a fixed grid of wavelet tokens (scale × axis × time) and masking those gives +8.7 macro-F1 over the best published baseline across six wearable HAR benchmarks, holding up under held-out subjects.
- **Method/compute:** masked wavelet-token latent prediction with EMA teacher; compute not stated (HAR datasets are tiny).
- **vs vanilla JEPA:** the tokenizer encodes physics (multiscale motion); the objective is untouched — and everything is 4GB-sized.

### Exploring Joint-Embedding Predictive Architectures for Self-Supervised Representation Learning of Powder X-ray Diffraction Patterns (arXiv:2610.33310, 2026-10)
- **Claim:** JEPA on 1D XRD patterns lets lightweight frozen-probe heads approach much larger supervised ViTs for space-group classification and lattice-parameter regression, with latent space organizing physical transformations (peak broadening as smooth trajectories).
- **Method/compute:** masked self-prediction on 1D patterns; compute not stated (1D data — trivially small).
- **Note:** with IsoAlign for DNA–protein isoforms (arXiv:2611.00241), JEPA-HITS, DES-JEPA, astronomical light curves (arXiv:2606.28446) and wireless/6G (arXiv:2607.09798), this rounds out the "every 1D scientific signal now has a JEPA" picture. Other verified transplants, listed for coverage: ProteinJEPA (arXiv:2605.07554, 2026-05 — JEPA *supplements* MLM for protein LMs across 19 tasks and 3 seeds, but "JEPA-only training collapses downstream performance"), SAR target recognition via gradient-feature JEPA (arXiv:2311.15153, 2023-11 — among the earliest non-natural-image ports), and UI-JEPA for on-screen user-intent (arXiv:2409.04081, 2024-09).

### A note on names
The acronym space has collapsed: at least three unrelated "T-JEPA"s (tabular 2410.05016; trajectory similarity 2406.12913; temporal remote sensing 2610.05731), two "S-JEPA"s (EEG spatial attention 2403.11772; speech soft-clustering 2606.19398), two "TS-JEPA"s (2406.04853; 2509.25449), and A-JEPA vs Audio-JEPA vs WavJEPA. Any citation in this project must be by arXiv ID, never by nickname.

## Open problems in this slice

- **When does JEPA pretraining help at all?** Benefits are backbone-dependent in TS forecasting (2609.31680), negative for tabular foundation models (2609.25541) and longitudinal EHRs (2610.29528), and frozen-probe-only for molecular graphs (2609.04261). No one has a predictive theory of *which* (modality, backbone, data regime) triples benefit.
- **Predictability bias:** latent point-prediction keeps what context predicts and erases rare, unpredictable, often task-critical features (medical imaging, 2610.13237) — yet the same filtering is the stated advantage in S2S climate (2610.03106). Characterizing when it helps vs harms is open and small-compute-friendly.
- **Text remains unsolved:** deterministic latent regression conflicts with the many-valid-completions structure of language (2607.23531); current fixes need paired views at 3× compute (2509.14252) or a diffusion substrate (2606.00091). A target that "preserves multiple plausible completions" is an explicit open call.
- **Evaluation pathology:** linear probes + effective rank can read healthy on representations carrying zero instance information (2608.20516); JEPA-specific "bias-inflation collapse" is invisible to standard detectors (2609.33487). Cheap, trustworthy JEPA diagnostics are missing.
- **Masking/tokenization geometry per modality is folklore, not science:** audio papers disagree (curriculum 2311.15830 vs random-is-fine 2507.02915, while 2405.08679 shows image-domain design choices actively fail on audio); EEG got its first isolated masking ablation only in 2026 (2609.33487); most transplants succeed or fail on the tokenizer (W-JEPA 2610.19411, Point-JEPA 2404.16432, Stem-JEPA 2408.02514).
- **Latent target definition for sparse/irregular/high-entropy sequences** (EHR 2610.29528; DES vocabularies 2610.38445): what should the encoder be asked to predict when events, not patches, are the substrate?
- **Temporal/slow-feature collapse:** JEPA's slow-feature bias suppresses dynamics; fixes exist (2609.23881) but no agreed diagnosis or benchmark.
- **Does the LeJEPA isotropic prior survive structured modalities?** MM-LeJEPA already needed a correlated Gaussian for cross-modal data (2610.24681); nobody has checked graphs, point clouds, or irregular time series.
- **Heterogeneity (sensors, montages, vocabularies, domains)** is handled ad hoc per paper (2611.02489, 2610.19411, 2610.38445, 2610.10571); no principled shared-encoder story.
- **Position paper with explicit open-challenge list** for wireless/6G JEPA: multi-timescale prediction, action conditioning, distributed training, benchmarking (2607.09798).

## Relevance to a 4GB-VRAM project

- **Several slice papers already run at or below our budget:** T-JEPA pretrains in **0.34–3.64 A100-hours per dataset** (2410.05016); TS-JEPA used one V100 at batch 32 (2509.25449); seq-JEPA's full suite is one A100 + ResNet-18 on CIFAR/STL/3DIEBench (2505.03176); M-JEPA molecular runs are 15–25 min on a single GPU (2610.25163); W-JEPA, JEPA-HITS, PXRD-JEPA, Graph-JEPA live on tiny datasets. Reproducing-then-probing any of these is comfortably inside 300 GPU-hours with ≥3 seeds.
- **LeJEPA-style training halves our memory bill:** dropping the EMA teacher (SIGReg, 2511.08544; speech 2609.37798; time series 2607.00958; video 2608.27395; AV 2607.15295) removes the second encoder copy — on 3.5GB usable VRAM that is the difference between ViT-Tiny and ViT-Small. Open question we could own: **does SIGReg's isotropic prior hold on small/structured data** (graphs, UCR time series, SpeechCommands), echoing MM-LeJEPA's correlated-prior critique at tiny scale.
- **The slice's biggest gifts to us are the negative/diagnostic results**, all of which invite small-compute follow-ups: backbone-dependence in TS (2609.31680 — mechanism unexplained), probe/rank evaluation pathology (2608.20516 — audit harness released), bias-inflation collapse (2609.33487), predictability bias (2610.13237 — the replay-audit protocol needs only a trained small model). A careful multi-seed "when does the transplant help" study on UCR/UEA + SpeechCommands + tabular, with collapse diagnostics, matches both our constraints.md rigor rules and a visible 2026 hunger for such papers.
- **Masking-geometry science is cheap and unsettled:** the EEG masking ablation (2609.33487) reached REVE-level performance "at a fraction of the compute" purely by choosing masks well — the same isolated-ablation template applied to a second modality (audio spectrograms at SpeechCommands scale, or IMU wavelet tokens per 2610.19411) is directly feasible.
- **What to avoid:** anything requiring AudioSet-2M (2311.15830), >1M hours of video (2506.09985), 113k CT volumes (2610.13237's pretraining, though not its audit), 80k hours of EEG (2610.10571), or 7–8B-parameter LMs (2606.00091). Use their published numbers; never attempt their scale.
