# Core JEPA lineage — survey note

**Slice:** LeCun's position paper, I-JEPA, V-JEPA, V-JEPA 2, and official/major FAIR follow-ups.
**Compiled:** 2026-11-08. Every arXiv ID below was returned by the arXiv API, Semantic Scholar batch API, or a fetched arxiv.org page during this survey session. The LeCun position paper is on OpenReview, not arXiv.

Verification notes: citation counts (Semantic Scholar, 2026-11-08) are given for the pillars to justify the "key papers" ranking. Full-text HTML was fetched and inspected for the five most important papers (I-JEPA, V-JEPA, V-JEPA 2, LeJEPA, LeWM); other entries rely on API/search-returned abstracts.

---

## The blueprint

### A Path Towards Autonomous Machine Intelligence (OpenReview: BZ5a1r-kVsf, 2022-06 — not on arXiv)
- **Claim:** Position paper (LeCun, v0.9.2, June 27 2022) proposing a modular cognitive architecture — configurator, perception, world model, cost, actor, short-term memory — in which the world model is a *non-generative* Joint-Embedding Predictive Architecture (JEPA), stacked hierarchically (H-JEPA) across time scales and levels of abstraction.
- **Method:** All modules differentiable; prediction happens in representation space, not input space, so the model can ignore unpredictable detail; training is non-contrastive self-supervised (regularized to avoid collapse); planning = optimizing actions against the world model's predicted latents under a cost module.
- **Compute used:** none — pure position paper.
- **Limitations / open problems:** The paper is explicitly "a vision", not results; it leaves open how to train H-JEPA stably, how to regularize against collapse without heuristics, and how to plan over long horizons. (Reception was mixed; Schmidhuber publicly disputed novelty.) Essentially every paper below is an attempt to cash out one of these IOUs.

## Foundational image JEPAs (2023–2024)

### Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (arXiv:2301.08243, 2023-01)
- **Claim:** I-JEPA (Assran et al., FAIR; CVPR 2023; ~1,560 citations): predicting *representations* of masked target blocks from a context block beats pixel reconstruction (MAE) on ImageNet linear probes and semantic transfer, without hand-crafted view augmentations.
- **Method:** ViT context encoder sees one spread-out context block; a narrow ViT predictor predicts latents of 4 target blocks produced by an EMA target encoder; loss in latent space only. Masking design is the single most important ingredient: targets must be large enough to be semantic, context informative enough.
- **Compute used:** ViT-H/14 on ImageNet-1k: 16× A100, under 72 h (<1,200 GPU-hours), reported as >2× cheaper than iBOT-class methods. Still far beyond a 4GB laptop at this scale.
- **Limitations / open problems:** No explicit limitations section; relies on EMA teacher + stop-gradient heuristics against collapse (the problem LeJEPA later attacks), and its sensitivity to masking strategy is empirical, not understood (see arXiv:2609.32481).

### MC-JEPA: A Joint-Embedding Predictive Architecture for Self-Supervised Learning of Motion and Content Features (arXiv:2307.12698, 2023-07)
- **Claim:** (Bardes, Ponce, LeCun; ~68 citations) A single shared encoder can learn optical flow (motion) and content features jointly, with each objective helping the other.
- **Method:** Multi-task training: an M-JEPA flow branch (PWC-Net-style) trained on videos + VICReg content learning on ImageNet, sharing the encoder. Flow is on par with unsupervised flow baselines; content features comparable to common SSL methods on segmentation (KITTI, Sintel, Cityscapes, DAVIS).
- **Compute used:** not stated in abstract/summaries retrieved.
- **Limitations / open problems:** Least-followed branch of the lineage (citation count reflects it); the motion/content split was later re-attacked by others (e.g., MotionJEPA, arXiv:2609.23881, on temporal feature collapse).

### Learning by Reconstruction Produces Uninformative Features For Perception (arXiv:2402.11337, 2024-02)
- **Claim:** (Balestriero & LeCun, ICML 2024) The theoretical case for JEPA over autoencoding: reconstruction objectives align capacity with high-variance, perception-irrelevant subspaces.
- **Method:** Analysis + experiments: on TinyImagenet, projecting onto the top subspace explaining 90% of pixel variance yields 45% test accuracy vs 55% from the bottom 20%-variance subspace; reconstruction is characterized as wasteful, ill-conditioned (perceptual features learned last), and ill-posed. Masking noise helps, additive Gaussian noise does not, and mask benefit is shape/ratio/dataset-dependent.
- **Compute used:** not stated; experiments are TinyImagenet/ResNet scale (notably small — reproducible on our hardware).
- **Limitations / open problems:** States when reconstruction fails but not a full account of what latent prediction *keeps* (picked up by the predictability-bias literature, arXiv:2610.13237, 2610.27364).

### Learning and Leveraging World Models in Visual Representation Learning (arXiv:2403.00504, 2024-03)
- **Claim:** Image World Models / IWM (Garrido et al., FAIR; ~89 citations): extend the JEPA predictor from masked-patch filling to predicting effects of global photometric transformations in latent space, making the predictor a reusable world model.
- **Method:** JEPA with transformation-conditioned predictor; key recipe factors are conditioning, prediction difficulty, and capacity. An invariant predictor yields contrastive-like representations; an equivariant one yields MIM-like representations. Finetuning the *predictor* beats encoder finetuning on discriminative tasks at lower cost.
- **Compute used:** not stated in abstract (ViT-scale ImageNet training).
- **Limitations / open problems:** World model limited to photometric/masking transformations — no actions, no dynamics; the invariance-equivariance dial must be chosen per use case.

## Video lineage: V-JEPA → V-JEPA 2 → V-JEPA 2.1

### Revisiting Feature Prediction for Learning Visual Representations from Video (arXiv:2404.08471, 2024-04; released 2024-02)
- **Claim:** V-JEPA (Bardes et al., FAIR; TMLR 2024; ~700 citations): feature prediction *alone* — no pixels, no pretrained encoders, no text, no negatives — suffices to learn strong video representations.
- **Method:** Spatio-temporal multi-block masking (union of short- and long-range masks, ~90% masking ratio) over 3D patch grids; ViT video encoder + narrow predictor regress EMA-teacher latents. Trained on VideoMix2M (2M videos); evaluated frozen with attentive probes.
- **Compute used:** ViT-L/16 and ViT-H/16 trained 90K iterations at batch 3072 on A100 80GB (bf16); total GPU-hours not stated, but reported ~2× wallclock speedup vs pixel-prediction baselines. ViT-H/16 scores: 81.9% K400, 72.2% SSv2, 77.9% IN1K.
- **Limitations / open problems:** Representation-only — no actions, no planning; attentive-probe evaluation masks weaknesses in dense/geometric tasks (later exposed by V-JEPA 2.1 and Fovea-JEPA, arXiv:2610.34033).

### Intuitive physics understanding emerges from self-supervised pretraining on natural videos (arXiv:2502.11831, 2025-02)
- **Claim:** (Garrido et al., FAIR; ~94 citations) V-JEPA-class models pass violation-of-expectation intuitive-physics tests zero-shot — "jointly learning an abstract representation space while predicting missing parts of sensory input ... is sufficient to acquire an understanding of intuitive physics" — so core knowledge need not be innate.
- **Method:** Measure prediction "surprise" of frozen video models on IntPhys, GRASP, InfLevel; compare against pixel-prediction and multimodal-LLM baselines; ablate data, objective, and model size.
- **Compute used:** evaluation of pretrained V-JEPA models plus ablation retrainings; totals not stated. The surprise-based protocol itself is cheap (inference only).
- **Limitations / open problems:** Performance is uneven across properties and datasets (98% IntPhys vs 62% InfLevel); authors note V-JEPA "is not uniformly accurate under all conditions"; data diversity, size, and prediction task all matter.

### V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning (arXiv:2506.09985, 2025-06)
- **Claim:** (FAIR; ~1,049 citations) One self-supervised video model supports understanding (77.3% SSv2 top-1), prediction (EK100 action anticipation SOTA), and zero-shot robot planning, via a small action-conditioned post-training stage.
- **Method:** Stage 1: scale V-JEPA masked latent prediction to >1M hours of internet video, encoder up to ~1B params (ViT-g). Stage 2 (V-JEPA 2-AC): freeze the encoder, post-train an action-conditioned predictor on <62 h of unlabeled DROID robot video; plan by MPC against image goals; deployed zero-shot on Franka arms in two labs (16 s/plan vs 4 min for Cosmos). Also aligned with an 8B LLM for video QA (84.0 PerceptionTest).
- **Compute used:** 128× H100 (batch 256) for pretraining stages; 512× H100 for stages 2-3 (batch 2048/1024). The headline FAIR compute of the lineage.
- **Limitations / open problems (stated):** (i) sensitivity to camera positioning — action coordinate frame must be inferred implicitly and "we manually tried different camera positions"; (ii) long-horizon planning degrades (autoregressive error accumulation; ~16 s horizon; hierarchical multi-scale models named as future work); (iii) goals must be images, not language; (iv) anticipation accuracy degrades beyond 1 s and is kitchen-vocabulary-bound on EK100.

### V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning (arXiv:2603.14482, 2026-03)
- **Claim:** (FAIR + U. Zaragoza) V-JEPA 2 was strong globally but weak on fine-grained structure; adding a Dense Prediction Loss over *visible context tokens* (not just masked ones) plus deep self-supervision, a high-resolution cool-down, and multimodal tokenizers yields SOTA linear-probe monocular depth (ViT-G) and ~+20% zero-shot grasping on real Franka arms.
- **Method:** Same JEPA backbone/data as V-JEPA 2; the loss now also supervises unmasked tokens — a notable reversal of the masked-only orthodoxy. Code merged into facebookresearch/vjepa2.
- **Compute used:** not stated in material retrieved; same ~1M-hour data regime, ViT-G scale (assume V-JEPA 2-class compute).
- **Limitations / open problems:** Dense-vs-global tension managed, not dissolved; most numbers are author-reported and recent (v2 2026-03-17), with little independent replication yet.

## JEPA world models for planning (the NYU/FAIR control branch)

### DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning (arXiv:2411.04983, 2024-11)
- **Claim:** (Zhou, Pan, LeCun, Pinto; ~572 citations) You don't need to learn the encoder at all: latent dynamics trained on frozen DINOv2 patch features enable zero-shot goal-reaching MPC without reconstruction or reward.
- **Method:** Frozen DINOv2 patch tokens as state; train an action-conditioned transformer dynamics model on offline trajectories; plan by optimizing actions so predicted future features match goal-image features.
- **Compute used:** not stated in abstract; dynamics model is modest (encoder is frozen — pretrained at someone else's expense).
- **Limitations / open problems:** Inherits whatever DINOv2 does not encode (e.g., velocity — see arXiv:2610.04585 on the general single-frame blind spot); offline data coverage bounds planning competence.

### Navigation World Models (arXiv:2412.03572, 2024-12)
- **Claim:** (Bar et al., incl. LeCun; CVPR 2025) A controllable video-generation world model for navigation: predict future egocentric observations given past frames and navigation actions, enabling planning with novel constraints.
- **Method:** Conditional Diffusion Transformer (CDiT) scaled to 1B params, trained on egocentric human and robot video; in unfamiliar environments imagines trajectories from a single image. NB: this is the *generative* branch of LeCun-group world models, in tension with the pure-JEPA line — useful as a contrast point.
- **Compute used:** 1B-param diffusion transformer; GPU totals not stated in material retrieved.
- **Limitations / open problems:** Pixel-space generation pays for visual detail that planning may not need (the exact critique V-JEPA 2 makes of video-generation planners: planning by generating video is computationally expensive).

### Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics Models (arXiv:2502.14819, 2025-02)
- **Claim:** PLDM (Sobal, Zhang, Cho, Balestriero, Rudner, LeCun; NeurIPS 2025; ~137 citations): across controlled data regimes, JEPA-based latent planning generalizes to unseen layouts and is far more data-efficient than model-free RL, which wins only with abundant high-quality data.
- **Method:** Learn latent dynamics with a reconstruction-free JEPA objective from reward-free offline trajectories (maze/navigation layouts); plan with MPPI at test time; systematic comparison vs model-free GC-RL across data quality, diversity, and stitching demands.
- **Compute used:** not stated; environments are 2D navigation-scale — this is small-compute science, closest in spirit to what a 4GB project can do.
- **Limitations / open problems:** Simple, fully-observed 2D environments; the follow-up question — does the conclusion survive partial observability and stochasticity — is taken up by EpicWorldModel (arXiv:2610.05996) and MA-JEPA (arXiv:2609.33563).

## The 2025–26 "Le" turn: heuristics-free JEPAs

### LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures (arXiv:2509.14252, 2025-09)
- **Claim:** (Huang, LeCun, Balestriero; ICLR 2026) Adding a JEPA-style embedding-space prediction loss between paired views (e.g., text ↔ code) on top of the generative loss improves LLM finetuning and pretraining, with robustness to overfitting.
- **Method:** Sequence embedding = last token's final-layer hidden state; two views encoded in separate forward passes; JEPA loss ties them; standard next-token loss preserved. Tested on Llama3, Gemma2, OpenELM, Olmo across NL-RX, GSM8K, Spider, RottenTomatoes.
- **Compute used:** not stated; finetuning-scale (multi-view forward passes add cost).
- **Limitations / open problems:** Needs paired views of the "same knowledge"; follow-up ER-JEPA (arXiv:2609.36952) argues alignment alone doesn't give accurate, stable prediction.

### LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics (arXiv:2511.08544, 2025-11)
- **Claim:** (Balestriero & LeCun; ~328 citations in 12 months) The isotropic Gaussian is *provably* the embedding distribution minimizing downstream risk; enforcing it with SIGReg (random 1D projections + Epps–Pulley characteristic-function test) plus the prediction loss gives a JEPA with **no stop-gradient, no EMA teacher, no whitening** — one trade-off hyperparameter, linear time/memory, DDP-friendly.
- **Method:** Loss = JEPA prediction + SIGReg; Cramér–Wold argument makes 1D marginal matching sufficient; bounded gradients/curvature by construction. Validated across ViTs, ConvNeXts, ResNets, MaxViTs, Swin, approaching 1B params on ImageNet-1k; on small domain datasets (Galaxy10, Food101), *direct* LeJEPA pretraining beats DINOv2-based transfer.
- **Compute used:** up to ~1B-param ImageNet runs (totals not stated), but the method's selling point is the opposite end: stability across hyperparameters/architectures without tuning sweeps, single-GPU-friendly (cross-GPU sampling "can be omitted for single-GPU training").
- **Limitations / open problems (stated/implied):** isotropic Gaussian target assumes Euclidean geometry and task-agnostic priors — immediately contested by LocaLeJEPA (arXiv:2610.28458, non-Euclidean priors), MM-LeJEPA (arXiv:2610.24681, multimodal correlation), and Beyond Gaussian Worlds (arXiv:2609.21656, non-Euclidean identifiability).

### LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels (arXiv:2603.19312, 2026-03)
- **Claim:** (Maes, Le Lidec, Scieur, LeCun, Balestriero) First stable *end-to-end* JEPA world model from raw pixels with a two-term loss (next-latent prediction + SIGReg); **~15M params, trained on a single GPU in a few hours**; plans up to 48× faster than foundation-model world models (DINO-WM) while competitive on 2D/3D control, beating DINO-WM and PLDM on Push-T.
- **Method:** ViT-Tiny encoder (~5M, patch 14) + 6-layer transformer predictor (~10M) with AdaLN action conditioning; everything trained jointly; planning via Cross-Entropy Method MPC in latent space (<1 s per plan); latents probe positively for physical quantities; surprise evaluation flags implausible events.
- **Compute used:** ~15M params, single GPU, a few hours — the first official lineage paper fully inside a 4GB/300-GPU-hour budget.
- **Limitations / open problems (stated):** "Planning remains restricted to short horizons, motivating hierarchical world modeling"; relies on offline datasets with coverage — "low data diversity weakens SIGReg in simple, low-dimensional environments where matching a high-dimensional Gaussian prior is harder"; depends on action labels (inverse dynamics named as the fix); large-video pretraining left to future work.

**FAIR-adjacent follow-ups in the same program (late 2026)** — these extend the LeJEPA/LeWM program and share authors with the core lineage.

### Proving and Improving the Platonic Representation Hypothesis with JEPAs (arXiv:2610.39302, 2026-10)
- **Claim:** (Balestriero & LeCun) A *Platonic Representation Theorem*: JEPAs trained separately on any number of modalities learn the same representation up to one rotation — turning the scaling conjecture into a provable property of the architecture class.
- **Method:** Theory building on JEPA identifiability; constructive recipe rather than empirical scaling study.
- **Compute used:** not stated (theory-first).
- **Limitations / open problems:** guarantees are up to rotation and under the JEPA assumptions; empirical scope at scale untested.

### LeHami: Symplectic Latent Dynamics for World Models (arXiv:2610.15267, 2026-10)
- **Claim:** (Yalovetzky, Balestriero, LeCun) Replacing the free-form predictor with an action-conditioned Hamiltonian flow on structured latents (q,p), integrated by exactly symplectic leapfrog, preserves phase-space volume and rules out long-rollout latent contraction by construction.
- **Method:** Structured predictor; anti-collapse via physics-inspired architecture instead of (or alongside) distributional regularization.
- **Compute used:** not stated.
- **Limitations / open problems:** applies to dynamics well-modeled as Hamiltonian; dissipative/contact-rich dynamics unclear.

### LeWAM: End-to-End World and Action Modeling with JEPAs (arXiv:2610.12818, 2026-10)
- **Claim:** (Fu, Siebert, Halicki, Balestriero) One model jointly trained on next-latent prediction + action flow matching + isotropic Gaussian constraint supports both planning and policy extraction, removing the "representation first, control later" pipeline.
- **Method:** Joint objective over latent dynamics and action generation on top of the LeJEPA-style regularizer.
- **Compute used:** not stated.
- **Limitations / open problems:** inherits LeWM's short-horizon and offline-coverage issues.

### DSReg: Provably Recovering Individual World Latents without Reconstruction (arXiv:2610.09457, 2026-10)
- **Claim:** (Zheng, Klindt, Balestriero, Schölkopf) JEPAs identify the latent state only up to a linear transformation, so individual factors stay mixed; DSReg closes this gap, recovering individual world latents without reconstruction, supervision, or distributional asymmetries.
- **Method:** Adds a regularizer with identifiability guarantees to the JEPA objective (theory + experiments).
- **Compute used:** not stated.
- **Limitations / open problems:** identifiability holds under stated assumptions; follow-up work (Beyond Gaussian Worlds, arXiv:2609.21656) probes how geometry assumptions limit such results.

### Preserving Unstable Modes Through Inverse Dynamics in JEPA World Models (arXiv:2610.07540, 2026-10)
- **Claim:** (Toso, LeCun, Anderson, Bounou) Next-step prediction + anti-collapse regularization can *discard the unstable modes* a controller most needs; adding an inverse-dynamics objective preserves them.
- **Method:** Control-theoretic analysis of what JEPA latents retain for systems with unstable dynamics; inverse dynamics as the corrective auxiliary loss.
- **Compute used:** not stated.
- **Limitations / open problems:** shows one failure/fix pair; a general account of task-relevant information retention is open (ties to predictability bias below).

### AD-E2E-JEPA: A Joint-Embedding Predictive Architecture For End-to-End Autonomous Driving (arXiv:2609.34085, 2026-09)
- **Claim:** (Zhu, Zhang, LeCun, Choromanska) Systematic evaluation of action-conditioned JEPA world models (LeWM, DINO-WM, JEPA-WM) for end-to-end autonomous driving under goal-conditioned zero-shot planning, isolating world-model quality from policy learning.
- **Method:** Common benchmark protocol with ground-truth goal evaluation; then an improved JEPA for driving.
- **Compute used:** not stated.
- **Limitations / open problems:** driving-domain; confirms cross-domain transfer of the LeWM recipe is non-trivial.

## Scaling, analysis, and critique (what the ecosystem learned)

### RoboJEPA: Scaling Robotic Latent World Models (arXiv:2610.10515, 2026-10)
- **Claim:** First principled scaling-law study for JEPA world models: imagination error on a 12-embodiment robotic dataset follows predictable scaling with model size, data, and compute.
- **Method:** Train a family of JEPA world models across scales on large multi-embodiment robot data; fit scaling curves for rollout error.
- **Compute used:** large-scale (12 embodiments); totals not stated in abstract.
- **Limitations / open problems:** the paper's own premise — "we lack a principled way to estimate how capabilities scale" — remains open below/above the studied range; whether latent-rollout error predicts *control* performance is the deeper question (cf. 2609.30436, 2610.02860).

### Drive vs. Decay: On the Training Dynamics of Joint-Embedding Predictive Architectures (arXiv:2610.02344, 2026-10)
- **Claim:** An early-training stability theory unifying the anti-collapse heuristics: linearizing the coupled JEPA gradient flow around the trivial fixed point yields a per-mode ratio μ=γ/σ (driving force vs decay) that predicts whether a mode collapses.
- **Method:** Spectral analysis of the encoder-predictor gradient flow; factorizes stability into data-side and predictor-side terms; explains why EMA/stop-gradient/regularizers work.
- **Compute used:** not stated; theory with small-scale verification — reproducible at our scale.
- **Limitations / open problems:** early-training linearization; late-stage dynamics and dimensional-collapse plateaus not covered.

### Frozen in a Frame: The Velocity Blind Spot in JEPA World Models (arXiv:2610.04585, 2026-10)
- **Claim:** Single-frame JEPA world models *cannot* encode velocity — a renderer without motion blur draws from configuration alone — confirmed on the official released LeWM checkpoints across four benchmarks.
- **Method:** Probing official checkpoints; structural argument independent of encoder.
- **Compute used:** evaluation-only (checkpoint probing) — near-zero.
- **Limitations / open problems:** multi-frame context windows or velocity-aware encoders are the obvious fixes; how much control performance this blind spot costs is open (cf. MotionJEPA arXiv:2609.23881 on temporal feature collapse).

### JEPA Learns What the Mask Leaves Unrecoverable (arXiv:2609.32481, 2026-09)
- **Claim:** A measurement-theoretic account of why block masks work and scattered masks fail: a mask is a linear measurement; wavelet atoms supported inside the hidden region fall in its null space, so the JEPA loss only forces the encoder to capture what the mask makes unrecoverable from low-level cues.
- **Method:** Analysis in compactly supported wavelet bases; explains I-JEPA's empirically crucial masking choices.
- **Compute used:** not stated; analysis-first.
- **Limitations / open problems:** turns masking design from folklore into theory, but optimal mask design per-domain remains open.

## Reproduction, efficiency, and small-scale evidence (2025–26)

### Rethinking JEPA: Compute-Efficient Video SSL with Frozen Teachers (arXiv:2509.24317, 2025-09)
- **Claim:** (SALT) The EMA teacher — a defining V-JEPA component — is unnecessary: a *frozen* teacher trained by cheap pixel reconstruction, then distilled via masked-latent prediction, matches the paradigm while decoupling teacher and student.
- **Method:** Two stages: (i) train target encoder with pixel reconstruction under V-JEPA masking; (ii) freeze it, train student to predict its latents on masked regions. Unregularized, no EMA, simpler model selection.
- **Compute used:** not stated in abstract; pitched as compute-efficient video SSL.
- **Limitations / open problems:** teacher quality bounds the student; revives the "does latent prediction need a *learned-jointly* target?" question.

### What Drives Success in Physical Planning with Joint-Embedding Predictive World Models? (arXiv:2512.24497, 2025-12)
- **Claim:** (Terver, Yang, Ponce, Bardes et al. — lineage authors) A component-level study of "JEPA-WMs": which technical choices (representation, planner, objective) actually drive physical-planning success.
- **Method:** Systematic ablation across the JEPA-WM family's key components.
- **Compute used:** not stated in abstract.
- **Limitations / open problems:** the fact this study was needed shows the recipe is still folklore; complements RoboJEPA's scaling view with a component view.

### stable-worldmodel-v1: Reproducible World Modeling Research and Evaluation (arXiv:2602.08968, 2026-02)
- **Claim:** (Maes, Le Lidec et al. — the LeWM authors) Most world-model implementations are publication-specific and bug-prone; SWM provides a modular, tested ecosystem: data collection, standardized environments with controllable factors of variation, planners, baselines.
- **Method:** Software/benchmark infrastructure (the base of the LeWM codebase).
- **Compute used:** n/a (infrastructure).
- **Limitations / open problems:** standardization is new and contested (see the reproduction below).

### The Evaluation Protocol Determines the Result: An Independent Reproduction of LeWorldModel on TwoRoom (arXiv:2608.10145, 2026-08)
- **Claim:** An independent reimplementation of LeWM on TwoRoom, done for **~$25 of rented compute with all evaluation on one laptop CPU**, reaches 94.0% goal success vs 84.0% for the authors' released checkpoint under the same protocol — but only after reverse-engineering four undocumented evaluation conventions that "determine the outcome and appear in no released configuration file".
- **Method:** Clean-room reimplementation + controlled protocol comparison; reproduces the representation probe (position Pearson r = 0.9988 vs reported 0.996).
- **Compute used:** ~$25 rented compute; CPU-only evaluation — the cheapest paper in this survey.
- **Limitations / open problems:** single environment; headline message is that world-model results are protocol-fragile.

### Learning Radio Astronomical Representations with LeJEPA and Very Small Models (arXiv:2608.30594, 2026-08)
- **Claim:** LeJEPA pretraining of **~6M-parameter** vision models directly on Radio Galaxy Zoo images competes with (much larger) natural-image foundation-model transfer for radio-galaxy morphology tasks.
- **Method:** Pretrain very small ViTs with LeJEPA on domain data; compare against established SSL frameworks and foundation-model adaptation.
- **Compute used:** very small models (~6M params); totals not stated but inherently small-scale.
- **Limitations / open problems:** single scientific domain; exactly the kind of study that maps LeJEPA's small-scale behavior — and it is already partly done, raising the bar for novelty at tiny scale.

---

## Open problems in this slice

- **Long-horizon latent planning.** Autoregressive latent rollouts degrade; V-JEPA 2 caps at ~16 s and names hierarchical multi-scale prediction as future work (2506.09985); LeWM states "planning remains restricted to short horizons" (2603.19312); Metro-WM shows unconstrained latent sub-goal prediction is "fundamentally flawed" (2609.31868); Time-to-Goal shows JEPA costs don't order states by temporal progress (2611.05847). H-JEPA from the 2022 position paper is still unbuilt.
- **What JEPA keeps vs discards (predictability bias).** Latent prediction drops unpredictable-but-critical information: unstable control modes (2610.07540), velocity from single frames (2610.04585), rare pathology in CT (2610.13237); set-level characterizations are just beginning (2610.27364). No general theory of task-relevant retention.
- **Anti-collapse: heuristics → theory, but geometry is contested.** LeJEPA's isotropic-Gaussian optimality (2511.08544) resolved the EMA/stop-gradient folklore, yet assumes Euclidean, task-agnostic embeddings — challenged for non-Euclidean priors (2610.28458, 2609.21656) and multimodal structure (2610.24681); early-training collapse dynamics only partially explained (2610.02344).
- **Determinism under partial observability.** Core JEPAs are deterministic point predictors; multiple plausible futures (occlusion, stochastic dynamics) break them (EpicWorldModel 2610.05996); probabilistic JEPAs are embryonic.
- **Action grounding and goal specification.** V-JEPA 2-AC needs manual camera placement and image goals, not language (2506.09985); LeWM needs action labels (2603.19312); whether action-conditioning suffices to recover causal mechanisms is open (2609.31161).
- **Do the latents mean anything?** JEPA latents are identifiable only up to linear mixing (2610.09457); pre-registered tests find claimed physical organization fails against untrained baselines (2611.05577); interpretability of latent world states is an open agenda (2610.25296).
- **Scaling laws and evaluation.** Only one scaling study exists (RoboJEPA 2610.10515), and the link between latent prediction error and downstream control/task performance is unreliable (2610.02860, 2609.30436).
- **Masking as theory, not folklore.** I-JEPA showed masking is the most important design choice (2301.08243); a principled account only appeared in 2026 (2609.32481) and per-domain mask design is unresolved.
- **Is a jointly-learned (EMA) teacher even necessary?** SALT shows a frozen reconstruction-trained teacher suffices for video (2509.24317), while LeJEPA removes the teacher entirely (2511.08544) — the field has two incompatible simplifications and no clean comparison.
- **Protocol fragility and reproducibility.** An independent LeWM reproduction found four undocumented evaluation conventions that flip the headline number (2608.10145); the LeWM authors themselves shipped standardization infrastructure in response to the same problem (2602.08968); which components drive planning success is still being sorted out empirically (2512.24497).
- **Training-pipeline efficiency.** Multi-mask JEPA training wastes GPU work on redundant branches and token routing (Mask-Aware Execution, 2609.22674) — unsolved even at FAIR scale, and binding at ours.

## Relevance to a 4GB-VRAM project

- **LeWM is the existence proof for our regime.** The current official lineage flagship (2603.19312) is ~15M params, trained end-to-end on a single GPU in a few hours — inside our ≤30M-param, ≤96h-run envelope (constraints.md). Its stack (ViT-Tiny + 6-layer predictor + SIGReg + CEM planning, code at github.com/lucas-maes/le-wm) is a reproducible baseline, and its stated weaknesses (short horizons, SIGReg failure in low-diversity/low-dimensional data, action-label dependence) are open problems attackable at our scale.
- **LeJEPA removes the EMA memory tax and the hyperparameter sweeps.** No EMA teacher means we don't hold 2× encoder params (constraints.md's stated planning assumption for JEPA training); one trade-off hyperparameter means no sweep budget; and its own evidence says direct pretraining on *small* datasets beats DINOv2 transfer — a pro-small-data result from the lineage itself. STL-10/CIFAR-scale LeJEPA is squarely feasible.
- **The cheap-science seams are analysis, not scale.** Drive-vs-Decay-style training-dynamics theory (2610.02344), velocity/information-retention probes of *released* checkpoints (2610.04585 did its headline result with evaluation only), predictability-bias characterization (2610.27364), and mask-design theory (2609.32481) all produce publishable results with trivial GPU budgets — matching constraints.md's "science over scale" route.
- **Surprise/violation-of-expectation evaluation is inference-only.** The IntPhys protocol (2502.11831) and LeWM's surprise metric cost almost nothing to run and adapt to toy physics environments.
- **PLDM's experimental design is the template for small world-model studies.** Controlled offline-data regimes in 2D navigation (2502.14819) — data quality/diversity/stitching axes — were enough for a NeurIPS paper; the environments are CPU-cheap (our 20 cores) and the models tiny.
- **What to never attempt:** I-JEPA at ViT-H is ~1,200 A100-hours (2301.08243); V-JEPA is 90K iterations at batch 3072 on A100-80GB fleets (2404.08471); V-JEPA 2 used 128-512 H100s (2506.09985). Comparisons to these must use their published numbers or our-scale reimplementations of the *objectives*, never the recipes.
- **Tiny-scale JEPA work is now demonstrably publishable — and partially taken.** LeJEPA at ~6M params on domain data already exists (2608.30594); an independent LeWM reproduction cost ~$25 with CPU evaluation (2608.10145); SALT's frozen-teacher recipe (2509.24317) removes the EMA memory tax for video-style training. Build on these rather than rediscovering them.
- **Use the lineage's own tooling.** stable-worldmodel (2602.08968) + the le-wm and lejepa repos give tested environments, planners and baselines with controllable factors of variation — adopting them buys credibility and saves budget vs bespoke infra.
- **Open niche visible from this slice:** nobody in the lineage has published a systematic *tiny-scale* JEPA study (collapse dynamics, masking, SIGReg behavior, horizon limits) with multi-seed rigor; 2026's third-party papers (CI-JEPA 2610.05043, M-JEPA 2610.25163, etc.) show small-compute JEPA papers are viable, and the theory papers give falsifiable predictions (μ=γ/σ stability ratio; Gaussian-prior failure at low data diversity; velocity blind spot; frozen-teacher sufficiency) that a 4GB GPU can test — with the protocol-fragility lesson of 2608.10145 arguing for exactly the multi-seed, pre-registered rigor constraints.md demands.
