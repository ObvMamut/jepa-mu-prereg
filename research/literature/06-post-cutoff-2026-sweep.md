# Post-Cutoff Sweep: JEPA Literature, Nov 2025 – Nov 2026

**Slice**: everything JEPA-related submitted to arXiv between 2025-11-01 and 2026-11-08, surveyed 2026-11-08.
**Sources**: arXiv Atom API (`all:"JEPA"` → **529 results** in the window; `all:"joint-embedding predictive"` → 296; `all:"world model" AND "self-supervised"`; all 529 JEPA hits enumerated), Semantic Scholar bulk search (400 hits Nov 2025–Sep 2026), WebSearch for discovery. Every arXiv ID below was returned by an API call or fetched abstract page in this session.

**Headline**: the field exploded. Pre-cutoff, JEPA papers numbered in the dozens; this 12-month window has **~530 arXiv papers that mention JEPA**, including an entire sub-literature of exactly the kind of small-scale JEPA science this project targets. Two releases structured the whole year: **LeJEPA** (Nov 2025) made heuristic-free JEPA training a commodity, and **LeWorldModel** (Mar 2026) made a ~15M-param, single-GPU, end-to-end JEPA world model the community's standard substrate. Dozens of papers are "take LeWM/LeJEPA, find a failure mode on PushT/TwoRoom-scale benchmarks, propose a small fix" — i.e., the obvious low-compute questions are being taken at a rate of several per week.

---

## 1. The LeJEPA program: theory-grounded anti-collapse

The dominant storyline of the year. Anti-collapse by distribution matching (embeddings → isotropic Gaussian) replaced EMA/stop-gradient heuristics, then immediately spawned a debate about whether the isotropic Gaussian is the *right* target.

### LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics (arXiv:2511.08544, 2025-11)
- **Claim**: a comprehensive JEPA theory identifying the isotropic Gaussian as the optimal embedding distribution for minimizing downstream prediction risk, instantiated as a lean training objective (Balestriero & LeCun).
- **Method**: JEPA predictive loss + SIGReg (Sketched Isotropic Gaussian Regularization: random 1D projections + characteristic-function matching). Single trade-off hyperparameter, linear time/memory, no stop-gradient, no teacher–student EMA, no schedulers; ~50 lines of code.
- **Compute**: not stated per-run; validation spans 10+ datasets and 60+ architectures (ResNets, ViTs, ConvNets); flagship number is ImageNet-1k ViT-H/14 linear probe 79% (far beyond our budget, but the paper claims stability across scales and domains).
- **Limitations/open**: optimality is proven for worst-case (task-averaged) risk; whether specific downstream tasks prefer structured, anisotropic geometry is left open — and became the year's central controversy (see §2, AnisoWM, Beyond Gaussian Worlds).

### KerJEPA: Kernel Discrepancies for Euclidean Self-Supervised Learning (arXiv:2512.19605, 2025-12)
- **Claim**: SIGReg is one member of a family of kernel-based (sliced-MMD) regularizers; other kernels/priors give better training stability and design flexibility.
- **Method**: generalizes LeJEPA's Epps–Pulley test to arbitrary kernels and priors; computes closed-form high-dimensional limits of sliced discrepancies; trains vision learners at scale with the alternatives.
- **Compute**: not stated.
- **Limitations/open**: which kernel/prior combination is best per domain is empirical; opens a design space rather than closing it.

### When Does LeJEPA Learn a World Model? (arXiv:2605.26379, 2026-05)
- **Claim** (Klindt, LeCun, Balestriero): LeJEPA's alignment + Gaussian-regularization objective provably recovers the true latent state *up to a linear (orthogonal) transformation* for worlds with stationary additive-noise latent dynamics — and the Gaussian is the *unique* distribution with this guarantee.
- **Method**: identifiability theory in the nonlinear-ICA tradition; graceful-degradation bounds when objectives are only approximately met; argues linear identifiability suffices for optimal latent-space planning. Code: klindtlab/lejepa-identifiability.
- **Compute**: not stated (theory + synthetic validation; metadata from arXiv abstract listing via web search, not the Atom API — the title "LeJEPA" does not tokenize to match `all:"JEPA"`).
- **Limitations/open**: unresolvable symmetries remain (e.g., rotation invariance of the Gaussian); restricted world class; individual latents stay mixed (see DSReg).

### Beyond Gaussian Worlds: Latent Geometry Matters for JEPAs (arXiv:2609.21656, 2026-09)
- **Claim**: Gaussian uniqueness is *not* universal — for latents on embedded Riemannian manifolds (sphere, torus), other distribution targets admit linear recovery, and geometrically mismatched targets distort latent structure.
- **Method**: extends the Klindt et al. (2026) analysis to manifold-supported latents; derives recovery conditions and a tighter approximate-recovery bound for the spherical case; experiments on Gaussian/spherical/toroidal and Clifford-torus synthetic worlds.
- **Compute**: not stated; synthetic latent-space experiments (tiny).
- **Limitations/open**: assumes the latent geometry is known; how to select/learn the right target geometry for real data is open.

### LocaLeJEPA: Maximum Entropy Representations under Geometric Priors (arXiv:2610.28458, 2026-10)
- **Claim**: LeJEPA's global isotropic-Gaussian target conflicts with non-Euclidean embedding geometries; a locally-Euclidean distribution-matching regularizer (LocaLeReg) beats LeJEPA with hyperbolic ViTs, equivariant CNNs, and even plain ViTs.
- **Method**: manifold-theoretic reformulation of LeJEPA's entropy-maximization property; local distribution matching instead of a global Gaussian target.
- **Compute**: not stated; ImageNet-1K training with ViT-S/8 up to ViT-L/14 (beyond our budget at that scale).
- **Limitations/open**: inherits the open question of which geometric prior fits which domain.

### DSReg: Provably Recovering Individual World Latents without Reconstruction (arXiv:2610.09457, 2026-10)
- **Claim**: closes the gap left by linear-only identifiability: under "Structural Diversity" (distinct dependency footprints per latent), a dependency-sparsity regularizer recovers *individual* world latents up to signed permutation — no decoder, no labels, post hoc on any LeJEPA-style checkpoint.
- **Method**: builds on LeJEPA's linear identifiability; applies DSReg post hoc to linearly identified representations, reusing trained checkpoints.
- **Compute**: not stated; synthetic regimes, world-model probes, learned visual encoders.
- **Limitations/open**: requires the Structural Diversity condition; behavior when footprints overlap heavily untested.

**Also in this family** (verified IDs, not expanded): λ-JEPA spectral anti-collapse on the *backbone* rather than projector, improves over LeJEPA/LeVJEPA (arXiv:2609.35288); VISReg, variance + sliced-Wasserstein sketching hybrid of VICReg and SIGReg (arXiv:2606.02572); Rectified LpJEPA, sparse/rectified maximum-entropy targets instead of dense Gaussians, ICML 2026 (arXiv:2602.01456); MM-LeJEPA, correlated-Gaussian target for multimodal pairs (arXiv:2610.24681); Sub-JEPA, Gaussian constraints in random subspaces to soften the ambient-space prior (arXiv:2605.09241); SIGReg reinterpreted as active-inference variational free energy (arXiv:2607.13612); Var-JEPA, ELBO-based variational formulation bridging JEPA and generative SSL, ICML 2026 (arXiv:2603.20111); VJEPA, probabilistic/Bayesian JEPA with collapse-avoidance guarantees (arXiv:2601.14354).

---

## 2. Small-scale end-to-end JEPA world models: the LeWM ecosystem

This is the project's direct competitive neighborhood. A ~15M-param world model trainable in hours on one GPU became the standard testbed, with public checkpoints (PushT, TwoRoom, Reacher, Cube, PointMaze, OGBench), and a swarm of papers probing and patching it.

### LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels (arXiv:2603.19312, 2026-03)
- **Claim**: the first JEPA that trains stably end-to-end from raw pixels with only two loss terms (next-embedding prediction + Gaussian latent regularizer), cutting tunable loss hyperparameters from six to one vs. the only prior end-to-end alternative.
- **Method**: LeJEPA-style SIGReg regularization applied to an action-conditioned latent world model; MPC/CEM planning in latent space; probing shows physical quantities decodable; surprise scores detect implausible events.
- **Compute**: **~15M parameters, single GPU, a few hours** — squarely inside our envelope. Code public (lucas-maes/le-wm); community checkpoints and datasets on HuggingFace.
- **Limitations/open**: later papers found its latents miss velocity (arXiv:2610.04585), go action-insensitive on multi-object scenes (arXiv:2610.03137), and rank actions poorly open-loop (arXiv:2609.05461) — the model is now the field's favorite thing to break.

### What Drives Success in Physical Planning with Joint-Embedding Predictive World Models? (arXiv:2512.24497, 2025-12)
- **Claim** (FAIR, TMLR): a component-by-component ablation of the "JEPA-WM" family (architecture, training objective, planning algorithm) yielding a recipe that beats DINO-WM and V-JEPA-2-AC on navigation and manipulation.
- **Method**: systematic study over simulated environments and real robot data; per-seed variability reported; data-scaling experiments; theory appendix on autoregressive rollout.
- **Compute**: not stated; code, data and checkpoints released (facebookresearch/jepa-wms) — a ready-made baseline zoo for us.
- **Limitations/open**: ablations are at FAIR scale; whether the recipe's rankings hold at 4GB scale is exactly the kind of replication question left open.

### A Lightweight Library for Energy-Based Joint-Embedding Predictive Architectures (EB-JEPA) (arXiv:2602.03604, 2026-02)
- **Claim**: open-source modular JEPA implementations spanning images → video → action-conditioned world models, each designed for **single-GPU training within a few hours**.
- **Method**: self-contained examples: CIFAR-10 image JEPA with component ablations (91% probe accuracy), Moving-MNIST multi-step video prediction, Two-Rooms action-conditioned world model (97% planning success); ablations of each regularization component against collapse.
- **Compute**: single GPU, hours, per example — the closest existing artifact to this project's constraints.
- **Limitations/open**: explicitly educational scale; ablations limited to CIFAR-10; no multi-seed rigor claimed.

### No Gaussian Required: Contrastive Inverse Dynamics for JEPA World Models (arXiv:2608.17542, 2026-08)
- **Claim**: the anti-collapse pressure can come from transition data itself — a training-only Action-NCE inverse-dynamics head matches SIGReg on standard tasks and beats it by 20–24 points on multi-object OGBench Visual Scene, where the prescribed Gaussian geometry becomes a bottleneck.
- **Method**: keeps LeWM's forward objective; adds an inverse head that must identify the action among in-batch alternatives (provably fails under collapse); head discarded at test time, so inference is identical to LeWM.
- **Compute**: not stated; LeWM-scale (four pixel-control tasks), code public.
- **Limitations/open**: characterizes but doesn't eliminate its action-space/observability assumptions; one environment where geometry prescription hurts — is that general?

### Anisotropic Representations Improve Planning in JEPA World Models (AnisoWM) (arXiv:2609.37441, 2026-09)
- **Claim**: isotropic Gaussian regularization can induce a latent geometry that ranks outcomes *differently from the task cost*; a learnable diagonal-covariance target (fixed trace, anisotropy constraints) improves planning success over LeWorldModel in all four environments tested.
- **Method**: only the regularization target changes; prediction objective, predictor, Euclidean planner untouched. Analysis of prediction-driven variance allocation and planning-regret conditions.
- **Compute**: not stated; four visual control environments (LeWM scale).
- **Limitations/open**: diagonal covariance only; direct tension with LeJEPA's isotropy theorem — the right resolution (task-averaged vs. task-specific geometry) is open.

### Temporal Straightening for Latent Planning (arXiv:2603.12231, 2026-03)
- **Claim** (ICML 2026): a curvature regularizer that straightens latent trajectories makes Euclidean distance a better proxy for geodesic distance, stabilizing gradient-based planning and significantly raising goal-reaching success.
- **Method**: joint encoder+predictor training of a JEPA world model with a local curvature penalty, inspired by perceptual straightening in human vision.
- **Compute**: not stated; goal-reaching suite (small scale); code public.
- **Limitations/open**: straightening is local; interaction with anisotropy/metric-learning alternatives (T2G, SCALE) unexplored.

### H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning (arXiv:2610.06805, 2026-10)
- **Claim**: a hierarchy of action-conditioned JEPAs, each predicting farther ahead in its own latent space, turns 18% → 73% success on Visual AntMaze with *less* planner compute than a flat JEPA.
- **Method**: top level optimizes goal progress, each level's predictions become subgoals for the level below; higher levels discard fast unpredictable detail; extends to DROID real-robot video with inverse-dynamics supervision.
- **Compute**: not stated; four simulated navigation/manipulation environments.
- **Limitations/open**: contradicted in principle by the sample-complexity theory below (arXiv:2605.27734: "explicit stacking such as H-JEPA is largely redundant") — an unresolved, cheap-to-test contradiction.

### JEPA-TTT: Persistent Test-Time Training of Latent World Models for Planning under Dynamics Shifts (arXiv:2610.00722, 2026-09)
- **Claim**: continually adapting only the predictor at test time (dense replay over a growing buffer) cuts autoregressive latent error 83% and improves planning 153% over a frozen JEPA world model across eight dynamics shifts.
- **Method**: self-supervised predictor updates across episodes; encoder and reward head frozen; no goal image or online reward needed. NeurIPS 2026 WM-PAI workshop.
- **Compute**: not stated; four continuous-control environments (small scale).
- **Limitations/open**: 500 episodes of adaptation; stability over longer deployment and encoder adaptation are open (OpTTA, arXiv:2610.35636, adds a planner-optimism term and reports prediction-only TTA underperforms task-aware TTA).

**Also in this ecosystem** (verified IDs): Fast LeWorldModel — action-prefix parallel prediction replaces autoregressive rollout, faster planning and slower error growth (arXiv:2606.26217); SCALE state-calibrated latent distances (arXiv:2608.16287); Time-to-Goal learned temporal metric, 32.7% → 63.0% over flat LeWM (arXiv:2611.05847); MotionJEPA difference-image regularizer against temporal feature collapse (arXiv:2609.23881); CF-JEPA controllable/uncontrollable factorization against distractors (arXiv:2610.00727); inverse dynamics provably preserves unstable controllable modes (arXiv:2610.07540); Hamiltonian/symplectic predictors LeHami (arXiv:2610.15267) and H-JEPA-port-Hamiltonian (arXiv:2609.33497); Bilinear World Models with action-recoverability anti-collapse by construction (arXiv:2609.36305); Causal-JEPA object-level latent masking, ICML 2026 (arXiv:2602.11389); Slot-JEPA object-structured prediction interfaces (arXiv:2610.28074); JEPA-Bisim bisimulation objective vs. slow features (arXiv:2602.18639); Branch-JEPA finite-support predictive distributions for stochastic worlds (arXiv:2607.05238); DeepJEPA adaptive per-transition compute (arXiv:2610.00368); Anchor-WM — pretrained DINO features as training-only teacher instead of frozen state, fast compact-latent planning (arXiv:2610.23984); Mask-Aware Execution, 1.7× JEPA training speedup from systems restructuring alone (arXiv:2609.22674).

---

## 3. JEPA science: what the objective keeps, drops, and why

The scoop-radar core: small-compute empirical/theoretical analyses of the JEPA objective itself. Most of these ran on consumer-GPU budgets.

### Drive vs. Decay: On the Training Dynamics of Joint-Embedding Predictive Architectures (arXiv:2610.02344, 2026-10)
- **Claim** (NeurIPS 2026 main track): early-training collapse is governed by a per-mode stability ratio μ = drive/decay; predictor scaling, masking ratio, and EMA are all mechanisms to shift μ; a phase boundary predicts collapse.
- **Method**: linearization of the coupled JEPA gradient flow around the trivial fixed point; spectral decoupling factorizes μ into data-side and predictor-side terms; confirmed over **800+ Tabular-JEPA configurations**; yields ResidualPred (identity-biased predictor attention) improving rank and accuracy in I-JEPA pretraining on CIFAR-10/100, STL-10, ImageNet.
- **Compute**: not stated, but the tabular phase-map and CIFAR/STL experiments are small-scale; code public.
- **Limitations/open**: early-training/linearized analysis; late-training dynamics and interaction with distribution-matching regularizers (SIGReg) not unified.

### JEPA Learns What the Mask Leaves Unrecoverable (arXiv:2609.32481, 2026-09)
- **Claim**: masking geometry works through a measurement-theoretic mechanism — what matters is the coarse-scale content that falls in the mask's null space (unrecoverable by low-level priors), provided enough context stays within reach; this predicts block vs. strip vs. random mask outcomes quantitatively.
- **Method**: wavelet-basis analysis of masks as linear measurements; a pre-training score of unrecoverable content; **151 pretraining runs** on ImageNet-100 and UCF101 testing distinctive predictions (strip masks match blocks in area/contiguity yet land at 40.3% vs. 64.3% linear top-1; frozen targets close the random-vs-block gap from 19 points to 1.5).
- **Compute**: "same kind of GPU" across comparisons; per-run scale ImageNet-100 (moderate; the protocol itself is replicable at smaller scale).
- **Limitations/open**: the account is for mask geometry given latent targets; principled mask *design* from the score is only sketched.

### Frozen in a Frame: The Velocity Blind Spot in JEPA World Models (arXiv:2610.04585, 2026-10)
- **Claim**: single-frame JEPA world models structurally cannot encode velocity (renderers draw from configuration alone) — confirmed on official LeWM checkpoints across four benchmarks (velocity probes at chance, position probes R²≈0.95); a pose-code + finite-difference motion-code split (TI-JEPA) fixes it.
- **Method**: RateIdent three-stage diagnostic protocol; TI-JEPA predicts pose and motion codes jointly; checkable formal argument; six environments, ViT-Tiny + AdaLN scale, seed-robust gains (55% lower final distance on Pendulum stop-at-goal).
- **Compute**: not stated, but entirely at ViT-Tiny/LeWM scale with released code/checkpoints — a model of what a 4GB-budget paper can be.
- **Limitations/open**: finite-difference motion codes are the simplest fix; recurrent/memory alternatives only partially explored (they beat RSSM-style baselines on 2 of 3 environments).

### Predictive Closure: A Set-Level Characterization of JEPA's Feature Selection (arXiv:2610.27364, 2026-10)
- **Claim**: JEPA's feature selection depends on *sets* of features (predictive relationships), not individual predictability — an unpredictable feature (traffic light) is retained if it helps predict other features; steering can be indirect.
- **Method**: reformulation of the JEPA objective; controlled experiments showing representation quality of one feature changes when another's predictive relationships change; auxiliary objectives or predictor side-information strengthen downstream features.
- **Compute**: not stated (controlled/synthetic, small).
- **Limitations/open**: characterization is for idealized training; quantitative predictions for real video left open.

### Shared Is Not Enough: Predictor Width and Factor Readability Under Masked Latent Prediction (arXiv:2610.32562, 2026-10)
- **Claim**: with I-JEPA's standard predictor proportions (half encoder width/depth), a shared factor's probe readability is ~40% of SimCLR's; widening the predictor to encoder width *reverses the ordering at every seed*.
- **Method**: full-factor-known simulator; 0.7M-parameter encoders trained with I-JEPA/SimCLR/BYOL on identical view pairs; probes per generative factor; simulator and models released.
- **Compute**: **0.7M-param encoders** (tiny — directly reproducible on 4GB).
- **Limitations/open**: single synthetic domain; whether the predictor-width effect transfers to natural images is open.

### The Predictability Bias of Joint-Embedding Predictive Learning in Medical Imaging (arXiv:2610.13237, 2026-10)
- **Claim**: point-prediction JEPAs systematically attenuate context-unpredictable content: in CT, prediction pulls pathology representations 34.7% toward matched controls while anatomy is barely affected — "contextual predictability is not a sufficient proxy for clinical relevance."
- **Method**: TAP-JEPA ViT-B/3D trained on 113,611 CT volumes, competitive with SOTA encoders; audits replay the exact masking/teacher/predictor pipeline to isolate the predictive pathway's effect on pathology vs. anatomy.
- **Compute**: large (ViT-B/3D, 113k volumes) — but the *audit methodology* is scale-free.
- **Limitations/open**: calls for objectives that retain diagnostic features regardless of predictability — unsolved.

### Predictive Objectives Discard Exogenous Control-Relevant Features: A Controlled Mechanistic Study (arXiv:2606.30068, 2026-06)
- **Claim**: all reward-free predictive objectives tested (JEPA, action-conditioned JEPA, controllability-JEPA, inverse dynamics, reconstruction) leave an exogenous-but-control-relevant feature near chance; 2% reward-labeled transitions recover it.
- **Method**: 2×2 design varying controllability × relevance with a predictability knob; six objectives; two environments; latent dims 16–1024.
- **Compute**: not stated (toy environments, tiny).
- **Limitations/open**: remedy requires some reward signal; fully self-supervised retention of exogenous relevance is open.

### Contrast encodes inductive bias: separating slow noise from dynamics in predictive representation learning (arXiv:2606.07770, 2026-06)
- **Claim**: contrastive-predictive objectives that sample negatives *across* trajectories preferentially encode trajectory-constant noise; sampling negatives *within* a trajectory removes the shortcut and restores dynamics learning.
- **Method**: SimCLR-style JEPA on a synthetic moving-dot dataset and DySIB on rigid-pendulum movies; failure shown to persist with more/longer trajectories until the negative-sampling fix.
- **Compute**: not stated (toy datasets, tiny).
- **Limitations/open**: analysis specific to contrastive variants; non-contrastive JEPA slow-noise behavior differs (cf. MotionJEPA's slow-feature bias).

### Learn from your own latents and not from tokens: A sample-complexity theory (arXiv:2605.27734, 2026-05)
- **Claim**: on hierarchical PCFG data of depth L, token-level SSL needs samples exponential in L while latent prediction needs a constant number (up to logs) — and data2vec implicitly performs hierarchical latent prediction, making explicit stacking (H-JEPA) "largely redundant."
- **Method**: tractable PCFG generative model; proofs plus hierarchical clustering, end-to-end predictor-clusterer networks, and the first sample-complexity analysis of data2vec.
- **Compute**: not stated (theory + synthetic).
- **Limitations/open**: PCFG idealization; directly contradicted empirically by H-JEPA's AntMaze gains — scale-free test case available.

### Proving and Improving the Platonic Representation Hypothesis with JEPAs (arXiv:2610.39302, 2026-10)
- **Claim**: a Platonic Representation *Theorem*: JEPAs trained separately on any modalities learn the same representation up to one rotation given "good views"; next-token prediction is a JEPA with *bad* views, explaining why LLMs align with vision only at scale; a 109M text JEPA aligns with DINOv2/CLIP better than every LM tested up to 72B.
- **Method**: theory + validation from 145k captions to 940M web images; alignment scaling law; good views need 42× fewer samples than next-token prediction; one rotation turns separate encoders into a captioner (CIDEr .838 COCO).
- **Compute**: large at the top end; theory and small-corpus alignment experiments are not.
- **Limitations/open**: "good views" availability is the binding constraint per modality pair.

### Readable Is Not Steerable: Pre-Registered Tests of Physical Structure in Learned Fluid Representations (arXiv:2611.05577, 2026-11)
- **Claim**: on 2D decaying Navier–Stokes, a JEPA trained to predict the flow *fails* pre-registered criteria for organizing latents around fluid quantities better than an untrained network; what a latent contains and what can be controlled through it come apart.
- **Method**: three pre-registered studies, each tested once on sealed held-out data; JEPA vs. autoencoders vs. VICReg vs. controls; steerable "dials" built by output-effect routing rather than data variance.
- **Compute**: **~70 logged hours on one consumer GPU** — an explicit existence proof that this slice's methodology fits our budget; pre-registrations, code, checkpoints public.
- **Limitations/open**: single system (2D NS); several hypotheses only partially supported; directly challenges LeWM's "latents encode physical structure" probing narrative.

**Also noted**: Koopman invariants explain JEPA's emergent time-series clustering, with near-identity predictor as the key inductive bias (arXiv:2511.09783); A Generalization Theory for JEPA-Based World Models — JEPA pretraining as conditional spectral graph learning, pretraining-error → planning-regret bound, multi-depth extension (arXiv:2606.27014); I Act Therefore I Am — identifiability conditions for recovering causal states via action-conditioned JEPA (arXiv:2609.31161); SiamJEPA on Siamese student encoders as regularizer (arXiv:2607.04044); gated predictive autoencoders match JEPA on a noisy toy LDS, questioning "reconstruction is the culprit" (arXiv:2603.14131); intrinsic-energy JEPAs induce quasimetric spaces, connecting to quasimetric RL (arXiv:2602.12245); CI-JEPA counterfactual intervention analysis on Flowers102 (arXiv:2610.05043).

---

## 4. Evaluation and diagnostics: the metrics crisis

A cluster of papers showing the field's standard metrics are broken — highly relevant since "metrics/diagnostics work" is our classic small-compute route.

### One-Step Prediction Fidelity Is a Poor Proxy for Planning Performance in JEPA World Models (arXiv:2610.19375, 2026-10)
- **Claim**: after the first epoch, one-step latent prediction error and goal-conditioned planning success decorrelate (r = −0.010 over fifteen checkpoints); fidelity–planning "exchange rates" are unstable across environments.
- **Method**: frozen-decoder protocol reporting one-step error in physical units, decomposed into encoder-borne vs. predictor-added parts; per-epoch ladders on three continuous-control environments, 3 training seeds, paired planning seeds; replicated with a decoder-free latent-drift measure. NeurIPS 2026 WM-PAI workshop.
- **Compute**: not stated; a recent end-to-end JEPA world model (LeWM scale).
- **Limitations/open**: what *should* be used for checkpointing/ablation selection remains open — an explicit invitation.

### ARC-Bench: Closed-Loop Replanning Masks Broken Action Ranking in Frozen JEPA World Models (arXiv:2609.05461, 2026-08)
- **Claim**: frozen JEPA-WM latent distances fail to rank candidate actions correctly ("top-scored candidate almost always suboptimal" on official checkpoints) — and closed-loop replanning systematically hides this.
- **Method**: no-leak fixed-candidate audit protocol on official JEPA-WM checkpoints (navigation + manipulation); persists when DINOv2 is swapped for V-JEPA 1/2 at ViT-L/G; replanning-frequency reduction collapses success.
- **Compute**: not stated (audits of released checkpoints — cheap).
- **Limitations/open**: supplies measurement, not a fix; motivates auditing any adaptation/amortization method directly for rankability.

### The Planning Limits of Latent World Models (arXiv:2609.39235, 2026-09)
- **Claim**: action-conditioned predictors on five frozen backbones (V-JEPA 2/2.1, VideoMAEv2, VideoPrism, DINOv2) rank actions reliably only 5–10 control steps ahead while task goals lie 16–53 steps away; an 81× larger predictor does not extend the range; the limit persists even with a perfect simulator as predictor.
- **Method**: Meta-World + BridgeData V2 evaluations; decomposes fixes: longer imagined trajectories (23%→47%) vs. nearby expert subgoals (76%); within-range world models improve a VLA policy 65%→77%.
- **Compute**: not stated (frozen backbones + predictor training; moderate).
- **Limitations/open**: fundamental horizon problem — hierarchy, subgoals, or trained value functions needed; connects to H-JEPA and Time-to-Goal as competing answers.

### Keeping JEPA World Models Plannable When Little of the Frame Moves (arXiv:2610.03137, 2026-10)
- **Claim**: a LeWM that solves PushT succeeds on <1% of trials on SLIM (multi-object pushing with language goals) because the encoder's latent is nearly action-insensitive; one inverse-dynamics auxiliary loss restores planning (0.003→0.35), and a cheap action-sensitivity probe is an empirical necessary condition for plannability.
- **Method**: new SLIM benchmark with paired visual/language goals; probe-based failure localization; language-goal head planned from sentences on the repaired latent.
- **Compute**: not stated (LeWM scale).
- **Limitations/open**: action-sensitivity threshold is empirical; single-sentence goals rarely complete long pushes (staged sentences needed).

**Also noted**: Jacobian-centroid behavioral monitoring predicts planning failure before acting (arXiv:2609.33940); counterfactual fork-tracing shows predictors under-use the action path even when targets move (arXiv:2610.02860); ACPC bisimulation-style robustness diagnostic with provable bounds (arXiv:2608.12939); JEPA novelty scores for driving-clip triage collapse to chance on a fair single-dataset benchmark — cross-dataset protocols silently reward domain separation (arXiv:2608.01336); latent-prediction encoders uniquely encode the arrow of time and degrade most gracefully among four frontier video SSL models (arXiv:2605.15618, NeurIPS 2026 D&B); prediction error is *not* a reliable physical-surprise signal — impossible events can produce lower error than possible ones, and fixed thresholds misflag possible events (arXiv:2611.01815, NeurIPS 2026 WM-PAI); "faithful" world models defined as an equivariance condition, with a latent-rollout-consistency metric under which *no* studied SOTA latent world model faithfully models environment dynamics (arXiv:2610.37588).

---

## 5. Scale flagships (context, not competition)

### V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning (arXiv:2603.14482, 2026-03)
- **Claim** (FAIR): applying the predictive loss to *every* token (visible + masked) unlocks dense features, improving dense tasks and world modeling.
- **Method**: dense predictive loss over context and target tokens on the V-JEPA 2 recipe; ViT-g/G (1B/2B) releases plus two distilled smaller variants; checkpoints public (facebookresearch/vjepa2).
- **Compute**: not stated; far beyond our budget — relevant as frozen-encoder donor (distilled variants) and as the reference most 2026 robotics papers build on.
- **Limitations/open**: secondary coverage notes long-horizon planning/causal reasoning remain weak (consistent with arXiv:2609.39235).

### LeVJEPA: Efficient & Scalable Video Pretraining without the Heuristics (arXiv:2608.27395, 2026-08)
- **Claim**: first video encoder under LeJEPA's collapse-free objective: no EMA, no stop-gradient, no capacity-limited predictor; matches or beats V-JEPA 2 across ViT-S/B/L at **5.6–20.8× less pretraining compute**; block-causal attention at no accuracy cost.
- **Method**: single encoder + projector, invariance loss over global/local clip views + SIGReg; uniform random token dropping makes cost scale with observed tokens and *improves* accuracy.
- **Compute**: not stated absolutely; the 5.6–20.8× reduction claim is the headline. ViT-S at low resolution with token dropping may approach feasible scale for us in distilled/short-schedule form.
- **Limitations/open**: evaluated at matched epochs/FLOPs vs. V-JEPA 2; motion-centric performance "competitive" rather than dominant.

### VL-JEPA: Joint Embedding Predictive Architecture for Vision-language (arXiv:2512.10942, 2025-12)
- **Claim**: predicting continuous embeddings of target texts (instead of autoregressive tokens) beats token-space VLM training with 50% fewer trainable parameters, supports selective decoding (2.85× fewer decode ops), and natively does open-vocabulary classification/retrieval at 1.6B params.
- **Method**: JEPA objective over text embeddings on a frozen-ish vision encoder; lightweight text decoder invoked only when needed.
- **Compute**: 1.6B params (beyond budget; conceptually important: JEPA escaping pure vision).
- **Limitations/open**: embedding-space prediction vs. full generation trade-offs on long-form outputs untested.

### RoboJEPA: Scaling Robotic Latent World Models (arXiv:2610.10515, 2026-10)
- **Claim**: first scaling laws for multi-embodiment robotic world models: imagination error follows a second-order power law in compute and is strongly correlated with downstream planning; 8B-parameter predictor (largest JEPA predictor to date); zero-shot goal-image planning on real hardware.
- **Method**: JEPA world model on a 12-embodiment dataset; all checkpoints and training/deployment code released.
- **Compute**: 8B params (the opposite end of the spectrum from us; their "imagination error predicts planning" claim is in direct tension with arXiv:2610.19375 and arXiv:2609.05461 at small scale — a testable discrepancy).
- **Limitations/open**: scaling-law fit range; proxy validity debate above.

**Also noted**: La-JEPA compact robot policies in V-JEPA 2.1 feature space, beating far larger policies without embodied pretraining (arXiv:2611.08156); LeWAM end-to-end world+action JEPA with flow-matching actions (arXiv:2610.12818); JEPA-Reasoner decouples latent reasoning from token generation in LMs (arXiv:2512.19171); EV-JEPA elastic/partitionable V-JEPA for edge devices (arXiv:2610.14324).

---

## 6. Domain checks and negative results

The "does JEPA help here?" wave — notable because several answers are *no*, which pre-2026 enthusiasm did not predict.

### A JEPA Recipe for Tabular Foundation Models (arXiv:2609.25541, 2026-09)
- **Claim**: even with a recipe that keeps the latent term alive to convergence, the JEPA arm *trails* a value-only arm across 147 real datasets (32:70 wins:losses classification, 8:24 regression) while needing 1.42× the steps and 1.66× the wall-clock.
- **Method**: value head reads the encoder field; EMA-difference targets; plateau-rule stopping to avoid fixed-horizon confounds.
- **Compute**: wall-clock ratios stated; absolute compute not stated.
- **Limitations/open**: one run per arm; an honest negative result — when does latent prediction help tabular in-context learners at all?

### Does Joint-Embedding Predictive Architecture Pretraining Help Time Series Forecasting? (arXiv:2609.31680, 2026-09)
- **Claim**: across nine backbones and eleven benchmarks, one JEPA instantiation produces consistent gains for some architectures and consistent *degradation* for others, even on the same dataset — benefit is a property of the backbone, not the dataset.
- **Method**: largest cross-architecture JEPA-for-time-series evaluation to date; temporal and spatio-temporal tasks.
- **Compute**: not stated (moderate; many small models).
- **Limitations/open**: single JEPA instantiation; the architectural factor driving the split is unidentified — an open mechanism question.

### What masking geometry works best for EEG foundation models? (arXiv:2609.33487, 2026-09)
- **Claim**: masking, ablated in isolation across MAE and JEPA (58 pretrained models, 12 datasets), has one shared optimal configuration and shared failure modes, but performance is otherwise robust; identifies a JEPA-specific "bias-inflation collapse" invisible to standard detectors; a well-chosen mask reaches REVE-level performance at a fraction of the pretraining compute.
- **Method**: single pipeline varying only masking; linear probes on OpenEEGBench.
- **Compute**: "a fraction of REVE's pre-training compute" (not absolute).
- **Limitations/open**: EEG-specific; the new collapse mode needs a detector and a mechanism.

### Predicting the Next State Is Not Enough: JEPA Representations for Lean Theorem Proving (arXiv:2609.32908, 2026-09)
- **Claim**: JEPA beats InfoNCE on one-step successor ranking (50.2% vs 31.6% Top-1) yet *solves fewer theorems* than the proposer's own ordering — accurate one-step transition ranking is insufficient as a long-horizon search value.
- **Method**: JEPA-style latent successor prediction over kernel-validated Lean states from a fixed ByT5 proposer; 3 seeds. EMNLP 2026 MathNLP workshop.
- **Compute**: not stated (small).
- **Limitations/open**: same one-step-vs-long-horizon gap as §4, in a symbolic domain.

**Domain application papers verified but not expanded** (sample of ~25 from the ~100+ seen): PDE-JEPA for parametric PDEs (arXiv:2609.34715); RD-JEPA reaction–diffusion transfer (arXiv:2609.29403); Atom-JEPA 3D atomistic systems (arXiv:2610.08400); M-JEPA molecular graphs on Tox21 (arXiv:2610.25163); S2S-JEPA subseasonal forecasting (arXiv:2610.03106); PrecipJEPA nowcasting (arXiv:2609.38926); GLaS-JEPA speech SSL (arXiv:2609.37798); W-JEPA wearables (arXiv:2610.19411); EEG-JEPA (arXiv:2608.00114); Laya LeJEPA-for-EEG (arXiv:2603.16281); RadJEPA chest X-rays (arXiv:2601.15891); US-JEPA ultrasound (arXiv:2602.19322); Cell-JEPA single-cell (arXiv:2602.02093); ProteinJEPA (arXiv:2605.07554); JEPA-DNA (arXiv:2602.17162); T-JEPA remote sensing (arXiv:2610.05731); STOCK-JEPA equities (arXiv:2610.07006); WirelessJEPA (arXiv:2601.20190); JetParticle-JEPA (arXiv:2606.14813); ScaleAware-JEPA MHD turbulence (arXiv:2606.29723 / 2609.36833); Touch-JEPA tactile (arXiv:2610.28519); Tactile-JEPA (arXiv:2609.24385); MIDI-RAE-JEPA symbolic music (arXiv:2607.14537); DSeq-JEPA discriminative sequential masking (arXiv:2511.17354); CrossJEPA 2D→3D (arXiv:2511.18424).

---

## Open problems in this slice

- **Which latent geometry serves planning?** LeJEPA proves isotropic-Gaussian optimality for task-averaged risk (2511.08544), but AnisoWM (2609.37441), SCALE (2608.16287), LocaLeJEPA (2610.28458), Beyond Gaussian Worlds (2609.21656), and No Gaussian Required (2608.17542) all show task/geometry-specific targets win in specific regimes. No unified account.
- **Model selection is broken**: one-step prediction fidelity decorrelates from planning after epoch 1 (2610.19375); closed-loop replanning masks broken action ranking (2609.05461); imagination error *does* predict planning at 8B scale (2610.10515). What cheap trainable-time metric actually predicts planning success — and does the answer depend on scale?
- **The predictability bias has no objective-level fix**: JEPA attenuates unpredictable-but-relevant content (pathology, 2610.13237; exogenous control-relevant features, 2606.30068), yet predictive closure (2610.27364) shows relational structure can rescue such features. When, exactly, and can an objective exploit it without labels?
- **Dynamic information in latents**: single-frame targets provably miss velocity (2610.04585); temporal feature collapse persists (2609.23881); momentum/symplectic structure helps (2610.15267, 2609.33497). What minimal state augmentation is necessary and sufficient per environment class?
- **Long-horizon planning**: reliable action ranking extends only 5–10 steps beyond the trained rollout even with perfect prediction (2609.39235); hierarchy helps empirically (2610.06805) but theory calls explicit stacking redundant (2605.27734); learned temporal metrics are a third answer (2611.05847). Unresolved three-way contradiction.
- **Stochastic worlds**: deterministic point prediction averages over futures; probabilistic JEPAs exist in several incompatible flavors (variational 2601.14354 / 2603.20111, finite-support 2607.05238, mixture-density 2610.13956) with no common benchmark for branching futures.
- **When does JEPA pretraining help at all?** Negative/mixed results in tabular (2609.25541), time series backbone-dependence (2609.31680), theorem proving (2609.32908). No predictive theory of domain fit.
- **Masking theory is young**: the unrecoverability account (2609.32481) and the EEG masking ablation (2609.33487) are first steps; principled mask design from data statistics remains open.
- **Identifiability beyond linear**: individual-latent recovery needs Structural Diversity (2610.09457); causal-state recovery needs action diversity (2609.31161); both sets of conditions are untested on realistic pixels.
- **Physical structure claims are shakier than advertised**: pre-registered tests find JEPA latents no better organized around fluid quantities than untrained nets (2611.05577); prediction error fails as a surprise/implausibility detector (2611.01815); no studied latent world model passes a faithfulness (equivariance) test (2610.37588). Auditing the remaining "physics probing" claims is open territory, but the auditing wave has visibly started.

## Relevance to a 4GB-VRAM project

**Feasible substrate is now standard, public, and strong.**
- LeWM (2603.19312): ~15M params, single GPU, hours, official checkpoints — our constraint set is literally the published operating point. EB-JEPA (2602.03604): CIFAR-10/Moving-MNIST/TwoRooms examples in hours each on one GPU. FAIR's jepa-wms (2512.24497) released code+checkpoints. We can stand on these rather than build from zero.
- Existence proofs that our budget publishes: 0.7M-param encoders (2610.32562), ~70 consumer-GPU-hours for a 3-study pre-registered program (2611.05577), 800-config tabular phase maps (2610.02344), checkpoint audits that trained nothing at all (2609.05461).

**But the scoop risk is severe and specific.** Already taken in 2026, at small scale: velocity blind spot + fix (2610.04585), action-insensitivity probe + inverse-dynamics fix (2610.03137), prediction-fidelity vs. planning decoupling (2610.19375), action-ranking audits (2609.05461), masking-geometry ablations (2609.32481, 2609.33487), predictor-width ablation (2610.32562), early-training collapse theory + phase diagram (2610.02344), anti-collapse alternatives (2608.17542), anisotropy (2609.37441), trajectory straightening (2603.12231), temporal metrics (2611.05847), test-time training (2610.00722, 2610.35636), slow-noise shortcuts (2606.07770), hierarchical world models (2610.06805). Any proposal resembling these needs a differentiating angle, not just smaller compute.

**Still-open gaps that fit 300 GPU-hours** (each tied to papers that left it open):
1. **Adjudicate the metric crisis at one scale**: a controlled multi-seed study of *which* cheap metrics (imagination error, action-sensitivity probe 2610.03137, rankability audit 2609.05461, latent drift 2610.19375, Jacobian centroids 2609.33940) predict planning success on LeWM-class models — nobody has run them against each other.
2. **Test the H-JEPA redundancy claim** (2605.27734 vs. 2610.06805): PCFG-style hierarchical worlds are CPU-cheap; a clean falsification either way is publishable.
3. **Predictability bias at toy scale**: build a simulator with plantable "rare unpredictable relevant" features (extending 2610.32562's simulator) and test predictive-closure-based rescues (2610.27364) — the medical paper (2610.13237) explicitly asks for objectives that retain such features.
4. **Geometry bake-off**: SIGReg vs. anisotropic vs. subspace vs. contrastive-ID anti-collapse (2511.08544 / 2609.37441 / 2605.09241 / 2608.17542) under one matched LeWM protocol with ≥3 seeds — the cited papers each compare only against LeWM.
5. **Stochastic branching benchmark**: no common toy benchmark exists for probabilistic JEPAs (2601.14354, 2607.05238, 2610.13956); a MiniGrid/2D-physics benchmark with controlled branching factor is cheap and missing.
6. **Pre-registered audits travel well**: the 2611.05577 methodology (pre-register, seal data, one-shot test) applied to widely repeated JEPA claims is low-compute and high-credibility — but move fast: the surprise claim is already under audit for large video models (2611.01815), though LeWM-scale end-to-end models' surprise and faithfulness (2610.37588's LRC metric) remain unaudited.

**Caution**: with ~10 JEPA papers/week appearing, any of the above may be taken between now and experiment completion; re-run this sweep (same queries, date-shifted) before committing to a question.
