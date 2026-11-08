# Survey 03 — JEPA / Latent World Models for Control and Planning

**Slice:** how JEPA representations are used for planning and control: DINO-WM, PLDM, navigation
world models, IWM, JEPA-for-RL, plus TD-MPC2 / Dreamer as non-JEPA positioning baselines.
**Compiled:** 2026-11-08. Every arXiv ID below was returned by the arXiv Atom API or a fetched
arXiv abstract page during this survey session; dates are the API's v1 submission month.
**Headline finding:** between 2025-11 (LeJEPA) and 2026-11 the field standardized around a tiny
(~15M param, single-GPU) end-to-end JEPA world model, **LeWorldModel (LeWM)**, and a shared benchmark
suite (Push-T, TwoRoom/FourRoom, Reacher, OGBench-Cube, PointMaze/AntMaze). Dozens of 2026 papers are
small deltas on LeWM — which is exactly the compute class this project lives in.

---

## Foundations: the JEPA-planning lineage (2024–2026)

### Learning and Leveraging World Models in Visual Representation Learning (arXiv:2403.00504, 2024-03)
- **Claim:** JEPA prediction generalized from masked patches to photometric transformations ("Image World Models", IWM) yields a latent world model whose predictor is reusable for downstream tasks.
- **Method:** I-JEPA-style encoder/predictor, but the predictor is conditioned on the transformation applied to the input; recipe hinges on conditioning, prediction difficulty, and predictor capacity. Fine-tuning the learned predictor matches or beats prior SSL on downstream tasks; controls the invariance/equivariance level of representations.
- **Compute:** not stated in abstract (ViT-scale ImageNet SSL; out of our training budget, but the conditioning idea is scale-free).
- **Limitations/open:** world model here acts on *augmentations*, not environment dynamics with actions; no control or planning demonstrated — a conceptual precursor, not a planner.

### DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning (arXiv:2411.04983, 2024-11)
- **Claim:** predicting future *frozen DINOv2 patch features* (no pixel reconstruction, no reward, no demos) gives a task-agnostic world model that plans zero-shot to arbitrary goal images via MPC.
- **Method:** frozen DINOv2 encoder; ViT predictor trained on offline trajectories to predict future patch features conditioned on actions; planning = CEM/MPC optimization of action sequences so predicted features match encoded goal features.
- **Compute:** not stated in abstract; uses a frozen pretrained encoder + a trained predictor (the 2026 literature treats it as the "frozen-encoder, mid-compute" baseline; MemWM-type papers report matching it with 4× fewer trainable parameters).
- **Limitations/open:** offline data must cover the relevant dynamics; evaluated on six sim environments (mazes, pushing, particles); goal must be given as an image.

### Navigation World Models (arXiv:2412.03572, 2024-12)
- **Claim:** a 1B-parameter Conditional Diffusion Transformer trained on egocentric human/robot video predicts future observations given navigation actions and can *plan by simulating and scoring candidate trajectories*.
- **Method:** generative (pixel-space) video world model, not a JEPA — included here because it is the canonical "navigation world model" the JEPA line positions against; plans from scratch or ranks an external policy's samples; imagines unfamiliar scenes from one image.
- **Compute:** CDiT scaled to 1B parameters, trained on a diverse egocentric video corpus (far beyond this project's budget).
- **Limitations/open:** pixel-space simulation makes planning expensive (LeWM reports up to 48× faster planning than foundation-model world models); familiar-vs-unfamiliar environment gap.

### Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics Models (arXiv:2502.14819, 2025-02)
- **Claim (PLDM):** across offline, reward-free navigation datasets, planning with a JEPA-learned latent dynamics model generalizes to unseen layouts better and is more data-efficient than goal-conditioned / zero-shot model-free RL, while matching leading methods on trajectory stitching.
- **Method:** train latent dynamics with JEPA objectives on offline trajectories; plan with MPC/MPPI at test time; systematic comparison vs GC-RL (HILP, GCIQL, etc.) while varying data diversity, trajectory quality, environment variability.
- **Compute:** not stated in abstract; environments are 2D navigation (two-rooms-style), i.e. small-scale by design.
- **Limitations/open (stated):** model-free RL still wins given large amounts of high-quality data; the case for PLDM rests on suboptimal/diverse-data regimes; navigation-only evidence.

### V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning (arXiv:2506.09985, 2025-06)
- **Claim:** pretraining on >1M hours of internet video, then post-training an action-conditioned predictor (V-JEPA 2-AC) on <62 h of unlabeled DROID robot video, yields zero-shot pick-and-place on Franka arms via image-goal MPC — no task rewards, no in-lab data.
- **Method:** action-free V-JEPA 2 encoder (mask-denoising in latent space); V-JEPA 2-AC = latent action-conditioned world model post-trained on robot video; planning with image goals in an MPC loop.
- **Compute:** web-scale pretraining (1M+ hours video; ViT-g-class encoders; 8B-param LLM alignment for VQA results) — reference-only scale for us.
- **Limitations/open:** the 2026 literature (2609.39235, 2512.24497) shows its AC planning range is short-horizon and encoder-dependent; a "V-JEPA 2.1" checkpoint line exists in follow-up comparisons (e.g. arXiv:2609.39235) as a stronger backbone.

### What Drives Success in Physical Planning with Joint-Embedding Predictive World Models? (arXiv:2512.24497, 2025-12)
- **Claim:** a systematic component study of the "JEPA-WM" family (architecture × training objective × planning algorithm) whose best combination beats both DINO-WM and V-JEPA 2-AC on navigation *and* manipulation.
- **Method:** controlled ablations over simulated environments and real-world robotic data; characterizes the family (latent-space planning with learned representations vs input-space planning) and isolates which choices matter. (Terver, Yang, Ponce, Bardes, LeCun — FAIR; code, data and checkpoints at facebookresearch/jepa-wms.)
- **Compute:** not stated in abstract; released checkpoints make it reusable without retraining.
- **Limitations/open:** "optimal approach within the family" is benchmark-relative; predates LeWM, so the end-to-end-from-pixels regime is outside its sweep.

### LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics (arXiv:2511.08544, 2025-11)
- **Claim:** isotropic Gaussian is the *optimal* embedding distribution for minimizing downstream prediction risk; SIGReg (sketched isotropic Gaussian regularization) + JEPA prediction loss = LeJEPA, with one trade-off hyperparameter, no EMA/stop-grad/teacher heuristics.
- **Method:** predictive loss + SIGReg; linear time/memory; stable across 60+ architectures; 79% linear probe on IN-1k with ViT-H/14.
- **Compute:** ViT-H-scale validation, but the objective itself is ~50 lines and scale-free; official code (rbalestr-lab/lejepa).
- **Limitations/open:** SSL-classification validation only in this paper — the world-model/control instantiation is LeWM (below); whether prescribed Gaussian geometry is right *for planning costs* became 2026's central controversy (see 2609.37441, 2608.17542).

### LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels (arXiv:2603.19312, 2026-03)
- **Claim:** first JEPA world model that trains stably end-to-end *from raw pixels* with only two loss terms (next-embedding prediction + SIGReg); ~15M params, single GPU, a few hours; plans up to 48× faster than foundation-model world models while staying competitive on 2D/3D control.
- **Method:** LeJEPA recipe applied to action-conditioned world modeling; planning by minimizing Euclidean distance between predicted and goal embeddings with MPC/CEM; latent probes recover physical quantities; surprise detection of implausible events. (Maes, Le Lidec, Scieur, LeCun, Balestriero.)
- **Compute:** **~15M parameters, single GPU, few hours** — the single most budget-compatible result in this slice; cuts loss hyperparameters from six to one vs the prior end-to-end alternative.
- **Limitations/open (stated per abstract + reviews):** restricted planning horizons; relies on sufficiently diverse offline datasets; requires explicit action labels. Became the de-facto baseline ("LeWM") and benchmark suite (Push-T, TwoRoom, Reacher, OGBench-Cube) for most 2026 papers below.

### When Does LeJEPA Learn a World Model? (arXiv:2605.26379, 2026-05)
- **Claim:** LeJEPA (alignment + Gaussian regularization) *linearly identifies* the world's latent variables from nonlinear observations when latents evolve under stationary additive-noise transitions — and the Gaussian is the **unique** latent distribution for which this holds.
- **Method:** spectral-decomposition proof (nonlinearity strictly penalized by alignment); approximate-identifiability bound with graceful degradation; shows linear orthogonal identifiability enables optimal latent-space planning; experiments from 2D toys to 1024-dim latents and pixel-based robotic control. (Klindt, LeCun, Balestriero; NeurIPS 2026.)
- **Compute:** small-scale (synthetic + pixel control); not stated, but clearly single-GPU-class experiments.
- **Limitations/open:** stationarity + additive-noise assumptions; identifiability is *up to a linear map* — it does not fix the metric that planning costs use (the gap exploited by 2609.37441 / 2608.16287).

### I Act Therefore I Am: When Is JEPA's Action-Conditioning Enough to Learn Causal Mechanisms? (arXiv:2609.31161, 2026-09)
- **Claim:** accurate action-conditioned prediction does not imply recovery of causal state; identifiability (up to component-wise invertible transforms + permutation) requires *sufficient action-induced variation* in transitions.
- **Method:** latent-variable model of action-conditioned dynamics; information-theoretic objective (conditional likelihood + entropy maximization); instantiated as A-JEPA with action-modulated Gaussian additive noise; synthetic verification + visual benchmarks with transfer to unseen mechanisms.
- **Compute:** not stated (synthetic + small visual benchmarks).
- **Limitations/open:** identifiability conditions are sufficient, not necessary; moderate-violation robustness only empirical.

## Planning algorithms on JEPA latents: horizons, hierarchy, amortization

### H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning (arXiv:2610.06805, 2026-10)
- **Claim:** a hierarchy of action-conditioned JEPAs, each predicting farther ahead in its own learned latent space, fixes flat-JEPA long-horizon failure: Visual AntMaze success 18% → 73% with *less* planner compute.
- **Method:** end-to-end training of stacked JEPAs at increasing timescales; top level plans toward the goal, each level's predictions become subgoals for the level below; higher levels discard fast unpredictable detail; with inverse-dynamics supervision extends to DROID real-robot video.
- **Compute:** not stated; environments are the standard small suite (navigation + manipulation), so LeWM-class.
- **Limitations/open:** gains attributed to both temporal decomposition and higher-level goal representations, but subgoal realizability is not enforced (attacked by Metro-WM below); DROID result is offline planning fidelity, not real-robot control.

### Metro-WM: Long-Horizon Latent Planning with Realisable Sub-Goals (arXiv:2609.31868, 2026-09)
- **Claim:** learned hierarchical macro-planners "routinely emit physically unrealisable sub-goals"; retrieving *actual observed states* from a graph over prior experience beats the strongest hierarchical baseline by up to 37.3 points while being up to 10.9× faster with 13–56× less offline compute.
- **Method:** graph whose vertices are observed frames from offline (expert or random) trajectories, stitched across episodes; micro-planner (JEPA MPC) steers between retrieved subgoals; replans from the full graph on drift.
- **Compute:** explicitly *13–56× less offline compute* than hierarchical competitors; small-suite environments.
- **Limitations/open:** needs stored experience that covers the state space; graph quality under "extremely sparse dataset conditions" degrades (they report robustness, but it is the stated stress axis).

### Time-to-Goal: Learned Temporal Metrics for Long-Horizon Planning with JEPA World Models (arXiv:2611.05847, 2026-11)
- **Claim:** LeWM's Euclidean goal cost loses temporal ordering at long offsets (near and far states get similar costs); a lightweight metric trained with margin ranking on latent triples lifts average planning success 32.7% → 63.0%, approaching hierarchical H-JEPA — with encoder and predictor frozen.
- **Method:** Time-to-Goal (T2G) metric learned from offline trajectories (no rewards/labels), replacing the Euclidean planning cost at test time; diagnostics on AntMaze/FourRoom.
- **Compute:** "lightweight" head on a frozen LeWM; not stated, clearly small.
- **Limitations/open:** ordering is learned from the offline data's temporal structure — coverage-dependent; flat-model prediction quality still bounds the horizon.

### LePlanner: An Iterative Amortized Controller For World Models (arXiv:2609.13845, 2026-09)
- **Claim:** an amortized iterative controller refined through a frozen JEPA predictor matches or exceeds CEM/MPPI/iCEM with an order of magnitude fewer predictor calls and 3–49× lower wall-clock per decision (98% PushT, 100% Reacher, 100% TwoRooms, 92% OGBench Cube).
- **Method:** learns to construct/refine latent action sequences; "arrival-and-hold" objective fixes horizon-reset procrastination (receding-horizon replanning forever postponing arrival); action-Gaussian loss keeps actions near offline-data support.
- **Compute:** not stated; frozen world model + small controller (LeWM-class).
- **Limitations/open:** trained against a specific frozen predictor; multimodal contact-rich distributions are the stated hard case for amortized policies.

### Beyond Action Prediction: Learning Search-Free Planning in Latent Space (arXiv:2610.23615, 2026-10)
- **Claim (HIJP):** a goal-conditioned inverse model with hindsight relabeling + action-transition consistency replaces test-time search entirely: 86.8% overall success and 1.9–16.5× speedup over search-based planning on four visual control tasks.
- **Method:** hindsight goals supervise actions at multiple horizons with gradients flowing into goal representations; predicted actions are fed back through the latent predictor and aligned with encoded successors; inference alternates inverse model and predictor.
- **Compute:** not stated (small suite).
- **Limitations/open:** action prediction alone neither shapes goal representations nor guarantees consistency with the dynamics model — their training couples them, but out-of-support goals remain the risk case.
- **Related:** frozen-hierarchy subgoal distillation (arXiv:2610.26179, 2026-10) similarly replaces upper-level search in H-JEPA checkpoints with a learned head (1.28–4.39× speedups, equal-or-better success on 3/4 envs).

## Scaling up: JEPA world-action models and robots

### RoboJEPA: Scaling Robotic Latent World Models (arXiv:2610.10515, 2026-10)
- **Claim:** first scaling laws for multi-embodiment robotic world models: latent-rollout "imagination error" follows a second-order power law in compute and *correlates strongly with downstream planning*, making it a proxy for real-robot evaluation; 8B-parameter JEPA predictor (largest to date) trained on 12 embodiments; zero-shot long-horizon goal-image planning on real hardware.
- **Method:** JEPA predictor over robot latents at scale; released checkpoints + training and deployment code.
- **Compute:** 8B predictor params, 12-embodiment dataset — far beyond our budget (we cite numbers only).
- **Limitations/open:** the proxy claim is at *scaling-curve* granularity; checkpoint-level selection by prediction error is contradicted by 2610.19375 (below) — the tension is unresolved.

### LeWAM: End-to-End World and Action Modeling with JEPAs (arXiv:2610.12818, 2026-10)
- **Claim:** jointly training next-latent prediction + action flow-matching under an isotropic Gaussian latent constraint gives one model that both executes policies and plans: 28.6% → 89.7% success on contact-rich tasks, 10.9% → 46.2% on long-horizon tasks vs prior JEPA visual planning, planning 32.3× faster.
- **Method:** single JEPA with a policy head; sampled actions are evaluated with its own learned latent dynamics; competitive behavior cloning in sim and on physical robots.
- **Compute:** not stated.
- **Limitations/open:** long-horizon success still <50%; relies on offline action-labeled data.
- **Naming hazard:** two more 2026 papers use the same name "LeWAM": arXiv:2610.12407 (bidirectional transformer over forward/backward/inverse dynamics + policy on a decoder-free JEPA latent; shows planning in the policy's *noise space* beats raw-action MPC, which exploits dynamics-model errors) and arXiv:2609.27455 ("Latent evolving World Action Model": I-JEPA embeddings condition action generation, 0.4B trainable params, 92.28% on RoboTwin 2.0 + DemoDPO offline preference refinement). Cite by arXiv ID, not name.

## Failure modes and diagnostics: what's claimed vs what's shown

### One-Step Prediction Fidelity Is a Poor Proxy for Planning Performance in JEPA World Models (arXiv:2610.19375, 2026-10)
- **Claim:** selecting/ablating latent world models on one-step prediction loss is unreliable: after the first epoch, a further 15% fidelity gain (monotone in every seed) correlates with planning success at r = −0.010; the fidelity→planning "exchange rate" is unstable across environments (93% fidelity cut → −0.7 pp on TwoRoom; 40% cut → +4.9 pp on PushT).
- **Method:** frozen-decoder protocol reporting one-step error in physical units, decomposed into encoder-borne vs predictor-added error; per-epoch checkpoint ladders with 3 training seeds × paired planning seeds; replicates with a decoder-free latent-drift measure; a matched continued-training control absorbs an auxiliary objective's apparent gain.
- **Compute:** three continuous-control environments at end-to-end-JEPA (LeWM) scale; not stated, clearly small.
- **Limitations/open:** leaves the field without a validated cheap model-selection metric (and in tension with RoboJEPA's imagination-error proxy at scaling granularity).

### Frozen in a Frame: The Velocity Blind Spot in JEPA World Models (arXiv:2610.04585, 2026-10)
- **Claim:** single-frame JEPA world models *cannot* encode velocity (renderers draw from configuration alone): on official LeWM checkpoints across PushT/Reacher/Cube/TwoRoom, every linear velocity probe is at or below chance while position probes reach R²≈0.95.
- **Method:** RateIdent three-stage diagnostic; TI-JEPA fix = split latent into pose code + finite-difference motion code, predicted jointly; seed-robust gains on stop-at-goal tasks (55% lower final distance on Pendulum, 64% on CartPole); matches or beats a same-footprint RSSM-style recurrent predictor on 2/3 envs.
- **Compute:** official **ViT-Tiny + AdaLN-transformer scale**, trained from scratch incl. dm_control Reacher — explicit proof this line publishes at our compute class.
- **Limitations/open (stated):** "single-frame targets are the wrong object to predict when velocity matters"; momentum-dependent tasks need structural change, not more data.

### The Planning Limits of Latent World Models (arXiv:2609.39235, 2026-09)
- **Claim:** action-conditioned predictors on five frozen backbones (V-JEPA 2, V-JEPA 2.1, VideoMAEv2, VideoPrism, DINOv2) rank actions reliably only 5–10 control steps ahead, while task goals sit 16–53 steps away; an 81× larger predictor does not extend the range; **the limit persists under perfect prediction** (real simulator: 92% → 41% success as targets move from 5 to 20 steps beyond a 5-step rollout).
- **Method:** Meta-World + BridgeData V2 real-robot interactions; remedies ranked: imagining to the goal (47%), nearby expert subgoals (76%), MPC feedback (30%) vs pure imagination (23%); world-model action-ranking also lifts a VLA policy 65% → 77% by choosing among its 8 proposals.
- **Compute:** frozen backbones + trained predictors; predictor-scale ablation to 81×; totals not stated.
- **Limitations/open (stated):** "planning requires either longer imagined trajectories or closer subgoals"; encoder choice affects range (V-JEPA 2.1 most consistent) — a horizon wall that model scale does not move.

### Keeping JEPA World Models Plannable When Little of the Frame Moves (arXiv:2610.03137, 2026-10)
- **Claim:** a LeWM that solves PushT drops to <1% success on SLIM (multi-small-object pushing with language or visual goals) because the encoder's latent is nearly action-insensitive; one inverse-dynamics auxiliary loss restores planning (0.003 → 0.35; language-goal navigation 0.84).
- **Method:** SLIM benchmark; probes localize failure to the encoder; shared ID head on encoder + predicted latents, discarded at test; a cheap action-sensitivity probe (no environment access) acts as an empirical necessary condition for plannability; staged language subgoals recover pushing.
- **Compute:** not stated (LeWM-class).
- **Limitations/open:** a single goal sentence rarely completes a push; vanilla JEPA plans only "once enough of the frame responds to actions" — small-object manipulation is a live failure case.

### Spoofing the Latent State: Imperceptible Goal-Image Attacks Derail Planning in LeWorldModel (arXiv:2611.00427, 2026-10)
- **Claim:** LeWM's planning interface is adversarially fragile: an ℓ∞ ε=4/255 perturbation to one frame re-poses the block at an attacker-chosen location in 73–95% of scenes, dropping Push-T planning 87% → 32%, with the effect replicating across all four standard benchmarks (random noise at 2× magnitude does nothing).
- **Method:** white-box attacks on goal or live frames; geometry analysis first shows task-relevant object state dominates latent distance (1-px block shift moves the embedding 3× further than an equal agent shift; block pose = 99% of scene-pair distance) but lives on a curved high-dim manifold that can't be edited post-hoc.
- **Compute:** attack-only (uses released checkpoints); not stated.
- **Limitations/open:** no defense offered; degradation is proportional to a task's reliance on the spoofed entity.

### Diagnosing JEPA World Models with Action-Conditioned Predictive Consistency (arXiv:2608.12939, 2026-08)
- **Claim:** a bisimulation-motivated diagnostic (ACPC: divergence of clean vs perturbed rollouts under identical actions) provably bounds perturbation-induced changes in multi-step prediction error and planner cost; Invariance Radius + Separation Rate screens transfer across tasks on LeWM and show the same trends on PLDM.
- **Method:** pairwise rollout-divergence measurement, no retraining; validated on four visual control tasks under blur/resize.
- **Compute:** diagnostic-only on existing models; not stated.
- **Limitations/open:** diagnoses but does not repair; thresholds are task-calibrated.
- **Related:** counterfactual-fork auditing (arXiv:2610.02860, 2026-10) traces a single intervention through simulator state → raster → embeddings → predictor and finds the action path *under-used* (isotropic state perturbations produce 53–190× larger predictor responses than matched action counterfactuals), with 41.5% of one-step raster pairs identical after a command change — observation and action-use bottlenecks are separable failure sources.

## Making latents plannable: geometry, anti-collapse, and auxiliary losses

### Representation Geometry Matters for Planning with JEPA World Models (arXiv:2608.16287, 2026-08)
- **Claim:** avoiding collapse (frozen features à la DINO-WM, or regularization à la LeWM) does not make latent *distance* track task progress: task-relevant state can stay decodable while barely influencing the planning cost; SCALE (correlating sampled pairwise latent distances with task-state distances during training) improves planning across manipulation and navigation with multiple solvers.
- **Method:** auxiliary loss on LeWM; privileged state used only at training; no planning-time cost.
- **Compute:** not stated (LeWM-class).
- **Limitations/open:** needs privileged state during training; sibling work SWIM (arXiv:2610.36662, 2026-10) learns *which* state features matter via an inverse-dynamics weighting instead of hand-chosen/uniform weights.

### Anisotropic Representations Improve Planning in JEPA World Models (arXiv:2609.37441, 2026-09)
- **Claim:** isotropic Gaussian regularization (SIGReg) can *induce* a geometry that ranks feasible outcomes differently from the task cost — accurate prediction + no collapse ≠ task-aligned planning cost; replacing the isotropic target with a learnable diagonal covariance (fixed trace, anisotropy-constrained) improves planning success on all four tested visual-control environments over LeWM.
- **Method:** ΛReg swaps only the regularization target; prediction objective, architecture, Euclidean planner unchanged; analysis of prediction-driven variance allocation and planning-regret conditions.
- **Compute:** not stated (LeWM-class).
- **Limitations/open:** directly tensions with the Gaussian-uniqueness identifiability result (arXiv:2605.26379) — identifiability wants isotropic Gaussian, planning cost wants task-anisotropy; nobody has reconciled these.

### Control-Geometry Straightening for Sampling-Based Latent Planning (arXiv:2609.35603, 2026-09)
- **Claim:** accurate transitions don't make the planning objective easy to *optimize*; one auxiliary loss matching action cosine-similarities to latent-difference cosine-similarities yields finite-budget guarantees for MPPI/CEM/gradient planners and up to +20 pp over LeWM with only 128 sampled candidates per update.
- **Method:** local-transition loss from pixel-action pairs; applies to end-to-end or pretrained (DINO-WM-style) representations; linear-dynamics theory links it to temporal straightening and balanced terminal-cost curvature.
- **Compute:** not stated (four control environments, LeWM-class).
- **Limitations/open:** theory is linear-dynamics; gains concentrate in the low-sampling-budget regime (which is precisely our regime).

### No Gaussian Required: Contrastive Inverse Dynamics for JEPA World Models (arXiv:2608.17542, 2026-08)
- **Claim:** anti-collapse pressure can come from the data instead of a prescribed distribution: an Action-NCE inverse-dynamics head (identify which action produced a latent transition) provably fails under collapse; matches SIGReg on four pixel-control tasks and beats it 80.0±2.0% vs 58.0±2.0% on multi-object OGBench Visual Scene, "consistent with the prescribed geometry becoming a bottleneck".
- **Method:** AC-MTM = LeWM's forward prediction + training-only contrastive ID head; discarded after training (test-time identical to LeWM); no target network, stop-gradient, pretrained encoder, or reconstruction; code released.
- **Compute:** not stated; matched planning protocol at LeWM scale.
- **Limitations/open (stated):** holds under characterized action-space and observability assumptions; single-run 52% random baseline estimate on the headline task is thin evidence.

### Preserving Unstable Modes Through Inverse Dynamics in JEPA World Models (arXiv:2610.07540, 2026-10)
- **Claim:** JEPA prediction + anti-collapse can zero out *controllable unstable modes* (making stabilization impossible) while minimizing the training loss; adding an action-reconstruction (inverse dynamics) objective provably makes the encoder injective on the finite-horizon reachable subspace.
- **Method:** linear-systems theory (controllability Gramian's dominant eigenspace → controllable unstable subspace as horizon grows) + empirical extension to CartPole, Walker2D, PointMaze from pixels.
- **Compute:** not stated (classic-control scale — ideal for us).
- **Limitations/open:** theory is linear; convergence of 2026 evidence (this, 2610.03137, 2608.17542, SWIM) on inverse dynamics as *the* cheap fix is empirical, not yet unified.

## Test-time adaptation, uncertainty, and stochastic worlds

### Adapt for Planning, Not just Prediction: Optimistic Test-Time World Model Adaptation (arXiv:2610.35636, 2026-10)
- **Claim:** under distribution shift, TTA with a prediction-only loss fits the model to its own actions' outcomes and can stay wrong about goal-reaching actions; adding the planner's goal-reaching cost as an optimism term (OpTTA) lifts final planning success by 13.5 pp on average vs 6.9 pp for prediction-only (AdaJEPA), across three different JEPA world models and both CEM and gradient planners.
- **Method:** reward-biased-maximum-likelihood-style objective: prediction loss on observed transitions + planner cost on candidate rollouts, minimized over model parameters; no extra environment interaction.
- **Compute:** not stated (manipulation/reaching/navigation shifts at small scale).
- **Limitations/open:** optimism can be misplaced under severe shift; closed-loop TTA objectives for planning are an open design space.
- **Related:** JEPA-TTT (arXiv:2610.00722, 2026-09) shows persistent predictor-only TTT with dense replay across 500 episodes cuts autoregressive latent error 83% and improves planning 153% over a frozen model across eight dynamics shifts — adaptation compounding over deployment, encoder frozen.

### EpicWorldModel: Exploration-driven Planning with Latent World Models (arXiv:2610.05996, 2026-10)
- **Claim:** JEPA world models are deterministic by design and break under partial observability; training the predictor with flow matching to produce *multiple* plausible futures, and using flow predictive variance (an upper-bound proxy for predictive entropy) as an exploration bonus in CEM, gives up to +22% success over LeWM when goals can be occluded.
- **Method:** stochastic JEPA via flow-matching predictor trained jointly with the latent space; uncertainty-guided planning balances goal-reaching with exploring uncertain regions.
- **Compute:** not stated (LeWM-class).
- **Limitations/open:** stochasticity is injected at the predictor; principled distributional JEPA latents (vs deterministic encoders) remain open.

## JEPA for RL and navigation

### DT-JEPA: Learning to Predict Future Representations for Decision-Making (arXiv:2610.32657, 2026-10)
- **Claim:** replacing Decision Transformer's return conditioning with JEPA-style probabilistic prediction of future latent representations enables reward-free offline pretraining with efficient adaptation to unseen tasks on D4RL, beating DT variants and other offline RL methods.
- **Method:** probabilistic predictor models the conditional distribution over future representations (information + uncertainty); theory: JEPA objective maximizes a variational lower bound on mutual information between history and future; O(N^-1/4) finite-sample policy bound.
- **Compute:** not stated (D4RL scale).
- **Limitations/open:** online fine-tuning still needed for adaptation; D4RL state-based benchmarks, not pixels.
- **Related:** TwinJEPA (arXiv:2610.02922, 2026-10) adds offline-mined action-preference supervision (reward-gap regression + preference classification) to JEPA control pretraining — transition-level prediction alone "supervises actions in isolation" and misses which actions are *preferable*.

### InJePA: Intention-First Latent Planning with Coupled JEPA World Models for Visual Navigation (arXiv:2610.23896, 2026-09)
- **Claim:** instead of proposing full action candidates and scoring them, a goal-conditioned JEPA proposes latent *intentions* while an action-conditioned JEPA predicts consequences in the same latent space, closing an intention→action→consequence loop; effective multistep image-goal navigation in Habitat MP3D across encoders.
- **Method:** two coupled JEPAs sharing a latent space; prediction guides stepwise plan construction rather than only evaluating finished candidates; code released.
- **Compute:** not stated (Habitat-scale).
- **Limitations/open:** closed-loop evaluation in simulation only; contrast with NWM's generate-and-score (2412.03572) and RepresentNav's policy-coupled "dream" (arXiv:2610.31762, 2026-10 — a JEPA next-representation loss trained end-to-end *with* the navigation policy over multiple fused foundation-model features, SOTA on VLN benchmarks, +20 pp on VLNVerse fine-grained; big-compute).

## Non-JEPA latent world-model baselines (positioning only)

### TD-MPC2: Scalable, Robust World Models for Continuous Control (arXiv:2310.16828, 2023-10)
- **Claim:** decoder-free latent world model + local trajectory optimization + TD value learning solves 104 online continuous-control tasks with one hyperparameter set; 317M-param agent handles 80 tasks across embodiments.
- **Method:** implicit (reconstruction-free, but reward/value-supervised) latent dynamics; MPPI-style planning with a learned value terminal. The key contrast with JEPA-WMs: TD-MPC2 needs *rewards online*; JEPA-WMs plan reward-free from offline data to image goals.
- **Compute:** single-task agents are ~5M params (per project docs/tdmpc2 site); 317M for the 80-task agent; online interaction required.
- **Limitations/open (stated):** authors discuss "lessons, opportunities and risks" of scaling; no reward-free/offline-goal setting.

### Mastering Diverse Domains through World Models (arXiv:2301.04104, 2023-01)
- **Claim (DreamerV3):** one configuration of a reconstruction-based RSSM world model + imagination actor-critic outperforms specialized methods on 150+ tasks and collects Minecraft diamonds from scratch.
- **Method:** pixel-reconstruction world model; symlog/normalization robustness tricks; policy learned in imagination (no test-time planning/search — the opposite end of the spectrum from JEPA-MPC).
- **Compute:** not stated in abstract (favorable scaling with model size reported).
- **Limitations/open:** reconstruction objective spends capacity on visual nuisance — the stated motivation for the entire JEPA-WM line; still the reference point for online RL sample-efficiency.

---

## Open problems in this slice

- **The horizon wall.** Latent MPC ranks actions reliably only ~5–10 steps past the trained rollout even with a *perfect* simulator as predictor (2609.39235); flat LeWM long-horizon success stays low (2610.12818: 46.2%). Hierarchy (2610.06805), retrieval subgoals (2609.31868), and learned temporal metrics (2611.05847) each help; none closes it, and subgoal realizability vs expressivity is unresolved (2609.31868 vs 2610.06805).
- **Goal-cost geometry vs identifiability.** Isotropic-Gaussian latents are provably required for linear identifiability (2605.26379) yet provably/empirically misalign Euclidean cost with task cost (2609.37441, 2608.16287, 2611.05847) and are adversarially spoofable (2611.00427). No framework reconciles "right distribution for recovery" with "right metric for planning".
- **No trusted model-selection signal.** One-step prediction fidelity decorrelates from planning within training runs (2610.19375), while RoboJEPA claims imagination error is a reliable compute-scaling proxy (2610.10515). What cheap metric should select checkpoints/ablations for planning is open; action-sensitivity probes (2610.03137) and ACPC (2608.12939) are candidate necessary conditions.
- **Missing state factors.** Single-frame JEPA latents provably omit velocity (2610.04585); small-but-task-relevant objects induce action-insensitive encoders (2610.03137); predictors under-use the action pathway even when information is present (2610.02860). What the encoder *must* preserve for control is only partially characterized (2610.07540: controllable unstable modes).
- **Which anti-collapse mechanism?** Prescribed distribution (SIGReg) vs data-driven pressure (contrastive/inverse dynamics: 2608.17542, 2610.07540, 2610.03137) trade off differently on multi-object tasks; the 2026 evidence converges on inverse dynamics as a cheap fix but lacks a unified account (2609.31161 gives identifiability conditions, not practice).
- **Determinism.** JEPA world models are deterministic; partial observability and multimodal futures break them, and flow-matching predictors (2610.05996) are a first patch, not a resolution.
- **Deployment shift.** Frozen world models degrade under dynamics shift; what objective TTA should optimize for *planning* (not prediction) is just opening up (2610.35636, 2610.00722).
- **Dependence on action-labeled offline data.** Every planner in this slice needs action-labeled trajectories with adequate coverage (stated limitations of 2603.19312, 2502.14819); reward-free is solved, action-free is not.

## Relevance to a 4GB-VRAM project

- **The field's standard model is inside our budget.** LeWM (2603.19312) is ~15M params, trained on a single GPU in hours, and *every* 2026 paper above evaluates on Push-T / TwoRoom / FourRoom / Reacher / OGBench-Cube / PointMaze / AntMaze — exactly the cheap, CPU-simulated environments our constraints document lists as the feasible zone. Reproducing LeWM ≈ a handful of GPU-hours per run; a full 3-seed ablation matrix fits in tens of hours.
- **Tiny-scale work publishes here.** 2610.04585 runs at ViT-Tiny scale on official checkpoints; 2610.19375, 2608.12939, 2610.02860 are diagnostics on small models; 2609.35603 / 2609.37441 / 2608.17542 / 2608.16287 are single-auxiliary-loss changes evaluated with multi-seed planning success. This is the "science over scale" lane, and it is demonstrably open.
- **Cheap, high-value experiment templates:** (a) checkpoint-selection proxy studies (fidelity vs planning, extending 2610.19375); (b) anti-collapse head-to-heads (SIGReg vs Action-NCE vs ID losses) at 3+ seeds; (c) goal-cost geometry probes and learned metrics on *frozen* LeWM-class models (2611.05847 trains only a small head); (d) planner-budget studies (2609.35603's 128-candidate regime is our regime).
- **Reusable artifacts:** official LeJEPA code (rbalestr-lab/lejepa), FAIR's jepa-wms (2512.24497: code, data, checkpoints), AC-MTM code (2608.17542), InJePA code, released LeWM/H-JEPA checkpoints (used by 2610.26179, 2610.04585, 2611.00427), and an open "stable-worldmodel" evaluation platform with open-weights point-cloud JEPA variants (arXiv:2608.29434, 2026-08). Frozen-checkpoint studies cost near-zero training compute.
- **What to avoid:** anything in the RoboJEPA / V-JEPA 2 / NWM / RepresentNav compute class — cite their published numbers for positioning only; our baselines (per constraints.md) must be run at our scale: LeWM, DINO-WM-style frozen-encoder predictors (with a small DINOv2-S at low res), and a small TD-MPC2 (~5M single-task config) as the non-JEPA contrast.
- **Field-velocity warning:** three different Sep–Oct 2026 papers are named "LeWAM" (2610.12818, 2610.12407, 2609.27455). Cite by arXiv ID; verify every name collision against the API.
