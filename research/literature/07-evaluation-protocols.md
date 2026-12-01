# 07 — Evaluation Protocols for Representations and World Models at Small Scale

Survey date: 2026-11-08. Every arXiv ID below was returned by the arXiv Atom API or the
Semantic Scholar API in this session; three key papers were additionally read via their
arXiv HTML pages (2608.23182, 2606.15032, 2407.12210). Compute notes are "not stated"
when the title+abstract (the sourcing level for most entries) do not give it.

Scope: linear/attentive probing, k-NN eval, RankMe and other rank/spectral metrics,
label-free feature diagnostics, and world-model evals (latent rollout error, planning
success, reward-free metrics) — filtered through the question in
`research/constraints.md`: what is runnable on a 4 GB RTX 3050 inside a 300 GPU-hour
budget, and what do reviewers already trust.

---

## Label-free embedding-quality metrics (rank, spectral, manifold, cluster)

### RankMe: Assessing the downstream performance of pretrained self-supervised representations by their rank (arXiv:2210.02885, 2022-10)
- Claim: the effective rank (entropy of the normalized singular-value spectrum) of embeddings is an unsupervised criterion for how good a joint-embedding SSL representation will be downstream, usable for hyperparameter selection without labels.
- Method: compute the smooth effective rank of the embedding matrix on a few thousand samples; select checkpoints/hyperparameters by maximizing it. Validated against linear-probe accuracy across JE-SSL methods and across downstream datasets; the paper reports label-free selection matching or exceeding label-guided selection.
- Compute used: not stated in the abstract; the metric itself is one forward pass over a few thousand samples plus an SVD — minutes on any GPU.
- Limitations (stated/attributed): the paper notes the focus is on linear classification ("nonlinear results are promising but not fully established"). Later work (2608.23182, 2610.09647, 2606.03338 below) reports it cannot separate task-relevant variance from noise, is direction-ambiguous under degradation, and is less effective on I-JEPA-style predictive methods.

### LiDAR: Sensing Linear Probing Performance in Joint Embedding SSL Architectures (arXiv:2312.04000, 2023-12)
- Claim: a Linear Discriminant Analysis-based rank metric ("LiDAR") predicts linear-probe performance of joint-embedding architectures better than purely spectral criteria like RankMe.
- Method: treats the SSL objective's positive views as class structure and computes the effective rank of the LDA (between/within-view scatter) matrix rather than of the raw covariance, so dimensions that merely carry noise variance do not inflate the score. Motivated explicitly by the difficulty of evaluating JE representations "without access to a downstream task and an annotated dataset".
- Compute used: not stated; costlier than RankMe (requires many clean/augmented view pairs and a d×d eigendecomposition) but still a tiny fraction of a probe run.
- Limitations: metric is tied to the method's view/augmentation distribution, so cross-method comparisons are less clean; secondary sources report its advantage is largest on I-JEPA, smaller for contrastive models.

### Using Representation Expressiveness and Learnability to Evaluate Self-Supervised Learning Methods (arXiv:2206.01251, 2022-06)
- Claim: label-free evaluation should combine expressiveness (intrinsic dimension, ID) with learnability (Cluster Learnability, CL = k-NN accuracy at predicting the sample's own K-means cluster assignment); the combined CLID score correlates with in-distribution and transfer performance better than competing label-free schemes.
- Method: K-means on embeddings → k-NN predicts cluster labels → CL score; ID estimated from the representation manifold; CLID combines both. Large-scale empirical study across diverse SSL algorithms.
- Compute used: not stated; both components are CPU-feasible on cached embeddings.
- Limitations: cluster-based scores presuppose cluster-structured downstream tasks; TMLR venue and 0 recorded citations in Semantic Scholar suggest it never became a community standard.

### Label-free Monitoring of Self-Supervised Learning Progress (arXiv:2409.06612, 2024-09)
- Claim: k-means cluster quality (silhouette, clustering agreement) and embedding entropy can monitor SSL training without labels — but only for some methods.
- Method: track silhouette score, clustering agreement, and embedding entropy during SSL training and correlate against linear-probe accuracy.
- Compute used: not stated; metrics run on cached embeddings.
- Limitations (quoted): clustering metrics "correlated with the linear probe accuracy only when training with SSL methods SimCLR and MoCo-v2, but not with SimSiam"; entropy is unstable early in training and its decreasing trend "reverses for SimSiam. More research is required to establish the cause"; clustering approaches are "likely only viable for same-architecture comparisons".

### IdEst: Assessing Self-Supervised Learning Representations via Intrinsic Dimension (arXiv:2606.03338, 2026-06)
- Claim: intrinsic dimension estimated with a Minimum Spanning Tree estimator strongly correlates with downstream linear-probe accuracy of SSL representations and enables cheap label-free hyperparameter selection.
- Method: compute dim_MST over embeddings across datasets/architectures/objectives; compare correlation with probe accuracy against spectral baselines. Explicitly motivated by linear probing being "computationally expensive, sensitive to hyperparameters" and geometrically uninformative.
- Compute used: not stated; MST-based ID estimation on cached embeddings is CPU-cheap.
- Limitations: authors note (per secondary summaries) RankMe-family criteria being "less effective on I-JEPA" motivated the work; ID is a correlate, not a guarantee, and 2608.23182 finds ID reliability also varies by dataset type.

### A Comparative Study of Label-free Representation Quality Metrics in Deep Learning (arXiv:2608.23182, 2026-08) — key paper
- Claim: across 260 vision models and six datasets, no label-free metric is universally reliable; intrinsic dimension is the most reliable predictor of probe accuracy, while spectral metrics (alpha-ReQ, RankMe, NESum, condition number) are "generally not reliable".
- Method: taxonomy of label-free metrics into spectral (covariance eigenspectrum), relational (self-clustering, diffusion spectral entropy), and manifold (ID) families; synthetic sensitivity analysis of spectral metrics; correlation of every metric against OLS linear-probe and k-NN accuracy stratified by architecture and training objective.
- Compute used: not stated in GPU-hours; the design deliberately replaces trained probes with closed-form OLS fits to keep 260-model evaluation tractable.
- Limitations / findings worth quoting: alpha-ReQ "is an unstable metric since it is dependent on which range of the log-log eigenspectrum the line is fit to" and can correlate *negatively* with accuracy; "RankMe's entropy-based construction cannot distinguish task-relevant variance from noise"; NESum and Self-Cluster work *only* for SSL-trained backbones (whitening incentive) and Self-Cluster is "uninformative for ViT" models; ID is strongest on coarse object-category datasets and weakest on scene recognition (Places-365). OLS probes replace trained probes, which the authors flag as a limitation.

### When Rank Rises as LLMs Degrade (arXiv:2610.09647, 2026-10)
- Claim: the standing assumption that representation degradation shows up as *falling* rank is unsafe — under data-duplication degradation of Qwen3-0.6B, held-out loss worsens 75% while centred RankMe *rises* by 13.5 pooled standard deviations.
- Method: controlled post-training study, four degradation modes × three seeds, tracking original/centred RankMe, covariance effective rank, and k95 against held-out loss.
- Compute used: experiments on a 0.6B-parameter LLM, 4 modes × 3 seeds; GPU-hours not stated.
- Limitations / open problem (close paraphrase): failure can be spectral *dispersion* rather than collapse, "so a one-sided monitor rates the worst checkpoint as the healthiest"; the direction of a healthy rank change is a property of the failure mode, not of the metric — monitors must be two-sided and centred vs uncentred variants disagree across seeds.

### When Graph-JEPA Learns the Wrong Thing: Diagnosing and Repairing Category-Conditional Collapse (arXiv:2608.20516, 2026-08)
- Claim: linear probing and effective rank — "selected almost universally" for JEPA model selection — can both read healthy while the representation carries zero usable instance information.
- Method: a Graph-JEPA on a 57,903-article scientific-reasoning graph reaches linear-probe accuracy 0.871 and effective rank 18–47, yet retrieval recovers 0.00 of 14.4 bits (MRR at chance, p=0.98); variance-allocation analysis traces this to the objective's global minimum placing 99.6% of variance on the predicted-aspect identity rather than instance identity. A repaired loss recovers 14.38 of 14.38 bits.
- Compute used: not stated; corpus-scale (58k subgraphs) is laptop-class.
- Limitations / open problems (stated): even the repaired metric saturates "on a target carrying no structural information" — "rank, probes, and metrics can all saturate on an unsupportive evaluation"; the authors release a harness with a "reducibility audit and target gate" as the proposed fix. Retrieval-bits-vs-chance is the cheap audit the standard metrics missed.

### LAYERSCOPE: A Layerwise Characterization of Video and Multimodal Learned Representations (arXiv:2609.28086, 2026-09)
- Claim: label-free, layerwise geometric metrics can locate which layer of a pretrained model carries the best representation, without repeated task-specific probing.
- Method: local, global, distributional, and correspondence-based geometric metrics compared layer-by-layer across seven video/multimodal models against classification, clustering, and retrieval tasks.
- Compute used: not stated; metrics run on cached per-layer features.
- Limitations (stated): "intermediate-layer representations can outperform final-layer and model-default outputs" (so default last-layer evals under-report models), and "no single geometric metric consistent[ly]" explains performance across models.

### LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics (arXiv:2511.08544, 2025-11)
- Claim (eval-relevant part): with an isotropic-Gaussian regularizer (SIGReg) replacing the usual anti-collapse heuristics, the *training loss itself* becomes a model-selection signal — figure captions report strong (secondary sources: ~0.99 Spearman after a monotone transform) correlation between training loss and ImageNet linear-probe accuracy across hyperparameters.
- Method: JEPA prediction loss + SIGReg (sketched 1-D tests that embeddings match an isotropic Gaussian), one trade-off hyperparameter; the loss correlating with downstream accuracy is presented as "the first practical loss for model selection without supervised probing".
- Compute used: not stated at abstract level; the headline experiments are ImageNet-scale (out of 4 GB reach), but the loss-as-metric property is testable at any scale.
- Limitations: the 0.99 figure comes from the paper's figures as relayed by secondary summaries, not the abstract — verify before quoting; correlation demonstrated for linear-probe classification, not for world-model/planning quality. (328 citations within a year — Semantic Scholar — so reviewers will know it.)

---

## Supervised probing protocols: linear, k-NN, attentive

### Rethinking Evaluation Protocols of Visual Representations Learned via Self-supervised Learning (arXiv:2304.03456, 2023-04)
- Claim: linear-probe and k-NN results are "very sensitive to the hyperparameters involved", which makes published SSL comparisons fragile; normalizing features (batch-norm before the linear head) largely removes the sensitivity and reconciles LP-vs-kNN inconsistencies.
- Method: systematic sweep of LP/transfer hyperparameters across SSL methods; argues truly generic representations should be robust to probe settings and proposes an evaluation recipe with feature normalization.
- Compute used: not stated.
- Limitations: upstream (in-domain) probing does not reveal transfer behavior — they find pretraining weight decay strongly affects transfer in ways upstream LP cannot see.

### A Closer Look at Benchmarking Self-Supervised Pre-training with Image Classification (arXiv:2407.12210, 2024-07) — key paper
- Claim: in-domain linear probing and k-NN are, on average, the best predictors of out-of-domain downstream performance — but only for *ranking* methods, not for absolute numbers; for predicting OOD fine-tuning one should use few-shot (10%) fine-tuning instead.
- Method: 26 models × 11 datasets; correlates every standard protocol (kNN, LP, full FT, 1%/10% FT) against downstream performance across domain shifts; ablates batch normalization in probes.
- Compute used (stated, Appendix G, ImageNet-1k on 2×RTX A5000): kNN 0.6–1.3 GPU-h; linear probe (100 ep) 36–70 GPU-h; full fine-tune 94–184 GPU-h; 10%-FT 3.5–6.5 GPU-h; 1%-FT 1.0–1.5 GPU-h. This is the clearest published cost table for eval protocols; at CIFAR scale all entries shrink by ~2 orders of magnitude.
- Limitations (stated): classification-only ("SSL representations are commonly evaluated for other vision tasks like semantic segmentation, object detection…: beyond the scope"); binary ID/OOD dataset split; "ID evaluation protocols can be robust proxies to estimate the ranking of SSL methods, but not their absolute performance"; "for models with unscaled features, batch normalization is critical for linear/kNN probing"; LP differences between generative and discriminative SSL are largely explained by backbone, not method.

### Attention, Please! Revisiting Attentive Probing Through the Lens of Efficiency (arXiv:2506.10178, 2025-06)
- Claim: linear probing "can understate the capability of models whose pre-training optimizes local representations rather than an explicit global representation" (MAE-, JEPA-style patch objectives); attentive probing fixes this, and their Efficient Probing (EP) does it with far fewer parameters.
- Method: first systematic benchmark unifying existing attentive-probing variants; proposes EP, a multi-query cross-attention probe that drops redundant projections; evaluated across pretraining paradigms and benchmarks.
- Compute used: not stated in hours; the entire point is probe-side parameter/compute efficiency, and probes train on frozen features.
- Limitations: gains are uneven — largest for local-feature models, "marginal" for models with strong global descriptors (DINO-family); probe capacity becomes a new confounder in cross-method comparison (a probe can be "heavier than the representation it evaluates").

### Clustering Properties of Self-Supervised Learning (arXiv:2501.18452, 2025-01)
- Claim (eval-relevant part): the encoder output has markedly better and more stable clustering properties than projector/predictor outputs, measurable with label-free cluster metrics; they exploit this for a new method (ReSA).
- Method: compare clustering quality metrics across network components during SSL training; ReSA then self-labels via its own clustering. Their CIFAR linear-probe protocol (500-epoch classifier on frozen features) runs in under a minute on one GPU — evidence that rigorous probing is nearly free at CIFAR scale.
- Compute used: not stated overall; the sub-minute CIFAR probe cost is from the paper (via search snippet).
- Limitations: optimal probe learning rate shifts with pretraining dataset/encoder/batch size, so probe hyperparameters still need a small sweep per setting.

### solo-learn: A Library of Self-supervised Methods for Visual Representation Learning (arXiv:2108.01775, 2021-08)
- Claim: a maintained PyTorch/Lightning library of SSL methods with standardized training and *online linear evaluation*, explicitly aimed at "exploiting large-budget SSL solutions on inexpensive smaller infrastructures".
- Method: distributed/mixed-precision pipelines, DALI loading, online linear probes during pretraining, standard CIFAR-100/ImageNet-100 recipes that the community reuses as reference numbers.
- Compute used: n/a (tooling).
- Limitations: its evaluation defaults (probe LR schedules etc.) are themselves conventions — 2501.18452 shows that its optimal probe LR changes with the pretraining dataset, the encoder and the batch size (Table 9), so probe settings are conventions that need a per-setting sweep *[corrected 2026-11-30: the earlier "much cheaper probe settings reach the same conclusions" is not in the paper]*; JEPA-style methods are not its focus.

---

## World-model evaluation: rollout error, planning success

### Objective Mismatch in Model-based Reinforcement Learning (arXiv:2002.04523, 2020-02)
- Claim (the classic negative result for rollout-error evals): one-step prediction likelihood — the training objective of dynamics models — is "often uncorrelated" with downstream control performance.
- Method: trains MBRL dynamics models, measures correlation between model likelihood and achieved reward; identifies and names the "objective mismatch" issue; proposes initial re-weighting fixes.
- Compute used: not stated; classic control / MuJoCo-scale (small).
- Limitations (stated): proposed mitigation is preliminary; the paper explicitly flags the framework-level problem as open. Any small-scale project quoting rollout MSE as its world-model quality metric has to answer this paper.

### DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning (arXiv:2411.04983, 2024-11)
- Claim: predicting future *frozen DINOv2 patch features* (no pixel reconstruction) yields a world model that supports zero-shot goal-reaching planning from offline data.
- Method: latent dynamics over pretrained patch embeddings, trained on offline trajectories; planning = optimizing action sequences so predicted features match goal-image features. Evals: goal-reaching success rate on six environments (mazes, tabletop pushing, particle manipulation) plus LPIPS of decoded futures; reports +45% success on hardest tasks vs prior work.
- Compute used: not stated; encoder is frozen (compute shifted to pretrained DINOv2 inference).
- Limitations: needs a goal *image*; its evaluation pattern (success rate on maze/push suites + feature-space prediction error) became the de-facto protocol later papers reuse (cf. 2512.24497).

### Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics Models (arXiv:2502.14819, 2025-02)
- Claim: across offline reward-free datasets of varying quality, JEPA-based latent planning (PLDM) generalizes to unseen layouts and is more data-efficient than goal-conditioned RL; the paper's six-property evaluation grid is a reusable protocol.
- Method: systematically varies data diversity, trajectory quality, and environment variability on navigation suites (incl. the TwoRoom benchmark it introduced); compares GC-RL, zero-shot RL and JEPA+planning on the same data; metrics are planning/goal-reaching success under each axis of variation.
- Compute used: not stated; environments are 2-D navigation (CPU-cheap), models small. NeurIPS 2025, 137 citations — a protocol reviewers know.
- Limitations: navigation-only; later work (e.g. the comparison table reproduced in SD-JEPA, arXiv:2605.31111) reports TwoRoom planning success near 100% for several methods, so it no longer discriminates.

### What Drives Success in Physical Planning with Joint-Embedding Predictive World Models? (arXiv:2512.24497, 2025-12) — key paper
- Claim: a controlled ablation of the JEPA-WM family (architecture, training objective, planning algorithm) showing which choices actually move planning success; the combined recipe beats DINO-WM and V-JEPA-2-AC on navigation and manipulation.
- Method: defines "JEPA-WMs" as a family; ablates each component on simulated environments and real robot data (DROID); key eval-design findings include multistep rollout losses helping (rollout depth up to 6 optimal on real data, per the paper's v3 as relayed by search).
- Compute used: not stated at abstract level (Meta FAIR scale; TMLR; code+checkpoints released).
- Limitations: it evaluates by planning success and teacher-forced/rollout losses — exactly the proxy whose validity 2002.04523 and 2607.05966 question; transfer of its conclusions to 4 GB scale is untested.

### LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels (arXiv:2603.19312, 2026-03)
- Claim: first JEPA world model trained stably end-to-end from pixels with only two loss terms; "~15M parameters trainable on a single GPU in a few hours"; plans up to 48× faster than foundation-model-based world models.
- Method: next-embedding prediction + Gaussian-distribution regularizer on latents (SIGReg lineage); evaluated on 2-D/3-D control planning success, *probing of physical quantities* in the latent, and surprise-based detection of implausible events — a three-pronged eval template.
- Compute used (stated): ~15M params, single GPU, a few hours — directly inside this project's budget.
- Limitations: 2610.04585 (below) shows its official checkpoints carry no velocity information; 2611.05847 shows its Euclidean goal cost lacks temporal ordering at long offsets.

### How Should World Models Be Evaluated for Embodied Decision-Making? A Decision-Making-Centric Position (arXiv:2606.15032, 2026-06) — key paper
- Claim: world-model evaluation suffers a recurring "claim/evidence mismatch"; the paper organizes all current metrics into an L0–L7 ladder (L0 visual plausibility → L1 logged-future prediction → L2 semantic alignment → L3 physical plausibility → L4 action controllability/counterfactual fidelity → L5 reward/outcome fidelity → L6 policy evaluation/ranking → L7 policy-optimization utility) and argues decision-making claims need L4+ evidence.
- Method: paper-by-paper survey of what recent world-model papers actually measure; proposes a benchmark protocol foregrounding counterfactual action fidelity, closed-loop rollout validity, policy-ranking agreement, optimization lift, exploitability, and uncertainty calibration; "we recommend not letting lower levels compensate for higher-level failure".
- Compute used: n/a (position/survey).
- Limitations / open problems (stated, §7.3): "resettable counterfactual data is hard" outside simulators; task-relevant feature maps are domain-dependent; public optimization benchmarks can be gamed; "latent models need special treatment… better judged by planning, probing, outcome prediction, and state-abstraction diagnostics in their own representational space"; safety needs worst-case, not average, evaluation.

### Imagined Rollouts are Kinematic, Not Dynamic: A Diagnosis of Long-Horizon World-Model Failure (arXiv:2607.05966, 2026-07)
- Claim: "compounding error" is too coarse a diagnosis; world models imagine *kinematically* — their rollouts stay smooth while ignoring changed physical conditions.
- Method: defines imagined Kinematic-Consistency Error (iKCE), a per-step departure from a closed-form kinematic null, plus a perturbation protocol; on a *released DreamerV3 checkpoint* (DMC walker-walk), imagined iKCE is ~2 orders of magnitude above real-physics rollouts, and stays flat across a friction sweep where real policy reward collapses.
- Compute used: not stated, but the study runs entirely on a public checkpoint — a model-free-of-training eval, maximally cheap.
- Limitations (stated): diagnostic instantiated on one checkpoint/environment; distinguishes failure type at horizons longer than the gait period only. Open problem: open-loop rollout metrics cannot see regime boundaries.

### SkyJEPA: Learning Long-Horizon World Models for Zero-Shot Sim-to-Real Control of Quadrotors (arXiv:2606.23444, 2026-06)
- Claim: latent (JEPA) dynamics hold up over long horizons where state-space autoregression blows up; introduces a "compounding ratio" (open-loop rollout error ÷ teacher-forced error at the same horizon) as the eval statistic, plus a physics-inspired prober mapping frozen latents to interpretable state.
- Method: latent dynamics + sampling-based optimal control on embedded hardware; open-loop and outdoor closed-loop experiments for sim-to-real transfer.
- Compute used: not stated; real-time on embedded hardware implies a small model.
- Limitations: domain-specific (quadrotor); the compounding-ratio statistic and the "prober to interpretable state" pattern are the transferable parts.

### RoboJEPA: Scaling Robotic Latent World Models (arXiv:2610.10515, 2026-10)
- Claim: latent-rollout "imagination error" follows a second-order power law in compute, and is "strongly correlated" with downstream robotic planning performance, "making it a reliable proxy for real-robot evaluation".
- Method: JEPA world model trained on 12 embodiments; fits scaling laws for imagination error; validates against planning success on real hardware; releases checkpoints and code.
- Compute used: 8B-parameter predictor (largest JEPA to date, stated); total GPU-hours not stated. Far beyond 4 GB — relevant here only as evidence about the *proxy*, not the recipe.
- Limitations: proxy validity is demonstrated within one model family and data distribution; this is the strongest pro-rollout-error evidence, standing against 2002.04523/2607.05966's cautions.

### Frozen in a Frame: The Velocity Blind Spot in JEPA World Models (arXiv:2610.04585, 2026-10)
- Claim: single-frame JEPA world models structurally cannot encode velocity — on official LeWM checkpoints across PushT, Reacher, Cube, TwoRoom, "every linear velocity probe sits at or below chance while position probes reach R² about 0.95" — yet these models pass the standard planning evals.
- Method: RateIdent, a three-stage linear-probing diagnostic (probe position, probe velocity, compare to chance), plus TI-JEPA, a pose-code/motion-code fix validated on Pendulum and CartPole with seed-robust gains (e.g. 55% lower final distance on Pendulum, p≈3e-10).
- Compute used: not stated; probes on released checkpoints + classic-control retraining — laptop-class by construction.
- Limitations: demonstrated on one model family; the broader lesson is that planning-success suites can be passed while a physically essential state variable is entirely absent — eval suites need state-coverage probes.

### Time-to-Goal: Learned Temporal Metrics for Long-Horizon Planning with JEPA World Models (arXiv:2611.05847, 2026-11)
- Claim: the Euclidean goal cost used by JEPA planners does not order states by temporal distance to goal — states at very different long offsets receive similar average costs — so planning evals partly measure a cost-design artifact, not the world model.
- Method: analyzes LeWM's goal-cost-vs-temporal-separation curves; trains a lightweight margin-ranking metric (T2G) on latent triples from offline trajectories (no rewards/labels), frozen encoder; diagnostics on AntMaze and FourRoom.
- Compute used: not stated; frozen-encoder + lightweight metric head on gridworld/maze data — laptop-class.
- Limitations: very recent (2026-11), unreviewed; diagnostics limited to two navigation domains.

---

## Reward-free evals: violation-of-expectation and environment-level queries

### Intuitive physics understanding emerges from self-supervised pretraining on natural videos (arXiv:2502.11831, 2025-02)
- Claim: prediction error ("surprise") in representation space, compared between physically possible and impossible videos, is a zero-shot, label-free world-model eval — V-JEPA scores 98% zero-shot on IntPhys this way while pixel-space predictors and MLLMs sit near chance.
- Method: violation-of-expectation protocol on IntPhys, GRASP, InfLevel: run the frozen video model on paired possible/impossible clips, score relative surprise; no training, no labels, no rewards.
- Compute used: not stated; eval is inference-only over short clips.
- Limitations: the result is contested downstream (see 2512.06232); surprise comparisons are relative within clip pairs, so they measure discrimination, not calibrated physical prediction.

### IntPhys 2: Benchmarking Intuitive Physics Understanding In Complex Synthetic Environments (arXiv:2506.09849, 2025-06)
- Claim: a harder VoE benchmark (Permanence, Immutability, Spatio-Temporal Continuity, Solidity) in diverse rendered environments, with evaluations of predictive models and MLLMs showing large headroom.
- Method: controlled possible/impossible video pairs per principle, inspired by infant cognition; models scored on discriminating them.
- Compute used: n/a (benchmark); evaluation is inference-only.
- Limitations: synthetic rendering gap; frontier models already contest the original IntPhys ceiling (98% in 2502.11831), which motivated this harder second version.

### Opinion: Learning Intuitive Physics May Require More than Visual Data (arXiv:2512.06232, 2025-12)
- Claim: V-JEPA trained on a developmentally realistic egocentric dataset (SAYCam, ~0.01% of standard data volume) fails intuitive-physics benchmarks, and — more damaging for the eval itself — "the models failed to show consistently higher surprise during the violation frames" in solidity tests.
- Method: pretrain V-JEPA on SAYCam; evaluate with the VoE protocol of 2502.11831; frame-level analysis of where surprise occurs.
- Compute used: not stated; deliberately small-data pretraining.
- Limitations (self-stated as an opinion piece): single architecture family; results argue the VoE pass/fail depends on training distribution and on *where* in the clip surprise is measured — a reliability caveat for anyone adopting VoE as their headline eval.

### Benchmarking World-Model Learning with Environment-Level Queries (arXiv:2510.19788, 2025-10)
- Claim: evals confined to next-frame error or task return miss whether a learned model answers *environment-level* queries (reachability, intervention effects); proposes the WorldTest protocol — reward-free interaction phase, then a scored test phase in a derived environment — instantiated as AutumnBench (43 gridworlds, 129 tasks; masked-frame prediction, planning, causal-change detection).
- Method: representation-agnostic behavioral testing; 517 humans vs five frontier models; humans win, and compute scaling helps only on some environments.
- Compute used: not stated; the environments are gridworlds (CPU-cheap), but the published baselines are frontier models.
- Limitations (stated): gridworld instantiation only; "a template for extending such evaluations to richer domains". The protocol itself (interact reward-free → answer structural queries) is model-size-agnostic and cheap to adopt.

---

## Open problems in this slice

- **No label-free metric survives changes of architecture and objective.** Spectral metrics are "generally not reliable"; cluster metrics die on ViTs and on SimSiam; ID is best but dataset-dependent (2608.23182, 2409.06612). An honest small-scale contribution: multi-seed reliability study of these metrics in the JEPA/world-model regime, which 2608.23182 explicitly does not cover.
- **Metric direction is failure-mode-dependent.** Rank can rise under degradation (dispersion) or fall (collapse); one-sided monitors misrank checkpoints (2610.09647). Open: a two-sided, centred-spectrum monitoring recipe validated on JEPA training.
- **Probes and rank can both saturate while the representation is empty.** Linear probe 0.871 + healthy rank with 0.00 bits of instance information (2608.20516). Open: making retrieval-bits-vs-chance (and reducibility audits of the eval target itself) a standard cheap gate.
- **Rollout error as a proxy for planning is unresolved.** Established positively at 8B scale within one family (2610.10515), denied in classic MBRL (2002.04523), and reframed as measuring the wrong thing — kinematic smoothness, blind to regime changes (2607.05966). Nobody has tested the correlation at tiny scale across seeds.
- **Planning-success suites can be passed with physically incomplete state.** Velocity probes at chance on checkpoints that plan fine (2610.04585); Euclidean goal costs lack temporal ordering (2611.05847). Open: state-coverage probing and cost-function diagnostics as mandatory companions to success rate.
- **VoE/surprise evals are distribution- and localization-sensitive.** Surprise need not peak at violation frames (2512.06232 vs 2502.11831, 2506.09849). Open: calibrated, frame-localized surprise metrics.
- **Claim/evidence mismatch is endemic in world-model papers** (2606.15032): L0–L3 evidence used for L5–L7 claims; latent models in particular lack agreed evaluation ("latent models need special treatment"). Open: a minimal L4+ eval kit for latent world models that fits a small compute budget.
- **Probe capacity is an uncontrolled variable.** Linear probes understate patch-local models; attentive probes add parameters that differ across papers (2506.10178); BN-in-probe changes rankings (2304.03456, 2407.12210). Open: standardized probe families with reported capacity.
- **No standardized small-scale JEPA eval protocol exists.** Published JEPA evaluation lives at ViT-L/8B scale (2512.24497, 2610.10515); CIFAR/STL-scale JEPA numbers exist only in repos and theses, not in a citable protocol paper — a gap this project can fill (cf. the saturation of TwoRoom noted after 2502.14819).

## Relevance to a 4GB-VRAM project

- **Everything in the label-free metric family runs on this laptop.** RankMe, LiDAR, alpha-ReQ, NESum, self-cluster, DSE, ID/CLID are all computed from cached embeddings (one forward pass over ≤10k samples + linear algebra); minutes per checkpoint, CPU-tolerant. The 260-model comparative methodology of 2608.23182 at CIFAR scale is directly reproducible.
- **Probing is nearly free at our scale.** The cost ceiling is documented at ImageNet scale (kNN 0.6–1.3 GPU-h, LP 36–70 GPU-h; 2407.12210); on CIFAR-10/100 a 500-epoch linear probe takes under a minute on one GPU (2501.18452). This makes ≥3-seed, full-sweep probe evals (the constraints.md rigor bar) trivially affordable; k-NN (k∈{10,20,200}, cosine) should always be reported next to LP because it has no hyperparameters to game.
- **Reviewer-trusted evals at our scale:** linear probe + k-NN on CIFAR/STL (standard since solo-learn, 2108.01775); with a BN layer in the probe (2304.03456, 2407.12210); attentive/EP probe as a secondary number for patch-predictive (JEPA) models since LP understates them (2506.10178). For world models: goal-reaching success rate on PLDM/DINO-WM-style navigation and push suites (2502.14819, 2411.04983) — but note TwoRoom is saturated.
- **World-model evals that fit the budget:** LeWM proves the whole pipeline — 15M params, single GPU, hours (2603.19312). Cheap add-ons with outsized credibility: latent rollout error *with* the teacher-forced-ratio statistic (2606.23444); linear probes of position AND velocity against chance (2610.04585); kinematic-consistency diagnostics on rollouts (2607.05966) — the latter two run on released checkpoints without any training.
- **Diagnostics-as-contribution is the feasible-zone play.** The highest-leverage 2026 eval papers in this slice (2610.09647, 2608.20516, 2610.04585, 2607.05966, 2611.05847) all run on sub-1B models or public checkpoints: careful failure-mode analysis of evals, multi-seed, is publishable without big compute, which matches constraints.md's "science over scale" route.
- **What to avoid:** video-generation world-model benchmarks (FID/FVD, VLM judges — L0–L3 of 2606.15032) need generative decoders and large models; full fine-tuning evals (94–184 GPU-h per model at ImageNet scale) blow the budget except on tiny datasets; VoE on V-JEPA-scale video encoders is inference-heavy — but VoE on a *small* JEPA over 2-D physics clips is open territory (2512.06232 shows even negative results here are publishable).
- **Minimal trusted eval kit for this project** (all ≤ a few GPU-minutes per checkpoint): LP(+BN) and k-NN on frozen features, 3 seeds; attentive-probe delta; RankMe + centred RankMe + ID (two-sided monitoring, 2610.09647); retrieval-bits-vs-chance audit (2608.20516); for world models add rollout-error/teacher-forced ratio, planning success on ≥2 non-saturated environments, and position/velocity probe R².
