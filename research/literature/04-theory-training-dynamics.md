# Theory & Training Dynamics of JEPA and Joint-Embedding SSL

**Slice:** representation collapse (complete and dimensional), the role of EMA / stop-gradient / asymmetric predictors, VICReg-style variance–covariance theory, spectral and eigenspace analyses, and characterizations of what JEPA training selects and why it fails.

**Method & integrity note.** Compiled 2026-11-08 from live arXiv Atom API queries (`joint-embedding predictive`, `JEPA + {collapse, theory, dynamics, spectral}`, `dimensional collapse`, `LeJEPA`, id_list verification calls), Semantic Scholar batch lookups, and fetched arXiv pages for the deep-dive papers (LeJEPA, EB-JEPA, Drive-vs-Decay). Every arXiv ID below was returned by an API call or fetched page in this session. "Compute used" reflects what the abstract/fetched page states; **"not stated" means not stated in the material read (title + abstract), not necessarily absent from the paper.** The arXiv `joint-embedding predictive` query alone returns **376 papers** as of today, ~300 of them from 2026 — this slice keeps only theory/dynamics work.

A headline for the whole slice: between Nov 2025 and late 2026 the theory of JEPA reorganized around **LeJEPA's distribution-matching program** (regularize embeddings toward a prescribed distribution, drop EMA/stop-gradient/teacher heuristics), followed within months by identifiability theorems, geometric counterexamples, and new training-dynamics phase analyses. Much of pre-2026 "folklore" (EMA is load-bearing; rank metrics diagnose health; block masks work for vaguely semantic reasons) now has either a proof, a refutation, or a precise boundary.

---

## 1. Classical collapse analyses in joint-embedding SSL (2020–2022)

The pre-JEPA canon. All JEPA collapse theory builds on these objects: the EMA target, the stop-gradient, the asymmetric predictor, and the complete-vs-dimensional collapse distinction.

### Bootstrap your own latent: A new approach to self-supervised Learning (arXiv:2006.07733, 2020-06)
- **Claim:** negative pairs are unnecessary — an online network predicting an EMA "target" network's representation learns strong features (74.3% linear ImageNet, ResNet-50).
- **Method:** two networks (online + slow-moving-average target); online net has an extra predictor head and is trained to predict the target's representation of another augmentation; target updated by EMA, no gradient.
- **Compute:** not stated in abstract (ImageNet-scale ResNet pretraining).
- **Limitations / open problems:** the paper itself gives no account of *why* the trivial constant solution is not reached — this unexplained stability is the founding open problem of the whole slice.

### Exploring Simple Siamese Representation Learning (arXiv:2011.10566, 2020-11)
- **Claim:** collapse avoidance needs none of (i) negatives, (ii) large batches, (iii) momentum encoders — "a stop-gradient operation plays an essential role in preventing collapsing."
- **Method:** Siamese network, symmetric views, predictor on one branch, stop-gradient on the other; proof-of-concept experiments supporting a hypothesis that stop-gradient implements an implicit alternating optimization.
- **Compute:** not stated in abstract (ImageNet ResNet-scale).
- **Limitations / open problems:** explicitly a "hypothesis" with "proof-of-concept experiments," not a theory; later work (2209.15007) showed SimSiam's stability is fragile to model/data size ratio.

### Understanding self-supervised Learning Dynamics without Contrastive Pairs (arXiv:2102.06810, 2021-02) — "DirectPred"
- **Claim:** in linear networks, the predictor's eigenspace aligns with the input correlation matrix's eigenspace, and this alignment plus stop-gradient explains why BYOL/SimSiam avoid collapse; a closed-form predictor (DirectPred) set directly from input statistics works as well as a trained one.
- **Method:** analytic study of coupled gradient dynamics of (encoder, predictor, EMA target) in linear two-layer settings; derives roles of predictor, stop-gradient, EMA, weight decay; validates DirectPred on ImageNet (+2.5% over linear predictor at 300 epochs, +5% at 60 epochs).
- **Compute:** not stated in abstract (ImageNet-scale validation; the theory itself is linear-network).
- **Limitations / open problems:** linear-network dynamics; whether eigenspace alignment survives in deep nonlinear encoders — and in JEPA's *conditional* (mask-conditioned) predictor — remained open until Drive-vs-Decay (2610.02344) partially extended it. ICML 2021; 369 citations (Semantic Scholar, this session).

### Understanding Dimensional Collapse in Contrastive Self-supervised Learning (arXiv:2110.09348, 2021-10)
- **Claim:** dimensional collapse (embeddings spanning a low-dimensional subspace) afflicts *contrastive* methods too, not just non-contrastive ones; driven by (a) strong augmentation along feature directions and (b) implicit regularization in deep networks.
- **Method:** analysis of embedding-space dynamics of InfoNCE training; proposes DirectCLR, which optimizes the representation directly without a trainable projector and beats SimCLR + linear projector on ImageNet.
- **Compute:** not stated in abstract.
- **Limitations / open problems:** establishes the complete-vs-dimensional distinction that every 2026 JEPA anti-collapse paper still uses; 572 citations. Open then and still partially now: a projector-free account for *predictive* (JEPA) objectives.

### The Mechanism of Prediction Head in Non-contrastive Self-supervised Learning (arXiv:2205.06226, 2022-05)
- **Claim:** the trainable (even identity-initialized) prediction head avoids collapse via two effects — a "substitution effect" (strong features learned in some neurons substitute for others through head updates) and an "acceleration effect."
- **Method:** theory for two-layer settings with trainable-but-identity-initialized heads; empirical finding that off-diagonal-only trainable heads suffice for competitive representations.
- **Compute:** not stated in abstract (theory + small empirical).
- **Limitations / open problems:** "simple setting" theory (shallow, specific init); explicitly frames non-contrastive stability as an *implicit bias of (stochastic) gradient descent* that "remains little understood" — still the honest summary for deep JEPA predictors.

### Understanding Collapse in Non-Contrastive Siamese Representation Learning (arXiv:2209.15007, 2022-09)
- **Claim:** SimSiam undergoes *partial dimensional collapse* when the model is too small relative to the dataset; a proposed collapse metric forecasts downstream performance without labels.
- **Method:** empirical dissection of BYOL/SimSiam across model/dataset sizes; continual-training regime shown to act as a regularizer (up to +18 pts linear probe, ResNet-18 on ImageNet).
- **Compute:** not stated in abstract (ResNet-18/ImageNet scale).
- **Limitations / open problems:** **directly load-bearing for any ≤30M-param project:** collapse behavior is a function of model-size-to-data ratio, so conclusions from ViT-L JEPA papers need not transfer to tiny encoders. ECCV 2022.

### What shapes the loss landscape of self-supervised learning? (arXiv:2210.00638, 2022-10)
- **Claim:** an analytically tractable SSL loss-landscape theory identifying when complete and dimensional collapse occur, the effect of normalization and bias terms, and conditions under which *dimensional collapse can be beneficial*.
- **Method:** derivation and full analysis of landscapes of linear SSL models; interpretable formulas for collapsed vs non-collapsed minima; studies robustness to data imbalance.
- **Compute:** analytic; experiments small (not stated).
- **Limitations / open problems:** linear theory; the provocative "collapse can be benign" direction (lower-rank solutions as implicit regularization) has not been revisited for JEPA specifically. ICLR 2023.

**Briefly noted (theme 1):** *On Feature Decorrelation in Self-Supervised Learning* (arXiv:2105.00470, 2021-05) — first clean identification of dimensional collapse in non-contrastive frameworks and the decorrelation (covariance-standardizing) remedy, precursor to VICReg-style fixes (ICCV 2021).

---

## 2. VICReg and variance–covariance / spectral theory

The "regularize the embedding statistics" lineage — the direct intellectual ancestor of LeJEPA's SIGReg.

### VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning (arXiv:2105.04906, 2021-05)
- **Claim:** collapse can be excluded *explicitly* — a per-dimension variance floor (hinge) plus off-diagonal covariance penalty plus invariance term matches SOTA without negatives, asymmetry, or EMA.
- **Method:** three-term loss on embeddings of two views; no architectural tricks; the variance term alone also stabilizes other methods when added to them.
- **Compute:** not stated in abstract (ImageNet-scale). 1,618 citations (Semantic Scholar, this session).
- **Limitations / open problems:** second-order statistics only — exactly the gap that SIGReg (2511.08544) and VISReg (2606.02572) later attack: variance+covariance constraints admit degenerate higher-order shapes.

### Contrastive and Non-Contrastive Self-Supervised Learning Recover Global and Local Spectral Embedding Methods (arXiv:2205.11508, 2022-05)
- **Claim:** VICReg, SimCLR, BarlowTwins et al. are eponymous spectral methods (Laplacian eigenmaps, MDS, …); contrastive ↔ global spectral embedding, non-contrastive ↔ local spectral embedding.
- **Method:** closed-form optimal representations and optimal linear-regime network parameters per method; analyzes how the pairwise relation (view graph) determines representations and downstream performance.
- **Compute:** analytic + small verification (not stated).
- **Limitations / open problems:** linear-regime optima; the framework covers invariance-based joint embedding, not JEPA's masked *conditional* prediction — extending the spectral account to predictive objectives is still open (2610.15429 "SpecWM" takes a step for world models). NeurIPS 2022.

### On the duality between contrastive and non-contrastive self-supervised learning (arXiv:2206.02574, 2022-06)
- **Claim:** contrastive and covariance-based non-contrastive criteria are algebraically related and "equivalent under limited assumptions"; performance gaps between families are mostly design/hyperparameter artifacts.
- **Method:** constructs dual criteria pairs; empirically closes the SimCLR–VICReg gap with tuning; challenges the belief that non-contrastive methods need large output dimensions.
- **Compute:** not stated in abstract (ImageNet-scale experiments). 139 citations.
- **Limitations / open problems:** duality shown for *embedding-statistics* losses; whether an analogous duality exists for JEPA-style predictive losses vs contrastive transition losses is open (2608.17542 is an empirical data point). ICLR 2023.

### RankMe: Assessing the downstream performance of pretrained self-supervised representations by their rank (arXiv:2210.02885, 2022-10)
- **Claim:** effective rank (smooth entropy of singular values) is a label-free criterion indicative of downstream quality of joint-embedding representations, usable for hyperparameter selection.
- **Method:** "hundreds of training episodes" across JE-SSL methods; rank-based selection nearly matches label-based selection.
- **Compute:** stated only as "hundreds of training episodes" (ImageNet-scale per episode).
- **Limitations / open problems:** 2026 JEPA work directly undermines rank as a *sufficient* health metric: arXiv:2608.20516 exhibits healthy rank + healthy linear probe with zero retrievable instance information. Rank diagnostics for JEPA need re-validation. ICML 2023.

**Briefly noted (theme 2):** *An Information-Theoretic Perspective on VICReg* (arXiv:2303.00633, 2023-03) — derives information-theoretic quantities for deterministic networks, relates VICReg to mutual-information optimization, gives a generalization bound and derived SSL variants (NeurIPS 2023). *Modulate Your Spectrum in Self-Supervised Learning* (arXiv:2305.16789, 2023-05) — spectral-transformation framework generalizing whitening; INTL provably avoids collapse and pushes spectrum toward equal eigenvalues (ICLR 2024).

---

## 3. JEPA-specific theory, 2023–2025

### Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (arXiv:2301.08243, 2023-01) — I-JEPA
- **Claim:** predicting *representations* of target blocks from a context block (no augmentations, no pixel reconstruction) yields semantic features; masking design — large semantic-scale targets, spatially distributed informative context — is the critical choice.
- **Method:** context encoder + EMA target encoder + narrow ViT predictor conditioned on target positions; multi-block masking.
- **Compute:** **stated in abstract: ViT-H/14 on ImageNet with 16 A100 GPUs in under 72 h** (≈1,150 A100-hours for the headline model). This is the canonical "JEPA at scale" reference point — ~4× the entire 300-GPU-hour budget of this project, on hardware ~10× faster per card than an RTX 3050.
- **Limitations / open problems:** the masking-strategy sensitivity is reported as an empirical fact without theory — a gap later filled by 2609.32481; EMA necessity unexamined (later contested by C-JEPA and the LeJEPA family).

### How JEPA Avoids Noisy Features: The Implicit Bias of Deep Linear Self Distillation Networks (arXiv:2407.03475, 2024-07)
- **Claim:** in deep *linear* models, JEPA-style self-distillation is implicitly biased toward "high-influence" features (large regression coefficients) and learns them faster, whereas MAE-style reconstruction greedily favors high-variance features even when noisy.
- **Method:** analytic training dynamics of deep linear self-distillation vs reconstruction; identifies encoder depth as the source of the bias (effect weakens when the encoder is shallow).
- **Compute:** not stated (analytic + toy experiments).
- **Limitations / open problems:** linear theory, depth-dependence only characterized qualitatively; this is the paper that made "JEPA prefers predictable/influential features" precise — the same property reframed as a *liability* by 2610.13237 (predictability bias) and refined by 2610.27364 (predictive closure). NeurIPS 2024; 41 citations.

### Connecting Joint-Embedding Predictive Architecture with Contrastive Self-supervised Learning (arXiv:2410.19560, 2024-10) — C-JEPA
- **Claim:** two identified weaknesses of I-JEPA — "the inefficacy of Exponential Moving Average (EMA) from I-JEPA in preventing entire collapse and the inadequacy of I-JEPA prediction in accurately learning the mean of patch representations" — are fixed by adding VICReg's variance/covariance/invariance terms.
- **Method:** I-JEPA + VICReg hybrid; empirical and theoretical evaluation of stability; ImageNet-1K pretraining shows faster convergence in linear probe and fine-tuning.
- **Compute:** not stated in abstract (ImageNet-1K pretraining).
- **Limitations / open problems:** first mainstream claim that **EMA alone does not reliably prevent complete collapse in I-JEPA** — a crack in the pre-2026 consensus, two years before the LeJEPA wave made it the default position. NeurIPS 2024; 30 citations.

### Why and How Auxiliary Tasks Improve JEPA Representations (arXiv:2509.12249, 2025-09)
- **Claim:** a "No Unhealthy Representation Collapse" theorem — in deterministic MDPs, if latent-transition consistency loss and an auxiliary regression loss both reach zero, non-equivalent observations (different dynamics or auxiliary value) must get distinct latents.
- **Method:** JEPA with latent dynamics + jointly trained auxiliary regression head; proof that the auxiliary task anchors which distinctions must be preserved; controlled ablations in a counting environment.
- **Compute:** not stated; validation is a toy counting environment (tiny scale — fully reproducible on a laptop GPU).
- **Limitations / open problems:** deterministic MDPs only; zero-loss idealization; which auxiliary functions encode "the right equivalence relations" is left open. One of the few JEPA theorems with *exactly matched* (if small) empirical tests.

### LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics (arXiv:2511.08544, 2025-11)
- **Claim:** (i) the isotropic Gaussian is the optimal embedding distribution for minimizing downstream prediction risk; (ii) SIGReg (Sketched Isotropic Gaussian Regularization — Epps–Pulley tests on random 1-D projections) constrains embeddings to it; (iii) prediction loss + SIGReg = LeJEPA: "heuristics-free, e.g., no stop-gradient, no teacher-student, no hyper-parameter schedulers," one trade-off hyperparameter, linear time/memory, ~50 lines of code.
- **Method:** minimax/bias-variance argument that anisotropy inflates downstream linear-probe risk; sliced distribution tests as the regularizer; validation on "10+ datasets, 60+ architectures" (ResNets, ViTs, ConvNets); ImageNet-1k frozen linear probe 79% with ViT-H/14.
- **Compute:** not stated on the abs page; headline runs are ImageNet-1k ViT-H-scale (far beyond this project), but the method's *memory* story matters at 4 GB: no EMA copy of the encoder, no teacher — roughly halves the resident encoder parameters vs I-JEPA-style training.
- **Limitations / open problems:** optimality proof is for Euclidean embeddings and specific downstream estimator families; within months the uniqueness claim was bounded by geometry (2605.26900, 2609.21656) and the "prevents collapse" claim was shown not to control conditional/centroid degeneracies in language (2607.23531). 328 citations in ~12 months (Semantic Scholar, this session) — the anchor paper of 2026 JEPA theory.

**Briefly noted (theme 3):** *KerJEPA: Kernel Discrepancies for Euclidean Self-Supervised Learning* (arXiv:2512.19605, 2025-12) — generalizes SIGReg to a family of kernel-MMD regularizers (SIGReg ≈ sliced Gaussian-kernel MMD with Gaussian prior); closed-form high-dimensional limits of sliced discrepancies; claims improved stability and design flexibility.

---

## 4. The post-LeJEPA wave (2026): geometry, identifiability, and the limits of distribution matching

This is where the 2026 theory action is. Three threads: (a) *identifiability* — what distribution matching provably recovers; (b) *geometry* — when the isotropic Gaussian target is wrong; (c) *EMA-free training at scale* — empirical demolition of the "heuristics are necessary" view.

### LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels (arXiv:2603.19312, 2026-03)
- **Claim:** "the first JEPA that trains stably end-to-end from raw pixels using only two loss terms" — next-embedding prediction + Gaussian-distribution regularizer; no EMA, no pre-trained encoder, no auxiliary supervision; six tunable loss hyperparameters reduced to one.
- **Method:** SIGReg-style regularized latent world model; planning benchmarks on 2D/3D control; probing shows physical structure; surprise detection of implausible events.
- **Compute:** **stated: ~15M parameters, trainable on a single GPU in a few hours**; plans up to 48× faster than foundation-model world models. (Maes, Le Lidec, Scieur, LeCun et al.)
- **Limitations / open problems:** control-suite scale; several October 2026 papers found concrete representational gaps in LeWM checkpoints (velocity blind spot 2610.04585, adversarial latent spoofing 2611.00427). **The single most directly reproducible "serious" baseline for a 4 GB project in this slice.**

### When Does LeJEPA Learn a World Model? (arXiv:2605.26379, 2026-05)
- **Claim:** LeJEPA (alignment + Gaussian regularization) achieves *linear identifiability* — linearly recovers the world's true latent variables from nonlinear observations — in worlds with stationary additive-noise latent transitions; and **the Gaussian is the unique latent distribution for which this holds**.
- **Method:** spectral decomposition showing alignment strictly penalizes each degree of nonlinearity, making the linear map optimal; converse rules out non-Gaussian alternatives; approximate-identifiability bound with graceful degradation; shows orthogonal identifiability enables optimal latent-space planning. Experiments from 2-D toys to 1024-dim latents and pixel-based robotic control.
- **Compute:** not stated; experimental scale is synthetic/control (small — replicable at tiny scale).
- **Limitations / open problems:** stationary, additive-noise transition class; "Klindt et al." is the hinge the geometric counter-papers (2609.21656) swing on. (Klindt, LeCun, Balestriero.) First identifiability theorem for JEPAs.

### Beyond Gaussian Worlds: Latent Geometry Matters for JEPAs (arXiv:2609.21656, 2026-09)
- **Claim:** Gaussian uniqueness is *not* universal: for latents on embedded Riemannian manifolds, other distributions are linearly recoverable — e.g., uniform-on-sphere latents matched to a spherical target recover the state up to orthogonal transformation, with a strictly tighter approximate-recovery bound than the Gaussian case.
- **Method:** extends Klindt et al.'s analysis to manifold-supported latents; derives conditions on latent geometry and positive-pair dynamics for linear recovery; experiments on Gaussian, spherical, toroidal synthetic latent spaces.
- **Compute:** not stated; synthetic-manifold experiments (tiny scale).
- **Limitations / open problems:** choosing the matching target requires knowing the latent geometry — the open "which target for *my* data?" problem, also raised by SPHERE-JEPA and HamJEPA (below).

### VISReg: Variance-Invariance-Sketching Regularization for JEPA training (arXiv:2606.02572, 2026-06)
- **Claim:** VICReg's covariance term enforces only second-order shape; SIGReg enforces full shape but "lack[s] flexibility and suffer[s] from vanishing gradients under collapse"; replacing covariance with a Sliced-Wasserstein sketching term (keeping a variance term for scale) gets both robust gradients and full distributional control.
- **Method:** decouples scale (variance term) from shape (sliced-Wasserstein sketch); linear scaling; tested on low-quality, long-tailed and low-rank data regimes; ImageNet-1K and ImageNet-22K pretraining with SOTA OOD claims.
- **Compute:** not stated in abstract (ImageNet-22K scale for headline results).
- **Limitations / open problems:** the "vanishing gradient under collapse" critique of SIGReg is a concrete, testable training-dynamics claim — apparently untested at small scale by anyone yet. (Wu, Balestriero, Levine.)

### LeVJEPA: Efficient & Scalable Video Pretraining without the Heuristics (arXiv:2608.27395, 2026-08)
- **Claim:** first video encoder under LeJEPA's collapse-free objective — no EMA target, no stop-gradient, no capacity-limited predictor, no pixel reconstruction; "at matched epochs on identical data, LeVJEPA matches or surpasses V-JEPA 2 across ViT-S/B/L at **5.6 to 20.8× less pretraining compute**."
- **Method:** single encoder + projector; invariance loss over global/local clip views + SIGReg; uniform random token dropping makes cost scale with observed tokens and *improves* accuracy.
- **Compute:** stated relatively (5.6–20.8× less than V-JEPA 2 at matched epochs); absolute numbers not in abstract.
- **Limitations / open problems:** if EMA/predictor asymmetry can be dropped in *video* JEPA at a compute discount, the "why did EMA appear necessary for five years?" question becomes a first-class open problem (the drive-vs-decay phase picture, below, is the beginning of an answer).

### No Gaussian Required: Contrastive Inverse Dynamics for JEPA World Models (arXiv:2608.17542, 2026-08)
- **Claim:** anti-collapse pressure can come from *transition data* instead of a prescribed latent distribution: a training-only inverse-dynamics head with Action-NCE (identify which action produced a latent transition — "a discrimination task that a collapsed encoder provably fails") matches SIGReg on average and beats it where prescribed geometry becomes a bottleneck (multi-object OGBench Visual Scene).
- **Method:** keep LeWM's forward prediction; add contrastive inverse-dynamics branch, discard it after training; test-time compute identical to LeWM.
- **Compute:** not stated in abstract; four standard pixel-control tasks (small scale).
- **Limitations / open problems:** needs actions (world-model setting only); positions "prescriptive" (SIGReg) vs "data-driven" (contrastive transitions) anti-collapse as an open empirical trade-off.

### $λ$-JEPA: Spectral Anti-Collapse Regularization for Self-Supervised Learning (arXiv:2609.35288, 2026-09)
- **Claim:** regularizing *after a projector* does not prevent dimensional collapse in the *backbone* (low effective rank persists); SACReg, a spectral regularizer enforcing "λ-balance" (relative scale of weight matrices across layers) on the backbone, provably prevents collapse in a two-layer linear network and empirically raises backbone rank in real architectures.
- **Method:** theory in two-layer linear nets (λ-balance ⇒ no collapse; SACReg ⇒ λ-balance); applied to JEPA as λ-JEPA; beats LeJEPA and VISReg on ImageNet-1k and 8-dataset transfer; beats LeVJEPA and V-JEPA 2 on SSv2/K-400.
- **Compute:** not stated in abstract (ImageNet-1k + video-scale).
- **Limitations / open problems:** the projector/backbone mismatch result quietly undercuts *every* method that regularizes post-projector embeddings — including LeJEPA-style setups with projectors; weight-space (rather than embedding-space) anti-collapse is a fresh, cheaply testable direction.

### The JEPA Paradox in Language: The Geometry of Linguistic Alternatives (arXiv:2607.23531, 2026-07)
- **Claim:** deterministic latent prediction needs *conditional concentration* (target representation near a single point given context); masked text violates it (multiple valid completions with no coherent center), producing "centroid degeneracy and collapse pressure" — and notably, **EMA imposes no constraint on the variance or covariance of the representation distribution**.
- **Method:** formalizes predictability / non-collapse / low-conditional-variance conditions; matched I-JEPA vs T-JEPA experiments showing the predicted failure sequence (MI saturation → target-variance rise → instability → effective-rank degeneration → cosine collapse), consistent across 5 seeds.
- **Compute:** not stated in abstract; matched medium-scale pretraining runs.
- **Limitations / open problems:** authors note results "do not rule out predictive learning for language"; the conditional-variance condition is exactly the "predictability bias" (2610.13237) seen from the other side.

**Briefly noted (theme 4):** *SPHERE-JEPA* (arXiv:2605.26900, 2026-05) — extends LeJEPA's minimax analysis to manifolds: uniform-on-sphere is optimal for k-NN and for kernel ridge regression with dot-product kernels; Gaussian embeddings bias k-NN via anisotropic neighborhoods. *Beyond Isotropy in JEPAs: Hamiltonian Geometry and Symplectic Prediction* (arXiv:2605.20107, 2026-05) — for a known downstream geometry H the optimal covariance is ∝H⁻¹ ("price of isotropy" in closed form); with unknown geometry **no fixed marginal target is canonical**; proposes putting structure in the cross-view coupling (HamJEPA). *UR-JEPA* (arXiv:2606.01443, 2026-05) — replaces the Gaussian target with uniformly rectifiable measures to respect the manifold hypothesis; small gains over LeJEPA on Inet10 with lower seed variance. *Var-JEPA* (arXiv:2603.20111, 2026-03) — JEPA as a deterministic specialization of variational inference in coupled latent-variable models; a single ELBO removes ad-hoc anti-collapse terms (tabular instantiation). *The SIGReg Objective as Variational Free Energy* (arXiv:2607.13612, 2026-07) — ranks VICReg/LogDet/PairDist/SIGReg by whether their entropy estimators preserve an active-inference surprise bound; only SIGReg closes the gap exactly. *LocaLeJEPA* (arXiv:2610.28458, 2026-10) — manifold-theoretic reformulation of LeJEPA's entropy-maximization; locally-Euclidean regularizer outperforms LeJEPA with hyperbolic/equivariant and ordinary ViT backbones on ImageNet-1K.

---

## 5. Training dynamics and failure diagnosis in JEPA (2025–2026)

### Drive vs. Decay: On the Training Dynamics of Joint-Embedding Predictive Architectures (arXiv:2610.02344, 2026-10)
- **Claim:** an early-training stability theory unifying the collapse heuristics: linearizing the coupled JEPA gradient flow around the trivial fixed point yields per-mode stability ratios μᵢ = γᵢ/σᵢ (driving force vs decay); the count of unstable modes tracks the emergent representation rank, and **predictor scaling, masking ratio, and EMA are all mechanisms for shifting μ**.
- **Method:** linearized coupled dynamics with approximate spectral decoupling; μ factorizes into data-side × predictor-side terms; predicts a phase boundary **confirmed across 800+ Tabular-JEPA configurations**; introduces ResidualPred (identity-biased attention predictor) improving effective rank and accuracy on tabular benchmarks and I-JEPA on CIFAR-10/100, STL-10, ImageNet.
- **Compute (fetched ar5iv page):** **all experiments on a single NVIDIA A100 40 GB** (per-experiment GPU-hours listed in the paper); vision runs use ViT-S/4 on CIFAR-10/100, ViT-S/8 on STL-10, ViT-S/16 on ImageNet — i.e., the empirical program is already laptop-adjacent in design, just run on a faster card.
- **Limitations / open problems:** early-training/linearized analysis only — says nothing about late-phase dynamics, EMA schedules over full training, or nonlinear feature competition; spectral decoupling is approximate. **The closest existing paper to a "JEPA training dynamics at small scale" program and the most natural launch point for this project.**

### JEPA Learns What the Mask Leaves Unrecoverable (arXiv:2609.32481, 2026-09)
- **Claim:** a measurement-theoretic account of masking: a mask is a linear measurement; wavelet atoms supported inside the hidden region are in its null space; targets recoverable by a low-level prior admit a shortcut "the moving-average target encoder can make self-consistent" — what drives learning is the **coarse-scale content the mask leaves unrecoverable**.
- **Method:** pre-training-time scoring of mask recoverability; **151 pre-training runs on ImageNet-100** testing distinctive predictions: strip masks match block masks in area/contiguity yet are recoverable → 40.3% vs 64.3% linear top-1; within a geometry family, least-unrecoverable placements lose 6.5 pts; pixel targets span 7 pts where latent targets span 25; **with a frozen target encoder the random-vs-block gap collapses from 19 pts to 1.5 pts.**
- **Compute:** 151 runs on ImageNet-100 ("same kind of GPU" held fixed; model/hours not stated in abstract).
- **Limitations / open problems:** wavelet/linear-measurement model of images; the frozen-target result entangles masking theory with EMA dynamics in a way nobody has yet unpicked — a sharp, cheap open experiment.

### When Graph-JEPA Learns the Wrong Thing: Diagnosing and Repairing Category-Conditional Collapse (arXiv:2608.20516, 2026-08)
- **Claim:** linear probe accuracy 0.871 **and** healthy effective rank (18–47) can coexist with **zero retrievable instance information** (0.00 of 14.4 bits, MRR at chance); the degenerate solution "is a global minimum of the coupled predictor/EMA-target objective, present already at init."
- **Method:** Graph-JEPA on a 57,903-article scientific-reasoning graph; variance-allocation forensics (trained latents put 99.61% of variance on aspect identity, 0.39% on subgraph identity); upper-bound controls isolate the objective as the cause; a repaired configuration recovers 14.377 of 14.379 bits.
- **Compute:** not stated (graph-scale; small by vision standards).
- **Limitations / open problems:** authors note the repair "licenses nothing about reasoning" (target was reducible); the meta-lesson — **standard JEPA health metrics (probe + rank) are jointly insufficient** — generalizes and begs for better diagnostics.

### A Lightweight Library for Energy-Based Joint-Embedding Predictive Architectures (arXiv:2602.03604, 2026-02) — EB-JEPA
- **Claim:** modular open-source JEPA implementations (image → video → action-conditioned world models) where "each example is designed for single-GPU training within a few hours"; CIFAR-10 probing reaches 91%; Two Rooms planning success 97%; "comprehensive ablations reveal the critical importance of each regularization component for preventing representation collapse."
- **Method:** swappable encoder/predictor/loss modules; CIFAR-10 JEPA component ablations; Moving-MNIST multi-step prediction; action-conditioned planning.
- **Compute:** **stated: single GPU, a few hours per example.** (Rabbat, LeCun, Bar — Meta FAIR/NYU; ICLR 2026 world-models workshop; code: facebookresearch/eb_jepa.)
- **Limitations / open problems:** educational scale by design, not SOTA; which exact regularization choices transfer upward is open — but as a *platform* it is precisely the 4 GB-VRAM operating point.

**Briefly noted (theme 5):** *MotionJEPA/DISReg* (arXiv:2609.23881, 2026-09) — JEPA's slow-feature bias causes *temporal* feature collapse; a difference-image-embedding regularizer restores dynamic features without pixel loss. *On the Role of the Projector in Contrastive SSL* (arXiv:2609.26334, 2026-09) — rank reduction concentrates in the projector's last layer; last-layer-only weight regularization beats whole-network WeRank. *The Geometry of Projection Heads* (arXiv:2605.17180, 2026-05) — heads as trainable Riemannian metrics; smooth nonlinear heads make collapsed equilibria unstable (negative Hessian eigenvalues), linear/ReLU heads rely on discrete-time dynamics and BatchNorm. *AdaDim* (arXiv:2505.12576, 2025-05) — best SSL models balance dimensionality H(R) against projector information I(R;Z) rather than maximizing either; adaptive weighting exploits this dynamic. *A Theoretical Framework for Masked Pretraining* (arXiv:2609.06460, 2026-09) — masking implicitly creates positive pairs (MPT ↔ contrastive connection); proves MPT inherits dimensional collapse and proposes a uniformity fix with downstream guarantees. *Mask-Aware Execution for Efficient JEPA Training* (arXiv:2609.22674, 2026-09) — systems-level restructuring (shared context execution, sparse target encoding) gives up to 1.7× end-to-end JEPA training speedup without changing the objective — free compute for a fixed budget.

---

## 6. What JEPA encodes: feature selection, biases, and blind spots

### Predictive Closure: A Set-Level Characterization of JEPA's Feature Selection (arXiv:2610.27364, 2026-10)
- **Claim:** JEPA's feature selection depends on properties of feature *sets*, not individual predictability: an individually unpredictable feature (a traffic light) is retained if it helps predict other features — "predictive closure" supersedes the older "JEPA keeps predictable features" account.
- **Method:** reformulation of the JEPA objective at the level of feature sets; controlled experiments showing unpredictable features become better represented when they predict others, and that editing one feature's predictive relations changes how well *other* features are encoded.
- **Compute:** not stated (controlled synthetic experiments; small).
- **Limitations / open problems:** controlled-environment validation only; connecting predictive closure to real-image feature inventories is open. Directly refines 2407.03475's "high-influence features" picture.

### The Predictability Bias of Joint-Embedding Predictive Learning in Medical Imaging (arXiv:2610.13237, 2026-10)
- **Claim:** point prediction of teacher representations "cannot reproduce variation that the context does not resolve" (predictability bias); in CT, predictable anatomy survives the predictive pathway (Skill 0.921→0.873) while sporadic pathology is attenuated (0.388→0.271) and dragged 34.7% toward matched controls.
- **Method:** TAP-JEPA (ViT-B/3D) trained on 113,611 CT volumes, competitive with SOTA encoders; then a replay audit of the exact masking/teacher/predictor computations used in training.
- **Compute:** ViT-B/3D on 113k CT volumes (large; hours not stated).
- **Limitations / open problems:** the clearest *domain-level* evidence that JEPA's bias toward predictable content is a real liability when rare unpredictable content carries the signal — exactly the failure mode 2607.23531 formalizes for language and 2610.27364 argues is set-dependent.

### Proving and Improving the Platonic Representation Hypothesis with JEPAs (arXiv:2610.39302, 2026-10)
- **Claim:** a *Platonic Representation Theorem*: JEPAs trained separately on any number of modalities learn the same representation up to one rotation, given "good views" (two observations of one scene) and bounded misalignment; **next-token prediction is a JEPA with bad views**, explaining why LLMs align with vision only at scale.
- **Method:** proof + validation from 145k captions to 940M web-image texts; an alignment scaling law predicting unseen runs within seed noise; good views need **42× fewer samples** than next-token prediction for equal alignment; a 109M-param text JEPA aligns with DINOv2/CLIP image encoders better than every LM tested up to 72B.
- **Compute:** headline experiments at web scale (not stated in hours); the theorem itself is scale-free.
- **Limitations / open problems:** requires paired "good views" across modalities; what happens between good and bad views (partial-view quality) is a continuum the theory only brackets. (Balestriero & LeCun.)

### Frozen in a Frame: The Velocity Blind Spot in JEPA World Models (arXiv:2610.04585, 2026-10)
- **Claim:** a structural representational gap: single-frame JEPA world models *cannot* encode velocity (renderers draw from configuration alone) — confirmed on official LeWM checkpoints: linear velocity probes at/below chance while position probes reach R²≈0.95.
- **Method:** RateIdent three-stage diagnostic; TI-JEPA fix (explicit pose code + finite-difference motion code, predicted jointly); seed-robust planning gains (55% lower final distance on Pendulum, p=3.2×10⁻¹⁰; 64% on CartPole) at **official ViT-Tiny + AdaLN-transformer scale**, plus from-scratch dm_control Reacher training.
- **Compute:** not stated in hours, but the working scale (ViT-Tiny, classic-control environments) is *exactly* 4 GB-VRAM territory.
- **Limitations / open problems:** fix is architectural (hand-split codes); learning *what* temporal state to keep without hand-design circles back to MotionJEPA/DISReg and remains open.

**Briefly noted (theme 6):** *I Act Therefore I Am* (arXiv:2609.31161, 2026-09) — identifiability conditions under which action-conditioned JEPA objectives recover latent causal states (up to componentwise invertible transforms + permutation); the key requirement is sufficient action-induced variation in transitions; complements 2605.26379 for the action-conditioned case.

---

## Open problems in this slice

- **Why did EMA appear necessary for five years, and when is it actually needed?** C-JEPA (2410.19560) says EMA doesn't reliably prevent complete collapse; the LeJEPA family (2511.08544, 2603.19312, 2608.27395) removes it entirely at *less* compute; Drive-vs-Decay (2610.02344) recasts EMA as one of several equivalent knobs on an early-training stability ratio μ. No one has mapped the (architecture, data, scale) region where EMA+predictor succeeds vs where it genuinely fails.
- **Late-training dynamics are uncharted.** The only quantitative JEPA dynamics theory (2610.02344) is a linearization around the trivial fixed point, validated early in training; feature competition, rank growth saturation, and EMA-schedule effects over full runs have no theory (the related ICLR 2026 paper "Understanding Early Collapse in Predictive World-Model Pretraining" — no arXiv version found via API as of 2026-11-08 — also only covers the early phase).
- **What is the right target distribution?** Isotropic-Gaussian optimality (2511.08544, unique per 2605.26379) holds under Euclidean, additive-noise assumptions; spheres/tori admit other optima (2609.21656, 2605.26900); with unknown downstream geometry *no fixed target is canonical* (2605.20107). Selecting or learning the matching target from data is open.
- **Distribution matching ≠ healthy conditional structure.** SIGReg constrains the marginal; it leaves conditional variance / centroid degeneracy (2607.23531) and predictability bias against rare informative features (2610.13237) untouched. Open: regularizers or probabilistic predictors (cf. 2603.20111) that control the *conditional* target distribution.
- **Health metrics for JEPA are jointly insufficient.** Linear probe + effective rank can both read healthy with zero instance information retained (2608.20516), and RankMe-style rank selection (2210.02885) was never re-validated for predictive objectives. A trustworthy, label-free JEPA diagnostic suite is missing.
- **Masking theory is half-built.** The unrecoverability account (2609.32481) predicts mask quality before training, but its frozen-target experiment shows mask geometry acts *through* EMA target dynamics — the interaction is unexplained. Principled mask design beyond block heuristics (and beyond images: 2609.06460 for MPT) is open.
- **Predictor theory hasn't caught up with JEPA.** Eigenspace alignment (2102.06810) and substitution/acceleration effects (2205.06226) were derived for unconditional linear predictors; JEPA's mask/action-conditioned predictors have only the early-phase treatment of 2610.02344 (and its ResidualPred suggestion). The depth/capacity/conditioning trade-off of the predictor is unresolved.
- **Slow-feature bias vs dynamics.** JEPA suppresses fast features (2609.23881) up to total velocity blindness in single-frame world models (2610.04585); existing fixes are hand-designed. A principled objective that retains task-relevant dynamic information without labels is open.
- **Backbone vs projector collapse.** Post-projector regularization need not prevent backbone dimensional collapse (2609.35288); last-layer rank dynamics dominate (2609.26334). Where anti-collapse pressure should be applied (embeddings, weights, which layer) is newly open.
- **Theory-experiment matching remains thin at the top.** The best-tested predictions are: the phase boundary (800+ configs, single A100 — 2610.02344), mask-recoverability (151 ImageNet-100 runs — 2609.32481), identifiability (synthetic → 1024-dim + robot control — 2605.26379), alignment scaling law (web scale — 2610.39302), and the No-Unhealthy-Collapse theorem (toy counting env — 2509.12249). Most other theorems (linear networks, two-layer results) have never been tested beyond toy or CIFAR scale.

## Relevance to a 4GB-VRAM project

- **The field's own benchmark scale moved down to ours.** Drive-vs-Decay ran *everything* on one A100-40GB with ViT-S/4 on CIFAR-10/100 and ViT-S/8 on STL-10 (2610.02344); EB-JEPA (2602.03604) is explicitly single-GPU/few-hours with CIFAR-10 ablations; LeWM (2603.19312) is ~15M params, single GPU, few hours. Training-dynamics work at RTX-3050 scale is not a compromise — it is the current methodology of the best papers in this slice.
- **EMA-free objectives halve memory.** constraints.md budgets 2× encoder params for the EMA copy; LeJEPA/SIGReg-style training (2511.08544; ~50 lines) needs no target network, freeing VRAM for batch size or a deeper predictor. λ-JEPA's weight-space SACReg (2609.35288) is similarly cheap.
- **Cheap, falsifiable, untested predictions abound** — ideal for the "science over scale" lane with ≥3 seeds:
  - VISReg's claim that SIGReg has *vanishing gradients under collapse* (2606.02572): measurable in hours on CIFAR with deliberately collapsed inits.
  - The frozen-target × mask-geometry interaction (2609.32481): their key control (19 pts → 1.5 pts) begs a systematic small-scale study; mask recoverability scores are computable pre-training on CPU.
  - The μ = γ/σ phase boundary (2610.02344) on *image* JEPA at ViT-Tiny scale, and whether ResidualPred's gains survive at 4 GB.
  - Geometry-matched targets (2609.21656, 2605.26900): synthetic manifold worlds (sphere/torus latents) cost minutes per run and could extend the Gaussian-vs-spherical recovery experiments to new geometries or noise models.
  - Health-metric failure (2608.20516): construct a small vision/graph JEPA where probe+rank read healthy but retrieval fails; propose and validate a better diagnostic (candidate: variance-allocation forensics at CIFAR scale).
- **Model-size-dependent collapse is OUR regime.** 2209.15007 showed SimSiam's partial dimensional collapse depends on model-size/dataset-size ratio; nobody has produced the analogous map for JEPA at ≤30M params. That map is itself a publishable, budget-sized contribution and de-risks every other experiment in the project.
- **Datasets line up with constraints.md's feasible zone:** CIFAR-10/100 and STL-10 are already the standard small-scale JEPA benchmarks in this slice (2610.02344, 2602.03604); counting/gridworld environments (2509.12249), Moving-MNIST (2602.03604) and classic control (2610.04585, at ViT-Tiny) are all CPU-cheap on 20 cores.
- **What to avoid:** reproducing LeJEPA/λ-JEPA/VISReg headline numbers (ImageNet-1k/22k, ViT-H) or anything video-scale (LeVJEPA, V-JEPA 2) — compare only at our scale or via their published numbers, clearly framed. I-JEPA's own headline run (16 A100 × <72 h, 2301.08243) is ~4× our entire budget.
- **Baseline code exists and is free:** `facebookresearch/eb_jepa` (2602.03604), `jose-melo/drive-vs-decay` (2610.02344), `berkerdemirel/lambda-jepa` (2609.35288), `klindtlab/lejepa-identifiability` (2605.26379).
