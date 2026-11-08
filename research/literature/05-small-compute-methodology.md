# 05 — Small-Compute Research Methodology: what makes tiny-scale ML papers credible and cited

**Slice:** scaling-down studies, CIFAR/STL-scale SSL benchmarks and speedruns, "science of deep learning" work on small models, reproducibility studies, and SSL-at-small-scale literature — mined for the framing, rigor norms, and pitfalls a credible 4GB-VRAM paper must get right.

**Sourcing:** every arXiv ID below was returned by the arXiv Atom API or a fetched arXiv/ar5iv page during this session (2026-11-08). Full-text (ar5iv) was fetched only for arXiv:2303.01986 and arXiv:2511.08544. Semantic Scholar citation counts could not be retrieved (keyless endpoint returned HTTP 429 on four attempts across ~20 minutes), so citedness is evidenced qualitatively — e.g., by the volume of follow-up work that surfaced in the same searches — not by numbers.

**The one-paragraph takeaway.** The credible small-compute paper has a stable recipe, visible across two decades of this literature: (1) *fix the budget explicitly and make the budget part of the research question* (Cramming, BabyLM, speedruns); (2) *choose a testbed where your compute is enough to be exhaustive* — many seeds, full ablation grids, tuned baselines — rather than a testbed where you are a worse-funded imitation of a big lab (MNIST-1D, Revisiting Rainbow); (3) *obey the variance/tuning rigor norms* that reality-check papers keep catching violations of (Accounting for Variance, Metric Learning Reality Check, optimizer-benchmark papers); and (4) *ship an artifact* — a library, a leaderboard, a dataset, a protocol — because in this genre the artifact, not the headline number, is what gets cited (solo-learn, airbench, EB-JEPA, AlgoPerf). The 2025–2026 literature adds a fifth element: measurement-validity auditing — checking that your metric, read at the time you read it, measures what you claim (At-Grok, the LeWorldModel reproduction).

---

## Theme 1 — Scaling-down testbeds and the speedrun genre

The oldest and most successful framing: make the benchmark small enough that experiments become cheap, then show the small benchmark preserves the phenomena of interest. The speedrun variant inverts it: fix the target metric and compete on time, which turns training efficiency itself into an accumulating, community-verified science. This lineage has real credibility: the Muon optimizer came out of CIFAR/NanoGPT speedruns and was later scaled to a 16B-parameter MoE trained on 5.7T tokens (arXiv:2502.16982, "Muon is Scalable for LLM Training", 2025-02), and speedrun-era records are still the benchmark harness for new optimizer papers (e.g., Turbo-Muon, arXiv:2512.04632, 2025-12).

### A Downsampled Variant of ImageNet as an Alternative to the CIFAR datasets (arXiv:1707.08819, 2017-07)
- **Claim:** ImageNet32/64/16 keep all 1000 classes and 1.28M images of ImageNet at tiny resolution, making full-dataset experiments dramatically cheaper while preserving hyperparameter characteristics.
- **Method:** Chrabaszcz et al. downsample ImageNet to 32×32 / 64×64 / 16×16 and show empirically that optimal-hyperparameter structure is similar to full ImageNet, positioning the datasets for algorithm design, architecture search, and tuning studies.
- **Compute used:** not stated precisely; the point is that runs are "dramatically faster" than full ImageNet.
- **Limitations / open problems:** similarity of hyperparameter landscape is shown empirically, not guaranteed for new method families; low resolution removes phenomena that depend on fine detail. (Our constraints.md already names ImageNet-32/64 as feasible — this is the paper that legitimizes it as *more* than CIFAR.)

### Scaling Down Deep Learning with MNIST-1D (arXiv:2011.14439, 2020-11)
- **Claim:** a procedurally generated, 40-dimensional, 4000-example benchmark suffices to study inductive biases, lottery tickets, double descent, metalearning, and even SSL regularization phenomena — "cutting-edge research on a low budget."
- **Method:** construct a minimal task that still *differentiates* architectures (CNN vs MLP vs linear), then demonstrate a battery of known deep-learning phenomena reproduce on it in minutes on GPU or CPU.
- **Compute used:** minutes per experiment on one GPU, often CPU-only.
- **Limitations / open problems:** the paper's own framing question — "how much of this research really needs to occur at scale?" — is answered by demonstration, not by a transfer guarantee; findings must be re-checked where scale matters. The abstract explicitly lists SSL ("guillotine regularization") among supported experiments, so a JEPA-collapse study on an MNIST-1D-like testbed has precedent.

### 94% on CIFAR-10 in 3.29 Seconds on a Single GPU (arXiv:2404.00498, 2024-03)
- **Claim:** CIFAR-10 training can be made so fast (94% in 3.29 s, 96% in 46.3 s on one A100) that experiment cost stops being a constraint on research iteration.
- **Method:** Keller Jordan's airbench: an engineered training stack (including a derandomized horizontal-flip augmentation shown to strictly beat random flipping) released as a reusable tool.
- **Compute used:** single A100; seconds per run.
- **Limitations / open problems:** a supervised-classification harness only; the abstract claims the derandomized-flipping result generally but validates on CIFAR-scale. No SSL/JEPA equivalent of airbench exists — an open artifact niche.

### Cramming: Training a Language Model on a Single GPU in One Day (arXiv:2212.14034, 2022-12)
- **Claim:** with one consumer GPU for one day, a from-scratch masked LM can get close to BERT; more importantly, *performance under a fixed tiny budget follows the same scaling laws observed at large compute*, which makes the fixed-budget setting a legitimate laboratory.
- **Method:** fix the budget, re-analyze "nearly all components of the pretraining pipeline," categorize which published improvements actually help in the constrained regime and which do not.
- **Compute used:** 1 consumer GPU × 24 h per headline run.
- **Limitations / open problems:** the paper reports that "scaling down is hard" — many celebrated modifications don't help at small budgets — leaving open *which* modifications are budget-robust in other domains (vision SSL included). Companion recipe at slightly larger budget: "How to Train BERT with an Academic Budget" (arXiv:2104.07705, 2021-04; 24 h on a single low-end 8-GPU server).

### The Automated LLM Speedrunning Benchmark: Reproducing NanoGPT Improvements (arXiv:2506.22419, 2025-06)
- **Claim:** the community-run NanoGPT speedrun (19 successive records of training GPT-2 faster) is itself a scientific corpus — here reused to show that frontier LLM agents *fail to reimplement already-known innovations* even with detailed hints.
- **Method:** each task gives an agent the previous record's training script plus optional hints (pseudocode → paper-style description); success is reproducing the next record's speedup. Records "execute quickly by design," keeping evaluation cheap.
- **Compute used:** per-record training is minutes-scale by construction; total agent-evaluation budget not stated in the abstract.
- **Limitations / open problems:** explicitly "a necessary (but not sufficient) skill" measure for autonomous research agents. The follow-on "Progress over Points" (arXiv:2512.11183, 2025-12) reframes the same speedrun as a *progress-oriented benchmark* — standardized data slice, reference harness, telemetry, anti-gaming checks — and in doing so set a new human-relevant record; it argues benchmarks should be environments "whose objectives are themselves the core targets of scientific progress."
- **Why it matters here:** both papers institutionalize the norm that a tiny, fast, fully instrumented training harness is a *publication-grade scientific object*.

### Speedrunning Tabular Foundation Model Pretraining (arXiv:2606.03681, 2026-06)
- **Claim:** the speedrun format transplants cleanly to a new domain: a community speedrun on nanoTabPFN reached the fixed ROC-AUC target in 0.92 min — an 81× speedup over the 74-min baseline with 22× fewer synthetic datasets.
- **Method:** single-file training script, fixed downstream target on subsampled TabArena, one NVIDIA L40S, open leaderboard with verification; contributors "add, verify, and stack" improvements.
- **Compute used:** one L40S GPU; ≤ 75 min per entry, record < 1 min.
- **Limitations / open problems:** the fixed target is one metric on one subsampled benchmark; stacked speedups may overfit the target. The transferable insight is the *protocol*: single-file script + fixed target + fixed GPU + public verification is now a recognized way to accumulate community results — no SSL/JEPA instance of it exists yet.

---

## Theme 2 — Does small-scale predict large-scale? (the transfer question)

The methodological core question for any scaled-down study. The honest answer from this literature: *sometimes, and you must argue it per-axis* — hyperparameters under µP-style parametrization transfer well; data-choice effects correlate strongly across scale; architecture/configuration rankings at very short budgets are the least trustworthy.

### Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer (arXiv:2203.03466, 2022-03)
- **Claim:** under Maximal Update Parametrization (µP), many optimal hyperparameters are stable across model width, so you can tune a small proxy and zero-shot transfer ("µTransfer") to a large model.
- **Method:** theory-derived parametrization plus verification on Transformers and ResNets: HPs tuned on a 13M-param proxy outperformed published BERT-large (350M); tuned on 40M, outperformed published 6.7B GPT-3 at 7% of pretraining cost for tuning.
- **Compute used:** tuning cost ≈ one BERT-large pretraining in the BERT experiment; proxies of 13M/40M params.
- **Limitations / open problems:** transfer is proven for width-like scaling axes under the right parametrization; depth, data scale, and objective changes are weaker ground. For us the usable norm is: *state the parametrization and which axis your conclusions are supposed to transfer along*.

### Small-to-Large Generalization: Data Influences Models Consistently Across Scale (arXiv:2505.16260, 2025-05)
- **Claim:** small- and large-scale LM predictions "(generally) do highly correlate across choice of training data" — small proxies are a legitimate instrument for data-attribution and dataset-selection decisions.
- **Method:** measure agreement of data-distribution effects between proxy and target scales, then characterize how proxy scale affects downstream applications (attribution, selection).
- **Compute used:** not stated in the abstract.
- **Limitations / open problems:** the hedge "(generally)" is the open problem — the paper characterizes where correlation degrades; data effects ≠ architecture effects, which remain the riskier extrapolation.

### Small Experiments, Cheaper Decisions: A Case Study in Staged Promotion for Micro-Pretraining (arXiv:2606.11387, 2026-06)
- **Claim:** short pretraining screens "can also over-promote configurations that only look strong at tiny budgets"; an auditable staged-promotion protocol (2 min → 5 → 10 → 60 min → 12 h, with promotion rules frozen in advance) bounds that risk and the total cost.
- **Method:** 12 prior-screened configs run on two heterogeneous hosts (A100 / L40S); early rankings are shown to be host-sensitive and the eventual 12-h winner was *not* the mean-best at the replicated 10-min gate; near-equivalence rules (e.g., 0.010 val-bpb) are frozen before continuation.
- **Compute used:** stated precisely — 169.2 training GPU-hours total including screens; executed 12-h branch 144 GPU-hours; counterfactual "continue everything" budgets 192–432 GPU-hours.
- **Limitations / open problems:** the author is unusually explicit: "a bounded cost-allocation finding, not a claim of global optimality." Methodologically a model paper for us: pre-registered promotion rules + exact GPU-hour accounting is exactly what a 300-GPU-hour ablation program needs. Industrial corroboration that small proxies can rank hypotheses at 79–88% compute reduction: "Predictable Scaling" (arXiv:2610.23453, 2026-10).

---

## Theme 3 — SSL and JEPA at small data/model scale

Directly load-bearing for this project. The through-line from 2019 to 2026: most "SSL needs web-scale data, huge batches, heavy augmentation" beliefs are artifacts of under-explored configuration space, and the JEPA line has been deliberately moving down-scale since late 2025.

### Are Large-scale Datasets Necessary for Self-Supervised Pre-training? (arXiv:2112.10740, 2021-12)
- **Claim:** pretraining only on the (small) target-task data can match or beat ImageNet pretraining, and *denoising/masked autoencoders are much more robust to pretraining-data type and size than joint-embedding methods*.
- **Method:** El-Nouby et al. pretrain on datasets orders of magnitude smaller than ImageNet (Stanford Cars, Sketch, COCO) and compare BEiT-style denoising objectives vs popular embedding-comparison methods across classification/detection/segmentation.
- **Compute used:** not stated in the abstract.
- **Limitations / open problems:** the robustness ranking (masked > joint-embedding at small data) is a 2021 result predating modern JEPA regularizers — whether LeJEPA-style objectives close that small-data gap is an open, directly testable question at our scale. Related classic: even a *single image* plus strong augmentation trains the early layers of a convnet as well as millions of images (Asano et al., arXiv:1904.13132, 2019-04) — early-layer statistics are cheap; the contest is in the deeper layers.

### Towards Democratizing Joint-Embedding Self-Supervised Learning (arXiv:2303.01986, 2023-03)
- **Claim:** several "pre-conceived ideas" about JE-SSL are false: SimCLR does not require very large batches, nor strong slow augmentations — "we show that it is possible to train SimCLR to learn useful representations, while using a single image patch as negative example, and simple Gaussian noise as the only data augmentation."
- **Method:** Bordes, Balestriero & Vincent systematically re-tune JE-SSL methods per configuration instead of inheriting parent-paper hyperparameters; release FFCV-SSL, an optimized data-loading/training library.
- **Compute used (from ar5iv full text):** with FFCV-SSL, SimCLR on ImageNet-1k trains in < 8 h on 8×A100, or ~35 h on a *single* A100 — explicitly framed as single-GPU democratization.
- **Limitations / open problems:** debunking was done at ImageNet scale on A100s; the mapped configuration space at CIFAR/STL scale on a 4GB card is unexplored. The rigor lesson generalizes: *misconceptions propagate when each method inherits its parent's hyperparameters* — a warning for JEPA ablations. (Tooling lineage: solo-learn, arXiv:2108.01775, 2021-08, made the same democratization argument for SSL libraries and is a widely used baseline suite.)

### LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics (arXiv:2511.08544, 2025-11)
- **Claim:** a theory-first JEPA objective (predictive loss + Sketched Isotropic Gaussian Regularization) with a *single* trade-off hyperparameter, linear time/memory, no stop-gradient/teacher-student/schedulers, stable across architectures and domains — and, critically for us, *in-domain pretraining on small datasets beats transfer from frontier foundation models*.
- **Method:** identify the isotropic Gaussian as the downstream-risk-optimal embedding distribution; enforce it via SIGReg; validate on 10+ datasets and 60+ architectures; ~50 lines of core code.
- **Compute used:** headline ViT-H/14 on ImageNet-1k is large, but the ar5iv text confirms single-GPU-friendly design (sliced sampling "can be omitted for single-GPU training"; SIGReg timing tables on one V100-16GB) and the Galaxy10 in-domain study uses small architectures (e.g., ConvNeXt-V2 Nano) with 3 random seeds, beating DINOv2/v3 transfer "across data regimes from 1-shot to full supervision."
- **Limitations / open problems:** the paper's claim that principled SSL "unlock[s] effective in-domain pretraining — previously considered impractical for small datasets" is exactly the hypothesis a 4GB project can stress-test adversarially (where does it break: dataset size? resolution? domain gap?). Follow-up work already uses LeJEPA at CIFAR scale (attention-only white-box transformer, 88.9% CIFAR-10 at Base scale; arXiv:2608.04213, 2026-08) — evidence the method travels to small compute and that small-compute follow-ups get written within months.

### A Lightweight Library for Energy-Based Joint-Embedding Predictive Architectures (arXiv:2602.03604, 2026-02)
- **Claim:** EB-JEPA (facebookresearch) provides modular JEPA implementations — image SSL → video → action-conditioned world models — where "each example is designed for single-GPU training within a few hours."
- **Method:** self-contained reference implementations with ablations of JEPA components on CIFAR-10 (91% linear probe), multi-step prediction on Moving MNIST, and an action-conditioned world model with 97% planning success on Two Rooms; "comprehensive ablations reveal the critical importance of each regularization component for preventing representation collapse."
- **Compute used:** single GPU, a few hours per example (stated).
- **Limitations / open problems:** these are pedagogical baselines, not tuned SOTA — which is the opportunity: it is the obvious public reference stack for a 4GB JEPA paper to build on, beat, or audit, and its CIFAR-10/Two-Rooms numbers are the de facto small-scale JEPA baseline as of 2026.

### TinySSL: Distilled Self-Supervised Pretraining for Sub-Megabyte MCU Models (arXiv:2605.08241, 2026-05)
- **Claim:** below ~500K parameters, standard SSL collapses ("BYOL-Tiny, DINO-Tiny collapse entirely at this scale"); three failure modes are identified — projection-head dominance, representation bottleneck, augmentation sensitivity — and a distillation-based recipe (CA-DSSL) works instead.
- **Method:** asymmetric distillation from a frozen DINO ViT-S/16 teacher + multi-scale feature distillation + progressive augmentation curriculum; MobileNetV2-0.35 (396K params) on CIFAR-100 reaches 62.7±0.5% linear probe, 3-seed mean, 94% of the supervised upper bound.
- **Compute used:** CIFAR-100 pretraining of a 396K-param model; 3 seeds (GPU type/hours not stated in abstract).
- **Limitations / open problems:** stated plainly — "CA-DSSL's advantage is specific to small-data regimes; scaling to ImageNet-1K is discussed as future work," and one baseline (SimCLR-Tiny) matches it on detection. Open question it hands us: *where between ~0.4M and ~30M params does joint-embedding training become self-sufficient* (no distillation teacher needed)? Our hardware sits exactly in that unexplored band.

---

## Theme 4 — BabyLM: a community institutionalizing fixed small budgets

The strongest existence proof that a *fixed-small-budget* competition can sustain a publication community for years and produce findings big labs cite.

### Findings of the BabyLM Challenge (arXiv:2504.08165, 2025-04 posting; first-round findings, CoNLL)
- **Claim:** with a 100M-word cap, community submissions produced "concrete recommendations on how best to train data-efficient language models" — and the LTG-BERT-based winners "outperformed models trained on trillions of words" on the challenge evaluations.
- **Method:** 30+ submissions compared on fixed corpora across grammar, downstream, and generalization suites; the findings paper aggregates what worked (architecture changes, short sequences, teacher-student) and what didn't.
- **Compute used:** data-capped rather than FLOP-capped; per-submission compute varies (most are single-GPU-scale models).
- **Limitations / open problems:** "Curriculum learning attempts, which accounted for a large number of submissions, were largely unsuccessful, though some showed modest improvements" — a negative finding that only a pooled community effort could establish credibly.

### Findings of the Second BabyLM Challenge (arXiv:2412.05149, 2024-12)
- **Claim:** round two (31 submissions; new 10M/100M/multimodal tracks) found a hybrid causal+masked architecture (GPT-BERT) on top, "a strong relationship between training FLOPs and average performance across tasks," and *no* submission beating baselines in the multimodal track.
- **Method:** same communal-benchmark format with improved corpora and a vision-language track; follow-up analyses decompose what winning submissions changed (data, objective, architecture).
- **Compute used:** data-capped; the FLOPs-performance relationship is reported as a finding, which is itself a methodology lesson — *even in a data-capped regime, compute quietly drives rankings and must be reported*.
- **Limitations / open problems:** multimodal small-budget learning is explicitly unsolved; "significant room for innovation in this setting." The community is still growing: the 2026 edition adds a multilingual track (CfP: arXiv:2602.20092, 2026-02) — evidence that budget-capped challenge venues are durable publication targets.

---

## Theme 5 — "Science of deep learning" on tiny models

Tiny-testbed empirical analysis is now a mainstream genre — and in 2026 it acquired its own internal methodology critique.

### Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets (arXiv:2201.02177, 2022-01)
- **Claim:** on small algorithmic datasets, networks can jump from chance to perfect generalization long after overfitting — and such datasets are "a fertile ground for studying a poorly understood aspect of deep learning."
- **Method:** train small transformers on procedurally generated binary-op tables; study generalization vs dataset size and optimization time.
- **Compute used:** not stated; tiny models on tiny data (the point of the setup).
- **Limitations / open problems:** mechanism left open in the original — which is precisely why it seeded an enormous follow-up literature. **Session evidence of citedness:** a single title-search for "grokking" returned 30 papers from 2026-07 to 2026-11 alone (spectral theories, phase-transition measurements, renormalization-group descriptions, …). A two-page-scale phenomenon paper on a toy task became one of the most built-upon empirical results of the decade — the strongest available proof that tiny-compute phenomenon-hunting is a high-citation strategy. (Same pattern, larger budget: Edge of Stability, arXiv:2103.00065, 2021-02, established a foundational optimization fact with full-batch GD on small benchmarks.)

### At-Grok Is Not Converged: A Measurement-Validity Audit for Grokking Representation Metrics (arXiv:2607.06639, 2026-07)
- **Claim:** reading representation metrics (effective rank) *at the grokking transition* overstates converged values by 3–5× (MLP) / 1.3–1.5× (transformer): "compression lags the accuracy transition by an amount on the order of the time-to-grok… rather than coinciding with it."
- **Method:** a measurement audit: separate onset from compression, flag censoring, exclude never-generalizing boundary cells, check the reference floor has plateaued; one-variable ablation (LayerNorm moves the fraction of compression done at the grok step from 0.87 to 0.25); a pre-registered control; "an adversarial suite that caught a false-confidence bug in our own branch."
- **Compute used:** not stated; MLPs and small transformers on modular arithmetic.
- **Limitations / open problems:** their own secondary "depth law" *failed its generality test* on a transformer and sign-flipped under free weight decay — reported anyway. This paper is a template for our planned training-dynamics work: any JEPA-collapse metric (rank, isotropy, SIGReg statistics) must be audited for *when* it is read, not just *what* it reads.

### Synthetic Benchmarks Overstate Forward-Forward Scaling (arXiv:2606.06539, 2026-06)
- **Claim:** a method family (Forward-Forward) that looks competitive on 32×32 and synthetic tasks hits "a real-data ceiling invisible at 32×32," and the synthetic-vs-real gap *reverses sign*: FF beats BP on synthetic class-count sweeps but loses by widening margins on real data.
- **Method:** build the strongest-possible FF instrument (DTG-FF, FF-family SOTA on nine benchmarks), then use it to audit scaling against architecture-matched, recipe-matched BP baselines, including a systems audit on commodity 8 GB hardware (BP + grad accumulation: 4.18 GB / 157 img/s vs FF 7.90 GB / 138 img/s — "a memory-based justification for FF at this scale is not supported under fair baselines").
- **Compute used:** commodity 8 GB GPU scale; CIFAR-10/100 and ImageNet-100.
- **Limitations / open problems:** the generalizable warnings: (1) small-resolution wins can be regime-specific — test at least one axis of scale-up; (2) "fair baselines" means matched recipe *and* matched systems cost. Related small-scale SSL science exemplar: the projector's role in contrastive SSL reduced to last-layer rank dynamics, validated on CIFAR/ImageNet-100 (arXiv:2609.26334, 2026-09).

---

## Theme 6 — Rigor norms: variance, tuning parity, and reality checks

The papers that define what reviewers of small-scale empirical work check for. Most of them are themselves small-compute papers that became heavily cited *by catching the field doing it wrong* — the "reality check" genre is a proven small-compute route to impact. Background canon flagged once here: Troubling Trends in ML Scholarship (arXiv:1807.03341, 2018-07) — explanation vs speculation, and "failure to identify the sources of empirical gains."

### Deep Reinforcement Learning that Matters (arXiv:1709.06560, 2017-09)
- **Claim:** reported deep-RL gains are frequently indistinguishable from run-to-run variance; "without significance metrics and tighter standardization of experimental reporting, it is difficult to determine whether improvements over the prior state-of-the-art are meaningful."
- **Method:** systematic perturbation of seeds, hyperparameters, codebases, and environments around standard baselines, quantifying how much reported metrics move.
- **Compute used:** not stated; MuJoCo-scale (small by today's standard).
- **Limitations / open problems:** diagnosis without an enforced cure — the norms it demanded (multi-seed significance reporting) are still unevenly adopted, which is why every later reality-check paper re-cites it.

### Revisiting Rainbow: Promoting more Insightful and Inclusive Deep RL Research (arXiv:2011.14826, 2020-11)
- **Claim:** "traditional small-scale environments can still yield valuable scientific insights," demonstrated by re-running the Rainbow ablation program at small scale and extracting new findings the original (Atari-scale, ~weeks of GPU) study missed.
- **Method:** replicate a famous large-budget study's design on cheap environments; use the saved compute for deeper ablations.
- **Compute used:** small-scale environments chosen explicitly to be affordable (exact totals not in abstract).
- **Limitations / open problems:** small-environment conclusions still need spot-checks at scale; the paper's main contribution is the *argument template* for why a 4GB study is scientifically legitimate — worth mirroring in our paper's introduction.

### Show Your Work: Improved Reporting of Experimental Results (arXiv:1909.03004, 2019-09)
- **Claim:** test-set scores alone cannot identify the better model; papers should report *expected validation performance as a function of tuning budget* — several published comparisons flip conclusion when budget is accounted for.
- **Method:** a cheap estimator of expected-best-validation vs number of tuning trials, applied retroactively to published comparisons ("massive variation across papers, from hours to weeks" of implied tuning compute).
- **Compute used:** analysis-level; negligible.
- **Limitations / open problems:** adoption remains rare. For a 300-GPU-hour paper, budget-conditional comparison curves are cheap to produce and immediately signal methodological seriousness.

### Accounting for Variance in Machine Learning Benchmarks (arXiv:2103.03098, 2021-03)
- **Claim:** data split, initialization, and hyperparameter-choice variance all materially move benchmark conclusions; counter-intuitively, *randomizing more sources of variation gives a better estimate of a method's expected performance at 51× less compute* than exhaustively fixing them.
- **Method:** model the entire benchmarking pipeline as a random process; measure each variance component across five task/architecture pairs; derive comparison recommendations (how many runs, what to randomize, how to test for improvement).
- **Compute used:** not stated as a total; the method exists to *reduce* benchmark compute.
- **Limitations / open problems:** statistical power at ≤5 runs per cell remains thin for small effect sizes — the honest answer is to claim only effects that survive it. Companion data point: scanning 10⁴ seeds on CIFAR-10 finds outlier seeds well above/below the mean ("torch.manual_seed(3407) is all you need", arXiv:2109.08203, 2021-09) — i.e., *a cherry-picked seed is worth ~1 std of fake improvement*, which is why constraints.md's "no cherry-picking seeds" rule is load-bearing.

### A Metric Learning Reality Check (arXiv:2003.08505, 2020-03)
- **Claim:** four years of claimed metric-learning progress ("often more than doubling" old methods) mostly evaporates under fair experimental methodology: "actual improvements over time have been marginal at best."
- **Method:** identify methodology flaws (unfair tuning, test-set feedback, inconsistent architectures/augmentation), re-run the field's methods under a level protocol.
- **Compute used:** not stated; embedding-model scale (small GPUs sufficient).
- **Limitations / open problems:** reality checks are retrospective; the field needed the *protocol* before the papers were written. This is the highest-leverage genre available to a small-compute lab: a "JEPA ablation reality check" at fixed small budget (which published JEPA components survive fair re-tuning at 10M params?) requires exactly the kind of exhaustive, multi-seed, single-testbed sweep our hardware supports well.

### Benchmarking Neural Network Training Algorithms (arXiv:2306.07179, 2023-06)
- **Claim:** "as a community, we are currently unable to reliably identify training algorithm improvements, or even determine the state-of-the-art training algorithm," because comparisons founder on three problems: when training is "done," workload sensitivity, and tuning fairness; AlgoPerf answers with time-to-result races on fixed hardware.
- **Method:** competitive benchmark with workload variants designed to punish fragile methods; baseline submissions across popular optimizers.
- **Compute used:** fixed competition hardware (totals not in abstract); designed so submissions are comparable.
- **Limitations / open problems:** heavyweight to run in full — but its three design questions must be answered by *any* training-method comparison, including a JEPA-regularizer bake-off on CIFAR: define completion, vary workloads, freeze the tuning protocol. Prior optimizer-benchmark literature already showed rankings are mostly tuning-protocol artifacts: Choi et al. ("hyperparameter search space may be the single most important factor explaining the rankings", arXiv:1910.05446, 2019-10) and the 50,000-run Crowded Valley study (arXiv:2007.01547, 2020-07). And baselines must be *recipe-modern*, or comparisons are vacuous — ResNet-50 jumps to 80.4% top-1 purely from training-recipe improvements ("ResNet strikes back", arXiv:2110.00476, 2021-10).

---

## Theme 7 — Reproducibility as a research genre

Reproduction papers moved from community-service (NeurIPS reproducibility program, arXiv:2003.12206, 2020-03; REFORMS reporting checklist, arXiv:2308.07832, 2023-08) to *primary publishable contributions* — and in 2026, solo-author reproductions at ~$25 of compute are surfacing real flaws in exactly our subfield (latent world models).

### A Step Toward Quantifying Independently Reproducible Machine Learning Research (arXiv:1909.06674, 2019-09)
- **Claim:** reproducibility can be studied empirically: Raff attempted to independently implement 255 papers (1984–2017) without looking at released code, and statistically analyzed which paper features predicted success.
- **Method:** manual reimplementation, feature coding per paper, significance analysis; deliberately ignores author code "to prevent bias toward discrepancies between code and paper."
- **Compute used:** human time, not GPU time.
- **Limitations / open problems:** single-implementer bias acknowledged. Core finding for authors: *code release is not sufficient* — the paper text itself must carry the information needed to rebuild the result. Writing our methods section to be "Raff-reproducible" (every convention stated in prose, not just in config files) is a concrete, costless credibility move.

### RECLAIM: Can Agents Reproduce the Claims of Machine Learning Papers? (arXiv:2609.28850, 2026-09)
- **Claim:** given 100 NeurIPS 2025 papers with pre-fixed target results, success criteria, and GPU-hour budgets, the best AI agent reproduces only 41% even when code+data+weights are released (Run tier), 27% when retraining is needed, 15% when reimplementing.
- **Method:** three difficulty tiers defined by what authors released; an independent LM grades from logs/outputs; "the most common agent error is writing the method without checking any part against the paper's numbers."
- **Compute used:** per-paper GPU-hour budgets fixed in advance (values not in abstract); failed attempts used on average only 29% of budget.
- **Limitations / open problems:** one run per paper per agent; grader is itself an LM. Two lessons: (1) even "code released" papers are ~60% non-reproducible *by capable agents under budget* — releasing weights and exact eval scripts is what moves a paper into the reproducible tier; (2) GPU-hour-budgeted reproduction is becoming a standardized credibility test our paper should be designed to pass.

### The Evaluation Protocol Determines the Result: An Independent Reproduction of LeWorldModel on TwoRoom (arXiv:2608.10145, 2026-08)
- **Claim:** an independent reimplementation of a latent world model (prediction loss + single anti-collapse regularizer) on its simplest diagnostic environment succeeds (94.0% goals reached vs authors' checkpoint at 84.0% under the same protocol) — but only after recovering **four undocumented conventions** "that determine the outcome and appear in no released configuration file"; changing nothing but goal construction moves the authors' checkpoint from 84.0% to 8.0%.
- **Method:** solo reimplementation for "roughly $25 of rented compute, with all evaluation on one laptop CPU"; cross-checks released checkpoint vs paper vs repository (which specify *different* goal offsets: 14.0% vs 84.0% on the authors' own weights); probes which training metrics predict planning.
- **Compute used:** stated — ~$25 rented GPU + laptop CPU evaluation.
- **Limitations / open problems:** two findings generalize and bear directly on our evaluation design: "one-step prediction accuracy does not predict long-horizon planning success" (three checkpoints spanning 7× prediction error are unordered at long horizon), and a BatchNorm layer "inflated our reported validation loss by up to a factor of 300, concealing a training loss that was flat throughout." Same author's companion reproduction (Robotic World Model dynamics; ensemble uncertainty ranks errors well, Spearman ρ=0.90, yet 1σ coverage is 4.6% vs 68% for calibrated Gaussian — "right ranking, wrong scale") is arXiv:2611.02699 (2026-11). Together: a 4GB laptop is *sufficient hardware to publish reproductions that materially correct the world-model literature*.

---

## Theme 8 — Framing: why small-compute research is argued to matter

The citation-proven framing papers. Green AI (arXiv:1907.10597, 2019-07) made efficiency a reportable evaluation criterion and coined the "price tag" norm — "enabling any inspired undergraduate with a laptop to write high-quality research papers." The Hardware Lottery (arXiv:2009.06489, 2020-09) explains *why* research directions win for hardware-fit rather than merit — useful when arguing that JEPA-style objectives should be studied off the scale-is-all-you-need path. The compute-divide is documented quantitatively across 171K papers (de-democratization of AI, arXiv:2010.15581, 2020-10), and position papers now argue the field's trajectory runs through scaling *down* and *out*, not only up (arXiv:2502.01677, 2025-02). Use these for one paragraph of motivation, not more — the credible small-compute paper spends its introduction on the scientific question, not on grievance.

**Venues and communities (session-verified signals).** (1) The **MOSS workshop (COLM 2026, "small-scale regime … compute, data, and model size")** requires submissions to "report estimated FLOP budgets for their experiments" and encourages releasing training logs and intermediate checkpoints — the first venue whose norms are tailor-made for this project (found via web search; sites.google.com/view/moss-colm-2026). (2) **BabyLM** is in its 4th iteration as a workshop with published findings papers each round (arXiv:2602.20092). (3) The **speedrun ecosystem** (NanoGPT, airbench, nanoTabPFN) publishes through arXiv + GitHub leaderboards and feeds optimizer research (Muon lineage → arXiv:2502.16982). (4) **Reproducibility infrastructure**: NeurIPS checklist culture (arXiv:2003.12206), REFORMS (arXiv:2308.07832), and now agent-reproduction benchmarks that assume per-paper GPU-hour budgets (arXiv:2609.28850). Citation counts could not be pulled this session (S2 rate-limited), but follow-up volume found in-session — 30 grokking-titled papers in 5 months; LeJEPA follow-ups within 9 months; speedrun format cloned into a new domain within 2 years — identifies which of these threads actively accumulate citations now.

---

## Open problems in this slice

- **No speedrun/leaderboard-style community benchmark exists for small-scale SSL or JEPA** — airbench covers supervised CIFAR (arXiv:2404.00498), nanoTabPFN covers tabular FM pretraining (arXiv:2606.03681), EB-JEPA provides reference implementations but no fixed-target competitive protocol (arXiv:2602.03604). The niche is open.
- **Which conclusions transfer up from tiny scale is unresolved per-axis:** hyperparameters transfer under µP along width (arXiv:2203.03466); data-choice effects correlate "(generally)" (arXiv:2505.16260); but very-short-run rankings are host- and budget-sensitive and over-promote (arXiv:2606.11387), and synthetic/small-resolution wins can reverse sign on real data at scale (arXiv:2606.06539). Nobody has mapped this for JEPA design choices.
- **Where joint-embedding methods become self-sufficient in model/data size is unmapped:** standard SSL collapses outright below ~0.5M params (arXiv:2605.08241); masked objectives were more small-data-robust than joint-embedding ones in 2021 (arXiv:2112.10740); LeJEPA claims small-dataset in-domain viability (arXiv:2511.08544). The 0.4M–30M param band — our band — is where these claims collide untested.
- **Measurement validity of representation/collapse metrics:** rank-style metrics read at the wrong training time overstate effects 3–5× (arXiv:2607.06639); one-step prediction error fails to order long-horizon planning success (arXiv:2608.10145); ensemble uncertainty can rank errors correctly while being miscalibrated by 15× (arXiv:2611.02699). No audited metric suite exists for JEPA collapse/quality.
- **Evaluation protocols are underdetermined by released artifacts even in good-faith papers:** four undocumented conventions flipped a world-model result from ~84% to 8% (arXiv:2608.10145); paper appendix and repository disagreed on the protocol itself; best agents reproduce only 41% of papers *with* code+weights (arXiv:2609.28850). Standards for world-model evaluation reporting don't exist yet.
- **Statistically sound comparison under a hard GPU-hour cap is an open trade-off:** randomizing more variance sources helps at fixed budget (arXiv:2103.03098), budget-conditional performance curves exist but are rarely used (arXiv:1909.03004), and frozen staged-promotion rules are a case study, not a validated general protocol (arXiv:2606.11387).
- **Tuning-parity for baselines at small scale has no accepted protocol:** optimizer/method rankings are known artifacts of the search space (arXiv:1910.05446, arXiv:2007.01547, arXiv:2306.07179) and whole subfields' progress has evaporated under fair re-tuning (arXiv:2003.08505) — but "fair" tuning when the total budget is 300 GPU-hours (how many trials per method?) is unformalized.
- **Negative/curriculum results need pooled infrastructure:** BabyLM could declare curriculum learning "largely unsuccessful" only because 30+ teams tried it under one protocol (arXiv:2504.08165) — single small labs have no equivalent mechanism for credible negative results.

## Relevance to a 4GB-VRAM project

**Directly actionable now:**
- **Build on EB-JEPA (arXiv:2602.03604):** official single-GPU, hours-scale JEPA reference stack with CIFAR-10 ablations (91% probe) and the TwoRoom world-model task (97% planning) — our hardware runs all of it; every experiment we design has a public baseline to beat or audit.
- **Adopt the Cramming frame (arXiv:2212.14034):** "what matters for JEPA training under a fixed 300-GPU-hour budget" is a *question*, not an apology; Cramming showed fixed-tiny-budget studies can establish scaling-law-consistent, citable findings.
- **Testbeds are pre-legitimized:** CIFAR/STL, ImageNet-32/64 (arXiv:1707.08819), MNIST-1D for minutes-scale JEPA-collapse prototyping (arXiv:2011.14439 explicitly demos SSL phenomena), TwoRoom/gridworlds for world models (arXiv:2602.03604, arXiv:2608.10145). CPU-side environments exploit our 20 cores for free.
- **The rigor kit, assembled from this slice, costs almost no compute:** ≥3 seeds with mean±std (constraints.md) *plus* randomized data order/augmentation per run (arXiv:2103.03098); frozen promotion rules and exact GPU-hour accounting per figure (arXiv:2606.11387 reported 169.2 GPU-hours — do the same); budget-conditional comparison curves (arXiv:1909.03004); recipe-modern, equally-tuned baselines (arXiv:2110.00476, arXiv:1910.05446); every evaluation convention stated in prose (the four-conventions failure, arXiv:2608.10145); metrics audited for read-time (arXiv:2607.06639); FLOP/price-tag reporting (arXiv:1907.10597, MOSS requirement).
- **Two paper genres from this slice fit our hardware exactly:** (a) a **JEPA reality-check / ablation audit** at 10–30M params — the Metric-Learning-Reality-Check playbook (arXiv:2003.08505) applied to JEPA components (EMA vs SIGReg vs VICReg-style regularizers under fair tuning, multi-seed); (b) a **reproduction-plus-correction** of a small world-model result — proven publishable solo at ~$25 compute (arXiv:2608.10145, arXiv:2611.02699), and our subfield demonstrably contains protocol fragility to find.
- **A community artifact multiplies citations:** a fixed-target single-file "JEPA speedrun" on CIFAR/STL (format from arXiv:2606.03681) or an audited collapse-metric suite would fill holes this slice shows are open.

**Hypotheses this slice hands us, testable in-budget:**
- Where in the 0.4M–30M band does JE training stop collapsing without a distillation teacher (arXiv:2605.08241 vs arXiv:2511.08544)?
- Does the 2021 "masked > joint-embedding at small data" ranking (arXiv:2112.10740) survive against LeJEPA-style regularization at CIFAR/STL scale?
- Do JEPA ablation rankings at 2-minute budgets predict 12-hour outcomes on our hardware (staged-promotion replication, arXiv:2606.11387)?

**Target venues:** MOSS-style small-scale workshops (FLOP budgets mandatory — we comply by design), reproducibility tracks/MLRC-style challenges, BabyLM only if we pivot to LM-side experiments; arXiv-first with a leaderboard/library artifact is the proven path for speedrun-genre work.

**Honest risks this slice flags for us:** small-resolution findings may not transfer up (arXiv:2606.06539) — we must either test one scale-up axis (e.g., CIFAR→ImageNet-64) or scope claims explicitly; under-tuned baselines will invalidate the whole ablation program (arXiv:2003.08505); and with ≤5 runs per cell, only effects that survive honest variance accounting (arXiv:2103.03098) are claimable — plan headline experiments around large expected effect sizes.
