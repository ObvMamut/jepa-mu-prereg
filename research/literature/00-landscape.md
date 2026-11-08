# 00 — JEPA Research Landscape: The Map

Synthesized 2026-11-08 from survey slices 01–08 in this directory, against the hard
constraints in `research/constraints.md` (4 GB VRAM, ≤300 GPU-hours, ≤30M params).
Every arXiv ID below appears in (and was API-verified by) one of the slice files; the
one non-arXiv anchor is LeCun's 2022 position paper (OpenReview: BZ5a1r-kVsf).
**Cite by arXiv ID only** — the acronym space has collapsed (three unrelated "T-JEPA"s,
two "S-JEPA"s, two "TS-JEPA"s, three "LeWAM"s; see slices 02, 03).

---

## 🗺️ Taxonomy of JEPA research

```mermaid
flowchart TD
    accTitle: Taxonomy of JEPA Research 2022 to 2026
    accDescr: The 2022 LeCun position paper spawns four research branches: the core FAIR lineage, the heuristics-free Le turn, world models for control, and modality transplants. Theory and a critique ecosystem cut across all branches. The Le turn and the critique ecosystem dominate 2026.

    position_paper["📜 LeCun 2022 position paper<br/>H-JEPA vision (OpenReview: BZ5a1r-kVsf)"]

    subgraph core_lineage["Core lineage (FAIR, 2023–2026)"]
        i_jepa["I-JEPA 2301.08243"]
        v_jepa["V-JEPA 2404.08471"]
        v_jepa2["V-JEPA 2 2506.09985"]
        v_jepa21["V-JEPA 2.1 2603.14482"]
        i_jepa --> v_jepa --> v_jepa2 --> v_jepa21
    end

    subgraph le_turn["Heuristics-free turn (Nov 2025–)"]
        lejepa["LeJEPA / SIGReg 2511.08544"]
        le_family["Le* family: LeVJEPA 2608.27395,<br/>LeWAM 2610.12818, GLaS 2609.37798, …"]
        lejepa --> le_family
    end

    subgraph world_models["World models for control"]
        dino_wm["DINO-WM 2411.04983<br/>(frozen features)"]
        pldm["PLDM 2502.14819"]
        lewm["LeWM 2603.19312<br/>~15M params, 1 GPU"]
        planners["Planning layer: H-JEPA 2610.06805,<br/>Metro-WM 2609.31868, T2G 2611.05847"]
        dino_wm --> lewm
        pldm --> lewm
        lewm --> planners
    end

    subgraph modality["Modality transplants"]
        audio_ts["Audio 2311.15830 · tabular 2410.05016<br/>graphs 2309.16014 · time series 2609.31680<br/>text 2509.14252 · biosignals 2409.19407"]
    end

    subgraph theory["Theory & training dynamics"]
        identif["Identifiability 2605.26379<br/>geometry 2609.21656"]
        dynamics["Drive-vs-Decay 2610.02344<br/>mask theory 2609.32481"]
    end

    subgraph critique["Critique & evaluation ecosystem (2026)"]
        blind_spots["Blind spots: velocity 2610.04585,<br/>predictability bias 2610.13237"]
        metrics_crisis["Metrics crisis: 2610.19375,<br/>2608.20516, 2609.05461"]
        physics_audit["Physics audits: 2506.09849,<br/>2611.05577, 2610.41130"]
    end

    position_paper --> core_lineage
    position_paper --> world_models
    core_lineage --> le_turn
    core_lineage --> modality
    le_turn --> world_models
    core_lineage -.-> theory
    le_turn -.-> theory
    world_models -.-> critique
    core_lineage -.-> critique

    classDef anchor fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a5f
    classDef hot fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d
    classDef standard fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    class position_paper anchor
    class lejepa,lewm standard
    class blind_spots,metrics_crisis,physics_audit hot
```

**Core lineage.** LeCun's 2022 architecture sketch was cashed out as I-JEPA
(arXiv:2301.08243, masked latent-block prediction with an EMA teacher), extended to video
(V-JEPA, arXiv:2404.08471), scaled to a 1B-param, >1M-video-hour flagship that also plans
robot actions (V-JEPA 2, arXiv:2506.09985), then revised to supervise *visible* tokens too
(V-JEPA 2.1, arXiv:2603.14482) — a reversal of the masked-only orthodoxy. The lineage's
theoretical case is the uninformativeness of reconstruction features (arXiv:2402.11337);
its scientific flagship claim, intuitive-physics emergence (arXiv:2502.11831), is now
heavily contested (section 4).

**The heuristics-free "Le" turn.** LeJEPA (arXiv:2511.08544, Nov 2025) proved isotropic
Gaussian embeddings minimize downstream risk and replaced EMA/stop-gradient/teacher
heuristics with one regularizer (SIGReg). It reorganized the field within months: an
X-LeJEPA transplant exists for most modalities, LeVJEPA matches V-JEPA 2 at 5.6–20.8×
less compute (arXiv:2608.27395), and the entire 2026 theory debate is about whether its
Gaussian prior is right (arXiv:2609.21656, 2605.26900, 2605.20107, 2610.28458, 2610.24681).

**World models for control.** Two routes converged: frozen pretrained features plus a
trained predictor (DINO-WM, arXiv:2411.04983) and reward-free latent planning from offline
data (PLDM, arXiv:2502.14819). Their synthesis, LeWorldModel (arXiv:2603.19312) — ~15M
params, single GPU, hours, two loss terms, public checkpoints — became the field's standard
substrate, benchmark suite (Push-T, TwoRoom, Reacher, OGBench-Cube) and favorite target to
break. A planning layer (hierarchy arXiv:2610.06805, retrieval subgoals arXiv:2609.31868,
learned temporal metrics arXiv:2611.05847, amortized controllers arXiv:2609.13845) sits on top.

**Modality transplants.** ~620 arXiv hits for "JEPA": audio (arXiv:2311.15830), point
clouds (arXiv:2404.16432), graphs (arXiv:2309.16014), tabular (arXiv:2410.05016), time
series (arXiv:2609.31680), text (arXiv:2509.14252), EEG/ECG/fMRI (arXiv:2609.33487,
2410.08559, 2409.19407), plus every 1D scientific signal. The 2026 pattern: the tokenizer
and mask geometry decide success, and prominent *negative* results now exist (section 4).

**Theory, training dynamics, and the critique ecosystem** cut across the branches:
identifiability theorems (arXiv:2605.26379, 2610.09457, 2610.39302), the first quantitative
training-dynamics theory (arXiv:2610.02344), mask theory (arXiv:2609.32481), and a 2026
wave of diagnostic papers documenting what JEPA latents miss and what the standard metrics
fail to see (arXiv:2610.04585, 2610.13237, 2610.19375, 2608.20516).

---

## 💻 Compute tiers: who trains at what scale

"≤4GB-ever?" asks whether anything comparable has **ever** been published at ≤4GB-VRAM /
RTX-3050-class scale (directly, or demonstrably within that envelope).

| Line of work | Typical compute (as stated in slices) | ≤4GB-ever? | Evidence |
|---|---|---|---|
| Flagship video JEPA pretraining | 128–512 H100s, >1M video hours (2506.09985); A100-80GB fleets, batch 3072 (2404.08471) | **No** | Cite published numbers only (constraints.md rules this out) |
| Image JEPA at ImageNet scale | 16×A100 <72h ≈ 1,200 A100-h for ViT-H (2301.08243) | **No** at that scale — but CIFAR/STL-scale I-JEPA is standard practice | Drive-vs-Decay: all runs on one A100, ViT-S/4 on CIFAR (2610.02344); EB-JEPA: 1 GPU, hours (2602.03604) |
| Efficient video JEPA | 5.6–20.8× less than V-JEPA 2 (2608.27395); frozen teacher (2509.24317) | **Borderline** | ViT-S + token dropping "grazes feasible territory" at tiny resolution (slice 02); untested at 4GB |
| End-to-end JEPA world models | ~15M params, single GPU, a few hours (2603.19312) | **Yes — this IS the 4GB class** | LeWM itself; independent reproduction for ~$25 with CPU-only eval (2608.10145); velocity study trained ViT-Tiny from scratch (2610.04585) |
| Frozen-encoder + small predictor studies | ~5.5M predictor, batch 4, one GPU (2609.39235); closed-form projection on 500 images (2607.16274) | **Yes** | Precompute features once, train multi-seed predictors cheaply (slice 08) |
| JEPA theory / training dynamics | Single A100, 800+ configs (2610.02344); 151 ImageNet-100 runs (2609.32481); synthetic worlds (2605.26379, 2609.21656) | **Yes / mostly** | The field's own methodology moved to CIFAR/STL + toys; ImageNet-100 run-count studies are the upper edge |
| Modality transplants (small data) | 0.34–3.64 A100-h/dataset tabular (2410.05016); one V100 TS (2509.25449); one A100, ResNet-18 (2505.03176); 15–25 min molecular runs (2610.25163) | **Yes** | The cheapest verified JEPA pipelines in the corpus |
| Checkpoint audits & diagnostics | Evaluation-only on released checkpoints (2610.04585, 2609.05461, 2611.00427, 2607.05966) | **Yes — near-zero GPU** | The dominant 2026 small-lab genre |
| Pre-registered phenomenon audits | ~70 logged consumer-GPU hours for a 3-study program (2611.05577) | **Yes** | Explicit existence proof for the budget |
| Representation-quality metrics | One forward pass + linear algebra per checkpoint (2210.02885, 2608.23182); sub-minute CIFAR probes (2501.18452); kNN 0.6–1.3 GPU-h even at ImageNet scale (2407.12210) | **Yes — trivially** | Entire label-free metric family is CPU-tolerant |
| Scaling-law / multi-embodiment robotics | 8B-param predictor, 12 embodiments (2610.10515) | **No** | Relevant only as the opposing datapoint in the proxy-metric debate |

The structural fact of 2026: **the official lineage flagship for world models (LeWM) and
the official reference library (EB-JEPA, arXiv:2602.03604) are already inside a
4GB/300-GPU-hour budget.** Small compute is the field's current methodology, not a workaround
— with the corollary that the obvious cheap questions are being taken at several papers
per week (slice 06).

---

## 🕰️ Timeline: key moves, 2022 → Nov 2026

_Timeline of the field's structural moves. Everything from 2026 onward is post-knowledge-cutoff (post-Jan-2026) and is flagged below the diagram._

```mermaid
timeline
    title JEPA field timeline 2022 to Nov 2026
    2022 : LeCun position paper (OpenReview) — H-JEPA vision, all IOUs still open
    2023 : I-JEPA 2301.08243 — masked latent prediction, EMA teacher, masking is critical
         : First transplants — graphs 2309.16014, audio 2311.15830
    2024 : V-JEPA 2404.08471 — feature prediction alone suffices for video
         : Reconstruction critique 2402.11337 · IWM 2403.00504
         : Cracks in EMA consensus (C-JEPA 2410.19560) · DINO-WM 2411.04983 · tabular 2410.05016
    2025 : PLDM 2502.14819 · intuitive physics claim 2502.11831
         : V-JEPA 2 2506.09985 (scale flagship) · IntPhys 2 contests physics claim 2506.09849
         : LLM-JEPA 2509.14252 · SALT frozen teacher 2509.24317
         : LeJEPA 2511.08544 (Nov) — the pivot · JEPA-WM ablations 2512.24497
    2026 H1 : EB-JEPA library 2602.03604 · LeWorldModel 2603.19312 · V-JEPA 2.1 2603.14482
            : Identifiability theorem 2605.26379 · geometry counterexamples 2605.26900, 2609.21656
    2026 H2 : LeVJEPA 2608.27395 · $25 LeWM reproduction 2608.10145
            : Critique wave — 2610.04585, 2610.19375, 2609.39235, 2610.13237, 2608.20516
            : Drive-vs-Decay 2610.02344 · Platonic theorem 2610.39302 · pre-registered nulls 2611.05577
```

**What changed after Jan 2026** (the project's knowledge cutoff) — five discontinuities,
each invalidating a piece of pre-cutoff common knowledge:

1. **The EMA/stop-gradient era ended.** Pre-cutoff: asymmetry tricks were considered
   load-bearing against collapse. Post: LeJEPA descendants delete them outright and win on
   compute (2511.08544, 2608.27395, 2603.19312); SALT shows even a frozen
   pixel-reconstruction teacher suffices (2509.24317); Drive-vs-Decay recasts EMA as one of
   several equivalent knobs on a stability ratio (2610.02344).
2. **The compute wall collapsed.** The lineage's current world-model flagship trains on one
   GPU in hours (2603.19312); Meta shipped a single-GPU reference library (2602.03604); a
   solo $25 reproduction materially corrected the literature (2608.10145).
3. **The evaluation stack was discredited.** One-step prediction loss decorrelates from
   planning (2610.19375); probe + effective rank can read healthy at zero instance
   information (2608.20516); spectral metrics declared "generally not reliable" (2608.23182);
   closed-loop replanning masks broken action ranking (2609.05461).
4. **Negative and diagnostic results became a genre.** JEPA loses on tabular FMs
   (2609.25541), EHRs (2610.29528), OOD medical transfer (2609.16551); latents provably miss
   velocity (2610.04585); pre-registered physics tests fail (2611.05577).
5. **Volume exploded.** ~530 JEPA papers in 12 months vs dozens total pre-cutoff
   (slice 06) — the small-scale JEPA niche is crowded, and scoop risk is concrete.

---

## ⚔️ Active tensions and contested claims

Each tension is live as of Nov 2026: credible published evidence sits on both sides.

1. **Isotropic Gaussian geometry: provably right, measurably wrong.** The Gaussian is the
   *unique* latent distribution giving linear identifiability (2605.26379) and optimal
   task-averaged downstream risk (2511.08544) — yet isotropic regularization misaligns the
   Euclidean planning cost with task cost (2609.37441, 2608.16287, 2611.05847), is
   outperformed by manifold-matched targets on spheres/tori (2609.21656, 2605.26900),
   locally-Euclidean priors (2610.28458), and correlated Gaussians for multimodal data
   (2610.24681); with unknown downstream geometry no fixed target is canonical (2605.20107).

2. **Is any teacher necessary — and which simplification is right?** EMA was foundational
   (2301.08243) but doesn't reliably prevent collapse (2410.19560); LeJEPA removes the
   teacher entirely (2511.08544) while SALT keeps a *frozen reconstruction-trained* one
   (2509.24317) — two incompatible simplifications, no clean comparison. Meanwhile mask
   geometry acts *through* EMA target dynamics (frozen targets collapse the block-vs-random
   gap from 19 to 1.5 points, 2609.32481), so removing the teacher changes masking theory too.

3. **No trusted model-selection signal.** One-step fidelity decorrelates from planning
   within runs (r = −0.010, 2610.19375; independently 2608.10145), echoing classic objective
   mismatch (2002.04523) — but imagination error tracks planning at 8B scaling granularity
   (2610.10515), and LeJEPA claims its training loss is a ~0.99-Spearman selection signal
   for probes (2511.08544). Possibly scale- and claim-dependent; unadjudicated.

4. **The horizon wall: model-side or planner-side?** Action ranking dies 5–10 steps past
   the trained rollout *even with the real simulator as predictor* and an 81× larger
   predictor (2609.39235); V-JEPA 2 caps at ~16 s (2506.09985); LeWM states short horizons
   (2603.19312). Competing fixes conflict: hierarchy lifts AntMaze 18%→73% (2610.06805),
   but sample-complexity theory calls explicit stacking "largely redundant" (2605.27734),
   retrieval of real states beats learned subgoals (2609.31868), and a learned temporal
   metric nearly matches hierarchy with everything frozen (2611.05847).

5. **"Intuitive physics emerges" is benchmark-, component-, and harness-dependent.**
   98% zero-shot IntPhys (2502.11831) vs chance on IntPhys 2 (2506.09849); no gain from
   developmentally realistic data, and surprise doesn't localize to violation frames
   (2512.06232); permanence lives in the encoder but not the predictor (2610.07355);
   harness revisions flip per-test verdicts by the hundreds (2610.41130); pre-registered
   fluid tests find JEPA latents no better organized than untrained nets (2611.05577);
   prediction error fails as a surprise detector (2611.01815).

6. **Predictability bias: structural flaw or the whole point?** Latent point-prediction
   pulls rare unpredictable content toward the conditional mean — catastrophic for CT
   pathology (34.7% shift toward controls, 2610.13237), formalized for language
   (2607.23531) — yet the same filtering is the *stated advantage* in subseasonal climate
   (2610.03106), and set-level predictive closure shows unpredictable features survive if
   they predict others (2610.27364). Relatedly, the founding "reconstruction is
   uninformative" claim (2402.11337) is challenged by a gated predictive autoencoder
   matching JEPA on a controlled testbed (2603.14131).

7. **Where does JEPA's value actually live?** The encoder story is the weakest link:
   frozen DINOv2 + trained predictor beats V-JEPA at forecasting (2507.19468) and underpins
   DINO-WM (2411.04983); the usually-discarded JEPA *predictor* transfers across encoder
   families and rescues occlusion robustness (2607.16274); FAIR's own ablations show design
   choices dominate the objective (2512.24497); and the published repairs for JEPA world-model
   failures are contrastive or inverse-dynamics auxiliaries — the paradigms JEPA was supposed
   to supersede (2608.17542, 2610.07540, 2610.03137, 2611.06901).

8. **When does JEPA pretraining help at all?** Negative on 147 tabular datasets
   (2609.25541) and longitudinal EHRs (2610.29528); backbone-dependent with unexplained
   mechanism in time series (2609.31680); harmful for long-horizon proof search
   (2609.32908); near-chance OOD in lung ultrasound where MoCo transfers best — a full
   ranking reversal (2609.16551). Against this: in-domain small-data LeJEPA beats
   DINOv2/v3 transfer (2511.08544, 2608.30594). No predictive theory of domain fit exists.

9. **Health metrics contradict each other.** RankMe-style rank selection (2210.02885) is
   undermined three ways: spectral metrics "generally not reliable" across 260 models
   (2608.23182), rank *rises* under data-duplication degradation (2610.09647), and probe +
   rank can both read healthy at 0.00 of 14.4 bits of instance information (2608.20516).
   Intrinsic dimension wins the comparative study but is dataset-dependent (2608.23182).

10. **Small-scale rankings are convention-fragile.** The I-JEPA-vs-SimCLR ordering at 0.7M
    params flips entirely when the predictor is widened to encoder width (2610.32562);
    identical configs differ by up to 4 probe points across GPU types (2609.32481); standard
    SSL collapses below ~0.5M params (2605.08241) while JEPA's small-scale collapse map is
    unmade — so neither large-scale recipes nor published small-scale orderings are safe guides.

---

## 🕳️ Where the frontier is thin

Topics name-dropped constantly, with coverage thin relative to the noise.

1. **Hierarchical JEPA is a four-year-old IOU with one data point.** H-JEPA headlines the
   2022 position paper and every "future work" section since (2506.09985, 2603.19312), yet
   the literature holds exactly one end-to-end empirical instantiation (2610.06805), one
   theory paper calling it redundant (2605.27734), and one competitor showing learned
   subgoals are unrealizable (2609.31868). Nobody has reconciled them, and the
   contradiction is cheaply testable on CPU-simulated environments.

2. **Probabilistic JEPAs are embryonic and mutually incompatible.** Everyone names
   determinism-under-stochasticity as a core flaw (2610.05996, 2607.23531), but the fixes —
   variational (2601.14354, 2603.20111), finite-support (2607.05238), mixture-density
   (2610.13956), flow-matching predictors (2610.05996) — have never been compared, and no
   common branching-futures benchmark exists at any scale.

3. **Late-training dynamics have no theory at all.** The only quantitative JEPA dynamics
   result is an early-phase linearization around the trivial fixed point (2610.02344).
   Feature competition, rank saturation, EMA schedules over full runs, and the interaction
   of dynamics with SIGReg-style regularizers are untouched — despite "training dynamics"
   appearing in virtually every 2026 theory abstract.

4. **The 0.4M–30M parameter band is unmapped.** Standard SSL collapses below ~0.5M params
   (2605.08241), SimSiam's partial collapse depends on model/data ratio (2209.15007),
   masked objectives beat joint-embedding at small data in 2021 (2112.10740), and LeJEPA
   claims small-data viability (2511.08544) — four claims that collide exactly in the
   consumer-GPU band, with no JEPA collapse-vs-size map published.

5. **Mask design is theorized for images only, and folklore everywhere else.** One
   measurement-theoretic account exists (2609.32481), one isolated EEG ablation
   (2609.33487), and the audio literature directly self-contradicts (2311.15830 vs
   2507.02915 vs 2405.08679). Given that most transplants live or die on the tokenizer and
   mask (2404.16432, 2408.02514, 2610.19411), "principled mask design from data statistics"
   is cited as open by nearly every slice yet attacked by almost nobody.

6. **Action-free world-model training is unsolved and barely attempted.** Every planner in
   the control slice requires action-labeled offline trajectories (2603.19312, 2502.14819);
   inverse dynamics is repeatedly *named* as the fix (2603.19312) and used as an auxiliary
   (2608.17542, 2610.03137), but reward-free-AND-action-free latent world modeling has no
   dedicated line of work despite being the stated endgame of the 2022 position paper.

7. **OOD transfer of JEPA features rests on a single matched comparison.** For all the
   "foundation model" framing across hundreds of transplant papers, the one
   matched-everything OOD study shows V-JEPA at near chance where MoCo transfers best
   (2609.16551), and JEPA novelty scores collapse within-domain (2608.01336). Nearly every
   other transfer claim in the corpus is in-distribution.

8. **No citable small-scale JEPA evaluation protocol or community benchmark exists.**
   Evaluation methodology lives at ViT-L/8B scale (2512.24497, 2610.10515); TwoRoom is
   saturated (2502.14819, 2605.31111); airbench covers supervised CIFAR (2404.00498) and
   the speedrun format transplanted to tabular (2606.03681) — but there is no fixed-target,
   multi-seed, audited protocol or leaderboard for JEPA at CIFAR/STL/LeWM scale, despite
   dozens of 2026 papers each inventing their own.

9. **Text JEPA's central problem is diagnosed but unattacked.** The diagnosis is crisp —
   deterministic latent regression conflicts with many valid completions (2607.23531) — and
   the explicit open call is a target that "preserves multiple plausible completions." The
   existing responses dodge it: paired views at 3× compute (2509.14252), a diffusion
   substrate (2606.00091), or a geometric prior validated on one benchmark (2602.22617).

10. **Statistical rigor under hard GPU-hour caps has norms but no JEPA instantiation.**
    Variance accounting (2103.03098), budget-conditional curves (1909.03004), and staged
    promotion (2606.11387) exist as general ML methodology; meanwhile JEPA results are
    demonstrably protocol-fragile (84%→8% from undocumented conventions, 2608.10145) and
    GPU-type-sensitive (2609.32481). Nobody has published a tuning-parity, multi-seed
    "reality check" of JEPA components at fixed small budget (the 2003.08505 playbook).

---

## 📌 How to use this map

Read slices in this order for the project's purposes: **06** (what is already taken —
scoop radar), **03 + 04** (the two richest seams: world-model diagnostics, training
dynamics), **05 + 07** (how to make a 300-GPU-hour paper credible and how to evaluate it),
**01, 02, 08** (lineage context, transplant evidence, and the critique arsenal for framing).
Any candidate research question must clear constraints.md *and* the scoop list in slice 06,
and should sit inside one of the thin areas above rather than on the crowded LeWM-delta
treadmill.
