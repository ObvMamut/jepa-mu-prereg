<!-- Agent triage of the 2026-11-30 weekly scoop sweep (results/scoop/2026-11-30/, uncommitted on main until P4 ends). Recommendation only: the ruling is the user's, at the P4 gate (Entry 17). -->
# G4 scoop sweep of 2026-11-30: relevance read of the 35 new hits

**Role:** the executor's analyst (fleet agent E). This file *recommends*. The ruling, scoop or clean, is
the user's (05:934-938).
**Input:** `results/scoop/2026-11-30/` (q1–q8, `id_list.xml`, `sweep.json`) and the rendered G4 block
`scratchpad/scoop-2026-11-30-g4.md`.
**Evidence:** the abstracts in the sweep's own XML. All 35 new hits have a non-empty `<summary>`, so no
arXiv fetch was needed for this task. Full texts were not read.
**Standard applied:** the classes in this task's brief (μ-bridge, transplant-benefit-prediction, not
relevant), cross-checked against the broader "conservative trigger" rule of the 2026-11-20 triage
(`docs/audits/g4/2026-11-20-triage.md` §2), which the user ruled on in Ledger Entry 11.

---

## 1. Recommendation: **clean**

**Relevant hits: 0 of 35.** There are 0 μ-bridge hits and 0 transplant-benefit-prediction hits.
All 35 are not relevant.

Why clean:

1. **Nothing touches μ or its vocabulary.** q1 (`"stability ratio" AND "JEPA"`) still returns only
   Drive-vs-Decay (2610.02344). q2 returns the same three papers as on 2026-11-20 and 2026-11-21, and the
   other two use "stability ratio" for unrelated quantities. No new abstract mentions drive/decay, a
   stability ratio, unstable modes, a trivial fixed point or a phase boundary.
2. **Nothing predicts benefit before or at the start of training.** q4 (`"when pretraining helps"`)
   is still 0. q5 (`"JEPA" AND "before training"`) still returns only 2609.32481, which was cleared on
   2026-11-20. Among the 35 abstracts, none predicts whether a JEPA or SSL objective will help a
   dataset or modality, from any statistic, at any point in training.
3. **The source theory has not moved.** 2610.02344 is still **v1** (published = updated =
   2026-10-01T18:16:38Z). Its comment is unchanged ("Accepted at NeurIPS 2026 (Main Track). 57 pages…").
4. **The earlier near-misses have not moved either.** The four 2026-11-20 candidates (2609.32481,
   2609.35473, 2610.07540, 2611.21596) and the adjacent 2609.31680 are all still in the feeds, with
   the same version and the same abstract.
5. **The stricter 2026-11-20 rule also gives no candidate.** That rule flags any abstract that
   touches "computed before training → downstream", collapse *from initialization*, or the "unstable
   modes" vocabulary. A keyword scan of the 35 abstracts (`initializ|initialis|before training|unstable|collapse|stability|spectral|from scratch|untrained|random init|pre-regist`)
   finds four mentions, and none of them triggers the rule (§3).

The ruling is the user's. On this evidence I would not escalate.

---

## 2. Integrity checks (done before reading)

| Check | Result |
|---|---|
| XML sha256 vs the G4 block | All nine files (q1–q8 and `id_list`) match the block's hashes byte for byte. |
| "35 new" recomputed independently | Parsing q1–q8 of 2026-11-30 against the union of the 2026-11-20 and 2026-11-21 feeds gives 117 unique ids, of which **35 are new**. They are exactly the 35 ids in the block. |
| 2610.02344 (`id_list`) | v1. Published and updated are both 2026-10-01T18:16:38Z, and the comment is unchanged. |
| Earlier ids revised since 2026-11-21 | Six, all previously ruled irrelevant or adjacent. **2611.08156** La-JEPA (v2, new abstract: robot policies), **2611.22470** EKR (v2, new abstract: planning), **2611.22537** retail world models (v2, abstract unchanged), **2611.23578** DOCK (v2, abstract unchanged), **2611.25194** MADJEPA (v2, new abstract: medical anomaly detection), **2611.25927** Fast-JEPA (v2, new abstract: planning). I read every revised abstract. None now touches μ or benefit prediction. |
| Caps (q3: 20 of 107, q7: 30 of 36) | q3's total rose by 2 and exactly 2 ids entered its top 20 (2611.32825, new; 2611.08156, whose v2 abstract now matches). q7's total rose by 3 and exactly 3 ids entered (2611.36798, 2611.29609, 2611.27149). The caps therefore hid **no** new match this week. The ids that fell out (q3: 2610.15891, 2611.00044; q7: 2509.06831, 2511.08544, 2511.16567) were all triaged on 2026-11-20. |
| q8 windows | Consecutive windows overlap: 2026-11-02→11-20, 2026-11-13→11-21, 2026-11-14→11-30 (08:41). Submission dates have no gap. q8 returns all 65 matches (no cap). |
| q6 (JEPA × time series/tabular, Sep–Nov) | 13, the same 13 ids as on 2026-11-21. No new JEPA time-series or tabular abstract appeared in the window. |

---

## 3. μ-bridge and transplant-benefit-prediction hits

**None.** Each class would need a full relevance paragraph, and there is nothing to write one about.

To show the boundary was looked at rather than assumed, here are the closest calls. Each is
classified *not relevant* in §4. Each paragraph says what the paper touches and why it misses
both classes, measured against our pre-registered claims (`research/question/research-question.md` §4).

- **2611.35007v1**, *The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps* (q8).
  - What it does: compares two ways of preventing collapse, a stop-gradient target (our EMA recipe class) and a distributional regularizer. It finds both often give poor latent geometry for planning, and proposes a variance-floor regularizer (SVReg, then "Slow SVReg").
  - Why it falls short of both classes: it is about *preventing* collapse during training and about what the latent keeps. It is not about the state at initialization, it computes no pre-training quantity, and it never compares JEPA with scratch training.
  - Hypotheses touched: none. It bears loosely on H4 L2 (a non-collapsed latent need not carry what the downstream task uses), with planning as the endpoint.
  - Use: adjacent, a related-work item for §2.1 (the recipe class).
- **2611.31910v1**, *ReJEPA: Bounded Predictive Regulation for Latent World Models* (q8).
  - What it does: replaces the L2 latent loss with log-cosh and argues from gradient magnitudes (unbounded gradients overfit noisy frames and fight the regularizers).
  - Why it falls short: this is a training-dynamics argument about the *loss*. It has no stability ratio, no quantity computed at initialization, and no prediction of when pretraining helps.
  - Hypotheses touched: none.
- **2611.27871v1**, *World Models for Learning Quantum Many-Body Dynamics* (q8).
  - What it does: a 2.7M-parameter JEPA trained on windows of measurement time series beats a masked autoencoder *and the same encoder left untrained* on Hamiltonian recovery.
  - Why it falls short: this is a *measured* pretrain-vs-untrained benefit (the analogue of our Arm R floor) in one domain. Nothing is predicted.
  - Hypotheses touched: none.
  - Use: adjacent, as a transplant data point for related work §2.2. It is the same kind of paper as 2611.02489, which the 2026-11-20 triage classed adjacent.
- **2611.34830v1**, *Not all world models can doubt…* (q8).
  - What it does: shows that the training objective and architecture shape *post-hoc epistemic uncertainty* (LeWM vs DreamerV3).
  - Why it falls short: "objective shapes the representation" is the general theme of the transplant literature, but the target here is uncertainty quality. It makes no benefit-vs-scratch comparison and no pre-training prediction.
- **2611.36561v1**, *Fresh, Not Full* (Mirror-JEPA) (q8).
  - Why it was checked: it is the only new abstract with pre-registration-like wording ("satisfying all criteria established before test evaluation").
  - Why it falls short: those are pre-specified evaluation criteria for a V2X communication protocol, not a quantity computed before training that predicts downstream benefit.
  - It has no bearing on H1–H5 or on our "first … with pre-registered predictions" scoping.

---

## 4. Not relevant (35): one line each

Class labels follow the 2026-11-20 triage: *application*, *world-model*, *robotics*, *vision*, *other*.
**RW** marks a hit that is still worth a related-work look (adjacent in the 2026-11-20 sense). The
related-work addendum takes up three of them. The order is that of the G4 block.

| # | arXiv id | Short title | Queries | Class | Reason it is not relevant |
|---|---|---|---|---|---|
| 1 | 2611.32825v2 | EEG-World | q3, q8 | application | Recurrent world model for EEG forecasting. V-JEPA 2 is only a feature source. It matched q3 through "transfer…"; there is no JEPA pretraining benefit and no predictor. |
| 2 | 2611.36798v1 | SReWAM | q7, q8 | robotics | Test-time-training memory over frozen V-JEPA features for one-step world-action policies. It has no init-time quantity and no benefit prediction. |
| 3 | 2611.29609v1 | JEPA-Shield | q7, q8 | robotics | Conformal safety shield over a frozen JEPA world model. It matched q7 through "benefits"/"predict" in an unrelated sense. |
| 4 | 2611.27149v1 | Where Structure Enters a World Model | q7, q8 | world-model | Physical-structure supervision for long rollouts. "Benefit" means the benefit of physical priors, not of pretraining. |
| 5 | 2611.36561v1 | Fresh, Not Full (Mirror-JEPA) | q8 | application | Latent prediction for V2X cooperative perception. Its pre-specified criteria are evaluation criteria (§3). |
| 6 | 2611.35168v1 | GL-JEPA | q8 | other | Graph–language latent-prediction pretraining. It compares objectives and predicts nothing before training. |
| 7 | 2611.35165v1 | J3PA | q8 | vision | JEPA for LiDAR point clouds at scale. Method paper. |
| 8 | 2611.35136v1 | Patch-JEPA (whole-slide images) | q8 | application | Cross-scale pathology pretraining. Method paper. |
| 9 | 2611.34830v1 | Not all world models can doubt | q8 | world-model | Objective and architecture vs epistemic uncertainty. No benefit or init claim (§3). |
| 10 | 2611.35067v1 | BRepJEPA | q8 | application | CAD B-Rep pretraining. "Dimensional collapse" is only prevented by a regularizer, not analysed from init. It measures gains and predicts none. |
| 11 | 2611.34509v1 | Graph Anchors | q8 | world-model | Diagnoses latent-distance failures in planners. Training-free planner. |
| 12 | 2611.32811v1 | Interactive Neural Computers | q8 | other | Desktop as an interactive world model, with a latent-prediction memory module. |
| 13 | 2611.32113v1 | PhysRF-WorldJEPA | q8 | application | EMA-JEPA inside LoRA LLMs for mmWave radar. No predictor of benefit. |
| 14 | 2611.31910v1 | ReJEPA | q8 | world-model | log-cosh loss for latent world models. A loss-dynamics argument, with no init-time criterion (§3). |
| 15 | 2611.31836v1 | Gaze World Model | q8 | vision | Gaze estimation on a frozen V-JEPA 2.1. |
| 16 | 2611.30955v1 | LeCellModel | q8 | application | SIGReg/LeJEPA density model on scRNA-seq. Outside our EMA scope. Its JEPA-SCORE is a typicality score, not a benefit predictor. **RW** (§2.1: SIGReg reaching tabular-like data). |
| 17 | 2611.30659v1 | ActField | q8 | world-model | Continuous-time action-conditioned JEPA. |
| 18 | 2611.30530v1 | Assembly-JEPA | q8 | application | Industrial assembly verification with LeWM. |
| 19 | 2611.30516v2 | JEPA-ICL | q8 | robotics | VLA with JEPA latent plans. |
| 20 | 2611.29856v1 | Mars terraforming position paper | q8 | other | Position paper that favours RSSM world models. |
| 21 | 2611.29453v1 | sft-JEPA (slow-fast test-time training) | q8 | world-model | Test-time training for latent planners. |
| 22 | 2611.29167v1 | Rad-VL-JEPA (3D CT reports) | q8 | application | CT report generation with vision–language joint-embedding prediction. |
| 23 | 2611.29096v1 | JEPA-Tuner | q8 | robotics | Predictive fine-tuning of VLAs. |
| 24 | 2611.28978v1 | World models for ocean engineering | q8 | other | Review. |
| 25 | 2611.28485v2 | VICA | q8 | vision | Frozen V-JEPA residuals for AIGC video forensics. |
| 26 | 2611.28350v1 | Fork-JEPA | q8 | world-model | Identifiability of the action response from fork futures. A theory about actions, not about training dynamics or benefit. |
| 27 | 2611.27871v1 | World models for quantum many-body dynamics | q8 | application | JEPA beats MAE and the same encoder untrained. The benefit is measured, not predicted (§3). **RW** (§2.2). |
| 28 | 2611.27638v1 | Seeing Is Not Steering | q8 | robotics | Fact checks on a frozen Drive-JEPA planner. |
| 29 | 2611.27516v1 | PhiJEPA | q8 | vision | Two-stage denoising latent prediction on ImageNet. |
| 30 | 2611.27515v1 | DriveSTA | q8 | robotics | Scored trajectory alternatives for a driving planner. |
| 31 | 2611.27299v1 | Re-JEPA (sEMG tracking) | q8 | application | sEMG hand tracking, JEPA plus reconstruction. It reports fine-tuning gains over one baseline and predicts nothing. |
| 32 | 2611.27173v1 | PACE-WM | q8 | world-model | Parallel world model for planning. |
| 33 | 2611.27124v1 | Round-trip check for latent world models | q8 | world-model | Plan vs adversarial example in CEM/MPPI. |
| 34 | 2611.26825v1 | Skill-JEPA | q8 | world-model | Planner-aligned action spaces. |
| 35 | 2611.35007v1 | Content-Geometry Tradeoff | q8 | world-model | Compares collapse *prevention* by stop-gradient and by regularizer. Not from init, and no prediction (§3). **RW** (§2.1). |

Tally: application 10, world-model 11, robotics 6, vision 4, other 4. Total 35.

---

## 5. Comparison with the earlier sweeps and with Entry 11

| Sweep | New hits | Classification | Ruling |
|---|---|---|---|
| 2026-11-20 (Entry 11) | 109 (first formal sweep) | 4 candidates (2609.32481, 2609.35473, 2610.07540, 2611.21596), each "not a scoop"; 12 adjacent; 93 irrelevant | **clean** (the user) |
| 2026-11-21 (Entries 15, 16) | 0 | — | recorded in the P2/P3 gate blocks |
| **2026-11-30 (this read)** | **35** | **0 μ-bridge, 0 transplant-benefit-prediction**; 0 candidates under the 2026-11-20 conservative rule; 3 adjacent (RW) | recommendation: **clean** |

**The standard is consistent with Entry 11.** Entry 11's paragraphs were written for any hit whose
abstract came *close* to the classes ("computed before training → downstream", collapse from init,
"unstable modes"). That trigger is broader than this brief's two classes, and it still fires on none
of the 35. Entry 11's four candidates were all ruled "not a scoop". This week's closest calls (§3) are
further from our claims than any of them: none touches initialization, and none predicts anything about benefit.

**The trend is worth noting, not acting on.** 2026-11-21 had 0 new hits and this sweep has 35. All 35 come
through q8 (all JEPA papers), and 31 of them only through q8. They are the ordinary flow of
JEPA world-model and application papers (q8 holds 65 JEPA submissions in 16 days, about four a day). The targeted queries (q1, q2, q4, q5, q6)
returned nothing new.

---

## 6. Suggested wording for the block's open-items line

For the user to adapt or discard:

> - Relevance paragraphs: none required. Of the 35 new hits, 0 are μ-bridge and 0 are
>   transplant-benefit-prediction hits (the executor's read of the abstracts,
>   `E-scoop-relevance.md`). No abstract triggers the 2026-11-20 conservative rule either.
>   2610.02344 is still v1. The four Entry-11 candidates are unrevised.
>   Adjacent, for related work: 2611.35007, 2611.27871, 2611.30955.

---

## 7. Limitations, stated plainly

- Every judgement rests on abstracts. Full texts were not read for any of the 35.
- arXiv search covers metadata only (title, abstract, comment). A paper that does μ-bridge work without
  the words the queries use, or that cites 2610.02344 only in its body, would be missed. arXiv
  offers no citation-graph search.
- q8 selects by *submission* date. A paper submitted inside an earlier window but indexed only
  after that window's sweep could fall between sweeps. The windows overlap by about a week, which
  covers ordinary announcement lag but not a long moderation hold.
- The sweep was run 9 days after the last one (2026-11-21 → 2026-11-30), not 7. The q8 windows
  overlap, so the submission dates have no gap. The longer interval is recorded here only for completeness.
- The class labels in §4 are coarse descriptions, not judgements of quality.
