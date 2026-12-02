<!-- Agent triage (a subagent dispatched by the controller; the controller re-read the abstracts of the two closest calls, 2611.39709 and 2611.39990, and checked every cited id against the sweep XML or an earlier triage) of the 2026-12-02 gate-day scoop sweep (results/scoop/2026-12-02/, taken at the P5 gate). Recommendation only: the ruling is the user's, at the P5 gate. -->
# G4 scoop sweep of 2026-12-02 (P5 gate day): relevance read of the 20 new hits

**Role:** the executor's analyst. This file *recommends*. The ruling, scoop or clean, is the user's.
**Input:** `results/scoop/2026-12-02/` (q1–q8, `id_list.xml`, `sweep.json`). `id_list.xml` carries
`<updated>` 2026-12-02T22:34:12Z for the feed itself. No network access was used for this triage.
**Evidence:** the abstracts in the sweep's own XML. All 20 new hits have a non-empty `<summary>`. Full
texts were not read, and the judgements below rest on abstracts only.
**Standard applied:** the same classes and conservative rule as the 2026-11-30 and 2026-12-01 triages
(`docs/audits/g4/2026-11-30-weekly-triage.md`, `docs/audits/g4/2026-12-01-gate-day-triage.md`), plus the
stricter 2026-11-20 trigger: a hit gets a paragraph if it is a μ-bridge, a transplant-benefit-prediction
paper or a 2610.02344 follow-up, or if its abstract comes close enough (ambiguous wording, same
vocabulary) that the user should see it. The contribution under the pre-emption test is *μ (the per-mode
drive/decay stability ratio of 2610.02344) computed at initialisation, before any training, predicting
cross-domain JEPA transplant benefit (pretraining vs a supervised baseline on time series, audio and
tabular data), under pre-registration*.

## 1. Recommendation: **clean**

**Scoop candidates: 0 of 20. Adjacent (related-work worthy): 2. Irrelevant: 18.** There are 0 μ-bridge
hits, 0 transplant-benefit-prediction hits and 0 follow-ups of 2610.02344.

1. **The narrow queries are unchanged from 2026-12-01.** Sweep counts (`counts` in `sweep.json`):

   | q1 | q2 | q3 | q4 | q5 | q6 | q7 | q8 |
   |---|---|---|---|---|---|---|---|
   | 1 | 3 | 113 | 0 | 1 | 13 | 36 | 35 |

   - q1 (`"stability ratio" AND "JEPA"`): only 2610.02344.
   - q2 (`"stability ratio"`, cs.LG, 2026): 2604.21094, 2608.01997, 2610.02344, the same three as on every
     earlier sweep.
   - q4 (`"when pretraining helps"`): 0.
   - q5 (`"JEPA" AND "before training"`): only 2609.32481, cleared on 2026-11-20 (not a scoop).
   - q6 (JEPA × time series/tabular, Sep–Nov) and q7 (JEPA × predict × benefit): the same 13 and 36
     totals as 2026-12-01, with no new id in either.
   - All 20 new hits come through q3 (5 of them) and q8 (20 of them); 5 are in both.
2. **The source theory has not moved.** `watched_version` is 1, and 2610.02344 is still **v1** in
   `id_list.xml` (`<published>` and `<updated>` both 2026-10-01T18:16:38Z).
3. **The conservative keyword rule finds only incidental matches.** The pattern
   `initiali[sz]|before training|unstable|collapse|stabilit|spectral|from scratch|untrained|random init|pre-regist`
   matches 5 of the 20 abstracts: 2611.40377 (random initialization, collapse), 2611.41536, 2611.40543
   and 2611.39342 (collapse), 2611.39709 (untrained). I read each; §3 gives the reasons they are not
   relevant. A wider scan for `drive`, `decay`, `2610.02344` and "predict … benefit/help" matched nothing
   in the 20 abstracts. None mentions a stability ratio, drive/decay modes, collapse prediction at
   initialisation, or predicting when JEPA or SSL pretraining helps.
4. **Caps hid nothing.** q3 rose from 108 to 113 and exactly 5 new ids entered its top 20. q7 is
   unchanged at 36 (30 returned), so no new match could have been cut. q8 returns all 35 (no cap).
5. **Revised earlier ids.** One earlier id changed version since 2026-12-01: **2611.34509** (Graph Anchors,
   v1 to v2). It was irrelevant on 2026-11-30. I read its v2 abstract: a training-free planner for frozen
   latent world models. It still touches neither μ nor benefit prediction.

## 2. Relevance paragraphs (candidates under the conservative rule)

**None.** No new abstract is a μ-bridge, a transplant-benefit-prediction paper or a 2610.02344
follow-up, and none comes close under the wording test. §3 shows the closest calls so that the boundary
is seen to have been looked at.

## 3. Closest calls (not candidates)

- **arXiv:2611.39709v1**, *Persistence Floors: What Copying the Last Frame Already Scores in World-Model
  Evaluation* (submitted 2026-11-29; q8). **Adjacent, related-work item (evaluation methodology).**
  - What it touches: it argues that every world-model score has a trivial reference (copy the last
    frame), measures that floor on four released world models, and proposes *lift* = (v − floor) /
    (ceiling − floor), proved invariant to the read-out's normalisation. The abstract says the floor "is
    fixed by the encoder, the data and the read-out before any predictor is trained", and reports the raw
    score of an *untrained* predictor.
  - Why it is a near-miss on vocabulary: "fixed before any predictor is trained" and "untrained
    predictor" sit near our "computed at initialisation" and our untrained/random-init floor arm.
  - Why it is not a scoop: the pre-training quantity is a *score baseline* for evaluating a trained
    predictor, not a predictor of whether pretraining helps. It has no stability ratio, no drive/decay
    modes, no JEPA-vs-supervised comparison and no domain transplant. Its subject is image-latent world
    models (DINO-WM, JEPA-WM, LeWM).
  - Use: it is a precedent for reporting benefit as a lift over a trivial floor, which is the same kind
    of normalisation our R arm provides. It is worth a look when §2.2 or the eval spec is next edited.
    From the abstract alone, it does not affect H1–H5.
- **arXiv:2611.40608v1**, *SupplyChain-JEPA: Pretraining a Predictive World Model for Supply Chain
  Operations* (submitted 2026-11-30; q8). **Adjacent, related-work item (transplant data point).**
  - What it touches: JEPA pretraining on operational datasets and simulators (tabular and time-series-like
    records) with masks that follow real information gaps. "Pretraining excludes the data of these
    decisions", and on each of three decisions it beats a conventional baseline.
  - Why it is not a scoop: this is a *measured* pretrain-then-transfer benefit in one domain. Nothing is
    computed before training, nothing is predicted, and there is no stability analysis.
  - Use: the same kind of paper as 2611.02489, classed adjacent on 2026-11-20. It is a data point that
    JEPA transplant to operational tabular data is being tried.
- **arXiv:2611.40377v1**, *StepJEPA* (q3, q8). Matched the keyword rule twice ("from random
  initialization", "collapse"). Both uses are about a language-model reasoning method: it trains from
  random init on ProntoQA, and "collapse" means competing latent-reasoning methods failing at greater
  depth, beside a "collapse regularization" term. It computes nothing at initialisation and predicts no
  benefit. Irrelevant.
- **arXiv:2611.41536v1** (GOLeWM), **2611.40543v1** (LiND-JEPA), **2611.39342v1** (RS-JEPA). Matched on
  "collapse". In the first two it is a regulariser (SIGReg, subspace-specific regularisation) that
  *prevents* representation collapse in action-conditioned world models, with planning success as the
  endpoint. In RS-JEPA it is a hierarchy-of-planners result ("an optimistic self-model collapses a
  hierarchy … to its flat planner"). None analyses the state at initialisation. None is a drive/decay
  analysis. Irrelevant.
- **arXiv:2611.39990v1**, *Planning as Likelihood Evaluation: A Score-Based Theory of Joint-Embedding
  World Models* (q8). The only new abstract that calls itself a "theory" of JEPA models. It is a
  denoising-score-matching reading of the *planning cost*. It is not a training-dynamics theory, and it
  has no initialisation or benefit claim. It does not challenge the RQ's framing that 2610.02344 is the
  field's only quantitative JEPA dynamics theory. Irrelevant.
- **arXiv:2611.41319v2**, *Masking by Design* (q8). A component-conditioned mask for continued I-JEPA
  pretraining of SigLIP2 on UI screenshots improves macro F1 by 1.3 over random masking (three seeds).
  It is a mask-design effect that is *measured*, not predicted, on one image domain. It is of the same
  family as 2609.32481 (cleared on 2026-11-20), and it is not a scoop. Irrelevant (a loose neighbour on
  the mask-distribution input).
- **arXiv:2611.40012v1** (Heart-JEPA) and **2612.01209v1** (CardiacJEPA). Both measure cross-view or
  cross-cohort transfer of JEPA features in cardiac imaging ("transfer" is why q3 returned them).
  Transfer here means between views or cohorts of one modality, against other methods, and there is
  no scratch-vs-pretraining comparison in the abstracts and no prediction. Irrelevant.

---

## 4. Irrelevant (18): one line each

Class labels follow the 2026-11-20 triage: *application*, *world-model*, *robotics*, *vision*, *other*.
**RW** marks a hit still worth a related-work look. The order is that of the new-hits list in
`sweep.json`. The two adjacent hits (2611.39709, 2611.40608) are in §3 and in §5.

| # | arXiv id | Short title | Queries | Class | Reason it is not relevant |
|---|---|---|---|---|---|
| 1 | 2612.01209v1 | CardiacJEPA | q3, q8 | application | Cardiac surface representation. Cross-cohort transfer against Point-JEPA/Point-MAE, no scratch baseline, no prediction (§3). |
| 2 | 2611.41299v1 | SAEs on frozen V-JEPA | q3, q8 | vision | Sparse autoencoder over frozen V-JEPA 2 tokens. It matched q3 through "transferable". Interpretability only. |
| 3 | 2611.41048v1 | U-JEPA | q3, q8 | vision | Image-text alignment pretraining against CLIP. Method paper; "transferable" is generic. |
| 4 | 2611.40377v1 | StepJEPA | q3, q8 | other | Latent reasoning for language models. Keyword hits are incidental (§3). |
| 5 | 2611.40012v1 | Heart-JEPA | q3, q8 | application | Cross-view transfer in cardiac MRI. Measured, not predicted (§3). |
| 6 | 2612.01242v1 | Imagine, Don't Narrate (Social-JEPA) | q8 | world-model | A representation-predictive model of social interaction dynamics against generative models. No pretraining-benefit or init claim. |
| 7 | 2611.41696v1 | Platonic Reasoning | q8 | other | A language model reasons about a frozen modality encoder through a text-trained "Platonic JEPA". It has nothing to do with training dynamics or benefit prediction. |
| 8 | 2611.41561v1 | Blur2Dynamics | q8 | vision | Blur-to-video generation on a pretrained V-JEPA encoder. |
| 9 | 2611.41536v1 | GOLeWM | q8 | world-model | Object-centric JEPA world model. "Collapse" is prevented by SIGReg (§3). |
| 10 | 2611.41319v2 | Masking by Design | q8 | vision | Component-conditioned masks for UI pretraining. A measured mask effect on one domain (§3). |
| 11 | 2611.41220v1 | EO-JEPA | q8 | application | Earth-observation forecasting as latent world modelling. |
| 12 | 2611.41120v1 | ForeSay | q8 | robotics | Language read-out of a frozen V-JEPA 2-AC predictor for planning. |
| 13 | 2611.41017v1 | Four Logged Interactions | q8 | robotics | A frozen VLM with logged interactions against latent world models for control. |
| 14 | 2611.41001v1 | Measuring the Planner | q8 | world-model | Planner (CEM) share of failures in latent world model evaluation. |
| 15 | 2611.40543v1 | LiND-JEPA | q8 | world-model | Linear/nonlinear latent dynamics. "Collapse" regularised (§3). |
| 16 | 2611.39990v1 | S-JEPA (score-based planning) | q8 | world-model | A likelihood reading of the planning cost. Not a training-dynamics theory (§3). |
| 17 | 2611.39434v1 | SE-JEPA | q8 | world-model | Continual learning of predictors under environment shifts. |
| 18 | 2611.39342v1 | RS-JEPA | q8 | world-model | Recursive self-model planner. "Collapse" is a hierarchy result (§3). |

Tally: world-model 7, vision 4, application 3, robotics 2, other 2. Total 18.

---

## 5. Comparison with the earlier sweeps

| Sweep | New hits | Classification | Ruling |
|---|---|---|---|
| 2026-11-20 (Entry 11) | 109 | 4 candidates (2609.32481, 2609.35473, 2610.07540, 2611.21596), each "not a scoop"; 12 adjacent; 93 irrelevant | **clean** (the user) |
| 2026-11-21 | 0 | none | recorded in the P2/P3 gate blocks |
| 2026-11-30 | 35 | 0 candidates; 3 adjacent (RW); 32 irrelevant | recommendation: clean |
| 2026-12-01 | 2 | 0 candidates; 0 adjacent; 2 irrelevant | recommendation: clean |
| **2026-12-02 (this read)** | **20** | **0 μ-bridge, 0 transplant-benefit-prediction**; 0 candidates; **2 adjacent** (2611.39709, 2611.40608); 18 irrelevant | recommendation: **clean** |

The rise from 2 to 20 is the q8 window (2026-11-24 to 2026-12-02) catching a burst of 20 JEPA
submissions from 2026-11-24 to 2026-12-01. All 20 came through q3 or q8. The targeted queries (q1, q2,
q4, q5, q6, q7) returned nothing new.

The closest approach to our contribution is 2611.39709 (a baseline fixed before any predictor is
trained). It is an evaluation-normalisation paper in image-latent world models and does not touch
init-time stability or benefit prediction.

---

## 6. Suggested wording for the block's open-items line

For the user to adapt or discard:

> - Relevance paragraphs: none required. Of the 20 new hits, 0 are μ-bridge and 0 are
>   transplant-benefit-prediction hits (the executor's read of the abstracts). No abstract triggers the
>   2026-11-20 conservative rule. 2610.02344 is still v1. The four Entry-11 candidates are unrevised.
>   Adjacent, for related work: 2611.39709 (lift over a trivial floor), 2611.40608 (measured JEPA
>   transfer to operational tabular data).

---

## 7. Limitations, stated plainly

- Every judgement rests on abstracts. Full texts were not read for any of the 20.
- arXiv search covers metadata only (title, abstract, comment). A paper that does μ-bridge work without
  the words the queries use, or that cites 2610.02344 only in its body, would be missed. arXiv offers no
  citation-graph search.
- q8 selects by *submission* date. A paper submitted inside an earlier window but indexed only after that
  window's sweep could fall between sweeps. The windows overlap, which covers ordinary announcement lag
  but not a long moderation hold.
- q3 and q7 are capped (20 and 30 results). Their totals changed by +5 and 0, and the new q3 ids account
  for the +5 exactly, so no new match was hidden today. This does not rule out a match that sits below
  the cap from before.
- The class labels in §4 are coarse descriptions, not judgements of quality.
- No benefit metric, interim table or P5 result was read for this triage.
