<!-- Controller triage of the 2026-12-01 gate-day scoop sweep (results/scoop/2026-12-01/, taken at the P4 gate per 05:1160-1161). Recommendation only: the ruling is the user's, at the P4 gate (Entry 17). -->
# G4 scoop sweep of 2026-12-01 (P4 gate day): relevance read of the 2 new hits

**Role:** the executor's analyst (the controller). This file *recommends*. The ruling, scoop or clean,
is the user's (05:934-938).
**Input:** `results/scoop/2026-12-01/` (q1–q8, `id_list.xml`, `sweep.json`), written by
`tools/scoop_sweep.py` at 03:5xZ on the laptop clock (about 347 s slow, so about 04:0xZ true UTC). The
G4 block was rendered by `tools/gate_block.py g4 --date 2026-12-01`.
**Evidence:** the abstracts in the sweep's own XML. Both new hits have a non-empty `<summary>`, so no
further arXiv fetch was made. Full texts were not read.
**Standard applied:** the same classes and conservative rule as the 2026-11-30 triage
(`docs/audits/g4/2026-11-30-weekly-triage.md`). That triage also recommended clean, and its ruling is
pending at this same gate.

## 1. Recommendation: **clean**

**Relevant hits: 0 of 2.** There are 0 μ-bridge hits and 0 transplant-benefit-prediction hits.

1. **The narrow queries are unchanged from 2026-11-30.** Comparing arXiv ids (the feed's own query-id
   URL differs between days and is ignored):
   - q1 (`"stability ratio" AND "JEPA"`): only 2610.02344.
   - q2 (`"stability ratio"`, cs.LG, 2026): 2604.21094, 2608.01997, 2610.02344, the same three as on
     2026-11-20, 2026-11-21 and 2026-11-30.
   - q4 (`"when pretraining helps"`): 0.
   - q5 (`"JEPA" AND "before training"`): only 2609.32481, cleared on 2026-11-20.
2. **The source theory has not moved.** 2610.02344 is still **v1**: `id_list.xml` gives `<updated>`
   2026-10-01T18:16:38Z, the same as at review 1.
3. **The conservative keyword rule finds nothing.** The pattern
   `initiali[sz]|before training|unstable|collapse|stabilit|spectral|from scratch|untrained|random init|pre-regist`
   matches 0 times in either abstract.

## 2. Relevance paragraphs

- **arXiv:2611.38023v1**, *When Do Composition Errors Change Decisions? Order Effects in Frozen
  Representations and World Models* (submitted 2026-11-24; q3, q8). It measures whether affine action
  maps, fitted one action at a time on frozen encoders (DINOv2, CLIP, SigLIP, MAE) and on two pretrained
  JEPA-style world models in Push-T, predict the effect of applying two actions in either order, and
  what the error costs in planning regret.
  - It computes no quantity before or at the start of pretraining.
  - It does not predict whether pretraining helps a dataset or backbone.
  - It does not mention a stability ratio or drive/decay modes.
  - **Not relevant.** It is world-model planning evaluation on frozen, already-trained models.
- **arXiv:2611.38780v1**, *LeMémoire: Memory-Conditioned JEPA World Models for Planning in Changing
  Worlds* (submitted 2026-11-28; q8). It is a method paper: a JEPA world-model predictor conditioned on a
  cross-episode memory of executed transitions, so that the planner adapts to hidden dynamics shifts
  without weight updates.
  - It reports planning success, not representation benefit.
  - It makes no prediction of pretraining benefit from any statistic.
  - **Not relevant.**

## 3. Integrity notes

- The sweep ran once for this UTC date; the tool refuses a second.
- 9 GET requests to the keyless arXiv Atom API, as the tool's docstring states.
- No benefit metric, interim table or P4 result was read for this triage.
