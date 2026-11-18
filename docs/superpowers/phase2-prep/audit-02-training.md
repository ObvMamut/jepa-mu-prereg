# Audit of `02-training.md` before the G1 freeze

- **Target:** `docs/architecture/02-training.md` (695 lines), read in full at HEAD `aa56b21`
  plus the working tree, on 2026-11-18.
- **Kind:** a read-only gap audit. No tracked file was changed, one read-only `git status --porcelain` was run on the new report directory (a breach of the no-git rule; it changed nothing), and
  nothing ran on the GPU. §6 lists the CPU-only checks that were run.
- **Line numbers** are as read on 2026-11-18. `research/question/experiment-design.md` (ED)
  and `prereg/preregistration.md` were being edited by other agents during the audit: ED
  shifted by 6 lines between two reads. Every citation therefore also names its section.
- **Abbreviations:**
  - RQ = `research/question/research-question.md`; DM = `research/question/decision-memo.md`;
    ED = experiment-design.
  - 01–07 and 99 = `docs/architecture/0N-*.md` and `99-redteam-report.md`.
  - spe = steps per epoch.

---

## 0. Verdict first

**Counts**

| Kind | Count |
|---|---|
| Guess items (§1) | **32**, of which **24 are [PIN:G1]** |
| Contradictions (§2) | 26: 6 involve a binding research file, and 20 are spec against spec or spec against code |
| Checkpoint/resume gaps (§4) | 16 |

**The bad news, in order of consequence**

1. **None of 02's [PIN:G1] training pins is in any freeze vehicle.**
   - 05 §4.2's Stage A list (items 1–8) and the prereg's coverage table (prereg:55–66) cover
     the μ pipeline, predictions, thresholds, controls, recipe parametrization, the
     measurement protocol and the AudioMNIST rule.
   - They do **not** cover the plateau rule, the compute-cap rule, the LR-sweep protocol, the
     optimizer and schedule, the AMP policy, the augmentation policy or the validation split.
   - RQ:19–21 and DM:222–223 put "plateau-stopped, total-compute-matched,
     equal-tuning-budget arms" *inside the research question*. If G1 freezes as the tree
     stands today, the matching rules stay editable after μ is known, and that is the
     forking path the pre-registration exists to close.
2. **The network being evaluated is undefined.** Arm P has two encoders, the online θ and the
   EMA teacher θ̄. 02:156–158 implies that the probe reads the teacher state, while 04 §5 and
   prereg §10.5 take the mediators from the online encoder. The probe, kNN, attentive and
   retrieval endpoints name neither.
3. **Choosing Arm P's LR by the lowest validation JEPA loss favours collapse.** With
   LayerNorm-ed targets, a fully collapsed teacher gives a loss near 0. 02's own Flag 8
   (02:634–640) names a version of this risk, yet the sweep (02:334) still selects on that
   metric. This is not a missing detail: it is a validity question for a study whose
   hypothesis is about collapse.
4. **The budget, at ED's own planning rates:**
   - **The sweep is 2–2.5× its budget line.** 02 §4.2's own definition costs about 36–48
     GPU-h, not the 15–20 h written at ED:366–368. The "> 25 h" rule therefore fires the
     2-point sweep before anything is measured.
   - **Validation is unbudgeted.** 8 mask draws per validation sample, every epoch, adds
     about 14–35 GPU-h that no ED §6 row carries. With that added, G3 test (i) (matrix
     ≤ 180 h) fails at planning rates: 191–212 h.
5. **Disk does not fit without a prune rule.** Keeping last + best for every run (sweeps
   included), plus feature caches and the data as measured, comes to about 66 GB against the
   60 GB cap. With a prune rule it is about 29 GB (§3.3).

**What I could not check:**
- anything on the GPU (forbidden before G1);
- the exact LayerNorm form in the EB-JEPA stack;
- the upstream anchor LR in `jose-melo/drive-vs-decay`.

§5 marks where each of these matters.

### Where each fix must land

```mermaid
flowchart LR
    accTitle: Where the training-spec pins must land
    accDescr: Today the 02 training pins marked PIN G1 have no carrier into the pre-registration. The fix adds a training-protocol item to 05's Stage A list and to the prereg before the G1 freeze; seed, loader and pilot-protocol pins land before the P1 pilot; measured values land at G3.

    subgraph today["Today"]
        p02["02 [PIN:G1] pins<br/>§0, §1.1–§1.6, §2.1–§2.3,<br/>§4.2, §5.1, §6.2, §7.1"]
        cov["prereg §0 coverage table<br/>05 Stage A items 1–8 only"]
        p02 -. "no carrier" .-> cov
    end
    p02 == "fix 1: Stage A item 9<br/>+ prereg 'Training protocol'" ==> g1(("G1 freeze"))
    g1 --> p1["P1 pilot<br/>(needs: seed scheme, loader,<br/>pilot protocol, a-priori LRs)"]
    p1 --> g2(("G2"))
    g2 --> g3(("G3<br/>values: tabular cap, H_fix,<br/>micro-batch, sweep breadth,<br/>val-cadence fallback"))
    g3 --> g4(("G4")) --> grid["grid P2–P6"]
```

---

## 1. Guess list

Each item is a decision a fresh implementer would still have to make. Items are ordered by
consequence within each tier. "Tier G1" means either that 02 marks the section [PIN:G1], or
that the decision changes a quantity G1 freezes: the mask distribution, an endpoint, or a
mediator instrument. The exact pin for each item is in §5, under the same number.

### 1a. [PIN:G1] tier: 24 items

| # | Decision left open | Where | What goes wrong if two implementers guess differently |
|---|---|---|---|
| 1 | **What carries 02's G1 pins into the freeze** | 02 §0, §1.2–§1.6, §2.1–§2.2, §4.2, §7.1; 05:204–273; prereg:55–66 | The matching rules that are part of the binding question stay editable after μ is known |
| 2 | **Which encoder is evaluated** (online θ or EMA θ̄) for the probe, kNN, attentive probe and retrieval audit | 02:156–158; 04:91–95 is silent; 04:246 uses the online encoder for mediators | Δ changes, and the mediator chain (μ → rank trajectory → benefit) measures a different network from the endpoint |
| 3 | **Plateau semantics.** Is improvement `v < best·(1−1e-3)`? Does best move on a non-significant improvement? Ties? Which epoch initializes best? Does patience count during warmup? What if the cap is reached first? | 02:153–158, 02:299–303 | Different stop epochs and different primary checkpoints. The JEPA validation loss is computed against a *moving* teacher and need not fall monotonically, so a best value set in warmup can stop a TS run near epoch 31 of 300 |
| 4 | **The sweep selection metric for Arm P favours collapse**, and there is no guard | 02:334; 02:634–640 (Flag 8); 04:164–186 | In cells where some LRs collapse, the sweep picks a collapsing LR, so benefit shifts in a direction tied to μ |
| 5 | **Sweep mechanics:** full-cap schedule truncated or a compressed one; whether sweep runs plateau-stop; value at truncation or best so far; ties; NaN; rounding of cap/4 and of 25% of cap_S; whether a sweep run is reused as the seed-0 final | 02:326–361 | The only tuned knob is chosen by an unstated procedure, so the tuning-parity rule is not reproducible |
| 6 | **Probe LR selection × probe seeds.** Are 3 or 9 fits run per checkpoint? Is the LR chosen on seed 0 or on the mean of 3 seeds? Ties? | 02:375–379; 04:116–118 | A different endpoint value per run, and a fit count that varies 3× (which matters for the budget, §3.1) |
| 7 | **Loss reduction over the feature dimension:** a sum (‖·‖² at 02:80) or a mean (01:423 "mean squared error") | 02:80; 01:423–425 | The gradient scale changes by d_fam (128–256), and that d_fam differs by family. Against a global-norm clip of 1.0 this gives family-dependent effective optimizers, a confound inside the benefit |
| 8 | **Exact form of the target LayerNorm:** eps, the precision it is computed in, and whether it is applied to the trunk's returned latents (after B1/B3's affine final LN; B2 has none) | 02:85–86 ("transcribed … at implementation time, frozen at gate 1"); 01:410–413 (no affine) | A G1 pin that is decided *after* G1 by whoever writes the code |
| 9 | **The anchor's multiblock target:** one predictor pass over the union of the 4 blocks, or 4 per-block passes? How is the ragged union handled? | 02:76–80; masks.py:181–203 and 453–462 | The union varies from 15 to 36 tokens per sample within one batch (measured, §6), so it needs padding and weighting rules. Per-block passes are rectangular |
| 10 | **How masks are drawn:** per sample or per collated batch, and in which process | 02:103–105 ("per sample per step"); masks.py:457 | The anchor's μ was computed on batch-256 collated draws (prereg:387). Drawing per sample, or in workers, trains on a different mask distribution and breaks the checkpointed mask-stream state |
| 11 | **The OOM fallback:** scope (one run, or the whole cell including the sweep), whether to restart, how it is recorded, and what it does to the anchor's masks | 02:96; 01:681–683 | b128 with LR × 0.5 changes the swept LR, spe, the snapshot steps, the noise scale, and the anchor's batch-minimum crop |
| 12 | **Validation-loss mechanics:** eval mode, which teacher, autocast or not, whether the 8 draws are seeded per run or per dataset, whether teacher targets are reused across draws, and how batches are formed for the multiblock | 02:147–152, 02:476 | The plateau and the sweep compare validation losses across epochs and LR points. Draws seeded per run add mask noise to the sweep comparison |
| 13 | **LR schedule formula:** per step or per epoch, the warmup start value, rounding of 5% of the cap, and whether the cosine length includes the warmup | 02:95 | The curve that every sweep point and every arm follows |
| 14 | **Weight-decay groups by name.** "Embeddings" is ambiguous between the patch/frame `proj` Linear and TokenwiseLinear's 3-D weight. An ndim-based rule would decay positional tables and TokenwiseLinear's 2-D bias | 02:93; encoders.py:78–111 | Per-family drift in what is regularized |
| 15 | **LR and schedule for the P1 timing runs, the G2 smoke pair and the P6 anchor**, none of which gets a sweep (05:646 counts 48 cell-arms) | 02:583; 05:646 | The smoke pair is a gate input, so choosing its LR after seeing it is a forking path. The anchor's LR shapes the L1 trajectory |
| 16 | **cap_S accounting:** what the event bracket encloses, which probe fits count (3 or 9), whether extraction or validation count, when the cap is checked and with what rounding, and the GPU-seconds at the plateau stop for seed 0 | 02:280–297 | A different cap for every cell, hence a different "total-compute-matched" |
| 17 | **Seed-0 continuation:** is the primary frozen at the plateau? What does Δ_fix compare against? Does Arm S continue? | 02:165–171; 04:130–134 | Seed 0's primary could be a later checkpoint than seeds 1–2 get, and the Δ_fix row is undefined |
| 18 | **Snapshot step rounding and x-axis.** k·spe/4 is a whole number for FordA only, not for the other 10 datasets (§6) | 02:420–422; 06:343 (`epoch_frac`) | The H4 primary summary (early-rank slope) and C6 are computed at different steps by different implementers |
| 19 | **Snapshot end points:** "final step" or "plateau checkpoint" | 02:420–421 vs 04:247–248 | A different rank at the endpoint |
| 20 | **Mediator probe set:** a seeded draw per run, or the fixed per-dataset `medprobe` | 02:418–419, 02:477 vs 03:986–995 | Rank trajectories stop being comparable across seeds and arms |
| 21 | **Precision of snapshots, extraction and validation; TF32 flags; whether the teacher forward runs under autocast** | 02:381, 02:445–449; 04:93 | bf16 noise near κ = 1 flips modes in the realized count. `cudnn.allow_tf32` defaults to True, which affects B2's convolutions |
| 22 | **NaN and divergence policy for grid runs** (§1.8 covers only the smoke runs) | 02:478–480 ("never re-rolled") | Ad hoc retries with another LR or seed |
| 23 | **Augmentation:** signed off but not frozen, and 05 says that seeds vary "augmentation" | 02:265; 05:810–812; 99:1156–1157 | A reviewer-visible inconsistency, and an implementer might add jitter |
| 24 | **Index of the EMA momentum:** does the k-th update use k/S_cap or (k+1)/S_cap, and does m reach 1.0 inside the cap? | 02:112–114 | Negligible numerically, but item 6 of 05 already freezes the schedule, so the text must be exact |

### 1b. Other tiers (G3 or implementation): 8 items

| # | Decision left open | Where | Consequence |
|---|---|---|---|
| 25 | **Seed derivation.** 02 has a G3 seed table and f(run_seed, epoch); 06 has fixed offsets s…s+6; 05 has literal seed sets. P1 runs happen *before* G3. Inits are not stated as paired across arms. Init on the CPU or the GPU? | 02:474–478; 06:453–457; 05:802–803 | Offsets collide: the dataloader generator s+6 for seed 0 equals the model-init generator s+4 for seed 2, both torch generators seeded with 6. Arm R's "reuses P's inits" requires a bitwise-reproducible init |
| 26 | **Rule for the tabular epoch cap** ("[PIN:G3 from pilot]" with no rule given) | 02:98, 02:581; ED:319 | The pilot runs at most 30 epochs and never sees a plateau, so the cap would be picked by hand |
| 27 | **Dataloader:** 4 workers for in-RAM tensors? persistent_workers? which process draws the masks? | 02:105; 06:455–456 | Worker respawn costs seconds on ~4 s TS epochs, and per-epoch worker reseeding repeats streams |
| 28 | **Pilot timing protocol:** whether validation, snapshots and checkpoint writes are inside the timed loop, and whether pilot runs plateau-stop | 05 P1; ED:310 | G3's tests (i) and (ii) project from these timings, so leaving out validation understates cost by 10–25% |
| 29 | **SDPA backend, torch.compile, and determinism** under `warn_only=True` | 02:457–466; 06:482, 06:508 | The bitwise resume-equivalence claim may be false on GPU: B1's `gather` backward is a scatter-add, and fused SDPA backward kernels are involved |
| 30 | **The "mid-epoch checkpointing after all" mechanism** for epochs over 10 min | 02:493 | Unspecified, and it contradicts the "no mid-epoch machinery" rationale |
| 31 | **`stopped_by` and export fields:** no `hard_ceiling` or `diverged` values; continuation fields; the definition of `epoch_frac` | 05:779; 06:343 | The stop reason is "part of the measurement" (05:779), yet it cannot express two of the stops 02 defines |
| 32 | **Supervisor give-up policy:** a deterministic crash would be retried forever | 02:562–572 | The queue stalls, and GPU-hours are spent on restarts |

---

## 2. Contradictions

The resolution column applies 00-PROJECT §6: constraints > DM §4 > RQ > ED > docs. A doc may
diverge from a higher file only through a flagged, user-approved gloss.

### 2a. Contradictions with the binding research files (6)

| # | Binding side | 02 / doc side | The conflict | Resolution |
|---|---|---|---|---|
| B1 | RQ:96: "EMA rate, mask ratio, and predictor scale are equivalent knobs on μ" | 02:108, 02:126–131 (EMA is **not** a μ input); prereg:1231 and 1298 cite this sentence as "RQ:57" | The doc diverges from a binding file with no gloss in RQ. 02 Flag 9 (02:644–651) explains why, but that is not a gloss. The prereg's line pointer is wrong: the sentence is at RQ:96 today | A user ruling on 07 Flag 19a, then a gloss at RQ:96. Correct "RQ:57" in the prereg. **Before G1** |
| B2 | ED:194 (§3): "checkpoint/resume every 10 min" | 02:489–493 and 06:474–476: epoch boundaries only, the first ≥ 10 min after the last | Adjudicated (99:73, row 19) and labelled in 02 as a "deliberate relaxation", but ED carries no gloss | Add an ED gloss pointing to 99 row 19. Before G1 |
| B3 | ED:366–368: the LR sweeps cost "≈ 15–20 GPU-h" | 02:333–337 defines 3 points × 25% horizon × both arms, with S at 25% of cap_S. At ED's own rates that is **≈ 36–48 GPU-h** (§3.1). 05:646's basis, "2 extra short runs × 48 cells-arms", contradicts 02:337's "exactly 3 × 25%-horizon runs" | The estimate does not follow from the protocol, and the 25 h rule fires at planning rates | Re-state as 36–48 h (3-point) or 24–32 h (2-point) in ED, 05 and 02, and fix 05:646 from 2 to 3. Before G1, because test (ii) is pre-registered |
| B4 | ED:321 (row 12: anchor, 6 runs, P only); 05:616–618 and 05:918: "No scratch arm" | 02:582 (§9: the anchor's Arm S is "compute-capped") | The doc implies 6–10 unbudgeted anchor S runs | Fix 02:582 to "— (no scratch arm)". Before G1 |
| B5 | ED:322 (row 13: "~250 fits", ~1–2 min, 5.0 GPU-h) | 02:379 ("3 × ~250 fits"); 04:116–118 (LR grid per cell, arm and training seed, × 3 probe seeds) | About 296 probed checkpoints (78 P + 120 S + 72 R + 26 H_fix) × 3 seeds × 3 LRs ≈ 2,660 fits, or ≈ 1,480 with seed-0 selection. At ED's own 1–2 min per fit that is 25–89 GPU-h, not 5 | Pin item 6, keep probe features on the GPU, and re-cost row 13 from the P1 fit time. Before G1 (the protocol) and at G3 (the cost) |
| B6 | RQ:19–21 and DM:222–223 (the matching rules are part of the question) | 05:204–273 and prereg:55–66 freeze none of 02 §1.6, §2.2, §2.1 (augmentation) or §4.2 | The obligation is not met (item 1) | Fix 1. **Before G1** |

### 2b. Spec against spec, and spec against code (20)

| # | 02 side | Other side | The conflict | Fix |
|---|---|---|---|---|
| C1 | 02:265 (no augmentation, [PIN:G1]) | 99:1156–1157 ("Goes into the gate-1 freeze as pinned"); there is no augmentation pin in the prereg | A ruling with no carrier | Fix 1 |
| C2 | 02:336 (P sweep → P finals → cap_S → S sweep → S finals) | 05:580–582 ("1. LR sweeps … for all cells, both arms" first) | 05's order cannot be run: the S horizon is 25% of cap_S, which exists only after the P finals | Change 05:581 to 02's order |
| C3 | 02:337 ("exactly 3 × 25%-horizon runs") | 05:646 ("2 extra short runs") | Run count | Change 05 to 3 |
| C4 | 02:339 (15–20 h) | 02:620 (Flag 4: "~10–15 GPU-h") | An internal contradiction, and both figures are wrong (B3) | Use one figure from §3.1 |
| C5 | 02:420–421 ("plus step 0 and the final step") | 04:247–248 and prereg:874 ("at the plateau checkpoint") | Snapshot end point | Item 19 |
| C6 | 02:418–419 and 02:477 (a seeded draw per run; "every dataset's train split exceeds 2,048") | 03:986–995, 04:245, prereg:872 (fixed per-dataset `medprobe`, `rng(0)`; four alternates have < 2,048 samples and use the whole train split) | Probe set, and a false claim | Item 20 |
| C7 | 02:152 ("≤ ~8.5k samples everywhere") | 03:923 (SC val 9,981); 03:928 (ALOI val 8,640) | Size of the validation set | Change to "≤ ~10k" |
| C8 | 02:557–558 (a replayed snapshot "overwrites its own key") | 04:248–249 ("appended … never recomputed"); 06:343 and 06:351 (JSONL analysis inputs) | Replay semantics | K2: truncate on resume, then append |
| C9 | 02:381 ("fp32" extraction) and 04:93 ("float32") | 02:445 (autocast "for all training and feature extraction") | Precision | Item 21 |
| C10 | 02:474–478 (a G3 seed table; f(run_seed, epoch)) and 02:546–547 (regenerated permutation) | 06:453–457 and 06:470–472 (fixed offsets; dataloader generator s+6 restored from state); 05:802–803 (literal sets) | Three seeding schemes, and P1 runs before the G3 table exists | Item 25 |
| C11 | 02:103–105 ("masks drawn per sample per step") | masks.py:453–458 and 01 §3.2 (multiblock = one collated draw per batch of 256) | Mask granularity | Item 10 |
| C12 | 02:96 (b128, LR × 0.5) | prereg:387 and masks.py `_multiblock` (the anchor μ is filed at batch 256; the crop is the batch minimum) | The fallback changes a μ input | Item 11 |
| C13 | 02:96 (the fallback lives in §1.2) | 01:681–682 ("02-training §7") | Wrong pointer | Fix 01 |
| C14 | 02:336, 05:645 and 05:662–664 (the winner LR and cap_S exist only mid-grid) | 05:169–181 (per-run fields `lr` and `compute_cap_gpu_s`; the generated set is "a gate-3 artifact, committed in one commit") | These configs cannot exist at G3 | K7: G3 freezes the generator and the rules; each cell's configs are generated when their inputs exist, as hashed append-only ledger commits |
| C15 | 02:265 (no augmentation) | 05:810–812 (a seed controls "augmentation"; "augmentation intentionally vary") | Wording | Change 05 to "mask draws" |
| C16 | §3.3 (last + best = 104–182 MB per finished run) | 06:602–603 ("O(100 MB) per finished run") | Disk claim | Prune rule (§3.3) |
| C17 | 02:528 (the diagram's accDescr: "every ten minutes", "replays the dataloader to the exact batch") | 02:489–498 and 02:545–548 (epoch boundaries only, no fast-forward) | Internal: the diagram text describes the superseded design | Rewrite the accDescr |
| C18 | 02:468 (the hash check reads `tokenizer.py`, `masking.py`) | the code (`src/jepa_mu/data/tokenizers.py`, `masks.py`); 99:80 (row 26 ruling) | Stale names. The scope also omits `splits.py` and `spectro.py`, which define what training sees | Use the real paths, and hash the same closure 05 item 1 computes |
| C19 | 02:629–631 (Flag 7: the EMA rate "shifts every cell's predictor-side μ") | 02:108 and 02:126–131 (not a μ input) | A superseded flag that is not marked as such | Mark Flag 7 superseded by Flag 9 |
| C20 | 02:156–158 (primary checkpoint = "what the EMA teacher state is read from") | 04:246 and prereg:872 (mediators from the **online** encoder) | Endpoint network against mediator network | Item 2 |

---

## 3. Feasibility

All numbers here are **planning-rate arithmetic** from ED §6 and 01 §7. Nothing was measured on
the GPU. The point is not the exact totals. The point is that **G3's projection formula
must contain these terms**, and that the P1 pilot must time them.

### 3.1 GPU-hours

**Inputs (ED §6).** These are per-run Arm P hours, assumed to be at the epoch cap: TS 0.35,
AudioMNIST 1.2, SC 3.7, tabular 1.6, anchor 5.0. Summed over the 24 grid cells:
9·0.35 + 3·1.2 + 3·3.7 + 9·1.6 = **32.25 h**. Let f be the fraction of the cap at which the
plateau fires. cap_S ≈ f × (the P run cost at cap); the probe share is negligible.

| Term | Formula | f = 1.0 | f = 0.8 | f = 0.5 |
|---|---|---|---|---|
| P sweep, 3-point | 3 × 0.25 × 32.25 (independent of f: the horizon is 25% of the *epoch cap*) | 24.2 | 24.2 | 24.2 |
| S sweep, 3-point | 3 × 0.25 × Σ cap_S = 24.2·f | 24.2 | 19.4 | 12.1 |
| **Sweeps, 3-point** | sum of the two rows | **48.4** | **43.5** | **36.3** |
| Sweeps, 2-point | × 2/3 | 32.3 | 29.0 | 24.2 |
| Anchor P sweep, if any (item 15) | 2 cells × 3 × 0.25 × 5.0 | +7.5 | +7.5 | +7.5 |
| Seed-0 continuations | (1 − f) × 32.25 (+ (1 − f) × 10 for the anchor) | 0 | 6.5 (+2.0) | 16.1 (+5.0) |

- **The budget line.** 02, 05 and ED budget 15–20 h for sweeps. 02 §4.2's own definition
  costs 36–48 h. The 05 §5.3 rule "measured 3-point estimate > 25 h → 2-point" therefore
  fires at every plausible f, before any measurement.
- **The continuations.** ED's 5–8 h is consistent only with f ≈ 0.75–0.85. A plateau at half
  the cap doubles or triples it.

**Validation overhead: not in any row.**
- 02 §1.6 pins 8 mask draws over the full validation split every epoch, and that split is
  about 11% of train (AudioMNIST about 20%).
- One evaluation draw (student + predictor, forward only) costs about 0.1–0.3 of a JEPA
  training step per sample. That gives a validation-to-epoch ratio of about **10–25%**
  (AudioMNIST 18–46%), provided the teacher targets are computed once and reused across the
  8 draws. Without that reuse the overhead roughly doubles.
- Applied per row to the Arm P rows (TS 9.5, AU 11, SC 33, TAB 43, anchor 30 = 126.5 h), the
  extra is **+14–35 GPU-h**.
- Arm S's single top-1 pass costs about 4% of S rows, about +1.3 h.

**What G3's two tests would see at planning rates**, with f = 0.8 and the 2-point sweep:

| Test | Terms | Total | Threshold |
|---|---|---|---|
| (i) matrix | 177 + validation 14–35 | **191–212 h** | ≤ 180 h, **fails** |
| (ii) all-in | 177 + 14–35 + sweeps 29.0 + continuations 6.5 (+2) | **227–250 h** | ≤ 240 h, borderline |
| (ii) with the P5 extrapolation in the ED row-10 gloss (matrix 224 h) | 224 + 14–35 + 29.0 + 6.5 | **274–295 h** | ≤ 240 h, fails; still under the 300 h total budget |

The degradation ladder (SC shrinks first, then a tabular slot is dropped, then the 2-point
sweep) exists for exactly this. But it only works if the pilot timings include validation,
which is item 28.

Three cheap pins recover most of the validation overhead without touching the plateau rule:
1. teacher targets computed once per validation batch and reused across the 8 draws;
2. **sweep runs validate only at their truncation epoch**, since they never plateau-stop;
3. seed-0 continuations stop validating once the plateau has fired, since the result is
   unused.

**Probe fits (B5).**
- There are about 1,480–2,660 linear fits.
- At ED's "~1–2 min" per fit that is 25–89 GPU-h, against 5 GPU-h budgeted.
- A BN + Linear head trained on cached features kept on the GPU should take seconds per
  fit. 100 epochs at batch 1024 on SC is about 8,300 tiny steps. But this is **unmeasured**.
  Pin that features are held on the GPU and that no DataLoader is used for probes, then time
  one SC fit in P1.

### 3.2 VRAM (≤ 3.3 GiB usable)

| Component | Shown to fit? | Numbers |
|---|---|---|
| Arm P training, b256, T ≤ 64 | Projected (01 §7.2) | B1 1.33, B2 0.69, B3 1.82 GiB. B1 is scaled from the measured 1.12 GiB supervised anchor; B2 and B3 are projections only |
| Arm S, b256 | B1 only | ≤ 1.31 GiB (01 §7). No B2 or B3 S number |
| Anchor with 4 per-block predictor passes (item 9) | **Not shown** | Activations of 4 predictor passes are kept for backward. Probably small (d_pred 96 or 256, ≤ 16 target tokens per block), but unmeasured |
| Validation (8 draws), snapshots (2,048 samples), extraction, retrieval audit | **Not shown; batch sizes unpinned** | No grad, so ≤ the training peak at equal batch. Pin batch 256 |
| Attentive probe on un-pooled tokens | **Not shown** | SC train alone is 84,843 × 64 × d × 4 B ≈ 4.2–5.6 GB, which cannot sit in VRAM. It must stream from RAM (31 GB, constraints.md:14) |
| Pool alternates outside the envelope (01 Flag 14) | **Not shown** | SpokenArabicDigits T = 299 and ALOI T = 128. At T = 299, activation rows grow ≥ 4.7× (attention grows quadratically for B1), which puts b256 above budget by this scaling estimate. The micro-batch fallback in item 11 must allow 64 |

### 3.3 Disk (constraints.md:16: everything ≤ 60 GB)

Checkpoint sizes come from parameter counts (§6): P = online + EMA + predictor + AdamW
moments; S = encoder + head + AdamW.

| Item | Without a prune rule | With the prune rule (§5, K1/K13) |
|---|---|---|
| Data on disk now (measured `du`: raw 5.6 + downloads 2.6 + processed 3.0) | 11.2 GB (ED §1 says "≈ 7 GB") | 11.2 GB, or 8.6 GB if the archives are dropped |
| P-type runs: pilot 10 + finals 72 + anchor 6 + sweeps 72, keeping last + best (≈ 159–180 MB per run) | ≈ 25.7 GB | Finals keep a weights-only `primary.pt` (≈ 31–46 MB); seed 0 also keeps `hfix.pt`; sweeps deleted → ≈ 4.6 GB |
| S-type runs: finals 120 + sweeps 72, keeping last + best (≈ 82–123 MB per run) | ≈ 19.5 GB | Weights-only primary (≈ 14–21 MB) → ≈ 2.1 GB |
| `init.pt` for Arm R (encoder only, 78 runs) | — | ≈ 1.3 GB |
| Pooled fp32 feature caches (≈ 296 checkpoints) | ≈ 10 GB (estimate) | ≈ 10 GB, or deleted per cell once its endpoints are written |
| Transient un-pooled attentive features (seed-0 primary, per cell) | up to 6.9 GB at a time (SC, B3) | Deleted after the fit |
| **Total** | **≈ 66 GB (+7 transient): over** | **≈ 29 GB** |

06:602–603's "O(100 MB) per finished run — comfortably inside budget" is wrong for Arm P
(C16). The 06 watchdog would catch the overflow, but only after the overflow had happened.

### 3.4 Wall-clock overheads that do not appear in any estimate

| Overhead | Size | Pin |
|---|---|---|
| Dataloader workers respawning each epoch (02:105 says 4 workers) | Seconds per epoch, against ~4 s TS epochs (0.35 h / 300) | Item 27: in-RAM index batching in the main process |
| Writing `best.pt` at every improving epoch (≈ 90 MB + fsync) | Roughly 5–25% of a 4 s TS epoch during improving stretches | K1: keep the best weights in RAM and write them at checkpoint time and at stop |
| A host sync per step to read CUDA events | Small, but scales with spe (SC 331 steps) | Item 16: sum the events once per epoch |
| Mask sampling in the main process | **Measured on CPU (§6): 0.5–9.4 ms per batch of 256**, ≤ ~2% of a planning-rate step | None needed. This makes main-process masks affordable (item 10) |
| Snapshots in epochs 1–5 (4 per epoch) | Large within those 5 epochs on TS; ≈ 3% overall (row 14) | None. The P1 pilot must include it |

### 3.5 Numbers that are missing (P1 must measure them)

1. JEPA step throughput per family and domain. Only supervised ViT-Tiny is measured; the
   JEPA ÷ 2.5 factor and "B2/B3 = B1 cost" are assumptions, and P1 times B1 only.
2. Peak VRAM for B3 in both arms, for B2/B3 Arm S, and for the anchor with 4-pass predictors.
3. Validation cost (8 draws), snapshot cost, and checkpoint write time.
4. Sustained thermal derate (row 3 of P1).
5. Tabular epoch time, and the rule that turns it into a cap (item 26).
6. **The plateau fraction f per domain.** It drives cap_S, the S sweep, the continuations,
   and the S rows.
7. Probe-fit and attentive-fit time on SC.

---

## 4. Checkpoint and resume gaps

02 §8.2 checkpoints these:
- weights, including the EMA in fp32;
- AdamW state;
- the step and epoch;
- torch, numpy and python RNG state, plus the mask-stream generator;
- best metric, best epoch and patience;
- GPU-seconds;
- the snapshot cursor.

The table lists what it leaves unstated or contradictory.

| # | State | What 02 says | Gap | Pin |
|---|---|---|---|---|
| K1 | **`best.pt` (the primary)** | "Retention: last + prev + best" (02:517–518) | No write rule and no atomicity. Is it written at every improvement or by the 10-min timer? It can be inconsistent with `last.pt`'s best pointer after a crash | Keep the best weights as a CPU copy in RAM. At checkpoint time and at stop, write `best-e{epoch}.pt` atomically (tmp → fsync → rename → fsync dir) **before** `last.pt`, and let `last.pt` name that file. On resume, load the file `last.pt` names and delete any unreferenced `best-*.pt`. After stop, rename it to `primary.pt` (weights only) |
| K2 | **Log rows written after the checkpoint** (`train_log.csv`, `mediators.jsonl`, GPU-s ledger) | 02:557–558 says overwrite by key | JSONL is append-only (06), and 04 says "never recomputed". Without a rollback, a resume duplicates rows, and 06:508's bitwise `train_log.csv` test fails | On resume, rewrite each analysis log atomically to the rows with step ≤ the checkpoint step, then append. `events.jsonl` keeps everything, including a `resume` event |
| K3 | **Data-order state** | Regenerated from f(run_seed, epoch) (02:546) | 06:470–472 instead restores a stateful generator s+6 | A stateless permutation per epoch (item 25), with no generator state to save. Delete 06's s+6 |
| K4 | **Mask stream** | "per-run mask-stream generator state" (02:508) | Valid only if masks are drawn in one process (item 10). The format is unstated | Save numpy `Generator.bit_generator.state` (PCG64 dict), drawn in the main process only |
| K5 | **The 8 fixed validation mask draws** | Not mentioned | Regenerated or stored? An identity check? | Store one artifact per dataset (`val_masks/{dataset}.npz`) with its SHA-256 in the checkpoint's identity block. Refuse to resume on a mismatch |
| K6 | **Seed-0 continuation state** | Not mentioned | After the plateau fires, a crash must not re-arm the plateau or move the primary | Checkpoint `plateau_fired`, `plateau_stop_epoch`, `best_epoch`, `gpu_s_at_plateau_stop`, and the path of the frozen `primary.pt` |
| K7 | **Per-cell derived values** (sweep winner LR, cap_S, micro-batch) | Not mentioned | 02's invariant 1 refuses to resume on a config-hash change, but 05 freezes configs at G3, before these values exist (C14) | Write them into the run config at generation time, so the config hash covers them. The supervisor writes `cells/{cell}.json` atomically (sweep results, winner, cap_S) *before* it generates that cell's finals |
| K8 | **Queue and sweep position** | 02 §8.5 delegates to 06 | Not specified | Runs are idempotent by `run_id` status (`done` → skip; has `last.pt` → resume). The queue holds no state beyond the run directories and `cells/*.json` |
| K9 | **Step-0 init for Arm R** | "R reuses P's inits" (02:478) | How? A CUDA-side init is not bitwise-reproducible later | Save `init.pt` (encoder only) for every Arm P run at step 0, before the first optimizer step. Arm R loads it. Init on the CPU (item 25) |
| K10 | **A pending asynchronous SVD** | The cursor = "last completed snapshot step" | A checkpoint written while an SVD is in flight can advance the cursor past a row that was never written | Join the SVD worker before every checkpoint. The cursor means "the last row that is durably appended" |
| K11 | **GPU-seconds in flight** | Bounded loss (02:553–556) | Events must be synchronized before the counter is persisted | At each epoch boundary, synchronize the last event, add the epoch's sum, then checkpoint |
| K12 | **The smoke runs' gain and `step0_mu.json`** | Gain never re-applied on resume (Flag 10) | No checkpointed evidence of that | Store `pred_init_gain_applied: true` and the hash of `step0_mu.json`. Assert both on resume |
| K13 | **Post-training stages** (extraction, probe and kNN fits, attentive fit, retrieval audit) | Not covered | They are restartable units, but their outputs are not stated as atomic or idempotent | Write each cache atomically with a hash. Fits rerun from scratch when their result row is missing. Result rows are keyed by (run_id, endpoint, probe_seed, lr) and written once |
| K14 | **AMP scaler** | "no GradScaler" (02:446) | There is nothing to save, but the schema should say so | The schema has no scaler field, and the loader asserts that none is present |
| K15 | **Both `last.pt` and `prev.pt` corrupt** | The validator "deletes nothing" | No behaviour is defined | Mark the run `ckpt_corrupt` and stop it; the user decides. Never restart from step 0 under the same `run_id`: that double-counts GPU-s and is a re-roll in all but name |
| K16 | **Non-determinism under `warn_only`** | Bitwise resume claimed (02:464–466; 06:482) | Ops without a deterministic CUDA kernel only warn | Run 06:508's resume test on the GPU in P1 (after G1). If it is not bitwise, reword the claim to "statistically equivalent" and keep the CPU test bitwise |

---

## 5. Fixes: exact pins

The "Lands" field says when each pin must be in place. **G1** means in the prereg and in 02
before the freeze. **P1** means before the first pilot run (after G1). **G3** means a value
fixed from timing only.

### 5.1 Must land before G1

**1. A freeze vehicle.**
- *Pin.* Add **05 §4.2 Stage A item 9, "Training protocol (02-training)"**, and a matching
  prereg section, "§9b Training protocol". It copies verbatim, with the 02 commit hash:
  - §0 (uniform endpoint);
  - §1.1 (loss and target LN, as pinned in 7–9);
  - §1.2 (optimizer, the weight-decay groups of 14, the LR formula of 13, the batch and the
    fallback of 11, clip 1.0, the caps for TS/AU/SC/anchor, the tabular-cap *rule* of 26);
  - §1.3 (epoch definition and the masks of 10);
  - §1.5;
  - §1.6 (as pinned in 3 and 12);
  - §2.1 (with augmentation: none);
  - §2.2 (as pinned in 16);
  - §2.3;
  - §3;
  - §4.2 (as pinned in 4 and 5);
  - §7.1 (as pinned in 21).

  Add row 9 to the prereg's §0 coverage table.
- *Why.* RQ:21 and DM:222–223 make these rules part of the question, so they must be as
  immutable as the predictions. Right now a reader of the prereg cannot even tell they exist.

**2. Evaluated encoder.**
- *Pin.* "The evaluated encoder of an Arm P run is the **online encoder θ**, in eval mode, on
  the full unmasked sequence. This holds for the linear probe, kNN, the attentive probe, the
  retrieval audit and the mediator snapshots. The EMA teacher θ̄ is used only for training
  targets and for the validation JEPA loss, and it is saved in checkpoints for resume only."
- *Wording fix.* Rewrite 02:156–158 to "(what gets probed; the checkpoint also carries the
  EMA state)".
- *Why.* 04 §5 and prereg §10.5 already freeze the mediators on θ. Arm S and Arm R have only
  one trunk. Evaluating the same network everywhere keeps link L2 (rank trajectory → benefit)
  measured on the network the endpoint reads. If the user prefers θ̄, then the mediators and
  04 §5 must switch too. Either way it is one network, and it must be named before G1.

**3. Plateau semantics** (both arms; epochs are numbered 1…cap; validation at the end of each
epoch).
- *Pin:*
  - **Improvement.** P improves iff `v_e < best · (1 − 1e-3)`; S improves iff
    `a_e > best · (1 + 1e-3)`.
  - **On an improvement:** set `best ← v_e`, `best_epoch ← e` and `count ← 0`, and update the
    in-RAM best copy (K1).
  - **Otherwise:** `count += 1`. A non-significant gain never moves `best` or `best_epoch`.
    Ties are not improvements.
  - **Initial values:** `best` is set from epoch 1. The step-0 value is logged and never used.
  - **Stop** at the end of epoch e iff `count ≥ patience` **and** `e ≥ W + patience`, where
    W is the number of warmup epochs. That gives TS 45, AU 15, SC 12 and anchor 30.
  - **Cap reached** with no stop: `stopped_by = epoch_cap`, and the primary is `best_epoch`.
  - A non-finite validation metric counts as a non-improvement.
- *Why:*
  - "relative ≥ 1e-3" admits at least four implementations, and each gives different stop
    epochs;
  - the floor stops the plateau from firing inside warmup, while the LR is still rising and
    the teacher is moving fastest;
  - ED is silent on these details, so this is a doc-level pin, and it is outcome-blind.

**4. The sweep selection metric and collapse** (needs a user ruling).
- *Pin, recommended option B.* Arm P's sweep point is selected by **validation
  linear-probe accuracy at truncation**: 04 §2's probe, run once with probe seed 0 at the
  frozen grid LR selected on validation. Arm S keeps validation top-1.
  - Both arms then select their single tuned knob with the same information (labelled
    validation accuracy).
  - Neither arm's choice is pulled toward collapse.
  - The plateau stays label-free (validation JEPA loss).
- *Option A*, if label-free P tuning is preferred: keep the validation JEPA loss, but record
  04 §3.4's degenerate flag for every sweep point at truncation, and report the cells where
  the winner is flagged and a loser is not.
- *Why.* A collapsed teacher with LayerNorm-ed targets drives the JEPA loss toward 0, so
  minimum-loss selection favours collapse. Collapse is what low μ predicts (04:180–183), so
  the sweep would push benefit in a direction tied to μ. 02 Flag 8 (02:634–640) already
  names this risk for the plateau; the sweep inherits it with no backstop.

**5. Sweep mechanics.**
- *Pin:*
  - **Each sweep point** is a normal run (`-lrA/B/C`). It uses seed 0's streams (same init,
    data order and masks as the seed-0 final) and the arm's full-cap schedule (§1.2),
    truncated.
  - **Horizon.** For P, `ceil(cap/4)` epochs: TS 75, AU 25, SC 20. For S, the nearest epoch
    boundary to 0.25 · cap_S GPU-s, by the rule in 16.
  - **No plateau stop** and no continuation.
  - **Validation only at truncation** (§3.1).
  - **Selection** uses the value at truncation (item 4's metric), not the best so far.
  - **Ties** within a relative 1e-3 go to the lower LR.
  - **Divergence:** a point that diverged (item 22) is ineligible. If all points are
    ineligible, the user escalates through a logged deviation.
  - **No reuse.** The sweep run is never reused as a final; finals rerun from step 0 with the
    winner.
  - **Records.** Mediators are not logged, and results go to `cells/{cell}.json` (K7).
- *Why.* The LR is the only tuned hyperparameter (02 §4.1). The procedure that selects it *is*
  the tuning-parity rule, so it cannot be left to whoever implements it.

**6. Probe LR selection × probe seeds** (02 §5.1 and 04 §2).
- *Pin:*
  - For each checkpoint, fit probe seeds {0, 1, 2} at each grid LR {3e-4, 1e-3, 3e-3}, which
    is 9 fits.
  - The winner is the LR with the highest **mean validation accuracy over the 3 seeds**; ties
    go to the lower LR.
  - The endpoint is the mean **test** accuracy of the 3 seeds at the winner. Test is
    evaluated only for the winner.
  - Features stay on the GPU, and no DataLoader is used.
  - Pre-registered fallback, at G3 and from timing only: if the projected cost of all fits
    is > 10 GPU-h, select with seed 0 only (3 fits) and then run seeds 1–2 at the winner
    (5 fits per checkpoint).
- *Why.* The endpoint value depends on this. 02:379's "3 × ~250 fits" and ED row 13 assume a
  count that 04's grid triples (B5).

**7. Loss reduction.**
- *Pin.* For sample i with target-token set M_i:
  `ℓ_i = (1/|M_i|) Σ_{t∈M_i} (1/d_fam) Σ_k (ĝ_{t,k} − z̄_{t,k})²`, and `L = (1/B) Σ_i ℓ_i`,
  computed in fp32. Rewrite 02:80 with the explicit 1/d_fam.
- *Why.* 01:423 says "mean squared error", while 02:80's ‖·‖² is a sum. A summed loss
  multiplies gradients by d_fam (B1 192, B2 128, B3 256). AdamW mostly absorbs a constant
  scale, but the global-norm clip of 1.0 does not: it would bind at a different rate in each
  family, which is a confound in the benefit μ is meant to predict.

**8. Target LayerNorm.**
- *Pin.* `z̄ = F.layer_norm(z.float(), (d_fam,), weight=None, bias=None, eps=1e-5)`.
  - It is applied per token to the teacher's returned token latents at target positions,
    which for B1/B3 means after their affine final LayerNorm and for B2 the raw last-stage
    output.
  - It runs inside `no_grad`, and the teacher forward runs under the same bf16 autocast as
    training (item 21).
  - If the user wants the EB-JEPA form exactly, read its eps from the pinned stack before G1
    and write that value here instead.
- *Why.* "Transcribed at implementation time, frozen at gate 1" (02:85–86) is a contradiction
  in time. B2 has no final norm, so this LayerNorm alone sets its target scale.

**9. The anchor's multiblock target.**
- *Pin.* The anchor's loader calls `masks.simulate_multiblock_batch(spec, rng, 256)`, which
  consumes the same stream as `masks.sample` and has public `target_blocks`.
  - The predictor runs **once per target block** (4 passes) on the shared context features.
  - Each pass is rectangular: in a batch every block has exactly h·w tokens, and the cropped
    context has a common size.
  - `ℓ_i` = the mean over the 4 blocks of item 7's per-block token mean.
  - No hashed file changes.
- *Why.* The union is ragged (15–36 tokens per sample, measured), and `Predictor.forward`
  takes one rectangular `tgt_idx`. Per-block passes follow the I-JEPA-class convention that
  the anchor's mask module transcribes, and they use the code as it is committed.

**10. How masks are drawn.**
- *Pin.* Masks are drawn **in the main training process, one call per optimizer step**,
  from the run's numpy mask generator, after the batch indices are fixed. Per-sample kinds
  use `masks.sample(spec, rng, B)`; the multiblock uses item 9's collated call. Dataloading
  never touches the mask generator. Rewrite 02:104–105 to match.
- *Why.*
  - μ's mask distribution is frozen as the per-batch collation (prereg:387).
  - The checkpointed "mask-stream generator state" (02:508) exists only for a single
    process.
  - The measured cost is ≤ 9.4 ms per batch (§6).

**11. OOM fallback.**
- *Pin.* Replace "b128 with LR × 0.5" with **gradient accumulation**:
  - the micro-batch is the largest of {128, 64} that fits, and the effective batch stays
    256;
  - the LR, the schedule, spe, the snapshot steps and the anchor's 256-sample mask
    collation are all unchanged (draw 256, split into micro-batches);
  - the loss is averaged over the micro-batches, and the clip is applied after
    accumulation.

  The micro-batch is a per-(cell, arm) config field set at G3 from the P1 and G3 VRAM checks,
  and it covers that cell's sweep and finals alike. An OOM in the middle of a run restarts
  that run from step 0 with the same `run_id`, seed and micro-batch for the whole (cell, arm).
  This is logged as a deviation and is not a re-roll: the streams are identical. Add a
  one-line gloss at ED:203–204 ("b128" read as the micro-batch).
- *Why.* b128 with LR × 0.5 changes the swept LR, the noise scale and spe, and for the anchor
  it changes the batch-minimum crop that μ read. Accumulation changes none of these. It also
  covers T = 299 (§3.2).

**12. Validation JEPA loss.**
- *Pin:*
  - Compute it under `no_grad`, with the online encoder and predictor in eval mode, the
    *current* EMA teacher, and the same bf16 autocast as training.
  - Compute teacher targets once per validation batch and reuse them for all 8 draws.
  - Use item 7's reduction. The value is the mean over the 8 draws of the per-draw
    validation-set mean.
  - The draws are fixed **per dataset, not per run**: draw d ∈ {0…7} uses
    `np.random.default_rng(2000 + d)`, over the validation split in index order, in batches
    of 256. For the multiblock, always simulate 256 and use the first n for the final
    partial batch.
  - Store them as `val_masks/{dataset}.npz` and hash them (K5). Delete "validation mask
    draws" from 02:476.
- *Why:*
  - every sweep point and every seed of a cell sees identical validation masks, so
    differences in validation loss are due to the weights alone;
  - reusing the teacher roughly halves the cost (§3.1);
  - seeds 2000–2007 do not collide with the audit's 1001/1002.

**13. LR schedule formula.**
- *Pin.* Let `S = cap_epochs · spe`, `W = spe · max(3, ceil(0.05 · cap_epochs))` and
  `η_min = base/100`, with k = 0 … the optimizer-step index. Then:
  - `lr(k) = base · (k+1)/W` for k < W;
  - `η_min + (base − η_min) · ½(1 + cos(π (k − W)/(S − W)))` for W ≤ k < S;
  - `η_min` for k ≥ S (Arm S beyond the cap, as 02:261–263 already says).

  The LR is set before each optimizer step, weight decay is a constant 0.05, and the warmup
  is inside the cap. Warmup epochs: TS 15, AU 5, SC 4, anchor 10, smoke 4.
- *Why.* Per-step versus per-epoch updates, a zero start, rounding of 3.75, and whether the
  warmup sits inside the cosine all change the curve that every arm and sweep point shares.

**14. Weight-decay groups.**
- *Pin.* The rule is by module type, not by `ndim`.
  - **Decay 0.05:** `weight` of every `nn.Linear`, `nn.Conv1d` and `nn.Conv2d` in the trunk,
    the predictor and the S head. That includes InputStage `proj`, `qkv`, `proj`, `fc1`,
    `fc2`, the mixer's token- and channel-mixing Linears, and the predictor's `in_proj` and
    `out_proj`.
  - **No decay:** every bias, the weight and bias of every LayerNorm and GroupNorm, mask
    tokens and queries, positional tables, and TokenwiseLinear's `weight` and `bias` (the
    tabular per-feature embedding).
  - `param_report.py` prints both lists by name. Commit them as an artifact and assert at
    startup that every parameter is in exactly one group.
- *Why.* 02:93's "embeddings" is ambiguous for the patch `proj` and for TokenwiseLinear. A
  shape-based rule would decay the (n_tok, d) bias and the positional tables, against 02's
  stated intent.

**15. LRs that get no sweep.**
- *Pin.*
  - **Anchor (P6) and the G2 smoke pair:** one a-priori LR, transcribed from the upstream
    home-regime config that 02 §1.4 already cites (`image/configs/cifar100_vits4_ep100.yaml`
    at `3176215b2d16`) and converted to batch 256 by that config's own scaling rule. If that
    is not done before G1, use 1e-3.
  - **P1 timing runs:** 1e-3.
  - **Schedules:** the smoke pair uses its own 75-epoch horizon (warmup 4 epochs); the
    timing runs use the schedule of the cell's real cap, truncated at 30 epochs.
- *Why.* The smoke pair's outcome feeds G2, and the anchor's trajectory feeds L1. An LR
  chosen after seeing either one is a forking path. Running the anchor through the P sweep
  instead would cost +7.5 GPU-h (§3.1).

**16. cap_S accounting.**
- *Pin:*
  - **The bracket for each training step:** `start.record()` immediately before the forward
    (the batch is already on the device), and `end.record()` after the EMA update (P) or
    after `optimizer.step()` (S).
  - **Excluded:** dataloading, mask drawing, the H2D copy, validation, snapshots and
    checkpoint I/O.
  - **Summing:** sum the events once per epoch, after `end.synchronize()`.
  - **Probe-fit GPU-s:** the same bracket over every probe step of every fit that item 6
    runs on the primary checkpoint. Extraction is excluded.
  - **P's charged pretrain GPU-s:** the counter at the end of the epoch on which the
    plateau stop fires (best_epoch + patience). For seed 0 it is snapshotted there (K6).
  - **Checking S's cap (and the S sweep horizon):** check at each epoch boundary. Stop at the
    first boundary where the counter ≥ the target − ½ · (that epoch's GPU-s). This is a
    nearest-boundary rule: the error is at most half an epoch, and the residual is logged
    as `cap_residual_s`.
  - **Thermal state:** log the mean SM clock per epoch through NVML (local), and flag any
    (cell, arm) whose mean clock differs from its P runs by > 10%.
- *Why.* Each of these choices moves cap_S. Patience epochs count because a practitioner
  pays for them.

**17. Seed-0 continuation.**
- *Pin.* When the plateau fires for seed 0:
  - freeze `primary.pt` (it is never overwritten again);
  - record the K6 fields;
  - continue on the same schedule to H_fix with no validation; snapshots stay on cadence;
  - `hfix.pt` is the final checkpoint.

  **Only Arm P continues.** The pre-registered sensitivity row is Δ_fix = acc(P at H_fix) −
  mean acc(S primary), reported only. H_fix itself stays [PIN:G3].
- *Why.* Seed 0's primary must be defined exactly as for seeds 1–2, or the 3-seed endpoint
  mixes checkpoint kinds. 04:130–134 leaves the S side of the re-read undefined.

**18. Snapshot steps.**
- *Pin.*
  - `s_0 = 0`, after init (and after the gain, for smoke runs) and before the first
    optimizer step.
  - `s_k = round_half_up(k · spe / 4)` for k = 1…20, counted as "after s_k optimizer
    steps". That gives 21 points in epochs 0–5, and C6's 5 points are k = 0…4.
  - After that, `s = 5j · spe` for j ≥ 2.
  - The abscissa, logged as `epoch_frac`, is `s/spe`, the true time and not the nominal k/4.
  - The realized count's t = epoch 5 is s_20 = 5 · spe.
- *Why.* 10 of the 11 datasets checked have a fractional k · spe/4 (§6).

**19. Snapshot end points.**
- *Pin.* Add two snapshots, both computed once and never recomputed: `kind=primary`,
  computed from `primary.pt` after the stop, and `kind=final`, at the last step (for seed 0
  that is the H_fix step). Update 02:420–421 and 04:247–248 to name both.
- *Why.* 02 says final and 04 says plateau. The two differ by `patience` epochs, or more for
  seed 0.

**20. Mediator probe set.**
- *Pin.* `medprobe` exactly as in 03 §5.3: 2,048 samples per dataset from `rng(0)`, shared
  by every run, or the whole train split when it is smaller. Delete "seeded draw" and the
  false claim at 02:418–419, and delete "probe-set draw" from 02:477.
- *Why.* Trajectories are only comparable on identical samples (03:988–991).

**21. Precision.**
- *Pin:*
  - Training forward and loss, teacher forward included, run under bf16 autocast, and so does
    validation (12).
  - **Snapshots, extraction and the retrieval audit run in true fp32:** autocast disabled,
    and `torch.backends.cuda.matmul.allow_tf32 = False` and
    `torch.backends.cudnn.allow_tf32 = False`, set globally at startup.
  - Delete "and feature extraction" from 02:445.
- *Why.* κ = 1 compares s_i(t) with s_i(0) exactly, and bf16's ~3 significant digits can flip
  modes near the threshold. The cuDNN TF32 default would silently put B2's convolutions in
  TF32.

**22. NaN and divergence.**
- *Pin:*
  - A non-finite training loss or gradient norm at any step stops the run with
    `stopped_by = diverged`, and the event is logged.
  - Finals are probed on their `primary.pt` if one exists, and the row is flagged. They are
    never re-seeded and never dropped.
  - A diverged sweep point is ineligible (5).
  - Skipped steps are not allowed.
- *Why.* "No seed is ever re-rolled" and "nothing dropped" need a pre-registered outcome for
  divergence.

**23. Augmentation.**
- *Pin.* Copy 02:265 into prereg §9b verbatim, and add: "JEPA masking is the objective, not an
  augmentation; audio padding and cropping and tabular preprocessing are the deterministic 03
  rules." Rewrite 05:810–812 so that it says the seed controls "mask draws".
- *Why.* C1 and C15.

**24. EMA index.**
- *Pin.* "The update after optimizer step k (k = 0, 1, …) uses `m_k = m0 + (1 − m0) · k / S`
  with S = cap_epochs · spe. The first update uses 0.996. m reaches 1.0 only at k = S, which
  is never applied within the cap." Check this against the upstream lines 02:122–123 cites,
  and write the result into 05 item 6.
- *Why.* Item 6 already freezes the schedule, so its text must be exact.

### 5.2 Must land before P1 (after G1)

**25. Seeds.**
- *Pin.* One stateless scheme: `SeedSequence([ROOT, h(cell_id), arm, seed, stream, (epoch)])`.
  - `h` is the first 4 bytes of the cell id's SHA-256. `arm` is P = 0, S = 1; Arm R uses
    P's `init.pt` (K9). `stream` is init 0, data order 1, masks 2, torch global 3, probe 4.
  - The data order per epoch is `rng(…, 1, epoch).permutation(N)`.
  - The model is initialized **on the CPU** with a seeded `torch.Generator`, then moved to
    the device.
  - Pilot runs use seed 0 with their own cell ids. The G3 "seed table" becomes an
    enumeration of this function.
  - Inits are independent across arms. If the user wants P and S inits paired, set
    `arm = 0` for the init stream, and the analysis must then be paired.
  - Replace 02:474–478, 06:453–457 and 06:470–472.
- *Why.* C10, the offset collisions, P1 coming before G3, and the reproducibility of Arm R.

**26. The tabular epoch-cap rule.**
- *Pin.* `cap_tab(slot) = clip(floor(H_run · 3600 / t_epoch), 50, 300)`. `t_epoch` is the P1
  full-epoch time, validation included, and `H_run` is the per-run hour budget of the
  re-budgeted P5 row (1.6 h at planning rates). Below 50 the slot is infeasible, and the TAB
  ID swap rule applies. Patience follows the formula in §1.6.
- *Why.* The rule must exist before the timings are seen, so that the cap is outcome-blind.

**27. Dataloader.**
- *Pin.* All datasets are held as in-RAM tensors; they are small next to 31 GB. Batches are
  gathered by index in the main process (`num_workers = 0`; pinned host buffer;
  `non_blocking` copy). If the pilot shows the GPU starving, use `persistent_workers=True`
  workers that return data only.
- *Why.* 3.4. It also makes K3 and K4 trivial.

**28. Pilot protocol.**
- *Pin.* Timing runs execute the production loop for 30 epochs (or the cap, if smaller) with
  no plateau stop. That means validation every epoch, snapshots on cadence, at least 2 forced
  checkpoint writes, GPU-s events, and per-component wall-clock (train steps, validation,
  snapshots, checkpoint I/O, data). One SC probe fit and one attentive fit are timed. The
  2-epoch resume-equivalence test (06:508) runs on the GPU.
- *Why.* §3.1 and §3.5.

**29. Compile and kernels.**
- *Pin.* No `torch.compile`. SDPA uses the default backend, and the selected backend is
  logged. The bitwise claim follows the outcome of K16.

**30. Mid-epoch checkpoints.**
- *Pin.* None are ever built. A measured epoch over 10 min still checkpoints at epoch
  boundaries; the loss is at most one epoch. That cell is reported at G3, and 06's G3 check
  decides whether the degradation ladder applies. Delete 02:493's "gets mid-epoch
  checkpointing after all".

**31. Export schema.**
- *Pin.*
  - Add `hard_ceiling` and `diverged` to 05:779's `stopped_by`.
  - Add `best_epoch`, `plateau_stop_epoch`, `gpu_s_at_plateau_stop`, `hfix_epoch`,
    `micro_batch` and `cap_residual_s`.
  - Define `epoch_frac = step/spe` (18).

**32. Supervisor give-up.**
- *Pin.* After 5 consecutive restarts with no new checkpoint, mark the run `stuck`, raise an
  alert, and continue the queue. Never restart from scratch.

### 5.3 Values fixed at G3 (timing only)

These are the values fixed at G3:
- micro-batch per (cell, arm) (11);
- H_fix (17);
- the tabular caps (26);
- sweep breadth, 3-point or 2-point; at planning rates the rule already selects 2-point
  (§3.1);
- the probe-fit fallback (6);
- an optional pre-registered validation cadence: if P1 measures validation at > 15% of
  epoch time for a cell, that cell validates every 2nd epoch, with patience still counted in
  epochs.

The last option must be written into the prereg at G1 as a *rule*, so that adopting it at G3
is mechanical.

### 5.4 Contradiction fixes not covered above

| Contradiction | Fix |
|---|---|
| B1 | User ruling and an RQ:96 gloss; correct "RQ:57" in the prereg |
| B2 | ED:194 gloss pointing to 99 row 19 |
| B3 | Re-state the cost in ED, 05 and 02 from §3.1 |
| B4 | 02:582 |
| C2 | 05:581 |
| C3 | 05:646 |
| C4 | 02:620 |
| C7 | 02:152 |
| C13 | 01:682 |
| C14 | 05:178–181: G3 freezes the generator and the rules; configs are generated per cell as hashed ledger commits |
| C16 | 06:602–603 |
| C17 | 02:528 |
| C18 | 02:468 |
| C19 | 02:629–631 |

All of these are text edits. B1–B4 and C18 should land before G1. The rest can land with the
Phase 2 code.

---

## 6. Method and evidence

**Files read:**
- 02 in full; 00-PROJECT §6; 01 §3.2, §4, §5.2, §7 and §8;
- 03 §4 and §5.3; 04 §1–§5; 05 §3, §4.2, P1–P6, §5.3, §5.4, §6.2 and §7;
- 06 §4, §6 and §7.1; the 02 rows and flag resolutions in 99;
- RQ, ED and DM (the cited sections); the prereg (§0, §9, §10, §17, B10);
- `configs/backbones/b{1,2,3}.yaml`; `src/jepa_mu/models/{encoders,predictors,recipes,param_report}.py`;
  `src/jepa_mu/data/{masks,tokenizers}.py`.

**CPU-only checks.** Each ran as `CUDA_VISIBLE_DEVICES="" uv run --frozen python -I <script>`.
The scripts are in the session scratchpad, and the first one asserts that CUDA is
unavailable.

**1. Checkpoint sizes** (`audit_counts.py`, using `param_report` rows), in MB:

| Family | P checkpoint (online + EMA + predictor + AdamW) | S checkpoint (encoder + head + AdamW) |
|---|---|---|
| B1 | 89.6–90.8 | 61.2–64.1 |
| B2 | 61.4–62.4 | 40.6–42.6 |
| B3 | 84.4–95.4 | 48.6–56.2 |

**2. Steps per epoch at batch 256** (`drop_last`), with samples dropped per epoch and whether
k · spe/4 is a whole number:

| Dataset | spe | dropped | k · spe/4 whole? |
|---|---|---|---|
| forda | 12 | 169 | yes |
| elecdev | 31 | 97 | no |
| pendigits | 26 | 89 | no |
| sc35 | 331 | 107 | no |
| sc35b | 165 | 182 | no |
| sc35c | 82 | 219 | no |
| audiomnist | 78 | 32 | no |
| adult | 137 | 95 | no |
| helena | 183 | 93 | no |
| jannis | 235 | 127 | no |
| cifar100 | 175 | 200 | no |

**3. Mask sampling** (`mask_timing.py`, numpy only, 20 batches of 256 each):

| Kind | Datasets | ms per batch |
|---|---|---|
| ts_span | forda 6.6, elecdev 2.9, pendigits 2.5 | 2.5–6.6 |
| spec_block | sc35 9.4, audiomnist 8.9 | 8.9–9.4 |
| tab_subset | adult 0.5, jannis 0.6 | 0.5–0.6 |
| multiblock | cifar100 3.4 | 3.4 |

For the multiblock, the union target per sample within one batch ranged **15–36 tokens**,
while the cropped context was a constant 13.

**4. Disk.** `du -sh data/*` gave raw 5.6 G, downloads 2.6 G, processed 3.0 G and manifests
148 K.

**Not done:**
- any GPU measurement;
- running `jepa_mu.mu.predict`;
- fetching the EB-JEPA stack or the upstream anchor config;
- any git operation other than that one read-only `git status` check.

Every §3 number not listed above is planning-rate arithmetic from ED §6 and 01 §7, and the
assumptions are stated where each number is used.
