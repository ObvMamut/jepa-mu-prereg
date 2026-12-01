# 02 — Training Spec: Arms P/S/R, Matching Protocol, Checkpoint/Resume

**Role:** training spec (implementation stage) · **Date:** 2026-11-09
**Binding inputs:** `research/question/experiment-design.md` (source of truth for arms,
budgets, endpoints, matching rules), `research/question/research-question.md` (H1–H5),
`research/question/decision-memo.md` §4, `research/constraints.md` (hardware truth).
**Companion:** `docs/architecture/01-model.md` (tokenizers §2, masks §3, families §4,
wrapper §5, μ pipeline §6, VRAM §7). Pins marked [PIN:G1]/[PIN:G3] follow the same
gate-1 / gate-3 freeze convention defined there.
**Citation discipline:** arXiv IDs only from `research/` files; nothing from memory.

This document specifies *how every run in the matrix is trained, stopped, matched,
evaluated, logged, and resumed after a crash*. The run counts, epoch caps, and GPU-hour
budget are experiment-design §6's and are not re-derived here.

---

## 0. The three arms and why the comparison is engineered this way

A benefit number Δ = acc(P) − acc(S) is only meaningful if nothing besides "was the
encoder JEPA-pretrained?" differs between the arms. Three failure modes from the
literature dictate three matching rules (experiment-design §4, binding):

1. **Stopping rule.** A fixed training horizon *masked* the tabular negative result until
   2609.25541 replaced it with plateau stopping — the stopping rule is part of the
   measurement. Both arms plateau-stop (§1.6, §2.3); a fixed-horizon re-read is a
   sensitivity analysis only.
2. **Compute budget.** If Arm P gets pretrain + probe compute and Arm S only its own
   training, "benefit" partly measures extra compute. Arm S is therefore **capped at Arm
   P's total** (§2.2).
3. **Tuning budget.** Undertuned baselines manufacture orderings (2003.08505). Each arm
   gets the identical, pre-registered tuning budget (§4) — and nothing else is tunable.

```mermaid
flowchart TD
    accTitle: Arms, compute matching, and the uniform endpoint
    accDescr: Arm P pretrains with JEPA, its measured compute defines Arm S's cap. All three arms, including the random-init floor Arm R, are evaluated through the identical frozen linear probe protocol, producing the per-cell benefit used by the hypotheses.

    sweepP["Arm P LR sweep<br/>3 points × 25% horizon, seed 0"] --> P["Arm P: JEPA pretrain<br/>3 seeds, plateau-stopped"]
    P -- "mean GPU-seconds<br/>(pretrain + probe fit)" --> cap["compute cap for this cell"]
    cap --> sweepS["Arm S LR sweep<br/>3 points × 25% of cap, seed 0"]
    sweepS --> S["Arm S: supervised from scratch<br/>5 seeds, plateau- or cap-stopped"]
    R["Arm R: random init<br/>(no training)"]
    P --> probe["identical frozen probe protocol<br/>LP(+BN) at final block, mean-pool, 3 probe seeds<br/>+ kNN secondary"]
    S --> probe
    R --> probe
    probe --> d["per-cell Δ and effect size d<br/>(consumed by H1–H5 per experiment-design §8)"]
```

**Arm P** — JEPA-pretrain the encoder unsupervised on the slot's train split, freeze,
linear probe. 3 seeds.
**Arm S** — the identical encoder trained supervised from scratch, compute-capped to Arm
P's total. 5 seeds (the noisier denominator of every benefit estimate, and cheap —
decision-memo change 4).
**Arm R** — random-init encoder + the same frozen probe: the "any features at all" floor
(cf. 2610.32067's random-init controls). ~Free.

**Uniform endpoint rule [PIN:G1 — endpoint definitions are part of the pre-registration,
04-evaluation §0].** *Every* arm is evaluated through the identical
frozen-probe protocol of §5: Arm S's supervised head is discarded at eval and a probe is
refit on its frozen trunk. Why: the primary endpoint is defined on the fixed probe layer
(final block, mean-pooled), and letting Arm S keep its own trained head while Arm P gets
a refit probe would mix "readout protocol" into Δ. For Arm S the distortion is small (its
head *is* a linear map on the same feature), and its raw supervised test accuracy is
logged as a secondary sanity number. Experiment-design does not state this explicitly —
Flag 1.

---

## 1. Arm P — JEPA pretraining

### 1.1 Objective and loss

One step: draw a mask per sample from the frozen domain distribution (01-model §3);
context encoder processes the context view (B1: visible tokens only; B2/B3: mask-filled
full sequence — 01-model §4.3); EMA teacher processes the full unmasked sequence under
`no_grad`; predictor receives visible-position features plus mask queries and outputs
predictions at masked positions;

> **L = (1/B) Σ_i (1/|M_i|) Σ_{t∈M_i} (1/d_fam) ‖ĝ_t − LN(z_t)‖²**, computed in fp32: an
> elementwise mean over feature dimensions and masked tokens per sample, then a mean over
> the batch

*Pinned by the pre-freeze closure (A17).* This is the "MSE at masked positions" of
01-model §4. A sum over d_fam would scale the gradient by 128–256, differently per family.

*Target LayerNorm (A18).* The target is `F.layer_norm(z.float(), (d_fam,), eps=1e-5)`,
with no affine parameters, applied to the teacher trunk's returned latents (after the
trunk's own final norm), under `no_grad`. This matches upstream `train.py:447`.

*Anchor multiblock target (A19).* Anchor only: the predictor runs **once per target
block**, 4 passes per sample, each given the context features and that block's mask
queries. L is the mean over the 4 blocks of the per-block value above. The ragged union of
the blocks is never formed. Block order is the sampling order of
`simulate_multiblock_batch` (`masks.py:424`).

No auxiliary losses, no regularization terms beyond weight decay. Why MSE on normalized
targets and nothing else: the study tests μ for *this* objective class (EMA-teacher
masked-latent JEPA, the regime 2610.02344's derivation lives in); every extra term would
be a μ-invisible confound. Exact normalization form transcribed from the EB-JEPA stack
(2602.03604) at implementation time, frozen at gate 1.

### 1.2 Optimizer and schedule [PIN:G1 — these numbers are visible to μ via nothing, but they are part of the frozen recipe; freezing them removes forking paths]

| Item | Pin | Why |
|---|---|---|
| Optimizer | AdamW, β = (0.9, 0.999), eps 1e-8 | torch defaults; nothing exotic to tune |
| Weight decay | 0.05 on trunk + predictor weights; **0** on biases, norms, embeddings, mask tokens/queries, positional tables. *By module type, never by `ndim` (A24):* decay = the `weight` of every `nn.Linear` and `nn.Conv1d/2d`, including the patch and frame `proj`. No decay = every bias; every parameter of a norm layer (LayerNorm, BatchNorm); `nn.Embedding` tables; learned positional and channel embeddings; mask tokens and predictor queries; and TokenwiseLinear's 3-D weight (the tabular feature tokenizer, following the rtdl FT-Transformer convention) | ViT convention; decaying embeddings/norms is a known small-model failure mode. An `ndim` rule would decay TokenwiseLinear and the mask tokens, which the categories above exclude |
| Base LR | the single tuned hyperparameter — 3-point sweep per §4 | 2003.08505 parity discipline |
| Schedule | linear warmup 5% of the epoch cap (min 3 epochs) → cosine to eta_min = base/100, **length = the epoch cap, not the realized stop**. *Formula (A23):* per optimizer step k (0-indexed), with S = steps_per_epoch (spe) × epoch cap and W = max(3 · spe, round_half_up(0.05 · S)): lr_k = base · (k + 1)/W for k < W; otherwise lr_k = η_min + (base − η_min) · ½(1 + cos(π (k − W)/(S − W))), with η_min = base/100. The cosine length excludes warmup. Past S (Arm S only), lr = η_min | tying the schedule to the cap means plateau stopping truncates a *fixed* curve; otherwise the schedule itself would depend on the stopping time and runs would not be comparable across seeds |
| Batch | 256 (binding, experiment-design §3). *OOM fallback (A21): gradient accumulation.* The 256-sample batch and its one mask draw (§1.3) are split into micro-batches of 128 (or 64), and each micro-batch loss is weighted by its share of the batch. LR and schedule are unchanged. The micro-batch is a per-(cell, arm) value fixed at G3 from the P1 timing pass, applies to the cell's sweep and all its seeds, is logged, and never changes mid-run. It is exact for every family: B1 and B3 use LayerNorm and B2 uses GroupNorm (01-model §4.5), so no statistic depends on the micro-batch | b128 with LR × 0.5 would change the binding batch of 256 and the anchor's filed mask draw. Accumulation keeps both |
| Gradient clipping | global-norm 1.0 over online encoder + predictor | cheap insurance against early-phase spikes; same value in Arm S so arms stay matched |
| Epoch caps | per experiment-design §6: TS 300, AudioMNIST 100, SpeechCommands 80, tabular = the time-cap rule below (user decision, Q7, 2026-11-18), anchor 200 | binding, except tabular. *Tabular time-cap:* each tabular dataset's epoch cap = floor(1.6 GPU-h ÷ the mean, over the three backbone families, of its measured full-protocol epoch time, validation included). This is experiment-design row 10's own "~1.6 h" per run, turned into a rule. The epoch time is the **projected** one G3 uses (measured ÷ the thermal discount D), so
row 10 projects to ≈ 1.6 h per run (× the slot's runs) at any D (executor reading — for user confirmation at
G1). All families of a dataset get the same epoch count, so the backbones stay comparable. A cap below 50 epochs makes the slot infeasible, and the TAB ID rule then swaps it |

### 1.3 Epoch and dataloading definitions

An epoch is one seeded pass over the train split minus the validation holdout (§1.5).
Dataloader: seeded permutation per epoch (one data-order generator per run, §7.3,
checkpointed at epoch boundaries), `drop_last=True` so step counts per epoch are constant (EMA and
schedule positions then depend only on the step counter), 4 workers, pinned memory.
Masks are drawn fresh every epoch. *Pinned by the pre-freeze closure (A20):* each
optimizer step's masks are drawn in the main process by one call per step,
`sample(spec, rng_mask, B)` (`masks.py:453`), or `simulate_multiblock_batch(spec,
rng_mask, B)` for the anchor, where B = 256 is the full batch, before any micro-batch
split. They come from the run's mask stream (§7.3). Dataloader workers never draw masks.
Why: the anchor's μ was filed for a 256-sample collated multiblock draw (01 §3.2), and any
other granularity changes the mask distribution μ describes.

*As built in Phase 2 (`train.data`; plan rulings R6 and R7, and two controller rulings in the
Phase-2 ledger; Flag 15).* Four details the paragraph above leaves open:

- **The data order is one stateful generator per run (R7).** `EpochBatches` holds the run's
  stream-1 generator and draws `rng.permutation(n)` once per epoch. The checkpoint stores the
  generator's state at the epoch boundary, after the epoch's last batch and before the next
  epoch's iterator exists, and a resume writes it back in place. *Why:* this is A35's pin
  ("one generator per run, checkpointed", §7.3). §8.4 invariant 2 used to say "regenerated
  from f(run_seed, epoch)", which was stale wording and is corrected there.
- **"4 workers" means 4 persistent workers that only gather (R6, a reading of frozen prereg
  text that goes to the user).** Each split is tokenized once, at load, into a float32 CPU
  tensor. The 4 workers only pick rows of it by index, and the permutation and the masks are
  drawn in the main process. *Why:* the prereg pins "4 workers" (§10.7) but not what they
  do. Workers that only index cannot change a value, and a test compares 0 and 2 workers
  batch for batch. The loader also gets its own seeded generator, because `DataLoader`
  otherwise draws each iterator's base seed from torch's global RNG, and a persistent loader
  advances that RNG differently from a fresh one after a resume. *Cost if the reading is
  wrong:* speed only.
- **Pinned memory only when the run's device is CUDA.** The config keeps `pin_memory: true`
  (the GPU default), and `make_loader(…, device=…)` pins only for a CUDA device. *Why:* with a
  GPU visible, torch pins, and so creates a CUDA context, whenever `pin_memory` is set, even in
  a CPU run. The test suite and the CPU rehearsal must never touch the GPU. Pinning only speeds
  up host-to-GPU copies, so a CPU run loses nothing.
- **Workers start with the default `fork` method.** The run creates its loader iterator (with
  persistent workers) before its first CUDA call. *Why:* fork shares the large token tensors
  copy-on-write (the SpeechCommands train split is about 348 MB) instead of copying them into
  4 processes. A worker forked before CUDA starts cannot inherit a CUDA context, and the workers
  only index CPU tensors. *Cost if wrong:* switch to `forkserver` later.

### 1.4 EMA specification [PIN:G1 — a frozen recipe pin; **not** a μ input (`07-mu-estimator.md` D12)]

- Initialization: θ̄ ← θ exactly, at step 0.
- Update: after **every** optimizer step, θ̄ ← m·θ̄ + (1 − m)·θ, in fp32.
- Momentum schedule: m(t) linear from **0.996 → 1.0** over the epoch cap's total step
  count (again the cap, not the realized stop; truncation keeps the trajectory
  deterministic given the step counter). *Index (A34):* the k-th optimizer update (k = 0,
  1, …) uses m_k = m₀ + (1 − m₀) · k/S, with S = spe × epoch cap, so m stays below 1.0
  inside the cap. This matches upstream `train.py:287–288, 499–501` (a generator started
  at i = 0, advanced once per step).
- The EMA copy carries no gradients and no optimizer state (constraints.md); it is
  stored fp32 for exact momentum accumulation (bf16 EMA updates lose the (1−m) ≈ 1e-3
  increments to rounding — a real bug class, not a style choice).
- *Past the horizon (as built, `models/ema.py`; ledger ruling from the Task 9 review; Flag 20).*
  For k ≥ S the momentum **holds at m_end = 1.0**, so the teacher stops moving, the same rule
  by which the LR holds at eta_min past the cosine (§1.2). *Why it is needed:* the formula
  m₀ + (1 − m₀)·k/S keeps growing past k = S, and an m above 1 would push the teacher *away*
  from the online network instead of towards it, silently. No P1 run trains past its S, but a
  run whose epoch horizon is longer than its schedule can (the Phase-3 fixed-horizon
  continuation is one), so the guard is in the code now. For k < S the values are bit-identical
  to the formula, and a test checks both: a 1-epoch schedule trained for 2 epochs leaves the
  teacher in `last.pt` bitwise equal to the one in `prev.pt` while the online encoder moved.

The pair (m₀ = 0.996, linear-to-1.0) is pinned in the I-JEPA-class convention, and it
enters the gate-1 freeze as a recipe pin. It was checked against the Drive-vs-Decay
home regime (`jose-melo/drive-vs-decay` @ `3176215b2d16`): `ema: [0.996, 1.0]`
(`image/configs/cifar100_vits4_ep100.yaml:48–50`), stepped linearly over
`ipe*num_epochs*ipe_scale` steps (`image/src/train.py:287–288`). That is identical to
ours, so no change is needed.

The EMA is **not** an input to the μ computation. In the theory, β "multiplies the
constant term without changing its sign, so for a real drive spectrum it cannot decide
whether a mode escapes; it acts as a timescale separator" (2610.02344, §5 Mechanism 3).
Our μ uses the real, absolute-value drive (07 D1), so β cannot change any unstable-mode
count. It only changes how fast modes grow or die. Upstream's `compute_mu_at_init`
likewise takes no EMA argument. Flags 7, 9.

### 1.5 Validation split for plateau detection [PIN:G1]

The validation splits are constructed per `03-data.md` §4 (canonical): stratified 10% of
the published train split with `rng(0)` for the TS slots and the CIFAR anchor; the
**official list files** for SpeechCommands; the speaker-disjoint 8-speaker block for
AudioMNIST; the stratified 90/10 split of the 80% train pool for tabular. In every case
the *same indices* are held out for Arm P and Arm S, so both arms train on identical
data, and pretraining never sees these samples. The probe (§5) trains on the **train
split** (excluding val), uses **val only to select its pinned 3-point LR grid winner**
(04-evaluation §2 — the leak rules of `03-data.md` §0), and touches test exactly once,
at the end.

### 1.6 Plateau stopping — Arm P [PIN:G1 for the rule; cap values per phase table]

- Metric: validation JEPA loss, computed with **8 fixed mask draws per validation
  sample**, on the full validation split, every epoch (no subset; user decision, Q7,
  2026-11-18). The 8 draws are **per dataset, not per run** (A22):
  draw d ∈ {0, …, 7} uses `np.random.default_rng(2000 + d)`, over the validation split in
  index order, in batches of 256 (for the anchor's multiblock, always simulate 256 and use
  the first n for the final partial batch). They are saved once as
  `val_masks/{dataset}.npz` and hashed. d is the **draw index**, not a dataset index
  (controller ruling, 2026-11-18, review r1: the closure register had misread the audit's
  pin, `audit-02-training.md` item 12). Every seed and family of a dataset therefore sees
  identical validation masks. The model is in `eval()` mode, the teacher is the
  current EMA teacher, and validation runs under `no_grad` with the training bf16
  autocast. Teacher targets are computed once per sample per evaluation and reused across
  the 8 draws, since the teacher sees the full sequence. The validation loss is the mean
  over draws of the training loss formula (§1.1). Why fixed draws: mask resampling noise on a 10% split would otherwise dominate the
  plateau signal; averaging over frozen draws makes the metric a deterministic function
  of the weights.
- Cadence: every epoch (validation sets are ≤ ~10k samples: SC 9,981, ALOI 8,640. With 8
  draws per sample, one validation pass costs ≈ 16–46% of a training epoch (estimate), and
  the G3 projection counts it).
- Rule: stop when the best val loss has not improved by a relative ≥ 1e-3 for
  **patience = max(8, ceil(0.1 × epoch cap)) epochs** (TS: 30, AudioMNIST: 10,
  SpeechCommands: 8, anchor: 20).
- *Rule, exactly (A15).* Improvement at epoch e iff v_e < best · (1 − 1e-3) (strict). On
  improvement, best ← v_e and e\* ← e. Otherwise nothing moves: a sub-threshold gain does
  not reset the count. best is initialized at epoch 1's value, since step 0 is not used.
  Stop at the end of epoch e iff e − e\* ≥ patience **and** e ≥ W_ep + patience, where
  W_ep = warmup epochs. The primary checkpoint is the one at e\*. Arm S uses the mirror
  rule on val top-1: improvement iff a_e > best · (1 + 1e-3). Every clause changes the
  stop epoch, and so changes cap_S and Δ.
- *W_ep, exactly (Phase 2, plan ruling R5; a reading of frozen prereg text that goes to the
  user; Flag 16).* The warmup W is a step count, W = max(3·spe, round_half_up(0.05·S)) (§1.2),
  so it is not always a whole number of epochs. **W_ep = ceil(W / spe)**: the first epoch
  boundary at or after the end of warmup. *Why:* "e ≥ W_ep + patience" has no meaning for a
  fractional W_ep, and with the ceiling the floor never lands inside warmup. *When it matters:*
  the TS, AudioMNIST, SpeechCommands and anchor caps give whole numbers (15, 5, 4 and 10
  epochs), and a cap of 60 epochs or fewer gives W = 3·spe. Only a tabular time-cap above 60
  epochs that is not a multiple of 20 can have a fractional W (digest 02 G3: cap 70 with
  spe 137 gives 480 steps, 3.5 epochs). Prereg §16.4 item 13 already asks the user about this clause. *Cost if the
  user reads it another way:* such a run's stop epoch moves by at most 1.
- The checkpoint at the best val loss is the run's **primary checkpoint**; training stops
  patience epochs after it. *Which encoder (user decision, Q4, 2026-11-18):* the **online
  encoder** is evaluated everywhere, that is every endpoint, probe, snapshot and
  mediator. The EMA teacher is used for the targets and the validation loss only, and its
  state is stored alongside the checkpoint (§8.2).

Why a relative-scale rule: JEPA loss scales differ across domains (target LayerNorm
bounds them but not identically); an absolute min-delta would mean a different effective
rule per domain, which is exactly the inconsistency the plateau rule exists to prevent
(2609.25541's lesson).

**Fixed-horizon sensitivity re-read [PIN:G3].** For **seed 0 only**, each cell continues
training past the plateau to **H_fix = the epoch cap** (not re-pinned), and the H_fix
checkpoint is probed as a sensitivity row (A27, with the user's Q7 answer). The primary
checkpoint is fixed at the plateau epoch e\* (§1.6) and never overwritten. cap_S uses the
GPU-s accumulated at the plateau stop decision. **Arm S has no continuation.** The
sensitivity comparator is Δ_fix = (P seed 0 at H_fix) − (the mean of the 5 S primaries).
With n_P = 1, Δ_fix has no seed CI and is reported as a point estimate. *Cost:* when rows
are projected at the epoch cap (G3, user decision Q7), the continuation is already inside
the matrix rows, so the reserve line is 0 GPU-h (it was ≈ 5–8 GPU-h when it was a
separate addition). The continuation is excluded from the compute-cap computation (§2.2),
which uses plateau-stopped compute only. This is the cheapest faithful
implementation of experiment-design §4's "fixed-horizon re-read" — the extra epochs are
not in its §6 matrix. Flag 2.

*As built (Phase 3, `train.loop`, `horizon.hfix`; digest C G-6, G-7; RD-C2, RD-C3; Flag 21).*
These are the mechanics of "continue past the plateau without moving the primary":

1. **The plateau firing at e_p is not a stop.** The loop logs the `final` stop-decision record
   at e_p (the primary's stop decision, as for every other P seed), appends row e_p, and writes a
   forced `["plateau"]` checkpoint with `plateau_fired` set and `stop_epoch` None. On a resume,
   that combination means "continuing".
2. **From then on the stopper is frozen.** `best_epoch` and the best weights stay e\*'s, and the
   run validates every epoch until the cap.
3. **At the cap** it writes `hfix.pt` (the cap's weights, role `hfix`). `primary.pt` holds e\*.
   No checkpoint field was added: e_p is recomputed as `plateau_decision_epoch(best_epoch, W_ep,
   p)`, and its GPU-s is row e_p's `gpu_s_cum`.
4. **A kill before the plateau checkpoint lands** replays from an earlier checkpoint, drops the
   decision record together with the rows after it, and decides again at the same e_p.
5. **A divergence, before or after e_p, leaves no `hfix.pt`** (RD-C2). The primary is
   unaffected, and the H_fix rows are staged empty with `note=hfix_diverged` (04 §3.6).

`RunOutcome` (and so `train_summary.json`) gains four fields on every P final:

- `plateau_epoch`;
- `primary_stopped_by`: `plateau` once the plateau fired, else `stopped_by`, so a seed-0 run that
  ends at the cap still says its primary stopped at the plateau;
- `primary_gpu_s`: the GPU-s at the primary's stop decision, cap_S's input (§2.2);
- `hfix_path`.

For seeds 1–2, `primary_gpu_s` equals `gpu_s` exactly. *Ladder item 3* (05 §5.6) drops the
continuation. A seed-0 P config with `hfix: false` is legal only at amendment ≥ 2 (ruling R-T2a).

### 1.7 What Arm P writes down

Per run: config + seeds + code hashes; per-epoch train/val losses; LR/EMA-momentum
trajectories; accumulated GPU-seconds (§2.2); mediator snapshots (§6); plateau decision
trace (best epoch, patience counter); final + primary checkpoints. All local CSV/JSON
(constraints.md: no hosted tracking). *No TensorBoard (Phase 2, plan ruling R2; Flag 19):*
this used to say "+ TensorBoard". TensorBoard is not in `uv.lock`, and the lock is certified
by the freeze manifest, so adding it would fail every launch preflight until an amendment.
Analysis never read it (06 §4), so nothing is lost; the human window is `tools/status.py`.

**Why a run stopped (`stopped_by`; Phase 2, plan ruling R11; Flag 16).** Every run records
one of a closed set of reasons, in `train_summary.json` and the `stop` event:

| `stopped_by` | Meaning |
|---|---|
| `plateau` | the §1.6 rule (Arm P) or its §2.3 mirror (Arm S) fired; only runs with plateau stopping on |
| `epoch_cap` | an **Arm P** run reached its own `max_epochs`: the fixed-horizon runs (the G2 smoke pair at 75, the P1 timing runs at 30) and a plateau run that never plateaued |
| `compute_cap` | Arm S reached cap_S (§2.2) |
| `hard_ceiling` | an **Arm S** run reached its own `max_epochs`, Arm S's epoch horizon: 3 × the Arm P epoch cap for a compute-capped run (the runaway guard of §2.2), the slot's P cap for a P1 plateau pilot (R12) |
| `diverged` | a non-finite loss, gradient norm or validation metric (§7.3) |
| `max_steps` | a step horizon was reached: the P1 shape pass (05 P1), whose configs set `max_steps = min(200, spe)` |
| `manual` | a human stopped the run |

*Why a closed list:* the stopping rule is part of the measurement (05 §6.2 row 18), so a reason
that is not on the list is a bug, not a new category. `hard_ceiling` and `max_steps` are new in
Phase 2 (digest 02 G5).

*As built (`train.loop._stop_reason`; Flag 20).* At an epoch boundary the loop asks, in this
order: plateau (if `plateau_stop`), compute cap (Arm S, if `compute_cap_gpu_s` is set),
`max_steps`, then the epoch horizon, which it names `epoch_cap` for Arm P and `hard_ceiling`
for Arm S. Two consequences that the table used to blur. A P1 shape run stops at its
`max_steps`: its config has `max_epochs = 1` and `max_steps = min(200, spe)`, so the step
horizon is never later than the one-epoch horizon, and the step check comes first. And an
Arm S plateau pilot that never plateaus records `hard_ceiling`, not
`epoch_cap`. Phase 3's `results.csv` stores it **verbatim**, and the analysis treats
`hard_ceiling` as censored wherever it treats `epoch_cap` as censored (ruling X4, which
supersedes the Task 16a ledger ruling that mapped it to `epoch_cap`: 05 §6.2's schema enumerates
the value, and it is the later and more specific text; Flag 21). Only a run whose step horizon outlasts its epochs, which the phase
smoke's `--smoke-steps` can make (06 §7.2), ends on its epoch horizon instead.

### 1.8 Predictor initialization, and the two smoke runs' init gain [PIN:G1]

- **Every run except the two P1 smoke runs** initializes the predictor per
  `07-mu-estimator.md` D6:
  - `in_proj` and `out_proj` weights from `trunc_normal_(std=0.02, a=-2, b=2)`;
  - their biases 0;
  - the predictor's learned tables, its positional table (T × pred_dim) and its mask query
    (pred_dim), from `trunc_normal_(std=0.02, a=-2, b=2)`, the same rule as the encoder's
    learned tables (01 §4.2, Flag 20). Why: it is the I-JEPA convention for these
    parameters. μ does not read them, because it reads only the two projections;
  - everything else in the predictor (the blocks, their LayerNorms and the final
    LayerNorm) with torch's own default init (01 §4).

  That includes the anchor's P6 runs. The per-run config omits `pred_init_gain`, which
  means 1.0, and the runner asserts that value.
- **The two P1 smoke runs** (`p1-cifar100-b1-jepa-s0-mulo` / `-muhi`) set
  `pred_init_gain` = g, the gain of the setting P0 selected (`smoke_pair.json`;
  07 D13; 05 §3). After `build_predictor` and before the optimizer is built, the runner
  executes once, under `torch.no_grad()`:

  ```text
  predictor.in_proj.weight.mul_(g)
  predictor.out_proj.weight.mul_(g)
  ```

  Nothing else changes: not the biases, not the blocks, not the mask query, not the
  positional table, not the EMA teacher (which holds no predictor). The multiply happens
  before step 0, so every checkpoint holds weights that started from the scaled init. A
  resumed run restores them from its checkpoint and **never re-applies** the gain
  (§8.4): the multiply runs only on a fresh start.
- **Why only these two runs, and only these two maps.**
  - The user ruled (2026-11-09, 07 §8 item 1) that the G2 smoke pair varies the predictor
    init scale, which is the only lever that can reach |U| = 0 at init (Eq. 9, 07 D13).
    The 24-cell grid and the anchor keep D6, because μ's predictions for them were filed
    at D6.
  - `in_proj` and `out_proj` are the two maps μ reads (07 D5). Scaling exactly those makes
    the trained network's init match the μ record of its setting. Upstream tabular scales
    every ≥ 2-D predictor parameter instead; that deviation is 07 Flag 22.
- **What to expect.** At std ≥ 0.2 the predictor's first outputs are far larger than the
  LayerNorm-ed targets (§1.1), so early losses and gradient norms are large. Gradient
  clipping at 1.0 (§1.2) applies unchanged. Neither gain nor clipping is adjusted after
  the fact: a non-finite loss is a G2 failure handled by 05's G2 path.
- **Each smoke run logs its own step-0 |U| (`runs/{run_id}/step0_mu.json`).**
  - *Why.* P0 classified each init-gain setting from 64 numpy draws (07 D13). A training
    run starts from **one** torch draw, which matches those draws in distribution only
    (07 D6). That one draw can fall outside the 64-draw band: for example, a zero
    setting's run has |U| ≥ 1 if its own smallest singular value falls below the 64-draw
    minimum. The 64 numpy draws therefore do not certify the run's init, so the run
    measures its own (07 D13 caveat 4).
  - *When.* Once, on a fresh start, after the gain multiply and before the first
    optimizer step. A resumed run does not recompute it: the file written at the fresh
    start stands, as the gain multiply itself is never re-applied on resume.
  - *How.* `w_p = predictor_linear_path(predictor)`, the float64 `out_proj.weight @
    in_proj.weight` of plan Task 10, gives the run's W_p. The frozen μ core turns it into
    a predictor side with `pred_side_from_matrices(w_p[None], p_tgt)` (07 §7), using the
    filed `p_tgt` of the setting's cell `cifar100pisNNNN__b1` (03 §1b). The count is
    `unstable_count(r_modes, ps.t[0])`, where `r_modes` is read from that cell's filed
    JSON (its data side is the anchor's). The cost is one 192 × 192 SVD on the CPU.
  - *Fields.* `run_id`, `cell_id`, `pred_init_gain`, `unstable_count` (int),
    `frac_unstable`, `mu_max`, `n_excluded_pred`, `filed_unstable_count_min`,
    `filed_unstable_count_max` (copied from the cell JSON), `setting_class` (`zero` or
    `positive`, from `smoke_pair.json`) and `class_agrees` (bool: `unstable_count == 0`
    for a zero setting, `>= 1` for a positive one). Canonical JSON, as 07 D15.
  - *What it changes.* Nothing in the run. A disagreement is recorded and read at G2
    (05 P1). The run is **never re-seeded** on it: choosing a seed after seeing its |U|
    would select on μ.
  - `r_modes` is the filed `%.12g` value, so a pair within about 1e-11 of the threshold
    could count differently from a float64 recount (07 D15). That is far below anything
    this diagnostic can resolve.

---

## 2. Arm S — matched from-scratch supervised training

### 2.1 Model and loss

Identical embedding + trunk (01-model §4.7) + linear head on the mean-pooled final-block
feature; plain cross-entropy, no label smoothing. No masking, no EMA, no predictor.
Optimizer, weight decay, clipping, batch, warmup/cosine-to-cap schedule: identical to
§1.2. The *only* intended differences from Arm P are the objective and the data each
step consumes — which is the quantity under study. One definitional addendum: Arm S's
cosine schedule length = the cell's **Arm-P epoch cap** (so both arms truncate the same
fixed curve); in the never-expected event that the compute cap lets S run past that cap
(the 3× hard ceiling is a runaway guard only), LR holds at eta_min.

**Augmentation policy [PIN:G1]: none, in either arm.** No mixup, no cropping/jitter, no
SpecAugment, no noise. Why: (a) any augmentation applied to S only would unmatch the
arms; applied to both, it changes the JEPA objective's semantics mid-study; (b) the
transplant literature under test is largely augmentation-free by construction — tabular
famously lacks augmentations (2410.05016), and the TS/no-aug precedent is explicit
(2607.00958); (c) "benefit" is then cleanly "what did the JEPA objective bank," not "how
does masking interact with somebody's augmentation stack." The cost: Arm S is weaker
than a community-recipe supervised baseline on audio/images, and a skeptic may say so.
Experiment-design is silent on augmentation — this pin needs sign-off. Flag 3.

### 2.2 The compute cap (operationalized)

Experiment-design §4: "Arm S's compute is capped at Arm P's total (pretrain + probe)."
Operational definition [PIN:G1 — the *rule* freezes with the prereg; per-cell cap values
are instantiated during the grid as Arm P finishes]:

- **Accounting unit: accumulated CUDA-event GPU-seconds**, measured as the sum of
  elapsed-time events bracketing each training step (plus probe-fit steps), persisted in
  every checkpoint. Why not wall clock: this laptop sleeps; wall clock across a suspend
  is meaningless. Why not step counts: steps are not comparable across the two arms'
  different per-step costs.
- **cap_S(cell) = mean over Arm P's 3 seeds of (pretrain GPU-s at plateau stop + the
  GPU-s of all 9 probe fits of the primary checkpoint (3 LRs × 3 seeds) when probes run
  on the GPU, and 0 when they run on CPU (04 §2 puts linear probes on CPU)).** (A26.)
  Mean, not median: 3 values, and the cap should reflect the arm's expected cost, not its
  middle seed.
- The event bracket encloses forward, backward, optimizer step and the EMA update.
  Validation, snapshots, extraction and checkpoint writes are outside it. The cap is
  checked at epoch boundaries: S stops at the boundary whose cumulative GPU-s is nearest
  to cap_S, predicted from the running mean epoch time (A26).
- Arm S stops at **min(plateau stop, compute cap, hard ceiling)**; the hard ceiling is
  3 × (Arm P's epoch cap) epochs — a pure runaway guard that should never bind.
  *When two fire at the same boundary (Phase 2, plan ruling R11; digest 02 G14):*
  `stopped_by` records the first of **plateau > compute_cap > hard_ceiling** (§1.7). *Why
  this order:* a plateau is the rule's own answer, so a run that plateaued at the boundary
  where the cap also bound is a plateau stop, and the censoring flag below then counts only
  runs that the cap actually cut short. No P1 run sets a compute cap; the code path is tested
  on the CPU.
- *The ceiling, as built (`train.supervised`, `train.loop`; ledger ruling T10 c1; Flag 20).*
  The loop stops Arm S at the config's own `horizon.max_epochs` and records that as
  `hard_ceiling`; it never computes 3 × the P cap itself. Instead `SupArm` **refuses a
  compute-capped config unless `max_epochs = 3 × schedule_epochs`** (`schedule_epochs` is the
  slot's Arm P epoch cap, so this is prereg/preregistration.md:2030's "3 × the Arm-P epoch
  cap"). *Why refuse rather than override:* an override would make the run train to a horizon
  that no committed file states, and "what ran is what was registered" (06 §3) would then be
  false for every Arm S run. Without a compute cap, the ceiling is whatever `max_epochs` says:
  for the P1 plateau pilots that is the slot's P cap, equal to the cosine length (R12,
  prereg/preregistration.md:2259). *What Phase 3 inherits:* the grid's S-config generator
  must write `max_epochs = 3 × schedule_epochs` whenever it sets `compute_cap_gpu_s`, or every
  final Arm S run is refused at construction (exit 2, before training).
- *The compute cap is tested in-process only (ledger ruling T10 c3).* On the CPU the meter's
  "GPU-seconds" are wall-clock seconds, which differ between two processes, so the cap's stop
  epoch is not reproducible across a kill and resume there. The resume behaviour is tested with
  a fixed injected 10 s per epoch instead: a run crashed twice, once mid-run and once before
  `primary.pt`, still stops at the same boundary and is bitwise equal to an uninterrupted run.
- Stop reason is logged per run; a cell where every S seed hits the cap before
  plateauing is flagged in the analysis export (it means "benefit" at that cell is
  partially budget-censored — the matched-compute semantics, working as designed, but
  the reader must see it).
- Arm S's own probe fit (§5) happens *after* the cap check and is not charged against
  the cap: the cap matches *training* investment; the endpoint instrument is identical
  and ~free for both arms.
- *As built (Phase 3, `runner.sweep.cap`; RD-C3, RD-C4; plan rulings R3, R20; Flag 21).*
  - **Each P seed's contribution** is its GPU-s at its *primary stop decision*
    (`primary_gpu_s`, §1.6): e_p if the plateau fired, the cap epoch if `epoch_cap`, the
    divergence epoch if `diverged`. The mean stays over 3 seeds. *Why:* that is the compute that
    produced the primary, which is the intent of "pretrain compute matched". A seed-0
    continuation is never counted. The probe-fit term is 0, because the linear probes run on the
    CPU (X1).
  - **Who computes it:** the uncharged CPU queue row `p{n}-cap-{ds}-{bb}` (06 §8.1). It reads
    the three P finals' `train_summary.json`, appends `results/cell_budgets.csv` and writes
    `compute_cap_gpu_s` into the **derived layer** (`configs/derived/{run_id}.json`) of each
    S sweep point and each S final. The frozen configs carry it as null (§4.2). Values are
    written as `repr` floats, so the S runs stop against exactly the number the record holds.
  - **Where S stops:** an S final at the boundary *nearest* cap_S (above). An S sweep point at
    the *first* boundary whose cumulative GPU-s is ≥ cap_S / 4 (plan ruling R3), because the
    nearest-boundary rule would stop a 25% horizon one epoch early (`train.stopping`).

### 2.3 Plateau stopping — Arm S

Same rule shape as §1.6 with metric = validation top-1 accuracy (the §1.5 holdout),
min relative improvement 1e-3, same patience formula. Primary checkpoint = best val
accuracy.

*As built (`train.supervised.val_top1`; ledger rulings from the Task 10 review; Flag 20).*

- **Top-1 is an exact count.** Correct predictions are counted as integers on the device and
  divided by n once, so the value is exactly k/n and does not depend on the validation batch
  size. *Why:* the plateau rule compares top-1 values with a relative 1e-3 threshold, and a
  float sum that changed with the batch size could move a stop epoch.
- **A non-finite logit makes top-1 NaN, and the run stops `diverged`.** `argmax` over a row
  that holds a NaN still returns an index, so before the fix a NaN network produced a finite,
  meaningless top-1, and the loop's "non-finite validation → `diverged`" branch (§7.3) could
  never fire for Arm S. Now any non-finite logit in any batch makes the whole value NaN.
- **Validation beats the heartbeat once per batch** (`validate(on_batch)`, as for Arm P;
  §8.6), so a long validation pass never looks like a hang to the queue.

---

## 3. Arm R — random-init floor

Per cell: the family encoder at init (seed-matched to Arm P's seeds, 3 inits), frozen,
through the §5 probe protocol. Zero training GPU-seconds; probe fits only
(experiment-design §5: ~0 cost). Why it earns its place: a positive Δ for Arm P means
little if random features already probe near Arm S's level on an easy dataset — Arm R
calibrates every cell's floor, and 2610.32067's random-init controls are the precedent.

---

## 4. The equal-tuning-budget protocol (binding)

### 4.1 What is tunable at all

**One hyperparameter: the base LR.** Everything else in §1–§2 is frozen before any grid
run. Why so austere: every free knob is a forking path (review 1 §4.4), and the tuning
budget is itself a matching rule — 2003.08505 shows unequal tuning manufactures method
orderings, which here would be μ "predicting" an artifact of our own sweep asymmetry.

### 4.2 The sweep [PIN:G1 — the protocol freezes with the prereg; only its measured cost
is re-estimated at gate 3]

| Element | Pin |
|---|---|
| Grid | base LR ∈ {3e-4, 1e-3, 3e-3} at batch 256 |
| Who | each arm × each cell, independently, on **seed 0 only** |
| Horizon | truncated runs at **25% of the arm's budget** — Arm P: 25% of the epoch cap; Arm S: 25% of cap_S GPU-seconds |
| Selection metric | **P: validation linear-probe top-1 at truncation** (user decision, Q4, 2026-11-18). At each sweep point's truncation checkpoint, extract features from the online encoder and fit the endpoint probe (04 §2: BN + Linear, its own 3-LR grid) with probe seed 0 only. The winner is the sweep LR with the highest val top-1, and ties go to the lower LR. **S: val top-1 of its own head.** Why: a partly collapsed encoder can reach a *low* JEPA loss, because predicting targets that carry fewer directions is easier, so a JEPA-loss pick could choose the collapsed run in exactly the cells where μ predicts collapse. Both arms are now tuned on the same kind of number. The plateau-stop metric of §1.6 is unchanged. Cost ≈ +0.3 GPU-h of extraction for 72 sweep checkpoints, with the probes on CPU (estimate) |
| Streams | seed 0's init, data-order and mask streams (§7.3), the same as the seed-0 final run's |
| Schedule | the full-cap schedule, truncated: P at ceil(cap/4) epochs, S at the first epoch boundary ≥ 25% of cap_S GPU-s |
| Plateau stop | none inside a sweep run. Probe extraction (P) or validation (S) runs only at truncation |
| Truncation value | the value **at truncation** counts, not the best so far |
| Divergence | a point with a non-finite loss before truncation is ineligible. If all points diverge, the lowest LR is used and the event is logged |
| No reuse | a sweep run is never reused as a final run's prefix |
| Reuse | the winning LR is reused for **all** seeds of that arm × cell; never re-tuned per seed |
| Order | P sweep → P finals (3 seeds) → cap_S derived → S sweep → S finals (5 seeds) |
| Accounting | sweep compute is excluded from cap_S (parity holds by construction: both arms get exactly 3 × 25%-horizon runs), but **is** counted against the project budget and logged |

Sweep cost across the grid, by this section's own formula (points × 0.25 × Σ over cells of
one Arm-P run × (1 + f), with f ≤ 1 Arm S's share of cap_S actually used): **≈ 48 GPU-h
(3-point) or ≈ 32 GPU-h (2-point) at the 05 G3 case-(a) planning rates and f = 1, and
43 or 29 GPU-h at f = 0.8**. These are estimates (closure register §4.2 row 6), and G3
re-estimates them from measured rates. The earlier figure of 15–20 GPU-h was a
harmonized guess (99 §2.3 row 23). This line is not in experiment-design §6's matrix rows
and is charged to the reserve (240 h − the all-in projection; ≈ 38 h at the closure register's central estimate, an estimate) — Flag 4.

**The 2-point sweep (pre-registered; fixed at gate 3 only).** The sweep runs on the
2-point grid **{3e-4, 1e-3}** instead, dropping 3e-3, if either of two gate-3 rules
demands it:

- 05 §5.3's existing rule: the measured 3-point sweep estimate exceeds 25 GPU-h;
- the user's degradation rule (ruled 2026-11-09; test and order decided by the user on
  2026-11-18; 05 G3): level L2. It is reached only when no SC variant passes G3's two
  tests at L1, (i) matrix ≤ 180 h and (ii) all-in ≤ 240 h. Since the sweep is not a
  matrix row, L2 can only help (ii).

The choice is made once at G3 and applies identically to every cell and both arms, so
parity still holds by construction: both arms get exactly 2 × 25%-horizon runs. The
selection metric, horizon and reuse rules are unchanged. A 2-point sweep costs 2/3 of the
3-point one, ≈ 29–32 GPU-h at planning rates (estimate). By the 25 h rule above, the
2-point grid is therefore the one that applies at planning rates. It is never adopted mid-grid. Flag 11.

*Parked for Phase 3 (from the Phase-2 Task 11 review; Flag 18).* The probe code built in
Phase 2, `eval.linear_probe.run_protocol`, runs the endpoint protocol: 3 probe seeds × the
3-LR grid. Arm P's sweep selection above fits with **probe seed 0 only** (the sweep table of
prereg §10.7), so the Phase-3 sweep mode needs a seed-0-only entry point. Nothing in P1 selects an LR,
so nothing waits on it now.

*As built (Phase 3: `train.loop` sweep mode, `runner.sweep`, `eval.stage`; digest C G-8 to
G-10; rulings X9, R3, R20; RD-C4; Flag 21).* This resolves the parked item. A cell's order is
P sweep → `lrsel` P → P finals → `cap` → S sweep → `lrsel` S → S finals.

1. **A sweep run** (`run.kind: sweep`) never calls the plateau stopper. It decides its stop
   *before* validating, and only the stopping epoch validates. Every other row logs an empty
   `val_metric`, which is never read as a divergence. `primary.pt` holds the truncation weights,
   because "the value at truncation counts". Arm P stops as `epoch_cap` at ceil(cap/4) epochs of
   the full-cap schedule. Arm S stops as `compute_cap` at the first boundary ≥ cap_S / 4 (R3,
   §2.2).
2. **Its evaluation** is the run's GPU stage: train + val extraction of the truncation weights,
   never test. Then the CPU stage runs `run_protocol(..., probe_seeds=(0,), use_test=False)` (X9)
   and writes the point record `eval/sweep_point.json`. An Arm S point reads its own head's
   `val_metric`.
3. **Selection** is the uncharged CPU queue row `p{n}-lrsel-{ds}-{bb}-{arm}`
   (`runner.sweep.select_sweep_lr`). Among the eligible points (not diverged, finite features),
   the highest **integer** val correct-count wins: for Arm P, the max over the 3 probe LRs at
   probe seed 0; for Arm S, its head's count. Ties go to the lower LR. *Why counts:* a tie is then
   exact, and an audit can re-derive it. If no point is eligible, the lowest LR is used, a `note`
   event is logged, and a `LEDGER:` line is printed for the user (never appended by the tool).
4. **The two layers** (R20). The frozen configs of the finals carry `lr: null`, and the S runs
   carry `compute_cap_gpu_s: null`. `lrsel` and `cap` write the missing values once to
   `configs/derived/{run_id}.json`, recorded with their sha256 in `results/derived.csv`.
   `runner.resolve.required_derived` says which keys a kind takes: a P final {lr}; an S sweep
   {compute_cap_gpu_s}; an S final {lr, compute_cap_gpu_s}; nothing for a P sweep, the anchor,
   Arm R or P1. The merge fills frozen nulls only. `identity_hash` covers both files, and the
   preflight's PF07b refuses a run whose derived file is missing or altered (06 §7.3). The sweep
   points' own LRs and the anchor's 1e-3 stay in the frozen layer (RD-C4). *Why:* a value known
   at G3 is stronger evidence inside the G3 manifest than in a side file.
5. **Cost.** G3 prices a P point as ceil(cap/4) epochs without per-epoch validation, plus one
   train+val extraction and a launch (ruling R-T18a). It prices an S point at 0.25 × cap_S in
   wall terms, plus a launch (RD-D1). In the central planning scenario the 2-point sweeps cost
   28.417 GPU-h: test (ii) − test (i) of the pinned L0-B walk, 207.024 − 178.607
   (`tests/analysis/test_analysis_g3.py::test_walk_scenario_h`; `phase3-user-review.md` §1).

Why 25% horizons are enough for LR selection: LR failures at these scales (divergence,
obvious under-training) express themselves early; the sweep's job is to avoid a
manufactured ordering, not to find the global optimum — both arms get the same
imperfect procedure, which is the actual requirement.

---

## 5. Endpoints

### 5.1 Primary: frozen linear probe (+BN), fixed layer [PIN:G1]

`04-evaluation.md` §2 is the canonical spec of this protocol; the table below restates
it and must not drift from it.

| Element | Pin | Why |
|---|---|---|
| Feature | final encoder block output, mean-pooled over tokens (the pre-registered fixed layer) | validation-selected layers reverse readings (2610.32067); frozen in the pre-registration |
| Head | BatchNorm1d(d_fam, affine=False) → Linear(d_fam → classes) | BN-in-probe changes rankings and is the documented convention fix (2304.03456, 2407.12210); affine is redundant before a linear layer |
| Training | AdamW, wd 0, batch 1024, cosine to 0, **100 epochs, no early stopping**, no augmentation; LR selected from the pinned symmetric grid **{3e-4, 1e-3, 3e-3}** by validation accuracy, identically for every arm (04-evaluation §2) | a fixed, symmetric protocol with no per-cell adaptation beyond the pinned grid; probe hyperparameter sensitivity is a known fragility channel (slice 07), and a single global LR would bias arms asymmetrically (2501.18452) |
| Data | train split (excl. the §1.5 val holdout) for fitting; val for the LR-grid pick; test split touched once, for the final number | `03-data.md` §0 leak rules |
| Seeds | 3 probe seeds (head init + data order) per encoder checkpoint | experiment-design §4 |
| Cost | sub-minute per fit in a published CIFAR protocol (arXiv:2501.18452, App. B.3); our fits run on CPU (04 §2) | why we can afford the eval phase: **2,664 linear fits** (296 probed checkpoints × 9) plus 216 attentive fits (the 296 checkpoints are 72 P primaries, 24 H_fix, 6 anchor primaries, 2 anchor H_fix, 120 S and 72 R) |

Features are extracted once per checkpoint (fp32, full unmasked sequence) and cached to
disk; probes and kNN run off the cache, so eval never re-runs encoders.

### 5.2 Secondary endpoints

- **kNN**: k ∈ {10, 20, 200}, cosine similarity on L2-normalized cached features — no
  tunable training, ranking-use only (2407.12210).
- **Attentive-probe delta** (linear probes understate patch-local models — 2506.10178):
  one attentive probe — **4 learned queries, 4 heads**, width d_fam, then linear — trained
  with the §5.1 recipe (3 probe seeds) on the **seed-0 primary checkpoint of every cell**,
  reported as the domain-mean of (attentive − linear), never entering H1–H5. Canonical
  spec: `04-evaluation.md` §3.2 (this doc's earlier one-pinned-cell-per-domain draft is
  superseded; "once per domain" in experiment-design §4 means one *reported number* per
  domain).

### 5.3 Benefit export

Per cell: all per-seed probe accuracies for P, S, R (3 × 3, 5 × 3, 3 × 3
encoder × probe seeds), kNN tables, stop reasons, GPU-seconds. Δ, the effect size d, and
everything statistical is computed downstream per experiment-design §8 — this spec's
job ends at honest per-seed numbers with no seed ever dropped (2109.08203), reported at
the compute actually spent (1909.03004 discipline).

---

## 6. Mediator logging (every pretraining run — decision-memo change 3, non-negotiable)

### 6.1 Why this is inside the training spec

The three-link chain (μ → realized early rank/collapse trajectory → benefit) is what
converts any null into a which-link-broke statement. The trajectory must therefore be
logged for **every** Arm P run, uniformly, from step 0 — it cannot be bolted on later,
and its cost (~3%, budgeted as experiment-design §6 row 14) must stay invisible.

### 6.2 The snapshot [PIN:G1 for the probe set and cadence — mediator instrument
definitions freeze with the prereg, 04-evaluation §0/§5]

- **Probe set (A30):** the dataset's fixed `medprobe` set (`03-data.md` §5.3; 2,048
  samples, or the whole train split for the four alternates with 900 or 1,075 train
  rows). It is per dataset, not per run.
- **Cadence:** every ¼ epoch for epochs 1–5, then every 5 epochs, plus step 0, **the
  primary (plateau) checkpoint**, and the final step (experiment-design §4; A29, which
  04 §5 and the prereg already state). Snapshots trigger on step boundaries computed from
  the fixed steps-per-epoch count, so cadence is deterministic and resume-safe.
  *Steps (A28):* quarter-epoch snapshot k (k = 1…20) is taken at step round_half_up(k ·
  spe/4). Later snapshots fall on every 5th epoch boundary (step 5j · spe). The x-axis is
  step/spe. When spe < 4 (03 §1b.3: the 900-row train splits), duplicate steps collapse to one snapshot, and the OLS
  slope uses the distinct points, with their count logged.
- **What is computed:** encoder features at the probe layer (full unmasked sequence,
  mean-pooled, cast fp32) → centered and uncentered singular values via float64 CPU
  `svdvals` (a 2048 × d_fam matrix — milliseconds). **The full singular-value vectors
  are logged**, not just summary statistics, so any aggregate can be recomputed without
  retraining.

### 6.3 Derived mediator quantities

| Quantity | Definition | Status |
|---|---|---|
| RankMe + centred RankMe | per 2210.02885, on uncentered and centered spectra | two-sided monitoring: rank can *rise* under degradation (2610.09647); mediator only, never an endpoint |
| Realized unstable-mode count | #{i : s_i(t) > κ·s_i(0)} on the centered spectrum, **κ = 1, t = end of epoch 5, both frozen at gate 1** (pre-listed secondaries κ = 2 and t = epoch 2, reported, never promoted) — canonical per 04-evaluation §5; an earlier draft here calibrated a threshold τ on the smoke test, which the red-team pass rejected as residual post-hoc freedom | the empirical counterpart of μ's unstable-mode count; pre-listed **secondary** trajectory summary for H4 (the primary is the early-rank slope) |
| Early-rank slope (the L1/L2 trajectory summary) | OLS slope of **centred** RankMe over all snapshots in epochs 0–5 (21 points: step 0 + 20 quarter-epoch snapshots) — 04-evaluation §5, canonical | H4's primary trajectory summary |
| One-epoch diagnostic | OLS slope of centred RankMe over the epoch-0→1 snapshots (5 points: 0, ¼, ½, ¾, 1) | the H5 **one-epoch diagnostic** (control C6) — read from these same logs, zero extra GPU cost; deliberately a *distinct, cheaper* quantity than the L1 slope |
| Retrieval audit (MRR vs permutation null) | final primary checkpoint only: query = probe-set embeddings under one fresh frozen mask draw, gallery = embeddings under another; cosine retrieval; MRR against a permutation null (04 §3.4), per the 2608.20516 audit | the cheap gate that catches probe+rank both reading healthy on an empty representation; degenerate cells are flagged, never silently kept |

---

## 7. Precision, determinism, and seeds

### 7.1 AMP/bf16 policy [PIN:G1]

- `torch.autocast("cuda", dtype=torch.bfloat16)` around forward + loss for training,
  **including the teacher forward**. Feature extraction, snapshots and the retrieval audit
  run in **fp32 without autocast** (A31; 04 §2 and the prereg already say float32
  extraction). `torch.backends.cuda.matmul.allow_tf32 = False` and
  `torch.backends.cudnn.allow_tf32 = False` are set at process start. **No GradScaler** (bf16 has fp32's exponent range; loss
  scaling is an fp16 artifact — using it here would be cargo cult).
- fp32 islands: parameter master copies, gradients, optimizer states, EMA update (§1.4),
  LayerNorm/softmax internals (autocast defaults), probe BN statistics, cached eval
  features, loss accumulation.
- float64 CPU: μ pipeline (01-model §6.6) and mediator SVDs (§6.2).
- Hardware basis: bf16 tensor cores measured at 11.35 TFLOPS on this GA107
  (constraints.md); plan-rate discounts are experiment-design §6's concern.

### 7.2 Determinism policy

- `cudnn.benchmark = False` and `torch.use_deterministic_algorithms(True,
  warn_only=True)` with `CUBLAS_WORKSPACE_CONFIG=:4096:8` — canonical per
  `06-engineering.md` §6.2 (benchmark-mode kernel autotuning is timing-dependent and
  would break the bitwise resume-equivalence test; an earlier draft here said
  `benchmark = True` for speed, superseded). Cross-GPU bitwise determinism is **not**
  claimed — all numbers are one-GPU-type numbers (scope limit 7, citing 2609.32481's
  4-point cross-GPU spread).
- What *is* guaranteed: batch order, mask draws, splits, probe sets, and schedules are
  exact deterministic functions of (config, seed table, step counter) — so a resumed run
  consumes the identical data stream in the identical order (§8.4), and any run can be
  re-executed to statistical (not bitwise) equivalence.
- *One open risk (Phase 2; 06 §7.1).* Two identical CPU training processes once differed in
  the last bit, under heavy load, and the divergence never reproduced. The bitwise resume test
  is kept as it is, so a recurrence would be caught. GPU training runs on cuBLAS, a separate
  path that the P1 smoke's GPU determinism test checks (06 §7.2).
- The gate-1 hash check runs at every process start: `src/jepa_mu/data/tokenizers.py`,
  `src/jepa_mu/data/masks.py`, and the μ-visible config block are re-hashed and compared to the frozen manifest; mismatch
  = refuse to start (01-model §3.1).

### 7.3 Seed discipline [PIN:G1 for the scheme; the table is generated from it at G3]

*Pinned by the pre-freeze closure (A35).* Every stream is `np.random.SeedSequence([20261118,
cell_id, arm_id, seed_index, stream_id])`, where the ids are the integer positions in
`results/cells.csv` and fixed enums. The streams are: 0 init, 1 data order (one generator
per run, advanced once per epoch and checkpointed at epoch boundaries), 2 masks, 3 probe
(with the probe-seed index appended), and 4 library globals (the python, numpy and torch
seeds and each dataloader worker's seed, taken from a spawned child of this
`SeedSequence`, never from stream 1's own state). A sweep run uses seed 0's streams 0 to 2
(§4.2), so it needs no stream of its own. The validation mask draws (§1.6) are a
separate dedicated stream pinned there. Arm R reuses Arm P's init stream; S inits are
independent of P. P1 runs use the same scheme with their own cell ids. *P1's cell ids, exactly
(Phase 2, plan ruling R3; Flag 18):* `arm_id` is jepa 0, sup 1, rand 2, and a P1 run's cell id
is **1000 + the 0-based data row of `prereg/predictions-v1.csv`** for its training cell
`{dataset}__{backbone}`. *Why:* `results/cells.csv` exists only from G3, while the predictions
file is frozen at G1 and lists every P1 cell. The +1000 keeps P1 keys apart from the grid's
positions 0–25, so a P1 run never replays a grid run's streams. The G2 smoke pair trains on
`cifar100__b1` data and keys on that row (1009), so its two runs share init, data order and
masks and **differ only in gain**: any difference between them is attributable to the gain.
*Cost if wrong:* regenerate the P1 configs. The G3 seed table
is generated *from* this rule, for audit only. Why a rule and not a table: P1 runs happen
before G3, so a G3 table cannot seed them, and 02 and 06 used to disagree on the source of
truth.

Encoder seed indices: P ∈ {0,1,2}, S ∈ {0,…,4}, R reuses P's inits. No seed is ever
re-rolled; a crashed run resumes, it is never restarted under a new seed (2109.08203: a
cherry-picked seed is worth ~1 SD).

*Divergence (A32).* A run whose training or validation loss becomes non-finite stops at
once with `stopped_by=diverged`. *So does a non-finite global gradient norm, checked before
`opt.step()` (Phase 2, plan ruling R10; digest 02 G13; Flag 16):* a NaN gradient with a finite
loss would otherwise be written into the weights by the step, and the next loss would already
come from damaged weights. Its primary checkpoint is the best finite-validation
checkpoint so far, or step 0 if there is none, and it is probed like any other. It is
never re-seeded, re-tuned or dropped, and the cell keeps its seed count. A diverged sweep
point is ineligible (§4.2).

---

## 8. Crash-safe checkpoint/resume (a laptop that sleeps is the deployment target)

### 8.1 Threat model

constraints.md: runs last hours to days on a machine that may sleep, crash, or lose its
CUDA context mid-step; training must checkpoint/resume cleanly. Checkpoints are written
**at epoch boundaries only, at the first boundary ≥ 10 minutes after the previous
checkpoint** — `06-engineering.md` §6.3's deliberate relaxation of experiment-design §3's
"every 10 min", licensed by every epoch in the study being ≤ ~3 min (gate 3
records the longest measured epoch. An epoch over ~10 min only lengthens the window a
crash can lose, and 99 §2.3 row 19, epoch boundaries only, stands: no spec designs
mid-epoch machinery, and the longest planned epoch is about 3 min, SpeechCommands). The design goal: **a power cut at any instant loses at most ~one checkpoint
interval of compute and zero integrity** — no corrupt checkpoints, no double-counted
compute, no diverged schedules, no duplicated mediator rows. Epoch-boundary-only writes
also make resume a clean RNG cut: no dataloader fast-forward or mid-epoch sampler state,
whose bugs are exactly the silent-nondeterminism kind.

### 8.2 Checkpoint contents (one file, versioned schema)

| Group | Contents |
|---|---|
| Identity | config hash, gate-1 manifest hash, seed-table row, schema version, git commit |
| Weights | online encoder, predictor (Arm P), head (Arm S), **EMA encoder (fp32)** |
| Optimizer | AdamW state, LR-schedule position (derived from step counter, stored for validation) |
| Counters | global step, epoch (checkpoints land on epoch boundaries, so no batch index is needed), and the **run-wide peak VRAM** `peak_vram_bytes` (Phase 2, below) |
| RNG | torch CPU + CUDA states, numpy generator state, python `random` state, the per-run mask-stream generator state |
| Stopping | best val metric, best-epoch pointer, patience counter |
| Accounting | accumulated CUDA-event GPU-seconds (§2.2) |
| Logging | mediator snapshot cursor (last completed snapshot step) |

*Why the peak VRAM travels in the checkpoint (as built, `train.loop`, `train.checkpoint`;
ledger ruling 14b I2; Flag 20).* P1 picks each (cell, arm)'s micro-batch as the largest of
256, 128, 64 whose measured peak allocated memory is ≤ 3.3 GiB (prereg §12.2; `analysis.p1`),
and it reads that peak from `train_summary.json`. `torch.cuda.max_memory_allocated` is a
per-process number. A run that crashed after its stopping checkpoint and was restarted only
replays the stop phase, so the replaying process never trains and would report a peak far
below the training peak, which could select a micro-batch that does not fit. So every
checkpoint stores the largest peak of every process of the run so far, a restart restores
it, and the run reports max(restored, this process's). On the CPU there is no peak: the
checkpoint stores 0 and the outcome `None`. The checkpoint schema version was not bumped,
because no checkpoint existed outside tests when the key was added; an old file without it
would be refused as corrupt (exit 6).

### 8.3 Atomicity [PIN:G3]

Write to `ckpt/.tmp.pt` in the run directory → `fsync` the file → atomic `rename` to
`ckpt/last.pt` (the previous `last.pt` becomes `prev.pt`) → `fsync` the directory
(naming per `06-engineering.md` §4/§6.3). Retention while running: `last.pt` + `prev.pt`
+ `best.pt` (the primary, best-val) ; after completion, `prev.pt` is pruned. On startup,
a validator tries `last.pt` then `prev.pt`, loads the first checkpoint that passes
(torch load + schema + config-hash check), and deletes nothing. Why rename-based
atomicity and not "just save": a sleep/kill mid-`torch.save` truncates the file; rename
is the only POSIX primitive that makes "checkpoint exists" equivalent to "checkpoint is
complete".

*As built in Phase 2 (`train.checkpoint`; plan rulings R8 and R17, and two controller rulings
from the Task 6 review in the Phase-2 ledger; Flag 17).*

- **A damaged `last.pt` is never rotated over a good `prev.pt`.** `last.pt` becomes `prev.pt`
  only if it passes a zip and CRC check; otherwise it is overwritten in place and `prev.pt` is
  kept. *Why:* the review reproduced the failure. Rotating a damaged `last.pt` pushes the only
  good copy out, and after one more crash nothing loadable is left. Only zipfile's own errors
  mark a file damaged, never a stray warning that happens to be raised at the same moment.
  *Residual:* a file that passes the CRC check but still fails to load is rotated. torch never
  writes such a file, so this was ruled out of scope.
- **The reader says which file it loaded.** `load_checkpoint` tries `last.pt`, then `prev.pt`,
  never `.tmp.pt`, and returns `loaded_from` (`last` or `prev`), which the `resume` event
  records. *Why:* a fallback to `prev.pt` silently loses at least one checkpoint interval of
  work, and the event log should show it. A `.tmp.pt` is never loaded because it may be
  incomplete, and even a complete one may never have been promoted, so resuming from it would
  make the outcome depend on *when* the crash happened.
- **The best weights travel inside `last.pt` (R8).** A CPU copy of the best-epoch weights is
  kept in RAM and saved inside every `last.pt`. `ckpt/best.pt` (weights only) is still written
  at every checkpoint and at stop, for readers, but a resume restores the best weights from
  `last.pt`. *Why:* one atomic file cannot disagree with itself. `last.pt` plus a separately
  written `best.pt` can, after a crash between the two writes.
- **Two refusals, neither of which falls back (R17).** A changed identity (config hash, gate-1
  manifest hash, schema version; only the code commit may change, and the change is logged) is
  an `IdentityMismatch`, exit 4. Both files damaged, a schema violation, or a GradScaler entry
  (bf16 needs none, so one means fp16 code ran) is a `CheckpointCorrupt`, exit 6. The queue
  blocks the row for a human (06 §8.1), and nothing is deleted, because the evidence must still
  be there.

```mermaid
stateDiagram-v2
    accTitle: Checkpoint and resume lifecycle
    accDescr: Training writes temp checkpoints at the first epoch boundary at least ten minutes after the previous one and atomically renames them. On any crash or sleep, a supervisor restarts the process. It validates the newest checkpoint, falls back to the previous one if that is corrupt, restores all state, and resumes at the start of the next epoch.

    [*] --> Running
    Running --> Writing: epoch boundary ≥10 min after last ckpt OR stop
    Writing --> Running: tmp + fsync + rename + fsync dir
    Running --> Crashed: sleep / OOM-kill / CUDA loss / power
    Crashed --> Validating: supervisor restarts process
    Validating --> Restoring: newest valid checkpoint
    Validating --> Validating: corrupt -> try previous
    Restoring --> Running: RNG + counters restored at epoch boundary
    Running --> [*]: plateau / cap / epoch cap
```

### 8.4 Resume invariants (the contract a resumed run must honor)

1. **Config identity.** Refuse to resume if the config hash or gate-1 manifest hash
   differs — a resumed run is the same experiment or it is no experiment.
2. **Exact data-stream replay.** Resume always lands on an epoch boundary (§8.1): the
   data-order generator (stream 1, one stateful generator per run, §1.3) and the
   mask-stream generator are both restored from the checkpoint, so the next epoch's
   permutation is the one the crashed run would have drawn. The resumed run consumes
   exactly the batches and masks the crashed run would have — with no mid-epoch
   fast-forward machinery to get wrong. *(Corrected in Phase 2, plan ruling R7; Flag 15. This
   used to say the permutation "is regenerated from f(run_seed, epoch)", which contradicted
   §1.3 and §7.3's checkpointed generator, A35's pin.)*
3. **Schedules are functions of the step counter only.** LR, EMA momentum, warmup,
   snapshot cadence, and checkpoint timing never read the wall clock (except the
   10-minute checkpoint timer itself, which is best-effort by definition).
4. **Compute accounting is monotone and bounded-loss.** GPU-seconds accumulated since
   the last checkpoint die with the crash (≤ one checkpoint interval — ~10 min plus one
   epoch); the persisted counter never double-counts. This bounded loss is an accepted
   bias noted in the cap computation.
5. **Log consistency: truncate, then append (Phase 2, plan ruling R9; a reading of frozen
   prereg text that goes to the user; Flag 17).** On resume, `train_log.csv` is cut back to the
   epochs ≤ the checkpoint's epoch, and `mediators.jsonl` to the steps ≤ the checkpoint's
   snapshot cursor (the last snapshot step durably written before it). The resumed run then
   appends. `events.jsonl` is **never** cut: it is the record of what happened, the crash and
   the resume included, and the `resume` event lists the dropped steps and `loaded_from`
   (§8.3). *Why:* rows written after the last checkpoint describe weights that no longer
   exist. The resumed run redoes those epochs and writes them again, so every epoch and every
   snapshot step appears exactly once. This replaces the earlier "a replayed snapshot
   overwrites its own key", which a line-append log cannot do. *The reading:* the prereg says
   snapshots "are appended to the run's log and never recomputed" (§10.5). This reads it as
   "never recomputed post hoc": no snapshot is ever recomputed from saved weights after the
   fact. The cut rows are re-taken by the resumed run at the same steps, on a trajectory that
   replays the crashed one (bitwise in the CPU resume test; on the GPU within §7.2's
   determinism scope, which Phase 2 did not validate: the P1 smoke runs the GPU variant of the
   same test first, 06 §7.2). *Cost if the user reads it otherwise:* a
   log-format amendment, for example keeping the cut lines in a side file.
6. **Stopping state travels.** Best-metric/patience restore exactly; a crash can never
   reset patience and silently extend training.

### 8.5 Process-level recovery

A supervisor loop (the run harness, not the training script) restarts the process on
nonzero exit with exponential backoff (30 s → 10 min), because resume-from-sleep
sometimes kills the CUDA context in ways only a fresh process heals. The supervisor is
also the 24/7 queue runner for the phase schedule; its full spec belongs to
`06-engineering.md` — the invariant that belongs *here* is that the training script is
**safe to kill at any instant and safe to restart unconditionally**, which §8.3–§8.4
deliver.

### 8.6 The epoch boundary, in order (Phase 2 loop, as built)

*Status:* this section describes the merged code (`train/loop.py`, `train/jepa.py`,
`train/supervised.py`, `runner/run.py` on `phase2-train`), re-read against it in Phase 2's
closing docs pass (Task 16c; Flag 20). It was first written as the contract from the
controller's rulings (the row-before-checkpoint timing ruling and the stop-sequence ruling
from the Task 15a review, and the Task 9 rulings; Flag 17), and the code follows that contract.
The two places where the first version was wrong are fixed below: there is no "wait for pending
snapshot writes" (snapshots are synchronous, so nothing is ever pending), and the stop phase
also logs a `primary` snapshot. The loop's module docstring is the authority if the two ever
disagree.

Order matters at an epoch boundary for two reasons: a crash can fall between any two writes,
and the P1 timing analysis (05 P1, R13) reads the durations of these steps from the logs.

```mermaid
sequenceDiagram
    accTitle: The order of writes at an epoch boundary
    accDescr: At the end of epoch e the loop adds the epoch's GPU-seconds, validates while beating the heartbeat once per validation batch, updates the stopper, appends row e to train_log.csv, then writes a checkpoint if one is forced, due or stopping, and beats the checkpoint step at once. If the run stops, it appends the final and the primary mediator records, writes primary.pt and logs the stop event. The row always comes before the checkpoint, so a crash between the two can only lose the row, which the resume cuts and rewrites.

    participant L as Epoch loop
    participant T as train_log.csv
    participant C as Run dir, ckpt and weights
    participant M as mediators.jsonl
    participant E as events.jsonl
    participant S as status.json
    Note over L: End of epoch e. Add the epoch GPU-s to the counter
    L->>S: validate, beating once per validation batch, throttled
    Note over L: Update the stopper and the in-RAM best copy, decide the stop
    L->>T: append row e, whose epoch_wall_s runs from row e-1 and so holds epoch e-1 checkpoint
    alt checkpoint forced, at least 600 s after the last one, or stopping
        L->>C: write best.pt, then the rotating checkpoint, peak VRAM in its counters
        L->>E: checkpoint event with duration_s
        L->>S: beat ckpt_step at once, never throttled
    end
    alt the run stops at this boundary
        L->>M: final record, then primary record, Arm P only, a copy if the step is already embedded
        L->>C: write primary.pt, the weights at best_epoch
        L->>E: stop event with stopped_by, ckpt_s, snapshot seconds, primary, peak_vram_bytes
    end
```

- **Row before checkpoint.** *Why:* a resume cuts `train_log.csv` back to the checkpoint's
  epoch (§8.4 invariant 5). If the row comes first, a crash between the two writes leaves row e
  without checkpoint e; the resume cuts row e and redoes the epoch, so the log is whole. In the
  other order the same crash would leave checkpoint e without row e, the resumed run would
  start at epoch e+1, and row e would be missing for good.
- **What the timing columns mean, as a consequence.** `epoch_wall_s(e)` is the time between
  the appends of rows e−1 and e, so it contains epoch e−1's checkpoint, and `t_ckpt_s(e)` is
  that checkpoint's duration. `t_snap_s(e)` counts only the cadence snapshots taken inside
  epoch e before its row, never the step-0 or the final one. *Why it is fine:* every epoch's
  work is counted exactly once, R13's median s/epoch then includes checkpoint I/O without a
  join, and a one-epoch shift in where a checkpoint is counted does not move a median.
- **What happens at stop.** The stop-time checkpoint and the final snapshot come after the
  last row, so their durations travel in the `stop` event, which is where the P1 shape-pass
  projection reads them (05 P1). The event carries `stopped_by`, `epoch`, `step`, `ckpt_s`
  (the stopping checkpoint's duration, 0 if none), `final_snapshot_s`, `primary_snapshot_s`,
  `t_stop_s`, `best_epoch`, `primary` (`best`, `final` or `init`), `primary_step`, `gpu_s`,
  `replayed` and `peak_vram_bytes`. `primary.pt` holds the weights at `best_epoch`, or the
  final weights when no validation improved; a diverged run's primary is its best
  finite-validation weights or `init.pt` (§7.3). A *replayed* stop (a restart after the
  stopping checkpoint) wrote no checkpoint of its own, so its event has `replayed` true and
  `ckpt_s` 0; `analysis.p1` then reads the stopping checkpoint's duration from that
  checkpoint's own `checkpoint` event (reason `stop`, same step), so a shape run's projection
  never loses a checkpoint write, and refuses (`ValueError`) a replayed stop whose log holds
  no such event, rather than counting the write as 0 s (ledger ruling from the final
  whole-branch review, M1).
- **`mediators.jsonl` is append-only (ledger rulings T9 c5 and the Task 9 review).** The stop
  phase logs two records, `final` (the online encoder at the last step) and `primary` (the
  encoder with the primary weights, at `primary_step`), each with exactly one role. When a
  record for that step already exists (a cadence step; the primary of a best epoch ≤ 5; a
  primary at the final step), the loop appends a **copy** of the first record logged for that
  step with `roles` replaced, instead of embedding the probe set again or editing the old line,
  and the matching `*_snapshot_s` is 0. *Why a copy and not an in-place edit:* the file stays
  append-only, so a crash can never leave it half-rewritten, and `trajectory_summary` keeps the
  first record per step, so a copy changes no G2 number (a test checks the summary with and
  without the copies). A raw reader of the file must expect duplicate steps.
- **Divergence writes no checkpoint at stop (ledger ruling T9 c3/c4).** The fixed checkpoint
  schema has no field for a stop reason, and a stopping checkpoint's reason must be recomputable
  from its state, which a divergence is not. In that case only, `ckpt/best.pt` is written in the
  stop phase. If the run is interrupted after diverging, the replay from its last checkpoint
  reaches the same divergence, because the replay is deterministic.
- **The heartbeat during an epoch.** The loop beats (throttled to once per `heartbeat_s`) after
  every training step and after every validation batch: the arm's `validate(on_batch)` calls
  back into the loop once per batch (ledger ruling from the Task 9 review). *Why:* on a large
  validation split with 8 mask draws a pass can take minutes, and the queue kills a child whose
  heartbeat is older than 300 s as hung (06 §8.1). After every checkpoint the loop beats
  `ckpt_step` at once, unthrottled, because the queue resets its retry counter on it. The beat's
  `cuda_gpu_s` is accurate to the last epoch boundary: reading the meter mid-epoch would have to
  synchronize the GPU (ledger ruling T9 c3).
- **A step horizon can end mid-epoch** (the P1 shape pass, R12): the run then validates, takes
  its snapshot and writes its checkpoint, and stops. Resume still happens at epoch boundaries
  only, so a shape run that dies before its end restarts from step 0, and one that dies after
  its stopping checkpoint replays only the stop phase. A `max_steps` run takes no cadence
  snapshot at all, only the stop records (R12).
- **After the loop returns**, `runner.run` writes `train_summary.json` (every `RunOutcome`
  field, 06 §4), then `meta.json`'s `end_utc`, then moves `status.json` to `evaluating`, and
  then writes state `done` together with its exit record (`exit_code` 0) in one write, so the
  two can never disagree (06 §8.1). P1 has no evaluation stage, so `evaluating` is passed
  through at once. *Phase 3 fills it (ruling X1; Flag 21):* a grid child runs the **GPU
  evaluation stage** between `evaluating` and `done`: feature extraction for every retained
  checkpoint, the audit views, the attentive fits and a sweep point's train+val extraction (04
  §2). The linear and kNN fits run later, in a separate uncharged CPU process that the queue
  starts (06 §8.1). The GPU stage is charged with the attempt's `wall_s`, like the training
  before it (plan ruling R5), and reported in `eval/gpu_stage.json`.

### 8.7 The throughput guard (Phase 3; digest C G-13, ruling X8; Flag 21)

*Why it exists:* a run that has quietly slowed down, because of a throttled GPU, a busy CPU or a
starved loader, burns its budget for nothing. Catching it early is cheaper than reading the
budget ledger at the next phase gate.

- **The reference** is the pilot's training-only throughput for the run's cell shape: the median
  `img_per_s` over epochs ≥ 6 of the P1 timing run, or the single row of a shape run. G3 writes
  it to `results/throughput_ref.csv` (`runner.throughput.ref_for`). *Why training-only img/s:*
  `epoch_s` mixes in validation, snapshot and checkpoint time, which vary with the horizon, so
  it would penalize short runs. SC variants use the `sc35` row.
- **The 60% alert, in the loop** (`train.loop.ThroughputGuard`). After each row is appended, it
  logs one `throughput_alert` event per episode once consecutive epochs have run below 0.6 × ref
  for more than 30 min of `epoch_wall_s` (06:559–561). It is an alert, never a stop. It is
  never checkpointed and changes no row, weight or checkpoint byte.
- **The 75% halt, in the queue** (`runner.throughput.throughput_verdict`). After a grid run exits
  0, the queue computes the run mean (epochs × spe × 256 ÷ Σ `t_train_s`). Below 0.75 × ref it
  halts before the next launch with cause `throughput` (06 §8.1).
- **Where it does not run:** P1 and CPU runs get no reference, so they have no guard. A grid
  kind on CUDA with no reference table is **refused** (`ConfigError`, exit 2), never run
  unguarded (ruling R-T19b). *Why fail closed:* grid configs exist only after G3 writes the
  table, so a missing table means something is broken, and running anyway would disable the
  budget guard silently.
- **The thermal discount D** (late ÷ cold throughput) is *not* applied to the reference. If
  D < 0.85 at G3, `tools/g3.py` prints it for the user to rule on (X8).

---

## 9. Per-phase training parameter summary (consolidated)

| Phase (experiment-design §6) | Arm P epochs (cap) | Patience | Arm S | Notes |
|---|---|---|---|---|
| P2 TS (FordA, ElectricDevices, PenDigits) | 300 | 30 | compute-capped | T = 31/12/16; cheapest cells |
| P3 AudioMNIST | 100 | 10 | compute-capped | 64 tokens |
| P4 SpeechCommands v2 (35-class) | 80 (pilot-fixed) | 8 | compute-capped | largest dataset; ~3.7 h/run plan |
| P5 Tabular × 3 | tabular time-cap (§1.2) | formula §1.6 | compute-capped | slots fixed at gate 3 |
| P6 Anchor CIFAR-100 (B1, B3) | 200 | 20 | — (no scratch arm: ED row 12; 05 §9 item 4) | home-regime tie-in |
| P1 smoke test (CIFAR-100, B1, 2 configs straddling the μ boundary) | 75 | — (fixed horizon) | — | *deliberately not plateau-stopped*: it reproduces the published boundary protocol, and is the calibration input for H2's sign threshold θ\* (rule frozen at gate 1, value instantiated at gate 3 — 04-evaluation §7.3). *As ruled 2026-11-09:* the two configs are 07 D13's init-gain pair, set through `pred_init_gain` (§1.8). "The published boundary" is the paper's tabular boundary (Fig. 4) plus that pair, and θ\* = 0 in `frac_unstable` units. *Superseded at the second checkpoint (2026-11-09, 07 §8 item 12):* the pair **no longer sets θ\***. θ\* is the per-domain median `frac_unstable` of the primary cells, computed from μ alone and frozen at gate 1; the pair stays the μ-collapse sanity check, and each run logs its own step-0 \|U\| (§1.8) |

*LR for the runs that are not swept (A25).* The P1 timing runs, the two G2 smoke runs and
the P6 anchor use base LR 1e-3. That is upstream DvD's `lr: 0.001`
(`cifar100_vits4_ep100.yaml`), and also the middle grid point. Their schedule follows
§1.2.

All GPU-hour totals, seeds-per-arm, and the 177 h / 240 h budget verdict are
experiment-design §6's and are unchanged by this spec, except for the two reserve-funded
additions flagged below (LR sweeps, fixed-horizon re-reads).

*Fix round 1 (2026-11-09).* Gate 3 tests **projected total spend** against 180 h: the
matrix rows plus those two reserve-funded additions, as fix round 1 read the user's
degradation rule (05 G3; "total spend" was a paraphrase, not the user's words). Those
two additions are therefore no longer outside the number G3 tests. If that rule drops a
tabular slot, the P5 row runs 2 slots; if it reaches level L2, §4.2's sweep runs on 2
points.

*Superseded on 2026-11-18 (the user's decision; 05 G3).* Gate 3 runs **two tests**. (i)
The matrix rows must be ≤ 180 h, as experiment-design §6 has always summed them. (ii) The
matrix plus the two reserve-funded additions must be ≤ 240 h, the working cap. The two
additions are inside test (ii) only.

---

## Flags for red-team

**Resolved 2026-11-09 — adjudications in `docs/architecture/99-redteam-report.md`
(§Flag resolutions); the body text above already reflects the rulings (note in
particular: flag 5's τ-calibration was replaced by 04-evaluation's κ = 1 gate-1 pin).**

1. **Arm S's primary readout is pinned to the same frozen-probe protocol as Arm P**
   (supervised head discarded, probe refit; §0). Experiment-design never states which
   readout S uses; if its intent was S's own supervised-head accuracy, Δ would mix
   readout effects into the benefit. Confirm the uniform-probe reading.
2. **Fixed-horizon sensitivity re-reads cost extra compute** (seed-0 continuation past
   plateau, ~5–8 GPU-h) and are absent from experiment-design §6's matrix; assigned to
   the 63 h reserve here. The budget table should name them.
3. **Augmentation policy pinned to none-in-either-arm** (§2.1); experiment-design is
   silent. A skeptic may argue scratch arms are handicapped relative to
   community-recipe supervised baselines on audio/vision-like cells. Needs explicit
   sign-off before gate 1.
4. **Equal-tuning LR sweeps (≈ 29–48 GPU-h at planning rates, and 2-point by the 25 h rule; §4.2) are not a line in the run matrix** (§4.2);
   funded from reserve. Same budget-table remark.
5. **"Realized unstable-mode count" had no operational definition upstream**; pinned
   here as a singular-value growth count with threshold τ calibrated once on the anchor
   smoke test and frozen at gate 3 (§6.3). Verify this sequencing leaves no post-hoc
   freedom (the smoke test precedes all grid runs, but τ is still data-informed).
6. **cap_S uses the mean over Arm P's 3 seeds** (§2.2); experiment-design says only
   "Arm P's total". Mean/median/max change the cap by a few percent at worst; confirm
   mean.
7. *Superseded by 07 D12 (the EMA is not a μ input); kept for the record.* **EMA schedule (0.996 → 1.0 linear over the cap) is an executor pin**, not an
   upstream value, and the EMA rate is explicitly one of the theory's μ knobs — it
   therefore shifts every cell's predictor-side μ. It must be in the gate-1 freeze
   (it is), and red-team should sanity-check the value against the transcribed
   Drive-vs-Decay code's home-regime settings before freezing.
8. **Plateau metric for Arm P is validation JEPA loss** (8 frozen mask draws, §1.6).
   An alternative plateau signal (e.g., online rank trajectory) was rejected because it
   would entangle the stopping rule with the mediator chain under test — but note the
   residual risk: JEPA val loss can keep improving while representations degrade
   (slice-07 pathologies), which plateau-on-loss would not catch. The retrieval audit
   (§6.3) is the designed backstop; confirm it suffices.

**Added 2026-11-09 (Phase 1, Task 2) — the executor's proposed adjudication is in
`99-redteam-report.md` §6 "Phase-1 implementation findings".**

9. **The EMA was reclassified from "μ knob" to "frozen recipe pin, not a μ input"**
   (§1.4; `07-mu-estimator.md` D12). The upstream check that flag 7 asked for has been
   done: upstream's EMA matches ours exactly. That closes 99 §5's unresolved item 1. The
   earlier header's "three equivalent knobs on μ" follows the paper's abstract ("predictor
   scaling, masking ratio, and EMA as distinct mechanisms for shifting μ"). The paper's
   body is more specific: for a real drive, β is a timescale and cannot change which
   modes escape (§5 Mechanism 3). The unstable-mode count depends only on which modes
   escape, so β drops out of it.

**Added 2026-11-09 (Phase 1, Task 3b: the gate-1 checkpoint rulings written in;
adjudication in `99-redteam-report.md` §6.4).**

10. **New §1.8: predictor init, and the smoke runs' init gain.** The user ruled that the
    two G2 smoke runs vary the predictor init scale (07 §8 item 1). §1.8 pins how:
    - the per-run field `pred_init_gain` (05 §3);
    - one in-place multiply of `in_proj.weight` and `out_proj.weight` before the
      optimizer is built, never re-applied on resume;
    - D6 everywhere else, including the anchor.

    The §9 P1 row now names the init-gain pair and θ\* = 0. Executor choices inside the
    ruling are stated in 07 Flag 22: only the two maps μ reads are scaled, and large
    gains are not tamed after the fact.

**Added 2026-11-09 (Phase 1, Task 3b fix round 1: the user's second checkpoint and the
review's findings; adjudication in `99-redteam-report.md` §6.4).**

11. **§1.8 step-0 record, §4.2 2-point sweep, §9 θ\* provenance.**
    - §1.8: each G2 smoke run writes `step0_mu.json`, its own |U| at step 0 from its
      actual torch W_out·W_in, against the filed anchor data side. It is never a reason
      to re-seed (07 D13 caveat 4, Flag 32).
    - §4.2: the sweep's breadth can be cut, at gate 3 only, to {3e-4, 1e-3}, by 05
      §5.3's > 25 h rule or by the user's degradation rule at level L2 (05 G3; 07 Flag
      30). Executor pin to check: the cut drops the highest LR, because that is the grid
      05 §5.3 already pre-registered as the fallback. No new grid is introduced.
    - §9: the P1 pair no longer sets θ\* (07 §8 item 12), and G3 tests projected total
      spend, reserve-funded additions included.

    *Fix round 2 (2026-11-18):* the user decided G3's test, (i) matrix ≤ 180 h and (ii)
    all-in ≤ 240 h, and the cut order: SC first, then a tabular slot, then the 2-point
    sweep. L2's grid {3e-4, 1e-3} is user-approved and reuses 05 §5.3, so it is no
    longer an executor pin. The §9 footer is superseded accordingly.

**Added 2026-11-18 (pre-G1 docs batch 2; adjudication in `99-redteam-report.md` §6.5).**

12. **§1.8 — the predictor's learned tables use `trunc_normal_(std 0.02, a = −2, b = 2)`.**
    The bullet used to say "everything else in the predictor with its own default init",
    which left the positional table and mask query without a rule, because a bare
    `nn.Parameter` has no default init. The built predictor
    (`predictors.py`) draws them from `init.tables`, as it does the encoder's tables
    (01 Flag 20). This is an executor pin that the controller ruled on. It follows I-JEPA and
    cannot move μ, which reads only `in_proj` and `out_proj`. `pred_init_gain` still scales
    only those two weights, so the tables are untouched by the smoke runs' gain.

**Added 2026-11-18 (pre-freeze closure; adjudication in `99-redteam-report.md` §6.5
line 32).**

13. **Pre-freeze closure, 2026-11-18 (class A pins: A15, A17–A21, A23–A26, A28–A32, A34,
    A35, A36).** `docs/superpowers/phase2-prep/closure-register.md` §3.2 lists the places
    where two careful implementers of this spec would write different training code. Each
    is now pinned in the body above, mostly by writing down what the binding files and the
    upstream code already decide. No hypothesis, threshold or μ byte changes.
    - *The loss (§1.1).* The reduction is an elementwise mean (A17), the target is
      LayerNorm without affine parameters (A18), and the anchor runs the predictor once per
      target block (A19). Masks are one call per optimizer step in the main process (A20,
      §1.3).
    - *The recipe (§1.2, §1.4).* The LR schedule has a formula (A23), weight decay is by
      module type (A24), the EMA index starts at 0 (A34), and the OOM fallback is gradient
      accumulation, not b128 with LR × 0.5 (A21). Why the last: the old fallback changed
      the binding batch of 256 and the anchor's filed 256-sample mask draw. 01 §4.1's
      fallback sentence now agrees (01 Flag 28).
    - *Stopping and caps (§1.6, §2.2).* Plateau semantics are exact (A15). cap_S counts
      all 9 probe fits when probes run on the GPU, and 0 on CPU (A26). That text assumes
      04 §2 puts linear probes on CPU (register order A37, owned by the 04 round). If that
      row does not land, the "0 on CPU" case never arises and nothing else changes.
    - *Mediators and numerics (§6.2, §7.1).* The probe set is the fixed `medprobe` set
      (A30), the snapshot steps and end points are exact (A28, A29), and feature
      extraction is fp32 without autocast and without TF32 (A31).
    - *Seeds and failures (§7.3).* One `SeedSequence` rule replaces the offset table
      (A35, with 06 §6.2), and a diverged run is probed, never re-rolled (A32).
    - *Text fixes (A36).* The validation size, the checkpoint-cadence wording, the module
      paths, Flag 7's status, the P6 Arm S cell (no scratch arm) and Flag 4's sweep cost.
    - *LR for the unswept runs (§9, A25).* The P1 timing runs, the G2 smoke runs and the
      anchor use base LR 1e-3.
    - *Not applied here (since applied: Flag 14).* A16, A22 and A27 each wait on a user
      answer (Q4, Q7). A33's text
      lives in the prereg and 05, so its owners carry it. A32's `diverged` enum value is in
      05. The sweep-cost figures in §4.2 (15–20 and 10–13 GPU-h) stood until the Q7
      answer fixed them (Flag 14).
    - *One drift.* A21's text said "if B2 uses BatchNorm, its statistics are per
      micro-batch". 01 §4.5 builds B2 with GroupNorm, so the sentence says accumulation is
      exact for every family.

**Added 2026-11-18 (pre-freeze closure, part 2: the user's answers to Q1–Q8; adjudication
in `99-redteam-report.md` §6.5 line 33).**

14. **Pre-freeze closure, part 2, 2026-11-18 (A16, A22, A27; user decisions Q4 and Q7, both
    option 1).** The three orders that waited for an answer are written in.
    - *The sweep's selection metric (§4.2, Q4).* Arm P picks the sweep LR by validation
      linear-probe top-1 at truncation, not by validation JEPA loss, because a collapsed
      run can reach a low JEPA loss. Arm S keeps its val top-1. The plateau-stop metric
      (§1.6) is unchanged, so Flag 8's reasoning for it stands. The sweep mechanics (A16)
      are table rows. The other bundle reading, B12, is that the online encoder is
      evaluated everywhere and the EMA teacher serves targets and val loss only (§1.6).
    - *Validation (§1.6, A22).* As written: every epoch on the full val split, no subset.
      The 8 draws are now per dataset (`default_rng(2000 + d)`), not per run. This
      replaces "drawn once per run". *The rest of this bullet, on what d is and the file
      header, is superseded by the review r1 bullet below (R-d): d is the draw index
      0 to 7.* The register said d is "pinned in the file header"; I had read that as the
      header of `val_masks/{dataset}.npz`.
    - *The continuation (§1.6, A27).* H_fix is the epoch cap, Arm S has no continuation,
      and Δ_fix is P seed 0 at H_fix minus the mean of the 5 S primaries (a point
      estimate). Flag 2's "≈ 5–8 GPU-h charged to the reserve" is superseded: the cost is
      0 when rows are projected at the epoch cap. 04's comparator sentence (register A27
      "Also") is 04's.
    - *The tabular time-cap (§1.2, Q7).* The rule replaces "[PIN:G3 from pilot]". It is a
      user decision, and the register's estimates say the plan fits both caps only with
      it.
    - *Sweep cost (§4.2).* The stale 15–20 and 10–13 GPU-h now read ≈ 48 / 32 and
      ≈ 29–32 GPU-h (estimates). Flag 4 was already corrected.
    - No hypothesis, threshold or μ byte changes.
    - *Review r1 fixes (2026-11-18).* (1) The validation draws: d is the **draw index**
      0 to 7, not a dataset index (controller ruling R-d, restoring the audit's pin). (2) The
      tabular time-cap uses the projected epoch time, measured ÷ D (R-b, executor reading — for
      user confirmation at G1). (3) The probe fit count is 2,664 + 216 (A38), the retrieval
      row says MRR against a permutation null (A43), and the checkpoint text follows A13.
      (4) The "63 h reserve" is replaced by 240 h minus the all-in projection. (5) Stream 4
      is "library globals", not "sweep" (A35 hygiene, with 06 Flag 15).

**Added 2026-11-19 (Phase 2, Task 16a: the training stack's rulings written in; adjudication in
`99-redteam-report.md` §7 "Phase-2 implementation findings").** The rulings are the plan's
R1–R20 (`docs/superpowers/plans/2026-11-19-phase2-train-stack.md`, "Rulings") and the `Ruling:`
lines of the Phase-2 ledger (`.superpowers/sdd/2026-11-19-phase2-train-stack/progress.md`, a
local working file). Three of them read frozen prereg text (R5, R6, R9). They are marked where
they are written and go to the user's review page (`docs/superpowers/phase2-user-review.md`
item 2); a rejection there becomes an amendment-0 entry before any GPU run. No binding research
file is edited, and no hypothesis, threshold or μ byte changes.

15. **The data path (§1.3, §8.4 invariant 2; R6, R7, two ledger rulings).**
    - *R7:* the data order is one stateful stream-1 generator per run, checkpointed at the
      epoch boundary. §8.4 invariant 2 said the permutation is "regenerated from
      f(run_seed, epoch)". That wording was stale against A35's pin (§1.3, §7.3) and is
      corrected. No value changes either way.
    - *R6 (for the user):* "4 workers" (prereg §10.7) is read as 4 persistent workers that only
      gather pre-tokenized rows by index; the permutation and the masks stay in the main
      process. A test shows the batches do not depend on the worker count. Cost if wrong: speed.
    - *Ledger:* memory is pinned only for a CUDA target, because pinning creates a CUDA context
      even in a CPU run. Workers use the default `fork` method, for copy-on-write sharing of
      the token tensors, and the loader starts before the run's first CUDA call.
16. **Stopping (§1.6, §1.7, §2.2, §7.3; R5, R10, R11).**
    - *R5 (for the user; prereg §16.4 item 13):* W_ep = ceil(W / spe). Only a tabular time-cap
      above 60 epochs that is not a multiple of 20 can have a fractional W_ep, and then the stop
      epoch moves by at most 1.
    - *R11:* `stopped_by` is a closed list, `plateau | epoch_cap | compute_cap | hard_ceiling |
      diverged | max_steps | manual`, with the meanings in §1.7. At one Arm S boundary the
      priority is plateau > compute_cap > hard_ceiling. 05 §6.2's schema row follows.
    - *R10:* divergence also fires on a non-finite global gradient norm, before `opt.step()`.
17. **Checkpoint, resume and the epoch boundary (§8.3, §8.4 invariant 5, new §8.6; R8, R9,
    R17, ledger rulings from the Task 6 and Task 15a reviews).**
    - *R8:* the best weights travel inside every `last.pt`; `ckpt/best.pt` is written for
      readers. The fallback is `last → prev` only, and `.tmp.pt` is never loaded.
    - *Ledger:* a damaged `last.pt` is never rotated over `prev.pt`, and the reader reports
      `loaded_from`. Identity refusals exit 4 and corrupt checkpoints exit 6, with no fallback.
    - *R9 (for the user):* on resume `train_log.csv` and `mediators.jsonl` are cut back to the
      checkpoint and then appended, and `events.jsonl` is never cut. This replaces "a replayed
      snapshot overwrites its own key". The prereg's "appended … never recomputed" is read as
      "never recomputed post hoc". Cost if wrong: a log-format amendment.
    - *Ledger, new §8.6:* row e is appended before epoch e's checkpoint, so a crash between
      them loses only the row, which the resume rewrites. The timing columns follow from that
      order, and the stop-time checkpoint and final snapshot durations travel in the `stop`
      event. From the Task 9 review: `mediators.jsonl` is never rewritten (a final or primary
      role on an already-snapshotted step is an appended copy record), and a diverged run
      writes no checkpoint at stop. §8.6 was written as the contract of code then unmerged
      (Task 9's fix round, Task 14b); it was re-read against the merged code in Task 16c
      (Flag 20).
18. **Seeds and the sweep (§7.3, §4.2; R3, one parked review item).**
    - *R3:* a P1 run's cell id is 1000 + its training cell's data row in
      `prereg/predictions-v1.csv`, and arm ids are jepa 0, sup 1, rand 2. The smoke pair keys on
      `cifar100__b1` (1009), so its two runs differ only in gain. This sharpens "their own cell
      ids", which had no value.
    - *Parked for Phase 3:* the sweep's "probe seed 0 only" needs an entry point that
      `run_protocol` does not have yet. Nothing in P1 needs it. *Resolved in Phase 3:*
      `run_protocol(..., probe_seeds=(0,), use_test=False)` (ruling X9; §4.2; Flag 21).
19. **TensorBoard is dropped (§1.7; R2).** §1.7 said "CSV/JSON + TensorBoard". TensorBoard is
    not in the certified `uv.lock`, so adding it would fail every preflight until an amendment.
    `constraints.md` line 60 lists TensorBoard among the *local* tracking tools; its binding
    clause is "local, no hosted services", which still holds. The drop is a user item
    (`phase2-user-review.md` item 8), and 06 §4 carries the detail.

**Added 2026-11-19 (Phase 2, Task 16c: the docs re-read against the merged training code;
adjudication in `99-redteam-report.md` §7, items 13 onward).** Sources: the merged modules'
docstrings (`train/loop.py`, `train/jepa.py`, `train/supervised.py`, `train/checkpoint.py`,
`runner/run.py`) and the ledger rulings made after Task 16a. No binding research file, prereg
file or config is edited, and no hypothesis, threshold or μ byte changes.

20. **The training code as merged (§1.4, §1.7, §2.2, §2.3, §8.2, §8.6).**
    - *EMA past S:* the momentum holds at m_end = 1.0 for k ≥ S, the mirror of the LR holding
      eta_min; bit-identical below S (Task 9 review).
    - *`stopped_by` as built:* the epoch horizon is `epoch_cap` for Arm P and `hard_ceiling` for
      Arm S, whatever its value; a P1 shape run records `max_steps`; an S pilot that never
      plateaus records `hard_ceiling`, which Phase 3 maps to `epoch_cap` (ledger, Task 16a
      report). *Superseded in Phase 3:* `results.csv` stores it verbatim (ruling X4; Flag 21).
    - *Arm S's ceiling (T10 c1):* the loop's ceiling is `horizon.max_epochs`; `SupArm` refuses a
      compute-capped config unless `max_epochs = 3 × schedule_epochs`. **Phase-3 requirement:**
      the grid's S-config generator must write that value whenever it sets a compute cap.
    - *Arm S validation (Task 10 review):* top-1 is an exact count, a non-finite logit makes it
      NaN, and the run then stops `diverged`.
    - *Run-wide peak VRAM (14b I2):* carried in the checkpoint's counters, so a replayed stop
      reports the training peak that P1's micro-batch choice needs.
    - *§8.6 corrected:* no "pending snapshot writes" step (snapshots are synchronous); the stop
      phase logs a `primary` record after the `final` one; the stop event's full key list;
      validation beats once per batch; `done` and the exit record are one write; a replayed
      stop's checkpoint time is read from the stopping checkpoint's event (final whole-branch
      review M1, `ece8fcc`).

**Added 2026-11-19 (Phase 3, Task 25: the docs re-read against the merged grid training code;
adjudication in `99-redteam-report.md` §10).** Sources: the merged docstrings of `train/loop.py`,
`train/stopping.py`, `runner/sweep.py`, `runner/resolve.py`, `runner/throughput.py` and
`eval/stage.py`, digest C, rulings X1, X4, X8 and X9, and the Phase-3 ledger rulings. No prereg
file, threshold or μ byte changes. The readings named here (RD-C2, RD-C3, RD-C4) are filed in
`analysis.frozen.READINGS` and put to the user on `docs/superpowers/phase3-user-review.md`.

21. **The grid training code as merged (§1.6, §1.7, §2.2, §4.2, §8.6, new §8.7).**
    - *Seed 0's continuation (§1.6):* the plateau at e_p is a decision, not a stop. A forced
      plateau checkpoint marks "continuing", the stopper is frozen, `hfix.pt` holds the cap's
      weights and `primary.pt` holds e\*'s. A divergence leaves no `hfix.pt` (RD-C2). Four
      outcome fields are new (`plateau_epoch`, `primary_stopped_by`, `primary_gpu_s`,
      `hfix_path`). Ladder item 3's `hfix: false` is legal only at amendment ≥ 2 (R-T2a).
    - *`hard_ceiling` is stored verbatim* (X4), superseding the Task 16a mapping that Flag 20
      quotes.
    - *cap_S (§2.2):* each P seed contributes `primary_gpu_s` (RD-C3). It is computed by the
      uncharged `cap` row and written to the derived layer. An S sweep stops at the first
      boundary ≥ cap_S / 4 (R3), and an S final at the nearest boundary.
    - *The sweep (§4.2):* truncation-only validation; X9's seed-0, no-test entry point (this
      resolves Flag 18's parked item); integer-count selection with ties to the lower LR; the
      all-diverged rule; the two config layers with PF07b (R20); sweep LRs in the frozen layer
      (RD-C4).
    - *Evaluation inside the child (§8.6):* the GPU stage runs between `evaluating` and `done`
      and is charged with the attempt (X1, R5).
    - *The throughput guard (new §8.7):* a 60% alert in the loop, a 75% halt in the queue, raw
      pilot reference, refused (fail closed) on CUDA without a table (R-T19b), D < 0.85
      reported, not applied (X8). Cost if wrong: spurious halts, at worst one per run, or a
      missed slowdown.
