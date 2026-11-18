# Digest 02 — the TRAINING stack (Arms P/S/R, stopping, checkpoint, snapshots, seeds, AMP)

Read at HEAD 9d034d0 (clean tree). All refs are `file:line` at HEAD. "02" = docs/architecture/02-training.md,
"01"/"04"/"05"/"06" likewise; "PR" = prereg/preregistration.md; "CR" = docs/superpowers/phase2-prep/closure-register.md;
"AU" = docs/superpowers/phase2-prep/audit-02-training.md; "AU56" = audit-05-06-experiments-engineering.md.
Binding order (00-PROJECT §6): research/* > 0x; 01–04 win on science, 06 wins on lifecycle (06:300-303).
PROPOSED = spec is silent, signature/rule is mine. **[G2]** = needed for P1/G2; **[later]** = P2+/G3/eval only.

Frozen set (verified, `frozen_paths()` output): configs/backbones/b{1,2,3}.yaml, configs/mu/pipeline.yaml,
src/jepa_mu/{__init__,data/__init__,data/masks,data/tokenizers,models/__init__,models/recipes,utils/__init__,
utils/hashing,utils/numeric}.py, all of src/jepa_mu/mu/*.py. **NOT frozen:** models/encoders.py, models/predictors.py,
data/registry.py, data/splits.py. New files models/ema.py, utils/seeding.py are fine as long as no frozen file
imports them (models/__init__.py and utils/__init__.py are frozen and must stay import-free; 06:208-214).
Phase-2 code may import jepa_mu.mu.predictor_side / mu.aggregate (needed for step0_mu.json) but never
jepa_mu.mu.predict (06:216-218; it pins BLAS threads to 1).

---------------------------------------------------------------------------------------------------
## 1. Module-by-module requirements

### 1.0 Pinned constants (all [PIN:G1] unless noted; copied verbatim into PR §10.7, PR:1946-2107)

| Item | Value | Ref |
|---|---|---|
| Optimizer | AdamW, β=(0.9, 0.999), eps 1e-8 | 02:107; PR:1964 |
| Weight decay | 0.05 on `weight` of every nn.Linear, nn.Conv1d/2d (incl. patch/frame `proj`, Arm-S head); 0 on every bias, all norm params, nn.Embedding, positional/channel tables, mask vector, predictor mask query + pos table, TokenwiseLinear weight AND bias. "By module type, never by ndim" | 02:108 (A24); AU item 14 lists TokenwiseLinear bias too |
| Base LR | tuned ∈ {3e-4, 1e-3, 3e-3}; **1e-3** for P1 timing runs, G2 smoke runs, P6 anchor (A25) | 02:391, 02:682-685 |
| Schedule (A23) | S = spe·cap; W = max(3·spe, round_half_up(0.05·S)); lr_k = base·(k+1)/W for k<W; else η_min + (base−η_min)·½(1+cos(π(k−W)/(S−W))), η_min = base/100; k ≥ S (Arm S only): η_min. Length = epoch cap, never realized stop | 02:110; PR:1967 |
| Batch | 256, `drop_last=True`; OOM fallback = grad accumulation, micro-batch 128 (or 64), per-(cell,arm), fixed at G3, never changes mid-run, each micro-loss weighted by its share | 02:111, 02:121; 01:689-694 |
| Clip | global-norm 1.0 over online encoder + predictor (S: encoder + head) | 02:112 |
| Epoch caps | TS 300, AudioMNIST 100, SC 80, anchor 200, smoke 75 (fixed horizon); tabular = floor(1.6 GPU-h ÷ mean over 3 families of projected full-protocol epoch time (measured ÷ D)), infeasible < 50 | 02:113-115, 02:680; PR:1970 |
| Patience | max(8, ceil(0.1×cap)): TS 30, AU 10, SC 8, anchor 20 | 02:193-194 |
| Plateau rel. threshold | 1e-3 strict, both arms (mirror) | 02:195-201 |
| EMA | θ̄←θ at step 0; after every optimizer step θ̄←m·θ̄+(1−m)·θ in fp32; m_k = m₀+(1−m₀)·k/S, m₀=0.996, S=spe·cap (k=0,1,…) | 02:133-143; recipe yaml `ema:` b1.yaml:40-44 |
| Hard ceiling (S) | 3 × Arm-P epoch cap epochs | 02:349-350 |
| Val draws | 8 per val sample, d∈{0..7}, `np.random.default_rng(2000+d)`, val split in index order, batches of 256; multiblock: simulate 256, keep first n | 02:173-186 |
| Snapshot probe set | `medprobe` (2,048, or whole train split for 900/1,075-row alternates) | 02:489-491 |
| Realized count | κ=1, t=end of epoch 5 (secondaries κ=2; t=epoch 2) | 02:511 |
| Seed root | `np.random.SeedSequence([20261118, cell_id, arm_id, seed_index, stream_id])` | 02:554-566 |
| Determinism | cudnn.benchmark=False; use_deterministic_algorithms(True, warn_only=True); CUBLAS_WORKSPACE_CONFIG=:4096:8 | 02:537-541; 06:479-486 |
| AMP | bf16 autocast fwd+loss (teacher included); extraction/snapshots/retrieval fp32 no autocast; matmul+cudnn allow_tf32=False at process start; no GradScaler | 02:522-527 |
| Ckpt cadence | epoch boundaries only, first boundary ≥ 10 min after previous; no mid-epoch ckpt | 02:586-591; A13 |
| Augmentation | none, either arm | 02:319 |

Derived (computed, rule from 02:110/193/396): W_ep and floors — forda/elecdev/pendigits W=15·spe (W_ep 15, stop
floor e ≥ 45); AU W=5·spe (floor 15); SC W=1,324=4·spe (floor 12); anchor W=10·spe (floor 30); smoke spe 175, cap 75:
S=13,125, W=round_half_up(656.25)=656 (=3.75 epochs). P-sweep horizon ceil(cap/4): TS 75, AU 25, SC 20, tab ceil(cap_tab/4).
spe at b256 (manifests split_counts.train // 256): forda 12, elecdev 31, pendigits 26, sc35 331, audiomnist 78, adult 137,
helena 183, jannis 235, cifar100 175 (matches AU:784-796).

### 1.1 utils/seeding.py [G2]  (06 §6.2 names it, 06:205, 06:467)
Responsibility: the one seed rule of 02 §7.3 (A35); determinism flags; RNG capture/restore.
- Streams (02:556-561, verbatim names): 0 init, 1 data order ("one generator per run, advanced once per epoch and
  checkpointed at epoch boundaries"), 2 masks, 3 probe ("with the probe-seed index appended"), 4 library globals
  ("python, numpy and torch seeds and each dataloader worker's seed, taken from a spawned child of this SeedSequence,
  never from stream 1's own state"; 06:470-474 "via generate_state").
- Sweep runs use seed 0's streams 0–2 (no own stream) (02:560-561). Arm R reuses Arm P's init stream; S inits
  independent of P (02:562-563). Seed indices P {0,1,2}, S {0..4} (02:568). Val draws are their own stream (2000+d).
- cell_id integer = 0-based row of byte-sorted `results/cells.csv`, assigned over the full 26-row list before any G3 drop
  (05:148-155). P1 runs "use the same scheme with their own cell ids" (02:563) — see gap G8.
PROPOSED API:
```python
ROOT = 20261118
class Arm(IntEnum): JEPA = 0; SUP = 1; RAND = 2          # PROPOSED: 02 says "fixed enums" but lists none (gap G8)
class Stream(IntEnum): INIT = 0; DATA = 1; MASK = 2; PROBE = 3; LIBRARY = 4
def seed_sequence(cell: int, arm: Arm, seed: int, stream: Stream, *extra: int) -> np.random.SeedSequence
def generator(cell, arm, seed, stream, *extra) -> np.random.Generator          # np.random.default_rng(ss) (PCG64)
def torch_init_seed(cell, arm, seed) -> int     # int(ss(INIT).generate_state(1, np.uint64)[0]); Arm.RAND -> uses Arm.JEPA
def seed_library_globals(cell, arm, seed) -> dict[str, int]   # stream 4 generate_state(4, uint32): python random,
                                                                # np legacy, torch.manual_seed (cpu+cuda), worker base
def worker_init_fn_for(cell, arm, seed) -> Callable[[int], None]
def apply_process_flags() -> None   # benchmark False; deterministic(True, warn_only=True); allow_tf32 x2 False;
                                    # asserts os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8" (must be set pre-CUDA-init)
def rng_state(**gens: np.random.Generator) -> dict   # torch cpu, cuda (all devices), np global, python random, + gens
def restore_rng_state(state: dict, **gens) -> None   # Generator.bit_generator.state = saved dict (AU K4)
```
Init procedure (PROPOSED, implements AU item 25 / K9 "init on the CPU"): `torch.manual_seed(torch_init_seed(...))` →
`build_encoder` → (P) `build_predictor` / (S) head, all on CPU, fixed build order (encoder first so Arm R's encoder is
bitwise P's) → `.to(cuda)` → re-seed globals from stream 4. build_encoder/build_predictor take no generator; they use
torch's global CPU RNG (encoders.py:62-66, predictors.py:51-55), hence the reseed-then-build discipline.
Note verified: in this torch (2.15.0+cu132) `cudnn.allow_tf32` defaults **True**, `matmul.allow_tf32` False — A31 flag needed.

### 1.2 models/ema.py [G2]  (06:177 "EMA teacher (no grads, no optimizer state)")
- θ̄ ← θ exactly at step 0; update after every optimizer step in fp32; m_k as §1.0; "carries no gradients and no
  optimizer state … stored fp32" (02:141-143). Teacher sees full unmasked sequence under no_grad (01:411-417).
- Teacher forward runs under the training bf16 autocast (02:522-523 "including the teacher forward").
- Not a μ input (02:152-157); recipe keys `ema.m0/m_end/schedule=linear/steps=epoch_cap` (recipes.py:62-69).
PROPOSED:
```python
def ema_momentum(k: int, total_steps: int, m0: float, m_end: float) -> float   # m0 + (m_end - m0) * k / total_steps
class EMATeacher(nn.Module):
    def __init__(self, online: nn.Module)            # deepcopy, requires_grad_(False), float32, eval()
    @torch.no_grad()
    def update(self, online: nn.Module, m: float) -> None   # torch._foreach_lerp_(teacher, online, 1 - m)  (fp32)
    @torch.no_grad()
    def forward(self, values: Tensor) -> Tensor      # encoder(values, visible_idx=None) -> (B, T, d_fam)
```
EMA covers all encoder parameters (incl. InputStage pos/channel/mask_vector; mask_vector unused by teacher — harmless).
Buffers (`weight_mask`, `channel_of_token`) are non-persistent constants (encoders.py:90, 118).

### 1.3 train/ shared optimizer/schedule pieces [G2]  (PROPOSED module `train/optim.py`; 06 §2.1 lists only
jepa/supervised/stopping/checkpoint, and 06 owns placement only — 06:294)
```python
def warmup_steps(spe: int, cap_epochs: int) -> int   # max(3*spe, round_half_up(Fraction(spe*cap_epochs, 20)))  exact
def lr_at(k: int, base: float, spe: int, cap_epochs: int) -> float
def warmup_epochs(spe: int, cap_epochs: int) -> int  # PROPOSED ceil(W/spe) — gap G3 (needs user)
def param_groups(*modules: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]   # (decay, no_decay)
def build_adamw(modules, base_lr) -> torch.optim.AdamW   # [{"params":decay,"weight_decay":0.05},{"params":nd,"weight_decay":0.0}]
```
param_groups rule: for each module m in `named_modules()`, for each `(n, p)` in `m.named_parameters(recurse=False)`:
decay iff `isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d)) and n == "weight"`; else no-decay. Assert every parameter is
in exactly one group (AU item 14). With the current code this puts InputStage.pos/channel/mask_vector
(encoders.py:112-119), Predictor.pos/mask_query (predictors.py:54-55), TokenwiseLinear.weight/bias (encoders.py:91-92),
all LayerNorm/GroupNorm params in no-decay; embed.proj (nn.Linear, encoders.py:111), qkv/proj/fc1/fc2, convs,
mixer token/channel MLP Linears, in_proj/out_proj in decay. LR set before each optimizer step (AU item 13).

### 1.4 train/jepa.py — Arm P [G2]
Loss (02:80-95, A17–A19; PR:1961-1963):
> L = (1/B) Σ_i (1/|M_i|) Σ_{t∈M_i} (1/d_fam) ‖ĝ_t − LN(z_t)‖², computed in fp32 (02:80)
Target: `F.layer_norm(z.float(), (d_fam,), eps=1e-5)`, no affine, on the teacher trunk's returned latents (after its
own final norm; B2 has none), under no_grad (02:87-89). Anchor: predictor runs once per target block (4 passes), each
with context features + that block's queries; L = mean over 4 blocks; union never formed; block order = sampling order
of `simulate_multiblock_batch` (02:91-95).
Context interface: B1 `encoder(values, visible_idx)` → (B, T_vis, d); B2/B3 → (B, T, d), caller gathers visible
positions and discards filled ones before the predictor (01:424-430; encoders.py:24-27). Predictor:
`predictor(ctx, ctx_idx, tgt_idx)` with rectangular (B, T_tgt) idx (predictors.py:58-69).
Masks (02:123-129, A20): main process, one call per optimizer step, `sample(spec, rng_mask, 256)` or
`simulate_multiblock_batch(spec, rng_mask, 256)` for anchor/smoke rows, before any micro-batch split; workers never draw.
Every kind gives a constant per-row count inside one call (ts: C·masked_steps; spec 32; tab n_masked; multiblock:
context cropped to the batch minimum, each target block exactly h·w) → index tensors are rectangular.
Step algorithm (pseudo-code; only where 02 fixes it):
```
for e in epochs (1-based): perm = rng_data.permutation(n_train)      # one call per epoch (02:120-121, A35)
  for j in 0..spe-1:   k = (e-1)*spe + j
    idx = perm[256j : 256(j+1)];  m = draw(rng_mask, 256)           # main process
    set lr_k on both groups;  [cuda event start]                    # bracket per 02:345-346
    z = teacher(values) under bf16 autocast, no_grad; tgt = LN(z.float())
    for micro in split(256, micro_batch): loss_mb = jepa_loss(...)*(n_mb/256); loss_mb.backward()
    if not finite(L): stop diverged (02:572-576)
    clip_grad_norm_(online+predictor, 1.0); opt.step(); opt.zero_grad()
    ema.update(online, m_k)                                          # k = index of this update
    [cuda event end];  if k+1 in snapshot_steps: snapshot (outside bracket)
  gpu_s += Σ event pairs (synchronize once per epoch; AU item 16/K11)
  v_e = val_loss(); stopper.update(e, v_e); ...; checkpoint if ≥10 min or stopping
```
Validation (02:173-188; A22): eval(), current EMA teacher, no_grad, training bf16 autocast; teacher once per sample per
evaluation, reused for 8 draws; value = mean over draws of the training-loss formula (per-sample ℓ_i averaged over all
n_val samples, then mean over d). Every epoch, full val split (no subset; Q7).
Predictor init (02:236-263): D6 for every run (asserted pred_init_gain absent ⇒ 1.0); smoke runs only:
`apply_pred_init_gain(pred, g)` (predictors.py:90-103) after build, before optimizer, fresh start only, never on resume.
g from `prereg/mu-v1/smoke_pair.json` pair: `mulo`=cifar100pis0020 gain **10**, `muhi`=cifar100pis0010 gain **5**
(read from the file; 05:181-185).
step0_mu.json (02:276-302) [G2]: fresh start, after gain, before step 0:
`w_p = predictor_linear_path(predictor)` (predictors.py:79-87); `ps = pred_side_from_matrices(w_p[None], p_tgt)`
(mu/predictor_side.py:146); `n = unstable_count(np.asarray(cell["r_modes"], float64), ps.t[0])` (mu/aggregate.py:154);
`p_tgt`, `r_modes`, `unstable_count_min/max` from `prereg/mu-v1/cells/cifar100pis00NN__b1.json` (e.g. pis0020 p_tgt
0.425888061523, r_modes len 2352). Fields (02:292-296): run_id, cell_id, pred_init_gain, unstable_count (int),
frac_unstable, mu_max, n_excluded_pred, filed_unstable_count_min, filed_unstable_count_max, setting_class (zero|positive
from smoke_pair.json grid[].class), class_agrees; canonical_json (hashing.py:53). frac_unstable/mu_max for one draw: not
written in 02 — use aggregate's per-draw definitions (aggregate.py:217-229): count/(len(r)·#valid t), r_max·max(valid t)
(gap G21). Never re-seed on it.
Fixed-horizon modes [G2]: smoke runs 75 epochs, no plateau (02:680); P1 timing runs ≤30 epochs, never plateau-stop,
validation every epoch, snapshots + ckpt writes inside the timed loop (05:423-427).
Seed-0 continuation [later] (02:213-225; A27): primary fixed at e*, never overwritten; continue to H_fix = cap; record
gpu_s at plateau stop; Arm S never continues.
PROPOSED API:
```python
@dataclass(frozen=True)
class MaskIdx: ctx: Tensor  # (B, T_ctx) long, ascending per row
               tgt: tuple[Tensor, ...]  # 1 block (B, T_tgt) for per-sample kinds; n_pred=4 blocks (B, h*w) for multiblock
def mask_indices(spec: MaskSpec, rng: np.random.Generator, n: int) -> MaskIdx   # one masks.* call; asserts rectangular
def jepa_per_sample_loss(encoder, predictor, targets: Tensor, values: Tensor, idx: MaskIdx, fill: bool) -> Tensor  # (B,) fp32
def teacher_targets(teacher: EMATeacher, values: Tensor) -> Tensor   # LN(z.float()), (B, T, d_fam) fp32, no_grad
def train_epoch(state: JepaState, loader, epoch: int) -> EpochStats
def validate(state, val_values: Tensor, val_masks: ValMasks) -> float
def run_jepa(cfg: RunConfig, run_dir: Path) -> RunOutcome     # fresh-or-resume, plateau / fixed-horizon / sweep modes
```

### 1.5 train/supervised.py — Arm S [G2 for shape pass + S plateau pilots; compute cap later]
- Identical embedding + trunk + `Linear(d_fam → n_classes)` on mean-pooled final-block feature; plain CE, no label
  smoothing; no masking, no EMA, no predictor; optimizer/WD/clip/batch/warmup-cosine identical; cosine length = the
  cell's **Arm-P epoch cap**; past it LR holds at η_min (02:310-317; 01:364-366). Head init torch default.
- Plateau mirror rule on val top-1 (02:200-201, 02:361-363). Stops at min(plateau, compute cap, hard ceiling 3×cap)
  (02:349-350). Raw supervised **test** accuracy of its own head logged as a secondary sanity number; head discarded at
  eval, probe refit on frozen trunk (02:58-66).
- S plateau pilots at P1: `b1`, `sup`, seed 0, S's own plateau rule, ceiling = slot's planned cap (tabular: time-cap
  computed first); record plateau epoch and share of ceiling used (05:437-444).
PROPOSED:
```python
class SupervisedNet(nn.Module): encoder; head: nn.Linear(d_fam, n_classes)
    def forward(self, values) -> Tensor      # head(encoder(values).mean(1)) logits
def sup_loss(net, values, y) -> Tensor        # F.cross_entropy(logits.float(), y)
def val_top1(net, values, y, batch=256) -> float
def run_supervised(cfg: RunConfig, run_dir: Path, cap_gpu_s: float | None) -> RunOutcome
```

### 1.6 Arm R [later: P2+/P7]
Per cell: family encoder at init, seed-matched to P's 3 seeds, frozen, §5 probe protocol; zero training GPU-s (02:369-373).
Eval mode at init, no BN recalibration; **anchor has no Arm R** (04:191-194). Init = P's stream 0 (02:562); AU K9 adds
`init.pt` saved by every P run at step 0 — PROPOSED: rebuild from stream 0 on CPU AND verify against P's `init.pt`
sha256 (belt and braces). Results run_id `p7-{ds}-{bb}-rand-s{k}` (05:981). Probe stream uses Arm.RAND (PROPOSED).
`init.pt` is also needed for A32's "or step 0 if there is none" primary (02:574-575) — so every final run (P and S) keeps it.

### 1.7 train/stopping.py [G2]
Rule (02:192-201, A15; PR:1995-2002), epochs 1…cap, validation at end of each epoch:
```
improved(P) iff v_e < best*(1-1e-3);  improved(S) iff a_e > best*(1+1e-3)   (strict; ties are not improvements)
on improve: best <- v_e; e* <- e      else: nothing moves (sub-threshold gain does not reset)
best initialised at epoch 1's value (step 0 unused)
stop at end of epoch e iff e - e* >= patience AND e >= W_ep + patience
primary checkpoint = e*;   cap reached without stop -> stopped_by=epoch_cap, primary e*  (AU item 3; implied)
non-finite train/val loss -> stop at once, stopped_by=diverged, primary = best finite-val ckpt or step 0 (02:572-576)
```
Compute cap (02:340-348, A26): cap_S = mean over P's 3 seeds of (pretrain GPU-s at plateau stop + GPU-s of all 9
probe fits if on GPU, **0 on CPU**); 04:131 puts linear probes + kNN on CPU ⇒ probe term = 0. S stops at "the boundary
whose cumulative GPU-s is nearest to cap_S, predicted from the running mean epoch time" (02:347-348). PROPOSED exact:
stop at end of epoch e iff G_e + Ḡ_e/2 ≥ cap_S, Ḡ_e = G_e/e (running mean of this run); log cap_residual_s = G_e − cap_S.
S-sweep truncation is a DIFFERENT rule: "the first epoch boundary ≥ 25% of cap_S GPU-s" (02:396).
Stop-reason enum used by 02: plateau, epoch_cap, compute_cap, hard ceiling, diverged; 05:996 enum lacks
`hard_ceiling` (gap G5).
PROPOSED:
```python
StopReason = Literal["plateau", "epoch_cap", "compute_cap", "hard_ceiling", "diverged", "manual"]
def patience_for(cap_epochs: int) -> int                      # max(8, math.ceil(cap_epochs / 10))  (integer ceil, exact)
@dataclass class PlateauStopper:
    mode: Literal["min", "max"]; patience: int; warmup_epochs: int; rel: float = 1e-3
    best: float | None = None; best_epoch: int | None = None; fired: bool = False; stop_epoch: int | None = None
    def update(self, epoch: int, value: float) -> bool          # returns improved; raises on non-finite (caller -> diverged)
    def should_stop(self, epoch: int) -> bool
    def state_dict(self) -> dict; def load_state_dict(self, d: dict) -> None
def cap_s(gpu_s_at_plateau_stop: Sequence[float], probe_gpu_s: Sequence[float] = (0.0, 0.0, 0.0)) -> float  # mean of sums, len 3
def compute_cap_stop(cum_gpu_s: float, epochs_done: int, cap_gpu_s: float) -> bool
def s_sweep_truncated(cum_gpu_s: float, cap_gpu_s: float) -> bool  # cum >= 0.25 * cap
def hard_ceiling_epochs(p_cap_epochs: int) -> int                  # 3 * p_cap
def p_sweep_epochs(cap_epochs: int) -> int                         # ceil(cap / 4)
```

### 1.8 train/checkpoint.py [G2]
Contents — **02 §8.2 verbatim (02:599-608):**

| Group | Contents |
|---|---|
| Identity | config hash, gate-1 manifest hash, seed-table row, schema version, git commit |
| Weights | online encoder, predictor (Arm P), head (Arm S), **EMA encoder (fp32)** |
| Optimizer | AdamW state, LR-schedule position (derived from step counter, stored for validation) |
| Counters | global step, epoch (checkpoints land on epoch boundaries, so no batch index is needed) |
| RNG | torch CPU + CUDA states, numpy generator state, python `random` state, the per-run mask-stream generator state |
| Stopping | best val metric, best-epoch pointer, patience counter |
| Accounting | accumulated CUDA-event GPU-seconds (§2.2) |
| Logging | mediator snapshot cursor (last completed snapshot step) |

PROPOSED additions (from AU §4 K-items, class D25): data-order generator state (stream 1, 02:120-121 says
"checkpointed at epoch boundaries" — §8.2's RNG row does not list it explicitly); `val_masks_sha256` in Identity (K5);
seed tuple `[20261118, cell, arm, seed]` instead of "seed-table row" (no table pre-G3, gap G7); `micro_batch`;
`plateau_fired, plateau_stop_epoch, gpu_s_at_plateau_stop, primary_path` (K6); in-RAM best-weights copy (K1, see D09);
`pred_init_gain_applied: true` + `step0_mu_sha256` (K12); no scaler field, loader asserts absence (K14);
`sv_c0` (step-0 centred singular values, needed by the realized count after resume) or re-read from mediators.jsonl.
Atomicity (02:612-620, [PIN:G3]): write `ckpt/.tmp.pt` → fsync file → rename to `ckpt/last.pt` (previous last → prev.pt)
→ fsync directory. Retention while running: last.pt + prev.pt + best.pt (primary); after completion prev.pt pruned. On
startup try last.pt then prev.pt (torch.load + schema + config-hash check); delete nothing.
**Resume invariants — 02 §8.4 verbatim (02:640-657):**
1. **Config identity.** Refuse to resume if the config hash or gate-1 manifest hash differs — a resumed run is the same experiment or it is no experiment.
2. **Exact data-stream replay.** Resume always lands on an epoch boundary (§8.1): the next epoch's sampler permutation is regenerated from f(run_seed, epoch) and the mask-stream generator state is restored from the checkpoint. The resumed run consumes exactly the batches and masks the crashed run would have — with no mid-epoch fast-forward machinery to get wrong.
3. **Schedules are functions of the step counter only.** LR, EMA momentum, warmup, snapshot cadence, and checkpoint timing never read the wall clock (except the 10-minute checkpoint timer itself, which is best-effort by definition).
4. **Compute accounting is monotone and bounded-loss.** GPU-seconds accumulated since the last checkpoint die with the crash (≤ one checkpoint interval — ~10 min plus one epoch); the persisted counter never double-counts. This bounded loss is an accepted bias noted in the cap computation.
5. **Mediator idempotency.** Snapshots are keyed by step; a replayed snapshot overwrites its own key, so logs stay duplicate-free without coordination.
6. **Stopping state travels.** Best-metric/patience restore exactly; a crash can never reset patience and silently extend training.

(Inv. 2's "regenerated from f(run_seed, epoch)" conflicts with §7.3's stateful generator — gap G1; inv. 5 conflicts with
04/PR "appended … never recomputed" — D21.) Process level (02:661-667): training script "safe to kill at any instant and
safe to restart unconditionally"; supervisor belongs to 06.
PROPOSED:
```python
SCHEMA_VERSION = 1
class CheckpointCorrupt(RuntimeError): ...
def atomic_torch_save(obj: dict, path: Path) -> None           # tmp in same dir, fsync, os.replace, fsync dir
def save_checkpoint(run_dir: Path, payload: dict) -> None       # rotates last->prev, then atomic last
def load_checkpoint(run_dir: Path, *, config_hash: str, manifest_hash: str) -> dict   # last, then prev; else CheckpointCorrupt
def write_weights(path: Path, weights: dict[str, dict[str, Tensor]]) -> str   # init.pt / best.pt / primary.pt / hfix.pt; returns sha256
def truncate_logs(run_dir: Path, step: int) -> None             # D21: atomic rewrite of train_log.csv / mediators.jsonl
class GpuSecondsMeter:   # CUDA-event bracket (02:335-348); start()/stop() per step; epoch_total() syncs once
```
Run dir layout (06:351-363): config.yaml, meta.json, status.json (heartbeat every 60 s, 06:605), train_log.csv
(one row/epoch: losses, lr, val metric, img/s, epoch wall-clock), events.jsonl, mediators.jsonl, gpu_log.csv, tb/,
ckpt/{last,prev,best}.pt, features/.

### 1.9 mediators/snapshots.py [G2 — G2's pass statistic reads it, 05:464-467]
Instrument (02:486-514; 04:298-313; PR:1817-1846):
- Input: medprobe indices (`<processed>/medprobe.json`, indices into the train split; registry.py:34, splits.py:72),
  online encoder, eval mode, full unmasked sequence, terminal layer (after final norm; B2 last stage), mean-pooled,
  **fp32 no autocast, TF32 off** → (n_probe, d_fam) → float64 CPU singular values, uncentred and centred (column-mean
  subtracted). Full vectors logged. 04:302-303: "SVDs run on CPU, asynchronously".
- Steps (A28; 02:492-499): s_0 = 0 (after init and gain, before step 1); quarter k=1…20 at round_half_up(k·spe/4)
  ("after s optimizer steps"); then 5j·spe for j ≥ 2; plus kind=primary (weights at e*) and kind=final (last step;
  seed 0: H_fix step). spe < 4 ⇒ duplicates collapse (spe 3: 1,2,2,3,4,5,5,… → distinct only). x = step/spe.
  Examples: spe 12 → 3,6,…,60; spe 31 → 8,16,23,31,39,47,54,62,…,155.
- RankMe = exp(−Σ p_i log p_i), p_i = s_i/Σ s_j over all min(n, d_fam) values; 0·log0 = 0; no ε; not normalized (04:309).
- Realized count = #{i : s_c,i(t) > κ·s_c,i(0)}, strict, both descending-sorted, t = step 5·spe, κ = 1; secondaries
  κ = 2 (t = 5) and t = 2·spe (κ = 1) (04:312; 02:511).
- Early-rank slope = OLS slope of centred RankMe vs x over all snapshots with step ≤ 5·spe (21 points nominal).
  One-epoch diagnostic = same over step ≤ spe (5 points: 0, ¼, ½, ¾, 1). Log distinct-point counts.
- Retrieval audit (02:514) is eval/retrieval_audit.py's (04 §3.4; masks 1001/1002, primary ckpt only) — not this module.
- mediators.jsonl row fields (06:357-358): step, epoch_frac, rankme, rankme_c, full singular-value vector,
  realized_unstable_count, probe_set_hash. PROPOSED add `kind` (cadence|primary|final), `sv`, `sv_c`.
PROPOSED:
```python
def snapshot_steps(spe: int, last_step: int) -> list[int]       # sorted distinct cadence steps (no primary/final)
@torch.no_grad()
def embed(encoder: nn.Module, values: Tensor, batch: int = 256) -> Tensor   # autocast disabled, fp32, mean over tokens
def singular_values(x: np.ndarray, centred: bool) -> np.ndarray   # float64, descending (np.linalg.svd(compute_uv=False))
def rankme(s: np.ndarray) -> float
def realized_unstable_count(s_t: np.ndarray, s_0: np.ndarray, kappa: float = 1.0) -> int
def ols_slope(x: Sequence[float], y: Sequence[float]) -> float
def trajectory_summaries(rows: list[dict], spe: int) -> dict   # early_rank_slope, n_pts, one_epoch_slope, n_pts1, counts
class SnapshotLogger:   # 1-thread executor for SVDs; write(); join() before every checkpoint (K10) and at stop
```

### 1.10 AMP/bf16 + determinism policy [G2] — values in §1.0. Implementation notes: autocast context for train step and
validation (P and S); `torch.autocast("cuda", enabled=False)` + fp32 inputs for `embed`; loss and accumulation `.float()`;
optimizer/EMA fp32. `warn_only` warnings captured once each into events.jsonl (06:482-486). No torch.compile; SDPA
default backend, logged (D02). Gate-1 hash check at process start (02:548-550) = 06's `jepa_mu.mu.verify --hash-only`
+ manifest-vs-tag check (06:549, 06:560-564).

### 1.11 Tuning sweep mechanics as code must implement [later: G3 → P2+]  (02 §4.2 table 389-403; PR:2036-2043)
Grid {3e-4, 1e-3, 3e-3} (2-point {3e-4, 1e-3} only if G3 selects it, then everywhere). Seed 0 only, per arm × cell.
Streams = seed-0 streams 0–2. Schedule = full-cap schedule truncated: P at ceil(cap/4) epochs, S at first boundary
≥ 25% cap_S GPU-s. No plateau stop; P: probe extraction only at truncation; S: validation only at truncation. Selection:
P = val linear-probe top-1 at truncation (online encoder features, 04 §2 probe, its own 3-LR grid, probe seed 0 only);
S = val top-1 of its own head. Value at truncation counts; ties → lower LR; non-finite loss before truncation ⇒ ineligible;
all diverge ⇒ lowest LR, logged. Never reused as a final's prefix. Winner reused for all seeds. Order: P sweep → P
finals → cap_S → S sweep → S finals. Excluded from cap_S, counted in budget ledger under `tuning` (05:852-853).
Winner/cap written by runner to `configs/derived/{run_id}.json` (05:173-200, 05:833-836). run_id suffix `-lrA/B/C` (05:122, 05:826).
Code needs: a `mode="sweep"` in run_jepa/run_supervised (truncation, no stopper, validate-only-at-end), a selection
function `select_sweep_lr(points: list[SweepPoint]) -> float` (PROPOSED), and P-sweep hook into eval/features + linear_probe.

---------------------------------------------------------------------------------------------------
## 2. 02 §9 per-phase parameter table — verbatim (02:673-685)

| Phase (experiment-design §6) | Arm P epochs (cap) | Patience | Arm S | Notes |
|---|---|---|---|---|
| P2 TS (FordA, ElectricDevices, PenDigits) | 300 | 30 | compute-capped | T = 31/12/16; cheapest cells |
| P3 AudioMNIST | 100 | 10 | compute-capped | 64 tokens |
| P4 SpeechCommands v2 (35-class) | 80 (pilot-fixed) | 8 | compute-capped | largest dataset; ~3.7 h/run plan |
| P5 Tabular × 3 | tabular time-cap (§1.2) | formula §1.6 | compute-capped | slots fixed at gate 3 |
| P6 Anchor CIFAR-100 (B1, B3) | 200 | 20 | — (no scratch arm: ED row 12; 05 §9 item 4) | home-regime tie-in |
| P1 smoke test (CIFAR-100, B1, 2 configs straddling the μ boundary) | 75 | — (fixed horizon) | — | *deliberately not plateau-stopped*: it reproduces the published boundary protocol, and is the calibration input for H2's sign threshold θ\* (rule frozen at gate 1, value instantiated at gate 3 — 04-evaluation §7.3). *As ruled 2026-11-09:* the two configs are 07 D13's init-gain pair, set through `pred_init_gain` (§1.8). "The published boundary" is the paper's tabular boundary (Fig. 4) plus that pair, and θ\* = 0 in `frac_unstable` units. *Superseded at the second checkpoint (2026-11-09, 07 §8 item 12):* the pair **no longer sets θ\***. θ\* is the per-domain median `frac_unstable` of the primary cells, computed from μ alone and frozen at gate 1; the pair stays the μ-collapse sanity check, and each run logs its own step-0 \|U\| (§1.8) |

*LR for the runs that are not swept (A25).* The P1 timing runs, the two G2 smoke runs and the P6 anchor use base LR
1e-3. That is upstream DvD's `lr: 0.001` (`cifar100_vits4_ep100.yaml`), and also the middle grid point. Their schedule
follows §1.2.

---------------------------------------------------------------------------------------------------
## 3. What the P1 pilot measures (training-time numbers) — sources 05:408-488, 02:111/113-115/189-191/590, AU §3.5

1. Per slot (8 timing runs, b1, jepa, seed 0, ≤ 30 epochs, never plateau-stop): img/s, epoch wall-clock, peak VRAM,
   dataloading overhead (05:408-410), with validation every epoch on the full val split, snapshots and checkpoint writes
   inside the timed loop (05:423-427).
2. Shape pass: every other (backbone × slot × arm) — 40 runs × 200 optimizer steps (or one epoch if shorter) + 1
   validation + 1 snapshot + 1 checkpoint write (05:428-436) → per-(family, arm, slot) full-protocol epoch time.
3. Arm S plateau runs: 8 × (b1, sup, s0) under S's plateau rule, ceiling = planned cap (tabular: time-cap first);
   records plateau epoch and share of ceiling used (= f) (05:437-444). No plateau ⇒ projected at 100% of cap_S.
4. Thermal discount D = median throughput min 40–60 ÷ median min 0–5 of the 1 h re-bench, capped at 1 (05:583-586; A14).
5. Per-(cell, arm) micro-batch from measured peak allocated VRAM ≤ 3.3 GiB (02:111; 05:533-535; A12).
6. Tabular epoch time ⇒ tabular cap = floor(1.6 h ÷ mean over 3 families of measured ÷ D) (02:113-115).
7. Validation cost share (02:189-191 estimate 16–46%) — counted by G3; longest measured epoch recorded (02:588-590; A13).
8. Smoke pair (2 × 75 epochs): finite losses; early-rank slope epochs 0–5; realized unstable count at epoch 5;
   step0_mu.json `class_agrees` (05:464-488).
9. AU item 28 / D13 additions (not in 05 text, class D): ≥ 2 forced checkpoint writes per timing run, per-component
   wall-clock (train steps, validation, snapshots, ckpt I/O, data), the 2-epoch resume-equivalence test on GPU,
   one SC probe fit + one attentive fit timed (eval digest).

---------------------------------------------------------------------------------------------------
## 4. Tests the spec implies

| Test | Assertion (values) | Source |
|---|---|---|
| test_warmup_steps | (spe,cap)→W: (12,300)→180; (331,80)→1324; (175,200)→1750; (175,75)→656 (rhu 656.25); (137,57)→411 (3·spe binds) | 02:110 |
| test_lr_at | base 1e-3: lr_0 = base/W; lr_{W−1} = base; lr_W = base; lr_{S−1} → η_min⁺; lr_S = lr_{S+100} = 1e-5 | 02:110 |
| test_ema_momentum | m_0 = 0.996; m_k = 0.996+0.004·k/S; m_{S−1} < 1.0; recipe m0/m_end read from yaml | 02:136-140 |
| test_ema_init_exact_and_fp32 | teacher state == online state bitwise at step 0; dtype fp32; requires_grad False; not in any optimizer group | 02:134, 02:141-143 |
| test_ema_update_formula | one update with m equals m·θ̄+(1−m)·θ to fp32 ulp | 02:135 |
| test_param_groups_by_type | every param in exactly one group; TokenwiseLinear weight+bias, pos/channel/mask_vector/mask_query/pred pos, all LN/GN, all biases → no-decay; every Linear/Conv weight (incl. embed.proj, in_proj/out_proj, S head) → decay; per family for one geometry of each tokenizer kind | 02:108 |
| test_adamw_hparams | betas (0.9,0.999), eps 1e-8, wd 0.05/0.0 | 02:107-108 |
| test_patience_for | 300→30, 100→10, 80→8, 200→20, 50→8, 81→9 | 02:193 |
| test_plateau_strict | v = best·(1−1e-3) exactly is NOT an improvement; slightly below is | 02:195 |
| test_plateau_subthreshold_no_reset | sub-threshold gains leave e* unchanged; stop at e*+patience | 02:196-197 |
| test_plateau_warmup_floor | TS (W_ep 15, pat 30), best at e=1, flat → stops at e=45 (not 31) | 02:198-199 |
| test_plateau_mirror_S | max-mode improvement iff a > best·(1+1e-3) | 02:200-201 |
| test_cap_reached | cap hit before stop → epoch_cap, primary = e* | AU item 3 |
| test_compute_cap_stop | synthetic per-epoch GPU-s: stops at boundary nearest cap_S via running mean; hard ceiling at 3×cap; S-sweep truncation = first boundary ≥ 0.25·cap_S | 02:347-350, 02:396 |
| test_cap_s_mean | mean over 3 seeds of (gpu_s_at_plateau + 0) | 02:340-342 |
| test_seed_streams | distinct (cell,arm,seed,stream) → distinct states; sweep point streams == seed-0 final's; Arm R encoder state_dict == Arm P seed-k encoder at step 0 (bitwise, CPU build); S init ≠ P init | 02:554-566 |
| test_mask_one_call_per_step | per-step masks == `sample(spec, Generator(copy), 256)` sequence; micro-batch split does not consume rng; multiblock uses simulate_multiblock_batch blocks in sampling order | 02:123-129 |
| test_mask_indices_rectangular | every MASK_SPECS kind gives constant per-row ctx/tgt counts at n=256; multiblock tgt blocks each h·w | masks.py:180-205 |
| test_jepa_loss_reduction | equals hand loop of (1/B)Σ(1/|M|)Σ(1/d)‖·‖²; summing over d would differ by d_fam; LN no affine eps 1e-5; no grad reaches teacher | 02:80-89 |
| test_b2b3_ctx_discards_fill | predictor input built from encoder outputs at visible positions only | 01:424-430 |
| test_anchor_four_passes | loss = mean over 4 per-block losses; union never formed | 02:91-95 |
| test_microbatch_exact | CPU fp32: grads with micro 128 and 64 == full-batch grads (tolerance) for B1/B2/B3 | 02:111 |
| test_val_masks_per_dataset | draws d=0..7 from rng(2000+d), index order, 256-batches, multiblock first-n of 256; regenerated file sha256 identical; same file for every family/seed | 02:173-186 |
| test_val_teacher_once | teacher forward called once per val batch for 8 draws | 02:183-185 |
| test_snapshot_steps | spe 12, 31, 3 lists of §1.9; 5j·spe for j≥2; spe 3 collapses duplicates | 02:496-499 |
| test_rankme | s=[1,1,1,1]→4; s=[1,0,0]→1 (0·log0); centred ≠ uncentred on an offset matrix | 04:309 |
| test_realized_count | s0=[3,2,1], st=[3.1,2,0.5] → κ1: 1 (strict), κ2: 0 | 04:312 |
| test_ols_slopes | known lines; 21/5 point windows; distinct-point counts | 02:512-513 |
| test_snapshot_fp32 | embed under autocast-disabled, output fp32, TF32 flags False | 02:524-526 |
| test_checkpoint_atomic | crash leaves .tmp + intact last → last loads; corrupt last → prev; both corrupt → CheckpointCorrupt; dir fsync called; rotation last→prev | 02:612-620 |
| test_resume_refuses | changed config hash or manifest hash → refuse | 02:640-641 |
| test_resume_equivalence_cpu | tiny model 4 epochs; kill at 2 + resume → bitwise weights and train_log.csv minus timing columns | 06:528; D13 |
| test_resume_no_regain | gain not re-applied; `pred_init_gain_applied` asserted; step0_mu.json not rewritten | 02:261-263, 02:283-285 |
| test_log_truncate_on_resume | rows with step > ckpt step removed, then appended once (no duplicates) | D21 |
| test_gpu_seconds_persisted | counter monotone across resume; equals ckpt value at resume | 02:650-653 |
| test_divergence | injected NaN → stopped_by=diverged; primary = best finite-val or step-0 init | 02:572-576 |
| test_seed0_continuation | plateau fires → primary frozen; continues to cap; gpu_s_at_plateau_stop recorded; crash in continuation does not re-arm plateau | 02:213-225; K6 |
| test_step0_mu_fields | with gain 10 / 5 on CPU build: all 02:292-296 fields present; class_agrees logic | 02:276-302 |
| test_no_mu_predict_import | training/runner import graph excludes jepa_mu.mu.predict | 06:216-218 |
| test_process_flags | after apply_process_flags: benchmark False, deterministic on (warn_only), both allow_tf32 False | 02:526, 02:537-538 |
| test_pred_init_gain_default | non-smoke config omits field; runner asserts 1.0 | 02:247-248 |
| smoke (GPU, 06 §7.2) | ~50 steps + 1 snapshot + feature cache + 1 probe fit + kill/resume; no NaN; peak VRAM within 10% of plan | 06:535-540 |

---------------------------------------------------------------------------------------------------
## 5. Class-D items in this area (CR §5, CR:1473-1505)

**D01 — Dataloader workers, persistent_workers** (needed before P1). Audit (AU:683-688, item 27): "All datasets are held
as in-RAM tensors … Batches are gathered by index in the main process (`num_workers = 0`; pinned host buffer;
`non_blocking` copy). If the pilot shows the GPU starving, use `persistent_workers=True` workers that return data only."
AU56: covered by item 30 area. **But 02:122 and the frozen PR:1971 both say "4 workers".**
RECOMMENDED: keep 4 workers literally — `DataLoader(TensorIndexDataset, batch_sampler=EpochBatchSampler(perm from
stream 1), num_workers=4, persistent_workers=True, pin_memory=True, worker_init_fn=stream-4 seeds)`; workers only
gather pre-tokenized fp32 rows by index; masks and permutation in main process. Why: honors the frozen text; values are
worker-count-invariant (masks/perm in main). Switching to 0 workers would be a PR deviation → **user/amendment** only if
P1 shows 4 workers hurt.

**D02 — SDPA backend, torch.compile, determinism wording** (P1). Audit (AU:698-700, item 29): "No `torch.compile`. SDPA
uses the default backend, and the selected backend is logged. The bitwise claim follows the outcome of K16." Risk source
(AU:133): "B1's `gather` backward is a scatter-add, and fused SDPA backward kernels are involved."
RECOMMENDED: exactly that; record `warn_only` warnings once each in events.jsonl (06:482-486). Why: 06 promises only
"same-machine reproducible training within torch's deterministic-algorithms coverage" (06:448-449). No user.

**D03 — Export fields (epoch_frac, continuation fields)** (P1). Audit (AU:708-713, item 31): "Add `hard_ceiling` and
`diverged` to 05:779's `stopped_by`. Add `best_epoch`, `plateau_stop_epoch`, `gpu_s_at_plateau_stop`, `hfix_epoch`,
`micro_batch` and `cap_residual_s`. Define `epoch_frac = step/spe`." `diverged` is now in 05:996; `hard_ceiling` is not.
RECOMMENDED: adopt all; add `hard_ceiling` to the stopped_by enum. Why: 02:349 defines a stop the enum cannot express.
Schema-only (CR:1483) — controller, not user.

**D07 — Resume after sleep** (P1). AU56:504-508 (item 25): "The heartbeat is stale after any suspend longer than 5 min
(06:569–571). Three suspends in one night would mark a healthy run `failed`. Pin: detect a suspend by comparing the
drift between `CLOCK_BOOTTIME` and `CLOCK_MONOTONIC`; a suspend-caused interruption is not an attempt; the attempt counter
resets whenever a new checkpoint is written." RECOMMENDED: adopt; trainer-side duties: write `last_beat` with both
clocks in status.json every 60 s; on a CUDA error exit nonzero immediately (06:617-619); never catch-and-continue. Why:
02:661-667 makes the trainer kill-safe; only the runner needs the sleep logic. No user (D08 lid policy is the user's).

**D09 — best.pt rotation, directory fsync** (P1). Audit K1 (AU:315): "Keep the best weights as a CPU copy in RAM. At
checkpoint time and at stop, write `best-e{epoch}.pt` atomically … **before** `last.pt`, and let `last.pt` name that
file. On resume, load the file `last.pt` names and delete any unreferenced `best-*.pt`. After stop, rename it to
`primary.pt` (weights only)". AU56:517-523 (item 27): "`best.pt` is written on every improvement, weights only; resume
falls back `last` → `.tmp` → `prev`; the directory is fsynced after rename."
RECOMMENDED: keep the best-weights CPU copy **inside last.pt** (online encoder + EMA teacher + predictor/head, ~46 MB B1)
so best and pointer are one atomic file; at every checkpoint and at stop also materialize `ckpt/best.pt` (weights only)
via tmp→fsync→rename→fsync-dir; on resume restore best from last.pt and rewrite best.pt; at completion write
`primary.pt` (+ seed-0 `hfix.pt`). Never fall back to `.tmp` (a tmp is by definition possibly incomplete). Why: writing
best.pt on every improvement costs 5–25% of a 4 s TS epoch (AU:281) and two files can disagree after a crash; one file
cannot. Keeps 06 §4's `best.pt` name. No user.

**D13 — Determinism test that can pass** (P1). AU56:546-548 (item 31): "Not stated: which device it runs on; that
`train_log.csv` contains wall-clock and img/s columns (C9); that `warn_only=True` … permits a nondeterministic residue.
Pin: compare the weights plus the train_log columns other than timing; the test runs on GPU at P1." AU K16: "If it is not
bitwise, reword the claim to 'statistically equivalent' and keep the CPU test bitwise."
RECOMMENDED: CPU unit test bitwise (weights + non-timing train_log columns + mediators.jsonl numeric fields); GPU version
at P1 reports max |Δw|; claim follows the result. Timing columns: img/s, epoch_wall_s, gpu_s. No user.

**D20 — Supervisor give-up policy** (P1). AU item 32 (AU:715-717): "After 5 consecutive restarts with no new checkpoint,
mark the run `stuck`, raise an alert, and continue the queue. Never restart from scratch." AU56 C8: 02:564-566 unbounded
backoff vs 06:555/570-573 "≤ 3 attempts, then `failed`". CR: "06's ≤ 3 attempts stands; A09 says what follows."
RECOMMENDED: 06 (lifecycle wins): ≤ 3 automatic resume attempts with 02's backoff 30 s → 10 min between them, attempts
counted only for non-suspend failures and reset on each new checkpoint (D07); 4th → `failed`, A09 handles it. Trainer
exit codes (PROPOSED): 0 done/stopped (incl. diverged — a valid outcome), 2 config/manifest refusal, 3 CheckpointCorrupt
(K15: "Mark the run `ckpt_corrupt` and stop it; the user decides. Never restart from step 0 under the same `run_id`"),
1 other. No user.

**D21 — Snapshot replay (truncate, then append)** (P1). Audit C8 (AU:166): 02:557–558 "overwrites its own key" vs
04:248–249 "appended … never recomputed" and 06's append-only JSONL; fix "K2: truncate on resume, then append". K2
(AU:316): "On resume, rewrite each analysis log atomically to the rows with step ≤ the checkpoint step, then append.
`events.jsonl` keeps everything, including a `resume` event." RECOMMENDED: adopt K2 for train_log.csv, mediators.jsonl
and any GPU-s ledger; log the dropped rows' steps in the resume event. Why: the log must describe the surviving
trajectory; PR:1829 "never recomputed" is read as "never recomputed post hoc" — **controller reading to record** (frozen
sentence; not a user item unless the controller prefers).

**D25 — 02 audit §4 checkpoint/resume gaps K1–K16** (P1). Recommendations (AU:313-330 source text, condensed):
K1 → D09 above. K2 → D21. K3 data order: AU wanted stateless permutation, but A35 (02:557-558, PR:2066) pinned "one
generator per run, checkpointed" → **save the stream-1 Generator state** (gap G1). K4 mask stream: save
`bit_generator.state` (PCG64 dict), main process only — adopt. K5 val masks: store `val_masks/{dataset}.npz` once, sha256
in Identity, refuse on mismatch — adopt (format gap G16). K6 continuation fields — adopt. K7 per-cell derived values →
05's `configs/derived/{run_id}.json` (05:186-200) supersedes "write into the run config"; checkpoint stores the derived
file's sha256 and refuses on change. K8 idempotent by run_id status — runner's. K9 init.pt every P run (and every S run,
for A32's step-0 primary) — adopt. K10 join SVD worker before every checkpoint; cursor = last durably appended row —
adopt. K11 sync last event, add epoch sum, then checkpoint — adopt. K12 gain flag + step0_mu hash — adopt. K13 eval
caches atomic — eval digest. K14 no scaler field — adopt. K15 both corrupt → `ckpt_corrupt`, stop — adopt. K16 GPU
resume test at P1 — adopt (D13). No user.

---------------------------------------------------------------------------------------------------
## 6. Closure-register §3.2 A-items vs 02 at HEAD

A15 ✓ 02:195-201 · A16 ✓ 02:394-401 (Q4 selection; "ties go to the lower LR"; all-diverge → lowest LR) · A17 ✓ 02:80-82 ·
A18 ✓ 02:87-89 · A19 ✓ 02:91-95 · A20 ✓ 02:123-129 · A21 ✓ 02:111 (drift: "exact for every family" since B2 is GroupNorm,
noted 02:834-836) · A22 ✓ 02:173-186 (with R-d: d = draw index, not registry index — CR:899 text superseded) ·
A23 ✓ 02:110 · A24 ✓ 02:108 · A25 ✓ 02:682-685 · A26 ✓ 02:340-348 · A27 ✓ 02:213-225 · A28 ✓ 02:496-499 · A29 ✓ 02:492-494 ·
A30 ✓ 02:489-491 · A31 ✓ 02:522-527 · A32 ✓ 02:572-576 · A33 n/a to 02 (prereg/05; 02:319 already "none") · A34 ✓ 02:136-140 ·
A35 ✓ 02:554-566 (stream 4 = "library globals", not CR's "4 sweep" — review r1 hygiene, 02:871-872) ·
A36 ✓ all seven: 02:189-191, 02:625, 02:548-550, 02:731, 02:679, 02:722, 02:120-122 · A13 ✓ 02:588-591.
All applied. Residual inconsistencies left by them: G1, G2, G3 below.

---------------------------------------------------------------------------------------------------
## 7. Conflicts / gaps still open

| # | Item | Refs | Resolution / recommendation | Who |
|---|---|---|---|---|
| G1 | Data-order RNG: §8.4 inv. 2 "regenerated from f(run_seed, epoch)" vs §1.3/§7.3 "one data-order generator per run, advanced once per epoch and checkpointed at epoch boundaries"; §8.2 RNG row omits it | 02:643 vs 02:120-121, 02:557-558; PR:2066 | §7.3 is the A35 pin and is in PR; implement the stateful generator + checkpoint its state; treat inv. 2's phrase as stale wording | controller (text fix) |
| G2 | "4 workers" in 02 and frozen PR vs audit's num_workers=0 | 02:122; PR:1971; AU:683-688 | Honor 4 persistent workers (D01) | user only if deviating |
| G3 | **W_ep undefined when W is not a whole number of epochs** (W = max(3·spe, rhu(0.05·S)) in steps; plateau floor uses "W_ep = warmup epochs"). Hits tabular caps with 0.05·cap ∉ ℤ and > 3 (e.g. cap 70, spe 137: W=480 = 3.50 epochs) | 02:110, 02:198-199; PR:1998; PR §16.4 item 13 flags A15's warmup clause for the user | Recommend W_ep = ceil(W/spe) (first boundary at/after warmup end; never fires inside warmup). Frozen-rule semantics | **user** (A15 already flagged for user attention) |
| G4 | **TensorBoard required** ("All local CSV/JSON + TensorBoard"; `tb/`) but `tensorboard` is not installed and `uv.lock` is in prereg/MANIFEST-v1.sha256 (line 124) — adding it changes a manifest-listed file | 02:231-232; 06:360, 06:368-371; pyproject deps | Drop TB (06:368: "strictly a human monitor, never parsed"); CSV/JSONL are truth | **user** (dependency + manifest) |
| G5 | `stopped_by` enum lacks `hard_ceiling` | 05:996 vs 02:349-350 | add `hard_ceiling` (D03) | controller |
| G6 | Snapshot end points: 04:302 lists plateau ckpt but not final; 02/PR list both | 04:300-302; 02:492-494; PR:1823 | A29: both; PR is the superset | none (04 text lag) |
| G7 | Checkpoint Identity "seed-table row" — no table exists pre-G3 (A35) | 02:601; 02:564-566 | store `[20261118, cell, arm, seed]` + `micro_batch` | controller |
| G8 | arm_id enum never listed ("fixed enums"); P1 "own cell ids" undefined while cells.csv exists only at G3; smoke cells `cifar100pis00NN__b1` not among the 26 rows | 02:555-563; 05:141-155 | PROPOSED Arm jepa=0, sup=1, rand=2; P1 cell id = 1000 + row index in frozen `prereg/predictions-v1.csv` (77 rows, byte-sorted, exists now) — disjoint from grid 0–25 | controller (must land before P1) |
| G9 | Schedule cap for P1 tabular timing / shape runs: their cap is computed FROM these timings | 02:682-685 ("schedule follows §1.2"); 05:422-433 | use a placeholder cap (PROPOSED 300) for the schedule of tabular timing runs; timing is LR-invariant; log it | controller |
| G10 | Arm S validation precision and its raw test-acc sanity pass precision unspecified | 02:58-66, 02:361-363 | val under the training bf16 autocast (mirror of P); raw test acc in fp32 no autocast (like extraction) | executor |
| G11 | Seed-0 continuation: validate after plateau? diverged continuation → no H_fix ckpt? | 02:213-225; AU §3.1 pin 3 | stop validating after the plateau fires (result unused; AU cheap pin); a non-finite train loss in continuation stops it, `hfix` row = last finite ckpt flagged diverged | controller |
| G12 | Do sweep runs log mediators? "every Arm P run" vs AU item 5 "Mediators are not logged" | 02:481-484; AU:427 | no mediators in sweep runs (nothing consumes them) | controller |
| G13 | Divergence rule names only non-finite *loss*; a non-finite grad norm with finite loss would corrupt weights | 02:572-573; AU item 22 includes grad norm | also stop (diverged) on non-finite `clip_grad_norm_` total, before `opt.step()` | controller |
| G14 | Arm S: plateau and compute cap fire at the same boundary — which `stopped_by`? | 02:349 | PROPOSED priority plateau > compute_cap > hard_ceiling | executor |
| G15 | 02 §7.2 hash scope (tokenizers.py, masks.py, μ-visible config) is narrower than the frozen closure | 02:548-550; 06:549, 06:560-564 | 06 (lifecycle) wins: run `jepa_mu.mu.verify --hash-only` + manifest-vs-tag check at every process start | none |
| G16 | `val_masks/{dataset}.npz` location and format unspecified; anchor needs per-block targets, not the union | 02:178-179 | PROPOSED `data/val_masks/{dataset}.npz` via `data.io.write_npz`: `context` (8, n_val, T) bool; per-sample kinds `target` (8, n_val, T); multiblock `target_blocks` (8, n_val, 4, T); smoke rows use dataset `cifar100` (same MaskSpec params) | controller |
| G17 | best.pt naming vs K1's best-e{epoch}.pt | 02:615; 06:361; AU K1 | D09 recommendation keeps `best.pt` | none |
| G18 | P1/smoke runs precede G3's micro-batch fix | 02:111 | P1 runs at full 256; shape pass on OOM retries 128 then 64 and records it (A12) | executor |
| G19 | AU K3 (stateless permutation) superseded by A35 — make sure nobody implements both | AU:317; 02:557 | stateful only (G1) | none |
| G20 | Tokenized `spec` values are float16 (tokenizers.py:24); Encoder expects (B, T, D_max) | tokenizers.py:273-294; encoders.py:291-297 | tokenize each split once to fp32 tensors in RAM (cast exact) | executor |
| G21 | step0_mu `frac_unstable`, `mu_max` for one draw not defined in 02 | 02:292-296 | use aggregate.cell_summary's per-draw formulas (aggregate.py:217-229) | executor |
| G22 | 02 §2.2 "nearest" (finals) vs §4.2 "first ≥" (S sweep) — two different cap rules, both pinned | 02:347-348, 02:396 | implement both; do not unify | none |
| G23 | Realized-count secondaries: combos are "κ = 2 and t = epoch 2" — whether (2,2) is also reported is open | 02:511; PR:1837-1838 | log all of (κ1,t5) primary, (κ2,t5), (κ1,t2), and (κ2,t2); promote none | executor |
| G24 | ED says "checkpoint/resume every 10 min"; 02/06 epoch-boundary rule | ED gloss (A60); 02:586-591 | resolved by gloss; nothing to code | none |

---------------------------------------------------------------------------------------------------
## 8. Existing code consumed (exact current signatures)

| Symbol | Signature / contract | file:line |
|---|---|---|
| `learned_table` | `(shape: tuple[int, ...], init: Mapping) -> nn.Parameter` trunc_normal_(std,a,b) | models/encoders.py:62 |
| `n_params` | `(module: nn.Module) -> int` (excludes TokenwiseLinear padding) | models/encoders.py:69 |
| `TokenwiseLinear` | `(width: Sequence[int], d: int)`; params `weight` (T, D_max, d), `bias` (T, d); buffer `weight_mask` non-persistent | models/encoders.py:78-99 |
| `InputStage` | `(spec, d, fill: bool, tables)`; attrs `proj`, `pos`, `channel`, `mask_vector`; `forward(values, visible_idx=None)` B1 gathers, B2/B3 fill | models/encoders.py:102-135 |
| `Encoder` / `build_encoder` | `build_encoder(recipe: Recipe, spec: TokenizerSpec) -> nn.Module`; `forward(values (B,T,D_max), visible_idx (B,T_vis) long \| None) -> (B,T_out,d_fam)`; raises on wrong shape; returns token latents (not pooled); CPU | models/encoders.py:275-306 |
| Trunks | `Transformer(d, depth, heads, mlp_ratio)` (final LN), `ConvTrunk(d, trunk, spec)` (no final norm), `MixerTrunk(d, trunk, n_tokens)` (final LN); `Attention` uses `F.scaled_dot_product_attention` | models/encoders.py:150-272 |
| `Predictor` / `build_predictor` | `build_predictor(recipe: Recipe, n_tokens: int) -> nn.Module`; `forward(ctx (B,T_ctx,d_fam), ctx_idx (B,T_ctx), tgt_idx (B,T_tgt)) -> (B,T_tgt,d_fam)`; attrs `in_proj`, `out_proj`, `pos`, `mask_query`, `transformer` | models/predictors.py:41-76 |
| `predictor_linear_path` | `(pred: nn.Module) -> np.ndarray` float64 (d_fam, d_fam) = out_proj.W @ in_proj.W | models/predictors.py:79-87 |
| `apply_pred_init_gain` | `(pred: nn.Module, gain: float) -> None`; raises unless finite real > 0; in-place on in_proj/out_proj weights | models/predictors.py:90-103 |
| `Recipe` | frozen dataclass: `name, d_fam, trunk, pred_dim, pred_depth, pred_heads, mlp_ratio, init, ema` (MappingProxyType) | models/recipes.py:72-84 |
| `load_recipe` | `(name: RecipeName, root: Path = Path("configs/backbones")) -> Recipe` (cwd-relative default) | models/recipes.py:181 |
| `strict_yaml_load` | `(path: Path) -> dict` (rejects duplicate keys) | models/recipes.py:105 |
| Recipe values | b1 d_fam 192, vit 12/3/4, pred 96/6/3; b2 d_fam 128, conv 4×3, GN 8, k2d 3, k1d 9, dil_ts [1,2,4,8], dil_tab [1,1,2,2], pred 128/3/4; b3 d_fam 256, mixer depth 8, token_hidden 128, channel_hidden 1024, pred 256/2/8; all `ema: {m0: 0.996, m_end: 1.0, schedule: linear, steps: epoch_cap}` | configs/backbones/b1.yaml:15-44, b2.yaml:9-42, b3.yaml:9-38 |
| `MaskSpec` | frozen `(name, kind ∈ {ts_span, spec_block, tab_subset, multiblock}, n_tokens, params tuple)` | data/masks.py:159-177 |
| `MaskDraw` | `(context (n,T) bool True=visible, target (n,T) bool True=predicted)` | data/masks.py:180-185 |
| `MultiblockBatch` | `target_hw, context_hw, target_blocks (B, n_pred, T) bool in sampling order, context_block, context_before_crop, context (B,T) after crop, n_relaxations`; `.target` = union | data/masks.py:188-205 |
| `simulate_multiblock_batch` | `(spec: MaskSpec, rng: Any, batch_size: int) -> MultiblockBatch` | data/masks.py:424 |
| `sample` | `(spec: MaskSpec, rng: np.random.Generator, n: int) -> MaskDraw`; multiblock = one collated batch of n | data/masks.py:453 |
| `MASK_SPECS` | `dict[str, MaskSpec]`, 37 rows; `cifar100`/`cifar100pis*` multiblock, n_pred 4, batch 256 | data/masks.py:585-611 |
| `__all__` | MASK_SPECS, RELAX_AFTER, MaskDraw, MaskSpec, MultiblockBatch, block_size, context_moments, keep_moments, mu_draws, round_half_up, sample, simulate_multiblock_batch | data/masks.py:139-152 |
| `TokenizerSpec` | frozen `(name, kind, n_tokens, width: tuple[int,...], params)` | data/tokenizers.py:89-111 |
| `Tokens` | `(values (n,T,D_max) input dtype, zero-padded; width (T,) int64)` | data/tokenizers.py:114-120 |
| `TOKENIZER_SPECS`, `TAB_SLUGS` | non-tab specs dict; tab slugs ("adult","helena","jannis","higgs","aloi") | data/tokenizers.py:167, 86 |
| `spec_for` | `(slug: str, manifest: Mapping[str, Any]) -> TokenizerSpec` (tab from `manifest["tabular"]`) | data/tokenizers.py:185 |
| `tokenize` | `(spec: TokenizerSpec, x: Any) -> Tokens`; tab takes `x = (num, cat)`; never aliases input | data/tokenizers.py:273 |
| `load_arrays` | `(slug, split: Literal["train","val","test"], data_root: Path) -> dict[str, np.ndarray]` (x, y, tab `cat`); re-hashes vs manifest | data/registry.py:800-820 |
| `load_split` | `(slug, split, data_root) -> tuple[np.ndarray, np.ndarray]` | data/registry.py:823-828 |
| `read_manifest`, `processed_dir` | `(slug, data_root) -> dict \| None`; `(slug, prep_ver, data_root) -> Path` (`medprobe.json` lives here) | data/registry.py:210, 206 |
| `DEFAULT_DATA_ROOT`, `MEDPROBE_K` | repo `data/`; 2048 | data/registry.py:82, 76 |
| `read_index_file` | `(path: Path) -> np.ndarray` int64 | data/splits.py:72 |
| `round_half_up` | `(x: float \| Fraction) -> int` (pass Fraction for exactness) | utils/numeric.py:6 |
| `sha256_file`, `canonical_json` | `(path) -> str`; `(obj) -> str` (%.12g floats, NaN raises) | utils/hashing.py:17, 53 |
| `pred_side_from_matrices` | `(w_p: np.ndarray (n_draws,d,d) float64, p_tgt: float) -> PredSide` (fields s, t [NaN=excluded], n_excluded, p_tgt, overlap, spectral_radius_over_smax) | mu/predictor_side.py:146, 85-93 |
| `unstable_count` | `(r: 1-D float64, t: 1-D float64 with NaN, thresh: float = 1.0) -> int` strict > | mu/aggregate.py:154 |
| Env | torch 2.15.0+cu132, numpy 2.3.5, scipy 1.17.1; tensorboard/pynvml/psutil NOT installed; uv.lock in MANIFEST-v1 (line 124) | pyproject.toml:10-21 |
