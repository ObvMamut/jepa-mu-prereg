# Digest 05 — Experiment operations (P1 / G2 focus)

HEAD `9d034d0`, read-only. Refs: `05:N` = docs/architecture/05-experiments.md line N; `06:N`, `02:N`,
`04:N` likewise; `pr:N` = prereg/preregistration.md; `led:N` = results/gate-ledger.md; `cr:N` =
docs/superpowers/phase2-prep/closure-register.md; `au:N` = audit-05-06-experiments-engineering.md;
`ED:N` = research/question/experiment-design.md. Hierarchy (00-PROJECT §6): research/* > docs;
prereg is frozen Stage-A text, so where 05 and prereg differ the **prereg pin is what code implements**
(05 only operationalizes). Closure Q1–Q8 were all answered **option 1** (led:523; 05:1293).

**Hard precondition for any P1 GPU run:** the user reviews prereg §16.4 items 1–18; a rejection is
filed as `prereg/amendment-0-g1-confirmations.md`, tag `prereg-v1.0.1`, before any GPU run (pr:2805–
2810; led:614–615). Items that bind P1 directly: 10 (R-c, R-f, R-g), 16 (cells.csv row order), 17
(shape pass + S pilots + A14 late-window clause) (pr:2850–2886). Also before P1: D08 lid-close policy
and D14 update-hold are **user** decisions (cr:1488, cr:1494).

---

## 1. Module-by-module requirements

### 1.1 Run identity and naming (05 §2.3) — needed for P1

- Grammar, verbatim (05:115): `run_id := {phase}-{dataset}-{backbone}-{arm}-s{seed}[-{suffix}]`.
- Slugs (05:104–110): domain `ts|audio|tab|anchor`; backbone `b1|b2|b3`; arm `jepa|sup|rand`; phase
  `p0…p7`; dataset slugs `[a-z0-9]+` (registry `_SLUG_RE`, registry.py:102); cell `{dataset}__{backbone}`.
- Controlled suffixes only (05:131–132): `-lrA/-lrB/-lrC` (tuning; "never produce results.csv endpoint
  rows", 05:126) and `-mulo/-muhi` (smoke). Examples 05:122–127: `p1-forda-b1-jepa-s0`,
  `p1-cifar100-b1-jepa-s0-mulo`, `p2-elecdev-b3-sup-s4`, `p2-elecdev-b3-jepa-s0-lrA`.
- Immutable id; re-execution keeps the id and seed; old attempt dir renamed `runs/{run_id}.failed.{n}`,
  kept, and "its GPU-hours still count against the budget ledger" (05:133–136).
- Probe fits are not runs: identified by `(run_id, endpoint, probe_seed, layer, checkpoint)` (05:137–139).
- Rand floors: synthetic `p7-{ds}-{bb}-rand-s{k}` (05:981), k ∈ {0,1,2} (pr:2076 "R reuses P's inits").
- PROPOSED `RUN_ID_RE = r"^p[0-7]-[a-z0-9]+-b[123]-(jepa|sup|rand)-s[0-4](-(lrA|lrB|lrC|mulo|muhi|shape))?$"`
  — `-shape` is a **new suffix needed by P1** (gap G-1, §4): without it the 40-run shape pass's
  (b1, sup) runs and the 8 Arm S plateau pilots both resolve to `p1-{slot}-b1-sup-s0`.
- PROPOSED sweep-point mapping: `lrA=3e-4, lrB=1e-3, lrC=3e-3` (ascending; unpinned, 05:126 only says
  "point A of 3"); 2-point grid uses A, B.
- Signatures (PROPOSED, `src/jepa_mu/runner/plan.py`):
  `@dataclass(frozen=True) class RunId: phase:str; dataset:str; backbone:str; arm:str; seed:int; suffix:str|None`;
  `def make_run_id(phase, dataset, backbone, arm, seed, suffix=None) -> str`;
  `def parse_run_id(run_id: str) -> RunId` (raises on grammar mismatch); `RunId.cell_id -> f"{dataset}__{backbone}"`.

### 1.2 Seed policy (05 §7; pr:2064–2079; 02:554–566) — needed for P1

- Literal sets (05:1019–1021): `jepa` {0,1,2}; `sup` {0,1,2,3,4}; probe {0,1,2}; **pilot and tuning:
  seed 0 only**; kNN and retrieval deterministic, no seed. Nothing reported below 3 seeds (05:1024).
- "One seed, one run, forever": crash → same seed; no seed added/dropped/swapped (05:1022–1026);
  "No seed is ever re-rolled: a crashed run resumes and is never restarted under a new seed" (pr:2077).
- Key, verbatim (pr:2064–2065): `np.random.SeedSequence([20261118, cell_id, arm_id, seed_index, stream_id])`;
  streams **0 init, 1 data order** (one generator per run, checkpointed at epoch boundaries), **2 masks,
  3 probe (probe-seed index appended), 4 library globals** (python/numpy/torch + each worker seed from a
  spawned child, never from stream 1) (pr:2066–2070). Sweep runs use seed 0's streams 0–2 (pr:2070).
  Validation draws are their own stream: `np.random.default_rng(2000 + d)`, d ∈ 0..7 (pr:1984–1985).
  "Arm R reuses Arm P's init stream, Arm S inits are independent" (pr:2075).
- cell_id integer = 0-based row of `results/cells.csv` sorted by `cell_id` in byte order, **assigned over
  the full 26-row list before any gate-3 drop** (pr:2071–2074; 05:149–154).
- **P1:** "P1 runs use the same scheme with their own cell ids" (pr:2076; 02:563) — the integer is
  unpinned (gap G-2). `arm_id` "fixed enums" values unpinned (02:555; 06:468).
- PROPOSED: `ARM_ID = {"jepa": 0, "sup": 1, "rand": 2}` (05 §2.2 order). P1 cell integer =
  `100 + (0-based row of prereg/predictions-v1.csv)` (77 rows, byte-sorted, frozen at G1; covers every
  P1 dataset incl. `cifar100pis*` and the tabular alternates; the +100 keeps P1 keys disjoint from grid
  positions 0–25, so a P1 timing run never replays grid seed-0 streams). Smoke runs key on
  `cifar100__b1` row (not the pis row) since they train on the anchor's data. Needs controller pin.
- Signatures (PROPOSED, `utils/seeding.py` is a new file — allowed, utils/ is not a FROZEN_DIR, verify.py:99–101):
  `def seed_sequence(cell_int:int, arm:str, seed:int, stream:int, *extra:int) -> np.random.SeedSequence`;
  `def grid_cell_positions(cell_ids: Iterable[str]) -> dict[str,int]` (sorted(...) on str = byte order for ASCII).
- Computed 26-row positions (pre-G3 list, primaries + `cifar100__b1/b3`): adult 0–2, audiomnist 3–5,
  cifar100__b1 6, cifar100__b3 7, elecdev 8–10, forda 11–13, helena 14–16, jannis 17–19,
  pendigits 20–22, sc35 23–25 (b1,b2,b3 within each).

### 1.3 Cell ledger `results/cells.csv` (05 §2.4) — file at G3; positions function at P1

- Generated **at gate 3**; 24 grid + 2 anchor cells; columns (05:144–146): `cell_id, domain, dataset,
  backbone, in_grid (bool), n_test, epoch_cap, planned_gpu_h_P, planned_gpu_h_S, mu_unstable_count,
  mu_secondaries..., controls...`; μ columns "copied verbatim from the frozen P0 predictions"; joins in
  analysis code only (05:146–147). Byte-order rows, positions fixed at G3, drops do not renumber (05:149–154).
- Source columns available (predictions-v1.csv header, 31 cols): `cell_id, dataset, backbone, domain, role,
  unstable_count, unstable_count_sd, unstable_count_min, unstable_count_max, unstable_count_eps_lo,
  unstable_count_eps_hi, mu_max, frac_unstable, data_side_only, pred_side_only, pred_factor_scalar,
  c1_log_size, c2_spectral_slope, c3_mst_id, n_modes, n_excluded, decoupling_residual,
  mu_subsample_sha256, mask_moments_sha256, frac_unstable_eq, unstable_count_eq, mu_max_eq,
  pred_init_gain, theta_star_domain, h2_predicted_positive, c3_mst_slope`. PROPOSED: copy cell strings
  byte-for-byte (no float re-formatting).

### 1.4 Config convention + `runner/resolve.py` (05 §3; 06 §3) — needed for P1

Layers (05:163–170): `configs/base.yaml` (optimizer, AMP, checkpoint cadence, logging);
`datasets/{slug}.yaml` (manifest ref, tokenizer, mask spec, classes, epoch cap, n_test);
`backbones/{b1,b2,b3}.yaml` (**exist, FROZEN**, top key `backbone:`, verify.py:101 FROZEN_DIRS — any new
file there → `UNLISTED`); `arms/{jepa,sup,rand}.yaml`; `runs/` GENERATED, one flat YAML per run_id.

- Merge, verbatim (05:173): `deep-merge(base ← datasets/X ← backbones/Y ← arms/Z ← per-run fields)` →
  `configs/runs/{run_id}.yaml`; "flat and self-contained" (05:174–175).
- Per-run fields "exactly" (05:176–178): `run_id, seed, lr, phase, compute_cap_gpu_s` (sup only),
  `pred_init_gain` (two smoke runs only). `lr` and `compute_cap_gpu_s` live in
  `configs/derived/{run_id}.json`, not `configs/runs/` (05:178–180, 191–197; pr:2083–2089).
- `pred_init_gain` = `mulo_gain` / `muhi_gain` from `prereg/mu-v1/smoke_pair.json` (05:181–182):
  **filed values `mulo=cifar100pis0020, mulo_gain=10`; `muhi=cifar100pis0010, muhi_gain=5`**.
  mulo's gain > muhi's is not a typo: `-mulo` = "smallest-gain |U| = 0 setting", `-muhi` = "largest-gain
  |U| > 0 setting" (05:123); code must never sort or swap them by gain.
  Runner multiplies `in_proj.weight`, `out_proj.weight` by g once after init, before optimizer, fresh
  start only (05:183–184; pr:1973). "Every other run omits the field, which means 1.0, and the runner
  asserts it" (05:185); P6 anchor uses D6 init std 0.02 (05:186).
- Grid set = G3 artifact, one commit, file-by-file SHA-256 in amendment 1; any later edit = new
  amendment (05:187–190). Derived files' sha256 "recorded in the ledger when written"; preflight checks
  frozen layer vs G3 manifest and each derived file vs its ledger record (05:191–197).
- Launch: copy resolved config to `runs/{run_id}/config.yaml`, record its hash in `meta.json`; "the copy
  is what the run actually reads" (05:198–201). `config_hash` = sha256-12 of that file (05:1005).
- **No CLI overrides anywhere** (05:203–205; 06:311).
- 06 §3 mechanics (06:336–340): `deep_merge(dicts) -> dict -> RunConfig`, last-wins, "explicit
  `None`-vs-absent handling", `--print` emits resolved YAML **byte-identical** to gen_configs output
  (round-trip unit test), dataclasses `frozen=True`; unknown key / missing key / type mismatch → error
  at resolve time (06:329–331); ~150 lines + tests + golden (06:327–334).
- PyYAML trap (au:478, re-verified this session): `yaml.safe_load('lr: 3e-4')` → `{'lr': '3e-4'}`
  (string); `safe_dump({'lr':3e-4})` → `'lr: 0.0003\n'`. Type check must reject str-for-float.
- Signatures (PROPOSED unless quoted):
  ```
  class ConfigError(ValueError)
  def deep_merge(*layers: Mapping[str, Any]) -> dict          # dict∘dict recurses; scalars/lists replace;
                                                              # explicit None overrides; absent keeps; dict<->scalar = ConfigError
  def load_layers(dataset, backbone, arm, root=Path("configs")) -> list[dict]   # strict_yaml_load each
  def resolve(run_fields: Mapping[str, Any], root=Path("configs")) -> RunConfig
  def from_dict(d: Mapping) -> RunConfig                       # unknown/missing/type errors
  def to_dict(cfg: RunConfig) -> dict
  def dump_yaml(d: Mapping) -> str                             # the ONE emitter: yaml.safe_dump(sort_keys=True,
                                                              # default_flow_style=False, allow_unicode=False)
  def read_run_config(path: Path) -> RunConfig
  def config_hash(path: Path) -> str                           # sha256_file(path)[:12]
  def read_derived(run_id, root=Path("configs/derived")) -> dict   # {"lr"?, "compute_cap_gpu_s"?}
  CLI: python -m jepa_mu.runner.resolve --print configs/runs/<id>.yaml
  ```
- PROPOSED `RunConfig` (frozen, nested frozen dataclasses): `run: RunMeta(run_id, phase, kind ∈
  {timing, smoke, shape, s_pilot, sweep, final, anchor}, dataset, backbone, arm, seed, suffix, cell_id,
  pred_init_gain=1.0)`, `trainer`, `dataset`, `backbone` (dict, must equal
  `strict_yaml_load(configs/backbones/bX.yaml)["backbone"]` exactly — no later layer may touch it;
  validate via `load_recipe`), `arm`, `horizon(epoch_cap, max_epochs|None, max_steps|None,
  plateau_stop: bool, hfix: bool)`, `lr: float|None`, `compute_cap_gpu_s: float|None`.
- PROPOSED: `datasets/{slug}.yaml` holds only non-μ fields (slug, epoch_cap|null for tabular, classes);
  tokenizer = `tokenizers.spec_for(slug, manifest)` (tokenizers.py:185), mask = `masks.MASK_SPECS[slug]`
  (masks.py:585), n_test = manifest `split_counts.test` — never restated, so a dataset YAML cannot
  drift from the frozen μ inputs (02:548–550 "μ-visible config block" re-hashed at process start).
- `base.yaml` values gen_configs must write (all [PIN:G1] in pr §10.7; owners 02/06):

| Key | Value | Ref |
|---|---|---|
| optimizer | AdamW β=(0.9,0.999) eps 1e-8; wd 0.05 on Linear/Conv weights, 0 elsewhere by module type | pr:1964–1965 |
| batch / micro_batch | 256 / per-(cell,arm) {256,128,64}, fixed at G3 from P1 | pr:1968 |
| schedule | W=max(3·spe, round_half_up(0.05·S)), cosine to η_min=base/100, S=spe×epoch cap | pr:1967 |
| grad clip | global norm 1.0 | pr:1969 |
| precision | bf16 autocast train; fp32 extraction/snapshots; tf32 off; no GradScaler | pr:2058–2063 |
| data | drop_last=True, 4 workers, masks drawn in main process, one `sample(spec,rng,256)`/step | pr:1971 |
| validation | every epoch, full val, 8 draws `default_rng(2000+d)`, `val_masks/{dataset}.npz` | pr:1982–1994 |
| plateau | rel 1e-3 strict; patience=max(8,ceil(0.1×cap)); stop iff e−e\*≥pat ∧ e≥W_ep+pat | pr:1995–2002 |
| checkpoint | epoch boundary ≥10 min after previous; no mid-epoch | pr:2103–2105 |
| determinism | cudnn.benchmark False; use_deterministic_algorithms(True, warn_only=True); CUBLAS_WORKSPACE_CONFIG=:4096:8 | 06:479–486 |
| EMA | m_k = m₀+(1−m₀)k/S, m₀=0.996 (already in frozen backbones yaml `ema:`) | pr:1972; b1.yaml:40–44 |

- Epoch caps (pr:1970): TS 300, AudioMNIST 100, SC 80, anchor 200; tabular = time-cap rule. Patience
  TS 30, AU 10, SC 8, anchor 20 (pr:1999). Base LR for non-swept runs (P1 timing, G2 smoke, P6 anchor)
  **1e-3** (pr:1966; 02:682–684).

### 1.5 `tools/gen_configs.py` and the complete P1 run list — needed for P1

Thin entrypoint; logic in `src/` (06:222–224). PROPOSED `tools/gen_configs.py --phase p1` (P1, now) and
`--phase grid` (G3, later); refuses to overwrite an existing `configs/runs/*.yaml`; writes
`configs/runs/MANIFEST-p1.sha256` via `write_sha256_manifest` (hashing.py:64) for the P1 preflight
baseline (D16; no G3 manifest exists yet, au:555–557). `def p1_runs(smoke_pair: Mapping) -> list[RunId]`.

Slot order = 03 §1b.2 pool order (configs/mu/pipeline.yaml pool): forda, elecdev, pendigits, sc35,
audiomnist, adult, helena, jannis. All P1: seed 0, LR 1e-3, batch 256 (micro 128/64 on OOM).

| Class (count) | run_ids | Horizon / stop | Ref | VRAM est. | GPU-h est. |
|---|---|---|---|---|---|
| (a) timing (8) | `p1-{slot}-b1-jepa-s0` | ≤ 30 epochs, full protocol (val every epoch, snapshots, ckpt writes timed), **never plateau-stop** | 05:409–411, 423–427; ED:320 | B1 P 1.12 GiB meas. (05:421–422); ≤1.33 proj. (01 §7) | 6.0 + 1.2 val |
| (b) smoke (2) | `p1-cifar100-b1-jepa-s0-mulo` (g=10), `-muhi` (g=5) | 75 epochs fixed horizon, no plateau; anchor data + mask (`MASK_SPECS["cifar100"]`); full mediator logging; `step0_mu.json` | 05:411–422, 483–487; 02:680 | 1.12 GiB (init-independent, 05:421) | 3.4 (≈1.7 each) |
| (c) thermal re-bench (1, not a run) | — | 1 h sustained `tools/bench_gpu.py` variant | 05:413–414; ED:322 | <1.2 GiB | 1.0 |
| (d) shape pass (40) | `p1-{slot}-{bb}-{arm}-s0-shape` for (bb,arm) ∈ {(b1,sup),(b2,jepa),(b2,sup),(b3,jepa),(b3,sup)} | min(200, spe) optimizer steps, then 1 validation + 1 snapshot + 1 ckpt write, ≈ 2 min | 05:428–436 | B2 P 0.69, B3 P 1.82, S ≤1.31 (01 §7, proj.) | 1.8 |
| (e) Arm S plateau pilots (8) | `p1-{slot}-b1-sup-s0` | Arm S plateau rule (val top-1, rel 1e-3, patience max(8,ceil(0.1×ceiling))), ceiling = planned cap (TS 300, AU 100, SC 80; tabular = time-cap "computed first"); cosine length = ceiling; **no compute cap** | 05:437–444; pr:2259–2260, 2268–2271 | ≤1.31 | 2.2 |
| contingent: G2 debug re-runs | same smoke ids, old dirs `.failed.{n}` | until fixed; user escalation at 10 GPU-h | 05:462, 468–471 | — | ≤ 10 |
| contingent: alternate timing | `p1-{alt}-b1-jepa-s0` (+ 5 `-shape` runs for a swapped-in tabular alt, R-g) | as (a) | 05:528–532; pr:2230–2234 | ALOI may exceed 3.3 GiB (05:536) | 0.75 each |

- steps/epoch (drop_last=True, train counts from data/manifests): forda 12, elecdev 31, pendigits 26,
  audiomnist 78, sc35 331, adult 137, helena 183, jannis 235, cifar100 175 → shape-pass length = one
  epoch for all but sc35 and jannis (200 steps).
- **Total P1 ≈ 10.4 + 5.2 = 15.6 GPU-h (estimate; 5.2% of 300)**, "+ ≈ 5.2 timing pass" (05:407, 63);
  split 1.2 + 1.8 + 2.2 (05:445–447). Wall-clock ≈ 16 h continuous. Peak VRAM ≤ 1.82 GiB projected
  everywhere vs 3.3 GiB usable (constraints.md:12). Plus the phase smoke test `tools/smoke.py --phase p1`
  (~15 min, 06:533–540), contingent ≤ 10 h G2 debug.
- Schedule horizon for (a) and (d) is unpinned (gap G-3). PROPOSED: S = spe × the run's own horizon
  (30 epochs / min(200,spe) steps) for both LR and EMA; it does not change per-step cost.
- Arm S runs take no mediator snapshots (results NaN for sup, 05:1001–1004), so the "one snapshot" of
  (d) applies to jepa shape runs only (PROPOSED; gap G-4).

### 1.6 P1 operational content: what each run measures — needed for P1

- (a) timing: "img/s, epoch wall-clock, peak VRAM, and dataloading overhead per slot on *this* GPU"
  (05:410–411); full protocol in the timed loop (05:424–427). SC-A timing run feeds §11: "steady-state
  seconds per epoch after warm-up, and peak VRAM … Projected full-run cost = the 80-epoch cap × the
  measured s/epoch ÷ the thermal discount D … plus probe overhead" (pr:2124–2132).
- (b) smoke: mediators.jsonl (snapshots at step 0, every ¼ epoch for epochs 1–5 at step
  `round_half_up(k·spe/4)`, k=1…20, every 5 epochs, final; 02:492–499), finite losses, `step0_mu.json`
  fields `run_id, cell_id, pred_init_gain, unstable_count, frac_unstable, mu_max, n_excluded_pred,
  filed_unstable_count_min, filed_unstable_count_max, setting_class, class_agrees` (02:292–296).
- (d) shape: per-step time, one validation, one snapshot, one checkpoint write, peak VRAM → per-(family ×
  arm × slot) full-protocol epoch time (05:432–436); needed for "per-epoch times, the tabular time-cap
  and the per-(cell, arm) micro-batch (02 §1.2)" (05:434–435).
- (e) S pilots: "plateau epoch and the share of that ceiling it used, which G3 uses to project Arm S"
  (05:440–441). Censored (no plateau stop by ceiling) → **projected at 100% of cap_S** (05:442–444; R-c).
- (c) re-bench: D = "(median throughput over minutes 40–60 of row 3's 1 h re-bench) ÷ (median over
  minutes 0–5), capped at 1. Projected time = measured per-epoch time ÷ D" (05:583–586; pr:2272–2273);
  cold-GPU SM-clock baseline → `results/thermal_baseline.json` (06:422–423).
- PROPOSED measurement definitions (unpinned, gap G-8): full-protocol epoch time = wall time from
  epoch start to the next epoch start incl. validation, snapshots, and checkpoint writes; per-run
  steady-state = median over epochs 6..N (epochs 1–5 carry 4 snapshots each); data-loading overhead =
  epoch wall − Σ CUDA-event step time − val − snapshot − ckpt; also log per-run checkpoint file sizes
  (au:247) and the longest epoch (05:497).
- PROPOSED P1 order (unpinned): thermal re-bench (cold GPU at minute 0; D needed before the tabular
  time-cap) → smoke pair (a G2 code fix would invalidate later timings) → 8 timing runs → 40 shape runs →
  compute tabular time-caps → 8 S pilots. Each P1 artifact is a per-shape rate in a machine file
  PROPOSED `results/p1_rates.csv` (the "pilot rate" read by 06:424–426's 60% alert and 05:913–917's 75%
  stop), keyed (dataset, backbone, arm, micro_batch).
- Thermal re-bench: `tools/bench_gpu.py` cannot be imported or edited — module-level
  `assert torch.cuda.is_available()` and benches run at import (bench_gpu.py:16, 84–97), and the file is
  "kept verbatim" (pyproject `[tool.ruff.lint.per-file-ignores]` comment). PROPOSED new
  `tools/thermal_rebench.py`: TinyViT (copy of bench_gpu.py:36–51) training step, batch 256, bf16
  autocast, AdamW lr 1e-3 (bench_gpu.py:57–69), looped 3600 s; img/s per 10 s window (= sidecar cadence
  `-l 10`, 06:406–410); writes `results/thermal_rebench.csv` (t_s, img_s, sm_clock, temp, sw/hw thermal
  flags) and `results/thermal_baseline.json` (median img/s and SM clock over 0–5 min and 40–60 min, D,
  GPU, driver, start/end UTC). Alternative reading: the real B1 JEPA step (au:450 asks "which bench
  variant uses the pinned B1") — controller pick.
- A14 clause: "A family whose full-protocol timing pass runs ≥ 40 min uses its own late-window
  throughput instead" (05:585–587; pr:2274–2275). PROPOSED reading: for any P1 run lasting ≥ 40 min,
  projected epoch time = median epoch time over epochs ending in minutes 40–60 of that run, without ÷D.

### 1.7 G2 gate checklist and pass/fail — needed for G2

Preconditions (ledger-recorded): §16.4 review done (above); 06 §7.2 smoke test passed "on the exact
commit that will run it — recorded in the gate ledger with the commit hash" (06:538–540); Phase-2
preflight items of led:616–621 (installed packages vs uv.lock; sha256(MANIFEST) vs `prereg-v1` tag
message; μ/verify via `uv run --frozen` + `env -i`; never import `jepa_mu.mu.predict`).

1. **Completeness:** "All 8 slots measured; any slot that fails to download/parse → pre-listed alternate
   substituted (logged; its prediction is already filed per §4.2)" (05:457–458). Order = next alternate of
   its domain in §1b row order (pr:2219–2221; TS: starlightcurves, wafer, twopatterns, crop,
   melbournepedestrian, spokenarabicdigits; tab: higgs, aloi — pipeline.yaml pool). Audio has no eligible
   replacement → one audio dataset → pilot-budget trigger (pr:2222–2226). Non-download failures by cause:
   OOM even at micro-batch 64 or a crash recurring on one re-run → slot infeasible; a non-finite loss is
   not (s/epoch stands) (05:537–541; pr:2241–2244).
2. **Smoke pass statistic (user, Q8)**, verbatim (05:464–467; pr:1356–1359): "G2 passes iff both smoke runs
   finish 75 epochs with finite losses, **and** `-muhi`'s early-rank slope (epochs 0–5) is greater than
   `-mulo`'s, **and** `-muhi`'s realized unstable count at epoch 5 is greater than `-mulo`'s."
   - early-rank slope = OLS slope of **centred** RankMe over all snapshots in epochs 0–5 (21 points: step
     0 + 20 quarter-epoch), x = step/spe (02:497–499, 02:512; 04:316).
   - realized count = #{i : s_i(t) > κ·s_i(0)} on the centred spectrum, κ = 1, t = end of epoch 5, strict,
     i over descending-sorted singular values at both times (04:315). For cifar100 spe = 175 → k=20 at
     step 875.
   - RankMe = exp(−Σ p_i log p_i), p_i = s_i/Σs_j, 0·log0 = 0, no ε, not normalized (04:312).
3. **Escalation (user, Q8)**: "After 10 GPU-h of reserve spent on the smoke test, the user chooses
   between {fallback, as the pipeline trigger; proceed, with G2 recorded as failed under the source
   paper's K.2 caveat}" (05:468–471). Before that: "debug and re-run from the reserve … the executor
   cannot waive this gate" (05:462–463).
4. **Record**: "The ledger record must say which reading the debugging supports" (05:478–479); caveats
   I.8 (collapse not guaranteed at |U|=0) and D6 (forward sees ≈g, μ sees g²) (05:474–477). G2 no longer
   sets θ\* (05:480–482).
5. **Step-0**: read `class_agrees`; a disagreement is recorded, "never a reason to re-seed" (05:483–487).

```
def g2_verdict(mulo: RunArtifacts, muhi: RunArtifacts) -> G2Verdict:      # PROPOSED, analysis/g2.py
    finished = all(r.epochs_trained == 75 and r.stopped_by != "diverged"
                   and all(isfinite(l) for l in r.train_losses + r.val_losses) for r in (mulo, muhi))
    slope_ok = early_rank_slope(muhi) > early_rank_slope(mulo)            # strict; tie = fail
    count_ok = realized_unstable_count(muhi, k=1, t_epoch=5) > realized_unstable_count(mulo, ...)
    return G2Verdict(pass_=finished and slope_ok and count_ok, slopes=..., counts=...,
                     class_agrees={id: step0["class_agrees"]})            # recorded, never gates
```
Ledger Entry 7 follows the format at led:33–44; G2 is the gate where 07 D9's scope risk "first meets
data" (led:622–624).

### 1.8 What P1 feeds G3 (G3 = later; inputs must be produced in P1)

- Per (family × arm × slot) full-protocol epoch time and peak VRAM; per-(cell, arm) micro-batch; D;
  S pilot plateau epochs/share; SC-A s/epoch; longest epoch; spent GPU-h of rows 1–3 (P1 additions, G2
  debug and alternate timing all "inside rows 1–3 at their spent values", counted once in test (i);
  R-f, 05:592–597; pr:2306–2310); anchor b1 s/epoch from the smoke runs.
- G3 formulas to implement later (`runner/budget.py`): Arm P projected at its epoch cap; projected time
  = measured ÷ D (05:561–564, 583–586). Tabular time-cap = floor(1.6 GPU-h ÷ mean over 3 families of
  projected full-protocol epoch time), same for all families, infeasible < 50 (05:565–572; pr:1970).
  Budget test: (i) matrix (ED rows 1–14) ≤ 180 h **and** (ii) matrix + sweeps + continuations ≤ 240 h
  (05:578–598). Sweep estimate = points × 0.25 × Σ_cells(one Arm-P run) × (1 + f) (05:839–840); 3-point
  for **L0-A computed once** > 25 h → 2-point at every level (05:635–639). Walk L0-A, L0-B, L0-C, L1-A …
  L2-C, first passing (05:608–645). L1 drops max slot cost, ties byte order (05:614–619). TAB ID rule
  (05:516–558). Refused amendment 1 → next combination (05:358–360; pr:2333–2335).
- Reference implementation of the walk (planning numbers only, **not repo code**, scratchpad
  `closure/budget.py`, `walk()`, `sweep_cost()`); its scenario H output re-run this session:
  `L0-B 175.1/201.8` choice; sweep (a) L0-A Σ=32.17 h → 3-pt 48.3 / 2-pt 32.2 (f=1), 43.4/29.0 (f=0.8).

### 1.9 `runner/budget.py` (06:200 "GPU-h ledger; projections for the §5.5 budget gate")

Needed for P1: ledger + spend queries + G2 escalation + D + time-cap + rates. Later: G3 walk (G3),
phase-gate projection + late trigger (P2+).
- PROPOSED ledger `results/budget_ledger.csv`, append-only, locked like results.csv; one row per attempt:
  `entry_id, run_id, attempt, phase, category, subcategory, start_utc, end_utc, wall_gpu_s,
  cuda_event_gpu_s, outcome(done|failed|interrupted|lost), code_commit, note`.
- Two clocks (D22): `wall_gpu_s` = budget clock (GPU-holding wall time incl. validation, snapshots, ckpt,
  GPU eval, lost work); `cuda_event_gpu_s` = cap_S clock: "accumulated CUDA-event GPU-seconds bracketing
  forward, backward, optimizer step and EMA update; validation, snapshots, extraction and checkpoint
  writes are outside the bracket" (pr:2026–2028).
- Signatures (PROPOSED):
  ```
  def record_attempt(e: LedgerEntry, path=Path("results/budget_ledger.csv")) -> None
  def spent_gpu_h(path, *, category=None, subcategory=None, phase=None) -> float
  G2_ESCALATION_GPU_H = 10.0           # 05:468–469
  def g2_debug_spent(path) -> float     # Σ subcategory == "g2-debug"; escalate iff >= 10.0
  def thermal_discount(t_s: Sequence[float], img_s: Sequence[float]) -> float
      # min(1, median(img_s where 2400 <= t < 3600) / median(img_s where 0 <= t < 300))
  def tabular_time_cap(epoch_s_by_family: Mapping[str, float], d: float) -> int | None
      # floor(1.6*3600 / mean(e / d)); None if < 50  (infeasible)
  def sweep_estimate_h(points: int, sum_one_p_run_h: float, f: float) -> float   # points*0.25*Σ*(1+f)
  def phase_gate_projection(spent_h, remaining: Iterable[(planned_h, measured_rate, planned_rate)]) -> float
      # spent + Σ planned × measured/planned (05:901–902); remaining incl. sweeps + continuations (05:909–911)
  def late_trigger(proj_after_ladder: float) -> Literal["ok", "finish_disclose", "stop_user"]
      # ≤240 ok; (240,300] finish + disclose; >300 stop, user rules (05:903–908; constraints.md:63–69)
  ```

### 1.10 `analysis/results_io.py` + schema (05 §6; 06:372–375) — needed before P2 (optional for G2)

P1 runs produce no endpoint rows (PROPOSED; G2 reads mediators only). Build in Phase 2 anyway if
`tools/smoke.py` validates "all expected artifacts … against schemas" (06:537–538).
- One append-only long file, one row per evaluation measurement; run facts denormalized; **derived
  quantities never stored** (05:959–967). Write path: "schema-validate row → acquire `results/.lock`
  (`fcntl.flock`) → re-check dedupe key → append → fsync → release" (06:372–375); "humans never edit";
  "a second write of an existing key is an error, not an overwrite" (05:969–972).
- Columns **in order** (05:976–1009; 32 columns, 13b included):
  `row_id, timestamp_utc, phase, run_id, cell_id, domain, dataset, backbone, arm, train_seed, endpoint,
  probe_seed, layer, checkpoint, metric, value, n_test, epochs_trained, stopped_by, train_gpu_h,
  peak_vram_gib, throttle_pct, median_sm_clock_mhz, rank_slope_e1, rankme_final, rankme_c_final,
  realized_unstable_count, config_hash, code_commit, env_fingerprint, status, note`.
- Enums/formats: row_id sha1-12 of dedupe key; timestamp ISO-8601 Z; phase `p1…p7`; domain
  `ts|audio|tab|anchor`; backbone `b1|b2|b3`; arm `jepa|sup|rand`; train_seed 0–4; endpoint
  `linear|knn10|knn20|knn200|attentive|retrieval`; probe_seed 0–2 or −1 (kNN, retrieval); layer
  `enc_final_meanpool`; checkpoint `primary|hfix`; metric `top1_acc|balanced_acc|mrr` (retrieval carries
  `mrr` and `top1_acc`); stopped_by `plateau|epoch_cap|compute_cap|diverged|manual`; throttle_pct 0–100;
  rank_slope_e1/rankme_final/rankme_c_final/realized_unstable_count NaN for sup/rand; config_hash
  sha256-12; code_commit short hash; env_fingerprint sha256-12 (06:140–146); status
  `ok|flagged_degenerate|excluded_prereg`.
- Signatures (PROPOSED): `COLUMNS: tuple[str, ...]`; `ENUMS: Mapping[str, frozenset]`;
  `DEDUPE_KEY = ("run_id","endpoint","probe_seed","layer","checkpoint","metric")` (D04);
  `def row_id(row) -> str` (sha1 of `"\x1f".join(str(row[k]) for k in DEDUPE_KEY)`, first 12 hex);
  `def validate_row(row: Mapping) -> dict[str, str]`; `def append_rows(rows, path=Path("results/results.csv"),
  lock=Path("results/.lock")) -> int`; `def read_results(path) -> pd.DataFrame` (nullable `Int64`);
  `def stage_rows(run_dir, rows)` / `def commit_staged(run_dir) -> int` (D06);
  `def expected_rows(run: RunId, *, in_grid: bool) -> set[tuple]` (D24, below).

### 1.11 §5.3 tuning and §5.4 caps, as code must implement them — later (P2+; configs at G3)

- Sweep (pr:2036–2043, binding over 05:821–853): grid {3e-4, 1e-3, 3e-3} at batch 256; 2-point
  {3e-4, 1e-3} only if G3 selects it, then every cell and both arms. Seed 0 only; seed 0's streams 0–2.
  Arm P truncated at **ceil(cap/4) epochs of the full-cap schedule**; Arm S at **first epoch boundary
  ≥ 25% of cap_S GPU-s**. No plateau stop inside a sweep run; value at truncation counts; non-finite →
  ineligible; all diverge → lowest LR, logged; **a sweep run is never reused as a final run's prefix**.
  Selection (Q4): Arm P by val linear-probe top-1 at truncation (online encoder, endpoint probe with its
  own 3-LR grid, probe seed 0 only), ties → lower LR; Arm S by val top-1 of its own head. Order: P sweep →
  P finals → cap_S → S sweep → S finals (05:758–769). Winner → `configs/derived/{run_id}.json` for the 3 (5)
  real runs (05:834–836). Tuning GPU-h → ledger `tuning`; no endpoint rows (05:852–854).
- cap_S (pr:2024–2032, binding over 05:858–867): mean over Arm P's 3 seeds of (pretrain GPU-s **at the
  plateau stop** + GPU-s of the 9 probe fits only when on GPU, **0 on CPU, as linear probes are**);
  checked at **epoch boundaries**; S stops at the boundary whose cumulative GPU-s is **nearest** cap_S,
  at min(plateau stop, cap, **3 × the Arm-P epoch cap**); stop reason logged; a cell where every S seed
  hits the cap is flagged budget-censored. Caps → `results/cell_budgets.csv` (05:868). Seed-0
  continuation to H_fix = cap is excluded from cap_S (pr:2003–2006).

---

## 2. Tests the spec implies

Config / naming / seeds (P1):
- `test_deep_merge_last_wins_nested` — `deep_merge({"a":{"x":1,"y":2}},{"a":{"y":3}}) == {"a":{"x":1,"y":3}}`;
  list replaced not merged; explicit `None` overrides, absent keeps; dict→scalar raises `ConfigError`.
- `test_resolve_rejects_unknown_missing_and_type` — unknown key, missing key, `lr: '3e-4'` (str) all
  raise (06:529; au:478).
- `test_print_roundtrip_byte_identical` — for every generated P1 config, `resolve --print` stdout ==
  file bytes (06:338–339, 06:529).
- `test_runconfig_is_frozen` — attribute assignment raises `FrozenInstanceError` (06:339–340).
- `test_backbone_layer_is_frozen_yaml` — resolved `backbone` == `strict_yaml_load(bX.yaml)["backbone"]`;
  an arm/dataset layer touching `backbone` raises.
- `test_pred_init_gain_only_on_smoke` — `-mulo` → 10, `-muhi` → 5 (from smoke_pair.json); every other
  config omits it and resolves 1.0 (05:181–186).
- `test_nonswept_lr_is_1e-3` — all P1 configs lr == 1e-3 (pr:1966).
- `test_p1_run_list` — exactly 58 unique ids: 8 timing, 2 smoke, 40 `-shape`, 8 S pilots; every id
  matches `RUN_ID_RE`; no `-shape` id for (b1, jepa).
- `test_run_id_grammar` — accepts the 05:122–127 examples; rejects `p1-ForDA-…`, `-lrD`, free suffix,
  `s5`, `b4`.
- `test_grid_cell_positions` — 26-row list gives adult__b1=0, cifar100__b1=6, cifar100__b3=7,
  sc35__b3=25; removing jannis rows leaves pendigits__b1=20 (05:151–153).
- `test_seed_keys_disjoint` — no P1 key equals a grid key; same key → identical `generate_state`.
- `test_gen_configs_refuses_overwrite`; `test_runner_does_not_import_mu_predict` (06:216–218).
- `test_dataset_yaml_does_not_restate_mu_inputs` — tokenizer/mask come from `spec_for`/`MASK_SPECS`.

Budget / G2 (P1–G2):
- `test_thermal_discount` — flat 1000 img/s → 1.0; 1000 early / 800 late → 0.8; late > early → capped 1.0.
- `test_tabular_time_cap` — epoch s {60, 90, 120}, D=0.9 → projected mean 100 s → floor(5760/100) = 57;
  mean 120 s at D=1 → 48 → None (infeasible < 50).
- `test_sweep_estimate` — Σ=32.17, f=1: 3-pt 48.3, 2-pt 32.2; f=0.8: 43.4, 29.0 (closure §4 values).
- `test_g2_escalation_threshold` — g2-debug spend 9.99 → no escalation; 10.0 → escalate.
- `test_late_trigger` — 240.0 ok; 240.1 finish_disclose; 300.0 finish_disclose; 300.1 stop_user.
- `test_g2_verdict` — synthetic mediators: muhi slope/count strictly greater → pass; equal slope → fail;
  a run with 74 epochs or `stopped_by=diverged` → fail; `class_agrees=False` recorded, verdict unchanged.
- `test_early_rank_slope_points` — spe=175: snapshot steps round_half_up(k·175/4), k=1..20, plus step 0 →
  21 points, last = 875.
- `test_ledger_concurrent_append` — two processes × N attempts under lock → 2N rows.

results_io (before P2):
- `test_columns_in_order` — exactly the 32 names of §1.10.
- `test_enum_and_type_rejected` (06:530) — e.g. `endpoint="retrieval_bits"`, `probe_seed=3`, `train_seed=5`.
- `test_dedupe_includes_metric` — retrieval `mrr` + `top1_acc` for one key both append.
- `test_identical_rewrite_noop_conflict_raises` — same key+same values (ignoring `timestamp_utc`) → skip;
  different `value` → `DuplicateKeyError`.
- `test_concurrent_append_loses_nothing` (06:530); `test_torn_tail_truncated`;
  `test_nullable_int_roundtrip` — empty field ↔ `<NA>` Int64.
- `test_expected_rows_counts` — totals reproduce 296 probed checkpoints (72 P + 24 hfix + 6 anchor + 2
  anchor hfix + 120 S + 72 R; 04 §2 "Cost" row).

Later (G3 / P2+): `test_g3_walk_reproduces_05_table` — planning inputs, exact fractions: case (a) choice
L0-A 176.9 / 196.9–204.9; (b) L1-B 161.3 / 181.3–189.3; (c) L1-B 167.7 / 187.7–195.7 (05:675–686; use
13⅓ not 13.3, else L2-A(b) prints 205.1 vs 05's 205.2); corrected central → L0-B 175.1 / 201.8 (05:729–738).

---

## 3. Class-D items (closure §5) in this area

None needs the user: class D's owner is "The executor, later" (cr:31); D11's order is frozen inside amendment 1,
which the user approves (05:356–359).

| Item | Audit source (verbatim gist) | RECOMMENDED rule | Why | When |
|---|---|---|---|---|
| **D04** results.csv schema (`56-E22`, `C7`, `C10`, `C11`, `C26`) | "The dedupe key (05:752) lacks `metric` … the second metric write **errors on the first evaluation of every run**"; "`status=flagged_degenerate` needs an edit to rows already written"; "`stopped_by` lacks `ceiling` and `diverged`"; "`realized_unstable_count` is an `int` that holds NaN" (au:479–491); state enum `queued\|running\|done\|failed` vs diagram (au:581 C7) | (1) key = `(run_id, endpoint, probe_seed, layer, checkpoint, metric)`; (2) the degeneracy flag lives in the `status` of the **`retrieval` rows the audit itself writes** (no edit of earlier rows; cell-level flag derived in analysis); (3) `diverged` already in enum (A32); Arm S's 3×-cap ceiling → `epoch_cap`; rand rows → empty stopped_by; (4) every missing value written as empty field, int columns read as `Int64`; (5) status.json states = 06 §8.1 diagram nodes `queued, preflight, blocked, running, interrupted, evaluating, done, failed, gc` | each keeps "append-only, no edits" (05:969–972) and costs no side table | P1 |
| **D10** half-finished runs (`56-E28`) | "Pin a reconciliation table over (status.json, PID alive, `last.pt`/`.tmp.pt` present, rows present, features cached), with one action per combination" (au:522–523) | table in `runner/queue.py`: running+PID alive+beat ≤5 min → wait; alive+beat >5 min → kill, attempt+1, resume; PID dead + `last.pt` → resume; dead + only `.tmp.pt` → discard tmp, resume `prev.pt`; evaluating + staged rows present → `commit_staged` (idempotent) then done; done + rows verified → gc features; done + rows missing → re-eval from cached features | every state has exactly one action, so restart after reboot is deterministic (06:600–604) | P1 |
| **D11** queue deps + ordering (`56-E29`, `56-S11`) | "S configs need cap_S from 3 P seeds. The S sweep needs cap_S … 'frozen order from gate 3' does not fit runs whose configs do not yet exist. Pin a `depends_on` column, plus 'first runnable row in frozen order'" (au:524–526); S11 "'Regenerate `queue.csv`' has no ordering rule" (au:300) | `queue.csv` columns `position, run_id, kind, depends_on` (`;`-list of run_ids or tokens `lr:{cell}:{arm}`, `cap:{cell}`); order = phase P2→P6, within phase the 05:758–769 six steps, within a step cells by cells.csv position, then seed; runner picks the **first row in frozen order whose deps are done**; never reorders (06:653–655). P1 uses the same mechanism with the §1.6 order | outcome-blind, mechanical, and executable despite mid-grid configs | G3 (P1 queue: P1) |
| **D22** what counts as a run; clocks, categories (`56-E18`, `56-E19`) | "a run = one run_id lineage of training steps; continuations are a second budget category under the same run_id; … The cap uses CUDA events, and lost work is not counted. The budget needs GPU-busy wall time. Pin two clocks, and the categories `matrix:rowN \| tuning \| continuation \| reserve:{g2-debug, alt-timing, smoke, reexec, lost}`" (au:452–464) | run = run_id lineage incl. `.failed.{n}` attempts; two clocks as §1.9; `category` ∈ `row1…row14, sweep, continuation, reserve`, `subcategory` ∈ `timing, shape, s-pilot, alt-timing, smoke-pair, g2-debug, rebench, phase-smoke, reexec, lost, eval`. Per R-f (05:592–597) P1 additions, g2-debug and alt-timing are row1/row2 (counted in test (i)); per-phase smoke tests and re-executions are `reserve` (counted in (ii), "every GPU-h spent") | test (i)/(ii) and the 10 GPU-h G2 escalation become a ledger query | P1 |
| **D24** completeness expected-rows (`56-S17`) | "Completeness's 'dedupe-key count check against the queue' needs an expected-rows function … None is defined" (au:310) | `expected_rows`: Arm P grid primary → linear×{0,1,2}×top1_acc, knn{10,20,200}×−1×top1_acc, retrieval×−1×{mrr,top1_acc}, attentive×{0,1,2}×top1_acc iff seed 0; seed 0 `hfix` → linear×3 + knn×3; Arm S primary → linear×3 + knn×3; Arm R (grid only) → linear×3 + knn×3 on `primary`; anchor P6 primary → linear×3 + knn×3 + retrieval×2, seed 0 hfix → linear×3 + knn×3, no attentive, no R; sweeps and P1 → ∅. `balanced_acc` never expected | reproduces 04's 296 checkpoints / 2,664 linear fits and 04:166–222's scope | P2 |

Adjacent (owned by 06's digest, interact here): D06 eval idempotency (skip-if-identical in
`append_rows`), D16 P1 preflight baseline (`MANIFEST-p1.sha256`), D23 clean-tree scope must exclude
`results/` and generated `configs/runs/`, `configs/derived/` (au:468–472), or the second launch is refused.

---

## 4. Conflicts / gaps still open

| # | Issue | Refs | Status / recommendation |
|---|---|---|---|
| G-1 | P1 run_id collision: shape pass includes (b1,sup) per slot; S pilot is also b1/sup/s0 | 05:429–431 vs 05:437–439, 05:131–132 | needs a controlled suffix; PROPOSED `-shape` (controller pin) |
| G-2 | P1 seeding: "their own cell ids" unpinned; `arm_id` enum unpinned | pr:2076; 02:555, 563; 06:468 | PROPOSED §1.2 (100 + predictions row; jepa 0/sup 1/rand 2) |
| G-3 | Schedule/EMA length S for ≤30-epoch timing runs and 200-step shape runs; tabular cap unknown pre-time-cap | pr:1967, 1970, 1972 | PROPOSED S = own horizon (timing only) |
| G-4 | "one snapshot" in the shape pass vs Arm S logs no mediators | 05:430–431; 05:1001–1004 | sup shape runs skip it |
| G-5 | Anchor `b3` (row 12, 15 h) is never timed: shape pass covers the 8 slots only | 05:429–433; au:236 | G3 projects b3 at planning rate, or add 2 anchor shape runs (`p1-cifar100-b3-jepa-s0-shape`); controller pick |
| G-6 | Row 13 eval cost is never timed in P1 ("G3 projects it") | au:193–203; ED A61 gloss | PROPOSED time extraction + 1 attentive fit + 1 CPU linear fit on the smoke runs' final ckpt, timing only, no rows |
| G-7 | Re-bench workload/throughput unit unpinned; `bench_gpu.py` not importable, kept verbatim | 05:413–414; ED:322; au:449–451; bench_gpu.py:16, 84–97 | new `tools/thermal_rebench.py` (§1.6) |
| G-8 | "steady-state s/epoch after warm-up" (pr:2124–2125) vs "full-protocol epoch time" (05:566–567); epochs 1–5 snapshot-dense; ckpt every ≥10 min | pr:2124; 02:492 | PROPOSED median over epochs 6..N, plus explicit early-epoch term; or full-run mean — pin before P1 |
| G-9 | 05 §5.4 cap text vs prereg A26 (plateau GPU-s, CPU probes 0, epoch-boundary nearest, 3× ceiling) | 05:858–867 vs pr:2024–2032 | prereg binds; 05 text stale |
| G-10 | `stopped_by` has no value for rand rows; `epochs_trained`/`train_gpu_h`/`stopped_by` of seed 0's `primary` vs `hfix` row ambiguous | 05:995–997; pr:2003–2006 | PROPOSED: epochs_trained = epoch of the evaluated checkpoint; primary→plateau, hfix→epoch_cap; train_gpu_h = run total (P2) |
| G-11 | `balanced_acc` in the metric enum has no producer in any spec | 05:992; 04 §2 | leave unused; never expected |
| G-12 | No `probe_lr` column / no home for the 9-fit val/test table, yet 04 §7.8 `grid.csv` lists "probe LR chosen" (D05, P2) | 04:1208–1209; 05:974–1009 | PROPOSED `runs/{id}/probes.jsonl` + optional appended column 32 `probe_lr` |
| G-13 | Arm S head test accuracy "logged as a secondary sanity number" has no location | 05:767–768 | PROPOSED `runs/{id}/metrics.json`, not results.csv |
| G-14 | "derived file's sha256 … recorded in the ledger" — gate ledger is one entry per gate event; ~100+ derived files | 05:194–196; led:3–6 | PROPOSED `results/derived_ledger.csv` (append-only), its sha256 quoted at each phase gate |
| G-15 | "Lowercase" rule vs `-lrA`; A/B/C↔LR mapping unpinned | 05:126, 131–132 | keep `lrA/B/C` as written; PROPOSED ascending |
| G-16 | TAB swap (higgs/aloi) changes the byte-sorted 26-row list; "positions over the full 26-row list before any drop" covers drops only (aloi replacing helena shifts audiomnist 3–5 → 6–8) | 05:149–154; pr:2071–2074 | G3; pin "positions over the post-swap, pre-drop list" or keep the pre-swap index for the slot |
| G-17 | Download/parse substitute at G2 needs timing + shape + S pilot to count as "measured"; swapped-in tabular alternate at G3 gets 3-family pass (R-g) but no S pilot | 05:457–458; pr:2230–2234 | PROPOSED full P1 treatment for any substitute; else R-c's 100% cap_S |
| G-18 | Row 14 (mediators ~3%) stays a separate 3.0 h in the closure model while full-protocol epoch times already include snapshots | cr:1407–1418; closure budget.py `ROW14` | G3 must not double-count; state it in amendment 1 |
| G-19 | P1 "own late-window throughput" clause: "family" vs run, and whether ÷D still applies | 05:585–587 | PROPOSED §1.6 |
| G-20 | P1 S-pilot LR and P1 shape-pass LR not named in A25's list ("P1 timing runs, the two G2 smoke runs and the P6 anchor") | pr:1966 | read as P1 timing runs → 1e-3 |
| G-21 | Tabular S-pilot configs depend on a time-cap computed mid-P1 → a config generated mid-phase | 05:438–444 | generate after the cap, its inputs hashed into the G2 entry (derived-layer analogue) |
| G-22 | Dead refs: led:630 "05 §5.1–§5.2" (05 has no §5.1/§5.2; P1/G2 are under §5 "P1"); 00-PROJECT.md:125,153 "~10.4 GPU-h" omits Q7's +5.2 | led:630; 05:407 | wording only |
| G-23 | Phase smoke test (06 §7.2) GPU time: not in rows 1–3 by R-f's list | 06:533–540; 05:592–597 | ledger `reserve/phase-smoke`, counted in (ii) |

**A-item check at HEAD (closure §3.1, 05):** all 14 applied — A01 05:290–309; A02 05:758–772; A03 05:837–846
(+ 05:656–659 table caveat); A04 05:635–639; A05 05:191–197; A06 05:929–934 (item 4 deleted, renumbered;
05:948–951); A07 05:356–360; A08 05:362–366; A09 05:882–891; A10 05:897–900, 914–917; A11 05:340–344;
A12 05:533–541 ("micro-batch fixed at G3" for "chosen under A21"); A13 05:497–499; A14 05:583–587.
A66 (ledger header) applied as read-as corrections in Entry 6, not edits (led:575–579). Residual stale
wording: 05:411–412 still says "mask-ratio knob" in the P1 list (superseded at 05:415–416, marked).

---

## 5. Existing code it consumes (exact signatures)

| Symbol | Signature | File:line | Frozen? |
|---|---|---|---|
| `strict_yaml_load` | `(path: Path) -> dict` (rejects repeated keys) | models/recipes.py:105 | yes (import only) |
| `load_recipe` | `(name: RecipeName, root: Path = Path("configs/backbones")) -> Recipe` | models/recipes.py:181 | yes |
| `Recipe` | frozen dataclass `name, d_fam, trunk, pred_dim, pred_depth, pred_heads, mlp_ratio, init, ema` | models/recipes.py:73 | yes |
| `RECIPE_NAMES` | `("b1","b2","b3")` | models/recipes.py:53 | yes |
| `sha256_file` | `(path: Path) -> str` | utils/hashing.py:17 | yes |
| `canonical_json` | `(obj: Any) -> str` (sorted keys, `%.12g`, NaN raises, trailing `\n`) | utils/hashing.py:53 | yes |
| `write_sha256_manifest` | `(paths: Iterable[Path], root: Path, out: Path) -> str` | utils/hashing.py:64 | yes |
| `round_half_up` | `(x: float \| Fraction) -> int` | utils/numeric.py:6 | yes |
| `frozen_paths` | `(repo_root: Path = REPO_ROOT) -> list[Path]` (21 files at HEAD) | mu/verify.py:170 | yes |
| `required_paths` / `check_manifest` | `(repo_root) -> list[str]` / `(repo_root, manifest) -> list[str]` | mu/verify.py:252, 266 | yes |
| `FROZEN_DIRS`, `ROOT_MODULE_DIRS` | `("configs/mu","configs/backbones")`, `("src/jepa_mu/mu",)` | mu/verify.py:101, 99 | yes |
| `DatasetEntry` | `slug, domain, role, fetch, prep, published_counts, prep_config, meta, raw_subdir, raw_digest`; `meta["slot"]` e.g. `TS-1`, `TAB-alt` | data/registry.py:141 | no |
| `REGISTRY` / `ENTRY_MODULES` | populated only after importing the 6 `ENTRY_MODULES` | data/registry.py:172, 93 | no |
| `get_entry`, `read_manifest` | `(slug) -> DatasetEntry`; `(slug, data_root) -> dict \| None` | data/registry.py:188, 210 | no |
| `load_arrays`, `load_split` | `(slug, split, data_root) -> dict` / `-> (x, y)` | data/registry.py:800, 823 | no |
| `spec_for` | `(slug: str, manifest: Mapping) -> TokenizerSpec` | data/tokenizers.py:185 | yes |
| `MASK_SPECS` | 37 specs; `cifar100pis*` equal `cifar100` except `name` (checked) | data/masks.py:585 | yes |
| `sample`, `simulate_multiblock_batch` | `(spec, rng, n) -> MaskDraw`; `(spec, rng, batch_size) -> MultiblockBatch` | data/masks.py:453, 424 | yes |
| `build_predictor`, `predictor_linear_path`, `apply_pred_init_gain` | `(recipe, n_tokens)`; `(pred) -> np.ndarray`; `(pred, gain: float) -> None` (rejects ≤0, non-finite, bool) | models/predictors.py:72, 79, 90 | no |
| `unstable_count` | `(r: np.ndarray, t: np.ndarray, thresh=THRESH) -> int` | mu/aggregate.py:154 | yes |
| `TinyViT`, `bench_vit`, `bench_matmul` | `(dim=192, depth=12, heads=3, n_cls=10)`; `(batch, steps=40) -> (img/s, peak GiB)`; `(dtype, n=4096, seconds=10.0)` — module-level script, not importable | tools/bench_gpu.py:36, 54, 22 | kept verbatim |

Data files consumed: `prereg/mu-v1/smoke_pair.json` (`pair`, `escalation: null`, `grid[].gain/class`);
`prereg/predictions-v1.csv` (77 rows, 31 cols, byte-sorted); `prereg/mu-v1/degeneracy_report.json`
(`trigger_fires: false`, 10 saturated, 0 zero); `data/manifests/{slug}.json` (`split_counts`, e.g.
cifar100 train 45000 / val 5000 / test 10000, sc35 84843 / 9981 / 11005); `configs/mu/pipeline.yaml`
(pool order). No `runner/`, `analysis/`, `configs/{base,datasets,arms,runs,derived}` exist yet; the only
`budget.py` is the scratchpad planning script `closure/budget.py` (not repo code; 179 lines; `walk`,
`sweep_cost`, `corrected`).
