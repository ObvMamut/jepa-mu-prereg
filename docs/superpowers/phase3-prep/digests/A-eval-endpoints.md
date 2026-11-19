# Digest A — evaluation endpoints (Phase-3 prep)

**Scope:** `eval/knn.py`, `attentive.py`, `retrieval_audit.py` (06:211–215, 245); the run's
evaluation phase and its endpoint rows; Arm R's evaluation; the feature cache (D17); audit seeds
1001/1002; the attentive delta; reuse of `linear_probe.py`/`features.py`; the eval cost. B owns
`results.csv` I/O, `expected_rows` and analysis; C sweep, continuation and the Arm R config; D the
queue and gates. Read at `phase3-grid` = `main` 79adaa8 (2026-11-19). *Measured* = run in scratch on
the CPU, synthetic data, `CUDA_VISIBLE_DEVICES=`; everything else is a cited estimate.

## 0. Headline findings (bad news first)

1. **CPU probes run inside the GPU child are charged to the 300 GPU-h.**
   - *Why:* `run.py` evaluates between `evaluating` and `done`, inside the child (run.py:42–44,
     :1150). D22 charges the child's whole lifetime as `wall_s` (06:1038–1041).
   - *Size (measured, 8 threads):* the 2,664 linear fits take ≈ 1.6 h and kNN ≈ 0.23 h. The Phase-2
     audit measured ≈ 6–7 CPU-h for the same fits (audit-04:490).
   - *Consequence:* L0-B has only ≈ 4.9 h of headroom (05:861), so the frozen "CPU probes cost 0
     GPU-h" (prereg:1737) would become false.
   - *Fix (G-A1):* the child keeps only the GPU stage. The CPU stage runs with no CUDA, through the
     queue's still-empty `RE_EVAL` / `COMMIT_STAGED` actions (queue.py:401–420, 1317).
2. **The exact-collapse flaw (Phase-2 G1) is still with the user** (phase2-user-review.md:331–338).
   - *New problem:* the diagnostic the user is asked to approve, `null.max() == null.min()`, never
     fires if MRR is computed with `np.mean`. *Measured:* the collapsed null has 3 distinct values,
     1.7e-18 apart, because the summation order changes with each permutation.
   - *Fix (G-A2):* compute MRR with `math.fsum`. The null is then an exact point mass, and the strict
     `<` is deterministically False.
3. **The literal attentive probe can exceed its frozen "≈ 1.5–3.5 GPU-h"** (prereg:1759).
   - *Literal form:* full K/V projections cost ≈ 15,400 TFLOP for 216 fits. TF32 is off
     (prereg:2060), so this runs at the measured 2.57 TFLOPS fp32 peak (constraints.md:13): 1.7 h at
     peak, ≈ 2.5–5 h realistic.
   - *Fix (G-A6):* an algebraically identical folded forward costs ≈ 1,200 TFLOP (≈ 0.13 h).
     *Measured:* it matches `nn.MultiheadAttention` to 8.9e-16 in the forward pass and 2.1e-14 in the
     gradients.
4. **Disk.**
   - Writing un-pooled tokens for the 24 seed-0 primaries takes ≈ 37 GB (SC35-b3 alone is 6.94 GB).
     The halt line is 58 GB, and `data/` already holds ≈ 11.4 GB (06:1219–1224).
   - Pooled caches for all 296 checkpoints add ≈ 10.5 GB.
   - *Fix (G-A5):* tokens stay in RAM, and pooled caches need 06 §8.3's GC.
5. **Five frozen sentences cannot be implemented as written:**
   - "a **cell** is flagged … iff **its** MRR" (prereg:1773), but a cell has 3 runs (G-A3);
   - "n = 2,048" (04:204), but four alternates have only 900 or 1,075 medprobe rows (G-A4);
   - "LN on keys and values": one LN or two? The projection init is not pinned either (G-A7);
   - non-finite features have no rule (G-A8);
   - masked-view pooling on B2/B3 is undefined (G-A9).
6. **05 §6.2's `results.csv` cannot hold the audit** (B; D04/D05).
   - The dedupe key `(run_id, endpoint, probe_seed, layer, checkpoint)` (05:1092) has no `metric`, so
     the audit's `mrr` and `top1_acc` rows raise `DuplicateKeyError`.
   - It has no column for the chosen LR or the val counts.
   - It has no `stopped_by` value for Arm R.
7. **Arm R has no runner path** (`TRAINABLE_ARMS = ("jepa", "sup")`, run.py:587). Its 72 eval-only
   launches each pay launch overhead as charged `wall_s`: unmeasured, plausibly 0.3–1.2 GPU-h in total
   (G-A12).
8. **Pinning `cpu_probe_threads` at G3 changes `env_fingerprint`** (env.py:169), which forces a
   baseline `--replace` and a cohort boundary (D). *Measured:* 4 threads are as fast as 8, and 1
   thread is ≈ 1.5× slower. Pin 4 (G-A17).
9. **R16 measures only b1/cifar100 train+val extraction and 9 fits.** Test extraction, kNN, the
   audit, the attentive probe and every other cell stay unmeasured until P2 (§7).
10. **Good news:** `linear_probe.py` needs only additive changes; its summed-correct LR rule equals the
    frozen mean-over-seeds rule exactly; no train split of the 20 data slugs has n % 1024 == 1 (T11 c2
    stands); `build_val_masks(spec, n, n_draws=2, seed_base=1001)` gives both audit views bit for bit
    (*measured*); the 2,004 endpoint rows re-verify.

## 1. Requirements (verbatim, with source)

1. **The fixed layer.** "terminal feature map … **mean-pooled** over the token or position axis (B1:
   final block after the final LayerNorm, mean over tokens; B2: last stage, global average pool; B3:
   final block, mean over tokens). The attentive probe reads the same layer un-pooled." "Features are
   extracted once per retained checkpoint (the primary, plateau-stopped checkpoint of every run and,
   for seed 0, the fixed-horizon H_fix checkpoint), in eval mode, float32, cached, and every endpoint
   reads the same bytes" (prereg:1709–1718; 04:72–97). "fp32, full unmasked sequence … probes and kNN
   run off the cache" (02:573–575). Layer name `enc_final_meanpool`.
2. **The encoder.** "Every endpoint, probe, snapshot and mediator reads the **online** encoder"
   (prereg:1720–1725); weights key `"encoder"` (p1.py:173).
3. **The linear probe** (prereg:1731–1741; 04:121–131).
   - "`BatchNorm1d(d, affine=False)` → `Linear(d, C)`"; "AdamW, weight decay 0, cosine decay to 0, 100
     epochs, batch 1024"; "{3e-4, 1e-3, 3e-3}".
   - "**9 fits** (3 LRs × 3 probe seeds) … mean over the 3 probe seeds of val top-1 at epoch 100; ties
     go to the smaller LR … mean over the 3 seeds of test top-1 at the chosen LR".
   - "`drop_last=False`; a reshuffle every epoch from the probe seed's generator; cosine stepped per
     step to 0 with no warmup; BN in train mode while fitting and in eval mode (running stats, momentum
     0.1)".
   - "linear probes and kNN on **CPU** in float32, with a thread count fixed at G3 and recorded in the
     environment fingerprint; the attentive probe on the GPU … CPU probes cost 0 GPU-h".
   - "**2,664 linear fits** (296 probed checkpoints × 9: 72 Arm P primaries, 24 H_fix, 6 anchor
     primaries, 2 anchor H_fix, 120 Arm S, 72 Arm R) plus 216 attentive fits".
4. **H_fix.** "For **seed 0 only** … continues training past the plateau to **H_fix = the epoch cap** …
   never overwritten … **Arm S has no continuation**"; "Δ_fix = (P seed 0 at H_fix) − (the mean of the
   5 S primaries)" (02:261–267; prereg:1740).
5. **kNN.** "Cosine similarity on L2-normalized features; gallery = the train split minus val, queries =
   test; k ∈ {10, 20, 200}. The vote weights are exp(s/τ) … τ = 0.07; each class scores the sum of its
   neighbours' weights, and ties go to the smallest class index … every probed checkpoint of every arm"
   (prereg:1749–1754).
6. **The attentive probe.** "On **Arm P's** seed-0 primary checkpoint of each of the 24 grid cells:
   LayerNorm on keys and values, then cross-attention from 4 learned queries (init N(0, 0.02)) with 4
   heads at width d_fam; no MLP and no residual; the concatenated query outputs go through
   `BatchNorm1d(affine=False)`, then Linear … §10.2's recipe … on the GPU … Reported as the domain mean
   of (attentive − linear) test accuracy, with its parameter count. Context only" (prereg:1755–1761).
7. **Arm R.** "random-init encoder, seed-matched to Arm P's 3 inits … eval mode at init … no
   recalibration; **the anchor has no Arm R**" (prereg:1762–1766). "Arm R reuses Arm P's init stream"
   (prereg:2075; `init_seed` maps RAND to JEPA, seeding.py:107–115). "Zero training GPU-seconds"
   (02:485).
8. **The retrieval audit.** "**primary checkpoint** of every Arm P run and of the anchor … **online**
   encoder. The cell's 2,048-sample medprobe set is embedded twice … through the cell's own sampler
   with **mask seeds 1001 and 1002**, mean-pooled and L2-normalized. Each view-1 embedding ranks all
   2,048 view-2 embeddings by cosine, ties broken by index; top-1 and MRR … 1,000 random permutations …
   **flagged degenerate** iff its MRR is below the null's 99.9th percentile … **never excluded**"
   (prereg:1767–1778; 04:196–222).
9. **The null key.** "`[20261118, 900, 8, cell_position, seed_index]`" (04:753–756); "`np.percentile(…,
   method="linear")`" (04:763). The position is the row in `results/cells.csv`, i.e. in
   `GRID_CELLS_PRE_G3`: 26 cells, anchor at 6–7 (plan.py:158–176).
10. **Precision and seeds.** "feature extraction, snapshots and the retrieval audit in fp32 without
    autocast", TF32 off (prereg:2058–2061). "`SeedSequence([20261118, cell_id, arm_id, seed_index,
    stream_id])` … 3 probe (probe-seed index appended)" (prereg:2064–2069).
11. **Leakage.** "probes train on train features, select their LR on val, and report **test** once …
    nothing ever reads test before the final endpoint fit" (03:43–47). `load_train_data` "Never reads
    the test split" (data.py:157–159).
12. **Divergence.** "best finite-validation checkpoint so far, or step 0 … probed like any other"
    (closure A32, :1018–1021).
13. **Ordering.** Each jepa run is "followed immediately by its feature-cache + probe/kNN fits (so
    `results.csv` rows exist before scratch runs start)". The S head's test accuracy is "a secondary
    sanity number only". Rand floors are "probe-only, minutes" (05:881–890).
14. **P7** "re-runs any missing/failed fits … runs the retrieval audit … computes attentive-probe deltas
    once per domain … runs `rand` floors anywhere still missing"; its 5 h "covers the *sum*"
    (05:925–933).
15. **Flags.** "`status=flagged_degenerate` in `results.csv`" (05:1014–1015).
16. **Schema** (05:1095–1131): endpoint `linear|knn10|knn20|knn200|attentive|retrieval`; probe_seed −1
    for kNN and retrieval; checkpoint `primary|hfix`; metric `top1_acc|balanced_acc|mrr`; "a second
    write of an existing key is an error" (05:1090–1093).
17. **GC.** "`features/` caches deleted only after their probe rows are verified present in
    `results.csv`" (06:1210–1211); the cache sits at the run directory's `features/` (06:412). Disk
    warns above 50 GB and halts above 58 GB (06:1219–1224).
18. **CPU bits.** "a probe fit run twice might, rarely, differ in its last bits … keep `/tmp` well below
    full" (06:672–676).
19. **Smoke.** "feature cache + 1 probe fit" (06:683).
20. **cap_S.** It counts probe GPU-s "**0** when they run on CPU" (A26, closure:944–950).
21. **Sweep.** "the endpoint probe (§10.2, its own 3-LR grid) with probe seed 0 only; the highest val
    top-1 wins" (prereg:2040; 02:509). Parked for Phase 3 (ledger:71; 99 §7 item 4).

## 2. Existing code to build on

| Symbol (file:line) | What must change |
|---|---|
| `encode_pooled(encoder, values, *, device, batch_size=512, visible_idx=None) -> np.ndarray` (features.py:44–79) | It computes `encoder(v, idx).float().mean(dim=1)` in fp32, with autocast off and modes restored, and refuses TF32 (`require_tf32_off`, :29). That is already B2's GAP and the mean over all T_out for B2/B3. **Add** `encode_tokens(...) -> (pooled, tokens)` from one forward; its pooled output (= `tok.mean(dim=1)` on the device) must be bitwise `encode_pooled` (T15). |
| `encoder_sha256(encoder) -> str` (:82) | Use as is, for the cache meta and the R ≡ P-init check. |
| linear_probe.py: `LinearProbe` (:69), `probe_rngs(cell, arm, seed, probe_seed)` (:81), `total_steps` (:88), `lr_at` (:93), `_init_linear` (:98), `fit(z_tr, y_tr, n_classes, lr, rngs, *, epochs=100, batch=1024)` (:115), `correct` (:155), `ProbeResult` (:167), `select_lr` (:178), `_threads` (:191), `run_protocol(z, y, n_classes, key, *, use_test, threads=None)` (:205) | Additive (G-A13). Add `probe_seeds=PROBE_SEEDS`; `val_correct` becomes `tuple[int, ...]`. Add `fit_head(head, init, x, y, lr, rngs, *, device)`; `fit` stays a bitwise wrapper (T13). Grid mode refuses `threads=None`. The key has no checkpoint slot, so hfix and attentive reuse the run's key. |
| `trajectory_summary(snaps, spe) -> dict` (snapshots.py:199) | Feeds `one_epoch_slope` → `rank_slope_e1` and `realized_unstable_count` (None → empty). Phase-2 G6 (code side) and G7 are resolved (ledger:46, T8). |
| `load_train_data(pool_slug, data_slug, data_root) -> TrainData` (data.py:157) | **Add** `load_eval_split(pool_slug, data_slug, split, data_root) -> SplitTensors`, reusing `_split_tensors` (:138) and the integrity checks. Only the eval stage may call it. |
| `build_val_masks(spec, n_val, n_draws=8, seed_base=2000, batch=256)` (data.py:266); `val_masks_digest` (:293) | The audit calls it with `n_draws=2, seed_base=1001`, so draw d uses `default_rng(1001+d)`. Multiblock simulates 256 rows, then `.head(m)`. Contexts are rectangular per batch, so embed per batch. |
| `eval_timing(run_dir, data, *, device)` (p1.py:709–760) | Its loader (recipe → `build_encoder` → `torch.load(primary.pt, weights_only=True)["encoder"]`, strict) is the template for `stage.load_encoder`. |
| `_Child.finish` (run.py:1123–1157) | It writes the summary and `end_utc`, then `evaluating` (:1150), then `done`. **Insert** the GPU stage after :1150, beating every `heartbeat_s` (`beat_writer`, :396). `cuda_gpu_s` at done stays training-only (`attempt_gpu_s`). |
| `TRAINABLE_ARMS` (run.py:587); the refusal at :1082 | Add the rand eval-only path (G-A12). |
| Queue table (queue.py:401–420); `_rows_state_phase2` (:369) | `RE_EVAL`, `COMMIT_STAGED` and `GC` exist by name only. Phase 3 gives them effects and a real `rows_state` (staged/missing/committed/none). |
| `LockedCsv(path, columns, key, lock=None)`, `.append(rows) -> int`, `.read()` (store.py:35–123) | Use as is. It is idempotent on identical rows (ignoring `timestamp_utc`) and raises `DuplicateKeyError` on a conflict. |
| `format_cell` (log.py:238); `canonical_json` (hashing.py:53) | Use for rows and sidecars. `canonical_json` raises on NaN, so sidecars store None. |
| `"cpu_probe_threads": None` (env.py:169) | Set at G3 (G-A17). |
| Arm S head `nn.Linear(d_fam, C)` on the mean-pooled map (supervised.py:14–16) | The S-head sanity number comes from the pooled test cache on the CPU (G-A15). |

## 3. Conflicts between sources

| # | Conflict | Resolution |
|---|---|---|
| C1 | "CPU probes cost 0 GPU-h" (prereg:1737) vs. D22 charging the child's lifetime (06:1038–1041) | Placement makes the prereg true: run CPU work outside the GPU slot (G-A1). |
| C2 | "kNN and retrieval audits: deterministic, no seed" (05:1142–1143) vs. mask seeds and the analysis-8 key (04:206, 753–756) | 04 and the prereg win (Phase-2 G18). kNN has no seed; the audit's seeds are fixed. |
| C3 | "final primary checkpoint only … one fresh frozen mask draw" (02:635) vs. prereg:1767–1771 | The prereg wins (A43). 02:635 is stale; fix it in the docs pass. |
| C4 | "every endpoint reads the same bytes" (prereg:1718) vs. the audit embedding *masked* views | The audit reads no cache. For linear, kNN and attentive, "same bytes" means one extraction pass, with pooled = the mean of those same tokens (G-A5). |
| C5 | "BN running statistics at their init values" (prereg:1764) vs. no family having BN (features.py docstring) | Moot. Eval mode is pinned and nothing is recalibrated. |
| C6 | Rand ids `p7-{ds}-{bb}-rand-s{k}` (05:1099) vs. rand floors run within each phase (05:890) | 05 P2's order is the operational text, so use in-phase ids (`p2-forda-b1-rand-s0`). `seed_cell_int` ignores the phase (plan.py:163), so no number changes. |
| C7 | P7 runs the audit and attentive at the end (05:928–930) vs. 05:1014, which audits at each phase's QC | Run both in the owning run's GPU stage: the tokens are in RAM, and the interims need the flags. P7 computes the domain delta and fills gaps. The total is unchanged (05:1264–1267). |
| C8 | 04:130 "5 GPU-h" vs. 05:843 "≈ 3.6 h" vs. the prereg gloss "≈ 2.6–4.6" (prereg:2931–2933) | All three are estimates, and G3 projects. §7 gives this design's figure. |
| C9 | "nothing ever reads test before the final endpoint fit" (03:47) vs. the GPU stage extracting test features | Extraction decides nothing. Only the 3 chosen heads (`use_test=True`), the kNN queries and the attentive test pass read the test cache; no selection step does. |
| C10 | Phase-2 G3 ("8 calls `sample(spec, rng, 256)`") vs. the merged `build_val_masks` | Use `build_val_masks`, the same procedure, already tested (A22). |

## 4. Gaps needing a ruling

**Phase-2 G1–G9, carried forward** (Phase-2 digest 04-evaluation.md:433–441):

| G | Then | Now |
|---|---|---|
| G1 collapse escapes flag | user (review :331–338) | **Open, with the user.** New float finding: G-A2. |
| G2 masked B2/B3 pooling | controller | **Open:** G-A9. |
| G3 anchor multiblock draw | controller | **Settled by code:** `build_val_masks` (C10). |
| G4 audit n, alternates | controller | **Open:** G-A4. |
| G5 snapshot end points | prereg wins | **Resolved:** the code adds final and primary (snapshots.py:55). |
| G6 diverged before epoch 5 | user | **Code side resolved** (ledger:46). The per-cell NaN rule is still with the user (review :339–344). B owns it. |
| G7 RankMe of a zero spectrum | controller | **Resolved:** NaN (snapshots.py:88). |
| G8 ties at the k-th kNN neighbour | controller | **Open:** G-A10. |
| G9 attentive internals | controller | **Open:** G-A7. Re-tagged for the user, because it reads frozen text. |

G10–G12 are resolved in `linear_probe.py`. G17 becomes G-A3, G20 becomes G-A16 plus B, and R16 covers
G21 only partly.

**G-A1 [engineering] Where evaluation runs.**
- *Options:*
  - (a) everything in the child;
  - (b) **split**: the child runs the GPU stage and sets `done`. The queue's `RE_EVAL` then runs the
    CPU stage in a short-lived subprocess (`CUDA_VISIBLE_DEVICES=`, G3 thread pin), synchronously,
    before the next launch. It stages `runs/{id}/rows.csv`, which `COMMIT_STAGED` appends;
  - (c) a concurrent CPU worker.
- *Recommend:* (b).
  - **GPU stage:** pooled train/val/test for every retained checkpoint; the audit views for P
    primaries; for the seed-0 grid primary, tokens in RAM and the 9 attentive fits.
  - **CPU stage:** linear, kNN, the audit's MRR/null/flag, the S-head number and the rows.
- *Why:* it makes C1 true and reuses D06's staged-rows design (Phase-2 digest 06:353, 364, 507). It
  keeps 05:881's "immediately … before scratch runs start". Training never shares the CPU, so charged
  GPU time and the throughput guard are untouched. It mirrors ruling 15b I1 (ledger:203).
- *Cost if wrong:* (a) charges 1.6–7 h. (b) idles the GPU for as long, uncharged: under 1% of the
  grid's wall time.

**G-A2 [frozen-reading → user] Exact collapse (Phase-2 G1).**
- *Problem:* with index tie-breaks, collapse gives observed MRR = H_n/n = every permuted MRR. So
  "below the 99.9th percentile" (prereg:1774) is False.
- *Options:* (i) keep the strict `<` and add a diagnostic; (ii) use `≤`, which needs amendment-0.
- *Recommend:* (i), with a numeric pin:
  - every MRR, observed and null, is `math.fsum(1.0/ranks)/n`;
  - flagged = `mrr < np.percentile(null, 99.9, method="linear")`;
  - `null_degenerate = bool(null.max() == null.min())`, labelled exploratory.
- *Why:* `fsum` is correctly rounded, so every permutation of one multiset gives the same double (T5).
  `np.mean` silently breaks the diagnostic.
- *Cost if wrong:* none for any verdict (the flag is interpretation-only). Without `fsum`, the
  user-approved diagnostic never fires.

**G-A3 [frozen-reading → user] One cell flag from 3 run audits (Phase-2 G17).**
- *Problem:* the prereg flags "a cell … iff its MRR", but each cell (and each anchor backbone) has 3
  Arm P runs.
- *Options:* any of the 3; a majority; the mean MRR against a pooled null.
- *Recommend:*
  - **Per run:** `status=flagged_degenerate` on every row of that run's primary checkpoint (linear,
    kNN, attentive, retrieval). Hfix rows stay `ok`, because the audit reads only the primary.
  - **Per cell:** derived in analysis, never stored. Flagged iff ≥ 1 of the 3 runs is; report k/3.
- *Why:* rows are immutable, and the run's audit precedes its CPU stage, so no row is ever rewritten.
  "Any" is the conservative reading of an interpretation-only flag.
- *Cost if wrong:* the interpretation tables only.

**G-A4 [frozen-reading → user] The audit's n for alternates (Phase-2 G4).**
- *Problem:* "n = 2,048" (04:204), but medprobe is the whole train split for StarLightCurves, Wafer and
  TwoPatterns (900) and MelbournePedestrian (1,075) (03:993–996; the manifests agree).
- *Recommend:* n = len(medprobe). Permutations run over n, and the masks are built for n rows (4
  batches, the last of 132 at n = 900).
- *Why:* it is the only reading that can be implemented, and it matters only if G3 substitutes an
  alternate.
- *Cost if wrong:* none for the 24 frozen cells.

**G-A5 [engineering] D17 cache layout and its lifetime.**
- *Recommend:* `runs/{run_id}/features/{checkpoint}/`, with checkpoint ∈ {primary, hfix}.
  - **Arrays** (`np.save`, no pickle): `{train,val,test}.npy` as float32 (n, d), C-order, and
    `*_y.npy` as int64.
  - **Arm P primaries** add `audit.npz` (`v1`, `v2` float32 (n_med, d), L2-normalized) and
    `audit.json` (both `val_masks_digest`s, n).
  - **`meta.json`** (`canonical_json`, written last; a cache without it is incomplete): run_id,
    checkpoint, weights file and sha256, `encoder_sha256`, layer, split sizes, manifest `split_sha256`,
    each array's sha256, batch 512, device, eval commit, non-finite counts, `complete: true`.
  - **Tokens are never written.** They live in RAM for the attentive stage (SC35-b3 is 6.94 GB; host
    RAM is 31 GB). After a crash they are re-extracted, and the re-extraction must reproduce the
    recorded pooled sha256. Anything else is a determinism failure, so the stage refuses.
  - **GC:** delete `features/{ckpt}/*.npy` after B's `expected_rows` verifies the rows (queue `GC`).
    Keep `audit.npz`, `meta.json` and the sidecars (≈ 1–2 MB per run).
- *Why:* the disk figures (§0.4); pooled and tokens from one forward (C4); a changed weights sha
  exposes a stale cache.
- *Cost if wrong:* a 58 GB halt mid-grid, or silently stale features.

**G-A6 [engineering] The attentive implementation.**
- *Recommend the folded forward:*
  - u_{q,h} = W_{k,h}ᵀ(W_{q,h}q + b_{q,h})/√d_h;
  - a = softmax_t(x_t·u_{q,h}) (b_k is constant in t, so it cancels);
  - out_{q,h} = (Σ_t a x_t)W_{v,h}ᵀ + b_{v,h}, then `out_proj`.

  Parameters are stored exactly as `nn.MultiheadAttention` stores them, so the parameter count and the
  init are unchanged.
- *Run details:*
  - fp32: bf16 would add a precision difference the recipe does not have.
  - The 3 LR heads of one probe seed run in lockstep on shared batches. Init and data order are
    already identical (fresh `probe_rngs` per fit), so the results equal sequential fits, and
    host→GPU traffic drops 3×.
  - Pinned token memory, batch 1024, no fused SDPA.
- *Why:* ≈ d/16 of the FLOPs (8–16× fewer). Plain matmul and softmax are deterministic under
  `CUBLAS_WORKSPACE_CONFIG`; a fused attention backward may not be. It is the same function (T10).
- *Cost if wrong:* 2.5–5 GPU-h for the full form, against 0.2–0.5 h folded.

**G-A7 [frozen-reading → user] Attentive internals (Phase-2 G9).**
- *Recommend:*
  - **One LN:** `nn.LayerNorm(d)` (affine, eps 1e-5) on the token set, feeding both keys and values.
    Queries are not normalized.
  - **Attention:** the `nn.MultiheadAttention(d, 4, bias=True)` parameterization.
  - **Init**, in this order from the probe's torch generator on the CPU:
    1. queries: plain `normal_(0, 0.02)` (N(0, 0.02), not truncated);
    2. `in_proj_weight`: `xavier_uniform_`;
    3. `out_proj.weight`: `kaiming_uniform_(a=√5)`;
    4. the head Linear: `_init_linear`.

    Biases start at 0 and the LN at 1/0, as in MHA's `_reset_parameters`. Then move to the device.
  - **Count:** every parameter, b_k included (its gradient is zero):
    4d + 2d + (4d² + 4d) + (4dC + C), reported per cell, from 84,771 to 367,204 (T9).
- *Why:* V-JEPA-style poolers normalize once; two LNs would add 2d.
- *Cost if wrong:* a disclosed difference in the parameter count. The delta is context only.

**G-A8 [frozen-reading → user] Non-finite features.**
- *Problem:* A32 says "probed like any other", but a NaN poisons BN and makes the argmax arbitrary.
  F-A14's rule was not adopted.
- *Recommend:* if any value in any split of a checkpoint's cache is non-finite:
  - linear, kNN and attentive predict the train-majority class (ties → smallest index), so each value
    is that class's share of test;
  - retrieval files NaN and `flagged_degenerate`;
  - rows get `note=nonfinite_features`, and the counts go in `meta.json`.
- *Why:* a BN+Linear probe on a constant, zero-information representation converges to exactly this
  predictor: BN maps the input to 0 and the bias learns the priors. So this is "probed like any other"
  in the limit. It also keeps the seed, where NaN would make the cell unresolvable
  (prereg:1813–1815).
- *Cost if wrong:* a few runs' values. Declare it before P2.

**G-A9 [frozen-reading → user] Masked-view pooling on B2/B3 (Phase-2 G2).**
- *Recommend:* the mean over every position the encoder returns: the visible tokens for B1, all T for
  B2/B3 (mask-filled ones included). That is `encode_pooled` with `visible_idx`, unchanged.
- *Why:* it is the literal "global average pool / mean over tokens" (prereg:1711–1712). B2/B3 mix the
  filled positions into the visible outputs anyway. Keeping them adds view-specific noise, which makes
  flags more likely: the conservative direction.
- *Cost if wrong:* the B2/B3 MRR scale, and the flag only.

**G-A10 [engineering] kNN numerics (Phase-2 G8).**
- *Recommend:*
  - L2-normalize the float32 cache.
  - Similarities: float32 SGEMM in query chunks of **1024**, pinned because GEMM blocking can change
    bits.
  - Neighbour order: stable by (−s, gallery index), via `np.lexsort`.
  - Weights `np.exp(s/0.07)` in float32, summed in neighbour order; `argmax` takes the first maximum,
    so ties go to the smallest class.
  - One top-200 pass serves k = 10, 20 and 200.
  - The gallery is `train.npy`, which already excludes val.
- *Why:* every step is a fixed function, so no seed is needed (C2).
- *Cost if wrong:* last-bit rank changes.

**G-A11 [engineering] Audit mechanics.**
- *Recommend:*
  - Rows in `medprobe_idx` order.
  - `build_val_masks(mask_spec, n, n_draws=2, seed_base=1001)`: `draws[0]` is view 1, `draws[1]`
    view 2.
  - Batch j: `encode_pooled(enc, train.values[idx[256j:256j+m]], device=…, batch_size=256,
    visible_idx=draws[v][j].ctx)`, then concatenate.
  - 1-based ranks from `lexsort((j, −s))` per row of the float32 cosine matrix; top-1 = mean(rank ==
    1).
  - Null: `rng = default_rng(SeedSequence([20261118, 900, 8, cell_int, seed]))`. Then, 1,000 times,
    `π = rng.permutation(n)` and `MRR_b = fsum(1/rank[i, π(i)])/n`.
- *Why:* it is the existing A22 code path, and it pins analysis 8's draw order.
- *Cost if wrong:* flags that cannot be reproduced.

**G-A12 [engineering] The Arm R path.**
- *Recommend:* an eval-only child for `arm: rand`.
  - It runs `torch.manual_seed(init_seed(cell, Arm.RAND, seed)); build_encoder(recipe, spec)`, the two
    calls at jepa.py:200–201.
  - It writes `primary.pt` = `{"encoder": state}` and `train_summary.json` (0 epochs, gpu_s 0.0), then
    runs the GPU stage and sets `done`.
  - If P's `init.pt` exists, log an `encoder_sha256` equality event: a check, not a dependency.
  - Probe key (cell, `Arm.RAND`, seed); in-phase run id (C6); no audit; no attentive; GPU extraction,
    like the other arms. B decides R's `stopped_by`.
- *Why:* one run, one directory, one set of expected rows. A CPU extraction would put R's bytes on
  another device.
- *Cost if wrong:* the launch overhead. If G3 is tight, the fallback is to extract R from P's
  `init.pt` inside P's child.

**G-A13 [engineering] Generalizing the probe protocol.**
- *Recommend:* `run_protocol(..., probe_seeds=PROBE_SEEDS, head="linear"|"attentive", device=cpu,
  threads=…)`.
  - The attentive head takes token arrays and runs on CUDA.
  - The sweep calls `run_protocol(z, y, C, (cell, JEPA, 0), use_test=False, probe_seeds=(0,))`. Its
    score is max over LRs of `val_correct[lr][0]/n_val`, ties to the smaller LR.
  - In grid mode, `threads` comes from the fingerprint's `cpu_probe_threads`; None is refused.
- *Why:* one recipe, one code path. The sweep reuses seed 0's streams (prereg:2069–2070). C consumes
  this.
- *Cost if wrong:* a silent second recipe.

**G-A14 [engineering] Which weights, which keys.**
- *Recommend:*
  - `primary` = `run_dir/primary.pt`, whatever `_stop` wrote (best epoch, best before divergence, or
    init). **Never** `ckpt/last.pt`.
  - `hfix` = `run_dir/hfix.pt`, same format. C writes it for every Arm P seed-0 run, grid and anchor,
    even one that ended at the cap.
  - The sweep reads the truncation weights C names.
  - Probe keys have no checkpoint slot (prereg:2067–2068), so primary, hfix and attentive share (cell,
    arm, seed, PROBE, ps). The paired orders lower the noise in Δ_fix and in the delta.
- *Cost if wrong:* a silent science error, which is why `meta.json` stores the weights sha.

**G-A15 [engineering] Where validation evidence and the S-head number live.**
- *Recommend:* `runs/{id}/eval/{checkpoint}.json` (`canonical_json`), written before the rows are
  staged. It holds:
  - for linear and attentive: `val_correct` per LR and seed, `chosen_lr`, n_val, `test_correct`, and
    `n_params` (attentive);
  - for the audit: mrr, top1, p99.9, `null_degenerate` and n;
  - for Arm S: `s_head_test_top1`, the CPU result of `primary.pt["head"]` applied to the pooled test
    features;
  - threads, the eval commit and the cache-meta sha.
- *Why:* 05 §6.2 has nowhere to put these, and the LR choice must stay re-checkable.
- *Cost if wrong:* an LR choice nobody can audit.

**G-A16 [engineering] Mediator columns 23–26.**
- *Recommend:*
  - `rank_slope_e1` = `one_epoch_slope`.
  - `rankme_final` and `rankme_c_final` = the snapshot at the evaluated checkpoint's step: the primary
    snapshot for `primary`, the final-step snapshot for `hfix`.
  - `realized_unstable_count` = the summary value (None → empty).
  - All four are empty for sup and rand.
- *Why:* each row then describes one set of weights.
- *Cost if wrong:* a context column only (B owns the names; Phase-2 G20).

**G-A17 [engineering] The `cpu_probe_threads` pin.**
- *Recommend:* 4. *Measured* seconds per fit:

  | Cell | 8 threads | 4 threads | 1 thread |
  |---|---|---|---|
  | SC35-b3 | 4.9 | 4.2 | 7.5 |
  | Helena-b3 | 4.0 | 3.2 | 7.5 |

- *Why:* 4 is the fastest. It is a bit-pin, because the result bits depend on the thread count; it is
  not a tuning knob.
- *Cost if wrong:* minutes. The pin changes `env_fingerprint`, so D schedules the `--replace` before
  P2.

## 5. File map and task breakdown

```mermaid
flowchart LR
  T[training stops] --> E[status evaluating:<br/>GPU stage in the child]
  E -->|features/ + audit.npz + attentive results| D[status done]
  D -->|queue RE_EVAL, no CUDA| C[CPU stage:<br/>linear, kNN, audit null, S-head]
  C -->|runs/id/rows.csv + eval/ckpt.json| S[COMMIT_STAGED into results.csv]
  S -->|expected_rows verified| G[GC deletes features/*.npy]
```

| Task | Files | Produces / consumes | Depends |
|---|---|---|---|
| A1 Constants | `eval/protocol.py` | `KNN_KS=(10,20,200)`, `KNN_TAU=0.07`, `KNN_CHUNK=1024`, `AUDIT_MASK_SEEDS=(1001,1002)`, `AUDIT_N_PERM=1000`, `AUDIT_PCTL=99.9`, `AUDIT_BATCH=256`, `ATT_QUERIES=4`, `ATT_HEADS=4`, `ATT_QUERY_STD=0.02`, `ANALYSIS_NS=900`, `AUDIT_ANALYSIS_ID=8` | — |
| A2 Probe generalization | `eval/linear_probe.py` | `fit_head`; `run_protocol(probe_seeds, head, device)`; `fit` bitwise (T13, T14) | A1 |
| A3 Tokens and eval loader | `eval/features.py`, `train/data.py` | `encode_tokens`, `load_eval_split` (T15) | — |
| A4 kNN | `eval/knn.py` | `knn_correct(z_tr, y_tr, z_te, y_te, n_classes, ks) -> dict[int, int]` (T1–T3) | A1 |
| A5 Audit | `eval/retrieval_audit.py` | `audit_views(encoder, values, idx, mask_spec, *, device) -> (v1, v2)`; `audit_stats(v1, v2, cell_int, seed) -> AuditResult(mrr, top1, null_p999, flagged, null_degenerate, n)` (T4–T8) | A1, A3 |
| A6 Attentive | `eval/attentive.py` | `AttentiveProbe(d, C)`, folded, with `n_params`; used through `head="attentive"` (T9, T10) | A2 |
| A7 Cache | `eval/cache.py` (new) | `write_cache`, `load_cache(verify=True)`, `cache_complete`; non-finite counts (T16) | A3 |
| A8 Stages | `eval/stage.py` (new) | `load_encoder(run_dir, weights)`, `gpu_stage(run_dir, cfg, device, beat)`, `cpu_stage(run_dir, cfg, threads)` + sidecar | A2–A7 |
| A9 Runner | `runner/run.py` | the GPU stage after :1150; the rand eval-only child; a `--eval-cpu RUN_DIR` entry for the queue | A8, C, D |
| A10 Rows | `eval/rows.py` (new) | `endpoint_rows(run_dir, ckpt, results) -> list[dict]` in B's columns (T12) | A8, B |

**Rows per checkpoint** (input to B's `expected_rows`):

| Run / checkpoint | linear (ps 0–2) | knn10/20/200 (ps −1) | retrieval mrr+top1 (ps −1) | attentive (ps 0–2) |
|---|---|---|---|---|
| Arm P grid seed 0, primary | 3 | 3 | 2 | 3 |
| Arm P seed 0, hfix (grid and anchor) | 3 | 3 | — | — |
| Arm P grid seeds 1–2; every anchor P primary | 3 | 3 | 2 | — |
| Arm S (5 seeds), Arm R (3 seeds), primary | 3 | 3 | — | — |

- `metric` is `top1_acc` except on the `mrr` row.
- `n_test` = len(test); for retrieval it is n_medprobe (B may rename it).
- Totals: 81 rows per grid cell, 30 per anchor cell, **2,004** in all.
- Sweep and P1 runs emit 0 rows (D24).

**Cross-digest interfaces**
- **B (storage and analysis):**
  - add `metric` to the dedupe key (D04);
  - choose a sidecar or columns for G-A15;
  - define rand's `stopped_by`;
  - drop `balanced_acc` (04 never defines it);
  - define retrieval `n_test` and `rankme_final` (G-A16);
  - derive `expected_rows` from the table above (it drives `rows_state` and the GC);
  - define the attentive delta: the domain mean over cells of (att − lin) test top-1 on P seed-0
    primaries, each the 3-seed mean at its own LR;
  - carry the cell flag k/3 and the G-A8, G6 and G15 rules.
- **C (training):**
  - write `hfix.pt` for seed 0, grid and anchor (G-A14);
  - provide the sweep's truncation weights and its `run_protocol(..., probe_seeds=(0,),
    use_test=False)` call (train+val extraction, ≈ 0.3 GPU-h, 02:509);
  - provide the rand config;
  - cap_S excludes eval GPU-s (A26).
- **D (queue and gates):**
  - give `RE_EVAL`, `COMMIT_STAGED` and `GC` their effects, plus a real `rows_state`;
  - run the CPU subprocess with no CUDA, at nice, with the thread pin, refusing the real ledger
    (06:1044);
  - phase smoke = GPU stage + 1 CPU fit;
  - at G3, the thread pin and the `--replace`;
  - project row 13 from §7, including R's launch overhead;
  - P7 = `RE_EVAL` over every run.

## 6. Test cases with exact expected values

All values were computed on the CPU on synthetic data, via `uv run --frozen --offline --no-sync python
-I`, using scratch `phase3-prep/A/` (`tests_sec6.py`, `collapse_fp.py`, `fold_check.py`,
`time_grid.py`). Real tests recompute them; never paste platform-dependent values.

**kNN**
- **T1 kNN by hand.**
  - Gallery: unit vectors at 0°, 10°, 20°, 90° and 180°, classes [0, 1, 1, 2, 0].
  - Query (1,0): similarities [1.0, 0.984808, 0.939693, 0.0, −1.0]; k=1 → 0, k=2 → 0, k=3 → **1**,
    k=5 → 1. At k=3, e^{0.984808/0.07} + e^{0.939693/0.07} ≈ 1.288e6 + 0.676e6, which beats
    e^{1/0.07} ≈ 1.600e6.
  - Query (0,1) → 2 at every k.
- **T2 vote tie.** Gallery (1,1), (1,−1), classes [1, 0]; query (1,0); k=2 → **0**.
- **T3 tie at the k-th neighbour.** Gallery (1,0), (0,1), (0,−1), classes [0, 1, 2]; query (1,0); k=2
  → neighbours [0, 1] by index → 0.

**Retrieval audit**
- **T4 identity.** X = `default_rng(7).standard_normal((2048, 64))`, V1 = V2 = X, key
  [20261118, 900, 8, 0, 0]: MRR 1.0, top-1 1.0, p99.9 0.0064414, not flagged.
- **T5 exact collapse (the G-A2 regression test).** V1 = V2 = ones(2048, 64).
  - MRR = H_2048/2048 = **0.00400492127530162**; top-1 = 1/2048 = 0.00048828125.
  - p99.9 equals the MRR, so the run is not flagged, for all 78 keys (cell 0–25 × seed 0–2).
  - With `fsum`: 1 distinct null value, so `null_degenerate` is True.
  - With `np.mean`: 3 distinct values (spread 1.7347e-18), so it is False.
- **T6 noise.** An independent V2: MRR 0.0033421, p99.9 0.0062092, **flagged**.
- **T7 weak signal.** V2 = X + 6·N(0,1): MRR 0.0514480, top-1 0.0190430, p99.9 0.0062382, not flagged.
- **T8 audit masks.** `build_val_masks(MASK_SPECS[s], n, n_draws=2, seed_base=1001)` matches the
  `val_masks_digest` of two separate calls (seed_base 1001 and 1002):

  | slug | n | batches | context shape | digest prefix |
  |---|---|---|---|---|
  | forda | 2048 | 8 | 256 × 15 | `b775172b1ac63b4e` |
  | sc35 | 2048 | 8 | 256 × 32 | `806cf89bdc5cf081` |
  | adult | 2048 | 8 | 256 × 7 | `e148c68fd9b8d78b` |
  | cifar100 | 2048 | 8 | 256 × 6–15 (per batch; union {6,7,8,9,10,13,15} over both draws) | `d6f43ec58d209e45` |
  | wafer | 900 | 4 | 256 × 9; last 132 × 9 | `c31b5ce558599578` |

  The anchor's views keep only 6–15 of its 64 tokens (Task 8 measured {6,7,8,9,10,13,15}), because the multiblock context is the minimum
  over the batch. Its MRR will be low but should beat chance.

**Attentive probe**
- **T9 parameter counts** (queries 4d + LN 2d + MHA 4d²+4d + head 4dC+C):

  | d | C | attentive params | linear-probe params |
  |---|---|---|---|
  | 192 | 2 | 150,914 (768 + 384 + 148,224 + 1,538) | 386 |
  | 128 | 35 | 84,771 | 4,515 |
  | 256 | 35 | 300,579 | 8,995 |
  | 256 | 100 | 367,204 | 25,700 |
  | 192 | 10 | 157,066 | 1,930 |

- **T10 folded vs. reference** (float64; d=64, H=4, Q=4, T=31, B=5; random biases). Forward max |Δ|
  8.9e-16; gradient max |Δ| 2.1e-14; b_k's gradient ≤ 1.3e-15, i.e. 0 in exact arithmetic. The
  production test uses float32 on the CPU with tolerance 1e-5.

**Linear probe, rows and plumbing**
- **T11 `total_steps(n, 100, 1024)`.** 3241 → 400; 84843 → 8300; 900 → 100; 1075 → 200; 45000 → 4400.
- **T12 rows.** 81 per grid cell, 30 per anchor cell, 2,004 in all. With `metric` in the key, both the
  mrr and top1 rows append; with today's key the second raises `DuplicateKeyError`.
- **T13 bitwise fit.** After A2, `fit` on fixed synthetic data (n=3241, d=192, C=2) matches,
  byte-for-byte, a golden state_dict written by the pre-refactor code.
- **T14 sweep.** `probe_seeds=(0,)` returns 1-tuples, never reads test, and its score is
  `max(val_correct[lr][0])/n_val`, ties to the smaller LR.
- **T15 same bytes.** `encode_tokens`' pooled output == `encode_pooled` bitwise on the CPU, for tiny B1,
  B2 and B3.
- **T16 cache.** No `meta.json` → incomplete; a changed weights sha → refused; one NaN row → non-finite
  counts, the majority-class value and `note=nonfinite_features`.
- **T17 Arm R.** On the CPU, with a tiny config, the rand `encoder_sha256` equals a fresh `JepaArm`
  encoder's.

## 7. Compute

**Building Phase 3 costs 0 GPU-h**: every test runs on the CPU. The GPU cost implied for P2–P7 is
charged as `wall_s` to row 13:

| Item | Estimate | VRAM | Basis |
|---|---|---|---|
| Pooled extraction, 296 checkpoints × 3 splits | ≈ 1 h (only R16's b1/cifar100 train+val point is measured) | below the training peak (no grad, batch 512) | prereg:2932 |
| Audit views, 78 runs × 2 × n_med | ≈ 0.05 h | small | prereg:2932 |
| Attentive, folded, fp32, 216 fits | ≈ 1,200 TFLOP = 0.13 h at peak; **≈ 0.2–0.5 h** with streaming | < 0.5 GiB (a 1024 × 64 × 256 fp32 batch is 67 MB) | sizing script |
| Attentive, full form (if G-A6 is rejected) | ≈ 15,400 TFLOP = 1.7 h at peak; ≈ 2.5–5 h | < 1 GiB | sizing script |
| Token streaming, SC35-b3 (worst case) | 5.56 GB × 300 passes ≈ 1.7 TB ≈ 2.5–5 min at 6–12 GB/s pinned | 7 GB host | arithmetic |
| Arm R, 72 eval-only launches | launch overhead × 72: unmeasured, plausibly 0.3–1.2 h | as extraction | — |
| **Row 13 GPU total** | **≈ 1.6–2.8 h** folded (≈ 3.9–7.3 h with the full form); prereg 2.6–4.6 h, 05:843 3.6 h | ≤ 3.3 GiB | — |
| Sweep extraction (C's sweep line, not row 13) | ≈ 0.3 h | as extraction | 02:509 |

**CPU cost.** It is 0 GPU-h under G-A1; with a synchronous `RE_EVAL` it becomes GPU idle time instead.
*Measured* on synthetic features at 8 threads on an idle machine (4-epoch fits × 25):
- **Linear probes:** ≈ 1.56 h for all 2,664 fits. The largest checkpoint, SC35-b3, takes ≈ 71 s for 9
  fits; FordA takes ≈ 2.3 s.
- **kNN:** ≤ 0.23 h, an upper bound at b3 sizes (Jannis-b3 7.4 s, SC35-b3 5.9 s).
- **Audit null:** under 1 s per run; the S-head number is negligible; ≤ 80 s per run in all.

The Phase-2 audit measured 2.33 ms per step for SC (audit-04:868), against 0.51–0.60 ms here, which
would project 6–7 h. Plan on **1.6–7 h** until G3 measures with the pinned threads beside a live
training run.

**Disk.** With GC, ≤ 0.3 GB per run awaiting verification, plus 1–2 MB kept per run. Without GC,
≈ 10.5 GB. Tokens: 0 on disk.

## Appendix: what I read

**Read.** Brief 1–62; phase3-prep README; prereg 1699–1848, 1849–1945 (skimmed), 2029–2075, 2391,
2925–2945; 04 in full (§6.1 P-tables skimmed); 02 258–268, 480–488, 509, 546, 571–576, 635, 644,
1151–1165, 1221; 03 40–50, 984–998; 05 527–561, 820–936, 1014–1015, 1090–1145, 1262–1272; 06 205–245,
400–420, 655–690, 1038–1050, 1208–1230. Phase-2: eval digest (all; §4 433–455); audit-04 480–510,
860–870; closure 679, 944–950, 1013–1025, 1083–1190, 1483–1504; ledger 46, 63, 71, 203, 219; user
review 1–20, 324–352; 99 §7 items 4, 34 (grep). Code: `eval/protocol.py`, `features.py`,
`linear_probe.py`, `snapshots.py` in full; `run.py` 1–120, 225–320, 396–448, 572–600, 844–960,
1063–1160; `queue.py` 360–475, 1305–1330; `plan.py` 150–180; `env.py` 160–175; `budget.py` 1–75;
`loop.py` (`_stop`, outcome, constants); `data.py` 80–300; `jepa.py` 170–205; `supervised.py` 1–80,
277–320; `encoders.py` forward contract; `seeding.py`; `store.py`; `log.py` 238–262; `hashing.py`
53–62; `masks.py` 150–200, 585–610; `p1.py` 170–210, 700–760; `tools/eval_timing.py`; `gpu_log.py`
150–175; `constraints.md`.

**Not read.** 01 beyond the encoder contract; 07 and the paper docs; 04 §6 P-tables in detail; §16.4's
18 items one by one; the Phase-2 plan's R-text except as quoted; test files; `mu/**`.

**Rule slip.** One read-only check of four manifests' `split_counts` used the system `python3`, not
`uv run`. Nothing else was affected.
