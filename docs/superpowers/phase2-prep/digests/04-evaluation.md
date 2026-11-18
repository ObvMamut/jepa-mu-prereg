# Phase-2 digest: the EVALUATION stack (04)

Scope: `eval/features.py`, `eval/linear_probe.py`, `eval/knn.py`, `eval/attentive.py`,
`eval/retrieval_audit.py`; the per-run endpoint emission; per-cell benefit (Δ, d, CIs, hybrid,
resolvability, Δ_fix); the 04 §5 mediator definitions (κ, t, slope windows) and what training
must log for them; the leverage diagnostic; the audit seeds. HEAD 9d034d0.
Read in full: 04 (1–1509); 02 §0, §1.5–§1.7, §4.2, §5–§7.3, §8.2; audit-04 (1–871);
closure-register §3.3 (A37–A53) and §5 (D05, D06, D17, D24) plus their audit sources (audit-04
F-C6 / X11; audit-05-06 items 18, 23, 38 and S17); prereg §5 H4/H5 (1069–1183) and §10
(1699–2107); 05 P1/G2, P2, P7, §5.5, §6, §7; 06 §2, §4, §6.2, §7, §8; 03 §0, §4, §5.3.
Hierarchy (00-PROJECT §6): research/* and the frozen prereg > 0x; 01–04 win on science, 06 on
lifecycle. The prereg §10 copies 04 §1–§5/§7 and is frozen: where they differ, code follows
the prereg text and the difference is listed in §4.

---

## 0. Headline findings (bad news first)

1. **An exactly collapsed representation is NOT flagged by the retrieval audit as frozen.**
   With every embedding identical, "ties broken by index" gives rank(i) = i + 1 for the true
   match *and* for every permuted match, so the null is a point mass equal to the observed
   MRR; "observed MRR **below** the null's 99.9th percentile" (04:211; prereg:1774) is false.
   Verified on synthetic data (scratchpad `phase2/audit_collapse_check.py`, n = 256, B = 200):
   exact collapse obs = p99.9 = 0.023923 → not flagged; pure noise → flagged; healthy → not
   flagged. The flag is interpretation-only, so no verdict moves. **Needs the user** (§4 G1).
2. **Three audit details are unpinned and change the audit's numbers**: B2/B3 pooling under
   mask-fill (all T positions or visible only), the multiblock draw granularity for the anchor
   (one collated batch of 2,048 vs 8 × 256), and n for the 900/1,075-row alternates (§4 G2–G4).
3. **Attentive-probe internals are underspecified** (q/out projections, LN affine), so the
   parameter count the prereg says is "reported" is not yet a single number (§4 G9).
4. **Mediator summaries have no rule for a run that diverges before epoch 5** (no t = 5
   snapshot) or for RankMe of an all-zero spectrum (§4 G6–G7). G2 reads these quantities.
5. **G2/P1 needs only a small slice of this stack** (§6): the 04 §5 mediator functions
   (G2's pass statistic reads them) and, for 06 §7.2's pre-phase smoke test, `features.py`
   + one `linear_probe` fit. kNN, attentive, retrieval, benefit are P2+.
6. 05's `results.csv` schema cannot store the auditable LR selection and has an undefined
   metric (`balanced_acc`) and a dedupe key without `metric` (D04/D05; §3).

---

## 1. Module-by-module requirements

### 1.0 `eval/protocol.py` — frozen constants in one place (PROPOSED)

One constants module so no value is restated in five files. Every value below is frozen.

| Name | Value | Ref |
|---|---|---|
| `LAYER` | `"enc_final_meanpool"` | 05:990 "`enc_final_meanpool` (fixed, pre-registered)" |
| `PROBE_LRS` | `(3e-4, 1e-3, 3e-3)` | 04:125; prereg:1734 "never touches this probe grid (A41)" |
| `PROBE_EPOCHS`, `PROBE_BATCH` | 100, 1024 | 04:124 "AdamW, weight decay 0, cosine decay to 0, 100 epochs, batch 1024" |
| `PROBE_SEEDS` | `(0, 1, 2)` | 04:129; 05:1020 "Probe fits: {0, 1, 2}" |
| `BN_MOMENTUM` | 0.1 | 04:127 "eval mode (running stats, momentum 0.1)" |
| `KNN_KS`, `KNN_TAU` | `(10, 20, 200)`, 0.07 | 04:157–158 |
| `AUDIT_MASK_SEEDS` | `(1001, 1002)` | 04:206 "mask seeds 1001/1002, frozen" |
| `AUDIT_N_PERM`, `AUDIT_PCTL` | 1000, 99.9 | 04:210–211 |
| `ATT_QUERIES`, `ATT_HEADS`, `ATT_QUERY_STD` | 4, 4, 0.02 | 04:177–179 "4 learned queries (init N(0, 0.02)) with 4 heads at width d_fam" |
| `KAPPA`, `T_EPOCH` | 1, 5 | 04:312 "κ = 1, at the pinned early horizon t = end of epoch 5" |
| `KAPPA_SEC`, `T_EPOCH_SEC` | 2, 2 | 04:312 "pre-listed secondaries (κ = 2; t = epoch 2) reported, never promoted" |
| `SLOPE_WINDOW`, `E1_WINDOW` | (0, 5), (0, 1) epochs | 04:313–314 |
| `ROOT`, `ANALYSIS_TAG` | 20261118, 900 | 04:737 `SeedSequence([20261118, 900, analysis_id])` |
| `B`, `B_H3` | 10_000, 2_000 | 04:763–764 |
| `HEDGES_M`, `J6` | 6, 0.8686 | 04:256–258 (exact gamma form; measured 0.8686267) |
| `ANALYSIS_ID` | 1 cell bootstrap … 8 audit null, 9 anchor-OK | 04:741–751 (table) |

### 1.1 `eval/features.py` — the frozen-feature cache at the pre-registered layer

**Pins (verbatim).**
- Layer: "every endpoint and every mediator instrument reads the encoder's **terminal feature
  map** — the output of the final encoder block, after the encoder's final normalization layer
  — and the vector endpoints (linear probe, kNN, retrieval audit, SVD snapshots) use that map
  **mean-pooled over the token/position axis**" (04:72–76). Per family: "B1 ViT-class → final
  block output after the final LayerNorm, mean over tokens; B2 conv/TCN → last stage's feature
  map, global average pool over positions; B3 mixer → final block output, mean over tokens. The
  attentive-probe secondary (§3.2) consumes the same layer's **un-pooled** token set" (04:76–80).
- Which checkpoints: "the **primary (plateau-stopped) checkpoint** of every run and, for seed 0,
  the fixed-horizon H_fix checkpoint … encoder in eval mode, float32, over train/val/test splits
  … cached to disk, and consumed by all endpoints — so every endpoint sees byte-identical
  features" (04:92–97; prereg:1716–1718).
- Encoder: "Every endpoint reads the **online** encoder … No endpoint reads the teacher"
  (04:99–103; prereg:1720–1725).
- Precision: "Feature extraction, snapshots and the retrieval audit run in **fp32 without
  autocast** … `allow_tf32 = False` … at process start" (02:522–526; prereg:2058–2061).
- "Features are extracted once per checkpoint (fp32, full unmasked sequence) and cached to disk;
  probes and kNN run off the cache, so eval never re-runs encoders" (02:452–453).
- Arm R: "evaluated in eval mode at init, with BN running stats at their init values and no
  recalibration. **The anchor has no Arm R**" (04:191–193). R "reuses Arm P's init stream"
  (02:562). Arm S: "Arm S's supervised head is discarded at eval and a probe is refit on its
  frozen trunk" (02:58–60).
- Sweep (Q4, P2+): "At each sweep point's truncation checkpoint, extract features from the online
  encoder and fit the endpoint probe … with probe seed 0 only" (02:394). Sweep extraction reads
  **train and val only** (03:43–47 leak rules: test "touched once").

**Facts from the code.** `Encoder.forward(values, visible_idx=None)` returns token latents
`(B, T_out, d_fam)`, "not the mean-pooled readout: the probe and Arm S pool them"
(encoders.py:48, 291–306). B1/B3 end in `self.norm` (encoders.py:187–192, 267–272); B2 has "no
final norm: 01 §4.5 specifies none" (encoders.py:39) and its forward reshapes back to
`(B, T, d)` (encoders.py:240), so mean over axis 1 *is* the global average pool. No family has a
BatchNorm (B2 uses GroupNorm, encoders.py:200), so eval mode is a no-op today but stays pinned.
d_fam = 192 / 128 / 256 (configs/backbones/b1–b3.yaml:17/11/11).

**API (all PROPOSED).**
```python
CheckpointKind = Literal["primary", "hfix", "init", "sweep"]   # 05:991 has primary|hfix only
@torch.no_grad()
def encode_tokens(encoder: nn.Module, values: np.ndarray, *, device: torch.device,
                  batch_size: int = 512, visible_idx: np.ndarray | None = None
                  ) -> Iterator[torch.Tensor]          # fp32 (b, T_out, d_fam) per batch
def encode_pooled(encoder, values, *, device, batch_size=512, visible_idx=None) -> np.ndarray
    # (n, d_fam) float32, C-order: z.mean(dim=1) on device, fp32, no autocast
def split_tokens(pool_slug: str, data_slug: str, split: Split, data_root: Path
                 ) -> tuple[np.ndarray, np.ndarray]    # values (n, T, D_max) float32, y int64
def extract(encoder, *, run_id: str, checkpoint: CheckpointKind, pool_slug: str, data_slug: str,
            data_root: Path, out_dir: Path, splits: tuple[Split, ...] = ("train","val","test"),
            unpooled: bool = False, device: torch.device) -> FeatureCacheMeta
def load_features(cache_dir: Path, split: Split, *, unpooled: bool = False, mmap: bool = False
                  ) -> tuple[np.ndarray, np.ndarray]   # sha256-checked against meta.json
@dataclass(frozen=True)
class FeatureCacheMeta: run_id: str; checkpoint: str; encoder_sha256: str; d_fam: int
    n_tokens: int; prep_version: str; files: Mapping[str, str]   # rel path -> sha256
    batch_size: int; device: str; torch_version: str
def encoder_sha256(encoder: nn.Module) -> str        # canonical: sorted state_dict, fp32 bytes
```
Algorithm (pinned parts only): `encoder.eval()`; `torch.autocast` disabled; per batch
`values → float32 tensor → encoder(values, visible_idx) → .float()`; pooled = `mean(dim=1)`
in fp32 on device; one forward writes both pooled and (if `unpooled`) token caches, so the
attentive and linear probes read the same forward. `split_tokens` = `registry.load_arrays`
(hash-checked) → `tokenize(spec_for(pool_slug, manifest), x or (x, cat))` → `.values.astype(float32)`.
Un-pooled caches only for "**Arm P's** seed-0 primary checkpoint of each of the 24 grid cells"
(04:176–177). Extraction batch size is not pinned anywhere (audit F-A9 proposed 512): pin 512.

### 1.2 `eval/linear_probe.py` — +BN head, LR grid, probe seeds

**Pins (verbatim, prereg §10.2 = 04 §2).**
- "`BatchNorm1d(d, affine=False)` → `Linear(d, C)`; no dropout, no hidden layer" (prereg:1731).
- "AdamW, weight decay 0, cosine decay to 0, 100 epochs, batch 1024" (prereg:1733); "100
  epochs, no early stopping, no augmentation" (02:447).
- "each (run, checkpoint) gets **9 fits** (3 LRs × 3 probe seeds). The LR is chosen by the mean
  over the 3 probe seeds of val top-1 at epoch 100; ties go to the smaller LR. The endpoint is the
  mean over the 3 seeds of test top-1 at the chosen LR (A38)" (prereg:1735).
- "`drop_last=False`; a reshuffle every epoch from the probe seed's generator; cosine stepped per
  step to 0 with no warmup; BN in train mode while fitting and in eval mode (running stats,
  momentum 0.1) at val and test (A38)" (prereg:1736).
- "linear probes and kNN on **CPU** in float32, with a thread count fixed at G3 and recorded in
  the environment fingerprint" (prereg:1737).
- "cross-entropy; **top-1 test accuracy**, evaluated once, at the end" (prereg:1738).
- Data: "train split (excl. the §1.5 val holdout) for fitting; val for the LR-grid pick; test
  split touched once" (02:448). Seeds: stream 3 "probe (with the probe-seed index appended)"
  of `SeedSequence([20261118, cell_id, arm_id, seed_index, stream_id])` (02:554–558).
- Sweep winner (P2+): "the sweep LR with the highest val top-1, and ties go to the lower LR"
  (02:394) — the val top-1 is that of the probe's own selected LR (probe seed 0 only).

**API (PROPOSED).**
```python
class LinearProbe(nn.Module):  # BatchNorm1d(d, affine=False) -> Linear(d, C)
def probe_rngs(cell_pos: int, arm_id: int, seed_index: int, probe_seed: int
               ) -> tuple[torch.Generator, np.random.Generator]   # from stream 3 key
def fit(z_tr: np.ndarray, y_tr: np.ndarray, n_classes: int, lr: float, rngs, *,
        make_head: Callable[[], nn.Module] = ...) -> nn.Module
def correct(head: nn.Module, z: np.ndarray, y: np.ndarray) -> int   # BN eval mode
def select_lr(val_correct: Mapping[float, Sequence[int]]) -> float
@dataclass(frozen=True)
class ProbeEndpoint: chosen_lr: float; val_correct: Mapping[float, tuple[int, int, int]]
    n_val: int; test_correct: tuple[int, int, int]; n_test: int
    @property acc_run -> float   # mean over seeds of test top-1, in percent
def run_protocol(feats: SplitFeatures, n_classes: int, key: ProbeKey, *, make_head=LinearProbe
                 ) -> ProbeEndpoint
```
Pseudo-code (spec-fixed parts + PROPOSED pins marked P):
```
for probe_seed in (0,1,2):
  for lr in PROBE_LRS:
    g_init, rng_order = probe_rngs(key, probe_seed)        # P: re-created per fit, so the 3 LRs
    head = make_head(); init head params from g_init         #    share init + data order
    opt = AdamW(head.parameters(), lr, betas=(0.9,0.999), eps=1e-8, weight_decay=0.0)  # P: wd
    K = 100 * ceil(n_tr / 1024); k = 0                       #    must be explicit (torch default 0.01)
    for epoch in range(100):
      perm = rng_order.permutation(n_tr)                     # reshuffle every epoch
      for batch in chunks(perm, 1024):                       # drop_last=False
        set lr_k = lr * 0.5 * (1 + cos(pi * k / K)); step; k += 1   # P: formula
    val_correct[lr][probe_seed] = correct(head.eval(), z_va, y_va)
    keep head state
chosen = argmax_lr sum_seeds val_correct[lr]  (exact int compare; ties -> smaller lr)    # P
test_correct[s] = correct(head[chosen][s], z_te, y_te) for s in 0..2   # P: test read only here
```
n = 900 (three TS alternates, 03:919) gives K = 100 steps with `drop_last=False` (audit A10: with
`drop_last=True` it would be 0).

### 1.3 `eval/knn.py`

**Pins.** "Cosine similarity on L2-normalized cached features; gallery = the train split minus
val, queries = test split; k ∈ {10, 20, 200}; similarity-weighted vote with temperature 0.07
(pinned). The vote weights are exp(s/τ) … Each class scores the sum of its neighbours' weights,
and ties go to the smallest class index. kNN is computed on every probed checkpoint of every arm.
No training, no seeds" (04:156–161; prereg:1749–1754). "'Ranks only' means it feeds only the
within-domain Spearman of a kNN-based benefit column, which is secondary" (04:163–164). CPU,
float32 (A37).
```python
def knn_correct(z_gal: np.ndarray, y_gal: np.ndarray, z_q: np.ndarray, y_q: np.ndarray,
                n_classes: int, *, ks=KNN_KS, tau=KNN_TAU, chunk: int = 1024
                ) -> dict[int, int]          # PROPOSED; one top-200 search serves all k
```
"train split minus val" = `train.npz` as stored (val is its own file, 03:910–913). Neighbour
ties at the k-th position are not pinned (§4 G8): PROPOSED stable order by (−s, gallery index).

### 1.4 `eval/attentive.py`

**Pins.** "It runs on **Arm P's** seed-0 primary checkpoint of each of the 24 grid cells. The
block is LN on keys and values, then cross-attention from 4 learned queries (init N(0, 0.02))
with 4 heads at width d_fam. There is no MLP and no residual. The concatenated query outputs go
through BN(affine = False), then Linear. It uses the §2 recipe (3 LRs × 3 seeds) and runs on the
GPU. *Cost:* ≈ 1.5–3.5 GPU-h (estimate)" (04:176–181). "reported as the domain-mean of
(attentive − linear) test accuracy … parameter count reported alongside" (04:169–172); "Context
only; never an input to H1–H5" (prereg:1761). Un-pooled caches "stream from host RAM"
(audit-04:513–516; SC B3 train ≈ 84,843 × 64 × 256 × 4 B = 5.56 GB).
```python
class AttentiveHead(nn.Module):   # LN(d) -> MHA(4 queries (4,d), K=V=LN(tokens), 4 heads)
    # -> concat (4·d) -> BatchNorm1d(4·d, affine=False) -> Linear(4·d, C)
def run_protocol(tokens: SplitTokens, n_classes, key, *, device) -> ProbeEndpoint  # reuses §1.2
def n_params(d_fam: int, n_classes: int) -> int
```
Reuses `linear_probe.run_protocol` with `make_head=AttentiveHead` on the GPU (same 9 fits, same
selection, own chosen LR). Unpinned internals: §4 G9.

### 1.5 `eval/retrieval_audit.py`

**Pins (verbatim, 04:198–220 = prereg:1767–1778).** "run on the **primary checkpoint** of every
Arm P run and the anchor … read with the **online** encoder"; "Take the cell's 2,048-sample
`medprobe` set … Embed each sample twice under two independently drawn masks from the cell's
pinned mask distribution (mask seeds 1001/1002, frozen, drawn through the cell's own sampler),
mean-pooled terminal features, L2-normalized"; "for each view-1 embedding, rank all 2,048 view-2
embeddings by cosine, ties broken by index; record top-1 accuracy and MRR"; "Null: 1,000 random
permutations of the correspondence → permutation distribution of MRR. **Degenerate flag:**
observed MRR below the null's 99.9th percentile"; "nothing is expressed in bits"; "A flagged
cell is **not excluded** from any analysis." Null RNG: analysis 8, key
`[20261118, 900, 8, cell_position, seed_index]` (04:755–756). Percentile
`np.percentile(…, method="linear")` (04:763).
```python
def draw_views(pool_slug: str, n: int) -> tuple[MaskDraw, MaskDraw]   # default_rng(1001/1002)
def embed_view(encoder, values, context: np.ndarray, *, device) -> np.ndarray  # (n, d) fp32
def ranks(sim: np.ndarray, match: np.ndarray) -> np.ndarray
    # rank_i = 1 + #{j: s_ij > s_i,m} + #{j < m: s_ij == s_i,m}, m = match[i]
@dataclass(frozen=True)
class AuditResult: n: int; mrr: float; top1: float; null_p999: float; null_mean: float
    flagged: bool          # mrr < null_p999 (strict, as frozen)
def run_audit(encoder, *, pool_slug, data_slug, data_root, cell_position, seed_index, device
              ) -> AuditResult
```
`visible_idx` per row = `np.flatnonzero(context[i])` (sorted). Per-sample kinds have a constant
visible count per spec (ts_span `masked_steps`, spec_block non-overlapping blocks, tab_subset
`n_masked`; masks.py:228–281); multiblock crops to the batch minimum (masks.py:184–199), so B1
forwards must be batched per draw call. Similarity: PROPOSED float64 on CPU from the fp32
features. Unpinned: §4 G1–G4.

### 1.6 Mediator definitions (04 §5) — code owner `mediators/snapshots.py` (06:184–185)

These are 04's definitions; the training digest owns the snapshot loop. Pure numpy, float64.

| Quantity | Definition, verbatim | Ref |
|---|---|---|
| RankMe | "**exp**(−Σ p_i log p_i), with p_i = s_i/Σ s_j over all min(2048, d_fam) singular values of the 2,048 × d embedding matrix; 0·log 0 = 0 and no ε is added …; **not** normalized by d_fam" | 04:309; prereg:1830–1832 |
| Centred twin | "same, after subtracting the column mean"; "H4's trajectory summary pre-commits to the **centred** variant" | 04:310 |
| Realized unstable count | "#{i : s_i(t) > κ·s_i(0)} on the centred spectrum, κ = 1, at … t = end of epoch 5. The count is strict (>), and i indexes the descending-sorted singular values at both times. The per-cell value is the mean over the 3 seeds, a float" | 04:312 |
| Early-rank slope (L1/L2) | "OLS slope of centred RankMe over all snapshots in epochs 0–5, per run; per-cell value = mean over the cell's 3 pretrain seeds"; "(21 points: step 0 + 20 quarter-epoch snapshots)" | 04:313; 02:512 |
| One-epoch diagnostic (C6) | "OLS slope of centred RankMe over the epoch-0→1 snapshots (5 points: 0, ¼, ½, ¾, 1) per run" | 04:314; prereg:1843–1844 |
| Cadence | "at step 0, **every ¼ epoch for epochs 1–5**, every 5 epochs after that, at the primary (plateau) checkpoint and at the final step. Quarter-epoch snapshot k (k = 1…20) is taken at step round_half_up(k · spe/4) … later ones at every 5th epoch boundary; the x-axis is step/spe. When spe < 4 …, duplicate steps collapse to one snapshot, and the slope uses the distinct points, with their count logged" | prereg:1822–1827; 02:492–499 |
| Two-sidedness | "no analysis anywhere treats higher rank as better per se" | 04:311 |
```python
def rankme(s: np.ndarray) -> float                     # s descending float64
def spectra(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]  # (uncentred, centred) svdvals f64
def realized_unstable_count(s_c_t: np.ndarray, s_c_0: np.ndarray, kappa: float = 1.0) -> int
def snapshot_steps(spe: int, last_step: int) -> list[int]     # 0, rhu(Fraction(k*spe,4)), 5j*spe
def window_slope(x: np.ndarray, y: np.ndarray, lo: float, hi: float) -> float  # distinct steps
```
PROPOSED pins: steps via `round_half_up(Fraction(k*spe, 4))` (numeric.py:6 docstring: "pass a
`Fraction` for computed quantities"); windows are closed, `lo ≤ step/spe ≤ hi`, over **distinct
steps** (a primary at e\* ≤ 5 lands on step 4e\*·spe/4 = e\*·spe, a quarter step); OLS closed form
Σ(x − x̄)(y − ȳ)/Σ(x − x̄)² in float64 with `math.fsum` (mirrors C2's pin, 04:367–370);
t = 5 is the snapshot at step 5·spe (k = 20, = j = 1 of the 5-epoch grid); t = 2 is k = 8
(step 2·spe exactly). G2 reads exactly these: "`-muhi`'s early-rank slope (epochs 0–5) is greater
than `-mulo`'s, **and** `-muhi`'s realized unstable count at epoch 5 is greater than `-mulo`'s"
(05:464–467); pair `muhi = cifar100pis0010` (g = 5), `mulo = cifar100pis0020` (g = 10)
(prereg/mu-v1/smoke_pair.json).

**What each Arm P run must log so 04's analyses can run (the training digest must match):**
1. `mediators.jsonl`, one object per **distinct step**: `step`, `epoch_frac` = step/spe (float),
   `roles` ⊂ {init, quarter, every5, primary, final}, full **uncentred and centred** singular-value
   vectors (float64, descending, length min(n_medprobe, d_fam)), `rankme`, `rankme_c`, `n_rows`,
   `probe_set_hash` (sha256 of medprobe.json), `encoder = "online"` (02:500–504: "**The full
   singular-value vectors are logged**"; 06:357–358 lists one vector — it must be both).
2. Run-level: `spe`, `cell_id`, `seed_index`, `e_star`, `final_step`, `stopped_by`, the count of
   distinct points used in each slope window (02:499 "with their count logged").
3. Arm P only, anchor included; NaN for sup/rand (05:1001–1004). The anchor needs per-run
   early-rank slopes for "Anchor OK … both anchor cells' early-rank-slope CIs lie above 0"
   (04:1092–1094; analysis 9, prereg:1096–1098).
4. C6 must stay per run: H5 recomputes it "inside each replicate from the same resampled P seeds
   as d" (04:1103–1104), and L1/L2 resample datasets and seeds (analysis 5).

### 1.7 Per-run emission (what a finished run writes)

Per probed checkpoint (P primary ×3, P hfix seed 0, S ×5, R ×3; anchor P ×3 + hfix): linear
`ProbeEndpoint` (9 val counts, chosen LR, 3 test counts), kNN correct counts for k = 10/20/200;
Arm P primaries (grid + anchor): `AuditResult`; Arm P seed-0 grid primaries: attentive
`ProbeEndpoint` + `n_params`; Arm S: its own head's test accuracy, "logged as a secondary sanity
number only" (05:767–768). Mediator columns are denormalized onto rows (05:1001–1004). 05 §6.1:
"Derived quantities — benefit Δ, effect size d, Spearman ρ … are **never stored in
results.csv**" (05:963–964). Counts: "**2,664 linear fits** (296 probed checkpoints × 9: 72 Arm P
primaries, 24 H_fix, 6 anchor primaries, 2 anchor H_fix, 120 Arm S, 72 Arm R) plus 216 attentive
fits" (prereg:1741). After a tabular drop: 260 checkpoints, 2,340 + 189 fits (derived).

### 1.8 Per-cell benefit and the analysis-side pieces (PROPOSED `analysis/benefit.py`; 06:194–196 puts the bootstrap in `analysis/stats.py`)

**Pins (prereg §10.4 = 04 §4).**
- "acc(r) = the mean over its 3 probe seeds of run r's top-1 test accuracy"; "Δ_cell = mean over
  the 3 Arm P seeds of acc − mean over the 5 Arm S seeds of acc (percentage points). No seed is
  ever dropped" (prereg:1782–1784).
- "d_cell = Δ_cell / s_pooled, with s_pooled = sqrt(((n_P − 1)·s_P² + (n_S − 1)·s_S²) /
  (n_P + n_S − 2)), n_P = 3, n_S = 5"; Hedges "J(m) = Γ(m/2) / (√(m/2) · Γ((m − 1)/2)) and
  m = 6, so **J = 0.8686**" as a sensitivity column (prereg:1785–1789). s_P, s_S = SDs "of per-run
  accuracies across training seeds" (04:250).
- CI: "two-stage cluster bootstrap, B = 10,000 (resample training seeds per arm, then each
  resampled run's probe seeds), percentile 95% CIs for Δ and d" (prereg:1790–1792).
- Hybrid: "per arm, the variance of the bootstrap arm means is rescaled by n/(n − 1) …, and
  SE(Δ̂) is the square root of the two rescaled variances' sum"; "Δ̂ ± t₀.₉₇₅,df · SE, with df
  from Welch–Satterthwaite on the per-run means: df = (s_P²/n_P + s_S²/n_S)² / [(s_P²/n_P)²/(n_P −
  1) + (s_S²/n_S)²/(n_S − 1)]"; resolvable "iff its 95% **hybrid interval** for Δ excludes 0,
  strictly"; columns `delta_se`, `delta_df`, `delta_hybrid_lo`, `delta_hybrid_hi` of
  `results/benefit.csv` (prereg:1793–1803).
- "A cell without a complete seed set at analysis time … is **not resolvable** and stays in the
  24 (or 21) denominator" (prereg:1813–1815).
- Δ_fix = "(Arm P seed 0 at H_fix) − (the mean of the 5 Arm S primaries), a point estimate with
  no seed CI" (prereg:1740).
- Analysis 1 key: `[20261118, 900, 1, cell_position]` (04:753–754). "In a nested replicate, a
  dataset drawn twice gets independent seed resamples. **Every CI is conditional on the fixed
  test sets**" (04:765–766).
- Leverage (report-only): "each ρ_dom is also reported as its leave-one-dataset-out range
  (min/max over dropping each dataset's backbone triplet). This never enters any pass/fail
  decision … In a 2-dataset domain (audio) … values in {−1, −½, ½, 1} (when no ties occur). It
  is reported, not interpreted" (04:841–849; prereg:1896–1901). Draws nothing (04:761–762).
- Attentive delta per domain = mean over the domain's cells of acc_att(P s0) − acc_lin(P s0);
  Arm R floor "Reported per cell next to Arms P and S" (04:189).
- `benefit.csv` must also carry "all endpoint variants (LP primary, kNN ranks, attentive delta,
  Arm R floor, fixed-horizon sensitivity with the point estimate `delta_fix`)" (04:1210–1213).
```python
@dataclass(frozen=True)
class CellBenefit: cell_id: str; n_p: int; n_s: int; delta: float; d: float; d_hedges: float
    delta_ci: tuple[float, float]; d_ci: tuple[float, float]; delta_se: float; delta_df: float
    delta_hybrid_lo: float; delta_hybrid_hi: float; resolvable: bool
    var_delta_boot: float; var_d_boot: float        # for H3's v̂ (§4 G14)
def run_acc(test_correct: Sequence[int], n_test: int) -> float          # percent
def hedges_j(m: int) -> float                                           # lgamma form
def welch_df(s_p: float, s_s: float, n_p: int, n_s: int) -> float
def cell_benefit(acc_p: np.ndarray, acc_s: np.ndarray, cell_position: int, *, b: int = 10_000
                 ) -> CellBenefit   # acc_* shape (n_runs, 3) in percent
def delta_fix(acc_p0_hfix: float, acc_s: np.ndarray) -> float
def loo_dataset_range(mu: Sequence[float], d: Sequence[float], dataset: Sequence[str]
                      ) -> tuple[float, float, dict[str, float | None]]
def anchor_ok_ci(slopes: Sequence[float], cell_position: int, *, b=10_000) -> tuple[float, float]
```
Bootstrap replicate order (PROPOSED, §4 G13): per replicate b = 0…B−1, draw P run indices
`integers(0,3,3)`, then P probe indices `integers(0,3,(3,3))` (one independent resample per drawn
copy), then S run `integers(0,5,5)`, then S probe `integers(0,3,(5,3))`; bootstrap variances
ddof = 1 (as the closure register's calibration script did, `closure/resolvability.py`).

---

## 2. Tests the spec implies

| Test | Assertion (values) | Source |
|---|---|---|
| `test_probe_head_shape` | BN has 0 params, `affine=False`, momentum 0.1, eps 1e-5; head params = d·C + C | 04:121, 127 |
| `test_probe_known_answers` | linearly separable synthetic features → val/test top-1 ≥ 0.99; random labels → |acc − 1/C| within a binomial 3σ band | 06:526 |
| `test_probe_frozen_means_frozen` | feature-cache sha256 and encoder state sha256 identical before/after `run_protocol`; only head (+BN buffers) change | 06:525 |
| `test_probe_step_count` | n = 900 → K = 100 optimizer steps (not 0); n = 3,241 → 400; n = 84,843 → 8,300 | 04:127; audit-04:116, 868–869 |
| `test_probe_cosine` | lr at step 0 = base; strictly decreasing; lr after the last step = 0; no warmup | 04:127 |
| `test_probe_adamw_wd_zero` | optimizer param groups all have `weight_decay == 0.0` (torch default is 0.01, checked) | 04:124 |
| `test_lr_tie_goes_smaller` | equal summed val counts at 1e-3 and 3e-3 → 1e-3; selection uses the 3-seed mean at epoch 100, not per-seed best | prereg:1735 |
| `test_lrs_share_init_and_order` | for one probe seed, the 3 LR fits start from identical head weights and see identical per-epoch permutations | 04:127 ("the probe seed's generator") |
| `test_test_split_read_once` | test features are read only for the 3 chosen-LR heads (spy on `correct`) | 03:43–47; prereg:1738 |
| `test_probe_cpu_deterministic` | two runs with fixed threads → identical counts and head bytes | prereg:1737 |
| `test_probe_grid_not_cut` | `PROBE_LRS == (3e-4, 1e-3, 3e-3)` whatever the sweep grid config says | prereg:1734 (A41) |
| `test_knn_vote_hand_example` | 3-gallery example: weights exp(s/0.07), class sums, tie → smallest class | 04:159–160 |
| `test_knn_one_search_all_k` | k = 10/20/200 from one top-200 search equals three separate searches | 04:157 |
| `test_knn_gallery_train_only` | gallery rows = train.npz rows; val never enters | 04:156 |
| `test_features_pool_is_mean` | pooled == encoder(values).mean(1) for b1/b2/b3 on fixtures; B2 shape (B, T, 128) | 04:76–79; encoders.py:240 |
| `test_features_fp32_no_autocast` | cache dtype float32; extraction inside an enclosing bf16 autocast still yields fp32 bit-identical to outside | 02:522–524 |
| `test_features_cache_roundtrip` | write → `load_features` byte-identical; tampered file → IntegrityError | 04:96–97 |
| `test_features_split_counts` | rows == manifest `split_counts`; sweep caches have no test file | 03:43–47 |
| `test_arm_r_matches_p_init` | Arm R seed k encoder state sha256 == Arm P seed k step-0 encoder sha256 | 02:562 |
| `test_audit_masks_pinned` | views = `masks.sample(MASK_SPECS[slug], default_rng(1001/1002), n)`, regression-hashed | 04:206 |
| `test_audit_rank_ties_by_index` | constant similarity row → rank(m) = m + 1 | 04:209 |
| `test_audit_identity_views` | z1 = z2 healthy → MRR = top1 = 1.0, not flagged | 04:209–211 |
| `test_audit_noise_flagged` | independent noise views → flagged | 04:211 |
| `test_audit_exact_collapse` | records the frozen behaviour: identical embeddings → `flagged is False`, `null_p999 == mrr` (see §4 G1) | 04:211 |
| `test_audit_null_key` | null uses `SeedSequence([20261118, 900, 8, cell_pos, seed_index])`, 1,000 permutations, `method="linear"` | 04:755–756, 763 |
| `test_rankme_reference` | flat spectrum of r ones → RankMe = r; one nonzero → 1; zeros contribute 0; no ε | 04:309 |
| `test_rankme_centred_differs` | constructed matrix where the mean direction dominates: uncentred < centred | 06:531 |
| `test_realized_count_strict` | s_t == s_0 elementwise → 0 (strict >); κ = 2 variant | 04:312 |
| `test_snapshot_steps` | spe = 12 → quarter steps 3k; spe = 3 → 15 distinct quarter steps in (0,5], 4 points in [0,1]; spe = 175 → k=1 at 44 | 02:496–499; numeric.py |
| `test_slope_distinct_steps` | a primary at e\* = 3 adds no 22nd point to the 0–5 window | 02:512 |
| `test_hedges_j` | `hedges_j(6) == 0.868627 ± 1e-6`; approximation 0.869565 differs | prereg:1788 |
| `test_welch_df_formula` | hand example vs the closed form | prereg:1799–1800 |
| `test_hybrid_strict` | interval with lo == 0 → not resolvable | prereg:1794 |
| `test_cell_bootstrap_reproducible` | same inputs + cell_position → identical CIs; key `[20261118, 900, 1, pos]` | 04:753 |
| `test_cell_missing_seed` | n_P = 2 → `resolvable is False` | prereg:1813–1815 |
| `test_delta_fix` | point estimate, no CI fields | prereg:1740 |
| `test_loo_audio_values` | 2-dataset domain → each value in {−1, −½, ½, 1} without ties | 04:847–849 |
| `test_eval_imports_not_frozen` | no `eval/` module imports `jepa_mu.mu.predict`; `verify --hash-only` still passes | brief; 06:208–214 |

---

## 3. Class-D items in this area

| Item | Audit source (verbatim) | RECOMMENDED rule | Why (one line) | User? |
|---|---|---|---|---|
| **D05** deliverable names/schema (before P2) | F-C6: "align 04 §7.8 with 05 §6. Add `probe_lr` and the per-LR mean val accuracy (or one `linear_val` row per LR), and define or drop `balanced_acc`" (audit-04:753–755); X11: "05:742 `results/results.csv`; 05:755–795 schema has no LR column, and adds `balanced_acc`" (audit-04:461) | `results/results.csv` stays the single raw, append-only store. Add column `probe_lr` (float; empty for kNN/retrieval) and metric `val_top1_acc`: 9 val rows + 3 test rows per probed checkpoint (attentive likewise). Drop `balanced_acc` (defined nowhere in 04/prereg). `grid.csv`, `benefit.csv`, `predictors.csv`, `mediators/`, `scorecard.md` are generated by `analysis/` from raw rows; `benefit.csv`'s 4 hybrid columns keep the prereg names (prereg:1801–1802). Dedupe key gains `probe_lr` (and `metric`, D04) | makes the frozen LR-selection rule re-checkable from raw data, and only `benefit.csv`'s columns are prereg text | No |
| **D06** eval idempotency, torn tail (before P1) | item 23: "An eval that crashes after writing some of its rows can never finish … stage rows in `runs/{id}/rows.csv`; append them under the lock with skip-if-identical; on startup, truncate a last line that has no trailing newline" (audit-05-06:492–497) | Adopt item 23, plus: "identical" compares every column except `timestamp_utc`; each endpoint's staged rows are written atomically (tmp + rename) only after all its fits finish, and a restart **reuses** staged rows and recomputes only missing endpoints (the GPU attentive probe is not guaranteed bitwise-repeatable under `warn_only`, 02:538, so recomputing it would trip the duplicate-key error) | crash-safe without weakening "second write is an error" | No |
| **D17** feature cache layout (before P2) | item 38: "Pin the format (float32, 04:246), the path, eviction (06:598–601) and the memory bound (SC train is 84,843 × D)" (audit-05-06:560–561) | `runs/{run_id}/features/{checkpoint}/{split}.npy` float32 C-order `(n, d_fam)` via `np.save`; `{split}_y.npy` int64; `{split}_tokens.npy` `(n, T, d_fam)` via `np.lib.format.open_memmap` only for P seed-0 grid primaries; `meta.json` = `canonical_json(FeatureCacheMeta)` with sha256 of every file. Bounds: pooled ≤ 86.9 MB/split (SC, d = 256); un-pooled SC B3 train 5.56 GB host RAM/memmap, never on the GPU beyond one batch. Eviction per 06:634–636 (after rows verified); un-pooled first, right after attentive rows verify | byte-identical reuse with a hash trail; fits 31 GB RAM / 60 GB disk | No |
| **D24** completeness expected-rows (before P2) | S17: "needs an expected-rows function: for each run, which endpoint × metric × probe seed × checkpoint rows must exist. None is defined" (audit-05-06:310); item 18: "an expected-rows function `expected_rows(run)` lives in `runner/`" (:461) | `expected_rows(run) -> frozenset[DedupeKey]` generated from §1.7: per probed checkpoint 3 `linear/top1_acc` + 9 `linear/val_top1_acc` + `knn10/20/200`; P primaries +2 `retrieval` (`mrr`, `top1_acc`); P seed-0 grid primary +12 `attentive`; hfix only for seed 0 of P. Test rows (no val): 81 per grid cell, 30 per anchor cell, 2,004 in all; test: linear test rows = 888 = 2,664 / 3 | derived mechanically from the frozen endpoint list | No |

---

## 4. Conflicts and gaps (open at HEAD)

A-items for 04 (A37–A53) are **all applied at HEAD**: A37 04:131; A38 04:126–127, 130 (also
02:450, 05:95); A39 04:736–769 (string tag → int 900, noted at 04:1478–1480); A40 04:814–817;
A41 04:62–63; A42 04:156–164; A43 04:200–214, 04:315, 05:808, 05:892, 02:514, ED gloss 672–673;
A44 04:176–183; A45 04:191–194; A46 04:255–258; A47 04:309; A48 04:312; A49 04:1177–1180; A50
04:1102–1104; A51 04:847–849; A52 04:340; A53 04:1198–1204. Residues below.

| # | Topic | Side A | Side B / silence | Recommendation | Who |
|---|---|---|---|---|---|
| G1 | Collapse escapes the flag (§0.1, verified) | "observed MRR below the null's 99.9th percentile" (04:211; prereg:1774) + "ties broken by index" (04:209) | intent: "zero retrievable instance information" is "the one failure mode that would silently poison every endpoint" (04:198–200) | implement the frozen strict `<`; add an exploratory, labelled diagnostic `null_degenerate = (null.max() == null.min())` reported beside the flag; changing the comparator to `≤` needs amendment-0 | **User** |
| G2 | B2/B3 pooling of a masked view | "mean-pooled terminal features" (04:207) | Encoder returns all T positions for B2/B3 (mask-filled) (encoders.py:20–21); 01 §5.2 discards filled positions only before the predictor (encoders.py:26–27); audit F-C2 "Mean-pool over the tokens that path outputs" (audit-04:730–732) not carried into A43 | mean over all T_out positions the encoder returns (04 §1's "token/position axis"); B1 = visible tokens | Controller |
| G3 | Anchor multiblock draw | "drawn through the cell's own sampler" (04:206) | `sample(spec, rng, n)` for multiblock is "**one collated batch of n**: one size draw and one crop" (masks.py:456–458); training draws per 256 step (prereg:1971); `MaskSpec.params["batch"] = 256` | 8 calls `sample(spec, rng, 256)` in row order per view (matches the distribution μ was filed for) | Controller |
| G4 | Audit n for alternates | "n = 2,048 … rank all 2,048" (04:204–209) | medprobe = whole train split (900/1,075) for 4 alternates (03:992–996) | n = len(medprobe); permutations over n | Controller (reading) |
| G5 | Snapshot end points | 04 §5 lists step 0, ¼-epochs, every 5, plateau (04:299–302) — no final step | 02:493–494 and prereg:1823 add "the final step" | follow prereg/02 (superset) | — (prereg wins) |
| G6 | Diverged before epoch 5 | A32: "stops at once … probed like any other" (02:572–576) | no t = 5 snapshot → realized count undefined; slope window partial; "per-cell value = mean over 3 seeds" (04:312–313) | file NaN for the count; slope over finite distinct points if ≥ 2, count logged; per-cell rule must be pre-declared before P2 | **User** (if it fires; pre-declare now) |
| G7 | RankMe of a zero spectrum | "p_i = s_i/Σ s_j … no ε" (04:309) | Σ s = 0 (exactly constant embeddings, centred) → 0/0 | NaN + `events.jsonl` entry; slopes skip NaN points with count logged | Controller |
| G8 | kNN neighbour ties | class-vote ties pinned (04:160) | ties at the k-th neighbour unpinned (A42 dropped audit F-C1's "ties go to the lower gallery index", audit-04:719) | stable order (−s, gallery index) | Controller |
| G9 | Attentive internals | "LN on keys and values … cross-attention … 4 heads at width d_fam … no MLP and no residual" (04:178–179) | silent on q/k/v and output projections, LN affine, plain vs truncated normal | `nn.LayerNorm(d)` default (affine, eps 1e-5) on the token set; `nn.MultiheadAttention(d, 4, bias=True, batch_first=True)` (4d² + 4d params: 148,224 at d = 192, measured); queries `nn.init.normal_(std=0.02)`; report n_params by code | Controller (disclose) |
| G10 | Probe RNG derivation | stream 3 "probe (with the probe-seed index appended)" (02:557–558); "the probe seed's generator" (04:127) | how torch head init and numpy order derive from it; `arm_id` enum "fixed enums" never listed (02:556; 06:468); sweep: "uses seed 0's streams 0 to 2 … needs no stream of its own" (02:560–561) yet its probe needs stream 3 | key `[20261118, cell_pos, arm_id, seed_index, 3, probe_seed]`; `ss.spawn(2)` → torch `Generator.manual_seed(int(child0.generate_state(1, np.uint64)[0] >> 1))`, numpy `default_rng(child1)`; hfix reuses the primary's key; Arm R uses `arm_id = R`; sweep uses seed 0's stream 3 | Controller (training digest owns enum) |
| G11 | Probe optimizer details | "AdamW, weight decay 0" (04:124) | betas/eps and the cosine formula unpinned (audit F-A10 proposed them, A38 kept only the mechanics) | betas (0.9, 0.999), eps 1e-8 (= 02's AdamW, prereg:1964), `weight_decay=0.0` explicit; lr_k = lr·½(1+cos(πk/K)), K = 100·⌈n/1024⌉ | Controller |
| G12 | "test once" vs 9 fits | "evaluated once, at the end" (04:128) | 9 fits could each read test | test only for the 3 chosen-LR heads; ties on mean val compared as integer correct-count sums | Controller |
| G13 | Analysis-1 mechanics | "replicates 0…B − 1 outermost" (04:759) | draw order inside a replicate, per-copy probe resampling, bootstrap-variance ddof, s_pooled* = 0 unpinned (audit F-A12 proposed d = sign(Δ)·∞, not adopted) | order in §1.8; independent probe resample per copy; ddof 1; d* = ±∞ by sign(Δ*) (0 if Δ* = 0) so percentiles stay defined | Controller |
| G14 | H3's v̂_bc | "per-cell sampling variance v̂_bc (from §4's bootstrap)" (04:1050–1051) | raw Var\*(d\*) is heavy-tailed; audit F-B4 proposed Var\*(Δ\*)/s_pooled² (audit-04:655–656), not adopted | file both `var_d_boot` and `var_delta_boot` in benefit.csv; H3 rule pin before P7 | Controller (P7) |
| G15 | Missing run outside H2 | H2: incomplete cell "not resolvable" (prereg:1813–1815) | H1/H3/H4/H5 silent on a cell with < 3 P or < 5 S runs | pre-declare: d from available runs if n_P ≥ 2 and n_S ≥ 2, disclosed; else cell undefined, dropped from that domain's Spearman with disclosure | **User** (if it fires) |
| G16 | kNN "benefit column" | "within-domain Spearman of a kNN-based benefit column" (04:163–164) | which k, and ρ(μ, d_kNN) or ρ(d_LP, d_kNN), unpinned | Δ/d per k by §4's formula; report ρ(μ, d_kNN(k)) for all three k, no headline, plus ρ(d_LP, d_kNN) | Controller (P7) |
| G17 | Cell degeneracy flag | per-run audit (04:200–201) | "flagged cell" (04:216) — rule from 3 run flags unstated | cell flagged iff ≥ 1 of its P runs is flagged; report k/3 | Controller |
| G18 | 05 seed-policy line | "kNN and retrieval audits: deterministic, no seed" (05:1020–1021) | mask seeds 1001/1002 + analysis 8 null stream (04:206, 755) | read as "no training/probe seed"; 04 wins on science | — |
| G19 | 02 restatements | 02 §5.2 kNN "k ∈ {10, 20, 200}, cosine … ranking-use only" (02:457–458) lacks τ = 0.07 / vote (audit X16); 02:514 "final primary checkpoint" | 04:156–164; 04:200 "primary" | follow 04 | — |
| G20 | 05 schema | dedupe key `(run_id, endpoint, probe_seed, layer, checkpoint)` (05:971) lacks `metric`; `realized_unstable_count` "int … NaN" (05:1004); `rankme_final` (05:1002) checkpoint unstated | 04 §3.4 writes 2 metrics per retrieval key | D04 pins (`metric` in key, nullable Int64); define `rankme_final` = primary-checkpoint snapshot | Controller (D04) |
| G21 | Eval unmeasured at P1 | audit: "add one eval pass to each P1 timing run (extraction, the 9 linear fits, kNN, and one attentive fit) … minutes per slot" (audit-04:505–507) | 05 P1 (409–455) does not include it; row 13 enters G3 at 3.6 h planning value (05:722) | add as measurement-only (no protocol change); flag to the user since Q7 fixed P1's contents | Controller → tell user |
| G22 | Medprobe loader | registry has no public index-file loader (registry.py:800–828); `mu.reader.load_index` is frozen (reader.py:119) | eval/mediators need hash-checked medprobe indices | add `registry.load_index(slug, name, data_root) -> np.ndarray` (registry.py is outside `frozen_paths()`, checked) | Controller |
| G23 | Smoke/variant rows have no manifest | `cifar100pis*`/`cifar100ctx*` are pool slugs (masks.py:561–583) | `data/manifests/` has only 20 data slugs (no `cifar100pis0010`) | eval/mediator APIs take `pool_slug` (tokenizer/mask) and `data_slug` (files) separately; smoke pair → `cifar100` | Controller |

---

## 5. Existing code consumed (exact signatures at HEAD)

| Symbol | Signature | Notes |
|---|---|---|
| `registry.load_arrays` | `(slug: str, split: Literal["train","val","test"], data_root: Path) -> dict[str, np.ndarray]` (registry.py:800–820) | re-hashes the npz vs manifest; returns `x`, `y`, tabular `cat` |
| `registry.load_split` | `(slug, split, data_root) -> tuple[np.ndarray, np.ndarray]` (registry.py:823–828) | `(x, y)` only — tab needs `load_arrays` for `cat` |
| `registry.read_manifest`, `processed_dir` | `(slug, data_root) -> dict \| None` (:210); `(slug, prep_ver, data_root) -> Path` (:206) | `MEDPROBE_K = 2048` (:76), `SPLITS` (:79), `DEFAULT_DATA_ROOT` (:82), `IntegrityError` (:136) |
| medprobe file | `processed/<slug>/<prep_version>/medprobe.json`, sha in `manifest["split_sha256"]["medprobe"]` (registry.py:451–454, 495–496) | indices into train split, min(2048, n_train) (registry.py:687–693) |
| `splits.read_index_file` | `(path: Path) -> np.ndarray` int64 (splits.py:72) | no hash check by itself |
| `mu.reader.load_index` [FROZEN] | `(slug, name, data_root, manifest, n_train) -> tuple[np.ndarray, Any]` (reader.py:119) | importable (only `mu.predict` is banned) but G22 prefers a registry twin |
| `hashing.sha256_file`, `canonical_json` [FROZEN] | `(path: Path) -> str` (hashing.py:17); `(obj) -> str`, floats `%.12g`, NaN raises (:53) | cache meta; NaN fields must be `None` |
| `numeric.round_half_up` [FROZEN] | `(x: float \| Fraction) -> int` (numeric.py:6) | snapshot steps |
| `tokenizers.spec_for`, `tokenize` [FROZEN] | `(slug, manifest) -> TokenizerSpec` (:185); `(spec, x) -> Tokens` (:273), tab `x = (num, cat)` | `Tokens.values (n, T, D_max)`, dtype = input dtype (:115) |
| `masks.sample`, `MASK_SPECS` [FROZEN] | `(spec: MaskSpec, rng: np.random.Generator, n: int) -> MaskDraw` (:453); dict keyed by pool slug (:585) | `MaskDraw.context` True = visible (:181–186) |
| `recipes.load_recipe` [FROZEN] | `(name: Literal["b1","b2","b3"], root: Path = Path("configs/backbones")) -> Recipe` (:181); `Recipe.d_fam` (:77) | root is cwd-relative |
| `encoders.build_encoder` | `(recipe: Recipe, spec: TokenizerSpec) -> nn.Module` (:300); `forward(values (B,T,D_max), visible_idx LongTensor (B,T_vis) \| None) -> (B, T_out, d_fam)` (:291–297) | raises on wrong shape; B1 gathers visible, B2/B3 mask-fill (:121–135) |
| `encoders.n_params` | `(module) -> int` (:69) | for the attentive param count use plain `sum(numel)` on the head |
| `verify.frozen_paths` | `(repo_root=REPO_ROOT) -> list[Path]` (verify.py:170) | includes masks, tokenizers, recipes, hashing, numeric, `mu/*`; not registry/encoders/splits |

Environment facts checked (`uv run --frozen python -I`): torch 2.15.0+cu132; `nn.init.*_`
accept `generator=`; `BatchNorm1d(affine=False)` momentum 0.1, eps 1e-5, 0 params; AdamW defaults
betas (0.9, 0.999), eps 1e-8, **weight_decay 0.01**; J(6) = 0.8686267; mask `batch` = 256 for
`cifar100`; T/D_max: forda 31/16, elecdev 12/8, pendigits 16/1, sc35 & audiomnist 64/16,
cifar100 64/48, adult 14/16, helena 27/1, jannis 54/1; encoder params on forda b1/b2/b3 =
5,347,968 / 3,554,432 / 4,290,552.

---

## 6. What G2/P1 needs vs P2+

| Piece | G2 / P1 | Why | Later |
|---|---|---|---|
| 04 §5 mediator functions (RankMe, centred, realized count κ=1 t=5, early-rank slope, snapshot steps) | **Needed** | G2 pass statistic (05:464–467); P1 timing runs include snapshots (05:423–427) | secondaries κ=2/t=2, C6 per run for H5, anchor-OK (P6/P7) |
| `features.encode_pooled` (shared with snapshots) | **Needed** | snapshots embed medprobe through it; 06 §7.2 smoke "feature cache + 1 probe fit" before every phase (06:533–540) | full caches at P2 |
| `linear_probe` (one fit, protocol code) | **Needed (smoke)** | 06:536 "1 probe fit"; 06 §7.1 unit tests "Probe protocol" (06:525–526) | full 9-fit protocol + sweep selection from P2 (02:394) |
| Medprobe loader (G22), pool/data slug split (G23) | **Needed** | smoke pair reads `cifar100` medprobe | — |
| kNN | — | P2 step 2 "feature-cache + probe/kNN fits" (05:760–761) | P2 |
| Retrieval audit | — | QC gate audit flags (05:892) | P2 (P7 terminal pass, 05:807–808) |
| Benefit/Δ/d/hybrid | — | P2 read-only interim "within-domain Spearman and sign table" (05:774–777) | P2 |
| Attentive probe | — | "computes attentive-probe deltas" at P7 (05:809) | P7 (cost could be timed at P1, G21) |
| Leverage, H1–H5 bootstraps, disattenuation, scorecard | — | analysis | P7 |
| Expected-rows (D24), schema (D05), cache layout (D17) | D06 before P1 (smoke writes rows) | 05 §5.5 completeness | D05/D17/D24 before P2 |
