# 03 — Data: Datasets, Preprocessing, Tokenization, Splits, Caching, Integrity

**Role in the doc set:** the single source of implementation truth for everything between
"a URL on the internet" and "a tensor entering the model or the μ pipeline."
**Binding upstream inputs:** `research/question/experiment-design.md` §1–§2 (dataset slots,
tokenizers, masks — the source of truth for *what* is in the grid),
`research/constraints.md` (disk ≤ 30 GB for data, 31 GB RAM, 20 CPU cores),
`research/question/research-question.md` (test n ≥ 1000 for time series; pilot-fixed
≤ 32×32-equivalent audio tokenization; frozen μ pipeline).
**Siblings:** `01-model.md` (backbone recipes, μ-pipeline mathematics), `02-training.md`
(arms, stopping, budgets), `04-evaluation.md` (endpoints, medprobe consumers),
`05-experiments.md` (run matrix), `06-engineering.md` (env, uv lock, checkpointing).
**Citation rule honored:** every arXiv ID below already appears in `research/` files, with one
exception: arXiv:1804.03209 (Warden, *Speech Commands*, 2018), cited in §1b.4 for the
12-class definition and verified 2026-11-09 via `http://export.arxiv.org/api/query?id_list=1804.03209`.

---

## 0. Why this document is this paranoid

Three facts drive every choice below; they are worth internalizing before reading the specs.

1. **Dataset conventions are a documented fragility channel.** The literature's worst
   protocol disaster (an 84% → 8% result swing) came from *undocumented conventions*, and
   review 1 lists dataset versions/splits as one of the four surviving fragility channels in
   our own design (`experiment-design.md` §7, arXiv:2608.10145). The defense is boring and
   mechanical: pin a version, pin a split, hash everything, assert counts at every load.
   A future session implementing from this doc must never face a judgment call about data.

2. **The data pipeline is inside the thing being tested.** μ's data-side term is a function
   of the token correlation spectrum *under our tokenizer and mask distribution*
   (arXiv:2610.02344). If the tokenizer changed after μ was computed, the pre-registration
   would silently be about a different predictor. So this doc distinguishes sharply between
   parameters frozen at **gate 1** (everything the μ pipeline consumes: tokenizers, masks,
   sample caps, seeds — frozen, code-hashed, timestamped before the first GPU run) and
   choices finalized at **gate 3** (slot membership and the audio tokenization candidate,
   selected by *timing-only* rules from the pilot — never by looking at μ values or any
   benefit signal). Section 6 spells out why that split does not reopen the forking-paths
   hole review 1 warned about.

3. **Leakage is cheap to prevent and fatal to discover late.** Every dataset gets exactly
   three disjoint index sets — train / val / test — with pinned membership files. The rules,
   stated once here and never re-litigated: JEPA pretraining (Arm P) sees **train only**
   (no labels); scratch training (Arm S) sees train + labels; plateau stopping reads **val
   only**; probes train on train features, select their LR on val, and report **test** once;
   the μ pipeline and all H5 control predictors read **train only**; nothing ever reads test
   before the final endpoint fit. The medprobe mediator subset (§5.3) is drawn from train.

```mermaid
flowchart LR
    accTitle: Data flow from raw downloads to the three consumers
    accDescr: Raw archives are downloaded once, hashed into manifests, deterministically preprocessed into tokenized tensors, and consumed by three paths - the CPU mu pipeline before any GPU run, the training arms on GPU, and the evaluation and mediator instruments. The test split is only ever read by the final endpoint fits.

    raw["data/raw/<br/>immutable downloads<br/>(sha256 in manifest)"] --> prep["data/processed/<br/>deterministic preprocessing<br/>(prep_version, hashed)"]
    prep --> mu["μ pipeline + H5 controls<br/>CPU only, P0 / gate 1<br/>train split only"]
    prep --> train["Arms P / S / R<br/>GPU training<br/>train (+labels for S), val for stopping"]
    prep --> eval["Eval + mediators<br/>probes, kNN, SVD snapshots<br/>test read once, at the end"]

    classDef disk fill:#f1f5f9,stroke:#64748b,color:#0f172a
    classDef cpu fill:#dbeafe,stroke:#2563eb,color:#1e3a5f
    classDef gpu fill:#dcfce7,stroke:#16a34a,color:#14532d
    class raw,prep disk
    class mu cpu
    class train,eval gpu
```

---

## 1. The grid at a glance

8 dataset slots (3 time series + 2 audio + 3 tabular) plus one out-of-grid anchor, exactly
as `experiment-design.md` §1 fixes them. Slot membership is finalized at gate 3 from pilot
*timing* measurements; the only permitted change is swapping a named candidate for a
pre-listed alternate (never the count, the domains, or any threshold).

| Slot | Dataset (pinned version) | Train / Val / Test (samples) | Shape per sample | Classes | Test n ≥ 1000 | Disk (approx.) |
|---|---|---|---|---|---|---|
| TS-1 | FordA — UCR Archive 2018 | 3,241 / 360 / 1,320 | 1 ch × 500 | 2 | ✓ (1,320) | ~30 MB |
| TS-2 | ElectricDevices — UCR 2018 | 8,033 / 893 / 7,711 | 1 ch × 96 | 7 | ✓ (7,711) | ~15 MB |
| TS-3 | PenDigits — UEA 2018 | 6,745 / 749 / 3,498 | 2 ch × 8 | 10 | ✓ (3,498) | ~3 MB |
| AU-1 | SpeechCommands v2 (35-class) | 84,843 / 9,981 / 11,005 | 1 s @ 16 kHz → 32×32 log-mel | 35 | ✓ (11,005) | ~2.4 GB archive + ~3.8 GB extracted + ~220 MB spectrograms |
| AU-2 | AudioMNIST (speaker-disjoint) | 20,000 / 4,000 / 6,000 | 1 s @ 16 kHz → 32×32 log-mel | 10 | ✓ (6,000) | ~1 GB + ~65 MB spectrograms |
| TAB-1 | Adult (OpenML, expected id 1590) | 35,167 / 3,907 / 9,768 | 14 feature tokens | 2 | ✓ | ~10 MB |
| TAB-2 | Helena (OpenML, expected id 41169) | 46,941 / 5,216 / 13,039 | 27 feature tokens | 100 | ✓ | ~30 MB |
| TAB-3 | Jannis (OpenML, expected id 41168) | 60,287 / 6,699 / 16,747 | 54 feature tokens | 4 | ✓ | ~60 MB |
| Anchor | CIFAR-100 (torchvision) — outside the grid | 45,000 / 5,000 / 10,000 | 32×32 RGB | 100 | ✓ | ~170 MB |

Total on disk including retained raw archives and all processed tensors: **≈ 8–9 GB**
(the design memo's "≈ 7 GB" excludes retained archives; see Flags). Hard caps from
`research/constraints.md`: datasets ≤ 30 GB, everything ≤ 60 GB — margin is enormous.

**Why train/val/test and not the published two-way splits.** UCR/UEA and CIFAR ship only
train/test. Plateau-based stopping (the *primary* stopping rule — a fixed horizon masked
the tabular negative result until arXiv:2609.25541 removed it) needs a validation set that
is neither the training signal nor the endpoint. We therefore carve val out of the
published train split with a pinned seed, and **never touch the published test split for
anything but the final endpoint**. The published train/test boundary is preserved exactly
as downloaded — no re-rolling (experiment-design §1: "UCR/UEA default splits are used
as-is").

**Pre-listed alternates** (used only if a download breaks or a gate-3 timing rule ejects a
slot; any swap is logged in the pre-registration as a deviation) are no longer described
in prose here. They are pinned, row by row, in **§1b**, which is the authoritative
candidate pool: StarLightCurves, Wafer, TwoPatterns, Crop, MelbournePedestrian (UCR);
SpokenArabicDigits (UEA); SC-B, SC-C and the SC-v2 "12-class" view (audio); Higgs and ALOI
(the T-JEPA, arXiv:2410.05016, classification sets with test n ≥ 1000 that fit the pool
rules). MNIST, also on that list, is **not** admitted; §1b.6 says why.

---

## 1b. The candidate pool: every dataset μ is computed for, pinned before the freeze

**What this section is.** `predict.py` (`07-mu-estimator.md` §7, plan Task 13) iterates over
exactly the rows below, and `prereg/predictions-v1.csv` has one line per (pool row ×
backbone). **This is the authoritative list of datasets**; §1's grid table names only the
eight primaries and the anchor.

**Why a pool at all.** Gate 3 may swap a slot for a pre-listed alternate (§1), and the
only evidence it may use is pilot *timing*. If a swap target had no μ prediction on file,
someone would have to compute one after seeing timing, and that reopens the forking
paths the gate-1 freeze exists to close. So everything that *could* run is predicted now
(`05-experiments.md` §4.2 item 3). The cost is asymmetric on purpose: an unused row costs
a few CPU minutes, while a wrong row, or one added after P0, damages the study's
credibility. That is why this section states the **rules first and the rows second**, and
why the rules were written before any alternate's data was inspected. What was inspected
while pinning: archive and OpenML *metadata* only (counts, lengths, channel numbers,
feature types). No series, feature or label was downloaded; Tasks 7–9 do that, and each
loader asserts the numbers below at download time (§8.2 check 2).

```mermaid
flowchart LR
    accTitle: How the candidate pool is built and used
    accDescr: The primaries and pre-listed alternates of the experiment design pass through the rules of section 1b.1, written before any data is inspected, to become pool rows. The mu pipeline computes every row for every backbone on CPU. The predictions are filed at gate 1. At gate 3 the pilot can only choose among rows that already have a filed prediction, using timing alone.

    ed["experiment-design §1<br/>primaries + pre-listed alternates"] --> rules["§1b.1 rules<br/>(fixed before looking)"]
    rules --> pool["§1b.2–1b.5 pool rows<br/>37 slugs"]
    pool --> pred["predict.py<br/>row × backbone, CPU, train only"]
    pred --> filed["predictions-v1.csv<br/>filed at gate 1"]
    filed --> g3["gate 3: choose among<br/>filed rows, timing only"]

    classDef doc fill:#f1f5f9,stroke:#64748b,color:#0f172a
    classDef cpu fill:#dbeafe,stroke:#2563eb,color:#1e3a5f
    class ed,rules,pool doc
    class pred,filed,g3 cpu
```

### 1b.1 Rules (fixed before any alternate was looked at)

**R1 — Slugs.** One slug per row, `[a-z0-9]+` only: lowercase, no spaces, no `-`, no `_`.
Why no separators: `05-experiments.md` §2.3 builds run ids as `{phase}-{dataset}-…` and cell
ids as `{dataset}__{backbone}`, so a hyphen or double underscore inside a slug would make
those ids ambiguous to split. The slug is the dataset's archive or OpenML name lowercased,
or a name from `05` §2.2; derived variants append letters or digits (`sc35b`). Slugs never
change after this section is frozen. (The Phase-1 plan's Task 8 wrote `sc35-b`; the pool
says `sc35b`. Flag 21.)

**R2 — Admission.** A row is admitted if (a) experiment-design §1 or `05` §4.2 item 3
names it, or it is a classification set on T-JEPA's benchmark list (arXiv:2410.05016,
Table 11) with test n ≥ 1000 at §2.3's split; (b) every count in §1b.3 is checkable
against a keyless primary source *that matches the count the pre-listing source states*;
and (c) its tokenizer and mask follow from R3–R8
without a free choice. Token count and cost are **not** admission criteria. A row that is
expensive or over the 64-token envelope stays in, because gate 3's timing rule is the
place that ejects it. A pre-listed alternate that fails (b) or (c) is recorded in §1b.6
and flagged for the user. It is never silently swapped.

**R3 — Time-series patch rule.** For a series of (fixed) length L:

- p = the largest value in {16, 8, 4, 2, 1} with ⌊L/p⌋ ≥ min(12, L);
- tokens per channel T = ⌊L/p⌋, non-overlapping, token width p;
- the L − p·T trailing samples are dropped (the first p·T samples are kept);
- (C, L) per row are the pinned constants of §1b.3, with SpokenArabicDigits' L = 93 by R4b.
  `spec_for` does not read them from the manifest for non-tabular rows, and `tokenize`
  refuses any input whose per-sample shape is not (C, L).

*Why this form.* It reproduces all three primaries exactly (FordA 16 → 31, ElectricDevices
8 → 12, PenDigits 1 → 8 per channel; arithmetic in §1b.4), so it adds no new freedom to
the pinned grid. The floor of 12 tokens keeps enough sequence for mean-span-4 masking (§3.1
explains the same concern for PenDigits); the largest admissible p is the cheapest. "Drop
the trailing remainder" is the FordA ruling of §3.1, applied uniformly. Applied blind to
each alternate's *published* length; the one place a length is not published as a
number is R4b.

**R4 — One rule per irregularity, applied blind to μ.**

- **R4a — Missing values (MelbournePedestrian).** Per series, per channel:
  1. linear interpolation over the valid samples (`numpy.interp` on the index axis);
  2. leading and trailing NaNs are filled with the nearest valid value (this is what
     `numpy.interp` does outside the valid range);
  3. interpolation happens **before** z-normalization (§3.1), so the statistics are those
     of the filled series;
  4. a series that is **entirely NaN** becomes the all-zero series after normalization
     (it is treated as constant, and a constant series normalizes to 0). It is **never
     dropped**, because dropping would change the published counts and the split
     arithmetic. Its count is recorded in the manifest as `n_all_nan_series`.
  After the fill, the §3.1 no-NaN guard applies and must pass. Why a rule is needed:
  aeon lists MelbournePedestrian among the 4 UCR datasets with missing values, and the
  §3.1 guard (rightly) rejects NaN for the other slots.
  5. **Ragged test series (found at the first fetch; controller ruling; Flag 34).** Two
     MelbournePedestrian *test* series stop early, at 9 and 21 samples instead of 24.
     R4a did not mention them. The missing tail is treated as missing values:
     - the series is NaN-padded to L = 24, the train maximum, which is asserted equal
       to the published length;
     - steps 1–4 then fill the padding. Under step 2 a trailing gap takes the last
       valid value, so in effect the tail is edge-filled;
     - a series *longer* than L aborts.

     Only test rows are affected, and μ reads the train split only (§5), so no frozen μ
     value moves. Why padding and not dropping: dropping two test series would change
     the published test count, which §8.2 check 2 asserts.
- **R4b — Variable length and many channels (SpokenArabicDigits).**
  1. **Fixed length** L := max over the **train split only** of the series length,
     computed at prep time. The archive's published `Length` (93) is recorded as an
     assertion, not as the definition: if the computed L differs from 93, prep aborts
     rather than re-pinning, because a different L is a different tokenizer. The abort
     can only happen at the first download (P0, plan Task 14 Step 2), i.e. before any
     prediction is filed. The row is then removed from the pool through a logged
     pre-freeze deviation and the user is told. After the freeze the raw files are
     immutable and hash-checked (§8.2), so L cannot change.
  2. Each series is z-normalized per channel over its own valid samples (§3.1), **then**
     right zero-padded to L. After normalization, 0 is the series' own mean, so padding is
     "neutral", not an artificial extreme. Series longer than L (only possible in val or
     test, since L is the train maximum) are right-cropped to L.
  3. Patches go **per channel**: the patch rule R3 is applied with L as above (93 → p = 4,
     23 tokens per channel), and token index = T·c + t, exactly as PenDigits' 8·c + t. A
     learned channel embedding is added on the family side (`01-model.md` §2.3).
  4. Masks are time-aligned across channels (R5) and are unaware of padding.
  Why per-channel patches here: it is the PenDigits convention (§3.1) and keeps the
  tokenizer a pure function of (L, C). Cost: 13 × 23 = 299 tokens, far above the 64-token
  envelope (Flag 14).

**R5 — Multichannel masks.** Spans are drawn over the T *timesteps-of-patches* and applied
to all C channels at once (time-aligned, as PenDigits in §3.1). With M_t = round_half_up
(0.5·T) masked timesteps, the masked-token count is C·M_t and p_tgt = C·M_t / (C·T) =
M_t / T. For single-channel series C = 1 and this is the usual round_half_up(0.5·T).

**R6 — Tabular tokens.** One token per feature. Numeric feature: a width-1 token. Categorical
feature with n_levels_train levels: one-hot of width **min(n_levels_train, 15) + 1**.

- n_levels_train counts the levels that occur at least once in the train split, including
  the `__missing__` level of §3.3. In terms of the manifest, it is the number of codes
  whose train count (`train_level_counts`) is > 0.
- The 15 most frequent train levels get their own slots 0…14, ordered by (count
  descending, code ascending). **Ties are broken by code order**, the code being defined in
  the next bullet (the declared order, `__missing__` last).
- **What "code" means exactly (clarified in Phase 1 Task 9; Flag 30).**
  - The code of a level is its index in the order the OpenML features record
    **declares** the categories: the `nominal_value` list of `data/features/<id>`, read
    from sklearn's cached copy of that record. The raw digest pins this list (§8.2
    check 1).
  - It is **not** the order that pandas or `fetch_openml(as_frame=True)` returns. That
    order is sorted and lists only the levels that actually occur, so "as returned by
    `fetch_openml`" in the bullet above is wrong on that point, and this bullet replaces
    it. The loader recodes every column to the declared order.
  - A declared level that never occurs **keeps its code**. Its train count is 0, so it
    does not count toward n_levels_train and lands in the pooled slot if it ever
    appears.
  - `__missing__` is appended **last**, and only for a column that has at least one NaN
    anywhere in the dataset (Adult: `workclass`, `occupation`, `native-country`).
  - Every observed level must be declared. Otherwise the loader raises `IntegrityError`
    and nothing is written.

  *Why declared and not observed order:* the declared order belongs to the pinned file.
  The observed set depends on which rows are present, so a split, a subsample or one
  absent rare level would renumber every code after it. That would move the tie-break,
  hence the slot assignment, hence μ's input.
- The last slot (index width − 1) pools every rarer level and every level unseen in
  train. With ≤ 15 levels that slot exists but is empty in train (a zero-variance
  coordinate, which 07 D7 excludes and reports). A code outside the declared range
  [0, len(levels)) is not a level. The loader cannot produce one (the `IntegrityError`
  bullet above), and `tokenize` raises on it rather than pooling it.
- The number of feature tokens is F = n_numeric + n_categorical (target excluded). The
  masked count per row is **round_half_up(0.5·F)**, uniformly over the F tokens, and
  p_tgt = round_half_up(0.5·F)/F (07 D5).
- The manifest records the level map (`tabular.levels`, in code order) and the train counts
  (`tabular.train_level_counts`, one per code); together they are the pinned artifact. Widths
  and code→slot maps are not stored: the frozen `tokenizers.spec_for` derives them from the
  counts by this rule. The doc pins the rule and (for Adult) the expected result.

**R7 — Split counts.** Every holdout size is `round_half_up(frac · n)` (plan Task 6
`holdout`), not sklearn's `ceil`, so that the counts in this document are reproducible by
hand. Tabular: n_test = rhu(0.2·n); n_val = rhu(0.1·(n − n_test)); train = the rest.
Time series: n_val = rhu(0.1·n_train_published), published test kept. All splits are
stratified and `random_state=0`.

**R8 — Audio views and variants.** SC-A is `sc35`. SC-B and SC-C are stratified
subsamples of the *train* split (val and test unchanged, §6):
`train_test_split(train_size=round_half_up(f·n), stratify=y, random_state=0)`. The "12-class
view" is defined in §1b.5.

**R9 — Roles and backbones.** `primary` = one of the 8 grid slots of §1; `alternate` =
pre-listed substitute (§1); `anchor` = CIFAR-100 (outside the grid); `smoke` = a CIFAR-100
setting of one of the two smoke grids of 07 D13, computed with B1 only. There are two
kinds of smoke row: a **mask-ratio** setting (`cifar100ctxNN`, report-only since the
2026-11-09 ruling) or a **predictor init-gain** setting (`cifar100pisNNNN`, the G2
candidates). μ is computed for every non-smoke row with B1, B2 and B3 (plan Task 13). `05`
trains the anchor with B1 and B3 only; computing B2's μ for it is CPU-cheap and keeps the
rule uniform. The user accepted this superset on 2026-11-09 (Flag 24).

### 1b.2 The pool: index

37 rows: **8 primary, 1 anchor, 11 alternate, 17 smoke** (7 mask-ratio settings,
report-only, and 10 init-gain settings, the G2 candidates). `prereg/predictions-v1.csv`
therefore has 20 × 3 + 17 × 1 = **77** lines plus its header. This table is the
authoritative list of slugs; §1b.3 and §1b.4 are keyed by it, and a slug that appears
there but not here is an error. The loader and archive versions are pinned in §2.

| # | Slug | Role | Domain | Dataset, source, version | μ backbones |
|---|---|---|---|---|---|
| 1 | `forda` | primary | ts | FordA, UCR Archive 2018 | b1 b2 b3 |
| 2 | `elecdev` | primary | ts | ElectricDevices, UCR Archive 2018 | b1 b2 b3 |
| 3 | `pendigits` | primary | ts | PenDigits, UEA Multivariate 2018 | b1 b2 b3 |
| 4 | `sc35` | primary | audio | SpeechCommands v0.02, 35 classes (SC-A, full train) | b1 b2 b3 |
| 5 | `audiomnist` | primary | audio | AudioMNIST, GitHub repo at the commit downloaded at P0 (recorded in its manifest) | b1 b2 b3 |
| 6 | `adult` | primary | tab | OpenML id 1590, `adult` v2 | b1 b2 b3 |
| 7 | `helena` | primary | tab | OpenML id 41169, `helena` v1 | b1 b2 b3 |
| 8 | `jannis` | primary | tab | OpenML id 41168, `jannis` v1 | b1 b2 b3 |
| 9 | `cifar100` | anchor | anchor | CIFAR-100, torchvision (published 50k/10k) | b1 b2 b3 |
| 10 | `starlightcurves` | alternate | ts | StarLightCurves, UCR Archive 2018 | b1 b2 b3 |
| 11 | `wafer` | alternate | ts | Wafer, UCR Archive 2018 | b1 b2 b3 |
| 12 | `twopatterns` | alternate | ts | TwoPatterns, UCR Archive 2018 | b1 b2 b3 |
| 13 | `crop` | alternate | ts | Crop, UCR Archive 2018 | b1 b2 b3 |
| 14 | `melbournepedestrian` | alternate | ts | MelbournePedestrian, UCR Archive 2018 (has NaN, R4a) | b1 b2 b3 |
| 15 | `spokenarabicdigits` | alternate | ts | SpokenArabicDigits, UEA Multivariate 2018 (variable length, R4b) | b1 b2 b3 |
| 16 | `sc35b` | alternate | audio | SC-B: `sc35` with a stratified 50% train subsample (R8) | b1 b2 b3 |
| 17 | `sc35c` | alternate | audio | SC-C: `sc35` with a stratified 25% train subsample (R8) | b1 b2 b3 |
| 18 | `sc11` | alternate | audio | SpeechCommands v0.02, "12-class view" = 11 classes (§1b.5) | b1 b2 b3 |
| 19 | `higgs` | alternate | tab | OpenML id 23512, `higgs` v2 | b1 b2 b3 |
| 20 | `aloi` | alternate | tab | OpenML id 1592, `aloi` v1 (sparse ARFF) | b1 b2 b3 |
| 21–27 | `cifar100ctx20` … `cifar100ctx85` | smoke | anchor | CIFAR-100, mask-ratio settings of §1b.5 (report-only) | b1 |
| 28–37 | `cifar100pis0002` … `cifar100pis1000` | smoke | anchor | CIFAR-100, predictor init-gain settings of §1b.5 (the G2 candidates) | b1 |

Three rows are **expected to equal another row bit for bit**:
- `sc11` equals `sc35`: identical clips, tokenizer and masks. Only the labels differ, and
  μ never reads labels.
- `cifar100ctx85__b1` equals `cifar100__b1`: identical configuration.
- `cifar100pis0002__b1` equals `cifar100__b1`: gain 1 is the D6 init, bit for bit (07 D6).

Each mask stream is a fresh `rng(12345)` per row (07 D3), so row order cannot break these
equalities. They are computed independently, with no special case in code. Task 13 may
assert the equality, which is a free integrity check on the determinism contract
(01 §6.6). The comparison covers every field the two cells share. The role-specific
fields are excluded: `upstream_sorted_*` exists on the anchor row only, and
`frac_unstable_replicate` on the mask-ratio rows only (07 D15).

**How an alternate replaces a primary (fix round 2, 2026-11-18; executor pin,
confirmed by the user at the G1 checklist, 2026-11-18).** The row order of this table is
the replacement order within a domain. A primary is replaced only in two cases, and only by the next alternate
of its domain, in this table's order, that is not itself excluded:

- *A download or parse failure* (gate 2; §1, `05-experiments.md` G2). This applies in
  every domain, but audio has no eligible replacement (see the paragraph after this list).
- *The TAB ID rule* (gate 3; `05-experiments.md` G3). It applies to tabular rows only.
  The three tabular primaries (`adult`, `helena`, `jannis`) stand unless one is
  *infeasible*: the gate-3 budget test fails even in the cheapest grid that can contain
  it (L2-C, with that slot and the cheapest other tabular primary). Its replacement is
  `higgs`, then `aloi`. Each gets its own P1-style timing run (b1, `jepa`, seed 0,
  ≤ 30 epochs, charged to the reserve), and an alternate that is itself infeasible, or
  exceeds the VRAM envelope (`01-model.md` §7), is skipped. If none remains, the
  infeasible primary is dropped, and that drop counts as the degradation rule's L1
  drop. **If fewer than two feasible tabular rows remain, the pilot-budget trigger
  fires** (decision-memo §5 trigger 2). Two infeasible primaries with one feasible
  alternate still leave two rows, the remaining primary and that alternate, so the trigger
  does not fire then (corrected in the pre-G1 docs sync; Flag 27).

*Audio has no download-failure replacement (pre-G1 docs sync; Flag 27).* The rule above
cannot be applied to audio, and the reason is structural:
- `sc35b` and `sc35c` are excluded, because §6's timing rule is the only thing that may
  choose them.
- `sc11` is built from `sc35`'s archive and clips (§2.2; it equals `sc35` clip for clip,
  above). A download or parse failure of `sc35` therefore takes `sc11` down with it.
- `audiomnist` has no alternate of its own. Every audio alternate is a view of
  SpeechCommands, and putting one in its place would give the domain two views of one
  dataset, not two datasets.

So either audio failure leaves the domain with **one** dataset. That breaks "≥ 2 datasets
per domain", and the **pilot-budget trigger fires** (decision-memo §5 trigger 2;
`05-experiments.md` §8.2). It is stated here so that nobody improvises an audio swap at
gate 2.

This is how experiment-design §1's "exact 3 IDs fixed at gate 3 from pilot timing" is
applied. It is a mechanical function of timing and VRAM, and every row it can select
already has its μ filed. As §1 requires, every swap is logged in the pre-registration as
a deviation. The SC variants (`sc35b`, `sc35c`) are chosen by §6's rule, not by this one.
`sc11` replaces `sc35` only on a download or parse failure. *Pre-G1 docs sync:* that case
cannot arise, because `sc11` shares `sc35`'s clips. So `sc11` stays a μ-only pool row
and is never a replacement (the audio paragraph above).

### 1b.3 Published counts, classes and splits

"Published" is what the source states. The validation split follows what each source
publishes (§4 gives every rule; prereg §10.7, "The validation split", is the binding
statement; Flag 42):
- *time series and the anchor* publish train and test, so val is a stratified 10% carved
  from the published train split, sized by R7;
- *tabular* sets publish no split, so R7 carves test and then val from all rows;
- *AudioMNIST* publishes no split, so val is the 8-speaker block of §2.2;
- *SpeechCommands* is the one source that publishes a validation list, and its official
  `validation_list.txt` is the val split as is.

Counts are verified from the sources named in §2.1–§2.3.

| Slug | Published train / test | Series or rows | Classes | Our train / val / test | Split rule |
|---|---|---|---|---|---|
| `forda` | 3,601 / 1,320 | 1 ch × 500 | 2 | 3,241 / 360 / 1,320 | published test kept; val = rhu(0.1·3,601) |
| `elecdev` | 8,926 / 7,711 | 1 ch × 96 | 7 | 8,033 / 893 / 7,711 | same |
| `pendigits` | 7,494 / 3,498 | 2 ch × 8 | 10 | 6,745 / 749 / 3,498 | same |
| `starlightcurves` | 1,000 / 8,236 | 1 ch × 1,024 | 3 | 900 / 100 / 8,236 | same |
| `wafer` | 1,000 / 6,164 | 1 ch × 152 | 2 | 900 / 100 / 6,164 | same |
| `twopatterns` | 1,000 / 4,000 | 1 ch × 128 | 4 | 900 / 100 / 4,000 | same |
| `crop` | 7,200 / 16,800 | 1 ch × 46 | 24 | 6,480 / 720 / 16,800 | same |
| `melbournepedestrian` | 1,194 / 2,439 | 1 ch × 24 | 10 | 1,075 / 119 / 2,439 | same |
| `spokenarabicdigits` | 6,599 / 2,199 | 13 ch × ≤ 93 (variable) | 10 | 5,939 / 660 / 2,199 | same |
| `sc35` | 84,843 / 11,005 (official lists; val list 9,981) | 1 s @ 16 kHz | 35 | 84,843 / 9,981 / 11,005 | official list files |
| `sc35b` | as `sc35` | as `sc35` | 35 | 42,422 / 9,981 / 11,005 | R8, f = 0.5: rhu(42,421.5) |
| `sc35c` | as `sc35` | as `sc35` | 35 | 21,211 / 9,981 / 11,005 | R8, f = 0.25: rhu(21,210.75) |
| `sc11` | as `sc35` | as `sc35` | 11 | 84,843 / 9,981 / 11,005 | same clips and lists as `sc35` |
| `audiomnist` | 30,000 clips, no split | 1 s, 48 kHz | 10 | 20,000 / 4,000 / 6,000 | speaker-disjoint (§2.2) |
| `adult` | 48,842 rows | 14 features (6 num + 8 cat) | 2 | 35,167 / 3,907 / 9,768 | R7 |
| `helena` | 65,196 rows | 27 features (27 num) | 100 | 46,941 / 5,216 / 13,039 | R7 |
| `jannis` | 83,733 rows | 54 features (54 num) | 4 | 60,287 / 6,699 / 16,747 | R7 |
| `higgs` | 98,050 rows | 28 features (28 num) | 2 | 70,596 / 7,844 / 19,610 | R7 |
| `aloi` | 108,000 rows | 128 features (128 num) | 1,000 | 77,760 / 8,640 / 21,600 | R7 |
| `cifar100`, `cifar100ctx*` and `cifar100pis*` | 50,000 / 10,000 | 32×32 RGB | 100 | 45,000 / 5,000 / 10,000 | published test kept; val stratified, `rng(0)` |

Every alternate has test n ≥ 1000 (smallest: `spokenarabicdigits` 2,199; `melbournepedestrian`
2,439), as the research question requires. `aloi`'s 1,000 classes are the one figure
OpenML's metadata cannot confirm (§2.3, Flag 18).

### 1b.4 Tokenizers, masks and p_tgt

p_tgt follows 07 D5: the mean target fraction over the 1,024 mask draws, which is exact for
the closed-form masks (R5, R6, §3.2) and is computed at P0 for the multiblock masks.
N is the flattened coordinate count the μ data side sees: each token contributes exactly its own width (a categorical token its one-hot width, with no padding to the widest token), and the tokens are concatenated in token order (token-major). SpokenArabicDigits' R4b zero padding is data, not token padding, so its N = 299·4. `tokenizers.flatten` returns this as a C-contiguous float64 (n, N) array, an exact cast from the stored float16/float32, which is the x that 07 §7.1 step 1 asserts and D15 hashes.

| Slug | Tokenizer | T | Width / token | N | Mask kind | Masked tokens | p_tgt |
|---|---|---|---|---|---|---|---|
| `forda` | ts, p 16, tail 4 dropped | 31 | 16 | 496 | ts_span | 16 | 16/31 = 0.5161 |
| `elecdev` | ts, p 8 | 12 | 8 | 96 | ts_span | 6 | 0.5 |
| `pendigits` | ts, p 1, 2 ch, token 8c + t | 16 | 1 | 16 | ts_span, time-aligned | 8 (4 steps × 2) | 0.5 |
| `starlightcurves` | ts, p 16 | 64 | 16 | 1,024 | ts_span | 32 | 0.5 |
| `wafer` | ts, p 8 | 19 | 8 | 152 | ts_span | 10 | 10/19 = 0.5263 |
| `twopatterns` | ts, p 8 | 16 | 8 | 128 | ts_span | 8 | 0.5 |
| `crop` | ts, p 2 | 23 | 2 | 46 | ts_span | 12 | 12/23 = 0.5217 |
| `melbournepedestrian` | ts, p 2, NaN rule R4a | 12 | 2 | 24 | ts_span | 6 | 0.5 |
| `spokenarabicdigits` | ts, p 4, 13 ch, L = max train length (R4b), token 23c + t | 299 | 4 | 1,196 | ts_span, time-aligned | 156 (12 steps × 13) | 156/299 = 0.5217 |
| `sc35`, `sc35b`, `sc35c`, `sc11`, `audiomnist` | spec: 32×32 log-mel (§3.2), patch 4 | 64 | 16 | 1,024 | spec_block, two 4×4 blocks | 32 | 0.5 |
| `adult` | tab, 6 num + 8 cat one-hot | 14 | 1 (num) / ≤ 16 (cat) | 88 expected | tab_subset | 7 | 0.5 |
| `helena` | tab, 27 num | 27 | 1 | 27 | tab_subset | 14 | 14/27 = 0.5185 |
| `jannis` | tab, 54 num | 54 | 1 | 54 | tab_subset | 27 | 0.5 |
| `higgs` | tab, 28 num | 28 | 1 | 28 | tab_subset | 14 | 0.5 |
| `aloi` | tab, 128 num | 128 | 1 | 128 | tab_subset | 64 | 0.5 |
| `cifar100` | img: patch 4 | 64 | 48 | 3,072 | multiblock (07 D13), batch 256 | realized | ≈ 0.428 (exact expectation 0.428373; the pinned 1,024-draw stream gives 0.42589), computed at P0 |
| `cifar100ctx20` … `ctx85` | as `cifar100` (its own spec entry under the smoke slug, identical geometry; it reads `cifar100`'s processed train file) | 64 | 48 | 3,072 | multiblock, enc scale per §1b.5 | realized | ≈ 0.428 (the oracle's 0.4353–0.4365 is one 40-batch size mix seen seven times; 07 Flag 33), computed at P0 |
| `cifar100pis0002` … `pis1000` | as `cifar100` (its own spec entry under the smoke slug, identical geometry; it reads `cifar100`'s processed train file) | 64 | 48 | 3,072 | multiblock, the anchor's own configuration | realized | identical to `cifar100`'s (same mask stream) |

*Adult's N = 88* is the rule applied to the OpenML-declared categories: widths 10
(`workclass`: 8 declared + `__missing__` = 9 levels), 16 (`education`: 16), 8
(`marital-status`: 7), 16 (`occupation`: 14 + missing = 15), 7 (`relationship`: 6), 6
(`race`: 5), 3 (`sex`: 2) and 16 (`native-country`: 41 + missing, capped), summing to 82,
plus 6 numeric tokens. This assumes every declared level occurs in train. The realized widths follow from the manifest's `train_level_counts` (derived by `spec_for`, not a stored field). In the realized train split every declared Adult level occurs (the rarest, `Holand-Netherlands`, once), so the realized N is 88; the other
four tabular rows have no categorical feature.

**The patch rule, worked.** ✓ means ⌊L/p⌋ ≥ min(12, L). Read the p columns from left
(16) to right (1); the first ✓ is the largest p that passes, and it is the chosen p.

| Slug | L | need = min(12, L) | ⌊L/16⌋ | ⌊L/8⌋ | ⌊L/4⌋ | ⌊L/2⌋ | ⌊L/1⌋ | p | Tokens per channel | Dropped tail |
|---|---|---|---|---|---|---|---|---|---|---|
| `forda` | 500 | 12 | 31 ✓ | 62 ✓ | 125 ✓ | 250 ✓ | 500 ✓ | **16** | 31 | 4 |
| `elecdev` | 96 | 12 | 6 ✗ | 12 ✓ | 24 ✓ | 48 ✓ | 96 ✓ | **8** | 12 | 0 |
| `pendigits` | 8 | 8 | 0 ✗ | 1 ✗ | 2 ✗ | 4 ✗ | 8 ✓ | **1** | 8 | 0 |
| `starlightcurves` | 1,024 | 12 | 64 ✓ | 128 ✓ | 256 ✓ | 512 ✓ | 1,024 ✓ | **16** | 64 | 0 |
| `wafer` | 152 | 12 | 9 ✗ | 19 ✓ | 38 ✓ | 76 ✓ | 152 ✓ | **8** | 19 | 0 |
| `twopatterns` | 128 | 12 | 8 ✗ | 16 ✓ | 32 ✓ | 64 ✓ | 128 ✓ | **8** | 16 | 0 |
| `crop` | 46 | 12 | 2 ✗ | 5 ✗ | 11 ✗ | 23 ✓ | 46 ✓ | **2** | 23 | 0 |
| `melbournepedestrian` | 24 | 12 | 1 ✗ | 3 ✗ | 6 ✗ | 12 ✓ | 24 ✓ | **2** | 12 | 0 |
| `spokenarabicdigits` | 93 (max train, R4b) | 12 | 5 ✗ | 11 ✗ | 23 ✓ | 46 ✓ | 93 ✓ | **4** | 23 | 1 |

The first three rows are the primaries and reproduce the design (§2): FordA 16 → 31,
ElectricDevices 8 → 12, PenDigits 1 → 8 per channel.

### 1b.5 Audio view and smoke grids

**The SC-v2 "12-class view" (`sc11`).**

- *Definition.* The 10 core keywords of the TensorFlow example and of the dataset's
  standard evaluation (Warden, arXiv:1804.03209, §7.1: "Yes", "No", "Up", "Down", "Left",
  "Right", "On", "Off", "Stop", "Go") keep their own labels. All **25 other** words of the
  35 (backward, bed, bird, cat, dog, eight, five, follow, forward, four, happy, house,
  learn, marvin, nine, one, seven, sheila, six, three, tree, two, visual, wow, zero) form
  one `unknown` class. There are **no synthetic `_silence_` clips**.
- *Name mismatch.* Warden's standard task has **12** classes: the 10 keywords plus
  `unknown` plus `silence`. Without silence this view has **11** classes, so the design's
  name "12-class" is wrong for what we pin. The slug is `sc11`; the design's name maps
  to it. Flag 20.
- *Label map.* The ten keywords in alphabetical order get indices 0…9 (down, go, left, no,
  off, on, right, stop, up, yes) and `unknown` gets 10.
- *What it shares with `sc35`.* The same clips and the same official list files, so the
  same 84,843 / 9,981 / 11,005 split, tokenizer and masks. Only the labels are merged,
  and μ and all H5 controls never read labels, so `sc11`'s μ equals `sc35`'s (§1b.2).
  The view exists because the *benefit* endpoint (probe accuracy, Arm S) changes with the
  label set. It is the "weaker, same-source" alternate of experiment-design §1.
- *Class balance.* From Warden's Table 1 (all 105,829 clips), the 10 keywords hold
  38,546 clips (3,723–4,044 each) and `unknown` holds 67,283, or 63.6% of the data. This
  view does not subsample `unknown` the way Warden's balanced test set does. It is the
  literal merge, flagged because accuracy against a 63.6% majority class is a weak signal.

**The smoke grids** (07 D13; values and roles as 07 pins them). The user ruled on
2026-11-09 for 07 §8 item 1, **option B**: the two G2 smoke runs vary the predictor init
scale, and the mask-ratio rows stay in the pool as report-only rows. Both grids use
CIFAR-100 with B1, and each of their 17 settings gets a full μ record at P0.

*Mask-ratio grid (report-only).* Seven settings of the CIFAR-100 B1 multiblock mask,
varying only `enc_mask_scale`. Every other anchor constant is 07 D13's table. 07 names the
settings by their oracle keys `smoke_c020` … `smoke_c085`, and the third column links
each pool slug to its key. The column "context ratio" is the upstream `context_ratio`
knob that names the setting. These rows select nothing. They feed 07 D13's report-only
separation readout, which also uses a replicate mask stream `rng(12346)`.

| Slug | Context ratio | 07 oracle key | `enc_mask_scale` | Role | Realized context (07 oracle, informational) |
|---|---|---|---|---|---|
| `cifar100ctx20` | 0.2 | `smoke_c020` | (0.15, 0.25) | smoke (report-only) | 0.0781 |
| `cifar100ctx30` | 0.3 | `smoke_c030` | (0.25, 0.35) | smoke (report-only) | 0.0781 |
| `cifar100ctx40` | 0.4 | `smoke_c040` | (0.35, 0.45) | smoke (report-only) | 0.0781 |
| `cifar100ctx50` | 0.5 | `smoke_c050` | (0.45, 0.55) | smoke (report-only) | 0.0809 |
| `cifar100ctx60` | 0.6 | `smoke_c060` | (0.55, 0.65) | smoke (report-only) | 0.0824 |
| `cifar100ctx70` | 0.7 | `smoke_c070` | (0.65, 0.75) | smoke (report-only) | 0.1500 |
| `cifar100ctx85` | 0.85 | `smoke_c085` | (0.8, 0.9), identical to the anchor `cifar100` | smoke (report-only) | 0.1695 |

*Init-gain grid (the G2 candidates).* Ten settings of the predictor init gain g. Each
multiplies both of the predictor's linear maps, so the nominal init std is 0.02·g. The
data side is the anchor's, bit for bit: same mask, same `rng(12345)` stream, same
subsample. Only the predictor side changes (07 D6). The slug's four digits are the
nominal std in hundredths. The 07 key mirrors the mask grid's naming. P0 selects `-mulo`
and `-muhi` from these rows by 07 D13's Case 1 rule, and writes them to
`smoke_pair.json`.

| Slug | 07 key | Gain g | Nominal init std | Role |
|---|---|---|---|---|
| `cifar100pis0002` | `smoke_pis0002` | 1 | 0.02 (the D6 init; equals `cifar100` bit for bit) | smoke (G2 candidate) |
| `cifar100pis0005` | `smoke_pis0005` | 2.5 | 0.05 | smoke (G2 candidate) |
| `cifar100pis0010` | `smoke_pis0010` | 5 | 0.1 | smoke (G2 candidate) |
| `cifar100pis0020` | `smoke_pis0020` | 10 | 0.2 | smoke (G2 candidate) |
| `cifar100pis0050` | `smoke_pis0050` | 25 | 0.5 | smoke (G2 candidate) |
| `cifar100pis0080` | `smoke_pis0080` | 40 | 0.8 | smoke (G2 candidate) |
| `cifar100pis0100` | `smoke_pis0100` | 50 | 1.0 | smoke (G2 candidate) |
| `cifar100pis0200` | `smoke_pis0200` | 100 | 2.0 | smoke (G2 candidate) |
| `cifar100pis0500` | `smoke_pis0500` | 250 | 5.0 | smoke (G2 candidate) |
| `cifar100pis1000` | `smoke_pis1000` | 500 | 10.0 | smoke (G2 candidate) |

The values are upstream's own tabular phase-grid scales from 0.02 up
(`MASTER_SCALES`, `tabular/experiment_2.py:47–63`). Why that grid brackets the |U| = 0
boundary for any r_max up to 7,091, and why at most one setting can be "mixed", is
derived in 07 D13 and Appendix A.4. The `role` column of the CSV is `smoke` for both
grids. Which grid a row belongs to follows from its slug (`ctx` or `pis`), and its
`pred_init_gain` CSV column carries g.

### 1b.6 What was not admitted, and what the user ruled

**Ruled by the user 2026-11-09 (gate-1 checkpoint; 07 §8 item 11): the pool stands as
listed.**
- MNIST stays out.
- `spokenarabicdigits` (299 tokens), `aloi` (128 tokens) and `sc11` stay in.
- Anchor μ is computed with all three backbones (R9, Flag 24).
- Jannis's exact counts (60,287 / 6,699 / 16,747) are confirmed.
- The smoke rows are option B's (§1b.5).

The items below are the record of what was put to the user.

- **MNIST (T-JEPA Table 11).** *Not admitted.* T-JEPA lists it as a tabular set (VIME's
  convention) but gives no OpenML id, and its Table 11 row says 67,112 samples while the
  only keyless MNIST on OpenML, `mnist_784` (id 554), has 70,000. No source matches
  T-JEPA's own count, so the row cannot be pinned (fails R2(b)); that is the **sole**
  reason. Its 784 tokens are not a reason (R2: token count is not an admission
  criterion), though they would make it a certain gate-3 ejection. If the user wants it in
  the pool, the dataset version and row count must be settled before P0 (Flag 17).
- **Substitutions.** None. Every alternate named in experiment-design §1 is in the pool
  (StarLightCurves, Wafer, TwoPatterns, Crop, MelbournePedestrian, SpokenArabicDigits,
  SC-B/C and the 12-class view); the "next-cheapest T-JEPA tabular sets" resolve to
  `higgs` and `aloi`.
- **Rows that carry a feasibility warning** (admitted anyway, per R2): `spokenarabicdigits`
  has 299 tokens and `aloi` has 128, against the 64-token envelope of 01 §7 (Flags 14, 18);
  `starlightcurves`, `wafer` and `twopatterns` have only 900 train samples, and for
  `starlightcurves` N = 1,024 exceeds that (Flag 15).

---

## 2. Acquisition: sources, loaders, licenses, pinning

**Why keyless-only sources.** `research/constraints.md` forbids paid/metered APIs and new
credentials. Every source below is plain keyless HTTPS, auto-downloadable from code, and
every byte that lands on disk is hashed into a manifest (§8) on first download
(trust-on-first-use, then pinned forever — a later re-download that hashes differently is a
hard failure, not a silent refresh).

**Download status (2026-11-18; Flag 32).** The raw trees of all 20 dataset rows of §1b.2
are on disk: 9 time series, 5 audio rows, 5 tabular rows and `cifar100`. The 17 smoke rows
are μ cells over `cifar100` and have no raw tree of their own. The raw zone measures
≈ 5.6 GB, against the 30 GB dataset cap. The downloads cache (§7) adds ≈ 2.6 GB, which is
mostly the retained SpeechCommands archive. Each raw tree passed its fetch-time checks
and was hash-pinned on that download (TOFU). Plan Task 14 Step 2 therefore *verifies* the
manifests (§8.2 checks 1–4) instead of downloading. The final processed builds are made in
the Task 14 data pass, so that late edits to helper modules do not force repeated
rebuilds.

### 2.1 Time series — UCR/UEA 2018 archives

- **Loader (pinned):** `aeon.datasets.load_classification(name, extract_path="data/raw/ucr_uea")`,
  which fetches the per-dataset zip from `https://timeseriesclassification.com` over HTTPS.
  Why aeon and not the monolithic `UCRArchive_2018.zip`: the per-dataset zips need no
  archive password, download only the ~50 MB we use, and aeon returns the archive's
  **default train/test split exactly as published** — which we must preserve. The
  monolithic zip (password published on the archive's own page) is the pre-listed fallback
  if the per-dataset endpoint breaks.
- **The fetch path as implemented (Phase 1 Task 7 fix round, `ts_common.fetch_aeon`;
  supersedes the network half of the bullet above; Flag 33).** aeon 1.6.0 now only
  *parses*. The download is ours, in this order:
  1. the Zenodo record id comes from aeon 1.6.0's pinned table
     `aeon.datasets.tsc_datasets.tsc_zenodo` (for example FordA = 11191164). aeon 1.6.0
     itself downloads from these Zenodo records, not from the archive host;
  2. the keyless Zenodo record API, `https://zenodo.org/api/records/<id>`, lists every
     file of the record with its `size` and `checksum` (`md5:<hex>`);
  3. each file is fetched with `download.fetch_url`, which is resumable and caches in
     `data/downloads/zenodo-<id>/` (§7);
  4. each cached file's size and md5 are checked against the record. A mismatch deletes
     the cached file and aborts, so the next call refetches cleanly;
  5. only after *all* files pass are they copied into the raw partial directory,
     `<raw>/<Name>/`;
  6. **both** the TRAIN and the TEST file must parse with aeon;
  7. only then does the registry hash the tree and pin it (TOFU, §8.2 check 1).

  *Why.* aeon 1.6.0's own downloader truncated 5 of the 9 time-series datasets without
  any error on the slow link. It reads until `read()` returns empty bytes, and CPython's
  `http.client` returns 0 bytes on a dropped connection without raising
  `IncompleteRead`, so a cut-off file looked like a finished one. The old fetch also
  parsed only the train split, so TOFU pinned the truncated hashes, and those raw trees
  had to be quarantined and fetched again. Checking against the publisher's own size and
  md5, and parsing both splits before hashing, closes both holes. The manifest's
  `source_url` is the Zenodo record.
- **Disk (measured 2026-11-18; Flag 34).** The nine time-series raw trees take **347 MB**,
  not the ~50 MB estimated above. Two records also ship the archive's variants:
  SpokenArabicDigits its `_eq` files and MelbournePedestrian its `_nmv` files. They are
  fetched and kept so that the raw tree is the record as published. Only the default files
  are read.
- **Version pin:** the "2018" archive versions of FordA, ElectricDevices, PenDigits and the
  six time-series alternates of §1b (StarLightCurves, Wafer, TwoPatterns, Crop,
  MelbournePedestrian from the UCR 2018 archive; SpokenArabicDigits from the UEA
  Multivariate 2018 archive), the only published versions on that host. The raw `.ts` files are kept immutable in
  `data/raw/`; their sha256 goes in the manifest.
- **License note:** the archive is free for research use; it carries no OSI license text.
  We record the archive's citation request in the manifest and cite the archive in the
  paper per its page (no arXiv ID is cited for it here, per the citation rule: only IDs
  already in `research/`).
- **Published counts to assert at download** (from experiment-design §1, re-verified at
  download and recorded in the pre-registration): FordA 3,601/1,320, len 500, 2 classes;
  ElectricDevices 8,926/7,711, len 96, 7 classes; PenDigits 7,494/3,498, 2 ch × len 8,
  10 classes. A mismatch aborts the pipeline and triggers the alternate-slot procedure.
- **Alternates' counts, verified 2026-11-09 (Phase 1 Task 3, metadata only).** From
  `https://timeseriesclassification.com/aeon-toolkit/metadata.csv` (the file behind
  `aeon.datasets.get_dataset_meta_data`) and each dataset's page
  `description.php?Dataset=<name>` on the same host; both agree for every row:

  | Dataset | Train / test | Length | Channels | Classes | Irregularity |
  |---|---|---|---|---|---|
  | StarLightCurves | 1,000 / 8,236 | 1,024 | 1 | 3 | none |
  | Wafer | 1,000 / 6,164 | 152 | 1 | 2 | none |
  | TwoPatterns | 1,000 / 4,000 | 128 | 1 | 4 | none |
  | Crop | 7,200 / 16,800 | 46 | 1 | 24 | none |
  | MelbournePedestrian | 1,194 / 2,439 | 24 | 1 | 10 | missing values (aeon: `univariate_missing_values`) |
  | SpokenArabicDigits | 6,599 / 2,199 | 93 (maximum; series are unequal) | 13 | 10 | unequal length (aeon: `multivariate_unequal_length`) |

  The same file confirms the primaries (FordA 3,601/1,320/500/2, ElectricDevices
  8,926/7,711/96/7, PenDigits 7,494/3,498/8/10 with 2 channels). SpokenArabicDigits'
  page says 8,800 clips in the UCI original, but the archive's split holds 6,599 + 2,199 =
  8,798, so the archive dropped two; the archive's numbers are the pinned ones. Its
  metadata `Length` of 93 is the maximum, not a constant (R4b).

### 2.2 Audio

- **SpeechCommands v2** — loader: `torchaudio.datasets.SPEECHCOMMANDS(root="data/raw/", download=True)`
  (fetches `speech_commands_v0.02.tar.gz`, ~2.4 GB; torchaudio verifies its built-in
  checksum — we additionally record our own sha256). *As implemented (Phase 1 Task 8
  fix round, the resumable-download ruling; Flag 29):* the archive is fetched with
  `download.fetch_url` from the official `download.tensorflow.org` bucket. It is
  resumable, which a 2.4 GB transfer on a 50–650 KB/s link needs, and it is checked
  against the sha256 in torchaudio's own checksum table. It is then extracted with
  `tarfile`. The `SPEECHCOMMANDS` class is not called at all, which supersedes "the class
  is used for the download/extract and for enumerating files" below. Each SC row has its
  own raw directory, and the later rows are filled from the first by hard links (§7).
  **`AUDIO_BACKEND = "torchaudio"` (decided 2026-11-09, 06 §1.2): the class is used for
  the download/extract and for enumerating files, but never for decoding.** Since
  torchaudio 2.9, `torchaudio.load` (called by `SPEECHCOMMANDS.__getitem__`) requires
  TorchCodec, which we deliberately do
  not install; clips are read with `scipy.io.wavfile.read` and scaled by 1/32768, which
  gives the same float samples as `torchaudio.load(normalize=True)` for int16 PCM. Why
  not add the dependency: it needs system FFmpeg libraries to do what scipy does in two
  lines. **License: CC-BY-4.0** (stated in the
  archive's README; re-verified and recorded at download). **The 35-class variant is
  pinned in writing** here, as review 1 required: all 35 keyword folders are classes; the
  official `validation_list.txt` (9,981 clips) and `testing_list.txt` (11,005 clips) inside
  the archive define val and test; train = the remaining 84,843 clips. The two list files
  are themselves hashed into the manifest — they *are* the split.
- **AudioMNIST** — 30,000 WAV clips, 60 speakers × 10 digits × 50 repetitions. Loader:
  shallow clone of the canonical GitHub repository (expected `soerenab/AudioMNIST`; final
  URL verified at download) at a **pinned commit hash recorded in the manifest when P0 first downloads it**
  (plan Task 14; experiment-design §1: "pinned release/commit"). Why P0 and not gate 3:
  μ is computed from these files and frozen at gate 1, so the commit must be fixed before
  that; gate 3 only re-confirms it. License: the repository ships a license
  file; its identity is re-verified and recorded at download rather than asserted here from
  memory (see Flags). **Recorded at download (2026-11-18; Flag 35): the licence is MIT**
  (the `LICENSE` file of the fetched repository, © 2018 soerenab). That is not
  research-restrictive, so Flag 6's licence swap rule does not trigger. The manifest
  records the licence file, its sha256 and the source commit. The repository also ships
  Python scripts (`preprocess_data.py` and others), which are data, never executed.
  **Split (pinned):** speaker-disjoint — shuffle the 60 speaker IDs with
  `numpy.random.default_rng(0)`, assign the first 12 speakers to test (6,000 clips =
  the 80/20 split the design pins), the next 8 to val (4,000), the remaining 40 to train
  (20,000). Why speaker-disjoint: speaker identity is a shortcut feature; a random
  clip-level split would let the probe read speakers, not digits, and inflate every arm.
- **SpeechCommands variants in the pool (§1b).** `sc35b` and `sc35c` are the SC-B and SC-C
  subsamples of §6 (R8); `sc11` is the 11-class label view of §1b.5. None of them adds a
  download: all three reuse the `sc35` archive, lists and spectrogram cache, and differ
  only in which train indices (`sc35b`, `sc35c`) or which label map (`sc11`) is applied.
  Their definition cites arXiv:1804.03209 (§7.1), verified via the arXiv Atom API.

### 2.3 Tabular — OpenML, pinned by dataset id

- **Loader (pinned):** `sklearn.datasets.fetch_openml(data_id=<id>, as_frame=True, data_home="data/raw/openml")`
  — keyless HTTPS, cached under `data/raw/`. *As implemented (Phase 1 Task 9):*
  `data_home` is the row's own raw directory, `data/raw/<slug>/`, so each dataset's
  sklearn cache (`openml/openml.org/…`) is one raw tree, as the registry requires (§7).
  The dense rows pass `parser="pandas"` explicitly. **Exception: `aloi` (id 1592) is a sparse
  ARFF, for which `fetch_openml` raises with `as_frame=True`** (sklearn 1.9.1,
  `_openml.py:1108`); it is loaded with the explicit call
  `X, y = fetch_openml(data_id=1592, as_frame=False, parser="liac-arff",
  data_home="data/raw/openml", return_X_y=True)` (as implemented, `data_home` is
  `data/raw/aloi/`, as in the bullet's first paragraph), the sparse `X` is densified to
  float32 (108,000 × 128, about 55 MB), and `y` is converted by the **label rule below**
  (Flag 18). The three primary slots are the cheap end of
  T-JEPA's benchmark list (arXiv:2410.05016), restricted to **classification** sets (the
  primary endpoint is probe *accuracy*; regression sets like California Housing are a
  compute-class reference in the design memo, not slot candidates — see Flags) and to the
  ≤ 0.5 A100-h class, which review 1 showed is load-bearing (mid-range T-JEPA sets at the
  honest 3–8× A100→3050 conversion would cost ~10 h/cell and kill the budget).
- **Expected OpenML ids — verified at download against name, row count, and feature
  count, then frozen in the manifest:** Adult = 1590 (48,842 rows, 14 features: 6
  numerical + 8 categorical, 2 classes); Helena = 41169 (65,196 rows, 27 numerical
  features, 100 classes); Jannis = 41168 (83,733 rows, 54 numerical features, 4 classes).
  If any id resolves to different shapes, stop and resolve manually — never auto-accept.
- **The alternates' ids and the full verification table (Phase 1 Task 3, 2026-11-09).**
  Every id below was checked keyless against `https://www.openml.org/api/v1/json/data/<id>`
  (name, version, target, license, status) plus the same API's `data/qualities/<id>` and
  `data/features/<id>` records (instances, feature types, classes, missing values). "Features"
  excludes the target; OpenML's own `NumberOfFeatures` includes it.

  | Slug | OpenML id | Name | Version | Instances | Features (num + cat) | Target | Classes | Missing values |
  |---|---|---|---|---|---|---|---|---|
  | `adult` | 1590 | adult | 2 | 48,842 | 14 (6 + 8) | `class` | 2 | 6,465 cells (`workclass` 2,799, `occupation` 2,809, `native-country` 857), returned as NaN |
  | `helena` | 41169 | helena | 1 | 65,196 | 27 (27 + 0) | `class` | 100 | 0 |
  | `jannis` | 41168 | jannis | 1 | 83,733 | 54 (54 + 0) | `class` | 4 | 0 |
  | `higgs` | 23512 | higgs | 2 | 98,050 | 28 (28 + 0) | `class` | 2 | 9 cells, all in 1 row |
  | `aloi` | 1592 | aloi | 1 | 108,000 | 128 (128 + 0) | `class` | 1,000 (see below) | 0 |

  All five are status `active`, license "Public". Notes: (a) T-JEPA's Table 11 gives the
  name, row count and feature count of Higgs (98,050; 28) but no id; 23512 is the OpenML
  `higgs` whose name, count and feature types match, so the id is pinned by that
  match, not copied from the paper. (b) ALOI's id 1592 is the one the Phase-1 plan took
  from the upstream README; OpenML confirms the name `aloi` and 108,000 rows. (c) ALOI's
  target is typed *numeric* in OpenML (`NumberOfClasses` 0), so OpenML's metadata cannot
  confirm 1,000 classes. 1,000 is T-JEPA's Table 11 figure only.
  **ALOI label rule (pinned; the class order decides the stratified partition, so it is
  part of the frozen input):** `y_f = np.asarray(y).astype(np.float64)`; assert
  `np.isfinite(y_f).all()` and `(y_f == np.floor(y_f)).all()` (every target value is an
  integer); `y = y_f.astype(np.int64)`; assert `np.unique(y).size == 1000`. The class
  index is the rank in `np.unique(y)`, i.e. **ascending numeric order**, and the
  `train_test_split` calls receive this int64 `y`. Why dtype matters: sklearn orders
  classes by `np.unique(y)`, so float, int and string labels (where "10" sorts before
  "2") would give different stratified partitions and therefore a different frozen μ. Any
  assertion failure aborts the download and is flagged; nothing is re-pinned. (d) One Higgs row has 9 missing numeric cells; §3.3's train-median
  rule covers it and the imputation count goes to the manifest.
  **ALOI target repair (Phase 1 Task 9; accepted by review; Flag 28).** The pinned ALOI
  call returns a wrong `y`, so the loader reads the target from the cached ARFF instead.
  - *The bug.* sklearn 1.9.1's sparse-ARFF path allocates the target with `np.empty`
    and then writes only the cells the file *stores*. A sparse ARFF does not store zeros.
    ALOI's target is the numeric class value, so the 108 rows of class 0 are left as
    uninitialised memory. In practice that is denormal garbage such as 1e-310 or 5e-324,
    and it changes from run to run. The label rule above rejects it, as it should.
  - *The repair.* The same cached, md5-verified ARFF is parsed again with the liac-arff
    parser that sklearn itself vendors (`sklearn.externals._arff`, COO form). The
    target column starts as zeros, which is what the format defines for an unstored
    cell, and the stored entries are written into it.
  - *The cross-check.* On every stored cell, the repaired target must equal sklearn's
    `y`. Otherwise the loader raises `IntegrityError`. `X` is still sklearn's densified
    array.
  - The **label rule above then runs unchanged**: integral values, exactly 1,000
    classes, ascending numeric order.
  - *Why this is not a free choice.* It reads the same pinned bytes with the same
    parser and changes only the cells sklearn left undefined. Any other target would
    disagree with the file.
- **License note:** all five are redistributed by OpenML as public datasets; the OpenML
  record's license field is copied into the manifest at download time.
- **Split (pinned):** stratified 80/20 train-pool/test, then a stratified 90/10 train/val
  split of the train pool, both `random_state=0`. The **sizes** are fixed by R7 of §1b.1:
  n_test = round_half_up(0.2·n), n_val = round_half_up(0.1·(n − n_test)). This is
  `sklearn.model_selection.train_test_split(stratify=y, random_state=0,
  test_size=<that integer>)`, **not** a fractional `test_size`, which rounds up and would
  give Adult a test set of 9,769 instead of 9,768 (Flag 23). The resulting counts are in §1b.3.

### 2.4 Anchor — CIFAR-100

- **Loader:** `torchvision.datasets.CIFAR100(root="data/raw/", download=True)` (built-in
  md5 check; our sha256 recorded on top). **`VISION_BACKEND = "torchvision"`** (decided
  2026-11-09, 06 §1.2): `torchvision 0.29.2+cu132` installs beside the benchmarked
  `torch 2.15.0+cu132` without moving it, and `CIFAR100` imports. Had it failed, the
  fallback was `urllib` + `tarfile` + `pickle` on the official archive with the sha256
  recorded on first download. Split: published 50k/10k preserved; val = 5,000
  images stratified out of train (`rng(0)`), train = 45,000.
- **The loader as implemented (Phase 1 Task 9; a recorded deviation; Flag 29).** The
  loader takes the stdlib path that the bullet above names as the fallback, although
  torchvision passed its test.
  1. `download.fetch_url` fetches `https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz`
     (161 MB) into `data/downloads/`. It is resumable and checked against the pinned
     sha256 `85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7`.
  2. That sha256 was computed on the first real download. The same file's md5 equals the
     `eb9058c3a382ffc7106e4002c42a8d85` that torchvision's `CIFAR100` checks, so these
     are the bytes torchvision would have used.
  3. `tarfile` extracts it with `filter="data"`. Every member name is checked before the
     first byte is written: only `cifar-100-python/{train, test, meta, file.txt~}` is
     allowed, and nothing else is extracted.
  4. The pickles are read with the stdlib `pickle` only after the sha256 matched. That
     check is what makes unpickling them safe.

  *Why:* `cifar.py` imports neither torch nor torchvision in Phase 1. The only torch
  imports in the data layer are in the audio helper `spectro.py`, which imports torch and
  torchaudio lazily, inside its functions; the SC and AudioMNIST preps use it.
  torchvision's downloader is also not resumable, and the link ran at about 54 KB/s. The
  bytes, the split and the arrays are the same as the torchvision path's.
  `VISION_BACKEND = "torchvision"` (06 §1.2) stays pinned for any later code that wants
  the class. It is not the Phase-1 loader.
- **Why it exists:** the anchor ties our μ implementation to the theory's validated home
  regime — Drive-vs-Decay ran ViT-S/4 on CIFAR (arXiv:2610.02344). If mediator link L1
  fails *here*, our code is wrong, not the theory. It is outside the 24-cell grid and
  never enters H1–H5 scoring.

---

## 3. Preprocessing and tokenization, per domain

**Why tokenization is specified in the data doc and frozen at gate 1.** The tokenizer and
mask distribution are *inputs to μ*, not downstream conveniences (experiment-design §2).
Everything in this section is part of the gate-1 freeze: code-hashed and timestamped before
the first GPU run. The recipes are deliberately boring — mask-design science is explicitly
another paper's job (gap 6/9), and exotic choices here would just widen the forking-paths
surface review 1 attacked.

A shared convention across domains: **normalization statistics are always computed on the
train split only** and stored in the manifest, then applied identically to val and test.
Computing them on all splits would be a (mild, classic) leak.

### 3.1 Time series

| Step | Pinned choice | Why |
|---|---|---|
| Normalization | Per-series, per-channel z-normalization (mean 0, std 1 over the series' own samples; ε = 1e-8). *Pinned in Phase 1 Task 7 (Flag 34):* `(x − mean) / (std + 1e-8)`, population std (ddof 0), so ε sits next to the std. A constant series (`ptp == 0`) maps to **exactly 0**: the explicit mask stops the rounding residue of `x − mean` from surviving as noise of size ~1e-8 | The UCR convention; idempotent on the (mostly pre-normalized) UCR 2018 data, and makes the three TS slots commensurable for μ's correlation spectra |
| NaN / length guard | Assert: no NaN/Inf, all series equal-length per dataset — **except** the two pool rows with a pinned rule: `melbournepedestrian` (NaN, rule R4a of §1b.1, interpolate then guard) and `spokenarabicdigits` (unequal length, rule R4b, normalize then pad to L = max train length then guard) | FordA/ElectricDevices/PenDigits are equal-length and complete; the assert catches archive surprises, not expected data. The two exceptions are *expected* data irregularities, so each has one rule stated in advance rather than a guard that would stop the run |
| Patch size, any series | R3 of §1b.1: p = largest of {16, 8, 4, 2, 1} with ⌊L/p⌋ ≥ min(12, L), trailing remainder dropped | One rule that reproduces the three primaries below and fixes the six alternates (worked in §1b.4) without a per-dataset judgment call |
| FordA tokenization | First 496 samples (31 patches × 16), **the trailing 4 samples are dropped**; non-overlapping patch length 16 → **31 tokens** | 500 is not divisible by 16; the design table says "31 tok", which implies truncation — we pin truncation at the end, where FordA's spectral content is least informative (see Flags) |
| ElectricDevices | Patch length 8 → **12 tokens** | As designed (96/8 = 12, exact) |
| PenDigits | Patch length 1 per channel → 8 tokens/channel × 2 channels = **16 tokens**, each token = one (timestep, channel) sample; a learned channel embedding is added to each token (see `01-model.md`) | The design pins "per-channel patches + channel embedding" but not the patch length. With only 8 timesteps, patch 2 would leave 8 total tokens, which degenerates under span masking (one mean-span-4 mask ≈ half the sequence in one block). 16 tokens keeps the pinned mask distribution meaningful and gives μ a richer correlation spectrum. **Red-team cross-check 2026-11-09: `01-model.md` §2.2 pins the same patch length 1 → 16 tokens, and its §3.2 now carries this doc's time-aligned cross-channel masking — consistent.** |
| Mask distribution | Contiguous-span masking in **time**, ratio 0.5, mean span 4 tokens (span lengths ℓ ~ Geometric(1/4) conditioned on ℓ ≤ 8; each span lies wholly inside the sequence because its start is drawn on {0, …, S − ℓ}, so nothing is clipped; "mean span 4" is the nominal 1/p of `01-model.md` §3.2's Geometric(1/4) truncated to [1, 8], realized mean ≈ 3.11; Flag 34); for PenDigits, masked timesteps are masked **in both channels simultaneously**; for any multichannel series, in all C channels simultaneously with C·round_half_up(0.5·T) masked tokens (R5 of §1b.1) | Ratio/span as designed. Time-aligned masking across channels prevents the trivial shortcut of copying the co-located visible channel instead of learning temporal structure |

### 3.2 Audio (both AU slots share one pipeline)

**Why 32×32:** the binding question fixes audio at a *pilot-chosen ≤ 32×32-equivalent*
tokenization; review 1 measured that 64×64 spectrograms would cost 17–21 h/cell and kill
the plan. The pilot procedure that fixes (and freezes) the final choice is §6; the
*parametrization* below is gate-1 frozen.

| Step | Pinned choice |
|---|---|
| Resample | 16 kHz mono (SC is natively 16 kHz; AudioMNIST 48 kHz → `torchaudio.transforms.Resample(48000, 16000)`; verified to run on the pinned `torchaudio 2.11.1+cu132`, 06 §1.2) |
| Duration | Exactly 1.0 s = 16,000 samples; shorter clips zero-padded at the right, longer clips center-cropped |
| Spectrogram | `torchaudio.transforms.MelSpectrogram`: n_fft 1024, win_length 1024 (Hann), hop_length 512, center=True → **32 frames**; n_mels **32**, f_min 0 Hz, f_max 8000 Hz, power 2.0 |
| Log + normalize | `log(mel + 1e-6)`; then per-mel-bin standardization using train-split mean/std (stored in manifest) |
| Storage | float16, shape (32, 32), precomputed **once** to `data/processed/` so training epochs are GPU-bound, not IO-bound (experiment-design §1) |
| Tokenization | 4×4 patches → 8×8 = **64 tokens** |
| Mask distribution | Time×frequency block masking, ratio 0.5, 4×4-token blocks: **two non-overlapping 4×4 blocks** per draw (top-left corners uniform on the 5×5 valid grid, drawn top then left, block 1 then block 2; an overlapping pair is redrawn whole) → exactly 2 × 16 = 32 of 64 tokens masked, every draw (`01-model.md` §3.2, canonical — an exact masked count removes per-batch loss variance and makes the μ-side Monte Carlo cheaper to converge; an earlier draft here sampled blocks until ≥ 0.5 coverage, superseded) |

Arithmetic check for the frame count: with center=True, `n_frames = 1 + floor(16000/512) = 32`. ✓
Empirical check (2026-11-09, pinned torchaudio): the exact `MelSpectrogram` above applied to
`zeros(16000)` returns shape `(32, 32)`. Why this matters: the spectrogram is the
tokenizer's input, so its shape and semantics are gate-1 frozen; using torchaudio's own
transform (rather than a re-implementation) removes a whole class of "our mel differs
from the reference mel" errors. The WAV decoding that feeds it is the `scipy.io.wavfile`
path from §2.2.

### 3.3 Tabular

| Step | Pinned choice | Why |
|---|---|---|
| Numerical features | z-score with train-split mean/std; missing values → train-split median, imputation count recorded in manifest | Boring and standard; quantile tricks would add an unforced degree of freedom to the μ input |
| Categorical features | Stored as integer codes; the literal value `"?"` (Adult) is **its own category**, not missing (OpenML returns it as NaN, so a NaN in a categorical column becomes the level `__missing__`, never imputed). The tokenizer expands each code to a **one-hot raw token** of width **min(n_levels_train, 15) + 1** (R6 of §1b.1 is the exact rule: ties by code order, `__missing__` counted as a level, the last slot pooling every rarer or unseen level): the 15 most frequent train-split levels keep their own slots, all rarer levels share the last (pooled) slot, and categories unseen in train map to that same pooled slot (`01-model.md` §2.2, canonical — μ's data-side spectrum needs an un-learned vector representation, and a bare integer index would impose a fake ordinal structure) | Adult's "?" is informative non-response; dropping or imputing it discards signal and changes published row counts |
| Tokenization | **One token per feature**, FT-Transformer-style: the tokenizer emits a width-1 standardized scalar per numerical feature and the one-hot of the row above per categorical feature; the learned per-feature affine embedding of each is on the family side (`01-model.md` §2.3, §4.2) → Adult 14, Helena 27, Jannis 54 tokens (pool alternates: Higgs 28, ALOI 128) | As designed (T-JEPA semantics, arXiv:2410.05016). Note Jannis' 54 tokens exceeds the design's "TS/tabular cells use ≤ 32 tokens" throughput aside — see Flags |
| Mask distribution | Random feature-subset masking, ratio 0.5 (uniform over features, resampled per step); exactly k = round_half_up(0.5·F) of the F feature tokens, the first k entries of `rng.permutation(F)` (Adult 7, Helena 14, Jannis 27, Higgs 14, ALOI 64) | T-JEPA semantics (arXiv:2410.05016), as designed |

### 3.4 Anchor (CIFAR-100)

32×32 RGB, per-channel standardization with train-split statistics, patch 4 → 64 tokens,
I-JEPA-style multi-block masking at our scale's defaults (arXiv:2301.08243; exact block
geometry pinned in `01-model.md` alongside the μ transcription it feeds). No augmentation
anywhere in this project beyond the masking itself — augmentation policy would be another
untracked knob inside μ's data-side term.

---

## 4. Split construction, mechanically

Every split is materialized as an **explicit index file** (`.json`, sorted integer indices
into the processed arrays, plus the generation seed and library versions), and the index
files are hashed into the manifest. Loaders consume index files; nothing re-derives a split
at run time. This is what makes "pinned split, seed 0" an artifact instead of a promise.

| Dataset | Train | Val | Test | Rule |
|---|---|---|---|---|
| FordA | 3,241 | 360 | 1,320 | published test kept; val = stratified 10% of published train, `rng(0)` |
| ElectricDevices | 8,033 | 893 | 7,711 | same rule |
| PenDigits | 6,745 | 749 | 3,498 | same rule |
| StarLightCurves / Wafer / TwoPatterns | 900 each | 100 each | 8,236 / 6,164 / 4,000 | same rule (val = rhu(0.1·1,000)) |
| Crop | 6,480 | 720 | 16,800 | same rule |
| MelbournePedestrian | 1,075 | 119 | 2,439 | same rule; NaN rule R4a applies before normalization |
| SpokenArabicDigits | 5,939 | 660 | 2,199 | same rule; the val carve is clip-level, so speakers can recur across train and val (Flag 14) |
| SpeechCommands v2 | 84,843 | 9,981 | 11,005 | official list files, hashed; 35 classes |
| SC-B / SC-C (`sc35b`, `sc35c`) | 42,422 / 21,211 | 9,981 | 11,005 | train: stratified subsample, `train_size=rhu(f·84,843)`, `random_state=0`; val and test = `sc35`'s |
| SC 11-class view (`sc11`) | 84,843 | 9,981 | 11,005 | identical to `sc35`; labels merged (§1b.5) |
| AudioMNIST | 20,000 (40 spk) | 4,000 (8 spk) | 6,000 (12 spk) | speaker-disjoint, `rng(0)` over speaker ids |
| Adult / Helena / Jannis | 35,167 / 46,941 / 60,287 | 3,907 / 5,216 / 6,699 | 9,768 / 13,039 / 16,747 | stratified 80/20 then 90/10 of the 80, both `random_state=0`, sizes by round_half_up (R7) |
| Higgs / ALOI | 70,596 / 77,760 | 7,844 / 8,640 | 19,610 / 21,600 | same rule |
| CIFAR-100 (anchor and smoke settings) | 45,000 | 5,000 | 10,000 | published test kept; val stratified from train, `rng(0)` |

Disjointness, class coverage (every class present in every split — for Helena's 100
classes the stratified splitter guarantees it), and exact counts are asserted by the
integrity suite (§8) at every training-run start.

---

## 5. What the μ pipeline (and the H5 controls) consume

This section defines the **data-side interface** of the μ pipeline. The mathematics of
μ = γ/σ itself (arXiv:2610.02344) is specified in `07-mu-estimator.md` (summarized in
`01-model.md` §6.3). It is written from the paper's equations, with the released
Drive-vs-Decay code (`jose-melo/drive-vs-decay`) run as a test oracle rather than
transcribed (Flag 10). Everything here
is gate-1 frozen: part of the code hash, computed at P0 on CPU, before any GPU run.

### 5.1 Inputs per cell (dataset × backbone recipe)

- **Token tensors:** the exact tokenized **train-split** tensors produced by §3's pipeline —
  the same code path training uses, not a re-implementation. Dtype float64 for spectrum
  work (CPU; RAM is ample). The full SpeechCommands train split would be 84,843 × 64
  tokens × 16 dims, about 700 MB in float64, but μ never builds it: the sample cap below
  limits μ's x to 20,000 rows. The largest x μ builds is the CIFAR anchor's, 20,000 × 3,072
  float64 = 492 MB (07 §7.1).
- **Sample cap:** min(n_train, 20,000) samples, drawn uniformly with `rng(0)` and the index
  list hashed. Ten of the 20 datasets exceed the cap (`cifar100`, `sc35`, `sc11`, `sc35b`,
  `sc35c`, `adult`, `helena`, `jannis`, `higgs`, `aloi`); the rest keep all their train rows
  (`audiomnist` has exactly 20,000). Why a cap: μ needs covariance-level statistics;
  20k samples estimate a ≤ 64-token correlation spectrum to far better precision than any
  downstream quantity we compare μ against.
- **Mask draws:** the pinned per-domain mask distribution (§3), sampled with a dedicated
  generator `rng(12345)`, **M = 1,024 draws** per cell, used to estimate the
  visible↔masked cross-correlation statistics the data-side term needs.
- **Predictor-side inputs:** the pinned predictor parametrization of the cell's backbone
  recipe at init — a seeded ensemble of **64 init draws**, mean-aggregated, per
  `01-model.md` §6.3 — supplied by `01-model.md`'s recipe definitions; no data flows
  into this term.

### 5.2 Outputs per cell (consumed by `04-evaluation.md`)

- Primary aggregation: **unstable-mode count** #{i : μᵢ > 1}.
- Pre-listed secondaries (reported, never promoted): max μᵢ, fraction of modes with μᵢ > 1.
- Side-ablated variants for H5: data-side-only μ and predictor-side-only μ (definitions in
  `01-model.md`; they reuse this section's inputs unchanged).
- The raw data-side eigenspectrum per cell — reused by two H5 controls so that "it's just
  the spectrum" is tested against *literally the same spectrum μ saw*: the spectral-decay
  slope and (indirectly) intrinsic dimension; exact control definitions live in
  `04-evaluation.md` §6.
  *Ruled 2026-11-09 (07 §8 item 9):* "the same spectrum" now means the same **data**: the
  same flattened raw-token subsample (same n rows, `rng(0)`). C2 reads `lam_centred`, the
  eigenvalues of that subsample's **centred** covariance, not standardized (07 D2). μ
  itself keeps the uncentred second moment of Eq. 2. The two matrices differ by exactly
  the rank-one mean term: Σ = C + x̄x̄ᵀ.

### 5.3 The medprobe subset (mediator instrumentation)

Each dataset gets a fixed **2,048-sample** subset of its train split (`rng(0)`, indices
hashed), called `medprobe`. Every pretraining run embeds `medprobe` at the pinned snapshot
schedule and SVDs the result (see `04-evaluation.md` §5). Why fixed and shared across all
runs of a cell: rank trajectories are only comparable across arms/seeds if they are
measured on identical samples. 2,048 is large enough for stable spectra of ≤ 256-dim
embeddings and small enough that a snapshot costs seconds (within the budgeted ~3%
mediator overhead, experiment-design §6 row 14). All **primary** train splits exceed 2,048 samples
(smallest: FordA at 3,241). ✓ Four pool alternates do not: StarLightCurves, Wafer and
TwoPatterns have 900 train samples and MelbournePedestrian 1,075. For them `medprobe` is
the **whole train split** (`subset(n, k)` takes `min(k, n)`, plan Task 6), and the same
holds for the μ subsample cap. The mediator spectra on those rows are then estimated from
fewer samples; that is a property of the dataset, recorded in the manifest, not a rule
change (Flag 15).

---

## 6. The audio tokenization pilot: procedure and freeze

**The problem.** The binding question says audio runs at a "pilot-fixed ≤ 32×32-equivalent
tokenization." But the μ pipeline — which depends on the tokenizer — freezes at gate 1,
*before* the pilot (gate 2). Naively "let the pilot pick the tokenizer" would reopen
exactly the garden of forking paths the gate-1 freeze exists to close.

**The resolution (pinned).** The pilot never chooses *how* to tokenize — it chooses, by a
**timing-only rule**, among candidates that were fully enumerated, μ-scored, and frozen at
gate 1. Since μ for every candidate is already on file before the pilot runs, and the
selection rule reads only wall-clock measurements (never μ, never any accuracy), the
choice cannot be bent toward a favorable prediction.

**The frozen candidate list** (all satisfy ≤ 32×32-equivalent: ≤ 1,024 time–freq bins,
≤ 64 tokens; all use §3.2's pipeline unchanged):

| Candidate | Definition | Expected SC pretrain cost (planning, replaced by pilot measurement) |
|---|---|---|
| SC-A (default) | Full SC train split (84,843 clips), 32×32, patch 4 | ~3.7 h/run (experiment-design row 8) |
| SC-B | Same tokenization; stratified 50% subsample of the train split, `rng(0)` | ~1.9 h/run |
| SC-C | Same tokenization; stratified 25% subsample, `rng(0)` | ~1.0 h/run |

Subsampling (not re-tokenizing) is the pre-listed degradation path, exactly as the risk
register specifies ("pilot may subsample SC… instead of re-tokenizing"). Why: shrinking
the sample count leaves the tokenizer — and therefore the *meaning* of the μ prediction —
unchanged; only estimation noise grows. AudioMNIST always runs in full (it is 4× cheaper).

**The measurement (P1, gate 2).** One B1 pretrain run on SC-A, ≤ 30 epochs, measuring
steady-state seconds/epoch after warm-up (and VRAM peak). Projected full-run cost =
80-epoch cap × measured s/epoch + probe overhead; subsample candidates scale by their
sample fraction (verified with one short confirmation run of the chosen candidate only if
a subsample is selected).

**The frozen selection rule (gate-1 text, applied verbatim at gate 3):** choose the first
candidate in the order A → B → C whose projected P4 block (9 pretrain runs + 15 scratch
runs) keeps the **re-budgeted whole-grid total ≤ 180 GPU-h** (decision-memo change 1). If
none does, the **pilot-budget trigger** fires. The trigger is pre-registered and automatic,
but **the switch to the fallback (decision-memo §5) is the user's ruling**, recorded in the
gate ledger (closure Q8, 2026-11-18), not an automatic consequence.

*Amended before the freeze by the user's degradation rule (2026-11-09, second checkpoint;
the test and the order decided by the user on 2026-11-18; `05-experiments.md` G3;
`07-mu-estimator.md` §8 item 13).* Two phrases of the rule above change meaning, and the
A → B → C order does not change:

- "keeps the re-budgeted whole-grid total ≤ 180 GPU-h" is 05 G3's **two-threshold test**:
  (i) the training matrix (experiment-design §6 rows 1–14) ≤ 180 h **and** (ii) the
  all-in projection (the matrix plus the LR sweeps and the fixed-horizon continuations)
  ≤ 240 h. This supersedes fix round 1's reading, in which the all-in projection was
  held to ≤ 180 h;
- "if none does" now hands over to the next level of the degradation rule instead of
  firing the trigger. The A → B → C search runs at L0 (3 tabular slots), then at L1 (one
  tabular slot dropped), then at L2 (also the 2-point LR sweep). The pilot-budget trigger
  fires only if no level has an SC candidate that passes both tests.

The selection still reads timing only. SpeechCommands shrinks first: the rule nests SC
inside each level, so SC is subsampled before a tabular slot is dropped. The user approved
that order on 2026-11-18 (05 G3 says why).

**The freeze record (gate 3).** The pre-registration appends: chosen candidate, measured
s/epoch, projected block cost, re-budgeted grid total, and the (already-filed) μ values of
the chosen candidate marked as *the* audio predictions. After gate 3, re-tokenization or
re-subsampling is prohibited; any violation is a pre-registration deviation and must be
reported as such in the paper.

---

## 7. Download and caching layout under `data/`

Everything lives under the repo's `data/` directory (git-ignored; `06-engineering.md`
covers backup). Three zones with different mutability rules:

*Superseded tree (pre-G1 docs sync; Flag 32).* The tree directly below is the design-time
sketch, kept for the record. The layout the registry actually writes, checked against
`data/` on 2026-11-18, is the second tree. Its rules (i)–(iii) are the same.

```text
data/
├── raw/                      # IMMUTABLE after first download (chmod a-w)
│   ├── ucr_uea/              #   per-dataset .ts files via aeon
│   ├── SpeechCommands/       #   torchaudio layout (archive + extracted)
│   ├── audiomnist/<commit>/  #   shallow clone at pinned commit
│   ├── openml/               #   sklearn fetch_openml cache (data_home)
│   └── cifar-100-python/     #   torchvision layout
├── processed/                # DETERMINISTIC: delete + regenerate must be byte-identical
│   └── <dataset>/<prep_version>/
│       ├── train.npz  val.npz  test.npz     # tokidx-ready arrays (float16 spectrograms,
│       │                                    #   float32 series/features, int64 labels)
│       ├── splits/{train,val,test}.json     # explicit index files (§4)
│       ├── medprobe.json                    # the 2,048-sample mediator subset (§5.3)
│       ├── mu_subsample.json                # the ≤20k-sample μ subset (§5.1)
│       └── norm_stats.json                  # train-split normalization statistics
└── manifests/
    └── <dataset>.json        # the integrity record (§8) — committed to git
```

The layout as implemented. The registry's contract is **one raw directory per slug**
(`DatasetEntry.raw_subdir`, default the slug), because check 1 hashes exactly that
directory:

```text
data/
├── downloads/                       # resumable-download cache (download.fetch_url):
│   ├── cifar-100-python.tar.gz      #   outside raw/, never hashed, safe to delete
│   ├── speech_commands_v0.02.tar.gz
│   └── zenodo-<record>/             #   one per UCR/UEA Zenodo record fetched by fetch_aeon
├── raw/                             # IMMUTABLE after first download (made read-only)
│   ├── ucr_uea/<slug>/<Name>/       #   <Name>_{TRAIN,TEST}.ts plus the record's _eq/_nmv files
│   ├── speechcommands/<slug>/       #   sc35, sc35b, sc35c, sc11: <word>/*.wav + the two list
│   │                                #   files; later rows hard-linked from the first (§2.2)
│   ├── audiomnist/                  #   the repository at the pinned commit (data/, LICENSE,
│   │                                #   SOURCE_COMMIT, …); its scripts are never executed
│   ├── <tabular slug>/openml/…      #   sklearn's fetch_openml cache, data_home = data/raw/<slug>
│   │                                #   (adult, helena, jannis, higgs, aloi)
│   └── cifar100/cifar-100-python/   #   train, test, meta, file.txt~
├── processed/<slug>/<prep_version>/
│   ├── train.npz  val.npz  test.npz #   arrays x and y, plus cat for tabular (below)
│   ├── splits/{train,val,test}.json
│   ├── medprobe.json  mu_subsample.json  norm_stats.json
│   ├── observed_counts.json         #   counts measured in raw/ before splitting (check 2)
│   └── manifest_extra.json          #   optional: label_map, the tabular schema; merged into
│                                    #   the manifest
└── manifests/<slug>.json            # the integrity record (§8), committed to git
```

**The arrays in each split file (Flag 32).**
- Every dataset has `x` and `y`. `x` is already standardized as §3 says: float16
  spectrograms `(n, 32 mel, 32 frame)`; float32 series `(n, C, L)`; float32 images
  `(n, 3, 32, 32)`, channel-first; float32 numeric features `(n, Fn)`. `y` is int64, dense
  in [0, C).
- A tabular dataset adds `cat`, `(n, Fc)` int64, with the category codes of R6. Its `x`
  is then only the **numeric block**, `(n, Fn)`, z-scored. `Fc` may be 0, as for Helena,
  Jannis, Higgs and ALOI, in which case `cat` has shape `(n, 0)`.
- The column orders of `x` and `cat` are `manifest["tabular"]["numeric_columns"]` and
  `["categorical_columns"]`.
- Training and evaluation code read all arrays of a split with
  `registry.load_arrays(slug, split, data_root)`, which re-hashes the file against the
  manifest. `load_split` returns only `(x, y)`.
- **μ does not read through the registry.** It uses the frozen `src/jepa_mu/mu/reader.py`
  (Flag 38). The reader reads the train split only, with no path to `val.npz`, `test.npz`
  or the split files, and it needs only numpy and the standard library. It checks the
  sha256 of `train.npz` and of the two train-split index files (`mu_subsample.json`,
  `medprobe.json`) against the manifest before it uses a byte, and it parses the very
  bytes it hashed. A test checks that it agrees with `registry.load_arrays` on the fixture.
- There is no array called `num`. The Phase-1 plan's Task 9 interface used that name,
  and the implementation uses `x`.

Rules: (i) `raw/` is written exactly once, then made read-only; (ii) `processed/` is keyed
by `prep_version` (a short hash of the preprocessing code + config — bump it and old
artifacts are kept, never overwritten, so a mid-project preprocessing fix can't silently
mix generations); (iii) `manifests/` is small JSON, committed to git, so the data
provenance travels with the code history and the gate-1/gate-3 freezes are auditable
diffs. RAM note: everything except the two audio sets loads fully into RAM at run start
(31 GB system RAM; the largest non-audio processed file is < 100 MB); audio trains from
the precomputed float16 spectrogram arrays, which also fit in RAM (~220 MB) — the 20 CPU
cores are for tokenization-time preprocessing only, never a training-time bottleneck.

---

## 8. Integrity checks

**Why hashes and not vigilance.** Runs span weeks on a crash-prone laptop
(`research/constraints.md`); the only way "pinned" survives that is if every artifact can
prove its own identity. The manifest is the contract; the check suite enforces it.

### 8.1 Manifest schema (one JSON per dataset, committed)

```json
{
  "name": "FordA",
  "slot": "TS-1",
  "source_url": "https://zenodo.org/records/11191164",
  "loader": "aeon==<version from uv.lock>",
  "retrieval_date": "2026-11-XX",
  "license_note": "free for research; archive citation recorded",
  "raw_sha256": {"FordA/FordA_TRAIN.ts": "…", "FordA/FordA_TEST.ts": "…"},
  "published_counts": {"train": 3601, "test": 1320, "length": 500, "channels": 1, "classes": 2},
  "split_counts": {"train": 3241, "val": 360, "test": 1320},
  "split_sha256": {"train": "…", "val": "…", "test": "…", "medprobe": "…", "mu_subsample": "…"},
  "prep_version": "…",
  "processed_sha256": {"train.npz": "…", "val.npz": "…", "test.npz": "…"},
  "norm_stats_sha256": "…",
  "class_histogram": {"train": "…", "val": "…", "test": "…"}
}
```

### 8.2 The check suite (runs at: first download; gate-1 freeze; every training-run start)

1. **Raw hashes match the manifest** (trust-on-first-use at first download; immutable
   after). Any mismatch is a hard abort — a changed upstream file means the pinned version
   no longer exists, which is an alternate-slot event, never a silent re-pin.
   **What is hashed, per domain (Phase 1 Tasks 8 and 9; Flag 31).**
   - *Default.* A raw tree of ≤ 1,000 files is recorded as the per-file `raw_sha256` map
     (paths relative to the slug's raw directory). A larger tree (SpeechCommands,
     AudioMNIST) is recorded as `raw_tree_sha256`, the sha256 of the sorted
     `"<relpath>\t<sha256>\n"` lines, plus `raw_file_count`. This applies to every
     domain except tabular.
   - *OpenML rows.* These carry a `raw_digest` hook, and `raw_sha256` holds exactly two
     digests:
     - `arff_decompressed_sha256`: the sha256 of the **decompressed** ARFF, so the
       compressor's bytes do not matter;
     - `metadata_projection_sha256`: the sha256 of the canonical JSON of the
       data-defining metadata only. From the description that is `name`, `version`,
       `format`, `file_id`, `md5_checksum`, `default_target_attribute`,
       `ignore_attribute` and `row_id_attribute`. From each feature it is `index`,
       `name`, `data_type`, `is_target`, `is_ignore`, `is_row_identifier` and
       `nominal_value`. `nominal_value` carries R6's
       declared category order.

     The qualities are **not** hashed. `(file_id, md5_checksum)` are pinned per row in
     the loader and asserted at fetch, so the data file is pinned twice over. The rest
     of sklearn's cache is still stored and made read-only.
   - *Why the OpenML exception.* OpenML's cache mixes the data with metadata that the
     publisher may edit without changing one data byte: description text, tags, status
     and recomputed qualities. Hashing every cached file would turn such an edit into a
     forced alternate-slot event on a fresh checkout, months into the study, for a
     dataset that did not change.
2. **Published counts match** the pre-registered table (§1/§2.1) — classes, lengths,
   channels, rows.
3. **Split sanity:** index files hash-match; splits pairwise disjoint; union = full
   dataset; every class present in every split; AudioMNIST speaker sets pairwise disjoint
   (checked from filenames); SC splits exactly reproduce the official list files.
4. **Tensor sanity:** no NaN/Inf; dtypes and shapes as specified; spectrogram arrays within
   plausible log-mel range; label sets dense in [0, C).
5. **Determinism audit (gate 1, once):** delete `processed/`, regenerate, byte-compare
   hashes. This is what certifies that the μ pipeline's inputs are reproducible from
   `raw/` + code alone.
6. **Freeze audit (gate 1):** the sha256 of the full tokenizer + mask + μ-input code path
   and of all manifests is recorded in the pre-registration document with a timestamp —
   this is the code hash the research question's binding wording refers to.

---

## Flags for red-team

**Resolved 2026-11-09 — adjudications in `docs/architecture/99-redteam-report.md`
(§Flag resolutions); body text above reflects the rulings (PenDigits: 01-model now
matches this doc's time-aligned rule; FordA: all docs truncate; audio mask: this doc now
matches 01-model's exact-two-blocks rule).**

1. **PenDigits patch length is not pinned in `experiment-design.md`** ("per-channel
   patches + channel embedding", no number). This doc pins patch length 1 → 16 tokens with
   time-aligned cross-channel masking (§3.1, rationale given). Cross-check against
   `01-model.md`'s PenDigits recipe; if it pinned differently, one of us must move before
   gate 1.
2. **FordA 500/16 is not integral.** The design's "31 tok" implies truncation; we pin
   dropping the trailing 4 samples (§3.1). Verify no sibling doc pads instead of truncates.
3. **Jannis has 54 feature tokens**, contradicting the design's throughput aside that
   "TS/tabular cells use ≤ 32 tokens" (experiment-design §6). VRAM is a non-issue, but the
   tabular timing row (#10) may be optimistic for Jannis; the gate-2 pilot measures it
   anyway, and gate 3 may swap Jannis for a cheaper T-JEPA-list classification set under
   the existing rule. No doc change needed — but the red team should confirm the pilot
   covers Jannis explicitly.
4. **"California-Housing-class" in the design's TAB row is read here as a compute-class
   descriptor, not a slot candidate** — California Housing is a regression set and the
   primary endpoint is probe accuracy, so slots are restricted to classification sets
   (§2.3). If the designers meant it as a literal candidate, the endpoint definition in
   `research-question.md` (probe accuracy, balanced sign) contradicts it; we follow the
   endpoint.
5. **Disk total:** the design's "≈ 7 GB" appears to exclude retained raw archives;
   with the immutable-raw policy the realistic footprint is ≈ 8–9 GB (§1). Harmless
   (≪ 30 GB cap) but the pre-registration should quote the larger number.
6. **AudioMNIST licensing is asserted nowhere upstream** (the design pins only SC's
   CC-BY-4.0). We record the repo's license file at download (§2.2) rather than assert it
   from memory. If the license proves research-restrictive, AudioMNIST must be swapped for
   the pre-listed alternate (SpokenArabicDigits is the nearest audio-adjacent UEA option,
   or the SC 12-class view with its same-source caveat) — red team should decide whether
   that swap rule needs to be in the pre-registration text explicitly. *Closed
   2026-11-18 (Flag 35):* the licence is MIT, so the swap rule does not trigger.
7. **Gate ordering for the audio pilot** (μ frozen at gate 1 vs tokenization pilot-fixed at
   gate 3) is resolved here by pre-listing candidates SC-A/B/C, μ-scoring all of them at
   P0, and a timing-only selection rule (§6). Confirm this matches the decision memo's
   intent for changes 1–2; the pre-registration must contain the candidate table and the
   selection rule verbatim.
8. **Validation splits are this doc's operationalization** — the experiment design mandates
   plateau stopping on "a validation metric" but never constructs val splits. The 90/10
   (TS/anchor) and official/speaker/stratified (audio/tabular) rules in §4 are new pinned
   content; cross-check that `02-training.md`'s plateau rules consume exactly these splits
   and that Arm S's compute cap accounting does not assume the full published train split.
9. **Audio/vision backend decision (Phase 1 Task 1, 2026-11-09).** `AUDIO_BACKEND =
   "torchaudio"` and `VISION_BACKEND = "torchvision"` (06 §1.2), edited into §2.2, §2.4
   and §3.2. The pre-decided rule's pass criteria only checked that
   `SPEECHCOMMANDS` *exists*; `SPEECHCOMMANDS.__getitem__` actually fails without
   TorchCodec, so §2.2 now decodes WAVs with `scipy.io.wavfile`. Red team: confirm that
   this hybrid (torchaudio transforms + download, scipy decode) is acceptable, rather
   than forcing the all-stdlib `AUDIO_BACKEND="stdlib"` branch.
10. **μ mathematics now lives in `07-mu-estimator.md` (Phase 1 Task 2, 2026-11-09).**
    The §5 pointer was updated: oracle, not transcription (07 D14). The data-side inputs
    this section pins are unchanged. Proposed adjudication: `99-redteam-report.md` §6.

**Added 2026-11-09 (Phase 1, Task 3: the candidate pool) — the executor's proposed
adjudications are in `99-redteam-report.md` §6.3. Every item that needs the user is
collected in §1b.6 and in the Task 3 report; the smoke pair (option A or B) is the user's
alone.**

**Ruled by the user 2026-11-09 (gate-1 checkpoint; 07 §8 items 1 and 11; 99 §6.4).**
- Flag 14: `spokenarabicdigits` is kept with R4b's tokenizer.
- Flag 17: MNIST stays out. The "≤ 0.5 A100-h" restriction is replaced by the
  pilot-timing rule, with marked glosses on the binding files.
- Flag 18: `aloi` is kept.
- Flag 20: `sc11` is kept.
- Flag 22: option B. The init-gain rows are added (Flag 25).
- Flag 23: Jannis's exact counts are confirmed.
- Flag 24: the R9 superset is accepted.

The flags below keep their original text.

11. **R3 — one patch rule for every time-series row (§1b.1).** p = the largest of
    {16, 8, 4, 2, 1} with ⌊L/p⌋ ≥ min(12, L), trailing remainder dropped. It reproduces the
    three primaries (FordA 16 → 31, ElectricDevices 8 → 12, PenDigits 1 → 8 per channel),
    so it adds no freedom to the pinned grid, but it *is* new text for the six alternates.
    The floor of 12 tokens is the rule's one free constant; it was chosen to match what
    the primaries already do, and it was fixed before any alternate's length was applied.
    R5 generalizes 01 §3.2's time-aligned masking to C channels (C·round_half_up(0.5·T)
    masked tokens). 01 §3.2 and §2.2 carry the same text.
12. **FordA: "center-crop to 496" (01 §2.2, 01 flag 3) against "drop the trailing 4"
    (03 §3.1, the Task 4 test).** The earlier red-team ruling ("no sibling pads; trailing-drop
    canonical") checked for padding but not for *which side* is cropped, and 01's table
    still said center-crop. Fixed in 01 to trailing drop, which is what 03 §3.1, the
    plan's Task 4 test (`16t:16t+16`) and R3 all say. Red team: confirm no code path or
    other doc keeps the center-crop.
13. **R4a — MelbournePedestrian NaN rule.** Per-series linear interpolation, edges filled
    with the nearest valid value, before z-normalization. An all-NaN series becomes the
    all-zero series after normalization and is counted (`n_all_nan_series`), never
    dropped. Dropping would change the published counts and the split arithmetic; raising
    would stop the run on expected data. Both were considered and rejected. The share of
    NaN series is unknown until Task 7 downloads; if it is large, the interpolated
    series are a different object from "pedestrian counts" and the row becomes a weak
    alternate. That is a property to report, not a reason to change the rule after the
    fact.
14. **R4b — SpokenArabicDigits.** L := max train length (expected 93, asserted, never
    re-pinned); z-normalize on valid samples, then right zero-pad; right-crop anything
    longer (val and test only); per-channel patches; time-aligned masks. Four things to
    check:
    - It yields **299 tokens** (13 × 23), 4.7× the 64-token envelope that 01 §7 sized
      VRAM against, and attention cost grows with the square. Admitted under R2
      (feasibility is gate 3's call) but unlikely to survive the timing rule. A joint-channel
      alternative (23 tokens of width 52) would fit, but it is a different tokenizer and a
      user decision, not an executor's.
    - Time-aligned masks (12 of 23 timesteps, 156 of 299 tokens) make p_tgt 156/299 =
      0.5217, not 0.5 (07 D5: M/T exactly).
    - Masks are unaware of padding, so a mask can land wholly on padded tokens for a short
      series. The data side sees those as zero-mean tokens.
    - If the computed train maximum is not 93, prep aborts at the P0 download, before any
      prediction is filed; the row leaves the pool by a logged pre-freeze deviation, and
      L is never re-pinned (R4b).
    - The val carve is clip-level, and the archive gives no speaker id, so speakers recur
      across train and val. Val is used only for plateau stopping, but this is the leak
      that §2.2 argues against for AudioMNIST. It cannot be fixed without speaker ids.
15. **Small-train alternates.** StarLightCurves, Wafer and TwoPatterns have 900 train
    samples after the val carve, and MelbournePedestrian 1,075. Consequences: `medprobe` and
    the μ subsample are the whole train split (the "all train splits exceed 2,048" claim of
    §5.3 is now primaries-only); and for StarLightCurves N = 1,024 > 900, so the data
    covariance Σ has rank ≤ 900 and at least 124 modes have no support. 07 D7's
    exclusion rule covers zero eigenvalues, and Task 11 must report their count. Red team:
    confirm D7 handles n < N for the unmasked Σ and the masked Σ₁₁ alike.
16. **R6 — exact tabular width rule.** width = min(n_levels_train, 15) + 1; the 15 most
    frequent train levels get slots 0…14 by (count desc, code asc); the last slot pools
    rare and unseen levels. Details this section adds: "code" is the index in the
    ARFF-declared category order with `__missing__` last; `__missing__` counts as a
    level; levels declared but absent from train do not count; with ≤ 15 levels the
    pool slot is allocated but empty in train (a zero-variance coordinate, which 07 D7
    excludes and reports). Adult's expected N is 88; the realized widths come from train.
17. **MNIST not admitted; the "≤ 0.5 A100-h" restriction does not reproduce.**
    - T-JEPA's Table 11 gives MNIST 67,112 samples and no id. OpenML `mnist_784` (id 554)
      has 70,000 rows, but T-JEPA's own count is 67,112; no source matches it, which fails
      R2(b) and is the sole reason for the exclusion (784 tokens, 12× the envelope, is
      not one: R2). Leaving out a pre-listed *category*
      member is recorded here for the user, not decided: adding it after P0 would break
      the "no rows added after P0" rule, so the decision belongs before P0.
    - Separately: experiment-design §1 restricts the tabular slots to the "≤ 0.5 A100-h
      class". T-JEPA's own Table 11 lists pretraining GPU-hours of 0.84 (Adult), 1.03
      (Helena) and 1.27 (Jannis), with Higgs 1.80, ALOI 3.64 and MNIST 4.80. None of the
      primaries meets 0.5 on that table. The restriction is binding research text and is
      not edited here; the pilot (gate 2) replaces every such planning number by a
      measurement on this GPU. That does not make the issue vanish: by Table 11 the
      pool's tabular alternates, Higgs (1.80) and ALOI (3.64), cost *more* than the
      primaries, so gate-3 swaps cannot lower tabular cost. The alternates are a
      robustness fallback, and the stated rationale should not be quoted in the paper.
18. **ALOI (`aloi`, id 1592).**
    - Sparse ARFF: the pinned `fetch_openml(as_frame=True, parser="pandas")` raises for it
      (sklearn 1.9.1 `_openml.py:1108`), so the loader needs the exception in §2.3. Plan
      Task 9's pinned call must follow.
    - OpenML types the target as numeric (`NumberOfClasses` 0). The 1,000-class figure is
      T-JEPA's, not OpenML's. Task 9 follows the label rule of §2.3: assert every value is
      integral and that there are exactly 1,000 distinct values, then `astype(np.int64)`,
      classes in ascending numeric order. The class order matters because sklearn's
      stratified splitter orders classes by `np.unique(y)`; float, int and string labels
      would partition differently and change ALOI's frozen μ. The loader call is spelled
      out in §2.3 (`parser="liac-arff"`, `as_frame=False`).
    - 128 feature tokens is twice the 64-token envelope. Admitted under R2.
    - ALOI is the 108k-row set the earlier text flagged as "borderline vs the ~100k-row
      guideline"; the pool keeps it with that warning.
19. **Higgs (`higgs`, id 23512 v2).** T-JEPA's Table 11 gives name, 98,050 rows and 28
    numeric features but no id. 23512 is pinned because OpenML's `higgs` v2 matches all
    three, and for no other reason. One row has 9 missing numeric cells, covered by
    §3.3's train-median rule.
20. **"SC-v2 12-class view" is an 11-class view.** Warden's 12 classes include a
    `silence` class made of clips cut from the background-noise recordings; this view omits
    it, giving 11 classes. The slug is `sc11`. Also: `unknown` is 63.6% of all clips
    (67,283 of 105,829, derived from Warden's Table 1), so the view is dominated by one
    class and the standard balanced evaluation is not reproduced. Its μ equals `sc35`'s
    by construction (labels are never read), so the row adds no μ information, only a
    different benefit endpoint. Needs the user: whether a row whose μ is a duplicate belongs
    in the pool at all; it is kept because experiment-design §1 names it.
21. **Slugs contain no separators.** R1 forbids `-` and `_` because run ids and cell ids use
    them as delimiters. The Phase-1 plan's Task 8 text says `sc35-b`/`sc35-c`; the pool
    says `sc35b`/`sc35c`. Tasks 4–9 and 13 follow the pool.
22. **Smoke rows are provisionally option A (07 §8 item 1).** Setting values are 07 D13's,
    verbatim; the slugs map one-to-one to 07's oracle keys (`cifar100ctx20` ↔ `smoke_c020`
    … `cifar100ctx85` ↔ `smoke_c085`, table in §1b.5), so Tasks 5 and 13 can join the two. `cifar100ctx85` is the anchor's own configuration and must
    reproduce `cifar100` bit for bit (Task 13 may assert it). Their p_tgt is computed at
    P0 from the 1,024 draws (07 D5), not asserted here. If the user chooses option B,
    init-scale rows are added to this table before the freeze; nothing here pre-empts that.
23. **Split sizes use round_half_up, not sklearn's ceil.** 03 §2.3 previously said
    `train_test_split(stratify=y, random_state=0)` with fractional sizes. sklearn rounds a
    fractional test size *up* at both stages, which would give Adult 35,165 / 3,908 / 9,769
    instead of the pinned 35,167 / 3,907 / 9,768, and Helena 46,940 / 5,216 / 13,040
    instead of 46,941 / 5,216 / 13,039 (Jannis, Higgs and ALOI agree either way). §2.3 now
    states R7. The earlier §1 table's approximate Jannis row, "~60,288 / ~6,699 /
    ~16,746", is replaced by the exact 60,287 / 6,699 / 16,747.
24. **R2 and R9 are new rules, and R9 goes beyond 05.** R2 (admission) defines what may
    enter the pool: named by the design or a T-JEPA classification set with test n ≥ 1000,
    every count matching a keyless source, no free tokenizer choice, and explicitly *no*
    token-count or cost test (gate 3 does that). R9 computes μ with B1, B2 and B3 for
    every non-smoke row, including the anchor, whereas `05-experiments.md` trains the
    anchor with B1 and B3 only (so `cifar100__b2` has a μ prediction and no training run).
    That is CPU-cheap and keeps Task 13's rule uniform, and the extra row feeds no
    hypothesis (the anchor is outside H1–H5), but it is more than 05 states. Red team:
    accept the superset, or restrict the anchor to b1 and b3 and make that a Task 13
    special case.

**Added 2026-11-09 (Task 3b, writing in the gate-1 rulings).**

25. **Ten init-gain smoke rows, `cifar100pis0002` … `cifar100pis1000` (§1b.5).** They
    carry option B of 07 §8 item 1.
    - Each has role `smoke`, B1 only, and the anchor's data side.
    - The slugs follow R1 (`[a-z0-9]+`). The four digits are the nominal std in
      hundredths, and the 07 keys `smoke_pis0002` … `smoke_pis1000` mirror the mask
      grid's `smoke_c0NN`.
    - The pool grows from 27 to 37 rows, and the predictions CSV from 67 to 77 lines.
    - `cifar100pis0002__b1` must equal `cifar100__b1` bit for bit, apart from the
      role-specific fields.
    - The mask-ratio rows stay, now report-only.
    - §5.2's C2 sentence is corrected for the centred spectrum (07 D2).
    - Proposed adjudication: `99-redteam-report.md` §6.4.

**Added 2026-11-09 (Task 3b fix round 1, the user's second checkpoint).**

26. **§6's SC rule now nests inside G3's degradation rule.** The user ruled that when the
    pilot projects over 180 h, G3 first drops to 2 tabular slots and then cuts the LR
    sweep to 2 points (`05-experiments.md` G3; 07 §8 item 13). §6's A → B → C rule is
    unchanged inside each level. Its "if none does" now moves to the next level, and its
    total is the all-in projection. Running SC inside each level, so that SC is
    subsampled before a tabular slot is dropped, is an executor pin (07 Flag 30). After a
    drop, the dropped slot's μ rows stay in the pool and in `predictions-v1.csv`: filed
    rows are never removed. Proposed adjudication: `99-redteam-report.md` §6.4.

    *Fix round 2 (user decisions of 2026-11-18):*
    - The total is now the two-threshold test (matrix ≤ 180 h and all-in ≤ 240 h), not
      the all-in projection ≤ 180 h.
    - The SC nesting is user-approved and no longer an executor pin.
    - §1b.2 now pins how an alternate replaces a primary, including gate 3's TAB ID rule.
      That rule is an executor pin, for user confirmation at the G1 checklist
      (**confirmed by the user, 2026-11-18**; Flag 38).

**Added 2026-11-18 (pre-G1 docs sync: the data-layer findings of Phase 1 Tasks 7–9 and
the round-2 re-review's Minors). Every item below was already ruled by the user or the
controller; this round writes it in. Adjudications: `99-redteam-report.md` §6.4
lines 43–44 (flag 27) and §6.5 (flags 28–37).**

27. **§1b.2 — two corrections to the replacement rule.**
    - *TAB ID trigger.* The trigger now fires when fewer than two feasible tabular rows
      remain. The earlier "two primaries infeasible and only one replacement" fired it
      in a case that still keeps two rows (05 Flag 14).
    - *Audio has no download-failure replacement.* `sc35b`/`sc35c` are reserved for §6.
      `sc11` shares `sc35`'s clips, so an `sc35` failure takes it down too. `audiomnist`
      has no alternate of its own, and an SC view would duplicate a dataset. So an audio
      failure leaves one dataset, and trigger 2 fires. The "`sc11` replaces `sc35`"
      sentence is annotated as a case that cannot arise.
28. **§2.3 — ALOI target repair.** sklearn 1.9.1 leaves class-0 targets uninitialised
    (`np.empty`, and a sparse ARFF stores no zeros). The loader re-reads the target from
    the same cached ARFF with sklearn's vendored `_arff`, starting from zeros, and
    cross-checks every stored cell against sklearn's `y`. The Flag 18 label rule then
    runs unchanged. The review verified the cause in sklearn's source and accepted the
    repair. Plan Task 9's pinned call is unchanged apart from `data_home`, which is the
    row's own raw directory (§2.3); only `y` is replaced.
29. **§2.2 and §2.4 — stdlib download paths (a deviation from the backend pins).**
    - CIFAR-100 uses the urllib (`fetch_url`) + `tarfile` + `pickle` path although §2.4
      and 06 §1.2 pin `VISION_BACKEND = "torchvision"`. The bytes are the same: the
      pinned sha256 `85cd44d0…77a7`, whose md5 equals torchvision's `eb9058c3…`. The
      tar members are whitelisted, and nothing is unpickled before the sha256 check.
    - SpeechCommands likewise uses `fetch_url` + `tarfile`, not the `SPEECHCOMMANDS`
      class. That was the Task 8 resumable-download ruling.
    - Reason, for both: resumability on a slow link. For CIFAR also: `cifar.py` imports
      no torch. The SC prep does use torch and torchaudio, lazily, through
      `spectro.py`.
    - Red team: confirm that "same bytes, different downloader" is acceptable under the
      backend rule. If it is not, the alternative is torchvision's non-resumable
      download of the same file.
30. **R6 — category codes follow the declared order.**
    - The code is the index in the OpenML features record's `nominal_value` list. It is
      not pandas'/sklearn's sorted, observed-only order, which the earlier wording "as
      returned by `fetch_openml`" implied.
    - Declared-but-unused levels keep their codes, with a train count of 0.
    - `__missing__` is last, and only where a NaN occurs.
    - Observed ⊆ declared is asserted.
    - n_levels_train is the number of codes with a train count > 0.
    - Controller ruling after the Task 9 review found the first implementation coded by
      sorted order. The tabular rows were re-versioned before any manifest was committed.
31. **§8.2 check 1 — the raw-hash scope for OpenML rows.** These rows use a per-entry
    `raw_digest` hook: the sha256 of the decompressed ARFF plus the sha256 of a canonical
    projection of the data-defining metadata (the fields listed in check 1). Qualities
    are excluded. `(file_id, md5_checksum)` are pinned per row. Other domains are
    unchanged. The reason: publisher-editable OpenML metadata would otherwise force an
    alternate-slot event on a fresh checkout. Controller ruling; 06 §2.1 records the
    registry hook.
32. **§7 — the layout tree was stale, plus the array keys and the download status.**
    - The real layout is one raw directory per slug: `ucr_uea/<slug>/<Name>/`,
      `speechcommands/<slug>/`, `<tabular slug>/openml/…`,
      `cifar100/cifar-100-python/`, and the `downloads/` cache with `zenodo-<record>/`.
      It was checked against `data/` on 2026-11-18.
    - The processed arrays are `x`, `y` and, for tabular, `cat`, read through
      `registry.load_arrays`. No doc used the plan's `num`, and the new §7 text says so.
    - All 20 raw trees were downloaded on 2026-11-18 (raw ≈ 5.6 GB ≤ 30 GB cap; §2
      intro). This supersedes Flag 5's "≈ 8–9 GB" estimate only for the raw zone. The
      full footprint is still measured at the Task 14 data pass.
33. **§2.1 — the time-series fetch path.**
    - aeon parses only. The download runs: Zenodo record API → `fetch_url` (resumable,
      cached in `data/downloads/zenodo-<id>/`) → size and md5 checked against the
      record → copy into the raw partial → both TRAIN and TEST parsed → only then TOFU.
    - Reason: aeon 1.6.0's downloader truncated 5 of the 9 datasets without any error,
      because CPython's `http.client` returns 0 bytes on a dropped connection without
      `IncompleteRead`. TOFU had pinned the truncated hashes.
    - Controller ruling (Task 7 fix round); 06 §2.1 note (3) and 06 Flag 12.
34. **§2.1, §3.1 and R4a — four measured or pinned details.**
    - The time-series disk use is 347 MB measured, not ~50 MB. Two records include
      variants: SpokenArabicDigits `_eq` and MelbournePedestrian `_nmv`.
    - The z-normalization is `(x − mean)/(std + 1e-8)` with ddof 0. A constant series
      (`ptp == 0`) maps to exactly 0.
    - MelbournePedestrian's two ragged test series (lengths 9 and 21) are NaN-padded to
      L = 24 and filled by R4a. These are test rows only, so no frozen μ value moves.
    - All three are controller rulings deferred from Task 7.
    - §3.1's "mean span 4" now points to 01 §3.2, where it is the nominal 1/p, with a
      realized mean of ≈ 3.11 (01 Flag 19; an executor reading, **confirmed by the user at
      G1, 2026-11-18**; Flag 38).
35. **§2.2 — the AudioMNIST licence is MIT** (the `LICENSE` file in the fetched
    repository, © 2018 soerenab). Flag 6's licence swap rule does not trigger, which
    closes Flag 6's open question. The licence goes into the pre-registration (plan
    Task 15). **User-confirmed at the G1 checklist (2026-11-18); Flag 38.**
36. **§1b.4 — the anchor's p_tgt is ≈ 0.428, not ≈ 0.435** (added with item F of the same
    sync, after the Task 5 review's derivation).
    - *The exact value.* The exact expectation is 0.428373. The target-block size is 4×3
      with probability 17/33 and 3×3 with probability 16/33, and the union coverages
      are 0.393285 and 0.461398.
    - *What P0 files.* The pinned `rng(12345)` stream gives 0.42589, which is what P0
      files.
    - *Where ≈ 0.435 came from.* It was the oracle's 40-batch estimate, high by +1.4 SD.
      The mask-grid range "0.4353–0.4365" is that same size mix seen seven times.
    - *What changes.* Only the quoted numbers change. p_tgt stays "realized, computed at
      P0", and no rule moves. 07 Flag 33 has the derivation and its knock-ons.

37. **§8.2 check 1 — the OpenML metadata projection gains `format` and `is_row_identifier`
    (pre-G1 docs batch 2; the data-helper review, commit `89b2ad3`).** The field list above
    was missing two fields that `tabular.py` now hashes: `format` (from the description) and
    `is_row_identifier` (per feature).
    - *Why they belong.* Both define the data. `format` says how the file is encoded
      (ARFF, sparse or dense), and `is_row_identifier` marks a column that is an ID and not
      a feature. A change to either changes which columns the loader keeps or how it reads
      them, so a publisher edit to either is a real data change, not noise. The projection
      stays "data-defining metadata only", and the qualities, tags and status are still out.
    - *Consequence.* `metadata_projection_sha256` takes a new value for every OpenML row.
      A manifest written under the narrower projection will not match the code and
      must be regenerated. The array-side rules (R6, the splits) do not change.
    Adjudication: `99-redteam-report.md` §6.5 line 24.

**Added 2026-11-18 (pre-G1 docs batch 3: the user's G1-checklist decisions, the reader
path and two corrections; adjudication in `99-redteam-report.md` §6.4 line 47 and §6.5
lines 25–26).**

38. **User confirmations, the reader path, and the sample-cap sentence.**
    - *User confirmations (G1 checklist, 2026-11-18; ledger entry 5).* The user
      **confirmed** the TAB ID rule (§1b.2; 05 G3) and the AudioMNIST licence recorded as
      MIT (§2.2, Flag 35), so the licence swap rule does not trigger. The user also
      confirmed the time-series span, which §3.1 points to (01 §3.2, Flag 19). The marks
      "executor pin, for user confirmation" in §1b.2, Flag 26 and Flag 34 now say so. No
      rule changed.
    - *§7: μ reads through the frozen reader.* μ's training data comes through
      `src/jepa_mu/mu/reader.py`, not `registry.load_arrays` (controller ruling, Task 13
      fix round 1; commit `71d63f4`). Why: the registry route had put `registry.py`,
      `splits.py` and sklearn into the gate-1 frozen closure, and any later data-layer fix
      would then have failed Phase 2's `verify --hash-only`. The reader checks every file's
      sha256 against the manifest, and the manifests are themselves frozen, so the bytes μ
      reads stay pinned. The registry is still what training and evaluation use.
    - *§5.1: "only SC exceeds the cap" was wrong (the pre-run reviewer).* Ten of the 20
      datasets have more than 20,000 train rows: `cifar100` (45,000), `sc35` and `sc11`
      (84,843), `sc35b` (42,422), `sc35c` (21,211), `adult` (35,167), `helena` (46,941),
      `jannis` (60,287), `higgs` (70,596) and `aloi` (77,760). The numbers are the
      manifests' `split_counts`. The code was right all along: it takes `min(cap, n_train)`.
      No other doc repeated the claim.
    - *Polish.* Flag 26's "flags 28–36" now reads "28–37", and one hand-wrapped line of
      Flag 37 was re-wrapped.

**Added 2026-11-18 (clean-room tokenizer clarifications; adjudication in
`99-redteam-report.md` §6.5 line 29).**

39. **Clean-room tokenizer clarifications, 2026-11-18 (§1b.1, §1b.2, §1b.4, §3.3, §7).** An
    independent implementation of `tokenizers.py`, written from 01 §2, 03 §1b, §3 and §7,
    07 D2 (lines 585–664), the data manifests and the real train arrays (opened read-only;
    no μ computed), matched production byte for byte on all 37 pool slugs
    (`docs/audits/cleanroom-tokenizers-2026-11-18.md`, Phase A; §4 fixes 4 and 6 to 13). Each edit
    records what production already does, and no rule changes.
    - *The manifest does not store widths (§1b.1).* The text said the realized widths were
      "written to the manifest". The manifest stores `levels` and `train_level_counts`, and
      `spec_for` derives the widths and the code→slot map from them. §1b.1 and §1b.4's Adult
      sentence now say so. Adult's realized N is 88, because every declared level occurs in
      train (`Holand-Netherlands` once).
    - *The stale clause (§1b.1).* The tie-break bullet still said "as returned by
      `fetch_openml`", which the next bullet already replaces (Flag 30). It now points to
      that bullet.
    - *An undeclared code (§1b.1).* `tokenize` raises on a code outside the declared range.
      The loader cannot emit one.
    - *N and the layout (§1b.4, §7).* N counts each token's own width with no padding.
      `flatten` returns C-contiguous float64. The stored array layouts are stated.
    - *R3's (C, L) (§1b.1), the smoke rows' tokenizer (§1b.2) and the §3.3 Tokenization
      row* ("embedding lookup" contradicted the one-hot rule) are reworded.
    - *Not in this doc.* Fix 5 of the report, the sentence for 07 D2, is 07's to carry.

**Added 2026-11-18 (clean-room mask clarifications; adjudication in
`99-redteam-report.md` §6.5 line 31).**

40. **Clean-room mask clarifications, 2026-11-18 (§1b.4).** An independent implementation of
    `masks.py` matched production on all 37 mask rows
    (`docs/audits/cleanroom-masks-2026-11-18.md`, §7 fixes 9 to 11). Each edit records what
    production already does, and no rule changes.
    - *Time series.* The table said "geometric span lengths, clipped to the sequence".
      Nothing is ever clipped, because the start is drawn on {0, …, S − ℓ}. It now says
      ℓ is conditioned on ℓ ≤ 8 (01 Flag 19) and that every span lies inside the sequence.
    - *Audio.* The corners are drawn top then left, block 1 then block 2, and an
      overlapping pair is redrawn whole (01 Flag 27).
    - *Tabular.* The k masked tokens are the first k entries of `rng.permutation(F)`. The
      alternative `rng.choice(F, k, replace=False)` has the same distribution and a
      different stream.
    - *Authority.* 01 §3.2 stays the canonical statement of the algorithms. This table
      carries the same wording and no more.

**Added 2026-11-18 (docs batch 5 fix round 2; adjudication in `99-redteam-report.md` §6.5
line 35).**

41. **§3.4's fallback sentence — the trigger fires, the switch is the user's ruling.** The
    frozen selection rule said that if no candidate fits, "the project switches to the
    fallback per decision-memo §5 — that outcome is also pre-registered, not a judgment
    call". The user's answer to closure Q8 (2026-11-18) is that every fallback switch is the
    user's ruling. The trigger still fires on its own, and the selection rule is unchanged.
    Only the sentence about who switches changed. No rule or μ byte changes.

**Added 2026-11-30 (paper-drafts review; adjudication in `99-redteam-report.md`,
"Adjudications 2026-11-30 (paper-drafts review)", ADJ-2).**

42. **§1b.3's preamble said every val split is carved from the published train split.** It
    said "val is never published and is carved from the published train split by R7". Its
    own table, §2.2 and §4 say otherwise for three groups:
    - SpeechCommands uses the official `validation_list.txt` (9,981 clips), a published val;
    - AudioMNIST publishes no split, and its val is the 8-speaker block (4,000 clips);
    - the tabular sets publish no split, and R7 carves test and then val from all rows.

    The binding statement is prereg §10.7, "The validation split" ("03 §4's"), which lists
    exactly these per-domain rules, and the code and the data manifests follow it (`sc35`
    val 9,981, `audiomnist` val 4,000, `forda` val 360, `adult` val 3,907). Only the
    preamble was wrong. It now lists the rule by what each source publishes. No split, count,
    index file or hash changes. The paper's Methods Table 1 caption already follows the
    table.
