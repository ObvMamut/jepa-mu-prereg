# Clean-room fidelity check: `src/jepa_mu/data/tokenizers.py`

Branch `phase1-p0`, 2026-11-18. Checker: an independent agent, no subagents.

**Object checked.** `tokenizers.py` sha256
`c80ab757633ab6baf15df7c227345ecd3181653f39cd012d94f86a6d81f34dbf`, last changed in
`68f06ab`. It was unchanged for the whole session; HEAD at the end was `d3f98e8`. The
spec line numbers below are those of HEAD `d3f98e8`, where 01, 03 and 07 are clean.

**Verdict: Production matches spec. No (b) defect. The spec is underdetermined in 12
places.**
- On every in-contract input, production equals the oracle byte for byte: all 37 pool
  slugs plus 8 synthetic tabular manifests, on geometry, the index map, `Tokens`, and
  `flatten` after the dtype cast.
- The three Phase-A mismatches are an unpinned output dtype (a), an unpinned
  undeclared-code policy (a), and an over-lenient oracle (c).
- The two layouts that move μ's bytes most, the image and spectrogram patch orders, are
  pinned **only** in the Phase-1 plan and the module docstring, not in 01 or 03. §4
  moves them into 01 §2.2.

Contents:
- §A: Phase A, as recorded before Phase B;
- §A.1: **item 1**, the per-slug table;
- §2: **item 2**, the ambiguities;
- §3: **item 3**, the Phase B classifications;
- §4: **item 4**, the wording fixes.

## Phase A (blind). Recorded 2026-11-18T14:17+01:00, before any Phase B step

**What was read.** 01 §2 (lines 79–127), 03 §1b (111–571), §3 (833–898) and §7 (1061–1147),
07 D2 (585–664), and `data/manifests/*.json`. Real **train** arrays were opened read-only
with `np.load(..., mmap_mode='r', allow_pickle=False)`. **Not read:** `tokenizers.py`,
`tests/data/test_tokenizers.py`, `tests/golden/`, and anything else under `.superpowers/`.
No μ, spectrum or control was computed, and `jepa_mu.mu.predict` was not run.

**How production was touched.** Only `spec_for`, `tokenize`, `flatten`,
`coord_token_index` and `TOKENIZER_SPECS` were called, plus the fields of the objects they
return (`TokenizerSpec.{name,kind,n_tokens,width,params}`, `Tokens.{values,width}`) and
`inspect.signature`. The tabular calling convention, `tokenize(spec, (x, cat))`, was found
by trial: a mapping is refused with a shape error. No docstring or source was opened.

**Files** (scratchpad `/tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/cleanroom-tok/`):
- `oracle_tok.py`: the oracle, written from the spec with explicit index loops;
- `compare.py`: the black-box harness;
- `phaseA_log.txt` and `phaseA_results.json`: the raw results.

Both run with `uv run --frozen python -I`.

**Inputs.**
- *Real data:* the first 512 train rows of every slug. The 17 smoke slugs read
  `cifar100`'s train file.
- *Synthetic data:*
  - coordinate-encoded inputs, where each value is its own flat C-order index, so any
    permutation shows;
  - NaN-free extremes: ±max, ±tiny, subnormals, −0.0;
  - all-equal arrays, zero rows, float64 inputs, non-contiguous views and the `np.load`
    object passed directly;
  - wrong shapes;
  - every declared tabular code, and the codes −1 and n_declared;
  - int32 and float64 code arrays;
  - eight synthetic tabular manifests on Adult's schema: unseen declared levels, a
    three-way tie, exactly 15 seen, 16 seen and all tied, a tie across the rank 15/16
    boundary, one seen level, no seen level, and an all-equal column.

**What was compared.**
- *Geometry:* `kind`, `n_tokens`, the per-token width tuple, N, the TS
  (channels, length, patch, steps), the tabular column orders and the full
  code→slot map.
- *Index map:* `coord_token_index`, by bytes, which includes its dtype.
- *Outputs:* `Tokens.values` (padded) and `Tokens.width`, and `flatten`, by bytes. For
  `flatten` there are two checks: strict (same dtype) and cast (oracle cast to
  production's dtype, then bytes; this still catches −0.0 and every permutation).

### A.1 Per-slug match table

Each "cases" entry counts real plus synthetic tokenize cases. "geom" covers
kind/T/widths/N/params, the slot map (tab) and `coord_token_index` bytes. "flatten strict"
is the number of cases with identical bytes and dtype. "cast" is the number identical once
the oracle is cast to production's dtype.

| Slug | kind | T | width | N | geom + index map | cases | flatten strict | flatten cast | tokens bytes |
|---|---|---|---|---|---|---|---|---|---|
| forda | ts | 31 | 16 | 496 | ✓ | 10 | 3* | 10 | ✓ |
| elecdev | ts | 12 | 8 | 96 | ✓ | 9 | 3* | 9 | ✓ |
| pendigits | ts | 16 | 1 | 16 | ✓ | 9 | 3* | 9 | ✓ |
| starlightcurves | ts | 64 | 16 | 1,024 | ✓ | 9 | 3* | 9 | ✓ |
| wafer | ts | 19 | 8 | 152 | ✓ | 9 | 3* | 9 | ✓ |
| twopatterns | ts | 16 | 8 | 128 | ✓ | 9 | 3* | 9 | ✓ |
| crop | ts | 23 | 2 | 46 | ✓ | 9 | 3* | 9 | ✓ |
| melbournepedestrian | ts | 12 | 2 | 24 | ✓ | 9 | 3* | 9 | ✓ |
| spokenarabicdigits | ts | 299 | 4 | 1,196 | ✓ | 9 | 3* | 9 | ✓ |
| sc35 | spec | 64 | 16 | 1,024 | ✓ | 7 | 1* | 7 | ✓ |
| audiomnist | spec | 64 | 16 | 1,024 | ✓ | 6 | 1* | 6 | ✓ |
| sc35b | spec | 64 | 16 | 1,024 | ✓ | 6 | 1* | 6 | ✓ |
| sc35c | spec | 64 | 16 | 1,024 | ✓ | 6 | 1* | 6 | ✓ |
| sc11 | spec | 64 | 16 | 1,024 | ✓ | 6 | 1* | 6 | ✓ |
| adult | tab | 14 | 1×6, 10,16,8,16,7,6,3,16 | 88 | ✓ | 10 | 0 | **7** | ✓ (7) |
| helena | tab | 27 | 1 | 27 | ✓ | 4 | 0 | 4 | ✓ |
| jannis | tab | 54 | 1 | 54 | ✓ | 4 | 0 | 4 | ✓ |
| higgs | tab | 28 | 1 | 28 | ✓ | 4 | 0 | 4 | ✓ |
| aloi | tab | 128 | 1 | 128 | ✓ | 4 | 0 | 4 | ✓ |
| adult* (8 synthetic manifests) | tab | 14 | varies (N 83–88) | 83–88 | ✓ 8/8 | 8 | 0 | 8 | ✓ |
| cifar100 | img | 64 | 48 | 3,072 | ✓ | 5 | 1* | 5 | ✓ |
| cifar100ctx20 … ctx85 (7) | img | 64 | 48 | 3,072 | ✓ each | 2 each | 0 | 2 each | ✓ |
| cifar100pis0002 … pis1000 (10) | img | 64 | 48 | 3,072 | ✓ each | 2 each | 0 | 2 each | ✓ |

\* The strict matches are the cases where both sides refused a wrong shape, plus the
float64-input case, where both output dtypes are float64.

**Totals.**
- Geometry and index map: **37/37 pool slugs and 8/8 synthetic manifests identical**.
  This covers kind, T, widths, N, TS params, column orders, slot maps, and
  `coord_token_index` (int64) bytes.
- Tokenize cases: 186. Before the cast, **3 mismatch outright** (A.2 M2, M3) and 150
  differ in dtype only (M1). After the cast all but those 3 are byte-identical. Every
  layout (coordinate-encoded) check is byte-identical:
  - the TS patching, with the dropped tails of FordA (4) and SAD (1);
  - PenDigits and SAD at `T·c + t`;
  - spectrograms in row-major (mel, frame) order, inside each token and across the grid;
  - images in (row, col, channel) order inside each token, with a row-major 8×8 grid;
  - the tabular one-hots with the pooled slot.
- Production never mutated its input. The padding of `Tokens.values` is exactly 0.

### A.2 Mismatches found in Phase A

| # | What | Oracle | Production | Cases |
|---|---|---|---|---|
| M1 | dtype of `flatten` | input dtype (f32 series/images/tabular, f16 spectrograms) | always **float64**; values bit-identical after cast | 150 |
| M2 | tabular code outside the declared range (−1, or = n_declared) | pooled slot (width − 1) | `ValueError: column 'workclass' has a code outside [0, 9)` | 2 |
| M3 | float64 code array | accepted (int()) | `ValueError: want floating num and integer cat codes` | 1 |

**Other black-box observations** (these are not mismatches, because the oracle made no
claim about them):
- `spec_for` ignores the manifest for ts/spec/img. A mutated FordA length (501), PenDigits
  channel count (3) and SAD length (94) are all accepted. `spec_for('cifar100ctx20',
  forda_manifest)` is accepted. `spec_for('adult', helena_manifest)` returns Helena's
  geometry under the name `adult`.
- `tokenize` passes NaN and ±inf through, and accepts integer series (cast to float64
  in `flatten`).
- For tabular rows, `TOKENIZER_SPECS` has no entries (32 keys), so they exist only
  through `spec_for(slug, manifest)`.
- An unknown slug raises `KeyError "... is not a 03 §1b pool row"`.

### A.3 Ambiguities met while writing the oracle (choice made blind)

These are listed in full, with the fixes, in §2 and §4 below.

---

## 2. Ambiguities (spec line → blind choice → production)

Each "spec line" is the place a reimplementer reads and finds the point open.
"Production" is what Phase A observed, confirmed in Phase B against the source.
"μ impact" says whether a different reasonable choice would change the bytes μ reads,
that is, `mu_subsample_sha256` (07 D15).

| # | Spec line(s) | What is open | Blind choice | Production | Agree? | μ impact of another choice |
|---|---|---|---|---|---|---|
| **1** | 01:105 ("patch 4×4×3 \| 64 (8×8 grid) \| 48"); 03:894; 03:1120 | Three things are open. (i) The stored image axis order: the processed `x` is `(n, 3, 32, 32)`, channel-first, and nothing in 01 or 03 says so. (ii) The token order over the 8×8 grid. (iii) The order of the 48 values inside a token. Pinned only in the Phase-1 plan (`docs/superpowers/plans/2026-11-09-phase1-p0-mu-freeze.md:197`) and `tokenizers.py:23-25` | token 8·i + j; coordinate 12·r + 3·s + c = x[:, c, 4i+r, 4j+s], i.e. (row, col, channel) | same | ✓ | **Yes.** The grid order decides which pixels the multiblock mask covers. The order inside a token permutes x and changes the hash. A natural CHW reshape gives (channel, row, col) instead |
| **2** | 01:103 ("patch 4×4 on the spectrogram \| 64 (8×8 grid) \| 16"); 03:871-872 ("shape (32, 32)", "4×4 patches → 8×8") | Which stored axis is mel, the grid order (mel-major or frame-major), and the order inside a patch. Pinned only in the plan (`…/2026-11-09-phase1-p0-mu-freeze.md:196`) and `tokenizers.py:20-22` | axis 0 = mel (torchaudio's (n_mels, time)); token 8·i_mel + j_frame; coordinate 4a + b, row-major (mel, frame) | same | ✓ | **Yes.** Transposing the grid sends the same `rng(12345)` block corners to different tokens, so P, ρ and the hash change |
| **3** | 01:99-105 (the tokenizer table has a "Standardization" column); 01:117-119; 03:850; 03:870; 03:1123-1124 (only tabular `x` is stated to be "z-scored" in storage) | Does `tokenize` normalize, or are the processed arrays already normalized? | pure layout map, no normalization (checked: TS series have std = 1 and mean ≈ 0 in storage) | no normalization | ✓ | **Yes.** Re-z-scoring already-normalized float32 data is not bit-idempotent |
| 4 | 07:587-591 (D2 rule), 07:612 (Σ in float64), 03:1120 (stored dtypes) | The dtype and contiguity of `flatten`'s output. 07 §7.1 step 1 and D15 pin the μ core's x as float64 C-contiguous but not who casts | input dtype | **float64**, C-contiguous (`tokenizers.py:319-328`); `Tokens.values` keeps the input dtype | ✗ (M1) | No. The cast is exact, and whoever casts, the hashed bytes are the same |
| 5 | 01:104 ("the last slot pools rare and eval-time unseen levels"); 03:265-266; 03:888 vs 03:258-259 (the *loader* raises on undeclared levels) | What `tokenize` does with a code outside [0, len(levels)) | pool it | `ValueError` (`tokenizers.py:59-60, 266-268`) | ✗ (M2) | No. The loader cannot emit one, and μ reads train only |
| 6 | 03:419 ("token-major, valid coordinates") | "Valid coordinates" is undefined. Is it padding to the widest token, and is SAD's R4b zero padding included? | each token's own width; SAD's pad zeros are data (N = 1,196) | same (`tokenizers.py:30-35, 325`) | ✓ | Yes, for Adult. Padding every token to 16 would give N = 224, not 88 |
| 7 | 03:167-171, 03:178 ("applied blind to each alternate's *published* length"), 03:208-216 (R4b) | Where (C, L) comes from (manifest, array shape or a pinned constant), and whether `spec_for` cross-checks the manifest | from `published_counts`, asserted against 03 §1b.4 | pinned constants `_TS_ROWS` (`tokenizers.py:147-157`). The manifest is not read for ts/spec/img (`:185-189`): a mutated length or channel count is accepted silently. `tokenize` enforces the pinned (C, L) shape (`:229-232`) | ✓ on real manifests | No on frozen data. It is a robustness gap only |
| 8 | 03:324-325, 03:439-440 ("as `cifar100`") | Do the 17 smoke slugs get their own tokenizer entry or an alias, and which manifest do they pass? | alias to `cifar100`'s data and manifest | own `TOKENIZER_SPECS` entries named by the smoke slug, identical geometry; any manifest is accepted | ✓ | No |
| 9 | 01 §2 (no interface); 07:587-591 | The `tokenize` container for unequal widths, the padding value, and the dtypes of `Tokens.width` and `coord_token_index`. Pinned only in the plan (`…:180-193`) | (n, T, D_max), zero-padded; int64 | same | ✓ | No |
| 10 | 03:271-272 ("Level maps and the realized widths are … written to the manifest; that is the pinned artifact"); 03:446-447 | Manifests store **no** width field, only `levels` and `train_level_counts`. Widths and slot maps are derived by the frozen `spec_for` | derive from the counts | derive from the counts (`tokenizers.py:174-213`) | ✓ | No. But a reader looking for the "pinned" widths will not find them |
| 11 | 03:241-243 (code = "as returned by `fetch_openml`") vs 03:244-252 ("this bullet replaces it") | The binding rule still carries the clause it supersedes | declared order (03:244-252) | declared order (the manifest's `levels`) | ✓ | Yes, if the stale clause were followed: the sorted observed order renumbers codes, which moves tie-breaks |
| 12 | 03:889 ("numerical → learned per-feature affine embedding; categorical → embedding lookup") vs 03:888 and 01:104 (one-hot raw token) | The §3.3 Tokenization row describes the family-side embedding as though it were the tokenizer | one-hot raw token (01:104 is canonical) | one-hot | ✓ | Yes, if read literally: integer codes would enter x |

**Top 3:** #1 image layout, #2 spectrogram layout, #3 normalization inside the tokenizer.
Each is a choice that a careful reimplementation working from 01 and 03 alone could
reasonably make the other way, and each changes the frozen μ bytes. Production made the
plan's choice in #1 and #2, and the storage-consistent choice in #3.

**Not counted as ambiguities:**
- *Out-of-contract inputs.* Float or bool code arrays (03:1122 pins int64) are refused.
  NaN and ±inf pass through unchanged (03:851 puts the NaN guard at prep). Integer
  series are accepted.
- *Rules that are unambiguous, and that production meets:*
  - R3, including FordA's dropped tail of 4 and SAD's dropped sample 93 (03:463);
  - the multichannel index T·c + t (01:101-102, 03:221-222);
  - the R6 width, rank order, tie-break and pooled slot (03:234-267);
  - the tabular token order (01:104, Flag 18);
  - n_levels_train = 0, which gives width 1.

  Each was tested on synthetic manifests and matched.

---

## 3. Phase B: classification of each mismatch

The source was read only after §A was written.

| # | Mismatch | Class | Evidence |
|---|---|---|---|
| M1 | `flatten` returns float64; the oracle kept the input dtype | **(a) spec ambiguous** | The tokenizer spec (01 §2, 03 §1b/§3/§7, 07 D2:587-591) names no output dtype. Production chose float64 C-contiguous (`tokenizers.py:32-35`, `:319-328`) to satisfy 07 §7.1 step 1 ("Assert `x.dtype == float64` … `x.flags.c_contiguous`", 07:2166) and D15's hash of that array (07:1843-1847). Values are bit-identical after the cast on all 150 cases, including −0.0, subnormals and ±max |
| M2 | A code outside [0, n_declared) (−1, or n_declared) raises in production, and the oracle pooled it | **(a) spec ambiguous** | 01:104, 03:265-266 and 03:888 pool "unseen" levels. 03:258-259 makes undeclared levels a *loader* error. No line covers an undeclared code reaching the tokenizer. Production's choice is documented at `tokenizers.py:59-60` and implemented at `:266-268`. It is the stricter, safer reading, and no frozen μ input can contain such a code |
| M3 | Float64 code array: production refuses, the oracle accepted | **(c) oracle bug** (over-lenient) | 03:1122 pins `cat` as int64 codes. Production enforces an integer dtype (`tokenizers.py:257-259`). The oracle's `int()` silently accepted out-of-contract input |

**No (b) defects.** I also read the full source for departures that the black box might
not reveal. The R3 (`:125-134`), R6 (`:174-182`) and layout (`:235-240`, `:283-293`)
code computes what 01 and 03 say. Its docstring pins (`:16-28`, `:39-60`) agree with
the spec wherever the spec speaks.

Two robustness observations. Neither is a spec deviation, because the spec is silent on
both:
1. `spec_for` never reads the manifest for ts/spec/img (`:185-189`). For tabular rows it
   does not check that the manifest belongs to the slug: `spec_for('adult',
   helena_manifest)` returns Helena's 27 width-1 tokens under the name `adult`.
2. For the same reason, an R4b length other than 93 cannot surface at the tokenizer. That
   is fine, because prep aborts first (03:211-216).

---

## 4. Spec wording fixes (file:line → new text)

Line numbers are at HEAD `d3f98e8`. The fixes are ordered by μ impact.

1. **`docs/architecture/01-model.md:103`**, Audio row, Tokenization column. Replace
   "patch 4×4 on the spectrogram" with:
   > patch 4×4 on the stored spectrogram `(n, 32 mel, 32 frame)`; token index 8·i_mel + j_frame (row-major over the 8×8 grid, mel block first); inside a token, coordinate 4·a + b = x[:, 4·i + a, 4·j + b] (row-major in (mel, frame))
2. **`docs/architecture/01-model.md:105`**, Anchor row, Tokenization column. Replace
   "patch 4×4×3" with:
   > patch 4×4×3 on the stored channel-first array `(n, 3, 32, 32)`; token index 8·i + j (row-major over the 8×8 grid); inside a token, coordinate 12·r + 3·s + c = x[:, c, 4·i + r, 4·j + s], i.e. the patch flattened as (row, col, channel) → 48
3. **`docs/architecture/01-model.md:124`**, §2.3, first sentence. Replace "No learned
   parameters, no augmentation, no family-specific logic." with:
   > No learned parameters, no augmentation, no family-specific logic, and no normalization: every standardization in §2.2's last column is applied once at prep (`03-data.md` §3) and is already in the processed arrays, so `tokenize` is a pure layout map. It neither re-normalizes nor checks for NaN (03 §3.1's guard runs at prep). Interface: `tokenize(spec, x)` returns `Tokens(values (n, T, D_max) in the input's dtype, zero beyond each token's width; width (T,) int64)`, with tabular input `x = (num (n, Fn) float, cat (n, Fc) integer codes)`; `flatten` returns (n, N) C-contiguous float64; `coord_token_index` returns (N,) int64.
4. **`docs/architecture/03-data.md:419`**. Replace the sentence with:
   > N is the flattened coordinate count the μ data side sees: each token contributes exactly its own width (a categorical token its one-hot width, with no padding to the widest token), and the tokens are concatenated in token order (token-major). SpokenArabicDigits' R4b zero padding is data, not token padding, so its N = 299·4. `tokenizers.flatten` returns this as a C-contiguous float64 (n, N) array, an exact cast from the stored float16/float32, which is the x that 07 §7.1 step 1 asserts and D15 hashes.
5. **`docs/architecture/07-mu-estimator.md:591`**. After "The CIFAR anchor has N = 64·48 =
   3,072.", append:
   > `tokenizers.flatten` produces x as a C-contiguous float64 (n, N) array (exact from float16/float32), and `tokenizers.coord_token_index` gives the (N,) int64 token of each coordinate (03 §1b.4, line 419).
6. **`docs/architecture/03-data.md:1120-1121`**. Replace the first bullet with:
   > Every dataset has `x` and `y`. `x` is already standardized as §3 says: float16 spectrograms `(n, 32 mel, 32 frame)`; float32 series `(n, C, L)`; float32 images `(n, 3, 32, 32)`, channel-first; float32 numeric features `(n, Fn)`. `y` is int64, dense in [0, C).
7. **`docs/architecture/03-data.md:241-243`**. Replace "the code being the index in the
   ARFF-declared category order as returned by `fetch_openml` with `__missing__`
   appended last." with:
   > the code being defined in the next bullet (the declared order, `__missing__` last).
8. **`docs/architecture/03-data.md:265-267`**. Append to the pooled-slot bullet:
   > A code outside the declared range [0, len(levels)) is not a level. The loader cannot produce one (the `IntegrityError` bullet above), and `tokenize` raises on it rather than pooling it.
9. **`docs/architecture/03-data.md:271-272`**. Replace the bullet with:
   > The manifest records the level map (`tabular.levels`, in code order) and the train counts (`tabular.train_level_counts`, one per code); together they are the pinned artifact. Widths and code→slot maps are not stored: the frozen `tokenizers.spec_for` derives them from the counts by this rule. The doc pins the rule and (for Adult) the expected result.
10. **`docs/architecture/03-data.md:446-447`**. Replace "The realized widths come from
    train at prep and replace this expectation in the manifest;" with:
    > The realized widths follow from the manifest's `train_level_counts` (derived by `spec_for`, not a stored field). In the realized train split every declared Adult level occurs (the rarest, `Holand-Netherlands`, once), so the realized N is 88;
11. **`docs/architecture/03-data.md:889`**, §3.3 Tokenization row, first cell. Replace
    "numerical → learned per-feature affine embedding; categorical → embedding lookup
    (see `01-model.md`)" with:
    > the tokenizer emits a width-1 standardized scalar per numerical feature and the one-hot of the row above per categorical feature; the learned per-feature affine embedding of each is on the family side (`01-model.md` §2.3, §4.2)
12. **`docs/architecture/03-data.md:171`**. After R3's third bullet, add:
    > - (C, L) per row are the pinned constants of §1b.3, with SpokenArabicDigits' L = 93 by R4b. `spec_for` does not read them from the manifest for non-tabular rows. `tokenize` refuses any input whose per-sample shape is not (C, L).
13. **`docs/architecture/03-data.md:439-440`**, Tokenizer column of both smoke rows.
    Replace "as `cifar100`" with:
    > as `cifar100` (its own spec entry under the smoke slug, identical geometry; it reads `cifar100`'s processed train file)

The ambiguities map to the fixes as follows:
- #1 → fix 2; #2 → fix 1; #3 → fixes 3 and 6;
- #4 → fixes 3, 4 and 5; #5 → fix 8; #6 → fix 4;
- #7 → fix 12; #8 → fix 13; #9 → fix 3;
- #10 → fixes 9 and 10; #11 → fix 7; #12 → fix 11.

M3's input contract is covered by fix 3's interface sentence.

---

## Reproduction

```sh
cd /home/mamut/all/programming/JEPA-RESEARCH
uv run --frozen python -I /tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/cleanroom-tok/oracle_tok.py   # oracle self-check vs 03 §1b.4
uv run --frozen python -I /tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/cleanroom-tok/compare.py     # 194 records; "mismatches after casting … : 3"
```

The scratchpad can be cleared. Copy `oracle_tok.py` and `compare.py` somewhere durable if
this check must be re-runnable.
