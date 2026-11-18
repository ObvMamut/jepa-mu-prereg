# Clean-room oracle for the μ estimator: report

> **Moved 2026-11-18.** This report was written as an untracked working file under
> `.superpowers/sdd/2026-11-09-phase1-p0-mu-freeze/` and moved here, to `docs/audits/`, on
> 2026-11-18 (commit `b64c91d`). The text below is unchanged except for this note, the
> source path in §5.4's draft and §5.5. Mentions of `.superpowers/` in the
> clean-room-discipline list describe where the file was written at the time.

**Date:** 2026-11-18. **Branch:** `phase1-p0` (working tree at HEAD `b68b5e5` plus other agents'
uncommitted edits to `tests/mu/test_predict.py`, `tests/mu/test_controls.py` and
`04-evaluation.md`; none of those files was read except 04 §6 C1/C2, as permitted).

**What was tested.** I wrote an independent implementation of the μ estimator from the written
spec alone, ran it on the synthetic fixture `tests/fixtures/mu_fixture`, and compared it, field
by field, with what the production pipeline outputs on the same fixture. The test answers two
questions:

1. Can the spec be implemented without guessing? (The paper will claim it can.)
2. Does the production code compute what the spec says?

**Artifacts** (scratchpad, not in the repo):

- `oracle.py`: the clean-room implementation. Every open choice in it is marked `# AMBIG-…`.
- `compare.py`: the field-by-field comparator.
- `alt_readings.py` and `alt_readings.txt`: each ambiguity's alternative readings,
  recomputed.
- `oracle_out.json`: the oracle's unrounded output.
- `prod/mu-v1/`: the production output.
- `compare_phaseA.txt` and `percell.txt`: the raw comparison output.

All of them are in
`/tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/cleanroom/`.

**Clean-room discipline (Phase A).**

- **Read:**
  - 07 in full (lines 1–3065);
  - 01 §6;
  - 03 §1b and §5;
  - 04 §6, the table plus the C1/C2 implementation notes, and the P10 OLS row it cites;
  - `configs/mu/pipeline.yaml`, `configs/backbones/*.yaml` and `tests/fixtures/mu_fixture/**`;
  - the public API and docstrings of `tokenizers.py`, `masks.py` and `recipes.py`;
  - the three package `__init__.py` files (docstrings only), to check that importing
    `jepa_mu.data` / `jepa_mu.models` pulls in no `jepa_mu.mu` module. It does not: the
    imported set was `jepa_mu`, `jepa_mu.data`, `.data.masks`, `.data.tokenizers`,
    `jepa_mu.models`, `.models.recipes`, `jepa_mu.utils` and `.utils.numeric`.
- **Not read during Phase A:**
  - `src/jepa_mu/mu/*`, `tests/mu/*`, `tests/golden/*` and `.superpowers/*` (this report is
    written into `.superpowers/` but nothing there was read);
  - `tests/fixtures/make_mu_fixture.py`;
  - other scratchpad subfolders left by earlier sessions (`srcbase/`, `controls.orig.py`, …).
- **Production as a black box.** Production was run only as
  `uv run --frozen python -I -m jepa_mu.mu.predict --fixture tests/fixtures/mu_fixture --out …/cleanroom/prod/mu-v1`,
  and only its output files were read. It wrote 30 cells, `degeneracy_report.json`,
  `smoke_pair.json`, `OUTPUTS.sha256` and `../predictions-v1.csv`.
- **The oracle's environment.** It runs with `uv run --frozen python -I`, numpy 2.3.5 and
  scipy 1.17.1 (scipy-openblas 0.3.30), float64 throughout. It sets
  `OMP/OPENBLAS/MKL_NUM_THREADS=1` before numpy loads (01 §6.6 item 2).
- **What the oracle imports from `jepa_mu`:** only `spec_for`, `tokenize`, `flatten` and
  `coord_token_index` (tokenizers); `MASK_SPECS`, `mu_draws` and `keep_moments` (masks); and
  `load_recipe` (recipes).

---

## 1. Phase A results (recorded before any production code was read)

### 1.1 Verdict for Phase A

**Every field of every cell matches.** The comparison covers:

- all 30 cells, 49 to 52 fields per cell depending on the cell's role, and 49,469 values;
- every run-level file: `degeneracy_report.json` (64 values) and `smoke_pair.json` (113
  values);
- the 30 × 31 predictions CSV, which is also a pure projection of the production cell JSONs
  (0 differences).

**How the values compare.**

- Integers, booleans, strings, null positions and both hashes are **exact**.
- **Every float agrees when written at 12 significant digits** (`%.12g`): 0 mismatches out
  of 49,469 values.
- The largest relative difference is 4.96e-12. That is exactly the size of the `%.12g`
  rounding of the production files (< 5e-12), so it is a limit of the instrument, not a
  disagreement.
- Production writes rounded values, so bit identity cannot be certified from its files.
  Agreement at `%.12g` on every value is the strongest test the outputs allow.

**C3 was not compared.** The three C3 fields (`c3_mst_id`, `c3_mst_slope`, `c3_n_distinct`)
appear only on the production side. The brief excludes C3 because it has its own
independent oracle.

**Checking the checker.** I planted mutations in a copy of the oracle output:

- one count changed by +1;
- one float scaled by (1 + 1e-8);
- one bool flipped;
- one null replaced by a value;
- one spectrum entry scaled by 1.5;
- one mean count changed by 1/8;
- one smoke class changed.

The comparator flagged all seven.

### 1.2 Fields × cells

Each row is one field, compared across every cell that carries it. "Values" counts the scalars
compared, list entries included. Integer-valued fields, means of integer counts included, were
compared **exactly**. Every cell has the same status, so the rows below hold for each cell
individually; the per-cell table in §1.3 confirms this.

| field | cells | values | kind | exact failures | `%.12g` mismatches | max rel diff | status |
|---|---|---|---|---|---|---|---|
| `backbone` | 30 | 30 | str | 0 | 0 | 0 | match |
| `c1_log_size` | 30 | 30 | float | 0 | 0 | 7.83e-13 | match |
| `c2_spectral_slope` | 30 | 30 | float | 0 | 0 | 2.89e-12 | match |
| `cell_id` | 30 | 30 | str | 0 | 0 | 0 | match |
| `counts_per_draw` | 30 | 240 | int | 0 | 0 | 0 | match |
| `data_side_only` (C4) | 30 | 30 | int | 0 | 0 | 0 | match |
| `dataset` | 30 | 30 | str | 0 | 0 | 0 | match |
| `decoupling_residual` | 30 | 30 | float | 0 | 0 | 1.86e-12 | match |
| `domain` | 30 | 30 | str | 0 | 0 | 0 | match |
| `frac_unstable` | 30 | 30 | float | 0 | 0 | 7.69e-13 | match |
| `frac_unstable_eq` | 30 | 30 | float | 0 | 0 | 1.86e-12 | match |
| `frac_unstable_rayleigh` | 30 | 30 | float | 0 | 0 | 3.08e-12 | match |
| `frac_unstable_replicate` | 2 (mask grid) | 2 | float | 0 | 0 | 3.47e-13 | match |
| `frac_unstable_sd` | 30 | 30 | float | 0 | 0 | 3.3e-12 | match |
| `h2_predicted_positive` | 30 | 30 | bool/null | 0 | 0 | 0 | match |
| `lam_centred` | 30 | 696 | float | 0 | 0 | 4.44e-12 (scale-rel 2.86e-12) | match |
| `mask_moments_sha256` | 30 | 30 | str | 0 | 0 | 0 | match |
| `mu_max` | 30 | 30 | float | 0 | 0 | 3.86e-12 | match |
| `mu_max_eq` | 30 | 30 | float | 0 | 0 | 3.58e-12 | match |
| `mu_max_max` | 30 | 30 | float | 0 | 0 | 4.31e-12 | match |
| `mu_max_min` | 30 | 30 | float | 0 | 0 | 1.95e-12 | match |
| `mu_subsample_sha256` | 30 | 30 | str | 0 | 0 | 0 | match |
| `n_excluded` | 30 | 30 | int | 0 | 0 | 0 | match |
| `n_excluded_data` | 30 | 30 | int | 0 | 0 | 0 | match |
| `n_excluded_pred` | 30 | 240 | int | 0 | 0 | 0 | match |
| `n_modes` | 30 | 30 | int | 0 | 0 | 0 | match |
| `n_negative_c` | 30 | 30 | int | 0 | 0 | 0 | match |
| `n_valid_data` | 30 | 30 | int | 0 | 0 | 0 | match |
| `overlap_median` | 30 | 30 | float | 0 | 0 | 8.76e-13 | match |
| `p_tgt` | 30 | 30 | float | 0 | 0 | 9.29e-13 | match |
| `pred_factor_scalar` (T_b) | 30 | 30 | float | 0 | 0 | 1.3e-12 | match |
| `pred_init_gain` | 30 | 30 | float | 0 | 0 | 0 | match |
| `pred_side_only` (C5) | 30 | 30 | int-valued mean | 0 | 0 | 0 | match |
| `r_bar` | 30 | 30 | float | 0 | 0 | 3.89e-13 | match |
| `r_modes` | 30 | 672 | float | 0 | 0 | 4.17e-12 | match |
| `r_tight_tilde` | 30 | 30 | int-valued mean | 0 | 0 | 0 | match |
| `r_tight_tilde_max` | 30 | 30 | int | 0 | 0 | 0 | match |
| `r_tight_tilde_min` | 30 | 30 | int | 0 | 0 | 0 | match |
| `role` | 30 | 30 | str | 0 | 0 | 0 | match |
| `spectral_radius_over_smax` | 30 | 240 | float | 0 | 0 | 1.25e-12 | match |
| `t_bar` | 30 | 30 | float | 0 | 0 | 1.28e-12 | match |
| `t_modes_per_draw` | 30 | 46,080 | float/null | 0 | 0 | 4.96e-12 | match |
| `theta_star_domain` | 30 | 30 | float/null | 0 | 0 | 6.45e-14 | match |
| `unstable_count` | 30 | 30 | int-valued mean | 0 | 0 | 0 | match |
| `unstable_count_eps_hi` | 30 | 30 | int-valued mean | 0 | 0 | 0 | match |
| `unstable_count_eps_lo` | 30 | 30 | int-valued mean | 0 | 0 | 0 | match |
| `unstable_count_eq` | 30 | 30 | int-valued mean | 0 | 0 | 0 | match |
| `unstable_count_max` | 30 | 30 | int | 0 | 0 | 0 | match |
| `unstable_count_min` | 30 | 30 | int | 0 | 0 | 0 | match |
| `unstable_count_sd` | 30 | 30 | float | 0 | 0 | 3.34e-12 | match |
| `upstream_sorted_count` | 3 (anchor row) | 3 | int-valued mean | 0 | 0 | 0 | match |
| `upstream_sorted_frac` | 3 (anchor row) | 3 | float | 0 | 0 | 3.34e-13 | match |
| `upstream_sorted_total` | 3 (anchor row) | 3 | int-valued mean | 0 | 0 | 0 | match |
| `degeneracy_report.json` (every key) | run | 64 | mixed | 0 | 0 | 1.14e-12 | match |
| `smoke_pair.json` (every key, incl. `mask_grid_readout`) | run | 113 | mixed | 0 | 0 | 2.45e-12 | match |

**Run-level results that agree.**

- θ\* is ts = 0.901447461998981 (n = 6, the even median) and tab = 0.9994959677419355
  (n = 3, the odd median: the value of an actual cell).
- `trigger_fires` = false, with 4 of the 9 grid cells saturated.
- The smoke pair is `-muhi` = `fxpis0010` (g = 5) and `-mulo` = `fxpis0020` (g = 10), with no
  escalation.
- The mask-grid readout is lo = `fxctx30`, hi = `fxctx85`, `separated` = true.

### 1.3 Cells

| cell | role | fields compared | values compared | exact failures | `%.12g` mismatches | max rel diff | status |
|---|---|---|---|---|---|---|---|
| `fxanchor__b1` | anchor | 52 | 1638 | 0 | 0 | 4.57e-12 | match |
| `fxanchor__b2` | anchor | 52 | 1126 | 0 | 0 | 4.74e-12 | match |
| `fxanchor__b3` | anchor | 52 | 2150 | 0 | 0 | 4.71e-12 | match |
| `fxctx30__b1` | smoke (mask) | 50 | 1636 | 0 | 0 | 4.57e-12 | match |
| `fxctx85__b1` | smoke (mask) | 50 | 1636 | 0 | 0 | 4.57e-12 | match |
| `fxpis0002__b1` … `fxpis1000__b1` (10 cells) | smoke (gain) | 49 each | 1635 each | 0 | 0 | ≤ 4.8e-12 | match |
| `fxtab__b1/b2/b3` | primary | 49 | 1673 / 1161 / 2185 | 0 | 0 | ≤ 4.74e-12 | match |
| `fxtabalt__b1/b2/b3` | alternate | 49 | 1657 / 1145 / 2169 | 0 | 0 | ≤ 4.96e-12 | match |
| `fxtsa__b1/b2/b3` | primary | 49 | 1695 / 1183 / 2207 | 0 | 0 | ≤ 4.94e-12 | match |
| `fxtsalt__b1/b2/b3` | alternate | 49 | 1651 / 1139 / 2163 | 0 | 0 | ≤ 4.74e-12 | match |
| `fxtsb__b1/b2/b3` | primary | 49 | 1635 / 1123 / 2147 | 0 | 0 | ≤ 4.74e-12 | match |

The full 30-row version is in `percell.txt`.

### 1.4 What the fixture does **not** exercise

This is bad news for how much the match proves, so it comes first: **several pinned paths are
never reached on this fixture**, and the agreement above says nothing about them.

1. **D1's exact boundary semantics are never tested.** No draw of any cell has a pair within
   1e-6 of the threshold: `unstable_count_eps_lo` = `unstable_count` = `unstable_count_eps_hi`
   in all 30 cells. My brute-force materialized count and production's counter agree, but
   only away from the boundary. That is exactly where D1 says the pin matters (07:481–487,
   :506–507).
2. **The |c_k| branch is never tested.** `n_negative_c` = 0 in every cell, so no c_k < 0 ever
   reaches it.
3. **No multiblock mask runs.**
   - The fixture's anchor and smoke rows borrow the `pendigits` and `twopatterns` ts_span
     masks.
   - So D13's batch semantics, the realized, variable-size target union, and a p_tgt that
     differs from draw to draw are all unexercised.
   - Every fixture mask has a fixed target count, so p_tgt is a constant per row.
4. **The smoke grid never leaves the happy path.** No setting is classified mixed. Order
   checks 2 and 3 never meet a mixed setting, and the escalation path is never taken.
5. **Data-side exclusion is only exercised at exact zeros.** It removes the 8 empty one-hot
   slots in `fxtab`. No a_k lies near the 1e-12 relative floor.
6. **The ensemble is 8 draws, not 64.** This is the fixture override
   (`pool.yaml: n_init_draws: 8`).
7. **No audio domain.** θ\* is covered at n = 6 (even) and n = 3 (odd), but not n = 9.

---

## 2. Ambiguities (where 07 left a choice open)

Line numbers are 07's unless another document is named. For each item:

- **Readings** are the interpretations a careful implementer could reach.
- **Choice** is what `oracle.py` does.
- **Fixture discriminates?** says whether the readings produce different filed values on the
  fixture. When they do, production agreed with my choice (§1). When they do not, the
  production choice is settled in Phase B (§3).

Seventeen ambiguities were recorded. **They are ordered by consequence** (most consequential
first).

| # | 07 line(s) | Issue | Readings | Choice | Fixture discriminates? |
|---|---|---|---|---|---|
| A1 | 481–487, 506–507 (D1 "two correct implementations must not differ by one pair at a rounding boundary"); §7 1959 | D1 pins only the **final comparison** fl(r·t) > thresh. The inputs r_k and t_ℓ are *not* pinned to the bit: the association of Σ = xᵀx/n and of M = V_vᵀΣ_X1V_v, the BLAS kernel and thread count, the mean algorithm for p_tgt, x̄ and the geometric means, and the overlap dot product are all open. So "bit-exact across correct implementations" does not follow from the pins | (a) read D1 as a cross-implementation guarantee, which then needs every evaluation order pinned; (b) read it as same-code, same-machine (01 §6.6) | follow §7.1's step text literally, left to right; single-threaded BLAS | **No.** Measured alternatives on `fxtsa`: Σ computed as (x/n)ᵀx differs by 1.1e-15 relative; M = Vᵀ(ΣV) gives an r that differs by up to 6.9e-15 and is **not bit-identical**. Neither shows at `%.12g` |
| A2 | 1769, 1978 (`mu_subsample_sha256`, `mask_moments_sha256`) | Both hashes are named as cell fields and CSV columns frozen at gate 1, but **07 never says which bytes are hashed** | subsample: (i) sha256 of the flattened float64 x bytes; (ii) the manifest's `split_sha256.mu_subsample`, the hash of the index list; (iii) sha256 of the `mu_subsample.json` file. Moments: (i) token-level ρ‖P float64 bytes; (ii) coordinate-level ρ‖P; (iii) P‖ρ; (iv) the boolean context draws | (i) / (i). The subsample choice comes from the `tokenizers.py` docstring ("the x … that the subsample hash reads"); the moments choice was a guess | **Yes.** Every alternative gives a different digest (`alt_readings.txt`), and production equals both choices. The moments choice was a coin flip that happened to land right |
| A3 | 581–583 (D2 "n = min(train_n, 20,000) … drawn with `rng(0)`") | 07 pins the seed but **not the draw algorithm** (`choice` with or without replacement, sorted or not, `permutation[:k]`), nor whether the μ pipeline redraws or reads the index list prep produced. 03 §5.1 says only "drawn uniformly with rng(0) and the index list hashed"; 03 §5.3 mentions `subset(n, k)` (plan Task 6) without its algorithm | (a) read `mu_subsample.json` (rows in file order, 07 §7.1 docstring at 2026); (b) redraw with `default_rng(0)` by some algorithm | (a) | **Yes** for (a) against any redraw: a redraw changes every value. Production uses the file (all 30 cells match). Choosing among redraw algorithms is impossible from 07 alone |
| A4 | 775 (D5 "the mean … of \|target set\| / T"), 1976 | The mean of the per-draw fractions, `np.mean(target.sum(1)/T)`, or the pooled fraction, `target.mean()` (the reading `masks.py`'s docstring pins) | per-draw mean, or pooled | pooled (`masks.py` docstring; 03 §1b.4 says p_tgt is exactly 12/23 etc.) | **Not at `%.12g`, but it changes bits.** For `fxtsa` (crop mask, T = 23) the pooled value is 0.5217391304347826 = fl(12/23) and the per-draw mean is 0.5217391304347825, one ulp lower. Every t_ℓ moves by about 1 ulp. On the real pool the same happens for forda (16/31), wafer, crop, helena and spokenarabicdigits. Multiblock (T = 64) is exact under both readings |
| A5 | 1559 (D13 "SE_d = std(d, ddof=1)/√64") | The literal √64, or √n_draws (8 under the fixture override) | √64; √n_draws | √n_draws | **Yes.** The literal √64 gives `se_diff` = 8.07e-5 against production's 2.28e-4 (rel 0.65). Production uses √n_draws |
| A6 | 1550–1555 (replicate: "everything identical except the mask stream") | Is the replicate's p_tgt taken from the replicate stream or reused from the main stream? | replicate's own; main's | replicate's own | **No.** The fixture's masks have a fixed target count, so both readings give 0.5. On the real multiblock rows they differ (report-only `frac_unstable_replicate`) |
| A7 | 1174–1181 (D11 T_b) | D10 pins the evaluation order of t̄ and r̄ "so that two implementations agree bit for bit" (1145–1153, Flag 35). **D11 has no such pin** for T_b: the order of the values, 0.5/s then log versus log 0.5 − log s, and `np.mean` versus `fsum` are all open | (a) exp(mean(log(0.5/s))), (draw, mode) row-major; (b) exp(log 0.5 − mean(log s)); (c) `fsum` | (a) | **No.** For B2, (a) gives 26.790130535221742, while (b) and (c) give 26.79013053522173. `%.12g` cannot tell them apart. Production's choice: §3 |
| A8 | 1771 (D15 "predictor non-normality (report-only, per backbone, repeated in its cells)") | For the init-gain rows: computed from the cell's own g-scaled W_p, or once per backbone at g = 1 and repeated | per cell; per backbone at g = 1 | per cell (the cell's `PredSide`) | **No.** Both readings agree at `%.12g` (scale invariance; differences of 1e-15). `overlap_median` differs in the last bits only |
| A9 | 2110 (`h2_theta_star` "raises if a domain's list is empty") together with the `--fixture` exemption (2108) | The fixture has no audio rows. Does `domain_cells` hold only the domains present (no raise), or always ts/audio/tab (raise)? | present domains only; always all three | present domains only | **Yes.** Production did not raise and filed θ\* for ts and tab only |
| A10 | 1769 (`dataset`) | For smoke rows: the pool slug (`fxctx30`) or the data slug it reads (`fxanchor`, the real `cifar100`) | slug; data slug | slug (03 R1: cell id = `{dataset}__{backbone}`) | **Yes.** Production files the slug |
| A11 | 1556, 1571 (`mask_grid_readout.lo` / `hi`) | Which identifier names lo and hi: the slug, the 07 key or the context ratio | slug; key; ratio | slug | **Yes.** Production files the slug |
| A12 | 2094 (`overlap`[ℓ] = \|U[:, ℓ] · Vh[ℓ, :]\|) | The dot product's summation order: per-mode `@` versus a vectorized `sum(U * Vh.T, 0)` | either | per-mode `@` | **No** (last-bit differences; report-only) |
| A13 | 591, 2022 (x̄ "the mean of X's n rows"); 990 ("Means are computed in float64") | The summation algorithm for x̄ and for every D8 mean: `np.mean` (pairwise) versus `fsum`/n | either | `np.mean` | **No** at `%.12g`. Means of integer counts are exact under both |
| A14 | 980 (`frac_unstable` per draw "count_i / (n_valid_data · L_valid,i)") | count/(n·L), or (count/n)/L | either | count/(n·L), the integer product first, as written | **No** (last bits) |
| A15 | 04:284, 04:301–308, 04:442 (C2's OLS) | The log base (natural or log10) and its implementation (`math.log` or `np.log`). The slope does not depend on the base in exact arithmetic but does in float64. 04 also does not restate how x̄ and ȳ are formed (fsum/R) | natural log + `math.log` + fsum/R; and variants | natural log, `math.log`, `fsum` | **No** at `%.12g` (production −2.26619718858; oracle −2.266197188577525) |
| A16 | 04:283, 04:298 (C1 n_train, "train-split sample count, 03 §4") | The manifest's `split_counts.train`, the row count of `train.npz`, or a recount from the split files | any | manifest `split_counts.train` | **No.** All give 400 on the fixture |
| A17 | 861–865 (D6 "for each draw i = 0…63") and the fixture override `n_init_draws: 8` | Under an override, are the 8 draws a prefix of the 64-draw stream (one generator, consumed sequentially)? | prefix; other | prefix | **Yes** (implicitly: every t matches) |

**Checked and found not ambiguous** (recorded so that the next reviewer does not re-open them):

- 1 − 1e-6 and 1 + 1e-6 equal the literals 0.999999 and 1.000001 bit for bit.
- Σ·diag(ρ) computed by broadcasting equals the explicit product with diag(ρ).
- `r_tight_tilde`'s N is the full dimension, which cannot bind, because |π_kU| ≤ n_valid ≤ N.
- `upstream_sorted_*`: s·s is bitwise s\*\*2.
- The I.8 `t_eq` takes its exclusion from s_i.
- C5 uses the cell's own t, so on the init-gain rows it uses the g-scaled t.
- Expanding token moments to coordinates is `P[idx][:, idx]`.

### 2.1 The three most consequential ambiguities

1. **A1: D1's bit-exactness claim is not backed by the pins.**
   - 07:506–507 says the semantics are pinned so that "two correct implementations must not
     differ by one pair at a rounding boundary".
   - But only the final comparison is pinned. r_k and t_ℓ themselves depend on evaluation
     orders 07 leaves open, and an alternative association already makes r non-bit-identical
     (6.9e-15).
   - A pair within about 1e-14 of 1 could therefore flip between two correct
     implementations.
   - On this fixture no pair came within 1e-6, so nothing flipped. On the real pool,
     `_eps_lo` and `_eps_hi` bound how much is exposed. The claim matters because the counts
     are hashed at gate 1.
2. **A2: the two gate-1 hash columns are undefined in 07.** A reimplementer cannot reproduce
   them from the spec. I matched production only because the `tokenizers.py` docstring hinted
   at one, and I guessed the other.
3. **A3: the μ subsample is not reproducible from 07.** 07 gives the seed, rng(0), but not
   the draw algorithm, and it does not say that the μ pipeline must read prep's index list
   rather than redraw. Every μ value depends on it.

Runner-up: **A4** (the p_tgt arithmetic). It changes t by about 1 ulp on every row whose T is
not a power of two. It is invisible at `%.12g`, but it is the same kind of bit-level gap as A1.

<!-- PHASE A RECORDED ABOVE THIS LINE (2026-11-18, before any production code was read). -->

---

## 3. Phase B diagnosis (production code read only after §1–§2 were written)

### 3.1 Mismatches from Phase A

**There are none.** Phase A found no mismatch at the brief's tolerances (exact integers, rel
1e-9 floats) and none at `%.12g`. So there is no (a), (b) or (c) item to diagnose in the
brief's sense.

### 3.2 Bit-level check, done in-process

The production files are rounded to `%.12g`, so they cannot show bit-level differences. To see
them, I called `jepa_mu.mu.predict.compute(load_config(fixture), fixture)` in-process and
compared its **unrounded** records with `oracle_out.json`. The script is `bitcheck.py` and its
output `bitcheck.txt`.

- **Bit-identical:**
  - 34,640 of the 34,670 floats in the cells;
  - every float of `degeneracy_report` (23) and `smoke_pair` (57);
  - θ\*.
- **One field is not bit-identical:** `overlap_median`, in all 30 cells, by at most 9.2e-16
  relative.

| # | Field | Difference | Class | Cause |
|---|---|---|---|---|
| B1 | `overlap_median` (report-only), 30 cells | ≤ 9.2e-16 relative; invisible at `%.12g` | **(a)** spec ambiguous, code chose differently | Ambiguity A12, 07:2094. Production computes \|⟨u_ℓ, y_ℓ⟩\| as `np.abs(np.einsum("il,li->l", u, vh))` (`predictor_side.py`, `pred_side_from_matrices`); the oracle uses a per-mode `U[:, l] @ Vh[l, :]`. 07's "\|U[:, ℓ] · Vh[ℓ, :]\|" does not pin the summation order |

**No (b) defects. No (c) oracle bugs.**

### 3.3 How production resolved each ambiguity

The ambiguities in §2 that the fixture could not discriminate were settled by reading the
code. Each line below gives production's choice and whether it equals the oracle's.

- **A1 (evaluation orders).** Every pinned step in `spectrum.py` is written left to right, as
  07's text reads:
  - Σ: `second_moment` is `(x.T @ x) / n`, then `(s + s.T) / 2`;
  - x̄: `x.mean(axis=0)`;
  - M: `v_v.T @ sx1 @ v_v`, with `v_v = np.ascontiguousarray(v[:, :n_valid])`;
  - W_p: `(g * w_out) @ (g * w_in)`;
  - means: `_mean` is `float(np.mean(...))`.

  That is why my literal implementation came out bit-identical. The cross-implementation claim
  at 07:506–507 still rests on these unwritten choices. `alt_readings.txt` shows that the other
  association of M already changes r in the last bits.
- **A4 (p_tgt).** Production uses `float(draws.target.mean())`, the pooled fraction
  (`predict.py` `mask_moments`). This equals the oracle, and it equals 03 §1b.4's "exact" 12/23,
  but it is **not** 07:775's literal "mean … of \|target set\| / T". Those differ by one ulp on
  `fxtsa`.
- **A6 (replicate p_tgt).** Production uses the replicate's own (`predict.py` `compute_row`:
  `mm_rep.p_tgt`). Equals the oracle.
- **A7 (T_b).** Production uses `_geo_mean(0.5 / ps.s[valid])`, which is
  `exp(np.mean(np.log(·)))` in row-major order, taken from the backbone's first grid cell in
  sorted order. Equals the oracle and is bit-identical.
- **A8 (non-normality on gain rows).** Production uses each cell's own `PredSide`. Equals the
  oracle.
- **A12 (overlap).** Production uses `einsum`. Differs from the oracle in the last bits: this is
  B1.
- **A13, A14.** Production uses `np.mean`, and `count / n_pairs` with
  `n_pairs = n_valid * L_i`. Both equal the oracle.
- **A15 (C2).** Production uses `np.log` on `np.arange(1, k+1)` and `lam[:k]`, and P10's fsum
  closed form with ū = fsum/k. The oracle uses `math.log`. The results were bit-identical on
  all 30 cells, but that is not guaranteed in general.
- **A16 (C1).** Production uses `n_train = arrays["x"].shape[0]`, the row count of `train.npz`;
  the oracle reads the manifest's `split_counts.train`. Different source, same value (400).
- **A2, A3, A5, A9–A11, A17.** The fixture discriminated these (§2), and production equals the
  oracle. The hash recipes are documented only in `predict.py`'s module docstring, lines 68–72,
  not in 07.

### 3.4 One more ambiguity, found while reading the code

It is not counted in Phase A's seventeen.

- **A18 (07:1526–1528).** When both escalation reasons could apply, 07 does not say which one
  is reported.
  - Production (`predict.py` `select_pair`) evaluates checks 1, 4 and 5 always, and checks 2
    and 3 only when a zero *and* a positive setting both exist. It reports
    `order_check_failed:<smallest n>` **before** `no_zero_setting`.
  - The oracle reports `no_zero_setting` first.
  - The two diverge only when no setting is zero **and** check 1, 4 or 5 fails. The fixture
    never does that.

### 3.5 Observation, not a defect

`n_excluded` (07:1001, :1767, :1978) is defined as N·d_fam − `n_modes`. Production files the
mean over draws of (N·d_fam − n_valid·L_i). The two are equal bit for bit whenever the mean of
the pair counts is exact, which holds for n_draws = 64 and n_draws = 8 because dividing an
integer sum by a power of two is exact. It is filed identically on the fixture and on the real
pool.

### 3.6 Probe of a path the fixture never reaches

The fixture never puts a pair near the threshold (§1.4 item 1), so I tested production's
`aggregate.unstable_count` against the materialized brute force directly (`probe_counter.py`).
I used:

- 900 adversarial cases;
- random log-normal r and t;
- t containing thresh/r_k and both `nextafter` neighbours of it, for every k;
- r containing 0 and the subnormal 5e-324;
- NaN entries in t;
- thresholds 1, 1 − 1e-6 and 1 + 1e-6.

**Production matched the brute force in all 900 cases.** The naive `t > thresh/r` test is
wrong in 819 of them, which shows that the probe really exercises the rounding boundary.

### 3.7 Verdict

**Production matches the spec.** On the fixture:

- every filed value agrees at `%.12g`;
- every float but one report-only field agrees bit for bit;
- no (b) defect was found;
- the code I read for paths the fixture does not exercise (the exact counter, the degenerate
  input raises, the escalation logic, the equal-row check) also follows 07.

**The spec is not yet unambiguous.** There are 18 ambiguities (A1–A17, plus A18 from Phase B).
Two gate-1 CSV columns (A2) and the μ subsample (A3) cannot be reproduced from 07 alone, and
bit identity across implementations (A1) holds only because the oracle happened to make the
same evaluation-order choices as production.

---

## 4. Spec-fix recommendations (exact wording for 07)

Each fix writes **production's actual behaviour** into 07, so that no frozen code changes.
Line numbers are those of the current 07.

**F1 (A1, A12, A13, A14). Replace 07:506–507.** The current text is "The exact semantics are
pinned because the count is hashed at gate 1: two correct implementations must not differ by one
pair at a rounding boundary." Replace it with:

> The exact semantics are pinned because the count is hashed at gate 1. They fix how a computed
> product is compared, not how r_k and t_ℓ are computed. Two implementations agree bit for bit
> only if they also evaluate every expression in the order §7's "Evaluation order" row gives,
> on the pinned numpy/scipy/OpenBLAS, single-threaded. An implementation that reorders any of
> those expressions agrees to about 1e-14 relative in r and t. Its counts can then differ only
> on pairs within that distance of the threshold, and `_eps_lo` / `_eps_hi` bound how many such
> pairs a cell has. The bit-for-bit guarantee is the determinism contract's (01 §6.6): same code,
> same machine.

**Add a row to the §7 table (after 07:1959),** item "Evaluation order (bit-exactness)":

> - Σ = `(x.T @ x) / n`, then `(Σ + Σ.T) / 2`.
> - x̄ = `x.mean(axis=0)`; C = `(xc.T @ xc) / n`, then symmetrized.
> - Σ₁₁ = `Σ * P`; Σ_X1 = `Σ * ρ[None, :]`.
> - M = `v_v.T @ Σ_X1 @ v_v`, with `v_v = np.ascontiguousarray(V[:, :n_valid])`.
> - c = `np.diagonal(M).copy()`; r = `np.abs(c) / a`;
>   δ_dec = `np.linalg.norm(M − np.diag(c)) / np.linalg.norm(M)`.
> - W_p = `(g * W_out) @ (g * W_in)`.
> - t = `p_tgt / s[valid]`; t_eq = `p_tgt / (s / s[:, :1])[valid]`; t^R = `t * overlap`.
> - overlap = `np.abs(np.einsum("il,li->l", U, Vh))`.
> - Every D8 mean is `float(np.mean(np.asarray(v, dtype=np.float64)))`, and every SD is
>   `np.std(v, ddof=0)`.
> - The per-draw fraction is `count / (n_valid_data * L_valid_i)`, with the integer product
>   formed first.
> - Geometric means are `float(np.exp(np.mean(np.log(v))))`, over v in the order D10 / D11 give.

**F2 (A2). In D15's identity row (07:1769), and as a fourth serialization pin in the §7 CSV row
(07:1978), add:**

> `mu_subsample_sha256` = `hashlib.sha256(x.tobytes()).hexdigest()`, where x is the (n, N)
> C-contiguous float64 array passed to `data_side_from_x`, with rows in `mu_subsample.json`
> order. `mask_moments_sha256` = `hashlib.sha256(ρ.tobytes() + P.tobytes()).hexdigest()`,
> where ρ (T,) and P (T, T) are the **token-level** float64 moments `keep_moments` returns on
> the main stream (`rng(12345)`), in C order and before `expand_moments`. The replicate stream
> is not hashed, and p_tgt is not part of either hash.

**F3 (A3). Replace 07:581–583's "Samples: n = min(train_n, 20,000) from the train split, drawn
with `rng(0)`, as 01 §6.2 and 03 §5.1 specify" with:**

> Samples: the n = min(n_train, 20,000) train-split rows listed in the dataset's
> `mu_subsample.json` (03 §5.1), in file order. The μ pipeline never redraws them. It reads the
> file through `jepa_mu.mu.reader`, which checks its sha256 against the manifest, and asserts
> `seed == 0` and `len == min(cap, n_train)`. Prep draws the list with `rng(0)` by
> `<registry.subset's exact algorithm, written out>`.

The reviewer must fill in the placeholder: I did not read `registry.py`.

**F4 (A4). Replace 07:775's "p_tgt = the mean, over the same 1,024 D3 mask draws, of
|target set| / T" with:**

> p_tgt = `float(draws.target.mean())` over the same 1,024 draws: the pooled fraction
> Σ_j |target_j| / (1,024·T), rounded once. It is not the mean of the per-draw fractions
> |target_j|/T, which is one ulp lower when T is not a power of two (crop: fl(12/23) against
> its predecessor).

**F5 (A5). At 07:1559, "SE_d = std(d, ddof=1)/√64" becomes:**

> SE_d = std(d, ddof=1)/√n_draws (√64 at P0; under a `--fixture` override, n_draws is the
> fixture's)

**F6 (A6). At 07:1550–1551, after "with everything identical except the mask stream", add:**

> : its own fresh `default_rng(12346)` and hence its own ρ, P and realized p_tgt, with the same
> 64 predictor draws evaluated at that p_tgt

**F7 (A7). At the end of D11's Rule (07:1181), add:**

> Evaluation order (as built, as for t̄ and r̄ in D10): T_b = `exp(np.mean(np.log(0.5 /
> s[valid])))`, with s[valid] in (draw, mode) row-major order, from the backbone's first grid
> cell in sorted `cell_id` order. The other grid cells are asserted bit-identical to it.

**F8 (A8). At 07:1771, "(report-only, per backbone, repeated in its cells)" becomes:**

> (report-only; from each cell's own `PredSide`, so an init-gain row reports its g-scaled W_p,
> which equals the g = 1 value up to rounding)

**F9 (A9). At 07:2108–2111, after "asserts the lengths 9 / 6 / 9, except under `--fixture`",
add:**

> `domain_cells` holds only the domains that have at least one primary cell, so a fixture pool
> may omit a domain without raising. A row whose domain is neither `anchor` nor a key of θ\*
> raises.

**F10 (A10, A11).**

- At 07:1769, after `dataset`, add "(the pool row's slug, so `cell_id` = `{dataset}__{backbone}`;
  not the slug whose data the row reads)".
- At 07:1571, add "`lo` and `hi` are pool slugs".

**F11 (A15, A16). In 04 §6's C1/C2 notes (04:298–308), add:**

> C1's n_train is the row count of the processed `train.npz` array `x`, which equals the
> manifest's `split_counts.train`. C2's logs are natural, `np.log` of
> `np.arange(1, k + 1, dtype=float64)` and of `lam[:k]`, and P10's closed form uses
> ū = fsum(u)/k and v̄ = fsum(v)/k.

**F12 (A17). At 07:861, after "For each draw i = 0…63", add:**

> (a fixture override `n_init_draws = n` takes the first n draws of the same stream)

**F13 (A18). At 07:1526–1528, after "If no setting is zero, or any order check fails, no pair is
selected", add:**

> Checks 1, 4 and 5 are always evaluated. Checks 2 and 3 are evaluated only when both a zero and
> a positive setting exist. If any evaluated check fails, the reason is
> `order_check_failed:<n>` with the smallest failing n. Only when every evaluated check passes
> and no setting is zero is the reason `no_zero_setting`.

**F14 (§3.5, optional). At 07:1001 and 07:1767, add:**

> `n_excluded` is filed as the mean over draws of (N·d_fam − n_valid_data·L_valid,i), which
> equals N·d_fam − `n_modes` exactly at n_draws = 64

### 4.1 Fixture recommendations (not 07; for `tests/fixtures/make_mu_fixture.py`)

The match in §1 is only as strong as the fixture's coverage (§1.4). Five additions would cover
the paths that are now never reached.

1. **A cell with a pair within 1e-6 of the threshold, so that `_eps_lo` ≠ `_eps_hi`.** For
   example, scale one row's data so that some r_k·t_ℓ lands at fl(1 ± 1e-9). Without it, D1's
   boundary pin is tested only by unit tests, never end to end.
2. **A cell with c_k < 0 (`n_negative_c` > 0).** Strongly correlated coordinates with very
   uneven ρ.
3. **A multiblock row.** It needs a 64-token tokenizer (`starlightcurves`, or a small `img`
   array), so that D13's batch semantics and a variable-size p_tgt reach the output. It costs
   at most a minute of mask simulation.
4. **A gain-grid r_max inside a mixed band.** This exercises the mixed class and order check 3.
5. **An audio-domain primary set of 9 cells.** This covers the n = 9 median that the real pool
   uses for ts and tab.

---

## 5. Spec fixes applied (2026-11-18)

**Commit `f837ea6`** on `phase1-p0`, "docs(07): clean-room clarifications F1-F14 (Flag 38)".
It touches only `docs/architecture/07-mu-estimator.md` (227 insertions, 29 deletions). The
author and committer are the user's identity, with no trailers. No code changed.

### 5.1 Where each fix landed in 07

| Fix | 07 location | Production function cited |
|---|---|---|
| F1 | D1 "Why" (the bit-exactness bullet, rewritten); D1 rule (counter); new §7 row "Evaluation order (bit-exactness)" after the linear-algebra row; §7.1 `pred_side_from_matrices` step 3 (overlap) | `spectrum.second_moment`, `.centred_covariance`, `.masked_moments`, `.data_side_from_x`; `predictor_side.predictor_side`, `.pred_side_from_matrices`; `aggregate.cell_summary`, `._mean`, `._sd`, `._geo_mean`, `.unstable_count`; `predict.assert_single_threaded` and the thread pins at the top of `predict.py` |
| F2 | D15: two new bullets after the field table, and a pointer in the identity row; §7 CSV row, pin (4) | `predict.compute_row`, `predict.mask_moments`; `predict.py` docstring lines 68–70 and 71–72 |
| F3 | D2 "Samples" (rewritten, three sub-bullets); D2 C2 step text ("the same n rows, in the same order") | `splits.subset`, `splits.write_index_file`, `reader.load_train`, `reader.load_index`, `predict._subset` |
| F4 | D5 p_tgt; §7 p_tgt row | `predict.mask_moments`; the `masks.mu_draws` docstring |
| F5 | D13 readout (√n_draws, d_i over n_draws) | `predict.mask_grid_readout`, `predict.per_draw_fractions` |
| F6 | D13 replicate | `predict.compute_row` |
| F7 | D11 rule (new "Evaluation order" sub-bullets) | `aggregate.pred_factor_scalar`, `._geo_mean`, `.side_ablations` |
| F8 | D15 table, non-normality group label | each cell's `PredSide` |
| F9 | §7.1 `h2_theta_star` bullets | `predict.compute`, `aggregate.h2_row_fields` |
| F10 | D15 identity row (`dataset`); D13 `mask_grid_readout` (`lo` / `hi`); §7 CSV row, pin (5) | `predict.py` docstring lines 66–67 |
| F11 | new §7.1 paragraph "C1 and C2, as built", after the `c2_spectral_slope` signature. **Not in 04** (another agent's file); Flag 38 says 04 §6 should mirror it | `predict.load_train`, `reader.load_train`, `controls.c1_log_size`, `.c2_spectral_slope`, `._ols_slope` |
| F12 | D6 rule, after the two draw lines | `predictor_side.init_draws` |
| F13 | D13 escalation (two new sub-bullets) | `predict.select_pair` |
| F14 | D8 `n_modes` / `n_excluded` bullet; D15 diagnostics row | `aggregate.cell_summary` |

Changes from the §4 wording, all made after reading the code:

- **F3's placeholder is filled.** Prep draws with
  `splits.subset(n_train, 20000, seed=0)`, which is
  `np.sort(np.random.default_rng(0).choice(n, size=min(k, n), replace=False))`. Called as
  `subset(400, 320, 0)`, it reproduces the fixture's three `mu_subsample.json` files
  exactly. So **A3 is closed in full**, not left partly open.
- **F1's row adds two pins.** Σ₁₁ is symmetrized before `eigh`, and the thread pinning is
  stated: `predict.py` hard-sets the three `*_NUM_THREADS` variables before importing numpy,
  and `assert_single_threaded` checks every pool.
- **F4 is softened.** The per-draw mean "can differ in the last bit" when T is not a power
  of two. It is not always one ulp lower. The crop case is given as the measured example.
- **F1's D1 text names the exact bound.** The bound is
  `unstable_count_eps_lo − unstable_count_eps_hi`.

### 5.2 The other items in this pass

- **Flag 38** was appended after Flag 37. It contains:
  - the method;
  - the evidence: 49,469 values with 0 mismatches; 34,640 of 34,670 floats bit-identical;
    900 of 900 probe cases;
  - each F with a one-line why;
  - the A1–A18 → F table (plus F14 as an observation);
  - "Left open: none", with the one limit that is not an ambiguity (a different
    numpy / scipy / OpenBLAS build is 01 §6.6's scope).
- **N1** (D13 H2 fields): "as columns 29 and 30 of the 31-column layout, with
  `c3_mst_slope` as column 31". The positions were checked against the §7 column list.
- **N2** (Flag 28, Task 13 bullet): reflowed into three sentences within the line width.
- **Reader path.** 07 had **no** hits for `registry`, `load_arrays` or `load_split` before
  this pass, so there was no wrong text to correct. D2 now states the reader path
  positively (F3). After this pass, `registry` appears three times, all correct: once in
  D2's "not through `jepa_mu.data.registry`", and twice in Flag 38's note on this grep.
- **TAB ID rule** (the coordinator's follow-up message). Both places said "executor pin,
  for user confirmation", and both now say "user-confirmed at G1 (2026-11-18; gate-ledger
  Entry 5)": §8 item 13 ("*New in the same round*") and Flag 30 ("*New:*"). The other four
  G1 items (TS span, absolute 12, one-sided domain, AudioMNIST) do not appear in 07, so
  there was nothing to update. Flag 38's "Also in this pass" mentions it in one line.

### 5.3 Checks run

- `uv run --frozen ruff format --check .`: "90 files already formatted", exit 0.
- `git diff --check -- docs/architecture/07-mu-estimator.md`: no output, exit 0 (run
  before the commit).
- Every edited table row still has exactly three unescaped `|`, so no column broke. Every
  added prose line is within 93 characters, except one line that holds the report's path
  in code.
- **Not run:** a markdown renderer. No tests either, because no code changed.

### 5.4 Text for `99-redteam-report.md` §6.5 line 27 (for the docs agent; 99 not edited)

```markdown
27. *07 Flag 38 — clean-room clarifications F1–F14 (D1, D2, D5, D6, D8, D11, D13, D15, §7,
    §7.1; the clean-room review, commit `f837ea6`):* **ACCEPT** (controller ruling;
    documentation now matches the code).
    - An implementation of μ written from 07 alone, without the μ code, its tests or its
      goldens, matched production on all 49,469 cell values of the 30 fixture cells at
      `%.12g`. It also matched on `degeneracy_report.json`, `smoke_pair.json` and the CSV.
      - In process, 34,640 of the 34,670 cell floats are bit-identical. The other 30 are
        the report-only `overlap_median`, at most 9.2e-16 apart.
      - `aggregate.unstable_count` matched the brute force on 900 adversarial boundary
        cases.
    - No production defect was found. But 07 left 18 choices open (A1–A18). F1–F14 write
      production's choice into 07, citing the function that implements each one, and they
      close all 18. No code changes, and no G1 value changes.
    - The material fixes:
      - D1's bit-exactness across implementations now rests on a §7 "Evaluation order"
        row (F1).
      - The bytes behind the two gate-1 hash columns are pinned (F2).
      - The μ subsample's draw (`splits.subset`) and its read path (`mu/reader.py`) are
        stated (F3).
      - p_tgt is the pooled target fraction (F4).
    - 04 §6 should mirror 07 §7.1's new "C1 and C2, as built" paragraph (F11).
    - Source: `docs/audits/cleanroom-mu-estimator-2026-11-18.md`, §2–§5.
```

`oracle.py`, `compare.py` and the other scripts stay in the scratchpad
(`/tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/cleanroom/`)
for the re-run on the extended fixture.

### 5.5 Review follow-up (2026-11-18)

A review of Flag 38 spot-checked F1–F14 against the code, and all 14 matched. Its findings
were fixed in 07, in the commit "docs(07): Flag 38 scope and coverage wording (review N3,
N6)":

- **N3 (Important).** Flag 38 had said the oracle was "written from 07 alone", which
  overstated its independence. It now lists:
  - what Phase A read;
  - what the oracle imported from production (`tokenizers`, `masks`, `recipes`), which
    this review therefore did not check independently. The tokenizers clean-room check,
    `docs/audits/cleanroom-tokenizers-2026-11-18.md`, matches.
  - that A2 and A4 were steered by docstrings;
  - §1.4's coverage limits, with the extended-fixture re-run pending.

  "Left open: none" now reads "none of A1–A18, the ambiguities this review found".
- **N6.** The two "04 §6 should mirror" notes now say that 04 §6 mirrors the paragraph
  (04 Flag 14, commit `d3f98e8`).
- **D1 and F1 (xi), the counter.** The cell counts come from `aggregate._n_above`, called
  per draw and threshold inside `cell_summary`. The public `aggregate.unstable_count`
  wraps the same function and serves C4/C5. The 900-case probe (§3.6) tested
  `unstable_count`, so it covers `_n_above` through that wrapper.
- **N11.** §5.4's draft no longer calls this report untracked, and the note at the top
  records the move.

---

## 6. Re-run on extended fixture (a2216a5), 2026-11-18

**Verdict: production matches the oracle on every value, and on the five new paths too.
There is no mismatch, so nothing needs classifying as (a) or (b).** The one bit-level
difference is the known report-only `overlap_median` (A12), at most 9.2e-16.

### 6.1 Setup

- **Tree.** HEAD `a2216a5`, with a clean working tree. The fixture has 41 cells, up from 30.
  The new rows are:
  - `fxaua` (64 tab tokens under the `cifar100` multiblock mask);
  - `fxaub` (c_k < 0);
  - `fxauc` (float16 32×32 audio, `sc35` spectrogram tokenizer and `spec_block` mask);
  - `fxpisbnd` (the threshold-boundary gain);
  - `fxpismix` (a mixed smoke setting).

  The three `fxau*` rows make audio a 9-cell domain.
- **The oracle is unchanged.** `oracle.py` was last modified at 13:52:30. That is before
  the Phase A comparison output (13:53:26), so before any production code was read. Its
  sha256 is `d3234b77…ea24`. It ran as is: it needed no change for spec_block, multiblock,
  float16 input or the new rows. I read production code in Phase B, so the person running
  this is no longer blind, but the code that ran is the blind Phase A code.
- **Production** ran as `uv run --frozen python -I -m jepa_mu.mu.predict --fixture
  tests/fixtures/mu_fixture --out <scratchpad>/cleanroom/rerun_a2216a5/prod/mu-v1`. That
  run went into the scratchpad, not `prereg/`, and touched no real data.
  - Its CSV is **byte-identical** to `tests/golden/mu_fixture_predictions.csv`.
  - The sha256 of its `OUTPUTS.sha256` is `87d49e65…f415`, which equals
    `GOLDEN_OUTPUTS_SHA256`.

  So the files compared below are the golden ones.
- **Comparisons:**
  - the unchanged `compare.py`;
  - the unchanged `bitcheck.py` (in process, unrounded);
  - a new `rerun_report.py`, which adds the maximum absolute difference, compares the
    oracle against the golden CSV per column, and checks the new paths. It reads only the
    output files and imports nothing from `jepa_mu`.

  Raw output is in `<scratchpad>/cleanroom/rerun_a2216a5/`: `compare.txt`, `bitcheck.txt`,
  `rerun_report.txt` and `newpaths_extra.txt`.

### 6.2 Values compared

| Comparison | Values | Mismatches | Max rel | Max abs |
|---|---|---|---|---|
| 41 cell JSONs, 53 fields (oracle vs production) | 73,745 | 0 | 4.96e-12 | 4.98e-6 (`mu_max_max`, a value of order 10⁶) |
| `degeneracy_report.json` | 109 | 0 | 8.59e-13 | 3.75e-13 |
| `smoke_pair.json` | 133 | 0 | 2.45e-12 | 1.96e-11 |
| golden CSV, 41 rows × 29 columns | 1,189 | 0 | 3.86e-12 | 4.19e-7 (`mu_max`) |
| **total** | **75,176** | **0** | | |
| in process, unrounded cell floats | 54,752 | 40 not bit-identical, all `overlap_median` (A12), ≤ 9.22e-16 | | |

How to read the comparison:

- A "mismatch" is any exact failure (an int, bool, string, hash or null position) or any
  float whose `%.12g` string differs.
- Every relative difference is below 5e-12, which is the `%.12g` rounding of the files.
- The absolute differences scale with the value. The largest are on `mu_max*` and
  `t_modes_per_draw`, which reach 10⁵–10⁶ on modes with tiny singular values.
- In process, everything else is bit-identical: `degeneracy_report` (41 floats),
  `smoke_pair` (67 floats) and θ\*.

**Per column, oracle vs the golden CSV.** A max of 0 means the column is exact (ints,
strings, hashes, bools).

| column | values | max rel | max abs |
|---|---|---|---|
| `cell_id`, `dataset`, `backbone`, `domain`, `role` | 41 each | 0 | 0 |
| `unstable_count`, `_min`, `_max`, `_eps_lo`, `_eps_hi` | 41 each | 0 | 0 |
| `unstable_count_sd` | 41 | 3.34e-12 | 1.79e-10 |
| `mu_max` | 41 | 3.86e-12 | 4.19e-7 |
| `frac_unstable` | 41 | 1.02e-12 | 4.82e-13 |
| `data_side_only`, `pred_side_only` | 41 each | 0 | 0 |
| `pred_factor_scalar` | 41 | 1.30e-12 | 2.17e-11 |
| `c1_log_size` | 41 | 7.83e-13 | 2.04e-12 |
| `c2_spectral_slope` | 41 | 2.89e-12 | 3.70e-12 |
| `n_modes`, `n_excluded` | 41 each | 0 | 0 |
| `decoupling_residual` | 41 | 1.86e-12 | 4.00e-13 |
| `mu_subsample_sha256`, `mask_moments_sha256` | 41 each | 0 | 0 |
| `frac_unstable_eq` | 41 | 1.86e-12 | 5.00e-13 |
| `unstable_count_eq` | 41 | 0 | 0 |
| `mu_max_eq` | 41 | 3.58e-12 | 4.76e-8 |
| `pred_init_gain` | 41 | 0 | 0 |
| `theta_star_domain` | 41 (24 non-null) | 2.38e-13 | 2.07e-13 |
| `h2_predicted_positive` | 41 | 0 | 0 |
| `c3_mst_id`, `c3_mst_slope` | — | not compared: the oracle does not compute C3 (04 §6.1) | |

**The cell-JSON fields that are not CSV columns:**

| field | values | max rel | max abs |
|---|---|---|---|
| `t_modes_per_draw` | 62,976 (45,312 floats) | 4.96e-12 | 4.76e-7 |
| `r_modes` | 3,971 | 4.90e-12 | 4.99e-12 |
| `lam_centred` | 4,040 | 4.77e-12 | 4.94e-11 |
| `spectral_radius_over_smax` | 328 | 1.25e-12 | 4.99e-13 |
| `counts_per_draw`, `n_excluded_pred` | 328 each | 0 | 0 |
| `mu_max_min` / `mu_max_max` | 41 each | 1.95e-12 / 4.31e-12 | 4.85e-8 / 4.98e-6 |
| `frac_unstable_rayleigh` / `_sd` / `_replicate` (2 cells) | 41 / 41 / 2 | ≤ 3.30e-12 | ≤ 4.78e-13 |
| `overlap_median` | 41 | 8.76e-13 | 3.73e-14 |
| `p_tgt`, `t_bar`, `r_bar` | 41 each | ≤ 1.87e-12 | ≤ 2.70e-11 |
| `upstream_sorted_count` / `_total` / `_frac` (anchor) | 3 each | 0 / 0 / 3.34e-13 | 0 / 0 / 3.33e-13 |
| `r_tight_tilde` and its min / max; `n_valid_data`, `n_excluded_data`, `n_negative_c` | 41 each | 0 | 0 |

### 6.3 The new paths

1. **The boundary ε counts.** Two cells now have `_eps_lo` ≠ `_eps_hi`, and the oracle's
   materialized brute-force count agrees with production's on every per-draw count, at
   all three thresholds.
   - `fxpisbnd__b1`: count / eps_lo / eps_hi = 1348.125 / 1348.125 / 1348.0 in both.
     Draw 5 has one pair (k = 8, ℓ = 3) with fl(r·t) = 1 + 3.0e-7. It is counted above 1
     and above 1 − 1e-6, but not above 1 + 1e-6.
   - `fxauc__b3` (unplanned): 194198.875 / 194199.125 / 194198.875 in both. Draws 1 and 2
     each have one pair at 1 − 9.99e-7 and 1 − 6.10e-7. Both are counted only at
     1 − 1e-6.
   - **Still not exercised end to end:** a pair within a few ulps of the threshold. The
     nearest is about 1.35·10⁹ ulps away (3e-7). D1's ulp-level semantics, including
     fl(r·t) > thresh against t > thresh/r, are still covered only by the 900-case probe
     (§3.6) and the unit tests.
2. **c_k < 0.** `fxaub` has `n_negative_c` = 2 in all three cells, in both implementations.
   A note on the brief's wording: 07 does **not** exclude negative c_k. D4 keeps them and
   uses r_k = |c_k|/a_k (D7 excludes on a_k only), so `n_valid_data` is 16 of N = 16.
   `r_modes` agree to `%.12g`, and are bit-identical in process. So the |c| branch is now
   exercised, and agrees.
3. **Multiblock moments.** `fxaua` runs the `cifar100` multiblock mask.
   - Its per-draw target-union size ranges over 9–41 tokens, so p_tgt is no longer a
     constant per draw.
   - p_tgt = 0.4258880615234375 in both. That is the anchor's pinned 0.42589, as it must
     be: same mask, same stream. Pooled and per-draw-mean p_tgt are equal here, because
     T = 64 is a power of two (F4 predicts this).
   - `mask_moments_sha256` and `mu_subsample_sha256` agree, and all `frac_unstable`
     values agree.
   - 15 of the 64 tokens are never in any context draw, so Σ₁₁ has 15 zero rows. D7
     excludes exactly those 15 modes in both implementations.
   - **Caveat.** The oracle imports `masks.mu_draws` and `keep_moments`, so equal moments
     here show only that both sides used them the same way. They are not an independent
     check of the multiblock sampler. That check is
     `docs/audits/cleanroom-masks-2026-11-18.md`, where every multiblock row, `cifar100`
     included, is bit-exact.
4. **The smoke pair.** All 12 settings get the same class on both sides:
   - fxpis0002, fxpisbnd, fxpis0005 and fxpis0010 are positive;
   - fxpismix (g = 6.93413, per-draw counts 0–1) is mixed;
   - fxpis0020 through fxpis1000 are zero.

   The pair is {mulo: fxpis0020, g = 10; muhi: fxpis0010, g = 5}, with no escalation, on
   both sides. Order check 3 now meets its mixed setting between muhi and mulo, and it
   passes.

   The mask-grid readout is lo = fxctx30, hi = fxctx85, with se_diff 2.2811357e-4 (√8)
   and `separated` true, on both sides.

   **Still not exercised:** the escalation branch, and with it the A18 / F13 precedence.
   This matters because the oracle checks `no_zero_setting` before the order checks, and
   F13 pins the reverse. On a fixture that reached that case, the oracle would disagree,
   and the oracle would be wrong (class (c)).
5. **The 9-cell median.** Audio has 9 primary cells, and θ\*_audio = 0.869227409362793
   bit for bit (np.median of 9 values: the 5th). The other domains:
   - ts (6 cells, an even median, the mean of 0.818550441576 and 0.984344482422) gives
     0.901447461998981;
   - tab (3 cells) gives 0.9994959677419355.

   Two cells sit exactly on their domain's θ\*: `fxtab__b1` (the odd median of 3) and
   `fxauc__b2` (the median of 9). On both, `>=` makes `h2_predicted_positive` true, and
   the two sides agree on all 24 primary cells.

### 6.4 What is still not covered

- **ulp-level boundary pairs end to end** (point 1 above).
- **The escalation branch and A18 precedence** (point 4 above).
- **A data-side a_k near the 1e-12 relative floor.** Every excluded value is at
  rounding-level zero (|a_k/a_1| ≤ 1.1e-16: `fxtab` 8 modes, `fxaua` 15). Every kept value
  is ≥ 1.6e-5 (`fxauc`). So the D7 cut is decided by about 11 orders of magnitude.
- **64 init draws.** The fixture still overrides `n_init_draws` to 8.
- **C3** (`c3_mst_id`, `c3_mst_slope`, `c3_n_distinct`). The oracle does not compute it.
- **The tokenizer, mask and recipe code.** The oracle imports it, so this run does not
  check it independently (Flag 38 records this). The tokenizers and masks have their own
  clean-room reports.

**One bit-level difference, the same as before.** `overlap_median` differs in the last
bits on 40 of 41 cells (≤ 9.22e-16), because the oracle uses a per-mode `@` and
production uses `einsum`. Under the 07 the oracle was written from, this is class (a)
(A12). F1 now pins `einsum`, so under 07 as it stands it is an oracle-side departure (c),
in a report-only field. I left the oracle unchanged, so that this re-run tests the same
blind code.
