# Clean-room fidelity check: `src/jepa_mu/data/masks.py`

*2026-11-18. Production under test: `masks.py` at commit `a968676`, clean in the working tree,
sha256 `212d6a94ad7e9d3d1130d1877a658fe9b5fa1efdbca1882804a768e5f97788ef` (unchanged across every
run below). numpy 2.3.5 and scipy 1.17.1 from `uv.lock`. Every run used `uv run --frozen python -I`.*

## Verdict

**Faithful. No (b) defect.**

- **All 37 `MASK_SPECS` rows match.**
  - 32 rows are **bit-exact**. This covers every ts_span, spec_block and multiblock row. Under
    `default_rng(12345)` and 1,024 μ-mode draws, the oracle's context, target,
    `keep_moments`, `context_moments` and p_tgt equal production's. These matches came from
    the spec-natural numpy primitive at every point the spec leaves open, on the first try.
  - The 5 tabular rows differ only in their RNG primitive. The oracle used
    `rng.choice(F, k, replace=False)`; production uses `rng.permutation(F)[:k]`. With that
    one swap, all 5 rows are bit-exact too.
- **Distributional tier.** 321 pre-stated tests ran on independent seeds, and none has
  p < 1e-3 (min p = 0.0062). 459 exact invariant checks gave 0 violations. The pinned anchor
  p_tgt is 0.4258880615 (spec: 0.42589). The oracle's analytic expectation is 0.4283734617
  (spec: 0.428373).
- **19 spec ambiguities.** None hides a defect. 8 of them leave the *exact stream* open
  while fixing the distribution: the spec states distributions and supports, not numpy
  calls. The distribution can be re-implemented from the spec, and this oracle shows it. The
  exact stream cannot (§6).

## 0. Scope and what was read

| Read in Phase A (spec) | Read only in Phase B | Never read |
|---|---|---|
| 01 §3 (§3.1–§3.2). 07 D3, D5 (p_tgt rule), D13, §7 contract rows on masks. 03 §1b (incl. §1b.1 R5/R6, §1b.2, §1b.4, §1b.5). 99 §6.4–§6.5 mask and p_tgt lines. **Disclosed extras, incorporated by reference:** 07 §2.3 and §6.3 (D13 says "re-implements … from §2.3's description" and "the exact size map of §6.3"; the §7 row says "§2.3 semantics"), and the mask rows of 03 §3.1–§3.4 (01 §3.2 cites 03 §3.1 as canonical). | `src/jepa_mu/data/masks.py` (all 611 lines), after the Phase A record was frozen (§3) | `tests/data/test_masks.py`, `tests/golden/`, `third_party/`, `.superpowers/` other than this file |

In Phase A, production was used only through `MASK_SPECS`, `sample`, `mu_draws`,
`keep_moments`, `context_moments` and `round_half_up`, plus `inspect.signature` and
`dataclasses.fields` on the returned objects. No docstring or source was read in Phase A. No
tracked file was edited. No data and no μ computation were involved.

Artifacts (scratchpad, may be cleared on reboot), all under
`/tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/cleanroom-mask/`:
`oracle_mask.py` (the oracle), `tier1_exact.py`, `tier1b_probes.py`, `tier2_dist.py`,
`summarize.py`, and the outputs `tier1_n1024.json`, `tier1b.json`, `tier2_all.json` and
`PHASE_A_RECORD.txt` (timestamped, with sha256 of the result files).

## 1. Method

**Oracle.** `oracle_mask.py` is plain numpy plus the standard library. It builds its own
37-row spec table from 03 §1b.4/§1b.5 and 07 D13, not from production's `MASK_SPECS`. That
table is then compared with production's field by field. Every spot where the spec names a
distribution but no call is marked `CHOICE(...)` and can be switched through a `variant`
dict. The first-choice values were:

| Point the spec leaves open | Oracle's first choice | Alternatives tried |
|---|---|---|
| TS ℓ | `int(rng.geometric(0.25))`, redraw while > 8 | inverse CDF from `rng.random()` |
| TS start | `int(rng.integers(0, S − ℓ + 1))` | — |
| audio corner | block 1 top, left, then block 2 top, left, each `rng.integers(0, 5)`; redraw the pair on overlap | col-first; one `integers(0, 25)`; `integers(0, 5, size=2)` |
| tabular subset | `rng.choice(F, k, replace=False)` | `permutation(F)[:k]`; argsort of `random(F)`; `choice(shuffle=False)` |
| multiblock u | `rng.random()` (float64), u_pred then u_enc | `rng.random(dtype=float32)` |
| multiblock corner | top = `integers(0, 8 − h)`, then left = `integers(0, 8 − w)` | left-first |
| multiblock order on one stream | per batch: u_pred, u_enc, then samples 0…B−1, each with 4 targets then its context attempts | — |
| `sample()` on multiblock | one batch of n | ⌈n/256⌉ batches of 256 |

**Oracle self-checks against the spec's own analytic numbers.** These were run before any
comparison with production.
- P(3×3) = 0.484848…, P(4×3) = 0.515152 = 17/33.
- Union coverage: 0.393285 (3×3) and 0.461398 (4×3).
- Exact p_tgt = 0.428373.
- Exact enc-block shares per smoke setting: 0.2: 53.1/46.9; 0.3: 78.1/21.9; 0.4: 100;
  0.5: 34.4/65.6; 0.6: 100; 0.7: 21.9/78.1; 0.85: 100. These are consistent with D13's
  40-batch shares.
- Truncated-geometric GOF for the accepted ℓ: all 9 TS rows have p ≥ 0.007.

**Tier 1 (exact).** For every row: `mu_draws(spec, default_rng(12345), 1024)` from both
implementations, then `array_equal` on context and target, bitwise equality of `keep_moments`
and `context_moments`, and equality of p_tgt. Further checks:
- `sample` against `mu_draws` for the per-sample kinds;
- n calls of 1 against 1 call of n;
- `sample(n)` for multiblock at n = 3, 256 and 512;
- the prefix property;
- the cross-row equalities claimed in 03 §1b.2;
- `keep_moments` at n = 1000 and 777;
- single-choice perturbation probes.

**Tier 2 (distributional).** Production used seed 100000+i and the oracle 200000+i, where i is
the `MASK_SPECS` index, so the seeds are independent. The TS reference used 300000+i with
200,000 draws.
- Sample sizes: 20,000 μ-mode draws per side for the per-sample kinds, and 10,240 per side
  for multiblock (each the first sample of an independent batch of 256, so 2.6 M simulated
  samples per side per row). Training-mode `sample(spec, rng, 256)` ran for 64 batches per
  multiblock row.
- The tabular oracle deliberately used `choice` in Tier 2, so the distributional match does
  not depend on the primitive.
- **Decision rule, fixed before running:** a test fails iff p < 1e-3. Per-entry families
  (tokens, pairs) are Bonferroni-corrected within the family. An exact invariant fails on a
  single violation.

| Test | Statistic, and what passes |
|---|---|
| keep frequency | per token, two-sample Fisher exact on context counts; Bonferroni over non-degenerate tokens. Always/never-context tokens must agree exactly |
| pair moments E[m mᵀ] | per upper-triangular entry (i < j), two-sample Fisher exact on co-keep counts; Bonferroni. Multichannel TS is tested at time level, after asserting alignment |
| pinned 1,024-draw moments | tab: exact two-sided binomial test of each P_ij (i ≤ j) against the closed form. audio: the same against the exact 96-ordered-pair enumeration. TS: Fisher against a 200k oracle reference. multiblock: Fisher against the 10,240-draw oracle run. Bonferroni throughout |
| TS span structure | run lengths of the masked timestep mask, runs per sample, first masked step: 2×K χ² with tail-merged bins (expected count ≥ 5). Production's ℓ is unobservable, because adjacent spans merge, so ℓ itself is tested only in the oracle (accepted ℓ against the truncated pmf; P(raw ℓ ≤ 8) = 1 − 0.75⁸ by binomial test) |
| audio | frequency of each of the 48 unions against uniform (χ² GOF, df 47); 2×48 χ² production against oracle |
| tabular | first-half count against hypergeometric (GOF) and 2×K χ²; Adult: all 3,432 subsets against uniform (χ² GOF, n = 20,000) |
| multiblock | union size against its **exact** pmf (enumeration, GOF); union size, context size: 2×K χ²; rate of context ∩ target ≠ ∅ (Fisher); context fraction (Welch t) |
| p_tgt | multiblock: pinned value against exact, z = (p_pin − 0.4283735)/(SD_draw/√1024); 10,240-draw mean against exact (one-sample t); production against oracle (Welch). Other kinds: exact invariant p_tgt == fl(num/den) |

## 2. Per-spec match table

Tier 1 is bit-exact on context, target, `keep_moments`, `context_moments` and p_tgt, with
`default_rng(12345)` and 1,024 draws. "min p" is the smallest p over that row's Tier 2 tests.
Bonferroni-corrected family p-values are reported as corrected.

| slug | kind | Tier 1 exact | Tier 2 n/side | tests | min p (test) | fails | invariants (violations) | pinned p_tgt |
|---|---|---|---|---|---|---|---|---|
| forda | ts_span | **bit-exact** | 20,000 | 8 | 0.175 (pinned moments) | 0 | 9 (0) | 0.5161290322580645 = 16/31 |
| elecdev | ts_span | **bit-exact** | 20,000 | 8 | 0.174 (first masked step) | 0 | 9 (0) | 0.5 |
| pendigits | ts_span | **bit-exact** | 20,000 | 8 | 0.096 (run length) | 0 | 9 (0) | 0.5 |
| sc35 | spec_block | **bit-exact** | 20,000 | 5 | 0.458 (uniform-48 GOF) | 0 | 10 (0) | 0.5 |
| audiomnist | spec_block | **bit-exact** | 20,000 | 5 | 0.727 (uniform-48 GOF) | 0 | 10 (0) | 0.5 |
| adult | tab_subset | differs with `choice`; **bit-exact with `permutation`** | 20,000 | 6 | 0.386 (first half 2×K) | 0 | 8 (0) | 0.5 |
| helena | tab_subset | differs with `choice`; **bit-exact with `permutation`** | 20,000 | 5 | 0.049 (pairs, Bonf. 351) | 0 | 8 (0) | 0.5185185185185185 = 14/27 |
| jannis | tab_subset | differs with `choice`; **bit-exact with `permutation`** | 20,000 | 5 | 0.463 (pairs, Bonf. 1,431) | 0 | 8 (0) | 0.5 |
| cifar100 | multiblock | **bit-exact** | 10,240 | 11 | 0.155 (union size vs exact pmf) | 0 | 17 (0) | 0.4258880615234375 |
| starlightcurves | ts_span | **bit-exact** | 20,000 | 8 | 0.0062 (pairs, Bonf. 2,016) | 0 | 9 (0) | 0.5 |
| wafer | ts_span | **bit-exact** | 20,000 | 8 | 0.0072 (oracle self-check ℓ GOF) | 0 | 9 (0) | 0.5263157894736842 = 10/19 |
| twopatterns | ts_span | **bit-exact** | 20,000 | 8 | 0.353 | 0 | 9 (0) | 0.5 |
| crop | ts_span | **bit-exact** | 20,000 | 8 | 0.135 | 0 | 9 (0) | 0.5217391304347826 = 12/23 |
| melbournepedestrian | ts_span | **bit-exact** | 20,000 | 8 | 0.275 (run length) | 0 | 9 (0) | 0.5 |
| spokenarabicdigits | ts_span | **bit-exact** | 20,000 | 8 | 0.087 (pairs, time level) | 0 | 9 (0) | 0.5217391304347826 = 12/23 |
| sc35b | spec_block | **bit-exact** | 20,000 | 5 | 0.329 | 0 | 10 (0) | 0.5 |
| sc35c | spec_block | **bit-exact** | 20,000 | 5 | 0.085 (2×48 χ²) | 0 | 10 (0) | 0.5 |
| sc11 | spec_block | **bit-exact** | 20,000 | 5 | 0.305 | 0 | 10 (0) | 0.5 |
| higgs | tab_subset | differs with `choice`; **bit-exact with `permutation`** | 20,000 | 5 | 0.037 (pinned vs exact, Bonf. 406) | 0 | 8 (0) | 0.5 |
| aloi | tab_subset | differs with `choice`; **bit-exact with `permutation`** | 20,000 | 5 | 0.286 | 0 | 8 (0) | 0.5 |
| cifar100ctx20 | multiblock | **bit-exact** | 10,240 | 11 | 0.123 (pinned p_tgt z) | 0 | 15 (0) | 0.4319915771484375 |
| cifar100ctx30 | multiblock | **bit-exact** | 10,240 | 11 | 0.309 | 0 | 15 (0) | 0.429718017578125 |
| cifar100ctx40 | multiblock | **bit-exact** | 10,240 | 11 | 0.218 | 0 | 15 (0) | 0.4255523681640625 |
| cifar100ctx50 | multiblock | **bit-exact** | 10,240 | 11 | 0.075 | 0 | 13 (0) | 0.426605224609375 |
| cifar100ctx60 | multiblock | **bit-exact** | 10,240 | 11 | 0.136 | 0 | 13 (0) | 0.4279937744140625 |
| cifar100ctx70 | multiblock | **bit-exact** | 10,240 | 11 | 0.0093 (context fraction Welch) | 0 | 13 (0) | 0.4285736083984375 |
| cifar100ctx85 | multiblock | **bit-exact**; equals `cifar100` | 10,240 | 11 | 0.0128 | 0 | 17 (0) | 0.4258880615234375 |
| cifar100pis0002 … pis1000 (10 rows) | multiblock | **bit-exact**; each equals `cifar100` | 10,240 each | 11 each | 0.040–0.284 | 0 | 17 each (0) | 0.4258880615234375 |

Totals: 321 tests, 0 below 1e-3. 3 fall below 0.01 and 9 below 0.05, against about 3 and
16 expected by chance; Bonferroni makes the family tests conservative. 459 invariant checks, 0
violations.

**Exact invariants checked**, on both the pinned 1,024 and the large run:
- TS: |target| = C·M_t; time alignment across channels; context = ¬target.
- Audio: |target| = 32; the target is one of the 48 two-disjoint-4×4 unions; context = ¬target.
- Tabular: |target| = k; context = ¬target.
- p_tgt equals fl(M_t/S), 1/2 or fl(k/F) bit for bit (07 D5's "exactly").
- Multiblock:
  - |context| ≥ 5;
  - row 7 and column 7 are never context and never target;
  - the target is a union of blocks of a single allowed size (necessary-condition check on
    the first 2,048 draws);
  - the context lies inside some allowed enc block;
  - anchor-configured rows: context ∩ target = ∅, and the context is exactly the lowest-k
    raster tokens of (7×7 block at (0, 0)) \ target;
  - 0.2–0.4: |context| = 5 exactly;
  - `sample(…, 256)`: one context length per batch, and one target block size per batch
    (64 batches).

**Multiblock detail** (10,240 independent batches per side). The "07 D13" column is the
golden oracle's 40-batch figure. It is informational: the golden shares one 40-batch size mix,
so these are not tests.

| row | realized context, prod ± SE | oracle | 07 D13 | crop length, prod min–max | P(context ∩ target ≠ ∅), prod / oracle | mean p_tgt prod / oracle (exact 0.428373) |
|---|---|---|---|---|---|---|
| cifar100 | 0.1692 ± 0.0005 | 0.1686 | 0.1695 | 6–17 | 0 / 0 | 0.42818 / 0.42769 |
| ctx20 | 0.078125 (exact) | 0.078125 | 0.0781 | 5–5 | 0.0242 / 0.0260 | 0.42916 / 0.42890 |
| ctx30 | 0.078125 (exact) | 0.078125 | 0.0781 | 5–5 | 0.0115 / 0.0100 | 0.42801 / 0.42863 |
| ctx40 | 0.078125 (exact) | 0.078125 | 0.0781 | 5–5 | 0.0028 / 0.0031 | 0.42866 / 0.42887 |
| ctx50 | 0.0821 ± 0.0001 | 0.0823 | 0.0809 | 5–9 | 0.0012 / 0.0016 | 0.42866 / 0.42861 |
| ctx60 | 0.0843 ± 0.0001 | 0.0844 | 0.0824 | 5–9 | 0.0002 / 0.0002 | 0.42727 / 0.42703 |
| ctx70 | 0.1519 ± 0.0005 | 0.1499 | 0.1500 | 5–17 | 0 / 0 | 0.42803 / 0.42760 |
| ctx85 | 0.1689 ± 0.0005 | 0.1683 | 0.1695 | 6–17 | 0 / 0 | 0.42850 / 0.42989 |

D3's Monte-Carlo SDs are confirmed. The SD of a 1,024-draw p_tgt mean is 0.00235 (D3: 0.0023).
The SD of a 1,024-draw context-fraction mean is 0.00046·√10 = 0.0015 (D3: 0.0014). The pinned
anchor p_tgt lies at z = −1.06 from the exact expectation.

**TS detail.** The oracle's mean accepted ℓ is 3.075–3.130 (spec: 3.110). The mean ℓ actually
placed is 2.48–2.60, which confirms 01's remark that overlap rejection and the trim shift the
placed lengths. Production's mean run length equals the oracle's within 0.02 in every row.

**Exact-tier probes** (`tier1b.json`):
- **Each choice carries the stream.** Each of these single-choice perturbations breaks the
  stream: TS ℓ by inverse CDF; audio col-first or flat-25; multiblock float32 u; multiblock
  left-first. `integers(0, 5, size=2)` equals two scalar calls, because PCG64 buffers uint32
  halves.
- **`sample` semantics.** Per-sample kinds: `sample(n)` = `mu_draws(n)`, and 64 calls of 1
  equal 1 call of 64. Multiblock: `sample(n)` is **one batch of n**. At n = 512 it equals one
  oracle batch of 512 (a single crop length, 13), not two batches of 256.
- **Prefix property.** `mu_draws(…, 100)` equals the first 100 rows of `mu_draws(…, 300)`, for
  all kinds.
- **Cross-row equalities** (03 §1b.2). `cifar100ctx85` and all 10 `cifar100pis*` equal
  `cifar100` bit for bit at 1,024 draws, and `sc35b`, `sc35c`, `sc11` and `audiomnist` equal
  `sc35`.
- **`keep_moments` arithmetic.** At n = 1000 and 777 it equals counts/n bitwise, P is exactly
  symmetric, and diag(P) == ρ bitwise.
- **Input validation.** `mu_draws` with n ≤ 0 raises `ValueError`.

## 3. Phase A record (frozen before any production source was read)

`PHASE_A_RECORD.txt`, frozen 2026-11-18T14:32:00+01:00:

> Tier 1: 32/37 rows bit-exact (context, target, keep_moments, context_moments, p_tgt) under
> default_rng(12345), n=1024, with the oracle's first-choice primitives. Mismatch: 5
> tab_subset rows (adult helena jannis higgs aloi) with rng.choice(F,k,replace=False).
> Variant search: rng.permutation(F)[:k] matches all 5 bit for bit; argsort(random) and
> choice(shuffle=False) do not. Perturbation probes (each breaks the stream): TS ell via
> inverse CDF; audio col-before-row; audio flat-25 index; multiblock float32 u; multiblock
> left-before-top. Equivalent: audio rng.integers(0,5,size=2) == two scalar calls. sample():
> per-sample kinds sample(n)==mu_draws(n) and n calls of 1 == 1 call of n; multiblock
> sample(n) == one batch of n (n=3,256,512), not batches of spec.batch. Cross-row: ctx85 +
> 10 pis rows == cifar100 bit for bit; sc35b/sc35c/sc11/audiomnist == sc35. Pinned anchor
> p_tgt prod = oracle = 0.4258880615234375 (spec 0.42589); exact expectation 0.4283734617
> (spec 0.428373). Tier 2: 321 tests, 0 with p < 1e-3; 459 invariant checks, 0 violations.
> min p 0.0062 (starlightcurves pair moments, Bonferroni over 2016).

The ambiguity inventory in §4 was drafted in Phase A
(`phaseA_ambiguities_draft.md`). The "production does" column was filled in Phase B.

## 4. Ambiguities in the spec (19)

Line numbers are those of the working tree at HEAD `aa56b21`. Each entry also quotes the old
text, because 07 was being edited concurrently while this check ran.

**Stream-level** (the distribution is fixed; the exact stream is open):

| # | Where | Spec says | Readings | Production does |
|---|---|---|---|---|
| A1 | 01-model.md:200; 03-data.md:895 | "Uniformly choose exactly round_half_up(0.5·F) feature tokens" | `choice(F, k, replace=False)`, `permutation(F)[:k]`, argsort of uniforms, … All are exactly uniform, and each gives a different stream | `rng.permutation(n_tokens)[: n_masked]` (masks.py:279). **The one Tier 1 mismatch** |
| A2 | 01-model.md:158 | "draws ℓ ~ Geometric(1/4) on {1, 2, …}" | `rng.geometric(0.25)` or an inverse CDF. numpy's own algorithm (inversion for p < 1/3) is internal to numpy | `int(rng.geometric(p))` (masks.py:222) |
| A3 | 01-model.md:167 | "draw the start uniformly on {0, …, S − ℓ}" | `integers(0, S − ℓ + 1)` (≡ `endpoint=True`), `choice`, ⌊u·n⌋ | `int(rng.integers(0, steps − length + 1))` (masks.py:244) |
| A4 | 01-model.md:194–195; 03-data.md:878 | "top-left corners uniform on the 5×5 valid grid" | row then column, or column then row; two `integers(0, 5)` or one `integers(0, 25)`; which grid axis is the row | per block, top then left, `integers(0, 5)` each, block 1 then block 2 (masks.py:258–261) |
| A5 | 07-mu-estimator.md:1302–1303 (D13 rule 1) | "two separate uniforms" | float64 `rng.random()`, or float32 as upstream (07 §6.3: "The u values are float32 draws") | float64 `rng.random()` (masks.py:367–368) |
| A6 | 07-mu-estimator.md:1309–1311 (D13 rule 2) | "Each top-left is uniform on {0, …, 8 − h − 1} × {0, …, 8 − w − 1}" | top before left, or the reverse; the primitive; whether a one-value range (7×7 enc block) consumes generator state | `integers(0, H − h)` then `integers(0, W − w)` (masks.py:380–381, 388–389). In numpy, `integers(0, 1)` consumes nothing (verified), and this matters at every 7×7 block |
| A7 | 07-mu-estimator.md:1320–1321; D3 693–700 | "all randomness comes from the explicit `rng(12345)` stream, with the batch structure of D3" | the order on the single stream is implied, never written: both size uniforms before any position; samples in order; per sample, 4 targets, then context attempts. Upstream uses two generators (step-seeded sizes, global positions), so "upstream semantics" does not settle it | exactly the implied order (masks.py:367–403, 480–486) |
| A8 | 01-model.md:178–179; D3 | "Every draw uses the passed `numpy.random.Generator` sequentially" | the stream is defined by numpy-internal algorithms: PCG64, Lemire bounded integers with uint32 half-buffering, the geometric algorithm, the permutation shuffle, 53-bit doubles. numpy is pinned only through `uv.lock` (2.3.5) in the 01 §6.6 manifest, and the mask spec never says this | relies on all of these |

**Semantic and API:**

| # | Where | Issue | Production does |
|---|---|---|---|
| A9 | 01-model.md:195 | "rejection-sample overlap" could mean redrawing block 2 alone or the whole pair. Redrawing block 2 alone never terminates when block 1's corner lies in {1, 2, 3}² (probability 9/25), so only the pair reading is well defined, and the spec does not say so | redraws the whole pair, giving a union uniform over the 48 unordered pairs (masks.py:257–268). Tier 2 uniform-48 GOF p = 0.46–0.89 |
| A10 | no doc | What `sample(spec, rng, n)` means for multiblock: one batch of n, cropped over n, or batches of `spec.batch`? `batch` = 256 appears in D13's table as "our training batch", but nothing says `sample` ignores it | one collated batch of n (masks.py:453–463). `batch` is used only by `mu_draws`. A short last training batch would get a weaker crop |
| A11 | 01-model.md:155; 07 D5 (`mu_draws` docstring); 07 §7 | The public API (`MaskDraw`, `sample`, `mu_draws`, `keep_moments`, `context_moments`) is specified in no doc. 01:155 calls the loop "exactly as `data/masks.py` implements them", and D5 defers to a docstring, so for these points the code is the authority | as its docstring states (masks.py:18–33) |
| A12 | no doc | Bounded loops and errors: every rejection loop is capped at `_MAX_TRIES` = 10,000 (`RuntimeError`), and h·w ≤ `min_keep` raises `ValueError` where upstream would hang. Stream-neutral on every path that completes | masks.py:214–270, 371–372 |

**Wording and numbers:**

| # | Where | Issue |
|---|---|---|
| A13 | 01-model.md:206–207 | "each a rectangle covering 0.15–0.2 of the grid … 3×3 or 4×3": the realized 9/64 = 0.141 is below 0.15; "4×3" is h×w (rows × columns), which 01 does not state; P(4×3) = 17/33 is not given |
| A14 | 03-data.md:861 | "geometric span lengths, clipped to the sequence". Nothing is ever clipped, because the start is drawn on {0, …, S − ℓ}. 01 Flag 19 and 99 §6.5 line 11 explain this away, but the table still reads as an algorithm |
| A15 | 01-model.md:149–153 | The lead paragraph ("masked count M … mean ≈ 4 … trimming the final span to hit exactly M") is in tokens and contradicts the bullets for C > 1, where the loop counts timesteps. The bullets win, but the paragraph is not marked superseded |
| A16 | 07-mu-estimator.md:1322–1323 | "Matching is distributional, plus the exact size map of §6.3, not stream-identical" reads as if `masks.py`'s own stream were unpinned. It means matching *upstream* |
| A17 | 07-mu-estimator.md:1383 (D13 table) | "tokens after crop, per batch" gives 40-batch observed ranges (5–8, 5–7, 5–16, 6–16), which read as bounds. At 10,240 batches: 5–9 (0.5), 5–9 (0.6), 5–17 (0.7), 6–17 (0.85) |
| A18 | 07-mu-estimator.md:1437 and :3118; docs/paper/drafts/methods.md:251–252 | "t_min ≥ 0.426/0.166 = 2.57": the pinned anchor value 0.42589 is below 0.426 (2.5656), and so is ctx40's 0.425552 (2.5636). The conclusion t_min > 1 stands. The methods TBD says "expected 0.42589 on the pinned stream" alongside "the seven cifar100ctx* rows", but only ctx85 has 0.42589; the other six range 0.425552–0.431992 |
| A19 | 99-redteam-report.md:884; 07 D5 (line 820) | The exact 0.428373 is "enumerated over all 2²⁴ float32 u", but the μ stream draws float64 u. Measured: the float32-grid P(4×3) differs from 17/33 by −1.4e-8, so the 6-d.p. value is unaffected. The spec should still say which measure it means |

## 5. Phase B: classification of every mismatch

| Mismatch | Class | Evidence |
|---|---|---|
| 5 tabular rows: oracle `rng.choice(F, k, replace=False)` ≠ production stream (Tier 1) | **(a) spec ambiguous** (A1) | Spec 01-model.md:200 "Uniformly choose exactly round_half_up(0.5·F) feature tokens" names no primitive. Production masks.py:279 `target[rng.permutation(n_tokens)[: p["n_masked"]]] = True` is exactly uniform: Tier 2 passes with the oracle on `choice` (Adult's 3,432-subset GOF p = 0.85), and the pinned moments pass against the closed form (min Bonferroni p = 0.037, higgs). With `permutation` all 5 rows are bit-exact |
| Tier 2 | — | no mismatch |

**(b) defects: none.** Every behaviour the spec states unambiguously is implemented as stated:
- TS: conditioning, not clipping (masks.py:217–225); ℓ and start redrawn together
  (masks.py:245–246); the first M_t − count steps kept after the overlap test on the full span
  (masks.py:247–248); token index S·c + t (masks.py:250).
- Audio: pair rejection (masks.py:257–268).
- Multiblock:
  - u_pred before u_enc, with the enc aspect fixed at (1, 1) (masks.py:367–370);
  - `round` half-to-even, and both guards (masks.py:322–327);
  - exclusive bounds (masks.py:338–339, 380–381);
  - acceptance at > `min_keep` (masks.py:394);
  - relaxation after every 20 rejections, dropping the last-sampled target first
    (masks.py:392–399);
  - crop to the lowest raster indices (masks.py:343–350, 482);
  - μ mode as sample 0 of each of 1,024 sequential batches of 256 (masks.py:480–486).
- `keep_moments`: int64 counts / n (masks.py:504–505).
- Every count in `MASK_SPECS` equals 03 §1b.4, and the oracle's independently built table
  matches all 37 rows field for field.

**(c) my bugs: one, in the test harness, not the oracle.** At N = 16, `tier1_exact.py`
compared 64 single-draw rows against 16 rows, and reported "n calls of 1 ≠ 1 call of n" for
every per-sample row. I fixed it (min(64, N)) before the N = 1,024 run and before the Phase A
record. At N = 1,024 the property holds for all 20 per-sample rows.

**Code observations that are not mismatches** (no action needed on a frozen file):
- The comment at masks.py:234–235 cites (S − M_t + 1)/S ≥ 16/31 as the pool minimum. The
  actual minimum is starlightcurves at 33/64 = 0.5156. The stated bound of > 0.14 still holds
  (0.2778 · 0.5156 = 0.143).
- The docstring's "exactly 0.42837" (masks.py:119) is 5 d.p. The spec gives 0.428373.

## 6. Where the exact stream is *not* reproducible from the spec

The distribution can be re-implemented from the spec alone. This oracle shows it: all 321
distributional tests pass, including the tabular rows on a different primitive. The exact
stream, and hence the pinned values (1,024-draw ρ and P, `mask_moments_sha256`, pinned p_tgt
such as 0.42589), can be reproduced only by matching these choices, which the docs do not
state:

| # | Kind | Unstated choice that fixes the stream | masks.py |
|---|---|---|---|
| R1 | tab_subset | the first k entries of `rng.permutation(F)`. `choice` gives the same distribution on a different stream | :279 |
| R2 | ts_span | ℓ via `rng.geometric(0.25)`, redrawn while > 8, using numpy's geometric algorithm | :222 |
| R3 | ts_span | start via `rng.integers(0, S − ℓ + 1)`, drawn after ℓ | :244 |
| R4 | spec_block | block 1 (top, left), then block 2 (top, left), each `integers(0, 5)`; redraw the pair on overlap | :258–268 |
| R5 | multiblock | u_pred and u_enc as float64 `rng.random()`. "Match upstream" suggests float32 | :367–368 |
| R6 | multiblock | top then left, `integers(0, 8 − h)` and `integers(0, 8 − w)`; a one-value range consumes no state; targets drawn once each (no accept loop) | :380–381, 388–389 |
| R7 | multiblock | the single-stream interleaving per batch: u_pred, u_enc, then samples 0…B−1, each with 4 targets, then context attempts until accepted | :367–403, 480–486 |
| R8 | all | numpy 2.3.5 `Generator(PCG64)` internals: Lemire bounded integers with uint32 half-buffering, geometric inversion, the Fisher–Yates permutation, 53-bit `random()`. A non-numpy re-implementation would have to emulate all of them | — |
| R9 | multiblock, training only | `sample(n)` is one batch of n with one crop. This does not touch μ | :453–463 |

The paper's claim should therefore read: the mask distribution is re-implementable from the
spec, and the exact μ inputs are reproducible by re-running the hashed module under the
`uv.lock` numpy. 01 §6.6's hostile re-run is a re-*run*, so it is unaffected.

## 7. Spec wording fixes (file:line → new text)

Old text is quoted so that each fix can be located after line drift.

1. **01-model.md:200** ("Uniformly choose exactly round_half_up(0.5·F) feature tokens (T-JEPA semantics, 2410.05016):") →
   "Uniformly choose exactly k = round_half_up(0.5·F) feature tokens (T-JEPA semantics, 2410.05016): the target is the first k entries of `rng.permutation(F)`, one call per sample (`rng.choice(F, k, replace=False)` has the same distribution but a different stream):"
2. **01-model.md:158–159** ("The sampler draws ℓ ~ Geometric(1/4) on {1, 2, …} and redraws while ℓ > 8.") →
   "The sampler draws ℓ = `int(rng.geometric(0.25))` (numpy's Geometric on {1, 2, …}) and redraws while ℓ > 8."
3. **01-model.md:167** ("2. draw the start uniformly on {0, …, S − ℓ};") →
   "2. draw the start as `int(rng.integers(0, S − ℓ + 1))`, i.e. uniformly on {0, …, S − ℓ};"
4. **01-model.md:178–179** ("Every draw uses the passed `numpy.random.Generator` sequentially, so one call for n draws equals n calls for one draw (07 D3).") →
   "Every draw uses the passed `numpy.random.Generator` sequentially, in the order written here (per attempt: ℓ, then start), so one call for n draws equals n calls for one draw (07 D3). The exact stream is that of these numpy calls under the `uv.lock` numpy (2.3.5, PCG64). A re-implementation outside numpy reproduces the distribution, not the stream."
5. **01-model.md:155** ("*The span-length distribution and the loop, exactly as `data/masks.py` implements them") →
   "*The span-length distribution and the loop, as pinned here; `data/masks.py` implements exactly this"
6. **01-model.md:194–195** ("On the 8×8 token grid, draw two non-overlapping 4×4 blocks (top-left corners uniform on the 5×5 valid grid; rejection-sample overlap).") →
   "On the 8×8 token grid (raster index 8·r + c), draw two non-overlapping 4×4 blocks: block 1's top = `rng.integers(0, 5)`, then its left = `rng.integers(0, 5)`, then block 2's top and left the same way. If the blocks share a token, redraw the **whole pair**. Redrawing block 2 alone never ends when block 1's corner lies in {1, 2, 3}². The union is uniform over the 48 non-overlapping unordered pairs."
7. **01-model.md:206–207** ("4 target blocks, each a rectangle covering 0.15–0.2 of the grid. Upstream's integer sizing makes them 3×3 or 4×3, i.e. 9 or 12 tokens on 64.") →
   "4 target blocks at nominal scale 0.15–0.2. Upstream's integer sizing makes them h×w = 3×3 or 4×3 (rows × columns), i.e. 9 or 12 tokens on 64 (0.141 or 0.1875 of the grid), with P(4×3) = 17/33."
8. **01-model.md:149–153** (the lead paragraph) → prefix it with "*Summary; the bullets below are binding, and for C > 1 the loop counts timesteps (M_t), not tokens (M = C·M_t).*"
9. **03-data.md:861** ("geometric span lengths, clipped to the sequence;") →
   "span lengths ℓ ~ Geometric(1/4) conditioned on ℓ ≤ 8; each span lies wholly inside the sequence because its start is drawn on {0, …, S − ℓ}, so nothing is clipped;"
10. **03-data.md:878** ("(top-left corners uniform on the 5×5 valid grid, rejection-sampled for overlap)") →
    "(top-left corners uniform on the 5×5 valid grid, drawn top then left, block 1 then block 2; an overlapping pair is redrawn whole)"
11. **03-data.md:895** ("exactly round_half_up(0.5·F) of the F feature tokens") →
    "exactly k = round_half_up(0.5·F) of the F feature tokens, the first k entries of `rng.permutation(F)`"
12. **07-mu-estimator.md:1302–1303** (D13 rule 1, "Draw u_pred first and u_enc second.") →
    "Draw u_pred = `rng.random()` first and u_enc = `rng.random()` second, both float64. Upstream's are float32, which moves P(4×3) by 1.4e-8, an immaterial difference."
13. **07-mu-estimator.md:1309–1311** (D13 rule 2, "Positions, per sample. … so the upper bound is exclusive.") →
    "**Positions, per sample, samples in order 0 … B − 1.** Draw the 4 target blocks first, then the context block. Each top-left is top = `rng.integers(0, 8 − h)`, then left = `rng.integers(0, 8 − w)`: uniform on {0, …, 8 − h − 1} × {0, …, 8 − w − 1}, so the upper bound is exclusive. A one-value range (a 7×7 block) returns 0 without consuming the generator. Each target is accepted on its first draw (h·w > `min_keep` is required, and checked)."
14. **07-mu-estimator.md:1320–1323** ("In μ mode all randomness comes from … not stream-identical.") →
    "In μ mode all randomness comes from the explicit `rng(12345)` stream. Per batch it is consumed in this order: u_pred, u_enc, then for each sample its 4 target corners and its context attempts; batches follow one another (D3). In training it comes from the run RNG, and `sample(spec, rng, n)` is one collated batch of n (one size draw, one crop over n). Matching *upstream* is distributional, plus the exact size map of §6.3. Our own stream is pinned by this call order and the `uv.lock` numpy."
15. **07-mu-estimator.md:1383** (header cell "tokens after crop, per batch") →
    "tokens after crop, per batch (range over the oracle's 40 batches; over 10,240 batches: 5–9 at 0.5 and 0.6, 5–17 at 0.7, 6–17 at 0.85)"
16. **07-mu-estimator.md:1437** ("draws, so t_min ≥ 0.426/0.166 = 2.57 > 1 in every draw.") →
    "draws, so t_min ≥ 0.4255/0.166 = 2.56 > 1 in every draw (the lowest pinned-stream p_tgt over the anchor and the seven mask settings is 0.425552, at 0.4)."
    Make the same change at **07-mu-estimator.md:3118** ("t_min ≥ 0.426/0.166 = 2.57 > 1 (D13 item 4);").
17. **07-mu-estimator.md §7 table, after line 2062** (new row) →
    "| `masks.py` API: `MASK_SPECS` (37 rows); `sample(spec, rng, n) -> MaskDraw(context, target)`, (n, T) bool, where multiblock is one collated batch of n; `mu_draws(spec, rng, n_draws)`, which is `sample` for the per-sample kinds and, for multiblock, sample 0 of each of n_draws sequential batches of `batch` = 256; `keep_moments(context) -> (ρ, P)` = int64 counts / n; `context_moments = keep_moments(mu_draws(...).context)`. Every rejection loop is capped at 10,000 tries (`RuntimeError`), which is stream-neutral | 01 §3.2, D3, D13 |"
18. **99-redteam-report.md:884** ("this was enumerated over all 2²⁴ float32 u.") →
    "this was enumerated over all 2²⁴ float32 u. Under the float64 u that `masks.py` draws, P(4×3) = 17/33 to within 1e-16, and the float32 value differs by 1.4e-8, so 0.428373 holds for both."
19. **docs/paper/drafts/methods.md:251–252** (untracked draft; "expected 0.42589 on the pinned stream]") →
    "expected 0.42589 for cifar100 on the pinned stream (also ctx85 and the pis rows); the other six ctx rows have their own pinned values, 0.4256–0.4320]"
