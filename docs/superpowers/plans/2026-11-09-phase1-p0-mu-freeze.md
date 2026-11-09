# Phase 1 — CPU Slice to the Gate-1 μ-Freeze: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build every CPU-side component P0 needs: env, data, tokenizers, masks, μ pipeline, H5 controls, recipes. Run μ on the full candidate pool. Freeze the pre-registration (`prereg-v1`), timestamped by a private GitHub push. Total GPU-hours: 0.

**Architecture:** One package `src/jepa_mu/`. The gate-1-frozen set is `jepa_mu/mu/**`, `jepa_mu/data/tokenizers.py`, `jepa_mu/data/masks.py`, `configs/mu/**` and `configs/backbones/**`. It is numpy/scipy only, float64, single-threaded and explicitly seeded. Data loaders write hashed, deterministic `data/processed/` arrays, which the μ pipeline reads from the **train split only**. The torch model definitions exist only to produce the gate-1 parameter report and to check that μ's predictor-init draws match the real modules. The GPU training stack is Phase 2.

**Tech stack:** Python 3.12 (uv venv), torch 2.15.0+cu132 (already benchmarked, never upgraded), numpy, scipy, pandas, scikit-learn, aeon, pyyaml, threadpoolctl, pytest, ruff. torchaudio and torchvision only if Task 1 proves them compatible.

**Spec:** `docs/architecture/01-model.md` §2–§3, §4, §6, §8 · `03-data.md` (all) · `04-evaluation.md` §5–§7 (frozen definitions) · `05-experiments.md` §4 (freeze mechanics) and §5 P0 · `06-engineering.md` §1–§3, §6.1, §7.1. Binding above them: `research/constraints.md`, `research/question/{decision-memo,research-question,experiment-design}.md`.

---

## Context

The research phase and the documentation pass are done. No code exists yet: no `pyproject.toml`, no `src/`. The roadmap's next stage is implementation. You chose to make Phase 1 the CPU slice that ends in the gate-1 freeze. The study's core claim is that μ's predictions were filed before any GPU run, so this phase ends by committing and tagging those predictions. It is also scoop insurance in a field moving at about 10 papers a week.

While planning I checked the specs against the outside world. Three findings change the work, so tasks 1–3 deal with them before any frozen code is written:

1. **The upstream μ code doesn't match our spec.** Upstream is `jose-melo/drive-vs-decay`, single commit `3176215b2d16`. It has two different estimators:
   - The image one, `image/src/mu_utils.py::compute_mu_at_init`, is licensed CC BY-NC 4.0. It uses a closed form that depends only on a scalar masking ratio. It works on *embedded* tokens pooled over positions, and it sorts the γ and σ lists independently before dividing.
   - The tabular one, `tabular/src/collapse_metrics.py`, is MIT. It is a training-time worst-case-μ monitor.

   The paper (arXiv:2610.02344 §3, Eqs. 4–10) defines μ_kℓ = (c_k/a_k)·(q_ℓ/p_ℓ) under i.i.d. per-feature Bernoulli masks. Our spec instead assumes raw tokens, 1,024 Monte-Carlo draws of *structured* masks, a 64-draw init ensemble, and numpy-only code. Reconciling them needs real decisions (Task 2). Two more facts from the paper:
   - The EMA rate does **not** enter μ (§3.2): 02 §1.4 is wrong to call it a μ input.
   - The paper's own image experiments measure μ "after predictor equilibration, not at initialisation" (§6.2). That is a scope risk for the "before any training" headline, and it will show up at the G2 smoke test.

   Upstream's EMA (0.996→1.0) matches our pin, which closes red-team open item #1.
2. **torchaudio stops at 2.11.1. Nothing ships for torch 2.15.** torchvision 0.29.2 declares `torch>=2.14`. The audio pipeline is specced on torchaudio, so it needs a tested fallback (Task 1).
3. **Spec gaps that must be closed before freezing:**
   - Tokenizer rules for the pre-listed alternate datasets. 05 §4.2 requires predictions for every alternate, but only the 8 primaries have tokenizers.
   - The tabular alternate list.
   - The SC "12-class view".
   - The rule that picks the `-mulo/-muhi` smoke-test configs, which calibrate H2's θ\*.
   - The tabular one-hot width rule.
   - The numpy builds use OpenBLAS, so the spec's `OMP/MKL_NUM_THREADS` alone don't pin threads.

**Your decisions (2026-11-09):** Phase 1 = CPU slice ending in the freeze. Timestamp = push the `prereg-v1` tag to a **private** GitHub repo (gh is already logged in; no new credentials).

## Global Constraints

- **No GPU runs in Phase 1.** Gate 1 must come before the first GPU run (research-question §1). Tests run on CPU; `torch.cuda.is_available()` may be queried but nothing executes on CUDA.
- torch stays exactly `2.15.0+cu132`. "Never upgraded during the study window" (06 §1.2). If resolution would move torch, stop and report.
- Python `==3.12.*`; only `uv`; `uv sync --frozen` is the only sanctioned way to build the env. Never the system Python.
- No paid or metered APIs, no new credentials, no cloud. Keyless HTTPS only (arXiv, OpenML, timeseriesclassification.com, GitHub via the existing `gh` login).
- μ core: "No GPU, float64 throughout. `torch` is not imported by the μ core; numpy/scipy only" (01 §6.6). Single-threaded, explicit `numpy.random.Generator(PCG64)` only, with subsample `rng(0)`, masks `rng(12345)`, init ensemble `rng(0)`. "**1,024 mask draws**", "ensemble of **64 init draws**", N = "min(train_n, 20,000)". `scipy.linalg.eigh` on `(A + A.T)/2`. Canonical JSON with sorted keys and `%.12g`.
- μ and H5 controls read the **train split only**. Nothing reads test (03 §0).
- Datasets ≤ 30 GB; everything ≤ 60 GB (constraints.md). Expected about 9–12 GB.
- Any change to a `docs/` spec goes into the body text with a `## Flags for red-team` entry, plus an adjudication line in a new `99-redteam-report.md` §6 "Phase-1 implementation findings". The binding hierarchy (00-PROJECT §6) is never overridden silently.
- Citations: any arXiv ID used must already appear in `research/` or be freshly verified via the Atom API.
- Docs are markdown + mermaid, written to teach: explain the *why*.
- Commits use your git identity only, with no Claude trailers (the `no-claude-commits.sh` hook enforces this). Approving this plan authorizes its commit steps and the single private-repo push in Task 15.
- Compute claim: Phase 1 = **0 GPU-h**, so the 177 h plan / 240 h cap / 300 h budget is untouched. CPU: under 1 h for the μ run, about 1 h for downloads and preprocessing.

## Review Focus

1. **BLAS threads:** numpy here is built on `scipy-openblas`, which ignores `MKL_NUM_THREADS`. Expected: μ outputs are bitwise identical run-to-run even when the caller sets no env vars. Test: Task 13 `test_threads_pinned`, `test_determinism_two_subprocesses`.
2. **Off-by-one counts:** sklearn `train_test_split(test_size=0.1)` uses `ceil`, and Python `round` is banker's rounding. Expected: the pinned counts FordA 3,241/360, ElecDev 8,033/893, PenDigits 6,745/749, Adult 35,167/3,907/9,768; masked counts FordA 16, Helena 14. Test: Task 5 `test_*_exact_count`, Task 6 `test_split_counts_round_half_up`.
3. **Degenerate modes:** B1's predictor has rank 96 < 192, and zero-variance coordinates come from never-seen one-hot slots and constant features. These give σ = 0, which upstream turns into μ = inf. Expected: such modes are excluded and reported, never counted as unstable. Test: Task 11 `test_rank_deficient_excluded`, `test_zero_variance_coordinate_excluded`.
4. **OpenML returns Adult's "?" as NaN.** Spec 03 §3.3 makes "?" its own category. Expected: a NaN in a categorical column becomes its own level and is never imputed. Test: Task 9 `test_categorical_nan_is_own_level`.
5. **Label-order drift:** aeon returns string labels ("1","10","2"). Expected: the label → index map is numeric-sorted when every label parses as a number, otherwise lexicographic, and recorded in the manifest. Test: Task 7 `test_label_map_numeric_sort`.

---

## File map

```
pyproject.toml  .python-version  uv.lock  Makefile  env/freeze-2026-11-09.txt
configs/backbones/{b1,b2,b3}.yaml        # FROZEN recipe (trunk, predictor, init, EMA)
configs/mu/pipeline.yaml                 # FROZEN seeds, draw counts, caps, candidate pool
src/jepa_mu/
  utils/hashing.py
  data/{registry,splits,ucr,uea,speech,audiomnist,spectro,tabular,cifar}.py
  data/tokenizers.py  data/masks.py      # FROZEN
  models/{recipes,encoders,predictors,param_report}.py
  mu/{spectrum,predictor_side,aggregate,controls,predict,verify}.py   # FROZEN dir
tools/upstream_oracle.py
tests/{data,models,mu}/…  tests/fixtures/…  tests/golden/…  tests/test_prereg.py
docs/architecture/07-mu-estimator.md     # new spec (Task 2)
prereg/{preregistration.md,MANIFEST-v1.sha256,predictions-v1.csv,recipes-v1.csv,mu-v1/}
results/gate-ledger.md   data/manifests/*.json (committed)   third_party/ (gitignored)
```

Recipe values sit in `configs/backbones/*.yaml` because they serve two consumers: μ, which is frozen, and the torch models, which are not. Tokenizer and mask specs live as code tables (`TOKENIZER_SPECS`, `MASK_SPECS`) inside the frozen modules, so Phase 2's config files never need to carry gate-1 values.

**Order:** 0 → 1 → {2, 3, 6 in parallel} → **user checkpoint** → {4, 5, 7, 8, 9, 10} → 11 → 12 → 13 → 14 → 15.

---

### Task 0: Branch and plan copy

- [ ] Run `git switch -c phase1-p0` from `main`.
- [ ] Copy this plan to `docs/superpowers/plans/2026-11-09-phase1-p0-mu-freeze.md`; commit `docs: phase-1 implementation plan`.

### Task 1: Pin the benchmarked environment; verify audio/vision deps

**Files:** Create `env/freeze-2026-11-09.txt`, `pyproject.toml`, `.python-version`, `uv.lock`, `Makefile`, `src/jepa_mu/__init__.py`, `tests/test_env.py`. Modify `.gitignore` (add `third_party/`, `.pytest_cache/`, `.ruff_cache/`), `docs/architecture/06-engineering.md` §1.1–1.2 (+ flag).

**Interfaces — Produces:** importable package `jepa_mu`; `make check` (= `uv run ruff check . && uv run ruff format --check . && uv run pytest -q`); the decision record `AUDIO_BACKEND ∈ {"torchaudio","stdlib"}` and `VISION_BACKEND ∈ {"torchvision","stdlib"}`, written into 06 §1.2. Tasks 8 and 9 use them.

- [ ] **Step 1:** Snapshot with `uv pip freeze --python .venv/bin/python > env/freeze-2026-11-09.txt`. The venv has no pip, so this replaces 06 §1.1's `python -m pip freeze`.
- [ ] **Step 2:** Dependency check (load the `dependency-evaluation` skill). In a throwaway venv under the scratchpad, never `.venv`, install `torch==2.15.0` from `https://download.pytorch.org/whl/cu132` with `torchaudio==2.11.1` and torchvision (try `0.29.2`, then `0.29.1+cu132`). Pass criteria:
  - `torch.__version__ == "2.15.0+cu132"` still holds.
  - `torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_fft=1024, win_length=1024, hop_length=512, n_mels=32, f_min=0, f_max=8000, power=2.0)(torch.zeros(16000)).shape == (32, 32)`.
  - `torchaudio.transforms.Resample(48000, 16000)` runs.
  - `hasattr(torchaudio.datasets, "SPEECHCOMMANDS")` is true.
  - `torchvision.datasets.CIFAR100` is importable.
- [ ] **Step 3: Apply the pre-decided rule.** A library that passes is pinned and the spec's loader is used. A library that fails gets the `stdlib` backend:
  - SC: `urllib` + `tarfile` + `scipy.io.wavfile`.
  - Log-mel: `torch.stft` (Hann, center=True, reflect pad) + an HTK mel filterbank with `norm=None` (torchaudio semantics), implemented in `data/spectro.py` (Task 8).
  - Resample: `scipy.signal.resample_poly(x, 1, 3)`.
  - CIFAR: `urllib` + `tarfile` + `pickle` (official source; sha256 recorded on first download).

  Record the outcome and the flag in 06 §1.2, 03 §2.2/§2.4, and 03 §3.2.
- [ ] **Step 4:** Write `pyproject.toml`:
  - Project `jepa-mu`, `requires-python = "==3.12.*"`, src layout. Torch comes from the cu132 index declared `explicit = true` in `[tool.uv.sources]`.
  - Exact `==` pins: `torch==2.15.0`, `numpy==2.5.4`, plus scipy, pandas, scikit-learn, aeon, pyyaml, threadpoolctl and the Step 3 libraries at today's resolved versions.
  - `[dependency-groups] dev = [pytest, ruff]`.
  - `[tool.pytest.ini_options]`: register the marker `network` and set `addopts = "-m 'not network'"`, so `make check` never touches the internet.
  - If aeon forces numpy off 2.5.4, accept it (we are pre-freeze) and record it. If anything moves torch, stop.
- [ ] **Step 5:** Write `tests/test_env.py` with `test_torch_is_benchmarked_build` (`torch.__version__ == "2.15.0+cu132"`, `torch.version.cuda == "13.2"`) and `test_package_imports`. Run `uv lock && uv sync --frozen && make check`. Expected: PASS.
- [ ] **Step 6:** Commit `env: pin benchmarked venv (pyproject + uv.lock), package skeleton`.

### Task 2: μ-estimator spec — reconcile paper ⇄ upstream ⇄ our pins (design task)

**Files:** Create `docs/architecture/07-mu-estimator.md`, `tools/upstream_oracle.py`, `tests/golden/upstream_oracle.json`. Modify `01-model.md` §3.2 (anchor mask source), §6.2–§6.4 (point to 07, flags), `02-training.md` §1.4 (EMA is a frozen recipe pin, **not** a μ input), `99-redteam-report.md` (new §6; close unresolved #1).

**Interfaces — Produces:** the binding definitions Tasks 5, 10, 11 and 13 implement. These are the meaning of `DataSide.c`, `PredSide.t`, the exclusion tolerance, the ablation formulas, the predictor init distribution, and the smoke-pair rule.

- [ ] **Step 1:** Fetch upstream at `3176215b2d16` with `gh api repos/jose-melo/drive-vs-decay/tarball/3176215b2d16` and extract it into a new empty `third_party/drive-vs-decay/` (gitignored). Read these in full before executing anything from them: `image/src/mu_utils.py`, `image/src/masks/multiblock.py`, `image/src/models/vision_transformer.py` (predictor init), `image/configs/cifar100_vits4_ep100.yaml`, `tabular/src/collapse_metrics.py`.
- [ ] **Step 2:** Read the paper verbatim (arXiv HTML 2610.02344): §3.1–§3.3 (Eqs. 1–8), Eq. 10, §6.2, App. A.4 (Eqs. 30–31), App. C.9, App. K. Quote the equations you use into 07 §1.
- [ ] **Step 3:** Write 07. Each decision gets: the rule, why, the equation or upstream line it mirrors, and any deviation flagged. Recommended defaults; the executor confirms each against the paper text:
  - **D1 — Mode form.** Per-mode μ_kℓ = r_k·t_ℓ (Eq. 7). H3's factorization test and the C4/C5 ablations need log μ to be additive. Upstream's independent sorting of the γ and σ lists becomes a pre-listed secondary only if Eq. 31 (the form validated against rank in Table 2) uses it.
  - **D2 — Data space.** Flattened valid raw tokens x ∈ ℝᴺ, with N = Σ token widths (max 3,072 for CIFAR). Uncentred Σ = XᵀX/n (the paper uses E[xxᵀ]). Upstream's choice of embedded tokens is recorded as a deviation; raw tokens keep the data side family-independent (01 §1).
  - **D3 — Structured masks.** Σ₁₁ = Σ ⊙ E[m₁m₁ᵀ] and Σ_X1 = Σ·diag(E[m₁]). Here m₁ is the context-keep indicator expanded over token widths, and the moments come from 1,024 `masks.py` draws using `rng(12345)`. Under Bernoulli(p) this reduces exactly to Eq. 10.
  - **D4 — Data factor.** a_k = eigenvalues of Σ₁₁ (descending), v_k its eigenvectors, c_k = v_kᵀΣ_X1v_k (exact under Assumption 3.2), unless Eq. 31 dictates singular values. Also report the decoupling residual ‖VᵀΣ_X1V − diag‖_F / ‖VᵀΣ_X1V‖_F per cell (report-only).
  - **D5 — Predictor factor.** W_p = W_out·W_in (upstream `predictor_proj @ predictor_embed`); s_ℓ = singular values; q_ℓ = p_tgt·s_ℓ (upstream `eig_WpT_M2`); t_ℓ = p_tgt/s_ℓ. p_tgt is the expected target fraction (0.5 for TS/audio/tab; for the anchor, take it from the upstream config's convention).
  - **D6 — Predictor init.** The distribution `models/predictors.py` will use, read from upstream `vision_transformer.py` (I-JEPA convention, expected trunc-normal std 0.02, zero bias). Pin it **before any real-data μ**.
  - **D7 — Exclusion.** Exclude modes with s_ℓ ≤ 1e-12·s_max or a_k ≤ 1e-12·a_max. Report `n_excluded`; never count them unstable.
  - **D8 — Ensemble.** 64 draws from `rng(0)`; primary statistic = mean of the per-draw counts; also report SD, min and max.
  - **D9 — At init vs after equilibration.** Primary = at init, as the binding question says. The paper's §6.2 equilibrated image μ is **not** pre-registered, because it would need training. Record it as an explicit scope risk for the G2 smoke test and the paper's limitations.
  - **D10 — Side ablations.** C4 data-only = #{k : r_k·t̄ > 1} and C5 predictor-only = #{ℓ : r̄·t_ℓ > 1}. t̄ and r̄ are grid-wide geometric means over all cells, modes and draws.
  - **D11 — H3b predictor-side scalar.** Per backbone: the geometric mean of t_ℓ over non-excluded modes and draws.
  - **D12 — EMA.** Not a μ input (§3.2, Mechanism 3). It stays a frozen recipe pin; upstream `ema: [0.996, 1.0]` matches.
  - **D13 — Anchor mask and smoke pair.** The anchor mask uses upstream DvD `multiblock.py` with the `cifar100_vits4` constants: enc scale (0.85, 1.0), pred scale (0.15, 0.2), aspect (0.75, 1.5), 4 pred masks, `min_keep` 4, no overlap. This replaces 01's "EB-JEPA constants", because DvD's own config is the theory's home turf. The smoke-pair rule fills a gap in 02/05:
    - Pre-list a grid of mask-ratio settings for CIFAR B1.
    - `-mulo` = the setting with predicted collapse (|U| = 0) closest to the boundary; `-muhi` = the setting with |U| > 0 closest to the boundary.
    - All grid settings get μ filed at P0.
    - θ\*'s calibration rule is stated against these.
  - **D14 — Licensing.** No upstream code is committed. The numpy implementation is written from the paper's equations. Upstream runs only as a test oracle, from `third_party/` at the pinned commit. Provenance headers cite file, function and commit. This supersedes 01 §6.3's "copied into `src/`" (flag): `image/` is CC BY-NC 4.0, a torch→numpy port can't be diffed mechanically, and an oracle test is a stronger fidelity check.
  - **D15 — Output provenance.** Each cell's JSON stores r_k and the per-draw t_ℓ, from which μ = r ⊗ t can be recomputed exactly. This replaces 01 §6.4's "full sorted list of μᵢ", which would be up to 786k values × 64 draws per cell (flag).
- [ ] **Step 4:** Write `tools/upstream_oracle.py`, run with `uv run python -I tools/upstream_oracle.py --upstream third_party/drive-vs-decay --out tests/golden/upstream_oracle.json`. It runs upstream `compute_mu_at_init`'s math on a fixed synthetic fixture with stub modules (identity patch embedding, seeded W_embed/W_proj), and records `eig_Sigma_11`, `eig_Sigma_X1`, `eig_WpTWp`, `mu_values`, `n_learning`. It also records distributional statistics for 10k upstream `MaskCollator` draws: mean target coverage, block sizes and aspect ratios. Upstream masks use the torch RNG, so later comparisons are distributional, not exact.
- [ ] **Step 5: Data-free sanity check (07 appendix).** No real dataset is loaded. Compute the t_ℓ spectra for b1/b2/b3 from 64 D6 draws. Show that on synthetic power-law spectra (λᵢ = i^-α, α ∈ {0.5, 1, 2}, N ∈ {16, 496, 3072}) the unstable count is neither 0 nor saturated. **If it is degenerate for every plausible spectrum, stop and report to the user.** That is the pipeline-trigger risk, detected before any data is touched.
- [ ] **Step 6:** Red-team: dispatch a fresh reviewer subagent with 07, the paper and the upstream files. Brief: "list every place 07 deviates from the paper or upstream without a flag, and every decision a fresh implementer would still have to guess." Fix the findings.
- [ ] **Step 7:** Commit `docs: mu estimator spec (07) reconciling paper, upstream, and pins`.

### Task 3: Candidate-pool spec — pin every alternate before freezing

**Files:** Modify `03-data.md` (new §1b "Candidate pool" table — the authoritative list `predict.py` iterates over — plus §2/§3/§4 rows), `01-model.md` §2.2 (tokenizer rows, tabular width rule), `05-experiments.md` §4.2 item 3 (point to §1b).

**Interfaces — Produces:** for every pool slug: role (`primary|alternate|anchor|smoke`), domain, source and version, published counts, tokenizer params, mask spec, split rule. Tasks 4–9 and 13 consume this table.

- [ ] **Step 1: TS alternates.** StarLightCurves, Wafer, TwoPatterns, Crop, MelbournePedestrian, SpokenArabicDigits. Pin the published counts from the archive metadata. Patch rule, written before any data is inspected: p = the largest of {16, 8, 4, 2, 1} with ⌊L/p⌋ ≥ min(12, L), trailing remainder dropped. This reproduces all three primaries (FordA 16→31, ElecDev 8→12, PenDigits 1→8 per channel). Pin one rule for each irregularity, applied blind to μ:
  - Missing values (MelbournePedestrian): per-series linear interpolation, edges filled with the nearest value.
  - Variable length and 13 channels (SpokenArabicDigits): right-crop/zero-pad to a fixed length from a stated rule; per-channel patches; time-aligned masks as for PenDigits.
- [ ] **Step 2: Tabular alternates.** Fetch the T-JEPA (arXiv:2410.05016) benchmark table and keep the classification sets other than Adult/Helena/Jannis that have test n ≥ 1000. Verify each OpenML id keyless via `https://www.openml.org/api/v1/json/data/<id>` (upstream README gives ALOI = 1592). Pin the one-hot width rule: width = min(n_levels_train, 15) + 1. The 15 most frequent train levels keep their own slots, ties are broken by code, and the last slot is the pool for rare and unseen levels.
- [ ] **Step 3: Audio alternates.** Define the "SC-v2 12-class view". Recommended: the 10 core keywords + `unknown` (the other 25 words), with no synthetic `_silence_` clips, so 11 classes. Flag the name mismatch.
- [ ] **Step 4: Smoke-pair grid.** List the CIFAR B1 mask-ratio settings from Task 2 D13 as pool rows with role `smoke`.
- [ ] **Step 5:** Commit `docs: pin full candidate pool (alternates, tokenizer rules, smoke grid)`.
- [ ] **Step 6 — USER CHECKPOINT (blocks Tasks 4–5 and 7–15; Task 6 may continue).** Walk the user through 07's D1, D3, D9 and D13 and the §1b table in plain language. D9 matters most: the paper itself measured image μ after predictor equilibration. Proceed only on their sign-off. Record it in `results/gate-ledger.md` as a pre-freeze entry.

### Task 4: Tokenizers [FROZEN]

**Files:** Create `src/jepa_mu/data/tokenizers.py`, `tests/data/test_tokenizers.py`.

**Interfaces — Produces:**
```python
@dataclass(frozen=True)
class TokenizerSpec:
    name: str; kind: Literal["ts","spec","tab","img"]; n_tokens: int
    width: tuple[int, ...]            # raw dims per token
    params: tuple[tuple[str, Any], ...]
@dataclass(frozen=True)
class Tokens:
    values: np.ndarray                # (n, T, D_max), input dtype; zero beyond width
    width: np.ndarray                 # (T,) int64
TOKENIZER_SPECS: dict[str, TokenizerSpec]                 # every non-tabular §1b slug
def spec_for(slug: str, manifest: dict) -> TokenizerSpec  # tabular: level maps from manifest
def tokenize(spec: TokenizerSpec, x) -> Tokens            # tab: x = (num (n,Fn) float, cat (n,Fc) int64)
def flatten(tokens: Tokens) -> np.ndarray                 # (n, N), valid coords, token-major
def coord_token_index(spec: TokenizerSpec) -> np.ndarray  # (N,) token id per flat coord
def detokenize(spec: TokenizerSpec, tokens: Tokens) -> np.ndarray   # non-tab inverse on covered span
```
Pure functions, with no RNG and no learned parameters (01 §2.3). Layout pins:
- spec token = 8·i_mel + j_frame, patch flattened row-major (mel, frame);
- img token = 8·i + j, patch flattened (row, col, channel) → 48;
- PenDigits token = 8·c + t.

- [ ] **Step 1:** Write the failing tests:
  - `test_token_geometry[slug]`: forda (31, 16), elecdev (12, 8), pendigits (16, 1), audiomnist and sc35 (64, 16), cifar100 (64, 48), and every alternate row from §1b.
  - `test_forda_drops_trailing_4`: `tokens.values[0, t] == x[0, 0, 16t:16t+16]`.
  - `test_pendigits_token_order`, `test_spec_patch_layout`, `test_img_patch_layout`.
  - `test_tab_onehot_cap`: 20 levels → width 16, unseen → slot 15; 3 levels → width 4.
  - `test_roundtrip_coverage` (detokenize ∘ tokenize = id on the covered span).
  - `test_flatten_matches_coord_index`.
  - `test_tokenize_pure` (two calls produce identical bytes).
- [ ] **Step 2:** Run `uv run pytest tests/data/test_tokenizers.py -v`. Expected: FAIL (module missing).
- [ ] **Step 3:** Implement to 01 §2.2 and 03 §3 plus §1b.
- [ ] **Step 4:** Run the same command. Expected: PASS. Then `make check`.
- [ ] **Step 5:** Commit `feat(data): frozen tokenizers`.

### Task 5: Mask samplers [FROZEN]

**Files:** Create `src/jepa_mu/data/masks.py`, `tests/data/test_masks.py`, `tests/golden/mask_draws.json`.

**Interfaces — Consumes:** `TokenizerSpec.n_tokens`. **Produces:**
```python
@dataclass(frozen=True)
class MaskSpec: name: str; kind: Literal["ts_span","spec_block","tab_subset","multiblock"]; n_tokens: int; params: tuple
@dataclass(frozen=True)
class MaskDraw: context: np.ndarray; target: np.ndarray   # (n, T) bool; True = visible / predicted
MASK_SPECS: dict[str, MaskSpec]                           # every §1b slug + smoke-grid settings
def sample(spec: MaskSpec, rng: np.random.Generator, n: int) -> MaskDraw
def context_moments(spec: MaskSpec, rng: np.random.Generator, n_draws: int) -> tuple[np.ndarray, np.ndarray]  # E[m1] (T,), E[m1 m1ᵀ] (T,T) f64
def round_half_up(x: float) -> int
```
Algorithms follow 01 §3.2 (TS span ℓ ~ Geometric(1/4) truncated to [1, 8], overlap rejection, final span trimmed to exactly M; PenDigits time-aligned across channels; audio two non-overlapping 4×4 blocks) and 07 D13 (multiblock). For ts/spec/tab, context = ¬target.

- [ ] **Step 1:** Write the failing tests:
  - `test_ts_span_exact_count`: every draw masks FordA 16/31, ElecDev 6/12, PenDigits 8/16, with `target[:, t] == target[:, 8+t]`.
  - `test_spec_two_blocks` (exactly 32/64; two 4×4 blocks; corners in 0..4).
  - `test_tab_subset_exact_count` (Adult 7, Helena 14, Jannis 27; per-feature frequency 0.5 ± 0.01 over 10k draws).
  - `test_context_is_complement`.
  - `test_multiblock_geometry`: 4 target blocks, aspect in [0.75, 1.5], context ∩ target = ∅, |context| ≥ 4, mean target coverage within ±0.02 of `upstream_oracle.json`.
  - `test_fixed_seed_regression` (sha256 of 100 draws per spec equals the golden).
  - `test_moments_bernoulli_limit` (test-only Bernoulli spec: |E[m] − p| and the off-diagonal |E[mmᵀ] − p²| < 4/√n_draws).
  - `test_no_global_rng` (results don't change when `np.random.seed(123)` is called between samples).
  - `test_round_half_up` (15.5 → 16, 13.5 → 14, 2.5 → 3).
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. Generate the golden once and commit it.
- [ ] **Step 4:** Run. Expected: PASS; `make check`.
- [ ] **Step 5:** Commit `feat(data): frozen mask samplers`.

### Task 6: Hashing, registry, manifests, splits (fixture-based; can start after Task 1)

**Files:** Create `src/jepa_mu/utils/hashing.py`, `src/jepa_mu/data/registry.py`, `src/jepa_mu/data/splits.py`, `tests/data/test_registry.py`, `tests/data/test_splits.py`, `tests/fixtures/fake_dataset/`.

**Interfaces — Produces:**
```python
# utils/hashing.py
def sha256_file(path: Path) -> str
def canonical_json(obj: Any) -> str                  # sorted keys, floats '%.12g', ints as ints, trailing '\n'
def write_sha256_manifest(paths: Iterable[Path], root: Path, out: Path) -> str   # sorted relative paths; returns sha256 of out
# data/splits.py
def holdout(y: np.ndarray, frac: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]   # sklearn train_test_split(stratify=y, random_state=seed, test_size=round_half_up(frac*n) as int); sorted idx
def subset(n: int, k: int, seed: int = 0) -> np.ndarray   # np.sort(default_rng(seed).choice(n, size=min(k, n), replace=False))
# data/registry.py
class IntegrityError(Exception)
@dataclass(frozen=True)
class DatasetEntry: slug: str; domain: str; role: str; fetch: Callable[[Path], None]; prep: Callable[[Path, Path], None]; published_counts: dict
REGISTRY: dict[str, DatasetEntry]                    # filled by Tasks 7–9
def ensure_raw(slug: str, data_root: Path) -> Path    # download once, TOFU sha256 into manifest, chmod a-w
def build_processed(slug: str, data_root: Path) -> Path   # data/processed/<slug>/<prep_version>/ per 03 §7
def verify(slug: str, data_root: Path) -> None        # 03 §8.2 checks 1–4; raises IntegrityError
def load_split(slug: str, split: Literal["train","val","test"], data_root: Path) -> tuple[np.ndarray, np.ndarray]
# CLI: python -m jepa_mu.data.registry {fetch|verify|rebuild --check} {--all|SLUG}
```
`prep_version` = sha256-12 of the prep function's source plus its config. Manifest schema per 03 §8.1, plus a `label_map` field. Every split, `medprobe.json` (2,048) and `mu_subsample.json` (20,000) are index files hashed into the manifest.

- [ ] **Step 1:** Write the failing tests:
  - `test_canonical_json_exact`: `canonical_json({"b": 1.0, "a": 0.1 + 0.2}) == '{"a":0.3,"b":1}\n'` — pin this exact separator style.
  - `test_manifest_sorted_relative`.
  - `test_tofu_then_mismatch_aborts` (flip one raw byte → `IntegrityError`).
  - `test_published_count_mismatch_aborts`, `test_raw_readonly`.
  - `test_split_counts_round_half_up`: `holdout` n = 3601 → 360, 8926 → 893, 7494 → 749, 50000 → 5000; tabular two-stage on 48,842 → 35,167/3,907/9,768.
  - `test_split_disjoint_cover_all_classes`, `test_subset_deterministic`.
  - `test_rebuild_byte_identical` (on the fake dataset).
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS; `make check`.
- [ ] **Step 5:** Commit `feat(data): registry, manifests, integrity, splits`.

### Task 7: Time-series loaders (`ucr.py`, `uea.py`)

**Files:** Create `src/jepa_mu/data/ucr.py`, `src/jepa_mu/data/uea.py`, `tests/data/test_ts_loaders.py`, `tests/fixtures/tiny.ts`. Register every TS row of §1b.

**Interfaces — Consumes:** `DatasetEntry`, `holdout`, `subset`. **Produces:** processed `train/val/test.npz` with `X` (n, c, L) float32 and `y` int64.
- Fetch via `aeon.datasets.load_classification(name, split=…, extract_path="data/raw/ucr_uea")`.
- Z-normalize per series and per channel with ddof = 0 and ε = 1e-8.
- Apply §1b's NaN and length rules; otherwise a NaN guard raises.
- Label map: numeric-sorted if every label parses as a number, else lexicographic.

- [ ] **Step 1:** Write the failing tests:
  - `test_znorm_ddof0` (mean 0, std 1 within 1e-6).
  - `test_nan_guard_raises`, `test_label_map_numeric_sort` (labels "1", "10", "2" map to 0, 2, 1).
  - `test_counts_asserted` (a fixture with a wrong count raises).
  - `test_melbourne_interp_rule` (synthetic NaN series).
  - `@pytest.mark.network test_pendigits_real_fetch` (deselected by default via `-m "not network"`; checks published counts 7,494/3,498, 2 ch × 8). No μ is computed.
- [ ] **Steps 2–4:** FAIL → implement → PASS; `make check`.
- [ ] **Step 5:** Commit `feat(data): UCR/UEA loaders`.

### Task 8: Audio loaders and log-mel cache (`speech.py`, `audiomnist.py`, `spectro.py`)

**Files:** Create those three, `tests/data/test_audio.py`. Register sc35 (SC-A), sc35-b, sc35-c, the 12-class view, and audiomnist.

**Interfaces — Consumes:** Task 1's `AUDIO_BACKEND`. **Produces:**
- `def logmel(wave16k: np.ndarray) -> np.ndarray`, mapping (n, 16000) f32 → (n, 32, 32) f32 log(mel + 1e-6) with 03 §3.2 parameters.
- `def fix_length(w: np.ndarray, n: int = 16000) -> np.ndarray` (right zero-pad; center-crop with offset (len − n)//2).
- Processed `X` (n, 32, 32) float16, per-mel z-scored with train stats.

Pins:
- SC splits come from the official list files; the 35 labels are the sorted folder names.
- SC-B/C: stratified `train_test_split(train_size=round_half_up(f·n), random_state=0)`.
- AudioMNIST: fetch the commit pinned at download (`git init` + `git fetch --depth 1 origin <sha>`), record the license file. Speaker split: sorted ids → `default_rng(0).permutation` → first 12 test, next 8 val, remaining 40 train. Resample 48 k → 16 k per the backend.
- Decoding uses `ProcessPoolExecutor.map` over sorted paths, so output order is deterministic.

- [ ] **Step 1:** Write the failing tests:
  - `test_frame_count_32`.
  - `test_sine_peak_bin` (a 1 kHz tone peaks in the mel bin computed from the HTK formula).
  - `test_fix_length_pad_and_crop`, `test_float16_roundtrip_tolerance`.
  - `test_speaker_split_disjoint_counts` (fixture of 60 fake speakers → 40/8/12 speakers).
  - `test_sc_lists_define_split` (3-file fixture), `test_subsample_stratified_counts`.
  - If the backend is torchaudio: `test_logmel_matches_torchaudio`; if stdlib: `test_logmel_matches_reference_values` (a committed golden from a hand-computed small case).
- [ ] **Steps 2–4:** FAIL → implement → PASS; `make check`.
- [ ] **Step 5:** Commit `feat(data): SpeechCommands, AudioMNIST, log-mel cache`.

### Task 9: Tabular and CIFAR loaders (`tabular.py`, `cifar.py`)

**Files:** Create both, `tests/data/test_tabular_cifar.py`. Register adult, helena, jannis, the tabular alternates, and cifar100.

**Interfaces — Produces:** tabular processed arrays as `num` (n, Fn) float32 z-scored with train stats (ddof 0), `cat` (n, Fc) int64 codes, with level maps and imputation counts in the manifest. CIFAR: `X` (n, 3, 32, 32) float32 with per-channel train stats.
- Tabular source: `fetch_openml(data_id, as_frame=True, data_home="data/raw/openml", parser="pandas")`. Before anything is written, verify name, rows, feature count and categorical count against §1b.
- Categorical NaN → its own level `"__missing__"` (this *is* Adult's "?"). Numerical NaN → train median.
- Splits: two-stage stratified, `random_state=0`.

- [ ] **Step 1:** Write the failing tests:
  - `test_categorical_nan_is_own_level`.
  - `test_numeric_nan_train_median_and_count`.
  - `test_stats_from_train_only` (val/test transformed with train μ/σ).
  - `test_openml_shape_mismatch_aborts`.
  - `test_cifar_channel_stats_train_only`, `test_cifar_val_5000_stratified` (fixture).
- [ ] **Steps 2–4:** FAIL → implement → PASS; `make check`.
- [ ] **Step 5:** Commit `feat(data): OpenML tabular + CIFAR-100 loaders`.

### Task 10: Recipes, model definitions, parameter report

**Files:** Create `configs/backbones/{b1,b2,b3}.yaml` [FROZEN], `src/jepa_mu/models/{recipes,encoders,predictors,param_report}.py`, `tests/models/test_models.py`.

**Interfaces — Consumes:** `TokenizerSpec`; 07 D6. **Produces:**
```python
# models/recipes.py — pure python, no torch (μ imports it)
@dataclass(frozen=True)
class Recipe: name: str; d_fam: int; trunk: Mapping; pred_dim: int; pred_depth: int; pred_heads: int; mlp_ratio: int; init: Mapping; ema: Mapping
def load_recipe(name: Literal["b1","b2","b3"], root: Path = Path("configs/backbones")) -> Recipe
# models/encoders.py, predictors.py (torch, CPU-tested only)
def build_encoder(recipe: Recipe, spec: TokenizerSpec) -> nn.Module      # forward(values (B,T,D_max), visible_idx: LongTensor|None) -> (B, T_out, d_fam)
def build_predictor(recipe: Recipe, n_tokens: int) -> nn.Module          # attributes in_proj, out_proj: nn.Linear; forward(ctx, ctx_idx, tgt_idx) -> (B, T_tgt, d_fam)
def predictor_linear_path(pred: nn.Module) -> np.ndarray                 # float64 out_proj.weight @ in_proj.weight, (d_fam, d_fam)
# models/param_report.py — CLI: python -m jepa_mu.models.param_report --out prereg/recipes-v1.csv
```
- YAML values come from 01 §4.4–§4.6 plus 07 D6 init and 02 §1.4 EMA (m0 0.996 → 1.0 linear over the cap).
- Tabular embedding: a per-token `Linear(width_t → d_fam)`, implemented as a masked per-token weight of shape (T, D_max, d_fam).
- B1 drops masked tokens; B2/B3 fill them with the learned mask vector (01 §4.3).

- [ ] **Step 1:** Write the failing tests:
  - Exact counts: B1 trunk == 5,338,752; B1 predictor block == 111,840; B2 conv == 147,584 (× 24); B2 predictor block == 198,272; B3 mixer block (T = 64) == 543,168; B3 predictor block == 789,760.
  - `test_forward_shapes[family × geometry]` (B = 2, CPU).
  - `test_b1_context_visible_only`.
  - `test_predictor_init_matches_recipe` (weight std within ±2% of the D6 value; biases zero).
  - `test_all_params_on_cpu`.
- [ ] **Steps 2–4:** FAIL → implement → PASS; `make check`.
- [ ] **Step 5:** Commit `feat(models): frozen recipes, B1/B2/B3 encoders and predictors, param report`.

### Task 11: μ core [FROZEN] (`spectrum.py`, `predictor_side.py`, `aggregate.py`)

**Files:** Create those three, `tests/mu/test_core.py`.

**Interfaces — Consumes:** `Tokens`/`flatten`/`coord_token_index`, `context_moments`, `Recipe`, `build_predictor`/`predictor_linear_path` (tests only), `tests/golden/upstream_oracle.json`. **Produces:**
```python
# spectrum.py
@dataclass(frozen=True)
class DataSide: lam: np.ndarray; a: np.ndarray; c: np.ndarray; r: np.ndarray; n_excluded: int; decoupling_residual: float
def second_moment(x: np.ndarray) -> np.ndarray                                   # (n,N) f64 → symmetrized XᵀX/n
def expand_moments(m_mean: np.ndarray, m_outer: np.ndarray, coord_token: np.ndarray) -> tuple[np.ndarray, np.ndarray]   # token → coordinate level
def masked_moments(sigma: np.ndarray, m_mean: np.ndarray, m_outer: np.ndarray) -> tuple[np.ndarray, np.ndarray]       # (Σ11, ΣX1) per 07 D3
def data_side_from_sigma(sigma: np.ndarray, m_mean: np.ndarray, m_outer: np.ndarray) -> DataSide                    # 07 D4, D7
# predictor_side.py
@dataclass(frozen=True)
class PredSide: s: np.ndarray; t: np.ndarray; n_excluded: np.ndarray          # (draws, L) desc; t NaN where excluded
def init_draws(recipe: Recipe, n_draws: int, rng: np.random.Generator) -> Iterator[tuple[np.ndarray, np.ndarray]]   # (W_in (d_pred,d_fam), W_out (d_fam,d_pred))
def predictor_side(recipe: Recipe, p_tgt: float, n_draws: int, rng: np.random.Generator) -> PredSide           # 07 D5–D8
# aggregate.py
def unstable_count(r: np.ndarray, t: np.ndarray, thresh: float = 1.0) -> int    # #{(k,l): r_k·t_l > thresh}; sort + searchsorted, never materializes r⊗t
def cell_summary(ds: DataSide, ps: PredSide) -> dict      # unstable_count (mean), _sd/_min/_max, _eps_lo/_eps_hi (thresh 1∓1e-6), mu_max, frac_unstable, n_modes, n_excluded
def side_ablations(cells: Mapping[str, tuple[DataSide, PredSide]]) -> dict[str, dict]   # data_side_only, pred_side_only (D10), pred_factor_scalar (D11)
def degeneracy_report(summaries: Mapping[str, dict], grid_cells: Sequence[str]) -> dict  # per statistic: all_zero, all_saturated, n_distinct
```
Header of each file: provenance (paper equations; upstream file, function and commit it mirrors).

- [ ] **Step 1:** Write the failing tests:
  - `test_no_torch_import` (subprocess `python -I` imports the three modules; `"torch" not in sys.modules`).
  - `test_masked_moments_bernoulli_closed_form`: Σ11 == p·diag(Σ) + p²·offdiag(Σ) and ΣX1 == p·Σ, atol 1e-12 (Eq. 10).
  - `test_gaussian_analytic` (Σ = Q diag(λ) Qᵀ, Bernoulli moments → r matches the closed form to 1e-10).
  - `test_upstream_oracle` (identity embedding + oracle weights → our a, c and s² spectra match the golden to 1e-6 relative).
  - `test_unstable_count_bruteforce` (random r, t up to 50 elements; strict >).
  - `test_unstable_count_large_fast` (N = 3072, L = 256 in < 0.1 s).
  - `test_factorization_recomposition` (log μ_kℓ = log r_k + log t_ℓ; ablation counts recompose — 06 §7.1).
  - `test_rank_deficient_excluded` (b1: `n_excluded == 96` per draw; no inf or NaN in any count).
  - `test_zero_variance_coordinate_excluded`.
  - `test_init_parity_with_torch` (KS two-sample p > 0.001 between `init_draws` weights and `build_predictor` init weights; torch imported in the test only).
  - `test_in_process_determinism`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement to 07. **Step 4:** Run → PASS; `make check`.
- [ ] **Step 5:** Commit `feat(mu): frozen mu core (data side, predictor side, aggregation)`.

### Task 12: H5 controls [FROZEN] (`controls.py`)

**Files:** Create `src/jepa_mu/mu/controls.py`, `tests/mu/test_controls.py`. Modify `04-evaluation.md` §6 C3 (quote the estimator).

**Interfaces — Consumes:** `DataSide.lam`, medprobe `Tokens`. **Produces:**
```python
def c1_log_size(n_train: int) -> float                    # log10(n_train)
def c2_spectral_slope(lam: np.ndarray) -> float           # OLS slope of log λ_i on log i, i = 1..min(64, #{λ > 1e-12·λ_max})
def c3_mst_id(x_flat: np.ndarray) -> float                # MST intrinsic dimension per arXiv:2606.03338 on the 2,048 medprobe rows
```
- [ ] **Step 1:** Fetch arXiv HTML 2606.03338. Quote the MST estimator's exact definition and hyperparameters (subsample sizes, regression form) into 04 §6 C3. Pin any free choice there, before implementing.
- [ ] **Step 2:** Write the failing tests:
  - `test_c2_power_law_exact` (λ_i = i^-1.5 → −1.5 within 1e-12).
  - `test_c2_nonzero_rule`.
  - `test_c3_linear_subspace` (2,048 points uniform in a 5-D cube linearly embedded in ℝ⁶⁴ → within the tolerance pinned in Step 1).
  - `test_c3_deterministic`.
- [ ] **Steps 3–4:** Implement (`scipy.sparse.csgraph.minimum_spanning_tree` on float64 Euclidean distances) → PASS; `make check`.
- [ ] **Step 5:** Commit `feat(mu): H5 trivial-baseline controls`.

### Task 13: `predict` and `verify` entrypoints, pipeline config, golden

**Files:** Create `configs/mu/pipeline.yaml` [FROZEN], `src/jepa_mu/mu/predict.py`, `src/jepa_mu/mu/verify.py`, `tests/fixtures/mu_fixture/` (200-sample synthetic dataset in processed format), `tests/golden/mu_fixture_predictions.csv`, `tests/mu/test_predict.py`.

**Interfaces — Consumes:** everything above. **Produces:**
- `python -I -m jepa_mu.mu.predict --data-root data --out prereg/mu-v1 [--fixture DIR]` writes:
  - `cells/{cell_id}.json` (canonical);
  - `../predictions-v1.csv`;
  - `degeneracy_report.json`;
  - `OUTPUTS.sha256`.
- `python -I -m jepa_mu.mu.verify [--hash-only]` exits 0 on a match and 1 otherwise, with one line per mismatch. `--hash-only` checks `prereg/MANIFEST-v1.sha256`, which Phase 2's training preflight calls.

CSV columns, in order, sorted by `cell_id`, floats `%.12g`: `cell_id, dataset, backbone, domain, role, unstable_count, unstable_count_sd, unstable_count_min, unstable_count_max, unstable_count_eps_lo, unstable_count_eps_hi, mu_max, frac_unstable, data_side_only, pred_side_only, pred_factor_scalar, c1_log_size, c2_spectral_slope, c3_mst_id, n_modes, n_excluded, decoupling_residual, mu_subsample_sha256, mask_moments_sha256`.

The first statements of `predict.py`, before any numpy import, set `OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = MKL_NUM_THREADS = "1"`. It also runs inside `threadpoolctl.threadpool_limits(1)` and asserts that every pool in `threadpool_info()` has `num_threads == 1`. Cells = every §1b dataset row × {b1, b2, b3}, plus the smoke-grid rows (b1). It reads only `train.npz`, `mu_subsample.json` and `medprobe.json`, and asserts that both index sets lie inside the train split.

- [ ] **Step 1:** Write the failing tests:
  - `test_fixture_golden` (predictions CSV byte-identical to the golden).
  - `test_determinism_two_subprocesses` (two fresh `python -I` runs with a scrubbed env → identical `OUTPUTS.sha256`).
  - `test_threads_pinned`.
  - `test_reads_train_only` (val/test arrays poisoned with NaN → still succeeds).
  - `test_verify_detects_tamper` (flip one output byte → exit 1).
  - `test_hash_only_detects_code_change`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement; generate the fixture golden once and commit it. **Step 4:** Run → PASS; `make check`.
- [ ] **Step 5:** Commit `feat(mu): predict/verify entrypoints, frozen pipeline config`.

### Task 14: P0 run on real data (CPU only, 0 GPU-h)

**Files:** Commit `data/manifests/*.json`, `prereg/mu-v1/**`, `prereg/predictions-v1.csv`, `prereg/recipes-v1.csv`; create `results/gate-ledger.md`.

- [ ] **Step 1: Pre-run review.** Dispatch an independent code reviewer (`superpowers:requesting-code-review`) on the frozen set (`mu/`, `tokenizers.py`, `masks.py`, `configs/mu`, `configs/backbones`) against 07, 01 §2–§3 and §6, and 03 §3–§5. Fix the findings, then `make check`.
- [ ] **Step 2:** Run `uv run python -m jepa_mu.data.registry fetch --all`. About 9 GB, network-bound, roughly 30–60 min; SC decode plus log-mel takes about 10 min on 16 processes.
- [ ] **Step 3:** Run `… registry verify --all`, then `… registry rebuild --all --check` (the 03 §8.2 determinism audit: delete `processed/`, regenerate, byte-compare). Expected: every slug OK. Commit the manifests. Record licenses (AudioMNIST: apply the pre-registered swap rule if it is restrictive).
- [ ] **Step 4: Discipline rule from here on.** This is μ's first contact with real data. Any change to the frozen set after it is logged in the prereg's "Pre-freeze deviations" section with its reason. Superseded outputs move to `prereg/superseded/<n>/`, never deleted.
- [ ] **Step 5:** Run `uv run python -I -m jepa_mu.mu.predict --data-root data --out prereg/mu-v1`. Expected: under 1 h single-threaded; the largest eigh is 3,072² for CIFAR. Then run `uv run python -I -m jepa_mu.mu.verify`. Expected: exit 0.
- [ ] **Step 6:** Run `uv run python -m jepa_mu.models.param_report --out prereg/recipes-v1.csv`.
- [ ] **Step 7: Pipeline-trigger check.** For the 24 primary grid cells, `degeneracy_report.json` must show `unstable_count` neither all-zero nor all-saturated (and the same for `mu_max` and `frac_unstable`). If every statistic is degenerate, **stop**, write a trigger record in `results/gate-ledger.md`, and report to the user. Switching to the fallback is their call (decision-memo §5). Either way, tell the user the distribution of counts before the freeze.
- [ ] **Step 8:** Commit `p0: mu predictions for full candidate pool (pre-freeze)`.

### Task 15: Pre-registration document, freeze, private-remote timestamp

**Files:** Create `prereg/preregistration.md`, `prereg/MANIFEST-v1.sha256`, `tests/test_prereg.py`. Modify `results/gate-ledger.md`, `docs/00-PROJECT.md` §3.

- [ ] **Step 1:** Write `tests/test_prereg.py::test_thresholds_verbatim`: each H1–H5 "Quantitative prediction" and "Falsification" paragraph of `research-question.md` §4 appears verbatim in the prereg. Also `test_manifest_inlined` (the manifest's contents appear in the prereg). Run → FAIL.
- [ ] **Step 2:** Write the prereg, covering 05 §4.2 items 1–8:
  - frozen code set and pipeline spec (07 + §1b tables);
  - thresholds verbatim;
  - predictions (inline + sha256);
  - controls;
  - recipe parametrization (`recipes-v1.csv` hash);
  - measurement protocol copied from 04 §2–§5 (probe + layer + LR grid, kNN, audit seeds 1001/1002, snapshot cadence, κ = 1, t = epoch 5, slope windows, leverage diagnostic);
  - SC-A/B/C timing-only selection rule verbatim (03 §6);
  - AudioMNIST license swap rule; alternates swap rule;
  - θ\* two-stage calibration rule + smoke-pair rule (07 D13);
  - D9 scope risk stated;
  - environment (`uv.lock` sha256; numpy, scipy and python versions);
  - pre-freeze deviations log;
  - "observed at freeze time": μ values on real data; no training, no benefit data, 0 GPU-h.
- [ ] **Step 3:** Run `sha256sum $(git ls-files src/jepa_mu/mu src/jepa_mu/data/tokenizers.py src/jepa_mu/data/masks.py configs/mu configs/backbones data/manifests prereg/mu-v1 prereg/predictions-v1.csv prereg/recipes-v1.csv uv.lock | sort) > prereg/MANIFEST-v1.sha256` and inline it into the prereg. Run the tests → PASS; `make check`.
- [ ] **Step 4:** Check 2610.02344 via the Atom API and record its version (expected v1) in the ledger. This is cheap scoop hygiene, not G4.
- [ ] **Step 5:** One commit: `prereg: freeze mu pipeline + predictions (gate 1)`. Then `git tag -a prereg-v1 -m "<commit>; <date -u>; sha256(MANIFEST-v1)=<sha256 of the manifest file>"`.
- [ ] **Step 6: Private remote.** Confirm the repo name with the user, run `gh repo create <name> --private --source . --remote origin`, push the branch, then `git push origin prereg-v1`. Record GitHub's receipt time from `gh api repos/<owner>/<name>/git/refs/tags/prereg-v1` and the push event in the ledger.
- [ ] **Step 7: G1 checklist into the ledger.**
  - The tag exists.
  - `git worktree add <scratchpad>/prereg-check prereg-v1 && (cd <scratchpad>/prereg-check && sha256sum -c prereg/MANIFEST-v1.sha256)` passes; then `git worktree remove` it.
  - `verify` exits 0.
  - The counts are non-degenerate.
  - The determinism test passed.

  Update 00-PROJECT §3: implementation (CPU slice) done, μ-freeze done. Commit `ledger: gate 1 passed`, then use `superpowers:finishing-a-development-branch` to merge into `main`.

---

## Verification (end-to-end)

1. `make check`: ruff and the full pytest suite pass. Network tests are deselected.
2. `uv run python -I -m jepa_mu.mu.verify` exits 0: a full bitwise re-run of P0.
3. At tag `prereg-v1`, `sha256sum -c prereg/MANIFEST-v1.sha256` reports every line OK.
4. `git show prereg-v1` shows the commit hash, UTC date and manifest hash. The private GitHub repo shows the tag with a receipt time.
5. `prereg/predictions-v1.csv` has one row per §1b row × backbone, plus the smoke grid. The degeneracy report is non-degenerate for the 24 grid cells.
6. `nvidia-smi` history is not needed: no code path in this phase touches CUDA. `test_all_params_on_cpu` and `test_no_torch_import` guard this.
7. Run `superpowers:verification-before-completion` before reporting the phase complete. Report what ran with its output, and what was not validated.

## Execution recommendation

**Subagent-driven.** Tasks 4, 5, 11 and 13 produce code that is frozen for the life of the study, so a fresh reviewer per task is worth the cost. Tasks 2–3 end at a user checkpoint, and the tasks depend tightly on each other's interfaces.

## Out of scope (Phase 2 plan, before the pilot)

JEPA/supervised/random-floor training loops, EMA, checkpoint/resume, stopping, mediator snapshots, probes/kNN/audits, config resolver and run generator, runner/queue/monitor, results I/O, analysis, `tools/smoke.py`, and the thermal re-bench.
