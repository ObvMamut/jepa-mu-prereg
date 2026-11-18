# Pre-registration `prereg-v1`: the μ pre-flight gauge for JEPA pretraining benefit

**Status: DRAFT, not frozen.** Written ahead of the freeze (plan
`docs/superpowers/plans/2026-11-09-phase1-p0-mu-freeze.md`, Task 15 Steps 1–2). Every
value that exists only after the P0 μ run or at the freeze itself is an explicit
`FILL AT FREEZE` placeholder naming the file or command that produces it. Nothing in this
draft has been committed under the `prereg-v1` tag.

<!-- FILL AT FREEZE: replace the status paragraph above with "Frozen at gate 1 on <YYYY-MM-DD>
UTC. The commit that adds this file is tagged prereg-v1; the tag message carries that commit's
hash and sha256(prereg/MANIFEST-v1.sha256) (05 §4.3 step 4)." The date is `date -u +%F` at the
freeze commit (plan Task 15 Step 5). -->

---

## 0. How to read this document

**What this is.** The study asks whether a quantity computed on a CPU before any training
predicts where JEPA pretraining helps. That claim is only as strong as the proof that the
predictions were filed first. This document is that filing. It fixes, before any GPU run:

- the code that computes μ, and every input definition that code depends on;
- the predictions it produced for every dataset that could ever enter the grid;
- the thresholds that will score those predictions;
- the instruments that will measure the outcomes;
- the rules that may still change the grid later, which may read only timing.

Anyone can then check, mechanically, that nothing moved after the outcomes became visible
(§2).

**What binds.** Where this document quotes a binding file, the binding file is the
authority, and the quote must match it. The H1–H5 thresholds are checked by a test
(`tests/test_prereg.py::test_thresholds_verbatim`), which parses
`research/question/research-question.md` §4 at run time and fails if any paragraph here
differs from it. Where this document summarizes a spec (`docs/architecture/0*.md`), the
spec *at the freeze commit* is the full statement, and the pointer names the section.

**Abbreviations.** "01" … "07" and "99" are `docs/architecture/01-model.md` …
`07-mu-estimator.md` and `99-redteam-report.md`. "RQ" is
`research/question/research-question.md`; "ED" is `research/question/experiment-design.md`;
"DM" is `research/question/decision-memo.md`. "Ledger" is `results/gate-ledger.md`. "Dn" is
decision n of 07 §4.

**Placeholders.** `<!-- FILL AT FREEZE: … -->` comments mark every value that does not
exist yet. Each one says what goes there and which file or command produces it. At the
freeze each is replaced by its value, and none may remain.

**Where 05 §4.2's frozen-artifact list is covered.**

| 05 §4.2 item | What it freezes | Section here |
|---|---|---|
| 1 | μ pipeline code | §3, §19 (manifest) |
| 2 | Pipeline spec | §4 |
| 3 | Predictions, over the whole candidate pool | §7 |
| 4 | Thresholds, verbatim, and the H2 threshold rule | §5, §6 |
| 5 | Controls (H5 baselines) | §8 |
| 6 | Recipe parametrization | §9 |
| 7 | Measurement protocol | §10 |
| 8 | AudioMNIST licence-contingent swap rule | §12.1 |

The plan's Task 15 Step 2 adds: the SC-A/B/C rule (§11), the alternates swap rule (§12.2),
the D9 scope risk (§13), the environment (§14), the pre-freeze deviations log (§15), and what
was observed at freeze time (§18). §16 lists the decisions the user records at G1.

---

## 1. The question, and what this freeze does and does not cover

The binding question (RQ §1, from DM §4.1), quoted:

> **Does the stability ratio μ = γ/σ of Drive-vs-Decay (arXiv:2610.02344) — computed on CPU
> before any training, with the full μ pipeline (tokenizers, mask distributions, aggregation
> statistic = unstable-mode count primary) frozen, code-hashed, and timestamped before the
> first GPU run — predict, under pre-registration, the within-domain rank-ordering and
> within-domain balanced sign of JEPA-pretraining benefit over matched from-scratch training
> (plateau-stopped, total-compute-matched, equal-tuning-budget arms; frozen linear probe at a
> fixed layer as primary endpoint) across a 3-backbone × 8-dataset grid spanning time series
> (UCR/UEA, test n ≥ 1000), audio (SpeechCommands at pilot-fixed ≤32×32-equivalent
> tokenization), and cheap-end tabular (≤0.5 A100-h-class) datasets — with μ's incremental
> predictive power reported over trivial baselines (dataset size, spectral-decay slope,
> intrinsic dimension, side-ablated μ) and a one-epoch training diagnostic, every null
> localized by the pre-registered three-link mediator chain (μ → early rank/collapse
> trajectory → benefit), and μ's factorized data-side × predictor-side structure tested
> against a pre-registered variance decomposition of the benefit grid (backbone main +
> dataset main + interaction)?**

Three marked glosses in RQ §1 bind its reading. "Cheap-end tabular (≤0.5 A100-h-class)"
is replaced by the pilot-timing rule, because every candidate tabular set exceeds 0.5 A100-h
(T-JEPA's Table 11, arXiv:2410.05016). The grid may shrink from 8 datasets to 7, and only by
the outcome-blind degradation rule of 05 G3. The thresholds of RQ §4 stay unchanged in either
case.

**Two freeze stages** (05 §4.2):

- **Stage A, gate 1 (this document).** The μ pipeline, the predictions for the whole
  candidate pool, the thresholds, the instruments, and the rules that later gates may apply.
  All of it is fixed before any GPU run.
- **Stage B, gate 3 (amendment 1, later).** Which filed candidates fill each slot, the SC
  variant, the run configs, `results/cells.csv`, the queue order, the epoch caps and the
  degradation ladder (05 §5.6). Stage B chooses only among rows whose predictions are filed
  here, and only by timing. It never modifies a Stage A file.

---

## 2. Freeze mechanics: how to check this document yourself (05 §4.3–§4.4)

**The ordering problem.** A file cannot contain the hash of the commit that contains it. The
freeze resolves this with three layers: *hashes certify files, the commit certifies the
document, the tag certifies the commit.*

```mermaid
flowchart LR
    accTitle: How the gate-1 freeze certifies itself
    accDescr: The frozen files are hashed into the manifest. The manifest is inlined in this document. One commit adds the frozen set, the manifest and this document. An annotated tag stores that commit's hash and the manifest's hash. The ledger records the tag, and an external remote records when it received the tag.

    F["frozen set + outputs<br/>(§3, §7, §9, §14)"] -->|sha256sum| M["MANIFEST-v1.sha256"]
    M -->|inlined in §19| P["preregistration.md"]
    F --> C["one commit<br/>prereg: freeze mu pipeline +<br/>predictions (gate 1)"]
    M --> C
    P --> C
    C -->|hash in message| T["annotated tag prereg-v1<br/>+ sha256(MANIFEST)"]
    T --> L["results/gate-ledger.md<br/>Entry 5 (G1)"]
    T --> R["private remote<br/>receipt time"]
```

**The procedure** (05 §4.3, plan Task 15 Steps 3–7):

1. Hash every file of the frozen set and every filed output into
   `prereg/MANIFEST-v1.sha256` (sorted, relative paths; the exact command is in §19).
2. Inline the manifest's full contents in §19 of this document, and fill every placeholder.
3. Make **one commit** containing the frozen set, the manifest and this document, with the
   message `prereg: freeze mu pipeline + predictions (gate 1)`.
4. Tag it: `git tag -a prereg-v1 -m "<commit>; <date -u>; sha256(MANIFEST-v1)=<hash>"`.
5. Push the tag to a private remote, which records when it received the tag (plan Task 15
   Step 6; the repository name is confirmed with the user first).
6. Append Entry 5 (G1) to the ledger, with the tag, the commit hash, the UTC timestamp, the
   remote's receipt time and the G1 checklist (plan Task 15 Step 7).

**How a skeptic checks it.** `git show prereg-v1` gives the commit and the manifest hash.
Check out that commit and run `sha256sum -c prereg/MANIFEST-v1.sha256`; it must pass bit for
bit. Then run `python -I -m jepa_mu.mu.verify`. It re-hashes the frozen set, checks the filed
outputs against `prereg/mu-v1/OUTPUTS.sha256`, and re-runs the pipeline into scratch space and
compares every output byte (§3, §14).

**Honesty note** (05 §4.3). A local git timestamp is good evidence, not proof: a determined
forger can backdate a commit. The independent evidence is the remote's receipt time for the
tag. The paper will state exactly what was done and claim no more.

<!-- FILL AT FREEZE: nothing can be written here in the frozen version. The remote's receipt
time for tag prereg-v1 comes from `gh api repos/<owner>/<name>/git/refs/tags/prereg-v1` and the
push event (plan Task 15 Step 6). It exists only after the commit that freezes this file, so it
is recorded in results/gate-ledger.md Entry 5, not here. Replace this comment with the sentence
"The receipt time is recorded in results/gate-ledger.md Entry 5." -->

**Amendments are append-only** (05 §4.4). Each is `prereg/amendment-{n}-{reason}.md`, with an
updated manifest `MANIFEST-v1.{n}.sha256` and a tag `prereg-v1.{n}`, made by the same
procedure. The gate-3 grid freeze is amendment 1. Every later deviation (a swap under the
alternates rule, a degradation-ladder step) is its own numbered amendment. It states what
changed, why, which pre-listed rule authorized it, and **what had already been observed at the
time**. An amendment filed after seeing partial results must say so, and the analysis treats
everything it touched as exploratory.

---

## 3. The frozen code set (05 §4.2 item 1)

**Definition.** The frozen code set is the **computed transitive in-repo import closure** of
`jepa_mu.mu.*` (`predict`, `verify`, `spectrum`, `predictor_side`, `aggregate`, `controls`),
plus `src/jepa_mu/data/tokenizers.py` and `src/jepa_mu/data/masks.py`, plus every file under
`configs/mu/` and `configs/backbones/`. It is produced by `jepa_mu.mu.verify.frozen_paths()`,
not listed by hand.

**How the closure is computed** (`verify.py`'s docstring). Each root file is parsed with
`ast`, never imported. Every `import jepa_mu…` or `from jepa_mu… import name` anywhere in it,
including inside functions, is resolved to a file under `src/`. Every package `__init__.py`
on the way is included, because importing a module runs its parents. An in-repo name that
resolves to no file raises an error, because an import the walk cannot see would be an
unhashed dependency. Third-party code is outside the closure; `uv.lock` pins it (§14).

**Why computed, and why it is larger than "the μ directory".**

- The pipeline includes its inputs' definitions, or the freeze is a fiction (05 §4.2 item 1).
- `models/recipes.py` turns the hashed backbone YAML into μ's `d_fam`, `pred_dim` and init
  std. If it were outside the set, it could change after the freeze while every hashed file
  stayed identical, and the claim "a hostile reviewer re-runs the pipeline and gets the same
  bytes" would fail (01 Flag 24; 01 §6.6 item 7).
- A hand-written list would silently miss such a file. The computed list cannot: `verify`
  reports any closure file the manifest does not list as `UNLISTED`, so a new in-repo import
  added to μ's code after the freeze fails the check. After the freeze, that is a deviation,
  by design.

**The closure at drafting time (informational).** Computed on 2026-11-18 with
`uv run --frozen python -I -c "from jepa_mu.mu.verify import frozen_paths; …"` (22 files).
The manifest in §19 is the record. This list is shown only so that a reader sees what the
closure contains.

```text
configs/backbones/b1.yaml          src/jepa_mu/models/__init__.py
configs/backbones/b2.yaml          src/jepa_mu/models/recipes.py
configs/backbones/b3.yaml          src/jepa_mu/mu/__init__.py
configs/mu/pipeline.yaml           src/jepa_mu/mu/aggregate.py
src/jepa_mu/__init__.py            src/jepa_mu/mu/controls.py
src/jepa_mu/data/__init__.py       src/jepa_mu/mu/predict.py
src/jepa_mu/data/masks.py          src/jepa_mu/mu/predictor_side.py
src/jepa_mu/data/registry.py       src/jepa_mu/mu/spectrum.py
src/jepa_mu/data/splits.py         src/jepa_mu/mu/verify.py
src/jepa_mu/data/tokenizers.py     src/jepa_mu/utils/__init__.py
                                   src/jepa_mu/utils/hashing.py
                                   src/jepa_mu/utils/numeric.py
```

<!-- FILL AT FREEZE: re-run frozen_paths() at the freeze commit and replace the list above
with its output (`uv run --frozen python -I -c "from jepa_mu.mu.verify import REPO_ROOT,
frozen_paths; print('\n'.join(str(p.relative_to(REPO_ROOT)) for p in frozen_paths()))"`). If
the list differs from the drafting-time list, say which files joined or left, and why. -->

**What else the manifest covers** (05 §4.2, plan Task 15 Step 3), beyond the code set: the
dataset manifests `data/manifests/*.json` (03 §8.1, including every raw and processed hash and
each licence), the μ outputs `prereg/mu-v1/**`, `prereg/predictions-v1.csv`,
`prereg/recipes-v1.csv`, and `uv.lock`. 03 §8.2 check 6 (the freeze audit) asks for exactly
this: the sha256 of the full tokenizer, mask and μ-input code path and of all manifests,
recorded in the pre-registration.

---

## 4. The pipeline spec (05 §4.2 item 2; 07; 03 §1b)

### 4.1 The estimator at a glance

μ is specified from the paper's equations (arXiv:2610.02344). Its released code is used as a
test oracle on an exact fixture and is never copied, because its image estimator differs from
the paper's validated form and `image/` is CC BY-NC 4.0 (07 D14, §6; ED §2 gloss; 07 §8
item 6).

```mermaid
flowchart LR
    accTitle: The frozen mu estimator
    accDescr: The data side turns a pinned train subsample and a pinned mask distribution into per-mode ratios r_k. The predictor side turns 64 pinned initialisation draws into per-mode factors t_l. Each pair's product is compared strictly with 1, and the per-draw counts are averaged into the primary statistic and its secondaries.

    X["train subsample<br/>n = min(n_train, 20,000), rng(0)<br/>raw tokens, flattened, float64"] --> DS["uncentred Σ, masked moments<br/>eigh → a_k, c_k<br/>r_k = |c_k| / a_k"]
    MK["masks.py, 1,024 draws<br/>fresh rng(12345) per row"] --> DS
    MK -->|p_tgt| PS
    I["64 init draws, fresh rng(0)<br/>W_in, W_out trunc_normal(0.02)"] --> PS["W_p = W_out·W_in, SVD → s_ℓ<br/>t_ℓ = p_tgt / s_ℓ"]
    DS --> U["per draw: |U| = #{(k,ℓ): fl(r_k·t_ℓ) > 1}"]
    PS --> U
    U --> A["mean over draws:<br/>unstable_count (primary)<br/>mu_max, frac_unstable (secondaries)"]
```

| Decision | What it pins | 07 section |
|---|---|---|
| D1 | μ_kℓ = r_k·t_ℓ, eigenvector pairing on the data side, every valid data mode × every valid predictor mode. U = {(k, ℓ) : μ_kℓ > 1}, **strict**, as the IEEE-754 binary64 product rounded to nearest. **Primary statistic: `unstable_count` = \|U\|.** Pre-listed secondaries, reported and never promoted: `mu_max` and `frac_unstable` = \|U\| / (valid pairs). Audit counts at 1 ∓ 1e-6. Report-only: `r_tight_tilde`; upstream's sorted count on the anchor row only | D1 |
| D2 | Data space: raw tokens of the train split, flattened, float64; Σ is **uncentred** (Eq. 2). The centred spectrum `lam_centred` is computed for control C2 only and never enters μ | D2 |
| D3 | Masks: 1,024 draws per row from a **fresh** `default_rng(12345)` per row; mask moments ρ = E[m₁], P = E[m₁m₁ᵀ]; the anchor's multiblock mask uses one independent batch of 256 per draw, first sample kept; replicate stream `rng(12346)` on the mask-ratio grid only | D3, D13 |
| D4 | Data factor: Σ₁₁ = Σ ⊙ P, Σ_X1 = Σ·diag(ρ); `scipy` `eigh(Σ₁₁)` → a_k, v_k; c_k = v_kᵀΣ_X1v_k; r_k = \|c_k\|/a_k | D4 |
| D5 | Predictor factor: W_p = W_out·W_in; singular values s_ℓ (R5); t_ℓ = p_tgt/s_ℓ, with p_tgt the mean target fraction of the same 1,024 draws | D5 |
| D6 | Predictor init: in/out projections `trunc_normal_(std 0.02, a = −2, b = 2)`, bias 0; 64 draws from a fresh `default_rng(0)` per cell; a gain g multiplies both maps on the init-gain smoke rows only | D6 |
| D7 | Exclusion: a mode is excluded iff its value is ≤ 1e-12 × the largest (a_k on the data side, s_ℓ on the predictor side), and every exclusion is reported | D7 |
| D8 | Aggregation: every statistic per draw first, then the mean over the 64 draws (with SD, min, max) | D8 |
| D9 | Init-time only; μ after predictor equilibration is not computed. The pipeline trigger (§13) | D9 |
| D10 | Side ablations C4 and C5 against grid-wide geometric means (§8) | D10 |
| D11 | H3b predictor-side scalar T_b per backbone (§7) | D11 |
| D12 | The EMA schedule is a frozen recipe pin and **not** a μ input | D12 |
| D13 | The anchor mask constants, the two smoke grids, the smoke-pair rule and θ\* (§6) | D13 |
| D14 | Specified from equations; upstream code as oracle only | D14 |
| D15 | Output provenance: one canonical JSON per cell; the CSV is a pure projection of them | D15, §7 |

**Determinism** (06 §6.1). The pipeline is CPU-only, float64 and single-threaded. `predict.py`
sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to `"1"` before numpy
loads, runs inside `threadpoolctl.threadpool_limits(1)`, and asserts one thread per pool. It
must be bit-identical across invocations and across `uv sync --frozen` rebuilds on this
machine. Every number it uses is read from `configs/mu/pipeline.yaml`, and where a frozen
module holds the same constant the two are asserted equal.

### 4.2 The candidate pool (03 §1b.2)

**Why a pool.** Gate 3 may swap a slot for a pre-listed alternate, using pilot timing only.
If a swap target had no prediction on file, one would have to be computed after timing was
seen, which reopens the forking paths this freeze closes. So every row that *could* run is
predicted now (05 §4.2 item 3). 37 rows: 8 primary, 1 anchor, 11 alternate, 17 smoke (7
mask-ratio settings, report-only, and 10 init-gain settings, the G2 candidates).
`predictions-v1.csv` therefore has 20 × 3 + 17 × 1 = **77** lines plus its header. The rules
R1–R9 that admitted these rows were written before any alternate's data was inspected
(03 §1b.1).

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

(The table is 03 §1b.2's, copied; "§1b.5" in it means 03 §1b.5.) Three rows are expected to
equal another row bit for bit, and `predict.py` asserts it: `sc11` = `sc35` (the same clips;
only labels differ, and μ reads no labels), `cifar100ctx85__b1` = `cifar100__b1` (identical
configuration), and `cifar100pis0002__b1` = `cifar100__b1` (gain 1 is the D6 init). Published
counts and our splits are 03 §1b.3. The smoke grids' settings are §6 below.

### 4.3 Tokenizers, masks and p_tgt (03 §1b.4; ED §2)

ED §2 pins one recipe per domain: time-series non-overlapping patches with contiguous-span
masking at ratio 0.5; audio 32×32 log-mel, patch 4, two 4×4-token blocks; tabular one token
per feature with random feature-subset masking at ratio 0.5; the anchor I-JEPA multiblock.
03 §1b.4 applies those recipes row by row (copied):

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
| `cifar100ctx20` … `ctx85` | as `cifar100` | 64 | 48 | 3,072 | multiblock, enc scale per §1b.5 | realized | ≈ 0.428 (the oracle's 0.4353–0.4365 is one 40-batch size mix seen seven times; 07 Flag 33), computed at P0 |
| `cifar100pis0002` … `pis1000` | as `cifar100` | 64 | 48 | 3,072 | multiblock, the anchor's own configuration | realized | identical to `cifar100`'s (same mask stream) |

**Which p_tgt values are exact and which are realized.** For `ts_span`, `spec_block` and
`tab_subset` the target count is fixed per draw, so p_tgt is exact (R5, R6, 03 §3.2). The
multiblock rows' p_tgt is the mean over the pinned 1,024 draws and is filed at P0. Adult's
N = 88 is the expectation from the OpenML-declared categories; the realized widths come from
the train split at prep and are recorded in its manifest.

**The time-series span length** is an executor reading that the user confirms at G1 (§16
item 4): ED §2's "mean span 4" is the geometric parameter p = 1/4, truncated to [1, 8] by
conditioning, so the realized mean is ≈ 3.11 (01 §3.2, Flag 19).

<!-- FILL AT FREEZE: the realized p_tgt of every multiblock row, from the `p_tgt` field of
prereg/mu-v1/cells/{cell_id}.json (written by `python -I -m jepa_mu.mu.predict --data-root data
--out prereg/mu-v1`, plan Task 14 Step 5): cifar100 (expected 0.42589 on the pinned stream), the
seven cifar100ctx* rows, and a statement that the ten cifar100pis* rows equal cifar100's. Also
Adult's realized N from data/manifests/adult.json. -->

### 4.4 What the pipeline writes (07 §7, D9, D13, D15)

Into `prereg/mu-v1/`, by `python -I -m jepa_mu.mu.predict --data-root data --out prereg/mu-v1`
(the directory appears atomically and is never overwritten):

- `cells/{cell_id}.json`: one canonical JSON per (pool row × backbone), `cell_id` =
  `{slug}__{backbone}`, holding every D15 field, including the per-draw factors;
- `degeneracy_report.json`: the pipeline-trigger record over the 24 primary cells (§13);
- `smoke_pair.json`: the init-gain classification, the order checks, the pair or the
  escalation, and the report-only mask-grid readout (§6);
- `OUTPUTS.sha256`: sha256 lines for all of the above and `../predictions-v1.csv`, written
  last;
- `../predictions-v1.csv`: one line per cell, 77 lines plus a header, sorted by `cell_id`,
  floats `%.12g`, JSON null as an empty field, booleans as `true`/`false`.

The CSV has **31 columns**, in this order (07 §7, Flag 37): `cell_id, dataset, backbone,
domain, role, unstable_count, unstable_count_sd, unstable_count_min, unstable_count_max,
unstable_count_eps_lo, unstable_count_eps_hi, mu_max, frac_unstable, data_side_only,
pred_side_only, pred_factor_scalar, c1_log_size, c2_spectral_slope, c3_mst_id, n_modes,
n_excluded, decoupling_residual, mu_subsample_sha256, mask_moments_sha256, frac_unstable_eq,
unstable_count_eq, mu_max_eq, pred_init_gain, theta_star_domain, h2_predicted_positive,
c3_mst_slope`. It is a pure projection of the cell JSONs: every column is a cell-file field with
the same value, and nothing is computed while writing it.

The pipeline reads only each row's `train.npz`, `mu_subsample.json` and `medprobe.json`, and
asserts that both index sets lie inside the train split. It never opens a validation or test
array (03 §0; `tests/mu/test_predict.py::test_reads_train_only` poisons them with NaN).

---

## 5. Thresholds, verbatim (05 §4.2 item 4; RQ §4)

Each hypothesis below is RQ §4's **Quantitative prediction** and **Falsification**,
copied verbatim. They are the pre-registered values. The mechanism paragraphs and the glosses
stay in RQ §4, and the glosses that bind a threshold's reading are pointed to under each
hypothesis. **The confirmatory family is exactly {H1, H2}**; H3–H5 are first-class but
secondary for multiplicity control (RQ §4; 04 §7.7). 04 §7.6 restates these thresholds as
an operational table, and that table must never drift from the text here.

### H1 — Off-domain rank transport (confirmatory)

- **Quantitative prediction.** Within-domain Spearman ρ(unstable-mode count, benefit effect
  size d) ≥ +0.5 in ≥ 2 of 3 domains, and the pooled hierarchical within-domain rank estimate
  (pre-registered estimator, experiment-design §8) > 0 with 95% bootstrap CI excluding 0.
- **Falsification.** Pooled estimate's CI includes 0, **or** domain-level ρ ≤ 0 in ≥ 2 of 3
  domains. (Secondary, not falsifying: the global cross-domain Spearman and its ≥ 0.7 gate,
  reported with a disattenuated companion estimate.)

The pooled estimator and its bootstrap are §10.6.

### H2 — Phase-boundary sign prediction (confirmatory)

- **Quantitative prediction.** Within-domain **balanced** sign accuracy ≥ 0.75 (chance 0.5),
  computed only over sign-resolvable cells (benefit CI excluding 0), in each domain with ≥ 6
  resolvable cells. Balanced-within-domain scoring is mandatory: tabular benefit is plausibly
  uniformly negative (2609.25541), and a constant "negative" guess must earn zero credit
  (review 1 §4.2).
- **Falsification.** Balanced accuracy's 95% CI includes 0.5 in ≥ 2 domains with enough
  resolvable cells; **or** < 12 of 24 cells are sign-resolvable, in which case H2 is declared
  *underpowered* (reported as such, never spun as support).

Binding readings, from the marked glosses on RQ H2:

- The sign predictor is `frac_unstable` ≥ θ\*_dom, with θ\*_dom the median `frac_unstable`
  of the domain's primary cells, frozen here (gloss of 2026-11-09, second checkpoint; §6).
- After a gate-3 tabular drop the grid has 21 cells, and the clause reads "< 12 of **21**
  cells are sign-resolvable → underpowered". Keeping the absolute 12 is an executor
  derivation that the user confirms at G1 (glosses of 2026-11-18; §16 item 2).
- If a gate-3 choice leaves a domain's prediction one-sided, how it is scored is a user
  decision at G1 (04 §7.3; §16 item 3).

### H3 — Factorization and the backbone-dependence mechanism (secondary)

- **Quantitative prediction.** (a) In the pre-registered variance decomposition of the
  benefit grid (backbone main + dataset main + interaction, seed replicates as error),
  main effects jointly account for ≥ 60% of non-seed variance. (b) The predictor-side μ
  factor's backbone ordering matches the fitted backbone main-effect ordering (exact match of
  3 ranks; chance 1/6) in ≥ 2 of 3 domains.
- **Falsification.** Interaction variance share exceeds the combined main effects (an
  interaction-dominated grid): μ then fails *for a structural reason the theory itself
  predicts* — the most informative possible negative (review 1 §4.6). Or backbone-ordering
  mismatch in ≥ 2 domains while H1 holds (μ predicts, but not through its claimed
  factorization).

μ's predictor-side ordering for (b) is the filed T_b (§7).

### H4 — The three-link mediator chain (secondary, localizing)

- **Quantitative prediction.** L1: within-domain ρ(μ, realized early-rank slope) ≥ +0.7 in
  all 3 domains — this is the theory's own validated claim transported, and should be the
  *easiest* link. Mediation: in each domain, |ρ(trajectory, d)| ≥ |ρ(μ, d)| − 0.1 (μ should
  not beat the realized dynamics it claims to summarize).
- **Falsification (localizing, not global).** L1 fails in a domain (ρ < 0.4 or CI includes
  0) → **the theory itself does not transport there** (link-1 scoping null — a result about
  2610.02344's domain of validity, publishable on its own). L1 holds and L2 fails → **early
  collapse is not the bottleneck for transplant benefit** (the mechanism-level null three
  repo-cited papers name as open). μ consistently beating the realized trajectory by > 0.1
  would contradict the mediation account itself — flagged exploratory and reported.

The trajectory summary is the centred early-rank slope over epochs 0–5 (§10.5).

### H5 — Incremental value over trivial baselines (secondary)

- **Quantitative prediction.** μ's pooled within-domain rank correlation exceeds that of
  *each* control — dataset size, spectral-decay slope, intrinsic dimension (MST estimator),
  data-side-only μ, predictor-side-only μ, and the one-epoch diagnostic — by ≥ 0.10 (paired
  bootstrap, one-sided 90% CI above 0).
- **Falsification.** Any control ties or beats μ. Specifically: one-epoch-diagnostic parity
  kills the "before any training" headline — the paper then leads with the mediator chain and
  theory scoping (decision-memo change 8 already pre-commits this reframe), and reports
  honestly that collapse diagnostics, not the a-priori theory, carry the predictive power.

The controls' exact definitions are §8.

---

## 6. H2's threshold θ\* and the smoke-pair rule (07 D13)

### 6.1 θ\*: the per-domain median, from μ alone

*Ruled by the user on 2026-11-09 at the second checkpoint (07 §8 item 12); the units were ruled
at the first checkpoint (07 §8 item 5).*

- **Units.** θ\* is a threshold on a cell's `frac_unstable`, the fraction of non-excluded
  (k, ℓ) pairs with μ > 1. A fraction is comparable across cells whose pair counts differ by
  orders of magnitude (N from tens of tabular features to 3,072 CIFAR coordinates). A raw
  count is not, and a CIFAR-unit count would decide the small-N domains in advance.
- **The rule.** θ\*_dom is the **median `frac_unstable` of the domain's primary cells**:

  | Domain | Primary datasets | Cells | Median |
  |---|---|---|---|
  | `ts` | `forda`, `elecdev`, `pendigits` | 9 | x₅ |
  | `audio` | `sc35`, `audiomnist` | 6 | (x₃ + x₄)/2, in float64 |
  | `tab` | `adult`, `helena`, `jannis` | 9 | x₅ |

  Each cell contributes its unrounded float64 64-draw mean. The pinned implementation is
  `float(np.median(np.asarray(fracs, dtype=np.float64)))`.
- **The prediction.** A cell of domain dom is predicted positive (benefit > 0) iff
  `frac_unstable >= theta_star[dom]`, on the unrounded values. Why `>=` and not `>`: a
  saturated cell has `frac_unstable` = 1.0 exactly, and if more than half a domain saturates
  the median is 1.0. A strict `>` would then predict no positive cell, which is a constant
  classifier with balanced accuracy exactly 0.5.
- **Which rows carry a prediction.** Every row of domain `ts`, `audio` or `tab`, alternates
  included, so a gate-3 swap target already has its H2 prediction on file. Rows of domain
  `anchor` carry none (JSON null).
- **Frozen here, never recomputed.** Not after G2, not after a gate-3 swap, SC choice or
  tabular drop. Recomputing after gate 3 would make θ\* depend on a later choice, a second
  forking path. A domain's grid cells therefore need not split evenly around θ\* after gate 3.
- **Outcome-blind.** The rule reads `frac_unstable` only: no benefit, accuracy, timing or
  resolvability. All 9 / 6 / 9 cells enter the median.
- **What H2 tests under this rule.** Within each domain: do the cells μ places in its upper
  half benefit, and those in its lower half not? It is a relative, within-domain sign test. It
  does not test the absolute μ = 1 boundary, which every primary cell exceeds at the D6 init.

**The filed values.**

| Domain | θ\*_dom |
|---|---|
| `ts` | <!-- FILL AT FREEZE: theta_star_domain of any ts row of prereg/predictions-v1.csv, `%.12g` --> |
| `audio` | <!-- FILL AT FREEZE: theta_star_domain of any audio row of prereg/predictions-v1.csv --> |
| `tab` | <!-- FILL AT FREEZE: theta_star_domain of any tab row of prereg/predictions-v1.csv --> |

<!-- FILL AT FREEZE: for each domain, the number of cells predicted positive and negative among
its primary cells (from h2_predicted_positive), and any exact ties at the median. -->

**Superseded, kept for the record: θ\* = 0, two stages.** 05 §4.2 item 4 still describes the
first checkpoint's rule: θ\* calibrated on the paper's tabular phase boundary (Fig. 4) plus the
smoke pair, giving θ\* = 0, recorded at gate 3 only if G2 passed. At the D6 init every primary
cell has `frac_unstable` > 0 (07 D13 proof), so that rule predicted "positive" in all 24
cells: balanced accuracy exactly 0.5 wherever H2 could be scored, a verdict fixed before any
GPU run. The user replaced it with the single-stage median rule above (07 D13, Flag 23,
Flag 29; 99 §6.4 lines 14, 20).

### 6.2 The smoke pair (G2's μ-collapse sanity check)

*Option B, ruled by the user on 2026-11-09 (07 §8 item 1).* The two G2 smoke runs on CIFAR-100
with B1 vary the **predictor init scale**, not the mask ratio. The pair no longer sets θ\*. It
checks that the code's μ separates a configuration that should collapse from one that should
not.

- **Why not the mask ratio.** On the anchor's data side max_k r_k ≥ 1 for any mask (the trace
  identity, 07 D13 proof), and B1's t_min ≥ 2.57 at the D6 init. So every draw of every
  mask-ratio setting has |U| ≥ L_valid = 96, and no zero setting can exist on that grid.
  |U| = 0 needs s_min ≥ p_tgt·r_max, which only a larger predictor init can give.
- **The init-gain grid** (pre-listed; upstream's own tabular phase-grid scales ≥ 0.02,
  `MASTER_SCALES`): the anchor's data side exactly, and the D6 draws times g on both maps.

  | Slug | Gain g | Nominal std 0.02·g |
  |---|---|---|
  | `cifar100pis0002` | 1 | 0.02 (the D6 init) |
  | `cifar100pis0005` | 2.5 | 0.05 |
  | `cifar100pis0010` | 5 | 0.1 |
  | `cifar100pis0020` | 10 | 0.2 |
  | `cifar100pis0050` | 25 | 0.5 |
  | `cifar100pis0080` | 40 | 0.8 |
  | `cifar100pis0100` | 50 | 1.0 |
  | `cifar100pis0200` | 100 | 2.0 |
  | `cifar100pis0500` | 250 | 5.0 |
  | `cifar100pis1000` | 500 | 10.0 |

  The gain is the pinned value (all ten are exact binary floats); the std is a label.
- **Classification**, from each setting's filed per-draw counts: **zero** iff
  `unstable_count_max` == 0 (|U| = 0 in all 64 draws); **positive** iff
  `unstable_count_min` ≥ 1; **mixed** otherwise (filed, never selected).
- **Selection (Case 1).** `-mulo` = the zero setting with the **smallest** g; `-muhi` = the
  positive setting with the **largest** g. The ten gains are distinct, so no tie can occur.
- **Order checks**, asserted before the pair is written. Each holds for any data, so a
  failure means a bug: (1) g = 1 is positive; (2) every setting above `-mulo`'s g is zero and
  every setting below `-muhi`'s g is positive; (3) at most one setting lies strictly between
  the two, and it is mixed; (4) mean `mu_max` is strictly decreasing in g; (5) the ten rows
  have bit-identical `r_modes` and `p_tgt`.
- **Escalation at P0, before any GPU time.** If no setting is zero, or an order check fails,
  no pair is selected: `smoke_pair.json` records `"pair": null` and the reason
  (`"no_zero_setting"` or `"order_check_failed:<n>"`), the ledger gets an entry, and the user
  decides before any GPU run. The rule is not loosened afterwards, and the grid is not
  extended after r_max has been seen.
- **What G2 then reads** (05 P1): the `-muhi` run shows rank growth and the `-mulo` run
  collapse-side behaviour in the mediator logs. Caveats recorded in 07 D13: the predictor
  re-equilibrates during training (I.8), so collapse is not guaranteed even at |U| = 0; the
  init-time quantity is null on images (K.2); and each smoke run logs its own step-0 |U| from
  its one torch draw, and is never re-seeded on it.

**The mask-ratio grid (report-only).** Seven `enc_mask_scale` settings, context ratios 0.2,
0.3, 0.4, 0.5, 0.6, 0.7 and 0.85 (= the anchor), each with a full μ record and a replicate
mask stream `rng(12346)`. Its separation readout is filed in `smoke_pair.json`, and it never
selects a pair and never enters θ\*.

**The filed pair.**

<!-- FILL AT FREEZE: from prereg/mu-v1/smoke_pair.json: r_max; the class of each of the ten
settings; `pair` ({mulo, muhi, mulo_gain, muhi_gain}) or null with `escalation`; and the
mask_grid_readout's `separated`. Cross-check the pair against 07 D13's data-free table "The pair
as a function of r_max" and state whether they agree (they can differ only within about 2.5% of
a band edge). -->

---

## 7. Predictions (05 §4.2 item 3)

**What is filed.** `prereg/predictions-v1.csv`, one line per (pool row × backbone), produced
by the frozen pipeline on CPU from train splits only (§4.4). Every row of §4.2 is filed,
including every alternate and both smoke grids, so no later swap can require a μ computation.
The primary statistic is `unstable_count`. `mu_max` and `frac_unstable` are the pre-listed
secondaries, reported and never promoted. Every other μ column is a control (§8), an audit or
a report-only readout.

**Its hash.**

<!-- FILL AT FREEZE: `sha256sum prereg/predictions-v1.csv`, after `uv run python -I -m
jepa_mu.mu.predict --data-root data --out prereg/mu-v1` (plan Task 14 Step 5) and `uv run python
-I -m jepa_mu.mu.verify` exits 0. The same hash must appear in prereg/mu-v1/OUTPUTS.sha256 and
in the manifest (§19). -->

**Its contents, inlined.**

<!-- FILL AT FREEZE: the full contents of prereg/predictions-v1.csv (`cat
prereg/predictions-v1.csv`), 78 lines (header + 77) × 31 columns, inside a ```csv fenced block,
byte for byte. -->

**The distribution of the primary statistic over the 24 primary cells** (plan Task 14
Step 7 requires that it be reported before the freeze).

<!-- FILL AT FREEZE: from prereg/mu-v1/degeneracy_report.json and the 24 primary rows of the
CSV: per domain, unstable_count and frac_unstable of each cell (min, median, max); n_saturated
and n_zero; trigger_fires; n_distinct of unstable_count, frac_unstable and mu_max; and the
frac_unstable_range and frac_unstable_eq_range. State plainly whether the count measures
dimensions rather than stability in any domain (frac_unstable ≥ 0.99; D9 scope risk 2). -->

**H3b's predictor-side ordering** (07 D11). T_b is the geometric mean of t_ℓ = 0.5/s_ℓ over
the non-excluded modes and the 64 D6 draws, filed as `pred_factor_scalar`. The data-free value
from 07 Appendix A.1 is T_B1 = 8.88, T_B2 = 27.1, T_B3 = 13.4, so the predicted ordering is
**B2 > B3 > B1**.

<!-- FILL AT FREEZE: the filed pred_factor_scalar for b1, b2 and b3 (any grid row of each
backbone in prereg/predictions-v1.csv), and confirmation that the filed ordering is B2 > B3 > B1
or, if it is not, the filed ordering, which is the one H3b uses. -->

---

## 8. Controls: the H5 trivial baselines (05 §4.2 item 5; 04 §6)

**Why they freeze with the predictions.** C1–C5 are CPU quantities. Filed now, none of them
can be re-tuned after the outcomes are visible. C6 needs one epoch of training, so its
*definition* is frozen here and its values come from the training logs.

| # | Control | Exact definition (04 §6) | Filed as |
|---|---|---|---|
| C1 | Dataset size | log₁₀(n_train), the train-split sample count | `c1_log_size` |
| C2 | Spectral-decay slope | OLS slope of log λᵢ on log i over ranks i = 1…min(64, #nonzero), #nonzero = #{λᵢ > 10⁻¹²·λ_max} (strict), on **`lam_centred`**: the eigenvalues of the centred (not standardized) covariance of the same flattened raw-token subsample μ used. Centred so that the mean's rank-one term does not dominate λ₁ (07 §8 item 9) | `c2_spectral_slope` |
| C3 | Intrinsic dimension | MST estimator of arXiv:2606.03338 on the raw tokenized 2,048-sample medprobe set, quoted verbatim in 04 §6.1 with every free choice pinned (P1–P13). The log-log slope m is filed always; d = 1/(1 − m) only when m < 1. **H5 ranks C3 by m** | `c3_mst_slope`, `c3_mst_id` (empty when m ≥ 1) |
| C4 | Data-side-only μ | #{k : r_k·t̄ > 1}, with t̄ the geometric mean of t over all valid predictor modes, all 64 draws, all three backbones and the 24 grid cells; one number per dataset | `data_side_only` |
| C5 | Predictor-side-only μ | the mean over draws of #{ℓ : r̄·t_ℓ > 1}, with r̄ the geometric mean of r over the valid data modes of the 24 grid cells; per backbone and p_tgt | `pred_side_only` |
| C6 | One-epoch diagnostic | OLS slope of centred RankMe over the epoch-0→1 snapshots (0, ¼, ½, ¾, 1) per pretraining run; per-cell value = mean over the cell's 3 pretrain seeds | from training logs (§10.5) |

**C3's pinned choices, in brief** (04 §6.1, Flag 11). Repeated rows count once (P1);
n_min = Δ = 128, sizes {128k ≤ N} with the endpoint N included (P2–P4); **R = 8** subsamples
per size n < N and the full set once at n = N, the one deliberate deviation from the paper's
Algorithm 1 (P5); a fresh `default_rng(0)` per call in a pinned draw order (P6); `pdist`
distances and an explicit sparse MST graph (P7–P8); OLS of the per-size mean of ln L on ln n
(P10); m always, d only when m < 1 (P11–P12). Why rank by m: 1/(1 − m) is strictly increasing
on m < 1, so the ranks agree wherever d exists, and m stays defined where d does not. Why
R = 8: with one draw per size C3's seed noise reaches a CV of 16% at high d, and a control
weakened by its own noise would be a strawman; averaging makes it as strong as reasonably
possible, which is conservative against our own hypothesis.

**C4 and C5's evaluation order** (07 D10). Each geometric mean is exp(mean(log v)) over the
grid cells concatenated in sorted `cell_id` order, values in (draw, mode) row-major order.
The anchor and every non-grid row are excluded from both means and take their backbone's grid
values. Each non-grid row still gets C4, C5 and T_b.

**The H5 test** (04 §7.5). For each control, ρ_pooled(control) is computed by H1's estimator
(§10.6). A **paired** cluster bootstrap evaluates μ and the control on the same resampled
datasets and seeds, giving Δρ = ρ_pooled(μ) − ρ_pooled(control). A control is beaten only if
the point estimate Δρ ≥ 0.10 **and** the one-sided 90% CI lies entirely above 0. H5 passes
only if μ beats every control. Dataset-level controls tie across a dataset's three backbones;
ties take average ranks.

---

## 9. Recipe parametrization (05 §4.2 item 6; 01 §4; `configs/backbones/*.yaml`)

The predictor dims and the init distribution are μ's predictor-side inputs (07 D5–D6). The
depths, the trunk and the EMA schedule are frozen recipe pins that do not enter μ (07 D5,
D12). All of them are in the hashed YAML, so the filed prediction and the trained network
cannot disagree about the recipe.

| | B1 (Transformer) | B2 (conv/TCN) | B3 (MLP-Mixer) |
|---|---|---|---|
| `d_fam` (trunk width = probe feature dim) | 192 | 128 | 256 |
| Trunk | pre-norm ViT, depth 12, heads 3, MLP ratio 4, GELU, final LayerNorm | width 128, 4 stages × 3 residual blocks, GroupNorm(8); 2D kernel 3; 1D kernel 9, dilations TS (1, 2, 4, 8), tabular (1, 1, 2, 2) | depth 8, token MLP hidden 128, channel MLP hidden 1,024, final LayerNorm |
| Predictor (`pred_dim`, depth, heads, MLP ratio) | 96, 6, 3, 4 | 128, 3, 4, 4 | 256, 2, 8, 4 |
| Predictor final LayerNorm before the output projection | yes | yes | yes |
| `init.pred_proj` (μ input) | `trunc_normal_(std 0.02, a = −2, b = 2)`, bias 0 | same | same |
| `init.tables` (positional, channel, mask vector, mask query) | `trunc_normal_(std 0.02, a = −2, b = 2)` | same | same |
| Every other module | torch default init | same | same |
| EMA (not a μ input, D12) | m₀ = 0.996 → 1.0, linear over the epoch cap's step count | same | same |

Notes:

- The predictor dims and depths are binding; ED §3's approximate predictor parameter counts
  did not match them and were corrected (01 Flag 1).
- The bounds a = −2, b = 2 are absolute, 100 SD at std 0.02, so they never bind (07 §2.4).
- The init-gain grid for the two smoke runs is §6.2.
- Built parameter counts for the 64-token cell: B1 6,075,072, B2 4,199,168, B3 6,103,296,
  all far below the 30 M ceiling of `research/constraints.md` (01 §8, Flag 21).
- `prereg/recipes-v1.csv`, written by `param_report.py`, has one row per (dataset ×
  backbone) with `embed_params`, `trunk_params`, `predictor_params` and `total_params`. It has
  no Arm-S head column, because the head is not part of the JEPA recipe and depends only on the
  class count (01 §8, Flag 21).

<!-- FILL AT FREEZE: `sha256sum prereg/recipes-v1.csv`, after `uv run python -m
jepa_mu.models.param_report --out prereg/recipes-v1.csv` (plan Task 14 Step 6); and the sha256 of
each of configs/backbones/b1.yaml, b2.yaml and b3.yaml, copied from the manifest (§19). -->

---

## 10. Measurement protocol (05 §4.2 item 7; 04 §1–§5, §7)

These are the instruments H1–H5 are scored on. They freeze with the thresholds, because an
instrument chosen after the outcomes could move them.

### 10.1 The fixed layer (04 §1)

Every endpoint and every mediator reads the encoder's **terminal feature map**: the output of
the final encoder block, after the encoder's final normalization, **mean-pooled** over the
token or position axis (B1: final block after the final LayerNorm, mean over tokens; B2: last
stage, global average pool; B3: final block, mean over tokens). The attentive probe reads the
same layer un-pooled. There is no layer search and no pooling search, in any arm. Why: a
validation-selected layer can reverse readings (arXiv:2610.32067), and the quantity under
study is a contrast at the same layer of the same architecture, so the layer's suboptimality
largely cancels. Features are extracted once per retained checkpoint, in eval mode, float32,
cached, and every endpoint reads the same bytes.

### 10.2 Primary endpoint: frozen linear probe (04 §2)

| Component | Pin |
|---|---|
| Probe | `BatchNorm1d(d, affine=False)` → `Linear(d, C)`; no dropout, no hidden layer |
| Input | cached mean-pooled terminal features (§10.1), train split |
| Optimizer | AdamW, weight decay 0, cosine decay to 0, 100 epochs, batch 1024 |
| LR | from the symmetric grid **{3e-4, 1e-3, 3e-3}**, chosen by validation accuracy, independently per (cell, arm, training seed); the same grid and rule everywhere |
| Loss, endpoint | cross-entropy; **top-1 test accuracy**, evaluated once, at the end |
| Probe seeds | 3 per training run (probe init and data order); per-run endpoint = mean over probe seeds |
| Checkpoint | primary: the **plateau-stopped** checkpoint; sensitivity: the capped-horizon checkpoint, same protocol, reported as a re-read |

Why a 3-point grid is not tuning: the optimal probe LR shifts with the pretraining setup
(arXiv:2501.18452), so one global LR would favour whichever arm it suits. A grid chosen on
validation is a symmetric, deterministic rule applied identically to every arm.

### 10.3 Secondary endpoints and audits (04 §3)

- **kNN.** Cosine similarity on L2-normalized features; gallery = train, queries = test;
  k ∈ {10, 20, 200}; similarity-weighted vote at temperature 0.07. Used for ranks only.
- **Attentive-probe delta.** One cross-attention block, 4 learned queries, 4 heads, width =
  encoder dim, then a linear classifier, trained with §10.2's recipe; on the seed-0 primary
  checkpoint of every cell, 3 probe seeds; reported as the domain mean of (attentive − linear)
  test accuracy, with its parameter count. Context only; never an input to H1–H5.
- **Arm R floor.** A random-init encoder, 3 init seeds, the same probe protocol, reported per
  cell.
- **Retrieval-bits audit** (every pretraining run's primary checkpoint). The cell's 2,048-sample
  medprobe set is embedded twice under two independent masks from the cell's pinned mask
  distribution, **mask seeds 1001 and 1002**, mean-pooled and L2-normalized. Each view-1
  embedding ranks all view-2 embeddings by cosine; top-1 and MRR are recorded. The null is
  1,000 random permutations of the correspondence. A cell is **flagged degenerate** iff its MRR
  is below the null's 99.9th percentile. A flagged cell is **never excluded**: a collapsed
  representation is what low μ predicts, and excluding it would amputate the prediction's
  range. The flag is for interpretation only.

### 10.4 The benefit metric (04 §4)

- acc(r) = the mean over its 3 probe seeds of run r's top-1 test accuracy.
- Δ_cell = mean over the 3 Arm P seeds of acc − mean over the 5 Arm S seeds of acc
  (percentage points). No seed is ever dropped.
- d_cell = Δ_cell / s_pooled, with
  s_pooled = sqrt(((n_P − 1)·s_P² + (n_S − 1)·s_S²) / (n_P + n_S − 2)), n_P = 3, n_S = 5.
  A Hedges-corrected d is reported as a sensitivity column.
- CI: a two-stage cluster bootstrap, B = 10,000 (resample training seeds per arm, then each
  resampled run's probe seeds), percentile 95% CIs for Δ and d.
- A cell is **sign-resolvable** iff the 95% CI of Δ excludes 0.

### 10.5 Mediator instruments (04 §5)

- **Snapshots.** The fixed 2,048-sample medprobe set (03 §5.3: a fixed subset of the train
  split drawn with `rng(0)`, indices hashed; the whole train split for the four alternates with
  fewer than 2,048 train samples), embedded by the online encoder (eval mode, terminal layer,
  mean-pooled, float32): at step 0, **every ¼ epoch for epochs 1–5**, every 5 epochs after
  that, and at the plateau checkpoint. Snapshots are appended to the run's log and never
  recomputed.
- **Effective rank.** RankMe (arXiv:2210.02885), uncentred and centred; both are logged, and
  H4's trajectory summary uses the **centred** one. No analysis treats higher rank as better
  per se.
- **Realized unstable-mode count.** #{i : s_i(t) > κ·s_i(0)} on the centred spectrum, with
  **κ = 1** at **t = the end of epoch 5**. Pre-listed secondaries κ = 2 and t = epoch 2 are
  reported and never promoted.
- **Early-rank slope (H4's L1 quantity).** The OLS slope of centred RankMe over all snapshots
  in **epochs 0–5**, per run; per-cell value = the mean over the cell's 3 pretrain seeds.
- **One-epoch diagnostic (C6).** The OLS slope of centred RankMe over the epoch 0 → 1
  snapshots (0, ¼, ½, ¾, 1), per run; per-cell value = the mean over 3 pretrain seeds.
- **H4's links.** L1 = within-domain Spearman(μ unstable-mode count, early-rank slope);
  L2 = within-domain Spearman(early-rank slope, d); L3 is H1. The mediation inequality uses
  the early-rank slope.

### 10.6 Statistical analysis plan (04 §7)

- **Cells.** 24 = 3 backbones × 8 datasets: TS 9, audio 6, tabular 9. After a gate-3 tabular
  drop, 21: TS 9, audio 6, tabular 6, and every per-domain statistic runs on its domain's
  actual cells. Spearman ties take average ranks. Between-cell inference resamples datasets
  as clusters (a dataset's three backbone cells together); within-cell inference resamples
  training seeds, with probe seeds nested. B = 10,000, except B = 2,000 for H3.
- **H1.** ρ_dom = Spearman(μ unstable-mode count, d) per domain.
  ρ_pooled = (9·ρ_TS + 6·ρ_AU + 9·ρ_TAB)/24, or (9·ρ_TS + 6·ρ_AU + 6·ρ_TAB)/21 after a drop.
  Its CI comes from a nested cluster bootstrap (datasets within domain, training seeds within
  cell), percentile 95%.
- **H1 leverage diagnostic (report-only).** Each ρ_dom is also reported as its
  leave-one-dataset-out range (min and max over dropping each dataset's backbone triplet). It
  never enters a pass/fail decision; it makes a leverage-driven correlation visible.
- **The global gate (secondary, demoted).** The global Spearman over all cells, reported with
  a disattenuated companion ρ_obs/√R̂. R̂ comes from the 30 pinned disjoint seed splits (3 P
  splits 1-vs-2 × 10 S splits 2-vs-3), the mean of their split-grid Spearman correlations,
  Spearman–Brown-corrected (R̂ = 2r̄/(1 + r̄)).
- **H2.** Per domain, over sign-resolvable cells only: balanced accuracy ½·(TPR + TNR) with
  "benefit > 0" as the positive class and the §6.1 predictor. **Edge rule:** a domain whose
  resolvable cells are all one sign is excluded and reported as such. CI: a stratified
  bootstrap over resolvable cells (positives and negatives resampled separately), 95%
  percentile.
- **H3.** Model d_bc = m + α_b + β_c + γ_bc + ε_bc, with each cell's bootstrap variance as the
  known error stratum; method-of-moments two-way decomposition with negative components
  truncated at 0; shares of the non-seed variance; full-pipeline bootstrap, B = 2,000. H3b
  refits per domain and compares the rank order of α̂_b with T_b's (§7).
- **H4 and H5.** As §10.5 and §8.
- **Multiplicity.** The confirmatory family is exactly {H1, H2}, and both results are stated
  pass or fail in the abstract. Decisions are threshold-based, so no alpha spending is applied;
  the protection is this freeze plus fixed decision rules. Anything not enumerated in 04 is
  exploratory and labelled so.

---

## 11. The SpeechCommands variant: the timing-only selection rule (03 §6)

**The problem it solves.** The audio tokenizer must be "pilot-fixed", but μ, which depends on
the tokenizer, freezes here, before the pilot. The resolution: the pilot never chooses *how*
to tokenize. It chooses, by a rule that reads wall-clock measurements only, among candidates
that are all enumerated, μ-scored and filed here.

| Candidate | Definition | Planning cost (replaced by the pilot measurement) |
|---|---|---|
| SC-A (`sc35`, default) | full SC train split (84,843 clips), 32×32, patch 4 | ~3.7 h/run |
| SC-B (`sc35b`) | same tokenization; stratified 50% train subsample, `rng(0)` | ~1.9 h/run |
| SC-C (`sc35c`) | same tokenization; stratified 25% train subsample, `rng(0)` | ~1.0 h/run |

**The measurement (P1, gate 2).** One B1 pretrain run on SC-A, ≤ 30 epochs, measuring
steady-state seconds per epoch after warm-up, and peak VRAM. Projected full-run cost = the
80-epoch cap × the measured s/epoch + probe overhead; subsample candidates scale by their
sample fraction.

**The frozen selection rule, verbatim from 03 §6** (gate-1 text, applied verbatim at gate 3):

> **The frozen selection rule (gate-1 text, applied verbatim at gate 3):** choose the first
> candidate in the order A → B → C whose projected P4 block (9 pretrain runs + 15 scratch
> runs) keeps the **re-budgeted whole-grid total ≤ 180 GPU-h** (decision-memo change 1). If
> none does, the **pilot-budget trigger** fires and the project switches to the fallback per
> decision-memo §5 — that outcome is also pre-registered, not a judgment call.

**Its pre-freeze amendment, verbatim from 03 §6:**

> *Amended before the freeze by the user's degradation rule (2026-11-09, second checkpoint;
> the test and the order decided by the user on 2026-11-18; `05-experiments.md` G3;
> `07-mu-estimator.md` §8 item 13).* Two phrases of the rule above change meaning, and the
> A → B → C order does not change:
>
> - "keeps the re-budgeted whole-grid total ≤ 180 GPU-h" is 05 G3's **two-threshold test**:
>   (i) the training matrix (experiment-design §6 rows 1–14) ≤ 180 h **and** (ii) the
>   all-in projection (the matrix plus the LR sweeps and the fixed-horizon continuations)
>   ≤ 240 h. This supersedes fix round 1's reading, in which the all-in projection was
>   held to ≤ 180 h;
> - "if none does" now hands over to the next level of the degradation rule instead of
>   firing the trigger. The A → B → C search runs at L0 (3 tabular slots), then at L1 (one
>   tabular slot dropped), then at L2 (also the 2-point LR sweep). The pilot-budget trigger
>   fires only if no level has an SC candidate that passes both tests.
>
> The selection still reads timing only. SpeechCommands shrinks first: the rule nests SC
> inside each level, so SC is subsampled before a tabular slot is dropped. The user approved
> that order on 2026-11-18 (05 G3 says why).

**Why subsampling and not re-tokenizing.** Shrinking the sample count leaves the tokenizer,
and therefore the meaning of the μ prediction, unchanged; only estimation noise grows.
AudioMNIST always runs in full.

**The gate-3 record** (amendment 1): the chosen candidate, the measured s/epoch, the
projected block cost, the re-budgeted grid total, and the already-filed μ values of the chosen
candidate, marked as *the* audio predictions. After gate 3, re-tokenizing or re-subsampling
is prohibited, and any violation is a deviation reported in the paper.

---

## 12. Swap rules

### 12.1 The AudioMNIST licence-contingent swap rule (05 §4.2 item 8; 03 §2.2, Flags 6 and 35)

**The rule.** The licence is recorded at download. If it proves research-restrictive, AU-2
(`audiomnist`) is swapped for a pre-listed alternate under the standard logged-deviation
procedure. 03 Flag 6 named the candidates: SpokenArabicDigits as the nearest audio-adjacent
UEA option, or the SC 12-class view with its same-source caveat. The rule is written here so
that the swap could never look ad hoc.

**The recorded licence.** At download on 2026-11-18 the licence was **MIT**: the `LICENSE`
file of the fetched repository, © 2018 soerenab (03 Flag 35). MIT is not research-restrictive,
so **the swap rule does not trigger**. The dataset manifest records the licence file, its
sha256 and the source commit. The user confirms this at G1 (§16 item 5).

<!-- FILL AT FREEZE: the AudioMNIST source URL, the pinned commit hash, and the sha256 of its
LICENSE file, from data/manifests/audiomnist.json. -->

**A tension between two rules, recorded and not resolved.** Flag 6's candidates conflict with
03 §1b.2's later analysis of audio replacements, which concludes that every audio replacement
is ill-posed. `sc11` is a view of SpeechCommands, so it would give the domain two views of one
dataset, and `spokenarabicdigits` is a time-series row. Under §1b.2, losing an audio dataset
leaves the domain with one dataset and fires the pilot-budget trigger. Because the licence is
MIT, neither rule applies.

### 12.2 The alternates swap rule (03 §1b.2; 05 G2, G3)

*Fix round 2, 2026-11-18: an executor pin, confirmed by the user at G1 (§16 item 1).*

- **The replacement order.** The row order of §4.2 is the replacement order within a domain.
  A primary is replaced only in the two cases below, and only by the next alternate of its
  domain, in that order, that is not itself excluded.
- **A download or parse failure** (gate 2). This applies in every domain, but audio has no
  eligible replacement: `sc35b` and `sc35c` may be chosen only by §11's rule; `sc11` shares
  `sc35`'s clips, so a failure of `sc35` takes it down too; and `audiomnist` has no alternate of
  its own. An audio failure therefore leaves one audio dataset, which breaks "≥ 2 datasets per
  domain", and the pilot-budget trigger fires (DM §5 trigger 2).
- **The TAB ID rule** (gate 3, tabular rows only). The three tabular primaries (`adult`,
  `helena`, `jannis`) stand unless one is **infeasible**: the gate-3 budget test fails even
  in the cheapest grid that can contain it (L2-C, with that slot and the cheapest other
  tabular primary). Its replacement is `higgs`, then `aloi`, each with its own P1-style timing
  run (b1, `jepa`, seed 0, ≤ 30 epochs, charged to the reserve). An alternate that is itself
  infeasible, or exceeds the VRAM envelope (01 §7), is skipped. If none remains, the primary
  is dropped, and that drop counts as the degradation rule's L1 drop. If fewer than two
  feasible tabular rows remain, the pilot-budget trigger fires.
- **Every swap is an amendment** (§2) and is logged as a deviation, as ED §1 requires. Every
  row the rule can select already has its μ, its controls and its H2 prediction filed here,
  and its θ\* is the frozen value of its domain (§6.1).

**The degradation rule** that the budget test feeds (05 G3; user decisions of 2026-11-18,
ledger Entry 3). G3 passes iff (i) the projected training matrix ≤ 180 h **and** (ii) the
all-in projection ≤ 240 h. Otherwise the levels are walked in order, with SC nested inside
each: L0-A, L0-B, L0-C (3 tabular slots), then L1-A … L1-C (the costliest tabular slot
dropped; ties by byte order), then L2-A … L2-C (also the 2-point LR sweep {3e-4, 1e-3}). The
rule reads pilot timing only, and its outcome is frozen at gate 3 as part of amendment 1.

---

## 13. The scope risk of the init-time μ, and the pipeline trigger (07 D9)

**The rule.** μ is evaluated **at initialisation**: the predictor side comes from the D6
draws, and the data side does not depend on time. μ after predictor equilibration is not
pre-registered and not computed, because the binding question says "computed on CPU before
any training" and an equilibrated μ would need training.

**The scope risk, stated and not resolved.** Three facts constrain what the init-time μ can
claim:

1. **The paper does not claim the init-time μ for images.** "the initialisation-time
   quantity is null on images" (arXiv:2610.02344, K.2). The paper measures the image mediator
   after predictor equilibration, not at initialisation (§7 of the paper). Our CIFAR anchor
   and the G2 smoke test therefore rest on a quantity the paper does not validate for images.
2. **Our narrow predictors at std 0.02 put the count near saturation at init for flat
   spectra.** t_min = p_tgt/s_max is ≈ 3.2 (B1), 3.9 (B2) and 1.9 (B3) at p_tgt = 0.5, so
   every data mode with r_k ≳ 0.26–0.52 is unstable against every predictor mode. Upstream's
   ViT-S/4 predictor at its p_tgt = 0.15 has t_min < 1. On synthetic spectra the count is
   saturated or within 0.0015 of it for λᵢ ∝ i^-0.5, near-saturated (≥ 0.765) for i^-1, and
   well inside (0.06–0.99) for i^-2 (07 Appendix A). Near saturation the count is essentially
   n_valid_data · L_valid: it then measures **dimensions** (the data's mode count times the
   predictor width), not stability, and would rank cells by N and d_pred.
3. **The paper's equilibrium predictor scale is O(1)** (I.8: λ_max(W_pᵀW_p) ≈ 0.8–1.1),
   about 12× (B3) to 65× (B2) our init s_max². A post-equilibration μ would be far less
   saturated.

The I.8 readout (`*_eq` columns) shows how much of each count is the init scale: it rescales
each draw's s to s_max = 1. It is report-only and never enters the trigger, the smoke pair,
θ\* or any hypothesis test.

**The pipeline trigger** (DM §5 trigger 3, as ruled by the user on 2026-11-09; 07 §8 item 2).

- A primary cell is **saturated** iff its `frac_unstable` ≥ 0.99, on the unrounded float64
  64-draw mean.
- A primary cell is **zero** iff its `unstable_count` == 0, which happens iff every draw's
  count is 0.
- The trigger **fires iff all 24 primary cells are saturated, or all 24 are zero.** Nothing
  else fires it: not 23 of 24, and not a grid split between saturated and zero cells.
- G1 reads `trigger_fires` in `prereg/mu-v1/degeneracy_report.json`. If it is true, P0 stops,
  the ledger gets a trigger record, and the switch to the fallback question is the user's call
  (plan Task 14 Step 7). Either way, the distribution of counts is reported before the freeze
  (§7).
- At the D6 init the zero branch is unreachable (every primary cell has |U| ≥ L_valid in
  every draw), and the saturation branch is reachable: 58 of 07 Appendix A's 108 synthetic
  cells are at `frac_unstable` ≥ 0.99.

<!-- FILL AT FREEZE: trigger_fires, n_saturated, n_zero and saturated_cells from
prereg/mu-v1/degeneracy_report.json; and, if any domain has saturated cells, which ones (scope
risk 2 then applies to them). -->

---

## 14. Environment

- **Machine.** One laptop; the μ pipeline runs on its CPU only. The GPU (RTX 3050, 4 GB) is
  not used by anything this document freezes.
- **Python** 3.12.12 (`requires-python = "==3.12.*"`), in the project's `uv` virtual
  environment, built with `uv sync --frozen`.
- **The libraries the μ pipeline imports** (versions as locked and as reported by the
  interpreter on 2026-11-18): numpy 2.3.5, scipy 1.17.1, pyyaml 6.0.3, threadpoolctl 3.8.0.
  threadpoolctl reports one BLAS, OpenBLAS 0.3.30, which `predict.py` limits to one thread. No
  file of the frozen closure imports torch (checked on 2026-11-18), so no GPU library is on
  μ's numerical path (06 §6.1).
- **Everything else** in the environment (torch 2.15.0+cu132, torchaudio, torchvision,
  scikit-learn, aeon, pandas and the rest) is pinned by `uv.lock` and used by the data loaders
  and the training code, not by μ.
- **The scope of the determinism claim** (06 §6.1): bit-identical across invocations and
  across `uv sync --frozen` rebuilds **on this machine**. Another BLAS build or CPU may differ
  in the last bits.

<!-- FILL AT FREEZE: `sha256sum uv.lock` at the freeze commit; `uv run --frozen python -I -c
"import sys, numpy, scipy; print(sys.version, numpy.__version__, scipy.__version__)"` output;
the OS and CPU model (`uname -srm`, `lscpu | grep 'Model name'`). If any version differs from
the list above, the list is corrected and the difference logged in §15. -->

---

## 15. Pre-freeze deviations log

**What belongs here.** Every place where the frozen pipeline, its inputs or its rules differ
from what a binding file, a spec or the plan said earlier, and every rule a user decision
changed before the freeze. Each entry gives a one-line reason and a pointer to the full
record. None of these was made after a μ value on real data was seen, except where an entry
says so; part C exists for exactly that case.

### A. Found while implementing the data layer and the μ core (before P0)

| # | What changed | Why (one line) | Record | Effect on filed μ |
|---|---|---|---|---|
| A1 | The anchor's p_tgt: the specs quoted the oracle's ≈ 0.4353. The exact expectation is **0.428373**, and P0 files the pinned 1,024-draw stream's **0.42589** | The Task 5 review derived it analytically; the oracle's 40-batch estimate was +1.4 SD high | 07 Flag 33; 03 Flag 36; 99 §6.5 line 12 | Quoted numbers only; p_tgt stays "realized, computed at P0". 07 D13's band edges move 1.6–2.2% |
| A2 | The time-series span length: "mean span 4" is Geometric(p = 1/4) truncated to [1, 8] **by conditioning**; realized mean ≈ 3.11 | The binding text was ambiguous; the controller's reading of Task 5's flag | 01 §3.2, Flag 19; ED §2 gloss; 99 §6.5 line 11 | Defines every TS row's mask; for user confirmation (§16 item 4) |
| A3 | CIFAR-100 and SpeechCommands are downloaded by stdlib `fetch_url` + `tarfile`, not by torchvision or the `SPEECHCOMMANDS` class | Resumable downloads on a slow link; the bytes are the same, against pinned sha256s | 03 Flag 29; 06 Flag 10; 99 §6.5 line 2 | None: same bytes |
| A4 | ALOI's target is re-read from the cached ARFF and cross-checked against sklearn's `y` | sklearn 1.9.1 leaves class-0 targets uninitialised on the sparse ARFF path | 03 §2.3, Flag 28; 99 §6.5 line 1 | None: labels only, and μ reads no labels |
| A5 | R6: tabular category codes follow the **declared** OpenML order, not pandas' sorted observed order | The observed order depends on which rows are present, so it could renumber a μ input | 03 R6, Flag 30; 99 §6.5 line 3 | Fixes Adult's one-hot slot assignment; fixed before any manifest was committed |
| A6 | The raw-hash scope for OpenML rows: the decompressed ARFF plus a canonical projection of the data-defining metadata; qualities excluded | Publisher-editable metadata must not force an alternate-slot event on a fresh checkout | 03 Flag 31; 06 Flag 11; 99 §6.5 line 4 | None: integrity-check scope only |
| A7 | The time-series fetch path: Zenodo record → `fetch_url` → size and md5 → parse both splits; aeon parses only | aeon 1.6.0's downloader truncated 5 of 9 datasets without an error | 03 Flag 33; 06 Flag 12; 99 §6.5 line 7 | None on correct bytes; prevented truncated inputs |
| A8 | MelbournePedestrian's two ragged test series are NaN-padded and filled by R4a; the z-norm is pinned as (x − mean)/(std + 1e-8), ddof 0 | Found at the first fetch; the controller's rulings | 03 R4a step 5, Flag 34; 99 §6.5 line 8 | None: test rows only; the z-norm pin is a μ input fixed before P0 |
| A9 | Tabular token order: numeric columns, then categorical, each in manifest order | 01's "dataset-manifest column order" needed an exact reading | 01 Flag 18; 99 §6.5 line 6 | None: μ is invariant to a consistent token permutation |
| A10 | C3: the estimator is quoted from arXiv:2606.03338 with every free choice pinned (P1–P13); **R = 8** subsamples per size (the one deviation from Algorithm 1); **m filed always, d only when m < 1; H5 ranks C3 by m**; the CSV gains its 31st column `c3_mst_slope` | Outliers give m ≥ 1 seed-dependently, so raising there was wrong; one draw per size left a seed CV up to 16% | 04 §6.1, §7.5, Flag 11; 07 Flag 37; 99 §6.5 line 13 | Control values only; no μ value |
| A11 | The frozen set is the **computed import closure** (§3), not "`mu/` plus the tokenizer and mask files" | `models/recipes.py` turns the hashed YAML into μ's d_fam, pred_dim and std | 01 §6.6 item 7, Flag 24; 05 §4.2 item 1 | None on values; the hashed set grows, and plan Task 15 Step 3's hand list is superseded (§19) |
| A12 | Recipe pins outside μ: learned tables `trunc_normal_(0.02, ±2)`; a channel embedding for every multichannel TS row; the tabular per-token Linear keeps its bias; built parameter counts; `recipes-v1.csv` has no Arm-S head column | Executor pins and controller rulings after Task 10 | 01 §4.2, Flags 20–22; 02 §1.8 | None: μ reads only `init.pred_proj` |
| A13 | The predictor dims and depths are binding; ED §3's approximate predictor parameter counts were wrong | The counts did not match the stated depth and dim | 01 Flag 1 | Defines μ's predictor side as stated |
| A14 | The GPU benchmark's network differed from the pinned B1 (ReLU, no final LayerNorm) | Found when building the models | 01 §4.4, Flag 23 | None on μ; the compute envelope is not re-derived |

### B. User and controller rulings that changed the reading of a binding text (before P0)

| # | Ruling | Record |
|---|---|---|
| B1 | μ is specified from the paper's equations; upstream code is a test oracle, never copied | ED §2 gloss; 07 D14, §8 item 6 |
| B2 | The paired count stays primary; upstream's sorted count is filed report-only on the anchor row | 07 D1, §8 items 3, 14 |
| B3 | The pipeline trigger's reading: saturated iff `frac_unstable` ≥ 0.99, zero iff the count is 0, fires only if all 24 cells are one or the other | 07 D9, §8 item 2; DM §5 gloss |
| B4 | The G2 smoke pair varies the predictor init gain (option B); the mask-ratio grid is report-only | 07 D13, §8 item 1; 99 §6.4 line 1 |
| B5 | θ\* is in `frac_unstable` units, then the per-domain median with `>=`, single-stage, replacing θ\* = 0 (§6.1). 05 §4.2 item 4 still carries the superseded two-stage text, marked superseded | 07 D13, §8 items 5, 12; RQ H2 glosses; 04 §7.3 |
| B6 | C2 is computed on `lam_centred`; μ's own data side stays uncentred | 07 §8 item 9; ED §5 gloss |
| B7 | "Cheap-end tabular (≤ 0.5 A100-h)" is replaced by the pilot-timing rule | 07 §8 item 10; RQ §1 gloss |
| B8 | The pool stands as listed: MNIST out; `spokenarabicdigits`, `aloi` and `sc11` in; the anchor's μ with all three backbones | 07 §8 item 11; 03 §1b.6 |
| B9 | The grid may shrink from 8 to 7 datasets, only by the degradation rule; the two-threshold budget test; SC shrinks first | Ledger Entries 2–3; 05 G3; RQ §1 glosses; 03 §6 amendment (§11) |
| B10 | The EMA schedule is a frozen recipe pin, not a μ input. RQ:57's "equivalent knobs on μ" is still open (07 Flag 19a; §17) | 07 D12 |

### C. Changes after P0's first contact with real data (plan Task 14 Step 4)

From the first real-data μ run on, any change to the frozen set is logged here with its
reason, and superseded outputs move to `prereg/superseded/<n>/`, never deleted.

<!-- FILL AT FREEZE: one row per change to any frozen-set file after the first real-data run
of `python -I -m jepa_mu.mu.predict --data-root data --out prereg/mu-v1` (plan Task 14 Step 5):
what changed, why, what had been observed when it was made, and the superseded/<n> directory.
If there was none, write "None. The filed outputs are those of the first real-data run." Source:
`git log --follow` on the frozen paths since that run, and the prereg/superseded/ tree. -->

---

## 16. Decisions the user records at G1

Each item below is an executor pin or reading, not a user ruling. The user confirms it or
changes it at the G1 checklist, before the freeze, and the decision is written here and into
ledger Entry 5. A change to item 4 would change every time-series row's mask and μ, so it must
be made before the P0 run whose outputs are filed.

1. **The TAB ID rule** (05 G3; 03 §1b.2; ledger Entry 4 item 1). The tabular primaries stand.
   A primary that is infeasible even at L2-C is replaced by the next feasible alternate
   (`higgs`, then `aloi`), each with its own timing run. If none remains, the primary is
   dropped as L1's drop. If fewer than two feasible tabular rows remain, the trigger fires.
   *Options:* confirm, or change the rule.

   <!-- FILL AT FREEZE: the user's decision on item 1, its date, and where it is recorded. -->
2. **H2's absolute 12 after a tabular drop** (RQ H2 glosses; Entry 4 item 2). After a drop the
   clause reads "< 12 of 21 cells sign-resolvable → underpowered". *Options:* keep the absolute
   12 (the executor's derivation from ED §1's "never … thresholds"), or rescale it.

   <!-- FILL AT FREEZE: the user's decision on item 2, its date, and where it is recorded. -->
3. **Scoring a domain whose prediction a gate-3 choice made one-sided** (04 §7.3; Entry 4 item
   3). *Options:* (a) the current pin, **score as filed**: balanced accuracy 0.5 and the CI is
   {0.5}, so the domain cannot pass and counts toward falsification; or (b) the round-2
   re-review's recommendation, **exclusion**: the domain is not scored and is reported as
   untestable after G3, like the edge rule (99 §6.4 line 47 recommends exclusion). Either way
   θ\* is not recomputed, and gate 3 records the case before any grid run.

   <!-- FILL AT FREEZE: the user's choice, (a) or (b), its date, and where it is recorded. -->
4. **The time-series span length** (01 §3.2; ED §2 gloss; Entry 4 item 4). "Mean span 4" read
   as p = 1/4, truncated to [1, 8] by conditioning, realized mean ≈ 3.11. *Options:* confirm,
   or change p or the truncation (before the filed P0 run).

   <!-- FILL AT FREEZE: the user's decision on item 4, its date, and where it is recorded. -->
5. **The AudioMNIST licence** (03 §2.2, Flag 35; §12.1). Recorded as MIT (© 2018 soerenab), so
   the licence swap rule does not trigger. *Options:* confirm the recorded licence and its
   reading, or rule it restrictive (then §12.1's tension between 03 Flag 6 and 03 §1b.2 must be
   settled first).

   <!-- FILL AT FREEZE: the user's decision on item 5, its date, and where it is recorded. -->

---

## 17. Other open items carried to the freeze

These are not on the G1 confirmation list, and none of them changes a filed value.

- **07 Flag 19a.** RQ:57 says "EMA rate, mask ratio, and predictor scale are equivalent knobs
  on μ"; under D12 the EMA is not a knob on the init-time count. It needs a user ruling or a
  marked gloss before the paper quotes it.
- **07 Flag 19b.** RQ:62 says the boundary was "confirmed … plus CIFAR/STL/ImageNet I-JEPA";
  the paper's K.2 says the init-time quantity is null on images. Same status as 19a.
- **The 15–20 h LR-sweep estimate** is a planning number. It enters only the all-in budget
  test (ii), and gate 3 replaces it with a measured value.
- **P0 CPU time.** Estimated at about 2.5 h single-threaded, pessimistically (07 Flag 21),
  against the plan's "under 1 h"; 0 GPU-h either way.
- **The arXiv version of 2610.02344** (plan Task 15 Step 4).

  <!-- FILL AT FREEZE: the version of arXiv:2610.02344 returned by the arXiv Atom API at the
  freeze (expected v1), and the query date. It is also recorded in ledger Entry 5. -->

---

## 18. What had been observed at freeze time

The anti-fooling clause: a reader must know what we could see when we committed to these
predictions.

**Seen before the freeze.**

- Public metadata of every pool dataset: counts, lengths, channel numbers, feature types and
  licences (03 §1b, §2).
- The raw data of all 20 dataset rows, downloaded on 2026-11-18, and the processed train,
  validation and test arrays built from them, each hash-pinned in `data/manifests/` (03 §8).
  The loaders assert the published counts.
- The μ pipeline's outputs on real data, for all 77 cells: the unstable-mode counts, their
  secondaries, the controls C1–C5, θ\* and the smoke pair (§7). They were computed from **train
  splits only**; μ never opened a validation or test array (§4.4).
- A hardware benchmark of the GPU on synthetic random tensors (`tools/bench_gpu.py`,
  2026-11-08; `research/constraints.md`). It used no study data.

**Not seen before the freeze.**

- **No training run** of any arm on any study dataset, on any device.
- **No benefit data**: no probe fit, no accuracy, no Δ or d, no CI, no sign.
- No mediator trajectory, no retrieval audit, no pilot timing.
- **GPU-hours spent on the study: 0** of the 300 GPU-h budget.

**Compute.** P0 is CPU only: 0 GPU-h, 0 VRAM, about 2.5 h of single-threaded CPU at most
(07 Flag 21). The grid this freeze makes possible is planned at a 176.9 h training matrix and
196.9–204.9 h all-in (L0-A at planning rates, ledger Entry 3), against the 240 h working cap
and the 300 GPU-h budget of `research/constraints.md`. Gate 3 replaces these with measured
numbers before any grid run.

<!-- FILL AT FREEZE: the date and wall-clock of the P0 run (plan Task 14 Step 5); `verify`'s exit
status; the determinism test's result (`tests/mu/test_predict.py::test_determinism_two_subprocesses`);
the date of the dataset manifests' last change; and a statement that no other μ run on real data
preceded the filed one, or a pointer to §15 part C if one did. -->

---

## 19. The freeze manifest, inlined (05 §4.3 steps 1–2)

**How it is built.** 05 §4.2 item 1 makes `frozen_paths()` the source of the code list. Plan
Task 15 Step 3's command lists `src/jepa_mu/mu`, `tokenizers.py` and `masks.py` by hand, which
would miss the rest of the closure (§3), and `verify` would then report those files as
`UNLISTED`. The manifest is therefore built from the closure plus the outputs:

```sh
{
  uv run --frozen python -I -c "from jepa_mu.mu.verify import REPO_ROOT, frozen_paths; \
print('\n'.join(str(p.relative_to(REPO_ROOT)) for p in frozen_paths()))"
  git ls-files data/manifests prereg/mu-v1 prereg/predictions-v1.csv \
    prereg/recipes-v1.csv uv.lock
} | LC_ALL=C sort -u | xargs sha256sum > prereg/MANIFEST-v1.sha256
uv run --frozen python -I -m jepa_mu.mu.verify --hash-only   # must exit 0
```

This document is not in the manifest, because it contains the manifest; the commit and the tag
certify it (§2).

<!-- FILL AT FREEZE: the full contents of prereg/MANIFEST-v1.sha256 (`cat
prereg/MANIFEST-v1.sha256`), byte for byte, inside a ```text fenced block, and below it
`sha256sum prereg/MANIFEST-v1.sha256`. Plan Task 15 Step 3 adds tests/test_prereg.py::
test_manifest_inlined, which checks that the manifest's contents appear here. -->
