# 99 — Red-Team Report: Cross-Doc Audit of the Documentation Pass

**Role:** red-team reviewer with write access · **Date:** 2026-11-09
**Scope:** `docs/00-PROJECT.md`, `docs/architecture/01…06`, `docs/paper/outline.md`,
audited against the binding inputs (`research/constraints.md`,
`research/question/research-question.md`, `experiment-design.md`, `decision-memo.md`).
**Mandate:** hunt cross-doc contradictions, arithmetic errors, rubric violations,
pre-registration incoherence, and implementability gaps; fix directly; adjudicate every
writer flag. Where a **binding research file** itself contained a verifiable error, the
correction was made *in place, explicitly marked* ("red-team correction/addition/gloss
2026-11-09") — per `00-PROJECT.md` §6, the red-team pass is the designated adjudicator,
and leaving known errors in the source of truth would make every future session re-flag
them.

**Headline:** 39 issues found, 39 fixed in the docs; 2 items remain genuinely open (both
require either the upstream code or a human decision — see §5). The doc set is now
internally consistent and, in my judgment, implementable from `06` + `01` (+ `02`–`04`)
without guessing (§4.5).

---

## 1. How to read this report

§2 lists every issue with where it lived, the ruling, and the fix. §3 is the
verified-clean list (checks that ran and passed — recorded so nobody re-does them
blind). §4 walks the five mandated hunts. §5 is unresolved items. §6 (added in Phase 1)
records implementation findings and their adjudications, and §7 (added in Phase 2) does the
same for the training stack. §8 adjudicates every writer flag of the documentation pass by
document; §9 lists residual risks. (§6 was inserted in Phase 1 and §7 in Phase 2, so the
original §6 and §7 are now §8 and §9. No other document cites them by number, only by
name.) §10 (added in Phase 3) records the grid stack's implementation findings. It is appended
after §9, so no section is renumbered. Conventions: "A → B" means A's text was changed to match B
(B canonical); rulings name the deciding argument, not just the winner.

---

## 2. Issues found and fixed (39)

### 2.1 Gate-1-critical contradictions (μ-pipeline inputs — would have poisoned the freeze)

These are the serious ones: each is a parameter the μ pipeline consumes, pinned
*differently* in two documents. Had gate 1 frozen either version while training used the
other, the pre-registration would silently have been about a different predictor.

| # | Issue | Ruling and fix |
|---|---|---|
| 1 | **Audio spectrogram spec**: 01 §2.2 pinned n_fft 1024 / win 400 / hop 500 / f_min 50 Hz; 03 §3.2 pinned win 1024 / hop 512 / center=True / f_min 0 / power 2.0. Decisive: under torchaudio's `center=True` convention, hop 500 yields **33** frames (1 + ⌊16000/500⌋), breaking the 32×32 claim; hop 512 yields exactly 32. | 01 → 03 (canonical); 01 keeps a superseded-draft note |
| 2 | **μ sample cap**: 01 §6.2 said N = min(train_n, 8192); 03 §5.1 said min(n_train, 20,000), `rng(0)`, index list hashed. Both trivially fit RAM; 03 is the data-interface owner and its artifact layout (`mu_subsample.json`) already assumed 20k. | 01 → 03 |
| 3 | **μ Monte-Carlo mask draws**: 512 (01) vs 1,024 with `rng(12345)` (03). CPU cost immaterial either way; more draws = tighter cross-statistics. | 01 → 03 |
| 4 | **μ RNG scheme**: 01 §6.6 mandated "one PCG64 generator for everything"; 03 names dedicated generators per role. Dedicated fixed-seed generators are *more* deterministic (no cross-contamination of draw order). | 01 §6.2/§6.6 → named dedicated generators (subsample `rng(0)`, masks `rng(12345)`, init ensemble) |
| 5 | **PenDigits masking**: 01 §3.2 drew spans *within* a channel; 03 §3.1 masks timesteps *in both channels simultaneously*. Decisive: with co-located x/y pen channels, per-channel masking lets the model copy the visible sibling channel — a shortcut that would corrupt what γ measures. | 01 → 03 (time-aligned cross-channel) |
| 6 | **Audio mask algorithm**: 01 §3.2 pinned exactly two non-overlapping 4×4 blocks (exact ratio 0.5 every draw); 03 §3.2 sampled blocks "until ≥ 0.5 covered, final block clipped". Decisive: the exact-count version removes per-batch loss variance and makes the μ-side Monte Carlo cheaper to converge — 01's own stated rationale. | 03 → 01 (exact two blocks) |
| 7 | **TS standardization**: 01 §2.2 said per-channel z-score with *train-split stats*; 03 §3.1 pinned *per-series* z-normalization (the UCR convention, idempotent on UCR-2018 data). | 01 → 03 |
| 8 | **Tabular categorical raw tokens**: 01 pinned one-hot capped at 16 with rare-pooling; 03 pinned integer codes + embedding lookup, `UNK` for unseen. For μ the raw token must be un-learned and non-ordinal ⇒ one-hot is mandatory; integer codes are the *storage* format. | Merged: codes stored (03), tokenizer expands to one-hot cap-16, rare + unseen share the pooled slot (both docs now state the full rule) |
| 9 | **μ predictor-side init**: 03 §5.1 said "at init (seed 0)" (one draw); 01 §6.3 pins a 64-init seeded ensemble, mean-aggregated. | 03 → 01 |

### 2.2 Measurement-protocol contradictions (what H1–H5 are scored on)

| # | Issue | Ruling and fix |
|---|---|---|
| 10 | **Linear-probe protocol**: 02 §5.1 (BN *affine*, batch 256, **fixed LR 1e-3**, "no selection anywhere", trains on full train *incl. the val holdout*) vs 04 §2 (BN affine=False, batch 1024, pinned symmetric 3-point LR grid selected on val) vs 03 §0's leak rules (probe trains on train, selects LR on val, touches test once). 02 contradicted both siblings *and* itself-as-leak-rule. Ruling: 04 is the measurement-system owner; its grid is symmetric, deterministic, identical across arms — and a single global LR is provably arm-asymmetric (2501.18452). BN affine is redundant before a linear layer, so affine=False loses nothing. | 02 → 04/03 in full |
| 11 | **Arm-S readout**: 05 §5 P2 step 4 said "supervised arms report their own test accuracy" — directly contradicting the uniform-probe rule (02 §0, 04 §2/§4) that Δ must not mix readout effects. Experiment-design row 13's "~250 fits" itself only adds up if S and R are probed (72 P + 120 S + 72 R = 264). | 05 → uniform probe; head accuracy demoted to logged sanity number |
| 12 | **Realized unstable-mode count**: 02 §6.3 defined it with a threshold **τ calibrated on the anchor smoke test, frozen gate 3**; 04 §5 pinned **κ = 1, t = end of epoch 5, frozen gate 1** with pre-listed secondaries. Ruling: 04 — a-priori κ = 1 leaves literally zero data-informed freedom, killing the residual forking path 02's own flag worried about. | 02 → 04; smoke test's calibration role now correctly scoped to H2's θ\* only |
| 13 | **L1 summary vs one-epoch diagnostic conflated**: 02 §6.3 called the epoch-1 slope both "early-rank slope" and "the H5 one-epoch diagnostic"; 04 split them (L1 = slope over epochs 0–5; C6 = epoch-1 quantity) but §5 defined C6 as an endpoint *delta* while §6 called it a *slope*; experiment-design §4 says "epoch-1 rank slope". | Both docs now: **L1/L2 summary = OLS slope of centred RankMe, epochs 0–5 (21 points)**; **C6 = OLS slope over the epoch-0→1 snapshots (5 points)** — distinct quantities, both centred |
| 14 | **Attentive probe**: 02 §5.2 (single query, 3 pinned cells, 3 encoder seeds) vs 04 §3.2 (4 queries, 4 heads, every cell, seed-0). Ruling: 04 (owner); "once per domain" in experiment-design means one *reported number* per domain. 3 probe seeds made explicit. | 02 → 04 |
| 15 | **Disattenuation split**: 05 §7 pinned one arbitrary seed split ({0} vs {1,2} / {0,1} vs {2,3,4}); 04 §7.6 averages **all 30** disjoint splits with Spearman–Brown correction. All-30 is less noisy and leaves no choice to defend. | 05 → 04 |
| 16 | **Retrieval-audit scope wording**: 04 §3.4 "every final checkpoint" (ambiguous — supervised arms have no mask distribution to audit) vs 02 §6.3 "final primary checkpoint" of pretraining runs. | 04 now: primary checkpoint of every *pretraining* run (grid Arm P + anchor) |
| 17 | **Checkpoint terminology**: "final checkpoint" vs "primary (plateau-stopped) checkpoint" used interchangeably in 04 (features §1, attentive §3.2). With the H_fix sensitivity checkpoint also retained, "final" was genuinely ambiguous. | 04 → "primary checkpoint" everywhere; feature extraction explicitly covers primary + seed-0 H_fix |

### 2.3 Training/engineering contradictions

| # | Issue | Ruling and fix |
|---|---|---|
| 18 | **cudnn.benchmark**: True in 02 §7.2 ("speed") vs False in 06 §6.2. Decisive: benchmark-mode kernel autotuning is timing-dependent (and timing varies under thermal load); it would break 06 §7.1's **bitwise resume-equivalence test**, which is the backstop the whole `warn_only` determinism stance leans on. | 02 → 06 (False + `use_deterministic_algorithms(True, warn_only=True)` + `CUBLAS_WORKSPACE_CONFIG`) |
| 19 | **Checkpointing model**: 02 §8 specified 10-min-timer checkpoints with **mid-epoch batch-index replay**, `ckpt-{step}.pt` names, last-2 retention; 06 §6.3 specified **epoch-boundary-only** (first boundary ≥ 10 min), `last/prev/best.pt`, explicitly rejecting mid-epoch machinery as a silent-nondeterminism source. Ruling: 06 — every epoch is ≤ ~3 min at planning rates, an epoch boundary is a clean RNG cut, and the resume-equivalence test only holds under it. The license is now *checked*: G3 verifies no measured cell has epochs > ~10 min (added to 05's G3 gate). | 02 §8.1–§8.4 + state diagram → 06; G3 check added |
| 20 | **GPU-seconds definition** (the compute-matching unit): 02 §2.2 = accumulated **CUDA-event time bracketing each step**; 05 §5.4/06 §5.3 = wall-clock while the process holds the CUDA context. Ruling: 02 — event-bracketed time is identical machinery for both arms, survives suspends by construction, and excludes dataloader/logging stalls that *differ between arms* (JEPA's mask sampling vs supervised loading); the wall-clock version silently inflates under IO stalls. This is the deliberate sign-off 06's flag 5 requested. | 05 + 06 → 02 |
| 21 | **LR-sweep grid**: 02 §4.2 pinned the absolute grid {3e-4, 1e-3, 3e-3}; 05 §5.3 pinned a relative {÷4, ×1, ×4} grid around a **pilot-set** base. Ruling: 02 — identical for both arms, owes nothing to pilot data (no information path from GPU to the tuning protocol), strictly cleaner parity story. 2-point fallback becomes {3e-4, 1e-3}. | 05 → 02 |
| 22 | **Sweep horizon for Arm S**: 25% of cap_S GPU-seconds (02) vs 25% of the epoch cap (05). S's budget *is* a compute cap; 02 is the coherent reading. | 05 → 02 |
| 23 | **Sweep cost estimate**: 10–15 h (02) vs 15–20 h (05). | Harmonized to 15–20 h (conservative), re-estimated at G3. *2026-11-18, closure register §4:* 02 §4.2's formula gives ≈ 48 h (3-point) or 32 h (2-point) at the 05 G3 case-(a) rates, so the 2-point grid applies at planning rates. |
| 24 | **Dependency set**: 06 §1.2 excluded `aeon` by design and planned `openml`, omitted `scipy`; but 03 §2.1/§2.3 *pin* `aeon.datasets.load_classification` and `sklearn.fetch_openml` as loaders, and 01 §6.6 mandates `scipy.linalg.eigh`. Ruling: 03 wins on loaders (published-split fidelity is the fragility channel that matters; the loader is pinned in `uv.lock` like everything else); scipy is non-negotiable for the μ core. | 06 → add `aeon`, `scikit-learn`, `scipy`; drop `openml` |
| 25 | **Mediator storage**: 02 §6.2 requires the **full singular-value vectors**; 06 §4 stored top-64 only. RankMe is an entropy of the whole normalized spectrum — truncation silently changes the logged statistic for d_fam ∈ {128, 192, 256}. Cost of full vectors: ≤ ~2 KB/snapshot. | 06 → full vector (both the bullet and the `runs/` tree comment) |
| 26 | **Module paths**: 01/02 referenced `tokenizer.py`/`masking.py`, `src/mu/core.py`, `python -I -m mu.verify`, `src/models/param_report.py`; 06's canonical layout is `src/jepa_mu/data/tokenizers.py`, `masks.py`, `src/jepa_mu/mu/{spectrum,predictor_side,…}.py`. `verify.py` and `param_report.py` were referenced by 01 but missing from 06's layout. | 01/02 paths → 06's layout; `mu/verify.py` + `models/param_report.py` added to 06 §2.1; 06 §2.2's "reconcile when siblings land" caveat replaced by the verified mapping |
| 27 | **Validation-split construction**: 02 §1.5 over-generalized "10% of train, stratified, seed 0" to every dataset; 03 §4 (canonical) uses official list files for SC, speaker-disjoint blocks for AudioMNIST, 90/10 of the 80% pool for tabular. 02 also claimed the probe "needs no validation data" — contradicting its sibling's LR-grid selection. | 02 → 03/04 |
| 28 | **Arm-S schedule length under cap-stopping was undefined** (cosine length = "the epoch cap", but S has no own epoch cap). | 02 §2.1: S's cosine length = the cell's Arm-P epoch cap; LR holds at eta_min in the never-expected hard-ceiling regime |

### 2.4 Arithmetic and binding-doc errors

| # | Issue | Ruling and fix |
|---|---|---|
| 29 | **00-PROJECT M5 total**: stated ~152 GPU-h, but its own phase list (14 + 15.5 + 45 + 54 + 30) sums to **158.5**. With M3 10.4 + M6 5 + 3 h mediator overhead, 158.5 is also what makes the 176.9 ≈ 177 h total close. | Fixed in the table and the roadmap mermaid (~158.5, mediator overhead noted) |
| 30 | **experiment-design §3 predictor param counts** (~1.3 / ~0.9 / ~1.1 M) do not match their own pinned depth/dim. Independently re-derived this pass (MLP ratio 4, biases, projections, mask query, positional table): B1 6×111,840 + extras ≈ **0.71 M**; B2 3×198,272 + extras ≈ **0.64 M**; B3 2×789,760 + extras ≈ **1.73 M** — confirming 01's figures to the parameter. Ruling: **depth/dim are binding** (they are the pinned recipe; the counts were estimates), exactly as 01 assumed. This must be settled before gate 1 because predictor parametrization is a μ input — it now is. | Binding table corrected in place, marked, with derivation pointer |
| 31 | **experiment-design §3 "TS/tabular cells use ≤ 32 tokens"** contradicts its own TAB candidate Jannis (54 features ⇒ 54 tokens). VRAM conclusion unaffected (54 < 64-token envelope; 01 §7.2 already says "T ≤ 54"). | Corrected in place, marked |
| 32 | **experiment-design §6 omits two mandated costs** (its §4 requires LR sweeps and fixed-horizon re-reads; no matrix row carries either). Ruling on intended reading: 25%-horizon sweeps (~15–20 h) and seed-0 continuations (~5–8 h), both from the 63 h reserve; full-length sweeps were never the intent (+50–70 h for no information — LR failures express early). | Named reserve-funded addendum added under the budget verdict, marked |
| 33 | **decision-memo §2 "72-cell … benefit grid"** vs the binding 24 cells everywhere else. | In-place gloss: "24-cell (× 3 pretrain seeds = 72-run)…"; paper must say 24 throughout (outline already complies) |

### 2.5 Pre-registration coherence gaps

| # | Issue | Ruling and fix |
|---|---|---|
| 34 | **Freeze-set gaps in 05 §4.2 Stage A**: the frozen artifact list omitted (a) the **recipe parametrization + EMA schedule** — μ's predictor-side inputs, without which the predictions' provenance is incomplete — and (b) the **measurement protocol and mediator definitions** H1–H5 are scored on (probe + LR grid, fixed layer, kNN config, audit seeds, κ/t, slope windows). | Items 6–7 added to Stage A |
| 35 | **Freeze-stage tag mismatches**: 02 marked the uniform-endpoint rule, probe protocol, sweep protocol, cap rule, and snapshot cadence [PIN:G3], while 04 §0 freezes the whole measurement protocol at gate 1 (and research-question §4 requires thresholds + endpoint definitions frozen before any GPU run). None of these depends on pilot data. | All five re-tagged [PIN:G1]; genuinely pilot-dependent pins (H_fix, tabular epoch caps, slot membership, seed table, θ\* value) stay G3 |
| 36 | **`results.csv` schema gaps**: no `checkpoint` column — the mandated H_fix sensitivity probes would collide with primary-checkpoint rows on the dedupe key — and the metric enum lacked `mrr` though the audit records MRR. | Column 13b `checkpoint` (`primary\|hfix`) added to schema + both dedupe-key statements; `mrr` added to the metric enum |
| 37 | **H5 leverage exposure** (04 flag 8): degenerate cells are rightly never excluded, but at n = 6–9 cells/domain one collapsed cell can carry a domain ρ, and no diagnostic was pre-registered. | Report-only **leave-one-dataset-out range** per ρ_dom added to 04 §7.2, frozen, never entering pass/fail |
| 38 | **SC candidate-pool wording**: 05 §4.2 filed predictions for "both" SC variants; 03 §6 pre-lists **three** (SC-A/B/C). A gate-3 pick of SC-C would have been outside the filed pool. | 05 → all three, subsample seed 0 named |
| 39 | **AudioMNIST license swap rule** existed only in 03's flag text. | Now prereg text (05 Stage A item 8): license recorded at download; restrictive ⇒ pre-listed-alternate swap under the logged-deviation procedure |

---

## 3. Verified clean (checks run, no action)

- **Citation rule:** all **32** distinct arXiv IDs cited across `docs/` appear in
  `research/` files (scripted check, 2026-11-09). Spot-checks of newly-leaned-on IDs
  (2607.00958 TS no-aug precedent; 2609.28086 intermediate-layer claim; 2501.18452 probe
  cost/LR sensitivity; `jose-melo/drive-vs-decay` repo in slice 04) support their use.
- **GPU-hour matrix:** re-added experiment-design §6 row by row: 6.0 + 3.4 + 1.0 + 9.5 +
  4.5 + 11.0 + 4.5 + 33.0 + 12.0 + 43.0 + 11.0 + 30.0 + 5.0 + 3.0 = **176.9 ≈ 177 h** ✓;
  runs 8+2+27+45+9+15+9+15+27+45+6 = **208** ✓. With reserve-funded items (≤ 28 h) worst
  case ≈ 205 h ≤ 240 h working cap ≤ 300 h hard budget; ≥ 20% margin intact. Longest run
  ~5 h ≪ 96 h.
- **VRAM arithmetic (01 §7):** re-derived every line. A₀ = 2.18 − 1.12 = 1.06 GiB/256
  samples ✓; B1-P 1.02 × 1.3 = 1.33 ✓; B3-P 1.40 × 1.3 = 1.82 ✓; B2-P 0.53 × 1.3 = 0.69 ✓;
  Arm-S worst 1.31 ✓. All ≤ 3.3 GiB usable with ≥ 1.5 GiB headroom; consistent with the
  measured 1.12/2.18 GiB points in constraints.md and ≤ the design's own ≤ 2.3 GiB.
- **Param arithmetic (01 §4/§8):** block-level recomputation confirms 444,864 (B1),
  198,272 (B2 predictor block), 543,168 (B3 mixer block), 789,760 (B3 predictor block),
  and the trunk totals 5,338,752 / ~3.55 M / ~4.35 M. All families ≪ 30 M.
- **Split arithmetic (03 §1/§4):** every train/val/test triple re-added against the
  published counts (FordA 3,241/360/1,320 … Jannis 60,288/6,699/16,746; AudioMNIST
  40/8/12 speakers = 20,000/4,000/6,000) — all exact. Audio frame count
  1 + ⌊16000/512⌋ = 32 ✓. Patience formula reproduces 30/10/8/20 ✓.
- **SE formula:** √(σ²_P/3 + σ²_S/5) at σ = 1.5 → ≈ 1.1 pts, inside the stated 0.9–1.5 ✓.
  Disattenuation split count 3 × 10 = 30 ✓.
- **Falsification criteria:** H1–H5 thresholds and falsifiers in 04 §7.6 match
  research-question §4 clause for clause (including H2's underpowered rule and the
  demoted global gate); the outline's §4 branch claims and B7 match both. No drift.
- **Rubric:** no paid/metered APIs, no credentials, no cloud, no hosted tracking
  anywhere in the doc set; all data sources keyless HTTPS; OpenTimestamps/remote-push
  named only as *optional user choices*; disk ≈ 8–9 GB ≪ 30/60 GB caps; checkpoint/resume
  mandated throughout; no Claude attribution anywhere.
- **Pilot covers Jannis** (03 flag 3): P1 runs one B1 timing run per primary slot,
  TAB-3 = Jannis included ✓.
- **kNN temperature 0.07 / attentive 4-query config**: no sibling doc pins differently
  (grep-verified); they are 04-owned secondary-endpoint pins, now mirrored in 02.

---

## 4. The five mandated hunts — verdicts

1. **Cross-doc contradictions:** 28 found (§2.1–§2.3), all resolved with an explicit
   canonical owner per parameter. The recurring root cause: 01/02 and 03/04/05/06 were
   written in parallel pairs and each pinned under-specified upstream values
   independently. Every resolution names the superseded draft in place, so no future
   session can mistake the losing text for a second source.
2. **Arithmetic:** one real error in docs (00-PROJECT's ~152), two in the binding design
   (param counts, ≤ 32 tokens), all fixed; VRAM and GPU-hour re-derivations otherwise
   confirm the writers' numbers (§3).
3. **Rubric violations:** none found. The two external-service mentions (tag push,
   OpenTimestamps) are correctly framed as optional and unassumed.
4. **Pre-registration coherence:** the freeze now provably covers everything H1–H5
   consume: μ code + tokenizers + masks (Stage A item 1), recipe/EMA predictor-side
   inputs (new item 6), thresholds with the explicit two-stage θ\* freeze (item 4),
   controls (item 5), the full measurement/mediator protocol (new item 7), predictions
   for the *entire* candidate pool incl. all three SC variants (item 3). Remaining
   gate-3 degrees of freedom were enumerated and each is either prediction-covered
   (slot swaps, SC variant), μ-irrelevant (epoch caps, H_fix, seed table, config
   generation — hash-checked against frozen recipes), or rule-frozen (θ\* value). **No
   gate-3 choice can alter a filed prediction.**
5. **Implementability from 06 + 01:** after the fixes, a fresh engineer has: exact
   module layout with owners (06 §2), exact tokenizer/mask/recipe/μ specs (01, 03),
   exact training/stopping/matching rules incl. S's schedule length and the cap unit
   (02), exact endpoint and statistics definitions (04), and exact run naming, schema,
   and freeze mechanics (05). The two things still requiring outside input are listed
   in §5 — both are flagged in the docs at the exact point an implementer would hit
   them, with a specified procedure, so neither forces a guess.

---

## 5. Unresolved (2 → 1 open; #1 closed 2026-11-09, see §6.2)

1. **[CLOSED 2026-11-09 — §6.2 line 1.]** **EMA schedule value vs upstream home regime.** The pin m₀ = 0.996 → 1.0 linear is an
   executor choice and a μ knob; 02 §1.4 mandates checking it against the transcribed
   `jose-melo/drive-vs-decay` home-regime settings **before the gate-1 freeze**. The
   upstream code is not in this repo, so the check cannot run in a documentation pass —
   it is scheduled M1 work. If the transcription reveals materially different
   home-regime EMA settings, prefer upstream's value (the anchor must look like the
   theory's home turf) and record the change pre-freeze.
2. **Timestamp strengthening (human decision).** Local git tags are forgeable in
   principle (05 §4.3 discloses this). Recommendation: push the `prereg-v1` tag to any
   existing free remote the user already has — zero new credentials if a remote exists,
   and an independent receipt time. OpenTimestamps is the stronger but
   external-service option. Constraints forbid *assuming* either; the user must pick
   (or explicitly decline, which the paper then states).

Everything else raised by the writers is adjudicated below — **approved, corrected, or
operationalized** — including the two items that were requests for sign-off
(augmentation policy: **signed off** — no stochastic augmentation in either arm, with
the mandatory limitations sentence; GPU-seconds unit: **signed off** as CUDA-event
accounting, §2.3 #20).

---

## 6. Phase-1 implementation findings

Added 2026-11-09 during Phase 1, following the plan
`docs/superpowers/plans/2026-11-09-phase1-p0-mu-freeze.md`. Each line is a flag raised
while implementing, followed by its ruling.

- These rulings are the **executor's proposals**. Plan Step 6 (an in-task red-team
  subagent) was skipped by the controller's ruling. The controller's own red-team review
  of Task 2 (round 0) then returned "Needs fixes" with 8 Important findings. Fix round 1
  addressed them; lines it revised are marked **(r1)**, and lines 19–27 are new in r1.
  Every user-decision item is collected, undecided, in 07 §8.
- Lines marked *(user checkpoint)* are walked through with the user at Task 3 Step 6 and
  are not final until then. **The user ruled on all of them on 2026-11-09.** §6.4 gives
  one line per ruling, and 07 §8 is now the ruling record. The lines in §6.2 and §6.3 are
  left as written, as the record of what was proposed.
- The binding hierarchy is unchanged: where a ruling departs from a binding research file,
  that file still needs a marked gloss, and the line says so.

### 6.1 Task 1 — environment (06, 03)

1. 06 §1.1: `pip freeze` -> `uv pip freeze` (venv has no pip). ACCEPT.
2. 06 §1.1/§1.2: lock resolves numpy 2.3.5 / scipy 1.17.1 / pandas 3.0.6 because aeon 1.6.0 caps them; pre-gate-1 so accepted; μ determinism scoped to the locked numpy. ACCEPT (or reject -> drop aeon).
3. 06 §1.1: torch wheel label `2.15.0` (PyPI) -> `2.15.0+cu132` (cu132 index), contents byte-identical (sha256 over `torch/`). ACCEPT.
4. 06 §1.2: `tensorboard` removed from the planned list until first use. ACCEPT.
5. 03 §2.2/§3.2, 06 §1.2: AUDIO_BACKEND="torchaudio" with scipy.io.wavfile decode (TorchCodec absent; `SPEECHCOMMANDS.__getitem__` unusable); VISION_BACKEND="torchvision". ACCEPT hybrid.

### 6.2 Task 2 — μ estimator spec (`07-mu-estimator.md`; edits to 01, 02, 03, 05)

1. *Unresolved §5 #1 — EMA versus the upstream home regime:* **CLOSED.**
   - Upstream has `ema: [0.996, 1.0]` (`image/configs/cifar100_vits4_ep100.yaml:48–50`
     @ `3176215b2d16`), stepped linearly over `ipe*num_epochs*ipe_scale`
     (`image/src/train.py:287–288`). That is identical to our 02 §1.4 pin, so nothing
     changes.
   - The EMA is also reclassified as not a μ input (line 11 below).
2. *07 F1 — the primary count uses Eq. 51's eigenvector-paired |c|/a · |q|/p, not
   upstream's independent sort:* **ACCEPT** *(user checkpoint, D1).*
   - Eq. 51 is the form C.7/Table 7 validates against rank. A.4 says sorting "can
     miscount the unstable directions".
   - Upstream's product-level sort is neither Eq. 31 nor Eq. 51. Its size is measured on
     the oracle: F1 gives 0 (sorted) against 18 (paired).
   - §5's "singular-value form" label loses to C.7's definition.
3. **(r1)** *07 F2 — `r_tight_tilde` (Eq. 52):* **REVISED: report-only, not a pre-listed
   secondary.** experiment-design §2 (lines 86–87) pre-lists only max μ and fraction
   μ > 1, and round 0's addition would have silently extended that binding list. It is
   still filed because it is the paper's headline statistic; at init it sits at
   min(N, L_valid) in all but 1 of 6,912 synthetic draws (07 App. A). It does not enter
   the pipeline trigger.
4. *07 F3 — data side on raw flattened tokens, not upstream's embedded and pooled
   tokens:* **ACCEPT.** This is Eq. 1–2's x ∈ ℝᴺ, and it keeps the data side
   family-independent, which H3 requires (01 flag 5 ruling).
5. *07 F4 — exact structured-mask moments instead of upstream's scalar
   p = mean(enc_mask_scale):* **ACCEPT** *(user checkpoint, D3).* These are Eq. 2's own
   definitions, and they reduce to Eq. 10 under Bernoulli masks. Upstream's p = 0.85
   misstates the anchor's realized context of 0.17.
6. *07 F5 — Rayleigh-quotient c_k with an absolute value; `n_negative_c` reported:*
   **ACCEPT.** This keeps the pairing (A.4) and follows Eq. 51's |·|.
7. **(r1)** *07 F6 / R5 — q_ℓ = p_tgt·s_ℓ from singular values:* **ACCEPT, with round 0's
   justification corrected and the choice flagged as 07's most load-bearing.**
   - Literal Eq. 7 eigenvalues of W_pᵀM̄₂ are complex for a non-normal W_p (A.4's
     rotation example).
   - Singular values agree with Eq. 31, upstream line 192 and the paper's K.1 probe.
     Round 0 also claimed Eq. 51; that was wrong, because Eq. 51's |q_ℓ| equals p_tgt·s_ℓ
     only for a normal W_p, and ours has spectral radius 0.37–0.42 of s_max.
   - Proposition C.4's upper bound and Lemma 3.4's exact count both need C.6's (A2), so
     07 no longer claims either. Theorem A.2(v)'s caveat is quoted.
   - D4's Rayleigh rule applied to the predictor (t^R) is 21–30× smaller and moves the
     synthetic picture from mostly saturated to 0.002–0.49. It is filed report-only so
     the sensitivity is visible. D12 depends on R5.
8. *07 F7 — anchor p_tgt is the realized target-union fraction (≈ 0.43), not upstream's
   1 − 0.85:* **ACCEPT.** This departs from the plan's D5 default. M̄₂ = E[M₂], and under
   multiblock the context and target are not complements. Upstream's own tabular code
   also uses the realized `target_mask.mean()`.
9. **(r1)** *07 F8 — μ at init only; the image-domain scope risk is recorded:* **ACCEPT**
   *(user checkpoint, D9; 07 §8 item 2).*
   - The paper calls the init-time quantity "null on images" (K.2).
   - Escalating to the equilibrium-scale predictor factor (I.8) is documented, not
     adopted. Round 0 tied it to gate 1's `degeneracy_report` firing; under the strict
     trigger reading (line 21) the report cannot fire on saturation, so whether to
     pre-list the factor as report-only is a user decision.
10. *07 F9 — C4/C5 count modes, not pairs; pooled geometric means:* **ACCEPT.** A pair
    count would multiply the data-only control by L_valid and make it backbone-dependent.
11. *07 F10 / 01 flag 10 / 02 flag 9 / 05 flag 10 — EMA is a frozen recipe pin, not a μ
    input:* **ACCEPT.** This follows Mechanism 3 of 2610.02344 for a real drive, and
    upstream's estimator has no EMA argument. The earlier "μ knob" wording in 01, 02 and
    05 is corrected in the body text.
12. *07 F11 / 01 flag 8 — anchor mask = DvD `multiblock.py` semantics with enc scale
    (0.8, 0.9):* **ACCEPT** *(user checkpoint, D13).* The paper's CIFAR runs passed
    `0.8 0.9` (`run.sh:35`). At 8×8 the shipped (0.85, 1.0) gives an identical
    distribution. The quirks are part of the home-regime distribution.
13. **(r1)** *07 F12 — smoke-pair Case 2 (ordinal):* **ACCEPT; Case 2 is forced, not a
    fallback** *(user checkpoint, D13; 07 §8 items 1, 5, 7).*
    - Round 0's argument assumed Bernoulli masks with a unit diagonal. It is replaced by a
      trace identity (P_ii = ρ_i, so tr Σ₁₁ = tr Σ_X1 and max_k r_k ≥ 1) that holds for
      any mask drawn independently of x. With t_min > 1 at D6, |U| ≥ L_valid on every
      setting and every dataset.
    - Selection is on `frac_unstable` with a separation rule and P0 escalation (line 20).
      Under Case 2 a G2 failure follows 05's debug-and-reserve path, with the D9 scope
      caveat recorded.
    - 05's G2 wording ("collapse-side") and the cross-domain transfer of θ\* as a raw
      count both need a user ruling. 05 is left unchanged until then.
14. *07 F13 — a predictor-scale smoke pair (Eq. 9) is the only route to |U| = 0:*
    **DEFER TO USER.** Adopting it would contradict experiment-design's "mask-ratio knob"
    and touch D6, so it is not adopted by the executor.
15. *07 F14 / 01 flag 9 / 03 flag 10 — oracle instead of transcription:* **ACCEPT; binding
    gloss needed.** The released estimator differs from the validated one (V1–V6), and
    `image/` is CC BY-NC. The research question ("μ of 2610.02344", its unstable-mode
    count) outranks experiment-design §2's "transcribed from the released code". That
    sentence needs a marked gloss at the user checkpoint.
16. *07 F15 / 01 flag 11 — `r_modes` + `t_modes_per_draw` replace `mu_modes`:*
    **ACCEPT.** μ = r ⊗ t stays exactly recomputable, about 50 M floats per cell are
    avoided, and the factor structure is kept.
17. *01 flag 12 — "published CIFAR phase boundary" does not exist:* **ACCEPT.** The paper
    confirms its boundary on Tabular-JEPA (abstract), and its image-side init quantity is
    "null" (App. K). The P1 #2 wording in 01 §6.1 is re-anchored to 07 D13. 04 §7.3 and
    05 P1 still say "published boundary"; they are read through 07 D13 until the user
    checkpoint.
18. **(r1)** *Pipeline-trigger pre-check (plan Task 2 Step 5):* **PASS on the Step 5
    criterion; the saturation concern is a user item, not a trigger.**
    - The unstable count is never 0 in any of 108 synthetic cells (and cannot be: D13's
      trace lemma).
    - It is saturated or within 0.0015 of saturation for λᵢ ∝ i^-0.5, near-saturated
      (≥ 0.765) for i^-1, and has dynamic range (0.06–0.99) at i^-2. 58 of 108 cells have
      `frac_unstable` ≥ 0.99, where the count is essentially a dimension count.
    - Round 0 said real spectra flatter than about i^-1 "risk the gate-1
      `degeneracy_report` firing". That misread the trigger: it fires only on an
      all-zero or all-saturated grid under every pre-listed secondary, and `mu_max` has no
      saturated state, so saturation cannot fire it (line 21). The concern is carried to
      the user (07 §8 item 2). No constant was tuned to avoid saturation.
19. *07 F16 — independent-batch anchor masks:* **ACCEPT PROVISIONALLY AS A PRE-FREEZE
    DEVIATION** *(user checkpoint, 07 §8 item 8).*
    - Each of the 1,024 μ-mode anchor and smoke draws is the first sample of an
      independently simulated batch of 256, instead of round 0's 4 consecutive batches.
      The global "1,024 mask draws" pin is unchanged; the number of simulated batches goes
      from 4 to 1,024.
    - Numbers (oracle, batch 256): the Monte-Carlo SD of the anchor's realized context
      fraction falls from 0.028 (measured; 0.022 predicted) to 0.0014, and of p_tgt from
      0.019 to 0.0023. Cost: under half an hour of CPU at P0; 0 GPU-h.
    - Reason: block sizes and the crop are per batch, so 4 batches carry only 4
      independent size-and-crop draws, enough to reorder the smoke grid.
20. *07 F17 — the smoke grid is near-degenerate at 8×8; selection rule:* **ACCEPT** *(user
    checkpoint, 07 §8 item 1).*
    - Oracle (7 settings, batch 256): 0.2–0.4 crop to exactly 5 context tokens in every
      batch, 0.5–0.6 to 5–8, and the realized context spans 0.078–0.170 for a nominal
      0.2–0.85. p_tgt is 0.435–0.437 everywhere.
    - Selection on `frac_unstable` (the raw count near saturation tracks exclusions);
      ties by nominal context ratio; separation > 3 pooled SE plus agreement on a
      replicate stream `rng(12346)` (a new pre-freeze constant); no separation means no
      pair and an escalation at P0. The grid itself is not edited.
21. *07 F18 — pipeline trigger read strictly:* **PIN THE STRICT READING; DEFER THE LOOSER
    ONE TO THE USER** *(07 §8 item 2).* decision-memo §5 (lines 312–315) fires only when
    the count is all-zero or all-saturated under every pre-listed secondary.
    "Saturated" is defined as every pair unstable in every draw; `mu_max` has no
    saturated state, so `degeneracy_report` sets its `all_saturated` to `null`. A looser
    definition (for example `frac_unstable` ≥ 0.99) would amend the memo, so it is the
    user's.
22. *07 F19 — binding-document conflicts:* **NAMED, NOT EDITED** (`research/question/*`
    unchanged). Each needs a marked gloss or a user ruling:
    - a. research-question.md:57 ("EMA … equivalent knobs on μ") against 07 D12;
    - b. research-question.md:62 (boundary confirmed "plus CIFAR/STL/ImageNet I-JEPA")
      against K.2 and line 17;
    - c. research-question.md:178 (θ\* calibrated on "the published home-regime boundary
      plus our CIFAR anchor") against 07 D13 Case 2, which drops the published half;
    - d. experiment-design.md:204 and :242 ("straddle / reproduce the published
      boundary on CIFAR") against 07 D13;
    - e. experiment-design.md:86–87 (pre-listed secondaries) against round 0's
      `r_tight_tilde`: **resolved** by line 3's demotion;
    - f. experiment-design.md:179 (C2 on the "token-correlation eigenspectrum") against
      07 D2's uncentred `lam` (07 §8 item 9).
23. *07 F20 — Task 5 mask tests:* **ACCEPT.** The fixed ±0.02 tolerance (about 2 SD on
    the anchor's context fraction, a 1-in-20 false failure made permanent by a fixed
    seed) becomes 4·√(SE_golden² + SE_ours²). Exact checks are added: the 256-seed size
    map, strict `> min_keep`, the batch crop, and last-sampled-first relaxation.
24. *07 F11 (r1 correction) — the anchor sampler description:* **ACCEPT.** Round 0
    described one shared `_rand` for both block sizes and an unqualified aspect range.
    Upstream draws the target size first and the context size second, each with its own
    `_rand`, and fixes the context aspect at 1 (`multiblock.py:117–124`). The `w ≥ W`
    guard and last-sampled-first relaxation (lines 68–69, 76–79) are added.
25. *07 §7 — exact count semantics (M7):* **ACCEPT.** `unstable_count` must equal the
    materialized float64 product comparison exactly; the sort + searchsorted method gets
    a boundary fix-up. The prototype's self-check finds 32 adversarial rows where testing
    t > 1/r instead would disagree.
26. *07 §7 — linear-algebra routines (M6) and `pred_side_from_matrices` (M10):*
    **ACCEPT.** `scipy.linalg.eigh` on (A + Aᵀ)/2 and `scipy.linalg.svd(…,
    lapack_driver="gesdd")` are pinned for the frozen core. The oracle test builds its
    predictor side through the same entry point that `predictor_side` must call.
27. *07 D8/D15 — aggregation and output fields (Important 8):* **ACCEPT.** Every
    statistic is computed per draw and then aggregated by a pinned rule; excluded t is
    JSON `null`; 01 §6.4's `unstable_count_eps` becomes `_eps_lo` / `_eps_hi`; the
    D10/D11 fields are named (`data_side_only`, `pred_side_only`, `pred_factor_scalar`,
    `t_bar`, `r_bar`).

### 6.3 Task 3 — candidate pool (`03-data.md` §1b; edits to 01, 05)

These are the executor's proposals, like §6.2's. Lines marked *(user checkpoint)* are
walked through with the user at Task 3 Step 6. The numbers refer to the new flags of
`03-data.md` (11–24), `01-model.md` (13–15) and `05-experiments.md` (11).

1. *03 Flag 11 — one generic patch rule (R3) and multichannel masks (R5):* **ACCEPT.** It
   reproduces the three primaries exactly, applies blind to each alternate's published
   length, and leaves no per-dataset judgment. The 12-token floor is the only free
   constant and was chosen to match the primaries.
2. *03 Flag 12 / 01 Flag 13 — FordA crop side:* **ACCEPT, and the earlier ruling in §7
   (03 #2, "no sibling pads; trailing-drop canonical") is corrected.** That check looked
   for padding but not for *which* side was cropped; 01 §2.2 still said "center-crop to
   496". 01 now drops the trailing 4, as 03 §3.1 and the Task 4 test do.
3. *03 Flag 13 — MelbournePedestrian NaN rule (R4a):* **ACCEPT.** Interpolate, fill edges
   with the nearest value, normalize afterwards; an all-NaN series becomes all zeros and
   is counted, never dropped (dropping would alter published counts; raising would stop
   the run on expected data).
4. *03 Flag 14 — SpokenArabicDigits (R4b):* **ACCEPT the rule; FEASIBILITY NEEDS THE USER**
   *(user checkpoint)*. L is the train maximum (asserted against the published 93), padding
   is after normalization, patches are per channel. The result is 299 tokens, far above
   the 64-token envelope, so the row will probably be ejected by gate-3 timing. A
   joint-channel tokenizer would fit but changes the tokenizer, so it is the user's call.
   If prep's train maximum is not 93, the abort happens at the P0 download and the row leaves
   the pool by a logged pre-freeze deviation; L is never re-pinned. Speaker leakage between
   train and val cannot be fixed (no speaker ids).
5. *03 Flag 15 — small-train alternates (900 / 1,075 train samples):* **ACCEPT.**
   `medprobe` and the μ subsample become the whole train split; the "all train splits
   exceed 2,048" claim is now primaries-only. StarLightCurves has N = 1,024 > 900, so Σ is
   rank-deficient; 07 D7 is expected to exclude those modes, which Task 11 must confirm
   and report.
6. *03 Flag 16 — exact one-hot width rule (R6):* **ACCEPT.** Ties by code order, with
   codes taken from the ARFF-declared order and `__missing__` last; the empty pool slot is
   a zero-variance coordinate that 07 D7 excludes.
7. *03 Flag 17 — MNIST not admitted:* **NEEDS THE USER** *(user checkpoint)*. No source
   matches T-JEPA's own count (67,112 against OpenML's 70,000), which is the sole reason;
   its 784 tokens are not (R2: token count is not an admission test). The
   decision must be taken before P0, because a row added later is a deviation. A related
   observation, not acted on: T-JEPA's Table 11 gives the three primaries 0.84, 1.03 and
   1.27 A100-h, so experiment-design §1's "≤ 0.5 A100-h class" does not reproduce from
   it. `research/question/*` is binding and unedited; the pilot replaces the number.
8. *03 Flag 18 — ALOI:* **ACCEPT with a loader exception and a label rule (r1).** The sparse
   ARFF makes the pinned `fetch_openml(as_frame=True)` raise, so the call is spelled out
   (`as_frame=False, parser="liac-arff"`). The numeric target means 1,000 classes cannot be
   confirmed from OpenML metadata, so Task 9 asserts integral values and exactly 1,000
   distinct ones and casts with `astype(np.int64)`, classes in ascending numeric order
   (sklearn's stratified splitter orders classes by `np.unique(y)`, so dtype changes the
   partition and the frozen μ). 128 tokens exceeds the envelope. Plan Task 9 must carry
   all of this.
9. *03 Flag 19 — Higgs id 23512:* **ACCEPT.** Pinned by matching T-JEPA's name, row count
   and feature count, since the paper gives no id. One row has 9 NaN cells, covered by the
   train-median rule.
10. *03 Flag 20 — "12-class" is 11 classes (`sc11`):* **ACCEPT the name change; KEEPING THE
    ROW IS THE USER'S CALL** *(user checkpoint)*. Its μ equals `sc35`'s by construction
    and `unknown` is 63.6% of the clips. It is in the pool because experiment-design §1
    names it.
11. *03 Flag 21 — slugs without `-` or `_`:* **ACCEPT.** Run ids and cell ids are
    delimited by those characters; Task 8's `sc35-b` becomes `sc35b`.
12. *03 Flag 22 — smoke rows, provisionally option A:* **NEEDS THE USER** *(user
    checkpoint)*. The seven settings are 07 D13's verbatim; `cifar100ctx85` must equal
    the anchor bit for bit. Option B (07 §8 item 1) would add init-scale rows; nothing in
    the pool pre-empts it.
13. *03 Flag 23 — split sizes by round_half_up:* **ACCEPT, correcting 03 §2.3.** sklearn's
    fractional sizes round up at both stages (Adult 35,165 / 3,908 / 9,769, Helena
    46,940 / 5,216 / 13,040), contradicting the pinned 35,167 / 3,907 / 9,768 and
    46,941 / 5,216 / 13,039. Jannis is now exact (60,287 / 6,699 / 16,747).
14. *01 Flags 14–15 — generic TS tokenizer and tabular width in §2.2; 05 Flag 11 —
    §4.2 item 3 points at §1b:* **ACCEPT.** Single source for the pool; 01 and 05 only
    cite it.
15. *03 Flag 24 — R2 (admission) and R9 (μ backbones per row) are new rules:* **ACCEPT R2;
    R9 NEEDS A RULING** *(user checkpoint)*. R2 is stated before any alternate was
    inspected and contains no cost test. R9 computes μ for the anchor with b2 as well,
    whereas 05 trains the anchor with b1 and b3 only. The extra row is CPU-cheap, outside
    H1–H5, and keeps Task 13 uniform, but it exceeds 05; the alternative is a Task 13
    special case for the anchor.
16. *(r1) Smoke-slug mapping:* **ACCEPT.** Each `cifar100ctxNN` slug is linked to 07's
    oracle key `smoke_c0NN` in the §1b.5 table so Tasks 5 and 13 can join them.
17. *(r1) AudioMNIST commit timing:* **ACCEPT.** μ is frozen at gate 1 from the downloaded
    files, so the commit is recorded in the manifest at the P0 download, not at gate 3.

### 6.4 Task 3b — the gate-1 checkpoint rulings (user, 2026-11-09)

The user signed off at plan Task 3 Step 6. Task 3b wrote the rulings into 07 (canonical,
§8), 01–05, and, as marked glosses only, into `research/question/*`. The rulings also
opened `results/gate-ledger.md` as entry 1. Lines 1–11 are the user's rulings. They are
not proposals, and this report does not re-adjudicate them. Lines 12–19 adjudicate the
new flags Task 3b raised while writing the rulings in.

Lines 20 onward are new in **Task 3b fix round 1** (2026-11-09). The review of the
write-in found two Important and seven Minor issues, and the user then ruled four more
items at a **second checkpoint** the same day. Lines 20–23 are those rulings (07 §8
items 12–14; ledger entry 2), lines 24–32 record the review fixes, and lines 33–38
adjudicate the flags the round raised. Earlier lines keep their text and gain closing
notes where the second checkpoint changed them.

Lines 39 onward are new in **Task 3b fix round 2** (2026-11-18). A scoped re-review of
round 1 found one decision-gated Important item, the budget test, and four Minors. The
user decided the gated items on 2026-11-18 (ledger entry 3). Lines 21, 34 and 38 gain
closing notes.

Lines 43 onward are new in the **pre-G1 docs sync** (2026-11-18). The scoped re-review of
round 2 found nothing Critical or Important. It did find three Minors and some nits, and
it named the items the user must confirm at G1. Line 39 gains a closing note. The
data-layer findings of the same sync are in §6.5.

1. *07 §8 item 1 (§6.2 lines 13, 14, 20; §6.3 line 12) — the smoke pair:* **RULED by user
   2026-11-09: option B.**
   - The two G2 runs vary the predictor init gain g ∈ {1, 2.5, 5, 10, 25, 40, 50, 100,
     250, 500}, std 0.02–10.0 (07 D13). `-mulo` is the smallest-g setting with |U| = 0 in
     all 64 draws, and `-muhi` the largest-g setting with |U| ≥ 1 in all 64. Ties are
     impossible. If no setting is zero, the user is asked at P0.
   - The 24-cell grid keeps D6, and the 7 mask rows stay in the pool, report-only.
   - Glossed in experiment-design §6 row 2.
2. *07 §8 item 2 (§6.2 lines 9, 18, 21) — the pipeline trigger:* **RULED by user
   2026-11-09: looser, plus a report-only I.8 readout.**
   - A cell is saturated iff `frac_unstable >= 0.99` (unrounded 64-draw mean) and zero iff
     `unstable_count == 0`. The trigger fires iff all 24 cells are saturated or all 24 are
     zero (07 D9, `degeneracy_report.json`).
   - The `_eq` fields use s_max = 1 per draw. They are never in the trigger or any test.
   - Kept for the record: under the strict reading the trigger was unreachable at D6.
     Worst-draw t_min is 3.009 / 3.583 / 1.855 > 1 and max r ≥ 1, so |U| ≥ L_valid
     everywhere.
   - Glossed in decision-memo §5 and experiment-design §6.
3. *07 §8 item 3 (§6.2 line 2) — the primary pairing:* **RULED by user 2026-11-09:
   paired Eq. 51 primary.** Upstream's sorted count is filed report-only on
   `cifar100__b1/b2/b3` as `upstream_sorted_count`, `upstream_sorted_total` and
   `upstream_sorted_frac` (07 D1 recipe).
   - *Fix round 1 (M3, line 22):* the ruling's "anchor cell only" is the anchor **row**,
     three cells, anchor × b1/b2/b3, consistent with line 11's anchor μ for all three
     backbones. **Confirmed by user 2026-11-09**, with the report-only status and no
     requirement to tie to 1,507 / 147,072.
4. *07 §8 item 4 (§6.2 lines 5, 8) — realized mask moments and p_tgt:* **RULED by user
   2026-11-09: confirmed.**
5. *07 §8 item 5 (§6.2 line 13) — θ\* units:* **RULED by user 2026-11-09: `frac_unstable`
   units.**
   - Glossed in research-question H2. Calibrated on the tabular boundary plus the Case 1
     pair, θ\* = 0.
   - Two-stage: the rule at gate 1, the value at gate 3 only if G2 passes (07 D13;
     04 §7.3).
   - *Superseded by line 20 (second checkpoint):* the units stand. The calibration,
     θ\* = 0 and the two-stage freeze are replaced by the per-domain median, frozen at
     gate 1.
6. *07 §8 item 6 (§6.2 line 15) — oracle, not transcription:* **RULED by user 2026-11-09:
   approved.** Glossed in experiment-design §2.
7. *07 §8 item 7 (§6.2 line 17) — "published boundary":* **RULED by user 2026-11-09: the
   paper's tabular boundary (Fig. 4) plus the 07 D13 pair.**
   - Glossed in experiment-design §6 and research-question H2.
   - Applied in 04 §7.3, 05 P1 and G2, and 02 §9.
8. *07 §8 item 8 (§6.2 line 19) — independent-batch masks and the `rng(12346)` replicate:*
   **RULED by user 2026-11-09: confirmed.** The deferred minors are fixed in 07 D3 and D13:
   - a fresh `rng(12345)` per pool row and a fresh `rng(12346)` per replicate setting;
   - "same ordering" is defined exactly;
   - the paired SD of the per-draw differences is used;
   - the replicate costs ≤ 40 min of CPU.

   The replicate now serves only the report-only mask grid.
9. *07 §8 item 9 (§6.2 line 22f) — C2's spectrum:* **RULED by user 2026-11-09: the
   centred, not standardized, covariance of the same subsample.**
   - Field `lam_centred`. μ stays uncentred.
   - This is a ruling against experiment-design §5's "token-correlation", which carries
     the gloss.
10. *§6.3 line 7 (03 Flag 17's observation) — the TAB "≤ 0.5 A100-h" restriction:*
    **RULED by user 2026-11-09: replaced by the pilot-timing rule.**
    - Glossed in experiment-design §1 and §6 row 10, research-question §1, and
      decision-memo §4.1, §4.2 change 1 and §5 trigger 2.
    - P5 budget risk: ≈ +47 h (+59 h with scratch), for a planned total of ≈ 224–236 h
      against the 180 h target.
    - *The extra glosses* (research-question §1; decision-memo §4.1, §4.2 change 1 and
      §5 trigger 2): **confirmed by user 2026-11-09** (second checkpoint, line 22). They
      stay.
    - *Corrected in fix round 1 (I1, line 24):* "within the 240 h cap" holds for the
      matrix only. With the reserve-funded LR sweeps (15–20 h) and continuations (5–8 h),
      committed spend is ≈ 244–264 h, **over** the 240 h cap, and G3's ≤ 180 h test
      fails as planned. The user's degradation rule (line 21) now decides.
11. *§6.3 lines 4, 7, 10, 15 — the pool:* **RULED by user 2026-11-09: as listed.**
    - MNIST stays out; `spokenarabicdigits`, `aloi` and `sc11` stay in.
    - Anchor μ uses all three backbones (the R9 superset is accepted).
    - Jannis's exact counts are confirmed.
12. *07 Flag 21 — P0 CPU ≈ 2.5 h (pessimistic) instead of "under 1 h":* **ACCEPT.** 0
    GPU-h. The init-gain rows are computed like any pool row, with no cache, which keeps
    the bit-equality check meaningful. Plan Task 14 Step 5's estimate is superseded.
13. *07 Flag 22 / 02 Flag 10 — how the init-gain grid is built:* **ACCEPT.**
    - The grid is upstream's own `MASTER_SCALES` from 0.02 up, not invented.
    - A gain on the frozen draws makes the classification a deterministic function of
      r_max (07 D13's bracket table).
    - Scaling only `in_proj` and `out_proj` keeps the trained init equal to the μ record.
      It is a stated deviation from upstream tabular.
    - The LayerNorm caveat and large early losses are recorded, not tuned around.
14. *07 Flag 23 / 04 Flag 9 — θ\* = 0 makes H2's classifier constant at D6:*
    **ESCALATE TO THE USER (noted, not ruled).**
    - Every primary cell has `frac_unstable` > 0, so H2 predicts "positive" in all 24
      cells. Balanced accuracy is then 0.5 in every two-sign domain, and H2 is decided
      before any GPU run unless it is underpowered.
    - The rulings were written in as given. A remedy would amend binding text and needs
      the user before gate 1.
    - **Resolved by user 2026-11-09 (second checkpoint, line 20):** θ\* is the
      per-domain median `frac_unstable`. The constant-classifier fact stays on record in
      07 D13 and 04 §7.3.
15. *07 Flag 24 / 01 Flag 16 / 05 Flag 12 — the ruled trigger and readout written into the
    contracts:* **ACCEPT.** `degeneracy_report.json`, `smoke_pair.json`, the CSV's four new
    columns and `pred_init_gain` are named field by field (07 §7).
16. *07 Flag 25 — the upstream sorted count:* **ACCEPT.** It changes only the pairing, so it
    is not expected to reproduce 1,507 / 147,072. It uses the SVD's s² in place of
    `eigvalsh(W_pᵀW_p)`, equal to rounding above the absolute floor.
17. *07 Flag 26 / 03 Flag 25 — C2 on `lam_centred`; ten init-gain pool rows:* **ACCEPT.**
    - The pool is 37 rows and the CSV 77 lines.
    - `cifar100pis0002` must equal `cifar100` bit for bit, apart from role-specific
      fields.
18. *07 Flag 27 — replicate seeding and the paired readout:* **ACCEPT.** It is report-only
    and selects nothing.
19. *07 Flag 28 — plan interfaces superseded by 07 §7:* **ACCEPT; the controller must carry
    it.** Task 11's `predictor_side(…, gain=1.0)` and `degeneracy_report` fields, Task 13's
    CSV columns and `smoke_pair.json`, Task 14 Step 7's trigger, and Task 14's creation of
    `results/gate-ledger.md` (it now exists; P0 appends) all follow 07, not the plan text.
    - *Extended in fix round 1 (I2, line 25; 07 §7.1, Flag 31).* The controller must also
      carry:
      - Task 11: `data_side_from_x(x, m_mean, m_outer)` replaces
        `data_side_from_sigma(sigma, …)`, because `lam_centred` needs X. `DataSide` gains
        `lam_centred`, `a_all` (all N eigenvalues of Σ₁₁, clamped at 0) and `gamma_data`
        (Σ_X1's singular values), with shapes and order as in 07 §7.1. There is a new
        helper `centred_covariance(x)`. `PredSide` gains `p_tgt`, `overlap` and
        `spectral_radius_over_smax`. `upstream_sorted_count(ds, ps)` and
        `h2_theta_star(summaries, domain_cells)` are new.
      - Task 12: it consumes `DataSide.lam_centred`, not `DataSide.lam`, and calls
        `c2_spectral_slope(ds.lam_centred)`.
      - Task 13: 30 CSV columns, ending `theta_star_domain, h2_predicted_positive`; null
        is an empty field and a bool is `true`/`false`; θ\* is computed before any file
        is written.
      - Task 14: `preregistration.md` quotes the three θ\* values.

20. *Second checkpoint — H2's θ\* (07 Flag 23 / 04 Flag 9, line 14):* **RULED by user
    2026-11-09 (second checkpoint): θ\*_dom = the per-domain median `frac_unstable` of the
    primary cells, from μ alone, frozen at G1.**
    - It replaces the smoke-pair calibration. G2's pair stays as the μ-collapse sanity
      check only.
    - Written into 07 D13, D15, §7 and §7.1, 04 §7.3, 05 §4.2 and G1–G3, 01 §6.4 and 02 §9.
      It is glossed on research-question H2 and decision-memo §4.2 change 4.
    - The executor's pins: the cell sets 9 / 6 / 9, the unrounded means, `np.median`,
      `>=`, no recomputation, and the two field names (line 33).
21. *Second checkpoint — the G3 budget degradation rule (I1):* **RULED by user 2026-11-09
    (second checkpoint): "If the gate-3 pilot projects over 180 h, drop to 2 tabular
    slots first (still ≥ 2 datasets per domain), then cut LR-sweep breadth"; pre-registered
    and outcome-blind.** (Corrected in fix round 2: round 1 quoted this as "total spend",
    which was the controller brief's paraphrase, not the user's words.)
    - The full rule and the re-stated budget table are in 05 G3. It is glossed on
      experiment-design §1, §4 and §6, research-question §1 and decision-memo §4.1, §4.2
      change 1 and §5 trigger 2. The ledger's open items carry it.
    - The executor's pins are at line 34.
    - *Completed by the user on 2026-11-18 (line 39):* the two-threshold test and the cut
      order.
22. *Second checkpoint — confirmations:* **RULED by user 2026-11-09 (second checkpoint):
    the extra glosses stay (line 10), and the upstream sorted count stays report-only on
    the three anchor-row cells and need not tie (lines 3 and 16).**
23. *Second checkpoint — downloads:* **RULED by user 2026-11-09 (second checkpoint):
    downloads start early, in the background, as each loader passes review.** No spec
    text changes. The ledger records it under the Task 14 notes.
24. *Review I1 — budget headroom:* **FIXED.** Every "within the 240 h working cap" now
    states the reserve items and the 244–264 h committed spend: the experiment-design §6
    gloss (a new marked gloss, original kept), 05 G3, 07 §8 and the ledger (entry 1, by
    its one-time revision note).
25. *Review I2 — plan interfaces for the new fields:* **FIXED** in 07 §7.1, which
    supersedes plan Tasks 11 and 12 where they differ. The carry list is in line 19 and
    07 Flag 28.
26. *Review M1 — the ledger's commit base:* **FIXED.** Entry 1 now names `d25760a` on
    `phase1-p0` (parent `2714991`), cherry-picked from worktree commit `0662e59` (based on
    `09b8d7f`).
27. *Review M2 — gloss markers:* **FIXED.** The row labels in experiment-design §6 now
    follow the bold marker, so `grep` on the marker finds every gloss.
28. *Review M3 — "anchor cell only":* **FIXED** (line 3; 07 D1).
29. *Review M4 — the predictor's final LayerNorm:* **FIXED.** 01 §4.4–§4.6 pin pre-norm
    blocks plus a final LayerNorm(d_pred) before `out_proj`, as in I-JEPA and upstream
    (`vision_transformer.py:228`, 284, 287). 07 D6's caveat now says the realized scale is
    ≈ g, and would be between g and g² without the norm.
30. *Review M5 — the smoke runs' own init:* **FIXED.** Each G2 run logs its step-0 |U|
    from its actual torch W_out·W_in in `step0_mu.json` (02 §1.8; 05 G2; 07 D13 caveat
    4).
31. *Review M6 — "the user's call":* **FIXED.** 05 G1 and 07 D9 cite plan Task 14 Step 7.
    The decision memo says "Switch … if any of these fires".
32. *Review M7 — H2 wording:* **FIXED** in 07 D13's superseded block. H2 "failed in every
    domain where it could be scored", and the edge rule and the underpowered clause
    could only change which non-pass verdict it got.
33. *07 Flag 29 / 04 Flag 10 — θ\* details:* **ACCEPT.** `>=` is forced by the median
    rule: with `>`, saturation would empty the positive class. It supersedes "exceeds θ\*"
    in the first H2 gloss, and the second H2 gloss records that.
34. *07 Flag 30 / 05 Flag 13 / 03 Flag 26 / 02 Flag 11 — the degradation rule's executor
    pins:* **ACCEPT, with one point for the user to confirm.**
    - Accepted: the slot cost, the byte-order tie-break, the existing 2-point grid, and
      the SC rule nested in each level.
    - For the user: the **all-in reading of "total spend" (R2)**. It matches the ruling's
      words and decision-memo §4.3's "≥ 60 h true reserve", and it is the only reading
      under which step 2 can ever act. But it also means SC-A no longer fits even at
      planning rates. Under R1, matrix rows only, the rule's choices would be L0-A,
      L1-B and L1-B in the three scenarios.
    - *Corrected and settled in fix round 2 (line 39).* "It matches the ruling's words"
      was wrong. The ruling says "projects over 180 h", and "total spend" was the
      controller brief's paraphrase. The real reason for the all-in reading was that the
      checkpoint question had framed the overspend all-in. The user then chose neither
      R1 nor R2 but a two-threshold test.
    - Final status:
      - all-in P ≤ 180 h: superseded;
      - SC nesting: user-approved;
      - slot cost and tie-break: executor pin, accepted by the controller;
      - the L2 grid {3e-4, 1e-3}: reuses 05 §5.3, user-approved.
35. *07 Flag 31 — §7.1 signatures:* **ACCEPT; the controller must carry it** (line 19).
36. *07 Flag 32 — the step-0 record:* **ACCEPT.** It is a diagnostic only, never a re-seed.
37. *01 Flag 17 — the final LayerNorm:* **ACCEPT.** It is a recipe fact, and the
    parameter counts are unchanged at their precision.
38. *Pre-existing gap carried, not fixed:* the exact rule by which G3 picks the 3
    tabular IDs "from pilot timing" among the filed rows is still not pinned. It predates
    this round. It is in the ledger's open items. *Pinned in fix round 2 (line 41).*
39. *Fix round 2 — the budget test and the cut order:* **DECIDED by user 2026-11-18.**
    - *The test.* G3 passes iff both (i) the projected training matrix (rows 1–14) is
      ≤ 180 h and (ii) the all-in projection (the matrix plus the LR sweeps and the
      fixed-horizon continuations) is ≤ 240 h. This supersedes round 1's all-in-≤-180
      reading.
    - *The order.* Degradation walks the levels in order until both hold, with
      SpeechCommands shrinking first: SC A → B → C nests inside each level. Then the
      costliest tabular slot is dropped (ties by byte order), then the 2-point sweep
      {3e-4, 1e-3} applies. L2 stays live because it lowers (ii).
    - *Written into* 05 G3, §5.3, §5.5, §5.6 and §8.2; 03 §6 and Flag 26; 02 §4.2, §9 and
      Flag 11; 07 §8 item 13 and Flag 30; the ledger (entry 3); 00-PROJECT; and new
      2026-11-18 marked glosses beside each round-1 gloss in experiment-design §1, §4 and
      §6, research-question §1 and decision-memo §4.1, §4.2 change 1 and §5 trigger 2.
      The round-1 glosses are kept, and the new ones mark them superseded.
    - *Re-stated table* (05 G3): L0-A at planning rates (matrix 176.9 h, all-in
      196.9–204.9 h), and L1-B at Table 11's rates (matrix 161.3 / 167.7 h). L2 is not
      reached in any scenario.
    - *Corrected in the pre-G1 docs sync (line 45):* "L2 stays live" overstated it. L2
      is effectively unreachable.
40. *Re-review Minor 3 — `>=` and one-sided classes after gate 3:* **FIXED.** 04 §7.3
    now scopes "both classes non-empty" to the frozen 9 / 6 / 9 set. It pins the
    one-sided case after a drop, swap or SC choice: scored as filed, balanced accuracy
    exactly 0.5, cannot pass, counts toward falsification, and θ\* is not recomputed.
    *Superseded 2026-11-18 (the user's G1 decision, line 47 item 3; §6.5 line 25):* the
    domain is excluded, not scored as filed.
41. *The TAB ID rule (re-review, out of scope, pin before G1):* **PINNED as an executor
    pin, for user confirmation at the G1 checklist** (05 G3; 03 §1b.2).
    - The primaries stand.
    - A primary is replaced only if it is infeasible even at L2-C. Its replacement is the
      next feasible alternate in §1b order (`higgs`, then `aloi`), each with its own
      timing run.
    - If none remains, the primary is dropped, and that drop counts as L1's.
    - *Confirmed by the user at the G1 checklist, 2026-11-18 (line 47 item 1).*
42. *Re-review Minors 2, 4 and 5:* **FIXED.**
    - Minor 2: the pin status is now worded the same way in every file (line 34's final
      status).
    - Minor 4: 00-PROJECT states the two-threshold test with both figures.
    - Minor 5: "top/bottom of the range" is defined as the named items' planning range,
      and research-question H2's "< 12 of 24" gets a 2026-11-18 gloss for the 21-cell
      case.
43. *Round-2 re-review Minor 1 — the TAB ID trigger miscounted:* **FIXED** (05 G3
    step 3, 05 Flag 14; 03 §1b.2, 03 Flag 27). The trigger now fires when fewer than two
    feasible tabular rows remain. The old condition, "two primaries infeasible and only
    one replacement", still leaves {remaining primary, the replacement} = 2 datasets.
44. *Round-2 re-review Minor 2 — the audio download-failure replacement was ill-posed:*
    **FIXED** (03 §1b.2, 03 Flag 27).
    - `sc35b` and `sc35c` are reserved for §6.
    - `sc11` shares `sc35`'s clips, so it fails with it.
    - `audiomnist` has no eligible replacement.
    - 03 now says so, and that audio at one dataset fires the pilot-budget trigger
      (decision-memo §5 trigger 2).
45. *Round-2 re-review Minor 3 — L2 is effectively unreachable:* **CORRECTED** (05 G3
    level 2 and "What the table says", 05 Flag 14; 07 §8 item 13 and Flag 30; line 39;
    ledger entry 4).
    - A measured 3-point sweep over 25 h already gets the 2-point grid at every level
      (05 §5.3), and L2 then equals L1.
    - L2 can change the choice only if the sweep is ≤ 25 h and the continuations exceed
      ~35 h, and then it saves ≤ 8.3 h.
    - The rule is unchanged.
    - The controller tells the user.
46. *Round-2 re-review nits:* **FIXED, or RECORDED where the file is binding.**
    - 02 §9: the over-long line from round 2 is reflowed.
    - 07 §8 item 13: the supersession note now also covers the fourth bullet's "first
      combination with P ≤ 180 h".
    - research-question H2: the 2026-11-18 gloss garbles experiment-design §1's
      sentence ("lets the pilot change 'never the count, domains, or thresholds'"). A new
      marked gloss quotes the sentence correctly and states that the "absolute 12"
      reading is the executor's (line 47).
    - experiment-design §6, 2026-11-18 gloss: "a paraphrase in the executor's brief"
      should read "the controller brief". The file is binding, so its text is left as
      written and recorded here. The paraphrase was the controller's, as 05 G3 and
      ledger entry 3 say.
47. *The G1-checklist confirmations (for the user, at plan Task 14 Step 7; ledger
    entries 4 and 5):* **DECIDED by the user, 2026-11-18** (AskUserQuestion, at the G1
    checklist). Five answers:
    1. *The TAB ID rule* (line 41, as corrected by line 43): **confirmed.** It stands as
       written in 05 G3 and 03 §1b.2.
    2. *H2's absolute 12 after a drop* ("< 12 of 21"; research-question H2 glosses):
       **confirmed.** The 12 is not rescaled.
    3. *One-sided-domain scoring after a gate-3 drop, swap or SC choice* (04 §7.3; line
       40): **EXCLUDE.** The domain is not scored and is reported as untestable after G3,
       like the edge rule. This **replaces** the "score as filed" pin (§6.5 line 25).
    4. *The time-series span length* (§6.5 line 11): **confirmed.** ℓ ~ Geometric(1/4)
       conditioned to [1, 8]. The conditioned distribution's mean is ≈ 3.11, and the placed
       spans differ further after overlap rejection and trimming (01 §3.2).
    5. *The AudioMNIST licence, recorded as MIT* (§6.5 line 10): **confirmed.** The
       licence swap rule does not trigger.
    The decisions are written into 04 §7.3 and Flag 13, 03 Flags 35 and 38, 05 Flag 16, 01
    Flag 19 (the edited span bullet), two marked research-question and experiment-design
    glosses, and ledger entry 5. A sixth decision, the minimum of 2 scored domains, was
    made later the same day (line 30).

**Still open after the checkpoint** (not on its list):
- 07 Flag 19a: research-question.md:57, "EMA rate, mask ratio, and predictor scale are
  equivalent knobs on μ", against D12.
- 07 Flag 19b: research-question.md:62, the boundary "confirmed … plus CIFAR/STL/ImageNet
  I-JEPA", against K.2.

Both still need a user ruling or a marked gloss before the paper quotes them.

### 6.5 Phase-1 implementation findings (data layer, μ core and controls)

Added 2026-11-18 in the pre-G1 docs sync. These come from Phase 1 Tasks 5 and 7–9 (masks,
the time-series loaders, the audio loaders, the tabular and CIFAR loaders). Each finding
was ruled by the controller, or accepted by that task's review, before this round. This
section records the ruling against the flag that the round wrote into each doc. Line 11
was the one item that also needed the user (§6.4 line 47); the user confirmed it on
2026-11-18. Lines 13 and 14 were added later the same day by Task 12 (the H5 controls).
Lines 15–24 were added by the pre-G1 docs batch 2 (the Task 10 and Task 11 rulings, the
frozen-set ruling, C3's CSV fields and the data-helper review). Lines 25–27 were added by
batch 3 (the user's G1 decisions, the reader path, the clean-room review of 07). Lines
28–31 were added by batch 4 (the outcome-blind exclusion trigger, the clean-room tokenizer
review, the user's minimum of 2 scored domains, the clean-room mask review). Lines 32–35
were added by batch 5 (the pre-freeze closure, then the user's answers to its eight
questions and the P0 saturation decision, then the first and second reviews' fixes). Lines
36–37 are the final whole-branch review and the manifest-against-tag preflight check.

1. *03 Flag 28 — ALOI target repair (03 §2.3):* **ACCEPT** (review-verified in sklearn
   1.9.1's source). The sparse path's `np.empty` target leaves class 0 uninitialised.
   The loader re-reads the target from the same cached ARFF with sklearn's vendored
   `_arff`, starting from zeros, and cross-checks it against sklearn's `y` on every
   stored cell. The label rule is unchanged.
2. *03 Flag 29 / 06 Flag 10 — stdlib download paths for CIFAR-100 and SpeechCommands:*
   **ACCEPT as a recorded deviation** from `VISION_BACKEND = "torchvision"` (and from the
   `SPEECHCOMMANDS` download).
   - The bytes are the same: CIFAR's pinned sha256 `85cd44d0…77a7` and md5
     `eb9058c3…`, which equals torchvision's.
   - The tar members are whitelisted, and nothing is unpickled before the sha256 check.
   - The downloads are resumable on a slow link.
   - The backend pins stay.
3. *03 Flag 30 — R6 codes follow the declared order:* **ACCEPT** (controller ruling after
   the Task 9 review).
   - The codes follow `nominal_value`, not the sorted, observed-only order.
   - Unused declared levels keep their codes.
   - `__missing__` is last, and only where a NaN occurs.
   - Observed ⊆ declared is asserted.
   - n_levels_train is the number of codes with a train count > 0.
4. *03 Flag 31 / 06 Flag 11 — the raw-hash scope for OpenML rows:* **ACCEPT** (controller
   ruling).
   - The `raw_digest` hook pins the decompressed ARFF plus a canonical projection of the
     data-defining metadata. Qualities are excluded, and `(file_id, md5_checksum)` are
     pinned per row.
   - Other domains are unchanged.
   - Why: publisher-editable OpenML metadata must not force an alternate-slot event on
     a fresh checkout.
5. *03 Flag 32 — §7 layout, the array keys, the download status:* **ACCEPT** (documentation
   now matches the code and `data/`).
   - The layout is one raw directory per slug.
   - The arrays are `x`, `y` and, for tabular, `cat`, read through `load_arrays`.
   - All 20 raw trees were on disk on 2026-11-18, raw ≈ 5.6 GB.
6. *01 Flag 18 — tabular token order:* **ACCEPT** (controller ruling).
   - The order is `numeric_columns`, then `categorical_columns`, each in manifest order.
   - μ is invariant to a consistent token permutation.
   - Only B2's tabular convolution sees the order, and only Adult mixes the two kinds.
7. *03 Flag 33 / 06 Flag 12 — the time-series fetch path:* **ACCEPT** (controller ruling,
   Task 7 fix round).
   - aeon parses only.
   - The download is Zenodo record → `fetch_url` → size and md5 → both splits parsed →
     TOFU.
   - Why: aeon 1.6.0's downloader truncated 5 of 9 datasets without any error, and TOFU
     had pinned the truncated hashes.
8. *03 Flag 34 — the time-series disk use, the z-norm ε, ragged MelbournePedestrian:*
   **ACCEPT** (controller rulings deferred from Task 7).
   - Disk is 347 MB, not ~50 MB.
   - The z-norm is `(x − mean)/(std + 1e-8)`, and a constant series (`ptp == 0`) maps
     to exactly 0.
   - The test series of lengths 9 and 21 are NaN-padded to 24 and filled by R4a. No
     frozen μ moves.
9. *06 Flag 9 — the "Adding a dataset" paragraph (06 §2.1):* **ACCEPT.** It documents the
   registry contract and adds no rule. It was pending since Task 6.
10. *03 Flag 35 — the AudioMNIST licence is MIT* (`LICENSE` in the fetched repository,
    © 2018 soerenab): **RECORDED**, and **confirmed by the user at G1, 2026-11-18** (§6.4 line 47, item
    5). The licence swap rule does not trigger. This closes 03 Flag 6 and §7's 03
    resolution 6.
11. *01 Flag 19 — the time-series span length (01 §3.2):* **ACCEPT as the controller's
    reading; confirmed by the user at G1, 2026-11-18** (§6.4 line 47, item 4).
    - "Truncated to [1, 8]" means conditioned. The nominal mean is 1/p = 4, and the
      realized mean is ≈ 3.11.
    - 01 §3.2 now spells out the trim and redraw rules as `masks.py` implements them.
    - experiment-design §2 has a marked gloss that reads "executor reading — for user
      confirmation at G1".
    - 03 §3.1's "clipped to the sequence" refers to the sequence boundary and does not
      conflict.
12. *07 Flag 33 / 03 Flag 36 — the anchor's p_tgt is 0.428373 exactly, not ≈ 0.435:*
    **ACCEPT** (the Task 5 review's analytic derivation).
    - *The derivation.* The 4×3 target block has probability 17/33 and the 3×3 block
      16/33; this was enumerated over all 2²⁴ float32 u. Under the float64 u that `masks.py`
      draws, P(4×3) = 17/33 to within 1e-16, and the float32 value differs by 1.4e-8, so
      0.428373 holds for both. The union coverages are
      0.393285 and 0.461398.
    - *The oracle's 0.4353.* It is one 40-batch size mix (25 of 40 batches drew 4×3,
      +1.4 SD), and the seven grid settings share it.
    - *What P0 files.* The pinned stream gives 0.42589.
    - *Knock-ons.* No conclusion changes: t_min ≥ 2.56 (0.4255/0.166; 07 Flag 40) and
      t_eq,max ≥ 4.3 are both > 1.
      The band edges move by 1.6–2.2%, so the tolerance becomes "within about 2.5%". The
      bracket is unchanged.
    - *The record.* Oracle numbers are kept and labelled. Appendix A.4's `P_TGT` (0.4353)
      is annotated. §6.2 line 20's "p_tgt is 0.435–0.437 everywhere" is the oracle's
      figure and is left as the record of what was proposed.
13. *04 Flag 11 — C3 is quoted from arXiv:2606.03338, and its free choices are pinned (04 §6.1,
    P1–P13; Task 12):* **ACCEPT as the executor's pins, with P12 replaced by the controller's
    ruling (fix round 1).** C3 files the slope m always and d = 1/(1 − m) only when m < 1
    (otherwise null), and H5 ranks C3 by m (04 §7.5), because the review showed that plain
    outliers give m ≥ 1 (04 §6.1 table G), which falsified the first version's "extreme case
    only" rationale for raising. The other load-bearing pins are P1 (repeated rows count once),
    P4 (the inclusive endpoint) and P8 (explicit sparse edges, against scipy's dense
    zero-as-no-edge rule). The test tolerances come from 04 §6.1's measured bias table,
    because the paper reports no numeric accuracy.
14. *04 Flag 12 — C3 averages 8 subsamples per size (04 §6.1 P5; Task 12 fix round 2):*
    **ACCEPT as the controller's ruling, recorded as a deviation from the paper's
    Algorithm 1.** Every size n < N gets 8 independent subsamples from the one pinned
    generator (sizes ascending, repeats 0…7 within a size), n = N uses the full set once,
    and the fit is OLS of the per-size mean ln L on ln n. The why: Algorithm 1's single
    draw left C3 with a seed CV of up to 16%, a handicap that would make H5's win over it a
    strawman. Averaging is the conservative choice against our own hypothesis. Measured
    (04 §6.1 table H): the SD of m fell by 0.24–0.47 (geometric mean 0.33) against the
    expected 1/√8 = 0.354, with means unchanged within noise. The test tolerances were
    re-derived from the new table A, and the P12 test moved to 3 outliers at 1,000 (table
    G′). Cost: about 4× the CPU per call (about 15 s at 2,048 × 3,072), 0 GPU-h. Revert by
    `C3_REPEATS = 1` before the freeze if overruled.
15. *01 Flag 20 / 02 Flag 12 — the input stage's pins: the learned tables' init, the channel
    embedding, the tabular bias (01 §4.2, 02 §1.8):* **ACCEPT** (executor pins; the controller
    ruled on the init).
    - The positional, channel and mask vectors and the mask query use `trunc_normal_(std 0.02,
      a = −2, b = 2)`. Every other module keeps torch's default init. This follows the I-JEPA
      convention.
    - μ reads only `init.pred_proj`, so none of it can move a filed prediction.
    - The channel embedding covers every multichannel TS row (PenDigits 2 × d_fam, alternate
      SpokenArabicDigits 13 × d_fam). "PenDigits only" predated the alternates.
    - The tabular per-token `Linear(width_t → d_fam)` keeps its bias, FT-Transformer style.
16. *01 Flag 21 — embedding-stage figures, §8 totals, the parameter report (01 §4.4, §4.5, §8):*
    **ACCEPT** (controller ruling; the built models are the evidence).
    - "Embedding stage ≤ 0.03 M" was a derived estimate. Jannis has 31,104 (B1) and 41,728
      (B3). The component rows are the spec, and the figure is corrected at §4.4 and in the §8
      table.
    - The 64-token totals are B2 4.20 M and B3 6.10 M (built 4,199,168 and 6,103,296), not
      4.21 M and 6.11 M.
    - `prereg/recipes-v1.csv` has no Arm-S head column, unlike the §8 table. The code is
      unchanged and §8 says so.
17. *01 Flag 22 — B2's 1D convolution crosses the channel boundary (01 §4.5):* **ACCEPT**
    (controller ruling).
    - The convolution runs over the flat token sequence, so PenDigits tokens 7 → 8 share a
      kernel window.
    - Why: every family consumes the same tokenizer output (§4.2), and dilation 8 over 16
      tokens spans the channels anyway.
    - No effect on μ. It falls under 01 Flag 6's limitation sentence.
18. *01 Flag 23 — the benchmark network differs from the pinned one (01 §4.4):* **ACCEPT as a
    recorded difference** (controller ruling).
    - `bench_gpu.py` used ReLU and no final LayerNorm. §4.4 pins GELU and a final LayerNorm.
    - The difference is negligible: 384 LayerNorm parameters and one elementwise activation.
    - The benchmark script is not changed.
19. *01 Flag 24 / 05 Flag 15 / 06 Flag 13 — the frozen set is the computed import closure
    (01 §6.6 item 7, 05 §4.2 item 1):* **ACCEPT** (controller ruling).
    - The set is the transitive in-repo import closure of `jepa_mu.mu.*`, plus `configs/mu/**`,
      `configs/backbones/**`, `data/tokenizers.py` and `data/masks.py`. It is computed by
      `jepa_mu.mu.verify.frozen_paths()` (Task 13), not hand-listed.
    - Why: `models/recipes.py` turns the hashed YAML into μ's d_fam, pred_dim and std. Left
      out, the hostile-re-run claim fails.
    - `verify` reports a closure file the manifest omits as UNLISTED.
20. *07 Flag 34 — `n_modes` and `n_excluded` (D8, D15, §7):* **ACCEPT** (controller ruling
    after the Task 11 review).
    - Both count (k, ℓ) pairs. `n_modes` = mean_i(n_valid_data · L_valid,i), which is
      `frac_unstable`'s denominator, and `n_excluded` = N · d_fam − `n_modes`.
    - Both are in the cell JSON, so the CSV is a pure projection of the cell files. D15 gains
      rows for them and for the CSV's identity, C1, C2 and hash fields.
21. *07 Flag 35 — `side_ablations(cells, grid_cells)`, the geometric mean's order, and what
    raises (D10, D11, D8):* **ACCEPT** (controller ruling).
    - The grid is passed explicitly, so the anchor and every non-grid row stay out of t̄ and r̄.
      Non-grid rows file their backbone's grid T_b, whose s is asserted bit-identical.
    - exp(mean(log v)) over grid cells in sorted `cell_id` order, (draw, mode) row-major within
      a cell. r̄ concatenates per grid cell, so each data side enters three times. It is
      value-equivalent to once, and the per-cell form is the one built and filed.
    - The geometric mean raises on any value ≤ 0 or non-finite (a silent r̄ = 0 would file
      every C5 as 0).
22. *07 Flag 36 — `degeneracy_report(…, n_expected=24)` (D9, §7):* **ACCEPT** (controller
    ruling).
    - `n_expected` is a fixture-only keyword. The real run uses 24, as the θ\* 9 / 6 / 9 check
      is skipped only under `--fixture`.
23. *07 Flag 37 — the predictions CSV has 31 columns; C3's fields (D15, §7; Task 12 fix round
    1):* **ACCEPT** (controller ruling; the C3 rule itself is lines 13 and 14).
    - `c3_mst_slope` (m) is appended after `h2_predicted_positive`. `c3_mst_id` keeps its place
      and holds d = 1/(1 − m) when m < 1, and is empty (JSON `null`) otherwise.
    - D15's cell JSON gains `c3_mst_slope`, `c3_mst_id` (nullable) and `c3_n_distinct`.
    - H5 ranks C3 by m (04 §7.5). Flag 28's "30 columns" is superseded.
24. *03 Flag 37 — the OpenML metadata projection gains `format` and `is_row_identifier`
    (03 §8.2 check 1; the data-helper review, commit `89b2ad3`):* **ACCEPT** (controller ruling;
    documentation now matches the code).
    - Both fields define the data: `format` from the description, `is_row_identifier` per
      feature. The qualities, tags and status stay out of the hash.
    - `metadata_projection_sha256` takes a new value for every OpenML row, so a manifest written
      under the narrower projection must be regenerated. No array-side rule changes.
25. *04 Flag 13 — a domain whose predictions are all one class after a gate-3 drop, swap or
    SC choice is excluded (04 §7.3, Flag 10's pin replaced; the user's G1 decision, line 47
    item 3):* **DECIDED by the user, 2026-11-18.** *The trigger was narrowed the same day
    by line 28: it reads the filed predictions only, not the resolvable cells.*
    - The domain is not scored, gets no balanced accuracy or CI, and is reported as
      untestable after G3, worded like the edge rule. θ\* is not recomputed.
    - The edge rule left three consequences implicit, and 04 §7.3 item 3 now states them. An
      excluded domain has no CI, so it counts toward neither side of "≥ 2 domains" in the
      falsification clause. Its resolvable cells still count toward the absolute 12 of
      "underpowered". The pass test runs over the scored domains, and the verdict reports
      their number. These are the executor's statement of what the edge rule already
      implies, so they change no past reading.
    - Why exclusion: a constant prediction scores 0.5 by construction and carries no
      evidence about μ, and the rule is fixed before any outcome. The rejected alternative,
      "score as filed" (BA = 0.5, point CI, cannot pass, counts toward falsification), is
      recorded in §7.3.
    - The user then decided that H2 needs at least 2 scored domains (line 30).
26. *01 Flag 25 / 03 Flag 38 / 05 Flag 16 / 06 Flag 14 — μ reads training data through the
    frozen `mu/reader.py` (01 §6.6 item 7, 03 §7, 05 §4.2 item 1, 06 §2):* **ACCEPT**
    (controller ruling, Task 13 fix round 1; commit `71d63f4`).
    - The reader is train-only (no path to val, test or the split files), needs only numpy and
      the standard library, and checks every file's sha256 against the dataset manifest before
      using it.
    - `data/registry.py`, `data/splits.py` and sklearn are no longer in the frozen closure,
      which `frozen_paths()` computes as 21 files. Why: the registry route would have made any
      later data-layer fix fail Phase 2's `verify --hash-only`. The bytes stay pinned,
      because the manifests carry the sha256 values and the manifests are frozen.
    - Training and evaluation still use `registry.load_arrays`. Only μ's path changed.
27. *07 Flag 38 — clean-room clarifications F1–F14 (D1, D2, D5, D6, D8, D11, D13, D15, §7,
    §7.1; the clean-room review, commit `f837ea6`):* **ACCEPT** (controller ruling;
    documentation now matches the code).
    - An implementation of μ written mostly from 07, without the μ code, its tests or its
      goldens, matched production on all 49,469 cell values of the 30 fixture cells at
      `%.12g`. It also matched on `degeneracy_report.json`, `smoke_pair.json` and the CSV.
      The independence has limits, which the audit report states:
      - The oracle also read 01 §6, 03 §1b and §5, 04 §6, the configs and the fixtures.
      - It imported production's `tokenizers`, `masks` and `recipes`, so it did not check
        those. They have their own clean-room checks (tokenizers: line 29; masks: done, faithful (line 31;
        `docs/audits/cleanroom-masks-2026-11-18.md`)).
      - Its choices A2 and A4 were steered by docstrings.
      - The fixture never reaches D1's boundary, c_k < 0, the multiblock mask, the
        mixed or escalation smoke-pair cases, or the audio rows. A re-run on an extended
        fixture is pending.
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
    - 04 §6 should mirror 07 §7.1's new "C1 and C2, as built" paragraph (F11). It now does
      (04 Flag 14).
    - Source: `docs/audits/cleanroom-mu-estimator-2026-11-18.md`, §2–§5.
28. *04 Flag 13 (narrowed) — the one-sided exclusion's trigger is outcome-blind (04 §7.3
    items 2 and 5; line 25):* **DECIDED by the controller, 2026-11-18, interpreting the
    user's G1 decision (line 47 item 3).**
    - A domain is excluded as untestable after G3 only when **its filed predictions over
      its post-G3 scored cells are all one class**. The G3 ledger entry records it before any
      grid run.
    - A domain whose post-G3 predictions are two-sided, but whose *resolvable* cells all
      carry one predicted class, is **scored as filed**: BA = 0.5, CI {0.5}, it cannot pass,
      and with ≥ 6 resolvable cells it counts toward falsification.
    - Why: the user's question was "if a gate-3 choice leaves the prediction one-sided". The
      two rules are not symmetric: in the edge rule a *true* class is empty and BA is
      undefined, while an empty *predicted* class leaves BA defined at 0.5. A trigger that
      fires after outcomes could only remove a domain that would fail, a one-directional
      rescue.
    - The first version of line 25, ledger Entry 5 and research-question's G1 confirmation
      gloss said "resolvable cells". The G1 entry (Entry 6, written at the freeze) carries
      a "Correction of Entry 5" section, and a research-question gloss corrects the gloss.
29. *01 Flag 26 / 03 Flag 39 — clean-room tokenizer clarifications (01 §2.2–§2.3; 03 §1b.1,
    §1b.2, §1b.4, §3.3, §7):* **ACCEPT** (controller ruling; documentation now matches the
    code).
    - An independent implementation of `tokenizers.py`, written from 01 §2, 03 §1b, §3 and
      §7, 07 D2 (lines 585–664), the data manifests and the real train arrays (opened
      read-only; no μ computed; not from 01 and 03 alone), matched production byte for
      byte on all 37 pool slugs and 8 synthetic tabular manifests. No production defect was found, and no rule or μ byte changes.
    - The spec was underdetermined in 12 places. The two with the largest μ effect were the
      image layout (stored `(n, 3, 32, 32)`; tokens (row, col, channel) → 48; 8×8 grid
      row-major) and the spectrogram layout (row-major (mel, frame)). Both were pinned only
      in the Phase-1 plan and the module docstring. They are now in 01 §2.2.
    - Also fixed: 03's "realized widths are written to the manifest" (false: `spec_for`
      derives them from `train_level_counts`), 03's "embedding lookup" (contradicted the
      one-hot rule), and 03's stale `fetch_openml` clause.
    - Fix 5 of the report targets 07 D2 and is not in this change.
    - Source: `docs/audits/cleanroom-tokenizers-2026-11-18.md`, §2–§4.
30. *04 Flag 13 / §7.3 item 3 — H2 needs at least 2 scored domains:* **DECIDED by the user,
    2026-11-18** (AskUserQuestion, at the G1 checklist).
    - If fewer than 2 domains are scored after the edge rule and the one-sided exclusion
      (line 28), H2 is declared **underpowered**: it is reported as underpowered, never as
      support.
    - It mirrors the falsification clause's "≥ 2 domains", and it closes a vacuous pass.
      Without it H2 could pass on one scored domain, or on none when all three are excluded,
      and falsification cannot fire with fewer than 2 CIs.
    - Recorded in 04 §7.3 and Flag 13, and in a research-question gloss that also separates
      the three authors (the user's minimum, the controller's trigger, and the executor's
      statement of the edge rule's consequences).
31. *01 Flag 27 / 03 Flag 40 / 04 Flag 15 — clean-room mask clarifications (01 §3.2; 03
    §1b.4; 04 §7.6):* **ACCEPT** (controller ruling; documentation now matches the code).
    - An independent implementation of `masks.py`, written from the specs alone, matched
      production on all 37 rows: 32 bit-exact under `rng(12345)` × 1,024 draws, and the 5
      tabular rows bit-exact once it used `rng.permutation(F)[:k]`. 321 distributional tests
      and 459 invariant checks found no defect. The anchor p_tgt is 0.4258880615 (spec
      0.42589). Source: `docs/audits/cleanroom-masks-2026-11-18.md`, §4 to §7.
    - *What the paper may claim.* The mask **distribution** can be re-implemented from the
      spec alone. The **pinned values** (the 1,024-draw moments, `mask_moments_sha256`, the
      anchor p_tgt 0.42589) can be reproduced only by the hashed module under the `uv.lock`
      numpy (2.3.5, PCG64). The spec states distributions and supports, and 8 of the 19
      ambiguities left the exact stream open. 01 §6.6's hostile re-run is a re-*run*, so it
      is unaffected.
    - Written into 01 §3.2 (the numpy calls, the whole-pair redraw, the stream statement,
      the summary mark, the 3×3 or 4×3 wording) and 03 §1b.4 (clipping, corner order,
      permutation prefix). Fix 18 of the report is the float64 note on line 12's derivation
      of 0.428373 ("enumerated over all 2²⁴ float32 u"), added there.
    - *04 §7.6.* The H2 row of the verbatim table now points at the user's minimum of 2
      scored domains (line 30).
    - *Carried by 07 Flag 40 (the clean-room agent's):* fixes 12 to 17, mainly D13's
      multiblock call order (u_pred then u_enc as float64, top then left, one-value ranges
      consume nothing, the per-batch interleaving), the §7 `masks.py` API row, the 40-batch
      range wording and the t_min bound (0.4255/0.166 = 2.56 > 1). Fix 19 (the untracked
      methods draft) is the paper-drafting side's.
    - No rule changes and no μ byte changes.
32. *02 Flag 13 / 01 Flag 28 / 06 Flag 15 — pre-freeze closure, 2026-11-18 (class A pins from
    the closure register; user answers Q1–Q8 pending):* **ACCEPT** (controller ruling that
    every gap the frozen protocol needs is pinned before the freeze).
    - *Source.* `docs/superpowers/phase2-prep/closure-register.md`, §3. It was synthesized
      from three spec-gap audits, `audit-02-training.md`, `audit-04-evaluation.md` and
      `audit-05-06-experiments-engineering.md` (same folder). Each audit found places where
      two careful implementers of the same spec would write different code. The register
      sorts them into class A (executor pin), B (interpretation), C (budget or gate) and D
      (defer), and puts every B and C item to the user in 8 questions.
    - *Applied in this batch (class A, no dependency on an answer).* 02 §1.1–§1.6, §2.2,
      §6.2, §7.1–§7.3, §8 and §9 (A15, A17–A21, A23–A26, A28–A32, A34–A36), 06 §2, §6.2, §7.3
      and Flag 5 (A35, A36, A54), the row 23 note above (A56), and marked glosses on the
      research question, the experiment design and the decision memo (A21's ED note, A57,
      A58, A60, A61, A62(a), A63). 01 §4.1's OOM fallback sentence follows 02 (A21).
    - *Not applied.* Orders that wait for a user answer: A16, A22 and A27 (Q4, Q7), A59
      (Q3), A62(b) (Q7), A64 (Q8). A33 and the `diverged` enum are in the prereg and 05,
      which other rounds own. The sweep-cost figures in 02 §4.2 wait for Q7 (A03).
    - *Gloss placement.* The marked glosses are appended at the end of each binding file,
      not inline, so that the line numbers the register's pointers use (RQ:96, RQ:101)
      stay put.
    - *What changed for a hypothesis.* Nothing. Every pin is a training, logging or
      accounting choice, or a restatement of text the binding files already decide. No
      class B item was found among the orders applied. The report lists one near miss
      (A15's warmup clause).
    - No rule changes and no μ byte changes.
33. *02 Flag 14 and the glosses of 2026-11-18 — user answers to closure Q1–Q8 (all option
    1), 2026-11-18; P0 saturation finding → freeze as filed + disclose, with
    `frac_unstable_eq` as an exploratory secondary:* **DECIDED by the user, 2026-11-18**
    (AskUserQuestion; the options are those of closure-register §1).
    - *The eight answers, each the register's recommended option.* Q1 H2's "scored" domain
      is non-excluded with ≥ 6 resolvable cells, and the verdicts run underpowered →
      falsified → pass → not supported. Q2 "CI includes v" is read as "lower bound ≤ v", for
      H1 and H2. Q3 the hybrid resolvability interval (bootstrap SE, Welch t quantile). Q4
      Arm P's sweep picks by validation linear-probe accuracy, and every endpoint reads the
      online encoder. Q5 the H3 and H4 package (L2's failure test, the EMS estimator, the
      H3b ordering). Q6 H5 scores Δρ = ρ_μ − |ρ_control|. Q7 the tabular time-cap, the
      full-protocol P1 pass, Arm P projected at its epoch cap, and validation as written.
      Q8 the G2 statistic, the 10 GPU-h escalation, the late trigger (finish the grid if the
      projection is ≤ 300 h and disclose the 240 h breach), and that every fallback switch is
      the user's ruling.
    - *Where they are written.* 02 §1.2, §1.6, §4.2 and Flag 14 (A16, A22, A27, Q4, Q7).
      Marked glosses, appended at the end of the file: `research-question.md` (Q1, Q2, Q3
      with the A59 correction of "≲ 1 pt by design", Q5, Q6, and one scope note),
      `experiment-design.md` (Q7: row 10 and reserve item (b); Q4 at the tuning-parity
      sentence), `decision-memo.md` (Q8, the switch is the user's ruling) and
      `research/constraints.md` (Q8, the late trigger spends the 20% margin only when the
      projection is ≤ 300 h). 04, 05, 07 and the prereg carry their halves in their own
      rounds.
    - *What did not change.* No threshold paragraph of the research question changes. The
      glosses are readings of text that did not say what to compute, and each names the
      sentence it reads.
    - *The P0 saturation finding (user decision, 2026-11-18, 16:05 UTC).* The real-data μ run
      found μ near saturation at the filed init (primary `frac_unstable` 0.7065–1.0), so H1's
      count tracks the mode count and H5 is likely to fail in time series. The formal
      pipeline trigger did not fire. The user chose **freeze as filed and disclose**: every
      hypothesis and statistic stays exactly as pre-registered, the observation is recorded
      verbatim in the prereg's "observed at freeze time" section, and the already-computed
      equilibrium readout `frac_unstable_eq` (0.38–0.76) is labelled an **exploratory
      secondary** with no confirmatory status. The GPU plan is unchanged. Source: the
      progress record and the P0 logs (`docs/audits/p0/`). The prereg text is another round's.
34. *02 Flag 14 / 06 Flag 15 — docs batch 5 review r1 fixes (2026-11-18):* **ACCEPT**
    (controller rulings R-a to R-g, in `.superpowers/sdd/2026-11-09-phase1-p0-mu-freeze/docs-batch5-fix-brief.md`;
    the G1 confirmations are added).
    - *Rulings.* R-a: a full-data undefined Spearman drops the domain for both μ and the
      control, and a replicate with no defined domain is discarded and counted (04 and an RQ
      gloss). R-b: the tabular time-cap divides 1.6 GPU-h by the projected epoch time,
      measured ÷ D. R-c: an Arm S P1 pilot that hits its ceiling without a plateau is
      projected at 100% of cap_S. R-d: the validation draw index d is 0 to 7, not a dataset
      index. R-e: if the user refuses amendment 1 at G3, G3 applies the next ladder level.
      R-f: P1 spend counts toward test (i). R-g: a swapped-in tabular alternate gets a
      3-family timing pass before its time-cap.
    - *Written by this round (docs agent).* R-d and R-b in 02 §1.6 and §1.2; A38's fit
      count, A43's MRR wording, A13's checkpoint text and the reserve wording in 02; the
      Q8 late trigger, A05's derived-config preflight, the reserve wording and the stream
      hygiene in 06; an RQ gloss for R-a, ED glosses (A43, R-b) and a DM correction (§5, not
      §4.3). R-c, R-e, R-f and R-g are 05's, and R-a's CI wording is 04's.
    - *G1 confirmations added (executor readings, not user decisions):* R-b, R-c, R-e, R-f,
      R-g, and R-a's two consequences. They are marked "for user confirmation at G1" where
      they are written.
    - No threshold or hypothesis changes.
35. *03 Flag 41 / 02 and 06 flags — docs batch 5 fix round 2 (2026-11-18):* **ACCEPT**
    (controller rulings; `.superpowers/sdd/2026-11-09-phase1-p0-mu-freeze/docs-batch5-fix2-brief.md`).
    - *03 §3.4.* The pilot-budget trigger fires automatically, but the switch to the
      fallback is the user's ruling (Q8), not "pre-registered, not a judgment call".
    - *Labels and units.* R-a is a **controller ruling (reading of the user's Q6 bundle
      B21) — for user confirmation at G1**, and an RQ gloss corrects the earlier label.
      R-b's unit is "≈ 1.6 h per run (× the slot's runs)" (02 §1.2, an ED gloss). R-f counts
      P1 spend once, inside test (i), and test (ii) adds only the sweeps and continuations
      (05 carries it). The RQ's "post-G3 scored cells" means "post-G3 grid cells" (a gloss).
    - *Stale wording.* The 02 old A22 bullet is marked superseded by the review r1 bullet,
      06 Flag 3 is marked superseded by A13, and the retrieval-audit name follows A43 in 02,
      06 and `docs/paper/outline.md` (two places). ED glosses cover "63 h reserve" and
      "switch to the fallback".
    - *Other owners.* The analysis_id table and the R-a label in 04 Flag 16 are 04's.
    - No threshold or hypothesis changes.
36. *06 Flag 15 — final whole-branch review, 2026-11-18:* **ACCEPT** (controller ruling).
    No Critical finding, and the P0 numbers are unaffected (P0 ran under `uv run --frozen`).
    I2, M3 and M4 become Phase-2 requirements in 06: a preflight check of the installed
    package versions against `uv.lock` (numpy, scipy, threadpoolctl, pyyaml, torch,
    scikit-learn), `uv run --frozen` for every μ or `verify` call, no import of
    `jepa_mu.mu.predict` by Phase-2 code (with a test), and `env -i` plus the pinned
    variables for future `verify` runs. No rule changes.
37. *06 Flag 15 — the manifest-against-tag preflight check (06 §7.3):* **ACCEPT**
    (controller ruling, recorded in the gate ledger with the prereg round 3). The Phase-2
    preflight compares sha256(`prereg/MANIFEST-v1.sha256`) with the value in the
    `prereg-v1` tag message, or the newest amendment tag's message after an amendment, and
    refuses on mismatch. This closes `verify`'s delete-and-delist blind spot (prereg §19) for
    automated launches, not only for auditors. No rule changes.

---

## 7. Phase-2 implementation findings

Added 2026-11-19 by Phase 2's Task 16a, following the plan
`docs/superpowers/plans/2026-11-19-phase2-train-stack.md`. Phase 2 built and CPU-tested the
training and evaluation stack and generated the P1 configs; it spent **0 GPU-h**. Each line
below adjudicates one flag that the Phase-2 docs round wrote into 02, 05 or 06.

How to read these lines:

- **Who ruled.** The rulings are the plan's R1–R20 and the controller's `Ruling:` lines in
  the Phase-2 ledger (`.superpowers/sdd/2026-11-19-phase2-train-stack/progress.md`, a local
  working file; "ledger :N" is its line N, and the file is append-only). Most were made while
  a task's review was open, and that review either reproduced the problem or checked the fix.
  This section records the rulings against the flags. It is not a fresh, independent red-team
  pass.
- **What is still the user's.** Three rulings read frozen prereg text: R5, R6 and R9. They
  are **ACCEPT, pending the user's review** (`docs/superpowers/phase2-user-review.md`
  item 2), and so is R16 (item 3). If the user rejects one, it becomes an amendment-0 entry
  (`prereg/amendment-0-g1-confirmations.md`, tag `prereg-v1.0.1`) before any GPU run. The
  TensorBoard drop reads `constraints.md` line 60 and is user item 8.
- **What was a contract, not code.** The epoch loop and its fix round, Arm S, `runner.run`'s
  `main`, the queue and the smoke tool were not all merged when items 1–12 were written, so
  those lines adjudicate the *contract* in the rulings. All of it is merged now
  (`phase2-train`), and Task 16c re-read the docs against it; items 13 onward adjudicate the
  rulings made after Task 16a, and the §9 residual on doc drift is closed.
- The binding hierarchy is unchanged. No binding research file, prereg file, config or
  gate-ledger entry was edited, and no hypothesis, threshold or μ byte changed.

1. *02 Flag 15 — the data path (02 §1.3, §8.4 inv. 2):* **ACCEPT** R7 (a stateful,
   checkpointed stream-1 generator; the stale "regenerated from f(run_seed, epoch)" wording
   is corrected, and no value changes). **ACCEPT** the two ledger rulings: memory pinned
   only for a CUDA target (ledger :60, since pinning creates a CUDA context) and the `fork`
   start method (ledger :86, copy-on-write sharing of ≈ 348 MB of SC tokens). R6 (4
   persistent workers that only gather rows) is **ACCEPT, pending the user's review**
   (item 2); its cost if wrong is speed only, because a test shows the batches do not
   depend on the worker count.
2. *02 Flag 16 / 05 Flag 20 — stopping and `stopped_by` (02 §1.6, §1.7, §2.2, §7.3; 05 §5.4,
   §6.2 row 18):* **ACCEPT** R11: a closed seven-value enum, and the Arm S priority
   plateau > compute_cap > hard_ceiling, so that the censoring flag counts only runs the
   cap actually cut. **ACCEPT** R10 (divergence also fires on a non-finite gradient norm,
   before the optimizer step). R5, W_ep = ceil(W/spe), is **ACCEPT, pending the user's
   review** (item 2; prereg §16.4 item 13). Only a tabular time-cap above 60 epochs that is
   not a multiple of 20 can produce a fractional W_ep, and then the stop epoch moves by at
   most 1.
3. *02 Flag 17 — checkpoint, resume and the epoch boundary (02 §8.3, §8.4 inv. 5, §8.6):*
   **ACCEPT** R8 and the Task 6 review rulings (ledger :79, :90): rotate only a CRC-valid
   `last.pt`, since the review reproduced the loss of the only good copy; report
   `loaded_from`; exit 4 for an identity refusal and exit 6 for a corrupt checkpoint, with
   no fallback and nothing deleted. **ACCEPT as a contract** the §8.6 order (ledger :113,
   :118, :135, :136): the row before the checkpoint; the stop-time durations in the `stop`
   event; `mediators.jsonl` never rewritten. R9 (cut back, then append, and `events.jsonl`
   never cut) is **ACCEPT, pending the user's review** (item 2). Its cost if rejected is a
   log-format amendment. *Re-read against the merged loop in Task 16c (02 Flag 20):* the
   code follows the contract; the §8.6 diagram lost a "wait for pending snapshot writes"
   step that never existed and gained the `primary` record of the stop phase.
4. *02 Flag 18 — seeds and the sweep (02 §7.3, §4.2):* **ACCEPT** R3 (P1 cell id = 1000 + the
   prediction row; jepa 0, sup 1, rand 2; the smoke pair keys on 1009). The parked item
   (ledger :71: the sweep's "probe seed 0 only" needs a `run_protocol` entry point) is
   **DEFERRED to Phase 3** as a requirement. No P1 run sweeps.
5. *02 Flag 19 / 06 Flag 16 — TensorBoard dropped (02 §1.7; 06 §1.2, §4, §8.3):* **ACCEPT
   (R2), pending the user's reading of `constraints.md` line 60** (item 8). `uv.lock` is in
   the gate-1 manifest, so adding the package would fail PF05 on every launch until an
   amendment, and no analysis ever read TensorBoard. Line 60's binding clause, "local, no
   hosted tracking services", still holds. If the user reads the TensorBoard mention as a
   requirement, the remedy is an amendment that re-locks with `tensorboard` added, plus a
   new P1 baseline.
6. *05 Flag 18 — the `-shape` suffix (05 §2.3):* **ACCEPT** R4. Without it, a shape run and a
   plateau pilot would share a run id. The re-bench is a `bench` queue row outside the
   run-id grammar. The cost if wrong is a rename.
7. *05 Flag 19 — P1 as built (05 §2.4, §3, P1, G2):* **ACCEPT** R12–R15, R19 and the configs
   (51 `p1a` configs now and 8 `p1b` pilots later; `MANIFEST-p1` never re-hashes the other
   phase's files, per the Task 2 review at ledger :76; no derived layer). **ACCEPT** the G2
   verdict as exactly the frozen statistic (ledger :114): the slope's point count is a
   non-gating note, and an uncomputable statistic is a fail. **ACCEPT** the re-bench charged
   per attempt, with a setup failure charging nothing (the Task 13 review, ledger :65).
   R16 (the anchor B3 shape run and the eval-timing pass) is **ACCEPT, pending the user's
   review** (item 3). Compute: P1 ≈ 15.6 GPU-h estimated (10.4 + 5.2; 5.2 % of 300), with
   VRAM ≤ 1.82 GiB against the 3.3 GiB ceiling.
8. *06 Flag 17 — runit, elogind, no NTP (06 §8.1, §8.2):* **ACCEPT as measured facts**
   (digest 06 §0, 2026-11-18): there is no systemd; `LidSwitchIgnoreInhibited=yes` means a
   `sleep` inhibitor does not stop a lid-close suspend; `zzz` bypasses every inhibitor; no
   NTP daemon runs (≈ 328 s skew at G1, gate-ledger Entry 6); the driver and kernel changed
   on 2026-11-12, with no hold set. **ACCEPT** the mandatory `--lid {inhibit,allow}` flag
   (R18). The policies are the user's (items 4–7). Whether polkit grants
   `handle-lid-switch` is **open**: the first P1 action checks it.
9. *06 Flag 18 — supervision (06 §4, §8.1):* **ACCEPT as a contract**:
   - R17's exit codes and R18's supervision rules: `CLOCK_MONOTONIC` heartbeats from the
     loop's main thread; a suspend is never an attempt; the counter resets on checkpoint
     progress; the backoff; one writer at a time for `status.json`; manual start.
   - The Task 14a review rulings (ledger :120–:123, :129): a signal mask from launch to
     the launch record, which closes a reproduced double-trainer race; a per-run `flock`;
     the child records its own exit code for an adopted child.
   - Every attempt is charged, including the lost ones.

   *Superseded in part (item 16):* the signals are held by temporary handlers and replayed,
   not masked, because a blocked mask is inherited across exec.
10. *06 Flag 19 — preflight and fingerprint (06 §1.3, §7.3):* **ACCEPT**:
    - The Task 12 review rulings (ledger :74, :75, :89): PF05 runs
      `--frozen --offline --no-sync` and is evaluated last, because the review found that
      a syncing `uv run` repairs drift before PF06 can see it.
    - PF01 counts ignored files and hidden index entries.
    - cuDNN's version is read from package metadata, so the queue never creates a CUDA
      context.
    - R19: a P1-start baseline after the hold decision, and P1 configs checked against
      `MANIFEST-p1`.
    - A controller check on the merged tree (ledger :101, fake `nvidia-smi`, no GPU) saw
      PF01–PF10 pass and PF11 fail only for the expected missing baseline.
11. *06 Flag 20 — the test suite hides the GPU (06 §7.1, §7.2):* **ACCEPT** (ledger :62).
    The root cause was measured: a CPU `AdamW.step()` creates a CUDA context whenever a GPU
    is visible. `CUDA_VISIBLE_DEVICES=""` in `conftest.py`, plus a session-end assertion, is
    preferred over patching a private torch check. The slow two-process resume test stays in
    `make check` (ledger :133). `tools/smoke.py` needs `--i-confirm-gpu` for CUDA.
12. *06 Flag 21 — smaller as-built facts (06 §2.1, §4, §5.2, §6.3, §8.3):* **ACCEPT**:
    - the Phase-2 module list
    - the log-line mechanics (the Task 5 review, ledger :37, :49)
    - `probe_set_hash` = the sha256 of the `medprobe` file (ledger :134)
    - the sidecar's field names, `nounits`, `TZ=UTC` and "never `-c`" (D18)
    - the disk watchdog's footprint limit (warn 50 GB, halt 58 GB), because the free-space
      rule cannot fire on a disk with ≈ 450 GB free (D12)
    - Phase 2's GC of `prev.pt` only

**Added 2026-11-19 (Phase 2, Task 16c: the rulings made after Task 16a, against the merged
code on `phase2-train`).** Each line adjudicates one ledger ruling made after the Task 16a docs
round, and names the doc flag that now describes it (02 Flag 20, 05 Flag 21, 06 Flags 22–23).
The same caveat holds: these record controller rulings, most made with a review open; they are
not a fresh red-team pass. No binding research file, prereg file, config or gate-ledger entry
was edited.

13. *02 Flag 20 — Arm S's ceiling (02 §1.7, §2.2; ledger :160, ruling T10 c1):* **ACCEPT**. The
    loop's ceiling is `horizon.max_epochs`, and `SupArm` refuses a compute-capped config unless
    `max_epochs = 3 × schedule_epochs` (prereg/preregistration.md:2030). The P1 pilots' ceiling
    is the slot's planned epoch cap (prereg/preregistration.md:2259), so the loop must not
    compute 3 × itself. **Requirement for Phase 3:** the grid's S-config generator writes that
    value whenever it sets `compute_cap_gpu_s`.
14. *(tests only) — the one-thread pin (ledger :161, ruling T10 c2):* **ACCEPT**. Task 9's
    micro-batch gradient test pins torch to one thread, because fp32 summation order depends on
    a thread count that earlier tests change. No doc text depends on it.
15. *02 Flag 20 — what Arm S's tests cover (02 §2.2; ledger :162, ruling T10 c3/c4):*
    **ACCEPT**. The compute cap is tested in-process only, since CPU "GPU-seconds" are wall
    clock and differ between processes; the resume case uses an injected fixed epoch time. Raw
    test-split accuracy is not computed (R15). `cap_residual_s` is **DEFERRED to Phase 3**.
16. *06 Flag 22 — how the queue holds signals (06 §8.1; ledger :141, the 14a deviation):*
    **ACCEPT** temporary handlers that catch and replay SIGINT, SIGTERM and SIGHUP from launch to
    the launch record, instead of the plan's `pthread_sigmask`. *Why:* a blocked mask is
    inherited across fork and exec (verified, `SigBlk 0x4003`), so every trainer would have
    ignored the queue's hang-kill SIGTERM. The double-trainer race stays closed; SIGKILL is
    covered by the run lock (item 29). Item 9's "signal mask" is superseded.
17. *06 Flag 22 — the test-only preflight skip (06 §8.1; ledger :170, :180, :189, ruling 14b
    I1):* **ACCEPT**. The skip is honoured only on the CPU and outside `<repo>/runs`, never
    forwarded by the queue, and marked in `meta.json`, on stderr and in `events.jsonl`; any
    other use is `PREFLIGHT-FAIL TESTSKIP`. RUNDEV refuses a device change, a CUDA start after a
    skipped one, and (the 14b re-review minor, fixed in 15b) an unreadable `meta.json`.
18. *02 Flag 20 — run-wide peak VRAM (02 §8.2; ledger :181, ruling 14b I2):* **ACCEPT**. The
    checkpoint counters carry the running maximum, and the outcome is max(restored, this
    process). *Why:* P1 picks the micro-batch against 3.3 GiB from this number, and a replayed
    stop reported only the replaying process's peak. The checkpoint gains one key with no
    version bump; no checkpoint existed outside tests.
19. *05 Flag 21 — bench flags (05 P1; ledger :182, ruling 14b M1):* **ACCEPT**. Each
    `BENCH_COMMANDS` entry declares the operational flags its tool accepts; the eval-timing
    tool takes `--device`, `--data-root` and `--runs-root`, the re-bench `--budget`.
20. *06 Flag 22 — corrupt data is a refusal (06 §8.1; ledger :183, ruling 14b M3):* **ACCEPT**.
    A `data.registry.IntegrityError` while loading exits 3 with cause `data_integrity`, which
    blocks the queue. *Cost if wrong:* one fewer retry.
21. *06 Flag 22 — status-only lags (06 §8.1; ledger :171, :184, rulings 14b c2, M2/M5):*
    **ACCEPT**. `status.json`'s `cuda_gpu_s` may lag by about one epoch's metered seconds plus
    the throttle on exits 4/5/6 (the cap clock is the checkpoint's); M5 concerns only a
    hand-restart of a finished run.
22. *06 Flag 22 — the smoke mode (06 §7.2, §8.1; ledger :176, :206, rulings 15b r1, M3/M4/M6):*
    **ACCEPT** `--smoke-steps N`: in-memory `max_steps = N` and `force_epochs (1,)`, legal only
    in a resolved run directory under `<repo>/runs/smoke`, recorded and guarded in `meta.json`,
    never emitted by the queue, refused by `analysis.p1`. *Why:* the first GPU contact must
    pass the real preflight and RUNCFG on the committed configs.
23. *06 Flag 22 — how the CPU rehearsal ran (ledger :177, ruling 15b r2):* **ACCEPT**. A scratch
    driver used `run_queue`'s launch and preflight seams, with the children on the CPU-only test
    skip, because PF11 cannot pass before the user records the baseline. *Not covered:* the
    real preflight through the queue (covered by the Task 14b tests and the fake-`nvidia-smi`
    check of item 10).
24. *(rehearsal only) — the smoke pair in the rehearsal (ledger :178, ruling 15b r3):*
    **ACCEPT**. `-muhi` was added beside `-mulo`, so `g2_verdict` had its pair.
25. *06 Flag 22 — GPU determinism in the smoke (06 §7.1, §7.2; ledger :197, :203, rulings 15b C4,
    I1):* **ACCEPT**. The two-process resume test gains a `[cuda]` case, run by the smoke
    through `pytest -m gpu` with a JUnit report (a skip is not a pass), sequentially (one CUDA
    trainer at a time on the 4 GB card), recorded as `determinism_gpu`, and gating the pass.
26. *06 Flag 22 — wait for the killed group (06 §7.2; ledger :198, ruling 15b C3):* **ACCEPT**.
    Child 2 starts only once child 1's process group is empty, so its PF10 never sees a
    dying context.
27. *06 Flag 22 — smaller smoke rulings (06 §7.2; ledger :199, :204, :205, :207, rulings 15b
    C1/C2/C5, I2, M5):* **ACCEPT**. spe 175 for the anchor (45000 // 256; the addendum's 352
    was wrong); no thread cap in `child_env` (a CPU-only matter); the rehearsal's limits; partial
    results survive a crash or Ctrl-C (`pass` false); the up-front `--preflight-only` gate; CUDA
    Ctrl-C attempts and the probe child are charged.
28. *06 Flag 23 — one unreproduced CPU divergence (06 §7.1; ledger :187, :194, :195):* **OPEN
    RISK, ACCEPT** the ruling. Two identical CPU training processes once differed in the last
    bit under load, with the RAM-backed `/tmp` 92 % full; 96 fresh processes and 20/20 test runs
    were clean afterwards. A failed MKL work-buffer allocation silently changes SGEMM bits
    (`MKL_CBWR` does not prevent it), but the trigger was not shown. The bitwise test stays
    unchanged, with no masking. GPU training uses cuBLAS, which the smoke checks; the CPU
    evaluation work shares the exposure. Mitigation: keep `/tmp` well below full. The user's
    kernel-log check is review page item 9.
29. *06 Flag 22 — the residual queue races (06 §8.1; ledger :142, :143, :153, :214):* **ACCEPT
    as residual, with the consequence the final whole-branch review corrected (its parked
    item (d))**. The run lock is the child's first act, and a locked child exits 3 without
    writing. If the queue is SIGKILLed between a launch and its launch record and a human
    restarts it within the child's ≈ 1–2 s interpreter startup, reconcile can launch a second
    child. The lock guarantees never two trainers; but if the *first* child wins the lock, the
    queue reads the second's RUNLOCK exit as a refusal, writes `blocked` into `status.json`
    while the first child is alive (two writers), halts, and that run's GPU time is never
    charged. The earlier note ("one extra counted attempt") understated it. *Fix, if ever
    needed:* treat RUNLOCK as "adopt the holder". Separately, a hand-started run in the
    sub-millisecond before a launch can leave a `status.json` for a human (ledger :143).
30. *02 Flag 20, 05 Flag 21 — the Task 16a report's rulings (ledger :148–:151):* **ACCEPT**. The
    timing configs record `epoch_cap` (c2a); Arm S at its ceiling records `hard_ceiling`, which
    Phase 3's `results.csv` maps to `epoch_cap` (c2b); R16's eval-timing pass is the queue row
    `p1-evaltiming` (c2c); the ledger is copied into `docs/superpowers/ledgers/` at the end
    (c3, the controller's step).
31. *06 Flag 22, 05 Flag 21 — the Task 14b concerns (ledger :172, :173, rulings 14b c3, c5):*
    **ACCEPT**. `p1-evaltiming` writes no heartbeat and is charged its wall time to `row1/eval`,
    under the bench timeout; the four docs discrepancies are the ones Task 16c fixed.
32. *02 Flag 20 — the Task 9 and Task 10 fix-round minors (ledger :139, :164):* **ACCEPT**. EMA
    momentum holds at m_end past S; `validate(on_batch)` beats once per validation batch;
    a non-finite logit makes Arm S's top-1 NaN, so `diverged` can fire.
33. *06 Flag 22, 02 Flag 20 — the final whole-branch review (ledger :214–:217):* **ACCEPT** its
    rulings; their code fixes landed after the first docs commit, and the docs were re-read
    against them. (I1) The smoke counts each
    shape's `determinism_warning` events, records them as `determinism_warnings` (count and
    distinct messages), and fails on any nonzero count; a failure is a finding for the user
    (accept the residue with a ledger entry, or replace the op). *Why:* the GPU bitwise test
    covers only two Arm P FordA configs. (M1) A replayed stop's checkpoint time is read from
    the stopping checkpoint's event. (M2) `tools/runqueue.py --device cpu` refuses the default
    ledger `results/budget.csv` (exit 2). (M3) A crashed or timed-out `--preflight-only` child
    is reported as a crash, not a refusal (`tools/smoke.py` exit 4). Merged as `ece8fcc`. (M4) **DEFERRED to the user, as a documented manual
    procedure:** P1 has no scripted micro-batch fallback (review page item 12).
34. *05 Flag 21 — which weights the R16 eval-timing pass loads (05 P1; controller ruling on the
    Task 16c report):* **ACCEPT** `primary.pt` (best-epoch weights) in place of R16's "final
    checkpoints", because the timing does not depend on the weight values (`analysis.p1`
    `eval_timing` docstring), and only seconds are kept.

---

## 8. Flag resolutions, by document

### 00-PROJECT.md
1. *72-cell vs 24:* confirmed; decision-memo glossed in place (§2.4 #33). Paper says 24.
2. *Gate order:* confirmed — gate 1 (μ freeze, the predictions) precedes the pilot;
   gate 3 (grid composition) follows it. The workflow task text's summary was wrong;
   00-PROJECT's reading stands.
3. *Inferred filenames:* verified against the directory; repo map updated to the actual
   set.

### 01-model.md
1. *Predictor param counts:* ruled **depth/dim binding**; counts corrected in the
   binding table itself (§2.4 #30). 01's arithmetic independently confirmed.
2. *PenDigits patch length 1 → 16 tokens:* **approved**; matches 03; enters gate 1.
3. *FordA center-crop to 496:* **approved** — but note 03 pins dropping the **trailing**
   4 samples while 01 says "center-crop"; for 500 → 496 the difference is 2 samples of
   offset and immaterial to spectra; the *implementation* follows 03's trailing-drop
   (simpler, already stated as "first 496 samples"). 01's table cell is read as "crop to
   496" with 03 §3.1 canonical on which 4 samples go.
4. *Context-interface asymmetry:* **framing confirmed**; now stated in the paper's
   threats item 6 (outline §7).
5. *B2 = conv over the embedded token grid:* **confirmed** — the family-independence of
   μ's data-side term is decisive; a raw-spectrogram B2 would break H3's factorization
   test by construction.
6. *B2 tabular feature order:* **confirmed** as the design's choice; limitations
   sentence added to outline §7 item 6.
7. *Mixer token-mix hidden 128 / B2 GroupNorm as executor pins:* **approved** —
   low-stakes, recipe-level, correctly G1-frozen; GroupNorm is additionally load-bearing
   for the b128 OOM fallback (batch-size-independent stats).

### 02-training.md
1. *Uniform-probe readout for Arm S:* **confirmed** (§2.2 #11); 05 brought into line.
2. *Fixed-horizon re-reads from reserve:* **confirmed**; now named in experiment-design's
   budget verdict (§2.4 #32).
3. *No-augmentation policy:* **signed off.** Either-arm augmentation would unmatch arms
   or change the JEPA objective's semantics; the transplant literature under test is
   largely augmentation-free; the "weak supervised baseline" critique is handled by a
   limitations statement (outline §7 keeps benefit probe-scoped and recipe-scoped). Goes
   into the gate-1 freeze as pinned.
4. *LR sweeps from reserve:* **confirmed**, harmonized at 15–20 h, named upstream.
5. *Realized-count τ:* **rejected** in favor of 04's κ = 1 / t = epoch 5 gate-1 pin
   (§2.2 #12) — strictly less post-hoc freedom; sequencing concern thereby dissolved.
6. *cap_S = mean over Arm P's 3 seeds:* **confirmed mean** — the cap models expected
   practitioner cost; median couples to the middle seed, max to seed luck.
7. *EMA pin:* in the freeze (correct); upstream value check = unresolved item 1 (§5).
8. *Plateau-on-val-JEPA-loss residual risk:* **backstop confirmed sufficient** — the
   retrieval-bits audit runs on every pretraining primary checkpoint and flags exactly
   the probe+rank-blind degeneracy class (2608.20516); flagged cells stay in (low-μ
   collapse is a *prediction target*), and the new leverage diagnostic (§2.5 #37) makes
   any resulting single-cell dominance visible.

### 03-data.md
1. *PenDigits:* consistent with 01 after #5; cross-check note updated in place.
2. *FordA truncation:* no sibling pads (grep-verified); trailing-drop canonical. (Corrected in §6.3 #2: 01 still said center-crop; fixed.)
3. *Jannis 54 tokens:* binding doc corrected (§2.4 #31); pilot times Jannis explicitly ✓.
4. *California-Housing-class = compute-class descriptor:* **confirmed** — regression is
   incompatible with the probe-accuracy endpoint; slots are classification-only. The
   design row's phrase is read as a cost reference, as 03 does.
5. *Disk ≈ 8–9 GB:* **confirmed**; prereg quotes the larger number (the design's ≈ 7 GB
   excluded retained archives; both ≪ caps).
6. *AudioMNIST license:* record-at-download **approved**; swap rule now verbatim prereg
   text (§2.5 #39).
7. *Audio gate-ordering (SC-A/B/C all μ-scored at P0, timing-only selection):*
   **confirmed** as matching decision-memo changes 1–2 — the pilot picks among
   pre-filed predictions by wall-clock only; no information path from μ or accuracy to
   the choice.
8. *Validation splits as new pinned content:* **confirmed needed** (upstream mandates
   plateau stopping but builds no val sets); 02 now consumes exactly these (§2.3 #27).
   Cap accounting is unaffected: cap_S is *measured* from Arm P runs that themselves
   train on train-minus-val, so no full-split assumption exists anywhere.

### 04-evaluation.md
1. *3-point probe-LR grid = "frozen LR protocol":* **confirmed** under the
   forking-paths standard — the grid is pinned, symmetric, selected by a deterministic
   rule applied identically to P/S/R; the dangerous freedom (layer/architecture
   selection) stays closed. A single global LR is the *more* biased alternative
   (2501.18452). 02 brought into line (§2.2 #10).
2. *θ\* two-stage freeze:* **confirmed** — research-question H2's own mechanism text
   names the CIFAR anchor as a calibration input, so the two-stage structure is
   implicit upstream; 05's Stage A item 4 now requires the prereg to state it
   explicitly. Value lands at gate 3, before any grid run, never revised.
   *Superseded 2026-11-09 (second checkpoint, §6.4 line 20):* θ\* is now the per-domain
   median of μ alone, a single-stage freeze at gate 1, so no value lands at gate 3.
3. *d's noisy denominator:* keep the design's d as primary (binding), Hedges column as
   sensitivity — **and** the rank-based primaries do *not* make it moot (denominator
   noise can reorder cells); that is exactly why the Hedges column and the cluster
   bootstrap stay. No further action.
4. *Arm P plateau metric unnamed upstream:* confirmed pinned by 02 §1.6 (val JEPA loss,
   8 frozen draws) / §2.3 (val top-1 for S); both checkpoints retained (04 §1/§2).
5. *L1 summary choice:* **early-rank slope stays primary**; the realized count (the
   theory's own statistic) stays the pre-listed secondary. Reason: the count depends on
   a threshold convention even at κ = 1, while the slope uses the whole early window
   and is the lower-variance instrument at 3 seeds; the secondary is reported anyway,
   so the theory-native reading is never lost. Frozen now, before gate 1, as required.
6. *kNN temp / attentive config:* no sibling conflict (grep-verified); 02 mirrors 04.
7. *C1/C3 tied ranks:* **confirmed**; the paper's H5 text now explicitly separates
   dataset-level controls from the backbone-aware C4/C5 (outline §3.1 row 5.6).
8. *Degenerate-cell leverage:* **accepted, with the new pre-registered report-only
   leave-one-dataset-out diagnostic** (§2.5 #37).

### 05-experiments.md
1. *LR-sweep reading:* ruled 25%-horizon-from-reserve (§2.4 #32); grid/horizon
   harmonized to 02 (§2.3 #21–22).
2. *P7 distributed eval:* **confirmed** — interleaved probe fits are *required* by the
   cap definition (cap_S includes Arm P's probe cost) and by the read-only interims;
   P7 as terminal catch-up/audit with the same 5 h total is faithful to the matrix.
3. *results.csv grain:* **confirmed** it supports every pre-registered analysis — the
   cluster bootstrap needs per-(training-seed, probe-seed) rows (present), the variance
   decomposition needs seed replicates (present), disattenuation needs per-seed grids
   (present); derived-quantities-never-stored approved. One schema gap found and fixed
   (`checkpoint` column + `mrr`, §2.5 #36).
4. *Anchor no-scratch:* **confirmed** — the 6-run matrix row and the anchor's L1-only
   purpose agree; no sibling assumed an anchor benefit cell (grep-verified; anchor cells
   are `in_grid = false` and excluded from H1–H5).
5. *72-cell memo wording:* fixed at source (§2.4 #33).
6. *Timestamp strengtheners:* unresolved item 2 (§5) — human decision.
7. *Siblings absent at authoring:* reconciled; slugs/enums/paths now agree
   doc-set-wide (§2.3 #26).
8. *SE/totals re-check:* independently confirmed (§3).
9. *SC subsample prereg safety:* pool extended to all three variants (§2.5 #38); the
   gate-3 DOF audit (§4.4) found no other freedom that can touch a filed prediction.

### 06-engineering.md
1. *pyproject/uv.lock materialize-from-venv:* **approved** — pyproject written to match
   the benchmarked venv, `pip freeze` snapshot as safety net, `uv sync --frozen`
   thereafter; the +cu132 index must be declared via `[tool.uv.sources]` so the lock
   resolves from the correct wheel index. Must complete before gate 1 (env fingerprint
   is prereg-trail input) — it is M1's first task, as written.
2. *Module mapping:* reconciled against the final 01–04 (§2.3 #26); mapping table
   lead-in updated.
3. *Epoch-boundary checkpointing:* **approved**; the licensing arithmetic is now a
   mandatory G3 check (no measured cell with epochs > ~10 min), added to 05's G3 gate.
4. *`warn_only=True`:* **approved.** A hard-fail would trade a bounded, logged,
   per-run-recorded nondeterminism residue for 3 a.m. crashes mid-grid; the bitwise
   resume-equivalence test is the operative guarantee, and any op that mattered would
   fail it. Event-log capture of each warning keeps the residue auditable.
5. *GPU-seconds:* **signed off as CUDA-event accounting** (§2.3 #20), superseding this
   doc's wall-clock phrasing.
6. *`openml` vs manual export:* resolved differently — `sklearn.fetch_openml` per 03's
   pin (§2.3 #24), keeping one split-logic source; the manual-CSV fallback remains
   available if the fetch path breaks.
7. *Thermal stats on short runs:* **confirmed harmless** — no analysis consumes per-run
   thermal columns as anything but context; the global sidecar log plus long runs carry
   the thermal story. No action.

### docs/paper/outline.md
1. *24-cell wording:* confirmed; source glossed.
2. *Figure count:* **keep 8** — one per hypothesis plus grid/schematic/anchor is the
   auditable mapping; the plateau-vs-fixed-horizon panel remains the designated
   promotion candidate if a later pass (or a referee) disagrees.
3. *Venues:* **confirmed arXiv cs.LG (+ optional stat.ML cross-list) only** — naming
   2027 venues would be speculation the repo's verification discipline cannot back; a
   conference plan, if wanted, is a separate dated decision.

---

## 9. Residual risks the docs correctly carry (no action, listed for the record)

- Tabular may be sign-unresolvable (decision-memo residual risk 1) — tolerated by
  design; the domain still feeds sign/mediator analyses.
- Planning throughput for the TS block (~0.35 h/run) looks optimistic for
  ElectricDevices (8k samples × 300 epochs); immaterial because **every** planning
  number is replaced by a G2 measurement before the grid freezes, and even a 2× miss on
  P2 (~+10 h) fits the reserve.
- The attentive-probe delta is a seed-0-encoder quantity (3 probe seeds, domain-mean
  over cells); it is context, never a headline number, so the ≥ 3-seed MUST does not
  bind — the docs say so explicitly.
- experiment-design §1's "github soundata mirror" vs 03's canonical
  `soerenab/AudioMNIST`: 03's verify-URL-at-download + pinned-commit procedure covers
  either origin; whichever resolves is hashed and frozen.
- *Added 2026-11-19 (Phase 2, §7).* Parts of 02 §8.6, 06 §4 and 06 §8.1 described code that
  was not yet merged when they were written: the epoch loop's fix round, Arm S,
  `runner.run`'s `main`, the queue, `tools/status.py` and the smoke tool. They stated the
  contract from the rulings. *Closed by Task 16c (§7 items 13 onward):* those sections were
  re-read against the merged code on `phase2-train`, and each difference is a dated fix
  (02 Flag 20, 05 Flag 21, 06 Flags 22–23). Smaller residuals from the same pass: whether polkit grants
  `handle-lid-switch` to the user's session is untested (06 §8.2); a `last.pt` whose zip
  CRCs are clean but that torch cannot load is still rotated over `prev.pt` (02 §8.3, outside
  the Task 6 ruling's scope); and the laptop's clock is unsynchronized until the user decides
  on NTP (06 §8.2).
- *Added 2026-11-19 (Phase 2, Task 16c).* Four residuals that the merged code carries
  knowingly. (1) One unreproduced bitwise divergence of two identical CPU training processes
  (§7 item 28; 06 §7.1). (2) A SIGKILL of the queue before its launch record, plus a hand
  restart within the child's interpreter startup, can halt the queue with two writers on one
  `status.json` and one run's GPU time uncharged; never a second trainer (§7 item 29; 06
  §8.1). (3) No code reads `results/smoke/p1.json`, so "the smoke passed on the commit that
  runs P1" is a procedure the user follows, not a preflight check (06 §7.2). (4) The
  micro-batch fallback for an OOM in P1 is a manual procedure of about 1 h (§7 item 33; review
  page item 12).

---

## 10. Phase-3 implementation findings

Added 2026-11-19 by Phase 3's Task 25, following the plan
`docs/superpowers/plans/2026-11-19-phase3-grid-stack.md`. Phase 3 built and CPU-tested the
grid stack on branch `phase3-grid`:

- the evaluation endpoints;
- the results table;
- the analysis;
- G3;
- the grid generator;
- the queue's evaluation actions;
- the gate tools.

It spent **0 GPU-h**.

How to read this section:

- **Who ruled.** The rulings are the plan's R1–R22 and X0.x, the prep rulings X1–X9
  (`docs/superpowers/phase3-prep/rulings.md`), and the controller's `Ruling:` lines in the
  Phase-3 ledger. The ledger is `.superpowers/sdd/2026-11-19-phase3-grid-stack/progress.md`, a
  local, append-only working file; "ledger :N" is its line N.
  - Ids of the form R-T*n*x belong to Task *n*'s review. R-X*n*x belong to cross-task *n*.
    X10a–c are the tie rulings.
  - Most rulings were made while a review was open. That review either reproduced the problem or
    checked the fix.
  - This section summarizes them against the tasks. It is not a fresh, independent red-team
    pass, and it does not copy the ledger.
- **What is still the user's.** Every reading in `analysis.frozen.READINGS` (30 at this
  writing; `len(READINGS)` is the count, and no docstring or test hard-codes it) is **ACCEPT,
  pending the user's review** on `docs/superpowers/phase3-user-review.md`. So are the budget figures there (§1) and the other
  decisions (§9). A rejected reading before P2's first run costs one task's rework plus an
  amendment-1 entry.
- **The binding hierarchy is unchanged.** No prereg file, gate-ledger entry, μ byte, threshold
  or P1 config byte was edited (`git diff main..phase3-grid -- prereg results/gate-ledger.md
  configs/runs` is empty). `MANIFEST-p1` was re-checked after the tasks that touched the
  generator (Tasks 2, 16, 23).
- **Shas** are the commits on `phase3-grid`. The ledger sometimes names the pre-cherry-pick
  sha; the branch's is the one to look up.

### 10.1 One line per task, in merge order

1. *Task 1: frozen thresholds, the readings registry, sha-checked predictions, the Phase-3
   guards* (`2256548`, `1681c71`, `db25e9f`). **ACCEPT.** The review restored pinned detail
   that the first draft of some filed readings had dropped. The RD-A3 wording was settled, and
   RD-D5 cites prereg 2071–2075.
2. *Task 3: lockstep probe fits* (`9487f50`, `5d3e5af`). **ACCEPT.**
   - There is one `fit_heads` path, and the Phase-2 goldens are bit-identical.
   - A fit never touches the global torch RNG (ledger :40).
   - `run_protocol(..., probe_seeds=(0,), use_test=False)` resolves 02 Flag 18's parked item.
3. *Task 7: the S-pilot reader, RD-D6* (`6f31664`, `64b87a8`, `f39c4c2`). **ACCEPT.**
   - The qualifying attempts' window epochs are pooled (D G-6), which a new test pins.
   - A pilot is censored iff `stopped_by != "plateau"`, and an unknown stop raises.
4. *Task 10: the folded attentive probe, RD-A7* (`743849b`, `7be6386`, `9611e6e`). **ACCEPT**
   a deviation that is strictly stronger than the brief. The proof is a float64
   full-randomisation equivalence at 1e-10, and a float32 check at 1e-4 is kept as a smoke.
5. *Task 9: budget categories, the phase-gate projection and the ladder, RD-D8* (`b7f142a`,
   `b339fbe`, `7a3bd7c`). **ACCEPT**:
   - R-T9a/b: the projection reads G3's per-cell plan from `cells.csv`.
   - R-T9c: a saving is clamped at 0.
   - R-T9d: one projection path.
   - R-T9e: a missing `gpu_stage.json` raises.
   - R-T9f–i: item 3 prices the H_fix probe sets, and the b3 seed-0 runs are no longer counted
     twice.
   - Ladder item 1 is the b3 anchor cell only (05's ladder, "drop the P6 anchor b3 cell").
6. *Task 4: the feature cache* (`568250d`, `2aea5ef`, `eb1ac81`, `a9268cb`). **ACCEPT**:
   - a rewrite is a directory swap, so a failed one loses at most one re-extractable cache;
   - the audit files carry across a rewrite only for the same weights and split;
   - an orphaned old cache is recovered.
7. *Task 6: rank, bootstrap and variance primitives* (`6eea278`, `dae1523`, `2ac9fbc`).
   **ACCEPT.** A pooled statistic drops undefined domains, and it refuses an unknown domain.
8. *Task 5: the `results.csv` schema* (`6a69598`, `3dd6786`, `9ded30c`, `2afe0d7`). **ACCEPT**:
   - R-T5a: `select_lr` moves verbatim to the torch-free `eval/lr_select.py`, which keeps torch
     out of the queue.
   - R-T5b/c: writes enforce every read-time batch rule, and one predicate gates which runs have
     rows.
   - Rows are validated before they are ordered.
9. *Task 8: kNN and the retrieval audit, RD-A2, A4, A9* (`e3cdb4c`, `8dc0bcf`, `02de6f9`).
   **ACCEPT.**
   - Views are checked for unit norm (tol 1e-5) and never re-normalized, since re-normalizing
     moves bits.
   - Digest A's "6–8" context widths are corrected to the measured 6–15, and its raw
     "V1 = V2 = X" views are corrected too (04 §3.5).
10. *Task 2: micro-batch ids, `cells.csv` positions (RD-D5), the two-layer config schema,
    `required_derived`* (`e69328f`, `3cddd0f`, `547e8b9`). **ACCEPT**:
    - R-T2a: `hfix` implies seed 0, and a seed-0 final without `hfix` is ladder item 3, legal
      only at amendment ≥ 2.
    - R-T2b: amendment ≥ 1 is required on every grid kind.
    - Plan ruling R19: `cells.csv` always has 26 rows, which departs from digest D G-20.
11. *Task 16: the shared generator core, the P1 micro-batch retry, an alternate's treatment,
    RD-D7* (`f2c52a5`, `46b50f4`). **ACCEPT** R-T16a: the collision check covers the bench-row
    ids. The P1 bytes were re-proven byte-identical.
12. *Task 15: sweep LR selection, cap_S (RD-C3), the derived layer, PF07b* (`7e2086c`,
    `24d03af`). **ACCEPT.** The sweep's audit note never gates, and the summary identity and
    `n_val` are checked.
13. *Task 11: per-cell benefit, RD-B4, B5* (`8e27e55`, `c74e517`, `fd41914`). **ACCEPT**:
    - R-T11a: the context arguments are required.
    - R-T11b/d: `stats.pctl` is the single percentile, an extended-real interpolation that is
      bit-identical to numpy on finite data.
    - R-T11c: the report-only Arm R floor and attentive delta columns.
14. *Task 17: endpoint rows, RD-A3, A8, C2* (`253e057`, `5722a88`). **ACCEPT**:
    - R-T17a: Arm P primary rows carry their own checkpoint's facts.
    - R-T17b: Arm R is exempt from the thermal rule, and empty thermal cells are accepted.
    - Non-finite audit views count under RD-A8 (ledger :99).
15. *Task 12: sweep mode, the seed-0 continuation, the primary/H_fix outcome fields*
    (`fc1c981`, `5c54b37`). **ACCEPT**:
    - R-T12a: sweep resume tests for both arms, because the runs last days.
    - R-T12b: Task 15's contract is pinned. `primary_stopped_by` is set on every P final, and
      `primary_gpu_s == gpu_s` iff there is no continuation.
16. *Task 18: the G3 cost model, RD-D1–D4* (`bf58275`, `eea6a82`, `1ed0042`; plan `90dcd22`,
    `52f42cf`). **ACCEPT**:
    - R-T18a: a P sweep point is its own ceil(cap/4) epochs without per-epoch validation, plus
      one truncation extraction.
    - R-T18b: RD-D1's variant wall ratio is rescaled.
    - R-T18c–e: per-child launch overhead is the mean over P1's fresh attempts, and the load
      time is charged.

    The review confirmed (i) at 175.712 before the launch and load terms. The re-review
    re-derived all six scenario figures from the manifests to 3 dp, and the re-pinned walk is
    `T28_PINS`. **This is where the G3 headroom fell from ≈ 4.9 h to
    1.393 h** (05 Flag 23; user page §1).
17. *Task 13: H1 and H2, RD-B1–B4* (`dbd411e`, `83d9397`). **ACCEPT.** R-T13a pins RD-B4's
    per-replicate weights. A cross-task ruling makes a dataset with no complete cell leave the
    resampling before any draw (ledger :151), and it binds Tasks 14 and 29.
18. *Task 19: the throughput guard* (`c62ce8b`, `0d541dc`). **ACCEPT** R-T19a and R-T19b. A
    broken table is a refusal that halts once, not a crash retried down the grid. A CUDA grid
    run with no table fails closed.
19. *Task X10: exact ties and degenerate cells* (`e6a97a2`, `fcb93c8`). **ACCEPT**:
    - X10a, filed as **RD-B9**: `TIE_EPS = 1e-9`, and every decisive real comparison goes
      through `stats.at_least/above/at_most/below`. A bound that was exactly zero could compute
      as a pass, and the ledger shows the RED test.
    - X10b: a constant vector's mean and variance are exact. This fixes a degenerate cell wrongly
      judged "resolvable" for H2, a verdict-class fault.
    - X10c and R-X10d: `stats.cell_parts` is the single home of (Δ, s_pooled, d).
20. *Task 29: H5, the global gate, `frac_unstable_eq`, RD-B8* (`97124f9`, `b057bcd`, `4df6482`,
    `c25bafe`). **ACCEPT.** It follows RD-B4 and RD-B9.
21. *Task 14: H3, H4 and the anchor check, RD-B5–B7* (`8da4478`, `d1ba116`, `11bab6a`,
    `89bd400`; plan `adc9745`). **ACCEPT**:
    - R-T14a: aligned with the dataset-drop ruling.
    - R-T14b: an unbalanced H3 uses Henderson III, the exact EMS coefficients.
    - The controller's fix: H3 is "not estimable" iff every component is at most 0 under the
      RD-B9 tie rule (RD-B6). The sum is not the test.
22. *Task 27: the GPU and CPU evaluation stages, Arm R's primary, P7's re-evaluation*
    (`7d040b8`, `3070a24`, `30e9676`, `aa9e191`). **ACCEPT**:
    - R-T27a: a heartbeat hook runs through the fits, since the SC35-b3 attentive streaming takes
      2.5–5 min against a 300 s hang timer.
    - R-T27b: the stage wall accumulates across attempts.
    - R-T27c: P7 commits and GCs each staged run itself.
    - R-T27d: the data root is required.
    - R-T27e: there is one home for the cache formats.
    - R-T27f: `gc_run` is torch-free and reusable by the queue.
23. *Task 28: the G3 walk, the TAB ID, the `g3.json` round trip, `tools/g3.py`* (`d5c3123`,
    `c0763f9`, `08dcc0b`). **ACCEPT**:
    - R-T28a, a Critical: a tabular slot is crash-settled iff the run failed and its last 2
      counted causes are crashes. Before the fix, a run that finished after two crashes was
      swapped silently.
    - R-T28b: test (ii) takes its reserve from the ledger.
    - R-T28c: a slot's cost is the marginal all-in cost of every run it would add. The slot tie
      takes no ε, because the order is filed.

    The user page corrects the slot margin to ≈ 1.06e-6 h (the test's pin); the ledger had
    "~1e-7".
24. *Task 23: the grid generator, `cells.csv`, the per-phase manifests, the amendment-1 draft,
    RD-C4, C5* (`b319cb3`, `93b9758`, `0d63006`, `ae95f55`, `a3bd5f6`, `eccb627`). **ACCEPT**:
    - R-T23a–c: the whole grid is planned and pre-validated before anything is written, and the
      draft is final bytes.
    - R-T23d: an override or ladder re-emit drafts `MANIFEST-v1.N` and prints that PF05 blocks
      every row until amendment N is tagged.
    - R-T23e: the override prints the started runs to retire.
    - R-T23f: there is no `MANIFEST-p7`.
    - R-T23g: one renderer for the gate-3 SC record.
    - R-T23h: the draft pins `g3.json` by its bytes.

    Grid mode checks `g3.json` before it writes anything.
25. *Task 24: the gate-block renderers, the weekly report, the scoop sweep* (`e2ed9ae`,
    `5127e2b`, `2d1db20`, `5e7b6ef`, `5bbd12c`). **ACCEPT**:
    - R-T24a: the remaining smoke is prorated by unsmoked shapes, since a double count could
      flip the ladder.
    - R-T24b: a public seed-SD helper.
    - R-T24c: q8 starts 7 days before the previous sweep, which closes the arXiv announcement-lag
      hole.
    - R-T24d: a public R5 row-13 helper.
    - R-T24e/f: interface moves.
    - R-T24g: only a CUDA smoke counts.
    - Cross-task R-X11, R-X11a and R-X11b: G3 records the SC choice, with its priced
      seconds/epoch, its marginal block (36.762 h at scenario H) and a grid total equal to the
      chosen row's test (ii).
26. *Task 20: the scorecard, the interim peek, the derived exports* (`b48bb94`, `22ee9d1`,
    `c073973`). **ACCEPT**:
    - R-T20a: one home for "interaction-dominated".
    - R-T20b: the new reading **RD-B10**, the tree rows.
    - R-T20c and N1–N2: the anchor rules. A final scorecard refuses without b1 anchor rows.
    - R-T20d: the interim covers P2 and P3 only.
    - N3: a non-finite slope stops the exports loudly.
27. *Task 22: the queue's evaluation actions, the uncharged CPU rows, the bench patterns,
    `--root`, the throughput halt* (`7fb728c`, `fb4a126`, `2c43317`). **ACCEPT**:
    - R-T22a: `STAGE_TIMEOUT_S` = 5,400 s bounds a stage and a held-lock deferral.
    - R-T22b: `p7-reeval` gets 37,800 s.

    The review checked six crash points, and that `uv` forwards SIGTERM. A test guards the import
    boundary: the run path never reaches `runner.grid` or the analysis stack beyond
    `results_io`.
28. *Task 21: the grid run child: the GPU stage in the child, Arm R's eval-only child, the
    derived-layer merge, `--root`* (`79ea3e9`, `b95fcc1`, `495a520`, `398e8a3`). **ACCEPT**:
    - R-T21a: the phase smoke times the real eval-split load.
    - **R-T21b:** a smoke start is exempt from PF07b. Without that, every Arm S smoke shape
      exits 3, and no P2–P5 phase smoke can pass.
    - **R-T21c:** `EVAL_LOAD_LIMIT_S` = 0.8 × (HANG_S − heartbeat_s) = 192 s.

    The controller added `495a520` (`tools/runqueue.py` refuses `--root` with CUDA) and
    `398e8a3` (the weekly report's P2 fixture queue starts with its sweep points).
29. *Cross-task X12: executors for ladder items 1 and 2, and the per-run `eval.attentive` bit*
    (`65b6252`, `ff5af9b`, `f8bd259`, `d3c1d8f`; ledger :316–:320, :332–:359). **ACCEPT**, after
    three review rounds (re-review 3 approved: every cross-call crash order is refused or ends
    on clean bytes). It files a new reading, **RD-C6**, so `READINGS` holds 30. Its rulings:
    - R-X12: item 2 had no implementation. `gen_configs --ladder-drop-attentive` (item 2) and
      `--ladder-drop-anchor-b3` (item 1) now carry the items out. Item 1 is refused once any b3
      run has started.
    - R-X12a: one unfiled amendment N carries every ladder item that one gate activates. N
      records each config and each per-phase manifest once, at its first change to it, and a
      later change under N starts from the live bytes (`genset.recorded`).
    - R-X12b: the ladder basis counts only what an executor can still drop, with the
      executors' own `started` predicate.
    - R-X12c and R-X12e: a crash during a later change under N resumes only when undoing the
      crashed call's own edit gives the pinned bytes (`grid._undoes_to_pin`). Any other drift is
      refused: "if a ladder call crashed, rerun it with its amendment; otherwise restore it".
    - R-X12d: item 3's activation is read back from the configs (`horizon.hfix`, through
      `resolve.read_ladder_bits`), so an executed item saves 0 at the next gate.
    - R-X12f: RD-D8 projects each remaining P final at `P_s0` while it continues (`hfix: true`)
      and at `P_s12` otherwise. RD-D8's filed text changed with it.

    Parked for the final fix dispatch: R-X12g, which buckets the measured P ratios by `hfix`
    rather than by seed (identical until item 3 runs), and three minors (ledger :358–:359). The
    user page's RD-C6 section and §9.4 are written from the merged code.
30. *Task 26: the CPU rehearsal* (no commit, by design; ledger :322, :328–:330). **ACCEPT**:
    - R-T26a: halt past 3 h projected.
    - R-T26b: failures are recorded, and `src/` is never patched.

    The rehearsal ran forda b1: 18 of 18 rows done and queue rc 0, in 44.4 min at 1.007 s/step.
    Both kills replayed cleanly: one hit seed 0's GPU stage, the other RE_EVAL. The plateau did
    not fire, so the continuation was not exercised there; T12's scripted test covers it. Three
    questions are parked for the final review (ledger :330).

### 10.2 The Task-25 doc flags

31. *02 Flag 21 — the grid training code as merged:* **ACCEPT.** The flag covers:
    - the seed-0 continuation and its four outcome fields;
    - `hard_ceiling` stored verbatim (X4);
    - cap_S from `primary_gpu_s` through the derived layer (RD-C3);
    - the sweep's selection and two layers (R3, R20, RD-C4);
    - the GPU stage inside the child (X1, R5);
    - the two-mechanism throughput guard (new 02 §8.7; X8, R-T19a/b).
32. *04 Flag 17 — the evaluation stack as merged:* **ACCEPT.** The flag covers the two stages,
    the pinned numerics, Arm R as an eval-only child, and the flags and notes on rows (new 04
    §3.5–§3.6). Two digest texts are corrected there: the raw "V1 = V2 = X" views and the
    anchor's 6–8 widths. *Corrected:* X1's "the GPU idles < 1% of grid wall time" is ≈ 1–3.5%.
    That is the CPU stage's ≈ 2 h central and ≈ 7 h upper totals over the grid's wall time, idle
    included: 2 / 193.4 to 7 / 198.4, with ≈ 191.4 GPU-h of P2–P6. It is wall-clock time only,
    never budget, so the ruling stands.
33. *05 Flag 23 — the results table, `cells.csv`, the queues:* **ACCEPT.** The flag covers:
    - the 33-column schema and the 7-field key (4,884 rows);
    - the 26-row `cells.csv` (RD-D5, R19);
    - the queue order and its actions, with P7 as one row (R4);
    - cap_S through the derived layer;
    - the stale "05 §5.1" references, resolved in §5's preamble, because the gate ledger is
      append-only.

    **The G3 worked table is re-pinned: L0-B 178.607 / 207.024, a headroom of 1.393 h on (i), not
    ≈ 4.9 h.** That is the bad news the user page leads with.
34. *06 Flag 24 — the grid supervision stack as merged:* **ACCEPT.** The flag covers:
    - the Phase-3 modules;
    - the throughput halt and the corrected thermal-baseline path;
    - PF07b;
    - the queue actions, the reconcile rows, the CPU rows, the post-run halts;
    - `--root` being CPU-only in both directions.

### 10.3 Residual risks Phase 3 carries knowingly

- **The G3 headroom on test (i) is 1.393 h at scenario H.** G2 debugging and launch overhead
  share that one margin. The debugging L0-B can absorb is 1.393 − 0.075 × (launch_s − 37.5) GPU-h,
  because (i) counts 270 children's launches. So L0-B moves to L0-C, which subsamples SC to 25%
  instead of 50%:
  - with no debugging, at a measured launch overhead above 56.08 s per child. The scenario
    assumes 37.5 s, the midpoint of digest A's 15–60 s; P1 measures it.
  - at the assumed 37.5 s, with about 1.4 h of debugging. At 5 h, L0-B is 183.607 ✗.

  Three readings or choices each hold more than this margin: RD-D4's row 14 (3.0 h), RD-D3's
  alternative (the 0.5–2 h phase smoke in (i)), and the attentive price (≈ 2.15 h, user page
  §9.1). Even L0-C keeps only 1.127 h under B2/B3 at 1.25× on Arm P. P1 decides it. The walk
  handles every case, and none breaks the study. The figures are pinned in
  `test_user_page_budget_figures` (ruling R-T25b) and laid out on the user page, §1.
- **The all-censored S-pilot case is not re-pinned.** The walk stops before any grid. The TAB ID
  rule's budget clause finds L2-C over budget with each tabular primary, so it asks for an
  alternate's P1 treatment (`AlternateNeeded`), ≈ 1.5 GPU-h each, before the pilot-budget
  trigger can fire. The only grid figures are digest D's pre-reading ones. The user page flags
  that spend for a ruling.
- **The stage timeouts are bounds, not measurements.** `STAGE_TIMEOUT_S` is re-pinned from P2's
  measured `re_eval` wall before P3 (06 Flag 24).
- **A queue restart overrides any post-run halt, the throughput verdict included.** The human
  reads the cause before restarting (06 §8.1).
- **X12's residuals.** Its amendment-number concern is settled by R-X12a, its crash-window
  concern by R-X12c and R-X12e (item 29), and its ratio-bucketing concern by R-X12g (item 35).
  Two things remain:
  - With `P_s0 < P_s12`, item 3's train saving is clamped at 0 (R-T9c), yet executing it raises
    the projection by what the clamp left out (`budget.ladder_savings`; ledger :355). The gate
    line now says when the clamp binds and how many hours it leaves out (item 37).
  - The phase smoke still fits one attentive epoch per Arm P shape after item 2
    (`smoke.probe_shape`, on `PROBE_ROWS` = 256 rows). The smoke checks shapes, not a run's
    protocol, and its cost is outside item 2's saving (ledger :316).
- **A second CPU last-bit divergence (2026-11-19, Task 25).** `test_sup_resume_equivalence`
  failed once during a niced 17-minute suite while P1 trained on the GPU, and passed when rerun
  alone. Epoch 3's loss moved by one float32 ulp of one step (2^-26 in the epoch mean), the same
  signature as Phase 2's event; whether the killed or the resumed process moved cannot be told
  from the evidence. Cause unknown (`docs/superpowers/ledgers/2026-11-19-phase2-debug-determinism.md`).
  GPU training is a separate path and is not implicated. CPU paths (probe fits, rehearsals) may
  rarely differ in their last bits between two runs, so no Phase-3 check relies on a bitwise CPU
  rerun of training. Nothing to decide.
  - The evidence is the three child logs, kept outside git with the final review's notes. The
    optimizer, RNG and counter restore and the persistent loader workers are deterministic, and
    the test passed in every other recorded run, so a resume bug is ruled out; the fresh
    process's allocator and thread-pool state is not resume-specific.
  - The three two-process resume tests now compare `prev.pt` before `last.pt` and print their
    run directories on failure (item 41), so the next event can place itself before or after
    the kill.
- **The seed-0 continuation has not run end to end through the queue.** Task 26's plateau never
  fired, so the plateau, its forced checkpoint, `hfix.pt` and the H_fix rows have only Task 12's
  scripted two-process test as cross-process coverage. The user page (§10) recommends a
  forced-plateau CPU mini-rehearsal of one P seed-0 final before P2 (item 41).

### 10.4 The final fix round

The final whole-branch review (79adaa8..bfa0d27) found no Critical issue, two Important ones
and a set of Minors. One fix dispatch closed them, on the controller's rulings. Each line names
its review item.

35. *R-X12g, the measured P ratios by continuation* (review I1). **ACCEPT.** `phase_projection`
    now measures a finished Arm P final into `P_s0` when its config has `hfix: true`, the bit the
    remaining side already projected by (R-X12f), and into `P_s12` otherwise. Before, it used
    the seed. A seed-0 final that item 3 re-emitted stops at the plateau, so it pulled the
    continuing ratio down, the non-conservative direction, at exactly the gates where the ladder
    is in play. RD-D8's filed text now says "the continuing ratio (finals run with
    `hfix: true`)" and "the non-continuing ratio", before amendment 1 files it. The figures are
    identical until item 3 runs, so no pinned G3 figure moved
    (`test_rd_d8_measured_ratios_bucket_by_continuation`).
36. *The grid's disk footprint* (review I2; 06 Flag 25). **ACCEPT, with one decision for the
    user.** 06 §8.3's "O(100 MB) per finished run, comfortably inside budget" was wrong: Task
    26 measured a finished b1 training run at 0.11–0.32 GB, and the grid at ≈ 62 GB with
    `data/`, above the 58 GB halt. Three changes:
    - Every phase gate prints a disk projection (`analysis.gate_blocks.disk_projection`): the
      usage now plus each unfinished run at the median size of its class's finished runs, or,
      while a class has none, at T26's b1 sizes scaled by parameter count, labelled
      "estimated". With neither, it prints "not available" and the reason, never a number.
    - `tools/gc.py` prunes the pilot checkpoints after gate 3, as 06 §8.3 specified: P1's
      `ckpt/last.pt` once `results/g3/g3.json` exists. Dry run by default.
    - Deleting a finished grid run's `ckpt/last.pt` and `best.pt` at `gc` (≈ 30 GB) contradicts
      06 §8.3's "keep `last.pt` + `best.pt`". It is on the user page (§9.6), recommended before
      P2, and not implemented.
37. *X12's cosmetic minors* (review (g)). **ACCEPT.**
    - The gate block's ladder line says when the R-T9c clamp binds (`P_s0 < P_s12` with seed-0
      P runs left), and the hours item 3's saving leaves out: `remaining_s0_p × (P_s12 − P_s0)`,
      by which executing item 3 would raise the projection
      (`test_ladder_line_states_when_the_clamp_binds`).
    - The budget line labels each key by what it holds: "P sweeps", "P_s0 continuing finals",
      "P_s12 other finals" on the remaining side, and the P ratio as "P all finals (prices the
      P sweeps)". The keys are unchanged.
    - R-X12e's refusal names its remedy as a condition: "if a ladder call crashed, rerun it with
      its amendment; otherwise restore it".
38. *The CPU stage's launch and its kill semantics* (review M1, M8 / parked (b); 06 Flag 26).
    **ACCEPT.** The stage now runs `nice -n 10` + the queue's own `sys.executable`, without
    `uv run`, so the stage timeout's SIGTERM reaches Python directly whatever uv version is
    installed (item 27's "`uv` forwards SIGTERM" held for uv 0.10.2 only). The queue's
    docstrings and 06 §8.1 now say that only a signal to the whole group takes the stage along;
    a `kill -9` of the queue's pid, or an OOM kill, orphans it, which is safe because it holds
    the run lock (`test_stop_stage_sigterm_reaches_the_python_stage`).
39. *Two guards widened* (review M2, M3). **ACCEPT.**
    - The test-split guard also flags any `load_arrays` call whose split is the constant
      `"test"` outside `train/data.py`, so a direct `registry.load_arrays(slug, "test", root)`
      no longer passes the name rule.
    - Import rule (a) reads the runner modules' own imports. The run child's closure is wider:
      through `eval.stage` and `eval.retrieval_audit` it holds `analysis.frozen`,
      `analysis.stats` and `analysis.p1` (item 27's "never reaches … the analysis stack beyond
      `results_io`" is true of the imports, not the closure). That is harmless, and the closure
      guard now pins it: the queue, the run child and `eval.stage` reach no G3 or generator
      module (`analysis.g3`, `analysis.g3_cost`, `runner.grid`, `runner.genset`), and nothing
      of the analysis package beyond those three and `results_io`. Both guards were shown to
      fail on a mutant `eval/stage.py`.
40. *Sweep points keep their feature cache* (review M4 / parked (d); 06 Flag 26). **ACCEPT as
    documented, no behaviour change.** ≤ 1.56 GB over the grid, in 06's reconcile table and at
    `queue._Queue.collects`.
41. *T26's two gaps and the second CPU divergence on the user page* (review M5, M6 / (j)).
    **ACCEPT.** The page's §10 says that the seed-0 continuation has not run end to end through
    the queue and that sweep caches are kept, and recommends a forced-plateau CPU
    mini-rehearsal of one P seed-0 final before P2 (not run: P1 holds the GPU). The divergence
    is in §10.3 above and on the page. The three two-process resume tests now compare
    `prev.pt` before `last.pt` and print their run directories on failure.
42. *Cites, a count and one sentence* (review M7 / (i), T25's M8, (f)). **ACCEPT.**
    `train/supervised.py` cites 05:1263-1266, `runner/queue.py` 06:1014-1016 and
    `monitor/disk.py` 02:844, each target read before writing it. `frozen.py`'s docstring no
    longer states a count of the readings: `len(READINGS)` is the count. The user page's RD-B3
    section says that H1's percentile CI can exclude its point estimate when a domain's ρ sits
    at 1, and that this makes the lower-bound test conservative.
43. *RD-B2's draw loop, written once* (review M9 / parked (a)). **ACCEPT.** The per-domain loop,
    `pick = integers(0, n, n)` over the datasets and then `resample_cell_draw` on each copy's
    cells in b1, b2, b3 order, was written three times (`confirm._replicate_rho`,
    `secondary._h4_replicate`, `robustness._replicate`). It is now `stats.domain_draws`, and
    each caller keeps its own d\*. *Acceptance: byte-identical outputs.* Every float of `h1`,
    `h4`, `h5` and `frac_eq` (B = 300, on two of the tests' random grids, one with incomplete
    cells), written as `float.hex` and hashed, gave the same 8 sha256 digests before and after.
    A mutant that reversed the cell order moved all 8. The RD-B2 tests pass unchanged, except
    that H1's spy now watches `resample_cell_draw`, the call H1 now makes: its assertions are
    the same.

### 10.5 After G3: the user's disk decision

44. *A collected grid run drops its training checkpoints* (Task X96; user page §9.6; gate
    ledger Entry 9; 06 Flag 27). **ACCEPT; decided by the user, not delegated.** Item 36 left
    this to the user, and the user approved it on 2026-11-20.
    - *What it does.* The queue's `GC` and P7 share one function, `eval.cache_gc.gc_run`. It
      now also deletes `ckpt/last.pt`, `ckpt/best.pt` and `ckpt/prev.pt`. `init.pt`,
      `primary.pt`, `hfix.pt`, every `meta.json`, the audit files, the logs and the records
      stay. One `gc` event lists every deleted path and the checkpoints' bytes. This replaces
      06 §8.3's "finished runs keep `last.pt` + `best.pt`".
    - *Why it is safe.* Nothing reads `ckpt/` after `gc`. `last.pt` and `prev.pt` are resume
      state, and a collected run never resumes. `best.pt` duplicates `primary.pt`.
    - *The price.* A collected run's training cannot be continued past its stop.
    - *How it is guarded.* Every checkpoint rule in `monitor.disk` deletes through one
      validated deleter (`monitor.disk.delete_plan`), which checks the whole plan first.
      - The feature arrays are not among them: they go through `eval.cache_gc.gc_cache`, as
        before X96.
      - `ckpt/best.pt` is deletable only under the collection rule. The other rules, and
        `tools/gc.py`, refuse every weights file as before.
      - A refused checkpoint deletes nothing. Examples are a symlink, or a symlinked `ckpt/`
        directory whose resolved path leaves the run. The queue's `GC` then blocks the row
        with cause `gc` and halts, and P7 exits 3 (a refusal), so the queue blocks its bench
        row.
    - *Fix round 1* (X96 review). P7's `_commit_and_gc` now catches the refusal (I1). Before,
      it exited 1, which the queue would have retried as a crash. The new test
      `test_gc_run_refuses_a_symlinked_ckpt_directory` was shown to fail with the resolve
      dropped (I2). The `.failed.` check also reads the run directory's own name (M2).
      `tools/gc.py`'s docstring says not to run `--apply` beside a live queue (M3).
    - *Not covered.* Sweep points keep `ckpt/last.pt`, and P1's `ckpt/best.pt` stays.
    - *The projection.* The gate's disk projection now prices what a collected run keeps. On the
      committed L0-A queues, from an empty `runs/`, the grid's 366 runs come to 26.1 GB instead
      of 50.8 GB, a saving of 24.6 GB.

### 10.6 During P4: the attention kernel's determinism warning

45. *The fused-attention backward's determinism warning was never recorded* (Task X100; gate
    ledger Entry 16, open items; 06 §7.2 and Flag 28). **ACCEPT, as an evidence fix, not a §4.4
    amendment. Ruled by the user ("Fix during P4, no amendment").**
    - *The finding.* The loop's capture matched only PyTorch's generic wording. The flash,
      memory-efficient and cuDNN attention backwards say "… defaults to a non-deterministic
      algorithm.", which was never recorded. So the P1–P4 smokes' "0 determinism warnings" were
      blind at every attention shape.
    - *The fix.* The capture records all three messages, classed `attention_kernel`. The smoke
      fails a shape on any other determinism message, as before. It fails an attention-kernel
      message unless the phase's SDPA bitwise check (`runner.sdpa_check`, run once per CUDA
      smoke and recorded as `sdpa_bitwise`) found that shape bitwise reproducible. The check
      measures the grid phases' shapes only, so a CUDA smoke of P1 (complete, G3 passed) is
      refused up front rather than recorded as "not applicable", which would clear its
      attention-kernel messages with no measurement.
    - *Why accept.* The message describes the kernel, not the shape. At ≤ 64 tokens the backward
      has one key block, so it has no reduction to reorder, and the check measures exactly that:
      all 34 attention shapes were bitwise identical on CUDA on 2026-11-21, with the negative
      control detected. No run's computation changes. A CPU before/after check of
      `p1-forda-b1-jepa-s0` at `fa5182f` and at the fix found every tensor of the model state,
      the optimizer and the RNG bitwise identical (06 Flag 28).
    - *What stays open.* That the CUDA path is unchanged is argued from the diff, not measured on
      CUDA, because P4 holds the GPU. The P5 smoke is the new step's first CUDA run. The
      clearance is not tied to the kernel that warned, and the check's copy of the train step
      is not tested against `train_step`: both are kept as documented limits (06 Flag 28, "What
      it does not cover"). The gate-ledger entry and the paper's disclosure are the
      controller's.

## Adjudications 2026-11-30 (paper-drafts review)

*Why this section exists.* Refreshing the paper's Methods draft against the frozen and as-built
design turned up places where two documents disagree. They are listed in
`docs/paper/drafts/reports/2026-11-30-methods-refresh-log.md` §3, plus a fifth from the
determinism-capture fix. Each one is sorted into one of two kinds:

- **(a) a wording inconsistency.** The implemented behaviour matches the binding text under
  its decided reading, and only a lower-ranked document says something else. The ruling
  names the binding reading and why it binds, and makes the smallest edit that stops the
  lower document from contradicting it.
- **(b) a real deviation.** The implementation departs from a binding text. That is
  **ESCALATE**: the entry says what deviates, which runs it touches and whether it could
  have moved a result, and nothing is resolved here. The user decides.

*The authority used.* This follows `00-PROJECT.md` §6. The pre-registration
(`prereg/preregistration.md`, "pr") and amendment 1
(`prereg/amendment-1-g3-grid-freeze.md`, "am1") outrank every spec. The decided readings are
am1's 30 frozen readings (verbatim in `analysis.frozen.READINGS`) and this report. `prereg/`
is never edited: where the prereg's own text disagrees with itself, the entry records the
reading, and the file stays as filed. Line numbers are those of `paper/drafts-r2` at
`a24e174`, before this section's own edits to 03 and 07, which are cited by section.

| # | Conflict | Kind | Binding reading | Edit made |
|---|---|---|---|---|
| ADJ-1 | Which fields each config layer holds | (a) | am1 RD-C4 | none here; 05 and 06 follow-ups listed |
| ADJ-1b | Where a derived file's sha256 is recorded (found while checking ADJ-1) | **(b) ESCALATE** | none filed | none |
| ADJ-2 | 03 §1b.3: how val is made | (a) | pr §10.7, "The validation split" | 03 §1b.3 preamble; 03 Flag 42 |
| ADJ-3 | 07 D4's "nearly true" against the filed δ_dec | (a) | pr §4.1 D4 and §4.4 | 07 D4; 07 Flag 41 |
| ADJ-4 | The I.8 readout: "report-only" or an exploratory secondary | (a) | the user's P0 decision (pr §16.3, §10.6), am1 RD-B8 | 07 symbol table and D9; 07 Flag 42 |
| ADJ-5 | 06 §6.2's per-run record of non-deterministic ops | (a), by the user's ruling at gate-ledger Entry 16 | Entry 16 | none: 06 waits for `fix/det-capture` |

### ADJ-1. The scope of the two config layers — (a)

- **The disagreement.**
  - pr §10.7 A05 (l.2083–2089) says G3 freezes `configs/runs/*.yaml` "with every field
    except `lr` and `compute_cap_gpu_s`". Read literally, a sweep point's `lr` and the
    anchor's 1e-3 would also live in derived files.
  - A05's next sentence says the derived files hold "(the sweep winner; cap_S)". Its *Why* says
    the two values "exist only mid-grid". A sweep point's lr and the anchor's lr are neither
    a winner nor mid-grid. So A05 contradicts itself.
- **The binding reading: RD-C4** (am1 l.264–270). The frozen layer holds every value known at
  G3, including each sweep point's lr and the anchor's 1e-3. A derived file holds only what
  appears mid-grid: a P final's winning `lr`, an S sweep point's `compute_cap_gpu_s`, and an
  S final's `lr` and `compute_cap_gpu_s`.
- **Why it binds.**
  - RD-C4 is one of the 30 readings that am1 files verbatim. The user approved am1 at
    gate-ledger Entry 12 (2026-11-20); the readings were confirmed under the user's
    delegation (Entry 9). Am1 is later than pr, it is part of the pre-registration record,
    and it was put to the user as this exact question (`phase3-user-review.md`, "RD-C4").
  - It also takes A05's own *Why* at its word. A value known at G3 is stronger evidence
    inside the G3 manifest than in a side file written later.
- **The implementation complies.** This was checked on the files, read-only, in the main
  checkout.
  - `runner.grid._cell_runs` puts `SWEEP_LRS[x]` in each sweep point's config, `ANCHOR_LR`
    in each anchor's and `None` in each final's `lr`. No grid config sets
    `compute_cap_gpu_s`, so it is null in the frozen layer.
  - `runner.resolve.required_derived` lists the derived keys by kind and arm.
    `merge_derived` fills a frozen null only. `runner.sweep._prepare_derived` refuses a
    derived file for any run that takes none.
  - The committed configs agree:
    - `p2-forda-b1-jepa-s0-lrA` has `lr: 0.0003`;
    - `p2-forda-b1-jepa-s0` has `lr: null`;
    - `p6-cifar100-b1-jepa-s0` has `lr: 0.001`.
  - `configs/derived/` holds 120 files, 90 for P2 and 30 for P3: 36 P finals, 24 S sweep
    points and 60 S finals. None is for a P sweep point, an anchor or Arm R.
- **Edits.**
  - pr stays as filed.
  - Methods already follows RD-C4.
  - Two specs repeat A05's literal clause and should each gain a pointer to RD-C4: 05 §3
    l.234–239 and 06 §7.3 l.891–894. Neither is edited here.
    - 05 is outside this review's file list.
    - 06 waits until `fix/det-capture` merges. That branch rewrites much of 06 and
      appends Flag 28 at the end, where a new flag would collide.

### ADJ-1b. Where a derived file's sha256 is recorded — **ESCALATE** (b)

This is not one of the five conflicts. It turned up while checking ADJ-1, and no filed reading
covers it.

- **The deviation.**
  - pr defines "Ledger" as `results/gate-ledger.md` (l.83). A05 (l.2085–2087) says each
    derived file's sha256 "is recorded in the ledger when written". It also says the
    preflight checks each derived file "against its ledger record".
  - As built, `runner.sweep.write_derived` records the sha256 in `results/derived.csv` when
    the file is written. Each row holds the run id, sha256, fields, writer, UTC time and an
    `inputs_sha256`. Preflight PF07b checks the file against that row (02 §4.2, item 4,
    "The two layers"; 06 §7.3, PF07b).
  - The gate ledger holds no derived sha256. Entries 15 and 16 cite the commits that hold
    the derived layer (`193490a`, `d7b0f04`).
  - The choice was an engineering one: phase-2 digest 06 item K9 ("PROPOSED
    `results/derived.csv` machine record, cited by the ledger") and phase-3 digest D G-11
    ("A CSV, because a markdown ledger cannot be machine-checked"). It is not one of am1's
    readings, and no user ruling on it was found. RD-C4's filed text calls the derived files
    "ledger-hashed" but does not say which ledger.
- **The runs it touches.** Every run that has a derived file: the P finals, S sweep points
  and S finals.
  - So far that is the 120 files of P2 and P3.
  - P4 adds its own as its `lrsel` and `cap` rows run, and P5 follows.
  - P1 (before G3), the P sweeps, the anchor and Arm R have no derived file.
- **Could it have influenced a result?** No.
  - Where a hash is kept changes no value. Each derived value is written once and carries
    the hash of its inputs, so it can be re-derived from the sweep and cap records.
  - PF07b's check is as strict as a ledger lookup would be. `derived.csv` is committed with
    each phase's records, as the ledger is committed at each phase gate.
  - The open question is only whether the as-built record is the one the frozen text names.
- **What the user is asked.**
  - One option is to record a reading that `results/derived.csv`, cited by the gate-ledger
    entries, is A05's "ledger record".
  - The other is to have the derived sha256s transcribed into the gate ledger, for
    instance at each phase gate.
  - Until then, Methods l.1041–1042 ("each derived file's hash is recorded in the ledger
    when it is written") is accurate only under the first option, and should not be
    finalised.

### ADJ-2. 03 §1b.3 and the validation splits — (a)

- **The disagreement.** 03 §1b.3's preamble said "val is never published and is carved from
  the published train split by R7". The table below it, §2.2 and §4 say otherwise:
  - SpeechCommands uses the official `validation_list.txt` (9,981 clips), a published val
    split;
  - AudioMNIST publishes no split at all, and its val is an 8-speaker block of 4,000 clips;
  - the tabular sets publish no split, and R7 carves test and then val from all rows.
- **The binding reading.** pr §10.7, "The validation split" (l.1977–1981), says the val split
  "is 03 §4's" and lists the rules:
  - a stratified 10% of the published train split, `rng(0)`, for time series and the anchor;
  - the official list files for SpeechCommands;
  - the speaker-disjoint 8-speaker block for AudioMNIST;
  - the stratified 90/10 split of the 80% train pool for tabular.

  ED §1 agrees: SpeechCommands uses its official lists, and AudioMNIST has a pinned
  speaker-disjoint split.
- **The implementation complies.**
  - `data/speech.py` reads `validation_list.txt` and `testing_list.txt`.
  - `data/audiomnist.speaker_split` assigns 12 test, 8 val and 40 train speakers.
  - The manifests' `split_counts` match: `sc35` val 9,981, `audiomnist` val 4,000, `forda`
    360, `adult` 3,907, `cifar100` 5,000.
- **The edit.** The preamble now lists the val rule by what each source publishes, and it
  points to §4 and to pr §10.7. It changes no split, count, index file or hash. 03 Flag 42
  records it.

### ADJ-3. 07 D4's data-side expectation against the filed residuals — (a)

- **The disagreement.** 07 D4's *Why* said the shared-basis assumption "*is* nearly true" on
  the data side. The residuals P0 filed (`prereg/predictions-v1.csv`, `decoupling_residual`;
  one value per dataset, because δ_dec has no predictor input) are:
  - Jannis 0.031 and Helena 0.043, the only small ones;
  - Adult 0.161, FordA 0.180, ElectricDevices 0.215, SpeechCommands 0.265, AudioMNIST 0.306
    and PenDigits 0.360;
  - the CIFAR-100 anchor 0.475.
- **Why this is (a), not (b).** The binding text is pr §4.1's D4 row and §4.4.
  - It pins the rule: Σ₁₁ = Σ ⊙ P, Σ_X1 = Σ·diag(ρ), `eigh(Σ₁₁)`, c_k = v_kᵀΣ_X1v_k,
    r_k = |c_k|/a_k.
  - It files δ_dec as a column. It sets no threshold on it, attaches no expectation to it,
    and makes no rule depend on it.
  - The code computes and files δ_dec as specified (`mu/spectrum.py`), and no analysis
    module reads it.
  - So nothing that was implemented departs from anything binding. What failed is a
    rationale in a lower-ranked spec: a forecast, not a pin.
  - The rule's own justification is the pairing argument: the diagonal keeps each c_k with
    its a_k when the basis is only approximate. That argument does not depend on how small
    δ_dec is. A large δ_dec weakens how closely the estimate tracks the theory's c_k, and
    that is what threat C6 discloses.
- **The edit.**
  - 07 D4 has a dated post-P0 bullet with the filed values. It says the rule is frozen and
    unchanged, and that the paper discloses the gap as threat C6.
  - The D4/D5 note now calls the data-side mismatch "partial" instead of "small".
  - The bullet does not compare δ_dec with the paper's Table 6 commutator, because they are
    different measures. The Table 6 value is still relied on through 07 and was not
    re-checked against the paper here.
  - 07 Flag 41 records it.

### ADJ-4. The status of the I.8 readout — (a)

- **The disagreement.**
  - "Report-only" appears in pr §13's I.8 paragraph (l.2436–2438) and in 07: the symbol
    table, the §3 diagram, D8, D9, D15, §5.2, §8 item 2, Appendix A and Flag 24.
  - "An exploratory secondary" appears in pr §7 (l.1532–1536), pr §10.6 (l.1924–1932), pr
    §13's closing paragraph (l.2466–2469), pr §16.3, pr §15 row C2 (l.2662), am1 RD-B8
    (l.224–230) and 04 §7.5. There it gets a within-domain Spearman with d and a CI from
    analysis id 7.
- **The binding reading: an exploratory secondary.** It has no threshold, no verdict, never
  enters `trigger_fires`, the smoke pair, θ\* or any H1–H5 test, and is never promoted.
- **Why it binds.**
  - "Report-only" is the 2026-11-09 ruling (07 §8 item 2). The user's P0 decision came
    later (2026-11-18T16:05:06Z, pr §16.3) and explicitly added the exploratory secondary.
    Pr records that decision in §7, §10.6, §13's closing paragraph, §15 C2 and §16.3.
  - Am1's RD-B8 then fixed how it is reported.
  - The two labels agree on everything that matters for inference: neither lets the
    readout into a test. So the later, specific decision governs the label. The exclusion
    list in pr §13's "report-only" sentence stays binding word for word.
- **The implementation complies.**
  - `analysis.robustness.frac_eq` implements RD-B8, with a Spearman and a CI and no verdict.
  - The scorecard labels it exploratory.
  - `mu.aggregate.degeneracy_report`'s trigger reads `frac_unstable`, never the `_eq`
    fields.
- **The edit.**
  - 07's symbol-table row and D9's heading now give both statuses.
  - D9 has a *Status* bullet that says how to read the "report-only" labels that remain,
    each of which records the 2026-11-09 filing.
  - 07 Flag 42 records it.
  - pr §13 stays as filed.

### ADJ-5. 06 §6.2 and the record of non-deterministic ops — (a), by the user's ruling

- **The disagreement.** 06 §6.2 (l.627–632) says each warn-only determinism warning "is
  captured once into `events.jsonl`, so we have a per-run record". For P1–P4 that is false
  for the only such warning that occurred.
  - `train/loop.py:209` matched only PyTorch's generic wording. The fused attention
    backward's message, "Flash Attention defaults to a non-deterministic algorithm…",
    reached only the child's stderr, which the queue appends to `runs/<id>/child.log`.
  - The fix on `fix/det-capture` (06 Flag 28 and 99 §10.6 item 45 on that branch) records it
    in `events.jsonl` as `warning_kind: attention_kernel` from P5 on, and no longer in
    `child.log`.
- **Why this is (a).**
  - No text that outranks 06 requires the record. Searches for determinism, the
    deterministic-algorithms settings, `events.jsonl` and `child.log` find no such
    requirement in pr, am1 or the rank 1–4 files: pr §14 covers only the μ pipeline's
    determinism.
  - So this was an implementation-vs-spec defect, not a departure from the pre-registration.
  - It has already been put to the user, who ruled at gate-ledger Entry 16 (2026-11-21):
    "Fix during P4, no amendment". It is an evidence fix, merged after P4 and before the P5
    smoke, and disclosed in the paper.
  - Under that ruling, 06 §6.2 reads as follows:
    - the per-run record is the run's `child.log` for P1–P4, one line per attempt;
    - it is `events.jsonl` from P5 on.

    The as-built system matches that reading. Nothing is resolved here that the user had
    not already decided. If the controller counts 06 itself as the binding text, this entry
    is (b), already escalated and ruled; the facts below are the ones an escalation would
    carry.
- **The runs it touches.** Checked read-only on 2026-11-30 by grepping every
  `runs/*/child.log` and `events.jsonl`.
  - The attention message is in the `child.log` of every Arm P run, whose predictor uses
    attention, and of every B1 (ViT) Arm S run. It is in no B2 or B3 Arm S run, no Arm R
    run and no CPU row. By phase:
    - P1: 43 of 61 runs (27 Arm P, 16 Arm S);
    - P2: 66 of 162 (45 Arm P, 21 Arm S);
    - P3: 22 of 54 (15 Arm P, 7 Arm S);
    - P4, which is running: every run started so far, 3 of 3.
  - A resumed run has one line per attempt. `p2-elecdev-b3-jepa-s0`, resumed after the
    Entry 14 power-off, has 2.
  - No `child.log` holds any other determinism message, and no `events.jsonl` holds a
    determinism event. So the attention backward is the whole non-deterministic residue
    that P1–P4 recorded.
- **Could it have influenced a result?** Not through the record.
  - Where a warning is logged changes no computation. The fix's CPU before/after check
    found the model, optimizer and RNG state bitwise identical (06 Flag 28 on the branch).
  - The kernel the message describes was measured on 2026-11-21: all 34 grid attention
    shapes were bitwise identical over 10 repeats, and the negative control was detected
    (Entry 16).
  - That measurement does not cover P1's pilot shapes. P1 fed the G2 and G3 gates, and
    `results/results.csv` holds no P1 row, so no P1 run enters an H1–H5 statistic.
  - The smokes' blind "0 determinism warnings" is 06 §7.2's matter, ruled at the same entry.
- **The edit.** None in 06 now. Once `fix/det-capture` has merged, 06 §6.2's `warn_only`
  bullet should gain a sentence on the record before and after the fix:
  - for P1–P4 the capture matched only the generic wording, so the attention backward's
    message is in each run's `child.log` (one line per attempt) and `events.jsonl` has no
    `determinism_warning`;
  - from P5 on it is an `events.jsonl` event with `warning_kind: attention_kernel`, no longer
    in `child.log`;
  - an audit of P1–P4 reads `child.log`.

  That edit adds a 06 flag citing this entry. The paper's disclosure (Entry 16) should name
  `child.log` as the P1–P4 record.
