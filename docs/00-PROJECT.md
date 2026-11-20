# 00-PROJECT — The μ Pre-Flight Gauge

**Single entry point for every future session.** If you are a Claude session (or a human)
resuming this project, read this file first, then follow §7 ("How to resume work").
**Status (2026-11-19):** research phase complete · documentation pass complete (red-teamed,
all 326 citations verified) · gate 1 frozen (`prereg-v1`) · **Phase 2 (training and evaluation
stack, queue, run entry point, phase smoke) built and CPU-verified, merged into `main` at `79adaa8`; P1
configs and queue generated; docs re-read against the merged code; nothing has run on the GPU**
· next: the user's Phase-2 review (`docs/superpowers/phase2-user-review.md`), then the P1 smoke
and P1 · zero GPU-hours spent.

---

## 1. What this project is

This is an original machine-learning research project, run end-to-end on a single consumer
laptop (RTX 3050, 4 GB VRAM), targeting an arXiv (cs.LG) paper. The scientific object is a
bridge between two JEPA literatures that currently do not cite each other. On one side,
Drive-vs-Decay (arXiv:2610.02344) is the field's only quantitative theory of JEPA training
dynamics: it derives a per-mode **stability ratio μ = γ/σ** — a drive force from
predictable structure versus a decay force toward representational collapse — that is
computable **on CPU, before any training**, from the dataset's token statistics and the
model recipe. On the other side, a 2026 wave of careful negative results (time series
arXiv:2609.31680, tabular arXiv:2609.25541, EHR arXiv:2610.29528, medical OOD
arXiv:2609.16551) asks "when does JEPA pretraining help at all?" and answers with a shrug:
benefit is backbone-dependent, mechanism unknown, no predictive theory of domain fit
exists. We test — under pre-registration, with every threshold frozen before the first GPU
run — whether μ predicts where JEPA pretraining beats matched from-scratch training across
a 3-backbone × 8-dataset grid spanning time series, audio, and tabular data.

The project's defining constraints shape everything: a hard 300 GPU-hour budget (planned
spend ≈ 177 h against a 240 h working cap) on a 4 GB-VRAM GPU, no paid APIs, no cloud, and
an explicit commitment that **every possible outcome is publishable**. That last property
is engineered, not hoped for: a three-link mediator chain (μ → realized early rank/collapse
trajectory → benefit) is logged for every run, so any null localizes to a specific broken
link — either the theory does not transport off-domain (a scoping result for the field's
only dynamics theory) or early-phase stability is not the bottleneck for transplant benefit
(eliminating the leading candidate mechanism for 2609.31680's backbone puzzle). The work
was selected by a multi-agent pipeline (literature survey → gap analysis → four candidate
questions → four adversarial reviews → decision memo), and the winning question survived
the harshest review on the slate with all eight of its required repairs folded in.

## 2. The question and the five hypotheses, in brief

The binding, final wording of the research question lives in
`research/question/decision-memo.md` §4.1 and is restated with full context in
`research/question/research-question.md` §1. Compressed:

> Does the CPU-computable stability ratio μ = γ/σ (arXiv:2610.02344), with the full μ
> pipeline frozen, code-hashed, and timestamped before the first GPU run, predict — under
> pre-registration — the within-domain rank-ordering and within-domain balanced sign of
> JEPA-pretraining benefit over matched from-scratch training, across 3 backbone families ×
> 8 datasets (3 time series, 2 audio, 3 tabular), with incremental value over trivial
> baselines, every null localized by a three-link mediator chain, and μ's factorized
> structure tested against a variance decomposition of the benefit grid?

**Headline framing (binding, decision-memo change 8):** the paper leads as (a) the first
external-validity test of the field's only quantitative JEPA dynamics theory outside its
home regime, and (b) the first candidate mechanism for the backbone-dependence puzzle of
2609.31680. The zero-GPU go/no-go gauge is the corollary, scoped to small-scale transplants.

The five pre-registered hypotheses (full mechanism → prediction → falsification detail in
`research/question/research-question.md` §4; thresholds there are frozen at gate 1):

| # | Name | One-line claim | Primary statistic |
|---|---|---|---|
| H1 | Off-domain rank transport | Within each domain, higher unstable-mode count → larger JEPA benefit | Within-domain Spearman ρ ≥ +0.5 in ≥ 2 of 3 domains; pooled hierarchical estimate CI > 0 |
| H2 | Phase-boundary sign prediction | A frozen μ threshold classifies benefit *sign* | Within-domain **balanced** sign accuracy ≥ 0.75 over sign-resolvable cells |
| H3 | Factorization ↔ backbone mechanism | Benefit grid is main-effect-shaped (μ's factorization demands it) and μ's predictor-side factor matches the backbone ordering | Main effects ≥ 60% of non-seed variance; backbone rank match in ≥ 2 of 3 domains |
| H4 | Three-link mediator chain | μ → realized early rank trajectory (L1) → benefit (L2); any failure localizes | L1: ρ(μ, early-rank slope) ≥ +0.7 in all 3 domains |
| H5 | Incremental value over trivial baselines | μ beats dataset size, spectral slope, intrinsic dimension, side-ablated μ, and a one-epoch diagnostic | Pooled within-domain ρ advantage ≥ 0.10 (paired bootstrap) |

H1+H2 are the confirmatory family; H3–H5 are first-class but secondary for multiplicity
control. **Why hypotheses come with falsification criteria at all:** arXiv has no
gatekeeper, so credibility is earned by making predictions that can visibly fail — a
threshold chosen after seeing the data proves nothing (`research/constraints.md`, rigor
section; review 1 §4.4 called the un-frozen alternative "a garden of forking paths").

## 3. Current state

| Pipeline stage | Status | Artifact |
|---|---|---|
| Literature survey (9 slices, ~180 verified papers) | ✅ done | `research/literature/00…08` |
| Gap analysis (2 hunters + synthesis) | ✅ done | `research/gaps/` |
| Candidate questions (4) + adversarial reviews (4) | ✅ done | `research/question/candidates.md`, `reviews/` |
| Question selection (binding decision) | ✅ done | `research/question/decision-memo.md` |
| Hypotheses + experiment design (~208 runs, ≈177 GPU-h) | ✅ done | `research/question/research-question.md`, `experiment-design.md` |
| Documentation pass (this file, architecture specs, paper outline, red-team audit) | ✅ done | `docs/` (audit log: `docs/architecture/99-redteam-report.md`) |
| Implementation (code) | Phase 1 CPU slice ✅ done (branch `phase1-p0`: data, tokenizers, masks, μ pipeline, H5 controls, recipes; 744 tests). Phase 2 (training and evaluation stack) 🔄 built and **CPU-verified only** (branch `phase2-train`, merged into `main` at `79adaa8`; plan `docs/superpowers/plans/2026-11-19-phase2-train-stack.md`): optimizer and schedules, data path, stopping rules, atomic checkpoints, the epoch loop, Arm P (`JepaArm`) and Arm S (`SupArm`), frozen evaluation protocol, run identity and preflight, environment fingerprint, budget ledger, GPU sidecar, disk watchdog, the run entry point (`runner.run`) and queue supervision (`tools/runqueue.py`), thermal re-bench, the R16 eval-timing pass, the phase smoke (`tools/smoke.py`), P1 analysis and G2 verdict. The test suite hides the GPU, so no test touched it; `make check` on the final head (`79adaa8`, which includes the final whole-branch review's fixes) was 1450 passed, 2 deselected (a network test and the `[cuda]` resume case; the controller's run, ledger `docs/superpowers/ledgers/2026-11-19-phase2-train-stack.md`). A CPU rehearsal drove 4 real P1 rows through the real queue (review page). The 51 `p1a` configs and the 53-row `p1a.csv` queue are generated, the configs pinned by `configs/runs/MANIFEST-p1.sha256`. 0 GPU-h. **One open risk:** a single unreproduced bitwise divergence of two CPU training processes under load (06 §7.1; review page item 9). What it decided: `docs/architecture/99-redteam-report.md` §7. Phase 3 (the grid stack) 🔄 built and **CPU-verified only** (branch `phase3-grid`, **not yet merged into `main`**; plan `docs/superpowers/plans/2026-11-19-phase3-grid-stack.md`): the GPU and CPU evaluation stages, the feature cache, kNN, the retrieval audit and the attentive probe, Arm R, `results.csv` (33 columns, staged rows), sweep mode and the seed-0 continuation, LR selection and cap_S through a derived config layer, the G3 cost model, walk and tool, the grid generator and `cells.csv`, the queue's evaluation actions and uncharged CPU rows, the throughput halt, budget categories, the phase-gate ladder and its executors, benefit, H1–H5 and the scorecard, the gate-block renderers, the weekly report and the scoop sweep. 0 GPU-h. Every ambiguity in the frozen text is implemented as one reading, filed in `analysis.frozen.READINGS` (30 at this writing, a count the code owns) and put to the user on `docs/superpowers/phase3-user-review.md`. **The bad news there:** re-pinned with the merged cost model, G3's central estimate still picks L0-B, but with **1.393 h** of headroom on test (i), not ≈ 4.9 h, so about 1.4 h of G2 debugging or a launch overhead above ≈ 56 s per child moves it to L0-C, which subsamples SC to 25% instead of 50% (05 Flag 23). Cross-task X12 (the executors of ladder items 1 and 2, with reading RD-C6) and Task 26 (the CPU rehearsal: forda b1, 18 of 18 rows) are done. The final whole-branch review (verdict: with fixes, no Critical) and its one fix round have landed: the measured P ratios are bucketed by continuation (R-X12g), and every phase gate projects the grid's disk use. **Second piece of bad news:** on T26's measured checkpoint sizes the grid reaches ≈ 62 GB against the 58 GB halt, so the review page §9.6 asks the user to approve deleting `ckpt/last.pt` and `ckpt/best.pt` once a run is garbage-collected (≈ 30 GB freed; it replaces 06 §8.3's keep rule). A second one-off CPU last-bit divergence (one float32 ulp, in a resume test run during P1) is on the page and in 99 §10.3. The re-review approved; the cheap final checks passed on the final head (frozen set unchanged since `prereg-v1`, `verify --hash-only` rc 0, `MANIFEST-p1` 51 OK). `make check` on the final head is deferred until P1 ends, because every P1 train row is a throughput measurement that prices G3. What it decided: `docs/architecture/99-redteam-report.md` §10 | `src/`, `configs/`, `tests/`, `tools/` |
| μ-pipeline freeze (gate 1) | ✅ done 2026-11-18. P0 ran μ on all 37 pool rows (77 cells) on CPU, 0 GPU-h; not degenerate (10/24 grid cells saturated, 0 zero). Frozen as commit `8051120`, tag `prereg-v1`, pushed to the private remote `ObvMamut/jepa-mu-prereg` (GitHub receipt in ledger entry 6). **Pending:** the user reviews prereg §16.4's G1 confirmations before any GPU run; a rejection is an amendment-0 entry | `prereg/preregistration.md`, `prereg/MANIFEST-v1.sha256`, `prereg/predictions-v1.csv`; `results/gate-ledger.md` entries 1–6; `docs/audits/p0/`, `docs/audits/g1/` |
| Pilot (gate 2) + grid freeze (gates 3–4) | ⬜ not started. P1 is ready to queue but waits for the user's review; estimated ≈ 15.6 GPU-h (the ~10.4 GPU-h of timing runs, smoke pair and re-bench plus the ≈ 5.2 GPU-h timing pass, 05 P1; 5.2% of 300; peak VRAM projected ≤ 1.82 GiB of 3.3 GiB). Before it, the phase smoke ≈ 0.5–2 GPU-h (estimate, unmeasured), charged to `reserve/phase-smoke`; P1 + smoke ≈ 16–18 GPU-h ≈ 5.4–5.9% of 300. §4's "~10.4" counts the first part only | `configs/queues/p1a.csv`, `configs/runs/p1/`; `docs/architecture/05-experiments.md` P1 |
| Grid phases P2–P7 | ⬜ not started. The code is built (Phase 3, CPU only). P2 is ≈ 21.9 GPU-h projected at scenario H, L0-B (finals 16.925 + sweep points 3.611 + row 13's GPU stage 1.322), plus its smoke ≈ 0.2–0.7 GPU-h (Phase-3 review page §1.5; projections, not measurements) | `runs/` (does not exist yet) |
| Analysis, paper, arXiv submission | ⬜ not started | `docs/paper/` |

**GPU-hours spent so far: 0** (only `tools/bench_gpu.py` micro-benchmarks, 2026-11-08;
Phase 2 and Phase 3 ran on CPU only). Nothing in the experiment matrix has run. The raw trees and
processed builds of all 20 dataset slugs are on disk (`docs/architecture/03-data.md` §2;
manifests in `data/manifests/`).
**Next:** the user's Phase-2 review, `docs/superpowers/phase2-user-review.md`, which also
carries the still-pending prereg §16.4 confirmations; then the P1 smoke and P1, the pilot (G2;
M3 below). The Phase-3 review, `docs/superpowers/phase3-user-review.md`, comes next: its §1
(the budget headroom and how much G2 debugging it allows) should be read before G2, and its
readings must be confirmed or rejected before G3 and amendment 1, so before P2's first run.
*Merging Phase 3 (plan ruling R13):* merge `phase3-grid` into `main` only while no P1 run is in
flight. Phase 3 adds the CPU stage's thread pin to the environment fingerprint, so a baseline recorded
on the Phase-2 code makes PF11 refuse every launch on the merged code until the user re-records it
(`tools/env_baseline.py --record --replace "<reason>"`, after a ledger line marking the cohort
boundary; Phase-3 review page §9.3). Loud, never silent.

**Before G2: what must happen, in order (pre-G2 note, 2026-11-19; the review page's "After this
page" list).** This is not a gate event, so it has no gate-ledger entry; the ledger records each
step below when it happens. Every command runs from the repository root with the queue's own
prefix, `uv run --frozen --offline --no-sync python -I`, which never changes the venv.

1. **The user's review** (`docs/superpowers/phase2-user-review.md`): prereg §16.4 items 1–18,
   the Phase-2 readings R5, R6 and R9, the R16 additions, the machine policies (lid,
   package holds, NTP, how the queue starts), and one root command that reads the kernel log
   for the one CPU divergence (item 9; stop and investigate if it shows hardware errors).
   About an hour, most of it reading.
2. **Any amendment-0 entry.** A rejected reading becomes an entry in
   `prereg/amendment-0-g1-confirmations.md` with tag `prereg-v1.0.1`, before any GPU run.
3. **The package hold (and chronyd), if the user chooses them:**
   `sudo xbps-pkgdb -m hold nvidia linux6.18 linux` (06 §8.2).
4. **The environment baseline:**
   `uv run --frozen --offline --no-sync python -I tools/env_baseline.py --record`, after
   step 3, so that the baseline is the environment P1 actually runs on (06 §1.3). Until it
   exists, PF11 refuses every launch. If Phase 3 is merged after this step, the user re-records it
   with `--replace` before P2 (R13, above).
5. **The P1 smoke test**, the code's first GPU contact, on the exact commit that will run P1.
   First note the idle GPU temperature (`nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader`),
   then run
   `uv run --frozen --offline --no-sync python -I tools/smoke.py --phase p1 --device cuda --i-confirm-gpu`.
   Prerequisites, checked by the real preflight: AC power (PF09), nothing else on the GPU
   (PF10), no modified, untracked or ignored files in `src/`, `tools/`, `tests/`, `prereg/`,
   `configs/` (`configs/runs/` is hash-checked by PF07 instead), `pyproject.toml`, `uv.lock`,
   `.python-version` or `Makefile` (PF01); a refusal prints the failing check and creates
   nothing. Exit status: 0 passed, 1 ran and failed, 2 usage or refused before launch, 3
   preflight refused, 4 preflight crashed or timed out (06 §7.2). For each of the 50 P1 shapes, about 50 steps through the real entry point and
   preflight, a kill on the first checkpoint and a checked resume; then one probe per shape
   and the GPU bitwise resume test. **≈ 0.5–2 GPU-h** (estimate, unmeasured: 50 shapes × ~50
   steps + a resume replay + per-child start-up, then the probes and the GPU determinism
   test), charged to `reserve/phase-smoke`; P1 + smoke ≈ 16–18 GPU-h ≈ 5.4–5.9% of the 300
   GPU-h budget. A CUDA determinism warning on any shape, or a failed GPU determinism test,
   fails the smoke; that is a finding for the user (accept the residue with a ledger entry,
   or replace the op), not a smoke bug. To re-run a failed smoke on the same commit, first
   `mv runs/smoke/p1-<commit12> runs/smoke/p1-<commit12>.failed-1` (it refuses an existing
   run directory); the re-run overwrites `results/smoke/p1.json`, so copy that first to keep
   it. Write the smoke's commit into the gate ledger, but commit that entry, and anything
   else, only after the P1 queue ends: the queue stops when `HEAD` moves, and `results/` is
   outside the preflight's clean-tree check (06 §7.2).
6. **Let the GPU cool.** Start the queue only once the same `nvidia-smi` reading is within
   2 °C of the idle value from step 5 (≈ 15–30 min is a guess, not a measurement). The
   queue's first row is the thermal re-bench, which must start cold: a warm start makes its
   "cold" window warm, biasing D = late/cold toward "no throttling", and D sizes the tabular
   epoch caps. No code enforces this.
7. **The P1 queues**, started by hand (06 §8.1; review page item 7):
   `uv run --frozen --offline --no-sync python -I tools/runqueue.py --queue configs/queues/p1a.csv --lid inhibit`
   (or `--lid allow`, item 4; while the first row runs, in a second terminal:
   `elogind-inhibit --list`). P1 is ≈ 15.6 GPU-h estimated (5.2 % of 300); `p1b`, the plateau
   pilots, follows once the tabular time-caps are measured. An out-of-memory run has no
   scripted micro-batch fallback; it is a manual step of about 1 h (review page item 12).

## 4. Roadmap: from here to arXiv

### 4.1 Why the roadmap has this shape

Three principles order the stages (all from `research/question/experiment-design.md` §0):

1. **Predictions are filed before compute is burned.** The μ pipeline — tokenizers, mask
   distributions, aggregation statistic — is itself the predictor under test, so it is
   frozen, code-hashed, and timestamped *before any GPU run* (gate 1). This both blocks
   post-hoc tuning and serves as scoop insurance in a field moving at ~10 papers/week.
2. **The cheapest decisive experiment runs first.** μ costs zero GPU; a ~10 h pilot
   re-derives every wall-clock estimate on *this* GPU (published A100-hours convert to
   3050-hours at ~3–8×, so trusting them would be fatal); only then is the grid composition
   frozen and the grid run, cheapest domain first.
3. **Note the ordering subtlety:** gate 1 (μ-pipeline freeze — the *predictions*) comes
   **before** the pilot; gate 3 (grid-composition freeze — the *measurement plan details*
   that depend on measured timings) comes **after** it. The pilot may only change which
   named candidate fills a dataset slot — never the cell count, domains, or thresholds.

```mermaid
flowchart TD
    accTitle: Project roadmap from research phase to arXiv submission
    accDescr: Completed research phase feeds the documentation pass, then implementation, then gate 1 freezing the mu pipeline on CPU, then the week-one pilot, then gates 3 and 4 freezing the grid in the pre-registration, then the five grid phases from time series through the CIFAR-100 anchor, then evaluation, analysis, and paper writing to arXiv. Three standing switch triggers can divert to the fallback project at any point before the grid completes.

    done["✅ Research phase<br/>(survey → gaps → question → design)"]
    docs["✅ Documentation pass<br/>docs/ specs (this file + architecture + paper outline)"]
    impl["🔄 M1 — Implementation<br/>μ pipeline, data, training, eval harness<br/>(src/, configs/; 0 GPU-h; Phase 2 built, GPU smoke pending)"]
    gate1["✅ M2 — Gate 1: μ-FREEZE + PRE-REGISTRATION<br/>μ on all 24 cells + controls, CPU only;<br/>code hash + timestamp (P0, 0 GPU-h)"]
    pilot["M3 — Gate 2: week-one pilot<br/>per-slot timing, μ-boundary smoke test,<br/>thermal re-bench (P1, ~10.4 GPU-h)"]
    freeze["M4 — Gates 3+4: grid freeze<br/>slots fixed from pilot numbers, re-budget ≤180 h,<br/>commit-time scoop re-sweep"]
    grid["M5 — Grid phases (~158.5 GPU-h)<br/>P2 time series → P3 AudioMNIST → P4 SpeechCommands<br/>→ P5 tabular → P6 CIFAR-100 anchor"]
    eval["M6 — P7 evaluation + analysis<br/>probes, kNN, floors, audits (~5 GPU-h);<br/>H1–H5 scorecard, mediator chain, variance decomposition"]
    paper["M7 — Paper writing<br/>docs/paper/outline.md → draft → arXiv cs.LG"]
    fallback["Fallback: jepa-scaling-down-phase-diagram<br/>(decision-memo §5; anchor infrastructure carries over)"]

    done --> docs --> impl --> gate1 --> pilot --> freeze --> grid --> eval --> paper
    gate1 -. "pipeline trigger:<br/>μ degenerate on pilot data" .-> fallback
    pilot -. "pilot-budget trigger:<br/>grid cannot fit ≤180 h" .-> fallback
    freeze -. "scoop trigger:<br/>μ-bridge paper appears" .-> fallback

    classDef complete fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef active fill:#fef9c3,stroke:#ca8a04,color:#713f12
    classDef todo fill:#dbeafe,stroke:#2563eb,color:#1e3a5f
    classDef fb fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    class done,docs,gate1 complete
    class impl active
    class pilot,freeze,grid,eval,paper todo
    class fallback fb
```

### 4.2 Stage-by-stage

| Milestone | What happens | GPU-h | Exit criterion |
|---|---|---|---|
| M1 Implementation | Build from `docs/architecture/` specs: μ pipeline (CPU), dataset manifests + loaders, JEPA + supervised training loops with checkpoint/resume, SVD mediator logging, probe/kNN eval. Test on tiny synthetic data. | 0 | All unit/smoke tests pass on CPU + the GPU phase smoke (≈ 0.5–2 GPU-h est., `reserve/phase-smoke`) |
| M2 Gate 1 | Run μ on all 24 cells + all H5 controls (CPU). Write the pre-registration document (thresholds copied verbatim from `research-question.md` §4), hash the μ code, timestamp both. | 0 | Hash + timestamp committed; unstable-mode count non-degenerate (else **pipeline trigger**; ruled reading 2026-11-09: fires iff all 24 cells have `frac_unstable` ≥ 0.99, or all 24 have zero unstable modes — `07-mu-estimator.md` D9) |
| M3 Gate 2 (pilot) | P1: one B1 run per dataset slot (≤30 epochs) to measure real wall-clock; CIFAR-100 μ-boundary smoke test (2 configs straddling the published boundary — ruled 2026-11-09: the predictor init-gain pair `-mulo`/`-muhi` that P0 selects from a pre-listed grid, `07-mu-estimator.md` D13); 1 h sustained thermal re-bench. | ~10.4 | Measured per-cell costs recorded; smoke test reproduces the home-regime boundary (else our μ code is wrong — fix before proceeding) |
| M4 Gates 3+4 | Fix the 8 slots (swap in pre-listed alternates only if a pilot measurement or download failed), re-budget the matrix ≤ 180 h, re-run review 1's scoop queries q1–q8. *As decided by the user (2026-11-09 and 2026-11-18):* G3 passes iff (i) the training matrix (experiment-design §6 rows 1–14) is ≤ 180 h **and** (ii) the all-in projection (matrix + reserve-funded LR sweeps and fixed-horizon continuations) is ≤ 240 h. If not, a pre-registered degradation rule shrinks SpeechCommands first, then drops one tabular slot, then cuts the LR sweep to 2 points (`05-experiments.md` G3). The 3 tabular IDs follow the TAB ID rule there (confirmed by the user at the G1 checklist, 2026-11-18). | 0 | Pre-registration amended + re-timestamped; both budget tests pass after the degradation rule (else **pilot-budget trigger**); no scoop (else **scoop trigger**) |
| M5 Grid | P2 TS (~14 h) → P3 AudioMNIST (~15.5 h) → P4 SpeechCommands (~45 h) → P5 tabular (~54 h) → P6 anchor (~30 h). Order = cheapest decisive first; a two-domain interim analysis exists before the two expensive blocks. | ~158.5 (+ ~3 mediator overhead inside the runs) | All 24 cells × arms P/S/R complete with ≥ planned seeds; mediator logs present for every pretraining run |
| M6 Analysis | P7 probe/kNN/attentive/retrieval-audit fits; H1–H5 scorecard against frozen thresholds; mediator-chain link verdicts; variance decomposition; identify the outcome branch. | ~5 | Every pre-registered statistic computed; outcome branch of `experiment-design.md` §9 identified |
| M7 Paper | Fill `docs/paper/outline.md` for the realized branch; verify every citation via arXiv API; build figures from logged CSVs; internal red-team pass; submit to arXiv cs.LG. | 0 | Preprint submitted; repo tagged |

**Budget (the gate-3 test the user decided on 2026-11-18).** Gate 3 runs two tests:

- **(i) Training matrix ≤ 180 h.** The planned matrix is ≈ 177 GPU-h (experiment-design
  §6 rows 1–14), so it passes.
- **(ii) All-in ≤ 240 h**, the working cap that keeps the ≥ 20% margin on the 300 h hard
  budget. All-in adds the reserve-funded LR sweeps (15–20 h) and fixed-horizon
  continuations (5–8 h) to the matrix: ≈ 197–205 h, so it passes.

What is left of the 240 h after the all-in plan, ≈ 35–43 h, is the reserve for failures
and the optional pre-registered held-out confirmation (`experiment-design.md` §9). The
longest single run is ≈ 5 h, against the 96 h cap.

**Budget risk.** At T-JEPA's Table 11 tabular rates the matrix rises to ≈ 224–236 h and
the all-in figure to ≈ 244–264 h, so both tests fail as planned. The degradation rule then
applies. In the planning arithmetic it drops Jannis and halves SpeechCommands (SC-B),
which gives a matrix of 161.3–167.7 h and an all-in figure of 181.3–195.7 h. The full
table is in `docs/architecture/05-experiments.md` G3.

## 5. Repository map

Every file, and what it is for. **Binding** means: later documents must not contradict it;
if you believe it contains an error, flag it, don't silently diverge.

### Root

| File | Role |
|---|---|
| `README.md` | Public-facing one-screen description of the project |
| `CLAUDE.md` | Session conventions: read order, citation rule, compute-claim rule, docs style, env, git identity. Binding on every session |
| `.gitignore` | Keeps `runs/`, data, venv out of git |

### `research/` — the research record (complete; read-only from now on)

| File | Role |
|---|---|
| `research/constraints.md` | **Binding** hardware + budget + rigor rubric. Source of truth for every hardware number (measured 2026-11-08: 1,390 img/s ViT-Tiny-class supervised; 1.12 GiB @ b256; 3.3 GiB usable VRAM; plan at 8–9 TFLOPS bf16 sustained) |
| `research/literature/00-landscape.md` | Synthesis map of the field: taxonomy, compute tiers, timeline, 10 active tensions, 10 thin-frontier areas. Start here for any literature question |
| `research/literature/01-core-jepa-lineage.md` | I-JEPA → V-JEPA 2.1 lineage (slice 01) |
| `research/literature/02-jepa-modality-variants.md` | Transplants: audio, tabular, TS, text, biosignals (slice 02) |
| `research/literature/03-jepa-world-models-control.md` | World models + planning line (slice 03) |
| `research/literature/04-theory-training-dynamics.md` | Theory incl. Drive-vs-Decay 2610.02344 — the paper under test (slice 04) |
| `research/literature/05-small-compute-methodology.md` | How to make a 300 GPU-h paper credible (slice 05) |
| `research/literature/06-post-cutoff-2026-sweep.md` | Scoop radar: what 2026 already took (slice 06) |
| `research/literature/07-evaluation-protocols.md` | Probes, kNN, rank metrics and their failure modes (slice 07) |
| `research/literature/08-critiques-competitors.md` | Negative results + critique arsenal (slice 08) |
| `research/gaps/gap-analysis.md` | Synthesized gap board; gap 4 is the one this project attacks |
| `research/gaps/hunter-A.md`, `hunter-B.md` | Raw gap-hunting notes feeding the synthesis |
| `research/question/candidates.md` | The 4-candidate shortlist with initial scoping |
| `research/question/reviews/review-1…4-*.md` | Adversarial reviews, one per candidate. Review 1 (μ gauge) contains the scoop-sweep queries q1–q8 that gate 4 re-runs |
| `research/question/decision-memo.md` | **Binding** selection decision: winner, eight folded-in changes, gates, fallback + switch triggers, scooping provenance |
| `research/question/research-question.md` | **Binding** question + H1–H5 with frozen thresholds and falsification criteria + scope limits |
| `research/question/experiment-design.md` | **Binding source of truth** for datasets, arms, budgets, endpoints, the run matrix, statistical plan, decision tree |

### `docs/` — implementable specs (the documentation pass; kept in step with the code)

| File | Role |
|---|---|
| `docs/00-PROJECT.md` | This file — entry point, roadmap, repo map, resume instructions |
| `docs/architecture/` | Implementable component specs (all written, red-team-passed 2026-11-09): `01-model.md` (tokenizers, masks, backbones, JEPA wrapper, μ pipeline, VRAM), `02-training.md` (arms P/S/R, matching, stopping, checkpoint/resume), `03-data.md` (datasets, the §1b candidate pool, splits, caching, integrity), `04-evaluation.md` (endpoints, benefit metric, mediators, statistical plan), `05-experiments.md` (run matrix operationalized, freeze mechanics), `06-engineering.md` (env, src layout, monitoring, laptop playbook), `07-mu-estimator.md` (the μ estimator: paper, upstream code and our pins reconciled; decisions D1–D15, oracle tests; §8 is the record of the user's gate-1 checkpoint rulings, 2026-11-09), `99-redteam-report.md` (cross-doc audit: issues, fixes, flag adjudications; §6 holds the Phase-1 findings, §7 the Phase-2 findings) |
| `docs/paper/outline.md` | Paper skeleton: titles, hedged abstract, section plan mapped to H1–H5, outcome-branch claims, figure plan, venue notes, threats to validity |

### `tools/` and future directories

| Path | Role |
|---|---|
| `tools/bench_gpu.py` | The GPU micro-benchmark behind every number in `constraints.md`. The pilot's 1 h thermal re-bench is `tools/thermal_rebench.py` (Phase 2), which loops a copy of this benchmark's ViT-Tiny step for an hour (a test checks the copy's parameter count against this file) |
| `src/` | Library code: μ pipeline, data, models, training, eval. Layout per `docs/architecture/` engineering spec |
| `configs/` | One config file per run in the matrix; configs are the pre-registration's executable form |
| `results/gate-ledger.md` | Append-only ledger of gate decisions: one entry per gate event (G1–G4, the two pre-freeze checkpoints, the two 2026-11-18 corrections and the user's G1-checklist confirmations, entries 1–5), each with date, who decided, the evidence and pointers. Committed |
| `runs/` *(future, M3+)* | Local experiment tracking only (CSV/JSON logs, read with `tools/status.py`; TensorBoard was dropped in Phase 2, 06 §4); never committed |
| `data/` | Downloaded datasets, pinned versions + hashes in manifests; never committed except `data/manifests/`. Raw trees for all 20 slugs on disk (≈ 5.6 GB raw + ≈ 2.6 GB downloads cache); final processed builds in the Task 14 pass (layout: `docs/architecture/03-data.md` §7) |

## 6. Binding hierarchy — where decisions live

When documents disagree, this is the precedence order (it exists because six different
pipeline stages wrote these files, and drift is inevitable):

1. `research/constraints.md` — hardware numbers, budget caps, rigor MUSTs.
2. `research/question/decision-memo.md` §4 — the question's final wording, the eight
   folded-in changes, gates, fallback and switch triggers.
3. `research/question/research-question.md` — hypotheses, thresholds, falsification
   criteria, scope limits.
4. `research/question/experiment-design.md` — datasets, arms, budgets, endpoints, run
   matrix, statistical plan. **Source of truth for all experiment facts.**
5. `docs/` — derived specs. They explain and operationalize; they never override 1–4.

If you believe a higher-ranked document contains an error: do **not** silently diverge.
Note it in a `## Flags for red-team` section of whatever you are writing, follow the
binding document, and let the red-team pass adjudicate.

## 7. How to resume work

**Read order (every new session):**

1. This file (§3 for current state, §4 for which milestone is next).
2. `research/constraints.md` — refresh the hard limits; they bound every proposal.
3. `research/question/experiment-design.md` — the executable plan.
4. `research/question/research-question.md` §4 + §6 — hypotheses and scope limits.
5. The `docs/architecture/` spec for whatever component you are about to touch.
6. Only as needed: `decision-memo.md` (why decisions were made), literature slices
   (via `00-landscape.md`'s reading guide), reviews (attack surface).

**Rules that bind every session** (full statements in `CLAUDE.md` and `constraints.md`):

- **Citations:** never from memory. Every arXiv ID must already be verified in a
  `research/` file, or be freshly verified via the arXiv Atom API before use.
- **Compute claims:** any proposed run states VRAM, wall-clock, and running total against
  the budget. Nothing reported below 3 seeds.
- **No paid APIs, no new credentials, no cloud.** Local tracking only.
- **After gate 1, the pre-registration is frozen.** Thresholds, the μ pipeline, the
  aggregation statistic, and the probe protocol cannot be changed — only the pre-listed
  slot alternates may be swapped at gate 3, with the swap logged.
- **Checkpoint/resume everything:** the laptop sleeps and crashes; training must survive it.
- **Git identity:** the user's only; no Claude attribution anywhere.

**Where to find a decision when you wonder "why is X like this?":**

| Question | Look in |
|---|---|
| Why this research question at all? | `decision-memo.md` §2 (ranking rationale) |
| Why these thresholds / these falsifiers? | `research-question.md` §4; provenance in review 1 |
| Why these datasets / these backbones / this matrix? | `experiment-design.md` §1, §3, §6 ("Why" prose before each table) |
| Why this stopping rule / probe protocol? | `experiment-design.md` §4, §7 (each pin cites the failure mode it prevents) |
| What happens if result Y comes out? | `experiment-design.md` §9 decision tree; `research-question.md` §5 null-story table |
| When do we abandon this question? | `decision-memo.md` §5 (three switch triggers + fallback) |
| What may the paper claim? | `docs/paper/outline.md` §5 (per-branch target claims); `research-question.md` §6 (what we will NOT claim) |

**The one thing to never forget:** the project's value rests on the pre-registration being
real. If a session finds itself wanting to adjust a threshold, swap an aggregation
statistic, or re-pick a probe layer *after seeing results*, that is the exact failure mode
this design spent its entire review cycle armoring against. The answer is no — report the
pre-registered reading, and put the tempting alternative in an explicitly-labeled
exploratory section.

---

## Flags for red-team

1. **"72-cell" vs 24 cells.** `research/question/decision-memo.md` §2 ("Why #1",
   null-robustness bullet) describes "the 72-cell matched pretrain-vs-scratch benefit
   grid"; the binding definition everywhere else (`research-question.md` §5,
   `experiment-design.md` §6) is **24 cells** (3 backbones × 8 datasets), 72 being the
   number of *pretraining runs* (24 × 3 seeds). This file follows the 24-cell definition
   per the consistency rule (experiment-design.md is source of truth).
2. **Roadmap ordering vs the task framing.** The workflow task text summarized the roadmap
   as "implementation → pilot → pre-registration freeze → grid". The binding gate order
   (`decision-memo.md` §4.3) puts the μ-pipeline freeze (gate 1, the predictions) *before*
   the pilot and only the grid-composition freeze (gate 3) after it. This document follows
   the binding gate order and explains the split in §4.1.
3. **`docs/architecture/` filenames are inferred.** `CLAUDE.md` names the component set
   (model, training, data, eval, experiments, engineering) and explicitly only
   `06-engineering.md`; the directory was empty when this file was written (parallel
   documentation pass). The repo map table says to trust the directory listing over the
   inferred names.

**Red-team resolutions (2026-11-09):** Flag 1 — confirmed; the memo wording is now glossed
in place (`decision-memo.md` §2 reads "24-cell (× 3 pretrain seeds = 72-run)"), and the
paper must say 24 cells throughout. Flag 2 — confirmed: the binding gate order (gate 1
μ-freeze **before** the pilot, gate 3 grid-composition freeze after it) is correct; the
workflow task text's summary was wrong and this file's §4.1 reading stands. Flag 3 —
verified against the directory: exactly `01-model.md` … `06-engineering.md` exist (plus
`99-redteam-report.md`); the repo map table above now lists them explicitly. Full audit:
`docs/architecture/99-redteam-report.md`.
