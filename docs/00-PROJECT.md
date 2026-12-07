# 00-PROJECT — The μ Pre-Flight Gauge

**Single entry point for every future session.** If you are a Claude session (or a human)
resuming this project, read this file first, then follow §7 ("How to resume work").
**Status (2026-11-20):** research phase complete · documentation pass complete · gate 1 frozen (`prereg-v1`) · Phase 2 merged into `main` · **P1 done on the GPU, 7.968 GPU-h; G2 passed** · Phase 3 built and verified on CPU · **G3 picks L0-A, the full grid, with 48.6 h of headroom; G4 is clean (the user's ruling); amendment 1 is approved and filed as `prereg-v1.1`**, all on `phase3-grid` and not yet on `main` or pushed · next: the pre-P2 checks, then the merge and push the user approved, the environment baseline, the P2 smoke, and P2 itself.

---

## 1. What this project is

This is an original machine-learning research project, run end-to-end on a single consumer
laptop (RTX 3050, 4 GB VRAM), targeting an arXiv (cs.LG) paper. The scientific object is a
bridge between two JEPA literatures. On one side,
Drive-vs-Decay (arXiv:2610.02344) is a quantitative theory of early JEPA training
dynamics: it derives a per-mode **stability ratio μ = γ/σ** — a drive force from
predictable structure versus a decay force toward representational collapse — that is
computable **on CPU, before any training**, from the dataset's token statistics and the
model recipe. On the other side, a 2026 wave of careful negative results (time series
arXiv:2609.31680, tabular arXiv:2609.25541, EHR arXiv:2610.29528, medical OOD
arXiv:2609.16551) asks "when does JEPA pretraining help at all?" and answers with a shrug:
benefit is backbone-dependent, mechanism unknown, no settled predictive account of domain
fit. We test — under pre-registration, with every threshold frozen before the first GPU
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

**Headline framing (binding, decision-memo change 8):** the paper leads as (a) an
external-validity test of a quantitative JEPA dynamics theory (Drive-vs-Decay) outside its
home regime, and (b) a candidate mechanism for the backbone-dependence puzzle of
2609.31680. (Wording corrected 2026-11-30: "only" and "first" were unsupported; see
`docs/paper/outline.md` Flags 4. The framing's substance is unchanged.) The zero-GPU go/no-go gauge is the corollary, scoped to small-scale transplants.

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

**Final state (2026-12-07): the study is complete and will not be submitted.**

- **Grid.** Every phase, P1–P7, ran, using 77.366 of 300 GPU-h.
- **Verdicts.** The final scorecard: H1, H3 and H5 falsified; H2 underpowered; H4 a scoping null; the CIFAR-100 anchor check did not pass (`results/scorecard.md`; gate ledger Entry 22).
- **Paper.** The paper pass (M7) is merged (Entry 24). On 2026-12-07 the investigator decided not to submit it to arXiv (Entry 25). The drafts and the LaTeX source stay in `docs/paper/` as the record, so the release placeholders in them stay unfilled.
- **This section.** The table and the lists below are the state as of 2026-11-30, kept as history. The gate ledger (`results/gate-ledger.md`) is the authoritative record of everything after that.

| Pipeline stage | Status | Artifact |
|---|---|---|
| Literature survey (9 slices, ~180 verified papers) | ✅ done | `research/literature/00…08` |
| Gap analysis (2 hunters + synthesis) | ✅ done | `research/gaps/` |
| Candidate questions (4) + adversarial reviews (4) | ✅ done | `research/question/candidates.md`, `reviews/` |
| Question selection (binding decision) | ✅ done | `research/question/decision-memo.md` |
| Hypotheses + experiment design (~208 runs, ≈177 GPU-h) | ✅ done | `research/question/research-question.md`, `experiment-design.md` |
| Documentation pass (this file, architecture specs, paper outline, red-team audit) | ✅ done | `docs/` (audit log: `docs/architecture/99-redteam-report.md`) |
| Implementation (code) | Phase 1 CPU slice ✅ done (branch `phase1-p0`: data, tokenizers, masks, μ pipeline, H5 controls, recipes; 744 tests). Phase 2 (training and evaluation stack) 🔄 built and **CPU-verified only** (branch `phase2-train`, merged into `main` at `79adaa8`; plan `docs/superpowers/plans/2026-11-19-phase2-train-stack.md`): optimizer and schedules, data path, stopping rules, atomic checkpoints, the epoch loop, Arm P (`JepaArm`) and Arm S (`SupArm`), frozen evaluation protocol, run identity and preflight, environment fingerprint, budget ledger, GPU sidecar, disk watchdog, the run entry point (`runner.run`) and queue supervision (`tools/runqueue.py`), thermal re-bench, the R16 eval-timing pass, the phase smoke (`tools/smoke.py`), P1 analysis and G2 verdict. The test suite hides the GPU, so no test touched it; `make check` on the final head (`79adaa8`, which includes the final whole-branch review's fixes) was 1450 passed, 2 deselected (a network test and the `[cuda]` resume case; the controller's run, ledger `docs/superpowers/ledgers/2026-11-19-phase2-train-stack.md`). A CPU rehearsal drove 4 real P1 rows through the real queue (review page). The 51 `p1a` configs and the 53-row `p1a.csv` queue are generated, the configs pinned by `configs/runs/MANIFEST-p1.sha256`. 0 GPU-h. **One open risk:** a single unreproduced bitwise divergence of two CPU training processes under load (06 §7.1; review page item 9). What it decided: `docs/architecture/99-redteam-report.md` §7. Phase 3 (the grid stack) 🔄 built and **CPU-verified only** (branch `phase3-grid`, **not yet merged into `main`**; plan `docs/superpowers/plans/2026-11-19-phase3-grid-stack.md`): the GPU and CPU evaluation stages, the feature cache, kNN, the retrieval audit and the attentive probe, Arm R, `results.csv` (33 columns, staged rows), sweep mode and the seed-0 continuation, LR selection and cap_S through a derived config layer, the G3 cost model, walk and tool, the grid generator and `cells.csv`, the queue's evaluation actions and uncharged CPU rows, the throughput halt, budget categories, the phase-gate ladder and its executors, benefit, H1–H5 and the scorecard, the gate-block renderers, the weekly report and the scoop sweep. 0 GPU-h. Every ambiguity in the frozen text is implemented as one reading, filed in `analysis.frozen.READINGS` (30 at this writing, a count the code owns) and put to the user on `docs/superpowers/phase3-user-review.md`. **The bad news there (a pre-P1 projection, superseded on 2026-11-20 by G3's measured L0-A, two rows down):** re-pinned with the merged cost model, G3's central estimate still picks L0-B, but with **1.393 h** of headroom on test (i), not ≈ 4.9 h, so about 1.4 h of G2 debugging or a launch overhead above ≈ 56 s per child moves it to L0-C, which subsamples SC to 25% instead of 50% (05 Flag 23). Cross-task X12 (the executors of ladder items 1 and 2, with reading RD-C6) and Task 26 (the CPU rehearsal: forda b1, 18 of 18 rows) are done. The final whole-branch review (verdict: with fixes, no Critical) and its one fix round have landed: the measured P ratios are bucketed by continuation (R-X12g), and every phase gate projects the grid's disk use. **Second piece of bad news:** on T26's measured checkpoint sizes the grid reaches ≈ 62 GB against the 58 GB halt, so the review page §9.6 asked the user to approve (approved 2026-11-20) deleting `ckpt/last.pt` and `ckpt/best.pt` once a run is garbage-collected (≈ 30 GB freed; it replaces 06 §8.3's keep rule). A second one-off CPU last-bit divergence (one float32 ulp, in a resume test run during P1) is on the page and in 99 §10.3. The re-review approved; the cheap final checks passed on the final head (frozen set unchanged since `prereg-v1`, `verify --hash-only` rc 0, `MANIFEST-p1` 51 OK). `make check` on the final head (`162ffa4`, run once P1a's timing rows had ended): ruff clean, 2424 passed, 3 deselected. What it decided: `docs/architecture/99-redteam-report.md` §10 | `src/`, `configs/`, `tests/`, `tools/` |
| μ-pipeline freeze (gate 1) | ✅ done 2026-11-18. P0 ran μ on all 37 pool rows (77 cells) on CPU, 0 GPU-h; not degenerate (10/24 grid cells saturated, 0 zero). Frozen as commit `8051120`, tag `prereg-v1`, pushed to the private remote `ObvMamut/jepa-mu-prereg` (GitHub receipt in ledger entry 6). **Pending:** the user reviews prereg §16.4's G1 confirmations before any GPU run; a rejection is an amendment-0 entry | `prereg/preregistration.md`, `prereg/MANIFEST-v1.sha256`, `prereg/predictions-v1.csv`; `results/gate-ledger.md` entries 1–6; `docs/audits/p0/`, `docs/audits/g1/` |
| Pilot (gate 2) + grid freeze (gates 3–4) | ✅ done 2026-11-20, on `phase3-grid`. **P1:** 53 + 8 runs, 7.968 GPU-h of 300; D = 0.906; tabular caps adult 399, helena 206 and jannis 91 epochs. **G2 passed** (gate ledger Entry 8). **G3:** L0-A, a 2-point sweep, no drop, no swap; (i) 131.441 ≤ 180 h, (ii) 153.911 ≤ 240 h (Entry 10). **G4 clean** on 109 hits, the user's ruling (Entry 11; triage `docs/audits/g4/2026-11-20-triage.md`). **Amendment 1 is approved by the user and filed**, tag `prereg-v1.1` (Entry 12; local until the push). The Phase-3 readings were delegated by the user (Entry 9); the paper discloses this | `results/p1/`, `results/g3/`, `results/cells.csv`, `results/scoop/2026-11-20/`, `prereg/amendment-1-g3-grid-freeze.md`, `prereg/MANIFEST-v1.1.sha256`; `results/gate-ledger.md` Entries 7–12 |
| Grid phases P2–P7 | 🔄 running. **P2** ✅ 162/162, done 2026-11-21 (gate Entry 15: pass). **P3** ✅ 54/54, done 2026-11-21 (gate Entry 16: pass). **P4** 🔄 54 rows (SpeechCommands). Its smoke passed (5b64eab). It launched 2026-11-21 and **stopped 2026-11-22 00:35:46Z**: AC power was lost, then an orderly shutdown followed 7 s later. The queue stayed dead for 200 h, across 7 boots, and was relaunched 2026-11-30 08:39:46Z. The interrupted row resumed from `ckpt/last.pt` (incident draft for Entry 17 in the SDD workspace). P5 162, P6 6 and P7 1 are queued. **Before the P5 smoke:** merge `fix/det-capture` (the determinism-capture evidence fix; user ruling at Entry 16: no amendment). **Disk:** `runs/` 17 GB; the Entry 16 projection was 42.5 GB, under the 50 GB warn line | `configs/queues/p{2..7}a.csv`, `configs/runs/`; `runs/`; `results/interim/` (read-only P2/P3 interims) |
| Analysis, paper, arXiv submission | 🔄 drafting in parallel with the grid, on branch `paper/drafts-r2`: methods, related work (r1 reviewed), introduction, threats to validity, reproducibility appendix. The figure pipeline is on branch `paper/figures` (CSV + pgfplots, no new dependency). No interim number enters any draft | `docs/paper/` |

**GPU-hours spent so far: 19.997 of 300** (`runner.budget.spent_h` on `results/budget.csv`, 2026-11-30). Entry 16 projected 67.140 h for the whole grid, against the 240 h working cap.

**Next, in order (2026-11-30):**

1. **P4 runs to completion.** Watch it with `tools/status.py --queue configs/queues/p4a.csv`. Its console is `runs/p4a-console.log` and its exit marker is `runs/p4a.exit`. While a queue runs, never commit in the main checkout and never move its HEAD (PF02).
2. **Entry 17** (the P4 gate, `tools/gate_block.py phase p4`) and the P4 records commit. Entry 17 also carries:
   - the incident above;
   - the 2026-11-30 weekly scoop sweep (35 new hits; the relevance ruling is the user's).
3. **Merge `fix/det-capture`** after its review, then run **the P5 smoke**. That smoke is the first CUDA run of the new SDPA bitwise check (06 §7.2). Prune the smoke's `.pt` files after it passes; that is a standing user rule.
4. **P5 → P6 → P7**, each behind its smoke and phase gate.
5. **Analysis and paper:** the scorecard on the full grid, the figures, then the H1–H5 verdicts under the frozen thresholds.

*Why the order:* the fix touches `train/` and `runner/`. 06 §7.2 requires a smoke after any such change, so the fix must land between two phases and never mid-queue.

Still open for the user, because each needs root: the package hold, chrony and the kernel-log read (gate-ledger Entries 7 and 8).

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
- **Check the queue first.** A shutdown kills the detached queue and nothing relaunches it. P4 sat dead for 200 h this way.
  - At the start of a session, check four things: the `runqueue.py` process, `runs/<queue>.exit`, the console tail, and `last -x` for reboots since the console's last line.
  - If the queue died, relaunch it with the same command and append to the console. The queue reconciles the interrupted row and resumes it from `ckpt/last.pt`.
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
