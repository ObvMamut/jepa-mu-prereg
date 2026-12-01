# Fleet agent D — report

**Status: DONE_WITH_CONCERNS.** Both drafts are written, and nothing was committed. The concerns
are in §4: four spec/outline wordings that the drafts had to correct, and one inference that
goes beyond Entry 16.

## 1. What I produced

All under `/home/mamut/all/programming/JEPA-RESEARCH/.claude/worktrees/paper-drafts/docs/paper/drafts/`.
Both files are new and untracked.

- `appendix-reproducibility.md` (786 lines). Sections D.0–D.7, plus the closing "Why it's
  written this way" note. It has two mermaid diagrams: the gate sequence, and the queue-row
  lifecycle annotated with the three real interruptions.
- `threats-to-validity.md` (701 lines). It covers 21 threats: I1–I6, C1–C5, E1–E4 and S1–S6.
  Each has a Threat, a Mitigation and a "Not covered" part, plus an overview table and a mapping
  from the outline's items 1–10. It has one mermaid flowchart, showing where a time-series run
  is read against its LR schedule, and the closing note.

Also in that worktree, `methods.md` shows as modified. **I did not touch it.** Another agent or
the controller did.

**Checks I ran.**

- A grep of both files for every interim value appearing in Entries 15 and 16: the Spearman
  0.4667, the Δ/d values, the kNN ρ, Δ_att, the pendigits accuracies, the RankMe values, the SDs
  6.86 and 2.91. There are zero hits.
- Markdown table column counts are consistent, indented tables included.
- The main checkout's HEAD is still `5b64eab`, and nothing there was written.

**Tools used.**

- Python, through the agent worktree's venv (`CUDA_VISIBLE_DEVICES=`, `nice -n 10`), on copies of
  `budget.csv` and the Atom XML in the scratchpad: `fleet/D/budget_summary.py` and
  `fleet/D/atom_titles.py`.
- The network: one arXiv Atom API request.

## 2. Sources per claim cluster

| Claim cluster | Sources |
|---|---|
| Hardware, VRAM envelope, budget rule | `research/constraints.md`; peak VRAM from Entries 8, 14, 15 and `results/smoke/p4.json` (588,861,952–1,765,609,984 B, i.e. 0.55–1.64 GiB) |
| Pinned stack, PF01–PF11, fingerprint fields | 06 §1.1–§1.3, §7.3; Entry 13 (versions, `uv.lock` 34a206935d75…, cohorts) |
| Clock offsets 320–329 s; GitHub receipts | Entries 6, 7, 8, 9, 14 |
| Budget categories and hours | `results/budget.csv` at `5b64eab` (committed). My sums: 19.220 h wall, 14.168 h CUDA-event, 550 rows; P1 7.968, P2 5.935, P3 5.237, P4 smoke 0.080; smoke by phase 0.848 / 0.196 / 0.062 / 0.080. They match Entry 8's 7.968 h, and Entry 16's 19.140 h plus the P4 smoke |
| Charged vs uncharged | 06 §8.1 (D22, uncharged CPU rows, the CPU-queue ledger refusal); 02 §2.2; Entry 16 (the 85 s); Entry 6 (P0 CPU times) |
| Projections | Entry 10 (G3: 131.441 / 153.911); Entries 15 and 16 (59.912 / 67.140; ratios 0.178–0.737) |
| Seeding, flags, bf16 | 02 §1.6 (validation masks), §7.1–§7.3; 06 §6.2; `src/jepa_mu/utils/seeding.py:157-178` (read-only) |
| Resume test and smoke results | 06 §7.1–§7.2; Entries 7, 14, 15, 16; `results/smoke/p4.json` (det test 53.96 s, pass) |
| SDPA finding | Entry 16; `results/determinism/2026-11-21-sdpa-cuda/{cuda_result.json,cuda_run.log,cpu_validation.json,control_negative.py,sdpa_bitwise.py}`: 366 configs read, 294 selected, 50 shapes, 34 run, 16 skipped, 1 distinct digest per shape over 10 repeats |
| CPU divergence | 06 §7.1 |
| Checkpoint and resume design | 02 §8.1–§8.6; 06 §6.3, §8.1–§8.2 |
| Incident 1 (P1 OOM) | Entry 8 |
| Incident 2 (P2 power-off) | Entries 14 and 15; `budget.csv` (692.4 s charged, category `row4/ts-p`) |
| Incident 3 (P4) | the controller's message and `.superpowers/sdd/2026-11-19-phase3-grid-stack/entry17-incident-draft.md`, verified against `runs/p4-sc35-b1-jepa-s0-lrB/events.jsonl` (`ac_lost` 00:35:46.030Z; checkpoint at epoch 7, step 2317, gpu_s 573.29, 00:26:42Z; `resume` with `loaded_from` last and dropped epochs 8–13), `runs/p4a-console.log`, and live `budget.csv` rows (attempt 1: 1160.94 s wall, 1055.44 CUDA-s, `reserve/tuning`). I also checked that `runs/p2-elecdev-b3-jepa-s0/events.jsonl` has 0 `ac_lost` events |
| Storage | 06 §8.3; Entries 9, 15, 16; `find runs/smoke -name '*.pt'` gives 0 files today |
| Thermal | 06 §5.2–§5.3; Entry 8 (D, 1821/2177, 82 °C); Entries 15 and 16 (derates; throughput 108 and 36 checks); `grep cooldown_requested runs/*/events.jsonl` gives 0 hits; `src/jepa_mu/runner/run.py:342` (the cooldown is built) |
| Re-run commands | `tools/` listing; `src/jepa_mu/data/registry.py` CLI (`fetch`/`verify`/`rebuild --check`, `--all`); 06 §7.2; Entry 12 (138-line manifest) |
| I2 selection mechanism | Entry 15 variance review (mechanism only, no numbers quoted); 02 §1.6 (A15), §2.3 (Arm S mirror rule on val top-1) |
| I3 cosine to the cap | 02 §1.2 (A23), §1.4, §2.1. My data-free arithmetic: a TS stop at epoch 45 gives lr/base = 0.01 + 0.99·½(1 + cos(π·30/285)) = 0.973; EMA m = 0.996 + 0.004·45/300 = 0.9966 |
| C1 scope | 07 D9; Entry 6 (10 of 24 saturated, trigger false, "freeze as filed + disclose") |
| S1, S5 power and multiplicity | `prereg/preregistration.md:1933-1945`; 04 §7.7 |
| S6 delegation | Entries 7, 9, 12 |

### Citations: each fetched this session in one arXiv Atom request, all 15 returned HTTP 200

| ID | Fetched title | Cited? |
|---|---|---|
| 2609.32481 | JEPA Learns What the Mask Leaves Unrecoverable | yes (D.3.1, E4) |
| 2608.10145 | The Evaluation Protocol Determines the Result: An Independent Reproduction of LeWorldModel on TwoRoom | yes (E4) |
| 2609.16551 | Which Pretext Task Transfers? Self-Supervised Pretraining Objectives for Lung Ultrasound | yes (C2) |
| 2506.10178 | Attention, Please! Revisiting Attentive Probing Through the Lens of Efficiency | yes (C2) |
| 2610.32562 | Shared Is Not Enough: Predictor Width and Factor Readability Under Masked Latent Prediction | yes (C4) |
| 2610.09647 | When Rank Rises as LLMs Degrade | yes (C5) |
| 2608.20516 | When Graph-JEPA Learns the Wrong Thing: Diagnosing and Repairing Category-Conditional Collapse | yes (C5) |
| 2301.08243 | Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture | yes (E2) |
| 2602.03604 | A Lightweight Library for Energy-Based Joint-Embedding Predictive Architectures | yes (E2) |
| 2511.08544 | LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics | yes (E2) |
| 2610.02344 | Drive vs. Decay: On the Training Dynamics of Joint-Embedding Predictive Architectures | yes (C1) |
| 2609.25541 | A JEPA Recipe for Tabular Foundation Models | yes (S3) |
| 2109.08203 | Torch.manual_seed(3407) is all you need: On the influence of random seeds in deep learning architectures for computer vision | yes (D.3.2) |
| 2609.31680 | Does Joint-Embedding Predictive Architecture Pretraining Help Time Series Forecasting? | fetched, not cited |
| 1909.03004 | Show Your Work: Improved Reporting of Experimental Results | fetched, not cited |

Every bib key in the drafts was checked against `research/literature/bibliography.bib`: each
key's `eprint` equals its ID.

## 3. Open questions, for the controller or the user

1. **How to name the AI operator in the paper.** The drafts say "the AI agent that operated the
   study (the 'controller')", and "the operator" for the P1 OOM test campaign. Entries 7, 9 and
   12 require disclosing the delegation. The exact wording is the user's call.
2. **The P4 shutdown's initiator** is unestablished. The drafts state only `ac_lost` followed 7 s
   later by an orderly shutdown, and attribute nothing.
3. **The P4 re-executed GPU time.** The run's own meters give 1055.44 − 573.29 = 482.15 CUDA-s
   (≈ 8.0 min), and ≈ 9 min of wall time from 00:26:42Z to the last heartbeat at about 00:35:43Z.
   The drafts carry `[[TBD: Entry 17's figure]]`.
   - The briefing said "the cost was idle wall time, not GPU-hours". That holds to first order,
     but a few GPU-minutes were re-executed and charged. They went to `reserve/tuning`, not
     `reserve/lost`, because attempt 1 had checkpointed.
4. **Why P2's throughput ratios run to 1.810, with a median of 1.231, above the pilot
   reference.** Neither the ledger nor the spec explains it. The drafts say only that a ratio
   above 1 means "faster than reference" and that the halt is one-sided. I1 avoids leaning on it.
5. **An exploratory endpoint-aligned or annealing-matched analysis (I2, I3)** is not
   pre-registered. The drafts say it would only ever be labelled exploratory. Whether to run one
   at all is the user's call.
6. **Free disk fell from 460.7 GB** (the Entry 16 weekly summary, 2026-11-21) **to 338 GB**
   (the controller's draft, 2026-11-30), while the project's own usage is capped near 42 GB. The
   60 GB project cap still governs, but something outside the project took about 120 GB.
7. **The `cudnn.deterministic` flag.** `cuda_result.json` records `cudnn_deterministic_flag:
   false`. The spec relies on `use_deterministic_algorithms(True)` rather than also setting
   `torch.backends.cudnn.deterministic = True`. The GPU resume test passes on the B2 (conv)
   FordA recipe, so this appears fine empirically. A reviewer might still ask why the flag is not
   set explicitly. Not raised in the drafts.

## 4. Discrepancies: ledger vs specs, and outline vs sources

1. **06 §6.2 promises something that does not exist for P1–P4.** It says each determinism warning
   "is captured once into `events.jsonl`, so we have a per-run record of exactly which ops were
   in the nondeterministic residue". Because of the capture defect (Entry 16), no such record
   exists for P1–P4. The residue survives only in `child.log`. The spec text should be corrected
   when the fix merges. The appendix says this plainly (D.3.5).
2. **Entry 16's scope may be too narrow (an inference, not a ledger fact).** Entry 16 names only
   the P2 and P3 smokes as blind. The P1 smoke (Entry 7 records "0 determinism warnings") and
   the P4 smoke (`p4.json`, 0) ran the same capture code (`train/loop.py:209`), so they were
   blind too. The drafts say this and label it as following from the shared code. An Entry 17
   note may want to state it.
3. **Outline §7 item 3 mis-characterises 2609.16551.** It reads "Fine-tuning endpoints can fully
   reorder methods (2609.16551)". The fetched abstract shows a ranking reversal between two
   evaluation datasets under a fixed frozen-probe protocol (linear, kNN, attentive), not
   fine-tuning. C2 uses the accurate reading. The outline, and any other draft that repeats
   "fine-tuning reorders methods" with this ID, needs fixing.
4. **"Up to 4 probe points across GPU types (2609.32481)"**, in outline §7 item 7, 02 §7.2 and
   06 §6, is not in the abstract. The abstract mentions only a "same kind of GPU" comparison. The
   figure comes from survey file 08, presumably the full text. Both drafts keep the claim with
   `[[TBD: confirm against the full text]]`.
5. **Outline §7 item 2's "mirroring 2609.31680's own single-instantiation limitation"** cannot be
   checked against the abstract, which tests multiple backbones. I dropped the clause from E2
   rather than repeat it.
6. **The controller's Entry 17 draft overclaims.** Its line "resumed bitwise-consistently from
   `last.pt`" goes too far: no resumed run was verified bitwise. Only the path is certified, by
   the GPU resume test on two FordA recipes, neither of which is the resumed run's recipe. The
   drafts use the careful wording (D.4.4, I4).
7. **The two thermal summaries are not independent.** Both weekly blocks are titled "week ending
   2026-11-21", and their windows overlap: 14:51Z vs 21:54Z end times. They are not two
   independent weeks, so 06 §5.3's "trend across weeks" does not exist yet. D.6 says so.
8. **D and the derate are different quantities with similar names.** D (0.906) is a throughput
   ratio. The weekly "derate" (0.957–0.970) is a clock ratio. The paper must not compare them as
   the same thing. D.6 distinguishes them.
9. **The weekly scoop cadence was missed** (05 §5.5 item 6; due by 2026-11-28; run 2026-11-30)
   because of the P4 outage. This is in the controller's draft but not in the ledger yet. Neither
   paper draft mentions it, since it bears on the "first" claims rather than on validity.
10. **Minor wording difference in the charging rule.** Entry 14 says the interrupted attempt is
    "charged up to its last heartbeat". The P4 budget row's note says "wall_s up to its last
    write". These are the same rule worded differently.
