# Digest D: gates and queues (G2 → G3, grid generation P2–P7, budget gate, weekly cadence, G4)

Written 2026-11-19 against `phase3-grid` (= `main` at `79adaa8`, plus the docs commit `0af66be`),
for `digest-brief.md`. Read-only: no other file was changed and nothing ran on the GPU. **P1 has
not run** (`results/p1/` does not exist, 0 GPU-h; 00-PROJECT:89), so every figure is either a
planning estimate from closure register §4's `budget.py` or a synthetic value computed on the CPU in
scratch.

Short forms:
- 05/06/02 = `docs/architecture/0x-*.md`; pr = `prereg/preregistration.md`; ED =
  `research/question/experiment-design.md`; DM = `research/question/decision-memo.md`.
- cr = `docs/superpowers/phase2-prep/closure-register.md`; ldg = `results/gate-ledger.md`;
  p2l = `docs/superpowers/ledgers/2026-11-19-phase2-train-stack.md`; p2d05/p2d06 = the Phase-2
  digests.
- (i) = matrix ≤ 180 h; (ii) = all-in ≤ 240 h.

## 0. Headline findings (bad news first)

1. **G3 cannot yet be computed mechanically from P1 outputs; four missing pieces are readings of
   frozen text, not code.** Built: `p1_rates`, `tabular_caps`, `choose_micro_batch`,
   `thermal_discount`, `tabular_time_cap`. Missing: the S-pilot reader (left "to gate 3's own
   reader", analysis/p1.py:73–76), A14's late window (p1.py:87–89), the Arm S/cap_S projection,
   SC-B/C scaling, rows 13–14, the slot cost, the sweep estimate, the TAB ID test and the walk (a
   scratch script only). G-1, G-2, G-4 and G-6 need rulings first.
2. **≤ 180 h still closes at the central estimate, by less than the model's own mis-counts.**
   Scenario H reproduces exactly: L0-B 175.1 / 201.8 (4.9 h headroom on (i)). SC-B keeps the full
   9,981-clip val split (`data/manifests/sc35b.json`), so scaling the whole SC-A epoch by 0.5
   (pr:2131–2132) under-projects by 3.5 h → 178.6 / 205.3 (1.4 h headroom). Counting row 14 inside
   the measured epochs saves 3.0 h → 175.6 / 202.3 with both. SC fix + high validation (26%/46%)
   → L0-C (171.8 / 195.7).
3. **G2 debugging is paid out of test (i)** (R-f, pr:2306–2309; `row2/g2-debug`). The escalation
   point, 10 GPU-h (05:589–592), is twice (i)'s headroom: beyond ≈ 4.9 h of debugging L0-B fails
   and the walk picks L0-C, SpeechCommands at 25% (5 h → 180.1 ✗ / 167.1 ✓). Tell the user before G2.
4. **Arm S decides G3.** R-c projects a censored S pilot at 100% of cap_S (pr:2268–2271); with every
   pilot censored nothing passes (cr scenario G: L2-C 223.3 / 242.4) and the pilot-budget trigger
   fires. The projection of an *uncensored* pilot is unwritten (G-1).
5. **A code blocker sits on the central path.** `plan.seed_cell_int` raises for every cell outside
   `GRID_CELLS_PRE_G3` (plan.py:174–176): every `sc35b`/`sc35c` run (L0-B is the central choice)
   and every alternate. For SC swaps, helena/jannis → higgs and adult → aloi, slot inheritance and a
   re-sort agree; for adult → higgs, helena → aloi, jannis → aloi they differ in 14–17 cells (G-5).
6. **The two-layer config freeze does not exist in code.** `RunConfig.lr` is a required float
   (resolve.py:182–203); `p1._write_set` types every config through `from_dict` (p1.py:378); nothing
   writes or reads `configs/derived/`, there is no record and no preflight check (preflight.py:18).
   `read_queue` refuses every grid row today: no grid categories (budget.py:47–61), `:` tokens
   refused (queue.py:287–288).
7. **Not toolable, by design.** The user's: the G2 reading and escalation (05:589–600); amendment 1
   and every ladder activation (05:384–389); every fallback switch (05:1214–1217); every scoop ruling
   (05:871–875; cr:564); the late trigger above 300 h (05:1026–1028); the M4 micro-batch fallback
   (p2l:217); D19, who runs the weekly cadence (the user's CLAUDE.md forbids unrequested scheduled
   work); the pending §16.4 review (items 4, 10, 12, 16, 17 bind G3). The executor's: one relevance
   paragraph per scoop hit. Tools compute and render; they never append to the ledger, tag or switch.
8. **L2 is unreachable under Q7.** With continuations at 0 h it can change the choice only if the
   pre-G3 reserve counted in (ii) exceeds 35 h (240 − 180 − 25; cf. pr:2326–2328). Implement it
   literally; test with a synthetic 40 h reserve (T-9).
9. **q1–q8 are prose, not query strings**: review 1's table
   (`research/question/reviews/review-1-mu-preflight-gauge.md`:24–36) with relative windows
   ("2026-only", "20 newest", a dated freshness window); the raw XML lived in a lost scratchpad.
   G4 needs a transcription recorded verbatim in the ledger (G-17).
10. **Stale:** ldg:630 "05 §5.1–§5.2" and ldg:27, :46 "05 §5.1" (05 has no §5.1 or §5.2; G2 is
    05:567–608, the phase gate 05 §5.5); 06:515 `results/thermal_baseline.json` vs the code's
    `results/p1/` (tools/thermal_rebench.py:31); "drop jannis" (pr:2365, 05:865) is Table-11 logic,
    not the time-cap slot cost (C-7); p2d05's `results/budget_ledger.csv`, cell base 100 and
    `lr:`/`cap:` tokens.

## 1. Requirements (verbatim where binding)

**G2 → G3**

1. **Pass rule:** "G2 passes iff both smoke runs finish 75 epochs with finite losses, **and**
   `-muhi`'s early-rank slope (epochs 0–5) is greater than `-mulo`'s, **and** `-muhi`'s realized
   unstable count at epoch 5 is greater than `-mulo`'s" (05:575–578). As built, `g2_verdict` has
   three gating conditions, strict comparisons and non-gating notes (05:579–588).
2. **Escalation:** "After 10 GPU-h of reserve spent on the smoke test, the user chooses between
   {fallback, as the pipeline trigger; proceed, with G2 recorded as failed…}" (05:589–592).
   `budget.g2_escalation_due` tests `spent_h("row2/g2-debug") >= 10`.
3. **Record:** "The ledger record must say which reading the debugging supports" (05:598–600).
   `class_agrees` is recorded, never gates, and is never a reason to re-seed (05:604–608).
4. **Slot failures:** "any slot that fails to download/parse → pre-listed alternate" (05:568–569).
   For audio this means the trigger (pr:2222–2226). Every slot was already downloaded and parsed
   at P0 (`data/manifests/*.json`), so this case is moot.

**G3: test, projection, walk**

5. **The two tests:** "G3 passes iff (i) the projected training matrix (ED §6 rows 1–14) ≤ 180 h
   **and** (ii) the all-in projection (the matrix plus the LR sweeps and the fixed-horizon
   continuations) ≤ 240 h. Test (ii) counts **every GPU-h spent**, the reserve spent before G3
   included … P1 spend … is **counted once, inside test (i)** … none spent before G3 escapes test
   (ii)" (pr:2303–2310).
6. **Projection basis:** "Arm P is projected at its epoch cap … Arm S, B2 and B3 are projected from
   P1's full-protocol pass, and Arm S from its measured plateau epoch" (pr:2265–2267). A censored
   pilot is projected "at **100% of cap_S** for that slot" (pr:2268–2271).
7. **Thermal discount:** D = median over minutes 40–60 of the re-bench ÷ median over minutes 0–5,
   capped at 1; projected time = measured ÷ D. "A family whose full-protocol timing pass runs ≥ 40
   min uses its own late-window throughput instead" (pr:2272–2275).
8. **Tabular time-cap:** "floor(1.6 GPU-h ÷ the mean, over the three families, of the dataset's
   projected full-protocol epoch time, validation included) … infeasible below 50 epochs"
   (pr:1970, :2276–2278). Validation runs every epoch on the full split (pr:2279–2280).
9. **Levels and order:** levels L0/L1/L2 (pr:2311–2313). L1 drops "the tabular slot with the
   **highest slot cost**: the sum of the projected GPU-h of every run it would add (its P5 pretrain
   and scratch runs, its sweep runs, its continuations). Ties go to the slug first in byte order"
   (pr:2313–2318). The order is L0-A … L2-C, and the first pass wins (pr:2319–2322).
10. **Sweep cut:** "if the measured 3-point sweep estimate **for L0-A … computed once at G3**,
    exceeds 25 h, the 2-point sweep applies at every level" (pr:2323–2328).
11. **No pass:** the trigger fires, and the switch is "the user's ruling" (pr:2332–2333). A refused
    amendment 1 moves to "the next combination" (R-e, pr:2335–2337).
12. **G3 record:** "(i) and (ii) for every combination tried, the slot costs, any TAB swap, the
    chosen combination, the dropped slug if any, the sweep grid, and every domain whose filed
    predictions over its post-G3 grid cells are all one class" (pr:2338–2342), plus "at most" how
    many domains H2 scores (05:771–775).
13. **TAB ID** (05:637–679; pr:2227–2249).
    - *Infeasible* iff (i)/(ii) fails "even in the cheapest grid that can contain it (L2-C, with
      that slot and the cheapest other tabular primary)"; or time-cap < 50; or peak > 3.3 GiB "at
      the micro-batch fixed at G3"; or "OOM even at micro-batch 64, or a crash that recurs on one
      re-run".
    - *Replacements:* `higgs`, then `aloi`, each with "its own P1-style timing run … charged to
      the reserve" plus R-g's 3-family pass. If none is feasible, the primary is dropped as L1's
      drop; with fewer than 2 rows the trigger fires. "Checked in §1b order" (05:665–666).
14. **SpeechCommands:** "choose the first candidate in the order A → B → C whose projected P4 block
    (9 pretrain runs + 15 scratch runs) keeps the **re-budgeted whole-grid total ≤ 180 GPU-h**"
    (pr:2136–2141), now nested in the walk (pr:2157–2165). "Subsample candidates scale by their
    sample fraction" (pr:2131–2132). Record "the chosen candidate, the measured s/epoch, the
    projected block cost, the re-budgeted grid total, and the already-filed μ values … marked as
    *the* audio predictions" (pr:2175–2178).
15. **AudioMNIST:** MIT, "the swap rule does not trigger", user-confirmed (pr:2192–2195).
16. **A21:** "The micro-batch is a per-(cell, arm) value fixed at G3 from P1's timing pass, used for
    the cell's sweep and all its seeds, logged, and never changed mid-run" (pr:1968).
17. **Go only if** "≥ 2 datasets per domain and all power requirements intact" (05:621–623;
    DM:369–371); "record the longest measured epoch" (05:618).

**Grid configs and queues**

18. **Stage B** freezes "final slot membership …, `configs/runs/*.yaml` for the whole grid,
    `results/cells.csv`, the queue order (`queue.csv`), the per-cell epoch caps, and the degradation
    ladder", and "never modifies a Stage-A file" (05:338–342). Amendments are "`prereg/amendment-{n}-
    {reason}.md` + … `MANIFEST-v1.{n}.sha256` + tag `prereg-v1.{n}`" (05:375–377), with the user's
    approval as "its own ledger line (date, approver, amendment number)" (05:384–389).
19. **Two layers:** "G3 freezes `configs/runs/*.yaml` with every field except `lr` and
    `compute_cap_gpu_s`. Those two are written by the runner to `configs/derived/{run_id}.json` …
    each derived file's sha256 is recorded in the ledger … The preflight checks … each derived file
    against its ledger record" (pr:2083–2089).
20. **Sweep** (pr:2036–2043; 02 §4.2).
    - The grid is {3e-4, 1e-3, 3e-3}; the 2-point grid applies "only if G3 selects it".
    - Seed 0 only.
    - "Arm P truncated at ceil(cap/4) epochs of the full-cap schedule, Arm S at the first epoch
      boundary ≥ 25% of cap_S GPU-s".
    - No plateau stop; validation or extraction happens at truncation only.
    - Order: "Arm P sweep → Arm P finals (3 seeds) → cap_S → Arm S sweep → Arm S finals (5 seeds)".
21. **cap_S** = "the mean over Arm P's 3 seeds of (pretrain GPU-seconds at the plateau stop + … 0
    when [probes] run on the CPU)". S stops "at min(plateau stop, cap, 3 × the Arm-P epoch cap)"
    (pr:2024–2032). Caps are recorded in `results/cell_budgets.csv` (05:990). The grid S generator
    "must write max_epochs = 3 × schedule_epochs whenever compute_cap_gpu_s is set" (p2l:160).
22. **hfix:** only seed 0 continues, to H_fix = the cap. cap_S uses the plateau GPU-s, and Arm S
    has no continuation (pr:2003–2008).
23. **Cell position** = "its 0-based row index in `results/cells.csv`, sorted by `cell_id` in byte
    order …, assigned over the full 26-row list before any gate-3 drop" (pr:2071–2075; 05:157–161).
    §16.4 item 16 is pending (pr:2880–2882).
24. **Phase order:** the 6 steps "in every grid phase" (05:879–890). P5 at L1 is "18 `jepa` + 30
    `sup` runs" (05:915–916). P6 is 6 `jepa` runs with no scratch arm and `in_grid = false`
    (05:918–923). P7 covers missing fits, the retrieval audit, the attentive deltas and missing
    floors (05:925–933).
25. **Queue semantics:** "The first row in frozen order that is runnable … and whose dependencies
    are all done", and a failed dependency's row is "skipped, never reordered" (queue.py:297–308).
    A failed run "blocks only its dependents … never other cells" (05:1004–1005). "Never:
    reordering the queue" (06:1242–1243).
26. **Phase smoke:** "A phase may not start until its smoke test passed on the exact commit that
    will run it" (smoke.py:6, whose "06:538-540" is stale; the text is 06:685–686). Its shapes come from `configs/queues/{phase}a.csv`
    (smoke.py:259–264). PF07 reads `configs/runs/MANIFEST-{phase}.sha256` (queue.py:595–608).
27. **Sweep accounting:** sweep runs "produce no endpoint rows; their GPU-h land in the budget
    ledger under `tuning`" (05:973–974). They are excluded from cap_S but counted in the budget
    (pr:2043).

**Budget gate, cadence, G4, ledger**

28. **Projection:** "projected total = spent + Σ(remaining planned × measured-rate/planned-rate).
    Projected > 240 h → activate degradation ladder (§5.6). Projected > 240 h even after the full
    ladder → the grid **finishes if the projection is ≤ 300 h** … Above 300 h the grid stops". The
    remaining planned work includes the sweeps and continuations still to run, and (i) "is not
    re-run at phase gates" (05:1023–1034).
29. **Ladder**, in order: (1) anchor `b3` ≈ −15 h; (2) the attentive deltas ≈ −1.5–3.5 h; (3) the
    hfix re-reads; (4) the held-out confirmation (05:1050–1056; pr:2399–2406). Never cuttable:
    "seeds (3/5/3 floors), arms, any of the 3 domains, ≥ 2 datasets per domain, mediator logging,
    the retrieval audit". It acts "at later phase gates … on whatever grid G3 froze" (05:1064–1073).
30. **Thermal:** weekly "median/p95 temperature, total throttle minutes, derate trend →
    `results/gate-ledger.md` … feeds the budget-gate projections" (06:530–533). Derate = median SM
    clock ÷ the re-bench's cold clock (06:514–515). Throughput below 75% of the pilot "stops the
    queue at the next run boundary" (05:1035–1039; digest C). The cooldown is a 15 min gap between
    runs (06:519–525).
31. **Cadence:** "Weekly (manual, ~30 min): scoop sweep q1–q8; thermal + budget summary into the
    gate ledger; disk check" (05:1241–1242). Scoop "weekly during P2–P6 (and at every gate)"
    (05:1040–1041). D19 is needed before P2 (cr:1499).
32. **G4:** "re-run review 1's q1–q8 against the arXiv API; check 2610.02344 for
    revisions/follow-ups. For every μ-bridge / transplant-benefit-prediction hit the executor writes
    one relevance paragraph into the ledger, and the **user** rules scoop or not … Clean → record in
    gate ledger; grid training starts" (05:871–875).
33. **Trigger record:** "which trigger, the evidence (arXiv IDs / budget table / degeneracy table),
    date" (05:1221–1222).
34. **Entry format:** Event, Date, Decided by, Evidence, Outcome, Records, Commit/tag, Open items
    (ldg:31–43). "Phase gates add the §5.5 checklist block. The weekly thermal summary … appends under
    the phase gate that covers its week" (ldg:46–48). Planned vs measured vs projected per phase,
    weekly (06:1247–1249).
35. **Clocks:** "`wall_s` is the *budget* clock … `cuda_gpu_s` is the *cap* clock … never summed
    into the budget" (budget.py:8–14).

## 2. Existing code to build on

| Where | Signature / fact | Must change |
|---|---|---|
| runner/budget.py:47–61 | `CATEGORIES`: 11 P1/reserve categories | add grid categories (G-13) |
| budget.py:84, :126, :133 | `charge(path, *, run_id, attempt, category, wall_s, cuda_gpu_s, start_utc, end_utc, outcome, code_commit, note="")`, `spent_h(path, prefix="") -> float`, `g2_escalation_due(path) -> bool` | reuse |
| budget.py:155, :171 | `thermal_discount(t_s, img_s, early_window_s, late_window_s) -> float`, `tabular_time_cap(epoch_s_by_family, d) -> int \| None` | reuse; add `phase_projection`, `ladder_plan` |
| analysis/p1.py:345, :448, :505 | `steady_state_epoch_s(train_log)`, `shape_rate(run_dir)` (`epoch_s = per_step_s·spe + val + snap + ckpt`), `p1_rates(runs_root, out)` keyed `(dataset, backbone, arm, micro_batch)` over timing/smoke/shape | add `s_pilot_summary`, `late_window_epoch_s`, `p1_complete` |
| p1.py:533, :582, :680 | `choose_micro_batch(peak_by_mb, limit_gib=3.3) -> int \| None`, `tabular_caps(rates, d)`, `g2_verdict(mulo_dir, muhi_dir) -> G2Verdict(passed, finished, slopes, counts, class_agrees, reasons, notes)` | add a G2 ledger-block renderer |
| runner/p1.py:81–85, :129–160 | `P1_SLOTS`, `P_CAPS={"ts":300,"audiomnist":100,"sc35":80,"anchor":200}`, `SC_FAMILY`, `P1_LR=1e-3`, `steps_per_epoch(slug)` = `train // 256`, `p_cap`, `_horizon(...)` with `hfix: False` | generalize the horizon; add alternate timing (G-7b) |
| p1.py:279, :304, :368 | `run_fields(r, rows)`, `queue_csv(runs, *, rebench)`, `_write_set(...)` (refuses overwrite; carries the other phase's pins; `MANIFEST-p1.sha256`) | extract the core into `genset`; P1 output byte-identical (T-22) |
| runner/plan.py:56, :131, :155, :158 | `RUN_ID_RE`, `grid_cell_positions(cells)`, `GRID_CELLS_PRE_G3` (26), `seed_cell_int(run, rows)` | p2–p7 branch reads `cells.csv` (G-5) |
| runner/queue.py:141–142, :206–224, :243, :297, :595 | `QUEUE_COLUMNS`, `KINDS=("train","bench")`, `BenchCommand(argv, flags)`, `BENCH_COMMANDS` (2 literal ids), `read_queue(path)` (no `:`; deps on earlier rows; category ∈ CATEGORIES), `next_runnable`, `default_preflight` (PF07 → `MANIFEST-{phase}`) | regex bench lookup (G-12); keep the `:` refusal |
| runner/preflight.py:87–92, :182, :382 | amendment grammar `prereg-v1(.n)*` / `MANIFEST-v1(.n)*`; `verify_manifest_arg` = newest tag's highest manifest; `_pf07_run_config` | already amendment-aware; add PF07b (G-11) |
| runner/resolve.py:86, :169, :182 | `RunMeta.kind ∈ {timing, smoke, shape, s_pilot, sweep, final, anchor}`, `HorizonCfg(schedule_epochs, max_epochs, max_steps, plateau_stop, hfix)`, `RunConfig(..., lr: float, compute_cap_gpu_s)` | a frozen layer without `lr` + the derived merge (C/D) |
| runner/smoke.py:239–264, :775–784 | shapes = unique `(pool_slug, backbone, arm)` of `{phase}a.csv` train rows; refuses others | name grid queues `p{n}a.csv`; cover alternates |
| monitor/gpu_log.py:47, :149 | `GPU_COLUMNS`, `summarize(rows)` over busy samples (util ≥ 50) | reuse on week windows of `results/gpu_log_all.csv` (run.py:578) |
| monitor/rebench.py:221–223 | baseline JSON holds `D` and `cold_sm_clock_mhz`, under `results/p1/` | read by the weekly derate |
| train/stopping.py:113–122 | `compute_cap_stop` stops at the **nearest** boundary | S sweep needs "first ≥" (C-8) |

## 3. Conflicts between sources, with resolutions

- **C-1: alternate timing.** 05:650 and pr:2231 say it is "charged to the reserve"; R-f says
  "alternate timing runs, all inside rows 1–3" (pr:2306–2308), and the code has `row1/alt-timing`.
  *Resolved:* R-f governs the counting; "reserve" names the source of the money.
- **C-2: R-f vs C04.** R-f says "(ii) adds only the sweeps and the continuations"; C04 says "none
  spent before G3 escapes test (ii)" (pr:2304–2310; cr:557). Neither term covers the P1 phase smoke
  (`reserve/phase-smoke`, 0.5–2 h, 05:487–490) or any pre-G3 `reserve/lost` or `reserve/reexec`.
  *Resolved by* G-3.
- **C-3: 05 §2.4 contradicts itself.** It says both "position = row index" and "a gate-3 drop
  removes rows without renumbering" (05:157–161). *Resolved:* an explicit `position` column (G-5).
- **C-4: pr:2131–2132 "scale by their sample fraction" vs the full-protocol epoch.** Validation is
  not subsampled (val = 9,981 for `sc35`, `sc35b` and `sc35c`), and spe is 331/165/82, not
  331 × 0.5 and × 0.25. *Resolved by* G-2.
- **C-5: the `tuning` category.** 05:973–974 names it `tuning`; budget.py uses `rowN/` and
  `reserve/` prefixes. *Resolved:* `reserve/tuning`.
- **C-6: the baseline path.** 06:515 has `results/thermal_baseline.json`; the code writes under
  `results/p1/`. *Resolved:* the merged code wins; queue a 06 edit.
- **C-7: "drop jannis".** pr:2365 and 05:865 say "drop jannis" at L1-C. Under the time-cap every
  tabular P run projects to ≈ 1.6 h (pr:2276–2278), so the P share of a slot's cost is ≈ equal
  across slots, and the S projection and the floor remainders decide. *Resolved:* the illustration
  is inherited from Table 11; G3 computes the drop, and no code depends on the name.
- **C-8: the S sweep stop.** pr:2039 says "first epoch boundary ≥ 25% of cap_S"; `compute_cap_stop`
  stops at the nearest boundary. *Resolved:* the prereg wins. The derived field stays
  `compute_cap_gpu_s` (= 0.25·cap_S; pr:2083 allows only two fields), and the trainer's stop
  semantics branch on `run.kind == "sweep"` (digest C).
- **C-9: ED vs the corrected model.** ED row 13 says "~250 fits"/5.0 h and the total "~208 runs"
  (ED:332–334). The corrected model has ≈ 3.6 h and 96 extra sweep runs outside the matrix.
  *Resolved:* pr §12.2 wins (ED:421–469 glosses).
- **C-10: p2d05's queue design.** p2d05 proposed `lr:{cell}:{arm}` and `cap:{cell}` tokens; the
  merged `read_queue` refuses them, and run-id dependencies express every edge (G-12). *Resolved:*
  the code wins. p2d05's file names, cell base 100 and `stopped_by` enum (no `hard_ceiling` or
  `max_steps`) are stale too.
- **C-11: projections.** 06:1247–1249 says `budget.py` gives "planned vs measured vs projected, per
  phase", but it has no projection. *Resolved:* build one (T6).

## 4. Gaps

**G-1 [frozen-reading → user] Projecting Arm S and cap_S at G3.** "Arm S from its measured plateau
epoch" (pr:2265–2271) leaves open how a plateau epoch becomes GPU-h, what cap_S is before any P
final exists, how b2/b3 S runs project (the pilot is b1 only), and how a wall projection meets a
GPU-s cap. *Options:* (a) S run = share × cap_S (the planning scenarios' `s_mode`); (b) S run =
min(stop epoch × S epoch, cap_S in wall terms). *Recommend (b):*
- cap_S_proj = the P run's projected `cuda_gpu_s` at its epoch cap (conservative, like "P at cap":
  the real cap_S uses the plateau GPU-s, which are ≤ that);
- convert to wall with the S pilot's Σ`epoch_wall_s` ÷ Σ`gpu_s_epoch`;
- S per run = min(`epochs_trained` × S_epoch_wall(dataset, family)/D, cap_S_proj_wall), with the
  stop epoch because that is what a run pays, and b2/b3 S epochs from the shape pass;
- censored (`stopped_by` ≠ `plateau`, divergence included, G-19) → cap_S_proj_wall; an S sweep
  point = 0.25 · cap_S_proj_wall.

*Why:* (b) is the literal reading; (a) prices S epochs at P's rate, ≈ 2.5× too high on ED's ratio
(ED:309–313). *Cost if wrong:* this term decides G3; under (a) with half-share pilots the walk falls
to L1-C (05:864–866).

**G-2 [frozen-reading → user] Scaling SC-B/C.** *Options:* (a) literal, the whole SC-A projection
× 0.5 or × 0.25; (b) scale only the sample-dependent part, `per_step_s × spe(variant) + val_s +
snap_s + ckpt_s` from `shape_rate`'s decomposition, spe 165 or 82. *Recommend (b):* validation is on
the full val split at any fraction (pr:2279), and the variants share sc35's tokenization, so the
per-step rate and micro-batch carry over. *Cost if wrong:* (a) under-projects SC-B by ≈ 3.5 h,
passing (i) at 175.1 against an honest 178.6, and P4 then eats the ≈ 38 h reserve; (b) can pick
SC-C where (a) passes SC-B, costing power on 3 cells.

**G-3 [frozen-reading → user] Pre-G3 reserve spend (C-2).** *Recommend:* (i) counts
`spent_h("row1/") + spent_h("row2/") + spent_h("row3/")`; (ii) = (i) + projected sweeps +
continuations (0 h) + `spent_h("reserve/")` at G3. *Why:* it meets both of pr:2309–2310's stated
aims. *Cost if wrong:* 0.5–2 h moves between the tests; it matters only if the user wants the phase
smoke inside (i).

**G-4 [frozen-reading → user] Rows 13 and 14.** *Row 14:* every projected epoch already contains a
snapshot (the shape projection charges one per epoch, analysis/p1.py:55–65), so a separate 3.0 h
double-counts (p2d05 G-18); *recommend* 0 h with the reason recorded. *Row 13:* the only measurement
is `eval_timing.json` (CIFAR b1 smoke pair); *recommend* per probed checkpoint (296 at L0, 260 at L1;
D24, p2d05:439): extraction = `extract_s` ÷ the CIFAR b1 jepa train-epoch s × that cell's
train-epoch s × (n_train + n_val + n_test)/n_train; fits = `probe_fits_s` × n_train/45,000; plus the
attentive deltas (A44, 1.5–3.5 h) and the audit (digest A). A synthetic CPU timing of the frozen
probe gives 0.03–1.25 min per 9 fits per checkpoint (warm, 8 threads, d = 192; sc35 0.77, helena
1.25, cifar100 0.61), so the CPU part is ≈ 2 h even when charged. *Cost if wrong:* ±3 h on (i),
about the whole central headroom.

**G-5 [frozen-reading → user] Cell positions under a swap (§16.4 item 16).** *Options:* (a) re-sort
the post-swap, pre-drop 26-row list (the literal row index in `cells.csv`); (b) the replacement
inherits the replaced slot's positions. They agree for the SC swaps, helena/jannis → higgs and
adult → aloi, and disagree for adult → higgs (17 cells move) and helena → aloi or jannis → aloi
(14 or 17) (T-12). *Recommend (a),* stored in an explicit `position` column (C-3): it is the
prereg's wording, and fixed before any grid run, so outcome-blind. `seed_cell_int`'s p2–p7 branch
then reads `position`. *Cost if wrong:* every grid seed stream changes; free before P2, impossible
after.

**G-6 [frozen-reading → user] A14's late window.** *Recommend:* a run qualifies iff one attempt's
Σ`epoch_wall_s` ≥ 2,400 s (a resume resets the thermal clock, so a resumed run gets ÷ D); its
projected epoch = the median `epoch_wall_s` of the epochs wholly inside [2,400, 3,600) s of
cumulative wall, with no further ÷ D (an empty window → ÷ D). It applies to any rate source that
long: at planning rates the sc35 B1 timing run (~83 min) and the smoke pair (the anchor b1 rate),
never the 2-min shape runs. *Cost if wrong:* a few % on SC and the anchor, ≈ 2–4 h of (i).

**G-7 [frozen-reading → user] Measuring a swapped-in tabular alternate.** The prereg gives it a
timing run plus R-g's pass and no S pilot (pr:2230–2234); R-c covers a *censored* pilot, not a
missing one (p2d05 G-17). *Recommend* the full P1 treatment (timing, the 5 shape combos, an S pilot
at its time-cap), `row1/alt-timing`, ≈ 1.5 GPU-h, disclosed in amendment 1. *Why:* without a pilot
the only conservative projection is 100% cap_S, ≈ +20 h for that slot, which makes it the costliest
slot, so L1 drops the very row the swap added. *Cost if wrong:* ≈ 0.5 GPU-h of measurement vs a walk
biased against alternates.

**G-7b [engineering] Alternate-timing plumbing.** `runner/p1.py` gets `write_p1alt(slug)`, writing
`configs/queues/p1c.csv` (`p1-higgs-b1-jepa-s0`, …; cell int 1000 + its row) and pinning into
`MANIFEST-p1.sha256`. `smoke.smoke_targets("p1")` must also read p1c (it refuses unknown shapes,
smoke.py:775–784).

**G-8 [frozen-reading → user] The phase-gate projection.** The granularity of "measured-rate/
planned-rate" and how much ladder to propose are unwritten (05:1023–1024). *Recommend:* one ratio
per arm, Σ measured `wall_s` ÷ Σ planned over completed grid finals (sweeps use their arm's ratio,
eval its own); planned values from `cells.csv`'s `planned_gpu_h_P/S` plus the remaining sweeps and
phase smokes (G-18); above 240 h propose the **shortest ladder prefix** reaching ≤ 240 h; after the
full ladder, ≤ 300 h → "finish, disclose", > 300 h → "stop; user rules". Item 3's saving = remaining
seed-0 P planned × (seed-0 ratio − seeds-1–2 ratio). *Cost if wrong:* a science-cutting ladder item
(anchor b3 first) fires early or late.

**G-9 [engineering] Micro-batch.** P1 measures at 256 only (`configs/base.yaml`);
`micro_batch(cell, arm) = choose_micro_batch({256: peak})`. `None` halts G3 with "M4 needed" (mb
suffix + generator flag + manifest regen + queue row, ~1 h, p2l:217). sc35b/sc35c inherit sc35's
value. Projected peak ≤ 1.82 GiB (05:485–486), so this is unlikely.

**G-10 [engineering] Inputs and identity.** G3 refuses unless every P1 row is `done` (p1a, p1b, any
p1c) and the ledger's G2 entry says pass or "proceed, recorded as failed". It hashes its inputs
(`p1_rates.csv`, baseline, `budget.csv`, `eval_timing.json`, S-pilot summaries) into
`results/g3/inputs.sha256` and never overwrites an output.

**G-11 [engineering] The derived record and check.** `results/derived.csv` (a `LockedCsv` keyed on
`run_id`: `sha256, fields, written_by, written_utc, inputs_sha256`; p2d06's proposal). Each file is
written once: P finals `{lr}`; S sweep points `{compute_cap_gpu_s: 0.25·cap_S}` (their `lr` is a
frozen grid point); S finals `{lr, compute_cap_gpu_s: cap_S}`; P sweeps and the anchor none. PF07b:
a train row whose frozen layer lacks either field needs its derived file, with a sha matching
`derived.csv`. A CSV, because a markdown ledger cannot be machine-checked.

**G-12 [engineering] Grid queue rows (D11, cr:1491).** One `configs/queues/p{n}a.csv` per phase,
same header and kinds. Train rows: `p2-forda-b1-jepa-s0-lrA` (sweep), `p2-forda-b1-jepa-s0` (final;
seed 0 carries hfix), `p2-forda-b1-sup-s3`, `p2-forda-b1-rand-s0` (Arm R, digest C). CPU bench rows
(ids match `p[0-7](-[a-z0-9]+)+`):
- `p2-lrsel-forda-b1-jepa` (deps: the cell's P points; writes the P finals' derived files);
- `p2-cap-forda-b1` (deps: the 3 P finals; writes `cell_budgets.csv` and the S sweeps' derived);
- `p2-lrsel-forda-b1-sup` (deps: the S points; writes the S finals' derived);
- `p{n}-audit` (no deps, last in file, so it runs after everything that can run).

`BENCH_COMMANDS` becomes a regex lookup; bench `max_resumes` 1, train 3 (06 §8.1). Order: 05's 6
steps, then cell `position`, then sweep point (lrA < lrB < lrC) or seed; each step's selection rows
follow its points. P6: 6 finals, no sweep (anchor LR pinned at 1e-3, pr:1966). P7: digest A's
terminal rows. If A splits eval out of the run, each eval row follows its train row with
`depends_on` = that row.

**G-13 [engineering] Categories (D22).** Add `row4/ts-p row5/ts-s row6/au-p row7/au-s row8/sc-p
row9/sc-s row10/tab-p row11/tab-s row12/anchor row13/eval reserve/tuning`. Continuations stay in
seed 0's row (G3's "0 h", pr:2291–2293); row 14 has no charges. lrsel → `reserve/tuning`; cap → the
domain's S row; audit and P7 → `row13/eval`.

**G-14 [engineering] Manifests and amendment 1.** `configs/runs/MANIFEST-p{2..7}.sha256` (the names
PF07 expects). `MANIFEST-v1.1.sha256` = all of `MANIFEST-v1` + `prereg/amendment-1-g3-grid-freeze.md`
+ `results/cells.csv` + `configs/queues/p{2..7}a.csv` + the per-phase config manifests. Tag
`prereg-v1.1` carries `sha256(MANIFEST-v1.1)=…`; PF04/PF05 then pick it up unchanged
(preflight.py:182–194, :299–317). The tool drafts; the user approves; the controller tags.

**G-15 [engineering] Ledger entries are rendered, never appended.** `tools/gate_block.py
{g2,g3,g4,phase,weekly}` prints a markdown block of the mechanical fields, with `TODO(user)` for
the human lines (table below).

**G-16 [engineering] Weekly cadence (D19).** *Recommend:* the user runs `tools/weekly.py` (or asks a
session to). It prints the thermal block, the budget block (spent per category, the G-8 projection)
and `monitor.disk.check`; `--scoop` adds the arXiv sweep (free API, network) and its new hits. No
cron, per the user's standing boundary.

**G-17 [engineering] Scoop transcription.** q1–q8 = review 1's 8 rows as Atom `search_query`
strings, 3 s apart, sorted by submission date. "2026-only" → `submittedDate:[202601010000 TO
<now>]`; "20 newest"/"(30)" → `max_results`; q8's window starts at the previous sweep's date. Plus
an `id_list=2610.02344` version check. Raw XML goes under `results/scoop/{date}/` with its sha256,
and the exact strings go in the ledger.

**G-18 [engineering] Remaining phase smokes.** Not in G3's (ii); they land in "spent". Shape counts:
P2 18, P3 6, P4 6, P5 18 (12 at L1), P6 2, 50 in all as in P1, ≈ 1–5 GPU-h; project them per G-8.

**G-19 [engineering] Diverged or failed S pilot.** Diverged → censored. Failed (3 attempts) →
blocks G3 until re-executed (A09). A pilot can only stop at or after W_ep + patience
(pr:1997–1998), so no extra branch.

**G-20 [engineering] cells.csv columns:** `position, cell_id, domain, dataset, backbone, in_grid,
n_test, epoch_cap, micro_batch_P, micro_batch_S, planned_gpu_h_P, planned_gpu_h_S`, then the μ and
control columns copied from `predictions-v1.csv` (05:152–155). Anchors `in_grid=false`; L1 drops
absent.

**G-21 [engineering] A08 hook.** Grid configs carry `run.amendment: 1`, so a mid-grid fix is a new
config under a new amendment manifest, never an edit (05:391–395).

**Ledger entries** (T = rendered by the tool, U = the user, X = the executor):

| Entry | Mechanical (T) | Human |
|---|---|---|
| 7 · G2 | `g2_verdict` fields; rows 1–3 spent per category; `g2_escalation_due`; D; longest epoch; rates sha | U: which reading the debugging supports; U: escalation choice; U: proceed if failed |
| 8 · G3 | (i)/(ii) per combination; the 25 h test; slot costs; TAB checks and swaps; choice and dropped slug; sweep grid; the SC record with the filed `sc35x__b*` μ; micro-batch per (cell, arm); tabular caps; one-class domains and "H2 scores at most N"; input/output shas | X: amendment-1 draft; U: approval line; U: the switch if nothing passes, plus a trigger record |
| 9 · G4 | exact query strings, dates, counts, XML shas, 2610.02344's version | X: one relevance paragraph per hit; U: scoop or clean |
| phase gate | §5.5 items 1–7 (completeness, flags, SD > 4 pts, the G-8 projection and proposal, thermal, scoop, P2/P3 interim) | U: ladder amendments, variance and throughput reviews |

## 5. Proposed file map and tasks

**New:** `src/jepa_mu/analysis/g3.py`, `src/jepa_mu/runner/grid.py`, `src/jepa_mu/runner/genset.py`
(the refuse-and-manifest core taken out of `p1._write_set`), `src/jepa_mu/monitor/weekly.py`,
`src/jepa_mu/analysis/scoop.py`, `src/jepa_mu/analysis/gate_blocks.py`, and the thin tools
`tools/{g3,weekly,scoop_sweep,gate_block}.py`. Tests go in `tests/{analysis,runner,monitor}/`, with
the run-dir fixture builders moved from `tests/analysis/test_analysis_p1.py:49–130` into
`tests/fixtures/p1_runs.py`.

**Edited:** `runner/{budget,plan,p1,queue,preflight}.py`, `analysis/p1.py`, and
`tools/gen_configs.py`, which gains `--phase grid --g3 results/g3/g3.json`. None of these is in
`frozen_paths()`, and none imports `jepa_mu.mu.predict` (checked by T10).

| Task | Files | Produces | Consumes | Deps |
|---|---|---|---|---|
| T1 P1 readers | analysis/p1.py | `s_pilot_summary(run_dir) -> {slot, stopped_by, epochs_trained, best_epoch, censored, epoch_wall_s, wall_per_cuda}`, `late_window_epoch_s(train_log, lo=2400, hi=3600) -> float \| None`, `p1_complete(runs_root, queues) -> list[str]` | train_log, train_summary | none |
| T2 Projection | analysis/g3.py | `Rates.load(rates_csv, d, a14)`, `p_run_h`, `s_run_h` (G-1), `sweep_h(cells, points)` (no per-epoch validation, pr:2041), `row13_h`, `matrix_h(combo)`, `allin_h(combo)` | T1, budget | T1 |
| T3 Walk | analysis/g3.py | `tab_id(...)`, `slot_cost(slug, combo)`, `walk(...) -> G3Result(rows, choice, sweep_points, dropped, swaps, micro_batch, caps, one_class_domains, h2_domains_max)` → `results/g3/g3.json` | T2, predictions-v1 | T2 |
| T4 Positions | runner/plan.py | `read_cell_positions(cells_csv)`; the p2–p7 branch of `seed_cell_int` | `cells.csv` | none |
| T5 Generator | runner/grid.py, genset.py, p1.py, gen_configs.py | `grid_runs(g3)`, `queue_rows(phase, runs)`, `write_grid(g3, out_root)` → frozen layer (finals and S sweeps without `lr`/`compute_cap_gpu_s`; S `max_epochs = 3 × schedule_epochs`), `p{n}a.csv`, `MANIFEST-p{n}`, `cells.csv` | T3, T4, C's horizon and kind fields | T3, T4 |
| T6 Budget | runner/budget.py | categories (G-13), `phase_projection(budget_csv, cells_csv, queues, states) -> Projection(spent, remaining, ratios, total)`, `ladder_plan(proj, applied) -> LadderPlan(items, after, action)` | T5 outputs | T5 |
| T7 Queue/preflight | runner/queue.py, preflight.py | `bench_command(run_id)`, PF07b, `record_derived(...)` | C's `select_lr`, the cap bench | T5 |
| T8 Ledger blocks | analysis/gate_blocks.py | `g2_block`, `g3_block`, `g4_block`, `phase_block` → markdown | T3, T6, T9 | T3, T6 |
| T9 Weekly + scoop | monitor/weekly.py, analysis/scoop.py | `thermal_week(gpu_log_all, baseline, start, end)`, `queries(prev_date, now)`, `parse_atom(xml) -> list[Hit]`, `new_hits(prev, cur)` | gpu_log_all, baseline | none |
| T10 Guards | tests | import graph excludes `mu.predict`; no new frozen path; `verify --hash-only` green | none | all |

**Cross-digest interfaces**
- **A (eval):**
  - whether eval runs inside the run or as its own row;
  - per-checkpoint GPU and CPU eval seconds for G-4;
  - the commands of `p{n}-audit` and the P7 rows;
  - how CPU-only fits are charged.
- **B (analysis):**
  - `expected_rows(queue_row)` over D's rows (D24: 296 or 260 checkpoints);
  - completeness reads queue states;
  - the interim block feeds `phase_block`;
  - the `cells.csv` columns (G-20).
- **C (grid training):**
  - a `rand` kind in `RunMeta`;
  - the frozen-layer + derived merge in `resolve`;
  - `select_lr`, called by the lrsel rows;
  - sweep stop semantics (C-8);
  - the hfix horizon (loop.py:397–398 raises today);
  - the throughput guard and 75% stop, which read `planned` from `cells.csv`;
  - the S `max_epochs` rule.

## 6. Test cases with exact expected values (synthetic; computed in scratch)

- **T-1 Thermal discount:** 360 samples at 10 s; 1400 img/s for t < 300, 1300 for 300 ≤ t < 2400,
  1190 after. `thermal_discount` = **0.85**.
- **T-2 `tabular_time_cap` at D 0.85:** {b1 30, b2 25, b3 35} → **163**; {100, 120, 140} →
  **None**; 97.92 ×3 → **50**; 97.93 ×3 → **None**.
- **T-3 `ceil(cap/4)`:** TS **75**, AudioMNIST **25**, SC **20**, tabular 163 → **41**.
- **T-4 spe from the manifests:** sc35 **331**, sc35b **165**, sc35c **82**.
- **T-5 G-2:** per_step 0.30 s, val 20, snap 2, ckpt 1, D 0.85. The SC-A epoch is **122.3 s**; an
  80-epoch SC-B run is **1.5987 h** under (a) and **1.8954 h** under (b).
- **T-6 Sweep (f = 1):**
  - L0-A: ΣP 32.1667, 3-point **48.25** (> 25, so 2-point everywhere), 2-point **32.1667**;
  - L0-B: 2-point **26.6667**.
- **T-7 Walk on scenario H** (i)/(ii): L0-A 201.3/233.5, L0-B 175.125/201.792, L0-C 162.05/185.9,
  L1-A 183.2/210.6, L1-B 157.0/178.9, L1-C 143.9/163.0, and L2-x = L1-x. Choice **L0-B**, headroom
  4.875 / 38.21.
- **T-8 With G-2's fix:** at high validation the walk picks **L0-C 171.8/195.7**; at B2/B3 ×1.25
  it picks **L0-C 178.7/206.6**.
- **T-9 L2 reachable:**
  - Inputs: L0-A/B/C (i) = 200/190/181; L1-A (i) = 179; 3-point sweep 24 (≤ 25, so no cut);
    2-point sweep 16; pre-G3 reserve 40.
  - L1-A (ii) = **243 ✗**; L2-A (ii) = **235 ✓**, so the walk picks **L2-A**.
- **T-10 G-1:** P cap 300; P epoch 10.0 s wall / 8.0 s cuda; S epoch 4.0 / 3.0. cap_S_proj =
  **2,400 GPU-s**. A plateau at 120 epochs gives **0.1333 h**; a censored pilot gives **0.8889 h**.
- **T-11 L1 drop:** {adult 20.0, helena 20.0, jannis 19.0} → **adult** (tie, byte order);
  {19.0, 20.0, 20.0} → **helena**.
- **T-12 Positions.**
  - Base: adult 0–2, audiomnist 3–5, cifar100 b1/b3 6/7, elecdev 8–10, forda 11–13, helena 14–16,
    jannis 17–19, pendigits 20–22, sc35 23–25.
  - sc35 → sc35b gives **23–25** under both readings.
  - adult → higgs under (a): higgs__b1 **14**, helena__b1 **11**, audiomnist__b1 **0**; **17**
    cells differ from (b), where higgs__b1 is **0**.
  - helena → aloi differs in **14** cells and jannis → aloi in **17**. The other swaps differ in **0**.
  - `seed_cell_int(p4-sc35b-b1-jepa-s0)` raises today; after T4 it returns **23**.
- **T-13 One-class domains** (from `h2_predicted_positive`): the primaries under any L1 drop give
  **0** one-class domains, so H2 scores at most **3** domains. Tabular {adult, higgs} is all true,
  so at most **2**.
- **T-14 Queue rows** (sweep + lrsel + finals + cap + S sweep + S lrsel + S finals + rand):
  P2 **162**/**180** (2-/3-point), P3 and P4 **54**/**60**, P5 **162**/**180** (L1 **108**/**120**),
  P6 **6**.
- **T-15 Totals:** GPU training runs L0 **294**/**342**, L1 **258**/**300**; finals **198**/**174**;
  rand **72**/**63**; probed checkpoints **296**/**260**.
- **T-16 Queue validity:** every generated queue passes `read_queue`; `smoke_shapes("p2")` has
  **18** shapes; no run id appears in two phase files.
- **T-17 Phase projection:** remaining P 60 h at ratio 0.9 and S 40 h at 1.2; ladder savings 13.5,
  2.5, 4.0 and 0.
  - spent 100 → **202.0**, no action;
  - 143 → **245.0**, and item 1 brings it to **231.5**, so propose item 1 only;
  - 173 → **275.0**, still **255.0** after the ladder: finish and disclose;
  - 230 → **332.0**, still **312.0** after the ladder: stop, the user rules.
- **T-18 Weekly thermal:** busy temperatures [60, 70, 80, 80, 85, 90] → median **80.0**, p95
  (linear) **88.75**. Two throttled 10 s samples → **0.3333 min**. Clock 1500 ÷ cold 1800 →
  derate **0.8333**.
- **T-19 A14:** epochs 1–20 at 120 s and 21–30 at 130 s (3,700 s in all). The late window holds
  epochs **21–29**, median **130.0 s**; the ÷ D path would give **141.18 s**.
- **T-20 G-3:** row1/timing 6.0, row2/smoke-pair 3.4, row2/g2-debug 2.0, row3/rebench 1.0 and
  reserve/phase-smoke 1.2 give (i) **12.4**, and (ii) adds **1.2**.
- **T-21 G2 coupling:** scenario H + 5.0 h of `row2/g2-debug` → L0-B **180.125 ✗** and L0-C
  **167.05 ✓**.
- **T-22 Regression:** after the `genset` refactor, `write_p1a` reproduces the committed
  `configs/runs/MANIFEST-p1.sha256` byte for byte.

## 7. Compute

**Building Phase 3 (this digest's tasks): 0 GPU-h.** All tests are synthetic and CPU-only, run with
`CUDA_VISIBLE_DEVICES=`. The CPU cost is minutes: the existing suite (1,450 tests per the Phase-2
ledger) plus the new tests. This digest's scratch work used about 1 CPU-minute: budget re-runs,
positions, and two synthetic probe timings.

**Implied P2–P7 cost** (scenario H at L0-B; estimates):

| Item | GPU-h |
|---|---|
| P1 (spent at G3) | 15.6 |
| P2 TS | 16.2 |
| P3 AudioMNIST | 19.8 |
| P4 SC-B | 26.2 (29.7 under G-2) |
| P5 tabular | 54.4 |
| P6 anchor | 36.3 |
| Row 13 | 3.6 |
| Row 14 | 3.0 (0 under G-4) |
| **Matrix (i)** | **175.1** |
| Sweeps (2-point) | 26.7 |
| **All-in (ii)** | **201.8**, plus the pre-G3 reserve (G-3) and the P2–P6 smokes (≈ 1–5 h, G-18) |

- That is ≈ 67–69% of the 300 GPU-h budget, leaving ≈ 33–38 h of reserve under the 240 h cap.
- An alternate costs ≈ 1.5 GPU-h each (G-7).
- **VRAM:** projected ≤ 1.82 GiB against 3.3 GiB, so micro-batch 256 everywhere (G-9).
- **Wall-clock:** ≈ 202 h of GPU queue ≈ 8.4 days, plus cooldown gaps, gates and ~30 min a week of
  cadence. The longest run is the anchor at ≈ 6 h, far below the 96 h limit.

## Appendix: what was read

**Read:**
- **05:** 1–90 (headings), 150–228, 338–396, 434–500, 567–933, 935–1075, 1193–1244.
- **pr:** 1965–2045, 2060–2090, 2111–2410, 2795–2886.
- **06:** 174–345, 500–535, 680–832 and 917–1050 (earlier context), 1231–1250.
- **Other docs:**
  - 02 §4.2; ED:307–345 and 421–469; DM:259–293, 335–440; constraints.md:1–80;
  - cr:550–566, 575–790, 1375–1505;
  - ldg:25–50, 248–630; p2l rulings at 68, 71, 115, 149, 160, 217, 221; the plan's R1–R20
    (48–87) and 1076–1078;
  - p2d05 (all) and p2d06 (all), from the earlier context; review-1:15–60.
- **Code:**
  - runner/budget.py (all); analysis/p1.py (all, with 55–100 and 526–606 re-read);
  - runner/p1.py:76–160, 279–448; plan.py:40–177; queue.py:1–63, 136–315, 590–612;
  - preflight.py:80–100, 175–330, 370–425; resolve.py:86, 169–203, 265–300, 435–470;
  - smoke.py:120–140, 236–266; run.py:575–582, 655–672;
  - loop.py:148–165, 240–275, 390–405; stopping.py:113–130;
  - gpu_log.py:40–66, 149–222; rebench.py:1–60, 130–175;
  - linear_probe.py:1–200; protocol.py; mu/verify.py:245–300 (read only);
  - tools/eval_timing.py:1–60.
- **Data:** the split counts of 13 dataset manifests, and `prereg/predictions-v1.csv`.

**Not read:**
- 01, 03 and 04 in full. 03 §6 and §1b.2, 04 §7.1–§7.3, 99 §6–§7 and the research-question §1
  glosses were taken from their quotations in pr and 05.
- 00-PROJECT beyond lines 50–118; audit-05-06; run.py's eval path; queue.py:316–1544 (finishing and
  charging); tools/runqueue.py; utils/store.py.
- The power requirements of DM §4.2 were not re-derived. G3's assertion uses only "≥ 2 datasets per
  domain, seeds 3/5".
