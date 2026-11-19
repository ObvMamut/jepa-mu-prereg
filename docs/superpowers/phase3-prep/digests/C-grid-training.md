# Digest C — grid training additions (sweep, seed-0 continuation, Arm R, horizons, throughput, micro-batch)

Phase-3 prep, read-only digest. Base: branch `phase3-grid` = `main` (0af66be). Scope: what the
Phase-2 training stack (`runner/`, `train/`) still needs before any P2–P6 grid run.
Abbreviations: **pr** = `prereg/preregistration.md`, **02/04/05/06/99** = `docs/architecture/0x-*.md`,
**plan** = `docs/superpowers/plans/2026-11-19-phase2-train-stack.md`, **ledger** =
`docs/superpowers/ledgers/2026-11-19-phase2-train-stack.md`. "Computed" means I ran the repo's
own functions on the CPU (`CUDA_VISIBLE_DEVICES=`, scratch `…/scratchpad/phase3-prep/C/`).

## 0. Headline findings (bad news first)

1. **The likely G3 outcome cannot be configured today.** 05's corrected estimate picks
   **L0-B = SC-B (`sc35b`) + the 2-point sweep** (05:859). `plan.seed_cell_int` raises for any
   cell outside the 26 pre-G3 ids (plan.py:173–176), so every `p4-sc35b-*` config, and any
   tabular alternate swapped in by §12.2, fails `resolve._check`. *Which* integer a swapped-in
   dataset gets is a reading of A35 → **G-1, user**.
2. **The resolver cannot express A05's two-layer config.** `_build` requires every dataclass
   field (resolve.py:318–319) and `lr` is a required `float` (resolve.py:202). Adding *any* config
   key breaks all 51 committed P1 configs or forces their regeneration (new bytes → MANIFEST-p1
   invalid). So the grid must reuse existing fields (`kind`, `horizon.hfix`, …) and change types
   only (`lr: float | None`). Derived-layer loading itself is digest D's; sweep selection writes it.
3. **Seed-0 continuation (`hfix`) needs no checkpoint-format change** (recommended, G-6), but it
   does change the *meaning* of two Phase-2 interfaces: `primary.plateau_fired = True` with
   `stop_epoch = None` becomes "continuing past the plateau", and the snapshot role `final` must
   mean "at the primary's stop decision" for seed 0 too (a new role `hfix` marks the cap). Digest
   B must read rows by these meanings.
4. **Today a sweep run would be scored on the wrong weights.** With `plateau_stop: false` the loop
   still tracks the best validation epoch, and `_stop` writes *best* weights to `primary.pt`
   (loop.py:821–828). The prereg says "the value *at truncation* counts" (pr:2039). The sweep mode
   must stop tracking a best (G-8).
5. **cap_S for seed 0 is recorded nowhere.** cap_S uses seed 0's GPU-s "at the plateau decision"
   (pr:2005–2006), but `RunOutcome.gpu_s` is the GPU-s at the end of the run. It can be recovered
   exactly from `train_log.csv` row e_p, where e_p = max(e\*+p, W_ep+p). I verified this formula
   against `PlateauStopper` in 2,000 random trials, with 0 mismatches.
6. **The A10 "75% stop" is not in the prereg** (I grepped and found 0 hits). It lives in 05:1035–1039
   only, so it is engineering. The rates file has no img/s column (analysis/p1.py:187–199), and
   if the thermal discount D falls below 0.75, a literal raw-pilot comparison halts the queue after
   every run (G-13).
7. **The micro-batch fallback needs an additive grammar change** to the run-id regex (a `-mb128`/`-mb64`
   group, P1 only), plus an N-phase `_write_set` (p1.py:368). A mid-grid OOM conflicts
   with "never changed mid-run" (pr:1968) and is tied to §16.4 item 4 → **G-5, user**.
8. **Arm R trains nothing.** It needs no run directory, no queue row and no `TRAINABLE_ARMS` change.
   Its encoder is bitwise Arm P's step-0 encoder: computed `init_seed(c, RAND, k) == init_seed(c, JEPA, k)`
   for cells 0, 6, 7 and 25, and seeds 0–2.
9. **`budget.CATEGORIES` lacks `tuning`** (budget.py:47–61), the ledger category that 05:973–974 names
   for sweeps. Grid categories are missing too, so a grid queue fails `read_queue` (digest D).
10. **Nothing here changes a P1 config hash.** `sha256sum -c configs/runs/MANIFEST-p1.sha256` passes
    (51 lines). Every change below is a type widening, a new optional regex group, new files, or
    a code path gated on `kind ∈ {sweep, final, anchor}` / `hfix`.

## 1. Requirements (verbatim, sourced)

1. **Grid** (pr:2036): "base LR ∈ {3e-4, 1e-3, 3e-3} at batch 256; the 2-point {3e-4, 1e-3}
   only if G3 selects it (the 25 h rule, computed once for L0-A, or level L2; §12.2), then for
   every cell and both arms".
2. **Who, horizon** (pr:2037): "each arm × each cell independently, **seed 0 only**; Arm P
   truncated at ceil(cap/4) epochs of the full-cap schedule, Arm S at the first epoch boundary
   ≥ 25% of cap_S GPU-s".
3. **Selection** (pr:2038): "Arm P: validation linear-probe top-1 at truncation: features from the
   online encoder at each point's truncation checkpoint, the endpoint probe (§10.2, its own 3-LR
   grid) with probe seed 0 only; the highest val top-1 wins, ties to the lower LR. Arm S: val
   top-1 of its own head. The plateau-stop metric is unchanged".
4. **Rules** (pr:2039): "seed 0's init, data-order and mask streams; no plateau stop inside a
   sweep run; the value *at truncation* counts; a point with a non-finite loss is ineligible, and
   if all diverge the lowest LR is used and logged; a sweep run is never reused as a final run's
   prefix; the winning LR is reused for all seeds of that arm × cell".
5. **Order** (pr:2040): "Arm P sweep → Arm P finals (3 seeds) → cap_S → Arm S sweep → Arm S
   finals (5 seeds) (A02)". Phase level (05:880–890): "1. Arm P LR sweep … for every cell; 2. all
   `jepa` runs …; 3. per-cell compute caps derived; 4. Arm S LR sweep for every cell (each point
   at 25% of the cell's cap_S); 5. all `sup` runs …; 6. `rand` floors (probe-only, minutes)".
6. **Accounting** (pr:2041): "excluded from cap_S …, counted against the project budget and
   logged". Category (05:973–974): "their GPU-h land in the budget ledger under `tuning`".
   Tuning runs "never produce `results.csv` endpoint rows" (05:127).
7. **Measure only at truncation** (02:512): "Plateau stop | none inside a sweep run. Probe
   extraction (P) or validation (S) runs only at truncation".
8. **Two config layers** (pr:2083–2089, A05): "G3 freezes `configs/runs/*.yaml` with every field
   except `lr` and `compute_cap_gpu_s`. Those two are written by the runner to
   `configs/derived/{run_id}.json` (the sweep winner; cap_S) when they become known, and each
   derived file's sha256 is recorded in the ledger".
9. **Fixed-horizon re-read** (pr:2003–2008; 02:261–273): "Seed 0 only continues past the plateau
   to **H_fix = the epoch cap** … The primary checkpoint stays at e\*, and cap_S uses the GPU-s
   accumulated at the plateau decision. Arm S has no continuation." 02:264: the primary is
   "never overwritten". 02:270–271: "The continuation is excluded from the compute-cap computation".
10. **Count** (pr:1741): "296 probed checkpoints × 9: 72 Arm P primaries, 24 H_fix, 6 anchor
    primaries, 2 anchor H_fix, 120 Arm S, 72 Arm R". So the anchor's seed 0 continues too.
11. **Divergence** (pr:2009–2012, A32): "stops at once with `stopped_by=diverged`. Its primary
    checkpoint is the best finite-validation checkpoint so far, or step 0 … never re-seeded,
    re-tuned or dropped".
12. **cap_S** (pr:2024–2032): "the mean over Arm P's 3 seeds of (pretrain GPU-seconds at the
    plateau stop + … 0 when [probes] run on the CPU) … S stops at the boundary whose cumulative
    GPU-s is nearest cap_S, at min(plateau stop, cap, 3 × the Arm-P epoch cap)".
13. **S ceiling** (99:1362–1367): "the grid's S-config generator writes [max_epochs = 3 ×
    schedule_epochs] whenever it sets `compute_cap_gpu_s`". `SupArm` refuses otherwise
    (supervised.py:195–205).
14. **Plateau** (pr:1997–2002): "e − e\* ≥ patience **and** e ≥ W_ep + patience …
    **patience = max(8, ceil(0.1 × epoch cap))** (TS 30, AudioMNIST 10, SpeechCommands 8, anchor 20)".
    W_ep = ceil(W/spe) (plan R5, pending user review as §16.4 item 13).
15. **Seeds** (pr:2064–2079, A35): "A sweep run uses seed 0's streams 0–2"; positions are
    "assigned over the full 26-row list before any gate-3 drop, so a drop never renumbers the
    survivors"; "Arm R reuses Arm P's init stream, Arm S inits are independent"; "P ∈ {0, 1, 2},
    S ∈ {0, …, 4}. No seed is ever re-rolled". R3 (plan:50–55): "Grid cells use the pre-G3
    26-row byte-order positions (0–25)".
16. **Arm R** (04:185–193): "Random-init encoder (3 init seeds) → identical frozen-probe
    protocol … evaluated in eval mode at init … **The anchor has no Arm R.**" Its ids are synthetic
    (05:1103): "`rand` floors get synthetic ids `p7-{ds}-{bb}-rand-s{k}`".
17. **Micro-batch** (pr:1968, A21): "OOM fallback: gradient accumulation … micro-batches of 128
    (or 64) … The micro-batch is a per-(cell, arm) value fixed at G3 from P1's timing pass, used
    for the cell's sweep and all its seeds, logged, and never changed mid-run." The rule is frozen
    and its values are instantiated in amendment 1 (pr:1955). Envelope (pr:2239–2240): "measured peak allocated
    memory ≤ 3.3 GiB at the micro-batch fixed at G3".
18. **Throughput** (06:516–518): "the trainer reports a rolling img/s; if it falls below 60% of
    the pilot-measured rate for that cell shape for > 30 min, an `events.jsonl` alert fires".
    (05:1035–1039): "06's 60% alert is a logged alert only. A run whose mean throughput is < 75%
    of the pilot rate stops the queue at the next run boundary. The investigation may fix the
    environment (thermal, background load), never the protocol."
19. **Ladder item 3** (05:1052–1054): "Drop fixed-horizon sensitivity re-reads: seed 0 then stops
    at its plateau like seeds 1–2. This saves seed 0's continuation (≈ 5–8 GPU-h …)".
20. **Failed runs** (pr:2098–2102, A09): "An environmental cause is re-executed under the same seed
    and config, keeping `.failed.{n}`; a code cause goes through the mid-grid fix rule". A08
    (pr:2093–2097): "The preflight accepts a new `code_commit` only for a run config that carries
    the amendment number".
21. **Parked for Phase 3**: the seed-0-only probe entry point (02:544–548); `cap_residual_s` (99 §7
    item 15; Phase-2 digest 02:216: "log cap_residual_s = G_e − cap_S"); "the A10 throughput stop,
    `depends_on` tokens such as `lr:{cell}:{arm}`" (queue.py:62–63); "seed-0 fixed-horizon
    continuation is Phase 3 (R1)" (loop.py:397–398); "Arm R (rand) is Phase 3 (R1)" (run.py:587).

## 2. Existing code (exact) and what must change

| Where | As built | Grid change |
|---|---|---|
| plan.py:56–58 `RUN_ID_RE` | `^(p[0-7])-([a-z0-9]+)-(b[123])-(jepa\|sup\|rand)-s([0-4])(?:-(lrA\|lrB\|lrC\|mulo\|muhi\|shape))?$` | Add an optional `(?:-mb(128\|64))?` as group 7, legal for p1 only (G-14). queue.py:275 and preflight.py:388 use only `fullmatch`, so they are unaffected |
| plan.py:61–87 `RunId(phase, dataset, backbone, arm, seed, suffix=None)` | `__post_init__` round-trips and compares the 6 groups | Add `micro_batch: int \| None = None` last; compare 7 groups; `__str__` appends `-mb{n}`; `parse_run_id` (:90–97) unpacks 7 |
| plan.py:158–177 `seed_cell_int(run, rows) -> int` | p2–p7 → position in `GRID_CELLS_PRE_G3`; raises otherwise | Map a swapped-in dataset to its slot (G-1); `mb` ids key like their base id |
| resolve.py:66 `_KIND_SUFFIXES` | `sweep: (lrA, lrB, lrC)`; `final`/`anchor` → unsuffixed | none |
| resolve.py:79–95 `RunMeta.kind` | `Literal[timing, smoke, shape, s_pilot, sweep, final, anchor]` | none (Arm R has no config; G-12) |
| resolve.py:169–178 `HorizonCfg(schedule_epochs, max_epochs, max_steps, plateau_stop, hfix)` | all fields required | none: grid needs fit these 5 fields |
| resolve.py:202–203 `lr: float`, `compute_cap_gpu_s: float \| None` | P1 configs carry `lr: 0.001` | `lr: float \| None`. The type changes; no P1 byte does (G-11) |
| resolve.py:371–415 `_check` | id/kind/suffix, p1 kinds, cell_int, mu_cell, gain, micro-batch divides batch | Add grid-kind horizon checks (§5 T3) and the mb-id ↔ `trainer.micro_batch` check |
| stopping.py:41 `patience_for`, :51–106 `PlateauStopper`, :108 `hard_ceiling_epochs`, :113 `compute_cap_stop`, :125 `s_stop_reason` | P1/Arm S rules | Add `p_sweep_epochs`, `s_sweep_truncated`, `plateau_decision_epoch`, `cap_s` (§5 T1) |
| optim.py:68–98 `warmup_steps`, `warmup_epochs`, `lr_at` | full-cap cosine; η_min bitwise base/100 | none: a sweep passes `schedule_epochs = cap` |
| loop.py:397–398 | `if h.hfix: raise NotImplementedError(...)` | Replace with the hfix mode (G-6/G-7) |
| loop.py:416–420 | stopper `patience_for(self.sched)`, `warmup_epochs(spe, self.sched)` | none: S's schedule = cap_P, so its patience is P's |
| loop.py:652–661 `_epoch` | always `arm.validate`; non-finite → diverged; `stopper.update` → `best_weights` | sweep: validate only at the stopping epoch, never update the stopper; hfix after e_p: validate, never update |
| loop.py:689–694 | stop reason → `stop_epoch, plateau_fired = e, reason == "plateau"` | hfix: at e_p set `plateau_fired = True`, keep `stop_epoch = None`, force a checkpoint `["plateau"]` |
| loop.py:699–714 `_stop_reason` | plateau → compute_cap (S) → max_steps → epoch horizon | skip the plateau once `hfix and plateau_fired`; S sweep: `s_sweep_truncated` replaces `compute_cap_stop` |
| loop.py:808–864 `_stop` | primary = best, else init (diverged), else final; roles final + primary | hfix: also `hfix.pt` = final weights and role `hfix`; sweep: primary = final |
| loop.py:241–260 `RunOutcome` | 8 fields → `train_summary.json` via `asdict` (run.py:1135) | Add defaulted fields `plateau_epoch`, `primary_stopped_by`, `primary_gpu_s`, `hfix_path` (additive keys; analysis/p1 reads only 5 named keys) |
| checkpoint.py:56 `SCHEMA_VERSION = 1`, :61 `PAYLOAD_KEYS`, :84 `_SUBKEYS` | exact key sets; a new subkey → CheckpointCorrupt (exit 6) | **none** (G-6) |
| jepa.py:200–202 | `torch.manual_seed(init_seed(cell, JEPA, seed))`, encoder then predictor, on the CPU | none; Arm R rebuilds the encoder the same way |
| supervised.py:195–205 `_check_config` | cap ⇒ `max_epochs == 3 × schedule_epochs` | none; :305–318 `sup_summary_fields` gains `cap_residual_s` |
| run.py:587 `TRAINABLE_ARMS = ("jepa", "sup")` | rand → exit 2 | **unchanged** (G-12) |
| run.py:943–980 `train_arm` | Arm S adds `sup_summary_fields` | Arm P adds `jepa_summary_fields`; passes the throughput reference |
| mediators/snapshots.py:52 `ROLES` | `(init, quarter, every5, primary, final)`, validated at :180–181 | add `hfix` (not in the frozen set: checked with `frozen_paths()`) |
| analysis/p1.py:187–199 `RATE_COLUMNS`, :533 `choose_micro_batch`, :178 `MICRO_BATCHES` | epoch_s, per_step_s (shape only); no img/s | the throughput reference comes from the pilots' `train_log.csv` (G-13) |
| p1.py:368–434 `_write_set` | two phases (p1a/p1b), refuses stale `p1-*.yaml` | N phases; a `p1mb` retry set (G-14) |
| budget.py:47–61 `CATEGORIES` | row1/2/3 + reserve/* | `tuning` + grid categories (digest D) |

## 3. Conflicts between sources, and resolutions

```mermaid
flowchart LR
  PS["P sweep<br/>seed 0, lrA..C<br/>ceil(cap/4) ep"] --> SEL1["select P lr<br/>probe seed 0"]
  SEL1 --> PF["P finals s0..s2<br/>(s0: hfix to cap)"]
  PF --> CAP["cap_S = mean of 3<br/>GPU-s at primary stop"]
  CAP --> SS["S sweep<br/>seed 0, lrA..C<br/>first ≥ cap_S/4"]
  SS --> SEL2["select S lr<br/>own head val top-1"]
  SEL2 --> SF["S finals s0..s4<br/>nearest cap_S"]
  PF -.-> R["Arm R k=0..2<br/>(init only, eval job)"]
```

- **C-1, how cap_S is computed.** 05:978–980: "cap = mean over seeds of (pretrain GPU-seconds +
  probe GPU-seconds) … The cell's `sup` configs are then generated with `compute_cap_gpu_s` set".
  The prereg uses the GPU-s *at the plateau decision* (pr:2005–2006, 2024–2026) and a derived layer
  (pr:2083–2089). **Prereg wins:** seed 0 contributes GPU-s at e_p; no frozen config is regenerated.
- **C-2, the S truncation rule.** 02:508 says "Arm S: 25% of cap_S GPU-seconds"; pr:2037 says "the
  first epoch boundary ≥ 25%". **Prereg wins**, and it differs from the finals' "nearest" rule
  (pr:2029–2030); do not unify. At 30 GPU-s/epoch and cap 1000: sweep stops at epoch 9 (270),
  final at 33 (990), both computed.
- **C-3, the P truncation epoch.** 02:508 says "Arm P: 25% of the epoch cap", while pr:2037 says
  "ceil(cap/4) epochs". The two are equal when the cap divides by 4 (300→75, 100→25, 80→20,
  200→50). They differ for tabular caps: cap 53 → 14 epochs (26.4%). **ceil wins.**
- **C-4, ordering.** 05:880–890 runs every cell's P sweep first; the prereg order is per cell.
  Compatible: each cell keeps its order and the queue interleaves cells (D owns `depends_on`).
- **C-5, two throughput rules.** 06's 60%-for-30-min alert and 05's 75%-run-mean queue halt are
  distinct; **keep both**. The 75% rule is 05-only (engineering).
- **C-6, continuation cost.** 05:1053 "≈ 5–8 GPU-h" saved vs 02:267–269 "0 GPU-h" of reserve: both
  true, since rows are projected at the cap; dropping it saves matrix hours, not reserve hours.
- **C-7, which column the seed key reads.** cells.csv has both a `dataset` column and a `cell_id`
  column (05:152–154). Run ids name the trained dataset (05:106, 113). `seed_cell_int` keys on
  `run.cell_id = {dataset}__{backbone}`. These coincide only while no swap happens → G-1.
- **C-8, what pr:2083 leaves frozen.** pr:2083 freezes "every field except `lr` and
  `compute_cap_gpu_s`", but a sweep point's LR and the anchor's 1e-3 (p1.py:85; pr:1966) are known
  at G3 → G-4.

## 4. Gaps

**G-1. Seed cell integer of a swapped-in dataset** `[frozen-reading → user]`
- *Question.* G3 may train `sc35b`/`sc35c`/`sc11` in the SC slot (§11) or a tabular alternate
  (§12.2). Which position does `sc35b__b1` take? Today the code raises.
- *Options.* (a) **Slot-keyed.** The variant inherits the replaced slot's position (`sc35b__b1` →
  23, the position of `sc35__b1`). cells.csv keeps the slot's `cell_id` and records the trained
  slug in `dataset`. (b) Re-sort the post-swap 26 ids. An alternate such as `higgs` would then
  renumber survivors; in the SC case the positions happen not to move.
- *Ruling.* (a). `seed_cell_int` takes the slot map from G3's `results/cells.csv` (columns
  `cell_id`, `dataset`, `backbone`). Before G3 it falls back to `GRID_CELLS_PRE_G3`. The run id and
  `mu_cell` keep the trained slug (`p4-sc35b-b1-jepa-s0`, `mu_cell` = `sc35b__b1`, which is a
  predictions row).
- *Why.* A35's stated intent is "a drop never renumbers the survivors". (b) can renumber them, and
  a swap is a drop plus an add.
- *Cost if wrong.* Before any grid run, the cost is regenerating configs. After a run, the run's
  seed key no longer matches the audit table. The statistics are unaffected, since every integer
  gives independent streams.

**G-2. Seed 0 diverges, with no H_fix checkpoint** `[frozen-reading → user]`
- *Question.* A32 covers the primary only. Suppose seed 0 diverges *after* e_p, during the
  continuation, or *before* e_p, so that it never continues. What is the H_fix row?
- *Options.* (a) There is no `hfix.pt`. The H_fix row is recorded with `stopped_by=diverged` and
  NaN metrics, and that cell's Δ_fix is missing, which is reported. (b) Probe the last finite
  checkpoint as "H_fix". (c) Use the step-0 weights.
- *Ruling.* (a). The primary is unaffected, because the frozen `best_weights` are still the e\*
  weights, and that is exactly what `_stop`'s diverged branch writes (loop.py:821–828, 847).
- *Why.* H_fix is defined as "the epoch cap". A checkpoint at another epoch is a different
  sensitivity quantity. The row is a point estimate (pr:2007), so a missing cell costs no CI.
- *Cost if wrong.* Δ_fix is missing for up to 26 checkpoints. It is a sensitivity row only, so
  no hypothesis changes.

**G-3. cap_S when a P seed's primary stop is not a plateau** `[frozen-reading → user]`
- *Question.* pr:2024 says "GPU-seconds at the plateau stop". What does a seed that reaches the cap
  without plateauing, or that diverges, contribute?
- *Ruling.* Its GPU-s at its **primary stop decision**: e_p if the plateau fired, the cap epoch if
  `epoch_cap`, and the divergence epoch if `diverged`. That is `primary_gpu_s` in the summary
  (G-7). The mean is still over 3 seeds (A32: "the cell keeps its seed count").
- *Why.* This is the compute that produced the primary, which is the intent of
  "pretrain compute matched". For seeds 1–2 it equals `RunOutcome.gpu_s` exactly.
- *Cost if wrong.* One cell's cap_S, and so its Arm S runs, must be recomputed before the S
  sweep starts. That is cheap only if it is caught before then.

**G-4. Known-at-G3 LRs in the frozen layer** `[frozen-reading → user]`, low stakes
- *Question.* Does a sweep point's `lr` (lrA/B/C) and the anchor's 1e-3 go in `configs/runs/`, or
  in a derived file (pr:2083 says "every field except `lr`")?
- *Ruling.* In the frozen layer. Derived files hold only the values that appear mid-grid: the
  finals' winning `lr`, and `compute_cap_gpu_s` for S sweeps and S finals.
- *Why.* A05's own reason is that "the two values exist only mid-grid". A G3-known value placed
  in a ledger-hashed side file is weaker evidence than the G3 manifest.
- *Cost if wrong.* About 78 more derived files, written at G3. No numeric effect.

**G-5. An OOM mid-grid at the G3 micro-batch** `[frozen-reading → user]` (tied to §16.4 item 4)
- *Question.* ED says "Fallback at any OOM: b128" (pr:2951). pr:1968 says the micro-batch is fixed
  at G3, "used for the cell's sweep and all its seeds … never changed mid-run". What happens if a
  grid run OOMs at its micro-batch?
- *Options.* (a) Treat it as environmental under A09: re-execute with the same config, keeping
  `.failed.{n}`. If the OOM recurs, an amendment lowers that (cell, arm)'s micro-batch and
  re-executes the **whole** (cell, arm) set, sweep included, from step 0. (b) Lower the
  micro-batch for the failing seed only.
- *Ruling.* (a). The generator gains `--micro-batch-override CELL:ARM:N`, which is used only with
  an amendment number. Under A08, the config "carries the amendment number", and that needs a
  config field. This is digest D's, and the field must be optional so P1 bytes are unchanged.
- *Why.* (b) breaks "used for … all its seeds". A21 makes accumulation mathematically exact, but
  not bitwise, so seeds at different micro-batches are not one protocol.
- *Cost if wrong.* One (cell, arm) is re-run: at most 3 P runs plus their sweep, or 5 S runs plus
  theirs. Projected peaks are ≤ 1.82 GiB against 3.3 GiB (ledger final M4), so this is unlikely.

**G-6. hfix state across resume, with no schema change** `[engineering]`
- *Question.* The continuation must survive crashes and stay bitwise. Where does its state live?
- *Options.* (a) No schema change. `plateau_fired = True` with `stop_epoch = None` means
  "continuing"; e_p = `plateau_decision_epoch(best_epoch, W_ep, p)` = max(e\*+p, W_ep+p);
  `primary_gpu_s` = `gpu_s_cum` of the `train_log.csv` row at e_p, which floats round-trip
  exactly through repr (utils/log.py:238). (b) Add `primary.{plateau_epoch, plateau_gpu_s}`
  subkeys.
- *Ruling.* (a), plus a forced checkpoint at e_p with reason `"plateau"`. That makes the decision
  durable immediately. A crash before that checkpoint replays the epochs and re-decides at the
  same e_p, deterministically. Freeze the stopper after e_p, so `best_epoch` and `best_weights`
  stay at e\*. `ckpt/best.pt` then keeps e\* (R8).
- *Why.* Under (b), a P1 run still in flight when Phase 3 merges would become CheckpointCorrupt
  (exit 6) on resume. The `_SUBKEYS` sets are exact (checkpoint.py:84), and the precedent of
  adding a key without a version bump assumed no checkpoints existed. The formula is exact:
  0 mismatches in 2,000 random stopper trials (computed). The log row at e_p is always present
  after a checkpoint taken at or past e_p, because R9 truncates the log back to the checkpoint.
- *Cost if wrong.* Choosing (b) later is a schema migration.

**G-7. What the hfix outputs mean** `[engineering]` (consumed by digests A and B)
- *Ruling.*
  - `stopped_by` is how the run *ended*: `epoch_cap`, or `diverged`.
  - New summary fields: `plateau_epoch` (e_p or None), `primary_stopped_by` (`plateau`, or
    `epoch_cap` if the plateau never fired, or `diverged`), `primary_gpu_s`, and
    `hfix_path = "hfix.pt"` (None if diverged).
  - `primary.pt` holds the e\* weights; `hfix.pt` holds the final weights at the cap.
  - Snapshots. At e_p the loop writes role `final` at step e_p·spe, as a copy if a cadence record
    exists there. At the end it writes `hfix` at cap·spe and `primary` at e\*·spe. So `final`
    means "the primary's stop decision" for every P seed.
  - Non-hfix P runs get the same fields, with `primary_* = stopped_by / gpu_s` and
    `hfix_path = None`.
  - If e_p equals the cap, both happen at that epoch: `primary_stopped_by = plateau` and
    `stopped_by = epoch_cap`.
- *Why.* The stop event stays truthful under R11. Seed 0's primary row then reads exactly like
  seeds 1–2's, because B maps results.csv col 18 from `primary_stopped_by` and col 13b from
  `checkpoint`. cap_S reads `primary_gpu_s` (G-3).
- *Cost if wrong.* A renamed key in B's reader.

**G-8. Sweep mode in the loop** `[engineering]`
- *Ruling.* Use `kind == "sweep"`. The resolver also checks `plateau_stop: false`, `hfix: false`
  and `seed: 0`.
  1. Compute the stop reason *before* validating. Validate only when the reason is not None.
     Other epochs log `val_metric` as empty, and that is never treated as divergence. Training-step
     divergence is still caught every step (loop.py:634).
  2. Never call `stopper.update`, so `best_weights` stays None and `primary.pt` = the truncation
     weights (loop.py:828).
  3. P: `max_epochs = p_sweep_epochs(cap)` with `schedule_epochs = cap`, so the run stops as
     `epoch_cap` at truncation.
  4. S: the derived file carries `compute_cap_gpu_s = cap_S`, the same number as the finals, and
     `s_sweep_truncated(gpu_s, cap)` (cum ≥ cap/4, exact in binary) ends the run as
     `compute_cap`. The ceiling `3 × cap_P` still applies.
  5. Mediators stay on for P, because the arm layer is owned (resolve.py:63) and they cost about
     3% of a run.
- *Why.* (1) is 02:512 literally for S. For P, the JEPA validation loss is unused, and skipping
  it applies the same rule to both arms. (2) is the "value at truncation" rule. A free audit
  follows: the winning sweep and seed 0's final share every stream and the schedule, so their
  first ceil(cap/4) `train_loss` rows should be bitwise equal. Check this, but do not gate on it.
- *Cost if wrong.* None to the science: plateau is off and the truncation value counts.

**G-9. The point labels** `[engineering]`
- *Ruling.* `lrA = 3e-4`, `lrB = 1e-3`, `lrC = 3e-3`, in ascending order of the pin. The 2-point
  grid uses lrA and lrB only. A sweep config's `run.suffix` must match its `lr`, and the
  resolver checks this.
- *Why.* 05:127 says only "point A of 3". Ascending order makes "ties to the lower LR" equal to
  "ties to the earlier letter". *Cost if wrong:* a rename before G3.

**G-10. The selection rule and its auditable record** `[engineering]`
- *Ruling.* Implement `runner/sweep.py: select_lr(points, grid) -> SweepDecision`.
  - Each point carries `(run_id, lr, stopped_by, val_correct, n_val)`.
  - A point is eligible iff `stopped_by ≠ diverged` and its truncation features are finite.
  - The P value is `max over the 3 probe LRs of val_correct`, at probe seed 0 with
    `probe_rngs(cell, JEPA, 0, 0)`.
  - The S value is the integer count behind `val_metric = k/n` at truncation.
  - Compare integer counts. Ties go to the lower LR. If no point is eligible, the result is
    `grid[0]` with `rule = "all_diverged"`, plus an event and a ledger line.
  - The record is `results/sweeps/{cell}__{arm}.json`, holding the grid, the points, the per-probe-LR
    counts, the winner, the rule, and the derived files written with their sha256.
- *Why.* Integer counts make ties exact. k/n is a monotone, injective map for a fixed n, so it
  gives the same order, but counts are what the audit can re-derive.
- *Cost if wrong.* A record format change; the winner is unchanged.

**G-11. Config typing without new keys** `[engineering]` (D owns derived loading)
- *Ruling.*
  - `RunConfig.lr: float | None`. Grid finals carry `lr: null` (and S carries
    `compute_cap_gpu_s: null`), and `runner.run` merges `configs/derived/{run_id}.json`.
  - `JepaArm` and `SupArm` refuse a `None` lr.
  - Identity `config_hash` = the hash of the frozen bytes, combined with the derived bytes when
    a derived file exists. P1 values are unchanged.
  - New `_check` rules for `final`, `sweep` and `anchor`:
    - **P final:** schedule = max = cap, plateau on, hfix ⇔ seed 0.
    - **S final:** schedule = cap_P, max = 3 × cap_P, plateau on, hfix off.
    - **P sweep:** schedule = cap, max = ceil(cap/4), plateau off, hfix off.
    - **S sweep:** schedule = cap_P, max = 3 × cap_P, plateau off, hfix off.
    - **Anchor:** phase p6, jepa, cap 200, hfix ⇔ seed 0, lr 1e-3.
    - **p1:** hfix false.
- *Why.* There are no new keys (finding 2). The checks make an illegal grid config impossible
  to commit.
- *Cost if wrong.* A late config field means regenerating P1 → a new MANIFEST-p1.

**G-12. Arm R is not a run** `[engineering]` (A executes)
- *Ruling.*
  - There is no config, no run dir and no queue train row, and `TRAINABLE_ARMS` is unchanged.
  - The evaluation job builds `build_encoder(load_recipe(bb), spec)` on the CPU under
    `torch.manual_seed(init_seed(c, Arm.RAND, k))`, for k ∈ {0, 1, 2}, with c the grid position
    (G-1).
  - It then asserts bitwise equality with the `encoder` module of `runs/p{n}-{ds}-{bb}-jepa-s{k}/init.pt`
    when that file exists.
  - The rows carry the synthetic id `p7-{ds}-{bb}-rand-s{k}`, which parses under `RUN_ID_RE`, and
    stopped_by is mapped by B.
  - Probes key on `Arm.RAND` (probe stream arm id 2).
  - There is no anchor Arm R, so 24 cells × 3 = 72 checkpoints (pr:1741).
- *Why.* "Near-free" (05:108), with nothing to checkpoint or resume. The encoder is built before
  the predictor (jepa.py:200–202), so the bits match.
- *Cost if wrong.* A train-less kind in `runner.run`, about 1 day.

**G-13. Throughput guard: the reference rate, its unit, and where it lives** `[engineering]`
- *Ruling.*
  - **Reference.** `ref_img_per_s(dataset, backbone, arm, micro_batch)` = the median `img_per_s` of
    the pilot's `train_log.csv` over epochs ≥ 6 (R13) for timing runs, or the single row for shape
    runs. It is the same unit the trainer logs (n_img / t_train, loop.py:661). The table is written
    at G3 to `results/throughput_ref.csv`, a G3 artifact, and SC variants use the `sc35` row.
  - **60% alert.** `ThroughputGuard` in the loop fires `throughput_alert` {epoch, ratio,
    window_s, ref} once per episode, when the trailing run of consecutive epochs below
    0.6·ref has Σ`epoch_wall_s` > 1800. Its state is process-local, because it is an alert only.
  - **75% stop.** After exit 0, the queue computes the run mean = epochs × spe × 256 / Σ`t_train_s`.
    If it is below 0.75·ref, the queue halts before the next launch with cause `throughput`.
  - **The D question.** Compare against the **raw** pilot rate, as 05 states it. If D < 0.85 at G3,
    the margin is under 10%, and the user rules whether to use ref × D.
  - No guard runs on P1 or on CPU runs.
- *Why.* `epoch_s` in the rates file mixes validation, snapshot and checkpoint time, which varies
  with the horizon. Training-only img/s is comparable across horizons, and short runs are not
  penalised.
- *Cost if wrong.* Spurious halts, at worst one per run, or a missed slowdown.

**G-14. P1 micro-batch fallback as a generator option** `[engineering]` (Phase-2 review item 12)
- *Ruling.*
  - Use the `-mb128`/`-mb64` id group (p1 only). An `mb` id inherits its base id's kind, seed key
    and horizon, and `_check` requires `trainer.micro_batch` to equal the id's value, or 256 for
    an unsuffixed p1 id.
  - `gen_configs --phase p1mb --retry RUN_ID:128` writes a committed retry list
    `configs/p1-mb-retries.json` plus the retry configs, a `queues/p1mb.csv`, and the new
    manifest lines. Existing lines and bytes are unchanged.
  - `_write_set` generalises from "the other phase" to "all other phases".
  - `p1_rates` already keys on micro_batch (analysis/p1.py:186), and `choose_micro_batch` reads it.
- *Why.* It turns the documented ~1 h manual procedure (99 §7 item 33 M4) into a refusal-safe
  command. The failed 256 attempt has no `train_summary.json` (exit 5), so it never feeds the
  rates.
- *Cost if wrong.* About 1 h of manual work per OOM, as today.

**G-15. Ladder item 3 (drop the continuation)** `[engineering]`
- *Ruling.* Activating it is an amendment (A07). The generator re-emits the later phases'
  seed-0 P configs with `hfix: false`, and the amendment lists the new hashes. Runs already
  started keep their config, because nothing changes mid-run. *Cost if wrong:* none.

**G-16. Budget categories** `[engineering]` (D owns budget.py and the queue)
- *Ruling.* Add `tuning` (05:974) for sweeps, plus per-phase grid categories. Selection and
  derived-file writing are CPU-side, so `reserve/*` is not needed for them.

## 5. File map and task breakdown

```mermaid
stateDiagram-v2
  [*] --> Training: fresh / resume (stop_epoch None, plateau_fired False)
  Training --> Training: epoch, stopper.update
  Training --> Continuing: hfix and should_stop(e_p) / forced ckpt "plateau"
  Training --> Stopped: plateau / epoch_cap / diverged (non-hfix)
  Continuing --> Continuing: epoch, validate, no update
  Continuing --> Stopped: e = cap (epoch_cap) or diverged
  Stopped --> [*]: primary.pt = e* weights, hfix.pt = cap weights (hfix only)
```

| Task | Files | Produces | Consumes | Depends on |
|---|---|---|---|---|
| T1 | `train/stopping.py` | `p_sweep_epochs(cap)->int` = ceil(cap/4); `s_sweep_truncated(cum, cap)->bool` = cum ≥ cap/4; `plateau_decision_epoch(best, w_ep, p)->int`; `cap_s(xs: Sequence[float])->float` = `statistics.fmean`, exactly 3 finite values | — | — |
| T2 | `runner/plan.py` | `RUN_ID_RE` with the `mb` group; `RunId.micro_batch`; `seed_cell_int(run, rows, *, cells=None)` with a slot map | `results/cells.csv` (D) | G-1 ruling |
| T3 | `runner/resolve.py` | `lr: float \| None`; grid-kind `_check` rules (G-11); mb check | T1, T2 | T2 |
| T4 | `train/loop.py` | sweep mode (G-8); hfix mode (G-6/7); `RunOutcome` += 4 defaulted fields; `ThroughputGuard`; `run_training(..., throughput_ref: float \| None = None)` | T1, T6's role | T1, T6 |
| T5 | `train/jepa.py`, `train/supervised.py` | `jepa_summary_fields(outcome, cfg)`; `cap_residual_s` = gpu_s − cap (S, capped runs); both refuse `lr is None` | T4 | T4 |
| T6 | `mediators/snapshots.py` | `ROLES += ("hfix",)` | — | — |
| T7 | `runner/run.py` | summary extras for P; throughput ref lookup; derived merge hook (D) | T4, T5, T9 | T4 |
| T8 | `runner/sweep.py` (new) | `SweepPoint`, `SweepDecision`, `select_lr(points, grid)`, `write_sweep_record(...)`, the call to D's `write_derived(run_id, lr=..., compute_cap_gpu_s=...)` | A's `sweep_probe_counts(run_dir)` | T1, A, D |
| T9 | `runner/throughput.py` (new) | `ref_table(runs_root)->dict`, `run_mean_img_per_s(run_dir)`, `throughput_verdict(run_dir, ref)->(ratio, halt)` | P1 run dirs | — |
| T10 | `runner/p1.py`, `tools/gen_configs.py` | the `p1mb` phase, N-phase `_write_set`, `--retry` | T2, T3 | T2, T3 |
| T11 | tests (§6) | — | all | each task |

Order: T1, T2, T6 and T9 run in parallel. T3 follows T2; T4 follows T1 and T6; then T5, T7 and T10.
T8 waits for digests A and D.

**Cross-digest interfaces**

- **→ A (eval):**
  - `sweep_probe_counts(run_dir) -> dict[float, int]`: the seed-0-only `fit` × 3 probe LRs on
    `primary.pt`'s `encoder`, val split only, with n_val.
  - The H_fix probe reads `hfix.pt`.
  - Arm R's encoder rule and bitwise assertion (G-12).
  - The S head's raw test accuracy (05:889) is A's.
- **→ B (results):**
  - Col 18 for P primaries comes from `primary_stopped_by`. The S-pilot `hard_ceiling` maps to
    `epoch_cap` (ledger :149).
  - Arm R's `stopped_by` and `epochs_trained` are null/0.
  - Col 13b `checkpoint` is `primary|hfix`, and the snapshot roles are `final` (decision) and
    `hfix` (cap).
  - G-2's NaN H_fix row.
- **→ D (generation, queue, budget, preflight):**
  - `configs/derived/` writer + ledger sha.
  - The `lr: null` frozen configs, and the Identity hash over both layers.
  - `results/cells.csv` with a slot `dataset` column (G-1).
  - `cell_budgets.csv` from `cap_s`.
  - `depends_on` tokens `lr:{cell}:{arm}` and `cap:{cell}`, the queue's 75% halt (T9 API), and the
    `tuning` category.
  - An optional amendment field (A08) and the override flag (G-5).
  - The seed-0 configs under ladder item 3 (G-15).

## 6. Test cases (exact expected values; synthetic or CPU)

Values marked **(c)** come from running the repo's functions (`scratchpad/phase3-prep/C/values.py`,
`proposed.py`). The others follow from them by hand.

1. **Horizon table per slot (c).** `warmup_steps`, `warmup_epochs`, `patience_for` and
   `p_sweep_epochs` at batch 256:

   | slot | spe | cap | W | W_ep | p | floor W_ep+p | P-sweep epochs | S = spe·cap |
   |---|---|---|---|---|---|---|---|---|
   | forda | 12 | 300 | 180 | 15 | 30 | 45 | 75 | 3,600 |
   | elecdev | 31 | 300 | 465 | 15 | 30 | 45 | 75 | 9,300 |
   | pendigits | 26 | 300 | 390 | 15 | 30 | 45 | 75 | 7,800 |
   | sc35 | 331 | 80 | 1,324 | 4 | 8 | 12 | 20 | 26,480 |
   | audiomnist | 78 | 100 | 390 | 5 | 10 | 15 | 25 | 7,800 |
   | cifar100 (anchor) | 175 | 200 | 1,750 | 10 | 20 | 30 | — (no sweep) | 35,000 |
   | adult/helena/jannis @ cap 50 | 137/183/235 | 50 | 411/549/705 | 3 | 8 | 11 | 13 | — |
   | same @ cap 120 | | 120 | 822/1,098/1,410 | 6 | 12 | 18 | 30 | — |

   The S horizon of each cell has schedule = cap_P and max = 3·cap_P: 900 for TS, 240 for SC,
   300 for AudioMNIST and 3·cap_tab for tabular. Its patience and floor equal P's.
   `p_sweep_epochs(53) = 14` (c).
2. **The schedule is the full-cap one (c).** A forda P sweep at lrB has its last truncation step
   at k = 899, with `lr_at(899, 1e-3, 12, 300) = 0.0008959036724044783`. A ceil(cap/4)-length
   schedule would give η_min there instead. Also `lr_at(3600, b, 12, 300) == b/100` for b ∈ grid (c).
3. **Seeds (c).** `init_seed(0, JEPA, 0) = init_seed(0, RAND, 0) = 6633850421888776520`;
   `init_seed(0, SUP, 0) = 3231103107907065004`. RAND equals JEPA, and SUP differs, for cells
   {0, 6, 7, 25} × seeds {0, 1, 2}. Grid positions: adult__b1 0, audiomnist__b1 3, cifar100__b1 6,
   cifar100__b3 7, elecdev__b1 8, forda__b1 11, helena__b1 14, jannis__b3 19, pendigits__b2 21,
   sc35__b3 25. A sweep id `p2-forda-b1-jepa-s0-lrB` has `seed_cell_int` 11 with seed 0, the same
   key as `p2-forda-b1-jepa-s0`.
4. **G-1.** `seed_cell_int(p4-sc35b-b1-jepa-s0)` = 23 under the slot map and raises without it.
   `p4-sc35b-b1-…` with no cells.csv → ValueError (today's behaviour, kept before G3).
5. **The plateau-decision epoch (c).**
   - `plateau_decision_epoch(3, 15, 30) = 45`, `(50, 15, 30) = 80`, `(271, 15, 30) = 301`.
     301 is greater than cap 300, so the plateau never fires and `primary_stopped_by = epoch_cap`.
   - `(2, 4, 8) = 12` and `(40, 10, 20) = 60`.
   - The 2,000-trial cross-check against `PlateauStopper` gave 0 mismatches.
6. **Strictness (c).** The S stopper (mode max, p 8, W_ep 3) gets 0.5 at epoch 1 (improved), 0.5005
   at epoch 2 (*not* improved: 0.5 × 1.001 is not exceeded), and 0.5006 at epoch 3 (improved,
   best_epoch 3).
7. **hfix loop, fake arm.** Synthetic, spe = 4, cap 50 → W 12, W_ep 3, p 8 (c). The val sequence is
   1 − 0.1e for e ≤ 5, then 0.5 (c: the stopper fires at 13 with best_epoch 5).
   - Expect a forced checkpoint `["plateau"]` at epoch 13, `plateau_fired` True and `stop_epoch`
     None in it, and 50 train_log rows.
   - Expect `best_epoch` = 5 in every row ≥ 5, with `improved` False after 13. This holds even
     when the scripted value improves to 0.1 at epoch 20.
   - Expect `stopped_by` = `epoch_cap`, `primary_stopped_by` = `plateau`, `plateau_epoch` = 13, and
     `primary_gpu_s` = row 13's `gpu_s_cum`.
   - Expect `primary.pt` = epoch-5 weights and `hfix.pt` = epoch-50 weights, with roles `final` at
     step 52, `primary` at step 20 and `hfix` at step 200.
   - **Two-process resume (slow).** Kill at epoch 30, then resume. Expect `primary.pt`, `hfix.pt`,
     the train_log rows and the summary to be bitwise or repr-equal to an uninterrupted run. Kill
     between row 13 and its checkpoint: expect the same, with the decision re-made at 13.
   - **Divergence at 20.** Expect `stopped_by` diverged, `primary.pt` = epoch-5 weights, no
     `hfix.pt`, and `hfix_path` None.
8. **The P sweep, fake arm.** cap 50 → `max_epochs` 13, `schedule_epochs` 50. Expect
   `validate` to be called once (epoch 13), `stopped_by` `epoch_cap`, `best_epoch` None,
   `primary.pt` = epoch-13 weights, and `val_metric` empty in rows 1–12.
9. **The S sweep and the final (c, rule level).** The meter is faked at 30.0 GPU-s per epoch
   (in-process, as ledger T10 c3).
   - With cap_S 1000, the sweep stops at epoch 9 (270) as `compute_cap` and validates once.
   - With cap_S 960, it stops at 8 (240; the equality counts).
   - The final with cap 1000 stops at epoch 33 (990), with `cap_residual_s` = −10.0.
   - `compute_cap_stop(900.0, 9, 950.0)` is True and `(899.0, 9, 950.0)` is False (c).
10. **cap_S (c).** `cap_s([1200.0, 1100.0, 1300.0]) = 1200.0`, and
    `cap_s([1200.5, 1100.25, 1300.125]) = 1200.2916666666667`. Two values or a NaN →
    ValueError.
11. **Selection (c).** With grid (3e-4, 1e-3, 3e-3):
    - counts {812, 845, 845} → 1e-3, a tie going to the lower LR;
    - {812, 845, diverged 900} → 1e-3, because the ineligible point is ignored however high it is;
    - all diverged → 3e-4 with `all_diverged`;
    - the 2-point grid {850, 845} → 3e-4.
    - A P value of `max([800, 812, 790]) = 812` over the probe LRs.
12. **Throughput (c).**
    - With ref 1000 and 600 s epochs, img/s [550, 550, 550, 550] → an alert at epoch 4. The span
      reaches 2,400 > 1,800 there; it was 1,800 at epoch 3, which is not greater.
    - [700, 550, 590, 580, 610] → no alert.
    - Run mean: 2 epochs × 12 × 256 / (4.0 + 5.0) = 682.67 img/s → ratio 0.6827 < 0.75 → halt.
13. **The grammar (G-14).**
    - `p1-forda-b1-jepa-s0-mb128` → mb 128, suffix None, and `str` round-trips.
    - `p1-forda-b2-sup-s0-shape-mb64` → suffix `shape`, mb 64.
    - Rejected: `p2-forda-b1-jepa-s0-mb128` (p1 only), `-mb256`, and `-mb128-shape` (order).
    - All 51 committed ids parse with `micro_batch` None, and `sha256sum -c MANIFEST-p1` still
      passes after `gen_configs --phase p1a` is re-run into a temp dir.
14. **Arm R (CPU, synthetic spec).** The encoder built under `init_seed(c, RAND, k)` is bitwise equal
    to the `encoder` of a fresh `JepaArm`'s `init.pt` for the same (c, k), and differs for k′ ≠ k.
15. **The resolver.** These are refused: a grid P final with `hfix: true` at seed 1; an S config
    with a cap and `max_epochs ≠ 3·schedule`; a sweep at seed 2; `lrB` with `lr: 3e-4`; an `lr:
    null` config trained without its derived file. Every P1 config still passes `read_run_config`.

## 7. Compute

- **Phase-3 build: 0 GPU-h.** All tests above are CPU-only; the suite already hides CUDA
  (ledger :62). CPU cost: the existing ~2 min slow resume test plus ≈ 2–3 min for the hfix
  two-process variants (estimate), on top of `make check`.
- **Implied P2–P7 (05 planning estimates, not measurements).** At the rule's expected choice
  L0-B (05:850–861): matrix ≈ 175.1 GPU-h, all-in ≈ 201.8 GPU-h, which includes sweeps ≈ 26.7 h
  (2-point, 05:846–848) and continuations 0 h (02:267–269). Headroom ≈ 38 h to 240 and ≈ 98 h to
  the 300 GPU-h budget; P1 + smoke add ≈ 16–18 GPU-h (ledger, Task 16c). Per phase at planning
  rates: P2 TS ≈ 14 h, P3 AudioMNIST ≈ 15.5 h, P4 SC ≈ 45 h (SC-A) / 22.5 h (SC-B), P5 tabular
  ≈ 54 h, P6 anchor ≈ 30 h, P7 eval ≈ 3.6–5 h; validation adds ≈ +28 h (P) and +1.3 h (S).
  Wall-clock ≈ GPU-h (one trainer at a time) plus 900 s idle after a thermal slowdown
  (queue.py:54–55). VRAM: P1 projected peaks ≤ 1.82 GiB vs the 3.3 GiB envelope (ledger final M4).
- **Deltas from these rulings.** Validating sweeps only at truncation: a few GPU-h *below* the
  estimate (unmeasured). Arm R ≈ 0 training (extraction is A's). Throughput guard: 0. Worst case
  G-5: one (cell, arm) re-run, ≤ ~4 GPU-h for a TS cell (estimate).

## Appendix: what I read, and what I did not

**Read.** pr :1950–2045, :2062–2110, :2111–2135, :2236–2246, :2822–2832, greps for A21/A10 (A10
is tabular token order, not throughput) · 02 :209–275, :495–560, :676–700 · 04 :185–200 · 05
:100–160, :186–212, :808–872, :880–895, :940–998, :1033–1056, :1103–1126 · 06 :385–440,
:514–519, :834–842 · 99 :1234–1472 (grep), :1362–1367, :1455–1466 · plan :48–78 · ledger
:1–230 (Ruling lines) · code: plan.py :40–177; resolve.py :63–95, :163–206, :296–345,
:370–415; loop.py :148–161, :241–262, :395–500, :555, :617–772, :808–864; stopping.py
(signatures); optim.py :60–98; seeding.py :60–115; jepa.py :171–230; supervised.py :178–206,
:305–318; run.py :587, :943–980, :1123–1157; checkpoint.py key sets; analysis/p1.py :175–199,
:332–530; p1.py :80–104, :368–440; budget.py :40–70, :171–180; queue.py :55–63; snapshots.py
:1–60, :180, :199–246; linear_probe.py :78–92; `frozen_paths()` output; MANIFEST-p1 check.

**Not read.** `train/data.py` and `models/ema.py` (EMA holding m_end past S taken from the
Phase-2 docs); `eval/features`; `runner/preflight.py` beyond a grep; the rest of
`runner/queue.py`; the tests; pr §12.2 in full (the alternates swap rule is cited via 05).
No GPU, no network, no git; no file written except this digest.
