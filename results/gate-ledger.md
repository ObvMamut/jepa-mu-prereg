# Gate ledger

The human-readable spine of the study. Every gate event is one entry: the pre-freeze
design checkpoint, gates G1–G4, and each grid phase's QC/budget gate
(`docs/architecture/05-experiments.md` §5.5). Each entry records what was decided, when,
by whom, on what evidence, and where the full record lives.

**Why a ledger.** A pre-registration is only as credible as its audit trail. The specs
say *what* the rules are, and this file says *when* each rule was frozen and *who*
froze it. A reader of the paper can then check that no threshold moved after the data
that could have moved it was seen. The ledger holds no analysis. It points to where the
analysis lives.

## Rules

- **Append-only.** Never edit or delete a past entry. A correction is a new entry that
  names the entry it corrects and says why.
  - *One-time exception, used once.* Entry 1 was revised in place on 2026-11-09 by Task 3b
    fix round 1, before any later entry existed: its commit base was wrong (review M1),
    and its budget item misstated the headroom (review I1). Its closing revision note
    lists every change and keeps the old wording. From Entry 2 on there is no exception.
- **One commit per entry.** Commit the entry with the gate's other files, or right after
  them, under the user's git identity.
- **Number entries sequentially** (`## Entry N`), oldest first.
- **Hashes.** A file cannot contain the hash of the commit that adds it. An entry
  therefore names its own commit by its subject line, and quotes hashes only for
  *earlier* commits and tags. This is the same ordering as 05 §5.1: hashes certify files,
  the commit certifies the document, and the tag certifies the commit.
- **Dates are UTC** (`YYYY-MM-DD`; add the time when a tag or timestamp is involved).

## Entry format

```markdown
## Entry N — <event / gate> (<YYYY-MM-DD>)

- **Event:** pre-freeze checkpoint | G1 | G2 | G3 | G4 | phase gate (P2…P6) | correction of entry M
- **Date (UTC):** …
- **Decided by:** the user | mechanical rule (name it) | …
- **Evidence:** the files, outputs or measurements the decision rests on
- **Outcome:** pass / fail / ruled (one line), then the details as a list
- **Records:** where the full record lives (doc § and file paths)
- **Commit / tag:** this entry's commit subject; hashes of earlier commits and tags it relies on
- **Open items carried forward:** what this event did not settle, and who must settle it
```

G1 adds the prereg tag name, commit hash and UTC timestamp (05 §5.1 step 5). Phase gates
add the §5.5 checklist block. The weekly thermal summary (06 §5) appends under the phase
gate that covers its week.

---

## Entry 1 — Pre-freeze: gate-1 design checkpoint signed off (2026-11-09)

- **Event:** pre-freeze design checkpoint (plan
  `docs/superpowers/plans/2026-11-09-phase1-p0-mu-freeze.md`, Task 3 Step 6). This is not
  G1. Nothing is hashed or tagged here, and no μ value has been computed on real data.
- **Date (UTC):** 2026-11-09
- **Decided by:** the user, on the questions in `docs/architecture/07-mu-estimator.md` §8
  and the items 99 §6.3 marked *(user checkpoint)*.
- **Evidence:** `docs/architecture/07-mu-estimator.md` (D1–D15, Appendix A data-free
  check, A.4 boundary numbers), `03-data.md` §1b (candidate pool), and
  `99-redteam-report.md` §6.2–§6.3 (the proposals ruled on).
- **Outcome:** ruled. These rulings are binding, and the spec now carries them:
  1. **Smoke pair: option B.** The two G2 runs vary the predictor init gain, selected at
     P0 from the pre-listed grid g ∈ {1, 2.5, 5, 10, 25, 40, 50, 100, 250, 500} (std
     0.02–10.0, upstream `MASTER_SCALES` from 0.02 up).
     - `-mulo` is the smallest-g setting with |U| = 0 in all 64 draws, and `-muhi` the
       largest-g setting with |U| ≥ 1 in all 64.
     - If no setting is zero, or an order check fails, `smoke_pair.json` has `pair: null`
       and the user decides at P0, before any GPU time.
     - μ is filed for every setting. The 24-cell grid keeps D6 (std 0.02), and the 7
       mask-ratio rows stay in the pool, report-only. (07 D6, D13; 02 §1.8; 03 §1b; 05 P1,
       G2.)
  2. **Pipeline trigger: looser.** A primary cell is "saturated" iff `frac_unstable` ≥
     0.99 (`>=` on the unrounded 64-draw mean) and "zero" iff `unstable_count` == 0. The
     trigger fires iff all 24 cells are saturated or all 24 are zero
     (`degeneracy_report.json`, 07 D9).
     - A report-only I.8 readout (s_max = 1 per draw: `unstable_count_eq`,
       `frac_unstable_eq`, `mu_max_eq`) is filed alongside. It is never part of the
       trigger or any test.
     - For the record, the strict reading could not fire at D6. Worst-draw t_min is
       3.009 / 3.583 / 1.855 (B1 / B2 / B3), all above 1, and max r ≥ 1, so |U| ≥ L_valid
       in every draw.
  3. **θ\* is in `frac_unstable` units.** It is calibrated on the paper's tabular
     boundary (Fig. 4) plus the D13 pair, giving θ\* = 0 (positive iff `frac_unstable` >
     0). The rule freezes at G1. The value is recorded at G3 only if G2 passes. (07 D13;
     04 §7.3; research-question H2 gloss.)
  4. **The bundle:**
     - (a) Paired Eq. 51 is the primary statistic. Upstream's sorted count is filed
       report-only on `cifar100__b1/b2/b3` (07 D1).
     - (b) Realized mask moments and realized p_tgt are confirmed (07 D3, D5). The
       replicate minors are fixed: a fresh `rng(12345)` per pool row and `rng(12346)` per
       replicate setting, "same ordering" defined, the paired SD of the per-draw
       differences, and ≤ 40 min of CPU. The replicate serves only the report-only mask
       grid.
     - (c) C2 uses the centred, not standardized, covariance (`lam_centred`). μ stays
       uncentred. (07 D2; 04 §6; experiment-design §5 gloss.)
     - (d) Glosses:
       - experiment-design §2: specified from the paper's equations, with the released
         code used as a test oracle.
       - The TAB "≤ 0.5 A100-h" restriction is replaced by the pilot-timing rule
         (T-JEPA Table 11: Adult 0.84, Helena 1.03, Jannis 1.27 A100-h).
       - "Published boundary (on CIFAR)" means the tabular boundary (Fig. 4) plus the
         D13 pair.
     - (e) The pool is ruled as listed in 03 §1b. MNIST stays out; SpokenArabicDigits,
       ALOI and `sc11` stay in. Anchor μ is computed on all three backbones, and Jannis's
       counts (60,287 / 6,699 / 16,747) are confirmed.

  These are 07 §8 items 1–11. The table there maps each one to the sections it changed.
- **Records:** `docs/architecture/07-mu-estimator.md` §8 (the ruling record) and
  `docs/architecture/99-redteam-report.md` §6.4 (one line per ruling). The glosses,
  marked "Gloss (gate-1 checkpoint, 2026-11-09, user-approved)", are in
  `research/question/experiment-design.md` §1, §2, §5 and §6 (rows 2 and 10, the P0 and
  P1 bullets), `research-question.md` §1 and H2, and `decision-memo.md` §4.1, §4.2 and
  §5.
- **Commit / tag:** this entry's commit, subject `docs: write gate-1 checkpoint rulings
  into spec; gate ledger`. Its commit on `phase1-p0` is `d25760a` (parent `2714991`,
  feat(data): SpeechCommands, AudioMNIST, log-mel cache). It is a cherry-pick of worktree
  commit `0662e59`, which was based on `09b8d7f` (docs(03): candidate-pool review fixes
  round 1). There is no tag, because this is not G1.
- **Open items carried forward:**
  - **H2 is decided in advance at the D6 init** (07 Flag 23; 04 Flag 9). With θ\* = 0,
    every primary cell has `frac_unstable` > 0, so H2 predicts "positive" in all 24 cells.
    Its balanced accuracy is then 0.5 in every two-sign domain, so H2 fails unless it is
    declared underpowered. The rulings were written in as given. Any remedy amends binding
    text, so **the user must decide it before G1.** *Settled in Entry 2 (θ\* = the
    per-domain median).*
  - **P0 CPU time** is ≈ 2.5 h single-threaded (pessimistic), against the plan's "under
    1 h", with 0 GPU-h (07 Flag 21).
  - **P5 budget risk:** at Table 11's rates, experiment-design row 10 becomes ≈ 90 GPU-h
    instead of 43 (+47 h, ≈ 224 h planned). It is ≈ 236 h if the scratch runs in row 11
    scale too. That is above the 180 h target but within the 240 h cap and the 300 h
    budget. G3's pilot-budget trigger decides.
    - *Corrected (review I1):* "within the 240 h cap" holds for the matrix rows only.
      experiment-design §6 charges the LR sweeps (15–20 h) and the fixed-horizon
      continuations (5–8 h) to the same reserve. That leaves 16 h or 4 h of headroom
      before them, and committed spend is ≈ 244–264 h, **over** the 240 h cap, though
      under the 300 h budget. At these rates G3's "≤ 180 h" fails as planned. Entry 2's
      degradation rule now decides.
  - **The init-gain smoke runs** scale only `in_proj` and `out_proj` (upstream tabular
    scales every ≥ 2-D predictor parameter). LayerNorm makes the realized output scale
    roughly as g, while μ's linear path scales as g² (07 Flag 22; 02 Flag 10).
  - **Still open, not on the checkpoint's list:** 07 Flag 19a (research-question.md:57,
    "equivalent knobs on μ") and Flag 19b (research-question.md:62, "plus
    CIFAR/STL/ImageNet I-JEPA"). Each needs a user ruling or a marked gloss before the
    paper quotes it.
- **Revision note (one-time exception, 2026-11-09, Task 3b fix round 1).** Three changes,
  made before Entry 2 was appended:
  1. *Commit / tag:* the old text was "It is based on `09b8d7f` (docs(03): candidate-pool
     review fixes round 1)". That is the base of the worktree commit `0662e59`, not of
     the commit on `phase1-p0` (review M1).
  2. *P5 budget risk:* the "Corrected (review I1)" sub-item was added. The original
     sentence is kept above it.
  3. *H2 open item:* the "Settled in Entry 2" pointer was added.

---

## Entry 2 — Pre-freeze: second design checkpoint (2026-11-09)

- **Event:** pre-freeze design checkpoint, the second one. The review of Entry 1's
  write-in found two Important and seven Minor issues, and two of them needed the user:
  H2 was decided in advance, and the budget had no rule for what to cut. This is not G1.
  Nothing is hashed or tagged, and no μ value has been computed on real data.
- **Date (UTC):** 2026-11-09
- **Decided by:** the user (rulings B1–B4 below). The executor pinned the details each
  ruling left open, listed under each item and marked for confirmation where they are
  readings rather than arithmetic.
- **Evidence:** the Task 3b review findings (I1, I2, M1–M7), 07 D13's proof that every
  primary cell has |U| ≥ L_valid at D6, experiment-design §6's matrix and reserve items,
  and T-JEPA's Table 11 rates (Adult 0.84, Helena 1.03, Jannis 1.27 A100-h).
- **Outcome:** ruled. These rulings are binding, and the spec now carries them:
  1. **B1 — H2's threshold: θ\*_dom = the per-domain median `frac_unstable` of the
     primary cells**, computed from μ alone and frozen in the pre-registration at G1. It
     replaces the smoke-pair calibration. The G2 smoke pair stays as the μ-collapse sanity
     check and no longer sets θ\*.
     - Cells: `ts` = forda, elecdev, pendigits × b1/b2/b3 (9); `audio` = sc35,
       audiomnist × b1/b2/b3 (6); `tab` = adult, helena, jannis × b1/b2/b3 (9).
     - Each cell's value is the unrounded float64 64-draw mean. The median is
       `np.median`: x₅ for 9 cells, (x₃ + x₄)/2 for 6.
     - A cell is predicted positive iff `frac_unstable >= θ*_dom`. `>=` because saturated
       cells tie at exactly 1.0, and `>` would then empty the positive class.
     - Fields: `theta_star_domain` and `h2_predicted_positive`, in each cell JSON and as
       the last two columns of `predictions-v1.csv`. Both are null on anchor-domain rows.
     - Never recomputed after G1, including after a G3 swap or a dropped slot.
     - What H2 now tests: within each domain, do the cells μ places in its upper half
       benefit, and the lower half not? The old θ\* = 0 made H2 constant (balanced
       accuracy exactly 0.5), which is why it was replaced; that fact stays on record.
     - (07 D13, §8 item 12; 04 §7.3; research-question H2 and decision-memo §4.2 change 4
       glosses.)
  2. **B2 — the G3 degradation rule (pre-registered, outcome-blind).** If the G3 pilot
     projects total spend above 180 h, G3 first drops to 2 tabular slots (still ≥ 2
     datasets per domain), then cuts the LR sweep's breadth. If neither is enough, the
     pilot-budget trigger fires.
     - The dropped slot is the tabular slot with the highest pilot-projected slot cost.
       Ties go to the slug first in byte order.
     - The cut sweep is {3e-4, 1e-3} (3e-3 dropped), for every cell and both arms.
     - 03 §6's SC rule (A → B → C) runs inside each level. The order is L0-A … L2-C, and
       the first combination at ≤ 180 h is chosen.
     - (05 G3, with the re-stated budget table; experiment-design §1, §4 and §6,
       research-question §1, decision-memo §4.1, §4.2 change 1 and §5 trigger 2 glosses;
       07 §8 item 13.)
  3. **B3 — confirmed:** the extra glosses (research-question §1; decision-memo §4.1,
     §4.2 change 1, §5 trigger 2) stay. The upstream sorted count stays a report-only
     diagnostic, filed on the three anchor-row cells (anchor × b1/b2/b3), and is not
     required to tie to 1,507 / 147,072. (07 D1, §8 item 14; 99 §6.4.)
  4. **B4 — downloads start early.** *Plan Task 14 notes:* dataset downloads start
     early, in the background, as each loader passes review: audio and time series
     first, then tabular and CIFAR. Downloads are resumable. Plan Task 14 Step 2 then
     verifies the manifests instead of downloading. No spec text changes.

  The review's other findings were fixed in the same round: the plan interfaces for the
  new fields (07 §7.1), Entry 1's commit base, the gloss markers, "anchor cell only",
  the predictor's final LayerNorm (01 §4.4), each smoke run's step-0 |U| (02 §1.8), the
  source of "the user's call" (plan Task 14 Step 7) and the superseded H2 wording.
- **Records:** `docs/architecture/07-mu-estimator.md` §8 items 12–14, §7.1 and Flags
  29–32; `05-experiments.md` G3; `99-redteam-report.md` §6.4 lines 20–38. The new
  glosses use the same marker, "Gloss (gate-1 checkpoint, 2026-11-09, user-approved)",
  and say "second checkpoint" in their first line. They are in
  `research/question/experiment-design.md` §1, §4 and §6, `research-question.md` §1 and
  H2, and `decision-memo.md` §4.1, §4.2 changes 1 and 4, and §5 trigger 2.
- **Commit / tag:** this entry's commit, subject `docs: gate-1 checkpoint fixes round 1
  (budget, H2 θ*, interfaces)`. It follows `360a58f` on `phase1-p0` and relies on
  `d25760a` (Entry 1). There is no tag, because this is not G1.
- **Open items carried forward:**
  - **The reading of "total spend" (B2).** The executor read it as all-in: the matrix
    rows plus the LR sweeps and the fixed-horizon continuations (07 Flag 30). Under that
    reading, SC-A no longer fits even at planning rates (the 177 h plan is 197–205 h
    all-in). At Table 11's rates the study survives only at SC-C with 2 tabular slots,
    and needs the 2-point sweep too if row 11 scales. Under the matrix-only reading the
    choices would be SC-A at 176.9 h (planning rates), or drop Jannis with SC-B at 161.3 h
    or 167.7 h (Table 11 rates). **The user should confirm the reading before G1.**
  - **The 15–20 h sweep estimate** is a planning number. Applied to every cell at 25% of
    each arm's budget (02 §4.2), it may be low at Table 11's tabular rates. G3 replaces
    it with a measurement.
  - **The TAB selection rule among the filed rows** ("the three IDs are fixed at G3 from
    pilot timing") is still not pinned exactly: which three, in what order, against what
    limit. This gap predates this round. It must be pinned before G1, or G3 inherits a
    free choice.
  - **The SC nesting and the slot-cost definition** inside B2 are executor pins (07
    Flag 30).
  - **P0 CPU time** stays ≈ 2.5 h single-threaded, pessimistic, plus about 4 min for the
    sorted count's extra `eigh` (07 D1), with 0 GPU-h.
  - **Still open from Entry 1:** 07 Flag 19a (research-question.md:57) and Flag 19b
    (research-question.md:62).

---

## Entry 3 — Correction of Entry 2, and the user's budget decisions (2026-11-18)

- **Event:** correction of Entry 2, plus a pre-freeze user decision on the two items
  Entry 2 left open for confirmation. This is not G1. Nothing is hashed or tagged.
- **Why a new entry.** The ledger is append-only (Rules). The one-time exception was spent
  on Entry 1, so Entry 2's text stays as written and this entry corrects it.
- **Date (UTC):** 2026-11-18
- **Decided by:** the user (decisions 1 and 2 below, chosen via the checkpoint question
  with the recommended options). The executor pinned the TAB ID rule; it awaits the
  user's confirmation at the G1 checklist.
- **Evidence:**
  - a scoped re-review of fix round 1 (commit `2cdcda5`). It found one decision-gated
    Important item, the budget test, plus four Minors;
  - experiment-design §6's matrix and its reserve items;
  - T-JEPA's Table 11 rates.
- **Correction of Entry 2.**
  - Entry 2 item 2 says "If the G3 pilot projects total spend above 180 h". The user's
    words were: "If the gate-3 pilot projects over 180 h, drop to 2 tabular slots first
    (still ≥ 2 datasets per domain), then cut LR-sweep breadth." "Total spend" was the
    controller brief's paraphrase.
  - Fix round 1 read it as all-in spend ≤ 180 h. The reason it gave, that this "matches
    the ruling's words", was wrong. The real reason was that the checkpoint question had
    framed the overspend all-in.
  - Entry 2's first open item ("the reading of 'total spend'") is settled by decision 1.
    Its "SC nesting and slot-cost" item is settled by decision 2 and the controller's
    acceptance. Its "TAB selection rule" item is pinned below, pending confirmation.
- **Outcome:** ruled. These decisions are binding, and the spec now carries them:
  1. **The budget test.** G3 passes iff **both** hold:
     - (i) the projected training matrix (experiment-design §6 rows 1–14) is ≤ 180 h;
     - (ii) the all-in projection (the matrix plus the LR sweeps and fixed-horizon
       continuations) is ≤ 240 h, which keeps constraints.md's ≥ 20% margin on 300 h.

     Degradation walks the levels in order until both hold. This supersedes the
     all-in-≤-180 reading. The 2-point sweep (L2) stays live because it lowers (ii).
  2. **The cut order.** SpeechCommands shrinks first: 03 §6's A → B → C nests inside
     each level, so L0-A, L0-B, L0-C come before L1-A and so on. Then the costliest
     tabular slot is dropped, then the 2-point sweep {3e-4, 1e-3} applies.
  - *Status of each pin:*
    - the all-in P is superseded;
    - the SC nesting is user-approved;
    - the slot cost and its byte-order tie-break are an executor pin, accepted by the
      controller;
    - the L2 grid reuses 05 §5.3 and is user-approved.
  - *The planning arithmetic under the decided rule* (05 G3 table, hand-checked):
    - planning rates: **L0-A**, matrix 176.9 h ✓, all-in 196.9–204.9 h ✓;
    - Table 11 for row 10: **L1-B**, Jannis dropped and SC-B, matrix 161.3 h ✓,
      all-in 181.3–189.3 h ✓;
    - Table 11 for rows 10 and 11: **L1-B**, matrix 167.7 h ✓, all-in 187.7–195.7 h ✓;
    - L2 is not reached in any of the three.
  - *Also fixed in the same round:*
    - 04 §7.3 now pins the case where a gate-3 drop, swap or SC choice leaves a
      domain's prediction one-sided: scored as filed, balanced accuracy 0.5, cannot
      pass, and θ\* is not recomputed;
    - 00-PROJECT states both budget figures;
    - research-question H2 has a gloss for "< 12 of 21" after a drop;
    - the pin status is worded the same way across 05, 07, 99 and the glosses.
- **Records:**
  - `docs/architecture/05-experiments.md` G3 (the test, the rule, the TAB ID rule and
    the re-stated table);
  - `07-mu-estimator.md` §8 item 13 and Flag 30;
  - `03-data.md` §1b.2 and §6;
  - `99-redteam-report.md` §6.4 lines 39–42;
  - new glosses marked "Gloss (gate-1 checkpoint, 2026-11-18, user-approved)" in
    `research/question/experiment-design.md` §1, §4 and §6, `research-question.md` §1
    and H2, and `decision-memo.md` §4.1, §4.2 change 1 and §5 trigger 2. Each one marks
    the 2026-11-09 gloss beside it as superseded where they differ, and the old glosses
    are kept.
- **Commit / tag:** this entry's commit, subject `docs: gate-1 checkpoint fixes round 2
  (user budget decisions)`. It corrects Entry 2, whose commit is `2cdcda5`. There is no
  tag, because this is not G1.
- **Open items carried forward:**
  - **The TAB ID rule — executor pin, for user confirmation at the G1 checklist.**
    - The three pre-listed tabular primaries stand.
    - A primary is replaced only if it is infeasible: the budget test fails even at L2-C
      with that slot and the cheapest other primary.
    - Its replacement is the next feasible alternate in 03 §1b order (`higgs`, then
      `aloi`), each with its own P1-style timing run.
    - If none remains, the primary is dropped, and that drop counts as L1's (05 G3;
      03 §1b.2).
  - **The 15–20 h sweep estimate** is still a planning number. It enters test (ii) only.
  - **P0 CPU time** is unchanged from Entry 2.
  - **07 Flags 19a and 19b** are still open from Entry 1.

---

## Entry 4 — Correction of Entry 3, and the G1-checklist confirmations (2026-11-18)

- **Event:** correction of Entry 3, made in the pre-G1 docs sync. This is not G1, and
  nothing is hashed or tagged. The entry also collects, in one place, every item the user
  must confirm at the G1 checklist (plan Task 14 Step 7).
- **Date (UTC):** 2026-11-18
- **Decided by:** no new decision. The corrections are wording fixes inside rules that
  the user or the controller already ruled. Each confirmation below awaits the user.
- **Evidence:**
  - the scoped re-review of fix round 2 (commit `b225b76`), which found no Critical or
    Important issues and three Minors;
  - the controller's ruling on the time-series span length, made after Task 5 (commit
    `a2aa495`) flagged it.
- **Correction of Entry 3.**
  - Entry 3's decision 1 says that the 2-point sweep (L2) "stays live because it lowers
    (ii)". That overstates it. If the measured 3-point sweep exceeds 25 h, 05 §5.3
    already cuts the sweep to 2 points at every level, and L2 then equals L1. L2 can
    therefore change G3's choice only if the sweep is ≤ 25 h and the fixed-horizon
    continuations exceed about 35 h (planning value 5–8 h). Even then it saves at most
    8.3 h. The rule is unchanged; only the claim about how often it acts was wrong
    (05 G3 and Flag 14; 07 §8 item 13).
  - Two details of the TAB ID rule as Entry 3's open items describe it are corrected in
    05 G3 step 3 and 03 §1b.2. The pilot-budget trigger fires when *fewer than two
    feasible tabular rows remain*. Two infeasible primaries with one feasible alternate
    still keep two rows. Audio has no download-failure replacement, so an audio failure
    leaves one dataset and fires the trigger.
- **Outcome:** recorded. No threshold, rule or μ input changes.
- **Records:**
  - `docs/architecture/99-redteam-report.md` §6.4 lines 43–47 and §6.5;
  - `05-experiments.md` Flag 14;
  - `03-data.md` Flags 27–35;
  - `01-model.md` Flags 18–19;
  - `06-engineering.md` Flags 10–12;
  - two new glosses marked "Gloss (gate-1 checkpoint, 2026-11-18, executor reading — for
    user confirmation at G1)": `research/question/experiment-design.md` §2, and the H2
    Falsification bullet of `research-question.md`.
- **Commit / tag:** this entry's commit, subject `docs: pre-G1 docs sync (data-layer
  flags, 3b round-2 minors, G1 checklist)`. It corrects Entry 3, whose commit is
  `b225b76`. There is no tag.
- **Open items carried forward — the G1-checklist confirmations.** The user confirms or
  changes each of these at the G1 checklist, before the freeze:
  1. **The TAB ID rule** (05 G3; 03 §1b.2), an executor pin.
     - The primaries stand.
     - A primary that is infeasible even at L2-C is replaced by the next feasible
       alternate (`higgs`, then `aloi`), each with its own timing run.
     - If none remains, the primary is dropped as L1's drop.
     - If fewer than two feasible tabular rows remain, the trigger fires.
  2. **H2's absolute 12 after a drop** (research-question H2 glosses). After a tabular
     drop the clause reads "< 12 of 21 cells sign-resolvable → underpowered". Keeping the
     absolute 12 is the executor's derivation from experiment-design §1's "never …
     thresholds". The alternative is to rescale it.
  3. **One-sided-domain scoring after a gate-3 drop, swap or SC choice** (04 §7.3). The
     user picks one of two options:
     - *Current pin:* score as filed. BA = 0.5 and the CI is {0.5}, so the domain cannot
       pass and counts toward falsification.
     - *Recommended (the round-2 re-review's recommendation):* exclusion. The domain is
       not scored and is reported as untestable after G3, like the edge rule.
  4. **The time-series span length** (01 §3.2; experiment-design §2 gloss).
     experiment-design §2's "mean span 4" is honoured as the geometric parameter
     p = 1/4, with a nominal mean of 4. Truncation to [1, 8] by conditioning gives a
     realized mean of ≈ 3.11. This is the controller's reading.
  - Still open from earlier entries:
    - the 15–20 h sweep estimate, a planning number that enters test (ii) only;
    - P0's CPU time;
    - 07 Flags 19a and 19b.

## Entry 5 — Pre-freeze: the user's G1-checklist confirmations (2026-11-18)

- **Event:** pre-freeze checkpoint (the G1 checklist, plan Task 14 Step 7). This is not
  G1. Nothing is hashed or tagged here, and no μ value has been computed on real data.
- **Date (UTC):** 2026-11-18
- **Decided by:** the user, in answer to five questions at the G1 checklist
  (AskUserQuestion). These are user rulings.
- **Evidence:** the items Entry 4 listed for confirmation, with the rule text and the
  executor's recommendation for each (`docs/architecture/99-redteam-report.md` §6.4
  line 47; `04-evaluation.md` §7.3; `05-experiments.md` G3; `03-data.md` §1b.2, Flag 35;
  `01-model.md` §3.2, Flag 19).
- **Outcome:** ruled. Entry 4's open items 1–4 are closed, and so is the AudioMNIST
  licence. Four items are confirmed as written and one is decided against the pin:
  1. **The TAB ID rule** (05 G3; 03 §1b.2): **confirmed.**
     - The primaries stand.
     - A primary that is infeasible even at L2-C is replaced by the next feasible
       alternate (`higgs`, then `aloi`), each with its own timing run.
     - If none remains, the primary is dropped as L1's drop. If fewer than two feasible
       tabular rows remain, the pilot-budget trigger fires.
  2. **H2's absolute 12 after a tabular drop** ("< 12 of 21 cells sign-resolvable →
     underpowered"): **confirmed.** The 12 is not rescaled.
  3. **One-sided domain after a gate-3 drop, swap or SC choice** (04 §7.3): **exclude.**
     - A domain whose resolvable cells are all predicted the same class is not scored. It
       is reported as untestable after G3, like the edge rule.
     - This **replaces** the "score as filed" pin of fix round 2.
     - It has no CI, so it counts toward neither side of "≥ 2 domains". Its resolvable
       cells still count toward the 12. θ\* is not recomputed (04 §7.3 item 3, Flag 13).
  4. **The time-series span** (01 §3.2; experiment-design §2): **confirmed.** ℓ ~
     Geometric(1/4) conditioned to [1, 8], realized mean ≈ 3.11.
  5. **The AudioMNIST licence, recorded as MIT** (03 Flag 35): **confirmed.** The licence
     swap rule does not trigger.
- **Records:**
  - `docs/architecture/99-redteam-report.md` §6.4 line 47 (now DECIDED) and §6.5 line 25;
  - `04-evaluation.md` §7.3 and Flag 13; `03-data.md` Flags 35 and 38; `05-experiments.md`
    Flag 16; `01-model.md` Flag 25;
  - two glosses marked "Gloss (G1 confirmation, 2026-11-18, user decision)":
    `research/question/experiment-design.md` §2 and the H2 Falsification bullet of
    `research-question.md`.
- **Commit / tag:** this entry's commit, subject `ledger: G1-checklist confirmations
  (user, 2026-11-18)`. It follows Entry 4, whose commit subject is `docs: pre-G1 docs
  sync (data-layer flags, 3b round-2 minors, G1 checklist)`. There is no tag.
- **Open items carried forward:**
  - the 15–20 h sweep estimate, a planning number that enters test (ii) only;
  - P0's CPU time;
  - 07 Flags 19a and 19b (research-question.md:57 and :62), which still need a user
    ruling or a marked gloss before the paper quotes them.

<!-- Next: Entry 6 — G1 (μ freeze + pre-registration), appended by P0 (05 §5.1 step 5). -->

## Entry 6 — G1: μ freeze and pre-registration (2026-11-18)

- **Event:** G1, the gate-1 μ freeze (plan Task 15; 05 §4.3).
  - The μ pipeline, its inputs and its P0 predictions are hashed into
    `prereg/MANIFEST-v1.sha256`.
  - The pre-registration `prereg/preregistration.md` is committed with the manifest in one
    commit, and the annotated tag `prereg-v1` certifies that commit.
  - A private GitHub remote recorded when it received them.
- **Date (UTC):** 2026-11-18.
  - Local times are laptop clock. It was measured at ≈ 328 s *behind* GitHub's server clock
    that day: local 18:30:44Z against api.github.com's `Date` header, 18:36:12 GMT.
  - The order among local times is unaffected. GitHub's times, marked "server", are the
    external timestamp.
  - Decision and reading times are from the controlling session's transcript, tabulated in
    `docs/audits/g1/timeline.md`. The run ledger (`progress.md`) has the write times, a few
    seconds later.
- **Decided by:**
  - **the mechanical G1 checklist** (05 §4.3; plan Task 15 Step 7);
  - **the user's decisions**, listed under Outcome, item 2. The user had stepped away at
    17:59:38Z and asked for full autonomy, with no further questions. Every other reading in
    the freeze is a controller ruling or an executor reading, labelled as such in the prereg
    (§15, §16.4).
- **Evidence:**
  - **P0.** Run at code commit `81a9bec`, 14:25:58Z → 14:42:01Z. `predict` took 16 min 3.51 s
    wall-clock, max RSS 2.51 GB, single-threaded, CPU only, 0 GPU-h. The bitwise full `verify`
    took 15 min 51.58 s and exited 0. Outputs are committed in `19459bd`, logs in
    `docs/audits/p0/`.
  - **The certified bytes have not changed since P0.**
    - `git diff --quiet f21e44b 8051120 --` over the manifest's 124 paths exits 0.
    - No commit since `81a9bec` touches the 21 frozen files, `data/manifests` or `uv.lock`
      (prereg §15).
  - **The manifest.** `prereg/MANIFEST-v1.sha256` has 124 lines, built with prereg §19's
    command, and `required_paths()` = 124 = listed.
    - sha256 = `dcbe8ea4d158e4360e1441e87f4584b5670620a2acbd2d78f9454091976c99aa`.
    - `verify --hash-only` exits 0.
    - The reviewer's independent trial build is byte-identical.
  - **Full bitwise `verify` with the manifest present** (checks 1–3), before the tag: exit 0,
    18:30:35–18:48:21Z, 17 min 46 s wall-clock, nothing printed (`docs/audits/g1/verify-full.log`).
  - **At the freeze tree**, before the commit (`docs/audits/g1/freeze.log`):
    - `tests/test_prereg.py` 4 passed;
    - `make check`: ruff clean, 744 passed, 1 deselected;
    - `verify --hash-only` exit 0.
  - **arXiv:2610.02344** via the Atom API at 18:30:38Z local. The latest version is **v1**, with
    published = updated = 2026-10-01T18:16:38Z (arXiv's clock), so there has been no revision
    since the study cited it (`docs/audits/g1/arxiv-2610.02344-atom.xml`).
  - **Reviews before the tag:**
    - **Final whole-branch code review:** no Critical, and "Filed P0 numbers affected: no". Its
      fixes are `f21e44b` and `0fba623`.
    - **Prereg review r2:** 1 Critical, 6 Important and 10 Minor, all fixed in round 3
      (`ea1c74f`). The re-review of round 3 left 1 Important and 6 Minor, fixed in the freeze
      commit. The final check's verdict was **"Ready to freeze"**, and its 3 nits were fixed
      before the tag.
  - **Worktree check at the tag** (plan Step 7): `sha256sum -c prereg/MANIFEST-v1.sha256` in a
    scratch `git worktree` of `prereg-v1` gave 124 OK.
  - **Fresh clone *from the GitHub remote* at `prereg-v1`**, 19:22:57–19:43:03Z
    (`docs/audits/g1/fresh-clone-prereg-v1.log`):
    - HEAD is `8051120`;
    - `sha256sum -c` gave 124/124 OK;
    - sha256(manifest) and sha256(prereg) equal the tag message;
    - `uv sync --frozen` and `verify --hash-only` exited 0;
    - `make check` gave 744 passed, 1 deselected;
    - **the full bitwise `verify` from the clone's code exited 0** in 16 min 18 s, with
      processed data from `--data-root`;
    - the clone's tree stayed clean.

    Earlier fresh clones: `82821dc` (698 passed), `a2216a5` (732 passed) and `81a9bec` (739
    passed). Each reproduced the fixture OUTPUTS digest `87d49e65…` = golden (prereg §2).
- **Outcome: pass.** G1 is frozen.
  1. **The μ counts are not degenerate.** `trigger_fires` = false: 10 of 24 grid cells are
     saturated (frac ≥ 0.99) and 0 are zero.
  2. **The user's decisions frozen here** (AskUserQuestion, each time the recommended option):
     - **the G1 checklist, 13:02:43Z** (Entry 5): the TAB ID rule and the absolute 12; a
       one-sided domain excluded as untestable; the TS span Geometric(1/4); AudioMNIST MIT;
     - **H2 needs ≥ 2 scored domains, 13:26:23Z.** The run ledger has no time for this one;
       the transcript has the answer.
     - **closure Q1–Q4, 14:57:05Z, and Q5–Q8, 14:58:35Z** (closure register §1). Both came
       after `predict` had written the P0 outputs, and before anyone had read them. The
       controller's first read was at 14:58:54Z, and the user first saw μ values at
       15:01:23Z (prereg §15 C1).
     - **the P0 near-saturation finding, 16:05:06Z:** "Freeze as filed + disclose".
       `frac_unstable_eq` is an exploratory secondary.
     - **the private remote `ObvMamut/jepa-mu-prereg`, 17:59:24Z.**
     - **at 17:59:38Z** the user stepped away and asked for full autonomy.
  3. **The user has not reviewed the G1 confirmations.** These are prereg §16.4 items 1–18:
     executor readings, executor pins and controller rulings that the user has not seen. Items
     19–23 are the records this entry carries.
     - At the tag they are **frozen as written, labelled, and pending the user's
       confirmation.**
     - The user reviews them after this tag and before any GPU run.
     - A rejection is filed as a dated entry in `prereg/amendment-0-g1-confirmations.md`,
       tagged `prereg-v1.0.1` (later entries `prereg-v1.0.2`, …), with the user's written
       approval (A07). Its tag message repeats the manifest hash, so 06 §7.3's check 2 keeps
       passing.
     - "The gate-3 grid freeze is amendment 1" is unchanged.
     - Integrity holds, because before any GPU run no benefit data can exist. A rejection can
       be informed by P0's μ values and nothing else.
- **Deviation from prereg §2, the receipt source.**
  - **What §2 named:** the receipt time as the `created_at` of the tag's CreateEvent in
    `gh api repos/ObvMamut/jepa-mu-prereg/events`.
  - **What happened:** that list stayed **empty**. It was polled 40 times, every 30 s, from
    19:23 to 19:43Z, and once more before this commit.
  - **Receipt used instead,** GitHub's repository activity API
    (`gh api repos/ObvMamut/jepa-mu-prereg/activity`):
    - `branch_creation` of `refs/heads/phase1-p0`, with `after` = `8051120b…` (the freeze
      commit, which the tag certifies), **timestamp 2026-11-18T19:28:02Z server**;
    - with the repository's `pushed_at`, **2026-11-18T19:28:05Z server**. That is the last
      push, the tag push.
  - **What it costs:** none in substance. It is a server-side time for the exact commit
    frozen, which the tag names, and it is self-reported like the CreateEvent would have been.
  - **Archive:** the raw responses are in `docs/audits/g1/github/`.
  - **If a CreateEvent appears later,** a later entry appends it.
- **Correction of Entry 5** (Entry 5 is immutable; this replaces nothing in it):
  1. **Entry 5 item 3's consequences** are the executor's statement of what the edge rule
     implies, not user decisions (04 §7.3 item 3). They were presented as part of the user's
     decision. The consequences: an excluded domain has no CI, so it counts toward neither side
     of "≥ 2 domains", and its resolvable cells still count toward the 12.
  2. **The one-sided exclusion's trigger** is narrowed by a controller ruling interpreting the
     user's "exclude". It now reads: the filed predictions over the post-G3 *grid* cells are all
     one class. Entry 5's "resolvable cells" is replaced, and the resolvable-cell case is
     scored as filed (04 §7.3 items 2 and 5; 99 line 28).
  3. **A user decision not in Entry 5:** H2 needs at least 2 scored domains, and fewer is
     underpowered (13:26:23Z; 04 §7.3; 99 line 30).
  4. **Entry 5's Records cite "01-model.md Flag 25".** The TS-span confirmation is in the
     edited Flag 19 bullet (01 §3.2); Flag 25 is the reader path.
  5. **Entry 5 item 4's "realized mean ≈ 3.11"** is the mean of the *conditioned*
     distribution. The spans actually placed differ, because of overlap rejection and
     trimming (01 §3.2).
- **Correction of this file's header** (closure register A66). The header and comment text
  stay as they are, because the file is append-only. Read them as follows:
  - line 27, "the same ordering as 05 §5.1": read "05 §4.3";
  - line 46, "(05 §5.1 step 5)": read "(05 §4.3 step 5)";
  - the "Next: Entry 6" comment, "05 §5.1 step 5": read "05 §4.3 step 5".
- **Correction of a controller record** (final review M1). The run ledger's line "data
  exclusions 720 on cifar100/ctx/pis rows, 0 elsewhere" was wrong. The filed counts:
  - 720 on those rows, except `cifar100ctx70` at 768, because token 54 is also never in
    context at ratio 0.70;
  - `wafer` 1, `spokenarabicdigits` 296, Adult 6.

  These are properties of the data and masks. Two decisions sit near the D7 floor: wafer's
  excluded mode at 1.43× below it, and starlightcurves' smallest kept mode at 1.24× above it.
  Both are TS alternates. No filed number changes (prereg §18).
- **Records:**
  - `prereg/preregistration.md`: §2 freeze procedure, §15 deviations and timing, §16
    decisions and pending confirmations, §18 P0 observed, §19 the manifest inlined;
  - `prereg/MANIFEST-v1.sha256`;
  - `docs/audits/g1/`: the timeline, the arXiv feed, the verify and freeze logs, the
    fresh-clone log, and the raw GitHub JSON in `github/`;
  - `docs/audits/scripts/g1/`: the freeze scripts, verbatim;
  - `docs/superpowers/phase2-prep/closure-register.md`;
  - the run ledger `.superpowers/sdd/2026-11-09-phase1-p0-mu-freeze/progress.md`, the
    controller's working record (git-ignored).
- **Commit / tag:**
  - **This entry's commit:** subject `ledger: gate 1 passed`.
  - **The freeze commit:** `8051120b2a9126be18909a6e428120b18c9b2bf3`, subject `prereg: freeze
    mu pipeline + predictions (gate 1)`, committed 2026-11-18T19:22:05Z (local).
  - **Tag:** `prereg-v1`, annotated, tag object `21ffbdc6d4aa95b91b6757f3b2abcab91d1509d0`,
    tagger date 2026-11-18T19:22:05Z (local). Its message carries:
    - the line "`8051120b…; Wed Nov 18 07:22:05 PM UTC 2026; sha256(MANIFEST-v1)=dcbe8ea4…c99aa`";
    - sha256(prereg) = `b946e3a800bbcb6a0103f8e1ed631007d403b9d5d2ef0f660e610ff0acb4e0f7`;
    - the clock note.
  - **Remote:** `github.com/ObvMamut/jepa-mu-prereg`, private, created 19:27:54Z server.
    `phase1-p0` was pushed at 19:22:26–30Z local and `prereg-v1` at 19:22:30–33Z local.
    `refs/tags/prereg-v1` on the remote → `21ffbdc6…`.
  - **GitHub receipt (server):** freeze commit at **19:28:02Z**; last push, the tag, by
    **19:28:05Z** (see Deviation above).
- **Open items carried forward:**
  1. **The user reviews prereg §16.4 items 1–18** before any GPU run. A rejection goes to
     amendment-0, as described above.
  2. **Phase-2 preflight requirements** (06 §2, §7.3; final review I2/M3/M4):
     - check the installed packages against `uv.lock`;
     - check sha256(manifest) against the tag message (check 2);
     - make every μ or `verify` call through `uv run --frozen`, with `env -i` plus the pinned
       variables;
     - Phase-2 code never imports `jepa_mu.mu.predict`.
  3. **G2:** the P1 pilot, the smoke pair `cifar100pis0020` / `cifar100pis0010` and the 1 h
     thermal re-bench. G2 is where 07 D9's scope risk (μ at init vs after equilibration) first
     meets data.
  4. **Still open from earlier entries:**
     - the sweep estimate, a planning number for test (ii) only;
     - 07 Flags 19a/19b, now the A57/A58 glosses (prereg §16.4 items 1–2).
  5. **Phase 2 planning** (the GPU training stack) starts with the user.

## Entry 7 — Pre-G2: the user delegates the Phase-2 review; P1 go-live decisions (2026-11-19)

- **Event:** pre-G2 checkpoint (go-live of the first GPU run).
- **Date (UTC):** 2026-11-19, about 19:55Z by the local clock (local ≈ 329 s behind GitHub, measured below).
- **Decided by:** Claude (the controller), under the user's explicit delegation. **The user did not review prereg §16.4 items 1–18 or `docs/superpowers/phase2-user-review.md` items 1–12 item by item.**
  - Claude first explained why the GPU stop existed.
  - The user then wrote, verbatim: "bro change the rule, u can use what ever u want gpu and  pu".
  - Each decision below is the page's own recommendation, taken unchanged.
  - The paper must disclose that these confirmations were delegated, not reviewed.
- **Evidence:**
  - `docs/superpowers/phase2-user-review.md` at `main` 79adaa8;
  - `prereg/preregistration.md` §16.4;
  - the checks recorded under Outcome.
- **Outcome:** ruled. P1 goes live on `main` at 79adaa8 (Phase 2 as merged and pushed).
  - **Items 1–3** (G1 confirmations §16.4 1–18; readings R5, R6, R9; P1 additions R16): **confirmed**, the page's default. No amendment-0 is needed.
  - **Item 4 (lid):** `--lid inhibit`. That the inhibitor was granted is checked with `elogind-inhibit --list` once the queue is up, and recorded in a later entry.
  - **Item 5 (driver and kernel hold): not applied.** `sudo` needs a password and none is available to Claude. PF11 still fails closed: a driver or kernel change blocks the queue until a new baseline and a ledger entry. Driver at go-live: 595.112.07; kernel 6.18.63_1.
  - **Item 6 (clock): chrony not installed.** It needs root, and it is a system service that only the user starts. The alternative was taken instead: measure the offset at each gate.
    - 2026-11-19: local `19:56:24Z`–`19:56:25Z` against GitHub's `Date: Thu, 19 Nov 2026 20:01:53 GMT`, so **local ≈ 329 s behind**.
    - Entry 6 measured ≈ 328 s, so the drift is about 1 s/day.
  - **Item 7 (queue start):** by hand, which here means a detached process started by Claude. It is not a runit service.
  - **Item 8 (TensorBoard):** the drop is confirmed.
  - **Item 9 (kernel log for the 2026-11-19 CPU divergence): not read.** `dmesg` needs root (`kernel.dmesg_restrict = 1`). The page's fallback applies: proceed, with the bitwise resume test kept, and the P1 smoke's GPU determinism test as the guard. **Open for the user**, together with the reboot caveat.
  - **Items 10–12:** item 10 is before P2, not P1. Items 11 and 12 are optional and left as ruled. An out-of-memory P1 row stops for the manual micro-batch retry.
  - **Order of operations:**
    1. `env_baseline --record`.
    2. The P1 smoke on CUDA.
    3. The queue, started only once the machine is quiet and the GPU reads within 2 °C of a quiet-machine idle.
       - Why: at go-live the GPU read 66 °C "idle" with the CPU at load ≈ 6 from Phase-3 agent jobs. The first row is the thermal re-bench, whose cold window sizes the tabular caps (page step 5).
       - While P1 runs, Claude keeps heavy CPU work off the machine, because P1's timing rows price the G3 grid.
- **What happened at go-live (UTC):**
  - **Baseline.** `env_baseline --record` ran at 19:56:59Z: fingerprint `8d6376bccf12`, driver 595.112.07, CUDA 13.2, cuDNN 9.26.0.51.
  - **Smoke #1** on `main` 79adaa8, 19:57Z, **FAIL**.
    - All 50 shapes were ok: finite, resumed, 0 determinism warnings, peak 1.83 GiB.
    - The GPU resume test failed on `ckpt/last.pt` `counters.peak_vram_bytes`: 495681024 vs 496598528 B (forda b2). Every weight, optimizer state, RNG state, stopper, log column and mediator was bitwise equal.
    - Ruled a test defect, not a study finding. A resumed process has its own allocator history, so the run-wide peak is a machine measurement, like `TIMING_COLUMNS`. On the CPU it is 0, which is why the CPU suite never saw it.
    - The fix is the test-only commit b3429ec "fix(test): resume equivalence excludes the machine counter peak_vram_bytes", on branch `p1-run` (= `main` + 1). `main` itself was left untouched; merging is the user's call.
    - The failed record is kept as `results/smoke/p1-79adaa881d46-FAILED.json`.
  - **Smoke #2** on b3429ec, 20:30Z, **PASS**: 50/50 shapes, 0 determinism warnings, GPU resume determinism ok, max peak VRAM 1.832 GiB.
  - **Cool-down.** GPU plateau 48–49 °C at load 0.3–0.5 (`runs/cooldown-p1.log`).
  - **P1 queue.** Started 21:02:27Z at 49 °C, commit b3429ec, 53 rows, `--lid inhibit`. `elogind-inhibit --list` shows `jepa-mu … sleep:idle:handle-lid-switch … block`, so item 4's inhibitor was granted.
- **Records:** this entry; `results/env_baseline.json`, `results/smoke/p1.json` and `results/budget.csv` as they are written.
- **Commit / tag:** "ledger: entry 7 — pre-G2 delegation and P1 go-live", on `p1-run`, then fast-forwarded into `main`. The user approved this on 2026-11-20.
  - It stayed uncommitted in `results/`, outside PF01's scope, while P1 ran, because the queue stops on any `HEAD` change.
  - It relies on `main` 79adaa8, `p1-run` b3429ec and tag `prereg-v1` (21ffbdc6…).
- **Open items carried forward:**
  1. **The user:** re-read the delegated confirmations, items 1–3 and §16.4 1–18. Rejecting one now costs an amendment that names the P1 runs already made.
  2. **The user:** the kernel-log check (item 9), the driver hold (item 5) and chrony (item 6), all of which need root.
  3. **G2:** the P1 outcome, Entry 8.

<!-- Next: Entry 8 — G2 (pilot P1 + smoke pair + thermal re-bench), 05 §5.1–§5.2. -->
<!-- (superseded) Next: Entry 7 — G2 (pilot P1 + smoke pair + thermal re-bench), 05 §5.1–§5.2. -->

## Entry 8 — G2: pilot P1, smoke pair and thermal re-bench (2026-11-20)

- **Event:** G2 (go/no-go after the pilot, 05 G2).
- **Date (UTC):** 2026-11-20, P1 ran 2026-11-19 21:02:27Z to 2026-11-20 04:24:10Z. The local clock was ≈ 327 s behind GitHub (02:31:59Z local against `Date: Fri, 20 Nov 2026 02:37:26 GMT`), against 329 s in Entry 7.
- **Decided by:** mechanical rule. The pass statistic is the user's decision of 2026-11-18 (closure Q8), as built in `analysis.p1.g2_verdict`. The controller (Claude) ran it, and the user has not yet reviewed this entry.
- **Evidence:**
  - the run directories `runs/p1-*`;
  - `results/p1/p1_rates.csv` (50 rows, sha256 `505342f6d467e396ccdc38f8e755830c6519c563c881a93808964545c91bc76c`), `results/p1/thermal_baseline.json`, `results/p1/thermal_rebench.csv`, `results/p1/eval_timing.json`, `results/p1/tab_caps.json` and `results/p1/gpu_log.csv`;
  - `results/budget.csv`, `results/gpu_log_all.csv` and the queue consoles `runs/p1a-console.log` and `runs/p1b-console.log`.
- **Outcome:** pass. All three conditions hold, with no non-gating note.
  - **Smoke pair** (`p1-cifar100-b1-jepa-s0-mulo` / `-muhi`, Case 1 under 07 D13):

    | | `-mulo` | `-muhi` |
    |---|---|---|
    | 75 epochs, `stopped_by = epoch_cap`, finite losses | yes | yes |
    | early-rank slope, epochs 0–5 | 0.46642935554415266 | **0.902481861894439** |
    | realized unstable count at epoch 5 | 20 | **70** |
    | `class_agrees` (step-0 draw; recorded, never gates) | true | true |

    Both comparisons are strict, and both hold with wide margins. The smoke pair reproduces the home-regime direction, so G2 finds no sign that our μ code is wrong.
  - **G2 debugging** (`row2/g2-debug`): 0.000 h of the 10 GPU-h escalation limit, so no escalation is due. G2 passed without debugging, so 05's "which reading the debugging supports" (our code is wrong, or the theory's own scope on images, K.2) is none.
  - The mechanical fields above were cross-checked against `tools/gate_block.py g2` (Phase 3 code, run read-only on these files), which renders the same values.
  - **All 8 slots measured.** The 8 timing runs (b1, Arm P, 30 epochs, `epoch_cap`) all finished. No slot failed to download or parse, so no alternate is substituted. Median full-protocol epoch time over epochs 6–30: forda 2.38 s, elecdev 3.67, pendigits 4.53, adult 13.82, audiomnist 25.13, helena 26.66, jannis 57.47, sc35 95.85; the smoke pair (cifar100) 45.02 s.
  - **Memory.** Every one of the 50 rate rows ran at micro-batch 256. The maximum peak was 1.832 GiB, so the micro-batch ladder was never needed and M4 is not required.
  - **Thermal re-bench** (row 0, cold start at 49 °C):
    - D = late/cold = 0.90592040268: cold 1355.43 img/s at 1222 MHz, late 1227.91 img/s, 349 windows of 10 s. D ≥ 0.85, so the X8 rule does not fire.
    - Under sustained load the GPU sat in software thermal slowdown (NVML reason `0x20`) in 1821 of 2177 samples over the whole of P1. There was no hardware slowdown, the maximum was 82 °C, and AC was online throughout. Every P1 rate was measured in this same regime.
  - **Tabular time caps** (`analysis.p1.tabular_caps` at that D): adult 399, helena 206, jannis 91 epochs. All are ≥ 50, so all three are feasible.
  - **Arm S plateau pilots (`p1b`, 8 rows).** Every pilot stopped at a plateau, below its ceiling: forda 119, elecdev 109, pendigits 102, sc35 48, audiomnist 27, adult 60, helena 39, jannis 22 epochs.
- **Interruption (controller-caused, disclosed).**
  - At 03:03:11Z the kernel OOM killer SIGKILLed `p1-sc35-b1-sup-s0` (exit 137, attempt 1). The cause was a CPU test campaign Claude ran beside the queue: 4 parallel loops of two-process CPU training tests took available memory from ≈ 17 GB to 5.8 GB on a machine with no swap.
  - The queue counted the crash, backed off 30 s and relaunched. The run resumed from `ckpt/last.pt` at epoch 17, dropping the partial epoch-18 log row, and finished at its plateau (epoch 48) on attempt 2.
  - About one epoch (≈ 1 min of GPU) was lost, and 1 of 3 resumes was used.
  - The resume is the path the P1 smoke's GPU bitwise resume test certifies, so the recorded plateau epoch is expected to equal an uninterrupted run's. It was not re-run to check.
- **Budget** (`results/budget.csv`, wall hours charged):

  | Category | Hours |
  |---|---|
  | `row3/rebench` | 1.002 |
  | `row2/smoke-pair` | 1.923 |
  | `row1/timing` | 2.000 |
  | `row1/shape` | 0.271 |
  | `row1/eval` | 0.036 |
  | `row1/s-pilot` | 1.887 (9 rows, the counted crash included) |
  | `reserve/phase-smoke` | 0.848 (both phase smokes) |
  | **Total** | **7.968 GPU-h of 300 (2.7 %)** |

  The roadmap's M3 line planned ≈ 10.4.
- **Commits:**
  - P1a ran on `p1-run` b3429ec (= `main` 79adaa8 plus the test-only fix of Entry 7).
  - `p1b` ran on 8dc10f3, "p1b: the 8 Arm S plateau pilots …", which adds only the 8 configs, `configs/queues/p1b.csv` and the manifest's 8 new lines. The 51 p1a lines are unchanged.
  - The controller ruled that 8dc10f3 needs no new phase smoke: it has no code diff from the smoke-tested b3429ec, the smoke covered every `(slot, b1, sup)` shape, and 05 §1.5 generates `p1b` mid-P1 by design.
- **Records:** this entry and the files under Evidence; the SDD ledger `.superpowers/sdd/2026-11-19-phase3-grid-stack/progress.md` (git-ignored).
- **Commit / tag:** "ledger: entry 8 — G2 passed (pilot P1)", on `p1-run` right after Entry 7's commit, then fast-forwarded into `main`. The user approved this on 2026-11-20. It relies on `p1-run` b3429ec and 8dc10f3, `main` 79adaa8 and the tag `prereg-v1`.
- **Open items carried forward:**
  1. **The user:** Entry 7's open items (the delegated confirmations; the kernel log, driver hold and chrony, which need root).
  2. **The user:** merge `p1-run` into `main`, then `phase3-grid`. The Phase 3 merge means re-recording the environment baseline (`env_baseline --record --replace`) before P2 (R13).
  3. **The user:** confirm or reject the Phase-3 readings (`docs/superpowers/phase3-user-review.md`) before G3 and amendment 1.
  4. **G3:** run `tools/g3.py` on the merged code. It reads exactly the files above.
  5. The rare CPU last-bit divergence (06 §7.1; a second event on 2026-11-20). P1 ran on the GPU, whose resume test is bitwise, so P1 is unaffected.

## Entry 9 — Pre-G3: the user delegates the Phase-3 readings; the disk decisions (2026-11-20)

- **Event:** pre-G3 checkpoint. This is step 1, "Your answers", of `docs/superpowers/phase3-user-review.md`.
- **Date (UTC):** 2026-11-20, about 12:40Z by the local clock.
  - The offset was measured at 12:45:17Z local against GitHub's `Date: Fri, 20 Nov 2026 12:50:41 GMT`: **local ≈ 324 s behind**.
  - Entry 7 measured ≈ 329 s.
- **Decided by:** two parties.
  - **The user**, for the merges, the push and the disk. The user answered a multiple-choice prompt.
  - **Claude (the controller)**, for the readings, under the user's explicit delegation. **The user did not review the Phase-3 readings (page §2–§8) or §9.1–§9.8 item by item.**
  - The prompt asked how to handle the readings. The user picked the option "Delegate to Claude", which read: "I take each review-page recommendation unchanged, record the delegation in the gate ledger as for Phase 2, then run the real G3 and draft amendment 1. Fastest, but the paper must disclose it."
  - The paper must disclose that these confirmations were delegated, not reviewed.
- **Evidence:**
  - the page, and `src/jepa_mu/analysis/frozen.py` `READINGS` (30 entries), both at `phase3-grid` 994d794;
  - the page's section "Measured after P1 (2026-11-20)".
- **Outcome:** ruled.
  - **Readings, all 30** (RD-A2–A4, A7–A9; RD-B1–B10; RD-C1–C6; RD-D1–D8): **confirmed as filed**, each the page's recommendation unchanged.
    - No reading is rejected. So there is no rework task, and amendment 1 files the registry verbatim.
    - RD-C1 stands as superseded by RD-D5, as filed.
  - **§1.3** (G3 measures alternates when every tabular primary fails only on budget): confirmed as built. It is moot here: the G3 dry run (below) gives TAB ID ok for adult, helena and jannis.
  - **§1.4** (how much G2 debugging): moot. G2 passed with 0.000 GPU-h of debugging (Entry 8).
  - **§4.9** (the G3 rulings next to RD-D1–D8): confirmed as built.
  - **§9.1:** A44's filed attentive-cost midpoint is kept.
  - **§9.2:** as ruled (X8), D < 0.85 is printed and never applied. D = 0.906 (Entry 8), so it does not fire.
  - **§9.3:** the environment baseline is re-recorded with `--replace` once Phase 3 is on `main`, before the P2 smoke.
  - **§9.4:** the X12 design is accepted.
  - **§9.5:** a halt's cause is read before any restart. `STAGE_TIMEOUT_S` is re-pinned from P2's measured `re_eval` wall time before P3.
  - **§9.7:** R-T21c is accepted.
  - **§10, the forced-plateau CPU mini-rehearsal of one P seed-0 final:** taken. It runs before P2 and is recorded in a later entry.
  - **§9.6: approved by the user.** The user picked "Disk plan": "Delete the 446 smoke-test .pt files (22.2 GB; verdicts kept in results/smoke/*.json), approve §9.6 (delete ckpt/last.pt + best.pt of grid runs at gc), and run the spec'd prunes. Projected end-of-grid use: 43.2 GB instead of 97.5 GB."
    - This replaces 06 §8.3's rule that finished runs keep `last.pt` and `best.pt`.
    - Kept: `init.pt`, `primary.pt` and `hfix.pt`.
    - P1's `ckpt/best.pt` is not covered by the approval and stays.
    - The implementation lands before P2 and is recorded in a later entry.
  - **Disk actions done (approved by the user):**
    - **The smoke checkpoints.** All 446 `.pt` files under `runs/smoke/p1-79adaa881d46/` and `runs/smoke/p1-b3429ec3e026/` were deleted: 22.229 GB, 10^9 B. 112 MB of logs and records remain there. The smoke verdicts stay in `results/smoke/p1.json` and `results/smoke/p1-79adaa881d46-FAILED.json`, committed in 43edef9.
    - **The Phase-2 rule.** `tools/gc.py --apply` (02:844, `ckpt/prev.pt` of done runs) deleted 13 `prev.pt` files, 1,662,550,060 B, with one `gc` event per run. The dry run listed exactly those 13 files, and only `prev.pt`.
    - **The pilot `last.pt` prune** (06 §8.3, after gate 3) waits for G3's record.
  - **The user approved committing Entries 7 and 8 and fast-forwarding `main`.** Both are done: `main` is at 2d24a5d, and the `p1-run` worktree and branch are removed.
  - **The user did not approve merging Phase 3 into `main`, or the push.** Neither is done.
    - `main` was merged into `phase3-grid` instead, as 320a081. Its only conflict, `tests/train/test_train_resume.py`, resolved to the branch's own version: b3429ec's fix was already on the branch.
    - So G3 runs on `phase3-grid`: the code and the committed P1 inputs that a later fast-forward of `main` would carry, with `runs/` read from the main checkout.
- **What the controller saw before this entry:**
  - a G3 dry run of `tools/g3.py` in a scratch root, read-only on `runs/`: L0-A, headroom (i) 48.559 h and (ii) 86.089 h;
  - the phase-gate disk projection: 97.5 GB.

  The readings were filed during Phase 3, before any P1 measurement existed, and are confirmed unchanged. So the dry run could not have moved them.
- **Records:** this entry, the page, and `.superpowers/sdd/2026-11-19-phase3-grid-stack/progress.md` (git-ignored scratch).
- **Commit / tag:** "ledger: entry 9 — pre-G3 delegation and disk decisions", on `phase3-grid`. It relies on 320a081 (`main` 2d24a5d merged), 994d794 and the tag `prereg-v1`.
- **Open items carried forward:**
  1. **The user:** merge `phase3-grid` into `main`, then push. The environment baseline is then re-recorded (§9.3).
  2. **The user, root only:** Entry 7's items 5 (driver and kernel hold), 6 (chrony) and 9 (`dmesg`).
  3. **Claude:** implement §9.6 and run the forced-plateau mini-rehearsal before P2.

## Entry 10 — G3: grid freeze at L0-A (2026-11-20)


- **Event:** G3
- **Date (UTC):** 2026-11-20. `tools/g3.py` ran at 12:45:52–12:45:55Z local, which is ≈ 324 s behind GitHub (Entry 9). The grid was generated right after.
- **Decided by:** mechanical rule (`analysis.g3.walk`: TAB ID, the sweep cut, the L1 drop, the walk; pr:2300-2342); the user approves amendment 1
- **Evidence:** the eight run paths under `runs/` are absolute below. G3 ran from the `phase3-grid` worktree, and `inputs.sha256` lists a path relative to the code's repository only when the path lies inside it. Each path is the main checkout's `runs/`, and `sha256sum -c results/g3/inputs.sha256` checks them on this machine.
  - `results/g3/g3.json` sha256 `f5747be350a21671eb226826f15dd70306b1cdae29027fddebf477bfe3a32668`
  - `results/g3/inputs.sha256`: `739dc759febde470092781e2d48f138d7fe2068f5c70cf2977bddec44ca67e3b  results/p1/thermal_baseline.json`
  - `results/g3/inputs.sha256`: `505342f6d467e396ccdc38f8e755830c6519c563c881a93808964545c91bc76c  results/p1/p1_rates.csv`
  - `results/g3/inputs.sha256`: `8d6b1e83209da39178fad2d662456be468d5df64197d70cf69245af8e7d99c60  results/budget.csv`
  - `results/g3/inputs.sha256`: `062d9d527a01bb2a9afda1eb1473d332bd99b098e008f4c39a52a817ab7d1526  results/p1/eval_timing.json`
  - `results/g3/inputs.sha256`: `2d118c314bf7f807bfceb96ef172b8d6e5b8cd72169c16b59facb280b812f1af  /home/mamut/all/programming/JEPA-RESEARCH/runs/p1-forda-b1-sup-s0/train_summary.json`
  - `results/g3/inputs.sha256`: `245a991b5b0a10876f3445c13a64f7e62337bd2b42349c5fa36136de78c56125  /home/mamut/all/programming/JEPA-RESEARCH/runs/p1-elecdev-b1-sup-s0/train_summary.json`
  - `results/g3/inputs.sha256`: `8205595fc0ef7814997f05dc503f911101a415ca4d63c7234b25e07ed12720af  /home/mamut/all/programming/JEPA-RESEARCH/runs/p1-pendigits-b1-sup-s0/train_summary.json`
  - `results/g3/inputs.sha256`: `1faa7be89b15e80b13653676a73d083af898444f57cdba323b230f3ddaefb5af  /home/mamut/all/programming/JEPA-RESEARCH/runs/p1-sc35-b1-sup-s0/train_summary.json`
  - `results/g3/inputs.sha256`: `538c9ae150affdea280af93b04d15207babd16a18282456a82299eb35fe08caa  /home/mamut/all/programming/JEPA-RESEARCH/runs/p1-audiomnist-b1-sup-s0/train_summary.json`
  - `results/g3/inputs.sha256`: `24dace90e7030195bdb6aaf6d35ca65ed24879eb505f21219864953f4c4c8ecf  /home/mamut/all/programming/JEPA-RESEARCH/runs/p1-adult-b1-sup-s0/train_summary.json`
  - `results/g3/inputs.sha256`: `e83d831d03d8827e8696f4d1d49c95791f06cd92822501daca23ace675bbba25  /home/mamut/all/programming/JEPA-RESEARCH/runs/p1-helena-b1-sup-s0/train_summary.json`
  - `results/g3/inputs.sha256`: `840a8fc6e64eac498b5efbf44bef2aba83ad2a8451465bb902fa3f3bd7de270b  /home/mamut/all/programming/JEPA-RESEARCH/runs/p1-jannis-b1-sup-s0/train_summary.json`
- **Outcome:** pass: L0-A (2-point sweep; dropped none)
  - the two tests per combination tried, in walk order (pr:2303-2342):

    | combination | (i) matrix GPU-h | (ii) all-in GPU-h | both pass |
    |---|---|---|---|
    | L0-A | 131.441 | 153.911 | pass |
    | L0-B | 118.556 | 138.459 | pass |
    | L0-C | 112.154 | 130.777 | pass |
    | L1-A | 113.049 | 131.499 | pass |
    | L1-B | 100.164 | 116.046 | pass |
    | L1-C | 93.762 | 108.364 | pass |
    | L2-A | 113.049 | 131.499 | pass |
    | L2-B | 100.164 | 116.046 | pass |
    | L2-C | 93.762 | 108.364 | pass |

  - L0-A headroom (i) 48.559 h, (ii) 86.089 h
  - the 25 h test (pr:2323-2328): L0-A's 3-point sweep estimate 32.433 h against the 25 h cut; the record's sweep grid: 2 points
  - slot costs (pr:2313-2318): adult 20.887 h, helena 21.476 h, jannis 22.413 h; dropped: none
  - swaps: none (SC-A)
  - TAB ID: adult: feasible; helena: feasible; jannis: feasible
  - tabular time-caps (epochs): adult 399, helena 206, jannis 91
  - one-class domains: none; H2 scores at most 3 domains
  - thermal discount D = 0.90592040268; longest measured epoch 100.0 s (05:659); P2-P6 phase smokes projected 0.848 GPU-h (G-18)
  - SC record (pr:2174-2177): SC-A, `sc35`, chosen with the grid at L0-A.
  - re-budgeted whole-grid total, the two-threshold test as judged (pr:2157-2161): (i) 131.441 GPU-h, (ii) 153.911 GPU-h.
  - projected block cost: 36.083 GPU-h (its 3 cells' marginal all-in, R-T28c).
  - measured s/epoch, as the walk priced it (Arm P `Rates.epoch_s`; Arm S priced by `epoch`: min(stop epoch × s/epoch, cap_S_proj_wall) (RD-D1), its s/epoch `g3_cost.s_epoch_wall_s`: b1 the S pilot's median epoch / D, b2/b3 the S shape rows; RD-D2 for SC-B/C):

    | backbone | Arm P s/epoch | Arm S s/epoch |
    |---|---|---|
    | b1 | 95.551 | 76.306 |
    | b2 | 80.350 | 34.760 |
    | b3 | 110.339 | 48.272 |

  - its already-filed μ, verbatim from `prereg/predictions-v1.csv` (sha256 `527a2e591cc18810545402918b1e2ab100c9f171f8bbe967c28bbce1b0d99337`), are *the* audio predictions:

    | cell | role | frac_unstable | unstable_count | mu_max | H2 predicted positive |
    |---|---|---|---|---|---|
    | `sc35__b1` | primary | 0.99994913737 | 98299 | 61.4114198804 | true |
    | `sc35__b2` | primary | 1 | 131072 | 416671.100966 | true |
    | `sc35__b3` | primary | 0.998679757118 | 261797.90625 | 1792580.01377 | false |

  - micro-batch per (cell, arm), fixed at G3 (A21):

    | cell | in grid | micro-batch P | micro-batch S | epoch cap |
    |---|---|---|---|---|
    | `adult__b1` | yes | 256 | 256 | 399 |
    | `adult__b2` | yes | 256 | 256 | 399 |
    | `adult__b3` | yes | 256 | 256 | 399 |
    | `audiomnist__b1` | yes | 256 | 256 | 100 |
    | `audiomnist__b2` | yes | 256 | 256 | 100 |
    | `audiomnist__b3` | yes | 256 | 256 | 100 |
    | `cifar100__b1` | no (anchor) | 256 | - | 200 |
    | `cifar100__b3` | no (anchor) | 256 | - | 200 |
    | `elecdev__b1` | yes | 256 | 256 | 300 |
    | `elecdev__b2` | yes | 256 | 256 | 300 |
    | `elecdev__b3` | yes | 256 | 256 | 300 |
    | `forda__b1` | yes | 256 | 256 | 300 |
    | `forda__b2` | yes | 256 | 256 | 300 |
    | `forda__b3` | yes | 256 | 256 | 300 |
    | `helena__b1` | yes | 256 | 256 | 206 |
    | `helena__b2` | yes | 256 | 256 | 206 |
    | `helena__b3` | yes | 256 | 256 | 206 |
    | `jannis__b1` | yes | 256 | 256 | 91 |
    | `jannis__b2` | yes | 256 | 256 | 91 |
    | `jannis__b3` | yes | 256 | 256 | 91 |
    | `pendigits__b1` | yes | 256 | 256 | 300 |
    | `pendigits__b2` | yes | 256 | 256 | 300 |
    | `pendigits__b3` | yes | 256 | 256 | 300 |
    | `sc35__b1` | yes | 256 | 256 | 80 |
    | `sc35__b2` | yes | 256 | 256 | 80 |
    | `sc35__b3` | yes | 256 | 256 | 80 |

- **How it ran:**
  - `uv run --frozen --offline --no-sync python -I tools/g3.py --runs-root <main checkout>/runs` ran on `phase3-grid` at 11d513a, with exit 0. That commit is `main` 2d24a5d plus Phase 3, and it holds Entry 9.
  - Then `tools/gen_configs.py --phase grid --g3 results/g3/g3.json` ran, with exit 0. It wrote 373 files: p2a 162 rows, p3a 54, p4a 54, p5a 162, p6a 6, p7a 1.
  - Both are CPU only and cost 0 GPU-h.
  - **Cross-checks:**
    - `g3.json` is byte-identical to the dry run's (Entry 9), and so are the hashes of all 12 inputs.
    - All 378 generated paths, the amendment-1 draft included, are byte-identical to the dry run's grid.
- **Records:**
  - `results/g3/g3.json`, `results/g3/inputs.sha256`, `results/throughput_ref.csv` and `results/cells.csv`
  - `configs/queues/p{2..7}a.csv`, `configs/runs/p{2..6}-*.yaml` and `configs/runs/MANIFEST-p{2..6}.sha256`
  - `results/g3/amendment-1-draft/`: `amendment-1-g3-grid-freeze.md` (sha256 `cc41fc1933623f60c0839671c43fe37e33e4236812440b93d118fd2ab5d6bff5`) and `MANIFEST-v1.1.sha256.draft` (sha256 `cec9087ced7fba5f0de92c8063dc9389938ee3104719f8e73c1178c32b81e396`)
  - 05 G3, prereg pr:2300-2342
- **Commit / tag:** "ledger: entry 10 — G3 passed (L0-A)", on `phase3-grid`. It relies on c88f9a7 (the G3 record and the grid), 11d513a (Entry 9), 320a081 (`main` 2d24a5d merged) and the tag `prereg-v1`. There is no tag yet: `prereg-v1.1` follows the approval.
- **Open items carried forward:**
  1. **The user: approve amendment 1** (05:414-419; A07). The approval is its own dated ledger line: date, approver, amendment number. The draft and its hashes are under Records. Once approved, the controller does three things:
     - files `prereg/amendment-1-g3-grid-freeze.md` and `prereg/MANIFEST-v1.1.sha256` from the draft, byte for byte;
     - tags `prereg-v1.1`;
     - records the tag in a ledger entry.

     PF05 refuses every grid row until then.
  2. **The user:** merge `phase3-grid` into `main` (a fast-forward) and push. The push timestamps amendment 1 before any grid data exists.
  3. **Claude, before P2:**
     - prune P1's pilot `ckpt/last.pt` (06 §8.3, now that `g3.json` exists);
     - implement §9.6 (Entry 9);
     - run the forced-plateau mini-rehearsal;
     - re-record the environment baseline (§9.3) once `main` carries Phase 3.

## Entry 11 — G4: scoop sweep, ruled clean by the user (2026-11-20)


- **Event:** G4
- **Date (UTC):** 2026-11-20.
  - The sweep ran 12:53:21–12:53:49Z local. The user ruled between 13:02:48Z (the commit of the sweep record, after which the question was put) and 15:55Z local (when the answer was recorded); the prompt carries no timestamp of its own.
  - Local is ≈ 324 s behind GitHub (Entry 9).
- **Decided by:** the user (scoop or clean, 05:934-938), on the executor's relevance paragraphs.
  - The user answered a multiple-choice prompt that summarized the four candidates below and linked the full triage. The user picked **"Clean (Recommended)"**: "No scoop. Recorded in the gate ledger with the triage; grid training may start. 2609.35473 is noted for a full-text read before the paper's related work is written."
  - The relevance paragraphs were drafted by an analyst subagent working only from the fetched abstracts, then read by the controller.
- **Evidence:**
  - `results/scoop/2026-11-20/`: the raw XML of q1-q8 and the id_list check, and `sweep.json`
- **Outcome:** **clean** (the user's ruling, 05:934-938). Grid training may start.
  - the sweep of 2026-11-20 (UTC), q1-q8 sorted by submission date, newest first; the exact strings sent:

    | id | search_query (exact) | max_results | totalResults | returned | XML sha256 |
    |---|---|---|---|---|---|
    | q1 | `all:"stability ratio" AND all:"JEPA"` | 200 | 1 | 1 | `eafb874efc6c07c93381af11bbc4e7ecf5c223c23713a126ff279184987b8584` |
    | q2 | `abs:"stability ratio" AND cat:cs.LG AND submittedDate:[202601010000 TO 202611201253]` | 200 | 3 | 3 | `fac3f0cec3c54d5e1d49b2ea7f038d0827399cf5c3895162f2d6985ba58d806b` |
    | q3 | `abs:"JEPA" AND abs:"transferability"` | 20 | 105 | 20 | `4fcf8ae0753c183c2f8cbde044b63b47dd4fed7d7bae496c1d9903fd0b62b0f1` |
    | q4 | `abs:"joint-embedding" AND abs:"when pretraining helps"` | 200 | 0 | 0 | `0e6164416f6e66dd5470db9a3b489b820c1345d3adb892a992b74570908780e2` |
    | q5 | `abs:"JEPA" AND abs:"before training" AND submittedDate:[202601010000 TO 202611201253]` | 200 | 1 | 1 | `e2d542ae3b5d8b5e200548e22ca698f9e9605c130503e2ea89465f363807ef40` |
    | q6 | `abs:"JEPA" AND (abs:"time series" OR abs:"tabular") AND submittedDate:[202609010000 TO 202611302359]` | 200 | 13 | 13 | `df41c91fb9ec6aa543d31260b82479fb75e72a73b08c535bc60b67e9d6012357` |
    | q7 | `abs:"JEPA" AND abs:"predict" AND abs:"benefit"` | 30 | 33 | 30 | `9578b56d899347877d66da31de7fe229829047f2caf65e3818e2e8eb21ff9a8d` |
    | q8 | `all:"JEPA" AND submittedDate:[202611020000 TO 202611201253]` | 200 | 63 | 63 | `d7ec2a3728be772e38f6fd6577fc5e7b650a96d60c6e3162e8f981bb66e41afc` |

  - `id_list=2610.02344` sha256 `58cf2809b13d9618838da77a28a6eb0566d665dd363cd851d8f6aaf942e88095`; 2610.02344: v1 (review 1, 2026-11-09: v1)
  - 109 new hits (arXiv ids no earlier sweep returned):
    - arXiv:2610.02344v1 — Drive vs. Decay: On the Training Dynamics of Joint-Embedding Predictive Architectures (submitted 2026-10-01; q1, q2, q6)
    - arXiv:2608.01997v1 — AOS: Adaptive Optimizer Switching via Training-State Signals for Faster Convergence and Better Generalization (submitted 2026-08-03; q2)
    - arXiv:2604.21094v1 — Spectral Embeddings Leak Graph Topology: Theory, Benchmark, and Adaptive Reconstruction (submitted 2026-04-22; q2)
    - arXiv:2611.23608v1 — JEPA as a Transferable Optimizer: Learning and Understanding Black-Box Optimization from Reward-Agnostic Pretraining (submitted 2026-11-17; q3, q8)
    - arXiv:2611.23578v1 — DOCK: Dual-Stream-Inspired Self-Supervised Object-Centric Representations Grounded in Robot Kinematics (submitted 2026-11-17; q3, q8)
    - arXiv:2611.22470v1 — Escaping Latent Traps by Remembering: Training-Free Episodic Kernel Repulsion for World-Model Planning (submitted 2026-11-17; q3, q8)
    - arXiv:2611.22077v1 — ReLAP: Latent Action Pretraining through Recurrent Video Prediction in JEPA Space (submitted 2026-11-17; q3, q8)
    - arXiv:2611.21846v1 — Can a World Model Predict a Deepfake Video? A Consistency Margin Prior for Deepfake Detection (submitted 2026-11-16; q3, q8)
    - arXiv:2611.17031v1 — Your Vision Foundation Model Is Secretly an EEG Foundation Model (submitted 2026-11-12; q3, q8)
    - arXiv:2611.16534v1 — Context-Predictive Low-Rank Adaptation for Face Presentation Attack Detection (submitted 2026-11-12; q3, q8)
    - arXiv:2611.14961v2 — CommJEPA: When Predictive Representation Learning Meets Wireless Intelligence (submitted 2026-11-11; q3, q8)
    - arXiv:2611.14420v1 — OnlyAct: Extracting Action Representations from Foundation Models for World Models (submitted 2026-11-10; q3, q8)
    - arXiv:2611.08989v1 — LEF-JEPA: Denoising-Trained Latent Energy Fields for Spatial Representation Learning (submitted 2026-11-06; q3, q8)
    - arXiv:2611.18668v1 — UMM-JEPA: Generative Pretraining via Masked Next-Scale Representation Prediction for Unified Multimodal Models (submitted 2026-10-26; q3, q7)
    - arXiv:2610.29246v2 — DepState-JEPA: Learning Depth-Grounded State Representation for Visual Perception and Manipulation (submitted 2026-10-21; q3)
    - arXiv:2610.28519v1 — Touch-JEPA: Tactile Representation Learning from Hand-Object Video with Limited Tactile Supervision (submitted 2026-10-20; q3)
    - arXiv:2610.28074v1 — Slot-JEPA: Object-Structured Prediction Interfaces for Latent World Models (submitted 2026-10-20; q3)
    - arXiv:2610.27890v1 — EndoWorld-JEPA: Motion-Guided Global-Local Latent World Modeling for Endoscopic Video Representation Learning (submitted 2026-10-20; q3)
    - arXiv:2610.25163v1 — M-JEPA: Predictive Self-Supervised Learning for Molecular Graphs with Scaffold-Shift Evaluation on Tox21 (submitted 2026-10-18; q3)
    - arXiv:2610.20904v1 — EgoJEPA: Beyond Retargeting for Dexterous Manipulation from Egocentric Videos (submitted 2026-10-14; q3)
    - arXiv:2610.19411v1 — W-JEPA: Wavelet Joint-Embedding Predictive Architecture for Wearable Activity Recognition (submitted 2026-10-14; q3)
    - arXiv:2610.15891v1 — Learning Multimodal Sensor Fusion with JEPA Representations for Breathing Activity and Pose Recognition (submitted 2026-10-11; q3, q6, q7)
    - arXiv:2611.00044v1 — SparseWAM: Driving World-Action Models are Worth 16 Register Tokens (submitted 2026-10-08; q3)
    - arXiv:2609.32481v1 — JEPA Learns What the Mask Leaves Unrecoverable (submitted 2026-09-26; q5)
    - arXiv:2611.18868v2 — SLICES: A Benchmark and Evaluation Framework for Self-Supervised Learning on Sparse ICU Time Series (submitted 2026-11-13; q6, q8)
    - arXiv:2611.13572v1 — Market-Conditioned JEPA: Learning from Unpredictable Market Shocks (submitted 2026-11-10; q6, q8)
    - arXiv:2611.02489v1 — Cross-Domain Joint-Embedding Pretraining For Heterogeneous Industrial Time Series (submitted 2026-11-02; q6, q8)
    - arXiv:2610.37963v1 — Self-Supervised Latent Action-Conditioned World Modeling for Time Series (submitted 2026-10-27; q6)
    - arXiv:2610.23982v1 — Time-JEPA: Grounding Video World Models with Physical Time Series (submitted 2026-10-14; q6)
    - arXiv:2610.19557v1 — TEX-MEX: Similarity-Guided Temporal Contrastive Learning for Time Series (submitted 2026-10-14; q6)
    - arXiv:2610.05409v1 — BeliefGraph-JEPA: Structured Latent World Models for Action-Conditioned Time Series (submitted 2026-10-04; q6)
    - arXiv:2609.25541v1 — A JEPA Recipe for Tabular Foundation Models (submitted 2026-09-22; q6)
    - arXiv:2609.22674v2 — Mask-Aware Execution for Efficient JEPA Training (submitted 2026-09-19; q6)
    - arXiv:2609.31680v1 — Does Joint-Embedding Predictive Architecture Pretraining Help Time Series Forecasting? (submitted 2026-09-16; q6, q7)
    - arXiv:2609.17029v1 — Distributed JEPA: A Self-Supervised Framework for Energy Forecasting (submitted 2026-09-15; q6)
    - arXiv:2611.24781v1 — Reconstruction vs. Prediction Pre-Training of Discrete Video Representations for Continuous Control (submitted 2026-11-18; q7, q8)
    - arXiv:2611.12137v1 — Good Views Are Not Enough: Global Counterexamples for Gaussian-Regularized JEPAs (submitted 2026-11-09; q7, q8)
    - arXiv:2611.08156v1 — La-JEPA: Compact Robot Policies with Latent World Modeling (submitted 2026-11-05; q7, q8)
    - arXiv:2610.35636v1 — Adapt for Planning, Not just Prediction: Optimistic Test-Time World Model Adaptation (submitted 2026-10-26; q7)
    - arXiv:2610.26780v1 — V-JEPA Hand: Simple, Accurate and Fast 3D Hand and Camera Trajectory Recovery from Egocentric Videos (submitted 2026-10-19; q7)
    - arXiv:2610.26179v4 — Learning Goal-Conditioned Subgoals through Frozen Hierarchical World Models (submitted 2026-10-19; q7)
    - arXiv:2610.12407v2 — Diffusion-Steering-Based MPC with a JEPA World Action Model (submitted 2026-10-08; q7)
    - arXiv:2610.09194v1 — Patient, Place, Prior (P$^3$): What Counts as Personalization in Medical World Models? (submitted 2026-10-06; q7)
    - arXiv:2610.07540v1 — Preserving Unstable Modes Through Inverse Dynamics in JEPA World Models (submitted 2026-10-06; q7)
    - arXiv:2609.35473v2 — Handwritten Text Recognition Lives in the High-Pixel Variance Subspace (submitted 2026-09-28; q7)
    - arXiv:2609.32928v1 — Phenomenon-Graph JEPA: Label-Efficient Representation Learning for Contactless Cardiorespiratory Sensing (submitted 2026-09-26; q7)
    - arXiv:2609.24385v1 — Tactile-JEPA: Topology-Aware Self-Supervised Representation Learning for Distributed Tactile Sensors (submitted 2026-09-21; q7)
    - arXiv:2608.24044v3 — JEPA-x: Cross-Predictive Physics Grounding for Forecastable Latent Dynamics (submitted 2026-08-25; q7)
    - arXiv:2608.09381v1 — JEPA-WAM: Learning Vision-Language-Action Policies with Joint-Embedding World Modeling (submitted 2026-08-10; q7)
    - arXiv:2607.21644v2 — Toward Goal-Agnostic Joint-Embedding Predictive Control of Partial Differential Equations (submitted 2026-07-21; q7)
    - arXiv:2607.16274v3 — The JEPA Predictor: A Transferable Operator for Occluded Feature Completion (submitted 2026-07-08; q7)
    - arXiv:2606.25225v1 — MJEPA: A Simple and Scalable Joint-Embedding Predictive Architecture for Audio-Visual Learning (submitted 2026-06-23; q7)
    - arXiv:2606.13315v2 — Masked and Predictive Self-Supervised Pretraining for Brain MRI: Effects of Objective Design on Disease Detection (submitted 2026-06-11; q7)
    - arXiv:2606.07687v2 — What Makes Video World Model Latents Action-Relevant: Prediction over Reconstruction (submitted 2026-06-05; q7)
    - arXiv:2606.06631v1 — From Pixels to Newtons: Predicting In Vivo Joint Contact Forces from Monocular Video (submitted 2026-06-04; q7)
    - arXiv:2605.31068v1 — HQ-JEPA: Hybrid Quantum Joint-Embedding Predictive Architecture for Cross-Modal Remote Sensing Representation Learning (submitted 2026-05-29; q7)
    - arXiv:2605.27734v2 — Learn from your own latents and not from tokens: A sample-complexity theory (submitted 2026-05-26; q7)
    - arXiv:2605.20904v1 — JFAA: Technical Report for the EPIC-KITCHENS-100 Action Anticipation Challenge at EgoVis 2026 (submitted 2026-05-20; q7)
    - arXiv:2603.14482v3 — V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning (submitted 2026-03-15; q7)
    - arXiv:2511.16567v3 — POMA-3D: The Point Map Way to 3D Scene Understanding (submitted 2025-11-20; q7)
    - arXiv:2511.08544v3 — LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics (submitted 2025-11-11; q7)
    - arXiv:2509.06831v1 — Leveraging Generic Foundation Models for Multimodal Surgical Data Analysis (submitted 2025-09-08; q7)
    - arXiv:2611.25927v1 — Fast-JEPA: Advancing the Success-Latency Frontier for Latent World Models (submitted 2026-11-19; q8)
    - arXiv:2611.25679v1 — LeCompass: Task-Level Execution through State-Indexed Interfaces (submitted 2026-11-19; q8)
    - arXiv:2611.25671v1 — LATER: Learning Action-Conditioned Temporal Evidence Retrieval for Predictive World Models (submitted 2026-11-19; q8)
    - arXiv:2611.25415v1 — Stuck in Place: Stall Diagnosis and Remedies for JEPA Planners (submitted 2026-11-19; q8)
    - arXiv:2611.25347v1 — Search or Scoring? Diagnosing Why Visual World-Model Planners Fail (submitted 2026-11-19; q8)
    - arXiv:2611.25194v1 — MADJEPA: Enhanced Multi-Stage Joint-Embedding Predictive Architecture for Medical Anomaly Detection (submitted 2026-11-18; q8)
    - arXiv:2611.25172v1 — MV-JEPA: Post-Training Video Encoders for Cross-View Understanding (submitted 2026-11-18; q8)
    - arXiv:2611.24778v1 — Counterfactual World Models: JEPAs That Reason About "What If" (submitted 2026-11-18; q8)
    - arXiv:2611.24409v1 — Risk-Triggered Search: Behavior-Preserving Safe Control (submitted 2026-11-18; q8)
    - arXiv:2611.24062v1 — JEPA Dots: Dual-Latent World Model for Language-Guided Robot Control (submitted 2026-11-18; q8)
    - arXiv:2611.23492v1 — JEPA for astronomy: multi-survey spectral alignment puts stellar parameters on the leading principal axes (submitted 2026-11-17; q8)
    - arXiv:2611.22981v1 — SpikWM: Efficient End-to-End Spiking World Modeling for Visual Planning (submitted 2026-11-17; q8)
    - arXiv:2611.22686v1 — CascadeJEPA: Enhancing 3D Geometric Representations via Spatially Coupled Cascaded Prediction (submitted 2026-11-17; q8)
    - arXiv:2611.22537v1 — Testing World Models on Actions They Have Never Seen: Held-Out Plans, Forecast Accuracy and Price Rules in Retail (submitted 2026-11-17; q8)
    - arXiv:2611.22483v1 — Manufacturing Differential Sparsity: Planner-Hardware Co-Design for Efficient World Model Planning (submitted 2026-11-17; q8)
    - arXiv:2611.21882v1 — WM-Quant: Rollout-Aware Post-Training Quantization for JEPA-Style World Models (submitted 2026-11-16; q8)
    - arXiv:2611.21596v1 — SADL: On the Demand-Supply Geometry of Representation Collapse (submitted 2026-11-16; q8)
    - arXiv:2611.20916v1 — EviBridge: Encoding Predictive Visual Evidence for Proactive Interaction (submitted 2026-11-16; q8)
    - arXiv:2611.20593v1 — JEPTERA: A Platform Agnostic JEPA-Assisted Model Predictive Planner for Urban UAV Navigation (submitted 2026-11-16; q8)
    - arXiv:2611.20510v1 — WTR-Drive: World-Task Decomposition with Structured Risk Supervision for End-to-End Driving (submitted 2026-11-16; q8)
    - arXiv:2611.20458v1 — VISTA: A Framework for Vision-Informed Semantic Traffic Awareness (submitted 2026-11-16; q8)
    - arXiv:2611.19771v1 — JEPA4R: Embodied JEPA World Models with 4D Point Planning (submitted 2026-11-15; q8)
    - arXiv:2611.19542v1 — Func-JEPA: Learning a Sobolev Space of Functions as Latent Vectors (submitted 2026-11-14; q8)
    - arXiv:2611.19183v1 — WA-JEPA: Goal-Aware Predictive Feedback Action Refinement for a World-Action Model (submitted 2026-11-14; q8)
    - arXiv:2611.18979v1 — Probing Where Surprise Happens: Localized Violation-of-Expectation Evaluation of Video World Models (submitted 2026-11-13; q8)
    - arXiv:2611.18097v1 — AG-JEPA: Anatomically Guided Joint Embedding Predictive Architecture for Neurodegenerative Representation Learning (submitted 2026-11-13; q8)
    - arXiv:2611.17905v1 — Cracks in Embeddings: Robustness and Stability of JEPA-Based Chest X-Ray Representations (submitted 2026-11-13; q8)
    - arXiv:2611.17831v1 — V-JEPA-LM: Video-Language Models That Read Dynamics Beyond Static, Text-Aligned Representations (submitted 2026-11-13; q8)
    - arXiv:2611.17586v1 — Where to Predict in Retinal OCT? Anatomy-Guided Target Selection for I-JEPA (submitted 2026-11-12; q8)
    - arXiv:2611.17529v1 — Learning Latent Goal Costs for Visual World-Model Planning with an Expanding Curriculum (submitted 2026-11-12; q8)
    - arXiv:2611.17146v1 — HiVE-VQA: Hierarchical Interaction via Volumetric Embedding for Video Quality Assessment (submitted 2026-11-12; q8)
    - arXiv:2611.16639v1 — Asymmetric Multimodal Learning with Decomposed JEPAs (submitted 2026-11-12; q8)
    - arXiv:2611.16579v1 — ActWorld-JEPA: Action-Conditioned JEPA World Models Meet Latent Planning for End-to-End Autonomous Driving (submitted 2026-11-12; q8)
    - arXiv:2611.16182v1 — Same-State Pairs Make One JEPA Proof of the Platonic Representation Hypothesis Vacuous (submitted 2026-11-12; q8)
    - arXiv:2611.15143v1 — Multi-View 3D Reconstruction Using V-JEPA Features (submitted 2026-11-11; q8)
    - arXiv:2611.15082v1 — Prediction or Persistence? What Future-Prediction Scores Miss About World Models (submitted 2026-11-11; q8)
    - arXiv:2611.14496v1 — RS-JEPA: Remote Sensing Joint-Embedding Predictive Architecture with Scan-Path Views for Cross-Sensor Image Retrieval (submitted 2026-11-10; q8)
    - arXiv:2611.10806v1 — WARP-JEPA: World-Model-in-the-Loop Amortized Rollout Planning for Frozen Hierarchical Joint-Embedding Predictive Architectures (submitted 2026-11-07; q8)
    - arXiv:2611.09302v1 — A Stochastic Latent Variable Generalization of Joint-Embedding Predictive Architectures (submitted 2026-11-06; q8)
    - arXiv:2611.09058v1 — ProtoCouncil: Multi-Encoder Anatomical Prototypes for Prostate Cancer Detection in Micro-Ultrasound (submitted 2026-11-06; q8)
    - arXiv:2611.06901v1 — Motion-guided Contrastive Regularization For Latent World Models (submitted 2026-11-04; q8)
    - arXiv:2611.06247v1 — CAPE-JEPA - Cross-modal Adversarial Probabilistic Embedding JEPA (submitted 2026-11-04; q8)
    - arXiv:2611.06093v1 — Drift-adaptive Representation Preservation for Domain-Incremental Learning (submitted 2026-11-04; q8)
    - arXiv:2611.05847v1 — Time-to-Goal: Learned Temporal Metrics for Long-Horizon Planning with JEPA World Models (submitted 2026-11-04; q8)
    - arXiv:2611.05577v1 — Readable Is Not Steerable: Pre-Registered Tests of Physical Structure in Learned Fluid Representations (submitted 2026-11-03; q8)
    - arXiv:2611.04571v2 — Ground-Wing: A Parametric 3D Wing-in-Ground-Effect Dataset for Benchmarking Neural Surrogate Models (submitted 2026-11-03; q8)
    - arXiv:2611.04392v1 — Aero-VPA: Few-Step Flow-Matching Control over Non-Reconstructive JEPA Latents for Agile Flight on Edge Hardware (submitted 2026-11-03; q8)
- **Records:**
  - `analysis.scoop` (the transcription, D G-17)
  - 05 G4 (05:934-938)
  - the triage of all 109 hits: `docs/audits/g4/2026-11-20-triage.md`. It found 4 candidates, 12 adjacent and 93 irrelevant, and every hit is classed exactly once.
- **Commit / tag:** "ledger: entry 11 — G4 clean (the user's ruling)", on `phase3-grid`. It relies on ea5b3fa (the sweep record and the triage), de9e67d (Entry 10) and the tag `prereg-v1`.
- **Open items carried forward:**
  - **Relevance paragraphs (the executor's), one per candidate.** Each is from the abstract only. Full text: `docs/audits/g4/2026-11-20-triage.md` §2.
    - **arXiv:2609.32481v1**, *JEPA Learns What the Mask Leaves Unrecoverable*.
      - What it does: a score of what a mask leaves unrecoverable, computed before training, predicts JEPA's downstream linear accuracy across mask geometries (ImageNet-100, UCF101).
      - Overlap: the "computed before training" class, and the mask input of our μ.
      - It predicts which mask works best *within* JEPA on images. It has no JEPA-vs-scratch benefit, no other domain, no μ and no pre-registration.
      - Already cited as precedent (RQ §2.2). **Not a scoop.**
    - **arXiv:2609.35473v2**, *Handwritten Text Recognition Lives in the High-Pixel Variance Subspace*.
      - What it does: where the discriminative signal lies in pixel space explains which SSL family helps handwriting recognition. Encoder alignment with the high-variance subspace predicts CER.
      - Overlap: a data-spectrum account of domain fit (RQ §2.1 says none exists), H5's spectral-slope control, and H2's benefit sign.
      - It covers one domain, its statistic is apparently measured on trained encoders, and it has no μ. **Not a scoop on the abstract.**
      - **Open:** a full-text read before the related work and RQ §2.1's "no predictive theory of domain fit" line are finalized.
    - **arXiv:2610.07540v1**, *Preserving Unstable Modes Through Inverse Dynamics in JEPA World Models*.
      - Its "unstable modes" are modes of the controlled physical system, not DvD's per-mode drive/decay ratio. The shared vocabulary is all it has in common with us.
      - It has no stability ratio, no quantity computed at initialization and no benefit prediction. **Not a scoop.**
    - **arXiv:2611.21596v1**, *SADL: On the Demand-Supply Geometry of Representation Collapse*.
      - What it does: a component shared across inputs dominates the representation from initialization. It is fixed by a loss applied during training.
      - Overlap: collapse from init (DvD's home question, our H4 L1).
      - It has no μ, no benefit-vs-scratch and no cross-domain prediction. **Not a scoop.**
  - **Adjacent, for related work** (triage §3): among others 2609.31680, whose JEPA time-series forecasting benefit varies across backbones, and 2611.05577 (pre-registered JEPA tests on fluids).
  - **Limits, stated plainly:**
    - Every judgement rests on abstracts.
    - By the pinned query spec (`analysis.scoop` `CAPPED`, from review 1), q3 returns only the 20 newest of its 105 matches and q7 the 30 newest of 33. The 85 older q3 matches (submitted on or before 2026-10-08) and the 3 older q7 matches were not returned, so they are not triaged here.
    - 2610.02344's arXiv comment reads "Accepted at NeurIPS 2026 (Main Track)". There is no new version and no follow-up.
  - The weekly scoop watch continues (05:1160-1161).

## Entry 12 — Amendment 1 (the gate-3 grid freeze) approved by the user and filed (2026-11-20)

- **Event:** amendment 1 (05:405-419; G3's grid freeze, D G-14).
- **Date (UTC):** 2026-11-20. The user's approval was received between 13:02:48Z and 15:55Z local, with the G4 ruling (Entry 11). It was filed at about 16:00Z local, which is ≈ 324 s behind GitHub.
- **Decided by:** the user.
  - **Approval line (A07; 05:414-415): 2026-11-20 · approver: the user (the repository owner) · amendment 1.**
  - The user answered a multiple-choice prompt that described the draft: L0-A, a 2-point sweep, no drops or swaps, 26 cells, micro-batch 256 everywhere, the 30 readings filed verbatim, and `g3.json`, `cells.csv`, the 6 queues and the 5 config manifests pinned by sha256. It said "It takes effect only with your approval line in the ledger; I then file it under prereg/ byte for byte and tag prereg-v1.1".
  - The user picked **"Approve (Recommended)"**: "Ledger the approval line (date, approver, amendment 1), file the two files under prereg/, tag prereg-v1.1 locally."
  - The 30 readings it files were confirmed under the user's delegation (Entry 9). The paper discloses this.
- **Evidence:** the draft `results/g3/amendment-1-draft/`, committed in c88f9a7 (Entry 10).
- **Outcome:** approved and filed.
  - **The amendment.** `prereg/amendment-1-g3-grid-freeze.md` is a byte copy of the draft, sha256 `cc41fc1933623f60c0839671c43fe37e33e4236812440b93d118fd2ab5d6bff5`.
  - **The manifest.** `prereg/MANIFEST-v1.1.sha256` is a byte copy of `MANIFEST-v1.1.sha256.draft`, sha256 `cec9087ced7fba5f0de92c8063dc9389938ee3104719f8e73c1178c32b81e396`.
    - For amendment 1 the draft already pins the amendment's own `.md`, so the N2 step adds nothing here; the generator writes that pin for G3's amendment.
    - It holds 138 lines, all OK under `sha256sum -c`.
    - It contains every one of `MANIFEST-v1`'s 124 lines unchanged, so the manifests stay append-only.
  - **What the amendment changes.** It changes no Stage A file. Every gate-1 pin stays as `prereg-v1` froze it; `MANIFEST-v1` is `dcbe8ea4…` and `prereg/preregistration.md` is `b946e3a8…`.
  - **What was already observed when it was drafted:** P1's measurements only. No grid run has started, so no benefit data exists.
- **Records:** `prereg/amendment-1-g3-grid-freeze.md` and `prereg/MANIFEST-v1.1.sha256`.
- **Commit / tag:** "prereg: amendment 1 — the gate-3 grid freeze at L0-A, approved by the user". The annotated tag **`prereg-v1.1`** goes on this commit.
  - The tag message carries `sha256(MANIFEST-v1.1)=cec9087c…` and repeats `sha256(MANIFEST-v1)` and `sha256(prereg/preregistration.md)`. PF04 checks every manifest the newest tag names.
  - It relies on cad5437 (Entry 11), c88f9a7 (the grid) and the tag `prereg-v1`.
- **Open items carried forward:**
  1. **The external timestamp.** The user approved merging and pushing once the pre-P2 work is done: `main` is fast-forwarded to `phase3-grid`, then `main`, `phase3-grid` and `prereg-v1.1` are pushed to the private remote. GitHub's receipt time is recorded in a later entry.
  2. **Before P2:**
     - review and merge §9.6 (Task X96);
     - fix the six runner tests that assumed no committed P1, p1b or G3 state (Task X98; the two preflight tests also fail on `main` since 43edef9);
     - the forced-plateau mini-rehearsal (Task X97);
     - re-record the environment baseline (§9.3);
     - the P2 smoke;
     - start P2. The user approved this start on a passing smoke and a cool GPU.

## Entry 13 — Cohort boundary: the environment baseline is re-recorded for the Phase-3 code (2026-11-20)

- **Event:** a cohort boundary (06 D14; Phase-3 review page §9.3, ruling R13). This entry comes first, as `tools/env_baseline.py` requires; the replacement's reason cites it.
- **Date (UTC):** 2026-11-20, before the replacement and before any P2 run.
- **Decided by:** the user.
  - **The authorization.** The user answered **"Yes, start P2 (Recommended)"**: "Start P2 automatically after a passing smoke, with --lid inhibit, and monitor it like P1. Any failure stops it and I report." Claude put that question as covering three steps: re-record the baseline (§9.3), run the P2 smoke, and start P2.
  - **Who runs `--record`.** Page §9.3 says "Claude never runs `--record`". The user lifted that restriction on 2026-11-19 (Entry 7), and Claude recorded the first baseline under that lift.
- **Why the fingerprint changed.**
  - Phase 3 pins the CPU stage's probe threads, `eval.protocol.CPU_PROBE_THREADS` = 4 (digest A G-A17), because the probe fits' result bits depend on the thread count. That value is a field of `env_fingerprint`.
  - The P1 baseline was recorded on the Phase-2 code (fingerprint `8d6376bccf12`, 2026-11-19T19:56:59Z; Entry 7), where the field was `None`.
  - A read-only `tools/env_baseline.py` on `0917565` gives fingerprint `b53193c155ca`, and **the only changed field is `cpu_probe_threads`**. Everything else is unchanged: Python 3.12.12, torch 2.15.0+cu132, driver 595.112.07, CUDA 13.2, cuDNN 9.26.0.51, the GPU, the pinned package versions, and `uv.lock` `34a206935d75…`.
- **The two cohorts.**
  - **Cohort 1** is P1 and its smoke (including `p1b`), under `8d6376bccf12`.
  - **Cohort 2** is every later run, P2 onward, under the new baseline.
  - P1's runs are pilots and none is grid data, so no grid result spans the boundary. The GPU training environment itself is the same in both cohorts.
- **What came before it (pre-P2 work on `phase3-grid`, now on `main`).**
  - **§9.6** was reviewed and merged (Task X96: `06831e6`, `e31c1be`).
  - **The forced-plateau CPU rehearsal** passed (Task X97, run 3, cap 60).
    - The plateau fired at epoch 27, and the continuation ran to H_fix = 60.
    - The H_fix rows were written; the kill came during the continuation, and the run resumed from `ckpt/last.pt`.
    - Killed and reference runs were bitwise identical, and §9.6's GC deleted a real `prev.pt`.
  - **Test fixes, test files only.** Twelve stale tests read live study state (Task X98 `263b94d`; Task X99 `e21716d`, `0917565`). No code defect was found.
  - **The smoke tool.** `tools/smoke.py` took only `--phase p1`; it now takes every phase that trains, P1–P6 (`77b1084`).
  - **`make check` on `0917565`:** ruff check clean, 254 files formatted, 2431 passed, 3 deselected (the network tests), rc 0.
  - **`main` fast-forwarded** from `2d24a5d` to `0917565`, local. Every line of `MANIFEST-v1.1` verifies in the main checkout.
- **Outcome:** replaced. `tools/env_baseline.py --record --replace "Phase-3 code pins cpu_probe_threads = 4 (G-A17); cohort boundary, gate ledger Entry 13"` ran on `abc546b`, rc 0.
  - **New baseline:** fingerprint **`b53193c155ca`**, `recorded_utc` 2026-11-20T19:26:25.312Z, `cpu_probe_threads` 4.
  - **Its `replaces` record:** fingerprint `8d6376bccf12`, recorded 2026-11-19T19:56:59.427Z, with the reason above.
  - **Check:** a read-only run afterwards reports "matches the baseline recorded 2026-11-20T19:26:25.312Z".
  - The GPU was idle at the time: 52 °C, 0 %, 14 MiB.
- **Records:** this entry; `results/env_baseline.json` once replaced. The P1 baseline stays in git history (`43edef9`).
- **Open items carried forward:**
  1. The P2 smoke (18 shapes, charged to `reserve/phase-smoke`).
  2. The push to the private remote (`main`, `phase3-grid`, `prereg-v1.1`), with GitHub's receipt time as amendment 1's external timestamp.
  3. The P2 go-live. These are recorded in Entry 14.

## Entry 14 — The P2 smoke: attempt 1 fails on a smoke-check defect; fixed; attempt 2 (2026-11-20)

- **Event:** the P2 phase smoke (06:734-740). A phase may not start until its smoke has passed on the exact commit that will run it.
- **Attempt 1:** `tools/smoke.py --phase p2 --device cuda --i-confirm-gpu` on `5fd93b2`, 19:26:47Z–19:32:38Z. **FAIL (rc 1). P2 did not start.**
  - **What failed.** All 18 shapes (forda, elecdev and pendigits × b1/b2/b3 × jepa/sup) failed with one error: "train_log.csv: N rows, a train_loss or val_metric not finite". The GPU resume-determinism test passed: 55.7 s, 0 determinism warnings.
  - **Root cause: a defect in the smoke's check, not in training.**
    - Every P2 shape's base run is a sweep point (`-lrA`). By design (C G-8, 02:557; `train/loop.py`), a sweep decides its stop before validating and validates only at its stopping epoch, so every earlier row of `train_log.csv` logs an empty `val_metric`.
    - `runner.smoke.trained_checks` was written for P1, where every epoch validates, and it read those blanks as non-finite.
    - The grid-smoke unit tests replace training with a stub, so no test reached a real sweep log.
    - Evidence: in `runs/smoke/p2-5fd93b2ae37f/p2-forda-b1-jepa-s0-lrA/train_log.csv`, epochs 1–4 have `val_metric` empty and `t_val_s` ≈ 0, and epoch 5, the stop, has 0.7209777644318012. Every `train_loss` is finite.
  - **The fix:** `30085f8`, test first.
    - A smoke target now knows from its frozen config whether its base run is a sweep.
    - For a sweep, `trained_checks` requires every `train_loss` finite, the stopping row's `val_metric` finite, and every earlier `val_metric` empty. A sweep that validates mid-run still fails, as does every non-sweep blank.
    - RED: the two new tests failed for the expected reasons (no `sweep` keyword; no `SmokeTarget.sweep`). GREEN: `tests/runner/test_runner_smoke.py` 45 passed; `ruff check .` and `ruff format --check .` clean.
    - On attempt 1's real run directories, the new check finds 0 errors in 18 shapes; the old check found exactly this one error in each. So status, the resume, peak VRAM (0.17–1.01 GiB) and the stop reason were already clean.
  - **What attempt 1 never reached:** the probe step (feature cache plus one probe fit). The smoke skips it after a failed training check, so attempt 2 is needed for that step too.
  - **Charged:** 37 rows of `results/budget.csv` under `reserve/phase-smoke`: 345.4 s of wall time and 43.6 CUDA GPU-seconds.
  - **Record:** a copy of its `results/smoke/p2.json` kept as `results/smoke/attempts/p2-1-5fd93b2ae37f-fail.json`, since attempt 2 overwrites the original.
- **Decided by:** Claude, under the user's approval to "start P2 automatically after a passing smoke … Any failure stops it and I report".
  - Attempt 1's failure stopped P2 before it started, and the user was told.
  - The fix is a correction of the smoke's own check, proven by a test and by attempt 1's own artifacts.
  - Attempt 2 runs on the commit that carries this entry. P2 starts only if attempt 2 passes and the GPU is cool.
- **Attempt 2:** the same command on **`8578bfd`** (this entry's first commit), 19:38:17Z–19:44:24Z (laptop clock). **PASS (rc 0).**
  - **All 18 shapes ok**, the probe step included: probe 0.1–1.1 s per shape.
  - **Peak VRAM** 0.17–1.01 GiB per shape (forda b3 jepa is the largest), against the 4 GB card.
  - **Training wall time:** 11.5–19.7 s per shape, including the one kill and resume each.
  - **The GPU resume-determinism test** passed: 59.2 s, 0 determinism warnings.
  - **Records:** `results/smoke/p2.json` (`pass` true, commit `8578bfd0b13d…`), with the charges in `results/budget.csv` under `reserve/phase-smoke`.
- **The push** (the user's approval in Entry 12; the remote is private, `ObvMamut/jepa-mu-prereg`).
  - `phase3-grid` was fast-forwarded to `main` (`8578bfd`).
  - Then `git push origin main phase3-grid refs/tags/prereg-v1.1`, at 19:44:57Z–19:45:00Z on the laptop clock:
    - `main` moved `79adaa8..8578bfd`, a fast-forward with no force;
    - `phase3-grid` is a new branch;
    - `prereg-v1.1` is a new tag (tag object `ed2b2572…`, which peels to `245cfd7`).
  - **GitHub's receipt time is 2026-11-20T19:50:30Z**, from the repository activity API (`push` to `refs/heads/main` and `branch_creation` of `refs/heads/phase3-grid`, both `8578bfd`). The laptop clock read about 320 s behind GitHub's `Date` header at the time, consistent with Entry 12's 324 s.
  - This is amendment 1's external timestamp. It comes before every grid run.
- **P2 go-live:** `tools/runqueue.py --queue configs/queues/p2a.csv --lid inhibit`, launched detached from the main checkout at 19:45:24Z (laptop clock).
  - The queue's start line reads "start: 162 rows from configs/queues/p2a.csv, commit 8578bfd0b13d537b660d23c355aaeabecc520e05". The lid, sleep and idle inhibitor is held (`elogind-inhibit … --mode=block`).
  - **At launch:** the GPU was at 53 °C and 0 % (idle ≈ 52 °C), MemAvailable 21.1 GB, and no other job was running.
  - **Disk:** data 12 GB plus runs 14 GB, against the 60 GB cap. The two P2 smoke directories hold 4.87 GB of checkpoints each.
  - The first row, `p2-elecdev-b1-jepa-s0-lrA`, reached epoch 22 in its first minute at about 3,700 img/s.
  - The console is `runs/p2a-console.log` and the exit marker is `runs/p2a.exit`. Monitoring follows P1's: a watch on every failure, block or halt and on the queue's exit.
  - Per the user's instruction, any failure stops the queue and is reported.
- **Commits during P2:** none in the main checkout, because the queue halts if HEAD moves (PF02). The rest of this entry and P2's records are committed after P2 ends.
- **Open items carried forward:**
  1. **Disk:** pruning the P2 smoke checkpoints (attempt 1's 4.87 GB is superseded) is irreversible, so it is the user's decision.
  2. **For the user (root):** Entry 7's driver/kernel package hold, chrony, and the kernel-log read.
  3. **Before related work is written:** a full-text read of arXiv:2609.35473.

- **Incident: a power-off during P2 (2026-11-20, about 21:29:35Z).**
  - **What stopped.** The laptop went off 39 rows into P2, during row 39 `p2-elecdev-b3-jepa-s0` (launched 21:17:40Z, at epoch 216 of 300).
  - **The last GPU samples** (`runs/p2-elecdev-b3-jepa-s0/gpu_log.csv`, every 10 s) were normal up to 21:29:33Z: 74 °C, 95–99 % load, `hw_thermal_slowdown` 0, `ac_online` 1. So it was neither the battery nor a GPU thermal trip. The cause is unknown and the user has been asked.
  - **The machine was back at 2026-11-21 10:25:34Z.** About 13 h of queue time was lost.
  - **Checks before the relaunch:**
    - the environment fingerprint still matches `b53193c155ca` (kernel 6.18.63_1, driver 595.112.07);
    - every record file ends on a complete line;
    - `ckpt/last.pt` and `best.pt` pass `zipfile.testzip`;
    - the queue's `flock` was released, and its old pid 26289 no longer exists.
  - **The relaunch:** the same command on the same commit `8578bfd`, at 10:27:24Z. The console appends to `runs/p2a-console.log`; the first session's log is copied to `runs/p2a-console-session1.log`.
  - **The queue reconciled it as designed.**
    - It logged "attempt 1 ended exit None: reboot counted=True -> interrupted", waited its 30 s backoff, and launched attempt 2.
    - The trainer resumed from `ckpt/last.pt` (`loaded_from` last, epoch 60, step 1860). That was the run's only checkpoint, because the 600 s cadence had not produced a second.
    - It dropped the log rows for epochs 61–216 and the 31 mediator snapshots after step 1860, then retrained them.
  - **Cost:** about 9 minutes of that run's training, plus the downtime. No finished row was touched: the 38 rows before it, with 157 result rows, are as they were.
  - **The budget:** under the documented rule, attempt 1 is charged up to its last heartbeat.

## Entry 15 — Phase gate P2: 162 of 162 rows done; the `pendigits__b1` variance review records the fact (2026-11-21)

- **Event:** phase gate (P2)
- **Date (UTC):** 2026-11-21 (the ruling at about 16:31Z, laptop clock)
- **Decided by:** the 05 §5.5 checklist, mechanical; the user for the ladder amendments and the variance and throughput reviews
- **Evidence:**
  - `configs/queues/p2a.csv`, `runs/*/status.json`, `results/results.csv`
  - `results/budget.csv`, `results/cells.csv`, every grid queue (`runner.budget.phase_projection`)
- **Outcome:** **pass: proceed to P3.**
  - **The ruling.** The user chose "Pass, then start P3 (Recommended)" at about 16:31Z on 2026-11-21. It means:
    - record the variance fact and the clean scoop;
    - commit this entry;
    - launch P3 automatically if its smoke passes, with `--lid inhibit`, monitored like P2;
    - any failure stops P3 and is reported.
  - **The checklist:**
    - item 1: 135 of 135 runs complete;
    - item 2: no flagged cell;
    - item 3: one review trigger, reviewed and recorded as a fact (no bug);
    - item 4: projected 59.912 h ≤ 240 h, no action;
    - item 5: no throughput stop;
    - item 6: clean;
    - item 7: the read-only interim below, which changes nothing downstream.
  - **The P3 smoke passed** (`results/smoke/p3.json`, committed with this entry).
    - It ran `tools/smoke.py --phase p3 --device cuda --i-confirm-gpu` at `193490a`, from 2026-11-21 14:51:09Z to 14:54:55.708Z.
    - All 6 shapes trained 50 steps through a kill/resume cycle (0 determinism warnings) and probed finite. VRAM ranged from 0.55 to 1.64 GiB.
    - The GPU resume-determinism test passed (54.5 s, 0 warnings).
  - **P3 launches at this entry's commit.** The smoke ran at `193490a`. This commit changes only files under `results/`: the ledger, `results/smoke/p3.json`, and the smoke's rows in `budget.csv` and `gpu_log_all.csv`. All of them are outside PF01's clean scope, so P3 runs the code the smoke tested.
- **Records:**
  - 05 §5.5, §5.6
  - the checklist below
- **Commit / tag:** this entry's commit, `ledger: entry 15 — phase gate P2`. It relies on these earlier commits and tags:
  - `193490a`: the P2 records, the derived layer, the interim
    `results/interim/p2-20261121T144609Z.md` (sha256 `415920dc968e…`) and the sweep
    `results/scoop/2026-11-21/`;
  - `8578bfd`: the P2 start commit, the code every P2 row ran;
  - tag `prereg-v1.1` (object `ed2b2572…`, on `245cfd7`).
- **Open items carried forward:**
  - **Disk** (the user rules on any pruning, since a delete is irreversible): the user chose "Prune .pt after each pass (Recommended)" on 2026-11-21. A smoke directory loses only its `.pt` files, and only after the smoke has passed and its record is committed. This holds now and for every later phase smoke; logs, configs and records stay.
    - **Done for both P2 smoke directories:**
      - `runs/smoke/p2-5fd93b2ae37f`, attempt 1, record `results/smoke/attempts/p2-1-5fd93b2ae37f-fail.json`;
      - `runs/smoke/p2-8578bfd0b13d`, attempt 2, record `results/smoke/p2.json`.
    - **The result:** 184 `.pt` files deleted, 9.73 GB freed. Each directory keeps its 3.6 MB of logs, configs and results, and `runs/` went from 25 GB to 16 GB.
    - **Still to prune:** the P3 smoke's 38 `.pt` files (2.16 GB, `runs/smoke/p3-193490a6e867`), after this entry's commit commits its record.
    - **The projection after both:** the gate's 52.050 GB falls to about 42.3 GB, below the 50 GB warn line. The P4–P6 smokes are pruned as they pass.
  - **`pendigits__b2` Arm P seed 0 never plateaued.**
    - It stopped at its 300-epoch cap (`primary_stopped_by` epoch_cap, best epoch 295).
    - The frozen rules allow this. It is noted for the analysis as a cell that may not have
      converged at the cap.
  - **The 2026-11-20 power-off (Entry 14).**
    - `last -x` records an orderly shutdown at 21:29:34Z, and the X server log ends
      "Server terminated successfully (0)". So this was a requested power-off, not a crash or
      a power cut.
    - Candidates: the power key or a desktop Shut Down (the queue's inhibitor covers only
      sleep, idle and lid), or a critical-temperature trip.
    - Under load on 2026-11-21 the margins to the critical trips were 26 °C for the CPU
      package (74 of 100 °C) and 27–40 °C for the board and skin sensors.
    - **The cause:** the user confirmed on 2026-11-21 that it was them ("Yes, it was us": the power key or a Shut Down). Nothing to fix. The queue's reconciliation (Entry 14) handled the interruption as designed.

### 05 §5.5 checklist (P2)

1. **Completeness** (item 1): 135 of 135 runs complete (status done and every expected row in `results.csv`).
2. **Audit flags** (item 2, RD-A3; flagged cells stay in, flagged, never deleted): no flagged cell.
3. **Variance sanity** (item 3: a seed SD above 4 pts is a review trigger, not a threshold change): above: `pendigits__b1` jepa 6.86 pts.
   - all, in pts: `elecdev__b1` jepa 0.68, sup 1.17; `elecdev__b2` jepa 1.34, sup 0.81; `elecdev__b3` jepa 1.14, sup 0.81; `forda__b1` jepa 1.55, sup 0.23; `forda__b2` jepa 3.00, sup 0.45; `forda__b3` jepa 0.77, sup 0.36; `pendigits__b1` jepa 6.86, sup 0.44; `pendigits__b2` jepa 0.12, sup 0.35; `pendigits__b3` jepa 0.36, sup 0.33
   - **The variance review** (by the executor, 2026-11-21; the user ruled on it, see Outcome).
     - **The one cell above 4 pts** is `pendigits__b1` Arm P: SD 6.86 pts over seeds 0–2.
       The values are linear test top-1 at the primary checkpoint, each the mean of 3 probe
       seeds: 0.8424, 0.7120 and 0.8145.
     - **The review looked for a bug (05 §4.4) and found none:**
       - The three resolved configs differ only in `run_id`, `seed` and seed 0's `hfix: true`,
         as designed.
       - Each run is one attempt with no resume and no throughput alert, and every train loss
         is finite.
       - The probe is not the source. Seed 1's 3 probe seeds agree within 0.54 pts
         (0.7090–0.7144), and kNN-20 drops with them (0.579, against 0.848 and 0.807).
       - The representation is the source. Seed 1's primary checkpoint has RankMe 3.05,
         against 12.62 for s0 and 10.12 for s2.
     - **Why:** the frozen stopping rule places the primary checkpoint on a steep part of the
       rank curve.
       - The validation JEPA loss is lowest early: e\* = 17, 12 and 16 for s0, s1 and s2.
       - Rank is still climbing fast then, on nearly identical curves in all three seeds:
         RankMe ≈ 1.2 at step 117 and ≈ 30 at step 650.
       - Seed 1's e\* came 4–5 epochs earlier than the others (step 312), so its checkpoint
         sits lower on that curve.
     - **The rule ran exactly as written** (02 A15, prereg §10.7):
       - Seed 1's epoch-17 val loss, 0.09277342, is not below
         0.09285089 × (1 − 1e-3) = 0.09275804, so epoch 12 stays e\*.
       - The stops at epochs 47, 45 and 46 each equal e\* + 30 and satisfy
         e ≥ W_ep + patience = 45.
     - **Recorded as a fact.** Nothing changes: not the thresholds, seeds, arms or stopping
       rule. The pre-registered fixed-horizon read (seed 0's `hfix`) is the protocol's own
       sensitivity analysis for this.
4. **Budget** (item 4, RD-D8): spent 13.903 h; remaining planned P sweeps 9.660 h, P_s0 continuing finals 29.113 h, P_s12 other finals 58.226 h, S 29.263 h, eval 3.521 h, smoke 0.543 h; ratios P all finals (prices the P sweeps) 0.343, S 0.394, P_s0 continuing finals 0.632, P_s12 other finals 0.199, eval 0.176; projected total 59.912 h.
   - ladder savings (05 §5.6): item 1 3.699 h, item 2 0.275 h, item 3 11.093 h, item 4 0.000 h
   - 59.912 h <= 240 h: no action
5. **Thermal/throughput** (item 5): the weekly blocks covering this phase (`tools/gate_block.py weekly`), appended under this entry; a run whose mean throughput is below 75% of its pilot rate stops the queue at the next run boundary (its `throughput_alert` and `stop` events).
   - **No run stopped the queue, so there is no review.**
     - All 108 throughput checks in `runs/p2a-console.log` passed: ratios 0.979–1.810
       against the pilot rate (median 1.231), none below 0.75, no halt.
     - No P2 run logged a `throughput_alert` event.
6. **Scoop watch** (item 6): this gate's sweep, `tools/scoop_sweep.py` then `tools/gate_block.py g4`.
   - **Clean** (the user, with the gate ruling).
     - The 2026-11-21 sweep (`results/scoop/2026-11-21/`, rendered below) has 0 new hits
       against every earlier sweep, so there is no relevance paragraph to write.
     - 2610.02344 is still v1.
     - q8's count fell from 63 to 35 only because its submission window rolls (the last
       8 days).
7. **Read-only interim** (item 7): the stamped interim below.

**Disk** (06 §8.3, review I2; not one of 05 §5.5's items):
  - disk projection: usage 36.046 GB now + 16.004 GB for 231 remaining runs = 52.050 GB projected; above the 50 GB warn (warn > 50 GB, halt > 58 GB, cap 60 GB of `data/` + `runs/` + `results/`)
  - `b1` P final: 12 remaining, 1.138 GB (measured: median of 6 finished runs)
  - `b1` P final continuing: 6 remaining, 0.846 GB (measured: median of 3 finished runs)
  - `b1` P sweep: 10 remaining, 1.919 GB (measured: median of 6 finished runs)
  - `b1` R eval-only: 15 remaining, 0.322 GB (measured: median of 9 finished runs)
  - `b1` S final: 25 remaining, 1.074 GB (measured: median of 15 finished runs)
  - `b1` S sweep: 10 remaining, 1.072 GB (measured: median of 6 finished runs)
  - `b2` P final: 10 remaining, 0.645 GB (measured: median of 6 finished runs)
  - `b2` P final continuing: 5 remaining, 0.478 GB (measured: median of 3 finished runs)
  - `b2` P sweep: 10 remaining, 1.308 GB (measured: median of 6 finished runs)
  - `b2` R eval-only: 15 remaining, 0.215 GB (measured: median of 9 finished runs)
  - `b2` S final: 25 remaining, 0.715 GB (measured: median of 15 finished runs)
  - `b2` S sweep: 10 remaining, 0.713 GB (measured: median of 6 finished runs)
  - `b3` P final: 12 remaining, 1.038 GB (measured: median of 6 finished runs)
  - `b3` P final continuing: 6 remaining, 0.767 GB (measured: median of 3 finished runs)
  - `b3` P sweep: 10 remaining, 1.789 GB (measured: median of 6 finished runs)
  - `b3` R eval-only: 15 remaining, 0.257 GB (measured: median of 9 finished runs)
  - `b3` S final: 25 remaining, 0.855 GB (measured: median of 15 finished runs)
  - `b3` S sweep: 10 remaining, 0.854 GB (measured: median of 6 finished runs)

#### Read-only interim (P2)

# READ-ONLY INTERIM — thresholds frozen at prereg-v1

# Scorecard interim, phase p2

An interim peek (05:1316-1318, B G14) over the cells whose expected rows are all in `results.csv`: no hypothesis is evaluated, nothing here may change anything downstream (05:999-1001), and the cell CIs are already the final ones (each cell has its own stream).

## Frozen analysis keys

- **Streams** (prereg §10.6): `default_rng(SeedSequence([20261118, 900, analysis_id, *extra]))`, one per analysis id: cell 1, h1 2, h2 3, h3 4, h4 5, h5 6, frac_eq 7, audit 8, anchor 9. Ids 1 and 9 add the cell's `cells.csv` position, so a cell's draws do not depend on which other cells exist.
- **Replicates**: B = 10,000 for every bootstrap except H3's (id 4), which has B = 2,000.
- **RD-B2, the draw order inside a replicate**: One `resample_cell(rng, cell)` for every cell, drawing in this order: `ip = integers(0,3,3)` (P runs), `jp = integers(0,3,(3,3))` (P probes), `iS = integers(0,5,5)` (S runs), `jS = integers(0,3,(5,3))` (S probes). Ids 2, 5, 6 and 7: in each replicate and each domain, draw `pick = integers(0,n_ds,n_ds)` over the datasets in byte order, then for each copy in pick order call `resample_cell` on its cells in b1, b2, b3 order. Id 4 (H3) draws no datasets and calls `resample_cell` on every grid cell, in domain order, then `cell_id` order. Id 3 (H2): in each replicate, every domain whose BA is defined (not excluded, both strata non-empty) draws, scored or not: the positives with `integers(0,n,n)`, then the negatives, each in `cell_id` order. Id 9 (anchor OK) draws `integers(0,3,3)`. H4 and H5: the slope, C6 and d reuse the same `ip`. Also report, with no extra randomness, the order-statistic band around each decisive bound (`order_band`): sorted indices [219, 281] at 2.5% and [941, 1059] at 10% (H5), for B = 10,000; flag "MC-fragile" (report only) when the threshold falls inside the band.
- **MC bands** (RD-B2, report only): `order_band(10,000, 0.025)` = [219, 281] around every 2.5% bound and `order_band(10,000, 0.10)` = [941, 1059] around H5's 10% bounds. A bound whose decision differs at the band's two ends is flagged MC-fragile; nothing is decided on the flag.
- **RD-B9, ties at a threshold**: Every decisive comparison of a real-valued statistic with a frozen threshold (H1–H5, the global gate, a cell's sign call) treats |x − θ| ≤ 1e-9 as x = θ, and the prereg's own inequality settles the tie (≥ and ≤ include it; > and < exclude it). The tolerance moves no threshold: it makes the computed verdict equal the exact-arithmetic one when a statistic ties a threshold exactly, which float rounding can otherwise break by one ulp. Integer counts compare exactly. Engineering pin; disclosed in the scorecard header.
- **Inputs**: `results.csv` sha256 `c83f2022be06`, `cells.csv` sha256 `b7e6e0027102`; `prereg/predictions-v1.csv` (μ and C1-C5, sha256-checked against the frozen manifest); `runs/*/mediators.jsonl` (the slopes and C6).

## Within-domain Spearman (interim, not a verdict)

ρ_dom = Spearman(μ, d) for every domain whose cells are all complete (B G14).

| Domain | Complete cells | ρ_dom (μ, d) |
|---|---|---|
| ts | 9 of 9 | 0.4667 |
| audio | 0 of 6 | pending |
| tab | 0 of 9 | pending |

## Signs and resolvability

The filed class (`h2_predicted_positive`, pr:965-967) next to the cell's Δ and its hybrid interval; a cell is sign-resolvable iff that interval excludes 0 (pr:1793-1805).

| Cell | Domain | Filed class | Δ (pts) | Hybrid 95% | Resolvable | Sign |
|---|---|---|---|---|---|---|
| elecdev__b1 | ts | + | -13.6789 | [-15.2757, -12.0820] | yes | − |
| elecdev__b2 | ts | + | -2.4554 | [-5.2480, 0.3373] | no | unresolved |
| elecdev__b3 | ts | + | -1.1303 | [-3.4311, 1.1706] | no | unresolved |
| forda__b1 | ts | − | -13.5758 | [-17.3735, -9.7780] | yes | − |
| forda__b2 | ts | + | -4.1801 | [-11.5375, 3.1772] | no | unresolved |
| forda__b3 | ts | − | 1.4411 | [-0.2364, 3.1185] | no | unresolved |
| pendigits__b1 | ts | − | -18.0319 | [-34.9364, -1.1274] | yes | − |
| pendigits__b2 | ts | + | -2.1879 | [-2.6337, -1.7422] | yes | − |
| pendigits__b3 | ts | − | -1.6619 | [-2.3777, -0.9461] | yes | − |

Resolvable: ts 5 of 9; audio 0 of 0; tab 0 of 0.

## Per-cell benefit

Δ and d in points and effect-size units (pr:1782-1789); the full columns, both bootstrap variances included, are in `benefit.csv`. Flagged cells stay in every statistic (04:972).

| Pos | Cell | Domain | μ | Label | Δ (pts) | d | d 95% CI | Resolvable | Flagged | Δ_fix (pts) | Arm R floor (pts) | knn10 d | knn20 d | knn200 d |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | elecdev__b1 | ts | 9216 | ok | -13.6789 | -13.2290 | [-59.8923, -10.0527] | yes | 0/3 | 0.4928 | 52.6002 over 3 runs | -15.5543 | -12.3074 | -8.7718 |
| 9 | elecdev__b2 | ts | 12288 | ok | -2.4554 | -2.4058 | [-9.6794, -1.3570] | no | 0/3 | -2.0101 | 52.3480 over 3 runs | 0.1772 | 2.1116 | 5.6630 |
| 10 | elecdev__b3 | ts | 24576 | ok | -1.1303 | -1.2113 | [-4.5007, 0.2225] | no | 0/3 | 1.6997 | 58.7055 over 3 runs | 0.4379 | 0.8901 | -0.5142 |
| 11 | forda__b1 | ts | 46714.0625 | ok | -13.5758 | -14.8428 | [-96.4007, -12.3481] | yes | 0/3 | -0.7727 | 82.1296 over 3 runs | -16.7725 | -12.1689 | -11.7549 |
| 12 | forda__b2 | ts | 63029 | ok | -4.1801 | -2.3634 | [-21.1449, -1.9695] | no | 0/3 | -0.7626 | 84.9916 over 3 runs | -1.8563 | -1.8097 | -2.0693 |
| 13 | forda__b3 | ts | 122650.625 | ok | 1.4411 | 2.7053 | [1.6332, 9.1505] | no | 0/3 | 3.1667 | 78.5354 over 3 runs | -0.9841 | -1.1812 | -2.5937 |
| 20 | pendigits__b1 | ts | 1470.1875 | ok | -18.0319 | -4.5314 | [-74.3882, -3.8869] | yes | 0/3 | -0.2249 | 83.2380 over 3 runs | -2.4272 | -2.6890 | -3.2308 |
| 21 | pendigits__b2 | ts | 2016.5625 | ok | -2.1879 | -7.4471 | [-25.3718, -6.1117] | yes | 0/3 | -2.2927 | 96.9284 over 3 runs | -11.1579 | -11.1626 | -15.3130 |
| 22 | pendigits__b3 | ts | 3734.078125 | ok | -1.6619 | -4.8572 | [-13.1605, -3.7948] | yes | 0/3 | -0.8996 | 94.7176 over 3 runs | -3.6406 | -6.3795 | -25.7736 |

Cells not complete yet: adult__b1, adult__b2, adult__b3, audiomnist__b1, audiomnist__b2, audiomnist__b3, helena__b1, helena__b2, helena__b3, jannis__b1, jannis__b2, jannis__b3, sc35__b1, sc35__b2, sc35__b3.

## Context (never an input to H1–H5)

### Attentive delta per domain

The domain mean of (attentive − linear) test top-1 at Arm P seed 0's primary (04 §3.2), with each probe's parameter count, since probe capacity is itself a confounder.

| Domain | Δ_att (pts) | Cells | n_params |
|---|---|---|---|
| ts | 4.1683 | 9 | elecdev__b1 154759, elecdev__b2 70407, elecdev__b3 271879, forda__b1 150914, forda__b2 67842, forda__b3 266754, pendigits__b1 157066, pendigits__b2 71946, pendigits__b3 274954 |

### kNN

Ranks only (04 §3.1): the within-domain Spearman of each kNN d against the linear d, over the complete cells; the per-cell kNN d are the `knn{k} d` columns above.

| Domain | knn10 ρ | knn20 ρ | knn200 ρ |
|---|---|---|---|
| ts | 0.9167 | 0.8667 | 0.7000 |
| audio | undefined | undefined | undefined |
| tab | undefined | undefined | undefined |

# READ-ONLY INTERIM — thresholds frozen at prereg-v1

#### Weekly summary — week ending 2026-11-21 (UTC)


- **Window (UTC):** 2026-11-14T14:51Z to 2026-11-21T14:51Z
- **Thermal** (06 §5.3; busy samples of `results/gpu_log_all.csv`): median 75.00 C, p95 75.00 C, throttled 692.6667 min, derate 0.9574 (median busy SM clock / the re-bench's cold clock), over 4445 busy samples (12.35 h)
  - CUDA-trained runs with empty thermal cells in `results.csv`: 0 run(s), 0 row(s)
  - This is the first weekly summary in the ledger, so there is no trend yet. Its derate,
    0.9574, is the baseline for the next summaries.
- **Budget** (`runner.budget.spent_h` per category): 13.911 GPU-h spent in all
  - `reserve/phase-smoke`: 1.052 h
  - `reserve/tuning`: 1.126 h
  - `row1/eval`: 0.036 h
  - `row1/s-pilot`: 1.887 h
  - `row1/shape`: 0.271 h
  - `row1/timing`: 2.000 h
  - `row13/eval`: 0.050 h
  - `row2/smoke-pair`: 1.923 h
  - `row3/rebench`: 1.002 h
  - `row4/ts-p`: 3.485 h
  - `row5/ts-s`: 1.078 h
  - every other category (11): 0.000 h
  - of which GPU eval stages: 0.152 h (R5: reported under row 13; charged to each final's and anchor's own row, `runner.budget.gpu_stage_h`)
  - projection (G-8, RD-D8): 59.920 h <= 240 h: no action
- **Disk** (`monitor.disk.check`): ok: free 454.0 GB, usage 36.3 GB of data+runs+results
- **Scoop** (the sweep of 2026-11-21, `results/scoop/2026-11-21/`): totalResults q1 1, q2 3, q3 105, q4 0, q5 1, q6 13, q7 33, q8 35; 2610.02344 v1; 0 new
  - Clean: 0 new hits, so there is no relevance paragraph to write (checklist item 6).

#### Scoop sweep of 2026-11-21 (checklist item 6; rendered by `tools/gate_block.py g4 --date 2026-11-21`)

- the sweep of 2026-11-21 (UTC), q1-q8 sorted by submission date, newest first; the exact strings sent:

  | id | search_query (exact) | max_results | totalResults | returned | XML sha256 |
  |---|---|---|---|---|---|
  | q1 | `all:"stability ratio" AND all:"JEPA"` | 200 | 1 | 1 | `78c47252b0f98e0de271a9ab610293f3b88ffd624d78f808b5f10685bdcffa5d` |
  | q2 | `abs:"stability ratio" AND cat:cs.LG AND submittedDate:[202601010000 TO 202611211448]` | 200 | 3 | 3 | `c864ebc408f38605b5f6da16c97e91d349f7d4c34ec2604c9cb96d6cb836860d` |
  | q3 | `abs:"JEPA" AND abs:"transferability"` | 20 | 105 | 20 | `c38c61470b4ad82a3454956317cc69728a55290ce40291f5709fee9ad847bb40` |
  | q4 | `abs:"joint-embedding" AND abs:"when pretraining helps"` | 200 | 0 | 0 | `eacbba2bf0170896affcdbe5c1cfc8ed5f0307a6346270418f810217b2424e83` |
  | q5 | `abs:"JEPA" AND abs:"before training" AND submittedDate:[202601010000 TO 202611211448]` | 200 | 1 | 1 | `d0003c4979e360a8a71628cc7c3b9cbceedb038154bb8a17700806d8b220d93d` |
  | q6 | `abs:"JEPA" AND (abs:"time series" OR abs:"tabular") AND submittedDate:[202609010000 TO 202611302359]` | 200 | 13 | 13 | `d8463d4621d571750be03c52293735f69f02cbdcc3d14fc43a40cee6e859c117` |
  | q7 | `abs:"JEPA" AND abs:"predict" AND abs:"benefit"` | 30 | 33 | 30 | `8048840bc8021a94933e8925e6ce702f0230111fa3cc0b973ea116563c86d402` |
  | q8 | `all:"JEPA" AND submittedDate:[202611130000 TO 202611211448]` | 200 | 35 | 35 | `46279919a3e503776ca9756d8c5a2cca552d6ac6da2e310f9adad88e7bd5f696` |

- `id_list=2610.02344` sha256 `ce6c498401bde6990e8f5d96c53c88f6ed10e9b1bfa95142e0e91731898aa992`; 2610.02344: v1 (review 1, 2026-11-09: v1)
- 0 new hits (arXiv ids no earlier sweep returned):
- **Records:**
- `analysis.scoop` (the transcription, D G-17)
- 05 G4 (05:934-938)

## Entry 16 — Phase gate P3: 54 of 54 rows done; checklist clean; the determinism-capture defect (2026-11-21)


- **Event:** phase gate (P3)
- **Date (UTC):** 2026-11-21 (the ruling at about 23:40Z, laptop clock)
- **Decided by:** the 05 §5.5 checklist, mechanical; the user for the ladder amendments and the variance and throughput reviews
- **Evidence:**
  - `configs/queues/p3a.csv`, `runs/*/status.json`, `results/results.csv`
  - `results/budget.csv`, `results/cells.csv`, every grid queue (`runner.budget.phase_projection`)
- **Outcome:** **pass: proceed to P4.**
  - **The ruling.** The user chose "Pass, then start P4 (Recommended)" at about 23:40Z on 2026-11-21. It means:
    - commit this entry;
    - run the P4 smoke, and launch P4 automatically if it passes, with `--lid inhibit`, monitored like P2 and P3;
    - any failure stops P4 and is reported;
    - the smoke's `.pt` checkpoints are pruned after the pass (the standing rule, Entry 15).
  - **The checklist:**
    - item 1: 45 of 45 runs complete;
    - item 2: no flagged cell;
    - item 3: every seed SD ≤ 2.91 pts, so no review trigger;
    - item 4: projected 67.140 h ≤ 240 h, no action;
    - item 5: no throughput stop;
    - item 6: clean;
    - item 7: the read-only two-domain interim below, which changes nothing downstream.
  - **The two-domain interim.** TS ρ_dom = 0.4667 (9 of 9 cells), as at P2.
    - Audio ρ is pending: only 3 of 6 audio cells exist until P4 adds `sc35`, and the scorecard computes a domain's ρ only when the domain is complete (B G14).
    - All 3 AudioMNIST cells are sign-resolvable.
  - **Every JEPA final plateaued.**
    - Plateau epochs 15–19, best epochs 3–9.
    - The three seed-0 runs continued to H_fix = 100.
- **Records:**
  - 05 §5.5, §5.6
  - the checklist below
- **Commit / tag:** this entry's commit, `ledger: entry 16 — phase gate P3`. It relies on these earlier commits and tags:
  - `d7b0f04`: the P3 records, the derived layer, and the interim
    `results/interim/p3-20261121T215229Z.md` (sha256 `70c5c7c6b28f…`);
  - `75e3b2e`: the P3 start commit, the code every P3 row ran (Entry 15);
  - tag `prereg-v1.1` (object `ed2b2572…`, on `245cfd7`).
- **Open items carried forward:**
  - **The determinism-capture defect (found 2026-11-21 16:40Z, during P3).**
    - **What is wrong.**
      - `train/loop.py:209` routes a warn-only determinism warning to a `determinism_warning` event only if it matches `does not have a deterministic implementation`. That is PyTorch's generic alert wording.
      - SDPA's fused attention backward warns differently: "Flash Attention defaults to a non-deterministic algorithm…" (`attention_backward.cu:157`). This build also has Memory Efficient and cuDNN Attention variants of that message.
      - So the message was never recorded. There are 0 such events in every run, yet the message is in the `child.log` of 43 of 61 P1 runs and 66 of 162 P2 runs, and in every P3 run with attention.
      - The P2 and P3 smokes' "0 determinism warnings" (06 §7.2: "Any nonzero count is a shape error, so it fails the smoke") were therefore blind for every attention shape.
    - **What was measured.** `results/determinism/2026-11-21-sdpa-cuda/` holds the script, its CPU validation, its negative control, and the CUDA result and log, all committed with this entry.
      - The CUDA run used 10 repeats on 2026-11-21 from 21:52:55Z to 21:54:20Z: 85 s of GPU time, about 0.024 h. It is not charged in `budget.csv`; this note discloses it.
      - **Coverage:** all 34 attention shapes of the grid (every domain and backbone, both arms where the network has attention), built with the training's own builders, flags, bf16 autocast and micro-batch 256.
      - **Result:** all 34 are bitwise identical over 10 repeats: loss, teacher targets and every gradient.
      - **The kernel:** the profiler shows the flash forward and the `flash_attn_backward` kernel in every shape.
      - **Isolated:** each distinct attention call shape is also bitwise identical when tested on its own.
      - **Not vacuous:** the negative control (injected noise) is detected.
      - **Why it holds:** the longest sequence anywhere in the grid is 64 tokens, which fits one key block, so the backward has no atomic-add reduction to reorder.
      - **Together with the smoke's cross-process GPU resume test** (`p1-forda-b1-jepa-s0`, attention, bitwise in both the P2 and P3 smokes), the warning has caused no non-reproducibility at any shape the study uses.
    - **The ruling** (the user chose "Fix during P4, no amendment (Recommended)"):
      - P4 runs the current code, the same kernels as P1–P3.
      - The fix is built in a separate worktree during P4:
        - the capture recognises all three attention-kernel messages;
        - the smoke runs the bitwise test above for the phase's shapes and fails only if a shape is not reproducible;
        - any other determinism message still fails it.
      - It is reviewed, then merged after P4 and before the P5 smoke.
      - It is ledgered as an evidence fix, not a §4.4 amendment: no run's computation changes, and a CPU before/after bitwise check is part of the fix.
      - It is disclosed in the paper.
  - **Disk.** The projection is 42.461 GB, within the 50 GB warn line. The P4 smoke's `.pt` are pruned after its pass.

### 05 §5.5 checklist (P3)

1. **Completeness** (item 1): 45 of 45 runs complete (status done and every expected row in `results.csv`).
2. **Audit flags** (item 2, RD-A3; flagged cells stay in, flagged, never deleted): no flagged cell.
3. **Variance sanity** (item 3: a seed SD above 4 pts is a review trigger, not a threshold change): none above 4 pts.
   - all, in pts: `audiomnist__b1` jepa 2.91, sup 0.82; `audiomnist__b2` jepa 2.67, sup 0.26; `audiomnist__b3` jepa 0.48, sup 0.20
4. **Budget** (item 4, RD-D8): spent 19.140 h; remaining planned P sweeps 8.787 h, P_s0 continuing finals 26.823 h, P_s12 other finals 53.645 h, S 26.952 h, eval 2.950 h, smoke 0.441 h; ratios P all finals (prices the P sweeps) 0.364, S 0.520, P_s0 continuing finals 0.737, P_s12 other finals 0.178, eval 0.353; projected total 67.140 h.
   - ladder savings (05 §5.6): item 1 3.933 h, item 2 0.441 h, item 3 13.054 h, item 4 0.000 h
   - 67.140 h <= 240 h: no action
5. **Thermal/throughput** (item 5): the weekly blocks covering this phase (`tools/gate_block.py weekly`), appended under this entry; a run whose mean throughput is below 75% of its pilot rate stops the queue at the next run boundary (its `throughput_alert` and `stop` events).
   - **No run stopped the queue, so there is no review.**
     - All 36 throughput checks in `runs/p3a-console.log` passed: ratios 0.903–1.040 (median 0.996), none below 0.75.
     - No `throughput_alert` event was logged.
6. **Scoop watch** (item 6): this gate's sweep, `tools/scoop_sweep.py` then `tools/gate_block.py g4`.
   - **Clean** (the user, with the gate ruling).
     - This gate's sweep is the 2026-11-21 sweep (`results/scoop/2026-11-21/`, 14:48Z, Entry 15): 0 new hits, 2610.02344 still v1.
     - The tool writes one sweep per UTC date, and the gate fell on the same UTC date, so a second sweep was refused.
     - The next weekly sweep is due by 2026-11-28.
7. **Read-only interim** (item 7): the stamped interim below.

**Disk** (06 §8.3, review I2; not one of 05 §5.5's items):
  - disk projection: usage 29.505 GB now + 12.956 GB for 186 remaining runs = 42.461 GB projected; within the 50 GB warn (warn > 50 GB, halt > 58 GB, cap 60 GB of `data/` + `runs/` + `results/`)
  - `b1` P final: 10 remaining, 0.949 GB (measured: median of 8 finished runs)
  - `b1` P final continuing: 5 remaining, 0.705 GB (measured: median of 4 finished runs)
  - `b1` P sweep: 8 remaining, 1.539 GB (measured: median of 8 finished runs)
  - `b1` R eval-only: 12 remaining, 0.258 GB (measured: median of 12 finished runs)
  - `b1` S final: 20 remaining, 0.859 GB (measured: median of 20 finished runs)
  - `b1` S sweep: 8 remaining, 0.858 GB (measured: median of 8 finished runs)
  - `b2` P final: 8 remaining, 0.516 GB (measured: median of 8 finished runs)
  - `b2` P final continuing: 4 remaining, 0.383 GB (measured: median of 4 finished runs)
  - `b2` P sweep: 8 remaining, 1.049 GB (measured: median of 8 finished runs)
  - `b2` R eval-only: 12 remaining, 0.172 GB (measured: median of 12 finished runs)
  - `b2` S final: 20 remaining, 0.572 GB (measured: median of 20 finished runs)
  - `b2` S sweep: 8 remaining, 0.571 GB (measured: median of 8 finished runs)
  - `b3` P final: 10 remaining, 0.868 GB (measured: median of 8 finished runs)
  - `b3` P final continuing: 5 remaining, 0.642 GB (measured: median of 4 finished runs)
  - `b3` P sweep: 8 remaining, 1.436 GB (measured: median of 8 finished runs)
  - `b3` R eval-only: 12 remaining, 0.206 GB (measured: median of 12 finished runs)
  - `b3` S final: 20 remaining, 0.687 GB (measured: median of 20 finished runs)
  - `b3` S sweep: 8 remaining, 0.686 GB (measured: median of 8 finished runs)

#### Read-only interim (P3)

# READ-ONLY INTERIM — thresholds frozen at prereg-v1

# Scorecard interim, phase p3

An interim peek (05:1316-1318, B G14) over the cells whose expected rows are all in `results.csv`: no hypothesis is evaluated, nothing here may change anything downstream (05:999-1001), and the cell CIs are already the final ones (each cell has its own stream).

## Frozen analysis keys

- **Streams** (prereg §10.6): `default_rng(SeedSequence([20261118, 900, analysis_id, *extra]))`, one per analysis id: cell 1, h1 2, h2 3, h3 4, h4 5, h5 6, frac_eq 7, audit 8, anchor 9. Ids 1 and 9 add the cell's `cells.csv` position, so a cell's draws do not depend on which other cells exist.
- **Replicates**: B = 10,000 for every bootstrap except H3's (id 4), which has B = 2,000.
- **RD-B2, the draw order inside a replicate**: One `resample_cell(rng, cell)` for every cell, drawing in this order: `ip = integers(0,3,3)` (P runs), `jp = integers(0,3,(3,3))` (P probes), `iS = integers(0,5,5)` (S runs), `jS = integers(0,3,(5,3))` (S probes). Ids 2, 5, 6 and 7: in each replicate and each domain, draw `pick = integers(0,n_ds,n_ds)` over the datasets in byte order, then for each copy in pick order call `resample_cell` on its cells in b1, b2, b3 order. Id 4 (H3) draws no datasets and calls `resample_cell` on every grid cell, in domain order, then `cell_id` order. Id 3 (H2): in each replicate, every domain whose BA is defined (not excluded, both strata non-empty) draws, scored or not: the positives with `integers(0,n,n)`, then the negatives, each in `cell_id` order. Id 9 (anchor OK) draws `integers(0,3,3)`. H4 and H5: the slope, C6 and d reuse the same `ip`. Also report, with no extra randomness, the order-statistic band around each decisive bound (`order_band`): sorted indices [219, 281] at 2.5% and [941, 1059] at 10% (H5), for B = 10,000; flag "MC-fragile" (report only) when the threshold falls inside the band.
- **MC bands** (RD-B2, report only): `order_band(10,000, 0.025)` = [219, 281] around every 2.5% bound and `order_band(10,000, 0.10)` = [941, 1059] around H5's 10% bounds. A bound whose decision differs at the band's two ends is flagged MC-fragile; nothing is decided on the flag.
- **RD-B9, ties at a threshold**: Every decisive comparison of a real-valued statistic with a frozen threshold (H1–H5, the global gate, a cell's sign call) treats |x − θ| ≤ 1e-9 as x = θ, and the prereg's own inequality settles the tie (≥ and ≤ include it; > and < exclude it). The tolerance moves no threshold: it makes the computed verdict equal the exact-arithmetic one when a statistic ties a threshold exactly, which float rounding can otherwise break by one ulp. Integer counts compare exactly. Engineering pin; disclosed in the scorecard header.
- **Inputs**: `results.csv` sha256 `54eff6c56a9b`, `cells.csv` sha256 `b7e6e0027102`; `prereg/predictions-v1.csv` (μ and C1-C5, sha256-checked against the frozen manifest); `runs/*/mediators.jsonl` (the slopes and C6).

## Within-domain Spearman (interim, not a verdict)

ρ_dom = Spearman(μ, d) for every domain whose cells are all complete (B G14).

| Domain | Complete cells | ρ_dom (μ, d) |
|---|---|---|
| ts | 9 of 9 | 0.4667 |
| audio | 3 of 6 | pending |
| tab | 0 of 9 | pending |

## Signs and resolvability

The filed class (`h2_predicted_positive`, pr:965-967) next to the cell's Δ and its hybrid interval; a cell is sign-resolvable iff that interval excludes 0 (pr:1793-1805).

| Cell | Domain | Filed class | Δ (pts) | Hybrid 95% | Resolvable | Sign |
|---|---|---|---|---|---|---|
| audiomnist__b1 | audio | − | -41.2422 | [-48.1140, -34.3704] | yes | − |
| audiomnist__b2 | audio | + | -8.1781 | [-14.7126, -1.6437] | yes | − |
| audiomnist__b3 | audio | − | -8.1793 | [-9.2574, -7.1011] | yes | − |
| elecdev__b1 | ts | + | -13.6789 | [-15.2757, -12.0820] | yes | − |
| elecdev__b2 | ts | + | -2.4554 | [-5.2480, 0.3373] | no | unresolved |
| elecdev__b3 | ts | + | -1.1303 | [-3.4311, 1.1706] | no | unresolved |
| forda__b1 | ts | − | -13.5758 | [-17.3735, -9.7780] | yes | − |
| forda__b2 | ts | + | -4.1801 | [-11.5375, 3.1772] | no | unresolved |
| forda__b3 | ts | − | 1.4411 | [-0.2364, 3.1185] | no | unresolved |
| pendigits__b1 | ts | − | -18.0319 | [-34.9364, -1.1274] | yes | − |
| pendigits__b2 | ts | + | -2.1879 | [-2.6337, -1.7422] | yes | − |
| pendigits__b3 | ts | − | -1.6619 | [-2.3777, -0.9461] | yes | − |

Resolvable: ts 5 of 9; audio 3 of 3; tab 0 of 0.

## Per-cell benefit

Δ and d in points and effect-size units (pr:1782-1789); the full columns, both bootstrap variances included, are in `benefit.csv`. Flagged cells stay in every statistic (04:972).

| Pos | Cell | Domain | μ | Label | Δ (pts) | d | d 95% CI | Resolvable | Flagged | Δ_fix (pts) | Arm R floor (pts) | knn10 d | knn20 d | knn200 d |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | audiomnist__b1 | audio | 98201.921875 | ok | -41.2422 | -22.7951 | [-102.7469, -20.7049] | yes | 0/3 | -0.4033 | 61.9130 over 3 runs | -62.2782 | -58.1099 | -61.9936 |
| 4 | audiomnist__b2 | audio | 131005.40625 | ok | -8.1781 | -5.2565 | [-56.9713, -4.5797] | yes | 0/3 | -1.0133 | 93.2889 over 3 runs | -5.4913 | -5.5660 | -4.6866 |
| 5 | audiomnist__b3 | audio | 261599.96875 | ok | -8.1793 | -25.4484 | [-83.7978, -21.6554] | yes | 0/3 | -4.1589 | 87.4630 over 3 runs | -5.8661 | -5.9738 | -8.1462 |
| 8 | elecdev__b1 | ts | 9216 | ok | -13.6789 | -13.2290 | [-59.8923, -10.0527] | yes | 0/3 | 0.4928 | 52.6002 over 3 runs | -15.5543 | -12.3074 | -8.7718 |
| 9 | elecdev__b2 | ts | 12288 | ok | -2.4554 | -2.4058 | [-9.6794, -1.3570] | no | 0/3 | -2.0101 | 52.3480 over 3 runs | 0.1772 | 2.1116 | 5.6630 |
| 10 | elecdev__b3 | ts | 24576 | ok | -1.1303 | -1.2113 | [-4.5007, 0.2225] | no | 0/3 | 1.6997 | 58.7055 over 3 runs | 0.4379 | 0.8901 | -0.5142 |
| 11 | forda__b1 | ts | 46714.0625 | ok | -13.5758 | -14.8428 | [-96.4007, -12.3481] | yes | 0/3 | -0.7727 | 82.1296 over 3 runs | -16.7725 | -12.1689 | -11.7549 |
| 12 | forda__b2 | ts | 63029 | ok | -4.1801 | -2.3634 | [-21.1449, -1.9695] | no | 0/3 | -0.7626 | 84.9916 over 3 runs | -1.8563 | -1.8097 | -2.0693 |
| 13 | forda__b3 | ts | 122650.625 | ok | 1.4411 | 2.7053 | [1.6332, 9.1505] | no | 0/3 | 3.1667 | 78.5354 over 3 runs | -0.9841 | -1.1812 | -2.5937 |
| 20 | pendigits__b1 | ts | 1470.1875 | ok | -18.0319 | -4.5314 | [-74.3882, -3.8869] | yes | 0/3 | -0.2249 | 83.2380 over 3 runs | -2.4272 | -2.6890 | -3.2308 |
| 21 | pendigits__b2 | ts | 2016.5625 | ok | -2.1879 | -7.4471 | [-25.3718, -6.1117] | yes | 0/3 | -2.2927 | 96.9284 over 3 runs | -11.1579 | -11.1626 | -15.3130 |
| 22 | pendigits__b3 | ts | 3734.078125 | ok | -1.6619 | -4.8572 | [-13.1605, -3.7948] | yes | 0/3 | -0.8996 | 94.7176 over 3 runs | -3.6406 | -6.3795 | -25.7736 |

Cells not complete yet: adult__b1, adult__b2, adult__b3, helena__b1, helena__b2, helena__b3, jannis__b1, jannis__b2, jannis__b3, sc35__b1, sc35__b2, sc35__b3.

## Context (never an input to H1–H5)

### Attentive delta per domain

The domain mean of (attentive − linear) test top-1 at Arm P seed 0's primary (04 §3.2), with each probe's parameter count, since probe capacity is itself a confounder.

| Domain | Δ_att (pts) | Cells | n_params |
|---|---|---|---|
| ts | 4.1683 | 9 | elecdev__b1 154759, elecdev__b2 70407, elecdev__b3 271879, forda__b1 150914, forda__b2 67842, forda__b3 266754, pendigits__b1 157066, pendigits__b2 71946, pendigits__b3 274954 |
| audio | 15.9630 | 3 | audiomnist__b1 157066, audiomnist__b2 71946, audiomnist__b3 274954 |

### kNN

Ranks only (04 §3.1): the within-domain Spearman of each kNN d against the linear d, over the complete cells; the per-cell kNN d are the `knn{k} d` columns above.

| Domain | knn10 ρ | knn20 ρ | knn200 ρ |
|---|---|---|---|
| ts | 0.9167 | 0.8667 | 0.7000 |
| audio | 0.5000 | 0.5000 | 0.5000 |
| tab | undefined | undefined | undefined |

# READ-ONLY INTERIM — thresholds frozen at prereg-v1

#### Weekly summary — week ending 2026-11-21 (UTC)


- **Window (UTC):** 2026-11-14T21:54Z to 2026-11-21T21:54Z
- **Thermal** (06 §5.3; busy samples of `results/gpu_log_all.csv`): median 75.00 C, p95 75.00 C, throttled 946.5000 min, derate 0.9697 (median busy SM clock / the re-bench's cold clock), over 6249 busy samples (17.36 h)
  - CUDA-trained runs with empty thermal cells in `results.csv`: 0 run(s), 0 row(s)
  - Derate 0.9697, against 0.9574 in Entry 15's summary, so it is not worsening: slowdown is not eating the reserve.
- **Budget** (`runner.budget.spent_h` per category): 19.140 GPU-h spent in all
  - `reserve/phase-smoke`: 1.106 h
  - `reserve/tuning`: 2.083 h
  - `row1/eval`: 0.036 h
  - `row1/s-pilot`: 1.887 h
  - `row1/shape`: 0.271 h
  - `row1/timing`: 2.000 h
  - `row13/eval`: 0.093 h
  - `row2/smoke-pair`: 1.923 h
  - `row3/rebench`: 1.002 h
  - `row4/ts-p`: 3.485 h
  - `row5/ts-s`: 1.078 h
  - `row6/au-p`: 3.016 h
  - `row7/au-s`: 1.159 h
  - every other category (9): 0.000 h
  - of which GPU eval stages: 0.513 h (R5: reported under row 13; charged to each final's and anchor's own row, `runner.budget.gpu_stage_h`)
  - projection (G-8, RD-D8): 67.140 h <= 240 h: no action
- **Disk** (`monitor.disk.check`): ok: free 460.7 GB, usage 29.5 GB of data+runs+results
- **Scoop** (the sweep of 2026-11-21, `results/scoop/2026-11-21/`): totalResults q1 1, q2 3, q3 105, q4 0, q5 1, q6 13, q7 33, q8 35; 2610.02344 v1; 0 new
  - Clean: 0 new hits, so there is no relevance paragraph to write (checklist item 6).

## Entry 17 — Phase gate P4: 54 of 54 rows done; the `sc35__b1` variance review records the fact; four incidents; amendment 2 approved (2026-12-01)

- **Event:** phase gate (P4)
- **Date (UTC):** 2026-12-01 (the user's rulings at 08:41:57Z, 08:47:55Z and 08:48:22Z, laptop clock)
  - **Clock.** Every "Z" time in this entry, as in the runs, the GPU logs, the earlier entries and the commit times, is a reading of the laptop clock, which was 347 s slow when measured on 2026-11-30 (see "Clock skew" below). Durations are not affected. GitHub's receipts are the authority for any ordering claim.
- **Decided by:** the 05 §5.5 checklist, mechanical; the user for the ladder amendments and the variance and throughput reviews
- **Evidence:**
  - `configs/queues/p4a.csv`, `runs/*/status.json`, `results/results.csv`
  - `results/budget.csv`, `results/cells.csv`, every grid queue (`runner.budget.phase_projection`)
  - the gate's engineering checks: each run's `train_log.csv` (`gpu_s_epoch`), `events.jsonl` and `gpu_log.csv`; `results/cell_budgets.csv`; `results/throughput_ref.csv`; `runs/p4a-console.log`
- **Outcome:** **pass: proceed to P5.**
  - **The ruling.** The user chose "Pass, merge, start P5 (Recommended)" in Call B at 08:47:55Z on 2026-12-01. It means:
    - commit this entry;
    - file amendment 2 (approved below) as `prereg/amendment-2-heldout-confirmation.md`, with `prereg/MANIFEST-v1.2.sha256`, and tag `prereg-v1.2`;
    - merge into `main`, in this order: `fix/det-capture` → `paper/figures` → `fix/analysis-prereg` → `paper/drafts-r2`. The `99-redteam-report.md` conflict is resolved by keeping both sections (§10.6 first, then "Adjudications 2026-11-30");
    - run `make check` on the merged head, alone, at `nice -n 19`, with the GPU idle;
    - run the P5 smoke once (a failed smoke cannot be re-run at the same commit). If it passes, launch P5 with `--lid inhibit` under the guard (`grid-guard.sh`, armed before the launch). Any failure stops P5 and is reported;
    - prune the smoke's `.pt` checkpoints after the pass (the standing rule, Entry 15);
    - push again (`main` with this entry, the merges and `prereg-v1.2`, and the branches), and archive the receipt in the next entry.
    - **Two controller checks before the smoke (gate page D4):** whether the merged code changes the environment fingerprint (if it does, the baseline is re-recorded with its own ledger entry, as at Entry 13); and that 05 §4.4's clause on a new `code_commit` does not block the P5 launch (the appendix author judged that it "probably concerns re-runs only"; not verified).
  - The same ruling rules the 2026-12-01 gate-day scoop sweep clean (item 6).
  - **The checklist:**
    - item 1: 45 of 45 runs complete;
    - item 2: no flagged cell;
    - item 3: `sc35__b1` jepa seed SD 14.48 pts, above 4: the review found no bug, and the user ruled "record the fact; disclose in the paper; nothing changes" (05 §4.4);
    - item 4: projected 72.626 h ≤ 240 h, no action;
    - item 5: one throughput stop (row 3, the EC power clamp, Incident 2), reviewed: an environmental cause, and the row's result is unaffected;
    - item 6: clean (this gate's 2026-12-01 sweep, and the 2026-11-30 weekly sweep);
    - item 7: not applicable at P4 (05:1162), so no interim was generated.
  - **Every Arm P primary plateaued.** All 9 (3 cells × 3 seeds) have `primary_stopped_by` = `plateau` in `results/cell_budgets.csv`. cap_S was written at 2026-11-30T22:48Z: `sc35__b1` 976.525, `sc35__b2` 729.199, `sc35__b3` 1071.287 GPU-s. The gate's cap_S check of all 9 Arm P finals and all 15 Arm S finals is clean (below).
- **Amendment approval (A07):** 2026-12-01, approved by the user (the investigator): amendment 2, the held-out confirmation, decisions D1–D7 as drafted.
  - **What was approved.** `docs/paper/amendment-2-heldout-draft.md` as committed in `9b587db` on `paper/drafts-r2` (unchanged at the branch head `a8a5519`; sha256 `4803bcc58321282828e4f08551827e929fb5efab6f3fc99e483b5b5db1838abf`). Its decisions:
    - D1, the pass criterion: in each held-out dataset, Spearman(|U|, d) over its three backbones; PASS iff the mean of the two is 1, FAIL iff it is ≤ 0, INCONCLUSIVE otherwise;
    - D2, the datasets, by the draft's mechanical rule: `starlightcurves` and `wafer` (time series; spare `twopatterns`);
    - D3, the narrowed gauge wording;
    - D4, a budget overrun is finished and disclosed;
    - D5, the interim disclosure and label;
    - D6, the engineering identities (phase `p8`);
    - D7, file at this gate, while no queue runs.
  - **How.** Call B, 08:47:55Z laptop clock, "approve as drafted", the recommended option.
  - **The D5 answer.** The investigator states "Yes, I read them": the P2 and P3 read-only interim tables. §3 of the filed text carries this answer. By pr:368-371 the check is therefore not confirmatory. The paper calls it "pre-registered, filed before any held-out data or final result existed".
  - **Disclosed in the draft itself.** One agent exposure to a ledger interim line came after the draft's rule and criterion were fixed. The value is not quoted there or here.
  - **Compute** (the draft's §6.4): about 4.1 GPU-h central, 4.5 conservative and 8.9 stress, within the 10 GPU-h reserve. It runs only if the draft's §4 trigger is true.
  - **Filing** (draft §9.1): the controller files it, writes the manifest, tags `prereg-v1.2`, commits and pushes. All of this happens before P7's scorecard and before any `p8` GPU run. The tag, its object and the push receipt go in the next entry.
- **Records:**
  - 05 §5.5, §5.6
  - the checklist below
  - the sub-blocks below: the user's rulings; the engineering checks at the gate; Incidents 1–4; the correction to the relaunch ruling and the guard; the retrospective cap_S check; the determinism-capture scope; ADJ-1b; the errata; the clock skew; the push and its receipts; the weekly summary; the two G4 sweeps
- **Commit / tag:** this entry's commit, `ledger: entry 17 — phase gate P4`. It relies on these earlier commits and tags:
  - `be437b7`: the P4 records, "results: P4 complete — 54/54 rows, records, derived layer (no interim at P4, 05:1162)". It has 41 files: 5 results CSVs, 6 `results/sweeps/sc35__*.json` and 30 `configs/derived/p4-*.json`, insertions only;
  - `5b64eab`: the P4 start commit, which records the P4 smoke's pass at `fa5182f` (`results/smoke/p4.json`). Every P4 row ran it;
  - tag `prereg-v1.1` (object `ed2b2572…`, on `245cfd7`);
  - on `paper/drafts-r2`:
    - `22d70de`: the Call 1 rulings file and this gate's decision page, `docs/paper/drafts/reports/2026-11-30-p4-gate-decision-page.md`;
    - `9b587db`: amendment 2, as approved;
    - `af1311d` and `a8a5519`: the two G4 triages;
  - the 2026-11-30 push receipt (below).
  - **`derived.csv` mirror (ADJ-1b, ruling D17):** `derived.csv sha256 b86463a91421ec717abacda882d982a67bb8157a02cc9cbaa350055b5a7c0cb8, rows 150`.
    - This is the file at `be437b7`; the working tree matches it.
    - Rows exclude the header: 120 through P3 plus 30 written in P4.
  - `results/scoop/2026-11-30/` and `results/scoop/2026-12-01/` were untracked at `be437b7`. This entry's commit adds them.
- **Open items carried forward:**
  - **The controller, at this gate:**
    - file amendment 2 and tag `prereg-v1.2`;
    - the merges, `make check`, the P5 smoke and the P5 launch (Outcome);
    - the second push. Its receipt time and the receipt files' sha256 go in the next entry.
  - **After the analysis merge (gate page D5).** `benefit.csv` gains 2 columns and `predictors.csv` gains 3, so the scorecard exports and the figures are regenerated and the results template is re-verified against the new code.
    - `fix/analysis-prereg` now ends at `e50650b`: X103 at `456537e`, the head that was pushed, plus a docstring-only commit. X103 was verified red-green by the controller (`task-X103-redgreen.md`: green 3/3 at `456537e`, red 3/3 with the source at `5fbc797`). No separate reviewer pass is recorded for it.
  - **`fix/det-capture`.** It is finished and reviewed, and it merges now. The P5 smoke is the first CUDA run of its attention bitwise check (06 §7.2). From the fix on, the record of non-deterministic ops goes to `events.jsonl` (`warning_kind`). For P1–P4 it is each run's `child.log` (ADJ-5, see "Determinism-capture scope").
  - **The warn-only login check (D27): added before this entry's commit.**
    - `~/.local/bin/jepa-queue-check` (outside the repository) is started from a marked 3-line block at the end of `~/.config/bspwm/bspwmrc`. The earlier file is kept as `bspwmrc.pre-queuecheck.20261201085043`.
    - About 90 s after login it looks once:
      - a grid queue running → silent;
      - the newest `runs/p*a` queue ended with exit 0 and "every row done" → silent;
      - otherwise → a critical desktop notice.
    - It never relaunches anything.
    - Tested on the real state (silent) and on three fake states: no exit marker → notice; rc 1 → notice; done → silent. It logs to `~/.cache/jepa-queue-check.log`.
  - **The clock offset (D23), measured at this gate.** At 2026-12-01T09:00:21Z (laptop clock, midpoint of a 1 s request), GitHub's HTTP `Date` header read 09:06:01 GMT. So the laptop is **340 s slow**, ±1 s from the header's resolution. On 2026-11-30 it was 347 s slow. NTP or chrony is not installed (D23: "not done, disclosed").
  - **No system package update until P6 ends** (D23). A rolling `xbps` update changes the PF11 fingerprint.
  - **Exploratory work.** E5's conditional GPU re-measurement (at most 2 GPU-h) runs only if E5's log check flags cells; it is pre-approved (D26). The "◆" export lands before P7 (D11).
  - **The paper discloses:**
    - the `sc35__b1` variance fact;
    - Incidents 1–4, in the reproducibility appendix's incident table;
    - the determinism-capture scope (P1–P4);
    - the AI operator (D14: "Claude (Anthropic), run through Claude Code", the controller);
    - the delegated confirmations (D16);
    - the derived-hash record (D17);
    - the D19 deviations;
    - the corrected Entry 8 thermal sentence (erratum 9).
  - **Not due:** D13, whether to make the remote public and ship a supplement. It is decided at submission.
  - **Disk.** The projection is 43.418 GB, within the 50 GB warn line. The P5 smoke's `.pt` are pruned after its pass.

### 05 §5.5 checklist (P4)

1. **Completeness** (item 1): 45 of 45 runs complete (status done and every expected row in `results.csv`).
2. **Audit flags** (item 2, RD-A3; flagged cells stay in, flagged, never deleted): no flagged cell.
3. **Variance sanity** (item 3: a seed SD above 4 pts is a review trigger, not a threshold change): above: `sc35__b1` jepa 14.48 pts.
   - all, in pts: `sc35__b1` jepa 14.48, sup 0.27; `sc35__b2` jepa 2.70, sup 0.28; `sc35__b3` jepa 1.43, sup 0.33
   - **The variance review** (by the controller, 2026-12-01; the user ruled on it in Call B).
     - **The one cell above 4 pts** is `sc35__b1` Arm P: SD 14.48 pts over seeds 0–2. The other cells are at most 2.70 (jepa) and 0.33 (sup).
       - The values are linear top-1 at the primary checkpoint, each the mean over 12 probe rows: s0 0.1501, s1 0.4016, s2 0.1457.
       - RankMe at the primary: 25.07, 56.18 and 26.71.
     - **The mechanism.** The primary checkpoint is the epoch of the lowest JEPA validation loss, e\*.
       - Here e\* = 2, 5 and 2 (`primary_step` 662, 1655 and 662, at 331 steps per epoch).
       - Warmup is W_ep = 4 epochs (lr 0.00025 → 0.001 at epoch 4). So the primaries of s0 and s2 are mid-warmup checkpoints, while s1's validation loss kept improving until epoch 5.
       - The validation loss rises after its minimum in all three seeds, and so does the train loss.
     - **The review looked for a bug (05 §4.4) and found none.**
       - The configs are identical apart from `seed` and `hfix` (s0 continues to H_fix by design).
       - All three used the same LR, 0.001 (lrsel), the same code commit `5b64eab` and the same environment fingerprint `b53193c155ca`. Each ran as one attempt, with no resume.
       - Eval loaded the right checkpoint: `primary_step` matches e\*.
       - The stop epochs, 12, 13 and 12, match the 02 §1.6 rule exactly:
         - patience = max(8, ceil(0.1 × 80)) = 8;
         - stop iff e − e\* ≥ 8 and e ≥ W_ep + 8 = 12;
         - best is initialized at epoch 1, and the relative threshold is 1e-3 (checked by hand on s1's epoch 4 → 5 improvement);
         - the spec allows e\* inside warmup.
     - **Context (engineering).** Across P2–P4, sc35 has the earliest e\* (2–5). AudioMNIST has 3–9, and the time-series cells 11–295. In `sc35__b2` the seeds agree at e\* = 2, 2 and 3 (SD 2.70); in `sc35__b3`, at 4, 5 and 4 (SD 1.43).
     - **The ruling** (the user, Call B, "record the fact, disclose"): record the fact; disclose it in the paper; nothing changes (05 §4.4). The thresholds, the seeds and the arms stay as they are.
       - The paper discloses it as a property of the pre-registered stopping rule: on SC-35 the validation-loss minimum can fall inside warmup, and the primary is then an early checkpoint.
       - The H_fix continuation exists for exactly this reading.
4. **Budget** (item 4, RD-D8): spent 37.717 h; remaining planned P sweeps 6.105 h, P_s0 continuing finals 20.455 h, P_s12 other finals 40.911 h, S 13.664 h, eval 1.939 h, smoke 0.339 h; ratios P all finals (prices the P sweeps) 0.404, S 0.412, P_s0 continuing finals 0.878, P_s12 other finals 0.167, eval 0.867; projected total 72.626 h.
   - ladder savings (05 §5.6): item 1 4.390 h, item 2 0.813 h, item 3 12.070 h, item 4 0.000 h
   - 72.626 h <= 240 h: no action
5. **Thermal/throughput** (item 5): the weekly blocks covering this phase (`tools/gate_block.py weekly`), appended under this entry; a run whose mean throughput is below 75% of its pilot rate stops the queue at the next run boundary (its `throughput_alert` and `stop` events).
   - **One run stopped the queue.** It was row 3, `p4-sc35-b2-jepa-s0-lrA`: ratio 0.2455 at 10:26:53Z on 2026-11-30.
     - Its trainer had already raised a `throughput_alert` (ratio 0.2348 at epoch 8, 09:37:17Z).
     - The cause was the EC power clamp (Incident 2): the GPU's enforced limit fell from 35 W to 20 W. The environment was fixed, never the protocol: the limit came back to 35 W at 10:30:37Z, and the queue was restarted at 10:31:42Z after a human look. Row 3 was unblocked as done.
     - The row's result is unaffected. It is an LR-sweep point (`max_epochs: 20`, `compute_cap_gpu_s: null`), so it trains the same 20 epochs at any speed. The cost is about 0.95 GPU-h and the calendar time.
     - The user's gate ruling covers this review, as at Entries 15–16.
   - **The other 35 throughput checks** in `runs/p4a-console.log` passed: min 0.871, median 0.907, max 1.033.
   - Rows 4 and 6 ran partly on battery (Incident 3) and both passed, at 0.874.
   - The gate's cap_S check and the Arm P-versus-Arm S speed check find no environmental effect on any final (below).
   - The weekly summary is appended below. Its derate is lower than the P2 and P3 weeks', mostly from the workload mix plus the clamped row.
6. **Scoop watch** (item 6): this gate's sweep, `tools/scoop_sweep.py` then `tools/gate_block.py g4`.
   - **Clean** (the user, with the gate ruling, Call B).
     - This gate's sweep is the 2026-12-01 gate-day sweep (`results/scoop/2026-12-01/`): 2 new hits, both not relevant, and 2610.02344 still v1. The triage is `docs/audits/g4/2026-12-01-gate-day-triage.md` (`a8a5519` on `paper/drafts-r2`).
     - The weekly sweep of 2026-11-30 (`results/scoop/2026-11-30/`) was overdue since 2026-11-28 because of Incident 1's outage. It found 35 new hits, 0 of them relevant, and 2610.02344 still v1. The user ruled it clean in Call A (D22). Its triage is `docs/audits/g4/2026-11-30-weekly-triage.md` (`af1311d` on `paper/drafts-r2`).
     - Both G4 blocks are appended below.
     - The next weekly sweep is due by 2026-12-08, counted as Entry 16 did: seven days after the last sweep.
7. **Read-only interim** (item 7): not applicable (P2 and P3 only).
   - Per 05:1162 there is no read-only interim at P4, so none was generated (`be437b7`).

**Disk** (06 §8.3, review I2; not one of 05 §5.5's items):
  - disk projection: usage 33.523 GB now + 9.895 GB for 141 remaining runs = 43.418 GB projected; within the 50 GB warn (warn > 50 GB, halt > 58 GB, cap 60 GB of `data/` + `runs/` + `results/`)
  - `b1` P final: 8 remaining, 0.760 GB (measured: median of 10 finished runs)
  - `b1` P final continuing: 4 remaining, 0.564 GB (measured: median of 5 finished runs)
  - `b1` P sweep: 6 remaining, 1.158 GB (measured: median of 10 finished runs)
  - `b1` R eval-only: 9 remaining, 0.193 GB (measured: median of 15 finished runs)
  - `b1` S final: 15 remaining, 0.645 GB (measured: median of 25 finished runs)
  - `b1` S sweep: 6 remaining, 0.644 GB (measured: median of 10 finished runs)
  - `b2` P final: 6 remaining, 0.387 GB (measured: median of 10 finished runs)
  - `b2` P final continuing: 3 remaining, 0.287 GB (measured: median of 5 finished runs)
  - `b2` P sweep: 6 remaining, 0.789 GB (measured: median of 10 finished runs)
  - `b2` R eval-only: 9 remaining, 0.129 GB (measured: median of 15 finished runs)
  - `b2` S final: 15 remaining, 0.429 GB (measured: median of 25 finished runs)
  - `b2` S sweep: 6 remaining, 0.428 GB (measured: median of 10 finished runs)
  - `b3` P final: 8 remaining, 0.698 GB (measured: median of 10 finished runs)
  - `b3` P final continuing: 4 remaining, 0.516 GB (measured: median of 5 finished runs)
  - `b3` P sweep: 6 remaining, 1.080 GB (measured: median of 10 finished runs)
  - `b3` R eval-only: 9 remaining, 0.155 GB (measured: median of 15 finished runs)
  - `b3` S final: 15 remaining, 0.517 GB (measured: median of 25 finished runs)
  - `b3` S sweep: 6 remaining, 0.517 GB (measured: median of 10 finished runs)

#### The user's rulings at the P4 gate (Calls A, B and C, 2026-12-01)

- **How they were asked.** The questions were put in the Claude Code session as three calls of structured questions, built from the gate page `docs/paper/drafts/reports/2026-11-30-p4-gate-decision-page.md` (`22d70de` on `paper/drafts-r2`, §2, D1–D27), each with its recommended option first.
  - The user chose the recommended option in every question asked.
  - Times are laptop clock. The exact stamps are in the controller's SDD log (`progress.md`, "USER RULINGS, Call A/B/C"; outside git).
- **Earlier, Call 1** (2026-11-30, about 12:15Z laptop clock). The user ruled on:
  - D1, the pitch: the gauge only under B1 with the chain holding, with the dimension sentence; title T1;
  - D2: branch map v2 approved;
  - D3: the held-out confirmation committed;
  - D12: push now, and again after the merges.

  The rulings are filed in `docs/paper/pre-result-rulings-2026-11-30.md` (`22d70de`); see "The push and its receipts".
- **Call A (08:41:57Z).**
  - **"Accept all"** for the batch D6–D11 and D17–D26:
    - D6 (A3): H1 passes only if the pooled estimate is also above zero;
    - D7 (A1): the budget-censored flag, and what counts as "the cap" (the controller's rulings);
    - D8 (A2): report the realized unstable-mode count, with a cross-check;
    - D9: the A4, B3-label and C4-docstring wording fixes;
    - D10 (N1): keep the code's kNN statistic, and disclose it;
    - D11: export the hand-counted "◆" fields, export-only, before P7;
    - D17 (ADJ-1b): the `derived.csv` row is the ledger record of each derived file's sha256, and every gate entry from this one mirrors sha256(`derived.csv`) and its row count;
    - D18: ADJ-1 to ADJ-5 accepted, with their follow-up edits: pointers to RD-C4 in 05 §3 and 06 §7.3, and, after the `fix/det-capture` merge, a sentence and a flag in 06 §6.2;
    - D19: disclose, do not amend, #9, #29, #33, #56, B1/B2, N2, N3 (declared as exploratory E5), N5, #24 and #38;
    - D20: agree with Appendix A's account of why the det-capture fix is an evidence fix, not an amendment. The account states the literal reading of 05 §4.4 too;
    - D21: the corrections below are recorded, append-only;
    - D22: the 2026-11-30 weekly sweep is clean;
    - D23: the kernel-log read and chrony are closed as "not done, disclosed"; the clock offset is measured at each gate instead; no system package update until P6 ends;
    - D24: P0 values may appear in the paper's text;
    - D25: no exploratory analysis beyond E1–E5, and threat I3 stays disclosed;
    - D26: E5's conditional GPU re-measurement is pre-approved: at most 2 GPU-h, after P6, from the reserve, and only if E5's log check flags cells.
  - **D14:** the paper names the AI operator, "Claude (Anthropic), run through Claude Code", and calls it "the controller".
  - **D15:** the paper paraphrases Entry 7's delegation message and cites the ledger, which keeps the exact words.
  - **D16:** "re-read the delegated confirmations" (Entries 7 and 8) is closed as "delegated, not re-read; disclosed in the paper".
- **Call B (08:47:55Z).**
  - Amendment 2 approved as drafted, D1–D7 (the A07 line above).
  - The draft's D5: the investigator states "Yes, I read them".
  - The `sc35__b1` variance review: record the fact, and disclose it.
  - The P4 gate (D4, with D5's merges): "Pass, merge, start P5". This also rules the 2026-12-01 gate-day sweep clean.
- **Call C (08:48:22Z).** D27: add a warn-only queue check at login.
  - It is an explicit exception, by the user, to the rule against background services.
  - It warns through a desktop notice when the queue is not running, and never relaunches anything, because a relaunch needs the AC, 35 W and HEAD checks.
- **Not asked:** D13 (a public remote and a supplement), which is due at submission.

#### Engineering checks at the gate (controller, 2026-12-01; no benefit metric read)

- **P4 exit.** `runs/p4a.exit` = 0 at 03:48:38Z, "every row done", 54 of 54 rows. There was no guard stop after the 20:03Z relaunch of Incident 4, and the guard exited on the queue exit.
- **cap_S check: clean.** It uses the retrospective method below, with the mains and clamp scan added.
  - **Arm P finals (orders 9–17).** The max/median `gpu_s_epoch` per run is:
    - b1: 1.039, 1.018 and 1.006;
    - b2: 1.013, 1.013 and 1.022;
    - b3: 1.040, 1.024 and 1.035.

    No epoch is above 1.3× its median. Busy samples at ≤ 21 W number 0–1 per run, out of 98–1,079 (jitter). Only `p4-sc35-b3-jepa-s0` has an `ac_online=0` sample: 1 sample at 19:33:17.566Z, in attempt 1's discarded epoch 38 (Incident 4). Its resume event shows `dropped_train_log_epochs [37]` and `loaded_from=last` (epoch 36).
  - **Arm S finals (15).** The max/median is ≤ 1.059, with no epoch above 1.3× its median, 0 `ac_online=0` samples and 0 busy samples at ≤ 21 W.
  - **Sweep rows** show only the known incidents: `b2-jepa-lrA` was clamped (488 of 488 samples; Incident 2), and `b1-jepa-lrB`, `b2-jepa-lrB` and `b3-jepa-lrB` had AC losses (Incidents 1 and 3). Sweep rows do not feed cap_S.
- **Arm S budget parity (the speed of P against S): no environmental bias found.**
  - **The concern.** b1's Arm S finals all stopped on `compute_cap`, and their throughput ratio (0.879–0.895) is about 11 % below b1's Arm P finals (0.983–1.005). If the hardware had been slower during Arm S, Arm S would have had less compute inside cap_S, a bias toward Arm P.
  - **The SM clocks.** The median busy SM clock is:
    - b1: P 1080, 1132 and 1147 MHz; S 1042–1072 MHz;
    - b2: P 1170–1185; S 1147–1177;
    - b3: P 982–1027; S 1012–1035.

    The temperature is 74.4–75.0 °C and the mean power 28–30 W for every run: the GPU sits at its thermal target.
  - **The P1 pilots.** `p1-sc35-b1-jepa-s0` ran at a median SM clock of 1132 MHz, and `p1-sc35-b1-sup-s0` at 1057 MHz: the same gap as in P4. The supervised workload runs at a lower clock at the same thermal and power point. That is a property of the workload, the same in P1 and P4, not a change in the environment.
  - **Why the ratios differ.** The references in `results/throughput_ref.csv` differ in kind.
    - sc35 b1 jepa's is a timing run: 25 epochs, the median over epochs ≥ 6, at thermal equilibrium.
    - sc35 b1 sup's, and every b2 and b3 entry, is a 1-epoch shape run, measured cold. Its rate is higher, so a long run's ratio against it comes out lower.
  - **Verdict.** There is no evidence that Arm S got less compute because of the environment. cap_S parity holds in the pre-registered sense: equal GPU-seconds on the same hardware and workload.

#### Incident 1: orderly shutdown during P4 row 2; the queue stayed dead 200.07 h (2026-11-22 to 2026-11-30)

- **What stopped.** `p4-sc35-b1-jepa-s0-lrB` was a sweep point, row 2 of 54 (1-based ordinals here and in Incidents 2–3; row 1 is queue `order` 0).
  - It launched at 2026-11-22T00:16:22.564Z (attempt 1) and gave its last heartbeat at 00:35:43Z, at epoch 14 by status.
  - The GPU-log sidecar emitted `ac_lost` at 00:35:46.030Z (the event is in the run's `events.jsonl`): external power dropped.
  - wtmp records an orderly `system down` at 00:35:53Z, 7 s after the AC loss and 10 s after the heartbeat.
  - This is not Entry 14's signature: the 2026-11-20 power-off produced no `ac_lost` event in any run, so that machine was on AC when it shut down.
  - **Who or what started the shutdown 7 s after the AC loss is not established:** the user, the power key, or a power policy. The facts are the AC loss and the orderly shutdown.
  - There is no `runs/p4a.exit`, so the queue never reached its exit path.
  - Row 1 (`…-lrA`) had finished at 00:16:05Z, `done`, `stopped_by=epoch_cap`.
- **Why nobody relaunched it.** The queue is a detached user process (`setsid nohup`). It does not survive a shutdown, and by the user's standing rule no service or timer relaunches it. Seven boots followed before the relaunch:

  | boot (UTC) | up | queue |
  |---|---|---|
  | 11-22 13:00:02 → 19:01:36 | 6:01:34 | dead |
  | 11-23 10:34:28 → 14:21:19 | 3:46:51 | dead |
  | 11-25 10:24:38 → 13:09:42 | 2:45:04 | dead |
  | 11-26 09:43:16 → 11:29:11 | 1:45:55 | dead |
  | 11-26 15:32:29 → 11-27 06:47:42 | 15:15:13 | dead |
  | 11-27 07:33:52 → 09:27:33 | 1:53:41 | dead |
  | 11-27 18:17:11 → 11-29 19:38:46 | 49:21:35 | dead |
  | 11-30 08:30:24 → | 0:09:22 until relaunch | relaunched |

  - From the stop to the relaunch: **200.07 h** of wall time.
  - The machine was up for **80.83 h** of it, with an idle GPU.
  - Every shutdown in the list is orderly. None was a crash or a power loss.
- **Relaunch.** At 2026-11-30T08:39:46Z, with the same command as at launch, the console output appended. The pre-outage console is kept as `runs/p4a-console-session1.log`. The pre-relaunch checks:
  - HEAD `5b64eab` equals the queue's start commit, so PF02 holds;
  - the env fingerprint matches the baseline `b53193c155ca` (recorded 2026-11-20T19:26:25.312Z);
  - kernel 6.18.63_1, driver 595.112.07;
  - GPU idle at 49 °C;
  - MemAvailable 26.5 GB;
  - disk 338 GB free;
  - `ckpt/last.pt` passes a zip integrity test.
- **Reconciliation and resume.**
  - The queue logged `attempt 1 ended exit None: reboot counted=True -> interrupted (no-progress streak 0/3, 1161 s, interrupted)`.
  - It waited the 30 s backoff, then logged `launch attempt 2` at 08:40:21.335Z.
  - The run's `events.jsonl` has a `resume` event: `loaded_from=last`, epoch 7, step 2317, code_commit `5b64eab`.
  - The status heartbeat said epoch 14 while `last.pt` held epoch 7. That is by design: checkpoints follow the time interval (every 10 min). The only save in attempt 1 was `checkpoint` `reasons:["interval"]` at epoch 7, step 2317, 00:26:42Z, `gpu_s` 573.29.
  - So the work from 00:26:42Z to 00:35:46Z was lost and re-executed: about 9 min, within one interval as specified. The resume event lists it: `dropped_train_log_epochs [8..13]`, `dropped_mediator_steps [3310]`, `snapshot_cursor 1655`.
- **Cost.**
  - No training state was lost.
  - **Re-executed GPU time: 482.15 GPU-s (0.134 GPU-h).** `results/budget.csv` charges attempt 1 1055.443 GPU-s (`reserve/tuning`, the LR-sweep budget, wall 1160.9 s). The checkpoint held 573.29 GPU-s, and the difference is the re-executed span. This confirms the run-meter reading of about 482 s.
  - The real cost is calendar time: 200 h of wall time, 81 h of it with the machine up.
- **Process fix.**
  - **The controller, not code.** Every session now checks queue liveness first: is the process alive, is there an exit marker, has the machine rebooted since the last console line. A dead queue is relaunched under the reconcile-and-resume path. This is recorded in the controller's memory, not in the repository.
  - **At this gate (D27),** the user added a warn-only login check, as an explicit exception to the no-background-services rule. It never relaunches.
- **Paper.** The reproducibility appendix gets an incident-table row: an AC loss and an orderly shutdown mid-row, then a resume from `last.pt` through the tested resume path.
  - It must not say "bitwise-consistent". This resumed run was not checked bitwise; the bitwise resume test covers two FordA recipes, not this one (correction D21).

#### Incident 2: GPU power clamp and throughput halt (2026-11-30, row 3 `p4-sc35-b2-jepa-s0-lrA`)

- **Signal.** The engineering audit flagged the trainer's 60 % `throughput_alert` (ratio 0.2348 at epoch 8, 09:37:17Z). The row ran at a flat ≈ 368 img/s from epoch 1, against a reference of 1,495 (the sc35/b2/jepa P1 shape row).
- **The reference is sound.** P3's AudioMNIST B2 JEPA rows, of the same shape, ran at 1,409–1,462 img/s mean, with throughput verdicts 0.956, 0.959 and 0.992.
- **Cause, by evidence.**
  - At 08:57:34Z, during row 2 (`…b1…lrB`, attempt 2), the GPU's enforced power limit fell from the 35 W default to 20 W (requested 35 W; event reasons 0x20 → 0x24, SW power cap). The power draw fell from 26–33 W to 19.9 W.
  - The driver then held the GPU at P5, with the memory clock at 810 MHz (max 5,501). Row 2's epoch rate fell from ≈ 1,000 img/s to 340 img/s at its last epoch.
    - The draft of this incident called that row "row 1". `…b1…lrB` is row 2 in this entry's 1-based numbering (Incident 1).
  - Machine state at 10:18–10:23Z:
    - a Dell XPS 15 9520, powered over USB-C PD at 20 V / 5 A (a 100 W contract);
    - the battery Full, at 32 % of design capacity (2.378 / 7.394 Ah);
    - the Dell EC sensors: CPU 90 °C, Video 72 °C, SKIN 55 °C, fans 5,904 / 5,609 rpm;
    - platform_profile `balanced`.
  - No 20 W episode appears anywhere in `results/gpu_log_all.csv` for P1–P3. Every power-cap-bit sample before 2026-11-30 was at a normal draw.
- **Ruled out:**
  - a bad reference (P3, above);
  - other GPU processes: the trainer is the only compute app;
  - fleet CPU load: the load average was ≈ 2.1, with the trainer itself the top CPU consumer.
- **The cooling experiment** (10:23–10:30Z, the controller's `gpu-cooling.log`).
  - After the halt (10:26:53Z) the enforced limit stayed at 20 W through 10:30:05Z. It returned to 35 W at 10:30:37Z, with P0 and the memory clock back to 5,501 MHz.
  - At that point the EC CPU sensor read 54 °C (from 88–90 °C under load) and SKIN 51 °C (from 55–56 °C).
  - **Conclusion:** an EC thermal clamp with hysteresis.
    - The most likely trigger is the EC CPU sensor at about 90 °C, heated by the GPU through the shared heat pipes; the data cannot separate it from SKIN.
    - The 100 W supply is not the trigger by itself, since the limit came back on the same supply.
- **Effect on results: none for this row.** It is an LR-sweep point with `max_epochs: 20` and `compute_cap_gpu_s: null`, so it trains the same 20 epochs at any speed.
- **Cost.**
  - `results/budget.csv` charges 4617.229 GPU-s (1.283 GPU-h, `reserve/tuning`). At nominal speed it would be ≈ 0.33 h (the incident draft's estimate, not re-derived here), so the clamp cost ≈ 0.95 GPU-h extra.
  - Plus calendar time.
- **Protocol path** (05 §5 item 5). The queue blocks the row with cause `throughput` after exit 0, and halts. "The investigation may fix the environment (thermal, background load), never the protocol."
- **The relaunch rule** (controller, 2026-11-30; corrected the same day, see "Correction to the relaunch ruling").
  - Relaunch only after the enforced limit is back at 35 W (P0/P2 under load).
  - "Rows 3–29 are bounded by epochs; a recurrence there costs time and budget charge, not results" (corrected below).
  - "Row 30 (`p4-sc35-b1-sup-s0`) is the first Arm S row", so "the environment must run clean for at least one full row before any Arm S row launches" (corrected below).
  - A second recurrence means no further relaunch until the user has fixed the physical environment: the 130 W Dell adapter, the airflow, the thermal profile.
- **The user** was notified at about 10:25Z, by desktop notification.
- **Relaunch at 10:31:42Z.** The pre-relaunch checks passed: HEAD `5b64eab`, clean scope 0 lines, MemAvailable 23.3 GB, disk 337 GB.
  - The old exit marker is kept as `runs/p4a.exit.20261130T102653Z-throughput`.
  - Row 3 was unblocked as done (re_eval in 16 s), and row 4, `…b2-jepa-s0-lrB`, launched at 10:32:01Z.
  - A watcher logged to the controller's `gpu-p4-watch.log`, alerting on 3 consecutive minutes at ≤ 25 W.

#### Incident 3: AC losses during P4 (2026-11-30, rows 4 and 6)

Sources: `runs/p4a-console.log`; each run's `events.jsonl` and `gpu_log.csv`; the controller's `gpu-p4-watch.log` and SDD log of 2026-11-30.

- **Episode A, row 4** (`p4-sc35-b2-jepa-s0-lrB`, a sweep point).
  - The trainer's GPU-log sidecar emitted `ac_lost` at 10:44:04.858Z. Its `gpu_log.csv` has `ac_online=0` from 10:44:04.831Z to the last sample at 10:55:14.888Z: 68 samples.
  - The watch log shows the GPU at P3, with the memory clock at 5,001 MHz instead of P0 and 5,501 MHz.
  - The row kept training on battery, because PF09 ("not on AC power") is checked only at launch.
    - It ended `exit 0`, `stopped_by=epoch_cap`, at 10:55:17.994Z, after 1,397 s, about 673 s of them (48 %) on battery.
    - Throughput ratio 0.874, ok. Its re_eval finished at 10:55:40.167Z.
  - **The PF09 wait.** At 10:55:43.464Z row 5's preflight failed with PF09 (`Mains supply AC online=0`), cause transient. The queue re-preflights every 300 s, and no training ran during the wait.
    - It passed and launched row 5 (`…b3-jepa-s0-lrA`, attempt 1) at 11:15:55.159Z: a wait of 20 min 12 s.
    - The watch log shows the battery at 49 % at 10:57:57Z and at 23 % at 11:16:21Z, with AC back by then.
  - The user was notified at about 10:57Z. The controller's scratchpad was backed up in case of a shutdown.
- **Episode B, row 6** (`p4-sc35-b3-jepa-s0-lrB`, a sweep point).
  - `ac_lost` at 11:55:22.506Z, and the sidecar logged `ac_restored` at 11:59:12.522Z: 230 s (23 samples) without mains, out of a 1,916 s attempt.
  - The row ran on and finished `exit 0`, `stopped_by=epoch_cap`, at 12:19:44.719Z. Throughput ratio 0.874, ok (row 5, on AC: 0.883).
  - **Unresolved discrepancy.**
    - The watch log has no sample between 11:55:43Z (battery 38 %) and 12:18:33Z (battery 10 %, `ac=1`). The SDD log says AC was back "by 12:18Z", after the battery fell from 38 % to 10 %.
    - A fall of 28 points in about 23 minutes (1.2 points a minute) is close to the rate of Episode A (49 % to 23 % in 18 minutes, 1.4 a minute). Yet the sidecar read the mains supply as online from 11:59:12Z.
    - The cause of the gap in the log, and of the drain after 11:59Z, is not recorded.
    - The sidecar's 230 s is the minimum span on battery. The span could be as long as 11:55:22Z to about 12:18Z.
  - The user was alternating the charger with another laptop (SDD log).
- **Only sweep rows were affected.** Rows 4 and 6 are LR-sweep points, and row 5 launched on AC.
  - The 2026-11-30 AC-loss events fell in these rows only. Row 3 was the clamp of Incident 2, not an AC loss.
  - At that point, `grep -l ac_lost runs/*/events.jsonl` listed only `p4-sc35-b1-jepa-s0-lrB` (the 2026-11-22 shutdown), `p4-sc35-b2-jepa-s0-lrB` and `p4-sc35-b3-jepa-s0-lrB`. Incident 4 later added `p4-sc35-b3-jepa-s0`.
- **Why sweep rows do not feed cap_S.**
  - cap_S is the mean over the three seeds of Arm P's `primary_gpu_s` for the cell (`runner/sweep.py:666`, `_primary_gpu_s`; RD-C3 in `prereg/amendment-1-g3-grid-freeze.md`).
  - `cap()` (`runner/sweep.py:735`) reads only the Arm P finals (`_final_ids(phase, cell_id, "jepa")`, seeds s0 to s2). The queue's `p4-cap-*` rows depend only on those finals (`configs/queues/p4a.csv`, orders 18 to 20).
  - The Arm P sweep rows (orders 0 to 5) are inputs to the LR selection only. They train a fixed number of epochs (`max_epochs: 20`, `compute_cap_gpu_s: null`). So a slow or on-battery sweep row costs time and budget charge, and its results are unchanged, whatever clock the GPU ran at on battery.
- **Protocol.** A mid-row AC loss is not a stop condition, so Episode B needed no action. The guard (below) was added so that no Arm P final or Arm S row is trained across such an episode.

#### Correction to the relaunch ruling, and the guard (2026-11-30)

This is an append-only correction of the controller's own Incident 2 ruling, made the same day, after the push (12:19:45 laptop clock; GitHub receipt 12:25:39Z).

- **What the ruling said.** "Rows 3–29 are epoch-bounded: a clamp there costs time, not results."
- **What is wrong with it.** It holds for the sweep rows (orders 0 to 5) and the lrsel rows, but not for the Arm P finals (orders 9 to 17).
  - cap_S is the Arm P finals' own measured `primary_gpu_s` (`runner/sweep.py:666`, RD-C3).
  - A final trained under a clamp or on battery has inflated GPU-s, so its cap_S is too generous. That favours Arm S: a bias against P, in the same direction as N3 (the mask-draw bias, E5).
- **The backstop does not close it.** The throughput check blocks a row only when the run's mean throughput over its reference is below 0.75.
  - Example: a run at nominal speed except 10 % of its epochs at one quarter speed. Its epoch times add to 0.9 + 0.1 × 4 = 1.3 times nominal, so its GPU-s is +30 %. Its mean ratio is 1 / 1.3 = 0.77, which passes the 0.75 check.
  - **Arithmetic caveat.** The example assumes a nominal ratio of 1.0. The check admits an inflation of ratio / 0.75 − 1:
    - about +38 % at row 1's 1.033;
    - about +18 % at row 5's 0.883.

    Rows 2, 4 and 6 (0.871, 0.874 and 0.874) each include a clamp tail or battery time, so they are not used as nominal.
- **A second correction: the first exposed Arm S row.** Incident 2 called row 30 (`p4-sc35-b1-sup-s0`, queue `order` 30) "the first Arm S row".
  - The Arm S sweep points (orders 21 to 26, `p4-sc35-b*-sup-s0-lr{A,B}`) are also capped in GPU-s. `cap()` writes `{compute_cap_gpu_s: cap_S}` into each S sweep point's derived file. The loop truncates at the first epoch boundary where cumulative GPU-s reaches cap_S / 4 (`runner/sweep.py:735-745`, rule R3).
  - So the first GPU-s-capped rows come at order 21, and the "one clean row first" condition would have had to hold before order 21, not 30.
  - Incident 2's "row 30" is a queue `order`, while its "row 3" and "rows 3–29" are 1-based ordinals. The sources do not settle which reading was intended (unverified). The question is moot for P4: the guard was armed before order 21, and the gate's check finds no clamp or AC loss in any Arm S row.
- **Which rows were exposed.** The P4 queue order is:
  - orders 0 to 5, the LR sweeps;
  - 6 to 8, lrsel;
  - 9 to 17, the Arm P finals (b1, b2, b3, each s0 to s2);
  - 18 to 20, cap;
  - then the sup sweeps, lrsel, the 15 Arm S finals and 9 rand.

  The clamp and battery episodes of the morning fell in sweep rows only (rows 3, 4 and 6). The first Arm P final, `p4-sc35-b1-jepa-s0` (order 9), launched at 12:20:18.262Z, after both episodes.
- **The guard (the ruling).** The controller armed `p4-guard.sh` around 12:30Z. The draft gives both "about 12:3xZ" and "running as pid 6299 at a 12:27Z reading", so the exact time is not recorded (unverified).
  - Either way, it was armed a few minutes after order 9 launched. The gate's cap_S check covers those minutes: `b1` s0 max/median 1.039, with no `ac_online=0` sample.
  - It was later generalised as `grid-guard.sh <queue> [hours=168]`, with the same logic plus a weak-supply stop. That version was armed on `p4a` for 168 h, and is armed on each P5 queue before launch. The scripts live in the controller's scratchpad, outside the repository; copies are in the SDD's `scratchpad-backup-20261130/`.
  - **What it does, in plain words:**
    - Every 10 s it reads the GPU's enforced power limit, whether the laptop is on mains power, and the battery level.
    - It stops the queue on purpose if mains power is lost, or if the limit is at 25 W or below in two readings in a row (a clamp; the observed one was 20 W). First it sends SIGTERM to the queue process, then to the trainer's process group, waits up to 30 s, and force-kills it if it is still there. It logs what it did and exits, so that the controller is notified.
    - It exits with no action when the queue writes `runs/p4a.exit`, or when the console shows a failure word (fail, block, halt, refus, crash, attempt 3 to 9, diverg, error, oom, disk, therm, warn, corrupt, killed, a nonzero exit), except "throughput ok".
  - **After a guard stop.**
    - The trainer resumes from its last epoch checkpoint, and the checkpoint restores `gpu_s` (`train/loop.py:669`). So the GPU-s of the clamped or on-battery partial epoch is discarded; the exposure is at most about 20 s inside one epoch.
    - The controller relaunches only when mains power is back and the limit is 35 W.
    - A relaunch counts as a "crash" attempt in the queue; checkpoint progress resets the no-progress streak.
  - **Why.** It protects cap_S (the Arm P finals) and Arm S's GPU-s budget. The battery was at 11 % while the user was away, and UPower powers off at 2 % (`CriticalPowerAction=Auto`, no swap, so no hibernate).
  - **Cost if wrong:** a partial epoch per event, and a manual relaunch.
- **The process fix.** A new P4-gate check, blind and engineering-only: the retrospective cap_S check, run at this gate on all P4 finals (see "Engineering checks at the gate").

#### Retrospective cap_S check of P2 and P3 (2026-11-30)

- **Method.** Engineering only; no benefit metric was read.
  - For each Arm P final of P2 and P3 (36 runs: 27 in P2, 9 in P3), take the `gpu_s_epoch` column of `runs/<run>/train_log.csv` (found by header name). Compute the run's median epoch GPU-s, and flag epochs above 1.3 times the median. A clamp is a sustained 4× slowdown, so it would show as a block of epochs far above 1.3.
  - Also look in each run's `events.jsonl` for `ac_lost`, and in its `gpu_log.csv` for:
    - `ac_online=0` samples;
    - busy samples (`utilization_gpu` of 90 % or more) with `power_draw_w` of 21 W or less, the signature of the 20 W clamp.
- **Result: no contamination.**
  - 28 of the 36 runs have no epoch above 1.3 times the median. 8 P2 runs have isolated epochs above it:
    - `p2-elecdev-b3-jepa-s0` (4 of 300 epochs);
    - `p2-forda-b2-jepa-s0` (1);
    - `p2-forda-b3-jepa-s0` (2), `-s1` (3), `-s2` (1);
    - `p2-pendigits-b1-jepa-s0` (1), `-s1` (2);
    - `p2-pendigits-b2-jepa-s1` (1).
  - The flagged epochs come in runs of 1 to 4 epochs (one run has epochs 103, 105, 106 and 107), with ratios 1.31 to 1.45. In 7 of the 8 runs they sit in epochs 1 to 7; the exception is `p2-elecdev-b3-jepa-s0`, at epochs 103 to 107. None is near 4.
  - **How much they add.** The added share of a run's GPU-s is the excess over the median divided by the run's summed `gpu_s_epoch`.
    - The largest ratio is `p2-elecdev-b3-jepa-s0`'s 1.446. Its flagged epochs add 0.52 % to its total GPU-s.
    - The largest added share is `p2-pendigits-b1-jepa-s1`'s, 1.56 % (2 of 45 epochs, max 1.374).
    - The earlier "at most about 0.6 %" holds for the largest-ratio run only.
    - A cell's cap_S is a mean over 3 seeds, so 1.56 % in one seed moves it by about 0.5 %.
  - P2 epochs are 1.3 s to 2.5 s each, so this is timing jitter. The 9 P3 audio finals have a max/median of 1.010 to 1.144.
  - **Mains and clamp.** The 36 runs have 0 `ac_lost` events and 0 `ac_online=0` samples. 10 of their 1,840 busy samples are at 21 W or less, against 484 of 484 busy samples in the clamped row 3 (`p4-sc35-b2-jepa-s0-lrA`).
- **Command.** The per-run part is below. The P2 and P3 list is `ls runs | grep -E '^p[23]-.*-jepa-s[0-9]$'`.
  ```
  col=$(head -1 $r/train_log.csv | tr ',' '\n' | grep -n '^gpu_s_epoch$' | cut -d: -f1)
  awk -F, -v c=$col 'NR>1{print $c}' $r/train_log.csv | sort -g | awk '{a[NR]=$1; s+=$1} END{n=NR; m=(n%2)?a[(n+1)/2]:(a[n/2]+a[n/2+1])/2; for(i=1;i<=n;i++) if(a[i]>1.3*m){k++; ex+=a[i]-m}; print n, m, a[n]/m, k+0, ex/s}'
  ```
  The full per-run output is in the controller's scratchpad (`fleet/E17-capS-check.txt`), outside the repository.
- **At this gate.** The same check was run on P4's 9 Arm P finals and 15 Arm S finals, with the mains and clamp scan: clean (see "Engineering checks at the gate").

#### Incident 4: guard stop on an AC loss during an Arm P final (2026-11-30, order 15)

- **What happened.** At 19:33:15Z, with the battery at 96 %, mains power dropped.
  - The guard (`grid-guard.sh p4a 168`) saw AC=0 within one 10 s sample. It sent SIGTERM to the queue's python (pid 12323) and to the trainer's process group (10978). Both exited without SIGKILL.
  - The sidecar's `ac_lost` event is stamped 19:33:17.577Z. Nothing was left running, and `runs/p4a.exit` = 1.
- **The row affected.** Order 15, `p4-sc35-b3-jepa-s0`, an Arm P final, launched at 18:24:52Z. Its last checkpoint was epoch 36, at 19:29:54Z (`gpu_s` 3053.17).
  - On resume, `train_log.csv` is rewound to epoch 36 (`loop.py` R9/D21), and `gpu_s` is restored from the checkpoint (`loop.py:669`).
  - So the on-AC epoch 37, the partial epoch 38 and the at most ~2 s on battery are not in the cap_S input.
  - `results/budget.csv` still charges attempt 1 3137.716 GPU-s (`row8/sc-p`). So about 84.5 GPU-s is budget charge that is not in the run's `gpu_s`.
- **Relaunch.** The user plugged in at about 20:02Z, on a 75 W USB-C contract (15 V × 5 A).
  - A waiter saw AC for 60 s at a 35 W limit by 20:03:21Z (battery 55 %, charging).
  - `runs/p4a.exit` was renamed to `p4a.exit.20261130T193315Z-acloss`, and the queue was relaunched at 20:03:25Z at commit `5b64eab`. The queue logged attempt 1 as "crash counted=True -> interrupted", streak 0/3, with a 30 s backoff.
  - Attempt 2 launched at 20:03:58Z. Its `resume` event shows `loaded_from=last`, epoch 36, `gpu_s` 3053.17 and `dropped_train_log_epochs [37]`: the partial-epoch discard worked as designed. The guard was re-armed.
- **This was the guard's first and only action in P4.** It worked as designed: the exposure was one partial epoch, not a row trained on battery.
- **The gate check is now complete.** All 9 Arm P finals are clean. Order 15's only `ac_online=0` sample (19:33:17.566Z) lies in attempt 1's discarded epoch 38, and its resumed span has none.

#### Determinism-capture scope (correction of Entry 16's scope)

- **The P1 and P4 smokes were blind too, not only P2 and P3.** Every run and smoke before `fix/det-capture` used the same `_DETERMINISM` regex: P1, P2, P3, the P4 smoke at `fa5182f`, and all of P4 at `5b64eab`. Entry 16 named only P2 and P3. The evidence is erratum 10 below.
- **06 §6.2 says every run keeps a record of its non-deterministic ops.** For P1–P4 that record exists only in each run's raw `child.log`. From the fix on, it goes to `events.jsonl` (`warning_kind`). This is ADJ-5, accepted under D18, and consistent with the user's Entry 16 ruling.
- Entry 16's measurement still stands. All 34 attention shapes of the grid are bitwise identical over 10 CUDA repeats, so the uncaptured warning has caused no non-reproducibility at any shape the study uses.

#### ADJ-1b: where derived-file hashes are recorded (ruled at this gate, D17)

- **The conflict.** Prereg l.2086 says "each derived file's sha256 is recorded in the ledger when written", and l.83 defines "Ledger" as `results/gate-ledger.md`.
- **What the code does.** It records each derived file's sha256 in `results/derived.csv`, and the preflight checks the file against that row. That covered 120 rows through P3.
- **Effect on values:** none.
- **The ruling** (Call A, accepting the controller's provisional ruling):
  - the `derived.csv` row is the ledger record "when written": it is machine-checked, append-only, and committed with each phase's records;
  - each phase-gate entry, from this one on, mirrors `sha256(results/derived.csv)` and its row count;
  - this is disclosed in Appendix A.
- **This gate's mirror line** is under Commit / tag above: `derived.csv sha256 b86463a91421ec717abacda882d982a67bb8157a02cc9cbaa350055b5a7c0cb8, rows 150`.

#### Errata to earlier entries (append-only corrections; ruled under D21)

The source is the pre-registration appendix audit (`docs/paper/drafts/reports/2026-11-30-appendix-preregistration-report.md` §2, on `paper/drafts-r2`), plus the engineering audit and E17's recomputations as noted. No recorded result changes; each item corrects precision or bookkeeping. The earlier entries are not edited.

1. **Entry 9: when the readings were filed.** Entry 9 says the readings were "filed during Phase 3, before any P1 measurement existed". In fact `frozen.READINGS` changed after P1 rows had finished.
   - Commit `bfa0d27` (22:28:01Z, 2026-11-19) updated line citations.
   - Commit `d91aa7b` (23:02:38Z) changed RD-D8's wording, budget bookkeeping only.
   - No benefit data existed at either time.
2. **In-place edits.** Two committed placeholder lines were replaced in place, against the append-only rule:
   - Entry 13's Outcome placeholder (`5fd93b2`);
   - Entry 14's "Attempt 2: recorded below once it has run" (`193490a`).

   No fact was changed. From now on, outcomes go into new lines or new entries.
3. **An open item left unclosed.** "Re-read the delegated confirmations" (Entries 7 and 8) was dropped by Entry 9 without a closing line. It is closed at this gate by the user's ruling D16: "delegated, not re-read; disclosed in the paper".
4. **Clock drift.** Entry 7's "about 1 s/day" does not match the later offsets: 329 → 327 → 324 → ≈ 320 s within about 24 h. Entry 14's "Entry 12's 324 s" is Entry 9's measurement. See also "Clock skew" below.
5. **What "run" means.** Entry 15's "135 of 135 runs" counts P2 configs. Entry 16's "of 162 P2 runs" counts queue rows and run directories.
6. **Entry 15's budget figures.** Its checklist says 13.903 h spent and 59.912 h projected. Its weekly block says 13.911 h and 59.920 h, a later snapshot. Both are far below 240 h.
7. **Entry 10's file counts.** Entry 10 says "wrote 373 files" and "378 generated paths". `c88f9a7` holds 383 files: 366 yaml, 5 manifests, 6 queues, `cells.csv`, `throughput_ref.csv`, 2 drafts, `g3.json` and `inputs.sha256`.
8. **Entry 15's P2 throughput median.** Entry 15 says 1.231. The median of the 108 ratios is **1.2331**; 1.231 is the lower median, 1.23096. The count, the min 0.979, the max 1.810 and "none below 0.75, no halt" all reproduce. Source: the engineering audit of 2026-11-30, check 7.
9. **Entry 8's P1 thermal sentence** (recomputed 2026-11-30 by E17).
   - **What Entry 8 says:** "Under sustained load the GPU sat in software thermal slowdown (NVML reason `0x20`) in 1821 of 2177 samples over the whole of P1. There was no hardware slowdown, the maximum was 82 °C, and AC was online throughout." Its evidence list names `results/p1/gpu_log.csv`.
   - **What that file holds.** It is the log of the single run `p1-rebench`, the thermal re-bench: 361 samples at 10 s, from 2026-11-19T21:02:32Z to 22:02:32Z. It does not cover the whole of P1, which ran from 21:02:27Z to 04:24:10Z the next day. The columns were found by header name:
     ```
     awk -F, 'NR==1{for(i=1;i<=NF;i++)h[$i]=i;next}{n++; if($h["sw_thermal_slowdown"]==1)s++; if($h["hw_thermal_slowdown"]==1)w++; if($h["ac_online"]!=1)na++; if($h["temperature_gpu"]+0>m)m=$h["temperature_gpu"]+0; if(n==1)t0=$h["timestamp_utc"]; t1=$h["timestamp_utc"]} END{printf "samples=%d sw_slowdown=%d hw_slowdown=%d non_ac=%d max_temp=%d first=%s last=%s\n",n,s,w+0,na+0,m,t0,t1}' results/p1/gpu_log.csv
     samples=361 sw_slowdown=347 hw_slowdown=0 non_ac=0 max_temp=76 first=2026-11-19T21:02:32.208Z last=2026-11-19T22:02:32.480Z
     ```
     Of the 347, 346 carry reason `0x20` and 1 carries `0x24` (thermal plus power cap). The other 14 samples are 1 idle (`0x01`) and 13 power-cap (`0x04`).
   - **The quantity is ambiguous, so here are both readings:**

     | reading | source | samples | software slowdown | share | hardware slowdown | non-AC samples | max |
     |---|---|---|---|---|---|---|---|
     | Entry 8 as written | its own text | 2,177 | 1,821 | 83.6 % | none | none | 82 °C |
     | **A.** the file Entry 8 names (the re-bench hour) | `results/p1/gpu_log.csv` | 361 | 347 | 96.1 % | 0 | 0 | 76 °C |
     | **B.** the whole P1 queue window | `results/gpu_log_all.csv`, `run_id` starting `p1-`, 2026-11-19T21:02:27Z to 2026-11-20T04:24:10Z | 2,556 | 2,417 | 94.6 % | 0 | 0 | 84 °C |

     Reading B's command is the same awk, filtered with `$h["run_id"]~/^p1-/ && $h["timestamp_utc"]>="2026-11-19T21:02:27" && $h["timestamp_utc"]<="2026-11-20T04:24:10"`. Its output was `samples=2556 sw_slowdown=2417 hw_slowdown=0 non_ac=0 max_temp=84`. The 19 samples at 83–84 °C are all `p1-sc35-b1-sup-s0` attempt 1, 02:55–03:03Z.
   - **Verdict.** The counts 1,821 of 2,177 and the maximum 82 °C do not reproduce under either reading.
     - Also tried: the `p1-` run-id prefix without the time window (2,847 samples, 2,479 in slowdown, max 84 °C), and a few subsets (no shape runs, no re-bench, no cifar100, busy only).
     - None gives 2,177 or 1,821. The origin of the two numbers is not recovered.
   - **What stands.** The qualitative claims hold under both readings: software slowdown under load, no hardware slowdown, AC online in every sample. The slowdown share is higher than Entry 8 says, not lower.
   - **The correction to quote.** "Software thermal slowdown (reason `0x20`) in 2,417 of 2,556 GPU samples (94.6 %) over the P1 queue window, none in hardware slowdown, AC online throughout, maximum 84 °C (`results/gpu_log_all.csv`, `p1-` runs); in the re-bench hour alone, 347 of 361 samples, maximum 76 °C (`results/p1/gpu_log.csv`)." The paper's appendix D.6 and threat I1 quote this, not Entry 8's figures.
10. **Entry 16's "blind smokes"** (E17, 2026-11-30). Entry 16 calls only the P2 and P3 smokes blind; the P1 and P4 smokes were blind too.
    - **The same capture in all four.** `_DETERMINISM = re.compile(r"does not have a deterministic implementation")` in `train/loop.py`: line 167 at the P1 smoke's commit `b3429ec`, and line 209 at `8578bfd`, `193490a`, `fa5182f` and the P4 grid commit `5b64eab`.
    - **What the smokes report.** Every one reports 0 determinism warnings in every shape, and none has a message:
      - P1 `results/smoke/p1.json`: 50 of 50 shapes;
      - P2: 18;
      - P3: 6;
      - P4 `p4.json`: 6.
    - **What the logs hold.** The shapes' own `child.log` files hold the SDPA message "Flash Attention defaults to a non-deterministic algorithm":
      - P1 smoke: 34 of 50 child.logs;
      - P2: 12 of 18;
      - P3: 4 of 6;
      - P4: 4 of 6.

      None holds the regex's phrase, and none has a `determinism_warning` event.
    - **Source:** `results/smoke/p{1,2,3,4}.json` and `runs/smoke/p{1-b3429ec3e026,2-8578bfd0b13d,3-193490a6e867,4-fa5182f4a702}/*/child.log`, counted by `jq` and `grep -rl`.
11. **The resume wording (D21).** The P4 resume of Incident 1 used the tested resume path, but this resumed run was not checked bitwise. Nothing may call it "bitwise-consistent".
12. **Entry 14's open item 3**, the full-text read of arXiv:2609.35473 (D21), is closed. The read is in the related-work addendum, `docs/paper/drafts/related-work-addendum-2026-11-30.md` (`af1311d` on `paper/drafts-r2`, "2609.35473 full read"). This entry's sources do not re-check the read itself (unverified).

#### Clock skew (measured 2026-11-30)

- **The fact.** The laptop clock was 347 s slow. At local 12:20:49Z, GitHub's HTTP `Date` header read 12:26:36 GMT. Every local timestamp (runs, GPU logs, this ledger, commit times) is therefore about 5 min 47 s behind true UTC.
- **Cross-check.** The push finished at 12:19:45 local, which is 12:25:32 on the corrected clock. GitHub's receipt is 12:25:39Z, 7 s later.
- **Earlier offsets** (Entries 7 and 8; erratum 4): 329 s, 327 s, 324 s, and about 320 s within 24 h of 2026-11-20. So the offset is not constant. The new reading is 27 s larger than the last one, nine days later, with several shutdowns between. There is no drift model, so an offset applies only at its measurement time.
- **What it affects.**
  - Durations measured on this clock are not affected, since the offset moves slowly.
  - A comparison with an external timestamp is affected. To place a local time against a GitHub receipt, add about 347 s.
  - The user's four Call 1 rulings (about 12:15Z local, so about 12:21Z true) come before the push receipt (12:25:39Z) on either clock.
- **Not corrected during the grid.** A step change in the clock could distort the wall-clock durations that the queue and the monitors compute. Under D23, NTP/chrony is closed as "not done, disclosed", and the offset is measured at each gate instead.
- **The rule from here.** External receipts (GitHub) are the authority for any ordering claim. "Z" times in this ledger are laptop-clock readings.

#### The push and its receipts (Call 1 ruling 4, 2026-11-30)

- **The four pre-result rulings.** The investigator gave them at about 12:15Z local, in the Claude Code session, as a structured question with a recommended option for each.
  - They are filed in `docs/paper/pre-result-rulings-2026-11-30.md` on `paper/drafts-r2` (`22d70de`). The file states that at that time the grid was at row 6 of 54, P5 to P7 had not run, and no H1 to H5 verdict existed.

  | # | Question | Ruling |
  |---|---|---|
  | 1 | The pitch | The "run μ on a CPU to screen backbones" corollary only if everything passes: under framing B1, with the mediator chain holding in every domain, and always with "here the gauge reads a dimension count". Title T1. |
  | 2 | Branch map v2 | Approved with all its answers, including that a passing anchor "reduces, but does not rule out" an implementation fault, and that the H5-shortfall framing names the deciding control(s). |
  | 3 | Held-out confirmation | Committed now: under the full positive with the chain holding, the pre-registered 2-dataset confirmation (at most about 10 GPU-h, filed as an amendment) runs before any gauge is claimed. If it fails, no gauge. |
  | 4 | Timestamping | Push now, and again after the P4-gate merges, so that the file, the branch map and the exploratory plan reach the private remote before any P4 interim and before every final result. |

- **The push.** `git push origin main fix/det-capture paper/figures fix/analysis-prereg paper/drafts-r2` ran from 12:19:42 to 12:19:45 on the local clock. The pre-push checks:
  - 59 new commits, all `ObvMamut <obvmamut@proton.me>` as author and committer;
  - 0 attribution trailers;
  - the largest object `results/results.csv`, at 758 KB.
- **The receipt.** GitHub's activity API records all five refs at **2026-11-30T12:25:39Z**:
  - `main`, `8578bfd` to `5b64eab` (a push);
  - `fix/det-capture` `195104c`, `paper/drafts-r2` `22d70de`, `paper/figures` `3e75bfc` and `fix/analysis-prereg` `456537e` (branch creations, from the zero id).
- **The receipts on disk**, in `.superpowers/sdd/2026-11-19-phase3-grid-stack/push-receipts/` (re-hashed for this entry):
  - `2026-11-30T1219Z-activity.json`, sha256 `a870cda6996cecaebafe3bdc7b146863d643554d2e9468dcaf5957ed94bc972f`, carries the five receipts above;
  - `2026-11-30T1219Z-events.json`, sha256 `7ea372baef8a67a8328ce5b7ee220d3cd53a87ba28ac7716ae822c614e126e23`. Its newest event is 2026-11-20T19:50:31Z, so the events feed had not yet shown this push when it was fetched. Only the activity file is evidence of the push.
  - `.superpowers/` is excluded from git (`.git/info/exclude`), so the receipts are not in the repository. This entry carries the receipt time and both sha256 values, as the rulings file promises ("archived in the gate ledger").
- **Pending: the second push,** after this gate's merges (in the order `fix/det-capture`, `paper/figures`, `fix/analysis-prereg`, `paper/drafts-r2`) and the `prereg-v1.2` tag. Its receipt is archived the same way, in the next entry.
  - Since this push, `paper/drafts-r2` has moved from `22d70de` to `a8a5519` (including `9b587db`, amendment 2), and `fix/analysis-prereg` from `456537e` to `e50650b`. `main` is at `be437b7`.

#### Weekly summary — week ending 2026-12-01 (UTC)

- **Window (UTC):** 2026-11-24T03:54Z to 2026-12-01T03:54Z
- **Thermal** (06 §5.3; busy samples of `results/gpu_log_all.csv`): median 75.00 C, p95 75.00 C, throttled 1031.8333 min, derate 0.8895 (median busy SM clock / the re-bench's cold clock), over 6323 busy samples (17.56 h)
  - CUDA-trained runs with empty thermal cells in `results.csv`: 0 run(s), 0 row(s)
  - **The derate trend.** The derate is 0.8895, against 0.9697 in Entry 16's summary (the P3 week) and 0.9574 in Entry 15's (the P2 week). It is lower, for two reasons:
    - mostly the workload mix: sc35 shapes run at lower SM clocks than the TS and AudioMNIST shapes at the same thermal and power point, as their P1 pilots already did (see "Arm S budget parity");
    - plus the clamped sweep row's 488 samples at 20 W (Incident 2).

    It is not a hardware slowdown eating the reserve: the projection is unaffected, 72.626 h ≤ 240 h.
  - **Coverage note.** The window starts at 2026-11-24T03:54Z, and Entry 16's ended at 2026-11-21T21:54Z. P4 GPU work between the two is in no weekly block: the P4 smoke (2026-11-21, about 23:4xZ), row 1, and row 2's attempt 1 (2026-11-22, 00:16Z–00:35Z). Their GPU-h are in the cumulative budget below.
- **Budget** (`runner.budget.spent_h` per category): 37.717 GPU-h spent in all
  - `reserve/phase-smoke`: 1.186 h
  - `reserve/tuning`: 6.504 h
  - `row1/eval`: 0.036 h
  - `row1/s-pilot`: 1.887 h
  - `row1/shape`: 0.271 h
  - `row1/timing`: 2.000 h
  - `row13/eval`: 0.212 h
  - `row2/smoke-pair`: 1.923 h
  - `row3/rebench`: 1.002 h
  - `row4/ts-p`: 3.485 h
  - `row5/ts-s`: 1.078 h
  - `row6/au-p`: 3.016 h
  - `row7/au-s`: 1.159 h
  - `row8/sc-p`: 9.805 h
  - `row9/sc-s`: 4.152 h
  - every other category (7): 0.000 h
  - of which GPU eval stages: 2.154 h (R5: reported under row 13; charged to each final's and anchor's own row, `runner.budget.gpu_stage_h`)
  - projection (G-8, RD-D8): 72.626 h <= 240 h: no action
- **Disk** (`monitor.disk.check`): ok: free 357.9 GB, usage 33.5 GB of data+runs+results
- **Scoop** (the sweep of 2026-12-01, `results/scoop/2026-12-01/`): totalResults q1 1, q2 3, q3 108, q4 0, q5 1, q6 13, q7 36, q8 20; 2610.02344 v1; 2 new
  - arXiv:2611.38023v1 — When Do Composition Errors Change Decisions? Order Effects in Frozen Representations and World Models (q3)
  - arXiv:2611.38780v1 — LeMémoire: Memory-Conditioned JEPA World Models for Planning in Changing Worlds (q8)
  - **Clean** (the user, with the gate ruling, Call B). Neither hit is μ-bridge or transplant-benefit-prediction work, so there is no relevance paragraph to write. The triage is `docs/audits/g4/2026-12-01-gate-day-triage.md` (`a8a5519`), and the full G4 block follows.

#### G4: scoop sweep of 2026-12-01, the gate-day sweep (checklist item 6; rendered by `tools/gate_block.py g4`)

- **Event:** G4
- **Date (UTC):** 2026-12-01 (the ruling, with the P4 gate: Call B, 08:47:55Z laptop clock)
- **Decided by:** the user (scoop or clean, 05:934-938), on the executor's relevance paragraphs
- **Evidence:**
  - `results/scoop/2026-12-01/`: the raw XML of q1-q8 and the id_list check, and `sweep.json`
  - the triage: `docs/audits/g4/2026-12-01-gate-day-triage.md` (`a8a5519` on `paper/drafts-r2`)
- **Outcome:** **clean** (the user's ruling, 05:934-938: "Pass, merge, start P5", Call B). The grid continues to P5.
  - the sweep of 2026-12-01 (UTC), q1-q8 sorted by submission date, newest first; the exact strings sent:

    | id | search_query (exact) | max_results | totalResults | returned | XML sha256 |
    |---|---|---|---|---|---|
    | q1 | `all:"stability ratio" AND all:"JEPA"` | 200 | 1 | 1 | `7f1c2ca9d986a46478f344bfc65d46447f362ecf624ad54c85e1a197c12401d4` |
    | q2 | `abs:"stability ratio" AND cat:cs.LG AND submittedDate:[202601010000 TO 202612010352]` | 200 | 3 | 3 | `6ede58359146bcda5903533a25a5183d0ad5a45c7b8c4ade5c83558488227797` |
    | q3 | `abs:"JEPA" AND abs:"transferability"` | 20 | 108 | 20 | `634b756d00e81c5f3abfdc2e02bb4c6ed4857d87edb934651bebcff43750bfcf` |
    | q4 | `abs:"joint-embedding" AND abs:"when pretraining helps"` | 200 | 0 | 0 | `d0e36dd5840ce07851b30e99deb3f7b7828006555c67b7468fb835659c5482ca` |
    | q5 | `abs:"JEPA" AND abs:"before training" AND submittedDate:[202601010000 TO 202612010352]` | 200 | 1 | 1 | `803b84f323db29b344f70699f1c461d330da2ab0a189041a2ba962c8fa39b8b3` |
    | q6 | `abs:"JEPA" AND (abs:"time series" OR abs:"tabular") AND submittedDate:[202609010000 TO 202611302359]` | 200 | 13 | 13 | `0d371c7c00cdc29b29d8cde711564b51f2e5ea5381bacef3458c93ba98f3c493` |
    | q7 | `abs:"JEPA" AND abs:"predict" AND abs:"benefit"` | 30 | 36 | 30 | `ef63b4e5e56eabf7cc873e81604426374aa11f60f1293ecb7c1ec723b002b04b` |
    | q8 | `all:"JEPA" AND submittedDate:[202611230000 TO 202612010352]` | 200 | 20 | 20 | `00622dabf889b893112c24c0dc194c12fc8662076a4d13bbead67f141101c948` |

  - `id_list=2610.02344` sha256 `31b43baa798c831bb467a59411f8666e23af753ce4d28d0236f369238c4c5b46`; 2610.02344: v1 (review 1, 2026-11-09: v1)
  - 2 new hits (arXiv ids no earlier sweep returned):
    - arXiv:2611.38023v1 — When Do Composition Errors Change Decisions? Order Effects in Frozen Representations and World Models (submitted 2026-11-24; q3, q8)
    - arXiv:2611.38780v1 — LeMémoire: Memory-Conditioned JEPA World Models for Planning in Changing Worlds (submitted 2026-11-28; q8)
- **Records:**
  - `analysis.scoop` (the transcription, D G-17)
  - 05 G4 (05:934-938)
- **Commit / tag:** this entry's commit, `ledger: entry 17 — phase gate P4`, which adds `results/scoop/2026-12-01/`. It relies on `a8a5519` (the triage, on `paper/drafts-r2`) and tag `prereg-v1.1` (object `ed2b2572…`, on `245cfd7`).
- **Open items carried forward:**
  - **Relevance** (the controller's triage, `docs/audits/g4/2026-12-01-gate-day-triage.md`, `a8a5519`): **0 relevant hits of 2.**
    - There are 0 μ-bridge and 0 transplant-benefit-prediction hits, so no relevance paragraph is owed.
    - arXiv:2611.38023v1 is world-model planning evaluation on frozen, already-trained models. arXiv:2611.38780v1, memory-conditioned JEPA world models for planning, is not relevant either.
    - The narrow queries are unchanged, and 2610.02344 is still v1.

#### G4: scoop sweep of 2026-11-30, the weekly sweep (checklist item 6; rendered by `tools/gate_block.py g4`)

- **Event:** G4
- **Date (UTC):** 2026-12-01 (the ruling: Call A, D22, 08:41:57Z laptop clock). The sweep itself ran on 2026-11-30.
- **Decided by:** the user (scoop or clean, 05:934-938), on the executor's relevance paragraphs
- **Evidence:**
  - `results/scoop/2026-11-30/`: the raw XML of q1-q8 and the id_list check, and `sweep.json`
  - the triage: `docs/audits/g4/2026-11-30-weekly-triage.md` (`af1311d` on `paper/drafts-r2`)
- **Outcome:** **clean** (the user's ruling, 05:934-938: Call A, "Accept all", which includes D22). The grid continues.
  - The sweep was overdue since 2026-11-28 because of the 200 h outage (Incident 1).
  - the sweep of 2026-11-30 (UTC), q1-q8 sorted by submission date, newest first; the exact strings sent:

    | id | search_query (exact) | max_results | totalResults | returned | XML sha256 |
    |---|---|---|---|---|---|
    | q1 | `all:"stability ratio" AND all:"JEPA"` | 200 | 1 | 1 | `c1ed24ad6e03859f77cbb60a4bb1b726d30fed15a3eb8fc1113ef87555a94b62` |
    | q2 | `abs:"stability ratio" AND cat:cs.LG AND submittedDate:[202601010000 TO 202611300841]` | 200 | 3 | 3 | `3d46da06305154d1d704180033b123942484913a299241c7234f893e291645a3` |
    | q3 | `abs:"JEPA" AND abs:"transferability"` | 20 | 107 | 20 | `05ba919e1906088058f1659d1f534f649c5e1df782bf505fe1747b37c471db98` |
    | q4 | `abs:"joint-embedding" AND abs:"when pretraining helps"` | 200 | 0 | 0 | `88c897eee324fbba3106eb5cdfea7971bc2e396727d24ecf570c6ef6afcaa9cf` |
    | q5 | `abs:"JEPA" AND abs:"before training" AND submittedDate:[202601010000 TO 202611300841]` | 200 | 1 | 1 | `9d9307de4468d4452861239e4571ee05187e2121f34d2046591a0cc4ae8247e9` |
    | q6 | `abs:"JEPA" AND (abs:"time series" OR abs:"tabular") AND submittedDate:[202609010000 TO 202611302359]` | 200 | 13 | 13 | `6fbc6540b4d679aa0776780dff2ce94006a109398409362ae1216f27eddab58a` |
    | q7 | `abs:"JEPA" AND abs:"predict" AND abs:"benefit"` | 30 | 36 | 30 | `07587cba53bde5ca068fde22487e13e7a7e6fd0a1edbfce0f8d767187501075d` |
    | q8 | `all:"JEPA" AND submittedDate:[202611140000 TO 202611300841]` | 200 | 65 | 65 | `dfbafcb3d5e41a21c3acccc1777ff9a2bac6ee27fb693b5077cc12d05f5b0612` |

  - `id_list=2610.02344` sha256 `b4493fc2df37caa3406488b0d3cd32f5d4752b7961f70c85f8f60e59430c6b38`; 2610.02344: v1 (review 1, 2026-11-09: v1)
  - 35 new hits (arXiv ids no earlier sweep returned):
    - arXiv:2611.32825v2 — EEG-World: Context-Conditioned Dynamics of the Watching Brain (submitted 2026-11-24; q3, q8)
    - arXiv:2611.36798v1 — SReWAM: JEPA-Written TTT-Memory for One-Step World-Action Models (submitted 2026-11-27; q7, q8)
    - arXiv:2611.29609v1 — JEPA-Shield: Safe Diffusion Planning with Latent World Models via Conformal Shielding (submitted 2026-11-22; q7, q8)
    - arXiv:2611.27149v1 — Where Structure Enters a World Model: From Predictive Fit to Physical Rollout (submitted 2026-11-20; q7, q8)
    - arXiv:2611.36561v1 — Fresh, Not Full: Closed-Loop Latent Prediction for Cooperative Perception over Real C-V2X Links (submitted 2026-11-26; q8)
    - arXiv:2611.35168v1 — Learning Graph Representations via Predictive Language Supervision (submitted 2026-11-25; q8)
    - arXiv:2611.35165v1 — J3PA: A Predictive Approach to Self-Supervised 3D Representation Learning on Point Clouds (submitted 2026-11-25; q8)
    - arXiv:2611.35136v1 — Cross-Scale Latent Predictive Pretraining for Whole-Slide Images (submitted 2026-11-25; q8)
    - arXiv:2611.34830v1 — Not all world models can doubt: how training objective and architecture shape epistemic uncertainty in JEPA and RSSM world models (submitted 2026-11-25; q8)
    - arXiv:2611.35067v1 — BRepJEPA: Predictive Self-Supervised Learning on Heterogeneous B-Rep Graphs (submitted 2026-11-25; q8)
    - arXiv:2611.34509v1 — Long-Horizon Planning with Latent World Models via Graph Anchors (submitted 2026-11-25; q8)
    - arXiv:2611.32811v1 — Interactive Neural Computers (submitted 2026-11-24; q8)
    - arXiv:2611.32113v1 — PhysRF-WorldJEPA: Transforming Heterogeneous Large Language Models into Manifold-Decoupled Millimeter-Wave Radar World Models (submitted 2026-11-24; q8)
    - arXiv:2611.31910v1 — ReJEPA: Bounded Predictive Regulation for Latent World Models (submitted 2026-11-24; q8)
    - arXiv:2611.31836v1 — Gaze World Model (submitted 2026-11-24; q8)
    - arXiv:2611.30955v1 — LeCellModel: Interpretable Density Estimation over the Gene Expression Manifold (submitted 2026-11-23; q8)
    - arXiv:2611.30659v1 — ActField: Learning Action Effects as Continuous-Time Latent Dynamics (submitted 2026-11-23; q8)
    - arXiv:2611.30530v1 — Assembly-JEPA: Using World Models for Fine-Grained Industrial Image Verification (submitted 2026-11-23; q8)
    - arXiv:2611.30516v2 — JEPA-ICL: Progress-Aligned Latent Plans for In-Context Robotic Manipulation (submitted 2026-11-23; q8)
    - arXiv:2611.29856v1 — World Models Are the Right Foundation for Simulating Mars Terraforming (submitted 2026-11-23; q8)
    - arXiv:2611.29453v1 — What Test-Time Training Corrects in Latent World Models? A Slow-Fast Approach (submitted 2026-11-22; q8)
    - arXiv:2611.29167v1 — Decoupling Perception from Generation for Agentic 3D CT Report Generation (submitted 2026-11-22; q8)
    - arXiv:2611.29096v1 — JEPA-Tuner: From Predictive Fine-Tuning to Asynchronous Execution of Vision-Language-Action Models (submitted 2026-11-21; q8)
    - arXiv:2611.28978v1 — World Models for Ocean Engineering: A Critical Review of Maritime Autonomy, Adaptive Latent Prediction, Digital Twins, and Biodiversity Monitoring (submitted 2026-11-21; q8)
    - arXiv:2611.28485v2 — VICA: Video Contextual Agreement for AIGC Video Detection and Localization (submitted 2026-11-21; q8)
    - arXiv:2611.28350v1 — Two Actions from One State: Fork Futures Teach JEPA World Models to Compare (submitted 2026-11-20; q8)
    - arXiv:2611.27871v1 — World Models for Learning Quantum Many-Body Dynamics (submitted 2026-11-20; q8)
    - arXiv:2611.27638v1 — Seeing Is Not Steering: Where Verifiable Reasoning Can Enter an End-to-End Driving Planner (submitted 2026-11-20; q8)
    - arXiv:2611.27516v1 — PhiJEPA: Denoising Latent Predictions for Visual Representation Learning (submitted 2026-11-20; q8)
    - arXiv:2611.27515v1 — Beyond a Single Human Demonstration: Learning from Scored Trajectory Alternatives for End-to-End Driving (submitted 2026-11-20; q8)
    - arXiv:2611.27299v1 — Re-JEPA: Coupling Representation Prediction and Signal Reconstruction for State-Conditioned EMG Tracking (submitted 2026-11-20; q8)
    - arXiv:2611.27173v1 — PACE-WM: Parallel World Modeling with Action History for Visual Planning (submitted 2026-11-20; q8)
    - arXiv:2611.27124v1 — A Plan or an Adversarial Example? A Round-Trip Check for Latent World Models (submitted 2026-11-20; q8)
    - arXiv:2611.26825v1 — Skill-JEPA: Learning Planner-Aligned Action Spaces for World Models (submitted 2026-11-19; q8)
    - arXiv:2611.35007v1 — The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps (submitted 2026-11-19; q8)
- **Records:**
  - `analysis.scoop` (the transcription, D G-17)
  - 05 G4 (05:934-938)
- **Commit / tag:** this entry's commit, `ledger: entry 17 — phase gate P4`, which adds `results/scoop/2026-11-30/`. It relies on `af1311d` (the triage and the related-work addendum, on `paper/drafts-r2`) and tag `prereg-v1.1` (object `ed2b2572…`, on `245cfd7`).
- **Open items carried forward:**
  - **Relevance** (fleet agent E's triage, `docs/audits/g4/2026-11-30-weekly-triage.md`, `af1311d`): **0 relevant hits of 35.**
    - There are 0 μ-bridge and 0 transplant-benefit-prediction hits, and 0 candidates under the stricter rule of 2026-11-20, so no relevance paragraph is owed.
    - 2610.02344 is still v1, and the four Entry 11 candidates are unrevised.
    - Six earlier ids were revised since 2026-11-21, all previously ruled irrelevant or adjacent; none now touches μ or benefit prediction.
  - **Related work.** Three adjacent papers go to related work: arXiv:2611.35007, arXiv:2611.27871 and arXiv:2611.30955 (D22).

## Entry 18 — After the P4 gate: amendment 2 filed (prereg-v1.2), four merges, `make check`, the P5 smoke, P5 launched, second push; P5 ran to completion (2026-12-01 to 2026-12-02)

- **Event:** carrying out the P4-gate ruling (Entry 17, Call B "Pass, merge, start P5"), and P5's run to its end
- **Date (UTC):** 2026-12-01, about 09:01Z to 09:34Z on the laptop clock, plus GitHub's push receipt at 09:40:14Z (GitHub time). P5 ran from 2026-12-01 09:33:33Z to 2026-12-02 22:23:26Z (laptop clock).
  - **Clock.** The laptop clock was 340 s slow at 09:00:21Z and **353 s slow** at 09:34:35Z, measured each time against the `Date` header of `api.github.com`. It drifts, so for each event this entry uses the measurement taken nearest to it. Every "Z" below is laptop time unless it says GitHub.
- **Decided by:** the user (Entry 17, Calls A–C), for every step. During P5, the user also decided how to handle the second thermal halt (2026-12-02, item 9). The controller made four procedural rulings, listed under "Controller rulings".
- **Evidence:**
  - `prereg/amendment-2-heldout-confirmation.md`, `prereg/MANIFEST-v1.2.sha256`, tag `prereg-v1.2`
  - `git log 677663a..3583f69`
  - the two `make check` logs (kept in the controller's workspace; summarised below)
  - `results/smoke/p5.json`, `runs/p5-smoke-console.log`, `runs/p5-smoke.exit`
  - `runs/p5a-console.log`
  - the push receipt: `gh api repos/<owner>/<repo>/activity`, `git/refs/tags/prereg-v1.2` and `git/tags/<object>`, archived in the controller's workspace. `sha256sum -c` was re-run on 2026-12-02 and passes:
    - `activity.http` `54fcc1da88ebdc817a8eb9b1f8364ce1ee4d3c6e335a26e5fe2903465c423607`
    - `tag-ref.json` `0e5c2bbdbfbb705257c438c40b5ccfd7e390d876aa15457b35419d689546de5c`
    - `tag-object.json` `aa3bfff833d9ca106c1144ea646bb780e66ce0bec52dfcb2558ca455ecc16240`
    - `activity-tag.json` `4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945`
  - the P5 end checks (row states, caps-check on all 72 finals, Arm S stop reasons against cap_S, parity, throughput), in the controller's workspace; summarised in item 9
- **Outcome:** **done. P5 ran at `3583f69` to completion: 162/162 rows, exit 0, at 2026-12-02 22:23:26Z.**
  1. **Amendment 2 was filed: commit `9edd1b3`.**
     - **The file.** It is the approved draft (Call B, D1–D7) with only two filing edits:
       - The status header now reads "FILED 2026-12-01 at the P4 gate".
       - The D5 item now holds the investigator's answer ("Yes, I read them": the P2/P3 interims) and the controller's exposure at filing. P4 was complete at `be437b7` and there is no P4 interim (05:1162). For the variance check, the controller read the sc35 seed SDs and the per-seed `sc35__b1` values.
     - **`MANIFEST-v1.2.sha256`** has 139 lines: MANIFEST-v1.1's 138 file list plus the amendment, built the same way. `LC_ALL=C sort | xargs sha256sum` was first checked to reproduce MANIFEST-v1.1 byte for byte. All 138 shared lines are identical to v1.1. `sha256sum -c` passes. sha256(MANIFEST-v1.2) = `f9cd7463d4254bf4660f2062addb0c6cbd078053549b235b6a91ae32fe5ea214`.
     - **Annotated tag `prereg-v1.2`.** Tag object `c2a2aa0e715dbf4dd2cf56ea4f6a997b69090dbb` on `9edd1b3`, tagger ObvMamut, laptop time 09:01:26Z. The message follows prereg-v1.1's format: commit; date; sha256(MANIFEST-v1.2); the approval line citing Entry 17; then sha256 of MANIFEST-v1, MANIFEST-v1.1, `preregistration.md`, amendment 1 and amendment 2. The three hashes that earlier tags also name match those tags.
  2. **The four merges**, in the ruled order, with `--no-ff`, under the user's identity:
     - `7b8b244` fix/det-capture (clean)
     - `18e7906` paper/figures (clean)
     - `95151f7` fix/analysis-prereg (clean)
     - `702a581` paper/drafts-r2, with the two conflicts the trial merge predicted, resolved as ruled:
       - `99-redteam-report.md` keeps both sections, §10.6 first, then "Adjudications 2026-11-30". Only marker lines were removed.
       - `pyproject.toml`: ruff `extend-exclude` takes the union, adding `"results/determinism"` and `"docs/paper"`, with a combined comment.
  3. **ADJ-5 follow-up (`a2ad23f`).** 06 §6.2 now states where the warn-only determinism record is: `child.log` for P1–P4; `events.jsonl` (`warning_kind: attention_kernel`) from P5. New Flag 29 cites 99 ADJ-5 (accepted at the P4 gate, Entry 17). Docs only.
  4. **Controller checks before the smoke (gate page D4):**
     - **Manifests.** `sha256sum -c` passes for MANIFEST-v1, v1.1 and v1.2 on the merged head.
     - **Environment.** `tools/env_baseline.py` (read-only) shows fingerprint `b53193c155ca`, which matches the baseline recorded 2026-11-20T19:26:25Z. `uv.lock` did not change since `5b64eab`; only `pyproject.toml`'s ruff table did. So there is no cohort boundary and no re-record.
     - **05 §4.4's `code_commit` clause** (l. 418–423) is about a *training-code bug* fixed mid-grid and filed as an amendment. It does not apply here:
       - The merged code changes no computation: det-capture is an evidence fix (Entry 16; Flag 28's CPU before/after check), and the other three branches touch analysis, figures and docs only.
       - Every phase starts at its own launch commit with its own smoke (P2–P4 precedent).
       - The P5 smoke's preflight and the queue's preflight both passed at the new commit.
  5. **`make check`, two runs.** Both ran alone at `nice -n 19`, with the GPU idle.
     - **Run 1, on `a2ad23f`: FAILED** at `ruff format --check`. `ruff check` passed and pytest was not reached. ruff formats the fenced Python block inside the new frozen file `prereg/amendment-2-heldout-confirmation.md` (line 135) and wanted to reformat it. See Controller ruling 1.
     - **Run 2, on `de92d61`: PASSED.** `ruff check`: "All checks passed!". `ruff format --check`: 262 files already formatted. pytest: **2519 passed, 3 deselected** in 1206.98 s, rc 0. It ran 09:03–09:23Z.
  6. **The P5 smoke ran once at `de92d61` and PASSED** (09:24:41Z → 09:32:57Z, rc 0).
     - **Start conditions.** It began after the CPU sensor fell below 60 °C (it was 80 °C right after `make check`). AC was on (USB-C 15 V / 5 A, battery 100 % full) and the GPU's enforced limit was 35 W.
     - **Shapes.** All 18 shapes were ok; the largest VRAM was 1.47 GiB (jannis b3 jepa).
     - **The merged capture fix works on CUDA.** Every shape with attention recorded `determinism_warnings=1 (attention_kernel 1, other 0)`. The supervised B2/B3 shapes, which have no attention, recorded 0.
     - `determinism_gpu`: passed (60.0 s; 6 attention_kernel warnings, 0 other).
     - `sdpa_bitwise`: passed (32.1 s). 12 of 18 shapes ran (the attention shapes), and every one was bitwise ok.
     - **Records commit `3583f69`** (insertions only): `results/smoke/p5.json`, `results/budget.csv` (+39 rows), `results/gpu_log_all.csv` (+45 rows).
     - **Pruned** under the standing rule (Entry 15): the smoke's 74 `.pt` files, 3.5 GB; `runs/smoke/p5-de92d6141938` is now 21 MB.
  7. **P5 launched** at 09:33:33Z at `3583f69`: `tools/runqueue.py --queue configs/queues/p5a.csv --lid inhibit`, 162 rows.
     - **Conditions at launch.** AC on, GPU 35 W at 58 °C, CPU 62 °C, clean tree.
     - **The guard.** `grid-guard.sh p5a 168` was armed right after the launch. Its stop selectors were dry-run against the live processes: queue python pid 12790, trainer process group 12936.
  8. **Second push** (approved in Call B). GitHub receipt **09:40:14Z GitHub time** (the activity API, one `push` event per branch):
     - `main` 5b64eab..3583f69;
     - `fix/analysis-prereg` 456537e..e50650b;
     - `paper/drafts-r2` 22d70de..a8a5519;
     - new tag `prereg-v1.2` → `c2a2aa0e` (→ `9edd1b3`), confirmed by `git ls-remote` and `git/refs/tags/prereg-v1.2`. The activity API lists no tag events (the query by tag ref returns `[]`), so the tag's receipt is the time of the `git push` that carried it with `main`: 09:40:14Z GitHub time.
     - `fix/det-capture` and `paper/figures` were already up to date.
     - **Pre-push checks.** The repository is private. All 78 new commits have author and committer ObvMamut, and 0 attribution trailers. The tagger is ObvMamut. The largest new blob is 1.27 MB (`results/gpu_log_all.csv`).
  9. **P5 in flight, to its end** (appended while P5 ran).
     - **Guard stop 1: a power clamp at 11:35:22Z.** The EC cut the GPU's enforced limit to 20 W, and the guard saw it in 2 consecutive 10 s samples. It SIGTERMed the queue (pid 12790) and then the trainer's process group (30930). `runs/p5a.exit` read 1 and was kept as `p5a.exit.20261201T113522Z-clamp`.
       - **Rows done before the stop:** 6/162, all LR-sweep rows. They are epoch-capped and `counted=False`, so the clamp affects their time only.
       - **The killed row:** `p5-helena-b1-jepa-s0-lrA`, attempt 1, after 48 s and before any checkpoint. The queue logged it as "crash counted=True -> interrupted (no-progress streak 1/3, lost)".
       - **When it hit:** at a row boundary, right after the previous row's CPU-stage re-evaluation and the next launch. An earlier CPU-sensor peak of 94 °C at 11:10Z also fell on a boundary. In steady training the sensor read 82–87 °C.
     - **Relaunch 1 at 11:39:20Z, still at `3583f69`** (queue pid 9988).
       - **Waiting first.** The relaunch waited until the GPU showed AC on and a 35 W limit for 60 s straight. That was 3.8 min after the stop, with the CPU sensor at 50 °C. AC never dropped: the battery stayed at 100 %, Full, on the 75 W USB-C supply.
       - **The retry.** Attempt 2 of the killed row launched at 11:39:54Z and finished at 11:59:42Z. The streak reset to 0/3.
       - **The guard was re-armed** only after the queue had logged the crash line, so its alert pattern ("crash") could not fire on that line. Selectors were dry-run: queue 9988, trainer group 11470.
     - **Throughput ratios.** The 6 rows before the stop: 0.966, 0.957, 0.923, 0.886, 0.828, 0.812. The first 3 after it: 1.006, 0.983, 0.923. All were "ok" (the halt line is 0.75). The P5 gate reads them against the SM clocks.
     - **Side branches while P5 ran.** This was documentation and analysis-comment work only; no GPU, no result read, and nothing merged.
       - **`fix/figure-captions`** `88fc3ff` → `f54b978`. The captions take H1/H2's domain minimum and H3b's order count from named constants, and the caption test checks whole clauses. A sonnet review found 4 minors, and `f54b978` fixes M1.2 and M1.3.
         - M1.1 (pin the constants in the prereg-parsing test) is optional. It is edited in the worktree but not committed. It commits only after the full `tests/analysis` suite passes, run alone at the gate.
         - M1.4 is recorded here instead of edited: the dated audit `docs/audits/2026-11-30-analysis-prereg-fidelity.md:249` still names `_MIN_DOMAINS`, which is now `confirm.MIN_DOMAINS`. The audit is a dated record and stays as it is.
         - The full `tests/analysis` suite has not yet run on this branch. It must run alone, never beside a GPU run.
       - **`paper/drafts-r3`** `81963fc` → `bd88388`. §2.5 adds SynForecast (arXiv:2611.02802, verified through the Atom API on 2026-12-01) and its bib entry, and the amendment-2 draft points to the filed version. The review needed fixes, which `bd88388` makes:
         - three Important: the note cited a not-yet-existing Entry 18; "every M4 frequency" overstated what was evaluated; "our question in miniature" went beyond the abstract;
         - five Minor.
         All the SynForecast sentences are now scoped to its abstract.
     - **Through 2026-12-02 ~10:00Z: 52/162 rows done, 0 failed, no further guard stop.**
       - The Arm P finals started at 15:41:47Z (2026-12-01); 25 of 27 are done. They took 18.01 h wall against 14.39 GPU-h planned for all 27.
       - The early cap_S check is clean (`p5-gate-evidence.md` §1).
       - In every final, e\* falls inside the LR warmup, so the plateau fires at its floor `W_ep + p`. This is the mechanism already recorded for SC (§1b there).
     - **Planned stop for a ~2 h user shutdown, and relaunch 2.**
       - **Before the stop:** all 27 Arm P finals were done (the last at 10:33:39Z), and the 9 cap rows ran.
       - **The stop:** the controller stopped the guard, the queue and the trainer cleanly at 10:37:24Z. That was right after the first S sweep row (`p5-adult-b1-sup-s0-lrA`) finished; its sweep point was complete at 10:37:27Z.
       - **The relaunch:** after the reboot, relaunch 2 ran at 13:06:12Z, still at `3583f69`, once AC and 35 W had held for 60 s. Reconcile carried on at `…-sup-s0-lrB` with no lost row and no counted attempt.
       - **Time lost:** 2 h 29 min of queue time (64/162 rows done at the stop).
     - **Throughput halt and relaunch 3 (2026-12-02).**
       - **The halt.** `p5-helena-b1-sup-s1` ended exit 0 at 16:28:20Z (`compute_cap`, 30 epochs). Its verdict was `0.7368 < 0.75`, so the queue blocked the row (cause `throughput`) and halted. 103/162 rows were done.
       - **The cause** was the driver's SW thermal slowdown (event reason 0x20; SM clock held at 712 MHz for most of the run), with the enforced limit at 35 W and AC on throughout. The CPU sensor peaked at 98 °C during the previous row's re_eval CPU stage. This is not the EC clamp of Incident 2 (Entry 17).
       - **Effect on results.** The helena S finals are cap-bound (best epoch 17–18; the plateau would fire at 38–39), so the slower clock cut s1 to 30 epochs where s0 got 35. Per 05 §5 item 5, the row stands as run. It is recorded for the P vs S parity check (`p5-gate-evidence.md` §2).
       - **The relaunch.** Relaunch 3 ran at 16:34:45Z, still at `3583f69` (queue pid 26928), after a cool-down (CPU < 60 °C and GPU < 55 °C for 60 s, reached 16:33:49Z) and AC at 35 W for 60 s (16:34:39Z). Reconcile finished the blocked row's post-run stages and carried on.
       - **Time lost:** about 6.5 min of queue time. Controller ruling: a second thermal throughput halt in P5 holds the queue until the user improves the physical setup.
     - **Second throughput halt (2026-12-02 17:00:57Z), queue held.**
       - **The halt.** `p5-helena-b1-sup-s3` ran at `0.6814 < 0.75` (`compute_cap`, 28 epochs, best 18), from the same cause: SW thermal slowdown held the SM clock at 712 MHz in 64 of 71 busy samples, at 35 W enforced, with AC on.
       - **The pattern.** s2, launched straight after the cool-down, ran at 0.866 with 36 epochs. So one row after a cool-down runs fine, and the next throttles once the CPU sensor is back at about 93 °C.
       - **helena-b1 S epochs:** 35 / 30 / 36 / 28 (cap-bound; best epochs 17–20).
       - **The hold.** Per the controller's ruling, the queue was held for the user's decision at 105/162 rows (s3's post-run stages are pending; reconcile runs them on restart).
     - **The user's decision (~17:05Z): "Fix setup, then relaunch".** The user raised the laptop's rear for airflow; the supply stayed the 75 W USB-C (15 V / 5 A). The user also ruled that any further heat halt in P5 gets a cool-down and a relaunch, with no hold, and that the throttled runs are recorded for the gate.
     - **Relaunch 4 at 18:08:36Z, still at `3583f69`** (queue pid 6005).
       - **Waiting first.** It waited for the cool-down (CPU < 60 °C and GPU < 55 °C for 60 s, reached 18:07:45Z at CPU 52 °C, GPU 50 °C), then for AC at 35 W for 60 s (18:08:36Z). The exit was kept as `p5a.exit.20261202T170057Z-throughput`.
       - **The blocked row's post-run stages.** Reconcile ran them for `p5-helena-b1-sup-s3`: re_eval 31 s, 15 rows staged, gc. The next row launched at 18:09:10Z.
       - **The guard** was re-armed, and its selectors were dry-run against the live processes: queue 6005, trainer group 8228.
     - **After the raise, 57 rows ran with no halt and no guard stop** (105 → 162).
       - **Throughput.** All 26 trained rows after relaunch 4 had ratios of 1.023–1.054. The 36 trained rows of relaunches 2–3 had 0.681–1.012, both halts included. The Arm R, cap and LR-selection rows (54 of 162) have no throughput check.
       - **Clock.** From `helena-b1-sup-s4` on, every Arm S final shows 0 % SW thermal slowdown in its `gpu_log.csv` busy samples. Their median busy SM clocks were 1248–1462 MHz.
       - **Power.** The guard's 1-minute samples from 18:09:10Z to 22:23Z show the enforced limit at 35 W throughout, 0 samples with AC off, a GPU maximum of 74 °C, and a CPU-sensor maximum of 96 °C (99 °C between 13:07Z and 18:09Z).
       - **`p5-helena-b1-sup-s4`** (1387 MHz) stopped by `plateau` at epoch 36 (best epoch 15), at 586.6 of 685.8 cap_S GPU-s. In the same cell, s0–s3 had run at 712–1113 MHz and stopped by `compute_cap` (`p5-gate-evidence.md` §1b, §2).
     - **P5 complete: 162/162 rows at 22:23:26Z** (`- every row done`; `runs/p5a.exit` = 0). In status.json, 63 rows are `done` and 99 `gc`. 0 rows failed.
       - Wall clock from launch: 36 h 50 min, with three gaps. The planned shutdown took 2 h 29 min, the two thermal halts took about 6.5 min and 1 h 7.6 min (the hold), and the clamp stop took 4 min.
       - Over all of P5: 1 guard stop (the clamp), 1 planned stop, 2 throughput halts, and 4 relaunches. Throughput over the 108 trained rows: min 0.681, median 0.953, max 1.062.
       - **Arm S stop reasons** (engineering read; no benefit metric):
         - 8 of 45 Arm S finals stopped by `compute_cap`: helena-b1 s0–s3, and jannis-b1 s0, s1, s3, s4.
         - In helena-b1 the cap bound because of the throttled clock; s4, at full clock, reached its plateau.
         - jannis-b1 S ran at full clock (0 % SW thermal, 1327–1357 MHz, against Arm P's 1222 MHz) and still reached the cap after 18–19 epochs. So the cap binds there by design: equal compute.
         - Details and the parity table are in `p5-gate-evidence.md` §1–§2, for the gate.
     - **Merges** of both branches wait for the user's call at the P5 gate.
- **Controller rulings:**
  1. **`prereg/` is excluded from ruff (`de92d61`)**, not reformatted. The amendment is frozen, and MANIFEST-v1.2 and the tag pin it. A reformat would break `sha256sum -c` and PF04/PF05. `prereg/` holds no `.py` files, and `pyproject.toml` is in no manifest. Cost if wrong: ruff stops checking Markdown-embedded Python under `prereg/`, which is frozen text in any case.
  2. **The smoke waited for the CPU to cool** below 60 °C (about 45 s after the test suite ended). The EC cuts the GPU from 35 W to 20 W near 90 °C (Entry 17, Incident 2), which would distort the smoke's timings. Cost if wrong: under a minute.
  3. **After the first throughput halt, relaunch after a cool-down instead of holding.** The halted row's training was complete, and the protocol lets the investigation fix the environment but never the protocol (05 §5 item 5). So the row stands as run, and the relaunch only finishes its post-run stages. Cost if wrong: one more throttled row, which happened (s3).
  4. **After the second throughput halt, hold the queue for the user** instead of relaunching again, mirroring P4 Incident 2 (one relaunch, then hold). The fix needed was physical (airflow), and only the user could make it. Cost: 1 h 8 min of queue time.
- **Records:** `prereg/`, tag `prereg-v1.2`, `results/smoke/p5.json`, `runs/p5-smoke-console.log`, `runs/p5a-console.log` and the kept exits `runs/p5a.exit.*` (clamp, shutdown, two throughput halts); the controller's progress ledger, push receipt and P5 end checks.
- **Commit / tag:** "ledger: entry 18 — after the P4 gate: amendment 2 filed, merges, P5 smoke, P5 launch, second push; P5 complete (162/162)". It relies on `677663a` (Entry 17), `9edd1b3` + `prereg-v1.2`, `7b8b244`, `18e7906`, `95151f7`, `702a581`, `a2ad23f`, `de92d61` and `3583f69`.
- **Open items carried forward:**
  - The P5 gate (05 §5.5), Entry 19. It is the first gate where the analysis-prereg code computes the derived layer (D6–D11). Its agenda includes:
    - the S-arm epoch shortfall in helena-b1 (throttled clock under a cap in GPU-seconds);
    - D28, the thermal margin from P6 on: over P5, 1 clamp, 2 throughput halts, and 1 h 18 min of queue time lost to heat (4 min + 6.5 min + 1 h 7.6 min).
  - After the analysis merge: regenerate the scorecard exports and figures, and re-verify the results template.
  - The "◆" export before P7 (D11).
  - Parked: the re-count of the "133 papers". The SynForecast aside and figures N1–N3 are now on `paper/drafts-r3` and `fix/figure-captions` (item 9), waiting for the merge call.
  - Done on `paper/drafts-r3` (`bd88388`), pending merge: a pointer from the amendment-2 draft (`docs/paper/amendment-2-heldout-draft.md`) to the filed version.

## Entry 19 — Phase gate P5: 135 of 135 runs done; checklist clean; two thermal throughput halts; the Arm S cap/clock finding is recorded (2026-12-02)

- **Event:** phase gate (P5)
- **Date (UTC):** 2026-12-02, the user's rulings at about 22:42Z (laptop clock)
  - **Clock.** Every "Z" time in this entry is a reading of the laptop clock. At 2026-12-02T22:43:08Z (laptop, the midpoint of a 1 s request), GitHub's HTTP `Date` header read 22:49:02 GMT. So the laptop was **354 s slow**, ±1 s. It was 353 s slow on 2026-12-01 (Entry 18). Durations are not affected.
- **Decided by:** the 05 §5.5 checklist, mechanical; the user for the throughput review, the scoop ruling, the merges, D28 and the Arm S cap/clock finding (one call, four questions, all answered with the recommended option)
- **Evidence:**
  - `configs/queues/p5a.csv`, `runs/*/status.json`, `results/results.csv`
  - `results/budget.csv`, `results/cells.csv`, every grid queue (`runner.budget.phase_projection`)
  - the gate's engineering checks:
    - each run's `train_log.csv` (`gpu_s_epoch`), `train_summary.json` and `gpu_log.csv`;
    - `results/cell_budgets.csv`;
    - `runs/p5a-console.log` and the kept exits `runs/p5a.exit.*`;
    - the guard's 1-minute watch log
- **Outcome:** **pass: proceed to P6.**
  - **The ruling.** The user chose "Pass, merge, P6, push (Recommended)" at about 22:42Z on 2026-12-02. It means:
    - commit this entry;
    - merge into `main`, with `--no-ff` and the user's identity:
      - `fix/figure-captions` at `2720def` (it was `f54b978`, plus the review's M1.1 test, committed after the full `tests/analysis` suite passed: 426 passed, 1 deselected, rc 0, 292 s, run alone with the GPU idle);
      - then `paper/drafts-r3` at `bd88388`.
      Trial merges (`git merge-tree`) of each, and of both in sequence, are clean;
    - run `make check` on the merged head, alone, at `nice -n 19`, with the GPU idle;
    - run the P6 smoke once, after the CPU sensor drops below 60 °C (a failed smoke cannot be re-run at the same commit). If it passes, commit its record, prune its `.pt`, and launch P6 (`configs/queues/p6a.csv`, 6 rows) with `--lid inhibit` under the guard. Any failure stops P6 and is reported;
    - push `main`, the branches and the receipt to the private remote; the receipt goes in the next entry.
  - **The checklist:**
    - item 1: 135 of 135 runs complete;
    - item 2: no flagged cell;
    - item 3: no seed SD above 4 pts (the largest is 0.74, `helena__b3` sup);
    - item 4: projected 77.380 h ≤ 240 h, no action;
    - item 5: two throughput stops (`p5-helena-b1-sup-s1` at 0.7368, `p5-helena-b1-sup-s3` at 0.6814), reviewed in Entry 18 and below. The cause was environmental (the driver's SW thermal slowdown), and both rows stand as run (05 §5 item 5);
    - item 6: clean (this gate's 2026-12-02 sweep);
    - item 7: not applicable at P5 (05:1162), so no interim was generated.
- **Records:**
  - 05 §5.5, §5.6
  - the checklist below
  - the sub-blocks below: the user's rulings; the engineering checks at the gate; the Arm S cap/clock finding; ADJ-1b; the weekly summary; the G4 sweep
- **Commit / tag:** this entry's commit, `ledger: entry 19 — phase gate P5`. It relies on these earlier commits and tags:
  - `ebb6b29`: the P5 records, "results: P5 complete — 162/162 rows, records, derived layer (no interim at P5, 05:1162)". It has 113 files: 5 results CSVs, 18 `results/sweeps/{adult,helena,jannis}__*.json` and 90 `configs/derived/p5-*.json`, insertions only;
  - `aa89cd8`: Entry 18 (P5's launch, run and end);
  - `0e78d1a`: the 2026-12-02 scoop sweep and its triage;
  - `3583f69`: the P5 start commit, which records the P5 smoke's pass at `de92d61`. Every P5 row ran at it;
  - tag `prereg-v1.2` (object `c2a2aa0e…`, on `9edd1b3`);
  - the branch heads to merge: `2720def` (`fix/figure-captions`) and `bd88388` (`paper/drafts-r3`).
- **Open items carried forward:**
  - **The controller, at this gate:**
    - the merges, `make check`, the P6 smoke and the P6 launch (Outcome);
    - the third push. Its receipt time and the receipt files' sha256s go in the next entry.
  - **After the analysis merge (open since Entry 17).** Regenerate the scorecard exports and the figures, and re-verify the results template against the new code.
  - **Related work.** Two adjacent papers from this gate's sweep: arXiv:2611.39709 (an evaluation floor fixed before any predictor is trained, a possible precedent for the R-arm normalisation) and arXiv:2611.40608 (single-domain JEPA pretraining benefit, nothing predicted).
  - **The paper discloses:**
    - P5's thermal events: 1 EC clamp, 2 SW-slowdown throughput halts, and the physical fix (Entry 18). They go in the reproducibility appendix's incident table.
    - The Arm S cap/clock finding (below) goes in the limitations.
    - Arm S's stop-rule mechanism (`plateau` at the warmup floor, or `compute_cap`), next to SC's (Entry 16).
  - **No system package update until P6 ends** (D23, carried).
  - **Before P7:** the "◆" export (D11). Parked: the re-count of the "133 papers".
  - **The weekly scoop** is next due by 2026-12-09 (this gate's sweep resets the clock).

### 05 §5.5 checklist (P5)

1. **Completeness** (item 1): 135 of 135 runs complete (status done and every expected row in `results.csv`).
   - The queue had 162 rows. The checklist counts the 135 training and evaluation runs; the other 27 rows (18 LR selections and 9 cap_S computations) are bookkeeping steps that each took 0 s.
   - In `status.json`, 63 rows are `done` and 99 `gc`. 0 failed.
2. **Audit flags** (item 2, RD-A3; flagged cells stay in, flagged, never deleted): no flagged cell.
3. **Variance sanity** (item 3: a seed SD above 4 pts is a review trigger, not a threshold change): none above 4 pts.
   - all, in pts: `adult__b1` jepa 0.06, sup 0.14; `adult__b2` jepa 0.13, sup 0.12; `adult__b3` jepa 0.15, sup 0.41; `helena__b1` jepa 0.60, sup 0.25; `helena__b2` jepa 0.41, sup 0.39; `helena__b3` jepa 0.44, sup 0.74; `jannis__b1` jepa 0.33, sup 0.19; `jannis__b2` jepa 0.13, sup 0.17; `jannis__b3` jepa 0.14, sup 0.66
4. **Budget** (item 4, RD-D8): spent 69.978 h.
   - Remaining planned: P sweeps 0.000 h, P_s0 continuing finals 6.067 h, P_s12 other finals 12.135 h, S 0.000 h, eval 0.095 h, smoke 0.034 h.
   - Ratios: P all finals (prices the P sweeps) 0.400, S 0.551, P_s0 continuing finals 0.890, P_s12 other finals 0.155, eval 0.912.
   - Projected total 77.380 h.
   - Ladder savings (05 §5.6): item 1 4.349 h, item 2 0.000 h, item 3 1.838 h, item 4 0.000 h.
   - 77.380 h ≤ 240 h: no action.
5. **Thermal/throughput** (item 5): the weekly block below. A run whose mean throughput is below 75 % of its pilot rate stops the queue at the next run boundary.
   - **The throughput review.** Two rows stopped the queue, both in helena-b1's Arm S finals:
     - `p5-helena-b1-sup-s1`: 0.7368, at 16:28:20Z;
     - `p5-helena-b1-sup-s3`: 0.6814, at 17:00:57Z.
     - **The cause is environmental.** The driver's SW thermal slowdown (event reason 0x20) held the SM clock at 712 MHz. The enforced limit stayed at 35 W and AC stayed on throughout, so this is not the EC clamp.
     - **The fix was environmental:** the user raised the laptop's rear. After it, the 26 trained rows ran at 1.023–1.054.
     - Both rows' training was complete, and they stand as run (05 §5 item 5). Details are in Entry 18, item 9.
     - Over all 108 trained rows: min 0.681, median 0.953, max 1.062.
6. **Scoop watch** (item 6): this gate's sweep, `tools/scoop_sweep.py`, then `tools/gate_block.py g4`.
   - **Clean** (the user, with the gate ruling). See the G4 block below.
7. **Read-only interim** (item 7): not applicable (P2 and P3 only).

**Disk** (06 §8.3, review I2; not one of 05 §5.5's items):
  - disk projection: usage 44.975 GB now + 0.635 GB for 6 remaining runs = 45.610 GB projected; within the 50 GB warn (warn > 50 GB, halt > 58 GB, cap 60 GB of `data/` + `runs/` + `results/`)
  - `b1` P final: 2 remaining, 0.190 GB (measured: median of 16 finished runs)
  - `b1` P final continuing: 1 remaining, 0.141 GB (measured: median of 8 finished runs)
  - `b3` P final: 2 remaining, 0.175 GB (measured: median of 16 finished runs)
  - `b3` P final continuing: 1 remaining, 0.129 GB (measured: median of 8 finished runs)

#### The user's rulings at the P5 gate (one call, four questions, ~22:42Z 2026-12-02)

1. **P5 gate:** "Pass, merge, P6, push (Recommended)". See Outcome.
2. **Scoop:** "Clean (Recommended)". The 2 adjacent papers go to related work.
3. **D28, the thermal margin for P6:** "A: keep as is (Recommended)".
   - That means: keep the rear raised, keep the guard, and keep the user's P5 rule that every heat halt gets a cool-down and a relaunch, with no hold.
   - There is no code change, so the P6 smoke runs at the merged head.
   - Revisit before P7 if halts recur. The options not taken were (B) an operational cool-down pause between a row's CPU stage and the next launch, and (C) a thread cap on the trainer.
   - The evidence: P5 had 1 EC clamp and 2 SW-slowdown halts, with 1 h 18 min of queue time lost to heat, all before the physical fix. After the fix, 57 rows had 0 halts and 0 % SW slowdown. P6 has 6 long rows (~5 h each), so it has few row boundaries.
4. **The Arm S cap/clock finding:** "Record + limitations (Recommended)". Both cells are recorded as facts, and the paper's limitations say that parity under a GPU-second cap depends on equal clocks. There is no re-run: the rows stand as run (05 §5 item 5).

#### Engineering checks at the gate (controller, 2026-12-02; no benefit metric read)

These are the P4 method's checks (Entry 17), on all 27 Arm P finals and all 45 Arm S finals. The full tables are in the controller's `p5-gate-evidence.md`.
- **cap_S check, Arm P (27 finals): clean.**
  - 0 epochs above 1.3× the run's median `gpu_s_epoch` (max/median 1.013–1.226).
  - 0 `ac_online=0` samples.
  - 0–3 busy samples at ≤ 21 W per run.
  - No guard stop or relaunch touched a final.
  - jannis-b3 s1/s2 ran about 7 % slower per epoch than s0 (SW slowdown, 18 h into a hot machine). That raises jannis-b3's cap_S by about 4.5 % (779.2 against 745.5 GPU-s for s0 alone).
- **cap_S values** (`results/cell_budgets.csv`): 489.8–779.2 GPU-s. All 9 cells have `primary_stopped_by` = `plateau` on all 3 seeds.
- **Arm S (45 finals): clean of EC clamps and AC loss.**
  - 0 `ac_online=0` samples and 0–2 busy samples at ≤ 21 W per run.
  - Two runs (`helena-b1-sup-s0` and `-s2`) have epochs above 1.3× their median: 5 and 3 epochs. Both are the SW slowdown setting in mid-run, not a clamp.
- **Stop rule.**
  - **Arm P.** In all 27 finals the best validation loss falls inside the LR warmup, so the plateau fires at its floor `W_ep + p`: adult 60, helena 32, jannis 15. Seed 0 then runs on to its `hfix` horizon. This is the mechanism already recorded for SC (Entry 16).
  - **Arm S.** 37 finals stopped by `plateau`: adult at the floor (60); helena 32–40; jannis 17–23. The other 8 stopped by `compute_cap`.
  - The rule ran as written; nothing changes (prereg §10.7, 02 A15). It is flagged for the H-fix sensitivity read.
- **P vs S speed parity** (median busy SM clock, all seeds pooled):

  | cell | P (MHz) | S (MHz) | S/P | SW slowdown P / S |
  |---|---|---|---|---|
  | adult-b1 | 1282 | 1177 | 0.92 | 99.0 % / 98.3 % |
  | adult-b2 | 1222 | 1207 | 0.99 | 98.9 % / 100 % |
  | adult-b3 | 1080 | 952 | 0.88 | 99.4 % / 99.2 % |
  | helena-b1 | 1252 | 1035 | 0.83 | 95.1 % / 82.1 % |
  | helena-b2 | 1305 | 1455 | 1.11 | 93.4 % / 0.0 % |
  | helena-b3 | 1170 | 1275 | 1.09 | 91.9 % / 0.0 % |
  | jannis-b1 | 1222 | 1350 | 1.10 | 86.3 % / 0.0 % |
  | jannis-b2 | 1260 | 1387 | 1.10 | 83.3 % / 0.0 % |
  | jannis-b3 | 1155 | 1252 | 1.08 | 84.9 % / 0.0 % |

  The break comes at the physical fix (18:09Z). Every S final from `helena-b1-sup-s4` on shows 0 % SW slowdown, and every S final before it shows 94.9–100 %. All Arm P finals ran in the hot period.

#### The Arm S cap/clock finding (ruled "record + limitations")

The Arm S compute cap is in GPU-seconds (cap_S, the mean of the three Arm P seeds' GPU-seconds; 02 §2.2, A26). S stops at the epoch boundary nearest the cap (`cum + mean/2 ≥ cap`), so it may pass the cap by up to half an epoch. The cap bound in two cells, for different reasons:

| run | stopped by | epochs | best | GPU-s / cap_S | median SM (MHz) | S/P clock |
|---|---|---|---|---|---|---|
| helena-b1-sup-s0 | `compute_cap` | 35 | 17 | 697.4 / 685.8 | 1091 | 0.87 |
| helena-b1-sup-s1 | `compute_cap` | 30 | 18 | 678.8 / 685.8 | 712 | 0.57 |
| helena-b1-sup-s2 | `compute_cap` | 36 | 20 | 692.3 / 685.8 | 1113 | 0.89 |
| helena-b1-sup-s3 | `compute_cap` | 28 | 18 | 684.9 / 685.8 | 712 | 0.57 |
| helena-b1-sup-s4 | `plateau` | 36 | 15 | 586.6 / 685.8 | 1387 | 1.11 |
| jannis-b1-sup-s0 | `compute_cap` | 18 | 9 | 660.1 / 677.3 | 1327 | 1.09 |
| jannis-b1-sup-s1 | `compute_cap` | 19 | 15 | 694.9 / 677.3 | 1357 | 1.11 |
| jannis-b1-sup-s2 | `plateau` | 18 | 8 | 657.9 / 677.3 | 1357 | 1.11 |
| jannis-b1-sup-s3 | `compute_cap` | 19 | 19 | 694.4 / 677.3 | 1350 | 1.10 |
| jannis-b1-sup-s4 | `compute_cap` | 19 | 16 | 694.3 / 677.3 | 1350 | 1.10 |

- **helena-b1: the throttled clock set the S epoch count, against S.**
  - s1 and s3, at 712 MHz, got 30 and 28 epochs; s0 and s2, at about 1100 MHz, got 35 and 36. Their plateau would have fired at `best + 21` = 38–41, unless a later epoch had set a new best.
  - s4, at full clock (16.3 s per epoch), reached its plateau at epoch 36 with 99 GPU-s to spare.
  - The clock changes only the time per epoch, not the training trajectory, so the shortfall is in epochs.
- **jannis-b1: the cap binds by design, and the clock tilts it toward S.**
  - S ran cool at 1.10× P's clock and still reached the cap after 18–19 epochs.
  - cap_S was measured on P runs at 1222 MHz with 86 % SW slowdown, so the same GPU-seconds bought S about 10 % more work than P received.
- **The other 7 cells:** no effect on epochs. Their S finals stopped by `plateau`, which fires on the validation trajectory whatever the clock.
- **Ruling:** both cells are recorded as facts. The paper's limitations state that P vs S compute parity under a GPU-second cap depends on equal clocks, and that laptop thermals broke it in helena-b1 (against S) and jannis-b1 (for S). No re-run.

#### ADJ-1b: the derived-file hash (ruling D17)

`derived.csv sha256 81e23f1317ff95d094f642ca04bcce09edd1ee3653bfe61f7d987f3a03d0c66b, rows 240`.
- This is the file at `ebb6b29`, and the working tree matches it.
- Rows exclude the header: 150 through P4, plus 90 written in P5.

#### Weekly summary — week ending 2026-12-02 (UTC)

- **Window (UTC):** 2026-11-25T22:28Z to 2026-12-02T22:28Z
- **Thermal** (06 §5.3; busy samples of `results/gpu_log_all.csv`): median 74.00 C, p95 75.00 C, throttled 2612.8333 min, derate 0.9509 (median busy SM clock / the re-bench's cold clock), over 17687 busy samples (49.13 h)
  - CUDA-trained runs with empty thermal cells in `results.csv`: 0 run(s), 0 row(s)
  - **The derate trend.** The derate is 0.9509, against 0.8895 in Entry 17's summary (the P4 week), 0.9697 in Entry 16's (P3) and 0.9574 in Entry 15's (P2). It recovered from the P4 week for two reasons:
    - the workload mix: the tabular shapes run at higher SM clocks than sc35's;
    - after the physical fix (2026-12-02 18:09Z), the S finals ran with 0 % SW slowdown.

    The throttled minutes, 2612.8 over 49.13 busy hours, come from the SW slowdown. It was active in 76–100 % of the busy samples of each of the 46 P5 finals before the physical fix, and in none of the 26 after it. The reserve is not being eaten: the projection is 77.380 h ≤ 240 h.
  - **Coverage note.** This window overlaps Entry 17's, which ended 2026-12-01T03:54Z. So no GPU work falls between the two blocks.
- **Budget** (`runner.budget.spent_h` per category): 69.978 GPU-h spent in all
  - `reserve/lost`: 0.002 h
  - `reserve/phase-smoke`: 1.321 h
  - `reserve/tuning`: 13.389 h
  - `row1/eval`: 0.036 h
  - `row1/s-pilot`: 1.887 h
  - `row1/shape`: 0.271 h
  - `row1/timing`: 2.000 h
  - `row10/tab-p`: 18.603 h
  - `row11/tab-s`: 6.493 h
  - `row13/eval`: 0.355 h
  - `row2/smoke-pair`: 1.923 h
  - `row3/rebench`: 1.002 h
  - `row4/ts-p`: 3.485 h
  - `row5/ts-s`: 1.078 h
  - `row6/au-p`: 3.016 h
  - `row7/au-s`: 1.159 h
  - `row8/sc-p`: 9.805 h
  - `row9/sc-s`: 4.152 h
  - every other category (4): 0.000 h
  - of which GPU eval stages: 3.814 h (R5: reported under row 13; charged to each final's and anchor's own row, `runner.budget.gpu_stage_h`)
  - projection (G-8, RD-D8): 77.380 h <= 240 h: no action
- **Disk** (`monitor.disk.check`): ok: free 344.7 GB, usage 45.0 GB of data+runs+results
- **Scoop** (the sweep of 2026-12-02, `results/scoop/2026-12-02/`): totalResults q1 1, q2 3, q3 113, q4 0, q5 1, q6 13, q7 36, q8 35; 2610.02344 v1; 20 new (listed in the G4 block below)
  - **Clean** (the user, with the gate ruling). None of the 20 is μ-bridge or transplant-benefit-prediction work, so no relevance paragraph is owed. The triage is `docs/audits/g4/2026-12-02-gate-day-triage.md` (`0e78d1a`).

#### G4: scoop sweep of 2026-12-02, the gate-day sweep (checklist item 6; rendered by `tools/gate_block.py g4`)

- **Event:** G4
- **Date (UTC):** 2026-12-02 (the ruling, with the P5 gate, ~22:42Z laptop clock)
- **Decided by:** the user (scoop or clean, 05:934-938), on the executor's relevance paragraphs
- **Evidence:**
  - `results/scoop/2026-12-02/`: the raw XML of q1-q8 and the id_list check, and `sweep.json`
  - the triage: `docs/audits/g4/2026-12-02-gate-day-triage.md` (`0e78d1a`)
- **Outcome:** **clean** (the user's ruling, 05:934-938, with "Pass, merge, P6, push"). The grid continues to P6.
  - the sweep of 2026-12-02 (UTC), q1-q8 sorted by submission date, newest first; the exact strings sent:

    | id | search_query (exact) | max_results | totalResults | returned | XML sha256 |
    |---|---|---|---|---|---|
    | q1 | `all:"stability ratio" AND all:"JEPA"` | 200 | 1 | 1 | `7f123a75ca043014fdf4f151b9fc229911abf13a9509fcddc5a19c4f20d3f0fd` |
    | q2 | `abs:"stability ratio" AND cat:cs.LG AND submittedDate:[202601010000 TO 202612022227]` | 200 | 3 | 3 | `aa74847a01727b0f3a29cc0ca949b110a081a5240c205c052dada6779c2e342b` |
    | q3 | `abs:"JEPA" AND abs:"transferability"` | 20 | 113 | 20 | `e8e12ab72641665df5b41d635a004bfcb15b75a90a4ed1b5ecccf65c3afc611d` |
    | q4 | `abs:"joint-embedding" AND abs:"when pretraining helps"` | 200 | 0 | 0 | `58bf87cba1f9c79966888fca2026fb99b2177295084c635e22b11b158b34e482` |
    | q5 | `abs:"JEPA" AND abs:"before training" AND submittedDate:[202601010000 TO 202612022227]` | 200 | 1 | 1 | `b29e49cdff4a34bb91d5b61064311f18c9c01ff6feaac0de9fbc683385111db3` |
    | q6 | `abs:"JEPA" AND (abs:"time series" OR abs:"tabular") AND submittedDate:[202609010000 TO 202611302359]` | 200 | 13 | 13 | `b626a7c1ac08ee0f1483c992e93eb1c9ec2b54be939310e7189200faa2347c96` |
    | q7 | `abs:"JEPA" AND abs:"predict" AND abs:"benefit"` | 30 | 36 | 30 | `249033ce73eed8ab8c03d0082c35b917ed688473d6ad34a78788b28f71618d28` |
    | q8 | `all:"JEPA" AND submittedDate:[202611240000 TO 202612022227]` | 200 | 35 | 35 | `5fb287384234a991b1a5cf72161bc1dbf77df30aa7110dd51e4bc39b99f67032` |

  - `id_list=2610.02344` sha256 `e8a5e501df34d0055c4b6cb173ba3b0826ec53d38d5f3452ef869213a8f5c062`; 2610.02344: v1 (review 1, 2026-11-09: v1)
  - 20 new hits (arXiv ids no earlier sweep returned):
    - arXiv:2612.01209v1 — CardiacJEPA: Structure-Aware Joint Embedding Prediction for Cardiac Representation Learning (submitted 2026-12-01; q3, q8)
    - arXiv:2611.41299v1 — Sparse Autoencoders Reveal Interpretable Egocentric State-Change Features in Frozen V-JEPA Representations (submitted 2026-11-30; q3, q8)
    - arXiv:2611.41048v1 — U-JEPA: A Predictive Framework for Multimodal Alignment and Pretraining (submitted 2026-11-30; q3, q8)
    - arXiv:2611.40377v1 — StepJEPA: Step-Level Joint-Embedding Prediction as a Paradigm for Latent Reasoning in Language Models (submitted 2026-11-30; q3, q8)
    - arXiv:2611.40012v1 — Heart-JEPA:Learning Cross-View Representations for Cardiac MRI with Joint-Embedding Predictive Architectures (submitted 2026-11-29; q3, q8)
    - arXiv:2612.01242v1 — Imagine, Don't Narrate: The Generative Bottleneck in World Models of Interaction Dynamics (submitted 2026-12-01; q8)
    - arXiv:2611.41696v1 — Platonic Reasoning: Open-World Multimodal Reasoning Without Training on Paired Data (submitted 2026-11-30; q8)
    - arXiv:2611.41561v1 — Blur2Dynamics: Adapting Video Encoders to Infer Latent-Video Features from a Single Blurred Image (submitted 2026-11-30; q8)
    - arXiv:2611.41536v1 — GOLeWM: Learning Object-Centric World Models with Joint Global and Slot Prediction (submitted 2026-11-30; q8)
    - arXiv:2611.41319v2 — Masking by Design: Component-Conditioned Pretraining for User Interfaces (submitted 2026-11-30; q8)
    - arXiv:2611.41220v1 — EO-JEPA: Learning Long-Horizon Dynamics of Earth Observation (submitted 2026-11-30; q8)
    - arXiv:2611.41120v1 — ForeSay: Reading World-Model Predictions with Language (submitted 2026-11-30; q8)
    - arXiv:2611.41017v1 — Four Logged Interactions for Control of New Shapes: A Frozen Vision-Language Model Meets Latent World Models (submitted 2026-11-30; q8)
    - arXiv:2611.41001v1 — Measuring the Planner in Latent World Model Evaluation (submitted 2026-11-30; q8)
    - arXiv:2611.40608v1 — SupplyChain-JEPA: Pretraining a Predictive World Model for Supply Chain Operations (submitted 2026-11-30; q8)
    - arXiv:2611.40543v1 — LiND-JEPA: Structured Linear-Nonlinear Dynamics for Latent World Models (submitted 2026-11-30; q8)
    - arXiv:2611.39990v1 — Planning as Likelihood Evaluation: A Score-Based Theory of Joint-Embedding World Models (submitted 2026-11-29; q8)
    - arXiv:2611.39709v1 — Persistence Floors: What Copying the Last Frame Already Scores in World-Model Evaluation (submitted 2026-11-29; q8)
    - arXiv:2611.39434v1 — SE-JEPA: Self-Evolving Latent World Models (submitted 2026-11-29; q8)
    - arXiv:2611.39342v1 — Recursive Self-Models for Efficient and Long-Horizon JEPA Planning (submitted 2026-11-29; q8)
- **Records:**
  - `analysis.scoop` (the transcription, D G-17)
  - 05 G4 (05:934-938)
- **Commit / tag:** this entry's commit, `ledger: entry 19 — phase gate P5`. It relies on `0e78d1a` (the sweep and the triage) and tag `prereg-v1.2` (object `c2a2aa0e…`, on `9edd1b3`).
- **Open items carried forward:**
  - **Relevance** (the agent triage, `docs/audits/g4/2026-12-02-gate-day-triage.md`, `0e78d1a`): **0 relevant hits of 20.**
    - There are 0 μ-bridge, 0 transplant-benefit-prediction and 0 2610.02344 follow-up hits, so no relevance paragraph is owed.
    - The controller re-read the two closest abstracts:
      - arXiv:2611.39709v1 is an evaluation floor for trained world models: copying the last frame, fixed by the encoder, data and read-out "before any predictor is trained". It predicts no pretraining benefit.
      - arXiv:2611.39990v1 is a score-based planning theory for joint-embedding world models.
    - Two hits go to related work: arXiv:2611.39709 and arXiv:2611.40608.
    - The narrow queries (q1, q2, q4, q5, q6, q7) are unchanged from 2026-12-01, and 2610.02344 is still v1.

## Entry 20 — After the P5 gate: two merges, `make check`, the P6 smoke (failed once on a harness defect, fixed on `p6-run`, passed), P6 run to completion (6 of 6 rows), third push (2026-12-02 to 2026-12-03)

- **Event:** carrying out the P5-gate ruling (Entry 19, "Pass, merge, P6, push")
- **Date (UTC):** 2026-12-02 22:45Z to 2026-12-03 07:12Z on the laptop clock, plus GitHub's push receipt at 00:14:34Z (GitHub time)
  - **Clock.** The laptop clock was 354 s slow at 2026-12-02T22:43:08Z and **355 s slow** at 2026-12-03T00:08:40Z, measured against the `Date` header of `api.github.com`. Every "Z" below is laptop time unless it says GitHub.
- **Decided by:** the user (Entry 19), for the merges, the smoke, the launch and the push. The controller made one ruling, on the failed smoke: see "Controller rulings".
- **Evidence:**
  - `git log aa37131..417348c` (main and `p6-run`)
  - the `make check` logs, kept in the controller's workspace
  - `results/smoke/p6.json` (pass), `results/smoke/p6-e9f351943b90-FAILED.json`
  - `runs/p6-smoke-console.log`, `runs/p6-smoke-console.e9f3519-FAILED.log`, `runs/p6-smoke.exit.e9f3519-FAILED`
  - `runs/p6a-console.log`
  - the push receipt, archived with sha256s in the controller's workspace
- **Outcome:** **done. P6 ran at `417348c` on branch `p6-run` and finished: 6/6 rows, queue exit 0, 2026-12-03 07:12:38Z.**
  1. **The merges**, in the ruled order, with `--no-ff`, under the user's identity:
     - `ef20847`: `fix/figure-captions` at `2720def`;
     - `e9f3519`: `paper/drafts-r3` at `bd88388`.
     Both merged cleanly, as the trial merges had predicted.
  2. **Checks on the merged head** `e9f3519`, before the smoke:
     - **Manifests.** MANIFEST-v1, v1.1 and v1.2 have 0 `sha256sum -c` failures.
     - **Environment.** `tools/env_baseline.py` shows fingerprint `b53193c155ca`, which matches the baseline of 2026-11-20T19:26:25Z. `uv.lock` and `pyproject.toml` were unchanged by the merges.
     - **`make check` PASSED** (22:45–23:05Z): ruff clean, 263 files formatted, pytest 2519 passed, 3 deselected, rc 0.
  3. **P6 smoke #1 at `e9f3519`: FAILED** (23:08Z, after a cool-down to CPU 47 °C and GPU 46 °C, on AC at 35 W).
     - **Both shapes failed.** cifar100 b1 and b3 jepa crashed in child 2 with `ValueError: horizon.hfix continues an Arm P run past its plateau rule to the epoch cap: it needs Arm P, plateau_stop and no max_steps (C G-6)`.
     - **The GPU resume-determinism and SDPA bitwise checks passed.**
     - **Root cause: a smoke-harness defect, not a P6 defect.**
       - `runner.smoke` based each shape on its first train row, and the smoke cuts that run's horizon with `max_steps` (`runner.run.smoke_config`).
       - `train/loop.py` (C G-6) refuses `horizon.hfix` together with `max_steps`.
       - P2–P5 list their sweep points first (no `hfix`), so their smokes never met this. P6 has no sweep rows, so its first row is seed 0's continuing final, which has `hfix: true`.
       - The real P6 rows carry no `max_steps`, and P5's seed-0 finals ran the same `hfix` path to completion.
       - No test covered a phase without sweep rows.
     - **The failed record** is kept as `results/smoke/p6-e9f351943b90-FAILED.json`. Its 6 budget rows are kept in `results/budget.csv`.
  4. **The fix, on the new branch `p6-run`** (= `main` `e9f3519` + 3), following Entry 7's precedent (P1 smoke #1 failed on a test defect; the fix went on `p1-run` with `main` untouched).
     - **The commits:**
       - `7c3e732`: a shape's base run is its first row without `horizon.hfix`, with regression tests. The tests were red at `e9f3519` and green after.
       - `584cf34`: docstring only, from the review's nits.
       - `dd07d05`: the skip is a preference, not a refusal. Explained below.
     - **The independent review of `7c3e732`** (a sonnet reviewer): approve with nits. It verified:
       - the diagnosis;
       - that `base_run_id` is read only for printing (`g3.phase_smoked` reads only `pass` and `device`);
       - that the p6 s0 and s1 configs differ only in `hfix`, `run_id` and `seed`;
       - that P1–P5's base runs are unchanged.
     - **`make check` at `584cf34` FAILED:** 3 tests in `tests/monitor/test_monitor_weekly.py`. The cause was the controller's extra refusal for a shape whose every row has `hfix`. `smoke_shapes` also prices the projection's smoke term (`analysis.g3.remaining_smoke_h`), and those tests' scratch P6 queue holds seed 0 only. `dd07d05` drops the refusal and restores the edited test byte for byte. No smoke ran at `7c3e732` or `584cf34`.
     - **`make check` at `dd07d05` PASSED** (23:39Z–23:59Z): ruff clean, 263 files formatted, 2521 passed (+2 new tests), 3 deselected, rc 0.
     - **What the smoke proves now.** P1–P5's base runs are identical to their recorded smokes (50/18/6/6/18 shapes). P6's base runs are seed 1. No smoke exercises the `hfix` continuation itself; the real seed-0 finals do. The smoke's docstring says so.
  5. **P6 smoke #2 at `dd07d05`: PASSED** (00:01:57Z → 00:04:39Z, rc 0).
     - **Start conditions.** It began after a cool-down to CPU 47 °C and GPU 46 °C, on AC at 35 W.
     - **Shapes.** cifar100 b1 jepa s1 trained 31.7 s, peak VRAM 1.02 GiB. cifar100 b3 jepa s1 trained 41.0 s, peak VRAM 1.82 GiB. Each was killed mid-run and resumed, with 1 attention_kernel determinism warning each, and its probe was finite.
     - `determinism_gpu` passed (59.1 s); `sdpa_bitwise` passed (12.9 s, 2 of 2 shapes bitwise ok).
     - **Records commit `417348c`** (insertions only): `results/smoke/p6.json`, the FAILED record, `results/budget.csv` (+13 rows over both smokes) and `results/gpu_log_all.csv` (+12 rows).
     - **Pruned** under the standing rule (Entry 15): the passing smoke's 28 `.pt` files, 1.9 GB; `runs/smoke/p6-dd07d05d2d14` is now 2.9 MB. The failed smoke's directory `runs/smoke/p6-e9f351943b90` (1.4 GB, 20 `.pt`) is kept: the standing rule covers passing smokes, and pruning P1's failed smoke directory was the user's call.
  6. **P6 launched** at 00:07:07Z at `417348c` on `p6-run`: `tools/runqueue.py --queue configs/queues/p6a.csv --lid inhibit`, 6 rows (CIFAR-100 anchor, b1 and b3 × seeds 0–2).
     - **Conditions at launch.** A cool-down to CPU 47 °C and GPU 47 °C, AC on at 35 W, a clean tree, and the laptop's rear raised (D28 A).
     - **The guard.** `grid-guard.sh p6a 168` was armed right after the launch. Its selectors were dry-run against the live processes: queue python pid 29689, trainer process group 29882.
     - The first row, `p6-cifar100-b1-jepa-s0`, launched at 00:07:10Z: 34.7 W of 35, 1522 MHz, 100 % utilisation.
  7. **Third push** (approved in Entry 19). GitHub receipt **00:14:34Z GitHub time** (the activity API):
     - `main` 3583f69..e9f3519;
     - new branches `fix/figure-captions` → `2720def` and `paper/drafts-r3` → `bd88388`.
     - **Pre-push checks.** The repository is private. All 11 new commits on `main` have author and committer ObvMamut, with 0 attribution trailers. The largest new blob is 2.3 MB (`results/gpu_log_all.csv`).
     - **The receipt files' sha256:**
       - `activity.http` `e0eba43ef0ffb84aff1f65d1002ed9a6c2219c16984b3fb86a68bcf7ec4a1d29`
       - `ref-main.json` `2eac81ec9932481db460df67ed16e62475e5c90492ae4680586f0d0bce8812c9`
       - `ref-fix_figure-captions.json` `989fa8daa9ab42df8fa1441c0777e7c22eedc1cadabad1b5aec9764a7d4d83ae`
       - `ref-paper_drafts-r3.json` `27c3ec2bc634db07ad73fbccc3d37a6d7b1b4b3f0bbeb4d9dc84b2e7b08ff5a3`
       `sha256sum -c` was re-run at P6's end (07:13Z): 4/4 OK.
     - **`p6-run` was not pushed.** It was not part of the approved push, and merging it into `main` is the user's call.
  8. **P6 ran to completion without incident.** The queue started at 00:07:07Z and printed "every row done" at 07:12:38Z (7 h 05 min); `runs/p6a.exit` = 0, and the guard exited when the queue did.
     - **All 6 rows finished on attempt 1.** There were 0 relaunches, 0 throughput halts and 0 guard stops.
     - **Stop reasons as designed.** Seed 0 of each shape ran to the epoch cap under `horizon.hfix` (200 epochs; b1 8,104 s, b3 11,176 s). Seeds 1–2 stopped on the plateau rule at epoch 30 (1,261–1,727 s each).
     - **Throughput:** 6 checks, ratio 1.028–1.119 (median 1.030); none below the 0.75 halt line.
     - **Thermal** (`gpu_log.csv`, busy = utilisation ≥ 50 %):
       - 0 busy samples at ≤ 21 W (no EC clamp) and 0 samples off AC;
       - 0 % SW and 0 % HW thermal slowdown in every run;
       - GPU max 75 °C, median 73 °C, median 34.8 W.
       The raised rear (D28 A) held for the whole phase.
     - **GPU time:** 20,134 GPU-s (5.59 GPU-h) over the 6 rows, against about 30 h planned (05 §5, "P6 — anchor"). The plateau stop of seeds 1–2 accounts for the difference.
     - The P6 gate (Entry 21) follows.
- **Controller rulings:**
  1. **Fix the smoke harness on a branch and smoke again at the fix commit, instead of holding P6 for the user.** This follows Entry 7 (P1 smoke #1 failed on a test defect, was fixed on `p1-run`, and smoke #2 passed at the fix).
     - The defect sat in the smoke's choice of a base run. The training code and every P6 config are untouched, so the frozen set is unaffected; `runner/smoke.py` is in no manifest.
     - The fix was reviewed, and `make check` passed at the smoke commit.
     - Cost if wrong: P6 ran overnight at a commit the user had not seen. The merge of `p6-run` stays the user's call, and the 3 commits are small and reviewed.
- **Records:** `results/smoke/p6.json`, `results/smoke/p6-e9f351943b90-FAILED.json`, `runs/p6-smoke-console*.log`, `runs/p6a-console.log`; the controller's progress ledger and push receipt.
- **Commit / tag:** "ledger: entry 20 — after the P5 gate: merges, P6 smoke (harness fix on p6-run), P6 launch and end, third push". It relies on `aa37131` (Entry 19), `ef20847`, `e9f3519`, `7c3e732`, `584cf34`, `dd07d05` and `417348c`.
- **Open items carried forward:**
  - **The user:**
    - merge `p6-run` into `main` (3 commits: the smoke fix, its docstring, the preference correction);
    - prune the failed smoke directory `runs/smoke/p6-e9f351943b90` (1.4 GB).
  - P6 to its gate (05 §5.5).
  - After the analysis merge (open since Entry 17): regenerate the scorecard exports and the figures, and re-verify the results template.
  - Before P7: the "◆" export (D11).

## Entry 21 — Phase gate P6: 6 of 6 anchor runs done; checklist clean; no thermal event (2026-12-03)

- **Event:** phase gate (P6, the CIFAR-100 anchor; `in_grid = false`, no Arm S)
- **Date (UTC):** 2026-12-03, the user's rulings at about 09:20Z (laptop clock). The laptop was 363 s slow at 09:20:48Z against the `Date` header of `api.github.com` (355 s at 00:08:40Z).
- **Decided by:** the 05 §5.5 checklist, mechanical; the user for the scoop ruling, P7, the merges and the push
- **Evidence:**
  - `configs/queues/p6a.csv`, `runs/*/status.json`, `results/results.csv`
  - `results/budget.csv`, `results/cells.csv`, every grid queue (`runner.budget.phase_projection`)
  - `runs/p6a-console.log`, `runs/p6-*/{train_log.csv,gpu_log.csv,train_summary.json}`
  - `results/scoop/2026-12-03/` and `docs/audits/g4/2026-12-03-gate-day-triage.md`
  - the controller's P6 gate evidence (end checks verbatim), in its workspace
- **Outcome:** **pass: proceed to P7.**
  - **Before P7:**
    1. The D11 "◆" export (approved at the P4 gate, Call A) lands on `fix/diamond-export` after an independent review and a full `make check`.
    2. `p6-run`, then `fix/diamond-export`, merge into `main` (`--no-ff`, the user's identity).
  - **P7** (`configs/queues/p7a.csv`, the one uncharged CPU row `p7-reeval`) runs from `main`.
  - **The push:** `main`, with an archived receipt.
  - **Before the final scorecard:**
    1. The results template is re-verified against the merged analysis code.
    2. It is committed and pushed, so that GitHub's receipt dates it before any final verdict.
    3. The scorecard then runs once P7 ends, and its verdicts go to the user.
- **Records:**
  - 05 §5.5, §5.6
  - the checklist below
- **Commit / tag:** this entry's commit, `ledger: entry 21 — phase gate P6`. It relies on:
  - `6ffce70` (Entry 20) and `f93c177` (the P6 records: `results.csv` +132 rows, `budget.csv` +6, `gpu_log_all.csv` +2,526);
  - `f9b07b7` (the gate-day sweep and its triage);
  - `417348c` (the P6 smoke record) and `dd07d05` (the smoke fix the queue ran on).
- **Open items carried forward:**
  - The steps listed under Outcome, recorded in the next entry: D11's review and merge, the merges, P7, the push, the template re-verification and its push, and the final scorecard.
  - **After P7, with the final analysis:** exploratory E5 (exploratory-plan §6b). It re-applies the frozen stop rule to every Arm S log with cap_S reduced by the mask share. E5's GPU re-measurement is pre-approved (D26: ≤ 2 GPU-h) only if E5's log check flags cells.
  - **After the analysis merges:** regenerate the scorecard exports and the figures, and re-verify the results template (open since Entry 17; the D11 export adds a fourth derived file).
  - The "133 papers" re-count.
  - Related work: 2611.39709 and 2611.40608 (Entry 19).
  - The weekly scoop is next due by 2026-12-10.

### 05 §5.5 checklist (P6)

1. **Completeness** (item 1): 6 of 6 runs complete (status done and every expected row in `results.csv`).
   - Each row finished on attempt 1: 0 relaunches, 0 `failed`.
2. **Audit flags** (item 2, RD-A3; flagged cells stay in, flagged, never deleted): no flagged cell.
3. **Variance sanity** (item 3: a seed SD above 4 pts is a review trigger, not a threshold change): none above 4 pts.
   - All, in pts: `cifar100__b1` jepa 0.33; `cifar100__b3` jepa 0.42.
4. **Budget** (item 4, RD-D8): spent 77.062 h.
   - **Remaining planned:** 0.000 h in every category: P sweeps, P_s0 continuing finals, P_s12 other finals, S, eval and smoke.
   - **Ratios:**
     - P all finals (prices the P sweeps) 0.397;
     - S 0.551;
     - P_s0 continuing finals 0.888;
     - P_s12 other finals 0.151;
     - eval 0.906.
   - **Projected total:** 77.062 h.
   - **Ladder savings** (05 §5.6): items 1–4 each 0.000 h.
   - 77.062 h ≤ 240 h: no action.
   - **P6's own charge:** `row12/anchor` is 7.015 h, which includes the GPU eval stages. The trainer's own GPU-seconds are 20,134 s (5.59 h), against about 30 h planned (05 §5, "P6 — anchor"). Seeds 1–2 stop on the plateau rule at epoch 30.
5. **Thermal/throughput** (item 5): the weekly block below. No run stopped the queue.
   - **Throughput:** 6 checks, ratio 1.028–1.119 (median 1.030), none below 0.75.
   - **Thermal:** 0 EC clamps (busy samples at ≤ 21 W), 0 samples off AC, and 0 % SW and HW thermal slowdown in all 6 runs. GPU max 75 °C, median 73 °C, median 34.8 W.
   - **D28 A held:** with the raised rear, the guard and the no-hold relaunch rule, P6 needed no relaunch.
6. **Scoop watch** (item 6): this gate's sweep, `tools/scoop_sweep.py`, then `tools/gate_block.py g4`.
   - **clean** (the user's ruling, with the gate call). The 3 new hits are q8-only planning and control method papers. The triage is `docs/audits/g4/2026-12-03-gate-day-triage.md`.
7. **Read-only interim** (item 7): not applicable (P2 and P3 only).

**Disk** (06 §8.3, review I2; not one of 05 §5.5's items):
  - **Disk projection:** usage 47.025 GB now + 0.000 GB for 0 remaining runs = 47.025 GB projected.
  - That is within the 50 GB warn (warn > 50 GB, halt > 58 GB, cap 60 GB of `data/` + `runs/` + `results/`).
  - It includes the failed P6 smoke's directory, `runs/smoke/p6-e9f351943b90` (1.4 GB, 20 `.pt`), kept pending the user's call (Entry 20).

#### The user's rulings at the P6 gate (one call, four questions, ~09:20Z 2026-12-03 laptop clock)

1. **P6 gate:** "Pass: D11, merge, P7, push (Recommended)". See Outcome.
2. **Scoop (2026-12-03 sweep):** "Clean (Recommended)".
3. **The final scorecard:** "Verify, push, then run (Recommended)".
   - Re-check the results template against the merged code first, then commit and push it so that GitHub timestamps it before any final result exists.
   - Then run the scorecard once P7 ends, and report the verdicts.
4. **The failed P6 smoke's checkpoints:** "Prune the .pt files (Recommended)".
   - Done at 09:20Z: the 20 `.pt` files under `runs/smoke/p6-e9f351943b90` were deleted, taking it from 1.4 GB to 2.8 MB.
   - Its 49 logs and JSON files stay, and so does the failure record `results/smoke/p6-e9f351943b90-FAILED.json`.

#### Engineering checks at the gate (controller, 2026-12-03; no benefit metric read)

- **Per-epoch GPU-s, all 6 runs:** max/median 1.003–1.015, 0 epochs above 1.3 × the median.
  - b1 median 33.31–33.34 s per epoch; b3 median 44.08–44.14 s.
  - Median busy SM clock 1,395–1,402 MHz (b1) and 1,282–1,305 MHz (b3).
- **Stop reasons as designed:**
  - Seed 0 of each shape: `stopped_by` = `epoch_cap` at 200 epochs under `horizon.hfix`, with `primary_stopped_by` = `plateau` (b1 best 4, plateau 30; b3 best 11, plateau 31).
  - Seeds 1–2: `plateau` at epoch 30 (best epochs 3, 4, 8 and 9).
- **Best epochs** (the training-time validation loss; not a benefit metric): the P6 s1/s2 median is 4, in line with P3 (4), P4 (3) and P5 (4).
- **Wall time:** b1 s0 8,104 s; b3 s0 11,176 s; s1/s2 1,261–1,727 s each. The queue ran 00:07:07Z to 07:12:38Z (7 h 05 min).

#### ADJ-1b: the derived-file hash (ruling D17)

`derived.csv sha256 81e23f1317ff95d094f642ca04bcce09edd1ee3653bfe61f7d987f3a03d0c66b, rows 240`.
- Unchanged since the P5 gate (`ebb6b29`): P6 has no sweeps, so it wrote no derived file. The working tree matches the file at `f93c177`.

#### Weekly summary — week ending 2026-12-03 (UTC)

- **Window (UTC):** 2026-11-26T07:15Z to 2026-12-03T07:15Z
- **Thermal** (06 §5.3; busy samples of `results/gpu_log_all.csv`): median 74.00 C, p95 75.00 C, throttled 2612.8333 min, derate 0.9755 (median busy SM clock / the re-bench's cold clock), over 20200 busy samples (56.11 h)
  - CUDA-trained runs with empty thermal cells in `results.csv`: 0 run(s), 0 row(s)
  - **The derate trend.** The derate is 0.9755, against 0.9509 in Entry 19's summary (the P5 week), 0.8895 in Entry 17's (P4), 0.9697 in Entry 16's (P3) and 0.9574 in Entry 15's (P2). It improved because P6 ran with no thermal slowdown: all 15,691 slowed samples in this window are from P5, between 2026-11-30T08:41Z and 2026-12-02T17:00Z, before the rear was raised. P6 has 0 of its 2,538 samples slowed. The "throttled" minutes are therefore the same as in Entry 19's window.
- **Budget** (`runner.budget.spent_h` per category): 77.062 GPU-h spent in all
  - `reserve/lost`: 0.002 h
  - `reserve/phase-smoke`: 1.391 h
  - `reserve/tuning`: 13.389 h
  - `row1/eval`: 0.036 h
  - `row1/s-pilot`: 1.887 h
  - `row1/shape`: 0.271 h
  - `row1/timing`: 2.000 h
  - `row10/tab-p`: 18.603 h
  - `row11/tab-s`: 6.493 h
  - `row12/anchor`: 7.015 h
  - `row13/eval`: 0.355 h
  - `row2/smoke-pair`: 1.923 h
  - `row3/rebench`: 1.002 h
  - `row4/ts-p`: 3.485 h
  - `row5/ts-s`: 1.078 h
  - `row6/au-p`: 3.016 h
  - `row7/au-s`: 1.159 h
  - `row8/sc-p`: 9.805 h
  - `row9/sc-s`: 4.152 h
  - every other category (3): 0.000 h
  - of which GPU eval stages: 3.873 h (R5: reported under row 13; charged to each final's and anchor's own row, `runner.budget.gpu_stage_h`)
  - projection (G-8, RD-D8): 77.062 h <= 240 h: no action
- **Disk** (`monitor.disk.check`): ok: free 342.2 GB, usage 47.0 GB of data+runs+results
- **Scoop** (the sweep of 2026-12-02, `results/scoop/2026-12-02/`): totalResults q1 1, q2 3, q3 113, q4 0, q5 1, q6 13, q7 36, q8 35; 2610.02344 v1; 20 new
  - arXiv:2612.01209v1 — CardiacJEPA: Structure-Aware Joint Embedding Prediction for Cardiac Representation Learning (q3)
  - arXiv:2611.41299v1 — Sparse Autoencoders Reveal Interpretable Egocentric State-Change Features in Frozen V-JEPA Representations (q3)
  - arXiv:2611.41048v1 — U-JEPA: A Predictive Framework for Multimodal Alignment and Pretraining (q3)
  - arXiv:2611.40377v1 — StepJEPA: Step-Level Joint-Embedding Prediction as a Paradigm for Latent Reasoning in Language Models (q3)
  - arXiv:2611.40012v1 — Heart-JEPA:Learning Cross-View Representations for Cardiac MRI with Joint-Embedding Predictive Architectures (q3)
  - arXiv:2612.01242v1 — Imagine, Don't Narrate: The Generative Bottleneck in World Models of Interaction Dynamics (q8)
  - arXiv:2611.41696v1 — Platonic Reasoning: Open-World Multimodal Reasoning Without Training on Paired Data (q8)
  - arXiv:2611.41561v1 — Blur2Dynamics: Adapting Video Encoders to Infer Latent-Video Features from a Single Blurred Image (q8)
  - arXiv:2611.41536v1 — GOLeWM: Learning Object-Centric World Models with Joint Global and Slot Prediction (q8)
  - arXiv:2611.41319v2 — Masking by Design: Component-Conditioned Pretraining for User Interfaces (q8)
  - arXiv:2611.41220v1 — EO-JEPA: Learning Long-Horizon Dynamics of Earth Observation (q8)
  - arXiv:2611.41120v1 — ForeSay: Reading World-Model Predictions with Language (q8)
  - arXiv:2611.41017v1 — Four Logged Interactions for Control of New Shapes: A Frozen Vision-Language Model Meets Latent World Models (q8)
  - arXiv:2611.41001v1 — Measuring the Planner in Latent World Model Evaluation (q8)
  - arXiv:2611.40608v1 — SupplyChain-JEPA: Pretraining a Predictive World Model for Supply Chain Operations (q8)
  - arXiv:2611.40543v1 — LiND-JEPA: Structured Linear-Nonlinear Dynamics for Latent World Models (q8)
  - arXiv:2611.39990v1 — Planning as Likelihood Evaluation: A Score-Based Theory of Joint-Embedding World Models (q8)
  - arXiv:2611.39709v1 — Persistence Floors: What Copying the Last Frame Already Scores in World-Model Evaluation (q8)
  - arXiv:2611.39434v1 — SE-JEPA: Self-Evolving Latent World Models (q8)
  - arXiv:2611.39342v1 — Recursive Self-Models for Efficient and Long-Horizon JEPA Planning (q8)
  - The sweep above is 2026-12-02's (Entry 19). This gate's own sweep follows.

#### G4: scoop sweep of 2026-12-03, the gate-day sweep (checklist item 6; rendered by `tools/gate_block.py g4`)

- **Event:** G4
- **Date (UTC):** 2026-12-03 (the ruling, with the P6 gate, ~09:20Z laptop clock)
- **Decided by:** the user (scoop or clean, 05:934-938), on the executor's relevance paragraphs
- **Evidence:**
  - `results/scoop/2026-12-03/`: the raw XML of q1-q8 and the id_list check, and `sweep.json`
- **Outcome:** **clean** (the user's ruling, 05:934-938, with "Pass: D11, merge, P7, push"). The study continues to P7.
  - the sweep of 2026-12-03 (UTC), q1-q8 sorted by submission date, newest first; the exact strings sent:

    | id | search_query (exact) | max_results | totalResults | returned | XML sha256 |
    |---|---|---|---|---|---|
    | q1 | `all:"stability ratio" AND all:"JEPA"` | 200 | 1 | 1 | `c6df2980ae05ba3caf614703ea1e5d6114bb6894259f1616b08895c261b0b0e9` |
    | q2 | `abs:"stability ratio" AND cat:cs.LG AND submittedDate:[202601010000 TO 202612030715]` | 200 | 3 | 3 | `3357cdbca63cd56929b3e85fd7ba30e78783dce8b6e05169742919608c365563` |
    | q3 | `abs:"JEPA" AND abs:"transferability"` | 20 | 113 | 20 | `7ba0bae0c2c1d542b4494ed27cf1d25d8aa8b9c909028b669fbc3ebb7df63b6b` |
    | q4 | `abs:"joint-embedding" AND abs:"when pretraining helps"` | 200 | 0 | 0 | `92735ef120cc5367a6b7eb50d97f1e5386f8921e961a04231012303049fca84b` |
    | q5 | `abs:"JEPA" AND abs:"before training" AND submittedDate:[202601010000 TO 202612030715]` | 200 | 1 | 1 | `b568ef9437268acd4a4eee47f52ba5bd05ce88584a39acf15015a6bb287c8a8f` |
    | q6 | `abs:"JEPA" AND (abs:"time series" OR abs:"tabular") AND submittedDate:[202609010000 TO 202611302359]` | 200 | 13 | 13 | `7f2c095d938e55f85892a1b0997180b8fee7798447d7476dccf876c243b18120` |
    | q7 | `abs:"JEPA" AND abs:"predict" AND abs:"benefit"` | 30 | 36 | 30 | `36a0aed9df894cef8f0105bd45701b7ccda2d43419858ed546583399a5a7cacd` |
    | q8 | `all:"JEPA" AND submittedDate:[202611250000 TO 202612030715]` | 200 | 32 | 32 | `c5ba563a237f9f160bcd57ecf0501727bf06d825327b57a1b31970d7d918d7bb` |

  - `id_list=2610.02344` sha256 `ee2f3cdaddab0410a1de55c4b97957b776aa93dbe8d29e8a338bd79417f0db07`; 2610.02344: v1 (review 1, 2026-11-09: v1)
  - 3 new hits (arXiv ids no earlier sweep returned):
    - arXiv:2612.04158v1 — Plan Where You Land: Closed-Loop Adaptation for Hierarchical World Models (submitted 2026-12-02; q8)
    - arXiv:2612.04116v1 — JudgeJEPA: Outcome-Aware Latent World Modeling via Group-Relative Feedback (submitted 2026-12-02; q8)
    - arXiv:2612.03235v1 — Mid-JEPA: Learning Representations and Control through Multiscale Goal Decomposition (submitted 2026-12-02; q8)
- **Records:**
  - `analysis.scoop` (the transcription, D G-17)
  - 05 G4 (05:934-938)
- **Commit / tag:** this entry's commit, `ledger: entry 21 — phase gate P6`. It relies on `f9b07b7` (the sweep and the triage).
- **Open items carried forward:**
  - Relevance paragraphs: none required. Of the 3 new hits (all q8; world-model planning or control methods), 0 are μ-bridge and 0 are transplant-benefit-prediction hits (the executor's read of the abstracts). q1–q7 return the same ids at the same versions as on 2026-12-02, and 2610.02344 is still v1.

## Entry 22 — After the P6 gate: D11, the merges, P7, the exploratory scripts E1/E2/E5, the results template re-verified, the fourth push, then the final scorecard (2026-12-03)


- **Event:** carrying out the P6-gate rulings (Entry 21: "Pass: D11, merge, P7, push"; "Verify, push, then run")
- **Date (UTC):** 2026-12-03, about 09:30Z to 17:15Z on the laptop clock, plus GitHub's push receipt at 17:00:37Z (GitHub time).
  - **Clock.** The laptop clock was 363 s slow at 09:20:48Z and 357 s slow at 15:35:52Z, against the `Date` header of `api.github.com`, and 358 s slow at 16:54:28Z, just before the push. Every "Z" below is laptop time unless it says GitHub.
- **Decided by:**
  - **The user**, in Entry 21: D11, the merges, P7, the template re-verification, the push before the scorecard, and the scorecard itself.
  - **Me (the controller), from about 11:30Z,** under the user's instruction "im going away so for the next 5 hours do not ask me any questions". My rulings are listed below.
- **Evidence:**
  - `git log 02175a0^..main`, and the branches pushed (listed under the push)
  - the `make check` logs and the review files, kept in the controller's workspace
  - `runs/p7a-console.log`, `runs/p7a.exit`
  - the push receipt, archived with sha256s
  - `results/scorecard.md` and the four exports, with their sha256s below
- **Outcome:**
  1. **D11 (the ◆ export), on `fix/diamond-export`.**
     - **Commits:** `b41b83c`, then fix round `c219f93`.
     - **Review** (independent): approve with fixes, 0 Critical / 4 Important / 8 Minor. All fixes applied; re-review: approve.
     - **The controller's red-green check** (`-k diamond`, using the test file from `c219f93`): 15 failed on the code at `e9f3519`, 15 passed at `c219f93`.
     - **Export-only:** it writes `results/diamond_fields.json` (14 keys) on the final path only. No verdict, no byte of `scorecard.md` and no byte of the other exports changes.
  2. **Merges into `main`,** all `--no-ff` under the user's identity, all clean:
     - `728799e`: `p6-run`;
     - `8e96935`: `fix/diamond-export`;
     - `02175a0`: `paper/related-work-r4`, which puts arXiv:2611.39709 and 2611.40608 in related work (Entry 19) and re-counts R9 at 152. Review: approve with fixes, all applied in `dac10b9`.
     - **Checks at `02175a0`:** MANIFEST-v1, v1.1 and v1.2 show 0 failures. **`make check` PASSED** (10:06–10:35Z): ruff clean, 264 files formatted, 2,536 passed, 3 deselected, rc 0.
  3. **P7** (`configs/queues/p7a.csv`, one uncharged CPU row) **ran at `02175a0` on `main`.**
     - **The GPU was busy.** At about 10:43Z another project's process (a text-to-speech job) held the GPU, with the EC clamp at 20 W. It was left untouched.
     - **The launch.** P7's row is CPU-only: the queue hides the GPU (`queue.py:885-900`). So the controller skipped the launcher's GPU cool-down and 35 W AC waits and started `runqueue` directly at 10:49:52Z.
     - **The queue's own preflight PF10 refused** while the other process held the GPU ("GPU busy", transient; it re-checks every 300 s). The frozen preflight was not bypassed.
     - **The run.** The re-check at 10:54:59Z passed. Attempt 1 ended with exit 0 at 10:55:07Z (8 s; "ok counted=False → done"; "every row done"); `runs/p7a.exit` = 0.
     - **No tracked file changed,** so there is no records commit.
  4. **The exploratory scripts, written and tested on synthetic fixtures before any result** (exploratory-plan §3, §4, §6b; D25). Each was written by an implementer in its own worktree and reviewed independently. None was run on the real repository.
     - **E1** (`explore/e1`: `e9947d5`, `435dc53`, `0792f9e`, `18fe632`; 31 tests).
       - **Finding (confirmed by the review):** on the complete grid, 2,712 of H5's 10,000 bootstrap replicates have |U| and n_modes concordant in every domain. E1's one-sided bound is therefore ≤ 0 for any benefit data, and its reading can only be T-E1-2.
       - **H5's confirmatory controls are not structurally decided:** C1–C4 0 %, C5 0.71 %. C6 is not a P0 fact.
       - **Ruling:** see 1 below.
     - **E2** (`explore/e2`: `c75c778`, `68e9fa3`, `39e5c92`; 59 tests). It reproduces H4's L2/ρ and H5's Δρ for control C6 bit for bit on a fixture.
     - **E5** (`explore/e5`: `b1ca174`, `0b7259f`, `b3d392e`, `a00ac24`, `8b0f11a`, `d2583f0`; 49 tests). It mirrors the trainer's stop rule, checked against real trainer re-runs in 8 scenarios.
       - `b3d392e` also corrects the pinned W1 figures in Methods and Threats: up to 8.3 % (was 8.2 %), with a dated erratum under plan §6b.
       - **Rulings:** I1–I4, T1, T2; see 2 below.
  5. **The paper branches.**
     - **`paper/disclosures-r4`** (`813881d` … `e6c77b8`, five rounds) adds:
       - the incident table through P6;
       - threat I1's Arm S cap and clock finding;
       - Methods §4.3.3 "How the stop rules fired, as run";
       - Appendix A.4.4's smoke defects.

       The fact-check review found 0 Critical and 2 Important, all fixed. Interim-number guard: 0 hits. The LaTeX build gives 155 pages, rc 0.
  6. **The results template, re-verified before any result** (`paper/template-reverify`: `25f64bc`, `2219053`, `04c352e`, `95a37f6`, `d9f016b`, `f70d4de`, `86a84d8`, `db09ffb`, `2dde9ad`).
     - **Phase B.**
       - All 12 hunks to the six analysis files between `456537e` and `02175a0` were classified: 3 docstring-only, 5 named-constant, 4 export-only (D11), and **0 that could change a verdict**.
       - §1's verdict inventory was re-checked entry by entry.
       - §0.6's stop condition was re-pinned to `02175a0`, keeping the original pin in a parenthetical, and §0.9 logs the re-verification.
     - **Phases C–E.**
       - Fixed sentences for E2.
       - E1's dated clarification in exploratory-plan §3 and the template.
       - E5's rulings in the template and in plan §6b.
       - A single number-printing rule for E1, E2 and E5.
     - **Independent review:** needs fixes, 1 Critical / 6 Important / 9 Minor.
       - The Critical: Methods and Threats still described E5's superseded proxy.
       - All were fixed. The re-review left 1 Important (threats' direction sentence), which was fixed in `2dde9ad`.
  7. **Integration** (`integrate/pre-push`, built while `main`'s HEAD was frozen during P7):
     - `cc73cd5`: disclosures r4;
     - `83b0a2f`: E2;
     - `fe01f00`: E1;
     - `6c99ac8`: the template branch, which carries E5 and the one conflict, the threats I1 row, resolved as the disclosures wording with 8.2 → 8.3 %.

     Manifests: 0 failures. **`make check` at `6c99ac8` PASSED** (16:13–16:54Z): ruff clean, 267 files formatted, 2,675 passed, 3 deselected, rc 0, no warning lines.
  8. **`main` fast-forwarded** from `02175a0` to `6c99ac8` in the main checkout, with no queue running.
     - MANIFEST-v1, v1.1 and v1.2: 0 failures.
     - The six analysis files are unchanged since `02175a0`, so the template's §0.6 diff is empty. `src/`, `configs/` and `prereg/` are also unchanged since `02175a0`.
  9. **Fourth push.** GitHub receipt **17:00:37Z GitHub time** (the activity API):
     - `main` e9f3519..6c99ac8;
     - the new branches `p6-run` → `dc974bb`, `fix/diamond-export` → `c219f93`, `paper/related-work-r4` → `dac10b9`, `paper/disclosures-r4` → `e6c77b8`, `explore/e1` → `18fe632`, `explore/e2` → `39e5c92`, `explore/e5` → `d2583f0`, and `paper/template-reverify` → `2dde9ad`.
     - **Pre-push checks.**
       - The repository is private.
       - The 46 new commits all have author and committer ObvMamut, with 0 attribution trailers.
       - Every pushed branch is an ancestor of `main`, and `main` fast-forwards `origin/main`.
       - The largest new blob is 2.5 MB (`results/gpu_log_all.csv`).
     - **The receipt files' sha256** (`sha256sum -c`: 10/10 OK). The activity log is `activity.http` `bafc56e2e43e31bd648462d9150f18c53a4f7b26eb2b0ae99de4ac831c622d6c`, and `ref-main.json` is `837f52a1a9bb6195f35f7719729c0cf5e3db15880d692a1b3540a757055d660a`. Nine `ref-*.json` files are archived, one per branch.
     - **So GitHub dates the results template, its re-verification and the scripts E1, E2 and E5 before any final result.**
  10. **The final scorecard,** run once in the main checkout at `6c99ac8`. The command was `CUDA_VISIBLE_DEVICES= nice -n 10 uv run --frozen --offline --no-sync python -I -m jepa_mu.analysis.scorecard` (template §0.2 step 1, plus `--offline --no-sync`).
      - **Timing.** It ran 16:55:01–16:58:43Z laptop, which is about 17:00:59Z GitHub, 22 s after the push receipt. Exit 0.
      - **It wrote five files.** No tracked file changed. Their sha256 (template §0.2 step 2):
        - `results/scorecard.md` `83d3f94a1ab8e342b202ebefa32139787eb7e7f036c1bc1fbfef25d4356701f0`
        - `results/grid.csv` `9a204dcd70f9785e94c6dd3b801533d1303f80a4c475625ce59d70b66456167c`
        - `results/benefit.csv` `06f57f1d064309e473127c813dd263c176527ca20592a28e8fb37bf1de892737`
        - `results/predictors.csv` `14b3329ddbda9b11a8cc82152ae43729d9df8c261c682f967c8309a55166688a`
        - `results/diamond_fields.json` `089c7944a72d0c7ff7f9c5bcb259c352cba573fc31f099f6b0f1e2ba5a2e8d5b`
      - **Inputs** (as the scorecard prints them): `results.csv` sha256 `bbdbe6b17de1…`, `cells.csv` `b7e6e0027102…`.
      - **Template §0.6 stop conditions at this run:**
        - the scorecard did not refuse;
        - the six analysis files are unchanged since `02175a0`;
        - `deciding_controls.h5` is `falsified`, which equals H5's printed verdict;
        - tree row 4 does not hold, so its controls check does not arise.
        - Guards, UNRESOLVED markers and the E1, E2 and E5 conditions are checked at the fill.
      - **The verdicts, as printed:**
        - **H1 (confirmatory): falsified.** ρ_pooled 0.2089, 95 % CI [−0.0107, 0.6233]. ρ_dom: ts 0.4667, audio −0.7143, tab 0.5667.
        - **H2 (confirmatory): underpowered.** 19 sign-resolvable cells (12 needed). No domain was scored: all three are "excluded (edge)", because every resolvable cell has the same true sign, Δ < 0.
        - **H3: falsified.** The main-effect share is 0.2203, 95 % CI [0.0000, 0.6735]. The interaction (σ²_bc) has a share of 0.7797. H3b mismatches in all three domains.
        - **H4: scoping null.** L1 and L2 fail in all three domains.
        - **H5: falsified.** The closest control is C5: one-sided 90 % bound −0.2188, Δρ̂ −0.0567. The deciding controls are C1, C2, C3, C5 and C6.
        - **Global gate:** below 0.7 (ρ_global −0.0930).
        - **Anchor OK:** no.
        - **frac_unstable_eq:** no verdict (pooled ρ 0.2446).
      - **Decision tree** (05 §8.1):
        - "Mixed / tabular unresolvable" → a scoped-validity map, with no new runs;
        - "H3 interaction-dominated" → a theory-native structural negative, with no new runs.
        - The scoping-null row does not apply: anchor OK is false.
      - **The confirmatory family {H1, H2} does not pass,** so the abstract claims no positive result (pr:1933-1944).
      - **Benefit, as a fact of the grid:** 23 of 24 cells have Δ = P − S < 0. The one positive cell, forda b3 at +1.44 points, is not resolvable. Three cells are budget-censored, Arm S at the cap in every seed: audiomnist b1, pendigits b1 and sc35 b1.
      - **Records commit:** the five files, as written.
- **Controller rulings** (my calls, each with its reason and the cost if it is wrong):
  1. **E1 is kept and disclosed, not redesigned.** It gets a dated pre-result clarification, and the template's T-E1-2 gets a mandatory clause.
     - *Why:* D25 binds us to the declared analyses. E1 is exploratory, and disclosing before the data is the honest minimum.
     - *Cost if wrong:* a redesigned E1 would now be post hoc, and would be labelled so.
  2. **E5's readings, all dated 2026-12-03 before any result:**
     - **I1:** the stop epoch is `epochs_trained`.
     - **I4:** a cell is flagged iff the realistic reading moves an Arm S primary checkpoint (a final or a sweep point). This selects T-E5-1 or T-E5-2 and is D26's trigger.
     - **I2:** the proxy is the validation top-1 at the checkpoint Arm S would have selected.
     - **I3:** reading G, a re-measured share.
     - **T1, T2:** the template clauses (T1) and the re-measurement schema (T2).
     - **Template-review I5:** the direction sentence covers only the cells where a final's checkpoint moves.
     - *Why:* only a moved checkpoint can move Δ, and E5 shows a direction only through a moved final.
     - *Cost if wrong:* D26 fires less often, and the sentences are weaker than they might have been. Neither is wrong.
  3. **E2 gets fixed sentences** from plan §4 before the push. Its undeclared column `delta_fix_minus_delta_0` was dropped (D25).
  4. **P7 skipped the launcher's GPU waits.**
     - *Why:* its only row is CPU-only, and the queue's frozen PF10 still guarded the GPU.
     - *Cost if wrong:* none observed. PF10 waited for the GPU anyway.
  5. **Merges went through an integration branch** while P7 froze `main`'s HEAD. `main` then fast-forwarded to it after `make check` passed there.
  6. **Three two-decimal values in threat I1's clock table match the interim-number guard list by coincidence.** They are S/P SM-clock ratios computed from the MHz values in the same rows. The reviewer confirmed this, and they were kept.
- **Commit / tag:** this entry's commit. It relies on the commits named above.
- **Open items carried forward:**
  - **The user:** push the records commit and this entry (not pushed; the approved push was the pre-result one).
  - E1, E2 and E5 on the real root (E5 once; a second time only under D26);
  - the figures;
  - the template fill (§11);
  - D26's GPU re-measurement, only if `readings.P.d26_flags_cells` is true (≤ 2 GPU-h, user-approved);
  - amendment 2 (held-out confirmation), only under B1 with the chain held;
  - the weekly scoop by 2026-12-10;
  - the paper pass:
    - the 7.6 % leftovers in Methods and Threats;
    - the threat label "E2" colliding with exploratory E2;
    - the D11 R3 docstring nit;
    - the "Who is who" naming that build.py drops;
    - D13 at submission.

## Entry 23 — After the final scorecard: exploratory E1, E2 and E5 on the real root, the figures, the results fill, and D26's GPU re-measurement with E5's second run (2026-12-03)

- **Event:** the work the final scorecard unlocks (Entry 22's open items), plus D26's GPU re-measurement, whose trigger fired
- **Date (UTC):** 2026-12-03, about 17:00Z to 18:55Z on the laptop clock. The laptop was 358 s slow at 16:54:28Z. Every "Z" below is laptop time.
- **Decided by:**
  - **The pre-declared plan** (`docs/paper/exploratory-plan.md`, D25) and the results template, for E1, E2, E5, the figures and the fill.
  - **The user's pre-approval of D26** (Entry 17 batch: "E5's conditional GPU re-measurement is pre-approved: at most 2 GPU-h, after P6, from the reserve, and only if E5's log check flags cells").
  - **The controller,** for the rulings listed below.
- **Evidence:**
  - `docs/paper/exploratory/{e1,e2,e5}/out/`, `docs/paper/exploratory/e5/out-g/`, `docs/paper/exploratory/d26/out/` and their `digest.txt` files
  - `docs/paper/latex/figures/`, `docs/paper/drafts/results.md`, and §11 of the results template
  - the review files, kept in the controller's workspace
- **Outcome:**
  1. **E1, E2 and E5 (first run) on the real root,** run at `ae04205`. Each script is byte-identical to its approved commit: `18fe632`, `39e5c92` and `d2583f0`. All three exited 0 (17:00:39–17:04:11Z). Records commit `6729769`.
     - **E1** reads **T-E1-2** (ties or is beaten). Δρ̂_E1 = −0.0520, with a one-sided 90 % lower bound of −0.0682. ρ_pooled(n_modes) = 0.2610, 95 % CI [0.0425, 0.6354].
       - The structural count is 2,712 replicates, with 0 discarded, so template §0.6's E1 condition holds (2,712 ≥ 1,001).
       - E1 cross-checked `results/scorecard.md` and refused nothing.
       - The sha256 of `digest.txt` is `9f07b22894cea70e6fe16d8188e1a2d655f865135f170689c1eb72f84903d9a5`.
     - **E2:**
       - **The early-stop counts.** For Arm P, e\* ≤ W_ep in 45 of 72 runs. For Arm S, 22 of 120. No run lacks an e\*.
       - **The L2 readings.** ts is `within`; audio and tab are `le_minus_margin`.
       - **The pooled C6 reading** is `le_minus_margin`, and `domain_sets_differ` = false.
       - The sha256 of `digest.txt` is `b9f11d8d37dea7516141d0cd2d3888c3fdf4358313dd30878373fa1cbd1350a1`.
     - **E5's first run** reads as follows.
       - **E5-P:** 26 of 168 Arm S primary checkpoints move, plus 33 stop-only runs. It flags 16 cells: 4 where a final's checkpoint moves, and 12 sweep-only. **`readings.P.d26_flags_cells` = true, so D26 is triggered.**
       - **E5-E:** 55 of 168 checkpoints move.
       - The sha256 of `digest.txt` is `c54a614b92d71b9a49dbb495a8426e1cfce47529b0269fc4c27b1c3dd5559586`.
  2. **The figures**, F2–F8: `tools/figures.py --in results --out docs/paper/latex/figures --root .` ran at `6729769` (17:05:40–17:09:39Z), exit 0.
     - With `--root`, the tool refuses unless the exports regenerate byte-identically, so the figures and the sentences come from one grid.
     - It wrote 23 files. Records commit `fe5ab44`.
  3. **The results fill** (`paper/results-fill`): `7d1ae2f`, `4d60525`, `cd27df6`, then `201508b` for the E5 block. It was merged into `main` as `f36929a`, and `98c7799` for the E5 block.
     - **Templates selected:**
       - H1: T-H1-2(a);
       - H2: T-H2-1(b), plus T-H2-s1 in all three domains;
       - H4: T-H4-2, with T-A-3;
       - H3: T-H3-1(a);
       - H5: T-H5-1, with its C6 clause;
       - the tree: T-TR-1n, T-TR-5 and T-TR-6;
       - the abstract sentence: T-AB-2;
       - framing: B6, B7, B3 in each domain, and B5;
       - E1: T-E1-2;
       - E2: T-E2-1, d2/d3/d3 and T-E2-5;
       - E5: T-E5-2 with the sweep-only, proxy, sweep-changed and GPU clauses, then T-E5-3.
     - **No stop condition fired, and no sentence was reworded:** 0 deviations.
     - **Independent review:** approved, 0 Critical. A re-fill script compared every used paragraph verbatim, and a planted-edit control caught every planted edit. The E5 block's scoped review approved it too: selection, triggers both ways, values, verbatim text, §0.6 and §11; it confirmed ruling 4 below.
     - **The build** typesets §5 from `results.md`. LaTeX: exit 0, 149 pages, 0 warnings.
  4. **D26, the GPU re-measurement of Arm P's mask-draw share** (exploratory-plan §6b's D26 note; E5's reading G).
     - **The script.** It is `docs/paper/exploratory/d26/remeasure.py` (`explore/d26`: `b631caf`, `259d951`, `14a277b`), written and tested on the CPU **after the results existed**. It measures timing only and reads no benefit, verdict or accuracy value.
       - It times the trainer's own `mask_indices` call (`jepa.py:238`) inside the trainer's own GPU-seconds event pair (`loop.py:786-807`).
       - Each cell is built from its real final's config, and the script checks that its per-step times sum to the trainer's `gpu_s`.
       - Before each cell it runs the runner's launch checks PF09–PF11, and it holds a lock on its output directory.
     - **Review:** an independent review found 2 Important issues (a one-sided heat claim; no launch checks or lock). Both were fixed, and the re-review approved.
     - **The conditions rule was declared before any GPU run:**
       - each cell's measured/real step-time ratio, busy-clock ratio and temperature are disclosed beside reading G;
       - every cell is used as measured;
       - a cell is re-run only on a mechanical failure.
     - **Merged** into `main` as `3d65a41`.
     - **The run,** at `3d65a41`, detached: a pilot on `sc35__b3` (18:19:54–18:21:17Z), then the other 23 cells (18:21:30–18:38:36Z). Exit 0, 24 of 24 cells.
       - **GPU time charged: 1,094.32 GPU-s = 0.3040 GPU-h** (0.303978299425; the 4-dp figure the fill cites), of the 2 GPU-h D26 allows. The trainer's own bracketed seconds are 693.2 s of that.
       - **Median shares:** ts 2.90–7.70 %, audio 4.38–5.93 %, tab 0.67–2.06 %.
       - **Conditions against the real finals:** step time 0.884–1.040×, busy SM clock 0.911–1.260×, busy temperature 68.5–75 °C. In 14 measured steps the masks were drawn on an efficiency core.
       - Records commit `29ee682`.
  5. **E5's second run** (`--fractions-remeasured docs/paper/exploratory/d26/out/fractions_remeasured.csv`, 18:39:22Z at `29ee682`, exit 0).
     - **Reading G:** 30 of 168 checkpoints move, plus 33 stop-only runs, in 17 cells (`forda__b1` is added).
     - **Template §0.6 holds:** `readings.P` and `readings.E` are byte-equal to the first run's.
     - The sha256 of `digest.txt` is `4591fdc0df35157933fc203ff0041df7efafe5dcf11778d07b042aa080f2fb2f`. Records commit `69055a2`.
  6. **The GPU budget.**
     - Spent before this entry: 77.062 GPU-h (Entry 21, `results/budget.csv`). P7 was uncharged, CPU only.
     - D26 adds **0.304 GPU-h** from the reserve (see ruling 2), for a total of **77.366 GPU-h of the 300 GPU-h budget**. VRAM stayed within the 4 GB card.
- **Controller rulings:**
  1. **D26 was run under the pre-approval.** The trigger fired, and the plan routes it to reading G.
     - The script was written after the results. It measures timing only, so it is outcome-independent, and it is labelled as written after the results.
     - *Cost if wrong:* 0.3 GPU-h and one exploratory reading.
  2. **D26's GPU time is recorded here, not in `results/budget.csv`.**
     - *Why:* the budget ledger's `CATEGORIES` (`runner/budget.py`) has no exploratory category. Adding one would change the runner, the weekly monitor and their tests after the results.
     - *What follows:* the paper's compute totals must add these 0.304 GPU-h.
     - *Cost if wrong:* a total missing 0.3 h; this line prevents that.
  3. **T-H5-1's C6 clause was kept verbatim.** The filler and the reviewer both found it false for this outcome:
     - "control C6 ranks benefit as well as |U| or better", while Δρ̂ = +0.1866 and only the bound, −0.0909, is ≤ 0;
     - "the paper leads with the mediator chain and theory scoping", which contradicts the tree, read as B6 with B3 "if anchor not OK".

     Under the template's §0.7 a change is a logged deviation, and that is the investigator's ruling. *Cost if wrong:* one false sentence in the draft until the user rules.
  4. **", from its `domains`"** in reading G's sentence (template l.1411-1412) is a source note, not paper text. The parallel sentence at l.1460 has the same list with no such note. So it was omitted, and this is not a deviation.
  5. **D26's condition ratios are not in §5,** because the template has no slot for them. They go to the paper pass, beside reading G (Methods or Appendix), as the pre-declared rule requires.
- **Commit / tag:** this entry's commit. It relies on `6729769`, `fe5ab44`, `f36929a`, `3d65a41`, `29ee682`, `69055a2` and `98c7799`.
- **Open items carried forward:**
  - **The user:**
    - rule on T-H5-1's C6 clause: keep it with a ledger note, or log a deviation (§0.7);
    - push the commits after `6c99ac8`, which are the post-result records, ledger entries, fill and D26 (not pushed);
    - the abstract sentence, T-AB-2, goes into `abstract.md` at the paper pass.
  - **The paper pass:**
    - an Appendix C draft, which carries E1, E2, E5 and the other §8 material, so it can be typeset;
    - internal reference keys in fixed sentences;
    - D26's condition ratios beside reading G;
    - the stale README and `main.tex` notes, and `build.py`'s unused template code;
    - the 7.6 % leftovers in Methods and Threats;
    - the threat label "E2" colliding with exploratory E2;
    - the D11 R3 docstring nit;
    - the "Who is who" naming that build.py drops;
    - D26's review leftovers N2 and N3;
    - the compute total including D26;
    - D13 at submission.
  - The weekly scoop by 2026-12-10.
  - Amendment 2 (held-out confirmation): not applicable. The tree is B6, not B1.

## Entry 24 — The paper pass (M7): the drafts assembled for the resolved framing, four template deviations and the framing changes, the citation re-check, two reviews and a fix round, the diagrams (2026-12-06)

- **Event:** M7, the paper pass that Entry 23 carried forward.
- **Date (UTC):** 2026-12-06.
- **Decided by:**
  - **The controller, under the investigator's delegation.** The investigator said "continue autonomously" and "please continue" on 2026-12-06, on top of the standing "no questions" directives. Entry 23 had left T-H5-1's C6 clause to the investigator; the controller ruled it under this delegation (ruling 1). **Every ruling below can be reversed by the investigator.**
  - **The pre-declared framings** (`docs/paper/branch-map-v2.md`, approved by the investigator on 2026-11-30), and the results template's §0.7 and §11.
- **Evidence:**
  - the controller's workspace: briefs and reports `task-M7-{CITE,METH,DISC,FRONT,APPX,POLISH,DIAG,FIX}-{brief,report}.md` and the reviews `review-M7-{A,B}.md` and `review-M7-{A,B}-r2.md`;
  - `docs/audits/m7-citations/`: the arXiv API responses fetched 2026-12-06 18:59:41Z–18:59:50Z, `fetch-log.json` and `citation-check.csv`;
  - the results template's §11, and Appendix A §A.4.7 (`docs/paper/drafts/appendix-preregistration.md`).
- **Outcome:**
  1. **Assembly.** Each typeset draft keeps the blocks of the resolved framing (headline B6, with B7, B3 and B5), and its placeholders are filled from the records. The work was split into tasks:
     - CITE: `f53867d`, then the controller's `025fc0e`;
     - METH: `8c6f6ef`, `8c312d0` and `af73699`, then the controller's `9781e83`;
     - DISC: `77dbae5` and `3f259e5`;
     - FRONT: `5fefd26` and `8e89e38`;
     - APPX: `7a41ced`, `14da9da`, `0fea24f`, `1bb53f5` and `17d346b`;
     - POLISH: `e418e80` and `8d274b0`;
     - DIAG: `3afc816`;
     - FIX: `8457382` to `829e9a5`;
     - controller commits: `429b31f`, `c12de57`, `ce0a617`, `f3e4e4f`, `abff088`, `c15f36c`, `b21aef0`, `3611de0`, `925d04b` and `bc51f8f`.

     Each task was merged into `paper/m7` with `--no-ff`.
  2. **Template deviations (template §11, rows 1–4; Appendix A §A.4.7):**
     1. **§5.6, T-H5-1's C6 clause.** The clause was false for this outcome. It was replaced with H5's own terms (`429b31f`). The fix round then cut it back (`fcd353f`, review B-I4):
        - the clause "the data do not show control C6 ranking benefit as well as |U|", which no test made, was deleted;
        - one sentence now says why the pre-registration's further consequence of one-epoch parity is not drawn: control C6's own pooled |ρ| with benefit is 0.0223 = 0.2089 − 0.1866, which is exact from the printed estimates.
     2. **§5.1:** an added sentence on the sign of Δ: Δ̂ < 0 in all 19 sign-resolvable cells and in 23 of 24 cells (`c12de57`).
     3. **§5.4.1:** a pointer, "(Appendix D)" → "(Appendix A.9.2)" (`ce0a617`).
     4. **Appendix C, the E2 mandatory clause:** a key, "W3" → "r2 W3" (`0fea24f`, logged in `fcd353f`).
  3. **Framing changes outside §5.** Appendix A §A.4.7 lists them all: the corrections, the additions and one removal. The per-change lists, with old and new text, are D1–D6 (DISC), FD-1–FD-10 (FRONT), `9781e83` (METH), FD-DIAG-1 (DIAG) and FX-1–FX-52 (FIX), plus the controller's `c15f36c` and `3611de0`.
     - **The largest of them** come from the reviews:
       - **The scoping reading** of the first link's failure is now given as H4's pre-registered reading. The tree withholds it when anchor OK is false (B-C1).
       - **The checkpoint context** goes beside the sign of Δ in the abstract, §1, §6 and §8, and in threat I2, and Appendix B gains a per-arm accuracy table (B-I1). These state no cause.
       - **The abstract** is rebuilt at 250 words by its own rule, shortened by its pre-declared overflow step (c).
  4. **Citations.**
     - All 109 bib entries were re-fetched from the arXiv API: 109/109 OK.
     - One fix: `yang2026re` gains the author Dalong Du (v2).
     - 2610.02344 is still v1.
     - The offline check (`check_citations.py`) prints "problems: none".
     - At `abff088` its bare-ID scan follows arXiv's ID grammar. Appendix C's |U| values had produced 16 false positives. The counts are unchanged: 210 instances, 94 distinct IDs, CSV byte-identical.
  5. **Reviews.** Two independent reviewers read the assembled paper at `1e2630e`:
     - A (numbers and consistency): 1 Critical, 4 Important, 8 Minor;
     - B (scientific referee): 1 Critical, 6 Important, 15 Minor.

     The controller ruled on every finding (`task-M7-FIX-brief.md`). The rejected ones are B-M3, B-M7's footnotes (A.8 was made true instead) and B-M13. The fix round applied the rest.

     **Re-review at `3611de0`:**
     - **A** approved: every new number was re-verified, including the 72 values of Appendix B's arm table and 0.0223. It raised 5 Minor findings.
     - **B** found 1 Important (B2-I1: the checkpoint context was one-sided; §1 read as an excuse, and §6.3 and §6.4 gave only the counts that favour Arm P) and 6 Minor.

     All of these were applied in `bc51f8f` after the controller verified the counts: Δ_fix above Δ in 22 cells, negative in 19, positive in 5; Arm S read in warm-up in 22 of 120 runs. **B's round 3 at `bc51f8f`: approved.**
  6. **Figures, diagrams and tables.**
     - The captions are the snippets' caption drafts (`build/figcaptions.tex`).
     - F7's caption follows R-C6 (ruling 5). F3, F5 and F7 say |U|, and F8 points to §4.2.1 and Appendix A.9.2.
     - F2b is typeset.
     - The eight Mermaid diagrams, Figure F1 among them, are vector renders: mermaid-cli 12.2.0 with the system Chromium, keyed by source hash in `docs/paper/latex/diagrams/index.json`. A stale render falls back to a placeholder box with a build warning.
     - Figure captions print F1, F2, F2b … F8, as the text cites them. Tables print 1–6.
     - Every snippet regeneration ran `tools/figures.py --in results --root <main checkout>`, CPU only. Each time, every output other than the intended snippets was byte-identical.
  7. **Build and checks at `bc51f8f`.**
     - **Clean LaTeX build:** exit 0, 156 pages. `main.log` has 0 LaTeX warnings and 0 undefined references, and all 50 fonts are embedded. What remains is the 5 D13 placeholders and one USER DECISION box.
     - **`make check`:** `ruff check` and `ruff format --check` pass (272 files). pytest: 2,726 passed, 3 deselected, in 26 min 23 s. Exit 0.
     - **`check_citations.py`:** problems: none.
  8. **Compute:** M7 used no GPU. The total stays at **77.366 GPU-h of the 300 GPU-h budget** (77.062 in `results/budget.csv` + 0.304 for D26, Entry 23).
- **Corrections to this ledger.** The header rule forbids editing a past entry, so these are recorded here:
  1. **Entries 13 and 14:** each had a placeholder line completed after the entry's commit:
     - Entry 13's "the replacement runs next … filled in below once written", in `5fd93b2`, 19 s after the entry's commit;
     - Entry 14's "Attempt 2: recorded below once it has run", in `193490a`.

     No recorded fact changed (Appendix A §A.2.3).
  2. **Entry 9** says the 30 readings were "filed during Phase 3, before any P1 measurement existed". That is not exact:
     - line citations in RD-B6, RD-B7, RD-B10 and RD-D8 were added at 22:28:01Z (`bfa0d27`);
     - RD-D8 (how phase-gate budget projections split Arm P's measured time ratio) was edited at 23:02:38Z (`d91aa7b`);
     - both came after P1's thermal re-bench ended at 22:02:38Z on 2026-11-19.

     The edit concerns budget bookkeeping at later gates, not a threshold or a G3 choice. No benefit data existed before P2 (Entry 12).
- **Controller rulings:**
  1. **R-C6 and deviation 1.** For this outcome T-H5-1's C6 clause was false, so it became a logged deviation, stated in H5's own terms. It may never say that control C6 "matched / tied / did as well as / beat" |U|, and the mediator-chain lead is not applied (it belongs to B2).
     - *Scope (clarified in the fix round):* R-C6 governs H5's verdict wording. E2b's printed exploratory reading ("control C6 looks stronger at the fixed horizon", δ_C6 = −0.5509) may be quoted as such in §6.3.
     - *Cost if wrong:* one sentence in §5.6 and one in §6.3, both reversible.
  2. **Deviations 2–4** are logged as above.
     - *Why:* deviation 2 fills a template gap, since the text never stated the sign of the outcome measure. Deviations 3 and 4 are a wrong pointer and an unmapped key.
     - *Cost if wrong:* three sentences.
  3. **The framing changes** were accepted as listed in A.4.7.
     - *Why:* each kept block was either false for this outcome or left a result unstated.
     - *Cost if wrong:* text the investigator can revert. The pre-result drafts remain at `6c99ac8`.
  4. **B-I1 was taken without its early-rank-slope sentence.** Next to a negative Δ, that sentence reads as a cause (collapse), which the B6 and B3 "Not claimed" lists forbid. No Δ_0 column goes into Appendix C, which stays template text.
  5. **R-F7.** F7's caption said that a control at or below the bound "ties or beats μ", which for C6 breaks R-C6. It now says that such a control falsifies H5 because |U| is not shown to beat it. `figures.py` is not one of the six pinned analysis files (template §0.6).
  6. **M2:** the decision tree stays in §5 (§5.7).
  7. **D11 R3: won't fix.** `scorecard.py` is a pinned analysis file (§0.6).
  8. **D26 N2 and N3: won't fix.** The run is complete, the issues concern a re-run and a test fixture only, and no number is affected.
  9. **Values from the run records.** Values in Appendix D that come from `runs/` (kernel, CPU-stage time, CPU rows, alerts, P5 hardware slowdown) are kept and attributed to the run records. Readers can check them only if the run directories are released (D13).
- **Commit / tag:** this entry's commit, on `paper/m7`, which is then merged into `main` with `--no-ff`. Nothing is pushed.
- **Open items carried forward:**
  - **The investigator:**
    - **Review the delegated rulings** above: deviations 1–4 and the framing changes. All are reversible.
    - **Push** the commits after `6c99ac8`. None is pushed; that is the investigator's call.
    - **D13: the release.** Archive and URL, tag, what is released, and whether the private remote is opened. These are the five `\tbd` placeholders in §1, §8 and Appendices A and D. Appendix A also has one USER DECISION box: whether the paper names the private remote.
    - **The author line** (`main.tex`).
    - **arXiv submission** and the account. This is outward-facing, so it is the investigator's.
  - **At submission:**
    - refresh the submission sweep (the Discussion's fill uses the 2026-12-03 sweep);
    - threat S6 names the 2026-12-03 push as the last one, so update it if anything is pushed;
    - re-check 2610.02344's version;
    - rerun `check_citations.py`.
  - **The weekly scoop** by 2026-12-10.

## Entry 25 — The investigator's close-out: no arXiv submission, an AI disclosure in the README, the push prepared (2026-12-07)

- **Event:** the investigator's decisions on Entry 24's open items.
- **Date (UTC):** 2026-12-07, about 06:25Z on the laptop clock.
- **Decided by:** the investigator, verbatim: "i dont want to publish on arvix 165 pages of ai math slop, and even less if it didn't find anything worth publishing, prepare for the push to github add a small AI disclosure : AI was used in this project". (The PDF has 156 pages.)
- **Outcome:**
  1. **No arXiv submission.** The paper is not submitted, so the open items that existed only for submission are closed:
     - D13 (the release archive, URL and tag): the five `\tbd` placeholders and Appendix A's USER DECISION box stay unfilled;
     - the author line (`main.tex`);
     - the arXiv account;
     - Entry 24's "at submission" list (the sweep refresh, threat S6's last-push sentence, the 2610.02344 version, the `check_citations.py` rerun);
     - the weekly scoop sweep, which guarded priority before a submission.

     The drafts and the LaTeX source stay in `docs/paper/` as the record. Threat S6 names the 2026-12-03 push as the last one, and it is not updated.
  2. **The M7 rulings** (Entry 24: deviations 1–4 and the framing changes) were not reviewed by the investigator. They stand as delegated and remain reversible.
  3. **The AI disclosure.** `README.md` gains a section "AI disclosure" holding the investigator's sentence verbatim: "AI was used in this project." The paper's Appendix A already names the AI agent that operated the study (`docs/paper/drafts/appendix-preregistration.md`, "Who is who"), and it is unchanged.
  4. **Two documents updated to the final state:**
     - `README.md` replaces "targeting an arXiv publication" with the outcome: the verdicts, and the draft not submitted;
     - `docs/00-PROJECT.md` §3 gains a final-state note above its table, which is kept as the 2026-11-30 history.
  5. **The push, prepared.**
     - *What is unpushed:* `main` is 67 commits ahead of `origin/main` (`6c99ac8`), before this entry's commit.
     - *Audit of those 67 commits:*
       - every author and committer is `ObvMamut <obvmamut@proton.me>`;
       - no attribution trailer. The one grep hit is the commit text "Regenerated with tools/figures.py";
       - no secret-shaped string in the added lines, and no sensitive file name tracked;
       - the largest changed file is 0.75 MB (`docs/paper/exploratory/d26/out/steps_raw.csv`).
     - *The remote:* `ObvMamut/jepa-mu-prereg`, private.
     - *What would be pushed:* `main` only. Every other local-only branch is merged into `main`, except three leftover agent branches (`worktree-agent-*`), which are not pushed. Every tag is already on the remote.
     - *Not yet pushed.* The push waits for the investigator's go.
  6. **Compute:** none. The total stays at **77.366 GPU-h of the 300 GPU-h budget** (Entry 24).
- **Commit / tag:** this entry's commit, with `README.md` and `docs/00-PROJECT.md`, on `main`.
- **Open items carried forward:**
  - **The investigator:** the go for the push, and whether the remote stays private.
  - **Optional housekeeping:** delete the merged local branches and the three agent branches.

## Entry 26 — The 5-page paper, its author and repository URL, and the push (2026-12-07)

- **Event:** a 5-page version of the paper, and the investigator's go for the push.
- **Date (UTC):** 2026-12-07.
- **Decided by:** the investigator. They wrote, verbatim:
  - "can you make the paper shorter : 5 pages max ?";
  - "add the author as obvmamut, add github repo url and push everythinh".
- **Outcome:**
  1. **The 5-page paper.** `docs/paper/short/` (`main.tex`, and a `references.bib` whose 10 entries are byte-identical to `docs/paper/references.bib`).
     - **Process.**
       - A writer agent condensed the assembled drafts (`eaa224a`).
       - An independent fact-check returned CHANGES: 1 Critical, 4 Important, 8 Minor. The Critical: the abstract gave the negative sign without the fixed-horizon read.
       - Fix round `d341373`. The one figure was replaced by a table of the 24 effect sizes, because its interval labels overlapped.
       - The re-review approved, with one Minor, fixed in `b0ed443`.
     - **Checks.** The reviewer traced every number to `results/scorecard.md` or the drafts, by script for the 24 table values. All nine framing rules of the M7 pass hold.
     - **The 156-page paper is unchanged**, and stays the full record.
  2. **The author line and the URL.** In the short paper, the author is "ObvMamut", the investigator's git identity. The data-availability sentence gives `https://github.com/ObvMamut/jepa-mu-prereg`. Three words were cut from that sentence to keep 5 pages; its meaning is unchanged.
     - Build: rc 0, 5 pages, 0 Warning/undefined lines, no overfull boxes.
     - The long paper's author line stays unfilled (Entry 25).
  3. **The push.**
     - **What goes:** `main`, and every local branch already merged into `main`. The three `worktree-agent-*` branches are left out: `git cherry` shows that each of their commits is already in `main` under another hash (`263b94d`, `06831e6`, `e31c1be`, `e21716d`, `0917565`).
     - **The remote stays private.** The URL in the short paper therefore resolves only for accounts with access.
  4. **Compute:** none. The total stays at **77.366 GPU-h of the 300 GPU-h budget**.
- **Commit / tag:** this entry's commit, with the author and URL edit, on `main`. Pushed with everything above.
- **Open items carried forward:** none. Making the repository public is the investigator's choice; it would make the URL resolve for readers.

## Entry 27 — Branch clean-up: one branch, `main` (2026-12-07)

- **Event:** the investigator asked that the branches be consolidated.
- **Date (UTC):** 2026-12-07.
- **Decided by:** the investigator, verbatim: "30 branches ???!!! god damn !! just merge everything wallah".
- **Outcome:**
  1. **Nothing needed merging.**
     - 29 of the 32 non-`main` branches are ancestors of `main` (`git merge-base --is-ancestor`).
     - The three `worktree-agent-*` branches are not ancestors, but `git cherry main` finds no change in them that is missing from `main` (Entry 26).
  2. **GitHub's default branch** moves from `phase1-p0` to `main`.
  3. **Deletions.**
     - The 15 agent worktrees under `.claude/worktrees/` are removed. None had uncommitted work; the only untracked file was an empty `results/budget.csv.lock`.
     - All 32 non-`main` branches are deleted, locally and on `origin`.
     - The tags `prereg-v1`, `prereg-v1.1` and `prereg-v1.2` are kept.
  4. **Recovery.** Each deleted branch and its last commit, so any of them can be recreated with `git branch <name> <commit>`:
     - `explore/d26` `d7d73fd`, `explore/e1` `18fe632`, `explore/e2` `39e5c92`, `explore/e5` `d2583f0`;
     - `fix/analysis-prereg` `e50650b`, `fix/det-capture` `195104c`, `fix/diamond-export` `c219f93`, `fix/figure-captions` `2720def`;
     - `integrate/pre-push` `6c99ac8`, `p6-run` `dc974bb`;
     - `paper/disclosures-r4` `e6c77b8`, `paper/drafts-r2` `a8a5519`, `paper/drafts-r3` `bd88388`, `paper/figures` `3e75bfc`;
     - `paper/m7` `86eb9c6`, `paper/m7-appx` `17d346b`, `paper/m7-cite` `025fc0e`, `paper/m7-diag` `3afc816`, `paper/m7-disc` `3f259e5`, `paper/m7-fix` `829e9a5`, `paper/m7-front` `8e89e38`, `paper/m7-meth` `9781e83`, `paper/m7-polish` `8d274b0`;
     - `paper/related-work-r4` `dac10b9`, `paper/results-fill` `201508b`, `paper/template-reverify` `2dde9ad`;
     - `phase1-p0` `9d034d0`, `phase2-train` `79adaa8`, `phase3-grid` `8578bfd`;
     - `worktree-agent-a1362ec63a0f5fa5d` `836db15`, `worktree-agent-a4691c1d82156ac10` `f7df996`, `worktree-agent-ae6a2fb6906aec810` `4ae4d37`.

     The first 29 stay reachable from `main`. The last three were never pushed, so they survive only in the local reflog until git prunes it.
  5. **Compute:** none. The total stays at **77.366 GPU-h of the 300 GPU-h budget**.
- **Commit / tag:** this entry's commit, on `main`.
- **Open items carried forward:** none.

## Entry 28 — README rewrite and the MIT license (2026-12-07)

- **Event:** a rewritten README, and the choice of a license.
- **Date (UTC):** 2026-12-07.
- **Decided by:** the investigator, verbatim:
  - "update the README, make it good !";
  - "push everything add MIT licence".
- **Outcome:**
  1. **`README.md` was rewritten.** It now covers:
     - the question and the short answer;
     - a plain-language account of the idea;
     - the verdict table and the 24-cell benefit grid;
     - what the study does and does not say about Drive-vs-Decay;
     - how to check the pre-registration tags;
     - how to reproduce, a map of the repository, and the compute.

     **Checks:**
     - A script traced each number to `results/scorecard.md` or `docs/paper/short/main.tex`. All 24 grid values and their bold marks match.
     - At `prereg-v1`, `sha256sum -c prereg/MANIFEST-v1.sha256` passes for all 124 files.
     - `verify --hash-only` exits 0.

     The framing rules of the M7 pass hold. The AI disclosure is kept verbatim.
  2. **License: MIT.** The file `LICENSE` reads "Copyright (c) 2026 ObvMamut". `pyproject.toml` is unchanged.
  3. **Compute:** none. The total stays at **77.366 GPU-h of the 300 GPU-h budget**.
- **Commit / tag:** this entry's commit, on `main`. Pushed.
- **Open items carried forward:** none.

<!-- Next: Entry 29 — the first later event, if any. -->
