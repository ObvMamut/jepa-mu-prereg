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

<!-- Next: Entry 17 — P4 complete (or its first failure). -->
