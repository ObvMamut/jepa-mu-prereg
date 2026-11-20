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

<!-- Next: Entry 11 — amendment 1 approved and filed (prereg-v1.1), 05:414-419. -->
