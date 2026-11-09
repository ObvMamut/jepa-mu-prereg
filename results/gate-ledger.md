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
  into spec; gate ledger`. It is based on `09b8d7f` (docs(03): candidate-pool review
  fixes round 1). There is no tag, because this is not G1.
- **Open items carried forward:**
  - **H2 is decided in advance at the D6 init** (07 Flag 23; 04 Flag 9). With θ\* = 0,
    every primary cell has `frac_unstable` > 0, so H2 predicts "positive" in all 24 cells.
    Its balanced accuracy is then 0.5 in every two-sign domain, so H2 fails unless it is
    declared underpowered. The rulings were written in as given. Any remedy amends binding
    text, so **the user must decide it before G1.**
  - **P0 CPU time** is ≈ 2.5 h single-threaded (pessimistic), against the plan's "under
    1 h", with 0 GPU-h (07 Flag 21).
  - **P5 budget risk:** at Table 11's rates, experiment-design row 10 becomes ≈ 90 GPU-h
    instead of 43 (+47 h, ≈ 224 h planned). It is ≈ 236 h if the scratch runs in row 11
    scale too. That is above the 180 h target but within the 240 h cap and the 300 h
    budget. G3's pilot-budget trigger decides.
  - **The init-gain smoke runs** scale only `in_proj` and `out_proj` (upstream tabular
    scales every ≥ 2-D predictor parameter). LayerNorm makes the realized output scale
    roughly as g, while μ's linear path scales as g² (07 Flag 22; 02 Flag 10).
  - **Still open, not on the checkpoint's list:** 07 Flag 19a (research-question.md:57,
    "equivalent knobs on μ") and Flag 19b (research-question.md:62, "plus
    CIFAR/STL/ImageNet I-JEPA"). Each needs a user ruling or a marked gloss before the
    paper quotes it.

<!-- Next: Entry 2 — G1 (μ freeze + pre-registration), appended by P0 (05 §5.1 step 5). -->
