# O-report: adjudications of the five Methods-refresh conflicts (2026-11-30)

**Status: DONE_WITH_CONCERNS.** All five conflicts are classified (a). One extra finding,
ADJ-1b, is escalated as (b). The concerns are listed at the end.

Worktree: `/home/mamut/all/programming/JEPA-RESEARCH/.claude/worktrees/paper-drafts` (branch
`paper/drafts-r2`, HEAD `a24e174`). Nothing was committed or staged.

## Files edited (only these)

- `docs/architecture/99-redteam-report.md`: a new final section, "Adjudications 2026-11-30
  (paper-drafts review)", appended after §10.5, which is the end of the file on this
  branch. It holds ADJ-1, ADJ-1b, ADJ-2, ADJ-3, ADJ-4 and ADJ-5. No existing line was
  changed.
- `docs/architecture/03-data.md`: the §1b.3 preamble was rewritten, and Flag 42 was added.
- `docs/architecture/07-mu-estimator.md`:
  - D4 gains a dated post-P0 bullet, and the D4/D5 note says "partial" instead of "small";
  - the symbol-table row for s_eq/t_eq and the D9 I.8 heading now give both statuses, and
    D9 gains a *Status* bullet;
  - Flags 41 and 42 were added.
- Not edited: `prereg/`, 06 (see ADJ-5), 05, and any paper draft.

## Per conflict

### 1. Config-layer scope — (a), ADJ-1
- **Binding reading: RD-C4** (am1 l.264–270), which the user approved with amendment 1 at
  Entry 12; the readings were confirmed under the delegation in Entry 9.
  - Literal A05 (pr l.2083–2089) contradicts itself. It says "every field except lr", yet
    the derived layer holds "the sweep winner; cap_S", values that "exist only mid-grid".
  - RD-C4 resolves this: sweep-point lr and the anchor's 1e-3 are frozen.
- **The implementation complies.** Checked read-only:
  - `grid._cell_runs`, `resolve.required_derived` and `merge_derived`, and
    `sweep._prepare_derived`;
  - the committed configs: sweep lrA has `lr: 0.0003`, finals have `lr: null`, and the p6
    anchor has `lr: 0.001`;
  - all 366 grid configs have `compute_cap_gpu_s: null`;
  - 120 derived files (P2 90, P3 30): 36 P finals, 24 S sweep points and 60 S finals, none
    for a P sweep, an anchor or Arm R.
- **No edit was possible in the allowed files.**
  - 05 §3 l.234–239 and 06 §7.3 l.891–894 restate literal A05. They need a pointer to
    RD-C4.
  - 05 is outside the file list. 06 should wait for `fix/det-capture`, whose Flag 28
    append at the end of 06 would collide with a new flag.

### 1b (extra, found while checking 1). The derived-sha256 record location — **ESCALATE**, ADJ-1b
- **The deviation.**
  - pr l.83 defines "Ledger" as `results/gate-ledger.md`. A05 (pr l.2085–2087) says each
    derived sha256 "is recorded in the ledger when written" and that PF07b checks "against
    its ledger record".
  - As built, `runner.sweep.write_derived` records the sha256 in `results/derived.csv`, and
    PF07b checks that file.
  - The gate ledger holds no derived sha256. It only cites the commits that hold the
    derived layer (Entries 15 and 16).
  - The choice was an engineering one: phase-2 digest 06 K9 and phase-3 digest D G-11. It
    is not one of am1's readings, and I found no user ruling on it.
- **The runs it touches.**
  - Every run with a derived file: P finals, S sweep points and S finals. That is 120
    files so far.
  - P4 and P5 will add more.
- **Could it have influenced a result?** No. Where a hash is kept changes no value, the
  derived values are write-once and re-derivable, and PF07b is equally strict.
- **The user is asked** to choose between two options:
  - record a reading that `derived.csv`, cited by the gate ledger, is the "ledger record";
  - transcribe the derived sha256s into the gate ledger.
- **The paper.** Methods l.1041–1042 repeats "recorded in the ledger". Do not finalise it
  until the user rules.

### 2. 03 §1b.3 — (a), ADJ-2
- **The binding text** is pr §10.7, "The validation split" (l.1977–1981). Its per-domain
  rules are the ones 03's own table and §4 use:
  - a stratified 10% of the published train split for time series and the anchor;
  - the official lists for SpeechCommands;
  - an 8-speaker block for AudioMNIST;
  - 90/10 of the 80% pool for tabular.
- **The implementation and manifests comply.**
  - `speech.py` uses `validation_list.txt`.
  - `audiomnist.speaker_split` gives 12/8/40 speakers.
  - The `split_counts` are sc35 9,981, audiomnist 4,000, forda 360, adult 3,907 and
    cifar100 5,000.
- **Edit.** The preamble now lists the val rule by what each source publishes, and 03 Flag
  42 records it.

### 3. 07 D4 against the filed δ_dec — (a), ADJ-3
- **The binding text** is pr §4.1's D4 row and §4.4. They pin the rule and file δ_dec with
  no threshold and no expectation. The code computes and files it, and no analysis module
  reads it.
- **What is wrong.** "Nearly true" was a pre-P0 rationale in a spec, not a pin.
- **The filed values** are one per dataset:
  - Jannis 0.031 and Helena 0.043;
  - Adult 0.161, FordA 0.180, ElectricDevices 0.215, SC 0.265, AudioMNIST 0.306 and
    PenDigits 0.360;
  - the anchor 0.475.
- **Edit.**
  - 07 D4 gets a dated post-P0 bullet: the values, the rule unchanged, and the disclosure
    in threat C6.
  - The bullet explicitly does not compare δ_dec with the Table 6 commutator, which is a
    different measure.
  - The D4/D5 note says "partial", and 07 Flag 41 records it.

### 4. The I.8 readout — (a), ADJ-4
- **The binding reading: an exploratory secondary**, with no threshold and no verdict. It
  never enters `trigger_fires`, the smoke pair, θ* or H1–H5.
- **The sources.**
  - The user's P0 decision of 2026-11-18T16:05:06Z (pr §16.3), recorded in pr §7, §10.6,
    §13's closing paragraph and §15 C2.
  - am1 RD-B8 and 04 §7.5.
  - "Report-only" is the earlier 2026-11-09 label. Its exclusion list stays binding.
- **The implementation complies.**
  - `robustness.frac_eq` gives a Spearman and a CI with no verdict.
  - The scorecard labels it exploratory.
  - The trigger reads `frac_unstable`.
- **Edit.**
  - The 07 symbol table and D9 heading give both statuses.
  - A D9 *Status* bullet says how to read the remaining "report-only" labels.
  - 07 Flag 42 records it.
  - pr §13 stays as filed.

### 5. 06 §6.2 and the non-deterministic-op record — (a), by the user's ruling (ADJ-5)
- **No binding text requires the record.** I checked pr, am1 and rank 1–4: pr §14 covers
  only the μ pipeline's determinism.
- **It was an implementation-vs-spec defect**, already put to the user and ruled at Entry
  16 ("Fix during P4, no amendment", an evidence fix).
- **The reading that follows from the ruling:** the record is `child.log` for P1–P4 and
  `events.jsonl` from P5 on.
- **The runs it touches.** Grep of every `runs/*/child.log` and `events.jsonl`:
  - The message is in every Arm P run and every B1 Arm S run. It is in no B2 or B3 Arm S
    run, no Arm R run and no CPU row.
  - By phase: P1 43/61, P2 66/162, P3 22/54, and P4 3 of 3 so far.
  - A resumed run has one line per attempt.
  - There is no other determinism message anywhere, and 0 determinism events.
- **Could it have influenced a result?** Not through the record.
  - The fix's CPU before/after check is bitwise.
  - The SDPA measurement found all 34 grid attention shapes bitwise identical.
  - P1's pilot shapes are unmeasured, but P1 has no `results.csv` row, so it enters no
    H1–H5 statistic.
- **No 06 edit, as instructed.** 99 gives the sentence to add to 06 §6.2 once
  `fix/det-capture` merges, with a 06 flag.

## Concerns

1. **There will be a merge conflict in 99.**
   - `fix/det-capture` appends §10.6 (item 45) at the end of 99. On `paper/drafts-r2`, 99
     has no §10.6: it ends at §10.5, so "after everything else" means the same end of file.
   - Both branches add text after the same last line, so git will report a conflict.
   - The fix is trivial: keep §10.6 first, then "Adjudications 2026-11-30".
2. **Conflict 5 is a judgement call.** I classed it as (a) because nothing above 06 requires
   the record and the user already ruled at Entry 16. If 06 itself counts as the binding
   text, it is (b), already escalated and ruled. ADJ-5 says so and carries the facts an
   escalation would carry.
3. **Follow-ups not done (outside the file list):**
   - the RD-C4 pointers in 05 §3 and 06 §7.3;
   - the 06 §6.2 sentence and flag after the merge;
   - Methods l.1041–1042, pending ADJ-1b.
4. **Process deviation (disclosed).** One shell command accidentally included
   `python3 -c 1 2>/dev/null`: the system Python, no imports, no output, no CUDA. This breaks
   fleet rule 4. No other Python ran.
   - All other inspection used `grep`, `awk`, `jq`, `sed` and `git`, read-only.
   - Nothing was written to the main checkout.
   - There was no GPU use, no network access and no commit.
   - One scratch file was written: `.../scratchpad/detsurvey.txt`.
5. **No citations were added.** No arXiv ID or DOI appears in any edit. The Table 6 value is
   relied on only through 07, as before.
