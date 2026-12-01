# V5 report: analysis prereg-fidelity audit (main checkout at 5b64eab, read-only)

**Status:** DONE_WITH_CONCERNS

**Deliverable:** `/home/mamut/all/programming/JEPA-RESEARCH/.claude/worktrees/paper-drafts/docs/audits/2026-11-30-analysis-prereg-fidelity.md`.
It is new and untracked in the shared docs worktree, which the controller commits. No other file
was edited.

**Probes (synthetic only):**

- script: `/tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/v5probes/probes.py`
- outputs: `.../v5probes/out1.txt` and `.../v5probes/out2.txt`
- own-pass findings, recorded before reading the earlier report's §2: `.../v5probes/own-pass-findings.txt` (10:38Z)

## Counts

| | Count |
|---|---|
| Computational statements checked | 72 |
| Matches | 62 |
| Discrepancies | 8 |
| Not implemented | 2 |

| Severity of the 10 non-matches | Count | Audit rows |
|---|---|---|
| Can change a verdict | 1 | #4, H1's pass clause ignores the pooled point estimate |
| Disclosure only | 6 | #29, #33, #56, #57, #70, #72 |
| Cosmetic | 3 | #18, #24, #38 |

What the disclosure and cosmetic rows are:

- **#29:** H3b counts a 1e-9 gap as a tie, beyond RD-B9's scope.
- **#33:** H3 drops s_pooled = 0 cells and discards s* = 0 replicates under an unfrozen "Task 14" ruling.
- **#56:** the mediator slope skips non-finite RankMe snapshots silently.
- **#57:** the realized unstable-mode count is not reported per cell, and neither are its κ = 2 / t = 2 secondaries.
- **#70:** the budget-censored flag is not implemented.
- **#72:** the tree row-4 label always names C6.
- **#18:** H2's exclusion order.
- **#24:** "untestable after G3" wording.
- **#38:** the H4 mediation label is `uninformative` where RD-B7 says `undefined`; it cannot change the verdict.

**What else held.**

- No verdict is reachable through an order the binding texts do not sanction.
- Every threshold value and inequality direction matches.
- The stream keys, B, the draw order and the MC bands match.
- The pooling weights match: cells used, 9/6/9 on the full grid, renormalized over the defined domains.

**The verdict-relevant item (#4).** Probe P1 shows `confirm._h1_verdict` returning `pass` with
ρ_pooled = −0.025 and lower bound +0.01. It is reachable only if:

- two domains sit at ρ ≥ 0.5 while the third is ≤ −0.83; and
- the percentile CI lies wholly above that non-positive point.

No realistic grid producing it end to end was constructed.

## Against the earlier report's 11 (A1–A4, B1–B3, C1–C4)

| | Count | Items |
|---|---|---|
| Confirmed | 11 | all |
| Refuted | 0 | — |
| Factual correction | 1 | A2 |
| Characterization qualified | 2 | B1, B2 |
| Confirmed as code facts but not prereg discrepancies | 3 | C1–C3 |

- **A2.** The realized counts are computed per run, and κ = 1/t = 5 is in `results.csv`. What is
  missing is the per-cell mean and the secondaries.
- **B1 and B2.** prereg-v1 is self-conflicting or silent there; RD-B6 and RD-B7 resolve it rather
  than depart from it.
- **C1–C3.** They are 05/RD-B10 against ED §9, the outline and RQ §5, not against the prereg.
- **A1** (budget-censored flag) was **missed** by my own pass, because I scoped §10.7 as training
  protocol. I verified it after reading.

**Independence caveat.** The wave-3 context had already named the topics of A3, B3 and C4 before
my pass.

**New here: 6.**

- #29, #33, #38, #24, #56, as above.
- #9: the prereg's own rationale at pr:776–778 is false. Probe P10 makes audio's d constant on the
  full data, yet audio's replicate ρ* is defined in 400 of 400 replicates, so the point is
  two-domain and the CI three-domain. The code follows the rules as written. This is a disclosure
  item for the paper.

## Tests

**Result:** `tests/analysis` ran once, at 5b64eab: **362 passed, 1 deselected in 419 s, exit 0**.
The log is `.../v5probes/tests-analysis.txt`.

**How it ran:**

- `CUDA_VISIBLE_DEVICES= nice -n 19 .venv/bin/python -I -B -m pytest -p no:cacheprovider tests/analysis -q`;
- no other pytest was running, and MemAvailable was 21 GB.

**No writes to the main checkout:**

- `find -newer` found no new files outside `results/`, `runs/` and `logs/`;
- `git status` was identical to the session baseline;
- HEAD was still 5b64eab.

**Incident (no harm).** My first two "wait for no pytest" loops self-matched, because their echo
text contained the word. They ran about 3 min before I noticed and stopped them. They used no CPU
beyond `ps`.

## Concerns

1. **#4 needs U's fix before P7.** The controller has ruled provisionally (A3). U's branch was not
   audited.
2. **#33 is not frozen.** The "Task 14" degenerate-cell and replicate-discard rules applied by H3
   are not among amendment 1's 30 readings. Either freeze them by amendment or disclose them in the
   scorecard header beside RD-B9.
3. **#57 and #70 need a ruling.** Both are promised reporting items with no code path, and adding
   them is a change to analysis code under the P4 HEAD-freeze. The controller should rule before
   P7.
4. **#72 / B3: the tree-row-4 label prints a false C6 sentence when another control decides.**
   Covered by the provisional ruling; the code fix is in progress.
5. **The existing tests pin the code's own readings.** They cannot catch a reading that departs
   from the prereg, such as #4. Prereg-level tests (probe-style) would.

**Requests to owners** (also in the audit's §5):

| Owner | Request |
|---|---|
| U | #4, #72; #29 (disclose or compare exactly) |
| V1 | disclosure sentences for #9 and #33 |
| V2 | appendix-preregistration entries for #9, #29, #33, #56, and for B1/B2 as RD-B6/RD-B7 gap-fills |
| Controller | rulings on #57 and #70 |
