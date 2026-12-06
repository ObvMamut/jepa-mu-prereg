# Draft — §8 Conclusion

**Status.** Assembled at M7 on 2026-12-06 from the pre-result draft (`6c99ac8`, pushed). That
draft was written on 2026-11-30, before any result, as an opening and a closing paragraph shared
by every outcome and, between them, one paragraph per framing of `docs/paper/branch-map-v2.md`;
it stays in git history as the record of what was written before the data. This version keeps the
framing the decision tree resolved to (results-template §11): headline **B6**, **B7** (the
"scoring only" case: 19 cells resolvable, no domain scored), **B3** with its conditional "if anchor
OK is false or could not be evaluated", naming time series, audio and tabular, and **B5**. Every
other alternative and every marker is gone.

*M7 fix round* (2026-12-06, task M7-FIX, after the two whole-paper reviews `review-M7-A.md` and
`review-M7-B.md`; the controller's rulings, recorded in Appendix A.4.7 and gate ledger Entry 24).
The sign sentence opens "At the pre-registered checkpoints," (B-I1). B3's two sentences now read
as one statement with the H4 label: "H4 reads such a failure as a scoping null, that the theory or
our initialisation-time estimator does not transport there, and the design cannot say which. The
anchor check did not pass, so we report the failure as H4's verdict only, not as the tree's scoping
result, and an implementation fault is not made less likely." (B-C1, B-I3, A-M4).

**How it was assembled.** In the pre-result draft's order: the opening paragraph with both
confirmatory verdicts; the B6 paragraph, joined to the opening because its "needs both" refers to
the two hypotheses just named (none of its conditionals holds: they need a pass, or the chain held
in every domain); the B7 paragraph, without a cause conditional (both need fewer than 12 resolvable
cells); the B3 sentence with its anchor conditional; the B5 sentence; and the closing paragraph.

**Where the numbers come from.** The verdicts and H4's link verdicts: `results/scorecard.md`
(Verdicts table; H4 table, L1 and L2 "fails" in every domain). H2's counts: the scorecard's H2 line
("19 sign-resolvable cells (12 needed); scored domains: none (2 needed)") and its H2 table (every
domain "excluded (edge)"); that every resolvable cell has the same sign is the scorecard's signs
table (all 19 "−") and gate ledger Entry 22. The GPU-hours: 77.366, which is `results/budget.csv`'s
77.062 (Entry 21) plus D26's 0.3040 (Entry 23, ruling 2).

**Passages changed beyond filling:**

- The B7 paragraph said that too few *cells* were sign-resolvable, and that a sign test at this
  scale needs more seeds per cell. Neither is true here: 19 cells resolved, against 12 needed, and
  H2 is underpowered because no domain could be scored (the edge rule). The first sentence now
  says "too few domains could be scored", and the second states the edge rule's reason, in the
  wording of §5.3, in place of the seeds sentence, which would imply a noise limit that B6's "Not
  claimed" list forbids unless a B7 noise variant applies.
- "(Table [[TBD]])" in the closing paragraph is "(§5)": the paper has no scorecard table, and §5
  reports the verdicts.
- **Added by the controller's ruling of 2026-12-06 (FD-8):** the B7 paragraph ends "JEPA's
  frozen-probe benefit was negative in 23 of 24 cells, including all 19 sign-resolvable cells.",
  the fact that results-template deviation 2 added to §5.1 (`c12de57`; scorecard signs table),
  with the same numbers and the same sentence as the abstract and §1.

These are framing deviations FD-2, FD-3, FD-4 and FD-8 of `task-M7-FRONT-report.md`; the
controller accepted or ordered each on 2026-12-06 (Appendix A.4.7, gate ledger Entry 24).

**One placeholder is left:** "[[TBD: archive and URL]]" in the closing paragraph. No archive or URL
exists yet; whether the remote is opened and a supplement shipped is decided at submission (D13).

**Citations.** None. A conclusion restates what the paper has already supported, so every source
is cited where its claim is made (§1, §6, §7).

---

## 8. Conclusion

We asked whether a quantity from JEPA theory, computed on a CPU before any training, can say where
JEPA pretraining will pay off, and we fixed every prediction before the first training run. Of the
two confirmatory hypotheses, H1, that μ's unstable-mode count |U| ranks the benefit within
domains, was falsified, and H2, that its unstable fraction f predicts the benefit's sign, was
declared underpowered. The pre-registered positive result needs both, and it was not reached: the
results are mixed.

Too few domains could be scored for H2 to give a verdict (19 of 24 cells sign-resolvable, in 0
scored domains), so we make no claim about predicting the sign of benefit. In each domain the
sign-resolvable cells all had the same sign, so the edge rule excluded the domain. At the
pre-registered checkpoints, JEPA's frozen-probe benefit was negative in 23 of 24 cells, including
all 19 sign-resolvable cells.

In time series, audio and tabular, the count failed the chain's first step: it did not rank the
realised early collapse. H4 reads such a failure as a scoping null, that the theory or our
initialisation-time estimator does not transport there, and the design cannot say which. The
anchor check did not pass, so we report the failure as H4's verdict only, not as the tree's scoping
result, and an implementation fault is not made less likely.

The benefit grid was dominated by backbone × dataset interactions. Our filed counts are additive in
log at this initialisation, so they cannot follow it. In our grid the backbone question has to be
settled dataset by dataset, and it needs an account that can express interactions.

The pre-registered scorecard is H1 falsified, H2 underpowered, H3 falsified, H4 failing at both
links in every domain and H5 falsified (§5). Whatever the verdicts, the study leaves the same
things behind [[TBD: archive and URL]]:

- the controlled 24-cell pretrain-versus-scratch grid with every seed, to our knowledge the first
  that spans several domains and filed its predictions before training (§6.1 states the search);
- the filed μ predictions with the code that recomputes them;
- the singular-value logs of every pretraining run;
- the gate ledger.

It also shows that a pre-registered, multi-seed test of a dynamics theory fits on one 4 GB laptop
GPU, within a 300 GPU-hour budget, of which it used 77.366 GPU-hours.

---

## Why it's written this way

*A note for the investigator, not paper text. Written before any result; it explains how the
pre-result draft was designed, and it is unchanged at M7.*

1. **Both verdicts first, then short layered sentences.** The outline gives the conclusion two
   jobs: the scorecard summary and the release pointers (outline §3.1, row 8). The opening states
   H1 and H2 whatever they are (pr:1933-1934; r2 F1). Each later sentence answers one layer of the
   verdict in the framing's own words from `branch-map-v2.md`, and the closing paragraph carries
   what holds under every outcome. A reader who skips to the end gets the verdicts and the
   deliverables without meeting a new claim.
2. **No new claim and no new citation.** A conclusion that says something the Discussion did not
   support is the most common place for overclaiming to hide. Every sentence here restates a
   sentence of the matching `discussion.md` block in fewer words.
3. **The positive paragraph keeps both of its caveats.** B1 states the dimension fact and ends on
   "predicts, not … for the theory's reasons". The caveats (threats C1 and C6, and the dimension
   fact fixed before any result) belong to the result, not to a limitations section the reader may
   skip. A success paragraph without them would claim more than the design can show.
4. **The null sentences end on what still stands.** B3 ends on the scoping map, B4 on what a
   practitioner learns, and B7 on what the next study needs. B4 says "we find no support", not
   "ruled out" (r2 O2): six to nine cells per domain cannot show absence.
5. **The same layers in four files.** The abstract, introduction, discussion and conclusion use
   the same markers and the same layer order. Whatever the scorecard says then selects the same
   framing in all four, and they cannot drift apart.
6. **"To our knowledge" appears once, with a pointer to the search.** It points to §6.1, where the
   search and its limits are stated, so that the hedge refers to something a reader can check.
