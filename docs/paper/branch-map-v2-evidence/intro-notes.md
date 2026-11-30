## Why this framing (note for the reader; not paper text)

1. **The problem comes first, the theory second.** Theorists and practitioners both feel one
   pain: they cannot tell in advance whether pretraining will help. Opening with it gives both
   readers a reason to continue. The binding headline (decision-memo change 8) still governs what
   the paper claims. The first contribution is the external-validity test. The gauge survives
   only as a corollary paragraph marked for B1 with both links held in every domain, and even
   there it carries the dimension limit. The gauge is introduced as a hypothesis ("this paper
   tests whether"), never as a finding, so the opening reads the same under every framing.

2. **The cost argument is about the controlled comparison, not one run.** The task brief put the
   problem as "spending compute to find out is expensive". At hours-scale a single pretraining run
   is cheap, and the project's own threats section says the gauge must never be sold as compute
   savings (outline §7 item 1; `research-question.md` §2.4). So the draft puts the expense where
   it really lies. A trustworthy answer needs matched arms, tuning parity, a fair stopping rule,
   seeds and a fixed readout, all repeated per backbone. The study's own GPU-hours become the
   evidence for that cost. The decision a gauge changes is then backbone selection, which is
   exactly what the binding scope allows.

3. **The weaknesses are stated in the introduction, before any result.** The fourth paragraph
   states four of them:
   - the init-time scope risk (07 D9);
   - the log-additivity of the filed counts (r2 W4: a property of our initialisation, not of the
     theory);
   - the saturation of 10 of 24 cells;
   - the dimension fact: within every domain |U| orders the cells as n_data · n_pred does, so
     exploratory analysis E1 cannot reach its margin on this grid (P0 facts, computed 2026-11-30
     in `exploratory-plan.md`).

   A reviewer who finds a weakness the authors hid stops trusting the paper. One who finds it
   already stated reads the null framings as designed outcomes, not excuses. In a pre-registered
   paper this matters twice over: an admission made before the results cannot have been fitted to
   them. The dimension fact is why every positive framing says "μ's count, which at our
   initialisation orders cells as their mode dimension does, ranks benefit", and why none implies
   stability content beyond dimension.

4. **Every "first" is scoped, and two absolute claims were left out on purpose.** Earlier drafts
   of the outline and the abstract called Drive-vs-Decay "the field's only quantitative JEPA
   dynamics theory". They no longer do (outline Flags 4 and 5).
   - Our own related-work section cites a deep-linear JEPA dynamics analysis (arXiv:2407.03475,
     fetched 2026-11-30: "How JEPA Avoids Noisy Features…"), so "only" would be refuted by our own
     bibliography.
   - The project documents also say "no predictive theory of domain fit exists", but
     arXiv:2603.22649 and arXiv:2609.35473 both propose domain-fit accounts. The draft therefore
     describes what those accounts do and do not do.

   "To our knowledge" marks every priority claim, and each of those claims rests on the gate-4
   scoop sweep, which must be re-run at submission.

5. **One block branches; the contributions do not.** If alternatives were spread through the
   text, the M7 edit would invite drift toward whatever the results flatter. That is what the
   narrative pre-registration (outline §0, §4) exists to prevent.
   - The outcome block after "The realised outcome is the following" holds one alternative per
     framing of `branch-map-v2.md`: a headline, B7, the chain clauses and the H3 framing. Each is
     written to stand beside the others, so the old B3–B7 preamble ("the bridge is not
     established as a whole"), false beside a confirmatory pass, is gone.
   - The contribution list says "each of the following", so no count changes with the outcome.
   - Branch-free contributions keep the paper citable on its worst framing, through the test,
     the grid, the protocol, the methodology and the release.
   - The one claim that needs a positive result, the gauge, is quarantined in its own marked
     paragraph.

6. **The citations are few and chosen.** An introduction is not a related-work section. Four
   negative results from four domains show the problem is general. Two pre-JEPA ImageNet papers
   show the question is old, which pre-empts "this is a JEPA-specific worry". One or two citations
   per tool class (metrics, transferability, domain-fit accounts, pre-training-time scores) show
   why no existing tool answers the question. Each methodological requirement in the second
   paragraph carries the paper that showed what goes wrong without it.

7. **Facts and placeholders are kept apart.** Some numbers are already on record, so they are
   stated plainly: design facts, dates, the hardware, the CPU cost of μ, the P0 saturation count,
   the within-domain agreement of |U| and f, and the dimension fact. Anything the grid produces
   is a `[[TBD]]`, including the total GPU-hours, because the grid is still running. No interim
   number appears, because quoting one would anchor the M7 text to a reading the protocol says is
   powerless.

8. **Figure 1 carries the credibility argument visually.** The timeline puts the freeze (18
   November) before the first GPU training run (19 November), and amendment 1 before the first
   grid run (20 November). At this scale, a reader's first question is "was this decided before
   the data?", and the figure answers it before the methods section does.

9. **The outcome sentences changed on 2026-11-30, before any result** (wave 3; review r2 F1, F2,
   F3, X1, O1, O2, W2 and W4; the coordinator's corrections on H3's statistic and on the dimension
   fact). The change is a framing change only: the verdict rules are frozen. The reviser read no
   interim report and no result value.
