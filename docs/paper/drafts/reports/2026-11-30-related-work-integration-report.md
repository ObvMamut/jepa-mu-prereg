# Q-report: related-work addendum integration (2026-11-30)

**Status: DONE_WITH_CONCERNS.** One file edited:
`/home/mamut/all/programming/JEPA-RESEARCH/.claude/worktrees/paper-drafts/docs/paper/drafts/related-work.md`
(+203 / −43 lines per `git diff --stat`). Nothing committed. No other file touched. (Also modified
in the worktree, by other agents: `docs/architecture/03-data.md`,
`docs/architecture/07-mu-estimator.md`; and untracked: `docs/paper/drafts/abstract.md`,
`docs/paper/latex/`.)

**Counting basis.** The addendum's 20 lettered items split into 22 units, because 2.1-b and
2.5-a each propose two papers. **Integrated: 13. Dropped: 9.** Re-verified: **19 abstracts** in
one `id_list` request, plus **2 searches**.

---

## 1. Integrated, and where

| Unit | ID | Where in `related-work.md` | How it was adapted |
|---|---|---|---|
| 2.1-a | 2611.35007 | §2.1, end of the scope paragraph | Reworded to the abstract. SVReg is the paper's *own* new variance-floor regulariser, not SIGReg; SG and distributional regularisers "often yield poor latent geometry"; SVReg learns a "smooth" map (not "smoother"). Closing sentence: what a JEPA retains depends on how it avoids collapse. |
| 2.2-a | 2609.35473 | §2.2, after EchoJEPA (the mirror case) | Abstract claim, with "full labels, both frozen probes" added. The Table 2 sentence follows the addendum's full-text read: both decoder configurations; three of the other four methods also end above the no-SSL baseline, and only MAE ends below it. Labelled "our reading of a single-seed table". |
| 2.2-b | 2611.18868 | §2.2, after lung ultrasound | Matches the abstract: MAE leads JEPA *and contrastive learning* in mean AUPRC in 9/9 frozen comparisons; rankings depend on protocol, comparator set and probe loss. |
| 2.2-c | 2609.32928 | §2.2, after SLICES | Kept. It gives the one JEPA-vs-matched-supervised benefit with an interval in 1D signals: resolved on one dataset (interval excludes zero), not established on two WESAD protocols. |
| 2.3-a | 2611.21596 | §2.3, after λ-JEPA | Reworded: the BN projector "removes" the shared component (the addendum had "hides"). Added that its mechanism concerns regularisers after a projector, not our EMA teacher. Kept the C6 one-epoch link. |
| 2.3-b | 2609.35473 (App. B.3) | §2.3, after SADL | The sentence names the appendix. Narrowed "our time-series and audio cells" to time-series only, because the audio cells are a 2D token grid, not a 1D patch sequence. |
| 2.3-c | 2605.27734 | §2.3, after the H4 sentence | "Up to logarithmic factors" added from the abstract. "Bounds the benefit" became "quantifies the benefit" for that family. |
| 2.3-d | 2402.11337, 2609.35473, 2603.16281 | §2.3: "Two" → "Three further accounts"; "Neither" → "None of the three" | The TinyImageNet numbers come from the abstract (55% vs 45%). Laya is described as *hypothesising* the artifact bias. The addendum's C2 sentence ("the reason C2 exists") was rewritten: C2 tests only the **label-free** part of the spectrum objection, and where the label signal sits in the spectrum needs labels, which no frozen control measures. Also fixed the "pretrain-versus- scratch" line break. |
| 2.4-a | 2402.11337 | §2.4, after "precedent, not a competitor" | "Pre-training-time" was not asserted (the abstract does not say "before training"). It is framed as asking the question of the pretraining configuration itself. Added from the abstract that the benefit of masking varies with mask shape, ratio and dataset. |
| 2.4-b | 2609.35473 (§5.3) | §2.4, after-training class, after kakati | All three required characterisations are present: computed on the **trained, frozen encoder**; target is CER, "an absolute error rate, not a benefit over training from scratch"; the abstract's "only family to benefit from pretraining on real handwriting" = the **synthetic-to-real change of pretraining data, not pretraining against none**. |
| 2.5-a (first) | 2611.18914 | §2.5, after "published domain by domain" | Its comparator is a gradient-boosting baseline, not the same encoder from scratch. The text says so and draws the scope contrast: whether pretraining helps *this network*, not whether it is the best tool. |
| 2.6-a | (revision) | §2.6, opening | **Required correction.** "Rarely discussed in ML" became "no longer rare". R9 was re-run (133 hits, same as the addendum). The query, date, the keyword counts and the not-a-census caveat are in footnote `[^prereg-count]`. |
| 2.6-b | 2611.04338 | §2.6, moved into the "limits" passage of the second paragraph | The addendum's "We report our amendment in those terms" was **not** used. Methods does not use that taxonomy, and amendment 1 is a planned Stage B, not a defect repair. The text instead ties the paper's point (registered code makes code defects protocol defects) to the amendment rule that Methods §4.2.11 does state. |

### Other edits in the same file

- **Status block.** Rewritten so that the 2026-11-18 statements read as the state at that date. Added a "Revision of 2026-11-30" paragraph.
- **Provenance block.** Added "Additions of 2026-11-30": the fetch time, the 2609.35473 full-text exception, and the 10 new keys.
- **§2.2.** Removed "the largest cross-architecture study to date" for 2609.31680. It is an unsupported superlative; it is recorded in the status block.
- **§2.4 opening.** "That difference is the axis on which this study is novel" became a comparative statement: what separates μ *from the work cited* is the pairing of before-training timing with the pretrain-vs-scratch target.
- **§2.5.** The existing "to our knowledge … first controlled benefit grid that spans several domains and files its predictions before any training" now has footnote `[^grid-search]`, which states the search (query, date, 8 hits, none qualifies, re-run at submission).
- **§2.6 freeze paragraph.** `[TBD-FREEZE]` is filled and the tense changed to past, from Methods §4.2.11: 18 Nov 2026, tag `prereg-v1`, private remote, receipt 2026-11-18T19:28:02Z, plus the amendment-1 second stage. Added the Methods-stated limit that the receipt time is self-reported until the remote is public. *This goes beyond the addendum.* I made it because the intro already states the freeze as fact, and the old text said "will be".
- **Positioning summary.** Rewritten to match the intro:
  - a theory of benefit exists for a synthetic grammar (2605.27734);
  - scope: EMA class and frozen-probe benefit, with no carry-over to SIGReg by default;
  - the backbone-aware candidate mechanism, tested on our own grid;
  - domain-fit accounts are "qualitative or empirical, decided one application area at a time, mostly choose between SSL objectives" (mirrors intro ¶2);
  - mask recoverability as the closest pre-training-time instrument (images and video, best mask within JEPA);
  - the R² gap belongs with the after-training metrics;
  - "to our knowledge … first" for the grid, tied to the §2.5 search (mirrors intro contribution 2);
  - pre-registration "no longer rare", with the predictions registered as hashed, re-computable files in a two-stage freeze with external timestamps (intro contribution 3). The ledger is omitted because §2 never discusses it.

## 2. Dropped, and why

| Unit | ID | Reason |
|---|---|---|
| 2.1-b (Laya) | 2603.16281 | Dropped *at §2.1 only*. The "SIGReg reaches our modalities" point is already carried by LeNEPA (2607.00958, a SIGReg time-series model in §2.2). Laya is integrated once, in §2.3 (2.3-d), where it does more work. |
| 2.1-b (LeCellModel) | 2611.30955 | Padding. Single-cell gene expression is far from our domains, and it adds nothing to the scope argument that 2611.35007 does not make concretely. |
| 2.2-d | 2611.08199 | Padding. §2.2 ¶1 already establishes that benefit is conditional, with six citations, and the split-dependence point duplicates lung ultrasound (2609.16551). It is also not a JEPA study. |
| 2.2-e | 2611.27871 | Padding. JEPA-HITS (2611.02489) already provides the untrained-baseline positive in measurement time series. Simulated quantum dynamics is remote from our domains. |
| 2.2-f | 2606.13315 | Padding. It is imaging, outside our domains, and its objective-to-task alignment point duplicates 2603.22649 and 2610.13237, which are already in the paragraph. |
| 2.4-c | 2611.28777 | Padding, and the endpoint differs. Its claim is about *fine-tuning* generalisation in a synthetic setup, and our endpoint is a frozen probe. "Loss is a weak proxy" is already made, more directly, by 2610.35766 (the loss kept falling while readability fell). |
| 2.5-a (second) | 2611.36759 | It is in the same domain (EEG) as the existing precedent 2610.32067, and its abstract reports no seed or interval protocol, so it adds no control the precedent lacks. 2611.18914 alone shows the genre continuing in another domain. |
| 2.5-b | 2611.29876 | The addendum's own precondition fails. `methods.md` does not state that the probe reads the online encoder (only the spec does: `04-evaluation.md` around line 100, "No endpoint reads the teacher"). The confound is also an EMA of weights during *fine-tuning*, which our frozen-probe design never does. |
| 2.6-c | 2611.12141 | Padding. Its role, a citable pre-registered null near our area, is already filled by 2611.05577. Index-futures forecasting is not our task. |

## 3. Citations re-verified this session (arXiv Atom API, `id_list`, 2026-11-30T09:54:26Z, HTTP 200, 19/19 entries)

Every sentence I wrote about a paper was checked against its fetched abstract. For 2609.35473,
the Table 2 and Appendix B.3 claims rest on the addendum's full-text read. I did not re-fetch
the HTML full text, because fleet rule 5 limits network use to the API and `abs` pages.

| ID (fetched version) | Fetched title | Used? |
|---|---|---|
| 2611.35007v1 | The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps | yes |
| 2603.16281v2 | Laya: A LeJEPA Approach to EEG via Latent Prediction over Reconstruction | yes |
| 2611.30955v1 | LeCellModel: Interpretable Density Estimation over the Gene Expression Manifold | dropped |
| 2609.35473v2 | Handwritten Text Recognition Lives in the High-Pixel Variance Subspace | yes |
| 2611.18868v2 | SLICES: A Benchmark and Evaluation Framework for Self-Supervised Learning on Sparse ICU Time Series | yes |
| 2609.32928v1 | Phenomenon-Graph JEPA: Label-Efficient Representation Learning for Contactless Cardiorespiratory Sensing | yes |
| 2611.08199v1 | Do sEMG Foundation Models Improve Cross-Subject Generalisation? | dropped |
| 2611.27871v1 | World Models for Learning Quantum Many-Body Dynamics | dropped |
| 2606.13315v2 | Masked and Predictive Self-Supervised Pretraining for Brain MRI: Effects of Objective Design on Disease Detection | dropped |
| 2611.21596v1 | SADL: On the Demand-Supply Geometry of Representation Collapse | yes |
| 2605.27734v2 | Learn from your own latents and not from tokens: A sample-complexity theory | yes |
| 2402.11337v1 | Learning by Reconstruction Produces Uninformative Features For Perception | yes |
| 2611.28777v1 | Pretraining Representation Lottery Determines Fine-tuning Generalization | dropped |
| 2611.36759v1 | Benchmarking EEG Foundation Models for Decoding Alzheimer's Disease-Relevant Neural Dynamics | dropped |
| 2611.18914v1 | How Much Do Foundation Models Add to Gradient Boosting on Financial Event Sequences? | yes |
| 2611.29876v1 | Weight Averaging at Small Budgets Confounds Formula-Labeled Pretraining in Microstructure-Property Regression: A Pre-Specified Study with Post Hoc Rechecks | dropped |
| 2611.12141v1 | Do Time-Series Foundation Models Forecast Index-Futures Returns? A Preregistered Evaluation of Models, Metrics, and Input Representations | dropped |
| 2611.04338v1 | Patching the Protocol: A Taxonomy of Pre-Registration Repairs in LLM-Proposer Experiments | yes |
| 2611.05577v1 | Readable Is Not Steerable: Pre-Registered Tests of Physical Structure in Learned Fluid Representations | yes (already cited; re-checked for the §2.6 rewrite) |

**Searches.** Both used `export.arxiv.org/api/query`, ≥ 3 s apart, HTTP 200.
- **R9 re-run** (2026-11-30T09:57:24Z). The query is the addendum's exact R9 string. totalResults = 133, and 133/133 contain "pre-regist…|preregist…". My keyword regex (LLM/language model/agent/VLM/vision-language/GPT) hits 80. The addendum reported 87 with a different regex; "most" holds either way. JEPA appears in 1 (2611.05577).
- **Grid-claim search** (2026-11-30T09:57:51Z). The query is in footnote `[^grid-search]` and has no date limit. totalResults = 8: 2611.14136, 2611.05577, 2611.02802, 2610.25114, 2609.34012, 2608.19168, 2608.03999, 1703.06585. Judged by its abstract, none is a multi-domain controlled pretrain-vs-scratch grid with predictions filed before training.

**Mechanical checks run on the final file.**
- 90 distinct arXiv IDs. Every one is either in `review-r1.md` §1 or in this session's fetch; 0 unverified.
- Every backticked key is in `bibliography.bib` except the 10 new keys, which are all listed in the provenance block.
- "first/only/largest/novel": the only priority claims are the two hedged "to our knowledge" statements (§2.5 and the summary), tied to the stated search. The remaining "only" hits are factual (for example, "only MAE ends below that baseline") or an abstract quotation.
- No interim numbers and no `[[TBD` remain. `[TBD-FREEZE]` is resolved.

## 4. New keys created (none added to `bibliography.bib`; all marked † on first use)

`ren2026content` (2611.35007), `garridomunoz2026handwritten` (2609.35473), `ill2026slices`
(2611.18868), `alvarezcasado2026phenomenon` (2609.32928), `sun2026sadl` (2611.21596),
`korchinski2026learn` (2605.27734), `balestriero2024learning` (2402.11337), `panchavati2026laya`
(2603.16281), `relvas2026much` (2611.18914), `chen2026patching` (2611.04338). I checked all 10
against the bib's 82 keys and found no collision.

## 5. Concerns

1. **Intro provenance is now stale.** `introduction.md` line 26–27 says that for 2609.35473 "the full-text read that gate 4 left open has not been done". The addendum did that read. The intro's *use* of the paper is still consistent with the full text; only the note is out of date. I did not edit it, because it is outside my file.
2. **A candidate the controller should weigh, not integrated (outside the brief).** The grid-claim search surfaced 2611.02802 (*SynForecast: Controlled Synthetic Time Series for Forecasting Research*). In one domain, M4 forecasting, a synthetic prior beats the same network trained from scratch at small history but loses at full history, and "none of three pre-specified rescalings of history predicts where the sign changes". It is a pre-specified predictor of pretrain-vs-scratch *sign*, so it is close in kind to H2. It does not break the multi-domain "to our knowledge" claim, but a reviewer may raise it. 2609.34012 (a neural PDE study with a falsified pre-registered hypothesis about when priors beat from-scratch) is similar but weaker. I fetched both titles only through the search, so either would need a proper fetch before it is cited.
3. **Work beyond the addendum, flagged for review:**
   - filling the §2.6 `[TBD-FREEZE]` from Methods §4.2.11 (plus the self-reported receipt-time limit);
   - removing the "largest … to date" superlative;
   - rewording the §2.4 "novel" sentence.
   All three were needed for the honesty and uniqueness rules or for consistency with the intro, and all are recorded in the draft's status block.
4. **2609.35473 full-text claims are second-hand.** Table 2 (JEPA above the no-SSL baseline; three of four others too; only MAE below) and Appendix B.3 (collapse until per-patch instance-normalised EMA targets) rest on the addendum's reading of the v2 HTML. I could not re-read the HTML under fleet rule 5. The text marks the Table 2 sentence as "our reading of a single-seed table" and names Appendix B.3.
5. **The 2.6-b Methods pointer is to the working copy.** The §2.6 amendment-rule sentence paraphrases `methods.md` §4.2.11 as it stands on this branch, at HEAD 21f7908 and unmodified in the worktree. If Methods §4.2.11 changes, re-check that sentence.
6. **C2 wording is a substantive honesty point.** The addendum implied that C2 answers the variance-spectrum objection. The draft now says that C2 covers only the label-free part, and that no frozen control measures where the label signal sits. This is accurate per prereg and 04-evaluation, but it concedes a gap that the H5 section of the paper should not contradict.
7. **The R9 count is date-bound.** "133 papers in November 2026 alone" must be re-run, or reduced to "no longer rare", at submission. The footnote says so.
