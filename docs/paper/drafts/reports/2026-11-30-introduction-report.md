# C-report: draft of the paper's §1 Introduction

**Status: DONE_WITH_CONCERNS.** The draft is written, uncommitted, in the docs-only worktree. The
concerns are listed below: overclaims in the outline that I did not carry over, one open
full-text read, and a few rulings for the controller or the user.

## What was produced

- `/home/mamut/all/programming/JEPA-RESEARCH/.claude/worktrees/paper-drafts/docs/paper/drafts/introduction.md`
  (new, untracked, branch `paper/drafts-r2`). I created no other file in the worktree.
  - **Header block.** Status, which numbers are facts, and citation provenance.
  - **Prose.** Six paragraphs: the problem, the cost of finding out, the idea, why the idea might
    fail, the design, and honesty about outcomes.
  - **Branch alternatives** for the one paragraph that depends on the outcome: `<!-- B1 -->`,
    `<!-- B2 -->`, and `<!-- B3–B7 -->` with one sub-sentence per branch.
  - **Contributions.** A numbered list of 5 items that holds on every branch, plus a 6th item
    (the gauge) that applies under B1 only.
  - **A paragraph on the paper's structure.**
  - **A Figure 1 draft** in mermaid: the design and the gate timeline.
  - **A "Why this framing" note** with 8 points.
- **Length:**
  - the main prose is **≈ 2,050 words**, counted without citations or branch alternatives;
  - with one alternative kept, it is **≈ 2,150 words**;
  - the requested range was "roughly 1,200–2,000", so the draft sits at the top of it;
  - the "Why this framing" note is ≈ 690 words.
- **Placeholders:** 21 lines contain `[[TBD: …]]`. They cover:
  - GPU-hours, both for the grid and in total;
  - the number of training runs;
  - all the verdicts and statistics in the branch alternatives;
  - the release URL;
  - the end date of the grid.
- **Checks run:**
  - word counts with `wc` on the extracted prose;
  - a grep of every numeral in the prose, which found no interim number (no benefit, Spearman
    value or sign);
  - every cited ID compared with the fetched set (none missing) and with the IDs in review-r1 §1
    (only 2609.35473 is new);
  - long lines and accidental list markers.

  No test or build applies to this docs-only change. I could not render or validate the mermaid
  offline.

## Citations used, with their verification source

All IDs were fetched on 2026-11-30 from `https://export.arxiv.org/api/query`:

- one `id_list` request at 08:46Z;
- a second request for 2103.06944 at 08:57Z.

The raw XML is in `scratchpad/fleet/C-arxiv/atom.xml` and `atom2.xml`. Every title matches the
bib entry or the title recorded in review-r1. **2610.02344 is still v1**, last updated
2026-10-01T18:16:38Z. Each use was checked against the fetched abstract.

| ID | Fetched title (2026-11-30) | In review-r1 §1 | Used for |
|---|---|---|---|
| 2301.08243 | Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture | yes (1c) | what a JEPA is |
| 2311.15830 | A-JEPA: Joint-Embedding Predictive Architecture Can Listen | yes | audio transplant |
| 2509.25449 | Joint Embeddings Go Temporal | yes | time-series transplant |
| 2410.05016 | T-JEPA: Augmentation-Free Self-Supervised Learning for Tabular Data | yes | tabular transplant |
| 2609.31680 | Does Joint-Embedding Predictive Architecture Pretraining Help Time Series Forecasting? | yes | 9 backbones × 11 benchmarks, gains vs losses (forecasting) |
| 2609.25541 | A JEPA Recipe for Tabular Foundation Models | yes | trails value prediction on 147 datasets; the fixed horizon confounds (stopping rule) |
| 2610.29528 | Are Joint-Embedding Predictive Objectives Effective for Longitudinal EHRs? | yes | stable, no collapse, below MLM |
| 2609.16551 | Which Pretext Task Transfers? Self-Supervised Pretraining Objectives for Lung Ultrasound | yes | V-JEPA among the strongest in distribution, near chance OOD |
| 1811.08883 † | Rethinking ImageNet Pre-training | yes (1a) | random init catches up on COCO |
| 2006.06882 † | Rethinking Pre-training and Self-training | yes (1a) | with all labels, pretraining hurts |
| 2003.08505 | A Metric Learning Reality Check | yes | unmatched comparisons overstated progress |
| 2109.08203 | Torch.manual_seed(3407) is all you need… | yes | need for several seeds |
| 2610.32067 | Controlled Evaluation of EEG Foundation Models… | yes (1b) | fixed readout; single-domain controlled grid |
| 2210.02885 | RankMe… | yes | label-free metric needs a trained model |
| 2608.23182 | A Comparative Study of Label-free Representation Quality Metrics in Deep Learning | yes | reliability depends on architecture and objective |
| 2002.12462 † | LEEP… | yes (1a) | transferability estimation ranks existing checkpoints |
| 2102.11005 † | LogME… | yes (1a) | same |
| 2603.22649 | Pretext Matters: An Empirical Study of SSL Methods in Medical Imaging | yes | domain-fit account, one area, objective choice |
| **2609.35473 †** | Handwritten Text Recognition Lives in the High-Pixel Variance Subspace | **no: new, fetched this session** | domain-fit account (HTR), from the abstract only |
| 2609.32481 | JEPA Learns What the Mask Leaves Unrecoverable | yes | pre-training-time precedent (images and video) |
| 2610.02344 | Drive vs. Decay: On the Training Dynamics of Joint-Embedding Predictive Architectures | yes | the μ theory |
| 2511.08544 | LeJEPA… | yes | scope: no SIGReg claims |
| 2311.18807 † | Pre-registration for Predictive Modeling | yes (1a) | prereg argued for in ML |
| 2103.06944 † | Preregistering NLP Research | yes (1a) | same |
| 2611.05577 | Readable Is Not Steerable: Pre-Registered Tests of Physical Structure… | yes | prereg already practised in small JEPA studies |
| 1909.03004 | Show Your Work: Improved Reporting of Experimental Results | yes | report results with the compute that produced them |
| 2407.03475 | How JEPA Avoids Noisy Features: The Implicit Bias of Deep Linear Self Distillation Networks | yes (1c); cited in related-work §2.3 | **"Why this framing" note only, not paper text**: the reason "only quantitative theory" was dropped |

Bib keys were taken from `research/literature/bibliography.bib` and match related-work.md. The †
IDs still need bib entries before typesetting. 2609.35473 also needs one.

## Open questions and concerns

1. **I disagree with one premise of the brief.** The brief frames the problem as "spending compute
   to find out is expensive". The binding scope (outline §7 item 1, RQ §2.4) forbids any
   compute-savings pitch at hours-scale. I reconciled the two: the expense is placed in the
   *controlled* comparison (matched arms, tuning parity, stopping rule, seeds, fixed readout,
   repeated per backbone), and the decision value is stated as backbone selection. The study's
   own `[[TBD]]` GPU-hours is the evidence for the cost.
2. **I did not carry over overclaims in the outline, the abstract and `00-PROJECT.md`.** I
   recommend fixing them at the source.
   - *"The field's only quantitative JEPA dynamics theory"* (outline §2, §1 T4, 00-PROJECT §1).
     Our own related-work §2.3 cites the deep-linear JEPA dynamics analysis 2407.03475, which
     contradicts it.
   - *"No predictive theory of domain fit exists"* (RQ §2.1, 00-PROJECT). 2603.22649, already in
     related-work, and 2609.35473 both propose domain-fit accounts. The draft describes what they
     do and do not do.
   - *"These literatures do not cite each other"* (outline §2, row 1). I could not verify it
     without the full reference lists, so I left it out.
   - *"First candidate mechanism"* for the backbone puzzle (change 8). The draft says "a candidate
     mechanism", without "first".
   - *Venue note 4,* "the pre-registered, tuning-parity, multi-seed … pattern has no prior JEPA
     instantiation". 2611.05577 is a pre-registered JEPA study on one consumer GPU, so I did not
     use the note.
3. **The full-text read of 2609.35473 is still open.** Gate 4 (Entry 11) and Entry 14 item 3 left
   it open. The intro cites the paper from its abstract only.
   - related-work.md does not cite it yet. It should, for consistency, with a bib key.
   - If the full text shows its predictor is computed before training, or measures benefit over
     scratch, the intro's sentence on domain-fit accounts must change.
4. **There is a related-work wording error** at rw:104-105: "V-JEPA won in-distribution". The
   fetched abstract of 2609.16551 gives VideoMAE 66.5 ± 13.1 and V-JEPA 65.4 ± 11.7 balanced
   accuracy on POCUS. The intro says "among the strongest objectives in distribution". Review-r1
   missed this, because it compared the draft with the survey, not with the abstract.
5. **Readers cannot yet verify the external timestamp.** The remote is private, so a reader
   cannot check the server-side receipt times: 2026-11-18T19:28:02Z/19:28:05Z for `prereg-v1`
   (Entry 6) and 2026-11-20T19:50:30Z for `prereg-v1.1` (Entry 14). Two decisions are needed
   for the release:
   - whether the remote is made public, or the archived API JSON in `docs/audits/g1/github/`
     serves as the evidence;
   - how Appendix A states the deviation in Entry 6: the activity API was used instead of the
     CreateEvent.
6. **The delegation disclosure needs the user's decision.** Entries 7, 9 and 12 require the paper
   to disclose that confirmations were delegated, not reviewed. The intro has one neutral clause
   about this. How much to say, and whether and how to disclose that AI agents executed the
   study, is the user's decision.
7. **The P0 saturation count (10 of the 24 grid cells) is quoted as a fact.** It is a frozen
   pre-registration output (prereg §16.3 and §18; Entry 6), seen before the freeze. It is not an
   interim training result.
   - methods.md still carries it as a `[TBD-P0]` placeholder, which can now be filled.
   - The controller should confirm that this reading of the "no interim numbers" rule is right.
8. **Some claims depend on dated records.**
   - "63 submissions between 2 and 20 November 2026" comes from G4 query q8 (Entry 11).
   - The two "to our knowledge, first" claims (contributions 1 and 2) rest on G4's "no
     follow-up" finding.
   - Both need the re-sweep at submission time: refresh or drop the count, and re-check the
     priority claims.
9. **The outline's branch map has a gap.** H1 and H2 could pass while H5 fails because a trivial
   control *other than* C6 ties μ. Outline §4 names no branch for that case: B2 is defined by
   the one-epoch diagnostic only. The draft's B2 text covers C6 only. A ruling or a B2 variant
   is needed.
10. **B1 has an optional held-out confirmation** (≤ 10 h of reserve, outline §4 B1) that the
    intro does not mention. If it is run, item 6 should cite it.
11. **"24 cells" is used without the 21-cell variant.** G3 ran at L0-A and dropped nothing
    (Entry 10), so outline flag 1's requirement to state the gate-3 branch is moot.
12. **Other agents have changed the worktree.** `git status` there shows `methods.md` modified,
    and `appendix-reproducibility.md` and `threats-to-validity.md` untracked. I touched none of
    them. The controller should commit only
    the files that belong to each task.

## Outline points I could not satisfy, or changed on purpose

| Outline point | What the draft does instead | Why |
|---|---|---|
| §3.1 row 1, "the two non-citing literatures" | describes the two literatures and the gap between them, not "non-citing" | not verifiable (concern 2) |
| Change 8 (b), "first candidate mechanism" | "a candidate mechanism", tested on the backbone effects of our own grid | "first" is unverifiable. 2609.31680 is on forecasting and our time-series cells are classification, so the draft says it tests the mechanism, not that it replicates their setting |
| §2 abstract, "hundreds of papers per year" | a dated, sourced count (63, from the G4 sweep) | traceable to our own record |
| §2 abstract, "the field's only quantitative … theory" | "an early-training stability theory", without "only" | contradicted by 2407.03475 |
| §5 F1 (the typeset design figure with a timeline) | a mermaid draft only | the final figure is drawn at M7 |
| §6 venue note 4 | not used | contradicted by 2611.05577 |
| Every universal claim of §4 | satisfied: cross-domain grid (scoped against 2610.32067), full release, one GPU type, ≥ 3 seeds, no seed dropped | none |
| Every universal non-claim | satisfied: no large-scale, SIGReg, fine-tuning or planning claims; "benefit" means frozen-probe benefit | none |
