# R-report: Abstract, Discussion and Conclusion drafts (all outcome branches)

**Status: DONE_WITH_CONCERNS.** I wrote the three files. They are new and untracked in the shared
docs worktree, and nothing is committed. I ran no git write command and used no GPU. The main
checkout was read only, and its HEAD is still `5b64eab`.

**Main concerns:**

- I found **8 verdict combinations that no outline §4 branch covers**, one more than the single
  known gap. They are listed below as U1–U8.
- I found **9 places where outline §4 and `research-question.md` §5/§6 (or a sibling spec)
  disagree**, listed as D1–D9.
- A few three-way branch combinations go over the 250-word abstract limit.

## 1. What was produced

All three files are in `/home/mamut/all/programming/JEPA-RESEARCH/.claude/worktrees/paper-drafts/docs/paper/drafts/`.

- **`abstract.md`** contains:
  - a status header;
  - one shared opening;
  - seven complete branch blocks (`<!-- B1 -->` … `<!-- B7 -->`);
  - splice sentences for co-occurring branches (B1+H3, B2+U1, B5, B7);
  - eight `<!-- UNCOVERED: U# — … -->` blocks;
  - a measured word-count table;
  - a 7-point "Why it's written this way" note.
- **`discussion.md`** contains:
  - a status header;
  - a mermaid reading aid that maps verdicts to branches and shows the uncovered holes;
  - **§6.1**, shared: reading against the pre-written claims, the three questions, the two
    backbone orderings fixed at P0, and the search behind every "to our knowledge";
  - **§6.2**, one block per branch B1–B7, each with three parts: theory, practitioners, backbone
    dependence; plus U1–U8 blocks, each with three parts: verdicts, what the pre-registration
    says, what we do not claim;
  - **§6.3**, shared limits: RQ §6 scope, threat C1, threat C6;
  - **§6.4**, what a null does and does not show (6 items);
  - **§6.5**, future work (6 shared items plus branch-tagged items);
  - an 8-point "Why" note.
- **`conclusion.md`** contains a status header, one paragraph per branch B1–B7, U1–U8 paragraphs,
  a closing paragraph that holds on every branch (scorecard plus release), and a 6-point "Why"
  note.

### Word counts

Counted on the paper text, with markers and mermaid excluded and placeholders counted as written.

**Abstract.** The shared opening is 126 words.

| Block | Words | With the opening |
|---|---|---|
| B1 | 101 | 227 |
| B2 | 100 | 226 |
| B3 | 95 | 221 |
| B4 | 95 | 221 |
| B5 | 95 | 221 |
| B6 | 89 | 215 |
| B7 | 95 | 221 |
| U1 | 85 | 211 |
| U2–U5 | 39–49 | 165–175 |

- Every block, and every block with one splice sentence, is ≤ 250. The maximum is B1 + B5 splice
  = 250.
- **Three-way combinations run 10–15 words over.** Examples: B3 + U8 + B7 splice = 263; B4 + B5 +
  B7 = 262. The file says how to trim them at M7: shorten the release sentence.

**Discussion.**

| Part | Words |
|---|---|
| Paper text, all alternatives | ≈ 4,990 |
| Shared sections (§6.1, §6.3–6.5) | 1,728 |
| Branch blocks: B1 542, B2 300, B3 517, B4 320, B5 217, B6 268, B7 283 | 217–542 |
| UNCOVERED blocks | 54–210 |
| **Realised discussion (shared + one branch)** | **≈ 1,945–2,270** |
| "Why" note | 505 |

**Conclusion.**

| Part | Words |
|---|---|
| Branch paragraphs: B1 130, B2 81, B3 81, B4 81, B5 61, B6 68, B7 91 | 61–130 |
| UNCOVERED paragraphs | 17–48 |
| Closing paragraph (all branches) | 120 |
| "Why" note | 296 |

### Checks run, with their output seen

- **Per-block word counts:** an awk/python split equivalent to `wc -w`.
- **Citations:** every arXiv ID in the three files, checked against the set cited in
  `introduction.md` ∪ `related-work.md`. All are ok; none is new.
- **Numerals:** a grep of every numeral in the three files. The only numerals are:
  - design constants (24, 12, 2, 1,000, 0.9–1.5, 0.10, 0.7, 0.4, 0.5);
  - P0 facts (10 of 24 saturated; "at least 15 times");
  - pre-registered power statements (0.6, 0.66–0.81, 80–93 %);
  - the budget (300) and dates;
  - mermaid colour hex codes.

  None comes from `results/interim/`, which I did not open.
- **Priority claims:** a grep for "first" and "only". Every priority "first" is preceded by "to
  our knowledge", and §6.1 states the search behind it. No "the only".
- **Branch labels:** a grep for branch labels (B1–B7, U1–U8) in the paper text. I replaced every
  leak with words, so the labels survive only in markers and notes.

**Not checked:** I could not render the mermaid offline.

## 2. Branch coverage table

**Claim fidelity** means the claim follows outline §4 for the branch. **Narrowed** means the text
says less than §4 allows, which the rules permit.

| Branch (outline §4) | Abstract | Discussion §6.2 | Conclusion | Claim fidelity / narrowing |
|---|---|---|---|---|
| **B1** full positive (L1+L2 hold, H1+H2 pass, H5 pass) | ✔ block, plus an H3 sentence | ✔ theory / practice / backbone | ✔ | Lead claim verbatim ("transports outside its home regime"). Gauge scoped to "small-scale transplants in the domains tested", for backbone choice, never compute. **Narrowed:** (a) the pass is split into "μ predicts" vs "not shown for the theory's reasons" (threats C1, C6); (b) the "first candidate mechanism" priority claim is dropped, because the search did not target mechanism accounts; (c) the mechanism sentence needs H3 to pass; (d) the held-out confirmation is a `[[TBD]]`. |
| **B2** honest demotion (H1+H2 pass, H5 fails on the one-epoch diagnostic) | ✔ | ✔ | ✔ | Lead claim verbatim. The gauge is explicitly withdrawn, and there is no "zero-GPU" wording. Added cautions: the diagnostic has no verdict of its own, and its sign must be read because H5 uses \|ρ\|. |
| **B3** theory-scoping null (L1 fails in ≥ 1 domain) | ✔ | ✔ | ✔ | Both readings (instrument vs transport) stated. The anchor is context only, and the smoke pair is a sanity check, not a reproduction (D9 limits). The oracle and clean-room audits are cited as the code evidence. "First scoping result" is hedged. |
| **B4** mechanism-level null (L1 holds everywhere, L2 fails) | ✔ | ✔ | ✔ | **Narrowed:** "eliminating *the leading* candidate mechanism for 2609.31680" becomes "the mechanism behind the backbone effects in our grid", as the introduction does, because 2609.31680 is forecasting and ours is classification. Saturation caveat added. |
| **B5** structural negative (H3 interaction-dominated) | ✔ block, plus a splice | ✔ | ✔ | Lead claim kept. Scoped to "in this grid". The P0 fact that the filed counts order backbones identically in every dataset is added to make "structurally incapable" exact (see D8). |
| **B6** mixed / scoped validity | ✔ | ✔ | ✔ | "μ predicts in [domains]" is made precise as "met its pre-registered within-domain criteria in [domains]". The residual-risk disclosure has two variants: tabular, or audio. |
| **B7** H2 underpowered | ✔ block, plus a splice | ✔ | ✔ | Verbatim: no sign claim; H1 and H4 carry their own verdicts; power design vs realised SEs, against 0.9–1.5. Both triggers are covered: the cell count, and the domain count with the excluded domains' names and reasons. U7 is the case where the SEs are inside the envelope. |
| **Universal claims** | ✔ in every block (release sentence) | §6.4 "what stands" | closing paragraph | "First cross-domain controlled … grid with pre-registered predictions" is **hedged** "to our knowledge" everywhere. Outline §4's own wording is unhedged. |
| **Universal non-claims** | implicit ("frozen-probe", "at initialisation") | §6.3 Scope | — | All of RQ §6 items 1–8 appear in §6.3, using outline §4's *corrected* 2609.16551 reading (D6). |

## 3. Uncovered combinations: 8

Each one has an `UNCOVERED` marker in all three files. Its text reports the verdicts, quotes what
the hypothesis's own pre-registered wording (RQ §4, 04 §7.5–7.6) says, and states what is *not*
claimed. None proposes a framing. **All need a user ruling.**

| # | Combination | Why no branch covers it | Text written | Plausibility note (from P0 facts only) |
|---|---|---|---|---|
| **U1** (known gap) | L1+L2 hold; H1+H2 pass; μ beats C6 (one-epoch diagnostic), but **another control** (C1 size, C2 spectral slope, C3 intrinsic dimension, C4 data-only μ, C5 predictor-only μ) ties or beats μ → H5 falsified | B1 needs H5 to pass. B2 is defined by C6 specifically. Sub-case: C6 *and* another control tie → B2 applies, plus a U1 splice. | H5's mechanism text: "if any trivial statistic matches μ's predictions, the theory adds nothing here". No gauge, and no B2 demotion claim. | **Likely enough to matter.** Methods §4.2.8: within each domain, μ's ranking is almost a function of C4 × C5, and C5 equals the valid predictor modes in every cell. Methods itself names a C4/C5 tie as "the likely reason" if H5 fails. |
| **U2** | L1+L2 hold; H1+H2 pass; H5 **not supported** (every control's one-sided 90 % lower bound > 0, but Δρ̂ < 0.10 for ≥ 1) | The tree's H5 node is binary. The Q6 verdict rule added a third outcome. | Verdicts only; no gauge; no demotion. | Possible whenever μ wins narrowly. |
| **U3** | L1 **indeterminate** (0.4 ≤ ρ < 0.7 with CI lower bound > 0, or undefined) in ≥ 1 domain, failing nowhere | B3 needs a failure. B1, B2 and B4 need L1 to hold everywhere. The Q5 reading created "indeterminate". | Verdicts and intervals; "the chain localises nothing there". | A wide band at n = 9/6/9. |
| **U4** | H1 and/or H2 **pass** while a link fails (L1 → tree says B3; L2 → tree says B4) | The B3 and B4 claims do not address a confirmatory pass. The introduction's B3–B7 opener ("the bridge is not established as a whole") would be odd. | H4's own clause: μ beating its own trajectory contradicts the mediation account and is reported as exploratory. Neither the bridge nor the gauge is claimed. The dimension-count route is flagged exploratory. | The count ≈ dimension count makes a non-mediated route conceivable. |
| **U5** | L1+L2 hold everywhere, but H1 **and** H2 fail (falsified or not supported; H2 not underpowered) | 04 §7.7 calls anything other than both-pass "mixed", but B6's claim presupposes ≥ 1 domain where μ meets its criteria. | Verdicts; "the links are not transitive at these thresholds and n". The L1 verdict is reported as H4's. | ρ ≥ 0.7 and ρ ≥ 0.4 need not compose. |
| **U6** | H3 falsified by its **second clause** (backbone ordering mismatch in ≥ 2 domains while H1 passes), or H3 *not supported* or *not estimable* | B5 covers only the interaction clause. B1's mechanism claim needs H3 to pass. | RQ H3's own wording: "μ predicts, but not through its claimed factorization". No backbone mechanism claim. | **Possible by construction.** The count orders the backbones Transformer < conv < Mixer within every dataset (by predictor width), while T_b (H3b) predicts conv > Mixer > Transformer (Methods §4.2.6). H1 and H3b test different orderings. |
| **U7** | B7, but the realised SEs lie **inside** the planned 0.9–1.5-pt envelope | Outline B7 states that "the power design … was insufficient against realized seed noise". If the noise met plan, the cause is small benefits, and that sentence would be false. | A replacement paragraph: the cause is benefit size, not noise. | The Q3 gloss already warned that "H2's underpowered verdict is the honest outcome when benefits are small". |
| **U8** | L1 fails in some domains and holds in others, and L2 fails in an L1-holding domain | The tree stops at B3. B4's claim needs L1 to hold *everywhere*. | H4's localising clause, reported per domain as H4's verdict; the B4 claim is not made. | — |

**Out of scope, not counted.** These are the non-scientific triggers (scoop, pilot budget,
pipeline): they switch to the fallback question, a different paper. A budget-ladder activation
that drops the attentive or fixed-horizon reads is already `[[TBD]]` in the threats section.

## 4. Where outline §4 and research-question §5/§6 disagree

I followed outline §4 in every case: it is the narrative pre-registration, and it is newer. Where
outline §4 itself overclaims, I narrowed it.

| # | Topic | Research question (or other spec) | Outline §4 | What I did |
|---|---|---|---|---|
| **D1** | What the anchor shows under an L1 failure | RQ §5 row "L1 fails off-domain": "anchor cell proves it is the domain, not our code". Experiment-design §9 node: "anchor cell proves our code is sound". 05 §8.1 qualifies B3 as "L1 fails … **(anchor OK)**", which leaves "L1 fails, anchor not OK" unmapped. | B3: the anchor "does **not** show that the failure lies in the domain"; it is context only (07 D9). | Followed the outline. The anchor is context, whatever its result, so "anchor not OK" is covered by the B3 text. **The RQ §5, ED §9 and 05 §8.1 wording is stale** and should get a gloss. |
| **D2** | Who is at fault under an L1 failure | RQ §4 H4 falsification: "L1 fails → **the theory itself does not transport there**". RQ §5: "where the linearization breaks". | B3: both readings, instrument *or* transport. | Followed the outline. Both readings are stated. |
| **D3** | Priority claims | RQ §5 row 1 ("first pre-training-time domain-fit predictor"), row 3 ("first scoping result for **the field's only** dynamics theory"); RQ §6 closing framing sentence ("the field's only quantitative JEPA dynamics theory"); RQ §2.1 ("no predictive theory of domain fit exists"). | Flags item 4 removed "only" from §1 and §2, but **§4 itself still carries unhedged "first"**: B1 twice, B3 once, and the universal claims. | Every "first" is hedged "to our knowledge". The search is stated in Discussion §6.1, with its limits: capped queries, abstract triage, re-run at submission. "Only" is never used. B1's "first candidate mechanism" is dropped, because the sweep did not search for mechanism accounts. |
| **D4** | B4 strength | RQ §5 row 4 and outline B4 agree on "**the leading** candidate mechanism for 2609.31680 is eliminated". | Same. | Both are broader than the committed introduction, which scopes this to "the backbone effects in our grid" (2609.31680 is forecasting; ours is classification). I followed the introduction's narrower scope and dropped "leading". |
| **D5** | B2's entry condition | RQ §5 row 2: "H1 holds, H5 fails (1-epoch ties μ)". H1 only. | Heading "H1/H2 pass, H5 fails". Ambiguous slash. 05 §8.1 and the introduction's B2 text read it as H1 **and** H2. | I used H1+H2. **Unresolved case:** H1 passes, H2 is underpowered or fails, and C6 ties. RQ §5 would call this B2. Outline and 05 would send it to B7 or B6, with H5 reported as a verdict. Needs a ruling. |
| **D6** | 2609.16551 in the endpoint scope | RQ §6 item 3: "Fine-tuning endpoints can fully reorder methods (2609.16551)". | Universal non-claims, corrected 2026-11-30: dataset reversal under one frozen-probe protocol, not fine-tuning. | Followed the outline's corrected reading (Discussion §6.3). **RQ §6 item 3 still mischaracterises the paper.** |
| **D7** | The backbone mechanism needs H3 | RQ §5 row 1: "backbone mechanism for 2609.31680", with no H3 condition. | B1: "first candidate mechanism confirmed consistent … **(via H3)**". | Followed the outline. The mechanism sentence is conditional on H3 passing; otherwise B5 or U6 applies. |
| **D8** | "Structurally incapable" (B5) | RQ §4 H3 and Methods §3.3: a factorised score "can carry main effects … not interactions". | B5 lead claim, the same. | **A nuance, not a contradiction.** This is exact for log-additive μ and for scalars like T_b. The H1 statistic, though, is a *thresholded count of pairs*, which can cross between datasets in principle. It holds for the **filed** counts, which order the backbones identically within every primary dataset (Methods §4.2.6). The B5 discussion cites that fact so the claim is exact. |
| **D9** | B7's cause, and "≲ 1 pt" | RQ §6 item 4: "cells with true \|benefit\| ≲ 1 pt are sign-unresolvable by design". This is corrected by the RQ Q3 gloss: the band is wider, and only about half of 3-pt cells resolve at SD 1.5. | B7 attributes underpower to "realized seed noise". Outline §7 item 4 (and threats S2) still say "≲ 1 pt". | I avoided the 1-pt figure. I kept the outline's B7 sentence and added U7 for the case where noise met plan. **Outline §7 item 4 and threats S2 carry the stale "≲ 1 pt".** |

**Related observation (not a disagreement): the claim table's dates.** Outline §4 was last edited
substantively on 2026-11-18 (commit `b2bffda`), before the prereg-v1 push and before any GPU run.
The two later edits came on 2026-11-30, after the interim peeks (`b662089`, `ee056d0`). They only
removed priority wording and corrected the 2609.16551 reading. Discussion §6.1 discloses this in
one sentence, with a `[[TBD]]` to confirm at M7 that no further edit happened.

## 5. Citations

All are from `introduction.md` or `related-work.md`, and none is new.

- **The fetch.** I re-fetched them this session in **one** arXiv Atom API `id_list` request at
  2026-11-30T09:57:51Z, with a generic User-Agent. The raw XML is at
  `/tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/arxiv-fetch-R/feed.xml`.
  All 17 requested IDs returned.
- **Version.** 2610.02344 is still **v1**.
- **Review-r1.** Every cited ID except 2609.35473 is also in review-r1 §1.
- **The † ID.** 2609.35473 (†) is used exactly as the introduction uses it, as a domain-fit
  account, and its abstract supports that.

| ID | Fetched title | Used in |
|---|---|---|
| 2610.02344 | Drive vs. Decay: On the Training Dynamics of Joint-Embedding Predictive Architectures | abstract, discussion |
| 2609.31680 | Does Joint-Embedding Predictive Architecture Pretraining Help Time Series Forecasting? | discussion |
| 2609.32481 | JEPA Learns What the Mask Leaves Unrecoverable | discussion §6.1 |
| 2610.29528 | Are Joint-Embedding Predictive Objectives Effective for Longitudinal EHRs? | discussion B4 |
| 2609.25541 | A JEPA Recipe for Tabular Foundation Models | discussion B6 |
| 2609.16551 | Which Pretext Task Transfers? Self-Supervised Pretraining Objectives for Lung Ultrasound | discussion §6.3 |
| 2610.09647 | When Rank Rises as LLMs Degrade | discussion B2 |
| 2608.20516 | When Graph-JEPA Learns the Wrong Thing: Diagnosing and Repairing Category-Conditional Collapse | discussion B2 |
| 2301.08243 | Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture | discussion §6.3 |
| 2602.03604 | A Lightweight Library for Energy-Based Joint-Embedding Predictive Architectures | discussion §6.3 |
| 2511.08544 | LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics | discussion §6.3, §6.5 |
| 2610.32562 | Shared Is Not Enough: Predictor Width and Factor Readability Under Masked Latent Prediction | discussion §6.3 |
| 2603.22649 | Pretext Matters: An Empirical Study of SSL Methods in Medical Imaging | discussion §6.4 |
| 2609.35473 † | Handwritten Text Recognition Lives in the High-Pixel Variance Subspace | discussion §6.4 |

Three IDs were fetched but not cited in the end: 2610.32067, 2210.02885 and 1909.03004.

## 6. Other concerns, for the controller or the user

1. **Rulings needed on U1–U8.** U1 and U6 have a non-trivial prior chance, given the P0 facts
   (μ ≈ C4 × C5; the two backbone orderings). A ruling *before P6 ends* keeps the framing blind to
   the outcome.
2. **Three-way co-occurrences exceed 250 words** in the abstract (max 263). The fix is documented
   in the file.
3. **Stale wording elsewhere** should get glosses or edits by whoever owns those files. I did not
   touch them.
   - RQ §5 (anchor "proves"; "the field's only"; "leading" mechanism);
   - RQ §6 items 3 and 4 and its closing framing sentence;
   - ED §9's anchor node;
   - 05 §8.1's "anchor OK" qualifier;
   - outline §4's unhedged "first";
   - outline §7 item 4 and threats S2's "≲ 1 pt".
4. **Facts used that are not outcomes.** These are all from Methods, §7 or 04 §7.7, all filed at
   P0 or pre-registered:
   - the 10/24 saturation count;
   - the count's near-identity with valid mode pairs;
   - the backbone orderings (count: width; T_b: conv > Mixer > Transformer);
   - the decoupling-residual pattern;
   - the H1 power statements;
   - the "≥ 15×" smoke-pair scale.

   I quoted the residuals and the count-vs-pairs Spearman values only qualitatively, so that a
   numeral audit cannot mistake them for grid results.
