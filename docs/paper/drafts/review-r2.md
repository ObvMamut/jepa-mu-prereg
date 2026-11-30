# Review r2: the paper drafts at `21f7908` (referee read)

**Scope.** This review covers the drafts at commit `21f7908` on `paper/drafts-r2`, read with
`git show 21f7908:<path>`:

- `docs/paper/outline.md` (cited as `outline:`);
- `docs/paper/drafts/introduction.md` (`intro:`), `related-work.md` (`rw:`), `methods.md`
  (`methods:`), `threats-to-validity.md` (`threats:`) and `appendix-reproducibility.md`
  (`appendix:`).

**What binds.** The binding references are `prereg/preregistration.md` (`prereg:`) and
`prereg/amendment-1-g3-grid-freeze.md` (`amend1:`) in the main checkout at `5b64eab`, with
`research/question/research-question.md` (`RQ`).

**Line numbers.** Every line number is the snapshot's. Where the prereg and a draft disagree,
the prereg wins.

**What was not repeated.** Points that `review-r1.md` raised and the drafts have since fixed are
not repeated. Where an r1 fix introduced a new error, the new error is reported and the r1 item
is named.

**Reviewer stance.** I read this as a skeptical cs.LG referee in self-supervised learning,
statistics and reproducibility.

**Interim results.** No interim benefit, Spearman or sign from P2 or P3 appears in this review.

**Numbers computed for this review.** A few numbers were computed here, on the CPU, from
`prereg/predictions-v1.csv`. That file holds the P0 values, filed before any training, so these
numbers carry no outcome information. The appendix at the end gives the method.

**Severity.**

- **Major**: a referee would require the change before acceptance.
- **Minor**: should be fixed, but does not change what the paper can claim.
- **Nit**: wording or bookkeeping.

**Counts:** Major 12 · Minor 26 · Nit 15.

---

## 1. Summary of the claims, as a referee would read them

**The claimed test.** The paper presents a pre-registered external-validity test of
Drive-vs-Decay [arXiv:2610.02344].

- **The predictor.** μ is a per-mode stability ratio from a linearised analysis of JEPA
  training. Its count of unstable (data mode, predictor mode) pairs is computed on the CPU,
  before training, from:
  - the raw-token second moments under the real mask distribution;
  - the predictor's initialisation distribution.
- **The target.** Frozen-linear-probe benefit of an EMA-teacher JEPA over a matched
  from-scratch encoder.
- **The grid.** 24 cells: 3 backbone recipes (ViT, TCN, MLP-Mixer) × 8 datasets, in three
  domains (time series, audio, tabular), with CIFAR-100 as a reference cell.

**The two confirmatory hypotheses.**

- **H1:** μ's count ranks benefit within domains.
- **H2:** a per-domain median threshold on μ's *fraction* predicts benefit's sign.

**The three secondary hypotheses.**

- **H3:** the benefit grid is main-effect dominated, and μ's predictor factor orders the
  backbones.
- **H4:** a two-link mediator chain, μ → early rank → benefit.
- **H5:** μ beats six controls by a margin of 0.10 in Spearman ρ.

**The freeze.** The predictions for 77 cells were hashed, tagged and pushed before any GPU run
(2026-11-18). Amendment 1 fixed the grid from pilot timing alone, before the first grid run
(2026-11-20). Everything runs on one 4 GB laptop GPU within 300 GPU-h.

**The claims made under every branch.**

- The cross-domain benefit grid as an artefact.
- The protocol: computed predictions, an external timestamp, and an append-only ledger.
- The release.

**The branch-dependent claims.** Branches B1–B7 range from "μ transports and is a zero-GPU
gauge" to "H2 underpowered".

**How a referee reads this.** The protocol is the paper's most defensible contribution, and it
is unusually careful:

- interims are kept out of the text;
- delegated confirmations are disclosed;
- every threat has a "not covered" list.

**The scientific claim has a hole that the drafts themselves document.** At this
initialisation the primary statistic is nearly a count of dimensions:

- Spearman(count, n_modes) is 1.000, 0.956 and 0.996 within the three domains (`methods:172-174`).
- The log-count's backbone × dataset interaction share is ≤ 0.14 % (§6, W4).
- In audio, the count does not separate the two datasets at all (§6, W6).

**So any positive branch will be read as "benefit tracks token dimension × predictor width".**
The drafts do not yet pre-empt that reading. In some places they argue the opposite: H5 against
C4 and C5 is presented as evidence against it (W1). The two confirmatory hypotheses also use two
statistics that order the cells differently (W2). Most Major findings below are about these two
issues, or about the drafts promising discriminations the design cannot deliver.

---

## 2. Cross-section consistency

**X1 · Major** · `intro:109-111` against `intro:144-146` and `threats:374-376`

- *Issue.* `intro:109-111` says a failure "is not a refutation of the theory in its home regime,
  and the design is built to tell these readings apart". The readings are failure of the
  theory's extension and failure of our estimator. Two other places say the opposite:
  - 35 lines later, "the initialisation-time estimator or the theory does not transport there,
    and the design cannot say which" (`intro:144-146`);
  - threats C1's residual, "a null cannot separate 'wrong instrument' from 'no transport'"
    (`threats:48`, `374-376`).

  The claim also echoes the retracted RQ §5 line ("anchor cell proves it is the domain, not our
  code"), which `outline:193-200` withdraws.
- *Fix.* Replace with: "…evidence about the theory's extension and about our estimator, which
  the design cannot separate (§7, C1). It is not a refutation of the theory in its home regime.
  The mediator chain says which link failed, not why."

**X2 · Major** · `outline:72`, `74`, `170`, `201`, `237` against `outline:393-405` (Flag 4) and
`intro:293-300`

- *Issue.* Flag 4 records that "only" and "first" were removed (2026-11-30): "Only the
  unsupported words 'only' and 'first' go". The outline still says:
  - "the field's only dynamics theory" in the abstract (`outline:74`);
  - "the first cross-domain controlled… grid" (`outline:72`, `237`);
  - "First pre-training-time domain-fit predictor… first candidate mechanism" (`outline:170`);
  - "First scoping result" (`outline:201`).

  None of these carries "to our knowledge". The introduction's design note (`intro:293-300`)
  says every "first" is scoped. The deep-linear analysis [arXiv:2407.03475], cited in the
  related work, refutes "only".
- *Fix.* Delete "only" at `outline:74`, writing "whether Drive-vs-Decay's theory transports".
  Prefix every surviving priority claim with "to our knowledge", and tie it to the gate-4 sweep
  re-run at submission, as `intro:299-300` promises.

**X3 · Minor** · `outline:91` against `methods:921-930` and `methods:125-130`

- *Issue.* `outline:91` has three problems.
  - It says the "equivalent knobs" sentence "awaits a user ruling (07 Flag 19a)". `methods:924-930`
    says it was confirmed on 2026-11-19 under delegation.
  - It says "only predictor scale moves the init-time count". `methods:125-127` and
    `methods:925-926` say both mask ratio and predictor scale move it. The outline's own
    parenthetical concerns *reaching* |U| = 0, which is a different statement.
  - It calls "equivalent knobs" "the paper's third claim". The fetched 2610.02344 abstract says
    the framework "unifies predictor scaling, masking ratio, and EMA as *distinct mechanisms*
    for shifting μ". "Equivalent knobs" is the RQ's paraphrase (`methods:924` attributes it
    correctly).
- *Fix.* Align `outline:91` with `methods:921-930`, and attribute "equivalent knobs" to the RQ,
  not to 2610.02344.

**X4 · Minor** · stale status and tense, at four sites:

- `rw:3-6`: "before the gate-1 freeze… μ has not been computed";
- `rw:337-340`: "it will be written… `[TBD-FREEZE…]`";
- `intro:26-27`: "the full-text read that gate 4 left open has not been done";
- against these, `intro:128-133`, `methods:1036-1043`, and the snapshot's own
  `related-work-addendum-2026-11-30.md` §1 ("the full-text read (closes the open item)").

- *Issue.* The related work still describes the freeze in the future tense, with an unfilled
  placeholder. The introduction and methods state it as past fact, with receipts. r1 H-4 flagged
  the opposite tense error, and its fix overshot. The intro says the 2609.35473 full text is
  unread, but the addendum in the same commit reads it.
- *Fix.* Fill `rw:337-340` from the ledger (tag `prereg-v1`, commit, receipt
  2026-11-18T19:28:02Z), in the past tense, and refresh the RW status block. Update
  `intro:26-27` to cite the addendum's full read.

**X5 · Minor** · `methods:172-174` against `methods:849-850`

- *Issue.* Two different "near-ceiling" Spearman triples sit in the same section:
  - 1.000 / 0.956 / **0.996** is the count against valid pairs (n_modes);
  - 1.000 / 0.956 / **1.000** is the count against C4 × C5.

  Neither label says which comparator it uses. A reader will think one of them is a typo.
- *Fix.* Name the comparator at each site, for example "Spearman(count, n_modes)" and
  "Spearman(count, C4·C5)".

**X6 · Minor** · `methods:1061-1062` against `appendix:493-494` and `amend1:14`

- *Issue.* The methods say the longest measured epoch is "about 110 s". The appendix says
  "about 100 s". Amendment 1 records "Longest measured epoch of a grid run: 99.95876998184224
  s". The 110.339 s at `amend1:90` is the thermally discounted *pricing* rate, not a measurement.
- *Fix.* Write "about 100 s (99.96 s measured, amendment 1)" in the methods, and put the crash-loss
  bound on that number.

**X7 · Minor** · `rw:269-270` and `outline:347-348` against `threats:537-539` and
`appendix:295-297`

- *Issue.* Two places assert flatly that "Identical configs can differ by up to 4 probe points
  across GPU types [2609.32481]". The other two carry `[[TBD: confirm… the abstract reports
  GPU-matched comparisons]]`. The fetched abstract has no 4-point figure. It says "19 points on
  the same kind of GPU" (§5).
- *Fix.* Until the full text is read, use the hedged form at all four sites, or drop the figure.
  The CPU-only rationale for μ (`rw:270-271`) stands without it.

**X8 · Nit** · `threats:40-62`, `79`, `714`

- *Issue.* The overview table lists C1–C5 and omits C6 (the decoupling residuals, `threats:467`).
  The "new threats" lists at `threats:79` and `714` omit C6, S4 and S5.
- *Fix.* Add a C6 row, and list C6, S4 and S5 as new.

**X9 · Nit** · `appendix:444-446` against `appendix:406-408`

- *Issue.* "for 32 of 34 attention shapes… The cross-process GPU resume test covers only the two
  FordA Arm P recipes, though one of them… contains attention". Every Arm P shape has a
  Transformer predictor, so both contain attention. That is what makes 34 − 2 = 32.
- *Fix.* Write "both of which contain attention".

**X10 · Nit** · `appendix:450`

- *Issue.* "§7 (threats I6) carries the residual risk". The bitwise residual is I5
  (`threats:46`).
- *Fix.* Change I6 to I5.

**X11 · Nit** · `appendix:540` (the accDescr)

- *Issue.* "three times so far, once from each cause shown". Four causes are shown (crash, OOM
  kill, hang, reboot). The three incidents were one OOM kill and two shutdowns or reboots.
- *Fix.* Write "three times so far: one out-of-memory kill and two shutdowns".

**X12 · Nit** · `methods:8-9` against `outline:258-264` and `05 §8.1`

- *Issue.* "none will until the grid finishes at P6". The probes are P7, and the tree is
  evaluated "once, after P7".
- *Fix.* Change P6 to P7.

**X13 · Nit** · `intro:194`

- *Issue.* "rules fixed in advance (§5)". §5 is Results. The rules belong to §4.6.
- *Fix.* Change §5 to §4.6.

---

## 3. Fidelity to the pre-registration (the prereg wins)

**F1 · Major** · `outline:57-74` (the abstract) against `prereg:1933-1944`

- *Prereg.* "The confirmatory family is exactly {H1, H2}, and both results are stated pass or
  fail in the abstract." Also: "The abstract claims a positive result only if H1 **and** H2 both
  pass, the positive branch of the ED §9 tree. Everything else is reported as mixed."
- *Draft.* The abstract has two result variants only:
  - ⟨B1⟩: "μ predicted benefit rank in [k]/3 domains… and sign at [a]% balanced accuracy,
    beating all trivial baselines";
  - ⟨B3–B5⟩: "μ failed at pre-registered link [L]".
- *Issue.*
  - No variant names H1 and H2 with their verdicts.
  - B2, B6 and B7 have no abstract text at all. Under these branches the prereg *requires* the
    word "mixed" (B6 and B7), or H1 and H2 both stated as pass (B2).
  - The ⟨B3–B5⟩ variant can co-occur with H1 and H2 both passing (row 1 of the tree, RD-B10
    `amend1:174`), and then it would omit them.
  - B1's "beating all trivial baselines" foregrounds H5, a secondary, in a sentence that does
    not state the confirmatory verdicts.
- *Fix.* Add one fixed sentence to every branch: "Confirmatory results: H1 (within-domain rank)
  [pass / not supported / falsified]; H2 (sign) [pass / not supported / falsified /
  underpowered]." Make the positive framing conditional on both passing. Otherwise the results
  sentence begins "The results are mixed:". Secondaries come after.

**F2 · Major** · `intro:166-171` and `outline:177-183` against `amend1:174` (RD-B10, row 4)

- *Prereg (frozen reading).* "row 4 iff H1 and H2 pass and H5 does not pass (falsified or not
  supported), naming the control(s) that decided it".
- *Draft.*
  - The intro's B2 says: "a one-epoch training diagnostic did as well… Early collapse dynamics
    predict transplant benefit. The a-priori theory adds nothing measurable over one epoch of
    training".
  - The outline's B2 header reads "H5 fails: one-epoch diagnostic ties μ".
- *Issue.* Row 4 is reached whenever H5 fails, on *any* control. If dataset size (C1) or the
  predictor-only count (C5) is the control μ does not beat, then the B2 text is false: "a
  one-epoch diagnostic did as well" and "Early collapse dynamics predict… benefit" would assert
  things the data did not show.
  - "Adds nothing measurable" turns a failure to clear a 0.10 margin into a claim of no effect,
    which is absence of evidence read as evidence of absence.
  - H5 "not supported" is not "tie".
- *Fix.* Split B2 by deciding control:
  - **B2a** (C6 decided): "did not beat the one-epoch diagnostic by the pre-registered margin
    (Δρ = …)".
  - **B2b** (a CPU control decided): "did not beat [control] by the pre-registered margin; μ's
    predictive value is not shown to exceed [control]'s".

  Drop "adds nothing measurable", and drop "Early collapse dynamics predict… benefit" unless L2
  holds.

**F3 · Minor** · `intro:158-164` and `outline:166` against `amend1:174` (RD-B10, row 3)

- *Issue.* The B1 header requires "L1+L2 hold, H1+H2 pass, H5 passes", and the intro's B1 text
  asserts "both links of the mediator chain held". The frozen row 3 holds "iff H1 and H2 pass
  and H5 passes", with no L1 or L2 condition. With H1, H2 and H5 passing and H4 indeterminate
  (ρ between the fail and hold thresholds), the paper would be on row 3 with B1 text that is
  false.
- *Fix.* Align the B1 header with RD-B10 row 3. Replace "both links… held" with "the mediator
  chain's verdicts were [[TBD: per link and domain]]".

**F4 · Minor** · `outline:332-333` and `threats:593` against `prereg:955-959`

- *Prereg.* "Correction to the sentence at RQ:446 ('cells with true |benefit| ≲ 1 pt are
  sign-unresolvable by design'): under this interval the unresolvable band is wider than 1 pt.
  At a per-run SD of 1.5 pts, only about half of the cells with a true 3-pt benefit resolve."
- *Draft.* "Cells with true |benefit| ≲ 1 pt are sign-unresolvable *by design*" (outline), and
  "Cells whose true |benefit| is ≲ 1 pt are unresolvable by design" (threats).
- *Issue.* The drafts repeat the sentence the prereg corrected. The band they imply is about
  three times too narrow. `threats:580-581` (S1) has the right statement 13 lines earlier.
- *Fix.* Replace both with the prereg's corrected sentence.

**F5 · Minor** · `outline:264` (F7) against `prereg:1584`

- *Prereg.* "Δρ_c = ρ_pooled(μ) − |ρ_pooled(c)|. The absolute value is there because a
  practitioner can flip a control's sign for free."
- *Draft.* "Δρ (μ minus each control…)".
- *Fix.* Write "Δρ = ρ_pooled(μ) − |ρ_pooled(control)|" in the caption spec. A forest plot that
  drops the absolute value would favour μ against negatively correlated controls.

**F6 · Nit** · `intro:123`

- *Issue.* "whether μ ranks the benefit within each domain (H1)". The H1 rule is ρ ≥ +0.5 in
  ≥ 2 of 3 domains with the pooled CI excluding 0 (`prereg:732-734`). "Each domain" reads as
  all three.
- *Fix.* Write "within domains".

---

## 4. Overclaims and hedging failures

**O1 · Major** · `outline:58-62` (the abstract) and `intro:39-48`

- *Issue.* The abstract says the 2026 wave "shows the benefit of JEPA pretraining **over
  training from scratch** is unpredictable", and cites 2609.31680, 2609.25541 and 2610.29528.
  Two of the three are not pretrain-versus-scratch comparisons:
  - 2609.25541 compares a JEPA-plus-value arm with a **value-only** arm, "in one run per arm";
  - 2610.29528 compares JEPA with **masked language modelling** (both fetched abstracts).

  The intro's "whether a transplant will pay off… often it does not" (`intro:39-41`) leaves the
  comparator open, then lists the same papers. This matters because "pretrain versus scratch" is
  the novelty axis (contribution 2).
- *Fix.* For the abstract: "a 2026 wave of studies finds JEPA's benefit unstable across
  backbones (time series) and below that of other pretraining objectives (tabular, EHR)".
  Reserve "over training from scratch" for 2609.31680 and for the paper's own target.

**O2 · Major** · `outline:170-171` (B1), `outline:206-208` (B4) and `outline:214-220` (B5)

- *Issue.* The claims-allowed table, which is the narrative pre-registration, licenses claims
  the design cannot support:
  - B1 allows "first candidate mechanism confirmed consistent with 2609.31680's
    backbone-dependence".
  - B4 allows "eliminating the leading candidate mechanism for the backbone-dependence puzzle
    (2609.31680)".
  - B5 allows "factorized theories are ruled out as its mechanism".

  Four reasons:
  - 2609.31680 is forecasting, and our time-series tasks are classification. `intro:90-92`
    scopes this correctly, to "the backbone effects of our own grid".
  - Nothing in the literature or the drafts establishes μ as "the leading candidate".
  - "Eliminating" a mechanism from an L2 failure at n = 6–9 cells per domain ignores power.
    H1 alone has power 0.44 at ρ = 0.6 (`threats:578`).
  - B5's claim rests on the false structural premise of W4.
- *Fix.*
  - B1: "consistent with a backbone-aware mechanism for the backbone effects in our grid".
  - B4: "early stability, as μ predicts it, did not rank benefit in our grid; we find no
    support for it as the mechanism of our grid's backbone effects".
  - B5: rewrite after W4.

**O3 · Major** · `rw:114-121`

- *Issue.* "Two readings… compete, and our design is built to tell them apart… If μ still fails,
  the second reading gains weight." The second reading is "uncontrolled details of each study…
  no data statistic will predict it". With the protocol held fixed, any benefit variation left
  in our grid cannot come from study details. So a failure of μ is evidence against μ, or
  against init-time μ, and not for reading 2. It says nothing about other data statistics,
  which H5's controls only partly sample.
  - What would bear on reading 2 is the variance decomposition (H3): how much systematic
    dataset or backbone structure survives a fixed protocol.
  - The design can test μ. It cannot adjudicate between the two literature-level readings.
- *Fix.* Write: "Our grid holds the protocol fixed, so the variation it shows is not
  protocol-driven. The variance decomposition (H3) says how much of it is systematic, and μ is
  one pre-registered candidate for explaining it." Delete "built to tell them apart" and the
  last sentence.

**O4 · Minor** · `intro:51-52` and `rw:73-74`

- *Issue.* "Whether pretraining helps is a property of a pairing of data and recipe, not of the
  method" is stated as fact in both drafts. It is the paper's working hypothesis. The cited
  results show that benefit varies, not that the method plays no part.
- *Fix.* Write "We take as a working hypothesis that whether pretraining helps is a property of
  a (data, recipe) pair…".

**O5 · Minor** · `intro:119-120`

- *Issue.* "both arms use a validation-plateau stopping rule and the same tuning budget" reads as
  symmetric. Arm P selects its primary checkpoint on validation JEPA loss, Arm S on validation
  top-1 (`threats:152-157`, I2). This asymmetry is the most consequential threat to internal
  validity (W3), and the intro hides it.
- *Fix.* Append: "Arm P's checkpoint is chosen by validation JEPA loss and Arm S's by
  validation accuracy, an asymmetry we analyse in §7 (I2)."

**O6 · Minor** · `rw:258-260`

- *Issue.* "Several of the most informative 2026 JEPA papers already run there", meaning on a
  4 GB laptop GPU. Of the three cited:
  - 2608.10145 trained on "roughly $25 of rented compute", with only evaluation on a laptop
    CPU;
  - 2610.32562 and 2610.19375 state no hardware in their abstracts.
- *Fix.* Write "Several informative 2026 JEPA studies run at small scale: …". Drop "there" and
  "most informative".

**O7 · Minor** · `rw:327-333`

- *Issue.* "Within the small-compute JEPA literature, two 2026 papers already practise
  [pre-registration]". The second, 2606.11387, is a micro-pretraining staged-promotion study.
  - Its metric is val_bpb, so it is not a JEPA study.
  - It ran on A100 and L40S hosts and spent "169.2 training GPU-hours", so it is not small
    compute in this paper's sense.
- *Fix.* Write "One small-compute JEPA study already practises this [2611.05577], and a
  micro-pretraining study freezes its promotion rules before its staged screens [2606.11387]."

**O8 · Minor** · `rw:77-81`

- *Issue.* The r1 M-1 fix moved "reconstruction-based" from Audio-JEPA to A-JEPA, and the claim
  is now wrong in its new place. The A-JEPA abstract claims state of the art "outperforming
  other recent models that use externally supervised pre-training". It says nothing about
  AudioMAE or reconstruction baselines. For Audio-JEPA, "matching or beating" overstates the
  abstract's "comparable performance to wav2vec 2.0 and data2vec while using less than one-fifth
  of their training data".
- *Fix.*
  - A-JEPA: "reports state-of-the-art results against models with externally supervised
    pretraining".
  - Audio-JEPA: "reports performance comparable to wav2vec 2.0 and data2vec on X-ARES with under
    a fifth of their training data". The "secondary summaries" caveat can then go.

**O9 · Minor** · `rw:98-100` (and `intro:44-46`, which is acceptable)

- *Issue.* "lost to plain value prediction on 147 datasets" reads as losing on every dataset.
  The abstract gives "32:70 wins to losses on classification… and 8:24 on regression… in one run
  per arm", with "the margin small on classification". r1 checked this against the survey, not
  the abstract.
- *Fix.* Write "trailed plain value prediction on most of 147 datasets (32:70 on classification,
  8:24 on regression; one run per arm)".

**O10 · Minor** · `rw:104-106` and `intro:47-49`

- *Issue.* "in-distribution" is our gloss. Pretraining was on COVID-BLUeS and evaluation on
  POCUS (5-fold CV), so POCUS is not the pretraining corpus. On POCUS, 65.4 ± 11.7 against
  66.5 ± 13.1 is a tie within the stated spread.
- *Fix.* Write "On the POCUS benchmark V-JEPA was level with VideoMAE (65.4 ± 11.7 against
  66.5 ± 13.1)…".

**O11 · Minor** · `rw:168-170`

- *Issue.* "the image anchor and the image-like audio token grid, where the source paper
  disclaims that quantity". The source disclaims it for images (`methods:146-150`). Extending
  the disclaimer to audio is our inference.
- *Fix.* Write "on images, where the source paper disclaims the quantity, and on an image-like
  audio token grid, where we take the disclaimer to apply by analogy".

**O12 · Minor** · `intro:70-74`, and `rw` as a whole

- *Issue.* "The accounts of domain fit proposed so far are empirical". 2609.35473 gives a
  mechanism: discriminative signal "concentrated in high-variance directions". Its prediction is
  tested ("encoder alignment with the high-variance pixel subspace predicts CER within every
  method"). It also bears on pretraining versus not: pixel-grounded SSL is "the only family to
  benefit from pretraining on real handwriting". The related work does not cite 2609.35473 at
  all, so the intro's characterisation has no supporting paragraph.
- *Fix.* Write "are confined to one application area and mostly compare self-supervised
  objectives". Drop "empirical". Adopt the addendum's 2609.35473 paragraph into `rw` §2.2.

**O13 · Minor** · `appendix:720-722` (D.7)

- *Issue.* "Bitwise agreement with our numbers can be expected only on the same GPU type with the
  same driver and stack" implies agreement *is* expected there. D.3.1 item 2 claims only
  same-machine reproducibility within deterministic-algorithms coverage. D.3.5 lists whole-run
  determinism as not established (`appendix:447`).
- *Fix.* Write "Bitwise agreement is claimed only for resumes on this machine; we have not
  tested whether it holds on another card of the same type."

**O14 · Nit** · `rw:93`

- *Issue.* "the largest cross-architecture study to date" is the source's self-description
  ("the most extensive cross architecture assessment of JEPA for time series to date").
- *Fix.* Write "which its authors describe as the most extensive cross-architecture assessment
  for time series".

**O15 · Nit** · `rw:317`

- *Issue.* "Pre-registration is increasingly common in medicine and psychology" has no citation.
- *Fix.* Cite a verified source, or cut to "Pre-registration is established in medicine and
  psychology".

**O16 · Nit** · `intro:38-39`

- *Issue.* "A single arXiv query for the term returned 63 submissions… (Appendix A)". The count
  is real: ledger Entry 11, query q8, `all:"JEPA" AND submittedDate:[202611020000 TO
  202611201253]`, 63 hits. But Appendix A is the pre-registration (`intro:226`). `all:` also
  matches any field, not only JEPA papers.
- *Fix.* Write "63 arXiv submissions mentioned JEPA between 2 and 20 November 2026 (query and
  hash in Appendix D / ledger Entry 11)".

**O17 · Nit** · `intro:60-61`

- *Issue.* "a readout fixed in advance [2610.32067]". That paper's control is a layer "picked
  without looking at test scores", that is, picked on validation.
- *Fix.* Write "a readout not chosen on test scores".

**O18 · Nit** · `intro:201-202`

- *Issue.* "practised in small JEPA studies [arXiv:2611.05577]": a plural with one citation.
- *Fix.* Write "in a small JEPA study".

**O19 · Nit** · `methods:132-133` and `methods:801-803`

- *Issue.* Two uses go beyond the fetched abstracts:
  - "all on one A100" is not in the 2610.02344 abstract.
  - "log-log slope estimators… are known to depend on the fitted range [2608.23182]": the
    abstract supports only "the sensitivity of spectral metrics" in synthetic experiments.
- *Fix.* Confirm both in the full text and cite the section, or soften the second to "spectral
  metrics are known to be sensitive to estimation choices".

---

## 5. Citation spot-check (25 IDs)

**Method.** Each ID was fetched from `https://export.arxiv.org/api/query?id_list=<id>` on
2026-11-30, sequentially, between 10:59:24 and 11:02:24 local time (UTC+1). Consecutive fetches
were 4–77 s apart. A generic User-Agent was used and nothing else was sent.

**What was compared.** Each use was checked against the fetched abstract. Full texts were not
read. The title shown is the fetched title.

| ID (fetched version) | Fetched title | Use checked | Verdict |
|---|---|---|---|
| 2610.02344v1 | Drive vs. Decay: On the Training Dynamics of Joint-Embedding Predictive Architectures | γ/σ ratio, factorisation, count tracks rank, 800+ Tabular-JEPA configs (`intro:78-86`, `methods:73-133`) | ✅. Still v1. "Equivalent knobs" is not the paper's wording; it says "distinct mechanisms" (X3). "One A100" is not in the abstract (O19). |
| 2609.31680v1 | Does Joint-Embedding Predictive Architecture Pretraining Help Time Series Forecasting? | nine backbones, eleven benchmarks, gains for some and losses for others (`intro:41-44`, `rw:93-96`) | ✅. "Largest… to date" is the authors' claim (O14). |
| 2609.25541v1 | A JEPA Recipe for Tabular Foundation Models | JEPA term trails value prediction on 147 datasets (`intro:44-46`, `rw:98-100`) | ⚠ `rw` overstates (O9). The comparator is value-only, not scratch (O1). |
| 2610.29528v1 | Are Joint-Embedding Predictive Objectives Effective for Longitudinal EHRs? | stable, no collapse, below MLM (`intro:46-48`, `rw:101-103`) | ✅. It is not a scratch comparison (O1). |
| 2609.16551v1 | Which Pretext Task Transfers? Self-Supervised Pretraining Objectives for Lung Ultrasound | 65.4 against 66.5; near chance on Mendeley-Uganda (`intro:48-50`, `rw:104-107`) | ⚠ The numbers are right. "In-distribution" is ours (O10). |
| 2609.32481v1 | JEPA Learns What the Mask Leaves Unrecoverable | closest instrument, scored before training, images and video (`intro:74-76`); "up to 4 points between GPU types" (`rw:269-270`) | ✅ for the instrument. ❌ the 4-point figure is not in the abstract, which has "19 points on the same kind of GPU" (X7). |
| 2608.23182v1 | A Comparative Study of Label-free Representation Quality Metrics in Deep Learning | 260 models; ID most reliable; reliability moderated by architecture and objective (`intro:67-69`, `methods:808`) | ✅. The fitted-range claim at `methods:802-803` is only weakly supported (O19). |
| 2603.22649v1 | Pretext Matters: An Empirical Study of SSL Methods in Medical Imaging | spatial organisation predicts the JEPA versus joint-embedding winner (`rw:108-110`) | ✅ |
| 2609.35473v2 | Handwritten Text Recognition Lives in the High-Pixel Variance Subspace | a domain-fit account (`intro:72-74`) | ⚠ It is mechanistic, not "empirical", and it also bears on pretraining versus not (O12). |
| 2610.32067v1 | Controlled Evaluation of EEG Foundation Models: Random Initialisation, Band-Power and Validation-Selected Probes | the controlled-grid precedent (`rw:302-307`); "readout fixed in advance" (`intro:60-61`) | ✅ `rw` (the r1 fix holds). ⚠ the intro's use (O17). |
| 2611.05577v1 | Readable Is Not Steerable: Pre-Registered Tests of Physical Structure in Learned Fluid Representations | three pre-registered studies; JEPA not better than untrained (`rw:329-332`) | ✅ |
| 2506.10178v3 | Attention, Please! Revisiting Attentive Probing Through the Lens of Efficiency | linear probing can understate local-objective models (`threats:388`) | ✅ |
| 2610.32562v1 | Shared Is Not Enough: Predictor Width and Factor Readability Under Masked Latent Prediction | 0.7M; I-JEPA at about 40% of SimCLR; widening reverses (`rw:261-265`) | ✅. "Runs there" is not stated (O6). |
| 2006.06882v2 | Rethinking Pre-training and Self-training | hurts with all COCO labels (`intro:51`) | ✅ |
| 2311.15830v3 | A-JEPA: Joint-Embedding Predictive Architecture Can Listen | "gains over reconstruction-based (AudioMAE-style)" (`rw:77-78`) | ❌ not in the abstract (O8) |
| 2610.09647v1 | When Rank Rises as LLMs Degrade | centred and uncentred RankMe move in opposite directions (`rw:206`) | ✅ |
| 2608.10145v1 | The Evaluation Protocol Determines the Result: An Independent Reproduction of LeWorldModel on TwoRoom | four undocumented conventions; evaluation on a laptop CPU (`rw:267-269`) | ✅. Training was on about $25 of rented compute (O6). |
| 2605.08241v1 | TinySSL: Distilled Self-Supervised Pretraining for Sub-Megabyte MCU Models | SSL collapse below about 500K parameters (`rw:274`) | ✅ |
| 2606.03338v1 | IdEst: Assessing Self-Supervised Learning Representations via Intrinsic Dimension | MST intrinsic-dimension estimator (`methods:807`) | ✅ |
| 2610.19375v1 | One-Step Prediction Fidelity Is a Poor Proxy for Planning Performance in JEPA World Models | one-step loss a poor proxy (`rw:265-266`) | ✅. "15M parameters" is not in the abstract. Confirm it in the full text. |
| 2606.11387v1 | Small Experiments, Cheaper Decisions: A Case Study in Staged Promotion for Micro-Pretraining | short screens over-promote (`rw:275-276`); "small-compute JEPA" (`rw:332-333`) | ✅ at `rw:275-276`. ❌ at `rw:332-333` (O7). |
| 2410.05016v3 | T-JEPA: Augmentation-Free Self-Supervised Learning for Tabular Data | feature-subset latent prediction (`intro:38`, `rw:88-90`) | ✅ |
| 2509.25449v1 | Joint Embeddings Go Temporal | minimal patch-mask-predict JEPA for time series (`intro:37`, `rw:84-85`) | ✅ |
| 2507.02915v2 | Audio-JEPA: Joint-Embedding Predictive Architecture for Audio Representation Learning | "matching or beating wav2vec 2.0 and data2vec" (`rw:79-81`) | ⚠ the abstract says "comparable" (O8) |
| 2610.35766v2 | Improving Signals, Declining Encoder: A Known-Answer Test of Label-Free Monitoring in Self-Supervised Learning | label-free signals improve while readability falls (`rw:210-212`) | ✅ |

**Tally.**

- 17 ✅.
- 5 ⚠: 2609.25541, 2609.16551 (wording), 2609.35473, 2610.32067 (intro use), 2507.02915.
- 3 with at least one ❌ use: 2609.32481, 2311.15830, 2606.11387.

---

## 6. Methodological weaknesses, ranked

**Disclosure column.** Each weakness says whether the threats section discloses it (D) or not
(ND), and whether the disclosure is adequate.

**W1 · Major · ND in substance (the facts are D, the interpretation is inadequate)**
`methods:849-852`, `threats:366-379`, `prereg:1638-1640`

- *Issue.* The drafts disclose that μ's within-domain ranking is almost a function of C4 × C5
  (`methods:849-850`). Then they say: "If μ beats them, it does so despite this". That is a
  logic error, and the prereg makes the same one (`prereg:1638-1639`).
  - A product of a data-dimension count and a predictor-width count can beat each factor alone
    for purely dimensional reasons.
  - So an H5 pass against C4 and C5 is exactly what "benefit tracks dimension" predicts. It is
    not evidence that μ carries stability content.
  - Threats C1 then mis-scopes the threat to saturated cells: "a success driven by saturated
    cells may reflect dimension" (`threats:377-378`). But the equivalence holds in unsaturated
    cells too. Tabular has *no* saturated cell, and Spearman(count, n_modes) = 0.996 there.
  - `threats:369-370` calls C5 "the closest control for 'μ ranks cells by width'". But C5 alone
    ignores the data factor.
- *Fix.* Three changes, none of which touches the frozen test:
  - Replace "despite this" with: "A product of the two dimension counts could beat each one
    alone, so an H5 pass against C4 and C5 does not separate stability from dimension."
  - Rewrite C1's "Not covered" to say the dimension reading applies to every domain.
  - Report Spearman(benefit, n_data · n_pred) beside μ as a labelled exploratory, post-P0
    comparison, under the prereg's "anything not enumerated… is exploratory" (`prereg:1935-1936`).
    State in advance, here, that μ's distinctive content is supported only if μ beats it.

**W2 · Major · ND** · `methods:578-600` and `methods:660-702` (the two statistics), `outline:57-74`, `intro:122-125`

- *Issue.* H1 ranks cells by `unstable_count` and H2 thresholds `frac_unstable`, and every draft
  calls both "μ". Within domains the two order the cells quite differently. Spearman(count,
  fraction) over the filed primary rows is:
  - **0.220** in time series;
  - **−0.429** in audio;
  - **0.767** in tabular.

  In audio they disagree about B3:
  - the count places both B3 cells at the top (B1 < B2 < B3 within each dataset);
  - the fraction predicts both B3 cells *negative* (`methods:707`).

  So a split verdict (H1 passes, H2 does not, or the reverse) may reflect the choice of
  statistic, not the theory. The abstract's "μ predicted benefit rank… and sign" would merge two
  different instruments. No draft states this.
- *Fix.*
  - Name the statistics distinctly throughout: |U| (count; H1, H3, H4, H5) and f = |U|/(n_data ·
    n_pred) (fraction; H2).
  - Report their within-domain agreement (the three numbers above, which are P0 facts) in
    §4.2.6.
  - Add a threats entry: "H1 and H2 test different summaries of μ, which disagree within
    domains; a split verdict is a statement about the summary."

**W3 · Major · ND** · `threats:126-185` (I2), H4's L2, H5's C6 (`methods:829-833`)

- *Issue.* I2 documents that Arm P's primary checkpoint can sit at the end of warm-up or inside
  it, while the rank is "still rising steeply", and that probe accuracy "followed the rank".
  - When e* is that early, the endpoint is read on the early rank trajectory itself.
  - L2 is Spearman(early-rank slope over epochs 0–5, benefit), and C6 is the epoch 0–1 RankMe
    slope.
  - Both then correlate with benefit *mechanically*: a faster early rise gives a higher rank at
    an early e*, and so a higher probe accuracy there. None of that comes from what pretraining
    banks.
  - This inflates L2 (biasing H4 toward "holds") and C6 (biasing H5 toward failing against C6,
    that is, toward B2).

  I2's "two consequences" list only variance and arm asymmetry.
- *Fix.*
  - Add this coupling to I2 as a third consequence, naming L2 and C6.
  - Report the distribution of e* per cell, in epochs and as a fraction of the stop epoch, as a
    design-blind engineering table.
  - Recompute L2 and Δρ(μ, C6) on Δ_fix (the seed-0 fixed-horizon endpoint) as a labelled
    sensitivity analysis. Δ_fix already exists, and I2 already reports it beside Δ.

**W4 · Major · a misstatement, not a disclosure gap** · `methods:122-123`, `intro:104-106`, `intro:182-183`, `outline:214-220`

- *Issue.* "log μ_kℓ is additive in dataset and recipe and a score built on it can carry main
  effects but not backbone × dataset interactions". This holds per pair. It is false for the
  count, which thresholds μ_kℓ at 1. A two-cell counterexample:
  - Dataset A has r = {2, 2} and dataset B has r = {1.2, 1.2, 1.2}.
  - Under a backbone with t = {1}, the counts are A = 2 and B = 3.
  - Under a backbone with t = {0.6}, they are A = 2 and B = 0.
  - The ranking crosses, which is an interaction.

  What *is* true at our initialisation is empirical. Because of the dimension ceiling, the
  filed log-count is almost exactly additive. In a two-way (dataset × backbone) decomposition of
  log |U| over the primary rows, the interaction share is ≤ 0.14 % in every domain (time series
  0.008 %, audio 0.000 %, tabular 0.14 %). B5's "structurally incapable… a failure the theory's
  own factorization property makes precise" therefore rests on a false general premise, and on a
  true but contingent fact that the drafts do not state.
- *Fix.* Replace the structural sentence everywhere with: "Our filed counts are, to within 0.2 %
  of their variance, additive in log across dataset and backbone (§4.2.4), so they cannot follow
  a benefit grid dominated by interactions. The count in general can, so this is a property of
  our initialisation, not of the theory." Rewrite B5 to match.

**W5 · Major · completeness** · `methods:20-24`

- *Issue.* §4.3–§4.6 (arms and matching, endpoints, mediators, statistical plan) are "drafted
  separately" and do not exist at this commit. Every verdict sentence in the intro and outline,
  and every threat that cites "the rule", depends on decision rules that no paper section yet
  states:
  - the pooled estimator;
  - the hybrid Welch interval;
  - H2's verdict order;
  - H4's fail and hold thresholds;
  - H5's margin and one-sided bound.

  A referee cannot check fidelity to the prereg for H1–H5 from the paper.
- *Fix.* Draft §4.6 before the next review, as a one-page table: hypothesis, statistic, pass /
  falsified / not supported / underpowered conditions, and prereg anchor. W8 should be stated
  there.

**W6 · Minor · ND** · `methods:440-470` (data side), `methods:705-708` (θ\* splits)

- *Issue.* μ's data side is a single estimate: one subsample of n = min(n_train, 20,000) rows
  (SpeechCommands has 84,843 train clips) and one mask seed with 1,024 draws. Its sampling error
  is not propagated, because the count's SD is over the 64 predictor draws only. This matters
  most where the ordering is decided by small residuals.
  - In audio the count's dataset share is **0.0000**: both datasets have exactly the same valid
    pairs per backbone. Within-audio H1 is therefore a test of backbone order. Its dataset
    ordering, and H2's audio split, rest on 0–544 stable pairs out of 98,304–262,144:
    - AudioMNIST: B1 102, B2 67, B3 544;
    - SpeechCommands: B1 5, B2 0, B3 346.
  - In time series the dataset share is 0.93, which is mostly N.
- *Fix.*
  - Disclose both facts in threats C1.
  - Run a report-only data-side re-draw: a second row subsample and mask seed, CPU only, about
    16 minutes on the P0 pipeline. Report how many H2 predictions and how much of the H1
    ordering change. It cannot change the frozen predictions, and says so.

**W7 · Minor · ND in threats (D in methods)** · `methods:719-729`, `outline:170-171`

- *Issue.* H3b's predictor factor T_b orders the backbones B2 > B3 > B1. The count, which is
  H1's statistic, orders them B1 < B2 < B3. The two pre-registered "μ predictions" about
  backbones disagree. B1's "candidate mechanism… via H3" does not say which one counts.
  `methods:727-729` notes the mismatch. Threats does not.
- *Fix.* Add it to threats C4 (entanglement) or C1. In B1, tie the mechanism claim to H3b's
  ordering explicitly, and note that it differs from the count's.

**W8 · Minor · ND (the rules are absent from the paper)** · `prereg:986-997`

- *Issue.* H2 passes if every scored domain has a *point* balanced accuracy ≥ 0.75. No CI is
  required, and falsification needs ≥ 2 domains with a CI lower bound ≤ 0.5. With 6–9 cells and
  imbalanced resolvable classes, BA is coarse. In audio, an outcome where benefit follows the
  count exactly and only the lowest-count cell is negative scores BA = (3/5 + 1/1)/2 = 0.80. So
  H2 can pass while a scored domain's CI includes 0.5.
- *Fix.* In §4.6 and in S5, state that the pass rule is a point threshold, and report per-domain
  class counts and CIs beside every BA.

**W9 · Minor · D, adequate as text** · `threats:126-185` (I2) and `threats:185-238` (I3)

- *Issue.* Primary checkpoints are un-annealed: the LR is about 97 % of base at epoch 45, and
  the checkpoint can sit inside warm-up. The fixed-horizon re-read has one seed. The disclosure
  is good, but the outline's limitations section (`outline:306-366`) does not carry it.
- *Fix.* Add I2 and I3 to the outline §7 list, so the Discussion cannot omit them.

**Disclosed adequately, no action.**

- I1 (GPU-time matching on a throttling laptop).
- C3 (Arm S without augmentation, with a 2-point sweep).
- S1 (H1 power 0.44 at ρ = 0.6).
- E4's tabular caps derived from the hardware.
- S6's delegated confirmations.

---

## 7. Clarity for a cs.LG reader

**CL1 · Minor** · whole paper: notation

- *Issue.* "μ" names four objects:
  - the pairwise ratio μ_kℓ;
  - the count |U|;
  - the fraction f;
  - the H3b scalar T_b.

  "The count", "the unstable-mode count", "frac_unstable" and "θ\*" appear with code names
  (`frac_unstable`, `pred_side_only`) in the prose. A cs.LG reader cannot tell which object a
  hypothesis tests (see W2).
- *Fix.* Add a notation box in §3 (μ_kℓ, |U|, f, θ\*_dom, T_b, C1–C6), use the symbols in the
  prose, and keep code names for the appendix.

**CL2 · Minor** · `methods` throughout, also `threats` and `appendix`

- *Issue.* The body text cites project-internal anchors a reader cannot resolve:
  - "07 D13", "07 Flag 23", "Entry 6";
  - "RD-B8", "A57", "R-a", "closure Q3";
  - "ladder item 2", "L0-A", "SC-A", "05 §5.5 item 3".
- *Fix.* In the body, cite paper sections and the prereg (§x). Move the internal-anchor map to an
  appendix table (anchor, meaning, file and hash).

**CL3 · Minor** · `methods:1044-1048`, `methods` passim

- *Issue.* The text uses role names the reader does not know:
  - "the user", as in "the user's decision" and "user-confirmed";
  - "the project's controller", which "took each review page's recommendation unchanged";
  - "executor reading".

  The delegation disclosure is commendable, but it is only meaningful if the reader knows what
  "the controller" is: a person, a script, or an AI agent.
- *Fix.* Say "the investigator" for "the user". Define "controller" and "executor" once, in
  §4.2.11, stating what each is and what authority it had.

**CL4 · Minor** · `methods` (1,086 lines for §3–§4.2)

- *Issue.* For an arXiv cs.LG paper, the methods carry provenance a reader does not need inline:
  - thread pinning;
  - float-association order;
  - the ten deviations;
  - placeholder indexes.

  The μ pipeline, which is the paper's core object, gets no figure in §4.2 beyond a flowchart.
- *Fix.* Keep §3 and a two-page §4.2 (the pipeline figure, the equations for r_k and t_ℓ, the
  count, the θ\* rule, the controls). Move §4.2.9–§4.2.11 and most of §4.2.4's structural facts
  to an appendix.

**CL5 · Nit** · `methods:833-835`

- *Issue.* "C5 is the control that varies with the backbone". C6 does too, because it is per
  cell from training.
- *Fix.* Write "C5 and C6 are the controls that vary with the backbone; C5 is the CPU one".

**CL6 · Nit** · `methods:1042-1043`

- *Issue.* "The amendment's tag, `prereg-v1.1`, reached GitHub at 2026-11-20T19:50:30Z". The
  receipt in the activity API is for the push to `main` and the creation of `phase3-grid`, both
  at `8578bfd`. The tag went in the same push and peels to `245cfd7` (ledger Entry 14).
- *Fix.* Write "pushed together with the tag; GitHub recorded the push at…", and give both
  commits.

---

## Appendix: computations done for this review

All of these ran on the CPU, from `prereg/predictions-v1.csv` (the P0 values, filed before
training), primary rows only.

- **Spearman(count, fraction) within domain** (W2). This uses average ranks over
  `unstable_count` and `frac_unstable`. The values are 0.220 (time series, n = 9), −0.429
  (audio, n = 6) and 0.767 (tabular, n = 9). The same code reproduces the drafts' Spearman(count,
  n_modes) of 1.000 / 0.956 / 0.996, which checks it.
- **Additivity of log |U|** (W4). For each domain, a two-way decomposition without replication
  of log `unstable_count` on dataset × backbone gives these shares of the sum of squares:

  | Domain | Dataset | Backbone | Interaction |
  |---|---|---|---|
  | Time series | 0.926 | 0.074 | 0.00008 |
  | Audio | 0.000 | 1.000 | 0.00000 |
  | Tabular | 0.650 | 0.349 | 0.0014 |
- **Residual stable pairs** (W6). The residual is (1 − `frac_unstable`) × `n_modes`. For audio
  this gives AudioMNIST 102 / 67 / 544 and SpeechCommands 5 / 0 / 346, for B1 / B2 / B3.
  - The 64-draw predictor min–max ranges of the audio fractions do not cross θ\*_audio, so the
    split is stable to predictor draws.
  - Data-side error is not available (W6).
- **H1 and H2 joint reachability** (context for W2 and W8). Every strict benefit ordering and
  every positive/negative split was enumerated per domain. For the 9-cell domains, up to three
  misclassified cells were allowed to be unresolvable.
  - In every domain an outcome exists with ρ ≥ 0.5 and BA ≥ 0.75. The two confirmatory tests
    are therefore not incompatible, and I do not claim they are.
  - In audio, the reachable combinations rely on imbalanced sign splits (W8).
