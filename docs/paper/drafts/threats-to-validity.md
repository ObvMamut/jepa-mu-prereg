# Draft — §7 Threats to validity (expands `docs/paper/outline.md` §7)

**Status.** Assembled at M7 on 2026-12-06 from the pre-result draft pushed at `6c99ac8`, for the
framing the decision tree resolved to (B6 as the headline, B7, B3 in all three domains, and B5;
results template §11). The section was written branch-neutral, so it carries no branch blocks
and none was kept or dropped. Its eight placeholders are filled from gate-ledger Entries 15–23
(the variance reviews, the budget projections, the ledger's account of every mid-study fix, and
the last push), `docs/paper/drafts/results.md` (§5.1 and Appendix C), and the full text of
arXiv:2609.32481, fetched on 2026-12-06. Threat I1 also gains the GPU re-measurement of the mask
draw (`docs/paper/exploratory/d26/out/summary.csv`; Entry 23), and a few sentences about events
that have now happened move into the past tense. The external-validity threats are renamed from
E1–E4 to Z1–Z4, so that they no longer share a letter with exploratory analyses E1–E5. The
M7 report lists every change: `.superpowers/sdd/2026-11-19-phase3-grid-stack/task-M7-METH-report.md`.

*M7 fix round* (2026-12-06, task M7-FIX, after the two whole-paper reviews `review-M7-A.md` and
`review-M7-B.md`; the controller's rulings, recorded in Appendix A.4.7 and gate ledger Entry 24).
§7.0's C1 row adds that, with anchor OK false, a null cannot be separated from an implementation
fault either (B-C1). I2's "Not covered" gives the realised count in place of "How many cells are
affected is not known": 45 of 72 Arm P runs, 17 cells with one such seed or more, 13 with all
three (B-I1; `docs/paper/exploratory/e2/out/e2a_cells.csv`). C2's "Not covered" adds the realised
attentive-minus-linear gaps on Arm P, 4.1683, 28.5671 and 3.6959 points (B-M12, extended from
audio to all three domains; `results/scorecard.md`, attentive table). C3's direction sentence is
written for a negative Δ (B-M5).

*History before the results.* Drafted 2026-11-30, during P4, before any hypothesis had been
evaluated. It expands the outline's ten threats (written 2026-11-09 and revised 2026-11-18) with
what the study had learned about its own instrument since the first GPU run. The verdicts of
H1–H5 were then unknown, so every statement below either holds under every outcome branch of
outline §4, or names the verdicts it assumes. The text quotes no benefit, correlation or sign
result, interim or final. Its placeholders marked what only the finished grid could supply.
Revised the same day (task A4), before any result: I1 follows
exploratory analysis E5 as reconciled in `exploratory-plan.md` §6b, and the gauge sentences in
the decoupling threat and Z1 (then labelled E1) follow the investigator's pre-result rulings 1 and 3. Revised again on
2026-12-03, after the P6 gate and still before any result: I1 records the Arm S cap/clock finding
(Entry 19), and I1, I4 and I6 count the incidents through P6 (Entries 17–21). A further
revision the same day gives I5 the P5 and P6 smoke results (Entries 18, 20) and replaces I1's
P1 slowdown count with Entry 17's correction (erratum 9). Two last revisions that day apply an
independent fact-check of these changes. The review itself is kept outside the repository; its
findings and the changes they led to are listed in
`docs/paper/drafts/reports/2026-12-03-disclosures-r4-report.md` ("Round 3" and "Round 5"). I1's
regime claim is scoped, I1 now says that a plateau stop does not show parity where Arm S ran
faster, with the margin worked out for one run, and three smaller statements are tightened.

**How to read each threat.** Every threat has three parts:

- **Threat:** what could make a conclusion wrong;
- **Mitigation:** what the design does about it;
- **Not covered:** what the mitigation leaves open.

The third part is the point of the section. A threat whose mitigation is presented as complete
is a threat that has been hidden.

**Sources.**

- The outline's §7, which itself draws on `research-question.md` §6, `experiment-design.md` §7
  and `decision-memo.md` §6.
- The specifications 02 (training), 04 §7.7 (multiplicity), 05 §5.5–§5.6 (gates and ladder),
  06 §6–§7 (determinism and tests), and 07 D9 (the μ scope).
- Gate-ledger Entries 6–21 and Appendix D.

---

## 7.0 Overview

We sort the threats into the four classical families:

- **internal:** is the measured benefit Δ caused by the JEPA objective, within these cells?
- **construct:** do the measured quantities mean what the hypotheses say?
- **external:** how far does a result travel beyond these cells?
- **statistical conclusion:** are the decisions sound at this sample size, under these rules?

The construct-validity labels C1–C7 name threats. They are unrelated to H5's controls C1–C6, which
this section always writes as "control C1" … "control C6". The external-validity threats are
labelled Z1–Z4, a letter no other label in the paper uses, so that they cannot be confused with
the exploratory analyses E1–E5 of `exploratory-plan.md`, which this section always writes as
"exploratory analysis E1" … "E5". The symbols $\lvert U\rvert$ (the
unstable count, H1's statistic) and $f$ (the unstable fraction, H2's) are those of the notation
table in Methods §3.

| # | Threat | Main mitigation | Main residual |
|---|---|---|---|
| I1 | Compute is matched in measured GPU time on a throttling laptop | one machine; throughput checks and a power guard; no pause inside the GPU-seconds; an exact log-only check of the mask-draw bias (exploratory analysis E5) | GPU-seconds are not FLOPs; parity needs equal clocks, and laptop thermals broke it in two tabular cells, and it was not checked in four more; Arm P's mask draw makes Arm S's cap up to 8.3 % too generous |
| I2 | The primary checkpoint is selected by a pretext signal | a frozen rule; a recorded review; the fixed-horizon re-read | the re-read has one seed; the arms select asymmetrically; L2 and control C6 can be coupled to an early checkpoint |
| I3 | The cosine runs to the cap, and the plateau rule truncates it | the same fixed curve for both arms; the fixed-horizon re-read | the primaries are un-annealed, and the re-read is asymmetric |
| I4 | Interrupted runs | the bitwise resume path; reconciliation; no run dropped | the resumed runs were not re-run |
| I5 | Single-GPU, non-bitwise risk | an attention bitwise diagnostic; resume tests; the capture fix | within-process, one-step evidence; the claim is same-machine only |
| I6 | Mid-study fixes to the instrument | test-first fixes, each recorded in the ledger | classified by people who had seen the interims |
| C1 | μ at initialisation, not after equilibration; dimension and saturation; one data-side draw | a scoped claim; the trigger rule; the equilibrium readout; pre-declared exploratory comparisons | a null cannot separate "wrong instrument" from "no transport"; with anchor OK false, nor from an implementation fault (§5.4.1); a success cannot separate stability from dimension |
| C2 | Benefit is defined by a probe | kNN and attentive context; a pinned protocol | no fine-tuning endpoint |
| C3 | Benefit is measured against a specific Arm S | equal tuning; the same schedule; the Arm R floor | no augmentation, and a 2-point LR sweep |
| C4 | Backbone and predictor are entangled | side-ablated μ controls | no full factorial; μ's two backbone orderings disagree |
| C5 | The rank mediators are contested | two-sided RankMe; the retrieval audit | the mediators are themselves instruments |
| C6 | μ's data side assumes a shared basis that the data only loosely supply | the decoupling residual is measured and filed per row | the counts are tested outside the theory's decoupled regime, to a row-dependent degree |
| C7 | H1 and H2 test two different summaries of μ | both are named, and their agreement is a P0 fact | a split verdict is a statement about the summary |
| Z1 | No upward extrapolation | the claim is framed as small-scale backbone selection | untestable here |
| Z2 | One JEPA instantiation | stated scope | teacher-free JEPAs untested |
| Z3 | Dataset selection | slot and alternate rules published | 8 datasets, not a sample |
| Z4 | One GPU type; constants derived from the hardware | pinned conventions; disclosure | tabular horizons are this laptop's |
| S1 | Small n | within-domain primaries; stated power | H1 is weak below ρ ≈ 0.6 |
| S2 | Seed variance above the plan | a review trigger; fixed seeds | two cells exceeded the trigger |
| S3 | Tabular may be noise-limited | disclosed as a residual risk | it may contribute to sign analyses only |
| S4 | Single-seed reads and Monte Carlo error | MC bands; a tie tolerance; labelled point estimates | Δ_fix has no CI |
| S5 | Multiplicity, and a point-threshold pass rule | the confirmatory family is {H1, H2}, decided by fixed rules | no alpha spending; H2 can pass while a domain's interval includes 0.5 |
| S6 | Frozen thresholds and interim peeks | external timestamps; powerless interims | the peeks were seen; some confirmations were delegated |

Where the outline's items went:

| Outline item | Now |
|---|---|
| 1 | Z1 |
| 2 | Z2 |
| 3 | C2 |
| 4 | S1 |
| 5 | S3 |
| 6 | C4 |
| 7 | Z4 and I5 |
| 8 | S6 |
| 9 | Z3 |
| 10 | C5 |

I1–I6, C1, C3, C6, C7, S2, S4 and S5 are new. They come from what P0–P3 taught us about the
instrument, from the specifications' own analysis rules, and from a referee read of the drafts.

---

## 7.1 Internal validity

### I1. Compute is matched in measured GPU time on a throttling laptop

**Threat.** "Total-compute-matched" is operationalised in CUDA-event GPU-seconds, not FLOPs
(02 §2.2):

- Arm S's cap is the mean, over Arm P's three seeds, of the GPU-seconds Arm P had used at its
  primary stop decision.
- Each Arm S run stops at the epoch boundary nearest that cap.

GPU-seconds per training step depend on the clock the GPU runs at, and a laptop GPU's clock
depends on its temperature. The P and S runs of a cell run at different times, in queue order.
A difference in thermal state between them therefore changes how many epochs of work S receives
for the "same" compute. Two further effects add to this:

- the GPU-seconds since the last checkpoint die with a crash, an accepted, bounded bias in the
  cap (02 §8.4, invariant 4);
- the throughput checks themselves vary from run to run (P2: 0.979–1.810 of the pilot reference;
  P3: 0.903–1.040; Appendix D.6). That shows GPU time per unit of work is not a fixed constant
  of this machine, although part of the spread reflects the pilot references themselves.

A further effect is systematic, and it has a known direction. Red-team ruling 20 chose CUDA-event
timing partly because it would exclude host-side work that differs between the arms, JEPA's mask
sampling among them. A later pre-registration pin (A20) put Arm P's per-step mask draw in the main
process, and the code draws it inside the timed step. CUDA events count the time the GPU sits
idle while the host works, and Arm S has no host-side mask work, so Arm P's GPU-seconds, and with
them Arm S's cap, are inflated by the draw. A CPU micro-benchmark of the sampler against the
pilot's step times (an engineering measurement) bounds the draw at 4.5–7.7 % of Arm P's step in
time series and audio and at most about 1.5 % (1.53 %, Adult b2) in tabular, so the cap is up to
8.3 % too generous to Arm
S with the trainer on a performance core, and up to about 37 % on an efficiency core (where the
draw's share reaches about 27 %). The trainer
was observed on performance cores in all 30 busy-thread samples taken during one Arm P run.
After the results existed, the share was re-measured on the GPU itself, under the investigator's
pre-approval D26 (Entry 17); the re-measurement measures timing only. It timed the trainer's
own mask draw inside the trainer's own GPU-seconds bracket, in each cell's real Arm P
configuration, and puts the median share at 2.90–7.70 % in time series, 4.38–5.93 % in audio and
0.67–2.06 % in tabular (Appendix C). It ran at 0.884–1.040× the real finals' step time and
0.911–1.260× their busy SM clock (Entry 23). The tabular maximum, 2.06 %, is above the
micro-benchmark's 1.53 %. The bias favours Arm S, so in expectation it lowers Δ = P − S whatever
Δ's sign: in a cell where a final's checkpoint moves, the primary Δ understates Arm P's advantage, or overstates its deficit;
where only an LR-sweep point's checkpoint moves, the bias can act only through the learning-rate
choice, and its direction in that cell is not established (Methods §4.3.3).

**Mitigation.**

- **One machine, one stack, and one thermal regime until late in P5.** The timing-run references,
  and so the planning numbers, were measured in the software-slowdown regime most of the grid ran
  in.
  - Over the P1 queue window the GPU sat in software thermal slowdown (reason `0x20`) in 2,417 of
    2,556 samples (94.6 %). It had no hardware slowdown, stayed on mains throughout and peaked at
    84 °C. These are Entry 17's corrected figures (erratum 9), which replace Entry 8's.
  - The 1-epoch shape-run references were measured cold instead, so a long run's throughput
    ratio against them comes out lower (Entry 17).
  - The thermal regime changed on purpose once, late in P5, when the investigator raised the
    laptop's rear for airflow (Appendix D.4.4, incident 9). The last 26 trained P5 rows and all
    of P6 then ran with no software slowdown (Entries 18, 19, 21).
  - The power episodes of Appendix D.4.4 (incidents 4–7) were departures of another kind. They
    left no final's GPU-seconds measured under a clamp or off mains (Entries 17, 19).
  - Even inside the slowdown regime the clock still varied. So the two arms of a cell did not
    always run at the same clock (see "Not covered").
- **A tracked derate.** The weekly clock derate read 0.9574 and 0.9697 at the P2 and P3 gates,
  0.8895 at P4 (mostly the workload mix, plus one clamped sweep row), and 0.9509 and 0.9755 at P5
  and P6 (Entries 15–17, 19, 21). It is a median over a week, so it shows whether slowdown eats
  into the budget, not whether a cell's two arms ran at the same clock.
- **A throughput halt.** A run below 75 % of its pilot rate halts the queue at the next row
  boundary. It fired three times: once in P4, on an LR-sweep row slowed by an EC power clamp, and
  twice in P5, on two helena-b1 Arm S finals slowed by software thermal slowdown (Appendix D.4.4,
  incidents 4, 8 and 9). The halted rows stand as run (05 §5 item 5): the halt protects the rows
  after it, not the row that tripped it.
- **A power guard (from P4).** A watchdog stops the queue on a power clamp or a loss of mains
  power, and the trainer resumes from its last checkpoint with the partial epoch's GPU-seconds
  discarded (Appendix D.4.4). At the P4, P5 and P6 gates, the checks found every final's recorded
  GPU-seconds clean of clamps and of time off mains power (Entries 17, 19, 21).
- **No pause inside the GPU-seconds.** Cooldowns are allowed only between runs, precisely so that
  no pause enters the GPU-seconds measurement (06 §5.3). The guard stopped a final mid-epoch once
  (Appendix D.4.4, incident 6), and the run resumed about 30 min later. Its partial epoch was
  discarded on resume, so that pause did not enter the GPU-seconds either (Entry 17).
- **Averaging.** The cap averages three P seeds.
- **An exact check of the mask-draw bias.** The cap is read only by Arm S's stop test, and a
  smaller cap only stops the same trajectory earlier. Exploratory analysis E5, declared before
  any final result, therefore re-applies the frozen stop rule to the training log of every Arm S
  run, finals and LR-sweep points, after P6, with the cap reduced by each cell's measured mask
  share on a performance core (E5-P, the realistic reading) and on an efficiency core (E5-E, the
  upper bound). It reports per domain how many Arm S runs would change their stop epoch or
  primary checkpoint. For each affected cell (one in which the reading moves an Arm S primary
  checkpoint, of a final or of an LR-sweep point) in which a final's checkpoint moves, it reports,
  as a labelled proxy with no probe re-run, Arm S's validation top-1 at the checkpoint it would
  have selected had it stopped at the earlier epoch, beside the same at the recorded primary, both
  from the training log. It reports no Δ: a moved checkpoint was never kept, and re-creating it
  would mean re-training (`exploratory-plan.md` §6b). It needs no GPU.

**Not covered.**

- The mask-draw bias is bounded, not removed. The primary Δ keeps it, and exploratory analysis E5
  never changes a verdict. Where exploratory analysis E5 finds an Arm S checkpoint that would
  change, the earlier checkpoint is never kept (checkpoints are garbage-collected), so its
  sensitivity read is the validation-metric proxy, not a Δ; the GPU re-measurement re-measured
  the share, not the Δ. In the cells where a final's checkpoint moves, the text states the
  direction, fixed in advance: the primary Δ is biased downward,
  against Arm P, whatever Δ's sign. The bias differs across cells, so it can also touch
  within-domain ranks.
- **Parity under a GPU-second cap needs equal clocks, and laptop thermals broke it in two tabular
  cells.** The investigator ruled at the P5 gate that both cells are recorded as facts and
  disclosed here, with no re-run (Entry 19).
  - *Why the clock matters.* A GPU-second buys more work at a higher clock. cap_S is measured on
    a cell's Arm P finals, so an Arm S run at a lower clock than those finals gets fewer epochs
    for the same GPU-seconds, and one at a higher clock gets more.
  - *Why a plateau stop does not settle it.* The clock changes the time per epoch, not the
    training trajectory. An Arm S run that stops on its own plateau stops at the same epoch at
    any clock at which the cap does not bind first, because the plateau reads the validation
    trajectory. At a lower clock each epoch costs more GPU-seconds, so the cap can bind before
    the plateau fires.
  - *Where the cap bound.* In P5 it bound in 8 of the 45 Arm S finals, all in two cells:

    | Arm S final | stopped by | epochs | GPU-s / cap_S | median SM clock (MHz) | clock, S / P |
    |---|---|---|---|---|---|
    | helena-b1 s0 | `compute_cap` | 35 | 697.4 / 685.8 | 1091 | 0.87 |
    | helena-b1 s1 | `compute_cap` | 30 | 678.8 / 685.8 | 712 | 0.57 |
    | helena-b1 s2 | `compute_cap` | 36 | 692.3 / 685.8 | 1113 | 0.89 |
    | helena-b1 s3 | `compute_cap` | 28 | 684.9 / 685.8 | 712 | 0.57 |
    | helena-b1 s4 | `plateau` | 36 | 586.6 / 685.8 | 1387 | 1.11 |
    | jannis-b1 s0 | `compute_cap` | 18 | 660.1 / 677.3 | 1327 | 1.09 |
    | jannis-b1 s1 | `compute_cap` | 19 | 694.9 / 677.3 | 1357 | 1.11 |
    | jannis-b1 s2 | `plateau` | 18 | 657.9 / 677.3 | 1357 | 1.11 |
    | jannis-b1 s3 | `compute_cap` | 19 | 694.4 / 677.3 | 1350 | 1.10 |
    | jannis-b1 s4 | `compute_cap` | 19 | 694.3 / 677.3 | 1350 | 1.10 |

    The clock ratio divides each run's median busy SM clock by the median over its cell's Arm P
    finals, 1252 MHz in helena-b1 and 1222 MHz in jannis-b1. A run can pass cap_S by up to half
    an epoch, because it stops at the boundary nearest the cap (Methods §4.3.3).
  - *helena-b1: against Arm S.* Seeds 0–3 ran before the physical fix. Seeds 1 and 3 were held at
    712 MHz by the software slowdown and got 30 and 28 epochs; seeds 0 and 2, at about 1100 MHz,
    got 35 and 36. Their plateau would have fired at epochs 38–41, unless a later epoch had set a
    new best. Seed 4 ran after the fix, at full clock, and reached its own plateau at epoch 36
    with 99 GPU-s of the cap unused. The shortfall is in epochs, and the clock set it.
  - *jannis-b1: toward Arm S.* All five seeds ran after the fix, at about 1.10× the clock of the
    Arm P finals, which had run hot, with software slowdown in 86 % of their busy samples. Four
    seeds still reached the cap, after 18–19 epochs. The same GPU-seconds therefore bought Arm S
    about 10 % more work than Arm P received. This tilt adds to the mask-draw bias above; in
    helena-b1 the clock works against it.
  - *The other seven tabular cells.* Every Arm S final stopped on its own plateau, so no observed
    stop epoch was set by the clock, although the cells' S/P clock ratios ranged from 0.88 to
    1.11 (Entry 19).
    - Four of these cells ran Arm S faster than Arm P: helena-b2, helena-b3, jannis-b2 and
      jannis-b3, at S/P 1.08–1.11. There the faster clock left S more room under the cap, and a
      plateau stop does not show that parity held. At P's clock the same epochs would have cost
      more GPU-seconds, so a stop that came close to cap_S could have been a cap stop instead.
    - The margin need not be large. jannis-b1 s2, in the table above, stopped on its plateau
      at epoch 18, at 657.9 of 677.3 GPU-s, at 1.11× P's clock. If its epochs had cost about
      6 % more at P's clock (assuming equal epoch costs; less than its 11 % clock lead), the cap
      would have fired at epoch 17, one epoch before its plateau.
    - The arithmetic, under Arm S's stop rule (Methods §4.3.3). The cap test at epoch $e$ adds
      half an epoch's predicted cost, $G_S(e) + G_S(e)/(2e)$, and the plateau wins a tie at the
      same boundary. At 3 % more cost, epoch 18 would still end on the plateau. The cap fires
      first, at epoch 17, only if the cost rises by $677.3 / (621.4 \times 35/34) - 1 \approx$
      5.9 %, where 621.4 GPU-s is epoch 17's share of 657.9 at equal epoch costs.
    - Entries 17–21 do not check whether any Arm S final in those four cells came within that
      margin.
  - *Equal clocks are not guaranteed even in one thermal state.* At the P4 gate, sc35-b1's Arm S
    finals had all stopped at the cap, at 1042–1072 MHz against Arm P's 1080–1147 MHz at the same
    temperature and power. The P1 pilots showed the same gap, so the gate judged it a property of
    the supervised workload, not a change in the environment, and found parity to hold in the
    pre-registered sense: equal GPU-seconds on the same hardware (Entry 17).
  - *Why the safeguards did not catch it.* The power guard reads the power limit and mains, not
    the clock. The throughput halt fires only below 0.75, after the row has trained: helena-b1's
    seed 2, at 0.89 of Arm P's clock, passed it at 0.866 (Entry 18).
- Beyond the cells above, we do not estimate how much thermal variation moves an S stop epoch,
  and no run was repeated in a different thermal state to measure it.
- A replication on other hardware, or on this laptop in another season, should expect different
  S stop epochs even with identical code and seeds (threat I5).
- The matching is of *measured time on this GPU*. A reader who wants FLOP-matched comparisons
  must recompute from the logged steps.

### I2. The primary checkpoint is selected by a pretext signal

**Threat.** Arm P's primary checkpoint, the one the benefit endpoint reads, is the epoch e\* of
the lowest validation JEPA loss under the frozen rule A15. Training then stops `patience` epochs
later (02 §1.6). That criterion is a pretext signal: nothing guarantees that the epoch with the
lowest validation JEPA loss is the epoch with the most linearly decodable representation.

The P2 variance review (Entry 15; 05 §5.5 item 3) found this mechanism at work in one
time-series cell, `pendigits__b1`, whose Arm P seed SD exceeded the 4-point review trigger:

1. **The loss minimum came early.** The validation JEPA loss reached its minimum early, around
   the end of the 15-epoch warm-up.
2. **The rank was still climbing.** At that point the representation's effective rank (RankMe)
   was still rising steeply, on nearly identical curves in all three seeds.
3. **A small timing difference became a large representational one.** One seed's minimum came a
   few epochs earlier than the others'. Its primary checkpoint therefore sat much lower on the
   rank curve, and its probe accuracy followed the rank, not the loss.
4. **No bug.** The probe was not the source, and the rule ran exactly as written.

In short, the selection rule converts small differences in *when* the pretext loss bottoms out
into large differences in *what* the endpoint reads.

Three consequences follow, and none depends on the sign of any result:

- **Variance.** The rule can inflate Arm P's seed variance wherever the loss minimum falls on a
  steep part of the representation's trajectory. That directly costs sign-resolvability (threat S2).
- **Asymmetry between the arms.** Arm S selects its primary on validation top-1 accuracy (02
  §2.3), a criterion much closer to its own endpoint. The two arms are therefore read at
  checkpoints chosen by criteria that are not equally aligned with the endpoint. In any cell, and
  whatever the sign of Δ there, part of Δ's magnitude and variance may reflect *where the rule
  reads Arm P*, and not only what JEPA pretraining banked.
- **Coupling with the early-rank statistics.** When e\* falls this early, the endpoint is read on
  the early rank trajectory itself. Two pre-registered quantities are built from that same
  trajectory: the mediator link L2, Spearman(early-rank slope over epochs 0–5, benefit), and
  control C6, the RankMe slope over epochs 0–1 (Methods §4.2.8, §4.5). Both can then correlate
  with benefit *mechanically*. A faster early rise in rank puts the representation higher on its
  curve at an early e\*, and the probe there reads higher, whatever pretraining banked. The
  coupling would push L2 toward "holds", and so H4 toward support, and it would push H5 toward a
  shortfall decided by control C6. Its direction is known. Its size is not.

**Mitigation.**

- **A frozen rule.** The rule was pre-registered and is applied identically across seeds and
  cells. Its relative threshold makes it the same rule in every domain, whatever the scale of
  that domain's JEPA loss (02 §1.6). A rule chosen after seeing the trajectories would be a
  forking path of its own.
- **A review that could not change the rule.** The review was allowed only to look for a bug or
  to record the fact. It found no bug and changed nothing: not the thresholds, seeds, arms or the
  stopping rule (Entry 15).
- **A built-in sensitivity analysis.** The protocol's own sensitivity analysis targets exactly
  this: seed 0 of every cell continues to the epoch cap (the fixed horizon, H_fix), and
  Δ_fix = (P seed 0 at H_fix) − (the mean of the five S primaries) is reported beside Δ (02 §1.6).
- **A visible trajectory.** The mediator logs, a full singular-value spectrum every quarter-epoch
  for every pretraining run, let a reader see where each primary checkpoint sits on its rank
  curve.
- **A pre-declared check of the coupling.** The distribution of e\* per cell, in epochs and as a
  fraction of the stop epoch, and L2 and Δρ(|U|, control C6) recomputed on Δ_fix, are
  pre-declared as exploratory analysis E2 (`exploratory-plan.md`). They were declared before any
  final result and are never promoted to a verdict.

**Not covered.**

- Δ_fix rests on one seed per cell, so it carries no seed CI. It cannot by itself separate the
  selection effect from seed noise (threat S4).
- The coupling of L2 and control C6 to an early e\* is bounded only by exploratory analysis E2,
  which inherits Δ_fix's
  single seed and is exploratory. The frozen verdicts of H4 and H5 are computed on Δ as filed.
- The fixed-horizon read is ladder item 3, so a budget emergency could have dropped it (05 §5.6).
  The ladder was never activated: no phase gate projected the study above 240 GPU-h (Entries
  15–17, 19 and 21), and Δ_fix is available for all 24 cells (§5.1).
- How many runs the rule reads early is known from exploratory analysis E2a: Arm P's e\* fell
  inside or at the end of warm-up in 45 of 72 runs (17 cells with at least one such seed, 13 with
  all three; Appendix C). How much this moves each cell's Δ is not: the fixed-horizon read has
  one seed and is asymmetric (threat I3). One cell crossed the trigger in P2, and none in P3.
  In P4 one more did, `sc35__b1`, where the validation-loss minimum of two of the three Arm P
  seeds fell inside the 4-epoch warm-up; the review again found no bug and recorded the fact
  (Entry 17). None did in P5 or P6 (Entries 19 and 21). A cell below the trigger can still carry
  the effect at a smaller size.
- An endpoint-aligned selection rule for Arm P was not pre-registered, and it is not reported.
  No exploratory analysis of one was run: at the P4 gate the investigator ruled that none would
  be added to exploratory analyses E1–E5 (Entry 17).

### I3. The cosine runs to the cap, and the plateau rule truncates it

**Threat.** Both arms use linear warm-up followed by a cosine decay to base/100. The cosine's
length is the **epoch cap, not the realised stop** (02 §1.2). The EMA momentum schedule
(0.996 → 1.0) is also stretched over the cap. Plateau stopping therefore truncates a fixed curve
early, and a primary checkpoint is typically taken near the peak learning rate, with no
annealing. This is a data-free calculation from the pinned formula (02 A23):

- a time-series run (cap 300, warm-up 15 epochs, patience 30) can stop no earlier than epoch 45;
- at epoch 45 its learning rate is still **≈ 97 % of base**;
- its EMA momentum is ≈ 0.9966;
- its primary checkpoint can lie even earlier, inside the warm-up (threat I2).

"Plateau" therefore means *the validation signal stopped improving under a nearly constant, high
learning rate*. It does not mean *converged*. Annealing is known to change representations, and
the change need not be the same for the two objectives.

```mermaid
flowchart LR
    accTitle: Where a time-series run is read, relative to its learning-rate schedule
    accDescr: A time-series run's schedule spans its 300-epoch cap. Warm-up ends at epoch 15, at peak learning rate. The primary checkpoint is the epoch of lowest validation loss, which can fall around or inside the warm-up. Training stops patience epochs later, and no earlier than epoch 45, where the learning rate is still about 97 percent of base. Only seed 0 continues to the cap, where the cosine is fully annealed, and that checkpoint gives the fixed-horizon sensitivity read.

    A["epoch 1<br/>best value tracked from here"] --> W["epoch 15<br/>warm-up ends,<br/>learning rate at its peak"]
    W --> E["e*: lowest validation loss<br/>→ primary.pt (what Δ reads)<br/>can sit near or inside warm-up"]
    E --> S["stop at e* + 30, and at epoch 45 or later<br/>learning rate ≈ 97 % of base at epoch 45"]
    S -.->|"seed 0 only"| H["continue to the cap, epoch 300<br/>cosine fully annealed<br/>→ hfix.pt (what Δ_fix reads)"]
```

**Mitigation.**

- **Comparability across seeds.** Tying the schedule to the cap is deliberate. Otherwise the
  schedule itself would depend on the stopping time, and runs would not be comparable across
  seeds (02 §1.2).
- **Symmetry between the arms.** Arm S uses the same cosine length, the cell's Arm P cap, so
  both arms truncate the same fixed curve (02 §2.1).
- **One fully annealed read per cell.** The fixed-horizon continuation gives one fully annealed
  Arm P read per cell (threat I2).
- **Recorded censoring.** Runs that reach their cap without plateauing are recorded as censored.
  One P2 run did so (`pendigits__b2`, Arm P seed 0, Entry 15).

**Not covered.**

- **Δ_fix is not a symmetric comparison.** It sets an annealed Arm P seed 0 against Arm S
  primaries that are themselves truncated, and Arm S has no continuation. It bounds the
  sensitivity of the P side only.
- **Truncation varies with the cap.** The fraction of the cosine a run sees before its plateau
  depends on the cap, and the caps differ *within* domains:
  - audio: AudioMNIST 100, SpeechCommands 80;
  - tabular: adult 399, helena 206, jannis 91 (Entry 10).

  Within-domain rankings (H1) therefore compare cells that were stopped at different points of
  their schedules.
- **No annealing-matched baseline.** We report no annealing-matched comparison of the two arms.

### I4. Interrupted runs

**Threat.** Which runs die is not random: long runs die more (06 §0). If an interrupted run
continued to a different result than an uninterrupted run would have, the interruptions would
bias exactly the long cells. Four runs were interrupted and resumed through P6 (Appendix D.4.4):

- an Arm S plateau pilot in P1 (an OOM kill);
- a seed-0 time-series final in P2 (an orderly power-off);
- a SpeechCommands sweep point in P4 (AC loss followed by a shutdown);
- a SpeechCommands Arm P final in P4 (AC loss; the power guard stopped it). Its GPU-seconds feed
  its cell's cap_S, and the discarded partial epoch's do not (incident 6).

A fifth run, a tabular LR-sweep point in P5, was stopped by the guard before its first checkpoint
and trained again from step 0 (incident 7). The other P4–P6 incidents interrupted no run: a power
clamp and two thermal halts slowed rows that ran to their end, two sweep rows trained partly on
battery, and one smoke failed on a harness defect before P6 started. P6 itself ran without
incident (Entries 17–21).

**Mitigation.**

- **A bitwise-tested resume path.** The resume path is bitwise-tested on the CPU in every test
  run, and on the GPU in every phase smoke (Appendix D.3.4).
- **Automatic reconciliation.** The queue reconciles reboots automatically. All four resumes
  loaded `ckpt/last.pt`, replayed the dropped epochs, and kept the cell's seed.
- **Nothing dropped.** No run has failed, been dropped or been re-seeded.

**Not covered.**

- None of the four resumed runs was re-run uninterrupted for comparison. Their equality with an
  uninterrupted run rests on the resume test, not on a direct check.
- The GPU variant of that test covers two FordA Arm P recipes. None of the four resumed runs
  uses those recipes.

### I5. Single-GPU, non-bitwise risk

**Threat.** Training runs with `torch.use_deterministic_algorithms(True, warn_only=True)`, so an
op that has no deterministic CUDA kernel runs anyway, with a warning (06 §6.2).

The capture that was meant to record those warnings never recorded the fused-attention
backward's warning, in any P1–P4 run. The smoke's "zero determinism warnings" check was therefore blind
for every attention shape until a fix that landed before P5 (Entry 16; Appendix D.3.5).

If the warned-about kernel were non-deterministic at our shapes, three things would be wrong:

- resumed runs would not reproduce uninterrupted ones (threat I4);
- reruns would differ;
- our same-machine reproducibility claim would be false.

**Mitigation.**

- **A direct diagnostic.** A diagnostic ran one training step's forward and backward ten times
  at each of the **34 attention shapes** the grid trains. It used the training code's own
  builders, flags, bf16 autocast and batch of 256, and **all 34 shapes were bitwise identical**:
  - a negative control shows the test can detect a difference;
  - the profiler confirms the warned-about kernel ran;
  - the reason it holds is that no sequence exceeds 64 tokens, one key block, so the backward
    has no reordered reduction.
- **The cross-process resume test.** It passed in every smoke, on two FordA Arm P recipes (B1 and
  B2), both of which contain attention through their transformer predictors.
- **A strengthened smoke.** From P5 on, the smoke runs the bitwise test on each phase's own
  shapes, and the fixed capture records the warning.
  - *P5* (Entry 18). The bitwise test ran the 12 attention shapes of the phase's 18, and all 12
    were bitwise identical. Each attention shape recorded exactly one attention-kernel warning,
    and the shapes without attention recorded none.
  - *P6* (Entry 20). Smoke #1 failed on a harness defect unrelated to determinism (Appendix
    D.4.4, incident 10), and its bitwise check passed. Smoke #2 found both anchor shapes bitwise
    identical, with one attention-kernel warning each.
- **A narrow claim.** Our reproducibility claim is deliberately narrow: same machine, within
  torch's deterministic-algorithms coverage. Cross-GPU-type reproducibility is not claimed
  (Appendix D.3.1).

**Not covered.**

- The diagnostic is *within one process* and covers *one step*. Cross-process bitwise identity
  is tested for only two recipes, and whole-run determinism for none.
- An op whose warning uses a wording that neither the old nor the fixed capture recognises would
  still go unrecorded.
- One unreproduced last-bit divergence of the CPU matrix-multiply path is on record. It can
  touch only the CPU probe fits' rerun identity, not a decision (Appendix D.3.6).
- On any other GPU, a rerun can at best agree statistically. Arm S's stop epochs will differ for
  the reasons in I1.

### I6. Mid-study fixes to the instrument

**Threat.** Four defects in the study's own checks and harness were found and fixed during the
grid:

- the GPU resume test compared a per-process memory counter (P1 smoke);
- the smoke's log check misread the blank validation rows that sweep points write by design (P2
  smoke);
- the determinism capture missed the attention warning (threat I5);
- the smoke's choice of base run met the fixed-horizon continuation with a `max_steps` cut in P6,
  which has no sweep rows, so its first row is a seed-0 `hfix` final (P6 smoke; Appendix D.4.4,
  incident 10).

Every such fix is a decision taken mid-study.

**Mitigation.**

- **Tests and evidence only.** Each fix changed tests, the smoke harness or evidence capture,
  never a run's computation. Each was written test-first, or checked before and after on the
  defect's own artefacts, and recorded in a dated ledger entry (Entries 7, 14, 16 and 20).
- **A separate track for code defects.** A code defect that does change computation would go
  through the pre-registered mid-grid fix rule (05 §4.4) instead. No such defect was found, from
  the P1 smoke through P6, the final evaluation sweep P7 and the scorecard, so no fix went
  through that rule (Entries 7–22).

**Not covered.** The classification of each fix, "evidence fix, not amendment", was made by the
same people who had seen the read-only interims (threat S6). The P6 fix was ruled by the AI agent
that operated the study, the controller (threat S6), alone: P6 ran overnight at a branch commit
the investigator had not yet seen, and the investigator approved its merge at the P6 gate
(Entries 20, 21).

---

## 7.2 Construct validity

### C1. μ at initialisation, not after equilibration; dimension, saturation and one data-side draw

**Threat.** The hypotheses test μ **at initialisation**. Its predictor side comes from the pinned
initialisation draws (std 0.02). μ after the predictor has equilibrated is neither
pre-registered nor computed (07 D9). The source paper
[arXiv:2610.02344, `costa2026drive`] limits the init-time quantity in two ways:

- it validates the quantity's rank relation on tabular data only;
- it calls the quantity null on images, where it measures its mediator after equilibration
  instead.

A second problem is specific to our narrow predictors:

- **Our counts sit near saturation.** At our initialisation, the count sits at or near saturation
  for flat data spectra.
- **The P0 run confirmed it.** **10 of the 24 primary cells** have a saturated unstable fraction
  (≥ 0.99; Entry 6).
- **The count tracks dimension in every domain, saturated or not.** $\lvert U\rvert$ ranks each
  domain's primary cells almost exactly as the valid-pair count
  $n_{\mathrm{data}} n_{\mathrm{pred}}$ does: Spearman 1.000, 0.956 and 0.996 in time series,
  audio and tabular. Tabular has no saturated cell, yet its correlation is 0.996. So within a
  domain the count ranks cells almost as a dimension count would, and whatever stability content
  it carries is a small residual on top (07 D9, scope risk 2; Methods §3.4).
- **The scale gap.** The paper's equilibrium predictor scale, λ_max(W_pᵀW_p) ≈ 0.8–1.1, is
  roughly 12× (B3) to 65× (B2) the square of our initial top singular value s_max.

A third problem is that the data side is one draw, and in audio the ranking rests on small
residuals (Methods §4.2.2, §4.2.4; the values in §4.7.3):

- **One data-side estimate.** Each row's data side comes from one row subsample of
  n = min(n_train, 20,000) rows (SpeechCommands has 84,843 training clips) and one mask stream of
  1,024 draws. The spread filed with each count is over the 64 predictor draws only, so the data
  side's sampling error is in no reported spread.
- **Audio's count does not separate its two datasets.** Both audio datasets have the same 1,024
  valid data modes, so the dataset share of log |U| in audio is about 10⁻⁶: within audio, H1 is
  in effect a test of backbone order. The count's ordering of the two datasets, and H2's audio
  split, rest on the pairs that stay stable, 0 to 544 of 98,304–262,144 per cell (AudioMNIST
  102, 67 and 544; SpeechCommands 5, 0 and 346, for B1, B2 and B3).
- **Time series is ordered mostly by input dimension.** There the dataset share of log |U| is
  0.926, and it mostly reflects the number of valid data modes, which there equals the input
  dimension: 16, 96 and 496 for PenDigits, ElectricDevices and FordA (Methods §4.7.3).

**Mitigation.**

- **The scope is stated in the pre-registration**, and the paper states it again here and in §3.
- **A pre-registered degeneracy trigger.** The pipeline trigger, which fires only if all 24
  primary cells are saturated or all are zero, was evaluated before the freeze and did not fire
  (10 saturated, 0 zero; Entry 6).
- **Freeze as filed, and disclose.** The investigator's ruling on the near-saturation finding
  was to freeze the predictions as filed and disclose it (Entry 6). A report-only readout
  rescaled to the paper's equilibrium scale (`frac_unstable_eq`) is filed beside every cell as
  an exploratory secondary.
- **Controls under H5.** H5's controls set |U| against dataset size, spectral slope, intrinsic
  dimension and the two side-ablated counts (controls C1–C5). Control C4 covers the data half of
  a dimension reading and control C5 the predictor half. Neither covers their product.
- **Pre-declared exploratory comparisons.** Two analyses are declared in `exploratory-plan.md`
  before any final result, and neither can become a verdict. Exploratory analysis E1 sets |U|
  against the product $n_{\mathrm{data}} n_{\mathrm{pred}}$ with H5's paired bootstrap and
  margin, and we state in advance that |U|'s content beyond dimension is supported only if |U|
  beats that product. Exploratory analysis E3 re-draws the data side once, on the CPU, with a
  second mask stream and a second row subsample (which differs only for the four datasets with
  more than 20,000 training rows), and reports how far the filed H2 classes and |U| orderings
  move; it cannot change a filed prediction.

**Not covered.**

- **If L1 fails, or H1 or H2 does not pass,** this design cannot tell "the init-time estimator is
  the wrong instrument here" from "the theory does not transport here". The paper gives both as
  H4's pre-registered reading; with anchor OK false, as here, the tree adopts neither, and an
  implementation fault is not made less likely (§5.4.1). The mediator chain can say which link
  failed, not why.
- **If H1 or H2 passes,** the success may reflect dimension more than stability, in every domain
  and not only in saturated cells. A product of two dimension counts could beat each one alone,
  so an H5 pass against controls C4 and C5 does not separate stability from dimension. H5's
  dataset-level controls are also tie-limited within domains. Only exploratory analysis E1 bears
  on this reading, and it is exploratory.
- **The data side's sampling error is not estimated.** Exploratory analysis E3 gives one second
  draw, not an interval.
  Where it moves a prediction, the filed prediction still stands, and the paper reports the move.
- **Within audio, H1 tests backbone order**, and its ordering of the two datasets rests on at
  most 544 stable pairs per cell. An audio result cannot be read as evidence that |U| distinguishes the two
  audio datasets.

### C2. Benefit is defined by a probe

**Threat.** "Benefit" always means the benefit seen by a frozen linear probe (with BN) at one
pre-registered layer. Two published findings show how much that choice can matter:

- linear probing can understate models whose pretraining objective favours local rather than
  global representations, which attentive probing recovers
  [arXiv:2506.10178, `psomas2025attention`];
- in a controlled comparison of pretext objectives under one fixed frozen-evaluation protocol,
  the ranking of objectives reversed between evaluation datasets
  [arXiv:2609.16551, `heidari2026pretext`].

No fine-tuning endpoint is measured.

**Mitigation.**

- kNN probes (k = 10, 20, 200) are reported as secondaries.
- One attentive-probe delta per domain is reported as context, with its parameter count, since
  probe capacity is itself a confounder.
- The probe protocol is pinned: a 3-point LR grid chosen on validation, three probe seeds, and
  the test split touched once.

**Not covered.**

- Every claim is a frozen-probe claim, and fine-tuning may order the arms differently.
- The attentive deltas are context, never an input to H1–H5. They are also ladder item 2, the
  second thing the ladder would have cut. The ladder was never activated (threat I2), so they
  are reported for every domain (Appendix C).
- The attentive-minus-linear gap at Arm P seed 0's primary checkpoint averages 4.1683 points in
  time series, 28.5671 in audio and 3.6959 in tabular (one seed; Appendix C); with no Arm S counterpart, it bears on what the linear
  probe reads, not on Δ.

### C3. Benefit is measured against a specific Arm S

**Threat.** Δ is the benefit over one matched from-scratch baseline. That baseline has several
features that make it weaker than a community supervised recipe on audio and images, and the
specification says so (02 §2.1):

- no augmentation, in either arm;
- one tuned hyperparameter, the base LR, chosen on a 2-point sweep {3e-4, 1e-3}, because G3 cut
  the sweep from 3 points on budget (Entry 10);
- training compute capped at Arm P's plateau compute.

**Mitigation.**

- Both arms get the same tuning budget, optimizer, schedule, batch and clipping, so the only
  intended difference is the objective.
- Augmentation is excluded from both arms, because applying it to one arm would unmatch them,
  and applying it to both would change the JEPA objective's meaning.
- An Arm R floor (a random-initialisation encoder, frozen) is reported per cell.
- A cell where every S seed hits its compute cap before plateauing is flagged as
  budget-censored.

**Not covered.**

- A stronger or longer-trained Arm S would lower Δ, so it could change the sign only of
  `forda__b3` (§5.1). Our claims are about benefit over *this* matched baseline.
- The tuning "parity" is in runs and rule, not in GPU-seconds: each arm gets the same number of
  sweep runs, each read at a quarter of its own horizon, so a cell whose Arm P plateaus early
  gives Arm S a small cap and short sweep runs (Methods §4.3.4).

### C4. Backbone and predictor are entangled (outline item 6)

**Threat.** The three pinned recipes cannot separate encoder architecture from predictor
parametrisation within a family. Predictor width alone has reversed small-scale method orderings
[arXiv:2610.32562, `kakati2026shared`]. Two recipe-level facts sharpen the point:

- **The masking interface is bundled with the architecture.** "Backbone family" includes how the
  family handles masks. B1 processes visible tokens only, while B2 and B3 must fill in masked
  positions (01 §4.3).
- **B2's tabular variant has an arbitrary order.** It convolves over a feature order that was
  pinned for uniformity across recipes, not for plausibility.

A third fact concerns μ itself.

- **μ makes two backbone predictions, and they disagree.** H3b's predictor-side scalar $T_b$
  orders the backbones B2 > B3 > B1. The count |U|, H1's statistic, orders them B1 < B2 < B3 in
  every primary dataset, which is the order of their valid predictor modes (Methods §4.2.6). The
  first is a claim about the predictor's stability factor, the second mostly about its width.

**Mitigation.** The side-ablated counts (controls C4 and C5) separate the data side from the
predictor side of μ (H3, H5). A claim about the mechanism of backbone effects is tied to H3b's
ordering by $T_b$, which is the pre-registered mechanism test, and the paper says that it differs
from the ordering by |U|.

**Not covered.** A full encoder × predictor factorial is future work. Neither backbone ordering
can show that predictor width, rather than the masking interface or the trunk, drives a backbone
effect.

### C5. The rank mediators are contested (outline item 10)

**Threat.** Effective-rank metrics can read *rising* rank while a model degrades
[arXiv:2610.09647, `wang2026rank`]. Probe accuracy and effective rank can both read healthy on a
representation that carries no usable instance information
[arXiv:2608.20516, `rabby2026graph`].

**Mitigation.**

- Rank is used only as a *mediator* (H4), never as an endpoint.
- It is logged two-sided, centred and uncentred, as full spectra.
- Every primary checkpoint passes a retrieval audit (MRR against a permutation null). Cells that
  fail it are flagged and kept, never deleted.

**Not covered.** The mediators are instruments with their own failure modes. A link verdict in H4
inherits them.

### C6. μ's data side assumes a shared basis that the real data only loosely supplies

**Threat.** μ's per-mode ratio pairs each drive $c_k$ with its own decay $a_k$ in one shared
eigenbasis (07 D4). Its stability results are proved under exact decoupling. The specification
expected that to hold nearly on the data side. The decoupling residuals filed at P0, before any
training, say otherwise:

- small only on the two all-numeric tabular rows, 0.031 (Jannis) and 0.043 (Helena);
- 0.16–0.36 on the other primary rows, and 0.475 on the anchor.

The values are in `prereg/predictions-v1.csv`, column `decoupling_residual`; see Methods §4.2.2 and, row by row, §4.7.3.
So the counts we test are computed by the paper's formula on data that violates its assumption to
a measured, row-dependent degree.

**Mitigation.**

- The residual was measured and filed with the predictions, not assumed. It is pre-registration
  output: no result could have shaped it.
- The tests ask whether μ's summaries *as computed* predict benefit. That question is well-posed
  whether or not the theory's assumption holds. A summary that predicts under a loose assumption
  could still serve as a gauge. Whether ours does is decided by the confirmatory tests, the
  mediator chain and a held-out confirmation, not by this argument (§5 and §6.2).
- No primary row has a negative $c_k$, the failure a non-symmetric masked cross-moment could
  produce.

**Not covered.**

- A null result cannot be pinned on the theory itself rather than on its assumption failing on
  these data. If either link of the mediator chain fails, the paper says the theory was tested
  *outside* its decoupled regime.
- A positive result cannot be credited to the theory's mechanism either: on the time-series and
  audio rows the decoupling is loose.
- The residual is filed per row, not tested as a moderator. Any analysis relating it to the
  per-domain accuracy of |U| or f is exploratory.

### C7. H1 and H2 test two different summaries of μ

**Threat.** The two confirmatory hypotheses do not test the same number. H1 ranks cells by the
unstable count |U| (`unstable_count`). H2 thresholds the unstable fraction
f = |U| / (n_data · n_pred) (`frac_unstable`) at its domain median θ\*_dom (Methods §4.2.4,
§4.2.6). Dividing by the valid-pair count removes the dimension effect that dominates |U| (threat C1), so
the two summaries need not order the cells alike, and on the filed primary cells they agree only
loosely:

- within-domain Spearman(|U|, f) is 0.220 in time series, −0.429 in audio and 0.767 in tabular;
- in audio they disagree about B3: |U| ranks the two B3 cells first and second in the domain,
  while f puts both below θ\*_audio and predicts their benefit negative.

A split confirmatory verdict, H1 passing and H2 not or the reverse, can therefore reflect the
choice of summary rather than the theory. And a sentence such as "μ predicted rank and sign"
would merge two instruments.

**Mitigation.**

- The paper names the two summaries separately everywhere (|U| and f, Methods §3), and it states
  each verdict against its own summary.
- Their agreement on the filed cells is a P0 fact: it is computed from the filed predictions
  alone, so it was fixed when they were and cannot have been tuned to any verdict.
- Exploratory analysis E4 (`exploratory-plan.md`) prints their agreement beside the H1 and H2
  verdicts, and fixes in advance how a split verdict is worded: as a statement about the summary,
  never as "μ predicts rank but not sign".

**Not covered.** The design has no third statistic that could adjudicate between the two
summaries, so a split verdict is a statement about the summary. The fraction was chosen for H2 so
that one threshold works across cells whose pair counts differ by orders of magnitude (Methods
§4.2.6), not to make the two tests agree.

---

## 7.3 External validity

### Z1. No upward extrapolation (outline item 1)

**Threat.** Everything is validated where pretraining costs hours on a 4 GB GPU. The regimes
where a go/no-go gauge would save serious compute (video, robotics, ImageNet scale) are exactly
the ones this hardware cannot test.

**Mitigation.** A gauge is claimed under one outcome only: both confirmatory hypotheses and H5
pass, the mediator chain holds in every domain, and a pre-registered confirmation on two held-out
datasets passes (the investigator's rulings of 2026-11-30, made before any result). Even there,
its decision value is framed as *backbone selection at small scale*, never as compute savings, and
it carries the sentence "here the gauge reads a dimension count".

**Not covered.** Whether anything here holds at scale is untested and unclaimed.

### Z2. One JEPA instantiation (outline item 2)

**Threat.** Only EMA-teacher, masked-latent JEPA training is studied
[arXiv:2301.08243, `assran2023self`], as implemented in the EB-JEPA stack
[arXiv:2602.03604, `terver2026lightweight`].

**Mitigation.** The scope is stated in every branch's universal non-claims (outline §4).

**Not covered.** Whether μ-like quantities govern teacher-free JEPAs, such as SIGReg/LeJEPA
[arXiv:2511.08544, `balestriero2025lejepa`], is untested.

### Z3. Dataset selection (outline item 9)

**Threat.** The eight dataset slots were chosen for test-set power and cost, not drawn at random
from UCR/UEA/OpenML.

**Mitigation.** The slot-selection rules, the pre-listed alternates and the G3 rules are all
published in the pre-registration. G3 swapped and dropped nothing (Entry 10).

**Not covered.** The claims are about these eight datasets.

### Z4. One GPU type, and design constants derived from the hardware (outline item 7, extended)

**Threat.** All numbers come from one GPU type. Two published findings bear on that:

- identical JEPA configurations have been reported to differ by up to 4 probe points across GPU
  types [arXiv:2609.32481, `xie2026jepa`, §4 and Appendix N];
- undocumented conventions can decide reproduction outcomes
  [arXiv:2608.10145, `singh2026evaluation`].

Beyond that, **some design constants were measured on this laptop and then frozen:**

- **The tabular epoch caps.** Each tabular dataset's cap is ⌊1.6 GPU-h ÷ its epoch time⌋, where
  the epoch time is the mean over the three backbones of the full-protocol epoch time measured
  here, divided by the thermal discount D (02 §1.2). That gives adult 399, helena 206 and jannis 91 epochs (Entry 10).
- **The micro-batches.** These were also fixed from P1 measurements.

A replication on a faster GPU that followed the same *rule* would train the tabular cells longer.
A replication that copied our *caps* would match our protocol but not our compute.

**Mitigation.**

- The four known fragility channels are each pinned in the pre-registration: the stopping rule,
  the probe layer, the endpoint type and the dataset conventions.
- The hardware-derived constants are published with the measurements that produced them, and
  every number is labelled single-GPU-type.

**Not covered.** The tabular training horizons, and so the tabular Δ, are partly artefacts of this
hardware.

---

## 7.4 Statistical-conclusion validity

### S1. Small n (outline item 4)

**Threat.** n = 24 cells, 9/6/9 per domain (21, or 9/6/6, after a gate-3 tabular drop, which did
not happen; Entry 10). Global cross-domain correlations are attenuation-fragile at this n: a true
ρ = 0.8 reads as about 0.66–0.72.

**Mitigation.**

- The primaries are within-domain.
- The global gate is demoted and reported beside its disattenuated version.
- The power statements are pre-registered planning statements (prereg; 04 §7.7):
  - H1's power at σ = 1.5 pts is 0.44 at a true within-domain ρ ≈ 0.6, 0.80–0.93 at 0.66–0.81,
    and ≥ 0.995 above 0.86;
  - H2 is most likely declared underpowered unless benefits are ≳ 3 pts in most cells of at least
    two domains.

**Not covered.** H1 is weak below ρ ≈ 0.6. A failed H1 at moderate true correlations is therefore
weak evidence of absence.

### S2. Seed variance above the planning envelope

**Threat.** Power was planned for cell seed SDs of about 1–2 pts (experiment-design §8), with a
review trigger at 4 pts (05 §5.5 item 3). In P2, one cell's Arm P seed SD exceeded the trigger.
The mechanism is I2, not a bug (Entry 15). In P3, none did. In P4 one more cell did,
`sc35__b1`, by the same mechanism (Entry 17), and in P5 and P6 none did (Entries 19 and 21).
These are the two cells that §5.1 reports above the trigger.

Larger-than-planned variance shrinks the set of sign-resolvable cells, which pushes H2 toward its
"underpowered" verdict. Even at the planned variance the unresolvable band is wider than 1 pt:
under the pre-registered hybrid interval, at a per-run SD of 1.5 pts, only about half of the
cells with a true 3-pt benefit resolve, so H2's underpowered verdict is the honest outcome when
benefits are small (prereg §5, H2, the correction to RQ:446; r2 F4; outline §7 item 4).

**Mitigation.**

- The seed counts are fixed at 3/5/3 for P/S/R. They are never cut, and never *added to* after
  seeing variance.
- The review trigger can only look for a bug or record a fact.
- H2's resolvability rule reports unresolvable cells rather than hiding them.

**Not covered.** If variance is high in many cells, H2 may be declared underpowered. The paper
then reports the realised SEs against the planned envelope (outline §4, the underpowered branch).

### S3. Tabular may be noise-limited (outline item 5)

**Threat.** Published tabular JEPA spreads are about 1 pt and flat-negative
[arXiv:2609.25541, `jeon2026jepa`].

**Mitigation.** This was disclosed as an accepted residual risk before any run.

**Not covered.** The tabular domain may contribute only to sign and mediator analyses (outline §4,
the mixed or scoped-validity branch).

### S4. Single-seed reads, Monte Carlo error and ties

**Threat.** Three things in the analysis are not seed-replicated or are subject to numerical noise:

- Δ_fix has one Arm P seed and is a point estimate without a CI;
- the bootstrap CIs carry Monte Carlo error;
- a statistic can tie a frozen threshold to within float rounding.

**Mitigation.**

- **Labelling.** Δ_fix is labelled a point estimate everywhere.
- **Fixed replicates and streams.** The bootstraps use B = 10,000 replicates (2,000 for H3), on
  frozen random streams and a frozen draw order.
- **Monte Carlo bands.** An order-statistic band is reported around every decisive bound. A bound
  whose decision flips within the band is flagged "MC-fragile", report-only.
- **A tie rule.** A comparison within 10⁻⁹ of a threshold is treated as a tie, and the
  pre-registered inequality settles it. This is an engineering pin, disclosed in the scorecard
  header.

**Not covered.** A decision flagged MC-fragile stands as computed, and the flag only informs the
reader.

### S5. Multiplicity, and a point-threshold pass rule

**Threat.** Five hypotheses over three domains create many ways to find something. One of the
fixed rules is also coarser than it looks. H2 passes if every scored domain's balanced accuracy is
at least 0.75 as a *point* estimate; no interval is required for a pass, while falsification
needs at least two scored domains whose interval's lower bound is ≤ 0.5 (prereg §5, H2; Methods
§4.6.3). With 6–9 cells per domain and imbalanced resolvable classes, balanced accuracy moves in
large steps, and its interval is wide. A data-free example: six resolvable cells, four positive
and two negative, where the prediction gets two of the positives and both negatives right. The
point balanced accuracy is (2/4 + 2/2)/2 = 0.75, which meets the pass threshold. The stratified
bootstrap draws all four positives from the two missed ones in 1/16 of replicates, more than
2.5 %, so the interval's lower bound is 0.5. So H2 can pass while a scored domain's interval still
includes 0.5; that domain counts toward falsification, which needs two.

**Mitigation.**

- **A fixed confirmatory family.** The confirmatory family is exactly {H1, H2}, and both are
  stated pass or fail in the abstract.
- **A strict positive bar.** A positive headline requires both to pass.
- **Rules, not p-values.** Decisions are threshold-based on fixed rules, not p-value-based.
- **Labelled secondaries.** H3–H5 are labelled secondary and cannot rescue a failed confirmatory
  family. Anything not enumerated in the evaluation specification is labelled exploratory (04
  §7.7).
- **Class counts beside every balanced accuracy.** The paper states that H2's pass rule is a point
  threshold, and it reports each domain's resolvable class counts and interval beside every
  balanced accuracy, so a reader can see how coarse each one is.

**Not covered.** No alpha spending is applied, by design. The protection is the freeze plus the
fixed rules, which is only as good as S6. The point-threshold pass rule stands as frozen: a pass
in which a scored domain's interval includes 0.5 is reported as a pass, with that interval beside
it.

### S6. Frozen thresholds and the interim-peek discipline (outline item 8, expanded)

**Threat.** Forking paths. Thresholds, rules or analysis choices could drift once data that could
move them had been seen. The μ pipeline itself, with its tokeniser, mask and aggregation, is
tunable.

**Mitigation.**

- **External timestamps before any grid data.** The μ pipeline, its inputs and its predictions
  were hashed and tagged (`prereg-v1`) and received by GitHub at 2026-11-18T19:28:02Z (Entry 6).
  The grid freeze (amendment 1, `prereg-v1.1`) was received at 2026-11-20T19:50:30Z, before any
  grid run (Entry 14). Both receipts come from GitHub's server, not the laptop's clock.
- **Checks at every launch.** Every launch re-verifies the tags, the manifests and the gate-1
  hashes (PF03–PF05; Appendix D.1.5). A threshold file could not change without the next launch
  refusing.
- **Interim peeks were planned and powerless.** The read-only interims after P2 and P3 were
  pre-registered (05 §5.5 item 7) and appended to the gate ledger under a banner stating that they
  change nothing downstream. The rules that could have acted on them are closed:
  - the queue order is frozen;
  - the degradation ladder is frozen, ordered and triggered only by the budget projection;
  - a variance review may only look for a bug or record a fact;
  - reordering the queue to chase promising cells is forbidden (06 §8.4).
- **Analysis keys frozen in advance.** The random streams, replicate counts and draw order were
  frozen before any data, and the scorecard is computed once.
- **Narrative claims frozen in advance.** The paper's claims under each branch were written
  before any data (outline §4).

**Not covered.**

1. **The peeks were seen.** The investigator, and the AI agent that operated the study (the
   "controller"), read both interims. Several discretionary acts followed them:
   - the P2 variance review (threat I2);
   - the ruling that the determinism-capture fix is an evidence fix, not an amendment (I5, I6);
   - the disk-pruning decisions;
   - the writing of this paper's prose.

   None of them changed a threshold, seed, arm, rule or computation, but their *framing* was not
   blind. The paper's protection is that the branch claims were fixed beforehand, and that no
   interim number appears in any section written after the peeks.
2. **Some confirmations were delegated.** The investigator delegated the review of the 18 pending
   G1 confirmations (prereg §16.4) and of the 30 Phase-3 readings to the controller. The
   controller took each review page's recommendation unchanged (Entries 7, 9 and 12). These
   readings were therefore confirmed as filed, but not reviewed item by item by a human. They
   were filed before any benefit data existed, so the delegation could not have been informed by
   outcomes. It is nonetheless a weaker check than a human review.
3. **Internal timestamps.** Rulings other than the two freezes are timestamped by a laptop clock
   that runs about 5 min slow and has no NTP (Appendix D.1.4). Their order is reliable, but their
   absolute times are not externally attested.
4. **The ledger's integrity.** The gate ledger is append-only by rule, not by mechanism. Its
   integrity rests on the git history, and on the private remote up to the last push. The last
   push on record was received by GitHub at 2026-12-03T17:00:37Z (server time), with `main` at
   `6c99ac8`, about 22 s before the final scorecard started (Entry 22). The ledger entries
   written after it rest on the local git history alone until they are pushed.

---

## Why it's written this way

*A note for the reader of this draft (the investigator), not for the paper.*

- **Written before the results, so it cannot be softened later.** The outline drafted this
  section first for exactly that reason. This expansion keeps the rule: it adds what the
  instrument taught us in P0–P3 and what a referee read of the drafts found (I1–I6, C1, C3, C6,
  C7, S2, S4, S5), and drops nothing from the original ten.
- **"Not covered" is the most important part.** Reviewers trust a threats section in proportion
  to how specific its admissions are. "The fixed-horizon read has one seed and compares an
  annealed P against a truncated S" is checkable. "Results may be sensitive to training length"
  is not.
- **Mechanisms, not numbers, for anything outcome-adjacent.** The P2 variance review is described
  by *how* the stopping rule turns timing into variance. Its accuracies and the interim tables
  are left out: the interims must stay powerless, and quoting them in the paper's prose would make
  the prose depend on a peek.
- **Every branch must survive the text.** Phrases such as "whatever the sign of Δ", "under a null
  branch" and "under a positive branch" keep each paragraph true whether the scorecard lands on
  full support or on an underpowered H2. Where a consequence depends on the outcome, the verdicts
  it assumes are named, not an outline branch number, because those numbers may change.
- **Engineering incidents appear here only when they threaten a conclusion.** The outages, the
  blind check and the mid-study fixes are told in full in Appendix D. This section keeps just
  the part that bears on inference (I4–I6), so the reader can weigh it without wading through
  logistics.
- **The four classical families** give a reviewer a familiar map. The mapping table shows that
  every one of the outline's original ten threats still has a home.
