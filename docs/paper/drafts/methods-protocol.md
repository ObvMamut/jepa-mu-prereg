# Draft — Methods §4.3–§4.6 (arms and matching, endpoints, mediators, statistical plan)

**Merged into `methods.md` §4.3–§4.6 on 2026-11-30 (pass M7); this file is kept for the record and is no longer edited.**

**Status.** Drafted 2026-11-30 for referee review r2, item W5, which found that the paper stated
none of the decision rules its verdicts depend on. This file continues `methods.md` §4.1–§4.2
and follows its rules. **No benefit, probe or hypothesis outcome appears here**, and none will
until the grid finishes at P6. Every number below is one of the kinds `methods.md` defines: (ii)
a design constant of the frozen specification; (iii) a data-free computation, labelled as such;
or (iv) a value filed by the frozen pipeline at P0 or frozen at gate 3, with its source. No
`[TBD-RESULTS]` placeholder is needed, because this part of the paper states rules, not results.

**Scope and conventions.**

- *Arms.* The paper uses the pre-registration's names. **Arm P** is JEPA pretraining, **Arm S**
  is supervised training from scratch, and **Arm R** is the random-initialisation floor. In the
  code they are `jepa`, `sup` and `rand` (`runner/plan.py`, `ARMS`). The seed-0 continuation to
  the fixed horizon (§4.3.2) belongs to Arm P. It is not a fourth arm.
- *Two summaries of μ, and a third μ-derived quantity.* $|U|$ is the unstable-mode count
  (`unstable_count`, §4.2.4), the statistic of H1, H4 and H5.
  $f = |U|/(n_{\mathrm{data}}\,n_{\mathrm{pred}})$ is the unstable fraction
  (`frac_unstable`), the statistic of H2. $T_b$ is the predictor-side backbone scalar of H3b
  (§4.2.6). No claim below calls any of them simply "μ", and §4.6.2 says why the distinction
  matters.
- *Anchors.* `pr:N` is line N of `prereg/preregistration.md` (tag `prereg-v1.1`). `am1:N` is
  line N of `prereg/amendment-1-g3-grid-freeze.md`. RD-xx names a frozen reading of amendment 1,
  whose text `analysis/frozen.py` `READINGS` holds verbatim. Code paths are under
  `src/jepa_mu/` at commit `5b64eab`. The anchors let a referee check this text against the
  frozen documents line by line. At M7 they move to an appendix (r2 CL2).
- *Bracketed notes.* Two kinds of editorial note are removed before submission, once their
  items close. A **[Code note …]** marks a place where the code at `5b64eab` departs from the
  prereg on an item the controller has ruled on (results-template report §2, items A1–A4 and
  B3). There the prereg text is the plan, and the note names the ruling. An **[Open item …]**
  marks a difference found while drafting this section that has no ruling yet (V3 report).

**Sources.** `prereg/preregistration.md` §5 (H1–H5), §8 (controls) and §10.1–§10.7 (prereg);
`prereg/amendment-1-g3-grid-freeze.md` (amendment 1); `docs/architecture/02-training.md` (02),
which the prereg makes canonical for the training rules (pr:1952);
`docs/architecture/04-evaluation.md` (04); `docs/architecture/05-experiments.md` §8.1 (05); and
the analysis code in `src/jepa_mu/analysis/`, `train/`, `eval/`, `mediators/` and `runner/`.

---

## 4.3 Arms and matching

### 4.3.1 Three arms per cell

Each of the 24 grid cells (a dataset paired with a backbone, §4.1.1) has three arms
(prereg §10.7, pr:1959–2032; §10.3, pr:1762–1766):

- **Arm P, JEPA pretraining.** The backbone's encoder and predictor are trained with the JEPA
  objective from the pinned initialisation (07 D6). Three training seeds, P ∈ {0, 1, 2}.
- **Arm S, supervised from scratch.** The same embedding and trunk, with a linear head on the
  mean-pooled final-block feature, trained with plain cross-entropy and no label smoothing.
  Five training seeds, S ∈ {0, …, 4} (pr:2016–2018, pr:2076).
- **Arm R, the random-initialisation floor.** It is never trained. Its three encoders are Arm
  P's three encoders at step 0, bit for bit, because Arm R reuses Arm P's initialisation stream
  (pr:2075). They are read in eval mode, with BatchNorm statistics left at their initial
  values and no recalibration (pr:1762–1766; `eval/stage.py` `build_rand_primary`).

The CIFAR-100 anchor (§4.2.7) has Arm P only: three seeds per anchor cell, at base learning
rate 1e-3, not swept, with no Arm S and no Arm R (pr:1966, pr:1741, pr:1765). It yields no
benefit. Its one job in the analysis is H4's "anchor OK" qualifier (§4.6.3).

**What differs between Arm P and Arm S.** By design, only the objective and the data each step
consumes (pr:2016–2021). Both arms share:

- AdamW with β = (0.9, 0.999) and ε = 1e-8;
- weight decay 0.05 on linear and convolutional weights, and 0 elsewhere;
- gradient clipping at global norm 1.0, and batch 256;
- the same bf16 autocast and the same validation indices;
- the warmup-cosine schedule of Eq. 6, stretched over the cell's **Arm P** epoch cap.

Neither arm uses augmentation (pr:2021–2023). *Why none:* applied to Arm S alone it would
unmatch the arms, and applied to both it would change the JEPA objective mid-study. The cost,
stated in 02 §2.1, is that on audio and images our scratch baseline is weaker than a community
recipe would make it.

*Why Arm R exists.* A linear probe on random features can be far above chance. Arm R measures
that floor, "any features at all", so that a reader can see how much of either trained arm's
accuracy training actually bought. It is reported per cell and never enters Δ or d (pr:1762–1766;
`analysis/benefit.py` `cell_arm_r_floor`).

### 4.3.2 One schedule and one stopping rule

**The schedule** (pr:1967; `train/optim.py` `lr_at`, `warmup_steps`). With spe the fixed
number of optimizer steps per epoch, cap the cell's Arm P epoch cap,
$S = \mathrm{spe}\cdot\mathrm{cap}$ and
$W = \max(3\,\mathrm{spe},\ \mathrm{round\_half\_up}(0.05\,S))$ warmup steps, the learning rate
at step $k$ (0-indexed) is

$$
\mathrm{lr}_k =
\begin{cases}
\mathrm{base}\cdot (k+1)/W, & k < W,\\
\eta_{\min} + (\mathrm{base}-\eta_{\min})\cdot\tfrac12\big(1+\cos(\pi(k-W)/(S-W))\big), & W \le k < S,\\
\eta_{\min} = \mathrm{base}/100, & k \ge S \ \text{(Arm S only)}.
\end{cases}
\tag{6}
$$

The schedule's length is the **epoch cap, not the realised stop**. *Why:* the schedule then
does not depend on when a run stops, so a plateau stop truncates one fixed curve, the same for
every seed. The cost is that a primary checkpoint is typically read near the peak learning rate,
before any annealing (threats I3).

**The validation signal** (pr:1977–1994). For Arm P it is the validation JEPA loss on the full
validation split, with 8 fixed mask draws per sample (draw $j$ uses `rng(2000 + j)`) and the
current EMA teacher in eval mode. For Arm S it is the validation top-1 accuracy of its own head.
*Why fixed draws:* otherwise mask-resampling noise would dominate the plateau signal. With the
draws frozen, the metric is a deterministic function of the weights.

**The plateau rule, A15** (pr:1995–2002; `train/stopping.py` `PlateauStopper`, `patience_for`).
Let $v_e$ be epoch $e$'s validation loss. Then

$$
\text{improvement at } e \iff v_e < \mathrm{best}\cdot(1 - 10^{-3}),
\qquad
\text{stop at the end of } e \iff e - e^* \ge p \ \wedge\ e \ge W_{\mathrm{ep}} + p,
\qquad
p = \max(8, \lceil \mathrm{cap}/10 \rceil).
\tag{7}
$$

- The inequality is strict. On an improvement, best ← $v_e$ and $e^*$ ← $e$. Otherwise nothing
  moves, so a gain below the threshold does not reset the count.
- best starts at epoch 1's value.
- The **primary checkpoint** is the one at $e^*$. Every endpoint reads it.
- Arm S uses the mirror rule on validation top-1: an improvement iff
  $a_e > \mathrm{best}\cdot(1 + 10^{-3})$.

*Why a relative threshold:* JEPA loss scales differ across domains, so an absolute minimum
improvement would be a different rule in each domain. *Why the second clause:* it stops a run
from ending before it has trained for $p$ epochs past the warmup. Before the learning rate
peaks, a flat loss says little.

$W_{\mathrm{ep}}$, "the warmup epochs" (pr:1998), is computed as $\lceil W/\mathrm{spe}\rceil$
(02 §1.6, plan ruling R5; `train/optim.py` `warmup_epochs`). Because $e$ is an integer,
$e \ge \lceil W/\mathrm{spe}\rceil + p$ holds exactly when $e \ge W/\mathrm{spe} + p$ does. The
ceiling is therefore the literal reading of the clause, even where gate 3's tabular caps make
$W/\mathrm{spe}$ fractional.

Table 4 gives each dataset's horizons, which follow from Eqs. 6 and 7 and the frozen caps.

**Table 4. Per-dataset training horizons** (caps: pr:1970, am1:11; patience: Eq. 7; sweep:
§4.3.4). The earliest stop is $W_{\mathrm{ep}} + p$. Tabular $W_{\mathrm{ep}}$ is the data-free
value of $\lceil W/\mathrm{spe}\rceil$ for any steps-per-epoch above 1.

| Dataset (domain) | Epoch cap | Patience $p$ | $W_{\mathrm{ep}}$ | Earliest stop | Arm P sweep truncation | Arm S hard ceiling |
|---|---|---|---|---|---|---|
| ElectricDevices, FordA, PenDigits (TS) | 300 | 30 | 15 | 45 | 75 | 900 |
| AudioMNIST (audio) | 100 | 10 | 5 | 15 | 25 | 300 |
| SpeechCommands (audio) | 80 | 8 | 4 | 12 | 20 | 240 |
| Adult (tabular) | 399 | 40 | 20 | 60 | 100 | 1,197 |
| Helena (tabular) | 206 | 21 | 11 | 32 | 52 | 618 |
| Jannis (tabular) | 91 | 10 | 5 | 15 | 23 | 273 |
| CIFAR-100 anchor | 200 | 20 | 10 | 30 | not swept | no Arm S |

**The fixed-horizon continuation** (pr:2003–2008; `train/loop.py`, docstring lines 85–96).
Seed 0 of Arm P does not stop when the plateau rule fires. It continues to
$H_{\mathrm{fix}}$ = the epoch cap, and that checkpoint is probed as a sensitivity read
(Δ_fix, §4.4.4). The primary checkpoint stays at $e^*$. cap_S counts the GPU-seconds only up to
the plateau decision. Arm S has no continuation. *Why only seed 0:* each continuation trains
to the full cap, so one per cell keeps the sensitivity read affordable.

**Divergence** (pr:2009–2012). A run whose training or validation loss becomes non-finite stops
at once with `stopped_by=diverged`. Its primary checkpoint is the best finite-validation
checkpoint so far, or step 0, and it is probed like any other. It is never re-seeded, re-tuned
or dropped, so the cell keeps its seed count. A seed-0 run that diverges leaves no
$H_{\mathrm{fix}}$ checkpoint, and that cell's Δ_fix is reported missing (RD-C2, am1:248–254).
[Open item N5: the code also declares divergence on a non-finite global gradient norm, before
the optimizer step (`train/jepa.py`, `train_step`; 02 ruling R10, written after the freeze).
The prereg text names only the losses. The check can move a divergence about one optimizer step
earlier, before damaged weights reach the next loss. It does not change which checkpoint is
primary.]

### 4.3.3 Matching compute: cap_S

The research question promises "total-compute-matched" arms (pr:1948–1950). Arm S therefore
gets as much training compute as Arm P used, measured on the same GPU.

$$
\mathrm{cap}_S = \frac13\sum_{s=0}^{2} G_{P,s}\big(e_{p,s}\big),
\tag{8}
$$

Here $G_{P,s}(e)$ is Arm P seed $s$'s cumulative CUDA-event GPU-seconds at the end of epoch
$e$, and $e_{p,s}$ is the epoch of its **primary stop decision** (pr:2024–2032; A26;
`runner/sweep.py` `_primary_gpu_s`; `train/stopping.py` `cap_s`). The terms work as follows:

- For a plateau stop, $e_p$ is the epoch at whose end the rule fired, at least
  $e^* + p$ (`train/stopping.py` `plateau_decision_epoch`). For seed 0 this is the decision
  epoch, not the end of its continuation.
- A seed that stops at the epoch cap, or diverges, contributes its GPU-seconds at that epoch
  (RD-C3, am1:256–262). The mean stays over three seeds.
- The prereg adds the GPU-seconds of the primary checkpoint's nine probe fits when probes run
  on the GPU. Linear probes run on the CPU, so the term is 0.

*Why $e_p$ and not $e^*$:* Arm P had to train its $p$ patience epochs past $e^*$ to learn that
$e^*$ was its best. Arm S's budget covers what Arm P spent to find its plateau, not only the
epochs before its best checkpoint. *Why GPU-seconds:* this laptop sleeps, which rules out wall
clock, and measured time on one GPU is what the study can hold fixed. A reader who prefers
FLOP matching can recompute it from the logged step counts (threats I1).

**What the GPU-seconds bracket.** The prereg defines the unit as accumulated CUDA-event
GPU-seconds bracketing forward, backward, optimizer step and EMA update. Validation, snapshots,
feature extraction and checkpoint writes fall outside the bracket (pr:2026–2028;
`train/checkpoint.py` `GpuSecondsMeter`). [Open item N3: the code's bracket
(`train/loop.py:762–770`) wraps the whole training step. It therefore also contains the
host-side work inside that step:

- Arm P's per-step mask draw (`train/jepa.py:238`);
- the host-to-device copy;
- two host synchronisations.

While the host works, the GPU can sit idle, and the CUDA events still count that time. Arm P
carries more host work per step than Arm S, because only Arm P draws masks. Any effect therefore
raises cap_S, in Arm S's favour. It has not been measured.]

**How Arm S stops** (pr:2029–2032; `train/stopping.py` `compute_cap_stop`, `s_stop_reason`;
`train/loop.py` `_stop_reason`). The compute cap is checked at epoch boundaries. Arm S stops at
the boundary whose cumulative GPU-seconds is nearest cap_S, predicted from the running mean
epoch time: at the end of epoch $e$ it stops iff $G_S(e) + G_S(e)/(2e) \ge \mathrm{cap}_S$,
that is, iff cap_S lies closer to this boundary than to the next. The run stops at the first of
three events:

- its own plateau (the mirror rule);
- the compute cap;
- the hard ceiling of 3 × the Arm P epoch cap (Table 4), a guard against runaway that should
  never bind.

When two fire at the same boundary, the priority is plateau > compute cap > hard ceiling, and
the reason is logged. Past the Arm P cap, Arm S's learning rate holds at $\eta_{\min}$.
[Open item N2: the prereg's copy of the rule (pr:2029–2031) omits "predicted from the running
mean epoch time". The canonical 02 text at the freeze carries it (02 §2.2, A26; pr:1952), and
the code follows 02. No online rule can know the next epoch's GPU-seconds before running it.
This is a gap in the copied text, not a change in behaviour.]

**The budget-censored flag** (pr:2031–2032). A cell in which every Arm S seed hits the cap is
flagged as budget-censored. Its Arm S stopped because the budget ran out, not because it
plateaued, so its benefit may overstate the gap to a fully trained Arm S. [Code note A1: at
`5b64eab` no analysis module computes this flag. The grid export also omits the per-run stop
reason it needs (`analysis/benefit.py` `GRID_COLUMNS`). The prereg text is the plan (controller
direction, 2026-11-30), and the code change is pending. The prereg also leaves open whether a
`hard_ceiling` stop counts as hitting "the cap". The same ruling has to settle that.]

### 4.3.4 The equal-tuning-budget learning-rate sweep

One hyperparameter is tuned, the base learning rate, and it is tuned the same way for both
arms (pr:2034–2054; `runner/sweep.py`).

- **The grid.** Two points, base LR ∈ {3e-4, 1e-3}, for every cell and both arms. The prereg
  allows three, {3e-4, 1e-3, 3e-3}, and cuts to two when the measured three-point sweep
  estimate for the full grid, computed once at gate 3, exceeds 25 GPU-hours (pr:2322–2325).
  That estimate was 32.4 GPU-hours (am1:16), so gate 3 fixed the two-point grid (am1:8).
- **Who.** Each arm × cell is swept independently, on **seed 0 only**, with seed 0's
  initialisation, data-order and mask streams.
- **How far.** Arm P trains each point on the full-cap schedule of Eq. 6, with the plateau rule
  off, and is read at epoch $\lceil \mathrm{cap}/4\rceil$ (Table 4; `train/stopping.py`
  `p_sweep_epochs`). Arm S is read at the first epoch boundary whose cumulative GPU-seconds
  reach cap_S/4 (`s_sweep_truncated`). Arm S's sweep therefore needs cap_S, so it runs after
  Arm P's finals.
- **Selection** (user decision Q4, pr:2047–2054). Arm P picks the point with the highest
  validation linear-probe top-1 at its truncation checkpoint. The features come from the online
  encoder, and the probe is the endpoint probe of §4.4.2 with its own three-LR grid, on probe
  seed 0 only. Arm S picks by the validation top-1 of its own head. Ties go to the lower LR. A
  point with a non-finite loss is ineligible, and if every point diverges the lowest LR is used
  and logged (`runner/sweep.py` `select_sweep_lr`).
- **Reuse.** The winning LR is used by every seed of that arm in that cell. A sweep run is
  never reused as a final run's prefix.
- **Accounting.** Sweep runs are excluded from cap_S. They are counted against the project
  budget and logged.

*Why select Arm P by a probe and not by its JEPA loss:* a collapsed encoder can reach a low JEPA
loss, so selecting by loss could pick a collapsed run in exactly the cells where μ predicts
collapse (the Q4 gloss). The plateau rule still reads the loss. The selection metric is the
same kind of number for both arms: validation accuracy of a linear read-out. *What "parity"
means here:* each arm gets the same number of sweep runs, each read at a quarter of its own
horizon (the epoch cap for Arm P, cap_S for Arm S). The prereg calls this parity "by
construction" (pr:2043). It is parity in runs and rule, not in tuning GPU-seconds. A cell whose
Arm P plateaus early has a small cap_S, so its Arm S sweep runs are short.

**Order and records** (pr:2042, pr:2083–2089). Within a cell the runs go in this order: Arm P
sweep, then the three Arm P finals, then cap_S, then the Arm S sweep, then the five Arm S
finals (figure below).

- The frozen layer is `configs/runs/*.yaml`, frozen at gate 3. It holds every field except the
  two values that only exist mid-grid: each final's winning LR, and each Arm S run's cap_S
  (`compute_cap_gpu_s`). The sweep points' own LRs and the anchor's 1e-3 stay in the frozen
  layer (RD-C4, am1:264–270).
- Those two values go to `configs/derived/{run_id}.json` when they become known.
- Each derived file's sha256 is recorded as a row of `results/derived.csv`. That row is the
  "ledger record" the prereg names, and the preflight checks each file against it. From ledger
  Entry 17 on, every phase-gate entry mirrors sha256(`derived.csv`) and its row count (ADJ-1b;
  controller ruling, provisional until the P4 gate).

```mermaid
flowchart LR
    accTitle: The order of runs inside one grid cell
    accDescr: Arm P is swept first on seed 0 at two learning rates, each read at a quarter of the epoch cap. The winning rate is written to the derived layer and used by the three Arm P finals, which stop by the plateau rule. The mean GPU-seconds of the three finals at their stop decisions gives cap_S. Arm S is then swept on seed 0 at the same two rates, each read at a quarter of cap_S, and its winner is used by the five Arm S finals, which stop at their plateau, at cap_S, or at three times the Arm P cap. Seed 0 of Arm P alone continues to the epoch cap for the fixed-horizon read. Arm R is the three Arm P encoders at step 0 and is never trained.

    PS["Arm P sweep<br/>seed 0, LR 3e-4 and 1e-3<br/>read at epoch ceil(cap/4)"] --> PW["winning LR<br/>(derived layer)"]
    PW --> PF["Arm P finals, seeds 0-2<br/>plateau rule A15<br/>primary = e*"]
    PF --> CAP["cap_S = mean GPU-s<br/>at the 3 stop decisions<br/>(derived layer)"]
    CAP --> SS["Arm S sweep<br/>seed 0, same 2 LRs<br/>read at cap_S/4"]
    SS --> SW["winning LR<br/>(derived layer)"]
    SW --> SF["Arm S finals, seeds 0-4<br/>stop: plateau, cap_S<br/>or 3 x Arm P cap"]
    PF -.->|"seed 0 only"| HF["continue to H_fix = cap<br/>(sensitivity read, Δ_fix)"]
    PF -.->|"same init stream"| AR["Arm R: the 3 step-0 encoders<br/>(never trained)"]
```

---

## 4.4 Endpoints

### 4.4.1 One layer, one encoder

Every endpoint and every mediator reads the encoder's **terminal feature map**: the output of
the final encoder block after the encoder's final normalisation, **mean-pooled** over tokens or
positions (prereg §10.1, pr:1707–1720). For B1 and B3 that is the mean over tokens, and for B2
the global average pool. The attentive probe reads the same layer without pooling.

- There is no layer search and no pooling search, in any arm.
- Arm P is read through its **online** encoder (user decision Q4, pr:1720–1725). The EMA
  teacher is stored alongside but used only for training targets and the validation loss.
- Features are extracted once per retained checkpoint, in eval mode and float32, and cached.
  Every endpoint reads the same bytes.

*Why fix the layer:* the quantity under study is a contrast between two arms at the same layer
of the same architecture, so a layer that is suboptimal for both largely cancels. A layer chosen
per arm or per cell would be one more choice made after seeing data. *Why the online encoder:*
the mediators read it too, so the chain from μ through the realised rank to the benefit stays a
statement about a single network.

### 4.4.2 The primary endpoint: a frozen linear probe

The probe is `BatchNorm1d(d, affine=False)` followed by `Linear(d, C)`, with no hidden layer and
no dropout (prereg §10.2, pr:1729–1742; `eval/linear_probe.py`). It fits on the train split
minus the validation holdout, picks its learning rate on validation, and touches test once. The
pins:

- **Optimisation.** AdamW with weight decay 0, a cosine decay to 0 with no warmup, stepped per
  step, 100 epochs, batch 1024, `drop_last=False`, and a reshuffle every epoch from the probe
  seed's generator. BatchNorm runs in train mode while fitting and in eval mode at validation and
  test (running statistics, momentum 0.1).
- **Learning rate.** The grid is {3e-4, 1e-3, 3e-3}. The LR is chosen independently per (cell,
  arm, training seed): the one with the highest mean over the three probe seeds of validation
  top-1 at epoch 100, ties to the smaller LR (`eval/lr_select.py` `select_lr`, which sums
  correct counts over one validation split, the same ordering). Gate 3's cut of the
  *pretraining* sweep never touches this grid.
- **Seeds.** Three probe seeds per training run. Each sets the probe's initialisation and data
  order.
- **Endpoint.** The run's endpoint is the mean over its three probe seeds of test top-1 at the
  chosen LR.
- **Device.** Linear probes and kNN run on the CPU in float32, with a thread count fixed at gate
  3 and recorded in the environment fingerprint. *Why:* floating-point results differ by device,
  and CPU probes cost no GPU time.
- **Count.** Each probed checkpoint gets 9 fits (3 LRs × 3 probe seeds). The checkpoints are 72
  Arm P primaries, 24 seed-0 $H_{\mathrm{fix}}$ checkpoints, 6 anchor primaries, 2 anchor
  $H_{\mathrm{fix}}$ checkpoints, 120 Arm S primaries and 72 Arm R encoders: 296 checkpoints and
  **2,664 linear fits** (pr:1741).

*Why a frozen linear probe:* it measures what the representation already contains, not how
far the network can still move during fine-tuning. *Why a grid and not one LR:* one global
probe LR could suit one arm better than the other. A small grid, chosen on validation by a rule
applied identically to every run, removes that lever without becoming a search. *Why one LR per
run, shared by its probe seeds:* the choice stays a single deterministic function of the
validation data, so no seed can pick a lucky LR for itself.

### 4.4.3 What "benefit" means in one cell

A cell's benefit compares 3 Arm P runs with 5 Arm S runs, each read by 3 probe seeds at its
chosen LR (prereg §10.4, pr:1780–1815; `analysis/benefit.py` `cell_benefit`,
`analysis/stats.py` `cell_parts`). With $\mathrm{acc}(r)$ run $r$'s test top-1 averaged over its
probe seeds, in percentage points:

$$
\Delta = \frac13\sum_{r\in P}\mathrm{acc}(r) - \frac15\sum_{r\in S}\mathrm{acc}(r),
\qquad
d = \frac{\Delta}{s_{\mathrm{pooled}}},
\qquad
s_{\mathrm{pooled}} = \sqrt{\frac{2\,s_P^2 + 4\,s_S^2}{6}},
\tag{9}
$$

Here $s_P$ and $s_S$ are the standard deviations ($n-1$ denominator) of the per-run accuracies
within each arm. No seed is ever dropped. A Hedges-corrected $J\cdot d$, with the exact gamma
form at $m = 6$ degrees of freedom, $J = 0.8686$, is reported as a sensitivity column
(`stats.hedges_j`).

*Why d and not Δ:* H1, H4 and H5 rank cells by $d$, which puts each cell's benefit in units of
its own seed noise. A cell whose large Δ is mostly noise then does not outrank a smaller,
cleaner one.

**Intervals.** A two-stage cluster bootstrap (B = 10,000, `analysis_id` 1) resamples training
seeds within each arm, then each resampled run's probe seeds. It gives percentile 95% CIs for Δ
and $d$, reported for every cell. These intervals describe the cell. They do not decide its
sign.

**The sign call** (user decision Q3, pr:946–959, pr:1793–1812; `analysis/benefit.py`
`hybrid_interval`). A cell is **sign-resolvable** iff its 95% hybrid interval for Δ excludes 0
strictly:

$$
\hat\Delta \pm t_{0.975,\,\nu}\cdot \mathrm{SE},
\qquad
\mathrm{SE}^2 = \tfrac{3}{2}\,\mathrm{Var}^*\big(\bar P^*\big) + \tfrac{5}{4}\,\mathrm{Var}^*\big(\bar S^*\big),
\qquad
\nu = \frac{\big(s_P^2/3 + s_S^2/5\big)^2}{(s_P^2/3)^2/2 + (s_S^2/5)^2/4}.
\tag{10}
$$

In Eq. 10, $\mathrm{Var}^*$ is the variance over the bootstrap replicates of each arm's mean, and
the factors 3/2 and 5/4 are $n/(n-1)$. $\nu$ is the Welch–Satterthwaite degrees of freedom on
the per-run means. The SE, $\nu$ and both bounds are columns of `results/benefit.csv`, so anyone
can re-check a call. *Why not the percentile interval:* with 3 and 5 runs, a percentile
bootstrap treats the observed runs as the whole population and uses normal tails where a $t$
with about 4 degrees of freedom is honest. In the closure register's simulation it called a
true-zero cell resolvable 13.5–15.9% of the time against a nominal 5%; the hybrid did so
2.9–4.5% of the time (pr:1805–1808). *What it costs:* at a per-run SD of 1.5 points, only about
half of the cells with a true 3-point benefit resolve (pr:1809–1812).

**Incomplete cells and broken features.**

- A cell without a complete seed set at analysis time is *not resolvable* and stays in H2's
  denominator (pr:1813–1815). Every rank statistic drops it and reports it as "incomplete",
  with its partial Δ and $d$ (RD-B4, am1:192–198).
- A checkpoint whose cached features contain any non-finite value predicts the train-majority
  class in every probe, so its accuracy is that class's share of test (RD-A8, am1:144–150). It
  keeps its seed, where a NaN would make the cell unresolvable.

### 4.4.4 The sensitivity read: Δ_fix

$\Delta_{\mathrm{fix}}$ = (Arm P seed 0 at $H_{\mathrm{fix}}$) − (the mean of the 5 Arm S
primaries). The $H_{\mathrm{fix}}$ checkpoint is probed with the protocol of §4.4.2 (pr:1740,
pr:2003–2008; `analysis/benefit.py` `delta_fix`). It is a point estimate with no seed CI,
because it rests on one Arm P run. It is missing, and reported so, when seed 0 diverged
(RD-C2) or when degradation-ladder item 3 drops the continuation. *Why it exists:* the primary
checkpoint is picked by a pretext signal and read before annealing (threats I2, I3).
Δ_fix shows how far a fully annealed read of the same seed moves the P side of the comparison.
It cannot move the S side, because Arm S has no continuation.

### 4.4.5 Secondary endpoints and audits

None of these enters a confirmatory verdict (prereg §10.3, pr:1747–1778).

- **kNN** (pr:1749–1754; `eval/knn.py`). Cosine similarity on L2-normalised features. The
  gallery is the train split minus validation and the queries are test, with
  $k \in \{10, 20, 200\}$. Votes are weighted by $\exp(s/\tau)$ with $\tau = 0.07$, and ties
  go to the smallest class index. It is computed on every probed checkpoint and gives a
  per-cell $d_{\mathrm{kNN},k}$ by Eq. 9 (`analysis/benefit.py` `cell_knn_d`). The prereg
  reports it by "ranks only": it feeds only "the within-domain Spearman of a kNN-based benefit
  column", which is secondary. [Open item N1: the code reads that Spearman as
  $\rho(d_{\mathrm{kNN},k}, d)$ per domain and $k$, the agreement of the kNN-based benefit with
  the linear-probe benefit (`analysis/benefit.py` `knn_rho`). That is an engineering reading
  (digest B G9) and not a frozen one. The prereg text can also be read as
  $\rho(|U|, d_{\mathrm{kNN},k})$, H1's statistic on the kNN column. No verdict depends on the
  choice, but the paper should not report either until it is ruled.]
- **The attentive-probe delta** (pr:1755–1761; `eval/attentive.py`, RD-A7). It is read on Arm
  P's seed-0 primary checkpoint of each grid cell. Four learned queries cross-attend to the
  unpooled tokens with 4 heads, then pass through BatchNorm and a linear head, trained with
  §4.4.2's recipe on the GPU. It is reported as the domain mean of (attentive − linear) test
  accuracy, with the probe's parameter count. *Context only:* it tells a reader how much a
  linear read leaves on the table for Arm P, and it is never an input to H1–H5.
- **The Arm R floor** (§4.3.1). The per-cell mean of $\mathrm{acc}(r)$ over the three Arm R
  encoders, by the same probe protocol.
- **The retrieval-vs-chance audit** (pr:1767–1778; `eval/retrieval_audit.py`). On the primary
  checkpoint of every Arm P run and of the anchor, the cell's 2,048-sample mediator-probe set
  is embedded twice, under two masks from the cell's own mask distribution (mask seeds 1001 and
  1002). Each view-1 embedding ranks every view-2 embedding by cosine, and the mean reciprocal
  rank (MRR) of the true partner is compared with 1,000 random permutations of the
  correspondence (`analysis_id` 8).
  - A run is flagged degenerate iff its MRR lies strictly below the null's 99.9th percentile
    (RD-A2, am1:112–118).
  - A cell is flagged iff at least 1 of its 3 runs is, and the number of flagged runs is
    reported (RD-A3, am1:120–126; `analysis/benefit.py` `cell_flagged_k`).
  - A flagged cell is **never excluded**. *Why:* a collapsed representation is what a low μ
    predicts, so excluding it would cut off the prediction's own range. The flag is for
    interpretation only.

---

## 4.5 Mediators

The mediators follow each Arm P run's representation through training, so that H4 can ask
whether μ predicts benefit *through* the early dynamics the theory describes (prereg §10.5,
pr:1817–1847; `mediators/snapshots.py`).

### 4.5.1 Snapshot cadence

A fixed **mediator-probe set** is embedded by the online encoder in eval mode, at the terminal
layer, mean-pooled and in float32. The set is 2,048 train samples drawn once with `rng(0)`,
with their indices hashed. It is embedded:

- at step 0;
- every quarter epoch for epochs 1–5, snapshot $k = 1, \dots, 20$ at step
  $\mathrm{round\_half\_up}(k\cdot\mathrm{spe}/4)$;
- at every 5th epoch boundary after that (epochs 10, 15, …);
- at the primary checkpoint and at the final step.

The x-axis is step/spe, in epochs (`snapshot_steps`). When spe < 4, duplicate steps collapse
into one snapshot, and the slopes below use the distinct points, with their count logged. Every
snapshot logs the full singular-value vectors (float64 `svdvals` on the CPU) of both the
uncentred and the centred embedding matrix. It is appended to the run's log and never
recomputed. *Why log full spectra:* any aggregate, including one nobody has thought of yet, can
then be recomputed without retraining.

### 4.5.2 Effective rank (RankMe)

RankMe [arXiv:2210.02885, `garrido2022rankme`] is

$$
\mathrm{RankMe} = \exp\Big(-\sum_i p_i \log p_i\Big),
\qquad
p_i = \frac{s_i}{\sum_j s_j},
\tag{11}
$$

over all $\min(2048, d)$ singular values $s_i$ of the $2048 \times d$ embedding matrix. We set
$0\cdot\log 0 = 0$, add no ε and do not normalise by $d$ (`rankme`). Both versions are logged,
and the trajectory summaries use the **centred** one (pr:1830–1834). Centring removes the
rank-one term of the feature mean, which would otherwise dominate the top singular value; C2 is
centred for the same reason (§4.2.8). No analysis treats a higher rank as better per se.

### 4.5.3 The early-rank slope and the one-epoch diagnostic

- **The early-rank slope**, H4's trajectory summary, is the ordinary-least-squares slope of
  centred RankMe against step/spe over every snapshot in epochs 0–5: 21 points, step 0 and the
  20 quarter-epoch snapshots (pr:1840–1842; `trajectory_summary`, `ols_slope`).
- **The one-epoch diagnostic, C6**, is the same slope over epochs 0–1: 5 points, at 0, ¼, ½,
  ¾ and 1 (pr:1843–1844).

Each is computed per run, and its per-cell value is the mean over the cell's three Arm P seeds.
Inside every bootstrap replicate both are recomputed from the **same** resampled Arm P seeds as
$d$ (RD-B2, am1:176–182), so a pairing that holds on the full data also holds in each
replicate.

Because an early $e^*$ can sit inside the epoch-0–5 window, the slope and C6 can correlate with
$d$ partly through where the primary checkpoint falls, and not only through what pretraining
banks (r2 W3; threats I2). A sensitivity analysis that recomputes them against Δ_fix is
declared in advance as exploratory (`exploratory-plan.md`, E2) and is never promoted.

### 4.5.4 The realised unstable-mode count

This count is meant as the in-training counterpart of the predicted $|U|$, although it counts
directions of the representation rather than (data mode, predictor mode) pairs. It is the
number of directions whose scale grew during early training,

$$
\#\{\, i : s_i(t) > \kappa\, s_i(0) \,\},
\tag{12}
$$

on the centred spectrum, with $i$ indexing the descending-sorted singular values at both times.
The primary setting is $\kappa = 1$ at $t$ = the end of epoch 5 (step $5\cdot\mathrm{spe}$).
The inequality is strict, and the per-cell value is the mean over the three seeds, a float
(pr:1835–1839; `realized_unstable_count`). The pre-listed secondaries, $\kappa = 2$ and
$t$ = epoch 2, are **reported and never promoted**. No hypothesis reads the count: H4's L1 uses
the slope.

[Code note A2: each run's $\kappa = 1$, $t = 5$ count is computed and filed with its result rows
(`mediators/snapshots.py` `trajectory_summary`; `eval/stage.py`). At `5b64eab`, however, no
analysis module forms the per-cell mean or exports it, and the secondaries reach no export and
no scorecard section. The prereg text is the plan (controller direction, 2026-11-30), and the
code change is pending.] [Open item N4: `trajectory_summary` also computes a fourth
combination, $\kappa = 2$ at $t = 2$, which the prereg does not list. If it is ever reported, it
is labelled exploratory.]

### 4.5.5 Where the mediators enter

- **H4** (§4.6.3). L1 = within-domain Spearman($|U|$, early-rank slope), the theory's own
  validated claim transported to new data and so the link expected to be easiest. L2 =
  within-domain Spearman(early-rank slope, $d$). L3 is H1. The mediation inequality uses the
  early-rank slope (pr:1845–1847).
- **H5's C6** (§4.6.3). $|U|$ must beat the one-epoch diagnostic, a statistic that needs one
  epoch of training but no theory.
- **The anchor.** Each CIFAR-100 anchor cell's early-rank-slope CI gives "anchor OK".

---

## 4.6 Statistical plan

### 4.6.1 What every test shares

**Cells and weights** (pr:1851–1855). There are 24 grid cells: time series 9, audio 6, tabular
9. No tabular slot was dropped at gate 3 (am1:9), so every pooled estimate uses weights
9/6/9, counting only the complete cells actually used.

**Spearman** (pr:1889–1890; `stats.spearman`). Spearman's ρ is the Pearson correlation of
average ranks, with ties averaged, never the $1 - 6\sum d^2$ shortcut, which is wrong under
ties. $|U|$ and $f$ are read from `prereg/predictions-v1.csv` as filed. *Why ranks:* the theory
predicts an ordering, and benefits from different datasets need not share a scale. *Why within
a domain:* a correlation across domains could be carried by differences between domains that
have nothing to do with ranking inside any of them.

**The pooled within-domain estimator** (pr:1891–1895; `stats.pooled`):

$$
\rho_{\mathrm{pooled}} = \frac{9\,\rho_{\mathrm{TS}} + 6\,\rho_{\mathrm{AU}} + 9\,\rho_{\mathrm{TAB}}}{24}.
\tag{13}
$$

A domain whose Spearman is undefined, because $d$ or the predictor is constant over its cells,
leaves the sum, and the weights are renormalised over the defined domains (pr:764–780).

**Bootstrap mechanics** (pr:1856–1888; RD-B2, RD-B3, am1:176–190; `stats.analysis_rng`,
`stats.resample_cell_draw`, `stats.domain_draws`).

- **Streams.** Each analysis draws from its own `np.random.SeedSequence([20261118, 900,
  analysis_id, …])`. The ids are:
  - 1, the per-cell bootstrap;
  - 2, H1; 3, H2; 4, H3; 5, H4; 6, H5;
  - 7, the exploratory `frac_unstable_eq` analysis;
  - 8, the retrieval audit's null;
  - 9, anchor OK.

  Ids 1 and 9 append the cell's row position in `results/cells.csv`, and id 8 appends the
  position and the run's seed index. The ids were fixed at the freeze, so scoring code written
  later could not choose a convenient stream.
- **Replicates.** B = 10,000, except B = 2,000 for H3. Replicates are the outermost loop, and
  domains are visited in the order time series, audio, tabular.
- **Clusters.** Between-cell inference resamples **datasets** within a domain as clusters: a
  dataset's three backbone cells travel together, because they share data and are not
  independent. Inside each drawn dataset copy, the training seeds of each arm are resampled,
  then the probe seeds of each resampled run, in a fixed draw order: P runs, P probes, S runs,
  S probes. A dataset drawn twice gets independent seed resamples. H3 draws no datasets, because
  its inference is conditional on the grid's datasets.
- **Percentiles** use `np.percentile(…, method="linear")`.
- **Fixed test sets.** Every CI is conditional on the fixed test sets: no test example is
  resampled, so the estimand is "benefit on these pinned test sets".

*Why so much pinning:* a CI that silently depended on a shared stream, or on numpy's default
percentile rule, would change when someone reordered the analyses.

**Ties and Monte Carlo error.**

- Every decisive comparison of a real-valued statistic with a frozen threshold treats
  $|x - \theta| \le 10^{-9}$ as a tie. The prereg's own inequality then settles it: ≥ and ≤
  include a tie, > and < exclude it (RD-B9, am1:232–238).
- Beside every decisive bound the scorecard reports the order-statistic band of the replicates
  around it: sorted ranks 219–281 at the 2.5th percentile and 941–1059 at the 10th, for
  B = 10,000. A bound is flagged **MC-fragile** when the threshold falls inside its band
  (`stats.order_band`). The flag is report-only and changes no verdict.

### 4.6.2 Two summaries of μ, named apart

H1 ranks cells by $|U|$ and H2 thresholds $f = |U|/(n_{\mathrm{data}}\,n_{\mathrm{pred}})$ at
the filed $\theta^*_{\mathrm{dom}}$ (§4.2.6). Within a domain the two can order cells quite
differently. Over the 24 filed primary rows of `prereg/predictions-v1.csv` (P0 facts,
recomputed for this draft with average ranks), Spearman($|U|$, $f$) is **0.220** in time series
(9 cells), **−0.429** in audio (6) and **0.767** in tabular (9). H1 and H2 therefore test
different summaries of the same instrument, so a split verdict, one passing and the other not,
can reflect the choice of summary rather than the theory (r2 W2). The agreement table is
pre-declared exploratory item E4 (`exploratory-plan.md`).

H3b uses neither. It compares the fitted backbone order with $T_b$'s, B2 > B3 > B1, which is not
the order in which $|U|$ ranks the backbones within a dataset, B1 < B2 < B3 (§4.2.6). H3 reads
$|U|$ only through H1's verdict, in its falsification clause.

### 4.6.3 The decision rules

Table 5 states every verdict-bearing rule. "Point" means the full-data estimate, and "lower"
means a CI's lower bound. Rules are checked on the full data, and the bootstrap supplies only
the intervals.

**Table 5. The statistical plan: statistic, verdict conditions, anchors and code.** Code names
are functions in `src/jepa_mu/analysis/` at `5b64eab`. $\rho$ is Spearman's ρ, and all CIs are
95% percentile unless stated.

| Test (role) | Statistic and interval | Pass | Falsified | Otherwise: not supported, underpowered, not estimable, undefined | Prereg and amendment anchors | Code |
|---|---|---|---|---|---|---|
| **H1** (confirmatory) | $\rho_{\mathrm{dom}} = \rho(\lvert U\rvert, d)$ per domain over its complete cells; $\rho_{\mathrm{pooled}}$ by Eq. 13; CI from the nested cluster bootstrap, id 2, B = 10,000. Leave-one-dataset-out range of each $\rho_{\mathrm{dom}}$ reported, never decisive | $\rho_{\mathrm{dom}} \ge 0.5$ in ≥ 2 of 3 domains **and** point $\rho_{\mathrm{pooled}} > 0$ **and** lower > 0. [Code note A3: `_h1_verdict` checks only lower > 0. The plan is the prereg's two conditions (controller ruling A3, provisional until the P4 gate), and the code is being aligned. The readings differ only if lower > 0 ≥ point] | lower ≤ 0, **or** $\rho_{\mathrm{dom}} \le 0$ in ≥ 2 of 3 domains (user decision Q2) | **Not supported** if neither. A domain with undefined ρ (constant $d$) meets neither "2 of 3" clause, and the pooled point is formed over the defined domains; with no defined domain H1 is not supported | §5 H1, pr:730–780 (pass 756–758; falsified 760–761; undefined 764–780); §10.6, pr:1891–1901; RD-B2–B4, RD-B9 | `confirm.h1`, `confirm._h1_verdict`, `confirm.h1_leverage`, `stats.pooled` |
| **H2** (confirmatory) | Per domain, balanced accuracy BA = ½(TPR + TNR) over sign-resolvable cells (Eq. 10). A cell is predicted positive iff $f \ge \theta^*_{\mathrm{dom}}$; its true class is positive iff $\hat\Delta > 0$. CI: bootstrap stratified by true class (RD-B1), id 3 | every **scored** domain has **point** BA ≥ 0.75. No CI condition (r2 W8; see below) | BA lower ≤ 0.5 in ≥ 2 scored domains | Checked in order, first match reported: (1) **underpowered** if fewer than 12 of the 24 cells are resolvable or fewer than 2 domains are scored; (2) falsified; (3) pass; (4) **not supported**. *Scored* = not excluded and ≥ 6 resolvable cells. *Excluded* by the edge rule (all resolvable cells share one true sign: BA undefined), then by the one-sided rule (the filed $f$-predictions over the domain's post-G3 cells are one class; none at G3, am1:12). An incomplete cell is not resolvable and stays in the 24. [Code note A4: `h2` tests the one-sided rule before the edge rule. The plan is the prereg order. Both exclude, so only the printed reason can differ] | §5 H2, pr:928–944 (Q1), 946–959 (Q3), 963–999; §10.4, pr:1793–1815; §10.6, pr:1909–1914; RD-B1, am1:160–166 | `confirm.h2`, `confirm._h2_verdict`, `confirm.predicted`, `confirm.true_sign`, `stats.stratified_ba`, `benefit.hybrid_interval` |
| **H3** (secondary) | (a) Expected-mean-squares random-effects decomposition of $d$ over backbone × dataset (Eq. 14); main share = $(\sigma^2_B + \sigma^2_D)/(\sigma^2_B + \sigma^2_D + \sigma^2_{BC})$; CIs on the three shares from the full-pipeline bootstrap, id 4, B = 2,000, seeds only. (b) Per domain, the descending order of the refitted backbone effects $\hat\alpha_b$ against $T_b$'s (B2 > B3 > B1); an exact float tie is a mismatch | (a) **point** main share ≥ 0.60 **and** (b) matches in ≥ 2 of 3 domains (RD-B6) | $\sigma^2_{BC} > \sigma^2_B + \sigma^2_D$ (interaction-dominated), **or** (b) mismatches in ≥ 2 domains **and** H1's verdict is pass | **Not estimable** iff every component is ≤ 0 after zeroing and (b) does not falsify (RD-B6; see §4.6.4). **Not supported** otherwise. (b) is undefined in a domain where a backbone has no usable cell. A missing cell switches the mean squares to Henderson's method III (RD-B4) | §5 H3, pr:1021–1067; Q5 gloss, pr:1036–1055; §10.6, pr:1915–1921; RD-B4–B6, am1:192–214 | `secondary.h3`, `secondary._h3_verdict`, `secondary._interaction_dominated`, `secondary._backbone_order`, `stats.ems_decomposition` |
| **H4** (secondary, localizing) | Per domain: L1 = $\rho(\lvert U\rvert, \text{slope})$, L2 = $\rho(\text{slope}, d)$, CIs from one nested cluster bootstrap, id 5, with slope and $d$ sharing the resampled P seeds. Mediation on points: $\lvert\rho(\text{slope}, d)\rvert \ge \lvert\rho(\lvert U\rvert, d)\rvert - 0.1$ | L1 **holds** in all 3 domains **and** mediation holds or is uninformative in every domain (RD-B7). A link **fails** iff point < 0.4 or lower ≤ 0 (checked first), **holds** iff point ≥ 0.7, and is otherwise **indeterminate** | Localizing, not global. L1 fails in a domain: **scoping null** ("the theory does not transport there"). L1 holds and L2 fails: **mechanism null** | Summary label: pass, else scoping null if any domain has one, else mechanism null, else **not supported**. The per-domain calls are reported in every case. Mediation is *uninformative* where $\lvert\rho(\lvert U\rvert, d)\rvert < 0.1$. "μ consistently beats the trajectory" (mediation fails in every informative domain, with ≥ 2 informative) is flagged exploratory. Undefined ρ: as H1 | §5 H4, pr:1069–1103; Q5 gloss, pr:1036–1046; §10.5, pr:1840–1847; RD-B7, am1:216–222 | `secondary.h4`, `secondary._link`, `secondary._mediation` |
| **Anchor OK** (qualifier of tree row 1) | Per anchor cell, CI of the mean early-rank slope over its 3 Arm P seeds, id 9, B = 10,000 | OK iff every anchor cell in the study has lower > 0 (b1 alone if the ladder drops b3). With three seeds, the smallest seed is drawn three times over in 1/27 of replicates, more than 2.5%, so the lower bound is that seed's slope and OK amounts to "all three slopes positive" (data-free) | not OK otherwise. A passing anchor shows that the pipeline reproduces the theory's home-regime behaviour. It reduces, but does not rule out, an implementation fault in the other domains (controller ruling C4) | An anchor with rows but missing slopes makes anchor OK not evaluable, and tree row 1 then does not hold | pr:1045–1046, pr:1096–1098; RD-B10, am1:168–174 | `secondary.anchor_ok`, `scorecard.anchor_selection` |
| **H5** (secondary) | For each control $c \in$ {C1, …, C6} (§4.2.8): $\Delta\rho_c = \rho_{\mathrm{pooled}}(\lvert U\rvert) - \lvert\rho_{\mathrm{pooled}}(c)\rvert$ (Eq. 15). Paired cluster bootstrap, id 6: $\lvert U\rvert$ and all six controls share every replicate, with C6 recomputed from the same resampled P seeds as $d$. One-sided 90% lower bound = 10th percentile | every control has point $\Delta\rho_c \ge 0.10$ **and** bound > 0 | some control has bound ≤ 0 | **Not supported** otherwise. C4 is constant in audio, so audio leaves the $\lvert U\rvert$-versus-C4 comparison on both sides, $(9\rho_{\mathrm{TS}} + 9\rho_{\mathrm{TAB}})/18$; the other five comparisons keep all three domains (ruling R-a). A replicate with no defined domain is discarded and counted. A control with no defined domain makes its comparison undefined, and then H5 cannot pass. C3 enters by its slope $m$ | §5 H5, pr:1105–1183 (Q6 1121–1132); §8, pr:1556–1563, 1581–1615 | `robustness.h5`, `robustness._paired`, `robustness._falsifies`, `robustness._clears`, `robustness.deciding_controls` |
| **Global gate** (secondary, demoted) | $\rho(\lvert U\rvert, d)$ over every complete grid cell, across domains. Disattenuated companion $\rho/\sqrt{\hat R}$, with $\hat R = 2\bar r/(1 + \bar r)$ from 30 fixed seed splits (1P+3S against 2P+2S). No draws | point ≥ 0.7 | none: it never falsifies H1 | $\hat R \le 0$: not estimable. $\lvert\rho_{\mathrm{dis}}\rvert > 1$: reported as is and flagged | pr:736–737, pr:1902–1908 | `robustness.global_gate`, `robustness.disattenuate`, `stats.SPLITS` |
| **`frac_unstable_eq`** (exploratory) | ρ(`frac_unstable_eq`, $d$) per domain and pooled 9/6/9, CIs from id 7 | none | none | No threshold and no verdict, never promoted (RD-B8) | pr:1924–1932; RD-B8, am1:224–230 | `robustness.frac_eq` |
| **Budget-censored flag** (disclosure) | Per cell: did every Arm S seed stop at the compute cap? | none | none | Disclosure only (§4.3.3). [Code note A1: not computed at `5b64eab`; the plan is the prereg text] | pr:2031–2032 | none yet |
| **Decision tree** (framing) | The verdict fields above | Rows are not exclusive, and every row that holds is reported, in order: **1** some domain's L1 fails and anchor OK; **2** some domain is a mechanism null; **3** H1 and H2 pass and H5 passes; **4** H1 and H2 pass and H5 does not pass (falsified or not supported), naming the deciding control(s); **5** H1 and H2 do not both pass ("mixed"); **6** H3 interaction-dominated | n/a | [Ruling B3 (controller, provisional until the P4 gate): row 4 fires for any H5 that does not pass, as RD-B10 freezes. Its label at `5b64eab`, "1-epoch diagnostic ties μ", is C6-specific and is being fixed on branch `fix/analysis-prereg`. The paper says "the one-epoch diagnostic ties μ" only when C6 is among the deciding controls] | 05 §8.1; RD-B10, am1:168–174; pr:1943–1944 | `scorecard.tree_paths`, `scorecard.TREE_ROWS` |

The H3 decomposition (Q5 gloss, pr:1036–1055; RD-B5, am1:200–206) models
$d_{bc} = m + \alpha_b + \beta_c + \gamma_{bc} + \varepsilon_{bc}$, with mean squares $MS_B$,
$MS_D$ and $MS_{BC}$ over $n_B$ backbones and $n_D$ datasets:

$$
\sigma^2_B = \frac{MS_B - MS_{BC}}{n_D},\qquad
\sigma^2_D = \frac{MS_D - MS_{BC}}{n_B},\qquad
\sigma^2_{BC} = MS_{BC} - \bar v,\qquad
\bar v = \operatorname{mean}_{\text{cells}} \frac{\mathrm{Var}^*(\Delta^*)}{s^2_{\mathrm{pooled}}}.
\tag{14}
$$

A negative component is set to 0 and reported. $\bar v$, the known seed-noise stratum on the
$d$ scale, is held at its full-data value inside the replicates (RD-B5). H5's statistic is

$$
\Delta\rho_c = \rho_{\mathrm{pooled}}(|U|) - \big|\rho_{\mathrm{pooled}}(c)\big|.
\tag{15}
$$

**Reading the table.**

- **H2 passes on a point threshold.** The pass rule asks that every scored domain's *point*
  balanced accuracy reach 0.75. It asks nothing of the CI, and falsification needs two scored
  domains whose CI lower bound is at most 0.5. With 6 to 9 cells and unbalanced classes, BA is
  coarse, and one scored domain can meet the pass threshold while its CI includes 0.5 (r2 W8).
  A data-free example: six resolvable cells, four positive and two negative, where the
  predictor gets two of the positives and both negatives right. The point BA is
  (2/4 + 2/2)/2 = 0.75, which passes. The stratified bootstrap resamples the two correct
  negatives, so TNR is 1 in every replicate. It also draws all four positives from the two
  missed ones in 1/16 of replicates, more than 2.5%. The lower bound is therefore 0.5. Such a
  domain counts toward falsification, but falsification needs two of them, so H2 can still
  pass. Every BA is reported with its class counts and its CI. H3(a)'s 0.60 is likewise a point
  threshold.
- **Why H2 checks "underpowered" first.** Read literally, a domain with two resolvable cells
  would count as scored, and a null study could then pass 5–25% of the time. With the
  six-cell minimum, the two-domain minimum and the fixed order, the closure register's
  simulation puts a false pass at ≤ 2% (Q1 gloss, pr:941–944). The price is that H2 will often
  be reported as underpowered (pr:1941–1942).
- **Why H5 uses $|\rho_c|$ and a margin.** A practitioner can flip a control's sign for free,
  so a strongly inverse control is a threat, not a weak predictor (Q6 gloss). The 0.10 margin
  and the one-sided 90% bound ask $|U|$ to beat each control clearly, not merely tie it.
  $|U|$ sits close to its ceiling, the product of C4 and C5, and within every domain it ranks
  cells almost exactly as that product does (§4.2.8). A product of the two dimension counts
  could beat each one alone, so **an H5 pass against C4 and C5 does not separate stability
  from dimension** (r2 W1). A comparison with that product is declared in
  advance as exploratory (`exploratory-plan.md`, E1).
- **The global gate is demoted.** Across domains, ρ can be carried by differences between
  domains. It is reported beside its noise-ceiling correction ($\hat R$, the split-half
  reliability of $d$ over seeds) and never falsifies H1.
- **The tree is flat** (RD-B10). Each row reads its verdict fields directly, and rows can
  co-occur. Row 3 does not read L1 or L2, so it can hold together with row 1 or row 2. The
  abstract claims a positive result only if H1 and H2 both pass (pr:1943–1944).

### 4.6.4 Where amendment 1 reads the prereg-v1 text differently

Two frozen readings of amendment 1 resolve verdicts that the prereg-v1 text leaves ambiguous,
and they do so in a way that departs from a literal reading of that text. We disclose both as
readings.

- **H3, RD-B6** (am1:208–214; `secondary._h3_verdict`). Prereg-v1 says "if all three components
  are ≤ 0, H3 is 'not estimable'" with no exception (pr:1049–1050, 1063–1064). Amendment 1
  checks falsification first: H3 is not estimable only when every component is ≤ 0 **and**
  (b) does not falsify. The interaction clause cannot fire on all-zero components, so the two
  readings differ in one case only: every component is zero, (b) mismatches in two domains, and
  H1 passes. Amendment 1 then reports *falsified*, where prereg-v1 would report *not estimable*.
- **H4, RD-B7** (am1:216–222; `secondary.h4`). Prereg-v1 lists "L1 holds and L2 fails" among
  H4's falsifiers (pr:1075–1080), but defines no overall pass. Amendment 1 defines one: L1 holds
  in all three domains and mediation holds or is uninformative in every domain. That definition
  **does not read L2**. H4 can therefore pass while one domain is a mechanism-level null. In
  that case tree row 2 also holds, and the paper reports both.

Both readings were frozen at gate 3, when only the pilot's measurements existed: before any
grid run, and so before any benefit (am1:104–106).

### 4.6.5 Multiplicity, power and what is exploratory

The confirmatory family is exactly {H1, H2}, and both are stated pass or fail in the abstract.
Decisions are threshold-based, so no alpha is spent. The protection is the freeze plus fixed
decision rules. Anything the evaluation spec does not enumerate is exploratory and labelled so
(pr:1933–1936). The planning simulations, which are not results, set the expectations
(pr:1937–1944):

- H1's power at a per-run SD of 1.5 points is 0.44 at a true within-domain ρ of about 0.6. It
  is 0.80–0.93 at 0.66–0.81 and at least 0.995 above 0.86, so H1 is weak below about 0.6.
- H2 is most likely declared underpowered unless benefits reach about 3 points or more in most
  cells of at least two domains.

The analyses r2 asked for that the prereg does not enumerate are declared before any final
result in `exploratory-plan.md` (E1–E4) and are never promoted to confirmatory status.
