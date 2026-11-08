# Adversarial Review 4 — `predictor-carries-the-value`

**Reviewer:** adversarial reviewer 4 · **Date:** 2026-11-09
**Candidate:** "At ≤30M scale, does a frozen non-JEPA encoder paired with a JEPA-trained
predictor recover at least 80% of full JEPA pretraining's downstream gain on both probe
and planning endpoints — implying the usually-discarded predictor, not the celebrated
encoder, carries JEPA's transferable value?" (candidates.md rank 4, score 80, lens B only)

**VERDICT: PROCEED WITH CHANGES — 6/10.**
Not scooped on the exact design; budget-feasible after trims; the demand (landscape
tension #7, gap 8) is real. But the candidate as written has three serious defects:
(1) the headline estimand — "≥80% of the gain" — is a ratio of small seed-noisy
differences whose denominator may be near zero or negative at this scale, and at 3 seeds
its confidence interval spans roughly ±0.3–0.8 on the recovery ratio, which makes the
pre-registered threshold untestable without a redesign; (2) the headline framing
("the field pretrains the wrong component") does not follow from any achievable result,
because a JEPA predictor only exists as the output of a joint JEPA pretraining run, and
the planning-endpoint direction of the question is already answered at large scale by
the DINO-WM line; (3) the run matrix silently assumes CIFAR-pretrained encoders transfer
to the LeWM planning environments, hides a ~40–80 GPU-h cost (throttling discount +
tuning parity + environment-domain encoders), and contains factorial cells that are
undefined as specified. All three are fixable. The fixes are listed at the end; without
them this is a kill.

---

## 1. SCOOPING — live search, 2026-11-09

**Method.** Six arXiv API queries (3 s apart) + two web searches, run this session.
Queries targeted: (q1) "joint embedding predictive" + predictor + frozen-encoder/
encoder-provenance; (q2) JEPA + predictor + transfer, sorted newest-first (18 hits);
(q3) JEPA with "predictor" in title (4 hits); (q4) which-component/provenance
phrasings (13 hits); (q5) ported/discarded-predictor phrasings (0 hits); (q6)
date-filtered 2026-09-01→2026-11-09, JEPA + frozen + encoder + predictor (15 hits).
Web searches: "JEPA predictor not encoder carries value frozen encoder factorial" and
the encoder-vs-predictor decomposition phrasings.

**Result: NOT scooped.** No paper runs an encoder-provenance × predictor-provenance
factorial with matched training at any scale, and no paper tests the "frozen non-JEPA
encoder + JEPA-trained predictor" arm on probe endpoints. The only papers with
"predictor" in a JEPA title remain the two the repo already holds (2607.16274,
2610.32562) plus two applications fetched live this session (below).

**Near-neighbors that bound the novelty claim** (all verified: repo IDs or fetched via
arXiv API this session):

| Paper | What it already does | What it leaves open |
|---|---|---|
| 2607.16274 (repo; confirmed live, 2026-07-08) | Ports frozen I-JEPA/V-JEPA 2 predictors onto CLIP/DINOv2/DINOv3/MAE via closed-form projection; occlusion endpoint only; released large checkpoints | No matched training, no planning or clean-probe endpoints, no random-encoder control, no fresh-predictor control |
| 2507.19468 + 2411.04983 (repo) | Frozen DINOv2 + trained predictor beats V-JEPA at forecasting; underpins DINO-WM | **The planning-endpoint direction of the candidate's question is already answered at large scale**: you do not need a JEPA-pretrained encoder for a JEPA-style world model |
| 2512.24497 (repo; v3 live on arXiv) | FAIR's component study trains predictors over a frozen encoder — i.e. its design already treats the predictor as the component under study | Cluster scale, no provenance factorial, no matched small-scale pretraining |
| 2608.07409, UniJEPA (fetched live, 2026-08-07) | Ablation row: freezing the encoder *without* predictor post-training drops planning success to 66.3% — a single encoder-vs-predictor attribution datapoint inside a method paper | One architecture, one direction, no factorial, no seeds reported for the ablation |
| 2608.20974, WA-JEPA (fetched live, 2026-08-21) | Encoder-family comparison (MAE/SigLIP2/DINOv3/V-JEPA 2) under one world-model recipe | Encoder axis only; no predictor provenance axis |
| 2610.15556 / 2611.04392, VPA/Aero-VPA (fetched live) | Applications built on the premise that the JEPA predictor is the key reusable module | Applications, not attribution studies |

**Reading.** The exact factorial is open, but the field is visibly circling it: FAIR's
own evaluation design (2512.24497) and at least three 2026 application lines
(2608.07409, 2610.15556, 2609.10506) already *assume* predictor-centric value. The
window is real but the "moderate" scoop rating in candidates.md is fair only for the
factorial-with-probes design; the planning-arm-only version of this paper is already
half-published by others. Consequence for design: the probe/occlusion factorial cells
are the moat; the planning arm is the crowded part.

---

## 2. FEASIBILITY — independent re-costing from constraints.md measured numbers

**Basis (measured, tools/bench_gpu.py):** ViT-Tiny 5.4M, 32×32, AMP bf16: 1,390 img/s →
36 s per 50k-image epoch, bench conditions. Constraints.md **mandates** planning at a
20–30% discount for multi-hour thermal throttling (plan at ~8–9 of 11.35 TFLOPS). The
candidate's arithmetic uses the undiscounted bench numbers throughout. At a 25%
discount: 48 s/epoch supervised.

**Arm (a), encoder pretrains (claimed 60 h):**

| Provenance | Claimed | Recomputed (400 ep, 25% throttle) | Note |
|---|---|---|---|
| JEPA (2–2.5× supervised) | 10 h | 48 s × 2.25 × 400 = **12.0 h** | claimed figure is the un-throttled bench number |
| Contrastive | 6 h | two-view SimCLR ≈ 2× supervised: 48 s × 2 × 400 = **10.7 h** | claimed 6 h ≈ 1.5× supervised — no 2-view contrastive runs that cheap; underestimated ~1.8× |
| Supervised | 4 h | 48 × 400 = **5.3 h** | ok-ish |
| Frozen-random | 0 | 0 | ok |
| **×3 seeds** | **60 h** | **≈ 84 h** | **+40% on the biggest arm** |

**Arm (c), predictor factorial (claimed 36 runs × 0.5 h = 18 h):** training a ~3–5M
predictor on precomputed frozen features at 0.5 h/run is plausible (2609.39235 pattern).
But the cell count is wrong in the other direction: the "jointly trained" predictor
column **exists only for the JEPA encoder** — there is no such thing as a predictor
jointly trained with a supervised or contrastive encoder unless you invent a new hybrid
objective (a new research question, not a control). The honest grid is 4 encoders ×
{ported, fresh} + 1 joint cell = 9 distinct cells, 27 runs, ~14 h. Budget fine; design
as stated is incoherent and must be re-drawn.

**Arm (d), planning (claimed 4 combos × 3 seeds × 5 h = 60 h):** two silent assumptions.

1. **Where do the planning-arm encoders come from?** Arm (a) pretrains encoders on
   CIFAR/STL. The LeWM suite (2603.19312: Push-T, TwoRoom-class) has its own observation
   distribution. Either (i) the frozen CIFAR encoders are reused on environment frames —
   a domain-mismatch confound that contaminates the entire planning decomposition
   (encoder-borne deficit vs domain-shift deficit are unidentifiable), or (ii) all four
   provenances are re-pretrained on environment frames — 4 provenances × 3 seeds ×
   ~2–4 h ≈ **24–48 h that appear nowhere in the budget**. The run matrix does not say
   which. This is the "hardware we do not have" class of error in environment form.
2. **4 combos cannot support the factorial claim.** The headline asks for recovery "on
   both probe and planning endpoints," but 4 of ~9 cells at planning endpoints cannot
   estimate encoder-borne/predictor-borne/interaction terms. The paper either claims the
   decomposition on probes only, or the planning arm grows.

**Missing entirely:** tuning parity. The repo's own discipline (2003.08505, invoked by
every sibling candidate) requires the contrastive and supervised baselines be tuned, not
default-configured — otherwise "full JEPA's downstream gain" G is inflated by a weak
baseline and the whole ratio is contestable. Minimal parity sweep: ~3 configs × 3
provenances × 1 seed ≈ 20–30 h.

**Recomputed total:** 84 (a) + ~15 (c) + 60 (d) + 24–48 (d-encoders, if done honestly)
+ 20–30 (parity) ≈ **203–237 h** vs the claimed 138 h. This still (barely) fits the
240 h working cap, but the advertised "~100 h reserve" — the candidate's headline
feasibility selling point and part of its F=5 score — **is illusory; the true reserve is
~5–35 h**, below the spirit of the ≥20% margin rule. Feasible only after trimming
(e.g., planning arm cut to 2 provenance pairs on env-pretrained encoders, or dropped to
a caveated secondary experiment).

**Checks that pass:** VRAM — ViT-Tiny JEPA at b256 ≈ 1.5–2.2 GiB < 3.3 GiB, fine; even
a 26–30M encoder with EMA copy fits at reduced batch, though **the run matrix never
actually trains anything above 5.4M, so the "at ≤30M scale" of the question text is
unexercised marketing — the paper would be a 5.4M-scale result and must say so.**
Longest single run ≈ 12 h ≪ 96 h cap. 3 seeds present in every arm. Checkpoint/resume
unproblematic. No hidden hardware beyond the environment-encoder issue above.

---

## 3. SO-WHAT

**Who cites it, genuinely:** the 2607.16274 authors (their open question is exactly
"is the predictor the reusable artifact?"); the DINO-WM/DINO-world line (2411.04983,
2507.19468) wanting the controlled small-scale confirmation; the LeWM ecosystem; the
~620-hit transplant genre deciding what to port; and 2609.31680's backbone-dependence
puzzle gets a candidate mechanism (if value rides the predictor, the encoder backbone
*shouldn't* matter — a genuine, underexploited connection the writeup undersells).

**What decision changes:** yes → port predictors, stop treating the encoder as the
deliverable at small scale; no → first controlled confirmation of the default workflow;
non-decomposable → the pre-registered interaction term corrects extrapolation from
2607.16274's checkpoint ports. The branch table in candidates.md is honest about this.

**Now the attack. Three ways a skeptical reviewer deflates it:**

1. **"The actionable version already exists."** If the finding is "frozen cheap encoder
   + trained predictor ≈ full JEPA at planning," that is DINO-WM's recipe, published,
   replicated (2507.19468, 2512.24497, and live-found 2608.07409 ablating in the same
   direction). The headline inversion — "the field pretrains the wrong component" — is
   also logically broken: a JEPA-trained predictor is *produced by* full JEPA
   pretraining (jointly, or over a frozen encoder, which is again DINO-WM). You cannot
   "pretrain the predictor instead of the encoder"; you can only *keep* a different
   artifact. The defensible claim is about which component of a completed JEPA run
   carries its transferable value — real, but a much quieter headline than the one
   being sold.
2. **"CIFAR-scale, who cares."** The structural-monopoly defense ("flagship-scale
   factorials are economically impossible") is half-right, but the candidate's own
   cited literature undercuts the other half: 2610.32562 shows small-scale
   JEPA-vs-contrastive orderings **reverse at every seed when predictor width changes**,
   i.e. the field already has evidence that ≤1M–30M-scale component orderings do not
   extrapolate upward. The audience that acts on tension #7 (FAIR, robotics groups)
   acts at ViT-L+. The honest framing — and the one that survives review — is that the
   result is *for the tiny-JEPA genre itself* (~10 papers/week training at exactly this
   scale, per slice 06), not "settles tension #7." candidates.md claims the latter.
3. **"The answer is endpoint-determined, not nature-determined."** On a clean-input
   linear probe the predictor is not in the inference path at all — a clean probe
   *mechanically* attributes all value to the encoder. On occlusion-completion
   endpoints, the predictor is the completion module — the deck is stacked the other
   way, and 2607.16274 shows the effect grows monotonically with mask fraction, so the
   "80%" figure is a function of an evaluation knob. Unless the endpoint suite is
   pre-registered as a *spectrum* (clean probe → occluded probe at swept mask ratios →
   rollout/planning) with the attribution reported per endpoint class, the headline
   number is a protocol artifact. This is the candidate's deepest so-what weakness: the
   question "where does the value live" has a different true answer at each endpoint,
   and the design must own that rather than average over it.

**Net:** demand is real, the factorial cells (random-encoder control, ported-vs-fresh,
matched training, interaction term) are genuinely unowned, but the paper is a
scope-the-claim contribution, not a field-inverting one. Sold as written, it gets the
"we knew this from DINO-WM" review.

---

## 4. RIGOR

**4.1 The ratio-of-differences estimand is noise-fragile — the central defect.**
Define G = (full-JEPA endpoint) − (baseline), P = (frozen non-JEPA encoder + JEPA
predictor) − (baseline); the pre-registered claim is R = P/G ≥ 0.8 on both endpoint
families. Plug in repo-grounded numbers: per-cell seed std on small-scale probes
σ ≈ 0.4–0.8 pts (identical configs move up to 4 pts across GPU *types*, 2609.32481; a
cherry-picked seed ≈ 1 std, 2109.08203). At 3 seeds, each cell mean has SE ≈ 0.23–0.46
pts, each difference ≈ 0.33–0.65 pts. The plausible G at ViT-Tiny/CIFAR-100 is 1–4 pts
— and its *sign* is not even safe, since 2610.32562 reverses the JEPA-vs-contrastive
ordering at every seed by changing predictor width alone. Delta-method CI on R:
- G = 4 pts, σ = 0.6: 95% CI ≈ ±0.25 — marginally able to separate R=0.8 from R=0.3,
  not from R=0.6 or 1.0.
- G = 2 pts: CI ≈ ±0.4–0.5 — the 0.8 threshold is inside the noise band of almost any
  outcome.
- G ≤ 1 pt: R is undefined in practice; every branch collapses to "inconclusive."
The three "graceful exits" in candidates.md all presuppose a *measurable* R. The modal
outcome of the current design is a fourth, uncited branch: **confidence intervals too
wide to assert any branch.** At planning endpoints it is worse — success-rate deltas at
3 seeds on a protocol family where four undocumented conventions move the same
checkpoint 84.0%→8.0% (2608.10145) cannot support a ratio threshold at all.
*Fix (mandatory): a ~15 GPU-h pilot measuring G first, a pre-registered power gate
(proceed with the ratio headline only if G ≥ ~4σ), seed count set by the power analysis
(predictor cells cost 0.5 h — run 5–8 seeds there; the constraint is the 12 h encoder
pretrains in the denominator), paired-seed reuse of frozen features across all cells
sharing an encoder, and a pre-registered fallback estimand (absolute cell table +
interaction term) for the G-small branch.*

**4.2 Tuning-parity trap.** G's baseline is a contrastive/supervised encoder trained by
the same authors whose headline benefits from G being large. Without the 2003.08505
discipline the repo demands of every other candidate, the inflated-G objection writes
itself. Unbudgeted; see §2.

**4.3 Ported-cell confound.** The port requires a feature-space map (closed-form
projection per 2607.16274). Any gain in the ported cell conflates predictor knowledge
with projection capacity. Required controls, absent from the writeup: projection-only
(no predictor), projection + random-weights predictor, and — since matched ViT-Tiny
training makes dimensions identical — an identity-port cell. Also pre-register
compute-matching: a fresh predictor trained to convergence on frozen features sees more
predictor-gradient steps than the joint predictor did; report compute-matched and
convergence-matched both, or the fresh-vs-ported comparison is unfair in one direction.

**4.4 Protocol fragility — yes, the 84%→8% failure mode applies here, twice.**
(i) The planning arm uses the same environment/goal-convention family in which
2608.10145 documented the collapse; every convention (goal offsets, episode counts,
replan frequency) must be pinned in prose and released configs. (ii) The occlusion-probe
endpoint has its own version: mask ratio, mask sampling, probe layer, and probe training
protocol jointly determine the attribution (per 2607.16274's monotone-in-mask-fraction
effect). The mitigation is the same: pre-register the full convention list and report
the recovery *curve* over mask ratio (with an AUC summary), never a single point.

**4.5 Headline conjunction.** "≥80% on both probe AND planning endpoints" is a
conjunctive test of two noisy quantities; the probability of a clean verdict is the
product. Pre-register per-endpoint-family claims instead.

**4.6 Scale-scope mismatch.** The question says "at ≤30M scale"; the matrix trains only
5.4M encoders. Either add one ~26M column for the key cells (~+25–35 h, which the real
budget does not have) or rewrite the question to the scale actually tested.

**4.7 Seed-noise on the fallback headline.** The pre-registered interaction term — the
designated rescue branch — is a difference-of-differences(-of-differences), the
noisiest estimand in the design. It cannot be the insurance policy unless the power
analysis of §4.1 covers it explicitly.

---

## REQUIRED CHANGES (conditions for proceed)

1. **Rebuild the headline estimand.** Pilot-then-gate: measure G in a ~15 h pilot;
   proceed with the ratio claim only if G clears the pre-registered power threshold;
   otherwise the paper's registered deliverable is the absolute 9-cell table +
   interaction decomposition. Mask-ratio curves with AUC, not point estimates; 5–8
   seeds on all cheap predictor cells; paired-seed feature reuse; per-endpoint-family
   claims instead of a conjunctive threshold.
2. **Re-frame the contribution.** Drop "the field pretrains the wrong component."
   Explicitly concede the DINO-WM line (2411.04983, 2507.19468, 2512.24497) answers the
   planning direction at scale; position the paper as the matched-training,
   multi-seed provenance factorial with the cells nobody owns (random-encoder control,
   ported-vs-fresh-vs-joint, clean-vs-occluded probe spectrum, interaction term), for
   the scale class the 2026 tiny-JEPA genre actually trains at. Connect to 2609.31680's
   backbone-dependence puzzle as a predicted consequence — that is the best so-what
   card in the hand and the writeup barely plays it.
3. **Fix the factorial.** Publish the real 9-cell grid (joint column exists only for
   JEPA); add projection-only, random-predictor, and identity-port controls; specify
   compute-matched vs convergence-matched fresh-predictor training.
4. **Make the planning arm honest or secondary.** Either budget environment-domain
   encoder pretraining for all provenances (+24–48 h) and enough cells for the
   decomposition, or demote planning to a caveated transfer experiment and let probes
   carry the headline. Pin every evaluation convention in prose (2608.10145).
5. **Re-cost with the mandated throttle discount and tuning parity.** Honest plan is
   ~200–235 h, not 138; state the true reserve and pre-commit the trim order (planning
   arm first, 4th provenance second).
6. **Add a predictor-width axis to at least the JEPA and fresh-predictor cells**
   (2 widths), or the entire attribution is hostage to the one convention 2610.32562
   already showed flips small-scale orderings; and align the question's stated scale
   with what is actually trained.
7. **Scoop hygiene:** re-run q2/q3/q6 of §1 before committing compute; watch
   specifically for 2607.16274 follow-ups and any FAIR descent of 2512.24497 to small
   scale — those two groups are the live threats.

**Score: 6/10.** Unscooped, cheap, real demand, salvageable design — but the
pre-registered headline is currently a number the experiment cannot measure, sold under
a framing the experiment cannot support, on a budget the plan understates by ~50%.
Fix those and it is a solid, citable scope-the-claim paper; run it as written and the
likeliest outcome is an inconclusive table and a "DINO-WM already told us" review.
