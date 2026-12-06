# Draft — Methods (outline §3 and §4: background, design, protocol and statistical plan)

**Status.** Assembled at M7 on 2026-12-06 from the pre-result draft pushed at `6c99ac8`, for the
framing the decision tree resolved to (B6 as the headline, B7, B3 in all three domains, and B5;
results template §11). Methods states the pre-registered design, so it carries no branch blocks
and its design text is unchanged. Its one open placeholder, the GPU-hours actually spent, is
filled from `results/budget.csv` and gate-ledger Entries 21–23 (77.062 GPU-h for the study's runs
plus 0.3040 GPU-h for the post-result GPU re-measurement of the mask draw). Sentences about
events that have since happened (gate 3's open question, the P4-gate confirmations, the
analysis-code merge) move into the past tense; N3's efficiency-core slowdown is corrected to the
core-pinned benchmark files (`exploratory-plan.md` §6b, erratum of 2026-12-03); and one bare
"E5" gets its full label. The M7 reports list every change: for the assembly,
`.superpowers/sdd/2026-11-19-phase3-grid-stack/task-M7-METH-report.md`, and for the polish below,
`.superpowers/sdd/2026-11-19-phase3-grid-stack/task-M7-POLISH-report.md`.

*M7 polish* (2026-12-06, task M7-POLISH, before the whole-paper review). The body's six editorial
HTML comments (code notes A1–A4 and B3, open items N1, N2, N4 and N5), which the build typeset as
orange boxes, are removed. §4.8.2 already stated each item; it now also says that every item is
closed and how (the open items' labels; N4's ruling at the P4 gate), defines the two kinds of note
in its own text, and drops its "removed before submission" sentences, since it stays in the paper
as Appendix A.10.2. Its pointer to task reports X102 and X103, which are not in the repository, now
names Entry 17 and the merge commit `95151f7` (Entry 18).

*M7 fix round* (2026-12-06, task M7-FIX, after the two whole-paper reviews `review-M7-A.md` and
`review-M7-B.md`; the controller's rulings, recorded in Appendix A.4.7 and gate ledger Entry 24).
Three sentences of the design text change, and no part of the design. Table 4's H4 row glosses the
label "scoping null": the paper reads it as "the theory does not transport there" only under tree
row 1, which needs anchor OK (B-I3). §4.3.3's budget-censored flag is written for a negative Δ
(B-M5). §4.1.1 defines the cell identifiers (B-M8). The μ-pipeline diagram's printed title writes
μ, not "mu" (DIAG's concern 4); it is re-rendered.

*History.* Drafted 2026-11-18, before the gate-1 freeze. Revised 2026-11-30 against the frozen
design, the pre-registration `prereg-v1` (frozen 2026-11-18) and its amendment 1, the gate-3 grid
freeze (`prereg-v1.1`, filed 2026-11-20), and against referee review r2 (`review-r2.md`).
Consolidated the same day (pass M7): §4.3–§4.6, first drafted in `methods-protocol.md`, are
merged here; tables and equations are numbered continuously; the freeze, determinism and
deviation material of the former §4.2.9–§4.2.11, the full gate-3 rules and most of the μ
pipeline's detail move to §4.7, appendix material (r2 CL4); and project-internal anchors and
editorial notes move to §4.8 (r2 CL2). Since the first draft, μ has been computed once on real
data, at P0 (2026-11-18, CPU only, train splits only), and its outputs are frozen; pilot P1 and gates G2, G3 and G4 have passed;
and the training grid is in progress (phases P2–P6, then the final evaluation sweep P7). Every
P0 number was re-derived from `prereg/predictions-v1.csv`. Revised again the same day (task A4),
before any result: §4.3.3 follows exploratory analysis E5 as reconciled in `exploratory-plan.md`
§6b (`4cd2b77`), the budget ladder's held-out step notes the investigator's ruling 3, and the code
notes of §4.8.2 describe the analysis code at `456537e`. The LaTeX build now typesets §4.7–§4.8
as Appendix A.9–A.10 (`latex/build.py`). Revised on 2026-12-03, after the P6 gate and before
any result: §4.3.3 records how the stop rules fired through P5 (Entries 17–19), with the floor
sentence corrected the same day at the boundary $e^* = W_{\mathrm{ep}}$, after an independent
fact-check kept outside the repository
(`docs/paper/drafts/reports/2026-12-03-disclosures-r4-report.md`, "Round 3", M7).

**No benefit, probe or hypothesis outcome appears in this draft.** The hypotheses were evaluated
once, after P7, and their outcomes are in §5, not here. Every number below is one of four kinds,
and the kind is stated where it appears: (i) a published number of the source paper, attributed
to it; (ii) a design constant of the frozen specification; (iii) a data-free computation on the
pinned predictor initialisation, the synthetic test fixtures or the upstream mask collator,
labelled as such; (iv) a value filed by the frozen pipeline at P0 (a prediction, a control or an
audit, never an outcome), or an engineering measurement (timing, memory, epoch caps, GPU-hours, a
CPU micro-benchmark), each with its source. A fifth kind, an explicit placeholder known only after
training, is gone: its one instance, the GPU-hours actually spent, was filled at M7. The
placeholder index at the end says where each formerly open value came from.

**Conventions.** The body cites paper sections and the pre-registration by section ("prereg
§10.7") and amendment 1 by name. Project-internal pointers (specification decisions such as
"07 D13", frozen readings "RD-B8", gate-ledger entries, closure questions, line anchors `pr:N` and
`am1:N`, code paths) are collected in §4.8, keyed by subsection (§4.7, itself appendix material,
keeps its anchors inline); Appendix A.8 maps each family to
its file and freeze tag. Two kinds of editorial note are stated in §4.8.2: a *code note* (the code
at commit `5b64eab` departs from the pre-registration on an item the controller has ruled; the
pre-registration text is the plan) and an *open item* (a difference found while drafting, before
its ruling). Until the M7 polish the body also marked each with a short HTML comment; every item
is now closed, and §4.8.2 says how.
Label hygiene: "control C*n*" is one of H5's controls, "threat C*n*" or "threat I*n*" an item of
§7, and "exploratory analysis E*n*" an analysis of `exploratory-plan.md`.

**Sources.** `docs/architecture/07-mu-estimator.md` (07), `prereg/preregistration.md` (prereg),
`prereg/amendment-1-g3-grid-freeze.md` (amendment 1), the P0 outputs the pre-registration freezes
(`prereg/predictions-v1.csv`, `prereg/mu-v1/`), `results/gate-ledger.md` (ledger),
`docs/architecture/01-model.md`, `02-training.md`, `03-data.md`, `04-evaluation.md` and
`05-experiments.md` (01–05), the analysis code in `src/jepa_mu/` at `5b64eab`,
`docs/paper/exploratory-plan.md`, and the source paper, Drive-vs-Decay
[arXiv:2610.02344, `costa2026drive`]. Its equations are cited as "its Eq. N"; a bare "Eq. N" is
one of this paper's Eqs. 1–22.

---

## 3. Background: the μ theory

**Notation.** "μ" alone names four different objects in this paper, and the two confirmatory
hypotheses test different ones (§4.2.6), so each object gets its own symbol. Code names appear
only so that a reader can find the column in the filed predictions.

| Symbol | Object | Filed as | Defined in | Used by |
|---|---|---|---|---|
| $\mu_{k\ell}$ | the stability ratio of data mode $k$ and predictor mode $\ell$, estimated as $r_k\,t_\ell$ | — | Eq. 4; §4.2.4 | the theory |
| $r_k$, $t_\ell$ | the data factor and the predictor factor | `r_modes`; per-draw predictor factors | Eqs. 7, 8 | — |
| $n_{\mathrm{data}}$, $n_{\mathrm{pred}}$ | the valid (non-excluded) data modes and predictor modes | `n_modes` $= n_{\mathrm{data}}\, n_{\mathrm{pred}}$ | §4.2.4 | — |
| $\lvert U\rvert$ | the unstable count: pairs with $\mu_{k\ell} > 1$, averaged over 64 predictor draws | `unstable_count` | Eq. 10 | H1, H4, H5, the global gate |
| $f$ | the unstable fraction, $\lvert U\rvert / (n_{\mathrm{data}}\, n_{\mathrm{pred}})$ | `frac_unstable` | Eq. 10 | H2, through $\theta^*_{\mathrm{dom}}$ |
| $\theta^*_{\mathrm{dom}}$ | H2's threshold: the median of $f$ over a domain's primary cells | `theta_star_domain` | Eq. 11 | H2 |
| $T_b$ | the predictor-side scalar of backbone $b$ | `pred_factor_scalar` | §4.2.6 | H3b |
| controls C1–C6 | H5's controls: dataset size, spectral slope, intrinsic dimension, the data-side-only count, the predictor-side-only count, the one-epoch rank slope | `c1_log_size`, `c2_spectral_slope`, `c3_mst_slope`, `data_side_only`, `pred_side_only`; control C6 from training | §4.2.8 | H5 |

H3 uses neither $\lvert U\rvert$ nor $f$: it decomposes the benefit grid and compares its backbone
ordering with $T_b$'s, and it touches $\lvert U\rvert$ only through H1's verdict, in its
falsification clause (§4.6.2). Where a sentence says "μ" without a symbol, it means the theory's
quantity in general, never a statistic that a hypothesis tests.

### 3.1 The linear model

Drive-vs-Decay [arXiv:2610.02344, `costa2026drive`] analyses JEPA training in a linear model
whose three parts are a context encoder $W \in \mathbb{R}^{d\times N}$, an EMA target encoder
$W_a \in \mathbb{R}^{d\times N}$ and a predictor $W_p \in \mathbb{R}^{d\times d}$. A sample
$x \in \mathbb{R}^N$ is masked elementwise by a binary context mask $m_1$, giving the context
view $x_1 = m_1 \odot x$; the target encoder sees all of $x$, and a Bernoulli feature mask
$M_2 = \mathrm{diag}(m_2)$ with $m_2^i \sim \mathrm{Bernoulli}(p_{\mathrm{tgt}})$ selects its
output features. The loss is

$$
\mathcal{L}(W, W_p; W_a) \;=\; \tfrac12\,\mathbb{E}\!\left[\,\lVert W_p W x_1 - \mathrm{sg}(M_2 W_a x)\rVert_2^2\,\right],
\tag{1}
$$

and, with the predictor held fixed for the stability analysis, the gradient flow is

$$
\begin{aligned}
\dot W &= -W_p^\top W_p\, W\,\Sigma_{11} + W_p^\top \bar M_2\, W_a\,\Sigma_{X1},
\qquad \dot W_a = \beta\,(W - W_a),\\
\Sigma_{11} &= \mathbb{E}[x_1x_1^\top], \qquad \Sigma_{X1} = \mathbb{E}[x\,x_1^\top],
\end{aligned}
\tag{2}
$$

where $\bar M_2 = \mathbb{E}[M_2]$ and $\beta$ is the EMA rate. Two features of Eq. 2 make the
study possible. The data enter only through two *uncentred* second moments, the context view
against itself and the full input against the context view, and the predictor enters only
through $W_p^\top W_p$ and $W_p^\top \bar M_2$. None of these objects needs a gradient, which is
why a quantity built from them can be computed on a CPU before any training.

### 3.2 Drive, decay and the stability ratio

Linearising Eq. 2 around the collapsed fixed point gives, per mode $i$, a driving eigenvalue
$\gamma_i \in \mathrm{Spec}(\Sigma_{X1}^\top \otimes W_p^\top \bar M_2)$, which measures how much
predictable structure the mask leaves across the visible–masked boundary, and a decay eigenvalue
$\sigma_i \in \mathrm{Spec}(\Sigma_{11} \otimes W_p^\top W_p)$, which measures the pull back
toward the constant solution. Their ratio $\mu_i = \gamma_i/\sigma_i$ governs the mode through

$$
\lambda^2 + (\beta + \sigma_i)\,\lambda + \beta\,\sigma_i\,(1 - \mu_i) = 0 .
\tag{3}
$$

When $\mu_i > 1$ the constant term is negative, a positive real root exists, and the mode grows
away from collapse; when $\mu_i < 1$ it decays. The EMA rate $\beta$ multiplies the constant
term without changing its sign, so for a real drive it sets how fast a mode escapes or dies but
not whether it does (the paper's Mechanism 3). Under the paper's Assumption 3.2 (the two data
moments share an eigenbasis, and so do the two predictor operators) the ratio factorises over
pairs of a data mode $k$ and a predictor mode $\ell$,

$$
\mu_{k\ell} \;=\; \frac{c_k}{a_k}\cdot\frac{q_\ell}{p_\ell},
\tag{4}
$$

with $a_k, c_k$ the eigenvalues of $\Sigma_{11}$ and $\Sigma_{X1}$ along data mode $k$ and
$p_\ell, q_\ell$ those of $W_p^\top W_p$ and $W_p^\top \bar M_2$ along predictor mode $\ell$
(its Eq. 7). The unstable set is $U = \{(k,\ell) : \mu_{k\ell} > 1\}$; under exact decoupling and
a margin condition, $|U|$ is the number of unstable Jacobian eigenvalues (its Lemma 3.4). Because
eigenvalues of non-symmetric operators can be complex, the paper validates a real, non-negative,
eigenvector-paired form against effective rank,

$$
\tilde\mu_{k\ell} \;=\; \frac{|c_k|}{a_k}\cdot\frac{|q_\ell|}{p_\ell},
\tag{5}
$$

(its Eq. 51), and it warns that sorting the drive and decay spectra independently and pairing
them by rank "can miscount the unstable directions" (its App. A.4). On its tabular phase grid it
reports Spearman correlations of the paired count $|\tilde U|$ with effective rank of $+0.766$,
$+0.897$ and $+0.574$ on aloi, helena and jannis, and of the coarser rank budget
$\tilde r_{\mathrm{tight}}$ of $+0.905$, $+0.906$ and $+0.619$ (its Table 7).

### 3.3 The published properties under test, and what external validity demands

Three properties make the theory testable outside its home regime. First, the unstable-mode
count tracks the emergent representation rank. Second, $\mu$ factorises into a data-side and a
predictor-side term (Eq. 4), so $\log\mu_{k\ell}$ is additive in dataset and recipe for each pair
of modes. That additivity does not carry over to the count. $\lvert U\rvert$ compares each
$\mu_{k\ell}$ with 1, and a threshold can create interactions. Take two datasets with data factors
$\{2, 2\}$ and $\{1.2, 1.2, 1.2\}$: against a predictor with the single factor 1 their counts are
2 and 3, and against one with the factor 0.6 they are 2 and 0, so the ranking of the datasets
crosses with the predictor. What holds at our initialisation is an empirical fact, not a
structural one. Our filed counts are, to within 0.2 % of their variance, additive in log across
dataset and backbone (§4.2.4), so they cannot follow a benefit grid dominated by interactions.
The count in general can, so this is a property of our initialisation, not of the theory. Third,
the paper presents predictor scale, mask ratio and EMA as mechanisms that shift $\mu$; its Eq. 9
gives $\mu \propto 1/\alpha$ in the predictor's initialisation scale $\alpha$. For the
*initialisation-time count* used here only two of these knobs act: our drive is real by
construction (§4.2.3), so by Mechanism 3 the EMA schedule changes the rate of escape and not the
count, and we treat it as a frozen recipe constant rather than a $\mu$ input.

The paper validates the theory as an early-collapse account, across more than 800 Tabular-JEPA
configurations and I-JEPA runs on CIFAR-10/100, STL-10 and ImageNet
[arXiv:2610.02344, `costa2026drive`]. External validity, as tested here, asks it to make two
leaps at once: to operate on substrates it never saw (UCR/UEA series, SpeechCommands log-mel
spectrograms, new tabular sets under our tokenizers), and to predict a quantity it was never
validated against, the frozen-probe benefit of JEPA pretraining over matched from-scratch
training. The mediator chain (H4, §4.5) keeps the two leaps separable: the first is tested by
whether $\lvert U\rvert$ ranks the realised early-rank trajectory, the second by whether that
trajectory ranks the benefit.

### 3.4 The scope risk we accept: initialisation-time μ

The source paper's quantitative link between the initialisation-time count and effective rank
is claimed **on tabular data only**. For images it measures its mediating variable "after
predictor equilibration, not at initialisation" (its §7), states that "the initialisation-time
quantity is null on images" and that "no estimator of μ is claimed to mediate the accuracy gain"
(its App. K.2), and reports that the trained predictor's top eigenvalue
$\lambda_{\max}(W_p^\top W_p)$ re-equilibrates to 0.80–1.10 from initialisations spanning a 500×
range (its App. I.8). We use the initialisation-time $\mu$ in every domain, including the
CIFAR-100 anchor and the image-like 8×8 audio token grid, because the research question is a
*pre-flight* gauge and an equilibrated $\mu$ would require training. We therefore test a quantity
whose validity the source paper asserts for one domain and disclaims for images. A failure of
link L1 on a non-tabular domain is, under this design, as consistent with "the init-time
estimator is the wrong instrument there" as with "the theory does not transport there", and the
discussion says so (prereg §13).

A second consequence is specific to our recipes. At the pinned predictor initialisation (entries
$\mathcal{N}(0, 0.02^2)$, §4.2.3) the largest singular value of $W_p$ lies below
$p_{\mathrm{tgt}}$ in every backbone. The typical smallest predictor factor
$t_{\min} = p_{\mathrm{tgt}}/s_{\max}$ at $p_{\mathrm{tgt}} = 0.5$ is about 3.2, 3.9 and 1.9 for
B1, B2 and B3 (data-free), so every predictor mode pairs unstably with any data mode whose $r_k$
exceeds roughly 0.31, 0.26 or 0.53. On synthetic spectra (data-free) the count saturates for
flat spectra ($\lambda_i \propto i^{-0.5}$) and has real dynamic range only when the spectrum
decays about as fast as $i^{-2}$; 58 of 108 synthetic cells reach a saturated fraction of at
least 0.99. Near saturation the count is essentially (valid data modes) × (valid predictor
modes): it measures dimensions, not stability. P0 answered whether real spectra put primary cells
there, before the freeze (prereg §7, §13). Ten of the 24 primary cells are saturated
($f \ge 0.99$): all six audio cells, the three ElectricDevices cells and FordA with the
convolutional network (`forda__b2`; §4.1.1 defines the cell identifiers). No tabular
cell is (the tabular maximum is 0.9897), and the primary fractions span 0.7065 to 1. Within each
domain the count orders the primary cells almost exactly as the number of valid pairs does:
Spearman($\lvert U\rvert$, $n_{\mathrm{data}} n_{\mathrm{pred}}$) is 1.000, 0.956 and 0.996 for
time series, audio and tabular. At our initialisation, then, the primary statistic is close to a
dimension count, and not only in saturated cells. These are properties of μ alone, not of any
benefit. The investigator, having read them, decided before the freeze to freeze as filed and
disclose: no hypothesis, threshold, θ\*, control or prediction changed (prereg §13, §16.3).
*Why not change μ instead:* a μ changed after seeing how the counts rank the cells would be a μ
chosen with that knowledge, which is exactly what a pre-registration exists to prevent. A readout
at the paper's equilibrium scale is filed beside every cell to show how much of each count is the
initialisation scale; by the same decision it became an exploratory secondary (§4.2.5).

---

## 4. Pre-registered design

**Who decided.** Three roles recur here and in the pre-registration. *The investigator* is the
study's human author: the investigator took the design decisions, answered the pre-freeze
questions, approved the amendment and ruled at every gate. *The controller* is the AI agent that
operated the study under the investigator's direction: it ran the gates, the queues and the
freeze steps, ruled where a binding text needed a reading, and twice confirmed items under the
investigator's delegation (§4.7.6). *Executors* are implementing or documenting agents; their pins
and readings entered the frozen text only once the controller had accepted them, and they are
marked as executor readings (prereg §0). None of the three could change a filed prediction or a
threshold after the freeze. Appendix A.6 lists who decided what.

### 4.1 The grid, the candidate pool and the backbones


#### 4.1.1 The 24-cell grid

The benefit grid crosses three backbone families with eight datasets in three domains, for 24
cells: time series (FordA, ElectricDevices, PenDigits), audio (SpeechCommands v0.02 with 35
classes, AudioMNIST) and tabular (Adult, Helena, Jannis). A cell is written `dataset__bN`: `sc35`
is SpeechCommands (35 classes), `elecdev` ElectricDevices, and b1, b2 and b3 are the Transformer,
the convolutional network and the MLP-Mixer. CIFAR-100 is a reference cell outside
the grid, the theory's home turf in one sense only: the source paper ran its I-JEPA experiments
there, although its quantitative initialisation-time validation is tabular. Its $\mu$ is filed
with all three backbones, but it is trained with B1 and B3 only, in the JEPA arm alone, three
seeds each, at the unswept base learning rate 1e-3, with no from-scratch arm and no random-init
floor (prereg §10.3, §10.7; amendment 1). It does **not** validate our $\mu$ estimator: the source
paper calls the initialisation-time quantity null on images (§3.4), and the one check of the
estimator it hosts, the smoke pair of §4.2.7, is a sanity check. What the anchor can show is
narrower. The decision tree's "anchor OK" qualifier asks whether every anchor cell's
early-rank-slope interval lies above zero (prereg §5, H4; Table 4). If it does, our training and
mediator pipeline reproduces early rank growth on the data the source paper trained on. That
reduces, but does not rule out, the chance that a failure in another domain is a fault of our
implementation, and the paper claims no more for it.

Rules fixed at the freeze (a swap rule, a nine-step degradation ladder tested against a 180 GPU-h
matrix budget **and** a 240 GPU-h all-in budget, and a sweep-cutting rule) could still change the
grid at gate 3, reading pilot timing and memory only, never an outcome, and never a hypothesis
threshold (prereg §12.2; §4.7.1 states them in full).

**What gate 3 chose** (amendment 1, filed 2026-11-20). Nothing was swapped. Priced from the
pilot's measured rates, the full grid projected to 131.4 GPU-h (matrix) and 153.9 GPU-h (all-in),
so the first combination, L0-A, passed: full SpeechCommands, all three tabular slots, 24 cells. The sweep estimate, 32.4 GPU-h, exceeded the 25 h cut, so
the sweep runs at two points, {3e-4, 1e-3}, for every cell and both arms. No domain's filed
predictions over its post-G3 cells are one-sided, so H2 scores at most three domains; how many it
would score depended on outcomes that did not exist at gate 3. Epoch caps are in Table 3. After gate 3 the grid can
shrink only by a smaller, pre-ordered budget ladder that never cuts seeds, arms or a domain
(§4.7.1).

#### 4.1.2 The candidate pool

The predictions are filed not for the 24 cells alone but for every row that could ever enter the
grid. The reason is a forking path: had gate 3 swapped in an alternate with no prediction on file,
one would have been computed after timing had been seen. The pool therefore has 37 rows: the 8
primaries, the anchor, 11 pre-listed alternates and 17 smoke settings on CIFAR-100 (§4.2.7). $\mu$
is computed for every non-smoke row with all three backbones and for every smoke row with B1 only,
which gives $20 \times 3 + 17 = 77$ filed predictions. The admission rules were written from
archive and OpenML metadata only, before any alternate's data had been inspected, and cost is
deliberately not one of them, because gate 3's timing rule is where an expensive row is ejected
(§4.7.1 lists the rules and the alternates).

**Table 1. Grid rows and the anchor: tokenization, mask and μ dimensions.** $T$ is the token
count, $N$ the dimension of the flattened raw-token vector, $p_{\mathrm{tgt}}$ the expected
target-token fraction. Train / test are our splits; a validation split is held out of train and
never counted in it (§4.7.1).

| Row (domain) | Source | Train / test | Tokenizer | $T$ | $N$ | Mask | $p_{\mathrm{tgt}}$ |
|---|---|---|---|---|---|---|---|
| FordA (ts) | UCR 2018 | 3,241 / 1,320 | patch 16, tail 4 dropped | 31 | 496 | contiguous spans | 16/31 |
| ElectricDevices (ts) | UCR 2018 | 8,033 / 7,711 | patch 8 | 12 | 96 | contiguous spans | 0.5 |
| PenDigits (ts) | UEA 2018 | 6,745 / 3,498 | patch 1, 2 channels | 16 | 16 | spans, time-aligned | 0.5 |
| SC35 (audio) | Speech Commands v0.02 | 84,843 / 11,005 | 32×32 log-mel, patch 4×4 | 64 | 1,024 | two 4×4 blocks | 0.5 |
| AudioMNIST (audio) | AudioMNIST | 20,000 / 6,000 | as SC35 | 64 | 1,024 | two 4×4 blocks | 0.5 |
| Adult (tab) | OpenML 1590 | 35,167 / 9,768 | 1 token per feature, one-hot categoricals | 14 | 88 | random feature subset | 0.5 |
| Helena (tab) | OpenML 41169 | 46,941 / 13,039 | as Adult (27 numeric) | 27 | 27 | random feature subset | 14/27 |
| Jannis (tab) | OpenML 41168 | 60,287 / 16,747 | as Adult (54 numeric) | 54 | 54 | random feature subset | 0.5 |
| CIFAR-100 (anchor) | torchvision | 45,000 / 10,000 | patch 4×4×3 | 64 | 3,072 | I-JEPA multiblock | 0.42589 (realised) |

The tokenizer emits raw, unlearned token vectors, shared by all three backbones and by the $\mu$
pipeline through one hashed module: z-normalised patches for time series, a 32-bin, 32-frame
log-mel spectrogram cut into 4×4 patches for audio (deliberately the same 8×8 token geometry as
the CIFAR anchor), and one token per feature for tabular rows (§4.7.1 gives the rules).

The mask distribution is part of the instrument under test, because the drive term measures what
the mask leaves predictable, so one module implements it for the $\mu$ pipeline, for pretraining
and for the pretraining validation loss. Time-series masks place contiguous spans covering half the
timesteps, applied to all channels at once so that a model cannot copy a co-located visible
channel; audio masks place two non-overlapping 4×4 token blocks; tabular masks choose half the
feature tokens uniformly, following T-JEPA [arXiv:2410.05016, `thimonier2024t`]. For these rows
the context is the complement of the target, and $p_{\mathrm{tgt}}$ is exact. The anchor's mask is
the I-JEPA multiblock mask of Drive-vs-Decay's released collator, quirks included, which move the
realised context fraction from the nominal 0.85 to about 0.17 (data-free); $\mu$ uses the target fraction of its own 1,024 pinned draws, 0.425888,
filed at P0 (prereg §4.3). *Why the stream and not the exact expectation:* the data-side mask
moments come from the same draws, so using their own target fraction keeps both factors of $\mu$
describing one mask sample.

#### 4.1.3 The three backbone families

A backbone family is a complete pinned recipe, namely encoder architecture, embedding width and
predictor proportions, because that is the unit a practitioner adopts and the resolution at which
the time-series transplant study reports its backbone-dependence puzzle
[arXiv:2609.31680, `feng2026joint`]. Encoders and predictors are never recombined across families;
which side of $\mu$ carries any predictive power is tested by the side ablations of §4.2.8
instead. All three families are trained with the same objective, an EMA-teacher masked-latent
JEPA of the I-JEPA class [arXiv:2301.08243, `assran2023self`], implemented against the EB-JEPA
reference stack [arXiv:2602.03604, `terver2026lightweight`], because that is the regime in which
$\mu$ is derived; a teacher-free objective such as SIGReg
[arXiv:2511.08544, `balestriero2025lejepa`] would confound the external-validity question.

**Table 2. The backbone recipes** (prereg §9). $d$ is the trunk width and probe feature
dimension; $d_{\mathrm{pred}}$ the predictor width. Parameter counts are of the built models at
the 64-token cells.

| | B1, Transformer | B2, conv/TCN | B3, MLP-Mixer |
|---|---|---|---|
| Trunk | pre-norm ViT, $d$ = 192, depth 12, 3 heads, GELU, final LayerNorm | width 128, 4 stages × 3 residual blocks, GroupNorm(8); 2D kernel 3×3, 1D kernel 9 (TS dilations 1, 2, 4, 8) | $d$ = 256, depth 8, token-MLP hidden 128, channel-MLP hidden 1,024 |
| Context interface | visible tokens only | full sequence, masked positions replaced by a learned vector | full sequence, masked positions replaced by a learned vector |
| Predictor ($d_{\mathrm{pred}}$, depth, heads) | 96, 6, 3 | 128, 3, 4 | 256, 2, 8 |
| $(d, d_{\mathrm{pred}})$ seen by μ | (192, 96) | (128, 128) | (256, 256) |
| Total parameters | 6,075,072 | 4,199,168 | 6,103,296 |

All predictors are narrow pre-norm transformers with an input projection, a learned mask query at
target positions, a final LayerNorm and an output projection, which keeps every family inside the
parametrisation for which $\mu$'s predictor side is defined (§4.7.1 gives the shared embedding
layers). Two recipe-level asymmetries are stated rather than hidden. B1 drops masked tokens from
the context encoder, as canonical I-JEPA does, while B2 and B3 cannot drop tokens and fill them
with a learned mask vector, so "family" includes the masking interface. And B2's tabular variant
convolves over feature tokens in a pinned column order, chosen for recipe uniformity, not
plausibility. Every probe and mediator reads one fixed layer of the online encoder (§4.4.1).
*Compute:* the $\mu$ pipeline uses no GPU, and in the pilot every dataset × backbone × arm rate run
fitted the batch of 256 in one pass (largest peak 1.83 GiB of 3.3 GiB usable), so no grid run
uses gradient accumulation (§4.7.1).

### 4.2 The μ pipeline

#### 4.2.1 Specified from the equations, with the released code as an oracle

The released Drive-vs-Decay code could not simply be transcribed: its image estimator sorts the
drive and decay lists independently, which the paper says can miscount; it is built for pooled
image tokens under a scalar Bernoulli mask, whereas our grid has structured masks over three
modalities; and its image directory is licensed CC BY-NC 4.0, a licence a port would inherit. We
therefore re-derived the estimator from the paper's equations, pinned every free choice, and run
the upstream code only as an executable oracle inside a test harness, where every intended
difference is measured (§4.7.5). Three independent clean-room implementations, written from the
specification alone, matched production before the freeze (§4.7.2). §4.2.2–§4.2.4 state the
figure's boxes; §4.7.3 gives the details.

```mermaid
flowchart LR
    accTitle: The frozen μ pipeline
    accDescr: The data side turns a pinned train subsample of raw tokens and a pinned mask distribution into per-mode data factors r_k. The predictor side turns 64 pinned initialisation draws into per-mode predictor factors t_l. Each pair's product is compared strictly with 1, per draw, and the per-draw counts are averaged into the primary statistic and its secondaries, which are written as canonical JSON and hashed.

    X["train subsample, raw tokens<br/>n = min(n_train, 20,000)<br/>uncentred Σ (float64)"] --> DS["Σ₁₁ = Σ ⊙ P, Σ_X1 = Σ·diag(ρ)<br/>eigh → a_k, v_k; c_k = v_kᵀΣ_X1v_k<br/>r_k = |c_k| / a_k"]
    MK["mask module, 1,024 draws<br/>ρ = E[m₁], P = E[m₁m₁ᵀ], p_tgt"] --> DS
    MK -->|p_tgt| PS
    I["64 init draws per backbone<br/>W_in, W_out ~ N(0, 0.02²)"] --> PS["W_p = W_out·W_in<br/>singular values s_ℓ<br/>t_ℓ = p_tgt / s_ℓ"]
    DS --> U["per draw: |U| = number of pairs (k, ℓ)<br/>with fl(r_k · t_ℓ) > 1"]
    PS --> U
    U --> A["mean over draws: unstable_count (primary)<br/>frac_unstable, mu_max (secondaries)<br/>controls C1–C5, θ*_dom, T_b"]
    A --> H["canonical JSON per cell → sha256 → manifest → tag"]
```

#### 4.2.2 The data side: raw tokens and structured-mask moments

For each dataset row the data side reads a hashed subsample of
$n = \min(n_{\mathrm{train}}, 20{,}000)$ train rows, concatenates each sample's tokens into
$x \in \mathbb{R}^N$, and forms the second moment $\Sigma = \tfrac1n X^\top X$ in float64,
deliberately **uncentred**, because Eq. 2's moments are raw second moments. It reads the tokenizer
output *before any learned layer*: a data factor computed on a backbone's embedded tokens would
carry backbone weights, and the data × predictor separation that H3 tests would fail by
construction. A small frozen reader checks every file against the dataset manifest and has no path
to the validation or test arrays, so $\mu$ cannot see held-out data (prereg §4.4).

The mask enters through its exact moments, estimated from 1,024 draws: the context-keep mean
$\rho = \mathbb{E}[m_1] \in \mathbb{R}^N$ and second moment
$P = \mathbb{E}[m_1 m_1^\top] \in \mathbb{R}^{N\times N}$. Because the mask is drawn independently
of $x$,

$$
\Sigma_{11} = \mathbb{E}[(m_1\odot x)(m_1\odot x)^\top] = \Sigma \odot P,
\qquad
\Sigma_{X1} = \mathbb{E}[x\,(m_1\odot x)^\top] = \Sigma\,\mathrm{diag}(\rho)
\tag{6}
$$

hold exactly: they are Eq. 2's own definitions under our real mask distribution. For an i.i.d.
Bernoulli mask they reduce to the paper's closed form (its Eq. 10). *Why the general form:* a span
or block mask correlates the keep bits of neighbouring tokens, which is what makes the pretext task
more than interpolation, and the Bernoulli closed form would misstate it.

The data factor follows Eq. 5's eigenvector pairing. With $(a_k, v_k)$ the eigenpairs of
$\Sigma_{11}$ in descending order,

$$
c_k = v_k^\top \Sigma_{X1} v_k, \qquad r_k = \frac{|c_k|}{a_k},
\tag{7}
$$

so that each drive $c_k$ stays attached to its own decay $a_k$. The pairing leans on the shared
eigenbasis of Assumption 3.2, which we measure rather than assume: every cell files a decoupling
residual, the share of $V^\top\Sigma_{X1}V$ (in Frobenius norm) that lies off the diagonal $r_k$
reads. At P0 it runs from 0.031 (Jannis) to 0.475 (the anchor), so the pairing is a measured
approximation whose quality varies by an order of magnitude across rows (threat C6; §4.7.3 lists
every row). Data modes with $a_k \le 10^{-12} a_{\max}$ are excluded and reported, never counted
as unstable. Each row's data side is a single estimate, one subsample and one mask stream: the
spread each cell files is over predictor draws only, which threat C1 discloses and exploratory
analysis E3 probes with a second, report-only draw.

#### 4.2.3 The predictor side at initialisation

The predictor side reads the only part of a nonlinear transformer predictor that exists in the
linear model, the product of its two linear maps,
$W_p = W_{\mathrm{out}} W_{\mathrm{in}} \in \mathbb{R}^{d\times d}$ with
$W_{\mathrm{in}} \in \mathbb{R}^{d_{\mathrm{pred}}\times d}$, as the released estimator does. For
each backbone, 64 initialisation draws are taken with entries $\mathcal{N}(0, 0.02^2)$, the I-JEPA
and upstream initialisation, which the training code also uses. The scale was frozen before any
real-data $\mu$ existed because, by the paper's Eq. 9, it is the most powerful predictor-side knob
and would otherwise become a tuning parameter. From the singular values $s_\ell$ of $W_p$
(descending) we form

$$
p_\ell = s_\ell^2, \qquad |q_\ell| := p_{\mathrm{tgt}}\, s_\ell, \qquad
t_\ell = \frac{|q_\ell|}{p_\ell} = \frac{p_{\mathrm{tgt}}}{s_\ell},
\tag{8}
$$

where $p_{\mathrm{tgt}}$, the expected target-token fraction of the same 1,024 mask draws, stands
in for $\bar M_2$. That is a convention, not the paper's definition: its $m_2$ masks the target
encoder's output features, whereas our targets are token sets.

Using singular values rather than the eigenvalues Eq. 4 literally asks for is the most
load-bearing single choice in the estimator. A Gaussian-initialised $W_p$ is strongly non-normal
(its spectral radius is only 0.37–0.42 of $s_{\max}$, data-free), so its eigenvalues are complex
and the literal Eq. 4 is undefined without a further rule. Singular values agree with the paper's
sorted alternative (its Eq. 31), with the released code and with the paper's own image-side probe
(its App. K.1); and because $p_{\mathrm{tgt}} s_\ell$ and $s_\ell^2$ share one ordering, pairing
and sorting coincide on this side, so the paper's miscounting warning cannot bite here. *The cost:*
the paper's upper bound $\mu \le \tilde\mu$ (its Proposition C.4) and the identity of $|U|$ with
the number of unstable Jacobian eigenvalues (its Lemma 3.4) are proved under exact decoupling with
real spectra, so we claim neither. Our count is the theory's statistic evaluated on our factor
estimates, not a certified eigenvalue count. §4.7.3 gives the rejected alternative, which is filed
as a report-only readout.

#### 4.2.4 The unstable count

The two halves meet only in the product. For predictor draw $i$, with $\mathcal K$ the
non-excluded data modes and $\mathcal L^{(i)} = \{\ell : s^{(i)}_\ell > 10^{-12} s^{(i)}_{\max}\}$
the non-excluded predictor modes,

$$
\mu^{(i)}_{k\ell} = r_k\, t^{(i)}_\ell,
\qquad
U^{(i)} = \{(k,\ell) \in \mathcal K \times \mathcal L^{(i)} : \mathrm{fl}(r_k\, t^{(i)}_\ell) > 1\},
\tag{9}
$$

where $\mathrm{fl}(\cdot)$ is the IEEE-754 binary64 product and the inequality is strict; the
comparison is pinned to the bit because the counts are hashed. Every statistic is computed per
draw and only then averaged, because the mean of the counts is not the count at the mean factor:

$$
\underbrace{\overline{|U|} = \frac1{64}\sum_{i=1}^{64} |U^{(i)}|}_{\texttt{unstable\_count}\ \text{(primary)}},
\qquad
\underbrace{\overline{f} = \frac1{64}\sum_{i=1}^{64}\frac{|U^{(i)}|}{|\mathcal K|\,|\mathcal L^{(i)}|}}_{\texttt{frac\_unstable}},
\qquad
\underbrace{\overline{\mu_{\max}} = \frac1{64}\sum_{i=1}^{64} \mathrm{fl}\big(r_{\max}\, t^{(i)}_{\max}\big)}_{\texttt{mu\_max}} .
\tag{10}
$$

The rest of the paper writes $\lvert U\rvert$ for $\overline{|U|}$ and $f$ for $\overline{f}$.
$\lvert U\rvert$ is the primary statistic, fixed by the binding research question and frozen
before any GPU run so that it cannot be chosen after the fact; $f$ and $\overline{\mu_{\max}}$ are
the two pre-listed secondaries, reported beside it and never promoted to H1's statistic. $f$ also
carries H2's threshold (§4.2.6), so the two confirmatory hypotheses test two different summaries of
$\mu$. Exclusion follows the paper's requirement that every $a_k p_\ell > 0$: a zero-variance mode
has $\mu = 0/0$, a hole in the instrument, not an escape. B1's $W_p$ has rank at most 96 in a
192-dimensional space, so exactly 96 predictor modes are excluded in every B1 draw. The thresholds
are relative, so rescaling $x$ changes neither $\mu$ nor the exclusion set.

Two structural facts bound what the count can do (§4.7.3 gives the derivations and values). It
cannot be zero at our initialisation: $\max_k r_k \ge 1$ for any data-independent mask, and the
pinned predictor gives $t_{\min} > 1$ in every draw of every backbone; the bound has one gap, so it
is checked per cell, and at P0 no primary cell has a zero count (prereg §13). And the filed counts
are almost exactly additive in log over dataset and backbone: the interaction's share of the sum of
squares of $\log\lvert U\rvert$ is at most 0.141 % in any domain, and within audio
$\lvert U\rvert$ mostly ranks backbones. These are
properties of the filed counts, computed after P0 and before any training.

#### 4.2.5 The pipeline trigger and the equilibrium readout

The decision memo pre-commits to abandoning the question if the count is degenerate across the
grid before any GPU run: as ruled before any real-data $\mu$ existed, the trigger fires iff all 24
primary cells are *saturated* (unrounded $f \ge 0.99$) or all 24 are *zero*. At P0 it did not
fire: 10 of the 24 are saturated and none is zero (§3.4). Beside every cell we also file an
*equilibrium readout*, the same statistics with each draw's singular values rescaled to
$s_\ell / s_{\max}$, the top eigenvalue the paper reports after training (its App. I.8), to show
how much of each count is the initialisation scale. After P0 showed the near-saturation of §3.4,
the investigator made its fraction, `frac_unstable_eq`, an **exploratory secondary**, with no
threshold and no verdict, never promoted and never entering any test (prereg §13, §16.3; amendment
1); over the primary cells it spans 0.377 to 0.763. *Why exploratory and not more:* it was
promoted after its values had been seen.

#### 4.2.6 The predictions derived from μ alone: θ\*, the H2 sign rule and the H3b ordering

H2 asks whether $f$ predicts the *sign* of the benefit within each domain. Its threshold is
derived from $\mu$ alone and frozen with the predictions (prereg §6.1):

$$
\theta^*_{\mathrm{dom}} = \operatorname{median}\{\,f_c : c \text{ a primary cell of dom}\,\},
\qquad
\widehat{\mathrm{sign}}_c = \text{positive} \iff f_c \ge \theta^*_{\mathrm{dom}(c)},
\tag{11}
$$

over the 9, 6 and 9 primary cells of the time-series, audio and tabular domains. The threshold is
in fraction units because raw counts differ by orders of magnitude across cells, so a count
threshold would decide the small-$N$ domains in advance; the comparison is $\ge$ because a
saturated cell has a fraction of exactly 1.0, and a strict inequality could predict no positive
cell at all. The threshold is never recomputed, not after the smoke test and not after any gate-3
change. A domain whose filed predictions over its post-G3 cells are one class is excluded as
untestable, an outcome-blind trigger (gate 3 excluded none); an edge rule excludes a domain whose
resolvable cells all share one true sign; and **H2 then needs at least 2 scored domains**, or it is
declared underpowered. A domain whose *sign-resolvable* cells happen to carry one predicted class
is scored as filed, because a trigger on resolvability could only ever remove a domain that would
fail (§4.7.3). Under this rule H2 is a relative test, whether the cells $f$ places in a domain's
upper half benefit and those in its lower half do not; it does **not** test the theory's absolute
boundary $\mu = 1$, which every primary cell exceeds at our initialisation.

**The filed thresholds and predictions** (prereg §6.1), each θ\* the median of the unrounded
64-draw means, printed to 12 significant digits; §4.7.3 explains the splits:

| Domain | $\theta^*_{\mathrm{dom}}$ | Predicted positive | Predicted negative |
|---|---|---|---|
| time series | 0.984649658203 | ElectricDevices B1, B2, B3; FordA B2; PenDigits B2 (5) | FordA B1, B3; PenDigits B1, B3 (4) |
| audio | 0.999226768812 | AudioMNIST B2; SpeechCommands B1, B2 (3) | AudioMNIST B1, B3; SpeechCommands B3 (3) |
| tabular | 0.874209933811 | Adult B1, B2, B3; Jannis B2, B3 (5) | Helena B1, B2, B3; Jannis B1 (4) |

**Two summaries of μ, which order the cells differently.** H1 ranks cells by $\lvert U\rvert$; H2
thresholds $f$, which divides by the valid-pair count and so removes exactly the dimension effect
that dominates $\lvert U\rvert$ (§3.4). On the filed primary cells the within-domain
Spearman($\lvert U\rvert$, $f$) is only 0.220 in time series, −0.429 in audio and 0.767 in
tabular. In audio, $\lvert U\rvert$ ranks the two B3 cells first and second while $f$ puts both
below $\theta^*_{\mathrm{audio}}$ and predicts their benefit negative. A split confirmatory
verdict may therefore reflect the choice of summary rather than the theory, and the paper reports
it as such (threat C7). These are P0 facts; how the two summaries relate to the outcomes is
exploratory analysis E4.

H3b compares the backbone ordering of $\mu$'s predictor side with the backbone main effect fitted
to the benefit grid. Its scalar, the geometric mean
$T_b = \exp\big(\mathrm{mean}_{i,\ell}\, \log(0.5/s^{(i)}_\ell)\big)$ over a backbone's
non-excluded modes and 64 draws, depends only on the initialisation: 8.88 (B1), 27.1 (B2) and 13.4
(B3), predicting **B2 > B3 > B1** (data-free, and filed at P0; prereg §7). Within every primary
dataset $\lvert U\rvert$ instead orders the backbones B1 < B2 < B3, the order of their valid
predictor modes (the dimension effect of §3.4). The two pre-registered backbone predictions of
$\mu$ therefore disagree, and a claim about the mechanism of backbone effects rests on H3b's
ordering by $T_b$, not on H1's by $\lvert U\rvert$ (threat C4).

#### 4.2.7 The anchor and the μ-collapse smoke pair

Before any grid run, two short (75-epoch) CIFAR-100 B1 pretraining runs check that the implemented
$\mu$ separates a configuration that should collapse from one that should not (prereg §6.2). By the
bound of §4.2.4 no mask-ratio setting can reach $|U| = 0$, so the pair comes from the predictor
scale, as the paper's Eq. 9 suggests: a gain $g$ on both predictor maps of the same 64 draws, with
the collapse-side run (`-mulo`) at the smallest $g$ whose count is zero in every draw and the
escape-side run (`-muhi`) at the largest $g$ whose count is positive in every draw. P0 filed
$g = 10$ and $g = 5$ without escalation (§4.7.3). Gate G2 passes iff both runs finish their 75
epochs with finite losses **and** `-muhi` exceeds `-mulo` on both the early-rank slope over epochs
0–5 and the realised unstable count at epoch 5 (the investigator's decision of 2026-11-18). G2
passed on 2026-11-20 with no debugging (slope 0.90 against 0.47; count 70 against 20). The pair
is weaker evidence than its name suggests, for three reasons stated in advance: it rests on the
initialisation-time quantity the paper calls null on images (§3.4); the predictor re-equilibrates
during training, so collapse is not guaranteed even at $|U| = 0$; and the trained predictor's final
LayerNorm passes only the output map's factor $g$, while $\mu$ sees $g^2$. It is a sanity check on
the implementation, not a reproduction of the paper's published phase boundary.

#### 4.2.8 Trivial-baseline controls and side ablations

H5 asks whether $\lvert U\rvert$ predicts benefit better than statistics that need no theory. Five
of its six controls are CPU quantities computed by the frozen pipeline and filed with the
predictions, so none can be re-tuned once outcomes are visible (prereg §8; §4.7.3 gives each pin).

- *Control C1, dataset size:* $\log_{10} n_{\mathrm{train}}$.
- *Control C2, spectral-decay slope:* the least-squares slope of $\log\lambda_i$ on $\log i$ over
  the top ranks (at most 64) of the **centred** covariance of the very subsample $\mu$ used.
  Centred, because the top eigenvalue of an uncentred moment is mostly the mean input; $\mu$ itself
  stays uncentred.
- *Control C3, intrinsic dimension:* the minimum-spanning-tree estimator of IdEst
  [arXiv:2606.03338, `mordacq2026idest`], chosen because intrinsic dimension was the most reliable
  label-free predictor in a 260-model comparison [arXiv:2608.23182, `arputharaj2026comparative`].
  It is computed on the raw tokenized mediator-probe set, and H5 ranks it by the slope $m$ of
  $\log L$ on $\log n$, which is defined everywhere and orders cells as $d = 1/(1-m)$ does.

*Controls C4 and C5, the side ablations*, ask which half of $\mu$ does the work. With $\bar t$
the geometric mean of $t_\ell$ over all valid predictor modes, draws and backbones of the 24 grid
cells, and $\bar r$ that of $r_k$ over their valid data modes,

$$
\text{C4} = \#\{k : r_k\,\bar t > 1\}, \qquad
\text{C5} = \frac1{64}\sum_{i=1}^{64}\#\{\ell : \bar r\, t^{(i)}_\ell > 1\},
\tag{12}
$$

each counting modes of the factor it keeps, not pairs, so that the data-only control does not
re-import the backbone through the predictor width. *Control C6, the one-epoch diagnostic*, is the
slope of centred effective rank over epochs 0–1 of each pretraining run (§4.5.3), defined here and
read from the training logs. It shares its input with H4's link L2, so both can correlate with
benefit through the checkpoint rule rather than through what pretraining banked (threat I2;
exploratory analysis E2).

Controls C1–C4 are dataset-level, so each ties across a dataset's three backbones; controls C5 and
C6 vary with the backbone.

P0 fixes two facts about these controls, both properties of $\mu$ and the data, not of any benefit
(prereg §8). First, control C4 equals 1,024 in all six audio cells, so its Spearman correlation is
undefined on audio. Under a controller ruling written after P0's values had been read and before
any benefit existed, audio leaves the $\lvert U\rvert$-versus-control-C4 comparison **on both
sides**, which then runs on time series and tabular; the other five comparisons keep all three
domains. *Why both sides:* comparing $\lvert U\rvert$ on three domains with control C4 on two
would not be a paired comparison. Second, the count sits close to its ceiling: control C5 equals
the valid predictor modes in every primary cell, and control C4 the valid data modes in every
time-series and audio cell and nearly so in tabular. So within a domain $\lvert U\rvert$ ranks
cells almost as the product of controls C4 and C5 does, with Spearman 1.000, 0.956 and 1.000 for time series,
audio and tabular. The product is not one of the six controls, and H5 compares $\lvert U\rvert$
with controls C4 and C5 one at a time, as designed before P0. A product of the two dimension counts
could beat each one alone, so **an H5 pass against controls C4 and C5 does not separate stability
from dimension**. The pre-registration's own gloss reads such a pass the other way, as achieved
"although" the ranking is close to the product (prereg §8); we correct that reading here, before
any outcome exists, and the test is unchanged. If $\lvert U\rvert$ fails against one of them, this
closeness is the likely reason. To bear on the dimension reading, the paper reports the Spearman
correlation of benefit with $n_{\mathrm{data}}\, n_{\mathrm{pred}}$ beside that of
$\lvert U\rvert$, as exploratory analysis E1, and states in advance that $\lvert U\rvert$'s content
beyond dimension is supported only if $\lvert U\rvert$ beats that product.

### 4.3 Arms and matching

The three arms keep the pre-registration's names; the seed-0 continuation to the fixed horizon
(§4.3.2) belongs to Arm P and is not a fourth arm.

#### 4.3.1 Three arms per cell

Each of the 24 grid cells (a dataset paired with a backbone, §4.1.1) has three arms (prereg §10.3,
§10.7):

- **Arm P, JEPA pretraining.** The backbone's encoder and predictor are trained with the JEPA
  objective from the pinned initialisation. Three training seeds, P ∈ {0, 1, 2}.
- **Arm S, supervised from scratch.** The same embedding and trunk, with a linear head on the
  mean-pooled final-block feature, trained with plain cross-entropy and no label smoothing. Five
  training seeds, S ∈ {0, …, 4}.
- **Arm R, the random-initialisation floor.** It is never trained. Its three encoders are Arm P's
  three encoders at step 0, bit for bit, because Arm R reuses Arm P's initialisation stream. They
  are read in eval mode, with BatchNorm statistics left at their initial values.

The CIFAR-100 anchor has Arm P only: three seeds per anchor cell at base learning rate 1e-3, not
swept, with no Arm S and no Arm R. It yields no benefit; its one job in the analysis is H4's
"anchor OK" qualifier (Table 4).

**What differs between Arm P and Arm S.** By design, only the objective and the data each step
consumes. Both arms share the optimizer and its settings (§4.7.1), batch 256, the same bf16
autocast and validation indices, and the warmup-cosine schedule of Eq. 13, stretched over the
cell's **Arm P** epoch cap. Neither arm uses augmentation. *Why none:* applied to Arm S
alone it would unmatch the arms, and applied to both it would change the JEPA objective mid-study.
The cost is that on audio and images our scratch baseline is weaker than a community recipe would
make it (threat C3).

*Why Arm R exists.* A linear probe on random features can be far above chance. Arm R measures that
floor, "any features at all", so that a reader can see how much of either trained arm's accuracy
training actually bought. It is reported per cell and never enters Δ or $d$.

#### 4.3.2 One schedule and one stopping rule

**The schedule.** With spe the fixed number of optimizer steps per epoch, cap the cell's Arm P
epoch cap, $S = \mathrm{spe}\cdot\mathrm{cap}$ and
$W = \max(3\,\mathrm{spe},\ \mathrm{round\_half\_up}(0.05\,S))$ warmup steps, the learning rate at
step $k$ (0-indexed) is

$$
\mathrm{lr}_k =
\begin{cases}
\mathrm{base}\cdot (k+1)/W, & k < W,\\
\eta_{\min} + (\mathrm{base}-\eta_{\min})\cdot\tfrac12\big(1+\cos(\pi(k-W)/(S-W))\big), & W \le k < S,\\
\eta_{\min} = \mathrm{base}/100, & k \ge S \ \text{(Arm S only)}.
\end{cases}
\tag{13}
$$

The schedule's length is the **epoch cap, not the realised stop**. *Why:* the schedule then does
not depend on when a run stops, so a plateau stop truncates one fixed curve, the same for every
seed. The cost is that a primary checkpoint is typically read near the peak learning rate, before
any annealing (threat I3).

**The validation signal.** For Arm P it is the validation JEPA loss on the full validation split,
with 8 fixed mask draws per sample and the current EMA teacher in eval mode; for Arm S it is the
validation top-1 accuracy of its own head. *Why fixed draws:* otherwise mask-resampling noise
would dominate the plateau signal; with the draws frozen, the metric is a deterministic function
of the weights.

**The plateau rule** (prereg §10.7). With $v_e$ epoch $e$'s validation loss,

$$
\begin{aligned}
&\text{improvement at } e \iff v_e < \mathrm{best}\cdot(1 - 10^{-3}),\\
&\text{stop at the end of } e \iff e - e^* \ge p \ \wedge\ e \ge W_{\mathrm{ep}} + p,\\
&p = \max(8, \lceil \mathrm{cap}/10 \rceil).
\end{aligned}
\tag{14}
$$

The inequality is strict; on an improvement, best ← $v_e$ and $e^*$ ← $e$, and otherwise nothing
moves, so a gain below the threshold does not reset the count. best starts at epoch 1's value. The
**primary checkpoint** is the one at $e^*$, and every endpoint reads it. Arm S uses the mirror
rule on validation top-1 (an improvement iff $a_e > \mathrm{best}\cdot(1 + 10^{-3})$). *Why a
relative threshold:* JEPA loss scales differ across domains, so an absolute minimum improvement
would be a different rule in each domain. *Why the second clause:* it keeps a run training for $p$
epochs past the warmup; before the learning rate peaks, a flat loss says little.
$W_{\mathrm{ep}} = \lceil W/\mathrm{spe}\rceil$, which for an integer $e$ is the literal reading of
"the warmup epochs" even where $W/\mathrm{spe}$ is fractional.

**Table 3. Per-dataset training horizons** (caps: prereg §10.7 and amendment 1; patience: Eq.
14; sweep: §4.3.4). The earliest stop is $W_{\mathrm{ep}} + p$. Tabular $W_{\mathrm{ep}}$ is the
data-free value of $\lceil W/\mathrm{spe}\rceil$ for any steps-per-epoch above 1.

| Dataset (domain) | Epoch cap | Patience $p$ | $W_{\mathrm{ep}}$ | Earliest stop | Arm P sweep truncation | Arm S hard ceiling |
|---|---|---|---|---|---|---|
| ElectricDevices, FordA, PenDigits (TS) | 300 | 30 | 15 | 45 | 75 | 900 |
| AudioMNIST (audio) | 100 | 10 | 5 | 15 | 25 | 300 |
| SpeechCommands (audio) | 80 | 8 | 4 | 12 | 20 | 240 |
| Adult (tabular) | 399 | 40 | 20 | 60 | 100 | 1,197 |
| Helena (tabular) | 206 | 21 | 11 | 32 | 52 | 618 |
| Jannis (tabular) | 91 | 10 | 5 | 15 | 23 | 273 |
| CIFAR-100 anchor | 200 | 20 | 10 | 30 | not swept | no Arm S |

**The fixed-horizon continuation.** Seed 0 of Arm P does not stop when the plateau rule fires: it
continues to $H_{\mathrm{fix}}$ = the epoch cap, and that checkpoint is probed as a sensitivity read
(Δ_fix, §4.4.4); the primary checkpoint stays at $e^*$, and cap_S counts GPU-seconds only up to
the plateau decision. One continuation per cell keeps the read affordable.

**Divergence.** A run whose training or validation loss becomes non-finite stops at once; its
primary checkpoint is the best finite-validation checkpoint so far, or step 0, and it is probed
like any other, never re-seeded, re-tuned or dropped, so the cell keeps its seed count (a diverged
seed 0 leaves Δ_fix missing).

#### 4.3.3 Matching compute: cap_S

The research question promises "total-compute-matched" arms, so Arm S gets as much training
compute as Arm P used, measured on the same GPU (prereg §10.7):

$$
\mathrm{cap}_S = \frac13\sum_{s=0}^{2} G_{P,s}\big(e_{p,s}\big),
\tag{15}
$$

where $G_{P,s}(e)$ is Arm P seed $s$'s cumulative GPU-seconds at the end of epoch $e$ and $e_{p,s}$
is the epoch of its **primary stop decision**: for a plateau stop, the epoch at whose end the rule
fired, at least $e^* + p$ (for seed 0, the decision epoch, not the end of its continuation); for a
seed that stops at the epoch cap or diverges, that epoch. The mean stays over three seeds, and the
probe-fit term the pre-registration adds is 0, because linear probes run on the CPU. *Why $e_p$ and not $e^*$:* Arm P had
to train its $p$ patience epochs past $e^*$ to learn that $e^*$ was its best, so Arm S's budget
covers what Arm P spent to find its plateau. *Why GPU-seconds:* this laptop sleeps, which rules out
wall clock, and measured time on one GPU is what the study can hold fixed. A reader who prefers
FLOP matching can recompute it from the logged step counts (threat I1).

**What the GPU-seconds measure, and a known bias in Arm S's favour.** The pre-registration defines
the unit as accumulated CUDA-event GPU-seconds bracketing forward, backward, optimizer step and EMA
update; validation, snapshots, feature extraction and checkpoint writes fall outside. CUDA-event
timing was chosen because it is the same machinery for both arms, survives suspends by
construction, and was meant to exclude host-side stalls that differ between the arms, JEPA's mask
sampling among them (red-team ruling 20). That premise no longer holds: a later pin of the
pre-registration has Arm P draw each step's masks in the main process, and the code draws them
inside the timed step. CUDA events count the time the GPU sits idle while the host works, and Arm
P's step waits for the GPU twice before its optimizer step, so the draw barely overlaps GPU work;
Arm S has no host-side mask work. Arm P's GPU-seconds, and with them cap_S, are therefore inflated
by the time of the mask draw. A CPU micro-benchmark of the sampler against the pilot's measured
step times (an engineering measurement that reads no training outcome) bounds the draw at 4.5–7.7 %
of Arm P's step in the time-series and audio datasets and at most about 1.5 % (1.53 %, Adult b2)
in tabular, so **cap_S is
up to 8.3 % too generous to Arm S**. That bound assumes the trainer's main thread on a performance
core; on an efficiency core the share could reach about 27 %. A placement sample during one Arm P
run found the trainer's two busiest threads on performance cores in all 30 samples, so the
performance-core bound is the realistic one and the efficiency-core figure a stated upper bound.

*Which way it pushes.* Extra compute can only add later candidate checkpoints for Arm S, so the
bias favours Arm S and in expectation lowers Δ = P − S, whatever Δ's sign: in a cell where a
final's checkpoint moves, the primary Δ understates Arm P's advantage, or overstates its deficit.
Where only an LR-sweep point's checkpoint moves, the bias can act only through the learning-rate
choice, and its direction in that cell is not established. Its size differs across cells,
so it can also touch H1's within-domain ranks. It needs no GPU to check, because cap_S is read
only by Arm S's stop test and a smaller cap only stops the same trajectory earlier. Exploratory
analysis E5, declared before any final result (`exploratory-plan.md` §6b), therefore re-applies
the frozen stop rule exactly to the training log of every Arm S run, finals and LR-sweep points,
after P6, with cap_S reduced by each cell's measured mask share under both readings (E5-P, the
realistic one, and E5-E, the upper bound). It reports per domain how many Arm S runs would change
their stop epoch or primary checkpoint. For each affected cell (one in which the reading moves an
Arm S primary checkpoint, of a final or of an LR-sweep point) in which a final's checkpoint moves,
it reports, as a labelled proxy with no probe re-run, Arm S's validation top-1 at the checkpoint it
would have selected had it stopped at the earlier epoch, beside the same at the recorded primary,
both from `train_log.csv`. It reports no Δ: a moved checkpoint was never kept, and re-creating it
would mean re-training. The proxy is evidence on the bias's direction and rough size, on
validation data, not a measured change in the test-set Δ. Exploratory analysis E5 never changes a verdict and never replaces the primary Δ.
The other host work inside the bracket, two synchronisations and the input copy, is shared by
both arms.

**How Arm S stops.** The compute cap is checked at epoch boundaries. Arm S stops at the boundary
whose cumulative GPU-seconds is nearest cap_S, predicted from the running mean epoch time: at the
end of epoch $e$ it stops iff $G_S(e) + G_S(e)/(2e) \ge \mathrm{cap}_S$, that is, iff cap_S lies
closer to this boundary than to the next. The run stops at the first of three events: its own
plateau (the mirror rule), the compute cap, or a hard ceiling of 3 × the Arm P epoch cap (Table 3),
a guard against runaway that should never bind. When two fire at the same boundary the priority is
plateau > compute cap > hard ceiling, and the reason is logged. Past the Arm P cap, Arm S's learning
rate holds at $\eta_{\min}$.

**How the stop rules fired, as run** (an engineering record from the phase gates: stop epochs and
stop reasons only, no probe and no benefit). The floor $W_{\mathrm{ep}} + p$ of Eq. 14 turned out
to be no corner case. When the best validation epoch $e^*$ falls no later than the warmup's last
epoch ($e^* \le W_{\mathrm{ep}}$), $e^* + p$ comes no later than the floor, so the rule fires
exactly at the floor. The primary checkpoint is then read at or before the learning rate's peak.

- *SpeechCommands (P4), Arm P.* $e^*$ fell at epochs 2–5, against a 4-epoch warmup: the earliest
  of P2–P4. All nine primaries were plateau stops. In `sc35__b1` the three seeds stopped at epochs
  12, 13 and 12: the floor, or one epoch past it where $e^* = 5$. The rule was re-traced there by
  hand and had run as written; the specification allows $e^*$ inside the warmup (Entry 17).
- *Tabular (P5), Arm P.* In all 27 finals $e^*$ fell inside the warmup, so every plateau fired at
  its floor: Adult 60, Helena 32, Jannis 15 (Table 3). Seed 0 then continued to $H_{\mathrm{fix}}$
  (Entry 19).
- *Tabular (P5), Arm S.* Of the 45 finals, 37 stopped on their own plateau: Adult at its floor of
  60, Helena at epochs 32–40 and Jannis at 17–23. The other 8 stopped at the compute cap:
  Helena B1 seeds 0–3 and Jannis B1 seeds 0, 1, 3 and 4. In those two cells the GPU's clock set
  how many epochs the cap bought, which threat I1 records (Entries 18, 19).

In every case the rules ran as written, and nothing changed (prereg §10.7). An early primary is
the case the fixed-horizon read Δ_fix exists for (§4.4.4; threats I2, I3).

**The budget-censored flag.** A cell in which every Arm S seed hits the cap is flagged as
budget-censored: its Arm S stopped because the budget ran out, not because it plateaued, so its
Δ may be higher, more favourable to Arm P, than against a fully trained Arm S. The pre-registration names the compute cap
and does not say whether the hard ceiling also counts as "the cap", so the flag counts
compute-cap stops only, and the wider reading, which also counts the hard ceiling, is reported
beside it as a disclosure. The flag needs every one of the five Arm S seeds' stops: one seed that
stopped otherwise clears it, and a cell in which a seed left no rows and every other seed hit the
cap is reported as undetermined. Neither reading enters a verdict.

#### 4.3.4 The equal-tuning-budget learning-rate sweep

One hyperparameter is tuned, the base learning rate, and it is tuned the same way for both arms
(prereg §10.7).

- **The grid.** Two points, base LR ∈ {3e-4, 1e-3}, for every cell and both arms. The
  pre-registration allows three, {3e-4, 1e-3, 3e-3}, and gate 3 cut to two by its sweep rule
  (§4.1.1).
- **Who.** Each arm × cell is swept independently, on **seed 0 only**, with seed 0's
  initialisation, data-order and mask streams.
- **How far.** Arm P trains each point on the full-cap schedule of Eq. 13 with the plateau rule off,
  and is read at epoch $\lceil \mathrm{cap}/4\rceil$ (Table 3). Arm S is read at the first epoch
  boundary whose cumulative GPU-seconds reach cap_S/4, so its sweep runs after Arm P's finals.
- **Selection** (the investigator's decision before the freeze). Arm P picks the point with the highest
  validation linear-probe top-1 at its truncation checkpoint (online encoder; the endpoint probe of
  §4.4.2 with its own three-LR grid, on probe seed 0 only). Arm S picks by the validation top-1 of
  its own head. Ties go to the lower LR. A point with a non-finite loss is ineligible, and if every
  point diverges the lowest LR is used and logged.
- **Reuse and accounting.** The winning LR is used by every seed of that arm in that cell. A sweep
  run is never reused as a final run's prefix, is excluded from cap_S, and is counted against the
  project budget.

*Why select Arm P by a probe and not by its JEPA loss:* a collapsed encoder can reach a low JEPA
loss, so selecting by loss could pick a collapsed run in exactly the cells where $\mu$ predicts
collapse. The plateau rule still reads the loss. The selection metric is the same kind of number
for both arms, validation accuracy of a linear read-out. *What "parity" means:* each arm gets the
same number of sweep runs, each read at a quarter of its own horizon (the epoch cap for Arm P,
cap_S for Arm S). The pre-registration calls this parity "by construction"; it is parity in runs
and rule, not in tuning GPU-seconds, since a cell whose Arm P plateaus early has a small cap_S and
short Arm S sweep runs.

**Order and records.** Within a cell the runs go in the order of the figure. The two values that
exist only mid-grid, each final's winning LR and each Arm S run's cap_S, are written to a hashed
derived layer that the launch preflight checks before the run trains (§4.7.6).

```mermaid
flowchart LR
    accTitle: The order of runs inside one grid cell
    accDescr: Arm P sweep, three Arm P finals, cap_S from their GPU-seconds, Arm S sweep, five Arm S finals; seed 0 of Arm P also continues to the epoch cap, and Arm R reuses the Arm P encoders at step 0.

    PS["Arm P sweep<br/>seed 0, LR 3e-4 and 1e-3<br/>read at epoch ceil(cap/4)"] --> PW["winning LR<br/>(derived layer)"]
    PW --> PF["Arm P finals, seeds 0-2<br/>plateau rule<br/>primary = e*"]
    PF --> CAP["cap_S = mean GPU-s<br/>at the 3 stop decisions<br/>(derived layer)"]
    CAP --> SS["Arm S sweep<br/>seed 0, same 2 LRs<br/>read at cap_S/4"]
    SS --> SW["winning LR<br/>(derived layer)"]
    SW --> SF["Arm S finals, seeds 0-4<br/>stop: plateau, cap_S<br/>or 3 x Arm P cap"]
    PF -.->|"seed 0 only"| HF["continue to H_fix = cap<br/>(sensitivity read, Δ_fix)"]
    PF -.->|"same init stream"| AR["Arm R: the 3 step-0 encoders<br/>(never trained)"]
```

### 4.4 Endpoints

#### 4.4.1 One layer, one encoder

Every endpoint and every mediator reads the encoder's **terminal feature map**: the output of the
final encoder block after the encoder's final normalisation, **mean-pooled** over tokens or
positions (prereg §10.1); for B1 and B3 the mean over tokens, for B2 the global average pool. The
attentive probe reads the same layer without pooling. There is no layer or pooling search, in any
arm. Arm P is read through its **online** encoder (the investigator's decision before the freeze); the EMA teacher only supplies the
training targets and the validation loss. Features are extracted once per retained checkpoint, in
eval mode and float32, and cached. *Why fix the layer:* the quantity under study is a contrast
between two arms at the same layer, so a layer suboptimal for both largely cancels, while a layer
chosen per arm or cell would be one more choice made after seeing data. *Why the online encoder:* the mediators read it too, so the chain
from $\lvert U\rvert$ through the realised rank to the benefit stays a statement about one network.

#### 4.4.2 The primary endpoint: a frozen linear probe

The probe is `BatchNorm1d(d, affine=False)` followed by `Linear(d, C)`, with no hidden layer and no
dropout (prereg §10.2). It fits on the train split minus the validation holdout, picks its learning
rate on validation, and touches test once.

- **Optimisation.** AdamW with weight decay 0, a per-step cosine decay to 0 with no warmup, 100
  epochs, batch 1024, `drop_last=False`, and a reshuffle every epoch from the probe seed's
  generator. BatchNorm runs in train mode while fitting and in eval mode at validation and test
  (running statistics, momentum 0.1).
- **Learning rate.** The grid is {3e-4, 1e-3, 3e-3}, chosen independently per (cell, arm, training
  seed): the LR with the highest mean, over the three probe seeds, of validation top-1 at epoch
  100, ties to the smaller LR. Gate 3's cut of the *pretraining* sweep never touches this grid.
- **Seeds and endpoint.** Three probe seeds per training run, each setting the probe's
  initialisation and data order. The run's endpoint is the mean over its three probe seeds of test
  top-1 at the chosen LR.
- **Device.** Linear probes and kNN run on the CPU in float32, with a thread count fixed at gate 3
  and recorded. *Why:* floating-point results differ by device, and CPU probes cost no GPU time.
- **Count.** 9 fits (3 LRs × 3 probe seeds) on each of 296 probed checkpoints, **2,664 linear
  fits** in all (§4.7.4 gives the breakdown).

*Why a frozen linear probe:* it measures what the representation already contains, not how far
the network can still move during fine-tuning (threat C2). *Why a small grid and not one LR:* one
global probe LR could suit one arm better than the other; a small grid chosen on validation by a
rule applied identically to every run removes that lever without becoming a search. *Why one LR
per run, shared by its probe seeds:* no seed can pick a lucky LR for itself.

#### 4.4.3 What "benefit" means in one cell

A cell's benefit compares 3 Arm P runs with 5 Arm S runs, each read by 3 probe seeds at its chosen
LR (prereg §10.4). With $\mathrm{acc}(r)$ run $r$'s test top-1 averaged over its probe seeds, in
percentage points,

$$
\Delta = \frac13\sum_{r\in P}\mathrm{acc}(r) - \frac15\sum_{r\in S}\mathrm{acc}(r),
\qquad
d = \frac{\Delta}{s_{\mathrm{pooled}}},
\qquad
s_{\mathrm{pooled}} = \sqrt{\frac{2\,s_P^2 + 4\,s_S^2}{6}},
\tag{16}
$$

with $s_P$ and $s_S$ the standard deviations ($n-1$ denominator) of the per-run accuracies within
each arm. No seed is ever dropped. A Hedges-corrected $J\cdot d$ (exact gamma form at $m = 6$
degrees of freedom, $J = 0.8686$) is reported as a sensitivity column. *Why $d$ and not Δ:* H1, H4
and H5 rank cells by $d$, which puts each cell's benefit in units of its own seed noise, so a cell
whose large Δ is mostly noise does not outrank a smaller, cleaner one.

**Intervals.** A two-stage cluster bootstrap (B = 10,000) resamples training seeds within each
arm, then each resampled run's probe seeds, giving percentile 95 % CIs for Δ and $d$ in every cell.
These intervals describe the cell; they do not decide its sign.

**The sign call** (the investigator's decision before the freeze). A cell is **sign-resolvable** iff its 95 % hybrid interval for Δ
excludes 0 strictly:

$$
\hat\Delta \pm t_{0.975,\,\nu}\cdot \mathrm{SE},
\qquad
\mathrm{SE}^2 = \tfrac{3}{2}\,\mathrm{Var}^*\big(\bar P^*\big) + \tfrac{5}{4}\,\mathrm{Var}^*\big(\bar S^*\big),
\qquad
\nu = \frac{\big(s_P^2/3 + s_S^2/5\big)^2}{(s_P^2/3)^2/2 + (s_S^2/5)^2/4},
\tag{17}
$$

where $\mathrm{Var}^*$ is the variance over bootstrap replicates of each arm's mean, 3/2 and 5/4
are $n/(n-1)$, and $\nu$ is the Welch–Satterthwaite degrees of freedom on the per-run means. The SE,
$\nu$ and both bounds are exported per cell, so anyone can re-check a call. *Why not the percentile
interval:* with 3 and 5 runs a percentile bootstrap treats the observed runs as the whole
population and uses normal tails where a $t$ with about 4 degrees of freedom is honest; in the
closure register's simulation it called a true-zero cell resolvable 13.5–15.9 % of the time against
a nominal 5 %, the hybrid 2.9–4.5 %. *What it costs:* at a per-run SD of 1.5 points, only about half
of the cells with a true 3-point benefit resolve.

**Incomplete cells and broken features.** A cell without a complete seed set at analysis time is
*not resolvable* and stays in H2's denominator; every rank statistic drops it and reports it as
"incomplete", with its partial Δ and $d$. A checkpoint whose cached features contain a non-finite
value predicts the train-majority class in every probe, so its accuracy is that class's share of
test; it keeps its seed, where a NaN would make the cell unresolvable.

#### 4.4.4 The sensitivity read: Δ_fix

$\Delta_{\mathrm{fix}}$ = (Arm P seed 0 at $H_{\mathrm{fix}}$) − (the mean of the 5 Arm S
primaries), with the $H_{\mathrm{fix}}$ checkpoint probed by the protocol of §4.4.2. It is a point
estimate with no seed CI, because it rests on one Arm P run, and it is reported missing when seed 0
diverged or when the budget ladder drops the continuation (§4.7.1). *Why it exists:* the primary
checkpoint is picked by a pretext signal and read before annealing (threats I2, I3). Δ_fix shows
how far a fully annealed read of the same seed moves the P side of the comparison; it cannot move
the S side, because Arm S has no continuation.

#### 4.4.5 Secondary endpoints and audits

None of these enters a confirmatory verdict (prereg §10.3).

- **kNN.** Cosine similarity on L2-normalised features, gallery = train minus validation, queries =
  test, $k \in \{10, 20, 200\}$, votes weighted by $\exp(s/\tau)$ with $\tau = 0.07$, ties to the
  smallest class index. It gives a per-cell $d_{\mathrm{kNN},k}$ by Eq. 16, and the
  pre-registration reports it by "ranks only", through "the within-domain Spearman of a kNN-based
  benefit column".
- **The attentive-probe delta.** On Arm P's seed-0 primary checkpoint of each grid cell, a small
  attentive probe (four learned queries, 4 heads, then BatchNorm and a linear head; §4.4.2's recipe,
  on the GPU) gives the domain mean of (attentive − linear) test accuracy, with its parameter
  count. *Context only:* it shows how much a linear read leaves on the table for Arm P, and never enters H1–H5.
- **The Arm R floor.** The per-cell mean of $\mathrm{acc}(r)$ over the three Arm R encoders.
- **The retrieval-vs-chance audit.** On the primary checkpoint of every Arm P run and of the
  anchor, the cell's 2,048-sample mediator-probe set is embedded twice, under two masks from the
  cell's own distribution. Each view-1 embedding ranks every view-2 embedding by cosine, and the
  mean reciprocal rank of the true partner is compared with 1,000 random permutations. A run is
  flagged degenerate iff its MRR lies strictly below the null's 99.9th percentile; a cell is flagged
  iff at least 1 of its 3 runs is, and the number of flagged runs is reported. A flagged cell is
  **never excluded**. *Why:* a collapsed representation is what a low $\lvert U\rvert$ predicts, so
  excluding it would cut off the prediction's own range; the flag is for interpretation only.

### 4.5 Mediators

The mediators follow each Arm P run's representation through training, so that H4 can ask whether
$\lvert U\rvert$ predicts benefit *through* the early dynamics the theory describes (prereg §10.5).

#### 4.5.1 Snapshot cadence

A fixed **mediator-probe set** of 2,048 train samples, drawn once with hashed indices, is embedded
by the online encoder in eval mode, at the terminal layer, mean-pooled, in float32: at step 0;
every quarter epoch for epochs 1–5 (snapshot $k = 1, \dots, 20$ at step
$\mathrm{round\_half\_up}(k\cdot\mathrm{spe}/4)$); at every 5th epoch boundary after that; and at
the primary checkpoint and the final step, on an x-axis of step/spe in epochs (§4.7.4). Every snapshot logs the full singular-value vectors (float64, CPU) of both the
uncentred and the centred embedding matrix, appended to the run's log and never recomputed. *Why
full spectra:* any aggregate, including one nobody has thought of yet, can then be recomputed
without retraining.

#### 4.5.2 Effective rank (RankMe)

RankMe [arXiv:2210.02885, `garrido2022rankme`] is

$$
\mathrm{RankMe} = \exp\Big(-\sum_i p_i \log p_i\Big),
\qquad
p_i = \frac{s_i}{\sum_j s_j},
\tag{18}
$$

over all $\min(2048, d)$ singular values of the $2048 \times d$ embedding matrix, with
$0\cdot\log 0 = 0$, no ε and no normalisation by $d$. Both versions are logged, and the trajectory
summaries use the **centred** one: centring removes the rank-one term of the feature mean, which
would otherwise dominate the top singular value (control C2 is centred for the same reason). No
analysis treats a higher rank as better per se.

#### 4.5.3 The early-rank slope and the one-epoch diagnostic

**The early-rank slope**, H4's trajectory summary, is the least-squares slope of centred RankMe
against step/spe over every snapshot in epochs 0–5 (21 points: step 0 and the 20 quarter-epoch
snapshots). **The one-epoch diagnostic, control C6**, is the same slope over epochs 0–1 (5 points,
at 0, ¼, ½, ¾ and 1). Each is computed per run, and its per-cell value is the mean over the cell's
three Arm P seeds. Inside every bootstrap replicate both are recomputed from the **same** resampled
Arm P seeds as $d$, so a pairing that holds on the full data also holds in each replicate. Because
an early $e^*$ can sit inside the epoch-0–5 window, the slope and control C6 can correlate with $d$
partly through where the primary checkpoint falls, not only through what pretraining banks (threat
I2); a sensitivity analysis that recomputes them against Δ_fix is pre-declared as exploratory
analysis E2 and is never promoted.

#### 4.5.4 The realised unstable-mode count

This count is meant as the in-training counterpart of the predicted $\lvert U\rvert$, although it
counts directions of the representation rather than (data mode, predictor mode) pairs. It is the
number of directions whose scale grew during early training,

$$
\#\{\, i : s_i(t) > \kappa\, s_i(0) \,\},
\tag{19}
$$

on the centred spectrum, with $i$ indexing the descending-sorted singular values at both times. The
primary setting is $\kappa = 1$ at $t$ = the end of epoch 5; the inequality is strict, and the
per-cell value is the mean over the three seeds, a float. The pre-listed secondaries, $\kappa = 2$
and $t$ = epoch 2, are **reported and never promoted**. No hypothesis reads the count: H4's L1 uses
the slope.

#### 4.5.5 Where the mediators enter

- **H4.** L1 = within-domain Spearman($\lvert U\rvert$, early-rank slope): the theory's own
  validated claim transported to new data, and so the link expected to be easiest. L2 =
  within-domain Spearman(early-rank slope, $d$). L3 is H1. The mediation inequality uses the
  early-rank slope (Table 4).
- **H5's control C6.** $\lvert U\rvert$ must beat the one-epoch diagnostic, a statistic that needs
  one epoch of training but no theory.

### 4.6 Statistical plan

#### 4.6.1 What every test shares

**Cells and weights.** No tabular slot was dropped at gate 3, so every pooled estimate weights the
time-series, audio and tabular cells 9/6/9, counting only the complete cells used (prereg §10.6).

**Spearman.** Spearman's ρ is the Pearson correlation of average ranks, ties averaged, never the
$1 - 6\sum d^2$ shortcut, which is wrong under ties. $\lvert U\rvert$ and $f$ are read from
`prereg/predictions-v1.csv` as filed. *Why ranks:* the theory predicts an ordering, and benefits
from different datasets need not share a scale. *Why within a domain:* a correlation across domains
could be carried by differences between domains that have nothing to do with ranking inside any of
them. The pooled within-domain estimator is

$$
\rho_{\mathrm{pooled}} = \frac{9\,\rho_{\mathrm{TS}} + 6\,\rho_{\mathrm{AU}} + 9\,\rho_{\mathrm{TAB}}}{24},
\tag{20}
$$

and a domain whose Spearman is undefined, because $d$ or the predictor is constant over its cells,
leaves the sum, with the weights renormalised over the defined domains.

**Bootstrap mechanics.** Each analysis draws from its own frozen random stream, keyed by an
analysis id fixed at the freeze, so scoring code written later could not choose a convenient
stream; §4.7.4 pins the ids, the order of draws and the percentile rule. Replicates number
B = 10,000, except B = 2,000 for H3. Between-cell inference resamples **datasets** within a domain
as clusters, because a dataset's three backbone cells share data and are not independent; inside
each drawn dataset the training seeds of each arm are resampled, then the probe seeds of each
resampled run. H3 draws no datasets, because its inference is conditional on the grid's datasets.
No test example is resampled, so every CI is conditional on the fixed test sets: the estimand is
"benefit on these pinned test sets".

**Ties and Monte Carlo error.** Every decisive comparison of a statistic with a frozen threshold
treats $|x - \theta| \le 10^{-9}$ as a tie, which the pre-registration's own inequality then settles
(≥ and ≤ include a tie, > and < exclude it). Beside every decisive bound the scorecard reports the
order-statistic band of the replicates around it (sorted ranks 219–281 at the 2.5th percentile and
941–1059 at the 10th, for B = 10,000), and flags the bound **MC-fragile** when the threshold falls
inside its band; the flag is report-only and changes no verdict.

#### 4.6.2 Two summaries of μ, named apart

H1 ranks cells by $\lvert U\rvert$ and H2 thresholds $f$ at the filed $\theta^*_{\mathrm{dom}}$;
within a domain the two can order cells quite differently (§4.2.6), so a split verdict can reflect
the choice of summary rather than the theory (exploratory analysis E4). H3 uses neither. H3b
compares the fitted backbone order with $T_b$'s, B2 > B3 > B1, which is not the order in which
$\lvert U\rvert$ ranks the backbones within a dataset, B1 < B2 < B3; H3 touches $\lvert U\rvert$
only through H1's verdict, in its falsification clause.

#### 4.6.3 The decision rules

Table 4 states every verdict-bearing rule. "Point" is the full-data estimate and "lower" a CI's
lower bound; rules are checked on the full data, and the bootstrap supplies only the intervals.
§4.8.3 gives each row's pre-registration section, lines and code.

**Table 4. The statistical plan.** ρ is Spearman's ρ; CIs are 95 % percentile unless stated.

| Test (role) | Statistic and interval | Pass | Falsified | Otherwise |
|---|---|---|---|---|
| **H1** (confirmatory) | $\rho_{\mathrm{dom}} = \rho(\lvert U\rvert, d)$ per domain over complete cells; $\rho_{\mathrm{pooled}}$ (Eq. 20); nested cluster bootstrap, B = 10,000. Leave-one-dataset-out ranges reported, never decisive | $\rho_{\mathrm{dom}} \ge 0.5$ in ≥ 2 of 3 domains **and** point $\rho_{\mathrm{pooled}} > 0$ **and** lower > 0 | lower ≤ 0, **or** $\rho_{\mathrm{dom}} \le 0$ in ≥ 2 of 3 domains | **not supported**. An undefined $\rho_{\mathrm{dom}}$ meets neither "2 of 3" clause; with no defined domain, not supported |
| **H2** (confirmatory) | balanced accuracy BA = ½(TPR + TNR) per domain over sign-resolvable cells (Eq. 17); predicted positive iff $f \ge \theta^*_{\mathrm{dom}}$, true positive iff $\hat\Delta > 0$; CI from a bootstrap stratified by true class | every **scored** domain has **point** BA ≥ 0.75; no CI condition | BA lower ≤ 0.5 in ≥ 2 scored domains | in order, first match reported: (1) **underpowered** if < 12 of the 24 cells resolve or < 2 domains are scored; (2) falsified; (3) pass; (4) **not supported**. Scored = not excluded, ≥ 6 resolvable cells; excluded by the edge rule, then the one-sided rule (§4.2.6) |
| **H3** (secondary) | (a) random-effects decomposition of $d$ over backbone × dataset (Eq. 21); main share $(\sigma^2_B + \sigma^2_D)/(\sigma^2_B + \sigma^2_D + \sigma^2_{BC})$; CIs B = 2,000, seeds only. (b) per domain, the order of the fitted backbone effects against $T_b$'s; an exact tie is a mismatch | (a) point main share ≥ 0.60 **and** (b) matches in ≥ 2 of 3 domains | $\sigma^2_{BC} > \sigma^2_B + \sigma^2_D$ (interaction-dominated), **or** (b) mismatches in ≥ 2 domains **and** H1 passes | **not estimable** iff every component ≤ 0 and (b) does not falsify (§4.6.4); else **not supported**. (b) undefined where a backbone has no usable cell |
| **H4** (secondary, localizing) | per domain L1 = $\rho(\lvert U\rvert, \text{slope})$, L2 = $\rho(\text{slope}, d)$, one nested bootstrap with slope and $d$ sharing resampled P seeds; mediation on points: $\lvert\rho(\text{slope}, d)\rvert \ge \lvert\rho(\lvert U\rvert, d)\rvert - 0.1$ | L1 **holds** in all 3 domains **and** mediation holds or is uninformative in every domain. A link fails iff point < 0.4 or lower ≤ 0 (checked first), holds iff point ≥ 0.7, else indeterminate | per domain, not global: L1 fails, **scoping null** (H4's label; the paper reads it as "the theory does not transport there" only under tree row 1, which needs anchor OK); L1 holds and L2 fails, **mechanism null** | summary: pass, else scoping null if any domain has one, else mechanism null, else **not supported**; per-domain calls always reported. Mediation uninformative where $\lvert\rho(\lvert U\rvert, d)\rvert < 0.1$. "$\lvert U\rvert$ consistently beats the trajectory" (mediation fails in every informative domain, with ≥ 2 informative) is flagged exploratory. Undefined ρ: as H1 |
| **Anchor OK** (qualifier of tree row 1) | per anchor cell, CI of the mean early-rank slope over its 3 Arm P seeds, B = 10,000 | every anchor cell in the study has lower > 0 (B1 alone if the budget ladder drops B3). With 3 seeds the lowest seed is drawn three times in 1/27 of replicates, more than 2.5 %, so the lower bound is that seed's slope and OK amounts to all three slopes positive (data-free) | not OK otherwise | rows with missing slopes: not evaluable, and tree row 1 does not hold |
| **H5** (secondary) | for each control $c \in$ {C1, …, C6}, $\Delta\rho_c$ (Eq. 22); paired cluster bootstrap, $\lvert U\rvert$ and all controls sharing every replicate, control C6 from the same resampled P seeds as $d$; one-sided 90 % lower bound | every control has point $\Delta\rho_c \ge 0.10$ **and** bound > 0 | some control has bound ≤ 0 | **not supported**. Audio leaves the comparison with control C4 on both sides, $(9\rho_{\mathrm{TS}} + 9\rho_{\mathrm{TAB}})/18$ (§4.2.8); a replicate with no defined domain is discarded and counted; a control with no defined domain makes H5 unable to pass; control C3 enters by its slope $m$ |
| **Global gate** (secondary, demoted) | $\rho(\lvert U\rvert, d)$ over every complete grid cell; disattenuated $\rho/\sqrt{\hat R}$, $\hat R = 2\bar r/(1 + \bar r)$ from 30 fixed seed splits (1P+3S against 2P+2S); no draws | point ≥ 0.7 | never falsifies H1 | $\hat R \le 0$: not estimable; $\lvert\rho_{\mathrm{dis}}\rvert > 1$ reported and flagged |
| **`frac_unstable_eq`** (exploratory) | ρ with $d$ per domain and pooled 9/6/9, with CIs | — | — | no threshold, no verdict, never promoted |
| **Budget-censored flag** (disclosure) | per cell: did every Arm S seed stop at the compute cap? | — | — | disclosure only (§4.3.3) |
| **Decision tree** (framing) | the verdict fields above | every row that holds is reported, in order: **1** some domain's L1 fails and anchor OK; **2** some domain is a mechanism null; **3** H1, H2 and H5 pass; **4** H1 and H2 pass, H5 does not, naming the deciding controls; **5** H1 and H2 do not both pass ("mixed"); **6** H3 interaction-dominated | — | rows are not exclusive (below) |

The H3 decomposition models $d_{bc} = m + \alpha_b + \beta_c + \gamma_{bc} + \varepsilon_{bc}$, with
mean squares $MS_B$, $MS_D$ and $MS_{BC}$ over $n_B$ backbones and $n_D$ datasets:

$$
\begin{aligned}
\sigma^2_B &= \frac{MS_B - MS_{BC}}{n_D},\qquad
\sigma^2_D = \frac{MS_D - MS_{BC}}{n_B},\\
\sigma^2_{BC} &= MS_{BC} - \bar v,\qquad
\bar v = \operatorname{mean}_{\text{cells}} \frac{\mathrm{Var}^*(\Delta^*)}{s^2_{\mathrm{pooled}}}.
\end{aligned}
\tag{21}
$$

A negative component is set to 0 and reported; $\bar v$, the known seed-noise stratum on the $d$
scale, is held at its full-data value inside the replicates; a missing cell switches the mean
squares to Henderson's method III. H5's statistic is

$$
\Delta\rho_c = \rho_{\mathrm{pooled}}(\lvert U\rvert) - \big|\rho_{\mathrm{pooled}}(c)\big|.
\tag{22}
$$

**Reading the table.**

- **H2 passes on a point threshold.** It asks nothing of the CI, while falsification needs two
  scored domains whose CI lower bound is at most 0.5. With 6 to 9 cells and unbalanced classes BA is
  coarse, and one scored domain can meet the pass threshold while its CI includes 0.5. A data-free
  example: six resolvable cells, four positive and two negative, where the prediction gets two of
  the positives and both negatives right. The point BA is (2/4 + 2/2)/2 = 0.75, which passes. The
  stratified bootstrap resamples the two correct negatives, so TNR is 1 in every replicate, and it
  draws all four positives from the two missed ones in 1/16 of replicates, more than 2.5 %, so the
  lower bound is 0.5. That domain counts toward falsification, but falsification needs two, so H2
  can still pass. Every BA is reported with its class counts and its CI. H3(a)'s 0.60 is likewise
  a point threshold.
- **Why H2 checks "underpowered" first.** Read literally, a domain with two resolvable cells would
  count as scored, and a null study could then pass 5–25 % of the time. With the six-cell minimum,
  the two-domain minimum and the fixed order, the closure register's simulation puts a false pass
  at ≤ 2 %. The price is that H2 will often be reported as underpowered.
- **Why H5 uses $\lvert\rho_c\rvert$ and a margin.** A practitioner can flip a control's sign for
  free, so a strongly inverse control is a threat, not a weak predictor. The 0.10 margin and the
  one-sided 90 % bound ask $\lvert U\rvert$ to beat each control clearly, not merely tie it. §4.2.8
  states what a pass against controls C4 and C5 cannot show.
- **The global gate is demoted.** Across domains, ρ can be carried by differences between domains,
  so it is reported beside its noise-ceiling correction ($\hat R$, the split-half reliability of $d$
  over seeds) and never falsifies H1.
- **The tree is flat.** Each row reads its verdict fields directly, and rows can co-occur: row 3
  does not read L1 or L2, so it can hold together with row 1 or row 2. Row 4 fires for any H5 that
  does not pass, falsified or not supported, and its label names the control or controls that
  decided H5; the paper uses the one-epoch reframe only when control C6 is among them, and then
  states it in H5's own terms, with Δρ̂ and its bound, rather than in the label's word "ties"
  (§5.6). The abstract claims a positive result only
  if H1 and H2 both pass.

#### 4.6.4 Where amendment 1 reads the prereg-v1 text differently

Two frozen readings of amendment 1 resolve verdicts that the prereg-v1 text leaves ambiguous, in a
way that departs from a literal reading of that text. We disclose both as readings.

- **H3.** Prereg-v1 says "if all three components are ≤ 0, H3 is 'not estimable'", with no
  exception. Amendment 1 checks falsification first: H3 is not estimable only when every component
  is ≤ 0 **and** (b) does not falsify. The interaction clause cannot fire on all-zero components, so
  the readings differ in one case only: every component is zero, (b) mismatches in two domains, and
  H1 passes. Amendment 1 then reports *falsified*, where prereg-v1 would report *not estimable*.
- **H4.** Prereg-v1 lists "L1 holds and L2 fails" among H4's falsifiers but defines no overall pass.
  Amendment 1 defines one: L1 holds in all three domains and mediation holds or is uninformative in
  every domain. That definition **does not read L2**, so H4 can pass while one domain is a
  mechanism-level null; tree row 2 then also holds, and the paper reports both.

Both readings were frozen at gate 3, when only the pilot's measurements existed: before any grid
run, and so before any benefit.

#### 4.6.5 Multiplicity, power and what is exploratory

The confirmatory family is exactly {H1, H2}, and both are stated pass or fail in the abstract.
Decisions are threshold-based, so no alpha is spent; the protection is the freeze plus fixed
decision rules. Anything the evaluation specification does not enumerate is exploratory and
labelled so (prereg §10.6). The planning simulations, which are not results, set the expectations:
H1's power at a per-run SD of 1.5 points is 0.44 at a true within-domain ρ of about 0.6, 0.80–0.93
at 0.66–0.81, and at least 0.995 above 0.86, so H1 is weak below about 0.6; and H2 is most likely
declared underpowered unless benefits reach about 3 points or more in most cells of at least two
domains. The analyses that r2 asked for and that the pre-registration does not enumerate, and the
compute-matching check of §4.3.3, are declared before any final result as exploratory analyses
E1–E5 (`exploratory-plan.md`) and are never promoted to confirmatory status.

### 4.7 Provenance, freeze and deviations (appendix material)

This subsection holds what was moved out of the main text: the full gate-3 rules and the details
of the pool and recipes, the re-implementation checks, the μ pipeline's details and structural
facts, determinism, the deviation list and the freeze mechanics. Nothing in it changes a rule
stated in §3–§4.6. Project-internal anchors stay inline here, because this is where provenance
belongs. The paper typesets it in Appendix A, after the pre-registration protocol it documents.

#### 4.7.1 The grid, the pool and the recipes in detail

**The gate-3 rules.** Rules fixed at the freeze could change the grid at gate 3. They read pilot
timing (and, for the tabular feasibility test, measured memory) only, never an outcome (prereg
§12.2; 05 G3). A swap rule replaces a primary by the next pre-listed alternate of its domain in two
cases only: a download or parse failure, or a tabular primary that is *infeasible*, meaning that
the budget test below fails even in the cheapest grid that could contain it, or that its
time-capped epoch count is below 50. A degradation rule then walks nine combinations in a
pre-registered order and takes the first that passes a two-threshold budget test: (i) the projected
training matrix at or below 180 GPU-h **and** (ii) the all-in projection, which adds the
learning-rate sweeps and the seed-0 fixed-horizon continuations, at or below 240 GPU-h. Level 0 is
the plan as written: three tabular slots and a three-point sweep {3e-4, 1e-3, 3e-3}. Level 1 drops
the tabular slot with the highest projected cost, which shrinks the grid to 7 datasets and 21
cells, with 6 tabular cells. Level 2 is Level 1 with the two-point sweep {3e-4, 1e-3}. Within each
level SpeechCommands is tried in full (variant A, SC-A) and then subsampled (B, a stratified 50 %
of its train split, then C, 25 %), because subsampling keeps every cell while dropping a slot loses
three. Independently of the level, if the measured three-point sweep estimate for the full grid
exceeds 25 GPU-h, the two-point sweep applies at every level (pr:2322–2325). That estimate is
computed once, for the full grid, because each combination has a different sweep cost and a
per-combination comparison could give different answers. If no combination passes, the
pilot-budget trigger fires, and the switch to the fallback question is the investigator's ruling,
never automatic. The thresholds of every hypothesis are unchanged by any of these rules (confirmed
by the investigator): H2's "fewer than 12 sign-resolvable cells means underpowered" stays an
absolute 12 after any drop, although H2's second underpowered condition, at least 2 scored domains
(§4.2.6), can be triggered by a gate-3 change.

**What gate 3 recorded.** L0-A passed with 48.6 h and 86.1 h of headroom against the two tests,
with full SpeechCommands (all 84,843 training clips); the sweep estimate was 32.4 GPU-h (am1:16),
hence the two-point sweep (am1:8); no tabular slot was dropped (am1:9) and no domain was one-sided
(am1:12) (amendment 1; ledger Entries 10 and 12). The tabular epoch caps come from a time-cap rule,
floor(1.6 GPU-h ÷ the dataset's projected epoch time averaged over the three families): 399 epochs
for Adult, 206 for Helena and 91 for Jannis (am1:11). The other caps are fixed: 300 epochs for time
series, 100 for AudioMNIST, 80 for SpeechCommands and 200 for the anchor (prereg §10.7). After gate
3, re-tokenizing or re-subsampling SpeechCommands is prohibited (prereg §11).

**The later budget ladder.** After gate 3 the grid can still shrink, but only by a second, smaller
ladder that a later phase gate applies when it projects the study above 240 GPU-h (05 §5.6, frozen
at gate 3; prereg §12.2). Its steps, in order, are to drop the anchor's B3 cell, drop the
attentive-probe deltas (ladder item 2), drop seed 0's fixed-horizon re-reads (item 3), and skip the
held-out confirmation (item 4). That confirmation is optional in 05; the investigator committed it
on 2026-11-30, before any result, for the one outcome that could license a gauge (tree row 3 with
the mediator chain held in every domain), so skipping it there means that no gauge is claimed
(`pre-result-rulings-2026-11-30.md`, ruling 3). It never cuts seeds, arms, a domain, a domain's second dataset,
mediator logging or the retrieval audit, and it has no SpeechCommands step, because re-subsampling
after gate 3 is prohibited. If the projection still exceeds 240 h after the whole ladder, the grid
finishes if it is at or below 300 h, with the breach disclosed; above 300 h it stops and the
investigator rules. Each step is its own amendment.

**Admission to the pool.** A row is admitted if the experiment design or T-JEPA's benchmark list
[arXiv:2410.05016, `thimonier2024t`] names it with test $n \ge 1000$, if its counts are checkable
against a keyless primary source, and if its tokenizer and mask follow from the rules without a
free choice. Cost and token count are explicitly *not* admission criteria. One candidate (MNIST in
T-JEPA's tabular list) was not admitted because no source matched its stated row count. The
alternates are StarLightCurves, Wafer, TwoPatterns, Crop, MelbournePedestrian and
SpokenArabicDigits (time series), SC-B, SC-C and an 11-class view of SpeechCommands (audio), and
Higgs and ALOI (tabular).

**Splits.** The validation split is held out of train and never counted in it: a stratified 10 % of
the published train split for time series and the anchor (published test kept), the official list
files for SpeechCommands (validation 9,981 clips), a speaker-disjoint 8-speaker block for AudioMNIST
(4,000 clips; train and test are disjoint speaker sets too), and for tabular rows a stratified
80/20 train/test split followed by a 90/10 train/validation split of the 80 %. Adult's $N$ was an
expectation from the categories OpenML declares; the realised width, recorded at preprocessing, is
the same 88 (prereg §4.3).

**Tokenizers.** Time series are z-normalised per series and channel and cut into non-overlapping
patches; the primaries' patch sizes (16, 8, 1) are pinned, and a generic rule written for the
alternates reproduces them: the largest $p$ in {16, 8, 4, 2, 1} with
$\lfloor L/p\rfloor \ge \min(12, L)$ patches per channel, trailing remainder dropped. Audio clips
are resampled to 16 kHz, cut to 1.0 s and turned into a 32-bin, 32-frame log-mel spectrogram,
standardised per mel bin with train statistics. Tabular rows become one token per feature: a
standardised scalar for a numeric feature and, for a categorical one, a one-hot vector over the 15
most frequent train levels plus one pooled slot, coded in the order the OpenML record declares so
that a subsample cannot renumber them.

**Masks.** Time-series masks place contiguous spans covering $\mathrm{round\_half\_up}(0.5\,T)$
timesteps, with span lengths drawn from a Geometric(1/4) distribution conditioned on [1, 8]
(nominal mean 4, analytic mean ≈ 3.11), applied to all channels at once. Audio masks place two
non-overlapping 4×4 token blocks, so exactly half the tokens are targets. Tabular masks choose
exactly $\mathrm{round\_half\_up}(0.5F)$ of the $F$ feature tokens uniformly. The anchor's
multiblock mask is re-implemented from a description of the upstream collator rather than copied,
at an 8×8 grid. It has four target blocks at scale 0.15–0.2 with aspect 0.75–1.5, a context block at
scale 0.8–0.9 whose aspect the collator fixes at 1, the context taken as that block minus the union
of the targets, and every context in a batch cropped to the batch's smallest. In the upstream
collator at batch 256 we measured a realised context fraction of about 0.17 and a target-union
fraction of about 0.43 (data-free, the mask alone). The exact expectation of the target-union
fraction is 0.428373. The value $\mu$ uses is the mean over the pinned 1,024 draws, filed at P0
(prereg §4.3): 0.425888 for the anchor with every backbone, for the mask-ratio setting identical to
it and for all ten init-gain rows, and 0.425552 (context ratio 0.4) to 0.431992 (context ratio 0.2)
for the other six mask-ratio settings. The anchor's value lies 0.0025 below the exact expectation,
about one Monte-Carlo standard deviation of a 1,024-draw stream.

**Recipes.** Every family consumes the tokenizer output identically: a linear embedding to its
width (one shared map for patches, one map per token for tabular features), a learned positional
embedding, and a learned channel embedding for multichannel series. B2's tabular column order is
numeric, then categorical, each in manifest order. The B1 trunk, trained supervised with bf16
mixed precision on 64 tokens, measured 1.12 GiB of peak VRAM at batch 256 and 2.18 GiB at batch
512, against 3.3 GiB usable on the 4 GB card. In the pilot, all 50 rate runs (every dataset ×
backbone × arm combination, plus the anchor's B1 and B3) fitted the batch of 256 in one pass, with
a largest peak of 1.83 GiB, so gate 3 fixed the micro-batch at 256 for every cell and arm. Both arms train with AdamW,
β = (0.9, 0.999) and ε = 1e-8; weight decay 0.05 on linear and convolutional weights and 0
elsewhere; and gradient clipping at global norm 1.0 (prereg §10.7).

#### 4.7.2 Re-implementation checks

Whether the specification is complete enough to re-implement was tested by three independent
clean-room implementations written from the specification alone, without reading the production
source, and compared with production on 2026-11-18 (`docs/audits/`). The $\mu$ estimator matched
production on all 49,469 cell values of 30 synthetic fixture cells at 12 significant digits
(`cleanroom-mu-estimator-2026-11-18.md`; synthetic data only). The tokenizers matched byte for byte
on all 37 pool slugs, plus 8 synthetic tabular manifests (`cleanroom-tokenizers-2026-11-18.md`);
that check read real train arrays but computed no $\mu$, spectrum or control. The mask samplers
matched bit for bit on 32 of the 37 pool rows, using at every open point the numpy primitive the
specification most naturally suggests; the 5 tabular rows matched exactly once the documented call
(the first $k$ entries of `rng.permutation(F)`) replaced `rng.choice`
(`cleanroom-masks-2026-11-18.md`). None of the three found a production defect, and each lists the
specification wording it found open. These checks show that the written specification determines
the implementation; whether it reproduces the source paper's estimator is what the oracle
comparison addresses (§4.7.5), on fixtures where the two implementations must agree number for
number wherever they are meant to agree. The reproducibility claim this supports therefore has two
tiers. The estimator, the tokenizers and the mask *distribution* can be re-implemented from the
specification; the pinned mask *values* (the 1,024-draw moments $\rho$ and $P$, their hash and the
anchor's realised $p_{\mathrm{tgt}}$ of 0.42589) depend on numpy's exact random stream, so they are
reproduced only by re-running the hashed mask module under the numpy locked in `uv.lock` (2.3.5).
The released code is `jose-melo/drive-vs-decay` at commit `3176215b2d16` (07 §0; the oracle
harness, 07 D14, §6).

#### 4.7.3 The μ pipeline in detail

*Data side.* The subsample's row indices come from a hashed index file, and $\Sigma$ is
symmetrised. The mask moments are formed at token level and expanded to coordinates by repeating
each token's bit over its width. For an i.i.d. Bernoulli($p$) mask Eq. 6 reduces to
$\Sigma_{11} = p\,\mathrm{diag}(\Sigma) + p^2\,\mathrm{offdiag}(\Sigma)$ and
$\Sigma_{X1} = p\,\Sigma$, and a unit test pins that reduction. For the anchor's multiblock mask,
block sizes and the crop are drawn once per batch, so each of the 1,024 draws is the first sample
of an independently simulated batch of 256 (taking four consecutive batches instead would raise
the Monte-Carlo standard deviation of the anchor's mean context fraction from about 0.0014 to
0.028, measured on the oracle collator). Every pool row creates a fresh mask generator
(`default_rng(12345)`), so row order cannot change any row's moments. For four primary rows the
subsample is 20,000 rows of a larger train split (SpeechCommands has 84,843 training clips); the
data side's sampling error matters most where a ranking is decided by small residuals, as in audio
(below).

The decoupling residual is
$\delta_{\mathrm{dec}} = \lVert V^\top\Sigma_{X1}V - \mathrm{diag}(V^\top\Sigma_{X1}V)\rVert_F \,/\,
\lVert V^\top\Sigma_{X1}V\rVert_F$. The specification expected the shared-basis assumption to hold
nearly on the data side (it is exact for a Bernoulli mask on a unit-diagonal $\Sigma$, and the paper
reports a data-side commutator of order $10^{-4}$ on CIFAR-10 raw patches, its Table 6, a different
measure from ours). At P0 the residual is small only on the two all-numeric tabular rows, 0.031
(Jannis) and 0.043 (Helena), then 0.161 (Adult), 0.180 (FordA), 0.215 (ElectricDevices), 0.265
(SpeechCommands), 0.306 (AudioMNIST) and 0.360 (PenDigits), and 0.475 on the anchor: on the
time-series, audio and anchor rows, between about a fifth and a half of $V^\top\Sigma_{X1}V$ (in
Frobenius norm) lies off the diagonal that $r_k$ reads. The residual enters no test; it is filed so
that a reader can weigh each row's $\mu$ by it. Each cell also files the number of modes with
$c_k < 0$, which a non-symmetric $\Sigma_{X1}$ under structured masks could produce; at P0 no
primary row and not the anchor has one (only the alternate StarLightCurves does). Known sources of
excluded data modes are constant features, empty one-hot slots and the anchor's 15 tokens that the
multiblock collator never places in the context; at P0 the only primary row with excluded data
modes is Adult (6 of 88), and the anchor excludes 720 coordinates, those 15 tokens × 48 (prereg
§18).

*Predictor side.* Biases, the transformer blocks between the two maps, the mask query and the
positional embeddings are excluded; the 64 draws come from a fresh `default_rng(0)` per backbone.
Eq. 5's modulus $|q_\ell|$ equals $p_{\mathrm{tgt}} s_\ell$ only for a normal $W_p$. The rejected
alternative, applying the data side's Rayleigh-quotient rule to the predictor, would multiply each
$t_\ell$ by the overlap $|\langle u_\ell, y_\ell\rangle|$ of the left and right singular vectors,
whose median at initialisation is 0.04–0.06, about what two unrelated unit vectors give. We judge
that this would measure a random overlap rather than a drive, but it moves the synthetic fractions
from mostly saturated to between 0.002 and 0.49, so it is filed per cell as a report-only
sensitivity readout (`frac_unstable_rayleigh`). The asymmetry between the data side (Rayleigh
quotient in the decay's eigenbasis) and the predictor side (singular values) is deliberate, and it
is a choice. The paper's own caveat, that "singular values alone cannot decide the stability of
$\mathcal J$; the gap is a non-normality effect" (its Theorem A.2(v)), applies directly. The
count's independence from the EMA rate (§3.3) also rests on this choice: it holds because the drive
is a real, non-negative magnitude; with complex eigenvalues $\beta$ would enter through the paper's
Eq. 30.

*The count.* Testing $t_\ell > 1/r_k$ instead of $\mathrm{fl}(r_k t_\ell) > 1$ rounds differently
near the boundary, and a data-free self-check finds 32 adversarial rows on which the two disagree.
On every primary cell the valid predictor modes are the same in all 64 draws, so
$f = \lvert U\rvert / (n_{\mathrm{data}}\, n_{\mathrm{pred}})$ there (checked on the filed values
to $5\cdot10^{-13}$). Each cell also files the count's standard deviation, minimum and maximum over
the 64 predictor draws (the data side is one estimate, §4.2.2), the 64 per-draw counts, and the
counts at thresholds $1 \mp 10^{-6}$, whose difference bounds how many pairs sit close enough to
the threshold for rounding to matter.

*The count cannot be zero at our initialisation.* By the trace identity $P_{jj} = \rho_j$ for 0/1
masks, $\sum_k a_k = \mathrm{tr}\,\Sigma_{11} = \mathrm{tr}\,\Sigma_{X1} = \sum_k c_k \le \sum_k
a_k r_k$, so the $a$-weighted mean of $r_k$ is at least 1 and $\max_k r_k \ge 1$ for any mask
distribution independent of the data (07 D13, proof). At the pinned initialisation the worst-draw
$t_{\min} = p_{\mathrm{tgt}}/s_{\max}$ at $p_{\mathrm{tgt}} = 0.5$ is 3.009 for B1, 3.583 for B2
and 1.855 for B3 (data-free, 07 App. A.4), all above 1. Together these imply
$|U^{(i)}| \ge |\mathcal L^{(i)}|$ in every draw of every primary cell. The argument has one gap:
relative exclusion of near-null data modes can lower the bound on $\max_k r_k$, and 07 D13 shows
this could matter for the anchor only if $\lambda_{\max}(\Sigma)/a_{\max}$ exceeded about
$4\cdot10^4$. Every cell files its $r_k$, so the bound is checked per cell; at P0 it held, with
$\max_k r_k$ between 1.15 (ElectricDevices) and 1.89 (the anchor) (the filed `r_modes` of
`prereg/mu-v1/cells/*.json`; prereg §13).

*Additivity in log.* The decomposition of §4.2.4 is a two-way analysis without replication of
$\log\lvert U\rvert$ on dataset × backbone, one value per primary cell, computed by us from the
filed counts after P0 and before any training. The shares of the sum of squares (dataset /
backbone / interaction) are 0.9257 / 0.0742 / 8.03e-5 in time series, 8.34e-7 / 0.999999 / 5.68e-8
in audio and 0.6496 / 0.3490 / 1.411e-3 in tabular. Within audio, then, $\lvert U\rvert$ mostly
ranks backbones: both audio datasets have the same 1,024 valid data modes, so each backbone has the
same number of valid pairs on both, and the count's ordering of the two datasets rests on the pairs
that stay stable, 102, 67 and 544 on AudioMNIST and 5, 0 and 346 on SpeechCommands for B1, B2 and
B3, out of 98,304 to 262,144 valid pairs per cell. In time series the dataset share mostly reflects
the number of valid data modes, which there equals the input dimension $N$ (16, 96 and 496).

*The trigger and the equilibrium readout.* The trigger's zero branch is unreachable at our
initialisation, up to the per-cell check above; the saturation branch is reachable, which is the
scope risk of §3.4. A mostly saturated grid fires nothing, but the count's distribution was
reported before the freeze either way. The equilibrium readout is invariant to the initialisation
scale and changes only the top of the predictor spectrum, not its shape; it reads how much of each
count is the initialisation scale and is not a model of equilibration. It was specified as
report-only before P0. As an exploratory secondary, `frac_unstable_eq` is reported with its
within-domain and pooled Spearman correlation with the benefit and a bootstrap interval; it never
enters the trigger, the smoke pair or H2's threshold. Its range over the primary cells is far from
saturation, which is what removing the initialisation scale should do.

*θ\* and the H2 rule.* Raw pair counts differ by orders of magnitude across cells ($N$ from 16 to
1,024, valid predictor modes from 96 to 256). The 5/4 and 3/3 splits come from the rule, not from
the data: with nine values the median is the fifth, and $\ge$ puts that cell on the positive side
(`pendigits__b2` and `jannis__b3` sit exactly at their domain's θ\*); with six values the median
falls between the third and the fourth, which do not tie here. Ties above the median, such as the
three ElectricDevices cells at exactly 1, do not change the count. Every alternate row carries its
own filed prediction against its domain's θ\*, so a swap would have needed no new prediction; the
anchor and smoke rows carry none. The threshold is not recomputed after a gate-3 swap,
SpeechCommands choice or drop either. A one-sided domain is reported as untestable after G3,
because a constant prediction scores balanced accuracy 0.5 whatever $\mu$'s ordering; that trigger
reads only the filed predictions and the post-G3 cell set. A domain whose resolvable cells carry one
predicted class is scored as filed, with balanced accuracy exactly 0.5. An excluded domain's
resolvable cells still count toward the absolute 12. An earlier calibration, $\theta^* = 0$ ("any
unstable mode"), was withdrawn before any real-data $\mu$ existed because it predicted "positive"
in all 24 cells and so fixed H2's balanced accuracy at 0.5 in advance. In audio, $\lvert U\rvert$
orders the backbones B1 < B2 < B3 within both datasets. The filed $T_b$
(`pred_factor_scalar`) are 8.87983741426, 27.0868267037 and 13.416195077, and the valid predictor
modes of B1, B2 and B3 are 96, 128 and 256 (prereg §7, §8).

*The smoke pair.* B1's $t_{\min} \ge 0.425552/0.166186 \approx 2.56$ in every draw (the lowest
pinned $p_{\mathrm{tgt}}$ among the anchor and its mask-ratio settings, over the largest
$s_{\max}$ of B1's 64 draws), so with $\max_k r_k \ge 1$ every mask-ratio setting has
$|U| \ge 96$ in every draw; at the anchor's own $p_{\mathrm{tgt}}$ the worst draw gives B1 a
$t_{\min}$ of 2.5627. The ten gains, $g \in \{1, 2.5, 5, 10, 25, 40, 50, 100, 250, 500\}$, are
taken from the released tabular phase grid's initialisation scales at or above 0.02; they multiply
both predictor maps, so $s(g) = g^2 s(1)$ and the settings differ by the paper's Eq. 9 scale alone. Each
setting is classified from its 64 per-draw counts as zero (all draws 0), positive (all draws ≥ 1)
or mixed. Five data-independent order checks are asserted before the pair is written; if no
setting is zero or a check fails, no pair is selected and the case is escalated before any GPU
time is spent, and the grid of gains is never extended after the anchor's $r_{\max}$ has been seen.
At P0 the anchor's $r_{\max}$ is 1.893; $g = 1$, 2.5 and 5 are positive (fractions 0.9996, 0.429
and 0.0056), every $g \ge 10$ is zero, and none is mixed: the pair a data-free table predicts for
any $r_{\max}$ between 1 and 2.84 (2.88–2.90 at the realised $p_{\mathrm{tgt}}$), a band whose
edge is about 1.5 times the anchor's value. A seven-setting mask-ratio grid is filed alongside,
report-only; its fractions span only 0.99757 to 0.99959, as the bound predicts. At the
collapse-side setting the mean $s_{\max}$ is at least 15 times the paper's equilibrium value. On a
G2 failure, up to 10 GPU-h of reserve could have gone to the smoke test, after which the
investigator would have chosen between the fallback question and proceeding with G2 recorded as
failed under the source paper's caveat that the initialisation-time quantity is null on images.
Each run also logs the count of its own torch draw at step 0, recorded and never used to re-seed,
because choosing a seed after seeing its $|U|$ would select on $\mu$.

*Control pins.* Control C2 uses ranks $i = 1, \dots, \min(64, \#\{\lambda_i > 10^{-12}\lambda_{\max}\})$
of $C = \tfrac1n X_c^\top X_c$. Centring matters because the uncentred moment is
$\Sigma = C + \bar x\bar x^\top$, whose top eigenvalue for raw pixels is mostly the mean image; a
unit test shows that adding $10^3$ to every coordinate of synthetic data with
$\lambda_i \propto i^{-2}$ leaves the centred slope at $-2.009$ but drags the uncentred one to
$-4.16$. It is not standardised because per-coordinate rescaling would describe a geometry $\mu$
never reads and is undefined on zero-variance coordinates. The rank range is pinned because
spectral metrics are sensitive to estimation choices
[arXiv:2608.23182, `arputharaj2026comparative`]. For control C3, the tree length $L$ grows like
$n^{(d-1)/d}$ on a $d$-dimensional set, so a fit of $\log L$ on $\log n$ over subsample sizes gives
the slope $m$ and $d = 1/(1-m)$. It is computed on the 2,048-sample mediator-probe set with every
open choice pinned: duplicate rows count once, sizes run from 128 in steps of 128 with the full set
included, and eight subsamples per size are averaged in log, the one departure from the paper's
Algorithm 1, made because one draw per size left a seed coefficient of variation of up to 16 %,
and a control weakened by its own noise would be a strawman. Control C6 is averaged over the
cell's three JEPA seeds (prereg §8, §10.5). Controls C1–C4 are tie-limited within a domain by
construction; control C5 is the CPU control that varies with the backbone, and so the one that
bears on $\mu$'s backbone-aware axis before any training. In tabular, control C4 falls short of the
valid data modes: 81 of 82 for Adult, 21 of 27 for Helena and 49 of 54 for Jannis. Against the
valid-pair count, Spearman($\lvert U\rvert$, $n_{\mathrm{data}} n_{\mathrm{pred}}$) is 1.000, 0.956
and 0.996 (§3.4); the comparison with the product of controls C4 and C5 differs only in tabular, for that reason.

*Quantities filed but entering no test.* The paper's coarser rank budget
$\tilde r_{\mathrm{tight}} = \min(|\pi_\ell U|, |\pi_k U|, d, N)$ (its Eq. 52) is filed
report-only, because the experiment design pre-lists only the maximum and the fraction as
secondaries and because, on synthetic spectra, it sits at or just below $\min(N, |\mathcal L|)$ at
initialisation and is expected to be uninformative. Upstream's independently sorted count,
recomputed on our factors, is filed on the three anchor cells only, so that the size of the pairing
deviation can be read on real data; it is not expected to reproduce upstream's own recorded anchor
count, because that number also carries the other deviations of §4.7.5. The Rayleigh-quotient
readout `frac_unstable_rayleigh` and the decoupling residual are also report-only.

#### 4.7.4 Determinism and provenance

The pipeline is CPU-only, float64 and single-threaded: thread counts for OpenMP, OpenBLAS and MKL
are set to one before numpy loads, the run executes inside a one-thread BLAS limit, and three
explicitly passed generators replace any global random state: the subsample, the masks (a fresh
`default_rng(12345)` per pool row) and the predictor draws (a fresh `default_rng(0)` per backbone)
(01 §6.6; 07 D6). Symmetric eigensolvers (`scipy.linalg.eigh`) run on explicitly symmetrised matrices, files are iterated
in sorted order, and outputs are canonical JSON with sorted keys and twelve significant digits.
Each cell stores its two factors ($r_k$ and the 64 per-draw $t_\ell$) rather than the up to 786,432
products per draw, which is both smaller and strictly more informative, since the factor structure
is what H3 tests (07 D15). The filed counts, computed in float64 before rounding, are
authoritative; a count recomputed from the rounded factors can differ only for pairs within about
$10^{-11}$ of the threshold. The pipeline costs 0 GPU-hours and 0 VRAM. Its CPU time was estimated
at about 2.5 h single-threaded, pessimistically, because the 25 CIFAR-100 rows simulate the
multiblock mask (07 Flag 21). The P0 run took 16 min 3.5 s of wall clock for the predictions
(maximum resident memory 2.51 GB), and the full verification, which re-hashes the outputs and
re-runs the whole pipeline to compare every output byte, took a further 15 min 51.6 s and
reproduced every byte (prereg §17, §18; ledger Entry 6). The same bitwise re-run passed again on
the freeze candidate before the tag, and once more after it from a fresh clone of the pushed freeze
commit (ledger Entry 6). Bit-identical re-runs are claimed on this machine and BLAS build only;
re-implementation is a weaker claim than re-running (§4.2.1, §4.7.2).

The analysis side is pinned the same way (prereg §10.6; RD-B2, RD-B3, am1:176–190). Each analysis
draws from `np.random.SeedSequence([20261118, 900, analysis_id, …])` with ids 1 (the per-cell
bootstrap), 2–6 (H1–H5), 7 (the exploratory `frac_unstable_eq` analysis), 8 (the retrieval audit's
null) and 9 (anchor OK); ids 1 and 9 append the cell's row position in `results/cells.csv`, and id 8
appends the position and the run's seed index. Inside a drawn dataset copy the draw order is P
runs, P probes, S runs, S probes; replicates are the outermost loop, domains are visited in the
order time series, audio, tabular, and a dataset drawn twice gets independent seed resamples.
Percentiles use `np.percentile(…, method="linear")`. *Why so much pinning:* a CI that silently
depended on a shared stream, or on a library's default percentile rule, would change when someone
reordered the analyses. Training
pins its validation mask draws (draw $j$ uses `rng(2000 + j)`), the retrieval audit its two mask
seeds (1001 and 1002), and the mediator-probe set its draw (`rng(0)`). Mediator snapshots are plotted against step/spe, in epochs; when spe < 4, duplicate snapshot steps
collapse into one, and the slopes use the distinct points, with their count logged. Endpoint
features are cached once per checkpoint,
so every endpoint reads the same bytes. The linear-probe count of §4.4.2 breaks down as 72 Arm P
primaries, 24 seed-0 $H_{\mathrm{fix}}$ checkpoints, 6 anchor primaries, 2 anchor
$H_{\mathrm{fix}}$ checkpoints, 120 Arm S primaries and 72 Arm R encoders: 296 checkpoints with 9
fits each.

#### 4.7.5 Deviations from the upstream code and from the paper

Every place where the frozen estimator departs from the released estimator, from the paper or from
an earlier plan was recorded before any real-data $\mu$ existed. Table 5 lists the estimator-level
deviations against the released `compute_mu_at_init` (07 §5.1). On the oracle fixture, V2–V6 and V9
vanish by construction; V1 and V10 vanish on the fixture whose predictor factor is constant (F2),
and V1 is measured on the other (F1, 0 against 18); V7 and V8 do not apply there, because the
fixture has one fixed predictor and uses all of its rows. The fixture therefore shows that our code
agrees with upstream wherever the two are meant to agree.

**Table 5. Deviations from the released estimator** (07 §5.1).

| # | Released code | Frozen estimator | Reason |
|---|---|---|---|
| V1 | drive and decay product lists sorted independently, then divided | eigenvector pairing, $\mu_{k\ell} = r_k t_\ell$ | the paper's validated form (Eq. 5) and its warning that sorting miscounts; on fixture F1 the sorted count is 0 against a paired count of 18 |
| V2 | patch-embedded tokens plus positional embedding, pooled over positions | raw tokens flattened over positions | Eqs. 1–2 define $x$ as the encoder input; pooling discards the cross-position structure a token mask acts on; a family-independent data side |
| V3 | scalar Bernoulli mask at the nominal ratio 0.85 (as in the paper's own image μ) | exact moments of the realised mask distribution | Eq. 2's definition; the anchor's realised context is about 0.17, not 0.85 |
| V4 | singular values of $\Sigma_{X1}$, sorted | Rayleigh quotients on $\Sigma_{11}$'s eigenvectors | keeps each drive paired with its decay (App. A.4) |
| V5 | $p_{\mathrm{tgt}} = 1 - \text{context ratio}$ (0.15 at the anchor) | realised expected target fraction (0.42589 at the anchor, filed at P0; §4.1.2) | under multiblock, context and target are not complements; mixing 0.15 with realised context moments would be inconsistent |
| V6 | absolute $10^{-12}$ cut on the product $a_k p_\ell$ | relative $10^{-12}$ cut per factor | scale invariance |
| V7 | the run's single initialisation | mean over 64 initialisation draws | the count is a property of the initialisation distribution |
| V8 | 30 training batches of 128 | $n = \min(n_{\mathrm{train}}, 20{,}000)$ hashed rows; anchor masks from 1,024 independent batches of 256 | Monte-Carlo error of batch-level mask draws |
| V9 | float32 moments, float64 solvers | float64 throughout | determinism |
| V10 | `n_learning`, `frac_learning`, μ quantiles | unstable count and the two pre-listed secondaries | the binding statistic |

Beyond the code, the estimator departs from the paper itself in six ways, each stated above with
its reason and collected here so that a reader can weigh them together. First, $p_{\mathrm{tgt}}$ is
a token-level convention for the paper's feature-level $\bar M_2$ (§4.2.3; 07 D5). Second, the
predictor side uses singular values rather than the eigenvalues of Eq. 4 or the moduli of Eq. 5,
which forfeits the paper's upper-bound and exact-count guarantees (§4.2.3; 07 R5, Flag 6). Third,
$\mu$ is evaluated at initialisation in every domain, including images, where the paper disclaims
the initialisation-time quantity (§3.4; 07 D9). Fourth, EMA is not a $\mu$ input, consistent with
the paper's Mechanism 3 but narrower than its abstract's list of $\mu$-shifting mechanisms (§3.3;
07 D12). Fifth, the smoke boundary is probed through the predictor scale rather than the mask ratio,
because $|U| = 0$ is provably unreachable through the mask ratio at our initialisation (§4.2.7; 07
D13). Sixth, H2's threshold is a within-domain median rather than the theory's boundary $\mu = 1$
(§4.2.6). Five smaller departures from the project's own earlier plan are also on record (prereg
§15 A′): the anchor's context scale follows the paper's actual runs, (0.8, 0.9), rather than the
shipped configuration's (0.85, 1.0), which is identical at 8×8; the anchor's mask draws come from
independent batches; the anchor's $p_{\mathrm{tgt}}$ is realised rather than upstream's 0.15;
$\tilde r_{\mathrm{tight}}$ is demoted from a secondary to report-only; and the data factor takes
the absolute value of $c_k$ and files the count of negative $c_k$. Two readings of binding text were
ruled by the investigator before the freeze and are recorded as marked glosses: the experiment
design's "transcribed from the released code" now reads "specified from the paper's equations, with
the released code as a test oracle", and its "token-correlation eigenspectrum" for control C2 now
reads "centred, not standardised, covariance". One binding sentence was still open at the first
draft, the research question's description of EMA rate, mask ratio and predictor scale as
"equivalent knobs on μ" (07 Flag 19a); the phrase is the research question's paraphrase, and the
source paper's own abstract calls them "distinct mechanisms for shifting μ". It now carries a gloss
written as an executor reading (closure register A57): read it as knobs on the dynamics $\mu$
governs; only mask ratio and predictor scale move the initialisation-time count, and the EMA rate
changes how fast a mode escapes or collapses, not whether it does (07 D12). The gloss was frozen as
written and pending the investigator's confirmation, and was confirmed on 2026-11-19 with the other
gate-1 confirmations, by the controller under the investigator's explicit delegation rather than by
the investigator item by item (prereg §16.4 item 1; ledger Entry 7). §4.7.6 discloses the
delegation.

#### 4.7.6 Pre-registration and freeze mechanics

The claim that $\mu$ predicts anything before training is only as strong as the evidence that the
predictions were filed first, so the freeze is built to be checked mechanically by a skeptical
reader (prereg §2–§3). Appendix A gives the full timeline and the reader's checking script; this
subsection states what was frozen and how. §4 opens with who decided what.

**What is frozen.** The frozen code set is computed, not listed by hand: it is the transitive
in-repository import closure of the $\mu$ package (`predict`, `verify`, `reader`, `spectrum`,
`predictor_side`, `aggregate`, `controls`), plus the tokenizer and mask modules, plus every file
under `configs/mu/` and `configs/backbones/`. The closure is obtained by parsing each root file with
Python's `ast` module, never importing it, and resolving every in-repository import, including
imports inside functions, to a file; an import that resolves to no file is an error, because an
import the walk cannot see would be an unhashed dependency. Computing the closure matters because,
for example, the recipe loader that turns the hashed backbone YAML into $\mu$'s widths and
initialisation scale lives outside the $\mu$ directory, and a hand-written list could silently omit
it. At the freeze the closure has 21 files, the same list that P0's run printed, and their only
third-party imports are numpy, scipy, threadpoolctl and PyYAML. No commit between P0 and the freeze
touched them, the dataset manifests or the lock file, so the filed outputs were produced by exactly
the frozen code (prereg §3, §15 part C; ledger Entry 6). The data-loading layer is deliberately
outside the closure: the bytes $\mu$ reads are pinned by the sha256 hashes in the dataset
manifests, and the preprocessing code is pinned indirectly through each manifest's `prep_version`
and `processed_sha256`. Beyond code, the manifest hashes every dataset manifest, every $\mu$ output
(one canonical JSON per cell, the degeneracy report and the smoke-pair record), the predictions CSV
(77 rows × 31 columns, a pure projection of the cell files), the recipe parameter-count CSV, and the
dependency lock file: 124 hashed paths in all.

**How it is frozen.** A file cannot contain the hash of the commit that contains it, so the freeze
uses three layers, in which hashes certify files, a commit certifies the document, and a tag
certifies the commit:

1. every frozen file and output is hashed into `prereg/MANIFEST-v1.sha256`;
2. the manifest is inlined in the pre-registration document and every placeholder is filled;
3. one commit adds the frozen set, the manifest and the document;
4. an annotated tag `prereg-v1` records that commit's hash, the UTC date and the manifest's
   sha256;
5. the commit and the tag are pushed to a private GitHub remote whose server-side receipt time is
   recorded;
6. the project's gate ledger records the tag, commit, timestamps and the gate-1 checklist.

The freeze took place on 2026-11-18 (ledger Entry 6). The freeze commit is
`8051120b2a9126be18909a6e428120b18c9b2bf3`. The annotated tag `prereg-v1` names it and carries the
UTC date and sha256(`MANIFEST-v1`) =
`dcbe8ea4d158e4360e1441e87f4584b5670620a2acbd2d78f9454091976c99aa`, plus the hash of the
pre-registration document. The commit and the tag were made at 19:22:05Z by the laptop's clock,
which was measured that day at about 328 s behind GitHub's. GitHub's receipt time, the external
timestamp, is **2026-11-18T19:28:02Z** (server) for the freeze commit, and 19:28:05Z for the last
push, the tag. Both come from GitHub's repository activity API rather than from the events list
that the pre-registration named, because that list stayed empty through 20 minutes of polling. The
ledger records this as a deviation of source, not of substance: either list gives a server-side
time for the exact commit the tag names, and either is self-reported, since the remote is private
until publication and GitHub does not keep old events; the raw responses are archived (ledger
Entry 6; prereg §2).

**How a reader verifies it.** `git show prereg-v1` gives the commit and the manifest hash. Checking
out that commit, `sha256sum prereg/MANIFEST-v1.sha256` must equal both the hash in the tag message
and the one printed in the pre-registration, which ties the manifest to the tag and the document;
`sha256sum -c prereg/MANIFEST-v1.sha256` must then pass for every file. Finally,
`uv run --frozen python -I -m jepa_mu.mu.verify`, run from an empty environment (`env -i`) with only
the three thread counts pinned, re-hashes the computed closure, reports any closure file the
manifest omits as unlisted, checks the filed outputs against their own hash list, and re-runs the
full pipeline into scratch space, comparing every output byte (prereg §2). *Why `uv run --frozen`
and `env -i`:* the manifest certifies the lock file's bytes, not what is installed, and the frozen
code pins only the thread counts, so the locked interpreter and libraries and an environment free of
BLAS or CPU-dispatch overrides are what make the re-run the same computation. Amendment 1 is checked
the same way through its tag `prereg-v1.1` and `prereg/MANIFEST-v1.1.sha256`, which repeats all 124
lines of `MANIFEST-v1` unchanged and adds 14, so the manifests are append-only (ledger Entry 12).
The re-run needs the data, which is not in the repository; the registry rebuilds it from the raw
downloads and aborts unless every processed hash recorded in the committed manifests is reproduced.
Bit identity of the re-run is claimed on the freeze machine only; on other hardware or another BLAS
build the hashes still check, but a re-run may differ in the last bits of a float. A local git
timestamp is evidence, not proof, since a determined forger can backdate a commit; the independent
evidence is the remote's receipt time, and the paper claims no more than that.

**What can change afterwards.** The freeze has two stages. Stage A, at gate 1, fixes the pipeline,
the predictions for the whole pool, the thresholds, the measurement instruments and the rules later
gates may apply, all before any GPU run. Stage B, at gate 3, is the first amendment: it chooses
which filed candidates fill each slot, the SpeechCommands variant and the run configurations, using
timing only and choosing only among rows whose predictions were filed at Stage A. Every later
deviation is its own numbered, append-only amendment with its own manifest and tag, stating what
changed, which pre-listed rule authorised it, and what had been observed at the time; an amendment
filed after partial results is labelled as such and everything it touches is analysed as
exploratory. The document closes with a record of what was and was not visible at freeze time
(prereg §18). *Seen:* the public metadata and the raw and processed arrays of all 20 dataset rows,
the three clean-room checks of §4.7.2, a GPU benchmark on synthetic tensors, and P0's own outputs
for all 77 cells. P0 ran on 2026-11-18 from 14:25:58Z to 14:42:01Z (laptop clock), and no earlier
real-data $\mu$ run preceded it: one attempt the same minute aborted before the pipeline started and
wrote nothing (prereg §15 part C). *Not seen:* any training run of any arm, any probe fit, accuracy
or benefit estimate, any mediator trajectory and any pilot timing; 0 GPU-hours had been spent. A
further set of rule changes was made after P0's outputs had been written and before the freeze: the
investigator's answers to the pre-freeze closure questions, given before anyone had read an output,
and, after the outputs had been read, among others the exploratory status of the equilibrium readout
(§4.2.5) and the control-C4 ruling of §4.2.8. Each is listed with what had been observed when it was
made (prereg §15 part C), and none moves a threshold, a filed prediction or θ\*.

**Stage B as filed** (amendment 1; ledger Entries 10 and 12). The investigator approved amendment 1
on 2026-11-20, in the same exchange in which the investigator ruled gate G4's scoop sweep clean
(ledger Entries 11 and 12). The amendment records that it was drafted with P1's measurements
visible and nothing else: no grid run had started, so no benefit existed. Besides the choice of
§4.1.1, it freezes the 26-row cell list (the 24 grid cells and the anchor's B1 and B3; the row
position is each cell's seed identity), the queue of every phase, the run configurations of P2–P6
with one hash manifest per phase (`configs/runs/*.yaml`), and the 30 frozen readings
(`analysis.frozen.READINGS`): places where the frozen text admits two readings, each implemented as
its one recommended reading with no switch, so that the choice is visibly made before any grid data
exist. A run configuration freezes every field except the two values that can only exist mid-grid,
the winning learning rate of a cell's final runs (known after its sweep) and the from-scratch arm's
compute cap (`compute_cap_gpu_s`, known after the JEPA arm's finals); the sweep points' own LRs and
the anchor's 1e-3 stay in the frozen layer (RD-C4, am1:264–270). The runner writes those two values
to a separate derived layer, `configs/derived/{run_id}.json`. When a derived file is written, its
sha256 is recorded as one row of a machine-checked record, `results/derived.csv`, together with the
run, the fields, the writer, the time and the hash of the file's inputs; the launch preflight checks
each derived file against its row before the run trains (Appendix D.1.5, check PF07b). That row is
the "ledger record" the pre-registration requires (prereg §10.7; reading RD-C4). The gate ledger
ties the record to each gate: Entries 15 and 16 cite the commits that hold the derived layer, and
from Entry 17 on every phase-gate entry also mirrors sha256(`results/derived.csv`) and its row count
(adjudication ADJ-1b, a controller ruling that the investigator confirmed at the P4 gate; ledger
Entry 17). The amendment's tag, `prereg-v1.1`, names commit `245cfd7`. It was pushed together with
`main` and a new branch at `8578bfd`, a descendant of `245cfd7` that starts P2, and GitHub recorded
that push at **2026-11-20T19:50:30Z** (server), before the first grid run (ledger Entry 14;
Appendix A.1.4). Two delegations must be disclosed with it. The gate-1 confirmations of prereg
§16.4, which the freeze had filed as written and pending the investigator's confirmation, were
confirmed on 2026-11-19 (ledger Entry 7), and the 30 readings on 2026-11-20 (ledger Entry 9). Both
times the investigator delegated the decision to the controller, which took each review page's
recommendation unchanged; the investigator did not review the items one by one. No rejection was
filed, so the amendment-0 route that the freeze reserved for one was never used.

**Compute accounting for the freeze.** P0 is CPU-only: 0 GPU-hours and 0 VRAM of the 300 GPU-hour
budget. Before the pilot, the grid was estimated at planning rates; the closure register's central
estimate put the full grid (L0-A) at about 201 h of training matrix and about 234 h all-in, which
would have failed test (i) and moved the choice to subsampled SpeechCommands (L0-B, about 175 h and
202 h). These were estimates, and gate 3 replaced them with the pilot's measurements, as designed
(prereg §12.2, §18). The pilot itself (P1, with the G2 smoke pair, the 1 h thermal re-bench and the
first phase smokes) spent 7.97 GPU-h (ledger Entry 8). From its measured rates, with a measured
thermal discount of 0.906 (sustained over cold throughput), gate 3 projected the full grid at
**131.4 GPU-h** of training matrix, which counts the pilot's spend, and **153.9 GPU-h** all-in,
against the 180 h and 240 h tests, the 240 h working cap and the 300 GPU-h budget (amendment 1;
ledger Entry 10). The longest measured epoch of a grid run is about 100 s (99.96 s measured;
amendment 1). The 110.3 s per epoch that amendment 1's pricing table gives for SpeechCommands with
B3 in the JEPA arm is a thermally discounted pricing rate, not a measurement. Under the checkpoint
rule (at the first epoch boundary at least 10 min after the previous checkpoint; prereg §10.7) a
crash therefore loses at most about 10 min plus one such epoch of training. Peak memory is in
§4.1.3. Gate 3's figures were projections. Each later phase gate re-projected the study from
measured rates, and none projected it above 240 GPU-h, so the budget ladder was never applied
(ledger Entries 15–17, 19 and 21). The study's runs spent **77.062 GPU-h** in all, including the
pilot, the phase smokes, the learning-rate sweeps and the GPU evaluation stages
(`results/budget.csv`; ledger Entry 21). The final evaluation sweep, P7, ran on the CPU and was
not charged (ledger Entry 22). After the results, the pre-approved GPU re-measurement of Arm P's
mask-draw share (§4.3.3), reported in threat I1 and Appendix C, added 0.3040 GPU-h, which the
ledger records outside `results/budget.csv` (ledger Entry 23). The total is **77.366 of the 300
GPU-hours**.

### 4.8 Anchors (appendix material)

The body of §3–§4.6 cites only paper sections and the pre-registration by section. This subsection
lets a referee check that text against the frozen documents line by line. The paper typesets it in
Appendix A, after the family map of Appendix A.8.

#### 4.8.1 How to read an anchor

- `pr:N` is line N of `prereg/preregistration.md`, which is byte-identical at the tags `prereg-v1`
  and `prereg-v1.1` and at commit `5b64eab`. `am1:N` is line N of
  `prereg/amendment-1-g3-grid-freeze.md`.
- RD-xx names a frozen reading of amendment 1, whose text `analysis/frozen.py` `READINGS` holds
  verbatim. Qn is the investigator's answer to pre-freeze closure question Qn (prereg §16.2), and
  An a pre-freeze work order of the closure register.
- Code paths are under `src/jepa_mu/` at commit `5b64eab`; a name after a path is a function or
  constant in that file.
- "07 D*n*", "07 Flag *n*", "02 R*n*" and the like are decisions, flags and plan rulings of the
  specifications `docs/architecture/01-model.md` … `07-mu-estimator.md`; "Entry *n*" is gate-ledger
  entry *n*. Appendix A.8 maps every family to its file and freeze tag.
- Controller rulings A3, B3, C4 and ADJ-1b are stated in the body as the plan; the investigator
  confirmed each at the P4 gate (Entry 17).

#### 4.8.2 Code notes and open items

A *code note* records a point where the analysis code at `5b64eab` departed from the
pre-registration on an item the controller ruled; the pre-registration text is the plan. An *open
item* records a difference found while drafting, before it had a ruling. Each note names, in
parentheses, the subsection it concerns; the first note gives the status of all of them.

- **Where these notes stand.** A1–A4 and B3 are fixed on branch `fix/analysis-prereg` at
  `456537e` (Entry 17 records the branch and its head). `main` stayed at `5b64eab` while P4 ran;
  the branch merged after the P4 gate, as merge commit `95151f7` (Entry 18), before any verdict
  was computed. The analysis code does not touch training, so the merge changed no run. At the P4
  gate the investigator also confirmed the controller's rulings A1–A4 and B3, ruled on N1 and,
  with A2, on N4 (below), and ruled that N2, N3 and N5 are disclosed, not amended (Entry 17).
  Every item below is therefore closed; none is still open.
- **A1, code note (§4.3.3; Table 4).** At `5b64eab` no analysis module computes the budget-censored
  flag. At `456537e` the scorecard computes it from each Arm S run's stop reason, under both
  readings of "the cap": `budget_censored_cap` (`compute_cap` only) is the flag, and
  `budget_censored_cap_or_ceiling` (also `hard_ceiling`) is a disclosure (controller ruling A1,
  confirmed at the P4 gate). Each is yes, no or undetermined, and both are in `benefit.csv`.
- **A2, code note (§4.5.4).** Each run's $\kappa = 1$, $t = 5$ count is computed and filed with its
  result rows (`mediators/snapshots.py` `trajectory_summary`; `eval/stage.py`). At `5b64eab` no
  analysis module forms the per-cell mean or reports the secondaries. At `456537e` the scorecard
  reports all three pre-listed counts, each the mean over the three Arm P seeds, in a section of
  its own and in `predictors.csv`, and checks the primary count against the one filed with the
  result rows.
- **A3, code note (Table 4, H1).** At `5b64eab`, `analysis/confirm.py` `_h1_verdict` checks only
  lower > 0. At `456537e` it checks the pre-registration's two conditions, point > 0 and
  lower > 0 (controller ruling A3). The readings differ only if lower > 0 ≥ point.
- **A4, code note (Table 4, H2).** At `5b64eab`, `confirm.h2` tests the one-sided rule before the
  edge rule. At `456537e` it follows the pre-registration's order, edge rule first, and the
  scorecard prints a one-sided domain as "untestable after G3". Both exclude, so only the printed
  reason could differ.
- **B3, code note (Table 4, tree row 4).** Row 4 fires for any H5 that does not pass, as RD-B10
  freezes. Its label at `5b64eab`, "1-epoch diagnostic ties μ", is specific to control C6. At
  `456537e` the printed label names the control(s) that decided H5 (controller ruling B3).
- **N1, closed by ruling (§4.4.5).** The code reads the kNN Spearman as
  $\rho(d_{\mathrm{kNN},k}, d)$ per domain and $k$, the agreement of the kNN-based benefit with the
  linear-probe benefit (`analysis/benefit.py` `knn_rho`). That is an engineering reading (digest B
  G9), not a frozen one; the pre-registration text can also be read as
  $\rho(\lvert U\rvert, d_{\mathrm{kNN},k})$, H1's statistic on the kNN column. No verdict depends on
  the choice. At the P4 gate the investigator ruled to keep the code's statistic and disclose it
  (Entry 17), so the paper reports $\rho(d_{\mathrm{kNN},k}, d)$ (Appendix C).
- **N2, closed by disclosure (§4.3.3).** The pre-registration's copy of the Arm S stop rule
  (pr:2029–2031) omits "predicted from the running mean epoch time". The canonical 02 text at the
  freeze carries it (02 §2.2, A26; pr:1952 makes 02 canonical), and the code follows 02
  (`train/stopping.py:116–125`). No online rule can know the next epoch's GPU-seconds before
  running it, so this is a gap in the copied text, not a change in behaviour.
- **N3, closed by disclosure (§4.3.3).** The GPU-seconds bracket (`train/loop.py:762–770`) wraps the
  whole training step, including Arm P's mask draw (`train/jepa.py:238`) and the two host
  synchronisations (`train/jepa.py:254, 257`); `train/checkpoint.py:396–451` documents that CUDA
  events count idle time. Red-team ruling 20 (`docs/architecture/99-redteam-report.md:76`, repeated
  in 05 §5.4) chose CUDA-event timing partly because it would exclude "JEPA's mask sampling"; pin A20
  (pr:1971) then put the draw in the main process, once per step, and no specification recorded that
  it fell inside the timed path. The micro-benchmark made 200 calls per mask geometry; its shares
  are for the worst backbone per dataset and assume no overlap with GPU work; on an efficiency core
  the sampler's median time is 3.26–3.67× its performance-core time in time series, audio, Adult
  and Helena, and 2.85–2.89× for Jannis and CIFAR-100 (the core-pinned runs,
  `bench_masks_ecore.csv` against `bench_masks_pcore.csv`; the 27 % is FordA B2). The anchor has no Arm S, so there the
  effect touches the budget only. The two host synchronisations sit between operations the
  pre-registered definition lists, and the input copy moves the same bytes per step in both arms.
  The bound and the placement sample are engineering evidence
  (`docs/paper/drafts/reports/2026-11-30-n3-matching-bias-report.md`;
  `docs/paper/exploratory/w1/`, including `psr-samples.txt`, sampled on 2026-11-30 during the Arm P sweep run
  `p4-sc35-b3-jepa-s0-lrA`, 15 samples at 20 s intervals; denominators from
  `results/throughput_ref.csv`). The shares in §4.3.3 come from W1's core-pinned files,
  `bench_fractions_pcore.csv` and `bench_fractions_ecore.csv`; the report quotes the unpinned
  run's slightly different ones (`exploratory-plan.md` §6b, erratum of 2026-12-03). cap_S is read
  only by Arm S's stop test (`train/loop.py:874`), which is why exploratory analysis E5 (`exploratory-plan.md` §6b) can check the bias exactly from the
  logs.
- **N4, closed by ruling (§4.5.4).** `trajectory_summary` also computes a fourth combination,
  $\kappa = 2$ at $t = 2$, which the pre-registration does not list. At `456537e` the scorecard
  does not print it and discloses that in its header, with three other as-implemented rules. If it
  is ever reported, it is labelled exploratory. The investigator confirmed this rule at the P4
  gate, with A2 (Entry 17), and the final scorecard does not print the combination.
- **N5, closed by disclosure (§4.3.2).** The code also declares divergence on a non-finite global
  gradient norm, before the optimizer step (`train/jepa.py` `train_step`; 02 ruling R10, written
  after the freeze). The pre-registration names only the losses. The check can move a divergence
  about one optimizer step earlier, before damaged weights reach the next loss; it does not change
  which checkpoint is primary.

#### 4.8.3 Anchors by subsection

**Table 6. Where each rule and fact of §3–§4.6 is written down.**

| Where | Pre-registration and amendment 1 | Specifications, ledger, rulings | Code and files |
|---|---|---|---|
| §3.3 | — | EMA not a μ input: 07 D12 | — |
| §3.4 | §7, §13, §16.3 | failure reading 07 D9; $t_{\min}$ 07 D9; synthetic spectra 07 App. A; scope risk 2 | `prereg/mu-v1/degeneracy_report.json` |
| §4 (roles) | §0; §16.4 | delegations: Entries 7, 9; Appendix A.6 | — |
| §4.1.1 anchor | §5 H4 (pr:1045–1046, 1096–1098); §10.3; §10.7; RD-B10 (am1:168–174); amendment 1 cell list | 05 P6; 07 D9, D13; controller ruling C4 | `analysis/secondary.py` `anchor_ok` |
| §4.1.1 gate 3 | §12.2; pr:2322–2325; §10.7 (pr:1970); §11; am1:8, 9, 11, 12, 16 | 05 G3, §5.6; Entries 10, 12; 04 §7.3 (absolute 12) | — |
| §4.1.2 | §4.3 (realised $N$, $p_{\mathrm{tgt}}$) | admission 03 §1b.1 R1–R9; splits 03 §1b.3, §4; tokenizer 01 §2; patch rule 03 §1b.1 R3; mask module 01 §3; multiblock 07 D13–D14, App. B; stream 07 D5 | `p_tgt` in `prereg/mu-v1/cells/*.json` |
| §4.1.3 | §9; §10.1 | 01 §4, §7; `research/constraints.md`; Entries 8, 10; amendment 1 (micro-batch) | — |
| §4.2.1 | — | 07 §0, D14, §6; clean-room audits (§4.7.2) | `jose-melo/drive-vs-decay` at `3176215b2d16`; `uv.lock` (numpy 2.3.5) |
| §4.2.2 | §4.4; §18 | 07 D2, D3, D4, D7; threats C1, C6; exploratory analysis E3 | `decoupling_residual` (predictions CSV); `n_negative_c` (cell files); masks `default_rng(12345)` |
| §4.2.3 | — | 07 D5, D6, §1.1, R5, Flag 6, App. A.1b, D12 | `frac_unstable_rayleigh`; draws `default_rng(0)` |
| §4.2.4 | §13 | 07 D1, D8, D13, App. A.4; r2 W4 (re-derived) | `r_modes`; `unstable_count`, `frac_unstable`, `mu_max` |
| §4.2.5 | §13; §16.3; RD-B8 (am1:224–230) | 07 D9, §8 item 2 | `degeneracy_report.json`; `frac_unstable_eq` |
| §4.2.6 | §6.1; §7; §8 | 07 D11, D13, Flags 23, 29; 04 §7.3 items 2, 3, 5; ≥ 2 scored domains: the investigator's decision, 2026-11-18; threats C4, C7; exploratory analysis E4; r2 W2, W7 | `theta_star_domain`, `h2_predicted_positive`, `pred_factor_scalar` |
| §4.2.7 | §6.2 | 07 D6, D13; G2 rule: closure Q8; G2 pass: Entry 8 | `prereg/mu-v1/smoke_pair.json` |
| §4.2.8 | §8; §10.5; §10.6; §15 part C (the control-C4 row) | 04 §6, §6.1 P1–P13; 07 D10; ruling R-a; threat I2; exploratory analyses E1, E2; r2 W1 | `data_side_only`, `pred_side_only`, `n_modes` |
| §4.3 arms | — | — | `runner/plan.py` `ARMS` (`jepa`, `sup`, `rand`) |
| §4.3.1 | pr:1959–2032; pr:1762–1766; matching pr:2016–2021; augmentation pr:2021–2023; pr:2075–2076; anchor pr:1741, 1765, 1966 | 02 §2.1 | `eval/stage.py` `build_rand_primary`; `analysis/benefit.py` `cell_arm_r_floor` |
| §4.3.2 | schedule pr:1967; validation pr:1977–1994; plateau A15 pr:1995–2002; $W_{\mathrm{ep}}$ pr:1998; caps pr:1970, am1:11; $H_{\mathrm{fix}}$ pr:2003–2008; divergence pr:2009–2012, RD-C2 (am1:248–254) | 02 §1.6, plan ruling R5 | `train/optim.py` `lr_at`, `warmup_steps`, `warmup_epochs`; `train/stopping.py` `PlateauStopper`, `patience_for`; `train/loop.py` docstring l. 85–96; `stopped_by=diverged`; validation draw $j$ uses `rng(2000 + j)` |
| §4.3.3 | pr:1948–1950; pr:2024–2032 (A26); pr:2026–2028; RD-C3 (am1:256–262); A20 pr:1971 | 02 §2.2; red-team ruling 20; N3 report; exploratory analysis E5; the stops as run: Entries 17–19, threat I1 | `runner/sweep.py` `_primary_gpu_s`; `train/stopping.py` `cap_s`, `plateau_decision_epoch`, `compute_cap_stop`, `s_stop_reason`; `train/loop.py` `_stop_reason`; `train/checkpoint.py` `GpuSecondsMeter` |
| §4.3.4 | pr:2034–2054; Q4 pr:2047–2054; "by construction" pr:2043; order pr:2042, 2083–2089; pr:2322–2325; am1:8, 16; RD-C4 (am1:264–270) | ADJ-1b; Q4 gloss | `runner/sweep.py` `select_sweep_lr`; `train/stopping.py` `p_sweep_epochs`, `s_sweep_truncated`; `configs/runs/*.yaml`; the derived layer, `configs/derived/` and `results/derived.csv` |
| §4.4.1 | §10.1, pr:1707–1720; Q4 pr:1720–1725 | — | — |
| §4.4.2 | §10.2, pr:1729–1742 | — | `eval/linear_probe.py`; `eval/lr_select.py` `select_lr` |
| §4.4.3 | §10.4, pr:1780–1815; hybrid simulation pr:1805–1808; power pr:1809–1812; incomplete cells pr:1813–1815; Q3 pr:946–959, 1793–1812; RD-B4 (am1:192–198); RD-A8 (am1:144–150) | — | `analysis/benefit.py` `cell_benefit`, `hybrid_interval`; `analysis/stats.py` `cell_parts`, `hedges_j`; `results/benefit.csv`; analysis id 1 |
| §4.4.4 | pr:1740; pr:2003–2008; RD-C2 | ladder item 3 (05 §5.6) | `analysis/benefit.py` `delta_fix` |
| §4.4.5 | §10.3, pr:1747–1778; kNN pr:1749–1754; attentive pr:1755–1761, RD-A7; audit pr:1767–1778, RD-A2 (am1:112–118), RD-A3 (am1:120–126) | ladder item 2 | `eval/knn.py`; `eval/attentive.py`; `eval/retrieval_audit.py` (mask seeds 1001, 1002; analysis id 8); `analysis/benefit.py` `cell_knn_d`, `knn_rho`, `cell_flagged_k` |
| §4.5 | §10.5, pr:1817–1847; RankMe pr:1830–1834; slopes pr:1840–1844 (early-rank 1840–1842, control C6 1843–1844); count pr:1835–1839; links pr:1845–1847; RD-B2 (am1:176–182) | r2 W3; threat I2; exploratory analysis E2 | `mediators/snapshots.py` `snapshot_steps`, `rankme`, `trajectory_summary`, `ols_slope`, `realized_unstable_count`; spectra by float64 `svdvals` on the CPU; probe set `rng(0)` |
| §4.6.1 | pr:1851–1855; am1:9; Spearman pr:1889–1890; pooled pr:1891–1895; undefined pr:764–780; bootstrap pr:1856–1888, RD-B2, RD-B3 (am1:176–190); ties RD-B9 (am1:232–238) | — | `analysis/stats.py` `spearman`, `pooled`, `analysis_rng`, `resample_cell_draw`, `domain_draws`, `order_band` |
| Table 4, H1 | §5 H1, pr:730–780 (pass 756–758; falsified 760–761, Q2; undefined 764–780); §10.6, pr:1891–1901; RD-B2–B4, RD-B9 | ruling A3 | `analysis/confirm.py` `h1`, `_h1_verdict`, `h1_leverage`; `stats.pooled`; analysis id 2 |
| Table 4, H2 | §5 H2, pr:928–944 (Q1), 946–959 (Q3), 963–999; §10.4, pr:1793–1815; §10.6, pr:1909–1914; RD-B1 (am1:160–166) | r2 W8; ruling A4 | `confirm.h2`, `_h2_verdict`, `predicted`, `true_sign`; `stats.stratified_ba`; `benefit.hybrid_interval`; analysis id 3 |
| Table 4, H3 | §5 H3, pr:1021–1067; Q5 gloss pr:1036–1055; §10.6, pr:1915–1921; RD-B4–B6 (am1:192–214) | — | `analysis/secondary.py` `h3`, `_h3_verdict`, `_interaction_dominated`, `_backbone_order`; `stats.ems_decomposition`; analysis id 4 |
| Table 4, H4 | §5 H4, pr:1069–1103; Q5 gloss pr:1036–1046; §10.5, pr:1840–1847; RD-B7 (am1:216–222) | — | `secondary.h4`, `_link`, `_mediation`; analysis id 5 |
| Table 4, anchor OK | §5 H4, pr:1045–1046, 1096–1098; RD-B10 (am1:168–174) | ruling C4 | `secondary.anchor_ok`; `scorecard.anchor_selection`; analysis id 9 |
| Table 4, H5 | §5 H5, pr:1105–1183 (Q6 1121–1132); §8, pr:1556–1563, 1581–1615 | ruling R-a; Q6 gloss | `analysis/robustness.py` `h5`, `_paired`, `_falsifies`, `_clears`, `deciding_controls`; analysis id 6 |
| Table 4, global gate | §5 H1, pr:736–737; §10.6, pr:1902–1908 | — | `robustness.global_gate`, `disattenuate`; `stats.SPLITS` |
| Table 4, `frac_unstable_eq` | §10.6, pr:1924–1932; RD-B8 (am1:224–230) | — | `robustness.frac_eq`; analysis id 7 |
| Table 4, budget-censored | §10.7, pr:2031–2032 | code note A1 | `analysis/scorecard.py` `budget_censored` (merged after the P4 gate, Entry 18) |
| Table 4, tree | §10.6, pr:1943–1944; RD-B10 (am1:168–174) | 05 §8.1; ruling B3 | `analysis/scorecard.py` `tree_paths`, `TREE_ROWS` |
| §4.6.3 reading notes | Q1 gloss pr:941–944; pr:1941–1942; Q6 gloss | r2 W1, W8; exploratory analysis E1 | W8 example checked with a pure-Python bootstrap, B = 10,000 |
| §4.6.4 | H3: RD-B6 (am1:208–214) against pr:1049–1050, 1063–1064; H4: RD-B7 (am1:216–222) against pr:1075–1080; frozen at G3, am1:104–106 | — | `secondary._h3_verdict`; `secondary.h4` |
| §4.6.5 | pr:1933–1936; planning simulations pr:1937–1944 | exploratory analyses E1–E5 | `docs/paper/exploratory-plan.md` |

---

## Placeholder index

Every placeholder except `[TBD-RESULTS]` was resolved on 2026-11-30 from frozen or append-only
records; none of the resolved values is a training outcome. `[TBD-RESULTS]` was resolved at M7
on 2026-12-06, from the same kind of record, and its value is an engineering measurement
(GPU-hours), not an outcome either.

| Placeholder | Produced by | Where it lands | Status (2026-11-30) |
|---|---|---|---|
| `[TBD-P0: realized p_tgt per multiblock row]` | P0 μ run, `prereg/mu-v1/cells/*.json` | §4.1.2, Table 1, §4.7.1 | resolved: prereg §4.3 |
| `[TBD-P0: δ_dec, n_negative_c per row]` | P0 cell files | §4.2.2, §4.7.3 | resolved: `decoupling_residual` (`prereg/predictions-v1.csv`) and `n_negative_c` (cell files) |
| `[TBD-P0: trigger_fires, n_saturated, saturated_cells, frac_unstable range]` | `degeneracy_report.json` | §3.4, §4.2.5 | resolved: prereg §7, §13 |
| `[TBD-P0: θ*_dom per domain and predicted split]` | `predictions-v1.csv` | §4.2.6 | resolved: prereg §6.1 |
| `[TBD-P0: filed T_b per backbone]` | `predictions-v1.csv` | §4.2.6, §4.7.3 | resolved: prereg §7 |
| `[TBD-P0: r_max, smoke classes, pair or escalation]` | `smoke_pair.json` | §4.2.7, §4.7.3 | resolved: prereg §6.2 |
| `[TBD-P0: P0 wall-clock]` | P0 run log | §4.7.4 | resolved: prereg §17, §18; ledger Entry 6 |
| `[TBD-FREEZE: closure, hashes, tag, timestamps, observed-at-freeze]` | freeze commit and ledger | §4.7.6 | resolved: prereg §3, §18; ledger Entry 6; the tag `prereg-v1` |
| `[TBD-G3: slots, SC variant, tabular drop, H2 scored domains, measured projection]` | gate-3 amendment | §4.1.1, §4.7.1, §4.7.6 | resolved: amendment 1; ledger Entries 10 and 12 |
| `[TBD-RESULTS]` | training | §4.7.6 | resolved at M7, 2026-12-06: `results/budget.csv` (77.062 GPU-h; ledger Entry 21), plus D26's 0.3040 GPU-h (ledger Entry 23, ruling 2), for 77.366 of 300 GPU-h; the ladder was never applied (ledger Entries 15–17, 19, 21) |
