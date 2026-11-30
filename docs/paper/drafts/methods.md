# Draft — Methods (outline §3 and §4.1–§4.2, with the H5 controls)

**Status.** Drafted 2026-11-18, before the gate-1 freeze. Revised 2026-11-30 against the
frozen design: the pre-registration `prereg-v1` (frozen 2026-11-18) and its amendment 1, the
gate-3 grid freeze (`prereg-v1.1`, filed 2026-11-20). Since the first draft, μ has been computed
once on real data, at P0 (2026-11-18, CPU only, train splits only), and its outputs are frozen;
pilot P1 and gates G2, G3 and G4 have passed; and the training grid is in progress (phases
P2–P6, then the final evaluation sweep P7). A second revision the same day applies referee review
r2 (`review-r2.md`); every P0 number it added was re-derived from `prereg/predictions-v1.csv`.
**No benefit, probe or hypothesis outcome appears in this draft**, and none will until the
hypotheses are evaluated, once, after P7. Every number below is one of five kinds, and the kind is stated where it
appears: (i) a published number of the source paper, attributed to it; (ii) a design constant of
the frozen specification; (iii) a data-free computation on the pinned predictor
initialisation, the synthetic test fixtures, or the upstream mask collator, labelled as such;
(iv) a value filed by the frozen pipeline at P0 (a prediction, a control or an audit, never an
outcome), or an engineering measurement that gate 3 froze (timing, memory, epoch caps,
GPU-hours), each with its frozen source; (v) an explicit placeholder, `[TBD-RESULTS]`, known
only after training. The first draft also carried `[TBD-P0: …]`, `[TBD-FREEZE: …]` and
`[TBD-G3: …]` placeholders; all of them are now resolved from frozen files, and the
placeholder index at the end says where each value came from.

**Scope of this draft.** It covers the outline's §3 (background on the μ theory) and §4.1–§4.2
(the grid, the candidate pool, the backbones, the μ pipeline and the freeze), plus the
definitions of the trivial-baseline controls C1–C3 and the side ablations C4–C5 that the same
pipeline files. The arms and matching rules (§4.3), endpoints (§4.4), mediator logging (§4.5)
and statistical plan (§4.6) are drafted separately, in `methods-protocol.md`, and are cited here
by section number. Where §4.1 needs a training value that gate
3 froze (the learning-rate sweep grid, the epoch caps, the micro-batch), it states the value and
its source; the training protocol itself belongs to §4.3.

**Sources.** `docs/architecture/07-mu-estimator.md` (cited as 07, with its decisions D1–D15,
deviations V1–V10 and flags), `prereg/preregistration.md` (prereg),
`prereg/amendment-1-g3-grid-freeze.md` (amendment 1), the P0 outputs the pre-registration
freezes (`prereg/predictions-v1.csv`, `prereg/mu-v1/`), `results/gate-ledger.md` (ledger, cited by entry),
`docs/architecture/03-data.md` §1b (03), `docs/architecture/01-model.md` §1–§4 and §6 (01),
`docs/architecture/05-experiments.md` (05), and the source paper,
Drive-vs-Decay [arXiv:2610.02344, `costa2026drive`], whose equation numbers are used
throughout. Citations follow `[arXiv:ID, bibkey]`. Parenthetical pointers such as "07 D13",
"RD-B8", "Entry 6" or "closure Q8" name the project's specifications and records. They give
provenance and carry no step of the argument; Appendix A.8 maps each family to its file and to the
commit or tag that pins it.

---

## 3. Background: the μ theory

**Notation.** "μ" alone names four different objects in this paper, and the two confirmatory
hypotheses test different ones (§4.2.6), so each object gets its own symbol. Code names appear
only where a reader needs to find the column in the filed predictions.

| Symbol | Object | Filed as | Defined in | Used by |
|---|---|---|---|---|
| $\mu_{k\ell}$ | the stability ratio of data mode $k$ and predictor mode $\ell$, estimated as $r_k\,t_\ell$ | — | Eq. 4; §4.2.4 | the theory |
| $r_k$, $t_\ell$ | the data factor and the predictor factor | `r_modes`; per-draw predictor factors | §4.2.2, §4.2.3 | — |
| $n_{\mathrm{data}}$, $n_{\mathrm{pred}}$ | the valid (non-excluded) data modes and predictor modes | `n_modes` $= n_{\mathrm{data}}\, n_{\mathrm{pred}}$ | §4.2.4 | — |
| $\lvert U\rvert$ | the unstable count: pairs with $\mu_{k\ell} > 1$, averaged over 64 predictor draws | `unstable_count` | §4.2.4 | H1, H4, H5; H3 through its "while H1 holds" clause |
| $f$ | the unstable fraction, $\lvert U\rvert / (n_{\mathrm{data}}\, n_{\mathrm{pred}})$ | `frac_unstable` | §4.2.4 | H2, through $\theta^*_{\mathrm{dom}}$ |
| $\theta^*_{\mathrm{dom}}$ | H2's threshold: the median of $f$ over a domain's primary cells | `theta_star_domain` | §4.2.6 | H2 |
| $T_b$ | the predictor-side scalar of backbone $b$ | `pred_factor_scalar` | §4.2.6 | H3b |
| C1–C6 | H5's controls: dataset size, spectral slope, intrinsic dimension, the data-side-only count, the predictor-side-only count, and the one-epoch rank slope | `c1_log_size`, `c2_spectral_slope`, `c3_mst_slope`, `data_side_only`, `pred_side_only`; C6 from training | §4.2.8 | H5 |

Where a sentence says "μ" without a symbol, it means the theory's quantity in general, never a
statistic that a hypothesis tests.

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
\dot W = -W_p^\top W_p\, W\,\Sigma_{11} + W_p^\top \bar M_2\, W_a\,\Sigma_{X1},
\qquad
\dot W_a = \beta\,(W - W_a),
\qquad
\Sigma_{11} = \mathbb{E}[x_1x_1^\top],\;\; \Sigma_{X1} = \mathbb{E}[x\,x_1^\top],
\tag{2}
$$

where $\bar M_2 = \mathbb{E}[M_2]$ and $\beta$ is the EMA rate. Two features of Eq. 2 make the
whole study possible. The data enter only through two *uncentred* second moments, the context
view against itself and the full input against the context view. The predictor enters only
through $W_p^\top W_p$ and $W_p^\top \bar M_2$. None of these objects needs a gradient, which
is why a quantity built from them can be computed on a CPU before any training.

### 3.2 Drive, decay and the stability ratio

Linearising Eq. 2 around the trivial, collapsed fixed point gives, per mode $i$, a driving
eigenvalue $\gamma_i \in \mathrm{Spec}(\Sigma_{X1}^\top \otimes W_p^\top \bar M_2)$, which
measures how much predictable structure the mask leaves across the visible–masked boundary,
and a decay eigenvalue $\sigma_i \in \mathrm{Spec}(\Sigma_{11} \otimes W_p^\top W_p)$, which
measures the pull back toward the constant solution. Their ratio $\mu_i = \gamma_i/\sigma_i$
governs the mode through the characteristic equation

$$
\lambda^2 + (\beta + \sigma_i)\,\lambda + \beta\,\sigma_i\,(1 - \mu_i) = 0 .
\tag{3}
$$

When $\mu_i > 1$ the constant term is negative, a positive real root exists, and the mode grows
exponentially away from collapse; when $\mu_i < 1$ it decays. The EMA rate $\beta$ multiplies
the constant term without changing its sign, so for a real drive it sets how fast a mode
escapes or dies but not whether it does (the paper's Mechanism 3). Under the paper's
Assumption 3.2 (the two data moments share an eigenbasis, and so do the two predictor
operators) the ratio factorises over pairs of a data mode $k$ and a predictor mode $\ell$,

$$
\mu_{k\ell} \;=\; \frac{c_k}{a_k}\cdot\frac{q_\ell}{p_\ell},
\tag{4}
$$

with $a_k, c_k$ the eigenvalues of $\Sigma_{11}$ and $\Sigma_{X1}$ along data mode $k$ and
$p_\ell, q_\ell$ those of $W_p^\top W_p$ and $W_p^\top \bar M_2$ along predictor mode $\ell$
(the paper's Eq. 7). The unstable set is $U = \{(k,\ell) : \mu_{k\ell} > 1\}$, and under exact
decoupling and a margin condition $|U|$ is the number of unstable Jacobian eigenvalues
(Lemma 3.4). Because eigenvalues of non-symmetric operators can be complex, the paper validates
a real, non-negative, eigenvector-paired form against effective rank,

$$
\tilde\mu_{k\ell} \;=\; \frac{|c_k|}{a_k}\cdot\frac{|q_\ell|}{p_\ell},
\tag{5}
$$

(its Eq. 51), and it warns explicitly that sorting the drive and decay spectra independently
and pairing them by rank "can miscount the unstable directions" (its App. A.4). On its tabular
phase grid the paper reports Spearman correlations of the paired count $|\tilde U|$ with
effective rank of $+0.766$, $+0.897$ and $+0.574$ on aloi, helena and jannis, and of the
coarser rank budget $\tilde r_{\mathrm{tight}}$ of $+0.905$, $+0.906$ and $+0.619$ (its
Table 7).

### 3.3 The published properties under test, and what external validity demands

Three properties make the theory testable outside its home regime. First, the unstable-mode
count tracks the emergent representation rank. Second, $\mu$ factorises into a data-side term
and a predictor-side term (Eq. 4), so $\log\mu_{k\ell}$ is additive in dataset and recipe for
each pair of modes. That additivity does not carry over to the count. $\lvert U\rvert$ compares
each $\mu_{k\ell}$ with 1, and a threshold can create interactions. Take two datasets with data
factors $\{2, 2\}$ and $\{1.2, 1.2, 1.2\}$: against a predictor with the single factor 1 their
counts are 2 and 3, and against one with the factor 0.6 they are 2 and 0, so the ranking of the
datasets crosses with the predictor. What holds at our initialisation is an empirical fact, not
a structural one. Our filed counts are, to within 0.2 % of their variance, additive in log
across dataset and backbone (§4.2.4), so they cannot follow a benefit grid dominated by
interactions. The count in general can, so this is a property of our initialisation, not of the
theory. Third, the
paper presents predictor scale, mask ratio and EMA as mechanisms that shift $\mu$; its Eq. 9
gives $\mu \propto 1/\alpha$ in the predictor's initialisation scale $\alpha$. For the
*initialisation-time count* used here only two of these knobs act: the drive in our estimator
is real by construction (§4.2.3), so by Mechanism 3 the EMA schedule changes the rate of escape
and not the count, and we treat it as a frozen recipe constant rather than a $\mu$ input
(07 D12).

The paper validates the theory as an early-collapse account, across more than 800 Tabular-JEPA
configurations and I-JEPA runs on CIFAR-10/100, STL-10 and ImageNet
[arXiv:2610.02344, `costa2026drive`]. External validity, as tested here, asks it to make two
further leaps at once: to operate on substrates it never saw (UCR/UEA series, SpeechCommands
log-mel spectrograms, new tabular sets under our tokenizers), and to predict a quantity it was
never validated against, namely the frozen-probe benefit of JEPA pretraining over matched
from-scratch training. The mediator chain (outline §4.5, H4) keeps those two leaps separable:
the first is tested by whether $\mu$ ranks the realized early-rank trajectory, the second by
whether that trajectory ranks the benefit.

### 3.4 The scope risk we accept: initialisation-time μ

The source paper's quantitative link between the initialisation-time count and effective rank
is claimed **on tabular data only**. For images, the paper measures its mediating variable
"after predictor equilibration, not at initialisation" (its §7), states that "the
initialisation-time quantity is null on images" and that "no estimator of μ is claimed to
mediate the accuracy gain" (its App. K.2), and reports that the trained predictor's top
eigenvalue $\lambda_{\max}(W_p^\top W_p)$ re-equilibrates to 0.80–1.10 from initialisations
spanning a 500× range (its App. I.8). Our study uses the initialisation-time $\mu$ in every
domain, including the CIFAR-100 anchor and the image-like 8×8 audio token grid, because the
research question is a *pre-flight* gauge and an equilibrated $\mu$ would require training. We
therefore test a quantity whose validity the source paper asserts for one domain and
explicitly disclaims for images. A failure of link L1 on any non-tabular domain is, under this
design, as consistent with "the init-time estimator is the wrong instrument there" as with "the
theory does not transport there", and the paper's discussion must say so (07 D9; prereg §13).

A second consequence of initialisation-time evaluation is specific to our recipes. At the pinned
predictor initialisation (entries $\mathcal{N}(0, 0.02^2)$, §4.2.3) the largest singular
value of $W_p$ lies below $p_{\mathrm{tgt}}$ in every backbone. The typical smallest predictor
factor $t_{\min} = p_{\mathrm{tgt}}/s_{\max}$ at $p_{\mathrm{tgt}} = 0.5$ is about 3.2, 3.9 and 1.9
for B1, B2 and B3 (data-free, 07 D9), so every predictor mode pairs unstably with any data mode
whose $r_k$ exceeds roughly 0.31, 0.26 or 0.53 respectively. On synthetic spectra
(data-free; 07 App. A) the count saturates for flat spectra ($\lambda_i \propto i^{-0.5}$) and
has real dynamic range only when the spectrum decays about as fast as $i^{-2}$; 58 of 108
synthetic cells reach a saturated fraction of at least 0.99. Near saturation the count is
essentially (valid data modes) × (valid predictor modes): it measures dimensions, not
stability, and would rank cells by $N$ and predictor width. Whether real raw-token spectra put
primary cells in that regime was unknown when the design was written; P0 answered it before
the freeze (prereg §7, §13; `prereg/mu-v1/degeneracy_report.json`). Ten of the 24 primary cells
are saturated ($\overline f \ge 0.99$): all six audio cells, the three ElectricDevices cells and
`forda__b2`. No tabular cell is (the tabular maximum is 0.9897), and the primary fractions span
0.7065 to 1. Within each domain the count orders the primary cells almost exactly as the number
of valid pairs does: Spearman($\lvert U\rvert$, $n_{\mathrm{data}} n_{\mathrm{pred}}$) is 1.000,
0.956 and 0.996 for time series, audio and tabular. At our initialisation, then, the primary
statistic is close to a dimension count, and not only in saturated cells: no tabular cell is
saturated, and the tabular correlation is still 0.996. These are properties of μ alone, not of
any benefit. The investigator's decision (the investigator is the study's human author; §4.2.11
names the other roles), taken after reading them and before the
freeze, was to freeze as filed and disclose: no hypothesis, threshold, θ\*, control or
prediction changed (prereg §13, §16.3). *Why not change μ instead:* any change made after seeing
how the counts rank the cells would be a μ chosen with that knowledge, which is exactly what a
pre-registration exists to prevent. A readout that rescales each predictor draw to the paper's
equilibrium scale ($s_{\max} = 1$) is filed beside every cell to show how much of each count is
the initialisation scale; with the same decision it became an exploratory secondary (§4.2.5).

---

## 4. Pre-registered design

### 4.1 The grid, the candidate pool and the backbones

#### 4.1.1 The 24-cell grid

The benefit grid crosses three backbone families with eight datasets in three domains, for
24 cells: time series (FordA, ElectricDevices, PenDigits), audio (SpeechCommands v0.02 with 35
classes, AudioMNIST) and tabular (Adult, Helena, Jannis). CIFAR-100 is a reference cell
outside the grid. It is the theory's home turf in one sense only: the source paper ran its
I-JEPA experiments there, although its quantitative initialisation-time validation is tabular.
Its $\mu$ and its training measurements are reported as context. Its $\mu$ is filed with all
three backbones, but it is trained with B1 and B3 only, in the JEPA arm alone, three seeds each,
at the unswept base learning rate 1e-3; it has no from-scratch arm and no random-init floor
(05 P6; prereg §10.3, §10.7; amendment 1's cell list). It does **not** validate our $\mu$
estimator: the source paper calls the initialisation-time quantity null on images (§3.4), and
the one check of the estimator that the anchor hosts, the smoke pair of §4.2.7, is a sanity check
and nothing more (07 D9, D13). What the anchor can show is narrower. The decision tree's "anchor
OK" qualifier asks whether both anchor cells' early-rank-slope intervals lie above zero (prereg
§5, H4). If they do, our training and mediator pipeline reproduces early rank growth on the data
the source paper trained on. That reduces, but does not rule out, the chance that a failure in
another domain is a fault of our implementation, and the paper does not claim more for it.

Rules fixed at the freeze could still change the grid at gate 3. They read pilot timing (and,
for the tabular feasibility test, measured memory) only, never an outcome (prereg §12.2; 05
G3). A swap rule replaces a primary by the next pre-listed alternate of its domain in two cases
only: a download or parse failure, or a tabular primary that is *infeasible*, meaning that the
budget test below fails even in the cheapest grid that could contain it, or that its
time-capped epoch count is below 50. A degradation rule then walks nine combinations in a
pre-registered order and takes the first that passes a two-threshold budget test: (i) the
projected training matrix at or below 180 GPU-h **and** (ii) the all-in projection, which adds
the learning-rate sweeps and the seed-0 fixed-horizon continuations, at or below 240 GPU-h.
Level 0 is the plan as written: three tabular slots and a three-point sweep {3e-4, 1e-3, 3e-3}.
Level 1 drops the tabular slot with the highest projected cost, which shrinks the grid to 7
datasets and 21 cells, with 6 tabular cells. Level 2 is Level 1 with the two-point sweep
{3e-4, 1e-3}. Within each level SpeechCommands is tried in full (variant A) and then subsampled
(B, a stratified 50% of its train split, then C, 25%), because subsampling keeps every cell while
dropping a slot loses three. Independently of the level, if the measured three-point sweep
estimate for the full grid exceeds 25 GPU-h, the two-point sweep applies at every level. That
estimate is computed once, for the full grid, because each combination has a different sweep
cost and a per-combination comparison could give different answers. If no combination passes,
the pilot-budget trigger fires, and the switch to the fallback question is the investigator's
ruling, never automatic. The thresholds of every hypothesis are unchanged by any of these rules
(confirmed by the investigator). In particular, H2's "fewer than 12 sign-resolvable cells means
underpowered" stays an absolute 12 after a drop. H2 also has a second underpowered condition
that a gate-3 change can trigger: it needs at least 2 scored domains (§4.2.6).

**What gate 3 chose** (amendment 1, approved by the investigator and filed on 2026-11-20; ledger
Entries 10 and 12). Every primary downloaded and parsed, and all three tabular primaries were
feasible, so nothing was swapped. Priced from the pilot's measured rates, the full grid
projected to 131.4 GPU-h for the matrix and 153.9 GPU-h all-in, so the first combination, L0-A,
passed with 48.6 h and 86.1 h of headroom: full SpeechCommands (SC-A, all 84,843 training
clips), all three tabular slots and all 24 cells. The three-point sweep was estimated at 32.4
GPU-h, above the 25 h cut, so the sweep runs at two points, {3e-4, 1e-3}, for every cell and
both arms; the sweep was cut by that rule, not by the level. No domain's filed predictions
over its post-G3 cells are one-sided, so H2 scores at most three domains; how many it does
score depends on outcomes that do not exist yet. The tabular epoch caps come from a time-cap
rule, floor(1.6 GPU-h ÷ the dataset's projected epoch time averaged over the three families),
and gate 3 fixed them at 399 epochs for Adult, 206 for Helena and 91 for Jannis. The other caps
are fixed: 300 epochs for time series, 100 for AudioMNIST, 80 for SpeechCommands and 200 for the
anchor (prereg §10.7). After gate 3, re-tokenizing or re-subsampling SpeechCommands is
prohibited (prereg §11).

After gate 3 the grid can still shrink, but only by a second, smaller ladder that a later phase
gate applies when it projects the study above 240 GPU-h (05 §5.6, frozen at gate 3; prereg
§12.2). Its steps, in order, are to drop the anchor's B3 cell, drop the attentive-probe deltas,
drop seed 0's fixed-horizon re-reads, and skip the optional held-out confirmation. It never
cuts seeds, arms, a domain, a domain's second dataset, mediator logging or the retrieval audit,
and it has no SpeechCommands step, because re-subsampling after gate 3 is prohibited. If the
projection still exceeds 240 h after the whole ladder, the grid finishes if it is at or below
300 h, with the breach disclosed; above 300 h it stops and the investigator rules. Each step is its own
amendment.

#### 4.1.2 The candidate pool

The predictions are filed not for the 24 cells alone but for every row that could ever enter
the grid. The reason is a forking path: if gate 3 swapped in an alternate that had no
prediction on file, one would have to be computed after timing had been seen, reopening the
degree of freedom the freeze exists to close. The pool therefore has 37 rows: the 8 primaries,
the anchor, 11 pre-listed alternates and 17 smoke settings on CIFAR-100 (§4.2.7). $\mu$ is
computed for every non-smoke row with all three backbones and for every smoke row with B1
only, which gives $20 \times 3 + 17 = 77$ filed predictions. The admission rules (03 §1b.1,
R1–R9) were written before any alternate's data had been inspected, using only archive and
OpenML metadata. A row is admitted if the experiment design or T-JEPA's benchmark list
[arXiv:2410.05016, `thimonier2024t`] names it with test $n \ge 1000$, if its counts are
checkable against a keyless primary source, and if its tokenizer and mask follow from the rules
without a free choice; cost and token count are explicitly *not* admission criteria, because
the timing rule at gate 3 is where an expensive row is ejected. One candidate (MNIST in T-JEPA's
tabular list) was not admitted because no source matched its stated row count. Table 1 lists the
grid rows; the alternates are StarLightCurves, Wafer, TwoPatterns, Crop, MelbournePedestrian and
SpokenArabicDigits (time series), SC-B, SC-C and an 11-class view of SpeechCommands (audio), and
Higgs and ALOI (tabular).

**Table 1. Grid rows and the anchor: tokenization, mask and μ dimensions.** $T$ is the token
count, $N$ the dimension of the flattened raw-token vector, $p_{\mathrm{tgt}}$ the expected
target-token fraction. Train / test are our splits, with a validation split held out of train
and never counted in it: a stratified 10% of the published train split for time series and the
anchor (published test kept), the official list files for SpeechCommands (validation 9,981
clips), a speaker-disjoint 8-speaker block for AudioMNIST (4,000 clips; train and test are
disjoint speaker sets too), and for tabular rows a stratified 80/20 train/test split followed by
a 90/10 train/validation split of the 80% (03 §1b.3, §4).

| Row | Domain | Source | Train / test | Tokenizer | $T$ | $N$ | Mask | $p_{\mathrm{tgt}}$ |
|---|---|---|---|---|---|---|---|---|
| FordA | ts | UCR 2018 | 3,241 / 1,320 | patch 16, tail 4 dropped | 31 | 496 | contiguous spans | 16/31 |
| ElectricDevices | ts | UCR 2018 | 8,033 / 7,711 | patch 8 | 12 | 96 | contiguous spans | 0.5 |
| PenDigits | ts | UEA 2018 | 6,745 / 3,498 | patch 1, 2 channels | 16 | 16 | spans, time-aligned | 0.5 |
| SC35 | audio | SpeechCommands v0.02 | 84,843 / 11,005 | 32×32 log-mel, patch 4×4 | 64 | 1,024 | two 4×4 blocks | 0.5 |
| AudioMNIST | audio | AudioMNIST repository | 20,000 / 6,000 (speaker-disjoint) | as SC35 | 64 | 1,024 | two 4×4 blocks | 0.5 |
| Adult | tab | OpenML 1590 | 35,167 / 9,768 | one token per feature, one-hot categoricals | 14 | 88 | random feature subset | 0.5 |
| Helena | tab | OpenML 41169 | 46,941 / 13,039 | as Adult (27 numeric) | 27 | 27 | random feature subset | 14/27 |
| Jannis | tab | OpenML 41168 | 60,287 / 16,747 | as Adult (54 numeric) | 54 | 54 | random feature subset | 0.5 |
| CIFAR-100 (anchor) | image | torchvision | 45,000 / 10,000 | patch 4×4×3 | 64 | 3,072 | I-JEPA multiblock (07 D13) | 0.42589 (realized) |

Adult's $N$ was an expectation from the categories OpenML declares; the realized width,
recorded at preprocessing, is the same 88 (prereg §4.3). The anchor's $p_{\mathrm{tgt}}$ is the
value filed at P0, explained below.

The tokenizer emits raw, unlearned token vectors, shared by all three backbones and by the
$\mu$ pipeline through one hashed module (01 §2). Time series are z-normalised per series and
channel and cut into non-overlapping patches. The three primaries' patch sizes (16, 8 and 1)
are pinned individually (01 §2). A generic rule written for the alternates reproduces all
three: take the largest patch $p$ in {16, 8, 4, 2, 1} with $\lfloor L/p\rfloor \ge \min(12, L)$
patches per channel, and drop the trailing remainder (03 §1b.1, R3). PenDigits, with 8
timesteps per channel, therefore gets 8 tokens per channel and 16 in all. Audio clips are
resampled to 16 kHz, cut to 1.0 s and turned into a 32-bin, 32-frame log-mel spectrogram,
standardised per mel bin with train statistics, which deliberately gives the same 8×8 token
geometry as the CIFAR anchor. Tabular rows become one token per feature: a standardised scalar
for a numeric feature and, for a categorical one, a one-hot vector over the 15 most frequent
train levels plus one pooled slot, with categories coded in the order the OpenML record
declares them so that a subsample cannot renumber them. The mask distribution is part of the
instrument under test, because the drive term measures what the mask leaves predictable, so one
module implements it for the $\mu$ pipeline, for pretraining and for the pretraining validation
loss (01 §3). Time-series masks place contiguous spans covering $\mathrm{round\_half\_up}(0.5\,T)$
timesteps, with span lengths drawn from a Geometric(1/4) distribution conditioned on [1, 8]
(nominal mean 4, analytic mean ≈ 3.11), applied to all channels at once so that a model cannot
copy a co-located visible channel. Audio masks place two non-overlapping 4×4 token blocks, so
exactly half the tokens are targets in every draw. Tabular masks choose exactly
$\mathrm{round\_half\_up}(0.5F)$ of the $F$ feature tokens uniformly, following T-JEPA
[arXiv:2410.05016, `thimonier2024t`]. For time series, audio and tabular rows the context is the
complement of the target, and $p_{\mathrm{tgt}}$ is exact.

The anchor's mask is the I-JEPA multiblock mask as Drive-vs-Decay's own released collator
implements it at an 8×8 grid, quirks included, re-implemented from a description rather than
copied (07 D13–D14): four target blocks at scale 0.15–0.2 with aspect 0.75–1.5, a context block
at scale 0.8–0.9 whose aspect the collator fixes at 1, the context taken as that block minus the
union of the targets, and every context in a batch cropped to the batch's smallest. These
quirks move the realized context fraction far from the nominal 0.85: in the upstream collator
at batch 256 we measured a realized context fraction of about 0.17 and a target-union fraction
of about 0.43 (07 App. B; a data-free measurement of the mask alone). The exact expectation of
the target-union fraction is 0.428373, derived analytically from the collator's size
distribution. The value $\mu$ uses is instead the mean over the pinned 1,024 draws, filed at P0
(the `p_tgt` field of `prereg/mu-v1/cells/*.json`; prereg §4.3): 0.425888 for the anchor with
every backbone, for the mask-ratio setting identical to it and for all ten init-gain rows, and
0.425552 (context ratio 0.4, the smallest in the pool) to 0.431992 (context ratio 0.2) for the
other six mask-ratio settings. The anchor's value lies 0.0025 below the exact expectation, about
one Monte-Carlo standard deviation of a 1,024-draw stream. *Why the stream and not the
expectation:* the data-side mask moments come from the same 1,024 draws, so using their own
target fraction keeps both factors of $\mu$ describing one and the same mask sample (07 D5).

#### 4.1.3 The three backbone families

A backbone family is a complete pinned recipe, namely encoder architecture, embedding width and
predictor proportions, because that is the unit a practitioner adopts and the resolution at
which the time-series transplant study reports its backbone-dependence puzzle
[arXiv:2609.31680, `feng2026joint`]. Encoders and predictors are never recombined across
families; which side of $\mu$ carries any predictive power is tested by the side ablations of
§4.2.8 instead. All three families are trained with the same objective, an EMA-teacher
masked-latent JEPA of the I-JEPA class [arXiv:2301.08243, `assran2023self`], implemented
against the EB-JEPA reference stack [arXiv:2602.03604, `terver2026lightweight`], because that is
the regime in which $\mu$ is derived; a teacher-free objective such as SIGReg
[arXiv:2511.08544, `balestriero2025lejepa`] would confound the external-validity question.

**Table 2. The backbone recipes** (01 §4; prereg §9). $d$ is the trunk width and probe feature
dimension; $d_{\mathrm{pred}}$ the predictor width. Parameter counts are of the built models at
the 64-token cells.

| | B1, Transformer | B2, conv/TCN | B3, MLP-Mixer |
|---|---|---|---|
| Trunk | pre-norm ViT, $d$ = 192, depth 12, 3 heads, GELU, final LayerNorm | width 128, 4 stages × 3 residual blocks, GroupNorm(8); 2D kernel 3×3, 1D kernel 9 (TS dilations 1, 2, 4, 8) | $d$ = 256, depth 8, token-MLP hidden 128, channel-MLP hidden 1,024 |
| Context interface | visible tokens only | full sequence, masked positions replaced by a learned vector | full sequence, masked positions replaced by a learned vector |
| Predictor ($d_{\mathrm{pred}}$, depth, heads) | 96, 6, 3 | 128, 3, 4 | 256, 2, 8 |
| $(d, d_{\mathrm{pred}})$ seen by μ | (192, 96) | (128, 128) | (256, 256) |
| Total parameters | 6,075,072 | 4,199,168 | 6,103,296 |

Every family consumes the tokenizer output identically: a linear embedding to its width (one
shared map for patches, one map per token for tabular features), a learned positional
embedding, and a learned channel embedding for multichannel series. All predictors are narrow
pre-norm transformers with an input projection, a learned mask query at target positions, a
final LayerNorm and an output projection; keeping the predictor in the transformer class keeps
every family inside the parametrisation for which $\mu$'s predictor side is defined. Two
recipe-level asymmetries are stated rather than hidden. B1 drops masked tokens from the context
encoder, as canonical I-JEPA does, while B2 and B3 cannot drop tokens and must fill them with a
learned mask vector, so "family" includes the masking interface. B2's tabular variant convolves
over feature tokens in a pinned column order (numeric columns, then categorical, each in
manifest order), an inductive bias chosen for recipe uniformity, not plausibility. Every probe
and mediator reads the same fixed layer, the mean-pooled terminal feature map of the online
encoder; the EMA teacher only supplies the training targets and the validation loss (prereg
§10.1). The B1 trunk, trained supervised with bf16 mixed precision on 64 tokens, measured
1.12 GiB of peak VRAM at batch 256 and 2.18 GiB at batch 512, against 3.3 GiB usable on the
4 GB card (`research/constraints.md`; 01 §7 derives the JEPA arms' budgets from these two
points); the $\mu$ pipeline itself uses no GPU. The pilot settled the question for the real
recipes: all 50 of its rate runs (every dataset × backbone × arm combination of the grid, plus
the anchor's B1 and B3) fitted the binding batch of 256 in one pass, with a largest peak of
1.83 GiB. Gate 3 therefore fixed the micro-batch at 256 for every cell and arm, so no grid run
uses gradient accumulation (ledger Entries 8 and 10; amendment 1).

### 4.2 The μ pipeline

#### 4.2.1 Specified from the equations, with the released code as an oracle

The released Drive-vs-Decay code (`jose-melo/drive-vs-decay` at commit `3176215b2d16`) could not
simply be transcribed, for three reasons recorded in 07 §0. Its image estimator is not the
estimator the paper validated: it sorts the drive and decay product lists independently, which
the paper says can miscount, while the validated paired form of Eq. 5 is computed by code that
is not in the release. It is built for one pipeline, ViT-embedded image tokens pooled over
positions with a scalar Bernoulli mask, whereas our grid has structured masks over three
modalities. And its image directory is licensed CC BY-NC 4.0, so a port would make our core a
derivative of non-commercial code. We therefore re-derived the estimator from the paper's
equations, pinned every free choice, and run the upstream code only inside a test harness, as
an executable oracle on a fixture on which the two implementations must agree number for number
and on which every intended difference is measured (07 D14, §6).

Whether the specification is complete enough to re-implement was tested separately, by three
independent clean-room implementations written from the specification alone, without reading
the production source, and compared with production on 2026-11-18 (`docs/audits/`). The $\mu$
estimator matched production on all 49,469 cell values of 30 synthetic fixture cells at 12
significant digits (`cleanroom-mu-estimator-2026-11-18.md`; synthetic data only). The
tokenizers matched byte for byte on all 37 pool slugs, plus 8 synthetic tabular manifests
(`cleanroom-tokenizers-2026-11-18.md`). That check read real train arrays but computed no
$\mu$, spectrum or control. The mask samplers matched bit for bit on 32 of the 37 pool rows,
using at every open point the numpy primitive the specification most naturally suggests. The
5 tabular rows matched exactly once the documented call (the first $k$ entries of
`rng.permutation(F)`) replaced `rng.choice` (`cleanroom-masks-2026-11-18.md`). None of the
three found a production defect, and each lists the specification wording it found open. The
reproducibility claim this supports has two tiers. The estimator, the tokenizers and the mask
*distribution* can be re-implemented from the specification. The pinned mask *values* cannot:
the 1,024-draw moments $\rho$ and $P$, their hash and the anchor's realized
$p_{\mathrm{tgt}}$ of 0.42589 depend on numpy's exact random stream, so they are reproduced only
by re-running the hashed mask module under the numpy locked in `uv.lock` (2.3.5). These checks
show that the written specification determines the implementation. They do not show that the
specification reproduces the source paper's estimator; Table 3's oracle comparison addresses
that question.

```mermaid
flowchart LR
    accTitle: The frozen mu pipeline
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

For each dataset row, the data side reads the $n = \min(n_{\mathrm{train}}, 20{,}000)$
train-split rows listed in a hashed index file, tokenizes them, and concatenates each sample's
tokens in token order into $x \in \mathbb{R}^N$, with $N = T \cdot D_{\mathrm{raw}}$ when every
token has width $D_{\mathrm{raw}}$ (07 D2). The second moment is formed in float64 and
symmetrised,

$$
\Sigma = \tfrac1n X^\top X, \qquad \Sigma \leftarrow \tfrac12(\Sigma + \Sigma^\top),
$$

and is deliberately **uncentred**, because Eq. 2's $\Sigma_{11}$ and $\Sigma_{X1}$ are raw second
moments. The data space is the tokenizer output *before any learned layer*, for a reason that
is structural rather than cosmetic: if the data factor were computed on a backbone's embedded
tokens it would carry backbone-specific weights, and the data × predictor separation that H3
tests would fail by construction. The pipeline reads its inputs through a small frozen reader
that checks every file's sha256 against the dataset manifest and has no path to the validation
or test arrays, so $\mu$ cannot see held-out data (prereg §4.4).

The mask enters through its exact moments. From 1,024 mask draws we form the context-keep
mean $\rho = \mathbb{E}[m_1] \in \mathbb{R}^N$ and second moment
$P = \mathbb{E}[m_1 m_1^\top] \in \mathbb{R}^{N\times N}$ as sample means at token level,
expanded to coordinates by repeating each token's bit over its width. Because the mask is drawn
independently of $x$,

$$
\Sigma_{11} = \mathbb{E}[(m_1\odot x)(m_1\odot x)^\top] = \Sigma \odot P,
\qquad
\Sigma_{X1} = \mathbb{E}[x\,(m_1\odot x)^\top] = \Sigma\,\mathrm{diag}(\rho)
$$

hold exactly, so these are Eq. 2's own definitions evaluated under our real mask distribution
rather than an approximation (07 D3). For an i.i.d. Bernoulli($p$) mask they reduce to
$\Sigma_{11} = p\,\mathrm{diag}(\Sigma) + p^2\,\mathrm{offdiag}(\Sigma)$ and
$\Sigma_{X1} = p\,\Sigma$, which is the paper's closed form (its Eq. 10), and a unit test pins
that reduction. Structured masks are the reason the general form is needed: a span or block
mask correlates the keep bits of neighbouring tokens, which is precisely what makes the
pretext task more than interpolation, and the Bernoulli closed form would misstate the
structure that defines the cell. For the anchor's multiblock mask, block sizes and the crop are
drawn once per batch, so each of the 1,024 draws is the first sample of an independently
simulated batch of 256; with the 1,024 draws taken as four consecutive batches instead, the
Monte-Carlo standard deviation of the anchor's mean context fraction would be about 0.028
rather than 0.0014 (07 D3; measured on the oracle collator). Every pool row creates a fresh
generator for its masks (`default_rng(12345)`), so row order cannot change any row's moments.

The data side of each row is therefore a single estimate: one hashed row subsample and one
1,024-draw mask stream. For four primary rows the subsample is 20,000 rows of a larger train
split (SpeechCommands has 84,843 training clips). The spread that each cell files with its count
(§4.2.4) is over the 64 predictor draws only, so the data side's sampling error is not in it.
That matters most where a ranking is decided by small residuals, as in audio (§4.2.4). Threat C1
discloses it, and a second, report-only data-side draw is pre-declared as exploratory analysis
E3 (`exploratory-plan.md`); it cannot change a filed prediction.

The data factor follows Eq. 5's eigenvector pairing. With $(a_k, v_k)$ the eigenpairs of
$\Sigma_{11}$ in descending order (`scipy.linalg.eigh`),

$$
c_k = v_k^\top \Sigma_{X1} v_k, \qquad r_k = \frac{|c_k|}{a_k},
$$

so that each drive $c_k$ stays attached to its own decay $a_k$ (07 D4). On the data side the
specification expected the shared-basis assumption to hold nearly (07 D4: it is exact for a
Bernoulli mask on a unit-diagonal $\Sigma$, and the paper reports a data-side commutator of order
$10^{-4}$ on CIFAR-10 raw patches, its Table 6, a different measure from the one below), and we
measure rather than assume it: every cell files the decoupling
residual
$\delta_{\mathrm{dec}} = \lVert V^\top\Sigma_{X1}V - \mathrm{diag}(V^\top\Sigma_{X1}V)\rVert_F \,/\,
\lVert V^\top\Sigma_{X1}V\rVert_F$ and the number of modes with $c_k < 0$, which a non-symmetric
$\Sigma_{X1}$ under structured masks could in principle produce. The values filed at P0
(`decoupling_residual`, `n_negative_c`) show how far that expectation holds. No primary row and
not the anchor has a negative $c_k$; only the time-series alternate StarLightCurves has one.
The residual, however, is small only on the two all-numeric tabular rows: 0.031 (Jannis) and
0.043 (Helena), then 0.161 (Adult), 0.180 (FordA), 0.215 (ElectricDevices), 0.265
(SpeechCommands), 0.306 (AudioMNIST) and 0.360 (PenDigits), and 0.475 on the anchor. So the
eigenvector pairing is a measured approximation whose quality varies by an order of magnitude
across rows: on the time-series, audio and anchor rows, between about a fifth and a half of
$V^\top\Sigma_{X1}V$ (in Frobenius norm) lies off the diagonal that $r_k$ reads. The residual enters no test; it is filed so that a reader can weigh each row's
$\mu$ by it. Data modes with $a_k \le 10^{-12} a_{\max}$ are excluded and reported, never counted
as unstable (07 D7); known sources are constant features, empty one-hot slots and the anchor's 15
tokens that the multiblock collator never places in the context. At P0 the only primary row with
excluded data modes is Adult (6 of 88), and the anchor excludes 720 coordinates, those 15
tokens × 48 (prereg §18).

#### 4.2.3 The predictor side at initialisation

The predictor side reads the only part of a nonlinear transformer predictor that exists in the
linear model, the product of its two linear maps,
$W_p = W_{\mathrm{out}} W_{\mathrm{in}} \in \mathbb{R}^{d\times d}$ with
$W_{\mathrm{in}} \in \mathbb{R}^{d_{\mathrm{pred}}\times d}$, exactly as the released estimator
does; biases, the transformer blocks between the maps, the mask query and the positional
embeddings are excluded (07 D5). For each backbone, 64 initialisation draws are taken from a
fresh `default_rng(0)` with entries $\mathcal{N}(0, 0.02^2)$, the I-JEPA and upstream
initialisation, and the training code initialises the same two maps from the same distribution
(07 D6). The initialisation scale must be frozen before any real-data $\mu$ exists, because by
the paper's Eq. 9 it is the most powerful predictor-side knob and would otherwise become a
tuning parameter. From the singular values $s_\ell$ of $W_p$ (descending) we form

$$
p_\ell = s_\ell^2, \qquad |q_\ell| := p_{\mathrm{tgt}}\, s_\ell, \qquad
t_\ell = \frac{|q_\ell|}{p_\ell} = \frac{p_{\mathrm{tgt}}}{s_\ell},
$$

where $p_{\mathrm{tgt}}$, the expected target-token fraction pooled over the same 1,024 mask
draws, stands in for $\bar M_2$. That substitution is a convention, not the paper's
definition: the paper's $m_2$ masks the target encoder's $d$ output features, whereas our
targets are token sets (07 §1.1, D5).

The choice of singular values over the eigenvalues that Eq. 4 literally asks for is the most
load-bearing single choice in the estimator (07 R5, Flag 6), so we state it with its cost. The
eigenvalues of $W_p^\top \bar M_2 = p_{\mathrm{tgt}} W_p^\top$ are complex for a
Gaussian-initialised, almost surely non-normal $W_p$, so the literal Eq. 4 is undefined without
a further rule. Eq. 5's modulus $|q_\ell|$ equals $p_{\mathrm{tgt}} s_\ell$ only for a normal
$W_p$, and ours is strongly non-normal at initialisation: in a data-free computation on the
pinned draws its spectral radius is only 0.37–0.42 of $s_{\max}$ (07 App. A.1b). Singular values
agree with the paper's sorted alternative (its Eq. 31), with the released code, and with the
paper's own image-side probe, which formed $\tilde\mu$ from the singular values of a linearised
predictor Jacobian (its App. K.1); and because $p_{\mathrm{tgt}} s_\ell$ and $s_\ell^2$ share one
ordering, pairing and sorting coincide on the predictor side, so the miscounting the paper warns
about cannot occur there. The alternative, applying the data side's Rayleigh-quotient rule to
the predictor, would multiply each $t_\ell$ by the overlap $|\langle u_\ell, y_\ell\rangle|$ between
the left and right singular vectors, whose median at initialisation is 0.04–0.06, about what
two unrelated unit vectors give; we judge that this would measure a random overlap rather than
a drive, but it moves the synthetic fractions from mostly saturated to between 0.002 and 0.49,
so it is filed per cell as a report-only sensitivity readout (`frac_unstable_rayleigh`). The
asymmetry between the data side (Rayleigh quotient in the decay's eigenbasis) and the predictor
side (singular values) is deliberate, and it is a choice.

Two of the paper's guarantees do not transfer to this estimator, and we claim neither. The
upper bound $\mu \le \tilde\mu$ (its Proposition C.4) and the statement that $|U|$ equals the
number of unstable Jacobian eigenvalues (Lemma 3.4) are both proved under exact decoupling with
real spectra, which fails on the predictor side at initialisation and holds only approximately
on the data side, by the filed residuals of §4.2.2. Our count is therefore the
theory's statistic evaluated on our factor estimates, not a certified eigenvalue count; the
paper's own caveat, that "singular values alone cannot decide the stability of $\mathcal J$;
the gap is a non-normality effect" (its Theorem A.2(v)), applies directly. The independence of
the count from the EMA rate (§3.3) also rests on this choice: it holds because the drive is a
real, non-negative magnitude, and with complex eigenvalues $\beta$ would enter through the
paper's Eq. 30 (07 D12).

#### 4.2.4 Composition, exclusion, the ensemble and the unstable count

The two halves meet only in the product. For predictor draw $i$, with $\mathcal K$ the
non-excluded data modes and $\mathcal L^{(i)} = \{\ell : s^{(i)}_\ell > 10^{-12} s^{(i)}_{\max}\}$
the non-excluded predictor modes,

$$
\mu^{(i)}_{k\ell} = r_k\, t^{(i)}_\ell,
\qquad
U^{(i)} = \{(k,\ell) \in \mathcal K \times \mathcal L^{(i)} : \mathrm{fl}(r_k\, t^{(i)}_\ell) > 1\},
$$

where $\mathrm{fl}(\cdot)$ is the IEEE-754 binary64 product rounded to nearest and the
inequality is strict (07 D1). The comparison semantics are pinned to the bit because the counts
are hashed: testing $t_\ell > 1/r_k$ instead rounds differently near the boundary, and the
data-free self-check finds 32 adversarial rows on which the two disagree. Every statistic is
computed per draw and only then aggregated, because the mean of the counts is not the count at
the mean factor (07 D8):

$$
\underbrace{\overline{|U|} = \frac1{64}\sum_{i=1}^{64} |U^{(i)}|}_{\texttt{unstable\_count}\ \text{(primary)}},
\qquad
\underbrace{\overline{f} = \frac1{64}\sum_{i=1}^{64}\frac{|U^{(i)}|}{|\mathcal K|\,|\mathcal L^{(i)}|}}_{\texttt{frac\_unstable}},
\qquad
\underbrace{\overline{\mu_{\max}} = \frac1{64}\sum_{i=1}^{64} \mathrm{fl}\big(r_{\max}\, t^{(i)}_{\max}\big)}_{\texttt{mu\_max}} .
$$

The rest of the paper writes $\lvert U\rvert$ for the filed mean count $\overline{|U|}$ and $f$
for the filed mean fraction $\overline{f}$. On every primary cell the valid predictor modes are
the same in all 64 draws, so $f = \lvert U\rvert / (n_{\mathrm{data}}\, n_{\mathrm{pred}})$
there (checked on the filed values to $5\cdot10^{-13}$). The unstable count $\lvert U\rvert$ is
the primary statistic, fixed by the binding research question and frozen before any GPU run so
that it cannot be chosen after the fact. As rankers, the fraction and the maximum are the two
pre-listed secondaries, reported beside $\lvert U\rvert$ and never promoted to H1's statistic.
The fraction also has a second, separate role: H2's threshold is set on $f$ (§4.2.6), so the two
confirmatory hypotheses test two different summaries of $\mu$. Each cell also files
the count's standard deviation, minimum and maximum over the 64 predictor draws (the data side is
one estimate, §4.2.2), the 64 per-draw counts, and the
counts at thresholds $1 \mp 10^{-6}$, whose difference bounds how many pairs sit close enough
to the threshold for rounding to matter. Exclusion follows the paper's requirement that every
$a_k p_\ell > 0$: a zero-variance mode has $\mu = 0/0$, a hole in the instrument and not an
escape. Because B1's $W_p$ has rank at most 96 in a 192-dimensional space, exactly 96 predictor
modes are excluded in every B1 draw. The thresholds are relative, so rescaling $x$ changes
neither $\mu$ nor the exclusion set.

Several quantities are filed but enter no test. The paper's coarser rank budget
$\tilde r_{\mathrm{tight}} = \min(|\pi_\ell U|, |\pi_k U|, d, N)$ (its Eq. 52) is filed
report-only, because the experiment design pre-lists only the maximum and the fraction as
secondaries and because, on synthetic spectra, it sits at or just below $\min(N, |\mathcal L|)$
at initialisation and is expected to be uninformative. Upstream's independently sorted count,
recomputed on our factors, is filed on the three anchor cells only, so that the size of the
pairing deviation can be read on real data; it is not expected to reproduce upstream's own
recorded anchor count, because that number also carries the other deviations of §4.2.10.

Two structural facts follow from the design and bound what the count can do. By the trace
identity $P_{jj} = \rho_j$ for 0/1 masks, $\sum_k a_k = \mathrm{tr}\,\Sigma_{11} =
\mathrm{tr}\,\Sigma_{X1} = \sum_k c_k \le \sum_k a_k r_k$, so the $a$-weighted mean of $r_k$
is at least 1 and $\max_k r_k \ge 1$ for any mask distribution independent of the data (07 D13,
proof). And at the pinned initialisation the worst-draw $t_{\min} = p_{\mathrm{tgt}}/s_{\max}$
at $p_{\mathrm{tgt}} = 0.5$ is 3.009 for B1, 3.583 for B2 and 1.855 for B3 (data-free, 07
App. A.4), all above 1. Together these imply $|U^{(i)}| \ge |\mathcal L^{(i)}|$ in every draw of
every primary cell, so the count cannot be zero at our initialisation. The argument has one
gap. Relative exclusion of near-null data modes can lower the bound on $\max_k r_k$, and 07
D13 shows this could matter for the anchor only if $\lambda_{\max}(\Sigma)/a_{\max}$ exceeded
about $4\cdot10^4$. Every cell files its $r_k$, so the bound is checked per cell, not assumed. At
P0 it held: $\max_k r_k$ lies between 1.15 (ElectricDevices) and 1.89 (the anchor) on every
primary row and the anchor (the filed `r_modes` of `prereg/mu-v1/cells/*.json`, read for this
revision), and no primary cell has a zero count (prereg §13).

A third fact is empirical, and it bounds what the count can say about interactions (§3.3). We
decomposed $\log\lvert U\rvert$ over each domain's primary cells two ways, by dataset and by
backbone, with one value per cell. The interaction's share of the sum of squares is 0.008 % in
time series, below $10^{-5}$ % in audio and 0.141 % in tabular. The rest splits between dataset
and backbone as 0.926 and 0.074 in time series, 0.650 and 0.349 in tabular, and about $10^{-6}$
and 1.000 in audio. The audio dataset share is that small because both audio datasets have the
same 1,024 valid data modes, so each backbone has the same number of valid pairs on both. Within
audio, then, $\lvert U\rvert$ mostly ranks backbones. Its ordering of the two datasets rests on
the pairs that stay stable, which number 102, 67 and 544 on AudioMNIST and 5, 0 and 346 on
SpeechCommands for B1, B2 and B3, out of 98,304 to 262,144 valid pairs per cell. In time series
the dataset share of 0.926 mostly reflects the number of valid data modes, which there equals the
input dimension $N$ (16, 96 and 496). These values were computed
by us from the filed counts after P0, before any training, and enter no test.

#### 4.2.5 The pipeline trigger and the equilibrium readout

The decision memo pre-commits to abandoning the question if the count is degenerate across the
grid before any GPU run. As ruled before any real-data $\mu$ existed (07 D9, §8 item 2), a
primary cell is *saturated* iff its unrounded $\overline{f} \ge 0.99$ and *zero* iff its
$\overline{|U|} = 0$, and the trigger fires iff all 24 primary cells are saturated or all 24 are
zero. The zero branch is unreachable at our initialisation, up to the per-cell check of
§4.2.4; the saturation branch is
reachable, which is exactly the scope risk of §3.4. A mostly saturated grid fires nothing, but
the distribution of the count is reported before the freeze either way. At P0 the trigger did
not fire: 10 of the 24 primary cells are saturated, none is zero, and the primary fractions span
0.7065 to 1 (`degeneracy_report.json`; §3.4 lists the saturated cells). Beside every cell we
also file the *equilibrium readout*, the same three statistics with each draw's singular values
rescaled to $s^{\mathrm{eq}}_\ell = s_\ell / s_{\max}$, i.e. at the top eigenvalue the paper
reports after training (its App. I.8). It is invariant to the initialisation scale and changes
only the top of the predictor spectrum, not its shape, so it is a readout of how much of each
count is the initialisation scale, not a model of equilibration. It was specified as
report-only. After P0 showed the near-saturation of §3.4, the investigator made its fraction,
`frac_unstable_eq`, an **exploratory secondary**: it is reported with its within-domain and
pooled Spearman correlation with the benefit and a bootstrap interval, labelled exploratory,
with no threshold and no verdict, and it is never promoted (prereg §13, §16.3; the frozen
reading RD-B8 in amendment 1). It still never enters the trigger, the smoke pair, the threshold
of H2 or any hypothesis test. Over the primary cells it spans 0.377 to 0.763, far from
saturation, which is what removing the initialisation scale should do. *Why exploratory and not
more:* it was promoted after its values had been seen, so it cannot carry confirmatory weight.

#### 4.2.6 The predictions derived from μ alone: θ\*, the H2 sign rule and the H3b ordering

H2 asks whether $\mu$'s unstable fraction $f$ predicts the *sign* of the benefit within each
domain. Its threshold is derived from $\mu$ alone and frozen with the predictions (07 D13;
prereg §6.1):

$$
\theta^*_{\mathrm{dom}} = \operatorname{median}\{\,\overline{f}_c : c \text{ a primary cell of dom}\,\},
\qquad
\widehat{\mathrm{sign}}_c = \text{positive} \iff \overline{f}_c \ge \theta^*_{\mathrm{dom}(c)},
$$

over the 9, 6 and 9 primary cells of the time-series, audio and tabular domains. The threshold is
expressed in fraction units because raw pair counts differ by orders of magnitude across
cells. Across the primary cells, $N$ ranges from 16 to 1,024 and the valid predictor modes
from 96 to 256, so a count threshold would decide the small-$N$ domains in advance. The
comparison is $\ge$ because a saturated cell has a fraction of exactly 1.0, so a strict
inequality could predict no positive cell at all.

The threshold is never recomputed: not after the smoke test, and not after a gate-3 swap,
SpeechCommands choice or drop. Gate 3 can therefore leave a domain whose filed predictions over
its post-G3 cells are all one class, all predicted positive or all predicted negative. Such a
domain is excluded from H2 scoring and reported as untestable after G3. A constant prediction
scores balanced accuracy 0.5 whatever $\mu$'s ordering, so the score would carry no evidence
about $\mu$. The trigger is outcome-blind. It reads only the filed predictions and the
post-G3 cell set, and the gate-3 ledger records it before any grid run. The outcome-dependent
case is treated the other way. A domain whose post-G3 predictions are two-sided, but whose
sign-resolvable cells happen to carry only one predicted class, is scored as filed, with
balanced accuracy exactly 0.5. A trigger on resolvability could only ever remove a domain
that would fail, never one that would pass (04 §7.3 items 2 and 5). Separately, the edge rule
excludes a domain whose resolvable cells all share one true sign. After both exclusions,
**H2 needs at least 2 scored domains**. With fewer, it is declared underpowered and never
reported as support (the investigator's decision, 2026-11-18). An excluded domain's resolvable
cells still count toward the absolute 12 (04 §7.3 item 3). Under this rule H2 is a
relative test, whether the cells $f$ places in a domain's upper half benefit and those in its
lower half do not; it does **not** test the theory's absolute boundary $\mu = 1$, which every
primary cell exceeds at our initialisation. Its pass rule is a point threshold on balanced
accuracy, with no interval required, as §4.6 states. An earlier calibration, $\theta^* = 0$ ("any
unstable mode"), was withdrawn before any real-data $\mu$ existed because it predicted
"positive" in all 24 cells and so fixed H2's balanced accuracy at 0.5 in advance (07 Flags 23,
29).

**The filed thresholds and predictions** (`theta_star_domain` and `h2_predicted_positive` in
`prereg/predictions-v1.csv`; prereg §6.1). Each θ\* is the median of the unrounded 64-draw means,
printed here to 12 significant digits:

| Domain | $\theta^*_{\mathrm{dom}}$ | Predicted positive | Predicted negative |
|---|---|---|---|
| time series | 0.984649658203 | ElectricDevices B1, B2, B3; FordA B2; PenDigits B2 (5) | FordA B1, B3; PenDigits B1, B3 (4) |
| audio | 0.999226768812 | AudioMNIST B2; SpeechCommands B1, B2 (3) | AudioMNIST B1, B3; SpeechCommands B3 (3) |
| tabular | 0.874209933811 | Adult B1, B2, B3; Jannis B2, B3 (5) | Helena B1, B2, B3; Jannis B1 (4) |

The 5/4 and 3/3 splits come from the rule, not from the data: with nine values the median is
the fifth of them, and $\ge$ puts that cell on the positive side (`pendigits__b2` and
`jannis__b3` sit exactly at their domain's θ\*), while with six values the median falls between
the third and the fourth, which do not tie here. Ties above the median, such as the three
ElectricDevices cells at exactly 1, do not change the count. Every alternate row carries its own
filed prediction against its domain's θ\*, so a swap would have needed no new prediction; the
anchor and smoke rows carry none. At gate 3 no domain's filed predictions over its post-G3 cells
were one-sided, so no domain is excluded on that ground (§4.1.1).

**Two summaries of μ, which order the cells differently.** H1 ranks cells by $\lvert U\rvert$,
and H2 thresholds $f = \lvert U\rvert / (n_{\mathrm{data}}\, n_{\mathrm{pred}})$. Dividing by the
valid-pair count removes exactly the dimension effect that dominates $\lvert U\rvert$ (§3.4), so
the two summaries need not agree, and on the filed primary cells they agree only loosely. The
within-domain Spearman($\lvert U\rvert$, $f$) is 0.220 in time series, −0.429 in audio and 0.767
in tabular. Audio shows the disagreement most plainly. $\lvert U\rvert$ orders the backbones
B1 < B2 < B3 within both audio datasets and ranks the two B3 cells first and second in the domain,
while $f$ puts both B3 cells below $\theta^*_{\mathrm{audio}}$ and so predicts their benefit
negative. A split confirmatory verdict, with H1 passing and H2 not or the reverse, may therefore
reflect the choice of summary rather than the theory, and the paper reports such a split as a
statement about the summary (threat C7). These agreement values are P0 facts, computed from the
filed predictions before any training. How the two summaries relate to the outcomes is
pre-declared as exploratory analysis E4 (`exploratory-plan.md`).

H3b compares the backbone ordering implied by $\mu$'s predictor side with the backbone main
effect fitted to the benefit grid. The predictor-side scalar is the geometric mean
$T_b = \exp\big(\mathrm{mean}_{i,\ell}\, \log(0.5/s^{(i)}_\ell)\big)$ over a backbone's
non-excluded modes and 64 draws (07 D11). It depends only on the initialisation, so its
predicted ordering is known before any data: the data-free values are 8.88 (B1), 27.1 (B2) and
13.4 (B3), predicting **B2 > B3 > B1**. The values filed at P0 (`pred_factor_scalar`, the same
on every row of a backbone) are 8.87983741426, 27.0868267037 and 13.416195077, the same ordering;
they agree with the data-free values to the printed digits because $T_b$ does not depend on the
data (prereg §7). Note that this is not the order in which the count ranks the backbones: within
every primary dataset $\lvert U\rvert$ orders them B1 < B2 < B3, the order of their valid predictor
modes (96, 128, 256; prereg §8), which is the dimension effect of §3.4. The two pre-registered
backbone predictions of $\mu$ therefore disagree, and a claim about the mechanism of backbone
effects has to say which one it rests on: H3b's ordering by $T_b$, not H1's ordering by
$\lvert U\rvert$ (threat C4).

#### 4.2.7 The anchor and the μ-collapse smoke pair

Before any grid run, two short (75-epoch) CIFAR-100 B1 pretraining runs check that the
implemented $\mu$ separates a configuration that should collapse from one that should not
(prereg §6.2). The pair cannot come from the mask ratio: since $\max_k r_k \ge 1$ for any mask
and B1's $t_{\min} \ge 0.425552/0.166186 \approx 2.56$ in every draw (the lowest pinned
$p_{\mathrm{tgt}}$ among the anchor and its mask-ratio settings, divided by the largest
$s_{\max}$ over B1's 64 draws; the worst draw at the anchor's own $p_{\mathrm{tgt}}$ gives
2.5627), every mask-ratio setting has $|U| \ge 96$ in every draw (§4.2.4; prereg §6.2). It can only come from the predictor scale, as the paper's
Eq. 9 suggests. Ten settings of a gain $g \in \{1, 2.5, 5, 10, 25, 40, 50, 100, 250, 500\}$,
taken from the released tabular phase grid's initialisation scales at or above 0.02, multiply
both predictor maps of the same 64 draws, so that $s(g) = g^2 s(1)$ and the settings differ by
Eq. 9's scale alone. Each setting is classified from its 64 per-draw counts as zero
($|U^{(i)}| = 0$ in all draws), positive ($|U^{(i)}| \ge 1$ in all draws) or mixed; the
collapse-side run uses the zero setting with the smallest $g$ and the escape-side run the
positive setting with the largest $g$. Five order checks that hold for any data are asserted
before the pair is written, and if no setting is zero or a check fails, no pair is selected and
the case is escalated before any GPU time is spent; the grid is not extended after the anchor's
$r_{\max}$ has been seen. P0 filed a pair without escalation (`prereg/mu-v1/smoke_pair.json`;
prereg §6.2). The anchor's $r_{\max}$ is 1.893. The settings $g = 1$, 2.5 and 5 are positive
(fractions 0.9996, 0.429 and 0.0056), every $g \ge 10$ is zero, and none is mixed, so the
collapse-side run (`-mulo`) uses $g = 10$ and the escape-side run (`-muhi`) $g = 5$. This is the
pair that 07 D13's data-free table predicts for any $r_{\max}$ between 1 and 2.84 (2.88–2.90 at
the realized $p_{\mathrm{tgt}}$). That band edge is about 1.5 times the anchor's value, so the
pair hinges neither on the exact $r_{\max}$ nor on the $p_{\mathrm{tgt}}$ correction (prereg
§6.2). A seven-setting mask-ratio grid is filed alongside as a
report-only readout and selects nothing; its fractions span only 0.99757 to 0.99959, the
proof's prediction that the mask ratio barely moves the initialisation-time count.

*How gate G2 reads the pair* (the investigator's decision of 2026-11-18, closure Q8; prereg §6.2). G2
passes iff both runs finish their 75 epochs with finite losses, **and** `-muhi`'s early-rank
slope over epochs 0–5 exceeds `-mulo`'s, **and** `-muhi`'s realized unstable count at epoch 5
exceeds `-mulo`'s. On a failure, up to 10 GPU-h of reserve could go to the smoke test, after
which the investigator would choose between the fallback question and proceeding with G2 recorded as
failed under the source paper's caveat that the initialisation-time quantity is null on images. Each run also logs the
count of its own single torch draw at step 0, which is recorded and never used to re-seed,
because choosing a seed after seeing its $|U|$ would select on $\mu$. G2 passed on 2026-11-20
with no debugging: both runs finished 75 epochs with finite losses, and `-muhi` exceeded `-mulo`
on both statistics (early-rank slope 0.90 against 0.47; realized count at epoch 5, 70 against
20), so the implemented $\mu$ separates the pair in the direction the theory predicts (ledger
Entry 8).

The smoke pair is weaker evidence than its name suggests, for three reasons we stated in
advance and that apply unchanged to the pass above.
It rests on the initialisation-time quantity that the paper calls null on images (§3.4). The
collapse-side setting necessarily has $g \ge 10$, where the mean $s_{\max}$ is at least 15
times the paper's equilibrium value, and the predictor re-equilibrates during training, so
collapse is not guaranteed even at $|U| = 0$. And the trained predictor's final LayerNorm passes
only the output map's factor $g$ through the forward pass, while $\mu$ sees $g^2$ (07 D6). The
pair is therefore a sanity check on the implementation, not a reproduction of the paper's
published phase boundary, which the paper validates on its tabular configurations.

#### 4.2.8 Trivial-baseline controls and side ablations

H5 asks whether $\lvert U\rvert$ predicts benefit better than statistics that need no theory.
Five of its
six controls are CPU quantities computed by the frozen pipeline and filed with the predictions,
so none can be re-tuned once outcomes are visible (prereg §8; 04 §6). The three trivial
baselines are defined as follows.

*C1, dataset size*, is $\log_{10} n_{\mathrm{train}}$, the train-split sample count.

*C2, spectral-decay slope*, is the ordinary-least-squares slope of $\log\lambda_i$ on $\log i$
over ranks $i = 1, \dots, \min(64, \#\{\lambda_i > 10^{-12}\lambda_{\max}\})$, computed on the
eigenvalues of the **centred** (not standardised) covariance $C = \tfrac1n X_c^\top X_c$ of the
very subsample $\mu$ used. It is centred because the uncentred moment is
$\Sigma = C + \bar x\bar x^\top$, whose top eigenvalue for raw pixels is mostly the mean image,
so a slope fitted from $i = 1$ on $\Sigma$ would measure the mean rather than the decay; a unit
test shows that adding a constant of $10^3$ to every coordinate of synthetic data with
$\lambda_i \propto i^{-2}$ leaves the centred slope at $-2.009$ but drags the uncentred one to
$-4.16$. It is not standardised because rescaling each coordinate by its own standard deviation
would describe a geometry $\mu$ never reads and is undefined on zero-variance coordinates. The
rank range is pinned rather than fitted because spectral metrics are known to be sensitive to
estimation choices [arXiv:2608.23182, `arputharaj2026comparative`], and a range chosen after
seeing the spectra would be one more such choice. $\mu$ itself stays uncentred.

*C3, intrinsic dimension*, is the minimum-spanning-tree estimator of IdEst
[arXiv:2606.03338, `mordacq2026idest`], chosen because intrinsic dimension was the most reliable
label-free predictor in a 260-model comparison [arXiv:2608.23182, `arputharaj2026comparative`].
The tree length $L(\mathrm{MST}(X_n))$ grows like $n^{(d-1)/d}$ for points on a $d$-dimensional
set, so a fit of $\log L$ on $\log n$ over subsample sizes gives a slope $m$ and $d = 1/(1-m)$.
It is computed on the raw tokenized 2,048-sample mediator-probe set, with every choice the paper
leaves open pinned (04 §6.1, P1–P13): duplicate rows count once, sizes run from 128 in steps of
128 with the full set included, and eight subsamples per size are averaged in log, the one
deliberate departure from the paper's Algorithm 1, made because a single draw per size left the
control with a seed coefficient of variation of up to 16% and a control weakened by its own
noise would be a strawman. H5 ranks C3 by $m$, which is defined everywhere and orders cells
identically to $d$ wherever $d$ exists.

Two side ablations ask which half of $\mu$ does the work (07 D10). With $\bar t$ the geometric
mean of $t_\ell$ over all valid predictor modes, draws and backbones of the 24 grid cells, and
$\bar r$ the geometric mean of $r_k$ over the grid cells' valid data modes,

$$
\text{C4} = \#\{k : r_k\,\bar t > 1\}, \qquad
\text{C5} = \frac1{64}\sum_{i=1}^{64}\#\{\ell : \bar r\, t^{(i)}_\ell > 1\},
$$

each counting modes of the factor it keeps, not pairs, so that the data-only control does not
re-import the backbone through the predictor width. The sixth control, C6, is a one-epoch
training diagnostic: the ordinary-least-squares slope of centred effective rank (RankMe) over
the five snapshots at epochs 0, ¼, ½, ¾ and 1 of each pretraining run, averaged over the cell's
three JEPA seeds; its definition is frozen here and its values come from the training logs
(prereg §8, §10.5). C6 shares its input with the mediator link L2 of H4 (§4.5): both read the
early rank trajectory of the same runs. When a cell's primary checkpoint falls early, near the
end of warm-up, the benefit endpoint is itself read on that trajectory, so both can correlate with
benefit through the checkpoint rule rather than through what pretraining banked. Threat I2 states
the mechanism, and a sensitivity analysis on the fixed-horizon endpoint is pre-declared as
exploratory analysis E2 (`exploratory-plan.md`). C1, C2, C3 and C4 are dataset-level: each ties
across a dataset's three backbones and is tie-limited within a domain by construction. C5 and C6
are the controls that vary with the backbone; C5 is the CPU one, and so the one that bears on
$\mu$'s backbone-aware axis before any training.

P0 already fixes two facts about these controls, both properties of $\mu$ and the data, not of
any benefit (prereg §8). First, C4 equals 1,024 in all six audio cells, because every data mode
of both audio datasets is unstable against $\bar t$. Its Spearman correlation is then undefined
on the audio domain, and under a ruling by the controller (the AI agent that operated the study;
§4.2.11) written after P0's values had been read and
before any benefit existed (R-a; prereg §15 part C, row C4), the audio domain is dropped from
the $\lvert U\rvert$-versus-C4 comparison for both $\lvert U\rvert$ and C4, which then runs on
time series and tabular only; the comparisons with the other five controls keep all
three domains. *Why drop it for both:* comparing $\lvert U\rvert$ on three domains with C4 on two
would not be a paired comparison. Second, the count sits close to its ceiling,
$n_{\mathrm{data}}\, n_{\mathrm{pred}}$: C5 equals the valid predictor modes in every primary
cell, and C4 equals the valid data modes in every time-series and audio cell, against 81 of 82
for Adult, 21 of 27 for Helena and 49 of 54 for Jannis (`data_side_only`, `pred_side_only` and
`n_modes` in `prereg/predictions-v1.csv`). So within a domain the ranking by $\lvert U\rvert$ is
almost a function of C4 × C5: Spearman($\lvert U\rvert$, C4·C5) is 1.000, 0.956 and 1.000 for
time series, audio and tabular. (Against the valid-pair count it is 1.000, 0.956 and 0.996,
§3.4. The two comparators differ only in tabular, where C4 falls short of the valid data modes.)
The product is not one of the six controls, and H5 compares $\lvert U\rvert$ with C4 and C5 one
at a time, as designed before P0. A product of the two dimension counts could beat each one
alone, so an H5 pass against C4 and C5 does not separate stability from dimension. The
pre-registration's own gloss reads such a pass the other way, as achieved "although" the ranking
is close to the product (prereg §8); we correct that reading here, before any outcome exists,
and the test itself is unchanged. If $\lvert U\rvert$ fails against one of them, this closeness
is the likely reason. To bear on the dimension reading, the paper reports the Spearman
correlation of benefit with $n_{\mathrm{data}}\, n_{\mathrm{pred}}$ beside that of
$\lvert U\rvert$, as pre-declared exploratory analysis E1 (`exploratory-plan.md`; under prereg
§10.6, anything not enumerated in the evaluation specification is exploratory). We state in
advance that $\lvert U\rvert$'s content beyond dimension is supported only if $\lvert U\rvert$
beats that product.

#### 4.2.9 Determinism and provenance

The pipeline is CPU-only, float64 and single-threaded: thread counts for OpenMP, OpenBLAS and
MKL are set to one before numpy loads, the run executes inside a one-thread BLAS limit, and three
explicitly passed generators (subsample, masks, predictor draws) replace any global random
state (01 §6.6). Symmetric eigensolvers run on explicitly symmetrised matrices, files are
iterated in sorted order, and outputs are canonical JSON with sorted keys and twelve significant
digits. Each cell stores its two factors ($r_k$ and the 64 per-draw $t_\ell$) rather than the
up to 786,432 products per draw, which is both smaller and strictly more informative, since the
factor structure is what H3 tests (07 D15). The filed counts, computed in float64 before
rounding, are authoritative; a count recomputed from the rounded factors can differ only for
pairs within about $10^{-11}$ of the threshold. The pipeline costs 0 GPU-hours and 0 VRAM. Its
CPU time was estimated at about 2.5 h single-threaded, pessimistically, because the 25
CIFAR-100 rows simulate the multiblock mask (07 Flag 21). The P0 run took 16 min 3.5 s of wall
clock for the predictions (maximum resident memory 2.51 GB), and the full verification, which
re-hashes the outputs and re-runs the whole pipeline to compare every output byte, took a
further 15 min 51.6 s and reproduced every byte (prereg §17, §18; ledger Entry 6). The same
bitwise re-run passed again on the freeze candidate before the tag, and once more after it from
a fresh clone of the pushed freeze commit (ledger Entry 6). Bit-identical re-runs are claimed on
this machine and BLAS build only. Re-implementation is a weaker claim than re-running; §4.2.1 states which pinned values a
re-implementation can and cannot reproduce.

#### 4.2.10 Deviations from the upstream code and from the paper

Every place where the frozen estimator departs from the released estimator, from the paper, or
from an earlier plan was recorded before any real-data $\mu$ existed. Table 3 lists the
estimator-level deviations against the released `compute_mu_at_init` (07 §5.1). On the oracle
fixture, V2–V6 and V9 vanish by construction. V1 and V10 vanish on the fixture whose
predictor factor is constant (F2), and V1 is measured on the other (F1, 0 against 18). V7 and
V8 do not apply there,
because the fixture has one fixed predictor and uses all of its rows. The fixture therefore
shows that our code agrees with upstream wherever the two are meant to agree.

**Table 3. Deviations from the released estimator** (07 §5.1).

| # | Released code | Frozen estimator | Reason |
|---|---|---|---|
| V1 | drive and decay product lists sorted independently, then divided | eigenvector pairing, $\mu_{k\ell} = r_k t_\ell$ | the paper's validated form (Eq. 5) and its warning that sorting miscounts; on fixture F1 the sorted count is 0 against a paired count of 18 |
| V2 | patch-embedded tokens plus positional embedding, pooled over positions | raw tokens flattened over positions | Eq. 1–2 define $x$ as the encoder input; pooling discards the cross-position structure a token mask acts on; a family-independent data side |
| V3 | scalar Bernoulli mask at the nominal ratio 0.85 (as in the paper's own image μ) | exact moments of the realized mask distribution | Eq. 2's definition; the anchor's realized context is about 0.17, not 0.85 |
| V4 | singular values of $\Sigma_{X1}$, sorted | Rayleigh quotients on $\Sigma_{11}$'s eigenvectors | keeps each drive paired with its decay (App. A.4) |
| V5 | $p_{\mathrm{tgt}} = 1 - \text{context ratio}$ (0.15 at the anchor) | realized expected target fraction (0.42589 at the anchor, filed at P0; §4.1.2) | under multiblock, context and target are not complements; mixing 0.15 with realized context moments would be inconsistent |
| V6 | absolute $10^{-12}$ cut on the product $a_k p_\ell$ | relative $10^{-12}$ cut per factor | scale invariance |
| V7 | the run's single initialisation | mean over 64 initialisation draws | the count is a property of the initialisation distribution |
| V8 | 30 training batches of 128 | $n = \min(n_{\mathrm{train}}, 20{,}000)$ hashed rows; anchor masks from 1,024 independent batches of 256 | Monte-Carlo error of batch-level mask draws |
| V9 | float32 moments, float64 solvers | float64 throughout | determinism |
| V10 | `n_learning`, `frac_learning`, μ quantiles | unstable count and the two pre-listed secondaries | the binding statistic |

Beyond the code, the estimator departs from the paper itself in six ways, each already stated
above with its reason and collected here so that a reader can weigh them together. First,
$p_{\mathrm{tgt}}$ is a token-level convention for the paper's feature-level $\bar M_2$ (§4.2.3).
Second, the predictor side uses singular values rather than the eigenvalues of Eq. 4 or the
moduli of Eq. 5, which forfeits the paper's upper-bound and exact-count guarantees (§4.2.3,
R5). Third, $\mu$ is evaluated at initialisation in every domain, including images, where the
paper disclaims the initialisation-time quantity (§3.4, D9). Fourth, EMA is not a $\mu$ input,
consistent with the paper's Mechanism 3 but narrower than its abstract's list of $\mu$-shifting
mechanisms (§3.3, D12). Fifth, the smoke boundary is probed through the predictor scale rather
than the mask ratio, because $|U| = 0$ is provably unreachable through the mask ratio at our
initialisation (§4.2.7, D13). Sixth, H2's threshold is a within-domain median rather than the
theory's boundary $\mu = 1$ (§4.2.6). Five smaller departures from the project's own earlier
plan are also on record (prereg §15 A′): the anchor's context scale follows the paper's actual
runs, (0.8, 0.9), rather than the shipped configuration's (0.85, 1.0), which is identical at
8×8; the anchor's mask draws come from independent batches; the anchor's $p_{\mathrm{tgt}}$ is
realized rather than upstream's 0.15; $\tilde r_{\mathrm{tight}}$ is demoted from a secondary
to report-only; and the data factor takes the absolute value of $c_k$ and files the count of
negative $c_k$. Two readings of binding text were ruled by the investigator before the freeze and are
recorded as marked glosses: the experiment design's "transcribed from the released code" now
reads "specified from the paper's equations, with the released code as a test oracle", and its
"token-correlation eigenspectrum" for C2 now reads "centred, not standardised, covariance".
One binding sentence was still open at the first draft, the research question's description of
EMA rate, mask ratio and predictor scale as "equivalent knobs on μ" (07 Flag 19a); the phrase is
the research question's paraphrase, and the source paper's own abstract calls them "distinct
mechanisms for shifting μ". It now carries a gloss written as an executor reading (closure
register A57): read it as knobs on the dynamics $\mu$ governs; only mask ratio
and predictor scale move the initialisation-time count, and the EMA rate changes how fast a mode
escapes or collapses, not whether it does (D12). The gloss was frozen as written and pending the
investigator's confirmation, and was confirmed on 2026-11-19 with the other gate-1
confirmations, by the controller under the investigator's explicit delegation rather than by the
investigator item by item (prereg §16.4 item 1; ledger Entry 7). §4.2.11 discloses the
delegation.

#### 4.2.11 Pre-registration and freeze mechanics

The claim that $\mu$ predicts anything before training is only as strong as the evidence that
the predictions were filed first, so the freeze is built to be checked mechanically by a
skeptical reader (prereg §2–§3).

**Who decided.** Three roles recur in this section and in the pre-registration, and a reader
needs to know what each could do. *The investigator* is the study's human author. The investigator
took the design decisions, answered the pre-freeze questions, approved the amendment and ruled at
every gate. *The controller* is the AI agent that operated the study under the investigator's
direction. It ran the gates, the queues and the freeze steps, ruled where a binding text needed a
reading, and twice confirmed items under the investigator's delegation (below). *Executors* are
implementing or documenting agents. Their pins and readings entered the frozen text only once the
controller had accepted them, and they are marked as executor readings (prereg §0). None of the
three could change a filed prediction or a threshold after the freeze. Appendix A.6 lists who
decided what.

**What is frozen.** The frozen code set is computed, not listed by hand: it is the transitive
in-repository import closure of the $\mu$ package (`predict`, `verify`, `reader`, `spectrum`,
`predictor_side`, `aggregate`, `controls`), plus the tokenizer and mask modules, plus every file
under `configs/mu/` and `configs/backbones/`. The closure is obtained by parsing each root file
with Python's `ast` module, never importing it, and resolving every in-repository import,
including imports inside functions, to a file; an import that resolves to no file is an error,
because an import the walk cannot see would be an unhashed dependency. Computing the closure
matters because, for example, the recipe loader that turns the hashed backbone YAML into $\mu$'s
widths and initialisation scale lives outside the $\mu$ directory, and a hand-written list could
silently omit it. At the freeze the closure has 21 files, the same list that P0's run printed,
and their only third-party imports are numpy, scipy, threadpoolctl and PyYAML. No commit between
P0 and the freeze touched them, the dataset manifests or the lock file, so the filed outputs
were produced by exactly the frozen code (prereg §3, §15 part C; ledger Entry 6). The
data-loading layer is deliberately outside the
closure: the bytes $\mu$ reads are pinned by the sha256 hashes in the dataset manifests, and
the preprocessing code is pinned indirectly through each manifest's `prep_version` and
`processed_sha256`. Beyond code, the manifest hashes every dataset manifest, every $\mu$ output
(one canonical JSON per cell, the degeneracy report and the smoke-pair record), the predictions
CSV (77 rows × 31 columns, a pure projection of the cell files), the recipe parameter-count CSV,
and the dependency lock file: 124 hashed paths in all.

**How it is frozen.** A file cannot contain the hash of the commit that contains it, so the
freeze uses three layers, in which hashes certify files, a commit certifies the document, and a
tag certifies the commit:

1. every frozen file and output is hashed into `prereg/MANIFEST-v1.sha256`;
2. the manifest is inlined in the pre-registration document and every placeholder is filled;
3. one commit adds the frozen set, the manifest and the document;
4. an annotated tag `prereg-v1` records that commit's hash, the UTC date and the manifest's
   sha256;
5. the commit and the tag are pushed to a private GitHub remote whose server-side receipt time
   is recorded;
6. the project's gate ledger records the tag, commit, timestamps and the gate-1 checklist.

The freeze took place on 2026-11-18 (ledger Entry 6). The freeze commit is
`8051120b2a9126be18909a6e428120b18c9b2bf3`. The annotated tag `prereg-v1` names it and carries
the UTC date and sha256(`MANIFEST-v1`) =
`dcbe8ea4d158e4360e1441e87f4584b5670620a2acbd2d78f9454091976c99aa`, plus the hash of the
pre-registration document. The commit and the tag were made at 19:22:05Z by the laptop's clock,
which was measured that day at about 328 s behind GitHub's. GitHub's receipt time, the external
timestamp, is **2026-11-18T19:28:02Z** (server) for the freeze commit, and 19:28:05Z for the last
push, the tag. Both come from GitHub's repository activity API rather than from the events list
that the pre-registration named, because that list stayed empty through 20 minutes of polling.
The ledger records this as a deviation of source, not of substance: either list gives a
server-side time for the exact commit the tag names, and either is self-reported, since the
remote is private until publication and GitHub does not keep old events; the raw responses are
archived (ledger Entry 6; prereg §2).

**How a reader verifies it.** `git show prereg-v1` gives the commit and the manifest hash.
Checking out that commit, `sha256sum prereg/MANIFEST-v1.sha256` must equal both the hash in the
tag message and the one printed in the pre-registration, which ties the manifest to the tag and
the document; `sha256sum -c prereg/MANIFEST-v1.sha256` must then pass for every file. Finally,
`uv run --frozen python -I -m jepa_mu.mu.verify`, run from an empty environment (`env -i`) with
only the three thread counts pinned, re-hashes the computed closure, reports any closure file the
manifest omits as unlisted, checks the filed outputs against their own hash list, and re-runs
the full pipeline into scratch space, comparing every output byte (prereg §2). *Why `uv run
--frozen` and `env -i`:* the manifest certifies the lock file's bytes, not what is installed, and
the frozen code pins only the thread counts, so the locked interpreter and libraries and an
environment free of BLAS or CPU-dispatch overrides are what make the re-run the same computation.
Amendment 1 is checked the same way through its tag `prereg-v1.1` and
`prereg/MANIFEST-v1.1.sha256`, which repeats all 124 lines of `MANIFEST-v1` unchanged and adds
14, so the manifests are append-only (ledger Entry 12). The re-run needs the data,
which is not in the repository; the registry rebuilds it from the raw downloads and aborts
unless every processed hash recorded in the committed manifests is reproduced. Bit identity of
the re-run is claimed on the freeze machine only; on other hardware or another BLAS build the
hashes still check, but a re-run may differ in the last bits of a float. A local git timestamp
is evidence, not proof, since a determined forger can backdate a commit; the independent
evidence is the remote's receipt time, and the paper claims no more than that.

**What can change afterwards.** The freeze has two stages. Stage A, at gate 1, fixes the
pipeline, the predictions for the whole pool, the thresholds, the measurement instruments and
the rules later gates may apply, all before any GPU run. Stage B, at gate 3, is the first
amendment: it chooses which filed candidates fill each slot, the SpeechCommands variant and the
run configurations, using timing only and choosing only among rows whose predictions were filed
at Stage A. Every later deviation is its own numbered, append-only amendment with its own
manifest and tag, stating what changed, which pre-listed rule authorised it, and what had been
observed at the time; an amendment filed after partial results is labelled as such and
everything it touches is analysed as exploratory. The document closes with a record of what was
and was not visible at freeze time (prereg §18). *Seen:* the public metadata and the raw and
processed arrays of all 20 dataset rows, the three clean-room checks of §4.2.1, a GPU benchmark
on synthetic tensors, and P0's own outputs for all 77 cells. P0 ran on 2026-11-18 from 14:25:58Z
to 14:42:01Z (laptop clock), and no earlier real-data $\mu$ run preceded it: one attempt the same
minute aborted before the pipeline started and wrote nothing (prereg §15 part C). *Not seen:* any
training run of any arm, any probe fit, accuracy or benefit estimate, any mediator trajectory and
any pilot timing; 0 GPU-hours had been spent. A further set of rule changes was made after P0's
outputs had been written and before the freeze: the investigator's answers to the pre-freeze closure
questions, given before anyone had read an output, and, after the outputs had been read, among
others the exploratory status of the equilibrium readout (§4.2.5) and the C4 ruling of §4.2.8.
Each is listed with what had been observed when it was made (prereg §15 part C), and none moves a
threshold, a filed prediction or θ\*.

**Stage B as filed** (amendment 1; ledger Entries 10 and 12). The investigator approved amendment
1 on 2026-11-20, in the same exchange in which the investigator ruled gate G4's scoop sweep clean (ledger
Entries 11 and 12). The amendment records that it was drafted with P1's measurements visible
and nothing else: no grid run had
started, so no benefit existed. Besides the choice of §4.1.1, it freezes the 26-row cell list
(the 24 grid cells and the anchor's B1 and B3; the row position is each cell's seed identity),
the queue of every phase, the run configurations of P2–P6 with one hash manifest per phase, and
the 30 frozen readings (`analysis.frozen.READINGS`): places where the frozen text admits two
readings, each implemented as its one recommended reading with no switch, so that the choice is
visibly made before any grid data exist. A run configuration freezes every field except the two
values that can only exist mid-grid, the winning learning rate of a cell's final runs (known
after its sweep) and the from-scratch arm's compute cap (known after the JEPA arm's finals).
The runner writes those to a separate derived layer. When a derived file is written, its
sha256 is recorded as one row of a machine-checked record, `results/derived.csv`, together with
the run, the fields, the writer, the time and the hash of the file's inputs; the launch preflight
checks each derived file against its row before the run trains (Appendix D.1.5, check PF07b).
That row is the "ledger record" the pre-registration requires (prereg §10.7; reading RD-C4).
The gate ledger ties the record to each gate: Entries 15 and 16 cite the commits that hold the
derived layer, and from Entry 17 on every phase-gate entry also mirrors sha256(`results/derived.csv`)
and its row count. The amendment's tag, `prereg-v1.1`, names commit `245cfd7`. It was pushed
together with `main` and a new branch at `8578bfd`, a descendant of `245cfd7` that starts
P2, and GitHub recorded that push at **2026-11-20T19:50:30Z** (server), before the first grid
run (ledger Entry 14; Appendix A.1.4).
Two delegations must be disclosed with it. The gate-1 confirmations of prereg §16.4, which the
freeze had filed as written and pending the investigator's confirmation, were confirmed on
2026-11-19 (ledger Entry 7), and the 30 readings on 2026-11-20 (ledger Entry 9). Both times the
investigator delegated the decision to the controller, which took each review page's
recommendation unchanged; the investigator did not review the items one by one. No rejection was
filed, so the amendment-0 route that the freeze reserved for one was never used.

**Compute accounting for the freeze.** P0 is CPU-only: 0 GPU-hours and 0 VRAM of the 300
GPU-hour budget. Before the pilot, the grid was estimated at planning rates; the closure
register's central estimate put the full grid (L0-A) at about 201 h of training matrix and
about 234 h all-in, which would have failed test (i) and moved the choice to subsampled
SpeechCommands (L0-B, about 175 h and 202 h). These were estimates, and gate 3 replaced them with
the pilot's measurements, as designed (prereg §12.2, §18). The pilot itself (P1, with the G2
smoke pair, the 1 h thermal re-bench and the first phase smokes) spent 7.97 GPU-h (ledger
Entry 8). From its measured rates, with a measured thermal discount of 0.906 (sustained over cold
throughput), gate 3 projected the full grid at **131.4 GPU-h** of training matrix, which counts
the pilot's spend, and **153.9 GPU-h** all-in, against the 180 h and 240 h tests, the 240 h
working cap and the 300 GPU-h budget (amendment 1; ledger Entry 10). The longest measured
epoch of a grid run is about 100 s (99.96 s measured; amendment 1). The 110.3 s per epoch that
amendment 1's pricing table gives for SpeechCommands with B3 in the JEPA arm is a thermally
discounted pricing rate, not a measurement. Under the checkpoint rule (at
the first epoch boundary at least 10 min after the previous checkpoint; prereg §10.7) a crash
therefore loses at most about 10 min plus one such epoch of training. Peak
memory is in §4.1.3. These are projections, and each later phase gate re-projects from measured
rates `[TBD-RESULTS: GPU-hours actually spent]`.

---

## Placeholder index

Every placeholder except `[TBD-RESULTS]` was resolved on 2026-11-30 from frozen or append-only
records; none of the resolved values is a training outcome.

| Placeholder | Produced by | Where it lands | Status (2026-11-30) |
|---|---|---|---|
| `[TBD-P0: realized p_tgt per multiblock row]` | P0 μ run, `prereg/mu-v1/cells/*.json` | §4.1.2, Table 1 | resolved: prereg §4.3 |
| `[TBD-P0: δ_dec, n_negative_c per row]` | P0 cell files | §4.2.2 | resolved: `decoupling_residual` (`prereg/predictions-v1.csv`) and `n_negative_c` (cell files) |
| `[TBD-P0: trigger_fires, n_saturated, saturated_cells, frac_unstable range]` | `degeneracy_report.json` | §3.4, §4.2.5 | resolved: prereg §7, §13 |
| `[TBD-P0: θ*_dom per domain and predicted split]` | `predictions-v1.csv` | §4.2.6 | resolved: prereg §6.1 |
| `[TBD-P0: filed T_b per backbone]` | `predictions-v1.csv` | §4.2.6 | resolved: prereg §7 |
| `[TBD-P0: r_max, smoke classes, pair or escalation]` | `smoke_pair.json` | §4.2.7 | resolved: prereg §6.2 |
| `[TBD-P0: P0 wall-clock]` | P0 run log | §4.2.9 | resolved: prereg §17, §18; ledger Entry 6 |
| `[TBD-FREEZE: closure, hashes, tag, timestamps, observed-at-freeze]` | freeze commit and ledger | §4.2.11 | resolved: prereg §3, §18; ledger Entry 6; the tag `prereg-v1` |
| `[TBD-G3: slots, SC variant, tabular drop, H2 scored domains, measured projection]` | gate-3 amendment | §4.1.1, §4.2.11 | resolved: amendment 1; ledger Entries 10 and 12 |
| `[TBD-RESULTS]` | training | §4.2.11 | open until the grid finishes (P6) and the final evaluation sweep (P7) has run |
