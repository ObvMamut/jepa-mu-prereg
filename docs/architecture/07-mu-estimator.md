# 07 — μ Estimator Spec: Reconciling the Paper, the Upstream Code, and Our Pins

**Status:** binding definition of the μ pre-flight gauge for gate 1 (P0). Written
2026-11-09 (Phase 1, Task 2) and revised the same day after red-team round 0 (fix round 1).
Items that only the user can settle are collected, undecided, in §8. It supersedes the estimator text of `01-model.md` §6.3 and the
`mu_modes` field of §6.4. 01 §6.1–§6.2 and §6.5–§6.6 (purpose, inputs, H5 baselines,
determinism contract) stay in force.

**Sources (every passage quoted below was read verbatim):**

- the paper, arXiv:2610.02344v1 (HTML): §3.1–§3.3, §5, §6.2, §7, App. A.4, B.2–B.3, C.7–C.9,
  F.6.3, I.8 and K;
- the upstream code `jose-melo/drive-vs-decay` at commit `3176215b2d16`:
  `image/src/mu_utils.py`, `image/src/masks/multiblock.py`,
  `image/src/models/vision_transformer.py`, `image/configs/cifar100_vits4_ep100.yaml` and
  `tabular/src/collapse_metrics.py`, plus the call site `image/src/train.py` and
  `image/scripts/run.sh`.

**Implemented by:**

- Task 5: the anchor sampler in `masks.py` (D13);
- Task 10: predictor init (D6);
- Task 11: the μ core (D1–D11);
- Task 13: the pipeline outputs (D15).

**Tools:**

- `tools/upstream_oracle.py` writes `tests/golden/upstream_oracle.json`. It runs upstream
  in place as a test oracle (§6).
- `tools/mu_sanity_synthetic.py` is the data-free sanity check (Appendix A). It is a
  non-frozen prototype.

---

## 0. How to read this document (and why it exists)

01 §6 planned to *transcribe* the μ estimator from the released Drive-vs-Decay code.
Reading the paper and the code side by side shows that this cannot work, for three reasons.

1. **The released image estimator is not the estimator the paper validated.**
   - Upstream's `compute_mu_at_init` sorts the drive list and the decay list
     independently, then divides them entry by entry.
   - The paper says this kind of pairing "can miscount the unstable directions" (A.4).
   - The form that tracks effective rank in Table 2 is the eigenvector-paired form
     (Eq. 51). It is computed by code that is **not in the release**: only its output
     column ships, in `results/tabular_phase_grid/*.csv`.
2. **The released code is built for one pipeline.** It works on ViT-embedded image tokens
   pooled over positions, with a scalar Bernoulli mask model. Our grid is time series,
   audio and tabular data, with structured masks and three backbone families.
3. **Licence.** `image/` is CC BY-NC 4.0. Copying it into `src/` would make our core a
   derivative of NC code. It would also be a torch→numpy port, which no one can diff
   mechanically.

So 07 re-derives the estimator **from the paper's equations**, pins every free choice, and
uses the upstream code only as an **executable oracle** (§6). The oracle is a fixture on
which upstream and our estimator must agree number for number, and on which every place
where they *should* differ is recorded with its size.

**Structure.**

- §1 quotes the equations and explains what each one means.
- §2 describes what the upstream code actually does, with file:line references.
- §3 shows the pipeline at a glance.
- §4 is the decision list D1–D15. Each decision has a **Rule**, a **Why**, the equation or
  upstream line it **Mirrors**, and any **Deviation**, which is flagged.
- §5 is the deviation register against upstream and against the plan's defaults.
- §6 is the oracle contract.
- §7 is the implementation contract for Tasks 5, 10, 11 and 13.
- §8 lists the decisions pending the user checkpoint (Task 3), with options, consequences
  and the reviewer's recommendation. 07 pins one option for each until the user rules.
- Appendix A holds the data-free sanity check (plan Task 2 Step 5). Appendix B holds the
  oracle numbers.

**Precedence.** Ambiguities are settled by the project's binding hierarchy: constraints >
decision-memo > research-question > experiment-design > docs. When 07 departs from a
higher document, it says so in a flag.

**Notation.**

| Symbol | Meaning |
|---|---|
| x ∈ ℝᴺ | one sample's raw tokens, flattened (D2); N = T·D_raw |
| Σ = E[xxᵀ] | uncentred second moment of x (D2) |
| m₁ ∈ {0,1}ᴺ | context-keep indicator, expanded from tokens to coordinates (D3) |
| Σ₁₁, Σ_X1 | E[x₁x₁ᵀ] and E[xx₁ᵀ], where x₁ = m₁ ⊙ x (Eq. 2) |
| a_k, v_k | eigenvalues (descending) and eigenvectors of Σ₁₁ — data mode k |
| c_k | v_kᵀ Σ_X1 v_k — the drive of data mode k (D4) |
| r_k | \|c_k\| / a_k — the data factor, or "cross-view retention" (Eq. 7, Eq. 51) |
| W_p | W_out · W_in ∈ ℝ^{d×d} — the predictor's linear path (D5) |
| s_ℓ, u_ℓ, y_ℓ | singular values of W_p (descending) and its left / right singular vectors, W_p = Σ_ℓ s_ℓ u_ℓ y_ℓᵀ — predictor mode ℓ |
| p_tgt | the expected target-token fraction, our convention for M̄₂ = p_tgt·I (D5) |
| t_ℓ | p_tgt / s_ℓ — the predictor factor, or "alignment ratio" (Eq. 31, R5) |
| μ_kℓ | r_k · t_ℓ (D1) |
| U | {(k, ℓ) : μ_kℓ > 1} — the unstable modes; \|U\| is the primary statistic |

---

## 1. The paper, verbatim (arXiv:2610.02344v1)

Each excerpt below is copied from the arXiv HTML, with the LaTeX alt-text rendered as
Unicode. Each is followed by what it means for us.

### 1.1 The linear model and its dynamics (§3.1)

> "Let the input data be represented by a vector x ∈ ℝᴺ … The context encoder f_θ is
> represented by a weight matrix W ∈ ℝ^{d×N}. The target encoder … W_a ∈ ℝ^{d×N}. The
> predictor g_φ is represented by W_p ∈ ℝ^{d×d}."

> **Eq. 1** — L(W, W_p; W_a) = ½ E[ ‖W_p W x₁ − sg(M₂ W_a x)‖₂² ]

> "A context mask yields x₁ ∈ ℝᴺ … zeroing out elements of x by an element-wise
> multiplication with a random binary feature mask m₁. The target encoder receives the
> original input x and a target feature mask m₂ ∈ {0,1}^d is applied to the output of the
> target encoder, as presented in Figure 2. We further consider M₂ = diag(m₂), with
> m₂ⁱ ~ Bernoulli(p_tgt) …"

> **Eq. 2** — Ẇ = −W_pᵀW_p W Σ₁₁ + W_pᵀ M̄₂ W_a Σ_X1, Ẇ_a = β(W − W_a), "where
> Σ₁₁ = E[x₁x₁ᵀ] and Σ_X1 = E[xx₁ᵀ] are data covariance matrices. For the stability
> analysis W_p is taken as given."

*What this means.* The data enter only through two **uncentred** second moments: the
context view against itself (Σ₁₁) and the full input against the context view (Σ_X1).
The predictor enters only through W_pᵀW_p (decay) and W_pᵀM̄₂ (drive). β is the EMA
speed. This is the whole reason μ can be computed before training: none of these objects
needs a gradient.

Note where each mask acts. m₁ masks the *input* coordinates, so a token mask maps onto it
directly (D3). m₂ masks the target encoder's d *output features*, one Bernoulli bit per
feature. A token-level target mask is not literally of that form, so "p_tgt = the expected
target-token fraction" (D5) is our **convention** for M̄₂, not a definition the paper gives.

### 1.2 Drive, decay, and the per-mode ratio (§3.2)

> **Eqs. 4–6** — γ_i ∈ Spec(Σ_X1ᵀ ⊗ W_pᵀM̄₂) (driving operator), σ_i ∈ Spec(Σ₁₁ ⊗ W_pᵀW_p)
> (decay operator), μ_i := γ_i / σ_i (stability variable).

> "each spatial eigenmode i evolves according to the characteristic equation
> λ² + (β + σ_i)λ + βσ_i(1 − μ_i) = 0 … when μ_i > 1, the constant term becomes negative,
> yielding a positive real eigenvalue … the corresponding mode exhibits exponential
> growth."

> **Assumption 3.2** — "Σ₁₁ and Σ_X1 share an eigenbasis, and P := W_pᵀW_p and
> Q := W_pᵀM̄₂ share an eigenbasis."

> **Eq. 7** — "Under Assumption 3.2, the ratio factorizes as μ_kℓ = (c_k/a_k)·(q_ℓ/p_ℓ),
> where a_k, c_k are the eigenvalues of Σ₁₁ and Σ_X1 along data mode k, and p_ℓ, q_ℓ are
> the eigenvalues of W_pᵀW_p and W_pᵀM̄₂ along predictor mode ℓ."

*What this means.* The Kronecker structure turns one huge 2dN-dimensional stability
problem into N·d independent scalar problems, one per pair of (data mode k, predictor
mode ℓ). Each pair grows if and only if its μ_kℓ > 1. Under the decoupling assumption,
μ_kℓ is a product of a data number and a predictor number. That product is the
factorization H3 tests.

### 1.3 Counting unstable modes (§3.3)

> "Let U = {(k, ℓ) : μ_kℓ > 1}."

> **Eq. 8** — rank(W₊(t)) ≤ r_tight := min(|π_ℓU|, |π_kU|, d, N).

> **Lemma 3.4** — "… if every mode with real roots has margin |μ_kℓ − 1| > C′δ², the
> Jacobian keeps exactly |U| unstable eigenvalues throughout."

*What this means.* Under the exact decoupling of Assumption 3.2 (C.6 calls it (A2)) and the
margin condition, |U| is the number of unstable eigenvalues of the Jacobian. That makes it
the theory-native "unstable-mode count", the primary statistic in the binding research
question. Our W_p at init is far from decoupled (D5, R5), so for our estimator |U| is the
theory's count *evaluated on our factor estimates*, not a proven eigenvalue count. r_tight
is a different, coarser statistic: the rank budget.

### 1.4 The masking closed form (§5, Mechanism 2)

> **Eq. 10** — "Σ_X1 = E[x(m₁ ⊙ x)ᵀ] ≈ p_m1 Σ_XX, Σ₁₁ = E[(m₁ ⊙ x)(m₁ ⊙ x)ᵀ], since
> diagonal entries scale as p_m1 but off-diagonal entries scale as p_m1² (since m₁ᵢm₁ⱼ
> appears for i ≠ j)."

*What this means.* For i.i.d. Bernoulli(p) masks, Σ₁₁ = p·diag(Σ) + p²·offdiag(Σ) and
Σ_X1 = p·Σ. Masking shrinks the cross-token (off-diagonal) structure that the decay sees
by an extra factor of p relative to the drive. That is how the mask ratio moves μ. D3
generalizes this to structured masks.

### 1.5 When the scalar criterion is exact, and the singular-value alternative (App. A.4)

> "The per-mode criterion μ_i > 1 … is exact when … (1) the driving operator is
> symmetric … (2) the exact form of Assumption 3.2 holds … Neither condition suffices
> alone. A symmetric driving operator whose eigenbasis differs from that of the decay
> operator has real eigenvalues, but the flow does not split into modes, and **pairing the
> k-th largest γ with the k-th largest σ can miscount the unstable directions**. Conversely,
> a shared eigenbasis does not make the drive real. With M̄₂ = p_tgt I and a scaled rotation
> W_p = sR_θ … q_ℓ = p_tgt s e^{±iθ} is complex."

> **Eq. 30** — for a complex drive, escape iff Re γ_i + β(Im γ_i)²/(β + σ_i)² > σ_i.

> **Eq. 31** — γ̃_kℓ := σ^(k)(Σ_X1)·σ^(ℓ)(W_pᵀM̄₂), μ̃_kℓ := γ̃_kℓ / (a_k p_ℓ), "where
> σ^(k)(A) denotes the k-th singular value of A in non-increasing order … Eq. (31) sorts
> them independently of the a_k and p_ℓ. **It therefore agrees with the eigenvector-paired
> absolute-value form (|c_k|/a_k)·(|q_ℓ|/p_ℓ), which the rank budget of App. C uses, only
> when the two orderings coincide.** For example, Σ₁₁ = diag(2, 1) and Σ_X1 = diag(0.5, 1.5)
> with a scalar predictor give one supercritical mode in the paired form, whose flow
> escapes, and none in Eq. (31)."

*What this means.* Eigenvalues of non-symmetric operators can be complex, so the paper
offers real-valued substitutes. It then warns that sorting two lists independently
mis-pairs modes, and it names the paired form as the one its rank theory uses.

### 1.6 The form validated against rank (App. C.7–C.8; §5 Table 2)

> **Eq. 51** — "The eigenvector-paired absolute-value form μ̃_kℓ := (|c_k|/a_k)·(|q_ℓ|/p_ℓ)
> ≥ 0 is real and non-negative and equals μ_kℓ when c_k, q_ℓ > 0."

> **Eq. 52** — r̃_tight := min(|π_ℓŨ|, |π_kŨ|, d, N), with Ũ = {(k, ℓ) : μ̃_kℓ > 1}.

> Table 7 (Spearman ρ with Erank): r̃_tight +0.905 (aloi) / +0.906 (helena) / +0.619
> (jannis); r̃_loose = |Ũ| +0.766 / +0.897 / +0.574. §5, Table 2: "The metric of interest
> is r̃_tight (Corollary 3.3), computed via the singular-value form μ̃_kℓ." C.8: "We
> therefore report μ̃_kℓ in the main text."

*What this means.* The validated quantity is the **paired** |c|/a · |q|/p of Eq. 51.
§5 calls it "the singular-value form", but C.7 defines μ̃ by Eq. 51, and A.4 explicitly
separates Eq. 51 from the sorted Eq. 31. We follow the definition (C.7) over the label (§5).
This is Flag 1.

> **Proposition C.4** — "With the eigenvector-paired μ̃_kℓ = (|c_k|/a_k)(|q_ℓ|/p_ℓ) one has
> μ_kℓ ≤ μ̃_kℓ, hence U ⊆ Ũ and r_tight ≤ r̃_tight." C.6 lists its assumptions, among them
> "(A2) the exact form of Assumption 3.2 with orthogonal U, V and real spectra … The
> approximate version of the assumption, with small commutators, is not covered here."

> **Theorem A.2(v)** — "Singular values alone cannot decide the stability of 𝒥; the gap
> is a non-normality effect." K.1, on the image estimator: "A magnitude functional
> discards the sign of the drive, and a large singular value can coexist with no growth
> (Theorem A.2(v))."

*What this means.* Eq. 51's |q_ℓ| is the modulus of an eigenvalue of W_pᵀM̄₂ *in a basis
it shares with W_pᵀW_p*. The upper bound μ ≤ μ̃ is proved only when that shared basis
exists exactly. The paper itself warns that a count built from singular values can say
"unstable" where nothing grows, and it names non-normality as the reason. Both caveats
apply to us (D5, R5).

### 1.7 The two mechanisms we lean on (§5)

> **Eq. 9** — "μ(α) = γ(α)/σ(α) ∝ α/α² = 1/α … To guarantee the supercritical regime
> (μ ≫ 1), one must initialize the predictor with a sufficiently small variance."

> **Mechanism 3** — "β multiplies the constant term without changing its sign, so for a
> real drive spectrum it cannot decide whether a mode escapes; it acts as a timescale
> separator."

### 1.8 At initialisation versus after equilibration (§3.3, §6.2/§7, F.6.3, I.8, K)

> §3.3, after Lemma 3.4: "Quasi-staticity of the predictor near the collapsed set is
> therefore a consequence of the initialisation scale rather than of a learning-rate
> choice."

> F.6.3: "the sign of the leading eigenvalue of the frozen-predictor Jacobian of Eq. (3) at
> initialisation classified escape against collapse in 104 of 104 runs at equal learning
> rates."

> §7 (Limitations): "The criterion is proven in the linear regime, while its extension to
> images is an empirical prediction whose mediating variable is measured after predictor
> equilibration, not at initialisation (Section 6.2, Appendix K); **the quantitative
> relation between the initialisation-time budget and the effective rank is claimed on
> tabular data only.** … Finally, μ = 1 is a local initialisation criterion."

> K.1: "The estimator of Section 5 reads the predictor's two linear maps, which are
> initialised identically with and without the diagonal bias, so on images it cannot see
> the intervention." K.2: "the initialisation-time quantity is null on images … No
> estimator of μ is claimed to mediate the accuracy gain."

> I.8: "in the trained system, λ_max(W_pᵀW_p) re-equilibrates to 0.80 to 1.10 from
> initialisations spanning a 500× range."

*What this means.*

- The theory and its tabular validation are **initialisation-time** statements.
- For images, the paper explicitly does **not** claim that the init-time estimator
  mediates anything.
- After training starts, the predictor's scale is forgotten: it re-equilibrates to an
  O(1) top eigenvalue.

This drives D9 and the scope risk recorded there.

---

## 2. What the upstream code actually does (`3176215b2d16`)

All references are `path:line` at commit `3176215b2d16`. Excerpts are short and quoted
for identification only; no upstream code is committed (D14).

### 2.1 `image/src/mu_utils.py::compute_mu_at_init` (lines 123–229)

| Step | Line(s) | What it does |
|---|---|---|
| data | 149–152 | `x = module.patch_embed(imgs)` then `x = x + pos`: **embedded** tokens, including the fixed sin-cos positional embedding |
| Σ | 160–165 | `Sigma_XX = (Z_flat.T @ Z_flat) / Z_flat.shape[0]` over tokens **pooled across positions**: D×D, uncentred, float32 |
| masks | 167–169 | scalar `p = context_ratio`; `Sigma_11 = p*diag + p**2*offdiag`; `Sigma_X1 = p * Sigma_XX` (Eq. 10 exactly) |
| predictor | 173–177 | `W_p = W_proj @ W_embed` (predictor_proj · predictor_embed weights, biases ignored); `WpTWp = W_p.T @ W_p` |
| data spectra | 179–181 | `eig_Sigma_11 = eigvalsh(Sigma_11)`; `eig_Sigma_X1 = sqrt(eigvalsh(Sigma_X1.T @ Sigma_X1))`, i.e. the **singular values** of Σ_X1 |
| predictor spectra | 183–192 | `eig_WpTWp = eigvalsh(WpTWp)`; `target_ratio = 1.0 - context_ratio`; `eig_WpT_M2 = target_ratio * sqrt(eig_WpTWp)` = p_tgt·s_ℓ |
| products | 187–197 | `sigma_all = outer(eig_Sigma_11, eig_WpTWp)`, `gamma_all = outer(eig_Sigma_X1, eig_WpT_M2)`, flattened |
| pairing | 199–200 | `sigma_all.sort(descending=True)` and `gamma_all.sort(descending=True)`, **independently** |
| validity | 204–208 | `valid = sigma_sorted > 1e-12` (absolute); invalid μ set to `inf` |
| outputs | 210–224 | `n_learning = (finite_mu > 1.0).sum()`, `n_total`, `frac_learning`, quantiles `mu_25/50/75`, `mu_mean` |

`train.py:336–347` calls it once, at `start_epoch == 0`, with
`context_ratio = (enc_mask_scale[0] + enc_mask_scale[1]) / 2.0` (line 340) and
`num_batches=30`. There is no EMA argument anywhere in the function signature
(lines 123–132).

**Upstream's own recorded numbers.** In
`results/cifar_stl/100ep/cifar100/standard_seed0_metrics.json`, for the CIFAR-100
ViT-S/4 standard predictor at init:

| n_modes | n_total | n_learning | frac_learning |
|---|---|---|---|
| 147,456 | 147,072 | 1,507 | 0.0102 |

So upstream's *sorted* count at init is far from saturation. Appendix A.1 explains why ours
is not.

### 2.2 The tabular code is a third form

`tabular/src/collapse_metrics.py:180–182` forms every triple (data eigenvalue i, predictor
singular value j, cross eigenvalue k):

- `sigma_ijk = lambda_data_i * sv_j**2`;
- `gamma_ijk = lambda_cross_k * sv_j * mask_density`;
- the worst case is the maximum μ (line 191).

`mask_density` is the **realized** target fraction in
`mask_density = target_mask.mean().item()` (`tabular/experiment_1.py:220`), but the
**context** fraction in `tabular/experiment_2.py:360–365` (`sum(m.shape[1] for m in
masks_enc) / …`). So upstream's two tabular experiments do not even agree on which mask
fraction plays p_tgt. The tabular covariances are also **centred**: `masked_centered =
masked_context - masked_context.mean(dim=0, …)` and `batch_centered = batch -
batch.mean(…)`, divided by B − 1 (`tabular/src/collapse_metrics.py:325–334`), whereas the
paper's Eq. 2 and C.12 use uncentred second moments (D2). This form is neither Eq. 7, nor
Eq. 31, nor Eq. 51. The r̃_tight values behind Table 2 ship only as the
CSV column `tjepa/rc_r_tight_abs`; the code that produced them is not in the release.

### 2.3 The anchor mask: `image/src/masks/multiblock.py::MaskCollator`

These are the semantics D13 replicates, quirks included, because the paper's CIFAR runs
trained on exactly this distribution.

- **Block sizes are per batch, from two separate draws.** Each batch seeds a fresh
  generator with the step counter (`seed = self.step()`, `g.manual_seed(seed)`, lines
  45–52, 114–116). It then calls `_sample_block_size` **twice** on that generator, in this
  order:
  1. the target (pred) size, with `scale=self.pred_mask_scale` and
     `aspect_ratio_scale=self.aspect_ratio` = (0.75, 1.5) (lines 117–120);
  2. the context (enc) size, with `scale=self.enc_mask_scale` and the aspect **fixed** at
     `aspect_ratio_scale=(1., 1.)` (lines 121–124). The config's aspect range never
     reaches the context block.

  Each call draws its **own** `_rand = torch.rand(1, generator=generator)` (line 55). Within
  one call, that single draw sets both the scale and the aspect of that block (lines
  57–62). Sizing is `max_keep = int(H*W*mask_scale)` (59),
  `h = int(round(sqrt(max_keep * aspect_ratio)))` and
  `w = int(round(sqrt(max_keep / aspect_ratio)))` (64–65), followed by two guards,
  `while h >= self.height: h -= 1` and `while w >= self.width: w -= 1` (66–69).
- **Positions are per sample.** They come from the global torch RNG as
  `top = torch.randint(0, self.height - h, (1,))` and the same for `left` (lines 86–87).
  The upper bound is exclusive, so **the last row and last column are never covered** by
  any block at 8×8. Each sample draws its 4 target blocks first (lines 132–136), then its
  context block (147–150).
- **The context is the enc block minus the union of the 4 target blocks**
  (`allow_overlap: false`, so `acceptable_regions` = the 4 target complements, line 139).
  A block is accepted only if **more than** `min_keep` tokens survive
  (`valid_mask = len(mask) > self.min_keep`, line 95), i.e. at least 5; otherwise a new
  position is drawn.
- **Relaxation drops the last-sampled target first.** After every 20 consecutive
  rejections, `tries` grows by one (lines 96–100). `constrain_mask` multiplies by
  `acceptable_regions[k]` only for `k < len(acceptable_regions) - tries` (lines 76–79), so
  the constraint keeps target regions 1 … 4 − tries and drops the **last-sampled** ones
  first. The target blocks themselves are never changed. A relaxed context can therefore
  overlap a target; without relaxation it never does.
- **Every context mask in a batch is cropped to the batch minimum** with
  `cm[:min_keep_enc]` (line 156), which keeps the lowest raster indices. The target masks
  get the same crop (line 153), but it is a no-op: every target block in a batch has the
  same h·w tokens, and targets are never constrained.

**Measured upstream behaviour at 8×8 (oracle, Appendix B):**

- at the anchor's enc scales the enc block is **always 7×7** (aspect 1, and
  int(64·0.8) = 51 → round(√51) = 7);
- target blocks are 3×3 or 4×3;
- realized context fraction: **0.18** at batch 128, **0.17** at batch 256, from about 0.33
  before the batch crop;
- realized target-union fraction: **0.43**;
- 15 of 64 tokens are never context and never target;
- 0 relaxations occurred in 10,240 draws at the anchor. Smaller enc scales relax
  constantly, and the smoke grid's realized context collapses toward the 5-token floor
  (D13, Appendix B).

**Config.** The paper's CIFAR runs override the shipped yaml:

- `image/scripts/run.sh:35` (`cifar_cell`) passes predictor depth 4 and enc mask scale
  `0.8 0.9`, through `train.py:742–745`. The shipped `cifar100_vits4_ep100.yaml` says
  (0.85, 1.0) and depth 6.
- All other mask constants are as shipped: pred scale (0.15, 0.2), aspect (0.75, 1.5),
  `num_enc_masks` 1, `num_pred_masks` 4, `min_keep` 4, `allow_overlap` false, patch 4,
  crop 32, batch 128.

### 2.4 Predictor initialisation (`image/src/models/vision_transformer.py`)

- `predictor_embed = nn.Linear(embed_dim, predictor_embed_dim, bias=True)` (line 212).
- `predictor_proj = nn.Linear(predictor_embed_dim, embed_dim, bias=True)` (line 229).
- `_init_weights` (lines 244–248): `trunc_normal_(m.weight, std=self.init_std)` with
  `init_std=0.02` (line 208), and bias set to constant 0.
- `trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.)` (`image/src/utils/tensors.py:37`)
  truncates at **absolute** ±2, which is 100σ at std 0.02. The truncation is therefore
  inactive, and the distribution is N(0, 0.02²) in effect.
- `fix_init_weight` (lines 236–242) rescales only `attn.proj` and `mlp.fc2` inside the
  predictor blocks. It never touches the two linear maps that μ reads.

### 2.5 EMA

The config has `ema: [0.996, 1.0]` (`cifar100_vits4_ep100.yaml:48–50`). The schedule is
linear over `ipe*num_epochs*ipe_scale` steps (`train.py:287–288`). This is identical to our
02 §1.4 pin (D12).

### 2.6 Licence

`image/LICENSE` is CC BY-NC 4.0; `tabular/LICENSE` is MIT (D14).

---

## 3. The estimator at a glance

```mermaid
flowchart LR
    subgraph DATA["Data side (per dataset; family-independent)"]
        X["raw tokens, train split<br/>n = min(train_n, 20000), rng(0)<br/>flattened x ∈ ℝᴺ (D2)"] --> S["Σ = XᵀX / n<br/>uncentred, float64"]
        M["masks.py, 1,024 draws<br/>anchor: 1 per independent batch<br/>rng(12345) (D3, D13)"] --> MM["ρ = E[m₁], P = E[m₁m₁ᵀ]<br/>p_tgt = E[target fraction]"]
        S --> S11["Σ₁₁ = Σ ⊙ P<br/>Σ_X1 = Σ · diag(ρ)"]
        MM --> S11
        S11 --> EIG["scipy eigh(Σ₁₁) → a_k, v_k<br/>c_k = v_kᵀ Σ_X1 v_k (D4)<br/>exclude a_k ≤ 1e-12·a_max (D7)"]
        EIG --> R["r_k = |c_k| / a_k"]
    end
    subgraph PRED["Predictor side (per backbone; data-free)"]
        I["64 init draws, rng(0)<br/>W_in, W_out ~ N(0, 0.02²) (D6)"] --> WP["W_p = W_out · W_in"]
        WP --> SV["scipy SVD → s_ℓ<br/>exclude s_ℓ ≤ 1e-12·s_max (D7)"]
        SV --> T["t_ℓ = p_tgt / s_ℓ<br/>(D5; R5: singular values)"]
    end
    R --> MU["μ_kℓ = r_k · t_ℓ (D1)<br/>exact fl(r·t) > 1 count, per draw"]
    T --> MU
    MM -. p_tgt .-> T
    MU --> AGG["per-draw stats, then mean / SD / min / max (D8)<br/>secondaries, ablations C4/C5 (D10), H3b scalar (D11)"]
    AGG --> OUT["per-cell canonical JSON<br/>stores r and per-draw t (D15)"]
```

Why two independent halves: the data half never sees the backbone, and the predictor
half never sees the data, apart from the scalar p_tgt. That separation *is* the
factorization H3 tests. It also makes the pipeline cheap, because 8 datasets × 1 data
side + 3 backbones × 1 predictor side compose into all 24 cells.

---

## 4. Decisions D1–D15

### D1 — Mode form and the primary count

- **Rule.**
  - μ_kℓ = r_k · t_ℓ, with r_k = |c_k|/a_k (D4) and t_ℓ = p_tgt/s_ℓ (D5, R5).
  - Pairs are formed by **eigenvector pairing** on the data side: data mode k keeps its
    own a_k and c_k. Every non-excluded data mode k is combined with every non-excluded
    predictor mode ℓ.
  - U = {(k, ℓ) : μ_kℓ > 1}, with **strict** inequality.
  - `unstable_count` = |U|, the primary statistic (aggregated over draws by D8).
  - **Exact comparison semantics.** "μ_kℓ > thresh" means the IEEE-754 binary64 product
    `r[k] * t[l]`, rounded to nearest, compared strictly with `thresh`. That is
    bit-for-bit what `(r[:, None] * t[None, :] > thresh).sum()` computes. The count is
    computed without materializing r ⊗ t, by any algorithm that reproduces that number
    exactly (§7). It is **not** the same as testing t_ℓ > thresh / r_k, which rounds
    differently near the boundary (Appendix A's self-check finds 32 adversarial rows where
    the two disagree).
  - **Pre-listed secondaries** (experiment-design §2: "max μ, fraction μ > 1"), reported
    and never promoted: `mu_max` = max μ_kℓ, and `frac_unstable` = |U| / (number of
    non-excluded pairs).
  - **Report-only, not a pre-listed secondary:** `r_tight_tilde` = min(|π_ℓU|, |π_kU|,
    d_fam, N) (Eq. 52). It does not enter the pipeline trigger (D9).
  - The threshold audit (01 §6.4) counts at thresh = 1 − 1e-6 (`_eps_lo`) and 1 + 1e-6
    (`_eps_hi`), with the same exact semantics.
- **Why.**
  - This is the form the paper validated against rank (Eq. 51, Table 2/7). A.4 names it
    as the form the rank theory uses.
  - |U| is the theory's unstable-mode count, the binding question's "#{i : μᵢ > 1}".
    Lemma 3.4 makes it the exact number of unstable Jacobian eigenvalues only under exact
    decoupling (C.6's (A2)) and a margin condition. Our predictor side is far from
    decoupled at init (D5, R5), so the count is the theory's statistic evaluated on our
    factor estimates, not a certified eigenvalue count. Table 7 calls the paired count
    r̃_loose and reports ρ = +0.77 / +0.90 / +0.57 against effective rank.
  - log μ_kℓ = log r_k + log t_ℓ is additive. H3's factorization test and the C4/C5
    ablations (D10) need that additivity.
  - The exact semantics are pinned because the count is hashed at gate 1: two correct
    implementations must not differ by one pair at a rounding boundary.
- **Mirrors.** Eq. 7 (structure), Eq. 51 (absolute values on the data side), Eq. 52
  (report-only), and Lemma 3.4 (why |U| is the count, under its assumptions).
- **Deviation.** Upstream sorts the product lists independently (`mu_utils.py:199–200`).
  That is **neither** Eq. 31, which sorts the *factor* spectra, **nor** Eq. 51. A.4 says
  sorting "can miscount the unstable directions".
  - The plan's D1 made the sorted form a pre-listed secondary *only if* Eq. 31 was the
    validated form. It is not, so the sorted count is **not** a secondary. Upstream's
    pairing is recorded as deviation V1 (§5), and its size is measured on the oracle
    fixture: upstream sorted count 0 against our paired count 18 on F1 (Appendix B).
    Whether to also file upstream's sorted count on the anchor, report-only, is §8 item 3.
  - `r_tight_tilde` was a pre-listed secondary in round 0. experiment-design §2
    (lines 86–87) pre-lists only max μ and fraction μ > 1, so it is demoted to
    report-only. It is the paper's headline validated statistic, so it is still filed.
    Appendix A shows it sits at, or a hair below, min(N, L_valid) at init in every
    synthetic cell, so it is expected to be uninformative here. Flags 1, 2.

### D2 — Data space

- **Rule.**
  - x is the tokenizer output, before any learned embedding: the T tokens are
    concatenated in token order into x ∈ ℝᴺ, with N = Σ over tokens of the token width
    (= T·D_raw when every token has width D_raw). The CIFAR anchor has
    N = 64·48 = 3,072.
  - Samples: n = min(train_n, 20,000) from the **train split**, drawn with `rng(0)`, as
    01 §6.2 and 03 §5.1 specify. 01 §6.2 calls this sample count "N". 07 follows the
    paper instead: N is the dimension of x and n is the number of samples.
  - Σ = XᵀX / n, **uncentred**, float64, then symmetrized as (Σ + Σᵀ)/2.
  - `DataSide.lam` holds the eigenvalues of Σ in descending order, from
    `scipy.linalg.eigh(S, eigvals_only=True)` with S the symmetrized Σ (§7). They feed the
    H5 spectral-slope baseline (01 §6.5).
  - Caveat on `lam` (Flag 19f). Because Σ is uncentred, a non-zero data mean shows up as
    one large top eigenvalue (for raw pixels, the mean image), and that shifts C2's
    fitted slope. experiment-design §5 (line 179) calls C2's input the "token-correlation
    eigenspectrum", which suggests a centred, standardized matrix. 07 keeps `lam` = eig(Σ)
    until the user rules (§8 item 9), and C2 must state which matrix it used.
- **Why.**
  - The paper's x is the encoder's input, and its Σ's are raw second moments E[·], not
    covariances (Eq. 2).
  - Keeping the data side before any learned layer makes it **family-independent**
    (01 §1, §4.2). Otherwise the "data factor" would carry backbone-specific embedding
    weights, and H3's data × predictor separation would fail by construction.
- **Mirrors.** Eq. 1–2: x ∈ ℝᴺ and the definitions Σ₁₁ = E[x₁x₁ᵀ], Σ_X1 = E[xx₁ᵀ].
  C.12 ("the quantity the experiments measure") also uses the uncentred empirical second
  moment Σ̂ := (1/n)XXᵀ.
- **Deviation V2.** Upstream uses `patch_embed(x) + pos_embed`, i.e. learned-at-init
  patch weights plus the fixed sin-cos table, **pooled over positions** into a D×D Σ
  (`mu_utils.py:149–165`). Pooling discards all cross-position structure, which is
  exactly the structure a token mask acts on. Upstream compensates with the scalar
  closed form (D3, V3). Flag 3.

### D3 — Structured masks

- **Rule.**
  - Let m₁ ∈ {0,1}ᵀ be a sample's context-keep indicator: 1 means the token is visible
    to the context encoder.
  - Expand it to coordinates by repeating each token's bit over its D_raw coordinates
    (`expand_moments` with `coord_token_index`).
  - From the **1,024 per-sample masks** that `masks.py` draws with generator
    `rng(12345)`, form ρ = E[m₁] (an N-vector) and P = E[m₁m₁ᵀ] (an N×N matrix), as
    exact sample means of the draws. The moments are computed at token level and then
    expanded.
  - Then Σ₁₁ = Σ ⊙ P and Σ_X1 = Σ · diag(ρ).
  - TS, audio and tabular: context = ¬target (01 §3.2). Those masks are drawn per sample,
    so the 1,024 draws are independent.
  - Anchor and smoke grid: context = the multiblock context under D13 batch semantics.
    **Each of the 1,024 draws is the first sample of an independently simulated batch of
    256.** That is 1,024 simulated batches per mask setting. The other 255 samples of each
    batch are simulated only because the batch-minimum crop depends on them, and are then
    discarded. This is a pre-freeze deviation from round 0's "4 consecutive batches"
    (Flag 16, §8 item 8). The global pin of 1,024 mask draws is unchanged.
- **Why.**
  - If the mask is drawn independently of x, then E[(m₁ ⊙ x)(m₁ ⊙ x)ᵀ] = E[m₁m₁ᵀ] ⊙ E[xxᵀ]
    and E[x(m₁ ⊙ x)ᵀ] = E[xxᵀ]·diag(E[m₁]) hold **exactly**. These are Eq. 2's own
    definitions evaluated under our real mask distribution, not an approximation.
  - Under Bernoulli(p), P = p²·11ᵀ + (p − p²)·I and ρ = p·1. That gives
    Σ₁₁ = p·diag(Σ) + p²·offdiag(Σ) and Σ_X1 = p·Σ, which is **Eq. 10 exactly**. Task 11's
    `test_masked_moments_bernoulli_closed_form` pins this reduction.
  - Structured masks matter because a span or block mask correlates the keep bits of
    neighbouring tokens: P is not p²·11ᵀ + (p − p²)I. Spans and blocks were chosen
    precisely so the task is not trivial interpolation (01 §3.2), so the closed form
    would mis-state the very structure that defines the cell.
- **Mirrors.** Eq. 2 definitions; Eq. 10 as the Bernoulli special case.
- **Deviation V3.** Upstream uses the scalar Bernoulli closed form with
  p = mean(enc_mask_scale) = 0.85 for the paper's CIFAR runs (`train.py:340`,
  `mu_utils.py:167–169`). This ignores both the target subtraction and the batch crop.
  The realized context fraction at 8×8 is **0.17** at batch 256 (Appendix B). Note also:
  - Under structured masks Σ_X1 is not symmetric, so Assumption 3.2 holds only
    approximately. The decoupling residual (D4) measures how far off it is.
  - **Monte-Carlo error, and why the anchor draws must come from separate batches.**
    Block sizes and the crop are drawn once per *batch* (§2.3), so masks inside one batch
    are strongly correlated. With round 0's 4 consecutive batches, anything driven by the
    context size rests on only 4 independent size-and-crop draws. The oracle measures it
    directly (Appendix B; batch 256, 40 batches per setting):

    | anchor quantity | per-batch mean, range | SD of a 1,024-draw mean: 4 consecutive batches (measured / predicted) | SD: 1,024 independent batches |
    |---|---|---|---|
    | context fraction | 0.094–0.250 | 0.028 / 0.022 | 0.0014 |
    | target coverage (p_tgt) | — | 0.019 / 0.016 | 0.0023 |

    The reviewer's independent 12-seed check (context SD 0.025, p_tgt SD 0.016) agrees
    with the 4-batch column. At that size, batch noise alone could reorder the smoke grid
    (D13). Under the independent-batch rule every entry of ρ and P is a mean of 1,024
    i.i.d. 0/1 variables, so its standard error is √(P_ij(1 − P_ij)/1024) ≤ 0.016. The
    estimate is deterministic given the pinned seed either way.
  - **Cost of the rule.** 1,024 × 256 = 262,144 simulated sample masks per setting, on
    the CPU at P0, for the anchor and the 6 other smoke settings. Upstream's own torch
    collator runs at 0.6–1 ms per sample on this laptop (the oracle's timing, bookkeeping
    included). That bounds the cost at under 5 minutes per setting and about half an hour
    for all 7, which is pessimistic for a numpy sampler. GPU cost: 0 GPU-h against the
    300 GPU-h budget.
  - Flag 4.

### D4 — Data factor

- **Rule.**
  - (a, V) = `scipy.linalg.eigh`((Σ₁₁ + Σ₁₁ᵀ)/2), all other arguments at their defaults
    (§7), re-ordered descending.
  - Exclude every k with a_k ≤ 1e-12·a_max (D7).
  - c_k = v_kᵀ Σ_X1 v_k and r_k = |c_k| / a_k.
  - Report-only diagnostics:
    - the decoupling residual δ_dec = ‖VᵀΣ_X1V − diag(VᵀΣ_X1V)‖_F / ‖VᵀΣ_X1V‖_F, taken
      over non-excluded modes;
    - `n_negative_c` = #{k : c_k < 0}.
- **Why.**
  - Eq. 7's c_k is "the eigenvalue of Σ_X1 along data mode k". Under the exact
    Assumption 3.2 that is v_kᵀΣ_X1v_k, the Rayleigh quotient on Σ₁₁'s own eigenvectors.
  - When the assumption is only approximate, the diagonal of Σ_X1 in Σ₁₁'s basis is the
    pairing-preserving estimate: each c_k stays attached to its own a_k. That pairing is
    what A.4 says the rank theory needs.
  - On the data side the assumption *is* nearly true. For Bernoulli masks with a
    unit-diagonal Σ it is exact (§6.1), the paper measures a data-side commutator of order
    1e-4 on real CIFAR-10 raw patches (Table 6), and δ_dec is filed per cell, so the
    approximation is checked, not assumed.
  - Singular values of Σ_X1 (Eq. 31) would lose the pairing, as A.4's own counterexample
    shows.
  - The absolute value follows Eq. 51. Under structured masks Σ_X1 is non-symmetric, so a
    Rayleigh quotient could in principle turn negative, and `n_negative_c` makes that
    visible instead of silent.
- **Note: D4 and D5 extend Eq. 7 in opposite ways** (Flag 6). D4 keeps the decay
  operator's eigenbasis and takes the drive's Rayleigh quotient in it. D5 does **not** do
  the same on the predictor side; it takes singular values instead. The reason is the
  size of the basis mismatch. On the data side it is small and measured (δ_dec). On the
  predictor side at init it is total: W_pᵀW_p's eigenvectors y_ℓ and W_p's left singular
  vectors u_ℓ are nearly unrelated (median |⟨u_ℓ, y_ℓ⟩| ≈ 0.04–0.06, Appendix A.1b), so a
  Rayleigh quotient there would measure a random overlap, not a drive. The asymmetry is
  deliberate, but it is a choice.
- **Mirrors.**
  - Eq. 7 and Eq. 51.
  - `eig_Sigma_11` (`mu_utils.py:179`) equals our a exactly.
  - `eig_Sigma_X1` (`mu_utils.py:180–181`, the singular values of Σ_X1) equals our sorted
    |c| exactly when Σ_X1 is symmetric and shares Σ₁₁'s eigenbasis with the same ordering.
    The oracle fixture is built to satisfy that (§6).
- **Deviation V4.** Upstream uses singular values of Σ_X1, sorted independently of a.
  Flag 5.

### D5 — Predictor factor (includes R5)

- **Rule.**
  - W_p = W_out · W_in ∈ ℝ^{d_fam×d_fam}, where W_in ∈ ℝ^{d_pred×d_fam} is the predictor's
    input projection weight and W_out ∈ ℝ^{d_fam×d_pred} its output projection weight.
  - **Excluded:** biases, the transformer blocks between the two maps, the mask query, and
    the positional embeddings.
  - s_ℓ are the singular values of W_p, descending, from
    `scipy.linalg.svd(W_p, compute_uv=False, lapack_driver="gesdd")` (§7); the first
    d_pred can be non-zero. From them, p_ℓ = s_ℓ², |q_ℓ| := p_tgt·s_ℓ, and
    t_ℓ = p_tgt/s_ℓ.
  - **p_tgt** = the mean, over the same 1,024 D3 mask draws, of |target set| / T:
    - TS: M/T exactly (0.5 when T is even).
    - Audio: 0.5 exactly.
    - Tabular: round(0.5·F)/F, which is 14/27 for a 27-feature dataset.
    - Anchor: the realized target-union fraction, ≈ 0.435 (Appendix B).
  - **Entry point.** `pred_side_from_matrices(w_p, p_tgt) -> PredSide` takes a float64
    array of shape (n_draws, d_fam, d_fam) and is deterministic: SVD, D7 exclusion,
    t = p_tgt/s. `predictor_side(recipe, p_tgt, n_draws, rng)` builds W_p = W_out · W_in
    from the D6 draws and **must** call it, so the oracle test (§6.2), which feeds the
    golden's fixed W_p, exercises the same code path as P0 (§7).
- **Why.**
  - Upstream does exactly this: `W_p = W_proj @ W_embed` (`mu_utils.py:176`). K.1
    describes it: "the estimator of Section 5 reads the predictor's two linear maps".
  - It is also the only part of a nonlinear transformer predictor that exists in the
    linear model.
  - p_tgt stands in for Eq. 1's M̄₂ = E[M₂]. In the paper m₂ masks the target encoder's
    d output features (§1.1), so reading p_tgt as the expected target-token fraction is a
    **convention**, chosen because our targets are token sets. For ¬target contexts (TS,
    audio, tabular) it coincides with upstream's 1 − context_ratio (`mu_utils.py:185`).
    It also matches upstream's tabular `experiment_1.py:220`, which uses the realized
    `target_mask.mean()`, though `experiment_2.py:360–365` passes the context fraction
    instead (§2.2).
- **R5 — eigenvalues or singular values?** We use **singular values.** This is 07's most
  load-bearing single choice (Flag 6), so here is the full argument, including what it
  costs.
  1. Eq. 7 asks for eigenvalues p_ℓ of P = W_pᵀW_p and q_ℓ of Q = W_pᵀM̄₂ = p_tgt·W_pᵀ.
     P is symmetric PSD, so its eigenvalues are s_ℓ² in any case.
  2. Q's eigenvalues are p_tgt times the eigenvalues of W_pᵀ. For a Gaussian-initialized
     W_p, which is non-normal almost surely, those are **complex**. A.4 makes the same
     point with its scaled rotation, q_ℓ = p_tgt·s·e^{±iθ}. Literal Eq. 7 is then
     undefined without a further rule.
  3. **Eq. 51 does not rescue it.** Its |q_ℓ| is the modulus of Q's eigenvalue *in a
     basis shared with P* (Assumption 3.2). Only for a **normal** W_p do the eigenvalue
     moduli equal the singular values, so that |q_ℓ| = p_tgt·s_ℓ. Our W_p is strongly
     non-normal at init: its spectral radius is only 0.37–0.42 of s_max (Appendix A.1b).
     Round 0 said "Eqs. 31 and 51, and upstream, all agree on p_tgt·s_ℓ". That was wrong
     for Eq. 51.
  4. What singular values *do* agree with: Eq. 31, which uses σ^(ℓ)(W_pᵀM̄₂) = p_tgt·s_ℓ;
     upstream's `eig_WpT_M2 = target_ratio * sqrt(eig_WpTWp)` (`mu_utils.py:192`); and the
     paper's own image-side probe, which linearises the predictor block and "formed μ̃ from
     the singular values of that Jacobian" (K.1). With
     M̄₂ = p_tgt·I, p_tgt·s_ℓ and s_ℓ² share one ordering, so on the predictor side
     pairing and sorting coincide and A.4's mis-pairing cannot occur there.
  5. **The alternative, stated so the choice is visible.** D4's own rule, applied to the
     predictor, would keep P's eigenvectors y_ℓ and take Q's Rayleigh quotient there:
     q^R_ℓ = y_ℓᵀ(p_tgt·W_pᵀ)y_ℓ = p_tgt·s_ℓ·⟨u_ℓ, y_ℓ⟩, so t^R_ℓ = t_ℓ·|⟨u_ℓ, y_ℓ⟩|. At
     init the median overlap is 0.04–0.06, so t^R is about 21–30× smaller than t
     (geometric mean; Appendix A.1b). That flips Appendix A from mostly saturated to
     fractions between 0.002 and 0.49, never saturated (A.2, t^R columns). R5 therefore
     decides, more than any other pin, where the count sits. We keep singular values for
     reasons 2–4 and D4's note: the predictor-side "shared basis" is not approximately
     true at init, so a Rayleigh quotient there would read a random overlap. t^R is filed
     as a report-only diagnostic so the user can see the sensitivity (D15).
- **What R5 does not give us.** Because predictor-side Assumption 3.2 fails at init, two
  of the paper's guarantees do not transfer to this estimator, and 07 claims neither:
  - Proposition C.4's μ ≤ μ̃ is proved under C.6's (A2), exact decoupling with real
    spectra. Our count is **not** a certified upper bound on the true unstable set.
  - Lemma 3.4's "exactly |U| unstable eigenvalues" needs the same decoupling. Our |U| is
    not a proven eigenvalue count (D1).

  The paper's own caveat applies directly: "Singular values alone cannot decide the
  stability of 𝒥; the gap is a non-normality effect" (Theorem A.2(v)). On the data side
  the decoupling is measured instead (δ_dec and `n_negative_c`, D4). The A.5 certificates
  are not computed; they are out of scope.
- **D12 depends on R5.** "β changes no count" (D12) holds because R5 makes the drive a
  real, non-negative magnitude. With literal Eq. 7's complex eigenvalues, Eq. 30 would
  make β matter.
- **Deviation V5.** For the anchor, upstream sets target_ratio = 1 − 0.85 = 0.15, while
  we use the realized ≈ 0.435. This departs from the plan's D5 default ("for the anchor,
  take it from the upstream config's convention"). It also departs from the paper's own
  image computation, which reports μ₅₀⁽⁰⁾ at the nominal p_m1 = 0.85 (App. I.4, Table 19).
  Reason: under multiblock, context and target are not complements, so 1 − context_ratio
  is not E[M₂]. Mixing upstream's 0.15 with our realized context moments (D3) would also
  be internally inconsistent. §8 item 4.
  - Effect: t_ℓ is about 2.9× larger than under upstream's convention, which pushes the
    anchor count toward saturation (Appendix A.1). Flag 7.

### D6 — Predictor initialisation (pin before any real-data μ)

- **Rule.**
  - Per backbone, one generator `rng = default_rng(0)`. For each draw i = 0…63, sample in
    this order:
    1. `W_in = 0.02 * rng.standard_normal((d_pred, d_fam))`;
    2. `W_out = 0.02 * rng.standard_normal((d_fam, d_pred))`.
  - Assert max |w| < 2. This is upstream's absolute truncation bound; it never binds.
  - Biases are 0 but do not enter μ.
  - `models/predictors.py` (torch) must initialize its two linear maps from the same
    distribution: `trunc_normal_(std=0.02, a=-2, b=2)`, bias 0. Task 11's
    `test_init_parity_with_torch` checks this with a KS test.
  - Dims (d_fam, d_pred) from 01 §4.4–§4.6: B1 (192, 96), B2 (128, 128), B3 (256, 256).
- **Why.**
  - Upstream and I-JEPA use exactly this (`vision_transformer.py:208, 244–248`;
    `tensors.py:37`).
  - Eq. 9 says μ ∝ 1/α in the predictor scale, so the init scale is the single most
    powerful predictor-side knob. It must be frozen before any real-data μ exists, or it
    becomes a tuning parameter.
  - The numpy draw is the μ core's *own* sampler. The torch model only has to match it
    in distribution, not bit for bit, because μ reads the 64-draw ensemble, never the
    training run's single init.
- **Mirrors.** `vision_transformer.py:244–248` (std 0.02, bias 0) and `tensors.py:37`
  (a = −2, b = 2 absolute).
- **Deviation.** None in distribution. `fix_init_weight` touches neither map (§2.4).
  B2/B3 have square W_in and W_out, so W_p has very small trailing singular values and
  t_max ≈ 7×10⁴ (Appendix A.1). Those are genuine modes, not numerical zeros: D7 keeps
  them.

### D7 — Exclusion

- **Rule.**
  - Exclude data modes with a_k ≤ 1e-12·a_max and predictor modes with
    s_ℓ ≤ 1e-12·s_max.
  - Excluded modes are absent from U and from the pair denominator. They are reported as
    `n_excluded_data` and `n_excluded_pred` (per draw), and **never** counted as
    unstable.
  - In `PredSide.t` they are NaN, serialized as JSON `null` (D15).
- **Why.**
  - Cor. 3.3 requires "every a_k p_ℓ > 0". A zero-variance mode has μ = 0/0, which is a
    hole in the instrument, not an escape.
  - Known sources:
    - B1's W_p has rank ≤ 96 < 192, so **exactly 96** modes are excluded per draw
      (Appendix A.1). Task 11's `test_rank_deficient_excluded` checks this.
    - Constant or one-hot-never-seen features.
    - The anchor's 15 never-context tokens. They have ρ = 0, so 720 coordinates have
      zero rows in Σ₁₁, which gives ≥ 720 zero a_k.
  - Relative thresholds are scale-invariant: μ does not change if x is rescaled, and the
    exclusion set should not change either.
- **Mirrors.** Cor. 3.3's hypothesis. Upstream's `valid = sigma_sorted > 1e-12`
  (`mu_utils.py:204`) is the same idea.
- **Deviation V6.** Upstream applies an *absolute* 1e-12 to the *product* a·p, and marks
  the rest `inf`, which drops them from `n_total` (lines 204–210). The two rules agree on
  exact zeros, including the oracle fixture. They can differ on tiny-but-nonzero modes of
  badly scaled data.

### D8 — Ensemble and aggregation

- **Rule.** For each cell, every per-draw statistic is computed first, for each of the 64
  predictor draws i (t_i = p_tgt/s_i, the cell's data side), and only then aggregated.
  The aggregation is pinned per statistic:

  | Statistic | Per draw i | Filed aggregate |
  |---|---|---|
  | `unstable_count` (primary) | count_i = \|U_i\| at thresh 1 (D1) | mean (a float); `_sd` (population, ddof 0), `_min`, `_max`; `counts_per_draw` (64 ints) |
  | `unstable_count_eps_lo`, `_eps_hi` | count at thresh 1 − 1e-6, 1 + 1e-6 | mean of each |
  | `frac_unstable` (secondary) | count_i / (n_valid_data · L_valid,i) | mean; `frac_unstable_sd` (ddof 0), used by D13's separation rule |
  | `mu_max` (secondary) | fl(r_max · t_max,i), which equals the largest materialized product because rounded multiplication is monotone | mean; `mu_max_min`, `mu_max_max` |
  | `r_tight_tilde` (report-only) | min(\|π_ℓU_i\|, \|π_kU_i\|, d_fam, N) | mean; `_min`, `_max` |
  | `n_excluded_pred` | excluded predictor modes in draw i | per-draw list (64 ints) |

  - The 64 s-draws per backbone are shared by every cell of that backbone. Only p_tgt
    changes t.
- **Why.** The count is a property of the init *distribution*, not of one seed (01 §6.3).
  The mean of counts is pinned explicitly because it is not the same as the count at the
  mean t, and the same holds for every other statistic, which is why all of them are
  aggregated per draw.
- **Mirrors.** 01 §6.3 ("ensemble of 64 init draws … use the ensemble mean").
- **Deviation V7.** Upstream evaluates the single initialized model of the run.

### D9 — At initialisation versus after equilibration; the pipeline trigger

- **Rule.**
  - The primary statistic is evaluated **at initialisation**: the predictor side comes
    from the D6 draws. The data side does not depend on time.
  - μ after predictor equilibration is **not** pre-registered and **not** computed.
- **Why.**
  - The binding question says "computed on CPU before any training". The theory's escape
    criterion is a local init-time statement (Lemma 3.4, F.6.3: 104/104), and its only
    validated rank relation is init-time on tabular data (§7 quote, §1.8).
  - An equilibrated μ would need training, so it cannot be a pre-flight gauge.
- **Scope risk (recorded, not resolved).** Three facts constrain what the init-time μ can
  claim:
  1. **The paper does not claim the init-time μ for images.** "the initialisation-time
     quantity is null on images" (K.2). It measures the image mediator "after predictor
     equilibration, not at initialisation" (§7). Our CIFAR anchor and the G2 smoke test
     therefore rest on an init-time quantity the paper does not validate for images.
  2. **Our narrow predictors at std 0.02 put the count near saturation at init for flat
     spectra.**
     - t_min = p_tgt/s_max is ≈ 3.2 (B1), 3.9 (B2) and 1.9 (B3) at p_tgt = 0.5, so every
       data mode with r_k ≳ 0.26–0.52 is unstable against *every* predictor mode.
     - Upstream's ViT-S/4 predictor (384→384) at its p_tgt = 0.15 has t_min < 1
       (Appendix A.1). That is why its sorted count is only 1% (§2.1).
     - Appendix A shows our count is saturated or within 0.0015 of it for λᵢ ∝ i^-0.5,
       near-saturated (≥ 0.765) for i^-1, and well inside (0.06–0.99) for i^-2.
     - Near saturation the count is essentially n_valid_data · L_valid: it then measures
       **dimensions** (the data's non-excluded mode count times the predictor width), not
       stability. In that regime the primary statistic would rank cells by N and d_pred.
  3. **The paper's equilibrium predictor scale is O(1)** (I.8: λ_max(W_pᵀW_p) ≈ 0.8–1.1).
     That is about 12× (B3) to 65× (B2) our init s_max², so a post-equilibration μ would
     be far less saturated.
- **The pipeline trigger, read strictly (pinned until the user rules, §8 item 2).**
  decision-memo §5 (lines 312–315) fires the pipeline trigger when "the unstable-mode
  count is degenerate — all-zero or all-saturated — across the grid under every
  pre-listed secondary". experiment-design (lines 236–238) and plan Task 14 Step 7 say
  the same. `degeneracy_report` therefore computes, over the 24 primary grid cells and
  for each of `unstable_count`, `frac_unstable` and `mu_max`:

  | Field | `unstable_count`, `frac_unstable` | `mu_max` |
  |---|---|---|
  | `all_zero` | every cell has `unstable_count_max` = 0 (no unstable pair in any draw) | every cell has `mu_max_max` ≤ 1 (the same event) |
  | `all_saturated` | every cell has `unstable_count_min` = n_valid_data · L_valid (every pair unstable in every draw) | no saturated state exists: always `null` |
  | `n_distinct` | number of distinct filed values over the 24 cells | same |

  The trigger fires only if `unstable_count` is all-zero or all-saturated **and** each
  pre-listed secondary is too. `mu_max` has no saturated state, so **an all-saturated
  grid does not fire the trigger under this reading**, and neither does a grid where most
  cells sit near saturation. Round 0's A.3 and D9 treated the trigger as the safety net
  for saturation. It is not one as written. The report also prints, report-only, the
  number of cells with `frac_unstable` ≥ 0.99, so the user sees how close the grid is to
  a dimension count before the freeze.
- **The equilibrium-scale alternative.** The spec-faithful alternative evaluates the
  predictor factor at the theory's own equilibrium scale (I.8). It is **not adopted**:
  Step 5 did not find degeneracy for every plausible spectrum (Appendix A.3). Whether to
  pre-list it as a report-only secondary, and whether to define "saturated" more loosely
  for the trigger, are user decisions because both touch decision-memo §5 (§8 item 2).
  Flags 8, 18.

### D10 — Side ablations (H5 controls C4 and C5)

- **Rule.**
  - t̄ = the geometric mean of t_ℓ over all non-excluded predictor modes, all 64 draws,
    all three backbones and the 24 grid cells. Each cell contributes its own p_tgt.
  - r̄ = the geometric mean of r_k over all non-excluded data modes of the 24 grid cells.
  - The anchor is excluded from both means.
  - **C4** (data-only) = #{k : r_k·t̄ > 1}, one number per dataset.
  - **C5** (predictor-only) = the mean over draws of #{ℓ : r̄·t_ℓ > 1}, per backbone
    (and per p_tgt).
- **Why.** Each ablation keeps one factor of the product and freezes the other at a
  grid-wide constant. If μ's predictive power is "just the data spectrum" or "just the
  backbone", one of these will match it (research-question H5).
  - The counts are over modes of the kept factor, not over pairs.
    01 §6.4's literal wording ("side-ablated unstable counts") read as a pair count would
    multiply C4 by L_valid ∈ {96, 128, 256}. That reintroduces the backbone into the
    data-only control and defeats its purpose.
- **Mirrors.** 01 §6.4 and experiment-design §5 (side-ablated μ); the additivity of
  log μ (D1).
- **Deviation.** Pooled-over-modes means let high-N datasets dominate r̄, so this is a
  flagged choice. Flag 9.

### D11 — H3b predictor-side scalar

- **Rule.** Per backbone, T_b = the geometric mean of t_ℓ = 0.5/s_ℓ over the non-excluded
  modes and the 64 D6 draws. Only the ordering of T_b over b enters H3b, and that ordering
  is invariant to any common p_tgt.
- **Why.** H3b compares μ's predictor-side backbone ordering with the fitted backbone
  main-effect ordering. The geometric mean is the natural centre of a multiplicative
  factor.
- **Value at P0 (data-free, Appendix A.1).** T_B1 = 8.88, T_B2 = 27.1, T_B3 = 13.4. The
  predicted ordering is **B2 > B3 > B1**. It is filed with the predictions at gate 1.
- **Mirrors.** research-question H3(b) and 04 §7.4.

### D12 — EMA is not a μ input

- **Rule.** The EMA schedule (m₀ = 0.996 → 1.0, linear over the epoch cap's step count,
  02 §1.4) stays a **frozen recipe pin** in the gate-1 set. It is **not** an input to the
  μ computation.
- **Why.**
  - Mechanism 3: β "multiplies the constant term without changing its sign, so for a real
    drive spectrum it cannot decide whether a mode escapes". Our drive is real by
    construction (|c| and p_tgt·s). β enters only Eq. 30, the complex-drive case, which
    our form never produces. That premise is R5's doing: with literal Eq. 7's complex
    eigenvalues of W_pᵀM̄₂ the drive would be complex and β would matter (D5). D12 stands
    or falls with R5.
  - Upstream's `compute_mu_at_init` has no EMA argument (`mu_utils.py:123–132`).
  - The abstract does list "predictor scaling, masking ratio, and EMA as distinct
    mechanisms for shifting μ", and that phrasing is where the earlier "μ knob" wording
    came from. The body is the operative statement: β changes the *rate* of escape or
    collapse, not *whether* a mode escapes. The unstable-mode count depends only on
    whether.
- **Upstream check (closes red-team unresolved #1).** Upstream has `ema: [0.996, 1.0]`
  (`cifar100_vits4_ep100.yaml:48–50`), linear over `ipe*num_epochs*ipe_scale` steps
  (`train.py:287–288`). That is identical to our pin, so no change is needed.
- **Mirrors.** §5 Mechanism 3.
- **Deviation.** None from upstream. This corrects 01 §5.2, 01 §6.2, 02 §1.4 and
  05 §4.2 item 6, which called the EMA "a μ knob" or "μ's predictor-side input".
  - **Binding conflict, named not edited.** research-question.md:57 lists "EMA rate, mask
    ratio, and predictor scale" as "equivalent knobs on μ". Under D12 the EMA is not a
    knob on the unstable-mode count. That sentence is the theory's claim as the abstract
    phrases it, and it needs a marked gloss at the user checkpoint ("knobs on the
    dynamics μ governs; only mask ratio and predictor scale move the init-time count").
  - Flags 10, 19a.

### D13 — Anchor mask and the smoke-pair rule

**Anchor mask (Task 5 implements in `masks.py`).**

- **Rule.** `masks.py` re-implements, from §2.3's description and *not* by copying
  (D14), the upstream `MaskCollator` semantics with these constants:

  | Constant | Value |
  |---|---|
  | input | 32×32, patch 4 (8×8 grid) |
  | enc mask scale | **(0.8, 0.9)** |
  | pred mask scale | (0.15, 0.2) |
  | target (pred) aspect range | (0.75, 1.5) |
  | context (enc) aspect | **fixed at (1, 1)** by upstream (`multiblock.py:124`), not a config constant |
  | nenc / npred | 1 / 4 |
  | min_keep | 4 |
  | allow_overlap | false |
  | batch | 256 (our training batch, 02 §1.2) |

  The behaviour must match the upstream semantics exactly:
  1. **Sizes, per batch, from two separate uniforms.** Draw u_pred first and u_enc
     second. Each sets the scale *and* the aspect of its own block:
     scale = lo + u·(hi − lo), aspect = a_lo + u·(a_hi − a_lo), with aspect ≡ 1 for the
     context block. Then max_keep = int(64·scale), h = int(round(√(max_keep·aspect))),
     w = int(round(√(max_keep/aspect))), followed by `while h >= 8: h -= 1` and
     `while w >= 8: w -= 1`. Python's `round` rounds halves to even, and that is part of
     the rule.
  2. **Positions, per sample.** Draw the 4 target blocks first, then the context block.
     Each top-left is uniform on {0, …, 8 − h − 1} × {0, …, 8 − w − 1}, so the upper
     bound is exclusive.
  3. **Context.** The context is the enc block minus the target union. It is accepted
     only if it has more than `min_keep` tokens (≥ 5); otherwise a new position is drawn.
     After every 20 consecutive rejections the constraint drops one more target region,
     **last-sampled first**: after j relaxations only target regions 1 … 4 − j constrain
     the context. The targets themselves are never altered.
  4. **Crop.** Every context in the batch is cropped to the batch minimum, keeping the
     lowest raster indices. The same crop on the targets is a no-op (§2.3).

  In μ mode all randomness comes from the explicit `rng(12345)` stream, with the batch
  structure of D3: 1,024 independent simulated batches, first sample kept. In training it
  comes from the run RNG. Matching is distributional, plus the exact size map of §6.3,
  not stream-identical.
- **Why.**
  - The anchor's job is to look like the theory's home turf (01 §3.2). The paper's CIFAR
    runs used DvD's own collator, so that is the home turf, rather than EB-JEPA's
    constants as 01 previously said.
  - The quirks are part of that distribution. The realized context goes from the
    nominal 0.85 to 49/64 = 0.77 (integer sizing gives a 7×7 block), then to about 0.33
    after the target subtraction, then to 0.17 after the batch crop (Appendix B).
  - Enc scale (0.8, 0.9) is what the runs used (`run.sh:35`), against the shipped yaml's
    (0.85, 1.0). At 8×8 the two give **identical** distributions: the enc block is always
    7×7, as the oracle shows for both.
  - Batch 256 rather than upstream's 128 follows our own training batch. It changes the
    realized context from 0.18 to 0.17, because the crop takes the minimum over more
    samples (Appendix B).
- **Mirrors.** `multiblock.py` lines 45–69, 76–101, 114–156; `run.sh:35`;
  `train.py:742–745`.
- **Deviations.** The enc scale departs from the plan's default (0.85, 1.0). This has no
  effect at 8×8 and is Flag 11. The batch of 256 is V8. Round 0 of this section described
  one shared `_rand` for both sizes and an unqualified aspect range (0.75, 1.5); both were
  wrong, and the size map in §6.3 now tests the corrected rule exactly.

**Smoke-pair rule (fills the gap in 02/05; Task 13 computes it at P0).**

- **Pre-listed grid** for CIFAR-100 B1, varying the mask-ratio knob only (experiment-design
  §6 row 2). There are 7 settings of `enc_mask_scale`:

  | upstream context_ratio | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.85 |
  |---|---|---|---|---|---|---|---|
  | enc_mask_scale | (0.15, 0.25) | (0.25, 0.35) | (0.35, 0.45) | (0.45, 0.55) | (0.55, 0.65) | (0.65, 0.75) | (0.8, 0.9) = anchor |

  All other anchor constants are as above. This mirrors the paper's p_m1 axis
  (Fig. 3: {0.2, …, 0.7}) plus its image operating point 0.85 (B.2). Every setting gets
  its full μ record filed at P0. The grid itself is not changed here; whether to use it at
  all is §8 item 1.
- **What the grid actually does at 8×8** (oracle, batch 256, 10,240 samples per setting;
  Appendix B):

  | context_ratio | enc block (share of draws) | context before crop | realized context | tokens after crop, per batch | relaxations | samples with context ∩ target ≠ ∅ | p_tgt |
  |---|---|---|---|---|---|---|---|
  | 0.2 | 3×3 54%, 4×4 46% | 0.105 | **0.0781** | 5 in every batch | 432 | 315 (3.1%) | 0.4365 |
  | 0.3 | 4×4 79%, 5×5 21% | 0.117 | **0.0781** | 5 in every batch | 193 | 166 (1.6%) | 0.4360 |
  | 0.4 | 5×5 100% | 0.135 | **0.0781** | 5 in every batch | 39 | 39 (0.4%) | 0.4363 |
  | 0.5 | 5×5 35%, 6×6 65% | 0.174 | 0.0809 | 5–8 | 15 | 15 (0.15%) | 0.4365 |
  | 0.6 | 6×6 100% | 0.199 | 0.0824 | 5–7 | 2 | 2 (0.02%) | 0.4364 |
  | 0.7 | 6×6 22%, 7×7 78% | 0.298 | 0.1500 | 5–16 | 0 | 0 | 0.4360 |
  | 0.85 | 7×7 100% | 0.330 | 0.1695 | 6–16 | 0 | 0 | 0.4353 |

  *Reading.*
  - A nominal range of 0.2–0.85 becomes a realized range of 0.078–0.170. The batch crop
    to the smallest context in the batch dominates everything below 0.7.
  - **Three settings are the same at the level of the context fraction.** At 0.2, 0.3 and
    0.4 every context in every batch has exactly 5 tokens, the `min_keep` floor. The
    target distribution does not depend on the enc scale at all (p_tgt 0.435–0.437 for
    all seven). These three settings differ only in *where* the 5 context tokens sit (the
    first 5 raster tokens of a 3×3, 4×4 or 5×5 block, minus targets). 0.5 and 0.6 are
    within 0.004 of them.
  - 0.2–0.6 also relax, so up to 3% of their contexts overlap a target. The anchor never
    does this.
  - The grid therefore has about three realized levels: ≈ 0.08 (0.2–0.6), 0.150 (0.7) and
    0.170 (0.85). 0.7 and 0.85 are 0.02 apart. Under round 0's 4-batch rule the
    Monte-Carlo SD of a setting's realized context was 0.03 (D3), so they could not be
    told apart. Under the independent-batch rule it is 0.0014–0.0018, so they can.
- **Why |U| = 0 is unreachable on this grid, on any data (proof).** Round 0 argued this
  from Bernoulli masks with a unit diagonal, which the anchor does not have. The
  argument below needs only that the mask is drawn independently of x.
  1. *Trace identity.* m₁ ∈ {0,1}, so P_ii = E[m_i²] = E[m_i] = ρ_i. Hence
     (Σ₁₁)_ii = Σ_ii·P_ii = Σ_ii·ρ_i = (Σ_X1)_ii, and tr Σ₁₁ = tr Σ_X1.
  2. *Weighted mean of r.* In Σ₁₁'s eigenbasis, Σ_k a_k = tr Σ₁₁ = tr Σ_X1 = Σ_k c_k ≤
     Σ_k |c_k| = Σ_k a_k r_k. So the a-weighted mean of r_k is at least 1, and therefore
     **max_k r_k ≥ 1**, for any mask distribution, any diagonal, centred or not.
  3. *Exclusions do not break it.* By Cauchy–Schwarz,
     |c_k| = |E[(v_kᵀx)(v_kᵀx₁)]| ≤ √(v_kᵀΣv_k · a_k) ≤ √(λ_max(Σ)·a_k). A mode with
     a_k = 0 exactly (for example the anchor's never-context coordinates) therefore has
     c_k = 0, and dropping it changes neither sum. A mode dropped by the relative rule
     with 0 < a_k ≤ 1e-12·a_max can lower Σ|c_k| by at most √(λ_max(Σ)·1e-12·a_max). All
     such modes together lower the bound on max_k r_k by at most
     N·1e-6·√(λ_max(Σ)/a_max). Step 5 needs only max_k r_k > 1/t_min ≈ 0.38, so this could
     matter only if λ_max(Σ)/a_max exceeded about 4·10⁴ at N = 3,072. The filed `r_modes`
     shows max_k r_k directly in every cell.
  4. *Predictor side.* t_min = p_tgt/s_max. Every setting has p_tgt ≈ 0.436, and B1's
     s_max at D6 lies in [0.150, 0.166] over the 64 draws, so t_min ≥ 2.6 > 1 in every
     draw.
  5. *Conclusion.* Take k* = argmax r. Then r_k*·t_ℓ ≥ t_min > 1 for every valid ℓ, so
     |U| ≥ L_valid = 96 in every draw of every setting. **Case 1 below cannot occur at
     the D6 init; Case 2 is forced.**

  Appendix A checks steps 1–2 numerically: min over its 108 synthetic cells of max_k r_k
  is 1.36, and over 300 random block-mask cases on uncentred, non-unit-diagonal data it
  is 1.015. The reviewer's independent check on 300 structured cases gave 1.105.

  *Corollary, for §8 item 1.* |U| = 0 needs r_max·t_max ≤ 1, that is,
  **s_min ≥ p_tgt·r_max** on the valid modes. That can only come from the predictor
  side. For B1 at D6, s_min is 0.0123–0.0156, so the singular values would have to grow
  by a factor κ ≥ 35·r_max (worst draw). Since both maps scale, that means an init std of
  at least 0.02·√(35·r_max) ≈ 0.12·√r_max, with r_max ≥ 1 known only after the data side
  is computed. The resulting s_max ≈ 5.5·r_max is at least 5× the paper's equilibrium
  s_max ≈ 1 (I.8: λ_max(W_pᵀW_p) ≈ 0.8–1.1). For B2 and B3 (square, so s_min is near 0)
  the required factor is of order 10⁴–10⁷.
- **Selection** uses the filed **`frac_unstable`**, not the raw count:
  - *Why the fraction.* Near saturation unstable_count ≈ n_valid_data·L_valid (D9). L_valid
    is 96 for every setting, but n_valid_data can differ between settings: a
    rarely-context token that never appears in the 1,024 draws has ρ = 0, and its 48
    coordinates are excluded. The oracle's 10,240 draws see the same 15 never-context
    tokens for every setting, but 1,024 draws can miss rare ones. An argmax on the raw
    count could therefore reward a setting for its exclusions rather than for μ.
    Dividing by the pair count removes that.
  - *Rule (Case 2).* `-mulo` = argmin `frac_unstable` and `-muhi` = argmax
    `frac_unstable` over the 7 settings. An exact tie (equal 12-digit filed values) goes
    to the smaller **nominal** context ratio for `-mulo` and the larger for `-muhi`. The
    realized ratios cannot break ties, because several are identical.
  - *Separation, required before any GPU run.* Let SE_s = `frac_unstable_sd`/√64. The pair
    counts as separated only if both of these hold:
    - frac(−muhi) − frac(−mulo) > 3·√(SE_mulo² + SE_muhi²);
    - the same ordering holds on a replicate record of the 7 smoke cells, computed from an
      independent mask stream `rng(12346)`. The replicate is report-only and used by this
      rule alone. It is there because SE_s measures only the predictor-draw noise, and
      the replicate is the only measure of the mask noise.

    If the pair is not separated, **no pair is selected**. The smoke test cannot run as
    pre-registered; the outcome is written to the gate ledger and escalated to the user at
    P0, before any GPU is spent. The rule is not loosened after the fact.
  - *Case 1* (|U| = 0 in all 64 draws for some setting, and |U| > 0 in all draws for
    another) is kept only because it becomes reachable if the user chooses the
    predictor-scale lever (§8 item 1, option B). Then, over that lever's pre-listed
    values: `-mulo` = the |U| = 0 setting closest to the boundary (the smallest such
    scale), and `-muhi` = the |U| > 0 setting closest to it (the largest such scale). This
    is the plan's "closest to the boundary on each side".
- **G2 reading.**
  - Case 2 (forced at D6). The expectation is **ordinal**: the realized early-rank slope
    (04 §5) of `-muhi` must be strictly greater than that of `-mulo`, one run each, as 05
    schedules. "Collapse-side" is read relative to `-muhi`.
  - *If G2 fails under Case 2*, 05's path applies unchanged: debug the μ and training
    code, re-run from the reserve, and escalate to the pipeline trigger if failure
    persists after about 10 h of reserve spent on the smoke test. One caveat must go into
    the ledger record. 05 reads a failure as "our code is wrong, not the theory", but
    under Case 2 a failure is also consistent with the paper's own statement that the
    init-time quantity is null on images (D9, scope risk 1). The escalation record has to
    say which reading the debugging supports.
  - Case 1 (option B only): as 05 states it — `-muhi` shows rank growth and `-mulo` shows
    collapse-side behaviour.
- **θ\* calibration rule (04 §7.3), stated against these settings.**
  - Case 2. H2 (research-question.md:178) calibrates θ\* "once on the theory's published
    home-regime boundary plus our CIFAR anchor cell". The published boundary sits at
    |U| = 0, which no setting can reach (above), so the two constraints cannot both hold.
    If G2 passes, θ\* = √(count(−mulo)·count(−muhi)), the geometric mean of the two filed
    `unstable_count` values. It stays a raw count because H2 thresholds "the
    unstable-mode count". This **drops the published-boundary half of H2's calibration
    sentence**. That is a binding conflict, named here and not resolved by 07 (Flag 19c,
    §8 items 5 and 7).
  - Case 1 (option B only): θ\* = 0. "Any unstable mode" is the theory's own boundary, and
    it classifies both the home-regime boundary and the smoke pair.
  - In both cases the numeric value is instantiated at gate 3 and never revised, per 04's
    two-stage freeze.
- **Flags.**
  - Case 2 changes 05's G2 wording and makes θ\* a CIFAR-unit count, whose transfer to
    cells with different N and L is unresolved (§8 item 5). Flag 12.
  - The only lever that reaches |U| = 0 is predictor scale (Eq. 9). Using it would
    contradict experiment-design's "mask-ratio knob" and touch D6, so it is presented to
    the user, not adopted (§8 item 1). Flag 13.
  - The grid is near-degenerate at 8×8, the selection statistic is `frac_unstable`, and
    the separation rule adds the replicate stream `rng(12346)`. Flag 17.

### D14 — Licensing and provenance: oracle, not transcription

- **Rule.**
  - No upstream code is committed.
  - The numpy core (`src/jepa_mu/mu/`) is written from the paper's equations as quoted in
    §1. Each file header cites the equations it implements and the upstream file,
    function and commit it **mirrors** (not copies).
  - Upstream runs only inside `tools/upstream_oracle.py`. It is loaded by explicit file
    path from an unmodified, gitignored extract in `third_party/drive-vs-decay/` at
    `3176215b2d16`. It is never installed, and no upstream script is run.
- **Why.**
  - `image/` is CC BY-NC 4.0, and a committed port would be a derivative.
  - A torch→numpy port cannot be diffed "mechanically" (01 §6.3's original promise).
  - An executable oracle on a fixture that is exact in float32 (§6) is a stronger
    fidelity check than reading a diff.
  - Most importantly, the released estimator differs from the validated one in pairing,
    data space, mask model, p_tgt and exclusion (V1–V6). The binding question names "μ of
    Drive-vs-Decay (arXiv:2610.02344)" and its unstable-mode count. Where experiment-design
    §2's "transcribed from the released code" conflicts with that, the research question
    is higher in the hierarchy.
- **Deviation.** Supersedes 01 §6.3's "copied into `src/jepa_mu/mu/` … diff core-vs-upstream
  mechanically" and 01 §6.1's "transcribed from the released code". The experiment-design
  §2 sentence needs a marked gloss at the user checkpoint. Flag 14.

### D15 — Output provenance

- **Rule.** Each cell's canonical JSON (sorted keys, floats `%.12g`, aggregates as in D8)
  stores:

  | Group | Fields |
  |---|---|
  | factors | `r_modes` (r_k for non-excluded k, descending-a order); `t_modes_per_draw` (64 × d_fam, descending-s order, JSON **`null`** at excluded modes); `p_tgt` |
  | primary and audit | `unstable_count`, `unstable_count_sd`, `unstable_count_min`, `unstable_count_max`, `counts_per_draw`, `unstable_count_eps_lo`, `unstable_count_eps_hi` |
  | pre-listed secondaries | `frac_unstable`, `frac_unstable_sd`, `mu_max`, `mu_max_min`, `mu_max_max` |
  | report-only | `r_tight_tilde`, `r_tight_tilde_min`, `r_tight_tilde_max`; `frac_unstable_rayleigh` (the same mean fraction with t^R in place of t, D5 R5); smoke cells only: `frac_unstable_replicate` (D13) |
  | diagnostics | `n_valid_data`, `n_excluded_data`, `n_excluded_pred` (64 ints), `n_negative_c`, `decoupling_residual` |
  | H5 controls and H3b (D10, D11) | `data_side_only` (C4, an int), `pred_side_only` (C5, a float: the mean over draws), `pred_factor_scalar` (T_b of the cell's backbone), and the grid constants they used, `t_bar` and `r_bar` (the same in every cell, repeated so each file is self-contained) |
  | predictor non-normality (report-only, per backbone, repeated in its cells) | `spectral_radius_over_smax` (64 floats), `overlap_median` (median \|⟨u_ℓ, y_ℓ⟩\| over draws and valid modes) |

  - In memory, `PredSide.t` holds NaN at excluded modes. The canonical writer rejects
    non-finite floats (`upstream_oracle.py` uses the same writer), so the serializer maps
    NaN to `null` and nothing else. A reader maps `null` back to "excluded".
  - **Recomputability.** μ_kℓ = r_k·t_ℓ is recomputable from the stored fields to about
    1e-11 relative, the `%.12g` rounding of each factor. A count recomputed from the
    rounded fields can therefore differ from the filed one for pairs within about 1e-11
    of the threshold. The filed counts, computed in float64 before rounding, are
    authoritative, and `_eps_lo` / `_eps_hi` show how many pairs sit within 1e-6.
- **Why.** 01 §6.4's "full sorted list of μᵢ" would be up to 3,072 × 256 = 786k values ×
  64 draws per cell (about 50 M floats), and it would *discard* the factor structure H3
  tests. The two factors are smaller and strictly more informative. Every aggregate is
  named so Tasks 11 and 13 do not have to guess one.
- **Deviation.** Replaces 01 §6.4 `mu_modes`. Flag 15.

---

## 5. Deviation register

### 5.1 Against upstream `compute_mu_at_init` (`image/src/mu_utils.py` @ `3176215b2d16`)

| # | Upstream (line) | Ours | Why | Vanishes on the oracle fixture? |
|---|---|---|---|---|
| V1 | γ and σ product lists sorted independently, then divided (199–200) | eigenvector pairing, μ_kℓ = r_k·t_ℓ (D1) | Eq. 51 / Table 2; A.4 says sorting miscounts | only when t is constant (F2); F1 shows 0 vs 18 |
| V2 | embedded + pos-embed tokens, pooled over positions (149–165) | raw tokens flattened over positions (D2) | Eq. 1–2; family-independent data side | yes: one token, identity embedding, zero pos-embed |
| V3 | scalar Bernoulli, p = mean(enc_mask_scale) (167–169; train.py:340); the paper's own image μ also uses the nominal p_m1 = 0.85 (Table 19) | exact moments of the real mask distribution (D3) | Eq. 2's definition; Eq. 10 as special case | yes: Bernoulli moments injected analytically |
| V4 | singular values of Σ_X1, sorted (180–181) | Rayleigh quotients c_k on Σ₁₁'s eigenvectors (D4) | pairing (A.4) | yes: unit-diagonal Σ, so a shared basis and ordering |
| V5 | p_tgt = 1 − context_ratio (185), as in the paper's image μ | realized E[target-token fraction] (D5) | M̄₂ = E[M₂], under our token convention | yes: p_tgt = 1 − p = 0.5 by construction |
| V6 | absolute σ > 1e-12 on the product; `inf` for the rest (204–210) | relative 1e-12 per factor (D7) | scale invariance; Cor. 3.3 | yes: exact zeros |
| V7 | single model init | 64-draw ensemble mean (D8) | 01 §6.3 | n/a: one fixed W_p per fixture |
| V8 | batch 128, 30 batches of the train loader | n = min(train_n, 20k), rng(0); anchor masks: 1,024 independent batches of 256, first sample of each (D3) | 01 §6.2; 02 §1.2; Monte-Carlo error (D3) | n/a: all 512 fixture rows |
| V9 | float32 moments → float64 eigensolvers | float64 throughout (01 §6.6) | determinism | yes: the fixture is float32-exact |
| V10 | reports `n_learning`, `frac_learning`, μ quantiles | `unstable_count` + secondaries (D1, D8) | binding statistic | `n_learning` ≡ |U| on F2 |

### 5.2 Against the plan's recommended defaults (Task 2 brief)

| Default | As written in 07 | Reason |
|---|---|---|
| D1: upstream sort becomes a secondary *if* Eq. 31 is the validated form | not a secondary; recorded as V1 | the validated form is Eq. 51 (paired), and upstream's sort is not Eq. 31 either |
| D4: c_k = v_kᵀΣ_X1v_k | same, plus the absolute value and `n_negative_c` | Eq. 51 |
| D5: anchor p_tgt from upstream's convention (0.15) | realized target-union fraction ≈ 0.435 | M̄₂ = E[M₂]; consistency with D3 |
| D13: enc scale (0.85, 1.0) | (0.8, 0.9) | the paper's runs (`run.sh:35`); identical at 8×8 |
| D13: smoke pair from \|U\| = 0 / \|U\| > 0 settings | Case 2 (ordinal) is forced; selection on `frac_unstable` with a separation rule; Case 1 kept only for §8 item 1 option B | \|U\| = 0 is provably unreachable via mask ratio at the D6 init (D13) |
| D3: 1,024 mask draws (round 0 read this as 4 consecutive anchor batches) | 1,024 draws, each the first sample of an independent batch of 256 | batch-level Monte-Carlo error (D3); Flag 16, §8 item 8 |
| D10: C4/C5 as written | same; pooling spelled out | none |
| D1: (new) | `r_tight_tilde` filed report-only (round 0 made it a secondary) | experiment-design §2 pre-lists only max μ and fraction μ > 1 |

---

## 6. The upstream oracle (`tools/upstream_oracle.py` → `tests/golden/upstream_oracle.json`)

### 6.1 Fixture

Every fixture is built so that each float32 operation upstream performs is **exact**: the
tool asserts bit-equality of upstream's Σ_XX, Σ₁₁, Σ_X1, Σ_X1ᵀΣ_X1, W_p and W_pᵀW_p
against float64 numpy. Only the two eigensolvers differ, at about 1e-15 relative, which is
what makes a 1e-6 tolerance honest.

- **Data.**
  - n = 512 samples of a **single token of width 16**, with entries ±1, so Σ has an exactly
    unit diagonal. The tokens are thresholded correlated Gaussians from `default_rng(0)`,
    and they are stored in the golden.
  - The stub encoder has `patch_embed = Identity` and a zero `pos_embed`. With one token,
    pooling over positions *is* flattening, so V2 vanishes.
- **Masks.** Upstream's scalar path with `context_ratio = 0.5`, so target_ratio = 0.5. Our
  side is fed the analytic Bernoulli(0.5) moments, so V3 and V5 vanish. Because Σ has a
  unit diagonal, Σ₁₁ = 0.25Σ + 0.25I shares eigenvectors with Σ_X1 = 0.5Σ, in a monotone
  order, so V4 vanishes.
- **Predictor F1.** Random dyadic weights k/16 with k ∈ [−8, 8]. W_embed is 8×16 and W_proj
  is 16×8 (`default_rng(1)`). This gives rank 8 (8 exact zeros, a D7 test) and distinct
  singular values, which puts μ = 1 inside the spectrum.
- **Predictor F2.** From a Sylvester–Hadamard H₁₆: W_embed = H[:8,:]/4 and
  W_proj = H[:,:8]/8. This gives 8 singular values equal to 0.5 and 8 zeros, so
  t_ℓ ≡ p_tgt/s = 1 and μ_kℓ = r_k. On F2, independent sorting and pairing produce **the
  same multiset**, so V1 vanishes.

### 6.2 What our estimator must reproduce (Task 11 `test_upstream_oracle`)

Tolerance: relative 1e-6 on non-excluded modes. Excluded modes must be ≤ 1e-12 × max in
upstream's list and must be excluded (counted) on ours.

Our side is built through the same entry points P0 uses. The predictor side is
`pred_side_from_matrices(w_p, p_tgt = 0.5)` (D5), with w_p = W_proj · W_embed rebuilt from
the golden's integer numerators and denominators and stacked as a single draw. The data
side is the fixture's Σ with the analytic Bernoulli(0.5) moments.

| Quantity (golden key) | Our quantity | Fixtures |
|---|---|---|
| `eig_Sigma_11` (16) | `DataSide.a` | F1, F2 (shared data side) |
| `eig_Sigma_X1` (16) | sort(\|`DataSide.c`\|) descending (equal to \|c\| in a-order on this fixture) | F1, F2 |
| `eig_WpTWp` (16; 8 ≈ 0) | `PredSide.s²` on non-excluded modes; `n_excluded == 8` | F1, F2 |
| `eig_WpT_M2` (first 8) | p_tgt · `PredSide.s` | F1, F2 |
| `mu_values` (finite, 128) | sorted {r_k·t_ℓ} | **F2 only** |
| `n_learning` = 56, `n_total` = 128 | `unstable_count`, number of non-excluded pairs | **F2 only** |

**Never asserted.**

- F1's `mu_values` and `n_learning`. Upstream's sorted count is 0, ours is 18. That gap is
  V1, documented with its size, not a bug.
- The `documentary_not_asserted` block, which is our paired count from a float64 reference
  inside the tool. Task 11 may use F1 = 18 as a *self*-regression, labelled non-oracle.
- Anything involving V7 or V8.

### 6.3 Mask oracle (Task 5 `test_multiblock_geometry`)

The golden holds upstream `MaskCollator` runs for the 3 anchor configurations and the 7
smoke settings at batch 256: 10,240 samples each (40 batches of 256), positions from torch
seed 0 (Appendix B). Task 5 tests `masks.py` against it in two ways.

**Exact checks (no tolerance).** These catch structural errors that a mean cannot.

- **Size map.** For each smoke setting, `smoke_grid_block_size_map` records 256 step
  seeds as [u_pred, h, w, u_enc, h, w]: the two consecutive uniforms of the step-seeded
  generator and upstream's resulting block sizes. `masks.py`'s size function, fed u_pred
  with the target scale and aspect range and u_enc with the enc scale and aspect 1, must
  reproduce every (h, w). This tests the two-draw order, the fixed enc aspect, the
  `int`/`round` sizing and both guards (§2.3). The u values are float32 draws written with
  12 significant digits; a size could flip only if 64·scale fell within about 1e-11 of an
  integer.
- **Geometry.** Every sample has 4 target blocks of the batch's (h, w). At the anchor,
  targets are 3×3 or 4×3 and the enc block is always 7×7. No block ever covers row 7 or
  column 7 (the exclusive upper bound), so tokens {7, 15, 23, 31, 39, 47, 55, 56–63} are
  never used, at every setting.
- **Context.** Before the crop, every accepted context has more than `min_keep` = 4
  tokens (≥ 5). Plan Task 5's "|context| ≥ 4" is weaker, and `masks.py` must use the
  strict form. After the crop, every context in a batch has the batch-minimum length.
  At the anchor, context ∩ target = ∅ in every sample. At 0.2–0.4, every cropped context
  has exactly 5 tokens.
- **Relaxation order.** A unit test with a stubbed generator that forces 20 consecutive
  rejections must show the **last-sampled** target region leaving the constraint first.

**Distributional checks.** For each of the 7 settings, run `masks.py` with batch semantics
for 40 batches of 256. Compare the mean context fraction, the mean context fraction before
the crop, and the mean target coverage with the golden. The tolerance is
4·√(SE_golden² + SE_ours²), where each SE is the SD of that run's 40 per-batch means
divided by √40; the golden stores `mc_*.sd_batch_means`.

- For the anchor this works out to about ±0.039 on the context fraction and ±0.029 on
  the target coverage.
- Round 0's fixed ±0.02 was about 2 SD on the context fraction, so a correct sampler would
  fail it about one time in twenty. Under a fixed seed that failure would also be
  permanent, which invites seed-shopping. At 4 SD a false failure is about 1 in 10⁴, and
  the exact checks above carry the structural burden. Flag 20.

Upstream's own coverage helper, `estimate_target_mask_coverage` (`mu_utils.py:10–31`,
unused upstream), agrees with our union-coverage measurement: 0.4328 against 0.4353 at the
anchor, and 0.4324–0.4331 against 0.4353–0.4365 across the smoke grid.

---

## 7. Implementation contract (what Tasks 5, 10, 11 and 13 must not guess)

| Item | Pinned in |
|---|---|
| Linear algebra (frozen core): `scipy.linalg.eigh(S)` with S = (A + Aᵀ)/2 and every other argument at its scipy 1.17.1 default, for Σ₁₁ (vectors) and Σ (`eigvals_only=True`); results re-ordered descending. `scipy.linalg.svd(W_p, compute_uv=False, lapack_driver="gesdd")` for s. Report-only diagnostics: `scipy.linalg.svd(W_p, lapack_driver="gesdd")` for u, y and `scipy.linalg.eigvals(W_p)` for the spectral radius. The prototype (Appendix A) uses `numpy.linalg` and is not bound by this row | D2, D4, D5 |
| `DataSide.lam` = eig(Σ) desc; `.a`, `.c` (signed), `.r = \|c\|/a` on non-excluded k; `.n_excluded`; `.decoupling_residual` | D2, D4, D7 |
| `masked_moments(Σ, ρ, P) → (Σ ⊙ P, Σ·diag(ρ))`, where ρ and P are coordinate-level exact means over 1,024 draws | D3 |
| `PredSide.s` (64 × d_fam, desc); `.t = p_tgt/s`, NaN where excluded; `.n_excluded` per draw | D5, D7 |
| `pred_side_from_matrices(w_p: ndarray (n_draws, d_fam, d_fam), p_tgt: float) -> PredSide`, deterministic; `predictor_side(recipe, p_tgt, n_draws, rng)` builds W_p = W_out · W_in from `init_draws` and must call it; `test_upstream_oracle` calls it on the golden's W_p | D5, §6.2 |
| `init_draws`: `default_rng(0)` per backbone; W_in (d_pred × d_fam) drawn before W_out (d_fam × d_pred), 0.02·N(0,1); assert \|w\| < 2 | D6 |
| `unstable_count(r, t, thresh=1.0)`: drop NaN t first; return exactly `int((r[:, None] * t[None, :] > thresh).sum())` without materializing it. Pinned method: sort t ascending, j = searchsorted(t, thresh / r, side="right"), then move each j left while `r[k] * t[j-1] > thresh` and right while `not r[k] * t[j] > thresh` (valid because rounded multiplication is monotone in t). π_k and π_ℓ and `mu_max` = fl(r_max · t_max) follow from the same monotonicity | D1 |
| `test_unstable_count_exact` (Task 11): equality with the materialized brute force, integer for integer, at thresh ∈ {1, 1 − 1e-6, 1 + 1e-6}, on (i) random log-normal r and t and (ii) adversarial t containing thresh / r_k, `nextafter(thresh / r_k, 0)` and `nextafter(thresh / r_k, inf)` for every k | D1 |
| `cell_summary`: the D8 aggregation table, field by field; JSON `null` for excluded t | D8, D15 |
| `degeneracy_report`: per statistic `all_zero`, `all_saturated` (`null` for `mu_max`), `n_distinct`, plus the report-only count of cells with `frac_unstable` ≥ 0.99; fires under the strict reading only | D9 |
| `side_ablations`: t̄ and r̄ pooled geometric means over grid cells (anchor out); C4 over k, C5 over ℓ; output fields `data_side_only`, `pred_side_only`, `pred_factor_scalar`, `t_bar`, `r_bar` | D10, D11, D15 |
| anchor and smoke masks: §2.3 semantics, constants of D13, batch 256; each of the 1,024 μ-mode draws is the first sample of an independently simulated batch | D3, D13 |
| p_tgt = mean target fraction over the same 1,024 draws | D5 |
| smoke-pair grid, `frac_unstable` selection, separation rule with the `rng(12346)` replicate, computed at P0 | D13 |

---

## 8. Decisions pending the user checkpoint

These are the questions only the user can settle, because each touches a binding file or
a pin the hierarchy puts above 07. **07 does not decide them.** For each one, 07 pins a
provisional option so that Tasks 5–13 can proceed. The provisional option is marked
**(pinned until ruled)**, and the reviewer's recommendation is quoted. They are walked
through at plan Task 3 Step 6.

1. **The smoke pair: mask-ratio grid or predictor scale?** (Flags 12, 13, 17; D13)
   - *Option A — the mask-ratio grid* **(pinned until ruled)**. This is what
     experiment-design §6 row 2 says ("mask-ratio knob"). Consequence: Case 2 is forced
     (D13 proof), so G2 is ordinal at best. The grid has about three realized levels
     (0.08 / 0.150 / 0.170), so the separation rule may well select no pair, which
     escalates at P0.
   - *Option B — a predictor-init-scale pair (Eq. 9) for the 2 G2 runs only*, keeping
     D6 for the 24-cell grid. Consequence: |U| = 0 becomes reachable for B1, at an init
     std of at least about 0.12·√r_max (D13 corollary), so Case 1 and the theory's own
     boundary come back. It contradicts experiment-design row 2's "mask-ratio knob", which
     then needs a gloss. Caveat: by I.8 the predictor re-equilibrates to an O(1) scale
     during training, so collapse on images is not guaranteed even at |U| = 0.
   - *Reviewer:* "Recommends (B) … Why: mask ratio provably cannot reach |U| = 0, and the
     grid is near-degenerate at 8×8." If (A) is kept, the Important-4 fixes, now in D13,
     apply.
2. **D9 and the pipeline trigger** (Flags 8, 18; D9). Both sub-items touch
   decision-memo §5, so they must be settled before Task 14 touches real data.
   - *Reading of the trigger.* **Strict (pinned until ruled):** fires only when the count
     is all-zero or all-saturated (every pair in every draw) across the 24 cells under
     every pre-listed secondary; `mu_max` has no saturated state, so saturation never
     fires it. *Looser:* define "saturated" for the trigger as `frac_unstable` ≥ 0.99 in
     a cell, and fire when every cell is saturated in that sense. Consequence of strict:
     a grid of dimension counts can be frozen. Consequence of looser: it amends the
     memo's trigger before any data is seen.
   - *Equilibrium-scale predictor factor (I.8).* Pre-list it as a report-only secondary,
     or not **(not, pinned until ruled)**. Consequence: as report-only it costs nothing
     and shows how much of the saturation is the init scale; it does not change the
     primary.
   - *Reviewer:* pre-list the I.8 factor as report-only, and define "saturated" (for
     example `frac_unstable` ≥ 0.99).
3. **D1 — the primary pairing** (Flag 1). **Paired Eq. 51 primary (pinned until
   ruled).** Option: also file upstream's sorted count on the anchor, report-only, so the
   record ties to upstream's own 1,507 / 147,072. *Reviewer:* accept the paired primary
   and file the sorted count report-only.
4. **D3/D5 — realized mask moments and realized p_tgt** (Flags 4, 7). **Realized (pinned
   until ruled).** They follow Eq. 2's definitions under our mask distribution. The
   alternative is the paper's own image convention, nominal 0.85 / 0.15 (Table 19).
   Consequence of realized: the anchor's t is about 2.9× larger, nearer saturation.
   *Reviewer:* accept the realized moments, noting that the paper's own image μ used
   0.85 / 0.15.
5. **θ\* transfer across N and L** (Flags 12, 19c; D13). **A raw count (pinned until
   ruled)**, because H2 (research-question.md:176–178) thresholds "the unstable-mode
   count". Option: express θ\* in `frac_unstable` units, which needs a marked gloss on
   H2. Consequence of the raw count: n_valid_data·L_valid differs across cells by orders
   of magnitude (N runs from tens of tabular features to 3,072 CIFAR coordinates, and
   L_valid from 96 to 256), so a CIFAR-unit threshold effectively decides H2 in advance
   in small-N domains. *Reviewer:* express θ\* in `frac_unstable` units.
6. **experiment-design §2: oracle, not transcription** (Flag 14; D14). The sentence
   "transcribed from the released code" needs a marked gloss. *Reviewer:* approve.
7. **"Published boundary" wording in 04 §7.3 and 05 P1/G2** (Flags 12, 19b, 19d). There
   is no published CIFAR boundary. Option: amend to "the tabular boundary (Fig. 4) plus
   the 07 D13 pair". Until then both are read through D13. *Reviewer:* amend as stated.
8. **Independent-batch anchor masks** (Flag 16; D3). A pre-freeze deviation from round
   0's "1,024 draws = 4 consecutive batches", **adopted provisionally (pinned until
   ruled)**. The 1,024-draw pin is unchanged; the number of simulated batches goes from
   4 to 1,024. The numbers: the Monte-Carlo SD of the anchor's realized context fraction
   drops from 0.028 to 0.0014, and of p_tgt from 0.019 to 0.0023; cost is under half an
   hour of CPU at P0 and 0 GPU-h. *Option:* revert to 4 consecutive batches and accept
   the 4-batch error, under which 0.7 and 0.85 cannot be told apart. *Reviewer:* found
   the error ("1,024 draws = 4 batches give only 4 independent size/crop draws") and
   asked for "more batches before P0"; this option is the executor's.
9. **C2's spectrum: uncentred `lam` or a token-correlation spectrum?** (Flag 19f; D2.)
   **Uncentred eig(Σ) (pinned until ruled).** experiment-design §5 (line 179) says
   "token-correlation eigenspectrum". Consequence: with uncentred data the top mode is
   the mean, which shifts C2's slope. This is a smaller item, raised by the reviewer as a
   flag without a recommendation.

## Appendix A — Data-free sanity check (plan Task 2 Step 5)

Reproduce with `uv run --frozen python -I tools/mu_sanity_synthetic.py` (numpy 2.3.5,
single-threaded, about 8 minutes on CPU). The script is a **non-frozen prototype** written
from §4. If it ever disagrees with the frozen core, the core wins. Every table below is
copied from its printed output; nothing is retyped.

Before anything else, the script checks its exact counter (D1, §7) against the
materialized product: "63 cases equal to brute force; naive searchsorted(thresh/r) wrong on 32 adversarial rows". The second half of that line is why
§7 pins the product comparison rather than t > 1/r.

### A.1 Predictor side at init (64 D6 draws)

| backbone | (d_fam, d_pred) | p_tgt | n_valid | n_excluded | s_max | t_min | t_median | t_max | geo-mean t (D11) |
|---|---|---|---|---|---|---|---|---|---|
| b1 | (192, 96) | 0.5 | 96 | 96 | 0.156 | 3.2 [3.01, 3.33] | 8.28 | 36.3 [32, 40.5] | 8.88 |
| b2 | (128, 128) | 0.5 | 128 | 0 | 0.13 | 3.86 [3.58, 4.09] | 17.4 | 7.06e+04 [6.22e+03, 2.48e+06] | 27.1 |
| b3 | (256, 256) | 0.5 | 256 | 0 | 0.261 | 1.92 [1.85, 1.98] | 8.68 | 7.14e+04 [1.06e+04, 4.25e+07] | 13.4 |
| dvd-vits4 (ref) | (384, 384) | 0.15 | 384 | 0 | 0.392 | 0.382 [0.371, 0.395] | 1.73 | 2.62e+04 [4.51e+03, 1.86e+06] | 2.68 |

t_min / t_max: mean (resp. median) over draws, [min, max] over draws.

*Reading.*

- B1's W_p (192 × 192, rank 96) loses exactly 96 modes per draw, as D7 expects.
- At std 0.02, s_max ≈ 0.13–0.26 is below p_tgt = 0.5, so **t_min > 1 for all three
  backbones**: every predictor mode alone already favours escape for any data mode with
  r_k > 1/t_min. With the trace lemma (D13), max_k r_k ≥ 1, so the count can never be 0.
- The reference row is upstream's own CIFAR ViT-S/4 predictor (384 → 384) at its
  p_tgt = 0.15. It has t_min < 1, which is why upstream's image count at init is about 1%
  rather than near-saturated (§2.1).
- The D11 scalars give the data-free H3b prediction B2 > B3 > B1.

### A.1b How non-normal is W_p at init? (R5)

| backbone | spectral radius / s_max: median [min, max] | median \|<u_l, y_l>\| | t median | t^R median | geo-mean t | geo-mean t^R | t^R / t (geo) |
|---|---|---|---|---|---|---|---|
| b1 | 0.365 [0.328, 0.442] | 0.0479 | 8.28 | 0.386 | 8.88 | 0.332 | 0.0373 |
| b2 | 0.417 [0.377, 0.504] | 0.0605 | 17.4 | 1.03 | 27.1 | 1.27 | 0.0469 |
| b3 | 0.409 [0.388, 0.465] | 0.0425 | 8.68 | 0.362 | 13.4 | 0.445 | 0.0332 |
| dvd-vits4 (ref) | 0.408 [0.384, 0.427] | 0.0348 | 1.73 | 0.0599 | 2.68 | 0.0731 | 0.0273 |

*Reading.* A normal W_p would show a spectral radius equal to s_max and overlaps
|⟨u_ℓ, y_ℓ⟩| = 1, in which case t^R = t. Ours shows a spectral radius of only 0.37–0.42 of
s_max and median overlaps of 0.04–0.06, about what two unrelated unit vectors in 128–384
dimensions give. That is why Eq. 51's eigenvalue moduli are not p_tgt·s_ℓ here, and why
the Rayleigh alternative t^R, which is D4's rule carried over to the predictor, is 21–30×
smaller than t (geometric means). t^R is a report-only sensitivity readout (D5, D15).

### A.2 Unstable-mode fraction on synthetic spectra

Setup:

- **rotated**: Σ = Q·diag(λ)·Qᵀ with λᵢ = i^-α and Q Haar-random (seeded).
- **rot-corr**: the correlation matrix of that rotated Σ (unit diagonal). This makes
  Bernoulli-mask decoupling exact (residual ≈ 1e-15), but its spectrum is **no longer**
  i^-α; at N = 16 and α = 2, for example, λ₁/λ₂ = 2.87, not 4. Round 0 called these rows
  "unit-diag" and implied an i^-α spectrum.
- Bernoulli masks. Grid: p_ctx = p_tgt = 0.5. **anchor~** is a Bernoulli surrogate at the
  anchor's realized batch-256 fractions, p_ctx = 0.1695 and p_tgt = 0.4353 (Appendix B).
  It is only a surrogate: the real anchor's P is block-structured.

Entries are the mean `frac_unstable` over the 64 draws. **S** means saturated (count =
all pairs in every draw); **0.99999+** means not saturated in every draw but at a
fraction of at least 0.99999; values whose 3-decimal rounding would reach 0.999 are shown
with 5 decimals; the rest with 3. The three **t^R** columns repeat the count with the
Rayleigh alternative of A.1b in place of t (report-only; D5).

| mask | spectrum | α | N | r range | B1 | B2 | B3 | B1 (t^R) | B2 (t^R) | B3 (t^R) |
|---|---|---|---|---|---|---|---|---|---|---|
| grid | rotated | 0.5 | 16 | [0.79, 1.36] | S | S | S | 0.175 | 0.495 | 0.270 |
| grid | rotated | 0.5 | 496 | [0.719, 1.83] | S | S | S | 0.160 | 0.479 | 0.262 |
| grid | rotated | 0.5 | 3,072 | [0.688, 1.93] | S | S | S | 0.158 | 0.476 | 0.260 |
| grid | rotated | 1.0 | 16 | [0.534, 1.58] | S | S | 0.99998 | 0.144 | 0.459 | 0.250 |
| grid | rotated | 1.0 | 496 | [0.406, 1.96] | S | S | 0.979 | 0.082 | 0.374 | 0.202 |
| grid | rotated | 1.0 | 3,072 | [0.33, 1.99] | 0.99999+ | S | 0.935 | 0.062 | 0.340 | 0.183 |
| grid | rotated | 2.0 | 16 | [0.193, 1.73] | 0.972 | 0.994 | 0.905 | 0.073 | 0.342 | 0.185 |
| grid | rotated | 2.0 | 496 | [0.0546, 1.99] | 0.446 | 0.703 | 0.489 | 0.007 | 0.143 | 0.074 |
| grid | rotated | 2.0 | 3,072 | [0.0257, 2] | 0.103 | 0.429 | 0.284 | 0.002 | 0.082 | 0.042 |
| grid | rot-corr | 0.5 | 16 | [0.721, 1.39] | S | S | S | 0.175 | 0.494 | 0.270 |
| grid | rot-corr | 0.5 | 496 | [0.643, 1.83] | S | S | S | 0.160 | 0.478 | 0.261 |
| grid | rot-corr | 0.5 | 3,072 | [0.668, 1.93] | S | S | S | 0.158 | 0.476 | 0.260 |
| grid | rot-corr | 1.0 | 16 | [0.411, 1.62] | S | S | 0.993 | 0.144 | 0.454 | 0.248 |
| grid | rot-corr | 1.0 | 496 | [0.156, 1.97] | 0.986 | 0.998 | 0.930 | 0.086 | 0.366 | 0.198 |
| grid | rot-corr | 1.0 | 3,072 | [0.15, 1.99] | 0.961 | 0.991 | 0.889 | 0.067 | 0.333 | 0.180 |
| grid | rot-corr | 2.0 | 16 | [0.0576, 1.79] | 0.812 | 0.902 | 0.792 | 0.084 | 0.321 | 0.175 |
| grid | rot-corr | 2.0 | 496 | [0.000744, 1.99] | 0.200 | 0.365 | 0.279 | 0.019 | 0.100 | 0.054 |
| grid | rot-corr | 2.0 | 3,072 | [0.000133, 2] | 0.080 | 0.179 | 0.132 | 0.008 | 0.046 | 0.024 |
| anchor~ | rotated | 0.5 | 16 | [0.764, 1.55] | S | S | S | 0.143 | 0.461 | 0.251 |
| anchor~ | rotated | 0.5 | 496 | [0.688, 4.07] | S | S | S | 0.129 | 0.439 | 0.239 |
| anchor~ | rotated | 0.5 | 3,072 | [0.622, 5.01] | S | S | S | 0.126 | 0.433 | 0.236 |
| anchor~ | rotated | 1.0 | 16 | [0.527, 2.17] | S | S | 0.998 | 0.123 | 0.431 | 0.235 |
| anchor~ | rotated | 1.0 | 496 | [0.402, 5.41] | S | S | 0.954 | 0.063 | 0.342 | 0.186 |
| anchor~ | rotated | 1.0 | 3,072 | [0.323, 5.8] | 0.992 | S | 0.888 | 0.044 | 0.304 | 0.165 |
| anchor~ | rotated | 2.0 | 16 | [0.21, 2.92] | 0.953 | 0.987 | 0.901 | 0.076 | 0.342 | 0.187 |
| anchor~ | rotated | 2.0 | 496 | [0.0563, 5.68] | 0.510 | 0.745 | 0.526 | 0.007 | 0.154 | 0.081 |
| anchor~ | rotated | 2.0 | 3,072 | [0.0264, 5.87] | 0.138 | 0.462 | 0.307 | 0.002 | 0.087 | 0.045 |
| anchor~ | rot-corr | 0.5 | 16 | [0.609, 1.87] | S | S | 0.99995 | 0.143 | 0.456 | 0.248 |
| anchor~ | rot-corr | 0.5 | 496 | [0.52, 4.09] | S | S | 0.99879 | 0.130 | 0.436 | 0.238 |
| anchor~ | rot-corr | 0.5 | 3,072 | [0.548, 5.01] | S | S | 0.99850 | 0.127 | 0.432 | 0.236 |
| anchor~ | rot-corr | 1.0 | 16 | [0.296, 2.73] | 0.993 | 0.99971 | 0.957 | 0.123 | 0.412 | 0.227 |
| anchor~ | rot-corr | 1.0 | 496 | [0.1, 5.46] | 0.891 | 0.959 | 0.824 | 0.073 | 0.314 | 0.173 |
| anchor~ | rot-corr | 1.0 | 3,072 | [0.0959, 5.81] | 0.822 | 0.924 | 0.765 | 0.057 | 0.279 | 0.153 |
| anchor~ | rot-corr | 2.0 | 16 | [0.0355, 3.74] | 0.677 | 0.817 | 0.689 | 0.089 | 0.287 | 0.163 |
| anchor~ | rot-corr | 2.0 | 496 | [0.000448, 5.77] | 0.149 | 0.290 | 0.220 | 0.023 | 0.084 | 0.048 |
| anchor~ | rot-corr | 2.0 | 3,072 | [8.01e-05, 5.88] | 0.059 | 0.138 | 0.102 | 0.009 | 0.038 | 0.021 |

Other things the full output shows (it also prints SD, min, max, |π_kU|, |π_ℓU|, r̃_tight
and a sorted count per cell):

- The per-draw SD of the count is small: at most 4.1% of the mean (grid, rotated, α = 2,
  N = 3,072, B1) and at most 0.5% of the pair count.
- r̃_tight equals min(N, L_valid) in every draw of every cell but one. The exception is 1
  draw of 6,912 (anchor~, rot-corr, α = 2, N = 16, B1), at 15 of 16. It is degenerate at
  init, which is one more reason it is report-only (D1).
- The sorted count, which isolates V1 (products of |c| and of a sorted independently;
  upstream additionally uses singular values of Σ_X1, so this is not upstream's full
  estimator), departs from the paired count in **both** directions. The paired/sorted
  ratio runs from 0.68 to 3.06 (first 8 draws). In 39 of the 108 cells the sorted form is
  saturated while the paired one is not. V1 is therefore not a monotone correction.
- Trace lemma (D13): the smallest max_k r_k over the 108 cells is 1.36, and over 300
  random block-mask cases on uncentred, non-unit-diagonal data it is 1.015. The
  a-weighted mean of r is 1 to rounding in every Bernoulli cell, as it must be when every
  c_k ≥ 0.

### A.3 Verdict

**Plan Step 5's stop condition does not fire: the count is not degenerate for every
plausible spectrum. Work proceeds. But the safety net round 0 relied on for saturation
does not exist as written (D9), so the concern goes to the user (§8 item 2).**

- **It is never zero.** In every one of the 108 (spectrum, N, mask, backbone) cells, the
  count is above 0 in every draw; the minimum mean fraction is 0.059. That is forced, not
  observed: max_k r_k ≥ 1 and t_min > 1 (D13 proof).
- **It saturates for flat spectra.** It is saturated in 33 of the 36 α = 0.5 cells, and the
  other three (anchor~, rot-corr, B3) sit at 0.9985 or above. At α = 1, 12 of the 18
  grid-mask cells are saturated or at 0.99 or above (the minimum is 0.889), and the
  anchor~ minimum is 0.765. Overall, 58 of the 108 cells have `frac_unstable` ≥ 0.99.
- **It has real dynamic range only when the spectrum decays at least about as fast as
  i^-2.** At α = 2 the fractions are 0.06–0.99 and vary by dataset size N, by backbone
  (B2 is highest in all 12 rows, consistent with T_B2 being largest), and by mask.
- **R5 moves the whole picture.** With t^R in place of t no cell saturates, and the
  fractions span 0.002–0.49 (0.13–0.49 at α = 0.5). Which side of "near saturation" the
  real grid lands on is decided mostly by R5 (D5, Flag 6), not by the data.

**What carries forward.**

- Near saturation the count is essentially n_valid_data·L_valid, a dimension count
  (D9). Real raw-token spectra flatter than about i^-1 will put cells there.
- Under the strict reading of the pipeline trigger pinned in D9, `mu_max` has no
  saturated state, so **even an all-saturated grid would not fire the trigger**, and
  "most cells near saturation" fires nothing. Round 0 said the gate-1
  `degeneracy_report` would catch this. It would not. The report now prints the number
  of cells with `frac_unstable` ≥ 0.99, report-only, so the user sees it before the
  freeze, and whether to loosen the trigger is §8 item 2.
- Nothing in this appendix tunes a constant to avoid saturation.

---

## Appendix B — Oracle numbers (`tests/golden/upstream_oracle.json`)

**Provenance.**

- Upstream file sha256:
  - `image/src/mu_utils.py`: `8f3bc7ed77aacc50c7ee09378f5de2841e229977e5db3437019eabb8289dd5fd`
  - `image/src/masks/multiblock.py`: `25c2ed09ff17e48899f4121c743c2b460390667838342e4fdf64610246f7f9a1`
- Torch 2.15.0+cu132, CPU only.

**Data side (F1 = F2).**

- `eig_Sigma_11` = 0.8232, 0.7404, …, 0.3367, 0.3252.
- `eig_Sigma_X1` = 1.1464, 0.9808, …, 0.1734, 0.1504.

**Predictor side and counts.**

| | `eig_WpTWp` (non-zero) | `n_learning` (upstream, sorted) | paired count (ours, documentary) | min \|μ − 1\| paired |
|---|---|---|---|---|
| F1 | 5.561, 4.024, 2.822, 1.606, 1.018, 0.554, 0.179, 0.153 (+ 8 zeros) | **0** / 128 (μ₅₀ = 0.342) | **18** / 128 | 0.0166 |
| F2 | 0.25 × 8 (+ 8 zeros) | **56** / 128 (μ₅₀ = 0.884) | **56** / 128 | 0.0525 |

**Masks, anchor configurations** (10,240 samples per configuration):

| Config | enc scale | batch | mean target union | mean context (range) | context before crop | enc block | target blocks | overlaps / relaxations |
|---|---|---|---|---|---|---|---|---|
| `paper_runs_b128` | (0.8, 0.9) | 128 | 0.4326 (SD 0.075) | 0.1807 (6–17 tok) | 0.3330 | 7×7 always | 3×3, 4×3 | 0 / 0 |
| `paper_runs_b256` | (0.8, 0.9) | 256 | 0.4353 (SD 0.074) | 0.1695 (6–16 tok) | 0.3303 | 7×7 always | 3×3, 4×3 | 0 / 0 |
| `yaml_b128` | (0.85, 1.0) | 128 | 0.4326 | 0.1807 | 0.3330 | 7×7 always | 3×3, 4×3 | 0 / 0 |

`yaml_b128` is identical to `paper_runs_b128` in every recorded statistic. The tokens never
used by either mask are {7, 15, 23, 31, 39, 47, 55, 56–63}, and the never-context set is the
same 15 tokens.

**Monte-Carlo error of a 1,024-draw estimate** (`mc_context_fraction`,
`mc_target_coverage`). "Consecutive" uses 1,024 // batch whole consecutive batches, measured
over the 10 disjoint groups in the run and predicted from the SD of the per-batch means;
"independent" is the per-sample SD / √1,024 that the D3 rule achieves.

| Config | context: per-batch means [min, max] | context SD, consecutive (measured / predicted) | context SD, independent | target SD, consecutive (measured / predicted) | target SD, independent |
|---|---|---|---|---|---|
| `paper_runs_b128` | [0.094, 0.266] | 0.0177 / 0.0150 | 0.00131 | 0.0131 / 0.0122 | 0.00234 |
| `paper_runs_b256` | [0.094, 0.250] | 0.0284 / 0.0220 | 0.00136 | 0.0188 / 0.0164 | 0.00231 |

**Smoke grid at batch 256** (`smoke_grid_upstream`; same seeds, so `smoke_c085` equals
`paper_runs_b256` key for key, and the tool asserts it):

| Setting | enc scale | enc block, 4,096 seeds | before crop | mean context | tokens per batch after crop | mean target | relaxations | overlap samples | context SD: consecutive / independent |
|---|---|---|---|---|---|---|---|---|---|
| `smoke_c020` | (0.15, 0.25) | 3×3 2,208, 4×4 1,888 | 0.1052 | 0.0781 | 5 (all 40) | 0.4365 | 432 | 315 | 0 / 0 |
| `smoke_c030` | (0.25, 0.35) | 4×4 3,224, 5×5 872 | 0.1169 | 0.0781 | 5 (all 40) | 0.4360 | 193 | 166 | 0 / 0 |
| `smoke_c040` | (0.35, 0.45) | 5×5 4,096 | 0.1348 | 0.0781 | 5 (all 40) | 0.4363 | 39 | 39 | 0 / 0 |
| `smoke_c050` | (0.45, 0.55) | 5×5 1,419, 6×6 2,677 | 0.1743 | 0.0809 | 5–8 | 0.4365 | 15 | 15 | 0.0037 / 0.00026 |
| `smoke_c060` | (0.55, 0.65) | 6×6 4,096 | 0.1990 | 0.0824 | 5–7 | 0.4364 | 2 | 2 | 0.0047 / 0.00024 |
| `smoke_c070` | (0.65, 0.75) | 6×6 921, 7×7 3,175 | 0.2978 | 0.1500 | 5–16 | 0.4360 | 0 | 0 | 0.0322 / 0.00177 |
| `smoke_c085` | (0.8, 0.9) | 7×7 4,096 | 0.3303 | 0.1695 | 6–16 | 0.4353 | 0 | 0 | 0.0284 / 0.00136 |

Target blocks are 3×3 or 4×3 at every setting (the target size does not depend on the enc
scale). The target SD of a 1,024-draw mean is 0.018–0.019 consecutive and 0.0023–0.0024
independent at every setting. `smoke_grid_block_size_map` adds, per setting, the 256-seed
size map that §6.3's exact test replays.

**Golden.** `tests/golden/upstream_oracle.json`, regenerated in fix round 1 with the usage
line of `tools/upstream_oracle.py`. Every key present in round 0 is unchanged; the new keys
are the smoke grid, the size maps, the Monte-Carlo blocks, the per-batch records, the
pre-crop context sizes and the never-context sets. sha256
`90bb08c292c969b6f08d540d4edd6e574dd137d7fb4a4375d0027ad2642aaa46`.

---

## Flags for red-team

**Raised 2026-11-09 (Phase 1, Task 2); revised in fix round 1. The executor's proposed
adjudications are in `99-redteam-report.md` §6, "Phase-1 implementation findings". Every
item that needs the user is in §8, which this list cross-links.**

1. **D1 — paired, not sorted.** The primary count uses Eq. 51's eigenvector pairing on the
   data side. The upstream sort is not adopted, even as a secondary. §5 calls Table 2's
   metric the "singular-value form", but C.7 defines it by Eq. 51, and A.4 says Eq. 31
   matches Eq. 51 only when the orderings coincide. §8 item 3.
2. **D1 — `r_tight_tilde` is report-only.** Round 0 added it as a pre-listed secondary;
   experiment-design §2 (lines 86–87) pre-lists only max μ and fraction μ > 1, so it is
   demoted and kept out of the pipeline trigger. It sits at min(N, L_valid) in all but 1
   of 6,912 synthetic draws, so it is likely uninformative at init.
3. **D2 — raw tokens, not upstream's embedded and pooled tokens** (V2).
4. **D3 — exact mask moments, not upstream's scalar p = 0.85** (V3). The anchor's realized
   context is 0.17. The paper's own image μ also used the nominal 0.85 (Table 19). §8
   item 4.
5. **D4 — Rayleigh-quotient c_k with the absolute value; `n_negative_c` reported** (V4).
6. **D5/R5 — singular values, and why this is 07's most load-bearing choice.**
   - q_ℓ comes from singular values (p_tgt·s_ℓ). That agrees with Eq. 31, upstream
     (`mu_utils.py:192`) and the paper's K.1 probe. It does **not** agree with Eq. 51 or
     literal Eq. 7 for our non-normal W_p (spectral radius 0.37–0.42 of s_max).
   - Consequently 07 claims neither Proposition C.4's upper bound nor Lemma 3.4's exact
     eigenvalue count; both need C.6's (A2). Theorem A.2(v) says singular values can
     report instability where nothing grows.
   - D4's own Rayleigh rule applied to the predictor (t^R) is 21–30× smaller and moves
     Appendix A from mostly saturated to 0.002–0.49, never saturated. D4 and D5 therefore
     extend Eq. 7 in opposite ways. The asymmetry is argued in D4 (small, measured
     data-side mismatch; total predictor-side mismatch at init), but it is a choice.
   - D12's "β changes no count" depends on R5.
   - t^R and the non-normality diagnostics are filed report-only (D15).
7. **D5 — anchor p_tgt is the realized 0.435, not upstream's 0.15** (V5). This departs
   from the plan's default and from the paper's own image computation. p_tgt as a
   target-token fraction is a convention (§1.1). §8 item 4.
8. **D9 — init-time μ only; the scope risk is recorded.** Escalating to the
   equilibrium-scale predictor factor is documented, not adopted, and would amend D9.
   Round 0 called it the escalation path "if `degeneracy_report` fires"; under the strict
   trigger the report cannot fire on saturation (Flag 18). §8 item 2.
9. **D10 — pooled-over-modes geometric means;** C4/C5 count modes, not pairs.
10. **D12 — EMA is not a μ input.** This corrects 01 §5.2/§6.2, 02 §1.4 and 05 §4.2 item 6.
    Upstream's EMA matches our pin, which closes 99 §5 unresolved #1. It conflicts with
    research-question.md:57 (Flag 19a), and it depends on R5 (Flag 6).
11. **D13 — anchor enc scale (0.8, 0.9), not (0.85, 1.0).** The distribution is identical
    at 8×8. The source changes from EB-JEPA to DvD `multiblock.py`, quirks included. The
    sampler description is corrected in round 1: two separate size draws (target first),
    a fixed context aspect of 1, the `w ≥ W` guard, and last-sampled-first relaxation.
12. **D13 — smoke-pair Case 2 is forced.** The trace lemma proves |U| ≥ L_valid for every
    mask setting at the D6 init, on any data, so G2 can only be ordinal on the mask-ratio
    grid. This changes how 05's G2 "collapse-side" is read, and it makes θ\* a CIFAR-unit
    count whose transfer across N and L is unresolved. §8 items 1, 5, 7.
13. **D13 — the predictor-scale smoke pair (Eq. 9) is the only route to |U| = 0** at init.
    For B1 it needs s_min ≥ p_tgt·r_max, an init std of at least about 0.12·√r_max. It is
    not adopted, because it would contradict experiment-design's "mask-ratio knob" and
    touch D6. §8 item 1.
14. **D14 — oracle, not transcription.** Supersedes 01 §6.1/§6.3. The sentence in
    experiment-design §2 ("transcribed from the released code") needs a marked gloss. §8
    item 6.
15. **D15 — `r_modes` + `t_modes_per_draw` replace `mu_modes`;** every aggregate is named,
    and excluded t is JSON `null`.
16. **D3 — independent-batch anchor masks (pre-freeze deviation).** Each of the 1,024
    μ-mode draws is the first sample of its own simulated batch of 256, instead of round
    0's 4 consecutive batches. The 1,024-draw pin is unchanged. The Monte-Carlo SD of the
    anchor's realized context falls from 0.028 to 0.0014 (p_tgt: 0.019 to 0.0023), for
    under half an hour of CPU and 0 GPU-h. Adopted provisionally; §8 item 8.
17. **D13 — the smoke grid is near-degenerate at 8×8, and the selection rule is new.**
    0.2–0.4 crop to exactly 5 context tokens in every batch, 0.5–0.6 to 5–8, and the
    realized context spans only 0.078–0.170. Selection uses `frac_unstable`, requires a
    3-SE separation plus agreement on a replicate mask stream `rng(12346)`, and escalates
    to the user at P0 if no pair separates. `rng(12346)` is a new pre-freeze constant,
    used only by this rule.
18. **D9 — the pipeline trigger is read strictly.** It fires only on an all-zero or
    all-saturated grid under every pre-listed secondary. `mu_max` has no saturated state,
    so saturation never fires it. Round 0's A.3 and 99 §6.2 #18 misread this. "Saturated"
    is now defined (every pair in every draw). A looser reading is §8 item 2.
19. **Binding-document conflicts, named and not edited** (`research/question/*` is
    binding; 07 is lower in the hierarchy, so each needs a user ruling or a marked gloss):
    - a. research-question.md:57 — "EMA rate, mask ratio, and predictor scale are
      equivalent knobs on μ" against D12. Gloss needed.
    - b. research-question.md:62 — the boundary "confirmed across 800+ Tabular-JEPA
      configs plus CIFAR/STL/ImageNet I-JEPA" against 01 flag 12 and K.2 (the image
      init-time quantity is "null"). Gloss needed; §8 item 7.
    - c. research-question.md:178 — θ\* "calibrated once on the theory's published
      home-regime boundary plus our CIFAR anchor cell" against D13 Case 2, which drops
      the published-boundary half. §8 item 5.
    - d. experiment-design.md:204 and :242 — "straddle the published μ boundary" and
      "reproduce the published boundary on CIFAR" against D13 (there is no published
      CIFAR boundary, and mask ratio cannot reach |U| = 0). §8 items 1, 7.
    - e. experiment-design.md:86–87 — the pre-listed secondaries are max μ and fraction
      μ > 1. Resolved by demoting `r_tight_tilde` to report-only (Flag 2); no gloss
      needed.
    - f. experiment-design.md:179 — C2 uses the "token-correlation eigenspectrum", but
      `DataSide.lam` is the uncentred second moment's spectrum (D2). §8 item 9.
20. **§6.3 — Task 5's mask tests change.** The fixed ±0.02 tolerance becomes
    4·√(SE_golden² + SE_ours²) (about ±0.039 on the anchor's context fraction), and exact
    checks are added: the size map, the strict `> min_keep`, the crop, and the relaxation
    order. Plan Task 5's "|context| ≥ 4" and "±0.02" are superseded by §6.3.
