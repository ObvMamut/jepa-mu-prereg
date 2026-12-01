# 07 — μ Estimator Spec: Reconciling the Paper, the Upstream Code, and Our Pins

**Status:** binding definition of the μ pre-flight gauge for gate 1 (P0). Written
2026-11-09 (Phase 1, Task 2) and revised the same day after red-team round 0 (fix round 1).
The user ruled on every item that only the user could settle at the gate-1 design
checkpoint (2026-11-09, plan Task 3 Step 6). Task 3b wrote those rulings in: §8 is now the
record of the rulings, and D1, D2, D3, D6, D8, D9, D13, D15, §6.3, §7 and Appendix A follow
them. It supersedes the estimator text of `01-model.md` §6.3 and the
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
- §7 is the implementation contract for Tasks 5, 10, 11, 12 and 13. §7.1 pins the exact
  signatures, which supersede the plan's where they differ.
- §8 records the user's checkpoint rulings (2026-11-09; items 1–11 from the first
  checkpoint, items 12–14 from the second), item by item: what was asked, what was
  ruled, and where in 07 and its siblings the ruling is written.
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
| g | predictor init gain: both D6 maps multiplied by g, so s scales by g² and t by 1/g². g = 1 everywhere except the smoke init-gain grid (D6, D13) |
| s_eq, t_eq | the I.8 readout: s rescaled per draw so that s_max = 1, and t_eq = p_tgt/s_eq (filed report-only; an exploratory secondary since the user's P0 decision, D9) |
| C = Cov(x) | centred covariance of x, the input of the C2 control only (D2) |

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
        X --> C2["C = centred covariance → lam_centred<br/>C2 control only, never μ (D2)"]
    end
    subgraph PRED["Predictor side (per backbone; data-free)"]
        I["64 init draws, rng(0)<br/>W_in, W_out ~ N(0, 0.02²) (D6)<br/>× gain g on the smoke init grid only (D13)"] --> WP["W_p = W_out · W_in"]
        WP --> SV["scipy SVD → s_ℓ<br/>exclude s_ℓ ≤ 1e-12·s_max (D7)"]
        SV --> T["t_ℓ = p_tgt / s_ℓ<br/>(D5; R5: singular values)"]
    end
    R --> MU["μ_kℓ = r_k · t_ℓ (D1)<br/>exact fl(r·t) > 1 count, per draw"]
    T --> MU
    MM -. p_tgt .-> T
    MU --> AGG["per-draw stats, then mean / SD / min / max (D8)<br/>secondaries, ablations C4/C5 (D10), H3b scalar (D11)<br/>report-only: I.8 readout (D9), upstream sorted count (D1)"]
    AGG --> OUT["per-cell canonical JSON<br/>stores r and per-draw t (D15)"]
    AGG --> DEG["degeneracy_report.json<br/>24 primary cells → pipeline trigger (D9)"]
    AGG --> SP["smoke_pair.json<br/>init-gain grid → -mulo / -muhi (D13)"]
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
    exactly (§7). As built, every count is `aggregate._n_above` on the sorted valid t.
    The cell counts call it per draw and threshold inside `aggregate.cell_summary`. The
    public `aggregate.unstable_count`, which `side_ablations` uses for C4 and C5, wraps
    it. It is **not** the same as testing t_ℓ > thresh / r_k, which rounds differently
    near the boundary (Appendix A's self-check finds 32 adversarial rows where the two
    disagree).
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
  - The exact semantics are pinned because the count is hashed at gate 1. They fix how a
    computed product is *compared*, not how r_k and t_ℓ are *computed*. Two implementations
    agree bit for bit only if they also evaluate every expression in the order §7's
    "Evaluation order" row gives, on the pinned numpy / scipy / OpenBLAS, single-threaded.
    - An implementation that reorders any of those expressions still agrees to about 1e-14
      relative in r and t. The clean-room oracle measured this: computing M as
      V_vᵀ(Σ_X1V_v) instead of (V_vᵀΣ_X1)V_v moves r by up to 6.9e-15 (Flag 38).
    - Its counts can then differ only on pairs within that distance of the threshold.
      The threshold audit bounds how many such pairs a cell has: they all lie between
      the `_eps_lo` and `_eps_hi` thresholds, so `unstable_count_eps_lo` −
      `unstable_count_eps_hi` is an upper bound.
    - The bit-for-bit guarantee is therefore the determinism contract's (01 §6.6): same
      code, same machine. Across implementations it holds only under the §7 order, and
      only when both use the same mask moments, which come from the hashed `masks.py`
      stream (Flag 40).
- **Mirrors.** Eq. 7 (structure), Eq. 51 (absolute values on the data side), Eq. 52
  (report-only), and Lemma 3.4 (why |U| is the count, under its assumptions).
- **Deviation.** Upstream sorts the product lists independently (`mu_utils.py:199–200`).
  That is **neither** Eq. 31, which sorts the *factor* spectra, **nor** Eq. 51. A.4 says
  sorting "can miscount the unstable directions".
  - The plan's D1 made the sorted form a pre-listed secondary *only if* Eq. 31 was the
    validated form. It is not, so the sorted count is **not** a secondary. Upstream's
    pairing is recorded as deviation V1 (§5), and its size is measured on the oracle
    fixture: upstream sorted count 0 against our paired count 18 on F1 (Appendix B).
    The user ruled (2026-11-09, §8 item 3) that the paired count stays the primary and
    that upstream's sorted count is **also filed, report-only, on the anchor row only**
    (recipe below). The anchor row is three cells, anchor × b1/b2/b3, and the sorted
    count is a diagnostic that does not tie to upstream's 1,507 / 147,072. The user
    confirmed both readings on 2026-11-09 (§8 item 14).
  - `r_tight_tilde` was a pre-listed secondary in round 0. experiment-design §2
    (lines 86–87) pre-lists only max μ and fraction μ > 1, so it is demoted to
    report-only. It is the paper's headline validated statistic, so it is still filed.
    Appendix A shows it sits at, or a hair below, min(N, L_valid) at init in every
    synthetic cell, so it is expected to be uninformative here. Flags 1, 2.
- **Upstream's sorted count, report-only (ruled by the user 2026-11-09, §8 item 3).**
  - *Where.* The three anchor-row cells only: `cifar100__b1`, `cifar100__b2`,
    `cifar100__b3`. No other cell files it, including `cifar100ctx85` and
    `cifar100pis0002`, whose configuration equals the anchor's. The ruling's wording was
    "the anchor cell only". Three cells are consistent with ruling 11, which computes
    anchor μ for all three backbones. The user confirmed this reading on 2026-11-09
    (§8 item 14).
  - *Fields.* `upstream_sorted_count` (the mean over the 64 draws of count_i),
    `upstream_sorted_total` (the mean of total_i) and `upstream_sorted_frac` (the mean of
    count_i / total_i). They never enter the trigger (D9), the smoke-pair rule (D13) or
    any hypothesis test.
  - *Recipe.* It mirrors `mu_utils.py:179–222` step by step, applied to **our** factors:
    1. a = the D4 eigenvalues of Σ₁₁, all N of them, descending, each clamped at 0
       (`eig_Sigma_11`, `.clamp(min=0)`, lines 179, 188).
    2. γ_data = √max(0, λ), where λ are the eigenvalues of (B + Bᵀ)/2 with
       B = Σ_X1ᵀΣ_X1, from `scipy.linalg.eigh(eigvals_only=True)`, descending (lines
       180–181: the singular values of Σ_X1, V4).
    3. Per draw i, take all d_fam singular values s from the D5 SVD, with no D7
       exclusion: p = s² and q = p_tgt·s (lines 183, 189, 192). Upstream computes p as
       `eigvalsh(W_pᵀW_p)`. The SVD gives the same values to rounding, and the
       difference can matter only for modes that step 5's absolute floor already
       drops. p_tgt is the cell's realized value (D5), not upstream's 0.15.
    4. σ_all = vec(a ⊗ p) and γ_all = vec(γ_data ⊗ q), each N·d_fam long, each sorted
       descending, **independently** (lines 187–200).
    5. valid_j ⇔ σ_sorted,j > 1e-12, an absolute floor (line 204).
    6. μ_j = γ_sorted,j / σ_sorted,j on valid j, a float64 **quotient** as upstream
       computes it, not D1's product. count_i = #{valid j : μ_j > 1.0} and
       total_i = #{valid j} (lines 206–222, `n_learning` and `n_total`).
  - *What it ties to, and what it does not.* Upstream's own recorded anchor count,
    1,507 of 147,072 (§2.1), also carries V2 (embedded, pooled tokens), V3 (p = 0.85),
    V5 (p_tgt = 0.15) and V7 (one init). This field changes only the pairing (V1) on our
    factors, so it is **not** expected to reproduce 1,507 / 147,072. Set beside our
    paired count, it isolates V1's size on the real anchor. Set beside upstream's number,
    it shows how much the remaining deviations move the count. The ruling's wording
    ("so the record ties to upstream's 1,507 / 147,072") cannot be met for that reason.
    The user confirmed on 2026-11-09 that the field stays a report-only diagnostic and
    is not required to tie (§8 item 14; Flag 25).
  - *Inputs* (§7): `DataSide.a_all` (step 1), `DataSide.gamma_data` (step 2),
    `PredSide.s` and `PredSide.p_tgt` (step 3). Every data side computes `a_all` and
    `gamma_data`, so no pool row is a special case in code. Only the three anchor-row
    cells file the result.
  - *Cost.* Two sorts of 589,824 (B1) or 786,432 (B3) values per draw, which is about
    1.5 s per 64 sorts single-threaded. The extra 3,072² `eigh` for `gamma_data` takes
    about 10 s per CIFAR data side. There are 25 such data sides, including the
    replicates (D3), so that is about 4 min in all; every other row has N ≤ 1,196 and
    costs well under a second. The total is 0 GPU-h.

### D2 — Data space

- **Rule.**
  - x is the tokenizer output, before any learned embedding: the T tokens are
    concatenated in token order into x ∈ ℝᴺ, with N = Σ over tokens of the token width
    (= T·D_raw when every token has width D_raw). The CIFAR anchor has
    N = 64·48 = 3,072. `tokenizers.flatten` produces x as a C-contiguous float64 (n, N)
    array (exact from float16/float32), and `tokenizers.coord_token_index` gives the (N,)
    int64 token of each coordinate (03 §1b.4, the paragraph that defines N).
  - Samples: the n = min(n_train, 20,000) **train-split** rows listed in the dataset's
    `mu_subsample.json` (01 §6.2, 03 §5.1), in file order. 01 §6.2 calls this sample count
    "N". 07 follows the paper instead: N is the dimension of x and n is the number of
    samples. How the rows are drawn, and how μ reads them (Flag 38, F3):
    - **Prep draws the list once.** `jepa_mu.data.splits.subset(n_train, 20000, seed=0)` is
      `np.sort(np.random.default_rng(0).choice(n_train, size=min(20000, n_train),
      replace=False))`: distinct indices, sorted ascending. `splits.write_index_file`
      writes them with their seed, and the manifest records the file's sha256
      (`split_sha256.mu_subsample`).
    - **The μ pipeline never redraws them.** It reads them through the frozen, train-only
      reader `jepa_mu.mu.reader`, not through `jepa_mu.data.registry` (commit 71d63f4).
      `reader.load_train` checks `train.npz`'s sha256 against the manifest's
      `processed_sha256` and its row count against `split_counts.train`.
      `reader.load_index` checks `mu_subsample.json`'s sha256 against
      `split_sha256.mu_subsample`. `predict._subset` then asserts `seed == 0` and
      `len == min(20000, n_train)`.
    - **Why read rather than redraw.** A redraw is one more piece of code that must match
      prep's bit for bit. Reading the hashed list means the rows μ sees are the rows the
      manifest certifies. The reader also cannot name `val.npz`, `test.npz` or `splits/`, so
      μ cannot touch held-out data (03 §0).
  - Σ = XᵀX / n, **uncentred**, float64, then symmetrized as (Σ + Σᵀ)/2.
  - `DataSide.lam` holds the eigenvalues of Σ in descending order, from
    `scipy.linalg.eigh(S, eigvals_only=True)` with S the symmetrized Σ (§7). It is
    report-only. C2 does not read it.
  - **C2's input is `DataSide.lam_centred`** (ruled by the user 2026-11-09, §8 item 9).
    It is the eigenvalues of the **centred, not standardized** covariance of the same
    flattened raw-token subsample (the same n rows, in the same order):
    1. X_c = X − 1·x̄ᵀ, where x̄ is the mean of X's n rows, in float64;
    2. C = X_cᵀX_c / n (divisor n, not n − 1), then symmetrized as (C + Cᵀ)/2;
    3. `lam_centred` = `scipy.linalg.eigh(C, eigvals_only=True)` with every other argument
       at its default, re-ordered descending.

    It is stored in each cell's JSON (D15). Task 11 computes it and Task 12's
    `c2_spectral_slope` reads only it. Because the recipe starts from X, not from Σ,
    Task 11's data-side entry point receives the subsample X itself:
    `data_side_from_x(x, m_mean, m_outer)` (§7). C = Σ − x̄x̄ᵀ would be the same matrix in
    exact arithmetic, but it is not the pinned recipe. Where the mean dominates, as it does
    for raw pixels, it would also lose most of C's significant digits to cancellation.
  - **The μ data side stays uncentred.** Σ, Σ₁₁ and Σ_X1 are Eq. 2's raw second moments
    E[·]. Centring applies to C2 alone.
- **Why C2 is centred while μ is not.**
  - Σ = C + x̄x̄ᵀ: the uncentred matrix is the covariance plus a rank-one mean term. For raw
    pixels that term is the mean image and dominates λ₁, so a slope fitted from i = 1
    would mostly measure the mean, not the spectrum's decay. Centring removes exactly
    that one term and nothing else.
  - μ must use the uncentred moments, because they are what Eq. 2 defines. C2 is a
    competitor statistic, "it's just the spectrum", and it should describe the data's
    spread, which is the covariance.
  - It is **not standardized**, although experiment-design §5 (line 179) says
    "token-correlation eigenspectrum". Dividing each coordinate by its own SD would
    re-weight coordinates in a way μ's data side never does, so C2 would no longer
    describe the geometry μ reads. It would also be undefined (0/0) on zero-variance
    coordinates, such as the empty pooled one-hot slot of 03 R6. This is a ruling
    against the binding sentence's literal wording, recorded with a marked gloss in
    experiment-design §5 (§8 item 9).
  - The divisor n matches Σ's. The slope of log λ on log i does not depend on it, but
    pinning it keeps `lam_centred` reproducible byte for byte.
  - Cost: one more `eigh(eigvals_only=True)` per dataset row, about 10 s at N = 3,072
    single-threaded.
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
  - Anchor and both smoke grids (the init-gain rows use the anchor's own mask): context =
    the multiblock context under D13 batch semantics.
    **Each of the 1,024 draws is the first sample of an independently simulated batch of
    256.** That is 1,024 simulated batches per mask setting. The other 255 samples of each
    batch are simulated only because the batch-minimum crop depends on them, and are then
    discarded. This is a pre-freeze deviation from round 0's "4 consecutive batches"
    (Flag 16). The user confirmed it on 2026-11-09 (§8 item 8). The global pin of 1,024
    mask draws is unchanged.
  - **Seeding (pinned; §8 item 8).** Every pool row creates its **own fresh**
    `np.random.default_rng(12345)` for its mask draws. The generator is consumed
    sequentially within that row (batch j, or sample j for the per-sample masks, starts
    from the state batch j − 1 left) and is never shared between rows or carried over
    from one row to the next. Row order therefore cannot change any row's masks. This is
    what makes `cifar100ctx85` and `cifar100pis0002` reproduce `cifar100` bit for bit
    (03 §1b.2). The mask-grid replicate (D13) follows the same rule with its own fresh
    `np.random.default_rng(12346)` per mask setting.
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
  - **Cost of the rule.** 1,024 × 256 = 262,144 simulated sample masks per CIFAR row, on
    the CPU at P0. Upstream's own torch collator runs at 0.6–1 ms per sample on this
    laptop (the oracle's timing, bookkeeping included), which bounds the mask simulation
    at under 5 minutes per row. That bound is pessimistic for a numpy sampler.
  - **Cost of every CIFAR row at P0** (single-threaded, measured on this laptop for the
    linear algebra): mask simulation ≤ 5 min; `eigh` of Σ₁₁ with vectors at N = 3,072,
    21 s; `eigvalsh` of Σ and of C (D2), about 10 s each; the matrix products for c_k and
    δ_dec, a few seconds. That is ≤ 6 min per row. The rows that simulate the multiblock
    mask are the anchor, the 7 mask-grid rows, the 10 init-gain rows and the 7 replicate
    records (D13), 25 in all. Pessimistically that is ≈ 2.5 h of CPU, where plan Task 14
    Step 5 expected under 1 h for the whole pool. The 10 init-gain rows account for
    ≤ 60 min of it and the replicate for ≤ 40 min. Every other pool row has N ≤ 1,196
    and closed-form or per-sample masks, so it costs seconds. GPU cost: 0 GPU-h against
    the 300 GPU-h budget. The init-gain rows' data side equals the anchor's bit for bit,
    but like every pool row they are computed independently, with no special case in
    code (03 §1b.2). That is why they appear in the cost, and it is what makes the
    equality a free determinism check. Flag 21.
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
  - **After P0 (note added 2026-11-30; Flag 41).** The bullet above is the expectation
    written before P0, and the filed values bear it out on only two datasets. δ_dec
    depends on the data and the mask only, so `prereg/predictions-v1.csv` (column
    `decoupling_residual`) has one value per dataset:
    - it is small only on the two all-numeric tabular rows, Jannis 0.031 and Helena 0.043;
    - the other primaries have Adult 0.161, FordA 0.180, ElectricDevices 0.215,
      SpeechCommands 0.265, AudioMNIST 0.306 and PenDigits 0.360;
    - the CIFAR-100 anchor has 0.475.

    The rule does not change. D4 is frozen at G1 (prereg §4.1), and the rule's own
    justification is the pairing argument two bullets up, which holds for an approximate
    basis as well. δ_dec stays a report-only diagnostic with no threshold. What changes is
    how far the rationale reaches: on seven of the nine rows the diagonal is a
    pairing-preserving estimate under a loose shared basis, not a near-exact one. The paper
    discloses this as threat C6. 07 quotes the Table 6 figure as a commutator, while δ_dec
    is an off-diagonal fraction in Σ₁₁'s eigenbasis, so the two numbers are different
    measures and are not compared here.
  - Singular values of Σ_X1 (Eq. 31) would lose the pairing, as A.4's own counterexample
    shows.
  - The absolute value follows Eq. 51. Under structured masks Σ_X1 is non-symmetric, so a
    Rayleigh quotient could in principle turn negative, and `n_negative_c` makes that
    visible instead of silent.
- **Note: D4 and D5 extend Eq. 7 in opposite ways** (Flag 6). D4 keeps the decay
  operator's eigenbasis and takes the drive's Rayleigh quotient in it. D5 does **not** do
  the same on the predictor side; it takes singular values instead. The reason is the
  size of the basis mismatch. On the data side it is partial and measured (δ_dec 0.03–0.48
  at P0, above). On the predictor side at init it is total: W_pᵀW_p's eigenvectors y_ℓ
  and W_p's left singular vectors u_ℓ are nearly unrelated (median |⟨u_ℓ, y_ℓ⟩| ≈ 0.04–0.06, Appendix A.1b), so a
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
  - **p_tgt** = the target fraction over the same 1,024 D3 mask draws, **pooled**:
    p_tgt = `float(draws.target.mean())` = Σ_j |target_j| / (1,024·T), rounded once
    (`predict.mask_moments`; the `masks.mu_draws` docstring pins the same reading).
    - It is **not** the mean of the per-draw fractions |target_j| / T. That value rounds
      every term first and then sums, so it can differ in the last bit when T is not a
      power of two. For crop (T = 23) the pooled value is fl(12/23) = 0.5217391304347826
      and the per-draw mean is 0.5217391304347825, one ulp lower (Flag 38, F4). Every t_ℓ
      moves with it.
    - The values below are exact under the pooled form.
    - TS: M/T exactly (0.5 when T is even).
    - Audio: 0.5 exactly.
    - Tabular: round(0.5·F)/F, which is 14/27 for a 27-feature dataset.
    - Anchor: the realized target-union fraction (D3). Its exact expectation is
      **0.428373**. The pinned `rng(12345)` stream of 1,024 draws gives 0.42589, which is
      the value P0 files. (Appendix B's ≈ 0.435 is the oracle's, and it is one 40-batch
      size mix; Flag 33.)
  - **Entry point.** `pred_side_from_matrices(w_p, p_tgt) -> PredSide` takes a float64
    array of shape (n_draws, d_fam, d_fam) and is deterministic: SVD, D7 exclusion,
    t = p_tgt/s. `predictor_side(recipe, p_tgt, n_draws, rng, gain=1.0)` builds
    W_p = (g·W_out) · (g·W_in) from the D6 draws (g = `gain`; D6 "init gain") and
    **must** call it, so the oracle test (§6.2), which feeds the golden's fixed W_p,
    exercises the same code path as P0 (§7).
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
  we use the realized ≈ 0.428 (exact expectation 0.428373; Flag 33). This departs from
  the plan's D5 default ("for the anchor, take it from the upstream config's
  convention"). It also departs from the paper's own
  image computation, which reports μ₅₀⁽⁰⁾ at the nominal p_m1 = 0.85 (App. I.4, Table 19).
  Reason: under multiblock, context and target are not complements, so 1 − context_ratio
  is not E[M₂]. Mixing upstream's 0.15 with our realized context moments (D3) would also
  be internally inconsistent. The user confirmed the realized p_tgt on 2026-11-09 (§8
  item 4).
  - Effect: t_ℓ is about 2.9× larger than under upstream's convention, which pushes the
    anchor count toward saturation (Appendix A.1). Flag 7.

### D6 — Predictor initialisation (pin before any real-data μ)

- **Rule.**
  - Per backbone, one generator `rng = default_rng(0)`. For each draw i = 0…63, sample in
    this order:
    1. `W_in = 0.02 * rng.standard_normal((d_pred, d_fam))`;
    2. `W_out = 0.02 * rng.standard_normal((d_fam, d_pred))`.

    A `--fixture` override `n_init_draws = n` takes the **first n draws of the same
    stream** (`predictor_side.init_draws` consumes one generator sequentially), so a
    fixture's draws are a prefix of the 64 a real run uses (Flag 38, F12).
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

**Init gain: the smoke init-gain grid only** (ruled by the user 2026-11-09, §8 item 1;
the grid and selection are in D13).

- **What does not change.** Every primary grid cell, the anchor, every alternate and
  every mask-grid row use the D6 init above with g = 1. The anchor's training runs (P6)
  use std 0.02. Only the 10 init-gain pool rows (μ) and the two G2 smoke runs (training)
  use g ≠ 1.
- **μ side.** `predictor_side(recipe, p_tgt, n_draws, rng, gain=g)` draws exactly as
  above, in the same order and with the same assert on the **unscaled** draws. It then
  forms, in float64, W_in ← g·W_in and W_out ← g·W_out (each factor scaled once), and
  then W_p = W_out · W_in, passed to `pred_side_from_matrices`. The order matters for bit
  reproducibility: scaling each factor and then multiplying is not bit-identical to
  multiplying and then scaling by g². g = 1 multiplies by 1.0, which is exact, so
  `gain=1.0` is bit-identical to the D6 path. The default is `gain=1.0`.
- **Torch side (the two G2 smoke runs only).** `build_predictor` initializes per D6. Then
  once, under `torch.no_grad()`, after model construction and before the optimizer is
  built: `in_proj.weight.mul_(g)` and `out_proj.weight.mul_(g)`. Nothing else is touched:
  biases stay 0, and the transformer blocks, norms, mask query and positional table keep
  their own init. The value comes from the per-run config field `pred_init_gain`
  (05 §3), which is 1.0 for every other run. The runner asserts that it is 1.0 unless the
  run id ends in `-mulo` or `-muhi`. The EMA teacher is a copy of the context encoder
  and holds no predictor, so the gain does not reach it.
- **Why a gain on the frozen draws, not a fresh draw at std 0.02·g.**
  - Every setting then uses the **same** 64 draws, so s(g) = g²·s(1) up to rounding. The
    settings differ only by Eq. 9's scale, with no draw-to-draw noise between them. That
    makes the D13 classification a deterministic function of r_max, which can be checked
    in advance (D13's bracket table).
  - At g = 1 it is bit-identical to the anchor.
  - Nominal std = 0.02·g. The truncation bound never binds at D6: max |w| over B1's draws
    is 0.107, which is 5.35 SD. So the scaled weights are N(0, (0.02·g)²) in
    distribution.
- **Mirrors.** Upstream tabular applies its `pred_init_scale` the same way, as a
  multiplier after init: `scale_factor = pred_init_scale / default_std`, with
  `default_std = 0.02`, then `param.mul_(scale_factor)` (`tabular/experiment_2.py:240–247`).
- **Deviation.** Upstream multiplies **every** predictor parameter with `dim() >= 2`,
  which includes the transformer blocks. We multiply only `in_proj` and `out_proj`.
  Those are the two maps μ reads (D5), so the gain moves exactly the predictor factor
  that the smoke test is meant to probe. Scaling the blocks as well would move the
  training dynamics through parameters μ never sees. Flag 22.
- **Caveat: the final LayerNorm before the output map.** μ's W_p is the linear path
  W_out·W_in, which scales as g². Our predictor applies a **final LayerNorm to the whole
  sequence before `out_proj`** (pinned in 01 §4.4–§4.6). This is the I-JEPA convention,
  and upstream does the same: `predictor_norm` is built at `vision_transformer.py:228`
  and applied at line 284, before `predictor_proj` at line 287. Its blocks are pre-norm
  (lines 148 and 152).
  - *With the final norm (our case).* The norm rescales every token to unit scale, so the
    factor g on `in_proj` does not reach the output. Only `out_proj`'s factor g survives.
    The realized output scale therefore grows as **≈ g**.
  - *Without a final norm.* The output would scale **between g and g²**. The `in_proj`
    path would carry g², while the pre-norm blocks' own contributions, which do not grow
    with the stream's scale, would carry only g.

  D5 already ignores the blocks, so this is the same approximation every cell makes, but
  the gain grid makes it bite: μ sees g², and the forward pass sees g. G2 reads its result
  with this caveat (D13). Flag 22.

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
  | `unstable_count_eq`, `frac_unstable_eq`, `mu_max_eq` (report-only, I.8 readout, D9) | the same three statistics with t_eq,i in place of t_i | mean of each |
  | `upstream_sorted_count`, `upstream_sorted_total`, `upstream_sorted_frac` (report-only, anchor row only, D1) | count_i, total_i, count_i / total_i of D1's sorted recipe | mean of each |
  | `frac_unstable_replicate` (report-only, mask-grid rows only, D13) | `frac_unstable`'s per-draw value on the replicate mask stream | mean |

  - The 64 s-draws per backbone are shared by every cell of that backbone. Only p_tgt
    changes t, except on the init-gain grid, where s is the same draws times g² (D6).
  - Means are computed in float64 and compared, wherever a rule compares them (D9, D13),
    **before** the `%.12g` serialization. The rounded value in the JSON is for reading
    only.
  - **Degenerate inputs raise; they are never filed as NaN or 0.** `aggregate.py` raises on:
    a cell with no valid data mode; a draw with no valid predictor mode; an empty or unknown
    θ\* domain; a sorted count (D1) with no product above its floor; and a geometric mean
    (t̄, r̄, T_b; D10, D11) over any value that is ≤ 0 or non-finite. The last one matters
    for r̄: a data mode with c_k = 0.0 exactly has r_k = 0 and no logarithm, and a silent
    r̄ = 0 would file every C5 as 0 (Flag 35).
  - **`n_modes` and `n_excluded` (the CSV columns).** They count (k, ℓ) pairs, the
    unit of the unstable-mode count: `n_modes` = the mean over draws of
    n_valid_data · L_valid,i, which is the denominator of `frac_unstable`; `n_excluded` =
    N · d_fam − `n_modes`. They sum to N · d_fam. They are not `n_excluded_data` (excluded
    data modes, an int) or `n_excluded_pred` (excluded predictor modes per draw), which
    count modes of one factor (Flag 34).
    - As built (`aggregate.cell_summary`), `n_excluded` is filed as the mean over draws of
      (N · d_fam − n_valid_data · L_valid,i), not as N · d_fam minus the filed `n_modes`.
    - The two are equal bit for bit whenever n_draws is a power of two (64 at P0, 8 on
      the fixture). Each per-draw value is an integer far below 2⁵³, so the sum is exact,
      and dividing an exact sum by a power of two is exact (Flag 38, F14).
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
- **The pipeline trigger (ruled by the user 2026-11-09, §8 item 2).**
  decision-memo §5 (trigger 3) fires the pipeline trigger when "the unstable-mode
  count is degenerate — all-zero or all-saturated — across the grid under every
  pre-listed secondary". experiment-design §6 (the "P0 before everything" bullet) and
  plan Task 14 Step 7 say the same. The user ruled what those words mean, and both
  binding files carry a marked gloss saying so:
  - A primary grid cell is **saturated** iff its filed `frac_unstable` ≥ 0.99. The
    comparison is `>=`, on the float64 mean over the 64 draws (D8), evaluated before
    serialization.
  - A primary grid cell is **zero** iff its `unstable_count` == 0. That is the float64
    64-draw mean compared exactly with 0.0. A mean of non-negative integers is 0.0 iff
    every draw's count is 0, so this is the same event as `unstable_count_max` == 0.
  - The trigger **fires iff all 24 primary cells are saturated, or all 24 are zero.**
    Nothing else fires it: not 23 of 24, and not a grid split between saturated and zero
    cells, which is two-valued but not degenerate.
- **Why this reading.**
  - *Saturated.* At `frac_unstable` ≥ 0.99 the count is within 1% of
    n_valid_data · L_valid, so it measures **dimensions** (scope risk 2), not stability.
    A grid made entirely of such cells would make the pre-registration vacuous, which is
    exactly the memo's concern.
  - *"Under every pre-listed secondary."* Both branches are now one event across the
    statistics. "Zero" is the same event for the count, for `frac_unstable` (0) and for
    `mu_max` (≤ 1 in every draw). "Saturated" is defined on `frac_unstable`, which is
    itself a pre-listed secondary, and `mu_max` has no saturated state to consult.
  - *Unrounded `>=`.* A cell at 0.989999999999996 prints as 0.99 in `%.12g`. Comparing
    the unrounded mean, and filing the boolean, means no reader ever re-derives a
    different verdict from the rounded JSON.
- **The strict reading could never fire at the D6 init** (recorded, §8 item 2). Before
  the ruling, the trigger was read strictly: all-zero, or every pair unstable in every
  draw, under every pre-listed secondary. Neither branch was reachable:
  - *Saturation* could not satisfy "every pre-listed secondary", because `mu_max` has no
    saturated state.
  - *Zero* needs some draw with |U| = 0. The worst-draw t_min = p_tgt/s_max at
    p_tgt = 0.5 is **3.009 (B1), 3.583 (B2) and 1.855 (B3)**, all > 1 (Appendix A.4).
    Every primary cell has p_tgt ≥ 0.5 (03 §1b.4), and t_min > 1 needs only
    p_tgt > s_max, the worst draw's s_max being 0.1662 / 0.1395 / 0.2695. With
    max_k r_k ≥ 1 (D13 proof), |U| ≥ L_valid in every draw of every cell.

  Under the ruled reading the zero branch is still unreachable at D6, for the same
  reason, but the **saturation branch is reachable**. Appendix A has 58 of its 108
  synthetic cells at `frac_unstable` ≥ 0.99, so an all-saturated grid on flat spectra is
  a live possibility.
- **`degeneracy_report.json`** (Task 11 `degeneracy_report`, written by Task 13). It is
  canonical JSON (sorted keys, `%.12g`). Over exactly the 24 primary cells:

  | Field | Type | Definition |
  |---|---|---|
  | `n_cells` | int | 24, asserted. The function's `n_expected` keyword exists only for `--fixture` runs, whose pool is the fixture's; the real run always uses 24, exactly as the θ\* 9 / 6 / 9 check is skipped only under `--fixture` (Flag 36) |
  | `saturation_statistic` | str | `"frac_unstable"` |
  | `saturation_threshold` | float | 0.99 |
  | `cells` | list of 24 objects, sorted by `cell_id` | each `{cell_id, frac_unstable, unstable_count, saturated, zero}`. `saturated` = (`frac_unstable >= 0.99`) and `zero` = (`unstable_count == 0.0`), both booleans computed on the unrounded float64 means |
  | `n_saturated`, `n_zero` | int | number of cells with `saturated` / `zero` true |
  | `saturated_cells`, `zero_cells` | list of str, sorted | the `cell_id`s with `saturated` / `zero` true |
  | `all_saturated` | bool | `n_saturated == 24` |
  | `all_zero` | bool | `n_zero == 24` |
  | `trigger_fires` | bool | `all_saturated or all_zero` |
  | `n_distinct` (report-only) | object | for each of `unstable_count`, `frac_unstable`, `mu_max`: the number of distinct `%.12g` values over the 24 cells |
  | `frac_unstable_range`, `frac_unstable_eq_range` (report-only) | [float, float] | [min, max] over the 24 cells of `frac_unstable` and of the I.8 readout's `frac_unstable_eq` |

  Plan Task 14 Step 7 reads `trigger_fires`. If it is true, it stops, writes a trigger
  record in `results/gate-ledger.md` and reports to the user, as the step says. The
  switch to the fallback remains the user's call. That rule comes from plan Task 14 Step
  7; decision-memo §5 itself says "Switch to the fallback if any of these fires". The
  report-only fields never change `trigger_fires`.
- **P0 observed (2026-11-18).** These are facts only, read from the committed
  `prereg/predictions-v1.csv` and `prereg/mu-v1/degeneracy_report.json` (commit
  `19459bd`).
  - `trigger_fires` = false. 10 of the 24 primary grid cells are saturated
    (`frac_unstable` ≥ 0.99): audiomnist × 3, elecdev × 3, sc35 × 3 and `forda__b2`. None
    is zero.
  - Primary `frac_unstable` spans 0.7065–1.0.
  - Within each domain, Spearman(`unstable_count`, `n_modes`) over the primary cells is
    1.000 (ts, 9 cells), 0.956 (audio, 6) and 0.996 (tab, 9). The count ranks cells
    almost exactly as the number of (k, ℓ) pairs does, which is scope risk 2's
    "dimensions" regime.
  - The mask grid, `cifar100ctx20`–`ctx85`, spans `frac_unstable` 0.9976–0.9996. The
    init-gain grid falls from 0.9996 at g = 1 to 0 at every g ≥ 10.
  - The smoke pair is selected without escalation: `-mulo` = `cifar100pis0020` (g = 10)
    and `-muhi` = `cifar100pis0010` (g = 5).
  - The I.8 readout's `frac_unstable_eq` (below) spans 0.377–0.763 over the primary
    cells.
  - **User decision (2026-11-18).** Freeze as filed, and disclose this observation.
    `frac_unstable_eq` is treated as an exploratory secondary, labelled exploratory
    wherever it is reported (04 §7.5 / §7.8). It does not enter `trigger_fires` or any
    pre-registered test.
- **The I.8 readout (filed report-only, ruled by the user 2026-11-09, §8 item 2; an
  exploratory secondary since the user's P0 decision of 2026-11-18, above).** μ with the
  predictor factor moved to the theory's equilibrium scale: I.8 reports that
  λ_max(W_pᵀW_p) re-equilibrates to 0.80–1.10 during training (§1.8), and the readout
  takes λ_max = 1, that is s_max = 1, in every draw.
  - *Status, and how to read "report-only" in this document (Flag 42).* The readout was
    filed at P0 as report-only. It never enters `trigger_fires`, the smoke pair, θ\* or any
    H1–H5 test, and that is still true. Since the user's P0 decision it is also analysed as
    an exploratory secondary: its within-domain Spearman with d and the pooled value, each
    with a bootstrap CI (prereg §10.6 and §16.3; reading RD-B8 of amendment 1; 04 §7.5).
    It has no threshold and no verdict, and it is never promoted. The older label stays
    where it records the 2026-11-09 filing: the §3 diagram, D8's table, the degeneracy
    report's table above, D15's table, §5.2, §8 item 2, Appendix A and Flag 24. There it
    means "outside every test", not "never analysed".
  - *Formula.* Per draw i, with s_i the D5 singular values (descending) and the D7
    exclusion mask computed from s_i as usual:
    `s_eq = s / s[:, :1]` (float64 division by each draw's own s_max),
    `t_eq = p_tgt / s_eq`, NaN at the excluded modes. Then D1's exact counter and D8's
    per-draw-then-mean aggregation give `unstable_count_eq` (mean of count_eq,i),
    `frac_unstable_eq` (mean of count_eq,i / (n_valid_data · L_valid,i)) and `mu_max_eq`
    (mean of fl(r_max · t_eq,max,i)).
  - *Fields.* All three go in every cell's JSON (D15) and in the predictions CSV (§7).
  - *What it is.* It is data-free on the predictor side and deterministic, and it uses
    the same 64 draws. It is invariant to the init scale (s_eq does not depend on g up to
    rounding), so the init-gain rows all show the same readout as the anchor. It changes
    only the top of the predictor spectrum, not its shape, so it is not a model of
    equilibration. It is a readout of how much of the count is the init scale.
  - *What it can and cannot show.* It cannot be zero: t_eq,max = p_tgt·s_max/s_min, and
    for B1 the smallest per-draw s_max/s_min is 10.13 (Appendix A.4), so
    t_eq,max ≥ 0.4255·10.13 ≈ 4.3 > 1 even at the pool's smallest p_tgt (0.425552, the
    0.4 mask setting on the pinned stream; the anchor's is 0.42589; Flags 33 and 40),
    and max r ≥ 1 does the rest. B2 and B3 have far larger ratios (their t_max/t_min is
    above 10³ in every draw, Appendix A.1). It saturates only if every valid data mode has
    r_k > 1/p_tgt ≈ 2, which the trace identity makes unusual: when every c_k ≥ 0, the
    a-weighted mean of r is 1.
  - *Where it never enters.* `trigger_fires`, the smoke-pair selection (D13), θ\*, and
    every hypothesis test H1–H5. It is filed so that the user and a reader can see the
    sensitivity, as `frac_unstable_rayleigh` does for R5. Flags 8, 18, 24.

### D10 — Side ablations (H5 controls C4 and C5)

- **Rule.**
  - t̄ = the geometric mean of t_ℓ over all non-excluded predictor modes, all 64 draws,
    all three backbones and the 24 grid cells. Each cell contributes its own p_tgt.
  - r̄ = the geometric mean of r_k over all non-excluded data modes of the 24 grid cells.
  - The anchor is excluded from both means. So is every other non-grid row (the
    alternates, the CSV's smoke rows), by passing the grid explicitly (§7:
    `side_ablations(cells, grid_cells)`).
  - **Evaluation order (as built; Flag 35).** Each mean is exp(mean(log v)) over the grid
    cells' values concatenated in sorted `cell_id` order, with each cell's values in
    (draw, mode) row-major order. t̄ concatenates each cell's valid t (each with its own
    p_tgt). r̄ concatenates **per grid cell**, so each dataset's r enters three times, once
    per backbone, because the data side does not depend on the backbone. The mean is
    value-equivalent to entering each dataset once (a tripled list has the same mean of
    logs), and the filed rule is the per-cell concatenation. The two differ only in
    float64 rounding of the sum, so the per-cell form is pinned so that two
    implementations agree bit for bit.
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
- **Rows that are not grid cells** (the anchor, the alternates, the smoke rows) still get
  C4, C5 and T_b. They use the grid's t̄ and r̄, and their backbone's grid T_b (D11). They
  never enter any mean.
- **Mirrors.** 01 §6.4 and experiment-design §5 (side-ablated μ); the additivity of
  log μ (D1).
- **Deviation.** Pooled-over-modes means let high-N datasets dominate r̄, so this is a
  flagged choice. Flag 9.

### D11 — H3b predictor-side scalar

- **Rule.** Per backbone, T_b = the geometric mean of t_ℓ = 0.5/s_ℓ over the non-excluded
  modes and the 64 D6 draws. T_b is a per-backbone constant, read from that backbone's grid
  cells. `side_ablations` asserts that those cells' s arrays are bit-identical, because the
  64 s-draws are shared by every cell of a backbone (D8), and it raises if they are not.
  Every non-grid cell of the backbone (the anchor, alternates and smoke rows) files that
  same grid T_b, including the init-gain rows, whose own s is the shared draws times g²
  (D6). Only the ordering of T_b over b enters H3b, and that ordering
  is invariant to any common p_tgt.
  - **Evaluation order** (as built; pinned for the same reason as D10's t̄ and r̄, so that
    two implementations agree bit for bit). T_b = `float(np.exp(np.mean(np.log(0.5 /
    s[valid]))))`, where `s[valid]` is the boolean-mask selection of the (n_draws, d_fam)
    array, so its values come in (draw, mode) row-major order
    (`aggregate.pred_factor_scalar`, `aggregate._geo_mean`).
  - The s used is that of the backbone's **first grid cell in sorted `cell_id` order**;
    `aggregate.side_ablations` asserts that every other grid cell of the backbone has a
    bit-identical s.
  - Why it matters: exp(log 0.5 − mean(log s)) or an `fsum` mean differ in the last
    bits. For B2 on the fixture, the pinned order gives 26.790130535221742 and both
    alternatives give 26.79013053522173 (Flag 38, F7).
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
  - **Binding conflict, named not edited.** research-question.md:96 lists "EMA rate, mask
    ratio, and predictor scale" as "equivalent knobs on μ". Under D12 the EMA is not a
    knob on the unstable-mode count. That sentence is the theory's claim as the abstract
    phrases it, and it needs a marked gloss ("knobs on the dynamics μ governs; only mask
    ratio and predictor scale move the init-time count"). It was not on the 2026-11-09
    checkpoint's list. It is **glossed** there as of 2026-11-18 (executor reading, for
    user confirmation at G1; Flag 19a).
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
  1. **Sizes, per batch, from two separate uniforms.** Draw u_pred = `rng.random()`
     first and u_enc = `rng.random()` second, both float64. Upstream's are float32,
     which moves P(4×3) by 1.4e-8, an immaterial difference. Each sets the scale *and*
     the aspect of its own block:
     scale = lo + u·(hi − lo), aspect = a_lo + u·(a_hi − a_lo), with aspect ≡ 1 for the
     context block. Then max_keep = int(64·scale), h = int(round(√(max_keep·aspect))),
     w = int(round(√(max_keep/aspect))), followed by `while h >= 8: h -= 1` and
     `while w >= 8: w -= 1`. Python's `round` rounds halves to even, and that is part of
     the rule.
  2. **Positions, per sample, samples in order 0 … B − 1.** Draw the 4 target blocks
     first, then the context block. Each top-left is top = `rng.integers(0, 8 − h)`,
     then left = `rng.integers(0, 8 − w)`: uniform on {0, …, 8 − h − 1} ×
     {0, …, 8 − w − 1}, so the upper bound is exclusive. A one-value range (a 7×7 block)
     returns 0 without consuming the generator. Each target is accepted on its first
     draw (h·w > `min_keep` is required, and checked).
  3. **Context.** The context is the enc block minus the target union. It is accepted
     only if it has more than `min_keep` tokens (≥ 5); otherwise a new position is drawn.
     After every 20 consecutive rejections the constraint drops one more target region,
     **last-sampled first**: after j relaxations only target regions 1 … 4 − j constrain
     the context. The targets themselves are never altered.
  4. **Crop.** Every context in the batch is cropped to the batch minimum, keeping the
     lowest raster indices. The same crop on the targets is a no-op (§2.3).

  In μ mode all randomness comes from the explicit `rng(12345)` stream, with the batch
  structure of D3: 1,024 independent simulated batches, first sample kept. Per batch it
  is consumed in this order: u_pred, u_enc, then for each sample its 4 target corners and
  its context attempts; batches follow one another (D3). In training it comes from the
  run RNG, and `sample(spec, rng, n)` is one collated batch of n (one size draw, one crop
  over n). Matching *upstream* is distributional, plus the exact size map of §6.3. Our
  own stream is pinned by this call order and the `uv.lock` numpy (Flag 40).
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

**Smoke-pair rule** (fills the gap in 02/05; Task 13 computes it at P0). The user ruled
on 2026-11-09 for **option B** (§8 item 1): the two G2 smoke runs on CIFAR-100 B1 vary
the **predictor init scale** (Eq. 9, Mechanism 1), not the mask ratio. Two pre-listed
grids are filed at P0, both on CIFAR-100 with B1 and the anchor's data side:

| Grid | Settings | Role | What it decides |
|---|---|---|---|
| init-gain grid (below) | 10 values of the gain g on the D6 draws, anchor mask | **the G2 candidates** | `-mulo` / `-muhi` (Case 1). Since the second checkpoint (§8 item 12) it no longer sets θ\* |
| mask-ratio grid (round 1, kept) | 7 values of `enc_mask_scale`, D6 init | **report-only** | nothing. It is filed, with its replicate separation readout, because it is pre-listed and costs only CPU |

```mermaid
flowchart TB
    accTitle: How the smoke pair is selected at P0
    accDescr: The anchor data side is combined with the D6 predictor draws scaled by each of ten pre-listed gains. Each setting is classified as zero, positive or mixed from its 64 per-draw counts. The smallest-gain zero setting becomes mulo and the largest-gain positive setting becomes muhi. If no setting is zero, or an order check fails, no pair is selected and the user is asked at P0 before any GPU time. The mask-ratio grid is filed alongside as a report-only readout.

    DS["anchor data side<br/>r_k, r_max (D2–D4, D13 anchor mask)"] --> G["10 gains g = 1, 2.5, 5, …, 500<br/>W_p = (g·W_out)(g·W_in), 64 D6 draws"]
    G --> CL["classify each setting from counts_per_draw:<br/>zero / positive / mixed"]
    CL --> Q{"some setting zero,<br/>g = 1 positive,<br/>order checks pass?"}
    Q -- yes --> P["-mulo = smallest-g zero setting<br/>-muhi = largest-g positive setting<br/>smoke_pair.json"]
    Q -- no --> E["pair = null + reason<br/>gate-ledger entry; user decides at P0<br/>0 GPU-h spent"]
    MG["mask-ratio grid, 7 settings<br/>+ rng(12346) replicate"] --> RO["report-only separation readout<br/>(never selects a pair)"]
```

**The mask-ratio grid (report-only since the ruling).**

- **Pre-listed grid** for CIFAR-100 B1, varying the mask-ratio knob only (experiment-design
  §6 row 2's original wording). There are 7 settings of `enc_mask_scale`:

  | upstream context_ratio | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.85 |
  |---|---|---|---|---|---|---|---|
  | enc_mask_scale | (0.15, 0.25) | (0.25, 0.35) | (0.35, 0.45) | (0.45, 0.55) | (0.55, 0.65) | (0.65, 0.75) | (0.8, 0.9) = anchor |

  All other anchor constants are as above. This mirrors the paper's p_m1 axis
  (Fig. 3: {0.2, …, 0.7}) plus its image operating point 0.85 (B.2). Every setting gets
  its full μ record filed at P0. The grid is unchanged by the ruling; only its role
  changed, from G2 candidates to report-only.
- **What the grid actually does at 8×8** (oracle, batch 256, 10,240 samples per setting;
  Appendix B):

  | context_ratio | enc block (share of draws) | context before crop | realized context | tokens after crop, per batch (range over the oracle's 40 batches; over 10,240 batches: 5–9 at 0.5 and 0.6, 5–17 at 0.7, 6–17 at 0.85) | relaxations | samples with context ∩ target ≠ ∅ | p_tgt (oracle) |
  |---|---|---|---|---|---|---|---|
  | 0.2 | 3×3 54%, 4×4 46% | 0.105 | **0.0781** | 5 in every batch | 432 | 315 (3.1%) | 0.4365 |
  | 0.3 | 4×4 79%, 5×5 21% | 0.117 | **0.0781** | 5 in every batch | 193 | 166 (1.6%) | 0.4360 |
  | 0.4 | 5×5 100% | 0.135 | **0.0781** | 5 in every batch | 39 | 39 (0.4%) | 0.4363 |
  | 0.5 | 5×5 35%, 6×6 65% | 0.174 | 0.0809 | 5–8 | 15 | 15 (0.15%) | 0.4365 |
  | 0.6 | 6×6 100% | 0.199 | 0.0824 | 5–7 | 2 | 2 (0.02%) | 0.4364 |
  | 0.7 | 6×6 22%, 7×7 78% | 0.298 | 0.1500 | 5–16 | 0 | 0 | 0.4360 |
  | 0.85 | 7×7 100% | 0.330 | 0.1695 | 6–16 | 0 | 0 | 0.4353 |

  *The p_tgt column is the oracle's estimate, not the exact value (Flag 33).* All seven
  settings share the same step seeds, so they share one sequence of 40 batch-level
  target-size draws. In that sequence, 25 of the 40 batches drew 4×3 blocks (+1.4 SD).
  "0.4353–0.4365" is therefore one size mix seen seven times, not seven independent
  estimates. The exact anchor value is 0.428373, and the pinned 1,024-draw stream gives
  0.42589.

  *Reading.*
  - A nominal range of 0.2–0.85 becomes a realized range of 0.078–0.170. The batch crop
    to the smallest context in the batch dominates everything below 0.7.
  - **Three settings are the same at the level of the context fraction.** At 0.2, 0.3 and
    0.4 every context in every batch has exactly 5 tokens, the `min_keep` floor. The
    target distribution does not depend on the enc scale at all (oracle p_tgt
    0.4353–0.4365 for all seven, one size mix seen seven times; Flag 33). These three
    settings differ only in *where* the 5 context tokens sit (the first 5 raster tokens
    of a 3×3, 4×4 or 5×5 block, minus targets). 0.5 and 0.6 are
    within 0.004 of them.
  - 0.2–0.6 also relax, so up to 3% of their contexts overlap a target. The anchor never
    does this.
  - The grid therefore has about three realized levels: ≈ 0.08 (0.2–0.6), 0.150 (0.7) and
    0.170 (0.85). 0.7 and 0.85 are 0.02 apart. Under round 0's 4-batch rule the
    Monte-Carlo SD of a setting's realized context was 0.03 (D3), so they could not be
    told apart. Under the independent-batch rule it is 0.0014–0.0018, so they can.
- **Why |U| = 0 is unreachable on this grid, and at g = 1, on any data (proof).** This is
  why the user moved G2 to the init scale. Round 0 argued this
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
     N·1e-6·√(λ_max(Σ)/a_max). Step 5 needs only max_k r_k > 1/t_min ≈ 0.39, so this could
     matter only if λ_max(Σ)/a_max exceeded about 4·10⁴ at N = 3,072. The filed `r_modes`
     shows max_k r_k directly in every cell.
  4. *Predictor side.* t_min = p_tgt/s_max. Every setting has p_tgt ≈ 0.43: the exact
     anchor value is 0.428373, the pinned stream gives 0.42589, and the oracle's ≈ 0.436
     is one size mix (Flag 33). B1's s_max at D6 lies in [0.150, 0.166] over the 64
     draws, so t_min ≥ 0.4255/0.166 = 2.56 > 1 in every draw (the lowest pinned-stream
     p_tgt over the anchor and the seven mask settings is 0.425552, at 0.4; Flag 40).
  5. *Conclusion.* Take k* = argmax r. Then r_k*·t_ℓ ≥ t_min > 1 for every valid ℓ, so
     |U| ≥ L_valid = 96 in every draw of every setting. **On the mask-ratio grid Case 1
     cannot occur at the D6 init, so only an ordinal Case 2 was possible there.** The
     same argument makes g = 1 positive in every draw on the init-gain grid.

  Appendix A checks steps 1–2 numerically: min over its 108 synthetic cells of max_k r_k
  is 1.36, and over 300 random block-mask cases on uncentred, non-unit-diagonal data it
  is 1.015. The reviewer's independent check on 300 structured cases gave 1.105.

  *Corollary: the basis of the init-gain grid.* |U| = 0 needs r_max·t_max ≤ 1, that is,
  **s_min ≥ p_tgt·r_max** on the valid modes. That can only come from the predictor
  side. For B1 at D6, s_min is 0.0123–0.0156, so the singular values would have to grow
  by a factor κ ≥ 35·r_max (worst draw). Since both maps scale, that means an init std of
  at least 0.02·√(35·r_max) ≈ 0.12·√r_max, with r_max ≥ 1 known only after the data side
  is computed. The resulting s_max ≈ 5.5·r_max is at least 5× the paper's equilibrium
  s_max ≈ 1 (I.8: λ_max(W_pᵀW_p) ≈ 0.8–1.1). For B2 and B3 (square, so s_min is near 0)
  the required factor is of order 10⁴–10⁷, which is why the init-gain grid is B1 only.
  The grid below turns this corollary into a pre-listed bracket.

**The init-gain grid: the G2 candidates** (ruled by the user 2026-11-09, §8 item 1).

- **Settings.** CIFAR-100, B1, the anchor's data side exactly (anchor mask, batch 256,
  `rng(12345)`; n = 20,000 samples drawn with `rng(0)`), and the D6 draws multiplied by g
  on both maps (D6 "init gain"):

  | Pool slug (03 §1b.5) | 07 key | gain g | nominal init std = 0.02·g | s scale g² |
  |---|---|---|---|---|
  | `cifar100pis0002` | `smoke_pis0002` | 1 | 0.02 (= D6, the anchor's own init) | 1 |
  | `cifar100pis0005` | `smoke_pis0005` | 2.5 | 0.05 | 6.25 |
  | `cifar100pis0010` | `smoke_pis0010` | 5 | 0.1 | 25 |
  | `cifar100pis0020` | `smoke_pis0020` | 10 | 0.2 | 100 |
  | `cifar100pis0050` | `smoke_pis0050` | 25 | 0.5 | 625 |
  | `cifar100pis0080` | `smoke_pis0080` | 40 | 0.8 | 1,600 |
  | `cifar100pis0100` | `smoke_pis0100` | 50 | 1.0 | 2,500 |
  | `cifar100pis0200` | `smoke_pis0200` | 100 | 2.0 | 10,000 |
  | `cifar100pis0500` | `smoke_pis0500` | 250 | 5.0 | 62,500 |
  | `cifar100pis1000` | `smoke_pis1000` | 500 | 10.0 | 250,000 |

  The slug's four digits are the nominal std in hundredths. The **gain** is the pinned
  value: all ten are exactly representable in binary floating point, and the code
  multiplies by them (D6). The std column is a label, because 0.02·g is not exactly
  representable.
- **Where the values come from (no constant is invented).**
  - Upstream's own predictor-init-scale grid for the tabular phase diagram is
    `MASTER_SCALES` in `tabular/experiment_2.py:47–63` (`reproduce.sh` labels the phase
    grid "Figure 3 / Table 7"): {0.0001, 0.0005, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1,
    0.2, 0.5, 0.8, 1.0, 2.0, 5.0, 10.0}. These are init stds around the same default
    0.02 (D6 "Mirrors"). The paper's Fig. 4 is the phase diagram over predictor scale
    and context ratio, with the μ = 1 boundary drawn on it.
  - We keep every value ≥ 0.02. The grid therefore contains the D6 std, as the ruling
    requires, and spans 10 / 0.02 = 500×, which is I.8's "initialisations spanning a
    500× range".
  - The five values below 0.02 are dropped because they can never be selected. A smaller
    init only raises t, g = 1 is already positive in every draw (proof above), and the
    selection uses only the largest positive and the smallest zero setting.
- **Data-free bracket: where the |U| = 0 boundary can fall.** Per draw i,
  |U_i| = 0 iff r_max·t_max,i ≤ 1 (corollary), that is iff r_max ≤ g²·s_min,i/p_tgt, where
  s_min,i is draw i's smallest valid singular value at D6. Over B1's 64 draws,
  s_min⁻ = min_i s_min,i = 0.012348 and s_min⁺ = max_i s_min,i = 0.015627 (Appendix A.4).
  A setting g is therefore:
  - **zero** in every draw iff r_max ≤ R0(g) := g²·s_min⁻/p_tgt;
  - **positive** in every draw iff r_max > R1(g) := g²·s_min⁺/p_tgt;
  - **mixed** (zero in some draws, positive in others) iff R0(g) < r_max ≤ R1(g).

  At the oracle's p_tgt = 0.4353 (Appendix B), from Appendix A.4's printout. *Corrected
  (Flag 33):*
  - The exact anchor value is 0.428373. P0 files the pinned stream's 0.42589, whose
    Monte-Carlo SD is 0.0023 (D3).
  - R0 and R1 are proportional to 1/p_tgt. Every band edge below is therefore 1.6% (at
    the exact value) to 2.2% (at the pinned stream) higher than printed.
  - The bracket logic is unaffected. Consecutive g² on the grid differ by 1.56–6.25×, far
    more than a 2.2% shift.

  | g | std | R0(g) | R1(g) | mean s_max |
  |---|---|---|---|---|
  | 1 | 0.02 | 0.028366 | 0.0359 | 0.1563 |
  | 2.5 | 0.05 | 0.17729 | 0.22437 | 0.9769 |
  | 5 | 0.1 | 0.70915 | 0.89749 | 3.908 |
  | 10 | 0.2 | 2.8366 | 3.59 | 15.63 |
  | 25 | 0.5 | 17.729 | 22.437 | 97.69 |
  | 40 | 0.8 | 45.386 | 57.44 | 250.1 |
  | 50 | 1.0 | 70.915 | 89.749 | 390.8 |
  | 100 | 2.0 | 283.66 | 359 | 1,563 |
  | 250 | 5.0 | 1,772.9 | 2,243.7 | 9,769 |
  | 500 | 10.0 | 7,091.5 | 8,974.9 | 39,080 |

  *Reading.*
  - r_max ≥ 1 always (proof step 2) and R1(5) = 0.897 < 1, so g = 1, 2.5 and 5 are
    positive in every draw on any data. The grid always has a positive side.
  - A zero setting exists iff r_max ≤ R0(500) = 7,091.5. r_max is known only once the
    data side is computed, so "no zero setting" is an escalation at P0, not an error.
  - R1/R0 = s_min⁺/s_min⁻ = 1.2656 for every g, and consecutive g² on the grid differ by
    at least (50/40)² = 1.5625 > 1.2656. The mixed bands of different settings therefore
    never overlap: **at most one setting is mixed, for any r_max.**
  - `-mulo` is always at g ≥ 10, where the mean s_max is at least 15.6, more than 15×
    I.8's equilibrium s_max ≈ 1 (last column). That is the price of reaching |U| = 0 at
    init, and it is why the I.8 caveat below matters.

  **The pair as a function of r_max** (data-free, so P0's selection can be checked
  against it by hand):

  | r_max in | `-muhi`: g (std) | `-mulo`: g (std) | mixed setting |
  |---|---|---|---|
  | [1, 2.8366] | 5 (0.1) | 10 (0.2) | none |
  | (2.8366, 3.59] | 5 (0.1) | 25 (0.5) | g = 10 |
  | (3.59, 17.729] | 10 (0.2) | 25 (0.5) | none |
  | (17.729, 22.437] | 10 (0.2) | 40 (0.8) | g = 25 |
  | (22.437, 45.386] | 25 (0.5) | 40 (0.8) | none |
  | (45.386, 57.44] | 25 (0.5) | 50 (1.0) | g = 40 |
  | (57.44, 70.915] | 40 (0.8) | 50 (1.0) | none |
  | (70.915, 89.749] | 40 (0.8) | 100 (2.0) | g = 50 |
  | (89.749, 283.66] | 50 (1.0) | 100 (2.0) | none |
  | (283.66, 359] | 50 (1.0) | 250 (5.0) | g = 100 |
  | (359, 1,772.9] | 100 (2.0) | 250 (5.0) | none |
  | (1,772.9, 2,243.7] | 100 (2.0) | 500 (10.0) | g = 250 |
  | (2,243.7, 7,091.5] | 250 (5.0) | 500 (10.0) | none |
  | above 7,091.5 | — | none: **escalate** | g = 500 if r_max ≤ 8,974.9 |

  The table uses real arithmetic at the oracle's p_tgt = 0.4353. P0 classifies from the
  filed per-draw counts, which use D1's exact float semantics and the realized p_tgt
  (1.6–2.2% lower; Flag 33). The two can therefore disagree only if r_max lies within
  about 2.5% of a band edge. For the anchor~
  surrogate of Appendix A (Bernoulli masks at the anchor's realized fractions), r_max is
  5.01–5.88 at N = 3,072. That maps to `-muhi` g = 10 (std 0.2) and `-mulo` g = 25
  (std 0.5). This is a surrogate, not a prediction; the real anchor's r_max is filed at P0.
- **Classification (pinned).** Each init-gain setting is classified from its filed
  per-draw counts (D8):
  - **zero** iff `unstable_count_max` == 0, that is |U_i| = 0 in all 64 draws
    (equivalently, `unstable_count` == 0.0);
  - **positive** iff `unstable_count_min` ≥ 1, that is |U_i| ≥ 1 in all 64 draws;
  - **mixed** otherwise. A mixed setting is filed and reported, and never selected.
- **Selection (Case 1, pinned).**
  - `-mulo` = the zero setting with the **smallest** g.
  - `-muhi` = the positive setting with the **largest** g.
  - *"Closest to the boundary"* means adjacent to the boundary in g order, one on each
    side. That is the same as closest in μ. Since s(g) = g²·s(1), `mu_max` = fl(r_max·t_max)
    falls as 1/g². The smallest-g zero setting is therefore the zero setting whose
    `mu_max` is nearest 1 from below, and the largest-g positive setting is the positive
    setting whose `mu_max` is nearest 1 from above.
  - *Ties* cannot occur. The ten gains are distinct, so each extreme is unique, and no
    tie-break rule is needed or used.
  - *Order checks*, asserted by Task 13 before it writes the pair. By the derivation
    above each holds for any data, so a failure means a bug:
    1. g = 1 is positive;
    2. every setting with g above `-mulo`'s is zero, and every setting with g below
       `-muhi`'s is positive;
    3. at most one setting lies strictly between the two, and it is mixed;
    4. mean `mu_max` is strictly decreasing in g over the ten settings;
    5. the ten rows have bit-identical `r_modes` and `p_tgt`.
- **Escalation at P0, before any GPU time.** If no setting is zero, or any order check
  fails, **no pair is selected**. `smoke_pair.json` records `"pair": null` and the reason
  (`"no_zero_setting"` or `"order_check_failed:<n>"`), the gate ledger gets an entry, and
  the user decides before any GPU run. The rule is not loosened after the fact, and the
  grid is not extended after r_max has been seen.
  - *Which reason is filed* (as built, `predict.select_pair`; Flag 38, F13). Checks 1, 4
    and 5 are always evaluated. Checks 2 and 3 are evaluated only when both a zero and a
    positive setting exist, because they compare the two. If any evaluated check fails,
    the reason is `order_check_failed:<n>` with the smallest failing n. Only when every
    evaluated check passes and no setting is zero is the reason `no_zero_setting`.
  - *Why a failed check wins.* A failed check means a bug, and a bug must not hide
    behind the ordinary "no zero setting" outcome.
- **`smoke_pair.json`.** Canonical JSON (sorted keys, `%.12g`) in the μ output directory,
  listed in `OUTPUTS.sha256`. Task 13 writes it.

  | Field | Content |
  |---|---|
  | `grid` | the 10 init-gain settings in g order, each `{slug, key, gain, nominal_std, class, unstable_count, unstable_count_min, unstable_count_max, frac_unstable, mu_max}`, with `class` one of `"zero"`, `"positive"`, `"mixed"` |
  | `r_max` | max_k r_k of the anchor's data side |
  | `pair` | `{"mulo": slug, "muhi": slug, "mulo_gain": g, "muhi_gain": g}`, or `null` |
  | `escalation` | `null`, or the reason string |
  | `mask_grid_readout` | the report-only readout below |

- **Every setting is filed at P0.** Each of the 10 init-gain settings and each of the 7
  mask settings gets its full cell record (D15), whatever the selection does.

**The mask-grid replicate and separation readout** (report-only; §8 item 8). Round 1 made
this the selection rule for option A. Under option B it selects nothing. It is kept as a
report-only readout because the user confirmed the replicate stream, and the red-team's
fixes to it are pinned here so that the readout is well defined:

- *Replicate.* A second full μ record of the 7 mask settings, with everything identical
  except the mask stream: a fresh `np.random.default_rng(12346)` per setting (D3
  seeding), and hence its own ρ, P and realized p_tgt. The same 64 predictor draws are
  evaluated at that p_tgt (`predict.compute_row`; Flag 38, F6). Its mean `frac_unstable`
  is filed as `frac_unstable_replicate` on the 7
  mask-grid cells only. It measures the mask Monte-Carlo noise, which the predictor-draw
  SD cannot see. It does not apply to the init-gain grid, whose settings share one mask
  stream and one data side by construction.
- *Readout.* lo = argmin and hi = argmax of `frac_unstable` over the 7 settings. An exact
  tie (equal unrounded float64 means) goes to the smaller nominal context ratio for lo
  and to the larger for hi. Let d_i = frac_i(hi) − frac_i(lo) for i = 0…n_draws − 1 and
  SE_d = std(d, ddof=1)/√n_draws: √64 at P0, and the fixture's own n_draws under a
  `--fixture` override (`predict.mask_grid_readout`; Flag 38, F5). Here frac_i is the
  per-draw count_i / (n_valid_data · L_valid,i) (`predict.per_draw_fractions`). Then
  `separated` = (mean(d) > 3·SE_d) **and**
  (frac_rep(hi) > frac_rep(lo)), where frac_rep is the replicate's mean `frac_unstable`
  for the **same** two settings.
  - "The same ordering holds" therefore means exactly this: the replicate's value for the
    main stream's hi setting is strictly greater than its value for the main stream's lo
    setting. The replicate does not re-select lo and hi.
  - *Why the paired SD.* Both settings are evaluated on the same 64 B1 predictor draws,
    so their per-draw fractions are strongly correlated. Round 1's √(SE_lo² + SE_hi²)
    treated them as independent, overstated the noise and biased the rule towards "not
    separated". The SD of the per-draw differences is the right noise scale for a paired
    comparison.
  - Filed in `smoke_pair.json` as
    `mask_grid_readout = {lo, hi, mean_diff, se_diff, frac_rep_lo, frac_rep_hi, separated}`.
    `lo` and `hi` are pool slugs, such as `cifar100ctx30`, not the key (`smoke_c030`) or
    the context ratio (Flag 38, F10). It never selects a G2 pair and never enters θ\*.
- *Cost.* 7 extra multiblock simulations and data sides, ≤ 40 min of CPU (D3), 0 GPU-h.

**G2 reading (Case 1).**

- As 05 states it: the `-muhi` run shows rank growth and the `-mulo` run shows
  collapse-side behaviour in the mediator logs (04 §5), one 75-epoch run each (05 P1).
- *Caveat 1 — I.8 (part of the ruling).* The predictor re-equilibrates during training:
  I.8 reports λ_max(W_pᵀW_p) settling at 0.80–1.10 "from initialisations spanning a 500×
  range", which is this grid's span. `-mulo`'s |U| = 0 at init need not survive
  training, so **collapse is not guaranteed even at |U| = 0**. The paper also says that
  the init-time quantity is null on images (K.2; D9 scope risk 1).
- *Caveat 2 — LayerNorm (D6).* The forward pass sees roughly a factor g, while μ sees g².
- *Caveat 3 — scale.* At std ≥ 0.2 the predictor's initial outputs are far larger than
  the LayerNorm-ed targets, so the first steps' loss and gradients are large. Gradient
  clipping at global norm 1.0 (02 §1.2) bounds the update. A non-finite loss is a G2
  failure, handled as below; it is not a reason to change g.
- *Caveat 4 — one torch draw, not 64 numpy draws.* The classification above holds for the
  64 D6 numpy draws. A training run starts from **one** torch draw, which matches them in
  distribution only (D6). One draw can fall outside the 64-draw band. For example, a
  zero setting's run gives |U| ≥ 1 if its own s_min falls below the 64-draw minimum
  s_min⁻. So each smoke run computes and logs its own step-0 |U| from its actual
  W_out·W_in, read through `predictor_linear_path`, against the filed anchor data side
  (02 §1.8, `runs/{run_id}/step0_mu.json`). A disagreement is recorded and read at G2.
  The run is never re-seeded on it, because picking a seed after seeing its |U| would
  select on μ.
- *If G2 fails*, 05's path applies (05 G2, the user's closure decision Q8 of 2026-11-18).
  Debug the μ and training code and re-run from the reserve. After 10 GPU-h of reserve
  spent on the smoke test, **the user** chooses between two options: the fallback, as the
  pipeline trigger; or proceed, with G2 recorded as failed under the source paper's K.2
  caveat. Every fallback switch is the user's ruling, recorded in the gate ledger; the
  executor never switches on its own. Because of caveats 1 and 2, a failure is
  consistent both with 05's reading ("our code is wrong, not the theory") and with the
  theory's own scope on images. The ledger record must say which reading the debugging
  supports.

**θ\* (H2's threshold): the per-domain median, from μ alone** (ruled by the user
2026-11-09 at the second checkpoint, §8 item 12; units ruled at the first checkpoint, §8
item 5; 04 §7.3). This replaces the first checkpoint's calibration against the smoke pair,
which is kept below for the record. The G2 smoke pair stays as the code's μ-collapse
sanity check, and it no longer sets θ\*.

- *Units* (§8 item 5, unchanged). θ\* is a threshold on a cell's `frac_unstable`. A
  fraction is comparable across cells whose pair counts n_valid_data · L_valid differ by
  orders of magnitude. A raw count is not, and a CIFAR-unit count would have decided H2 in
  advance in the small-N domains.
- *The rule.* θ\*_dom is the **median `frac_unstable` of the domain's primary cells**,
  computed from μ alone and frozen at gate 1. The primary cells are the 03 §1b.2 rows with
  role `primary`, each × {b1, b2, b3}:

  | Domain (`domain` column) | Primary datasets | Cells |
  |---|---|---|
  | `ts` | `forda`, `elecdev`, `pendigits` | 9 |
  | `audio` | `sc35`, `audiomnist` | 6 |
  | `tab` | `adult`, `helena`, `jannis` | 9 |

  These are exactly the 24 cells `degeneracy_report.json` covers (D9). `predict.py`
  builds this map from the pool's `role` and `domain` columns and asserts the counts
  9 / 6 / 9 on the real pool; only a `--fixture` run, whose pool is the fixture's, skips
  that assertion (§7.1).
- *The value each cell contributes* is its unrounded float64 64-draw mean `frac_unstable`
  (D8), the same value the trigger reads (D9). The `%.12g` JSON value is for reading only.
- *The median, exactly.* Sort the n values ascending as x₁ ≤ … ≤ xₙ.
  - For n = 9 (`ts`, `tab`) the median is x₅, the value of an actual cell.
  - For n = 6 (`audio`) it is (x₃ + x₄)/2, computed in float64.
  - Pinned implementation: `float(np.median(np.asarray(fracs, dtype=np.float64)))`.
    `np.median` returns exactly these two forms.
- *The prediction.* A cell in domain dom is predicted positive (benefit > 0) iff
  `frac_unstable >= theta_star[dom]`, compared on the unrounded float64 values. The
  comparison is **`>=`**.
- *Why `>=` and not `>`.* Both settle ties at the median deterministically. They differ
  in which tie can wipe out one class.
  - The tie to expect is at the **top**. A saturated cell has `frac_unstable` = 1.0
    exactly, because every pair is unstable in every draw. Appendix A has 33 of its 36
    flat-spectrum (α = 0.5) cells exactly saturated.
  - If more than half of a domain's cells are saturated, the median is 1.0. With `>`, no
    cell could exceed 1.0, so the domain would predict no positive cell at all. That is
    the same constant classifier this ruling exists to remove. With `>=`, the saturated
    cells are predicted positive and the rest negative.
  - The mirror-image tie, at the bottom, cannot come from an exact zero at the D6 init:
    every primary cell has `frac_unstable` > 0 (proof above). Below saturation the
    fractions are ratios of different pair counts, so exact ties between different cells
    are not expected. If one occurs anyway, `>=` puts the tied cells on the positive side,
    deterministically.
  - Under `>=` a domain's prediction is constant only if all its cells have the same
    fraction, for example all saturated. Then no threshold of any kind could separate
    them. In that domain H2 again scores exactly 0.5 if both signs occur. If all 24 cells
    are saturated, the pipeline trigger fires first (D9).
  - With distinct values, `>=` predicts 5 positive and 4 negative for n = 9, and 3 and 3
    for n = 6.

  *Worked example (illustrative numbers, not data).* Audio fractions 0.41, 0.55, 0.62,
  0.70, 1.0, 1.0 give θ\* = (0.62 + 0.70)/2 = 0.66, so the last three cells are predicted
  positive. Time-series fractions with five of the nine cells at 1.0 give θ\* = 1.0. Under
  `>=` those five are predicted positive and four negative; under `>` all nine would be
  negative.
- *Which rows carry a prediction.* Every pool row whose domain is `ts`, `audio` or `tab`
  carries one against its domain's θ\*, alternates included. An alternate that gate 3
  swaps in therefore already has its H2 prediction on file, as the pool exists to ensure
  (05 §4.2 item 3). Rows of domain `anchor` (the anchor and both smoke grids) carry none.
- *Frozen at gate 1; never recomputed.* The three values are computed at P0 from the 24
  primary cells and filed with the predictions. Gate 3 may swap a slot for an alternate,
  fix the SC variant, or drop a tabular slot under the degradation rule (05 G3, §8 item
  13). None of these recomputes θ\*. The ruling freezes the value at G1, and recomputing it
  after G3 would make θ\* depend on a later choice, a second forking path, even though that
  choice is outcome-blind. As a consequence, after a swap or a drop a domain's grid cells
  need not split evenly around its θ\*.
- *Outcome-blind.* The rule reads `frac_unstable` only. It reads no benefit, accuracy,
  pilot timing or resolvability. Resolvability is an outcome, so all 9 / 6 / 9 cells enter
  the median whether or not they later turn out sign-resolvable.
- *What H2 now tests.* Within each domain: do the cells that μ places in the upper half
  (`frac_unstable` ≥ the domain's median) have positive benefit, and those in the lower
  half non-positive? It is scored by balanced accuracy over the sign-resolvable cells
  (04 §7.3). In short, "do higher-μ cells benefit more", scored on sign. This is a
  relative, within-domain test. It does not test the theory's absolute μ = 1 boundary,
  because at the D6 init every primary cell lies above that boundary (|U| ≥ L_valid).
  H1 asks whether μ ranks the effect sizes d; H2 asks whether μ's median split predicts
  their sign.
- *Fields.*
  - Each cell JSON (D15) gets `theta_star_domain` (float, its domain's θ\*) and
    `h2_predicted_positive` (bool). Both are JSON `null` on `anchor`-domain cells.
  - `prereg/predictions-v1.csv` gets the same two columns as columns 29 and 30 of the
    31-column layout, with `c3_mst_slope` as column 31 (§7).
  - Computed by `aggregate.h2_theta_star` (§7) after every cell summary exists. Task 13
    therefore writes the cell files and the CSV only after all summaries are computed.
  - `prereg/preregistration.md` quotes the three values.

**Superseded: θ\* = 0 (first checkpoint, §8 item 5), kept for the record.**

- *What it was.* θ\* was calibrated on the paper's tabular boundary (Fig. 4, μ = 1) plus
  this smoke pair. In fraction units both split at "any unstable mode" (`-mulo` has
  `frac_unstable` = 0 and `-muhi` has `frac_unstable` > 0). That gave **θ\* = 0**: predict
  positive iff `frac_unstable` > 0. The rule froze at G1, and the value was to be recorded
  at G3 only if G2 passed.
- *Why it made H2 constant.* At the D6 init every primary cell has |U| ≥ L_valid ≥ 96 in
  every draw (proof above; D9), so every primary cell has `frac_unstable` > 0. The
  classifier predicted "positive" in all 24 cells.
  - In a domain whose resolvable cells include both signs, a constant "positive" has
    TPR = 1 and TNR = 0, so balanced accuracy ½(TPR + TNR) is exactly 0.5. 04 §7.3's
    stratified bootstrap keeps both signs in every replicate, so the 95% CI is the single
    point 0.5.
  - H2's pass criterion (≥ 0.75) therefore failed in every domain where H2 could be scored,
    that is, every domain with ≥ 6 resolvable cells of both signs. Its falsification clause
    (CI includes 0.5 in ≥ 2 such domains) was met as soon as two such domains existed.
  - A domain whose resolvable cells all had one sign was excluded by the edge rule, and
    fewer than 12 resolvable cells made H2 underpowered.
  - Which of these happened depended on the outcomes, but none of them could be a pass.
    The verdict was fixed before any GPU run.
  - The same held for every θ\* in [0, f_min), where f_min > 0 is the smallest
    primary-cell fraction. The pair could place θ\* only within [0, frac(−muhi)). `-muhi`
    sits at a gain of at least 5, where t is at least 25× smaller than at D6, so
    frac(−muhi) is expected to lie far below every primary cell's fraction.
- *How it was settled.* Task 3b recorded this for the user (Flag 23). The user replaced
  the calibration with the median rule above at the second checkpoint (§8 item 12;
  Flag 29).

**Flags.** Flag 12 (Case 2 forced on the mask grid; now ruled moot for G2), Flag 13 (the
predictor-scale lever, now adopted), Flag 17 (the mask grid, now report-only), Flag 22
(the init-gain grid's construction), Flag 23 (θ\* = 0 made H2 constant; superseded),
Flag 29 (θ\* = the per-domain median, `>=`), Flag 32 (each smoke run's step-0 |U|).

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
  mechanically" and 01 §6.1's "transcribed from the released code". The user approved a
  marked gloss on the experiment-design §2 sentence on 2026-11-09 ("specified from the
  paper's equations; released code used as a test oracle"; §8 item 6). Flag 14.

### D15 — Output provenance

- **Rule.** Each cell's canonical JSON (sorted keys, floats `%.12g`, aggregates as in D8)
  stores:

  | Group | Fields |
  |---|---|
  | factors | `r_modes` (r_k for non-excluded k, descending-a order); `t_modes_per_draw` (64 × d_fam, descending-s order, JSON **`null`** at excluded modes); `p_tgt`; `pred_init_gain` (g of D6: 1.0 in every cell except the init-gain rows) |
  | primary and audit | `unstable_count`, `unstable_count_sd`, `unstable_count_min`, `unstable_count_max`, `counts_per_draw`, `unstable_count_eps_lo`, `unstable_count_eps_hi` |
  | pre-listed secondaries | `frac_unstable`, `frac_unstable_sd`, `mu_max`, `mu_max_min`, `mu_max_max` |
  | report-only | `r_tight_tilde`, `r_tight_tilde_min`, `r_tight_tilde_max`; `frac_unstable_rayleigh` (the same mean fraction with t^R in place of t, D5 R5); `unstable_count_eq`, `frac_unstable_eq`, `mu_max_eq` (the I.8 readout, D9; every cell); anchor-row cells only: `upstream_sorted_count`, `upstream_sorted_total`, `upstream_sorted_frac` (D1); mask-grid cells only: `frac_unstable_replicate` (D13) |
  | C2 input | `lam_centred` (all N eigenvalues of the centred covariance, descending, D2; one per dataset row, repeated in its cells) |
  | H2 prediction (D13 θ\*; ts, audio and tab cells; JSON `null` on anchor-domain cells) | `theta_star_domain` (float: the cell's domain median, the same in every cell of that domain), `h2_predicted_positive` (bool: `frac_unstable >= theta_star_domain` on unrounded values) |
  | diagnostics | `n_valid_data`, `n_excluded_data`, `n_excluded_pred` (64 ints), `n_negative_c`, `decoupling_residual`; `n_modes` and `n_excluded` (floats: the means over draws, in (k, ℓ) pairs: `n_modes` = n_valid_data · L_valid,i, `frac_unstable`'s denominator, and `n_excluded` = N · d_fam − `n_modes`, filed as the mean over draws of N · d_fam − n_valid_data · L_valid,i, which is the same value bit for bit when n_draws is a power of two (D8; Flag 34; Flag 38, F14)) |
  | C3 (04 §6.1; Task 12) | `c3_mst_slope` (float, the slope m, always filed), `c3_mst_id` (float d = 1/(1 − m) when m < 1, else JSON `null`), `c3_n_distinct` (int, the number of rows left after C3's duplicate-row rule, P1; Flag 37). H5 ranks C3 by `c3_mst_slope` (04 §7.5) |
  | identity and the other controls (the CSV's remaining columns; the identity fields are per cell, and `c1_log_size`, `c2_spectral_slope` and the two hashes are per pool row, repeated in its backbone cells) | `cell_id`, `dataset`, `backbone`, `domain`, `role`, `c1_log_size`, `c2_spectral_slope`, `mu_subsample_sha256`, `mask_moments_sha256`. They are in the cell file so that the CSV is a pure projection of the cell JSONs (controller ruling, 2026-11-18). `dataset` is the pool row's slug, so `cell_id` = `{dataset}__{backbone}`; it is not the slug whose data the row reads (a smoke row such as `cifar100ctx30` reads `cifar100`; `predict.py` docstring lines 66–67; Flag 38, F10). The two hashes are pinned byte for byte in the next two bullets (Flag 38, F2) |
  | H5 controls and H3b (D10, D11) | `data_side_only` (C4, an int), `pred_side_only` (C5, a float: the mean over draws), `pred_factor_scalar` (T_b of the cell's backbone), and the grid constants they used, `t_bar` and `r_bar` (the same in every cell, repeated so each file is self-contained) |
  | predictor non-normality (report-only; from each cell's own `PredSide`, so an init-gain row reports its g-scaled W_p, which equals the g = 1 value up to rounding because both readouts are scale-invariant; Flag 38, F8) | `spectral_radius_over_smax` (64 floats), `overlap_median` (median \|⟨u_ℓ, y_ℓ⟩\| over draws and valid modes) |

  - **`mu_subsample_sha256`** = `hashlib.sha256(x.tobytes()).hexdigest()`, where x is the
    (n, N) C-contiguous float64 array passed to `data_side_from_x`: the tokenized,
    flattened subsample, rows in `mu_subsample.json` order (`predict.compute_row`;
    `predict.py` docstring lines 68–70). It pins the index file, the data and the
    tokenizer at once. It is not the manifest's `split_sha256.mu_subsample`, which hashes
    the index file alone.
  - **`mask_moments_sha256`** = `hashlib.sha256(ρ.tobytes() + P.tobytes()).hexdigest()`,
    where ρ (T,) and P (T, T) are the **token-level** float64 moments `keep_moments`
    returns on the main stream (`default_rng(12345)`), C-contiguous, before
    `expand_moments` (`predict.mask_moments`; `predict.py` docstring lines 71–72). The
    coordinate expansion is an exact gather, so hashing the smaller token-level arrays
    loses nothing. The replicate stream is not hashed, and p_tgt is in neither hash.
  - In memory, `PredSide.t` holds NaN at excluded modes. The canonical writer rejects
    non-finite floats (`upstream_oracle.py` uses the same writer), so the serializer maps
    NaN to `null` and nothing else. A reader maps `null` back to "excluded".
  - **Recomputability.** μ_kℓ = r_k·t_ℓ is recomputable from the stored fields to about
    1e-11 relative, the `%.12g` rounding of each factor. A count recomputed from the
    rounded fields can therefore differ from the filed one for pairs within about 1e-11
    of the threshold. The filed counts, computed in float64 before rounding, are
    authoritative, and `_eps_lo` / `_eps_hi` show how many pairs sit within 1e-6. (This
    caveat is about float64 factors, which 12 digits do not round-trip. It is different
    from §6.3's float32 size-map values, which 12 digits recover exactly.)
  - **Run-level outputs** besides the cell files: `degeneracy_report.json` (D9) and
    `smoke_pair.json` (D13), both canonical JSON and both covered by `OUTPUTS.sha256`.
  - **Write order.** `theta_star_domain` depends on all 24 primary cells, so the writer
    computes every cell summary first, then θ\* (§7 `h2_theta_star`), and only then
    writes the cell files and the CSV.
  - **Row-specific fields.** Two cells whose configurations are equal (03 §1b.2:
    `cifar100ctx85` and `cifar100pis0002` against `cifar100`) must agree bit for bit on
    every field they share. The fields only one role carries (`upstream_sorted_*`,
    `frac_unstable_replicate`) are excluded from that comparison.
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
| V10 | reports `n_learning`, `frac_learning`, μ quantiles | `unstable_count` + secondaries (D1, D8) | binding statistic | `n_learning` ≡ \|U\| on F2 |

### 5.2 Against the plan's recommended defaults (Task 2 brief)

| Default | As written in 07 | Reason |
|---|---|---|
| D1: upstream sort becomes a secondary *if* Eq. 31 is the validated form | not a secondary; recorded as V1; filed report-only on the anchor row (`upstream_sorted_*`, user ruling 2026-11-09) | the validated form is Eq. 51 (paired), and upstream's sort is not Eq. 31 either |
| D4: c_k = v_kᵀΣ_X1v_k | same, plus the absolute value and `n_negative_c` | Eq. 51 |
| D5: anchor p_tgt from upstream's convention (0.15) | realized target-union fraction ≈ 0.428 (exact 0.428373; Flag 33) | M̄₂ = E[M₂]; consistency with D3 |
| D13: enc scale (0.85, 1.0) | (0.8, 0.9) | the paper's runs (`run.sh:35`); identical at 8×8 |
| D13: smoke pair from \|U\| = 0 / \|U\| > 0 settings | Case 1 on a pre-listed 10-setting **init-gain** grid (user ruling 2026-11-09, option B); the 7-setting mask grid is filed report-only with its separation readout | \|U\| = 0 is provably unreachable via mask ratio at the D6 init (D13); predictor scale reaches it (Eq. 9) |
| D9: pipeline trigger as the memo words it | "saturated" = `frac_unstable` ≥ 0.99, "zero" = `unstable_count` == 0, fires iff all 24 cells are one or the other (user ruling 2026-11-09); I.8 readout filed report-only | the strict reading could never fire at D6 (D9) |
| (01 §6.5) C2 on `DataSide.lam` | C2 on `lam_centred`, the centred covariance's spectrum (user ruling 2026-11-09) | the uncentred top mode is the mean (D2) |
| D3: 1,024 mask draws (round 0 read this as 4 consecutive anchor batches) | 1,024 draws, each the first sample of an independent batch of 256; a fresh `rng(12345)` per pool row (confirmed by the user 2026-11-09) | batch-level Monte-Carlo error (D3); Flag 16, §8 item 8 |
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
side is `data_side_from_x` (§7) on the 512 tokens the golden stores, with the analytic
Bernoulli(0.5) coordinate moments ρ = 0.5·1 and P = 0.25·11ᵀ + 0.25·I. Its Σ = XᵀX/512 is
the fixture's Σ exactly, because every entry of X is ±1.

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
mask-grid settings at batch 256: 10,240 samples each (40 batches of 256), positions from
torch seed 0 (Appendix B). The init-gain grid (D13) uses the anchor's mask and needs no
golden of its own. Task 5 tests `masks.py` against it in two ways.

**Exact checks (no tolerance).** These catch structural errors that a mean cannot.

- **Size map.** For each smoke setting, `smoke_grid_block_size_map` records 256 step
  seeds as [u_pred, h, w, u_enc, h, w]: the two consecutive uniforms of the step-seeded
  generator and upstream's resulting block sizes. `masks.py`'s size function, fed u_pred
  with the target scale and aspect range and u_enc with the enc scale and aspect 1, must
  reproduce every (h, w). This tests the two-draw order, the fixed enc aspect, the
  `int`/`round` sizing and both guards (§2.3). The u values are float32 draws
  (`torch.rand(1).item()` returns the float32 value as a Python float), written with 12
  significant digits. Nine significant digits identify a float32 uniquely, so
  `float(np.float32(u))` recovers the exact value upstream used. The test must convert
  that way before replaying, and the replay is then **exact**, not approximate. All
  3,584 stored u values (7 settings × 256 seeds × 2) round-trip this way (checked with
  numpy while writing this section).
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
tol = 4·√(SE_golden² + SE_ours²), where each SE is the SD of that run's 40 per-batch means
divided by √40; the golden stores `mc_*.sd_batch_means`. A check passes iff
|ours − golden| **<=** tol.

- For the anchor this works out to ±0.0393 on the context fraction
  (`sd_batch_means` = 0.04399, assuming ours has the same SE) and ±0.029 on the target
  coverage.
- **At 0.2, 0.3 and 0.4 the context tolerance is exactly 0.** Every cropped context in
  every batch has exactly 5 tokens (above), so every per-batch mean is 5/64 in both runs,
  both SEs are 0 (the golden's `sd_batch_means` is 0 at these three settings), and the
  check is exact equality with 0.078125. That is why the comparison is `<=`: with `<`, a
  correct sampler would fail. The pre-crop context and the target coverage still vary per
  batch at these settings, so their tolerances are positive.
- **The distributional check cannot separate 0.7 from 0.85.** Their realized contexts
  differ by 0.1695 − 0.1500 = 0.0195, less than either setting's tolerance (±0.0393 at
  0.85, about ±0.051 at 0.7). Only the exact checks above (the size map and the
  geometry) tell those two settings apart.
- Round 0's fixed ±0.02 was about 2 SD on the context fraction, so a correct sampler would
  fail it about one time in twenty. Under a fixed seed that failure would also be
  permanent, which invites seed-shopping. At 4 SD a false failure is about 1 in 10⁴, and
  the exact checks above carry the structural burden. Flag 20.

Upstream's own coverage helper, `estimate_target_mask_coverage` (`mu_utils.py:10–31`,
unused upstream), agrees with our union-coverage measurement: 0.4328 against 0.4353 at the
anchor, and 0.4324–0.4331 against 0.4353–0.4365 across the mask grid. Both are Monte-Carlo
estimates. The exact anchor value is 0.428373 (Flag 33).

---

## 7. Implementation contract (what Tasks 5, 10, 11, 12 and 13 must not guess)

| Item | Pinned in |
|---|---|
| Linear algebra (frozen core): `scipy.linalg.eigh(S)` with S = (A + Aᵀ)/2 and every other argument at its scipy 1.17.1 default, for Σ₁₁ (vectors) and Σ (`eigvals_only=True`); results re-ordered descending. `scipy.linalg.svd(W_p, compute_uv=False, lapack_driver="gesdd")` for s. Report-only diagnostics: `scipy.linalg.svd(W_p, lapack_driver="gesdd")` for u, y and `scipy.linalg.eigvals(W_p)` for the spectral radius. The prototype (Appendix A) uses `numpy.linalg` and is not bound by this row | D2, D4, D5 |
| **Evaluation order (bit-exactness; as built, Flag 38, F1).** D1's exact comparison makes a count bit-exact only if r and t are bit-exact too, and these are the expression orders that make them so, given the same inputs x, ρ, P and p_tgt. ρ, P and p_tgt are reproducible only by running the hashed `masks.py` under the `uv.lock` numpy, not from the spec alone (Flag 40). Each expression is evaluated as numpy evaluates it as written, `@` and `*` left to right. (i) Σ = `(x.T @ x) / n`, then `(Σ + Σ.T) / 2` (`spectrum.second_moment`). (ii) x̄ = `x.mean(axis=0)`; X_c = `x − x̄`; C = `(X_c.T @ X_c) / n`, then `(C + C.T) / 2` (`spectrum.centred_covariance`). (iii) Σ₁₁ = `Σ * P` and Σ_X1 = `Σ * ρ[None, :]`, with coordinate-level ρ and P (`spectrum.masked_moments`); `eigh` receives `(Σ₁₁ + Σ₁₁.T) / 2`. (iv) M = `v_v.T @ Σ_X1 @ v_v`, that is `(v_v.T @ Σ_X1) @ v_v`, with `v_v = np.ascontiguousarray(V[:, :n_valid])`; c = `np.diagonal(M).copy()`; r = `np.abs(c) / a`; δ_dec = `np.linalg.norm(M − np.diag(c)) / np.linalg.norm(M)` (`spectrum.data_side_from_x`). (v) W_p = `(g * W_out) @ (g * W_in)` per draw (`predictor_side.predictor_side`). (vi) t = `p_tgt / s[valid]` per draw; overlap = `np.abs(np.einsum("il,li->l", U, Vh))` (`predictor_side.pred_side_from_matrices`). (vii) t_eq = `p_tgt / (s / s[:, :1])[valid]`; t^R = `t * overlap` (`aggregate.cell_summary`). (viii) Every D8 mean is `float(np.mean(np.asarray(v, dtype=np.float64)))` and every SD is `np.std(v, ddof=0)`, over the per-draw values in draw order (`aggregate._mean`, `aggregate._sd`). (ix) The per-draw fraction is `count / (n_valid_data * L_valid_i)`, with the integer product formed first (`aggregate.cell_summary`). (x) Every geometric mean is `float(np.exp(np.mean(np.log(v))))` over v in the order D10 and D11 give (`aggregate._geo_mean`). (xi) Every count is `aggregate._n_above` on the ascending valid t (the D1 counter row below). `aggregate.cell_summary` calls it per draw at each threshold through `_draw_counts`. `aggregate.unstable_count`, used by `side_ablations` for C4 and C5, drops NaN, sorts and calls the same function. All of this runs single-threaded on the locked stack (numpy 2.3.5 with its bundled scipy-openblas 0.3.30, scipy 1.17.1): `predict.py` hard-sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1 before numpy is imported, and `predict.assert_single_threaded` checks every thread pool. **Why:** a different association or thread count reorders floating-point sums. Computing M as `v_v.T @ (Σ_X1 @ v_v)` moves r by up to 6.9e-15 relative on the fixture, so it is not bit-identical. An implementation that departs from this row agrees to about 1e-14, and its counts can differ only on pairs that close to the threshold (D1) | D1, D2, D3, D5, D8, D10, D11 |
| `DataSide.lam` = eig(Σ) desc (report-only); `DataSide.lam_centred` = eig of the centred covariance C = X_cᵀX_c/n, symmetrized, `scipy.linalg.eigh(eigvals_only=True)`, desc (the only C2 input; `c2_spectral_slope(ds.lam_centred)`); `.a`, `.c` (signed), `.r = \|c\|/a` on non-excluded k; `.a_all` and `.gamma_data` (all N values, for the sorted count); `.n_excluded`; `.decoupling_residual`. Entry point `data_side_from_x(x, m_mean, m_outer)`, which receives the subsample X itself. Exact fields, shapes, dtypes, order and steps: §7.1 | D1, D2, D4, D7, §7.1 |
| `masked_moments(Σ, ρ, P) → (Σ ⊙ P, Σ·diag(ρ))`, where ρ and P are coordinate-level exact means over 1,024 draws | D3 |
| `PredSide.s` (64 × d_fam, desc); `.t = p_tgt/s`, NaN where excluded; `.n_excluded` per draw; `.p_tgt`; report-only `.overlap` and `.spectral_radius_over_smax` (§7.1) | D5, D7, §7.1 |
| `pred_side_from_matrices(w_p: ndarray (n_draws, d_fam, d_fam), p_tgt: float) -> PredSide`, deterministic; `predictor_side(recipe, p_tgt, n_draws, rng, gain: float = 1.0) -> PredSide` builds W_p = (gain·W_out) · (gain·W_in) from `init_draws` (each factor scaled once in float64, then multiplied) and must call it; `test_upstream_oracle` calls it on the golden's W_p. This signature supersedes plan Task 11's | D5, D6, §6.2 |
| `init_draws`: `default_rng(0)` per backbone; W_in (d_pred × d_fam) drawn before W_out (d_fam × d_pred), 0.02·N(0,1); assert \|w\| < 2 on the unscaled draws | D6 |
| torch predictor for the two G2 runs: after `build_predictor` and before the optimizer, under `torch.no_grad()`, `in_proj.weight.mul_(g)` and `out_proj.weight.mul_(g)` with g = the run config's `pred_init_gain`; the runner asserts `pred_init_gain == 1.0` unless the run id ends in `-mulo` / `-muhi` | D6 |
| `unstable_count(r, t, thresh=1.0)`: drop NaN t first; return exactly `int((r[:, None] * t[None, :] > thresh).sum())` without materializing it. Pinned method: sort t ascending, j = searchsorted(t, thresh / r, side="right"), then move each j left while `r[k] * t[j-1] > thresh` and right while `not r[k] * t[j] > thresh` (valid because rounded multiplication is monotone in t). π_k and π_ℓ and `mu_max` = fl(r_max · t_max) follow from the same monotonicity | D1 |
| `test_unstable_count_exact` (Task 11): equality with the materialized brute force, integer for integer, at thresh ∈ {1, 1 − 1e-6, 1 + 1e-6}, on (i) random log-normal r and t and (ii) adversarial t containing thresh / r_k, `nextafter(thresh / r_k, 0)` and `nextafter(thresh / r_k, inf)` for every k | D1 |
| `cell_summary`: the D8 aggregation table, field by field, including the I.8 readout (`s_eq = s / s[:, :1]`, `t_eq = p_tgt / s_eq`, NaN where D7 excludes, then D1's counter); JSON `null` for excluded t | D8, D9, D15 |
| `upstream_sorted_count(ds, ps) -> dict` (anchor-row cells only): D1's six-step sorted recipe on `ds.a_all`, `ds.gamma_data`, `ps.s` and `ps.p_tgt`, float64 quotient, absolute 1e-12 floor; fields `upstream_sorted_count`, `upstream_sorted_total`, `upstream_sorted_frac` | D1, §7.1 |
| `h2_theta_star(summaries, domain_cells) -> dict[str, float]`: θ\*_dom = `float(np.median(...))` of the unrounded `frac_unstable` over the domain's primary cells; then each `ts`/`audio`/`tab` row gets `theta_star_domain` and `h2_predicted_positive = frac_unstable >= theta_star_domain`, and every other row gets `null` for both | D13, D15, §7.1 |
| `degeneracy_report(summaries, grid_cells, n_expected=24) -> dict`: `n_expected` is a fixture-only keyword (a `--fixture` run's pool has its own count); the real run uses 24. Exactly D9's field table (`n_cells`, `saturation_statistic`, `saturation_threshold`, `cells`, `n_saturated`, `n_zero`, `saturated_cells`, `zero_cells`, `all_saturated`, `all_zero`, `trigger_fires`, and report-only `n_distinct`, `frac_unstable_range`, `frac_unstable_eq_range`); `saturated` = `frac_unstable >= 0.99` and `zero` = `unstable_count == 0.0`, on unrounded float64 means; `trigger_fires` = all 24 saturated or all 24 zero. This supersedes plan Task 11's "per statistic: all_zero, all_saturated, n_distinct" and Task 14 Step 7's reading | D9 |
| `smoke_pair.json`: classification zero / positive / mixed from `unstable_count_max` / `unstable_count_min`; `-mulo` = smallest-g zero, `-muhi` = largest-g positive; the five order checks; `pair: null` plus a reason on escalation; `mask_grid_readout` with the paired SD | D13 |
| `side_ablations(cells, grid_cells) -> dict[cell_id, dict]`: the grid is passed explicitly, so the anchor and every other non-grid row stay out of t̄ and r̄ (the plan's one-argument form could not tell them apart). t̄ and r̄ are pooled geometric means, exp(mean(log v)), over the grid cells concatenated in sorted `cell_id` order and (draw, mode) row-major order within a cell; r̄ concatenates per grid cell, so each data side enters once per backbone. A non-grid row takes its backbone's grid T_b, whose s is asserted bit-identical across the grid cells. C4 over k, C5 over ℓ; output fields `data_side_only`, `pred_side_only`, `pred_factor_scalar`, `t_bar`, `r_bar`. A geometric-mean input ≤ 0 or non-finite raises | D10, D11, D15 |
| anchor and smoke masks: §2.3 semantics, constants of D13, batch 256; each of the 1,024 μ-mode draws is the first sample of an independently simulated batch | D3, D13 |
| `masks.py` API: `MASK_SPECS` (37 rows); `sample(spec, rng, n) -> MaskDraw(context, target)`, (n, T) bool, where multiblock is one collated batch of n; `mu_draws(spec, rng, n_draws)`, which is `sample` for the per-sample kinds and, for multiblock, sample 0 of each of n_draws sequential batches of `batch` = 256; `keep_moments(context) -> (ρ, P)` = int64 counts / n; `context_moments = keep_moments(mu_draws(...).context)`. Every rejection loop is capped at 10,000 tries (`RuntimeError`), which is stream-neutral | 01 §3.2, D3, D13 |
| mask seeding: a fresh `np.random.default_rng(12345)` per pool row, consumed sequentially within the row; the mask-grid replicate uses a fresh `np.random.default_rng(12346)` per mask setting | D3 |
| p_tgt = the pooled target fraction over the same 1,024 draws, `float(draws.target.mean())`, rounded once; not the mean of the per-draw fractions (`predict.mask_moments`) | D5 |
| init-gain grid (10 rows, the G2 candidates) and mask-ratio grid (7 rows, report-only, plus the replicate), both computed at P0 | D13 |
| predictions CSV (`prereg/predictions-v1.csv`), one line per (pool row × backbone) = 77 lines plus a header, sorted by `cell_id`, floats `%.12g`. Columns in order: `cell_id, dataset, backbone, domain, role, unstable_count, unstable_count_sd, unstable_count_min, unstable_count_max, unstable_count_eps_lo, unstable_count_eps_hi, mu_max, frac_unstable, data_side_only, pred_side_only, pred_factor_scalar, c1_log_size, c2_spectral_slope, c3_mst_id, n_modes, n_excluded, decoupling_residual, mu_subsample_sha256, mask_moments_sha256, frac_unstable_eq, unstable_count_eq, mu_max_eq, pred_init_gain, theta_star_domain, h2_predicted_positive, c3_mst_slope` (31 columns). This is plan Task 13's 24-column list with the last seven columns appended; it supersedes that list. Two serialization pins for the new columns: JSON `null` is an empty CSV field, and a bool is written `true` / `false` (lowercase, as in JSON). `theta_star_domain` is `%.12g` like every float. Three pins on existing and late columns (Flags 34, 37). (1) `n_modes` and `n_excluded` count (k, ℓ) pairs: `n_modes` = the mean over draws of n_valid_data · L_valid,i, `frac_unstable`'s denominator, and `n_excluded` = N · d_fam − `n_modes`. (2) `c3_mst_slope` is C3's slope m, appended after `h2_predicted_positive`. `c3_mst_id` keeps its place and holds d = 1/(1 − m) when m < 1, and is an empty field (JSON `null`) when m ≥ 1. H5 ranks C3 by m (04 §7.5). (3) The CSV is a **pure projection of the cell JSONs**: every column is a field of the cell file (D15), with the same value, and nothing is computed while writing the CSV. Two more pins (Flag 38, F2 and F10). (4) `mu_subsample_sha256` and `mask_moments_sha256` are the sha256 of the exact bytes D15 names: the (n, N) float64 subsample x passed to `data_side_from_x`, and the token-level ρ ‖ P of the main mask stream (`predict.compute_row`, `predict.mask_moments`; `predict.py` docstring lines 68–72). (5) `dataset` is the pool row's slug, not the slug whose data the row reads | D9, D13, D15 |
| run outputs: `cells/{cell_id}.json`, `degeneracy_report.json`, `smoke_pair.json`, `OUTPUTS.sha256` (covering all of them), plus `../predictions-v1.csv` | D9, D13, D15 |

### 7.1 Pinned signatures (fix round 1, 2026-11-09)

**Why this subsection exists.** Plan Task 11 gives `DataSide` six fields and an entry
point `data_side_from_sigma(sigma, m_mean, m_outer)` that receives Σ only. Two of the
checkpoint's rulings need more than Σ:

- C2's `lam_centred` is computed from the centred subsample X_c (D2). Σ alone does not
  contain x̄, and the shortcut C = Σ − x̄x̄ᵀ is not the pinned recipe.
- Upstream's sorted count (D1) needs **all N** clamped eigenvalues of Σ₁₁ and the singular
  values of Σ_X1. The plan's `DataSide.a` holds only the non-excluded eigenvalues, and
  nothing holds Σ_X1's singular values.

Plan Task 12 also still says it consumes `DataSide.lam`, which the C2 ruling replaced with
`lam_centred` (§8 item 9).

The signatures below therefore **supersede** plan Task 11's `DataSide`,
`data_side_from_sigma` and `PredSide`, and plan Task 12's "Consumes: `DataSide.lam`". The
plan file is not edited. Where it and this subsection disagree, this subsection wins
(Flag 31). Every array is `float64` unless stated otherwise, and "desc" means descending
order, obtained by reversing scipy's ascending output.

```python
# spectrum.py
@dataclass(frozen=True)
class DataSide:
    lam: np.ndarray  # (N,) eigh(Σ), desc. Report-only (D2)
    lam_centred: np.ndarray  # (N,) eigh(C), desc. The only C2 input (D2)
    a: np.ndarray  # (n_valid,) non-excluded eigh(Σ11), desc (D4, D7)
    c: np.ndarray  # (n_valid,) signed v_kᵀ Σ_X1 v_k, in a's order (D4)
    r: np.ndarray  # (n_valid,) |c| / a, in a's order; filed as r_modes (D15)
    a_all: np.ndarray  # (N,) all eigh(Σ11), desc, clamped at 0 (D1 step 1)
    gamma_data: np.ndarray  # (N,) singular values of Σ_X1, desc (D1 step 2)
    n_excluded: int  # N - n_valid (D7)
    decoupling_residual: float  # δ_dec over the non-excluded modes (D4)


def second_moment(x: np.ndarray) -> np.ndarray:
    """(n, N) -> (N, N): S = xᵀx / n, returned as (S + Sᵀ) / 2 (D2)."""


def centred_covariance(x: np.ndarray) -> np.ndarray:
    """(n, N) -> (N, N): X_c = x - mean(x, axis=0); C = X_cᵀX_c / n; returns (C + Cᵀ) / 2."""


def data_side_from_x(x: np.ndarray, m_mean: np.ndarray, m_outer: np.ndarray) -> DataSide:
    """x: (n, N) float64, C-contiguous, rows in mu_subsample.json order (03 §5.1).

    m_mean (N,) and m_outer (N, N) are the coordinate-level ρ and P of D3, i.e. the
    output of expand_moments. expand_moments and masked_moments keep plan Task 11's
    signatures.
    """


# predictor_side.py
@dataclass(frozen=True)
class PredSide:
    s: np.ndarray  # (n_draws, d_fam) all singular values, desc (D5)
    t: np.ndarray  # (n_draws, d_fam) p_tgt / s, NaN where D7 excludes
    n_excluded: np.ndarray  # (n_draws,) int64
    p_tgt: float  # the cell's realized p_tgt (D5)
    overlap: np.ndarray  # (n_draws, d_fam) |<u_l, y_l>|, NaN where excluded. Report-only
    spectral_radius_over_smax: np.ndarray  # (n_draws,) report-only (Appendix A.1b)


# aggregate.py
def upstream_sorted_count(ds: DataSide, ps: PredSide) -> dict[str, float]:
    """D1's sorted recipe. Called on the three anchor-row cells only."""


def h2_theta_star(
    summaries: Mapping[str, Mapping[str, Any]],
    domain_cells: Mapping[str, Sequence[str]],
) -> dict[str, float]:
    """{domain: float(np.median(frac_unstable over domain_cells[domain]))} (D13)."""


# controls.py (plan Task 12): the signature is unchanged; the argument is lam_centred
def c2_spectral_slope(lam: np.ndarray) -> float:
    """Called as c2_spectral_slope(ds.lam_centred), never on ds.lam."""
```

**C1 and C2, as built** (Flag 38, F11). 04 §6 defines both controls. These are the input
and arithmetic choices 04 had left open, written here because 07 owns the μ pipeline that
calls them. 04 §6 now mirrors this paragraph (04 Flag 14, commit `d3f98e8`).

- **C1's n_train** is the row count of the processed `train.npz` array `x`
  (`n_train = int(arrays["x"].shape[0])` in `predict.load_train`). `reader.load_train`
  has already checked that it equals the manifest's `split_counts.train`, so the two
  sources cannot disagree. C1 = `math.log10(n_train)` (`controls.c1_log_size`).
- **C2's logs are natural:** `np.log(np.arange(1, k + 1, dtype=np.float64))` for the
  ranks and `np.log(lam[:k])` for the eigenvalues (`controls.c2_spectral_slope`).
- **C2's OLS** is P10's closed form (`controls._ols_slope`): ū = fsum(u)/k,
  v̄ = fsum(v)/k, slope = fsum((u_i − ū)(v_i − v̄)) / fsum((u_i − ū)²), every sum by
  `math.fsum`.
- **Why pin the base and the function.** The slope does not depend on the log base in
  exact arithmetic, but it does in float64. `math.log` and `np.log` can also differ in
  the last bit. The clean-room oracle used `math.log` and happened to match `np.log` on
  all 30 fixture cells, which is luck, not a guarantee.

**`data_side_from_x`, step by step.** The steps are numbered so that a test can name the
one it checks. Steps 1–6 are the frozen μ core. Steps 7–9 feed report-only fields and C2.

1. Assert `x.dtype == float64`, `x.ndim == 2`, `x.flags.c_contiguous`, a finite x,
   `m_mean.shape == (N,)` and `m_outer.shape == (N, N)`.
2. Σ = `second_moment(x)`; `lam` = `scipy.linalg.eigh(Σ, eigvals_only=True)`, reversed.
3. (Σ₁₁, Σ_X1) = `masked_moments(Σ, m_mean, m_outer)` (D3).
4. (a_raw, V) = `scipy.linalg.eigh((Σ₁₁ + Σ₁₁ᵀ)/2)`. Reverse a_raw and V's columns
   together.
5. n_valid = #{k : a_raw,k > 1e-12 · a_raw,1} (D7). Because a_raw is descending, the
   valid modes are its first n_valid entries, so `a` = a_raw[:n_valid] and V_v =
   V[:, :n_valid]. `n_excluded` = N − n_valid.
6. M = V_vᵀ Σ_X1 V_v; `c` = diag(M); `r` = |c| / a; `decoupling_residual` =
   ‖M − diag(diag M)‖_F / ‖M‖_F (D4).
7. `a_all` = max(a_raw, 0), all N entries. On the valid modes the clamp changes nothing,
   so `a == a_all[:n_valid]` holds exactly; a test asserts it.
8. B = Σ_X1ᵀ Σ_X1; `gamma_data` = √max(0, `scipy.linalg.eigh((B + Bᵀ)/2,
   eigvals_only=True)`), reversed (D1 step 2).
9. `lam_centred` = `scipy.linalg.eigh(centred_covariance(x), eigvals_only=True)`,
   reversed (D2).

`n_negative_c` (D15) = `int(np.count_nonzero(ds.c < 0.0))`, over the non-excluded modes
only. An excluded mode has a_k ≈ 0, so its Rayleigh quotient is rounding noise of either
sign and would make the count meaningless. `n_valid_data` = `len(ds.a)`.

**`pred_side_from_matrices`, step by step** (signature as in the §7 table).

1. Assert `w_p.dtype == float64` and `w_p.ndim == 3` with shape (n_draws, d_fam, d_fam).
2. Per draw: `s` = `scipy.linalg.svd(W_p, compute_uv=False, lapack_driver="gesdd")`
   (frozen core); excluded where s_ℓ ≤ 1e-12 · s₁ (D7); `t` = p_tgt / s, NaN where
   excluded.
3. Per draw, report-only: (U, _, Vh) = `scipy.linalg.svd(W_p, lapack_driver="gesdd")`;
   `overlap`[ℓ] = |U[:, ℓ] · Vh[ℓ, :]|, computed for all ℓ at once as
   `np.abs(np.einsum("il,li->l", U, Vh))` (y_ℓ = Vh[ℓ, :] is an eigenvector of W_pᵀW_p,
   D5 R5; the summation order is §7's evaluation-order row, Flag 38, F1), NaN where step
   2 excludes; `spectral_radius_over_smax` =
   max|`scipy.linalg.eigvals`(W_p)| / s₁.

Step 3's singular values are never used: s always comes from step 2. The Rayleigh
readout t^R = t · overlap (D5 R5) is computed inside `cell_summary` for
`frac_unstable_rayleigh`. `overlap_median` (D15) is `np.nanmedian` over all draws and
modes.

**`h2_theta_star` and the two H2 fields.**

- `summaries` maps `cell_id` to that cell's `cell_summary` output, with unrounded float64
  values. `domain_cells` maps each of `ts`, `audio`, `tab` to its primary `cell_id`s (D13
  table). `predict.py` builds `domain_cells` from the pool's `role == "primary"` rows and
  asserts the lengths 9 / 6 / 9, except under `--fixture`.
  - `domain_cells` holds only the domains that have at least one primary cell
    (`predict.compute`), so a fixture pool may omit a domain without raising. The
    real-pool length assertion catches a missing domain there (Flag 38, F9).
  - A row whose domain is neither `anchor` nor a key of θ\* raises
    (`aggregate.h2_row_fields`).
- It returns `{domain: float(np.median(np.asarray([summaries[c]["frac_unstable"] for c in
  cells], dtype=np.float64)))}`. It raises if a domain's list is empty or names a cell not
  in `summaries`.
- `predict.py` then sets the two fields on every row. If the row's domain has a θ\*:
  `theta_star_domain = theta[domain]` and `h2_predicted_positive = bool(frac_unstable >=
  theta[domain])`, both on unrounded values. Otherwise (`anchor`) both are `None`, which
  is JSON `null`.
- Only then are the cell files and the CSV written (D15, write order).

**Memory and cost.** At the CIFAR anchor, X and X_c are each 20,000 × 3,072 float64 =
492 MB, and each N × N matrix (Σ, Σ₁₁, Σ_X1, V, B, C) is 75 MB. Peak resident memory is
about 1.5 GB of the laptop's 31 GB (constraints.md). Step 8's extra `eigh` costs about
10 s per CIFAR data side (D1). All of it is CPU: 0 GPU-h against the 300 GPU-h budget.

**What each test pins** (Task 11, in addition to the plan's list):

- `test_data_side_fields`: shapes and dtypes as above; `a == a_all[:n_valid]` exactly;
  `a_all >= 0`; every desc array non-increasing.
- `test_lam_centred_shift_invariant`: centring removes a constant shift, so
  `lam_centred` of X + 1e4·11ᵀ equals `lam_centred` of X (unit-scale Gaussian X, n = 2,000,
  N = 32, `default_rng(0)`) to 1e-9 relative. The shortcut Σ − x̄x̄ᵀ fails this test: at
  that shift Σ's entries are about 1e8, and float64 rounding of them alone is about 1e-8
  absolute. Measured during this write-up (uv numpy, seed 0): worst relative error
  5.2e-14 for the recipe and 7.7e-7 for the shortcut.
- `test_gamma_data_is_svd`: `gamma_data` equals `scipy.linalg.svdvals(Σ_X1)` to 1e-10
  relative on non-zero values.
- `test_h2_theta_star`: odd and even counts, the n = 6 midpoint, a domain with ≥ 5 of 9
  values at exactly 1.0 (θ\* = 1.0, and `>=` predicts those cells positive), and the
  `null` fields on an anchor row.

---

## 8. Gate-1 checkpoint rulings (user, 2026-11-09)

Until the checkpoint, this section listed the questions only the user could settle: each
one touches a binding file, or a pin the hierarchy puts above 07. It gave options,
consequences, the reviewer's recommendation and a provisional pin. The user ruled on all
of them at plan Task 3 Step 6, on 2026-11-09, and Task 3b wrote the rulings in. The
rulings are also entry 1 of `results/gate-ledger.md`.

The review of that write-in raised two more questions only the user could settle: H2 was
decided in advance under θ\* = 0, and the budget had no rule for what to cut when the
pilot overruns. The user ruled on both, and confirmed two readings, at a **second
checkpoint** the same day. Those are items 12–14, written in by Task 3b fix round 1, and
entry 2 of the gate ledger. On 2026-11-18 the user decided the two points item 13 had left
to the executor, the budget test and the cut order. Fix round 2 wrote them in, and they
are entry 3 of the gate ledger.

Each item keeps its original number, so older cross-references still resolve. Items 10
and 11 were raised outside 07 (by 03 and by the reviewer) and ruled at the same
checkpoint. Where a ruling departs from a binding research file, that file carries a
marked gloss, "Gloss (gate-1 checkpoint, 2026-11-09, user-approved)", and keeps its
original text visible.

| # | Question | Ruling | Written in |
|---|---|---|---|
| 1 | Smoke pair: mask-ratio grid (A) or predictor init scale (B)? | **B.** The two G2 runs vary the predictor init scale; the 24-cell grid keeps D6; the 7 mask rows stay in the pool, report-only | D6 (init gain), D13; 01 §6.1; 02 §1.8, §9; 03 §1b; 05 §2.3, §3, P1, G2; gloss on experiment-design §6 row 2 |
| 2 | Pipeline trigger: strict or looser? I.8 readout? | **Looser** ("saturated" = `frac_unstable` ≥ 0.99, "zero" = `unstable_count` == 0, fires iff all 24 are one or the other), **plus** a report-only I.8 readout | D8, D9, D15, §7, A.3; 01 §6.4; 05 G1, §8.2; glosses on decision-memo §5 and experiment-design §6 |
| 3 | D1: paired primary? File upstream's sorted count? | **Paired Eq. 51 primary**; upstream's sorted count filed **report-only on the anchor row** | D1, D8, D15, §7 |
| 4 | D3/D5: realized mask moments and realized p_tgt? | **Confirmed** | D3, D5 |
| 5 | θ\* units | **`frac_unstable` units** | D13 (θ\*); 04 §7.3; gloss on research-question H2 |
| 6 | experiment-design §2: "transcribed" or oracle? | **Oracle** (gloss approved) | D14; gloss on experiment-design §2 |
| 7 | "Published boundary" wording | **The tabular boundary (Fig. 4) plus the 07 D13 smoke pair** | D13; 02 §9; 04 §7.3; 05 P1, G2; glosses on experiment-design §6 and research-question H2 |
| 8 | Independent-batch anchor masks and the `rng(12346)` replicate | **Confirmed**, with the replicate rule's minors fixed; the replicate now serves only the report-only mask grid | D3, D13, §7 |
| 9 | C2's spectrum | **Centred, not standardized** covariance of the same subsample (`lam_centred`); μ stays uncentred | D2, D15, §7; 03 §5.2; 04 §6; gloss on experiment-design §5 |
| 10 | TAB "≤ 0.5 A100-h" restriction | **Replaced by the pilot-timing rule** already in that row | glosses on experiment-design §1 and §6 row 10, research-question §1, decision-memo §4.1, §4.2 and §5; 05 G3 |
| 11 | The candidate pool | **As listed** in 03 §1b | 03 §1b.6, Flag 24 |
| 12 | *(second checkpoint)* H2's θ\*, given that θ\* = 0 made H2 constant | **θ\*_dom = the per-domain median `frac_unstable` of the primary cells**, from μ alone, frozen at G1. The smoke pair no longer sets θ\* | D13 (θ\*), D15, §7, §7.1; 01 §6.4; 02 §9; 04 §7.3; 05 §4.2, G1–G3; glosses on research-question H2 and decision-memo §4.2 change 4; Flags 23, 29 |
| 13 | *(second checkpoint)* What G3 cuts if the pilot projects over 180 h | **A pre-registered, outcome-blind degradation rule:** first drop to 2 tabular slots, then cut LR-sweep breadth; otherwise the pilot-budget trigger. *2026-11-18:* the user fixed the test, (i) matrix ≤ 180 h and (ii) all-in ≤ 240 h, and the order: SC first, then the slot, then the sweep | 05 G3, §5.3, §5.5, §5.6, §8.2; 02 §4.2; 03 §6; 04 §7.1; glosses on experiment-design §1, §4, §6, research-question §1 and decision-memo §4.1, §4.2 change 1, §5 trigger 2; ledger; Flag 30 |
| 14 | *(second checkpoint)* Keep the extra glosses? Sorted count report-only? | **Both confirmed:** the glosses on research-question §1 and decision-memo §4.1, §4.2 and §5 trigger 2 stay; the sorted count stays report-only, on the three anchor-row cells, and need not tie to 1,507 / 147,072 | D1; 99 §6.4; Flag 25 |

**1. The smoke pair** (Flags 12, 13, 17, 22). *Asked:* option A, the 7-setting
mask-ratio grid with an ordinal Case 2 (pinned until ruled), or option B, a
predictor-init-scale pair for the 2 G2 runs only. *Ruled:* **option B**.
- The pre-listed init-gain grid is g ∈ {1, 2.5, 5, 10, 25, 40, 50, 100, 250, 500}, that
  is std 0.02 to 10.0. It is upstream's `MASTER_SCALES` from 0.02 up, and it contains the
  D6 value (D13).
- Selection is Case 1: `-mulo` = the smallest-g setting with |U| = 0 in all 64 draws,
  `-muhi` = the largest-g setting with |U| ≥ 1 in all 64 draws. Ties are impossible. If no
  setting is zero, or an order check fails, the pair is `null` and the user is asked at
  P0, before any GPU time (D13).
- Every setting gets μ filed at P0. The 7 mask rows stay in the pool, report-only.
- The I.8 caveat is written into G2's reading: the predictor re-equilibrates, so collapse
  is not guaranteed even at |U| = 0 (D13).
- The anchor's training init stays D6. The two smoke runs set the gain through
  `pred_init_gain` (D6; 02 §1.8; 05 §3).

**2. The pipeline trigger** (Flags 8, 18, 24). *Asked:* the strict reading (pinned until
ruled) or a looser one, and whether to pre-list the I.8 factor. *Ruled:* **looser, plus
the I.8 readout.**
- A primary cell is saturated iff `frac_unstable` ≥ 0.99 (`>=` on the unrounded float64
  64-draw mean) and zero iff `unstable_count` == 0. The trigger fires iff all 24 primary
  cells are saturated or all 24 are zero. The `degeneracy_report.json` fields are in D9.
- The I.8 readout scales each draw's W_p so that s_max = 1. Its fields are
  `unstable_count_eq`, `frac_unstable_eq` and `mu_max_eq`, in every cell's JSON and in the
  CSV (D8, D9, D15, §7). It is report-only: never the trigger, never a hypothesis test.
- **Kept for the record: the strict reading could never have fired at the D6 init.**
  Saturation could not hold "under every pre-listed secondary", because `mu_max` has no
  saturated state. Zero was impossible because the worst-draw t_min is
  **3.009 (B1), 3.583 (B2) and 1.855 (B3) > 1** at p_tgt = 0.5, and max_k r_k ≥ 1, so
  |U| ≥ L_valid in every draw of every cell (D9, D13 proof, Appendix A.4). Under the ruled
  reading the zero branch is still unreachable at D6, but the saturation branch can fire.

**3. The primary pairing** (Flag 1, Flag 25). *Ruled:* **paired Eq. 51 is the primary.**
Upstream's sorted count is filed report-only on `cifar100__b1/b2/b3` as
`upstream_sorted_count`, `upstream_sorted_total` and `upstream_sorted_frac`, by D1's
six-step recipe. It isolates V1 on the real anchor. It is not expected to reproduce
upstream's 1,507 / 147,072, which also carries V2, V3, V5 and V7.
- The ruling said "the anchor row". That row is three cells, anchor × b1/b2/b3, which is
  consistent with ruling 11's anchor μ for all three backbones. The user confirmed this
  reading, and the report-only status, at the second checkpoint (item 14).

**4. Realized mask moments and p_tgt** (Flags 4, 7). *Ruled:* **confirmed.** The anchor's
p_tgt is the realized ≈ 0.435, not upstream's 0.15, and the masks' exact moments replace
the scalar Bernoulli closed form. [Number corrected in Flag 33: the exact value is 0.428373,
and ≈ 0.435 was the oracle's 40-batch estimate. The ruling, realized rather than 0.15, is
unchanged.] The paper's own image μ used the nominal 0.85 / 0.15
(Table 19); that departure is recorded as V3 and V5.

**5. θ\* units** (Flags 12, 19c, 23). *Ruled:* **θ\* is in `frac_unstable` units.**
research-question H2 carries the gloss. Calibrated against the Case 1 pair and the
tabular boundary, θ\* = 0: positive iff `frac_unstable` > 0. The rule freezes at gate 1,
and the value is recorded at gate 3 only if G2 passes (D13; 04 §7.3). See "noted at
write-in" below for what this does to H2.
- **Superseded in part by item 12.** The units stand. The calibration against the pair,
  and with it θ\* = 0 and the gate-3 recording, are replaced by the per-domain median,
  frozen at gate 1 (D13).

**6. Oracle, not transcription** (Flag 14). *Ruled:* **approved.** experiment-design §2
carries the gloss "specified from the paper's equations; released code used as a test
oracle" (D14).

**7. "Published boundary"** (Flags 12, 19b, 19d). *Ruled:* **"published boundary (on
CIFAR)" means the paper's tabular boundary (Fig. 4, the phase diagram over predictor scale
and context ratio with μ = 1 drawn on it), plus the 07 D13 smoke pair.** Glossed in
experiment-design §6 (row 2 and the P1 bullet) and in research-question H2. Applied in
04 §7.3, 05 P1 and G2, and 02 §9. research-question.md:101 (Flag 19b) was not part of
this ruling. It is glossed there as of 2026-11-18 (executor reading, for user confirmation
at G1; below).

**8. Independent-batch masks and the replicate** (Flags 4, 16, 17, 27). *Ruled:*
**confirmed.** The deferred minors are fixed:
- *Seeding.* Each pool row uses a fresh `rng(12345)` and each mask-grid replicate a fresh
  `rng(12346)`, consumed sequentially within the row and never shared (D3).
- *"Same ordering".* The replicate's mean `frac_unstable` for the main stream's hi setting
  is strictly greater than its value for the main stream's lo setting (D13).
- *Noise scale.* Separation uses the SD of the 64 paired per-draw differences, not the
  pooled unpaired SE (D13).
- *Cost.* The replicate adds ≤ 40 min of CPU and 0 GPU-h (D3).
- *Scope.* Under option B the replicate and separation rule apply **only to the
  report-only mask grid**, as a readout in `smoke_pair.json`. They select nothing and do
  not apply to the init-gain grid.

**9. C2's spectrum** (Flags 19f, 26). *Ruled:* **the centred, not standardized,
covariance of the same flattened raw-token subsample.**
- The field is `DataSide.lam_centred`, filed in every cell's JSON. `c2_spectral_slope`
  reads only it (D2, D15, §7).
- The μ data side stays uncentred, per Eq. 2.
- This is a ruling against experiment-design §5's literal "token-correlation
  eigenspectrum", recorded with a gloss there.

**10. The TAB "≤ 0.5 A100-h" restriction** (03 Flag 17's observation; 99 §6.3 line 7).
*Ruled:* **replaced by the pilot-timing rule** that experiment-design §1's TAB row already
contains ("exact 3 IDs fixed at gate 3 from pilot timing").
- Why: T-JEPA's Table 11 puts every candidate classification set above 0.5 A100-h:
  Adult 0.84, Helena 1.03, Jannis 1.27.
- Glossed in experiment-design §1 and §6 row 10, research-question §1, and decision-memo
  §4.1, §4.2 change 1 and §5 trigger 2.
- The P5 budget risk is stated in the §6 gloss and in the ledger.

**11. The candidate pool.** *Ruled:* **as listed in 03 §1b.** MNIST stays out.
SpokenArabicDigits (299 tokens), ALOI (128 tokens) and `sc11` stay in. Anchor μ is
computed for all three backbones (03 Flag 24 / R9, the superset accepted). Jannis's exact
counts (60,287 / 6,699 / 16,747) are confirmed.

**12. H2's θ\*: the per-domain median** (second checkpoint; Flags 23, 29). *Asked:* the
write-in found that θ\* = 0 made H2's classifier constant (below, "noted at write-in"), so
H2 was decided before any GPU run. *Ruled:* **θ\*_dom is the per-domain median
`frac_unstable` of the primary cells, computed from μ alone and frozen in the
pre-registration at G1.** The G2 smoke pair stays as the μ-collapse sanity check and no
longer sets θ\*.
- *Pinned at write-in* (D13, D15, §7.1):
  - the cell sets `ts` 9, `audio` 6, `tab` 9 (03 §1b.2 primaries × b1/b2/b3);
  - the unrounded 64-draw mean as each cell's value;
  - `np.median` (x₅ for n = 9; (x₃ + x₄)/2 for n = 6);
  - the prediction `frac_unstable >= θ*_dom`, with `>=` so that a median of 1.0 from
    saturated cells does not empty the positive class;
  - the fields `theta_star_domain` and `h2_predicted_positive`, in the cell JSON and as
    the CSV's two columns before the final `c3_mst_slope`;
  - no recomputation at G3, after a swap or a dropped slot.
- *What H2 now tests:* within each domain, whether the cells μ ranks in the upper half
  have positive benefit and the lower half non-positive. It no longer tests the absolute
  μ = 1 boundary, which every primary cell already exceeds at D6.
- *Knock-on, recorded:* the first H2 gloss's "exceeds θ\*" and 04's `> θ*` become `>=`.
  The second gloss on research-question H2 says so (Flag 29).

**13. The G3 degradation rule** (second checkpoint; Flag 30; 05 G3 holds the full rule).
*Asked:* what G3 cuts when the pilot projects more than 180 h. *Ruled:* **first drop to 2
tabular slots, keeping ≥ 2 datasets per domain; then cut the LR sweep's breadth;
pre-registered and outcome-blind.** The user's words were: "If the gate-3 pilot projects
over 180 h, drop to 2 tabular slots first (still ≥ 2 datasets per domain), then cut
LR-sweep breadth."
- *Pinned at write-in (fix round 1; the first bullet, the fourth bullet's "first
  combination with P ≤ 180 h", and the bad news below are superseded by the 2026-11-18
  decision that follows):*
  - the quantity is projected **total** spend P: matrix rows 1–14 plus the two named
    reserve items, the LR sweeps and the fixed-horizon continuations. "Total spend" was
    the controller brief's paraphrase, not the user's word. The executor chose the
    all-in reading because the checkpoint question (finding I1) had framed the overspend
    all-in;
  - the dropped slot is the tabular slot with the highest pilot-projected slot cost, ties
    to the slug first in byte order;
  - "cut LR-sweep breadth" is 05 §5.3's pre-registered 2-point sweep {3e-4, 1e-3},
    dropping 3e-3, for every cell and both arms;
  - 03 §6's SC rule (A → B → C) is applied inside each level, so the order is L0-A,
    L0-B, L0-C, L1-A, …, L2-C, and the first combination with P ≤ 180 h is chosen;
  - if none fits, the pilot-budget trigger fires.
- *Bad news, stated plainly:* with the named items included, even the planning-rate
  plan (177 h + 20–28 h) is over 180 h at SC-A. At Table 11's rates the rule keeps the
  study only at SC-C with 2 tabular slots, and also needs the 2-point sweep if row 11
  scales too. Table: 05 G3.
- **Decided by the user, 2026-11-18** (fix round 2; ledger entry 3). These decisions
  supersede the all-in-≤-180 reading above.
  - *The budget test.* G3 passes iff **both** (i) the training matrix (rows 1–14) is
    ≤ 180 h **and** (ii) the all-in projection (the matrix plus the LR sweeps and the
    fixed-horizon continuations) is ≤ 240 h, the working cap that keeps constraints.md's
    20% margin. Degradation walks the levels in order until both hold. L2 stays live
    because it lowers (ii). *Corrected in the pre-G1 docs sync:* L2 is effectively
    unreachable. A measured 3-point sweep over 25 h already gets the 2-point grid at
    every level (05 §5.3), so L2 can change the choice only if the sweep is ≤ 25 h and
    the continuations exceed ~35 h, and then it saves ≤ 8.3 h (05 G3, Flag 14).
  - *The cut order.* SpeechCommands shrinks first (03 §6's A → B → C nested inside each
    level), then the costliest tabular slot is dropped, then the 2-point sweep
    {3e-4, 1e-3} applies.
  - *Status of each pin.* The all-in P is superseded. The SC nesting is user-approved.
    The slot cost and its byte-order tie-break are an executor pin, accepted by the
    controller. The L2 grid reuses 05 §5.3 and is user-approved.
  - *Outcome at the planning arithmetic* (05 G3 table).
    - At planning rates the rule keeps the plan as designed: L0-A, matrix 176.9 h,
      all-in 196.9–204.9 h.
    - At Table 11's rates it chooses L1-B: Jannis dropped, SC-B, and the 3-point sweep.
      The matrix is 161.3 h with row 10 scaled, or 167.7 h with rows 10 and 11 scaled.
  - *New in the same round:* the TAB ID rule (05 G3, 03 §1b.2) pins how the three
    tabular IDs are fixed from pilot timing. It was an executor pin and is now
    **user-confirmed at G1 (2026-11-18; gate-ledger Entry 5).**

**14. Confirmations** (second checkpoint; Flag 25). *Ruled:* the glosses Task 3b added
beyond the minimum (research-question §1; decision-memo §4.1, §4.2 change 1, §5 trigger 2)
stay. Upstream's sorted count stays a report-only diagnostic and is not required to tie
to 1,507 / 147,072. It is filed on the three anchor-row cells, anchor × b1/b2/b3, which is
consistent with ruling 11 (D1).

**Noted at write-in (not ruled; for the user, also in the gate ledger).**

- **H2 is decided in advance at the D6 init** (Flag 23). With θ\* = 0 in fraction units,
  every primary cell has `frac_unstable` > 0 (|U| ≥ L_valid), so H2's classifier predicts
  "positive" in all 24 cells. Its balanced accuracy is then 0.5 in every domain that has
  both signs, so H2 cannot reach 0.75 and meets its own falsification clause, unless it
  is declared underpowered. The same holds for any θ\* below the smallest primary-cell
  fraction. This follows from rulings 1, 3 and 7 together with the D13 proof. 07 records
  it and does not re-decide.
  - **Resolved at the second checkpoint by item 12.** Under the median rule both classes
    are non-empty in every domain unless all its cells share one fraction (D13).
- **P0's CPU time** (Flag 21): ≈ 2.5 h single-threaded, pessimistic, against plan Task 14
  Step 5's "under 1 h". The init-gain rows add ≤ 60 min and the replicate ≤ 40 min.
  The cost is 0 GPU-h.
- **The P5 budget risk** (item 10): scaling experiment-design row 10 by Table 11's mean
  (1.05 A100-h against the row's 0.5) gives ≈ 90 GPU-h instead of 43, i.e. +47 h and a
  planned total of ≈ 224 h. If row 11's compute-capped scratch runs scale the same way,
  add +12 h, for ≈ 236 h. Both are above the 180 h re-budget target, within the 240 h
  cap and the 300 GPU-h budget. G3's pilot-budget trigger decides.
  - **Corrected in fix round 1.** "Within the 240 h cap" holds for the matrix alone. The
    same experiment-design §6 charges the LR sweeps (15–20 h) and the fixed-horizon
    continuations (5–8 h) to the reserve. With them, the headroom to 240 h is 16 h or 4 h
    before those items, and committed spend is ≈ 244–264 h, **over** the 240 h cap that
    holds constraints.md's 20% margin, though under the 300 h budget. At these rates G3's
    "go only if ≤ 180 h" fails at L0, and the item 13 rule decides.
  - *Since 2026-11-18,* G3 tests both figures separately: the matrix against 180 h and
    the all-in figure against 240 h (item 13).
- **The init-gain smoke runs and the forward pass** (Flag 22). μ's linear path scales as
  g², but a LayerNorm-ed residual stream before `out_proj` makes the realized output scale
  roughly as g. Only `in_proj` and `out_proj` are scaled; upstream tabular scales every
  ≥ 2-D predictor parameter.
  - **Made precise in fix round 1.** The predictor has a final LayerNorm over the whole
    sequence before `out_proj` (01 §4.4, as in I-JEPA and upstream). So the realized
    output scale is ≈ g, not "roughly"; without that norm it would lie between g and g²
    (D6).
- **Glossed 2026-11-18 at RQ:96 and RQ:101 (executor reading, for user confirmation at
  G1):**
  - Flag 19a: research-question.md:96, "EMA rate … equivalent knobs on μ", against D12.
  - Flag 19b: research-question.md:101, "plus CIFAR/STL/ImageNet I-JEPA", against K.2.

  Neither was ruled at this checkpoint. The glosses are marked as executor readings, and
  they change no hypothesis, threshold or prediction.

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
  r_k > 1/t_min. With the trace lemma (D13), max_k r_k ≥ 1, so the count can never be 0
  at the D6 init. Only a larger init (D13's init-gain grid) can reach 0.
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
  That p_tgt is the oracle's estimate; the exact value is 0.428373 (Flag 33). This
  prototype record keeps the value it ran with.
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
plausible spectrum. Work proceeds.** Round 1 found that the safety net round 0 relied on
for saturation did not exist as written, and sent the concern to the user. The user ruled
on 2026-11-09 (§8 item 2) that a cell is saturated at `frac_unstable` ≥ 0.99 and that the
trigger fires when all 24 primary cells are saturated (or all zero). The net now exists.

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
- Under the round-1 strict reading, `mu_max` had no saturated state, so even an
  all-saturated grid would not have fired the trigger. Under the ruled reading (D9) it
  does: if all 24 primary cells reach `frac_unstable` ≥ 0.99, `trigger_fires` is true.
  58 of the 108 synthetic cells above are at that level, so on flat real spectra this
  branch is live. A grid where *most* cells are saturated still fires nothing;
  `degeneracy_report.json` lists `n_saturated` and `saturated_cells`, so the user sees the
  distribution before the freeze either way.
- The zero branch cannot fire at D6 (t_min > 1 and max r ≥ 1; A.4).
- The I.8 readout (D9) is the report-only view of how much of this saturation is the
  init scale. At s_max = 1, t_min = p_tgt ≈ 0.5, so a data mode needs r_k > 2 before even
  the top predictor mode makes it unstable.
- Nothing in this appendix tunes a constant to avoid saturation.

### A.4 Init-gain bracket and worst-draw t_min (D9, D13)

The numbers D9 and D13 quote for the B1 init-gain grid and the strict-unreachability fact
come from the 64 D6 draws alone, with no data. Task 3b produced them with the numpy
snippet below; the frozen core uses scipy's `gesdd` (§7), which agrees to about 1e-15
relative. The snippet is not a repository file. It is reproduced here so that a reader
can re-derive every constant:

```python
import numpy as np

BACKBONES = {"b1": (192, 96), "b2": (128, 128), "b3": (256, 256)}  # (d_fam, d_pred), D6
GAINS = [1, 2.5, 5, 10, 25, 40, 50, 100, 250, 500]  # the init-gain grid, D13
P_TGT = 0.4353  # the oracle's 40-batch estimate (Appendix B); exact value 0.428373 (Flag 33)


def d6_spectra(d_fam, d_pred):
    """Largest and smallest valid singular value of W_p for the 64 D6 draws."""
    rng = np.random.default_rng(0)
    s_max, s_min = [], []
    for _ in range(64):
        w_in = 0.02 * rng.standard_normal((d_pred, d_fam))
        w_out = 0.02 * rng.standard_normal((d_fam, d_pred))
        s = np.linalg.svd(w_out @ w_in, compute_uv=False)
        s = s[s > 1e-12 * s[0]]  # D7
        s_max.append(s[0])
        s_min.append(s[-1])
    return np.array(s_max), np.array(s_min)


spectra = {b: d6_spectra(*dims) for b, dims in BACKBONES.items()}
for b, (s_max, s_min) in spectra.items():
    print(f"{b}: worst-draw t_min at p_tgt 0.5 = {0.5 / s_max.max():.4f}")
s_max, s_min = spectra["b1"]
print(f"b1 s_min over draws: [{s_min.min():.6f}, {s_min.max():.6f}]")
print(f"b1 R1/R0 = {s_min.max() / s_min.min():.4f}")
print(f"b1 min over draws of s_max/s_min = {(s_max / s_min).min():.3f}")
for g in GAINS:
    r0 = g * g * s_min.min() / P_TGT
    r1 = g * g * s_min.max() / P_TGT
    print(f"g={g:<5} sigma={0.02 * g:<5g} R0={r0:<10.5g} R1={r1:<10.5g}", end=" ")
    print(f"mean s_max={g * g * s_max.mean():.4g}")
```

Its output (`OPENBLAS_NUM_THREADS=1`, numpy 2.3.5), copied verbatim:

```text
b1: worst-draw t_min at p_tgt 0.5 = 3.0087
b2: worst-draw t_min at p_tgt 0.5 = 3.5835
b3: worst-draw t_min at p_tgt 0.5 = 1.8550
b1 s_min over draws: [0.012348, 0.015627]
b1 R1/R0 = 1.2656
b1 min over draws of s_max/s_min = 10.131
g=1     sigma=0.02  R0=0.028366   R1=0.0359     mean s_max=0.1563
g=2.5   sigma=0.05  R0=0.17729    R1=0.22437    mean s_max=0.9769
g=5     sigma=0.1   R0=0.70915    R1=0.89749    mean s_max=3.908
g=10    sigma=0.2   R0=2.8366     R1=3.59       mean s_max=15.63
g=25    sigma=0.5   R0=17.729     R1=22.437     mean s_max=97.69
g=40    sigma=0.8   R0=45.386     R1=57.44      mean s_max=250.1
g=50    sigma=1     R0=70.915     R1=89.749     mean s_max=390.8
g=100   sigma=2     R0=283.66     R1=359        mean s_max=1563
g=250   sigma=5     R0=1772.9     R1=2243.7     mean s_max=9769
g=500   sigma=10    R0=7091.5     R1=8974.9     mean s_max=3.908e+04
```

*`P_TGT`.* The snippet ran with `P_TGT = 0.4353`, the oracle's 40-batch estimate of the
anchor's target fraction. The exact value is 0.428373 (Flag 33). Appendix A is a
non-frozen prototype record, so the snippet and its printout stay as they were computed.
`P_TGT` enters only R0 and R1, which at the exact value are 1.6% higher (D13's bracket
table says how much that matters).

*Reading.*
- The three worst-draw t_min values are the strict-unreachability fact of D9 and §8
  item 2. All are above 1, so with max_k r_k ≥ 1 no draw of any primary cell can have
  |U| = 0.
- R0 and R1 give D13's bracket table. R1/R0 is the same for every g, which is why the
  mixed bands never overlap on a grid whose consecutive g² ratios are ≥ 1.5625.
- The smallest per-draw s_max/s_min (10.131) is why the I.8 readout can never be zero for
  B1 (D9).
- R0 and R1 scale as 1/p_tgt. Against the printed `P_TGT = 0.4353`, every band edge
  moves up by 1.6% at the exact anchor value 0.428373 and by 2.2% at the pinned stream's
  0.42589, which is the value P0 files. The bracket is unaffected, because consecutive g²
  differ by at least 1.5625× (Flag 33; D13). *Corrected in the docs-sync review round.*
  This bullet used to say that the realized p_tgt "cannot move a band edge by more than
  a few tenths of a percent". That held only around the oracle's estimate, with its
  Monte-Carlo SD of 0.0023, and not against the exact value.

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

**Masks, anchor configurations** (10,240 samples per configuration). The "mean target
union" column is the oracle's Monte-Carlo estimate from 40 batch-level size draws. The
exact anchor value is 0.428373 (Flag 33).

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
adjudications are in `99-redteam-report.md` §6, "Phase-1 implementation findings". The
user ruled on every §8 item on 2026-11-09. Flags 1–20 keep their original text, and a
closing "Ruled" note says how each user-facing one was settled. Flags 21–28 are new in
Task 3b; 99 §6.4 adjudicates them. Flags 29–32 are new in Task 3b fix round 1, after the
user's second checkpoint (§8 items 12–14); 99 §6.4 adjudicates them too.**

1. **D1 — paired, not sorted.** The primary count uses Eq. 51's eigenvector pairing on the
   data side. The upstream sort is not adopted, even as a secondary. §5 calls Table 2's
   metric the "singular-value form", but C.7 defines it by Eq. 51, and A.4 says Eq. 31
   matches Eq. 51 only when the orderings coincide. §8 item 3. *Ruled 2026-11-09:* paired
   primary; the sorted count is filed report-only on the anchor row (Flag 25).
2. **D1 — `r_tight_tilde` is report-only.** Round 0 added it as a pre-listed secondary;
   experiment-design §2 (lines 86–87) pre-lists only max μ and fraction μ > 1, so it is
   demoted and kept out of the pipeline trigger. It sits at min(N, L_valid) in all but 1
   of 6,912 synthetic draws, so it is likely uninformative at init.
3. **D2 — raw tokens, not upstream's embedded and pooled tokens** (V2).
4. **D3 — exact mask moments, not upstream's scalar p = 0.85** (V3). The anchor's realized
   context is 0.17. The paper's own image μ also used the nominal 0.85 (Table 19). §8
   item 4. *Ruled 2026-11-09:* confirmed.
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
7. **D5 — anchor p_tgt is the realized 0.435, not upstream's 0.15** (V5). (The number is
   corrected in Flag 33 to an exact 0.428373.) This departs
   from the plan's default and from the paper's own image computation. p_tgt as a
   target-token fraction is a convention (§1.1). §8 item 4. *Ruled 2026-11-09:* confirmed.
8. **D9 — init-time μ only; the scope risk is recorded.** Escalating to the
   equilibrium-scale predictor factor is documented, not adopted, and would amend D9.
   Round 0 called it the escalation path "if `degeneracy_report` fires"; under the strict
   trigger the report cannot fire on saturation (Flag 18). §8 item 2. *Ruled 2026-11-09:*
   the primary stays init-time; the equilibrium-scale factor is filed as the report-only
   I.8 readout (Flag 24).
9. **D10 — pooled-over-modes geometric means;** C4/C5 count modes, not pairs.
10. **D12 — EMA is not a μ input.** This corrects 01 §5.2/§6.2, 02 §1.4 and 05 §4.2 item 6.
    Upstream's EMA matches our pin, which closes 99 §5 unresolved #1. It conflicts with
    research-question.md:96 (Flag 19a), and it depends on R5 (Flag 6).
11. **D13 — anchor enc scale (0.8, 0.9), not (0.85, 1.0).** The distribution is identical
    at 8×8. The source changes from EB-JEPA to DvD `multiblock.py`, quirks included. The
    sampler description is corrected in round 1: two separate size draws (target first),
    a fixed context aspect of 1, the `w ≥ W` guard, and last-sampled-first relaxation.
12. **D13 — smoke-pair Case 2 is forced.** The trace lemma proves |U| ≥ L_valid for every
    mask setting at the D6 init, on any data, so G2 can only be ordinal on the mask-ratio
    grid. This changes how 05's G2 "collapse-side" is read, and it makes θ\* a CIFAR-unit
    count whose transfer across N and L is unresolved. §8 items 1, 5, 7. *Ruled
   2026-11-09:* moot for G2. The G2 pair now comes from the init-gain grid (Case 1), and
   θ\* is in fraction units.
13. **D13 — the predictor-scale smoke pair (Eq. 9) is the only route to |U| = 0** at init.
    For B1 it needs s_min ≥ p_tgt·r_max, an init std of at least about 0.12·√r_max. It is
    not adopted, because it would contradict experiment-design's "mask-ratio knob" and
    touch D6. §8 item 1. *Ruled 2026-11-09:* adopted for the two G2 runs only (option B).
    D6 is unchanged for every other cell, and experiment-design row 2 is glossed (Flag 22).
14. **D14 — oracle, not transcription.** Supersedes 01 §6.1/§6.3. The sentence in
    experiment-design §2 ("transcribed from the released code") needs a marked gloss. §8
    item 6. *Ruled 2026-11-09:* approved, and the gloss is in place.
15. **D15 — `r_modes` + `t_modes_per_draw` replace `mu_modes`;** every aggregate is named,
    and excluded t is JSON `null`.
16. **D3 — independent-batch anchor masks (pre-freeze deviation).** Each of the 1,024
    μ-mode draws is the first sample of its own simulated batch of 256, instead of round
    0's 4 consecutive batches. The 1,024-draw pin is unchanged. The Monte-Carlo SD of the
    anchor's realized context falls from 0.028 to 0.0014 (p_tgt: 0.019 to 0.0023), for
    under half an hour of CPU and 0 GPU-h. Adopted provisionally; §8 item 8. *Ruled
    2026-11-09:* confirmed; a fresh `rng(12345)` per pool row (Flag 27).
17. **D13 — the smoke grid is near-degenerate at 8×8, and the selection rule is new.**
    0.2–0.4 crop to exactly 5 context tokens in every batch, 0.5–0.6 to 5–8, and the
    realized context spans only 0.078–0.170. Selection uses `frac_unstable`, requires a
    3-SE separation plus agreement on a replicate mask stream `rng(12346)`, and escalates
    to the user at P0 if no pair separates. `rng(12346)` is a new pre-freeze constant,
    used only by this rule. *Ruled 2026-11-09:* the mask grid is report-only. The
    separation rule survives as a readout with a paired SD (Flag 27).
18. **D9 — the pipeline trigger is read strictly.** It fires only on an all-zero or
    all-saturated grid under every pre-listed secondary. `mu_max` has no saturated state,
    so saturation never fires it. Round 0's A.3 and 99 §6.2 #18 misread this. "Saturated"
    is now defined (every pair in every draw). A looser reading is §8 item 2. *Ruled
    2026-11-09:* the looser reading. A cell is saturated at `frac_unstable` ≥ 0.99, and
    the trigger fires when all 24 cells are saturated or all are zero (Flag 24).
19. **Binding-document conflicts, named and not edited** (`research/question/*` is
    binding; 07 is lower in the hierarchy, so each needs a user ruling or a marked gloss):
    - a. research-question.md:96 — "EMA rate, mask ratio, and predictor scale are
      equivalent knobs on μ" against D12. Glossed 2026-11-18 (executor reading, for
      user confirmation at G1).
    - b. research-question.md:101 — the boundary "confirmed across 800+ Tabular-JEPA
      configs plus CIFAR/STL/ImageNet I-JEPA" against 01 flag 12 and K.2 (the image
      init-time quantity is "null"). Glossed 2026-11-18 (executor reading, for user
      confirmation at G1); §8 item 7.
    - c. research-question.md H2, the Mechanism bullet — θ\* "calibrated once on the
      theory's published home-regime boundary plus our CIFAR anchor cell" against D13
      Case 2, which drops the published-boundary half. §8 item 5.
    - d. experiment-design.md §6 (the run matrix): row 2's "straddle the published μ
      boundary" and the "P1 before the grid" bullet's "reproduce the published boundary
      on CIFAR", against D13 (there is no published CIFAR boundary, and mask ratio
      cannot reach |U| = 0). §8 items 1, 7.
    - e. experiment-design.md §2, the "μ computation" paragraph — the pre-listed
      secondaries are max μ and fraction μ > 1. Resolved by demoting `r_tight_tilde` to
      report-only (Flag 2); no gloss needed.
    - f. experiment-design.md §5 (baselines), the "Spectral-decay slope" row — C2 uses
      the "token-correlation eigenspectrum", but `DataSide.lam` is the uncentred second
      moment's spectrum (D2). §8 item 9.

    *Status after the 2026-11-09 rulings:* c, d and f are ruled (§8 items 5, 7, 1 and 9),
    and their binding sentences now carry marked glosses. a and b were not part of the
    checkpoint. They are glossed as of 2026-11-18 (executor reading, for user
    confirmation at G1).
20. **§6.3 — Task 5's mask tests change.** The fixed ±0.02 tolerance becomes
    4·√(SE_golden² + SE_ours²) (about ±0.039 on the anchor's context fraction), and exact
    checks are added: the size map, the strict `> min_keep`, the crop, and the relaxation
    order. Plan Task 5's "|context| ≥ 4" and "±0.02" are superseded by §6.3. *Task 3b:*
    the comparison is pinned as `<=` (exact equality at 0.2–0.4, where the tolerance is
    0), and the size-map replay is exact via `np.float32(u)`.

**Raised 2026-11-09 (Task 3b, writing in the gate-1 rulings).**

21. **D3 — P0's CPU time is ≈ 2.5 h, pessimistic, not "under 1 h".** There are 25
    multiblock data sides (the anchor, 7 mask rows, 10 init-gain rows and 7 replicates),
    each ≤ 6 min, dominated by the ≤ 5 min mask-simulation bound. It costs 0 GPU-h. Plan
    Task 14 Step 5's expectation is superseded. The init-gain rows are computed
    independently, not cached, to keep "no special case in code" (03 §1b.2).
22. **D6/D13 — how the init-gain grid is built.** These are executor choices made inside
    the ruling (option B), stated so they can be challenged:
    - the grid is upstream's `MASTER_SCALES` from 0.02 up (10 values, 500×). Values below
      0.02 are dropped because they can never be selected;
    - the gain multiplies the frozen D6 draws (both factors once, then the product), and
      no fresh draw is made at std 0.02·g;
    - torch scales only `in_proj` and `out_proj`. Upstream tabular scales every ≥ 2-D
      predictor parameter;
    - caveat: a LayerNorm-ed stream before `out_proj` makes the realized output scale
      roughly as g while μ's W_p scales as g², and large gains give large early losses
      (clipped at 1.0).

    *Made precise in fix round 1:* the predictor applies a final LayerNorm to the whole
    sequence before `out_proj` (01 §4.4; I-JEPA convention and upstream
    `vision_transformer.py:228`, 284, 287). The realized output scale is therefore ≈ g.
    Without that norm it would lie between g and g² (D6).
23. **D13 — θ\* = 0 makes H2's classifier constant at the D6 init (noted, not ruled).**
    Every primary cell has `frac_unstable` > 0 (D13 proof), so H2 predicts "positive"
    for all 24 cells. Its balanced accuracy is then 0.5 in every domain with both signs,
    and H2 is decided before any GPU run unless it is underpowered. Any θ\* below the
    smallest primary-cell fraction does the same. This follows from rulings 1, 3 and 7;
    07 records it for the user and does not re-decide.

    *Superseded 2026-11-09 (second checkpoint, §8 item 12):* the user replaced θ\* = 0
    with the per-domain median (Flag 29). The fact itself is kept in D13 for the record.
24. **D9 — the trigger is ruled, and the I.8 readout is report-only.** "Saturated" is
    `frac_unstable >= 0.99` on the unrounded mean, and "zero" is `unstable_count == 0.0`.
    The trigger fires iff all 24 cells are saturated or all 24 are zero. The zero branch
    is unreachable at D6; the saturation branch is reachable. The `_eq` fields never enter
    `trigger_fires` or any hypothesis.
25. **D1 — the upstream sorted count is report-only, on the anchor row.** It changes only
    the pairing, so it is not expected to equal upstream's 1,507 / 147,072. It uses the D5
    SVD's s² where upstream uses `eigvalsh(W_pᵀW_p)`; the two agree to rounding above the
    absolute 1e-12 floor.

    *Confirmed by the user 2026-11-09 (second checkpoint, §8 item 14):* report-only, not
    required to tie, filed on the three anchor-row cells (anchor × b1/b2/b3).
26. **D2 — C2 reads `lam_centred`, not `lam`.** This is ruled against
    experiment-design §5's literal "token-correlation" (centred, not standardized). The
    divisor is n. 03 §5.2's "literally the same spectrum μ saw" is corrected accordingly.
27. **D3/D13 — replicate seeding and the paired separation readout.** Each mask setting's
    replicate uses its own fresh `rng(12346)`. "Same ordering" is the replicate's value at
    the main stream's hi above its value at the main stream's lo. The noise scale is the
    SD of the paired per-draw differences. The readout applies only to the report-only
    mask grid.
28. **§7 supersedes parts of the Phase-1 plan.** These are Task 11's `predictor_side`
    signature (adds `gain`), Task 11's `degeneracy_report` fields, Task 13's CSV column
    list (four columns appended) and run outputs (`smoke_pair.json`), Task 14 Step 7's
    trigger reading, and Task 14's "create `results/gate-ledger.md`" (the ledger now
    exists; P0 appends to it). The plan file was not edited (outside this task's file
    list); dispatches for Tasks 11, 13 and 14 must point at 07 §7, D9 and D13.

    *Extended in fix round 1 (the controller's carry list; details in §7.1, Flag 31):*
    - Task 11: `DataSide` gains `lam_centred`, `a_all` and `gamma_data`;
      `data_side_from_sigma(sigma, …)` is replaced by `data_side_from_x(x, m_mean,
      m_outer)`, which receives X; new helper `centred_covariance(x)`; `PredSide` gains
      `p_tgt`, `overlap` and `spectral_radius_over_smax`; new `upstream_sorted_count(ds,
      ps)` and `h2_theta_star(summaries, domain_cells)` in `aggregate.py`.
    - Task 12: "Consumes: `DataSide.lam`" becomes `DataSide.lam_centred`;
      `c2_spectral_slope` keeps its signature and is called on `ds.lam_centred`.
    - Task 13: the CSV gains `theta_star_domain` and `h2_predicted_positive` (30 columns,
      six appended in all; 31 and seven after Flag 37 adds `c3_mst_slope`). JSON `null`
      is an empty field, and a bool is `true` / `false`. The writer computes θ\* after
      every summary and before writing any file.
    - Task 14: `prereg/preregistration.md` quotes the three θ\* values.
    - Phase 2 (02 §1.8): each G2 smoke run writes `runs/{run_id}/step0_mu.json` (Flag 32).
29. **D13 — θ\* = the per-domain median, `>=`, frozen at G1 (§8 item 12).** The user
    ruled the median. The executor pinned the details the ruling left open, so that
    Task 13 has nothing to guess:
    - the cell sets: 03 §1b.2 primaries × b1/b2/b3, 9 / 6 / 9;
    - each cell's value: the unrounded float64 mean, as the trigger reads it;
    - the even-count median: (x₃ + x₄)/2, via `np.median`;
    - the comparison: `>=`. With `>`, a median of 1.0 from saturated cells would predict
      no positive cell, the constant classifier again. This supersedes the first H2
      gloss's "exceeds θ\*" and the old `> θ*` in 04 §7.3; the second H2 gloss says so;
    - never recomputed at G3, after a swap or a dropped slot;
    - the fields `theta_star_domain` and `h2_predicted_positive`, null on anchor-domain
      rows.

    What H2 now tests is a within-domain median split, not the μ = 1 boundary.
30. **05 G3 — the degradation rule's executor pins (§8 item 13).** The user ruled the two
    steps and their order. Four readings were the executor's, stated so they can be
    challenged. *Status after the user's 2026-11-18 decisions (fix round 2), at the end
    of this flag.*
    - *"Total spend" is all-in* (reading R2): the matrix rows plus the LR sweeps and the
      fixed-horizon continuations. The other reading (R1, matrix rows only) would leave
      step 2 inert in every scenario of the 05 G3 table and gives L0-A at 176.9 h in (a),
      and L1-B at 161.3 h in (b) or 167.7 h in (c).
    - *The slot cost* is the sum of the projected GPU-h of every run the slot adds, with
      ties to the slug first in byte order.
    - *SC nests inside each level*: SC is subsampled before a tabular slot is dropped.
    - *"Cut LR-sweep breadth"* is 05 §5.3's existing 2-point grid {3e-4, 1e-3}, which
      drops the highest LR, for every cell and both arms.

    Under R2, SC-A no longer fits even at planning rates, and at Table 11's rates the
    study survives only at SC-C with 2 tabular slots. The 15–20 h sweep estimate is a
    planning number that the 05 G3 table holds fixed. 02 §4.2's horizon definition (25%
    of each arm's budget, every cell) may make it low at Table 11's tabular rates. The
    pilot replaces it.

    *Correction and status (fix round 2, 2026-11-18).*
    - *The correction.* "Total spend" was the controller brief's paraphrase, not the
      user's words ("projects over 180 h"). The all-in reading came from the checkpoint
      question, which had framed the overspend all-in, not from the ruling.
    - *All-in P ≤ 180 h (R2):* **superseded.** The user chose the two-threshold test:
      (i) matrix ≤ 180 h and (ii) all-in ≤ 240 h. It is neither R1 nor R2.
    - *SC nesting:* **user-approved.**
    - *Slot cost and byte-order tie-break:* **executor pin, accepted by the controller.**
    - *L2 grid {3e-4, 1e-3}:* reuses 05 §5.3, **user-approved.**
    - *New:* the TAB ID rule (05 G3; 03 §1b.2), an executor pin, now **user-confirmed at
      G1 (2026-11-18; gate-ledger Entry 5).**
    - Under the two tests, the planning-rate plan passes at L0-A. Table 11's rates give
      L1-B, and L2 is not reached in any of the three scenarios.

    *Pre-G1 docs sync (2026-11-18).* Two corrections to the round-2 write-in.
    - Item 13's supersession note now also covers the fourth bullet's "first
      combination with P ≤ 180 h".
    - "L2 stays live" now says that L2 is effectively unreachable. It can act only if the
      sweep is ≤ 25 h and the continuations are > ~35 h, and it saves ≤ 8.3 h.

    The rule itself is unchanged. Adjudication: `99-redteam-report.md` §6.4 line 45.
31. **§7.1 — the interfaces for the new fields (review finding I2).** Plan Task 11's
    `data_side_from_sigma(sigma, …)` could not produce `lam_centred`, which needs X, or
    the sorted count's inputs, which need all N clamped Σ₁₁ eigenvalues and Σ_X1's
    singular values. Plan Task 12 still consumed `DataSide.lam`. §7.1 pins:
    - `data_side_from_x(x, m_mean, m_outer)`;
    - `DataSide` with `lam_centred`, `a_all` and `gamma_data` added;
    - `PredSide` with `p_tgt`, `overlap` and `spectral_radius_over_smax` added;
    - `upstream_sorted_count(ds, ps)` and `h2_theta_star(summaries, domain_cells)`;
    - `c2_spectral_slope(ds.lam_centred)`.

    It supersedes the plan where they differ, and Flag 28 carries the list.
32. **D13 caveat 4 / 02 §1.8 — each smoke run's step-0 |U| (review finding M5).** The
    64 numpy draws classify a setting in distribution. The training run starts from one
    torch draw, so it logs its own step-0 |U| (`step0_mu.json`, read at G2). It is never
    re-seeded on that value, because choosing a seed after seeing its |U| would select
    on μ.
33. **The anchor's p_tgt is 0.428373, not ≈ 0.435 (pre-G1 docs sync; the Task 5
    review's derivation).** The ≈ 0.435 quoted throughout this document was the oracle's
    Monte-Carlo estimate, and it is high by about 1.4 SD.
    - *The exact value.* The multiblock collator draws one target-block size per batch:
      4×3 with probability 17/33 and 3×3 with probability 16/33. These probabilities
      were confirmed by enumerating all 2²⁴ float32 values of the uniform draw. Given
      the size, the exact expected union coverage of the target blocks is 0.393285 (3×3)
      and 0.461398 (4×3). So p_tgt = (16·0.393285 + 17·0.461398)/33 = **0.428373**.
    - *Why the oracle read 0.4353.* Its 10,240 samples are 40 batches, hence 40 size
      draws, and 25 of them were 4×3. The expectation is 20.6 and the SD 3.2, so that is
      +1.4 SD. All seven mask-grid settings use the same step seeds, so "0.4353–0.4365"
      is that one mix seen seven times.
    - *What P0 files.* D3's pinned `rng(12345)` stream draws 1,024 independent batches
      and gives 0.42589, about 1 SD from its own size mix. That realized value is what
      enters μ. Nothing in the pipeline uses 0.4353.
    - *What changes.* Only quoted numbers change, and every conclusion holds:
      - t_min ≥ 0.4255/0.166 = 2.56 > 1 (D13 item 4; the lowest pinned-stream p_tgt over
        the anchor and the seven mask settings is 0.425552, at 0.4; Flag 40);
      - t_eq,max ≥ 0.4255·10.13 ≈ 4.3 > 1 (D9);
      - the init-gain band edges R0 and R1 scale by 1.6–2.2%, so "within about 1% of a
        band edge" becomes "within about 2.5%";
      - the bracket is unaffected, because consecutive g² differ by ≥ 1.5625×.

      The oracle's own numbers (Appendix B, the mask-grid table) are kept and labelled
      as the oracle's. Appendix A.4's `P_TGT` constant is annotated with what it was and
      what the exact value is. 03 §1b.4's table is corrected the same way.
      Adjudication: `99-redteam-report.md` §6.5 line 12.

34. **D8, D15, §7 — `n_modes` and `n_excluded` are defined (pre-G1 docs batch 2; Task 11).**
    Plan Task 13 listed these two CSV columns, and 07 defined them nowhere. They are
    now pinned in D8, D15 and the §7 CSV row as counts of (k, ℓ) pairs, the unit of the
    unstable-mode count, and they are written into the cell JSON so that the CSV is a pure
    projection of the cell files.
    - `n_modes` = the mean over draws of n_valid_data · L_valid,i, which is the denominator
      of `frac_unstable`. It is a float because L_valid varies by draw.
    - `n_excluded` = N · d_fam − `n_modes`, so the two sum to N · d_fam.
    - *Why pairs and not modes of one factor.* The count they sit beside, `unstable_count`,
      is a count of pairs, and `frac_unstable` = count / `n_modes` must be recomputable from
      the CSV alone. The per-factor exclusions already have names (`n_excluded_data`,
      `n_excluded_pred`).
    - *Why the cell JSON gains the identity fields, C1, C2 and both hashes.* "A CSV that is
      a pure projection" needs every CSV column to exist in the cell file. D15's table now
      lists them in two new rows. Controller ruling, Task 11.
35. **D10, D11, §7 — `side_ablations(cells, grid_cells)`, the geometric mean's order, and
    what raises (Task 11).** Three executor readings, ruled by the controller.
    - *The signature.* The plan's one-argument form took `cells` only, and so could not
      tell the 24 grid cells from the anchor, an alternate or a smoke row. Passing
      `grid_cells` makes "the anchor is out of t̄ and r̄" a property of the call. A non-grid
      row takes its backbone's grid T_b, which is read from the grid cells after asserting
      their s arrays are bit-identical (D8).
    - *The order.* t̄ and r̄ are exp(mean(log v)) over the grid cells in sorted `cell_id`
      order, with (draw, mode) row-major order inside a cell. r̄ concatenates per grid cell,
      so each data side enters three times, once per backbone. D10's wording, "all non-excluded
      data modes of the 24 grid cells", could be read as 24 cells' modes (each dataset thrice)
      or 8 datasets' modes (once). They are value-equivalent. The per-cell form is the one built
      and filed, so a re-implementation must use it to match to the bit.
    - *What raises.* The geometric mean raises on any value that is ≤ 0 or non-finite, listed
      under D8's "degenerate inputs raise". This was added in Task 11's fix commit (`cc4a802`): an
      r_k = 0 (c_k = 0.0 exactly) would otherwise give log 0 = −∞, r̄ = 0, and C5 = 0 in every
      cell, silently.
36. **D9, §7 — `degeneracy_report(…, n_expected=24)` (Task 11).** The `n_expected` keyword
    exists so that Task 13's `--fixture` run, whose pool is the fixture's, can call the same
    function. The real run always uses 24. This mirrors the θ\* check, whose 9 / 6 / 9
    assertion is skipped only under `--fixture` (§7.1). Executor choice, controller-ruled;
    nothing about the frozen predictions depends on it.
37. **D15, §7 — the predictions CSV has 31 columns, and C3 files its slope (Task 12 fix
    round 1).** The seven columns appended to plan Task 13's 24 are
    `frac_unstable_eq, unstable_count_eq, mu_max_eq, pred_init_gain, theta_star_domain,
    h2_predicted_positive` (the six of Flag 28) and **`c3_mst_slope`**, last.
    - *Why a new column and not a changed one.* `c3_mst_id` keeps its position, so no
      existing column moves. It holds d = 1/(1 − m) when m < 1 and is empty otherwise. The
      Task 12 review showed that plain outliers give m ≥ 1 (04 §6.1 table G), so d is not
      always defined, and H5 needs a defined C3 value in every cell. H5 ranks C3 by m
      (04 §7.5). Flag 28's "30 columns, six appended" is superseded.
    - *Cell JSON.* D15 gains `c3_mst_slope`, `c3_mst_id` (nullable) and `c3_n_distinct`.
      `c3_n_distinct` is report-only, and it is not a CSV column.
    - *Nothing in μ changes.* C3 is a control computed on the medprobe rows, not an input
      of the unstable-mode count.
    Adjudication: `99-redteam-report.md` §6.5 lines 13, 14 and 23.
38. **D1, D2, D5, D6, D8, D11, D13, D15, §7, §7.1 — clean-room clarifications F1–F14
    (2026-11-18).**
    - *What was done.* An independent implementation of μ (the oracle) was written
      without reading the μ code (`src/jepa_mu/mu/`), its tests or its goldens. It was run
      on `tests/fixtures/mu_fixture` and compared field by field with
      `jepa_mu.mu.predict --fixture`, which was run as a black box. Every choice the
      documents left open was recorded as an ambiguity before any production code was
      read.
      - *What it read.*
        - 07 in full;
        - 01 §6, 03 §1b and §5, and 04 §6 (the control table, the C1/C2 notes and the
          P10 OLS row);
        - `configs/mu/pipeline.yaml`, `configs/backbones/*.yaml` and the fixture's files;
        - the public API and docstrings of `tokenizers.py`, `masks.py` and `recipes.py`.
      - *What it imported from production.* The oracle **imported**, rather than
        re-implemented:
        - from `tokenizers`: `spec_for`, `tokenize`, `flatten` and `coord_token_index`;
        - from `masks`: `MASK_SPECS`, `mu_draws` and `keep_moments`;
        - from `recipes`: `load_recipe`.

        So the tokenized x, the mask draws and their moments, and the backbone recipes
        are production's own, and **this review did not check them independently**.
        - `tokenizers` and `masks` have since had their own clean-room checks.
          - The tokenizers check matches
            (`docs/audits/cleanroom-tokenizers-2026-11-18.md`).
          - The masks check is faithful (`docs/audits/cleanroom-masks-2026-11-18.md`).
            It shows that the mask moments and p_tgt the fixture feeds into μ come from
            the hashed `masks.py` stream, not from 07's text (Flag 40).
        - `recipes` has **no** clean-room check. It is a 192-line loader of the frozen
          backbone YAMLs. It is covered instead by `tests/models/test_models.py`, which
          checks the recipe values against 01's spec, and by `test_init_parity_with_torch`
          in `tests/mu/test_core.py`, which checks the D6 draws it parametrizes.
      - *Choices steered by docstrings.* Two of the oracle's choices came from docstrings
        it was allowed to read, not from 07, so agreement on them is weaker evidence that
        07 suffices.
        - A2: the subsample hash came from the `tokenizers.py` docstring, which says that
          `flatten`'s output is the x "that the subsample hash reads". The moments hash was
          a guess that happened to match.
        - A4: the pooled p_tgt came from the `masks.mu_draws` docstring.
    - *What it found.*
      - **Production matched the independent implementation on all 49,469 cell values** of
        the 30 fixture cells at `%.12g`, with 0 mismatches. `degeneracy_report.json` (64
        values), `smoke_pair.json` (113) and the 30 × 31 CSV also match.
      - Compared in process, before rounding, 34,640 of the 34,670 cell floats are bit
        identical. The other 30 are the report-only `overlap_median`, at most 9.2e-16 apart
        (A12 below).
      - `aggregate.unstable_count`, which wraps the `_n_above` counter that
        `cell_summary` uses, agreed with the materialized brute force on 900
        adversarial cases at the rounding boundary. A naive `t > thresh / r` test fails 819
        of them, so the probe really reaches the boundary.
      - No defect in production. But 07 left **18 choices open (A1–A18)**. The independent
        implementation happened to choose as production did on every one the fixture could
        see, and a reader of 07 could not have known which choice was right.
    - *What the fixture does not exercise* (report §1.4). The agreement says nothing about
      these paths:
      - no pair within 1e-6 of the threshold, so `_eps_lo` = `_eps_hi` in every cell, and
        D1's boundary semantics are covered only by the 900-case counter probe and the
        unit tests;
      - no c_k < 0;
      - no multiblock mask, so no p_tgt that varies from draw to draw;
      - no mixed smoke setting and no escalation;
      - data-side exclusion only at exact zeros (the 8 empty one-hot slots of the
        fixture's tabular row), with no a_k near the 1e-12 relative floor;
      - no audio rows on the fixture, and its θ\* medians are over 6 cells (ts, even) and
        3 cells (tab, odd). It never takes a median over 9 cells, which the real pool's ts
        and tab domains use (the real audio domain has 6);
      - 8 init draws, not 64.

      The extended fixture (Task 13) is being built. It adds a boundary pair, c_k < 0, a
      multiblock row, a mixed smoke setting and a 9-cell audio domain. It does not add a
      near-floor a_k or 64 draws. **The re-run of the oracle against production on it is
      pending.**
    - *What changed.* F1–F14 write production's behaviour into 07, citing the function
      that implements each one, so the paper has a single source. **No code changes, and no
      value filed at G1 changes.** These fixes close the 18 ambiguities.
      - **F1** (D1, §7 "Evaluation order" row, §7.1 step 3). D1 pinned only the
        comparison, so its "bit for bit across implementations" did not follow. Computing
        M with the other association already moves r by 6.9e-15.
      - **F2** (D15, §7 CSV pin 4). The two gate-1 hash columns named no bytes, and every
        plausible alternative gives a different digest.
      - **F3** (D2). The subsample's draw algorithm and μ's read path were unstated. They
        are now `splits.subset` (checked: it reproduces the fixture's three index files)
        and `jepa_mu.mu.reader`.
      - **F4** (D5, §7). "The mean of |target set| / T", read literally, is one ulp below
        the pooled value production files on crop.
      - **F5** (D13). A literal √64 is wrong under a fixture's 8 draws: `se_diff` would be
        off by 0.65 relative.
      - **F6** (D13). The replicate's p_tgt was unstated. It is the replicate stream's own.
      - **F7** (D11). T_b had no evaluation-order pin, unlike t̄ and r̄ (D10), and its
        alternatives differ in the last bits.
      - **F8** (D15). "Per backbone, repeated in its cells" did not describe the build,
        which reads each cell's own g-scaled `PredSide`.
      - **F9** (§7.1). Whether a fixture may omit a domain from θ\* was unstated.
      - **F10** (D15, D13, §7). `dataset`, `lo` and `hi` could each be read as the pool
        slug, the data slug, the key or the context ratio.
      - **F11** (§7.1). C1's n_train source and C2's log function and sums were unstated in
        07 and 04. 04 §6 now mirrors the new §7.1 paragraph (04 Flag 14, commit
        `d3f98e8`).
      - **F12** (D6). A fixture's `n_init_draws` override was not tied to the 64-draw
        stream. It is a prefix of it.
      - **F13** (D13). When both escalation reasons apply, which one is filed was unstated.
      - **F14** (D8, D15). How `n_excluded` is computed. It is the same value bit for bit as
        the definition whenever n_draws is a power of two.

      | Ambiguity | Closed by |
      |---|---|
      | A1 evaluation orders (Σ, M, x̄, W_p, threads) | F1 |
      | A2 the bytes behind the two hash columns | F2 |
      | A3 the subsample's draw algorithm and read path | F3 |
      | A4 p_tgt pooled or per-draw | F4 |
      | A5 √64 or √n_draws in SE_d | F5 |
      | A6 the replicate's p_tgt | F6 |
      | A7 T_b's evaluation order | F7 |
      | A8 non-normality on the init-gain rows | F8 |
      | A9 a domain with no primary cell | F9 |
      | A10 what `dataset` holds | F10 |
      | A11 what `lo` / `hi` hold | F10 |
      | A12 the overlap dot product's order | F1 |
      | A13 the mean algorithm (x̄, D8 means) | F1 |
      | A14 the per-draw fraction's order | F1 |
      | A15 C2's log base and function | F11 |
      | A16 C1's n_train source | F11 |
      | A17 a draw-count override as a prefix | F12 |
      | A18 which escalation reason wins | F13 |
      | (an observation, not an ambiguity) `n_excluded` as filed | F14 |

    - *Left open.* None of A1–A18, the ambiguities this review found.
      - That is not a claim that 07 has no other open choice. The review saw only what the
        fixture exercises and what the oracle did not import (above).
      - A3 closes in full because prep's draw was read and checked, not inferred.
      - One limit remains, and it is not an ambiguity. F1 makes two implementations agree
        bit for bit on the locked stack. A different numpy, scipy or OpenBLAS build can
        still change last bits, and that is the determinism contract's scope (01 §6.6), not
        something 07 can pin.
    - *Also in this pass* (not from the clean-room review).
      - The reader path. A grep of 07 for `registry`, `load_arrays` and `load_split` found
        no text naming the registry as μ's read path. D2 now states the frozen, train-only
        `jepa_mu.mu.reader` (commit `71d63f4`).
      - Two wording fixes: D13's H2 fields name columns 29–31, and Flag 28's Task 13 bullet
        is reflowed.
      - The TAB ID rule (§8 item 13, Flag 30) is now user-confirmed at G1 (2026-11-18;
        gate-ledger Entry 5).
    Adjudication: `99-redteam-report.md` §6.5 line 27. The clean-room report, with the
    readings, the measurements and the exact wording of each fix, is
    `docs/audits/cleanroom-mu-estimator-2026-11-18.md`.
39. **D2 — the tokenizer output contract (2026-11-18).** D2 now states what
    `tokenizers.flatten` and `tokenizers.coord_token_index` return. This is fix 5 of the
    tokenizer clean-room review, `docs/audits/cleanroom-tokenizers-2026-11-18.md` §4, and it
    is documentation only. The review's other fixes are in 01 Flag 26 and 03 Flag 39.
    Adjudication: `99-redteam-report.md` §6.5 line 29.
40. **D13, D9, §7, Flag 33 — clean-room mask clarifications (2026-11-18).**
    - *What was done.* An independent implementation of `masks.py` was written from the
      specs. Those were 01 §3; 03 §1b and the mask rows of §3.1–§3.4; 07 D3, D5, D13, §2.3,
      §6.3 and the §7 mask rows; and 99's mask lines. In its blind phase it called
      production only through the public API (`MASK_SPECS`, `sample`, `mu_draws`,
      `keep_moments`, …) and read no production docstring or source. It was compared with
      production under `default_rng(12345)` × 1,024 μ-mode draws.
    - *What it found.* The implementation is **faithful, with no defect**.
      - 32 of the 37 `MASK_SPECS` rows are bit-exact, covering every ts_span, spec_block
        and multiblock row.
      - The 5 tabular rows are bit-exact once the oracle uses `rng.permutation(F)[:k]`.
      - 321 distributional tests and 459 invariant checks found nothing.
      - 19 ambiguities, 8 of which leave the exact random stream open.
    - *What changed in 07* (the report's §7 fixes 12–17):
      - D13 rule 1: float64 `rng.random()` size uniforms (A5).
      - D13 rule 2: top drawn before left by `integers(0, 8 − h)`; a one-value range
        consumes no state; targets accepted on the first draw (A6).
      - The μ-mode paragraph: the call order on the single stream; `sample(n)` in
        training; matching upstream is distributional, but our own stream is pinned
        (A7, A10, A16).
      - The D13 table's crop-range header gives the 10,240-batch ranges (A17).
      - t_min: 0.4255/0.166 = 2.56, here in D13 item 4 and in Flag 33 (A18).
      - A new §7 row for the `masks.py` API (A10–A12).
      - Beyond the report's list, two more uses of the same 0.426 quote are corrected:
        - D9 and Flag 33's t_eq bound becomes 0.4255·10.13 ≈ 4.3.
        - D9 no longer calls the anchor's p_tgt the pool's smallest. That is the 0.4
          setting's 0.425552.
      - Every conclusion holds.
      - The 0.428373 expectation holds under float32 and float64 u alike (A19; the note is
        in 99).
    - **What can be re-implemented, and what cannot.**
      - The mask **distribution** can be re-implemented from the spec alone, and the
        oracle shows it.
      - The **pinned values** cannot: the 1,024-draw ρ and P, `mask_moments_sha256`, and
        pinned p_tgt such as 0.42589 and 0.425552. Reproducing them needs the hashed
        `masks.py` under the `uv.lock` numpy (2.3.5, PCG64), because the stream depends
        on numpy's internal algorithms.
      - So the §7 evaluation-order row, D1's bit-exactness note and Flag 38 now say that
        bit-exact μ across implementations assumes the same mask moments. 01 §6.6's
        hostile re-run is a re-*run* of the hashed code, so it is unaffected.
    - The report: `docs/audits/cleanroom-masks-2026-11-18.md` (§4 ambiguities, §6 the
      stream, §7 fixes). The fixes outside 07 are 01 Flag 27 and 03 Flag 40.
    Adjudication: `99-redteam-report.md` §6.5 line 31.
41. **D4 — the data-side expectation, after P0 (2026-11-30, paper-drafts review).** D4's
    "Why" said the shared basis "*is* nearly true" on the data side. The decoupling
    residuals filed at P0 (`prereg/predictions-v1.csv`, `decoupling_residual`) are
    0.161–0.475 on seven of the nine datasets the grid and the anchor use, and are small
    (0.031, 0.043) only on Jannis and Helena.
    - *What changed.* D4 now has a dated post-P0 bullet with the filed values. The "Note"
      on D4 and D5 now calls the data-side mismatch "partial" instead of "small".
    - *What did not change.* The rule, the code and every filed number stay as they are.
      D4 is frozen at G1 (prereg §4.1), which pins the rule and files δ_dec with no
      threshold. The rule rests on the pairing argument, which holds for an approximate
      basis too. The expectation was a reason given for the rule, not part of it.
    - *Disclosure.* The paper's threat C6 already reports the values. Methods §4.2.2
      attributes "nearly" to the specification.

    Adjudication: `99-redteam-report.md`, "Adjudications 2026-11-30 (paper-drafts review)",
    ADJ-3.
42. **D9 — the I.8 readout is report-only *and* an exploratory secondary (2026-11-30,
    paper-drafts review).** This document labelled the readout "report-only" (the 2026-11-09
    ruling) in its symbol table, the §3 diagram, D8, D9, D15, §5.2, §8, Appendix A and
    Flag 24. The user's P0 decision (2026-11-18; prereg §10.6, §16.3 and §15 row C2), amendment
    1's reading RD-B8 and 04 §7.5 also analyse `frac_unstable_eq` as an exploratory
    secondary, with a Spearman with d and a bootstrap CI.
    - *The two agree on what matters.* Neither lets the readout enter `trigger_fires`, the
      smoke pair, θ\* or any H1–H5 verdict. The later decision added a reported statistic,
      with no threshold.
    - *What changed.* The symbol-table row and D9's heading now give both statuses. D9 has a
      *Status* bullet that says how to read the remaining "report-only" labels.
    - *What did not change.* No label elsewhere was rewritten, because each one records the
      2026-11-09 filing. No code or number changes either. `analysis.robustness.frac_eq`
      already implements RD-B8, and the trigger reads `frac_unstable`, not the `_eq`
      fields.
    - *The prereg.* Prereg §13 has the same split: its I.8 paragraph says "report-only",
      and its closing paragraph records the user's decision. It stays as filed.

    Adjudication: `99-redteam-report.md`, "Adjudications 2026-11-30 (paper-drafts review)",
    ADJ-4.
