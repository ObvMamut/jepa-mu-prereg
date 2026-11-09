# 07 — μ Estimator Spec: Reconciling the Paper, the Upstream Code, and Our Pins

**Status:** binding definition of the μ pre-flight gauge for gate 1 (P0). Written
2026-11-09 (Phase 1, Task 2). It supersedes the estimator text of `01-model.md` §6.3 and the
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
| s_ℓ | singular values of W_p (descending) — predictor mode ℓ |
| p_tgt | M̄₂ = E[target fraction] (D5) |
| t_ℓ | p_tgt / s_ℓ — the predictor factor, or "alignment ratio" (Eq. 7, R5) |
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
> multiplication with a random binary feature mask m₁ … M₂ = diag(m₂), with
> m₂ⁱ ~ Bernoulli(p_tgt)."

> **Eq. 2** — Ẇ = −W_pᵀW_p W Σ₁₁ + W_pᵀ M̄₂ W_a Σ_X1, Ẇ_a = β(W − W_a), "where
> Σ₁₁ = E[x₁x₁ᵀ] and Σ_X1 = E[xx₁ᵀ] are data covariance matrices. For the stability
> analysis W_p is taken as given."

*What this means.* The data enter only through two **uncentred** second moments: the
context view against itself (Σ₁₁) and the full input against the context view (Σ_X1).
The predictor enters only through W_pᵀW_p (decay) and W_pᵀM̄₂ (drive). β is the EMA
speed. This is the whole reason μ can be computed before training: none of these objects
needs a gradient.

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

*What this means.* |U| is the number of unstable eigenvalues of the Jacobian, so it is
the theory-native "unstable-mode count", the primary statistic in the binding research
question. r_tight is a different, coarser statistic: the rank budget.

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

### 1.7 The two mechanisms we lean on (§5)

> **Eq. 9** — "μ(α) = γ(α)/σ(α) ∝ α/α² = 1/α … To guarantee the supercritical regime
> (μ ≫ 1), one must initialize the predictor with a sufficiently small variance."

> **Mechanism 3** — "β multiplies the constant term without changing its sign, so for a
> real drive spectrum it cannot decide whether a mode escapes; it acts as a timescale
> separator."

### 1.8 At initialisation versus after equilibration (§3.3, §6.2/§7, F.6.3, I.8, K)

> Lemma 3.4: "Quasi-staticity of the predictor near the collapsed set is therefore a
> consequence of the initialisation scale rather than of a learning-rate choice."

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

`mask_density` is the **realized** target fraction:
`mask_density = target_mask.mean().item()` (`tabular/experiment_1.py:220`). This form is
neither Eq. 7, nor Eq. 31, nor Eq. 51. The r̃_tight values behind Table 2 ship only as the
CSV column `tjepa/rc_r_tight_abs`; the code that produced them is not in the release.

### 2.3 The anchor mask: `image/src/masks/multiblock.py::MaskCollator`

These are the semantics D13 replicates, quirks included, because the paper's CIFAR runs
trained on exactly this distribution.

- **Block sizes are per batch.** One target size and one context size are drawn per
  batch, from a generator seeded by the step counter (lines 45–48, 116–124). The same
  uniform draw `_rand` sets both scale and aspect ratio (lines 55–62). The sizes are
  `h = int(round(sqrt(max_keep * aspect)))`, with `max_keep = int(H*W*scale)`, capped by
  `while h >= self.height: h -= 1` (lines 59–66).
- **Positions are per sample.** They come from the global torch RNG as
  `top = torch.randint(0, self.height - h, (1,))` (lines 86–87). The upper bound is
  exclusive, so **the last row and last column are never covered** by any block at 8×8.
- **The context is the enc block minus the union of the 4 target blocks**
  (`allow_overlap: false`). A block is accepted only if **more than** `min_keep` tokens
  survive (`valid_mask = len(mask) > self.min_keep`, line 95), i.e. at least 5. After
  every 20 consecutive failures, one more target region is dropped from the constraint
  (lines 76–101).
- **Every context mask in a batch is cropped to the batch minimum** with
  `cm[:min_keep_enc]` (line 156), which keeps the lowest raster indices.

**Measured upstream behaviour at 8×8 (oracle, Appendix B):**

- the enc block is **always 7×7** at both enc scales;
- target blocks are 3×3 or 4×3;
- realized context fraction: **0.18** at batch 128, **0.17** at batch 256;
- realized target-union fraction: **0.43**;
- 15 of 64 tokens are never context and never target;
- 0 relaxations occurred in 10,240 draws.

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
        M["masks.py, 1,024 draws<br/>rng(12345) (D3, D13)"] --> MM["ρ = E[m₁], P = E[m₁m₁ᵀ]<br/>p_tgt = E[target fraction]"]
        S --> S11["Σ₁₁ = Σ ⊙ P<br/>Σ_X1 = Σ · diag(ρ)"]
        MM --> S11
        S11 --> EIG["eigh(Σ₁₁) → a_k, v_k<br/>c_k = v_kᵀ Σ_X1 v_k (D4)<br/>exclude a_k ≤ 1e-12·a_max (D7)"]
        EIG --> R["r_k = |c_k| / a_k"]
    end
    subgraph PRED["Predictor side (per backbone; data-free)"]
        I["64 init draws, rng(0)<br/>W_in, W_out ~ N(0, 0.02²) (D6)"] --> WP["W_p = W_out · W_in"]
        WP --> SV["SVD → s_ℓ<br/>exclude s_ℓ ≤ 1e-12·s_max (D7)"]
        SV --> T["t_ℓ = p_tgt / s_ℓ (D5, R5)"]
    end
    R --> MU["μ_kℓ = r_k · t_ℓ (D1)<br/>count the unstable pairs per draw"]
    T --> MU
    MM -. p_tgt .-> T
    MU --> AGG["mean / SD / min / max over 64 draws (D8)<br/>secondaries, ablations C4/C5 (D10), H3b scalar (D11)"]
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
  - μ_kℓ = r_k · t_ℓ, with r_k = |c_k|/a_k (D4) and t_ℓ = |q_ℓ|/p_ℓ = p_tgt/s_ℓ (D5).
  - Pairs are formed by **eigenvector pairing**: data mode k with predictor mode ℓ, for
    every combination of non-excluded k and ℓ.
  - U = {(k, ℓ) : μ_kℓ > 1}, with **strict** inequality.
  - `unstable_count` = |U|, the primary statistic (aggregated over draws by D8).
  - Pre-listed secondaries are reported and never promoted: `mu_max` = max μ_kℓ;
    `frac_unstable` = |U| / (number of non-excluded pairs);
    `r_tight_tilde` = min(|π_ℓU|, |π_kU|, d_fam, N) (Eq. 52).
  - The threshold audit (01 §6.4) counts at 1 − 1e-6 and 1 + 1e-6.
  - The count is computed with sort + searchsorted, never by materializing r ⊗ t.
- **Why.**
  - This is the form the paper validated against rank (Eq. 51, Table 2/7). A.4 names it
    as the form the rank theory uses.
  - |U| is exactly the number of unstable Jacobian eigenvalues (Lemma 3.4), i.e. the
    binding question's "#{i : μᵢ > 1}". Table 7 calls it r̃_loose and reports
    ρ = +0.77 / +0.90 / +0.57.
  - log μ_kℓ = log r_k + log t_ℓ is additive. H3's factorization test and the C4/C5
    ablations (D10) need that additivity.
- **Mirrors.** Eq. 7 (structure), Eq. 51 (absolute values), Eq. 52 (secondary), and
  Lemma 3.4 (why |U| is the count).
- **Deviation.** Upstream sorts the product lists independently (`mu_utils.py:199–200`).
  That is **neither** Eq. 31, which sorts the *factor* spectra, **nor** Eq. 51. A.4 says
  sorting "can miscount the unstable directions".
  - The plan's D1 made the sorted form a pre-listed secondary *only if* Eq. 31 was the
    validated form. It is not, so the sorted count is **not** a secondary. Upstream's
    pairing is recorded as deviation V1 (§5), and its size is measured on the oracle
    fixture: upstream sorted count 0 against our paired count 18 on F1 (Appendix B).
  - r_tight_tilde is added as a secondary because it is the paper's headline validated
    statistic. Appendix A shows it is pinned at min(N, L_valid) at init in every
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
  - `DataSide.lam` holds the eigenvalues of Σ in descending order. They feed the H5
    spectral-slope baseline (01 §6.5).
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
  - TS, audio and tabular: context = ¬target (01 §3.2).
  - Anchor: context = the multiblock context under D13 batch semantics. The 1,024 masks
    are 4 consecutive batches of 256 from the same generator.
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
  - P carries Monte-Carlo error of about √(p(1−p)/1024) ≈ 0.016 per entry. It is
    deterministic given the pinned seed.
  - Flag 4.

### D4 — Data factor

- **Rule.**
  - (a, V) = `eigh`((Σ₁₁ + Σ₁₁ᵀ)/2), sorted descending.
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
  - Singular values of Σ_X1 (Eq. 31) would lose the pairing, as A.4's own counterexample
    shows.
  - The absolute value follows Eq. 51. Under structured masks Σ_X1 is non-symmetric, so a
    Rayleigh quotient could in principle turn negative, and `n_negative_c` makes that
    visible instead of silent.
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
    input projection weight and W_out ∈ ℝ^{d_pred→d_fam} its output projection weight.
  - **Excluded:** biases, the transformer blocks between the two maps, the mask query, and
    the positional embeddings.
  - s_ℓ are the singular values of W_p, descending; the first d_pred can be non-zero. From
    them, p_ℓ = s_ℓ², q_ℓ = p_tgt·s_ℓ, and t_ℓ = |q_ℓ|/p_ℓ = p_tgt/s_ℓ.
  - **p_tgt** = the mean, over the same 1,024 D3 mask draws, of |target set| / T:
    - TS: M/T exactly (0.5 when T is even).
    - Audio: 0.5 exactly.
    - Tabular: round(0.5·F)/F, which is 14/27 for a 27-feature dataset.
    - Anchor: the realized target-union fraction, ≈ 0.43 (Appendix B).
- **Why.**
  - Upstream does exactly this: `W_p = W_proj @ W_embed` (`mu_utils.py:176`). K.1
    describes it: "the estimator of Section 5 reads the predictor's two linear maps".
  - It is also the only part of a nonlinear transformer predictor that exists in the
    linear model.
  - p_tgt is Eq. 1's M̄₂ = E[M₂], the expected target fraction. For ¬target contexts
    (TS, audio, tabular), it coincides with upstream's convention 1 − context_ratio
    (`mu_utils.py:185`). It also matches upstream's *tabular* code, which uses the
    realized `target_mask.mean()` (`experiment_1.py:220`).
- **R5 — eigenvalues or singular values?** We use **singular values.** Five reasons:
  1. Eq. 7 asks for eigenvalues p_ℓ of P = W_pᵀW_p and q_ℓ of Q = W_pᵀM̄₂ = p_tgt·W_pᵀ.
     P is symmetric PSD, so its eigenvalues are s_ℓ² in any case.
  2. Q's eigenvalues are p_tgt times the eigenvalues of W_pᵀ. For a Gaussian-initialized
     W_p, which is non-normal almost surely, those are **complex**. A.4 makes the same
     point with its scaled rotation, q_ℓ = p_tgt·s·e^{±iθ}. Eq. 7 is then undefined
     without a further rule.
  3. Eq. 51 takes |q_ℓ|. With M̄₂ = p_tgt·I, the singular values of Q are p_tgt·s_ℓ, and
     they share **one ordering** with p_ℓ = s_ℓ². So on the predictor side, pairing and
     sorting coincide, and A.4's mis-pairing cannot occur there.
  4. Upstream computes `eig_WpT_M2 = target_ratio * sqrt(eig_WpTWp)` (`mu_utils.py:192`),
     which is identically p_tgt·s_ℓ.
  5. Eq. 31 also uses σ^(ℓ)(W_pᵀM̄₂).

  Eqs. 31 and 51, and upstream, therefore all agree on q_ℓ = p_tgt·s_ℓ. Only literal Eq. 7
  disagrees, and it is ill-posed for non-normal W_p.
- **When Assumption 3.2 fails.** On the predictor side, it fails generically at init,
  because W_p is non-normal, so P and Q do not commute. We do not test it per cell; we use
  the singular-value form *because* it needs no such test. Proposition C.4 / C.7 give
  μ_kℓ ≤ μ̃_kℓ, so our count is the paper's real-valued upper-bound form. On the data side
  the failure is measured: the residual δ_dec and `n_negative_c` (D4) are filed per cell.
  The count is still computed with the paired form. The A.5 certificates are not computed;
  they are out of scope. Flag 6.
- **Deviation V5.** For the anchor, upstream sets target_ratio = 1 − 0.85 = 0.15, while
  we use the realized ≈ 0.43. This departs from the plan's D5 default ("for the anchor,
  take it from the upstream config's convention"). Reason: under multiblock, context and
  target are not complements, so 1 − context_ratio is not E[M₂]. Mixing upstream's 0.15
  with our realized context moments (D3) would also be internally inconsistent.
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
  - In `PredSide.t` they are NaN.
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

### D8 — Ensemble

- **Rule.**
  - For each cell, compute count_i = |U_i| for each of the 64 predictor draws i, using
    the cell's data side and t_i = p_tgt/s_i.
  - `unstable_count` = the mean of count_i (a float).
  - Also report `unstable_count_sd` (population SD, ddof = 0), `_min` and `_max`, and the
    64 per-draw counts.
  - The 64 s-draws per backbone are shared by every cell of that backbone. Only p_tgt
    changes t.
- **Why.** The count is a property of the init *distribution*, not of one seed (01 §6.3).
  The mean of counts is pinned explicitly because it is not the same as the count at the
  mean t.
- **Mirrors.** 01 §6.3 ("ensemble of 64 init draws … use the ensemble mean").
- **Deviation V7.** Upstream evaluates the single initialized model of the run.

### D9 — At initialisation versus after equilibration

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
     - Appendix A shows our count is saturated for λᵢ ∝ i^-0.5, near-saturated
       (≥ 0.76) for i^-1, and well inside (0.06–0.99) for i^-2.
  3. **The paper's equilibrium predictor scale is O(1)** (I.8: λ_max(W_pᵀW_p) ≈ 0.8–1.1).
     That is about 12× (B3) to 65× (B2) our init s_max², so a post-equilibration μ would
     be far less saturated.

  The spec-faithful alternative would evaluate the predictor factor at the theory's own
  equilibrium scale. It is **not adopted**, because Step 5 did not find degeneracy for
  every plausible spectrum (Appendix A, verdict). It is the documented escalation path
  if the gate-1 `degeneracy_report` fires on the real grid, and adopting it would be a
  pre-freeze amendment that touches D9. Flag 8.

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
    construction (|c|, p_tgt·s, Eq. 51). β enters only Eq. 30, the complex-drive case,
    which our form never produces.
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
  Flag 10.

### D13 — Anchor mask and the smoke-pair rule

**Anchor mask (Task 5 implements in `masks.py`).**

- **Rule.** `masks.py` re-implements, from §2.3's description and *not* by copying
  (D14), the upstream `MaskCollator` semantics with these constants:

  | Constant | Value |
  |---|---|
  | input | 32×32, patch 4 (8×8 grid) |
  | enc mask scale | **(0.8, 0.9)** |
  | pred mask scale | (0.15, 0.2) |
  | aspect | (0.75, 1.5) |
  | nenc / npred | 1 / 4 |
  | min_keep | 4 |
  | allow_overlap | false |
  | batch | 256 (our training batch, 02 §1.2) |

  The behaviour must match the upstream semantics exactly:
  1. One target size and one context size per batch, both drawn from one uniform `_rand`
     that sets scale and aspect, with `int(round(…))` sizing and the `while h >= H`
     guard.
  2. Per-sample top-left drawn uniformly on {0, …, H − h − 1} (the exclusive upper bound).
  3. Context = enc block minus the target union, accepted only if it has > `min_keep`
     tokens (≥ 5). After every 20 consecutive failures, one more target region is
     dropped from the constraint.
  4. Every context in the batch cropped to the batch minimum, keeping the lowest raster
     indices.

  All randomness comes from the explicit `rng(12345)` stream in μ mode and from the run
  RNG in training. Matching is distributional, not stream-identical.
- **Why.**
  - The anchor's job is to look like the theory's home turf (01 §3.2). The paper's CIFAR
    runs used DvD's own collator, so that is the home turf, rather than EB-JEPA's
    constants as 01 previously said.
  - The quirks are part of that distribution. The batch crop alone moves the realized
    context from the nominal 0.85 to 0.17.
  - Enc scale (0.8, 0.9) is what the runs used (`run.sh:35`), against the shipped yaml's
    (0.85, 1.0). At 8×8 the two give **identical** distributions: the enc block is always
    7×7, as the oracle shows for both.
  - Batch 256 rather than upstream's 128 follows our own training batch. It changes the
    realized context from 0.18 to 0.17, because the crop takes the minimum over more
    samples (Appendix B).
- **Mirrors.** `multiblock.py` lines 45–66, 76–101, 116–156; `run.sh:35`;
  `train.py:742–745`.
- **Deviations.** The enc scale departs from the plan's default (0.85, 1.0). This has no
  effect at 8×8 and is Flag 11. The batch of 256 is V8.

**Smoke-pair rule (fills the gap in 02/05; Task 13 computes it at P0).**

- **Pre-listed grid** for CIFAR-100 B1, varying the mask-ratio knob only (experiment-design
  §6 row 2). There are 7 settings of `enc_mask_scale`:

  | upstream context_ratio | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.85 |
  |---|---|---|---|---|---|---|---|
  | enc_mask_scale | (0.15, 0.25) | (0.25, 0.35) | (0.35, 0.45) | (0.45, 0.55) | (0.55, 0.65) | (0.65, 0.75) | (0.8, 0.9) = anchor |

  All other anchor constants are as above. This mirrors the paper's p_m1 axis
  (Fig. 3: {0.2, …, 0.7}) plus its image operating point 0.85 (B.2). Every setting gets
  its full μ record filed at P0.
- **Selection** uses the filed `unstable_count`, which is deterministic:
  - **Case 1.** If the grid contains at least one setting with `unstable_count_max` = 0
    (|U| = 0 in all 64 draws) and at least one with `unstable_count_min` > 0:
    - `-mulo` = the |U| = 0 setting with the largest context ratio;
    - `-muhi` = the |U| > 0 setting with the smallest context ratio.

    That is the plan's "closest to the boundary on each side".
  - **Case 2, the expected case (Appendix A).** Otherwise:
    - `-mulo` = argmin `unstable_count`;
    - `-muhi` = argmax `unstable_count`;
    - ties go to the smaller context ratio for `-mulo` and the larger for `-muhi`.

  Why Case 2 is expected:
  - For any mask ratio, the top data mode has r₁ ≳ 1. For Bernoulli masks with unit
    diagonal, r_k = λ_k/(pλ_k + 1 − p) ≥ 1 whenever λ_k ≥ mean λ = 1.
  - At D6, t_min > 1.
  - So |U| ≥ L_valid > 0 for *every* setting. The mask-ratio knob alone cannot reach
    |U| = 0 at the pinned init.
- **G2 reading.**
  - Case 1: as 05 states it — `-muhi` shows rank growth and `-mulo` shows collapse-side
    behaviour.
  - Case 2: the expectation becomes **ordinal**: the realized early-rank slope (04 §5) of
    `-muhi` must exceed that of `-mulo`. "Collapse-side" is read relative to `-muhi`.
- **θ\* calibration rule (04 §7.3), stated against these settings.**
  - Case 1: θ\* = 0. "Any unstable mode" is the theory's own boundary, and it classifies
    both the home-regime boundary and the smoke pair.
  - Case 2: the two constraints cannot both hold, because the theory's boundary sits at
    |U| = 0, which no setting reaches. If G2 passes, θ\* = the geometric mean of the two
    filed counts, √(count(−mulo)·count(−muhi)).
  - In both cases the numeric value is instantiated at gate 3 and never revised, per 04's
    two-stage freeze.
- **Flags.**
  - Case 2 changes 05's G2 wording and makes θ\* a CIFAR-unit count. Its transfer to
    cells with different N and L is unresolved, and it is a user-checkpoint item. Flag 12.
  - The only lever that does reach |U| = 0 is predictor scale (Eq. 9). Using it would
    contradict experiment-design's "mask-ratio knob" and touch D6, so it is listed as an
    option for the user, not adopted. Flag 13.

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

- **Rule.** Each cell's canonical JSON stores:
  - `r_modes`: r_k for non-excluded k, in descending-a order;
  - `t_modes_per_draw`: a 64 × L array of t_ℓ, NaN where excluded;
  - `p_tgt`;
  - the D1/D8 scalars: `unstable_count`, `_sd`, `_min`, `_max`, `_eps_lo`, `_eps_hi`,
    `mu_max`, `frac_unstable`, `r_tight_tilde`;
  - `counts_per_draw`;
  - `n_excluded_data`, `n_excluded_pred`, `n_negative_c`, `decoupling_residual`;
  - the D10/D11 values.

  μ = r ⊗ t is recomputable exactly from the stored fields.
- **Why.** 01 §6.4's "full sorted list of μᵢ" would be up to 3,072 × 256 = 786k values ×
  64 draws per cell (about 50 M floats), and it would *discard* the factor structure H3
  tests. The two factors are smaller and strictly more informative.
- **Deviation.** Replaces 01 §6.4 `mu_modes`. Flag 15.

---

## 5. Deviation register

### 5.1 Against upstream `compute_mu_at_init` (`image/src/mu_utils.py` @ `3176215b2d16`)

| # | Upstream (line) | Ours | Why | Vanishes on the oracle fixture? |
|---|---|---|---|---|
| V1 | γ and σ product lists sorted independently, then divided (199–200) | eigenvector pairing, μ_kℓ = r_k·t_ℓ (D1) | Eq. 51 / Table 2; A.4 says sorting miscounts | only when t is constant (F2); F1 shows 0 vs 18 |
| V2 | embedded + pos-embed tokens, pooled over positions (149–165) | raw tokens flattened over positions (D2) | Eq. 1–2; family-independent data side | yes: one token, identity embedding, zero pos-embed |
| V3 | scalar Bernoulli, p = mean(enc_mask_scale) (167–169; train.py:340) | exact moments of the real mask distribution (D3) | Eq. 2's definition; Eq. 10 as special case | yes: Bernoulli moments injected analytically |
| V4 | singular values of Σ_X1, sorted (180–181) | Rayleigh quotients c_k on Σ₁₁'s eigenvectors (D4) | pairing (A.4) | yes: unit-diagonal Σ, so a shared basis and ordering |
| V5 | p_tgt = 1 − context_ratio (185) | realized E[target fraction] (D5) | M̄₂ = E[M₂] | yes: p_tgt = 1 − p = 0.5 by construction |
| V6 | absolute σ > 1e-12 on the product; `inf` for the rest (204–210) | relative 1e-12 per factor (D7) | scale invariance; Cor. 3.3 | yes: exact zeros |
| V7 | single model init | 64-draw ensemble mean (D8) | 01 §6.3 | n/a: one fixed W_p per fixture |
| V8 | batch 128, 30 batches of the train loader | n = min(train_n, 20k), rng(0); anchor masks at batch 256 | 01 §6.2; 02 §1.2 | n/a: all 512 fixture rows |
| V9 | float32 moments → float64 eigensolvers | float64 throughout (01 §6.6) | determinism | yes: the fixture is float32-exact |
| V10 | reports `n_learning`, `frac_learning`, μ quantiles | `unstable_count` + secondaries (D1, D8) | binding statistic | `n_learning` ≡ |U| on F2 |

### 5.2 Against the plan's recommended defaults (Task 2 brief)

| Default | As written in 07 | Reason |
|---|---|---|
| D1: upstream sort becomes a secondary *if* Eq. 31 is the validated form | not a secondary; recorded as V1 | the validated form is Eq. 51 (paired), and upstream's sort is not Eq. 31 either |
| D4: c_k = v_kᵀΣ_X1v_k | same, plus the absolute value and `n_negative_c` | Eq. 51 |
| D5: anchor p_tgt from upstream's convention (0.15) | realized target-union fraction ≈ 0.43 | M̄₂ = E[M₂]; consistency with D3 |
| D13: enc scale (0.85, 1.0) | (0.8, 0.9) | the paper's runs (`run.sh:35`); identical at 8×8 |
| D13: smoke pair from \|U\| = 0 / \|U\| > 0 settings | the same rule as Case 1, plus a pre-registered Case 2 (ordinal) | \|U\| = 0 is unreachable via mask ratio at D6 init |
| D10: C4/C5 as written | same; pooling spelled out | none |
| D1: (new) | r_tight_tilde added as a secondary | the paper's headline statistic |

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

### 6.3 Mask oracle (Task 5 `test_multiblock_geometry`, distributional)

Upstream draws mask positions from the global torch RNG, so comparisons are distributional,
over 10,240 draws per configuration. Use the configuration matching D13 (`paper_runs_b256`).
Our `masks.py` must satisfy:

- mean target-union coverage within ±0.02 of 0.4353;
- mean context fraction within ±0.02 of 0.1695;
- context ∩ target = ∅ in every sample (upstream: 0 overlaps);
- every target block is 3×3 or 4×3, and the enc block is always 7×7;
- the never-used token set is exactly {7, 15, 23, 31, 39, 47, 55, 56–63};
- |context| > `min_keep` = 4 (i.e. ≥ 5) before the batch crop; the upstream range after
  the crop is 6–16 tokens. Note that plan Task 5's "|context| ≥ 4" is weaker than
  upstream's strict `>`, and `masks.py` must use the strict form.

Upstream's own coverage helper, `estimate_target_mask_coverage` (`mu_utils.py:10–31`,
unused upstream), agrees with our union-coverage measurement: 0.4328 against 0.4353.

---

## 7. Implementation contract (what Tasks 5, 10, 11 and 13 must not guess)

| Item | Pinned in |
|---|---|
| `DataSide.lam` = eig(Σ) desc; `.a`, `.c` (signed), `.r = \|c\|/a` on non-excluded k; `.n_excluded`; `.decoupling_residual` | D2, D4, D7 |
| `masked_moments(Σ, ρ, P) → (Σ ⊙ P, Σ·diag(ρ))`, where ρ and P are coordinate-level exact means over 1,024 draws | D3 |
| `PredSide.s` (64 × d_fam, desc); `.t = p_tgt/s`, NaN where excluded; `.n_excluded` per draw | D5, D7 |
| `init_draws`: `default_rng(0)` per backbone; W_in (d_pred × d_fam) drawn before W_out (d_fam × d_pred), 0.02·N(0,1); assert \|w\| < 2 | D6 |
| `unstable_count(r, t, thresh=1.0)`: strict `>`; sort + searchsorted | D1 |
| `cell_summary`: mean, SD (ddof 0), min, max over draws; eps at 1 ∓ 1e-6; `mu_max`, `frac_unstable`, `r_tight_tilde`, `n_negative_c` | D1, D8 |
| `side_ablations`: t̄ and r̄ pooled geometric means over grid cells (anchor out); C4 over k, C5 over ℓ | D10, D11 |
| anchor masks: §2.3 semantics, constants of D13, batch 256; 1,024 μ-mode draws = 4 batches | D3, D13 |
| p_tgt = mean target fraction over the same 1,024 draws | D5 |
| smoke-pair grid and Case 1/Case 2 selection, computed at P0 | D13 |

---

## Appendix A — Data-free sanity check (plan Task 2 Step 5)

Reproduce with `uv run --frozen python -I tools/mu_sanity_synthetic.py` (numpy 2.3.5, about
5 minutes on CPU). The script is a **non-frozen prototype** written from §4. If it ever
disagrees with the frozen core, the core wins.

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
  r_k > 1/t_min.
- The reference row is upstream's own CIFAR ViT-S/4 predictor (384 → 384) at its
  p_tgt = 0.15. It has t_min < 1, which is why upstream's image count at init is about 1%
  rather than near-saturated (§2.1).
- The D11 scalars give the data-free H3b prediction B2 > B3 > B1.

### A.2 Unstable-mode fraction on synthetic spectra

Setup:

- Σ = Q·diag(λ)·Qᵀ with λᵢ = i^-α and Q Haar-random (seeded). "unit-diag" rescales Σ to
  a correlation matrix: the exact Assumption 3.2 case, with residual ≈ 1e-15.
- Bernoulli masks. Grid: p_ctx = p_tgt = 0.5. "anchor~" is a Bernoulli surrogate at the
  realized multiblock fractions p_ctx = 0.18, p_tgt = 0.43.

Entries are the mean `frac_unstable` over the 64 draws for B1 / B2 / B3. **S** means
saturated (count = all pairs in every draw), and **0.99999+** means not saturated in every
draw but at a fraction of at least 0.99999. No cell had a zero count in any draw.

| mask | spectrum | α | N | r range | B1 | B2 | B3 |
|---|---|---|---|---|---|---|---|
| grid | rotated | 0.5 | 16 | [0.79, 1.36] | S | S | S |
| grid | rotated | 0.5 | 496 | [0.719, 1.83] | S | S | S |
| grid | rotated | 0.5 | 3,072 | [0.688, 1.93] | S | S | S |
| grid | rotated | 1 | 16 | [0.534, 1.58] | S | S | 0.99998 |
| grid | rotated | 1 | 496 | [0.406, 1.96] | S | S | 0.979 |
| grid | rotated | 1 | 3,072 | [0.33, 1.99] | 0.99999+ | S | 0.935 |
| grid | rotated | 2 | 16 | [0.193, 1.73] | 0.972 | 0.994 | 0.905 |
| grid | rotated | 2 | 496 | [0.0546, 1.99] | 0.446 | 0.703 | 0.489 |
| grid | rotated | 2 | 3,072 | [0.0257, 2] | 0.103 | 0.429 | 0.284 |
| grid | unit-diag | 0.5 | 16 | [0.721, 1.39] | S | S | S |
| grid | unit-diag | 0.5 | 496 | [0.643, 1.83] | S | S | S |
| grid | unit-diag | 0.5 | 3,072 | [0.668, 1.93] | S | S | S |
| grid | unit-diag | 1 | 16 | [0.411, 1.62] | S | S | 0.994 |
| grid | unit-diag | 1 | 496 | [0.156, 1.97] | 0.986 | 0.998 | 0.930 |
| grid | unit-diag | 1 | 3,072 | [0.15, 1.99] | 0.961 | 0.991 | 0.889 |
| grid | unit-diag | 2 | 16 | [0.0576, 1.79] | 0.812 | 0.902 | 0.792 |
| grid | unit-diag | 2 | 496 | [0.000744, 1.99] | 0.200 | 0.365 | 0.279 |
| grid | unit-diag | 2 | 3,072 | [0.000133, 2] | 0.080 | 0.179 | 0.132 |
| anchor~ | rotated | 0.5 | 16 | [0.761, 1.56] | S | S | S |
| anchor~ | rotated | 0.5 | 496 | [0.685, 3.92] | S | S | S |
| anchor~ | rotated | 0.5 | 3,072 | [0.621, 4.77] | S | S | 0.99999+ |
| anchor~ | rotated | 1 | 16 | [0.527, 2.17] | S | S | 0.998 |
| anchor~ | rotated | 1 | 496 | [0.404, 5.13] | S | S | 0.949 |
| anchor~ | rotated | 1 | 3,072 | [0.321, 5.47] | 0.989 | 0.99999+ | 0.882 |
| anchor~ | rotated | 2 | 16 | [0.207, 2.89] | 0.948 | 0.985 | 0.894 |
| anchor~ | rotated | 2 | 496 | [0.0557, 5.37] | 0.493 | 0.734 | 0.516 |
| anchor~ | rotated | 2 | 3,072 | [0.0252, 5.53] | 0.129 | 0.454 | 0.301 |
| anchor~ | unit-diag | 0.5 | 16 | [0.612, 1.85] | S | S | 0.99993 |
| anchor~ | unit-diag | 0.5 | 496 | [0.523, 3.93] | S | S | 0.999 |
| anchor~ | unit-diag | 0.5 | 3,072 | [0.551, 4.77] | S | S | 0.998 |
| anchor~ | unit-diag | 1 | 16 | [0.298, 2.67] | 0.993 | 0.99966 | 0.957 |
| anchor~ | unit-diag | 1 | 496 | [0.102, 5.17] | 0.890 | 0.959 | 0.823 |
| anchor~ | unit-diag | 1 | 3,072 | [0.097, 5.47] | 0.821 | 0.923 | 0.764 |
| anchor~ | unit-diag | 2 | 16 | [0.0359, 3.61] | 0.676 | 0.817 | 0.689 |
| anchor~ | unit-diag | 2 | 496 | [0.000454, 5.44] | 0.149 | 0.290 | 0.220 |
| anchor~ | unit-diag | 2 | 3,072 | [8.11e-05, 5.54] | 0.059 | 0.138 | 0.102 |

Things the full output shows (`tools/mu_sanity_synthetic.py` prints SD, min, max,
|π_kU|, |π_ℓU|, r̃_tight and the upstream-style sorted fraction):

- the per-draw SD of the count is small: at most 4.1% of the mean (grid, rotated, α = 2,
  N = 3,072, B1) and at most 0.5% of the pair count;
- r̃_tight equals min(N, L_valid) in **every** cell, so it is degenerate at init as a
  secondary;
- the upstream-style sorted fraction (first 8 draws) departs from the paired one in
  **both** directions. The paired/sorted ratio runs from 0.68 to 3.06. In 41 of the 108
  cells the sorted form is saturated while the paired one is not, and at α = 2 with
  N ≥ 496 the sorted form is mostly lower. V1 is therefore not a monotone correction.

### A.3 Verdict

**The count is not degenerate for every plausible spectrum, so the pipeline-trigger risk
does not fire at Step 5 and the work proceeds.**

- **It is never zero.** In every one of the 108 (spectrum, N, mask, backbone) cells, the
  count is above 0 in every draw, with the minimum mean fraction 0.059. That is forced:
  the top data mode has r₁ ≳ 1 and t_min > 1 (D13, Case 2).
- **It saturates for flat spectra.** It is saturated in 32 of the 36 α = 0.5 cells; the
  other four (all anchor~, B3) sit at 0.998 or above. At α = 1, 12 of the 18 grid-mask
  cells are saturated or at 0.99 or above (the minimum is 0.889), and the anchor~ minimum
  is 0.764.
- **It has real dynamic range only when the spectrum decays at least about as fast as
  i^-2.** At α = 2 the fractions are 0.06–0.99 and vary by dataset size N, by backbone
  (B2 is always highest, consistent with T_B2 being largest), and by mask.

The concern carried forward is the following. Real raw-token spectra flatter than about
i^-1 will put cells at or near saturation. If most of the 24 cells land there, the gate-1
`degeneracy_report` (01 §6.4) fires on the real data, and D9's escalation path (Flag 8)
becomes the decision. Nothing in this appendix tunes a constant to avoid that.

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

**Masks** (10,240 draws per configuration):

| Config | enc scale | batch | mean target union | mean context (range) | enc block | target blocks | overlaps / relaxations |
|---|---|---|---|---|---|---|---|
| `paper_runs_b128` | (0.8, 0.9) | 128 | 0.4326 (SD 0.075) | 0.1807 (6–17 tok) | 7×7 always | 3×3, 4×3 | 0 / 0 |
| `paper_runs_b256` | (0.8, 0.9) | 256 | 0.4353 (SD 0.074) | 0.1695 (6–16 tok) | 7×7 always | 3×3, 4×3 | 0 / 0 |
| `yaml_b128` | (0.85, 1.0) | 128 | 0.4326 | 0.1807 | 7×7 always | 3×3, 4×3 | 0 / 0 |

`yaml_b128` is identical to `paper_runs_b128` in every recorded statistic. The tokens never used by
either mask are {7, 15, 23, 31, 39, 47, 55, 56–63}.

---

## Flags for red-team

**Raised 2026-11-09 (Phase 1, Task 2). The executor's proposed adjudications are in
`99-redteam-report.md` §6, "Phase-1 implementation findings". D1, D3, D9 and D13 are
walked through with the user at the Task 3 checkpoint.**

1. **D1 — paired, not sorted.** The primary count uses Eq. 51's eigenvector pairing. The
   upstream sort is not adopted, even as a secondary. §5 calls Table 2's metric the
   "singular-value form", but C.7 defines it by Eq. 51, and A.4 says Eq. 31 matches Eq. 51
   only when the orderings coincide.
2. **D1 — `r_tight_tilde` added as a secondary.** It is pinned at min(N, L_valid) at init
   in every synthetic cell, so it is likely uninformative. Kept because it is the paper's
   headline statistic.
3. **D2 — raw tokens, not upstream's embedded and pooled tokens** (V2).
4. **D3 — exact mask moments, not upstream's scalar p = 0.85** (V3). The anchor's realized
   context is 0.17.
5. **D4 — Rayleigh-quotient c_k with the absolute value; `n_negative_c` reported** (V4).
6. **D5/R5 — q_ℓ from singular values** (p_tgt·s_ℓ). Literal Eq. 7 is ill-posed for
   non-normal W_p. Predictor-side Assumption 3.2 is not tested, because it fails
   generically at init and the singular-value form does not need it.
7. **D5 — anchor p_tgt is the realized 0.43, not upstream's 0.15** (V5). This departs
   from the plan's default.
8. **D9 — init-time μ only; the scope risk is recorded.** Escalating to the
   equilibrium-scale predictor factor is documented, not adopted, and would amend D9.
9. **D10 — pooled-over-modes geometric means;** C4/C5 count modes, not pairs.
10. **D12 — EMA is not a μ input.** This corrects 01 §5.2/§6.2, 02 §1.4 and 05 §4.2 item 6.
    Upstream's EMA matches our pin, which closes 99 §5 unresolved #1.
11. **D13 — anchor enc scale (0.8, 0.9), not (0.85, 1.0).** The distribution is identical
    at 8×8. The source changes from EB-JEPA to DvD `multiblock.py`, quirks included.
12. **D13 — smoke-pair Case 2 (ordinal).** This changes how 05's G2 "collapse-side" is
    read, and it makes θ\* a CIFAR-unit count whose transfer across N and L is unresolved.
13. **D13 — the predictor-scale smoke pair (Eq. 9) is the only route to |U| = 0** at init.
    It is not adopted, because it would contradict experiment-design's "mask-ratio knob"
    and touch D6. This is a user decision.
14. **D14 — oracle, not transcription.** Supersedes 01 §6.1/§6.3. The sentence in
    experiment-design §2 ("transcribed from the released code") needs a marked gloss.
15. **D15 — `r_modes` + `t_modes_per_draw` replace `mu_modes`.**
