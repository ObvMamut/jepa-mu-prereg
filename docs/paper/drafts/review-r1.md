# Review r1: `related-work.md` and `methods.md` (citation accuracy and honesty)

Reviewed 2026-11-18. Read-only review: no source file was edited and no git operation was run. Both drafts were read in full.

**Verdict: Needs fixes.** Four citations are mis-characterised, and none is missing or mismatched. There is no Critical honesty issue: neither draft states a real-data μ value, a training result or a benefit. There are four Important issues (§4), and all of them are small edits.

## 0. Method

- **† IDs.** All 17 † IDs (the exact set marked † in `related-work.md`) were fetched from `https://export.arxiv.org/api/query?id_list=<id>`. The `http://` form returns 301, so `https://` was used. Requests were spaced at least 7 s apart. Every request returned 200 with a non-empty `<entry>`, so no 503 retry was needed in the end.
- **Extra fetches.** I also fetched four IDs that appear in the survey only as `bibliography.bib` entries with no prose description: 2610.35766, 2610.32067, 2610.17573 and 2602.23916. Their titles match the bib titles.
- **Non-† IDs.** All 63 non-† IDs were grepped in `research/literature/` (01–08, `bibliography.bib`, `updates/scan-2026-11-18.md`), and **all 63 are present**. Each of the 63 was compared with the survey's description of it. This is well over the 10 required.
- **Dagger set.** The † set in the draft is exactly the 17 listed, with no extras and none missing.
- **Bib keys.** All 42 distinct backticked bib keys used across both drafts exist in `bibliography.bib`.
- **Limits.** For † IDs and the four bib-only IDs, "accurate" means consistent with the fetched abstract. Full texts were not read. For non-† IDs it means consistent with the survey entry. Quotations of Drive-vs-Decay (2610.02344) were checked against 07 §1.1–§1.8, which quotes the paper verbatim. The paper itself was not re-fetched.

## 1. Citation table

### 1a. † IDs (fetched this session)

| ID | † / survey | Fetched title | Used for | ✅/❌ |
|---|---|---|---|---|
| 1707.05589 | † | On the State of the Art of Evaluation in Neural Language Models | Properly regularised standard LSTMs outperform newer LMs (rw:285) | ✅ |
| 1711.10337 | † | Are GANs Created Equal? A Large-Scale Study | Most GANs reach similar scores with tuning and restarts (rw:286) | ✅ |
| 1805.08974 | † | Do Better ImageNet Models Transfer Better? | "Fixed ImageNet features gave minimal benefit on two small fine-grained datasets" (rw:65-66) | ❌ mis-characterised. The abstract says "pretraining on ImageNet provides minimal benefits" on two small fine-grained datasets. It does not restrict this to fixed features, and the abstract's fixed-feature result is the strong ImageNet-to-transfer correlation (r = 0.99). Fix: say "pretraining on ImageNet gave minimal benefit". |
| 1811.08883 | † | Rethinking ImageNet Pre-training | Random init matches ImageNet pretraining on COCO if trained long enough; pretraining speeds convergence (rw:60-61) | ✅ |
| 1902.03545 | † | Task2Vec: Task Embedding for Meta-Learning | Fisher-information task embedding to choose a feature extractor (rw:234-235) | ✅ |
| 1905.12784 | † | Intrinsic dimension of data representations in deep neural networks | Last-hidden-layer ID predicts test accuracy (rw:194-195) | ✅ |
| 2002.12462 | † | LEEP: A New Measure to Evaluate Transferability of Learned Representations | Scores a source classifier by running target data through it once (rw:232) | ✅ (the "needs labelled target data" gloss at rw:240 is not in the abstract; see Minor 9) |
| 2004.10964 | † | Don't Stop Pretraining: Adapt Language Models to Domains and Tasks | Second in-domain pretraining phase helps across four domains (rw:70) | ✅ |
| 2006.04647 | † | Neural Architecture Search without Training | Activation overlap at initialisation predicts trained accuracy (rw:222-223) | ✅ |
| 2006.06882 | † | Rethinking Pre-training and Self-training | Stronger augmentation and more labels diminish the value of pretraining; helps at 1/5 of COCO labels, hurts at all (rw:62-64) | ✅ |
| 2011.13377 | † | How Well Do Self-Supervised Models Transfer? | 40 tasks, 13 SSL models, no single method dominates (rw:66-67) | ✅ |
| 2101.08134 | † | Zero-Cost Proxies for Lightweight NAS | Single-minibatch proxies, Spearman 0.82 on NAS-Bench-201 (rw:223-224) | ✅ |
| 2102.11005 | † | LogME: Practical Assessment of Pre-trained Models for Transfer Learning | Maximum label evidence, no fine-tuning (rw:233-234) | ✅ |
| 2103.06944 | † | Preregistering NLP Research | Pre-registration and registered reports for NLP (rw:311-312) | ✅ |
| 2104.08878 | † | Perspectives on Machine Learning from Psychology's Reproducibility Crisis | Psychology's reform translated for an ML audience (rw:308-309) | ✅ |
| 2207.07048 | † | Leakage and the Reproducibility Crisis in ML-based Science | 329 papers, 17 fields, reporting sheets (rw:313-314) | ✅ |
| 2311.18807 | † | Pre-registration for Predictive Modeling | Lightweight template plus qualitative study (rw:312-313) | ✅ |

### 1b. Bib-only survey IDs, additionally fetched

| ID | Fetched title | Used for | ✅/❌ |
|---|---|---|---|
| 2610.32067 | Controlled Evaluation of EEG Foundation Models: Random Initialisation, Band-Power and Validation-Selected Probes | Closest controlled-grid precedent (rw:294-302) | ❌ mis-characterised in one clause. rw:298 says "validation-selected probes can reverse readings". The abstract says the reversal comes from picking the layer by its **test** score ("raises the layer-wise peak by +0.034 and reverses the peak-versus-output gap in 9 of 36 cells"). Validation-selected is the control condition. Also, "random init matched pretraining for half the models" holds only "on sleep and emotion", and "none beat band-power" holds only "on emotion or motor imagery"; both are generalised. The qualifier is not in the draft. |
| 2610.35766 | Improving Signals, Declining Encoder: A Known-Answer Test of Label-Free Monitoring in SSL | Label-free signals kept improving while readability fell in 9 of 10 seeds (rw:203-205) | ✅ (the draft's "collapsed" is stronger than the abstract's "fell abruptly"; Minor 9) |
| 2610.17573 | Benchmarking Self-Supervised 3D Medical Vision Foundation Models and Transferability Estimation | TE benchmark (rw:236) | ✅ |
| 2602.23916 | Topology-Driven Transferability Estimation of Medical Foundation Models for Segmentation | Topology TE for segmentation (rw:237) | ✅ |

### 1c. Non-† IDs (all 63 present in `research/literature/`; each compared with the survey entry)

| ID | Survey location | Used for | ✅/❌ |
|---|---|---|---|
| 2301.08243 | 01 | I-JEPA: latent prediction beats pixel reconstruction, no hand-crafted views | ✅ |
| 2404.08471 | 01 | V-JEPA feature prediction, no pixels, negatives or pretrained encoders | ✅ |
| 2506.09985 | 01, 03 | V-JEPA 2: more than 1M hours, action anticipation, zero-shot planning | ✅ |
| 2511.08544 | 03, 04 | LeJEPA / SIGReg, isotropic Gaussian optimal | ✅ |
| 2603.19312 | 03 | LeWorldModel, about 15M parameters, one GPU, a few hours | ✅ |
| 2602.03604 | 06 | EB-JEPA single-GPU library | ✅ |
| 2112.10740 | 05 | Target-only pretraining matches ImageNet; MAE more robust than joint-embedding | ✅ |
| 2311.15830 | 02 | A-JEPA; masks too easy on spectrograms | ✅ |
| 2507.02915 | 02 | Audio-JEPA, "report gains over reconstruction-based pretraining" (rw:75-77) | ❌ minor. Survey 02: Audio-JEPA "matches or beats wav2vec 2.0 / data2vec". Those are not reconstruction baselines, and the survey itself says the ratio was "reported via secondary summaries; treat cautiously". |
| 2405.08679 | 02 (mentioned in prose; bib entry present) | Systematic audio design-choice ablation | ✅ |
| 2509.25449 | 02 | Minimal patch-mask-predict JEPA for time series | ✅ |
| 2607.00958 | 02 | LeNEPA, causal next-latent + SIGReg | ✅ |
| 2611.02489 | 02, scan | JEPA-HITS, leave-one-domain-out vs random init | ✅ |
| 2410.05016 | 02 | T-JEPA, feature-subset latent prediction | ✅ |
| 2609.31680 | 08 | Nine backbones, eleven benchmarks, gains and degradation | ✅ |
| 2609.25541 | 02 | TabPFN-style prior, JEPA term loses on 147 datasets | ✅ |
| 2610.29528 | 08 | EHR, three JEPA forms stable, below MLM | ✅ |
| 2609.16551 | 08 | Lung ultrasound, V-JEPA near chance out of distribution | ✅ |
| 2610.13237 | 08 | CT predictability bias | ✅ |
| 2603.22649 | 08 | Spatial organisation predicts JEPA vs joint-embedding winner | ✅ |
| 2602.02603 | 08 | EchoJEPA, latent wins where nuisance is high-entropy | ✅ |
| 2006.07733 | 04 | BYOL | ✅ |
| 2011.10566 | 04 | SimSiam, stop-gradient | ✅ |
| 2102.06810 | 04 | DirectPred | ✅ |
| 2110.09348 | 04 | Dimensional collapse in contrastive learning | ✅ |
| 2205.06226 | 04 | Prediction-head mechanism | ✅ |
| 2209.15007 | 04 | SimSiam partial collapse when the model is small; metric forecasts performance | ✅ |
| 2210.00638 | 04 | Loss-landscape theory; collapse can be beneficial | ✅ |
| 2105.04906 | 04 | VICReg | ✅ |
| 2407.03475 | 04 | Deep-linear self-distillation, high-influence features | ✅ |
| 2410.19560 | 04, 08 | C-JEPA, EMA does not fully prevent collapse | ✅ |
| 2609.35288 | 04, 06 | λ-JEPA, backbone spectral regulariser | ✅ |
| 2610.02344 | 01, 04, 06 | Drive-vs-Decay: 800+ Tabular-JEPA configs, one A100, CIFAR/STL/ImageNet, SIGReg interaction not addressed | ✅ |
| 2610.07540 | 08 | "Unstable modes" in control-theoretic sense | ✅ |
| 2609.32481 | 01, 04, 06, 08 | Mask recoverability: CPU score, 151 runs, up to 4-point GPU-type gaps, frozen target closes the gap | ❌ minor. rw:219-220 says "Its scope is images". Survey 08 and 06 say ImageNet-100 **and** UCF101 (a V-JEPA-style video ViT-S). The outline repeats "images only" (`docs/paper/outline.md:87`), so fix both. |
| 2610.27364 | 04 | Predictive Closure | ✅ |
| 2210.02885 | 04 | RankMe | ✅ |
| 2312.04000 | 07 | LiDAR | ✅ |
| 2409.06612 | 07 | Cluster quality and entropy monitor, only for some methods | ✅ |
| 2606.03338 | 07 | IdEst, MST intrinsic dimension | ✅ |
| 2608.23182 | 07 | 260 vision models; ID most reliable, spectral metrics "generally not reliable" | ✅ |
| 2610.09647 | 07 | Rank rises as LLM degrades | ✅ |
| 2608.20516 | 02, 07 | Graph-JEPA: probe and rank healthy, zero instance information | ✅ |
| 2610.32562 | 06 | 0.7M-parameter study; predictor width reverses ordering | ✅ (the B1/B2/B3 predictor proportions the draft draws from it match 01 §4.4–§4.6) |
| 2610.19375 | 08 | One-step fidelity is a poor proxy for planning | ✅ |
| 2608.10145 | 01, 05 | LeWM reproduction, four undocumented conventions | ✅ |
| 2605.08241 | 05 | TinySSL, collapse below about 500K parameters | ✅ |
| 2606.11387 | 05 | Staged promotion, frozen promotion rules | ✅ |
| 2607.06639 | 05 | At-grok metrics overstate converged values 1.3–5× | ✅ |
| 2606.06539 | 05 | Synthetic benchmarks overstate forward-forward scaling; sign reverses on real data | ✅ |
| 2303.01986 | 05 | JE-SSL needs fewer ingredients than believed | ✅ |
| 1709.06560 | 05 | Deep RL that matters | ✅ |
| 1909.03004 | 05 | Show Your Work | ✅ |
| 2103.03098 | 05 | Accounting for variance | ✅ |
| 2109.08203 | 05 (prose mention; bib entry present) | Seed scan | ✅ |
| 2003.08505 | 05 | Metric-learning reality check | ✅ |
| 2304.03456 | 07 | Probe protocols sensitive to hyperparameters | ✅ |
| 2407.12210 | 07 | In-domain LP ranks well, not absolute | ✅ |
| 2611.05577 | 06, scan | Pre-registered tests, ~70 logged hours, negative headline | ✅ (rw:318 says "three pre-registered hypotheses"; the survey says "three pre-registered studies". Wording only) |

IDs with a survey entry that carries no more than its bib title (2610.35766, 2610.32067) were covered by the fetches in §1b. Two non-† IDs have only an incidental prose mention in the survey (2405.08679, 2109.08203). Both also have bib entries, and both uses in the draft are consistent with that prose.

## 2. Honesty findings

**No Critical finding.** I looked for any sentence that states or implies an observed result, a real-data μ, a training outcome or a benefit.

### 2a. What is correct

- Both Status blocks (rw:3-5, methods:3-12) say that μ has not been computed on real data and that no training has happened. They define four kinds of number and label each: published, design constant, data-free, placeholder.
- Every numeric value used in `methods.md` that could be mistaken for a result is tagged data-free or synthetic where it appears. These include:
  - the t_min values at methods:148-150 and 496;
  - the T_b values at methods:547-548;
  - the 58/108 saturation count at methods:157;
  - the clean-room 49,469 cell values at methods:306-309, which carry the explicit label "synthetic data only".
- Placeholders are explicit and of the four prescribed forms. There are 28 `TBD` tokens in `methods.md`, and the index at methods:769-782 matches them. `related-work.md` needs none and has none.
- The D9 scope risk is stated plainly, in three places. Methods §3.4 (methods:130-144) says the source paper measures its image mediator after equilibration, calls the init-time quantity "null on images", and that this study uses init-time μ in every domain. It says a failure on a non-tabular domain "is, under this design, as consistent with 'the init-time estimator is the wrong instrument there' as with 'the theory does not transport there'". The same point recurs at methods:676-677. Related-work §2.3 (rw:162-172) lists the init-time evaluation as the first of three ways the study differs. The positioning summary (rw:338-342) repeats it.
- The smoke pair is correctly demoted in methods:570-577: it "rests on the initialisation-time quantity that the paper calls null on images", "collapse is not guaranteed even at |U| = 0", and the pair "is a sanity check on the implementation, not a reproduction of the paper's published phase boundary". This matches 07 D13 "G2 reading" and prereg §6.2 (prereg:621-624, 678-683).
- The related-work "positive result would extend the theory; a negative one is evidence about that extension" paragraph (rw:339-342) is properly conditional.
- The related-work provenance block (rw:17-23) is accurate: 17 † IDs, no bib key yet, as the task stated.

### 2b. Honesty issues, none Critical

- **H-1 (Important).** rw:92-93: "Our backbone families answer this puzzle directly." This claims the design resolves the open backbone-dependence puzzle of 2609.31680. The study can only probe it. The next sentence ("If benefit is backbone-dependent, a useful predictor must have a backbone-aware term...") is conditional, so the first sentence reads as a result. Suggested wording: "Our backbone families are designed to probe this puzzle."
- **H-2 (Important).** methods:174-175: "CIFAR-100 is an anchor ... its job is to tie our implementation to the image setting in which the source paper ran its I-JEPA experiments". "Tie our implementation" can be read as the anchor validating the implementation, which is what 07 D9 scope risk 1 (07:1073-1076) and D13's G2 reading (07:1653-1666) rule out. The outline (`docs/paper/outline.md:186`, 246) still calls the anchor a "code-validity proof". The methods caveat comes only at §4.2.7, three sections later. Suggested wording: "CIFAR-100 is a reference cell outside the grid, run in the image setting of the source paper. It is not a validation of our implementation, because the init-time quantity is null on images in the source paper (§3.4)." The outline's wording should be fixed too.
- **H-3 (Minor).** methods:306-309 reports that a clean-room implementation matched production on 49,469 cell values. The label "synthetic data only" is correct. One more clause would stop it being read as validity evidence: "This shows two implementations of one specification agree. It does not show that the specification reproduces the paper's estimator." methods:652-654 ("which is how the fixture certifies that our code reproduces upstream wherever the two are meant to agree") should likewise say "agrees with" rather than "certifies".
- **H-4 (Minor).** rw:326-329 states in the present tense that the registered predictions "are written as canonical files, hashed into a manifest, committed, tagged, and pushed to a remote whose receipt time is independent of us". None of that has happened (status: before the gate-1 freeze). Methods §4.2.11 correctly uses `[TBD-FREEZE]`. Related-work should say "will be" or carry a `[TBD-FREEZE]` marker.
- **H-5 (Minor).** rw:316-317 says the frozen reader is "built to make [leakage] impossible for μ". The spec supports "has no path to the validation or test arrays" (07 D2, 07:607-615) but not "impossible". Use "built to prevent".
- **H-6 (Minor).** methods:496-498: "the count can never be zero at our initialisation, whatever the data". 07 D13 proof step 3 (07:1420-1428) carries an explicit caveat. Relative exclusion of near-null modes could in principle lower the bound on max r_k if λ_max(Σ)/a_max exceeded about 4·10⁴ at N = 3,072, and "the filed `r_modes` shows max_k r_k directly in every cell". For primary cells (N ≤ 1,024) this is very unlikely, but "whatever the data" is stronger than the spec.

## 3. Spec-fidelity table

Format: methods.md line ↔ spec file:line. ✅ means the draft matches the spec.

| # | Statement in methods.md | Spec location | Verdict |
|---|---|---|---|
| 1 | Characteristic equation λ²+(β+σ)λ+βσ(1−μ)=0, and "β sets rate not sign" (Mechanism 3) (methods:72-79) | 07:146-148, 252-253 | ✅ |
| 2 | Table 7 Spearman ρ: +0.766/+0.897/+0.574 (r̃_loose) and +0.905/+0.906/+0.619 (r̃_tight) (methods:102-105) | 07:221-222 | ✅ |
| 3 | Scope quotes: "after predictor equilibration, not at initialisation" (§7), "null on images" (K.2), I.8 re-equilibrates to 0.80–1.10 from a 500× range (methods:132-138) | 07:262-278, 1653-1655 | ✅ |
| 4 | t_min about 3.2/3.9/1.9 at p_tgt = 0.5; r_k thresholds about 0.31/0.26/0.53 (methods:148-151) | 07:1081-1083, 2528-2530 | ✅ |
| 5 | Saturation: flat spectra saturate, range only near i⁻²; 58 of 108 cells ≥ 0.99 (methods:151-154) | 07:2652-2660, 1132-1133 | ✅ |
| 6 | Pool: 37 rows = 8 + 1 + 11 + 17; 20×3+17 = 77 predictions; R1–R9; MNIST not admitted for count mismatch (methods:189-200) | 03:300-303; 03:147-296; 03:561-565 | ✅ |
| 7 | Table 1 counts, N, T, p_tgt for the 8 primaries and the anchor (methods:211-219) | 03:78-86, 396-415, 439-452; 01:94-104 | ✅ |
| 8 | Table 2: B1 d=192/depth 12/3 heads, predictor 96/6/3; B2 width 128, 4×3 blocks, GroupNorm(8), predictor 128/3/4; B3 d=256/depth 8/token-MLP 128/channel-MLP 1,024, predictor 256/2/8; totals 6,075,072 / 4,199,168 / 6,103,296 (methods:271-277) | 01:301-352, 692-705 | ✅ |
| 9 | Context interface: B1 drops masked tokens, B2/B3 fill with a learned vector; predictor in the transformer class with final LayerNorm (methods:279-288) | 01:285-298, 322-352 | ✅ |
| 10 | TS mask: Geometric(1/4) conditioned on [1,8], analytic mean ≈ 3.11, all channels at once; audio two 4×4 blocks; tabular round_half_up(0.5F) (methods:233-240) | 01:149-163, 183-188, 193-197, 200-202 | ✅ |
| 11 | Anchor mask constants (targets 0.15–0.2, aspect 0.75–1.5; context 0.8–0.9, aspect fixed 1; crop to batch minimum); realized context ≈ 0.17, target union ≈ 0.43; exact 0.428373, pinned stream 0.42589 (methods:242-252) | 07:1300-1320 (D13 table), 395-397, 821-823, 1434-1436, 1504 | ✅ |
| 12 | MC SD of anchor context fraction 0.028 (4 batches) vs 0.0014 (independent batches); fresh `default_rng(12345)` per row (methods:366-370) | 07:725-727, 693-700 | ✅ |
| 13 | Predictor init `default_rng(0)`, N(0, 0.02²), 64 draws, W_p = W_out·W_in, biases and blocks excluded, torch matches in distribution (methods:394-399) | 07:899-915, 797-805 | ✅ |
| 14 | Singular values chosen over eigenvalues (R5); spectral radius 0.37–0.42 of s_max; overlap 0.04–0.06; fractions fall to 0.002–0.49 under the Rayleigh alternative (methods:413-431) | 07:849-870, 2655-2658, 2866 | ✅ |
| 15 | Exclusion at 10⁻¹² relative; B1 has exactly 96 excluded predictor modes per draw (methods:477-480) | 07:988-1006, 2528 | ✅ |
| 16 | Strict `fl(r·t) > 1`, 32 adversarial rows where the reciprocal form differs (methods:456-460) | 07:481-490 | ✅ |
| 17 | Pipeline trigger: saturated iff frac ≥ 0.99, zero iff count = 0, fires iff all 24 saturated or all 24 zero; I.8 readout report-only (methods:503-515) | 07:1098-1107, 1160-1185; prereg:1100-1106 | ✅ |
| 18 | θ* = per-domain median over 9/6/9 primary cells, `>=` comparison, never recomputed; one-sided post-G3 domain excluded (methods:520-541) | 04:757-815 (esp. 817-824); prereg:548-575 | ✅ for the exclusion rule as stated in 04 §7.3 item 2 |
| 19 | H2 "fewer than 12 sign-resolvable cells" stays an absolute 12 after a drop (methods:178-180) | 04:720-722, 829-831; prereg:489-491, 1260-1264 | ✅ |
| 20 | **H2 minimum of 2 scored domains** | 04:836-842, 1179; `research/question/research-question.md:326`; 05:~526 | ❌ **omitted** from methods; see I-1 |
| 21 | T_b values 8.88/27.1/13.4, predicted ordering B2 > B3 > B1 (methods:545-548) | 07:1246-1248, 2528-2530 | ✅ |
| 22 | Smoke pair: ten gains, classification zero/positive/mixed, `-mulo` = zero setting with smallest g, `-muhi` = positive with largest g, five order checks, escalation, grid not extended (methods:556-568) | 07:1506-1519, 1569-1594; prereg:621-660 | ✅ |
| 23 | Smoke caveats: g ≥ 10 gives mean s_max ≥ 15× equilibrium, re-equilibration, LayerNorm passes g not g² (methods:570-577) | 07:1527-1530, 1653-1660, 970-985 | ✅ |
| 24 | C1 = log10 n_train; C2 OLS slope over ≤ 64 ranks on the **centred** spectrum; test values −2.009 and −4.16 (methods:586-600) | 04:283-284, 325-345 | ✅ |
| 25 | C3: IdEst MST estimator, sizes 128 step 128 with the full set, R = 8 subsamples averaged in log, one deviation from Algorithm 1, files m always and d only when m < 1, H5 ranks by m (methods:602-613) | 04:285, 445-455 (P2, P3, P4, P5, P10, P11, P12) | ✅ |
| 26 | C4/C5 definitions with grid-wide geometric means; "C4 and C5 are the comparisons that bear on μ's backbone-aware axis" (methods:615-629) | 07:1186-1208 | ⚠ definitions ✅. The closing claim does not match 07:1204, where C4 is "one number per dataset" and so is tie-limited like C1–C3. Only C5 varies by backbone. See M-3. |
| 27 | Determinism: single thread (OMP, OpenBLAS, MKL), three explicit generators, canonical JSON, `%.12g` (methods:633-639) | 01:556-577; `src/jepa_mu/mu/predict.py:111` | ✅ |
| 28 | Table 3 deviations V1–V10 (methods:658-669) | 07:1891-1900 | ✅ (F1 0 vs 18 at 07:530) |
| 29 | Freeze: closure of `predict`, `verify`, `reader`, `spectrum`, `predictor_side`, `aggregate`, `controls` plus tokenizer and mask modules plus `configs/mu/` and `configs/backbones/`; 21 files; four third-party imports; 77 rows × 31 columns; six-step tag procedure; remote receipt time (methods:702-746) | prereg:186-223, 112-150, 425, 704, 1127-1131 | ✅ |
| 30 | Compute: 176.9 h matrix, 196.9–204.9 h all-in, 180 h and 240 h thresholds; drop of the highest-cost tabular slot; 24 → 21 cells (methods:175-180, 761-765) | 05:459-475, 538, 560; 05:497-505 | ✅ |
| 31 | B1 supervised VRAM 1.12 GiB at batch 256 and 2.18 GiB at batch 512, 3.3 GiB usable (methods:290) | `research/constraints.md:12, 20-22`; 01:612 | ✅ |
| 32 | Clean-room matched 49,469 cell values of 30 synthetic cells (methods:306-309) | prereg:1334-1337; 07:3212 | ✅ fact; see H-3 for framing |
| 33 | "single rule (the largest patch in {16, 8, 4, 2, 1} that leaves at least 12 tokens)" (methods:223-224) | 03:167-173 (R3: ⌊L/p⌋ ≥ min(12, L)) | ⚠ see M-2 |
| 34 | θ* is needed "because raw pair counts differ by orders of magnitude across cells (N ranges from 16 to 3,072)" (methods:529-530) | prereg:555-557; 04:763-766 | ⚠ The spec text says the same, but 3,072 is the anchor's N and the anchor is excluded from θ*. For primary cells N ranges 16 to 1,024. See M-4. |

34 statements were checked, well over the 15 required. Of these, 30 match exactly.

## 4. Issues

### Critical

None.

### Important

- **I-1. H2 minimum-scored-domains rule is missing from `methods.md`.** methods:533-537 gives the one-sided-domain exclusion but not the user's 2026-11-18 decision that **H2 needs at least 2 scored domains, otherwise it is declared underpowered** (04:836-842; 04:1179; `research/question/research-question.md:326`; 05 G3 record, "H2 needs at least 2"). The methods text also keeps "fewer than 12 ... stays an absolute 12" (methods:179-180), which is correct, so the two H2 underpowered rules would read as one. Add one sentence to §4.2.6 and §4.1.1.
- **I-2. Cross-document inconsistency that the methods draft sits on, and the docs do not agree yet.** The methods draft follows the newest wording (04 §7.3 item 2, outcome-blind: all of the domain's **post-G3 scored cells** predicted one class, 04:817-824). `prereg/preregistration.md` still carries the older wording:
  - prereg:493-496 and prereg:905-911 say "a domain whose **resolvable** cells are all predicted the same class is excluded". That is outcome-dependent.
  - 04:845-849 (item 5) says the resolvable-only case is **scored as filed**.
  - The prereg also has no mention of the 2-scored-domains minimum (see I-1).
  
  So prereg §5 H2, §6.1 and §10.6 must be brought in line with 04 §7.3 before the freeze. The methods draft is on the correct side and should not change except for I-1. This is a finding about the docs. prereg was not edited here (read-only).
- **I-3. Two mis-characterised † or bib-only citations.** 1805.08974 (rw:65-66) and 2610.32067 (rw:298); see §1. Both are single-clause fixes.
- **I-4. Overclaim and anchor framing.** H-1 (rw:92-93, "answer this puzzle directly") and H-2 (methods:174-175, "tie our implementation"); see §2b.

### Minor

- **M-1. 2507.02915 and 2609.32481 scope statements** (rw:75-77 and rw:219-220); see §1c. The outline at `docs/paper/outline.md:87` shares the "images only" error.
- **M-2. methods:223-224 "single rule ... at least 12 tokens".** 03:167-173 says ⌊L/p⌋ ≥ **min(12, L)**, and PenDigits has only 8 timesteps per channel, so it has 8 tokens, not at least 12. Also, 01:94-100 says the three primaries' patch sizes are binding individually, and R3 is the generic rule for alternates that happens to reproduce them. Say "reproduces all three primaries" rather than "a single rule".
- **M-3. methods:628-629.** C4 is dataset-level (07:1204 "one number per dataset"; 04:286 lists the level as "cell", which is itself a spec inconsistency: it ties across backbones). The sentence "C4 and C5 are the comparisons that bear on μ's backbone-aware axis" is right only for C5. Say "C5 is the comparison that varies with the backbone; C4 ties across a dataset's three backbones like C1–C3".
- **M-4. methods:529-530.** The 3,072 figure is the anchor's N and the anchor does not enter θ*. For primary cells N ranges from 16 to 1,024. The wording is inherited from 04:763-766 and prereg:555-557, so fix it there as well.
- **M-5. H-3 to H-6** in §2b (clean-room framing, present-tense freeze description, "impossible", "whatever the data").
- **M-6. methods:652-654.** "each was measured on the oracle fixture" is not true of V7 and V8, which 07:1897-1900 mark "n/a" on the fixture. The sentence's own exception ("all but V1 and the two sampling differences") covers them, so only the word "measured" is loose.
- **M-7. methods:175-180 gate-3 summary.** It omits that SpeechCommands shrinks A→B→C inside each level before a tabular slot is dropped, and the 2-point-sweep level (05:497-505). The draft says "after SpeechCommands has been subsampled", which is faithful in order. A fuller sentence is optional.
- **M-8. Word-level echoes.** rw:318 "three pre-registered hypotheses" should be "studies" (2611.05577). rw:204-205 "collapsed" should be "fell abruptly" (2610.35766).
- **M-9. rw:240 "the classic estimators above also need labelled target data".** Plausible and standard, but the LEEP and Task2Vec abstracts do not say it (Task2Vec says "given a dataset with ground-truth labels", which covers it; LEEP's abstract is silent). Fine to keep. If the project wants strict abstract-only support for every clause, soften or cite the body.
