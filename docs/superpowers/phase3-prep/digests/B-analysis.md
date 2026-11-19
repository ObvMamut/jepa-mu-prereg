# Phase-3 prep digest B: the analysis stack

**Scope.** This digest covers:
- `analysis/results_io.py` (05 §6; closure register D04, D05, D06);
- `analysis/stats.py`;
- the per-cell benefit (prereg §10.4);
- `analysis/scorecard.py` (H1–H5, the global gate, the controls, multiplicity, `--interim`);
- `expected_rows` (D24);
- the paper's tables and figures.

**Authority** follows the brief: the prereg and `research/*` outrank `docs/architecture/0x`, and Phase-2 rulings bind.

**Provenance.** Every number in §6 was computed on the CPU in scratch:
`/tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/phase3-prep/B/`
(scripts `s1_basics.py` to `s8_float.py`, run with `CUDA_VISIBLE_DEVICES=`). The directory is tmpfs, so the tests must embed the values.

**Abbreviations.** pr = `prereg/preregistration.md`; 04/05/06 = `docs/architecture/0x-*.md`; CR = the Phase-2 closure register; P2d-0x = the Phase-2 digest for 0x; MC = Monte Carlo; BA = balanced accuracy.

## 0. Headline findings (bad news first)

1. **H2 can flip between pass and falsified depending on how the bootstrap strata are read (G1).** "positives and negatives resampled separately" (pr:1911) can mean the *true* classes (benefit > 0) or the *predicted* classes. In a worked 6-cell domain with BA = 0.75, the lower bound is 0.500 under true-class strata and 0.700 under predicted-class strata, so two such domains give H2 **falsified** under the first reading and **pass** under the second. The text favours true-class strata. → user.
2. **The draw order inside a bootstrap replicate is not pinned, and at a knife edge it decides H1 (G2).** pr:1879–1881 pins the key, B, "replicates outermost" and the domain order, but not the order of the dataset, run and probe draws. On one synthetic grid, two honest orders give pooled lower bounds of −0.00218 (**falsified**) and +0.00932 (**pass**); the MC SD of that bound is about 0.009. H2 has the same lottery: one configuration counts toward falsification in 12–14% of streams. Pin the order in code and have the user confirm it before any grid data exist.
3. **"With probe seeds nested" (pr:1855) disagrees with 04:831–833, which mentions only training seeds (G3).** Resampling probe seeds or not flips a synthetic H1 between pass (+0.00619) and falsified (−0.00535). The prereg wins.
4. **A cell with a missing run has a rule only for H2 (G4).** Keeping it (with n_P = 2) or dropping it moves a TS ρ_dom from 0.567 to 0.381, across the 0.5 threshold. → user.
5. **H3's v̄ is ambiguous by a factor of about 8.6 (G5).** The candidates are Var*(d\*) and Var*(Δ\*)/s²_pooled. On one synthetic grid, H3 is "not estimable" under the first and "falsified" under the second.
6. **05 §6's `results.csv` still cannot hold the audit trail (carried over from Phase 2).** The LR selection has no column, `balanced_acc` is undefined, and the dedupe key lacks `metric`, so the two retrieval rows collide. Two conflicts are new: `hard_ceiling` verbatim (05:1118) versus mapped to `epoch_cap` (ledger:149), and the degenerate flag on rows (05:1015) versus in `flags.csv` (P2d-06).
7. **The percentile CI and resolvability disagree by design.** In test cell T4, the percentile CI [0.888, 3.850] excludes 0, but the hybrid interval [−0.269, 4.974] does not. Code that tested resolvability on the percentile CI would get H2 silently wrong. A test pins this.
8. **μ comes from `prereg/predictions-v1.csv` (pr:1890), not from `cells.csv` (05:1088, 05:1169).** The scorecard hash-checks the file and asserts that `cells.csv` agrees.
9. **Verified good news.** The filed θ\* and `h2_predicted_positive` reproduce exactly. The one-sided exclusion cannot fire for any of the three possible tabular drops. Rank ρ and BA hit their thresholds exactly in floating point. "Anchor OK" reduces to "all 3 P-seed slopes > 0". `expected_rows` totals 4,884 (4,290 after a drop). `LockedCsv` already implements D06.
10. **Compute.** The analysis costs minutes of CPU (§7). The Phase-3 build costs 0 GPU, and the schema additions add no GPU work.

## 1. Requirements (values verbatim, with source)

**Inputs**

- **R1. Cells.** "24 = 3 backbones × 8 datasets: TS 9, audio 6, tabular 9. After a gate-3 tabular drop, 21 … every per-domain statistic runs on its domain's actual cells. Spearman ties take average ranks" (pr:1850–1853).
- **R2. μ.** "μ is read from `predictions-v1.csv` as filed" (pr:1890). The file has 77 rows (24 primary, 33 alternate, 3 anchor, 17 smoke), joined on `cell_id` = `{dataset}__{backbone}`. T_b is the column `pred_factor_scalar`: B1 8.87983741426, B2 27.0868267037, B3 13.416195077. Anchor and smoke rows have an empty θ\* and an empty prediction.
- **R3. Scorecard inputs.** The scorecard reads "only `results.csv`, `cells.csv`, `mediators.jsonl` and the frozen thresholds" and emits `results/scorecard.md` (05:1168–1171). The L1 early-rank slope is not a column (05:1123–1126 hold only `rank_slope_e1`), so it is recomputed from `mediators.jsonl`.

**Per-cell benefit (pr §10.4)**

- **R4. Accuracy and Δ.** "acc(r) = the mean over its 3 probe seeds of run r's top-1 test accuracy"; "Δ_cell = mean over the 3 Arm P seeds of acc − mean over the 5 Arm S seeds of acc (percentage points). No seed is ever dropped." (pr:1782–1784).
- **R5. Effect size.** "d_cell = Δ_cell / s_pooled, with s_pooled = sqrt(((n_P − 1)·s_P² + (n_S − 1)·s_S²) / (n_P + n_S − 2)), n_P = 3, n_S = 5". The sensitivity column J(6) "= 0.8686 (the usual approximation would give 0.8696)" (pr:1785–1789).
- **R6. CI.** "a two-stage cluster bootstrap, B = 10,000 (resample training seeds per arm, then each resampled run's probe seeds), percentile 95% CIs for Δ and d … reported for every cell" (pr:1790–1792).
- **R7. Hybrid interval** (pr:1793–1805). "per arm, the variance of the bootstrap arm means is rescaled by n/(n − 1)"; "SE(Δ̂) is the square root of the two rescaled variances' sum"; the interval is "Δ̂ ± t₀.₉₇₅,df · SE", with the Welch df "on the per-run means"; the test is "excludes 0, strictly". Columns: `delta_se`, `delta_df`, `delta_hybrid_lo`, `delta_hybrid_hi`.
- **R8. Incomplete cells and Δ_fix.** "A cell without a complete seed set … is **not resolvable** and stays in the 24 (or 21) denominator" (pr:1813–1815). "Δ_fix = (Arm P seed 0 at H_fix) − (the mean of the 5 Arm S primaries), reported as a point estimate" (pr:2006–2008).

**Bootstrap mechanics**

- **R9. Nesting and B.** "within-cell inference resamples training seeds, with probe seeds nested. B = 10,000, except B = 2,000 for H3" (pr:1854–1855).
- **R10. Streams.** Each analysis uses `SeedSequence([20261118, 900, analysis_id])` (pr:1857). The ids (pr:1862–1872): 1 per-cell, 2 H1, 3 H2, 4 H3, 5 H4, 6 H5, 7 `frac_unstable_eq`, 8 retrieval null (keyed `[…,8,cell_position,seed_index]`), 9 anchor OK. Ids 1 and 9 append the cell position in `results/cells.csv` (pr:1874–1878).
- **R11. Draw order and conventions** (pr:1879–1886). "Every other analysis draws one stream, in a fixed order: replicates 0…B − 1 outermost, and inside each replicate the domains in the order TS, audio, tabular". The disattenuation splits and the leave-one-out ranges "draw nothing". Percentiles use `method="linear"`. "a dataset drawn twice gets independent seed resamples". CIs are "conditional on the fixed test sets".
- **R12. Spearman.** "the Pearson correlation of average ranks (ties averaged), never the 1 − 6Σd² shortcut" (pr:1889–1890).

**H1 (confirmatory)**

- **R13. Statistic.** "ρ_pooled = (9·ρ_TS + 6·ρ_AU + 9·ρ_TAB)/24, or (9·ρ_TS + 6·ρ_AU + 6·ρ_TAB)/21 after a drop", with a nested cluster bootstrap "(datasets within domain, training seeds within cell), percentile 95%" (pr:1892–1895).
- **R14. Verdicts** (pr:756–762). **Pass:** "ρ_dom ≥ +0.5 in at least 2 of the 3 domains, **and** … a lower bound > 0". **Falsified:** "the pooled CI's lower bound is ≤ 0, **or** ρ_dom ≤ 0 in at least 2 of the 3 domains". **Not supported:** otherwise.
- **R15. Undefined Spearman** (pr:764–780). In a replicate, the domain is dropped and the weights are renormalized. On the full data, it is "undefined" and meets neither clause, and the pooled point uses the defined domains, renormalized. With no defined domain, H1 is "not supported".
- **R16. Leverage (report only).** The leave-one-dataset-out min and max. For audio, the values lie in {−1, −½, ½, 1} (pr:1896–1901).

**H2 (confirmatory)**

- **R17. Prediction.** "predicted positive iff its `frac_unstable` ≥ θ\*_dom … filed in §6.1 and never recomputed" (pr:965–967). θ\* is ts 0.984649658203, audio 0.999226768812 and tab 0.874209933811 (pr:1266–1270).
- **R18. Balanced accuracy.** BA = "½·(TPR + TNR) with 'benefit > 0' as the positive class". The CI is "a stratified bootstrap over resolvable cells (positives and negatives resampled separately), 95% percentile" (pr:1909–1912). 04:1003–1004 adds "preserving both strata".
- **R19. Exclusion and scoring** (pr:972–985). **Edge rule:** "a domain whose resolvable cells are all one *true* sign … is excluded". **One-sided exclusion:** excluded iff its "filed predictions over its post-G3 grid cells … are all one class". **One predicted class among the resolvable cells:** "scored as filed: balanced accuracy 0.5, CI {0.5}". **Scored:** not excluded "and has ≥ 6 resolvable cells".
- **R20. Verdict order** (pr:986–999): (1) **underpowered** if "fewer than 12 of the 24 (or 21) cells are resolvable, or fewer than 2 domains are scored"; (2) **falsified** if "the balanced-accuracy CI's lower bound is ≤ 0.5 in at least 2 scored domains"; (3) **pass** if "every scored domain has balanced accuracy ≥ 0.75"; (4) **not supported** otherwise. The 12 is absolute. An excluded domain counts toward neither side, but its resolvable cells count toward the 12.

**H3, H4, H5 (secondary)**

- **R21. H3** (pr:1059–1067, 1915–1921; 04:1154 joins (a) and (b) with "AND"). σ²_B = (MS_B − MS_BC)/n_D, σ²_D = (MS_D − MS_BC)/n_B, σ²_BC = MS_BC − v̄, with "v̄ the mean within-cell seed variance of d"; negative components are set to 0 and reported. **(a)** passes at share ≥ 0.60, is falsified if σ²_BC > σ²_B + σ²_D, and is "not estimable" if all components are ≤ 0. Bootstrap: full-pipeline, B = 2,000, conditional on the datasets. **(b)** The descending order of T_b must equal that of α̂_b; "a float tie is a mismatch". "While H1 holds" means H1 passes.
- **R22. H4** (pr:1071–1103; 04:1155 gives the pass as "L1: ρ ≥ +0.7 in all 3 domains; mediation inequality holds per domain"). **L1** fails iff ρ < 0.4 or the lower bound is ≤ 0 (checked first), holds iff ρ ≥ 0.7, and is otherwise indeterminate. **L2** mirrors L1. **Mediation:** |ρ(traj, d)| ≥ |ρ(μ, d)| − 0.1; a domain is "uninformative" if |ρ(μ, d)| < 0.1; "consistently beating" means every informative domain, with ≥ 2 informative domains. **Anchor OK:** both anchor cells' slope CIs (id 9) lie above 0. For undefined replicates the percentile is taken over the defined replicates, and the number dropped is reported.
- **R23. H5** (pr:1107–1110, 1584–1607; 04:1095–1128). "Δρ_c = ρ_pooled(μ) − |ρ_pooled(c)|"; the paired bootstrap's "one-sided 90% lower bound is the 10th percentile". **Falsified** iff any lower bound is ≤ 0; **pass** iff every control has Δρ̂ ≥ 0.10 and a lower bound > 0; otherwise **not supported**. **Paired drop:** an undefined domain is dropped for both μ and the control (C4 is constant, 1024, in audio). A replicate with no defined domain is discarded and counted. C3 comes from `c3_mst_slope`. "C6 is recomputed inside each replicate from the same resampled Arm P seeds as d".

**Global gate and multiplicity**

- **R24. Global gate** (pr:1902–1908; secondary). The global Spearman, with threshold "≥ 0.7" (04:1157), and its disattenuated value ρ_obs/√R̂, where R̂ = 2r̄/(1 + r̄) over "30 pinned disjoint seed splits … 1P+3S | 2P+2S". "R̂ ≤ 0 means 'not estimable'"; |ρ_disatt| > 1 is "reported as is and flagged".
- **R25. `frac_unstable_eq`.** "within-domain Spearman with d, with a bootstrap CI alongside (`analysis_id` 7) … no confirmatory status and no threshold" (pr:1924–1932).
- **R26. Multiplicity.** "The confirmatory family is exactly {H1, H2} … no alpha spending … The abstract claims a positive result only if H1 **and** H2 both pass" (pr:1933–1944).

**Storage and outputs**

- **R27. `results.csv`** (05:1081–1131). Append-only and tidy; "Derived quantities … are **never stored**". Dedupe key `(run_id, endpoint, probe_seed, layer, checkpoint)`; "a second write of an existing key is an error". 32 columns, with 13b `checkpoint` `primary|hfix`. Enums: metric `top1_acc|balanced_acc|mrr`; status `ok|flagged_degenerate|excluded_prereg`; stopped_by `plateau|epoch_cap|compute_cap|hard_ceiling|diverged|max_steps|manual`. Only `results_io` appends, under `results/.lock` (06:450).
- **R28. The tree and the interim.** The tree is "evaluated **once, after P7**" (05:1168), with its rows at 05:1175–1182. `--interim` "stamps every output `READ-ONLY INTERIM — thresholds frozen at prereg-v1`" (05:1171–1173). The P2 interim is the "within-domain Spearman and sign table … written to the gate ledger", and "nothing downstream … may change" (05:895–899).
- **R29. Deliverables and endpoints.** Deliverables (04:1206–1218): `results/grid.csv` (per cell, arm, seed and probe seed, with the "probe LR chosen" and the degeneracy flag), `benefit.csv`, `predictors.csv`, `scorecard.md`. kNN is "ranks only … feeds only the within-domain Spearman of a kNN-based benefit column" (04:160–164). The attentive probe is "the domain-mean of (attentive − linear) … never an input to H1–H5" (04:166–174).

## 2. Existing code (merged interface) and what must change

**Frozen code stays untouched.** Nothing in `frozen_paths()` (`mu/verify.py:170`) changes. The analysis imports nothing from `jepa_mu.mu.*`: μ comes from the CSV, and `jepa_mu.mu.predict` is never imported.

**`utils/store.py`: reuse as is (D06 is already done).** `DuplicateKeyError(RuntimeError)` (:31); `LockedCsv(path, columns, key, lock=None)` (:35/:38) with `volatile = ("timestamp_utc",)`; `read() -> list[dict[str,str]]` (:123) under `LOCK_SH`. `append(rows) -> int` (:75) runs under `flock(LOCK_EX)`: it repairs a torn tail with `repair_tail` and checks the header; a key with identical masked bytes is skipped and differing bytes raise `DuplicateKeyError`; the batch is all-or-nothing, one `write_all` plus `fsync`. `results_io` wraps it and adds no second lock path.

**`utils/log.py`.** `format_cell` (:238): None/NaN → "", floats via `repr`, newlines rejected. Also `encode_csv_line` (:258), `decode_csv_lines` (:272), `rows_as_dicts` (:277), `repair_tail` (:148), `atomic_write_bytes` (:100). `utc_now()` (:65) gives `2026-11-19T01:02:03.456Z`, which matches 05 row 2.

**`runner/plan.py`.**
- `RUN_ID_RE` (:56) is `^(p[0-7])-([a-z0-9]+)-(b[123])-(jepa|sup|rand)-s([0-4])(?:-(lrA|lrB|lrC|mulo|muhi|shape))?$`. `RunId` (:62) has `.cell_id`; `parse_run_id` is at :90.
- `_prediction_table` (:100) is private; `prediction_rows` (:117) returns only the `cell_id`s.
- `grid_cell_positions` (:131) is called on `GRID_CELLS_PRE_G3` (:155) only. Positions printed in scratch: adult 0–2, audiomnist 3–5, cifar100 b1/b3 6–7, elecdev 8–10, forda 11–13, helena 14–16, jannis 17–19, pendigits 20–22, sc35 23–25.

**`eval/linear_probe.py` (the source of G11's 12 rows).** `ProbeResult(chosen_lr, val_correct: Mapping[float, tuple[int,int,int]], n_val, test_correct, n_test)` (:167). `select_lr` (:178) picks the largest summed correct count, ties to the smaller LR. `run_protocol(z, y, n_classes, key, *, use_test, threads=None)` (:205). `eval/protocol.py` holds `PROBE_LRS = (3e-4, 1e-3, 3e-3)`, `PROBE_SEEDS = (0, 1, 2)` and `LAYER`.

**`mediators/snapshots.py`.** `trajectory_summary(snaps, spe)` (:199) returns `early_rank_slope` (for L1), `one_epoch_slope` (C6) and `realized_unstable_count`. The scorecard reads `runs/{id}/mediators.jsonl` the way `analysis/p1.py:280` `_read_snapshots` does, and asserts `one_epoch_slope == rank_slope_e1`.

**Other code.**
- `runner/run.py:230–243`: `STATES` is already the D04 state enum, so that item is done.
- `analysis/p1.py` is the pattern to follow: the docstring is the spec, private readers raise on a missing column (`_read_csv` :221), and verdicts are frozen dataclasses (`G2Verdict` :607, `g2_verdict` :680).
- `utils/seeding.py`: `ROOT = 20261118` and `seed_sequence` (:77) are for training only. The analysis keys are new: `stats.analysis_rng(aid, *extra)`.

**Change.** Add an analysis-side `load_predictions()` that checks the sha256 against the pr §19 manifest line, which `tests/test_prereg.py:225–237` already pins. The consumer owns the hash check, and `plan._prediction_table` is private, so the analysis side is the right place.

**Phase-2 digests: what is stale (re-verified).**
- P2d-04 D24's counts (81/30/2,004) cover test rows only. With validation rows they are 198/66/4,884 (T15).
- P2d-05 `expected_rows(run, *, in_grid)` lacks the attentive stage (G15).
- P2d-05 D04 ("Arm S ceiling → `epoch_cap`") is stale, because 05:1118 now enumerates `hard_ceiling` (C5).
- Still valid: the P2d-04 §1.8 API `cell_benefit(acc_p, acc_s, cell_position, *, b=10_000)` and its per-cell draw order (adopted in G2), and P2d-04 G14's "file both variances" (G5).

## 3. Conflicts between sources, and their resolution

- **C1. The dedupe key.** The key (05:1093) lacks `metric`, yet every retrieval run writes an `mrr` row and a `top1_acc` row under the same five-tuple (05:1114). → Add `metric` (D04; P2d-05).
- **C2. `balanced_acc`.** It is in the enum (05:1114), but no endpoint produces it; H2's BA is a derived domain statistic, which R27 forbids storing. → Drop it from the validator.
- **C3. The LR selection.** 04:1206 asks for the "probe LR chosen", but the choice derives from validation accuracies that 05 never stores, so it cannot be audited. → Add `probe_lr` and `val_top1_acc` (G11).
- **C4. The source of μ.** pr:1890 reads μ from `predictions-v1.csv`; 05:1088 and 05:1169 read it from `cells.csv`. → The prereg wins; assert that the `cells.csv` copies are string-equal.
- **C5. `hard_ceiling`.** 05:1118 has it in the `stopped_by` enum, fixed "so that P1's `train_summary.json` files already use it" (05:1480–1484). Ledger ruling 16a c2b (ledger:149) says "results.csv maps it to epoch_cap". → Store it verbatim: 05 §6.2 is the schema, a raw table should not relabel a measurement, and the ledger itself prices the mapping at "one mapping line". **Controller to confirm**, since two binding Phase-2 texts disagree.
- **C6. Where the degenerate flag lives.** 05:1015 puts `status=flagged_degenerate` in `results.csv`; P2d-06 and audit-05/06 item 22 use an append-only `results/flags.csv`. → Put it on the retrieval rows (G12).
- **C7. Probe seeds in the nested bootstrap.** 04:831–833 says "training seeds within each cell"; pr:1855 says "with probe seeds nested". → The prereg wins (G3).
- **C8. The paper's per-domain H3 shares.** `docs/paper/outline.md` F6 plans "one bar per domain + pooled", but the prereg defines only the pooled H3a (pr:1059–1064), and per-domain shares at n_D = 2–3 are not meaningfully estimable. → Label them exploratory, or drop them. The "seed error" bar is v̄, not a share.
- **C9. `grid.csv` and `benefit.csv` (D05).** 04:1206–1218 lists both; 05:1081–1089 has only `results.csv` and stores nothing derived. → Both are derived exports, regenerated atomically from `results.csv` on every scorecard run and never read back as input.
- **C10. Row count.** 05:1083 says "~1,500 rows"; with validation rows there are 4,884. → Harmless and stale; fix it at the next edit of 05.

## 4. Gaps

Tags: `[frozen-reading → user]` means the frozen text admits two readings that can move a verdict or a reported CI, so the user rules before any grid data exist. `[engineering]` means a build choice with no scientific freedom.

**G1. H2 strata: true class or predicted class** `[frozen-reading → user]`

*Question.* In "positives and negatives resampled separately" (pr:1911), are the positives the cells with benefit > 0, or the cells predicted positive?

*Worked disagreement.* A scored domain has 6 resolvable cells, with predictions `[0,0,1,1,0,0]` and true signs `[1,0,1,1,0,1]`. Then TPR = 2/4, TNR = 2/2 and BA = 0.75.
- **True-class strata.** The bootstrap resamples the 4 positives (predictions `[0,1,1,0]`) and the 2 negatives. BA\* ≤ 0.5 exactly when no true positive is drawn, which has probability (1/2)⁴ = 0.0625 > 0.025. The lower bound is therefore **exactly 0.500**, and the domain counts toward falsification.
- **Predicted-class strata.** The lower bound is 0.700, and 238 of 10,000 replicates are undefined.

Two such domains give H2 **falsified** under the first reading and **pass** under the second (BA ≥ 0.75 in every scored domain). T9 lists three more such cases.

*Options.* (a) true-class strata; (b) predicted-class strata.

*Recommended ruling.* (a).

*Why.*
- The same sentence names "benefit > 0" as the positive class.
- Only true-class strata keep TPR\* and TNR\* always defined.
- The frozen rule "scored as filed: balanced accuracy 0.5, CI {0.5}" (pr:981–983) is computable only under (a). Under (a), every replicate of a one-predicted-class domain gives BA\* = 0.5. Under (b), one stratum is empty.

*Cost if wrong.* The confirmatory verdict flips. The code change is one function.

**G2. The order of draws inside a replicate** `[frozen-reading → user]` (ids 2–7 and 9)

*Question.* The prereg pins the key, B, "replicates outermost" and "TS, audio, tabular". It does not pin:
- the order of the dataset, P-run, P-probe, S-run and S-probe draws;
- whether an unscored H2 domain consumes draws;
- whether H4's slope and d share P-run indices.

*Worked disagreement for H1* (`s3_h1.py`: synthetic benefits on the filed μ counts, key `[20261118,900,2]`, B = 10,000). Grid 164 has full-data ρ_dom = (0.8333, 0.3714, 0.6333), so 2 of 3 domains are ≥ 0.5, and pooled ρ = 0.6429.
- **Order A** (per cell: P runs, P probes, S runs, S probes) gives a pooled lower bound of **−0.00218, so H1 is falsified**.
- **Order B** (per domain: all P runs, then all P probes, and so on) gives **+0.00932, so H1 passes**.
- For scale, grid 297 under order A at five other keys gives −0.01199, 0.00966, −0.00095, −0.00102 and 0.01122. The MC SD is about 0.009.

*Worked disagreement for H2.* Take n_pos = 1 with TP = 1, and n_neg = 8 with TN = 3, so BA = 0.6875.
- The exact P*(BA\* ≤ 0.5) is 0.02328. The lower bound reaches 0.5 only if at least 251 of the 10,000 replicates do.
- That happens in **12.1%** of streams (exact binomial); MC over 300 keys gives 14%.
- The pinned key gives 233 such replicates, so a lower bound of 0.5625.

So "falsified" versus "not supported" can rest on the draw order.

*Recommended ruling.* Pin the following in code and in the scorecard header.
- **One resample function for every cell**, `resample_cell(rng, cell)`, drawing in this order: `ip = integers(0,3,3)` (P runs), `jp = integers(0,3,(3,3))` (P probes), `iS = integers(0,5,5)` (S runs), `jS = integers(0,3,(5,3))` (S probes). This is P2d-04 §1.8's analysis-1 order.
- **Ids 2, 5, 6 and 7.** In each replicate and each domain, draw `pick = integers(0,n_ds,n_ds)` over the datasets in byte order. Then, for each copy in pick order, call `resample_cell` on its cells in b1, b2, b3 order.
- **Id 4 (H3)** draws no datasets. It calls `resample_cell` on every grid cell, in domain order and then `cell_id` order.
- **Id 3 (H2).** In each replicate, every domain whose BA is defined (not excluded, both strata non-empty) draws, scored or not. It draws the positives with `integers(0,n,n)`, then the negatives, each in `cell_id` order.
- **Id 9** draws `integers(0,3,3)`.
- **H4 and H5.** The slope, C6 and d reuse the same `ip`.

Also report, at no extra randomness, the order-statistic band around each decisive bound: sorted indices [219, 281] at 2.5%, and [941, 1059] at 10% (H5), for B = 10,000. Flag "MC-fragile" (report only) when the threshold falls inside the band.

*Why.*
- Reproducibility across implementations is the stated reason for R11.
- Reusing analysis 1's order means one resample code path for every analysis.
- The band makes a knife edge visible.

*Cost if wrong.* A few lines, if the change is made *before* the data exist. Changing the order afterwards is indistinguishable from shopping for a seed.

**G3. Probe-seed resampling in the nested analyses** `[frozen-reading → user]`

*Question.* Does "with probe seeds nested" (pr:1855) bind ids 2–7? 04 §7.2 names only training seeds.

*Worked disagreement.* On grid 297 (ρ_dom 0.80, 0.66 and 0.58), two-stage resampling (A) gives a lower bound of **+0.00619, so H1 passes**. Holding the run means fixed (C) gives **−0.00535, so H1 is falsified**. On grid 164, A gives −0.00218 and C gives +0.01972.

*Options.* (a) two-stage everywhere; (b) training seeds only outside analysis 1.

*Recommended ruling.* (a). The prereg outranks 04, and analysis 1 already does this.

*Cost if wrong.* A knife-edge flip of H1.

**G4. A cell with an incomplete seed set, outside H2** `[frozen-reading → user]` (Phase-2 G15, still open)

*Question.* Q1 rules only for H2. What is d for such a cell in ρ_dom, ρ_pooled, H3's balanced layout, H4, H5 and the global gate?

*Worked disagreement.* In TS, the μ ranks are 1–9 and the d ranks are `[1,3,7,5,6,2,8,4,9]`.
- Keeping the 9th cell, with d from n_P = 2 (s_pooled on 5 df), gives ρ_TS = **0.566667**.
- Dropping it gives **0.380952**.

With audio ≥ 0.5 and tab < 0.5, H1 *passes* under "keep" (if the lower bound is > 0) and is *not supported* under "drop".

*Options.*
- (a) Keep the cell, with d from the available runs.
- (b) Drop it from every rank statistic. The weights count the cells used, and in a replicate the dataset contributes its complete cells only.
- (c) Do not score H1.

*Recommended ruling.* (b).
- d_cell is defined with n_P = 3 and n_S = 5 pinned (pr:1786), so an incomplete cell has no d as defined.
- Report its partial Δ and d, labelled "incomplete".
- For H3, compute the MS values without the cell and disclose it, or report "not estimable" if the user prefers.

*Cost if wrong.* A threshold flip. The case is rare: a run fails only if it cannot be resumed.

**G5. H3's v̄, "the mean within-cell seed variance of d"** `[frozen-reading → user]`

*Options.*
- (R1) Var*(d\*), the analysis-1 bootstrap variance of d;
- (R2) Var*(Δ\*)/s²_pooled, the audit-04 F-B4 form;
- (R3) an analytic variance.

*Worked disagreement* (`s5_h3.py`: a 3 × 8 synthetic grid, keys `[…,1,pos]`). The mean squares are MS_B = 0.447819, MS_D = 1.106164 and MS_BC = 1.490517.

| Reading | v̄ | Components | H3 |
|---|---|---|---|
| R1 | 3.089428 (median 2.07, max 11.0) | all ≤ 0 | **not estimable** |
| R2 | 0.359567 | σ²_BC = 1.13095 | **falsified** |

In the T4 cell, the two variances differ by a factor of 3.4. The reason: d\* = Δ\*/s\*, and s\* has only 6 df, so R1 also absorbs the denominator's noise and has a heavy tail.

*Recommended ruling.* (R2).
- The model's error term is the sampling noise of the cell mean, on the d scale.
- Under R1, a single cell whose s\* collapses drives σ²_BC negative.
- File both `var_d_boot` and `var_delta_boot` in `benefit.csv` (P2d-04 G14).
- Inside the B = 2,000 replicates, hold v̄ at its full-data value: it is the "known error stratum" (pr:1915–1916).

*Cost if wrong.* A secondary verdict flips. H1 and H2 are untouched.

**G6. H3's overall verdict** `[frozen-reading → user]`

*Recommended ruling.*
- **Pass** iff (a) passes AND (b) matches in ≥ 2 of 3 domains (04:1154, "AND").
- **Falsified** iff σ²_BC > σ²_B + σ²_D, OR (≥ 2 domains mismatch AND H1 passes).
- **Not estimable** iff every component is ≤ 0 and (b) does not falsify.
- **Not supported** otherwise, mirroring H1 and H2.

*Cost if wrong.* The label on a secondary hypothesis.

**G7. H4's overall verdict** `[frozen-reading → user]`

*Recommended ruling.*
- **Pass** iff L1 holds in all 3 domains AND, in every domain, the mediation inequality holds or is uninformative. Uninformative counts as holding, because the gloss says it "then holds automatically" (pr:1042–1043).
- **Localizing outcomes, per domain:** L1 fails → scoping null; L1 holds and L2 fails → mechanism null. The "μ consistently beats" flag follows R22.
- **Tree rows** (05:1175–1182) overlap. Report every row whose condition holds (an engineering choice).

*Cost if wrong.* The label on a secondary hypothesis.

**G8. `frac_unstable_eq`** `[frozen-reading → user]` (already pr §16.4 item 11)

*Recommended ruling.* Report the per-domain Spearman with d and the pooled 9/6/9 value, each with a CI from id 7 in G2's order. No threshold.

*Cost if wrong.* Nil.

**G9. kNN and attentive benefit** `[engineering]`

Report point estimates only. No analysis_id exists for these CIs, and drawing randomness without a frozen id is exactly what pr:1858–1859 forbids.
- **kNN:** a d column for each k ∈ {10, 20, 200}, plus its within-domain Spearman against linear d.
- **Attentive:** the domain mean of (attentive − linear) for P seed 0.

**G10. Degenerate denominators** `[engineering]`
- When s\*_pooled = 0, set d\* = copysign(inf, Δ\*), or 0.0 if Δ\* = 0. Ranks handle ±inf.
- `pctl` raises on a NaN result rather than propagating inf − inf.
- A hybrid interval with SE = 0, or with an undefined df, makes the cell unresolvable, and it is labelled so.
- Compute the split halves' s_pooled from sums of squares, never from `np.var(ddof=1)` on a one-run half, which returns NaN. The 1P half uses sqrt(SS_S/2) (T13).

**G11. Schema additions (D04)** `[engineering]`

- *Columns and key.* Add `probe_lr` as the 33rd column, keeping 05's 32 in their order. The key becomes `(run_id, endpoint, probe_seed, layer, checkpoint, metric, probe_lr)`.
- *New metric `val_top1_acc`.* Each probed checkpoint, linear or attentive, writes 9 validation rows (3 LRs × 3 seeds, `value` = correct/n_val, `n_test` holding n_val) and 3 test rows (`probe_lr` = the chosen LR).
- *Batching.* These 12 rows and the 3 kNN rows form one `LockedCsv.append` batch. A re-evaluation then collides on the LR-independent validation keys, so a different chosen LR cannot escape the dedupe.
- *Read-time checks.* The test rows' `probe_lr` equals `select_lr` of the validation rows, and among the `top1_acc` rows the key minus `probe_lr` is unique.
- *Conventions.* `value` is a fraction written with `repr`; Δ in points is ×100 in the analysis, and the verdicts are scale-invariant. Parse with `LockedCsv.read()` and Python `float()`, or with pandas `float_precision="round_trip"`, because the default pandas parser does not round-trip `repr`. `rand` run_ids are `p7-…`. `realized_unstable_count` is a nullable int.

*Cost if wrong.* A change after the first row has been written is a migration of an append-only file. Decide before P2.

**G12. Where the degenerate flag lives** `[engineering]` (resolves C6)
- A flagged P run's retrieval rows carry `status=flagged_degenerate`, with the reason in `note`.
- A cell is flagged iff at least one of its P runs is flagged (P2d-04 G17).
- *Why rows, not `flags.csv`.* The audit is per run (id 8) and known when the rows are written. `flags.csv` existed only for a flag added afterwards.
- The analysis never filters on `status`: flagged cells stay in (04:842). A test checks that `read_results` returns every status.

**G13. `hard_ceiling`** `[engineering]` (resolves C5). Store it verbatim until the controller confirms.

**G14. `--interim`** `[engineering]`

- *What it computes.* The same code, over the cells whose expected rows are complete: the per-cell benefit table (id 1 is keyed per cell, so these CIs equal the final ones), the sign and resolvability table, and ρ_dom for every complete domain. The P3 interim may print ρ_pooled over TS and audio as "interim, not a verdict".
- *What it writes.* `results/interim/{phase}-{utc}.md`, stamped. It never writes `scorecard.md` and evaluates no H1–H5 verdict; the CLI refuses `--interim` together with an output path of `scorecard.md`.
- *Why.* An interim peek must stay "powerless" (05:897–899).

**G15. `expected_rows` (D24)** `[engineering]`
- *Signature.* `expected_rows(run: RunId, *, in_grid: bool, stage: Literal["gate","final"]) -> frozenset[tuple]`; the tuples are dedupe keys.
- *Rows per run.* Every probed checkpoint (`primary`, plus `hfix` for P seed 0): 12 linear + 3 kNN. Every P primary: 2 retrieval. P seed-0 grid primaries: 12 attentive, at `final` only. `rand` runs: the primary only.
- *Use.* `missing_rows(results, runs)` drives the gate checklist (05:1003) and the GC rule (06:1210).

**G16. Thresholds as constants** `[engineering]`. All thresholds and θ\* strings live in `analysis/frozen.py`. A test parses each value out of pr §5 and §6.1 and compares it, in the style of `tests/test_prereg.py:174`.

**G17. The full-data H1 point with an undefined domain** `[engineering]`. This is already ruled (pr:770–780). Implement one `pooled(rhos, weights)` and use it for both the point estimate and the replicates.

## 5. File map and tasks

```mermaid
flowchart LR
  E[eval path, digest A] -->|append batches| RIO[results_io.py]
  RIO --> RC[(results/results.csv)]
  PR[(predictions-v1.csv, sha-checked)] --> SC
  MJ[(runs/*/mediators.jsonl)] --> SC
  RC --> BEN[benefit.py] --> SC[scorecard.py]
  ST[stats.py] --> BEN & SC
  SC --> OUT[(scorecard.md, benefit.csv, grid.csv, predictors.csv, interim/)]
```

All new files go in `src/jepa_mu/analysis/`.

| File | Contents |
|---|---|
| `results_io.py` | `COLUMNS` (33), `DEDUPE_KEY` (7), `row_id`, `validate_row`, `append_rows`, `read_results`, `stage_rows` / `commit_staged`, `expected_rows`, `missing_rows` |
| `frozen.py` | the thresholds, the θ\* strings, `T_B`, and `load_predictions()` (sha-checked) |
| `stats.py` | `rank_avg`, `spearman`, `pctl`, `analysis_rng`, `resample_cell`, `hedges_j`, `welch_df`, `balanced_accuracy`, `stratified_ba`, `ems_decomposition`, `spearman_brown`, `order_band` |
| `benefit.py` | `CellBenefit`, `cell_benefit`, `delta_fix`, and the exports `benefit_table` and `grid_table` |
| `scorecard.py` | `h1`, `h1_leverage`, `global_gate`, `h2`, `h3`, `h4`, `anchor_ok`, `h5`, `frac_eq`, `tree_paths`, `render`, and the CLI `python -m jepa_mu.analysis.scorecard [--interim PHASE]` |

Details:
- `row_id` is sha1-12 of `"\x1f".join(key)`.
- `validate_row` checks the enums, checks the run id with `parse_run_id`, and checks that `cell_id == run.cell_id`.
- `stage_rows` writes to `runs/{id}/rows.csv`.
- `spearman` returns NaN when either input is constant.
- `pctl` is linear and raises on NaN.
- The tests go in `tests/analysis/test_{results_io,stats,benefit,frozen,scorecard}.py`.

**Tasks.** All are test-first and use no GPU. Tasks 6–8 can be coded behind a reading flag until G1–G5 are ruled.

| # | Task | Tests | Waits on |
|---|---|---|---|
| 1 | `results_io` | — | G11–G13 |
| 2 | `expected_rows` / `missing_rows` | T15 | G15; digest C's hfix rule |
| 3 | `stats` | T1, T2, T5, T13, T14 | — |
| 4 | `benefit` | T4, T6 | G5 filing |
| 5 | `frozen` | T11, T16 | — |
| 6 | H1, leverage, global gate | T7, T10, T13 | G2, G3, G4 |
| 7 | H2 | T3, T8, T9, T17 | G1, G2 |
| 8 | H3, H4, anchor OK, H5 | T12, T18 | G5–G7 |
| 9 | interim, render, tree, exports | — | — |

**Cross-digest interfaces.**
- **A (eval endpoints).**
  - `ProbeResult` → 12 rows per probed checkpoint (G11).
  - kNN → 3 rows with `probe_seed=-1`.
  - Retrieval → an `mrr` row and a `top1_acc` row, plus the flag status (G12). Any null percentile goes in `note`, never in a new metric.
  - Attentive → 12 rows, for P seed-0 grid primaries.
  - The eval path calls only `stage_rows` and `commit_staged`.
- **C (grid training).**
  - The checkpoint `hfix`, for P seed 0 only.
  - The denormalized run facts: `epochs_trained`, `stopped_by` (verbatim), `train_gpu_h`, `peak_vram_gib`, `throttle_pct`, `median_sm_clock_mhz`, `config_hash`, `code_commit`, `env_fingerprint`.
  - `mediators.jsonl` with `step`/`epoch_frac` values that `trajectory_summary` accepts.
- **D (gates and queues).**
  - The `cells.csv` positions must equal `grid_cell_positions(GRID_CELLS_PRE_G3)`, even after a tabular *drop*.
  - A tabular *swap* changes the cell ids, so ids 1 and 9 need a pinned position for the alternate (P2d-05 G-16). `seed_cell_int` (`plan.py:158`) raises for cells outside the pre-G3 set.
  - Queue completeness uses `missing_rows`.
  - The G3 ledger records the one-sided check, which never fires (T17).

## 6. Test cases (exact values from CPU scratch)

All values come from `uv run --frozen --offline --no-sync python -I`, numpy 2.3.5, scipy 1.17.1, `default_rng` (PCG64).

**Rank statistics and H1**

- **T1. Spearman with ties.**
  - *Input:* μ = [1,2,2,3,4,4,4,5,6] and d = [0.1,0.5,0.3,0.2,0.9,0.4,0.8,0.7,0.6]. The μ ranks are [1,2.5,2.5,4,6,6,6,8,9].
  - *Expected:* ρ = **0.681005224607**, equal to `spearmanr`. Assert ρ ≠ 0.6875, the value the 1 − 6Σd² shortcut gives.
- **T2. Dataset-level control (ties of 3).**
  - *Input:* c = [3.5]\*3 + [4.2]\*3 + [2.9]\*3 and d = [0.2,0.6,0.4,1.1,0.9,1.3,−0.1,0.3,0.0].
  - *Expected:* ρ = **0.895978670381**. A constant input gives "undefined" (NaN), with no warning.
- **T7. H1 leverage, audio.** Every leave-one-out value is in {−1, −0.5, 0.5, 1}.
- **T10. H1 with an incomplete cell (G4).**
  - *Input:* μ ranks 1–9 and d ranks [1,3,7,5,6,2,8,4,9].
  - *Expected:* **0.566667** with all 9 cells, and **0.380952** without the 9th.
  - *Hand check:* Σd² = 52 in both cases, giving 1 − 312/720 and 1 − 312/504.

**Per-cell benefit**

- **T4. Per-cell bootstrap** (key `[20261118,900,1,9]`, G2 order).
  - *Input:*
    - accP = [[71.20,71.45,71.05],[72.80,72.60,72.95],[70.10,70.35,70.00]];
    - accS = [[69.00,69.30,68.90],[70.40,70.10,70.55],[68.20,68.45,68.05],[69.90,70.05,69.70],[67.60,67.80,67.55]].
  - *Point estimates:* Δ = 2.352222, s_P = 1.323540, s_S = 1.119238, s_pooled = 1.191239, d = 1.974602, J·d = 1.715192.
  - *Percentile CIs:* Δ **[0.887750, 3.850083]**, d **[1.038254, 5.114234]**.
  - *Hybrid:* Var*(mean_P) = 0.396869, Var*(mean_S) = 0.198635, SE = 0.918475, df = 3.740172, t = 2.854192. The interval is **[−0.269282, 4.973726], so the cell is not resolvable**.
  - *For G5:* Var*(d\*) = 1.396607, against Var*(Δ\*)/s² = 0.416505.
  - *Replicate-0 draws:* ip [0,0,0]; jp [[2,2,1],[1,2,2],[0,0,0]]; iS [2,1,4,1,4]; jS [[2,1,0],[2,1,0],[1,2,2],[1,0,2],[0,2,1]].
  - *Equivalences:* `choice(n,n)` == `integers(0,n,n)`, and a (3,3) draw == three size-3 draws.
- **T5. Hedges and Welch.**
  - J(6) = 0.8686266878274125; the approximation gives 0.8695652173913043.
  - With s_P = 1.5 and s_S = 1.0: df = 3.098712 and t₀.₉₇₅ = 3.125855.
- **T6. Edge cases.** A bound exactly at 0 is not resolvable. SE = 0 is labelled unresolvable.

**H2**

- **T3. BA with an unresolvable cell** (TS, filed predictions).
  - *Input:* `elecdev__b3` has hybrid interval (−0.5, 2.2), so it is unresolvable and 8 cells remain.
    - True +: elecdev b1 and b2, forda b2 and b3, with TP = 3.
    - True −: forda b1 and pendigits b1–b3, with TN = 3.
  - *Expected:* BA = **0.75**, and the exact P*(BA\* ≤ 0.5) = 0.11382. At `[20261118,900,3]`, drawing positives then negatives, the CI is **[0.375, 1.0]**.
  - So this domain counts toward falsification *and* meets BA ≥ 0.75. That is why the order in which the verdict rules are checked matters.
- **T8. Strata (G1).**
  - *Input:* predictions [0,0,1,1,0,0] and true signs [1,0,1,1,0,1].
  - *Expected:* true-class strata give a lower bound of **0.5** for every stream (P = 0.0625). Predicted-class strata give 0.70.
- **T9. More G1 cases.**

  | n | predictions | true signs | BA | lower, true-class | lower, predicted-class |
  |---|---|---|---|---|---|
  | 7 | [1,0,1,0,0,0,0] | [1,0,1,0,0,0,1] | 0.8333 | 0.5 | 0.70 |
  | 7 | [1,0,1,1,0,1,1] | [1,0,0,0,0,1,1] | 0.75 | 0.5 | 0.667 |
  | 6 | [1,0,1,1,1,0] | [1,0,1,0,1,0] | 0.833 | 0.5 | 0.70 |
- **T11. The filed predictions reproduce.**
  - The ts and tab medians match exactly. The audio median is 0.9992267688115, against 0.999226768812 filed (a 12-dp print); the classes are the same.
  - 0 of 77 rows mismatch `h2_predicted_positive` under either θ\*.
  - The anchor rows are empty.
  - Predicted positives: TS 5/9, audio 3/6, tab 5/9.
- **T17. The one-sided exclusion never fires.**
  - The full grid is two-sided.
  - Dropping adult leaves [F,F,F,F,T,T]; helena, [T,T,T,F,T,T]; jannis, [T,T,T,F,F,F]. None is all one class.

**Anchor, global gate, H3 and floats**

- **T12. Anchor OK** (key `[20261118,900,9,6]`).
  - *Input:* slopes [0.8, 1.3, 2.1].
  - *Expected:* CI [0.8000000000000002, 2.1]. The lower bound equals the minimum slope, because P(all three draws are the minimum) = 1/27 > 0.025. So "anchor OK" ⇔ all 3 slopes > 0.
  - Compare within 1e-12, not with `==`.
- **T13. Disattenuation.**
  - There are 30 splits. The first is A = (P0; S0, S1, S2) against B = (P1, P2; S3, S4).
  - The half P = [72.0], S = [69.0, 70.4, 68.2] gives d = **2.514474**.
  - r̄ = 0.55 gives R̂ = 0.709677, and ρ_obs = 0.5 then gives 0.593526.
- **T14. Floating point at the thresholds.**
  - For n = 9: over 2,878 permutations with exact ρ = 0.5 (Σd² = 60) and 3,000 with ρ = 0, `corrcoef` on ranks, `spearmanr` and a manual Pearson all return the threshold exactly.
  - No combination with n ≤ 9 whose exact BA is 3/4 computes below 0.75.
- **T18. H3 on the G5 grid.** v̄ = 3.089428 gives "not estimable"; v̄ = 0.359567 gives "falsified" (σ²_BC = 1.13095).

**Rows and thresholds**

- **T15. `expected_rows`** (`s6_expected.py`).

  | Case | Rows |
  |---|---|
  | Final | **4,884** |
  | Per grid cell | 198 |
  | Per anchor cell | 66 |
  | Test rows only | 2,004 |
  | After dropping jannis | 4,290 |
  | Gate stage | 4,596 |

  The final set covers 296 checkpoints and 888 linear test rows. By endpoint: linear 3,552; knn10, knn20 and knn200 296 each; retrieval 156; attentive 288. All keys are unique.
- **T16. Thresholds.** Each constant is parsed out of pr §5 and §6.1 and compared with the code.

**Tests without fixed values**
- The paired drop of audio for C4 gives (9ρ_TS + 9ρ_TAB)/18.
- Audio's C1–C3 take 2 distinct values, so they are constant in any replicate that draws one dataset twice; audio is then dropped from that replicate.
- `read_results` keeps every status.
- `--interim` refuses to write `scorecard.md`.

## 7. Compute

**GPU: 0** for the Phase-3 analysis build and for all of §6. G11's validation rows come from probe fits the eval stage already runs (2,664 linear fits; 04:130), so they add 0 GPU-h. No choice here adds a run, and the 300 GPU-h budget is untouched.

**CPU.** In scratch, a pure-Python B = 10,000 nested H1 bootstrap over 24 cells took 13–14 s. The estimates:

| Step | Estimate |
|---|---|
| H1, H4, H5 (H5's 7 comparisons share replicates) | about 10–15 s each |
| Analysis 1, 26 cells | about 12 s |
| H3 (B = 2,000) | about 5 s |
| H2 | under 1 s |
| **Total** | **under 5 min on one core, no VRAM** |

Vectorized code would make it seconds. The retrieval null (id 8) is digest A's to cost.

## Appendix: what was read

**Read.**
- Brief and README: `digest-brief.md` and the phase-3 `README.md`, in full.
- Prereg: pr:1–135, 700–1186, 1187–1394, 1396–1549, 1550–1700, 1700–1949, 1995–2012, 2060–2110 and 2795–2985; `predictions-v1.csv` in full.
- Research and architecture: RQ:14–80, 191–430; ED:219–306, 520–693; 04:154–175, 224–383, 730–1229; 05:112–170, 560–570, 877–935, 994–1044, 1077–1250, 1478–1486; 06:176–244, 383–467, 1204–1231.
- Phase-2 records: CR:1460–1552; P2d-04:1–120, 299–500; P2d-05:330–470; P2d-06 (a grep for D04); audit-04:160–446, 600–871; audit-05/06:470–500; ledger:149, :160; plan R11 (:64); `docs/paper/outline.md`:86–117, 250–280.
- Code: `utils/store.py`, `utils/log.py` (signatures, :60–75), `utils/seeding.py`, `runner/plan.py`:56–177, `runner/run.py`:230–243, `mu/reader.py` (read only), `mu/verify.py`:170–195, `analysis/p1.py` (index and patterns), `mediators/snapshots.py`:88–215, `eval/linear_probe.py`:167–215, `eval/protocol.py`, `tests/test_prereg.py`:65–110, 174–237.

**Not read.** The rest of pr §11–§15 and §17–§19; 04 §1–§3 except §3.1–§3.2; 02 and 03; the rest of P2d-06; the rest of `eval/` (digest A's scope); `tests/analysis/`.
