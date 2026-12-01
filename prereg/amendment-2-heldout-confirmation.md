# Amendment 2: the held-out confirmation

**Status: FILED 2026-12-01 at the P4 gate.** The investigator approved decisions D1–D7 as drafted.
The approval is its own line in gate-ledger Entry 17 (A07; pr:2090-2092; 05:413-415).

**What changed from the draft.** The text below is the draft committed on `paper/drafts-r2` at
`9b587db` (2026-11-30). Only two things were changed: this status paragraph, and §3's D5 item,
where the investigator's answer and the controller's later exposure were filled in.

**Who wrote it, and when.** Agent HO wrote it on 2026-11-30, while P4 was running at main
`5b64eab` and before any H1–H5 verdict existed.

**How it is filed.** The controller files it as `prereg/amendment-2-heldout-confirmation.md`, with
`MANIFEST-v1.2.sha256` and the tag `prereg-v1.2` (§9).

**What the author read, and what not.**

- **Read:** P0 facts only (`prereg/predictions-v1.csv`, sha256 `527a2e59…9337`, filed 2026-11-18).
- **Engineering facts:** `results/budget.csv` (all its columns are engineering: wall and CUDA
  seconds, outcomes); `results/p1/p1_rates.csv` (timings and peak VRAM); the budget lines of the
  ledger's phase-gate checklists (ledger:1311, ledger:1552).
- **Not opened:** `results/results.csv`, `results/derived.csv`, `results/interim/`, any `runs/*/`
  file, and the ledger's interim tables.
- **One exposure, disclosed in §3:** a keyword search displayed one prose line of Entry 16 that
  restates an interim number.

**Abbreviations used for citations.**

| Short form | File |
|---|---|
| pr | `prereg/preregistration.md` |
| amend1 | `prereg/amendment-1-g3-grid-freeze.md` |
| 03 / 05 | `docs/architecture/03-data.md` / `05-experiments.md` |
| ED | `research/question/experiment-design.md` |
| RQ | `research/question/research-question.md` |
| ledger | `results/gate-ledger.md` |
| bm2, rul, xp | `docs/paper/branch-map-v2.md`, `docs/paper/pre-result-rulings-2026-11-30.md` and `docs/paper/exploratory-plan.md`, all on `paper/drafts-r2` at `e778ce6` |
| code | `src/jepa_mu/analysis/*.py` at `456537e` (`fix/analysis-prereg`, the code that merges after P4) |

All line numbers are those of the main checkout unless the table says otherwise.

---

## Decisions for the investigator

Each row is one choice. The recommended option is the one this draft is written with.

| # | Decision | Recommended | Alternatives (and why not) |
|---|---|---|---|
| **D1** | **The pass criterion** (§7) | **Within-dataset backbone order.** In each held-out dataset, Spearman(\|U\|, d) over its three backbones; ρ̄_w = their mean. **PASS iff ρ̄_w = 1**, i.e. the exact order b1 < b2 < b3 in d in both datasets. **FAIL iff ρ̄_w ≤ 0.** **INCONCLUSIVE** otherwise. If backbone order were random, P(pass) = 1/36 = 0.028. | (a) ρ̄_w ≥ 0.75: P(pass) under the null = 5/36 = 0.139, above H5's one-sided 10 % level. (b) H1's per-domain threshold on all six cells, ρ_HO ≥ 0.5: with two datasets this is mostly one coin flip, which dataset benefits more, so P(pass) = 0.50 when dataset effects dominate. (c) Require both D1 and (b): this adds the coin flip to the test, and halves its power when the two datasets benefit equally. |
| **D2** | **Datasets** (§5) | Accept the mechanical rule and its output: **`starlightcurves` and `wafer`, both time series** (UCR 2018). | None fits the budget. Audio alternates are views of `sc35`'s clips, so they are not held out. A tabular alternate is projected at ≥ 20.9 GPU-h, more than the whole 10 h cap. |
| **D3** | **Gauge wording, narrowed** (§8) | Fill bm2:320-324's "[criterion and result]" with "two held-out **time-series** datasets". Add: "on every dataset we filed, it picks the backbone with the widest predictor." | Leave the approved sentence unnarrowed. Rejected: the held-out support is time series only, and the backbone pick is the same everywhere (§7.1, P0 fact). |
| **D4** | **Budget overrun** (§6.4) | If the projection after `starlightcurves` exceeds 10 GPU-h: **finish and disclose**, because seeds and arms are never cut. | Stop. The confirmation then counts as "did not run", so no gauge (bm2:337-338). |
| **D5** | **Interim disclosure and label** (§3) | §3 states that the P2/P3 read-only interims existed when this was filed. The investigator states whether they read them. The paper calls the check "pre-registered, filed before any held-out data or final result existed". By pr:368-371 it is **not** confirmatory. | Call it confirmatory. Rejected: pr:368-371 forbids that for an amendment filed after partial results were seen, and it is outside the {H1, H2} family anyway (pr:1933). |
| **D6** | **Engineering identities** (§9.2) | Phase `p8`. Cell positions 26–31. New analysis streams `analysis_id` 10 and 11, both descriptive. Results kept in `results/heldout/`. Budget category `reserve/heldout`. | Any other free choice. These are needed only because no rule exists. Each must be fixed before the first held-out GPU run, because seeds key on them (pr:2064-2075). |
| **D7** | **When to file** (§9.1) | Commit, tag and push at the P4 gate, while no queue runs, because the main HEAD must not move during a phase. In every case, before P7's scorecard and before any `p8` GPU run. | Later. Rejected: the filing must precede any final verdict. |

---

## 1. What changed

- **Committed, not optional.** Ruling 3 (rul:18) made 05 §8.1 row 3's optional held-out
  confirmation conditional on one outcome only: B1 with the mediator chain held. This
  amendment gives it the three things the prereg left open:
  - its **datasets**: `starlightcurves` and `wafer`, by a rule (§5);
  - its **design**: copied from the confirmatory grid (§6);
  - its **pass criterion**, fixed before any result (§7).
- **Six new cells.** `starlightcurves__b{1,2,3}` and `wafer__b{1,2,3}`, domain `ts`, epoch cap 300.
  Each gets 3 Arm P seeds, 5 Arm S seeds, 3 probe seeds and the grid's 2-point LR sweep.
- **No frozen object changes.** No threshold, H1–H5 analysis, grid cell, frozen config or filed
  prediction moves. The six cells are outside the grid and never enter the scorecard.
- **Budget.** Reserve-funded, ≤ 10 GPU-h (05:1324). The central estimate is ≈ 4.1 GPU-h (§6).

## 2. Why, and which pre-listed rule authorized it

| Source | What it says |
|---|---|
| **05:1324** (05 §8.1, row 3, "full positive") | Execution consequence: "*optional*: pre-registered 2-dataset held-out confirmation from the ≤ 10 h reserve (new amendment: datasets named from the pre-listed alternates with filed predictions, before their first GPU run)". This amendment is that "new amendment". |
| ED:368-372, ED:580 | The design's budget names the reserve as funding "the held-out confirmation option", and the outcome tree's full-positive node carries it. |
| **pr:2399-2402, 05:1176** | Ladder item 4: "Skip the optional held-out confirmation (it was always reserve-conditional)." The ladder can still drop it. bm2:337-338 then reads it as "did not run" (no gauge). |
| **rul:18** (ruling 3, 2026-11-30, before any result) | Under the full positive with the chain held, it runs before any gauge is claimed. If it fails, the paper claims no gauge. |
| **bm2:250-251, bm2:275-280, bm2:314-338** | The held-out split of "B1, if chain held": pass → gauge with the dimension sentence; fails or does not run → no gauge. The confirmation "runs after P7, on two datasets outside the grid, under an amendment filed before their first GPU run, and that amendment fixes its pass criterion" (bm2:275-278). |
| pr:550-556, 03:118-125 | Why every alternate already has a filed μ: a later selection then needs no new prediction. |
| pr:364-371, 05:405-411 | The amendment form: what changed, why, which rule, and what had been observed. |

## 3. What had already been observed at the time

The amendment's anti-fooling clause (pr:368-371) requires this section to be complete and true.

- **P0.** Every μ value in `predictions-v1.csv`, held-out rows included. The rule (§5) and the
  criterion (§7) use from them only |U|'s order within each dataset, b1 < b2 < b3, which holds in
  every filed dataset.
- **Engineering.** P1 timings and VRAM; P2–P4 GPU and wall seconds per run (`budget.csv`); the
  phase-gate budget projections (ledger:1311, ledger:1552).
- **Partial results exist, recorded read-only, for grid cells only.** The P2 interim (time series,
  9 cells) and the P3 interim (time series plus AudioMNIST) are in the ledger (Entries 15 and 16;
  ledger:1349-1480, ledger:1587-) and in `results/interim/`.
  - They hold within-domain Spearman values and per-cell benefits.
  - **The held-out cells have no data at all**, since no GPU run of `starlightcurves` or `wafer`
    has ever happened.
  - But the held-out domain is **time series, the domain those interims cover**.
- **The drafting agent's exposure.** The agent did not open `results/interim/` or the ledger's
  interim tables. While it searched the ledger for the word "interim", one prose line of Entry 16
  (ledger:1505) was displayed. That line restates the time-series interim within-domain Spearman.
  - This happened **after** the dataset rule (§5) was written and **after** the null rates and
    power of every criterion option in §7 were computed.
  - The value is not reproduced here, and nothing in this draft uses it.
  - It concerns H1's nine-cell statistic. The recommended criterion (D1) does not read that
    statistic.
- **The investigator's answer (D5), given 2026-12-01 at the P4 gate: yes.** The investigator
  read the P2/P3 read-only interim tables before approving this amendment. The controller saw them
  too: it generated and ledgered them at the P2 and P3 gates.
- **The state at filing (2026-12-01), added by the controller.**
  - P4 (SpeechCommands-35, audio, grid cells only) was complete, and its records were committed
    at `be437b7`.
  - Per 05:1162 no P4 interim exists, and no H1–H5 statistic was computed.
  - For the 05 §5.5 item-3 variance check, the controller read the three sc35 cells' seed SDs and
    the per-seed top-1 of `sc35__b1`'s Arm P finals (ledger Entry 17).
  - All of this postdates the draft (`9b587db`), concerns audio cells, not the held-out time-series
    datasets, and changed nothing in this text other than this item.
  - Because the answer is yes, by pr:369-371 "the analysis treats everything it touched as exploratory". This
    amendment touches no H1–H5 analysis. Its own held-out analysis is labelled "pre-registered held-out
    check, filed after the read-only interims of P2 and P3 and before any held-out data or final
    result existed", and never "confirmatory".

---

## 4. The trigger, in code terms

The confirmation runs **iff** the **final** P7 scorecard (05:1313-1316) satisfies the condition
below. It is never evaluated on an interim. The verdict fields are code's
(`Verdicts`, scorecard.py:289; `tree_paths`, scorecard.py:617-631).

```python
row3 = (v.h1.verdict == "pass" and v.h2.verdict == "pass"      # h12, scorecard.py:620
        and v.h5.verdict == "pass")                              # tree row 3, "full positive"
chain_held = all(v.h4.l1[d] == "holds"                           # secondary.py:707-721, 765
                 and v.h4.l2[d] == "holds"                       # secondary.py:766
                 and v.h4.mediation[d] in ("holds", "uninformative")  # secondary.py:724-734, 767
                 for d in ("ts", "audio", "tab"))                # frozen.DOMAIN_ORDER
trigger = row3 and chain_held                                    # bm2:249, "B1, if chain held"
```

**Why this is exactly "B1, chain held" (bm2:248-249).**

- **Row 3 alone is not enough.** It can co-occur with row 1 or row 2 (bm2:65-67), and that case is
  "B1, if chain open": no gauge, so no confirmation.
- **H4's overall verdict cannot replace `chain_held`.** H4 passes without reading L2
  (secondary.py docstring lines 135-139; bm2:99). So the trigger reads the per-domain fields.
- **Rows 1 and 2 cannot be printed when `chain_held` is true.** L1 = holds everywhere rules out
  `scoping_null`, and L2 = holds rules out `mechanism_null` (secondary.py:769-776).
- **Not read:** row 6 (H3), the anchor and H2's underpowered reasons. "B1, chain held" does not
  read them.
- **If the scorecard refuses** (scorecard.py:566-591, no `b1` anchor rows), there are no verdicts
  and the trigger is false.

**If the trigger is false**, nothing runs. The ledger records "amendment 2 not triggered", with the
printed tree rows.

---

## 5. Dataset selection: a mechanical rule

### 5.1 The rule

It is applied in order. Every input is a P0 fact, a pre-registered list, or an engineering fact
that existed before this amendment. No step reads μ beyond role and domain, and none reads benefit.

- **S1. Candidates.** The datasets whose rows in `predictions-v1.csv` have role `alternate`, with
  all three backbones filed (pr:570-580; 03:319-329). There are eleven.
- **S2. Held out means no shared example.** Drop a candidate if any of its raw examples (train,
  validation or test) is an example of a grid dataset.
  - *Why:* a confirmation on data the grid already trained or tested on is not held out.
- **S3. The faithful design must fit the reserve.** Consider every pair of survivors, and drop a
  pair whose projected cost exceeds 10 GPU-h (05:1324).
  - A dataset's projected cost is its **domain's** per-dataset cost at the grid's design, in the
    ledger's unit, wall-hours (RD-D8, amend1:344-348).
  - Where the domain's grid phase has run, the measured cost comes from `budget.csv`.
  - Otherwise the G3 planned slot cost (amend1:32-38) is used. It is projected at the epoch cap,
    the prereg's convention (pr:2265).
  - *Why the domain, and not the dataset:* no alternate has ever been timed.
- **S4. Domain spread.** If a feasible pair spans two domains, keep only such pairs.
  - *Why:* a confirmation over two domains supports "within the domains tested" more broadly.
- **S5. The pre-registered order.** Within the surviving domain, take the first two candidates in
  the prereg's **replacement order**, the row order of the pool table (pr:2219-2221; 03:346-351).
  - Skip one whose shape pass (§6.2) shows it **infeasible**: out of memory even at micro-batch
    64, or a crash that recurs on one re-run. That is the TAB ID rule's own definition
    (pr:2241-2244), applied the same way.
  - The next one in the order then replaces it, under this amendment, before any final run.

### 5.2 The rule's output

| Pool # | Slug | Domain | S2: shares examples with the grid? | S3: domain cost per dataset | Order | Picked |
|---|---|---|---|---|---|---|
| 10 | `starlightcurves` | ts | no (UCR StarLightCurves) | 1.61–2.12 h measured (P2) | 1st | **yes** |
| 11 | `wafer` | ts | no (UCR Wafer) | 1.61–2.12 h measured (P2) | 2nd | **yes** |
| 12 | `twopatterns` | ts | no | as above | 3rd | first spare |
| 13 | `crop` | ts | no | as above | 4th | – |
| 14 | `melbournepedestrian` | ts | no | as above | 5th | – |
| 15 | `spokenarabicdigits` | ts | no | as above | 6th | – |
| 16 | `sc35b` | audio | **yes**: a 50 % subsample of `sc35`'s train, with `sc35`'s val and test (03:406, R8) | – | – | out at S2 |
| 17 | `sc35c` | audio | **yes**: a 25 % subsample, same val and test (03:407) | – | – | out at S2 |
| 18 | `sc11` | audio | **yes**: `sc35`'s clips, relabelled (03:334-336, 03:408; pr:584-585) | – | – | out at S2 |
| 19 | `higgs` | tab | no | ≥ 20.89 h planned (amend1:36-38) | – | out at S3 |
| 20 | `aloi` | tab | no | ≥ 20.89 h planned | – | out at S3 |

**How S3 and S4 come out.**

- **Every pair that includes a tabular dataset exceeds 10 h.** One tabular slot is planned at
  20.89–22.41 GPU-h.
  - Even if tabular ran at time series' measured-to-planned ratio for Arm P finals (0.343,
    ledger:1311), the slot would cost ≈ 7.2 h.
  - Add the P1-style timing a tabular alternate needs before its time cap exists (≈ 1.5 GPU-h,
    RD-D7, amend1:336-342; pr:2230-2234), plus one time-series dataset (≤ 2.12 h): the pair
    costs ≥ 10.8 h.
- **So no cross-domain pair is feasible.** S4 is moot, and the domain is time series.

**S5 picks `starlightcurves` and `wafer`**, with `twopatterns` as the first spare.

```mermaid
flowchart LR
    accTitle: The held-out dataset rule applied to the pre-listed alternates
    accDescr: Eleven filed alternates enter. Step S2 removes the three SpeechCommands views because they share clips with a grid dataset. Step S3 removes the two tabular alternates because any pair containing one exceeds ten GPU-hours. Step S4 finds no feasible cross-domain pair. Step S5 takes the first two time-series alternates in the pre-registered replacement order, StarLightCurves and Wafer.

    A["S1: 11 filed alternates<br/>6 ts, 3 audio, 2 tab"] --> B["S2: held out?<br/>drop sc35b, sc35c, sc11<br/>(sc35's clips)"]
    B --> C["S3: pair ≤ 10 GPU-h?<br/>drop higgs, aloi<br/>(≥ 20.9 h planned each)"]
    C --> D["S4: any cross-domain pair?<br/>none feasible → ts only"]
    D --> E["S5: replacement order<br/>pr:2219-2221"]
    E --> F["starlightcurves (1st)<br/>wafer (2nd)<br/>spare: twopatterns"]

    classDef out fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    classDef keep fill:#dcfce7,stroke:#16a34a,color:#14532d
    class B,C out
    class F keep
```

### 5.3 The picked cells, as filed at P0

These rows are copied from `predictions-v1.csv`, lines 70–72 and 76–78. Their H2 predictions are
also at pr:1285-1290.

| cell | `unstable_count` \|U\| | `n_modes` | `frac_unstable` f | `h2_predicted_positive` |
|---|---|---|---|---|
| `starlightcurves__b1` | 87,636.36 | 98,304 | 0.8915 | false |
| `starlightcurves__b2` | 123,284.39 | 131,072 | 0.9406 | false |
| `starlightcurves__b3` | 227,401.80 | 262,144 | 0.8675 | false |
| `wafer__b1` | 14,250.11 | 14,496 | 0.9830 | false |
| `wafer__b2` | 19,186.38 | 19,328 | 0.9927 | true |
| `wafer__b3` | 37,628.11 | 38,656 | 0.9734 | false |

**Three P0 facts follow from these rows. They matter for §7 and §8.**

1. **Within each dataset, |U| orders the backbones b1 < b2 < b3.** That is the order of predictor
   width, n_pred = 96 < 128 < 256 (xp:120-124). This is true of every filed dataset, grid included.
2. **Across the six cells, |U| and `n_modes` order every pair the same way: 0 of 15 pairs are
   discordant.** As in the grid (xp:199-211), the count reads a dimension. Here exploratory
   analysis E1's comparison would be identically zero.
3. **Every `starlightcurves` cell has a larger |U| than every `wafer` cell**, because n_data is 1,024
   against 151. So the six-cell |U| ranking is "wafer block below starlightcurves block, b1 < b2 < b3
   inside each".

**One standing flag.** 03 Flag 15 (03:1351-1356) notes that for `starlightcurves` N = 1,024 > 900
train samples. The rule does not read it: it reads no μ property. Fact 1 holds for this dataset
anyway.

**The data are ready.** Both datasets were downloaded, split and hashed at P0:

- `data/manifests/{starlightcurves,wafer}.json`;
- `data/processed/{starlightcurves,wafer}/…/{train,val,test}.npz`;
- their dataset configs exist: `configs/datasets/{starlightcurves,wafer}.yaml`, with epoch cap 300.

Splits are 900 / 100 / 8,236 and 900 / 100 / 6,164 (03:399-400). Tokenizers are p = 16, T = 64 for
`starlightcurves` and p = 8, T = 19 for `wafer` (03:432-433, 03:463-464).

---

## 6. Design, copied from the grid

### 6.1 What is copied, and from where

The principle: a held-out cell is trained, evaluated and scored exactly as a grid time-series cell
would be. A difference would make "it carried over" uninterpretable.

| Element | Held-out setting | Copied from |
|---|---|---|
| Cells | 2 datasets × {b1, b2, b3} = 6 | 05:101-109 (backbone slugs); RQ §4 |
| Arms | `jepa` (P) × 3 seeds {0, 1, 2}; `sup` (S) × 5 seeds {0..4}; `rand` (R), eval-only, 3 per cell as in P2 | pr:2064-2075; 05:1284-1290; 05 P2 step 6 |
| Endpoint | frozen linear probe, 3 LRs × 3 probe seeds, top-1 on the published test split; kNN and attentive as in the grid at the time (if ladder item 2 has dropped attentive in the grid, it is dropped here too) | pr:1727-1746; pr:2399-2402 |
| Benefit | Δ = mean of 3 P minus mean of 5 S; d = Δ / s_pooled | pr:1782-1789 |
| Epoch cap, patience | 300; patience max(8, ⌈0.1·300⌉) = 30; warm-up W = max(3·spe, rhu(0.05·S)) | pr:1970, pr:1995-2002, pr:1967 |
| Plateau rule and primary checkpoint | as written; e\* = best validation JEPA loss; Arm S uses the mirror rule on validation top-1 | pr:1995-2002 |
| Fixed-horizon re-read | seed 0 continues to H_fix = 300, unless the grid has executed ladder item 3 | pr:2003-2008; pr:2399-2402 |
| Divergence | stops, probed, never re-seeded or dropped | pr:2009-2013 |
| cap_S | mean over P seeds of primary GPU-s; S stops at min(plateau, cap, 3 × 300 epochs) | pr:2024-2033; 05:1091-1113 |
| LR sweep | the **2-point** grid {3e-4, 1e-3}, seed 0, P truncated at ⌈300/4⌉ = 75 epochs, S at 25 % of cap_S; Q4 selection rule | amend1:8; pr:2038-2042; 05:1048-1090 |
| Within-phase order | P sweep → P finals → cap_S → S sweep → S finals → R | pr:2042; 05:941-956 |
| Validation | stratified 10 %, `rng(0)`; 8 fixed mask draws per validation sample | pr:1977-1994 |
| Mediators | logged as in every run: snapshots, RankMe, the early-rank slope. With spe = 3 < 4, duplicate quarter-epoch steps collapse | pr:1817-1848, pr:1825-1827 |
| medprobe, retrieval audit | the whole 900-row train split; audit n = 900 | pr:1820; RD-A4 (amend1:128-134) |
| Precision, determinism | bf16 autocast, TF32 off, fp32 master weights | pr:2058-2062 |
| Failed runs, environment | as in the grid: re-executed under the same seed; a run still missing is not resolvable and its cell incomplete | pr:2098-2104; 05:1122 |
| Throughput stop | a run below 75 % of the pilot rate stops the queue at the next run boundary | 05:1155-1159 |
| Checkpoints and resume | epoch boundaries, ≥ 10 min apart; resume reproduces the streams | pr:2103-2107 |

The grid's alternate time-series micro-batches and caps are not needed: time series has a fixed
epoch cap, so no time-cap rule applies. The micro-batch is fixed by the shape pass (§6.2).

### 6.2 What is new, because no rule existed

Each item is engineering, fixed here so that no choice is left for later.

- **A shape pass before the finals.** 12 runs: {b1, b2, b3} × {`jepa`, `sup`} × 2 datasets, 200
  optimizer steps each, plus one validation, one snapshot and one checkpoint write. This is P1's
  shape pass (pr:2255-2259). It gives three things:
  - each (cell, arm)'s **micro-batch**: 256 if the measured peak allocated memory is ≤ 3.3 GiB,
    else 128, else 64 (pr:1968, pr:2239-2240);
  - each cell's **pilot rate** for the 75 % rule (as `throughput_ref.csv`'s `shape` rows);
  - the S5 feasibility check.
  - Its runs key on P1's integer: 1000 + the row in `predictions-v1.csv` (05:175-177; `plan.py`
    `p1_cell_int`). That gives 1068–1070 (`starlightcurves`) and 1074–1076 (`wafer`). P1 never ran
    these rows, so no stream is replayed.
- **Cell positions** for the seed streams (pr:2064-2075) and for the per-cell analysis streams
  (pr:1871-1876): **26–31**, in byte order of `cell_id`. `starlightcurves__b1..b3` = 26..28 and
  `wafer__b1..b3` = 29..31. This continues `results/cells.csv`'s 0–25 without touching it. These
  values collide with no grid position, no P1 integer (≥ 1000), and not with the analysis
  namespace 900.
- **A phase slug: `p8`.** Run ids keep the grammar `{phase}-{dataset}-{backbone}-{arm}-s{seed}`
  (05:115), for example `p8-wafer-b3-sup-s4`.
- **A phase smoke** on one held-out cell, by the grid's phase-smoke procedure.
  - *Why it is needed:* the 900-row paths have never run in the grid. They are spe = 3, snapshot
    collapse, medprobe = the whole train split and audit n = 900. RD-A4 said they would matter
    "only if gate 3 substitutes an alternate".

### 6.3 Seeds: none added, dropped or re-rolled

3 / 5 / 3 seeds, as everywhere (05:1284-1290). That floor is never cuttable (pr:2402-2404;
`research/constraints.md`:50).

### 6.4 Compute

**The unit.** The ledger's GPU-h is the sum of `budget.csv`'s `wall_s` (RD-D8, amend1:348). The
figure "spent 13.903 h" at ledger:1311 equals that sum over P1 and P2. CUDA-event GPU-s are given
beside it.

**The engineering facts this estimate rests on** (time series, measured in P2, from `budget.csv`):

| P2 dataset | P finals | S finals | sweeps (P+S) | Arm R | **all-in wall-h** | CUDA GPU-h |
|---|---|---|---|---|---|---|
| `forda` | 0.997 | 0.273 | 0.326 | 0.016 | **1.612** | 1.167 |
| `elecdev` | 1.197 | 0.408 | 0.380 | 0.017 | **2.003** (one interrupted attempt included) | 1.550 |
| `pendigits` | 1.291 | 0.397 | 0.420 | 0.017 | **2.124** | 1.658 |
| P2 phase smoke | | | | | 0.196 | 0.025 |
| P1 time-series shape runs (15) | | | | | 0.037 | |

**Why the measured time-series cost bounds the alternates.**

- **Per epoch, both alternates do at most the work of a P2 dataset.** With 900 train rows, spe = 3
  (`drop_last`, batch 256), against 12–31 for the P2 datasets:

  | Dataset | Train tokens per epoch | Validation tokens × 8 draws |
  |---|---|---|
  | `starlightcurves` | 3 · 256 · 64 = 49 k | 100 · 64 · 8 = 51 k |
  | `wafer` | 3 · 256 · 19 = 15 k | 15 k |
  | `forda` | 95 k | 89 k |
  | `elecdev` | 95 k | 86 k |
  | `pendigits` | 106 k | 96 k |

- **Attention cost** for b1 (∝ samples × T²) is 3.1 M for `starlightcurves`, against 3.0 M for
  `forda`.
- **The epoch cap is the same (300).**
- **What is unknown is how many epochs pass before the plateau.** The stress line below covers it.

| Estimate | How | GPU-h (wall) |
|---|---|---|
| **Central** | 2 × the P2 mean (1.913) + phase smoke 0.20 + shape pass 0.03 | **≈ 4.1** |
| Conservative | 2 × the P2 maximum (2.124) + 0.23 | ≈ 4.5 |
| Stress (pessimistic bound) | at `pendigits`'s per-dataset mix, twice: every P seed runs to the cap as seed 0 does (P finals × 1.84); cap_S grows with the P primaries, so S finals and the S sweep (25 % of cap_S) × 3.18; the P sweep (fixed 75-epoch horizon) and Arm R unchanged; + 0.23 | ≈ 8.9 |
| **Cap** | 05:1324 | **10** |

**Where the two stress multipliers come from.**

- **× 1.84 for P finals.** The P2 gate's measured/planned ratios are 0.632 for continuing seed-0
  finals and 0.199 for seeds 1–2 (ledger:1311). Their blend, (0.632 + 2 · 0.199)/3 = 0.343,
  equals the ledger's "P all finals" ratio. If every seed ran like seed 0, the factor would be
  0.632 / 0.343 = 1.84.
- **× 3.18 for S finals and the S sweep.** cap_S is the mean of the P seeds' primary GPU-s (pr:2024-2030). If seeds 1–2 ran as long as seed 0, cap_S could grow by up to 0.632 / 0.199 = 3.18, and a cap-bound Arm S with it. The P2 sweeps split as P 0.247–0.312 h and S 0.068–0.117 h per dataset (`reserve/tuning` rows). At the P2 mean mix the same stress gives ≈ 8.0 h.

**Totals.**

- Spent to date: 23.21 h (all of `budget.csv`, to 2026-11-30 12:19Z).
- Whole-study projection at the P3 gate: 67.14 h (ledger:1552).
- With the held-out at its cap: ≤ 77.1 h, against the **240 h** working cap and the **300 h**
  budget (`research/constraints.md`:30). The central case adds 4.1 h.

**VRAM and run length.**

- **VRAM (estimate, within the 3.3 GiB envelope).** `starlightcurves` has `sc35`'s token geometry,
  64 tokens of 16 values. `sc35`'s measured peaks at micro-batch 256 were:
  - 1.14 / 0.83 / 1.64 GiB for `jepa` b1 / b2 / b3;
  - ≤ 1.41 GiB for `sup` (`p1_rates.csv`).

  `wafer` (19 tokens) is expected below `forda`'s measured 1.01 GiB peak (31 tokens, b3 `jepa`). The shape pass measures
  it.
- **Longest single run:** the longest P2 attempt was 0.29 h (`p2-pendigits-b3-jepa-s0`, a continuing seed 0), far below the 96 h limit (`research/constraints.md`:31).
- **Calendar time:** the GPU queue takes ≈ 4–5 h at central rates. The uncharged CPU evaluation
  stage of 48 finals and 18 Arm R children comes on top, so about one day.

**Two risks, and the rules that handle them.**

1. **The firmware power clamp.** It cuts the GPU from 35 to 20 W, about 4× slower. Under it, the
   wall-time charge could approach or pass 10 h. The 75 % throughput rule (05:1155-1159) stops the
   queue at a run boundary. As in the grid, the investigation may fix the environment, never the
   protocol. Check `enforced.power.limit` before every launch.
2. **The projection after `starlightcurves`** (run first; position order) is written to the ledger.
   If projected spend + the remaining `wafer` rows > 10 h, the investigator rules: **D4**.
   - Recommended: finish and disclose. The 10 h figure is a planning line, and the 300 h budget
     has room.
   - The alternative, stopping, makes the confirmation "did not run" (bm2:337-338).

**If the design did not fit:** no smaller faithful design exists. Seeds, arms and both datasets
are the design, and "≥ 3 seeds" is binding. The only removable item is the seed-0 fixed-horizon
continuation (a sensitivity row the criterion never reads, worth ≈ 0.4–0.5 h per dataset). Removing
it is faithful only if the grid itself removed it (ladder item 3). It is not needed: the design fits.

---

## 7. The pass criterion, fixed before any result

### 7.1 Which claim is tested, and why that one

**The claim.** The gauge sentence the paper would print (bm2:320-324, rulings 1 and 3) is: "|U| is
… a CPU-only reading for **choosing a backbone** in small-scale transplants … Here the gauge reads
a dimension count." Choosing a backbone means **ranking the candidate backbones of one dataset**.
That is what this confirmation tests.

**Why not H1's six-cell statistic.** H1 ranks all cells of a domain: datasets and backbones mixed
(pr:732-737, pr:1891). With two held-out datasets, its between-dataset part rests on **one**
contrast, whether `starlightcurves` benefits more than `wafer`.

- Nine of the six cells' fifteen pairs are between-dataset pairs.
- So when dataset effects dominate, H1's statistic on these six cells is close to a coin flip.
- It passes H1's per-domain threshold (ρ ≥ 0.5) with probability **0.50** under a null in which
  which dataset benefits more is random (§7.4, N2).
- Two datasets cannot test a between-dataset ranking. They can test the backbone ranking twice,
  once per dataset.

**A P0 fact the investigator should weigh (§5.3, fact 1).** On every filed dataset, |U| orders the
backbones b1 < b2 < b3, the order of predictor width. So the gauge's "choice" is the same everywhere:
b3, the widest predictor.

- The confirmation therefore tests whether **benefit rises with predictor width, b1 < b2 < b3, on
  two new datasets**.
- That is exactly the dimension reading the dimension sentence describes.
- It cannot separate width from architecture family, since b1, b2 and b3 are also ViT, conv and
  Mixer. This is why D3 narrows the pass sentence.

### 7.2 The statistic, threshold and direction

For each held-out dataset k ∈ {`starlightcurves`, `wafer`}:

- **ρ_k = Spearman(|U|, d) over its three cells** (b1, b2, b3).
  - It uses H1's estimator: `stats.spearman`, the Pearson correlation of average ranks (pr:1889;
    A40).
  - |U| comes from `predictions-v1.csv` as filed. d is the cell's effect size (pr:1785).
  - Three points without ties give only four values. Each value is fixed by how many of the three
    backbone pairs are ordered as |U| orders them:

    | Concordant pairs (of 3) | ρ_k |
    |---|---|
    | 3 | +1 |
    | 2 | +½ |
    | 1 | −½ |
    | 0 | −1 |

- **ρ̄_w = (3·ρ_starlightcurves + 3·ρ_wafer) / 6.** This is H1's pooled form (pr:1892,
  `stats.pooled`), with the dataset as the stratum and equal cell weights.

**Verdict.** Every comparison uses `stats.at_least` / `at_most` with the 1e-9 tie rule (RD-B9).

| Verdict | Condition | Meaning | Anchor in the prereg |
|---|---|---|---|
| **PASS** | ρ̄_w ≥ 1, i.e. **both** ρ_k = +1 | In both held-out datasets, d orders the backbones exactly as \|U\| does: b1 < b2 < b3 | stricter than H1's +0.5 (pr:732-734); §7.3 says why |
| **FAIL** | ρ̄_w ≤ 0 | \|U\|'s backbone order agrees with d's no better than chance: ≤ 3 of the 6 within-dataset pairs concordant, chance's expectation | H1's falsifying threshold "ρ ≤ 0" (pr:735-737), on this statistic |
| **INCONCLUSIVE** | 0 < ρ̄_w < 1 | Better than chance, short of the exact order in both: 4 or 5 of 6 pairs | H1's "not supported" (pr:762-763) |
| **INCOMPLETE** | a held-out cell without a complete seed set after the grid's failure handling (pr:2098-2104); or ρ_k undefined (all three d equal) | Not evaluable. Counts as "did not run" | pr:1813-1815; the undefined-Spearman ruling (pr:764-770) |

**Direction: positive.** A larger |U| predicts a larger d.

**Ties.** An exact tie in d inside a dataset makes ρ_k < 1 (average ranks), so it cannot pass. This
mirrors H3b's "a float tie is a mismatch" (pr:1921).

**The verdict draws no randomness and reads no CI.** It is a deterministic function of the six
filed |U| values and the six point estimates of d.

### 7.3 Why the exact order, and not something looser

With two datasets and three backbones, the only possible pass rules are thresholds on ρ̄_w.
Suppose the backbone order is random, independently in each dataset (the null: |U| carries no
backbone information). Then all 36 pairs of orders are equally likely, and the false-pass rates are
exact:

| Rule | Pairs of orders that pass | P(pass) under the null |
|---|---|---|
| ρ̄_w = 1 (6 of 6 pairs) | 1 | **0.028** |
| ρ̄_w ≥ 0.75 (≥ 5 of 6) | 5 | 0.139 |
| ρ̄_w ≥ 0.5 (both ρ_k ≥ ½, H1's per-dataset threshold) | 9 | 0.250 |
| ρ̄_w ≥ 0.25 | 13 | 0.361 |
| ρ̄_w > 0 | 13 | 0.361 |
| FAIL region ρ̄_w ≤ 0 | 23 | 0.639 |

**The project's own error rates fix the choice, so nothing is chosen here.**

- H5 tests one-sided at 10 % (pr:1105-1110, one-sided 90 % CI).
- H1's 95 % CI is one-sided 2.5 %.
- The loosest rule within H5's 10 % is ρ̄_w = 1 (2.8 %). The next one, 13.9 %, exceeds it.
- No rule reaches 2.5 %. The stated rule is the strictest that exists.

**Under the null**, the recommended rule passes 2.8 % of the time, is inconclusive 33.3 % and fails
63.9 %.

### 7.4 Power, and what this cannot show (stated honestly)

**The model.** True d for b1, b2, b3 within a dataset is m_k − δ, m_k, m_k + δ, and each cell's
estimate adds independent noise of one standard error of d. δ is the backbone step in SE(d) units.
For n_P = 3 and n_S = 5, SE(d) ≈ √(8/15 + d²/16) (large-sample approximation): 0.73 at d = 0, 0.89 at
d = 2, 1.24 at d = 4 and 2.13 at d = 8. So δ = 1 means a backbone step of roughly 0.75–1.25 in d when
|d| ≤ 4.

Simulated, n = 100,000 per row (stdlib Python, seed 20261130; the script reads no file):

| δ (backbone step, SE units) | P(PASS: ρ̄_w = 1) | P(ρ̄_w ≥ 0.75), alternative (a) | P(FAIL: ρ̄_w ≤ 0) | P(b3 is top in both) |
|---|---|---|---|---|
| 0 (the null) | 0.027 | 0.139 | 0.639 | 0.110 |
| 0.5 | 0.112 | 0.400 | 0.302 | 0.303 |
| 1.0 | 0.287 | 0.699 | 0.084 | 0.529 |
| 1.5 | 0.511 | 0.895 | 0.013 | 0.722 |
| 2.0 | 0.711 | 0.972 | 0.001 | 0.847 |
| 3.0 | 0.934 | 0.999 | 0.000 | 0.965 |

- **It passes reliably only if backbone effects are large against seed noise:** a step of about 2
  SE(d) or more. At a step of 1 SE it passes 29 % of the time and is mostly *inconclusive*. That is
  the price of 2.8 % false passes with six cells. Under rulings 1 and 3, a false gauge in print
  costs more than a withheld one, so this draft takes the strict side. A looser rule is D1's
  alternative (a).
- **It cannot test the between-dataset part of H1's claim** (§7.1). For the record, the options
  computed and rejected:

  | Option | Null | P(pass) |
  |---|---|---|
  | (b) ρ_HO ≥ 0.5 over the six cells, H1's per-domain threshold | N1, the six cells exchangeable (720 orders) | 0.149 |
  | (b) | N2, block-separated, which dataset benefits more random (72) | **0.500** |
  | (b) | N3, the dataset contrast in \|U\|'s direction, backbones random (36) | **1.000** |
  | (c) D1 and (b) | N1 / N2 / N3 | 0.014 / 0.014 / 0.028 |

  Option (c) also passes only 0.50 of the time when backbone effects are strong (δ = 4) but the
  two datasets benefit equally, because it then needs the coin flip to land right, and 0.001 of the time when `wafer` benefits more by 3 SE (simulated, n = 40,000 per row).
- **It reads a dimension count.** On these six cells, |U| and `n_modes` agree on every pair, so a
  pass says that benefit rose with predictor width on two new time-series datasets. Nothing about
  stability beyond dimension follows (bm2:123-147; xp:227-233).
- **It is time series only** (§5.2), at the grid's scale and protocol.
- **It is not a re-test of the grid.** A fail does not refute the grid's H1 (bm2:333-336).
- **A pass is corroboration, not proof.** One-in-36 under the null is a real hurdle. It is not a
  test with the grid's power.

### 7.5 What is reported beside the verdict (descriptive, fixed now, never a verdict input)

1. Per cell: Δ, d, their 95 % CIs, and the hybrid interval and its sign-resolvability. These come
   from `analysis_id` 1 with the cell's position appended (pr:1871-1876), as in the grid.
2. ρ_k per dataset, ρ̄_w, and the 6-of-6 concordance table.
3. **ρ_HO = Spearman(|U|, d) over all six cells**, H1's statistic.
   - Its 95 % CI comes from H1's nested cluster bootstrap: datasets as clusters, seeds within
     cells, B = 10,000. The stream is `analysis_id` **10**, `SeedSequence([20261118, 900, 10])`.
   - Reported with the caveat that it resamples **two** clusters.
   - **Pre-stated reading:** ρ_HO ≥ 0.5 is "consistent with H1's per-domain threshold on held-out
     data". ρ_HO ≤ 0 is "the held-out dataset contrast ran against |U|'s order". Either way it is
     one contrast, and it does not change the verdict.
4. **The robustness of ρ̄_w to seed noise.** Seeds are resampled within cells and the datasets are
   held fixed, B = 10,000, on stream `analysis_id` **11**. The report gives the share of replicates
   with ρ̄_w = 1, and with ρ̄_w ≤ 0.
5. **H2, descriptively.** The filed sign predictions (§5.3) against the resolvable signs. No
   balanced accuracy is scored: with six cells, H2's minimum of 6 resolvable cells per domain
   (pr:782-786) would rarely be met.
6. **The mediators** (L1, L2 on six cells): reported as numbers only. Every run logs them anyway.
7. **Engineering:** stop reasons, the budget-censored flag (pr:2031-2033), retrieval-audit flags
   (flagged, never dropped) and GPU-h.

---

## 8. What the paper says in each case

Each sentence fills bm2:320-338's templates. Every positive variant keeps the dimension sentence
(bm2:619-630).

| Case | Sentence |
|---|---|
| **PASS** | "A pre-registered confirmation on two held-out time-series datasets (StarLightCurves and Wafer, six cells), filed before their first GPU run, passed: in both, \|U\| ordered the three backbones exactly as their benefit d, which a random backbone order does with probability 1/36. Within the domains and scale tested, \|U\| is therefore a CPU-only reading for choosing a backbone in small-scale transplants, a pre-flight gauge. Here the gauge reads a dimension count: on every dataset we filed it picks the backbone with the widest predictor, and that it reads stability beyond dimension is not shown." *(The last clause is D3's narrowing.)* |
| **FAIL** | "A pre-registered confirmation on two held-out time-series datasets, filed before their first GPU run, failed: \|U\|'s backbone order agreed with the benefit order no better than chance (mean within-dataset Spearman [x] ≤ 0). As committed before any result, we therefore claim no gauge; the confirmatory result above stands on the 24 cells that tested it." |
| **INCONCLUSIVE** | "A pre-registered confirmation on two held-out time-series datasets, filed before their first GPU run, did not pass: \|U\| ordered the three backbones exactly in [one / neither] of them (mean within-dataset Spearman [x], which the pre-registered criterion reads as inconclusive). As committed before any result, we therefore claim no gauge; the confirmatory result above stands on the 24 cells that tested it." |
| **Did not run / incomplete** | bm2:329-332 as written: "… [did not run: reason / could not be completed: cells and reason]. As committed before any result, we therefore claim no gauge …" |

In every non-pass case the paper does **not** claim that the outcome refutes the grid result, and
does not claim any gauge or backbone screen (bm2:333-338). In the pass case it does **not** claim a
gauge outside time series for held-out support, or stability beyond dimension (bm2:325-328).

---

## 9. The procedure, end to end

```mermaid
flowchart TD
    accTitle: Procedure for amendment 2, from approval to the paper sentence
    accDescr: The investigator approves the draft and the controller files, tags and pushes amendment 2 before any final verdict. Engineering work, with no GPU, follows. After P7 the final scorecard is read once. If the outcome is not B1 with the chain held, nothing runs. If it is, a smoke and a shape pass run, then the held-out queue, a budget check after the first dataset, the deterministic verdict, and one of the pre-written paper sentences.

    A["Investigator approves D1–D7<br/>(ledger line, A07)"] --> B["File + tag prereg-v1.2 + push<br/>at the P4 gate (no queue running)"]
    B --> C["Engineering, no GPU:<br/>p8 phase, cells 26–31, configs,<br/>queue, results/heldout/, verdict code + tests"]
    C --> D{"P7 final scorecard:<br/>row 3 ∧ chain held?"}
    D -- no --> N["Ledger: 'not triggered'<br/>nothing runs"]
    D -- yes --> E["Power-limit check → phase smoke<br/>→ 12-run shape pass (micro-batch, pilot rate)"]
    E --> F["Queue: starlightcurves cells 26–28<br/>(sweep → P → cap_S → sweep → S → R)"]
    F --> G{"Projected total ≤ 10 h?"}
    G -- yes --> H["wafer cells 29–31"]
    G -- no --> R["Investigator rules (D4)"] --> H
    H --> V["Deterministic verdict on ρ̄_w<br/>PASS / INCONCLUSIVE / FAIL / INCOMPLETE"]
    V --> P["Pre-written paper sentence (§8)"]

    classDef gate fill:#dbeafe,stroke:#2563eb,color:#1e3a5f
    class D,G gate
```

### 9.1 Filing (before any final verdict and before the first held-out GPU run)

1. **Approval.** The investigator approves D1–D7. The approval is its own ledger line: date,
   approver, "amendment 2" (pr:2090-2092).
2. **Filing.** The controller files `prereg/amendment-2-heldout-confirmation.md` (this text,
   with §3's D5 answer filled in), writes `prereg/MANIFEST-v1.2.sha256` and tags `prereg-v1.2`,
   by the procedure of pr:364-366 / 05:405-407. It commits and pushes to the private remote, and
   archives the push receipt time in the ledger.
   - **When:** at the P4 gate, while no queue runs, since a commit on `main` moves the HEAD that a
     running queue's preflight pins.
   - **In any case:** before P7's scorecard is computed, and before any `p8` GPU run, the smoke and
     the shape pass included.
3. **Already filed, nothing to do.** The held-out μ, controls and H2 predictions are already in
   `predictions-v1.csv` (pr:1218-1221, pr:1285-1290), under `MANIFEST-v1`.

### 9.2 Engineering (no GPU; any time after filing; reviewed and merged like grid code)

- **E1 – Phase.** Add `p8` to `runner.plan.PHASES`, with its own queue `configs/queues/p8a.csv` and
  the six-step order of 05:941-956, by cell position. A phase smoke and the 12 shape runs go first.
- **E2 – Cells file.** `results/heldout/cells.csv`, 6 rows, positions 26–31.
  - Columns as `grid.CELL_COLUMNS`; μ columns copied verbatim from `predictions-v1.csv`.
  - `epoch_cap` 300; `in_grid` false; `planned_*` from §6.4.
  - `results/cells.csv` is never touched.
- **E3 – Seeds.** `seed_cell_int` reads E2's positions for `p8`. Shape-pass runs use `p1_cell_int`
  (1068–1070, 1074–1076).
  - A unit test asserts that no `p8` key equals any grid or P1 key.
- **E4 – Configs.** `gen_configs --phase p8`. The frozen layer holds every field but `lr` and
  `compute_cap_gpu_s`; the derived layer works as in the grid (pr:2083-2089). Every config carries
  `amendment: 2`.
  - `configs/runs/MANIFEST-p8.sha256` is recorded in the ledger before the first `p8` GPU run.
  - The preflight accepts the `p8` code commit only for configs carrying amendment 2 (pr:2093-2097
    by analogy).
- **E5 – Code identity.** `git diff` of the numerical paths between the grid's last training
  `code_commit` and the `p8` commit must be empty: `src/jepa_mu/{train,models,eval,data,tokenizers,
  masks}` and the probe code. Any difference is listed in the ledger before launch.
  - *Why:* "it carried over" is meaningless if the training changed.
- **E6 – Isolation.** `p8` rows are written to `results/heldout/results.csv`, never to
  `results/results.csv`.
  - So the frozen scorecard's inputs never see them. Benefit then comes from the grid's own
    `analysis.benefit` code on that file.
  - Budget rows go to `results/budget.csv` under the category `reserve/heldout`.
- **E7 – Verdict code.** A pure function: `ρ_k` via `stats.spearman`, `ρ̄_w` via `stats.pooled`
  with weights {3, 3}, the verdict via `at_least` / `at_most` (§7.2).
  - Its tests enumerate all 36 pairs of backbone orders and assert the counts 1 / 4 / 4 / 4 / 10 /
    4 / 4 / 4 / 1 of §7.3, plus INCOMPLETE on a missing cell and on a constant-d dataset.
  - Written and merged before any held-out data exists.
  - The descriptive analyses use `analysis_id` 10 and 11 (§7.5).
- **E8 – Throughput reference.** Shape-pass rows become the held-out slots' pilot rates, as in
  `throughput_ref.csv` with source `shape`, for the 75 % rule.
- **E9 – Data.** Nothing to prepare. Raw files, splits, manifests and dataset configs exist since
  P0 (§5.3). The integrity checks run at every training-run start (03 §8.2).

### 9.3 Execution (only if §4's trigger is true)

1. **The trigger.** Read once, from the final P7 scorecard. Write the printed rows, `row3` and
   `chain_held` to the ledger.
2. **The environment.** Check the power limit and thermal state (the 35 → 20 W clamp), then run
   the phase smoke, then the shape pass.
   - Record the micro-batches, peak VRAM and the S5 check in the ledger.
   - A `twopatterns` replacement, if S5 calls for it, is recorded there too, before any final run.
3. **The queue.** Run the `starlightcurves` cells, then the budget projection (§6.4; D4), then
   the `wafer` cells. The grid's QC checklist (05 §5.5) applies to the phase.
4. **The verdict.** Run E7 and the descriptive report (§7.5). The ledger entry records the verdict
   and the paper sentence of §8 that it selects.

### 9.4 Files this amendment freezes (at filing)

- `prereg/amendment-2-heldout-confirmation.md`. `MANIFEST-v1.2` pins it, beside everything
  `MANIFEST-v1` and `MANIFEST-v1.1` pin.
- Later, recorded in the ledger rather than in a manifest, because they do not exist at filing
  (as with the derived files, pr:2083-2089):
  - `configs/runs/MANIFEST-p8.sha256`;
  - `results/heldout/cells.csv`'s sha256;
  - the shape-pass micro-batches.

---

## Appendix: how the numbers in §7 were computed

- **The scripts.** Two stdlib-only Python scripts (they read no file), run with the worktree's uv
  interpreter on the CPU:
  - `scratchpad/HO/ho_criteria.py` enumerates the 720 orders of six cells and the block-structured
    nulls, and simulates the six-cell options;
  - `scratchpad/HO/ho_within.py` enumerates the 36 pairs of within-dataset orders and simulates the
    backbone-step model.

  The scratchpad is temporary. To reproduce without it:
- **The exact null of ρ̄_w** is combinatorics. For one dataset, the 6 orders of three d values give
  3, 2, 2, 1, 1, 0 concordant pairs with |U|'s order. Two independent datasets give 36 equally likely
  pairs of orders. ρ_k is +1, +½, −½ and −1 for 3, 2, 1 and 0 concordant pairs.
- **The six-cell nulls:**
  - N1 enumerates all 720 orders.
  - N2 enumerates 3!·3!·2 = 72 block-separated orders with a random block order.
  - N3 fixes the block order to |U|'s, giving 36 orders.
- **The power model:** d_true = (m − δ, m, m + δ) per dataset, with independent N(0, 1) noise per
  cell; 100,000 draws per δ; seed 20261130.
