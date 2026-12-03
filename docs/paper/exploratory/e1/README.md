# E1: does |U| beat the dimension product? (exploratory)

**Exploratory (pre-declared 2026-11-30); never a verdict.** Specification:
`docs/paper/exploratory-plan.md` §2 (shared definitions) and §3 (E1). This script and its tests
(`tests/exploratory/test_e1.py`) were **written and tested on 2026-12-03, before any final result
existed**, on synthetic fixtures only (`tests/fixtures/synthetic_grid.py`). It has not been run on
the real results.

## What it computes, and why it is built this way

μ's filed count |U| (`unstable_count`) sits close to its ceiling `n_modes` = n_data · n_pred. E1
asks whether |U| ranks the benefit d better than that dimension product:

  Δρ_E1 = ρ_pooled(|U|, d) − |ρ_pooled(n_modes, d)|

This is H5's comparison with `n_modes` in the place of a control. So that nothing about it can be
chosen after the data, everything is H5's: the same paired bootstrap stream (analysis id 6,
B = 10,000), the same replicates, the same paired drop, the 10th-percentile lower bound, the 0.10
margin and H5's own tie-aware predicates for the reading.

**Why the script re-runs H5 first (the faithfulness check).** H5's replicate loop lives inside
`robustness.h5`, so E1 cannot just ask it for an extra statistic. The script therefore mirrors that
loop (`rebuild`) and adds `n_modes` beside C1–C6. `n_modes` is a fixed number per cell, so
evaluating it draws nothing. The mirror then consumes H5's random stream exactly as H5 does.

A mirror can drift from the original, so the script proves it has not. It calls `robustness.h5`
exactly as `scorecard.evaluate` does, on the inputs `scorecard.load_inputs` reads. It reports E1
only if the mirror gives H5's Δρ̂ and bound for every control C1–C6 **bit for bit**. If a
`scorecard.md` is present, it also checks that the report's printed H5 table shows those values.
If either check fails, `e1.json` holds no E1 number and says why (plan §3: "If it does not, E1 is
not reported").

## How to run it

After the final scorecard has run (P7), from the repository root:

```sh
uv run --frozen --offline --no-sync python -I docs/paper/exploratory/e1/e1.py \
    --root <repo-root> --out <dir>
```

- `--root`: the same root the scorecard's `--root` takes (it holds `results/`, `runs/` and
  `configs/`).
- `--out`: a directory. It is created if needed.
- `--scorecard PATH` (optional): the scorecard report whose H5 table is cross-checked. The default
  is `ROOT/results/scorecard.md`. If that default file is absent, the cross-check is skipped and
  `e1.json` records that. A path given explicitly must exist.

It runs on the CPU only (0 GPU-h, 0 GB VRAM). On the synthetic 24-cell grid it took about 2 minutes:
reading the inputs, then two passes of 10,000 replicates (H5 itself, then the mirror).

Exit codes: **0** E1 reported; **1** not reported, because the faithfulness check failed
(`e1.json` says why); **2** a required input is missing (nothing is written).

## What it reads

- `ROOT/results/results.csv`, `ROOT/results/cells.csv`, `ROOT/runs/*/` and `ROOT/configs/`. These
  are read by `scorecard.load_inputs`, exactly as the final scorecard reads them. Partial runs are
  refused, as the final scorecard refuses them.
- `prereg/predictions-v1.csv`: `unstable_count` (|U|) and `n_modes`, as filed, sha256-checked by
  `frozen.load_predictions`.
- Optionally `scorecard.md` (see `--scorecard`).

## What it writes

Into `--out`:

- `e1.json`: canonical JSON (`jepa_mu.utils.hashing.canonical_json`). Every number appears as a
  string, twice. The **printed** string uses `scorecard.fmt`'s 4 decimals, and the results
  template copies it. The **exact** string is `repr`, which round-trips the double.
  - `faithfulness`: per control, H5's and the mirror's exact Δρ̂ and bound, `bit_equal`, the
    printed strings, and the `scorecard.md` cross-check. Also `reproduced` and, if false,
    `not_reported_because`.
  - `e1` (printed) and `e1_exact`: `null` unless `reproduced`. They hold the results template's
    `{{e1.…}}` fields (`docs/paper/drafts/results-template.md`, the E1 paragraph):
    `delta`, `bound`, `rho_modes`, `ci.lo`, `ci.hi` and `reason`. They also hold the `reading`
    (`beats`, `ties_or_beaten`, `not_separated` or `undefined`) and the `template` it selects
    (T-E1-1 … T-E1-4). The descriptive extras are there too: ρ_dom(n_modes) and ρ_dom(|U|) per
    domain, ρ_pooled(|U|), the weights, the paired drops, and the discarded-replicate counts.
  - `inputs` and `code`: the sha256 of each input file and of each analysis module the numbers
    depend on (this script included).
- `digest.txt`: the sha256 of `e1.json`, in `sha256sum` format. The results template's §11 fill
  record cites it.
