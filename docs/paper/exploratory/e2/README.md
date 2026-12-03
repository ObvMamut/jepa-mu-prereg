# E2: where e\* sits, and whether L2 and C6 ride on it

**Exploratory (pre-declared 2026-11-30); never a verdict.** This is the script for
`docs/paper/exploratory-plan.md` §4, which answers referee review r2's item W3 (threat I2). It
cannot change any H1–H5 verdict or tree row. It only fixes how H4's and H5's verdicts may be
worded.

**Written and tested on 2026-12-03, before any final result existed.** It was tested on
synthetic fixtures only (`tests/exploratory/test_e2.py`). No real result was read, and the script
was never run on the repository's own data.

## What it computes

- **E2a, the e\* table (§4.1).** This is engineering only: it has no benefit, no μ and no
  reading rule. There is one row per final run of the 24 grid cells: Arm P (seeds 0–2) and, as a
  companion, Arm S (seeds 0–4). Each row has:
  - e\*, the best epoch;
  - e_stop, the plateau epoch, or else the epochs trained;
  - `primary_stopped_by`;
  - W_ep, the stopper's warm-up epochs;
  - E_cap, the cell's epoch cap;
  - e\*/e_stop, e\*/E_cap and e\* − W_ep.

  A run is flagged *early-e\** iff e\* ≤ W_ep. For each cell, the table gives the seeds' values,
  their median and the flag counts.
- **E2b (§4.2).** It re-reads two pre-registered statistics on two endpoints:
  - H4's L2 = Spearman(early-rank slope, ·), per domain;
  - H5's Δρ(|U|, C6) = ρ_pooled(|U|, ·) − |ρ_pooled(C6, ·)|, pooled.

  The two endpoints are Δ_fix (Arm P seed 0 at the fixed horizon) and Δ_0 (the same seed at its
  primary checkpoint, against the same Arm S mean). The cells are those with Δ_fix. The script
  reports δ_L2 = L2_0 − L2_fix and δ_C6 = Δρ_fix − Δρ_0, each read at the plan's 0.10 margin.
  These are point estimates only: no interval, and no random stream.

  Each endpoint gets H5's paired drop of its own. If the two drops differ (a domain whose
  Spearman is undefined on one endpoint only), Δρ_fix and Δρ_0 pool different domains, and the
  summary's `e2b.pooled.domain_sets_differ` is `true`. The values and the reading code are
  unchanged; the flag is there so nobody reads δ_C6 without seeing it.

## Why the numbers can be trusted to be the scorecard's

- **Same loader, same helpers.** The script reads its inputs through the scorecard's own loader
  (`scorecard.load_inputs`). Δ_0 is computed by `benefit.delta_fix` itself, on the cell's rows
  with seed 0's primary rows put in place of its hfix rows. L2 and ρ(|U|, ·) come from H4's
  per-domain function, and the paired drop and pooling from H5's.
- **A faithfulness check runs first.** Before any Δ_fix is read, the same code is run on the
  primary d over the complete cells. It must reproduce the scorecard's H4 L2 and ρ(|U|, d), and
  H5's Δρ̂ for control C6 with its paired drop, bit for bit. If it does not, nothing is written
  and the exit code is 3.
- **The exports are cross-checked.** `benefit.csv`'s Δ_fix and `predictors.csv`'s two slopes must
  equal what the loader recomputes from the same inputs.

## How to run it

Run it after the final scorecard has written `results/benefit.csv` and `results/predictors.csv`,
on the CPU:

```
CUDA_VISIBLE_DEVICES= uv run --frozen --offline --no-sync python -I \
  docs/paper/exploratory/e2/e2.py --root <repo-root> --out <output-dir>
```

`--out` may not be `--root` itself, and may not lie inside its `results/`, `runs/` or
`configs/`. Both are refused (exit 2) before anything is read or created.

## What it reads (read-only, under `--root`)

| Input | Used for |
|---|---|
| `results/results.csv`, `results/cells.csv`, `runs/*/config.yaml`, `runs/*/mediators.jsonl`, `runs/*/eval/primary.json` | the scorecard's loader: Δ_fix, Δ_0, the slopes and C6 |
| `results/benefit.csv`, `results/predictors.csv` | Δ_fix, its status and the predictors, as exported (cross-checked) |
| `runs/{run_id}/train_summary.json` | e\*, e_stop, `primary_stopped_by`, spe |
| `configs/runs/{run_id}.yaml` (typed against `configs/`) | the schedule that sets W_ep |
| `results/cells.csv` column `epoch_cap` | E_cap (amendment 1's per-cell cap; the tabular time caps) |
| `prereg/predictions-v1.csv` (the repository's, sha256-checked) | \|U\| |

## What it writes (into `--out`)

| File | Contents |
|---|---|
| `e2a_runs.csv` | the e\* table, one row per final Arm P and Arm S run |
| `e2a_cells.csv` | per cell and arm: each seed's values, the medians and the early-e\* flags |
| `e2b_cells.csv` | per grid cell: Δ_fix and its status, Δ_0, the two predictors, whether the cell is in E2b (and why not), and seed 0's e\* position |
| `e2_summary.json` | canonical JSON: `inputs` (below), the faithfulness check, the E2a counts, and E2b per domain and pooled, with each reading's code and the plan's sentence |
| `digest.txt` | the sha256 of each file above, in `sha256sum` format |

The summary's `inputs` pins every input file E2 read:

- `results.csv`, `cells.csv`, `benefit.csv`, `predictors.csv` and `predictions-v1.csv`, each by
  its sha256;
- four families of files, each by `n_files` and `manifest_sha256`, the sha256 of their
  `sha256sum`-format manifest (`<sha256>  <path under --root>` lines sorted by path, the format
  `utils.hashing.write_sha256_manifest` writes; computed in memory, not written):
  - `train_summaries`: E2a's `runs/{run_id}/train_summary.json`, one per final;
  - `run_configs`: E2a's `configs/runs/{run_id}.yaml`, one per final;
  - `loader_run_files`: every file the scorecard's loader read under `runs/` (`config.yaml`,
    Arm P's `train_summary.json` and `mediators.jsonl`, the attentive `eval/primary.json`);
  - `backbone_recipes`: `configs/backbones/{bb}.yaml`, the frozen recipes `read_run_config`
    checks every run config against.

The names are the paths E2 read under `--root`, never resolved: if `runs/` (or a file in it)
is a symlink to another disk, the manifest still says `runs/...`, and the digest is the same as
from a plain copy. One file read is not pinned here: the prereg manifest that
`frozen.load_predictions` checks `predictions-v1.csv` against (`predictions-v1.csv` itself is).

To check a fill record against a root, recompute a manifest's digest with
`write_sha256_manifest(paths, root, out)`. That function resolves each path, so it needs the
files physically under `root`. Behind a symlink, hash the sorted lines
`<sha256>  <path under --root>` instead, which is what E2's `_manifest` does.

No timestamp and no absolute path enters an output, so the same inputs give the same bytes.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | the outputs were written |
| 2 | a required input is missing, or `--out` is `--root` itself or lies in its `results/`, `runs/` or `configs/` |
| 3 | the faithfulness check failed; nothing is written |
| 1 | an inconsistent input (traceback): for example, exports that are not the scorecard's, or a `train_summary.json` whose stop epoch disagrees with its own rows |
