# Clean-room audit scripts (verbatim evidence)

These are the scripts the three clean-room checks ran. Each check wrote its own independent
implementation from the specs alone, then compared it with production. The reports are:

- `../cleanroom-mu-estimator-2026-11-18.md` → `mu/` (`oracle.py` is the independent μ
  estimator; `compare.py`, `bitcheck.py`, `probe_counter.py`, `alt_readings.py`,
  `rerun_report.py` are the comparisons and probes)
- `../cleanroom-tokenizers-2026-11-18.md` → `tokenizers/`
- `../cleanroom-masks-2026-11-18.md` → `masks/`

**Why they are kept verbatim and excluded from ruff.** They are evidence: the reports'
numbers come from running exactly these bytes. Reformatting or lint-fixing them would make
the archived code differ from what produced the results. `ORIGINALS.sha256` pins the bytes
(run `sha256sum -c ORIGINALS.sha256` from this directory). `pyproject.toml` excludes this
directory from ruff for the same reason. They are not part of the `jepa_mu` package and are
not in the frozen set.

**How to re-run.** Each report gives its commands. The scripts expect the repo's `uv`
environment (`uv run --frozen python -I <script> …`); several write their outputs under a
scratch directory passed on the command line or set at the top of the script, and some
read `data/processed/` (train split only).

**`g1/`, the G1 freeze scripts** (added 2026-11-18, archived verbatim). These are the two
scripts the controller ran to freeze the pre-registration. Their output is
`docs/audits/g1/freeze.log`.
- `freeze.sh` checks that the certified bytes have not changed since `f21e44b`, then fills the
  placeholders, runs the tests, makes the one freeze commit and makes the annotated tag. It
  does not push.
- `fill_freeze.py` fills the prereg's three `[TBD-FREEZE]` placeholders, and aborts unless each
  one matches exactly once.

Both contain absolute paths to the controller's scratch directory, which no longer exists.
Read them as a record of what was run, not as tools to re-run.
