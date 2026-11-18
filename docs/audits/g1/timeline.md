# G1 pre-freeze timeline: what existed, and who had seen it, when (2026-11-18)

**Why this file exists.** A pre-registration is only credible if no decision could have been
steered by data it was meant to be blind to. P0 produced μ values, *no training and no
benefit data*, before some rules were settled. This file states, to the second, when each
user decision was made relative to when the P0 outputs existed and when anyone had read
them. The prereg's §15 part C relies on it.

**Source and clock.** The timestamps are from the controlling session's own transcript.
Claude Code records every message, tool call and tool result with a timestamp. That
transcript stays on the laptop and is not committed, because it is the user's private
session log. The times are from the laptop clock, the same clock as `date -u` and as every
other local time in the ledger and the prereg.

The laptop clock read ≈ 328 s *behind* GitHub's server clock on 2026-11-18. That was
measured at local 18:30:44Z against the `Date` header of api.github.com, 18:36:12 GMT. The
offset does not change the order of events below. The ledger's `progress.md` times are
when the controller *wrote* each record, a few seconds after the event, so they differ
slightly from the times here.

| Laptop clock (UTC) | Event |
|---|---|
| 14:25:58 | P0 `predict` starts at code commit `81a9bec` (run log `docs/audits/p0/`) |
| 14:34:35 | Closure questions Round 1 (Q1–Q4) are put to the user. `predict` is still running, and no P0 output exists. |
| 14:42:01 | `predict` finishes writing the P0 outputs, and the full `verify` re-run starts |
| 14:57:05 | **The user answers Q1–Q4.** Nothing from P0 has been read by the controller or shown to the user. |
| 14:57:52 | Round 2 (Q5–Q8) is put to the user. Its text was written without reading P0 outputs. |
| 14:58:35 | **The user answers Q5–Q8** |
| 14:58:45 | The P0 script's completion result (`verify` rc 0) reaches the controller |
| 14:58:54 | **The controller reads P0 outputs for the first time** (`ls prereg/mu-v1`, then the CSV) |
| 15:01:23 | The P0 saturation finding is put to the user, with the numbers. This is the first time the user sees μ values. |
| 16:05:06 | **The user decides: "Freeze as filed + disclose"** |
| 16:32:42 | The private-remote name question is put to the user |
| 17:59:24 | **The user answers: `jepa-mu-prereg`, private** |
| 17:59:38 | The user steps away: "continue 100% autonomously (no questions" |
| 18:30:38 | arXiv Atom API check of 2610.02344: latest v1, published = updated 2026-10-01T18:16:38Z (`arxiv-2610.02344-atom.xml`) |
| 18:30:35–18:48:21 | Full bitwise `verify` (checks 1–3) with `prereg/MANIFEST-v1.sha256` present: exit 0 (`verify-full.log`) |

**How "not read" was checked.** Between 14:30 and 15:10, every tool call the controller made
was searched for any path under `prereg/mu-v1`, `prereg/predictions-v1.csv`, the P0 logs and
the P0 script. The first such call is at 14:58:54. Subagents were not running anything on
P0 outputs in that window, and P0's outputs did not exist before 14:42:01.

**What came after the μ values had been read** (14:58:54 onward). μ values only: no GPU run,
no training and no benefit data existed at any point before the freeze.
- the user's P0 decision;
- the controller rulings R-a…R-g;
- the `cells.csv` pin;
- the `analysis_id` table;
- the final-review disclosures;
- every docs commit after `19459bd`.

prereg §15 part C lists them.

## Before P0, the G1 checklist (added at Entry 6)

Same source and clock as above. Both answers came before P0 started (14:25:58).

| Laptop clock (UTC) | Event |
|---|---|
| 13:02:43 | The user answers the G1-checklist questions: the TAB ID rule and absolute 12 confirmed; a one-sided domain excluded; the TS span Geometric(1/4) kept; AudioMNIST MIT confirmed (ledger Entry 5) |
| 13:26:23 | The user answers: H2 needs ≥ 2 scored domains (the progress record has no time for this decision; prereg §16.4 item 19) |

## The freeze and the push (added at Entry 6)

| Laptop clock (UTC) | GitHub clock (UTC) | Event |
|---|---|---|
| 19:18:32–19:22:05 | | `freeze.sh`: the fill; `test_prereg` 4 passed; `make check` 744 passed; `verify --hash-only` exit 0; the freeze commit `8051120`; the tag `prereg-v1` (`freeze.log`) |
| 19:22:21 | 19:27:54 (`created_at`) | `gh repo create jepa-mu-prereg --private --source . --remote origin` |
| 19:22:26–19:22:30 | **19:28:02** (activity `branch_creation`, after = `8051120`) | `git push origin phase1-p0` |
| 19:22:30–19:22:33 | **19:28:05** (`pushed_at`) | `git push origin prereg-v1` |
| 19:22:57–19:26:34 | | A fresh clone *from GitHub* at `prereg-v1` passes: 124/124 OK, hashes equal the tag message, `make check` 744 passed (`fresh-clone-prereg-v1.log`) |
| 19:26:45–19:43:03 | | The full bitwise `verify` from that clone exits 0 |

The laptop-to-GitHub difference here, ≈ 5 min 30 s on each push row, matches the measured
≈ 328 s clock offset plus the few seconds each push took.
