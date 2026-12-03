# Report — disclosures r4: incidents through P6, the Arm S cap/clock finding, Arm S's stop rule

**Date:** 2026-12-03, after the P6 gate. **Branch:** `paper/disclosures-r4`, from `main` `e9f3519`.
**Source of every fact:** the gate ledger, `results/gate-ledger.md`, Entries 17–21. Entries 17–19
were read on `main`; Entries 20–21 with `git show p6-run:results/gate-ledger.md`. Lines 1–2800 are
identical on both branches, so every ledger line number below is valid on either. No result file,
interim table, `runs/` file or scorecard was opened.

**What the report covers:** each change with its file and line (lines as committed), the ledger
entry and line behind each fact, the guard-list check, the build check, and what is left open.

---

## 1. The incident table (owed item 1)

### `appendix-reproducibility.md`

| Line | Change | Ledger source |
|---|---|---|
| 595–597 | A lead sentence: the table lists every incident through P6, interruptions and other queue events | — |
| 603 | Row 3's `[[TBD: Entry 17's figure]]` is filled: 482.15 GPU-s, 0.134 GPU-h | E17 l. 1980 |
| 604 | **Row 4**, P4's EC clamp and throughput halt (ledger P4 Incident 2): 08:57:34Z, ratio 0.2455 at 10:26:53Z, the trigger reading, unaffected sweep result, ≈ 0.95 GPU-h, 35 W back at 10:30:37Z, relaunch 10:31:42Z | E17 l. 1829–1833, 1988–2025 (1993, 2009–2012, 2014) |
| 605 | **Row 5**, P4's two AC losses (P4 Incident 3): 673 s of 1,397 s, ≥ 230 s and the unresolved end, ratio 0.874, the 20 min 12 s PF09 wait | E17 l. 2028–2058 (2033–2039, 2043–2049) |
| 606 | **Row 6**, P4's guard stop on an Arm P final (P4 Incident 4): 19:33:15Z, battery 96 %, epoch 36 at 19:29:54Z, discarded epochs 37–38, 84.5 GPU-s, relaunch 20:03:25Z after 60 s at 35 W, the guard's only P4 action | E17 l. 2132–2146 |
| 607 | **Row 7**, P5's EC clamp (guard stop 1): 11:35:22Z, killed after 48 s before any checkpoint, logged `lost`, attempt 2 11:39:54Z–11:59:42Z, relaunch 11:39:20Z | E18 l. 2467–2474; E18 l. 2516 (the 4 min) |
| 608 | **Row 8**, P5's first SW-slowdown halt: `helena-b1-sup-s1`, 0.7368, 30 epochs, 712 MHz, 35 W and AC on, cool-down rule, relaunch 16:34:45Z, ≈ 6.5 min | E18 l. 2494–2499; E19 l. 2612–2617 |
| 609 | **Row 9**, P5's second halt and the physical fix: `helena-b1-sup-s3`, 0.6814, 28 epochs, 64 of 71 samples, s2 at 0.866, ~93 °C, the hold, the raised rear on the 75 W supply, relaunch 18:08:36Z, 1 h 7.6 min | E18 l. 2500–2507, 2516 |
| 610 | **Row 10**, the P6 smoke #1 failure: `e9f3519`, 23:08Z, the base-run / `hfix` / `max_steps` defect, resume and SDPA checks passed, fix on `p6-run` (`7c3e732`, `584cf34`, `dd07d05`), review, `make check`, smoke #2 passed at `dd07d05`, training code and configs untouched, record kept, launch 00:07:07Z | E20 l. 2823–2852, 2879–2882 |
| 611 | **P6 row** (no incident): 00:07:07Z–07:12:38Z, 6/6 on attempt 1, 0 relaunches, halts, guard stops; 0 busy samples ≤ 21 W, 0 off AC, 0 % SW and HW slowdown, GPU max 75 °C | E20 l. 2867–2875; E21 l. 2931–2932, 2948–2951 |
| 613–616 | Sources line per row; the laptop clock ran 340–363 s slow over P4–P6 | E17 l. 1784; E18 l. 2409; E19 l. 2544; E20 l. 2805; E21 l. 2896 |
| 618–621 | Which incidents interrupted a checkpointed attempt (1–3, 6), which did not (7, logged `lost`), and which interrupted none (4, 5, 8, 9) | E17 l. 2140 (row 6 charged to its own row); E18 l. 2469 |
| 623–636 | **The power guard**, explained for the reader: what it reads, when it stops, the SIGTERM sequence, why (cap_S), and that it cannot see SW slowdown | E17 l. 2087–2099; E18 l. 2496 (limit at 35 W during the slowdown) |
| 649–654 | How the relaunches of incidents 6–9 went: 60 s of AC at 35 W, the cool-down, the phase commits, the no-hold rule, D28 A for P6 | E17 l. 2142–2143; E18 l. 2471–2472, 2498, 2505–2507; E19 l. 2634–2637 |
| 656–661 | **The physical fix and what followed**: 1 h 18 min lost to heat in P5; 57 rows after the raise with no halt; 26 trained rows at 1.023–1.054; 0 % SW slowdown from `helena-b1-sup-s4` on; P6 7 h 05 min with no thermal event | E19 l. 2638; E18 l. 2510–2512; E20 l. 2867 |
| 663–665 | "three resumed runs" → four (incidents 1–3 and 6) | E17 l. 2144 |
| 667–673 | The bill: GPU re-execution is minutes; the larger GPU cost was the slow clamped row (≈ 0.95 GPU-h); calendar cost ≈ 215 h (the idle column summed: 213 h before, plus 4 min 49 s, 20 min 12 s, 30 min 10 s, ≈ 4 min, ≈ 6.5 min, 1 h 7.6 min); the planned P5 stop (2 h 29 min) is named and kept out of the table and the sum | E17 l. 2014; E18 l. 2489–2493, 2516 |

**Counts updated so they agree with the table** (same file):

| Line | Change | Ledger source |
|---|---|---|
| 5–7 | Status: a third revision (2026-12-03) | — |
| 22 | Sources: Entries 6–16 → 6–21 | — |
| 130–131 | "after an outage … both times" → "after an unplanned shutdown (incidents 2 and 3)", since P5's planned shutdown had no hand fingerprint check on record | E18 l. 2492 |
| 222–226 | `reserve/lost`: "no attempt has done so yet" was no longer true. Now: none through P4; P5's incident 7 was logged `lost`; the P5 gate shows 0.002 h there | E18 l. 2469; E19 l. 2719 |
| 370–374 | §D.3.4 smoke table: the `P5, P6 [[TBD]]` row becomes P5 (`de92d61`, pass 60.0 s, 18 shapes), P6 #1 (`e9f3519`, resume test passed), P6 #2 (`dd07d05`, pass 59.1 s, 2 shapes); "Two smoke failures" → three | E18 l. 2448–2452; E20 l. 2825, 2848–2849 |
| 385–389 | §D.3.4: a third bullet, the P6 base-run defect, pointing to incident 10 | E20 l. 2826–2831 |
| 554 | Mermaid `accDescr`: "three times so far" → five through P6 (one OOM kill, two shutdowns, two guard stops); four resumes, one restart from step 0 | E17 l. 2132–2144; E18 l. 2467–2473 |
| 574–575 | Mermaid note: the two guard stops added | same |
| 588 | "Since the P4 incident" → "Since the P4 outage (incident 3)", because P4 now has four incidents | — |
| 842 | "the two smoke-check defects" → "the three smoke defects" (note to the reader) | E20 l. 2823 |

### `appendix-preregistration.md`

| Line | Change | Ledger source |
|---|---|---|
| 5–6 | Status: a third revision (2026-12-03) | — |
| 443–456 | §A.4.4 "Two smoke-check defects" → "Three smoke defects": the P6 defect, how it was proven (regression tests red then green), that it touched only the smoke harness (in no manifest) and left training code and configs alone, the run branch `p6-run` (Entry 7's precedent), P6 at `417348c`, the merge approved at the P6 gate | E20 l. 2833–2835, 2852, 2879–2882; E21 l. 2905–2907, 2963 |

### `threats-to-validity.md` (I4 and I6 count incidents too)

| Line | Change | Ledger source |
|---|---|---|
| 363–375 | I4: "Three runs … so far" → four through P6, with the P4 Arm P final as the fourth; the `[[TBD: P4–P6 incidents]]` placeholder is replaced by the P5 restart from step 0 and the incidents that interrupted no run | E17 l. 2132–2146; E18 l. 2467–2473; E21 l. 2931–2932 |
| 381, 387, 389 | I4: "three" resumes → four (the fourth also loaded `last`, not FordA) | E17 l. 2144 |
| 437–445 | I6: "Three defects" → four, adding the P6 smoke harness | E20 l. 2826–2831 |
| 451–453 | I6 mitigation: "tests, the smoke harness or evidence capture"; Entries 7, 14, 16 and 20 | E20 l. 2835 |
| 459–462 | I6 not covered: the P6 fix was the controller's ruling alone; P6 ran at a commit the investigator had not seen; the merge was approved at the P6 gate | E20 l. 2879–2882; E21 l. 2963 |

---

## 2. The Arm S cap/clock finding, in the limitations (owed item 2)

The drafts keep their compute-parity threat in `threats-to-validity.md` I1 ("Compute is matched in
measured GPU time on a throttling laptop"). The discussion's §6.3 does not carry compute-parity
threats (the mask-draw bias is not there either), so it was not edited.

| Line | Change | Ledger source |
|---|---|---|
| 12–14 | Status: revised 2026-12-03 | — |
| 31 | Sources: Entries 6–16 → 6–21 | — |
| 53 | Overview row I1: mitigation "one machine and regime" → "one machine; throughput checks and a power guard"; residual "the thermal effect is not estimated" → "parity needs equal clocks, and laptop thermals broke it in two tabular cells" | E19 l. 2639, 2699 |
| 134–140 | Mitigation "one regime" was no longer true: the regime changed when the rear was raised; the last 26 trained P5 rows and all of P6 ran with no SW slowdown | E18 l. 2505, 2510–2512; E19 l. 2716; E21 l. 2950 |
| 141–144 | "A stable derate (two summaries)" → "A tracked derate": 0.9574, 0.9697, 0.8895, 0.9509, 0.9755, and why a weekly median cannot show per-cell parity | E19 l. 2712; E17 l. 2265–2270; E21 l. 2991–2993 |
| 145–149 | "A throughput halt … None has." was no longer true: three halts (P4 clamp row, two helena-b1 S finals); the halted rows stand as run | E17 l. 1830–1833; E19 l. 2569, 2612–2617 |
| 150–153 | New mitigation: the power guard, and the gate checks that found every final clean of clamps and off-mains time | E17 l. 2087–2099, 1915–1923; E19 l. 2644–2653; E21 l. 2950 |
| 177–222 | **The finding** (new "Not covered" item): the ruling (record + limitations, no re-run); why the clock matters under a GPU-second cap and only where the cap binds; the 10-row table (stop reason, epochs, GPU-s / cap_S, median SM clock, S/P ratio) with the P medians 1252 and 1222 MHz and the half-epoch overshoot rule; helena-b1 against S (712 MHz seeds got 30 and 28 epochs, ~1100 MHz seeds 35 and 36, plateau would have fired at 38–41, s4 plateaued at 36 with 99 GPU-s spare); jannis-b1 toward S (1.10× clock, P at 86 % SW slowdown, cap after 18–19 epochs, ≈ 10 % more work); the other seven cells (plateau stops, S/P 0.88–1.11); the P4 precedent (sc35-b1 S at 1042–1072 vs P 1080–1147 MHz, a workload property; parity held in the pre-registered sense); why neither safeguard caught it (s2 at 0.89 of P's clock passed at 0.866) | E19 l. 2634–2639, 2658–2672, 2674–2699; E18 l. 2502, 2518–2521; E17 l. 1924–1936 |
| 224–225 | "We do not estimate how much thermal variation moves an S stop epoch" → "Beyond the cells above, …" | — |

The finding states epochs, clocks, GPU-seconds and stop reasons only. It names directions of the
parity break ("against Arm S", "toward Arm S"), as the ruling does, and no benefit, correlation or
sign.

---

## 3. Arm S's stop-rule mechanism, next to SC's (owed item 3)

**Where SC's disclosure was.** It was not in the drafts. At `e9f3519` neither Methods nor either
appendix discusses SpeechCommands' stop-rule mechanism (`grep` for `sc35__b1`, "warmup floor",
`W_ep + p` and "inside the warmup" over `docs/paper/drafts/` finds only the rule's definition).
The ledger's pointer "SC's (Entry 16)" (E19 l. 2592, 2655) does not match the ledger itself: the
SC mechanism is recorded in **Entry 17**'s `sc35__b1` variance review (E17 l. 1809–1825), and
Entry 16 records AudioMNIST's plateau epochs. I cite Entry 17 for SC.

**Where it went.** A new paragraph in `methods.md` §4.3.3, right after "How Arm S stops", where
the plateau floor (Eq. 14, Table 3) and the compute cap are defined. It covers SC (Arm P) and its
tabular counterpart (Arm P and Arm S) in one style.

| File:line | Change | Ledger source |
|---|---|---|
| `methods.md`:17–18 | Status: revised 2026-12-03 | — |
| `methods.md`:826–845 | **How the stop rules fired, as run.** Why the floor `W_ep + p` sets the stop when `e*` falls inside the warmup. SC (P4), Arm P: `e*` at 2–5 against a 4-epoch warmup, the earliest of P2–P4; all nine primaries plateau stops; `sc35__b1` stops at 12, 13, 12; the rule re-traced by hand and the spec allows `e*` inside the warmup. Tabular (P5), Arm P: all 27 `e*` inside the warmup, plateau at the floor (Adult 60, Helena 32, Jannis 15); seed 0 continued to `H_fix`. Tabular (P5), Arm S: **37 of 45 by plateau** (Adult at the floor 60, Helena 32–40, Jannis 17–23) and **8 by `compute_cap`** (Helena B1 s0–s3, Jannis B1 s0, s1, s3, s4), pointing to threat I1. The rules ran as written; Δ_fix is the protocol's answer to an early primary | E17 l. 1736, 1809–1822; E19 l. 2654–2657; E18 l. 2488, 2518–2521 |
| `methods.md`:1917 | Anchors table, §4.3.3 row: "the stops as run: Entries 17–19, threat I1" | — |

Methods promises no probe outcome, so the paragraph does not mention that `sc35__b1`'s variance
review was triggered by a seed SD; it cites only the stop epochs and the re-trace.

---

## 4. Guard-list check

- **List:** `.superpowers/sdd/2026-11-19-phase3-grid-stack/scratchpad-backup-20261130/interim-nums.txt`,
  25 numbers.
- **Checked:** every added line of the staged commit, `git diff --cached -U0 | grep '^+' | grep -v '^+++'`:
  398 lines, 230 in the four drafts and 168 in this report. Each was tested with
  `grep -c -F -f <list>`, once for the numbers as listed and once with the leading sign stripped.
- **Result:** 0 matches as listed, 0 matches unsigned. A keyword scan of the drafts' added lines
  for ρ, Spearman, benefit and accuracy values found none.

---

## 5. Build check

`latex/build.py --branch all --title T1` (run with the project venv) converted all 10 drafts with
one warning, which predates this change (a `results-template` heading number). `latexmk` then built
`build/main.pdf`: 150 pages, exit 0, 0 undefined references and 0 overfull hboxes in `main.log`.
`pdftotext` shows the new I1 table, the Methods paragraph and the P6 row in the PDF.

---

## 6. Concerns and open items

1. **Scope: P4's incidents were included.** The placeholder covered "P4–P6", and Entry 17 owes
   Incidents 1–4 in this table (E17 l. 1789), but only Incident 1 was there. So rows 4–6 add P4
   Incidents 2–4, and row 3's `[[TBD]]` is filled. The counts in §D.2.2, §D.3.4, the mermaid
   diagram, §A.4.4, I4 and I6 follow from the new rows.
2. **The ledger cites the wrong entry for SC** (§3 above). The text cites Entry 17. The ledger is
   append-only, so a later entry could record the correction.
3. **Exposure.** To check the "Entry 16" citation, I read the head of Entry 16 (ledger
   l. 1482–1530). Line 1506 there is a one-line summary of the P3 interim. I did not copy it or
   use it, and the guard check is clean. I opened neither interim table block (l. 1351–1480,
   1589–1706) nor any forbidden file.
4. **`reserve/lost`.** The P5 gate shows 0.002 h there (E19 l. 2719). The attempt that incident 7
   killed ran 48 s, about 0.013 h (E18 l. 2469). The ledger does not itemise the charge, so the
   text gives both facts without equating them. The investigator may want to reconcile them
   against `results/budget.csv`.
5. **TBDs that Entries 17–21 could fill, left alone as outside this brief:**
   - the §D.6 throughput table (P4–P6) and its derate table. P4's median over all 36 checks is
     not in the ledger: only the 35 passing checks' median is;
   - the §D.5 disk rows;
   - §D.3.5's merge, CPU-check and per-shape results;
   - I5's P5/P6 smoke results;
   - I2's `[[TBD: P4–P6]]` (the `sc35__b1` variance fact owed by Entry 17);
   - §D.0's gate dates, and §D.1.4's driver and kernel confirmation and clock offsets;
   - the §A.6 delegation table, which stops at Entry 16.
6. **One process slip.** One one-line text replacement in `methods.md` was made with the system
   `python3` instead of an edit tool or the project venv. It touched no project code. The build
   ran under the project venv.
