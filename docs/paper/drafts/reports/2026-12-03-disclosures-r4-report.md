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

---

## Round 2 (2026-12-03): the engineering placeholders Entries 17–21 can fill

The coordinator's round-2 brief: fill §D.0, §D.1.4, §D.2.3's totals, §D.3.5, §D.5, §D.6, I5 and
§A.6 from Entries 17–21 only, and leave I2's `[[TBD: P4–P6]]` alone. One new commit on top of
`813881d`; that commit is not amended. The ledger is the `p6-run` copy
(`git show p6-run:results/gate-ledger.md`, 3,074 lines; lines 1–2,800 equal `main`'s). "E*n*
l. *k*" is Entry *n*, ledger line *k*. Line numbers on the left are this commit's.

### What changed, and where each fact comes from

**`appendix-reproducibility.md`**

| Line(s) | Change | Source |
|---|---|---|
| 7–10 | status: the fourth revision | — |
| 40 | mermaid `accDescr`: P2–P6 done | E21 l. 2893 |
| 52–55 | §D.0 gate dates: P4 2026-12-01, P5 2026-12-02, P6 2026-12-03; P7 runs from `main` after the merges; `[[TBD: P7's date]]` | E17 l. 1710; E19 l. 2543; E21 l. 2896, 2905–2908 |
| 144 | driver 595.112.07 and kernel 6.18.63_1 at the P4 relaunch | E17 l. 1964–1967 |
| 145–147 | the fingerprint matched before the P5 and P6 smokes | E18 l. 2440; E20 l. 2821 |
| 148–150 | no package update until P6 ends (D23); the kernel at P6's end stays `[[TBD]]`, since no later entry reads it | E17 l. 1785, 1895 |
| 153–159 | clock offsets 347, 340, 353, 354, 355, 363 s; D23 closes the time-sync daemon | E17 l. 1711, 2227–2231; E18 l. 2409; E19 l. 2544; E20 l. 2805; E21 l. 2896; E17 l. 1895 |
| 282–286 | phase rows P4 18.577, P5 32.261, P6 7.084 h; smoke 0.135, 0.070 h; P7 is one uncharged CPU row; grid total through P6 77.062 h of 300 (25.7 %) | spend 37.717 / 69.978 / 77.062 h at E17 l. 1826, E19 l. 2605, E21 l. 2936; `reserve/phase-smoke` 1.186 / 1.321 / 1.391 h at E17 l. 2274, E19 l. 2720, E21 l. 2996; P7 at E21 l. 2908. Arithmetic: differences of the gate totals |
| 288–294 | how the rows are computed; the rounding note (7.015 + 0.070 = 7.085 against a 7.084 difference); `reserve/lost` 0.002 h first appears at the P5 gate | E21 l. 2995–3004; E19 l. 2719; E17 l. 2273–2282 (no `reserve/lost` line) |
| 296–299 | P6 trainers 20,134 GPU-s = 5.59 GPU-h against about 30 h planned; seeds 1–2 plateau at epoch 30, seed 0 to the 200-epoch horizon | E21 l. 2947; E20 l. 2869, 2876 |
| 301–302 | TBD for anything charged after P6: E5 (≤ 2 GPU-h, conditional) and amendment 2 (only if its trigger holds) | E17 l. 1898, 1749; E21 l. 2923 |
| 309–312 | projections 72.626, 77.380, 77.062 h | E17 l. 1826; E19 l. 2608; E21 l. 2944 |
| 316–319 | no ladder activation; 32.1 % of 240 h, 25.7 % of 300 h | E17 l. 1828; E19 l. 2610; E21 l. 2946 |
| 486–487, 490–508 | §D.3.5: the scope correction; merge `7b8b244` (first of four), docs follow-up `a2ad23f`; P5 smoke at `de92d61` (1 warning per attention shape, `determinism_gpu` 6 warnings, 12 of 18 shapes bitwise ok); P6 smoke #1 checks passed, smoke #2 2 of 2 | E17 l. 2150–2152; E18 l. 2431–2437, 2448–2453; E20 l. 2825, 2848–2849; merge order E17 l. 2259 |
| 758–766 | prunes: P5 74 `.pt` 3.5 GB; P6 passing smoke 28 `.pt` 1.9 GB; failed smoke 20 `.pt` 1.4 GB, at the gate. P4 smoke bytes stay `[[TBD]]`: Entries 17–21 do not record them | E18 l. 2455; E20 l. 2851, 2888; E21 l. 2968–2970 |
| 774–776 | disk rows: P4 33.523 → 43.418 GB; P5 44.975 → 45.610 GB; P6 47.025 → 47.025 GB with the failed smoke's 1.4 GB | E17 l. 1849; E19 l. 2624; E21 l. 2957–2959 |
| 803–811 | §D.6 item 2: Entry 8's P1 thermal figures replaced by the correction (see "Beyond the brief" below) | E17 l. 2184–2205 |
| 823–838 | derate rows 0.8895, 0.9509, 0.9755 with windows and temperatures; the overlap; the reasons | E17 l. 2264–2272; E19 l. 2709–2716; E21 l. 2990–2992 |
| 848–866 | throughput rows: P2 median 1.233; P4 36 checks, 0.2455 halted, other 35 at 0.871 / 0.907 / 1.033; P5 108 rows 0.681 / 0.953 / 1.062, 2 halts; P6 6 checks 1.028 / 1.030 / 1.119, 0 halts; the 60 % alert counts stay `[[TBD]]` | E17 l. 2183 (erratum 8), 1830–1836; E19 l. 2612–2619; E18 l. 2511, 2517; E20 l. 2870; E21 l. 2949 |
| 871–876 | the cooldown rule: P6 0 % hardware slowdown; P5 stays `[[TBD]]`; the P5 cool-downs are the investigator's heat-halt rule | E21 l. 2950; E18 l. 2498, 2505, 2507; E19 l. 2635; E20 l. 2847, 2853 |
| 918–919 | §D.7: 77.062 h through P6, final total `[[TBD]]` | as for line 286 |

**`threats-to-validity.md`**

| Line(s) | Change | Source |
|---|---|---|
| 14–16 | status | — |
| 137–139 | I1: the P1 slowdown count corrected | E17 l. 2205 |
| 421–428 | I5: the P5 and P6 smoke results | E18 l. 2451–2453; E20 l. 2823–2825, 2848–2849 |

I2's `[[TBD: P4–P6]]` is untouched, as ruled.

**`appendix-preregistration.md`**

| Line(s) | Change | Source |
|---|---|---|
| 6–7 | status | — |
| 84–92 | §A.1.2: the P2 and P3 receipts (first pushed 2026-11-30, 12:25:39Z); rows for the P4 gate, amendment 2 (`9edd1b3`, `prereg-v1.2`, object `c2a2aa0e…`, tagger 09:01:26Z), the P5 smoke and launch, the P5 gate, the P6 smokes and launch, the P6 gate | E17 l. 2248–2253, 1710, 1737, 1746; E18 l. 2408, 2424, 2448–2449, 2456, 2459–2464; E19 l. 2543; E20 l. 2823, 2846, 2852, 2856–2866; E21 l. 2896 |
| 329–334 | §A.2's push limitation: three later pushes, each a batch; Entries 20–21 unpushed | E17 l. 2252; E18 l. 2459; E20 l. 2856, 2866 |
| 532–537 | §A.4.5's status: merged as `7b8b244`, docs follow-up, scope correction, P5 and P6 bitwise results | E18 l. 2431, 2437, 2452–2453; E17 l. 2150; E20 l. 2849 |
| 651–658 | §A.6 table: eight rows for Entries 17–21 | E17 l. 1709–1712, 1869–1910; E18 l. 2410, 2505, 2524–2528; E19 l. 2545, 2630–2639; E20 l. 2806, 2878–2882; E21 l. 2897, 2961–2970 |
| 662–668 | the "Recommended" record extended; what the controller's rulings are | E17 l. 1872; E19 l. 2545; E21 l. 2963–2968; E18 l. 2524–2528 (each with "Cost if wrong"); E20 l. 2880–2882 |
| 679–682 | the "re-read" open item: closed by D16; the LEDGER NOTE comment removed | E17 l. 1901 |
| 686–689 | the root-only items: closed by D23 | E17 l. 1895 |

Commit times in §A.1.2 come from `git log` (`677663a`, `9edd1b3`, `3583f69`, `aa89cd8`,
`aa37131`, `417348c`, `6ffce70`, `dc974bb`), as the table's earlier rows do. "An ancestor of" was
checked with `git merge-base --is-ancestor` (`75e3b2e`, `fa5182f` → `5b64eab`; `677663a`,
`9edd1b3` → `3583f69`; `aa89cd8`, `aa37131` → `e9f3519`). Neither reads any result.

### Beyond the brief, and why

- **Entry 8's P1 thermal figures (§D.6 item 2, I1).** Entry 17's erratum 9 says the counts
  1,821 of 2,177 and the 82 °C peak do not reproduce, and that "the paper's appendix D.6 and
  threat I1 quote this", meaning the correction. Round 1 had carried the old figures into I1's
  rewritten bullet. Both places now quote the correction.
- **P2's throughput median, 1.231 → 1.233.** This is Entry 17's erratum 8; the row sits in the
  table the brief asked me to fill.
- **§A.1.2, §A.2 and §A.4.5.** They are the same facts as §D.0 and §D.3.5 (gate dates, merge,
  smoke results), and their old text had become wrong. It said "not pushed", "not yet merged", and
  "no ledger entry records it".
- **The two §A.6 paragraphs after the table.** Their old text, that nothing closed the "re-read"
  item and that the root-only items "remain open", was contradicted by D16 and D23 (Entry 17).

### Guard check

- All lines added since `813881d`, from `git diff -U0 813881d | grep '^+' | grep -v '^+++'`: 306
  lines. That is 191 in the drafts and 115 in this report, the section you are reading included;
  the count was re-run after the section was written.
- `grep -c -F -f interim-nums.txt` (the 25 listed numbers, signed): **0**.
- The same check with the signs stripped (`guard-unsigned.txt`, 25 lines, no empty line):
  **0**.
- A word check for `benefit|correlat|spearman|sign|accuracy|Δ`: 0 hits.
- In this round I read no interim block (l. 1351–1480, 1589–1706) and not Entry 16. The ledger
  reads were all in E17–E21 (l. 1707–3074).

### Build

1. `build.py --branch all --title T1` under the project venv: rc 0, "built 10 of 10 drafts". It
   gave one warning, the pre-existing results-template heading number.
2. `latexmk -pdf`: rc 0, with two pdflatex runs and bibtex. The output is
   `build/main.pdf`, **154 pages**; it was 150 in round 1.
3. `main.log` has 0 `undefined` and 0 `Overfull \hbox`.

### Concerns (round 2)

1. **Placeholders that stay, because Entries 17–21 do not have the fact:**
   - the P4 smoke's prune bytes;
   - the kernel version at the end of P6;
   - the 60 % alert counts for P4–P6;
   - whether the hardware-slowdown cooldown rule fired in P5;
   - P7's date, the final total and the next push's receipt.
2. **D14 and D15 are decided** (Entry 17): the paper names the controller "Claude (Anthropic),
   run through Claude Code" and paraphrases Entry 7's message. The `USER DECISION` markers at
   `appendix-preregistration.md` l. 33–35, l. 608 and l. 623 can now be resolved, but this
   would change the paper's wording beyond the brief, so I left them.
3. **Round 1's I1 bullet carried the retracted P1 figures.** This round corrects it, so a fact
   check of `813881d` alone would flag it.

---

## Round 3 (2026-12-03): the fact-check of `813881d`

The review is `.superpowers/sdd/2026-11-19-phase3-grid-stack/review-disc-r4.md`. Its verdict was
APPROVE WITH FIXES, with 0 Critical, 2 Important, 11 Minor and one style nit. I read it in full
and applied every finding in one new commit on top of round 2's `b6b8e4d`. Neither earlier
commit was amended. Line numbers on the left are this commit's.

| Finding | Change (file:line) | Source |
|---|---|---|
| **I-1** retracted P1 figures; "every rate" warm | `threats-to-validity.md:139–153`: the corrected erratum-9 figures, including AC and the 84 °C peak. "Every rate" is scoped to the timing-run references, and the 1-epoch shape-run references are said to be measured cold. "The thermal regime changed on purpose once". New: the power episodes (incidents 4–7) left no final's GPU-seconds under a clamp or off mains, and the clock varied even inside the regime. `appendix-reproducibility.md:825–830` (D.6 item 2): the same scoping and the regime change, so the two places agree. The figures themselves were already corrected in both places in round 2 (`b6b8e4d`) | E17 l. 2184–2205, 1933–1935; E17 l. 1913–1922; E19 l. 2645–2648 |
| **I-2** plateau stop overclaims | `threats-to-validity.md:200–203`: "at any clock at which the cap does not bind first", plus why. `:231–242`: "no observed stop epoch was set by the clock". New: in the four S-faster cells (helena-b2, helena-b3, jannis-b2, jannis-b3; S/P 1.08–1.11), a plateau stop does not show parity, with jannis-b1 s2 (657.9 of 677.3 GPU-s at 1.11×) as the margin example and the plain statement that Entries 17–21 do not check it. Overview `:58`: "left it unchecked in four more" | E19 l. 2660–2670, 2698 |
| M1 `reserve/lost` | `appendix-reproducibility.md:220–222` (D.2.2's exception for an attempt found dead), `:246–248` (7.1 s charged, up to its last write; the rest of the 48 s uncharged), and the incident 7 row `:667` | `results/budget.csv`, the attempt's row (at `e9f3519`, row 644, per the review §M1 and the coordinator). **I did not open `budget.csv`**; the fact and the quoted note are the review's reading. This closes round 1's concern 4 |
| M2 incident 10's idle cell | row 10 `:670`: "no queue was idle, but P6's launch slipped by about an hour". Bill `:736–738`: the sum leaves it out; with it, about 216 h | E20 l. 2823, 2852 |
| M3 the failed `make check` | row 10 `:670`: the review covered `7c3e732`; `make check` failed once at `584cf34` (3 tests, `test_monitor_weekly.py`) and `dd07d05` fixed it | E20 l. 2838, 2843–2844 |
| M4 "ran fine" | row 9 `:669`: "had passed the throughput check at 0.866" | E18 l. 2502 |
| M5 the guard | `:690–698`: `grid-guard.sh`'s weak-supply stop, armed on the P4–P6 queues. The partial epoch "does not enter the run's `gpu_s`". A one-reading clamp or a 26–34 W limit does not trigger the guard; finals showed 0–3 busy samples at ≤ 21 W. `:700–702`: "reads the power limit, mains and the battery, not the clock", with "only" dropped | E17 l. 2089–2096, 1921; E18 l. 2458; E19 l. 2647; E20 l. 2854 |
| M6 the offset range | `:675–677`: "measured at 340–363 s slow between 2026-11-30 and 2026-12-03"; an offset applies only at its measurement time | E17 l. 2228; E21 l. 2896 |
| M7 the floor sentence | `methods.md:829–831`: "no later than the warmup's last epoch ($e^* \le W_{\mathrm{ep}}$)", "no later than the floor", "at or before the learning rate's peak", "the best validation epoch". Status `:18–19` | E17 l. 1822; Table 3 |
| M8 "first phase with no sweep rows" | `threats-to-validity.md:478–480`: "in P6, which has no sweep rows, so its first row is a seed-0 `hfix` final" | E20 l. 2829 |
| M9 "in proportion" | `threats-to-validity.md:195`: "buys more work at a higher clock" | the review's arithmetic on the I1 table |
| M10 "no mid-run pauses" | overview `:58`: "no pause inside the GPU-seconds". Bullet `:167–170`: incident 6's mid-epoch stop and 30 min resume; the partial epoch was discarded, so the pause did not enter the GPU-seconds | E17 l. 2134–2145 |
| M11 the status line | `appendix-reproducibility.md:6`: "every incident count". The halts in D.6's table were already filled in round 2; only the 60 % alert counts stay `[[TBD]]` | — |
| Style nit | `:412`: "(§D.3.5; Entry 18)" | — |

The status lines say what this round changed: `appendix-reproducibility.md:10–11`,
`threats-to-validity.md:16–19` and `methods.md:18–19`.

**Not taken literally.** I-1's suggested clause says that incidents 4–7 "touched no final".
Incident 6 did touch an Arm P final (`p4-sc35-b3-jepa-s0`), so the text says instead that they
left no final's GPU-seconds measured under a clamp or off mains. That is the gates' finding:
E17 l. 1920–1922 and 2145; E19 l. 2646–2648.

### Guard check (round 3)

- Lines added since `b6b8e4d`, in the drafts: 85. `grep -c -F -f interim-nums.txt` found **0**;
  the same check with the signs stripped found **0**.
- The word check for `benefit|correlat|spearman|sign|accuracy|Δ` found no hit.
- This round's ledger reads were all inside E17–E21. The re-run that also covers this report
  section: 145 lines added since `b6b8e4d`, drafts and report together, with 0 matches
  signed and 0 unsigned.

### Build (round 3)

1. `build.py --branch all --title T1` under the project venv: rc 0, 10 of 10 drafts. It gave
   the same one pre-existing warning.
2. `latexmk -pdf`: rc 0, two pdflatex runs, **154 pages**.
3. `main.log` has 0 `undefined` and 0 `Overfull \hbox`.

### Concerns (round 3)

1. **M1's fact is second-hand.** The 7.1 s and the quoted note come from the review's reading
   of `results/budget.csv`, which the coordinator confirmed. I did not open the file.
2. **The I1 overview residual now says parity was "left unchecked in four more" cells.** That
   follows from I-2. The investigator's P5-gate ruling ("record + limitations") covers it, but
   the residual now reads wider than the ruling's two cells.

---

## Round 4 (2026-12-03): rulings D14 and D15 applied

The controller's rulings on round 3's concerns:

- **Accepted:** concern 2 (my I-1 wording), concerns 5 and 7.
- **Leave:** concern 4's placeholders.
- **Apply:** concern 6, the three `USER DECISION` markers.

This round is one new commit on top of `3610b73`, with nothing amended. Line numbers are this
commit's.

| Marker | Change (`appendix-preregistration.md`) | Source |
|---|---|---|
| "Who is who", naming (was l. 33–35) | l. 29–34. The operator is "Claude (Anthropic), run through Claude Code", which this paper calls "the controller" (D14, Entry 17). The marker is removed. | E17 l. 1899, D14, quoted exactly |
| §A.6 opening, naming (was l. 608) | l. 604–608, the same naming and citation; marker removed | E17 l. 1899 |
| §A.6 item 1, verbatim or paraphrase (was l. 623) | l. 618–624. The existing paraphrase stays: "a one-line message lifting the rule and allowing the GPU and CPU to be used as the controller wished". "Entry 7 quotes it verbatim" becomes: Entry 7 keeps the exact words; the paper paraphrases and cites the ledger (D15, Entry 17). The marker is removed. The message itself is not quoted. | E17 l. 1900, D15; the paraphrase checked against E7 l. 636 |
| status | l. 6–9: a fifth revision | — |

**Left alone, as outside the ruling:** the marker at l. 57 asks whether the paper names the
private remote. That is D13, which Entry 17 records as "Not asked" and due at submission
(E17 l. 1910).

**Build note.** `build.py` drops a draft's preamble, the part before its first section, so the
"Who is who" naming does not reach the LaTeX. The §A.6 naming does: it is at
`build/appendix-preregistration.tex` l. 631.

### Guard check (round 4)

- Draft lines added since `3610b73`: 19.
- `grep -c -F -f interim-nums.txt`: **0** signed and **0** unsigned.
- The re-run that also covers this section gave the count in the last line below.

### Build (round 4)

1. `build.py --branch all --title T1` under the project venv: rc 0, 10 of 10 drafts, with the
   one pre-existing warning.
2. `latexmk -pdf`: rc 0, two pdflatex runs, **154 pages**.
3. `main.log` has 0 `undefined` and 0 `Overfull \hbox`.

Re-run over every line added since `3610b73`, drafts and this section: 63 lines, 0 matches signed
and 0 unsigned.

---

## Round 5 (2026-12-03): the re-review of rounds 2–3

The re-review is the "Re-review (3610b73)" section of the same file,
`.superpowers/sdd/2026-11-19-phase3-grid-stack/review-disc-r4.md`, which is outside the
repository.

- **Verdict:** APPROVE WITH FIXES.
- **Round-1 findings:** all addressed. The reviewer judged my I-1 replacement clause right and
  their own suggestion wrong.
- **New findings:** 1 Important and 6 Minor. All are applied in one new commit on top of
  `76e15d5`; nothing was amended. Line numbers are this commit's.

| Finding | Change (file:line) | Source |
|---|---|---|
| **R-I1** jannis-b1 s2's margin is about 6 %, not 3 % | `threats-to-validity.md:240–248`. The reviewer's wording is used: about 6 % more cost, assuming equal epoch costs, is less than the 11 % clock lead, and the cap would have fired at epoch 17, one epoch before the plateau. A second bullet gives the arithmetic. The cap test adds half an epoch's predicted cost and the plateau wins a tie (Methods §4.3.3), so at 3 % epoch 18 still ends on the plateau. The cap fires first only above 677.3 / (621.4 × 35/34) − 1 ≈ 5.9 %. Here 621.4 = 657.9 × 17/18. I re-computed the result as 0.0589, along with 677.6 and 658.8 at 3 %. The next bullet ("Entries 17–21 do not check…") is unchanged. | review R-I1; `methods.md:820–823`; E19 l. 2687 (epoch 18, best 8, 657.9 / 677.3, 1.11×) |
| R-M1 "from any log" | `appendix-reproducibility.md:829–831`: "from the logs Entry 17 checked" | E17 l. 2201–2203 |
| **R-M2** push status dated | Every changed statement is now dated "as of `main` at `02175a0` (2026-12-03)", so it stays true after the next push. The controller adds the receipt later. Changes:<ul><li>`appendix-reproducibility.md:59–61` (§D.0): both P6-gate merges have landed, `728799e` and `8e96935`.</li><li>`appendix-preregistration.md:96–97` (§A.1.2): `p6-run` and Entries 20–21 were merged into `main` as `728799e`, with no receipt as of `02175a0`; the last push of `main` had carried `e9f3519`. The P6 receipt stays `[[TBD]]`.</li><li>`:337–340` (§A.2): Entries 20–21 had no external timestamp as of `02175a0`.</li><li>`:472` (§A.4.4): the merge was made as `728799e`.</li><li>`:538` (§A.4.5): the status heading is dated.</li></ul> | `git log` on `main` (`02175a0`, `8e96935`, `728799e`, all 2026-12-03T10:06:20Z); `git merge-base --is-ancestor dc974bb 02175a0`; `origin/main` = `e9f3519` from the local refs, without contacting GitHub; E20 l. 2856–2857 |
| R-M3 Entry 17's controller rulings | `appendix-preregistration.md:658`: a new §A.6 row with the post-clamp relaunch rule, corrected the same day because a clamped Arm P final would have made cap_S too generous to Arm S, and the arming of the power guard. `:662`: "around P5". `:675–678`: Entry 17's wrong-then-corrected ruling is named, and Entry 17 is added to the citation. | E17 l. 2017–2021, 2060–2068, 2087–2088 |
| R-M4 the scope of `5b64eab` | `appendix-reproducibility.md:17–18` (the status sources): one row quoted at `e9f3519`. `:252–253`: that row's commit. `:269–273` (§D.2.3): `5b64eab` is scoped to the category table and the phase table's P1–P3 rows and P4 smoke cell; P4–P6 come from Entries 17, 19 and 21. | review R-M4 |
| R-M5 status lines cite an untracked file | The status lines now cite this report instead, and say the review is kept outside the repository: `appendix-reproducibility.md:10–14`, `threats-to-validity.md:16–21`, `methods.md:19–21`. `appendix-preregistration.md:9–13` notes this round the same way. | — |
| R-M6 the overview's cause | `threats-to-validity.md:60`: "…broke it in two tabular cells, and it was not checked in four more" | — |

### Guard check (round 5)

- Lines added since `76e15d5`, in the drafts: 59. They had 0 matches against `interim-nums.txt`,
  signed and unsigned.
- The word check (`benefit|correlat|spearman|sign|accuracy|Δ`) had no hit.
- The last line of this section gives the re-run that also covers the report.

### Build (round 5)

1. `build.py --branch all --title T1` under the project venv (`UV_PROJECT_ENVIRONMENT` pointing
   at the main checkout's `.venv`): rc 0, 10 of 10 drafts, with the one pre-existing warning.
2. `latexmk -pdf`: rc 0, two pdflatex runs, **155 pages**. It was 154; R-I1's arithmetic bullet
   adds the page.
3. `main.log` has 0 `undefined` and 0 `Overfull \hbox`.

### Process note

For the R-I1 arithmetic I ran one `uv run --frozen --offline --no-sync python -I -c` from the
worktree root without `UV_PROJECT_ENVIRONMENT`.
- **What happened:** uv created an empty `.venv` in the worktree, which is git-ignored. Its base
  is uv's managed CPython 3.12, not the system Python, and the run evaluated only arithmetic.
- **What I did:** I removed that `.venv` straight away. The build ran under the main checkout's
  venv, as in every round.

Re-run over every line added since `76e15d5`, drafts and this section: 114 lines, 0 matches signed
and 0 unsigned.
