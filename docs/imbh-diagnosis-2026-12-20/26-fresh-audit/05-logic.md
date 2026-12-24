# 05. The logic of the tests (fresh audit, 2026-12-24)

Marks: **[run]** = I read it from raw logs, node file times or git myself. **[reasoned]** = argument or extrapolation, no new fit.
D = difference in -2 ln L, worst floor, eta-prior centre 0 / -0.075. Raw logs: `$N/logs/r*_read*.log`.

## 1. Verdict

The limits really were committed before the runs: in every case I could time, the job or library starts 4 s to hours after the commit, and the numbers in doc 25 match the logs. What fails is the step from numbers to words: the rules for "excluded" were loosened without a note (M/L scan, second start grid), doc 23 claims a run that does not exist, and a result at the Paper 1 star cut that weakens the 2e4 statement is not mentioned.
"No detection", "about 4e4 and more is excluded" and "the stars measure the mass near 20 arcsec, not its nature" survive; "3e4 is excluded" is probably right but is not yet proven by the project's own rules; "2e4 is close to excluded" does not survive.

## 2. Findings, worst first

**F1. "2e4 is close to excluded" depends on the star cut and on one reference profile.** Doc 23:15, commit title 955f8bd ("2e4 nearly"). Weakens a conclusion; confidence high. **[run]**
- Same log, same models (`r2_9_read1.log`), best shape for each mass at M/L 2.3 (40" core at 2.4), minus the best model without a black hole:

| stars | 1e4 | 2e4 | 3e4 |
|---|---|---|---|
| F814W < 19.5 (quoted) | 6.1 / 4.0 | 15.9 / 14.1 | 32.5 / 29.8 |
| **F814W < 18.5 (Paper 1 baseline, not quoted)** | 2.5 / 1.5 | **4.8 / 3.9: allowed (limit 5)** | 19.1 / 17.9 |

- < 19.5 was the registered cut, so the verdict itself is legal. Leaving out that the baseline sample allows 2e4 is not.
- Against its own core, 2e4 in the 40" core costs only 6.3 / 3.0 (< 19.5), and at < 18.5 it fits *better* than none by 1.7 / 2.9. About 10 of the "15.9 / 14.1" comes from changing the reference to the CMC profile, which formed around a ~5e4 black hole and which doc 25 itself calls "not a physical model".
- Old density, mean of the 7 start grids of R2-4, F814W < 18.5: 2e4 costs +1.4 +- 0.6 / +0.3 +- 0.6; 3e4 costs +10.3 +- 0.9 / +8.9 +- 1.0. Not reported either. In that core 3e4 is not excluded at the baseline cut.
- *Fix:* quote both cuts, and D against the same core without a black hole, next to every black hole mass.

**F2. "3e4 excluded" breaks two rules the project set itself.** Doc 25 R2-6, R2-7, R2-9. Weakens; confidence high on the rule, medium on the effect. **[run]** for the rule, **[reasoned]** for the effect.
- R1-3 (commit cf5bb1e): a model without an M/L scan is "undecided at most, never killed". R2-2: killed needs "a bracketed M/L". R1-9: "no central mass is quoted from models at one fixed M/L". In R2-9, 3e4 has **one** M/L per shape (2.3 for CMC, 2.4 for the 40" core; `a5_library.py`, entries 32, 37, 38). By these rules it is undecided.
- It matters because heavy models prefer lower M/L: from 2.3 to 2.2, D of CMC + 2e4 falls by 8.7 / 6.6, that of the null by 3.4 / 0.3.
- My estimate: with the slopes seen in the 1.8e5 core, 3e4 in the 40" core at 2.3 would still have D ~22-23, so the exclusion should hold; 2e4 would drop from ~15 to ~10.
- *Decisive test (6 fits, first grid):* new density, 40" core with 2e4 and 3e4 at M/L 2.3 and 2.5, CMC + 3e4 at 2.2 and 2.4. 3e4 excluded if D >= 16 at the M/L of all data *and* of the core; claim withdrawn if either is < 16.

**F3. The escape route "black hole plus fewer remnants" was never tested at a fair M/L.** Weakens; confidence medium. **[run]** for the gap, **[reasoned]** for its size.
- All black hole models but one keep the mass inside 100" fixed. The exception (a5_lib33:8, 2e4 in the 1.0e5 family) was run at M/L 2.4 only, where that family is far from its best: without a black hole its minimum is 2.54 and D falls by 20-23 from 2.4 to 2.5.
- Doc 25 (R2-8) still uses this model (D 26 / 31) as evidence that the 2.7e4 must be "spread out". A better M/L could lower it by 10-20.
- *Decisive test (3 fits):* that model at M/L 2.5, 2.55, 2.6. D <= 5 at the M/L of all data: 2e4 is allowed and "spread out" is withdrawn. D >= 16: both statements stand.

**F4. Doc 23 claims a model that does not exist.** Doc 23:15: "With this shape *or a wider one*, 3e4 is excluded (D +30 to +33)". Factual error; confidence high. **[run]**
- `a5_lib38` has the wider profile with 0, 1e4 and 2e4 only. The quoted +30 to +33 belongs to the *40" core*; the CMC shape gives +36 to +39. The +14 to +16 for 2e4 is also the 40" core; in the CMC shape 2e4 is +22.5 to +25.0 (second grid +17.2 to +20.1), i.e. excluded in that shape.
- *Fix:* one row per shape.

**F5. Unequal treatment of cases whose M/L scan ends too early.** R1-3 and R2-2 tables, doc 23:9. Weakens "wide cores are excluded"; confidence high. **[run]**
- `r1_read_real2.log` and `r2_read_real.log` print "bracketed False" for the 92" core (best at 2.35, the end) and the 60" core of 4e5 (best at 1.90, the end). Both are called **killed**. In the same tables the two black hole cases and the lighter 60" core, with the same flag, are "undecided by rule".
- B16 as first registered also asked for a second start grid, and "undecided" if the two differ by more than 5. No killed case ever got one.
- Effect: D is 31-74, far above orbit noise, so the kills are probably right. But the 60" / 4e5 case was already known to fail by ~2700 in the old statistic before it was scored (doc 24, second amendment), so its kill carries no information. The realistic lighter 60" core (1.97e5) is undecided and missing from doc 23.

**F6. R1-2 "the 60" core keeps its advantage of 71" is reversed by the accepted statistic.** Doc 25 R1-2 and D3, doc 23 row B16. Weakens; confidence high. **[run]**
- Refits with the accepted statistic (all data, `r2_read_real.log`): null +183.8 at M/L 2.45 but **+9.3 at 2.35**; 60" core +21.5 at its best. The null is now 12 better, not 71 worse, and its M/L was off by 0.1. Both scans stop at the end.
- *Fix:* delete the 71 everywhere.

**F7. "Undecided" results are used later as facts.** Weakens; confidence high. **[run]** (documents)
- R1-9 undecided, one noise-free truth -> doc 23: a wrong density "leaves the central dark mass right within 4e3".
- 3e4 was never excluded with the old density (18.6 / 15.4; mean of 7 grids 17.7 / 13.1, limit 16 for both) -> R2-7 title: 3e4 "*stays* excluded".
- R2-3 "+-4 is added to every D from now on" -> not applied in R2-6 to R2-9.
- R1-6 undecided (M/L of all data hides up to 3.7 of D from a wrong core) -> still the rule for choosing M/L.

**F8. One data set, about 107 refits, no correction for the search.** Weakens; confidence medium. **[run]** for the counts.
- Since 03:18 UTC, 107 refit logs of the observed stars (b16 65, r25 8, r26 9, r27 8, r28 5, r29 12), scored on the same 5363 stars.
- The dark profile was changed after each failure: 92", 60" heavy, 60" light, 40", 40" heavier, CMC, CMC wider. Under the new density the search for the best core used models *without* a black hole; only then was the black hole added to the winner. This favours "no black hole".
- The replication on a second start grid (R2-9 b, 7.1 / 8.3) tests orbit noise, not star noise: the stars are the same.
- The limits 5 and 16 are calibrated only for one model line with fixed weights (R1-8), not for a choice among ~7 profiles.
- *Test:* on the existing noisy null and black hole mocks, repeat the whole choice (best of all profiles) and count how often a true 2e4 gets D >= 14. Pass <= 5%, kill >= 15%.

**F9. Tests that could hardly fail.** Cosmetic to weak; confidence medium. **[reasoned]**
- R2-5 (D part): D uses HST stars at R < 30" only; Gaia, MUSE and RVS act on it only through the weights. Its M/L part was a real test.
- R1-10: the seven stars, the centre and the 62 km/s threshold were known before; p = 9e-6 is not the chance of a blind discovery.

**F10. Small errors.** Cosmetic. **[run]**
- R2-3 "undecided by 0.1 (largest change 4.1)": its own table has 4.3.
- The UTC stamps of the limits are guesses. At least ten are *later* than their own commit, by 2-13 min (R2-6 "09:40", commit 09:27:00; R2-9 "13:55", commit 13:44:23). No harm, but they invite doubt. Use the commit hash.

## Verdict table

"Limits first" = commit time against the start of the job or library on the node.

| test | limits first? | theirs | mine |
|---|---|---|---|
| R1-1 rows / widening | yes, 10 s | passed / kept | agree; widening exactly at its limit (3.0) |
| R1-2 null M/L | yes | killed | correct for the old statistic, reversed in the new (F6) |
| R1-3 (B16) | yes; 4 amendments before the reading, all written down | kept / killed / undecided | two "killed" should be undecided (F5) |
| R1-4 fast solver | yes, 4 s | accuracy passed, speed undecided | agree |
| R1-5 outer lean | yes | killed | agree (27.1, limit 24; 4 mocks, 2 noise draws per truth) |
| R1-6 M/L choice | yes | undecided | agree |
| R1-7 MUSE subset | yes | killed, edge undecided | agree |
| R1-8 eta prior | yes, 22 s | undecided | agree (92.8%, limit 93) |
| R1-9 density | yes, 5 s; repeat 24 s | undecided | agree; doc 23 overstates it (F7) |
| R1-10 chance stars | definition 04:23:00, result 04:24:48; no node log | passed | not blind (F9) |
| R2-1 covariance | yes; two crashes, no change of limits seen | undecided | agree |
| R2-2 40" core + black hole | yes, 22 s | 3.9e4 and CMC + 4.9e4 killed; rest undecided | agree, except wide cores (F5) |
| R2-3 second grid | yes, 19 s | undecided by 0.1 | undecided by 0.3 |
| R2-4 library size | yes, 28 s; 8 of 15 totals seen early, admitted | killed | agree, but a range of 3 grids is a weak measure |
| R2-5 full covariance | yes, 16 s | passed | agree, weak test for D |
| R2-6 new density | yes, 17 s; part of a table seen early, admitted | killed / yes | agree; one grid |
| R2-7 heavier core | yes, 28 s | killed; 3e4 excluded | first part agree; second lacks a proper scan (F2) |
| R2-8 what spoils the centre | yes, 20 s | (c) passed, (a, b) no verdict | agree; "2.7e4, spread out" not shown (F3) |
| R2-9 black hole in CMC shape | yes, 55 s | 3e4 excluded; 1e4, 2e4 undecided; (b) passed | 3e4 undecided by rule, likely excluded; 2e4 undecided at < 19.5, allowed at < 18.5; (b) agree |

## Which conclusions of doc 23 survive

| statement | survives? |
|---|---|
| No black hole is detected in the binned stars | **yes** |
| 3.9e4 (compact) and CMC + 4.9e4 are excluded | **yes** (D 34-43, M/L bracketed, at < 18.5 D is 19-22) |
| Binned stars measure the mass near 20", not its nature | **yes** |
| 3e4 excluded | **probably**, for the shapes tested, after F2 |
| 2e4 close to excluded | **no**: allowed at the baseline cut, and rests on the CMC reference |
| Wide cores without a black hole excluded | probably for the two extreme ones; formally undecided |
| Old density does not hide a black hole | yes, one start grid |
| Density error harmless for the central mass | not shown: one noise-free truth |
| The cause is the shape of the core | yes for the 40" core against CMC at equal mass inside 100"; not general |
| Averages over start grids needed | yes, but most of R2-6 to R2-9 uses one |

## 3. Attacked and not broken **[run]**

- Order of limits and runs: file times of the libraries a5_lib17 to 40 and start lines of about 20 job logs on the node, against commit times. No case of limits written late. The laptop and node clocks agree to seconds. I found no amend, rebase or reset in the last 80 reflog entries.
- The diffs of doc 25: no numerical limit was changed after its result. Removed lines are corrections of text or status.
- The first reading of B16 (05:23) stopped on an assertion before printing any D, as claimed. The first R1-5 and R2-1 runs crashed, also without a verdict number for R1-5.
- Recomputed from logs: all of the R2-9 table, the R2-4 table and its means, the R2-6 and R2-7 verdict numbers, R1-1, R1-5, R1-6, R1-7, R1-8, R1-9. They match.
- R2-9: including the M/L 2.2 models does not change a verdict, as claimed.

## 4. Simplifications without loss of accuracy

1. One function gives the verdict from D, "bracketed", number of start grids and both M/L choices. It would have caught F2, F4 and F5. *Check:* it reproduces every verdict in the table above that I marked "agree".
2. Report D(M) - D(0) in the same core and start grid as the main number; the "best of all models read together" shifts by ~1-2 with the list. *Check:* differences between lists <= 0.5.
3. Drop the stray-star floor 3e-3: in the R2-9 logs the two floors differ by at most 1.4 and no verdict changes. *Check:* recompute all verdicts with one floor.
4. Drop prior centre 0: R1-8 shows that it covers only 85-87% at a shift of -0.10. *Check:* list the verdicts that change before deleting it.
5. Remove the old-statistic numbers (71, 129, 147) from docs 23 and 25.

## 5. Not checked

- Whether D itself is right (code of the scorer, covariance, orbits); other reports cover that.
- Tests before R1-1 (A and B series) beyond the text and commit times; the raw log of R1-10; R1-3 and R2-2 refits one by one.
- My M/L extrapolations in F2 and F3 are estimates, not fits.
- Connection note: early in the audit the shared ssh connection was full and my first commands fell back to a direct login, which was refused. After that I used only the existing connection. Nothing was written on the nodes.
