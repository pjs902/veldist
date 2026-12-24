# 26-11. Audit of our own code: bugs and simplicity

Auditor: fresh agent, 2026-12-24, 15:00-15:10 UTC. Nothing was changed. Test scripts and their logs: `$N/tmp/audit26/11-code/` on the shared disk (`t1.py`, `t2.py`, `t3.py`, `t5.py`, `t6.py`, `score_variants.py`). Short file names are in `experiments/fitstat/imbh_diag/t4_injection/`. "Lists" are the models given to the scorer in one call.

## 1. Verdict

I found no bug that overturns "3e4 Msun is excluded": the solver's total misfit, all 40 libraries and all 107 observed-data refits passed independent checks.
The scorer has two real faults: D of a pair of models changes by up to 1.6 with which *other* models are read in the same call, and the "verdict" D of the older reader rose from 0 to 16 for the same fit because models were added; so margins of about 1 (2e4 at 15.9 against 16, 1e4 at 6.1 against 5, R2-3 "by 0.1") mean nothing.
The current results need about 400 lines; the folder has about 4,000, with ~20 modes and the same formulas written up to six times.

## 2. Findings, worst first

**F1. D depends on the other models in the list (bug, verified).** `real_scan.py:50`: `bad = (...).any((0, 1, 3))`. A star gets the plain row in *all* models if the slope correction fails for *any* model, floor or eta shift of the list.
- Evidence: `score_variants.py`, same fits, F814W < 19.5, D minus that of a5_lib35:1, prior centre 0, floor 1e-4 / 3e-3:

| model | 12 models read | 20 models read | rule fixed per star |
|---|---|---|---|
| CMC + 2e4 (38:1) | 24.4 / 25.0 | 25.6 / 26.2 | 24.9 / 25.3 |
| CMC + 3e4 (38:2) | 38.0 / 38.8 | 39.3 / 40.1 | 37.9 / 38.6 |
| 40" + 2e4 (33:6) | 15.4 / 15.9 | 16.2 / 16.7 | 14.8 / 15.3 |
| 40" + 3e4 (33:7) | 31.9 / 32.6 | 32.9 / 33.6 | 31.1 / 31.8 |

  Stars with the plain row: 4 of 5363 (12 models), 15 (20 models), 1 (3 models). At prior centre -0.075 the shift reaches 1.6 (38:2).
- Doc 25 (R2-9) knows "~1 with the list" but gives another cause ("mean model of the star rows"). The cause is the `any` over models.
- Effect: no verdict of R2-9 flips. 2e4 (limit 16 for both prior centres): 15.9 / 14.1, 16.7 / 14.9 or 15.3 / 13.3. 1e4 (limit 5): 6.1 / 3.9, 7.0 / 4.9 or 5.8 / 3.5. R2-3 "undecided by 0.1" is inside this error. R2-6, R2-7 and R2-8 used other lists (15 plain rows), so their D must not be subtracted from those of R2-9.
- Severity: weakens (every margin below ~2). Confidence: high.
- Fix: decide once per star at a fixed histogram. With the pooled `h0` (as `fitstat.sharpened_rows` does) no star of 5363 needs the plain row, the lowest probability is 8e-6, and D no longer depends on the list. *Pass:* D of a pair equal to 1e-6 for lists of 3, 12 and 20.

**F2. The "VERDICT" lines of `real_scan.py read` drift as libraries are added (bug, verified from the logs).** `real_scan.py:135` takes the reference from all `LINES`; lines 96-97 put other start grids, and a5_lib29 to 31 with twice the orbits, into them.
- Evidence, D of the same null fit at the M/L of all data, prior centre 0: 0.0 (`r1_read_real2`), 4.9 (`r2`), 6.4 (`r3`), 16.2 (`r4_read_real`). 40" core of 1.5e5: 0.2, 2.6, 4.1, 13.9. By the printed rule (kept <= 5, killed >= 16) the null goes from kept to killed with no new information about it.
- Doc 25 says D may only be compared inside one library size; the code does not enforce it. `b16.json`, cited for R1-3, was overwritten by each reading (now that of 08:50 UTC).
- Effect: D(M) - D(0) within one library is not affected, so R2-4 and later stand. Any use of `b16.json` or of the r4 verdict lines is wrong.
- Severity: weakens. Confidence: high.
- Fix: delete `read`, `verdicts`, `LINES` and `CASES`; `density_read.py` replaces them. Refuse a list with more than one start grid (compare nE, nI2, nI3, seed from `config.yaml`).

**F3. Refits use one speed-mass relation, scores another (reasoned; size not measured).** `resolve_linked.py:343` solves the weights at eta shift d = 0. The scorer then picks d = -0.02 to -0.13. The models with a black hole move furthest: 2e4 and 3e4 take -0.11 to -0.13, the best model without one -0.07 (verified, d step 0.01, prior centre 0).
- So the weights of the black hole models are optimised for the wrong relation by more than those of their rivals. The sign suggests their D is too high. The second pass exists for mocks only (mode `eta2ownB`).
- Severity: could weaken the 2e4 result. Confidence: high that the mismatch exists, low on its size.
- Decisive test: four refits (35:1, 33:6, 38:1, 33:7) with `solver_terms(d)` at each model's own best d; 4-10 min each at 22 threads. *Kill this worry:* every D(M) - D(0) changes by <= 2. *It matters:* >= 5.

**F4. Old outputs are reused without a check of their inputs (verified in the code; no damage found).**
- `resolve_linked.py:316` returns silently, with exit code 0, if the json exists; `resolve_t3.py:104` reuses `solved.json`, and `REDO=1` does *not* repeat the solve. Neither looks at the terms, the pack, the library or the solver version. The terms files have fixed names and carry no record of the code or data that made them.
- Two processes with the same mode, library and row would delete each other's folder (`resolve_t3.py:106`, no lock).
- Check of the damage: for all 107 real / fullreal refits, one folder each, certified, json equals `solved.json`, and solved after the terms were built (HST 02:52, others 08:39 UTC). So today's results are clean.
- Severity: cosmetic today, a trap tomorrow. Fix: write a hash of (terms, library table, pack, solver patch) into the json and stop if it differs; create the run folder with `exist_ok=False`.

**F5. A real failure would look like the expected one (verified).** `resolve_linked.py:216` catches every `AssertionError` of the chi2 comparison, because that code uses the pack's errors. So modes real and fullreal run with no end-to-end check of the solver.
- I did the missing check for a5_lib35:1: model histograms times the stored terms give HST 270238.881 + Gaia 16091.703 + MUSE 2253.206 + RVS 257.365 = **288841.1556**; the solver says **288841.1584**.
- Severity: cosmetic. Fix: put this sum in the refit in place of the `try / except`; stop if it differs by > 0.05. It took 173 s, 127 s of which the refit spends already.

**F6. Steps 1 and 2 of the refactor are marked "done" but the results do not use them (verified).**
- `expected_terms` is called only by `full_terms.py` and `cov_test.py`. The HST terms come from a second copy in `eta_groups.build`; two more are `linked_terms` and `asimov_terms`. `blur` and `stretch` duplicate `error_blur` and `stretch_matrix`. The sum over speed groups is written out six times (`equip_scan:37`, `eta_groups:127, 219`, `mass_scan:55`, `mock_scan:75`, `outer_lean:48`, `real_scan:45`: one of them as a loop).
- `pack_terms` has no caller outside the tests and cannot read any existing pack.
- The node runs veldist e2e51df plus a hand copy, `fitstat_next.py`. The copy equals the repo file (md5), and old and new design matrices are identical (8000 stars, 2D and 1D, difference 0.0). Harmless now, but nothing guards it.
- Severity: cosmetic.

**F7. Small things (verified by reading).**
- The loop that launches the `fullreal` refits is in no script; it exists only in job logs (`r2_9a.log`). `run_b16.sh` can only do `real`.
- `run_relinked.sh:27` calls `muse_subset.py`, which in the repo lies one folder higher: broken from a clone.
- `eta_groups.factors` clips eta at 0: at d = -0.15, 86% of the stars at R < 30" sit on the clip. Without it D changes by at most 0.3. A step of 0.01 instead of 0.05 in d changes D by at most 0.7.
- `mass_scan.models` keys fits by black hole mass; two fits of one mass would silently overwrite each other. The folders hold exactly 2 + 4 fits per truth, so it has not happened.
- `fitstat.pooled_h0` assumes that the nearest neighbour of an aperture is itself; false if two apertures share a centre.
- `pack_terms` rebuilds `ap[row]` over all entries for each aperture; slow for HST. Slice by `ptr`.
- Disk: `linked_refit/gram` 98 GB, terms of four finished mocks 26 GB.

## 3. Attacked and not broken

- **Solver and terms:** the sum in F5 agrees to 3e-3 of 288841. The matrices of all four sets are applied, in the right order and with the right masses.
- **All 40 libraries (122 models)** (`t3.py`): black hole, M/L, folder name, every parameter, the star Gaussians of the potential *and of the tracer* (which our own check does not look at) agree with the configuration. Where a black hole line is meant to keep the dark mass inside 100" fixed (e.g. a5_lib20, 21, 24, 27-31, 38, 39), it does, to 0.2%. The table in the code equals the stored rows for A5B = 9 to 39 (`t5.py`; A5B = 31 only its number of rows was seen).
- **HST terms:** `eta_groups.build` against `fitstat.expected_terms` plus the 1e-3 ridge, 13 apertures, bright group: 4e-16 in F, 0 in g.
- **Glob matches:** every (library, row) hits exactly one folder. Row number equals orblib number in all libraries.
- **Asserts:** no script runs Python with -O.
- **Versions:** every `.py` and `.sh` on the node equals the repo (md5), except `plot_cases.py`, which is not on the node; the solver patch there equals `dynamite_lin.patch`.
- **3e4** stays >= 27 above the best model without a black hole under every variant of the scorer I tried.

## 4. Simplification

**What the current path needs.** Library: `run_a5.sh libs` (A5B = 32 to 39) -> `a5_library.py` -> `potfile.py`, `d3_driver.py`. Terms: `real_scan.py terms` -> `eta_groups.build`; `full_terms.py`. Refit: `run_relinked.sh 22 fullreal LIB ROW` -> `resolve_linked.run` -> `resolve_t3.py`, `decomp_test1.py`, dynamite-lin. Read: `run_relinked.sh densityread` -> `density_read.py`.
One mode is used, `fullreal`. Environment: `A5B` and the thread settings. `REDO` and `RL_OUT` are not needed. Yet `density_read.py` and the refit import 15 files, only because small helpers are spread over finished tests.

**Target, 6 files:**

| file | holds | replaces |
|---|---|---|
| `libraries.yaml` | one entry per library: name, grid, density, core, rows | `A5B`, the tables in `a5_library.py` |
| `library.py` | set up, integrate, check against the YAML | `a5_library.py`, `run_a5.sh` |
| `stars.py` | star table, extra speed, terms of all four sets through `fitstat` | `eta_groups.py`, `full_terms.py`, parts of four others |
| `refit.py` | one refit: LIBRARY ROW, `--terms`, `--masses` | `resolve_linked.py` |
| `score.py` | scorer and one table | `real_scan.py`, `density_read.py`, `mock_scan.profile` |
| `run.sh` | environment, loop over LIB:ROW | all `run_*.sh` |

`potfile.py` moves into `library.py`. `resolve_t3.py` and `decomp_test1.py` stay as they are.

**Order, with the number that proves nothing changed:**
1. Tag the commit. Fix F1 *first*, as a change of behaviour of its own, and store the new D (last column of the F1 table).
2. **Delete the finished tests now**, in one commit: `ml_check`, `outer_lean`, `eta_prior`, `row_test`, `cov_test`, `bright_truth`, `full_read`, `core_scan`, `floor_scan`, `lambda_scan`, `contamination_scan`, `mass_shift`, `off_line`, `compare_t4`, `smoke_t4`, `plot_cases`, the `run_a*`, `run_ml`, `run_linked` and `run_asimov` scripts, and all of `enclosed.py` but `profile`. Check: `density_read` still gives the stored table.
3. `stars.py`. Check: F and g equal the stored `eta_terms_real_*` and `full_terms_*` to 1e-12.
4. `score.py`. Check: D to 0.01.
5. `refit.py` with the check of F5 and the hash of F4. Check: a5_lib35:1 gives kinchi2 288841.158 within 0.05 and D within 0.05.
6. `library.py` and the YAML; folders keep their names. Check: generated `config.yaml` and `rows.json` equal the 40 stored ones. No orbit integration needed.
7. `run.sh`; then remove `fitstat_next.py` and update the clone on the node.

**Where the order in doc 25 is wrong or too complicated.**
- It deletes finished tests at step 9, after refactoring everything they import (steps 4 to 8). About 20 scripts would have to be kept alive for nothing. Delete right after the tag.
- "Every result must store a hash" stands below the list, in no step. It belongs in the refit step.
- Step 1 is "done" only when the scripts call `fitstat` (F6).
- Step 8 (mocks) needs no code of its own: `refit.py --terms --masses` covers mock and noise-free fits. Keep `t4.py` and `asimov.py` at the tag until a mock is needed again.
- `pack_terms`: delete it, or write new packs and use it. Now it is untested on real packs.

## 5. Not checked

- F3: no refit was run. The four refits are a proposal for the main session.
- The end-to-end sum was done for one refit, not for all 107.
- DYNAMITE itself (only the patch and the calls to it), the C++ audit library, the pack builders, `measure_equipartition.py`, `d3_driver.py` beyond reading.
- The scripts of finished tests were read, not re-run; their numbers are not confirmed here.
- Whether the limits (5, 16) and the choice of shapes are sound: other areas. The test suite was not run. No other report in this folder was read.
