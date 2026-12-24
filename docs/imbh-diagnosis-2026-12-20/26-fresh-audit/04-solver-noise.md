# 26-04. Audit of the weight fits and of the noise of the total chi2

Independent audit, 2026-12-24. "Verified" = I ran it; "reasoned" = I did not. Raw data: the json files in `linked_refit/`, the logs named below,
and a rebuild of four refits in `$N/tmp/audit26/04-solver-noise/` (`df.py`, `sens.py`, `gof.py`, `df_*.json`). I did not read the other reports of this folder.

## 1. Verdict

The weight fits are right: I rebuilt four of them from the orbit files without the C++ solver and got the same chi2 to 0.001, and all four are true minima of the objective that was written down.
Overfitting does not explain any result: the models differ by at most 2 effective parameters at R < 30" (at most 2-4 in D) and by at most 43 in all data; the new density (-135) and "3e4 excluded" for the two profiles in which it was run both survive.
What is weak is the reading: verdicts are taken by comparing one start grid with a sharp limit although the orbit noise is as large as the distance to the limit, and "all data" is quoted without the mass terms, which can change its sign.

## 2. Findings, worst first

### F1. Verdicts from one start grid against sharp limits are partly chance (weakens; high confidence; verified from the logs)
- *Attacked:* the rule "allowed <= 5, excluded >= 16, both prior centres" (doc 25, R2-2, R2-7, R2-9) applied to one start grid.
- *Evidence:* D(M) - D(0) of the same potentials on 7 start grids (`logs/r4_read_real.log`, 40" core, old density, prior centre 0):
  3e4: 16.1, 24.1, 15.7, 15.5, 20.4, 14.8, 17.4, mean 17.7, SD 3.4; 2e4: 4.5, 5.8, 3.8, 5.0, 6.4, 4.8, 8.7, mean 5.6, SD 1.6.
  With the rule, 3e4 is "excluded" on **2 of 7** grids and 2e4 is "allowed" on **4 of 7**. The same sky, stars and potential give different verdicts.
- The quoted noise (2 to 3.5) is a fair point estimate, but it is an SD from 7 values: the 95% range for 3e4 is 2.2 to 7.4. It was measured for one core shape, one M/L and the old density only.
  The three pairs of R2-9 (25.0/20.1, 38.8/35.6, 9.6/7.1) give SD 2.6, so it seems to carry over.
- *Effect:* R2-9 "3e4 excluded" is safe against orbit noise (32.5 / 29.8 on one grid, 4 SD above 16). **Not** safe: 2e4 at 15.9 / 14.1 "close to excluded", 1e4 at 6.1 / 4.0, and R2-8 (c), whose limit of 8 was passed with 9.4 but would fail on the second grid (7.1).
- *Fix:* no verdict from one grid. Use the mean over at least 3 start grids and require mean +- 2 standard errors on one side of the limit. For the black hole question: two more grids for CMC and 40" cores with 0, 1e4, 2e4 (12 fits).

### F2. "All data" leaves out the mass terms, although the solver trades one against the other (weakens; high confidence; verified)
- *Attacked:* `real_scan.py` (`"all": kinchi2`) and `density_read.py`; every "all data" column of doc 25. The solver minimises kinematics + mass + ridge, so kinchi2 alone is not at its minimum and is not a profile likelihood.
- *Evidence* (json files):

| contrast | kinematic (quoted) | with mass terms |
|---|---|---|
| CMC + 2e4 minus CMC, new density (38:1 - 35:1) | +90 | +153 |
| CMC + 3e4 minus CMC (38:2 - 35:1) | +133 | +237 |
| CMC minus 40" core, new density (35:1 - 33:1) | +8 | +28 |
| new minus old density, best 40" cores (33:1 - 17:1) | -135 | -161 |
| CMC null M/L 2.35 minus 60" core M/L 2.45, old density, HST full covariance (22:0 - 14:4) | **-12** | **+51** |

- The mass errors (0.4% per shell, 1% + 2% per polar cell, 2% per aperture) are chosen, not measured, while two densities in use differ by 26% inside 100" (doc 25, C1). I re-solved four fits with these errors doubled / halved (orbits limited to the present support, so a lower bound of the change).
  **kinchi2 of one and the same model moves by -158 to -184 / +154 to +191**, more than the density contrast. Contrasts move much less:

| contrast | errors x2 | as used | errors x0.5 |
|---|---|---|---|
| 3e4 minus none, all kinematics | +109 | +133 | +159 |
| 3e4 minus none, quadratic HST term at R < 30" | +38.2 | +45.7 | +50.9 |
| CMC minus 40" core, all kinematics | +5 | +8 | +18 |
| new minus old density, all kinematics | -125 | -135 | -145 |

- *Effect:* the sign of small contrasts (< ~50) depends on whether mass terms are counted. The large ones do not. For the black hole the kinematic number is the cautious one.
- *Fix:* always print both numbers; call a contrast only if both agree. Decisive test P1 (section 6).

### F3. "A 60" core without a black hole beats the null by 71" does not survive the present statistic (weakens; high confidence; verified)
- *Attacked:* doc 25 table row D3 and R1-2 ("the null was already tuned"), doc 23 row B16. They say "old statistic", but the claim still stands there as open.
- *Evidence:* with full HST covariance the null prefers M/L 2.35, not 2.449: kinchi2 272020.0 (22:0) against 272032.2 for the best 60" core (14:4). The null is **ahead by 12**. With mass terms the core is ahead by 51. The 60" scan ends at its best M/L (2.45), so the core may gain a little.
- The same holds for "all data prefers the 40" core by 56 over the null" (R1-3): at the null's own best M/L it is 9 (`real`) or 13 (`fullreal`).
- *Effect:* no preference of the outer data for a wide core over CMC remnants is left. *Fix:* withdraw both sentences.

### F4. The new density: comparable and better, but tested on one start grid and one library size (weakens slightly; medium confidence)
- *Is the comparison allowed?* Yes for kinchi2. Verified: targets and matrices of all sets are the same files for every model; the density enters only through the mass targets and the normalisation per aperture.
  The models have nearly the same freedom (555 against 565 effective kinematic parameters, the new density has fewer). The contrast is stable against the mass errors (F2).
- *Is it significant?* Against orbit noise yes. The same model on 4 usual grids scatters by SD 23 in kinchi2 (range 53); differences on the same grid by SD 7-9. Even with unrelated grids -135 would be ~4 SD.
- *What it is made of:* Gaia + MUSE + RVS -102, HST beyond 100" -57, HST 30-100" +13, **HST R < 30" +11 (worse)**. So this number says nothing in favour of the new density in the centre.
- *Open:* twice the orbits lower kinchi2 by ~340 for every model of the old density, 2.5 times the contrast. That this is the same for the new density is assumed. The fit of the density to the star counts is not in any of these numbers.
- Mixed pairs (+802, +1197) show what a wrong tracer costs when the mass errors are 0.4-2%. They measure consistency of the input, not physics.
- *Fix:* P2 (section 6).

### F5. The limits 5 and 16 were calibrated with fixed weights, but D is read after a refit to the same stars (weakens; medium confidence; partly verified)
- *Evidence:* the stars that are scored (F814W < 19.5, R < 30") are the stars in the fit (`eta_groups.py` GROUPS). The refit spends about 30-32 effective parameters on them, so each -2 ln L is too low by ~30 (up to ~60 against new stars). B8b / R1-8 kept the weights fixed.
- The bias of *differences* is small (section 3). Not measured: the *scatter* of D under refitting, which sets the 2 sigma limit.
- *Fix:* P3.

### F6. The total of ~289,000 is not a goodness of fit (cosmetic, but easily misread; verified)
- HST at R < 30" has 12,696 rows and a chi2 of 6,257 from 5,350 stars; beyond 30" 731,078 rows and 263,982. Most cells are empty, so chi2 per row (0.4, 0.36) means nothing. The pooled veldist histograms themselves score 6,387 and 266,671.
- Adding the full covariance of Gaia, MUSE and RVS raised the total by 17,000 without any change of model.
- *Fix:* never quote the total. A goodness of fit needs refitted mocks. Totals of `real` and `fullreal` must never be mixed.

### F7. Bookkeeping hazards (cosmetic now; high confidence; from reading)
- `resolve_linked.py`: an existing json or solved.json is returned without a check that the terms, the mass errors or the solver are the same. Three statistics share one folder.
- `MODE linked` is documented as ADMM but now runs the matrix-free solver (`mf = not pois and base != "wseqp"`).

## 3. What I attacked and could not break

**"Certified" is the global minimum (verified, 4 refits: 35:1, 38:2, 33:1, 17:1).** I read the orbit files with my own reader, built the rows of the support orbits, and used the stored weights.

| fit | kinchi2 rebuilt / stored | mass rebuilt / stored | largest gradient error on the support | sum of weights error |
|---|---|---|---|---|
| 35:1 CMC, new density | 288841.158 / 288841.158 | 259.337 / 259.337 | 6e-4 | 1e-15 |
| 38:2 CMC + 3e4 | 288973.797 / .798 | 364.018 / 364.018 | 2e-3 | 1e-15 |
| 33:1 40" core, new density | 288833.103 / .103 | 239.158 / 239.158 | 2e-3 | 2e-16 |
| 17:1 40" core, old density | 288968.005 / .005 | 265.213 / 265.213 | 3e-3 | 1e-15 |

- For 35:1 I also tested 800 random orbits with zero weight: none wants to enter (smallest margin +1.6). The problem is convex with a positive ridge, so this is the only minimum. The gap formula in `_mf_nnls.cpp` (l. 2990) is a valid upper bound for any multiplier.
- The terms add up: HST in, HST out, Gaia, line of sight and mass sum to the stored totals. HST at R < 30" equals the `hst_q` of a different code to 0.1.
- All 107 listed `real` and `fullreal` fits are certified; the largest gap is 6e-11.
- Shared with the author's code, so not independently tested: the star-based targets, the mass targets and their errors.

**Overfitting (verified, linear response at fixed support, ridge and mass rows included).**

| fit | non-zero weights | effective parameters: mass rows | all kinematics | HST R < 30" |
|---|---|---|---|---|
| CMC, none | 3650 | 3059 | 538 | 31.9 |
| CMC + 3e4 | 3355 | 2782 | 522 | 29.9 |
| 40" core, new density | 3968 | 3357 | 555 | 30.3 |
| 40" core, old density | 3985 | 3371 | 565 | 31.8 |

- The ~4,000 non-zero weights are mostly spent on 10,898 mass rows, only ~540 on the kinematics. The number of non-zero weights is therefore no measure of overfitting.
- Correction of D for unequal freedom: 3e4 against none -2 (in sample) to -4 (for new stars); the lead of CMC over the 40" core shrinks by 1.6 to 3; none changes a verdict. In all data: 3e4 -16 to -33 of +133; "CMC +8 against the 40" core" becomes -9 to -26, so a tie, as doc 25 says.
- The lean of ~28 against black hole models beyond 30" (R1-5) can be explained by this to about half (16 in all data), if that model pair behaves like this one.

**The quadratic form is good enough at R < 30".** Its contrasts (3e4 +45.7, 2e4 +28.6, 40" +7.7) agree with the exact D (+38.8, +25.0, +9.6) within 7. So fitting one statistic and judging with another costs a few units, not a verdict.

**Black hole contrasts and library size.** Doubling the orbits lowers D by 11-13 for 0, 2e4 and 3e4 alike; mean D(3e4) - D(0) is 17.9 for the usual size and 17.5 for the doubled one.

## 4. Which chi2 differences are significant

| comparison | orbit noise (1 SD) | call it real only above |
|---|---|---|
| D at R < 30", same start grid | 1.6 (2e4) to 3.4 (3e4) | ~7 on one grid, on top of the star noise |
| all data, same start grid | 7-9 | ~25, and only if the mass terms agree (F2) |
| all data, different start grids, same size | 23 (range 53) | ~65 |
| all data, different library size | shift of ~340 | never compare |

Real by this table: density -135, 2e4 +90, 3e4 +133, mixed pairs. Not real: +8, -8, +7, +13.
Side result: the start grid of Grid v3 (30 x 25 x 20) is worse than the three other usual grids by 39-53 in kinchi2 for the same 40" core.

## 5. Simplifications

| delete or replace | why nothing is lost | check |
|---|---|---|
| `WorkingSet`, ADMM settings, `MODE linked`, `pois*`, the HST branch of `prepare_linked` | the matrix-free path does not use them; only `wseqp` and `pois` do, and both studies are closed | repeat 35:1 and one noise-free fit: chi2 equal to 1e-3 |
| the letters B to J with their if-chain for the row (l. ~445) | `LIB:ROW` already does this | the same row index for all stored json files |
| own certificates of old solvers | one 60-line check (`df.py`) rebuilds chi2 and gradient from the files | keep it as a test on one stored fit |
| "certified" and "nnz" columns in the text | always true / not informative | none needed |

Keep the ridge: it uses ~50 parameters and 9 in chi2, and the certificate needs it.

## 6. Proposed tests (too heavy for me; not started)

- **P1, mass errors.** Full refits of 35:1, 38:1, 38:2, 33:1, 33:7, 17:1 with the three mass errors x2 and x0.5 (12 fits, ~5-10 min each). *Pass:* every D contrast moves by <= 4 and no all-data contrast above 50 changes sign. *Killed:* D(3e4) - D(0) moves by >= 8 or falls below 16. My lower bound: -7.5 / +5 in the quadratic term.
- **P2, density.** Old and new 40" core at their best M/L on two more start grids and one doubled grid. *Pass:* new better by >= 60 each time. *Killed:* < 30 in any.
- **P3, limits.** 20 noisy mocks per truth (none, 2e4), refitted, scored like the data. *Pass:* the true model has D < 5 in >= 93%. *Killed:* <= 88%.

## 7. Not checked

- The star likelihood, its slope correction, the extra-speed prior, the star selection and the density itself. The rows inside 15", where only shell masses and not the polar cells are constrained.
- Zero-weight orbits for three of the four rebuilt fits; the other ~100 fits only through their stored certificate.
- Effective parameters assume that the matrices equal the true score covariance; non-linear changes of the support are ignored.
- Three of my first node runs took 6-7 minutes instead of 5, and for some minutes two of my processes overlapped. Memory stayed at 15 GB. Nothing outside my folder was written. Two parallel ssh calls fell back to a fresh login, which was refused; after that I used the open connection only.
