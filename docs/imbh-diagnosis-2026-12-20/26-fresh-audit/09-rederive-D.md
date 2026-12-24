# 26-09 Independent re-derivation of D (black hole against no black hole, HST stars at R < 30")

Auditor 09, 2026-12-24. Own scorer written before reading eta_groups.py, real_scan.py, mass_scan.py, mock_scan.py, density_read.py.
Scripts and logs: `$N/tmp/audit26/09-rederive-D/` (score.py, analyse.py, follow.py, toy.py, each with .log). No fit was run.

## 1. Verdict

The scorer is right: from raw catalogue columns I get the same stars, frame, units and -2 ln L; without the faint-star speed-up the two agree to 0.1 (flat cells) and ~1.3 (slope-corrected).
The black hole reading of D is weaker than doc 25 says: in the CMC-shape set the black hole mass is tied exactly to the dark mass inside 20", so D there measures "too much mass inside 20"", not "a black hole"; the black hole models with the same mass inside 20" as the best null were not fitted at a suitable M/L.
3e4 is disfavoured in every model fitted (D about +31 +- 9, F814W < 19.5), but "excluded" holds only for those core shapes; for 2e4 the approved baseline sample (F814W < 18.5) gives only +3 to +4 +- 5, which the project's own rule calls "allowed".

## 2. Findings, worst first

### F1. Black hole mass and mass inside 20" are the same axis (weakens "3e4 EXCLUDED", and "2e4 nearly" in commit 955f8bd)
Attacked: doc 25 R2-9 (a), lines 332-355; a5_library.py, B16 entries 32, 33, 37.
- Every black hole model keeps the mass inside **100"** fixed. Inside **20"**, where D is measured, it is then much heavier than the null.

| model (first grid, M/L 2.3) | M_BH | dark < 20" (r2_9_read1.log) | D, my scorer, < 19.5, prior 0 |
|---|---|---|---|
| CMC (35:1) | 0 | 2.72e4 | 0 |
| wide (38:5) | 0 | 2.73e4 | 2.9 |
| CMC (38:0) | 1e4 | 3.49e4 | 9.5 |
| wide (38:6) | 1e4 | 3.49e4 | 6.6 |
| CMC (38:1) | 2e4 | 4.27e4 | 25.3 |
| wide (38:7) | 2e4 | 4.28e4 | 26.4 |
| CMC (38:2) | 3e4 | 5.05e4 | 38.5 |

- One straight line in dark mass inside 20" describes all seven (rms 2.7). The correlation of that mass with M_BH is 1.00, so these models cannot say which of the two the stars reject.
- D does not come from the centre. For 2e4 (38:1 - 35:1) apertures at R < 10" give +2.7, 10-20" +14.0, 20-30" +6.9 (eta shift -0.10). For the best 2e4 model (33:6 - 35:1): -1.2, +10.8, +4.0.
- The rms inside 10" (F814W < 18.5: 21.3 +- 0.6 km/s; 18.5-19.5: 21.3 +- 0.6) is nearer the 2e4 model (21.15) than the null (20.3). At 20-30" the bright stars (19.37 +- 0.22) are colder than all models at M/L 2.3 (19.8-20.0).
- Missing model (arithmetic only): a Plummer remnant core of ~50", 1.45e5 Msun, plus 2e4 has 2.7e4 inside 20" and the same 1.24e5 inside 100" as the null. With 3e4: ~80", 2.0e5, 3.3e4 inside 20". With the new density only 40" cores and the CMC shape (1 and 1.5 times its width) were fitted.
- Nearest existing case: a5_lib33:8 (2e4 + light 40" core, 2.7e4 inside 20") has D 33, but at a poor M/L (+482 in all data). With a free velocity scale it drops to 10.5. It does not settle the question.
- Severity: weakens a conclusion. It does not show that a black hole is present. Confidence: high on the confusion of the two masses; unknown what the missing fit gives.
- **Decisive test:** first start grid, new density, M/L 2.3 and 2.4: Plummer 50" + 2e4 and 80" + 3e4, each with its no-black-hole twin of equal mass inside 20" and 100". Score as now. Limits: D within 5 of the best null for both prior centres = "excluded" is withdrawn; >= 16 = it stands. Two libraries, ~8 fits.

### F2. The result rests on stars outside the approved baseline (weakens)
Attacked: doc 25 R2-9 table, which lists only F814W < 19.5; r2_9_read1.log has both cuts.

| best black hole model minus best null, registered set | F814W < 18.5 (2536 stars) | F814W < 19.5 (5363) |
|---|---|---|
| 1e4 | +2.4 +- 3.6 | +6.6 +- 5.2 |
| 2e4 (33:6) | **+3.6 +- 4.6** | +15.2 +- 6.6 |
| 3e4 (33:7) | +17.6 +- 6.2 | +31.3 +- 8.5 |

(prior centre 0; +1.8 / +3.0 / +16.8 and +4.2 / +13.0 / +28.0 for -0.075. Error: 400 star bootstraps, eta refitted and best model re-chosen each time.)
- Their own log says the same for < 18.5 (second floor): 2e4 +4.8 / +3.9, 3e4 +19.1 / +17.9, relative to the CMC null.
- So on the baseline sample 2e4 is "allowed" (<= 5) and 3e4 passes the limit of 16 by 1-3 points, less than its error. The rest comes from stars of 18.5-19.5, the ones that need the speed-up correction.
- That correction moves D by itself: 38:2 - 35:1 is 32 without it, 47 with eta fixed at the assumed value, 38 with eta fitted; 33:6 - 35:1 is 11, 19, 15.
- Severity: weakens. Confidence: high. Fix: print both cuts in the doc, and call 2e4 "allowed by the baseline sample, undecided with fainter stars".

### F3. D is quoted without a star-noise error, and the limits 5 / 16 are smaller than or close to it (weakens)
- Bootstrap error of D: 5-6 (1e4), 6-7 (2e4), 8-9 (3e4) for < 19.5. Whole-aperture bootstrap for fixed pairs: 7-10 for CMC pairs, 13-16 for pairs with different core shape (only 24 apertures).
- Chance that a resample gives D >= 16, < 19.5 (centre 0 / -0.075): 2e4 0.47 / 0.41, 3e4 0.97 / 0.93. For < 18.5, 3e4: 0.64 / 0.56.
- R2-8 (c) / R2-9 (b), "CMC shape better than the 40" core, not orbit noise": first grid +11.1, second +10.0 (theirs 9.6, 7.1), 19.5, prior 0. Without the speed-up the star bootstrap error is ~8 and the aperture one 13-14. Both grids use the **same stars**, so the second grid removes orbit noise, not star noise. This is a 1-1.5 sigma preference, not a measured core shape.
- Severity: weakens R2-8 (c); 3e4 survives. Confidence: high. Fix: quote D +- bootstrap error. The bootstrap keeps the orbit weights fixed, so it leaves out their response.

### F4. The speed-up operator widens by ~30% more than its label (weakens the eta reading, small in D)
Attacked: equip_scan.stretch, used by eta_groups.Terms.matrix (the fits), eta_groups.build and real_scan.score.
- It moves flat cells of 7.2 km/s and re-bins them, which smears. Toy, Gaussian of 18 km/s: factor 1.018 gives 1.0240, 1.010 gives 1.0135, 1.003 gives 1.0041 (toy.py). Exactly 1 gives 1.
- So "eta" in the logs is ~1.3 times stronger in the model than written, while its prior comes from a measured, unsmeared eta.
- Effect: my exact version (evaluate the density at v/f, divide by f^2) changes D by up to 3.0 (35:0: +0.2 against -2.8), and by <= 1.3 for the 2e4 and 3e4 models against 35:1.
- Severity: cosmetic for D, weakens any statement about eta. Confidence: high. Fix: scale through the cumulative histogram (cubic spline, as in follow.py). Pass: the toy returns the asked factor to 0.1%.

### F5. The weights are solved at eta shift 0 but scored at the best shift (direction known, size not)
Attacked: resolve_linked.py `Terms("real").solver_terms(0.0)`.
- At < 19.5 the null wants a shift of -0.05, the 2e4 and 3e4 models -0.09 to -0.115. Their weights were optimised furthest from where they are scored, so D is probably too high for them. Reasoned only.
- Test: refit 35:1, 33:6, 33:7 with `solver_terms(-0.10)`. Kill: D changes by <= 3. Matters if 33:6 falls below 10.

### F6. A 1% error in the velocity scale takes off a third of D (weakens)
- One common factor on all model velocities, prior +-1%: 2e4 15.2 -> 10.7, 3e4 31.3 -> 21.3, 1e4 6.6 -> 0.1 (< 19.5, prior 0). Free factor: 38:1 - 35:1 falls from 25 to 16.
- The factor stands for errors in M/L at the centre, distance (5494 pc fixed) or the density slope. Whether 1% is the right size is my assumption. 3e4 stays above 16 (81% of resamples), 2e4 does not.

### F7. The "all data" penalty is mostly from 100-300" (cosmetic, but easy to misread)
- 38:1 - 35:1: +90 in all data, of which HST 100-300" +68, 10-30" +24, < 10" +4. 38:2: +133, of which +93, +38, +8. Second grid the same (+83, +107).
- A central black hole cannot act there directly. Likely cause (not tested): remnants scaled down to hold the mass inside 100" also lose mass outside it. Do not use this number as evidence on the black hole.

## 3. Attacked and not broken

- **Frame and units** (run): rebuilt from RA, Dec, pm columns, add-back, PA 104.3 deg and 5494 pc. All 24 apertures have the pack's star counts; 2536 and 5363 stars, as in the log. The stars prefer the used orientation by 55 to 142 in -2 ln L over any flip or swap.
- **Projection of the errors** (run): exact bivariate cells with the correlation (up to 0.16). Flat cells: my D and theirs agree to 0.1 for all 18 models.
- **Slope correction inside cells** (run): needed, it changes D by up to 11 (35:0) and 9 (38:2). My cubic-spline density agrees with their matrix to <= 1.8 for every model, 1.3 or less for the main ones.
- **The table of R2-9** (run): with the speed-up fitted, 38:1 25.3 against 24.4, 38:2 38.5 / 38.0, 33:6 15.2 / 15.4, 33:7 31.3 / 31.9; second grid 39:1 19.0 / 19.6, 39:2 35.0 / 34.9, 40:0 10.0 / 7.5 (F4). Log against my rerun of their score(): the parabola in best() and the wider list explain the last ~1.
- **Single stars** (run): no star carries more than 3.6. Without the 5 most influential, 33:6 - 35:1 goes 13.6 -> 19.0, 33:7 29.8 -> 37.4, 38:1 23.6 -> 30.8, because the most influential ones (mostly 57-61 km/s, R 3-25") argue **for** the black hole. Without the 5 strongest against it: 11.4, 27.4, 21.1. No verdict changes.
- **Which stars** (run): many slow ones. For 38:1 - 35:1 speeds < 30 km/s give +116, > 40 km/s -94. By magnitude +13.0 below 18.5, -3.4 for 18.5-19, +10.4 for 19-19.5.
- **Stray-star floor** (run): 1e-4 to 3e-3 changes D by <= 1. No star lies outside the grid.
- **More fitted models** (run): I added all of a5_lib33 and a5_lib34. None gives a lower D for 2e4 or 3e4.

## 4. Simplifications

1. One scorer of ~40 lines (density from the 2-D cumulative by cubic spline, 5 x 5 error nodes, velocity factor per star) replaces the slope matrix, the "plain row" exception, the stretch matrices with 8 groups, and the 0.5 threshold. Proof of no change: flat-cell D equal to 0.1; toy width equal to 0.1%.
2. Drop the second floor from the tables (<= 1 in D). Check: the table with one floor gives the same verdicts.
3. Fit eta with one grid and one prior, and show the shift as a number, not as a grid step of 0.05.
4. Always print D for both cuts with a bootstrap error, and mass inside 20" next to M_BH. That replaces several verdict words.

## 5. Not checked

- The fits themselves, orbit libraries, solver certificate, and the enclosed-mass numbers (taken from the log).
- Orbit noise beyond the two grids; star selection and membership; whether the PM errors are right.
- The isochrone masses behind eta (I used their mass_model and their eta slope).
- The cause given in F7 and the direction in F5 are reasoned, not run.
