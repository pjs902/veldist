# Audit 10: check with a much simpler model (2026-12-24)

Scripts and raw outputs: `$N/tmp/audit26/10-simple-model/` (jeans.py, calib.py, orbcheck.py, sig_size.py, split.py, cond.py, added.py, shape.py and their .out files).
"D" = difference in -2 ln L; positive = worse. "Verified" = I ran it. "Reasoned" = I did not.

## 1. Verdict

A spherical Jeans model confirms the total dark mass near 20" (2.3e4 without a black hole, CMC shape), the preference for the CMC shape over the 40" core, and an M/L of about 2.45 from HST.
It does **not** confirm the black hole limit: from velocity dispersions alone, 0 to 3e4 Msun fit equally well (D changes by less than 4) once the remnant mass and M/L are free.
The orbit-model limit comes mostly from the fast edge of the velocity histograms and from models whose remnant mass was not refitted; up to a third of the D for 3e4 (F814W < 19.5) disappears when the likelihood allows for rejected stars above 60 km/s, so 3e4 stays disfavoured but "2e4 nearly excluded" is not supported.

## The model

- Tracer: `mge_refit_seg_sea.ecsv`. Stellar mass: `mge_refit_sea.ecsv` x M/L, each Gaussian made spherical with its intrinsic flattening at 48 deg inclination.
- Dark: 40" core, CMC shape (Gaussians of a5_lib39 row 0), CMC 1.5 times wider, or none; free mass. Black hole 0-5e4. Distance 5.494 kpc.
- Anisotropy beta(r) = (b0 ra^2 + b1 r^2)/(ra^2 + r^2): isotropic, or all three free.
- Data: 102,465 HST stars F814W < 18.5, second moments of v_R and v_T about zero (so rotation is included), Gaussian likelihood with star errors, in rings of 10 stars (R < 30") or ~150 stars.
- Checks passed: analytic isotropic Plummer sphere to 0.4%. Fitted to the noise-free dispersions of two orbit models (R < 300", free beta), it returns their inputs:

| orbit model | true M/L | found | true dark < 20" | found |
|---|---|---|---|---|
| a5_lib35:1 (CMC, no hole) | 2.30 | 2.35 | 2.72e4 | 2.73e4 |
| a5_lib33:1 (40" core, no hole) | 2.40 | 2.45 | 1.36e4 | 1.35e4 |

So the spherical model is good enough for R < 300". Fitted to R < 100" only, it returns M/L 0.14 too high.

## Results on the observed stars

R < 300", beta free. D is counted from the best model of the set.

| dark shape | M_BH | M/L | remnants < 20" | all dark < 20" | D (R < 300") | D from R < 30" |
|---|---|---|---|---|---|---|
| CMC | 0 | 2.50 | 2.26e4 | 2.26e4 | 3.5 | 4.7 |
| CMC | 1e4 | 2.53 | 1.95e4 | 2.95e4 | 1.6 | 1.8 |
| CMC | 2e4 | 2.55 | 1.65e4 | 3.65e4 | 1.7 | 0.3 |
| CMC | 3e4 | 2.58 | 1.35e4 | 4.35e4 | 3.4 | 0.0 |
| CMC | 4e4 | 2.60 | 1.06e4 | 5.06e4 | 6.6 | 0.8 |
| CMC, 1.5 x wider | 0 | 2.42 | 2.31e4 | 2.31e4 | 0.0 | 5.2 |
| 40" core | 0 | 2.61 | 1.08e4 | 1.08e4 | 13.4 | 10.7 |
| 40" core | 2e4 | 2.63 | 0.79e4 | 2.79e4 | 6.3 | 2.2 |
| 40" core | 3e4 | 2.64 | 0.65e4 | 3.65e4 | 6.3 | 0.7 |
| none | 3e4 | 2.84 | 0 | 3.0e4 | 100.6 | 4.3 |

**Anisotropy.** Best beta at R < 300" is -0.03 to -0.10 inside 20": close to isotropic.
- Isotropic, R < 300", CMC: M_BH 0 / 1 / 2 / 3 / 4e4 gives D 6.3 / 7.2 / 10.2 / 15.1 / 21.8. With beta free the same row is 3.5 / 1.6 / 1.7 / 3.4 / 6.6. A 3e4 hole is disfavoured by 9 only if isotropy is imposed.
- R < 100" only, isotropic: the sign turns round. No hole is worse than 4e4 by 11 (CMC) or 18 (40" core). With beta free (beta about 0.3-0.4 in the centre) this falls to 1.4 and 3.3.
- So the answer on M_BH moves by more than 10 in D with the anisotropy rule and the outer radius. The dark mass without a hole moves from 1.6e4 to 2.35e4.

**Size of the signal.** Dispersion in km/s, mean of v_R and v_T; error is for that mean.

| R (arcsec) | stars | observed | error | no hole, CMC | 40" core | 3e4, author's trade | 3e4, own best fit |
|---|---|---|---|---|---|---|---|
| 0-5 | 77 | 21.5 | 1.2 | 19.7 | 19.1 | 22.0 | 21.5 |
| 5-10 | 278 | 20.9 | 0.6 | 19.6 | 19.2 | 20.9 | 20.4 |
| 10-15 | 362 | 19.5 | 0.5 | 19.6 | 19.4 | 20.4 | 20.0 |
| 15-20 | 522 | 20.2 | 0.4 | 19.6 | 19.5 | 20.2 | 19.8 |
| 20-30 | 1498 | 19.2 | 0.25 | 19.5 | 19.6 | 19.9 | 19.6 |
| 30-50 | 4618 | 19.1 | 0.14 | 19.2 | 19.2 | 19.4 | 19.1 |

"Author's trade" = remnants reduced so that the mass inside 100" is constant, M/L kept.

**Is D = 15-30 plausible?** Yes, but not from dispersions. Expected D of the author's 3e4 model (a5_lib38:2) if the CMC model without a hole (a5_lib35:1) is true, bright stars, R < 30": 7 from dispersions, 16 from the full histograms (cells without error blur, so an upper limit). Observed: 6.0 and 22.0. The rest is information in the histogram shape: the distributions end near 60 km/s, so the edge is sensitive to the width.
For the 40" core against the CMC shape the expected D is only 1.1 (dispersion) or 6.1 (histogram); observed 2.7 and 6.4.

## 2. Findings, worst first

**F1. The black hole D counts stars that the selection removes. Weakens (ii); confidence high for the effect, medium for its size.**
- Attacked: `real_scan.py` score() (used by `density_read.py`): the likelihood assumes that stars of any speed enter the sample.
- Doc 16 (Results 1 and 3; all magnitudes, R < 30") already shows that the HQ cut passes 44% of stars below 20 km/s, 35% at 40-60, 5% at 60-80 and 0.6% above 80, and that no cut is independent of speed above 60 km/s. I found no use of this in the score or in docs 23-25.
- Evidence (cond.py, verified): in the sample at R < 30" there are 0 bright stars and 5 stars of F814W 18.5-19.5 above 60 km/s. Expected: 6.3 + 11.2 without a hole, 11.4 + 17.9 with 3e4. Even the model without a hole predicts too many (part of this is the 7.2 km/s cell, taken as flat inside).
- Test 1: same score, but conditional on speed < 60 km/s (add 2 N ln P(v < 60) per aperture). My unconditional numbers match the author's (38.5 against 38.8). D against CMC without a hole, prior centre 0 / -0.075:

| model | F814W < 19.5, as is | speed < 60 | F814W < 18.5, as is | speed < 60 |
|---|---|---|---|---|
| CMC + 1e4 | 8.1 / 7.5 | 6.8 / 5.0 | 5.2 / 4.5 | 2.6 / 2.0 |
| CMC + 2e4 | 24.4 / 22.0 | 18.3 / 15.5 | 14.3 / 13.3 | 8.1 / 7.2 |
| CMC + 3e4 | 38.5 / 35.3 | 26.2 / 22.8 | 21.6 / 20.3 | 11.8 / 10.5 |
| core + 2e4 | 15.1 / 13.8 | 12.5 / 9.9 | 4.6 / 3.7 | 0.9 / -0.1 |
| core + 3e4 | 32.3 / 29.2 | 24.0 / 20.8 | 18.8 / 17.5 | 11.5 / 10.2 |
| 40" core, no hole | 9.2 / 11.7 | 9.5 / 10.2 | 6.4 / 7.0 | 7.4 / 7.7 |

- A cut at 55 km/s gives nearly the same (3e4: 25.2 / 23.3 and 10.5 / 9.6), so the result does not hang on the exact limit.
- Test 2 (added.py): keep the author's score and add back the rejected stars at 60-117 km/s with errors < 3 km/s that fall on the grid (1 bright, 17 fainter), as if all were real. D for F814W < 19.5 | < 18.5: CMC + 3e4 26.8 / 23.4 | 18.0 / 16.6; core + 3e4 23.4 / 20.0 | 15.8 / 14.4; core + 2e4 10.1 / 8.5 | 2.8 / 1.7. With errors < 2 km/s (0 + 14 stars) the change is only 2-3.
- For F814W < 19.5 both tests agree. For the bright stars they do not: the catalogue has only 3 bright stars above 60 km/s, so little can have been lost there, and test 1 throws away real information. Test 2 is the fairer number: one single star changes the bright D by 3.6.
- Effect, with the author's own limits (excluded >= 16 for both centres, best shape): 3e4 stays excluded with F814W < 19.5 (20-24). In the baseline F814W < 18.5 it drops just below the limit (14-16, or 10-12 in test 1). 2e4 goes from "close to excluded" (15.1 / 13.8) to undecided (8-12), and is allowed in the baseline (as before).
- Limit of this finding: many catalogue stars above 60 km/s are bad measurements (doc 16), so the true loss is unknown and test 2 is the largest plausible change, not a best value.
- Fix: print the conditional D next to the plain one. Pass/kill: call a mass excluded only if D >= 16 for both centres in both versions at F814W < 19.5.

**F2. The remnant mass was not refitted when the black hole was added. Weakens (ii); confidence high that it is untested, medium for the size.**
- Attacked: `a5_library.py` table B16, rows 37 and 38: remnants = null x (1 - M_BH / 1.23927e5), i.e. fixed mass inside 100".
- Consequence (verified from the potential files): the dark mass inside 20" is not constant along the line. It goes 2.72e4, 3.49e4, 4.27e4, 5.05e4 for M_BH 0, 1, 2, 3e4. The test is "3e4 plus nearly all of the remnants".
- D does not come from the centre. For 3e4, bright stars (split.py): R < 10" gives 3.5 of 22; 10-15" gives 8.1; 20-30" gives 9.3. It mostly measures the added mass, not a point.
- In the Jeans model, freeing remnants and M/L lowers the expected D of 3e4 at R < 30" from 14.1 to 4.9 (dispersions). On the data, the best 3e4 fit has 1.35e4 of remnants inside 20" instead of 1.71e4, and M/L +0.08.
- An equal-mass model exists only for the 40" core (a5_lib33:8, 2e4, dark 2.67e4). It is ruled out by the outer field, because the flat core then lacks mass at 30-100".
- Decisive test: CMC shape, two libraries on the first start grid: (3e4, 3.2, None, 2.4) and (3e4, 4.1, None, 2.35). If the lower D (speed < 60, F814W < 19.5) is < 16 for either centre, "3e4 excluded" is withdrawn; if both are >= 16, it stands.

**F3. Dispersions and histogram edges pull in opposite directions. Weakens (ii); confidence medium.**
- Same orbit models, same stars, histogram replaced by a Gaussian with the same mean and covariance (split.py): D of 3e4 for the bright stars falls from 22.0 +- 6.6 to 6.0 +- 4.6 (error = star sampling). At R < 10" the dispersions prefer 3e4 (D -2.1), the histograms do not (+3.5).
- The gain comes from stars at 40-60 km/s. The shape itself is needed: orbit histograms beat Gaussians by 95-111, and the model kurtosis agrees with the data at R < 30" within 2 errors. So I do not call this a bug.
- But the limit rests on the edge of the distribution, where selection (F1), error tails and the slope correction matter most. Any published limit should show D with and without the stars above 50-55 km/s.

**F4. Star-sampling error of D is not quoted. Weakens the wording of (i) and (ii); confidence high.**
- From the scatter of the per-star terms: +- 6.6 (bright) and +- 7.0 (18.5-19.5) for 3e4, together about +- 10 on D = 38; +- 5 for each group for 2e4; +- 4.7 for the 40" core against CMC, on D = 6.4.
- The +- 0.6 to 1.3 in doc 23 is only the orbit noise. "CMC shape preferred over the 40" core" is therefore a 1.4 sigma statement in the bright stars at R < 30". My Jeans fit supports it with D = 10 over R < 300" (6 from R < 30"), only if there is no black hole. With 2e4 the difference is 4.6.

**F5. Dark mass inside 20" depends on what is in the centre. Wording.**
- Without a hole: 2.3e4 (CMC or wider), 1.1e4 (40" core). With 1e4 / 2e4: 2.95e4 / 3.65e4 (CMC). "2.7e4, spread out" should be quoted as 2-3.7e4, and "spread out" is an assumption of the model set, not a measurement: dispersions do not separate it from a 1-3e4 point plus fewer remnants. Doc 23 says this for older tests (B11); the R2-8 text does not repeat it.

## 3. What I attacked and could not break

- **The D numbers.** An independent sum per star gives 38.5 / 35.3 for CMC + 3e4 (doc 25: 38.8 / 36.0) and 24.4 / 22.0 for 2e4. The second start grid agrees (35.5 / 31.8).
- **M/L.** HST alone, R < 300": 2.50 (CMC), 2.42 (wider), 2.61 (40" core); minus the measured offset of 0.05 gives 2.37-2.56. Consistent with the orbit models (2.3-2.4 from all data, HST higher than Gaia and MUSE).
- **CMC shape better than the 40" core without a hole.** Same sign and similar size in Jeans.
- **Some dark mass is needed.** Stars alone fail badly, and 3e4 in a point without remnants fails by D 100 at R < 300".
- **Quality cut below 60 km/s.** Doc 16 finds no speed dependence for F814W < 20; I read this, I did not repeat it.
- **Size of D.** The observed 22 lies within the expected 16 +- 8.

## 4. Simplifications

- **Use the Jeans model to choose libraries.** All fits here took under 30 s on 4 cores, against hours per library. It recovers M/L to 0.05 and dark mass to 2%. Check: predict the dispersion profile of the next library before it is run; accept if within 1% at 5-300". It cannot replace the histogram score (F3).
- **Drop one of the two stray-star floors.** In the R2-9 logs they differ by at most 1.4 in D and never change a verdict. Check: the same after the F1 fix.
- **Free masses instead of a mass-conserving line.** One rule, "remnants and M/L refitted at every M_BH", replaces the fixed 100" rule and the per-library factors in table B16.

## 5. Not checked

- MUSE, Gaia and RVS velocities; the Jeans fit uses HST only. No flattening or triaxiality in the Jeans model beyond the calibration above.
- The seven fast stars, the centre position (AvdM10 used throughout) and the distance.
- Whether the stars above 60 km/s that the cut rejects are real. At R < 30" there are 3 bright and 33 fainter ones (60-117 km/s); 2 and 23 of them have errors below 3 km/s.
- No new orbit library was run, so the size of F2 in the orbit models is reasoned, not measured. The correction in F1 uses the weights as fitted; refitting them without the fast stars could change D further.
- Beta was limited to -1 to 0.7 with one smooth form; each fit is the better of two starting points, so D in the Jeans tables is good to about 1.
