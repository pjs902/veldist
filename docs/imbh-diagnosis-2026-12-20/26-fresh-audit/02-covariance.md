# Audit 02: full-covariance fit terms

Auditor: fresh, read-only, 2026-12-24. "Ran" = I computed it; "reasoned" = not computed.
Scripts and logs: `/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/tmp/audit26/02-covariance/` (a, b, c, d `.py`/`.log`). Fixed orbit weights everywhere: I did not refit.

## 1. Verdict

The formulas, signs, axis order and mass normalisation are right; I found no bug of that kind.
But the HST term used in every refit of the observed stars is expanded at a histogram that is 4-12% too hot, so it reproduces only about half of the exact HST likelihood difference between M/L values; this moves the best M/L up by 0.03-0.04 and changes which M/L represents "CMC remnants, no black hole".
The central test (D at R < 30") is scored with the exact likelihood and survives, but total chi2, its M/L and their errors should not be used until HST is expanded again at a fitted model and the disagreement between the data sets is allowed for.

## 2. Findings, worst first

### F1. HST expansion point too hot: the HST quadratic form is about half as steep in M/L as the likelihood it stands for
- **Attacked:** `eta_groups.py:74-76` and `resolve_linked.py:117-120` (pooled `PM_lap_h0`); same recipe in `fitstat.pack_terms` with `pooled_h0`. Doc 25 line 212 ff. tested "3% too hot, as a pooled neighbour can be" (`cov_test.py` docstring).
- **What is wrong:** `PM_lap_h0` contains 1% of flat distribution over +-83 km/s (`veldist.py`, `_laplace_export`), and it comes from the all-magnitude pack, while the terms use F814W < 18.5. Gaia, MUSE and RVS do *not* use this point: `full_terms.py` expands them at an orbit model. So the four sets are not treated alike.
- **Evidence, dispersion (ran, d.py), km/s, mean per shell:**

| R (arcsec) | pooled h0 | the same without its 1% flat part | fitted model (40" core, M/L 2.5) |
|---|---|---|---|
| < 30 | 20.56 | 20.10 | 19.68 |
| 30-100 | 19.53 | 19.03 | 18.32 |
| 100-200 | 17.65 | 17.07 | 16.33 |
| 200-300 | 15.92 | 15.25 | 14.60 |

  With the widening for faint stars included, the ratio per aperture is 1.04 to 1.14 (a.py), never the 1.03 that was tested.
- **Evidence, likelihood (ran, d.py):** -2 ln L of the observed HST stars, F814W < 18.5, all 1406 apertures, relative to the 40" core at M/L 2.50 (mode real). My quadratic sums agree with the `hst_q` stored by the solver to about 1-2.

| model | exact | exact, stray share 1e-2 | quadratic form used |
|---|---|---|---|
| 40" core, M/L 2.40 | +385 | +318 | **+194** |
| 40" core, M/L 2.60 | -24 | +23 | **+15** |
| CMC, none, M/L 2.30 | +250 | +204 | **+130** |
| CMC, none, M/L 2.35 | +89 | +77 | +55 |
| CMC, none, M/L 2.40 | -16 | 0 | +9 |
| 40" core + 2e4 | +61 | +58 | +46 |
| 40" core + 3e4 | +79 | +74 | +65 |
| CMC + 3.9e4 | +46 | +83 | +84 |

  It is not caused by a few outliers: only 49 stars change by more than 1 in the first row (sum 56) and none by more than 3.
- **Cause confirmed (ran):** same stars, 304 apertures (all at R < 30" and every fifth outside), only h0 changed:

| model | exact | pooled h0 (used) | null orbit model + 1% flat (recipe of full_terms) |
|---|---|---|---|
| M/L 2.40 | 87.0 | 45.6 | 70.9 |
| M/L 2.60 | -9.1 | +2.1 | -19.3 |
| CMC 2.30 | 56.9 | 31.2 | 49.4 |
| CMC 2.40 | -1.7 | +4.1 | +0.8 |

  Better in most rows, scatter per aperture 0.41 -> 0.25, but not exact (M/L 2.60 overshoots). One new expansion may not be enough; iterate.
- **Effect:** I replaced the HST part of the R2-5 totals (mode fullreal, `logs/r2_5_read.log`) by the exact values:
  - 40" core: best M/L 2.480 -> **2.510**. Shift +0.03, at R2-5's own limit of 0.03.
  - CMC, no black hole: 2.349 -> **2.390** (2.386 with stray share 3e-3). Shift +0.04, above that limit. The lowest of the three computed models changes from M/L 2.35 to 2.40.
  - Doc 25 line 211 gives D 6.4 / 6.6 for this case at 2.35 ("undecided") and 1.9-4.1 at 2.40. So **the case without a black hole becomes about 3-4 in D more acceptable**.
  - D itself is safe: at R < 30" exact and quadratic differ by at most 2.2 for all refits compared.
  - The orbit weights outside 30" were fitted with too little HST weight. The effect of that on D is unknown without a refit.
- **Severity:** weakens M/L and every "all data" chi2; does not break the exclusion of 3e4 or 3.9e4. **Confidence:** high for the mismatch, medium for the size after refitting (weights were optimised for the quadratic form, so my M/L shifts are probably upper values).
- **Decisive test:** rebuild the HST terms at the fitted 40" core model + 1% flat, one common point for all models. Refit 40" core 2.4/2.5/2.6, CMC 2.30/2.35/2.40, and 3e4; repeat once. *Pass:* quadratic minus exact <= 10 in every all-aperture difference, M/L moves < 0.03, D moves < 4. *Kill of the present terms:* any of these exceeded.

### F2. The data sets disagree by 6-7 sigma, so chi2 differences of the sum are not errors
- **Attacked:** the summed chi2 used to pick "the M/L of all data" (`real_scan.py` `chosen`, `full_read.py`). Doc 23 line 14 admits the disagreement but the sum is still used as the selector.
- **Evidence (ran, b.py, d.py):** one common model (null of Grid v3), all its velocities multiplied by one factor, exact likelihood of each set:

| set | best change of the dispersion |
|---|---|
| HST, F814W < 18.5 | -1.69 +- 0.13% |
| Gaia | -3.75 +- 0.27% |
| MUSE | -4.39 +- 0.45% |
| RVS | -5.0 +- 2.1% |

  One common factor gives chi2 = 74 for 3 degrees of freedom. HST against Gaia 6.9 sigma, against MUSE 5.8 sigma.
  All 24,925 MUSE stars are also in the HST sample, so different stars are not the reason there; anisotropy, distance, or the errors of either set can be.
- **Caveat:** the orbit shapes are fixed in this scan; a refit can absorb part of it by anisotropy.
- **Effect:** the curvature of the R2-5 total gives a formal M/L error of 0.008. Scaling by sqrt(74/3) = 5 makes it about 0.04. "M/L errors from the old statistic were too large" (doc 25 line 254) is true for the sum of the curvatures only; the honest error is larger, not smaller. Full covariance sharpens a contradiction here.
- **Severity:** weakens M/L and anything held at the M/L of all data. D changes by 7 between M/L 2.4 and 2.5 for the 40" core. **Confidence:** high for the tension at fixed orbits.
- **Smallest fix:** one free dispersion factor per set (three numbers, prior 2-3%), or quote D minimised over the M/L range the sets span. *Pass:* the verdict on 3e4 is the same at the M/L of each single set and at the common one.

### F3. The dispersion errors quoted by R2-1 are partly an artefact of the test
- **Attacked:** `cov_test.py` `fit`: a parabola through 13 points over +-6%, and a pass limit of 0.3%.
- **Evidence (ran, c.py, noise-free, 1D):** the parabola alone puts the minimum of the *exact* Gaussian likelihood at +0.18 to +0.20% instead of 0. For HST-like cells my copy of the author's estimator gives -0.146% (doc: -0.15%), while the true minimum of the quadratic form is at **+0.19%**: opposite sign. For MUSE- and Gaia-like cells my 1D copy gives -0.32 and -0.31% (doc: -0.13, -0.23), so there the agreement is only rough; the true minimum is at 0.00%.
- The test also never tried an expansion point more than 3% off. Noise-free, information claimed for an HST-like set: h0 10% hot 0.74, 20% hot 0.64, **10% cold 1.83, 20% cold 6.5**. A cold point is far more dangerous than a hot one.
- **Effect:** small: 0.2% in dispersion is 0.4% in M/L (0.01). **Severity:** cosmetic for the results, but "passed" was not shown for the expansion point in use. **Confidence:** high.
- **Fix:** find the minimum on a fine grid or with a cubic; run the test at the real pooled h0. *Pass:* information 0.95-1.05 and error <= 0.2%.

### F4. The check of the Gaia, MUSE and RVS terms was too easy
- **Attacked:** `full_terms.py` main, doc 25 line 233: "+43.4 (exact +43.1)" etc. It compares two models, one of which *is* the expansion point.
- **Evidence (ran, b.py):** over a dispersion range of -12 to +6% the quadratic form departs clearly: Gaia at +6% 1853 against 1350 exact, at -12% 530 against 679. The minima agree much better: Gaia -3.43 / -3.75%, MUSE -4.12 / -4.39%, RVS -4.7 / -5.0%.
- **Effect:** a pull of ~0.3% in dispersion towards the expansion model, about 1.2 sigma for Gaia. **Severity:** cosmetic now; matters for a grid with M/L far from the null model. **Confidence:** high.
- **Fix:** always report exact minus quadratic for the *fitted* models of a run. *Limit:* <= 5 per set.

### F5. Shared systematic errors are missing
- **Evidence (ran, b.py):** aperture means against the null model, chi2 per aperture value: Gaia 1.36 (138 values; mean pull of pm2 -0.42), MUSE 1.19 (166), RVS 1.62 (17). Part of it can be the model.
- Reasoned: for Gaia the excess is ~0.25 km/s per aperture, about 0.01 mas/yr, the size expected of position-dependent zero points. They are common to many apertures, which a matrix per aperture cannot describe.
- **Effect:** small for M/L and none on D. **Severity:** cosmetic, but "full covariance" should be written as "full covariance between the cells of one aperture".
- **Test:** free one zero point per component for Gaia. *Pass:* all-data differences between models change by < 5.

### F6. Doc 24 is out of date on the stray share
- Doc 24 line 168 says a stray share of 3e-3 in the solver terms; `eta_groups.py` has `STRAY = 1e-3` (doc 25 line 86 records the change; doc 24 is out of date). Gaia, MUSE and RVS have 0. **Severity:** cosmetic.

## 3. Attacked and not broken

- **Maths of the terms (reasoned, line by line):** g = n - M'(1/Mh0) and F = sum n B'diag(1/Bh0)B are the gradient and expected Hessian of -ln L; the form 2g'x + x'Fx is on the -2 ln L scale. `laplace_rows` completes the square with the right sign. The change of variables in `Terms.solver_terms` (widened groups back to one h) is exact.
- **Prior removal (reasoned):** the veldist prior enters only through h0. With the exact likelihood h0 would not matter; here it does through F1. There is no eigenvalue clipping; the ridge is 1e-3 n |h-h0|^2 and negligible for unit-mass histograms.
- **Signs and axes (ran, b.py):** rise of -2 ln L when the model histogram is mirrored or transposed: Gaia +10342 (pm1), +10568 (pm2), +10901 (transposed); MUSE +7493 and RVS +673 for reversed velocity. All frames are right. Gaia rows equal the pack to 1.4e-6.
- **Sum constraint / normalisation (ran):** sum(h) of the fitted HST models is 1 within 0.2% rms; the count term contributes 2.0-2.4 in total and differs by < 0.5 between models.
- **Mass against density:** `error_blur` integrates over the cells, and the second-order correction is applied to stars and blur alike.
- **Slope correction in `eta_groups` has no safe fallback** (`fitstat.sharpened_rows` has one). I looked for stars with a spiked gradient: 0 stars of 102,465 have a corrected probability below half of the plain one at h0.
- **Double counting (ran):** proper motions in both HST and Gaia: ~13 stars (6 by chance after mirroring). RVS stars also in MUSE: 2. MUSE and HST share stars but measure different components.
- **Matrix-free patch (read only):** forward and transposed products are in the right order (rebin, 1/error, L).

## 4. Simplifications without loss

1. **One way to build terms.** The formula of `expected_terms` is written again in `eta_groups.build`, `linked_terms`, `asimov_terms` and `linked_bins.run`. Call `fitstat.expected_terms` per magnitude group. *Check:* F and g equal to 1e-10 for all 1406 apertures.
2. **Drop pooling for the observed data.** Use one orbit model + 1% flat for all four sets, as `full_terms.py` does. This removes `pooled_h0` from the real-data path and fixes most of F1. *Check:* the test in F1.
3. **Delete `linked_bins.blur`** and import `fitstat.error_blur`; delete `equip_scan.stretch` if it equals `stretch_matrix`. *Check:* equal to 1e-14 on the four grids.
4. **`linked_bins.py`** compares 22 statistics and its question is answered; only `blur` is still imported. Archive it.
5. **`prepare_linked`** has two branches that do the same with (L, target); keep one dictionary {set: (L, target)}. *Check:* one refit repeats kinchi2 to 1e-6.

## 5. Not checked

- No refits: all M/L shifts in F1 use fixed weights.
- The faint group (18.5-19.5 at R < 30") in the quadratic form; my comparison is F814W < 18.5 only.
- The star errors themselves (Gaia factor, MUSE), equipartition slope, star density, orbit-library noise.
- The C++ patch was read, not run. The unit tests were not run by me.
- `pack_terms` on a real pack: the existing packs have no star errors. It uses the pooled h0, so F1 will carry over to it.
